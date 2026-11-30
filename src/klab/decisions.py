"""Typed finite decisions with a single, shared training and readout prompt."""

from __future__ import annotations

import hashlib
import json
import math
import string
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from klab.canonical import canonical_json, reject_duplicate_keys
from klab.chat_template import BUILTIN
from klab.config.models import StrictModel

Label = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=256)
]
Option = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4096)
]
Probability = Annotated[float, Field(ge=0, le=1, allow_inf_nan=False)]
MAX_ROW_BYTES = 1024 * 1024
LABELS = string.ascii_uppercase
TEMPLATE = BUILTIN["chatml"]


class DecisionQuestion(StrictModel):
    id: Label
    kind: Literal["choice", "truth", "ordinal"]
    state: str = Field(max_length=65536)
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8192)
    ]
    options: list[Option] = Field(min_length=2, max_length=len(LABELS))

    @model_validator(mode="after")
    def valid_options(self) -> DecisionQuestion:
        if len(set(self.options)) != len(self.options):
            raise ValueError("decision options must be distinct")
        if self.kind == "truth" and {option.lower() for option in self.options} != {
            "yes",
            "no",
        }:
            raise ValueError("truth requires yes and no options")
        return self

    def user_message(self, order: list[int]) -> str:
        question = {
            "kind": self.kind,
            "state": self.state,
            "question": self.question,
            "options": dict(zip(LABELS, (self.options[i] for i in order))),
        }
        # Keep input text out of the chat protocol, including literal control markers.
        return canonical_json(question).decode().replace("<", r"\u003c")


class Decision(DecisionQuestion):
    group: Label
    category: Label
    target: list[Probability] = Field(min_length=2, max_length=len(LABELS))
    complexity: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def valid_distribution(self) -> Decision:
        if len(self.options) != len(self.target) or not math.isclose(
            sum(self.target), 1, abs_tol=1e-6
        ):
            raise ValueError("decision target must sum to one over the options")
        return self

    def chat(self, order: list[int], index: int, *, loss_mode: str) -> dict:
        return {
            "format_version": 2,
            "loss_mode": loss_mode,
            "messages": [
                {
                    "role": "user",
                    "content": self.user_message(order),
                },
                {"role": "assistant", "content": LABELS[order.index(index)]},
            ],
        }

    @property
    def content_key(self) -> tuple:
        return self.kind, self.state, self.question, tuple(sorted(self.options))

    @property
    def hard_truth_label(self) -> str | None:
        if self.kind == "truth" and sorted(self.target) == [0.0, 1.0]:
            return self.options[self.target.index(1.0)].lower()
        return None


def read_decisions(path: Path) -> tuple[list[Decision], str]:
    """Read and hash exactly the JSONL bytes used by training or evaluation."""
    items = []
    seen_ids = set()
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while line := stream.readline(MAX_ROW_BYTES + 1):
            digest.update(line)
            try:
                if len(line) > MAX_ROW_BYTES:
                    raise ValueError("decision row exceeds 1 MiB")
                row = Decision.model_validate(
                    json.loads(line, object_pairs_hook=reject_duplicate_keys)
                )
                if row.id in seen_ids:
                    raise ValueError(f"duplicate decision ID {row.id!r}")
            except (ValueError, RecursionError) as error:
                raise ValueError(f"{path}:{len(items) + 1}: {error}") from error
            seen_ids.add(row.id)
            items.append(row)
    if not items:
        raise ValueError(f"empty decision input: {path}")
    return items, digest.hexdigest()


class DecisionContextError(ValueError):
    """The decision prompt is longer than the verified checkpoint context."""


class DecisionReadout:
    """Run just the checkpoint's last-position, legal-option projections."""

    def __init__(self, loaded, *, temperature: float = 1.0):
        if not 0.05 <= temperature <= 20:
            raise ValueError("decision temperature must be between 0.05 and 20")
        self.temperature = temperature
        config = loaded.config
        if (
            config.runtime.engine != "pytorch"
            or config.model.role_embeddings
            or config.model.memory == "byte"
            or getattr(loaded.model.output, "weight", None) is None
        ):
            raise ValueError(
                "decision readout requires a native PyTorch output head without byte memory or role embeddings"
            )
        if TEMPLATE.missing_special_tokens(loaded.tokenizer):
            raise ValueError("decision readout requires the ChatML control tokens")
        self.loaded = loaded
        self.tokenizer = loaded.tokenizer
        self.marker = self.encode(TEMPLATE.generation_prompt)
        suffix = self.encode(TEMPLATE.answer_tail)
        self.option_tokens = []
        for label in LABELS:
            full = self.encode(
                TEMPLATE.generation_prompt + label + TEMPLATE.answer_tail
            )
            start = len(self.marker)
            if (
                len(full) != start + 1 + len(suffix)
                or full[:start] != self.marker
                or full[start + 1 :] != suffix
            ):
                raise ValueError(
                    f"decision label {label!r} is not one token after the assistant marker"
                )
            self.option_tokens.append(full[start])
        if len(set(self.option_tokens)) != len(LABELS):
            raise ValueError("tokenizer has indistinguishable decision labels")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def log_probs(
        self, item: DecisionQuestion, order: list[int]
    ) -> tuple[list[float], int]:
        import torch

        from klab.runtime import precision_context

        loaded = self.loaded
        prompt = TEMPLATE.prompt([], item.user_message(order))
        context = self.encode(prompt)
        if context[-len(self.marker) :] != self.marker:
            raise ValueError(f"decision {item.id!r} has an ambiguous assistant marker")
        if len(context) > loaded.config.model.max_seq_len:
            raise DecisionContextError(
                f"decision {item.id!r} exceeds checkpoint context"
            )
        inputs = torch.tensor([context], dtype=torch.long, device=loaded.device)
        indices = torch.tensor(
            self.option_tokens[: len(order)], dtype=torch.long, device=loaded.device
        )
        with torch.inference_mode():
            with precision_context(loaded.config, loaded.device):
                hidden, _ = loaded.model.forward_with_aux(inputs, return_hidden=True)
            # Close option logits can round to the same reduced-precision value.
            weights = loaded.model.output.weight.index_select(0, indices).float()
            logits = torch.nn.functional.linear(hidden[0, -1].float(), weights)
            values = torch.log_softmax(logits / self.temperature, dim=-1).tolist()
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"decision {item.id!r} produced nonfinite probabilities")
        return values, len(context)


def _summary(rows: list[dict]) -> dict:
    count = len(rows)
    scored = [row for row in rows if "error" not in row]
    metrics = {
        "items": count,
        "answered": len(scored),
        "answer_coverage": len(scored) / count,
        "accuracy": sum(row["accuracy"] for row in rows) / count,
        "chance": sum(row["chance"] for row in rows) / count,
    }
    for field in ("nll", "brier", "option_order_tv"):
        metrics[field] = (
            sum(row[field] for row in scored) / len(scored) if scored else None
        )
    bins = [0.0] * 10
    for row in scored:
        index = min(9, int(row["confidence"] * 10))
        bins[index] += row["accuracy"] - row["confidence"]
    metrics["ece"] = sum(map(abs, bins)) / len(scored) if scored else None
    ranked = sorted(scored, key=lambda row: row["confidence"], reverse=True)
    for coverage in (0.5, 0.8, 0.9):
        requested = math.ceil(count * coverage)
        kept = ranked
        if 0 < requested < len(ranked):
            cutoff = ranked[requested - 1]["confidence"]
            kept = [row for row in ranked if row["confidence"] >= cutoff]
        metrics[f"at_{int(100 * coverage)}_percent_coverage"] = {
            "coverage": len(kept) / count,
            "accuracy": sum(row["accuracy"] for row in kept) / len(kept)
            if kept
            else None,
        }
    ordinal = [row["ordinal_mae"] for row in scored if "ordinal_mae" in row]
    if ordinal:
        metrics["ordinal_mae"] = sum(ordinal) / len(ordinal)
    truth = [row for row in rows if "truth_label" in row]
    if truth:
        recall = {}
        for label in ("yes", "no"):
            references = [row for row in truth if row["truth_label"] == label]
            recall[label] = {
                "items": len(references),
                "recall": (
                    sum(row["accuracy"] for row in references) / len(references)
                    if references
                    else None
                ),
            }
        metrics["truth_recall"] = recall
        values = [
            value["recall"] for value in recall.values() if value["recall"] is not None
        ]
        metrics["truth_balanced_accuracy"] = (
            sum(values) / len(values) if len(values) == 2 else None
        )
    return metrics


def fit_temperature(loaded, items: list[Decision], digest: str) -> dict:
    import numpy as np

    groups = defaultdict(list)
    readout = DecisionReadout(loaded)
    for item in items:
        log_probs, _ = readout.log_probs(item, list(range(len(item.options))))
        groups[len(item.options)].append((log_probs, item.target))
    values = [
        tuple(map(np.asarray, zip(*rows, strict=True))) for rows in groups.values()
    ]

    def nll(inverse_temperature: float) -> float:
        total = 0.0
        for log_probs, targets in values:
            scores = log_probs * inverse_temperature
            scores -= scores.max(axis=1, keepdims=True)
            total += float(
                (
                    np.log(np.exp(scores).sum(axis=1)) - (targets * scores).sum(axis=1)
                ).sum()
            )
        return total / len(items)

    # Cross-entropy is convex in inverse temperature for fixed logits.
    lower, upper = 0.05, 20.0
    for _ in range(45):
        left = (2 * lower + upper) / 3
        right = (lower + 2 * upper) / 3
        if nll(left) <= nll(right):
            upper = right
        else:
            lower = left
    inverse = (lower + upper) / 2
    before = nll(1.0)
    after = nll(inverse)
    if before <= after:
        inverse, after = 1.0, before
    return {
        "dataset_sha256": digest,
        "items": len(items),
        "temperature": 1 / inverse,
        "nll_before": before,
        "nll_after": after,
    }


def _score_item(readout: DecisionReadout, item: Decision) -> dict:
    from klab.probes.scoring import tie_credit

    size = len(item.options)
    order = list(range(size))
    rotated = order[1:] + order[:1]
    row = {
        "id": item.id,
        "group": item.group,
        "category": item.category,
        "kind": item.kind,
        "complexity": item.complexity,
        "chance": 1 / size,
    }
    truth_label = item.hard_truth_label
    if truth_label is not None:
        row["truth_label"] = truth_label
    try:
        log_probs, _ = readout.log_probs(item, order)
        rotated_log_probs, _ = readout.log_probs(item, rotated)
    except DecisionContextError:
        return {**row, "error": "context_length_exceeded", "accuracy": 0.0}
    probabilities = [math.exp(log_prob) for log_prob in log_probs]
    reordered = [math.exp(rotated_log_probs[index - 1]) for index in order]
    top = max(log_probs)
    # With soft labels, accuracy is the expected credit under the reference distribution.
    scores = dict(zip(item.options, log_probs, strict=True))
    accuracy = sum(
        mass * tie_credit(scores, option)
        for option, mass in zip(item.options, item.target, strict=True)
    )
    row.update(
        {
            "probabilities": dict(zip(item.options, probabilities, strict=True)),
            "rotated_probabilities": dict(zip(item.options, reordered, strict=True)),
            "accuracy": accuracy,
            "confidence": math.exp(top),
            "nll": -sum(
                q * value for q, value in zip(item.target, log_probs, strict=True)
            ),
            "brier": sum(
                (p - q) ** 2 for p, q in zip(probabilities, item.target, strict=True)
            ),
            "option_order_tv": sum(
                abs(p - q) for p, q in zip(probabilities, reordered, strict=True)
            )
            / 2,
        }
    )
    if item.kind == "ordinal":
        expected = sum(i * p for i, p in enumerate(probabilities))
        row["ordinal_mae"] = sum(
            q * abs(expected - i) for i, q in enumerate(item.target)
        )
    return row


def score_decisions(
    loaded, items: list[Decision], digest: str, *, calibration=None
) -> dict:
    temperature = calibration["temperature"] if calibration else 1.0
    readout = DecisionReadout(loaded, temperature=temperature)
    rows = []
    groups = defaultdict(list)
    for item in items:
        row = _score_item(readout, item)
        groups["category", item.category].append(row)
        groups["kind", item.kind].append(row)
        if item.complexity is not None:
            groups["complexity", str(item.complexity)].append(row)
        rows.append(row)
    return {
        "source": "standalone_decisions",
        "identity": loaded.identity,
        "decisions": {
            "dataset_sha256": digest,
            "protocol": "chatml-single-token-v1",
            "option_projection_precision": "fp32",
            "temperature": temperature,
            "calibration": calibration,
            "overall": _summary(rows),
            "slices": {
                axis: {
                    key: _summary(group)
                    for (field, key), group in groups.items()
                    if field == axis
                }
                for axis in ("category", "kind", "complexity")
            },
            "items": rows,
        },
    }
