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


class Decision(StrictModel):
    id: Label
    group: Label
    category: Label
    kind: Literal["choice", "truth", "ordinal"]
    state: str = Field(max_length=65536)
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8192)
    ]
    options: list[Option] = Field(min_length=2, max_length=len(LABELS))
    target: list[Probability] = Field(min_length=2, max_length=len(LABELS))
    complexity: int | None = Field(default=None, ge=1)

    @model_validator(mode="after")
    def valid_distribution(self) -> Decision:
        if len(set(self.options)) != len(self.options):
            raise ValueError("decision options must be distinct")
        if len(self.options) != len(self.target) or not math.isclose(
            sum(self.target), 1, abs_tol=1e-6
        ):
            raise ValueError("decision target must sum to one over the options")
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


def _choice_log_probs(loaded, item: Decision, order: list[int]) -> list[float]:
    import torch

    from klab.runtime import precision_context

    prompt = TEMPLATE.prompt([], item.user_message(order))
    encode = loaded.tokenizer.encode
    context = encode(prompt, add_special_tokens=False).ids
    if len(context) > loaded.config.model.max_seq_len:
        raise ValueError(f"decision {item.id!r} exceeds checkpoint context")
    option_tokens = []
    suffix = encode(TEMPLATE.answer_tail, add_special_tokens=False).ids
    for label in LABELS[: len(order)]:
        rendered = prompt + label + TEMPLATE.answer_tail
        full = encode(rendered, add_special_tokens=False).ids
        if (
            len(full) != len(context) + 1 + len(suffix)
            or full[: len(context)] != context
            or full[len(context) + 1 :] != suffix
        ):
            raise ValueError(
                f"decision {item.id!r} does not have an atomic answer token"
            )
        option_tokens.append(full[len(context)])
    if len(set(option_tokens)) != len(order):
        raise ValueError(f"decision {item.id!r} has indistinguishable answer tokens")

    inputs = torch.tensor([context], dtype=torch.long, device=loaded.device)
    indices = torch.tensor(option_tokens, dtype=torch.long, device=loaded.device)
    with torch.inference_mode(), precision_context(loaded.config, loaded.device):
        hidden, _ = loaded.model.forward_with_aux(inputs, return_hidden=True)
        weights = loaded.model.output.weight.index_select(0, indices)
        logits = torch.nn.functional.linear(hidden[0, -1], weights).float()
        values = torch.log_softmax(logits, dim=-1).tolist()
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"decision {item.id!r} produced nonfinite probabilities")
    return values


def _summary(rows: list[dict]) -> dict:
    count = len(rows)
    metrics = {
        field: sum(row[field] for row in rows) / count
        for field in ("accuracy", "chance", "nll", "brier", "option_order_tv")
    }
    bins = [[] for _ in range(10)]
    for row in rows:
        bins[min(9, int(row["confidence"] * 10))].append(row)
    metrics["ece"] = (
        sum(
            abs(sum(row["accuracy"] - row["confidence"] for row in bucket))
            for bucket in bins
        )
        / count
    )
    ordinal = [row["ordinal_mae"] for row in rows if "ordinal_mae" in row]
    if ordinal:
        metrics["ordinal_mae"] = sum(ordinal) / len(ordinal)
    return {"items": count, **metrics}


def score_decisions(loaded, items: list[Decision], digest: str) -> dict:
    from klab.probes.scoring import tie_credit

    config = loaded.config
    if (
        config.runtime.engine != "pytorch"
        or config.model.role_embeddings
        or config.model.memory == "byte"
    ):
        raise ValueError(
            "decision readout requires a PyTorch checkpoint without byte memory or role embeddings"
        )
    rows = []
    groups = defaultdict(list)
    for item in items:
        size = len(item.options)
        order = list(range(size))
        rotated = order[1:] + order[:1]
        log_probs = _choice_log_probs(loaded, item, order)
        rotated_log_probs = _choice_log_probs(loaded, item, rotated)
        probabilities = [math.exp(log_prob) for log_prob in log_probs]
        reordered = [math.exp(rotated_log_probs[index - 1]) for index in order]
        top = max(log_probs)
        # With soft labels, accuracy is the expected credit under the reference distribution.
        scores = dict(zip(item.options, log_probs, strict=True))
        accuracy = sum(
            mass * tie_credit(scores, option)
            for option, mass in zip(item.options, item.target, strict=True)
        )
        row = {
            "id": item.id,
            "group": item.group,
            "category": item.category,
            "kind": item.kind,
            "complexity": item.complexity,
            "probabilities": dict(zip(item.options, probabilities, strict=True)),
            "accuracy": accuracy,
            "chance": 1 / size,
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
        if item.kind == "ordinal":
            expected = sum(i * p for i, p in enumerate(probabilities))
            row["ordinal_mae"] = sum(
                q * abs(expected - i) for i, q in enumerate(item.target)
            )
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
