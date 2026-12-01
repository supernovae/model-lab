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

    def chat(
        self,
        order: list[int],
        index: int,
        *,
        loss_mode: str,
        decision_weight: float | None = None,
    ) -> dict:
        if loss_mode == "decision_kl":
            ordered_target = [self.target[i] for i in order]
            best = max(range(len(order)), key=ordered_target.__getitem__)
            record = {
                "format_version": 2,
                "loss_mode": loss_mode,
                "decision_target": ordered_target,
                "messages": [
                    {
                        "role": "user",
                        "content": self.user_message(order),
                    },
                    {"role": "assistant", "content": LABELS[best]},
                ],
            }
            if decision_weight is not None:
                record["decision_weight"] = decision_weight
            return record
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


def decision_option_tokens(tokenizer, template=TEMPLATE) -> list[int]:
    """Verify and return the 26 distinct single-token IDs for A..Z after the prompt."""
    if template.missing_special_tokens(tokenizer):
        raise ValueError("decision readout requires the ChatML control tokens")

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    marker = encode(template.generation_prompt)
    suffix = encode(template.answer_tail)
    option_tokens = []
    for label in LABELS:
        full = encode(template.generation_prompt + label + template.answer_tail)
        start = len(marker)
        if (
            len(full) != start + 1 + len(suffix)
            or full[:start] != marker
            or full[start + 1 :] != suffix
        ):
            raise ValueError(
                f"decision label {label!r} is not one token after the assistant marker"
            )
        option_tokens.append(full[start])
    if len(set(option_tokens)) != len(LABELS):
        raise ValueError("tokenizer has indistinguishable decision labels")
    return option_tokens


def _validate_calibration(calibration: dict) -> dict:
    if not isinstance(calibration, dict):
        raise TypeError("decision calibration must be a JSON object")
    temp = calibration.get("temperature")
    if (
        isinstance(temp, bool)
        or not isinstance(temp, (int, float))
        or not (0.05 <= float(temp) <= 20.0)
    ):
        raise ValueError("decision temperature must be between 0.05 and 20")
    kind_temps = calibration.get("kind_temperatures") or {}
    if not isinstance(kind_temps, dict):
        raise TypeError("kind_temperatures must be an object")
    clean_kinds = {}
    for kind, value in kind_temps.items():
        if (
            kind not in {"choice", "truth", "ordinal"}
            or isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not 0.05 <= float(value) <= 20.0
        ):
            raise ValueError(f"invalid calibrated temperature for kind {kind!r}")
        clean_kinds[kind] = float(value)
    truth_bias = calibration.get("truth_yes_bias", 0.0)
    if (
        isinstance(truth_bias, bool)
        or not isinstance(truth_bias, (int, float))
        or not math.isfinite(float(truth_bias))
        or abs(float(truth_bias)) > 20.0
    ):
        raise ValueError("truth_yes_bias must be a finite number in [-20, 20]")
    return {
        **calibration,
        "temperature": float(temp),
        **({"kind_temperatures": clean_kinds} if clean_kinds else {}),
        "truth_yes_bias": float(truth_bias),
    }


class DecisionReadout:
    """Run just the checkpoint's last-position, legal-option projections."""

    def __init__(
        self, loaded, *, temperature: float = 1.0, calibration: dict | None = None
    ):
        if not 0.05 <= temperature <= 20:
            raise ValueError("decision temperature must be between 0.05 and 20")
        validated = (
            _validate_calibration(calibration) if calibration is not None else None
        )
        self.calibration = validated
        self.temperature = (
            validated["temperature"] if validated is not None else float(temperature)
        )
        self.kind_temperatures = (
            dict(validated.get("kind_temperatures") or {})
            if validated is not None
            else {}
        )
        self.truth_yes_bias = (
            float(validated.get("truth_yes_bias", 0.0))
            if validated is not None
            else 0.0
        )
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
        self.loaded = loaded
        self.tokenizer = loaded.tokenizer
        self.marker = self.encode(TEMPLATE.generation_prompt)
        self.option_tokens = decision_option_tokens(loaded.tokenizer, TEMPLATE)

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def raw_logits(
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
            logits = torch.nn.functional.linear(hidden[0, -1].float(), weights).tolist()
        if not all(math.isfinite(value) for value in logits):
            raise ValueError(f"decision {item.id!r} produced nonfinite logits")
        return logits, len(context)

    def log_probs(
        self, item: DecisionQuestion, order: list[int]
    ) -> tuple[list[float], int]:
        raw, token_count = self.raw_logits(item, order)
        adjusted = list(raw)
        if item.kind == "truth" and self.truth_yes_bias != 0.0:
            yes_slot = next(
                pos
                for pos, idx in enumerate(order)
                if item.options[idx].lower() == "yes"
            )
            adjusted[yes_slot] += self.truth_yes_bias
        temp = self.kind_temperatures.get(item.kind, self.temperature)
        scaled = [value / temp for value in adjusted]
        peak = max(scaled)
        normalizer = peak + math.log(sum(math.exp(value - peak) for value in scaled))
        values = [value - normalizer for value in scaled]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"decision {item.id!r} produced nonfinite probabilities")
        return values, token_count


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


def _fit_scalar_inverse_temperature(
    grouped_rows: list[tuple], count: int, *, prior_inv: float | None = None
) -> tuple[float, float]:
    import numpy as np

    def raw_nll(inverse_temperature: float) -> float:
        total = 0.0
        for logits, targets in grouped_rows:
            scores = logits * inverse_temperature
            scores -= scores.max(axis=1, keepdims=True)
            total += float(
                (
                    np.log(np.exp(scores).sum(axis=1)) - (targets * scores).sum(axis=1)
                ).sum()
            )
        return total / count

    def objective(inverse_temperature: float) -> float:
        penalty = (
            0.0
            if prior_inv is None
            else 1e-3 * (math.log(inverse_temperature / prior_inv) ** 2)
        )
        return raw_nll(inverse_temperature) + penalty

    lower, upper = 0.05, 20.0
    for _ in range(45):
        left = (2 * lower + upper) / 3
        right = (lower + 2 * upper) / 3
        if objective(left) <= objective(right):
            upper = right
        else:
            lower = left
    inverse = (lower + upper) / 2
    baseline = 1.0 if prior_inv is None else prior_inv
    base_loss = raw_nll(baseline)
    fitted_loss = raw_nll(inverse)
    if base_loss <= fitted_loss:
        return baseline, base_loss
    return inverse, fitted_loss


def _fit_truth_calibration(
    deltas, yes_targets, base_inv: float
) -> tuple[float, float, float]:
    import numpy as np

    def raw_nll(inv: float, bias: float) -> float:
        scores = inv * (deltas + bias)
        return float(np.mean(np.logaddexp(0.0, scores) - yes_targets * scores))

    # Strictly convex in (w = inv, c = inv * bias) with ridge penalty.
    w = float(np.clip(base_inv, 0.05, 20.0))
    c = 0.0
    reg = 1e-3
    for _ in range(25):
        eta = np.clip(w * deltas + c, -40.0, 40.0)
        probs = 1.0 / (1.0 + np.exp(-eta))
        diff = probs - yes_targets
        grad_w = float(np.mean(diff * deltas)) + 2.0 * reg * (w - base_inv)
        grad_c = float(np.mean(diff)) + 2.0 * reg * c
        weight = probs * (1.0 - probs)
        h_ww = float(np.mean(weight * deltas * deltas)) + 2.0 * reg
        h_wc = float(np.mean(weight * deltas))
        h_cc = float(np.mean(weight)) + 2.0 * reg
        det = h_ww * h_cc - h_wc * h_wc
        if det <= 1e-12:
            break
        step_w = (h_cc * grad_w - h_wc * grad_c) / det
        step_c = (-h_wc * grad_w + h_ww * grad_c) / det
        w = float(np.clip(w - step_w, 0.05, 20.0))
        c = float(np.clip(c - step_c, -20.0 * w, 20.0 * w))
        if abs(step_w) + abs(step_c) < 1e-7:
            break
    bias = float(np.clip(c / w, -20.0, 20.0))
    base_loss = raw_nll(base_inv, 0.0)
    fitted_loss = raw_nll(w, bias)
    if base_loss <= fitted_loss:
        return base_inv, 0.0, base_loss
    return w, bias, fitted_loss


def fit_temperature(loaded, items: list[Decision], digest: str) -> dict:
    import numpy as np

    groups = defaultdict(list)
    by_kind: dict[str, dict[int, list[tuple[list[float], list[float]]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    truth_deltas: list[float] = []
    truth_yes_targets: list[float] = []
    readout = DecisionReadout(loaded)
    for item in items:
        order = list(range(len(item.options)))
        raw, _ = readout.raw_logits(item, order)
        # Log-softmax at T=1 is raw logits shifted by a constant; both have identical NLL.
        groups[len(item.options)].append((raw, item.target))
        by_kind[item.kind][len(item.options)].append((raw, item.target))
        if item.kind == "truth":
            yes_slot = next(
                pos for pos, opt in enumerate(item.options) if opt.lower() == "yes"
            )
            no_slot = 1 - yes_slot
            truth_deltas.append(raw[yes_slot] - raw[no_slot])
            truth_yes_targets.append(item.target[yes_slot])
    values = [
        tuple(map(np.asarray, zip(*rows, strict=True))) for rows in groups.values()
    ]
    before_scores = []
    for logits, targets in values:
        shifted = logits - logits.max(axis=1, keepdims=True)
        before_scores.append(
            float(
                (
                    np.log(np.exp(shifted).sum(axis=1))
                    - (targets * shifted).sum(axis=1)
                ).sum()
            )
        )
    before = sum(before_scores) / len(items)
    inverse, global_after = _fit_scalar_inverse_temperature(values, len(items))

    kind_temperatures: dict[str, float] = {}
    truth_yes_bias = 0.0
    total_calibrated = 0.0
    for kind in ("choice", "truth", "ordinal"):
        kind_groups = by_kind.get(kind)
        if not kind_groups:
            continue
        kind_count = sum(len(rows) for rows in kind_groups.values())
        kind_arrays = [
            tuple(map(np.asarray, zip(*rows, strict=True)))
            for rows in kind_groups.values()
        ]
        if kind == "truth" and kind_count >= 4:
            inv_t, bias_t, loss_t = _fit_truth_calibration(
                np.asarray(truth_deltas, dtype=np.float64),
                np.asarray(truth_yes_targets, dtype=np.float64),
                inverse,
            )
            kind_temperatures["truth"] = 1 / inv_t
            truth_yes_bias = bias_t
            total_calibrated += loss_t * kind_count
        elif kind_count >= 4:
            inv_k, loss_k = _fit_scalar_inverse_temperature(
                kind_arrays, kind_count, prior_inv=inverse
            )
            kind_temperatures[kind] = 1 / inv_k
            total_calibrated += loss_k * kind_count
        else:
            _, loss_k = _fit_scalar_inverse_temperature(
                kind_arrays, kind_count, prior_inv=inverse
            )
            # With fewer than 4 items, keep the pooled inverse temperature.
            sub_loss = 0.0
            for logits, targets in kind_arrays:
                scores = logits * inverse
                scores -= scores.max(axis=1, keepdims=True)
                sub_loss += float(
                    (
                        np.log(np.exp(scores).sum(axis=1))
                        - (targets * scores).sum(axis=1)
                    ).sum()
                )
            total_calibrated += sub_loss
    calibrated_after = total_calibrated / len(items)
    if global_after <= calibrated_after:
        kind_temperatures = {}
        truth_yes_bias = 0.0
        calibrated_after = global_after
    result = {
        "dataset_sha256": digest,
        "items": len(items),
        "temperature": 1 / inverse,
        "nll_before": before,
        "nll_after": calibrated_after,
    }
    if kind_temperatures:
        result["kind_temperatures"] = kind_temperatures
    if truth_yes_bias != 0.0:
        result["truth_yes_bias"] = truth_yes_bias
    return result


def load_decision_calibration(loaded, path: Path) -> dict:
    """Load a verified calibration JSON for ``loaded`` or fit one from decision JSONL."""
    raw_bytes = path.read_bytes()
    stripped = raw_bytes.lstrip()
    if stripped.startswith(b"{"):
        try:
            parsed = json.loads(
                raw_bytes.decode("utf-8"), object_pairs_hook=reject_duplicate_keys
            )
        except ValueError:
            parsed = None
        if isinstance(parsed, dict) and (
            "temperature" in parsed or "decisions" in parsed
        ):
            if "identity" in parsed:
                identity = parsed["identity"]
                if (
                    not isinstance(identity, dict)
                    or identity.get("checkpoint_sha256")
                    != loaded.identity["checkpoint_sha256"]
                ):
                    raise ValueError(
                        "decision calibration file was fitted for a different checkpoint"
                    )
            decisions = parsed.get("decisions")
            calibration = (
                decisions.get("calibration") if isinstance(decisions, dict) else parsed
            )
            if not isinstance(calibration, dict):
                raise ValueError("decision result file contains no fitted calibration")
            return _validate_calibration(calibration)
    cal_items, cal_digest = read_decisions(path)
    return fit_temperature(loaded, cal_items, cal_digest)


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
    readout = DecisionReadout(loaded, temperature=temperature, calibration=calibration)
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
