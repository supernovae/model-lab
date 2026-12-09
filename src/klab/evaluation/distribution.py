"""Read-only distributions of native evaluation receipts; one run per seed per cohort."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from itertools import pairwise
from pathlib import Path
from statistics import median
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StrictBool,
    StrictFloat,
    StrictInt,
    StringConstraints,
)

from klab.canonical import reject_duplicate_keys
from klab.evaluation.capabilities import is_weights_only_answer

Label = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
Budget = Annotated[StrictInt, Field(ge=0)]


class DistributionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    schema_version: Literal[1]
    evaluation: Literal["answers", "ranking", "decisions"]
    metric: list[Label] = Field(min_length=1)
    budgets: list[Budget] = Field(min_length=1)
    threshold: StrictFloat
    direction: Literal["at_least", "at_most"]
    baseline: Label
    candidate: Label
    paired_by_seed: StrictBool = False
    cohorts: dict[Label, list[Path]]


def _read(path: Path) -> tuple[Any, str]:
    raw = path.read_bytes()
    return json.loads(raw, object_pairs_hook=reject_duplicate_keys), hashlib.sha256(
        raw
    ).hexdigest()


def _digest(value: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError("expected a SHA-256 hex digest")
    return value


def _summary(values: list[float]) -> dict:
    observed = 0
    cdf = []
    for value, count in sorted(Counter(values).items()):
        observed += count
        cdf.append(
            {
                "value": value,
                "count_at_or_below": observed,
                "fraction_at_or_below": observed / len(values),
            }
        )
    return {
        "empirical_cdf": cdf,
        "n": len(values),
        "median": median(values) if values else None,
        "min": min(values) if values else None,
        "max": max(values) if values else None,
    }


def _receipt(path: Path, spec: DistributionSpec) -> tuple[str, int, dict, dict]:
    try:
        receipt, sha = _read(path)
        if receipt["source"] != f"standalone_{spec.evaluation}":
            raise ValueError("expected the specified native standalone evaluation")
        payload, identity = receipt[spec.evaluation], receipt["identity"]
        runtime = identity["runtime"]
        contract = {
            "panel_sha256": _digest(
                payload[
                    "dataset_sha256" if spec.evaluation == "decisions" else "sha256"
                ]
            ),
            "protocol": payload["protocol"],
            "evaluation_runtime": {
                k: runtime[k]
                for k in ("engine", "backend", "precision", "framework_version")
            },
        }
        if not isinstance(contract["protocol"], str) or not contract["protocol"]:
            raise ValueError("expected a named evaluation protocol")
        if spec.evaluation == "answers":
            if not is_weights_only_answer(payload):
                raise ValueError("expected a weights-only answer receipt")
            contract.update(
                max_new_tokens=payload["max_new_tokens"],
                evaluation_mode=payload.get("evaluation_mode"),
                lexical_engram=payload.get("lexical_engram"),
            )
        elif spec.evaluation == "decisions":
            contract.update(
                temperature=payload["temperature"],
                calibration=payload["calibration"],
                option_projection_precision=payload["option_projection_precision"],
            )
        if spec.metric[0] in {"items", "tool_execution", "engram_telemetry"}:
            raise ValueError(
                "select a finite aggregate metric, not item or tool telemetry"
            )
        value = payload
        for key in spec.metric:
            if not isinstance(value, dict):
                raise TypeError("metric path must select an aggregate scalar")
            value = value[key]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError("metric must be a finite number")
        seed, targets, step = (
            identity["config"]["seed"],
            identity["tokens_seen"],
            identity["step"],
        )
        if any(type(v) is not int or v < 0 for v in (seed, targets, step)):
            raise ValueError("seed, targets and step must be nonnegative integers")
        run = identity["run_id"]
        if not isinstance(run, str) or not run.strip():
            raise ValueError("missing run ID")
        info = {
            "checkpoint_sha256": _digest(identity["checkpoint_sha256"]),
            "receipt_sha256": sha,
            "step": step,
            "targets": targets,
            "value": float(value),
            "training_source_sha256": identity.get("source_identity_sha256"),
            "tokenizer_sha256": identity.get("tokenizer_sha256"),
        }
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise ValueError(
            f"{path.name}: invalid or incompatible evaluation receipt ({error})"
        ) from None
    return run, seed, contract, info


def _passes(value: float, spec: DistributionSpec) -> bool:
    return (
        value >= spec.threshold
        if spec.direction == "at_least"
        else value <= spec.threshold
    )


def _acquisition(points: list[dict], spec: DistributionSpec) -> dict:
    end = points[-1]["targets"]
    if end != spec.budgets[-1]:
        return {"status": "incomplete_followup", "last_observed_targets": end}
    for index in range(len(points) - 1, -1, -1):
        if not _passes(points[index]["value"], spec):
            if index == len(points) - 1:
                return {
                    "status": "not_sustained_by_horizon",
                    "last_observed_targets": end,
                }
            return {
                "status": "interval_censored",
                "lower_exclusive_targets": points[index]["targets"],
                "upper_inclusive_targets": points[index + 1]["targets"],
            }
    first = points[0]["targets"]
    return {
        "status": "left_censored" if first else "observed_at_zero",
        "upper_inclusive_targets": first,
    }


def compare_distribution(manifest: Path) -> dict:
    """Aggregate receipts at exact target budgets without loading runs or models."""
    raw, manifest_sha = _read(manifest)
    spec = DistributionSpec.model_validate(raw)
    if len(raw["cohorts"]) != len(spec.cohorts):
        raise ValueError("cohort labels collide after whitespace normalization")
    if sorted(set(spec.budgets)) != spec.budgets:
        raise ValueError("budgets must be strictly increasing")
    if spec.baseline == spec.candidate or set(spec.cohorts) != {
        spec.baseline,
        spec.candidate,
    }:
        raise ValueError("declare exactly two distinct cohorts: baseline and candidate")
    trajectories: dict[str, dict[int, dict]] = {}
    all_runs: dict[str, tuple[str, int]] = {}
    seen_checkpoints: set[str] = set()
    contract = None
    for cohort, paths in spec.cohorts.items():
        if not paths:
            raise ValueError(f"{cohort}: no evaluation receipts")
        records: dict[int, dict] = {}
        for path in paths:
            run, seed, reference, point = _receipt(manifest.parent / path, spec)
            if contract is not None and reference != contract:
                raise ValueError(
                    f"{path.name}: evaluation panel, protocol or runtime differs"
                )
            contract = reference
            trajectory = records.setdefault(seed, {"run_id": run, "points": []})
            if trajectory["run_id"] != run or all_runs.setdefault(
                run, (cohort, seed)
            ) != (cohort, seed):
                raise ValueError(
                    "reuse of a seed within a cohort or of a run across cohorts"
                )
            if point["checkpoint_sha256"] in seen_checkpoints:
                raise ValueError("a checkpoint receipt was included more than once")
            seen_checkpoints.add(point["checkpoint_sha256"])
            trajectory["points"].append(point)
        for trajectory in records.values():
            points = trajectory["points"]
            points.sort(key=lambda p: p["targets"])
            if [p["targets"] for p in points] != spec.budgets[: len(points)] or any(
                left["step"] >= right["step"] for left, right in pairwise(points)
            ):
                raise ValueError(
                    "each trajectory must follow a contiguous prefix of the exact budget grid in step order"
                )
            for field in ("training_source_sha256", "tokenizer_sha256"):
                if any(p[field] != points[0][field] for p in points):
                    raise ValueError(f"trajectory changes {field}")
            trajectory["acquisition"] = _acquisition(points, spec)
        trajectories[cohort] = records

    baseline, candidate = trajectories[spec.baseline], trajectories[spec.candidate]
    if spec.paired_by_seed and set(baseline) != set(candidate):
        raise ValueError("paired comparison requires the same seed set in both cohorts")
    budgets = []
    for index, target in enumerate(spec.budgets):
        values = {
            cohort: {
                seed: t["points"][index]["value"]
                for seed, t in records.items()
                if len(t["points"]) > index
            }
            for cohort, records in trajectories.items()
        }
        arms = {
            cohort: {
                **_summary(list(by_seed.values())),
                "total_runs": len(trajectories[cohort]),
                "passing_runs": sum(_passes(v, spec) for v in by_seed.values()),
            }
            for cohort, by_seed in values.items()
        }
        row = {"targets": target, "cohorts": arms}
        if spec.paired_by_seed:
            control, treatment = values[spec.baseline], values[spec.candidate]
            matched = sorted(control.keys() & treatment.keys())
            transitions = {
                "fail_to_fail": 0,
                "fail_to_pass": 0,
                "pass_to_fail": 0,
                "pass_to_pass": 0,
            }
            deltas = []
            for seed in matched:
                before = "pass" if _passes(control[seed], spec) else "fail"
                after = "pass" if _passes(treatment[seed], spec) else "fail"
                transitions[f"{before}_to_{after}"] += 1
                deltas.append({"seed": seed, "delta": treatment[seed] - control[seed]})
            row["paired_candidate_minus_baseline"] = {
                **_summary([d["delta"] for d in deltas]),
                "total_pairs": len(baseline),
                "missing_pairs": len(baseline) - len(matched),
                "threshold_transitions": transitions,
                "by_seed": deltas,
            }
        budgets.append(row)
    return {
        "schema_version": 1,
        "kind": "evaluation_distribution",
        "manifest_sha256": manifest_sha,
        "evaluation": spec.evaluation,
        "evaluation_contract": contract,
        "metric": spec.metric,
        "threshold": spec.threshold,
        "direction": spec.direction,
        "baseline": spec.baseline,
        "candidate": spec.candidate,
        "paired_by_seed": spec.paired_by_seed,
        "budgets": budgets,
        "trajectories": {
            cohort: [{"seed": seed, **t} for seed, t in sorted(records.items())]
            for cohort, records in trajectories.items()
        },
    }
