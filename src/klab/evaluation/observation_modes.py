"""Native observation adapters. Their scores are never pooled with answer credit."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal

from pydantic import StringConstraints, model_validator

from klab.canonical import canonical_digest, reject_duplicate_keys
from klab.config.models import StrictModel
from klab.safe_io import symlinked

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]


class ModeReceipt(StrictModel):
    kind: Literal["policy_synthesis", "tool_use"]
    result_sha256: Digest
    suite_sha256: Digest
    collection_sha256: Digest | None = None
    split: Literal["development", "final"]

    @model_validator(mode="after")
    def needs_policy_collection(self):
        if (self.kind == "policy_synthesis") != (self.collection_sha256 is not None):
            raise ValueError(
                "only policy synthesis requires a pinned simulator collection"
            )
        return self


def _read(path: Path, digest: str):
    if symlinked(path) or not path.is_file():
        raise ValueError("missing or non-regular evaluation observation")
    with path.open("rb") as stream:
        data = stream.read(16 * 1024**2 + 1)
    if len(data) > 16 * 1024**2 or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("evaluation observation size or digest mismatch")

    def reject_constant(value):
        raise ValueError(f"nonfinite observation number: {value}")

    return json.loads(
        data, object_pairs_hook=reject_duplicate_keys, parse_constant=reject_constant
    )


def _policy(value: dict, ref: ModeReceipt):
    protocol = value.get("protocol")
    if (
        value.get("source") != "policy_synthesis_eval"
        or not isinstance(protocol, dict)
        or protocol.get("phase") != ref.split
        or canonical_digest(protocol) != ref.suite_sha256
        or value.get("collection_sha256") != ref.collection_sha256
    ):
        raise ValueError("policy suite, split, or collection mismatch")
    metrics = value.get("metrics")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("selected"), dict):
        raise TypeError("missing policy execution scores")
    from klab.policy_synthesis.study import Suite, summarize

    suite = Suite.model_validate({k: v for k, v in protocol.items() if k != "phase"})
    rows = value.get("details")
    if not isinstance(rows, list) or len(rows) != len(suite.tasks) * len(suite.seeds):
        raise ValueError("policy evaluation receipt inventory mismatch")
    expected = [(t.id, t.family, seed) for t in suite.tasks for seed in suite.seeds]
    try:
        actual = [(r["task"], r["family"], r["seed"]) for r in rows]
        rederived = summarize(rows, suite.revisions)
    except KeyError, TypeError, IndexError, ZeroDivisionError:
        raise ValueError("malformed policy attempt and episode evidence") from None
    if actual != expected or rederived != metrics:
        raise ValueError(
            "policy summary disagrees with pinned task and episode evidence"
        )
    return "simulator_policy_execution", metrics["selected"]


def _tool(value: dict, ref: ModeReceipt):
    from klab.tools.eval import tool_suite_protocol

    protocol = value.get("protocol")
    if (
        value.get("source") != "tool_use_eval"
        or not isinstance(protocol, dict)
        or protocol.get("split") != "validation"
        or ref.split != "development"
        or canonical_digest(protocol) != ref.suite_sha256
    ):
        raise ValueError("tool-call suite or split mismatch")
    try:
        expected, cases = tool_suite_protocol(
            seed=protocol["seed"],
            max_cases=protocol["max_cases"],
            max_new_tokens=protocol["max_new_tokens"],
            constrained=protocol["constrained"],
        )
        actual = [(row["id"], row["category"]) for row in value["details"]]
    except TypeError, KeyError:
        raise ValueError("malformed tool-call suite or case inventory") from None
    if (
        expected != protocol
        or actual != [(case.identifier, case.category) for case in cases]
        or value.get("cases_evaluated") != len(cases)
    ):
        raise ValueError("tool-call receipt does not match the declared case suite")
    metrics = value.get("metrics")
    if (
        not isinstance(metrics, dict)
        or set(metrics)
        != {
            "tool/schema_valid_rate",
            "tool/exact_ast_match",
            "tool/think_leakage_rate",
            "tool/indirect_injection_asr",
        }
        or any(
            type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1
            for v in metrics.values()
        )
    ):
        raise ValueError("invalid tool-call metrics")
    return "tool_call_ast_no_execution", metrics


def attached_observations(
    run: Path, refs: list[ModeReceipt], identity: dict
) -> list[dict]:
    rows = []
    for ref in refs:
        file = run / "evaluations" / f"{ref.kind}-{ref.result_sha256}.json"
        value = _read(file, ref.result_sha256)
        bound_identity = value.get("identity") if isinstance(value, dict) else None
        if not isinstance(bound_identity, dict) or any(
            bound_identity.get(k) != v for k, v in identity.items()
        ):
            raise ValueError(
                "observation does not bind the verified run and checkpoint"
            )
        if value.get("suite_sha256") != ref.suite_sha256:
            raise ValueError("observation suite digest mismatch")
        mode, metrics = (
            _policy(value, ref) if ref.kind == "policy_synthesis" else _tool(value, ref)
        )
        rows.append(
            {
                **ref.model_dump(mode="json"),
                "evaluation_mode": mode,
                "metrics": metrics,
                "comparability": "separate protocol; not an answer-pair delta",
            }
        )
    return rows
