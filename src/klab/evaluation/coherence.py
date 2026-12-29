"""Within-world correctness association, conditional on declared difficulty."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

from klab.canonical import canonical_digest, reject_duplicate_keys

_MAX_BYTES = 16 * 1024**2
_MAX_DRAWS = 20_000


def _summary(rows: list[tuple[bool, ...]]) -> tuple[dict, Fraction, Fraction]:
    total = len(rows)
    slots = len(rows[0])
    histogram = Counter(map(sum, rows))
    marginal = [Fraction(sum(column), total) for column in zip(*rows, strict=True)]
    observed = Fraction(histogram[slots], total)
    lower, upper = math.prod(marginal), min(marginal)
    return (
        {
            "worlds": total,
            "complete_worlds": histogram[slots],
            "complete_world_accuracy": float(observed),
            "correct_member_counts": [histogram[k] for k in range(slots + 1)],
            "slot_accuracy": [float(p) for p in marginal],
            **_excess(observed, lower, upper),
        },
        lower,
        upper,
    )


def _excess(observed: Fraction, lower: Fraction, upper: Fraction) -> dict:
    return {
        "independence_baseline": float(lower),
        "maximum_feasible": float(upper),
        "raw_excess": float(observed - lower),
        "normalized_excess": (
            float((observed - lower) / (upper - lower)) if upper != lower else None
        ),
        "normalized_status": "defined" if upper != lower else "zero_headroom",
    }


def _permutation_null(
    cells: list[list[tuple[bool, ...]]],
    observed: int,
    *,
    expected: Fraction,
    draws: int,
    seed: int,
) -> dict:
    # Within a stratum the surviving rows after each slot form a subset of
    # size k. Intersecting it with a uniformly permuted column of m hits
    # among n rows gives Hypergeometric(m, n - m, k) hits. Sampling this
    # overlap directly preserves the permutation law without a draws x n array.
    rng = np.random.default_rng(seed)
    total = sum(map(len, cells))
    counts = np.zeros(draws, dtype=np.int64)
    for cell in cells:
        first, *rest = (sum(column) for column in zip(*cell, strict=True))
        hits = np.full(draws, first, dtype=np.int64)
        for correct in rest:
            hits = rng.hypergeometric(correct, len(cell) - correct, hits)
        counts += hits
    null_counts = sorted(counts.tolist())
    std = statistics.stdev(null_counts) / total
    lo = null_counts[math.ceil(0.025 * draws) - 1]
    hi = null_counts[math.ceil(0.975 * draws) - 1]
    return {
        "draws": draws,
        "seed": seed,
        "mean": float(expected),
        "simulated_mean": statistics.mean(null_counts) / total,
        "sample_standard_deviation": std,
        "monte_carlo_se_of_mean": std / math.sqrt(draws),
        "central_95_interval": [lo / total, hi / total],
        "p_at_or_above": (1 + sum(x >= observed for x in null_counts)) / (1 + draws),
        "p_at_or_below": (1 + sum(x <= observed for x in null_counts)) / (1 + draws),
    }


def summarize_coherence(
    worlds: dict[str, tuple[bool, ...]],
    *,
    strata: dict[str, str] | None = None,
    draws: int = 999,
    seed: int = 0,
) -> dict:
    """Describe joint correctness; no output semantics or causal claim implied."""
    if type(draws) is not int or not 2 <= draws <= _MAX_DRAWS:
        raise ValueError(f"draws must be an integer from 2 to {_MAX_DRAWS}")
    if type(seed) is not int or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    widths = {len(row) for row in worlds.values()}
    if len(widths) != 1 or min(widths) < 2:
        raise ValueError(
            "worlds must have the same number of at least two ordered slots"
        )
    if any(type(value) is not bool for row in worlds.values() for value in row):
        raise ValueError("slot correctness must be boolean")
    if strata is not None and (
        set(strata) != set(worlds)
        or any(
            not isinstance(s, str) or not s or s != s.strip() for s in strata.values()
        )
    ):
        raise ValueError(
            "declare one nonblank, unpadded source stratum for every selected world"
        )
    cells = defaultdict(list)
    for name, row in sorted(worlds.items()):
        cells[strata[name] if strata is not None else "pooled"].append(row)
    pooled, _, _ = _summary(list(worlds.values()))
    observed = pooled["complete_worlds"]
    total = len(worlds)
    per_stratum = {}
    expected = Fraction(0)
    feasible = Fraction(0)
    for name, rows in sorted(cells.items()):
        summary, lower, upper = _summary(rows)
        per_stratum[name] = summary
        weight = Fraction(len(rows), total)
        expected += weight * lower
        feasible += weight * upper
    return {
        "pooled": pooled,
        "difficulty_adjusted": (
            _excess(Fraction(observed, total), expected, feasible)
            if strata is not None
            else None
        ),
        "strata": per_stratum if strata is not None else {},
        "permutation_null": {
            "basis": "declared_strata" if strata is not None else "pooled_unadjusted",
            **_permutation_null(
                [rows for _, rows in sorted(cells.items())],
                observed,
                expected=expected,
                draws=draws,
                seed=seed,
            ),
        },
    }


def _read(path: Path) -> tuple[dict, str]:
    with path.open("rb") as stream:
        data = stream.read(_MAX_BYTES + 1)
    if len(data) > _MAX_BYTES:
        raise ValueError(f"{path.name}: JSON declaration or receipt exceeds 16 MiB")
    value = json.loads(data, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(value, dict):
        raise TypeError(f"{path.name}: expected a JSON object")
    return value, hashlib.sha256(data).hexdigest()


def score_answer_coherence(
    receipts: list[Path],
    category: str,
    strata_path: Path | None,
    *,
    draws: int,
    seed: int,
) -> dict:
    """Read existing native grouped answer receipts; never load a model."""
    if not receipts or not category.strip():
        raise ValueError("an answer category and at least one receipt are required")
    strata_spec, strata_digest = _read(strata_path) if strata_path else (None, None)
    if strata_spec is not None and (
        type(strata_spec.get("schema_version")) is not int
        or strata_spec["schema_version"] != 1
        or set(strata_spec)
        != {"schema_version", "panel_sha256", "category", "world_strata"}
        or strata_spec["category"] != category
        or not isinstance(strata_spec["world_strata"], dict)
    ):
        raise ValueError("expected a version-1 stratum map for the selected category")

    contract = None
    seen_receipts = set()
    reports = []
    for path in receipts:
        try:
            receipt, digest = _read(path)
            # Preserve raw hashes in reports while ignoring formatting for identity.
            receipt_key = canonical_digest(receipt)
            if receipt_key in seen_receipts:
                raise ValueError("duplicate answer receipt")
            seen_receipts.add(receipt_key)
            if receipt["source"] != "standalone_answers":
                raise ValueError("expected a standalone native answer receipt")
            answers, identity = receipt["answers"], receipt["identity"]
            items = answers["items"]
            correctness = {row["id"]: row["correct"] for row in items}
            if len(correctness) != len(items) or any(
                type(x) is not bool for x in correctness.values()
            ):
                raise ValueError("duplicate or invalid native answer item")
            members_by_world = {}
            used = set()
            worlds = {}
            if not isinstance(answers.get("groups"), dict):
                raise TypeError("answer receipt has no native groups")
            for group in answers["groups"]["items"]:
                if group["category"] != category:
                    continue
                if not isinstance(group["members"], list):
                    raise TypeError("expected an ordered list of member IDs")
                world_id, members = group["id"], tuple(group["members"])
                if (
                    world_id in worlds
                    or used.intersection(members)
                    or len(set(members)) != len(members)
                ):
                    raise ValueError(
                        "selected worlds must have unique IDs and disjoint members"
                    )
                used.update(members)
                outcomes = tuple(correctness[member] for member in members)
                if group["correct"] is not all(outcomes):
                    raise ValueError(
                        "native group verdict does not match item verdicts"
                    )
                worlds[world_id] = outcomes
                members_by_world[world_id] = members

            if not worlds:
                raise ValueError(
                    f"answer receipt has no worlds in category {category!r}"
                )

            current = {
                "panel_sha256": answers["sha256"],
                "protocol": answers["protocol"],
                "max_new_tokens": answers["max_new_tokens"],
                "mode": answers.get("evaluation_mode"),
                "engram_condition": answers.get("lexical_engram"),
                "tool_execution": answers.get("tool_execution"),
                "ordered_world_members": members_by_world,
                "runtime": identity["runtime"],
            }
            if contract is not None and current != contract:
                raise ValueError(
                    "panel, ordered group membership, protocol or runtime differs"
                )
            contract = current
            if (
                strata_spec is not None
                and strata_spec["panel_sha256"] != answers["sha256"]
            ):
                raise ValueError("stratum declaration differs from the receipt panel")
            scores = summarize_coherence(
                worlds,
                strata=strata_spec["world_strata"] if strata_spec else None,
                draws=draws,
                seed=seed,
            )
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(f"{path.name}: {error}") from None
        reports.append({"receipt_sha256": digest, "identity": identity, **scores})
    return {
        "schema_version": 1,
        "kind": "answer_coherence",
        "category": category,
        "panel_sha256": contract["panel_sha256"],
        "strata_sha256": strata_digest,
        "receipts": reports,
    }
