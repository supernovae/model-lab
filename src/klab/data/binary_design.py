"""Small CPU instrument for identifiability in binary experimental designs."""

from __future__ import annotations

import hashlib
import itertools
import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np


def _integer(value, low, high, label):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{label} must be an integer in [{low}, {high}]")
    return value


def _keys(value, required, label):
    if not isinstance(value, dict) or value.keys() != set(required):
        raise ValueError(f"{label} must declare exactly: {', '.join(required)}")


def _sequence(values, label, maximum):
    if not isinstance(values, list) or len(values) > maximum:
        raise ValueError(f"{label} must be a list of at most {maximum} items")
    return values


def _term(value, variables):
    term = tuple(
        _integer(i, 0, variables - 1, "term index")
        for i in _sequence(value, "term", variables)
    )
    if term != tuple(sorted(set(term))):
        raise ValueError("term indices must be distinct and sorted")
    return term


def _basis(variables, extra):
    return [
        (),
        *itertools.combinations(range(variables), 1),
        *itertools.combinations(range(variables), 2),
        *extra,
    ]


def _informative(matrix, masks, budget):
    """Greedily maximize residual row norm with lowest-mask tie breaks."""
    rows = matrix[masks].copy()
    available = np.ones(len(masks), dtype=bool)
    chosen = []
    for _ in range(budget):
        norms = np.einsum("ij,ij->i", rows, rows)
        best = norms[available].max()
        i = int(np.flatnonzero(available & (norms >= best - 1e-12))[0])
        available[i] = False
        chosen.append(int(masks[i]))
        if best > 1e-20:
            q = rows[i] / np.sqrt(norms[i])
            rows -= (rows @ q)[:, None] * q
    return chosen


def _condition(singular, rank, columns):
    if rank != columns:
        return None
    ratio = float(singular[0] / singular[-1])
    return ratio if np.isfinite(ratio) else None


def _fit(matrix, observations, train, test, truth, oracle_coefficients=None):
    fit, _, rank, singular = np.linalg.lstsq(matrix[train], observations, rcond=None)
    error = matrix[test] @ fit - truth
    result = {
        "design_columns": matrix.shape[1],
        "rank": int(rank),
        "condition": _condition(singular, rank, matrix.shape[1]),
        "rmse": _rmse(error),
    }
    if oracle_coefficients is not None and rank == matrix.shape[1]:
        result["coefficient_rmse"] = _rmse(fit - oracle_coefficients)
    return result


def _rmse(error):
    return float(np.linalg.norm(error) / np.sqrt(len(error)))


def analyze(spec: dict) -> dict[str, Any]:
    """Compare equal-observation designs on an explicitly untouched holdout."""
    start = perf_counter()
    _keys(
        spec, ("variables", "budget", "seeds", "test_masks", "terms", "worlds"), "study"
    )
    variables = _integer(spec["variables"], 2, 8, "variables")
    count = 1 << variables
    raw_test = _sequence(spec["test_masks"], "test_masks", count - 1)
    test = sorted({_integer(i, 0, count - 1, "test mask") for i in raw_test})
    if not test or len(test) != len(raw_test):
        raise ValueError("test masks must be nonempty and unique")
    test_set = set(test)
    pool = [i for i in range(count) if i not in test_set]
    restricted = [i for i in pool if i % 2 == 0]
    budget = _integer(spec["budget"], 1, len(restricted), "budget")
    seeds = [
        _integer(i, 0, (1 << 32) - 1, "seed")
        for i in _sequence(spec["seeds"], "seeds", 16)
    ]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be nonempty and unique")
    extra = [_term(t, variables) for t in _sequence(spec["terms"], "terms", 16)]
    if any(len(t) < 3 for t in extra) or len(set(extra)) != len(extra):
        raise ValueError("additional terms must be unique and of order at least three")
    terms = _basis(variables, sorted(extra))

    signs = 2 * ((np.arange(count)[:, None] >> np.arange(variables)) & 1) - 1
    matrix = np.column_stack(
        [np.prod(signs[:, list(t)], axis=1, dtype=float) for t in terms]
    )
    worlds = []
    for world in _sequence(spec["worlds"], "worlds", 16):
        kind = world.get("kind") if isinstance(world, dict) else None
        if kind not in ("independent", "polynomial"):
            raise ValueError("world kind must be independent or polynomial")
        _keys(
            world,
            ("name", "kind")
            if kind == "independent"
            else ("name", "kind", "coefficients"),
            "world",
        )
        name = world["name"]
        if not isinstance(name, str) or not name or len(name) > 64:
            raise ValueError(
                "world name must be a nonempty string of at most 64 characters"
            )
        coefficients = None
        if kind == "polynomial":
            coefficients = np.zeros(len(terms), dtype=float)
            seen = set()
            for item in _sequence(world["coefficients"], "coefficients", len(terms)):
                _keys(item, ("term", "value"), "coefficient")
                term = _term(item["term"], variables)
                value = item["value"]
                if term in seen or term not in terms:
                    raise ValueError(
                        "coefficient terms must be unique and in the design"
                    )
                if type(value) not in (int, float) or not -1e6 <= value <= 1e6:
                    raise ValueError("coefficient must be a number in [-1e6, 1e6]")
                seen.add(term)
                coefficients[terms.index(term)] = value
        worlds.append((name, coefficients))
    if not worlds or len({w[0] for w in worlds}) != len(worlds):
        raise ValueError("world names must be nonempty and unique")

    informative = _informative(matrix, pool, budget)
    missing_bit = _informative(matrix, restricted, budget)
    additive = matrix[:, : 1 + variables]
    runs = []
    for seed in seeds:
        random = np.random.default_rng(np.random.SeedSequence([seed, 0]))
        sampled = sorted(
            int(i) for i in random.choice(pool, size=budget, replace=False)
        )
        for index, (name, coefficients) in enumerate(worlds):
            truth = (
                np.random.default_rng(np.random.SeedSequence([seed, 1, index])).normal(
                    size=count
                )
                if coefficients is None
                else matrix @ coefficients
            )
            cases = {}
            for design, train in (
                ("random", sampled),
                ("informative", informative),
                ("restricted", missing_bit),
            ):
                observations = truth[train]
                observed = dict(zip(train, observations, strict=True))
                fallback = observations.mean()
                prediction = np.array([observed.get(i, fallback) for i in test])
                cases[design] = {
                    "train_masks": train,
                    "observations": len(train),
                    "lookup_rmse": _rmse(prediction - truth[test]),
                    "additive": _fit(additive, observations, train, test, truth[test]),
                    "interaction": _fit(
                        matrix, observations, train, test, truth[test], coefficients
                    ),
                    "oracle_rmse": _rmse(truth[test] - truth[test]),
                }
            runs.append({"seed": seed, "world": name, "designs": cases})
    return {
        "format": "binary-design-v1",
        "configuration_count": count,
        "design_columns": len(terms),
        "basis_terms": terms,
        "test_masks": test,
        "runs": runs,
        "numpy_version": np.__version__,
        "elapsed_seconds": perf_counter() - start,
    }


def command(study: Path, output: Path) -> None:
    try:
        if study.stat().st_size > 65536:
            raise ValueError("study JSON exceeds 64 KiB")
        source = study.read_bytes()
        if len(source) > 65536:
            raise ValueError("study JSON exceeds 64 KiB")
        report = analyze(json.loads(source))
        report["study_sha256"] = hashlib.sha256(source).hexdigest()
        data = json.dumps(report, allow_nan=False, indent=2, sort_keys=True) + "\n"
        with output.open("x", encoding="utf-8") as target:
            target.write(data)
    except (OSError, ValueError) as error:
        raise SystemExit(f"klab data binary-design: {error}") from error
    print(output)
