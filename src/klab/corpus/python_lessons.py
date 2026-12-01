"""Compile source-grounded Python lesson pairs without executing inputs as code."""

from __future__ import annotations

from collections import deque
from hashlib import sha256
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field

from klab.canonical import canonical_digest, canonical_json
from klab.config.models import StrictModel
from klab.corpus.relation_sources import Identifier, PinnedRows

Int = Annotated[int, Field(strict=True, ge=-1_000_000, le=1_000_000)]
Op = Literal[
    "map-double",
    "filter-positive",
    "iterator",
    "stack",
    "queue",
    "dict",
    "generator",
    "function",
    "recursion",
]
_MAX_DECLARATION = 2 * 1024**2


class Case(StrictModel):
    id: Identifier
    family: Identifier
    operation: Op
    initial: Annotated[tuple[Int, ...], Field(min_length=1, max_length=32)]
    counterfactual: Annotated[tuple[Int, ...], Field(min_length=1, max_length=32)]


class LessonSpec(StrictModel):
    assertions: PinnedRows
    cases: Annotated[tuple[Case, ...], Field(min_length=1, max_length=4096)]


_RULES = {
    "map-double": ("map", "transforms-items-with", "function"),
    "filter-positive": ("filter", "selects-by-truth-of", "function"),
    "iterator": ("iterator", "can-reach-state", "exhausted"),
    "stack": ("stack", "retrieval-order", "lifo"),
    "queue": ("queue", "retrieval-order", "fifo"),
    "dict": ("dict", "uses-for-key-lookup", "hashing"),
    "generator": ("generator", "implements", "iterator"),
    "function": ("function-definition", "binds-name-to", "function"),
    "recursion": ("recursion-limit", "bounds", "recursion"),
}


def _observe(operation: Op, values: tuple[int, ...]):
    if operation == "map-double":
        return list(map(lambda x: x * 2, values))
    if operation == "filter-positive":
        return list(filter(lambda x: x > 0, values))
    if operation == "iterator":
        iterator = iter(values)
        return [list(iterator), list(iterator)]
    if operation == "stack":
        stack = list(values)
        return [stack.pop() for _ in values]
    if operation == "queue":
        queue = deque(values)
        return [queue.popleft() for _ in values]
    if operation == "dict":
        counts: dict[int, int] = {}
        for value in values:
            counts[value] = counts.get(value, 0) + 1
        return sorted(counts.items())
    if operation == "generator":
        return list(value * value for value in values)
    if operation == "function":

        def offset(value):
            return value + 1

        return [offset(value) for value in values]
    if operation == "recursion":

        def total(items):
            return 0 if not items else items[0] + total(items[1:])

        return total(values)
    raise ValueError(f"unknown operation: {operation}")


_PROGRAMS = {
    "generator": "result = list(value * value for value in values)",
    "function": "def offset(value):\n    return value + 1\n"
    "result = [offset(value) for value in values]",
    "recursion": "def total(items):\n"
    "    return 0 if not items else items[0] + total(items[1:])\n"
    "result = total(values)",
    "map-double": "list(map(lambda x: x * 2, values))",
    "filter-positive": "list(filter(lambda x: x > 0, values))",
    "iterator": "it = iter(values)\nresult = [list(it), list(it)]",
    "stack": "stack = list(values)\nresult = [stack.pop() for _ in values]",
    "queue": "from collections import deque\nqueue = deque(values)\n"
    "result = [queue.popleft() for _ in values]",
    "dict": "counts = {}\nfor value in values:\n"
    "    counts[value] = counts.get(value, 0) + 1\nresult = sorted(counts.items())",
}


def _source_key(row):
    if not isinstance(row, dict) or row.get("claim_class") != "explicit":
        return None
    value = row.get("value")
    if not isinstance(value, dict) or value.get("kind") != "entity":
        return None
    parts = (row.get("subject"), row.get("predicate"), value.get("id"))
    if not all(isinstance(part, str) for part in parts):
        return None
    return parts


def compile_lessons(declaration: Path, output: Path) -> dict:
    """Produce ordered, pair-aligned reference and lesson renders with lineage."""
    with declaration.open("rb") as stream:
        raw = stream.read(_MAX_DECLARATION + 1)
    if len(raw) > _MAX_DECLARATION:
        raise ValueError("lesson declaration exceeds byte limit")
    spec = LessonSpec.model_validate_json(raw)
    if spec.assertions.max_rows > 8192 or spec.assertions.max_record_bytes > 1024**2:
        raise ValueError("lesson evidence exceeds supported bounds")
    evidence = {}
    for item in spec.assertions.rows(declaration.parent):
        row = item.value
        key = _source_key(row)
        if key is not None and isinstance(row.get("source_id"), str):
            evidence.setdefault(key, []).append(row)

    seen = set()
    pairs = []
    for case in spec.cases:
        if case.id in seen:
            raise ValueError(f"duplicate lesson ID: {case.id}")
        seen.add(case.id)
        rule = _RULES[case.operation]
        key = tuple(f"python:{part}" for part in rule)
        sources = evidence.get(key, [])
        if not sources:
            raise ValueError(f"missing required reviewed evidence for {case.id}: {key}")
        initial = _observe(case.operation, case.initial)
        alternative = _observe(case.operation, case.counterfactual)
        if initial == alternative:
            raise ValueError(f"mutation does not change the answer: {case.id}")
        program = _PROGRAMS[case.operation]
        fact = f"{rule[0]} {rule[1].replace('-', ' ')} {rule[2]}"
        before = repr(list(case.initial))
        other = repr(list(case.counterfactual))
        pairs.append(
            {
                "id": case.id,
                "family": case.family,
                "operation": case.operation,
                "program_shape": case.operation,
                "evidence": sorted({row["source_id"] for row in sources}),
                "assertion_digests": sorted({canonical_digest(row) for row in sources}),
                "reference": (
                    f"{fact}. Given the following Python code:\n{program}\n"
                    f"For values {before}, the result is {initial!r}. "
                    f"For values {other}, the result is {alternative!r}."
                ),
                "lesson": (
                    f"Rule: {fact}\nPython:\n{program}\n"
                    f"Input: {before}\nOutcome: {initial!r}\n"
                    f"Counterfactual input: {other}\nOutcome: {alternative!r}"
                ),
            }
        )
    payload = b"".join(canonical_json(pair) + b"\n" for pair in pairs)
    with output.open("xb") as stream:
        stream.write(payload)
    return {
        "path": str(output),
        "sha256": sha256(payload).hexdigest(),
        "pairs": len(pairs),
        "families": len({case.family for case in spec.cases}),
        "evidence_sha256": spec.assertions.sha256,
    }
