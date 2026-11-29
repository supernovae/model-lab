"""Deterministic verifiers and post-solution overthinking token measurement.

Shared by Reverse Speculative Decoding (``klab data distill-rsd``) and
verifiable-reward RL (``klab rlvr``). Torch-free at import time.
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from klab.tools.parser import parse_assistant_output, validate_tool_call_schema
from klab.tools.protocol import estimate_thinking_tokens

_BOXED_RE = re.compile(r"\\boxed\{([^{}]+)\}")
_NUMBER_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?")
_CODE_FENCE_RE = re.compile(
    r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE
)


@dataclass(frozen=True)
class VerificationResult:
    """Deterministic verification outcome for one candidate completion."""

    passed: bool
    reward: float
    reason: str
    solution_markers: tuple[str, ...] = ()


def _extract_numeric(text: str) -> float | None:
    boxed = _BOXED_RE.findall(text)
    target = boxed[-1] if boxed else text
    matches = _NUMBER_RE.findall(target.replace(",", ""))
    if not matches:
        return None
    try:
        value = float(matches[-1])
    except ValueError:
        return None
    return value if math.isfinite(value) else None


def _extract_python_code(text: str) -> str:
    blocks = _CODE_FENCE_RE.findall(text)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def _format_numeric_markers(expected: float) -> tuple[str, ...]:
    markers = [str(expected)]
    if float(expected).is_integer():
        markers.append(str(int(expected)))
    return tuple(dict.fromkeys(markers))


def verify_completion(
    text: str,
    verifier: dict[str, Any],
    *,
    tools: Sequence[dict[str, Any]] = (),
) -> VerificationResult:
    """Evaluate ``text`` against a deterministic ``verifier`` specification.

    Supported verifier kinds:
    - ``exact``: exact match on parsed assistant ``content``.
    - ``substring``: substring presence in parsed assistant ``content``.
    - ``numeric``: final ``\\boxed{...}`` or last finite number within ``tol``.
    - ``tool_ast``: schema-valid parsed tool calls matching ``expected_calls``.
    - ``python_test``: isolated Python subprocess running extracted code + ``tests``.
    """
    parsed = parse_assistant_output(text)
    if parsed.think_leakage:
        return VerificationResult(False, 0.0, "think_leakage")

    kind = str(verifier.get("kind", "")).strip()
    if kind == "exact":
        expected = str(verifier.get("expected", "")).strip()
        case_sensitive = bool(verifier.get("case_sensitive", True))
        actual = parsed.content.strip()
        ok = (
            actual == expected if case_sensitive else actual.lower() == expected.lower()
        )
        return VerificationResult(
            ok,
            1.0 if ok else 0.0,
            "ok" if ok else "exact_mismatch",
            solution_markers=(expected,) if expected else (),
        )

    if kind == "substring":
        expected = str(verifier.get("expected", ""))
        case_sensitive = bool(verifier.get("case_sensitive", True))
        haystack = parsed.content if case_sensitive else parsed.content.lower()
        needle = expected if case_sensitive else expected.lower()
        ok = bool(needle) and needle in haystack
        return VerificationResult(
            ok,
            1.0 if ok else 0.0,
            "ok" if ok else "substring_missing",
            solution_markers=(expected,) if expected else (),
        )

    if kind == "numeric":
        expected_val = float(verifier["expected"])
        tol = float(verifier.get("tol", 1e-6))
        actual_val = _extract_numeric(parsed.content)
        ok = actual_val is not None and abs(actual_val - expected_val) <= tol
        return VerificationResult(
            ok,
            1.0 if ok else 0.0,
            "ok" if ok else "numeric_mismatch",
            solution_markers=_format_numeric_markers(expected_val),
        )

    if kind == "tool_ast":
        expected_calls = verifier.get("expected_calls")
        if not isinstance(expected_calls, list):
            raise ValueError("tool_ast verifier requires expected_calls list")
        markers: list[str] = []
        expected_ast: list[tuple[str, dict[str, Any]]] = []
        for item in expected_calls:
            name = str(item["name"])
            args = dict(item.get("arguments") or {})
            expected_ast.append((name, args))
            markers.append(name)
            for value in args.values():
                if isinstance(value, (str, int, float, bool)):
                    markers.append(str(value))
        if parsed.invalid_tool_blocks:
            return VerificationResult(
                False, 0.0, "invalid_tool_json", tuple(dict.fromkeys(markers))
            )
        if tools:
            for call in parsed.tool_calls:
                valid, err = validate_tool_call_schema(call, tools)
                if not valid:
                    return VerificationResult(
                        False,
                        0.0,
                        f"schema_invalid:{err}",
                        tuple(dict.fromkeys(markers)),
                    )
        emitted_ast = [(c.name, dict(c.arguments)) for c in parsed.tool_calls]
        ok = emitted_ast == expected_ast
        return VerificationResult(
            ok,
            1.0 if ok else 0.0,
            "ok" if ok else "tool_ast_mismatch",
            solution_markers=tuple(dict.fromkeys(markers)),
        )

    if kind == "python_test":
        tests = str(verifier.get("tests", ""))
        timeout = float(verifier.get("timeout_seconds", 3.0))
        code = _extract_python_code(parsed.content)
        if not code:
            return VerificationResult(False, 0.0, "empty_code")
        script = f"{code}\n\n{tests}\n"
        try:
            completed = subprocess.run(
                [sys.executable, "-I", "-S", "-c", script],
                env={},
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired:
            return VerificationResult(False, 0.0, "python_test_timeout")
        ok = completed.returncode == 0
        # Use non-empty return line(s) as solution markers when measuring overthinking.
        return_lines = [
            line.strip()
            for line in code.splitlines()
            if line.strip().startswith("return ")
        ]
        return VerificationResult(
            ok,
            1.0 if ok else 0.0,
            "ok" if ok else "python_test_failed",
            solution_markers=tuple(return_lines[-1:]),
        )

    raise ValueError(
        f"unsupported verifier kind {kind!r}; expected one of "
        "('exact', 'substring', 'numeric', 'tool_ast', 'python_test')"
    )


def _find_marker_end(text: str, marker: str) -> int:
    """Return end index of the first boundary-respecting match of ``marker`` in ``text``, or -1."""
    prefix = r"(?<!\w)" if marker and marker[0].isalnum() else ""
    suffix = r"(?!\w)" if marker and marker[-1].isalnum() else ""
    match = re.search(prefix + re.escape(marker) + suffix, text, flags=re.IGNORECASE)
    return match.end() if match is not None else -1


def count_post_solution_think_tokens(
    text: str,
    solution_markers: Sequence[str],
    *,
    require_all_markers: bool = False,
    tokenizer: Any = None,
) -> tuple[int, int]:
    """Count redundant thinking tokens generated *after* the solution was determined.

    Returns ``(post_solution_tokens, total_think_tokens)``.
    Early exploratory reasoning tokens *before* the verified answer or tool call
    is first determined inside ``<|think_start|>...<|think_end|>`` are NEVER
    counted as post-solution overthinking.
    """
    parsed = parse_assistant_output(text)
    reasoning = parsed.reasoning or ""
    if not reasoning.strip():
        return 0, 0
    total_tokens = estimate_thinking_tokens(reasoning, tokenizer=tokenizer)
    non_empty = [m for m in solution_markers if m]
    if not non_empty:
        return 0, total_tokens

    if require_all_markers:
        # Tool call is determined only once the tool name AND all required args appear.
        end_positions: list[int] = []
        for marker in non_empty:
            end_pos = _find_marker_end(reasoning, marker)
            if end_pos < 0:
                return 0, total_tokens
            end_positions.append(end_pos)
        cut = max(end_positions)
    else:
        # Answer is determined at the earliest occurrence of any canonical marker.
        best_cut: int | None = None
        for marker in non_empty:
            end_pos = _find_marker_end(reasoning, marker)
            if end_pos >= 0 and (best_cut is None or end_pos < best_cut):
                best_cut = end_pos
        if best_cut is None:
            return 0, total_tokens
        cut = best_cut

    tail = reasoning[cut:].strip()
    if not tail:
        return 0, total_tokens
    post_tokens = estimate_thinking_tokens(tail, tokenizer=tokenizer)
    return min(post_tokens, total_tokens), total_tokens
