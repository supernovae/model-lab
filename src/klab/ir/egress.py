"""Context-wiped egress formatter and hard Zero-Identity Lexicon Filter."""

from __future__ import annotations

import re

from klab.ir.ast import VerifiedTrace, format_number

# Prohibited persona/identity tokens, pronouns, apologies, and conversational filler.
_FORBIDDEN_WORD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "first_second_person_pronoun",
        re.compile(
            r"\b(?:i|me|my|mine|myself|we|us|our|ours|ourselves|"
            r"you|your|yours|yourself|yourselves|"
            r"i'm|i've|i'll|i'd|you're|you've|you'll|you'd|"
            r"we're|we've|we'll|we'd)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "apology",
        re.compile(r"\b(?:sorry|apologize|apologies|apology|regret)\b", re.IGNORECASE),
    ),
    (
        "conversational_filler",
        re.compile(
            r"\b(?:hello|hi|hey|please|thanks|thank|sure|certainly|assistant)\b"
            r"|of\s+course|as\s+an\s+ai|happy\s+to|glad\s+to",
            re.IGNORECASE,
        ),
    ),
    (
        "chatml_or_persona_marker",
        re.compile(
            r"<\|im_start\|>|<\|im_end\|>|<\|start_header_id\|>|<\|eot_id\|>",
            re.IGNORECASE,
        ),
    ),
)

_FORBIDDEN_ANY_PATTERN: re.Pattern[str] = re.compile(
    "|".join(f"(?:{pattern.pattern})" for _, pattern in _FORBIDDEN_WORD_PATTERNS),
    re.IGNORECASE,
)


def has_zero_identity_violation(text: str) -> bool:
    """Fast single-pass check returning True if ``text`` matches any forbidden pattern."""
    return _FORBIDDEN_ANY_PATTERN.search(text) is not None


def _fmt(val: float | str) -> str:
    if isinstance(val, str):
        return val
    if isinstance(val, float) and val != 0.0 and abs(val) < 1e-5:
        return f"{val:.12g}"
    return format_number(val)


def format_egress_input(trace: VerifiedTrace) -> str:
    """Render ONLY ``VerifiedTrace`` into the context-wiped ``[EGRESS]`` prompt.

    By contract, raw user prompt text never enters this function or the
    resulting egress context window.
    """
    if not isinstance(trace, VerifiedTrace):
        raise TypeError("format_egress_input requires a VerifiedTrace instance")
    lines = [
        "<|trace|>",
        f"status={trace.status}",
        f"schema={trace.schema_id}",
    ]
    for step in trace.steps:
        lines.append(f"step={step.op}:{step.detail}->{step.result}")
    if trace.status == "OK":
        emitted = "; ".join(f"{name} = {_fmt(val)}" for name, val in trace.outputs)
        lines.append(f"emit: {emitted}")
    elif trace.status == "PLAN_READY":
        if trace.plan_diff is None:
            raise ValueError("PLAN_READY trace requires plan_diff")
        diff = trace.plan_diff
        lines.append(f"plan_table: {diff.table}")
        lines.append(f"plan_key: {diff.key_val}")
        lines.append(f"plan_field: {diff.field}")
        lines.append(f"plan_before: {_fmt(diff.before)}")
        lines.append(f"plan_after: {_fmt(diff.after)}")
        if diff.delta is not None:
            lines.append(f"plan_delta: {_fmt(diff.delta)}")
    elif trace.status == "HALT_CLARIFY":
        lines.append("<|halt_clarify|>")
        lines.append(f"missing: {', '.join(trace.halt_missing)}")
        lines.append(f"candidate_ops: {', '.join(trace.halt_candidate_ops)}")
    elif trace.status == "HALT_RESIDUAL":
        lines.append("<|halt_clarify|>")
        lines.append(f"residual_span: {trace.halt_residual_span}")
    elif trace.status == "OUT_OF_SCOPE":
        lines.append("<|out_of_scope|>")
        lines.append(f"concept: {trace.out_of_scope_concept}")
    lines.append("<|egress|>")
    return "\n".join(lines) + "\n"


def check_zero_identity_lexicon(
    text: str, *, ignore_quoted_span: str | None = None
) -> tuple[str, ...]:
    """Return every zero-identity violation found in ``text`` (empty tuple = pass).

    When ``ignore_quoted_span`` is set (e.g. a verbatim user-authored
    ``HALT_RESIDUAL`` constraint echoed after ``": "`` or inside double quotes),
    at most one exact delimited occurrence is masked before scanning so verbatim
    user phrasing does not trigger false rejections while any forbidden token
    outside that verbatim span is still strictly caught.
    """
    scan_text = text
    if ignore_quoted_span:
        anchored_dot = f"unmapped constraint: {ignore_quoted_span}."
        anchored_tail = f"unmapped constraint: {ignore_quoted_span}"
        quoted = f'"{ignore_quoted_span}"'
        if anchored_dot in scan_text:
            scan_text = scan_text.replace(anchored_dot, "unmapped constraint: .", 1)
        elif scan_text.endswith(anchored_tail):
            scan_text = scan_text[: -len(anchored_tail)] + "unmapped constraint: "
        elif quoted in scan_text:
            scan_text = scan_text.replace(quoted, '""', 1)
    if _FORBIDDEN_ANY_PATTERN.search(scan_text) is None:
        return ()
    violations: list[str] = []
    for label, pattern in _FORBIDDEN_WORD_PATTERNS:
        for match in pattern.finditer(scan_text):
            violations.append(f"{label}:{match.group(0)!r}")
    return tuple(violations)


def require_zero_identity(text: str, *, ignore_quoted_span: str | None = None) -> None:
    """Raise ``ValueError`` if ``text`` violates the Zero-Identity Lexicon Filter."""
    violations = check_zero_identity_lexicon(
        text, ignore_quoted_span=ignore_quoted_span
    )
    if violations:
        raise ValueError(
            "Zero-Identity Lexicon Filter rejected text: " + ", ".join(violations)
        )


def render_canonical_egress(trace: VerifiedTrace) -> str:
    """Deterministic pronoun-free declarative English target for ``VerifiedTrace``."""
    ignore_span: str | None = None
    if trace.status == "OK":
        parts = [f"{name} = {_fmt(val)}" for name, val in trace.outputs]
        text = f"Result ({trace.schema_id}): " + "; ".join(parts) + "."
    elif trace.status == "PLAN_READY":
        if trace.plan_diff is None:
            raise ValueError("PLAN_READY trace requires plan_diff")
        diff = trace.plan_diff
        delta_part = f" (delta {_fmt(diff.delta)})" if diff.delta is not None else ""
        text = (
            f"Plan ready ({diff.table}): set {diff.key_val} {diff.field} "
            f"from {_fmt(diff.before)} to {_fmt(diff.after)}{delta_part}; "
            f"awaiting approval."
        )
    elif trace.status == "HALT_CLARIFY":
        missing = ", ".join(trace.halt_missing)
        ops = ", ".join(trace.halt_candidate_ops)
        text = f"Clarification required: missing {missing}; candidate ops {ops}."
    elif trace.status == "HALT_RESIDUAL":
        ignore_span = trace.halt_residual_span
        text = f"Residual halt: unmapped constraint: {trace.halt_residual_span}."
    else:
        text = f"Out of scope: {trace.out_of_scope_concept}."
    require_zero_identity(text, ignore_quoted_span=ignore_span)
    return text
