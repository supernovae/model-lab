"""Domain-agnostic Step-Function Workflow Normalization & Verified Trace Export.

Normalizes multi-step execution errors into concise, single-line Markov feedback
lines (``feedback <CODE>(<backend>.<op>, <target>, <1-line detail <= 200 chars>)``)
and exports verified single-step transitions into content-addressed, Rust-checked,
ByteLevel-aligned ``zero_transducer_v1`` training records without raw chat logs
or multi-line traceback sprawl.

Contains zero neural weights and zero domain-vertical strings.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from klab.canonical import canonical_digest
from klab.ir.ast import ExecutionError, HaltResidual, IrFormat
from klab.ir.egress import require_zero_identity
from klab.ir.parser import lint_ir_bytelevel_alignment

_MAX_DETAIL_CHARS = 200
_CONTROL_WS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_MULTI_WS_RE = re.compile(r"\s+")
_PYTEST_FAILED_RE = re.compile(r"^FAILED\s+(\S+)(?:\s+-\s+(.+))?$")
_PYTEST_ASSERT_RE = re.compile(r"^E\s+(?:AssertionError:\s+)?(assert\s+.+)$")
_PYTEST_EXC_RE = re.compile(r"^E\s+([A-Za-z_][A-Za-z0-9_.]*(?::\s*.*)?)$")
_RUFF_CODE_RE = re.compile(r"([A-Z]{1,4}\d{3,4})\s+(.+)")
_SYNTAX_LINE_RE = re.compile(r"(SyntaxError[^;\n]*)")


def _sanitize_single_line(
    raw: str,
    *,
    max_len: int = _MAX_DETAIL_CHARS,
    escape_parens: bool = True,
) -> str:
    """Collapse newlines/control chars to single spaces and cap at ``max_len`` chars."""
    text = _CONTROL_WS_RE.sub(" ", str(raw))
    text = _MULTI_WS_RE.sub(" ", text).strip()
    if escape_parens:
        # Keep parentheses balanced/non-confusing inside feedback CODE(b.op, tgt, detail).
        text = text.replace(")", "]").replace("(", "[")
    if len(text) > max_len:
        text = text[: max_len - 3].rstrip() + "..."
    return text or "check failed"


@dataclass(frozen=True, slots=True)
class NormalizedStepFeedback:
    """Concise, deterministic single-line Markov feedback for a failed step."""

    code: str
    backend: str
    op: str
    target: str
    detail: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "code", str(self.code).strip().upper() or "ERROR")
        object.__setattr__(self, "backend", str(self.backend).strip() or "unknown")
        object.__setattr__(self, "op", str(self.op).strip() or "UNKNOWN")
        object.__setattr__(
            self,
            "target",
            _sanitize_single_line(
                str(self.target).strip() or ".", max_len=120, escape_parens=False
            ),
        )
        object.__setattr__(
            self,
            "detail",
            _sanitize_single_line(
                self.detail, max_len=_MAX_DETAIL_CHARS, escape_parens=False
            ),
        )

    def render(self) -> str:
        """Render exact 1-line feedback token suitable for Markov step prompts."""
        return f"feedback {self.code}({self.backend}.{self.op}, {self.target}, {self.detail})"

    def to_dict(self) -> dict[str, str]:
        return {
            "format": "klab-step-feedback-v1",
            "code": self.code,
            "backend": self.backend,
            "op": self.op,
            "target": self.target,
            "detail": self.detail,
            "line": self.render(),
        }


def _extract_pytest_reason(stdout: str, stderr: str, summary: str) -> str:
    """Extract concise 1-line pytest assertion delta (``assert actual == expected``) or exception."""
    combined = f"{stdout}\n{stderr}"
    failed_test = ""
    failed_tail = ""
    assert_delta = ""
    exc_line = ""
    for raw_ln in combined.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m_assert = _PYTEST_ASSERT_RE.match(ln)
        if m_assert and not assert_delta:
            assert_delta = m_assert.group(1).strip()
            continue
        m_exc = _PYTEST_EXC_RE.match(ln)
        if m_exc and not exc_line:
            cand_exc = m_exc.group(1).strip()
            if cand_exc != "AssertionError":
                exc_line = cand_exc
            continue
        m_fail = _PYTEST_FAILED_RE.match(ln)
        if m_fail and not failed_test:
            failed_test = m_fail.group(1)
            if m_fail.group(2):
                failed_tail = m_fail.group(2).strip()

    reason = ""
    if failed_tail:
        if failed_tail.startswith(("AssertionError", "assert ")) or (
            failed_tail.endswith("...") and bool(assert_delta)
        ):
            # Pytest's FAILED summary line truncates long assertions (even inside
            # "AssertionError", e.g. "Asserti..."); prefer the untruncated
            # `E   assert ...` (or `E   AssertionError: assert ...`) line from
            # --tb=short whenever available.
            if assert_delta:
                reason = assert_delta
            elif exc_line.startswith("AssertionError: "):
                reason = exc_line[len("AssertionError: ") :].strip()
            elif failed_tail.startswith("AssertionError: assert "):
                reason = failed_tail[len("AssertionError: ") :].strip()
            else:
                reason = exc_line or failed_tail
        elif (
            failed_tail.endswith("...")
            and exc_line
            and (not exc_line.endswith("...") or len(exc_line) > len(failed_tail))
        ):
            reason = exc_line
        else:
            reason = failed_tail
    if not reason:
        reason = assert_delta or exc_line

    if failed_test and reason:
        return f"pytest: {failed_test} {reason}"
    if failed_test:
        return f"pytest: {failed_test} failed"
    if reason:
        return f"pytest: {reason}"
    return f"pytest: {summary or 'failed'}"


def _extract_ruff_reason(stdout: str, stderr: str, summary: str) -> str:
    for raw_ln in f"{stdout}\n{stderr}".splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m = _RUFF_CODE_RE.search(ln)
        if m:
            return f"ruff: {m.group(1)} {m.group(2).strip()}"
    return f"ruff: {summary or 'lint failed'}"


def _extract_syntax_reason(stderr: str, summary: str) -> str:
    for raw_ln in stderr.splitlines():
        ln = raw_ln.strip()
        if not ln:
            continue
        m = _SYNTAX_LINE_RE.search(ln)
        if m:
            return f"syntax: {m.group(1).strip()}"
        return f"syntax: {ln}"
    return f"syntax: {summary or 'syntax error'}"


def normalize_code_check_feedback(card: Any) -> NormalizedStepFeedback:
    """Extract a concise 1-line ``NormalizedStepFeedback`` from a ``CodePatchCard`` or dict."""
    if isinstance(card, Mapping):
        op = str(card.get("op") or "PROPOSE_REPLACE")
        path = str(card.get("path") or ".")
        checks = list(card.get("checks") or ())
    else:
        op = str(getattr(card, "op", "PROPOSE_REPLACE"))
        path = str(getattr(card, "path", "."))
        checks = [
            c.to_dict() if hasattr(c, "to_dict") else dict(c)
            for c in getattr(card, "checks", ())
        ]

    detail = "verification check failed"
    for chk in checks:
        if bool(chk.get("ok", True)):
            continue
        name = str(chk.get("check") or "check").strip().lower()
        stdout = str(chk.get("stdout") or "")
        stderr = str(chk.get("stderr") or "")
        summary = str(chk.get("summary") or "")
        if name == "syntax":
            detail = _extract_syntax_reason(stderr, summary)
        elif name == "ruff":
            detail = _extract_ruff_reason(stdout, stderr, summary)
        elif name == "pytest":
            detail = _extract_pytest_reason(stdout, stderr, summary)
        else:
            detail = f"{name}: {summary or stderr or stdout or 'failed'}"
        break

    return NormalizedStepFeedback(
        code="CHECK_FAILED",
        backend="code",
        op=op,
        target=path,
        detail=detail,
    )


def normalize_execution_error_feedback(
    err: ExecutionError,
    *,
    backend: str,
    op: str,
    target: str,
) -> NormalizedStepFeedback:
    """Build a 1-line ``NormalizedStepFeedback`` for any structured ``ExecutionError``."""
    card = getattr(err, "code_patch_card", None)
    if err.code == "CHECK_FAILED" and card is not None:
        return normalize_code_check_feedback(card)
    return NormalizedStepFeedback(
        code=err.code,
        backend=backend,
        op=op,
        target=target,
        detail=str(err),
    )


@dataclass(frozen=True, slots=True)
class NormalizedStepRecord:
    """Content-addressed, Rust-verified single-step transition for Layer-3 distillation."""

    record_id: str
    schema_header: str
    receipt_lines: tuple[str, ...]
    feedback_line: str | None
    ingress: str
    canonical_ssa: str
    trace_hash: str
    egress_prompt: str | None = None
    egress_target: str | None = None

    def composed_ingress(self) -> str:
        """Assemble normalized Markov ingress (receipts + optional feedback + prompt)."""
        parts: list[str] = []
        for ln in self.receipt_lines:
            cleaned = str(ln).strip()
            if cleaned:
                parts.append(cleaned)
        if self.feedback_line:
            parts.append(self.feedback_line.strip())
        parts.append(self.ingress.strip())
        return "\n".join(parts)

    def to_transducer_record(self) -> dict[str, Any]:
        """Serialize into canonical ``zero_transducer_v1`` ``[INGRESS]`` training JSONL format."""
        return {
            "format": "klab-normalized-step-v1",
            "record_id": self.record_id,
            "trace_hash": self.trace_hash,
            "phase": "ingress",
            "prompt": f"<|schema|>\n{self.schema_header}\n<|ingress|>\n{self.composed_ingress()}\n<|ir|>\n",
            "target": self.canonical_ssa,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "klab-normalized-step-v1",
            "record_id": self.record_id,
            "schema_header": self.schema_header,
            "receipt_lines": list(self.receipt_lines),
            "feedback_line": self.feedback_line,
            "ingress": self.ingress,
            "canonical_ssa": self.canonical_ssa,
            "trace_hash": self.trace_hash,
            "egress_prompt": self.egress_prompt,
            "egress_target": self.egress_target,
        }


def export_verified_step_record(
    *,
    schema_header: str,
    ingress: str,
    ir_ssa: str,
    trace_hash: str,
    receipt_lines: Sequence[str] = (),
    feedback: NormalizedStepFeedback | str | None = None,
    egress_prompt: str | None = None,
    egress_target: str | None = None,
    hidden_oracle_passed: bool | None = None,
) -> NormalizedStepRecord:
    """Validate and export a verified Markov step into a content-addressed training record.

    Enforces Rust ``crates/klab-ir`` parsing, ``lint_ir_bytelevel_alignment``,
    ``verify_static_provenance``, and Zero-Identity lexicon checks on egress.
    When ``hidden_oracle_passed`` is explicitly ``False``, refuses certification
    (raising ``ExecutionError(code="HIDDEN_ORACLE_FAILED")``) so reward-hacked
    patches passing only visible tests never enter training data.
    """
    from klab.ir import parse_ir, serialize_ir, verify_static_provenance

    if hidden_oracle_passed is False:
        raise ExecutionError(
            "refusing to export verified step record: hidden oracle verification failed",
            code="HIDDEN_ORACLE_FAILED",
        )

    schema_clean = str(schema_header).strip()
    ingress_clean = str(ingress).strip()
    trace_clean = str(trace_hash).strip()
    if not schema_clean or not ingress_clean or not trace_clean:
        raise ValueError("schema_header, ingress, and trace_hash must be non-empty")

    norm_receipts = tuple(
        _sanitize_single_line(str(r), max_len=240, escape_parens=False)
        for r in receipt_lines
        if str(r).strip()
    )
    if isinstance(feedback, NormalizedStepFeedback):
        fb_line: str | None = feedback.render()
    elif isinstance(feedback, str) and feedback.strip():
        fb_line = _sanitize_single_line(
            feedback.strip(), max_len=280, escape_parens=False
        )
    else:
        fb_line = None

    ast = parse_ir(ir_ssa, IrFormat.SSA)
    canonical_ssa = serialize_ir(ast, IrFormat.SSA)
    align_warnings = lint_ir_bytelevel_alignment(ast, canonical_ssa)
    if align_warnings:
        raise ValueError(
            f"canonical SSA failed ByteLevel alignment lint: {align_warnings}"
        )

    composed_parts = [*norm_receipts]
    if fb_line is not None:
        composed_parts.append(fb_line)
    composed_parts.append(ingress_clean)
    composed_ingress = "\n".join(composed_parts)

    verify_static_provenance(composed_ingress, schema_clean, ast)

    if egress_target is not None:
        ignore_span = (
            ast.ops[0].span
            if len(ast.ops) == 1 and isinstance(ast.ops[0], HaltResidual)
            else None
        )
        require_zero_identity(egress_target, ignore_quoted_span=ignore_span)

    record_id = canonical_digest(
        {
            "schema_header": schema_clean,
            "receipt_lines": list(norm_receipts),
            "feedback_line": fb_line,
            "ingress": ingress_clean,
            "canonical_ssa": canonical_ssa,
            "trace_hash": trace_clean,
            "egress_target": egress_target,
        }
    )
    return NormalizedStepRecord(
        record_id=record_id,
        schema_header=schema_clean,
        receipt_lines=norm_receipts,
        feedback_line=fb_line,
        ingress=ingress_clean,
        canonical_ssa=canonical_ssa,
        trace_hash=trace_clean,
        egress_prompt=egress_prompt,
        egress_target=egress_target,
    )


__all__ = [
    "NormalizedStepFeedback",
    "NormalizedStepRecord",
    "export_verified_step_record",
    "normalize_code_check_feedback",
    "normalize_execution_error_feedback",
]
