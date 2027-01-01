"""Generic, security-first Code Airlock backend & pluggable ToolchainAdapter.

Provides deterministic codebase symbol discovery, test discovery, scrubbed
read-only check execution, and isolated snapshot-verified code mutations
strictly behind DarkMatter's ``MUTATING -> propose() -> PLAN_READY ->
apply_plan()`` contract:

- **Pluggable ``ToolchainAdapter`` protocol** (``klab.toolchains`` entry point
  group) with a zero-dependency built-in :class:`PythonToolchainAdapter`
  (stdlib ``ast`` symbol indexing, deterministic test discovery, and bounded
  ``shell=False`` ``syntax`` / ``ruff`` / ``pytest`` checks).
- **Two-tier path & secret isolation:** strict repository containment (rejects
  absolute paths, ``..``, NUL bytes, ``.git/**``, and all symlinks on read and
  write), completely invisible ``secret_globs`` (``SECRET_PATH_DENIED`` on read
  and write, checked on both requested and resolved paths), and
  writable-protected ``read_only_globs`` (``PATH_PROTECTED`` on write, readable
  for context).
- **OS sandbox & scrubbed subprocess environment:** checks run inside an
  isolated temporary checkout (created by streaming ``git archive HEAD`` plus
  non-secret dirty/untracked files, with zero ``.git`` pointer back to the live
  repo) under a ``bwrap`` OS sandbox (read-only runtime binds walking all
  intermediate Python/tool symlinks, writable ``/__klab_airlock_work__`` only,
  ``--unshare-net``, ``--unshare-pid``, ``--clearenv``, ``--die-with-parent``,
  and no mount of the live repo or ``$HOME``). On hosts where ``bwrap`` is
  unavailable, code-executing checks such as ``pytest`` fail closed with
  ``SANDBOX_UNAVAILABLE`` unless ``allow_unsandboxed_checks=True`` is
  explicitly opted into; timeouts terminate the entire process group.
- **Optimistic concurrency & target binding:** ``apply()`` re-verifies live
  ``target_identity()``, live ``git HEAD``, and live file ``before_blob_sha256``
  (raising ``WORLD_MISMATCH`` / ``STALE_PLAN`` on drift) before a
  mode-preserving atomic ``tmp -> fsync -> os.replace`` commit verified against
  ``after_blob_sha256``.

Contains zero neural weights and zero domain-vertical strings.
"""

from __future__ import annotations

import ast
import contextlib
import difflib
import hashlib
import importlib.util
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import lru_cache
from importlib.metadata import entry_points
from pathlib import Path, PurePosixPath
from typing import Any, Literal, Protocol, runtime_checkable

from klab.canonical import canonical_digest
from klab.ir.ast import ExecutionError, PlanDiff

TOOLCHAIN_ENTRY_POINT_GROUP = "klab.toolchains"

DEFAULT_SECRET_GLOBS: tuple[str, ...] = (
    ".env",
    ".env.*",
    "*.pem",
    "*.key",
    "*.p12",
    "*secret*",
    "secrets/**",
)
DEFAULT_READ_ONLY_GLOBS: tuple[str, ...] = (
    ".github/**",
    "uv.lock",
    "Cargo.lock",
    "package-lock.json",
)
DEFAULT_CHECKS: tuple[str, ...] = ("syntax", "pytest")
DEFAULT_TIMEOUT_S: float = 15.0

PATCH_HANDLE_PREFIX: str = "patch:"
_PATCH_HANDLE_RE = re.compile(r"^patch:([0-9a-f]{16})$")
PATCH_FENCE_OPEN: str = "<|patch|>"
PATCH_FENCE_CLOSE: str = "<|/patch|>"
HUNK_FENCE_OPEN: str = "<|hunk|>"
HUNK_FENCE_CLOSE: str = "<|/hunk|>"
HUNK_PAYLOAD_SENTINEL: str = "# klab:hunk-v1\n"
HUNK_BLOCK_OLD: str = "<<<OLD"
HUNK_BLOCK_SEP: str = "==="
HUNK_BLOCK_END: str = ">>>"


@lru_cache(maxsize=8192)
def normalize_python_for_diff(source: str) -> str:
    """Normalize Python source via ``ast.unparse`` when syntactically valid.

    Eliminates quote-style and comment churn so runtime diffs handed to Waymark
    match ``code_diff_waymark`` training diffs while leaving raw file diffs and
    ``CodePatchCard.patch_sha256`` untouched.
    """
    try:
        return ast.unparse(ast.parse(source))
    except SyntaxError:
        return source


def make_normalized_unified_diff(
    path: str, before_source: str, after_source: str
) -> str:
    """Render a deterministic git-style unified diff over AST-normalized Python."""
    before_norm = normalize_python_for_diff(before_source)
    after_norm = normalize_python_for_diff(after_source)
    before_lines = before_norm.replace("\r\n", "\n").rstrip("\n").splitlines(True)
    after_lines = after_norm.replace("\r\n", "\n").rstrip("\n").splitlines(True)
    if before_lines and not before_lines[-1].endswith("\n"):
        before_lines[-1] += "\n"
    if after_lines and not after_lines[-1].endswith("\n"):
        after_lines[-1] += "\n"
    return "".join(
        difflib.unified_diff(
            before_lines,
            after_lines,
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
            n=3,
        )
    ).strip()


def extract_fenced_patch_body(text: str) -> str:
    """Extract raw multi-line code strictly between ``<|patch|>`` and ``<|/patch|>``.

    Fails closed with ``ExecutionError(code="PATCH_FENCE_INVALID")`` when either
    delimiter is missing, duplicated, out of order, or encloses only whitespace.
    Preserves internal indentation and embedded quotes verbatim.
    """
    raw = str(text)
    if raw.count(PATCH_FENCE_OPEN) != 1 or raw.count(PATCH_FENCE_CLOSE) != 1:
        raise ExecutionError(
            f"expected exactly one {PATCH_FENCE_OPEN}...{PATCH_FENCE_CLOSE} block",
            code="PATCH_FENCE_INVALID",
        )
    start = raw.find(PATCH_FENCE_OPEN) + len(PATCH_FENCE_OPEN)
    end = raw.find(PATCH_FENCE_CLOSE)
    if end < start:
        raise ExecutionError(
            f"{PATCH_FENCE_CLOSE} appeared before {PATCH_FENCE_OPEN}",
            code="PATCH_FENCE_INVALID",
        )
    body = raw[start:end].replace("\r\n", "\n")
    body = body.removeprefix("\n")
    body = body.removesuffix("\n")
    if not body.strip():
        raise ExecutionError(
            f"{PATCH_FENCE_OPEN}...{PATCH_FENCE_CLOSE} block is empty",
            code="PATCH_FENCE_INVALID",
        )
    return body


_HUNK_LINE_RANGE_RE = re.compile(r"^<<<L(\d{1,7})-L(\d{1,7})$")
_HUNK_LINE_SINGLE_RE = re.compile(r"^<<<L(\d{1,7})$")
_HUNK_LINE_INSERT_RE = re.compile(r"^<<<L(\d{1,7})\+$")
_HUNK_LOCATE_HEADER_RE = re.compile(r"^# (?:locate|defect): .+$")
_NUMBERED_LINE_PREFIX_RE = re.compile(r"^L\d+\| (.*)$")
HUNK_BASE_BLOB_HEADER_PREFIX: str = "# klab-base-blob-sha256: "
_HUNK_BASE_BLOB_RE = re.compile(r"^# klab-base-blob-sha256: ([0-9a-f]{64})$")


@dataclass(frozen=True, slots=True)
class HunkLineOp:
    """Single 1-indexed line-range hunk edit inside an AST-located symbol span."""

    kind: Literal["replace", "insert"]
    start: int
    end: int
    new_text: str

    @property
    def header_spec(self) -> str:
        if self.kind == "insert":
            return f"L{self.start}+"
        if self.start == self.end:
            return f"L{self.start}"
        return f"L{self.start}-L{self.end}"


def format_numbered_symbol_source(source: str) -> str:
    """Render 1-indexed local symbol lines as ``L1| <line 1>``, ``L2| <line 2>``, ..."""
    norm = str(source).replace("\r\n", "\n").rstrip("\n")
    if not norm:
        return ""
    return "\n".join(
        f"L{idx}| {ln}" for idx, ln in enumerate(norm.split("\n"), start=1)
    )


def strip_numbered_symbol_source(source: str) -> str:
    """Strip ``L<n>| `` local line prefixes if present, preserving indentation strictly."""
    norm = str(source).replace("\r\n", "\n")
    lines = norm.split("\n")
    out: list[str] = []
    for ln in lines:
        m = _NUMBERED_LINE_PREFIX_RE.match(ln)
        out.append(m.group(1) if m is not None else ln)
    return "\n".join(out)


def _match_line_hunk_header(
    line: str,
) -> tuple[Literal["replace", "insert"], int, int] | None:
    m_range = _HUNK_LINE_RANGE_RE.match(line)
    if m_range is not None:
        return ("replace", int(m_range.group(1)), int(m_range.group(2)))
    m_single = _HUNK_LINE_SINGLE_RE.match(line)
    if m_single is not None:
        n = int(m_single.group(1))
        return ("replace", n, n)
    m_ins = _HUNK_LINE_INSERT_RE.match(line)
    if m_ins is not None:
        n = int(m_ins.group(1))
        return ("insert", n, n)
    return None


def is_hunk_payload(payload: str) -> bool:
    """Return True when ``payload`` is a hunk-edit payload stored in ``PatchPayloadStore``."""
    norm = str(payload).replace("\r\n", "\n")
    return norm.startswith(HUNK_PAYLOAD_SENTINEL) or (
        norm.lstrip().startswith(HUNK_FENCE_OPEN) and HUNK_FENCE_CLOSE in norm
    )


def extract_hunk_base_blob_sha256(payload: str) -> str | None:
    """Return the bound base-file SHA-256 hex digest from a hunk payload header, if present."""
    norm = str(payload).replace("\r\n", "\n")
    norm = norm.removeprefix(HUNK_PAYLOAD_SENTINEL)
    first_line = norm.split("\n", 1)[0]
    m = _HUNK_BASE_BLOB_RE.match(first_line)
    return m.group(1) if m is not None else None


def encode_hunk_payload(raw_hunk: str, *, base_blob_sha256: str | None = None) -> str:
    """Normalize a raw hunk block payload with sentinel (and optional snapshot SHA-256)."""
    norm = str(raw_hunk).replace("\r\n", "\n")
    if norm.startswith(HUNK_PAYLOAD_SENTINEL):
        inner = norm[len(HUNK_PAYLOAD_SENTINEL) :]
    else:
        inner = norm
    existing_sha = extract_hunk_base_blob_sha256(inner)
    if existing_sha is not None:
        inner = inner.split("\n", 1)[1] if "\n" in inner else ""
    inner = inner.strip("\n")
    parse_hunk_operations(inner)
    resolved_sha = (
        str(base_blob_sha256).strip().lower()
        if base_blob_sha256 is not None
        else existing_sha
    )
    if resolved_sha is not None:
        if not re.fullmatch(r"[0-9a-f]{64}", resolved_sha):
            raise ValueError(
                f"base_blob_sha256 must be a 64-hex SHA-256 digest, got {base_blob_sha256!r}"
            )
        return f"{HUNK_PAYLOAD_SENTINEL}{HUNK_BASE_BLOB_HEADER_PREFIX}{resolved_sha}\n{inner}\n"
    return f"{HUNK_PAYLOAD_SENTINEL}{inner}\n"


def parse_hunk_operations(
    raw_hunk: str,
) -> tuple[Literal["old", "line"], list[tuple[str, str]] | list[HunkLineOp]]:
    """Parse ``<<<OLD`` or ``<<<L<start>-L<end>`` / ``<<<L<n>`` / ``<<<L<n>+`` hunk blocks.

    Rejects mixed ``<<<OLD`` and ``<<<L...`` blocks inside one payload with
    ``ExecutionError(code="HUNK_FORMAT_INVALID")`` and malformed/unterminated
    blocks with ``ExecutionError(code="PATCH_FENCE_INVALID")``.
    """
    norm = str(raw_hunk).replace("\r\n", "\n")
    norm = norm.removeprefix(HUNK_PAYLOAD_SENTINEL)
    if extract_hunk_base_blob_sha256(norm) is not None:
        norm = norm.split("\n", 1)[1] if "\n" in norm else ""
    stripped = norm.strip()
    if stripped.startswith(HUNK_FENCE_OPEN) and stripped.endswith(HUNK_FENCE_CLOSE):
        norm = stripped[len(HUNK_FENCE_OPEN) : -len(HUNK_FENCE_CLOSE)]
        norm = norm.removeprefix("\n").removesuffix("\n")
    lines = norm.split("\n")
    old_blocks: list[tuple[str, str]] = []
    line_blocks: list[HunkLineOp] = []
    mode: Literal["old", "line"] | None = None
    i = 0
    n = len(lines)
    while i < n:
        if not lines[i].strip():
            i += 1
            continue
        hdr = lines[i]
        if mode is None and _HUNK_LOCATE_HEADER_RE.match(hdr) is not None:
            i += 1
            continue
        line_hdr = _match_line_hunk_header(hdr)
        if hdr == HUNK_BLOCK_OLD:
            if mode == "line":
                raise ExecutionError(
                    "cannot mix <<<L line-range and <<<OLD blocks in one hunk payload",
                    code="HUNK_FORMAT_INVALID",
                )
            mode = "old"
            i += 1
            old_lines: list[str] = []
            while i < n and lines[i] != HUNK_BLOCK_SEP:
                if (
                    lines[i] in (HUNK_BLOCK_OLD, HUNK_BLOCK_END)
                    or _match_line_hunk_header(lines[i]) is not None
                ):
                    raise ExecutionError(
                        f"unexpected {lines[i]!r} before {HUNK_BLOCK_SEP!r} in hunk block",
                        code="PATCH_FENCE_INVALID",
                    )
                old_lines.append(lines[i])
                i += 1
            if i >= n or lines[i] != HUNK_BLOCK_SEP:
                raise ExecutionError(
                    f"unterminated hunk block: missing {HUNK_BLOCK_SEP!r}",
                    code="PATCH_FENCE_INVALID",
                )
            i += 1
            new_lines: list[str] = []
            while i < n and lines[i] != HUNK_BLOCK_END:
                if (
                    lines[i] in (HUNK_BLOCK_OLD, HUNK_BLOCK_SEP)
                    or _match_line_hunk_header(lines[i]) is not None
                ):
                    raise ExecutionError(
                        f"unexpected {lines[i]!r} before {HUNK_BLOCK_END!r} in hunk block",
                        code="PATCH_FENCE_INVALID",
                    )
                new_lines.append(lines[i])
                i += 1
            if i >= n or lines[i] != HUNK_BLOCK_END:
                raise ExecutionError(
                    f"unterminated hunk block: missing {HUNK_BLOCK_END!r}",
                    code="PATCH_FENCE_INVALID",
                )
            i += 1
            if not old_lines or not any(ln.strip() for ln in old_lines):
                raise ExecutionError(
                    "hunk OLD block must contain at least one non-empty line",
                    code="PATCH_FENCE_INVALID",
                )
            old_blocks.append(("\n".join(old_lines), "\n".join(new_lines)))
        elif line_hdr is not None:
            if mode == "old":
                raise ExecutionError(
                    "cannot mix <<<OLD and <<<L line-range blocks in one hunk payload",
                    code="HUNK_FORMAT_INVALID",
                )
            mode = "line"
            op_kind, start_ln, end_ln = line_hdr
            i += 1
            if i >= n or lines[i] != HUNK_BLOCK_SEP:
                raise ExecutionError(
                    f"expected {HUNK_BLOCK_SEP!r} immediately after {hdr!r}",
                    code="PATCH_FENCE_INVALID",
                )
            i += 1
            new_lines = []
            while i < n and lines[i] != HUNK_BLOCK_END:
                if (
                    lines[i] in (HUNK_BLOCK_OLD, HUNK_BLOCK_SEP)
                    or _match_line_hunk_header(lines[i]) is not None
                ):
                    raise ExecutionError(
                        f"unexpected {lines[i]!r} before {HUNK_BLOCK_END!r} in line-range hunk block",
                        code="PATCH_FENCE_INVALID",
                    )
                new_lines.append(lines[i])
                i += 1
            if i >= n or lines[i] != HUNK_BLOCK_END:
                raise ExecutionError(
                    f"unterminated line-range hunk block: missing {HUNK_BLOCK_END!r}",
                    code="PATCH_FENCE_INVALID",
                )
            i += 1
            if op_kind == "insert" and not new_lines:
                raise ExecutionError(
                    f"insert hunk {hdr!r} must provide at least one replacement line",
                    code="PATCH_FENCE_INVALID",
                )
            line_blocks.append(
                HunkLineOp(
                    kind=op_kind,
                    start=start_ln,
                    end=end_ln,
                    new_text="\n".join(new_lines),
                )
            )
        else:
            raise ExecutionError(
                f"expected {HUNK_BLOCK_OLD!r} or <<<L<start>-L<end> at hunk line {i + 1}, got {hdr!r}",
                code="PATCH_FENCE_INVALID",
            )

    if mode is None:
        raise ExecutionError(
            "hunk payload contains zero <<<OLD or <<<L blocks",
            code="PATCH_FENCE_INVALID",
        )
    if mode == "line":
        return "line", line_blocks
    return "old", old_blocks


def parse_hunk_blocks(raw_hunk: str) -> list[tuple[str, str]]:
    """Parse one or more ``<<<OLD`` or ``<<<L...`` hunk blocks strictly.

    Returns ``(old_text, new_text)`` tuples for ``<<<OLD`` payloads and
    ``(header_spec, new_text)`` tuples (e.g. ``("L12-L14", ...)``) for
    line-range payloads. Preserves exact line indentation.
    """
    mode, ops = parse_hunk_operations(raw_hunk)
    if mode == "line":
        return [(op.header_spec, op.new_text) for op in ops]  # type: ignore[union-attr]
    return list(ops)  # type: ignore[arg-type]


def extract_fenced_patch_or_hunk(text: str) -> tuple[Literal["hunk", "patch"], str]:
    """Extract either a ``<|hunk|>...<|/hunk|>`` or ``<|patch|>...<|/patch|>`` block.

    Returns ``("hunk", raw_hunk_payload)`` or ``("patch", raw_body)``.
    Fails closed with ``ExecutionError(code="PATCH_FENCE_INVALID")`` (or
    ``HUNK_FORMAT_INVALID`` on mixed ``<<<OLD``/``<<<L`` headers) if malformed.
    """
    raw = str(text)
    has_hunk = HUNK_FENCE_OPEN in raw or HUNK_FENCE_CLOSE in raw
    has_patch = PATCH_FENCE_OPEN in raw or PATCH_FENCE_CLOSE in raw
    if has_hunk and has_patch:
        raise ExecutionError(
            f"cannot mix {HUNK_FENCE_OPEN} and {PATCH_FENCE_OPEN} in one candidate",
            code="PATCH_FENCE_INVALID",
        )
    if has_hunk:
        if raw.count(HUNK_FENCE_OPEN) != 1 or raw.count(HUNK_FENCE_CLOSE) != 1:
            raise ExecutionError(
                f"expected exactly one {HUNK_FENCE_OPEN}...{HUNK_FENCE_CLOSE} block",
                code="PATCH_FENCE_INVALID",
            )
        start = raw.find(HUNK_FENCE_OPEN) + len(HUNK_FENCE_OPEN)
        end = raw.find(HUNK_FENCE_CLOSE)
        if end < start:
            raise ExecutionError(
                f"{HUNK_FENCE_CLOSE} appeared before {HUNK_FENCE_OPEN}",
                code="PATCH_FENCE_INVALID",
            )
        body = raw[start:end].replace("\r\n", "\n")
        body = body.removeprefix("\n").removesuffix("\n")
        if not body.strip():
            raise ExecutionError(
                f"{HUNK_FENCE_OPEN}...{HUNK_FENCE_CLOSE} block is empty",
                code="PATCH_FENCE_INVALID",
            )
        parse_hunk_operations(body)
        return "hunk", body
    return "patch", extract_fenced_patch_body(raw)


def apply_hunk_blocks_to_span(
    symbol_span_text: str, raw_hunk: str, *, target_label: str = ""
) -> str:
    """Apply ``<<<OLD`` or 1-indexed ``<<<L...`` hunk blocks strictly inside a symbol span.

    - ``<<<OLD`` mode requires each block to match exact full lines with count == 1
      (``HUNK_NOT_FOUND`` / ``AMBIGUOUS_HUNK``).
    - ``<<<L...`` mode validates bounds (``HUNK_LINE_OUT_OF_RANGE``) and strict
      non-overlap (``HUNK_OVERLAPPING_RANGE``), then applies blocks bottom-up
      in descending line order so earlier edits never shift later line indices.
    """
    mode, ops = parse_hunk_operations(raw_hunk)
    span_norm = str(symbol_span_text).replace("\r\n", "\n")
    span_lines = span_norm.rstrip("\n").split("\n") if span_norm.strip("\n") else []
    suffix = f" ({target_label.strip()})" if target_label.strip() else ""

    if mode == "line":
        line_ops: list[HunkLineOp] = ops  # type: ignore[assignment]
        n_lines = len(span_lines)
        for op in line_ops:
            if op.kind == "replace":
                if op.start < 1 or op.end < op.start or op.end > n_lines:
                    raise ExecutionError(
                        f"line-range hunk {op.header_spec} out of bounds for {n_lines}-line symbol span{suffix}",
                        code="HUNK_LINE_OUT_OF_RANGE",
                    )
            else:
                if op.start < 0 or op.start > n_lines:
                    raise ExecutionError(
                        f"insert hunk {op.header_spec} out of bounds for {n_lines}-line symbol span{suffix}",
                        code="HUNK_LINE_OUT_OF_RANGE",
                    )
        # Strict pairwise non-overlap validation before mutating any line.
        for idx_a in range(len(line_ops)):
            a = line_ops[idx_a]
            for idx_b in range(idx_a + 1, len(line_ops)):
                b = line_ops[idx_b]
                overlaps = False
                if a.kind == "replace" and b.kind == "replace":
                    overlaps = not (a.end < b.start or b.end < a.start)
                elif a.kind == "insert" and b.kind == "insert":
                    overlaps = a.start == b.start
                else:
                    ins = a if a.kind == "insert" else b
                    rep = b if a.kind == "insert" else a
                    overlaps = rep.start <= ins.start < rep.end
                if overlaps:
                    raise ExecutionError(
                        f"overlapping line-range hunks {a.header_spec} and {b.header_spec}{suffix}",
                        code="HUNK_OVERLAPPING_RANGE",
                    )
        # Apply bottom-up so higher line numbers mutate first without shifting lower indices.
        ordered = sorted(
            line_ops,
            key=lambda op: (op.start, 1 if op.kind == "insert" else 0),
            reverse=True,
        )
        for op in ordered:
            new_lines = op.new_text.split("\n") if op.new_text != "" else []
            if op.kind == "insert":
                span_lines[op.start : op.start] = new_lines
            else:
                span_lines[op.start - 1 : op.end] = new_lines
    else:
        old_blocks: list[tuple[str, str]] = ops  # type: ignore[assignment]
        for b_idx, (old_text, new_text) in enumerate(old_blocks):
            old_lines = old_text.split("\n")
            new_lines = new_text.split("\n") if new_text != "" else []
            k = len(old_lines)
            matches = [
                pos
                for pos in range(len(span_lines) - k + 1)
                if span_lines[pos : pos + k] == old_lines
            ]
            if len(matches) == 0:
                raise ExecutionError(
                    f"hunk OLD block {b_idx + 1} not found in symbol span{suffix}",
                    code="HUNK_NOT_FOUND",
                )
            if len(matches) > 1:
                raise ExecutionError(
                    f"hunk OLD block {b_idx + 1} matched {len(matches)} locations in symbol span{suffix}; "
                    "must match exactly once",
                    code="AMBIGUOUS_HUNK",
                )
            pos = matches[0]
            span_lines[pos : pos + k] = new_lines

    result = "\n".join(span_lines)
    if not result.endswith("\n"):
        result += "\n"
    return result


def build_line_range_hunk_payload(buggy_body: str, fixed_body: str) -> str:
    """Build a deterministic 1-indexed ``<<<Lstart-Lend`` / ``<<<Ln`` / ``<<<Ln+`` hunk payload.

    Uses ``difflib.SequenceMatcher`` opcodes and asserts exact round-trip equivalence
    via ``apply_hunk_blocks_to_span(buggy_body, payload) == fixed_body``.
    """
    old_norm = str(buggy_body).replace("\r\n", "\n").rstrip("\n")
    new_norm = str(fixed_body).replace("\r\n", "\n").rstrip("\n")
    old_lines = old_norm.split("\n") if old_norm else []
    new_lines = new_norm.split("\n") if new_norm else []
    if not old_lines:
        raise ValueError("buggy_body must be non-empty")
    if old_lines == new_lines:
        raise ValueError("buggy_body and fixed_body are identical")

    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    blocks: list[str] = []
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if tag == "insert":
            hdr = f"<<<L{i1}+"
            rep_lines = new_lines[j1:j2]
            blocks.append("\n".join([hdr, HUNK_BLOCK_SEP, *rep_lines, HUNK_BLOCK_END]))
        elif tag == "delete":
            start = i1 + 1
            end = i2
            hdr = f"<<<L{start}" if start == end else f"<<<L{start}-L{end}"
            blocks.append(f"{hdr}\n{HUNK_BLOCK_SEP}\n{HUNK_BLOCK_END}")
        elif tag == "replace":
            start = i1 + 1
            end = i2
            hdr = f"<<<L{start}" if start == end else f"<<<L{start}-L{end}"
            rep_lines = new_lines[j1:j2]
            blocks.append("\n".join([hdr, HUNK_BLOCK_SEP, *rep_lines, HUNK_BLOCK_END]))
    payload = "\n".join(blocks)
    reconstructed = apply_hunk_blocks_to_span(old_norm + "\n", payload).rstrip("\n")
    if reconstructed != new_norm:
        raise ValueError("build_line_range_hunk_payload round-trip verification failed")
    return payload


def build_minimal_hunk_payload(
    buggy_body: str, fixed_body: str, *, context_lines: int = 1
) -> str:
    """Build a deterministic minimal ``<<<OLD ... === ... >>>`` hunk payload.

    Expands minimal line context around each diff group until every ``<<<OLD``
    block occurs with exact count == 1 in ``buggy_body``, merges overlapping
    windows, and verifies exact round-trip equivalence via
    ``apply_hunk_blocks_to_span``.
    """
    if context_lines < 0:
        raise ValueError(f"context_lines must be >= 0, got {context_lines}")
    old_norm = str(buggy_body).replace("\r\n", "\n").rstrip("\n")
    new_norm = str(fixed_body).replace("\r\n", "\n").rstrip("\n")
    old_lines = old_norm.split("\n") if old_norm else []
    new_lines = new_norm.split("\n") if new_norm else []
    if not old_lines:
        raise ValueError("buggy_body must be non-empty")
    if old_lines == new_lines:
        raise ValueError("buggy_body and fixed_body are identical")

    def _count_occurrences(haystack: list[str], needle: list[str]) -> int:
        k = len(needle)
        if k == 0 or k > len(haystack):
            return 0
        return sum(
            1 for p in range(len(haystack) - k + 1) if haystack[p : p + k] == needle
        )

    matcher = difflib.SequenceMatcher(None, old_lines, new_lines, autojunk=False)
    windows: list[list[int]] = []
    for group in matcher.get_grouped_opcodes(n=context_lines):
        i1 = group[0][1]
        i2 = group[-1][2]
        j1 = group[0][3]
        j2 = group[-1][4]
        while True:
            cand = old_lines[i1:i2]
            if (
                cand
                and any(ln.strip() for ln in cand)
                and _count_occurrences(old_lines, cand) == 1
            ):
                break
            grew = False
            if i1 > 0 and j1 > 0:
                i1 -= 1
                j1 -= 1
                grew = True
            if i2 < len(old_lines) and j2 < len(new_lines):
                cand2 = old_lines[i1:i2]
                if not (
                    cand2
                    and any(ln.strip() for ln in cand2)
                    and _count_occurrences(old_lines, cand2) == 1
                ):
                    i2 += 1
                    j2 += 1
                    grew = True
            if not grew:
                break
        windows.append([i1, i2, j1, j2])

    merged: list[list[int]] = []
    for w in sorted(windows, key=lambda x: (x[0], x[1])):
        if not merged or w[0] > merged[-1][1]:
            merged.append(w)
        else:
            prev = merged[-1]
            prev[1] = max(prev[1], w[1])
            prev[3] = max(prev[3], w[3])

    def _render_windows(win_list: Sequence[Sequence[int]]) -> str:
        parts: list[str] = []
        for i1, i2, j1, j2 in win_list:
            old_chunk = "\n".join(old_lines[i1:i2])
            new_chunk = "\n".join(new_lines[j1:j2])
            parts.append(
                f"{HUNK_BLOCK_OLD}\n{old_chunk}\n{HUNK_BLOCK_SEP}\n{new_chunk}\n{HUNK_BLOCK_END}"
            )
        return "\n".join(parts)

    payload = _render_windows(merged)
    try:
        applied = apply_hunk_blocks_to_span(buggy_body, payload)
        if applied.rstrip("\n") == new_norm:
            return payload
    except ExecutionError:
        pass

    full_payload = _render_windows([[0, len(old_lines), 0, len(new_lines)]])
    applied_full = apply_hunk_blocks_to_span(buggy_body, full_payload)
    if applied_full.rstrip("\n") != new_norm:
        raise ValueError("build_minimal_hunk_payload failed round-trip verification")
    return full_payload


def classify_python_defect_class(buggy_body: str, fixed_body: str) -> str:
    """Return a compact, domain-agnostic defect class label for a Python repair diff."""
    mode, ops = parse_hunk_operations(
        build_line_range_hunk_payload(buggy_body, fixed_body)
    )
    if mode == "line" and len(ops) >= 2:
        return "multi_region_logic"
    old_lines = buggy_body.replace("\r\n", "\n").splitlines()
    new_lines = fixed_body.replace("\r\n", "\n").splitlines()
    changed_text = "\n".join(
        ln
        for ln in difflib.unified_diff(old_lines, new_lines, n=0)
        if ln.startswith(("+", "-")) and not ln.startswith(("+++", "---"))
    )
    if (
        "raise " in changed_text
        or "if not " in changed_text
        or "is None" in changed_text
    ):
        return "guard_or_boundary"
    if "return " in changed_text:
        return "return_or_aggregation"
    if any(
        tok in changed_text for tok in ("for ", "while ", "elif ", "break", "continue")
    ):
        return "control_flow_update"
    return "operator_or_condition"


def build_localized_line_range_hunk_payload(
    buggy_body: str,
    fixed_body: str,
    *,
    symbol: str,
    defect_class: str | None = None,
) -> str:
    """Build a 2-line ``# locate:`` / ``# defect:`` localized line-range hunk payload."""
    base_payload = build_line_range_hunk_payload(buggy_body, fixed_body)
    mode, ops = parse_hunk_operations(base_payload)
    if mode != "line" or not ops:
        raise ValueError("expected non-empty line-range hunk operations")
    line_ops: list[HunkLineOp] = ops  # type: ignore[assignment]
    min_line = min(op.start for op in line_ops)
    max_line = max(op.end for op in line_ops)
    span_label = f"L{min_line}" if min_line == max_line else f"L{min_line}-L{max_line}"
    sym_clean = " ".join(str(symbol).strip().split()) or "symbol"
    defect_clean = (
        " ".join(
            str(
                defect_class
                if defect_class is not None
                else classify_python_defect_class(buggy_body, fixed_body)
            )
            .strip()
            .split()
        )
        or "logic_mismatch"
    )
    payload = (
        f"# locate: {span_label} {sym_clean}\n# defect: {defect_clean}\n{base_payload}"
    )
    applied = apply_hunk_blocks_to_span(buggy_body, payload)
    if applied.rstrip("\n") != fixed_body.replace("\r\n", "\n").rstrip("\n"):
        raise ValueError("build_localized_line_range_hunk_payload failed round-trip")
    return payload


class PatchPayloadStore:
    """Content-addressed store mapping ``patch:<sha16>`` handles to raw source bodies.

    Decouples multi-line source code (with arbitrary single/double quotes and
    docstrings) from flat-SSA string literals while verifying SHA-256 integrity
    on every read. When ``store_dir`` is set, payloads are persisted atomically
    on disk and re-hashed on read so cross-process ``apply`` / Cold-Resume works
    and any on-disk tampering fails closed with ``PATCH_PAYLOAD_TAMPERED``.
    """

    def __init__(self, store_dir: Path | str | None = None) -> None:
        self._store_dir: Path | None = (
            Path(store_dir).resolve() if store_dir is not None else None
        )
        self._mem: dict[str, str] = {}

    @property
    def store_dir(self) -> Path | None:
        return self._store_dir

    def put(self, raw_body: str) -> str:
        """Normalize CRLF -> LF, store verbatim UTF-8 body, return ``patch:<sha16>``."""
        if not isinstance(raw_body, str):
            raise TypeError("patch payload body must be a str")
        body = raw_body.replace("\r\n", "\n")
        if not body.strip():
            raise ValueError("patch payload body must be non-empty")
        raw_bytes = body.encode("utf-8")
        sha16 = hashlib.sha256(raw_bytes).hexdigest()[:16]
        handle = f"{PATCH_HANDLE_PREFIX}{sha16}"
        self._mem[sha16] = body
        if self._store_dir is not None:
            self._store_dir.mkdir(parents=True, exist_ok=True)
            dest = self._store_dir / f"{sha16}.patch"
            tmp_fd, tmp_name = tempfile.mkstemp(
                prefix=".klab-patch-", dir=str(self._store_dir)
            )
            tmp_path = Path(tmp_name)
            try:
                os.fchmod(tmp_fd, 0o600)
                with os.fdopen(tmp_fd, "wb") as fh:
                    fh.write(raw_bytes)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, dest)
                with contextlib.suppress(OSError):
                    dir_fd = os.open(str(self._store_dir), os.O_RDONLY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
            except Exception:
                tmp_path.unlink(missing_ok=True)
                raise
        return handle

    def get(self, handle: str) -> str:
        """Resolve ``patch:<sha16>`` and verify SHA-256 digest on every read."""
        m = _PATCH_HANDLE_RE.match(str(handle).strip())
        if m is None:
            raise ExecutionError(
                f"invalid or missing patch payload handle: {handle!r}",
                code="PATCH_PAYLOAD_MISSING",
            )
        expected_sha16 = m.group(1)
        body: str | None = None
        if self._store_dir is not None:
            fp = self._store_dir / f"{expected_sha16}.patch"
            if fp.is_file():
                try:
                    body = fp.read_bytes().decode("utf-8")
                except (OSError, UnicodeDecodeError) as exc:
                    raise ExecutionError(
                        f"corrupted patch payload on disk for {handle!r}: {exc}",
                        code="PATCH_PAYLOAD_TAMPERED",
                    ) from exc
            elif expected_sha16 in self._mem:
                body = self._mem[expected_sha16]
        else:
            body = self._mem.get(expected_sha16)

        if body is None:
            raise ExecutionError(
                f"patch payload {handle!r} not found in store",
                code="PATCH_PAYLOAD_MISSING",
            )
        actual_sha16 = hashlib.sha256(body.encode("utf-8")).hexdigest()[:16]
        if actual_sha16 != expected_sha16:
            raise ExecutionError(
                f"patch payload {handle!r} digest mismatch (got {actual_sha16!r})",
                code="PATCH_PAYLOAD_TAMPERED",
            )
        return body

    def has(self, handle: str) -> bool:
        m = _PATCH_HANDLE_RE.match(str(handle).strip())
        if m is None:
            return False
        sha16 = m.group(1)
        if (
            self._store_dir is not None
            and (self._store_dir / f"{sha16}.patch").is_file()
        ):
            return True
        return sha16 in self._mem

    def discard(self, handle: str) -> None:
        """Remove a rejected/ephemeral payload handle from memory and disk."""
        m = _PATCH_HANDLE_RE.match(str(handle).strip())
        if m is None:
            return
        sha16 = m.group(1)
        self._mem.pop(sha16, None)
        if self._store_dir is not None:
            with contextlib.suppress(OSError):
                (self._store_dir / f"{sha16}.patch").unlink(missing_ok=True)


_TOOLCHAIN_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_VALID_PYTHON_CHECKS: frozenset[str] = frozenset({"syntax", "ruff", "pytest"})
_STATIC_CHECKS: frozenset[str] = frozenset({"syntax", "ruff"})
_ENV_ALLOWLIST: tuple[str, ...] = (
    "PATH",
    "LANG",
    "LC_ALL",
    "TERM",
    "SYSTEMROOT",
    "WINDIR",
)
_MAX_OUTPUT_CHARS = 4000
_IGNORED_SCAN_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        ".mypy_cache",
        ".venv",
        "venv",
        "node_modules",
        "target",
        "build",
        "dist",
        ".eggs",
    }
)


def _truncate_output(text: str, limit: int = _MAX_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    half = max(64, limit // 2 - 20)
    return (
        f"{text[:half]}\n... [truncated {len(text) - limit} chars] ...\n{text[-half:]}"
    )


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _matches_any_glob(rel_posix: str, globs: Sequence[str]) -> bool:
    if not globs:
        return False
    p = PurePosixPath(rel_posix)
    parts = p.parts
    for raw_pat in globs:
        pat = str(raw_pat).strip().lstrip("/")
        if not pat:
            continue
        if p.full_match(pat):
            return True
        if "/" not in pat:
            if PurePosixPath(p.name).full_match(pat):
                return True
            if any(PurePosixPath(seg).full_match(pat) for seg in parts[:-1]):
                return True
    return False


def _validate_rel_path(
    repo_root: Path,
    raw_path: str,
    *,
    secret_globs: Sequence[str],
    read_only_globs: Sequence[str],
    allow_write: bool,
    must_exist: bool = True,
) -> tuple[str, Path]:
    """Validate repo-relative path against traversal, symlink escape, secret, and RO rules."""
    if not isinstance(raw_path, str):
        raise ExecutionError("path must be a string", code="PATH_ESCAPE_DENIED")
    cleaned = raw_path.strip()
    if not cleaned:
        raise ExecutionError("path must be non-empty", code="PATH_ESCAPE_DENIED")
    if "\x00" in cleaned or "\\" in cleaned:
        raise ExecutionError(
            f"illegal path separator or NUL byte in {raw_path!r}",
            code="PATH_ESCAPE_DENIED",
        )
    if cleaned.startswith("/") or re.match(r"^[A-Za-z]:", cleaned):
        raise ExecutionError(
            f"absolute path {raw_path!r} is forbidden inside code airlock",
            code="PATH_ESCAPE_DENIED",
        )
    parts = cleaned.split("/")
    for seg in parts:
        if seg in ("", ".", "..", ".git"):
            raise ExecutionError(
                f"disallowed path segment {seg!r} in {raw_path!r}",
                code="PATH_ESCAPE_DENIED",
            )

    rel_posix = "/".join(parts)
    root_resolved = repo_root.resolve()

    # Check secret/RO globs on the caller-supplied path first.
    if _matches_any_glob(rel_posix, secret_globs):
        raise ExecutionError(
            f"path {rel_posix!r} matches secret_globs and is strictly invisible",
            code="SECRET_PATH_DENIED",
        )
    if allow_write and _matches_any_glob(rel_posix, read_only_globs):
        raise ExecutionError(
            f"path {rel_posix!r} matches read_only_globs and cannot be mutated",
            code="PATH_PROTECTED",
        )

    # Refuse ALL symlinks on every parent component AND leaf (read and write)
    # so symlink aliases can never bypass secret_globs, read_only_globs, or root containment.
    cur = repo_root
    for seg in parts:
        cur = cur / seg
        if cur.is_symlink():
            try:
                resolved_target = cur.resolve()
            except OSError as exc:
                raise ExecutionError(
                    f"unresolvable symlink {rel_posix!r}: {exc}",
                    code="PATH_ESCAPE_DENIED",
                ) from exc
            if resolved_target.is_relative_to(root_resolved):
                target_rel = resolved_target.relative_to(root_resolved).as_posix()
                if _matches_any_glob(target_rel, secret_globs):
                    raise ExecutionError(
                        f"symlink {rel_posix!r} targets secret path matching secret_globs",
                        code="SECRET_PATH_DENIED",
                    )
                if allow_write and _matches_any_glob(target_rel, read_only_globs):
                    raise ExecutionError(
                        f"symlink {rel_posix!r} targets protected path matching read_only_globs",
                        code="PATH_PROTECTED",
                    )
            raise ExecutionError(
                f"symlink {rel_posix!r} is forbidden inside code airlock",
                code="PATH_ESCAPE_DENIED",
            )

    candidate = (repo_root / rel_posix).resolve()
    if not candidate.is_relative_to(root_resolved) or candidate == root_resolved:
        raise ExecutionError(
            f"path {raw_path!r} escapes repository root",
            code="PATH_ESCAPE_DENIED",
        )

    # Defense in depth: also verify resolved repo-relative path against globs.
    resolved_rel = candidate.relative_to(root_resolved).as_posix()
    if _matches_any_glob(resolved_rel, secret_globs):
        raise ExecutionError(
            f"path {rel_posix!r} resolves to a secret_globs path and is strictly invisible",
            code="SECRET_PATH_DENIED",
        )
    if allow_write and _matches_any_glob(resolved_rel, read_only_globs):
        raise ExecutionError(
            f"path {rel_posix!r} resolves to a read_only_globs path and cannot be mutated",
            code="PATH_PROTECTED",
        )
    if must_exist and not candidate.is_file():
        raise ExecutionError(
            f"file {rel_posix!r} does not exist in repository",
            code="FILE_NOT_FOUND",
        )
    return rel_posix, candidate


def _scrubbed_env(
    ephemeral_root: Path, *, extra: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Construct a strict allowlist subprocess environment with isolated HOME/TMPDIR."""
    home_dir = ephemeral_root / "home"
    tmp_dir = ephemeral_root / "tmp"
    home_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    env: dict[str, str] = {}
    for key in _ENV_ALLOWLIST:
        val = os.environ.get(key)
        if val is not None:
            env[key] = val
    env["HOME"] = str(home_dir)
    env["TMPDIR"] = str(tmp_dir)
    env["TEMP"] = str(tmp_dir)
    env["TMP"] = str(tmp_dir)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["UV_NO_SYNC"] = "1"
    env["GIT_TERMINAL_PROMPT"] = "0"
    if extra:
        for k, v in extra.items():
            env[str(k)] = str(v)
    return env


def _run_git(
    repo_root: Path,
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    check: bool = True,
    timeout_s: float = 15.0,
) -> subprocess.CompletedProcess[str]:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(repo_root),
        env=dict(env) if env is not None else None,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        shell=False,
        check=False,
        timeout=timeout_s,
    )
    if check and proc.returncode != 0:
        raise ExecutionError(
            f"git {' '.join(args)} failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}",
            code="GIT_ERROR",
        )
    return proc


def _git_head_sha(repo_root: Path) -> str:
    proc = _run_git(repo_root, ["rev-parse", "HEAD"], check=False)
    if proc.returncode != 0:
        raise ExecutionError(
            f"{repo_root} is not a valid git repository with an initial commit",
            code="NOT_A_GIT_REPO",
        )
    return proc.stdout.strip()


def _git_dir_identity(repo_root: Path) -> tuple[int, int]:
    proc = _run_git(repo_root, ["rev-parse", "--git-common-dir"], check=False)
    if proc.returncode != 0:
        raise ExecutionError(
            f"{repo_root} is not a valid git repository",
            code="NOT_A_GIT_REPO",
        )
    raw = proc.stdout.strip()
    git_dir = Path(raw)
    if not git_dir.is_absolute():
        git_dir = (repo_root / git_dir).resolve()
    else:
        git_dir = git_dir.resolve()
    st = git_dir.stat()
    return int(st.st_dev), int(st.st_ino)


def _run_subprocess_pgroup(
    cmd: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    timeout_s: float,
) -> subprocess.CompletedProcess[str]:
    """Run ``cmd`` in its own session and kill the entire process group on timeout."""
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd),
        env=dict(env),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        shell=False,
        start_new_session=True,
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError, PermissionError, OSError:
            proc.kill()
        with contextlib.suppress(subprocess.TimeoutExpired, OSError):
            proc.communicate(timeout=5.0)
        raise
    return subprocess.CompletedProcess(
        args=list(cmd),
        returncode=int(proc.returncode or 0),
        stdout=stdout or "",
        stderr=stderr or "",
    )


_SANDBOX_WORK_MOUNT = "/__klab_airlock_work__"


def _collect_runtime_ro_binds(paths: Sequence[Path]) -> list[str]:
    """Collect read-only host directories for ``paths``, walking all symlinks step-by-step.

    Handles ``uv``-managed Python layouts where ``.venv/bin/python`` symlinks into a
    version-alias directory (e.g. ``cpython-3.14-linux-x86_64-gnu``) that is itself a
    symlink to the concrete installation (``cpython-3.14.8-linux-x86_64-gnu``), without
    mounting ``$HOME`` or parent workspace directories.
    """
    sys_roots = ("/usr", "/bin", "/lib", "/lib64", "/sbin")
    binds: set[str] = set()
    queue: list[Path] = [Path(p) for p in paths]
    visited: set[str] = set()

    def _add_dir(d: Path) -> None:
        s = os.path.normpath(str(d))
        if not s or s == "/" or not os.path.isdir(s):
            return
        if any(s == r or s.startswith(f"{r}/") for r in sys_roots):
            return
        binds.add(s)

    while queue:
        p = queue.pop()
        p_str = os.path.normpath(str(p))
        if not p_str or p_str in visited:
            continue
        visited.add(p_str)
        if not os.path.lexists(p_str):
            continue
        p_norm = Path(p_str)
        cur = Path("/") if p_norm.is_absolute() else Path()
        for idx, part in enumerate(p_norm.parts):
            if idx == 0 and part == "/":
                cur = Path("/")
                continue
            cur = cur / part
            cur_str = str(cur)
            if os.path.islink(cur_str):
                try:
                    link_target = os.readlink(cur_str)
                except OSError:
                    break
                resolved_step = (
                    Path(link_target)
                    if os.path.isabs(link_target)
                    else (cur.parent / link_target)
                )
                resolved_norm = Path(os.path.normpath(str(resolved_step)))
                if os.path.isdir(cur_str):
                    # Bind BOTH the intermediate symlinked dir path AND its target dir.
                    _add_dir(cur)
                    _add_dir(resolved_norm)
                    rest = p_norm.parts[idx + 1 :]
                    queue.append(
                        resolved_norm.joinpath(*rest) if rest else resolved_norm
                    )
                else:
                    _add_dir(cur.parent)
                    queue.append(resolved_norm)
                break
        else:
            if os.path.isdir(p_str):
                _add_dir(p_norm)
            else:
                _add_dir(p_norm.parent)
        try:
            real_p = p_norm.resolve()
        except OSError:
            continue
        if str(real_p) not in visited:
            queue.append(real_p)

    sorted_binds = sorted(binds, key=lambda x: (len(x), x))
    pruned: list[str] = []
    for d in sorted_binds:
        if any(d.startswith(f"{parent}/") for parent in pruned):
            continue
        pruned.append(d)
    return pruned


def _build_bwrap_command(
    inner_cmd: Sequence[str],
    *,
    worktree_root: Path,
    env: Mapping[str, str],
    extra_ro_paths: Sequence[Path] = (),
) -> list[str]:
    """Wrap ``inner_cmd`` in a networkless ``bwrap`` sandbox exposing only ``/__klab_airlock_work__`` writable."""
    bwrap_bin = shutil.which("bwrap")
    if bwrap_bin is None:
        raise ExecutionError("bwrap executable not found", code="SANDBOX_UNAVAILABLE")

    cmd: list[str] = [
        bwrap_bin,
        "--die-with-parent",
        "--new-session",
        "--unshare-net",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
    ]
    # Mount standard read-only OS runtime roots and fresh isolated /proc, /dev, /tmp
    # BEFORE runtime --ro-bind mounts so a scratch venv under /tmp isn't overmounted.
    for sys_path in (
        "/usr",
        "/bin",
        "/lib",
        "/lib64",
        "/sbin",
        "/etc/alternatives",
        "/etc/ld.so.cache",
        "/etc/ld.so.conf",
        "/etc/ld.so.conf.d",
    ):
        if os.path.exists(sys_path):
            cmd.extend(["--ro-bind", sys_path, sys_path])

    cmd.extend(["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"])

    # Mount only the specific read-only Python runtime / venv / tool dirs (walking
    # intermediate symlinks such as uv's cpython alias dirs) — never $HOME and never
    # the live repository root.
    ro_binds = _collect_runtime_ro_binds(
        [
            Path(sys.executable),
            Path(sys.prefix),
            Path(sys.base_prefix),
            *extra_ro_paths,
        ]
    )
    for d in ro_binds:
        cmd.extend(["--ro-bind", d, d])

    cmd.extend(
        [
            "--bind",
            str(worktree_root.resolve()),
            _SANDBOX_WORK_MOUNT,
            "--chdir",
            _SANDBOX_WORK_MOUNT,
            "--clearenv",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "TMPDIR",
            "/tmp",
            "--setenv",
            "TEMP",
            "/tmp",
            "--setenv",
            "TMP",
            "/tmp",
            "--setenv",
            "PYTHONDONTWRITEBYTECODE",
            "1",
            "--setenv",
            "UV_NO_SYNC",
            "1",
            "--setenv",
            "GIT_TERMINAL_PROMPT",
            "0",
        ]
    )
    py_paths = [f"{_SANDBOX_WORK_MOUNT}/src", _SANDBOX_WORK_MOUNT]
    if not (worktree_root / "src").is_dir():
        py_paths = [_SANDBOX_WORK_MOUNT]
    cmd.extend(["--setenv", "PYTHONPATH", os.pathsep.join(py_paths)])
    path_parts = [str(Path(sys.executable).parent), "/usr/bin", "/bin"]
    for ep in extra_ro_paths:
        ep_dir = str(ep if ep.is_dir() else ep.parent)
        if ep_dir not in path_parts:
            path_parts.insert(0, ep_dir)
    cmd.extend(["--setenv", "PATH", os.pathsep.join(path_parts)])
    for key in ("LANG", "LC_ALL", "TERM"):
        if env.get(key):
            cmd.extend(["--setenv", key, str(env[key])])
    cmd.extend(str(part) for part in inner_cmd)
    return cmd


@lru_cache(maxsize=1)
def is_bwrap_sandbox_available() -> bool:
    """Return True if ``bwrap`` sandboxing can actually execute ``sys.executable`` on this host."""
    if shutil.which("bwrap") is None:
        return False
    try:
        with tempfile.TemporaryDirectory(prefix="klab-bwrap-probe-") as td:
            td_path = Path(td)
            probe_cmd = _build_bwrap_command(
                [sys.executable, "-c", "raise SystemExit(0)"],
                worktree_root=td_path,
                env=_scrubbed_env(td_path),
            )
            proc = subprocess.run(
                probe_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                shell=False,
                check=False,
                timeout=5.0,
            )
            return proc.returncode == 0
    except ExecutionError, OSError, subprocess.TimeoutExpired:
        return False


def _list_visible_files(
    repo_root: Path,
    *,
    secret_globs: Sequence[str],
) -> tuple[str, ...]:
    """Deterministically list all non-secret, non-symlink files inside ``repo_root``."""
    root_resolved = repo_root.resolve()
    found: list[str] = []

    # Fast path for git repositories: honor .gitignore and skip huge ignored dirs (.venv, target).
    if (root_resolved / ".git").exists():
        proc = _run_git(
            root_resolved,
            ["ls-files", "-z", "--cached", "--others", "--exclude-standard"],
            check=False,
        )
        if proc.returncode == 0:
            for raw_rel in proc.stdout.split("\x00"):
                rel = raw_rel.strip()
                if not rel:
                    continue
                parts = rel.split("/")
                if any(seg in _IGNORED_SCAN_DIRS for seg in parts):
                    continue
                if _matches_any_glob(rel, secret_globs):
                    continue
                # Reject symlinks on any component or leaf.
                cur = root_resolved
                is_link = False
                for seg in parts:
                    cur = cur / seg
                    if cur.is_symlink():
                        is_link = True
                        break
                if is_link or not cur.is_file():
                    continue
                found.append(rel)
            found.sort()
            return tuple(dict.fromkeys(found))

    for dirpath, dirnames, filenames in os.walk(root_resolved, followlinks=False):
        dir_p = Path(dirpath)
        kept_dirs: list[str] = []
        for d in sorted(dirnames):
            if d in _IGNORED_SCAN_DIRS:
                continue
            child_d = dir_p / d
            if child_d.is_symlink():
                continue  # Never descend into symlinked directories
            rel_d = child_d.relative_to(root_resolved).as_posix()
            if _matches_any_glob(rel_d, secret_globs) or _matches_any_glob(
                f"{rel_d}/x", secret_globs
            ):
                continue
            kept_dirs.append(d)
        dirnames[:] = kept_dirs

        for fn in sorted(filenames):
            fp = dir_p / fn
            if fp.is_symlink():
                continue  # Symlinks are strictly excluded from airlock visibility
            rel = fp.relative_to(root_resolved).as_posix()
            if _matches_any_glob(rel, secret_globs):
                continue
            found.append(rel)
    found.sort()
    return tuple(found)


@dataclass(frozen=True, slots=True)
class SymbolEntry:
    """Indexed code symbol inside a repository."""

    path: str
    symbol: str
    kind: str
    start_line: int
    end_line: int
    signature: str
    calls: tuple[str, ...] = ()
    test_files: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "symbol": self.symbol,
            "kind": self.kind,
            "start_line": self.start_line,
            "end_line": self.end_line,
            "signature": self.signature,
            "calls": list(self.calls),
            "test_files": list(self.test_files),
        }


@dataclass(frozen=True, slots=True)
class CheckOutcome:
    """Deterministic verification check outcome executed in an isolated worktree."""

    check: str
    ok: bool
    returncode: int
    duration_ms: float
    summary: str
    stdout: str = ""
    stderr: str = ""
    target: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "ok": self.ok,
            "returncode": self.returncode,
            "duration_ms": round(self.duration_ms, 3),
            "summary": self.summary,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "target": self.target,
        }


@dataclass(frozen=True, slots=True)
class CodePatchCard:
    """Structured Worktree Verification Card for CLI JSON and Glass-Box UI."""

    op: str
    path: str
    symbol: str | None
    git_head: str
    before_blob_sha256: str
    after_blob_sha256: str
    patch_sha256: str
    check_receipt_sha256: str
    unified_diff: str
    checks: tuple[CheckOutcome, ...]
    passed: bool
    toolchain: str
    read_only_globs: tuple[str, ...]
    secret_globs: tuple[str, ...]
    plan_hash: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "format": "klab-code-patch-card-v1",
            "op": self.op,
            "path": self.path,
            "symbol": self.symbol,
            "git_head": self.git_head,
            "before_blob_sha256": self.before_blob_sha256,
            "after_blob_sha256": self.after_blob_sha256,
            "patch_sha256": self.patch_sha256,
            "check_receipt_sha256": self.check_receipt_sha256,
            "unified_diff": self.unified_diff,
            "checks": [c.to_dict() for c in self.checks],
            "passed": self.passed,
            "toolchain": self.toolchain,
            "read_only_globs": list(self.read_only_globs),
            "secret_globs": list(self.secret_globs),
            "plan_hash": self.plan_hash,
        }


@runtime_checkable
class ToolchainAdapter(Protocol):
    """4-method pluggable language adapter protocol for :class:`CodeAirlockBackend`."""

    @property
    def name(self) -> str: ...

    def index_symbols(
        self, repo_root: Path, *, visible_files: Sequence[str]
    ) -> tuple[SymbolEntry, ...]: ...

    def locate_symbol_span(self, source_text: str, symbol: str) -> tuple[int, int]: ...

    def discover_tests(
        self, repo_root: Path, target_path: str, *, visible_files: Sequence[str]
    ) -> tuple[str, ...]: ...

    def run_checks(
        self,
        worktree_root: Path,
        *,
        checks: Sequence[str],
        target: str | None,
        env: Mapping[str, str],
        timeout_s: float,
    ) -> tuple[CheckOutcome, ...]: ...


def _extract_call_names(node: ast.AST) -> tuple[str, ...]:
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            fn = sub.func
            if isinstance(fn, ast.Name):
                names.append(fn.id)
            elif isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name):
                names.append(f"{fn.value.id}.{fn.attr}")
    return tuple(dict.fromkeys(names))


def _format_func_signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    args_src = ast.unparse(node.args)
    ret_src = f" -> {ast.unparse(node.returns)}" if node.returns is not None else ""
    return f"{prefix} {node.name}({args_src}){ret_src}"


def _node_start_line(
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
) -> int:
    decs = getattr(node, "decorator_list", ()) or ()
    return min([int(node.lineno), *(int(d.lineno) for d in decs)])


def _extract_imported_names(source_text: str) -> frozenset[str]:
    try:
        tree = ast.parse(source_text)
    except SyntaxError:
        return frozenset()
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                out.add(alias.name)
                out.update(alias.name.split("."))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                out.add(node.module)
                out.update(node.module.split("."))
            for alias in node.names:
                out.add(alias.name)
    return frozenset(out)


class PythonToolchainAdapter:
    """Built-in Python ``ToolchainAdapter`` backed by stdlib ``ast``, ``ruff``, and ``pytest``."""

    name: str = "python"

    def __init__(self) -> None:
        self._rev_graph_cache: dict[
            str,
            tuple[dict[str, set[str]], dict[str, frozenset[str]], dict[str, str]],
        ] = {}

    @staticmethod
    def _build_test_lookup(
        repo_root: Path, visible_files: Sequence[str]
    ) -> tuple[
        dict[str, list[str]],
        list[tuple[str, str]],
        dict[str, list[str]],
        set[str],
    ]:
        """Parse test imports ONCE in O(tests) so index_symbols is O(src + tests)."""
        by_exact_name: dict[str, list[str]] = {}
        test_stems_and_paths: list[tuple[str, str]] = []
        by_import: dict[str, list[str]] = {}
        visible_test_set: set[str] = set()

        for rel in sorted(visible_files):
            if not rel.endswith(".py"):
                continue
            rp = PurePosixPath(rel)
            is_test_file = (
                rp.name.startswith("test_")
                or rp.name.endswith("_test.py")
                or "tests" in rp.parts
            )
            if not is_test_file or rp.name == "__init__.py" or rp.name == "conftest.py":
                continue
            visible_test_set.add(rel)
            by_exact_name.setdefault(rp.name, []).append(rel)
            test_stems_and_paths.append((rp.name, rel))
            fp = repo_root / rel
            if fp.is_file() and not fp.is_symlink():
                try:
                    imported = _extract_imported_names(
                        fp.read_text(encoding="utf-8", errors="replace")
                    )
                except OSError:
                    continue
                for name in imported:
                    by_import.setdefault(name, []).append(rel)
        return by_exact_name, test_stems_and_paths, by_import, visible_test_set

    @staticmethod
    def _lookup_tests_for_path(
        rel: str,
        *,
        by_exact_name: Mapping[str, list[str]],
        test_stems_and_paths: Sequence[tuple[str, str]],
        by_import: Mapping[str, list[str]],
        visible_test_set: set[str],
    ) -> tuple[str, ...]:
        norm = rel.strip().lstrip("/")
        p = PurePosixPath(norm)
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            return (norm,) if norm in visible_test_set else ()

        stem = p.stem
        parts = list(p.with_suffix("").parts)
        if parts and parts[0] == "src":
            parts = parts[1:]
        dotted = ".".join(parts) if parts else stem

        matched: list[str] = []
        prefix = f"test_{stem}_"
        for exact_name in (f"test_{stem}.py", f"{stem}_test.py"):
            for tr in by_exact_name.get(exact_name, ()):
                if tr != norm:
                    matched.append(tr)
        for tname, tr in test_stems_and_paths:
            if tr != norm and tname.startswith(prefix):
                matched.append(tr)
        if dotted:
            for tr in by_import.get(dotted, ()):
                if tr != norm:
                    matched.append(tr)
        if stem and stem != dotted:
            for tr in by_import.get(stem, ()):
                if tr != norm:
                    matched.append(tr)
        return tuple(dict.fromkeys(matched))

    def index_symbols(
        self, repo_root: Path, *, visible_files: Sequence[str]
    ) -> tuple[SymbolEntry, ...]:
        entries: list[SymbolEntry] = []
        by_exact, stems_paths, by_import, visible_tests = self._build_test_lookup(
            repo_root, visible_files
        )
        for rel in sorted(visible_files):
            if not rel.endswith(".py"):
                continue
            fp = repo_root / rel
            if not fp.is_file() or fp.is_symlink():
                continue
            try:
                src = fp.read_text(encoding="utf-8", errors="replace")
                tree = ast.parse(src, filename=rel)
            except OSError, SyntaxError:
                continue
            tests = self._lookup_tests_for_path(
                rel,
                by_exact_name=by_exact,
                test_stems_and_paths=stems_paths,
                by_import=by_import,
                visible_test_set=visible_tests,
            )
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    entries.append(
                        SymbolEntry(
                            path=rel,
                            symbol=node.name,
                            kind=(
                                "async_function"
                                if isinstance(node, ast.AsyncFunctionDef)
                                else "function"
                            ),
                            start_line=_node_start_line(node),
                            end_line=int(node.end_lineno or node.lineno),
                            signature=_format_func_signature(node),
                            calls=_extract_call_names(node),
                            test_files=tests,
                        )
                    )
                elif isinstance(node, ast.ClassDef):
                    bases = ", ".join(ast.unparse(b) for b in node.bases)
                    sig = (
                        f"class {node.name}({bases})" if bases else f"class {node.name}"
                    )
                    entries.append(
                        SymbolEntry(
                            path=rel,
                            symbol=node.name,
                            kind="class",
                            start_line=_node_start_line(node),
                            end_line=int(node.end_lineno or node.lineno),
                            signature=sig,
                            calls=_extract_call_names(node),
                            test_files=tests,
                        )
                    )
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            entries.append(
                                SymbolEntry(
                                    path=rel,
                                    symbol=f"{node.name}.{child.name}",
                                    kind="method",
                                    start_line=_node_start_line(child),
                                    end_line=int(child.end_lineno or child.lineno),
                                    signature=_format_func_signature(child),
                                    calls=_extract_call_names(child),
                                    test_files=tests,
                                )
                            )
        return tuple(entries)

    def locate_symbol_span(self, source_text: str, symbol: str) -> tuple[int, int]:
        sym = symbol.strip()
        if not sym:
            raise ExecutionError("symbol must be non-empty", code="SYMBOL_NOT_FOUND")
        try:
            tree = ast.parse(source_text)
        except SyntaxError as exc:
            raise ExecutionError(
                f"source file has Python syntax error: {exc}", code="SYNTAX_ERROR"
            ) from exc

        top_matches: list[tuple[int, int]] = []
        qualified_matches: list[tuple[int, int]] = []
        method_matches: list[tuple[int, int]] = []

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                span = (_node_start_line(node), int(node.end_lineno or node.lineno))
                if node.name == sym:
                    top_matches.append(span)
                if isinstance(node, ast.ClassDef):
                    for child in node.body:
                        if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                            cspan = (
                                _node_start_line(child),
                                int(child.end_lineno or child.lineno),
                            )
                            if f"{node.name}.{child.name}" == sym:
                                qualified_matches.append(cspan)
                            elif child.name == sym:
                                method_matches.append(cspan)

        if len(qualified_matches) == 1:
            return qualified_matches[0]
        if len(top_matches) == 1:
            return top_matches[0]
        if len(top_matches) > 1 or len(qualified_matches) > 1:
            raise ExecutionError(
                f"symbol {sym!r} matched multiple definitions",
                code="AMBIGUOUS_SYMBOL",
            )
        if len(method_matches) == 1:
            return method_matches[0]
        if len(method_matches) > 1:
            raise ExecutionError(
                f"unqualified method {sym!r} matches multiple classes; qualify as ClassName.{sym}",
                code="AMBIGUOUS_SYMBOL",
            )
        raise ExecutionError(
            f"symbol {sym!r} not found in source file", code="SYMBOL_NOT_FOUND"
        )

    @staticmethod
    def _module_name_for_path(rel_path: str) -> str:
        p = PurePosixPath(rel_path)
        parts = list(p.with_suffix("").parts)
        if parts and parts[0] == "src":
            parts = parts[1:]
        if parts and parts[-1] == "__init__":
            parts = parts[:-1]
        return ".".join(parts)

    @staticmethod
    def _extract_imported_modules(source_text: str, rel_path: str) -> frozenset[str]:
        """Extract imported dotted module paths, resolving relative imports cleanly."""
        try:
            tree = ast.parse(source_text)
        except SyntaxError:
            return frozenset()
        mod_name = PythonToolchainAdapter._module_name_for_path(rel_path)
        is_pkg_init = PurePosixPath(rel_path).name == "__init__.py"
        pkg_parts = (
            mod_name.split(".")
            if (is_pkg_init and mod_name)
            else (mod_name.split(".")[:-1] if mod_name else [])
        )
        out: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    out.add(alias.name)
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    up = node.level - 1
                    base = (
                        pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                    )
                    base_mod = ".".join(
                        [*base, *([node.module] if node.module else [])]
                    )
                else:
                    base_mod = node.module or ""
                if base_mod:
                    out.add(base_mod)
                    for alias in node.names:
                        if alias.name != "*":
                            out.add(f"{base_mod}.{alias.name}")
                else:
                    for alias in node.names:
                        if alias.name != "*":
                            out.add(alias.name)
        return frozenset(out)

    @staticmethod
    def _is_test_path(rel_path: str) -> bool:
        rp = PurePosixPath(rel_path)
        if not rel_path.endswith(".py"):
            return False
        if rp.name in ("__init__.py", "conftest.py"):
            return False
        return rp.name.startswith("test_") or rp.name.endswith("_test.py")

    def _build_reverse_import_graph(
        self, repo_root: Path, visible_files: Sequence[str]
    ) -> tuple[dict[str, set[str]], dict[str, frozenset[str]], dict[str, str]]:
        """Build (and content-cache) cycle-safe reverse-import graph across visible ``.py`` files.

        Keyed strictly by the content digest of visible ``.py`` files (independent of
        ``repo_root``) so consecutive ephemeral worktree checks reuse the parsed graph.
        """
        py_files = [rel for rel in sorted(visible_files) if rel.endswith(".py")]
        hasher = hashlib.sha256()
        file_sources: list[tuple[str, str]] = []
        for rel in py_files:
            fp = repo_root / rel
            if not fp.is_file():
                hasher.update(f"{rel}:missing\n".encode())
                continue
            try:
                raw = fp.read_bytes()
            except OSError:
                hasher.update(f"{rel}:err\n".encode())
                continue
            hasher.update(rel.encode("utf-8"))
            hasher.update(b"\x00")
            hasher.update(raw)
            hasher.update(b"\x00")
            file_sources.append((rel, raw.decode("utf-8", errors="replace")))
        cache_key = hasher.hexdigest()
        cached = self._rev_graph_cache.get(cache_key)
        if cached is not None:
            return cached

        reverse_imports: dict[str, set[str]] = {}
        file_imports: dict[str, frozenset[str]] = {}
        mod_to_rel: dict[str, str] = {}
        for rel, src in file_sources:
            mod = self._module_name_for_path(rel)
            if mod:
                mod_to_rel[mod] = rel
            imported = self._extract_imported_modules(src, rel)
            file_imports[rel] = imported
            for imp in imported:
                reverse_imports.setdefault(imp, set()).add(rel)

        result = (reverse_imports, file_imports, mod_to_rel)
        if len(self._rev_graph_cache) >= 8:
            self._rev_graph_cache.clear()
        self._rev_graph_cache[cache_key] = result
        return result

    def discover_tests(
        self, repo_root: Path, target_path: str, *, visible_files: Sequence[str]
    ) -> tuple[str, ...]:
        norm = target_path.strip().lstrip("/")
        p = PurePosixPath(norm)
        if p.name.startswith("test_") or p.name.endswith("_test.py"):
            return (norm,) if norm in visible_files else ()

        reverse_imports, file_imports, _mod_to_rel = self._build_reverse_import_graph(
            repo_root, visible_files
        )

        # Cycle-safe, depth-bounded BFS over reverse imports starting from target_path.
        # Do not fan out transitively *through* package __init__.py re-exports into
        # unrelated downstream modules (direct package-importing tests still match).
        max_depth = 3
        affected_files: set[str] = {norm}
        queue: deque[tuple[str, int]] = deque([(norm, 0)])
        while queue:
            cur, depth = queue.popleft()
            if depth >= max_depth:
                continue
            cur_mod = self._module_name_for_path(cur)
            candidates: set[str] = set()
            if cur_mod:
                candidates.update(reverse_imports.get(cur_mod, ()))
            for dep_rel in sorted(candidates):
                if dep_rel not in affected_files:
                    affected_files.add(dep_rel)
                    dep_name = PurePosixPath(dep_rel).name
                    if not self._is_test_path(dep_rel) and dep_name != "__init__.py":
                        queue.append((dep_rel, depth + 1))

        affected_mods = {
            self._module_name_for_path(rel)
            for rel in affected_files
            if self._module_name_for_path(rel)
            and PurePosixPath(rel).name != "__init__.py"
        }
        # Only include package __init__ modules when a test explicitly imports the
        # package top-level (avoid pulling an entire monorepo via __init__ re-exports
        # unless target itself IS __init__.py or has zero direct/transitive module hits).
        init_mods = {
            self._module_name_for_path(rel)
            for rel in affected_files
            if self._module_name_for_path(rel)
            and PurePosixPath(rel).name == "__init__.py"
        }
        # Collect top-level symbols defined in target_path so tests importing a
        # re-exported symbol via package __init__ (e.g. ``from pkg import foo``)
        # are included cleanly without fanning out to unrelated sibling submodules.
        init_reexport_targets: set[str] = set()
        if init_mods:
            target_fp = repo_root / norm
            if target_fp.is_file():
                try:
                    t_tree = ast.parse(
                        target_fp.read_text(encoding="utf-8", errors="replace")
                    )
                    target_syms: set[str] = set()
                    for node in t_tree.body:
                        if isinstance(
                            node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
                        ):
                            target_syms.add(node.name)
                        elif isinstance(node, ast.Assign):
                            for tgt in node.targets:
                                if isinstance(tgt, ast.Name):
                                    target_syms.add(tgt.id)
                        elif isinstance(node, ast.AnnAssign) and isinstance(
                            node.target, ast.Name
                        ):
                            target_syms.add(node.target.id)
                    for imod in init_mods:
                        for sym in target_syms:
                            init_reexport_targets.add(f"{imod}.{sym}")
                except OSError, SyntaxError:
                    pass
        affected_stems = {
            PurePosixPath(rel).stem
            for rel in affected_files
            if PurePosixPath(rel).stem and PurePosixPath(rel).stem != "__init__"
        }

        matched: list[str] = []
        for rel in sorted(visible_files):
            if rel == norm or not self._is_test_path(rel):
                continue
            if rel in affected_files:
                matched.append(rel)
                continue
            rp = PurePosixPath(rel)
            if any(
                rp.name == f"test_{st}.py"
                or rp.name == f"{st}_test.py"
                or rp.name.startswith(f"test_{st}_")
                for st in affected_stems
            ):
                matched.append(rel)
                continue
            imp = file_imports.get(rel, frozenset())
            if (affected_mods and not imp.isdisjoint(affected_mods)) or (
                init_reexport_targets and not imp.isdisjoint(init_reexport_targets)
            ):
                matched.append(rel)
        if not matched and init_mods:
            for rel in sorted(visible_files):
                if rel == norm or not self._is_test_path(rel):
                    continue
                imp = file_imports.get(rel, frozenset())
                if not imp.isdisjoint(init_mods):
                    matched.append(rel)
        return tuple(dict.fromkeys(matched))

    def _resolve_ruff(self) -> str | None:
        for base in (
            Path(sys.executable).parent,
            Path(sys.executable).resolve().parent,
        ):
            sibling = base / "ruff"
            if sibling.is_file() and os.access(sibling, os.X_OK):
                return str(sibling)
        return shutil.which("ruff")

    def _resolve_pytest(self) -> tuple[list[str], tuple[Path, ...]] | None:
        """Resolve a working pytest command plus any extra bwrap read-only paths.

        Prefers ``sys.executable -m pytest`` when pytest is importable in the
        current interpreter, and falls back to an external ``pytest`` executable
        on ``PATH`` (e.g. when running neural inference in an XPU runtime venv
        that lacks test tooling) while collecting its venv/interpreter roots so
        ``bwrap`` can bind-mount them read-only.
        """
        if importlib.util.find_spec("pytest") is not None:
            return ([sys.executable, "-m", "pytest"], ())
        pytest_bin = shutil.which("pytest")
        if pytest_bin is None:
            return None
        p = Path(pytest_bin)
        extra: list[Path] = [p]
        if p.parent.name in ("bin", "Scripts") and p.parent.parent != p.parent:
            extra.append(p.parent.parent)
        try:
            with p.open("rb") as fh:
                first_line = fh.readline(512).decode("utf-8", errors="ignore").strip()
            if first_line.startswith("#!"):
                shebang_parts = first_line[2:].strip().split()
                if shebang_parts:
                    interp = Path(shebang_parts[0])
                    if interp.is_absolute() and interp.exists():
                        for candidate in (interp, interp.resolve()):
                            extra.append(candidate)
                            if (
                                candidate.parent.name in ("bin", "Scripts")
                                and candidate.parent.parent != candidate.parent
                            ):
                                extra.append(candidate.parent.parent)
        except OSError:
            pass
        return ([pytest_bin], tuple(extra))

    def run_checks(
        self,
        worktree_root: Path,
        *,
        checks: Sequence[str],
        target: str | None,
        env: Mapping[str, str],
        timeout_s: float,
        sandbox: Literal["bwrap", "none"] = "none",
        explicit_pytest_target: bool = False,
    ) -> tuple[CheckOutcome, ...]:
        norm_checks = tuple(str(c).strip().lower() for c in checks if str(c).strip())
        for chk in norm_checks:
            if chk not in _VALID_PYTHON_CHECKS:
                raise ExecutionError(
                    f"unsupported python toolchain check {chk!r}; allowed: {sorted(_VALID_PYTHON_CHECKS)}",
                    code="UNSUPPORTED_CHECK",
                )

        run_env = dict(env)
        py_paths = [str(worktree_root)]
        src_dir = worktree_root / "src"
        if src_dir.is_dir():
            py_paths.insert(0, str(src_dir))
        if run_env.get("PYTHONPATH"):
            py_paths.append(run_env["PYTHONPATH"])
        run_env["PYTHONPATH"] = os.pathsep.join(py_paths)

        outcomes: list[CheckOutcome] = []
        for chk in norm_checks:
            t0 = time.perf_counter()
            if chk == "syntax":
                py_files: list[Path] = []
                if target:
                    tp = worktree_root / target
                    if tp.is_file() and tp.suffix == ".py":
                        py_files = [tp]
                    elif tp.is_dir():
                        py_files = sorted(tp.rglob("*.py"))
                if not py_files:
                    py_files = [
                        worktree_root / rel
                        for rel in _list_visible_files(worktree_root, secret_globs=())
                        if rel.endswith(".py")
                    ]
                errors: list[str] = []
                for pf in py_files:
                    try:
                        src = pf.read_text(encoding="utf-8")
                        compile(ast.parse(src, filename=str(pf)), str(pf), "exec")
                    except (SyntaxError, ValueError, OSError) as exc:
                        rel_err = pf.relative_to(worktree_root).as_posix()
                        errors.append(f"{rel_err}: {exc}")
                dt_ms = (time.perf_counter() - t0) * 1000.0
                if errors:
                    outcomes.append(
                        CheckOutcome(
                            check="syntax",
                            ok=False,
                            returncode=1,
                            duration_ms=dt_ms,
                            summary=f"{len(errors)} syntax error(s)",
                            stderr=_truncate_output("\n".join(errors)),
                            target=target or ".",
                        )
                    )
                else:
                    outcomes.append(
                        CheckOutcome(
                            check="syntax",
                            ok=True,
                            returncode=0,
                            duration_ms=dt_ms,
                            summary=f"syntax ok ({len(py_files)} file(s))",
                            target=target or ".",
                        )
                    )
            elif chk == "ruff":
                ruff_bin = self._resolve_ruff()
                if ruff_bin is None:
                    raise ExecutionError(
                        "ruff executable not found for requested 'ruff' check",
                        code="TOOLCHAIN_UNAVAILABLE",
                    )
                inner_cmd = [ruff_bin, "check", "--no-cache"]
                has_ruff_cfg = (worktree_root / "ruff.toml").is_file() or (
                    worktree_root / ".ruff.toml"
                ).is_file()
                if not has_ruff_cfg:
                    pyproject_fp = worktree_root / "pyproject.toml"
                    if pyproject_fp.is_file():
                        try:
                            import tomllib

                            pp_data = tomllib.loads(
                                pyproject_fp.read_text(encoding="utf-8")
                            )
                            tool_tbl = pp_data.get("tool")
                            has_ruff_cfg = (
                                isinstance(tool_tbl, dict) and "ruff" in tool_tbl
                            )
                        except Exception:  # noqa: BLE001
                            has_ruff_cfg = False
                if not has_ruff_cfg:
                    # Without a repo-declared Ruff config, enforce Ruff's standard core
                    # error/pyflakes rules (E4, E7, E9, F) so host Ruff version upgrades
                    # cannot reject valid code on optional style/refactor suggestions.
                    inner_cmd.extend(["--isolated", "--select", "E4,E7,E9,F"])
                if target:
                    inner_cmd.append(target)
                else:
                    inner_cmd.append(".")
                exec_cmd = (
                    _build_bwrap_command(
                        inner_cmd,
                        worktree_root=worktree_root,
                        env=run_env,
                        extra_ro_paths=(Path(ruff_bin),),
                    )
                    if sandbox == "bwrap"
                    else inner_cmd
                )
                try:
                    proc = _run_subprocess_pgroup(
                        exec_cmd,
                        cwd=worktree_root,
                        env=run_env,
                        timeout_s=timeout_s,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ok = proc.returncode == 0
                    outcomes.append(
                        CheckOutcome(
                            check="ruff",
                            ok=ok,
                            returncode=int(proc.returncode),
                            duration_ms=dt_ms,
                            summary="ruff pass"
                            if ok
                            else f"ruff failed (rc={proc.returncode})",
                            stdout=_truncate_output(proc.stdout.strip()),
                            stderr=_truncate_output(proc.stderr.strip()),
                            target=target or ".",
                        )
                    )
                except subprocess.TimeoutExpired:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    outcomes.append(
                        CheckOutcome(
                            check="ruff",
                            ok=False,
                            returncode=-1,
                            duration_ms=dt_ms,
                            summary=f"ruff timed out after {timeout_s:.1f}s",
                            target=target or ".",
                        )
                    )
            elif chk == "pytest":
                pytest_resolved = self._resolve_pytest()
                if pytest_resolved is None:
                    raise ExecutionError(
                        "pytest executable not found for requested 'pytest' check",
                        code="TOOLCHAIN_UNAVAILABLE",
                    )
                pytest_prefix, pytest_extra_ro = pytest_resolved
                if sandbox == "bwrap":
                    basetemp_str = "/tmp/pytest-base"
                    cachedir_str = "/tmp/pytest-cache"
                else:
                    tmp_base = Path(run_env["TMPDIR"])
                    basetemp_str = str(tmp_base / "pytest-base")
                    cachedir_str = str(tmp_base / "pytest-cache")
                inner_cmd = [
                    *pytest_prefix,
                    "-q",
                    "--tb=short",
                    "-o",
                    "verbosity_assertions=2",
                    "-o",
                    f"cache_dir={cachedir_str}",
                    f"--basetemp={basetemp_str}",
                ]
                if target:
                    tp = worktree_root / target
                    if explicit_pytest_target:
                        inner_cmd.extend(["-o", "python_files=*.py", target])
                    elif tp.is_dir() or (
                        tp.is_file()
                        and (
                            tp.name.startswith("test_") or tp.name.endswith("_test.py")
                        )
                    ):
                        inner_cmd.append(target)
                    else:
                        visible = _list_visible_files(worktree_root, secret_globs=())
                        discovered = self.discover_tests(
                            worktree_root, target, visible_files=visible
                        )
                        if discovered:
                            inner_cmd.extend(discovered)
                exec_cmd = (
                    _build_bwrap_command(
                        inner_cmd,
                        worktree_root=worktree_root,
                        env=run_env,
                        extra_ro_paths=pytest_extra_ro,
                    )
                    if sandbox == "bwrap"
                    else inner_cmd
                )
                try:
                    proc = _run_subprocess_pgroup(
                        exec_cmd,
                        cwd=worktree_root,
                        env=run_env,
                        timeout_s=timeout_s,
                    )
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    ok = proc.returncode == 0
                    last_line = ""
                    for ln in reversed(proc.stdout.splitlines()):
                        if ln.strip():
                            last_line = ln.strip()
                            break
                    empty_oracle = False
                    if explicit_pytest_target:
                        # Parse ONLY pytest's final summary line so warnings or print output
                        # emitting "1 passed" on a skipped-only oracle cannot spoof a pass.
                        passed_match = re.search(r"\b(\d+)\s+passed\b", last_line)
                        if proc.returncode == 5 or (
                            ok
                            and (passed_match is None or int(passed_match.group(1)) < 1)
                        ):
                            ok = False
                            empty_oracle = True
                    if empty_oracle:
                        summary_str = (
                            f"HIDDEN_ORACLE_EMPTY: no tests passed in {target}"
                        )
                    else:
                        summary_str = last_line or (
                            "pytest pass"
                            if ok
                            else f"pytest failed (rc={proc.returncode})"
                        )
                    outcomes.append(
                        CheckOutcome(
                            check="pytest",
                            ok=ok,
                            returncode=int(proc.returncode),
                            duration_ms=dt_ms,
                            summary=summary_str,
                            stdout=_truncate_output(proc.stdout.strip()),
                            stderr=_truncate_output(proc.stderr.strip()),
                            target=target or ".",
                        )
                    )
                except subprocess.TimeoutExpired:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    outcomes.append(
                        CheckOutcome(
                            check="pytest",
                            ok=False,
                            returncode=-1,
                            duration_ms=dt_ms,
                            summary=f"pytest timed out after {timeout_s:.1f}s",
                            target=target or ".",
                        )
                    )
        return tuple(outcomes)


ToolchainBuilder = Callable[[], ToolchainAdapter]


@dataclass(frozen=True, slots=True)
class ToolchainSpec:
    """Registration descriptor for a built-in or ``klab.toolchains`` plugin adapter."""

    name: str
    build: ToolchainBuilder
    description: str = ""
    source: str = "builtin"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _TOOLCHAIN_NAME_RE.fullmatch(
            self.name
        ):
            raise ValueError(f"invalid toolchain name: {self.name!r}")


BUILTIN_TOOLCHAINS: Mapping[str, ToolchainSpec] = {
    "python": ToolchainSpec(
        name="python",
        build=PythonToolchainAdapter,
        description="Stdlib AST symbol indexer, test discovery, and bounded syntax/ruff/pytest verifier",
    ),
}


def _load_external_toolchain(
    name: str, *, matches: Sequence[Any] | None = None
) -> ToolchainSpec | None:
    resolved = (
        list(matches)
        if matches is not None
        else [
            entry
            for entry in entry_points(group=TOOLCHAIN_ENTRY_POINT_GROUP)
            if entry.name == name
        ]
    )
    if not resolved:
        return None
    if len(resolved) > 1:
        owners = sorted(
            entry.dist.name if entry.dist is not None else entry.value
            for entry in resolved
        )
        raise ValueError(
            f"toolchain {name!r} is registered by more than one package: {', '.join(owners)}"
        )
    entry = resolved[0]
    loaded = entry.load()
    if not isinstance(loaded, ToolchainSpec):
        raise TypeError(
            f"entry point {name!r} ({entry.value}) must name a klab.ir.code_airlock.ToolchainSpec"
        )
    if loaded.name != name:
        raise ValueError(
            f"entry point {name!r} names toolchain {loaded.name!r}; the two must match"
        )
    source = (
        f"{entry.dist.name} {entry.dist.version}"
        if entry.dist is not None
        else entry.value
    )
    return replace(loaded, source=source)


def discover_toolchains(*, include_builtins: bool = True) -> dict[str, ToolchainSpec]:
    """Discover all built-in and installed ``klab.toolchains`` adapters."""
    specs: dict[str, ToolchainSpec] = (
        dict(BUILTIN_TOOLCHAINS) if include_builtins else {}
    )
    by_name: dict[str, list[Any]] = {}
    for entry in entry_points(group=TOOLCHAIN_ENTRY_POINT_GROUP):
        by_name.setdefault(entry.name, []).append(entry)
    for name in sorted(by_name):
        if name in BUILTIN_TOOLCHAINS:
            raise ValueError(
                f"external klab.toolchains entry point {name!r} collides with built-in toolchain"
            )
        loaded = _load_external_toolchain(name, matches=by_name[name])
        if loaded is not None:
            specs[name] = loaded
    return specs


def build_toolchain(name: str) -> ToolchainAdapter:
    """Instantiate a validated :class:`ToolchainAdapter` by registered name."""
    spec = BUILTIN_TOOLCHAINS.get(name)
    if spec is None and isinstance(name, str) and _TOOLCHAIN_NAME_RE.fullmatch(name):
        spec = _load_external_toolchain(name)
    if spec is None:
        raise ValueError(
            f"unknown toolchain {name!r}; built-ins: {', '.join(sorted(BUILTIN_TOOLCHAINS))}"
        )
    adapter = spec.build()
    if not isinstance(adapter, ToolchainAdapter):
        raise TypeError(
            f"toolchain builder for {name!r} returned {type(adapter).__name__}, expected ToolchainAdapter"
        )
    if adapter.name != spec.name:
        raise ValueError(
            f"toolchain builder for {name!r} returned adapter named {adapter.name!r}"
        )
    return adapter


def _locate_ast_symbol_slot(
    tree: ast.Module, symbol: str
) -> tuple[str, int, int | None, str]:
    """Locate the unique AST container slot for ``symbol`` matching ``locate_symbol_span``.

    Returns ``(resolution_kind, top_idx, child_idx, def_group)`` where ``def_group`` is
    ``"func"`` for ``FunctionDef``/``AsyncFunctionDef`` and ``"class"`` for ``ClassDef``.
    """
    sym = symbol.strip()
    top_matches: list[tuple[int, str]] = []
    qualified_matches: list[tuple[int, int, str]] = []
    method_matches: list[tuple[int, int, str]] = []

    for top_idx, node in enumerate(tree.body):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            def_group = "class" if isinstance(node, ast.ClassDef) else "func"
            if node.name == sym:
                top_matches.append((top_idx, def_group))
            if isinstance(node, ast.ClassDef):
                for child_idx, child in enumerate(node.body):
                    if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        if f"{node.name}.{child.name}" == sym:
                            qualified_matches.append((top_idx, child_idx, "func"))
                        elif child.name == sym:
                            method_matches.append((top_idx, child_idx, "func"))

    if len(qualified_matches) == 1:
        t_idx, c_idx, grp = qualified_matches[0]
        return ("qualified", t_idx, c_idx, grp)
    if len(top_matches) == 1:
        t_idx, grp = top_matches[0]
        return ("top", t_idx, None, grp)
    if len(top_matches) > 1 or len(qualified_matches) > 1:
        raise ExecutionError(
            f"patch left symbol {sym!r} multiply defined",
            code="SYMBOL_BOUNDARY_VIOLATION",
        )
    if len(method_matches) == 1:
        t_idx, c_idx, grp = method_matches[0]
        return ("method", t_idx, c_idx, grp)
    if len(method_matches) > 1:
        raise ExecutionError(
            f"patch left unqualified method {sym!r} multiply defined",
            code="SYMBOL_BOUNDARY_VIOLATION",
        )
    raise ExecutionError(
        f"patch removed or renamed declared symbol {sym!r}",
        code="SYMBOL_BOUNDARY_VIOLATION",
    )


def _verify_python_symbol_boundary(
    original_text: str,
    candidate_text: str,
    symbol: str,
    rel_path: str,
) -> None:
    """Enforce that a ``PROPOSE_PATCH`` edit mutates ONLY the declared Python symbol AST."""
    orig_tree = ast.parse(original_text)
    try:
        cand_tree = ast.parse(candidate_text)
    except SyntaxError as exc:
        raise ExecutionError(
            f"patch produced invalid Python syntax in {rel_path!r}: {exc.msg}",
            code="SYNTAX_ERROR",
        ) from None

    orig_slot = _locate_ast_symbol_slot(orig_tree, symbol)
    cand_slot = _locate_ast_symbol_slot(cand_tree, symbol)
    if orig_slot != cand_slot:
        raise ExecutionError(
            f"patch on {symbol!r} in {rel_path!r} altered symbol kind or surrounding declarations",
            code="SYMBOL_BOUNDARY_VIOLATION",
        )

    _, top_idx, child_idx, _ = orig_slot
    if child_idx is None:
        orig_tree.body[top_idx] = ast.Pass()
        cand_tree.body[top_idx] = ast.Pass()
    else:
        orig_cls = orig_tree.body[top_idx]
        cand_cls = cand_tree.body[top_idx]
        assert isinstance(orig_cls, ast.ClassDef) and isinstance(cand_cls, ast.ClassDef)
        orig_cls.body[child_idx] = ast.Pass()
        cand_cls.body[child_idx] = ast.Pass()

    if ast.dump(orig_tree, include_attributes=False) != ast.dump(
        cand_tree, include_attributes=False
    ):
        raise ExecutionError(
            f"patch on {symbol!r} in {rel_path!r} modified AST outside the declared symbol boundary",
            code="SYMBOL_BOUNDARY_VIOLATION",
        )


def materialize_seed_git_repo(
    seed_files: Mapping[str, str],
    target_dir: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Deterministically materialize inline YAML ``seed_files`` into a real ``git init`` repo."""
    repo_dir = Path(target_dir).resolve()
    if repo_dir.exists():
        if not overwrite:
            if (repo_dir / ".git").exists():
                return repo_dir
            raise FileExistsError(
                f"target directory {repo_dir} already exists without a .git repository; "
                "pass overwrite=True to replace it"
            )
        shutil.rmtree(repo_dir)
    repo_dir.mkdir(parents=True, exist_ok=True)
    for rel_path, content in sorted(seed_files.items()):
        cleaned = str(rel_path).strip()
        if (
            not cleaned
            or cleaned.startswith("/")
            or "\\" in cleaned
            or "\x00" in cleaned
            or any(seg in ("", ".", "..", ".git") for seg in cleaned.split("/"))
        ):
            raise ValueError(f"invalid seed_files relative path: {rel_path!r}")
        dest = (repo_dir / cleaned).resolve()
        if not dest.is_relative_to(repo_dir):
            raise ValueError(f"seed_files path escapes target repo: {rel_path!r}")
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(str(content), encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="klab-git-init-") as tmp:
        env = _scrubbed_env(
            Path(tmp),
            extra={
                "GIT_AUTHOR_NAME": "klab-airlock",
                "GIT_AUTHOR_EMAIL": "airlock@local.invalid",
                "GIT_COMMITTER_NAME": "klab-airlock",
                "GIT_COMMITTER_EMAIL": "airlock@local.invalid",
                "GIT_AUTHOR_DATE": "2026-01-01T00:00:00Z",
                "GIT_COMMITTER_DATE": "2026-01-01T00:00:00Z",
            },
        )
        _run_git(repo_dir, ["init", "-q"], env=env)
        _run_git(repo_dir, ["config", "user.name", "klab-airlock"], env=env)
        _run_git(repo_dir, ["config", "user.email", "airlock@local.invalid"], env=env)
        _run_git(repo_dir, ["add", "-A"], env=env)
        _run_git(repo_dir, ["commit", "-q", "-m", "Initial airlock fixture"], env=env)
    return repo_dir


class CodeAirlockBackend:
    """Generic security-first code discovery and worktree-verified patch airlock."""

    name: str = "code"
    ops: tuple[str, ...] = (
        "FIND_SYMBOL",
        "GET_SYMBOL",
        "LIST_TESTS",
        "RUN_CHECKS",
        "PROPOSE_REPLACE",
        "PROPOSE_PATCH",
    )
    mutating_ops: tuple[str, ...] = ("PROPOSE_REPLACE", "PROPOSE_PATCH")

    def __init__(
        self,
        *,
        repo_root: Path | str,
        toolchain: str | ToolchainAdapter = "python",
        checks: Sequence[str] = DEFAULT_CHECKS,
        read_only_globs: Sequence[str] = DEFAULT_READ_ONLY_GLOBS,
        secret_globs: Sequence[str] = DEFAULT_SECRET_GLOBS,
        timeout_s: float = DEFAULT_TIMEOUT_S,
        allow_unsandboxed_checks: bool = False,
        payload_store: PatchPayloadStore | None = None,
        payload_store_dir: Path | str | None = None,
    ) -> None:
        root = Path(repo_root).resolve()
        if not root.is_dir():
            raise ValueError(f"code airlock repo_root does not exist: {repo_root}")
        self.repo_root: Path = root
        self.adapter: ToolchainAdapter = (
            toolchain
            if isinstance(toolchain, ToolchainAdapter)
            else build_toolchain(str(toolchain))
        )
        self.checks: tuple[str, ...] = tuple(
            str(c).strip().lower() for c in checks if str(c).strip()
        )
        if not self.checks:
            raise ValueError("code airlock requires at least one check")
        self.read_only_globs: tuple[str, ...] = tuple(str(g) for g in read_only_globs)
        self.secret_globs: tuple[str, ...] = tuple(str(g) for g in secret_globs)
        self.timeout_s: float = float(timeout_s)
        if self.timeout_s <= 0.0:
            raise ValueError(f"timeout_s must be > 0, got {timeout_s!r}")
        self.allow_unsandboxed_checks: bool = bool(allow_unsandboxed_checks)
        if payload_store is not None:
            self.payload_store: PatchPayloadStore = payload_store
        else:
            self.payload_store = PatchPayloadStore(store_dir=payload_store_dir)
        if (
            self.payload_store.store_dir is not None
            and self.payload_store.store_dir.resolve().is_relative_to(self.repo_root)
        ):
            raise ValueError(
                "payload_store_dir must be outside repo_root so patch payloads "
                f"never appear in visible_files(): {self.payload_store.store_dir}"
            )
        # Ensure repo is a real git repo with HEAD immediately.
        _git_head_sha(self.repo_root)
        self.last_patch_card: CodePatchCard | None = None
        self.last_normalized_unified_diff: str | None = None
        self.last_read_blob_sha256: dict[str, str] = {}
        self._symbol_cache_key: tuple[str, tuple[tuple[str, int, int], ...]] | None = (
            None
        )
        self._symbol_cache_value: tuple[SymbolEntry, ...] | None = None

    def _index_cache_key(self) -> tuple[str, tuple[tuple[str, int, int], ...]]:
        head_sha = _git_head_sha(self.repo_root)
        proc = _run_git(
            self.repo_root,
            ["status", "--porcelain", "-z", "-uall"],
            check=False,
        )
        dirty_items: list[tuple[str, int, int]] = []
        if proc.returncode == 0 and proc.stdout:
            tokens = proc.stdout.split("\x00")
            i = 0
            while i < len(tokens):
                entry = tokens[i]
                i += 1
                if len(entry) < 4:
                    continue
                status = entry[:2]
                rel = entry[3:]
                if status[0] in ("R", "C") or status[1] in ("R", "C"):
                    i += 1
                if not rel or _matches_any_glob(rel, self.secret_globs):
                    continue
                fp = self.repo_root / rel
                if fp.is_symlink():
                    continue
                if fp.is_file():
                    st = fp.stat()
                    dirty_items.append((rel, int(st.st_mtime_ns), int(st.st_size)))
                else:
                    dirty_items.append((rel, -1, -1))
        dirty_items.sort()
        return head_sha, tuple(dirty_items)

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def target_identity(self) -> str:
        st_dev, st_ino = _git_dir_identity(self.repo_root)
        payload = {
            "backend": self.name,
            "repo_root": str(self.repo_root),
            "git_dev": st_dev,
            "git_ino": st_ino,
            "toolchain": self.adapter.name,
            "checks": list(self.checks),
            "read_only_globs": list(self.read_only_globs),
            "secret_globs": list(self.secret_globs),
        }
        return f"code:{canonical_digest(payload)[:24]}"

    def visible_files(self) -> tuple[str, ...]:
        return _list_visible_files(self.repo_root, secret_globs=self.secret_globs)

    def index_symbols(self) -> tuple[SymbolEntry, ...]:
        cache_key = self._index_cache_key()
        if self._symbol_cache_key == cache_key and self._symbol_cache_value is not None:
            return self._symbol_cache_value
        entries = self.adapter.index_symbols(
            self.repo_root, visible_files=self.visible_files()
        )
        self._symbol_cache_key = cache_key
        self._symbol_cache_value = entries
        return entries

    def _compute_candidate_text(
        self,
        op: str,
        args: tuple[int | float | str, ...],
        original_text: str,
        *,
        before_blob_sha: str | None = None,
    ) -> tuple[str, str | None]:
        if op == "PROPOSE_REPLACE":
            if len(args) != 3 or not all(isinstance(a, str) for a in args):
                raise ExecutionError(
                    "code.PROPOSE_REPLACE requires (path: str, old_snippet: str, new_snippet: str)",
                    code="INVALID_ARGS",
                )
            old_snippet = str(args[1])
            new_snippet = str(args[2])
            if not old_snippet:
                raise ExecutionError(
                    "code.PROPOSE_REPLACE old_snippet must be non-empty",
                    code="INVALID_ARGS",
                )
            occurrences = original_text.count(old_snippet)
            if occurrences == 0:
                raise ExecutionError(
                    f"snippet not found in {args[0]!r}",
                    code="SNIPPET_NOT_FOUND",
                )
            if occurrences > 1:
                raise ExecutionError(
                    f"snippet matched {occurrences} locations in {args[0]!r}; must match exactly once",
                    code="AMBIGUOUS_SNIPPET",
                )
            return original_text.replace(old_snippet, new_snippet, 1), None

        if op == "PROPOSE_PATCH":
            if len(args) != 3 or not all(isinstance(a, str) for a in args):
                raise ExecutionError(
                    "code.PROPOSE_PATCH requires (path: str, symbol: str, new_body: str)",
                    code="INVALID_ARGS",
                )
            symbol = str(args[1]).strip()
            new_body = str(args[2])
            if new_body.strip().startswith(PATCH_HANDLE_PREFIX):
                new_body = self.payload_store.get(new_body.strip())
            if not new_body.strip():
                raise ExecutionError(
                    "code.PROPOSE_PATCH new_body must be non-empty",
                    code="INVALID_ARGS",
                )
            start_line, end_line = self.adapter.locate_symbol_span(
                original_text, symbol
            )
            orig_lines = original_text.splitlines(keepends=True)

            if is_hunk_payload(new_body):
                expected_blob_sha = extract_hunk_base_blob_sha256(new_body)
                if (
                    expected_blob_sha is not None
                    and before_blob_sha is not None
                    and expected_blob_sha != before_blob_sha
                ):
                    raise ExecutionError(
                        f"source file {args[0]!r} changed since symbol context was read "
                        f"(expected {expected_blob_sha[:12]}, got {before_blob_sha[:12]})",
                        code="STALE_SOURCE_CONTEXT",
                    )
                span_text = "".join(orig_lines[start_line - 1 : end_line])
                updated_span = apply_hunk_blocks_to_span(
                    span_text,
                    new_body,
                    target_label=f"{symbol} in {args[0]}",
                )
                candidate_text = (
                    "".join(orig_lines[: start_line - 1])
                    + updated_span
                    + "".join(orig_lines[end_line:])
                )
                if str(args[0]).endswith(".py"):
                    _verify_python_symbol_boundary(
                        original_text, candidate_text, symbol, str(args[0])
                    )
                return candidate_text, symbol

            first_line = orig_lines[start_line - 1]
            orig_indent = first_line[: len(first_line) - len(first_line.lstrip(" \t"))]

            body_clean = new_body.replace("\r\n", "\n")
            if orig_indent:
                non_empty = [ln for ln in body_clean.splitlines() if ln.strip()]
                min_lead = (
                    min(len(ln) - len(ln.lstrip(" \t")) for ln in non_empty)
                    if non_empty
                    else 0
                )
                if min_lead < len(orig_indent):
                    body_clean = textwrap.indent(
                        textwrap.dedent(body_clean).strip("\n"), orig_indent
                    )
            if not body_clean.endswith("\n"):
                body_clean += "\n"
            replacement_lines = body_clean.splitlines(keepends=True)
            new_lines = (
                orig_lines[: start_line - 1] + replacement_lines + orig_lines[end_line:]
            )
            candidate_text = "".join(new_lines)
            if str(args[0]).endswith(".py"):
                _verify_python_symbol_boundary(
                    original_text, candidate_text, symbol, str(args[0])
                )
            return candidate_text, symbol

        raise ExecutionError(f"unsupported mutating code op {op!r}", code="UNKNOWN_OP")

    def _run_in_ephemeral_worktree(
        self,
        *,
        head_sha: str,
        rel_path: str | None = None,
        candidate_bytes: bytes | None = None,
        target: str | None = None,
        checks_override: Sequence[str] | None = None,
        extra_ephemeral_files: Mapping[str, bytes] | None = None,
        explicit_pytest_target: bool = False,
    ) -> tuple[CheckOutcome, ...]:
        active_checks = (
            tuple(checks_override) if checks_override is not None else self.checks
        )
        needs_code_exec = any(chk not in _STATIC_CHECKS for chk in active_checks)
        bwrap_ok = is_bwrap_sandbox_available()
        if needs_code_exec and not bwrap_ok and not self.allow_unsandboxed_checks:
            raise ExecutionError(
                "OS sandbox (bwrap) is unavailable; refusing to execute untrusted code checks "
                f"({', '.join(self.checks)}) before approval. Install bubblewrap or explicitly "
                "set allow_unsandboxed_checks=True for trusted local fixtures.",
                code="SANDBOX_UNAVAILABLE",
            )
        sandbox_mode: Literal["bwrap", "none"] = "bwrap" if bwrap_ok else "none"

        tmp_parent = Path(tempfile.mkdtemp(prefix="klab-code-airlock-wt-"))
        wt_dir = tmp_parent / "worktree"
        wt_dir.mkdir(parents=True, exist_ok=True)
        wt_resolved = wt_dir.resolve()
        env = _scrubbed_env(tmp_parent)
        try:
            # Stream a standalone detached snapshot of HEAD with ZERO .git directory or
            # worktree pointer back to self.repo_root, stripping symlinks and secret_globs
            # without buffering the entire repository tarball in memory.
            arch_proc = subprocess.Popen(
                ["git", "archive", "--format=tar", head_sha],
                cwd=str(self.repo_root),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                shell=False,
            )
            assert arch_proc.stdout is not None and arch_proc.stderr is not None
            tar_error: Exception | None = None
            try:
                with tarfile.open(fileobj=arch_proc.stdout, mode="r|") as tf:
                    for member in tf:
                        if not member.isfile():
                            # Skip directories (created on demand), symlinks, hardlinks, devices.
                            continue
                        rel = PurePosixPath(member.name).as_posix().lstrip("./")
                        if not rel or rel == "." or rel.startswith("/"):
                            continue
                        parts = rel.split("/")
                        if any(seg in ("", ".", "..", ".git") for seg in parts):
                            continue
                        if any(seg in _IGNORED_SCAN_DIRS for seg in parts):
                            continue
                        if _matches_any_glob(rel, self.secret_globs):
                            continue
                        dest = (wt_resolved / rel).resolve()
                        if not dest.is_relative_to(wt_resolved):
                            continue
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        extracted = tf.extractfile(member)
                        if extracted is not None:
                            with dest.open("wb") as out_fh:
                                shutil.copyfileobj(extracted, out_fh)
            except (tarfile.TarError, OSError) as exc:
                tar_error = exc
            finally:
                # Drain any trailing tar blocking-factor zero padding so git archive
                # exits 0 instead of receiving SIGPIPE (-13) when stdout closes.
                with contextlib.suppress(OSError):
                    if tar_error is None:
                        while arch_proc.stdout.read(65536):
                            pass
                    arch_proc.stdout.close()
            stderr_bytes = arch_proc.stderr.read()
            arch_rc = arch_proc.wait(timeout=30.0)
            if arch_rc != 0:
                raise ExecutionError(
                    f"git archive failed (rc={arch_rc}): "
                    f"{stderr_bytes.decode('utf-8', errors='replace').strip()}",
                    code="GIT_ERROR",
                )
            if tar_error is not None:
                raise ExecutionError(
                    f"failed extracting detached git archive: {tar_error}",
                    code="GIT_ERROR",
                ) from tar_error

            # Sync BOTH modified tracked files AND untracked non-secret files from the
            # live working tree (and mirror deletions) so checks match what apply() sees.
            status_proc = _run_git(
                self.repo_root,
                ["status", "--porcelain", "-z", "-uall"],
                env=env,
                check=False,
            )
            if status_proc.returncode == 0 and status_proc.stdout:
                tokens = status_proc.stdout.split("\x00")
                idx = 0
                while idx < len(tokens):
                    entry = tokens[idx]
                    idx += 1
                    if len(entry) < 4:
                        continue
                    xy = entry[:2]
                    rel_mod = entry[3:].strip()
                    if xy[0] in ("R", "C") or xy[1] in ("R", "C"):
                        old_rel = tokens[idx].strip() if idx < len(tokens) else ""
                        idx += 1
                        if old_rel:
                            old_dst = (wt_resolved / old_rel).resolve()
                            if (
                                old_dst.is_relative_to(wt_resolved)
                                and old_dst.is_file()
                            ):
                                old_dst.unlink(missing_ok=True)
                    if not rel_mod:
                        continue
                    parts = rel_mod.split("/")
                    if any(seg in ("", ".", "..", ".git") for seg in parts):
                        continue
                    if any(seg in _IGNORED_SCAN_DIRS for seg in parts):
                        continue
                    if _matches_any_glob(rel_mod, self.secret_globs):
                        continue
                    src_fp = self.repo_root / rel_mod
                    dst_fp = (wt_resolved / rel_mod).resolve()
                    if not dst_fp.is_relative_to(wt_resolved):
                        continue
                    # Reject symlinks on any path component in live tree.
                    cur = self.repo_root
                    has_symlink = False
                    for seg in parts:
                        cur = cur / seg
                        if cur.is_symlink():
                            has_symlink = True
                            break
                    if has_symlink:
                        continue
                    if "D" in xy or not src_fp.exists():
                        if dst_fp.is_file():
                            dst_fp.unlink(missing_ok=True)
                    elif src_fp.is_file():
                        dst_fp.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(src_fp, dst_fp)

            if rel_path is not None and candidate_bytes is not None:
                dest = (wt_resolved / rel_path).resolve()
                if not dest.is_relative_to(wt_resolved):
                    raise ExecutionError(
                        f"worktree destination escapes root: {rel_path!r}",
                        code="PATH_ESCAPE_DENIED",
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(candidate_bytes)
            if extra_ephemeral_files:
                for extra_rel, extra_bytes in sorted(extra_ephemeral_files.items()):
                    extra_norm = str(extra_rel).strip().lstrip("/")
                    if (
                        not extra_norm
                        or ".." in PurePosixPath(extra_norm).parts
                        or "\x00" in extra_norm
                    ):
                        raise ExecutionError(
                            f"invalid ephemeral file path: {extra_rel!r}",
                            code="PATH_ESCAPE_DENIED",
                        )
                    extra_dest = (wt_resolved / extra_norm).resolve()
                    if not extra_dest.is_relative_to(wt_resolved):
                        raise ExecutionError(
                            f"ephemeral file escapes worktree root: {extra_rel!r}",
                            code="PATH_ESCAPE_DENIED",
                        )
                    extra_dest.parent.mkdir(parents=True, exist_ok=True)
                    extra_dest.write_bytes(extra_bytes)
            if isinstance(self.adapter, PythonToolchainAdapter):
                return self.adapter.run_checks(
                    wt_resolved,
                    checks=active_checks,
                    target=target,
                    env=env,
                    timeout_s=self.timeout_s,
                    sandbox=sandbox_mode,
                    explicit_pytest_target=explicit_pytest_target,
                )
            return self.adapter.run_checks(
                wt_resolved,
                checks=active_checks,
                target=target,
                env=env,
                timeout_s=self.timeout_s,
            )
        finally:
            shutil.rmtree(tmp_parent, ignore_errors=True)

    def call(self, op: str, args: tuple[int | float | str, ...]) -> int | float | str:
        """Execute strictly READ_ONLY code discovery and check ops."""
        if op in self.mutating_ops:
            raise ExecutionError(
                f"mutating op code.{op} cannot be executed via call(); use propose() -> apply()",
                code="MUTATING_OP_REQUIRES_PLAN",
            )
        if op == "FIND_SYMBOL":
            if len(args) != 1 or not isinstance(args[0], str):
                raise ExecutionError(
                    "code.FIND_SYMBOL requires (query: str)", code="INVALID_ARGS"
                )
            query = args[0].strip()
            if not query:
                raise ExecutionError(
                    "code.FIND_SYMBOL query must be non-empty", code="INVALID_ARGS"
                )
            q_low = query.lower()
            q_toks = [t for t in re.split(r"[^a-z0-9_]+", q_low) if t]
            symbols = self.index_symbols()
            scored: list[tuple[int, str, SymbolEntry]] = []
            for entry in symbols:
                sym_low = entry.symbol.lower()
                path_low = entry.path.lower()
                sig_low = entry.signature.lower()
                score = 0
                if sym_low == q_low or sym_low.endswith(f".{q_low}"):
                    score += 100
                elif q_low in sym_low:
                    score += 40
                elif q_low in sig_low or q_low in path_low:
                    score += 20
                for tok in q_toks:
                    if tok in sym_low:
                        score += 10
                    elif tok in path_low or tok in sig_low:
                        score += 4
                if score > 0:
                    scored.append((score, f"{entry.path}:{entry.symbol}", entry))
            scored.sort(key=lambda r: (-r[0], r[1]))
            if not scored:
                return "NO_MATCH"
            lines = [
                f"{e.path}:{e.start_line}-{e.end_line} {e.kind} {e.symbol} | {e.signature}"
                for _, _, e in scored[:8]
            ]
            return "; ".join(lines)

        def _attach_feedback(exc: ExecutionError, target_str: str) -> None:
            from klab.ir.workflow import normalize_execution_error_feedback

            exc.normalized_feedback = normalize_execution_error_feedback(  # type: ignore[attr-defined]
                exc, backend=self.name, op=op, target=target_str
            ).to_dict()

        if op == "GET_SYMBOL":
            if len(args) != 2 or not all(isinstance(a, str) for a in args):
                raise ExecutionError(
                    "code.GET_SYMBOL requires (path: str, symbol: str)",
                    code="INVALID_ARGS",
                )
            try:
                rel_path, full_path = _validate_rel_path(
                    self.repo_root,
                    str(args[0]),
                    secret_globs=self.secret_globs,
                    read_only_globs=self.read_only_globs,
                    allow_write=False,
                )
                raw_bytes = full_path.read_bytes()
                src = raw_bytes.decode("utf-8")
                self.last_read_blob_sha256[rel_path] = _sha256_bytes(raw_bytes)
                sym = str(args[1]).strip()
                start_line, end_line = self.adapter.locate_symbol_span(src, sym)
            except ExecutionError as exc:
                _attach_feedback(exc, str(args[0]))
                raise
            snippet = "\n".join(src.splitlines()[start_line - 1 : end_line])
            return f"{rel_path}:{start_line}-{end_line}\n{snippet}"

        if op == "LIST_TESTS":
            if len(args) != 1 or not isinstance(args[0], str):
                raise ExecutionError(
                    "code.LIST_TESTS requires (path: str)", code="INVALID_ARGS"
                )
            try:
                rel_path, _full = _validate_rel_path(
                    self.repo_root,
                    str(args[0]),
                    secret_globs=self.secret_globs,
                    read_only_globs=self.read_only_globs,
                    allow_write=False,
                )
            except ExecutionError as exc:
                _attach_feedback(exc, str(args[0]))
                raise
            tests = self.adapter.discover_tests(
                self.repo_root, rel_path, visible_files=self.visible_files()
            )
            return ", ".join(tests) if tests else "NO_TESTS"

        if op == "RUN_CHECKS":
            if len(args) > 1 or (len(args) == 1 and not isinstance(args[0], str)):
                raise ExecutionError(
                    "code.RUN_CHECKS requires () or (target: str)", code="INVALID_ARGS"
                )
            target_rel: str | None = None
            if len(args) == 1 and str(args[0]).strip() and str(args[0]).strip() != ".":
                raw_target = str(args[0]).strip()
                # Allow either a file or directory inside the repo (never secrets/escapes).
                try:
                    rel_t, full_t = _validate_rel_path(
                        self.repo_root,
                        raw_target,
                        secret_globs=self.secret_globs,
                        read_only_globs=self.read_only_globs,
                        allow_write=False,
                        must_exist=False,
                    )
                    if not full_t.exists():
                        raise ExecutionError(
                            f"check target {rel_t!r} does not exist in repository",
                            code="FILE_NOT_FOUND",
                        )
                except ExecutionError as exc:
                    _attach_feedback(exc, raw_target)
                    raise
                target_rel = rel_t
            head_sha = _git_head_sha(self.repo_root)
            outcomes = self._run_in_ephemeral_worktree(
                head_sha=head_sha, target=target_rel
            )
            all_ok = all(o.ok for o in outcomes)
            parts = [
                f"{o.check}={'PASS' if o.ok else 'FAIL'}({o.summary})" for o in outcomes
            ]
            status = "PASS" if all_ok else "FAIL"
            return f"{status}: " + "; ".join(parts)

        raise ExecutionError(f"unsupported code op {op!r}", code="UNKNOWN_OP")

    def baseline_check_feedback(
        self,
        target: str,
        *,
        op: str = "PROPOSE_PATCH",
    ) -> Any | None:
        """Run a read-only ephemeral check on ``target`` and return 1-line feedback if failing.

        Returns ``None`` when all configured checks already pass on the current
        repository state; never mutates the live repository or exposes secrets.
        """
        from klab.ir.workflow import normalize_code_check_feedback

        rel_t, full_t = _validate_rel_path(
            self.repo_root,
            str(target).strip(),
            secret_globs=self.secret_globs,
            read_only_globs=self.read_only_globs,
            allow_write=False,
            must_exist=False,
        )
        if not full_t.exists():
            raise ExecutionError(
                f"check target {rel_t!r} does not exist in repository",
                code="FILE_NOT_FOUND",
            )
        head_sha = _git_head_sha(self.repo_root)
        outcomes = self._run_in_ephemeral_worktree(head_sha=head_sha, target=rel_t)
        if all(o.ok for o in outcomes):
            return None
        return normalize_code_check_feedback(
            {
                "op": op,
                "path": rel_t,
                "checks": [o.to_dict() for o in outcomes],
            }
        )

    def propose(self, op: str, args: tuple[int | float | str, ...]) -> dict[str, Any]:
        """Dry-run stage and verify a code edit strictly inside an ephemeral git worktree."""
        if op not in self.mutating_ops:
            raise ExecutionError(f"code.{op} is not a mutating op", code="UNKNOWN_OP")
        if not args or not isinstance(args[0], str):
            raise ExecutionError(
                f"code.{op} requires target path as first argument",
                code="INVALID_ARGS",
            )
        try:
            rel_path, full_path = _validate_rel_path(
                self.repo_root,
                str(args[0]),
                secret_globs=self.secret_globs,
                read_only_globs=self.read_only_globs,
                allow_write=True,
                must_exist=True,
            )
        except ExecutionError as exc:
            from klab.ir.workflow import normalize_execution_error_feedback

            exc.normalized_feedback = normalize_execution_error_feedback(  # type: ignore[attr-defined]
                exc, backend=self.name, op=op, target=str(args[0])
            ).to_dict()
            raise
        head_sha = _git_head_sha(self.repo_root)
        before_bytes = full_path.read_bytes()
        before_text = before_bytes.decode("utf-8")
        before_blob_sha = _sha256_bytes(before_bytes)

        try:
            candidate_text, symbol_name = self._compute_candidate_text(
                op, args, before_text, before_blob_sha=before_blob_sha
            )
        except ExecutionError as exc:
            from klab.ir.workflow import normalize_execution_error_feedback

            exc.normalized_feedback = normalize_execution_error_feedback(  # type: ignore[attr-defined]
                exc, backend=self.name, op=op, target=rel_path
            ).to_dict()
            raise
        candidate_bytes = candidate_text.encode("utf-8")
        after_blob_sha = _sha256_bytes(candidate_bytes)
        unified_diff = "".join(
            difflib.unified_diff(
                before_text.splitlines(keepends=True),
                candidate_text.splitlines(keepends=True),
                fromfile=f"a/{rel_path}",
                tofile=f"b/{rel_path}",
            )
        )
        patch_sha = _sha256_bytes(unified_diff.encode("utf-8"))
        if rel_path.endswith(".py"):
            self.last_normalized_unified_diff = make_normalized_unified_diff(
                rel_path, before_text, candidate_text
            )
        else:
            self.last_normalized_unified_diff = unified_diff.strip()

        outcomes = self._run_in_ephemeral_worktree(
            head_sha=head_sha,
            rel_path=rel_path,
            candidate_bytes=candidate_bytes,
            target=rel_path,
        )
        all_ok = all(o.ok for o in outcomes)
        check_receipt_sha = canonical_digest(
            {
                "toolchain": self.adapter.name,
                "path": rel_path,
                "git_head": head_sha,
                "after_blob_sha256": after_blob_sha,
                "checks": [
                    {"check": o.check, "ok": o.ok, "returncode": o.returncode}
                    for o in outcomes
                ],
            }
        )
        card = CodePatchCard(
            op=op,
            path=rel_path,
            symbol=symbol_name,
            git_head=head_sha,
            before_blob_sha256=before_blob_sha,
            after_blob_sha256=after_blob_sha,
            patch_sha256=patch_sha,
            check_receipt_sha256=check_receipt_sha,
            unified_diff=unified_diff,
            checks=outcomes,
            passed=all_ok,
            toolchain=self.adapter.name,
            read_only_globs=self.read_only_globs,
            secret_globs=self.secret_globs,
        )
        self.last_patch_card = card

        if not all_ok:
            from klab.ir.workflow import normalize_code_check_feedback

            failed_names = ", ".join(
                f"{o.check}({o.summary})" for o in outcomes if not o.ok
            )
            err = ExecutionError(
                f"ephemeral worktree verification failed for {rel_path!r}: {failed_names}",
                code="CHECK_FAILED",
            )
            err.code_patch_card = card.to_dict()  # type: ignore[attr-defined]
            err.normalized_feedback = normalize_code_check_feedback(card).to_dict()  # type: ignore[attr-defined]
            raise err

        return {
            "table": "code",
            "key_col": "path",
            "key_val": rel_path,
            "field": symbol_name or op,
            "before": f"{head_sha[:12]}:{before_blob_sha[:16]}",
            "after": f"{after_blob_sha[:16]}:{check_receipt_sha[:16]}",
            "code_patch_card": card.to_dict(),
        }

    def apply(
        self,
        op: str,
        args: tuple[int | float | str, ...],
        diff: PlanDiff,
    ) -> str:
        """Atomically apply an approved plan ONLY if live HEAD and blob SHA match."""
        if op not in self.mutating_ops:
            raise ExecutionError(f"code.{op} is not a mutating op", code="UNKNOWN_OP")
        rel_path, full_path = _validate_rel_path(
            self.repo_root,
            str(args[0]),
            secret_globs=self.secret_globs,
            read_only_globs=self.read_only_globs,
            allow_write=True,
            must_exist=True,
        )
        if rel_path != diff.key_val:
            raise ExecutionError(
                f"apply target path {rel_path!r} differs from planned key {diff.key_val!r}",
                code="WORLD_MISMATCH",
            )
        live_head = _git_head_sha(self.repo_root)
        live_bytes = full_path.read_bytes()
        live_blob_sha = _sha256_bytes(live_bytes)
        live_before = f"{live_head[:12]}:{live_blob_sha[:16]}"
        if live_before != str(diff.before):
            raise ExecutionError(
                f"stale code plan for {rel_path!r}: expected {diff.before!r}, live is {live_before!r}",
                code="STALE_PLAN",
            )

        candidate_text, _sym = self._compute_candidate_text(
            op, args, live_bytes.decode("utf-8")
        )
        candidate_bytes = candidate_text.encode("utf-8")
        expected_after_prefix = str(diff.after).split(":", 1)[0]
        actual_after_sha = _sha256_bytes(candidate_bytes)
        if actual_after_sha[:16] != expected_after_prefix:
            raise ExecutionError(
                f"recomputed patch digest {actual_after_sha[:16]!r} does not match planned {expected_after_prefix!r}",
                code="STALE_PLAN",
            )

        # Atomic mode-preserving tmp -> fsync -> os.replace in target parent directory.
        orig_mode = stat.S_IMODE(os.stat(full_path).st_mode)
        tmp_fd, tmp_name = tempfile.mkstemp(
            prefix=".klab-airlock-", dir=str(full_path.parent)
        )
        tmp_path = Path(tmp_name)
        try:
            os.fchmod(tmp_fd, orig_mode)
            with os.fdopen(tmp_fd, "wb") as fh:
                fh.write(candidate_bytes)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp_path, full_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        verified_sha = _sha256_bytes(full_path.read_bytes())
        if verified_sha != actual_after_sha:
            raise ExecutionError(
                f"post-commit blob verification failed for {rel_path!r}",
                code="COMMIT_VERIFY_FAILED",
            )
        return f"{rel_path}@{verified_sha[:16]}"


def verify_patch_with_hidden_oracles(
    backend: CodeAirlockBackend,
    *,
    op: str,
    args: tuple[int | float | str, ...],
    hidden_test_files: Mapping[str, str],
) -> tuple[bool, tuple[CheckOutcome, ...]]:
    """Verify a candidate code patch against BOTH visible checks and hidden oracle tests.

    ``hidden_test_files`` are never written to ``backend.repo_root`` and never
    exposed through ``visible_files()``, ``FIND_SYMBOL``, ``GET_SYMBOL``, or
    ``LIST_TESTS``. They are materialized strictly inside a fresh ephemeral
    worktree under the same OS sandbox so reward-hacked patches that pass only
    visible tests are rejected loudly.
    """
    if not hidden_test_files:
        raise ValueError("hidden_test_files must contain at least one oracle test file")
    if op not in backend.mutating_ops:
        raise ExecutionError(f"code.{op} is not a mutating op", code="UNKNOWN_OP")
    if not args or not isinstance(args[0], str):
        raise ExecutionError(
            f"code.{op} requires target path as first argument",
            code="INVALID_ARGS",
        )
    rel_path, full_path = _validate_rel_path(
        backend.repo_root,
        str(args[0]),
        secret_globs=backend.secret_globs,
        read_only_globs=backend.read_only_globs,
        allow_write=True,
        must_exist=True,
    )
    head_sha = _git_head_sha(backend.repo_root)
    before_text = full_path.read_bytes().decode("utf-8")
    candidate_text, _sym = backend._compute_candidate_text(op, args, before_text)
    candidate_bytes = candidate_text.encode("utf-8")

    # 1. Visible checks inside a clean ephemeral worktree (no hidden tests visible).
    visible_outcomes = backend._run_in_ephemeral_worktree(
        head_sha=head_sha,
        rel_path=rel_path,
        candidate_bytes=candidate_bytes,
        target=rel_path,
    )
    visible_ok = all(o.ok for o in visible_outcomes)

    # 2. Hidden oracle pytest inside a separate ephemeral worktree.
    ephemeral_hidden: dict[str, bytes] = {}
    oracle_paths: list[str] = []
    for raw_rel, content in sorted(hidden_test_files.items()):
        raw_str = str(raw_rel).strip()
        if (
            not raw_str
            or raw_str.startswith(("/", "\\"))
            or not raw_str.endswith(".py")
            or "\x00" in raw_str
            or any(seg in ("", ".", "..", ".git") for seg in raw_str.split("/"))
        ):
            raise ValueError(
                f"hidden oracle file must be a safe relative .py path: {raw_rel!r}"
            )
        ephemeral_hidden[raw_str] = str(content).encode("utf-8")
        oracle_paths.append(raw_str)

    hidden_outcomes: list[CheckOutcome] = []
    for oracle_rel in oracle_paths:
        raw_out = backend._run_in_ephemeral_worktree(
            head_sha=head_sha,
            rel_path=rel_path,
            candidate_bytes=candidate_bytes,
            target=oracle_rel,
            checks_override=("pytest",),
            extra_ephemeral_files=ephemeral_hidden,
            explicit_pytest_target=True,
        )
        for o in raw_out:
            hidden_outcomes.append(
                replace(o, check="hidden_oracle_pytest", target=oracle_rel)
            )
    hidden_ok = bool(hidden_outcomes) and all(o.ok for o in hidden_outcomes)
    all_outcomes = (*visible_outcomes, *hidden_outcomes)
    return (visible_ok and hidden_ok), all_outcomes


__all__ = [
    "BUILTIN_TOOLCHAINS",
    "DEFAULT_CHECKS",
    "DEFAULT_READ_ONLY_GLOBS",
    "DEFAULT_SECRET_GLOBS",
    "DEFAULT_TIMEOUT_S",
    "HUNK_BASE_BLOB_HEADER_PREFIX",
    "HUNK_BLOCK_END",
    "HUNK_BLOCK_OLD",
    "HUNK_BLOCK_SEP",
    "HUNK_FENCE_CLOSE",
    "HUNK_FENCE_OPEN",
    "HUNK_PAYLOAD_SENTINEL",
    "PATCH_FENCE_CLOSE",
    "PATCH_FENCE_OPEN",
    "PATCH_HANDLE_PREFIX",
    "TOOLCHAIN_ENTRY_POINT_GROUP",
    "CheckOutcome",
    "CodeAirlockBackend",
    "CodePatchCard",
    "HunkLineOp",
    "PatchPayloadStore",
    "PythonToolchainAdapter",
    "SymbolEntry",
    "ToolchainAdapter",
    "ToolchainBuilder",
    "ToolchainSpec",
    "apply_hunk_blocks_to_span",
    "build_line_range_hunk_payload",
    "build_localized_line_range_hunk_payload",
    "build_minimal_hunk_payload",
    "build_toolchain",
    "classify_python_defect_class",
    "discover_toolchains",
    "encode_hunk_payload",
    "extract_fenced_patch_body",
    "extract_fenced_patch_or_hunk",
    "extract_hunk_base_blob_sha256",
    "format_numbered_symbol_source",
    "is_bwrap_sandbox_available",
    "is_hunk_payload",
    "make_normalized_unified_diff",
    "materialize_seed_git_repo",
    "normalize_python_for_diff",
    "parse_hunk_blocks",
    "parse_hunk_operations",
    "strip_numbered_symbol_source",
    "verify_patch_with_hidden_oracles",
]
