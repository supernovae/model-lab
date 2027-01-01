"""Conditional Lobe 4 Code Patch Synthesizer runner over serialized UTF-8 boundaries.

Orchestrates Lobe 4 strictly on demand for multi-line ``PROPOSE_PATCH`` synthesis
and 1-step ``NormalizedStepFeedback`` Markov repair while remaining 100% dormant
(0 FLOPs) on all non-patch requests.

Boundary invariants:
- Zero hidden states, KV caches, or generator logprobs are shared across lobes.
- Multi-line code payloads flow out-of-band via content-addressed
  ``PatchPayloadStore`` (``patch:<sha16>``), eliminating flat-SSA double-quote
  escaping while preserving untouched ``crates/klab-ir`` and ``StepFabricRunner``.
- Every candidate passes Rust static verification, ephemeral ``git worktree``
  checks (``syntax``, ``ruff``, transitive ``pytest`` under ``bwrap``), and
  optional calibrated Waymark gating before returning ``PLAN_READY``.
- Zero domain-vertical strings live in this module.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import math
import textwrap
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.ir.ast import (
    ExecutionError,
    IrFormat,
    ProvenanceError,
    SyntaxReject,
    VerifiedTrace,
)
from klab.ir.backends import BackendRegistry, StepFabricRunner
from klab.ir.calibration import WaymarkCalibration, discover_waymark_calibration
from klab.ir.code_airlock import (
    HUNK_FENCE_CLOSE,
    HUNK_FENCE_OPEN,
    PATCH_FENCE_CLOSE,
    PATCH_FENCE_OPEN,
    CodeAirlockBackend,
    apply_hunk_blocks_to_span,
    encode_hunk_payload,
    extract_fenced_patch_body,
    extract_fenced_patch_or_hunk,
    format_numbered_symbol_source,
)
from klab.ir.workflow import NormalizedStepFeedback

CODE_CONTEXT_OPEN: str = "<|code_context|>"
_MAX_TEST_EXCERPT_CHARS: int = 1600
_MAX_FAILED_ATTEMPT_CHARS: int = 1200
_DEFAULT_WAYMARK_MAX_DIFF_CHARS: int = 1200
_DEFAULT_WAYMARK_MAX_SPEC_CHARS: int = 400

CandidateGenerator = Callable[[str, int, int], Sequence[str]]


def extract_symbol_spec(
    symbol_source: str, symbol: str, *, max_chars: int = _DEFAULT_WAYMARK_MAX_SPEC_CHARS
) -> str:
    """Extract a bounded ``def <name>(...) -> <ret>:`` signature + docstring via ``ast``.

    Supports both top-level functions and indented/qualified class methods (e.g.
    ``CounterBox.score`` from ``GET_SYMBOL``). Returns an empty string when
    ``symbol_source`` cannot be parsed or contains no exact matching definition
    (never substituting an unrelated function). Never executes untrusted code.
    """
    if max_chars <= 0:
        return ""
    src = textwrap.dedent(str(symbol_source).replace("\r\n", "\n"))
    try:
        tree = ast.parse(src)
    except SyntaxError:
        return ""

    target_name = str(symbol).strip()
    if not target_name:
        return ""
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef | None = None
    if "." in target_name:
        cls_name, meth_name = target_name.rsplit(".", 1)
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name == cls_name:
                for child in node.body:
                    if (
                        isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                        and child.name == meth_name
                    ):
                        fn_node = child
                        break
                if fn_node is not None:
                    break
        if (
            fn_node is None
            and len(tree.body) == 1
            and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
            and tree.body[0].name == meth_name
        ):
            # Dedented standalone method snippet returned by GET_SYMBOL(path, "Cls.meth").
            fn_node = tree.body[0]
    else:
        for node in tree.body:
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                and node.name == target_name
            ):
                fn_node = node
                break
        if fn_node is None:
            method_matches = [
                child
                for node in tree.body
                if isinstance(node, ast.ClassDef)
                for child in node.body
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
                and child.name == target_name
            ]
            if len(method_matches) == 1:
                fn_node = method_matches[0]
    if fn_node is None:
        return ""

    # Build canonical 1-line signature deterministically via ast.unparse on a stub copy.
    stub = copy.copy(fn_node)
    stub.decorator_list = []
    stub.body = [ast.Pass()]
    sig_line = ast.unparse(stub).splitlines()[0].strip()

    doc = ast.get_docstring(fn_node, clean=True) or ""
    doc_clean = " ".join(ln.strip() for ln in doc.splitlines() if ln.strip())
    if not doc_clean and isinstance(fn_node, ast.ClassDef):
        meth_sigs: list[str] = []
        for child in fn_node.body:
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                cstub = copy.copy(child)
                cstub.decorator_list = []
                cstub.body = [ast.Pass()]
                meth_sigs.append(ast.unparse(cstub).splitlines()[0].strip())
        doc_clean = "; ".join(meth_sigs)
    rendered = f"{sig_line}\n{doc_clean}" if doc_clean else sig_line
    if len(rendered) > max_chars:
        if max_chars > 4:
            rendered = rendered[: max_chars - 3].rstrip() + "..."
        else:
            rendered = rendered[:max_chars]
    return rendered


def format_waymark_patch_prompt(
    *,
    schema_header: str,
    path: str,
    symbol: str,
    user_prompt: str,
    ir_ssa: str,
    patch_handle: str | None = None,
    symbol_spec: str = "",
    max_spec_chars: int = _DEFAULT_WAYMARK_MAX_SPEC_CHARS,
    unified_diff: str = "",
    include_diff: bool = True,
    max_diff_chars: int = _DEFAULT_WAYMARK_MAX_DIFF_CHARS,
) -> str:
    """Format a Waymark gate prompt for a ``code.PROPOSE_PATCH`` candidate.

    When ``symbol_spec`` is non-empty, inserts a bounded ``spec:`` block
    (signature + docstring) before ``diff:`` so Waymark can verify semantic
    entailment without losing spec context under token-budget truncation.
    When ``include_diff=True`` and ``unified_diff`` is non-empty, appends a
    bounded read-only ``diff:`` block (truncated deterministically at
    ``max_diff_chars``, zero hidden-oracle or secret content) before ``<|gate|>``.
    """
    if max_diff_chars < 0:
        raise ValueError(f"max_diff_chars must be >= 0, got {max_diff_chars}")
    if max_spec_chars < 0:
        raise ValueError(f"max_spec_chars must be >= 0, got {max_spec_chars}")
    handle_suffix = (
        f": {patch_handle.strip()}"
        if isinstance(patch_handle, str) and patch_handle.strip()
        else ""
    )
    parts: list[str] = [
        "<|schema|>",
        schema_header.strip(),
        "<|ingress|>",
        (
            f"Patch symbol {symbol.strip()} in {path.strip()} "
            f"using code ({user_prompt.strip()}){handle_suffix}"
        ),
        "<|ir|>",
        ir_ssa.strip(),
    ]
    if symbol_spec.strip() and max_spec_chars > 0:
        clean_spec = symbol_spec.replace("\r\n", "\n").strip()
        if len(clean_spec) > max_spec_chars:
            if max_spec_chars > 4:
                clean_spec = clean_spec[: max_spec_chars - 3].rstrip() + "..."
            else:
                clean_spec = clean_spec[:max_spec_chars]
        parts.append("spec:")
        parts.append(clean_spec)
    if include_diff and unified_diff.strip() and max_diff_chars > 0:
        clean_diff = unified_diff.replace("\r\n", "\n").strip()
        if len(clean_diff) > max_diff_chars:
            marker = "\n... [diff truncated]"
            if max_diff_chars > len(marker) + 16:
                clean_diff = (
                    clean_diff[: max_diff_chars - len(marker)].rstrip() + marker
                )
            else:
                clean_diff = clean_diff[:max_diff_chars].rstrip()
        parts.append("diff:")
        parts.append(clean_diff)
    parts.append("<|gate|>")
    return "\n".join(parts)


def fit_waymark_patch_prompt_to_budget(
    *,
    schema_header: str,
    path: str,
    symbol: str,
    user_prompt: str,
    ir_ssa: str,
    tokenizer: Any,
    max_seq_len: int,
    patch_handle: str | None = None,
    symbol_spec: str = "",
    max_spec_chars: int = _DEFAULT_WAYMARK_MAX_SPEC_CHARS,
    unified_diff: str = "",
    include_diff: bool = True,
    max_diff_chars: int = _DEFAULT_WAYMARK_MAX_DIFF_CHARS,
) -> tuple[str, int, bool]:
    """Build a Waymark patch prompt guaranteed to fit within ``max_seq_len`` tokens.

    Reserves full token budget for ``<|schema|>``, ``<|ingress|>``, ``<|ir|>``,
    ``spec:`` (when provided), and ``<|gate|>`` first; allocates only the
    remaining budget to ``diff:`` (truncating strictly from the tail of the
    diff). Fails loudly with ``ValueError`` if the non-diff prefix itself exceeds
    ``max_seq_len``. Returns ``(prompt, prompt_tokens, diff_truncated)``.
    """
    if max_seq_len < 1:
        raise ValueError(f"max_seq_len must be >= 1, got {max_seq_len}")
    if max_diff_chars < 0:
        raise ValueError(f"max_diff_chars must be >= 0, got {max_diff_chars}")

    base_prompt = format_waymark_patch_prompt(
        schema_header=schema_header,
        path=path,
        symbol=symbol,
        user_prompt=user_prompt,
        ir_ssa=ir_ssa,
        patch_handle=patch_handle,
        symbol_spec=symbol_spec,
        max_spec_chars=max_spec_chars,
        unified_diff="",
        include_diff=False,
        max_diff_chars=0,
    )
    base_tokens = len(tokenizer.encode(base_prompt, add_special_tokens=False).ids)
    if base_tokens > max_seq_len:
        raise ValueError(
            f"waymark non-diff prefix ({base_tokens} tokens) exceeds "
            f"max_seq_len ({max_seq_len})"
        )

    clean_diff = unified_diff.replace("\r\n", "\n").strip()
    if not include_diff or not clean_diff or max_diff_chars == 0:
        return base_prompt, base_tokens, False

    char_truncated = len(clean_diff) > max_diff_chars
    full_prompt = format_waymark_patch_prompt(
        schema_header=schema_header,
        path=path,
        symbol=symbol,
        user_prompt=user_prompt,
        ir_ssa=ir_ssa,
        patch_handle=patch_handle,
        symbol_spec=symbol_spec,
        max_spec_chars=max_spec_chars,
        unified_diff=clean_diff,
        include_diff=True,
        max_diff_chars=max_diff_chars,
    )
    full_tokens = len(tokenizer.encode(full_prompt, add_special_tokens=False).ids)
    if full_tokens <= max_seq_len:
        return full_prompt, full_tokens, char_truncated

    # Binary-search the largest char cap <= min(len(clean_diff), max_diff_chars)
    # that keeps the rendered diff prompt within max_seq_len tokens.
    lo, hi = 0, min(len(clean_diff), max_diff_chars)
    best_prompt = base_prompt
    best_tokens = base_tokens
    while lo <= hi:
        mid = (lo + hi) // 2
        cand_prompt = format_waymark_patch_prompt(
            schema_header=schema_header,
            path=path,
            symbol=symbol,
            user_prompt=user_prompt,
            ir_ssa=ir_ssa,
            patch_handle=patch_handle,
            symbol_spec=symbol_spec,
            max_spec_chars=max_spec_chars,
            unified_diff=clean_diff,
            include_diff=(mid > 0),
            max_diff_chars=mid,
        )
        cand_tokens = len(tokenizer.encode(cand_prompt, add_special_tokens=False).ids)
        if cand_tokens <= max_seq_len:
            best_prompt = cand_prompt
            best_tokens = cand_tokens
            lo = mid + 1
        else:
            hi = mid - 1
    return best_prompt, best_tokens, True


def format_code_synth_prompt(
    *,
    path: str,
    symbol: str,
    symbol_source: str,
    helper_source: str = "",
    test_excerpt: str = "",
    feedback_line: str | None = None,
    failed_attempt: str | None = None,
    user_prompt: str,
    number_symbol_lines: bool = True,
) -> str:
    """Format strictly serialized UTF-8 input for Lobe 4 multi-line patch synthesis.

    Uses ``<|ingress|> ... <|ir|>`` framing so Lobe 4 reuses ``zero_transducer_v1``
    tokenization, ``CPLMPointerHead`` copying, and ``PointerKVCache`` batched
    decode natively without modifying the tokenizer. When ``number_symbol_lines``
    is True (default), renders 1-indexed local symbol lines as ``L1| ...``,
    ``L2| ...`` matching ``<<<Lstart-Lend`` line-range hunk coordinates.
    """
    clean_source = symbol_source.replace("\r\n", "\n").rstrip()
    clean_helper = helper_source.replace("\r\n", "\n").strip()
    lines: list[str] = [
        CODE_CONTEXT_OPEN,
        f"path: {path.strip()}",
        f"symbol: {symbol.strip()}",
    ]
    if number_symbol_lines:
        if clean_helper:
            lines.append("helpers:")
            lines.append(clean_helper)
        lines.append("source:")
        lines.append(format_numbered_symbol_source(clean_source))
    else:
        combined_source = (
            f"{clean_helper}\n\n{clean_source}" if clean_helper else clean_source
        )
        lines.append("source:")
        lines.append(combined_source)
    if test_excerpt.strip():
        lines.append("tests:")
        lines.append(test_excerpt.replace("\r\n", "\n").strip())
    if failed_attempt is not None:
        clean_attempt = failed_attempt.replace("\r\n", "\n").strip()
        if clean_attempt and clean_attempt != clean_source.strip():
            lines.append("failed_attempt:")
            lines.append(clean_attempt[:_MAX_FAILED_ATTEMPT_CHARS].rstrip())
    if feedback_line is not None and feedback_line.strip():
        lines.append(feedback_line.strip())
    lines.append("<|ingress|>")
    lines.append(user_prompt.strip())
    lines.append("<|ir|>")
    return "\n".join(lines) + "\n"


def format_code_synth_target(raw_body: str) -> str:
    """Wrap a raw multi-line symbol body in ``<|patch|>...<|/patch|>`` fences."""
    clean = raw_body.replace("\r\n", "\n").strip("\n")
    return f"{PATCH_FENCE_OPEN}\n{clean}\n{PATCH_FENCE_CLOSE}"


def format_code_synth_hunk_target(raw_hunk: str) -> str:
    """Wrap ``<<<OLD ... === ... >>>`` hunk blocks in ``<|hunk|>...<|/hunk|>`` fences."""
    clean = raw_hunk.replace("\r\n", "\n").strip("\n")
    return f"{HUNK_FENCE_OPEN}\n{clean}\n{HUNK_FENCE_CLOSE}"


def _read_bounded_test_excerpt(
    backend: CodeAirlockBackend,
    target_path: str,
    *,
    max_chars: int = _MAX_TEST_EXCERPT_CHARS,
) -> tuple[tuple[str, ...], str]:
    """Read bounded excerpts of visible discovered tests (never hidden oracles or secrets)."""
    raw_tests = str(backend.call("LIST_TESTS", (target_path,))).strip()
    if not raw_tests or raw_tests == "NO_TESTS":
        return (), ""
    test_paths = tuple(p.strip() for p in raw_tests.split(",") if p.strip())
    visible = set(backend.visible_files())
    chunks: list[str] = []
    used = 0
    for rel in test_paths:
        if rel not in visible:
            continue
        fp = backend.repo_root / rel
        if not fp.is_file() or fp.is_symlink():
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        header = f"# {rel}\n"
        budget = max_chars - used - len(header)
        if budget <= 40:
            break
        excerpt = txt[:budget].rstrip()
        chunks.append(header + excerpt)
        used += len(header) + len(excerpt) + 2
    return test_paths, "\n\n".join(chunks)


def _generate_lobe4_candidates(
    loaded: Any,
    prompt: str,
    *,
    rerank_k: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    seed: int,
) -> list[str]:
    """Generate ``rerank_k`` candidate completions from Lobe 4 via ``PointerKVCache``."""
    from klab.probes.concordance import _generate_candidates_batched, _greedy_generate

    if rerank_k <= 1:
        return [_greedy_generate(loaded, prompt, max_new_tokens=max_new_tokens)]
    sample_seeds = [seed + idx for idx in range(1, rerank_k)]
    return _generate_candidates_batched(
        loaded,
        prompt,
        max_new_tokens=max_new_tokens,
        sample_seeds=sample_seeds,
        temperature=temperature,
        top_p=top_p,
    )


@dataclass(frozen=True, slots=True)
class CodeSynthesisAttempt:
    """Audit record for one candidate evaluated inside the ephemeral airlock."""

    round_index: int
    candidate_index: int
    status: str
    error_code: str | None
    patch_handle: str | None
    ir_ssa: str | None
    feedback_line: str | None
    p_structural: float | None = None
    p_accept: float | None = None


@dataclass(frozen=True, slots=True)
class CodeSynthesisPassingCandidate:
    """Telemetry record for one worktree-passing candidate in the final round pool."""

    round_index: int
    candidate_index: int
    patch_handle: str
    patch_body: str
    unified_diff: str
    p_structural: float | None = None
    p_accept: float | None = None
    selected: bool = False
    diff_truncated: bool = False
    waymark_prompt_tokens: int | None = None
    payload_kind: str = "patch"


@dataclass(frozen=True, slots=True)
class CodeSynthesisResult:
    """Outcome of conditional Lobe 4 multi-line patch synthesis."""

    status: str
    path: str
    symbol: str
    rounds_used: int
    patch_handle: str | None
    patch_body: str | None
    ir_ssa: str | None
    trace: VerifiedTrace | None
    code_patch_card: dict[str, Any] | None
    feedback_line: str | None
    plan_hash: str | None
    p_structural: float | None
    p_accept: float | None
    gate_exhausted: bool
    attempts: tuple[CodeSynthesisAttempt, ...]
    timing_ms: dict[str, float]
    round_index: int | None = None
    passing_candidates: tuple[CodeSynthesisPassingCandidate, ...] = ()


def run_code_patch_synthesis(
    *,
    backend: CodeAirlockBackend,
    path: str,
    symbol: str,
    user_prompt: str,
    loaded: Any | None = None,
    candidate_generator: CandidateGenerator | None = None,
    waymark_loaded: Any | None = None,
    waymark_calibration: WaymarkCalibration | Path | None = None,
    waymark_veto_threshold: float | None = None,
    waymark_min_p_accept: float | None = None,
    waymark_temperature: float | None = None,
    include_diff_for_waymark: bool | None = None,
    include_spec_for_waymark: bool | None = None,
    waymark_max_diff_chars: int = _DEFAULT_WAYMARK_MAX_DIFF_CHARS,
    waymark_max_spec_chars: int = _DEFAULT_WAYMARK_MAX_SPEC_CHARS,
    rerank_k: int = 4,
    max_repair_rounds: int = 1,
    include_baseline_feedback: bool = False,
    number_symbol_lines: bool = True,
    max_new_tokens: int = 512,
    temperature: float = 0.5,
    top_p: float = 0.9,
    seed: int = 42,
    initial_feedback_line: str | None = None,
    session: Any | None = None,
    backend_params: Mapping[str, Mapping[str, Any]] | None = None,
) -> CodeSynthesisResult:
    """Run bounded Lobe 4 multi-line ``PROPOSE_PATCH`` synthesis behind the airlock.

    1. Reads live symbol body (``GET_SYMBOL``) and bounded discovered tests
       (``LIST_TESTS``) — never touching secrets or hidden oracles.
    2. Generates ``K`` fenced ``<|patch|>...<|/patch|>`` candidates.
    3. Stores each extracted raw body in ``backend.payload_store`` -> ``patch:<sha16>``,
       compiles ``PROPOSE_PATCH`` SSA, checks Rust ``crates/klab-ir`` syntax +
       static provenance, and executes ephemeral ``git worktree`` verification.
    4. Scores worktree-passing candidates through calibrated Waymark (when supplied),
       failing closed with ``GATE_EXHAUSTED`` if none meet ``veto_threshold``.
    5. If all ``K`` candidates hit ``CHECK_FAILED``, runs at most ``max_repair_rounds``
       bounded Markov repair round(s) conditioned strictly on the 1-line
       ``NormalizedStepFeedback`` (zero chat history replay).
    """
    from klab.ir import parse_ir, verify_static_provenance
    from klab.probes.concordance import score_waymark_candidates

    if loaded is None and candidate_generator is None:
        raise ValueError("provide either loaded (Lobe 4 model) or candidate_generator")
    if max_repair_rounds < 0 or max_repair_rounds > 3:
        raise ValueError(
            f"max_repair_rounds must be in [0, 3], got {max_repair_rounds}"
        )
    if rerank_k < 1:
        raise ValueError(f"rerank_k must be >= 1, got {rerank_k}")

    t_total0 = time.perf_counter()
    timing: dict[str, float] = {
        "context_ms": 0.0,
        "synth_ms": 0.0,
        "airlock_ms": 0.0,
        "waymark_ms": 0.0,
        "total_ms": 0.0,
    }

    # Resolve Waymark calibration cleanly (mirroring fabric_cli.py).
    resolved_temp = 1.0
    resolved_thresh = 0.05
    resolved_min_p_accept: float | None = None
    resolved_bits = 4
    resolved_include_diff = (
        bool(include_diff_for_waymark)
        if include_diff_for_waymark is not None
        else False
    )
    resolved_include_spec = (
        bool(include_spec_for_waymark)
        if include_spec_for_waymark is not None
        else False
    )
    if waymark_loaded is not None:
        cal_obj: WaymarkCalibration | None = None
        if isinstance(waymark_calibration, WaymarkCalibration):
            cal_obj = waymark_calibration
        elif waymark_calibration is not None:
            cal_obj = WaymarkCalibration.load(Path(waymark_calibration))
        else:
            cal_obj = discover_waymark_calibration(waymark_loaded)
        if cal_obj is not None:
            cal_obj.verify_against_loaded(waymark_loaded)
            resolved_temp = float(cal_obj.temperature)
            resolved_thresh = float(cal_obj.veto_threshold)
            resolved_min_p_accept = cal_obj.min_p_accept
            resolved_bits = int(cal_obj.gate_bits)
            if include_diff_for_waymark is None:
                resolved_include_diff = bool(cal_obj.diff_visible)
            if include_spec_for_waymark is None:
                resolved_include_spec = bool(cal_obj.spec_visible)
        if waymark_temperature is not None:
            resolved_temp = float(waymark_temperature)
        if waymark_veto_threshold is not None:
            resolved_thresh = float(waymark_veto_threshold)
        if waymark_min_p_accept is not None:
            if isinstance(waymark_min_p_accept, bool):
                raise TypeError("waymark_min_p_accept cannot be bool")
            if not math.isfinite(waymark_min_p_accept) or not (
                0.0 <= float(waymark_min_p_accept) <= 1.0
            ):
                raise ValueError(
                    "waymark_min_p_accept must be finite and in [0.0, 1.0], "
                    f"got {waymark_min_p_accept!r}"
                )
            resolved_min_p_accept = float(waymark_min_p_accept)

    t_ctx0 = time.perf_counter()
    raw_sym = str(backend.call("GET_SYMBOL", (path, symbol)))
    # Strip leading "rel_path:start-end\n" header returned by GET_SYMBOL.
    sym_header = raw_sym.split("\n", 1)[0]
    sym_rel_path = sym_header.split(":", 1)[0] if ":" in sym_header else path.strip()
    snapshot_blob_sha = backend.last_read_blob_sha256.get(sym_rel_path)
    sym_source = raw_sym.split("\n", 1)[1] if "\n" in raw_sym else raw_sym
    sym_spec = (
        extract_symbol_spec(sym_source, symbol, max_chars=waymark_max_spec_chars)
        if resolved_include_spec
        else ""
    )
    _test_paths, test_excerpt = _read_bounded_test_excerpt(backend, path)
    timing["context_ms"] = round((time.perf_counter() - t_ctx0) * 1000.0, 3)

    code_params: dict[str, Any] = {
        "repo_root": str(backend.repo_root),
        "toolchain": backend.adapter.name,
        "checks": list(backend.checks),
        "read_only_globs": list(backend.read_only_globs),
        "secret_globs": list(backend.secret_globs),
        "timeout_s": backend.timeout_s,
        "allow_unsandboxed_checks": backend.allow_unsandboxed_checks,
    }
    if backend.payload_store.store_dir is not None:
        code_params["payload_store_dir"] = str(backend.payload_store.store_dir)
    merged_params: dict[str, dict[str, Any]] = {
        str(k): dict(v) for k, v in (backend_params or {}).items()
    }
    merged_params.setdefault("code", code_params)
    registry = BackendRegistry((backend,), backend_params=merged_params)
    runner = StepFabricRunner(world=None, registry=registry)
    schema_header = runner.schema_header()

    attempts: list[CodeSynthesisAttempt] = []
    ephemeral_handles: set[str] = set()

    def _cleanup_unselected(keep_handle: str | None = None) -> None:
        for h in list(ephemeral_handles):
            if h != keep_handle:
                backend.payload_store.discard(h)
                ephemeral_handles.discard(h)

    active_feedback: str | None = (
        initial_feedback_line.strip()
        if isinstance(initial_feedback_line, str) and initial_feedback_line.strip()
        else None
    )
    if active_feedback is None and include_baseline_feedback:
        t_base0 = time.perf_counter()
        baseline_fb = backend.baseline_check_feedback(path, op="PROPOSE_PATCH")
        timing["context_ms"] = round(
            timing["context_ms"] + (time.perf_counter() - t_base0) * 1000.0, 3
        )
        if baseline_fb is not None:
            active_feedback = baseline_fb.render()

    active_failed_attempt: str | None = None
    last_error_code = "CHECK_FAILED"
    rounds_used = 0
    all_pool_records: list[CodeSynthesisPassingCandidate] = []

    for round_idx in range(max_repair_rounds + 1):
        rounds_used = round_idx + 1
        synth_prompt = format_code_synth_prompt(
            path=path,
            symbol=symbol,
            symbol_source=sym_source,
            test_excerpt=test_excerpt,
            feedback_line=active_feedback,
            failed_attempt=active_failed_attempt,
            user_prompt=user_prompt,
            number_symbol_lines=number_symbol_lines,
        )

        t_gen0 = time.perf_counter()
        if candidate_generator is not None:
            raw_candidates = list(
                candidate_generator(synth_prompt, rerank_k, round_idx)
            )
        else:
            raw_candidates = _generate_lobe4_candidates(
                loaded,
                synth_prompt,
                rerank_k=rerank_k,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                seed=seed + round_idx * 97,
            )
        timing["synth_ms"] = round(
            timing["synth_ms"] + (time.perf_counter() - t_gen0) * 1000.0, 3
        )

        passing: list[dict[str, Any]] = []
        round_feedback: str | None = None
        round_failed_body: str | None = None
        seen_handles: set[str] = set()

        t_air0 = time.perf_counter()
        for c_idx, raw_cand in enumerate(raw_candidates):
            try:
                cand_kind, raw_inner = extract_fenced_patch_or_hunk(raw_cand)
                stored_payload = (
                    encode_hunk_payload(raw_inner, base_blob_sha256=snapshot_blob_sha)
                    if cand_kind == "hunk"
                    else raw_inner
                )
            except ExecutionError as exc:
                last_error_code = exc.code
                attempts.append(
                    CodeSynthesisAttempt(
                        round_index=round_idx,
                        candidate_index=c_idx,
                        status=exc.code,
                        error_code=exc.code,
                        patch_handle=None,
                        ir_ssa=None,
                        feedback_line=None,
                    )
                )
                continue

            norm_body = stored_payload.replace("\r\n", "\n")
            cand_sha16 = hashlib.sha256(norm_body.encode("utf-8")).hexdigest()[:16]
            cand_handle = f"patch:{cand_sha16}"
            existed_before = backend.payload_store.has(cand_handle)
            handle = backend.payload_store.put(stored_payload)
            if not existed_before:
                ephemeral_handles.add(handle)
            if handle in seen_handles:
                continue
            seen_handles.add(handle)

            ir_ssa = (
                f"r0 = CALL(backend=code, op=PROPOSE_PATCH, "
                f'args=[ " {path.strip()}", " {symbol.strip()}", " {handle}" ])\n'
                "EMIT(r0)"
            )
            try:
                ast_prog = parse_ir(ir_ssa, IrFormat.SSA)
                grounded_ingress = (
                    f"{user_prompt.strip()} {path.strip()} {symbol.strip()} {handle}"
                )
                verify_static_provenance(grounded_ingress, schema_header, ast_prog)
                trace = runner.execute(ast_prog, execution_mode="plan")
            except ExecutionError as exc:
                last_error_code = exc.code
                nf = getattr(exc, "normalized_feedback", None)
                fb_str: str | None = None
                if isinstance(nf, NormalizedStepFeedback):
                    fb_str = nf.render()
                elif isinstance(nf, dict) and nf.get("line"):
                    fb_str = str(nf["line"])
                if round_feedback is None and fb_str is not None:
                    round_feedback = fb_str
                    if cand_kind == "hunk":
                        try:
                            round_failed_body = apply_hunk_blocks_to_span(
                                sym_source, raw_inner
                            ).rstrip("\n")
                        except ExecutionError:
                            round_failed_body = raw_inner
                    else:
                        round_failed_body = raw_inner
                attempts.append(
                    CodeSynthesisAttempt(
                        round_index=round_idx,
                        candidate_index=c_idx,
                        status=exc.code,
                        error_code=exc.code,
                        patch_handle=handle,
                        ir_ssa=ir_ssa,
                        feedback_line=fb_str,
                    )
                )
                if exc.code == "STALE_SOURCE_CONTEXT":
                    _cleanup_unselected(keep_handle=None)
                    timing["total_ms"] = round(
                        (time.perf_counter() - t_total0) * 1000.0, 3
                    )
                    return CodeSynthesisResult(
                        status="STALE_SOURCE_CONTEXT",
                        path=path,
                        symbol=symbol,
                        rounds_used=rounds_used,
                        patch_handle=None,
                        patch_body=None,
                        ir_ssa=None,
                        trace=None,
                        code_patch_card=None,
                        feedback_line=fb_str or active_feedback,
                        plan_hash=None,
                        p_structural=None,
                        p_accept=None,
                        gate_exhausted=False,
                        attempts=tuple(attempts),
                        timing_ms=timing,
                        round_index=None,
                        passing_candidates=tuple(all_pool_records),
                    )
                continue
            except (SyntaxReject, ProvenanceError, ValueError) as exc:
                last_error_code = type(exc).__name__
                attempts.append(
                    CodeSynthesisAttempt(
                        round_index=round_idx,
                        candidate_index=c_idx,
                        status=type(exc).__name__,
                        error_code=type(exc).__name__,
                        patch_handle=handle,
                        ir_ssa=ir_ssa,
                        feedback_line=None,
                    )
                )
                continue

            if trace.status == "PLAN_READY":
                card_dict = (
                    backend.last_patch_card.to_dict()
                    if backend.last_patch_card is not None
                    else None
                )
                unified_diff = (
                    str(card_dict.get("unified_diff") or "")
                    if isinstance(card_dict, dict)
                    else ""
                )
                waymark_diff = (
                    backend.last_normalized_unified_diff
                    if isinstance(backend.last_normalized_unified_diff, str)
                    and backend.last_normalized_unified_diff.strip()
                    else unified_diff
                )
                passing.append(
                    {
                        "candidate_index": c_idx,
                        "handle": handle,
                        "body": stored_payload,
                        "raw_inner": raw_inner,
                        "payload_kind": cand_kind,
                        "unified_diff": unified_diff,
                        "waymark_diff": waymark_diff,
                        "ir_ssa": ir_ssa,
                        "trace": trace,
                        "card": card_dict,
                    }
                )
            else:
                attempts.append(
                    CodeSynthesisAttempt(
                        round_index=round_idx,
                        candidate_index=c_idx,
                        status=trace.status,
                        error_code=None,
                        patch_handle=handle,
                        ir_ssa=ir_ssa,
                        feedback_line=None,
                    )
                )
        timing["airlock_ms"] = round(
            timing["airlock_ms"] + (time.perf_counter() - t_air0) * 1000.0, 3
        )

        if passing:
            chosen = passing[0]
            chosen_p_struct: float | None = None
            chosen_p_acc: float | None = None
            cand_scores: dict[str, tuple[float | None, float | None]] = {
                str(c["handle"]): (None, None) for c in passing
            }
            cand_prompt_meta: dict[str, tuple[bool, int | None]] = {
                str(c["handle"]): (False, None) for c in passing
            }
            if waymark_loaded is not None:
                t_wm0 = time.perf_counter()
                wm_tokenizer = getattr(waymark_loaded, "tokenizer", None)
                wm_cfg = getattr(waymark_loaded, "config", None)
                wm_max_seq_len = (
                    int(wm_cfg.model.max_seq_len)
                    if wm_cfg is not None
                    and getattr(getattr(wm_cfg, "model", None), "max_seq_len", None)
                    is not None
                    else None
                )
                wm_prompts: list[str] = []
                for cand in passing:
                    w_diff = str(
                        cand.get("waymark_diff") or cand.get("unified_diff") or ""
                    )
                    if wm_tokenizer is not None and wm_max_seq_len is not None:
                        prompt_str, tok_n, is_trunc = (
                            fit_waymark_patch_prompt_to_budget(
                                schema_header=schema_header,
                                path=path,
                                symbol=symbol,
                                user_prompt=user_prompt,
                                ir_ssa=str(cand["ir_ssa"]),
                                tokenizer=wm_tokenizer,
                                max_seq_len=wm_max_seq_len,
                                patch_handle=str(cand["handle"]),
                                symbol_spec=sym_spec,
                                max_spec_chars=waymark_max_spec_chars,
                                unified_diff=w_diff,
                                include_diff=resolved_include_diff,
                                max_diff_chars=waymark_max_diff_chars,
                            )
                        )
                        wm_prompts.append(prompt_str)
                        cand_prompt_meta[str(cand["handle"])] = (is_trunc, tok_n)
                    else:
                        clean_w_diff = w_diff.replace("\r\n", "\n").strip()
                        char_trunc = (
                            resolved_include_diff
                            and bool(clean_w_diff)
                            and len(clean_w_diff) > waymark_max_diff_chars
                        )
                        wm_prompts.append(
                            format_waymark_patch_prompt(
                                schema_header=schema_header,
                                path=path,
                                symbol=symbol,
                                user_prompt=user_prompt,
                                ir_ssa=str(cand["ir_ssa"]),
                                patch_handle=str(cand["handle"]),
                                symbol_spec=sym_spec,
                                max_spec_chars=waymark_max_spec_chars,
                                unified_diff=w_diff,
                                include_diff=resolved_include_diff,
                                max_diff_chars=waymark_max_diff_chars,
                            )
                        )
                        cand_prompt_meta[str(cand["handle"])] = (char_trunc, None)
                scores = score_waymark_candidates(
                    waymark_loaded,
                    wm_prompts,
                    gate_bits=resolved_bits,
                    temperature=resolved_temp,
                )
                timing["waymark_ms"] = round(
                    timing["waymark_ms"] + (time.perf_counter() - t_wm0) * 1000.0, 3
                )
                survivors: list[tuple[float, float, dict[str, Any]]] = []
                for cand, sc in zip(passing, scores, strict=True):
                    ps = float(sc["p_structural"])
                    pa = float(sc["p_accept"])
                    h_key = str(cand["handle"])
                    cand_scores[h_key] = (ps, pa)
                    prev_trunc, prev_toks = cand_prompt_meta[h_key]
                    sc_trunc = bool(sc.get("diff_truncated", False))
                    sc_toks = sc.get("prompt_tokens")
                    cand_prompt_meta[h_key] = (
                        prev_trunc or sc_trunc,
                        int(sc_toks) if sc_toks is not None else prev_toks,
                    )
                    passed_gate = ps >= resolved_thresh and (
                        resolved_min_p_accept is None or pa >= resolved_min_p_accept
                    )
                    attempts.append(
                        CodeSynthesisAttempt(
                            round_index=round_idx,
                            candidate_index=int(cand["candidate_index"]),
                            status="PLAN_READY" if passed_gate else "WAYMARK_VETO",
                            error_code=None,
                            patch_handle=h_key,
                            ir_ssa=str(cand["ir_ssa"]),
                            feedback_line=None,
                            p_structural=ps,
                            p_accept=pa,
                        )
                    )
                    if passed_gate:
                        survivors.append((pa, ps, cand))
                if not survivors:
                    round_pool_records = [
                        CodeSynthesisPassingCandidate(
                            round_index=round_idx,
                            candidate_index=int(cand["candidate_index"]),
                            patch_handle=str(cand["handle"]),
                            patch_body=str(cand["body"]),
                            unified_diff=str(cand.get("unified_diff") or ""),
                            p_structural=cand_scores[str(cand["handle"])][0],
                            p_accept=cand_scores[str(cand["handle"])][1],
                            selected=False,
                            diff_truncated=cand_prompt_meta[str(cand["handle"])][0],
                            waymark_prompt_tokens=cand_prompt_meta[str(cand["handle"])][
                                1
                            ],
                            payload_kind=str(cand.get("payload_kind") or "patch"),
                        )
                        for cand in passing
                    ]
                    all_pool_records.extend(round_pool_records)
                    # Policy 3: when waymark_min_p_accept is set and rounds remain,
                    # attach a 1-line NormalizedStepFeedback WAYMARK_VETO reporting
                    # the exact failed predicate and scores, and allow the remaining
                    # bounded Markov repair round before failing closed.
                    if (
                        resolved_min_p_accept is not None
                        and round_idx < max_repair_rounds
                    ):
                        struct_passing_idxs = [
                            i
                            for i, sc in enumerate(scores)
                            if float(sc["p_structural"]) >= resolved_thresh
                        ]
                        if struct_passing_idxs:
                            best_idx = max(
                                struct_passing_idxs,
                                key=lambda i: (
                                    float(scores[i]["p_accept"]),
                                    float(scores[i]["p_structural"]),
                                ),
                            )
                            best_ps = float(scores[best_idx]["p_structural"])
                            best_pa = float(scores[best_idx]["p_accept"])
                            veto_detail = (
                                f"low_accept: p_accept={best_pa:.4f} < "
                                f"min_p_accept={resolved_min_p_accept:.4f} "
                                f"(p_structural={best_ps:.4f})"
                            )
                        else:
                            best_idx = max(
                                range(len(scores)),
                                key=lambda i: (
                                    float(scores[i]["p_structural"]),
                                    float(scores[i]["p_accept"]),
                                ),
                            )
                            best_ps = float(scores[best_idx]["p_structural"])
                            best_pa = float(scores[best_idx]["p_accept"])
                            veto_detail = (
                                f"structural_veto: p_structural={best_ps:.4f} < "
                                f"threshold={resolved_thresh:.4f} "
                                f"(p_accept={best_pa:.4f})"
                            )
                        best_cand = passing[best_idx]
                        wm_fb = NormalizedStepFeedback(
                            code="WAYMARK_VETO",
                            backend="code",
                            op="PROPOSE_PATCH",
                            target=path,
                            detail=veto_detail,
                        ).render()
                        if best_cand.get("payload_kind") == "hunk":
                            try:
                                active_failed_attempt = apply_hunk_blocks_to_span(
                                    sym_source, str(best_cand["raw_inner"])
                                ).rstrip("\n")
                            except ExecutionError:
                                active_failed_attempt = str(best_cand["raw_inner"])
                        else:
                            active_failed_attempt = str(best_cand["body"])
                        active_feedback = wm_fb
                        last_error_code = "GATE_EXHAUSTED"
                        if session is not None:
                            session.last_feedback = {"line": wm_fb}
                        _cleanup_unselected(keep_handle=None)
                        continue

                    _cleanup_unselected(keep_handle=None)
                    timing["total_ms"] = round(
                        (time.perf_counter() - t_total0) * 1000.0, 3
                    )
                    return CodeSynthesisResult(
                        status="GATE_EXHAUSTED",
                        path=path,
                        symbol=symbol,
                        rounds_used=rounds_used,
                        patch_handle=None,
                        patch_body=None,
                        ir_ssa=None,
                        trace=None,
                        code_patch_card=None,
                        feedback_line=active_feedback,
                        plan_hash=None,
                        p_structural=max(float(s["p_structural"]) for s in scores),
                        p_accept=max(float(s["p_accept"]) for s in scores),
                        gate_exhausted=True,
                        attempts=tuple(attempts),
                        timing_ms=timing,
                        round_index=None,
                        passing_candidates=tuple(all_pool_records),
                    )
                survivors.sort(key=lambda t: (t[0], t[1]), reverse=True)
                chosen_p_acc, chosen_p_struct, chosen = survivors[0]
            else:
                attempts.append(
                    CodeSynthesisAttempt(
                        round_index=round_idx,
                        candidate_index=int(chosen["candidate_index"]),
                        status="PLAN_READY",
                        error_code=None,
                        patch_handle=str(chosen["handle"]),
                        ir_ssa=str(chosen["ir_ssa"]),
                        feedback_line=None,
                    )
                )

            chosen_handle = str(chosen["handle"])
            all_pool_records.extend(
                CodeSynthesisPassingCandidate(
                    round_index=round_idx,
                    candidate_index=int(cand["candidate_index"]),
                    patch_handle=str(cand["handle"]),
                    patch_body=str(cand["body"]),
                    unified_diff=str(cand.get("unified_diff") or ""),
                    p_structural=cand_scores[str(cand["handle"])][0],
                    p_accept=cand_scores[str(cand["handle"])][1],
                    selected=(str(cand["handle"]) == chosen_handle),
                    diff_truncated=cand_prompt_meta[str(cand["handle"])][0],
                    waymark_prompt_tokens=cand_prompt_meta[str(cand["handle"])][1],
                    payload_kind=str(cand.get("payload_kind") or "patch"),
                )
                for cand in passing
            )
            pool_records = tuple(all_pool_records)
            plan_hash: str | None = None
            if session is not None and chosen["trace"].plan_diff is not None:
                session.last_feedback = None
                plan_hash = session.record_plan(
                    chosen["trace"],
                    ir_ssa=str(chosen["ir_ssa"]),
                    db_path=None,
                    schema_domain=None,
                    world_seed=chosen["trace"].world_seed,
                    backend_names=("code",),
                    backend_params=merged_params,
                )
            _cleanup_unselected(keep_handle=chosen_handle)
            timing["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 3)
            return CodeSynthesisResult(
                status="PLAN_READY",
                path=path,
                symbol=symbol,
                rounds_used=rounds_used,
                patch_handle=chosen_handle,
                patch_body=str(chosen["body"]),
                ir_ssa=str(chosen["ir_ssa"]),
                trace=chosen["trace"],
                code_patch_card=chosen["card"],
                feedback_line=active_feedback,
                plan_hash=plan_hash,
                p_structural=chosen_p_struct,
                p_accept=chosen_p_acc,
                gate_exhausted=False,
                attempts=tuple(attempts),
                timing_ms=timing,
                round_index=round_idx,
                passing_candidates=pool_records,
            )

        # No passing candidate this round: discard rejected payloads and advance
        # strictly Markov (only the latest 1-line assertion delta + concise failed body).
        _cleanup_unselected(keep_handle=None)
        if round_feedback is not None:
            active_feedback = round_feedback
            active_failed_attempt = round_failed_body
            if session is not None:
                session.last_feedback = {"line": round_feedback}
        else:
            break

    _cleanup_unselected(keep_handle=None)
    timing["total_ms"] = round((time.perf_counter() - t_total0) * 1000.0, 3)
    return CodeSynthesisResult(
        status=last_error_code,
        path=path,
        symbol=symbol,
        rounds_used=rounds_used,
        patch_handle=None,
        patch_body=None,
        ir_ssa=None,
        trace=None,
        code_patch_card=None,
        feedback_line=active_feedback,
        plan_hash=None,
        p_structural=None,
        p_accept=None,
        gate_exhausted=False,
        attempts=tuple(attempts),
        timing_ms=timing,
        round_index=None,
        passing_candidates=tuple(all_pool_records),
    )


__all__ = [
    "CODE_CONTEXT_OPEN",
    "CandidateGenerator",
    "CodeSynthesisAttempt",
    "CodeSynthesisPassingCandidate",
    "CodeSynthesisResult",
    "extract_fenced_patch_body",
    "extract_fenced_patch_or_hunk",
    "extract_symbol_spec",
    "fit_waymark_patch_prompt_to_budget",
    "format_code_synth_hunk_target",
    "format_code_synth_prompt",
    "format_code_synth_target",
    "format_waymark_patch_prompt",
    "run_code_patch_synthesis",
]
