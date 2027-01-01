"""Strongly typed IR kernel, static provenance checker, and SQLite micro-world.

Delegates to the compiled Rust PyO3 extension ``klab_ir`` when installed, and
uses the byte-identical zero-fallback Python kernel otherwise.
"""

from __future__ import annotations

from klab.ir.ambiguity import (
    AmbiguityKind,
    AmbiguityReport,
    DivergenceDetail,
    analyze_ssa_ambiguity,
    render_ambiguity_clarification,
)
from klab.ir.ast import (
    VALID_CALC_FUNCS,
    VALID_OP_NAMES,
    BoundLiteral,
    Calc,
    CalcFuncName,
    Call,
    ColumnRef,
    Emit,
    ExecutionError,
    HaltClarify,
    HaltResidual,
    IrFormat,
    IrProgram,
    Lookup,
    Op,
    OutOfScope,
    PlanDiff,
    ProposeWrite,
    ProvenanceError,
    RegRef,
    Slot,
    SyntaxReject,
    TraceStep,
    UnboundVar,
    VerifiedTrace,
    canonical_scalar_key,
    format_number,
    format_string,
)
from klab.ir.backends import (
    BACKEND_ENTRY_POINT_GROUP,
    BUILTIN_BACKENDS,
    BackendBuilder,
    BackendRegistry,
    BackendSpec,
    CommittedReceipt,
    FabricBackend,
    FtsBackend,
    Quantity,
    RepoBackend,
    RepoFileSpec,
    StateBackend,
    StepFabricRunner,
    SympyBackend,
    UnitsBackend,
    backend_spec,
    build_backend,
    builtin_backend_names,
    canonical_backend_params,
    discover_backends,
    is_builtin_backend,
    is_known_unit,
    make_quantity,
    unit_dimension,
)
from klab.ir.code_airlock import (
    BUILTIN_TOOLCHAINS,
    DEFAULT_CHECKS,
    DEFAULT_READ_ONLY_GLOBS,
    DEFAULT_SECRET_GLOBS,
    DEFAULT_TIMEOUT_S,
    HUNK_BASE_BLOB_HEADER_PREFIX,
    HUNK_BLOCK_END,
    HUNK_BLOCK_OLD,
    HUNK_BLOCK_SEP,
    HUNK_FENCE_CLOSE,
    HUNK_FENCE_OPEN,
    HUNK_PAYLOAD_SENTINEL,
    PATCH_FENCE_CLOSE,
    PATCH_FENCE_OPEN,
    PATCH_HANDLE_PREFIX,
    TOOLCHAIN_ENTRY_POINT_GROUP,
    CheckOutcome,
    CodeAirlockBackend,
    CodePatchCard,
    HunkLineOp,
    PatchPayloadStore,
    PythonToolchainAdapter,
    SymbolEntry,
    ToolchainAdapter,
    ToolchainSpec,
    apply_hunk_blocks_to_span,
    build_line_range_hunk_payload,
    build_localized_line_range_hunk_payload,
    build_minimal_hunk_payload,
    build_toolchain,
    classify_python_defect_class,
    discover_toolchains,
    encode_hunk_payload,
    extract_fenced_patch_body,
    extract_fenced_patch_or_hunk,
    extract_hunk_base_blob_sha256,
    format_numbered_symbol_source,
    is_bwrap_sandbox_available,
    is_hunk_payload,
    make_normalized_unified_diff,
    materialize_seed_git_repo,
    normalize_python_for_diff,
    parse_hunk_blocks,
    parse_hunk_operations,
    strip_numbered_symbol_source,
    verify_patch_with_hidden_oracles,
)
from klab.ir.code_synthesizer import (
    CODE_CONTEXT_OPEN,
    CodeSynthesisAttempt,
    CodeSynthesisPassingCandidate,
    CodeSynthesisResult,
    extract_symbol_spec,
    fit_waymark_patch_prompt_to_budget,
    format_code_synth_hunk_target,
    format_code_synth_prompt,
    format_code_synth_target,
    format_waymark_patch_prompt,
    run_code_patch_synthesis,
)
from klab.ir.crystallize import (
    CrystallizedMacro,
    MacroEffect,
    MacroParam,
    MacroParamType,
    MacroStore,
    crystallize_from_program,
)
from klab.ir.egress import (
    check_zero_identity_lexicon,
    format_egress_input,
    has_zero_identity_violation,
    render_canonical_egress,
    require_zero_identity,
)
from klab.ir.foraging import (
    ForagingConflictKind,
    ForagingConflictObservation,
)
from klab.ir.openapi import (
    OpenApiCatalog,
    OpenApiHttpAdapter,
    OpenApiMockServer,
    OpenApiResourceSpec,
    OpenApiWorld,
    load_openapi_spec,
    openapi_to_schema_and_edges,
    openapi_world_identity,
    validate_http_base_url,
)
from klab.ir.packs import (
    CapabilityGraphSpec,
    KnowledgeGraphSpec,
    KnowledgePack,
    NeuralGraphSpec,
    PackCodeAirlockSpec,
    PackFtsSpec,
    PackPresetSpec,
    PackTableSpec,
    PackWaypathSpec,
    load_pack,
    materialize_pack_db,
    resolve_pack_runtime_params,
    validate_pack,
)
from klab.ir.parser import lint_ir_bytelevel_alignment
from klab.ir.parser import parse_ir as _py_parse_ir
from klab.ir.parser import serialize_ir as _py_serialize_ir
from klab.ir.provenance import (
    parse_schema_capabilities,
    parse_schema_header,
)
from klab.ir.provenance import (
    verify_static_provenance as _py_verify_static_provenance,
)
from klab.ir.waypath import (
    WaypathAttestation,
    WaypathBackend,
    WaypathCitation,
    WaypathRecord,
    WaypathSnapshotServer,
    canonicalize_web_url,
    classify_freshness,
    compute_simhash64,
    sanitize_html_and_quarantine,
    verify_verbatim_citation,
)
from klab.ir.workflow import (
    NormalizedStepFeedback,
    NormalizedStepRecord,
    export_verified_step_record,
    normalize_code_check_feedback,
    normalize_execution_error_feedback,
)
from klab.ir.world import ColumnSpec, SchemaSpec, SqliteMicroWorld, TableSpec

try:
    import _klab_ir_native as _native_backend  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional native accelerator
    _native_backend = None


def native_backend_available() -> bool:
    """Return True when the compiled Rust PyO3 ``_klab_ir_native`` extension is loaded."""
    return _native_backend is not None


def _split_native_error(raw: str, default_code: str) -> tuple[str, str]:
    """Parse ``CODE: message`` emitted by ``_klab_ir_native`` Display impls."""
    if ": " in raw:
        prefix, rest = raw.split(": ", 1)
        if prefix and all(
            ch.isascii() and (ch.isupper() or ch.isdigit() or ch == "_")
            for ch in prefix
        ):
            return prefix, rest
    return default_code, raw


def parse_ir(text: str, fmt: IrFormat | str) -> IrProgram:
    """Strictly parse SSA or SExpr IR into an immutable ``IrProgram`` ADT."""
    resolved = IrFormat(fmt)
    if _native_backend is not None:
        try:
            _native_backend.validate_ir_syntax(text, resolved.value)
        except ValueError as err:
            code, msg = _split_native_error(str(err), "SYNTAX_REJECT")
            raise SyntaxReject(msg, code=code) from None
    return _py_parse_ir(text, resolved)


def serialize_ir(program: IrProgram, fmt: IrFormat | str) -> str:
    """Losslessly serialize ``program`` into SSA or SExpr."""
    return _py_serialize_ir(program, fmt)


def verify_static_provenance(prompt: str, schema_header: str, ast: IrProgram) -> None:
    """Verify static provenance of every literal and schema identifier in ``ast``."""
    if _native_backend is not None:
        ssa_text = _py_serialize_ir(ast, IrFormat.SSA)
        try:
            _native_backend.verify_static_provenance_ssa(
                prompt, schema_header, ssa_text
            )
        except ValueError as err:
            code, msg = _split_native_error(str(err), "PROVENANCE_ERROR")
            raise ProvenanceError(msg, code=code) from None
    _py_verify_static_provenance(prompt, schema_header, ast)


__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BUILTIN_BACKENDS",
    "BUILTIN_TOOLCHAINS",
    "CODE_CONTEXT_OPEN",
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
    "VALID_CALC_FUNCS",
    "VALID_OP_NAMES",
    "AmbiguityKind",
    "AmbiguityReport",
    "BackendBuilder",
    "BackendRegistry",
    "BackendSpec",
    "BoundLiteral",
    "Calc",
    "CalcFuncName",
    "Call",
    "CapabilityGraphSpec",
    "CheckOutcome",
    "CodeAirlockBackend",
    "CodePatchCard",
    "CodeSynthesisAttempt",
    "CodeSynthesisPassingCandidate",
    "CodeSynthesisResult",
    "ColumnRef",
    "ColumnSpec",
    "CommittedReceipt",
    "CrystallizedMacro",
    "DivergenceDetail",
    "Emit",
    "ExecutionError",
    "FabricBackend",
    "ForagingConflictKind",
    "ForagingConflictObservation",
    "FtsBackend",
    "HaltClarify",
    "HaltResidual",
    "HunkLineOp",
    "IrFormat",
    "IrProgram",
    "KnowledgeGraphSpec",
    "KnowledgePack",
    "Lookup",
    "MacroEffect",
    "MacroParam",
    "MacroParamType",
    "MacroStore",
    "NeuralGraphSpec",
    "NormalizedStepFeedback",
    "NormalizedStepRecord",
    "Op",
    "OpenApiCatalog",
    "OpenApiHttpAdapter",
    "OpenApiMockServer",
    "OpenApiResourceSpec",
    "OpenApiWorld",
    "OutOfScope",
    "PackCodeAirlockSpec",
    "PackFtsSpec",
    "PackPresetSpec",
    "PackTableSpec",
    "PackWaypathSpec",
    "PatchPayloadStore",
    "PlanDiff",
    "ProposeWrite",
    "ProvenanceError",
    "PythonToolchainAdapter",
    "Quantity",
    "RegRef",
    "RepoBackend",
    "RepoFileSpec",
    "SchemaSpec",
    "Slot",
    "SqliteMicroWorld",
    "StateBackend",
    "StepFabricRunner",
    "SymbolEntry",
    "SympyBackend",
    "SyntaxReject",
    "TableSpec",
    "ToolchainAdapter",
    "ToolchainSpec",
    "TraceStep",
    "UnboundVar",
    "UnitsBackend",
    "VerifiedTrace",
    "WaypathAttestation",
    "WaypathBackend",
    "WaypathCitation",
    "WaypathRecord",
    "WaypathSnapshotServer",
    "analyze_ssa_ambiguity",
    "apply_hunk_blocks_to_span",
    "backend_spec",
    "build_backend",
    "build_line_range_hunk_payload",
    "build_localized_line_range_hunk_payload",
    "build_minimal_hunk_payload",
    "build_toolchain",
    "builtin_backend_names",
    "canonical_backend_params",
    "canonical_scalar_key",
    "canonicalize_web_url",
    "check_zero_identity_lexicon",
    "classify_freshness",
    "classify_python_defect_class",
    "compute_simhash64",
    "crystallize_from_program",
    "discover_backends",
    "discover_toolchains",
    "encode_hunk_payload",
    "export_verified_step_record",
    "extract_fenced_patch_body",
    "extract_fenced_patch_or_hunk",
    "extract_hunk_base_blob_sha256",
    "extract_symbol_spec",
    "fit_waymark_patch_prompt_to_budget",
    "format_code_synth_hunk_target",
    "format_code_synth_prompt",
    "format_code_synth_target",
    "format_egress_input",
    "format_number",
    "format_numbered_symbol_source",
    "format_string",
    "format_waymark_patch_prompt",
    "has_zero_identity_violation",
    "is_builtin_backend",
    "is_bwrap_sandbox_available",
    "is_hunk_payload",
    "is_known_unit",
    "lint_ir_bytelevel_alignment",
    "load_openapi_spec",
    "load_pack",
    "make_normalized_unified_diff",
    "make_quantity",
    "materialize_pack_db",
    "materialize_seed_git_repo",
    "native_backend_available",
    "normalize_code_check_feedback",
    "normalize_execution_error_feedback",
    "normalize_python_for_diff",
    "openapi_to_schema_and_edges",
    "openapi_world_identity",
    "parse_hunk_blocks",
    "parse_hunk_operations",
    "parse_ir",
    "parse_schema_capabilities",
    "parse_schema_header",
    "render_ambiguity_clarification",
    "render_canonical_egress",
    "require_zero_identity",
    "resolve_pack_runtime_params",
    "run_code_patch_synthesis",
    "sanitize_html_and_quarantine",
    "serialize_ir",
    "strip_numbered_symbol_source",
    "unit_dimension",
    "validate_http_base_url",
    "validate_pack",
    "verify_patch_with_hidden_oracles",
    "verify_static_provenance",
    "verify_verbatim_citation",
]
