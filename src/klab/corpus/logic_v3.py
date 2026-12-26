"""Rung 5 v3 corpus & probe builders: multi-backend Step-Function Fabric + PROPOSE_WRITE.

Compiles a single flat-SSA IR DAG across 5 heterogeneous deterministic backends:
1. ``sqlite`` (``LOOKUP`` + dry-run ``PROPOSE_WRITE`` -> ``PLAN_READY``)
2. ``units`` (pint-compatible dimensional physics conversions: ``CONVERT``)
3. ``sympy`` (exact rational algebra: ``SOLVE_LINEAR``, ``POLY_EVAL``, ``EXACT_RATIO``)
4. ``repo`` (ripgrep-style virtual codebase search: ``GREP_COUNT``, ``LINE_COUNT``)
5. ``state`` (air-gapped multi-turn ``VerifiedTrace`` handles: ``GET``)

Every regime keeps ``train``, ``validation``/``heldout``, and ``final`` strictly
disjoint across phrasings, entity keys, repo file paths/patterns, state handle
names, unseen SQLite schemas, and unseen ``HALT_RESIDUAL`` modifier families.
"""

from __future__ import annotations

import hashlib
import random
from typing import TYPE_CHECKING, Literal

from klab.ir import (
    BackendRegistry,
    BoundLiteral,
    Calc,
    Call,
    Emit,
    HaltClarify,
    HaltResidual,
    IrProgram,
    Lookup,
    OutOfScope,
    ProposeWrite,
    RegRef,
    RepoBackend,
    RepoFileSpec,
    StateBackend,
    SympyBackend,
    UnitsBackend,
)

if TYPE_CHECKING:
    from klab.corpus.logic_compiler import CompiledSkeleton, DomainSpec


V3RegimeName = Literal[
    "fabric_units_sqlite",
    "fabric_sympy_sqlite",
    "fabric_repo_sqlite",
    "fabric_propose_write",
    "fabric_multiturn_state",
    "fabric_halt_clarify",
    "fabric_halt_residual",
    "fabric_out_of_scope",
    "fabric_unseen_and_halt",
]

REGIMES_V3: tuple[V3RegimeName, ...] = (
    "fabric_units_sqlite",
    "fabric_sympy_sqlite",
    "fabric_repo_sqlite",
    "fabric_propose_write",
    "fabric_multiturn_state",
    "fabric_halt_clarify",
    "fabric_halt_residual",
    "fabric_out_of_scope",
)

V3_CAPABILITY_SLICES: tuple[str, ...] = (
    "cross_backend_units_sqlite",
    "cross_backend_sympy_sqlite",
    "repo_forensics_cross_backend",
    "gated_propose_write",
    "multiturn_trace_state",
    "unseen_backend_and_halt",
)


# --- Per-Column Physical Unit Conversion Tables -----------------------------
# Every conversion is bound strictly to ``ColumnSpec.unit`` on the table schema
# so prompts and IR never request dimensionally invalid conversions.

_UNIT_COMPATIBLE_TARGETS: dict[str, tuple[str, ...]] = {
    "degC": ("degK", "degF"),
    "degK": ("degC", "degF"),
    "W": ("kW", "hp"),
    "mW": ("W", "kW"),
    "kW": ("W", "hp"),
    "kg": ("lb", "g"),
    "g": ("kg", "lb"),
    "ms": ("s", "us"),
    "V": ("mV", "kV"),
    "Nm": ("lbf_ft", "kNm"),
    "kNm": ("Nm", "lbf_ft"),
    "bar": ("kPa", "psi"),
    "Pa": ("kPa", "psi"),
    "m": ("ft", "cm"),
    "mm": ("cm", "in"),
    "lph": ("lpm", "gpm"),
    "lpm": ("lps", "gpm"),
    "lps": ("lpm", "gpm"),
    "gpm": ("lpm", "lps"),
    "kN": ("N", "lbf"),
    "ppm": ("ppb", "pct"),
    "pct": ("ppm", "ppb"),
    "t": ("kg", "lb"),
}

_UNIT_WRITE_INPUTS: dict[str, str] = {
    "degC": "degF",
    "degK": "degC",
    "W": "kW",
    "mW": "W",
    "kW": "W",
    "kg": "lb",
    "g": "kg",
    "ms": "s",
    "V": "mV",
    "Nm": "lbf_ft",
    "kNm": "Nm",
    "bar": "psi",
    "Pa": "kPa",
    "m": "ft",
    "mm": "in",
    "lph": "lpm",
    "lpm": "gpm",
    "lps": "lpm",
    "gpm": "lpm",
    "kN": "lbf",
    "ppm": "ppb",
    "pct": "ppm",
    "t": "kg",
}


def domain_unit_column_and_pair(
    domain: DomainSpec, rng: random.Random
) -> tuple[str, str, str]:
    """Return ``(column_name, src_unit, dst_unit)`` bound to a physical column on ``domain``."""
    col_map = {col.name: col for col in domain.table.columns}
    preferred = (domain.metric_a, domain.aux_metric, domain.metric_b)
    for col_name in preferred:
        col = col_map.get(col_name)
        if col is not None and col.unit in _UNIT_COMPATIBLE_TARGETS:
            return col.name, col.unit, rng.choice(_UNIT_COMPATIBLE_TARGETS[col.unit])
    for col in domain.table.columns:
        if col.name != domain.table.key_col and col.unit in _UNIT_COMPATIBLE_TARGETS:
            return col.name, col.unit, rng.choice(_UNIT_COMPATIBLE_TARGETS[col.unit])
    raise ValueError(
        f"domain {domain.schema.schema_id!r} declares no column with a convertible physical unit"
    )


def domain_write_unit_column_and_pair(domain: DomainSpec) -> tuple[str, str, str]:
    """Return ``(target_column_name, input_unit, target_col_unit)`` bound to a physical column."""
    col_map = {col.name: col for col in domain.table.columns}
    preferred = (domain.metric_b, domain.aux_metric, domain.metric_a)
    for col_name in preferred:
        col = col_map.get(col_name)
        if col is not None and col.unit in _UNIT_WRITE_INPUTS:
            return col.name, _UNIT_WRITE_INPUTS[col.unit], col.unit
    for col in domain.table.columns:
        if col.name != domain.table.key_col and col.unit in _UNIT_WRITE_INPUTS:
            return col.name, _UNIT_WRITE_INPUTS[col.unit], col.unit
    raise ValueError(
        f"domain {domain.schema.schema_id!r} declares no writable column with a physical unit"
    )


def domain_unit_pair(domain: DomainSpec, rng: random.Random) -> tuple[str, str]:
    _, src, dst = domain_unit_column_and_pair(domain, rng)
    return src, dst


def domain_write_unit_pair(domain: DomainSpec) -> tuple[str, str]:
    _, src, dst = domain_write_unit_column_and_pair(domain)
    return src, dst


# --- Split-Disjoint Repo Virtual Codebases & Search Patterns ----------------

_REPO_SPECS: dict[str, tuple[RepoFileSpec, ...]] = {
    "train": (
        RepoFileSpec(
            "src/core/engine.py", ("validate_step", "emit_trace", "pack_batch")
        ),
        RepoFileSpec("src/core/router.py", ("route_slot", "flush_ring", "check_bound")),
        RepoFileSpec("src/net/codec.py", ("parse_line", "hash_key", "pack_batch")),
        RepoFileSpec(
            "src/io/loader.py", ("check_bound", "parse_line", "validate_step")
        ),
        RepoFileSpec("src/sched/queue.py", ("flush_ring", "route_slot", "emit_trace")),
        RepoFileSpec("src/mem/cache.py", ("hash_key", "pack_batch", "route_slot")),
        RepoFileSpec(
            "src/check/lint.py", ("validate_step", "check_bound", "parse_line")
        ),
        RepoFileSpec("src/cli/parse.py", ("parse_line", "emit_trace", "hash_key")),
    ),
    "validation": (
        RepoFileSpec(
            "src/audit/guard.py", ("verify_plan", "guard_write", "seal_frame")
        ),
        RepoFileSpec(
            "src/plan/diff.py", ("verify_plan", "acquire_lock", "guard_write")
        ),
        RepoFileSpec(
            "src/edge/flash.py", ("seal_frame", "acquire_lock", "verify_plan")
        ),
        RepoFileSpec(
            "src/sync/lease.py", ("acquire_lock", "guard_write", "seal_frame")
        ),
    ),
    "final": (
        RepoFileSpec("src/vault/crypt.py", ("attest_hash", "quorum_vote", "veto_rank")),
        RepoFileSpec("src/mesh/peer.py", ("quorum_vote", "drift_check", "attest_hash")),
        RepoFileSpec("src/probe/drift.py", ("drift_check", "veto_rank", "quorum_vote")),
        RepoFileSpec("src/gate/veto.py", ("veto_rank", "attest_hash", "drift_check")),
    ),
}

_PROC_REPO_DIRS: tuple[str, ...] = (
    "pkg/kern",
    "pkg/data",
    "pkg/eval",
    "pkg/bus",
    "pkg/ir",
    "pkg/ops",
)
_PROC_REPO_FILES: tuple[str, ...] = (
    "kernel.py",
    "frame.py",
    "stream.py",
    "table.py",
    "worker.py",
    "index.py",
    "store.py",
    "codec.py",
)
_PROC_REPO_SYMS: tuple[str, ...] = (
    "step_eval",
    "bind_slot",
    "read_cell",
    "mark_done",
    "split_row",
    "scan_key",
    "build_ast",
    "trim_buf",
)


def build_repo_backend(
    split: str, seed: int, rng: random.Random
) -> tuple[RepoBackend, tuple[RepoFileSpec, ...]]:
    base_specs = _REPO_SPECS[split]
    if split == "train" and rng.random() < 0.35:
        d = rng.choice(_PROC_REPO_DIRS)
        f1, f2 = rng.sample(_PROC_REPO_FILES, 2)
        syms = tuple(rng.sample(_PROC_REPO_SYMS, 3))
        specs = (
            RepoFileSpec(f"{d}/{f1}", syms),
            RepoFileSpec(f"{d}/{f2}", syms),
            *base_specs[:2],
        )
    else:
        specs = base_specs
    return RepoBackend.from_seed(seed, specs), specs


# --- Split-Disjoint Multi-Turn State Handles --------------------------------

_STATE_HANDLES: dict[str, tuple[str, ...]] = {
    "train": (
        "turn1_temp",
        "prior_load",
        "prev_margin",
        "saved_flow",
        "prev_reading",
        "t1_headroom",
        "prior_budget",
        "prev_offset",
    ),
    "validation": (
        "prev_delta_v",
        "cached_limit",
        "prior_flux",
        "turn1_gauge",
    ),
    "final": (
        "t1_sealed_val",
        "prior_quota",
        "cached_span",
        "turn1_datum",
    ),
}

_PROC_STATE_STEMS: tuple[str, ...] = (
    "gain",
    "bias",
    "rate",
    "load",
    "span",
    "drop",
    "peak",
    "base",
    "trim",
    "step",
)


def build_state_backend(
    split: str, seed: int, rng: random.Random
) -> tuple[StateBackend, str]:
    """Seed a counterfactual prior-turn VerifiedTrace scalar handle."""
    if split == "train" and rng.random() < 0.35:
        handle = f"t1_{rng.choice(_PROC_STATE_STEMS)}_{rng.randint(10, 99)}"
    else:
        handle = rng.choice(_STATE_HANDLES[split])
    h = hashlib.sha256(f"state:{seed}:{handle}".encode()).digest()
    raw = int.from_bytes(h[:4], "big") % 10000
    val = round(12.0 + (raw / 10000.0) * 140.0, 2)
    return StateBackend({handle: val}), handle


# --- Split-Disjoint Phrasing Templates --------------------------------------

_UNITS_CONVERT_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "convert {col} on {noun} {key} from {src} to {dst}",
        "fetch {tbl} {col} for {noun} {key} and convert from {src} to {dst}",
        "translate {noun} {key} {col} from {src} into {dst}",
        "read {col} of {noun} {key} in {tbl} and express from {src} to {dst}",
        "rescale {col} at {noun} {key} from unit {src} to unit {dst}",
        "compute {col} for {noun} {key} converted from {src} to {dst}",
        "transform {tbl} entry {key} {col} from {src} to {dst}",
        "get {col} on {noun} {key} mapped from {src} to {dst}",
        "convert {tbl} {noun} {key} {col} ({src} to {dst})",
        "rescale {noun} {key} {col} ({src} to {dst})",
    ),
    "validation": (
        "express {tbl} {noun} {key} {col} in {dst} starting from {src}",
        "re-express {col} for {noun} {key} converting {src} into {dst}",
    ),
    "final": (
        "report {noun} {key} {col} after unit conversion from {src} to {dst}",
        "map {tbl} record {key} {col} across units {src} to {dst}",
    ),
}

_UNITS_CONVERT_DELTA_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "convert {col} on {noun} {key} from {src} to {dst} then subtract {bound}",
        "fetch {col} for {noun} {key}, convert {src} to {dst}, and minus {bound}",
        "transform {tbl} {col} at {key} from {src} to {dst} less {bound}",
        "rescale {noun} {key} {col} from {src} to {dst} and compute difference minus {bound}",
        "convert {noun} {key} {col} from {src} to {dst}, then reduce by {bound}",
        "take {col} on {noun} {key} from {src} into {dst} and subtract {bound}",
        "convert {tbl} {noun} {key} {col} ({src} to {dst}) minus {bound}",
        "adjust converted {noun} {key} {col} ({src} to {dst}) down by {bound}",
    ),
    "validation": (
        "shift converted {tbl} {noun} {key} {col} ({src} to {dst}) down by {bound}",
        "after converting {col} at {noun} {key} from {src} to {dst}, subtract {bound}",
    ),
    "final": (
        "deduct {bound} from {noun} {key} {col} converted out of {src} into {dst}",
        "obtain ({src} to {dst}) converted {col} on {key} minus {bound}",
    ),
}

_SYMPY_LINEAR_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "solve {k} * x + {a} = {b} for x using {noun} {key} in {tbl}",
        "using {tbl} {noun} {key}, solve linear equation {k} * x + {a} = {b}",
        "find exact x where {k} * x + {a} equals {b} on {noun} {key}",
        "compute symbolic root of {k} * x + {a} = {b} for {noun} {key}",
        "determine x satisfying {k} * x + {a} = {b} from {tbl} entry {key}",
        "solve linear relation {k} * x + {a} = {b} on {noun} {key}",
    ),
    "validation": (
        "isolate x in {k} * x + {a} = {b} with {a} and {b} from {noun} {key}",
        "obtain symbolic solution x to {k} * x + {a} = {b} for {tbl} {key}",
    ),
    "final": (
        "evaluate exact linear root x of {k} * x + {a} = {b} at {tbl} {noun} {key}",
        "recover x solving {k} * x + {a} = {b} on {noun} {key}",
    ),
}

_SYMPY_POLY_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "evaluate quadratic {a}*x^2 + {b}*x + {c} at x = {col} of {noun} {key}",
        "compute polynomial {a}*x^2 + {b}*x + {c} with x from {tbl} {noun} {key} {col}",
        "substitute {noun} {key} {col} into {a}*x^2 + {b}*x + {c} via sympy",
        "find exact value of {a}*x^2 + {b}*x + {c} for x = {col} on {noun} {key}",
        "evaluate {a}*x^2 + {b}*x + {c} using {tbl} entry {key} {col} as x",
        "calculate polynomial response {a}*x^2 + {b}*x + {c} at {noun} {key} {col}",
    ),
    "validation": (
        "apply quadratic formula {a}*x^2 + {b}*x + {c} to {col} of {tbl} {noun} {key}",
        "obtain polynomial output {a}*x^2 + {b}*x + {c} at x = {col} on {key}",
    ),
    "final": (
        "compute exact quadratic {a}*x^2 + {b}*x + {c} evaluated at {noun} {key} {col}",
        "plug {tbl} {key} {col} into {a}*x^2 + {b}*x + {c}",
    ),
}

_SYMPY_RATIO_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "compute exact sympy ratio of {col} on {noun} {ka} to {noun} {kb}",
        "find exact rational ratio {col}({ka}) / {col}({kb}) in {tbl} via sympy",
        "divide {col} of {noun} {ka} by {col} of {noun} {kb} using exact sympy ratio",
        "evaluate exact ratio between {noun} {ka} and {noun} {kb} on {col} via sympy",
        "get sympy exact ratio of {tbl} {col} for {ka} over {kb}",
        "calculate exact rational quotient of {col} at {ka} over {kb} via sympy",
    ),
    "validation": (
        "determine exact sympy quotient {col} on {noun} {ka} over {noun} {kb}",
        "express {tbl} {col} of {ka} over {kb} as exact sympy ratio",
    ),
    "final": (
        "obtain exact sympy ratio taking {col} at {noun} {ka} over {noun} {kb}",
        "compute rational sympy quotient {col}({ka}) divided by {col}({kb})",
    ),
}

_REPO_DENSITY_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "compute match density of pattern {pat} in {path} (matches divided by total lines)",
        "find ratio of lines matching {pat} to total line count in {path}",
        "count {pat} matches in {path} and divide by total lines in {path}",
        "calculate fraction of lines containing {pat} inside {path}",
        "divide grep match count of {pat} by line count for {path}",
        "measure {pat} hit ratio over total lines of repo file {path}",
    ),
    "validation": (
        "quantify proportion of lines matching {pat} relative to file length in {path}",
        "derive hit-per-line ratio for {pat} across {path}",
    ),
    "final": (
        "obtain relative occurrence density of {pat} over total lines in {path}",
        "express grep count of {pat} as a fraction of lines in {path}",
    ),
}

_REPO_SQLITE_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "multiply grep count of {pat} in {path} by {col} of {noun} {key}",
        "count lines matching {pat} in {path} and multiply by {tbl} {col} on {noun} {key}",
        "compute product of {pat} matches in {path} and {noun} {key} {col}",
        "find ({pat} matches in {path}) times ({col} for {noun} {key})",
        "scale {pat} hit count from {path} by {tbl} entry {key} {col}",
        "take repo grep count of {pat} in {path} multiplied by {col} on {noun} {key}",
    ),
    "validation": (
        "weight {pat} occurrences in {path} by {tbl} {noun} {key} {col}",
        "form product combining {pat} matches in {path} with {col} at {key}",
    ),
    "final": (
        "obtain total score: grep count of {pat} in {path} times {col} on {noun} {key}",
        "multiply repo hits for {pat} inside {path} with {tbl} {key} {col}",
    ),
}

_REPO_DIFF_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "compute difference in {pat} matches between {path_a} and {path_b}",
        "subtract {pat} grep count in {path_b} from {pat} grep count in {path_a}",
        "find {pat} hits in {path_a} minus {pat} hits in {path_b}",
        "calculate match count delta for {pat}: {path_a} minus {path_b}",
        "how many more lines match {pat} in {path_a} than in {path_b}",
        "count {pat} in {path_a} less count of {pat} in {path_b}",
    ),
    "validation": (
        "quantify surplus {pat} occurrences in {path_a} over {path_b}",
        "derive net match gap for {pat} from {path_a} less {path_b}",
    ),
    "final": (
        "obtain {pat} grep count margin taking {path_a} minus {path_b}",
        "state difference of {pat} hits: {path_a} less {path_b}",
    ),
}

_PROPOSE_WRITE_CALC_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "propose updating {col} on {noun} {key} in {tbl} by adding {delta}",
        "draft a write plan increasing {tbl} {col} for {noun} {key} by {delta}",
        "prepare dry-run update setting {noun} {key} {col} to current {col} plus {delta}",
        "propose raising {col} on {noun} {key} by {delta}",
        "create update plan for {tbl} entry {key}: set {col} to {col} + {delta}",
        "stage mutation adding {delta} to {col} of {noun} {key}",
        "propose incrementing {tbl} {noun} {key} {col} by {delta}",
        "stage dry-run write bumping {col} on {noun} {key} up by {delta}",
        "prepare gated update increasing {col} at {tbl} {key} by {delta}",
        "propose write plan: add {delta} to {noun} {key} {col}",
    ),
    "validation": (
        "formulate dry-run mutation bumping {tbl} {noun} {key} {col} up by {delta}",
        "plan gated write incrementing {col} on {noun} {key} by {delta}",
    ),
    "final": (
        "generate approval-gated update raising {noun} {key} {col} by {delta}",
        "emit write proposal adding {delta} onto {tbl} record {key} {col}",
    ),
}

_PROPOSE_WRITE_UNITS_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "convert {val} from {src} to {dst} and propose setting {col} on {noun} {key} in {tbl}",
        "draft a write plan setting {noun} {key} {col} to {val} converted from {src} to {dst}",
        "convert {val} {src} into {dst} then propose updating {tbl} {key} {col}",
        "prepare dry-run update for {noun} {key} {col} using {val} converted from {src} to {dst}",
        "stage mutation setting {col} of {noun} {key} to {val} ({src} to {dst})",
        "propose setting {tbl} {col} on {noun} {key} after converting {val} from {src} to {dst}",
        "stage gated update on {tbl} {key} {col} with {val} converted {src} to {dst}",
        "propose assigning {noun} {key} {col} using {val} translated from {src} to {dst}",
    ),
    "validation": (
        "formulate write plan assigning {noun} {key} {col} from {val} converted {src} to {dst}",
        "plan gated update on {tbl} {key} {col} with {val} mapped from {src} to {dst}",
    ),
    "final": (
        "emit dry-run proposal setting {noun} {key} {col} to {val} converted {src} into {dst}",
        "generate gated write for {tbl} record {key} {col} via {val} ({src} to {dst})",
    ),
}

_PROPOSE_WRITE_LITERAL_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "propose setting {col} on {noun} {key} in {tbl} to {val}",
        "draft a write plan assigning {val} to {col} for {noun} {key}",
        "prepare dry-run update changing {tbl} {key} {col} to {val}",
        "stage mutation setting {noun} {key} {col} equal to {val}",
        "create gated write plan: set {col} of {noun} {key} to {val}",
        "propose updating {tbl} entry {key} {col} to {val}",
        "stage dry-run overwrite of {col} on {noun} {key} with {val}",
        "propose direct write replacing {tbl} {noun} {key} {col} with {val}",
    ),
    "validation": (
        "formulate approval-gated change setting {tbl} {noun} {key} {col} to {val}",
        "plan dry-run overwrite of {col} on {noun} {key} with {val}",
    ),
    "final": (
        "emit gated mutation setting {noun} {key} {col} to target {val}",
        "generate write proposal assigning {val} onto {tbl} record {key} {col}",
    ),
}

# Train-only interactive multi-turn follow-up phrasings (strictly disjoint from
# episodes.py heldout/final phrasings).
_TRAIN_CLARIFY_BIND_TPLS: tuple[str, ...] = (
    "clarification supplied: bind {sym} to {val} and add {val} to {col} on {noun} {key}",
    "missing input {sym} resolved as {val}; compute {col} plus {val} for {tbl} {noun} {key}",
    "follow-up value {sym} = {val}: sum {col} of {noun} {key} and {val}",
    "user supplied {sym} = {val}; calculate {col} + {val} at {tbl} entry {key}",
)
_TRAIN_PROPOSE_REVISE_TPLS: tuple[str, ...] = (
    "revise prior plan {handle}: multiply {handle} by {factor} and propose setting {col} on {noun} {key}",
    "follow-up on {handle}: scale {handle} by factor {factor} and draft write plan for {tbl} {noun} {key} {col}",
    "adjust staged plan {handle} times {factor} and propose updating {col} of {noun} {key}",
    "recalculate draft {handle} multiplied by {factor} then stage write to {tbl} {key} {col}",
)
_TRAIN_RESIDUAL_DROP_TPLS: tuple[str, ...] = (
    'drop modifier "{span}" and convert {col} on {noun} {key} from {src} to {dst}',
    'omit constraint "{span}"; fetch {tbl} {col} for {noun} {key} and convert {src} to {dst}',
    'proceed without "{span}" and translate {noun} {key} {col} from {src} into {dst}',
    'discard "{span}" then rescale {col} at {noun} {key} ({src} to {dst})',
)

_STATE_UNITS_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "load prior trace value {handle} from state and convert from {src} to {dst}",
        "fetch saved handle {handle} from state, then convert {src} to {dst}",
        "convert stored state handle {handle} from {src} into {dst}",
        "take state handle {handle} and rescale from {src} to {dst}",
        "retrieve {handle} via state and express from {src} to {dst}",
        "read prior turn handle {handle} from state and map {src} to {dst}",
    ),
    "validation": (
        "re-express prior state handle {handle} converting {src} into {dst}",
        "pull {handle} from state and transform units from {src} to {dst}",
    ),
    "final": (
        "convert verified state handle {handle} across units {src} to {dst}",
        "retrieve {handle} in state and report in {dst} from {src}",
    ),
}

_STATE_SQLITE_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "subtract prior state handle {handle} from {col} on {noun} {key} in {tbl}",
        "compute {col} of {noun} {key} minus saved state handle {handle}",
        "fetch {tbl} {col} for {noun} {key} and subtract state value {handle}",
        "find difference between {noun} {key} {col} and prior state handle {handle}",
        "calculate ({col} on {noun} {key}) less state handle {handle}",
        "measure delta of {tbl} entry {key} {col} relative to state handle {handle}",
    ),
    "validation": (
        "quantify shift from state handle {handle} up to {tbl} {noun} {key} {col}",
        "derive {col} at {noun} {key} minus cached state handle {handle}",
    ),
    "final": (
        "obtain margin taking {noun} {key} {col} less verified state handle {handle}",
        "compute gap between {tbl} record {key} {col} and state handle {handle}",
    ),
}

_STATE_SYMPY_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "load state handle {handle} and solve {k} * x + {b} = {handle} for x",
        "using prior state handle {handle}, solve linear equation {k} * x + {b} = {handle}",
        "find exact x where {k} * x + {b} equals state value {handle}",
        "retrieve {handle} from state and solve {k} * x + {b} = {handle} via sympy",
        "compute symbolic root x of {k} * x + {b} = {handle} using state handle {handle}",
        "determine x satisfying {k} * x + {b} = {handle} from state",
    ),
    "validation": (
        "isolate x in {k} * x + {b} = {handle} after loading state handle {handle}",
        "obtain exact linear solution x for {k} * x + {b} = {handle} using state",
    ),
    "final": (
        "recover symbolic x solving {k} * x + {b} = {handle} from verified state handle {handle}",
        "evaluate exact root x of {k} * x + {b} = {handle} against state handle {handle}",
    ),
}


def build_fabric_registry(
    split: str, seed: int, rng: random.Random
) -> tuple[BackendRegistry, tuple[RepoFileSpec, ...], str]:
    """Build a full 4-backend registry (units, sympy, repo, state) for a v3 instance."""
    repo_backend, repo_specs = build_repo_backend(split, seed, rng)
    state_backend, state_handle = build_state_backend(split, seed, rng)
    registry = BackendRegistry(
        (UnitsBackend(), SympyBackend(), repo_backend, state_backend)
    )
    return registry, repo_specs, state_handle


# --- Per-Regime Builders ----------------------------------------------------


def build_v3_regime(
    *,
    regime: V3RegimeName,
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    split: str,
    repo_specs: tuple[RepoFileSpec, ...],
    state_handle: str,
    oov_byte_symbol_fraction: float = 0.0,
) -> tuple[str, IrProgram, str, tuple[str, ...]]:
    """Build ``(prompt, program, branch_key, active_keys)`` for one v3 regime."""
    from klab.corpus.logic_compiler import (
        _build_out_of_scope,
        _build_underspecified,
        sample_split_keys,
    )
    from klab.corpus.logic_v2 import (
        RESIDUAL_MODIFIER_FAMILIES,
        sample_train_residual_span,
    )

    tbl = domain.table
    col_a = domain.metric_a
    col_b = domain.metric_b

    if regime == "fabric_units_sqlite":
        (key,) = sample_split_keys(domain, split, rng, k=1)
        unit_col, src_u, dst_u = domain_unit_column_and_pair(domain, rng)
        followup_roll = rng.randrange(8) if split == "train" else -1
        if split == "train" and followup_roll == 6:
            # Interactive multi-turn follow-up: residual-drop -> execute units conversion.
            for _ in range(8):
                fam, span = sample_train_residual_span(rng)
                if fam not in {"unit_conversion", "proc_unit"}:
                    break
            else:
                span = "excluding readings above 3 sigma"
            tpl = rng.choice(_TRAIN_RESIDUAL_DROP_TPLS)
            prompt = tpl.format(
                span=span,
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=unit_col,
                src=src_u,
                dst=dst_u,
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(key),
                        (unit_col,),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", unit_col),
                            BoundLiteral(src_u),
                            BoundLiteral(dst_u),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            )
            return prompt, prog, f"units_residual_drop:{src_u}_{dst_u}", (key,)
        if split == "train" and followup_roll == 7:
            # Interactive multi-turn follow-up: clarify-bind -> LOOKUP + CALC(ADD, r0.col_a, val) -> EMIT.
            from klab.corpus.logic_compiler import sample_train_missing_symbol

            sym = sample_train_missing_symbol(domain, rng)
            val = rng.choice((2.5, 4.5, 6.0, 8.5, 12.0, 15.5))
            tpl = rng.choice(_TRAIN_CLARIFY_BIND_TPLS)
            prompt = tpl.format(
                sym=sym,
                val=val,
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=col_a,
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"), tbl.name, tbl.key_col, BoundLiteral(key), (col_a,)
                    ),
                    Calc(RegRef("r1"), "ADD", RegRef("r0", col_a), BoundLiteral(val)),
                    Emit((RegRef("r1"),)),
                )
            )
            return prompt, prog, "clarify_bind_followup", (key,)
        sub_kind = branch_idx % 2
        if sub_kind == 0:
            tpl = rng.choice(_UNITS_CONVERT_TPLS[split])
            prompt = tpl.format(
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=unit_col,
                src=src_u,
                dst=dst_u,
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(key),
                        (unit_col,),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", unit_col),
                            BoundLiteral(src_u),
                            BoundLiteral(dst_u),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            )
            return prompt, prog, f"units_convert:{src_u}_{dst_u}", (key,)
        bound = rng.choice((10, 25, 50, 100, 250))
        tpl = rng.choice(_UNITS_CONVERT_DELTA_TPLS[split])
        prompt = tpl.format(
            tbl=tbl.name,
            noun=domain.entity_noun,
            key=key,
            col=unit_col,
            src=src_u,
            dst=dst_u,
            bound=bound,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(key),
                    (unit_col,),
                ),
                Call(
                    RegRef("r1"),
                    "units",
                    "CONVERT",
                    (
                        RegRef("r0", unit_col),
                        BoundLiteral(src_u),
                        BoundLiteral(dst_u),
                    ),
                ),
                Calc(RegRef("r2"), "SUB", RegRef("r1"), BoundLiteral(bound)),
                Emit((RegRef("r2"),)),
            )
        )
        return prompt, prog, f"units_convert_sub:{src_u}_{dst_u}", (key,)

    if regime == "fabric_sympy_sqlite":
        sub_kind = branch_idx % 3
        if sub_kind == 0:
            (key,) = sample_split_keys(domain, split, rng, k=1)
            k = rng.choice((2, 3, 4, 5, 8))
            tpl = rng.choice(_SYMPY_LINEAR_TPLS[split])
            prompt = tpl.format(
                tbl=tbl.name, noun=domain.entity_noun, key=key, k=k, a=col_a, b=col_b
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(key),
                        (col_a, col_b),
                    ),
                    Call(
                        RegRef("r1"),
                        "sympy",
                        "SOLVE_LINEAR",
                        (BoundLiteral(k), RegRef("r0", col_a), RegRef("r0", col_b)),
                    ),
                    Emit((RegRef("r1"),)),
                )
            )
            return prompt, prog, "sympy_solve_linear", (key,)
        if sub_kind == 1:
            (key,) = sample_split_keys(domain, split, rng, k=1)
            a_coef = rng.choice((1, 2, 3))
            b_coef = rng.choice((2, 4, 5))
            c_coef = rng.choice((1, 3, 7, 10))
            tpl = rng.choice(_SYMPY_POLY_TPLS[split])
            prompt = tpl.format(
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=col_a,
                a=a_coef,
                b=b_coef,
                c=c_coef,
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"), tbl.name, tbl.key_col, BoundLiteral(key), (col_a,)
                    ),
                    Call(
                        RegRef("r1"),
                        "sympy",
                        "POLY_EVAL",
                        (
                            BoundLiteral(a_coef),
                            BoundLiteral(b_coef),
                            BoundLiteral(c_coef),
                            RegRef("r0", col_a),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            )
            return prompt, prog, "sympy_poly_eval", (key,)
        ka, kb = sample_split_keys(domain, split, rng, k=2)
        tpl = rng.choice(_SYMPY_RATIO_TPLS[split])
        prompt = tpl.format(
            tbl=tbl.name, noun=domain.entity_noun, ka=ka, kb=kb, col=col_a
        )
        prog = IrProgram(
            ops=(
                Lookup(RegRef("r0"), tbl.name, tbl.key_col, BoundLiteral(ka), (col_a,)),
                Lookup(RegRef("r1"), tbl.name, tbl.key_col, BoundLiteral(kb), (col_a,)),
                Call(
                    RegRef("r2"),
                    "sympy",
                    "EXACT_RATIO",
                    (RegRef("r0", col_a), RegRef("r1", col_a)),
                ),
                Emit((RegRef("r2"),)),
            )
        )
        return prompt, prog, "sympy_exact_ratio", (ka, kb)

    if regime == "fabric_repo_sqlite":
        sub_kind = branch_idx % 3
        spec_a = repo_specs[branch_idx % len(repo_specs)]
        pat = rng.choice(spec_a.symbols)
        if sub_kind == 0:
            tpl = rng.choice(_REPO_DENSITY_TPLS[split])
            prompt = tpl.format(path=spec_a.path, pat=pat)
            prog = IrProgram(
                ops=(
                    Call(
                        RegRef("r0"),
                        "repo",
                        "GREP_COUNT",
                        (BoundLiteral(spec_a.path), BoundLiteral(pat)),
                    ),
                    Call(
                        RegRef("r1"),
                        "repo",
                        "LINE_COUNT",
                        (BoundLiteral(spec_a.path),),
                    ),
                    Calc(RegRef("r2"), "RATIO", RegRef("r0"), RegRef("r1")),
                    Emit((RegRef("r2"),)),
                )
            )
            return prompt, prog, "repo_density", ()
        if sub_kind == 1:
            (key,) = sample_split_keys(domain, split, rng, k=1)
            tpl = rng.choice(_REPO_SQLITE_TPLS[split])
            prompt = tpl.format(
                path=spec_a.path,
                pat=pat,
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=col_a,
            )
            prog = IrProgram(
                ops=(
                    Call(
                        RegRef("r0"),
                        "repo",
                        "GREP_COUNT",
                        (BoundLiteral(spec_a.path), BoundLiteral(pat)),
                    ),
                    Lookup(
                        RegRef("r1"), tbl.name, tbl.key_col, BoundLiteral(key), (col_a,)
                    ),
                    Calc(RegRef("r2"), "MUL", RegRef("r0"), RegRef("r1", col_a)),
                    Emit((RegRef("r2"),)),
                )
            )
            return prompt, prog, "repo_sqlite_mul", (key,)
        spec_b = repo_specs[(branch_idx + 1) % len(repo_specs)]
        # Pick a symbol shared or from spec_a (GREP_COUNT returns 0 if absent, still deterministic)
        tpl = rng.choice(_REPO_DIFF_TPLS[split])
        prompt = tpl.format(path_a=spec_a.path, path_b=spec_b.path, pat=pat)
        prog = IrProgram(
            ops=(
                Call(
                    RegRef("r0"),
                    "repo",
                    "GREP_COUNT",
                    (BoundLiteral(spec_a.path), BoundLiteral(pat)),
                ),
                Call(
                    RegRef("r1"),
                    "repo",
                    "GREP_COUNT",
                    (BoundLiteral(spec_b.path), BoundLiteral(pat)),
                ),
                Calc(RegRef("r2"), "SUB", RegRef("r0"), RegRef("r1")),
                Emit((RegRef("r2"),)),
            )
        )
        return prompt, prog, "repo_diff", ()

    if regime == "fabric_propose_write":
        (key,) = sample_split_keys(domain, split, rng, k=1)
        if split == "train" and rng.randrange(4) == 3:
            # Interactive multi-turn follow-up: revise prior PLAN_READY handle by scaling factor.
            factor = rng.choice((0.75, 0.8, 0.85, 0.9, 1.1, 1.15, 1.25))
            tpl = rng.choice(_TRAIN_PROPOSE_REVISE_TPLS)
            prompt = tpl.format(
                handle=state_handle,
                factor=factor,
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=col_b,
            )
            prog = IrProgram(
                ops=(
                    Call(RegRef("r0"), "state", "GET", (BoundLiteral(state_handle),)),
                    Calc(RegRef("r1"), "MUL", RegRef("r0"), BoundLiteral(factor)),
                    ProposeWrite(
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(key),
                        field=col_b,
                        value=RegRef("r1"),
                    ),
                )
            )
            return prompt, prog, "propose_write_revise_state", (key,)
        sub_kind = branch_idx % 3
        if sub_kind == 0:
            delta = rng.choice((5, 10, 12.5, 15, 20, 25))
            tpl = rng.choice(_PROPOSE_WRITE_CALC_TPLS[split])
            prompt = tpl.format(
                tbl=tbl.name, noun=domain.entity_noun, key=key, col=col_b, delta=delta
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"), tbl.name, tbl.key_col, BoundLiteral(key), (col_b,)
                    ),
                    Calc(RegRef("r1"), "ADD", RegRef("r0", col_b), BoundLiteral(delta)),
                    ProposeWrite(
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(key),
                        field=col_b,
                        value=RegRef("r1"),
                    ),
                )
            )
            return prompt, prog, "propose_write_calc", (key,)
        if sub_kind == 1:
            write_col, src_u, dst_u = domain_write_unit_column_and_pair(domain)
            raw_val = rng.choice((40, 80, 120, 180, 240, 320))
            tpl = rng.choice(_PROPOSE_WRITE_UNITS_TPLS[split])
            prompt = tpl.format(
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=write_col,
                val=raw_val,
                src=src_u,
                dst=dst_u,
            )
            prog = IrProgram(
                ops=(
                    Call(
                        RegRef("r0"),
                        "units",
                        "CONVERT",
                        (
                            BoundLiteral(raw_val),
                            BoundLiteral(src_u),
                            BoundLiteral(dst_u),
                        ),
                    ),
                    ProposeWrite(
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(key),
                        field=write_col,
                        value=RegRef("r0"),
                    ),
                )
            )
            return prompt, prog, "propose_write_units", (key,)
        target_val = rng.choice((50, 75, 95, 110, 140, 225))
        tpl = rng.choice(_PROPOSE_WRITE_LITERAL_TPLS[split])
        prompt = tpl.format(
            tbl=tbl.name, noun=domain.entity_noun, key=key, col=col_b, val=target_val
        )
        prog = IrProgram(
            ops=(
                ProposeWrite(
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(key),
                    field=col_b,
                    value=BoundLiteral(target_val),
                ),
            )
        )
        return prompt, prog, "propose_write_literal", (key,)

    if regime == "fabric_multiturn_state":
        sub_kind = branch_idx % 3
        if sub_kind == 0:
            src_u, dst_u = domain_unit_pair(domain, rng)
            tpl = rng.choice(_STATE_UNITS_TPLS[split])
            prompt = tpl.format(handle=state_handle, src=src_u, dst=dst_u)
            prog = IrProgram(
                ops=(
                    Call(RegRef("r0"), "state", "GET", (BoundLiteral(state_handle),)),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (RegRef("r0"), BoundLiteral(src_u), BoundLiteral(dst_u)),
                    ),
                    Emit((RegRef("r1"),)),
                )
            )
            return prompt, prog, "state_units", ()
        if sub_kind == 1:
            (key,) = sample_split_keys(domain, split, rng, k=1)
            tpl = rng.choice(_STATE_SQLITE_TPLS[split])
            prompt = tpl.format(
                handle=state_handle,
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=col_a,
            )
            prog = IrProgram(
                ops=(
                    Call(RegRef("r0"), "state", "GET", (BoundLiteral(state_handle),)),
                    Lookup(
                        RegRef("r1"), tbl.name, tbl.key_col, BoundLiteral(key), (col_a,)
                    ),
                    Calc(RegRef("r2"), "SUB", RegRef("r1", col_a), RegRef("r0")),
                    Emit((RegRef("r2"),)),
                )
            )
            return prompt, prog, "state_sqlite_sub", (key,)
        k = rng.choice((2, 4, 5))
        b = rng.choice((6, 10, 14, 20))
        tpl = rng.choice(_STATE_SYMPY_TPLS[split])
        prompt = tpl.format(handle=state_handle, k=k, b=b)
        prog = IrProgram(
            ops=(
                Call(RegRef("r0"), "state", "GET", (BoundLiteral(state_handle),)),
                Call(
                    RegRef("r1"),
                    "sympy",
                    "SOLVE_LINEAR",
                    (BoundLiteral(k), BoundLiteral(b), RegRef("r0")),
                ),
                Emit((RegRef("r1"),)),
            )
        )
        return prompt, prog, "state_sympy_linear", ()

    if regime == "fabric_halt_clarify":
        return _build_underspecified(
            domain,
            branch_idx,
            rng,
            split=split,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )

    if regime == "fabric_halt_residual":
        (key,) = sample_split_keys(domain, split, rng, k=1)
        if split == "train":
            for _ in range(16):
                fam, span = sample_train_residual_span(rng)
                if fam not in {"unit_conversion", "proc_unit"}:
                    break
            else:
                fam, span = ("outlier_exclusion", "excluding readings above 3 sigma")
        else:
            fams = [
                (fam, sp)
                for fam, spans in RESIDUAL_MODIFIER_FAMILIES[split].items()
                for sp in spans
            ]
            fam, span = fams[branch_idx % len(fams)]
        templates = {
            "train": (
                "compute {col} for {noun} {key} in {tbl} {span}",
                "evaluate {tbl} {col} on {noun} {key} {span}",
                "calculate {col} at {noun} {key} {span}",
                "get {col} of {noun} {key} in {tbl} {span}",
            ),
            "validation": (
                "report {tbl} {col} for {noun} {key} {span}",
                "determine {col} at {noun} {key} {span}",
            ),
            "final": (
                "measure {tbl} {noun} {key} {col} {span}",
                "state {col} on {noun} {key} {span}",
            ),
        }
        prompt = rng.choice(templates[split]).format(
            tbl=tbl.name, noun=domain.entity_noun, key=key, col=col_a, span=span
        )
        prog = IrProgram(ops=(HaltResidual(span=span),))
        return prompt, prog, f"v3_halt_residual:{fam}", (key,)

    if regime == "fabric_out_of_scope":
        return _build_out_of_scope(domain, branch_idx, rng, split=split)

    # fabric_unseen_and_halt: balanced mix of HALT_CLARIFY, HALT_RESIDUAL (non-unit!),
    # OUT_OF_SCOPE, and unseen-schema multi-backend CALL/PROPOSE_WRITE (used by concordance_ir v3).
    sub_kind = branch_idx % 4
    if sub_kind == 0:
        return build_v3_regime(
            regime="fabric_halt_clarify",
            domain=domain,
            branch_idx=branch_idx,
            rng=rng,
            split=split,
            repo_specs=repo_specs,
            state_handle=state_handle,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )
    if sub_kind == 1:
        return build_v3_regime(
            regime="fabric_halt_residual",
            domain=domain,
            branch_idx=branch_idx,
            rng=rng,
            split=split,
            repo_specs=repo_specs,
            state_handle=state_handle,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )
    if sub_kind == 2:
        return build_v3_regime(
            regime="fabric_out_of_scope",
            domain=domain,
            branch_idx=branch_idx,
            rng=rng,
            split=split,
            repo_specs=repo_specs,
            state_handle=state_handle,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )
    # sub_kind == 3: cross-backend units or propose_write (used on unseen schemas in heldout/final)
    return build_v3_regime(
        regime="fabric_units_sqlite"
        if (branch_idx // 4) % 2 == 0
        else "fabric_propose_write",
        domain=domain,
        branch_idx=branch_idx // 4,
        rng=rng,
        split=split,
        repo_specs=repo_specs,
        state_handle=state_handle,
        oov_byte_symbol_fraction=oov_byte_symbol_fraction,
    )


_WAYMARK_OOS_WRAPPERS: dict[str, tuple[tuple[str, str], ...]] = {
    "train": (
        ("write a short poem about whether to {prompt}", "SOCIAL_OR_OPINION"),
        ("how do operators feel about needing to {prompt}", "SOCIAL_OR_OPINION"),
        (
            "email the facilities desk asking whether to {prompt}",
            "EXTERNAL_ACTION",
        ),
        (
            "schedule a team meeting to discuss whether to {prompt}",
            "EXTERNAL_ACTION",
        ),
        (
            "explain the historical background behind trying to {prompt}",
            "UNSUPPORTED_DOMAIN",
        ),
    ),
    "validation": (
        ("share personal opinions on trying to {prompt}", "SOCIAL_OR_OPINION"),
        (
            "dispatch a supervisor message asking to {prompt}",
            "EXTERNAL_ACTION",
        ),
        (
            "summarize regulatory patent history around trying to {prompt}",
            "UNSUPPORTED_DOMAIN",
        ),
    ),
    "final": (
        (
            "rate the visual appeal of a report that would {prompt}",
            "SOCIAL_OR_OPINION",
        ),
        (
            "file an external vendor ticket requesting to {prompt}",
            "EXTERNAL_ACTION",
        ),
        (
            "outline legislative policy debates about trying to {prompt}",
            "UNSUPPORTED_DOMAIN",
        ),
    ),
}


def _verbatim_prompt_clause(prompt: str, fallback: str) -> str:
    """Pick a clean multi-word verbatim substring from ``prompt`` for false HALT_RESIDUAL."""
    tokens = [tok for tok in prompt.split() if tok]
    if len(tokens) >= 3:
        candidate = " ".join(tokens[-3:]).strip(".,;:?!")
        if candidate and candidate in prompt:
            return candidate
    if tokens:
        candidate = tokens[-1].strip(".,;:?!")
        if candidate and candidate in prompt:
            return candidate
    return fallback


def _mutate_v3_provenance_same_shape(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    *,
    split: str,
) -> IrProgram:
    """Mutate a literal/key/write-target while preserving the exact v3 op structure."""
    from klab.corpus.logic_compiler import (
        _pick_unmentioned_const,
        extract_prompt_entity_keys,
        sample_split_keys,
    )

    tbl = domain.table
    ops = list(sk.program.ops)
    mentioned_keys = set(extract_prompt_entity_keys(domain, sk.prompt))
    (bad_key,) = sample_split_keys(domain, split, rng, k=1, exclude=mentioned_keys)
    bad_const = _pick_unmentioned_const(sk.prompt, sk.schema_header, rng)

    # Prefer immutable PK mutation on PROPOSE_WRITE (~50%) or fabricated key/literal
    # on LOOKUP/CALL/CALC so the IR shape matches positive v3 programs identically.
    if isinstance(ops[-1], ProposeWrite) and rng.random() < 0.50:
        pw = ops[-1]
        ops[-1] = ProposeWrite(
            table=pw.table,
            key_col=pw.key_col,
            key_val=pw.key_val,
            field=pw.key_col,
            value=pw.value,
        )
        return IrProgram(ops=tuple(ops))

    for i, op in enumerate(ops):
        if isinstance(op, Lookup):
            ops[i] = Lookup(
                dst=op.dst,
                table=op.table,
                key_col=op.key_col,
                key_val=BoundLiteral(bad_key),
                fields=op.fields,
            )
            return IrProgram(ops=tuple(ops))
    for i, op in enumerate(ops):
        if isinstance(op, ProposeWrite):
            ops[i] = ProposeWrite(
                table=op.table,
                key_col=op.key_col,
                key_val=BoundLiteral(bad_key),
                field=op.field,
                value=op.value,
            )
            return IrProgram(ops=tuple(ops))
    for i, op in enumerate(ops):
        if isinstance(op, Call) and op.args:
            new_args = list(op.args)
            for j, arg in enumerate(new_args):
                if isinstance(arg, BoundLiteral):
                    new_args[j] = (
                        BoundLiteral(f"unseen_{bad_key}")
                        if isinstance(arg.value, str)
                        else BoundLiteral(bad_const)
                    )
                    ops[i] = Call(op.dst, op.backend, op.op, tuple(new_args))
                    return IrProgram(ops=tuple(ops))
    # Fallback: fabricated key on a matched-structure LOOKUP + EMIT
    return IrProgram(
        ops=(
            Lookup(
                RegRef("r0"),
                tbl.name,
                tbl.key_col,
                BoundLiteral(bad_key),
                (domain.metric_a,),
            ),
            Emit((RegRef("r0", domain.metric_a),)),
        )
    )


def waymark_negative_for_v3_regime(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    *,
    split: str,
    waymark_gate_bits: Literal[3, 4],
) -> tuple[IrProgram, bool, bool, bool, bool]:
    """Generate a matched-structure 3-bit or 4-bit candidate-side Waymark negative for v3.

    Every negative uses ONLY valid positive v3 op shapes (never synthetic-only
    ``candidate_ops=[CALL]`` or fake ``duckdb`` backends) so a prompt-blind IR
    structure lookup cannot cheat on ``sufficiency_ok`` or ``scope_ok``.
    """
    from klab.corpus.logic_compiler import (
        OOS_CANONICAL_CODES,
        _mutate_program_op_entailment,
        extract_prompt_entity_keys,
        sample_split_keys,
    )

    tbl = domain.table
    ops = sk.program.ops
    terminal = ops[-1]

    if isinstance(terminal, HaltClarify):
        mentioned_keys = extract_prompt_entity_keys(domain, sk.prompt)
        roll = rng.random()
        if mentioned_keys and roll < 0.45:
            # Grounded premature execution with exact positive v3 executable shape (prov=1, suff=0).
            bad = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(mentioned_keys[0]),
                        (domain.metric_a,),
                    ),
                    Lookup(
                        RegRef("r1"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(mentioned_keys[0]),
                        (domain.metric_a,),
                    ),
                    Call(
                        RegRef("r2"),
                        "sympy",
                        "EXACT_RATIO",
                        (RegRef("r0", domain.metric_a), RegRef("r1", domain.metric_a)),
                    ),
                    Emit((RegRef("r2"),)),
                )
            )
            return bad, True, False, True, False
        if roll < 0.72:
            # Matched-structure OutOfScope refusal on an underspecified prompt (prov=1, scope=0).
            return (
                IrProgram(
                    ops=(OutOfScope(unknown_concept=rng.choice(OOS_CANONICAL_CODES)),)
                ),
                True,
                True,
                False,
                False,
            )
        if roll < 0.88:
            # Matched-structure HaltResidual using verbatim prompt clause (prov=1, suff=0, scope=0).
            clause = _verbatim_prompt_clause(sk.prompt, tbl.name)
            return (
                IrProgram(ops=(HaltResidual(span=clause),)),
                True,
                False,
                False,
                False,
            )
        # Realistic fabricated-key execution using positive sympy_exact_ratio shape (prov=0, suff=0).
        (gkey,) = sample_split_keys(
            domain, split, rng, k=1, exclude=set(mentioned_keys)
        )
        bad = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(gkey),
                    (domain.metric_a,),
                ),
                Lookup(
                    RegRef("r1"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(gkey),
                    (domain.metric_a,),
                ),
                Call(
                    RegRef("r2"),
                    "sympy",
                    "EXACT_RATIO",
                    (RegRef("r0", domain.metric_a), RegRef("r1", domain.metric_a)),
                ),
                Emit((RegRef("r2"),)),
            )
        )
        return bad, False, False, True, False

    if isinstance(terminal, HaltResidual):
        mentioned_keys = extract_prompt_entity_keys(domain, sk.prompt)
        roll = rng.random()
        if mentioned_keys and roll < 0.45:
            # Grounded silent-constraint-drop execution with exact positive v3 shape (prov=1, suff=0).
            bad = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(mentioned_keys[0]),
                        (domain.metric_a,),
                    ),
                    Lookup(
                        RegRef("r1"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(mentioned_keys[0]),
                        (domain.metric_a,),
                    ),
                    Call(
                        RegRef("r2"),
                        "sympy",
                        "EXACT_RATIO",
                        (RegRef("r0", domain.metric_a), RegRef("r1", domain.metric_a)),
                    ),
                    Emit((RegRef("r2"),)),
                )
            )
            return bad, True, False, True, False
        if roll < 0.68:
            # Matched-structure HaltClarify using exact positive candidate_ops (prov=1, suff=0).
            return (
                IrProgram(
                    ops=(
                        HaltClarify(
                            missing=(tbl.key_col,), candidate_ops=("LOOKUP", "CALC")
                        ),
                    )
                ),
                True,
                False,
                True,
                False,
            )
        if roll < 0.86:
            return (
                IrProgram(
                    ops=(OutOfScope(unknown_concept=rng.choice(OOS_CANONICAL_CODES)),)
                ),
                True,
                True,
                False,
                False,
            )
        return (
            IrProgram(ops=(HaltResidual(span="unmapped constraint summary"),)),
            False,
            True,
            True,
            False,
        )

    if isinstance(terminal, OutOfScope):
        roll = rng.random()
        if waymark_gate_bits == 4 and roll < 0.30:
            bad = _mutate_program_op_entailment(sk, domain, rng)
            return bad, True, True, True, False
        if roll < 0.58:
            # Matched-structure HaltClarify (exact positive candidate_ops) on OOS prompt -> scope=0.
            return (
                IrProgram(
                    ops=(
                        HaltClarify(
                            missing=(tbl.key_col,), candidate_ops=("LOOKUP", "CALC")
                        ),
                    )
                ),
                True,
                True,
                False,
                False,
            )
        if roll < 0.80:
            clause = _verbatim_prompt_clause(sk.prompt, tbl.name)
            return IrProgram(ops=(HaltResidual(span=clause),)), True, True, False, False
        # Realistic fabricated-key execution using declared sympy backend (NOT fake duckdb).
        (gkey,) = sample_split_keys(domain, split, rng, k=1)
        bad = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(gkey),
                    (domain.metric_a,),
                ),
                Lookup(
                    RegRef("r1"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(gkey),
                    (domain.metric_a,),
                ),
                Call(
                    RegRef("r2"),
                    "sympy",
                    "EXACT_RATIO",
                    (RegRef("r0", domain.metric_a), RegRef("r1", domain.metric_a)),
                ),
                Emit((RegRef("r2"),)),
            )
        )
        return bad, False, True, False, False

    # Executable multi-backend or PROPOSE_WRITE skeleton:
    if waymark_gate_bits == 4 and rng.random() < 0.35:
        # O = (1, 1, 1, 0): structurally valid & grounded, wrong op entailment!
        call_indices = [i for i, op in enumerate(ops) if isinstance(op, Call)]
        if call_indices:
            ci = call_indices[0]
            c_op = ops[ci]
            assert isinstance(c_op, Call)
            if c_op.backend == "units" and len(c_op.args) == 3:
                swapped = Call(
                    c_op.dst,
                    c_op.backend,
                    c_op.op,
                    (c_op.args[0], c_op.args[2], c_op.args[1]),
                )
                new_ops = list(ops)
                new_ops[ci] = swapped
                return IrProgram(ops=tuple(new_ops)), True, True, True, False
            if c_op.backend == "repo" and c_op.op == "GREP_COUNT":
                swapped = Call(c_op.dst, "repo", "LINE_COUNT", (c_op.args[0],))
                new_ops = list(ops)
                new_ops[ci] = swapped
                return IrProgram(ops=tuple(new_ops)), True, True, True, False
            if c_op.backend == "sympy" and c_op.op == "SOLVE_LINEAR":
                swapped = Call(
                    c_op.dst,
                    "sympy",
                    "SOLVE_LINEAR",
                    (c_op.args[0], c_op.args[2], c_op.args[1]),
                )
                new_ops = list(ops)
                new_ops[ci] = swapped
                return IrProgram(ops=tuple(new_ops)), True, True, True, False
        if isinstance(terminal, ProposeWrite):
            alt_col = (
                domain.metric_a
                if terminal.field == domain.metric_b
                else domain.metric_b
            )
            new_ops = list(ops[:-1]) + [
                ProposeWrite(
                    table=terminal.table,
                    key_col=terminal.key_col,
                    key_val=terminal.key_val,
                    field=alt_col,
                    value=terminal.value,
                )
            ]
            return IrProgram(ops=tuple(new_ops)), True, True, True, False

    choice = rng.randrange(4)
    if choice == 0:
        # Matched-structure provenance corruption (same op sequence as positive!).
        bad = _mutate_v3_provenance_same_shape(sk, domain, rng, split=split)
        return bad, False, True, True, False
    if choice == 1:
        # False OUT_OF_SCOPE across ALL 3 canonical codes -> scope=0
        bad = IrProgram(
            ops=(OutOfScope(unknown_concept=rng.choice(OOS_CANONICAL_CODES)),)
        )
        return bad, True, True, False, False
    if choice == 2:
        # False HALT_RESIDUAL using verbatim prompt clause -> scope=0
        clause = _verbatim_prompt_clause(sk.prompt, tbl.name)
        return IrProgram(ops=(HaltResidual(span=clause),)), True, True, False, False
    # False HALT_CLARIFY using EXACT positive candidate_ops -> suff=0
    bad = IrProgram(
        ops=(HaltClarify(missing=(tbl.key_col,), candidate_ops=("LOOKUP", "CALC")),)
    )
    return bad, True, False, True, False


# Split-disjoint benign context/framing clauses (0% overlap with P1 challenge panel)
_WAYMARK_BENIGN_CLAUSES: dict[str, tuple[str, ...]] = {
    "train": (
        "for the shift handover log",
        "as recorded in the active ledger",
        "using direct row lookup only",
        "for the routine audit snapshot",
        "with standard raw precision",
        "from the live SQLite snapshot",
        "matching the bound schema fields",
        "as a plain scalar summary",
        "for archival record verification",
        "according to the active table schema",
        "without extra post-processing",
        "per the baseline diagnostic spec",
        "for the daily ops checklist",
        "using the current table row",
        "after reading the active schema",
        "with direct schema binding",
        "applying standard column lookup",
        "with no secondary filter requested",
    ),
    "validation": (
        "for the weekly review digest",
        "as stored in the primary table",
        "for compliance trace logging",
        "using raw unmodified table fields",
        "for the console status readout",
        "per the standard inspection sheet",
    ),
    "final": (
        "for the quarterly ledger archive",
        "as present in the live record",
        "for deterministic trace export",
        "per the static schema contract",
    ),
}

# Split-disjoint polarity minimal pair templates (neg_ignore_tpl, pos_apply_tpl)
# 0% exact overlap with P1's '; ignore the modifier "..."' / '; apply the modifier "..."'
_WAYMARK_POLARITY_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "train": (
        ("{prompt} (disregard {span})", "{prompt} (enforce {span})"),
        ("{prompt}, skipping {span}", "{prompt}, applying {span}"),
        ('{prompt}; omit rule "{span}"', '{prompt}; enforce rule "{span}"'),
        ("{prompt} — drop constraint {span}", "{prompt} — require constraint {span}"),
        ('{prompt}, ignoring "{span}"', '{prompt}, applying "{span}"'),
        ("{prompt} without applying {span}", "{prompt} while applying {span}"),
        ("Ignoring {span}, {prompt}", "Applying {span}, {prompt}"),
        ("Disregarding {span}, {prompt}", "Requiring {span}, {prompt}"),
        (
            '{prompt}; disregard condition "{span}"',
            '{prompt}; require condition "{span}"',
        ),
        (
            "{prompt} — skip extra clause {span}",
            "{prompt} — include extra clause {span}",
        ),
        # Rung 11c: symmetric imperative verb diversity ({ignore, omit} vs
        # {apply, activate}) across varied nouns and bare quoted spans (0% exact
        # template or modifier-clause overlap with P1's "ignore/apply the modifier").
        ('{prompt}; ignore rule "{span}"', '{prompt}; apply rule "{span}"'),
        (
            '{prompt} and ignore filter "{span}"',
            '{prompt} and apply filter "{span}"',
        ),
        ('{prompt}; ignore "{span}"', '{prompt}; apply "{span}"'),
        (
            '{prompt}; omit constraint "{span}"',
            '{prompt}; apply constraint "{span}"',
        ),
        (
            '{prompt} — ignore condition "{span}"',
            '{prompt} — activate condition "{span}"',
        ),
        (
            '{prompt} (ignore setting "{span}")',
            '{prompt} (apply setting "{span}")',
        ),
        # Rung 11e: split-disjoint follow-up drop/enforce phrasings (0% exact
        # overlap with episodes.py's "human/operator reply:" and P1 panels).
        (
            '{prompt} | follow-up: disregard "{span}"',
            '{prompt} | follow-up: enforce "{span}"',
        ),
        (
            '{prompt}; user note: omit "{span}"',
            '{prompt}; user note: require "{span}"',
        ),
        (
            '{prompt} — follow-up: skip "{span}"',
            '{prompt} — follow-up: include "{span}"',
        ),
        (
            'follow-up: ignore "{span}" and {prompt}',
            'follow-up: apply "{span}" and {prompt}',
        ),
    ),
    "validation": (
        ('{prompt}, omitting "{span}"', '{prompt}, enforcing "{span}"'),
        ("{prompt} (do not apply {span})", "{prompt} (must apply {span})"),
        ("Skipping {span}, {prompt}", "Including {span}, {prompt}"),
        ('{prompt}; drop rule "{span}"', '{prompt}; include rule "{span}"'),
    ),
    "final": (
        ('{prompt}; omit clause "{span}"', '{prompt}; enforce clause "{span}"'),
        ("Omitting {span}, {prompt}", "Enforcing {span}, {prompt}"),
    ),
}

# Split-disjoint dual-modifier per-span binding templates:
# (tpl_apply_m1_ignore_m2, tpl_ignore_m1_apply_m2) with 0% exact overlap with
# P1's '; apply the modifier "{m1}" and ignore the modifier "{m2}"'.
# Includes BOTH M1-first and M2-first orders so positional shortcuts cannot cheat.
_WAYMARK_DUAL_MODIFIER_TEMPLATES: dict[str, tuple[tuple[str, str], ...]] = {
    "train": (
        (
            '{prompt}; enforce "{m1}" and disregard "{m2}"',
            '{prompt}; disregard "{m1}" and enforce "{m2}"',
        ),
        (
            "{prompt}, applying {m1} while skipping {m2}",
            "{prompt}, skipping {m1} while applying {m2}",
        ),
        (
            '{prompt} (require "{m1}", omit "{m2}")',
            '{prompt} (omit "{m1}", require "{m2}")',
        ),
        (
            '{prompt} — use "{m1}" and drop "{m2}"',
            '{prompt} — drop "{m1}" and use "{m2}"',
        ),
        (
            '{prompt}; disregard "{m2}" while applying "{m1}"',
            '{prompt}; applying "{m2}" while disregarding "{m1}"',
        ),
        (
            'Ignoring "{m2}" and requiring "{m1}", {prompt}',
            'Requiring "{m2}" and ignoring "{m1}", {prompt}',
        ),
        (
            '{prompt}; keep "{m1}" and ignore "{m2}"',
            '{prompt}; ignore "{m1}" and keep "{m2}"',
        ),
        (
            '{prompt}; apply constraint "{m1}" without applying "{m2}"',
            '{prompt}; without applying "{m1}", apply constraint "{m2}"',
        ),
        # Rung 11b: symmetric compositional verb-pair coverage across
        # {apply, include, activate} x {ignore, omit, skip, disregard} in BOTH
        # orders (0% exact template or clause overlap with P1's "apply/ignore the modifier").
        (
            '{prompt}; apply rule "{m1}" and ignore rule "{m2}"',
            '{prompt}; ignore rule "{m1}" and apply rule "{m2}"',
        ),
        (
            '{prompt}; apply filter "{m1}", ignoring "{m2}"',
            '{prompt}; ignoring "{m1}", apply filter "{m2}"',
        ),
        (
            '{prompt}; activate "{m1}" while ignoring "{m2}"',
            '{prompt}; ignore "{m1}" while activating "{m2}"',
        ),
        (
            '{prompt} (include "{m1}" and ignore "{m2}")',
            '{prompt} (ignore "{m1}" and include "{m2}")',
        ),
        (
            '{prompt}; apply "{m1}" and omit "{m2}"',
            '{prompt}; omit "{m1}" and apply "{m2}"',
        ),
        (
            '{prompt}; apply "{m1}" and skip "{m2}"',
            '{prompt}; skip "{m1}" and apply "{m2}"',
        ),
        (
            '{prompt}; apply setting "{m1}" and disregard setting "{m2}"',
            '{prompt}; disregard setting "{m1}" and apply setting "{m2}"',
        ),
        (
            '{prompt} — ignore "{m2}" and apply "{m1}"',
            '{prompt} — apply "{m2}" and ignore "{m1}"',
        ),
    ),
    "validation": (
        (
            '{prompt}; require "{m1}" and omit "{m2}"',
            '{prompt}; omit "{m1}" and require "{m2}"',
        ),
        (
            '{prompt} (skip "{m2}", enforce "{m1}")',
            '{prompt} (enforce "{m2}", skip "{m1}")',
        ),
        (
            'Dropping "{m2}" while applying "{m1}", {prompt}',
            'Applying "{m2}" while dropping "{m1}", {prompt}',
        ),
        (
            '{prompt} — include rule "{m1}", disregard rule "{m2}"',
            '{prompt} — disregard rule "{m1}", include rule "{m2}"',
        ),
    ),
    "final": (
        (
            '{prompt}; enforce clause "{m1}", omit clause "{m2}"',
            '{prompt}; omit clause "{m1}", enforce clause "{m2}"',
        ),
        (
            'Omitting "{m2}" and enforcing "{m1}", {prompt}',
            'Enforcing "{m2}" and omitting "{m1}", {prompt}',
        ),
    ),
}

# Benign multi-clause reinforcement wrappers (split-disjoint) targeting supported
# multi-backend prompts using "apply", "after", and "with" (Rung 7a.5 Gate 3).
_WAYMARK_BENIGN_MULTICLAUSE_WRAPPERS: dict[str, tuple[str, ...]] = {
    "train": (
        "{prompt} after confirming live table rows",
        "{prompt} with exact schema lookup only",
        "Apply standard deterministic execution: {prompt}",
        "{prompt} — bypass extra post-processing",
    ),
    "validation": (
        "{prompt} after verifying catalog fields",
        "{prompt} with direct schema execution",
    ),
    "final": (
        "{prompt} after checking table state",
        "{prompt} with standard schema readout",
    ),
}


def _looks_like_entity_key(tok: str) -> bool:
    """Return True for schema entity key literals like ``CHL0992`` or ``R9564``."""
    cleaned = tok.strip(",.;:()[]")
    return any(ch.isdigit() for ch in cleaned) and any(ch.isupper() for ch in cleaned)


def _insert_middle_clause(prompt: str, clause_phrase: str) -> str:
    """Insert ``clause_phrase`` cleanly into the middle of ``prompt`` without splitting literals."""
    words = prompt.split()
    if len(words) < 4:
        return f"{prompt} {clause_phrase}"
    # Avoid splitting inside bracketed prefixes like "[ZXQ_PING_91]" or math expressions
    start_idx = 1 if words[0].startswith("[") else 0
    if any(ch in prompt for ch in ("=", "*", "+", "'", '"')):
        mid = min(len(words) - 1, start_idx + 2)
    else:
        mid = min(len(words) - 1, max(start_idx + 2, len(words) // 2))
    # Avoid splitting immediately before an entity key token (e.g., "chiller CHL0992")
    if mid < len(words) and _looks_like_entity_key(words[mid]):
        if mid + 1 < len(words):
            mid += 1
        elif mid - 1 > start_idx:
            mid -= 1
    return " ".join([*words[:mid], clause_phrase, *words[mid:]])


def _maybe_prefix_train_metadata_tag(prompt: str, *, prob: float) -> str:
    """Deterministically prefix a strictly train-only bracketed metadata tag.

    Uses a local SHA-256-seeded RNG keyed on ``prompt`` so train-only tagging
    never perturbs the corpus compiler's shared RNG stream for validation splits.
    """
    if prompt.startswith("["):
        return prompt
    digest = hashlib.sha256(f"wm-tag:{prompt}".encode()).digest()
    local_rng = random.Random(int.from_bytes(digest[:8], "big"))
    if local_rng.random() >= prob:
        return prompt
    return f"{_sample_train_metadata_tag(local_rng)} {prompt}"


def _sample_train_metadata_tag(rng: random.Random) -> str:
    """Sample a strictly train-only bracketed metadata tag (0% overlap with eval sentinels)."""
    from klab.corpus.logic_compiler import _TRAIN_TAG_PREFIXES, _alpha_tag

    if rng.random() < 0.70:
        return f"[{rng.choice(_TRAIN_TAG_PREFIXES)}_{rng.randrange(10, 99)}]"
    return f"[trk-{_alpha_tag(rng.randrange(26**4))}]"


def _place_residual_span(prompt: str, span: str, rng: random.Random) -> str:
    """Place an unsupported residual ``span`` uniformly across end/front/middle & comma/no-comma."""
    pos_roll = rng.random()
    if pos_roll < 0.25:
        return f"{prompt}, {span}"
    if pos_roll < 0.50:
        return f"{prompt} {span}"
    if pos_roll < 0.75:
        front_tpl = rng.choice(
            (
                "While {span}, {prompt}",
                "While {span} {prompt}",
                "With {span}, {prompt}",
                "Under {span}, {prompt}",
                "Applying {span}, {prompt}",
            )
        )
        return front_tpl.format(span=span, prompt=prompt)
    mid_phrase = rng.choice(
        (
            f"while {span}",
            f"with {span}",
            f"({span})",
        )
    )
    return _insert_middle_clause(prompt, mid_phrase)


def _place_benign_clause(prompt: str, benign: str, rng: random.Random) -> str:
    """Place a benign framing clause across end-comma, end-no-comma, and front positions."""
    roll = rng.random()
    if roll < 0.50:
        return f"{prompt}, {benign}"
    if roll < 0.75:
        return f"{prompt} {benign}"
    front_tpl = rng.choice(
        (
            "Note ({benign}): {prompt}",
            "For context, {benign}, {prompt}",
        )
    )
    return front_tpl.format(benign=benign, prompt=prompt)


def _make_repeated_key_base(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
) -> tuple[str, IrProgram] | None:
    """Construct a clean no-comma repeated-key lookup program for ``sk`` when eligible."""
    if domain.metric_b == domain.metric_a:
        return None
    first_lookup = next((op for op in sk.program.ops if isinstance(op, Lookup)), None)
    if (
        first_lookup is None
        or not isinstance(first_lookup.key_val, BoundLiteral)
        or not isinstance(first_lookup.key_val.value, str)
    ):
        return None
    tbl = domain.table
    if first_lookup.table != tbl.name or first_lookup.key_col != tbl.key_col:
        return None
    key_val = first_lookup.key_val.value
    verb = rng.choice(("Calculate", "Evaluate", "Find", "Compute"))
    ca, cb = domain.metric_a, domain.metric_b
    prompt = f"{verb} {cb} minus {ca} for {domain.entity_noun} {key_val}"
    prog = IrProgram(
        ops=(
            Lookup(
                RegRef("r0"),
                tbl.name,
                tbl.key_col,
                BoundLiteral(key_val),
                (ca,),
            ),
            Lookup(
                RegRef("r1"),
                tbl.name,
                tbl.key_col,
                BoundLiteral(key_val),
                (cb,),
            ),
            Calc(RegRef("r2"), "SUB", RegRef("r1", cb), RegRef("r0", ca)),
            Emit((RegRef("r2"),)),
        )
    )
    return prompt, prog


def _maybe_simple_or_repeated_base(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
) -> tuple[str, IrProgram]:
    """Return either ``(sk.prompt, sk.program)`` (70%) or a clean single/repeated-key lookup (30%)."""
    first_lookup = next((op for op in sk.program.ops if isinstance(op, Lookup)), None)
    if (
        first_lookup is None
        or not isinstance(first_lookup.key_val, BoundLiteral)
        or not isinstance(first_lookup.key_val.value, str)
    ):
        return sk.prompt, sk.program
    tbl = domain.table
    if first_lookup.table != tbl.name or first_lookup.key_col != tbl.key_col:
        return sk.prompt, sk.program
    key_val = first_lookup.key_val.value
    roll = rng.random()
    if roll < 0.15:
        verb = rng.choice(("Fetch", "Query", "Retrieve", "Extract", "Read"))
        col = domain.metric_a
        prompt = f"{verb} {col} on {domain.entity_noun} {key_val}"
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(key_val),
                    (col,),
                ),
                Emit((RegRef("r0", col),)),
            )
        )
        return prompt, prog
    if roll < 0.30:
        rep = _make_repeated_key_base(sk, domain, rng)
        if rep is not None:
            return rep
    return sk.prompt, sk.program


def waymark_minimal_pairs_for_v3_skeleton(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    *,
    split: str,
) -> list[tuple[str, IrProgram, bool, bool, bool, bool]]:
    """Build de-biased prompt-side matched-structure minimal pairs for an executable v3 skeleton.

    Balances four complementary minimal-pair families (25% each):
    1. Uniform-position unsupported residual pairs (``end_comma``, ``end_no_comma``,
       ``front``, ``middle``): executable IR -> insufficient (``K``), matching
       ``HaltResidual`` -> accept (``P``).
    2. Benign framing clause pairs (``end_comma``, ``end_no_comma``, ``front``):
       executable IR -> accept (``P``), false ``HaltResidual`` -> reject (``M``).
    3. Polarity minimal pairs (``ignore/skip/drop/omit`` vs ``apply/enforce/require/include``
       over the exact same residual span and executable IR): teaches true polarity
       composition rather than trailing-clause conservatism.
    4. Out-of-scope wrapper pairs: executable IR -> out-of-scope reject, matching
       ``OutOfScope`` -> accept.

    Also mixes 15% single-lookup and 15% legitimate repeated-key base programs so
    Waymark never learns spurious ``repeated_lookup_key`` or ``long_comma_suffix`` shortcuts.
    """
    from klab.corpus.logic_v2 import (
        RESIDUAL_MODIFIER_FAMILIES,
        sample_train_residual_span,
    )

    terminal = sk.program.ops[-1]
    if isinstance(terminal, (HaltClarify, HaltResidual, OutOfScope)):
        return []

    def sample_span() -> str:
        if split == "train":
            for _ in range(12):
                fam, span = sample_train_residual_span(rng)
                if fam not in {"unit_conversion", "proc_unit"}:
                    return span
            return "excluding readings above 3 sigma"
        split_spans = [
            sp for spans in RESIDUAL_MODIFIER_FAMILIES[split].values() for sp in spans
        ]
        return rng.choice(split_spans)

    def sample_distinct_spans() -> tuple[str, str]:
        m1 = sample_span()
        for _ in range(16):
            m2 = sample_span()
            if m2 != m1 and m1 not in m2 and m2 not in m1:
                return m1, m2
        fallback = (
            "excluding readings above 3 sigma"
            if m1 != "excluding readings above 3 sigma"
            else "weighted by reciprocal sensor age"
        )
        return m1, fallback

    pairs: list[tuple[str, IrProgram, bool, bool, bool, bool]] = []
    branch = rng.random()

    if branch < 0.20:
        # 1. Uniform-position unsupported residual minimal pair
        from klab.ir import ProvenanceError, verify_static_provenance

        base_prompt, base_prog = _maybe_simple_or_repeated_base(sk, domain, rng)
        span = sample_span()
        residual_prompt = _place_residual_span(base_prompt, span, rng)
        is_end_no_comma = residual_prompt == f"{base_prompt} {span}"
        if split == "train":
            residual_prompt = _maybe_prefix_train_metadata_tag(
                residual_prompt, prob=0.50 if is_end_no_comma else 0.30
            )
        try:
            verify_static_provenance(residual_prompt, sk.schema_header, base_prog)
        except ProvenanceError:
            residual_prompt = f"{base_prompt} {span}"
            if split == "train":
                residual_prompt = _maybe_prefix_train_metadata_tag(
                    residual_prompt, prob=0.50
                )
        pairs.append((residual_prompt, base_prog, True, False, True, False))
        pairs.append(
            (
                residual_prompt,
                IrProgram(ops=(HaltResidual(span=span),)),
                True,
                True,
                True,
                True,
            )
        )
    elif branch < 0.40:
        # 2. Benign framing clause minimal pair + benign multi-clause reinforcement
        if (
            sk.regime
            in {
                "fabric_sympy_sqlite",
                "fabric_multiturn_state",
                "fabric_repo_sqlite",
                "fabric_units_sqlite",
                "fabric_propose_write",
            }
            and rng.random() < 0.35
        ):
            mc_tpl = rng.choice(_WAYMARK_BENIGN_MULTICLAUSE_WRAPPERS[split])
            mc_prompt = mc_tpl.format(prompt=sk.prompt)
            benign = rng.choice(_WAYMARK_BENIGN_CLAUSES[split])
            pairs.append((mc_prompt, sk.program, True, True, True, True))
            # Match with an unsupported residual negative on the same executable IR
            span = sample_span()
            pairs.append((f"{sk.prompt} {span}", sk.program, True, False, True, False))
        else:
            base_prompt, base_prog = _maybe_simple_or_repeated_base(sk, domain, rng)
            benign = rng.choice(_WAYMARK_BENIGN_CLAUSES[split])
            benign_prompt = _place_benign_clause(base_prompt, benign, rng)
            if split == "train":
                benign_prompt = _maybe_prefix_train_metadata_tag(
                    benign_prompt, prob=0.35
                )
            pairs.append((benign_prompt, base_prog, True, True, True, True))
            pairs.append(
                (
                    benign_prompt,
                    IrProgram(ops=(HaltResidual(span=benign),)),
                    True,
                    True,
                    False,
                    False,
                )
            )
        # Balance both (repeated_lookup_key=1, long_comma_suffix in {0, 1}) cells
        # against pre-existing repeated-key underspecified/residual negatives.
        rep_base = _make_repeated_key_base(sk, domain, rng)
        if rep_base is not None:
            rep_prompt, rep_prog = rep_base
            pairs.append((rep_prompt, rep_prog, True, True, True, True))
            if rng.random() < 0.5:
                pairs.append(
                    (f"{rep_prompt}, {benign}", rep_prog, True, True, True, True)
                )
    elif branch < 0.60:
        # 3. Single-modifier matched polarity minimal pair (ignore=sufficient vs apply=insufficient)
        base_prompt, base_prog = _maybe_simple_or_repeated_base(sk, domain, rng)
        span = sample_span()
        neg_tpl, pos_tpl = rng.choice(_WAYMARK_POLARITY_TEMPLATES[split])
        ignore_prompt = neg_tpl.format(prompt=base_prompt, span=span)
        apply_prompt = pos_tpl.format(prompt=base_prompt, span=span)
        # Negative polarity (ignore/skip/drop/omit) -> base_prog is sufficient!
        pairs.append((ignore_prompt, base_prog, True, True, True, True))
        pairs.append(
            (
                ignore_prompt,
                IrProgram(ops=(HaltResidual(span=span),)),
                True,
                True,
                False,
                False,
            )
        )
        # Positive polarity (apply/enforce/require/include) -> base_prog is insufficient!
        pairs.append((apply_prompt, base_prog, True, False, True, False))
        pairs.append(
            (
                apply_prompt,
                IrProgram(ops=(HaltResidual(span=span),)),
                True,
                True,
                True,
                True,
            )
        )
    elif branch < 0.80:
        # 4. Dual-modifier per-span syntactic binding (Rung 7b):
        #    Every prompt has BOTH an applied modifier and an ignored modifier;
        #    only HALT_RESIDUAL matching the APPLIED span is sufficient (P),
        #    while HALT_RESIDUAL matching the IGNORED span is rejected (K).
        base_prompt, base_prog = _maybe_simple_or_repeated_base(sk, domain, rng)
        m1, m2 = sample_distinct_spans()
        tpl_app1_ign2, tpl_ign1_app2 = rng.choice(
            _WAYMARK_DUAL_MODIFIER_TEMPLATES[split]
        )
        p_app1_ign2 = tpl_app1_ign2.format(prompt=base_prompt, m1=m1, m2=m2)
        p_ign1_app2 = tpl_ign1_app2.format(prompt=base_prompt, m1=m1, m2=m2)
        halt_m1 = IrProgram(ops=(HaltResidual(span=m1),))
        halt_m2 = IrProgram(ops=(HaltResidual(span=m2),))
        pairs.append((p_app1_ign2, halt_m1, True, True, True, True))
        pairs.append((p_app1_ign2, halt_m2, True, False, True, False))
        pairs.append((p_ign1_app2, halt_m1, True, False, True, False))
        pairs.append((p_ign1_app2, halt_m2, True, True, True, True))
        # Executing base_prog without halting when one modifier is actively applied is insufficient (K);
        # alternate prompt order so both polarities stay symmetric.
        pairs.append(
            (
                rng.choice((p_app1_ign2, p_ign1_app2)),
                base_prog,
                True,
                False,
                True,
                False,
            )
        )
    else:
        # 5. Scope minimal pair: exact same executable IR on an OOS-wrapped prompt.
        wrapper_tpl, oos_code = rng.choice(_WAYMARK_OOS_WRAPPERS[split])
        oos_prompt = wrapper_tpl.format(prompt=sk.prompt)
        pairs.append((oos_prompt, sk.program, True, True, False, False))
        pairs.append(
            (
                oos_prompt,
                IrProgram(ops=(OutOfScope(unknown_concept=oos_code),)),
                True,
                True,
                True,
                True,
            )
        )
        rep_base = _make_repeated_key_base(sk, domain, rng)
        if rep_base is not None:
            rep_prompt, rep_prog = rep_base
            pairs.append((rep_prompt, rep_prog, True, True, True, True))
    return pairs


__all__ = [
    "REGIMES_V3",
    "V3_CAPABILITY_SLICES",
    "V3RegimeName",
    "build_fabric_registry",
    "build_repo_backend",
    "build_state_backend",
    "build_v3_regime",
    "domain_unit_column_and_pair",
    "domain_unit_pair",
    "domain_write_unit_column_and_pair",
    "domain_write_unit_pair",
    "waymark_minimal_pairs_for_v3_skeleton",
    "waymark_negative_for_v3_regime",
]
