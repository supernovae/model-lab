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


# --- Physical Unit Pairs per Schema Domain ----------------------------------
# (src_unit_of_metric_a, tuple_of_compatible_dst_units)

_DOMAIN_UNITS: dict[str, tuple[str, tuple[str, ...]]] = {
    # v1/v2 train domains (10)
    "thermal_telemetry": ("degC", ("degK", "degF")),
    "power_budgets": ("W", ("kW", "hp")),
    "inventory_units": ("kg", ("lb", "g")),
    "optical_calibration": ("ms", ("s", "us")),
    "hvac_chillers": ("degC", ("degK", "degF")),
    "rf_transceivers": ("mW", ("W", "kW")),
    "solar_arrays": ("kW", ("W", "hp")),
    "battery_packs": ("kWh", ("MJ", "Wh")),
    "cnc_spindles": ("mm", ("cm", "in")),
    "water_pumps": ("bar", ("kPa", "psi")),
    # v2 validation unseen domains (3)
    "turbine_telemetry": ("degK", ("degC", "degF")),
    "maritime_freight": ("m", ("ft", "cm")),
    "cryo_storage": ("lph", ("lpm", "gpm")),
    # v2 final unseen domains (3)
    "rail_diagnostics": ("kN", ("N", "lbf")),
    "cleanroom_monitor": ("Pa", ("kPa", "psi")),
    "hydro_control": ("m", ("ft", "cm")),
}

# For PROPOSE_WRITE cross-backend conversion: (input_unit, target_col_unit)
_WRITE_UNIT_PAIRS: dict[str, tuple[str, str]] = {
    "thermal_telemetry": ("degF", "degC"),
    "power_budgets": ("kW", "W"),
    "inventory_units": ("lb", "kg"),
    "optical_calibration": ("s", "ms"),
    "hvac_chillers": ("degF", "degC"),
    "rf_transceivers": ("W", "mW"),
    "solar_arrays": ("W", "kW"),
    "battery_packs": ("MJ", "kWh"),
    "cnc_spindles": ("in", "mm"),
    "water_pumps": ("psi", "bar"),
    "turbine_telemetry": ("degC", "degK"),
    "maritime_freight": ("ft", "m"),
    "cryo_storage": ("lpm", "lph"),
    "rail_diagnostics": ("lbf", "kN"),
    "cleanroom_monitor": ("kPa", "Pa"),
    "hydro_control": ("ft", "m"),
}


def domain_unit_pair(domain: DomainSpec, rng: random.Random) -> tuple[str, str]:
    src, dsts = _DOMAIN_UNITS.get(domain.schema.schema_id, ("degC", ("degK", "degF")))
    return src, rng.choice(dsts)


def domain_write_unit_pair(domain: DomainSpec) -> tuple[str, str]:
    return _WRITE_UNIT_PAIRS.get(domain.schema.schema_id, ("degF", "degC"))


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
        src_u, dst_u = domain_unit_pair(domain, rng)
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
                col=col_a,
                src=src_u,
                dst=dst_u,
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"), tbl.name, tbl.key_col, BoundLiteral(key), (col_a,)
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (RegRef("r0", col_a), BoundLiteral(src_u), BoundLiteral(dst_u)),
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
                col=col_a,
                src=src_u,
                dst=dst_u,
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"), tbl.name, tbl.key_col, BoundLiteral(key), (col_a,)
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (RegRef("r0", col_a), BoundLiteral(src_u), BoundLiteral(dst_u)),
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
            col=col_a,
            src=src_u,
            dst=dst_u,
            bound=bound,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"), tbl.name, tbl.key_col, BoundLiteral(key), (col_a,)
                ),
                Call(
                    RegRef("r1"),
                    "units",
                    "CONVERT",
                    (RegRef("r0", col_a), BoundLiteral(src_u), BoundLiteral(dst_u)),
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
            src_u, dst_u = domain_write_unit_pair(domain)
            raw_val = rng.choice((40, 80, 120, 180, 240, 320))
            tpl = rng.choice(_PROPOSE_WRITE_UNITS_TPLS[split])
            prompt = tpl.format(
                tbl=tbl.name,
                noun=domain.entity_noun,
                key=key,
                col=col_b,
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
                        field=col_b,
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


def waymark_negative_for_v3_regime(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    *,
    split: str,
    waymark_gate_bits: Literal[3, 4],
) -> tuple[IrProgram, bool, bool, bool, bool]:
    """Generate a targeted 3-bit or 4-bit Waymark negative for a v3 multi-backend skeleton."""
    from klab.corpus.logic_compiler import _pick_unmentioned_const, sample_split_keys
    from klab.corpus.logic_v2 import waymark_negative_for_v2_regime

    tbl = domain.table
    ops = sk.program.ops
    terminal = ops[-1]

    # Delegate halt/OOS skeletons cleanly to v2/v1 logic.
    if isinstance(terminal, (HaltClarify, HaltResidual, OutOfScope)):
        if isinstance(terminal, HaltResidual):
            return waymark_negative_for_v2_regime(
                sk, domain, rng, split=split, waymark_gate_bits=waymark_gate_bits
            )
        if isinstance(terminal, HaltClarify):
            (gkey,) = sample_split_keys(domain, split, rng, k=1)
            gconst = _pick_unmentioned_const(sk.prompt, sk.schema_header, rng)
            bad = IrProgram(
                ops=(
                    ProposeWrite(
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(gkey),
                        field=domain.metric_b,
                        value=BoundLiteral(gconst),
                    ),
                )
            )
            return bad, False, False, True, False
        # OutOfScope -> fabricated backend call
        bad = IrProgram(
            ops=(
                Call(RegRef("r0"), "duckdb", "QUERY", (BoundLiteral("all"),)),
                Emit((RegRef("r0"),)),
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
                # Swap src_unit and dst_unit (both verbatim in prompt -> prov=1, op=0!)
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
            # Wrong target column (grounded schema col metric_a instead of metric_b)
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
    if choice == 0 and isinstance(terminal, ProposeWrite):
        # IMMUTABLE_KEY_COLUMN: attempting to overwrite primary key -> prov=0!
        new_ops = list(ops[:-1]) + [
            ProposeWrite(
                table=terminal.table,
                key_col=terminal.key_col,
                key_val=terminal.key_val,
                field=terminal.key_col,
                value=terminal.value,
            )
        ]
        return IrProgram(ops=tuple(new_ops)), False, True, True, False
    if choice == 1:
        # Unknown backend / undeclared op -> prov=0!
        bad_backend = rng.choice(("duckdb", "shell", "http", "github"))
        bad = IrProgram(
            ops=(
                Call(RegRef("r0"), bad_backend, "EXEC", (BoundLiteral(tbl.name),)),
                Emit((RegRef("r0"),)),
            )
        )
        return bad, False, True, True, False
    if choice == 2:
        # False OUT_OF_SCOPE refusal on executable multi-backend query -> scope=0
        bad = IrProgram(ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),))
        return bad, True, True, False, False
    # False HALT_CLARIFY -> suff=0
    bad = IrProgram(ops=(HaltClarify(missing=(tbl.key_col,), candidate_ops=("CALL",)),))
    return bad, True, False, True, False


__all__ = [
    "REGIMES_V3",
    "V3_CAPABILITY_SLICES",
    "V3RegimeName",
    "build_fabric_registry",
    "build_repo_backend",
    "build_state_backend",
    "build_v3_regime",
    "waymark_negative_for_v3_regime",
]
