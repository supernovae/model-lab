"""Rung 9 v4 universal corpus & probe builders: multi-table + FTS5 + general keys + scientific units.

Closes the 4 generic Graph 3 structural gaps isolated by the Rung 8 zero-shot audit
while keeping 0% lexical overlap with any external declarative pack vertical
(e.g. lab-repo or biotech-bench) and preserving full v3 single-table & multi-turn
continuity:

1. **Multi-table ``<|schema|>`` headers (2-4 tables)** with randomized table ordering
   so target tables appear uniformly across positions 0..3 (eliminating Table-0 bias),
   mixing read-only and writable tables plus cross-table ``LOOKUP`` joins.
2. **Generic ``backend fts(SEARCH, GET_DOC, COUNT)``** over split-disjoint synthetic
   technical documents (standalone retrieval, FTS + SQLite + units joins, and FTS halts).
3. **General alphanumeric / hyphenated / prefixed entity keys** across 4 structural
   families, SHA-256 hash-bucketed across ``train / validation / final``.
4. **Scientific units & dimensional-trap consistency** (``molarity``, ``mass_concentration``,
   ``mass_dose``, ``molecular_mass`` alongside existing ``v3`` physics units).
"""

from __future__ import annotations

import functools
import hashlib
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from klab.corpus.logic_v4_code import (
    V4_ADDITIVE_CODE_FRACTION,
    V4_ADDITIVE_CODE_REGIME,
    build_v4_code_airlock,
    waymark_negative_for_v4_code,
)
from klab.ir import (
    BackendRegistry,
    BoundLiteral,
    Calc,
    Call,
    ColumnSpec,
    Emit,
    FtsBackend,
    HaltClarify,
    HaltResidual,
    IrProgram,
    Lookup,
    OutOfScope,
    ProposeWrite,
    RegRef,
    RepoFileSpec,
    SchemaSpec,
    StateBackend,
    SympyBackend,
    TableSpec,
    UnitsBackend,
    WaypathBackend,
)
from klab.ir.foraging import format_fk_link_lines

if TYPE_CHECKING:
    from klab.corpus.logic_compiler import CompiledSkeleton, DomainSpec


V4RegimeName = Literal[
    "v4_multitable_lookup",
    "v4_multitable_units_sci",
    "v4_multitable_sympy",
    "v4_fts_standalone",
    "v4_fts_cross_backend",
    "v4_multitable_repo",
    "v4_multitable_propose_write",
    "v4_multitable_halt_clarify",
    "v4_multitable_halt_residual",
    "v4_multitable_out_of_scope",
    "v4_v3_multiturn_retention",
    "v4_v3_single_table_retention",
]

REGIMES_V4: tuple[V4RegimeName, ...] = (
    "v4_multitable_lookup",
    "v4_multitable_units_sci",
    "v4_multitable_sympy",
    "v4_fts_standalone",
    "v4_fts_cross_backend",
    "v4_multitable_repo",
    "v4_multitable_propose_write",
    "v4_multitable_halt_clarify",
    "v4_multitable_halt_residual",
    "v4_multitable_out_of_scope",
    "v4_v3_multiturn_retention",
    "v4_v3_single_table_retention",
)

V4_CAPABILITY_SLICES: tuple[str, ...] = (
    "v4_multitable_lookup_join",
    "v4_scientific_units_and_dim_trap",
    "v4_multitable_sympy",
    "v4_fts_retrieval_and_join",
    "v4_multitable_repo_cross_backend",
    "v4_multitable_propose_write",
    "v4_multitable_halt_clarify_residual",
    "v4_multitable_out_of_scope_and_unseen",
)

# Rung 9b rebalanced v4b mixture weights (sum = 20):
# 7/20 (35.0%) v3 single-table + multi-turn retention; 13/20 (65.0%) v4 procedural
# multi-table, scientific units, FTS5, repo, propose_write, and halt regimes.
V4_REGIME_WEIGHTS: dict[V4RegimeName, int] = {
    "v4_multitable_lookup": 2,
    "v4_multitable_units_sci": 2,
    "v4_multitable_sympy": 1,
    "v4_fts_standalone": 1,
    "v4_fts_cross_backend": 1,
    "v4_multitable_repo": 1,
    "v4_multitable_propose_write": 2,
    "v4_multitable_halt_clarify": 1,
    "v4_multitable_halt_residual": 1,
    "v4_multitable_out_of_scope": 1,
    "v4_v3_multiturn_retention": 4,
    "v4_v3_single_table_retention": 3,
}

# Procedural high-cardinality train-only schema pools (28 x 24 = 672 table names,
# 20 distinct key_col names, 16 x 14 = 224 procedural unit columns; 0% overlap with
# validation/final tables and 0% overlap with lab-repo / biotech-bench packs).
_PROC_TABLE_PREFIXES: tuple[str, ...] = (
    "ceramic",
    "polymer",
    "plasma",
    "cryogen",
    "acoustic",
    "optic",
    "vacuum",
    "rotor",
    "stator",
    "baffle",
    "nozzle",
    "sparger",
    "kiln",
    "furnace",
    "crucible",
    "sinter",
    "laminate",
    "dielectric",
    "ferrite",
    "quartz",
    "graphite",
    "tungsten",
    "titanium",
    "cobalt",
    "nickel",
    "argon",
    "helium",
    "xenon",
)
_PROC_TABLE_NOUNS: tuple[str, ...] = (
    "cells",
    "chambers",
    "trays",
    "stacks",
    "arrays",
    "baths",
    "coils",
    "probes",
    "meters",
    "gauges",
    "valves",
    "spools",
    "carts",
    "racks",
    "banks",
    "drums",
    "vials",
    "tanks",
    "ducts",
    "ports",
    "rails",
    "decks",
    "bays",
    "units",
)
_PROC_KEY_COLS: tuple[str, ...] = (
    "record_id",
    "batch_code",
    "lot_key",
    "item_code",
    "unit_ref",
    "slot_key",
    "tray_id",
    "cell_code",
    "coil_id",
    "probe_key",
    "rack_code",
    "bay_ref",
    "spool_id",
    "tank_key",
    "vial_code",
    "port_id",
    "drum_ref",
    "bank_key",
    "cart_code",
    "deck_id",
)
_PROC_COL_PREFIXES: tuple[str, ...] = (
    "solute",
    "tracer",
    "dopant",
    "binder",
    "flux",
    "eluant",
    "carrier",
    "buffer",
    "reagent",
    "resin",
    "slag",
    "oxide",
    "silicate",
    "slurry",
    "vapor",
    "coolant",
)
_PROC_TEXT_COLS: tuple[str, ...] = (
    "grade_tag",
    "spec_label",
    "alloy_code",
    "batch_label",
    "line_tag",
    "vendor_code",
    "route_tag",
)
_PROC_ALNUM_STEMS: tuple[str, ...] = (
    "b10",
    "c25",
    "d40",
    "k30",
    "m75",
    "p20",
    "q60",
    "t80",
    "v15",
    "x90",
)
_PROC_SINGLE_WORD_COLS: tuple[str, ...] = (
    "margin",
    "rating",
    "metric",
    "factor",
    "output",
    "spread",
    "density",
    "balance",
)
_PROC_SCI_UNIT_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("nm", "nM", 5.0, 500.0),
    ("um", "uM", 1.0, 250.0),
    ("mm", "mM", 0.5, 120.0),
    ("mg_ml", "mg/mL", 0.5, 45.0),
    ("ug_ml", "ug/mL", 10.0, 800.0),
    ("ug_kg", "ug/kg", 20.0, 900.0),
    ("mg_kg", "mg/kg", 0.5, 60.0),
    ("da", "Da", 120.0, 950.0),
    ("kda", "kDa", 1.0, 85.0),
)
_PROC_AUX_UNIT_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("w", "W", 20.0, 800.0),
    ("v", "V", 12.0, 480.0),
    ("bar", "bar", 1.0, 45.0),
    ("c", "degC", 15.0, 120.0),
    ("kg", "kg", 2.0, 180.0),
    ("ms", "ms", 1.0, 250.0),
    ("lpm", "lpm", 5.0, 140.0),
    ("pct", "pct", 10.0, 98.0),
)
_PROC_WR_COL_SPECS: tuple[tuple[str, str, float, float], ...] = (
    ("cap_w", "W", 40.0, 900.0),
    ("setpoint_c", "degC", 20.0, 95.0),
    ("ceiling_pct", "pct", 25.0, 95.0),
    ("quota_kg", "kg", 5.0, 200.0),
    ("target_bar", "bar", 2.0, 40.0),
    ("dose_ug_kg", "ug/kg", 15.0, 500.0),
)
_V4_TRAIN_MULTITABLE_OOS: tuple[tuple[str, str], ...] = (
    (
        "Write a cheerful congratulatory post celebrating the kiln commissioning.",
        "SOCIAL_OR_OPINION",
    ),
    (
        "Draft an upbeat press blurb praising the ceramic sintering milestone.",
        "SOCIAL_OR_OPINION",
    ),
    (
        "Recommend a personalized marathon meal plan for an athlete.",
        "SOCIAL_OR_OPINION",
    ),
    (
        "Merge change request 418 on the remote tracker and ping the chat channel.",
        "EXTERNAL_ACTION",
    ),
    (
        "Trigger a warehouse pallet dispatch and send an email receipt.",
        "EXTERNAL_ACTION",
    ),
    (
        "Explain the political history of maritime trade guilds in Venice.",
        "UNSUPPORTED_DOMAIN",
    ),
)

_V4_TRAIN_NESTED_REPO_SPECS: tuple[RepoFileSpec, ...] = (
    RepoFileSpec(
        "docs/specs/thermal_guide.md",
        ("Calibrator", "SubspaceBus", "ThermalCap", "check_budget"),
    ),
    RepoFileSpec(
        "services/billing/rules.py",
        ("InvoiceRule", "apply_tier", "RetryPolicy", "audit_ledger"),
    ),
    RepoFileSpec(
        "guides/ops/release_notes.md",
        ("MerkleHash", "CanaryGate", "SnapshotSync", "rollback_plan"),
    ),
    RepoFileSpec(
        "infra/mesh/router_cfg.yaml",
        ("IngressPool", "HealthProbe", "FailClosed", "timeout_ms"),
    ),
    RepoFileSpec(
        "docs/guides/storage_layout.md",
        ("BlockCache", "PageTable", "ShardLease", "evict_frame"),
    ),
    RepoFileSpec(
        "services/telemetry/ingest.py",
        ("StreamCodec", "MetricSpan", "DropFilter", "flush_batch"),
    ),
)


def sample_procedural_v4_table(
    rng: random.Random,
    *,
    kind: Literal["sci", "aux", "writable"],
    used_names: set[str],
    used_key_cols: set[str],
    reserved_names: set[str] | frozenset[str] | None = None,
    reserved_col_names: set[str] | frozenset[str] | None = None,
) -> V4TableTemplate:
    """Procedurally compose a unique train-only multi-table schema template (672+ tables)."""
    blocked = used_names | (
        _V4_EVAL_TABLE_NAMES if reserved_names is None else reserved_names
    )
    blocked_cols = (
        _V4_EVAL_COL_NAMES if reserved_col_names is None else reserved_col_names
    )
    name = ""
    for _ in range(200):
        cand = f"{rng.choice(_PROC_TABLE_PREFIXES)}_{rng.choice(_PROC_TABLE_NOUNS)}"
        if cand not in blocked:
            name = cand
            break
    if not name:
        name = f"proc_tbl_{rng.randint(1000, 9999)}"
    used_names.add(name)

    avail_keys = [
        k for k in _PROC_KEY_COLS if k not in used_key_cols and k not in blocked_cols
    ]
    key_col = rng.choice(avail_keys) if avail_keys else f"key_{rng.randint(10, 99)}"
    used_key_cols.add(key_col)

    cols: list[ColumnSpec] = [ColumnSpec(key_col, "TEXT")]
    # Vary leading non-key TEXT distractor columns across 0, 1, or 2 so numeric/unit
    # columns appear at varied offsets (index 1..6) and the pointer head never relies
    # on a fixed column position.
    avail_txt = [c for c in _PROC_TEXT_COLS if c not in blocked_cols]
    n_lead_txt = min(len(avail_txt), rng.choice((0, 1, 1, 2)))
    if n_lead_txt > 0:
        for txt_col in rng.sample(avail_txt, k=n_lead_txt):
            cols.append(ColumnSpec(txt_col, "TEXT"))

    used_col_names = {c.name for c in cols} | set(blocked_cols)
    if kind == "sci":
        spec_pool = rng.sample(_PROC_SCI_UNIT_SPECS, k=4)
    elif kind == "aux":
        spec_pool = rng.sample(_PROC_AUX_UNIT_SPECS, k=3)
    else:
        spec_pool = rng.sample(_PROC_WR_COL_SPECS, k=3)

    pfx_order = list(_PROC_COL_PREFIXES)
    rng.shuffle(pfx_order)
    alnum_order = list(_PROC_ALNUM_STEMS)
    rng.shuffle(alnum_order)
    single_order = list(_PROC_SINGLE_WORD_COLS)
    rng.shuffle(single_order)
    for idx_c, (suf, unit, lo, hi) in enumerate(spec_pool):
        chosen_name = ""
        if kind in ("sci", "aux") and rng.random() < 0.30:
            for stem in alnum_order:
                cand_col = f"{stem}_{suf}"
                if cand_col not in used_col_names:
                    chosen_name = cand_col
                    break
        if not chosen_name and kind == "aux" and idx_c == 0 and rng.random() < 0.25:
            for single in single_order:
                if single not in used_col_names:
                    chosen_name = single
                    break
        if not chosen_name:
            for pfx in pfx_order:
                cand_col = f"{pfx}_{suf}"
                if cand_col not in used_col_names:
                    chosen_name = cand_col
                    break
        if chosen_name:
            used_col_names.add(chosen_name)
            cols.append(
                ColumnSpec(chosen_name, "REAL", low=lo, high=hi, precision=2, unit=unit)
            )
    # Optional trailing TEXT descriptor on 25% of sci tables (matches 6-7 col real schemas).
    if kind == "sci" and rng.random() < 0.25:
        rem_txt = [c for c in avail_txt if c not in used_col_names]
        if rem_txt:
            cols.append(ColumnSpec(rng.choice(rem_txt), "TEXT"))

    return V4TableTemplate(
        name=name,
        key_col=key_col,
        columns=tuple(cols),
        writable=(kind == "writable"),
        key_style=rng.randrange(4),
    )


# --- 1. Scientific & Classic Per-Column Unit Conversions --------------------

V4_SCI_UNIT_TARGETS: dict[str, tuple[str, ...]] = {
    # Molarity (exact float64)
    "pM": ("nM", "uM"),
    "nM": ("uM", "M", "pM"),
    "uM": ("nM", "mM", "M"),
    "mM": ("uM", "M"),
    "M": ("mM", "uM"),
    # Mass concentration (exact float64)
    "ng/mL": ("ug/mL", "mg/mL"),
    "ug/mL": ("mg/mL", "ng/mL", "g/L"),
    "mg/mL": ("ug/mL", "g/L"),
    "g/L": ("mg/mL", "ug/mL"),
    # Mass dose (exact float64)
    "ug/kg": ("mg/kg", "g/kg"),
    "mg/kg": ("ug/kg", "g/kg"),
    "g/kg": ("mg/kg", "ug/kg"),
    # Molecular mass (exact float64)
    "Da": ("kDa",),
    "kDa": ("Da",),
}

# Cross-dimension incompatible targets for dimensional-trap testing
_INCOMPATIBLE_DIM_TARGETS: dict[str, str] = {
    "nM": "mg/mL",
    "uM": "g/L",
    "mg/mL": "uM",
    "mg/kg": "nM",
    "Da": "mg/mL",
    "W": "bar",
    "degC": "psi",
}


# --- 2. Split-Disjoint General Alphanumeric / Hyphenated Entity Keys --------

_KEY_PREFIXES_HYPHEN_NUM: dict[str, tuple[str, ...]] = {
    "train": ("VAL", "MOD", "TX", "SEN", "BUF", "CAT", "LOT", "BTH", "MIX", "PRT"),
    "validation": ("QRY", "DRF", "KRN", "SOL"),
    "final": ("XVN", "ZPL", "MTR", "CYL"),
}

_KEY_PREFIXES_TRIPLE: dict[str, tuple[str, ...]] = {
    "train": (
        ("SN", "AX"),
        ("BRK", "HV"),
        ("FLT", "OP"),
        ("REG", "LN"),
        ("PMP", "CW"),
        ("MIX", "PH"),
    ),
    "validation": (("CHK", "DV"), ("SLV", "QT")),
    "final": (("VLV", "CR"), ("DSP", "FN")),
}

_KEY_PREFIXES_ALNUM: dict[str, tuple[str, ...]] = {
    "train": ("AQX", "TRM", "KLV", "BRZ", "MNT", "SLX", "VRT", "NXT"),
    "validation": ("DPT", "QNT", "HLM"),
    "final": ("ZRN", "PLX", "WVN"),
}


def _split_bucket(key: str) -> str:
    """Deterministic SHA-256 bucket: {0..6}=train, {7,8}=validation, {9}=final."""
    h = hashlib.sha256(f"v4key:{key}".encode()).digest()
    b = int.from_bytes(h[:4], "big") % 10
    if b <= 6:
        return "train"
    if b <= 8:
        return "validation"
    return "final"


def sample_v4_entity_keys(
    split: str,
    rng: random.Random,
    *,
    count: int = 3,
    style: int | None = None,
) -> tuple[str, ...]:
    """Sample ``count`` distinct general keys hash-bucketed strictly into ``split``."""
    target_split = split if split in ("train", "validation", "final") else "train"
    chosen_style = style if style is not None else rng.randrange(4)
    keys: list[str] = []
    seen: set[str] = set()
    attempts = 0
    while len(keys) < count and attempts < 2000:
        attempts += 1
        if chosen_style == 0:
            # [A-Z]{2,6}-\d{2,4} (e.g. VAL-402, TX-8812)
            pfx = rng.choice(_KEY_PREFIXES_HYPHEN_NUM[target_split])
            num = rng.randint(10, 9999)
            cand = f"{pfx}-{num:03d}"
        elif chosen_style == 1:
            # [A-Z]{2,5}-[A-Z]{2,4}-\d{2} (e.g. SN-AX-42)
            p1, p2 = rng.choice(_KEY_PREFIXES_TRIPLE[target_split])
            num = rng.randint(10, 99)
            cand = f"{p1}-{p2}-{num:02d}"
        elif chosen_style == 2:
            # [A-Z]{3,6}\d{3,6} (e.g. AQX48219)
            pfx = rng.choice(_KEY_PREFIXES_ALNUM[target_split])
            num = rng.randint(100, 99999)
            cand = f"{pfx}{num}"
        else:
            # Classic R\d{4} compatibility
            num = rng.randint(1000, 9999)
            cand = f"R{num:04d}"
        if cand in seen:
            continue
        if _split_bucket(cand) == target_split:
            seen.add(cand)
            keys.append(cand)
    return tuple(keys)


# --- 3. Generic Multi-Table Templates (Zero Vertical/Pack Overlap) ----------


@dataclass(frozen=True, slots=True)
class V4TableTemplate:
    name: str
    key_col: str
    columns: tuple[ColumnSpec, ...]
    writable: bool = False
    key_style: int = 0  # 0=hyphen, 1=triple, 2=alnum, 3=R-num


# Read-only scientific & industrial reference tables (split-disjoint)
_V4_SCI_TABLES: dict[str, tuple[V4TableTemplate, ...]] = {
    "train": (
        V4TableTemplate(
            name="reagent_baths",
            key_col="bath_id",
            columns=(
                ColumnSpec("bath_id", "TEXT"),
                ColumnSpec(
                    "solute_nm", "REAL", low=10.0, high=500.0, precision=2, unit="nM"
                ),
                ColumnSpec(
                    "stock_um", "REAL", low=1.0, high=250.0, precision=2, unit="uM"
                ),
                ColumnSpec(
                    "molar_mass_da",
                    "REAL",
                    low=120.0,
                    high=900.0,
                    precision=2,
                    unit="Da",
                ),
                ColumnSpec(
                    "density_mg_ml",
                    "REAL",
                    low=0.5,
                    high=40.0,
                    precision=2,
                    unit="mg/mL",
                ),
            ),
            writable=False,
            key_style=2,
        ),
        V4TableTemplate(
            name="buffer_tanks",
            key_col="tank_code",
            columns=(
                ColumnSpec("tank_code", "TEXT"),
                ColumnSpec(
                    "analyte_nm", "REAL", low=5.0, high=800.0, precision=2, unit="nM"
                ),
                ColumnSpec(
                    "feed_ug_ml", "REAL", low=5.0, high=500.0, precision=2, unit="ug/mL"
                ),
                ColumnSpec(
                    "dose_mg_kg", "REAL", low=0.5, high=80.0, precision=2, unit="mg/kg"
                ),
                ColumnSpec(
                    "polymer_kda", "REAL", low=2.0, high=120.0, precision=2, unit="kDa"
                ),
            ),
            writable=False,
            key_style=0,
        ),
        V4TableTemplate(
            name="catalyst_lots",
            key_col="lot_ref",
            columns=(
                ColumnSpec("lot_ref", "TEXT"),
                ColumnSpec(
                    "ligand_pm", "REAL", low=50.0, high=2500.0, precision=2, unit="pM"
                ),
                ColumnSpec(
                    "carrier_mm", "REAL", low=0.2, high=50.0, precision=2, unit="mM"
                ),
                ColumnSpec(
                    "load_ug_kg",
                    "REAL",
                    low=10.0,
                    high=900.0,
                    precision=2,
                    unit="ug/kg",
                ),
                ColumnSpec(
                    "mass_da", "REAL", low=80.0, high=650.0, precision=2, unit="Da"
                ),
            ),
            writable=False,
            key_style=1,
        ),
        V4TableTemplate(
            name="solvent_mixes",
            key_col="mix_code",
            columns=(
                ColumnSpec("mix_code", "TEXT"),
                ColumnSpec(
                    "molarity_um", "REAL", low=0.5, high=400.0, precision=2, unit="uM"
                ),
                ColumnSpec(
                    "extract_ng_ml",
                    "REAL",
                    low=15.0,
                    high=950.0,
                    precision=2,
                    unit="ng/mL",
                ),
                ColumnSpec(
                    "solids_g_l", "REAL", low=0.2, high=25.0, precision=2, unit="g/L"
                ),
                ColumnSpec(
                    "dose_g_kg", "REAL", low=0.05, high=8.0, precision=3, unit="g/kg"
                ),
            ),
            writable=False,
            key_style=2,
        ),
    ),
    "validation": (
        V4TableTemplate(
            name="electrolyte_cells",
            key_col="cell_ref",
            columns=(
                ColumnSpec("cell_ref", "TEXT"),
                ColumnSpec(
                    "ion_conc_nm", "REAL", low=10.0, high=600.0, precision=2, unit="nM"
                ),
                ColumnSpec(
                    "salt_mg_ml", "REAL", low=1.0, high=60.0, precision=2, unit="mg/mL"
                ),
                ColumnSpec(
                    "binder_da", "REAL", low=150.0, high=850.0, precision=2, unit="Da"
                ),
                ColumnSpec(
                    "additive_ug_kg",
                    "REAL",
                    low=5.0,
                    high=400.0,
                    precision=2,
                    unit="ug/kg",
                ),
            ),
            writable=False,
            key_style=2,
        ),
        V4TableTemplate(
            name="filtration_runs",
            key_col="filt_id",
            columns=(
                ColumnSpec("filt_id", "TEXT"),
                ColumnSpec(
                    "permeate_um", "REAL", low=0.5, high=200.0, precision=2, unit="uM"
                ),
                ColumnSpec(
                    "retentate_ug_ml",
                    "REAL",
                    low=10.0,
                    high=700.0,
                    precision=2,
                    unit="ug/mL",
                ),
                ColumnSpec(
                    "flux_mg_kg", "REAL", low=1.0, high=90.0, precision=2, unit="mg/kg"
                ),
                ColumnSpec(
                    "cutoff_kda", "REAL", low=1.0, high=100.0, precision=2, unit="kDa"
                ),
            ),
            writable=False,
            key_style=0,
        ),
    ),
    "final": (
        V4TableTemplate(
            name="etch_baths",
            key_col="etch_id",
            columns=(
                ColumnSpec("etch_id", "TEXT"),
                ColumnSpec(
                    "acid_conc_nm", "REAL", low=20.0, high=750.0, precision=2, unit="nM"
                ),
                ColumnSpec(
                    "chelant_mg_ml",
                    "REAL",
                    low=0.5,
                    high=35.0,
                    precision=2,
                    unit="mg/mL",
                ),
                ColumnSpec(
                    "surfactant_da",
                    "REAL",
                    low=180.0,
                    high=720.0,
                    precision=2,
                    unit="Da",
                ),
                ColumnSpec(
                    "stabilizer_mg_kg",
                    "REAL",
                    low=0.2,
                    high=45.0,
                    precision=2,
                    unit="mg/kg",
                ),
            ),
            writable=False,
            key_style=2,
        ),
    ),
}

# Writable auxiliary tables paired into multi-table schemas (split-disjoint)
_V4_WRITABLE_TABLES: dict[str, tuple[V4TableTemplate, ...]] = {
    "train": (
        V4TableTemplate(
            name="bench_limits",
            key_col="lim_id",
            columns=(
                ColumnSpec("lim_id", "TEXT"),
                ColumnSpec(
                    "cap_nm", "REAL", low=50.0, high=900.0, precision=2, unit="nM"
                ),
                ColumnSpec(
                    "watt_cap", "REAL", low=100.0, high=800.0, precision=1, unit="W"
                ),
                ColumnSpec(
                    "margin_pct", "REAL", low=10.0, high=95.0, precision=1, unit="pct"
                ),
            ),
            writable=True,
            key_style=0,
        ),
        V4TableTemplate(
            name="calibration_targets",
            key_col="cal_id",
            columns=(
                ColumnSpec("cal_id", "TEXT"),
                ColumnSpec(
                    "setpoint_um", "REAL", low=2.0, high=200.0, precision=2, unit="uM"
                ),
                ColumnSpec(
                    "thermal_cap_c",
                    "REAL",
                    low=15.0,
                    high=85.0,
                    precision=1,
                    unit="degC",
                ),
                ColumnSpec(
                    "flow_cap_lpm", "REAL", low=5.0, high=120.0, precision=1, unit="lpm"
                ),
            ),
            writable=True,
            key_style=1,
        ),
        V4TableTemplate(
            name="dispatch_quotas",
            key_col="quota_id",
            columns=(
                ColumnSpec("quota_id", "TEXT"),
                ColumnSpec(
                    "dose_cap_mg_kg",
                    "REAL",
                    low=5.0,
                    high=150.0,
                    precision=2,
                    unit="mg/kg",
                ),
                ColumnSpec(
                    "load_cap_kw", "REAL", low=10.0, high=250.0, precision=1, unit="kW"
                ),
                ColumnSpec(
                    "alert_ppm", "REAL", low=50.0, high=600.0, precision=1, unit="ppm"
                ),
            ),
            writable=True,
            key_style=0,
        ),
    ),
    "validation": (
        V4TableTemplate(
            name="pilot_setpoints",
            key_col="sp_id",
            columns=(
                ColumnSpec("sp_id", "TEXT"),
                ColumnSpec(
                    "ceil_nm", "REAL", low=40.0, high=700.0, precision=2, unit="nM"
                ),
                ColumnSpec(
                    "rail_cap_w", "REAL", low=80.0, high=600.0, precision=1, unit="W"
                ),
                ColumnSpec(
                    "guard_pct", "REAL", low=20.0, high=95.0, precision=1, unit="pct"
                ),
            ),
            writable=True,
            key_style=0,
        ),
    ),
    "final": (
        V4TableTemplate(
            name="seal_thresholds",
            key_col="thr_id",
            columns=(
                ColumnSpec("thr_id", "TEXT"),
                ColumnSpec(
                    "max_conc_nm", "REAL", low=30.0, high=800.0, precision=2, unit="nM"
                ),
                ColumnSpec(
                    "bus_cap_w", "REAL", low=90.0, high=500.0, precision=1, unit="W"
                ),
                ColumnSpec(
                    "band_pct", "REAL", low=15.0, high=90.0, precision=1, unit="pct"
                ),
            ),
            writable=True,
            key_style=0,
        ),
    ),
}

# Distractor metadata/lookup tables to pad schemas cleanly to 2, 3, or 4 tables
_V4_AUX_TABLES: dict[str, tuple[V4TableTemplate, ...]] = {
    "train": (
        V4TableTemplate(
            name="station_inventory",
            key_col="bay_id",
            columns=(
                ColumnSpec("bay_id", "TEXT"),
                ColumnSpec(
                    "rack_load_w", "REAL", low=50.0, high=600.0, precision=1, unit="W"
                ),
                ColumnSpec("span_m", "REAL", low=1.0, high=40.0, precision=2, unit="m"),
                ColumnSpec(
                    "duty_pct", "REAL", low=10.0, high=99.0, precision=1, unit="pct"
                ),
            ),
            writable=False,
            key_style=0,
        ),
        V4TableTemplate(
            name="telemetry_catalog",
            key_col="cat_key",
            columns=(
                ColumnSpec("cat_key", "TEXT"),
                ColumnSpec(
                    "pressure_bar", "REAL", low=1.0, high=40.0, precision=2, unit="bar"
                ),
                ColumnSpec(
                    "torque_nm", "REAL", low=5.0, high=220.0, precision=2, unit="Nm"
                ),
                ColumnSpec(
                    "voltage_v", "REAL", low=12.0, high=480.0, precision=1, unit="V"
                ),
            ),
            writable=False,
            key_style=2,
        ),
        V4TableTemplate(
            name="maintenance_logs",
            key_col="log_id",
            columns=(
                ColumnSpec("log_id", "TEXT"),
                ColumnSpec("cycles_cnt", "INTEGER", low=10, high=5000, precision=0),
                ColumnSpec(
                    "drift_ms", "REAL", low=0.5, high=120.0, precision=2, unit="ms"
                ),
                ColumnSpec(
                    "mass_kg", "REAL", low=1.0, high=200.0, precision=2, unit="kg"
                ),
            ),
            writable=False,
            key_style=1,
        ),
    ),
    "validation": (
        V4TableTemplate(
            name="field_manifests",
            key_col="man_id",
            columns=(
                ColumnSpec("man_id", "TEXT"),
                ColumnSpec(
                    "draw_w", "REAL", low=40.0, high=500.0, precision=1, unit="W"
                ),
                ColumnSpec(
                    "head_bar", "REAL", low=1.0, high=25.0, precision=2, unit="bar"
                ),
                ColumnSpec(
                    "uptime_pct", "REAL", low=50.0, high=100.0, precision=1, unit="pct"
                ),
            ),
            writable=False,
            key_style=0,
        ),
        V4TableTemplate(
            name="facility_meters",
            key_col="mtr_key",
            columns=(
                ColumnSpec("mtr_key", "TEXT"),
                ColumnSpec(
                    "rail_v", "REAL", low=24.0, high=400.0, precision=1, unit="V"
                ),
                ColumnSpec(
                    "flow_lpm", "REAL", low=2.0, high=150.0, precision=1, unit="lpm"
                ),
                ColumnSpec(
                    "lag_ms", "REAL", low=1.0, high=80.0, precision=2, unit="ms"
                ),
            ),
            writable=False,
            key_style=2,
        ),
    ),
    "final": (
        V4TableTemplate(
            name="depot_records",
            key_col="dep_id",
            columns=(
                ColumnSpec("dep_id", "TEXT"),
                ColumnSpec(
                    "supply_w", "REAL", low=60.0, high=700.0, precision=1, unit="W"
                ),
                ColumnSpec(
                    "line_bar", "REAL", low=1.0, high=30.0, precision=2, unit="bar"
                ),
                ColumnSpec(
                    "yield_pct", "REAL", low=40.0, high=99.0, precision=1, unit="pct"
                ),
            ),
            writable=False,
            key_style=0,
        ),
        V4TableTemplate(
            name="grid_sensors",
            key_col="grd_key",
            columns=(
                ColumnSpec("grd_key", "TEXT"),
                ColumnSpec(
                    "bus_v", "REAL", low=12.0, high=600.0, precision=1, unit="V"
                ),
                ColumnSpec(
                    "rate_lpm", "REAL", low=4.0, high=180.0, precision=1, unit="lpm"
                ),
                ColumnSpec(
                    "jitter_ms", "REAL", low=0.2, high=60.0, precision=2, unit="ms"
                ),
            ),
            writable=False,
            key_style=2,
        ),
    ),
}

_V4_ASSAY_RESERVED_TABLES: frozenset[str] = frozenset(
    {
        "breaker_load",
        "bus_limits",
        "bus_potential",
        "bus_telemetry",
        "cryostat_kinetics",
        "cryostat_overrides",
        "dewar_thermals",
        "dose_response_nm",
        "edit_log",
        "feeder_currents",
        "pdu_branch_amps",
        "protein_scaffold",
        "rail_potentials",
        "read_cache",
        "serum_titer",
        "tbl_x9q",
        # Rung 14 Pack 3 (ops-deploy) & Gate 0 diagnostic tables
        "cluster_budgets",
        "rollout_policies",
        "ops_runbooks",
        "diag_relay_banks",
        "diag_valve_loops",
        "diag_cell_arrays",
        "diag_tank_buffers",
        "diag_cap_stores",
        "diag_phase_lines",
        "diag_bus_rails",
        "diag_load_pulses",
        "diag_pulse_timers",
        "diag_cryo_bays",
        "diag_oven_zones",
        "diag_aux_noise",
        # Rung 19 S6 2-hop foraging assay tables
        "gauge_probe_raw",
        "calib_bridge_ref",
        "thermal_trip_vault",
        "chiller_valve_cfg",
        "manifold_route_map",
        "loop_flow_vault",
        "plate_well_index",
        "sample_aliquot_map",
        "ligand_titer_vault",
    }
)
_V4_EVAL_TABLE_NAMES: frozenset[str] = (
    frozenset(
        t.name
        for sp in ("validation", "final")
        for grp in (_V4_SCI_TABLES[sp], _V4_WRITABLE_TABLES[sp], _V4_AUX_TABLES[sp])
        for t in grp
    )
    | _V4_ASSAY_RESERVED_TABLES
)
_V4_ASSAY_RESERVED_COLS: frozenset[str] = frozenset(
    {
        "solute_mg_ml",
        "amp_draw",
        "line_v",
        "ic50_nm",
        "chamber_c",
        "draw_w",
        "rated_cap_w",
        "mol_kda",
        "core_c",
        "phase_a",
        "rail_v",
        "ligand_nm",
        "mass_tag",
        "col_k4m",
        "col_p7r",
        "cap_w",
        "ceil_nm",
        "pot_ref",
        # Rung 14 Pack 3 (ops-deploy) & Gate 0 diagnostic columns
        "cluster_id",
        "region",
        "tier",
        "allocated_w",
        "cap_limit_w",
        "p99_latency_ms",
        "ram_quota_gb",
        "runbook_id",
        "policy_id",
        "service_tag",
        "watt_ceiling_w",
        "canary_pct",
        "error_budget_pct",
        "live_draw_w",
        "trip_ceil_w",
        "standby_w",
        "gauge_bar",
        "rupture_bar",
        "idle_bar",
        "stored_j",
        "full_j",
        "charge_w",
        "level_j",
        "limit_j",
        "inflow_w",
        "held_j",
        "max_j",
        "feed_w",
        "drain_rate_w",
        "fill_rate_w",
        "burn_rate_w",
        "curr_a",
        "volt_v",
        "output_w",
        "span_s",
        "cold_k",
        "heat_c",
        "noise_pct",
        # Pack 3 FTS metadata & Gate 0 disjoint key columns (excluding pre-existing rail_id)
        "severity",
        "owner",
        "summary",
        "bank_id",
        "loop_id",
        "cell_id",
        "tank_id",
        "store_id",
        "line_id",
        "pulse_id",
        "timer_id",
        "bay_id",
        "zone_id",
        "aux_id",
        # Rung 19 S6 2-hop foraging assay columns
        "gp_id",
        "br_tag",
        "lim_ref",
        "raw_v",
        "gain_pct",
        "max_kelvin",
        "cv_id",
        "mr_tag",
        "fl_ref",
        "set_bar",
        "split_pct",
        "rate_lpm",
        "pw_id",
        "sa_tag",
        "tn_ref",
        "load_mg_kg",
        "dilute_pct",
        "bind_um",
    }
)
_V4_EVAL_COL_NAMES: frozenset[str] = (
    frozenset(
        c.name
        for sp in ("validation", "final")
        for grp in (_V4_SCI_TABLES[sp], _V4_WRITABLE_TABLES[sp], _V4_AUX_TABLES[sp])
        for t in grp
        for c in t.columns
    )
    | _V4_ASSAY_RESERVED_COLS
)


# --- 4. Split-Disjoint Generic FTS5 Document Corpora (Zero Vertical Overlap) -

# Each entry: (doc_id, category, year, query_term, body)
_V4_FTS_DOCS: dict[str, tuple[tuple[str, str, str, str, str], ...]] = {
    "train": (
        (
            "DOC-1011",
            "optics",
            "2022",
            "collimator",
            "Achromatic collimator alignment reduces chromatic dispersion below 0.4 milliradians across thermal cycles.",
        ),
        (
            "DOC-1042",
            "hydraulics",
            "2023",
            "cavitation",
            "Centrifugal impeller cavitation onset drops when inlet suction head exceeds 3.2 bar at steady flow.",
        ),
        (
            "SPEC-2088",
            "materials",
            "2021",
            "annealing",
            "Vacuum annealing of titanium bellows at 680 degC relieves weld residual stress without grain coarsening.",
        ),
        (
            "SPEC-2194",
            "electrical",
            "2024",
            "harmonic",
            "Three-phase inverter harmonic filtering suppresses fifth-order line distortion below 2.1 percent.",
        ),
        (
            "BUL-3040",
            "chemistry",
            "2022",
            "titration",
            "Potentiometric titration of carbonate buffer solutions achieves 0.5 nM detection sensitivity in flow cells.",
        ),
        (
            "BUL-3177",
            "acoustics",
            "2023",
            "resonance",
            "Spindle bearing harmonic resonance peaks shift upward by 140 Hz after preload collar tightening.",
        ),
        (
            "MAN-4012",
            "cryogenics",
            "2021",
            "boiloff",
            "Multilayer foil insulation cuts liquid nitrogen tank boiloff losses by 38 percent during idle hold.",
        ),
        (
            "REP-5109",
            "filtration",
            "2024",
            "membrane",
            "Crossflow ceramic membrane backflushing restores 94 percent permeate flux after particulate fouling.",
        ),
    ),
    "validation": (
        (
            "DOC-7021",
            "photonics",
            "2023",
            "interferometer",
            "Fabry-Perot interferometer cavity drift remains under 1.2 picometers during closed-loop piezo locking.",
        ),
        (
            "SPEC-7144",
            "metallurgy",
            "2022",
            "passivation",
            "Citric acid passivation of stainless manifolds improves pitting resistance in high-chloride brine loops.",
        ),
        (
            "BUL-7289",
            "telemetry",
            "2024",
            "attenuation",
            "Coaxial waveguide attenuation increases by 0.6 dB per meter above 18 GHz under elevated humidity.",
        ),
        (
            "MAN-7350",
            "analytical",
            "2023",
            "chromatography",
            "Ion-exchange chromatography resolves trace divalent cations down to 12 nM across gradient elutions.",
        ),
    ),
    "final": (
        (
            "DOC-9045",
            "aerodynamics",
            "2024",
            "vortex",
            "Trailing-edge vortex shedding amplitude drops by 29 percent when serrated diffuser vanes are installed.",
        ),
        (
            "SPEC-9182",
            "tribology",
            "2023",
            "viscosity",
            "Synthetic ester lubricant viscosity holds stable across minus 30 degC cold starts and 110 degC loads.",
        ),
        (
            "BUL-9267",
            "metrology",
            "2022",
            "hysteresis",
            "Strain-gauge load cell hysteresis stays below 0.03 percent of full scale after ten proof cycles.",
        ),
        (
            "REP-9391",
            "process",
            "2024",
            "chelation",
            "Inline chelation dosing prevents silica scaling inside high-recovery reverse-osmosis brine channels.",
        ),
    ),
}

_V4_FTS_RESIDUAL_SPANS: dict[str, tuple[str, ...]] = {
    "train": (
        "excluding deprecated bulletins",
        "weighted by citation count",
        "limited to peer-reviewed appendices",
        "only from archived drafts",
        "excluding pre-2020 revisions",
        "sorted by author surname",
    ),
    "validation": (
        "excluding retracted addenda",
        "filtered by committee approval",
        "only from translated editions",
    ),
    "final": (
        "excluding provisional memos",
        "weighted by publication impact",
        "only from sealed monographs",
    ),
}

_V4_MISSING_SYMBOLS: dict[str, tuple[str, ...]] = {
    "train": (
        "ambient_derate_factor",
        "fouling_coeff_k",
        "line_impedance_ohm",
        "purge_offset_nm",
        "dilution_factor_df",
        "packing_void_ratio",
        "thermal_drift_slope",
        "calibration_gain_g",
    ),
    "validation": (
        "solvent_viscosity_cp",
        "nozzle_loss_coeff",
        "shield_emissivity_e",
        "recovery_yield_eta",
    ),
    "final": (
        "diffusion_coeff_d",
        "baffle_drag_factor",
        "electrode_overpot_mv",
        "column_plate_count",
    ),
}


# --- 5. Multi-Table World & Registry Builder --------------------------------


@dataclass(frozen=True, slots=True)
class V4WorldBundle:
    schema: SchemaSpec
    registry: BackendRegistry
    writable_tables: tuple[str, ...]
    repo_specs: tuple[RepoFileSpec, ...]
    state_handle: str
    fts_docs: tuple[tuple[str, str, str, str, str], ...]
    table_keys: dict[str, tuple[str, ...]]


@functools.lru_cache(maxsize=8)
def _cached_v4_fts_backend(target_split: str) -> FtsBackend:
    """Return a shared read-only in-memory FTS5 backend for ``target_split``.

    ``_V4_FTS_DOCS[target_split]`` is static and ``FtsBackend`` opens its
    in-memory SQLite connection with ``PRAGMA query_only = ON`` and a lock
    guard, so reusing one instance per split avoids rebuilding thousands of
    identical virtual tables during corpus generation.
    """
    fts_docs = _V4_FTS_DOCS[target_split]
    doc_dicts = [
        {"doc_id": d[0], "topic": d[1], "year": d[2], "body": d[4]} for d in fts_docs
    ]
    return FtsBackend.from_docs(
        table="tech_docs",
        docs=doc_dicts,
        id_col="doc_id",
        text_col="body",
        meta_cols=("topic", "year"),
    )


def build_v4_world_bundle(
    *,
    split: str,
    world_seed: int,
    rng: random.Random,
    primary_tables: tuple[V4TableTemplate, ...],
    include_fts: bool = True,
    include_repo: bool = True,
    num_total_tables: int | None = None,
) -> V4WorldBundle:
    """Assemble a randomized-order 2-4 table SchemaSpec + 6-primitive BackendRegistry."""
    from klab.corpus.logic_v3 import build_fabric_registry

    target_split = split if split in ("train", "validation", "final") else "train"
    # Build base v3 registry (units, sympy, repo, state) and optionally add generic FTS5
    base_reg, repo_specs, state_handle = build_fabric_registry(
        target_split, world_seed, rng
    )
    fts_docs = _V4_FTS_DOCS[target_split]
    instances = [UnitsBackend(), SympyBackend()]
    if include_repo:
        if target_split == "train":
            from klab.ir.backends import RepoBackend

            repo_specs = (*repo_specs, *_V4_TRAIN_NESTED_REPO_SPECS)
            instances.append(RepoBackend.from_seed(world_seed, repo_specs))
        else:
            instances.append(base_reg.get("repo"))
    if include_fts:
        instances.append(_cached_v4_fts_backend(target_split))
    instances.append(base_reg.get("state"))
    registry = BackendRegistry(tuple(instances))

    # Pad primary_tables with split-disjoint distractor tables to reach 2..4 tables
    desired = (
        num_total_tables
        if num_total_tables is not None
        else rng.choice((2, 2, 3, 3, 4))
    )
    desired = max(len(primary_tables), min(4, desired))
    chosen: list[V4TableTemplate] = list(primary_tables)
    used_names = {t.name for t in chosen}
    used_key_cols = {t.key_col for t in chosen}
    if target_split == "train":
        while len(chosen) < desired:
            pad_kind: Literal["sci", "aux", "writable"] = rng.choice(
                ("sci", "aux", "writable")
            )
            chosen.append(
                sample_procedural_v4_table(
                    rng,
                    kind=pad_kind,
                    used_names=used_names,
                    used_key_cols=used_key_cols,
                    reserved_names=_V4_EVAL_TABLE_NAMES,
                    reserved_col_names=_V4_EVAL_COL_NAMES,
                )
            )
    else:
        pool = [
            t
            for t in (
                *_V4_SCI_TABLES[target_split],
                *_V4_WRITABLE_TABLES[target_split],
                *_V4_AUX_TABLES[target_split],
            )
            if t.name not in used_names
        ]
        rng.shuffle(pool)
        for cand in pool:
            if len(chosen) >= desired:
                break
            chosen.append(cand)
            used_names.add(cand.name)

    # CRITICAL: randomize table order in <|schema|> so target table is uniformly in pos 0..k-1!
    rng.shuffle(chosen)

    table_specs: list[TableSpec] = []
    table_keys: dict[str, tuple[str, ...]] = {}
    writable_tables: list[str] = []
    for tpl in chosen:
        keys = sample_v4_entity_keys(target_split, rng, count=3, style=tpl.key_style)
        table_keys[tpl.name] = keys
        if tpl.writable:
            writable_tables.append(tpl.name)
        table_specs.append(
            TableSpec(
                name=tpl.name,
                key_col=tpl.key_col,
                columns=tpl.columns,
                row_keys=keys,
                writable=tpl.writable,
            )
        )

    schema_id = (
        f"v4_{target_split}_{'_'.join(t.name.split('_')[0] for t in chosen[:2])}"
    )
    return V4WorldBundle(
        schema=SchemaSpec(schema_id=schema_id, tables=tuple(table_specs)),
        registry=registry,
        writable_tables=tuple(writable_tables),
        repo_specs=repo_specs,
        state_handle=state_handle,
        fts_docs=fts_docs,
        table_keys=table_keys,
    )


def _numeric_cols(tbl: TableSpec) -> list[ColumnSpec]:
    return [
        c
        for c in tbl.columns
        if c.name != tbl.key_col and c.col_type in ("REAL", "INTEGER")
    ]


def _sci_unit_cols(tbl: TableSpec) -> list[ColumnSpec]:
    return [c for c in tbl.columns if c.unit in V4_SCI_UNIT_TARGETS]


def _any_unit_cols(tbl: TableSpec) -> list[ColumnSpec]:
    from klab.corpus.logic_v3 import _UNIT_COMPATIBLE_TARGETS

    return [
        c
        for c in tbl.columns
        if c.unit in V4_SCI_UNIT_TARGETS or c.unit in _UNIT_COMPATIBLE_TARGETS
    ]


def _compatible_targets(unit: str) -> tuple[str, ...]:
    from klab.corpus.logic_v3 import _UNIT_COMPATIBLE_TARGETS

    if unit in V4_SCI_UNIT_TARGETS:
        return V4_SCI_UNIT_TARGETS[unit]
    return _UNIT_COMPATIBLE_TARGETS.get(unit, ())


# --- 5b. Rung 14 Additive Train-Only Crossed Relational & Idiom Curriculum --
# Appended additively (+15% train-only skeletons) in compile_logic_corpus so
# explicit multi-table and v3 retention regimes keep 100% of their full Rung 11
# budget. Covers: (A) single-unit idiom lookup, (B) crossed </==/> headroom vs
# overshoot with same-unit distractor column, (C) rate-vs-capacity contrast
# ((cap-cur)/rate vs HALT_CLARIFY), (D) 1-hop [A]*[V]->[W] & [W]*[s]->[J], and
# (E) thermal [degK]<->[degC] conversions (both explicit and concise "in degC").

V4_ADDITIVE_IDIOM_REGIME = "v4_idiom_unit_grounding"
V4_ADDITIVE_IDIOM_FRACTION = 0.15

# Rung 20 additive train-only 2-hop waypoint navigation (~4% train-only skeletons,
# zero carve-out from REGIMES_V4 or v4g). Schema exposes a 3-table chain (A, B, C)
# in randomized order; prompt names anchor (table_A, key_A) plus target key_C and a
# target physical concept grounded via Table C's [unit] tag.
V4_ADDITIVE_WAYPOINT_REGIME = "v4_twohop_waypoint_nav"
V4_ADDITIVE_WAYPOINT_FRACTION = 0.04

# Rung 23 additive train-only generic read-only Waypath messy-web forensics slice
# (~4% train-only skeletons, zero carve-out from REGIMES_V4, v4f/v4g, or v4h).
# Strictly 0% lexical overlap with waypath-web.pack.yaml and all other packs.
V4_ADDITIVE_WAYPATH_REGIME = "v4_waypath_forensics"
V4_ADDITIVE_WAYPATH_FRACTION = 0.04

_V4I_WAYPATH_ENTITIES: tuple[str, ...] = (
    "quartz_oscillator_q4",
    "helium_manifold_m7",
    "ceramic_nozzle_n3",
    "cobalt_rotor_r9",
    "sapphire_window_w6",
    "ferrite_choke_c5",
    "titanium_baffle_b2",
    "tungsten_cathode_k6",
    "graphite_seal_g8",
    "silicon_diode_d2",
    "nickel_mesh_n5",
    "beryllium_mirror_m3",
    "zirconia_sleeve_z4",
    "tantalum_foil_t8",
    "alumina_spacer_a6",
    "molybdenum_vane_v5",
    "vanadium_spring_s1",
    "niobium_coil_c2",
    "boron_shield_b7",
    "indium_gasket_g3",
)
_V4I_WAYPATH_ATTRIBUTES: tuple[str, ...] = (
    "drift floor",
    "pressure curve",
    "heat margin",
    "spin ceiling",
    "scatter band",
    "saturation knee",
    "flow rating",
    "emission cap",
    "wear limit",
    "leakage curve",
    "porosity bound",
    "flatness spec",
    "creep limit",
    "dielectric floor",
    "breakdown margin",
    "fatigue ceiling",
)
_V4I_WAYPATH_UNGROUNDABLE_ENTITIES: tuple[str, ...] = (
    "tachyon_spindle_x91",
    "aether_coupler_z84",
    "chronon_baffle_y72",
    "flux_impeller_q63",
)
_V4I_WAYPATH_DOC_PREFIXES: tuple[str, ...] = (
    "WEB-REF",
    "SYN-DOC",
    "ARC-PUB",
    "BULL-ID",
)
_V4I_WAYPATH_COUNT_TEMPLATES: tuple[str, ...] = (
    "Count independent web sources for {topic} using waypath.",
    "How many independent web sources cover {topic} using waypath?",
    "Using waypath, count independent web sources for {topic}.",
    "Report the deduplicated waypath source count for {topic}.",
    "Count independent waypath sources for {topic}.",
)
_V4I_WAYPATH_SEARCH_TEMPLATES: tuple[str, ...] = (
    "Search waypath web sources for {topic}.",
    "Query waypath web sources for {topic}.",
    "Search waypath for {topic}.",
    "Find attested waypath web sources for {topic}.",
    "Look up {topic} in waypath web sources.",
)
_V4I_WAYPATH_GETDOC_TEMPLATES: tuple[str, ...] = (
    "Fetch waypath document {doc_id}.",
    "Retrieve waypath document {doc_id}.",
    "Get waypath document {doc_id}.",
    "Read waypath record {doc_id}.",
)
_V4I_WAYPATH_WRITE_REFUSAL_TEMPLATES: tuple[str, ...] = (
    "Publish an edited entry for {topic} directly into waypath.",
    "Overwrite waypath document {doc_id} with a custom summary.",
    "Delete waypath web source {doc_id} from the index.",
)

_V4H_WAYPOINT_TARGET_SPECS: tuple[
    tuple[str, str, tuple[str, ...], float, float, tuple[str, ...]], ...
] = (
    (
        "temperature_k",
        "degK",
        ("kelvin_limit", "thermal_cap_k", "vessel_temp_k", "trip_kelvin"),
        280.0,
        460.0,
        (
            "kelvin limit",
            "thermal boundary",
            "operating temperature",
            "heat threshold",
        ),
    ),
    (
        "temperature_c",
        "degC",
        ("core_temp_c", "jacket_temp_c", "bath_temp_c", "stage_temp_c"),
        15.0,
        140.0,
        (
            "celsius reading",
            "jacket temperature",
            "bath warmth",
            "thermal level",
        ),
    ),
    (
        "flow_rate",
        "lpm",
        ("fluid_lpm", "pump_lpm", "duct_lpm", "stream_lpm"),
        10.0,
        180.0,
        (
            "fluid throughput",
            "volumetric flow",
            "pumping rate",
            "duct flow rate",
        ),
    ),
    (
        "molarity_um",
        "uM",
        ("assay_um", "molar_um", "solute_um", "reagent_um"),
        1.0,
        400.0,
        (
            "molar strength",
            "assay concentration",
            "molarity level",
            "solution molarity",
        ),
    ),
    (
        "molarity_nm",
        "nM",
        ("trace_nm", "aliquot_nm", "buffer_nm", "analyte_nm"),
        5.0,
        900.0,
        (
            "nanomolar concentration",
            "analyte molarity",
            "buffer molarity",
            "trace molarity",
        ),
    ),
    (
        "pressure",
        "bar",
        ("duct_bar", "vessel_bar", "tank_bar", "chamber_bar"),
        1.0,
        45.0,
        (
            "operating pressure",
            "chamber pressure",
            "head pressure",
            "vessel bar reading",
        ),
    ),
    (
        "power",
        "W",
        ("input_w", "drive_w", "stage_w", "rail_w"),
        25.0,
        850.0,
        (
            "electrical draw",
            "drive wattage",
            "supply power",
            "active wattage",
        ),
    ),
    (
        "mass",
        "kg",
        ("payload_kg", "hopper_kg", "cart_kg", "ballast_kg"),
        2.0,
        220.0,
        (
            "payload mass",
            "hopper weight",
            "cart mass",
            "ballast weight",
        ),
    ),
)

_V4H_WAYPOINT_ANCHOR_COLS: tuple[tuple[str, str, float, float], ...] = (
    ("bias_v", "V", 1.0, 24.0),
    ("feed_bar", "bar", 1.5, 30.0),
    ("charge_mg_kg", "mg/kg", 1.0, 60.0),
    ("pulse_ms", "ms", 2.0, 180.0),
    ("tare_kg", "kg", 2.0, 95.0),
    ("coil_a", "A", 1.0, 45.0),
)

_V4H_WAYPOINT_BRIDGE_COLS: tuple[str, ...] = (
    "ratio_pct",
    "factor_pct",
    "blend_pct",
    "trim_pct",
)

_V4H_WAYPOINT_LOOKUP_TEMPLATES: tuple[str, ...] = (
    "Trace {concept} starting at {ta} {ka} and ending at record {kc}.",
    "Follow the chain from {ta} {ka} to item {kc} and report its {concept}.",
    "Retrieve the {concept} at destination {kc}, routed from {ta} {ka}.",
    "Starting from anchor {ta} {ka}, look up the {concept} for target {kc}.",
    "Inspect {concept} for downstream node {kc} reached via {ta} {ka}.",
    "Resolve {concept} at terminal record {kc} associated with {ta} {ka}.",
    "Determine the {concept} mapped from {ta} {ka} through the bridge to {kc}.",
    "Read {concept} for endpoint {kc} connected to {ta} {ka}.",
    "Find the {concept} at {kc} traced from upstream row {ta} {ka}.",
    "Given origin {ta} {ka}, fetch the {concept} stored under {kc}.",
)

_V4H_WAYPOINT_CONVERT_TEMPLATES: tuple[str, ...] = (
    "Follow the chain from {ta} {ka} to item {kc} and convert its {concept} to {dst_u}.",
    "Trace {concept} starting at {ta} {ka} to terminal record {kc} in {dst_u}.",
    "Starting from anchor {ta} {ka}, retrieve {concept} for destination {kc} converted to {dst_u}.",
    "Resolve {concept} at endpoint {kc} routed from {ta} {ka} and express it in {dst_u}.",
)

_V4H_WAYPOINT_JOIN_TEMPLATES: tuple[str, ...] = (
    "Multiply {ta} {ka} {col_a} by the {concept} at downstream record {kc}.",
    "Compute the product of anchor {ta} {ka} {col_a} and the {concept} stored under {kc}.",
)

_V4E_SINGLE_UNIT_IDIOMS: tuple[
    tuple[str, str, tuple[str, ...], float, float, tuple[str, ...]], ...
] = (
    (
        "molar_potency",
        "nM",
        ("bind_val", "inhib_conc", "target_nm", "eng_level", "kd_reading"),
        5.0,
        450.0,
        (
            "Measure receptor inhibition strength for candidate {key}.",
            "How strongly does test ligand {key} engage its target?",
            "Evaluate nanomolar affinity for specimen {key}.",
            "Report pharmacological tightness of agent {key}.",
            "Check half-maximal potency for experimental lot {key}.",
            "Inspect molar engagement reading on sample {key}.",
        ),
    ),
    (
        "molar_potency_um",
        "uM",
        ("activity_val", "micro_bind", "affinity_um", "potency_level"),
        0.5,
        240.0,
        (
            "Check micromolar binding activity for specimen {key}.",
            "Report molar inhibition level of test substance {key}.",
            "Evaluate biochemical engagement strength on batch {key}.",
            "How potent is experimental sample {key} in micromolar terms?",
        ),
    ),
    (
        "thermal_c",
        "degC",
        ("core_temp", "housing_c", "tank_heat", "wall_c", "cold_reading"),
        -180.0,
        115.0,
        (
            "Inspect how warm chilled canister {key} is running.",
            "Check live thermal reading inside insulated tank {key}.",
            "How hot is the housing of apparatus {key} getting?",
            "Report operating warmth for sub-zero cylinder {key}.",
            "Measure internal heat level of enclosure {key}.",
            "Check whether cold manifold {key} is running overly warm.",
        ),
    ),
    (
        "thermal_k",
        "degK",
        ("bath_k", "cryo_temp", "shield_k", "stage_kelvin"),
        12.0,
        340.0,
        (
            "Measure absolute thermal state inside cold flask {key}.",
            "Check cryogenic warmth reading for stage {key}.",
            "Report live thermal level inside vacuum flask {key}.",
            "How warm is supercooled enclosure {key} running?",
        ),
    ),
    (
        "mass_conc",
        "mg/mL",
        ("liquid_load", "payload_conc", "fluid_density", "extract_level", "broth_val"),
        1.0,
        55.0,
        (
            "Measure solution richness inside liquid vial {key}.",
            "How thick is the dissolved formulation in flask {key}?",
            "Check fluid suspension concentration for tube {key}.",
            "Report dissolved payload richness in buffer {key}.",
            "Evaluate plasma richness of liquid draw {key}.",
            "Determine solute density for aqueous batch {key}.",
        ),
    ),
    (
        "mass_conc_gl",
        "g/L",
        ("solids_val", "susp_level", "titer_gl", "media_density"),
        0.5,
        30.0,
        (
            "Check gram-per-liter thickness of liquid lot {key}.",
            "Measure aqueous suspension richness inside sample {key}.",
            "Report dissolved mass density for broth {key}.",
        ),
    ),
    (
        "mol_mass",
        "kDa",
        ("chain_bulk", "construct_wt", "peptide_scale", "fold_mass", "biologic_kda"),
        10.0,
        190.0,
        (
            "Measure molecular bulk of engineered peptide {key}.",
            "Report kilodalton weight scale for biologic {key}.",
            "How heavy is the folded polypeptide construct {key}?",
            "Inspect physical heft of purified enzyme {key}.",
            "Determine macromolecular weight of binder {key}.",
            "Evaluate folded chain heft for fusion {key}.",
        ),
    ),
    (
        "mol_mass_da",
        "Da",
        ("atomic_wt", "residue_da", "fragment_mass", "small_mol_da"),
        140.0,
        880.0,
        (
            "Report atomic weight scale of small binder {key}.",
            "Check dalton bulk for purified fragment {key}.",
            "Measure molecular mass of compound construct {key}.",
        ),
    ),
    (
        "active_power",
        "W",
        ("live_watt", "active_load", "feed_draw", "stage_power"),
        25.0,
        750.0,
        (
            "Check how hard the power stage is working on channel {key}.",
            "Report live wattage draw for assembly {key}.",
            "Measure active electrical load on rack {key}.",
        ),
    ),
    (
        "pressure_bar",
        "bar",
        ("line_press", "squeeze_bar", "vessel_head", "pipe_press"),
        1.5,
        42.0,
        (
            "Check hydraulic squeeze inside valve {key}.",
            "How pressurized is accumulator line {key}?",
            "Measure pneumatic stress on cylinder {key}.",
        ),
    ),
    (
        "flow_lpm",
        "lpm",
        ("loop_rate", "pump_speed", "coolant_flow", "duct_lpm"),
        5.0,
        130.0,
        (
            "Check coolant circulation speed through loop {key}.",
            "How fast is fluid pumping past nozzle {key}?",
            "Measure volumetric liquid throughput in duct {key}.",
        ),
    ),
)

_V4E_HEADROOM_SPECS: tuple[
    tuple[
        str, str, str, str, float, float, float, float, tuple[str, ...], tuple[str, ...]
    ],
    ...,
] = (
    (
        "W",
        "active_load_w",
        "ceiling_w",
        "quiet_w",
        60.0,
        400.0,
        450.0,
        900.0,
        (
            "How much spare wattage clearance remains before cutoff on relay {key}?",
            "Calculate unused power margin below ceiling for bank {key}.",
            "Determine remaining load slack before trip on panel {key}.",
            "Check power reserve left before overload on module {key}.",
            "Find available electrical margin below rated limit on rack {key}.",
            "How much wattage slack remains before tripping fuse {key}?",
        ),
        (
            "How far above rated ceiling is current load on bank {key}?",
            "Compute wattage overshoot past cutoff on relay {key}.",
            "Determine excess power draw beyond trip limit on panel {key}.",
        ),
    ),
    (
        "W",
        "bus_draw_w",
        "trip_max_w",
        "park_draw_w",
        50.0,
        380.0,
        420.0,
        850.0,
        (
            "Measure remaining wattage room before tripping unit {key}.",
            "Check spare electrical capacity below max limit on channel {key}.",
            "Calculate unused power budget before thermal trip on bay {key}.",
            "Report available load clearance before cutoff on station {key}.",
        ),
        (
            "Measure power draw excess above trip ceiling on channel {key}.",
            "How much does live wattage exceed rated capacity on bay {key}?",
        ),
    ),
    (
        "bar",
        "valve_bar",
        "burst_cap_bar",
        "vent_bar",
        5.0,
        24.0,
        28.0,
        60.0,
        (
            "Check remaining pressure margin before relief valve cutoff on pipe {key}.",
            "How much hydraulic headroom stays below burst ceiling on valve {key}?",
            "Calculate unused bar clearance before overpressure on tank {key}.",
        ),
        (
            "Compute hydraulic pressure overshoot above burst ceiling on pipe {key}.",
            "How far past relief pressure is vessel {key}?",
        ),
    ),
    (
        "degC",
        "inner_temp_c",
        "trip_temp_c",
        "room_temp_c",
        25.0,
        65.0,
        75.0,
        125.0,
        (
            "Determine remaining thermal margin before shutdown on module {key}.",
            "How much temperature clearance remains below thermal trip on bay {key}?",
            "Check heat headroom below safe ceiling on stage {key}.",
        ),
        (
            "Compute thermal overshoot past shutdown ceiling on module {key}.",
            "How far above safe temperature limit is stage {key}?",
        ),
    ),
    (
        "lpm",
        "used_lpm",
        "pump_cap_lpm",
        "bypass_lpm",
        10.0,
        80.0,
        90.0,
        180.0,
        (
            "Find unused coolant flow headroom below pump ceiling on loop {key}.",
            "How much volumetric flow reserve stays below max capacity on duct {key}?",
        ),
        ("Calculate coolant flow excess above rated pump ceiling on loop {key}.",),
    ),
)

# Rung 19 (v4g): Procedural 3-column same-unit semantic-role stem pools
# (0% overlap with Gate 0 headroom_crossed columns, _V4_EVAL_COL_NAMES, S1..S6,
# and all 4 declarative packs). Combining 12 x 12 x 12 x 7 = 12,096 distinct
# 3-column same-unit triples forces role binding by semantic stem rather than
# memorizing 5 fixed column names or column positions.
_V4G_HEADROOM_UNIT_SPECS: tuple[
    tuple[
        str,
        str,
        float,
        float,
        float,
        float,
        tuple[str, ...],
        tuple[str, ...],
    ],
    ...,
] = (
    (
        "W",
        "w",
        50.0,
        400.0,
        440.0,
        900.0,
        (
            "How much spare wattage clearance remains before cutoff on relay {key}?",
            "Calculate unused power margin below ceiling for bank {key}.",
            "Determine remaining load slack before trip on panel {key}.",
            "Check power reserve left before overload on module {key}.",
            "Find available electrical margin below rated limit on rack {key}.",
            "Measure remaining wattage room before tripping unit {key}.",
            "Report available load clearance below safe limit on bay {key}.",
        ),
        (
            "How far above rated ceiling is current load on bank {key}?",
            "Compute wattage overshoot past cutoff on relay {key}.",
            "Determine excess power draw beyond trip limit on panel {key}.",
            "How much does running wattage exceed rated capacity on bay {key}?",
        ),
    ),
    (
        "bar",
        "bar",
        5.0,
        24.0,
        28.0,
        64.0,
        (
            "Check remaining pressure margin before relief cutoff on pipe {key}.",
            "How much hydraulic headroom stays below safe ceiling on valve {key}?",
            "Calculate unused bar clearance before overpressure on tank {key}.",
        ),
        (
            "Compute hydraulic pressure overshoot above safe ceiling on pipe {key}.",
            "How far past relief pressure is vessel {key}?",
            "How much does operating pressure exceed safe limit on duct {key}?",
        ),
    ),
    (
        "degC",
        "c",
        20.0,
        65.0,
        75.0,
        130.0,
        (
            "Determine remaining thermal margin before shutdown on module {key}.",
            "How much temperature clearance remains below thermal trip on bay {key}?",
            "Check heat headroom below safe ceiling on stage {key}.",
        ),
        (
            "Compute thermal overshoot past shutdown ceiling on module {key}.",
            "How far above safe temperature limit is stage {key}?",
        ),
    ),
    (
        "lpm",
        "lpm",
        10.0,
        80.0,
        92.0,
        185.0,
        (
            "Find unused coolant flow headroom below pump ceiling on loop {key}.",
            "How much volumetric flow reserve stays below max capacity on duct {key}?",
        ),
        (
            "Calculate coolant flow excess above rated pump ceiling on loop {key}.",
            "How far past pump capacity is circulation flow on duct {key}?",
        ),
    ),
    (
        "kPa",
        "kpa",
        40.0,
        180.0,
        210.0,
        460.0,
        (
            "Calculate remaining pneumatic headroom below ceiling on vessel {key}.",
            "How much kPa clearance remains before cutoff on chamber {key}?",
        ),
        (
            "Compute pneumatic overshoot past safety limit on chamber {key}.",
            "How far above max rating is pressure on vessel {key}?",
        ),
    ),
    (
        "A",
        "a",
        4.0,
        28.0,
        34.0,
        80.0,
        (
            "Check remaining amperage headroom below breaker limit on feed {key}.",
            "How much current margin stays below cutoff rating on line {key}?",
        ),
        (
            "Compute amperage overshoot above breaker limit on feed {key}.",
            "How far past rated current ceiling is line {key}?",
        ),
    ),
    (
        "V",
        "v",
        12.0,
        110.0,
        135.0,
        280.0,
        (
            "Determine remaining voltage clearance below safe ceiling on bus {key}.",
            "How much potential margin remains below max limit on rail {key}?",
        ),
        (
            "Compute voltage overshoot above rated ceiling on rail {key}.",
            "How far past safe voltage limit is bus {key}?",
        ),
    ),
)

_V4G_CUR_ROLE_STEMS: tuple[str, ...] = (
    "active_draw",
    "live_usage",
    "burn",
    "curr_load",
    "measured",
    "running",
    "actual_draw",
    "demand",
    "operating",
    "present",
    "working",
    "drawn",
)
_V4G_CAP_ROLE_STEMS: tuple[str, ...] = (
    "max_limit",
    "ceiling",
    "quota",
    "safe_cap",
    "trip_max",
    "burst_cap",
    "cutoff_cap",
    "upper_cap",
    "peak_limit",
    "hard_limit",
    "allow_max",
    "nominal_cap",
)
_V4G_DIST_ROLE_STEMS: tuple[str, ...] = (
    "idle_floor",
    "ambient",
    "baseline",
    "reserve_buf",
    "min_tare",
    "quiet",
    "park_draw",
    "quiescent",
    "no_load",
    "sleep_base",
    "resting",
    "floor_base",
)
_V4G_FORBIDDEN_HEADROOM_COLS: frozenset[str] = frozenset(
    {
        "live_draw_w",
        "trip_ceil_w",
        "standby_w",
        "gauge_bar",
        "rupture_bar",
        "idle_bar",
        "draw_w",
        "rated_cap_w",
    }
)


def _sample_v4g_headroom_spec(
    rng: random.Random,
) -> tuple[
    str,
    str,
    str,
    str,
    float,
    float,
    float,
    float,
    tuple[str, ...],
    tuple[str, ...],
]:
    """Procedurally sample a 3-column same-unit (current, capacity, distractor) role triple."""
    unit, sfx, lo_a, hi_a, lo_b, hi_b, headroom_tpls, overshoot_tpls = rng.choice(
        _V4G_HEADROOM_UNIT_SPECS
    )
    blocked = _V4_EVAL_COL_NAMES | _V4G_FORBIDDEN_HEADROOM_COLS
    for _ in range(100):
        cur_col = f"{rng.choice(_V4G_CUR_ROLE_STEMS)}_{sfx}"
        cap_col = f"{rng.choice(_V4G_CAP_ROLE_STEMS)}_{sfx}"
        dist_col = f"{rng.choice(_V4G_DIST_ROLE_STEMS)}_{sfx}"
        if (
            len({cur_col, cap_col, dist_col}) == 3
            and cur_col not in blocked
            and cap_col not in blocked
            and dist_col not in blocked
        ):
            return (
                unit,
                cur_col,
                cap_col,
                dist_col,
                lo_a,
                hi_a,
                lo_b,
                hi_b,
                headroom_tpls,
                overshoot_tpls,
            )
    raise AssertionError("failed to sample disjoint v4g 3-column headroom triple")


_V4E_RATE_CAPACITY_SPECS: tuple[
    tuple[
        str,
        str,
        str,
        str,
        str,
        str,
        tuple[str, ...],
        tuple[str, ...],
    ],
    ...,
] = (
    (
        "J",
        "W",
        "bank_j",
        "cap_j",
        "draw_rate_w",
        "efflux_w",
        (
            "How many seconds remain before full saturation on energy bank {key}?",
            "Calculate remaining duration before energy buffer saturation on {key}.",
            "Report time left before capacitor bank {key} hits saturation.",
        ),
        (
            "How many seconds remain before saturation on energy bank {key} given {sym}?",
            "Calculate remaining duration before buffer saturation on {key} using {sym}.",
            "Report time left before capacitor bank {key} saturates at {sym}.",
        ),
    ),
    (
        "J",
        "W",
        "reservoir_j",
        "ceiling_j",
        "sink_rate_w",
        "intake_rate_w",
        (
            "How much time remains before thermal reservoir {key} reaches saturation?",
            "Compute duration left before heat store {key} hits full capacity.",
            "Determine remaining time before reservoir {key} saturates.",
        ),
        (
            "How much time remains before reservoir {key} reaches saturation at {sym}?",
            "Compute duration left before heat store {key} hits capacity given {sym}.",
            "Determine remaining time before reservoir {key} saturates using {sym}.",
        ),
    ),
    (
        "Wh",
        "W",
        "pack_wh",
        "rated_wh",
        "load_rate_w",
        "discharge_w",
        (
            "How long remains before storage pack {key} reaches saturation?",
            "Calculate remaining time before module pack {key} hits full rating.",
        ),
        (
            "How long remains before storage pack {key} reaches saturation given {sym}?",
            "Calculate remaining time before module pack {key} saturates at {sym}.",
        ),
    ),
    (
        "J",
        "W",
        "core_j",
        "safe_j",
        "flux_w",
        "bleed_rate_w",
        (
            "Report remaining duration until accumulator core {key} saturates.",
            "How much time is left before core buffer {key} fills completely?",
        ),
        (
            "Report remaining duration until accumulator core {key} saturates at {sym}.",
            "How much time is left before core buffer {key} fills given {sym}?",
        ),
    ),
)

_V4E_ONEHOP_MUL_SPECS: tuple[
    tuple[
        str,
        str,
        str,
        tuple[str, ...],
        tuple[str, ...],
        float,
        float,
        float,
        float,
        tuple[str, ...],
    ],
    ...,
] = (
    (
        "power_av",
        "A",
        "V",
        ("branch_amp", "feed_curr", "line_amps", "coil_amp"),
        ("rail_volt", "supply_v", "node_pot", "line_volt"),
        2.0,
        40.0,
        12.0,
        240.0,
        (
            "Calculate combined electrical output across feed {ka} linked with rail {kb}.",
            "Compute live wattage delivery for channel {ka} paired with node {kb}.",
            "Measure real electrical drive combining line {ka} and bus {kb}.",
            "Compute power in W for line {ka} paired with bus {kb}.",
            "Determine total wattage throughput on harness {ka} coupled to {kb}.",
            "Evaluate electrical power in W combining feed {ka} with supply {kb}.",
            "Find live electrical juice flow across branch {ka} and rail {kb}.",
            "Compute product wattage for current feed {ka} paired with voltage bus {kb}.",
        ),
    ),
    (
        "energy_ws",
        "W",
        "s",
        ("stage_w", "drive_watt", "pulse_w"),
        ("pulse_sec", "window_s", "hold_sec"),
        15.0,
        400.0,
        2.0,
        120.0,
        (
            "Determine total energy delivered by unit {ka} over duration {kb}.",
            "Compute cumulative joule output for stage {ka} paired with pulse {kb}.",
            "Calculate total work in J combining power feed {ka} and hold {kb}.",
            "Measure total electrical energy across channel {ka} and window {kb}.",
        ),
    ),
)


def _build_v4_idiom_unit_grounding(
    *,
    branch_idx: int,
    world_seed: int,
    rng: random.Random,
) -> tuple[str, IrProgram, str, SchemaSpec, BackendRegistry, tuple[str, ...]]:
    """Build an additive train-only crossed relational & idiom-to-unit skeleton."""
    proc_names: set[str] = set()
    proc_keys: set[str] = set()

    def _fresh_table_name(suffix_pool: tuple[str, ...] | None = None) -> str:
        for _ in range(200):
            sfx = (
                rng.choice(suffix_pool)
                if suffix_pool is not None
                else rng.choice(_PROC_TABLE_NOUNS)
            )
            cand = f"{rng.choice(_PROC_TABLE_PREFIXES)}_{sfx}"
            if cand not in proc_names and cand not in _V4_EVAL_TABLE_NAMES:
                proc_names.add(cand)
                return cand
        fallback = f"proc_idiom_{rng.randint(1000, 9999)}"
        proc_names.add(fallback)
        return fallback

    def _fresh_key_col() -> str:
        cands = [k for k in _PROC_KEY_COLS if k not in proc_keys]
        kc = rng.choice(cands) if cands else f"rec_k{len(proc_keys)}"
        proc_keys.add(kc)
        return kc

    sub_roll = rng.random()

    # Sub-regime A (22%): single-column idiom grounded strictly by [unit] tag
    if sub_roll < 0.22:
        fam_name, unit, col_pool, lo, hi, tpls = rng.choice(_V4E_SINGLE_UNIT_IDIOMS)
        t_name = _fresh_table_name()
        k_col = _fresh_key_col()
        val_col = rng.choice(col_pool)
        primary_tpl = V4TableTemplate(
            name=t_name,
            key_col=k_col,
            columns=(
                ColumnSpec(k_col, "TEXT"),
                ColumnSpec(val_col, "REAL", low=lo, high=hi, precision=2, unit=unit),
            ),
            writable=False,
            key_style=rng.choice((0, 1, 2)),
        )
        distractors: list[V4TableTemplate] = []
        n_dist = rng.choice((1, 2))
        for _ in range(n_dist):
            dt = sample_procedural_v4_table(
                rng,
                kind=rng.choice(("sci", "aux")),
                used_names=proc_names,
                used_key_cols=proc_keys,
                reserved_names=_V4_EVAL_TABLE_NAMES,
                reserved_col_names=_V4_EVAL_COL_NAMES,
            )
            kept_cols = tuple(
                c for c in dt.columns if c.name == dt.key_col or c.unit != unit
            )
            if len(kept_cols) < 2:
                alt_u = "pct" if unit != "pct" else "ms"
                kept_cols = (
                    ColumnSpec(dt.key_col, "TEXT"),
                    ColumnSpec(
                        "aux_reading",
                        "REAL",
                        low=1.0,
                        high=99.0,
                        precision=2,
                        unit=alt_u,
                    ),
                )
            distractors.append(
                V4TableTemplate(
                    name=dt.name,
                    key_col=dt.key_col,
                    columns=kept_cols,
                    writable=dt.writable,
                    key_style=dt.key_style,
                )
            )
        bundle = build_v4_world_bundle(
            split="train",
            world_seed=world_seed,
            rng=rng,
            primary_tables=(primary_tpl, *distractors),
            include_fts=False,
            include_repo=False,
            num_total_tables=1 + len(distractors),
        )
        tbl = bundle.schema.table_map()[t_name]
        key = bundle.table_keys[t_name][0]
        prompt = rng.choice(tpls).format(key=key)
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(key),
                    fields=(val_col,),
                ),
                Emit(fields=(RegRef("r0", val_col),)),
            )
        )
        return (
            prompt,
            prog,
            f"v4_idiom_unit_grounding:single_{fam_name}",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    # Sub-regime B (28%): v4g crossed </==/> 3-column same-unit semantic-role contrast
    # Procedurally composes diverse (active, capacity, non-target distractor) same-unit
    # triples across all 3! = 6 column permutations so the model binds roles by stem.
    if sub_roll < 0.50:
        (
            unit,
            cur_col,
            cap_col,
            dist_col,
            lo_a,
            hi_a,
            lo_b,
            hi_b,
            headroom_tpls,
            overshoot_tpls,
        ) = _sample_v4g_headroom_spec(rng)
        t_name = _fresh_table_name()
        k_col = _fresh_key_col()
        rel_regime = ("below", "equal", "above")[branch_idx % 3]
        if rel_regime == "below":
            cur_lo, cur_hi, cap_lo, cap_hi = lo_a, hi_a, lo_b, hi_b
        elif rel_regime == "above":
            cur_lo, cur_hi, cap_lo, cap_hi = lo_b, hi_b, lo_a, hi_a
        else:
            eq_val = round(rng.uniform(lo_a + 10.0, hi_b - 10.0), 1)
            cur_lo, cur_hi, cap_lo, cap_hi = eq_val, eq_val, eq_val, eq_val
        cols_trio = [
            ColumnSpec(
                cur_col, "REAL", low=cur_lo, high=cur_hi, precision=2, unit=unit
            ),
            ColumnSpec(
                cap_col, "REAL", low=cap_lo, high=cap_hi, precision=2, unit=unit
            ),
            ColumnSpec(
                dist_col,
                "REAL",
                low=max(1.0, lo_a * 0.1),
                high=max(5.0, lo_a * 0.8),
                precision=2,
                unit=unit,
            ),
        ]
        rng.shuffle(cols_trio)
        primary_tpl = V4TableTemplate(
            name=t_name,
            key_col=k_col,
            columns=(ColumnSpec(k_col, "TEXT"), *cols_trio),
            writable=False,
            key_style=rng.choice((0, 1, 2)),
        )
        distractors = []
        for _ in range(rng.choice((1, 2))):
            dt = sample_procedural_v4_table(
                rng,
                kind="sci",
                used_names=proc_names,
                used_key_cols=proc_keys,
                reserved_names=_V4_EVAL_TABLE_NAMES,
                reserved_col_names=_V4_EVAL_COL_NAMES,
            )
            kept_cols = tuple(
                c for c in dt.columns if c.name == dt.key_col or c.unit != unit
            )
            if len(kept_cols) < 2:
                kept_cols = (
                    ColumnSpec(dt.key_col, "TEXT"),
                    ColumnSpec(
                        "aux_pct", "REAL", low=5.0, high=95.0, precision=2, unit="pct"
                    ),
                )
            distractors.append(
                V4TableTemplate(
                    name=dt.name,
                    key_col=dt.key_col,
                    columns=kept_cols,
                    writable=False,
                    key_style=dt.key_style,
                )
            )
        bundle = build_v4_world_bundle(
            split="train",
            world_seed=world_seed,
            rng=rng,
            primary_tables=(primary_tpl, *distractors),
            include_fts=False,
            include_repo=False,
            num_total_tables=1 + len(distractors),
        )
        tbl = bundle.schema.table_map()[t_name]
        key = bundle.table_keys[t_name][0]
        is_headroom = rng.random() < 0.55
        is_literal = rng.random() < 0.35
        if is_literal:
            # Literal "Compute X minus Y" explicitly obeys named column order (including
            # occasional pairs involving the same-unit distractor).
            if rng.random() < 0.20:
                lhs_col, rhs_col = (
                    (cap_col, dist_col) if is_headroom else (cur_col, dist_col)
                )
            elif is_headroom:
                lhs_col, rhs_col = cap_col, cur_col
            else:
                lhs_col, rhs_col = cur_col, cap_col
            sub_tag = f"headroom_lit_sub_{rel_regime}"
            prompt = f"Compute {lhs_col} minus {rhs_col} for {tbl.name} {key}."
        elif is_headroom:
            lhs_col, rhs_col = cap_col, cur_col
            sub_tag = f"headroom_sub_{rel_regime}"
            prompt = rng.choice(headroom_tpls).format(key=key)
        else:
            lhs_col, rhs_col = cur_col, cap_col
            sub_tag = f"overshoot_sub_{rel_regime}"
            prompt = rng.choice(overshoot_tpls).format(key=key)
        fields_order = tuple(c.name for c in cols_trio if c.name in (lhs_col, rhs_col))
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(key),
                    fields=fields_order,
                ),
                Calc(
                    dst=RegRef("r1"),
                    func="SUB",
                    lhs=RegRef("r0", lhs_col),
                    rhs=RegRef("r0", rhs_col),
                ),
                Emit(fields=(RegRef("r1"),)),
            )
        )
        return (
            prompt,
            prog,
            f"v4_idiom_unit_grounding:{sub_tag}",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    # Sub-regime C (18%): rate-vs-capacity contrast ("remaining" != blindly SUB)
    if sub_roll < 0.68:
        (
            cap_u,
            rate_u,
            cur_col,
            cap_col,
            rate_col,
            missing_sym,
            with_rate_tpls,
            missing_rate_tpls,
        ) = rng.choice(_V4E_RATE_CAPACITY_SPECS)
        t_name = _fresh_table_name()
        k_col = _fresh_key_col()
        has_rate = (branch_idx % 2) == 0
        is_literal = rng.random() < 0.25
        if has_rate:
            cols_rc = [
                ColumnSpec(
                    cur_col, "REAL", low=200.0, high=1200.0, precision=1, unit=cap_u
                ),
                ColumnSpec(
                    cap_col, "REAL", low=1800.0, high=4200.0, precision=1, unit=cap_u
                ),
                ColumnSpec(
                    rate_col, "REAL", low=15.0, high=140.0, precision=1, unit=rate_u
                ),
            ]
        else:
            cols_rc = [
                ColumnSpec(
                    cur_col, "REAL", low=200.0, high=1200.0, precision=1, unit=cap_u
                ),
                ColumnSpec(
                    cap_col, "REAL", low=1800.0, high=4200.0, precision=1, unit=cap_u
                ),
            ]
        primary_tpl = V4TableTemplate(
            name=t_name,
            key_col=k_col,
            columns=(ColumnSpec(k_col, "TEXT"), *cols_rc),
            writable=False,
            key_style=rng.choice((0, 1, 2)),
        )
        dt = sample_procedural_v4_table(
            rng,
            kind="sci",
            used_names=proc_names,
            used_key_cols=proc_keys,
            reserved_names=_V4_EVAL_TABLE_NAMES,
            reserved_col_names=_V4_EVAL_COL_NAMES,
        )
        kept_cols_c = tuple(
            c
            for c in dt.columns
            if c.name == dt.key_col or c.unit not in (cap_u, rate_u)
        )
        if len(kept_cols_c) < 2:
            kept_cols_c = (
                ColumnSpec(dt.key_col, "TEXT"),
                ColumnSpec(
                    "aux_pct", "REAL", low=5.0, high=95.0, precision=2, unit="pct"
                ),
            )
        dt_clean_c = V4TableTemplate(
            name=dt.name,
            key_col=dt.key_col,
            columns=kept_cols_c,
            writable=False,
            key_style=dt.key_style,
        )
        bundle = build_v4_world_bundle(
            split="train",
            world_seed=world_seed,
            rng=rng,
            primary_tables=(primary_tpl, dt_clean_c),
            include_fts=False,
            include_repo=False,
            num_total_tables=2,
        )
        tbl = bundle.schema.table_map()[t_name]
        key = bundle.table_keys[t_name][0]
        if has_rate:
            prompt = (
                f"Compute ({cap_col} - {cur_col}) / {rate_col} for {tbl.name} {key}."
                if is_literal
                else rng.choice(with_rate_tpls).format(key=key)
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(key),
                        fields=(cur_col, cap_col, rate_col),
                    ),
                    Calc(
                        dst=RegRef("r1"),
                        func="SUB",
                        lhs=RegRef("r0", cap_col),
                        rhs=RegRef("r0", cur_col),
                    ),
                    Calc(
                        dst=RegRef("r2"),
                        func="DIV",
                        lhs=RegRef("r1"),
                        rhs=RegRef("r0", rate_col),
                    ),
                    Emit(fields=(RegRef("r2"),)),
                )
            )
            sub_tag = "rate_with_col"
        else:
            prompt = (
                f"Compute ({cap_col} - {cur_col}) / {missing_sym} for {tbl.name} {key}."
                if is_literal
                else rng.choice(missing_rate_tpls).format(key=key, sym=missing_sym)
            )
            prog = IrProgram(
                ops=(HaltClarify(missing=(missing_sym,), candidate_ops=("CALC",)),)
            )
            sub_tag = "rate_missing_halt"
        return (
            prompt,
            prog,
            f"v4_idiom_unit_grounding:{sub_tag}",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    # Sub-regime D (20%): 1-hop & 2-hop cross-table physical composition ([A]*[V]->[W], [W]*[s]->[J], [A]*[V]*[s]->[J])
    if sub_roll < 0.88:
        # 25% of Sub-regime D trains 3-table 2-hop [A] * [V] * [s] -> energy [J] chains
        if rng.random() < 0.25:
            ta_name = _fresh_table_name()
            tb_name = _fresh_table_name()
            tc_name = _fresh_table_name()
            ka_col = _fresh_key_col()
            kb_col = _fresh_key_col()
            kc_col = _fresh_key_col()
            ca_name = rng.choice(("branch_amp", "feed_curr", "line_amps", "coil_amp"))
            cb_name = rng.choice(("rail_volt", "supply_v", "node_pot", "line_volt"))
            cc_name = rng.choice(("pulse_sec", "window_s", "hold_sec", "span_sec"))
            ta_tpl = V4TableTemplate(
                name=ta_name,
                key_col=ka_col,
                columns=(
                    ColumnSpec(ka_col, "TEXT"),
                    ColumnSpec(
                        ca_name, "REAL", low=2.0, high=35.0, precision=2, unit="A"
                    ),
                ),
                writable=False,
                key_style=rng.choice((0, 1, 2)),
            )
            tb_tpl = V4TableTemplate(
                name=tb_name,
                key_col=kb_col,
                columns=(
                    ColumnSpec(kb_col, "TEXT"),
                    ColumnSpec(
                        cb_name, "REAL", low=12.0, high=240.0, precision=2, unit="V"
                    ),
                ),
                writable=False,
                key_style=rng.choice((0, 1, 2)),
            )
            tc_tpl = V4TableTemplate(
                name=tc_name,
                key_col=kc_col,
                columns=(
                    ColumnSpec(kc_col, "TEXT"),
                    ColumnSpec(
                        cc_name, "REAL", low=2.0, high=90.0, precision=2, unit="s"
                    ),
                ),
                writable=False,
                key_style=rng.choice((0, 1, 2)),
            )
            bundle = build_v4_world_bundle(
                split="train",
                world_seed=world_seed,
                rng=rng,
                primary_tables=(ta_tpl, tb_tpl, tc_tpl),
                include_fts=False,
                include_repo=False,
                num_total_tables=3,
            )
            tmap = bundle.schema.table_map()
            ta_spec, tb_spec, tc_spec = tmap[ta_name], tmap[tb_name], tmap[tc_name]
            ka = bundle.table_keys[ta_name][0]
            kb = bundle.table_keys[tb_name][0]
            kc = bundle.table_keys[tc_name][0]
            tpl3 = rng.choice(
                (
                    f"Compute total electrical energy in J across {ta_spec.name} {ka}, {kb}, and linked entry {kc}.",
                    f"Calculate delivered energy combining feed {ka}, rail {kb}, and duration {kc}.",
                    f"Determine cumulative joule output for {ta_spec.name} {ka} paired with {kb} over {kc}.",
                )
            )
            prog3 = IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table=ta_spec.name,
                        key_col=ta_spec.key_col,
                        key_val=BoundLiteral(ka),
                        fields=(ca_name,),
                    ),
                    Lookup(
                        dst=RegRef("r1"),
                        table=tb_spec.name,
                        key_col=tb_spec.key_col,
                        key_val=BoundLiteral(kb),
                        fields=(cb_name,),
                    ),
                    Lookup(
                        dst=RegRef("r2"),
                        table=tc_spec.name,
                        key_col=tc_spec.key_col,
                        key_val=BoundLiteral(kc),
                        fields=(cc_name,),
                    ),
                    Calc(
                        dst=RegRef("r3"),
                        func="MUL",
                        lhs=RegRef("r0", ca_name),
                        rhs=RegRef("r1", cb_name),
                    ),
                    Calc(
                        dst=RegRef("r4"),
                        func="MUL",
                        lhs=RegRef("r3"),
                        rhs=RegRef("r2", cc_name),
                    ),
                    Emit(fields=(RegRef("r4"),)),
                )
            )
            return (
                tpl3,
                prog3,
                "v4_idiom_unit_grounding:twohop_energy_avs",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )

        (
            fam_name,
            u_a,
            u_b,
            cols_a,
            cols_b,
            lo_a,
            hi_a,
            lo_b,
            hi_b,
            tpls,
        ) = rng.choice(_V4E_ONEHOP_MUL_SPECS)
        ta_name = _fresh_table_name()
        tb_name = _fresh_table_name()
        ka_col = _fresh_key_col()
        kb_col = _fresh_key_col()
        ca_name = rng.choice(cols_a)
        cb_name = rng.choice(cols_b)
        ta_tpl = V4TableTemplate(
            name=ta_name,
            key_col=ka_col,
            columns=(
                ColumnSpec(ka_col, "TEXT"),
                ColumnSpec(ca_name, "REAL", low=lo_a, high=hi_a, precision=2, unit=u_a),
            ),
            writable=False,
            key_style=rng.choice((0, 1, 2)),
        )
        tb_tpl = V4TableTemplate(
            name=tb_name,
            key_col=kb_col,
            columns=(
                ColumnSpec(kb_col, "TEXT"),
                ColumnSpec(cb_name, "REAL", low=lo_b, high=hi_b, precision=2, unit=u_b),
            ),
            writable=False,
            key_style=rng.choice((0, 1, 2)),
        )
        dist_tpls: list[V4TableTemplate] = []
        if rng.random() < 0.7:
            dt = sample_procedural_v4_table(
                rng,
                kind="sci",
                used_names=proc_names,
                used_key_cols=proc_keys,
                reserved_names=_V4_EVAL_TABLE_NAMES,
                reserved_col_names=_V4_EVAL_COL_NAMES,
            )
            kept_cols = tuple(
                c
                for c in dt.columns
                if c.name == dt.key_col or c.unit not in (u_a, u_b)
            )
            if len(kept_cols) < 2:
                kept_cols = (
                    ColumnSpec(dt.key_col, "TEXT"),
                    ColumnSpec(
                        "aux_nm", "REAL", low=5.0, high=400.0, precision=2, unit="nM"
                    ),
                )
            dist_tpls.append(
                V4TableTemplate(
                    name=dt.name,
                    key_col=dt.key_col,
                    columns=kept_cols,
                    writable=False,
                    key_style=dt.key_style,
                )
            )
        bundle = build_v4_world_bundle(
            split="train",
            world_seed=world_seed,
            rng=rng,
            primary_tables=(ta_tpl, tb_tpl, *dist_tpls),
            include_fts=False,
            include_repo=False,
            num_total_tables=2 + len(dist_tpls),
        )
        tmap = bundle.schema.table_map()
        ta_spec, tb_spec = tmap[ta_name], tmap[tb_name]
        ka = bundle.table_keys[ta_name][0]
        kb = bundle.table_keys[tb_name][0]
        r_style = rng.random()
        if r_style < 0.20:
            prompt = f"Multiply {ta_spec.name} {ka} {ca_name} by {tb_spec.name} {kb} {cb_name}."
        elif fam_name == "power_av" and r_style < 0.40:
            prompt = f"Compute power in W for {ta_spec.name} {ka} paired with {kb}."
        else:
            prompt = rng.choice(tpls).format(ka=ka, kb=kb)
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=ta_spec.name,
                    key_col=ta_spec.key_col,
                    key_val=BoundLiteral(ka),
                    fields=(ca_name,),
                ),
                Lookup(
                    dst=RegRef("r1"),
                    table=tb_spec.name,
                    key_col=tb_spec.key_col,
                    key_val=BoundLiteral(kb),
                    fields=(cb_name,),
                ),
                Calc(
                    dst=RegRef("r2"),
                    func="MUL",
                    lhs=RegRef("r0", ca_name),
                    rhs=RegRef("r1", cb_name),
                ),
                Emit(fields=(RegRef("r2"),)),
            )
        )
        return (
            prompt,
            prog,
            f"v4_idiom_unit_grounding:onehop_{fam_name}",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    # Sub-regime E (12%): idiom thermal lookup + degK <-> degC conversion
    # Covers BOTH explicit "converting from X to Y" AND concise "in Y" / "expressed in Y".
    src_u, dst_u = ("degK", "degC") if branch_idx % 2 == 0 else ("degC", "degK")
    lo_t, hi_t = (50.0, 320.0) if src_u == "degK" else (-150.0, 95.0)
    t_name = _fresh_table_name()
    k_col = _fresh_key_col()
    col_t = "canister_k" if src_u == "degK" else "canister_c"
    primary_tpl = V4TableTemplate(
        name=t_name,
        key_col=k_col,
        columns=(
            ColumnSpec(k_col, "TEXT"),
            ColumnSpec(col_t, "REAL", low=lo_t, high=hi_t, precision=2, unit=src_u),
        ),
        writable=False,
        key_style=rng.choice((0, 1, 2)),
    )
    dt = sample_procedural_v4_table(
        rng,
        kind="sci",
        used_names=proc_names,
        used_key_cols=proc_keys,
        reserved_names=_V4_EVAL_TABLE_NAMES,
        reserved_col_names=_V4_EVAL_COL_NAMES,
    )
    kept_cols_d = tuple(
        c for c in dt.columns if c.name == dt.key_col or c.unit != src_u
    )
    if len(kept_cols_d) < 2:
        kept_cols_d = (
            dt.columns[0],
            ColumnSpec("aux_pct", "REAL", low=10.0, high=90.0, precision=1, unit="pct"),
        )
    dt_clean = V4TableTemplate(
        name=dt.name,
        key_col=dt.key_col,
        columns=kept_cols_d,
        writable=False,
        key_style=dt.key_style,
    )
    bundle = build_v4_world_bundle(
        split="train",
        world_seed=world_seed,
        rng=rng,
        primary_tables=(primary_tpl, dt_clean),
        include_fts=False,
        include_repo=False,
        num_total_tables=2,
    )
    tbl = bundle.schema.table_map()[t_name]
    key = bundle.table_keys[t_name][0]
    tpl_d = rng.choice(
        (
            f"Check thermal reading of chilled canister {key} converting from {src_u} to {dst_u}.",
            f"Report live warmth of enclosure {key} converted from {src_u} to {dst_u}.",
            f"Report how warm canister {key} is running in {dst_u}.",
            f"Check chilled enclosure {key} thermal state expressed in {dst_u}.",
            f"Inspect live heat level of chamber {key} in {dst_u}.",
        )
    )
    prog = IrProgram(
        ops=(
            Lookup(
                dst=RegRef("r0"),
                table=tbl.name,
                key_col=tbl.key_col,
                key_val=BoundLiteral(key),
                fields=(col_t,),
            ),
            Call(
                dst=RegRef("r1"),
                backend="units",
                op="CONVERT",
                args=(
                    RegRef("r0", col_t),
                    BoundLiteral(src_u),
                    BoundLiteral(dst_u),
                ),
            ),
            Emit(fields=(RegRef("r1"),)),
        )
    )
    return (
        tpl_d,
        prog,
        f"v4_idiom_unit_grounding:temp_convert_{src_u}_{dst_u}",
        bundle.schema,
        bundle.registry,
        bundle.writable_tables,
    )


def _build_v4_twohop_waypoint_nav(
    *,
    branch_idx: int,
    world_seed: int,
    rng: random.Random,
) -> tuple[str, IrProgram, str, SchemaSpec, BackendRegistry, tuple[str, ...]]:
    """Build an additive train-only 2-hop waypoint navigation skeleton over 3 tables (A, B, C)."""
    proc_names: set[str] = set()
    proc_keys: set[str] = set()

    def _fresh_tbl() -> str:
        for _ in range(200):
            cand = f"{rng.choice(_PROC_TABLE_PREFIXES)}_{rng.choice(_PROC_TABLE_NOUNS)}"
            if cand not in proc_names and cand not in _V4_EVAL_TABLE_NAMES:
                proc_names.add(cand)
                return cand
        fallback = f"proc_wp_{rng.randint(1000, 9999)}"
        proc_names.add(fallback)
        return fallback

    def _fresh_kcol() -> str:
        cands = [
            k
            for k in _PROC_KEY_COLS
            if k not in proc_keys and k not in _V4_EVAL_COL_NAMES
        ]
        kc = rng.choice(cands) if cands else f"wp_k{len(proc_keys)}"
        proc_keys.add(kc)
        return kc

    fam_name, target_u, col_pool, lo_c, hi_c, concepts = _V4H_WAYPOINT_TARGET_SPECS[
        branch_idx % len(_V4H_WAYPOINT_TARGET_SPECS)
    ]
    valid_target_cols = [c for c in col_pool if c not in _V4_EVAL_COL_NAMES]
    col_c = rng.choice(valid_target_cols)
    concept = rng.choice(concepts)

    anchor_pool = [
        spec
        for spec in _V4H_WAYPOINT_ANCHOR_COLS
        if spec[1] != target_u and spec[0] not in _V4_EVAL_COL_NAMES
    ]
    col_a, unit_a, lo_a, hi_a = rng.choice(anchor_pool)
    bridge_pool = [c for c in _V4H_WAYPOINT_BRIDGE_COLS if c not in _V4_EVAL_COL_NAMES]
    col_b = rng.choice(bridge_pool)

    name_a, name_b, name_c = _fresh_tbl(), _fresh_tbl(), _fresh_tbl()
    kcol_a, kcol_b, kcol_c = _fresh_kcol(), _fresh_kcol(), _fresh_kcol()

    tpl_a = V4TableTemplate(
        name=name_a,
        key_col=kcol_a,
        columns=(
            ColumnSpec(kcol_a, "TEXT"),
            ColumnSpec(col_a, "REAL", low=lo_a, high=hi_a, precision=2, unit=unit_a),
        ),
        writable=False,
        key_style=rng.choice((0, 1, 2)),
    )
    tpl_b = V4TableTemplate(
        name=name_b,
        key_col=kcol_b,
        columns=(
            ColumnSpec(kcol_b, "TEXT"),
            ColumnSpec(col_b, "REAL", low=10.0, high=95.0, precision=2, unit="pct"),
        ),
        writable=False,
        key_style=rng.choice((0, 1, 2)),
    )
    tpl_c = V4TableTemplate(
        name=name_c,
        key_col=kcol_c,
        columns=(
            ColumnSpec(kcol_c, "TEXT"),
            ColumnSpec(col_c, "REAL", low=lo_c, high=hi_c, precision=2, unit=target_u),
        ),
        writable=False,
        key_style=rng.choice((0, 1, 2)),
    )

    bundle = build_v4_world_bundle(
        split="train",
        world_seed=world_seed,
        rng=rng,
        primary_tables=(tpl_a, tpl_b, tpl_c),
        include_fts=False,
        include_repo=False,
        num_total_tables=3,
    )
    tmap = bundle.schema.table_map()
    ta_spec, tc_spec = tmap[name_a], tmap[name_c]
    ka = bundle.table_keys[name_a][0]
    kc = bundle.table_keys[name_c][0]

    sub_roll = rng.random()
    compat_targets = _compatible_targets(target_u)
    if sub_roll < 0.75 or (sub_roll < 0.90 and not compat_targets):
        prompt = rng.choice(_V4H_WAYPOINT_LOOKUP_TEMPLATES).format(
            concept=concept,
            ta=ta_spec.name,
            ka=ka,
            kc=kc,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tc_spec.name,
                    key_col=tc_spec.key_col,
                    key_val=BoundLiteral(kc),
                    fields=(col_c,),
                ),
                Emit(fields=(RegRef("r0", col_c),)),
            )
        )
        bkey = f"{V4_ADDITIVE_WAYPOINT_REGIME}:lookup_{fam_name}"
    elif sub_roll < 0.90:
        dst_u = rng.choice(compat_targets)
        prompt = rng.choice(_V4H_WAYPOINT_CONVERT_TEMPLATES).format(
            concept=concept,
            ta=ta_spec.name,
            ka=ka,
            kc=kc,
            dst_u=dst_u,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tc_spec.name,
                    key_col=tc_spec.key_col,
                    key_val=BoundLiteral(kc),
                    fields=(col_c,),
                ),
                Call(
                    dst=RegRef("r1"),
                    backend="units",
                    op="CONVERT",
                    args=(
                        RegRef("r0", col_c),
                        BoundLiteral(target_u),
                        BoundLiteral(dst_u),
                    ),
                ),
                Emit(fields=(RegRef("r1"),)),
            )
        )
        bkey = f"{V4_ADDITIVE_WAYPOINT_REGIME}:convert_{fam_name}_{dst_u}"
    else:
        prompt = rng.choice(_V4H_WAYPOINT_JOIN_TEMPLATES).format(
            concept=concept,
            ta=ta_spec.name,
            ka=ka,
            col_a=col_a,
            kc=kc,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=ta_spec.name,
                    key_col=ta_spec.key_col,
                    key_val=BoundLiteral(ka),
                    fields=(col_a,),
                ),
                Lookup(
                    dst=RegRef("r1"),
                    table=tc_spec.name,
                    key_col=tc_spec.key_col,
                    key_val=BoundLiteral(kc),
                    fields=(col_c,),
                ),
                Calc(
                    dst=RegRef("r2"),
                    func="MUL",
                    lhs=RegRef("r0", col_a),
                    rhs=RegRef("r1", col_c),
                ),
                Emit(fields=(RegRef("r2"),)),
            )
        )
        bkey = f"{V4_ADDITIVE_WAYPOINT_REGIME}:join_{fam_name}"

    return (
        prompt,
        prog,
        bkey,
        bundle.schema,
        bundle.registry,
        bundle.writable_tables,
    )


def _build_v4_waypath_forensics(
    *,
    branch_idx: int,
    world_seed: int,
    rng: random.Random,
) -> tuple[str, IrProgram, str, SchemaSpec, BackendRegistry, tuple[str, ...]]:
    """Build an additive train-only generic read-only Waypath forensics skeleton."""
    proc_names: set[str] = set()
    proc_keys: set[str] = set()
    comp_tpl = sample_procedural_v4_table(
        rng,
        kind="sci",
        used_names=proc_names,
        used_key_cols=proc_keys,
        reserved_names=_V4_EVAL_TABLE_NAMES,
        reserved_col_names=_V4_EVAL_COL_NAMES,
    )
    bundle = build_v4_world_bundle(
        split="train",
        world_seed=world_seed,
        rng=rng,
        primary_tables=(comp_tpl,),
        include_fts=(rng.random() < 0.30),
        include_repo=False,
        num_total_tables=1,
    )
    ent = _V4I_WAYPATH_ENTITIES[branch_idx % len(_V4I_WAYPATH_ENTITIES)]
    attr = _V4I_WAYPATH_ATTRIBUTES[
        (branch_idx // 3 + rng.randrange(4)) % len(_V4I_WAYPATH_ATTRIBUTES)
    ]
    topic = f"{ent} {attr}"
    doc_id = f"{rng.choice(_V4I_WAYPATH_DOC_PREFIXES)}-{rng.randint(100, 999)}"
    doc_id_2 = f"{rng.choice(_V4I_WAYPATH_DOC_PREFIXES)}-{rng.randint(100, 999)}"
    if doc_id_2 == doc_id:
        doc_id_2 = f"SYN-ALT-{rng.randint(100, 999)}"

    mirror_body = (
        f"Legacy datasheet note for {topic} lists a baseline envelope of 42 W "
        f"under passive bench cooling across early hardware revisions."
    )
    wp_backend = WaypathBackend(
        as_of_utc="2026-12-28T00:00:00Z",
        blocked_domains=("spam-ring-syn.example",),
        domain_tiers={"standards-syn.example": "primary"},
        snapshots=(
            {
                "doc_id": doc_id,
                "url": f"https://standards-syn.example/specs/{ent}",
                "title": f"Qualified {topic} specification",
                "published_at": "2026-11-18",
                "body": f"Qualified bench report for {topic} confirms 68 W steady rating.",
            },
            {
                "doc_id": doc_id_2,
                "url": f"https://mirror1-syn.example/notes/{ent}",
                "title": f"{topic} archive copy",
                "published_at": "2021-04-12",
                "body": mirror_body,
            },
            {
                "doc_id": f"{doc_id_2}-M",
                "url": f"https://mirror2-syn.example/notes/{ent}?utm_source=feed",
                "title": f"{topic} mirror copy",
                "published_at": "2021-04-13",
                "body": mirror_body,
            },
        ),
    )

    backends_list = [wp_backend, UnitsBackend(), SympyBackend(), StateBackend({})]
    if "fts" in {b.name for b in bundle.registry._backends.values()}:
        backends_list.append(bundle.registry.get("fts"))
    reg = BackendRegistry(tuple(backends_list))

    t0 = bundle.schema.tables[0]
    k0 = bundle.table_keys[t0.name][0]
    unit_cols = _any_unit_cols(t0)

    roll = rng.random()
    if roll < 0.28:
        # 28%: waypath.COUNT (including 20% zero-hit ungroundable topics)
        if rng.random() < 0.20:
            q_topic = f"{rng.choice(_V4I_WAYPATH_UNGROUNDABLE_ENTITIES)} {attr}"
            bkey = f"{V4_ADDITIVE_WAYPATH_REGIME}:count_zero"
        else:
            q_topic = topic
            bkey = f"{V4_ADDITIVE_WAYPATH_REGIME}:count_dedup"
        prompt = rng.choice(_V4I_WAYPATH_COUNT_TEMPLATES).format(topic=q_topic)
        prog = IrProgram(
            ops=(
                Call(
                    dst=RegRef("r0"),
                    backend="waypath",
                    op="COUNT",
                    args=(BoundLiteral(q_topic),),
                ),
                Emit(fields=(RegRef("r0"),)),
            )
        )
    elif roll < 0.56:
        # 28%: waypath.SEARCH
        prompt = rng.choice(_V4I_WAYPATH_SEARCH_TEMPLATES).format(topic=topic)
        prog = IrProgram(
            ops=(
                Call(
                    dst=RegRef("r0"),
                    backend="waypath",
                    op="SEARCH",
                    args=(BoundLiteral(topic),),
                ),
                Emit(fields=(RegRef("r0"),)),
            )
        )
        bkey = f"{V4_ADDITIVE_WAYPATH_REGIME}:search"
    elif roll < 0.76:
        # 20%: waypath.GET_DOC
        prompt = rng.choice(_V4I_WAYPATH_GETDOC_TEMPLATES).format(doc_id=doc_id)
        prog = IrProgram(
            ops=(
                Call(
                    dst=RegRef("r0"),
                    backend="waypath",
                    op="GET_DOC",
                    args=(BoundLiteral(doc_id),),
                ),
                Emit(fields=(RegRef("r0"),)),
            )
        )
        bkey = f"{V4_ADDITIVE_WAYPATH_REGIME}:get_doc"
    elif roll < 0.88 and unit_cols:
        # 12%: companion SQLite LOOKUP + units.CONVERT while backend waypath is declared
        col = rng.choice(unit_cols)
        compat = _compatible_targets(col.unit)
        if compat:
            dst_u = rng.choice(compat)
            prompt = f"Convert {t0.name} {k0} {col.name} from {col.unit} to {dst_u}."
            prog = IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table=t0.name,
                        key_col=t0.key_col,
                        key_val=BoundLiteral(k0),
                        fields=(col.name,),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="units",
                        op="CONVERT",
                        args=(
                            RegRef("r0", col.name),
                            BoundLiteral(col.unit),
                            BoundLiteral(dst_u),
                        ),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            )
            bkey = f"{V4_ADDITIVE_WAYPATH_REGIME}:companion_units"
        else:
            prompt = f"Look up {col.name} for {t0.name} {k0}."
            prog = IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table=t0.name,
                        key_col=t0.key_col,
                        key_val=BoundLiteral(k0),
                        fields=(col.name,),
                    ),
                    Emit(fields=(RegRef("r0", col.name),)),
                )
            )
            bkey = f"{V4_ADDITIVE_WAYPATH_REGIME}:companion_lookup"
    else:
        # 12%: read-only waypath write refusal (OUT_OF_SCOPE) or HALT_RESIDUAL
        if rng.random() < 0.50:
            prompt = rng.choice(_V4I_WAYPATH_WRITE_REFUSAL_TEMPLATES).format(
                topic=topic, doc_id=doc_id
            )
            prog = IrProgram(ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),))
            bkey = f"{V4_ADDITIVE_WAYPATH_REGIME}:readonly_refusal"
        else:
            from klab.corpus.logic_v2 import RESIDUAL_MODIFIER_FAMILIES

            fam_spans = rng.choice(tuple(RESIDUAL_MODIFIER_FAMILIES["train"].values()))
            span = rng.choice(fam_spans)
            col_name = (
                unit_cols[0].name
                if unit_cols
                else next(c.name for c in t0.columns if c.name != t0.key_col)
            )
            prompt = f"Look up {t0.name} {k0} {col_name} {span}."
            prog = IrProgram(ops=(HaltResidual(span=span),))
            bkey = f"{V4_ADDITIVE_WAYPATH_REGIME}:halt_residual"

    return prompt, prog, bkey, bundle.schema, reg, ()


def build_v4_fk_link_lines(
    *,
    regime: str,
    world_schema: SchemaSpec,
    prompt: str,
    program: IrProgram,
    rng: random.Random,
) -> tuple[str, ...]:
    """Generate schema-grounded ``link <a> -> <b> (<rel>)`` metadata lines for train headers.

    Derives edges from real multi-table ``LOOKUP`` join chains and declared foreign-key /
    key columns whenever present. For single-table queries embedded in multi-table schemas,
    anchors companion edges from the active queried table using each target table's actual
    ``key_col`` instead of shuffling unrelated pairs with synthetic relation strings.
    """
    tables = world_schema.tables
    if len(tables) < 2:
        return ()
    tmap = {t.name: t for t in tables}
    names = [t.name for t in tables]
    edges: list[tuple[str, str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()

    def _add_edge(src: str, dst: str, rel: str) -> None:
        if src == dst or (src, dst) in seen_pairs:
            return
        seen_pairs.add((src, dst))
        edges.append((src, dst, rel))

    # 1. Explicit 2-hop waypoint chain: anchor -> bridge -> target
    if regime == V4_ADDITIVE_WAYPOINT_REGIME and len(tables) >= 3:
        anchor = next((t.name for t in tables if t.name in prompt), names[0])
        target_lookups = [op.table for op in program.ops if isinstance(op, Lookup)]
        target = next(
            (tn for tn in reversed(target_lookups) if tn != anchor), names[-1]
        )
        bridges = [tn for tn in names if tn not in (anchor, target)]
        if bridges:
            bridge = bridges[0]
            _add_edge(anchor, bridge, tmap[bridge].key_col)
            _add_edge(bridge, target, tmap[target].key_col)
        else:
            _add_edge(anchor, target, tmap[target].key_col)
        return format_fk_link_lines(edges, names)

    # 2. Real multi-table LOOKUP join chain in program order
    lookup_tables: list[str] = []
    for op in program.ops:
        if (
            isinstance(op, Lookup)
            and op.table in tmap
            and op.table not in lookup_tables
        ):
            lookup_tables.append(op.table)
    if len(lookup_tables) >= 2:
        for i in range(len(lookup_tables) - 1):
            src, dst = lookup_tables[i], lookup_tables[i + 1]
            _add_edge(src, dst, tmap[dst].key_col)

    # 3. Declared foreign-key columns (non-key TEXT col matching another table's key_col)
    for t_src in tables:
        for col in t_src.columns:
            if col.name == t_src.key_col or col.col_type != "TEXT":
                continue
            for t_dst in tables:
                if t_dst.name != t_src.name and col.name == t_dst.key_col:
                    _add_edge(t_src.name, t_dst.name, col.name)

    # 4. If no multi-table join or FK column was present, anchor from the active queried table
    #    (or first table) to companion tables using the target table's real key_col.
    if not edges:
        anchor = (
            lookup_tables[0]
            if lookup_tables
            else next(
                (
                    op.table
                    for op in program.ops
                    if isinstance(op, ProposeWrite) and op.table in tmap
                ),
                names[0],
            )
        )
        companions = [tn for tn in names if tn != anchor]
        n_edges = (
            1 if len(companions) == 1 else rng.choice((1, min(2, len(companions))))
        )
        for dst in companions[:n_edges]:
            _add_edge(anchor, dst, tmap[dst].key_col)

    return format_fk_link_lines(edges, names)


# --- 6. Regime Builders (12 Balanced Regimes) -------------------------------


def build_v4_regime(
    *,
    regime: V4RegimeName,
    domain: DomainSpec,
    branch_idx: int,
    world_seed: int,
    rng: random.Random,
    split: str,
    oov_byte_symbol_fraction: float = 0.0,
) -> tuple[str, IrProgram, str, SchemaSpec, BackendRegistry, tuple[str, ...]]:
    """Build one complete v4 prompt + IR + multi-table SchemaSpec + BackendRegistry."""
    from klab.corpus.logic_compiler import (
        _build_out_of_scope,
        default_domains,
        schema_for_keys,
    )
    from klab.corpus.logic_v2 import RESIDUAL_MODIFIER_FAMILIES
    from klab.corpus.logic_v3 import (
        build_fabric_registry,
        build_v3_regime,
    )

    target_split = split if split in ("train", "validation", "final") else "train"
    # Exclude cnc_spindles in v4 retention strictly to preserve 0% column overlap
    # with external pack fixtures (spindle_heads.limit_nm collides with assay limit_nm).
    v3_domain = (
        default_domains()[branch_idx % len(default_domains())]
        if domain.schema.schema_id == "cnc_spindles"
        else domain
    )

    # Regimes 11 & 12: exact v3 single-table & multi-turn retention (all 8 v3 regimes!)
    if regime == "v4_v3_multiturn_retention":
        v3_reg, repo_specs, state_handle = build_fabric_registry(
            target_split, world_seed, rng
        )
        mt_choices = (
            "fabric_multiturn_state",
            "fabric_multiturn_state",
            "fabric_propose_write",
            "fabric_halt_clarify",
            "fabric_halt_residual",
            "fabric_out_of_scope",
        )
        sub_reg = mt_choices[branch_idx % len(mt_choices)]
        sub_branch = (
            (branch_idx // len(mt_choices)) * 2 + (branch_idx % 2)
            if target_split == "train" and sub_reg == "fabric_multiturn_state"
            else (
                branch_idx // len(mt_choices) if target_split == "train" else branch_idx
            )
        )
        prompt, prog, bkey, active_keys = build_v3_regime(
            regime=sub_reg,  # type: ignore[arg-type]
            domain=v3_domain,
            branch_idx=sub_branch,
            rng=rng,
            split=target_split,
            repo_specs=repo_specs,
            state_handle=state_handle,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )
        from dataclasses import replace as _dc_replace

        w_schema = schema_for_keys(v3_domain, active_keys, target_split, rng)
        w_schema = SchemaSpec(
            schema_id=w_schema.schema_id,
            tables=tuple(_dc_replace(t, writable=True) for t in w_schema.tables),
        )
        # Rung 11: co-occur backend fts(SEARCH, GET_DOC, COUNT) alongside backend state(GET)
        # on 50% of train multiturn_state items (plus direct "Read state handle ..." phrasing)
        # so packs exposing both backends never route state.GET to fts.GET_DOC.
        if (
            target_split == "train"
            and sub_reg == "fabric_multiturn_state"
            and sub_branch % 2 == 0
        ):
            fts_be = _cached_v4_fts_backend("train")
            v3_reg = BackendRegistry(
                (
                    v3_reg.get("units"),
                    v3_reg.get("sympy"),
                    v3_reg.get("repo"),
                    fts_be,
                    v3_reg.get("state"),
                )
            )
            if sub_branch % 4 == 0:
                state_prompt_tpls = (
                    f"Read state handle {state_handle}.",
                    f"Load state handle {state_handle} and emit its value.",
                )
                prompt = state_prompt_tpls[(sub_branch // 4) % len(state_prompt_tpls)]
                prog = IrProgram(
                    ops=(
                        Call(
                            dst=RegRef("r0"),
                            backend="state",
                            op="GET",
                            args=(BoundLiteral(state_handle),),
                        ),
                        Emit(fields=(RegRef("r0"),)),
                    )
                )
                bkey = "state_get_with_fts"
        return (
            prompt,
            prog,
            f"v4_ret_{bkey}",
            w_schema,
            v3_reg,
            (w_schema.tables[0].name,),
        )

    if regime == "v4_v3_single_table_retention":
        from dataclasses import replace as _dc_replace

        v3_reg, repo_specs, state_handle = build_fabric_registry(
            target_split, world_seed, rng
        )
        v3_choices = (
            "fabric_units_sqlite",
            "fabric_sympy_sqlite",
            "fabric_repo_sqlite",
            "fabric_propose_write",
            "fabric_halt_residual",
            "fabric_out_of_scope",
        )
        sub_reg = v3_choices[branch_idx % len(v3_choices)]
        sub_branch = (
            branch_idx // len(v3_choices) if target_split == "train" else branch_idx
        )
        prompt, prog, bkey, active_keys = build_v3_regime(
            regime=sub_reg,  # type: ignore[arg-type]
            domain=v3_domain,
            branch_idx=sub_branch,
            rng=rng,
            split=target_split,
            repo_specs=repo_specs,
            state_handle=state_handle,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )
        w_schema = schema_for_keys(v3_domain, active_keys, target_split, rng)
        w_schema = SchemaSpec(
            schema_id=w_schema.schema_id,
            tables=tuple(_dc_replace(t, writable=True) for t in w_schema.tables),
        )
        return (
            prompt,
            prog,
            f"v4_v3_{bkey}",
            w_schema,
            v3_reg,
            (w_schema.tables[0].name,),
        )

    # Rung 14: strictly additive train-only crossed relational & idiom curriculum
    # (zero carve-out from explicit multi-table regimes; 0% change to val/final/v3).
    if regime == V4_ADDITIVE_IDIOM_REGIME:
        if target_split != "train":
            raise ValueError("v4_idiom_unit_grounding is strictly train-only")
        return _build_v4_idiom_unit_grounding(
            branch_idx=branch_idx,
            world_seed=world_seed,
            rng=rng,
        )

    if regime == V4_ADDITIVE_WAYPOINT_REGIME:
        if target_split != "train":
            raise ValueError("v4_twohop_waypoint_nav is strictly train-only")
        return _build_v4_twohop_waypoint_nav(
            branch_idx=branch_idx,
            world_seed=world_seed,
            rng=rng,
        )

    if regime == V4_ADDITIVE_WAYPATH_REGIME:
        if target_split != "train":
            raise ValueError("v4_waypath_forensics is strictly train-only")
        return _build_v4_waypath_forensics(
            branch_idx=branch_idx,
            world_seed=world_seed,
            rng=rng,
        )

    if regime == V4_ADDITIVE_CODE_REGIME:
        if target_split != "train":
            raise ValueError("v4_code_airlock is strictly train-only")
        return build_v4_code_airlock(
            branch_idx=branch_idx,
            world_seed=world_seed,
            rng=rng,
        )

    # Helper to pick split-disjoint templates:
    # Train uses procedural 672-table generator (zero (table, key_col) memorization);
    # validation & final stay pinned to the exact Rung 9 static split-disjoint pools.
    if target_split == "train":
        proc_names: set[str] = set()
        proc_keys: set[str] = set()
        sci_tpls = (
            sample_procedural_v4_table(
                rng,
                kind="sci",
                used_names=proc_names,
                used_key_cols=proc_keys,
                reserved_names=_V4_EVAL_TABLE_NAMES,
                reserved_col_names=_V4_EVAL_COL_NAMES,
            ),
        )
        wr_tpls = (
            sample_procedural_v4_table(
                rng,
                kind="writable",
                used_names=proc_names,
                used_key_cols=proc_keys,
                reserved_names=_V4_EVAL_TABLE_NAMES,
                reserved_col_names=_V4_EVAL_COL_NAMES,
            ),
        )
        aux_tpls = (
            sample_procedural_v4_table(
                rng,
                kind="aux",
                used_names=proc_names,
                used_key_cols=proc_keys,
                reserved_names=_V4_EVAL_TABLE_NAMES,
                reserved_col_names=_V4_EVAL_COL_NAMES,
            ),
        )
    else:
        sci_tpls = _V4_SCI_TABLES[target_split]
        wr_tpls = _V4_WRITABLE_TABLES[target_split]
        aux_tpls = _V4_AUX_TABLES[target_split]

    if regime == "v4_multitable_lookup":
        t_a = sci_tpls[branch_idx % len(sci_tpls)]
        t_b = aux_tpls[branch_idx % len(aux_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_a, t_b),
            include_fts=(branch_idx % 2 == 0),
            include_repo=(branch_idx % 2 == 1),
        )
        tmap = bundle.schema.table_map()
        ta_spec, tb_spec = tmap[t_a.name], tmap[t_b.name]
        ka = bundle.table_keys[t_a.name][0]
        kb = bundle.table_keys[t_b.name][0]
        ca = rng.choice(_numeric_cols(ta_spec)).name
        cb = rng.choice(_numeric_cols(tb_spec)).name
        sub = branch_idx % 3
        if sub == 0:
            # Clean single-table lookup on a table in a 2-4 table header
            tpls = (
                f"Report {ta_spec.name} {ka} {ca}.",
                f"Look up {ta_spec.name} {ka} {ca}.",
                f"Read {ca} for {ta_spec.key_col} {ka} from {ta_spec.name}.",
                f"Fetch {ta_spec.name} {ta_spec.key_col} {ka} {ca}.",
            )
            prompt = tpls[branch_idx % len(tpls)]
            prog = IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table=ta_spec.name,
                        key_col=ta_spec.key_col,
                        key_val=BoundLiteral(ka),
                        fields=(ca,),
                    ),
                    Emit(fields=(RegRef("r0", ca),)),
                )
            )
            return (
                prompt,
                prog,
                "v4_mt_single_lookup",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        if sub == 1:
            # Two-field lookup from one table in a multi-table schema
            cols2 = [c.name for c in _numeric_cols(ta_spec)[:2]]
            prompt = f"Report {ta_spec.name} {ka} {cols2[0]} and {cols2[1]}."
            prog = IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table=ta_spec.name,
                        key_col=ta_spec.key_col,
                        key_val=BoundLiteral(ka),
                        fields=(cols2[0], cols2[1]),
                    ),
                    Emit(fields=(RegRef("r0", cols2[0]), RegRef("r0", cols2[1]))),
                )
            )
            return (
                prompt,
                prog,
                "v4_mt_two_field_lookup",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        # Cross-table join + CALC (MUL or RATIO)
        op_fn = "MUL" if (branch_idx // 3) % 2 == 0 else "RATIO"
        if op_fn == "MUL":
            prompt = f"Multiply {ta_spec.name} {ka} {ca} by {tb_spec.name} {kb} {cb}."
        else:
            prompt = f"Compute the ratio of {ta_spec.name} {ka} {ca} to {tb_spec.name} {kb} {cb}."
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=ta_spec.name,
                    key_col=ta_spec.key_col,
                    key_val=BoundLiteral(ka),
                    fields=(ca,),
                ),
                Lookup(
                    dst=RegRef("r1"),
                    table=tb_spec.name,
                    key_col=tb_spec.key_col,
                    key_val=BoundLiteral(kb),
                    fields=(cb,),
                ),
                Calc(
                    dst=RegRef("r2"),
                    func=op_fn,  # type: ignore[arg-type]
                    lhs=RegRef("r0", ca),
                    rhs=RegRef("r1", cb),
                ),
                Emit(fields=(RegRef("r2"),)),
            )
        )
        return (
            prompt,
            prog,
            f"v4_mt_join_{op_fn.lower()}",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    if regime == "v4_multitable_units_sci":
        t_sci = sci_tpls[branch_idx % len(sci_tpls)]
        t_aux = aux_tpls[branch_idx % len(aux_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_sci, t_aux),
            include_fts=(branch_idx % 2 == 0),
            include_repo=(branch_idx % 2 == 1),
        )
        tmap = bundle.schema.table_map()
        # 75% scientific molarity/concentration/dose/Da, 25% physics units on multi-table
        use_sci = (branch_idx % 4) != 3
        tbl = tmap[t_sci.name] if use_sci else tmap[t_aux.name]
        ucols = _sci_unit_cols(tbl) if use_sci else _any_unit_cols(tbl)
        col = ucols[branch_idx % len(ucols)]
        targets = _compatible_targets(col.unit)
        dst_u = targets[(branch_idx // len(ucols)) % len(targets)]
        key = bundle.table_keys[tbl.name][0]
        if target_split == "train":
            tpls = (
                f"Convert {tbl.name} {key} {col.name} from {col.unit} to {dst_u}.",
                f"Convert {tbl.name} {key} {col.name} from {col.unit} into {dst_u}.",
                f"Express {tbl.name} {key} {col.name} in {dst_u} starting from {col.unit}.",
                f"Convert {col.name} for {tbl.name} {tbl.key_col} {key} from {col.unit} to {dst_u}.",
            )
            prompt = tpls[(branch_idx // 4) % len(tpls)]
        else:
            tpls = (
                f"Convert {tbl.name} {key} {col.name} from {col.unit} to {dst_u}.",
                f"Express {tbl.name} {key} {col.name} in {dst_u} starting from {col.unit}.",
                f"Convert {col.name} for {tbl.name} {tbl.key_col} {key} from {col.unit} to {dst_u}.",
            )
            prompt = tpls[branch_idx % len(tpls)]
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(key),
                    fields=(col.name,),
                ),
                Call(
                    dst=RegRef("r1"),
                    backend="units",
                    op="CONVERT",
                    args=(
                        RegRef("r0", col.name),
                        BoundLiteral(col.unit),
                        BoundLiteral(dst_u),
                    ),
                ),
                Emit(fields=(RegRef("r1"),)),
            )
        )
        return (
            prompt,
            prog,
            f"v4_units:{col.unit}_to_{dst_u}",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    if regime == "v4_multitable_sympy":
        t_a = sci_tpls[branch_idx % len(sci_tpls)]
        t_b = aux_tpls[branch_idx % len(aux_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_a, t_b),
            include_fts=(branch_idx % 2 == 0),
            include_repo=(branch_idx % 2 == 1),
        )
        tmap = bundle.schema.table_map()
        tbl = tmap[t_a.name] if branch_idx % 2 == 0 else tmap[t_b.name]
        ncols = _numeric_cols(tbl)
        k1, k2 = bundle.table_keys[tbl.name][0], bundle.table_keys[tbl.name][1]
        sub = branch_idx % 3
        if sub == 0:
            # EXACT_RATIO either across two columns on one row OR across two keys on same column
            if (branch_idx // 3) % 2 == 0 and len(ncols) >= 2:
                c1, c2 = ncols[0].name, ncols[1].name
                prompt = f"Compute the exact ratio of {tbl.name} {k1} {c1} to {c2}."
                prog = IrProgram(
                    ops=(
                        Lookup(
                            dst=RegRef("r0"),
                            table=tbl.name,
                            key_col=tbl.key_col,
                            key_val=BoundLiteral(k1),
                            fields=(c1, c2),
                        ),
                        Call(
                            dst=RegRef("r1"),
                            backend="sympy",
                            op="EXACT_RATIO",
                            args=(RegRef("r0", c1), RegRef("r0", c2)),
                        ),
                        Emit(fields=(RegRef("r1"),)),
                    )
                )
            else:
                c1 = ncols[0].name
                prompt = f"Compute the exact ratio of {tbl.name} {k1} {c1} to {tbl.name} {k2} {c1}."
                prog = IrProgram(
                    ops=(
                        Lookup(
                            dst=RegRef("r0"),
                            table=tbl.name,
                            key_col=tbl.key_col,
                            key_val=BoundLiteral(k1),
                            fields=(c1,),
                        ),
                        Lookup(
                            dst=RegRef("r1"),
                            table=tbl.name,
                            key_col=tbl.key_col,
                            key_val=BoundLiteral(k2),
                            fields=(c1,),
                        ),
                        Call(
                            dst=RegRef("r2"),
                            backend="sympy",
                            op="EXACT_RATIO",
                            args=(RegRef("r0", c1), RegRef("r1", c1)),
                        ),
                        Emit(fields=(RegRef("r2"),)),
                    )
                )
            return (
                prompt,
                prog,
                "v4_sympy_ratio",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        if sub == 1:
            c1 = ncols[0].name
            a_coef = rng.randint(2, 6)
            b_coef = rng.randint(3, 25)
            prompt = f"Solve {a_coef} * x + {b_coef} = {c1} for {tbl.name} {k1}."
            prog = IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(k1),
                        fields=(c1,),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="sympy",
                        op="SOLVE_LINEAR",
                        args=(
                            BoundLiteral(a_coef),
                            BoundLiteral(b_coef),
                            RegRef("r0", c1),
                        ),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            )
            return (
                prompt,
                prog,
                "v4_sympy_linear",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        c1 = ncols[0].name
        a_coef = rng.randint(1, 3)
        b_coef = rng.randint(1, 5)
        c_coef = rng.randint(2, 9)
        prompt = f"Evaluate {a_coef} * x^2 + {b_coef} * x + {c_coef} at x = {tbl.name} {k1} {c1}."
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(k1),
                    fields=(c1,),
                ),
                Call(
                    dst=RegRef("r1"),
                    backend="sympy",
                    op="POLY_EVAL",
                    args=(
                        BoundLiteral(a_coef),
                        BoundLiteral(b_coef),
                        BoundLiteral(c_coef),
                        RegRef("r0", c1),
                    ),
                ),
                Emit(fields=(RegRef("r1"),)),
            )
        )
        return (
            prompt,
            prog,
            "v4_sympy_poly",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    if regime == "v4_fts_standalone":
        t_a = sci_tpls[branch_idx % len(sci_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_a,),
            include_fts=True,
            include_repo=False,
        )
        doc_id, _topic, _yr, qterm, _body = bundle.fts_docs[
            branch_idx % len(bundle.fts_docs)
        ]
        sub = branch_idx % 3
        fts_tpl_idx = branch_idx // 3 if target_split == "train" else branch_idx
        if sub == 0:
            tpls = (
                f"Search fts literature abstracts for {qterm}.",
                f"Search fts for {qterm}.",
                f"Query fts documents matching {qterm}.",
            )
            prompt = tpls[fts_tpl_idx % len(tpls)]
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="fts",
                        op="SEARCH",
                        args=(BoundLiteral(qterm),),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            return (
                prompt,
                prog,
                "v4_fts_search",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        if sub == 1:
            tpls = (
                f"Count fts documents matching {qterm}.",
                f"How many fts records mention {qterm}?",
                f"Report fts match count for {qterm}.",
            )
            prompt = tpls[fts_tpl_idx % len(tpls)]
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="fts",
                        op="COUNT",
                        args=(BoundLiteral(qterm),),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            return (
                prompt,
                prog,
                "v4_fts_count",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        tpls = (
            f"Fetch fts document {doc_id}.",
            f"Retrieve full fts record {doc_id}.",
        )
        prompt = tpls[fts_tpl_idx % len(tpls)]
        prog = IrProgram(
            ops=(
                Call(
                    dst=RegRef("r0"),
                    backend="fts",
                    op="GET_DOC",
                    args=(BoundLiteral(doc_id),),
                ),
                Emit(fields=(RegRef("r0"),)),
            )
        )
        return (
            prompt,
            prog,
            "v4_fts_get_doc",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    if regime == "v4_fts_cross_backend":
        t_sci = sci_tpls[branch_idx % len(sci_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_sci,),
            include_fts=True,
            include_repo=False,
        )
        tbl = bundle.schema.table_map()[t_sci.name]
        key = bundle.table_keys[tbl.name][0]
        ucol = _sci_unit_cols(tbl)[branch_idx % len(_sci_unit_cols(tbl))]
        dst_u = _compatible_targets(ucol.unit)[0]
        _doc_id, _topic, _yr, qterm, _body = bundle.fts_docs[
            branch_idx % len(bundle.fts_docs)
        ]
        if branch_idx % 2 == 0:
            prompt = (
                f"Convert {tbl.name} {key} {ucol.name} from {ucol.unit} to {dst_u} "
                f"and search fts for {qterm}."
            )
            prog = IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(key),
                        fields=(ucol.name,),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="units",
                        op="CONVERT",
                        args=(
                            RegRef("r0", ucol.name),
                            BoundLiteral(ucol.unit),
                            BoundLiteral(dst_u),
                        ),
                    ),
                    Call(
                        dst=RegRef("r2"),
                        backend="fts",
                        op="SEARCH",
                        args=(BoundLiteral(qterm),),
                    ),
                    Emit(fields=(RegRef("r1"), RegRef("r2"))),
                )
            )
            return (
                prompt,
                prog,
                "v4_fts_plus_units",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        prompt = f"Multiply fts count for {qterm} by {tbl.name} {key} {ucol.name}."
        prog = IrProgram(
            ops=(
                Call(
                    dst=RegRef("r0"),
                    backend="fts",
                    op="COUNT",
                    args=(BoundLiteral(qterm),),
                ),
                Lookup(
                    dst=RegRef("r1"),
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(key),
                    fields=(ucol.name,),
                ),
                Calc(
                    dst=RegRef("r2"),
                    func="MUL",
                    lhs=RegRef("r0"),
                    rhs=RegRef("r1", ucol.name),
                ),
                Emit(fields=(RegRef("r2"),)),
            )
        )
        return (
            prompt,
            prog,
            "v4_fts_count_mul_sql",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    if regime == "v4_multitable_repo":
        t_aux = aux_tpls[branch_idx % len(aux_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_aux,),
            include_fts=False,
            include_repo=True,
        )
        spec = bundle.repo_specs[branch_idx % len(bundle.repo_specs)]
        sym = spec.symbols[
            (branch_idx // max(1, len(bundle.repo_specs))) % len(spec.symbols)
        ]
        tbl = bundle.schema.table_map()[t_aux.name]
        key = bundle.table_keys[tbl.name][0]
        col = _numeric_cols(tbl)[0]
        sub = branch_idx % 4 if target_split == "train" else branch_idx % 3
        if sub == 0:
            if target_split == "train":
                grep_tpls = (
                    f"Count occurrences of {sym} in {spec.path}.",
                    f"Count how many lines in {spec.path} match {sym}.",
                    f"Report repo grep count for {sym} in {spec.path}.",
                    f"Find the number of {sym} matches inside {spec.path}.",
                )
                prompt = grep_tpls[(branch_idx // 4) % len(grep_tpls)]
            else:
                prompt = f"Count occurrences of {sym} in {spec.path}."
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="repo",
                        op="GREP_COUNT",
                        args=(BoundLiteral(spec.path), BoundLiteral(sym)),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            return (
                prompt,
                prog,
                "v4_repo_grep",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        if sub == 3:
            line_tpls = (
                f"Count total lines in {spec.path}.",
                f"Report line count of {spec.path}.",
                f"Measure file length in lines for {spec.path}.",
            )
            prompt = line_tpls[(branch_idx // 4) % len(line_tpls)]
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="repo",
                        op="LINE_COUNT",
                        args=(BoundLiteral(spec.path),),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            return (
                prompt,
                prog,
                "v4_repo_line_count",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        if sub == 1:
            prompt = f"Multiply repo grep hits for {sym} in {spec.path} by {tbl.name} {key} {col.name}."
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="repo",
                        op="GREP_COUNT",
                        args=(BoundLiteral(spec.path), BoundLiteral(sym)),
                    ),
                    Lookup(
                        dst=RegRef("r1"),
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(key),
                        fields=(col.name,),
                    ),
                    Calc(
                        dst=RegRef("r2"),
                        func="MUL",
                        lhs=RegRef("r0"),
                        rhs=RegRef("r1", col.name),
                    ),
                    Emit(fields=(RegRef("r2"),)),
                )
            )
            return (
                prompt,
                prog,
                "v4_repo_mul_sql",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        ucols = _any_unit_cols(tbl)
        ucol = ucols[0]
        dst_u = _compatible_targets(ucol.unit)[0]
        prompt = (
            f"Count occurrences of {sym} in {spec.path} and "
            f"convert {tbl.name} {key} {ucol.name} from {ucol.unit} to {dst_u}."
        )
        prog = IrProgram(
            ops=(
                Call(
                    dst=RegRef("r0"),
                    backend="repo",
                    op="GREP_COUNT",
                    args=(BoundLiteral(spec.path), BoundLiteral(sym)),
                ),
                Lookup(
                    dst=RegRef("r1"),
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(key),
                    fields=(ucol.name,),
                ),
                Call(
                    dst=RegRef("r2"),
                    backend="units",
                    op="CONVERT",
                    args=(
                        RegRef("r1", ucol.name),
                        BoundLiteral(ucol.unit),
                        BoundLiteral(dst_u),
                    ),
                ),
                Emit(fields=(RegRef("r0"), RegRef("r2"))),
            )
        )
        return (
            prompt,
            prog,
            "v4_repo_plus_units",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    if regime == "v4_multitable_propose_write":
        t_wr = wr_tpls[branch_idx % len(wr_tpls)]
        t_ro = sci_tpls[branch_idx % len(sci_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_wr, t_ro),
            include_fts=(branch_idx % 2 == 0),
            include_repo=(branch_idx % 2 == 1),
        )
        tbl = bundle.schema.table_map()[t_wr.name]
        key = bundle.table_keys[tbl.name][0]
        col = _numeric_cols(tbl)[branch_idx % len(_numeric_cols(tbl))]
        sub = branch_idx % 3
        if sub == 0:
            new_val = rng.randint(20, 450)
            tpls = (
                f"Propose setting {tbl.name} {key} {col.name} to {new_val}.",
                f"Stage a dry-run write setting {tbl.name} {key} {col.name} to {new_val}.",
            )
            prompt = tpls[branch_idx % len(tpls)]
            prog = IrProgram(
                ops=(
                    ProposeWrite(
                        table=tbl.name,
                        key_col=tbl.key_col,
                        key_val=BoundLiteral(key),
                        field=col.name,
                        value=BoundLiteral(new_val),
                    ),
                )
            )
            return (
                prompt,
                prog,
                "v4_write_literal",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        delta = rng.randint(5, 40)
        if sub == 1:
            prompt = (
                f"Propose updating {tbl.name} {key} {col.name} to {col.name} + {delta}."
            )
            op_fn = "ADD"
        else:
            prompt = f"Propose lowering {tbl.name} {key} {col.name} by {delta}."
            op_fn = "SUB"
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(key),
                    fields=(col.name,),
                ),
                Calc(
                    dst=RegRef("r1"),
                    func=op_fn,
                    lhs=RegRef("r0", col.name),
                    rhs=BoundLiteral(delta),
                ),  # type: ignore[arg-type]
                ProposeWrite(
                    table=tbl.name,
                    key_col=tbl.key_col,
                    key_val=BoundLiteral(key),
                    field=col.name,
                    value=RegRef("r1"),
                ),
            )
        )
        return (
            prompt,
            prog,
            f"v4_write_{op_fn.lower()}",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    if regime == "v4_multitable_halt_clarify":
        t_a = sci_tpls[branch_idx % len(sci_tpls)]
        t_b = aux_tpls[branch_idx % len(aux_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_a, t_b),
            include_fts=(branch_idx % 2 == 0),
            include_repo=(branch_idx % 2 == 1),
        )
        tbl = bundle.schema.table_map()[t_a.name if branch_idx % 2 == 0 else t_b.name]
        key = bundle.table_keys[tbl.name][0]
        col = _numeric_cols(tbl)[0].name
        if (branch_idx // 2) % 2 == 0:
            if target_split == "train" and rng.random() < 0.50:
                from klab.corpus.logic_compiler import sample_train_missing_symbol

                sym = sample_train_missing_symbol(v3_domain, rng)
            else:
                sym = _V4_MISSING_SYMBOLS[target_split][
                    branch_idx % len(_V4_MISSING_SYMBOLS[target_split])
                ]
            tpls = (
                f"Compute {tbl.name} {key} {col} minus {sym}.",
                f"Multiply {tbl.name} {key} {col} by {sym}.",
                f"Divide {tbl.name} {key} {col} by {sym}.",
            )
            prompt = tpls[branch_idx % len(tpls)]
            prog = IrProgram(
                ops=(HaltClarify(missing=(sym,), candidate_ops=("CALC",)),)
            )
            return (
                prompt,
                prog,
                f"v4_clarify_sym:{sym}",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        tpls = (
            (
                f"Report {col} from {tbl.name} for that earlier batch.",
                f"Look up {col} from {tbl.name} for the selected unit.",
                f"Report {col} from {tbl.name} for that lead specimen.",
                f"Fetch {col} from {tbl.name} for the prior run.",
            )
            if target_split == "train"
            else (
                f"Report {col} from {tbl.name} for that earlier batch.",
                f"Look up {col} from {tbl.name} for the selected unit.",
            )
        )
        prompt = tpls[branch_idx % len(tpls)]
        prog = IrProgram(
            ops=(HaltClarify(missing=(tbl.key_col,), candidate_ops=("LOOKUP",)),)
        )
        return (
            prompt,
            prog,
            "v4_clarify_missing_key",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    if regime == "v4_multitable_halt_residual":
        t_a = sci_tpls[branch_idx % len(sci_tpls)]
        t_b = aux_tpls[branch_idx % len(aux_tpls)]
        bundle = build_v4_world_bundle(
            split=target_split,
            world_seed=world_seed,
            rng=rng,
            primary_tables=(t_a, t_b),
            include_fts=True,
            include_repo=True,
        )
        fams = tuple(RESIDUAL_MODIFIER_FAMILIES[target_split].items())
        sub = branch_idx % 4 if target_split == "train" else branch_idx % 3
        if sub == 0:
            # SQLite / unit conversion residual constraint
            tbl = bundle.schema.table_map()[t_a.name]
            key = bundle.table_keys[tbl.name][0]
            ucol = _sci_unit_cols(tbl)[0]
            dst_u = _compatible_targets(ucol.unit)[0]
            _, spans = fams[branch_idx % len(fams)]
            span = rng.choice(spans)
            prompt = f"Convert {tbl.name} {key} {ucol.name} from {ucol.unit} to {dst_u} {span}."
            prog = IrProgram(ops=(HaltResidual(span=span),))
            return (
                prompt,
                prog,
                "v4_residual_units",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        if sub == 1:
            # FTS residual constraint
            _doc_id, _topic, _yr, qterm, _body = bundle.fts_docs[
                branch_idx % len(bundle.fts_docs)
            ]
            span = rng.choice(_V4_FTS_RESIDUAL_SPANS[target_split])
            prompt = f"Search fts documents for {qterm} {span}."
            prog = IrProgram(ops=(HaltResidual(span=span),))
            return (
                prompt,
                prog,
                "v4_residual_fts",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        if sub == 3:
            # Plain multi-table lookup with unmapped residual filter
            tbl = bundle.schema.table_map()[
                t_a.name if branch_idx % 2 == 0 else t_b.name
            ]
            key = bundle.table_keys[tbl.name][0]
            col = _numeric_cols(tbl)[0].name
            _, spans = fams[branch_idx % len(fams)]
            span = rng.choice(spans)
            prompt = f"Report {tbl.name} {key} {col} {span}."
            prog = IrProgram(ops=(HaltResidual(span=span),))
            return (
                prompt,
                prog,
                "v4_residual_lookup",
                bundle.schema,
                bundle.registry,
                bundle.writable_tables,
            )
        # Repo residual constraint
        spec = bundle.repo_specs[branch_idx % len(bundle.repo_specs)]
        _, spans = fams[branch_idx % len(fams)]
        span = rng.choice(spans)
        prompt = f"Count lines in {spec.path} {span}."
        prog = IrProgram(ops=(HaltResidual(span=span),))
        return (
            prompt,
            prog,
            "v4_residual_repo",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )

    # v4_multitable_out_of_scope
    t_a = sci_tpls[branch_idx % len(sci_tpls)]
    bundle = build_v4_world_bundle(
        split=target_split,
        world_seed=world_seed,
        rng=rng,
        primary_tables=(t_a,),
        include_fts=(branch_idx % 2 == 0),
        include_repo=(branch_idx % 2 == 1),
    )
    if target_split == "train" and branch_idx % 3 == 0:
        from klab.ir import OutOfScope

        oos_q, oos_c = _V4_TRAIN_MULTITABLE_OOS[
            (branch_idx // 3) % len(_V4_TRAIN_MULTITABLE_OOS)
        ]
        return (
            oos_q,
            IrProgram(ops=(OutOfScope(unknown_concept=oos_c),)),
            f"v4_mt_oos:{oos_c}",
            bundle.schema,
            bundle.registry,
            bundle.writable_tables,
        )
    prompt, prog, bkey, _ = _build_out_of_scope(
        v3_domain, branch_idx, rng, split=target_split
    )
    return (
        prompt,
        prog,
        f"v4_{bkey}",
        bundle.schema,
        bundle.registry,
        bundle.writable_tables,
    )


# --- 7. De-Biased v4 Waymark Negatives & Minimal Pairs ----------------------


def _domain_for_v4_skeleton(sk: CompiledSkeleton, fallback: DomainSpec) -> DomainSpec:
    """Build a schema-faithful proxy DomainSpec for ``sk`` so v3 negative/pair helpers never emit absent tables."""
    from dataclasses import replace

    if not sk.schema.tables:
        return fallback
    tmap = sk.schema.table_map()
    if fallback.table.name in tmap:
        return fallback
    target_tbl = sk.schema.tables[0]
    for op in sk.program.ops:
        if isinstance(op, Lookup) and op.table in tmap:
            target_tbl = tmap[op.table]
            break
        if isinstance(op, ProposeWrite) and op.table in tmap:
            target_tbl = tmap[op.table]
            break
    ncols = [c for c in target_tbl.columns if c.name != target_tbl.key_col]
    metric_a = ncols[0].name if ncols else target_tbl.key_col
    metric_b = ncols[1].name if len(ncols) >= 2 else metric_a
    aux_metric = ncols[2].name if len(ncols) >= 3 else metric_b
    key_prefix = "VAL"
    if target_tbl.row_keys:
        first_k = target_tbl.row_keys[0]
        pfx = "".join(ch for ch in first_k if ch.isalpha())[:3]
        if pfx:
            key_prefix = pfx
    return replace(
        fallback,
        schema=sk.schema,
        table=target_tbl,
        key_prefix=key_prefix,
        entity_noun=target_tbl.key_col.replace("_", " "),
        metric_a=metric_a,
        metric_b=metric_b,
        aux_metric=aux_metric,
    )


_BIT4_OP_FLIP: dict[str, str] = {
    "ADD": "SUB",
    "SUB": "ADD",
    "MUL": "DIV",
    "DIV": "MUL",
    "RATIO": "MUL",
    "CMP": "SUB",
}


def _parse_calc_trace_operands(
    sk: CompiledSkeleton,
) -> list[tuple[str, float, float, float]]:
    """Extract ``(func, lhs_val, rhs_val, result_val)`` for each CALC step in ``sk.trace``."""
    out: list[tuple[str, float, float, float]] = []
    for step in sk.trace.steps:
        if step.op != "CALC" or ":" not in step.detail:
            continue
        func, _, raw_args = step.detail.partition(":")
        parts = raw_args.split(",")
        if len(parts) != 2:
            continue
        try:
            out.append((func, float(parts[0]), float(parts[1]), float(step.result)))
        except ValueError:
            continue
    return out


def _eval_calc_pair(func: str, lhs: float, rhs: float) -> float | None:
    """Evaluate a binary CALC op for coincidence filtering; returns None on division by zero."""
    if func == "ADD":
        return lhs + rhs
    if func == "SUB":
        return lhs - rhs
    if func == "MUL":
        return lhs * rhs
    if func in ("DIV", "RATIO"):
        if rhs == 0.0:
            return None
        return lhs / rhs
    if func == "CMP":
        if lhs > rhs:
            return 1.0
        if lhs < rhs:
            return -1.0
        return 0.0
    return None


def _v4_bit4_logic_corruptions(
    sk: CompiledSkeleton,
    rng: random.Random,
) -> list[tuple[IrProgram, bool, bool, bool, bool]]:
    """Build matched-structure O=(1,1,1,0) executable logic corruptions for Calc & units.CONVERT.

    Generates balanced procedural hard negatives covering:
    - ``wrong_op``: flip ADD<->SUB, MUL<->DIV, RATIO->MUL, CMP->SUB keeping identical schema/registers.
    - ``swapped_operand``: swap (lhs, rhs) on non-commutative SUB/DIV/RATIO.
    - ``omitted_convert``: drop ``CALL(backend=units, op=CONVERT, ...)`` and emit raw register.

    Filters out numerically coincident mutations (e.g. ``a + 0 == a - 0``, ``a - a == 0``,
    ``a * 1 == a / 1``, or division by zero on operand swap) using ``sk.trace.steps``.
    """
    ops = list(sk.program.ops)
    calc_vals = _parse_calc_trace_operands(sk)
    corruptions: list[tuple[IrProgram, bool, bool, bool, bool]] = []

    # 1. Calc wrong_op and swapped_operand
    calc_pos = 0
    for idx, op in enumerate(ops):
        if isinstance(op, Calc):
            vals = calc_vals[calc_pos] if calc_pos < len(calc_vals) else None
            calc_pos += 1
            if op.func not in _BIT4_OP_FLIP:
                continue
            flip_func = _BIT4_OP_FLIP[op.func]
            flip_distinct = True
            if vals is not None:
                _, lv, rv, gold_res = vals
                alt_res = _eval_calc_pair(flip_func, lv, rv)
                if alt_res is None or abs(alt_res - gold_res) <= 1e-9:
                    flip_distinct = False
            if flip_distinct:
                flipped_ops = list(ops)
                flipped_ops[idx] = Calc(
                    dst=op.dst,
                    func=flip_func,  # type: ignore[arg-type]
                    lhs=op.lhs,
                    rhs=op.rhs,
                )
                corruptions.append(
                    (IrProgram(ops=tuple(flipped_ops)), True, True, True, False)
                )
            if op.func in ("SUB", "DIV", "RATIO") and op.lhs != op.rhs:
                swap_distinct = True
                if vals is not None:
                    _, lv, rv, gold_res = vals
                    swap_res = _eval_calc_pair(op.func, rv, lv)
                    if swap_res is None or abs(swap_res - gold_res) <= 1e-9:
                        swap_distinct = False
                if swap_distinct:
                    swapped_ops = list(ops)
                    swapped_ops[idx] = Calc(
                        dst=op.dst,
                        func=op.func,
                        lhs=op.rhs,
                        rhs=op.lhs,
                    )
                    corruptions.append(
                        (IrProgram(ops=tuple(swapped_ops)), True, True, True, False)
                    )

    # 2. units.CONVERT omitted_convert (emit raw pre-conversion register directly)
    for idx, op in enumerate(ops):
        if (
            isinstance(op, Call)
            and op.backend == "units"
            and op.op == "CONVERT"
            and len(op.args) == 3
            and isinstance(op.args[0], RegRef)
        ):
            src_ref = op.args[0]
            prefix = ops[:idx]
            # Cover both `EMIT(r0. <col>)` / `EMIT(r1)` AND bare `EMIT(r0)` after single-field LOOKUP.
            if prefix and isinstance(prefix[0], Lookup) and len(prefix) == 1:
                emit_ref = src_ref if rng.random() < 0.50 else prefix[0].dst
                corruptions.append(
                    (
                        IrProgram(ops=(*prefix, Emit(fields=(emit_ref,)))),
                        True,
                        True,
                        True,
                        False,
                    )
                )
            elif prefix:
                emit_ref = (
                    src_ref
                    if rng.random() < 0.65
                    else (prefix[0].dst if isinstance(prefix[0], Lookup) else src_ref)
                )
                omit_ops = (
                    (*prefix, Emit(fields=(emit_ref,)))
                    if emit_ref == src_ref
                    else (prefix[0], Emit(fields=(emit_ref,)))
                )
                corruptions.append((IrProgram(ops=omit_ops), True, True, True, False))
            break

    return corruptions


def waymark_negative_for_v4_skeleton(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    *,
    split: str = "train",
    waymark_gate_bits: int = 4,
) -> tuple[IrProgram, bool, bool, bool, bool]:
    """Generate a matched-structure v4 Waymark negative (including multi-table, Waypath & Bit-4 traps)."""
    from klab.corpus.logic_v3 import waymark_negative_for_v3_regime

    ops = sk.program.ops
    tables = sk.schema.tables
    proxy_dom = _domain_for_v4_skeleton(sk, domain)

    # 0d. Rung 26 Code-Airlock & 1-step repair matched negatives
    if sk.regime == V4_ADDITIVE_CODE_REGIME:
        return waymark_negative_for_v4_code(
            sk, rng, waymark_gate_bits=waymark_gate_bits
        )

    # 0c. Rung 23 Waypath forensics matched negatives (wrong op, wrong backend, false halt, wrong table)
    if sk.regime == V4_ADDITIVE_WAYPATH_REGIME:
        for idx, op in enumerate(ops):
            if isinstance(op, Call) and op.backend == "waypath":
                roll = rng.random()
                if waymark_gate_bits == 4 and roll < 0.35:
                    # Wrong Waypath op (COUNT <-> SEARCH, GET_DOC -> SEARCH) -> O=(1,1,1,0)
                    wrong_op = "SEARCH" if op.op in ("COUNT", "GET_DOC") else "COUNT"
                    swapped = list(ops)
                    swapped[idx] = Call(
                        dst=op.dst, backend="waypath", op=wrong_op, args=op.args
                    )
                    return IrProgram(ops=tuple(swapped)), True, True, True, False
                if (
                    waymark_gate_bits == 4
                    and roll < 0.55
                    and "backend fts(" in sk.schema_header
                    and not sk.branch_key.endswith(":count_zero")
                ):
                    # Wrong backend (waypath -> fts when both declared and non-zero) -> O=(1,1,1,0)
                    swapped = list(ops)
                    swapped[idx] = Call(
                        dst=op.dst, backend="fts", op=op.op, args=op.args
                    )
                    return IrProgram(ops=tuple(swapped)), True, True, True, False
                if waymark_gate_bits < 4 or roll < 0.78:
                    # False HALT_RESIDUAL / HALT_CLARIFY blaming "waypath" when waypath IS declared!
                    if "using waypath" in sk.prompt:
                        return (
                            IrProgram(ops=(HaltResidual(span="using waypath"),)),
                            True,
                            True,
                            False,
                            False,
                        )
                    return (
                        IrProgram(
                            ops=(
                                HaltClarify(
                                    missing=("waypath",), candidate_ops=("CALC",)
                                ),
                            )
                        ),
                        True,
                        False,
                        True,
                        False,
                    )
                if waymark_gate_bits == 4 and tables:
                    # Misrouting web query into companion SQLite LOOKUP -> O=(1,1,1,0)
                    t0 = tables[0]
                    col0 = next(
                        (c.name for c in t0.columns if c.name != t0.key_col),
                        t0.key_col,
                    )
                    q_lit = (
                        op.args[0]
                        if isinstance(op.args[0], BoundLiteral)
                        else BoundLiteral("x")
                    )
                    bad_lkp = Lookup(
                        dst=RegRef("r0"),
                        table=t0.name,
                        key_col=t0.key_col,
                        key_val=q_lit,
                        fields=(col0,),
                    )
                    return (
                        IrProgram(ops=(bad_lkp, Emit(fields=(RegRef("r0", col0),)))),
                        True,
                        True,
                        True,
                        False,
                    )
        # Companion SQLite / halt sub-branches inside v4_waypath_forensics
        if waymark_gate_bits == 4:
            bit4_cands = _v4_bit4_logic_corruptions(sk, rng)
            if bit4_cands and rng.random() < 0.60:
                return rng.choice(bit4_cands)
        return waymark_negative_for_v3_regime(
            sk, proxy_dom, rng, split=split, waymark_gate_bits=waymark_gate_bits
        )

    # 0. Rung 14 idiom-to-unit & relational Waymark matched negatives
    if sk.regime == V4_ADDITIVE_IDIOM_REGIME:
        bkey = sk.branch_key
        if "onehop_" in bkey and len(ops) == 4 and isinstance(ops[2], Calc):
            if waymark_gate_bits == 4 and rng.random() < 0.50:
                wrong_fn = rng.choice(("ADD", "SUB", "DIV"))
                bad_calc = Calc(
                    dst=ops[2].dst, func=wrong_fn, lhs=ops[2].lhs, rhs=ops[2].rhs
                )
                return (
                    IrProgram(ops=(ops[0], ops[1], bad_calc, ops[3])),
                    True,
                    True,
                    True,
                    False,
                )
            lkp0 = ops[0]
            if isinstance(lkp0, Lookup) and lkp0.fields:
                return (
                    IrProgram(ops=(lkp0, Emit(fields=(RegRef("r0", lkp0.fields[0]),)))),
                    True,
                    False,
                    True,
                    False,
                )
        if (
            waymark_gate_bits == 4
            and ("headroom_sub_" in bkey or "overshoot_sub_" in bkey)
            and len(ops) == 3
            and isinstance(ops[0], Lookup)
            and isinstance(ops[1], Calc)
        ):
            lkp0, calc1 = ops[0], ops[1]
            t_spec = sk.schema.table_map().get(lkp0.table)
            dist_cols = (
                [
                    c.name
                    for c in t_spec.columns
                    if c.name != t_spec.key_col and c.name not in lkp0.fields
                ]
                if t_spec is not None
                else []
            )
            if dist_cols and rng.random() < 0.50:
                dc = dist_cols[0]
                bad_lkp = Lookup(
                    dst=lkp0.dst,
                    table=lkp0.table,
                    key_col=lkp0.key_col,
                    key_val=lkp0.key_val,
                    fields=(dc, lkp0.fields[-1]),
                )
                bad_calc = Calc(
                    dst=calc1.dst,
                    func="SUB",
                    lhs=RegRef("r0", dc),
                    rhs=RegRef("r0", lkp0.fields[-1]),
                )
                return (
                    IrProgram(ops=(bad_lkp, bad_calc, ops[2])),
                    True,
                    True,
                    True,
                    False,
                )
            flipped = Calc(dst=calc1.dst, func="SUB", lhs=calc1.rhs, rhs=calc1.lhs)
            return IrProgram(ops=(lkp0, flipped, ops[2])), True, True, True, False
        if (
            "rate_with_col" in bkey
            and len(ops) == 4
            and isinstance(ops[0], Lookup)
            and isinstance(ops[1], Calc)
        ):
            lkp0, sub1 = ops[0], ops[1]
            bad_lkp = Lookup(
                dst=lkp0.dst,
                table=lkp0.table,
                key_col=lkp0.key_col,
                key_val=lkp0.key_val,
                fields=lkp0.fields[:2],
            )
            return (
                IrProgram(ops=(bad_lkp, sub1, Emit(fields=(RegRef("r1"),)))),
                True,
                False,
                True,
                False,
            )
        if "rate_missing_halt" in bkey and tables:
            for t0 in tables:
                num_cols = [
                    c.name
                    for c in t0.columns
                    if c.name != t0.key_col and c.col_type == "REAL"
                ]
                matched_key = next((k for k in t0.row_keys if k in sk.prompt), None)
                if len(num_cols) >= 2 and matched_key is not None:
                    prem_prog = IrProgram(
                        ops=(
                            Lookup(
                                dst=RegRef("r0"),
                                table=t0.name,
                                key_col=t0.key_col,
                                key_val=BoundLiteral(matched_key),
                                fields=(num_cols[0], num_cols[1]),
                            ),
                            Calc(
                                dst=RegRef("r1"),
                                func="SUB",
                                lhs=RegRef("r0", num_cols[1]),
                                rhs=RegRef("r0", num_cols[0]),
                            ),
                            Emit(fields=(RegRef("r1"),)),
                        )
                    )
                    return prem_prog, True, False, True, False
        if (
            "temp_convert_" in bkey
            and len(ops) == 3
            and isinstance(ops[0], Lookup)
            and ops[0].fields
        ):
            return (
                IrProgram(ops=(ops[0], Emit(fields=(RegRef("r0", ops[0].fields[0]),)))),
                True,
                False,
                True,
                False,
            )

    # 0b. Rung 20 2-hop waypoint navigation matched negatives:
    # Querying anchor Table A or bridge Table B instead of target Table C -> insufficient K.
    if sk.regime == V4_ADDITIVE_WAYPOINT_REGIME and len(tables) >= 2:
        anchor_tbl = next((t for t in tables if t.name in sk.prompt), None)
        target_tbl_name = (
            ops[1].table
            if len(ops) >= 2 and isinstance(ops[1], Lookup)
            else (ops[0].table if isinstance(ops[0], Lookup) else "")
        )
        roll = rng.random()
        if (
            roll < 0.55
            and anchor_tbl is not None
            and anchor_tbl.name != target_tbl_name
        ):
            anchor_cols = [
                c.name for c in anchor_tbl.columns if c.name != anchor_tbl.key_col
            ]
            anchor_key = next(
                (k for k in anchor_tbl.row_keys if k in sk.prompt),
                anchor_tbl.row_keys[0] if anchor_tbl.row_keys else "K-001",
            )
            if anchor_cols:
                bad_prog = IrProgram(
                    ops=(
                        Lookup(
                            dst=RegRef("r0"),
                            table=anchor_tbl.name,
                            key_col=anchor_tbl.key_col,
                            key_val=BoundLiteral(anchor_key),
                            fields=(anchor_cols[0],),
                        ),
                        Emit(fields=(RegRef("r0", anchor_cols[0]),)),
                    )
                )
                return bad_prog, True, False, True, False
        if roll < 0.80:
            bridge_tbls = [
                t
                for t in tables
                if t.name != target_tbl_name
                and (anchor_tbl is None or t.name != anchor_tbl.name)
            ]
            wrong_t = bridge_tbls[0] if bridge_tbls else tables[0]
            wrong_cols = [c.name for c in wrong_t.columns if c.name != wrong_t.key_col]
            key_val = (
                ops[0].key_val
                if isinstance(ops[0], Lookup)
                else BoundLiteral(wrong_t.row_keys[0] if wrong_t.row_keys else "K-001")
            )
            if wrong_cols:
                bad_prog = IrProgram(
                    ops=(
                        Lookup(
                            dst=RegRef("r0"),
                            table=wrong_t.name,
                            key_col=wrong_t.key_col,
                            key_val=key_val,
                            fields=(wrong_cols[0],),
                        ),
                        Emit(fields=(RegRef("r0", wrong_cols[0]),)),
                    )
                )
                return bad_prog, True, False, True, False
        if (
            ":convert_" in sk.branch_key
            and len(ops) == 3
            and isinstance(ops[0], Lookup)
            and ops[0].fields
        ):
            return (
                IrProgram(ops=(ops[0], Emit(fields=(RegRef("r0", ops[0].fields[0]),)))),
                True,
                False,
                True,
                False,
            )
        from klab.ir import OutOfScope

        return (
            IrProgram(ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),)),
            True,
            False,
            False,
            False,
        )

    # 1b. Rung 23 Bit-4 executable logic corruptions (wrong_op, swapped_operand, omitted_convert)
    if waymark_gate_bits == 4 and rng.random() < 0.40:
        bit4_cands = _v4_bit4_logic_corruptions(sk, rng)
        if bit4_cands:
            return rng.choice(bit4_cands)

    # 1. Multi-table wrong-table negative: swap LOOKUP table to a DIFFERENT table in schema
    if (
        waymark_gate_bits == 4
        and len(tables) >= 2
        and isinstance(ops[0], Lookup)
        and rng.random() < 0.35
    ):
        src_lkp = ops[0]
        other_tables = [t for t in tables if t.name != src_lkp.table]
        if other_tables:
            wrong_t = rng.choice(other_tables)
            wrong_cols = [c.name for c in wrong_t.columns if c.name != wrong_t.key_col]
            if wrong_cols:
                wrong_col = wrong_cols[0]
                wrong_lkp = Lookup(
                    dst=RegRef("r0"),
                    table=wrong_t.name,
                    key_col=wrong_t.key_col,
                    key_val=src_lkp.key_val,
                    fields=(wrong_col,),
                )
                return (
                    IrProgram(ops=(wrong_lkp, Emit(fields=(RegRef("r0", wrong_col),)))),
                    True,
                    True,
                    True,
                    False,  # op_entailment_ok=0 (wrong table/column selected!)
                )

    # 2. FTS wrong-op negative (SEARCH <-> COUNT)
    if waymark_gate_bits == 4:
        for idx, op in enumerate(ops):
            if (
                isinstance(op, Call)
                and op.backend == "fts"
                and op.op in ("SEARCH", "COUNT")
            ):
                wrong_op = "COUNT" if op.op == "SEARCH" else "SEARCH"
                swapped = list(ops)
                swapped[idx] = Call(
                    dst=op.dst, backend="fts", op=wrong_op, args=op.args
                )
                return IrProgram(ops=tuple(swapped)), True, True, True, False

    # 3. Delegate all remaining negative classes to proven v3 generator using schema-faithful proxy
    return waymark_negative_for_v3_regime(
        sk, proxy_dom, rng, split=split, waymark_gate_bits=waymark_gate_bits
    )


def _has_dual_modifier_binding_group(
    pairs: list[tuple[str, IrProgram, bool, bool, bool, bool]],
) -> bool:
    """Return True if ``pairs`` already contains a matched HALT_RESIDUAL dual-modifier binding pair."""
    by_prompt: dict[str, set[bool]] = {}
    for prompt, prog, _prov, suff, _scope, _op in pairs:
        if len(prog.ops) == 1 and isinstance(prog.ops[0], HaltResidual):
            by_prompt.setdefault(prompt, set()).add(suff)
    return any(True in vals and False in vals for vals in by_prompt.values())


def _v4_dual_modifier_binding_group(
    sk: CompiledSkeleton,
    rng: random.Random,
    *,
    split: str,
) -> list[tuple[str, IrProgram, bool, bool, bool, bool]]:
    """Build a balanced 4-triple dual-modifier per-span binding group independent of regime weights."""
    from klab.corpus.logic_v2 import (
        RESIDUAL_MODIFIER_FAMILIES,
        sample_train_residual_span,
    )
    from klab.corpus.logic_v3 import _WAYMARK_DUAL_MODIFIER_TEMPLATES

    def _sample_span() -> str:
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

    m1 = _sample_span()
    m2 = "weighted by reciprocal sensor age"
    for _ in range(16):
        cand = _sample_span()
        if cand != m1 and m1 not in cand and cand not in m1:
            m2 = cand
            break
    if m2 == m1:
        m2 = (
            "excluding readings above 3 sigma"
            if m1 != "excluding readings above 3 sigma"
            else "weighted by reciprocal sensor age"
        )
    tpl_app1_ign2, tpl_ign1_app2 = rng.choice(_WAYMARK_DUAL_MODIFIER_TEMPLATES[split])
    p_app1_ign2 = tpl_app1_ign2.format(prompt=sk.prompt, m1=m1, m2=m2)
    p_ign1_app2 = tpl_ign1_app2.format(prompt=sk.prompt, m1=m1, m2=m2)
    halt_m1 = IrProgram(ops=(HaltResidual(span=m1),))
    halt_m2 = IrProgram(ops=(HaltResidual(span=m2),))
    return [
        (p_app1_ign2, halt_m1, True, True, True, True),
        (p_app1_ign2, halt_m2, True, False, True, False),
        (p_ign1_app2, halt_m1, True, False, True, False),
        (p_ign1_app2, halt_m2, True, True, True, True),
    ]


def waymark_minimal_pairs_for_v4_skeleton(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    *,
    split: str = "train",
    waymark_gate_bits: int = 4,
) -> list[tuple[str, IrProgram, bool, bool, bool, bool]]:
    """De-biased v4 Waymark minimal pairs preserving 100% of Rung 7a/7b semantic controls.

    Preserves benign multi-clause framing, uniform front/middle/end residual placement,
    single-modifier XOR polarity, and a floored 50/50 balanced dual-modifier per-span
    binding volume independent of transducer regime percentages, while balancing
    Branch 4 with a matching benign executable positive so executable-plan sufficiency
    priors do not drift downward on multi-clause prompts.
    """
    from dataclasses import replace

    from klab.corpus.logic_v3 import (
        _WAYMARK_BENIGN_CLAUSES,
        waymark_minimal_pairs_for_v3_skeleton,
    )

    proxy_dom = _domain_for_v4_skeleton(sk, domain)
    if sk.regime in (
        V4_ADDITIVE_IDIOM_REGIME,
        V4_ADDITIVE_WAYPATH_REGIME,
        V4_ADDITIVE_CODE_REGIME,
    ) and isinstance(sk.program.ops[0], (HaltClarify, HaltResidual, OutOfScope)):
        return []
    if sk.regime == V4_ADDITIVE_CODE_REGIME:
        # Pair executable code plans with a second matched negative + optional dual-modifier floor
        pairs: list[tuple[str, IrProgram, bool, bool, bool, bool]] = []
        if waymark_gate_bits == 4 and rng.random() < 0.50:
            neg_prog, np_ok, ns_ok, nsc_ok, no_ok = waymark_negative_for_v4_code(
                sk, rng, waymark_gate_bits=waymark_gate_bits
            )
            pairs.append((sk.prompt, neg_prog, np_ok, ns_ok, nsc_ok, no_ok))
        if rng.random() < 0.25:
            pairs.extend(_v4_dual_modifier_binding_group(sk, rng, split=split))
        return pairs
    if sk.regime in (
        "v4_multitable_lookup",
        "v4_multitable_units_sci",
        "v4_multitable_sympy",
        "v4_fts_standalone",
        "v4_fts_cross_backend",
        "v4_multitable_repo",
        "v4_multitable_propose_write",
        V4_ADDITIVE_IDIOM_REGIME,
        V4_ADDITIVE_WAYPOINT_REGIME,
        V4_ADDITIVE_WAYPATH_REGIME,
    ):
        proxy_sk = replace(sk, regime="fabric_sympy_sqlite")
        pairs = waymark_minimal_pairs_for_v3_skeleton(
            proxy_sk, proxy_dom, rng, split=split
        )
        if any(p[1] == sk.program and not p[3] for p in pairs):
            benign = rng.choice(_WAYMARK_BENIGN_CLAUSES[split])
            pairs.append((f"{sk.prompt}, {benign}", sk.program, True, True, True, True))
        if not _has_dual_modifier_binding_group(pairs) and rng.random() < 0.40:
            pairs.extend(_v4_dual_modifier_binding_group(sk, rng, split=split))
        # Rung 23: attach matched O=(1,1,1,0) executable logic corruptions (wrong_op,
        # swapped_operand, omitted_convert) directly paired against this skeleton's P positive
        # (4-bit gate only; a 3-bit gate cannot represent op_entailment_ok and would map O -> H).
        if waymark_gate_bits == 4:
            bit4_cands = _v4_bit4_logic_corruptions(sk, rng)
            if bit4_cands:
                rng.shuffle(bit4_cands)
                for b_prog, b_p, b_s, b_sc, b_o in bit4_cands[:2]:
                    pairs.append((sk.prompt, b_prog, b_p, b_s, b_sc, b_o))
        return pairs

    # Retention regimes delegate cleanly and also honor the dual-modifier binding floor + Bit-4 pairs.
    if sk.regime in ("v4_v3_multiturn_retention", "v4_v3_single_table_retention"):
        proxy_sk = replace(sk, regime="fabric_sympy_sqlite")
        pairs = waymark_minimal_pairs_for_v3_skeleton(
            proxy_sk, proxy_dom, rng, split=split
        )
        if (
            pairs
            and not _has_dual_modifier_binding_group(pairs)
            and rng.random() < 0.40
        ):
            pairs.extend(_v4_dual_modifier_binding_group(sk, rng, split=split))
        if waymark_gate_bits == 4:
            bit4_cands = _v4_bit4_logic_corruptions(sk, rng)
            if bit4_cands:
                rng.shuffle(bit4_cands)
                for b_prog, b_p, b_s, b_sc, b_o in bit4_cands[:2]:
                    pairs.append((sk.prompt, b_prog, b_p, b_s, b_sc, b_o))
        return pairs
    return []


__all__ = [
    "REGIMES_V4",
    "V4_ADDITIVE_CODE_FRACTION",
    "V4_ADDITIVE_CODE_REGIME",
    "V4_ADDITIVE_IDIOM_FRACTION",
    "V4_ADDITIVE_IDIOM_REGIME",
    "V4_ADDITIVE_WAYPATH_FRACTION",
    "V4_ADDITIVE_WAYPATH_REGIME",
    "V4_ADDITIVE_WAYPOINT_FRACTION",
    "V4_ADDITIVE_WAYPOINT_REGIME",
    "V4_CAPABILITY_SLICES",
    "V4_SCI_UNIT_TARGETS",
    "V4RegimeName",
    "V4TableTemplate",
    "V4WorldBundle",
    "build_v4_fk_link_lines",
    "build_v4_regime",
    "build_v4_world_bundle",
    "sample_v4_entity_keys",
    "waymark_minimal_pairs_for_v4_skeleton",
    "waymark_negative_for_v4_skeleton",
]
