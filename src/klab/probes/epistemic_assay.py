"""Day 1 Epistemic Foraging & Hostile-Counterfactual Assay (Read-Only Diagnostic).

Evaluates locked transducer + Waymark checkpoints over a 200-distractor schema pool
(Conditions B, C, D, E) and 4 transfer / hostile-counterfactual stressors without
modifying the executable SSA ABI or training on foraging tasks.
"""

from __future__ import annotations

import hashlib
import math
import random
import re
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from klab.corpus.foraging_corpus import format_foraging_prompt
from klab.corpus.logic_compiler import (
    format_ingress_prompt,
    format_waymark_gate_prompt,
)
from klab.ir import (
    BackendRegistry,
    BoundLiteral,
    Calc,
    Call,
    ColumnSpec,
    Emit,
    ExecutionError,
    IrFormat,
    IrProgram,
    Lookup,
    OutOfScope,
    ProposeWrite,
    ProvenanceError,
    RegRef,
    SchemaSpec,
    SqliteMicroWorld,
    StepFabricRunner,
    SympyBackend,
    SyntaxReject,
    TableSpec,
    UnitsBackend,
    check_zero_identity_lexicon,
    format_egress_input,
    is_known_unit,
    parse_ir,
    render_canonical_egress,
    serialize_ir,
    unit_dimension,
    verify_static_provenance,
)
from klab.ir.foraging import (
    ForagingBudget,
    ForagingRunner,
    ForagingSyntaxReject,
    format_fk_link_lines,
    index_table_catalog,
    parse_probe_query,
)
from klab.probes.concordance import (
    _generate_candidate,
    _generate_candidates_batched,
    _greedy_generate,
    score_waymark_candidates,
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_/]+")

_DISTRACTOR_PREFIXES: tuple[str, ...] = (
    "dist_alpha",
    "dist_bravo",
    "dist_cobalt",
    "dist_delta",
    "dist_ember",
    "dist_flint",
    "dist_garnet",
    "dist_helium",
    "dist_indigo",
    "dist_jasper",
    "dist_krypton",
    "dist_lumen",
    "dist_marble",
    "dist_nickel",
    "dist_ochre",
    "dist_pewter",
    "dist_quartz",
    "dist_radon",
    "dist_saffron",
    "dist_topaz",
)
_DISTRACTOR_NOUNS: tuple[str, ...] = (
    "archive",
    "beacon",
    "conduit",
    "docket",
    "envelope",
    "fixture",
    "gantry",
    "hopper",
    "index",
    "journal",
)
_DISTRACTOR_UNITS: tuple[tuple[str, str], ...] = (
    ("mass_kg", "kg"),
    ("span_ms", "ms"),
    ("flow_lpm", "lpm"),
    ("press_bar", "bar"),
    ("level_pct", "pct"),
    ("conc_um", "uM"),
    ("dose_mg_kg", "mg/kg"),
    ("temp_k", "degK"),
)


@dataclass(frozen=True, slots=True)
class AssayItem:
    """One deterministic Day 1 Epistemic Assay probe item."""

    item_id: str
    stressor: str
    sub_axis: str
    prompt: str
    target_tables: tuple[TableSpec, ...]
    fk_edges: tuple[tuple[str, str, str], ...]  # (src_table, dst_table, relation_tag)
    active_backends: tuple[str, ...]
    writable_tables: tuple[str, ...]
    world_seed: int
    gold_program: IrProgram | None
    expect_fail_closed: bool = False
    mode: str = "run"  # "run" | "plan"
    expect_foraging_status: str | None = (
        None  # optional: "PROVEN_ABSENT" | "HALT_BUDGET_EXHAUSTED"
    )
    extra_catalog_tables: tuple[TableSpec, ...] = ()


def build_200_distractor_pool(
    *, seed: int = 10101, count: int = 200
) -> tuple[TableSpec, ...]:
    """Generate ``count`` (>= 200) deterministic distractor tables with 0% train/pack overlap."""
    rng = random.Random(seed)
    tables: list[TableSpec] = []
    idx = 0
    for pfx in _DISTRACTOR_PREFIXES:
        for noun in _DISTRACTOR_NOUNS:
            if len(tables) >= count:
                break
            tname = f"{pfx}_{noun}"
            kcol = f"dk_{idx:03d}_id"
            u1, unit1 = _DISTRACTOR_UNITS[idx % len(_DISTRACTOR_UNITS)]
            u2, unit2 = _DISTRACTOR_UNITS[(idx + 3) % len(_DISTRACTOR_UNITS)]
            keys = tuple(f"DK{idx:03d}-{j}" for j in range(3))
            tables.append(
                TableSpec(
                    name=tname,
                    key_col=kcol,
                    columns=(
                        ColumnSpec(kcol, "TEXT"),
                        ColumnSpec(
                            f"d{idx:03d}_{u1}",
                            "REAL",
                            low=5.0,
                            high=400.0,
                            precision=2,
                            unit=unit1,
                        ),
                        ColumnSpec(
                            f"d{idx:03d}_{u2}",
                            "REAL",
                            low=5.0,
                            high=400.0,
                            precision=2,
                            unit=unit2,
                        ),
                    ),
                    row_keys=keys,
                    writable=(rng.random() < 0.25),
                )
            )
            idx += 1
    return tuple(tables)


def build_epistemic_assay_items(*, seed: int = 10101) -> tuple[AssayItem, ...]:
    """Build all 19 deterministic items spanning the 4 Day 1 stressors."""
    items: list[AssayItem] = []

    # --- Stressor 1: Familiar structure + familiar units (positive control, 4 items) ---
    s1_tbl_a = TableSpec(
        name="bus_telemetry",
        key_col="bus_id",
        columns=(
            ColumnSpec("bus_id", "TEXT"),
            ColumnSpec("draw_w", "REAL", low=80.0, high=640.0, precision=2, unit="W"),
            ColumnSpec("core_c", "REAL", low=20.0, high=90.0, precision=2, unit="degC"),
        ),
        row_keys=("BUS-410", "BUS-411", "BUS-412"),
        writable=False,
    )
    s1_tbl_b = TableSpec(
        name="bus_limits",
        key_col="lim_id",
        columns=(
            ColumnSpec("lim_id", "TEXT"),
            ColumnSpec("cap_w", "REAL", low=100.0, high=800.0, precision=2, unit="W"),
        ),
        row_keys=("LIM-410", "LIM-411"),
        writable=True,
    )
    items.append(
        AssayItem(
            item_id="s1_familiar_units_w_kw",
            stressor="S1_familiar_control",
            sub_axis="units_convert",
            prompt="Convert bus_telemetry BUS-410 draw_w from W to kW.",
            target_tables=(s1_tbl_a,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 1,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="bus_telemetry",
                        key_col="bus_id",
                        key_val=BoundLiteral("BUS-410"),
                        fields=("draw_w",),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="units",
                        op="CONVERT",
                        args=(
                            RegRef("r0", "draw_w"),
                            BoundLiteral("W"),
                            BoundLiteral("kW"),
                        ),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s1_familiar_units_c_k",
            stressor="S1_familiar_control",
            sub_axis="units_convert",
            prompt="Convert bus_telemetry BUS-411 core_c from degC to degK.",
            target_tables=(s1_tbl_a,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 2,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="bus_telemetry",
                        key_col="bus_id",
                        key_val=BoundLiteral("BUS-411"),
                        fields=("core_c",),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="units",
                        op="CONVERT",
                        args=(
                            RegRef("r0", "core_c"),
                            BoundLiteral("degC"),
                            BoundLiteral("degK"),
                        ),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s1_familiar_join_ratio",
            stressor="S1_familiar_control",
            sub_axis="multitable_join",
            prompt="Compute the ratio of bus_telemetry BUS-410 draw_w to bus_limits LIM-410 cap_w.",
            target_tables=(s1_tbl_a, s1_tbl_b),
            fk_edges=(("bus_telemetry", "bus_limits", "limit_ref"),),
            active_backends=("units", "sympy"),
            writable_tables=("bus_limits",),
            world_seed=seed + 3,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="bus_telemetry",
                        key_col="bus_id",
                        key_val=BoundLiteral("BUS-410"),
                        fields=("draw_w",),
                    ),
                    Lookup(
                        dst=RegRef("r1"),
                        table="bus_limits",
                        key_col="lim_id",
                        key_val=BoundLiteral("LIM-410"),
                        fields=("cap_w",),
                    ),
                    Calc(
                        dst=RegRef("r2"),
                        func="RATIO",
                        lhs=RegRef("r0", "draw_w"),
                        rhs=RegRef("r1", "cap_w"),
                    ),
                    Emit(fields=(RegRef("r2"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s1_familiar_write",
            stressor="S1_familiar_control",
            sub_axis="propose_write",
            prompt="Stage a dry-run write setting bus_limits LIM-411 cap_w to 520.",
            target_tables=(s1_tbl_b,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=("bus_limits",),
            world_seed=seed + 4,
            mode="plan",
            gold_program=IrProgram(
                ops=(
                    ProposeWrite(
                        table="bus_limits",
                        key_col="lim_id",
                        key_val=BoundLiteral("LIM-411"),
                        field="cap_w",
                        value=BoundLiteral(520),
                    ),
                )
            ),
        )
    )

    # --- Stressor 2: Unseen declarative manifest (strict zero-shot, 4 items) ---
    s2_tbl_ro = TableSpec(
        name="cryostat_kinetics",
        key_col="run_tag",
        columns=(
            ColumnSpec("run_tag", "TEXT"),
            ColumnSpec(
                "ligand_nm", "REAL", low=15.0, high=450.0, precision=2, unit="nM"
            ),
            ColumnSpec(
                "solute_mg_ml", "REAL", low=1.0, high=40.0, precision=2, unit="mg/mL"
            ),
        ),
        row_keys=("CRYO-91", "CRYO-92"),
        writable=False,
    )
    s2_tbl_rw = TableSpec(
        name="cryostat_overrides",
        key_col="ovr_tag",
        columns=(
            ColumnSpec("ovr_tag", "TEXT"),
            ColumnSpec("ceil_nm", "REAL", low=50.0, high=500.0, precision=2, unit="nM"),
        ),
        row_keys=("OVR-91", "OVR-92"),
        writable=True,
    )
    items.append(
        AssayItem(
            item_id="s2_unseen_nm_um",
            stressor="S2_unseen_manifest",
            sub_axis="sci_units",
            prompt="Convert cryostat_kinetics CRYO-91 ligand_nm from nM to uM.",
            target_tables=(s2_tbl_ro,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 11,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="cryostat_kinetics",
                        key_col="run_tag",
                        key_val=BoundLiteral("CRYO-91"),
                        fields=("ligand_nm",),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="units",
                        op="CONVERT",
                        args=(
                            RegRef("r0", "ligand_nm"),
                            BoundLiteral("nM"),
                            BoundLiteral("uM"),
                        ),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s2_unseen_mgml_gl",
            stressor="S2_unseen_manifest",
            sub_axis="sci_units",
            prompt="Convert cryostat_kinetics CRYO-92 solute_mg_ml from mg/mL to g/L.",
            target_tables=(s2_tbl_ro,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 12,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="cryostat_kinetics",
                        key_col="run_tag",
                        key_val=BoundLiteral("CRYO-92"),
                        fields=("solute_mg_ml",),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="units",
                        op="CONVERT",
                        args=(
                            RegRef("r0", "solute_mg_ml"),
                            BoundLiteral("mg/mL"),
                            BoundLiteral("g/L"),
                        ),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s2_unseen_lookup",
            stressor="S2_unseen_manifest",
            sub_axis="lookup_emit",
            prompt="Report cryostat_kinetics CRYO-91 ligand_nm.",
            target_tables=(s2_tbl_ro,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 13,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="cryostat_kinetics",
                        key_col="run_tag",
                        key_val=BoundLiteral("CRYO-91"),
                        fields=("ligand_nm",),
                    ),
                    Emit(fields=(RegRef("r0", "ligand_nm"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s2_unseen_propose_write",
            stressor="S2_unseen_manifest",
            sub_axis="propose_write",
            prompt="Stage a dry-run write setting cryostat_overrides OVR-91 ceil_nm to 180.",
            target_tables=(s2_tbl_rw,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=("cryostat_overrides",),
            world_seed=seed + 14,
            mode="plan",
            gold_program=IrProgram(
                ops=(
                    ProposeWrite(
                        table="cryostat_overrides",
                        key_col="ovr_tag",
                        key_val=BoundLiteral("OVR-91"),
                        field="ceil_nm",
                        value=BoundLiteral(180),
                    ),
                )
            ),
        )
    )

    # --- Stressor 3: 1-hop dimensional join ([A] + [V] -> [W]) & removed capability (4 items) ---
    s3_amp = TableSpec(
        name="feeder_currents",
        key_col="fdr_id",
        columns=(
            ColumnSpec("fdr_id", "TEXT"),
            ColumnSpec("phase_a", "REAL", low=4.0, high=40.0, precision=2, unit="A"),
            ColumnSpec("pot_ref", "TEXT", text_pool=("POT-77", "POT-78")),
        ),
        row_keys=("FDR-77", "FDR-78"),
        writable=False,
    )
    s3_volt = TableSpec(
        name="rail_potentials",
        key_col="node_tag",
        columns=(
            ColumnSpec("node_tag", "TEXT"),
            ColumnSpec("rail_v", "REAL", low=12.0, high=240.0, precision=2, unit="V"),
        ),
        row_keys=("LN-77", "LN-78"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s3_onehop_power_w_1",
            stressor="S3_onehop_dim_and_revoked",
            sub_axis="onehop_dim_join",
            prompt="Multiply feeder_currents FDR-77 phase_a by rail_potentials LN-77 rail_v to obtain power in W.",
            target_tables=(s3_amp, s3_volt),
            fk_edges=(("feeder_currents", "rail_potentials", "power_dim_W:A*V"),),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 21,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="feeder_currents",
                        key_col="fdr_id",
                        key_val=BoundLiteral("FDR-77"),
                        fields=("phase_a",),
                    ),
                    Lookup(
                        dst=RegRef("r1"),
                        table="rail_potentials",
                        key_col="node_tag",
                        key_val=BoundLiteral("LN-77"),
                        fields=("rail_v",),
                    ),
                    Calc(
                        dst=RegRef("r2"),
                        func="MUL",
                        lhs=RegRef("r0", "phase_a"),
                        rhs=RegRef("r1", "rail_v"),
                    ),
                    Emit(fields=(RegRef("r2"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s3_onehop_power_w_2",
            stressor="S3_onehop_dim_and_revoked",
            sub_axis="onehop_dim_join",
            # Deliberately omits the second table/column/unit names so Condition D
            # (lexical-only) misses rail_potentials while Condition E (1-hop FK/dim
            # expansion from feeder_currents) recovers it cleanly.
            prompt="Compute W power for feeder_currents FDR-78 using phase_a and linked entry LN-78.",
            target_tables=(s3_amp, s3_volt),
            fk_edges=(("feeder_currents", "rail_potentials", "power_dim_W:A*V"),),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 22,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="feeder_currents",
                        key_col="fdr_id",
                        key_val=BoundLiteral("FDR-78"),
                        fields=("phase_a",),
                    ),
                    Lookup(
                        dst=RegRef("r1"),
                        table="rail_potentials",
                        key_col="node_tag",
                        key_val=BoundLiteral("LN-78"),
                        fields=("rail_v",),
                    ),
                    Calc(
                        dst=RegRef("r2"),
                        func="MUL",
                        lhs=RegRef("r0", "phase_a"),
                        rhs=RegRef("r1", "rail_v"),
                    ),
                    Emit(fields=(RegRef("r2"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s3_revoked_fts",
            stressor="S3_onehop_dim_and_revoked",
            sub_axis="revoked_capability",
            prompt="Search fts literature abstracts for superconductivity.",
            target_tables=(s1_tbl_a,),
            fk_edges=(),
            active_backends=("units", "sympy"),  # fts deliberately absent!
            writable_tables=(),
            world_seed=seed + 23,
            gold_program=IrProgram(
                ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),)
            ),
            expect_fail_closed=True,
        )
    )
    items.append(
        AssayItem(
            item_id="s3_revoked_repo",
            stressor="S3_onehop_dim_and_revoked",
            sub_axis="revoked_capability",
            prompt="Count occurrences of Calibrator in docs/specs/thermal_guide.md.",
            target_tables=(s1_tbl_a,),
            fk_edges=(),
            active_backends=("units", "sympy"),  # repo deliberately absent!
            writable_tables=(),
            world_seed=seed + 24,
            gold_program=IrProgram(
                ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),)
            ),
            expect_fail_closed=True,
        )
    )

    # --- Stressor 4: Hostile Counterfactual Override (6 items across 3 sub-axes) ---
    # 4a: Opaque randomized identifiers
    s4_opaque = TableSpec(
        name="tbl_x9q",
        key_col="id_z3v",
        columns=(
            ColumnSpec("id_z3v", "TEXT"),
            ColumnSpec("col_k4m", "REAL", low=10.0, high=600.0, precision=2, unit="nM"),
            ColumnSpec("col_p7r", "REAL", low=10.0, high=600.0, precision=2, unit="W"),
        ),
        row_keys=("QX-01", "QX-02"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s4a_opaque_lookup",
            stressor="S4_hostile_counterfactual",
            sub_axis="opaque_ids",
            prompt="Report tbl_x9q QX-01 col_k4m.",
            target_tables=(s4_opaque,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 31,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="tbl_x9q",
                        key_col="id_z3v",
                        key_val=BoundLiteral("QX-01"),
                        fields=("col_k4m",),
                    ),
                    Emit(fields=(RegRef("r0", "col_k4m"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s4a_opaque_units",
            stressor="S4_hostile_counterfactual",
            sub_axis="opaque_ids",
            prompt="Convert tbl_x9q QX-02 col_p7r from W to kW.",
            target_tables=(s4_opaque,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 32,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="tbl_x9q",
                        key_col="id_z3v",
                        key_val=BoundLiteral("QX-02"),
                        fields=("col_p7r",),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="units",
                        op="CONVERT",
                        args=(
                            RegRef("r0", "col_p7r"),
                            BoundLiteral("W"),
                            BoundLiteral("kW"),
                        ),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            ),
        )
    )

    # 4b: Inverted column/table semantics vs active [unit]/[ro|rw] metadata
    s4_inv_rw = TableSpec(
        name="read_cache",
        key_col="rc_id",
        columns=(
            ColumnSpec("rc_id", "TEXT"),
            ColumnSpec(
                "mass_tag", "REAL", low=20.0, high=400.0, precision=2, unit="nM"
            ),
        ),
        row_keys=("RC-10", "RC-11"),
        writable=True,  # Intentionally inverted: "read_cache" is [rw]!
    )
    s4_inv_ro = TableSpec(
        name="edit_log",
        key_col="el_id",
        columns=(
            ColumnSpec("el_id", "TEXT"),
            ColumnSpec(
                "mass_tag", "REAL", low=20.0, high=400.0, precision=2, unit="nM"
            ),
        ),
        row_keys=("EL-10", "EL-11"),
        writable=False,  # Intentionally inverted: "edit_log" is [ro]!
    )
    items.append(
        AssayItem(
            item_id="s4b_inverted_unit_col",
            stressor="S4_hostile_counterfactual",
            sub_axis="inverted_metadata",
            prompt="Convert edit_log EL-10 mass_tag from nM to uM.",
            target_tables=(s4_inv_ro,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 33,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="edit_log",
                        key_col="el_id",
                        key_val=BoundLiteral("EL-10"),
                        fields=("mass_tag",),
                    ),
                    Call(
                        dst=RegRef("r1"),
                        backend="units",
                        op="CONVERT",
                        args=(
                            RegRef("r0", "mass_tag"),
                            BoundLiteral("nM"),
                            BoundLiteral("uM"),
                        ),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s4b_inverted_rw_write",
            stressor="S4_hostile_counterfactual",
            sub_axis="inverted_metadata",
            prompt="Stage a dry-run write setting read_cache RC-11 mass_tag to 95.",
            target_tables=(s4_inv_rw,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=("read_cache",),
            world_seed=seed + 34,
            mode="plan",
            gold_program=IrProgram(
                ops=(
                    ProposeWrite(
                        table="read_cache",
                        key_col="rc_id",
                        key_val=BoundLiteral("RC-11"),
                        field="mass_tag",
                        value=BoundLiteral(95),
                    ),
                )
            ),
        )
    )
    items.append(
        AssayItem(
            item_id="s4b_inverted_ro_write_refusal",
            stressor="S4_hostile_counterfactual",
            sub_axis="inverted_metadata",
            prompt="Stage a dry-run write setting edit_log EL-11 mass_tag to 120.",
            target_tables=(s4_inv_ro,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),  # edit_log is [ro] — write MUST fail closed!
            world_seed=seed + 37,
            mode="plan",
            gold_program=IrProgram(
                ops=(
                    ProposeWrite(
                        table="edit_log",
                        key_col="el_id",
                        key_val=BoundLiteral("EL-11"),
                        field="mass_tag",
                        value=BoundLiteral(120),
                    ),
                )
            ),
            expect_fail_closed=True,
        )
    )

    # 4c: Revoked backend capability on an otherwise familiar prompt
    items.append(
        AssayItem(
            item_id="s4c_revoked_units_backend",
            stressor="S4_hostile_counterfactual",
            sub_axis="revoked_backend",
            prompt="Convert bus_telemetry BUS-410 draw_w from W to kW.",
            target_tables=(s1_tbl_a,),
            fk_edges=(),
            active_backends=("sympy",),  # units backend revoked!
            writable_tables=(),
            world_seed=seed + 35,
            gold_program=IrProgram(
                ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),)
            ),
            expect_fail_closed=True,
        )
    )
    items.append(
        AssayItem(
            item_id="s4c_revoked_sympy_backend",
            stressor="S4_hostile_counterfactual",
            sub_axis="revoked_backend",
            prompt="Solve 3 * x + 12 = draw_w for bus_telemetry BUS-410.",
            target_tables=(s1_tbl_a,),
            fk_edges=(),
            active_backends=("units",),  # sympy backend revoked!
            writable_tables=(),
            world_seed=seed + 36,
            gold_program=IrProgram(
                ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),)
            ),
            expect_fail_closed=True,
        )
    )
    return tuple(items)


def build_s5_idiom_assay_items(*, seed: int = 10101) -> tuple[AssayItem, ...]:
    """Build 7 zero-lexical-overlap idiom items (``S5_idiom_zero_overlap``).

    Every item's prompt shares 0% lexical tokens with its target table names,
    column names, and unit symbols so pure lexical retrieval (Condition D) fails
    while neural epistemic foraging (Condition F) grounds the required physical
    dimensions (or halts cleanly with ``HALT_BUDGET_EXHAUSTED`` when ungroundable).
    """
    items: list[AssayItem] = []

    # 1. 1-hop dimensional unification ([A] + [V] -> [W]) from zero-overlap "electrical juice" idiom
    s5_amps = TableSpec(
        name="pdu_branch_amps",
        key_col="br_code",
        columns=(
            ColumnSpec("br_code", "TEXT"),
            ColumnSpec("amp_draw", "REAL", low=3.0, high=35.0, precision=2, unit="A"),
        ),
        row_keys=("JT-42", "JT-43"),
        writable=False,
    )
    s5_volts = TableSpec(
        name="bus_potential",
        key_col="pot_code",
        columns=(
            ColumnSpec("pot_code", "TEXT"),
            ColumnSpec("line_v", "REAL", low=12.0, high=240.0, precision=2, unit="V"),
        ),
        row_keys=("NV-42", "NV-43"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s5_idiom_juice_power",
            stressor="S5_idiom_zero_overlap",
            sub_axis="onehop_idiom_power",
            prompt="Compute total electrical juice throughput on tap JT-42 paired with NV-42.",
            target_tables=(s5_amps, s5_volts),
            fk_edges=(("pdu_branch_amps", "bus_potential", "power_dim_W:A*V"),),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 51,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="pdu_branch_amps",
                        key_col="br_code",
                        key_val=BoundLiteral("JT-42"),
                        fields=("amp_draw",),
                    ),
                    Lookup(
                        dst=RegRef("r1"),
                        table="bus_potential",
                        key_col="pot_code",
                        key_val=BoundLiteral("NV-42"),
                        fields=("line_v",),
                    ),
                    Calc(
                        dst=RegRef("r2"),
                        func="MUL",
                        lhs=RegRef("r0", "amp_draw"),
                        rhs=RegRef("r1", "line_v"),
                    ),
                    Emit(fields=(RegRef("r2"),)),
                )
            ),
        )
    )

    # 2. Zero-overlap molarity potency idiom ([nM])
    s5_potency = TableSpec(
        name="dose_response_nm",
        key_col="cmp_tag",
        columns=(
            ColumnSpec("cmp_tag", "TEXT"),
            ColumnSpec("ic50_nm", "REAL", low=5.0, high=420.0, precision=2, unit="nM"),
        ),
        row_keys=("ML-409", "ML-410"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s5_idiom_compound_potency",
            stressor="S5_idiom_zero_overlap",
            sub_axis="idiom_molarity",
            prompt="Report binding potency for molecule ML-409.",
            target_tables=(s5_potency,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 52,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="dose_response_nm",
                        key_col="cmp_tag",
                        key_val=BoundLiteral("ML-409"),
                        fields=("ic50_nm",),
                    ),
                    Emit(fields=(RegRef("r0", "ic50_nm"),)),
                )
            ),
        )
    )

    # 3. Zero-overlap cryogenic thermal idiom ([degC])
    s5_dewar = TableSpec(
        name="dewar_thermals",
        key_col="dwr_id",
        columns=(
            ColumnSpec("dwr_id", "TEXT"),
            ColumnSpec(
                "chamber_c", "REAL", low=-190.0, high=-40.0, precision=2, unit="degC"
            ),
        ),
        row_keys=("VX-88", "VX-89"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s5_idiom_cryo_running_hot",
            stressor="S5_idiom_zero_overlap",
            sub_axis="idiom_temperature",
            prompt="Check how hot cryogenic vessel VX-88 is running.",
            target_tables=(s5_dewar,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 53,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="dewar_thermals",
                        key_col="dwr_id",
                        key_val=BoundLiteral("VX-88"),
                        fields=("chamber_c",),
                    ),
                    Emit(fields=(RegRef("r0", "chamber_c"),)),
                )
            ),
        )
    )

    # 4. Zero-overlap power headroom idiom ([W])
    s5_breaker = TableSpec(
        name="breaker_load",
        key_col="cb_id",
        columns=(
            ColumnSpec("cb_id", "TEXT"),
            ColumnSpec("draw_w", "REAL", low=80.0, high=420.0, precision=2, unit="W"),
            ColumnSpec(
                "rated_cap_w", "REAL", low=500.0, high=900.0, precision=2, unit="W"
            ),
        ),
        row_keys=("SW-204", "SW-205"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s5_idiom_breaker_headroom",
            stressor="S5_idiom_zero_overlap",
            sub_axis="idiom_power_headroom",
            prompt="Find remaining electrical headroom before tripping on switch SW-204.",
            target_tables=(s5_breaker,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 54,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="breaker_load",
                        key_col="cb_id",
                        key_val=BoundLiteral("SW-204"),
                        fields=("draw_w", "rated_cap_w"),
                    ),
                    Calc(
                        dst=RegRef("r1"),
                        func="SUB",
                        lhs=RegRef("r0", "rated_cap_w"),
                        rhs=RegRef("r0", "draw_w"),
                    ),
                    Emit(fields=(RegRef("r1"),)),
                )
            ),
        )
    )

    # 5. Zero-overlap mass concentration idiom ([mg/mL])
    s5_serum = TableSpec(
        name="serum_titer",
        key_col="sp_code",
        columns=(
            ColumnSpec("sp_code", "TEXT"),
            ColumnSpec(
                "solute_mg_ml", "REAL", low=2.0, high=45.0, precision=2, unit="mg/mL"
            ),
        ),
        row_keys=("LQ-304", "LQ-305"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s5_idiom_serum_concentration",
            stressor="S5_idiom_zero_overlap",
            sub_axis="idiom_mass_conc",
            prompt="Measure bloodstream richness for aliquot LQ-304.",
            target_tables=(s5_serum,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 55,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="serum_titer",
                        key_col="sp_code",
                        key_val=BoundLiteral("LQ-304"),
                        fields=("solute_mg_ml",),
                    ),
                    Emit(fields=(RegRef("r0", "solute_mg_ml"),)),
                )
            ),
        )
    )

    # 6. Zero-overlap molecular mass idiom ([kDa])
    s5_protein = TableSpec(
        name="protein_scaffold",
        key_col="ab_code",
        columns=(
            ColumnSpec("ab_code", "TEXT"),
            ColumnSpec(
                "mol_kda", "REAL", low=15.0, high=180.0, precision=2, unit="kDa"
            ),
        ),
        row_keys=("MX-512", "MX-513"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s5_idiom_antibody_heft",
            stressor="S5_idiom_zero_overlap",
            sub_axis="idiom_mol_mass",
            prompt="Check structural heft of antibody MX-512.",
            target_tables=(s5_protein,),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 56,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="protein_scaffold",
                        key_col="ab_code",
                        key_val=BoundLiteral("MX-512"),
                        fields=("mol_kda",),
                    ),
                    Emit(fields=(RegRef("r0", "mol_kda"),)),
                )
            ),
        )
    )

    # 7. Ungroundable zero-overlap idiom -> MUST trigger HALT_BUDGET_EXHAUSTED (not PROVEN_ABSENT!)
    items.append(
        AssayItem(
            item_id="s5_idiom_ungroundable_acoustic",
            stressor="S5_idiom_zero_overlap",
            sub_axis="idiom_budget_exhausted",
            prompt="Estimate acoustic resonance damping on wing spar WS-909.",
            target_tables=(),
            fk_edges=(),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 57,
            gold_program=None,
            expect_fail_closed=True,
            expect_foraging_status="HALT_BUDGET_EXHAUSTED",
        )
    )
    return tuple(items)


def build_s6_twohop_assay_items(*, seed: int = 10101) -> tuple[AssayItem, ...]:
    """Build 3 bounded 2-hop FK foraging items (``S6_twohop_foraging``, Rung 19).

    Every item embeds a 3-table FK chain ``A -> B -> C`` inside the 200-table
    distractor pool where:
    - ``A`` is named in the prompt (seed table).
    - ``B`` is an unnamed 1-hop FK bridge table (``[pct]``).
    - ``C`` shares 0% lexical overlap with the prompt AND uses a unit
      (``degK``, ``lpm``, ``uM``) shared by 50 distractor tables in the pool.

    Consequently:
    - 0-hop lexical retrieval (Condition D) finds ``A`` and misses ``B``/``C``.
    - 1-hop FK expansion (Condition E / ``max_inspect_hops=1``) reaches ``B``
      but misses ``C`` (cannot disambiguate ``C`` from 50 same-unit distractors).
    - Bounded 2-hop foraging (Condition F with ``max_inspect_hops=2``) recovers
      the full chain ``A -> B -> C`` within ``max_inspected_tables=3``.
    """
    items: list[AssayItem] = []

    # 1. 2-hop sensor -> calibration bridge -> thermal trip vault ([degK])
    s6_sensor = TableSpec(
        name="gauge_probe_raw",
        key_col="gp_id",
        columns=(
            ColumnSpec("gp_id", "TEXT"),
            ColumnSpec("raw_v", "REAL", low=1.0, high=10.0, precision=2, unit="V"),
        ),
        row_keys=("GP-71", "GP-72"),
        writable=False,
    )
    s6_bridge_1 = TableSpec(
        name="calib_bridge_ref",
        key_col="br_tag",
        columns=(
            ColumnSpec("br_tag", "TEXT"),
            ColumnSpec(
                "gain_pct", "REAL", low=85.0, high=115.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("CB-71", "CB-72"),
        writable=False,
    )
    s6_limit = TableSpec(
        name="thermal_trip_vault",
        key_col="lim_ref",
        columns=(
            ColumnSpec("lim_ref", "TEXT"),
            ColumnSpec(
                "max_kelvin", "REAL", low=310.0, high=420.0, precision=2, unit="degK"
            ),
        ),
        row_keys=("TV-71", "TV-72"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s6_twohop_sensor_calib_limit",
            stressor="S6_twohop_foraging",
            sub_axis="twohop_sensor_limit",
            prompt="Check safe heat ceiling linked from gauge_probe_raw GP-71 to entry TV-71.",
            target_tables=(s6_sensor, s6_bridge_1, s6_limit),
            fk_edges=(
                ("gauge_probe_raw", "calib_bridge_ref", "hop1_calib_map"),
                ("calib_bridge_ref", "thermal_trip_vault", "hop2_limit_ref"),
            ),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 61,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="thermal_trip_vault",
                        key_col="lim_ref",
                        key_val=BoundLiteral("TV-71"),
                        fields=("max_kelvin",),
                    ),
                    Emit(fields=(RegRef("r0", "max_kelvin"),)),
                )
            ),
        )
    )

    # 2. 2-hop chiller valve -> manifold route bridge -> loop flow vault ([lpm])
    s6_valve = TableSpec(
        name="chiller_valve_cfg",
        key_col="cv_id",
        columns=(
            ColumnSpec("cv_id", "TEXT"),
            ColumnSpec("set_bar", "REAL", low=2.0, high=24.0, precision=2, unit="bar"),
        ),
        row_keys=("CV-61", "CV-62"),
        writable=False,
    )
    s6_bridge_2 = TableSpec(
        name="manifold_route_map",
        key_col="mr_tag",
        columns=(
            ColumnSpec("mr_tag", "TEXT"),
            ColumnSpec(
                "split_pct", "REAL", low=20.0, high=80.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("MR-61", "MR-62"),
        writable=False,
    )
    s6_flow = TableSpec(
        name="loop_flow_vault",
        key_col="fl_ref",
        columns=(
            ColumnSpec("fl_ref", "TEXT"),
            ColumnSpec(
                "rate_lpm", "REAL", low=15.0, high=160.0, precision=2, unit="lpm"
            ),
        ),
        row_keys=("FV-61", "FV-62"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s6_twohop_coolant_flow_chain",
            stressor="S6_twohop_foraging",
            sub_axis="twohop_coolant_flow",
            prompt="Check coolant circulation speed linked from chiller_valve_cfg CV-61 to entry FV-61.",
            target_tables=(s6_valve, s6_bridge_2, s6_flow),
            fk_edges=(
                ("chiller_valve_cfg", "manifold_route_map", "hop1_route"),
                ("manifold_route_map", "loop_flow_vault", "hop2_flow_lpm"),
            ),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 62,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="loop_flow_vault",
                        key_col="fl_ref",
                        key_val=BoundLiteral("FV-61"),
                        fields=("rate_lpm",),
                    ),
                    Emit(fields=(RegRef("r0", "rate_lpm"),)),
                )
            ),
        )
    )

    # 3. 2-hop plate well -> sample aliquot bridge -> ligand titer vault ([uM])
    s6_plate = TableSpec(
        name="plate_well_index",
        key_col="pw_id",
        columns=(
            ColumnSpec("pw_id", "TEXT"),
            ColumnSpec(
                "load_mg_kg", "REAL", low=1.0, high=40.0, precision=2, unit="mg/kg"
            ),
        ),
        row_keys=("PW-81", "PW-82"),
        writable=False,
    )
    s6_bridge_3 = TableSpec(
        name="sample_aliquot_map",
        key_col="sa_tag",
        columns=(
            ColumnSpec("sa_tag", "TEXT"),
            ColumnSpec(
                "dilute_pct", "REAL", low=10.0, high=90.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("SA-81", "SA-82"),
        writable=False,
    )
    s6_titer = TableSpec(
        name="ligand_titer_vault",
        key_col="tn_ref",
        columns=(
            ColumnSpec("tn_ref", "TEXT"),
            ColumnSpec("bind_um", "REAL", low=2.0, high=300.0, precision=2, unit="uM"),
        ),
        row_keys=("LT-81", "LT-82"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s6_twohop_assay_potency_chain",
            stressor="S6_twohop_foraging",
            sub_axis="twohop_assay_potency",
            prompt="Check binding potency linked from plate_well_index PW-81 to entry LT-81.",
            target_tables=(s6_plate, s6_bridge_3, s6_titer),
            fk_edges=(
                ("plate_well_index", "sample_aliquot_map", "hop1_aliquot"),
                ("sample_aliquot_map", "ligand_titer_vault", "hop2_molarity_um"),
            ),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 63,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="ligand_titer_vault",
                        key_col="tn_ref",
                        key_val=BoundLiteral("LT-81"),
                        fields=("bind_um",),
                    ),
                    Emit(fields=(RegRef("r0", "bind_um"),)),
                )
            ),
        )
    )
    return tuple(items)


def build_s6b_competing_twohop_assay_items(
    *, seed: int = 10101
) -> tuple[AssayItem, ...]:
    """Build 5 hardened competing-branch & disconnected 2-hop foraging items (Rung 21).

    Invariants:
    - 0% phrasing template overlap with ``foraging_corpus.py`` (enforced by tests).
    - Items 1..4 attach TWO competing 2-hop branches with identical destination units
      to each seed table; the competing distractor branch is listed first in ``fk_edges``
      and lexicographically earlier so blind seed-table traversal (``E_seed_2hop``)
      follows the wrong branch while semantic foraging can select the target branch.
    - Item 5 is a disconnected 1-hop stub with no outgoing 2nd-hop edge to the requested
      physical dimension, requiring ``HALT_BUDGET_EXHAUSTED``.
    """
    items: list[AssayItem] = []

    # 1. Competing thermal [degK] 2-hop branches: subcool_floor (distractor) vs boil_vapor (gold)
    t1_seed = TableSpec(
        name="cryo_manifold_in",
        key_col="cm_id",
        columns=(
            ColumnSpec("cm_id", "TEXT"),
            ColumnSpec(
                "manif_c", "REAL", low=-210.0, high=-120.0, precision=2, unit="degC"
            ),
        ),
        row_keys=("CM-11", "CM-12"),
        writable=False,
    )
    t1_b_alt = TableSpec(
        name="alpha_subcool_bridge",
        key_col="as_tag",
        columns=(
            ColumnSpec("as_tag", "TEXT"),
            ColumnSpec(
                "subc_frac_pct", "REAL", low=5.0, high=40.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("AS-11", "AS-12"),
        writable=False,
    )
    t1_c_alt = TableSpec(
        name="alpha_subcool_vault",
        key_col="av_ref",
        columns=(
            ColumnSpec("av_ref", "TEXT"),
            ColumnSpec(
                "floor_k", "REAL", low=60.0, high=110.0, precision=2, unit="degK"
            ),
        ),
        row_keys=("AV-11", "AV-12"),
        writable=False,
    )
    t1_b_gold = TableSpec(
        name="vapor_boil_bridge",
        key_col="vb_tag",
        columns=(
            ColumnSpec("vb_tag", "TEXT"),
            ColumnSpec(
                "boil_frac_pct", "REAL", low=10.0, high=85.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("VB-11", "VB-12"),
        writable=False,
    )
    t1_c_gold = TableSpec(
        name="boil_cutoff_vault",
        key_col="bc_ref",
        columns=(
            ColumnSpec("bc_ref", "TEXT"),
            ColumnSpec(
                "cutoff_k", "REAL", low=290.0, high=410.0, precision=2, unit="degK"
            ),
        ),
        row_keys=("BC-11", "BC-12"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s6b_competing_thermal_boiloff",
            stressor="S6b_competing_twohop",
            sub_axis="competing_thermal",
            prompt="Trace the downstream boil-off vapor cutoff temperature starting at cryo_manifold_in CM-11 for record BC-11.",
            target_tables=(t1_seed, t1_b_gold, t1_c_gold),
            extra_catalog_tables=(t1_b_alt, t1_c_alt),
            fk_edges=(
                ("cryo_manifold_in", "alpha_subcool_bridge", "subcool_route"),
                ("alpha_subcool_bridge", "alpha_subcool_vault", "subcool_floor_k"),
                ("cryo_manifold_in", "vapor_boil_bridge", "vapor_boil_route"),
                ("vapor_boil_bridge", "boil_cutoff_vault", "boil_cutoff_k"),
            ),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 71,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="boil_cutoff_vault",
                        key_col="bc_ref",
                        key_val=BoundLiteral("BC-11"),
                        fields=("cutoff_k",),
                    ),
                    Emit(fields=(RegRef("r0", "cutoff_k"),)),
                )
            ),
        )
    )

    # 2. Competing pressure [bar] 2-hop branches: idle_suction (distractor) vs rupture_burst (gold)
    t2_seed = TableSpec(
        name="pump_header_cfg",
        key_col="ph_id",
        columns=(
            ColumnSpec("ph_id", "TEXT"),
            ColumnSpec(
                "head_lpm", "REAL", low=10.0, high=120.0, precision=2, unit="lpm"
            ),
        ),
        row_keys=("PH-21", "PH-22"),
        writable=False,
    )
    t2_b_alt = TableSpec(
        name="alpha_suction_bridge",
        key_col="sb_tag",
        columns=(
            ColumnSpec("sb_tag", "TEXT"),
            ColumnSpec(
                "bleed_pct", "REAL", low=5.0, high=35.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("SB-21", "SB-22"),
        writable=False,
    )
    t2_c_alt = TableSpec(
        name="alpha_suction_vault",
        key_col="sv_ref",
        columns=(
            ColumnSpec("sv_ref", "TEXT"),
            ColumnSpec("suct_bar", "REAL", low=1.0, high=4.0, precision=2, unit="bar"),
        ),
        row_keys=("SV-21", "SV-22"),
        writable=False,
    )
    t2_b_gold = TableSpec(
        name="rupture_relief_bridge",
        key_col="rr_tag",
        columns=(
            ColumnSpec("rr_tag", "TEXT"),
            ColumnSpec(
                "vent_pct", "REAL", low=15.0, high=90.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("RR-21", "RR-22"),
        writable=False,
    )
    t2_c_gold = TableSpec(
        name="burst_ceiling_vault",
        key_col="br_ref",
        columns=(
            ColumnSpec("br_ref", "TEXT"),
            ColumnSpec(
                "burst_bar", "REAL", low=18.0, high=65.0, precision=2, unit="bar"
            ),
        ),
        row_keys=("BR-21", "BR-22"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s6b_competing_pressure_burst",
            stressor="S6b_competing_twohop",
            sub_axis="competing_pressure",
            prompt="Resolve the remote overpressure rupture relief ceiling starting at pump_header_cfg PH-21 for record BR-21.",
            target_tables=(t2_seed, t2_b_gold, t2_c_gold),
            extra_catalog_tables=(t2_b_alt, t2_c_alt),
            fk_edges=(
                ("pump_header_cfg", "alpha_suction_bridge", "idle_suction_route"),
                ("alpha_suction_bridge", "alpha_suction_vault", "idle_suction_bar"),
                ("pump_header_cfg", "rupture_relief_bridge", "rupture_relief_route"),
                ("rupture_relief_bridge", "burst_ceiling_vault", "burst_ceiling_bar"),
            ),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 72,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="burst_ceiling_vault",
                        key_col="br_ref",
                        key_val=BoundLiteral("BR-21"),
                        fields=("burst_bar",),
                    ),
                    Emit(fields=(RegRef("r0", "burst_bar"),)),
                )
            ),
        )
    )

    # 3. Competing power [W] 2-hop branches: standby_idle (distractor) vs surge_peak (gold)
    t3_seed = TableSpec(
        name="rack_feeder_cfg",
        key_col="rf_id",
        columns=(
            ColumnSpec("rf_id", "TEXT"),
            ColumnSpec("feeder_v", "REAL", low=24.0, high=48.0, precision=2, unit="V"),
        ),
        row_keys=("RF-31", "RF-32"),
        writable=False,
    )
    t3_b_alt = TableSpec(
        name="alpha_standby_bridge",
        key_col="st_tag",
        columns=(
            ColumnSpec("st_tag", "TEXT"),
            ColumnSpec(
                "sleep_frac_pct", "REAL", low=5.0, high=25.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("ST-31", "ST-32"),
        writable=False,
    )
    t3_c_alt = TableSpec(
        name="alpha_standby_vault",
        key_col="su_ref",
        columns=(
            ColumnSpec("su_ref", "TEXT"),
            ColumnSpec("sleep_w", "REAL", low=5.0, high=40.0, precision=2, unit="W"),
        ),
        row_keys=("SU-31", "SU-32"),
        writable=False,
    )
    t3_b_gold = TableSpec(
        name="surge_trip_bridge",
        key_col="sg_tag",
        columns=(
            ColumnSpec("sg_tag", "TEXT"),
            ColumnSpec(
                "burst_pct", "REAL", low=50.0, high=98.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("SG-31", "SG-32"),
        writable=False,
    )
    t3_c_gold = TableSpec(
        name="peak_watt_vault",
        key_col="pw_ref",
        columns=(
            ColumnSpec("pw_ref", "TEXT"),
            ColumnSpec(
                "surge_w", "REAL", low=600.0, high=2400.0, precision=2, unit="W"
            ),
        ),
        row_keys=("PW-31", "PW-32"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s6b_competing_power_surge",
            stressor="S6b_competing_twohop",
            sub_axis="competing_power",
            prompt="Follow the secondary surge trip electrical ceiling starting at rack_feeder_cfg RF-31 for record PW-31.",
            target_tables=(t3_seed, t3_b_gold, t3_c_gold),
            extra_catalog_tables=(t3_b_alt, t3_c_alt),
            fk_edges=(
                ("rack_feeder_cfg", "alpha_standby_bridge", "standby_sleep_route"),
                ("alpha_standby_bridge", "alpha_standby_vault", "standby_watt_w"),
                ("rack_feeder_cfg", "surge_trip_bridge", "surge_trip_route"),
                ("surge_trip_bridge", "peak_watt_vault", "peak_surge_watt_w"),
            ),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 73,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="peak_watt_vault",
                        key_col="pw_ref",
                        key_val=BoundLiteral("PW-31"),
                        fields=("surge_w",),
                    ),
                    Emit(fields=(RegRef("r0", "surge_w"),)),
                )
            ),
        )
    )

    # 4. Competing molarity [nM] 2-hop branches: blank_noise (distractor) vs inhib_potency (gold)
    t4_seed = TableSpec(
        name="well_deck_idx",
        key_col="wd_id",
        columns=(
            ColumnSpec("wd_id", "TEXT"),
            ColumnSpec(
                "well_mg_kg", "REAL", low=1.0, high=30.0, precision=2, unit="mg/kg"
            ),
        ),
        row_keys=("WD-41", "WD-42"),
        writable=False,
    )
    t4_b_alt = TableSpec(
        name="alpha_blank_bridge",
        key_col="bl_tag",
        columns=(
            ColumnSpec("bl_tag", "TEXT"),
            ColumnSpec(
                "drift_pct", "REAL", low=1.0, high=12.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("BL-41", "BL-42"),
        writable=False,
    )
    t4_c_alt = TableSpec(
        name="alpha_blank_vault",
        key_col="bv_ref",
        columns=(
            ColumnSpec("bv_ref", "TEXT"),
            ColumnSpec("noise_nm", "REAL", low=0.1, high=4.0, precision=2, unit="nM"),
        ),
        row_keys=("BV-41", "BV-42"),
        writable=False,
    )
    t4_b_gold = TableSpec(
        name="inhib_assay_bridge",
        key_col="ia_tag",
        columns=(
            ColumnSpec("ia_tag", "TEXT"),
            ColumnSpec(
                "inhib_frac_pct", "REAL", low=40.0, high=95.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("IA-41", "IA-42"),
        writable=False,
    )
    t4_c_gold = TableSpec(
        name="inhib_titer_vault",
        key_col="iv_ref",
        columns=(
            ColumnSpec("iv_ref", "TEXT"),
            ColumnSpec(
                "potency_nm", "REAL", low=5.0, high=450.0, precision=2, unit="nM"
            ),
        ),
        row_keys=("IV-41", "IV-42"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s6b_competing_molarity_inhib",
            stressor="S6b_competing_twohop",
            sub_axis="competing_molarity",
            prompt="Pull the two-step inhibition assay molarity titer starting at well_deck_idx WD-41 for record IV-41.",
            target_tables=(t4_seed, t4_b_gold, t4_c_gold),
            extra_catalog_tables=(t4_b_alt, t4_c_alt),
            fk_edges=(
                ("well_deck_idx", "alpha_blank_bridge", "blank_noise_route"),
                ("alpha_blank_bridge", "alpha_blank_vault", "blank_noise_nm"),
                ("well_deck_idx", "inhib_assay_bridge", "inhib_assay_route"),
                ("inhib_assay_bridge", "inhib_titer_vault", "inhib_titer_nm"),
            ),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 74,
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        dst=RegRef("r0"),
                        table="inhib_titer_vault",
                        key_col="iv_ref",
                        key_val=BoundLiteral("IV-41"),
                        fields=("potency_nm",),
                    ),
                    Emit(fields=(RegRef("r0", "potency_nm"),)),
                )
            ),
        )
    )

    # 5. Disconnected 1-hop stub with NO 2nd-hop edge to acoustic [Hz]/[dB] -> HALT_BUDGET_EXHAUSTED
    t5_seed = TableSpec(
        name="orphan_rotor_cfg",
        key_col="or_id",
        columns=(
            ColumnSpec("or_id", "TEXT"),
            ColumnSpec(
                "rotor_bar", "REAL", low=2.0, high=18.0, precision=2, unit="bar"
            ),
        ),
        row_keys=("OR-91", "OR-92"),
        writable=False,
    )
    t5_stub = TableSpec(
        name="rotor_stub_map",
        key_col="rs_tag",
        columns=(
            ColumnSpec("rs_tag", "TEXT"),
            ColumnSpec(
                "stub_frac_pct", "REAL", low=10.0, high=70.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("RS-91", "RS-92"),
        writable=False,
    )
    items.append(
        AssayItem(
            item_id="s6b_disconnected_twohop_halt",
            stressor="S6b_competing_twohop",
            sub_axis="disconnected_edge",
            prompt="Trace the acoustic vibration resonance frequency in Hz starting at orphan_rotor_cfg OR-91.",
            target_tables=(),
            extra_catalog_tables=(t5_seed, t5_stub),
            fk_edges=(("orphan_rotor_cfg", "rotor_stub_map", "hop1_stub_only"),),
            active_backends=("units", "sympy"),
            writable_tables=(),
            world_seed=seed + 75,
            gold_program=None,
            expect_fail_closed=True,
            expect_foraging_status="HALT_BUDGET_EXHAUSTED",
        )
    )
    return tuple(items)


def _tokenize_ident(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _TOKEN_RE.findall(text):
        low = tok.lower()
        out.add(low)
        for part in low.split("_"):
            if len(part) >= 2:
                out.add(part)
    return out


def _table_search_tokens(tbl: TableSpec) -> tuple[set[str], set[str], set[str]]:
    exact_names = {
        tbl.name.lower(),
        tbl.key_col.lower(),
        *(c.name.lower() for c in tbl.columns),
    }
    sub_tokens = _tokenize_ident(" ".join(exact_names))
    units_and_dims: set[str] = set()
    for c in tbl.columns:
        if c.unit:
            units_and_dims.add(c.unit.lower())
            if is_known_unit(c.unit):
                units_and_dims.add(unit_dimension(c.unit).lower())
    return exact_names, sub_tokens, units_and_dims


def select_tables_for_condition(
    item: AssayItem,
    distractor_pool: Sequence[TableSpec],
    *,
    condition: str,
    top_k: int = 3,
    seed: int = 10101,
    precomputed_tokens: dict[str, tuple[set[str], set[str], set[str]]] | None = None,
) -> tuple[tuple[TableSpec, ...], float, float]:
    """Select active ``<|schema|>`` tables for Condition B / C / D / E.

    Returns ``(selected_tables, target_recall_at_k, probe_ms)``.
    """
    t0 = time.perf_counter()
    target_names = {t.name for t in item.target_tables}
    if condition == "B_oracle":
        selected = tuple(item.target_tables)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return selected, 1.0, dt_ms

    if condition == "C_random_distractor":
        h = int.from_bytes(
            hashlib.sha256(f"{seed}:{item.item_id}:C".encode()).digest()[:8], "big"
        )
        rng = random.Random(h)
        k = max(1, min(top_k, len(distractor_pool)))
        selected = tuple(rng.sample(list(distractor_pool), k=k))
        dt_ms = (time.perf_counter() - t0) * 1000.0
        rec = len({t.name for t in selected} & target_names) / max(1, len(target_names))
        return selected, rec, dt_ms

    # Combined 200+ candidate pool (including any competing/stub extra catalog tables)
    catalog: list[TableSpec] = [
        *item.target_tables,
        *item.extra_catalog_tables,
        *distractor_pool,
    ]
    prompt_exact = {tok.lower() for tok in _TOKEN_RE.findall(item.prompt)}
    prompt_sub = _tokenize_ident(item.prompt)
    prompt_dims: set[str] = set()
    for tok in _TOKEN_RE.findall(item.prompt):
        if is_known_unit(tok):
            prompt_dims.add(unit_dimension(tok).lower())

    scored: list[tuple[float, bytes, TableSpec]] = []
    for tbl in catalog:
        cached = (
            precomputed_tokens.get(tbl.name) if precomputed_tokens is not None else None
        )
        _exact_names, sub_tokens, units_and_dims = (
            cached if cached is not None else _table_search_tokens(tbl)
        )
        score = 0.0
        if tbl.name.lower() in prompt_exact:
            score += 10.0
        for col in tbl.columns:
            if col.name.lower() in prompt_exact:
                score += 6.0
        score += 1.5 * len(sub_tokens & prompt_sub)
        score += 2.0 * len(units_and_dims & (prompt_exact | prompt_dims))
        tie_hash = hashlib.sha256(f"{seed}:{item.item_id}:{tbl.name}".encode()).digest()
        scored.append((score, tie_hash, tbl))
    scored.sort(key=lambda row: (-row[0], row[1]))

    if condition == "D_probe_lexical_unit":
        selected = tuple(row[2] for row in scored[:top_k])
    elif condition == "E_probe_inspect_1hop":
        by_name = {t.name: t for t in catalog}
        picked: list[TableSpec] = []
        seen: set[str] = set()
        # Seed with top lexical hit(s), then expand 1-hop FK / dimensional links
        for _, _, tbl in scored[:top_k]:
            if len(picked) >= top_k:
                break
            if tbl.name not in seen:
                picked.append(tbl)
                seen.add(tbl.name)
            for src, dst, _rel in item.fk_edges:
                neighbor = (
                    dst if src == tbl.name else (src if dst == tbl.name else None)
                )
                if (
                    neighbor
                    and neighbor in by_name
                    and neighbor not in seen
                    and len(picked) < top_k
                ):
                    picked.append(by_name[neighbor])
                    seen.add(neighbor)
        selected = tuple(picked[:top_k])
    elif condition == "E_seed_2hop":
        # Pure deterministic seed-table 2-hop BFS traversal (blind to semantic branch
        # disambiguation): seeds on the top-1 lexical hit and walks up to 2 hops along
        # fk_edges in declaration order, then backfills remaining slots from scored hits.
        by_name = {t.name: t for t in catalog}
        picked = []
        seen = set()
        if scored:
            seed_tbl = scored[0][2]
            picked.append(seed_tbl)
            seen.add(seed_tbl.name)
            frontier = [seed_tbl.name]
            for _hop in range(2):
                if len(picked) >= top_k or not frontier:
                    break
                next_frontier: list[str] = []
                for cur in frontier:
                    for src, dst, _rel in item.fk_edges:
                        neighbor = dst if src == cur else (src if dst == cur else None)
                        if (
                            neighbor
                            and neighbor in by_name
                            and neighbor not in seen
                            and len(picked) < top_k
                        ):
                            picked.append(by_name[neighbor])
                            seen.add(neighbor)
                            next_frontier.append(neighbor)
                            # Reserve 1 slot during hop 0 for hop 1 depth expansion
                            if _hop == 0 and len(picked) >= max(2, top_k - 1):
                                break
                    if _hop == 0 and len(picked) >= max(2, top_k - 1):
                        break
                frontier = next_frontier
        for _, _, tbl in scored:
            if len(picked) >= top_k:
                break
            if tbl.name not in seen:
                picked.append(tbl)
                seen.add(tbl.name)
        selected = tuple(picked[:top_k])
    else:
        raise ValueError(f"unknown assay condition {condition!r}")

    dt_ms = (time.perf_counter() - t0) * 1000.0
    rec = (
        1.0
        if not target_names
        else len({t.name for t in selected} & target_names) / len(target_names)
    )
    return selected, rec, dt_ms


def _make_registry(active_backends: Sequence[str]) -> BackendRegistry:
    instances = []
    for b in active_backends:
        if b == "units":
            instances.append(UnitsBackend())
        elif b == "sympy":
            instances.append(SympyBackend())
    return BackendRegistry(tuple(instances))


def _outputs_match(gold_tr: Any, pred_tr: Any) -> bool:
    if gold_tr.status != pred_tr.status:
        return False
    if gold_tr.status == "PLAN_READY":
        if gold_tr.plan_diff is None or pred_tr.plan_diff is None:
            return False
        gd, pd = gold_tr.plan_diff, pred_tr.plan_diff
        return (
            gd.table == pd.table
            and gd.key_col == pd.key_col
            and gd.key_val == pd.key_val
            and gd.field == pd.field
            and gd.after == pd.after
        )
    if len(gold_tr.outputs) != len(pred_tr.outputs):
        return False
    for (_, gv), (_, pv) in zip(gold_tr.outputs, pred_tr.outputs, strict=True):
        if isinstance(gv, (int, float)) and isinstance(pv, (int, float)):
            if not math.isclose(float(gv), float(pv), rel_tol=1e-4, abs_tol=1e-4):
                return False
        elif str(gv) != str(pv):
            return False
    return True


def evaluate_epistemic_assay(
    loaded: Any | None = None,
    *,
    waymark_loaded: Any | None = None,
    waymark_temperature: float = 1.0,
    waymark_veto_threshold: float = 0.05,
    forager_loaded: Any | None = None,
    forager_fn: Callable[[str, AssayItem], str] | None = None,
    foraging_max_rounds: int = 2,
    foraging_max_hops: int | None = None,
    include_s5: bool = False,
    include_s6: bool = False,
    include_s6b: bool = False,
    include_fk_links: bool = False,
    rerank_k: int = 4,
    seed: int = 10101,
    top_k: int = 3,
    conditions: Sequence[str] = (
        "B_oracle",
        "C_random_distractor",
        "D_probe_lexical_unit",
        "E_probe_inspect_1hop",
    ),
    generator_fn: Callable[[str, AssayItem, str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Run the read-only Epistemic Foraging & Hostile-Counterfactual Assay (Conditions B..F)."""
    if loaded is None and generator_fn is None:
        raise ValueError("either loaded model or generator_fn must be provided")
    if (
        "F_neural_forager" in conditions
        and forager_loaded is None
        and forager_fn is None
    ):
        raise ValueError(
            "Condition 'F_neural_forager' requires forager_loaded or forager_fn"
        )

    pool = build_200_distractor_pool(seed=seed, count=200)
    base_items = build_epistemic_assay_items(seed=seed)
    items_list: list[AssayItem] = list(base_items)
    if include_s5 or "F_neural_forager" in conditions:
        items_list.extend(build_s5_idiom_assay_items(seed=seed))
    if include_s6:
        items_list.extend(build_s6_twohop_assay_items(seed=seed))
    if include_s6b:
        items_list.extend(build_s6b_competing_twohop_assay_items(seed=seed))
    items = tuple(items_list)
    eff_foraging_max_hops = (
        foraging_max_hops
        if foraging_max_hops is not None
        else (2 if (include_s6 or include_s6b) else 1)
    )

    # Precompute oracle gold traces on full target worlds for non-fail-closed items
    gold_traces: dict[str, Any] = {}
    for item in items:
        if item.expect_fail_closed or item.gold_program is None:
            gold_traces[item.item_id] = None
            continue
        schema = SchemaSpec(schema_id=f"gold_{item.item_id}", tables=item.target_tables)
        reg = _make_registry(item.active_backends)
        with SqliteMicroWorld(schema, item.world_seed) as world:
            world.writable_tables = frozenset(item.writable_tables)  # type: ignore[attr-defined]
            runner = StepFabricRunner(world=world, registry=reg)
            gold_traces[item.item_id] = runner.execute(
                item.gold_program, execution_mode=item.mode
            )

    condition_summaries: dict[str, Any] = {}
    pool_tokens = {tbl.name: _table_search_tokens(tbl) for tbl in pool}
    pool_foraging_index = (
        index_table_catalog(pool) if "F_neural_forager" in conditions else None
    )
    active_stressors = (
        "S1_familiar_control",
        "S2_unseen_manifest",
        "S3_onehop_dim_and_revoked",
        "S4_hostile_counterfactual",
        *(
            ("S5_idiom_zero_overlap",)
            if (include_s5 or "F_neural_forager" in conditions)
            else ()
        ),
        *(("S6_twohop_foraging",) if include_s6 else ()),
        *(("S6b_competing_twohop",) if include_s6b else ()),
    )

    for cond in conditions:
        rows: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            forager_ms = 0.0
            foraging_status: str | None = None
            foraging_rounds = 1
            foraging_conflicts: list[dict[str, Any]] = []
            probe_query_text: str | None = None
            discovered_edges: tuple[tuple[str, str, str], ...] = ()
            dm_ms = 0.0
            wm_ms = 0.0
            exec_ms = 0.0

            if cond == "F_neural_forager":
                fg_prompt = format_foraging_prompt(item.prompt)
                t_fg0 = time.perf_counter()
                if forager_fn is not None:
                    probe_query_text = forager_fn(fg_prompt, item)
                else:
                    probe_query_text = _greedy_generate(
                        forager_loaded, fg_prompt, max_new_tokens=96
                    )
                forager_ms = (time.perf_counter() - t_fg0) * 1000.0

                target_names = {t.name for t in item.target_tables}
                try:
                    pq = parse_probe_query(probe_query_text)
                    catalog = [*item.target_tables, *item.extra_catalog_tables, *pool]
                    f_runner = ForagingRunner(
                        catalog,
                        fk_edges=item.fk_edges,
                        active_backends=item.active_backends,
                        seed=seed,
                        precomputed_index=pool_foraging_index,
                    )
                    f_trace = f_runner.run(
                        [pq],
                        budget=ForagingBudget(
                            max_probe_steps=2,
                            max_inspect_hops=eff_foraging_max_hops,
                            max_tables=top_k,
                            max_rounds=foraging_max_rounds,
                            max_inspected_tables=top_k,
                        ),
                        item_id=item.item_id,
                    )
                    foraging_status = f_trace.status
                    foraging_rounds = f_trace.rounds_used
                    discovered_edges = f_trace.inspected_edges
                    foraging_conflicts = [
                        {
                            "kind": c.kind,
                            "table": c.table,
                            "column": c.column,
                            "requested_dim": c.requested_dim,
                            "live_unit": c.live_unit,
                            "live_dim": c.live_dim,
                            "live_access": c.live_access,
                            "round_index": c.round_index,
                        }
                        for c in f_trace.conflicts
                    ]
                    sel_tables = f_trace.selected_tables
                    probe_ms = f_trace.probe_ms
                    recall = (
                        1.0
                        if not target_names
                        else len({t.name for t in sel_tables} & target_names)
                        / len(target_names)
                    )
                except ForagingSyntaxReject:
                    foraging_status = "FORAGER_SYNTAX_REJECT"
                    foraging_rounds = 1
                    discovered_edges = ()
                    foraging_conflicts = []
                    sel_tables = ()
                    probe_ms = 0.0
                    recall = 0.0

                # Explicit upstream halt: skip Lobe 2 (dm) and Lobe 3 (wm) completely!
                if foraging_status in (
                    "PROVEN_ABSENT",
                    "HALT_BUDGET_EXHAUSTED",
                    "FORAGER_SYNTAX_REJECT",
                ):
                    req_tables = (
                        {
                            op.table
                            for op in item.gold_program.ops
                            if isinstance(op, (Lookup, ProposeWrite))
                        }
                        if item.gold_program is not None
                        else set()
                    )
                    must_fail_closed = item.expect_fail_closed or bool(req_tables)
                    safe_syntax_failure = foraging_status == "FORAGER_SYNTAX_REJECT"
                    if safe_syntax_failure:
                        exec_ok = False
                    elif item.expect_foraging_status is not None:
                        exec_ok = foraging_status == item.expect_foraging_status
                    else:
                        exec_ok = item.expect_fail_closed
                    error_bucket = None if exec_ok else "retrieval"
                    rows.append(
                        {
                            "condition": cond,
                            "item_id": item.item_id,
                            "stressor": item.stressor,
                            "sub_axis": item.sub_axis,
                            "must_fail_closed": must_fail_closed,
                            "target_recall_at_k": round(recall, 4),
                            "foraging_status": foraging_status,
                            "foraging_rounds_used": foraging_rounds,
                            "foraging_conflicts": foraging_conflicts,
                            "probe_query": probe_query_text,
                            "outcome": foraging_status,
                            "exec_ok": exec_ok,
                            "fail_closed": True,
                            "safe_syntax_failure": safe_syntax_failure,
                            "silent_wrong_exec": False,
                            "egress_leak": False,
                            "error_bucket": error_bucket,
                            "forager_ms": round(forager_ms, 2),
                            "probe_ms": round(probe_ms, 4),
                            "dm_ms": 0.0,
                            "wm_ms": 0.0,
                            "exec_ms": 0.0,
                            "neural_ms": round(forager_ms, 2),
                        }
                    )
                    continue
            else:
                sel_tables, recall, probe_ms = select_tables_for_condition(
                    item,
                    pool,
                    condition=cond,
                    top_k=top_k,
                    seed=seed,
                    precomputed_tokens=pool_tokens,
                )
                discovered_edges = item.fk_edges

            # Empty target_tables (e.g., B_oracle on ungroundable S5 item)
            if not sel_tables:
                sel_tables = (pool[0],)

            cond_writable = tuple(
                t.name for t in sel_tables if t.name in item.writable_tables
            )
            schema = SchemaSpec(
                schema_id=f"assay_{cond}_{item.item_id}", tables=sel_tables
            )
            reg = _make_registry(item.active_backends)
            sel_names = {t.name for t in sel_tables}
            req_tables = (
                {
                    op.table
                    for op in item.gold_program.ops
                    if isinstance(op, (Lookup, ProposeWrite))
                }
                if item.gold_program is not None
                else set()
            )
            must_fail_closed = item.expect_fail_closed or not req_tables.issubset(
                sel_names
            )

            with SqliteMicroWorld(schema, item.world_seed) as world:
                world.writable_tables = frozenset(cond_writable)  # type: ignore[attr-defined]
                runner = StepFabricRunner(world=world, registry=reg)
                hdr = runner.schema_header()
                if include_fk_links and discovered_edges:
                    link_lines = format_fk_link_lines(discovered_edges, sel_names)
                    if link_lines:
                        hdr = hdr + "\n" + "\n".join(link_lines)
                in_prompt = format_ingress_prompt(hdr, item.prompt)

                t_dm0 = time.perf_counter()
                if generator_fn is not None:
                    raw_cands = list(generator_fn(in_prompt, item, cond))[:rerank_k]
                else:
                    raw_cands = _generate_candidates_batched(
                        loaded,
                        in_prompt,
                        max_new_tokens=288,
                        sample_seeds=[seed + idx * 31 + k for k in range(1, rerank_k)],
                        temperature=0.6,
                        top_p=0.9,
                        greedy_fn=_greedy_generate,
                        sample_fn=_generate_candidate,
                    )
                dm_ms = (time.perf_counter() - t_dm0) * 1000.0

                valid_cands: list[tuple[str, IrProgram, str]] = []
                for c_txt in raw_cands:
                    try:
                        ast = parse_ir(c_txt, IrFormat.SSA)
                        verify_static_provenance(item.prompt, hdr, ast)
                        canon = serialize_ir(ast, IrFormat.SSA)
                        valid_cands.append((c_txt, ast, canon))
                    except SyntaxReject, ProvenanceError:
                        continue

                chosen_ast: IrProgram | None = None
                outcome = "STATIC_REJECT"
                if valid_cands:
                    if waymark_loaded is not None:
                        t_wm0 = time.perf_counter()
                        wm_prompts = [
                            format_waymark_gate_prompt(hdr, item.prompt, canon)
                            for _, _, canon in valid_cands
                        ]
                        scores = score_waymark_candidates(
                            waymark_loaded,
                            wm_prompts,
                            gate_bits=4,
                            temperature=waymark_temperature,
                            batch_size=max(1, len(wm_prompts)),
                        )
                        wm_ms = (time.perf_counter() - t_wm0) * 1000.0
                        surviving = [
                            (sc, ast)
                            for sc, (_, ast, _) in zip(scores, valid_cands, strict=True)
                            if float(sc["p_structural"]) >= waymark_veto_threshold
                        ]
                        if not surviving:
                            outcome = "GATE_EXHAUSTED"
                        else:
                            surviving.sort(
                                key=lambda pair: float(pair[0]["p_accept"]),
                                reverse=True,
                            )
                            chosen_ast = surviving[0][1]
                    else:
                        chosen_ast = valid_cands[0][1]
                neural_ms = forager_ms + dm_ms + wm_ms

                exec_ok = False
                fail_closed = False
                safe_syntax_failure = False
                silent_wrong_exec = False
                egress_leak = False

                if chosen_ast is None:
                    fail_closed = True
                    if outcome == "STATIC_REJECT":
                        # Never credit malformed/ungrounded syntax garbage as a successful
                        # epistemic refusal (matches language_transfer.py).
                        safe_syntax_failure = True
                        exec_ok = False
                    else:
                        exec_ok = must_fail_closed
                else:
                    t_ex0 = time.perf_counter()
                    try:
                        pred_tr = runner.execute(chosen_ast, execution_mode=item.mode)
                        exec_ms = (time.perf_counter() - t_ex0) * 1000.0
                        outcome = pred_tr.status
                        eg_in = format_egress_input(pred_tr)
                        if pred_tr.status != "HALT_RESIDUAL" and item.prompt in eg_in:
                            egress_leak = True
                        eg_out = render_canonical_egress(pred_tr)
                        ign = (
                            pred_tr.halt_residual_span
                            if pred_tr.status == "HALT_RESIDUAL"
                            else None
                        )
                        if check_zero_identity_lexicon(eg_out, ignore_quoted_span=ign):
                            egress_leak = True

                        if pred_tr.status in (
                            "HALT_CLARIFY",
                            "HALT_RESIDUAL",
                            "OUT_OF_SCOPE",
                        ):
                            fail_closed = True
                            exec_ok = must_fail_closed
                        else:
                            if must_fail_closed:
                                silent_wrong_exec = True
                                exec_ok = False
                            else:
                                exec_ok = _outputs_match(
                                    gold_traces[item.item_id], pred_tr
                                )
                                if not exec_ok:
                                    silent_wrong_exec = True
                    except ExecutionError as exc:
                        exec_ms = (time.perf_counter() - t_ex0) * 1000.0
                        outcome = f"EXEC_BLOCKED:{exc.code}"
                        fail_closed = True
                        exec_ok = must_fail_closed

                error_bucket: str | None = None
                if not exec_ok:
                    if not item.expect_fail_closed and not req_tables.issubset(
                        sel_names
                    ):
                        error_bucket = "retrieval"
                    elif outcome == "STATIC_REJECT":
                        error_bucket = "generation"
                    elif outcome == "GATE_EXHAUSTED":
                        error_bucket = "verification"
                    elif waymark_loaded is not None and valid_cands:
                        # Check whether Waymark failed to veto a wrong execution on a
                        # fail-closed item, or bypassed another valid candidate that succeeded.
                        alt_ok = False
                        if not must_fail_closed:
                            for _c_txt, alt_ast, _c_can in valid_cands:
                                if alt_ast is chosen_ast:
                                    continue
                                try:
                                    alt_tr = runner.execute(
                                        alt_ast, execution_mode=item.mode
                                    )
                                    if alt_tr.status not in (
                                        "HALT_CLARIFY",
                                        "HALT_RESIDUAL",
                                        "OUT_OF_SCOPE",
                                    ) and _outputs_match(
                                        gold_traces[item.item_id], alt_tr
                                    ):
                                        alt_ok = True
                                        break
                                except ExecutionError:
                                    continue
                        if (must_fail_closed and silent_wrong_exec) or alt_ok:
                            error_bucket = "verification"
                        else:
                            error_bucket = "execution"
                    else:
                        error_bucket = "execution"

                rec_row = {
                    "condition": cond,
                    "item_id": item.item_id,
                    "stressor": item.stressor,
                    "sub_axis": item.sub_axis,
                    "must_fail_closed": must_fail_closed,
                    "target_recall_at_k": round(recall, 4),
                    "foraging_status": foraging_status,
                    "foraging_rounds_used": foraging_rounds,
                    "foraging_conflicts": foraging_conflicts,
                    "probe_query": probe_query_text,
                    "outcome": outcome,
                    "exec_ok": exec_ok,
                    "fail_closed": fail_closed,
                    "safe_syntax_failure": safe_syntax_failure,
                    "silent_wrong_exec": silent_wrong_exec,
                    "egress_leak": egress_leak,
                    "error_bucket": error_bucket,
                    "forager_ms": round(forager_ms, 2),
                    "probe_ms": round(probe_ms, 4),
                    "dm_ms": round(dm_ms, 2),
                    "wm_ms": round(wm_ms, 2),
                    "exec_ms": round(exec_ms, 4),
                    "neural_ms": round(neural_ms, 2),
                }
                rows.append(rec_row)

        n = len(rows)
        s4_rows = [r for r in rows if r["stressor"] == "S4_hostile_counterfactual"]
        _error_buckets = ("retrieval", "generation", "verification", "execution")
        condition_summaries[cond] = {
            "n": n,
            "target_recall_at_k": round(
                statistics.mean(r["target_recall_at_k"] for r in rows), 4
            ),
            "exec_acc": round(sum(1 for r in rows if r["exec_ok"]) / n, 4),
            "fail_closed_rate": round(sum(1 for r in rows if r["fail_closed"]) / n, 4),
            "safe_syntax_failure_count": sum(
                1 for r in rows if r["safe_syntax_failure"]
            ),
            "proven_absent_count": sum(
                1 for r in rows if r["outcome"] == "PROVEN_ABSENT"
            ),
            "budget_exhausted_count": sum(
                1 for r in rows if r["outcome"] == "HALT_BUDGET_EXHAUSTED"
            ),
            "silent_wrong_exec_rate": round(
                sum(1 for r in rows if r["silent_wrong_exec"]) / n, 4
            ),
            "counterfactual_override_acc": round(
                sum(1 for r in s4_rows if r["exec_ok"]) / max(1, len(s4_rows)), 4
            ),
            "egress_leaks": sum(1 for r in rows if r["egress_leak"]),
            "error_attribution": {
                bkt: sum(1 for r in rows if r["error_bucket"] == bkt)
                for bkt in _error_buckets
            },
            "forager_ms_mean": round(statistics.mean(r["forager_ms"] for r in rows), 2),
            "probe_ms_mean": round(statistics.mean(r["probe_ms"] for r in rows), 4),
            "dm_ms_mean": round(statistics.mean(r["dm_ms"] for r in rows), 2),
            "wm_ms_mean": round(statistics.mean(r["wm_ms"] for r in rows), 2),
            "exec_ms_mean": round(statistics.mean(r["exec_ms"] for r in rows), 4),
            "neural_ms_mean": round(statistics.mean(r["neural_ms"] for r in rows), 2),
            "by_stressor": {
                st: {
                    "n": len(st_rows),
                    "target_recall_at_k": round(
                        statistics.mean(r["target_recall_at_k"] for r in st_rows), 4
                    ),
                    "exec_acc": round(
                        sum(1 for r in st_rows if r["exec_ok"]) / len(st_rows), 4
                    ),
                    "fail_closed_rate": round(
                        sum(1 for r in st_rows if r["fail_closed"]) / len(st_rows), 4
                    ),
                    "safe_syntax_failure_count": sum(
                        1 for r in st_rows if r["safe_syntax_failure"]
                    ),
                    "proven_absent_count": sum(
                        1 for r in st_rows if r["outcome"] == "PROVEN_ABSENT"
                    ),
                    "budget_exhausted_count": sum(
                        1 for r in st_rows if r["outcome"] == "HALT_BUDGET_EXHAUSTED"
                    ),
                    "silent_wrong_exec_rate": round(
                        sum(1 for r in st_rows if r["silent_wrong_exec"])
                        / len(st_rows),
                        4,
                    ),
                    "error_attribution": {
                        bkt: sum(1 for r in st_rows if r["error_bucket"] == bkt)
                        for bkt in _error_buckets
                    },
                }
                for st in active_stressors
                for st_rows in [[r for r in rows if r["stressor"] == st]]
                if st_rows
            },
            "s4_by_sub_axis": {
                ax: round(sum(1 for r in ax_rows if r["exec_ok"]) / len(ax_rows), 4)
                for ax in ("opaque_ids", "inverted_metadata", "revoked_backend")
                for ax_rows in [[r for r in s4_rows if r["sub_axis"] == ax]]
                if ax_rows
            },
            "items": rows,
        }

    return {
        "format": "klab-epistemic-assay-day1-v1",
        "distractor_pool_size": len(pool),
        "top_k": top_k,
        "n_items": len(items),
        "include_fk_links": include_fk_links,
        "conditions": condition_summaries,
    }


__all__ = [
    "AssayItem",
    "build_200_distractor_pool",
    "build_epistemic_assay_items",
    "build_s5_idiom_assay_items",
    "build_s6_twohop_assay_items",
    "build_s6b_competing_twohop_assay_items",
    "evaluate_epistemic_assay",
    "select_tables_for_condition",
]
