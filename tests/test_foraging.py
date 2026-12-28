"""Unit tests for the bounded, read-only upstream Epistemic Foraging stage (Rung 12)."""

from __future__ import annotations

import pytest

from klab.ir import ColumnSpec, TableSpec
from klab.ir.foraging import (
    ForagingBudget,
    ForagingRunner,
    ForagingSyntaxReject,
    ProbeQuery,
    TypedHoleSketch,
    normalize_dimension_token,
    parse_probe_query,
    serialize_probe_query,
)
from klab.probes.epistemic_assay import build_200_distractor_pool


def test_probe_query_strict_roundtrip_and_zero_fallback_reject() -> None:
    q = ProbeQuery(
        terms=("feeder", "current", "voltage"),
        dims=("A", "V", "W"),
        access="ro",
        required_backends=("units",),
    )
    ser = serialize_probe_query(q)
    assert ser == (
        "PROBE(terms=[ feeder, current, voltage ], dims=[ A, V, W ], "
        "access=ro, backends=[ units ])"
    )
    parsed = parse_probe_query(ser)
    assert parsed == q
    # Compact spacing also parses cleanly to identical ProbeQuery
    compact = "PROBE(terms=[feeder,current,voltage], dims=[A,V,W], access=ro, backends=[units])"
    assert parse_probe_query(compact) == q

    # Hard zero-fallback syntax rejections
    for bad in (
        "SELECT * FROM tables",
        "PROBE()",
        "PROBE(terms=[], dims=[])",
        "PROBE(terms=[ a ], access=admin)",
        "PROBE(terms=[ a ], foo=[ b ])",
        "PROBE(terms=[ a ])\nPROBE(terms=[ b ])",
        "PROBE(terms=[ bad token ])",
    ):
        with pytest.raises(ForagingSyntaxReject):
            parse_probe_query(bad)


def test_foraging_distinguishes_proven_absent_from_budget_exhausted() -> None:
    pool = build_200_distractor_pool(seed=10101, count=200)
    runner = ForagingRunner(
        pool,
        active_backends=("units", "sympy"),  # fts and repo absent!
        seed=10101,
    )

    # 1. Exhaustive capability check -> PROVEN_ABSENT (0 probe steps needed)
    tr_absent = runner.run(
        [ProbeQuery(terms=("abstract", "paper"), required_backends=("fts",))],
        budget=ForagingBudget(max_probe_steps=2, max_inspect_hops=1, max_tables=3),
        item_id="test_absent_fts",
    )
    assert tr_absent.status == "PROVEN_ABSENT"
    assert "backend:fts" in tr_absent.absent_capabilities
    assert tr_absent.steps_used == 0
    assert tr_absent.selected_tables == ()

    # 2. Ungroundable physical dimension across 200+ tables -> HALT_BUDGET_EXHAUSTED
    #    (never masquerades as PROVEN_ABSENT!)
    tr_budget = runner.run(
        [
            ProbeQuery(terms=("acoustic", "damping"), dims=("Hz", "dB"), access="ro"),
            ProbeQuery(terms=("resonance", "vibration"), dims=("Hz",), access="ro"),
            ProbeQuery(terms=("extra_ignored_step",), dims=("Hz",), access="ro"),
        ],
        budget=ForagingBudget(max_probe_steps=2, max_inspect_hops=1, max_tables=3),
        item_id="test_ungroundable_acoustic",
    )
    assert tr_budget.status == "HALT_BUDGET_EXHAUSTED"
    assert tr_budget.absent_capabilities == ()
    assert tr_budget.steps_used == 2  # strictly bounded by max_probe_steps=2
    assert len(tr_budget.queries) == 2

    # 3. Exhaustive access=rw check when zero tables are writable -> PROVEN_ABSENT
    ro_only = tuple(
        TableSpec(
            name=t.name,
            key_col=t.key_col,
            columns=t.columns,
            row_keys=t.row_keys,
            writable=False,
        )
        for t in pool[:20]
    )
    ro_runner = ForagingRunner(ro_only, active_backends=("units",), seed=10101)
    tr_rw = ro_runner.run(
        [ProbeQuery(terms=("mass",), dims=("kg",), access="rw")],
        item_id="test_no_rw",
    )
    assert tr_rw.status == "PROVEN_ABSENT"
    assert "access:rw" in tr_rw.absent_capabilities


def test_foraging_1hop_dimensional_unification_a_plus_v_grounds_w() -> None:
    pool = build_200_distractor_pool(seed=10101, count=200)
    tbl_a = TableSpec(
        name="pdu_branch_amps",
        key_col="br_code",
        columns=(
            ColumnSpec("br_code", "TEXT"),
            ColumnSpec("amp_draw", "REAL", low=2.0, high=40.0, precision=2, unit="A"),
        ),
        row_keys=("BR-42",),
        writable=False,
    )
    tbl_v = TableSpec(
        name="bus_potential",
        key_col="pot_code",
        columns=(
            ColumnSpec("pot_code", "TEXT"),
            ColumnSpec("line_v", "REAL", low=12.0, high=240.0, precision=2, unit="V"),
        ),
        row_keys=("NV-42",),
        writable=False,
    )
    runner = ForagingRunner(
        [*pool, tbl_a, tbl_v],
        fk_edges=(("pdu_branch_amps", "bus_potential", "power_dim_W:A*V"),),
        active_backends=("units", "sympy"),
        seed=10101,
    )
    # Sketch requires [W] (power), which neither table exposes directly;
    # PROBE finds [A] and 1-hop INSPECT pulls linked [V] to unify [A]+[V] -> [W]!
    tr = runner.run(
        [ProbeQuery(terms=("juice", "electrical"), dims=("W", "A"), access="ro")],
        sketch=TypedHoleSketch(required_dims=("W",), access="ro"),
        budget=ForagingBudget(max_probe_steps=2, max_inspect_hops=1, max_tables=3),
        item_id="test_unify_w",
    )
    assert tr.status == "GROUNDED"
    sel_names = {t.name for t in tr.selected_tables}
    assert {"pdu_branch_amps", "bus_potential"}.issubset(sel_names)
    assert "power" in tr.grounded_dims
    assert tr.ungrounded_dims == ()
    assert ("pdu_branch_amps", "bus_potential", "power_dim_W:A*V") in tr.inspected_edges


def test_foraging_seeded_hash_tie_breaking_not_alphabetical() -> None:
    pool = build_200_distractor_pool(seed=10101, count=200)
    # Add a table whose name sorts first alphabetically ('aaa_first_table')
    aaa = TableSpec(
        name="aaa_first_table",
        key_col="aaa_id",
        columns=(
            ColumnSpec("aaa_id", "TEXT"),
            ColumnSpec("val_w", "REAL", low=1.0, high=10.0, precision=2, unit="W"),
        ),
        row_keys=("A-1",),
        writable=False,
    )
    runner = ForagingRunner([aaa, *pool], seed=10101)
    # Query with zero overlap against any table -> all scores 0.0 -> must NOT deterministically pick 'aaa_first_table'
    hits_top1 = 0
    for i in range(25):
        res = runner.probe(
            ProbeQuery(terms=("nonexistent_xyz",), dims=("Hz",)),
            item_id=f"zero_score_{i}",
            max_k=1,
        )
        if res[0].name == "aaa_first_table":
            hits_top1 += 1
    assert hits_top1 <= 3, f"Alphabetical bias detected: {hits_top1}/25"
    assert normalize_dimension_token("nM") == "molarity"
    assert normalize_dimension_token("degC") == "temperature"
    assert normalize_dimension_token("W") == "power"
    assert normalize_dimension_token("kJ") == "energy"
    assert normalize_dimension_token("kWh") == "energy"


def test_foraging_strict_arg_kinds_max_k_roundtrip_and_explicit_sketch_partial_dims() -> (
    None
):
    from klab.ir.foraging import index_table_catalog

    # Mismatched arg kinds MUST fail loudly (zero silent drop to default/empty)
    for bad in (
        "PROBE(terms=foo, dims=[ W ], access=ro)",
        "PROBE(terms=[ foo ], access=[ ro ])",
        "PROBE(terms=[ foo ], max_k=[ 5 ])",
        "PROBE(terms=[ foo ], dims=W, access=ro)",
        "PROBE(terms=[ foo ], backends=fts, access=ro)",
    ):
        with pytest.raises(ForagingSyntaxReject) as exc:
            parse_probe_query(bad)
        assert exc.value.code == "INVALID_ARG_KIND"

    # Non-default max_k round-trips losslessly; default max_k=3 stays compact
    q7 = ProbeQuery(terms=("foo",), dims=("W",), access="ro", max_k=7)
    s7 = serialize_probe_query(q7)
    assert "max_k=7" in s7
    assert parse_probe_query(s7) == q7
    q3 = ProbeQuery(terms=("foo",), dims=("W",), access="ro", max_k=3)
    assert "max_k=" not in serialize_probe_query(q3)

    # Explicit multi-dim TypedHoleSketch fails closed if any required dim is ungrounded
    pool = build_200_distractor_pool(seed=10101, count=50)
    power_tbl = TableSpec(
        name="power_supply_unit",
        key_col="psu_id",
        columns=(
            ColumnSpec("psu_id", "TEXT"),
            ColumnSpec("load_w", "REAL", low=10.0, high=500.0, precision=2, unit="W"),
        ),
        row_keys=("PSU-1",),
        writable=False,
    )
    pre = index_table_catalog(pool)
    runner = ForagingRunner([power_tbl, *pool], seed=10101, precomputed_index=pre)
    tr = runner.run(
        [ProbeQuery(terms=("power", "acoustic"), dims=("W", "dB"), access="ro")],
        sketch=TypedHoleSketch(required_dims=("W", "dB"), access="ro"),
        budget=ForagingBudget(max_probe_steps=2, max_inspect_hops=1, max_tables=3),
        item_id="partial_sketch_test",
    )
    assert tr.status == "HALT_BUDGET_EXHAUSTED"
    assert tr.grounded_dims == ("power",)
    assert tr.ungrounded_dims == ("acoustic",)


def test_closed_loop_foraging_resolves_dim_conflict_blocks_ro_access_and_preserves_ungroundable() -> (
    None
):
    """Rung 16: DIM_CONFLICT resolves in Round 2; ACCESS_CONFLICT -> PROVEN_ABSENT; acoustic -> HALT_BUDGET_EXHAUSTED."""
    from klab.ir.foraging import ForagingConflictObservation

    pool = build_200_distractor_pool(seed=10101, count=200)
    read_cache_rw = TableSpec(
        name="read_cache",
        key_col="rc_id",
        columns=(
            ColumnSpec("rc_id", "TEXT"),
            ColumnSpec(
                "mass_tag", "REAL", low=20.0, high=400.0, precision=2, unit="nM"
            ),
        ),
        row_keys=("RC-10", "RC-11"),
        writable=True,
    )
    edit_log_ro = TableSpec(
        name="edit_log",
        key_col="el_id",
        columns=(
            ColumnSpec("el_id", "TEXT"),
            ColumnSpec(
                "mass_tag", "REAL", low=20.0, high=400.0, precision=2, unit="nM"
            ),
        ),
        row_keys=("EL-10", "EL-11"),
        writable=False,
    )
    runner = ForagingRunner([read_cache_rw, edit_log_ro, *pool], seed=10101)

    # 1. Open-loop (max_rounds=1) halts on mass_tag [nM] vs guessed kDa;
    #    Closed-loop (max_rounds=2) observes DIM_CONFLICT and grounds in Round 2!
    hostile_q = ProbeQuery(terms=("read_cache", "mass_tag"), dims=("kDa",), access="rw")
    tr_open = runner.run(
        [hostile_q],
        budget=ForagingBudget(
            max_probe_steps=2, max_inspect_hops=1, max_tables=3, max_rounds=1
        ),
        item_id="hostile_open",
    )
    assert tr_open.status == "HALT_BUDGET_EXHAUSTED"
    assert tr_open.rounds_used == 1
    assert len(tr_open.conflicts) == 1
    assert tr_open.conflicts[0].kind == "DIM_CONFLICT"
    assert tr_open.conflicts[0].table == "read_cache"
    assert tr_open.conflicts[0].column == "mass_tag"
    assert tr_open.conflicts[0].requested_dim == "molecular_mass"
    assert tr_open.conflicts[0].live_unit == "nM"
    assert tr_open.conflicts[0].live_dim == "molarity"

    tr_closed = runner.run(
        [hostile_q],
        budget=ForagingBudget(
            max_probe_steps=2, max_inspect_hops=1, max_tables=3, max_rounds=2
        ),
        item_id="hostile_closed",
    )
    assert tr_closed.status == "GROUNDED"
    assert tr_closed.rounds_used == 2
    assert tr_closed.steps_used == 2
    assert tr_closed.conflicts[0].kind == "DIM_CONFLICT"
    assert tr_closed.selected_tables[0].name == "read_cache"
    assert "molarity" in tr_closed.grounded_dims

    # 2. Custom reprobe_fn receives the structured ForagingConflictObservation
    seen_conflicts: list[tuple[ForagingConflictObservation, ...]] = []

    def _custom_reprobe(
        prev_q: tuple[ProbeQuery, ...],
        conflicts: tuple[ForagingConflictObservation, ...],
    ) -> list[ProbeQuery]:
        seen_conflicts.append(conflicts)
        return [
            ProbeQuery(
                terms=prev_q[0].terms,
                dims=(conflicts[0].live_unit or "nM",),
                access=prev_q[0].access,
            )
        ]

    tr_custom = runner.run(
        [hostile_q],
        budget=ForagingBudget(max_rounds=2),
        item_id="hostile_custom",
        reprobe_fn=_custom_reprobe,
    )
    assert tr_custom.status == "GROUNDED"
    assert tr_custom.rounds_used == 2
    assert len(seen_conflicts) == 1 and seen_conflicts[0][0].live_unit == "nM"

    # 3. ACCESS_CONFLICT on [ro] table under access=rw -> PROVEN_ABSENT even when other [rw] tables exist
    tr_ro_write = runner.run(
        [ProbeQuery(terms=("edit_log", "mass_tag"), dims=("nM",), access="rw")],
        budget=ForagingBudget(max_rounds=2),
        item_id="ro_access_conflict",
    )
    assert tr_ro_write.status == "PROVEN_ABSENT"
    assert any(
        c.kind == "ACCESS_CONFLICT" and c.table == "edit_log"
        for c in tr_ro_write.conflicts
    )
    assert "access:rw:edit_log" in tr_ro_write.absent_capabilities

    # 4. Truly ungroundable acoustic dB query still terminates in HALT_BUDGET_EXHAUSTED (0 conflicts, 0 hallucinations)
    tr_acoustic = runner.run(
        [ProbeQuery(terms=("acoustic", "damping"), dims=("dB",), access="ro")],
        budget=ForagingBudget(max_rounds=2),
        item_id="acoustic_ungroundable",
    )
    assert tr_acoustic.status == "HALT_BUDGET_EXHAUSTED"
    assert tr_acoustic.rounds_used == 1
    assert tr_acoustic.conflicts == ()


def test_foraging_bounded_2hop_recovers_chain_missed_by_1hop() -> None:
    """Rung 19 Gate 1: max_inspect_hops=1 misses 2-hop C (buried in 25 same-unit distractors) while max_inspect_hops=2 grounds A->B->C."""
    pool = build_200_distractor_pool(seed=10101, count=200)
    tbl_a = TableSpec(
        name="gauge_probe_raw",
        key_col="gp_id",
        columns=(
            ColumnSpec("gp_id", "TEXT"),
            ColumnSpec("raw_v", "REAL", low=1.0, high=10.0, precision=2, unit="V"),
        ),
        row_keys=("GP-71",),
        writable=False,
    )
    tbl_b = TableSpec(
        name="calib_bridge_ref",
        key_col="br_tag",
        columns=(
            ColumnSpec("br_tag", "TEXT"),
            ColumnSpec(
                "gain_pct", "REAL", low=85.0, high=115.0, precision=2, unit="pct"
            ),
        ),
        row_keys=("CB-71",),
        writable=False,
    )
    tbl_c = TableSpec(
        name="thermal_trip_vault",
        key_col="lim_ref",
        columns=(
            ColumnSpec("lim_ref", "TEXT"),
            ColumnSpec(
                "max_kelvin", "REAL", low=310.0, high=420.0, precision=2, unit="degK"
            ),
        ),
        row_keys=("TV-71",),
        writable=False,
    )
    runner = ForagingRunner(
        [*pool, tbl_a, tbl_b, tbl_c],
        fk_edges=(
            ("gauge_probe_raw", "calib_bridge_ref", "hop1_calib_map"),
            ("calib_bridge_ref", "thermal_trip_vault", "hop2_limit_ref"),
        ),
        active_backends=("units", "sympy"),
        seed=10101,
    )
    q = ProbeQuery(terms=("gauge_probe_raw",), dims=("degK",), access="ro")
    sketch = TypedHoleSketch(required_dims=("degK",), access="ro")

    # 1-hop budget: reaches A -> B, misses 2-hop C (buried among 25 degK distractors)!
    tr_1hop = runner.run(
        [q],
        sketch=sketch,
        budget=ForagingBudget(
            max_probe_steps=2,
            max_inspect_hops=1,
            max_tables=3,
            max_inspected_tables=3,
        ),
        item_id="twohop_1hop_budget",
    )
    assert "thermal_trip_vault" not in {t.name for t in tr_1hop.selected_tables}

    # 2-hop budget: strictly bounded to max_inspected_tables=3, traverses A -> B -> C and recovers C!
    tr_2hop = runner.run(
        [q],
        sketch=sketch,
        budget=ForagingBudget(
            max_probe_steps=2,
            max_inspect_hops=2,
            max_tables=3,
            max_inspected_tables=3,
        ),
        item_id="twohop_2hop_budget",
    )
    assert tr_2hop.status == "GROUNDED"
    assert len(tr_2hop.selected_tables) == 3
    assert {t.name for t in tr_2hop.selected_tables} == {
        "gauge_probe_raw",
        "calib_bridge_ref",
        "thermal_trip_vault",
    }
    assert "temperature" in tr_2hop.grounded_dims
    assert tr_2hop.ungrounded_dims == ()
    assert len(tr_2hop.inspected_edges) == 2


def test_foraging_budget_rejects_non_int_and_bool_values() -> None:
    for bad in (True, False, 1.5, float("inf"), float("nan"), "3", 0, -1):
        with pytest.raises(ValueError, match="max_inspected_tables"):
            ForagingBudget(max_inspected_tables=bad)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_tables"):
        ForagingBudget(max_tables=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_inspect_hops"):
        ForagingBudget(max_inspect_hops=1.5)  # type: ignore[arg-type]


def test_foraging_branching_seed_does_not_starve_hop2_and_backfills_stars() -> None:
    from klab.probes.epistemic_assay import (
        build_200_distractor_pool,
        build_s6_twohop_assay_items,
    )

    pool = build_200_distractor_pool()
    side_aux = TableSpec(
        name="side_note_aux",
        key_col="sn_id",
        columns=(
            ColumnSpec("sn_id", "TEXT"),
            ColumnSpec("aux_pct", "REAL", unit="pct"),
        ),
        row_keys=("SN-1",),
        writable=False,
    )

    # Branching 2-hop: adding a side FK edge from seed A must NOT starve hop 2 (C)
    for item in build_s6_twohop_assay_items():
        seed_a = item.target_tables[0]
        catalog = list(pool) + list(item.target_tables) + [side_aux]
        fk_edges = list(item.fk_edges) + [(seed_a.name, side_aux.name, "fk_side_aux")]
        runner = ForagingRunner(catalog, fk_edges=fk_edges)
        dim_map = {
            "degK": "temperature",
            "lpm": "flow_rate",
            "uM": "molarity",
        }
        target_unit = next(c.unit for c in item.target_tables[2].columns if c.unit)
        q = ProbeQuery(
            terms=(seed_a.name,),
            dims=(dim_map[target_unit],),
            max_k=3,
        )
        tr = runner.run(
            [q],
            budget=ForagingBudget(
                max_probe_steps=1,
                max_inspect_hops=2,
                max_tables=3,
                max_inspected_tables=3,
            ),
            item_id=f"{item.item_id}_branching",
        )
        assert tr.status == "GROUNDED"
        assert {t.name for t in tr.selected_tables} == {
            t.name for t in item.target_tables
        }

    # 1-hop star graph with no hop-2 edges still backfills reserved slots
    star_root = TableSpec(
        name="star_root_tbl",
        key_col="sr_id",
        columns=(
            ColumnSpec("sr_id", "TEXT"),
            ColumnSpec("val_a", "REAL", unit="A"),
        ),
        row_keys=("SR-1",),
        writable=False,
    )
    star_b1 = TableSpec(
        name="star_branch_one",
        key_col="sb1_id",
        columns=(
            ColumnSpec("sb1_id", "TEXT"),
            ColumnSpec("val_v", "REAL", unit="V"),
        ),
        row_keys=("SB1-1",),
        writable=False,
    )
    star_b2 = TableSpec(
        name="star_branch_two",
        key_col="sb2_id",
        columns=(
            ColumnSpec("sb2_id", "TEXT"),
            ColumnSpec("val_s", "REAL", unit="s"),
        ),
        row_keys=("SB2-1",),
        writable=False,
    )
    star_runner = ForagingRunner(
        [star_root, star_b1, star_b2],
        fk_edges=[
            ("star_root_tbl", "star_branch_one", "fk_1"),
            ("star_root_tbl", "star_branch_two", "fk_2"),
        ],
    )
    star_tr = star_runner.run(
        [ProbeQuery(terms=("star_root_tbl",), dims=("energy",), max_k=3)],
        budget=ForagingBudget(
            max_probe_steps=1,
            max_inspect_hops=2,
            max_tables=3,
            max_inspected_tables=3,
        ),
        item_id="star_backfill",
    )
    assert star_tr.status == "GROUNDED"
    assert {t.name for t in star_tr.selected_tables} == {
        "star_root_tbl",
        "star_branch_one",
        "star_branch_two",
    }
