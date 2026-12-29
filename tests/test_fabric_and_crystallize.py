"""Tests for klab.backends plugin registry, zero-FLOP crystallization, and klab fabric CLI."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from klab.cli.main import main as cli_main
from klab.ir import (
    BACKEND_ENTRY_POINT_GROUP,
    BackendRegistry,
    BackendSpec,
    ExecutionError,
    IrFormat,
    MacroParam,
    MacroStore,
    SqliteMicroWorld,
    StepFabricRunner,
    backend_spec,
    build_backend,
    builtin_backend_names,
    crystallize_from_program,
    discover_backends,
    parse_ir,
    verify_static_provenance,
)
from klab.ir.fabric_cli import run_fabric_step


class _FakeEntryPoint:
    def __init__(
        self,
        name: str,
        target: Any,
        *,
        dist_name: str = "acme-backends",
        dist_version: str = "0.2.0",
    ) -> None:
        self.name = name
        self._target = target
        self.value = f"{dist_name}:{name}"
        self.dist = SimpleNamespace(name=dist_name, version=dist_version)

    def load(self) -> Any:
        return self._target


class _DemoDuckDbBackend:
    name: str = "duckdb"
    ops: tuple[str, ...] = ("AGG_SUM",)

    def __init__(self, scale: float = 1.0) -> None:
        self._scale = scale

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def call(self, op: str, args: tuple[int | float | str, ...]) -> int | float | str:
        if op != "AGG_SUM":
            raise ExecutionError(f"unsupported op {op}", code="UNKNOWN_BACKEND_OP")
        return round(sum(float(a) for a in args) * self._scale, 4)


def _duckdb_spec() -> BackendSpec:
    return BackendSpec(
        name="duckdb",
        ops=("AGG_SUM",),
        build=lambda params: _DemoDuckDbBackend(
            scale=float((params or {}).get("scale", 1.0))
        ),
        description="Deterministic DuckDB test plugin",
    )


def test_klab_backends_entry_point_discovery_and_execution(monkeypatch) -> None:
    assert set(builtin_backend_names()) == {
        "units",
        "sympy",
        "repo",
        "fts",
        "waypath",
        "code",
        "state",
    }

    ext_spec = _duckdb_spec()
    fake_ep = _FakeEntryPoint("duckdb", ext_spec)

    def fake_entry_points(*, group: str):
        return [fake_ep] if group == BACKEND_ENTRY_POINT_GROUP else []

    monkeypatch.setattr("klab.ir.backends.entry_points", fake_entry_points)

    discovered = discover_backends()
    assert "duckdb" in discovered
    assert discovered["duckdb"].source == "acme-backends 0.2.0"
    assert discovered["duckdb"].capability_line() == "backend duckdb(AGG_SUM)"
    assert backend_spec("duckdb").ops == ("AGG_SUM",)

    reg = BackendRegistry.from_names(
        ("units", "duckdb"), params={"duckdb": {"scale": 2.0}}
    )
    runner = StepFabricRunner(registry=reg)
    header = runner.schema_header()
    assert "backend duckdb(AGG_SUM)" in header

    ssa = "r0 = CALL(backend=duckdb, op=AGG_SUM, args=[ 10, 15 ])\nEMIT(r0)"
    ast = parse_ir(ssa, IrFormat.SSA)
    verify_static_provenance("sum 10 and 15 via duckdb", header, ast)
    trace = runner.execute(ast)
    assert trace.status == "OK"
    assert trace.outputs == (("r0", 50.0),)

    # Duplicate entry points across packages must fail loudly.
    dup_ep = _FakeEntryPoint("duckdb", ext_spec, dist_name="other-pkg")
    monkeypatch.setattr(
        "klab.ir.backends.entry_points",
        lambda *, group: (
            [fake_ep, dup_ep] if group == BACKEND_ENTRY_POINT_GROUP else []
        ),
    )
    with pytest.raises(ValueError, match="registered by more than one package"):
        backend_spec("duckdb")

    # External plugin colliding with built-in name must fail loudly on discovery.
    bad_collision = _FakeEntryPoint(
        "units",
        BackendSpec(
            name="units",
            ops=("CONVERT",),
            build=lambda _p: _DemoDuckDbBackend(),
        ),
    )
    monkeypatch.setattr(
        "klab.ir.backends.entry_points",
        lambda *, group: [bad_collision] if group == BACKEND_ENTRY_POINT_GROUP else [],
    )
    with pytest.raises(ValueError, match="collides with built-in backend"):
        discover_backends()

    # Unknown backend raises clear ValueError mentioning entry point group.
    monkeypatch.setattr("klab.ir.backends.entry_points", lambda *, group: [])
    with pytest.raises(ValueError, match="klab.backends"):
        build_backend("nonexistent_plugin")


def test_crystallize_zero_flop_macros_dag_dedup_effect_bubbling_and_flatten(
    tmp_path: Path,
) -> None:
    from klab.corpus.logic_compiler import default_domains

    store_path = tmp_path / "macros.json"
    store = MacroStore(store_path)

    # 1. Lift a concrete verified program into a parameterized READ_ONLY macro.
    concrete = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N1000", fields=[ temp_c ])\n'
        'r1 = CALL(backend=units, op=CONVERT, args=[ r0.temp_c, " degC", " degK" ])\n'
        "EMIT(r1)",
        IrFormat.SSA,
    )
    tpl_ssa, inferred_params = crystallize_from_program(
        concrete, param_literals={"node": "N1000", "dst_unit": "degK"}
    )
    assert inferred_params == (
        MacroParam("node", "str"),
        MacroParam("dst_unit", "str"),
    )

    m_read, warnings = store.register(
        "node_temp_convert",
        tpl_ssa,
        params=inferred_params,
        description="Convert thermal_nodes.temp_c into target unit",
    )
    assert m_read.effect == "READ_ONLY"
    assert warnings == []
    assert len(m_read.macro_id) == 64

    # 2. AST-isomorphic duplicate detection warns cleanly without silent overwrite.
    dup_ssa = (
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=?id_key("param"), fields=[ temp_c ])\n'
        'r1 = CALL(backend=units, op=CONVERT, args=[ r0.temp_c, " degC", ?unit_out("param") ])\n'
        "EMIT(r1)"
    )
    _, dup_warnings = store.register("node_temp_alias", dup_ssa)
    assert len(dup_warnings) == 1
    assert "AST_ISOMORPHIC_DUPLICATE" in dup_warnings[0]
    assert "node_temp_convert" in dup_warnings[0]

    # 3. Nested READ_ONLY macro composition + flatten down to raw primitives.
    outer_ssa = (
        'r0 = CALL(backend=macro, op=NODE_TEMP_CONVERT, args=[ ?node("param"), " degF" ])\n'
        'r1 = CALC(SUB, r0, ?offset("param"))\n'
        "EMIT(r1)"
    )
    m_outer, _ = store.register(
        "node_temp_f_margin",
        outer_ssa,
        params=(MacroParam("node", "str"), MacroParam("offset", "float")),
    )
    assert m_outer.effect == "READ_ONLY"
    assert m_outer.dependencies == ("node_temp_convert",)
    explained = store.explain("node_temp_f_margin", flatten=True)
    assert "backend=macro" not in explained["flattened_ssa"]
    assert "LOOKUP(table= thermal_nodes" in explained["flattened_ssa"]
    assert "CALL(backend=units, op=CONVERT" in explained["flattened_ssa"]

    # 4. Replay instantiated macro at 0 neural FLOPs against counterfactual SQLite world.
    reloaded = MacroStore(store_path)
    inst_prog = reloaded.instantiate(
        "node_temp_f_margin", {"node": "N1000", "offset": 32.0}
    )
    thermal_dom = default_domains()[0]
    with SqliteMicroWorld(thermal_dom.schema, seed=99) as world:
        runner = StepFabricRunner(
            world=world, registry=BackendRegistry.from_names(("units",))
        )
        tr = runner.execute(inst_prog)
        assert tr.status == "OK"
        expected_c = world.fetch_row("thermal_nodes", "N1000")["temp_c"]
        expected_f_minus_32 = round(float(expected_c) * 9.0 / 5.0, 4)
        assert float(tr.outputs[0][1]) == pytest.approx(expected_f_minus_32, abs=1e-3)

    # 5. Automatic MUTATING effect bubbling across nested macro calls + write guard preservation.
    write_inner_ssa = (
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=?node("param"), fields=[ limit_c ])\n'
        'r1 = CALC(ADD, r0.limit_c, ?delta("param"))\n'
        'PROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val=?node("param"), field= limit_c, value=r1)'
    )
    m_mut_inner, _ = store.register(
        "bump_limit_inner",
        write_inner_ssa,
        params=(MacroParam("node", "str"), MacroParam("delta", "float")),
    )
    assert m_mut_inner.effect == "MUTATING"

    write_outer_ssa = (
        'r0 = CALL(backend=macro, op=BUMP_LIMIT_INNER, args=[ ?node("param"), ?delta("param") ])\n'
        "EMIT(r0)"
    )
    # Outer macro wraps a mutating inner macro: effect MUST bubble to MUTATING!
    m_mut_outer, _ = store.register(
        "bump_limit_wrapper",
        write_outer_ssa,
        params=(MacroParam("node", "str"), MacroParam("delta", "float")),
    )
    assert m_mut_outer.effect == "MUTATING"

    mut_prog = store.instantiate("bump_limit_wrapper", {"node": "N1000", "delta": 5.0})
    with SqliteMicroWorld(thermal_dom.schema, seed=99) as world:
        runner = StepFabricRunner(
            world=world, registry=BackendRegistry.from_names(("units",))
        )
        before = world.fetch_row("thermal_nodes", "N1000")["limit_c"]
        plan_trace = runner.execute(mut_prog)
        assert plan_trace.status == "PLAN_READY"
        assert world.fetch_row("thermal_nodes", "N1000")["limit_c"] == before
        with pytest.raises(ExecutionError) as exc_unapp:
            runner.apply_plan(plan_trace, approved=False)
        assert exc_unapp.value.code == "APPROVAL_REQUIRED"
        receipt = runner.apply_plan(plan_trace, approved=True)
        assert receipt.committed_value == pytest.approx(float(before) + 5.0, abs=1e-4)
        with pytest.raises(ExecutionError) as exc_stale:
            runner.apply_plan(plan_trace, approved=True)
        assert exc_stale.value.code == "STALE_PLAN"

    # 6. Acyclic DAG check rejects self-cycles and multi-hop cycles hard.
    with pytest.raises(ValueError, match="CYCLIC_MACRO_DAG"):
        store.register(
            "self_loop",
            'r0 = CALL(backend=macro, op=SELF_LOOP, args=[ ?x("param") ])\nEMIT(r0)',
        )
    store.register(
        "dag_a",
        'r0 = CALL(backend=units, op=CONVERT, args=[ ?x("param"), " degC", " degK" ])\nEMIT(r0)',
    )
    store.register(
        "dag_b",
        'r0 = CALL(backend=macro, op=DAG_A, args=[ ?x("param") ])\nEMIT(r0)',
    )
    with pytest.raises(ValueError, match="CYCLIC_MACRO_DAG"):
        store.register(
            "dag_a",
            'r0 = CALL(backend=macro, op=DAG_B, args=[ ?x("param") ])\nEMIT(r0)',
            overwrite=True,
        )


def test_klab_fabric_cli_plan_apply_macro_and_gate_exhausted(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    db_path = tmp_path / "thermal.sqlite"
    session_path = tmp_path / "session.json"
    macro_store = tmp_path / "macros.json"

    def run_cli(argv: list[str]) -> dict[str, Any]:
        monkeypatch.setattr(sys, "argv", ["klab", *argv])
        cli_main()
        return json.loads(capsys.readouterr().out)

    # 1. klab fabric backends lists all built-in backends cleanly.
    be_out = run_cli(["fabric", "backends"])
    assert be_out["format"] == "klab-fabric-backends-v1"
    assert {b["name"] for b in be_out["backends"]} >= {
        "units",
        "sympy",
        "repo",
        "state",
    }

    # 2. Register a MUTATING macro via CLI and explain --flatten.
    mut_ssa = (
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=?node("param"), fields=[ limit_c ])\n'
        'r1 = CALC(ADD, r0.limit_c, ?delta("param"))\n'
        'PROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val=?node("param"), field= limit_c, value=r1)'
    )
    add_out = run_cli(
        [
            "fabric",
            "macro",
            "add",
            "bump_limit",
            "--macro-store",
            str(macro_store),
            "--ir",
            mut_ssa,
            "--param",
            "node:str",
            "--param",
            "delta:float",
        ]
    )
    assert add_out["macro"]["effect"] == "MUTATING"

    exp_out = run_cli(
        [
            "fabric",
            "explain",
            "--macro",
            "bump_limit",
            "--macro-store",
            str(macro_store),
            "--flatten",
        ]
    )
    assert exp_out["effect"] == "MUTATING"
    assert "PROPOSE_WRITE" in exp_out["flattened_ssa"]

    # 3. klab fabric plan seeds db_path, stages PLAN_READY without mutating DB,
    #    and renders mandatory deterministic canonical approval diff.
    plan_out = run_cli(
        [
            "fabric",
            "plan",
            "--macro",
            "bump_limit",
            "--macro-store",
            str(macro_store),
            "--arg",
            "node=N1000",
            "--arg",
            "delta=7.5",
            "--db",
            str(db_path),
            "--schema-domain",
            "thermal_telemetry",
            "--world-seed",
            "77",
            "--session",
            str(session_path),
        ]
    )
    assert plan_out["status"] == "PLAN_READY"
    assert plan_out["compiled_via"] == "crystallized_macro_0flop"
    assert (
        plan_out["egress_mode"] == "deterministic_canonical_required_for_write_approval"
    )
    assert "awaiting approval" in plan_out["output"]
    assert "(delta 7.5)" in plan_out["output"]
    plan_hash = plan_out["plan_hash"]
    before_val = plan_out["trace"]["plan_diff"]["before"]
    after_val = plan_out["trace"]["plan_diff"]["after"]

    # 4. klab fabric apply --plan-hash commits the mutation and saves CommittedReceipt.
    apply_out = run_cli(
        [
            "fabric",
            "apply",
            "--session",
            str(session_path),
            "--plan-hash",
            plan_hash,
            "--save-handle",
            "new_limit_c",
        ]
    )
    assert apply_out["status"] == "COMMITTED"
    assert apply_out["receipt"]["committed_value"] == after_val
    assert apply_out["receipt"]["before"] == before_val

    # 5. Subsequent turn reads committed receipt via state.GET and converts degC -> degK.
    turn2_ir = (
        'r0 = CALL(backend=state, op=GET, args=[ " new_limit_c" ])\n'
        'r1 = CALL(backend=units, op=CONVERT, args=[ r0, " degC", " degK" ])\n'
        "EMIT(r1)"
    )
    t2_out = run_cli(
        [
            "fabric",
            "run",
            "--ir",
            turn2_ir,
            "--db",
            str(db_path),
            "--session",
            str(session_path),
            "--save-handle",
            "new_limit_k",
        ]
    )
    assert t2_out["status"] == "OK"
    assert float(t2_out["trace"]["outputs"][0][1]) == pytest.approx(
        float(after_val) + 273.15, abs=1e-3
    )

    # 6. Neural run with Waymark structural veto failing closed emits GATE_EXHAUSTED (0 exec).
    monkeypatch.setattr(
        "klab.ir.fabric_cli._compile_neural_ir",
        lambda **_kw: (
            'r0 = CALL(backend=units, op=CONVERT, args=[ 10, " degC", " degK" ])\nEMIT(r0)',
            True,
            0.04,
        ),
    )
    exhausted = run_fabric_step(
        mode="run",
        prompt="convert 10 degC to degK",
        loaded=SimpleNamespace(),
        waymark_loaded=SimpleNamespace(),
        waymark_veto_only=True,
        waymark_veto_threshold=0.50,
    )
    assert exhausted["status"] == "GATE_EXHAUSTED"
    assert exhausted["gate_exhausted"] is True
    assert "GATE_EXHAUSTED" in exhausted["output"]


def test_fabric_plan_apply_existing_db_and_second_write(tmp_path: Path) -> None:
    """PR #921 B1: plan->apply works on pre-existing user SQLite DBs & second writes."""
    import sqlite3

    from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_step

    # 1. Pre-existing user SQLite DB (world.seed=0) with default CLI world_seed=42
    user_db = tmp_path / "user_inventory.sqlite"
    conn = sqlite3.connect(str(user_db))
    conn.execute("CREATE TABLE racks (rack_id TEXT PRIMARY KEY, limit_c REAL NOT NULL)")
    conn.execute("INSERT INTO racks VALUES ('RK01', 65.0)")
    conn.commit()
    conn.close()

    session_path = tmp_path / "user_session.json"
    plan1 = run_fabric_step(
        mode="plan",
        ir_text=(
            'r0 = LOOKUP(table=racks, key_col=rack_id, key_val="RK01", fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0.limit_c, 5)\n"
            'PROPOSE_WRITE(table=racks, key_col=rack_id, key_val="RK01", field=limit_c, value=r1)'
        ),
        db_path=user_db,
        world_seed=42,
        session_path=session_path,
    )
    assert plan1["status"] == "PLAN_READY"
    applied1 = apply_fabric_plan(
        session_path=session_path,
        plan_hash=plan1["plan_hash"],
        save_handle="rk01_limit",
    )
    assert applied1["status"] == "COMMITTED"
    assert float(applied1["receipt"]["committed_value"]) == pytest.approx(70.0)

    # 2. Second consecutive write on the same existing DB also succeeds cleanly
    plan2 = run_fabric_step(
        mode="plan",
        ir_text=(
            'r0 = LOOKUP(table=racks, key_col=rack_id, key_val="RK01", fields=[ limit_c ])\n'
            "r1 = CALC(SUB, r0.limit_c, 2.5)\n"
            'PROPOSE_WRITE(table=racks, key_col=rack_id, key_val="RK01", field=limit_c, value=r1)'
        ),
        db_path=user_db,
        world_seed=42,
        session_path=session_path,
    )
    applied2 = apply_fabric_plan(
        session_path=session_path,
        plan_hash=plan2["plan_hash"],
        save_handle="rk01_limit_v2",
    )
    assert applied2["status"] == "COMMITTED"
    assert float(applied2["receipt"]["committed_value"]) == pytest.approx(67.5)


def test_fabric_apply_rejects_swapped_pending_plan_hash(tmp_path: Path) -> None:
    """PR #921 B2: apply_fabric_plan binds --plan-hash strictly to trace.plan_diff.plan_hash."""
    import sqlite3

    from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_step

    db_path = tmp_path / "swap_test.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute("CREATE TABLE racks (rack_id TEXT PRIMARY KEY, limit_c REAL)")
    conn.execute("INSERT INTO racks VALUES ('RK01', 60.0)")
    conn.commit()
    conn.close()

    session_path = tmp_path / "swap_session.json"
    plan = run_fabric_step(
        mode="plan",
        ir_text=(
            'r0 = LOOKUP(table=racks, key_col=rack_id, key_val="RK01", fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0.limit_c, 10)\n"
            'PROPOSE_WRITE(table=racks, key_col=rack_id, key_val="RK01", field=limit_c, value=r1)'
        ),
        db_path=db_path,
        session_path=session_path,
    )
    raw = json.loads(session_path.read_text(encoding="utf-8"))
    # Re-key the valid PLAN_READY trace under a forged plan hash
    raw["pending_plans"]["deadbeef0000"] = raw["pending_plans"][plan["plan_hash"]]
    session_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

    with pytest.raises(ExecutionError, match="does not match") as exc_info:
        apply_fabric_plan(session_path=session_path, plan_hash="deadbeef0000")
    assert exc_info.value.code == "PLAN_HASH_MISMATCH"

    # Verify DB row remained untouched
    conn = sqlite3.connect(str(db_path))
    val = conn.execute("SELECT limit_c FROM racks WHERE rack_id='RK01'").fetchone()[0]
    conn.close()
    assert float(val) == pytest.approx(60.0)


def test_fabric_plan_mode_does_not_persist_handle_on_non_plan_trace(
    tmp_path: Path,
) -> None:
    """PR #921 NB2: mode='plan' rejects non-PLAN_READY without writing --save-handle."""
    from klab.ir.fabric_cli import FabricSession, run_fabric_step

    session_path = tmp_path / "plan_guard_session.json"
    with pytest.raises(ValueError, match="PLAN_READY"):
        run_fabric_step(
            mode="plan",
            ir_text=(
                'r0 = CALL(backend=units, op=CONVERT, args=[ 10, " degC", " degK" ])\n'
                "EMIT(r0)"
            ),
            session_path=session_path,
            save_handle="oops",
        )
    assert not session_path.exists()
    assert "oops" not in FabricSession(session_path).state_values


def test_macro_overwrite_cascades_effect_and_rejects_tampered_effect(
    tmp_path: Path,
) -> None:
    """PR #921 NB1: overwriting a child macro updates parent effect; tampered JSON fails load."""
    store_path = tmp_path / "macros_cascade.json"
    store = MacroStore(store_path)
    store.register(
        "child_step",
        (
            'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=?nid("param"), fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0.limit_c, 1)\n"
            "EMIT(r1)"
        ),
        params=(MacroParam("nid", "str"),),
    )
    parent, _ = store.register(
        "parent_step",
        ('r0 = CALL(backend=macro, op=CHILD_STEP, args=[ ?nid("param") ])\nEMIT(r0)'),
        params=(MacroParam("nid", "str"),),
    )
    assert parent.effect == "READ_ONLY"

    # Overwrite child_step to MUTATING -> parent_step must immediately cascade to MUTATING
    store.register(
        "child_step",
        (
            'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=?nid("param"), fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0.limit_c, 1)\n"
            'PROPOSE_WRITE(table=thermal_nodes, key_col=node_id, key_val=?nid("param"), field=limit_c, value=r1)'
        ),
        params=(MacroParam("nid", "str"),),
        overwrite=True,
    )
    assert store.get("parent_step").effect == "MUTATING"
    assert store.explain("parent_step", flatten=True)["effect"] == "MUTATING"

    # Reload cleanly from disk
    reloaded = MacroStore(store_path)
    assert reloaded.get("parent_step").effect == "MUTATING"

    # Tamper effect to READ_ONLY in JSON -> _load must fail loudly
    raw = json.loads(store_path.read_text(encoding="utf-8"))
    for entry in raw["macros"]:
        if entry["name"] == "parent_step":
            entry["effect"] = "READ_ONLY"
    store_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(ValueError, match="digest|metadata"):
        MacroStore(store_path)


def test_repo_and_state_backend_reject_unknown_or_partial_params() -> None:
    """PR #921 NB3: repo & state backend builders reject unknown/partial params."""
    with pytest.raises(ValueError, match="repo"):
        build_backend("repo", {"seed": 1})
    with pytest.raises(ValueError, match="repo"):
        build_backend("repo", {"unknown": 1})
    with pytest.raises(ValueError, match="state"):
        build_backend("state", {"unknown": 1})


def test_state_backend_preserves_units_across_turns_and_blocks_cross_dimension_convert(
    tmp_path: Path,
) -> None:
    """Follow-up #1: CommittedReceipt, VerifiedTrace, StateBackend & FabricSession preserve units."""
    from dataclasses import replace

    from klab.corpus.logic_v2 import v2_train_domains
    from klab.ir import (
        BackendRegistry,
        IrFormat,
        SqliteMicroWorld,
        StateBackend,
        StepFabricRunner,
        UnitsBackend,
        parse_ir,
    )
    from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_step

    battery = next(
        d for d in v2_train_domains() if d.schema.schema_id == "battery_packs"
    )
    key_val = battery.schema.tables[0].row_keys[0]

    with SqliteMicroWorld(battery.schema, seed=42) as world:
        r1 = StepFabricRunner(world=world, registry=BackendRegistry((UnitsBackend(),)))
        # 1. OK scalar trace preserves column unit ("V") into StateBackend.from_traces
        t1_ast = parse_ir(
            f'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="{key_val}", fields=[ pack_v ])\n'
            "EMIT(r0.pack_v)",
            IrFormat.SSA,
        )
        t1 = r1.execute(t1_ast)
        assert t1.output_units == (("r0.pack_v", "V"),)

        sb_from_trace = StateBackend.from_traces({"saved_v": t1})
        assert sb_from_trace.unit_for("saved_v") == "V"
        r2 = StepFabricRunner(
            world=world, registry=BackendRegistry((UnitsBackend(), sb_from_trace))
        )
        # Cross-dimension conversion (V -> kg to g) MUST fail with COLUMN_DIMENSION_MISMATCH
        bad_conv = parse_ir(
            'r0 = CALL(backend=state, op=GET, args=[ " saved_v" ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0, " kg", " g" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        with pytest.raises(
            ExecutionError, match="dimensionally incompatible"
        ) as exc_info:
            r2.execute(bad_conv)
        assert exc_info.value.code == "COLUMN_DIMENSION_MISMATCH"

        # Same-dimension conversion (V -> mV) succeeds
        good_conv = parse_ir(
            'r0 = CALL(backend=state, op=GET, args=[ " saved_v" ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0, " V", " mV" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        t2_ok = r2.execute(good_conv)
        assert t2_ok.status == "OK"
        assert t2_ok.output_units == (("r1", "mV"),)
        assert float(t2_ok.outputs[0][1]) == pytest.approx(
            float(t1.outputs[0][1]) * 1000.0, abs=1e-2
        )

        # 2. CommittedReceipt carries target column unit ("V") and hashes it
        pw_ast = parse_ir(
            f'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="{key_val}", fields=[ pack_v ])\n'
            "r1 = CALC(ADD, r0.pack_v, 1.5)\n"
            f'PROPOSE_WRITE(table=cell_modules, key_col=module_id, key_val="{key_val}", field=pack_v, value=r1)',
            IrFormat.SSA,
        )
        plan_tr = r1.execute(pw_ast)
        assert plan_tr.plan_diff is not None and plan_tr.plan_diff.unit == "V"
        receipt = r1.apply_plan(plan_tr, approved=True)
        assert receipt.unit == "V"
        receipt.verify_hash()
        # Tampering unit fails receipt_hash check
        with pytest.raises(ExecutionError, match="receipt_hash") as tam_exc:
            replace(receipt, unit="kg").verify_hash()
        assert tam_exc.value.code == "RECEIPT_HASH_MISMATCH"

        sb_from_commit = StateBackend.from_committed({"committed_v": receipt})
        assert sb_from_commit.unit_for("committed_v") == "V"
        r3 = StepFabricRunner(
            world=world, registry=BackendRegistry((UnitsBackend(), sb_from_commit))
        )
        bad_conv2 = parse_ir(
            'r0 = CALL(backend=state, op=GET, args=[ " committed_v" ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0, " kg", " g" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc2:
            r3.execute(bad_conv2)
        assert exc2.value.code == "COLUMN_DIMENSION_MISMATCH"

    # 3. FabricSession disk round-trip preserves unit across CLI plan -> apply -> run
    db_path = tmp_path / "battery_cli.sqlite"
    sess_path = tmp_path / "battery_sess.json"
    plan_res = run_fabric_step(
        mode="plan",
        ir_text=(
            f'r0 = LOOKUP(table=cell_modules, key_col=module_id, key_val="{key_val}", fields=[ pack_v ])\n'
            "r1 = CALC(ADD, r0.pack_v, 2.0)\n"
            f'PROPOSE_WRITE(table=cell_modules, key_col=module_id, key_val="{key_val}", field=pack_v, value=r1)'
        ),
        db_path=db_path,
        schema_domain="battery_packs",
        world_seed=42,
        session_path=sess_path,
    )
    apply_res = apply_fabric_plan(
        session_path=sess_path,
        plan_hash=plan_res["plan_hash"],
        save_handle="cli_v",
    )
    assert apply_res["receipt"]["unit"] == "V"
    with pytest.raises(ExecutionError) as cli_exc:
        run_fabric_step(
            mode="run",
            ir_text=(
                'r0 = CALL(backend=state, op=GET, args=[ " cli_v" ])\n'
                'r1 = CALL(backend=units, op=CONVERT, args=[ r0, " kg", " g" ])\n'
                "EMIT(r1)"
            ),
            db_path=db_path,
            session_path=sess_path,
        )
    assert cli_exc.value.code == "COLUMN_DIMENSION_MISMATCH"

    # 4. Tampering plan_diff.unit on disk fails PLAN_HASH_MISMATCH (even on untyped ExistingSqliteWorld)
    import sqlite3

    untyped_db = tmp_path / "untyped_units.sqlite"
    conn = sqlite3.connect(str(untyped_db))
    conn.execute("CREATE TABLE items (item_id TEXT PRIMARY KEY, val REAL)")
    conn.execute("INSERT INTO items VALUES ('I1', 10.0)")
    conn.commit()
    conn.close()
    untyped_sess = tmp_path / "untyped_sess.json"
    p_untyped = run_fabric_step(
        mode="plan",
        ir_text=(
            'r0 = CALL(backend=units, op=CONVERT, args=[ 5, " kg", " g" ])\n'
            'PROPOSE_WRITE(table=items, key_col=item_id, key_val="I1", field=val, value=r0)'
        ),
        db_path=untyped_db,
        session_path=untyped_sess,
    )
    raw_s = json.loads(untyped_sess.read_text(encoding="utf-8"))
    raw_s["pending_plans"][p_untyped["plan_hash"]]["trace"]["plan_diff"]["unit"] = "m"
    untyped_sess.write_text(json.dumps(raw_s, indent=2), encoding="utf-8")
    with pytest.raises(ExecutionError) as tam_plan_exc:
        apply_fabric_plan(session_path=untyped_sess, plan_hash=p_untyped["plan_hash"])
    assert tam_plan_exc.value.code == "PLAN_HASH_MISMATCH"

    # 5. Overwriting a unit-bearing save_handle with a unitless ExistingSqliteWorld trace pops state_units
    run_fabric_step(
        mode="run",
        ir_text='r0 = CALL(backend=units, op=CONVERT, args=[ 1, " km", " m" ])\nEMIT(r0)',
        session_path=untyped_sess,
        save_handle="h1",
    )
    assert json.loads(untyped_sess.read_text(encoding="utf-8"))["state_units"] == {
        "h1": "m"
    }
    run_fabric_step(
        mode="run",
        ir_text='r0 = LOOKUP(table=items, key_col=item_id, key_val="I1", fields=[ val ])\nEMIT(r0.val)',
        db_path=untyped_db,
        session_path=untyped_sess,
        save_handle="h1",
    )
    assert (
        "h1" not in json.loads(untyped_sess.read_text(encoding="utf-8"))["state_units"]
    )


def test_p1_semantic_sufficiency_challenge_panel_and_two_feature_shortcut() -> None:
    """Follow-up #2: P1 panel is 100% statically valid and defeats the 2-feature shortcut."""
    from klab.probes.concordance import (
        build_p1_sufficiency_challenge_panel,
        evaluate_p1_two_feature_shortcut,
        p1_surface_features,
    )

    panel = build_p1_sufficiency_challenge_panel()
    assert len(panel) == 136
    by_cell: dict[str, int] = {}
    for it in panel:
        by_cell[it.cell] = by_cell.get(it.cell, 0) + 1
    assert by_cell == {
        "without_comma_supported": 16,
        "without_comma_unsupported": 16,
        "with_comma_supported": 16,
        "with_comma_unsupported": 16,
        "repeated_key_supported": 16,
        "position_front": 8,
        "position_middle": 8,
        "position_end": 8,
        "polarity_ignore_supported": 16,
        "polarity_apply_unsupported": 16,
    }
    # Confirm single-lookup silent omissions have NO comma and NO repeated key
    for it in panel:
        rep, comma = p1_surface_features(it.prompt, it.candidate_ir)
        if it.cell == "without_comma_unsupported":
            assert not rep and not comma
        elif it.cell == "with_comma_supported":
            assert not rep and comma
        elif it.cell == "repeated_key_supported":
            assert rep

    shortcut = evaluate_p1_two_feature_shortcut(panel)
    # On the balanced 2×2 matrix, the 2-feature shortcut scores EXACT 50.0% chance!
    assert shortcut["in_panel_optimal_2x2"]["accuracy"] == pytest.approx(0.50)
    assert shortcut["in_panel_optimal_all"]["accuracy"] < 0.70

    # End-to-end smoke of evaluate_p1_sufficiency_challenge with mock scores
    from klab.probes import concordance as conc_mod

    monkeypatch_orig = conc_mod.score_waymark_candidates
    try:
        conc_mod.score_waymark_candidates = lambda _loaded, prompts, gate_bits=4: [
            {
                "gate_bits": gate_bits,
                "probs": [0.0] * 15 + [1.0],
                "p_accept": 0.9 if it.sufficient else 0.1,
                "p_structural": 0.9 if it.sufficient else 0.1,
                "p_provenance": 1.0,
                "p_sufficiency": 0.9 if it.sufficient else 0.1,
                "p_scope": 1.0,
                "p_op_entailment": 1.0,
                "pred_label": "P" if it.sufficient else "L",
            }
            for it in panel
        ]
        res = conc_mod.evaluate_p1_sufficiency_challenge(object(), items=panel)
        assert res["overall"]["acc_p_structural"] == pytest.approx(1.0)
        assert res["overall"]["false_accept_rate_structural"] == pytest.approx(0.0)
        assert res["overall"]["omission_recall_structural"] == pytest.approx(1.0)
        assert res["paired_correctness"]["polarity"]["p_structural"][
            "paired_correctness"
        ] == pytest.approx(1.0)

        # Blindly conservative verifier (rejects everything) MUST score 0.0 paired correctness
        conc_mod.score_waymark_candidates = lambda _loaded, prompts, gate_bits=4: [
            {
                "gate_bits": gate_bits,
                "probs": [1.0] + [0.0] * 15,
                "p_accept": 0.01,
                "p_structural": 0.01,
                "p_provenance": 1.0,
                "p_sufficiency": 0.01,
                "p_scope": 1.0,
                "p_op_entailment": 0.5,
                "pred_label": "L",
            }
            for _ in panel
        ]
        blind = conc_mod.evaluate_p1_sufficiency_challenge(object(), items=panel)
        pol = blind["paired_correctness"]["polarity"]["p_structural"]
        assert pol["n_pairs"] == 16
        assert pol["paired_correctness"] == pytest.approx(0.0)
        assert pol["both_rejected"] == 16
    finally:
        conc_mod.score_waymark_candidates = monkeypatch_orig


def test_p0_plan_bound_to_durable_db_identity_blocks_retargeting(
    tmp_path: Path,
) -> None:
    """Rung 6c Gate 1.1 (P0): plan on DB A cannot be retargeted to DB B."""
    import sqlite3

    from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_step

    db_a = tmp_path / "db_a.sqlite"
    db_b = tmp_path / "db_b.sqlite"
    for p in (db_a, db_b):
        conn = sqlite3.connect(str(p))
        conn.execute("CREATE TABLE racks (rack_id TEXT PRIMARY KEY, limit_c REAL)")
        conn.execute("INSERT INTO racks VALUES ('RK01', 60.0)")
        conn.commit()
        conn.close()

    sess = tmp_path / "retarget_session.json"
    plan = run_fabric_step(
        mode="plan",
        ir_text=(
            'r0 = LOOKUP(table=racks, key_col=rack_id, key_val="RK01", fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0.limit_c, 10)\n"
            'PROPOSE_WRITE(table=racks, key_col=rack_id, key_val="RK01", field=limit_c, value=r1)'
        ),
        db_path=db_a,
        session_path=sess,
    )
    assert plan["status"] == "PLAN_READY"
    assert plan["trace"]["plan_diff"]["world_identity"] is not None

    # 1. Explicit CLI retarget (--db db_b) rejected with WORLD_MISMATCH
    with pytest.raises(ExecutionError) as exc1:
        apply_fabric_plan(session_path=sess, plan_hash=plan["plan_hash"], db_path=db_b)
    assert exc1.value.code == "WORLD_MISMATCH"

    # 2. Tampering session db_path + resolved_db_path to db_b also fails WORLD_MISMATCH
    raw = json.loads(sess.read_text(encoding="utf-8"))
    raw["pending_plans"][plan["plan_hash"]]["db_path"] = str(db_b)
    raw["pending_plans"][plan["plan_hash"]]["resolved_db_path"] = str(db_b.resolve())
    sess.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    with pytest.raises(ExecutionError) as exc2:
        apply_fabric_plan(session_path=sess, plan_hash=plan["plan_hash"])
    assert exc2.value.code == "WORLD_MISMATCH"

    # Verify DB B remained completely untouched
    conn_b = sqlite3.connect(str(db_b))
    assert float(
        conn_b.execute("SELECT limit_c FROM racks WHERE rack_id='RK01'").fetchone()[0]
    ) == pytest.approx(60.0)
    conn_b.close()


def test_p0_mutating_plugin_op_enforced_before_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rung 6c Gate 1.2 (P0): MUTATING plugin op has 0 execute calls in run & plan."""
    from klab.ir.backends import BackendRegistry, BackendSpec, StepFabricRunner
    from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_step

    state: dict[str, int | float | str] = {"flag_a": 10}
    counters = {"call": 0, "propose": 0, "apply": 0}

    class MockMutatingPlugin:
        name = "cfgstore"
        ops = ("GET_FLAG", "SET_FLAG")
        mutating_ops = ("SET_FLAG",)

        def capability_line(self) -> str:
            return "backend cfgstore(GET_FLAG, SET_FLAG)"

        def call(
            self, op: str, args: tuple[int | float | str, ...]
        ) -> int | float | str:
            counters["call"] += 1
            if op == "GET_FLAG":
                return state[str(args[0])]
            raise AssertionError("MUTATING op SET_FLAG must never dispatch to call()")

        def propose(
            self, op: str, args: tuple[int | float | str, ...]
        ) -> dict[str, Any]:
            assert op == "SET_FLAG"
            counters["propose"] += 1
            k = str(args[0])
            new_v = args[1]
            return {
                "table": "cfgstore",
                "key_col": "flag",
                "key_val": k,
                "field": "value",
                "before": state[k],
                "after": new_v,
            }

        def apply(
            self,
            op: str,
            args: tuple[int | float | str, ...],
            diff: Any,
        ) -> int | float | str:
            assert op == "SET_FLAG"
            counters["apply"] += 1
            k = str(args[0])
            state[k] = args[1]
            return state[k]

    plugin_instance = MockMutatingPlugin()
    plugin_spec = BackendSpec(
        name="cfgstore",
        ops=("GET_FLAG", "SET_FLAG"),
        mutating_ops=("SET_FLAG",),
        build=lambda _params: plugin_instance,
        description="Mock mutating config store",
    )

    class _FakeEP:
        name = "cfgstore"
        value = "mock:cfgstore"
        dist = None

        def load(self) -> BackendSpec:
            return plugin_spec

    monkeypatch.setattr(
        "klab.ir.backends.entry_points",
        lambda *, group: [_FakeEP()] if group == "klab.backends" else [],
    )

    mut_ir = (
        'r0 = CALL(backend=cfgstore, op=SET_FLAG, args=[ " flag_a", 42 ])\nEMIT(r0)'
    )
    sess = tmp_path / "plugin_sess.json"

    # 1. Ordinary `run` MUST refuse MUTATING plugin op BEFORE dispatch (0 calls!)
    with pytest.raises(ExecutionError) as run_exc:
        run_fabric_step(
            mode="run",
            ir_text=mut_ir,
            backend_names=("cfgstore",),
            session_path=sess,
        )
    assert run_exc.value.code == "MUTATING_OP_REQUIRES_PLAN"
    assert counters == {"call": 0, "propose": 0, "apply": 0}
    assert state["flag_a"] == 10

    # Also verify direct StepFabricRunner.execute(ast) fails closed before dispatch
    runner = StepFabricRunner(registry=BackendRegistry.from_names(("cfgstore",)))
    with pytest.raises(ExecutionError) as direct_exc:
        runner.execute(parse_ir(mut_ir, IrFormat.SSA))
    assert direct_exc.value.code == "MUTATING_OP_REQUIRES_PLAN"
    assert counters == {"call": 0, "propose": 0, "apply": 0}

    # 2. `plan` routes strictly to dry-run propose() -> PLAN_READY (0 execute/apply calls!)
    plan_res = run_fabric_step(
        mode="plan",
        ir_text=mut_ir,
        backend_names=("cfgstore",),
        session_path=sess,
    )
    assert plan_res["status"] == "PLAN_READY"
    assert counters == {"call": 0, "propose": 1, "apply": 0}
    assert state["flag_a"] == 10

    # 2b. Tampering backend_args scalar type (42 -> "42") fails PLAN_HASH_MISMATCH
    raw_plugin_sess = json.loads(sess.read_text(encoding="utf-8"))
    raw_plugin_sess["pending_plans"][plan_res["plan_hash"]]["trace"]["plan_diff"][
        "backend_args"
    ] = ["flag_a", "42"]
    tampered_sess = tmp_path / "plugin_sess_tampered.json"
    tampered_sess.write_text(json.dumps(raw_plugin_sess, indent=2), encoding="utf-8")
    with pytest.raises(ExecutionError) as type_tamper_exc:
        apply_fabric_plan(
            session_path=tampered_sess,
            plan_hash=plan_res["plan_hash"],
            backend_names=("cfgstore",),
        )
    assert type_tamper_exc.value.code == "PLAN_HASH_MISMATCH"
    assert state["flag_a"] == 10

    # 3. Explicit `apply --plan-hash` invokes apply() and commits (using persisted backend_names!)
    applied = apply_fabric_plan(
        session_path=sess,
        plan_hash=plan_res["plan_hash"],
    )
    assert applied["status"] == "COMMITTED"
    assert counters == {"call": 0, "propose": 1, "apply": 1}
    assert state["flag_a"] == 42


def test_p1_merkle_dag_transitive_macro_identity_and_pinned_replay(
    tmp_path: Path,
) -> None:
    """Rung 6c Gate 1.3 (P1): child calculation change updates parent/grandparent macro_id."""
    store_path = tmp_path / "merkle_macros.json"
    store = MacroStore(store_path)
    store.register(
        "leaf_calc",
        (
            'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=?nid("param"), fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0.limit_c, 1)\n"
            "EMIT(r1)"
        ),
        params=(MacroParam("nid", "str"),),
    )
    parent, _ = store.register(
        "parent_calc",
        (
            'r0 = CALL(backend=macro, op=LEAF_CALC, args=[ ?nid("param") ])\n'
            "r1 = CALC(MUL, r0, 2)\n"
            "EMIT(r1)"
        ),
        params=(MacroParam("nid", "str"),),
    )
    gp, _ = store.register(
        "gp_calc",
        ('r0 = CALL(backend=macro, op=PARENT_CALC, args=[ ?nid("param") ])\nEMIT(r0)'),
        params=(MacroParam("nid", "str"),),
    )
    old_parent_id = parent.macro_id
    old_gp_id = gp.macro_id

    # Modify leaf calculation (still READ_ONLY!) -> parent & grandparent IDs MUST change
    store.register(
        "leaf_calc",
        (
            'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val=?nid("param"), fields=[ limit_c ])\n'
            "r1 = CALC(ADD, r0.limit_c, 10)\n"
            "EMIT(r1)"
        ),
        params=(MacroParam("nid", "str"),),
        overwrite=True,
    )
    new_parent = store.get("parent_calc")
    new_gp = store.get("gp_calc")
    assert new_parent.macro_id != old_parent_id
    assert new_gp.macro_id != old_gp_id
    assert new_parent.dependency_digests == (
        ("leaf_calc", store.get("leaf_calc").macro_id),
    )

    # Pinned-hash replay against stale parent ID MUST fail loudly
    with pytest.raises(ValueError, match="MACRO_ID_MISMATCH"):
        store.instantiate("parent_calc", {"nid": "N1"}, expected_macro_id=old_parent_id)
    # Pinned-hash replay against updated Merkle parent ID succeeds
    prog = store.instantiate(
        "parent_calc", {"nid": "N1"}, expected_macro_id=new_parent.macro_id
    )
    assert len(prog.ops) == 4
    # Reloading from disk verifies full Merkle DAG integrity
    reloaded = MacroStore(store_path)
    assert reloaded.get("gp_calc").macro_id == new_gp.macro_id


def test_waymark_veto_then_joint_exhaustion_and_survivor_ranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rung 6c Gate 2.1: --waymark-veto-then-joint fails closed AND ranks survivors by p_accept."""
    from klab.probes import episodes as ep_mod

    hdr = "thermal_nodes(node_id:TEXT, temp_c:REAL, limit_c:REAL)"
    prompt = "get temp_c and limit_c on node N1000"
    ir0 = 'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N1000", fields=[ temp_c ])\nEMIT(r0.temp_c)'
    ir1 = 'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N1000", fields=[ limit_c ])\nEMIT(r0.limit_c)'
    ir2 = (
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N1000", fields=[ temp_c, limit_c ])\n'
        "r1 = CALC(SUB, r0.limit_c, r0.temp_c)\n"
        "EMIT(r1)"
    )

    monkeypatch.setattr(ep_mod, "_greedy_generate", lambda *_a, **_kw: ir0)
    sampled = iter([ir1, ir2])
    monkeypatch.setattr(ep_mod, "_generate_candidate", lambda *_a, **_kw: next(sampled))

    # Case A: Candidate 1 has highest p_accept (0.99) but fails p_structural (0.20);
    # among survivors (0 and 2), candidate 2 wins by p_accept (0.92 > 0.55).
    monkeypatch.setattr(
        ep_mod,
        "score_waymark_candidates",
        lambda *_a, **_kw: [
            {"p_structural": 0.90, "p_accept": 0.55},
            {"p_structural": 0.20, "p_accept": 0.99},
            {"p_structural": 0.85, "p_accept": 0.92},
        ],
    )
    chosen, exhausted, p_s, indiv_v = ep_mod._select_candidate_ir(
        object(),
        schema_header=hdr,
        prompt=prompt,
        fmt=IrFormat.SSA,
        max_ingress_tokens=128,
        rerank_k=3,
        waymark_loaded=object(),
        resolved_wm_bits=4,
        waymark_veto_only=False,
        waymark_veto_then_joint=True,
        waymark_veto_threshold=0.50,
        rerank_temperature=0.6,
        rerank_top_p=0.9,
        sample_seed_base=7,
    )
    assert chosen == ir2
    assert exhausted is False
    assert p_s == pytest.approx(0.85)
    assert indiv_v == 1

    # Case B: All candidates fail p_structural < 0.50 -> fail closed GATE_EXHAUSTED
    sampled2 = iter([ir1, ir2])
    monkeypatch.setattr(
        ep_mod, "_generate_candidate", lambda *_a, **_kw: next(sampled2)
    )
    monkeypatch.setattr(
        ep_mod,
        "score_waymark_candidates",
        lambda *_a, **_kw: [
            {"p_structural": 0.12, "p_accept": 0.10},
            {"p_structural": 0.35, "p_accept": 0.30},
            {"p_structural": 0.49, "p_accept": 0.45},
        ],
    )
    _, exhausted2, p_s2, indiv_v2 = ep_mod._select_candidate_ir(
        object(),
        schema_header=hdr,
        prompt=prompt,
        fmt=IrFormat.SSA,
        max_ingress_tokens=128,
        rerank_k=3,
        waymark_loaded=object(),
        resolved_wm_bits=4,
        waymark_veto_only=False,
        waymark_veto_then_joint=True,
        waymark_veto_threshold=0.50,
        rerank_temperature=0.6,
        rerank_top_p=0.9,
        sample_seed_base=7,
    )
    assert exhausted2 is True
    assert p_s2 == pytest.approx(0.49)
    assert indiv_v2 == 3

    # Case C: NaN p_structural fails closed AND is counted in individual_candidate_vetoes
    sampled3 = iter([ir1, ir2])
    monkeypatch.setattr(
        ep_mod, "_generate_candidate", lambda *_a, **_kw: next(sampled3)
    )
    monkeypatch.setattr(
        ep_mod,
        "score_waymark_candidates",
        lambda *_a, **_kw: [
            {"p_structural": float("nan"), "p_accept": 0.99},
            {"p_structural": 0.90, "p_accept": 0.80},
            {"p_structural": float("nan"), "p_accept": 0.95},
        ],
    )
    chosen3, exhausted3, _ps3, indiv_v3 = ep_mod._select_candidate_ir(
        object(),
        schema_header=hdr,
        prompt=prompt,
        fmt=IrFormat.SSA,
        max_ingress_tokens=128,
        rerank_k=3,
        waymark_loaded=object(),
        resolved_wm_bits=4,
        waymark_veto_only=False,
        waymark_veto_then_joint=True,
        waymark_veto_threshold=0.50,
        rerank_temperature=0.6,
        rerank_top_p=0.9,
        sample_seed_base=7,
    )
    assert chosen3 == ir1
    assert exhausted3 is False
    assert indiv_v3 == 2


def test_parameterized_plugin_target_identity_blocks_retargeting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rung 7a.5 Gate 1: plan on env=staging rejects apply retargeted to env=prod."""
    from klab.ir import backends as backends_mod
    from klab.ir.fabric_cli import apply_fabric_plan, run_fabric_step

    writes_by_env: dict[str, list[tuple[str, Any]]] = {"staging": [], "prod": []}
    live_override: dict[str, str | None] = {"target": None}

    class DeployPlugin:
        name = "deploy"
        ops = ("SET_REPLICAS",)
        mutating_ops = ("SET_REPLICAS",)

        def __init__(self, env: str) -> None:
            self.env = env

        def target_identity(self) -> str:
            return live_override["target"] or f"deploy:{self.env}"

        def capability_line(self) -> str:
            return "backend deploy(SET_REPLICAS)"

        def call(
            self, op: str, args: tuple[int | float | str, ...]
        ) -> int | float | str:
            writes_by_env[self.env].append((op, args))
            return args[-1]

        def propose(
            self, op: str, args: tuple[int | float | str, ...]
        ) -> dict[str, Any]:
            svc, count = args
            return {
                "table": f"deploy_{self.env}",
                "key_col": "service",
                "key_val": str(svc),
                "field": "replicas",
                "before": 2,
                "after": count,
            }

        def apply(
            self, op: str, args: tuple[int | float | str, ...], diff: Any
        ) -> int | float | str:
            writes_by_env[self.env].append((op, args))
            return diff.after

    deploy_spec = BackendSpec(
        name="deploy",
        ops=("SET_REPLICAS",),
        mutating_ops=("SET_REPLICAS",),
        build=lambda params: DeployPlugin(
            env=str((params or {}).get("env", "staging"))
        ),
        description="Mock parameterized deployment plugin",
    )
    orig_spec = backends_mod.backend_spec

    def _patched_spec(name: str) -> BackendSpec:
        if name == "deploy":
            return deploy_spec
        return orig_spec(name)

    monkeypatch.setattr(backends_mod, "backend_spec", _patched_spec)

    session_path = tmp_path / "deploy_session.json"
    ir_src = 'r0 = CALL(backend=deploy, op=SET_REPLICAS, args=[ " api", 6 ])\nEMIT(r0)'

    # 1. Stage dry-run plan targeting env="staging"
    plan = run_fabric_step(
        mode="plan",
        ir_text=ir_src,
        backend_names=("deploy",),
        backend_params={"deploy": {"env": "staging"}},
        session_path=session_path,
    )
    assert plan["status"] == "PLAN_READY"
    assert plan["trace"]["plan_diff"]["backend_params"] == '{"env":"staging"}'
    assert plan["trace"]["plan_diff"]["backend_target_identity"] == "deploy:staging"
    assert writes_by_env["staging"] == []
    assert writes_by_env["prod"] == []

    # 2. Retargeting apply to env="prod" via --backend-params fails with WORLD_MISMATCH (0 writes to prod)
    with pytest.raises(ExecutionError) as exc_retarget:
        apply_fabric_plan(
            session_path=session_path,
            plan_hash=plan["plan_hash"],
            backend_names=("deploy",),
            backend_params={"deploy": {"env": "prod"}},
        )
    assert exc_retarget.value.code == "WORLD_MISMATCH"
    assert writes_by_env["prod"] == []
    assert writes_by_env["staging"] == []

    # 3. Dynamic plugin target_identity() drift (same params, live target switched to prod) also fails!
    live_override["target"] = "deploy:prod"
    with pytest.raises(ExecutionError) as exc_drift:
        apply_fabric_plan(
            session_path=session_path,
            plan_hash=plan["plan_hash"],
            backend_names=("deploy",),
            backend_params={"deploy": {"env": "staging"}},
        )
    assert exc_drift.value.code == "WORLD_MISMATCH"
    assert writes_by_env["prod"] == []
    assert writes_by_env["staging"] == []

    # 4. Restoring matching target_identity & params commits cleanly to staging only
    live_override["target"] = None
    applied = apply_fabric_plan(
        session_path=session_path,
        plan_hash=plan["plan_hash"],
        backend_names=("deploy",),
        backend_params={"deploy": {"env": "staging"}},
    )
    assert applied["status"] == "COMMITTED"
    assert len(writes_by_env["staging"]) == 1
    assert writes_by_env["prod"] == []


def test_deterministic_ssa_ambiguity_engine_and_optin_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rung 7a.5 Gate 4: all 5 divergence classes + read-only equivalence + opt-in CLI."""
    from klab.ir import (
        BackendRegistry,
        SqliteMicroWorld,
        StepFabricRunner,
        UnitsBackend,
        analyze_ssa_ambiguity,
        check_zero_identity_lexicon,
    )
    from klab.ir.fabric_cli import run_fabric_step
    from klab.ir.world import ColumnSpec, SchemaSpec, TableSpec

    schema = SchemaSpec(
        schema_id="battery_diag",
        tables=(
            TableSpec(
                name="packs",
                key_col="pack_id",
                columns=(
                    ColumnSpec("pack_id", "TEXT"),
                    ColumnSpec("pack_v", "REAL", 40.0, 60.0, 2, unit="V"),
                    ColumnSpec("soc_pct", "REAL", 10.0, 95.0, 2, unit="pct"),
                ),
                row_keys=("PK01",),
            ),
        ),
    )

    with SqliteMicroWorld(schema, seed=42) as world:
        runner = StepFabricRunner(
            world=world,
            registry=BackendRegistry((UnitsBackend(),)),
        )

        # 0. Read-only outcome equivalence suppression (different ASTs, identical VerifiedTrace output)
        eq_a = parse_ir(
            'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="PK01", fields=[ pack_v ])\n'
            "r1 = CALC(ADD, r0.pack_v, 0)\n"
            "EMIT(r1)",
            IrFormat.SSA,
        )
        eq_b = parse_ir(
            'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="PK01", fields=[ pack_v ])\n'
            "EMIT(r0.pack_v)",
            IrFormat.SSA,
        )
        rep_eq = analyze_ssa_ambiguity([eq_a, eq_b], runner=runner)
        assert rep_eq.status == "EQUIVALENT"
        assert rep_eq.is_ambiguous is False
        assert rep_eq.clarification_prompt is None
        assert rep_eq.equivalent_outputs is not None

        # 1. COLUMN_DIVERGENCE
        col_a = parse_ir(
            'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="PK01", fields=[ pack_v ])\nEMIT(r0.pack_v)',
            IrFormat.SSA,
        )
        col_b = parse_ir(
            'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="PK01", fields=[ soc_pct ])\nEMIT(r0.soc_pct)',
            IrFormat.SSA,
        )
        rep_col = analyze_ssa_ambiguity([col_a, col_b], runner=runner)
        assert rep_col.status == "COLUMN_DIVERGENCE"
        assert rep_col.is_ambiguous is True
        assert rep_col.clarification_prompt is not None
        assert "pack_v" in rep_col.clarification_prompt
        assert "soc_pct" in rep_col.clarification_prompt
        assert check_zero_identity_lexicon(rep_col.clarification_prompt) == ()

        # 2. OP_DIVERGENCE
        op_a = parse_ir(
            'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="PK01", fields=[ pack_v, soc_pct ])\n'
            "r1 = CALC(SUB, r0.pack_v, r0.soc_pct)\nEMIT(r1)",
            IrFormat.SSA,
        )
        op_b = parse_ir(
            'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="PK01", fields=[ pack_v, soc_pct ])\n'
            "r1 = CALC(RATIO, r0.pack_v, r0.soc_pct)\nEMIT(r1)",
            IrFormat.SSA,
        )
        rep_op = analyze_ssa_ambiguity([op_a, op_b], runner=runner)
        assert rep_op.status == "OP_DIVERGENCE"
        assert rep_op.clarification_prompt is not None
        assert "SUB" in rep_op.clarification_prompt
        assert "RATIO" in rep_op.clarification_prompt
        assert check_zero_identity_lexicon(rep_op.clarification_prompt) == ()

        # 3. LITERAL_DIVERGENCE
        lit_a = parse_ir(
            'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="PK01", fields=[ pack_v ])\n'
            "r1 = CALC(ADD, r0.pack_v, 10)\nEMIT(r1)",
            IrFormat.SSA,
        )
        lit_b = parse_ir(
            'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="PK01", fields=[ pack_v ])\n'
            "r1 = CALC(ADD, r0.pack_v, 25)\nEMIT(r1)",
            IrFormat.SSA,
        )
        rep_lit = analyze_ssa_ambiguity([lit_a, lit_b], runner=runner)
        assert rep_lit.status == "LITERAL_DIVERGENCE"
        assert rep_lit.clarification_prompt is not None
        assert "10" in rep_lit.clarification_prompt
        assert "25" in rep_lit.clarification_prompt
        assert check_zero_identity_lexicon(rep_lit.clarification_prompt) == ()

        # 4. BACKEND_DIVERGENCE
        be_a = parse_ir(
            'r0 = CALL(backend=units, op=CONVERT, args=[ 10, " degC", " degK" ])\nEMIT(r0)',
            IrFormat.SSA,
        )
        be_b = parse_ir(
            "r0 = CALL(backend=sympy, op=EXACT_RATIO, args=[ 10, 2 ])\nEMIT(r0)",
            IrFormat.SSA,
        )
        rep_be = analyze_ssa_ambiguity([be_a, be_b], runner=None)
        assert rep_be.status == "BACKEND_DIVERGENCE"
        assert rep_be.clarification_prompt is not None
        assert "units.CONVERT" in rep_be.clarification_prompt
        assert "sympy.EXACT_RATIO" in rep_be.clarification_prompt
        assert check_zero_identity_lexicon(rep_be.clarification_prompt) == ()

        # 5. STRUCTURAL_DIVERGENCE (EMIT vs HALT_RESIDUAL)
        st_b = parse_ir('HALT_RESIDUAL(span=" excluding spikes")', IrFormat.SSA)
        rep_st = analyze_ssa_ambiguity([col_a, st_b], runner=runner)
        assert rep_st.status == "STRUCTURAL_DIVERGENCE"
        assert rep_st.clarification_prompt is not None
        assert "EMIT" in rep_st.clarification_prompt
        assert "HALT_RESIDUAL" in rep_st.clarification_prompt
        assert check_zero_identity_lexicon(rep_st.clarification_prompt) == ()

    # 6. Opt-in --detect-ambiguity in run_fabric_step (default off leaves behavior unchanged)
    ir_sub = (
        'r0 = CALL(backend=units, op=CONVERT, args=[ 10, " degC", " degK" ])\nEMIT(r0)'
    )
    ir_alt = "r0 = CALL(backend=sympy, op=EXACT_RATIO, args=[ 10, 2 ])\nEMIT(r0)"
    monkeypatch.setattr(
        "klab.ir.fabric_cli._compile_neural_ir",
        lambda **kw: (
            (
                ir_sub,
                False,
                0.95,
                [parse_ir(ir_sub, IrFormat.SSA), parse_ir(ir_alt, IrFormat.SSA)],
            )
            if kw.get("return_survivors")
            else (ir_sub, False, 0.95)
        ),
    )
    # Default off -> executes normally
    res_off = run_fabric_step(
        mode="run",
        prompt="convert 10 degC to degK or ratio 10 2",
        loaded=SimpleNamespace(),
        detect_ambiguity=False,
    )
    assert res_off["status"] == "OK"

    # Opt-in on -> halts with structured AMBIGUOUS clarification
    res_on = run_fabric_step(
        mode="run",
        prompt="convert 10 degC to degK or ratio 10 2",
        loaded=SimpleNamespace(),
        detect_ambiguity=True,
    )
    assert res_on["status"] == "AMBIGUOUS"
    assert res_on["ambiguity"]["status"] == "BACKEND_DIVERGENCE"
    assert "units.CONVERT" in res_on["output"]
    assert check_zero_identity_lexicon(res_on["output"]) == ()

    # 7. PR #924 review edge cases:
    # (a) Data literals / verbatim HALT_RESIDUAL spans containing words like "my" must not crash
    lit_pronoun_a = parse_ir(
        'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="my tag", fields=[ pack_v ])\nEMIT(r0.pack_v)',
        IrFormat.SSA,
    )
    lit_pronoun_b = parse_ir(
        'r0 = LOOKUP(table=packs, key_col=pack_id, key_val="your tag", fields=[ pack_v ])\nEMIT(r0.pack_v)',
        IrFormat.SSA,
    )
    rep_lit_pronoun = analyze_ssa_ambiguity([lit_pronoun_a, lit_pronoun_b], runner=None)
    assert rep_lit_pronoun.status == "LITERAL_DIVERGENCE"
    assert rep_lit_pronoun.clarification_prompt is not None
    assert "my tag" in rep_lit_pronoun.clarification_prompt
    assert "your tag" in rep_lit_pronoun.clarification_prompt

    res_pronoun_a = parse_ir('HALT_RESIDUAL(span=" using my discount")', IrFormat.SSA)
    res_pronoun_b = parse_ir('HALT_RESIDUAL(span=" using your coupon")', IrFormat.SSA)
    rep_res_pronoun = analyze_ssa_ambiguity([res_pronoun_a, res_pronoun_b], runner=None)
    assert rep_res_pronoun.status == "STRUCTURAL_DIVERGENCE"
    assert rep_res_pronoun.clarification_prompt is not None
    assert "using my discount" in rep_res_pronoun.clarification_prompt

    # (b) ProposeWrite differing only in key_col surfaces axis="write_key_col"
    pw_a = parse_ir(
        'PROPOSE_WRITE(table=packs, key_col=pack_id, key_val="PK01", field=pack_v, value=50)',
        IrFormat.SSA,
    )
    pw_b = parse_ir(
        'PROPOSE_WRITE(table=packs, key_col=serial_id, key_val="PK01", field=pack_v, value=50)',
        IrFormat.SSA,
    )
    rep_pw = analyze_ssa_ambiguity([pw_a, pw_b], runner=None)
    assert rep_pw.status == "STRUCTURAL_DIVERGENCE"
    assert rep_pw.divergences[0].axis == "write_key_col"
    assert rep_pw.divergences[0].values == ("pack_id", "serial_id")
    assert rep_pw.clarification_prompt is not None
    assert "pack_id | serial_id" in rep_pw.clarification_prompt


def test_exact_numeric_identity_decoupled_from_presentation(tmp_path: Path) -> None:
    """Rung 7a.6 Gate 1: .6f presentation formatting never drives equality or hashing."""
    import sqlite3

    from klab.ir import (
        IrFormat,
        MacroStore,
        StepFabricRunner,
        SyntaxReject,
        analyze_ssa_ambiguity,
        canonical_scalar_key,
        parse_ir,
    )
    from klab.ir.backends import _compute_plan_hash, _compute_receipt_hash
    from klab.ir.fabric_cli import ExistingSqliteWorld

    # 1. Exact canonical_scalar_key invariants
    assert canonical_scalar_key(-0.0) == canonical_scalar_key(0.0)
    assert canonical_scalar_key(1.0000001) != canonical_scalar_key(1.0000002)
    assert canonical_scalar_key(1e-7) != canonical_scalar_key(2e-7)
    assert canonical_scalar_key(5) != canonical_scalar_key(5.0)
    assert canonical_scalar_key(
        5, preserve_int_float_type=False
    ) == canonical_scalar_key(5.0, preserve_int_float_type=False)
    for bad in (float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(SyntaxReject):
            canonical_scalar_key(bad)  # type: ignore[arg-type]

    # 2. Ambiguity engine reports COLUMN_DIVERGENCE (NOT EQUIVALENT) for 1.0000001 vs 1.0000002 & 1e-7 vs 2e-7
    db_path = tmp_path / "micro_precision.sqlite"
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE sensors ("
        "sid TEXT PRIMARY KEY, "
        "v_a REAL NOT NULL, v_b REAL NOT NULL, "
        "tiny_a REAL NOT NULL, tiny_b REAL NOT NULL)"
    )
    conn.execute("INSERT INTO sensors VALUES ('S1', 1.0000001, 1.0000002, 1e-7, 2e-7)")
    conn.commit()
    conn.close()

    with ExistingSqliteWorld(db_path, schema_id="precision_test") as world:
        runner = StepFabricRunner(world=world)

        ast_va = parse_ir(
            'r0 = LOOKUP(table=sensors, key_col=sid, key_val="S1", fields=[ v_a ])\nEMIT(r0.v_a)',
            IrFormat.SSA,
        )
        ast_vb = parse_ir(
            'r0 = LOOKUP(table=sensors, key_col=sid, key_val="S1", fields=[ v_b ])\nEMIT(r0.v_b)',
            IrFormat.SSA,
        )
        rep_v = analyze_ssa_ambiguity([ast_va, ast_vb], runner=runner)
        assert rep_v.status == "COLUMN_DIVERGENCE"
        assert rep_v.is_ambiguous is True

        ast_ta = parse_ir(
            'r0 = LOOKUP(table=sensors, key_col=sid, key_val="S1", fields=[ tiny_a ])\nEMIT(r0.tiny_a)',
            IrFormat.SSA,
        )
        ast_tb = parse_ir(
            'r0 = LOOKUP(table=sensors, key_col=sid, key_val="S1", fields=[ tiny_b ])\nEMIT(r0.tiny_b)',
            IrFormat.SSA,
        )
        rep_t = analyze_ssa_ambiguity([ast_ta, ast_tb], runner=runner)
        assert rep_t.status == "COLUMN_DIVERGENCE"
        assert rep_t.is_ambiguous is True

        # Trace hashes differ for sub-1e-6 output differences
        tr_a = runner.execute(ast_va)
        tr_b = runner.execute(ast_vb)
        assert tr_a.trace_hash != tr_b.trace_hash
        assert runner.execute(ast_ta).trace_hash != runner.execute(ast_tb).trace_hash

        # Optimistic concurrency STALE_PLAN catches 1.0000001 -> 1.0000002 concurrent edit
        with pytest.raises(ExecutionError) as exc_stale:
            world.apply_checked_update(
                table="sensors",
                key_col="sid",
                key_val="S1",
                field="v_a",
                expected_before=1.0000002,
                new_value=2.0,
            )
        assert exc_stale.value.code == "STALE_PLAN"

    # 3. Plan hash, receipt hash, and MacroStore macro_id preserve exact float64 identity
    ph1 = _compute_plan_hash(
        schema_id="s",
        world_seed=1,
        table="t",
        key_col="k",
        key_val="1",
        field="v",
        before=1.0000001,
        after=2.0,
    )
    ph2 = _compute_plan_hash(
        schema_id="s",
        world_seed=1,
        table="t",
        key_col="k",
        key_val="1",
        field="v",
        before=1.0000002,
        after=2.0,
    )
    assert ph1 != ph2

    rh1 = _compute_receipt_hash(
        schema_id="s",
        world_seed=1,
        table="t",
        key_col="k",
        key_val="1",
        field="v",
        before=1e-7,
        committed_value=2e-7,
        plan_hash=ph1,
    )
    rh2 = _compute_receipt_hash(
        schema_id="s",
        world_seed=1,
        table="t",
        key_col="k",
        key_val="1",
        field="v",
        before=1e-7,
        committed_value=3e-7,
        plan_hash=ph1,
    )
    assert rh1 != rh2

    store_path = tmp_path / "exact_macros.json"
    store = MacroStore(store_path)
    m1, _ = store.register("tiny_one", "r0 = CALC(ADD, 1, 1.0000001)\nEMIT(r0)")
    m2, _ = store.register("tiny_two", "r0 = CALC(ADD, 1, 1.0000002)\nEMIT(r0)")
    assert m1.macro_id != m2.macro_id
    assert "1.0000001" in m1.template_ssa
    assert "1.0000002" in m2.template_ssa

    # B1a regression: reload persisted MacroStore & instantiate high-precision float losslessly
    reloaded_store = MacroStore(store_path)
    m1_reloaded = reloaded_store.get("tiny_one")
    assert m1_reloaded.macro_id == m1.macro_id
    inst_ast = reloaded_store.instantiate("tiny_one", {})
    assert inst_ast.ops[0].rhs.value == pytest.approx(1.0000001, rel=0.0, abs=0.0)  # type: ignore[union-attr]

    # B1b regression: pre-PR #925 legacy MacroStore JSON (without ast_exact_digest) loads cleanly
    from klab.ir.crystallize import _compute_macro_id

    legacy_path = tmp_path / "legacy_macros.json"
    legacy_ssa = "r0 = CALC(ADD, 1, 2)\nEMIT(r0)"
    legacy_tmp = MacroStore(tmp_path / "legacy_helper.json")
    legacy_meta, _ = legacy_tmp.register("legacy_add", legacy_ssa)
    legacy_id = _compute_macro_id(
        name="legacy_add",
        template_ssa=legacy_meta.template_ssa,
        params=legacy_meta.params,
        dependencies=legacy_meta.dependencies,
        effect=legacy_meta.effect,
        dependency_digests=legacy_meta.dependency_digests,
        ast_exact_digest=None,
    )
    legacy_entry = legacy_meta.to_dict()
    legacy_entry.pop("ast_exact_digest", None)
    legacy_entry["macro_id"] = legacy_id
    legacy_path.write_text(
        json.dumps({"format": "klab-macro-store-v1", "macros": [legacy_entry]}),
        encoding="utf-8",
    )
    legacy_reloaded = MacroStore(legacy_path)
    assert legacy_reloaded.get("legacy_add").macro_id == legacy_id
    assert legacy_reloaded.get("legacy_add").ast_exact_digest is None


def test_waymark_calibration_sidecar_production_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rung 7a.6 Gate 2: checkpoint-bound WaymarkCalibration reaches score_waymark_candidates and rejects mismatches."""
    import math

    from klab.ir.fabric_cli import WaymarkCalibration, run_fabric_step
    from klab.probes import concordance as conc_mod

    run_dir = tmp_path / "wm7_run"
    ckpt_dir = run_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_sha = "a" * 64
    fake_wm = SimpleNamespace(
        run=run_dir,
        identity={
            "run_id": "wm7-waymark-4bit-35m-s42-xpu",
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_relative_path": "checkpoints/latest.pt",
        },
    )
    fake_gen = SimpleNamespace()
    ir_a = (
        'r0 = CALL(backend=units, op=CONVERT, args=[ 10, " degC", " degK" ])\nEMIT(r0)'
    )
    ir_b = (
        'r0 = CALL(backend=units, op=CONVERT, args=[ 10, " degC", " degF" ])\nEMIT(r0)'
    )

    # Synthetic raw 16-class logits where T=1.0 puts p_structural(ir_a) = 0.002 (< 0.50 -> exhausted),
    # while calibrated T*=4.46 softens p_structural(ir_a) to ~0.18 (>= 0.05 -> accepted!).
    raw_logits_a = [-6.0] * 16
    raw_logits_a[10] = 0.0  # K (insufficient) slightly above P in raw logits
    raw_logits_a[
        15
    ] = -6.2  # P: raw exp(-6.2) ~ 0.0020, scaled /4.46 -> exp(-1.39) ~ 0.17+

    def _softmax_struct(logits: list[float], temp: float) -> dict[str, Any]:
        scaled = [x / temp for x in logits]
        m = max(scaled)
        exps = [math.exp(x - m) for x in scaled]
        z = sum(exps)
        probs = [e / z for e in exps]
        return {
            "gate_bits": 4,
            "probs": probs,
            "p_accept": probs[15],
            "p_structural": probs[14] + probs[15],
            "pred_label": "P" if probs[15] >= probs[10] else "K",
        }

    captured_calls: list[dict[str, Any]] = []

    def _fake_score(_wm: Any, prompts: list[str], **kw: Any) -> list[dict[str, Any]]:
        captured_calls.append(dict(kw))
        temp = float(kw.get("temperature", 1.0))
        return [_softmax_struct(raw_logits_a, temp) for _ in prompts]

    monkeypatch.setattr(conc_mod, "_greedy_generate", lambda *_a, **_kw: ir_a)
    monkeypatch.setattr(conc_mod, "_generate_candidate", lambda *_a, **_kw: ir_b)
    monkeypatch.setattr(conc_mod, "_resolve_waymark_gate_bits", lambda _w, b: b or 4)
    monkeypatch.setattr(conc_mod, "score_waymark_candidates", _fake_score)

    # 1. Explicit sidecar wired into run_fabric_step passes T*=4.46 and t=0.05 -> accepts (matches audit)
    cal = WaymarkCalibration(
        checkpoint_identity=ckpt_sha,
        temperature=4.46,
        veto_threshold=0.05,
        gate_bits=4,
        selection_policy="veto_then_joint",
        run_id="wm7-waymark-4bit-35m-s42-xpu",
        checkpoint_relative_path="checkpoints/latest.pt",
    )
    cal_path = ckpt_dir / "latest.waymark_calibration.json"
    cal.save(cal_path)

    res = run_fabric_step(
        mode="run",
        prompt="convert 10 degC to degK",
        loaded=fake_gen,
        waymark_loaded=fake_wm,
        waymark_calibration=cal_path,
        rerank_k=2,
    )
    assert res["status"] == "OK"
    assert captured_calls[-1]["temperature"] == pytest.approx(4.46)
    expected_ps = _softmax_struct(raw_logits_a, 4.46)["p_structural"]
    assert res["p_structural"] == pytest.approx(expected_ps)
    assert res["waymark_calibration"]["checkpoint_identity"] == ckpt_sha
    assert res["waymark_calibration"]["temperature"] == pytest.approx(4.46)

    # 2. Auto-discovery finds adjacent latest.waymark_calibration.json when waymark_calibration=None
    captured_calls.clear()
    res_auto = run_fabric_step(
        mode="run",
        prompt="convert 10 degC to degK",
        loaded=fake_gen,
        waymark_loaded=fake_wm,
        rerank_k=2,
    )
    assert res_auto["status"] == "OK"
    assert captured_calls[-1]["temperature"] == pytest.approx(4.46)
    assert res_auto["p_structural"] == pytest.approx(expected_ps)

    # 3. Mismatched checkpoint_identity raises loudly (prevents silent mis-calibrated replay)
    bad_cal = WaymarkCalibration(
        checkpoint_identity="b" * 64,
        temperature=4.46,
        veto_threshold=0.05,
        gate_bits=4,
    )
    bad_path = tmp_path / "wrong_cal.json"
    bad_cal.save(bad_path)
    with pytest.raises(ValueError, match="does not match loaded checkpoint"):
        run_fabric_step(
            mode="run",
            prompt="convert 10 degC to degK",
            loaded=fake_gen,
            waymark_loaded=fake_wm,
            waymark_calibration=bad_path,
            rerank_k=2,
        )

    # 4. Stale auto-discovered sidecar next to an updated checkpoint ALSO fails loudly
    fake_wm_updated = SimpleNamespace(
        run=run_dir,
        identity={
            "run_id": "wm7-waymark-4bit-35m-s42-xpu",
            "checkpoint_sha256": "c" * 64,
            "checkpoint_relative_path": "checkpoints/latest.pt",
        },
    )
    with pytest.raises(ValueError, match="does not match loaded checkpoint"):
        run_fabric_step(
            mode="run",
            prompt="convert 10 degC to degK",
            loaded=fake_gen,
            waymark_loaded=fake_wm_updated,
            rerank_k=2,
        )

    # 5. Non-blocking PR #925 fixes: bool rejected for temperature/veto_threshold/gate_bits
    with pytest.raises(TypeError, match="cannot be bool"):
        WaymarkCalibration(ckpt_sha, True, 0.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cannot be bool"):
        WaymarkCalibration(ckpt_sha, 1.0, False)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="cannot be bool"):
        WaymarkCalibration.from_dict(
            {
                "checkpoint_identity": ckpt_sha,
                "temperature": True,
                "veto_threshold": 0.5,
            }
        )
    with pytest.raises(TypeError, match="cannot be bool"):
        WaymarkCalibration.from_dict(
            {
                "checkpoint_identity": ckpt_sha,
                "temperature": 1.0,
                "veto_threshold": False,
            }
        )

    # 6. AMBIGUOUS early return preserves waymark_calibration provenance
    res_amb = run_fabric_step(
        mode="run",
        prompt="convert 10 degC to degK or degF",
        loaded=fake_gen,
        waymark_loaded=fake_wm,
        waymark_calibration=cal_path,
        rerank_k=2,
        detect_ambiguity=True,
    )
    assert res_amb["status"] == "AMBIGUOUS"
    assert res_amb["waymark_calibration"]["checkpoint_identity"] == ckpt_sha
    assert res_amb["waymark_calibration"]["temperature"] == pytest.approx(4.46)


def test_cold_resume_brain_transplant_preserves_receipt_units_and_guards(
    tmp_path: Path,
) -> None:
    """Rung 10 Gate 1: Turn 1 persists CommittedReceipt -> fresh process/lobe Turn 2 via FabricSession."""
    import sqlite3

    from klab.ir import (
        BackendRegistry,
        ExecutionError,
        IrFormat,
        StateBackend,
        StepFabricRunner,
        UnitsBackend,
        parse_ir,
        verify_static_provenance,
    )
    from klab.ir.fabric_cli import ExistingSqliteWorld, FabricSession

    db_a = tmp_path / "world_a.sqlite"
    db_b = tmp_path / "world_b.sqlite"
    for db_p in (db_a, db_b):
        conn = sqlite3.connect(str(db_p))
        conn.execute(
            'CREATE TABLE "ro_metrics" ( "m_id" TEXT PRIMARY KEY, "val_nm" REAL NOT NULL )'
        )
        conn.execute(
            'CREATE TABLE "rw_limits" ( "lim_id" TEXT PRIMARY KEY, "cap_nm" REAL NOT NULL )'
        )
        conn.execute('INSERT INTO "ro_metrics" VALUES ("M-01", 250.0)')
        conn.execute('INSERT INTO "rw_limits" VALUES ("L-01", 500.0)')
        conn.commit()
        conn.close()

    session_path = tmp_path / "cold_resume_session.json"
    col_units = {"ro_metrics": {"val_nm": "nM"}, "rw_limits": {"cap_nm": "nM"}}
    writable = ("rw_limits",)

    # --- Turn 1 (Lobe A): plan + commit write into FabricSession on disk ---
    turn1_ir = (
        'PROPOSE_WRITE(table= rw_limits, key_col= lim_id, key_val=" L-01", '
        "field= cap_nm, value=120)"
    )
    with ExistingSqliteWorld(
        db_a, schema_id="cold_world", column_units=col_units, writable_tables=writable
    ) as w1:
        r1 = StepFabricRunner(
            world=w1,
            registry=BackendRegistry((UnitsBackend(),)),
        )
        hdr1 = r1.schema_header()
        assert "table ro_metrics [ro] ( m_id:TEXT, val_nm:REAL[nM] )" in hdr1
        assert "table rw_limits [rw] ( lim_id:TEXT, cap_nm:REAL[nM] )" in hdr1

        # Verify read-only table refusal on Turn 1
        ro_ast = parse_ir(
            'PROPOSE_WRITE(table= ro_metrics, key_col= m_id, key_val=" M-01", field= val_nm, value=10)',
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_ro1:
            r1.execute(ro_ast, execution_mode="plan")
        assert exc_ro1.value.code == "READ_ONLY_TABLE"

        ast1 = parse_ir(turn1_ir, IrFormat.SSA)
        verify_static_provenance("Set rw_limits L-01 cap_nm to 120", hdr1, ast1)
        plan_tr = r1.execute(ast1, execution_mode="plan")
        assert plan_tr.status == "PLAN_READY"
        receipt = r1.apply_plan(plan_tr, approved=True)
        assert receipt.committed_value == 120
        assert receipt.unit == "nM"

        sess1 = FabricSession(session_path)
        sess1.committed_receipts["updated_cap"] = receipt
        sess1.save()

    # --- Cold Resume (Lobe B, zero chat history, wiped KV cache, fresh runner) ---
    sess2 = FabricSession(session_path)
    state_b = sess2.build_state_backend()
    assert isinstance(state_b, StateBackend)
    with ExistingSqliteWorld(
        db_a, schema_id="cold_world", column_units=col_units, writable_tables=writable
    ) as w2:
        r2 = StepFabricRunner(
            world=w2,
            registry=BackendRegistry((UnitsBackend(), state_b)),
        )
        hdr2 = r2.schema_header()
        turn2_ir = (
            'r0 = CALL(backend=state, op=GET, args=[ " updated_cap" ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0, " nM", " uM" ])\n'
            "EMIT(r1)"
        )
        ast2 = parse_ir(turn2_ir, IrFormat.SSA)
        verify_static_provenance("Convert updated_cap from nM to uM", hdr2, ast2)
        tr2 = r2.execute(ast2)
        assert tr2.status == "OK"
        assert tr2.outputs[0][1] == pytest.approx(0.12)

        # Dimensional guard still enforced on cold-resumed receipt unit (nM -> mg/mL blocked!)
        bad_dim = parse_ir(
            'r0 = CALL(backend=state, op=GET, args=[ " updated_cap" ])\n'
            'r1 = CALL(backend=units, op=CONVERT, args=[ r0, " nM", " mg/mL" ])\n'
            "EMIT(r1)",
            IrFormat.SSA,
        )
        with pytest.raises(ExecutionError) as exc_dim:
            r2.execute(bad_dim)
        assert exc_dim.value.code == "COLUMN_DIMENSION_MISMATCH"

        # READ_ONLY_TABLE still enforced on cold-resumed Turn 2
        with pytest.raises(ExecutionError) as exc_ro2:
            r2.execute(ro_ast, execution_mode="plan")
        assert exc_ro2.value.code == "READ_ONLY_TABLE"

    # WORLD_MISMATCH still enforced if Turn 1's plan is replayed against DB B
    with ExistingSqliteWorld(
        db_b, schema_id="cold_world", column_units=col_units, writable_tables=writable
    ) as wb:
        rb = StepFabricRunner(
            world=wb,
            registry=BackendRegistry((UnitsBackend(),)),
        )
        with pytest.raises(ExecutionError) as exc_wm:
            rb.apply_plan(plan_tr, approved=True)
        assert exc_wm.value.code == "WORLD_MISMATCH"
