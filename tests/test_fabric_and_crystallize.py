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
    assert set(builtin_backend_names()) == {"units", "sympy", "repo", "state"}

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
    assert "LOOKUP(table=thermal_nodes" in explained["flattened_ssa"]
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
