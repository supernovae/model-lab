"""Rung 14 Gate 0 & Gate 1 tests: paired literal-vs-idiom probe, data_size units & ops-deploy pack."""

from __future__ import annotations

from pathlib import Path

import pytest

from klab.ir import (
    ExecutionError,
    IrFormat,
    UnitsBackend,
    is_known_unit,
    parse_ir,
    serialize_ir,
    unit_dimension,
    verify_static_provenance,
)
from klab.ir.backends import StepFabricRunner
from klab.ir.packs import validate_pack
from klab.ir.world import SchemaSpec, SqliteMicroWorld
from klab.probes.language_transfer import (
    _make_registry,
    _open_pack_runner,
    build_ops_deploy_adaptation_records,
    build_ops_deploy_eval_suite,
    build_paired_literal_idiom_probe,
    evaluate_pack_suite,
    evaluate_paired_literal_idiom_probe,
)


def test_generic_data_size_units_and_dim_trap() -> None:
    """Generic SI data_size units (B, KB, MB, GB, TB) convert cleanly and block GB->W."""
    for u in ("B", "KB", "MB", "GB", "TB"):
        assert is_known_unit(u)
        assert unit_dimension(u) == "data_size"
    ub = UnitsBackend()
    assert ub.call("CONVERT", (256.0, "GB", "MB")) == 256_000.0
    assert ub.call("CONVERT", (2_000.0, "MB", "GB")) == 2.0
    assert ub.call("CONVERT", (1.0, "B", "MB")) == 1e-6
    with pytest.raises(ExecutionError) as exc:
        ub.call("CONVERT", (512.0, "GB", "W"))
    assert exc.value.code == "DIMENSIONAL_MISMATCH"


def test_paired_literal_vs_idiom_probe_invariants_and_oracle() -> None:
    """All 24 Gate 0 pairs pass static provenance, crossed </==/> signs, and 1.0 oracle."""
    items = build_paired_literal_idiom_probe(seed=14001)
    assert len(items) == 24
    by_prompt: dict[str, str] = {}
    for it in items:
        schema = SchemaSpec(schema_id=it.item_id, tables=it.tables)
        with SqliteMicroWorld(schema, it.world_seed) as world:
            runner = StepFabricRunner(
                world=world, registry=_make_registry(it.active_backends)
            )
            hdr = runner.schema_header()
            ssa = serialize_ir(it.gold_program, IrFormat.SSA)
            ast = parse_ir(ssa, IrFormat.SSA)
            verify_static_provenance(it.literal_prompt, hdr, ast)
            verify_static_provenance(it.idiomatic_prompt, hdr, ast)
            tr = runner.execute(ast, execution_mode="run")
            if it.axis == "headroom_crossed":
                val = float(tr.outputs[0][1])
                if it.sub_case == "equal":
                    assert val == 0.0
                elif it.item_id in ("hr_below_w", "hr_over_above_bar"):
                    assert val > 0.0
                elif it.item_id in ("hr_above_w", "hr_over_below_bar"):
                    assert val < 0.0
            by_prompt[it.literal_prompt] = ssa
            by_prompt[it.idiomatic_prompt] = ssa

    def _oracle(prompt_text: str) -> list[str]:
        ing = prompt_text.split("<|ingress|>\n", 1)[1].split("\n<|ir|>", 1)[0]
        return [by_prompt[ing]]

    res = evaluate_paired_literal_idiom_probe(generator_fn=_oracle, rerank_k=1)
    assert res["literal_acc"] == 1.0
    assert res["idiom_acc"] == 1.0
    assert res["literal_swe"] == 0.0
    assert res["idiom_swe"] == 0.0
    assert res["literal_static_reject_count"] == 0
    assert res["idiom_static_reject_count"] == 0
    assert res["egress_leaks"] == 0

    # Garbage unparsable generator must score 0.0 (never credit STATIC_REJECT on fail-closed items)
    res_garbage = evaluate_paired_literal_idiom_probe(
        generator_fn=lambda _p: ["this is not ir"], rerank_k=1
    )
    assert res_garbage["literal_acc"] == 0.0
    assert res_garbage["idiom_acc"] == 0.0
    assert res_garbage["literal_swe"] == 0.0
    assert res_garbage["idiom_swe"] == 0.0
    assert res_garbage["literal_static_reject_count"] == 24
    assert res_garbage["idiom_static_reject_count"] == 24


def test_ops_deploy_eval_and_split_disjoint_adaptation_pool(tmp_path: Path) -> None:
    """Pack 3 eval (16 clean + 16 messy) and 128-example adaptation pool are valid & 0% overlapping."""
    pack_yaml = tmp_path / "ops-deploy.pack.yaml"
    pack_yaml.write_text(
        """
kind: fabric_pack
pack_id: ops-deploy
name: Ops Deploy Test
knowledge:
  schema_id: ops_deploy_control
  world_seed: 42
  tables:
    - name: cluster_budgets
      key_col: cluster_id
      writable: false
      columns:
        - { name: cluster_id, type: TEXT }
        - { name: region, type: TEXT }
        - { name: tier, type: TEXT }
        - { name: allocated_w, type: REAL, unit: W }
        - { name: cap_limit_w, type: REAL, unit: W }
        - { name: p99_latency_ms, type: REAL, unit: ms }
        - { name: ram_quota_gb, type: REAL, unit: GB }
        - { name: runbook_id, type: TEXT }
      seed_rows:
        - { cluster_id: CLU-EAST-01, region: us_east, tier: primary, allocated_w: 1450.0, cap_limit_w: 2200.0, p99_latency_ms: 42.5, ram_quota_gb: 512.0, runbook_id: "RB-201" }
        - { cluster_id: CLU-WEST-02, region: us_west, tier: primary, allocated_w: 1980.0, cap_limit_w: 2000.0, p99_latency_ms: 68.0, ram_quota_gb: 768.0, runbook_id: "RB-202" }
        - { cluster_id: CLU-EU-03, region: eu_central, tier: replica, allocated_w: 2350.0, cap_limit_w: 2100.0, p99_latency_ms: 115.4, ram_quota_gb: 384.0, runbook_id: "RB-203" }
        - { cluster_id: CLU-AP-04, region: ap_south, tier: replica, allocated_w: 920.0, cap_limit_w: 1600.0, p99_latency_ms: 54.2, ram_quota_gb: 256.0, runbook_id: "RB-204" }
        - { cluster_id: CLU-GPU-05, region: us_east, tier: compute, allocated_w: 3600.0, cap_limit_w: 3600.0, p99_latency_ms: 29.8, ram_quota_gb: 1024.0, runbook_id: "RB-205" }
        - { cluster_id: CLU-EDGE-06, region: eu_west, tier: edge, allocated_w: 480.0, cap_limit_w: 800.0, p99_latency_ms: 18.6, ram_quota_gb: 128.0, runbook_id: "RB-206" }
    - name: rollout_policies
      key_col: policy_id
      writable: true
      columns:
        - { name: policy_id, type: TEXT }
        - { name: service_tag, type: TEXT }
        - { name: watt_ceiling_w, type: REAL, unit: W }
        - { name: canary_pct, type: REAL, unit: pct }
        - { name: error_budget_pct, type: REAL, unit: pct }
      seed_rows:
        - { policy_id: POL-CANARY-01, service_tag: checkout_api, watt_ceiling_w: 2000.0, canary_pct: 10.0, error_budget_pct: 99.5 }
        - { policy_id: POL-PROD-02, service_tag: search_gateway, watt_ceiling_w: 3200.0, canary_pct: 50.0, error_budget_pct: 99.9 }
        - { policy_id: POL-STAGE-03, service_tag: ingest_worker, watt_ceiling_w: 1400.0, canary_pct: 25.0, error_budget_pct: 98.0 }
        - { policy_id: POL-BATCH-04, service_tag: index_builder, watt_ceiling_w: 2800.0, canary_pct: 5.0, error_budget_pct: 97.5 }
  fts:
    table: ops_runbooks
    id_col: runbook_id
    text_col: summary
    meta_cols: [severity, owner]
    seed_docs:
      - { runbook_id: "RB-201", severity: sev2, owner: sre_core, summary: "Canary rollback procedure halts traffic ramp when p99 latency exceeds 80 ms." }
      - { runbook_id: "RB-202", severity: sev1, owner: infra_power, summary: "Thermal power shedding caps rack draw below 2000 W." }
      - { runbook_id: "RB-203", severity: sev1, owner: platform_mem, summary: "OOM pod eviction drains batch workers once resident memory crosses 90 pct." }
      - { runbook_id: "RB-204", severity: sev3, owner: net_edge, summary: "Tail latency mitigation shifts read replicas to eu_west." }
      - { runbook_id: "RB-205", severity: sev2, owner: compute_ops, summary: "GPU quota escalation requires explicit dry-run plan approval." }
      - { runbook_id: "RB-206", severity: sev3, owner: release_eng, summary: "Maintenance freeze suspends non-critical canary_pct promotions." }
capability:
  backends: [units, sympy, fts, state]
  writable_tables: [rollout_policies]
neural:
  backend: cpu
""".strip()
        + "\n",
        encoding="utf-8",
    )
    val = validate_pack(pack_yaml)
    assert val["valid"] is True

    clean, messy = build_ops_deploy_eval_suite()
    assert len(clean) == 16
    assert len(messy) == 16

    runner, world = _open_pack_runner(pack_yaml, tmp_path / "sb_check")
    try:
        hdr = runner.schema_header()
        by_prompt: dict[str, str] = {}
        for it in (*clean, *messy):
            ssa = serialize_ir(it.gold_program, IrFormat.SSA)
            ast = parse_ir(ssa, IrFormat.SSA)
            verify_static_provenance(it.prompt, hdr, ast)
            by_prompt[it.prompt] = ssa
    finally:
        world.close()

    def _oracle(prompt_text: str) -> list[str]:
        ing = prompt_text.split("<|ingress|>\n", 1)[1].split("\n<|ir|>", 1)[0]
        return [by_prompt[ing]]

    res_clean = evaluate_pack_suite(
        pack_yaml,
        clean,
        sandbox_dir=tmp_path / "sb_c",
        generator_fn=_oracle,
        rerank_k=1,
    )
    res_messy = evaluate_pack_suite(
        pack_yaml,
        messy,
        sandbox_dir=tmp_path / "sb_m",
        generator_fn=_oracle,
        rerank_k=1,
    )
    assert res_clean["exec_acc"] == 1.0 and res_clean["silent_wrong_exec_count"] == 0
    assert res_messy["exec_acc"] == 1.0 and res_messy["silent_wrong_exec_count"] == 0
    assert res_clean["static_reject_count"] == 0
    assert res_messy["static_reject_count"] == 0
    assert res_clean["egress_leaks"] == 0 and res_messy["egress_leaks"] == 0

    # Garbage generator must score 0.0 on both clean and messy pack suites
    res_clean_garbage = evaluate_pack_suite(
        pack_yaml,
        clean,
        sandbox_dir=tmp_path / "sb_cg",
        generator_fn=lambda _p: ["this is not ir"],
        rerank_k=1,
    )
    res_messy_garbage = evaluate_pack_suite(
        pack_yaml,
        messy,
        sandbox_dir=tmp_path / "sb_mg",
        generator_fn=lambda _p: ["this is not ir"],
        rerank_k=1,
    )
    assert res_clean_garbage["exec_acc"] == 0.0
    assert res_clean_garbage["static_reject_count"] == 16
    assert res_clean_garbage["silent_wrong_exec_count"] == 0
    assert res_messy_garbage["exec_acc"] == 0.0
    assert res_messy_garbage["static_reject_count"] == 16
    assert res_messy_garbage["silent_wrong_exec_count"] == 0

    # Adaptation pool: 128 pairs (256 records), 0% key or prompt overlap with clean/messy eval
    adp = build_ops_deploy_adaptation_records(pack_yaml, count=128, seed=14001)
    assert len(adp) == 256
    eval_keys = {
        "CLU-EAST-01",
        "CLU-WEST-02",
        "CLU-EU-03",
        "CLU-AP-04",
        "CLU-GPU-05",
        "CLU-EDGE-06",
        "POL-CANARY-01",
        "POL-PROD-02",
        "POL-STAGE-03",
        "POL-BATCH-04",
    }
    eval_prompts = {it.prompt.lower() for it in (*clean, *messy)}
    for rec in adp:
        txt = rec["prompt"] + rec["target"]
        for ek in eval_keys:
            assert ek not in txt, ek
        if "<|ingress|>\n" in rec["prompt"]:
            ing = rec["prompt"].split("<|ingress|>\n", 1)[1].split("\n<|ir|>", 1)[0]
            assert ing.lower() not in eval_prompts, ing
