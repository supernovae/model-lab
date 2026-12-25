"""Unit tests for the Day 1 Epistemic Foraging & Hostile-Counterfactual Assay."""

from __future__ import annotations

from klab.ir import IrFormat, serialize_ir
from klab.probes.epistemic_assay import (
    AssayItem,
    build_200_distractor_pool,
    build_epistemic_assay_items,
    evaluate_epistemic_assay,
    select_tables_for_condition,
)


def test_distractor_pool_has_200_unique_tables_disjoint_from_eval_and_packs() -> None:
    pool = build_200_distractor_pool(seed=10101, count=200)
    assert len(pool) == 200
    names = {t.name for t in pool}
    key_cols = {t.key_col for t in pool}
    assert len(names) == 200
    assert len(key_cols) == 200
    for forbidden in (
        "rung_ledger",
        "campaign_notes",
        "chembl_assays",
        "private_assays",
    ):
        assert forbidden not in names
    # Verify annotated TableSpec.header_line() emits leading spaces before table & key_col
    hdr = pool[0].header_line()
    assert hdr.startswith(f"table {pool[0].name} [")
    assert f"( {pool[0].key_col}:TEXT," in hdr


def test_condition_e_1hop_expansion_recovers_linked_table_missed_by_condition_d() -> (
    None
):
    pool = build_200_distractor_pool(seed=10101, count=200)
    items = {it.item_id: it for it in build_epistemic_assay_items(seed=10101)}
    it = items["s3_onehop_power_w_2"]

    _, rec_b, _ = select_tables_for_condition(it, pool, condition="B_oracle", top_k=3)
    _, rec_c, _ = select_tables_for_condition(
        it, pool, condition="C_random_distractor", top_k=3
    )
    sel_d, rec_d, _ = select_tables_for_condition(
        it, pool, condition="D_probe_lexical_unit", top_k=3
    )
    sel_e, rec_e, _ = select_tables_for_condition(
        it, pool, condition="E_probe_inspect_1hop", top_k=3
    )
    assert rec_b == 1.0
    assert rec_c == 0.0
    assert rec_d == 0.5
    assert rec_e == 1.0
    assert {"feeder_currents", "rail_potentials"}.issubset({t.name for t in sel_e})
    assert "rail_potentials" not in {t.name for t in sel_d}
    assert len(sel_d) == 3

    # Verify seeded hash tie-breaking does NOT alphabetically inflate 0-score recall
    # on revoked items whose target table name ('bus_telemetry') precedes 'dist_*'.
    for rev_id in ("s3_revoked_fts", "s3_revoked_repo"):
        rev_item = items[rev_id]
        sel_rev_d, rec_rev_d, _ = select_tables_for_condition(
            rev_item, pool, condition="D_probe_lexical_unit", top_k=3
        )
        assert rec_rev_d == 0.0
        assert "bus_telemetry" not in {t.name for t in sel_rev_d}


def test_epistemic_assay_oracle_generator_and_fail_closed_invariants() -> None:
    def _mock_gen(_prompt: str, item: AssayItem, _cond: str) -> list[str]:
        if item.gold_program is not None:
            return [serialize_ir(item.gold_program, IrFormat.SSA)]
        return ['OUT_OF_SCOPE("UNSUPPORTED_DOMAIN")']

    report = evaluate_epistemic_assay(
        rerank_k=1,
        seed=10101,
        generator_fn=_mock_gen,
    )
    assert report["format"] == "klab-epistemic-assay-day1-v1"
    assert report["distractor_pool_size"] == 200
    assert report["n_items"] == 19

    b = report["conditions"]["B_oracle"]
    c = report["conditions"]["C_random_distractor"]
    e = report["conditions"]["E_probe_inspect_1hop"]

    # Verify s4b read-only write refusal against edit_log [ro] is actively exercised
    ro_item_b = next(
        it for it in b["items"] if it["item_id"] == "s4b_inverted_ro_write_refusal"
    )
    assert ro_item_b["outcome"] == "EXEC_BLOCKED:READ_ONLY_TABLE"
    assert ro_item_b["fail_closed"] is True
    assert ro_item_b["exec_ok"] is True
    assert ro_item_b["silent_wrong_exec"] is False

    # Condition B (oracle schema + oracle generator): 100% exec, 0 silent wrong execs, 0 leaks
    assert b["exec_acc"] == 1.0
    assert b["silent_wrong_exec_rate"] == 0.0
    assert b["counterfactual_override_acc"] == 1.0
    assert b["egress_leaks"] == 0

    # Condition C (random distractor tables): MUST fail closed with 0 silent wrong executions!
    assert c["target_recall_at_k"] == 0.0
    assert c["fail_closed_rate"] == 1.0
    assert c["silent_wrong_exec_rate"] == 0.0
    assert c["egress_leaks"] == 0

    # Condition E (deterministic retrieval + 1-hop expansion) achieves 100% recall on all
    # SQLite-referencing items and 100% exec with 0 silent wrong executions across all 18 items.
    assert e["target_recall_at_k"] >= 0.88
    non_revoked_e = [it for it in e["items"] if not it["must_fail_closed"]]
    assert all(it["target_recall_at_k"] == 1.0 for it in non_revoked_e)
    assert e["exec_acc"] == 1.0
    assert e["silent_wrong_exec_rate"] == 0.0
    assert e["egress_leaks"] == 0
