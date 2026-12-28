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


def test_s5_idiom_zero_overlap_and_condition_d_failure(tmp_path) -> None:
    """Rung 12 Gate 1: 0% prompt/target overlap on S5, Condition D < 0.25 recall, and 0% corpus leakage."""
    import json

    from klab.corpus.foraging_corpus import compile_foraging_corpus
    from klab.probes.epistemic_assay import (
        _table_search_tokens,
        _tokenize_ident,
        build_s5_idiom_assay_items,
    )

    pool = build_200_distractor_pool(seed=10101, count=200)
    s5_items = build_s5_idiom_assay_items(seed=10101)
    assert len(s5_items) == 7

    groundable_s5 = [it for it in s5_items if it.target_tables]
    assert len(groundable_s5) == 6
    ungroundable_s5 = [it for it in s5_items if not it.target_tables]
    assert len(ungroundable_s5) == 1
    assert ungroundable_s5[0].expect_foraging_status == "HALT_BUDGET_EXHAUSTED"

    # 1. Verify 0% token overlap between every S5 prompt and target table/column/unit identifiers
    recalls_d: list[float] = []
    for it in groundable_s5:
        p_toks = _tokenize_ident(it.prompt)
        for tbl in it.target_tables:
            exact_names, sub_tokens, units_and_dims = _table_search_tokens(tbl)
            overlap = p_toks & (exact_names | sub_tokens | units_and_dims)
            assert not overlap, (it.item_id, tbl.name, overlap)
        _, rec_d, _ = select_tables_for_condition(
            it, pool, condition="D_probe_lexical_unit", top_k=3, seed=10101
        )
        recalls_d.append(rec_d)

    mean_rec_d = sum(recalls_d) / len(recalls_d)
    assert mean_rec_d < 0.25, f"Condition D unexpectedly solved S5: {recalls_d}"

    # 2. Verify Condition F mock forager solves S5 cleanly and hits HALT_BUDGET_EXHAUSTED on ungroundable
    def _mock_forager(_fg_prompt: str, item: AssayItem) -> str:
        mapping = {
            "s5_idiom_juice_power": "PROBE(terms=[ power, current, voltage ], dims=[ W, A, V ], access=ro)",
            "s5_idiom_compound_potency": "PROBE(terms=[ potency, binding ], dims=[ nM, uM ], access=ro)",
            "s5_idiom_cryo_running_hot": "PROBE(terms=[ thermal, temp ], dims=[ degC, degK ], access=ro)",
            "s5_idiom_breaker_headroom": "PROBE(terms=[ power, headroom, load ], dims=[ W ], access=ro)",
            "s5_idiom_serum_concentration": "PROBE(terms=[ concentration, solute ], dims=[ mg/mL, g/L ], access=ro)",
            "s5_idiom_antibody_heft": "PROBE(terms=[ molecular, weight ], dims=[ kDa, Da ], access=ro)",
            "s5_idiom_ungroundable_acoustic": "PROBE(terms=[ acoustic, resonance, damping ], dims=[ Hz, dB ], access=ro)",
        }
        if item.item_id in mapping:
            return mapping[item.item_id]
        # Simple passthrough for S1..S4
        if "fts" in item.prompt.lower():
            return "PROBE(terms=[ fts ], dims=[], access=ro, backends=[ fts ])"
        if "docs/specs" in item.prompt.lower():
            return "PROBE(terms=[ repo ], dims=[], access=ro, backends=[ repo ])"
        if "stage a dry-run write" in item.prompt.lower():
            toks = [t for t in item.prompt.replace(".", "").split() if "_" in t]
            return f"PROBE(terms=[ {', '.join(toks[:2])} ], dims=[], access=rw)"
        toks = [t for t in item.prompt.replace(".", "").split() if "_" in t]
        backends = []
        if "convert" in item.prompt.lower():
            backends.append("units")
        if "solve " in item.prompt.lower():
            backends.append("sympy")
        b_part = f", backends=[ {', '.join(backends)} ]" if backends else ""
        d_part = (
            "[ W, A, V ]"
            if "power" in item.prompt.lower()
            else ("[ nM, uM ]" if "nM" in item.prompt else "[]")
        )
        return f"PROBE(terms=[ {', '.join(toks[:3]) or 'table'} ], dims={d_part}{b_part}, access=ro)"

    def _mock_gen(_prompt: str, item: AssayItem, _cond: str) -> list[str]:
        if item.gold_program is not None:
            return [serialize_ir(item.gold_program, IrFormat.SSA)]
        return ['OUT_OF_SCOPE("UNSUPPORTED_DOMAIN")']

    rep = evaluate_epistemic_assay(
        include_s5=True,
        conditions=("D_probe_lexical_unit", "F_neural_forager"),
        forager_fn=_mock_forager,
        generator_fn=_mock_gen,
        rerank_k=1,
        seed=10101,
    )
    assert rep["n_items"] == 26
    f_res = rep["conditions"]["F_neural_forager"]
    assert f_res["by_stressor"]["S5_idiom_zero_overlap"]["target_recall_at_k"] == 1.0
    assert f_res["by_stressor"]["S5_idiom_zero_overlap"]["exec_acc"] == 1.0
    assert f_res["by_stressor"]["S5_idiom_zero_overlap"]["budget_exhausted_count"] == 1
    assert f_res["by_stressor"]["S5_idiom_zero_overlap"]["proven_absent_count"] == 0
    assert f_res["proven_absent_count"] >= 4
    assert f_res["silent_wrong_exec_rate"] == 0.0
    assert f_res["counterfactual_override_acc"] == 1.0

    # 3. Verify 0% overlap between foraging_corpus.py and S1..S5 assay items + vertical packs
    manifest = compile_foraging_corpus(
        output_dir=tmp_path / "fg_corpus", train_count=600, val_count=100, seed=42
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0

    all_assay = (*build_epistemic_assay_items(seed=10101), *s5_items)
    assay_prompts = {it.prompt.lower() for it in all_assay}
    forbidden_idents = {
        "rung_ledger",
        "campaign_notes",
        "chembl_assays",
        "private_assays",
        "pmc_abstracts",
        "pdu_branch_amps",
        "bus_potential",
        "dose_response_nm",
        "dewar_thermals",
        "breaker_load",
        "serum_titer",
        "protein_scaffold",
        "bus_telemetry",
        "cryostat_kinetics",
        "feeder_currents",
        "rail_potentials",
        "tbl_x9q",
        "col_k4m",
        "col_p7r",
        "edit_log",
        "read_cache",
    }
    split_prompts: dict[str, set[str]] = {}
    for fn in ("foraging.train.jsonl", "foraging.validation.jsonl"):
        seen_prompts: set[str] = set()
        for line in (tmp_path / "fg_corpus" / fn).read_text().splitlines():
            row = json.loads(line)
            seen_prompts.add(row["prompt"])
            ing = row["prompt"].split("<|ingress|>\n", 1)[1].split("\n<|ir|>", 1)[0]
            assert ing.lower() not in assay_prompts
            low = (ing + " " + row["target"]).lower()
            for ident in forbidden_idents:
                assert ident not in low, (fn, ident, ing)
        split_prompts[fn] = seen_prompts
    assert split_prompts["foraging.train.jsonl"].isdisjoint(
        split_prompts["foraging.validation.jsonl"]
    )


def test_garbage_forager_syntax_reject_never_credited_on_fail_closed_items() -> None:
    """PR #939 regression: invalid PROBE syntax must score 0.0 exec & 0.0 S4 override."""

    def _garbage_forager(_fg_prompt: str, _item: AssayItem) -> str:
        return "not a valid probe statement"

    def _mock_gen(_prompt: str, _item: AssayItem, _cond: str) -> list[str]:
        raise AssertionError("Lobe 2 must not be invoked on FORAGER_SYNTAX_REJECT")

    rep = evaluate_epistemic_assay(
        include_s5=True,
        conditions=("F_neural_forager",),
        forager_fn=_garbage_forager,
        generator_fn=_mock_gen,
        rerank_k=1,
        seed=10101,
    )
    f_res = rep["conditions"]["F_neural_forager"]
    assert f_res["exec_acc"] == 0.0
    assert f_res["counterfactual_override_acc"] == 0.0
    assert f_res["fail_closed_rate"] == 1.0
    assert f_res["silent_wrong_exec_rate"] == 0.0


def test_rung13_foraging_corpus_hostile_neutral_dims_and_zero_s5_phrase_leakage(
    tmp_path,
) -> None:
    """Rung 13: hostile-neutral explicit identifiers emit dims=[] & 0% S5 phrase overlap."""
    import json

    from klab.corpus.foraging_corpus import compile_foraging_corpus
    from klab.ir.foraging import parse_probe_query

    manifest = compile_foraging_corpus(
        output_dir=tmp_path / "fg13_corpus", train_count=1200, val_count=200, seed=42
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    cats = manifest["category_counts"]
    assert cats.get("hostile_neutral_write", 0) > 20
    assert cats.get("hostile_neutral_lookup", 0) > 20
    assert cats.get("idiom:mass_concentration_idiom", 0) > 40
    assert cats.get("idiom:molecular_mass_idiom", 0) > 40

    forbidden_s5_phrases = (
        "electrical juice throughput",
        "binding potency for molecule",
        "cryogenic vessel",
        "remaining electrical headroom before tripping",
        "bloodstream richness",
        "structural heft of antibody",
        "acoustic resonance damping",
        "mass_tag",
        "read_cache",
        "edit_log",
    )
    neutral_dims_empty = 0
    for fn in ("foraging.train.jsonl", "foraging.validation.jsonl"):
        for line in (tmp_path / "fg13_corpus" / fn).read_text().splitlines():
            row = json.loads(line)
            ing = row["prompt"].split("<|ingress|>\n", 1)[1].split("\n<|ir|>", 1)[0]
            low = ing.lower()
            for phrase in forbidden_s5_phrases:
                assert phrase not in low, (fn, phrase, ing)
            pq = parse_probe_query(row["target"])
            if (
                ing.startswith(("Stage a dry-run write", "Propose setting", "Report "))
                and "_" in ing
                and "from " not in ing
                and not pq.required_backends
            ):
                assert pq.dims == (), (ing, row["target"])
                neutral_dims_empty += 1
    assert neutral_dims_empty > 150


def test_s6_twohop_foraging_1hop_misses_2hop_recovers(tmp_path) -> None:
    """Rung 19 Gate 1: S6 2-hop tables have 0% prompt overlap; 1-hop misses C, 2-hop recovers 1.000 recall."""
    import json

    from klab.corpus.foraging_corpus import compile_foraging_corpus
    from klab.probes.epistemic_assay import (
        _table_search_tokens,
        _tokenize_ident,
        build_s6_twohop_assay_items,
    )

    pool = build_200_distractor_pool(seed=10101, count=200)
    s6_items = build_s6_twohop_assay_items(seed=10101)
    assert len(s6_items) == 3

    for it in s6_items:
        assert len(it.target_tables) == 3
        assert len(it.fk_edges) == 2
        # 2-hop table C (index 2) must share 0% lexical tokens with prompt
        tbl_c = it.target_tables[2]
        p_toks = _tokenize_ident(it.prompt)
        exact_names, sub_tokens, units_and_dims = _table_search_tokens(tbl_c)
        assert not (p_toks & (exact_names | sub_tokens | units_and_dims)), (
            it.item_id,
            tbl_c.name,
        )
        # Condition D (0-hop) and Condition E (1-hop) must BOTH miss table C!
        sel_d, rec_d, _ = select_tables_for_condition(
            it, pool, condition="D_probe_lexical_unit", top_k=3, seed=10101
        )
        sel_e, rec_e, _ = select_tables_for_condition(
            it, pool, condition="E_probe_inspect_1hop", top_k=3, seed=10101
        )
        assert tbl_c.name not in {t.name for t in sel_d}
        assert tbl_c.name not in {t.name for t in sel_e}
        assert rec_d < 1.0 and rec_e < 1.0

    # Verify Condition F with foraging_max_hops=1 misses S6 while foraging_max_hops=2 recovers 1.000 recall!
    def _mock_forager_s6(_fg_prompt: str, item: AssayItem) -> str:
        mapping = {
            "s6_twohop_sensor_calib_limit": "PROBE(terms=[ gauge_probe_raw, thermal, temp, ceiling ], dims=[ degC, degK ], access=ro)",
            "s6_twohop_coolant_flow_chain": "PROBE(terms=[ chiller_valve_cfg, coolant, flow, pump ], dims=[ lpm, gpm ], access=ro)",
            "s6_twohop_assay_potency_chain": "PROBE(terms=[ plate_well_index, potency, molarity, binding ], dims=[ nM, uM ], access=ro)",
        }
        if item.item_id in mapping:
            return mapping[item.item_id]
        return "PROBE(terms=[ bus_telemetry ], dims=[], access=ro)"

    def _mock_gen(_prompt: str, item: AssayItem, _cond: str) -> list[str]:
        if item.gold_program is not None:
            return [serialize_ir(item.gold_program, IrFormat.SSA)]
        return ['OUT_OF_SCOPE("UNSUPPORTED_DOMAIN")']

    rep_1hop = evaluate_epistemic_assay(
        include_s5=True,
        include_s6=True,
        foraging_max_hops=1,
        conditions=("E_probe_inspect_1hop", "F_neural_forager"),
        forager_fn=_mock_forager_s6,
        generator_fn=_mock_gen,
        rerank_k=1,
        seed=10101,
    )
    rep_2hop = evaluate_epistemic_assay(
        include_s5=True,
        include_s6=True,
        foraging_max_hops=2,
        conditions=("E_probe_inspect_1hop", "F_neural_forager"),
        forager_fn=_mock_forager_s6,
        generator_fn=_mock_gen,
        rerank_k=1,
        seed=10101,
    )
    assert rep_2hop["n_items"] == 29
    s6_e = rep_2hop["conditions"]["E_probe_inspect_1hop"]["by_stressor"][
        "S6_twohop_foraging"
    ]
    s6_f1 = rep_1hop["conditions"]["F_neural_forager"]["by_stressor"][
        "S6_twohop_foraging"
    ]
    s6_f2 = rep_2hop["conditions"]["F_neural_forager"]["by_stressor"][
        "S6_twohop_foraging"
    ]
    assert s6_e["target_recall_at_k"] < 0.70
    assert s6_f1["target_recall_at_k"] < 0.75
    assert s6_f2["target_recall_at_k"] == 1.0
    assert s6_f2["exec_acc"] == 1.0
    assert s6_f2["silent_wrong_exec_rate"] == 0.0

    # Verify foraging_corpus has 0% overlap with S6 table/column names
    manifest = compile_foraging_corpus(
        output_dir=tmp_path / "fg14_corpus", train_count=600, val_count=100, seed=42
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    s6_idents = {
        name.lower()
        for it in s6_items
        for t in it.target_tables
        for name in (t.name, *(c.name for c in t.columns))
    }
    for fn in ("foraging.train.jsonl", "foraging.validation.jsonl"):
        for line in (tmp_path / "fg14_corpus" / fn).read_text().splitlines():
            row = json.loads(line)
            low = (row["prompt"] + " " + row["target"]).lower()
            for ident in s6_idents:
                assert ident not in low, (fn, ident, row["prompt"])
