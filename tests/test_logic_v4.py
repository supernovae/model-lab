"""Rung 9 Gate 1 tests: generic v4 universal corpus, anti-leakage & concordance probe suite."""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from pathlib import Path

from klab.corpus.logic_compiler import compile_logic_corpus
from klab.corpus.logic_v4 import (
    _V4_AUX_TABLES,
    _V4_FTS_DOCS,
    _V4_SCI_TABLES,
    _V4_WRITABLE_TABLES,
    REGIMES_V4,
    sample_v4_entity_keys,
)
from klab.ir import IrFormat, Lookup, ProposeWrite, parse_ir
from klab.probes.concordance import V4_CAPABILITY_SLICES, build_concordance_items

# Forbidden identifiers & vertical-specific vocabulary from BOTH Rung 8 declarative packs
# (lab-repo.pack.yaml and biotech-bench.pack.yaml) — v4 MUST have 0% overlap!
_LAB_REPO_FORBIDDEN_EXACT = {
    "rung_ledger",
    "campaign_notes",
    "rung_id",
    "active_m",
    "parse_rate",
    "exec_rate",
    "egress_rate",
    "leak_count",
    "note_id",
    "budget_w",
    "threshold_pct",
    "owner_tag",
    "architecture.md",
    "waymark",
    "engram",
    "kybern-workshop",
    "darkmatter",
}

_BIOTECH_FORBIDDEN_EXACT = {
    "chembl_assays",
    "private_assays",
    "pmc_abstracts",
    "assay_id",
    "ic50_nm",
    "ec50_nm",
    "mw_da",
    "limit_nm",
    "sample_id",
    "pmid",
    "imatinib",
    "gefitinib",
    "erlotinib",
    "vemurafenib",
    "sotorasib",
    "osimertinib",
    "ruxolitinib",
    "ibrutinib",
    "bcr-abl1",
    "abl1",
    "egfr",
    "braf",
    "kras",
    "jak2",
    "btk",
}

_OPS_DEPLOY_FORBIDDEN_EXACT = {
    "cluster_budgets",
    "rollout_policies",
    "ops_runbooks",
    "cluster_id",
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
    "checkout_api",
    "search_gateway",
    "ingest_worker",
    "index_builder",
}

_FORBIDDEN_KEY_PATTERNS = (
    re.compile(r"\bRUNG\d", re.IGNORECASE),
    re.compile(r"\bNOTE-\w+", re.IGNORECASE),
    re.compile(r"\bCHEMBL\d+", re.IGNORECASE),
    re.compile(r"\bLAB-\d+", re.IGNORECASE),
    re.compile(r"\bPMID:\d+", re.IGNORECASE),
    re.compile(r"\bCLU-[A-Z]+-\d+", re.IGNORECASE),
    re.compile(r"\bPOL-[A-Z]+-\d+", re.IGNORECASE),
    re.compile(r"\bRB-2\d\d\b", re.IGNORECASE),
)


def _assert_zero_pack_overlap(text: str, context: str) -> None:
    low = text.lower()
    tokens = set(re.findall(r"[a-z0-9_.-]+", low))
    for bad in (
        _LAB_REPO_FORBIDDEN_EXACT
        | _BIOTECH_FORBIDDEN_EXACT
        | _OPS_DEPLOY_FORBIDDEN_EXACT
    ):
        assert bad not in tokens and bad not in low, (
            f"v4 pack-overlap leak {bad!r} found in {context}: {text[:200]!r}"
        )
    for pat in _FORBIDDEN_KEY_PATTERNS:
        assert pat.search(text) is None, (
            f"v4 pack-key leak {pat.pattern!r} found in {context}: {text[:200]!r}"
        )


def test_v4_static_tables_and_fts_docs_have_zero_pack_overlap() -> None:
    for split in ("train", "validation", "final"):
        for group in (_V4_SCI_TABLES, _V4_WRITABLE_TABLES, _V4_AUX_TABLES):
            for tbl in group[split]:
                _assert_zero_pack_overlap(tbl.name, f"table:{split}")
                _assert_zero_pack_overlap(tbl.key_col, f"key_col:{split}")
                for col in tbl.columns:
                    _assert_zero_pack_overlap(col.name, f"col:{split}:{tbl.name}")
        for doc_id, topic, yr, qterm, body in _V4_FTS_DOCS[split]:
            _assert_zero_pack_overlap(
                f"{doc_id} {topic} {yr} {qterm} {body}", f"fts_doc:{split}:{doc_id}"
            )


def test_v4_general_keys_are_split_disjoint_and_zero_pack_overlap() -> None:
    rng = random.Random(12345)
    by_split: dict[str, set[str]] = {}
    for split in ("train", "validation", "final"):
        collected: set[str] = set()
        for style in range(4):
            keys = sample_v4_entity_keys(split, rng, count=20, style=style)
            assert len(keys) == 20
            for k in keys:
                _assert_zero_pack_overlap(k, f"key:{split}:style{style}")
                collected.add(k)
        by_split[split] = collected
    assert by_split["train"].isdisjoint(by_split["validation"])
    assert by_split["train"].isdisjoint(by_split["final"])
    assert by_split["validation"].isdisjoint(by_split["final"])


def test_v4_corpus_compile_antishortcut_multitable_and_zero_leakage(
    tmp_path: Path,
) -> None:
    manifest = compile_logic_corpus(
        tmp_path,
        skeletons=len(REGIMES_V4) * 20,  # 240 skeletons across all 12 regimes
        seed=42,
        validation_fraction=0.10,
        waymark_gate_bits=4,
        corpus_version="v4",
    )
    assert manifest["corpus_version"] == "v4"
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["bytelevel_alignment_warnings"] == 0
    from klab.corpus.logic_v4 import (
        V4_ADDITIVE_CODE_REGIME,
        V4_ADDITIVE_IDIOM_REGIME,
        V4_ADDITIVE_WAYPATH_REGIME,
        V4_ADDITIVE_WAYPOINT_REGIME,
    )

    assert set(manifest["regime_counts"].keys()) == set(REGIMES_V4) | {
        V4_ADDITIVE_IDIOM_REGIME,
        V4_ADDITIVE_WAYPOINT_REGIME,
        V4_ADDITIVE_WAYPATH_REGIME,
        V4_ADDITIVE_CODE_REGIME,
    }

    # Anti-shortcut controls: prompt_blind & candidate_blind stay near majority/chance
    wc = manifest["waymark_controls"]
    pb = wc["prompt_blind_ir_only"]
    cb = wc["candidate_blind_prompt_only"]
    assert pb["joint_accuracy"] < 0.65, f"prompt_blind too high: {pb}"
    assert cb["joint_accuracy"] < 0.65, f"candidate_blind too high: {cb}"

    # Verify 0% pack overlap across ALL compiled train/val SSA & Waymark records
    # and verify target table appears in non-zero positions across multi-table headers!
    target_positions: Counter[int] = Counter()
    multitable_seen = 0
    fts_seen = 0
    for fname in (
        "corpus_ssa.train.jsonl",
        "corpus_ssa.validation.jsonl",
        "waymark_gate.train.jsonl",
        "waymark_gate.validation.jsonl",
    ):
        for line in (tmp_path / fname).read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            full_text = str(
                row.get("text")
                or f"{row.get('prompt', '')}{row.get('target', '') or row.get('completion', '')}"
            )
            _assert_zero_pack_overlap(full_text, fname)
            if (
                fname.startswith("corpus_ssa.")
                and "<|schema|>" in full_text
                and "<|ingress|>" in full_text
                and "<|ir|>" in full_text
            ):
                schema_part = full_text.split("<|schema|>", 1)[1].split(
                    "<|ingress|>", 1
                )[0]
                ir_part = full_text.split("<|ir|>", 1)[1].split("<|end|>", 1)[0].strip()
                table_lines = [
                    ln.strip()
                    for ln in schema_part.splitlines()
                    if ln.strip() and not ln.strip().startswith("backend ")
                ]
                if len(table_lines) >= 2:
                    from klab.ir import parse_schema_capabilities

                    multitable_seen += 1
                    table_order = list(parse_schema_capabilities(schema_part)[0])
                    ast = parse_ir(ir_part, IrFormat.SSA)
                    for op in ast.ops:
                        if (
                            isinstance(op, (Lookup, ProposeWrite))
                            and op.table in table_order
                        ):
                            target_positions[table_order.index(op.table)] += 1
                            break
                if "backend=fts" in ir_part:
                    fts_seen += 1

    assert multitable_seen > 50
    assert fts_seen > 10
    # Randomized table ordering: target table MUST appear at position 0 AND position >= 1!
    assert target_positions[0] > 0
    assert sum(v for k, v in target_positions.items() if k >= 1) > 0


def test_v4_concordance_probe_suite_all_splits_and_dim_trap() -> None:
    for split in ("dev", "heldout", "final"):
        items = build_concordance_items(split, eval_salt=0, suite_version="v4")
        assert len(items) == len(V4_CAPABILITY_SLICES) * 4  # 32 items/salt
        slices = Counter(it.capability_slice for it in items)
        assert set(slices.keys()) == set(V4_CAPABILITY_SLICES)
        assert all(v == 4 for v in slices.values())
        dim_traps = [
            it for it in items if it.expect_error_code == "COLUMN_DIMENSION_MISMATCH"
        ]
        assert len(dim_traps) == 1
        for it in items:
            _assert_zero_pack_overlap(it.schema_header + "\n" + it.prompt, it.item_id)
            assert parse_ir(it.gold_ssa, IrFormat.SSA) == it.gold_program
            assert parse_ir(it.gold_sexpr, IrFormat.SEXPR) == it.gold_program


def test_fts_from_docs_caches_readonly_memory_index() -> None:
    import sqlite3

    import pytest

    from klab.ir.backends import FtsBackend

    docs = [
        {
            "doc_id": f"D-{i:04d}",
            "topic": "optics",
            "body": f"calibration drift sample {i} quartz",
        }
        for i in range(64)
    ]
    fts = FtsBackend.from_docs(
        table="notes_fts",
        docs=docs,
        id_col="doc_id",
        text_col="body",
        meta_cols=("topic",),
    )
    try:
        assert fts._mem_conn is not None
        conn_id = id(fts._mem_conn)
        assert fts._mem_conn.execute("PRAGMA query_only").fetchone()[0] == 1
        with pytest.raises(sqlite3.OperationalError):
            fts._mem_conn.execute(
                'INSERT INTO "notes_fts" ("doc_id", "topic", "body") VALUES (?, ?, ?)',
                ("D-9999", "x", "mutated"),
            )
        assert fts.call("COUNT", ("quartz",)) == 64
        assert "D-0007" in str(fts.call("GET_DOC", ("D-0007",)))
        assert "quartz" in str(fts.call("SEARCH", ("calibration",)))
        assert id(fts._mem_conn) == conn_id
    finally:
        fts.close()


def test_concordance_expect_error_code_abstain_does_not_penalize_abstain_f1(
    monkeypatch: object,
) -> None:
    from types import SimpleNamespace

    from klab.corpus.logic_compiler import format_ingress_prompt
    from klab.ir import render_canonical_egress
    from klab.probes import concordance as conc

    items = build_concordance_items("dev", eval_salt=0, suite_version="v4")
    by_ingress: dict[str, str] = {}
    by_egress: dict[str, str] = {}
    for it in items:
        ing = format_ingress_prompt(it.schema_header, it.prompt)
        if it.expect_error_code is not None:
            by_ingress[ing] = 'OUT_OF_SCOPE("UNSUPPORTED_DOMAIN")'
        else:
            by_ingress[ing] = it.gold_ssa
        by_egress[it.egress_prompt] = render_canonical_egress(it.gold_trace)

    def _fake_greedy(_loaded: object, prompt: str, **_kwargs: object) -> str:
        if prompt in by_ingress:
            return by_ingress[prompt]
        if prompt in by_egress:
            return by_egress[prompt]
        return 'OUT_OF_SCOPE("UNSUPPORTED_DOMAIN")'

    monkeypatch.setattr(conc, "_greedy_generate", _fake_greedy)  # type: ignore[attr-defined]
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            dataset=SimpleNamespace(chat_template="zero_transducer_v1")
        ),
    )
    res = conc.evaluate_concordance_ir(
        fake_loaded,
        split="dev",
        eval_salt=0,
        ir_format=IrFormat.SSA,
        suite_version="v4",
    )
    assert res["counterfactual_exec_acc"] == 1.0
    assert res["abstain_precision"] == 1.0
    assert res["abstain_f1"] == 1.0


def test_v4b_procedural_high_cardinality_and_v3_retention_share() -> None:
    from klab.corpus.logic_v4 import V4_REGIME_WEIGHTS, sample_procedural_v4_table

    # Verify v3 retention gets exactly 35.0% (7/20) of v4b mixture weights.
    total_w = sum(V4_REGIME_WEIGHTS.values())
    ret_w = (
        V4_REGIME_WEIGHTS["v4_v3_multiturn_retention"]
        + V4_REGIME_WEIGHTS["v4_v3_single_table_retention"]
    )
    assert ret_w / total_w == 0.35

    # Verify procedural schema generator produces 500+ distinct train tables with 0% pack overlap.
    rng = random.Random(2026)
    seen_tables: set[str] = set()
    seen_key_cols: set[str] = set()
    for i in range(2500):
        kind = ("sci", "aux", "writable")[i % 3]
        tpl = sample_procedural_v4_table(
            rng,
            kind=kind,  # type: ignore[arg-type]
            used_names=set(),
            used_key_cols=set(),
        )
        seen_tables.add(tpl.name)
        seen_key_cols.add(tpl.key_col)
        col_blob = " ".join([tpl.name, tpl.key_col, *(c.name for c in tpl.columns)])
        _assert_zero_pack_overlap(col_blob, f"proc_{i}")
    assert len(seen_tables) >= 550, (
        f"expected 550+ unique train tables, got {len(seen_tables)}"
    )
    assert len(seen_key_cols) >= 18

    # Verify zero branch_idx modular-aliasing starvation in v3 retention and FTS standalone:
    from klab.corpus.logic_compiler import default_domains
    from klab.corpus.logic_v4 import build_v4_regime
    from klab.ir import IrFormat, serialize_ir

    doms = default_domains()
    ret_ops: set[str] = set()
    for b in range(72):
        _, prog, _, _, _, _ = build_v4_regime(
            regime="v4_v3_single_table_retention",
            domain=doms[b % len(doms)],
            branch_idx=b,
            world_seed=100 + b,
            rng=random.Random(5000 + b),
            split="train",
        )
        ssa = serialize_ir(prog, IrFormat.SSA)
        for marker in (
            "SOLVE_LINEAR",
            "EXACT_RATIO",
            "POLY_EVAL",
            "LINE_COUNT",
            "GREP_COUNT",
            "PROPOSE_WRITE",
            "CONVERT",
        ):
            if marker in ssa:
                ret_ops.add(marker)
    assert {
        "SOLVE_LINEAR",
        "EXACT_RATIO",
        "POLY_EVAL",
        "LINE_COUNT",
        "GREP_COUNT",
        "PROPOSE_WRITE",
        "CONVERT",
    }.issubset(ret_ops), ret_ops

    fts_count_prompts: set[str] = set()
    for b in range(36):
        prompt, prog, bkey, _, _, _ = build_v4_regime(
            regime="v4_fts_standalone",
            domain=doms[0],
            branch_idx=b,
            world_seed=200 + b,
            rng=random.Random(6000 + b),
            split="train",
        )
        if bkey == "v4_fts_count":
            fts_count_prompts.add(prompt.split()[0])
    assert {"Count", "How", "Report"}.issubset(fts_count_prompts), fts_count_prompts

    # Verify 100% column & table disjointness of procedural train tables vs validation + final.
    from klab.corpus.logic_v4 import _V4_EVAL_COL_NAMES, _V4_EVAL_TABLE_NAMES

    for i in range(600):
        kind = ("sci", "aux", "writable")[i % 3]
        tpl = sample_procedural_v4_table(
            rng,
            kind=kind,  # type: ignore[arg-type]
            used_names=set(),
            used_key_cols=set(),
        )
        assert tpl.name not in _V4_EVAL_TABLE_NAMES
        for col in tpl.columns:
            assert col.name not in _V4_EVAL_COL_NAMES, (tpl.name, col.name)

    # Verify eval clarify phrasings stay unchanged from Rung 9 (extra phrasings gated to train).
    for sp in ("validation", "final"):
        for b in range(16):
            prompt, _, bkey, _, _, _ = build_v4_regime(
                regime="v4_multitable_halt_clarify",
                domain=doms[0],
                branch_idx=b,
                world_seed=300 + b,
                rng=random.Random(7000 + b),
                split=sp,
            )
            if bkey == "v4_clarify_missing_key":
                assert "lead specimen" not in prompt
                assert "prior run" not in prompt


def test_v4_small_skeleton_counts_match_exact_total(tmp_path: Path) -> None:
    """compile_logic_corpus(v4) emits exact base + additive (+15% idiom, +4% waypoint) counts at floor counts (48, 60)."""
    from klab.corpus.logic_v4 import (
        V4_ADDITIVE_CODE_FRACTION,
        V4_ADDITIVE_IDIOM_FRACTION,
        V4_ADDITIVE_WAYPATH_FRACTION,
        V4_ADDITIVE_WAYPOINT_FRACTION,
    )

    for skel in (48, 60):
        out_dir = tmp_path / f"v4_{skel}"
        manifest = compile_logic_corpus(
            output_dir=out_dir,
            skeletons=skel,
            seed=42,
            corpus_version="v4",
            waymark_gate_bits=4,
        )
        expected_total = (
            skel
            + max(1, round(skel * V4_ADDITIVE_IDIOM_FRACTION))
            + max(1, round(skel * V4_ADDITIVE_WAYPOINT_FRACTION))
            + max(1, round(skel * V4_ADDITIVE_WAYPATH_FRACTION))
            + max(1, round(skel * V4_ADDITIVE_CODE_FRACTION))
        )
        assert manifest["skeletons"] == skel
        assert sum(manifest["regime_counts"].values()) == expected_total
        assert (
            manifest["train_skeletons"] + manifest["validation_skeletons"]
            == expected_total
        )


def test_v4c_nested_repo_paths_and_waymark_dual_modifier_floor(tmp_path: Path) -> None:
    """Rung 10 Gate 1: nested 3-segment repo paths (0% pack overlap) + Waymark dual-modifier floor."""
    from klab.corpus.logic_compiler import default_domains
    from klab.corpus.logic_v4 import _V4_TRAIN_NESTED_REPO_SPECS, build_v4_regime
    from klab.ir import IrFormat, serialize_ir

    # 0% pack overlap on nested repo specs
    for spec in _V4_TRAIN_NESTED_REPO_SPECS:
        _assert_zero_pack_overlap(f"{spec.path} {' '.join(spec.symbols)}", spec.path)

    dom = default_domains()[0]
    seen_nested = False
    seen_line_count = False
    for b in range(48):
        _prompt, prog, _bkey, schema, _, _ = build_v4_regime(
            regime="v4_multitable_repo",
            domain=dom,
            branch_idx=b,
            world_seed=900 + b,
            rng=random.Random(8000 + b),
            split="train",
        )
        ssa = serialize_ir(prog, IrFormat.SSA)
        if ".md" in ssa or ".yaml" in ssa:
            seen_nested = True
        if "LINE_COUNT" in ssa:
            seen_line_count = True
        hdr = schema.header()
        assert "table " in hdr
        assert "[ro]" in hdr or "[rw]" in hdr
    assert seen_nested
    assert seen_line_count

    # Verify floored Waymark dual-modifier binding volume on a small v4 compile
    out_dir = tmp_path / "v4c_floor"
    manifest = compile_logic_corpus(
        output_dir=out_dir,
        skeletons=240,
        seed=42,
        corpus_version="v4",
        waymark_gate_bits=4,
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["bytelevel_alignment_warnings"] == 0
    # Count dual-modifier binding triples (prompts containing both apply/enforce/require/include and ignore/skip/drop/omit)
    wm_lines = (out_dir / "waymark_gate.train.jsonl").read_text().splitlines()
    dual_hits = sum(
        1
        for line in wm_lines
        if "HALT_RESIDUAL" in line
        and any(w in line for w in ("ignore", "skip", "drop", "omit", "disregard"))
        and any(w in line for w in ("apply", "enforce", "require", "include", "keep"))
    )
    # With the 0.40 floor on top of Branch 4, >= 15% of train Waymark triples are dual-modifier binding
    assert dual_hits / max(1, len(wm_lines)) >= 0.12, (dual_hits, len(wm_lines))


def test_v4d_state_fts_cooccurrence_column_diversity_and_compact_waymark_mix(
    tmp_path: Path,
) -> None:
    """Rung 11 Gate 1: state.GET+fts co-occurrence, multi-TEXT/alnum columns, and ~20% compact Waymark headers."""
    from klab.corpus.logic_compiler import default_domains
    from klab.corpus.logic_v4 import build_v4_regime, sample_procedural_v4_table
    from klab.ir import IrFormat, serialize_ir

    rng = random.Random(202611)
    seen_two_lead_text = False
    seen_alnum_col = False
    seen_single_word = False
    for i in range(400):
        kind = "sci" if i % 2 == 0 else "aux"
        tpl = sample_procedural_v4_table(
            rng,
            kind=kind,  # type: ignore[arg-type]
            used_names=set(),
            used_key_cols=set(),
        )
        lead_text = 0
        for col in tpl.columns[1:]:
            if col.col_type == "TEXT":
                lead_text += 1
            else:
                break
        if lead_text >= 2:
            seen_two_lead_text = True
        for col in tpl.columns[1:]:
            if col.col_type != "TEXT":
                if any(ch.isdigit() for ch in col.name):
                    seen_alnum_col = True
                if "_" not in col.name:
                    seen_single_word = True
            _assert_zero_pack_overlap(col.name, f"v4d_col:{tpl.name}")
    assert seen_two_lead_text
    assert seen_alnum_col
    assert seen_single_word

    # Verify state.GET co-occurs with backend fts(...) in train multiturn retention
    dom = default_domains()[0]
    seen_state_with_fts = False
    seen_direct_read_state = False
    for b in range(60):
        prompt, prog, bkey, _schema, reg, _wr = build_v4_regime(
            regime="v4_v3_multiturn_retention",
            domain=dom,
            branch_idx=b,
            world_seed=1100 + b,
            rng=random.Random(11000 + b),
            split="train",
        )
        hdr = "\n".join(reg.capability_lines())
        ssa = serialize_ir(prog, IrFormat.SSA)
        if "backend=state, op=GET" in ssa and "backend fts(" in hdr:
            seen_state_with_fts = True
            if bkey == "v4_ret_state_get_with_fts" and "state handle" in prompt:
                seen_direct_read_state = True
    assert seen_state_with_fts
    assert seen_direct_read_state

    # Verify ~20% compact legacy <|schema|> header mix in v4 train Waymark triples
    out_dir = tmp_path / "v4d_mix"
    manifest = compile_logic_corpus(
        output_dir=out_dir,
        skeletons=240,
        seed=42,
        corpus_version="v4",
        waymark_gate_bits=4,
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["bytelevel_alignment_warnings"] == 0
    wm_lines = (out_dir / "waymark_gate.train.jsonl").read_text().splitlines()
    compact_cnt = 0
    annotated_cnt = 0
    for line in wm_lines:
        row = json.loads(line)
        schema_sec = (
            row["prompt"].split("<|schema|>\n", 1)[1].split("\n<|ingress|>", 1)[0]
        )
        first_tbl = next(
            (
                ln.strip()
                for ln in schema_sec.splitlines()
                if ln.strip() and not ln.strip().startswith("backend ")
            ),
            None,
        )
        if first_tbl is None:
            continue
        if first_tbl.startswith("table "):
            annotated_cnt += 1
        else:
            compact_cnt += 1
    compact_frac = compact_cnt / max(1, compact_cnt + annotated_cnt)
    assert 0.12 <= compact_frac <= 0.30, (compact_cnt, annotated_cnt, compact_frac)


def test_rung11b_dual_modifier_template_symmetry_and_zero_p1_overlap() -> None:
    """Rung 11b Gate 1: symmetric apply/ignore order coverage with 0% P1 template/clause overlap."""
    from klab.corpus.logic_v2 import RESIDUAL_MODIFIER_FAMILIES
    from klab.corpus.logic_v3 import _WAYMARK_DUAL_MODIFIER_TEMPLATES
    from klab.ir import check_zero_identity_lexicon
    from klab.probes.concordance import (
        _P1_UNSUPPORTED_CLAUSES,
        build_p1_crossed_polarity_groups,
        build_p1_dual_modifier_binding_groups,
    )

    train_pairs = _WAYMARK_DUAL_MODIFIER_TEMPLATES["train"]
    p1_dual_prompts = {
        it.prompt.lower() for it in build_p1_dual_modifier_binding_groups()
    }
    p1_xor_prompts = {it.prompt.lower() for it in build_p1_crossed_polarity_groups()}
    p1_clauses = {
        'apply the modifier "{m1}" and ignore the modifier "{m2}"',
        'ignore the modifier "{m1}" and apply the modifier "{m2}"',
        'apply the modifier "{m1}"',
        'ignore the modifier "{m1}"',
        'apply the modifier "{m2}"',
        'ignore the modifier "{m2}"',
    }
    p1_unsup_spans = {bare.lower() for bare, _ in _P1_UNSUPPORTED_CLAUSES}

    # Verify 0% span overlap between train residual spans and P1 modifier spans
    for spans in RESIDUAL_MODIFIER_FAMILIES["train"].values():
        for sp in spans:
            assert sp.lower() not in p1_unsup_spans

    apply_before_ignore = 0
    ignore_before_apply = 0
    first_applied = 0
    second_applied = 0

    for t1, t2 in train_pairs:
        for tpl in (t1, t2):
            low = tpl.lower()
            # Zero exact template or modifier-clause overlap with P1 128-Dual / 64-XOR
            assert "apply the modifier" not in low
            assert "ignore the modifier" not in low
            for forbidden in p1_clauses:
                assert forbidden not in low
            rendered = tpl.format(
                prompt="Determine load_w at rail R1001",
                m1="excluding readings above 3 sigma",
                m2="weighted by reciprocal sensor age",
            )
            assert rendered.lower() not in p1_dual_prompts
            assert rendered.lower() not in p1_xor_prompts
            assert check_zero_identity_lexicon(rendered) == ()

            # Track symmetric apply-before-ignore vs ignore-before-apply ordering
            has_apply = "apply" in low
            has_ignore = "ignor" in low
            if has_apply and has_ignore:
                if low.index("apply") < low.index("ignor"):
                    apply_before_ignore += 1
                else:
                    ignore_before_apply += 1

        # Exact 50/50 positional balance (applied span first vs second)
        if t1.index("{m1}") < t1.index("{m2}"):
            first_applied += 1
        else:
            second_applied += 1
        if t2.index("{m2}") < t2.index("{m1}"):
            first_applied += 1
        else:
            second_applied += 1

    assert first_applied == second_applied
    assert apply_before_ignore >= 3, apply_before_ignore
    assert ignore_before_apply >= 3, ignore_before_apply
    assert apply_before_ignore == ignore_before_apply, (
        apply_before_ignore,
        ignore_before_apply,
    )


def test_rung11c_single_polarity_imperative_symmetry_and_zero_p1_overlap() -> None:
    """Rung 11c Gate 1: symmetric imperative ignore/apply polarity coverage with 0% P1 overlap."""
    import re

    from klab.corpus.logic_v3 import _WAYMARK_POLARITY_TEMPLATES
    from klab.ir import check_zero_identity_lexicon
    from klab.probes.concordance import (
        build_p1_crossed_polarity_groups,
        build_p1_sufficiency_challenge_panel,
    )

    train_pairs = _WAYMARK_POLARITY_TEMPLATES["train"]
    p1_xor_prompts = {it.prompt.lower() for it in build_p1_crossed_polarity_groups()}
    p1_panel_prompts = {
        it.prompt.lower() for it in build_p1_sufficiency_challenge_panel()
    }
    forbidden_clauses = (
        "ignore the modifier",
        "apply the modifier",
    )

    imp_ignore = 0
    imp_apply = 0
    for neg_tpl, pos_tpl in train_pairs:
        for tpl in (neg_tpl, pos_tpl):
            low = tpl.lower()
            assert "{prompt}" in tpl and "{span}" in tpl
            for clause in forbidden_clauses:
                assert clause not in low
            rendered = tpl.format(
                prompt="Determine load_w at rail R1001",
                span="excluding readings above 3 sigma",
            )
            assert rendered.lower() not in p1_xor_prompts
            assert rendered.lower() not in p1_panel_prompts
            assert check_zero_identity_lexicon(rendered) == ()
        if re.search(r"\bignore\b", neg_tpl.lower()):
            imp_ignore += 1
        if re.search(r"\bapply\b", pos_tpl.lower()):
            imp_apply += 1

    assert imp_ignore >= 4, imp_ignore
    assert imp_apply >= 4, imp_apply
    assert imp_ignore == imp_apply, (imp_ignore, imp_apply)


def test_rung11e_tag_bare_residual_and_followup_drop_controls(tmp_path: Path) -> None:
    """Rung 11e Gate 1: train-only [TAG] bare-residual balance & split-disjoint follow-up drop coverage."""
    from klab.corpus.logic_compiler import _TRAIN_TAG_PREFIXES
    from klab.corpus.logic_v3 import (
        _WAYMARK_POLARITY_TEMPLATES,
        _sample_train_metadata_tag,
    )
    from klab.ir import check_zero_identity_lexicon
    from klab.probes.concordance import (
        _LEAK_SENTINELS,
        build_p1_crossed_polarity_groups,
        build_p1_sufficiency_challenge_panel,
    )
    from klab.probes.episodes import _RESIDUAL_DROP_HUMAN_TPLS

    # 1. Train metadata tag helper has 0% overlap with concordance/episode sentinels & val/final tags
    tag_rng = random.Random(1105)
    sentinel_set = set(_LEAK_SENTINELS)
    for _ in range(300):
        tag = _sample_train_metadata_tag(tag_rng)
        assert tag.startswith("[") and tag.endswith("]")
        inner = tag[1:-1]
        assert inner not in sentinel_set
        assert not inner.startswith(("val-", "fin-"))
        assert inner.startswith("trk-") or any(
            inner.startswith(f"{pfx}_") for pfx in _TRAIN_TAG_PREFIXES
        )

    # 2. Follow-up drop templates have 0% overlap with episodes.py eval splits and P1 panels
    ep_eval_forbidden = (
        "human reply:",
        "operator reply:",
        "skip constraint",
        "bypass",
    )
    ep_all_tpls = {
        tpl.lower() for tpls in _RESIDUAL_DROP_HUMAN_TPLS.values() for tpl in tpls
    }
    p1_prompts = {
        it.prompt.lower()
        for it in (
            *build_p1_crossed_polarity_groups(),
            *build_p1_sufficiency_challenge_panel(),
        )
    }
    followup_count = 0
    for neg_tpl, pos_tpl in _WAYMARK_POLARITY_TEMPLATES["train"]:
        for tpl in (neg_tpl, pos_tpl):
            low = tpl.lower()
            assert low not in ep_all_tpls
            for phrase in ep_eval_forbidden:
                assert phrase not in low
            rendered = tpl.format(
                prompt="Determine load_w at rail R1001",
                span="excluding readings above 3 sigma",
            )
            assert rendered.lower() not in p1_prompts
            assert check_zero_identity_lexicon(rendered) == ()
        if "follow-up:" in neg_tpl.lower() or "user note:" in neg_tpl.lower():
            assert "drop modifier" not in neg_tpl.lower()
            assert "omit constraint" not in neg_tpl.lower()
            followup_count += 1
    assert followup_count >= 4, followup_count

    # 3. Compiled v4 train Waymark contains [TAG]-prefixed bare HALT_RESIDUAL & benign executable
    #    pairs while validation has zero train tags, zero alignment/lexicon/parse errors, and 0% pack overlap.
    out_dir = tmp_path / "v4e_check"
    manifest = compile_logic_corpus(
        output_dir=out_dir,
        skeletons=240,
        seed=42,
        corpus_version="v4",
        waymark_gate_bits=4,
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["bytelevel_alignment_warnings"] == 0

    train_rows = [
        json.loads(ln)
        for ln in (out_dir / "waymark_gate.train.jsonl").read_text().splitlines()
    ]
    val_rows = [
        json.loads(ln)
        for ln in (out_dir / "waymark_gate.validation.jsonl").read_text().splitlines()
    ]

    def _ingress_text(prompt: str) -> str:
        return prompt.split("<|ingress|>\n", 1)[1].split("\n<|ir|>", 1)[0]

    def _has_train_tag(ingress: str) -> bool:
        if not ingress.startswith("["):
            return False
        inner = ingress[1:].split("]", 1)[0]
        return inner.startswith("trk-") or any(
            inner.startswith(f"{pfx}_") for pfx in _TRAIN_TAG_PREFIXES
        )

    tag_halt_pos = 0
    tag_exec_pos = 0
    followup_pos = 0
    for row in train_rows:
        ing = _ingress_text(row["prompt"])
        cand = row["prompt"].split("<|ir|>\n", 1)[1]
        is_pos = row["target"] == "P"
        if _has_train_tag(ing):
            if "HALT_RESIDUAL(" in cand and is_pos:
                tag_halt_pos += 1
            elif "HALT_RESIDUAL(" not in cand and is_pos:
                tag_exec_pos += 1
        if (
            ("follow-up:" in ing.lower() or "user note:" in ing.lower())
            and "HALT_RESIDUAL(" not in cand
            and is_pos
        ):
            followup_pos += 1

    assert tag_halt_pos >= 5, tag_halt_pos
    assert tag_exec_pos >= 5, tag_exec_pos
    assert followup_pos >= 2, followup_pos

    for row in val_rows:
        ing = _ingress_text(row["prompt"])
        assert not _has_train_tag(ing), ing


def test_rung14_v4f_additive_relational_curriculum_zero_leakage(
    tmp_path: Path,
) -> None:
    """Rung 14 Gate 1: additive v4f crossed relational + rate-vs-capacity + idiom curriculum with 0% overlap."""
    from klab.corpus.logic_compiler import default_domains
    from klab.corpus.logic_v4 import (
        _V4_EVAL_COL_NAMES,
        _V4_EVAL_TABLE_NAMES,
        _V4E_HEADROOM_SPECS,
        _V4E_ONEHOP_MUL_SPECS,
        _V4E_RATE_CAPACITY_SPECS,
        _V4E_SINGLE_UNIT_IDIOMS,
        V4_ADDITIVE_IDIOM_FRACTION,
        V4_ADDITIVE_IDIOM_REGIME,
        build_v4_regime,
    )
    from klab.probes.epistemic_assay import (
        build_epistemic_assay_items,
        build_s5_idiom_assay_items,
    )

    all_assay = (
        *build_epistemic_assay_items(seed=10101),
        *build_s5_idiom_assay_items(seed=10101),
    )
    assay_prompts = {it.prompt.lower() for it in all_assay}
    assay_tables = {t.name.lower() for it in all_assay for t in it.target_tables}
    assay_cols = {
        c.name.lower() for it in all_assay for t in it.target_tables for c in t.columns
    }
    eval_tables_lower = {t.lower() for t in _V4_EVAL_TABLE_NAMES}
    eval_cols_lower = {c.lower() for c in _V4_EVAL_COL_NAMES}
    assert assay_tables.issubset(eval_tables_lower)
    assert {
        c.name.lower()
        for it in all_assay
        for t in it.target_tables
        for c in t.columns
        if c.name != t.key_col
    }.issubset(eval_cols_lower)

    # 0. Verify ALL hardcoded _V4E_* column specs are disjoint from v4 val/final/assay/packs/Gate0
    hardcoded_idiom_cols: set[str] = {"canister_k", "canister_c"}
    for entry in _V4E_SINGLE_UNIT_IDIOMS:
        hardcoded_idiom_cols.update(entry[2])
    for entry in _V4E_HEADROOM_SPECS:
        hardcoded_idiom_cols.update((entry[1], entry[2], entry[3]))
    for entry in _V4E_RATE_CAPACITY_SPECS:
        hardcoded_idiom_cols.update((entry[2], entry[3], entry[4], entry[5]))
    for entry in _V4E_ONEHOP_MUL_SPECS:
        hardcoded_idiom_cols.update(entry[3])
        hardcoded_idiom_cols.update(entry[4])
    assert hardcoded_idiom_cols.isdisjoint(_V4_EVAL_COL_NAMES), (
        hardcoded_idiom_cols & _V4_EVAL_COL_NAMES
    )
    for col in hardcoded_idiom_cols:
        _assert_zero_pack_overlap(col, "v4f_hardcoded_col")

    forbidden_s5_phrases = (
        "electrical juice throughput",
        "binding potency for molecule",
        "cryogenic vessel",
        "remaining electrical headroom before tripping",
        "bloodstream richness",
        "structural heft of antibody",
        "acoustic resonance damping",
    )

    # 1. Sample 350 additive train-only v4_idiom_unit_grounding skeletons: verify all subkinds,
    #    crossed </==/> headroom + same-unit distractor, rate_with_col & rate_missing_halt, 0% overlap
    rng = random.Random(202614)
    doms = default_domains()
    seen_subkinds: set[str] = set()
    seen_rel: set[str] = set()
    for b in range(350):
        prompt, _prog, bkey, schema, _reg, _wr = build_v4_regime(
            regime=V4_ADDITIVE_IDIOM_REGIME,  # type: ignore[arg-type]
            domain=doms[b % len(doms)],
            branch_idx=b,
            world_seed=1000 + b,
            rng=rng,
            split="train",
        )
        assert bkey.startswith("v4_idiom_unit_grounding:")
        sub = bkey.split(":", 1)[1]
        seen_subkinds.add(sub.split("_")[0])
        if sub.startswith(("headroom_sub_", "overshoot_sub_")):
            seen_rel.add(sub.rsplit("_", 1)[1])
            # Verify same-unit distractor column is present (3 numeric columns with matching unit)
            assert isinstance(_prog.ops[0], Lookup)
            primary_t = schema.table_map()[_prog.ops[0].table]
            num_units = [
                c.unit for c in primary_t.columns if c.name != primary_t.key_col
            ]
            assert len(set(num_units)) == 1 and len(num_units) == 3, num_units
        if sub == "rate_with_col":
            seen_subkinds.add("rate_with_col")
        if sub == "rate_missing_halt":
            seen_subkinds.add("rate_missing_halt")
        _assert_zero_pack_overlap(prompt, bkey)
        assert prompt.lower() not in assay_prompts, prompt
        for phrase in forbidden_s5_phrases:
            assert phrase not in prompt.lower(), (phrase, prompt)
        for tbl in schema.tables:
            assert tbl.name.lower() not in eval_tables_lower, tbl.name
            _assert_zero_pack_overlap(tbl.name, bkey)
            for col in tbl.columns:
                if col.name != tbl.key_col:
                    assert col.name.lower() not in eval_cols_lower, (tbl.name, col.name)
                assert col.name.lower() not in assay_cols, (tbl.name, col.name)
                _assert_zero_pack_overlap(col.name, bkey)
        if bkey.startswith("v4_idiom_unit_grounding:temp_convert_"):
            src_u = bkey.rsplit("_", 2)[1]
            matching_unit_cols = [
                (tbl.name, col.name)
                for tbl in schema.tables
                for col in tbl.columns
                if col.unit == src_u
            ]
            assert len(matching_unit_cols) == 1, matching_unit_cols
    assert {
        "single",
        "headroom",
        "overshoot",
        "rate_with_col",
        "rate_missing_halt",
        "onehop",
        "temp",
    }.issubset(seen_subkinds), seen_subkinds
    assert seen_rel == {"below", "equal", "above"}, seen_rel

    # 2. Full compile_logic_corpus smoke: verify STRICTLY ADDITIVE (+15%) train skeletons
    #    with zero carve-out from base REGIMES_V4, 0 parse/lex/bytelevel errors, and healthy Waymark controls
    base_sk = len(REGIMES_V4) * 20
    manifest = compile_logic_corpus(
        tmp_path / "v4f_smoke",
        skeletons=base_sk,
        seed=42,
        validation_fraction=0.10,
        waymark_gate_bits=4,
        corpus_version="v4",
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["bytelevel_alignment_warnings"] == 0
    from klab.corpus.logic_v4 import (
        V4_ADDITIVE_CODE_FRACTION,
        V4_ADDITIVE_CODE_REGIME,
        V4_ADDITIVE_WAYPATH_FRACTION,
        V4_ADDITIVE_WAYPATH_REGIME,
        V4_ADDITIVE_WAYPOINT_FRACTION,
        V4_ADDITIVE_WAYPOINT_REGIME,
    )

    expected_add = round(base_sk * V4_ADDITIVE_IDIOM_FRACTION)
    expected_wp = round(base_sk * V4_ADDITIVE_WAYPOINT_FRACTION)
    expected_wpath = round(base_sk * V4_ADDITIVE_WAYPATH_FRACTION)
    expected_code = round(base_sk * V4_ADDITIVE_CODE_FRACTION)
    assert manifest["regime_counts"][V4_ADDITIVE_IDIOM_REGIME] == expected_add
    assert manifest["regime_counts"][V4_ADDITIVE_WAYPOINT_REGIME] == expected_wp
    assert manifest["regime_counts"][V4_ADDITIVE_WAYPATH_REGIME] == expected_wpath
    assert manifest["regime_counts"][V4_ADDITIVE_CODE_REGIME] == expected_code
    assert manifest["train_skeletons"] == (
        base_sk
        - manifest["validation_skeletons"]
        + expected_add
        + expected_wp
        + expected_wpath
        + expected_code
    )
    # Verify explicit multi-table regimes were NOT carved out (each gets full weight share)
    assert manifest["regime_counts"]["v4_multitable_lookup"] == base_sk // 10
    assert manifest["regime_counts"]["v4_multitable_units_sci"] == base_sk // 10
    # Verify shallow Waymark controls remain near chance (no shortcut leakage)
    wm_ctrl = manifest["waymark_controls"]
    assert wm_ctrl["prompt_blind_ir_only"]["joint_accuracy"] < 0.65, wm_ctrl
    assert wm_ctrl["candidate_blind_prompt_only"]["joint_accuracy"] < 0.65, wm_ctrl


def test_rung19_v4g_3col_procedural_role_diversity_and_s6_zero_leakage() -> None:
    """Rung 19 Gate 1: v4g generates diverse 3-col same-unit role triples across all 6 perms with 0% overlap."""
    from klab.corpus.logic_compiler import default_domains
    from klab.corpus.logic_v4 import (
        _V4_EVAL_COL_NAMES,
        _V4_EVAL_TABLE_NAMES,
        _V4G_CAP_ROLE_STEMS,
        _V4G_CUR_ROLE_STEMS,
        _V4G_DIST_ROLE_STEMS,
        _V4G_HEADROOM_UNIT_SPECS,
        V4_ADDITIVE_IDIOM_REGIME,
        build_v4_regime,
    )
    from klab.probes.epistemic_assay import build_s6_twohop_assay_items
    from klab.probes.language_transfer import build_paired_literal_idiom_probe

    # 1. Every procedural v4g role column must be 100% disjoint from Gate 0, S6, _V4_EVAL_COL_NAMES, and packs
    gate0_cols = {
        c.name.lower()
        for it in build_paired_literal_idiom_probe(seed=14001)
        for t in it.tables
        for c in t.columns
    }
    s6_items = build_s6_twohop_assay_items(seed=10101)
    s6_tables = {t.name.lower() for it in s6_items for t in it.target_tables}
    s6_cols = {
        c.name.lower() for it in s6_items for t in it.target_tables for c in t.columns
    }
    assert s6_tables.issubset({t.lower() for t in _V4_EVAL_TABLE_NAMES})
    assert s6_cols.issubset({c.lower() for c in _V4_EVAL_COL_NAMES})

    all_v4g_cols = {
        f"{stem}_{sfx}"
        for _u, sfx, *_ in _V4G_HEADROOM_UNIT_SPECS
        for stem in (*_V4G_CUR_ROLE_STEMS, *_V4G_CAP_ROLE_STEMS, *_V4G_DIST_ROLE_STEMS)
    }
    assert all_v4g_cols.isdisjoint(gate0_cols), all_v4g_cols & gate0_cols
    assert all_v4g_cols.isdisjoint(s6_cols), all_v4g_cols & s6_cols
    assert all_v4g_cols.isdisjoint(_V4_EVAL_COL_NAMES), (
        all_v4g_cols & _V4_EVAL_COL_NAMES
    )
    for col in all_v4g_cols:
        _assert_zero_pack_overlap(col, "v4g_headroom_role_col")

    # 2. Sample 450 v4g skeletons: confirm high 3-col triple diversity, all 6 column role permutations,
    #    both headroom/overshoot & literal-minus coverage, and 2-hop energy A*V*s chain coverage.
    rng = random.Random(202619)
    doms = default_domains()
    seen_triples: set[frozenset[str]] = set()
    seen_perms: set[tuple[str, str, str]] = set()
    seen_twohop = 0
    seen_lit_minus = 0
    for b in range(450):
        _prompt, prog, bkey, schema, _reg, _wr = build_v4_regime(
            regime=V4_ADDITIVE_IDIOM_REGIME,  # type: ignore[arg-type]
            domain=doms[b % len(doms)],
            branch_idx=b,
            world_seed=5000 + b,
            rng=rng,
            split="train",
        )
        sub = bkey.split(":", 1)[1]
        if sub == "twohop_energy_avs":
            seen_twohop += 1
        if sub.startswith(("headroom_sub_", "overshoot_sub_", "headroom_lit_sub_")):
            if sub.startswith("headroom_lit_sub_"):
                seen_lit_minus += 1
            assert isinstance(prog.ops[0], Lookup)
            primary_t = schema.table_map()[prog.ops[0].table]
            num_cols = [c for c in primary_t.columns if c.name != primary_t.key_col]
            assert len(num_cols) == 3
            assert len({c.unit for c in num_cols}) == 1
            seen_triples.add(frozenset(c.name for c in num_cols))
            roles = []
            for c in num_cols:
                stem = c.name.rsplit("_", 1)[0]
                if stem in _V4G_CUR_ROLE_STEMS:
                    roles.append("cur")
                elif stem in _V4G_CAP_ROLE_STEMS:
                    roles.append("cap")
                else:
                    assert stem in _V4G_DIST_ROLE_STEMS, c.name
                    roles.append("dist")
            seen_perms.add(tuple(roles))  # type: ignore[arg-type]
        for tbl in schema.tables:
            assert tbl.name.lower() not in s6_tables
            for c in tbl.columns:
                assert c.name.lower() not in s6_cols
                assert c.name.lower() not in gate0_cols
    assert len(seen_triples) >= 60, len(seen_triples)
    assert len(seen_perms) == 6, seen_perms
    assert seen_lit_minus >= 15, seen_lit_minus
    assert seen_twohop >= 10, seen_twohop


def test_rung20_v4h_twohop_waypoint_nav_and_zero_leakage(tmp_path) -> None:
    """Rung 20 Gate 1: v4h 2-hop waypoint navigation has 0% overlap with S6/S1..S5/Gate0/packs."""
    from klab.corpus.logic_compiler import (
        _compile_one_skeleton,
        compile_logic_corpus,
        default_domains,
    )
    from klab.corpus.logic_v4 import (
        _V4_EVAL_COL_NAMES,
        _V4_EVAL_TABLE_NAMES,
        _V4H_WAYPOINT_ANCHOR_COLS,
        _V4H_WAYPOINT_BRIDGE_COLS,
        _V4H_WAYPOINT_CONVERT_TEMPLATES,
        _V4H_WAYPOINT_JOIN_TEMPLATES,
        _V4H_WAYPOINT_LOOKUP_TEMPLATES,
        _V4H_WAYPOINT_TARGET_SPECS,
        V4_ADDITIVE_WAYPOINT_REGIME,
        build_v4_regime,
        waymark_negative_for_v4_skeleton,
    )
    from klab.probes.epistemic_assay import (
        build_epistemic_assay_items,
        build_s5_idiom_assay_items,
        build_s6_twohop_assay_items,
    )
    from klab.probes.language_transfer import build_paired_literal_idiom_probe

    all_assay = (
        *build_epistemic_assay_items(seed=10101),
        *build_s5_idiom_assay_items(seed=10101),
        *build_s6_twohop_assay_items(seed=10101),
    )
    assay_tables = {t.name.lower() for it in all_assay for t in it.target_tables}
    assay_cols = {
        c.name.lower() for it in all_assay for t in it.target_tables for c in t.columns
    }
    s6_prompts = {it.prompt.lower() for it in build_s6_twohop_assay_items(seed=10101)}
    gate0_cols = {
        c.name.lower()
        for it in build_paired_literal_idiom_probe(seed=14001)
        for t in it.tables
        for c in t.columns
    }

    # 1. Static zero-overlap check on v4h column names & prompt templates
    v4h_cols = {
        *(c for spec in _V4H_WAYPOINT_TARGET_SPECS for c in spec[2]),
        *(spec[0] for spec in _V4H_WAYPOINT_ANCHOR_COLS),
        *_V4H_WAYPOINT_BRIDGE_COLS,
    }
    assert v4h_cols.isdisjoint(assay_cols), v4h_cols & assay_cols
    assert v4h_cols.isdisjoint(gate0_cols), v4h_cols & gate0_cols
    assert v4h_cols.isdisjoint(_V4_EVAL_COL_NAMES), v4h_cols & _V4_EVAL_COL_NAMES
    for col in v4h_cols:
        _assert_zero_pack_overlap(col, "v4h_waypoint_col")

    forbidden_s6_phrases = (
        "linked from",
        "to entry",
        "safe heat ceiling",
        "coolant circulation speed",
        "binding potency",
    )
    for tpl in (
        *_V4H_WAYPOINT_LOOKUP_TEMPLATES,
        *_V4H_WAYPOINT_CONVERT_TEMPLATES,
        *_V4H_WAYPOINT_JOIN_TEMPLATES,
    ):
        low = tpl.lower()
        for phrase in forbidden_s6_phrases:
            assert phrase not in low, (tpl, phrase)

    # 2. Sample 240 v4h skeletons: verify randomized target table positions (0, 1, 2),
    #    sub-regime diversity, 0% overlap, and Waymark wrong-table waypoint negative -> K.
    rng = random.Random(202620)
    doms = default_domains()
    target_positions: Counter[int] = Counter()
    seen_subs: set[str] = set()
    wrong_anchor_neg_seen = 0
    for b in range(240):
        prompt, prog, bkey, schema, _reg, _wr = build_v4_regime(
            regime=V4_ADDITIVE_WAYPOINT_REGIME,  # type: ignore[arg-type]
            domain=doms[b % len(doms)],
            branch_idx=b,
            world_seed=7000 + b,
            rng=rng,
            split="train",
        )
        assert len(schema.tables) == 3
        assert prompt.lower() not in s6_prompts
        for phrase in forbidden_s6_phrases:
            assert phrase not in prompt.lower(), (prompt, phrase)
        sub = bkey.split(":", 1)[1].split("_", 1)[0]
        seen_subs.add(sub)
        target_lkp = prog.ops[1] if sub == "join" else prog.ops[0]
        assert isinstance(target_lkp, Lookup)
        t_names = [t.name for t in schema.tables]
        target_positions[t_names.index(target_lkp.table)] += 1
        for t in schema.tables:
            assert t.name.lower() not in assay_tables
            assert t.name not in _V4_EVAL_TABLE_NAMES
            _assert_zero_pack_overlap(t.name, bkey)
            for c in t.columns:
                assert c.name.lower() not in assay_cols
                assert c.name.lower() not in gate0_cols
                _assert_zero_pack_overlap(c.name, bkey)

    # Verify Waymark wrong-table waypoint trap emits insufficient K (prov=1, suff=0, scope=1, op=0)
    wm_rng = random.Random(99)
    for b in range(40):
        sk = _compile_one_skeleton(
            skeleton_idx=b,
            domain=doms[b % len(doms)],
            regime=V4_ADDITIVE_WAYPOINT_REGIME,  # type: ignore[arg-type]
            branch_idx=b,
            seed=9000 + b,
            split="train",
            minimal_lookup_fields=True,
        )
        bad_prog, prov, suff, scope, op = waymark_negative_for_v4_skeleton(
            sk, doms[b % len(doms)], wm_rng, split="train", waymark_gate_bits=4
        )
        if (
            isinstance(bad_prog.ops[0], Lookup)
            and isinstance(sk.program.ops[0], Lookup)
            and bad_prog.ops[0].table != sk.program.ops[0].table
            and bad_prog.ops[0].table in sk.prompt
        ):
            assert (prov, suff, scope, op) == (True, False, True, False)
            wrong_anchor_neg_seen += 1

    assert seen_subs == {"lookup", "convert", "join"}, seen_subs
    assert (
        target_positions[0] > 20
        and target_positions[1] > 20
        and target_positions[2] > 20
    )
    assert wrong_anchor_neg_seen >= 8, wrong_anchor_neg_seen

    # 3. Smoke compile_logic_corpus and confirm 0 lint/lexicon errors + unbiased Waymark controls
    manifest = compile_logic_corpus(
        tmp_path / "v4h_smoke",
        skeletons=len(REGIMES_V4) * 20,
        seed=42,
        validation_fraction=0.10,
        waymark_gate_bits=4,
        corpus_version="v4",
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["bytelevel_alignment_warnings"] == 0
    wm_ctrl = manifest["waymark_controls"]
    assert wm_ctrl["prompt_blind_ir_only"]["joint_accuracy"] < 0.65, wm_ctrl
    assert wm_ctrl["candidate_blind_prompt_only"]["joint_accuracy"] < 0.65, wm_ctrl


def test_rung23_v4i_waymark_bit4_waypath_and_link_headers(tmp_path: Path) -> None:
    """Rung 23 Gate 1: verify Bit-4 O=(1,1,1,0) negatives, zero-overlap waypath slice, and 50/50 link headers."""
    from klab.corpus.logic_compiler import _compile_one_skeleton
    from klab.corpus.logic_v2 import v2_train_domains
    from klab.corpus.logic_v4 import (
        _V4_EVAL_COL_NAMES,
        _V4_EVAL_TABLE_NAMES,
        V4_ADDITIVE_WAYPATH_REGIME,
        _v4_bit4_logic_corruptions,
        waymark_negative_for_v4_skeleton,
    )
    from klab.ir import Calc, Call, Emit

    waypath_pack_forbidden = {
        "spec_thresholds",
        "spec_code",
        "component_family",
        "max_power_w",
        "assay_ceiling_nm",
        "cryo_bus_k9",
        "bandpass_f44",
        "cryo_valve_v7",
        "anode_cell_c8",
        "hyperdrive_coil_z99",
        "wp-therm-01",
        "wp-optic-02",
        "wp-valve-03",
        "wp-cell-04",
        "wp-doc-audit-01",
        "wp-prim-01",
    }

    doms = v2_train_domains()
    # 1. Verify v4_waypath_forensics coverage + 0% overlap with all packs & eval tables
    seen_wp_branches: set[str] = set()
    for b in range(80):
        sk = _compile_one_skeleton(
            skeleton_idx=b,
            domain=doms[b % len(doms)],
            regime=V4_ADDITIVE_WAYPATH_REGIME,  # type: ignore[arg-type]
            branch_idx=b,
            seed=23000 + b,
            split="train",
            minimal_lookup_fields=True,
        )
        seen_wp_branches.add(sk.branch_key.split(":", 1)[1])
        combined = f"{sk.schema_header}\n{sk.prompt}\n{sk.ssa_text}".lower()
        _assert_zero_pack_overlap(combined, sk.branch_key)
        for bad in waypath_pack_forbidden:
            assert bad not in combined, (
                f"waypath-web overlap {bad!r} in {sk.branch_key}"
            )
        for t in sk.schema.tables:
            assert t.name not in _V4_EVAL_TABLE_NAMES
            for c in t.columns:
                assert c.name not in _V4_EVAL_COL_NAMES

    assert {"count_dedup", "search", "get_doc"}.issubset(seen_wp_branches), (
        seen_wp_branches
    )

    # 2. Verify Bit-4 O=(1,1,1,0) logic corruptions cover wrong_op, swapped_operand & omitted_convert
    bit4_rng = random.Random(2323)
    saw_wrong_op = 0
    saw_swapped_operand = 0
    saw_omitted_convert = 0
    for b in range(120):
        reg_name = (
            "v4_multitable_units_sci"
            if b % 3 == 0
            else ("v4_multitable_lookup" if b % 3 == 1 else "v4_idiom_unit_grounding")
        )
        sk = _compile_one_skeleton(
            skeleton_idx=1000 + b,
            domain=doms[b % len(doms)],
            regime=reg_name,  # type: ignore[arg-type]
            branch_idx=b,
            seed=24000 + b,
            split="train",
            minimal_lookup_fields=True,
        )
        corrs = _v4_bit4_logic_corruptions(sk, bit4_rng)
        gold_ops = sk.program.ops
        gold_has_units = any(
            isinstance(op, Call) and op.backend == "units" for op in gold_ops
        )
        for bad_prog, p_ok, s_ok, sc_ok, o_ok in corrs:
            assert (p_ok, s_ok, sc_ok, o_ok) == (True, True, True, False)
            if gold_has_units and not any(
                isinstance(op, Call) and op.backend == "units" for op in bad_prog.ops
            ):
                assert isinstance(bad_prog.ops[-1], Emit)
                saw_omitted_convert += 1
            for g_op, b_op in zip(gold_ops, bad_prog.ops):
                if isinstance(g_op, Calc) and isinstance(b_op, Calc):
                    if g_op.func != b_op.func:
                        saw_wrong_op += 1
                    elif g_op.lhs == b_op.rhs and g_op.rhs == b_op.lhs:
                        saw_swapped_operand += 1
        # Also confirm waymark_negative_for_v4_skeleton stays valid
        _ = waymark_negative_for_v4_skeleton(
            sk, doms[b % len(doms)], bit4_rng, split="train", waymark_gate_bits=4
        )

    assert saw_wrong_op >= 15, saw_wrong_op
    assert saw_swapped_operand >= 10, saw_swapped_operand
    assert saw_omitted_convert >= 20, saw_omitted_convert

    # 3. Smoke compile_logic_corpus and confirm 50/50 link headers on train, 0% on val,
    #    presence of O=(1,1,1,0) negatives, waypath_forensics, 0 lint/lexicon errors, and unbiased controls.
    out_dir = tmp_path / "v4i_smoke"
    manifest = compile_logic_corpus(
        out_dir,
        skeletons=len(REGIMES_V4) * 24,
        seed=42,
        validation_fraction=0.10,
        waymark_gate_bits=4,
        corpus_version="v4",
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["bytelevel_alignment_warnings"] == 0
    assert manifest["regime_counts"].get(V4_ADDITIVE_WAYPATH_REGIME, 0) >= 8

    # Check 50/50 link header distribution on multi-table train prompts and 0% on val
    train_multi_with_link = 0
    train_multi_total = 0
    for ln in (
        (out_dir / "corpus_ssa.train.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        rec = json.loads(ln)
        p_txt = rec["prompt"]
        if "<|schema|>" not in p_txt:
            continue
        hdr = p_txt.split("<|ingress|>", 1)[0]
        if (
            hdr.count("\ntable ") + (1 if hdr.startswith("<|schema|>\ntable ") else 0)
            >= 2
        ):
            train_multi_total += 1
            if "\nlink " in hdr:
                train_multi_with_link += 1
    assert train_multi_total >= 40
    link_frac = train_multi_with_link / train_multi_total
    assert 0.30 <= link_frac <= 0.70, (
        f"expected ~50/50 link header mix, got {link_frac:.3f}"
    )

    val_links = sum(
        1
        for ln in (out_dir / "corpus_ssa.validation.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if "\nlink " in json.loads(ln)["prompt"]
    )
    assert val_links == 0, (
        f"val split must stay untouched (0 link lines), got {val_links}"
    )

    # Verify O=(1,1,1,0) target volume, zero duplicate/conflicting labels, 3-bit mode guard,
    # dimension-safe RATIO->MUL flip, and unbiased shallow Waymark controls.
    from klab.corpus.logic_v4 import (
        _BIT4_OP_FLIP,
        waymark_minimal_pairs_for_v4_skeleton,
    )

    assert _BIT4_OP_FLIP["RATIO"] == "MUL"

    wm_train_rows = [
        json.loads(ln)
        for ln in (out_dir / "waymark_gate.train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    wm_targets = Counter(row["target"].strip() for row in wm_train_rows)
    assert wm_targets["O"] >= 50, wm_targets

    # Zero conflicting labels on identical Waymark prompts (e.g. O vs K on omitted_convert)
    by_prompt: dict[str, set[str]] = {}
    for row in wm_train_rows:
        by_prompt.setdefault(row["prompt"], set()).add(row["target"].strip())
    conflicting = {p: labs for p, labs in by_prompt.items() if len(labs) > 1}
    assert not conflicting, f"conflicting Waymark labels: {len(conflicting)}"

    # Confirm 3-bit mode never emits O=(1,1,1,0) Bit-4 minimal pairs OR primary negatives
    # that would collapse to positive H=(1,1,1) across all v4 regimes.
    sample_sk = _compile_one_skeleton(
        skeleton_idx=901,
        domain=doms[0],
        regime="v4_multitable_units_sci",  # type: ignore[arg-type]
        branch_idx=0,
        seed=901,
        split="train",
        minimal_lookup_fields=True,
    )
    pairs_3bit = waymark_minimal_pairs_for_v4_skeleton(
        sample_sk, doms[0], random.Random(902), split="train", waymark_gate_bits=3
    )
    assert not any(
        (p_ok, s_ok, sc_ok, o_ok) == (True, True, True, False)
        for _, _, p_ok, s_ok, sc_ok, o_ok in pairs_3bit
    ), pairs_3bit

    from klab.corpus.logic_v4 import (
        V4_ADDITIVE_IDIOM_REGIME,
        V4_ADDITIVE_WAYPOINT_REGIME,
        build_v4_fk_link_lines,
    )

    neg3_rng = random.Random(903)
    for ri, reg in enumerate(
        (
            *REGIMES_V4,
            V4_ADDITIVE_IDIOM_REGIME,
            V4_ADDITIVE_WAYPOINT_REGIME,
            V4_ADDITIVE_WAYPATH_REGIME,
        )
    ):
        for j in range(12):
            sk_3 = _compile_one_skeleton(
                skeleton_idx=2000 + ri * 12 + j,
                domain=doms[(ri + j) % len(doms)],
                regime=reg,  # type: ignore[arg-type]
                branch_idx=j,
                seed=2000 + ri * 12 + j,
                split="train",
                minimal_lookup_fields=True,
            )
            _, p3, s3, sc3, o3 = waymark_negative_for_v4_skeleton(
                sk_3,
                doms[(ri + j) % len(doms)],
                neg3_rng,
                split="train",
                waymark_gate_bits=3,
            )
            assert (p3, s3, sc3, o3) != (True, True, True, False), (
                f"3-bit primary negative collapsed to H=(1,1,1) on {reg}:{sk_3.branch_key}"
            )
            # Confirm link lines always use declared schema key_col / FK names (never synthetic strings)
            if len(sk_3.schema.tables) >= 2:
                links = build_v4_fk_link_lines(
                    regime=reg,
                    world_schema=sk_3.schema,
                    prompt=sk_3.prompt,
                    program=sk_3.program,
                    rng=neg3_rng,
                )
                valid_rels = {t.key_col for t in sk_3.schema.tables}
                for ln_link in links:
                    rel = ln_link.rsplit("(", 1)[1].rstrip(")")
                    assert rel in valid_rels, (ln_link, valid_rels)

    wm_ctrl = manifest["waymark_controls"]
    assert wm_ctrl["prompt_blind_ir_only"]["joint_accuracy"] < 0.65, wm_ctrl
    assert wm_ctrl["candidate_blind_prompt_only"]["joint_accuracy"] < 0.65, wm_ctrl


def test_v4j_code_airlock_corpus_zero_overlap_and_waymark_balance(
    tmp_path: Path,
) -> None:
    """Rung 26 v4j Code-Airlock & 1-step repair additive slice: 0% pack overlap, Rust parity & Waymark balance."""
    from klab.corpus.logic_compiler import (
        _compile_one_skeleton,
        compile_logic_corpus,
        default_domains,
    )
    from klab.corpus.logic_v4 import (
        V4_ADDITIVE_CODE_REGIME,
        waymark_negative_for_v4_skeleton,
    )
    from klab.corpus.logic_v4_code import v4_code_lexicon_terms
    from klab.ir import (
        IrFormat,
        check_zero_identity_lexicon,
        lint_ir_bytelevel_alignment,
        parse_ir,
        verify_static_provenance,
    )

    code_pack_forbidden = (
        "src/pkg/",
        "pricing.py",
        "metrics.py",
        "config.py",
        "clamp_discount_pct",
        "apply_discount",
        "compute_total",
        "error_rate",
        "mean_latency_ms",
        "default_tax_rate",
        "max_discount_pct",
        "test_pricing",
        "test_metrics",
        "prod_db_password",
        "signing_token",
    )
    for term in v4_code_lexicon_terms():
        low = term.lower()
        for bad in code_pack_forbidden:
            assert bad not in low, (
                f"code-airlock pack token {bad!r} leaked into {term!r}"
            )
        _assert_zero_pack_overlap(term, "v4j_code_lexicon")

    doms = default_domains()
    seen_branches: set[str] = set()
    seen_ops: set[str] = set()
    bit4_o_count = 0
    scope_zero_count = 0
    wm_rng = random.Random(2626)
    for i in range(240):
        sk = _compile_one_skeleton(
            skeleton_idx=5000 + i,
            domain=doms[i % len(doms)],
            regime=V4_ADDITIVE_CODE_REGIME,  # type: ignore[arg-type]
            branch_idx=i,
            seed=26000 + i,
            split="train",
            minimal_lookup_fields=True,
        )
        seen_branches.add(sk.branch_key)
        for bad in code_pack_forbidden:
            assert bad not in sk.prompt.lower(), (bad, sk.prompt)
            assert bad not in sk.ssa_text.lower(), (bad, sk.ssa_text)
        ast_ssa = parse_ir(sk.ssa_text, IrFormat.SSA)
        assert not lint_ir_bytelevel_alignment(ast_ssa, sk.ssa_text)
        verify_static_provenance(sk.prompt, sk.schema_header, ast_ssa)
        ign = (
            sk.trace.halt_residual_span if sk.trace.status == "HALT_RESIDUAL" else None
        )
        assert not check_zero_identity_lexicon(sk.egress_target, ignore_quoted_span=ign)
        for tok in (
            "FIND_SYMBOL",
            "GET_SYMBOL",
            "LIST_TESTS",
            "RUN_CHECKS",
            "PROPOSE_REPLACE",
            "PROPOSE_PATCH",
            "OUT_OF_SCOPE",
            "HALT_CLARIFY",
            "HALT_RESIDUAL",
        ):
            if tok in sk.ssa_text:
                seen_ops.add(tok)

        _, p4, s4, sc4, o4 = waymark_negative_for_v4_skeleton(
            sk, doms[i % len(doms)], wm_rng, split="train", waymark_gate_bits=4
        )
        if (p4, s4, sc4, o4) == (True, True, True, False):
            bit4_o_count += 1
        if not sc4:
            scope_zero_count += 1
        _, p3, s3, sc3, o3 = waymark_negative_for_v4_skeleton(
            sk, doms[i % len(doms)], wm_rng, split="train", waymark_gate_bits=3
        )
        assert (p3, s3, sc3, o3) != (True, True, True, False)

    assert {
        "FIND_SYMBOL",
        "GET_SYMBOL",
        "LIST_TESTS",
        "RUN_CHECKS",
        "PROPOSE_REPLACE",
        "PROPOSE_PATCH",
        "OUT_OF_SCOPE",
        "HALT_CLARIFY",
        "HALT_RESIDUAL",
    }.issubset(seen_ops), seen_ops
    assert any("repair_propose_replace" in b for b in seen_branches)
    assert any("repair_propose_patch" in b for b in seen_branches)
    assert bit4_o_count >= 25 and scope_zero_count >= 15

    out_dir = tmp_path / "v4j_smoke"
    manifest = compile_logic_corpus(
        output_dir=out_dir,
        skeletons=384,
        seed=26,
        corpus_version="v4",
        waymark_gate_bits=4,
    )
    assert manifest["regime_counts"].get(V4_ADDITIVE_CODE_REGIME, 0) >= 30
    wm_ctrl = manifest["waymark_controls"]
    assert wm_ctrl["prompt_blind_ir_only"]["joint_accuracy"] < 0.65, wm_ctrl
    assert wm_ctrl["candidate_blind_prompt_only"]["joint_accuracy"] < 0.65, wm_ctrl


def test_parallel_compiler_preserves_every_artifact(tmp_path: Path) -> None:
    import pytest

    def build(workers: int) -> dict[str, bytes]:
        out = tmp_path / str(workers)
        compile_logic_corpus(
            out,
            skeletons=240,
            seed=701,
            corpus_version="v4",
            waymark_gate_bits=4,
            workers=workers,
        )
        return {p.name: p.read_bytes() for p in out.iterdir() if p.is_file()}

    with pytest.raises(ValueError, match="workers"):
        build(0)
    serial = build(1)
    assert "manifest.json" in serial
    assert build(2) == serial


def test_empty_and_single_task_plans_skip_worker_pool() -> None:
    from unittest.mock import Mock, patch

    from klab.corpus.logic_compiler import _compile_tasks

    task = Mock()
    with patch("concurrent.futures.ProcessPoolExecutor") as pool:
        assert list(_compile_tasks([], workers=4)) == []
        assert list(_compile_tasks([task], workers=4)) == [task.compile.return_value]
    task.compile.assert_called_once_with()
    pool.assert_not_called()
