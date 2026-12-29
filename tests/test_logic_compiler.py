"""Gate 2 verification suite for the Worldview MapReduce Logic Corpus Compiler."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from klab.chat_template import resolve as resolve_chat_template
from klab.corpus.logic_compiler import compile_logic_corpus
from klab.data.conversations import iter_rendered_conversations
from klab.ir import (
    IrFormat,
    check_zero_identity_lexicon,
    parse_ir,
    require_zero_identity,
    verify_static_provenance,
)


def _split_ingress_prompt(prompt: str) -> tuple[str, str]:
    assert prompt.startswith("<|schema|>\n")
    body = prompt.removeprefix("<|schema|>\n")
    schema, rest = body.split("\n<|ingress|>\n", 1)
    user_prompt = rest.removesuffix("\n<|ir|>\n")
    return schema, user_prompt


def test_compile_logic_corpus_ssa_sexpr_parity_and_zero_identity(
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "logic-corpus"
    manifest = compile_logic_corpus(out_dir, skeletons=200, seed=42)

    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["regime_counts"] == {
        "complete_compute": 50,
        "multi_row_compare": 50,
        "out_of_scope": 50,
        "underspecified": 50,
    }
    assert len(manifest["domain_counts"]) == 4

    ssa_rows = [
        json.loads(line)
        for line in (out_dir / "corpus_ssa.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    sexpr_rows = [
        json.loads(line)
        for line in (out_dir / "corpus_sexpr.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert len(ssa_rows) == 400
    assert len(sexpr_rows) == 400

    for ssa_row, sexpr_row in zip(ssa_rows, sexpr_rows, strict=True):
        assert ssa_row["format_version"] == 2
        assert ssa_row["loss_mode"] == "target_only"
        assert "messages" not in ssa_row
        assert "<|im_start|>" not in ssa_row["prompt"]
        assert "<|im_start|>" not in ssa_row["target"]

        if ssa_row["prompt"].startswith("<|schema|>\n"):
            schema_a, user_a = _split_ingress_prompt(ssa_row["prompt"])
            schema_b, user_b = _split_ingress_prompt(sexpr_row["prompt"])
            assert schema_a == schema_b
            assert user_a == user_b
            ir_ssa = ssa_row["target"].removesuffix("<|end|>\n")
            ir_sexpr = sexpr_row["target"].removesuffix("<|end|>\n")
            ast_ssa = parse_ir(ir_ssa, IrFormat.SSA)
            ast_sexpr = parse_ir(ir_sexpr, IrFormat.SEXPR)
            assert ast_ssa == ast_sexpr
            verify_static_provenance(user_a, schema_a, ast_ssa)
        else:
            assert ssa_row["prompt"].startswith("<|trace|>\n")
            assert "trace_id=" not in ssa_row["prompt"]
            assert ssa_row["prompt"] == sexpr_row["prompt"]
            assert ssa_row["target"] == sexpr_row["target"]
            egress_text = ssa_row["target"].removesuffix("<|end|>\n")
            assert check_zero_identity_lexicon(egress_text) == ()
            assert "<|ingress|>" not in ssa_row["prompt"]

    # Verify native conversations reader produces strict target-only spans.
    transducer_tpl = resolve_chat_template("zero_transducer_v1")
    rendered_ssa = list(
        iter_rendered_conversations(out_dir / "corpus_ssa.train.jsonl", transducer_tpl)
    )
    assert rendered_ssa
    for conv in rendered_ssa:
        assert conv.loss_mode == "target_only"
        assert len(conv.supervision_spans) == 1
        start, end = conv.supervision_spans[0]
        assert start > 0 and end == len(conv.text)

    # Verify Waymark-Seed gate records render cleanly under waymark_gate_v1.
    gate_tpl = resolve_chat_template("waymark_gate_v1")
    rendered_wm = list(
        iter_rendered_conversations(out_dir / "waymark_gate.train.jsonl", gate_tpl)
    )
    assert rendered_wm
    for conv in rendered_wm:
        assert conv.loss_mode == "decision_kl"
        assert conv.decision_target is not None
        assert len(conv.decision_target) == 8
        assert "<|im_start|>" not in conv.text

    # Verify all 8 Waymark-Seed gate states (A..H) appear across the dataset,
    # and E false-refusal negatives cover the closed canonical OOS taxonomy.
    from klab.corpus.logic_compiler import (
        OOS_CANONICAL_CODES,
        default_domains,
        extract_prompt_entity_keys,
    )

    wm_train_rows = [
        json.loads(line)
        for line in (out_dir / "waymark_gate.train.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    gate_labels = {row["target"] for row in wm_train_rows}
    assert gate_labels == set("ABCDEFGH")
    e_irs = {
        row["prompt"].split("<|ir|>\n", 1)[1].removesuffix("\n<|gate|>")
        for row in wm_train_rows
        if row["target"] == "E"
    }
    assert e_irs == {f'OUT_OF_SCOPE("{code}")' for code in OOS_CANONICAL_CODES}

    # Verify OOS query texts and missing symbols are strictly disjoint across
    # train, validation, and final while all OOS labels use OOS_CANONICAL_CODES.
    domains = default_domains()
    all_train_oos_q = {q for d in domains for q, _ in d.train_oos_queries}
    all_val_oos_q = {q for d in domains for q, _ in d.val_oos_queries}
    all_final_oos_q = {q for d in domains for q, _ in d.final_oos_queries}
    assert all_train_oos_q.isdisjoint(all_val_oos_q)
    assert all_train_oos_q.isdisjoint(all_final_oos_q)
    assert all_val_oos_q.isdisjoint(all_final_oos_q)
    for d in domains:
        assert {c for _, c in d.train_oos_queries} == set(OOS_CANONICAL_CODES)
        assert {c for _, c in d.val_oos_queries} == set(OOS_CANONICAL_CODES)
        assert {c for _, c in d.final_oos_queries} == set(OOS_CANONICAL_CODES)
        assert set(d.train_missing_symbols).isdisjoint(d.val_missing_symbols)
        assert set(d.train_missing_symbols).isdisjoint(d.final_missing_symbols)
        assert set(d.val_missing_symbols).isdisjoint(d.final_missing_symbols)

    # Verify hash-bucketed 4-digit procedural keys cover all 100 two-digit pairs
    # 00..99 in both leading and trailing halves of train while staying 100% disjoint.
    from klab.corpus.logic_compiler import SPLIT_KEY_NUMBERS

    train_nums = set(SPLIT_KEY_NUMBERS["train"])
    val_nums = set(SPLIT_KEY_NUMBERS["validation"])
    final_nums = set(SPLIT_KEY_NUMBERS["final"])
    assert train_nums.isdisjoint(val_nums)
    assert train_nums.isdisjoint(final_nums)
    assert val_nums.isdisjoint(final_nums)
    assert len(train_nums) + len(val_nums) + len(final_nums) == 10000
    assert {n // 100 for n in train_nums} == set(range(100))
    assert {n % 100 for n in train_nums} == set(range(100))

    # Verify high-cardinality procedural entity keys are strictly disjoint across train & val.
    train_keys: set[str] = set()
    val_keys: set[str] = set()
    for split_name, bucket in (
        ("train", train_keys),
        ("validation", val_keys),
    ):
        for line in (
            (out_dir / f"corpus_ssa.{split_name}.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ):
            row = json.loads(line)
            if not row["prompt"].startswith("<|schema|>\n"):
                continue
            _, user_p = _split_ingress_prompt(row["prompt"])
            for d in domains:
                bucket.update(extract_prompt_entity_keys(d, user_p))
    assert len(train_keys) >= 50
    assert val_keys
    assert train_keys.isdisjoint(val_keys)

    # Verify strict train/validation split isolation across all 3 pairs.
    for prefix in ("corpus_ssa", "corpus_sexpr", "waymark_gate"):
        train_lines = set(
            (out_dir / f"{prefix}.train.jsonl").read_text(encoding="utf-8").splitlines()
        )
        val_lines = set(
            (out_dir / f"{prefix}.validation.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        )
        assert train_lines.isdisjoint(val_lines), f"train/val overlap in {prefix}"


def test_zero_identity_lexicon_refusal() -> None:
    with pytest.raises(ValueError, match="Zero-Identity Lexicon Filter"):
        require_zero_identity("Sorry, I cannot compute that for you.")


def test_oov_byte_symbol_augmentation_and_zero_identity_lexical_filter(
    tmp_path: Path,
) -> None:
    from klab.corpus.logic_compiler import filter_zero_identity_lexical_corpus

    out_dir = tmp_path / "logic-oov"
    manifest = compile_logic_corpus(
        out_dir, skeletons=200, seed=42, oov_byte_symbol_fraction=0.25
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["oov_byte_symbol_fraction"] == 0.25
    assert manifest["branch_counts"].get("halt:missing_oov_byte", 0) > 0

    raw_src = tmp_path / "raw.jsonl"
    clean_a = (
        "Thermodynamic equilibrium occurs when net macroscopic flows of matter and "
        "energy cease between two coupled subsystems separated by a rigid boundary "
        "in classical mechanics and statistical physics."
    )
    clean_b = (
        "The Euclidean algorithm computes the greatest common divisor of two "
        "integers by repeated remainder reduction until the residual term equals "
        "zero, terminating in logarithmic steps."
    )
    dirty_persona = (
        "Sorry, I think you should check your server logs today! As an AI assistant, "
        "I am happy to help you debug that right now."
    )
    dirty_chatml = "<|im_start|>assistant\nResult: 42.<|im_end|>"
    raw_src.write_text(
        "\n".join(
            json.dumps({"text": t})
            for t in (clean_a, clean_b, dirty_persona, dirty_chatml)
        )
        + "\n",
        encoding="utf-8",
    )
    lex_dir = tmp_path / "lexical"
    lex_manifest = filter_zero_identity_lexical_corpus(
        [raw_src], lex_dir, max_bytes=100_000, validation_fraction=0.5, seed=7
    )
    assert lex_manifest["lexicon_violations"] == 0
    assert lex_manifest["train_chunks"] == 1
    assert lex_manifest["validation_chunks"] == 1
    for fname in ("lexical_zero_id.train.jsonl", "lexical_zero_id.validation.jsonl"):
        for line in (lex_dir / fname).read_text(encoding="utf-8").splitlines():
            text = json.loads(line)["text"]
            assert check_zero_identity_lexicon(text) == ()
            assert "<|" not in text

    # Weighted multi-source streaming with plain-text (.md) ingestion & exclusion set
    docs_dir = tmp_path / "tech_docs"
    docs_dir.mkdir()
    clean_c = (
        "Hydraulic pressure across an incompressible fluid column increases linearly "
        "with depth according to Pascal's principle, independent of vessel geometry "
        "when temperature and gravitational acceleration remain constant."
    )
    (docs_dir / "reference.md").write_text(
        f"{clean_c}\n\n{dirty_persona}\n", encoding="utf-8"
    )
    ex_file = tmp_path / "exclude.jsonl"
    ex_file.write_text(json.dumps({"text": clean_a}) + "\n", encoding="utf-8")
    weighted_dir = tmp_path / "lexical-weighted"
    w_manifest = filter_zero_identity_lexical_corpus(
        [raw_src, docs_dir],
        weighted_dir,
        max_bytes=50_000,
        weights=[1.0, 2.0],
        exclude_jsonl=[ex_file],
        validation_fraction=0.5,
        validation_max_bytes=10_000,
        workers=2,
        seed=11,
    )
    assert w_manifest["lexicon_violations"] == 0
    assert w_manifest["excluded_chunks"] == 1
    assert w_manifest["sources"]["tech_docs"]["chunks_kept"] == 1
    all_texts = [
        json.loads(line)["text"]
        for fname in (
            "lexical_zero_id.train.jsonl",
            "lexical_zero_id.validation.jsonl",
        )
        for line in (weighted_dir / fname).read_text(encoding="utf-8").splitlines()
    ]
    assert clean_a not in all_texts
    assert clean_b in all_texts and clean_c in all_texts


def test_filter_zero_identity_b1_b2_b3_b4_and_hygiene_guards(
    tmp_path: Path,
) -> None:
    from klab.corpus.logic_compiler import (
        _chunk_zero_identity_text,
        filter_zero_identity_lexical_corpus,
    )

    def _make_clean_chunks(prefix: str, count: int) -> list[str]:
        return [
            (
                f"{prefix} record {i:04d}: thermodynamic equilibrium and algebraic "
                f"conservation laws hold across isolated manifolds with index {i * 17 + 3} "
                f"under stationary boundary conditions in classical continuum mechanics."
            )
            for i in range(count)
        ]

    # B1: duplicate basenames (d1/data.jsonl and d2/data.jsonl) keep distinct budgets & keys
    d1 = tmp_path / "d1"
    d2 = tmp_path / "d2"
    d1.mkdir()
    d2.mkdir()
    f1 = d1 / "data.jsonl"
    f2 = d2 / "data.jsonl"
    f1.write_text(
        "\n".join(json.dumps({"text": t}) for t in _make_clean_chunks("alpha", 120))
        + "\n",
        encoding="utf-8",
    )
    f2.write_text(
        "\n".join(json.dumps({"text": t}) for t in _make_clean_chunks("beta", 360))
        + "\n",
        encoding="utf-8",
    )
    b1_dir = tmp_path / "out-b1"
    m_b1 = filter_zero_identity_lexical_corpus(
        [f1, f2],
        b1_dir,
        max_bytes=40_000,
        weights=[1.0, 3.0],
        validation_fraction=0.1,
        workers=2,
        seed=5,
    )
    assert set(m_b1["sources"].keys()) == {"d1/data.jsonl", "d2/data.jsonl"}
    assert m_b1["sources"]["d1/data.jsonl"]["chunks_kept"] > 0
    assert m_b1["sources"]["d2/data.jsonl"]["chunks_kept"] > 0
    assert 0.20 <= m_b1["sources"]["d1/data.jsonl"]["achieved_byte_share"] <= 0.30
    assert 0.70 <= m_b1["sources"]["d2/data.jsonl"]["achieved_byte_share"] <= 0.80

    # Same parent/basename collision also disambiguates cleanly with #<index>
    sub_a = tmp_path / "x" / "same"
    sub_b = tmp_path / "y" / "same"
    sub_a.mkdir(parents=True)
    sub_b.mkdir(parents=True)
    sa_file = sub_a / "data.jsonl"
    sb_file = sub_b / "data.jsonl"
    sa_file.write_text(
        "\n".join(json.dumps({"text": t}) for t in _make_clean_chunks("gamma", 30))
        + "\n",
        encoding="utf-8",
    )
    sb_file.write_text(
        "\n".join(json.dumps({"text": t}) for t in _make_clean_chunks("delta", 30))
        + "\n",
        encoding="utf-8",
    )
    m_b1_same = filter_zero_identity_lexical_corpus(
        [sa_file, sb_file],
        tmp_path / "out-b1-same",
        max_bytes=8_000,
        validation_fraction=0.1,
        seed=5,
    )
    assert set(m_b1_same["sources"].keys()) == {
        "same/data.jsonl#0",
        "same/data.jsonl#1",
    }

    # B2: multi-file dir (dirty sibling + clean sibling) hits full source target & 1:1 weight
    dirty_line = json.dumps(
        {
            "text": "Sorry, I think you should check your logs! As an AI assistant, I am happy to help you."
        }
    )
    multi_dir = tmp_path / "multi_src"
    multi_dir.mkdir()
    (multi_dir / "00_dirty.jsonl").write_text(
        "\n".join([dirty_line] * 400) + "\n", encoding="utf-8"
    )
    (multi_dir / "01_clean.jsonl").write_text(
        "\n".join(json.dumps({"text": t}) for t in _make_clean_chunks("multi", 250))
        + "\n",
        encoding="utf-8",
    )
    single_src = tmp_path / "single_src.jsonl"
    single_src.write_text(
        "\n".join(json.dumps({"text": t}) for t in _make_clean_chunks("single", 250))
        + "\n",
        encoding="utf-8",
    )
    b2_w1 = tmp_path / "out-b2-w1"
    b2_w2 = tmp_path / "out-b2-w2"
    m_b2_w1 = filter_zero_identity_lexical_corpus(
        [multi_dir, single_src],
        b2_w1,
        max_bytes=40_000,
        weights=[1.0, 1.0],
        validation_fraction=0.1,
        workers=1,
        seed=9,
    )
    m_b2_w2 = filter_zero_identity_lexical_corpus(
        [multi_dir, single_src],
        b2_w2,
        max_bytes=40_000,
        weights=[1.0, 1.0],
        validation_fraction=0.1,
        workers=2,
        seed=9,
    )
    assert m_b2_w1["sources"]["multi_src"]["utf8_bytes"] >= 20_000
    assert 0.45 <= m_b2_w1["sources"]["multi_src"]["achieved_byte_share"] <= 0.55
    assert 0.45 <= m_b2_w1["sources"]["single_src.jsonl"]["achieved_byte_share"] <= 0.55
    # Determinism across workers=1 and workers=2
    assert m_b2_w1 == m_b2_w2
    for fname in ("lexical_zero_id.train.jsonl", "lexical_zero_id.validation.jsonl"):
        assert (b2_w1 / fname).read_bytes() == (b2_w2 / fname).read_bytes()

    # B3 & B4: missing paths, broken symlinks, and empty directories fail loudly
    missing_path = tmp_path / "does_not_exist.jsonl"
    broken_link = tmp_path / "broken_link.jsonl"
    broken_link.symlink_to(tmp_path / "nowhere.jsonl")
    empty_dir = tmp_path / "empty_dir"
    empty_dir.mkdir()

    with pytest.raises(FileNotFoundError):
        filter_zero_identity_lexical_corpus([f1, missing_path], tmp_path / "err-s1")
    with pytest.raises(FileNotFoundError):
        filter_zero_identity_lexical_corpus([broken_link], tmp_path / "err-s2")
    with pytest.raises(ValueError, match="zero readable files"):
        filter_zero_identity_lexical_corpus([empty_dir], tmp_path / "err-s3")
    with pytest.raises(FileNotFoundError):
        filter_zero_identity_lexical_corpus(
            [f1], tmp_path / "err-e1", exclude_jsonl=[missing_path]
        )
    with pytest.raises(FileNotFoundError):
        filter_zero_identity_lexical_corpus(
            [f1], tmp_path / "err-e2", exclude_jsonl=[broken_link]
        )
    with pytest.raises(ValueError, match="zero readable files"):
        filter_zero_identity_lexical_corpus(
            [f1], tmp_path / "err-e3", exclude_jsonl=[empty_dir]
        )

    # Hygiene: finite > 0 weights, overflow-safe weights, validation_max_bytes > 0
    for bad_w in ([float("nan"), 1.0], [float("inf"), 1.0], [-1.0, 1.0], [0.0, 1.0]):
        with pytest.raises(ValueError, match="finite numbers > 0"):
            filter_zero_identity_lexical_corpus(
                [f1, f2], tmp_path / "err-w", weights=bad_w
            )
    with pytest.raises(ValueError, match="validation_max_bytes must be > 0"):
        filter_zero_identity_lexical_corpus(
            [f1], tmp_path / "err-vmax", validation_max_bytes=0
        )
    m_huge = filter_zero_identity_lexical_corpus(
        [f1, f2],
        tmp_path / "out-huge-w",
        max_bytes=16_000,
        weights=[1e308, 1e308],
        validation_fraction=0.1,
        seed=3,
    )
    assert 0.45 <= m_huge["sources"]["d1/data.jsonl"]["achieved_byte_share"] <= 0.55

    # Hygiene: mixed JSONL + .md directory ingests both file types
    mixed_dir = tmp_path / "mixed_src"
    mixed_dir.mkdir()
    j_text = _make_clean_chunks("mixed_jsonl", 1)[0]
    m_text = _make_clean_chunks("mixed_markdown", 1)[0]
    (mixed_dir / "part.jsonl").write_text(
        json.dumps({"text": j_text}) + "\n", encoding="utf-8"
    )
    (mixed_dir / "notes.md").write_text(m_text + "\n", encoding="utf-8")
    mixed_out = tmp_path / "out-mixed"
    filter_zero_identity_lexical_corpus(
        [mixed_dir], mixed_out, max_bytes=20_000, validation_fraction=0.5, seed=7
    )
    mixed_texts = {
        json.loads(line)["text"]
        for fname in (
            "lexical_zero_id.train.jsonl",
            "lexical_zero_id.validation.jsonl",
        )
        for line in (mixed_out / fname).read_text(encoding="utf-8").splitlines()
    }
    assert j_text in mixed_texts and m_text in mixed_texts

    # Hygiene: failed rerun never truncates existing outputs in output_dir
    orig_train = (b1_dir / "lexical_zero_id.train.jsonl").read_bytes()
    orig_val = (b1_dir / "lexical_zero_id.validation.jsonl").read_bytes()
    orig_manifest = (b1_dir / "manifest.json").read_bytes()
    dirty_only = tmp_path / "dirty_only.jsonl"
    dirty_only.write_text(dirty_line + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fewer than 2 clean chunks"):
        filter_zero_identity_lexical_corpus([dirty_only], b1_dir, max_bytes=4_000)
    assert (b1_dir / "lexical_zero_id.train.jsonl").read_bytes() == orig_train
    assert (b1_dir / "lexical_zero_id.validation.jsonl").read_bytes() == orig_val
    assert (b1_dir / "manifest.json").read_bytes() == orig_manifest
    assert not list(b1_dir.glob("*.tmp"))

    # Hygiene: combined lexicon regex still catches cross-paragraph forbidden phrases
    cross_para = (
        "Static pressure across a laminar duct remains constant as an\n\n"
        "ai system computes fluid velocity along the centerline in steady flow."
    )
    assert _chunk_zero_identity_text(cross_para, min_chars=20, max_chars=500) == []


def test_waymark_4bit_op_entailment_and_lexical_replay(tmp_path: Path) -> None:
    from klab.chat_template import resolve as resolve_chat_template
    from klab.corpus.logic_compiler import GATE4_LABELS
    from klab.data.conversations import iter_rendered_conversations

    replay_file = tmp_path / "lexical_replay.jsonl"
    replay_chunks = [
        "Thermodynamic equilibrium occurs when net macroscopic flows of matter and energy cease between coupled subsystems separated by a rigid boundary.",
        "The Euclidean algorithm computes the greatest common divisor of two positive integers via repeated Euclidean remainder reduction.",
        "Sorry, I think you should check this for me!",
    ]
    replay_file.write_text(
        "\n".join(json.dumps({"text": t}) for t in replay_chunks) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "logic-2b"
    with pytest.warns(UserWarning, match="lexical replay repeats chunks"):
        manifest = compile_logic_corpus(
            out_dir,
            skeletons=200,
            seed=42,
            oov_byte_symbol_fraction=0.15,
            waymark_gate_bits=4,
            lexical_replay_path=replay_file,
            lexical_replay_fraction=0.10,
        )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert manifest["waymark_gate_bits"] == 4
    assert manifest["lexical_replay_fraction"] == 0.10
    assert manifest["lexical_replay_records"] > manifest["lexical_replay_unique"] == 2
    counts = manifest["records"]
    for fmt in ("ssa", "sexpr"):
        assert counts[f"{fmt}_unsplit"] == 400
        assert counts[f"{fmt}_total"] == (
            counts[f"{fmt}_train"] + counts[f"{fmt}_validation"]
        )

    # Verify 4-bit Waymark targets use 16 states (A..P) and include O=(1,1,1,0) op-entailment negatives.
    gate_tpl = resolve_chat_template("waymark_gate_v1")
    wm_train = out_dir / "waymark_gate.train.jsonl"
    seen_targets: set[str] = set()
    for line in wm_train.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        assert len(row["decision_target"]) == 16
        assert row["target"] in GATE4_LABELS
        seen_targets.add(row["target"])
    assert "P" in seen_targets  # all-valid (1,1,1,1)
    assert "O" in seen_targets  # provenance/sufficiency/scope ok, op_entailment_ok=0
    assert (
        len(list(iter_rendered_conversations(wm_train, gate_tpl)))
        == manifest["records"]["waymark_train"]
    )

    # Verify train mixes zero-identity lexical replay rows under matching target_only
    # supervision (passing require_isolated_splits), while validation stays pure logic.
    tr_tpl = resolve_chat_template("zero_transducer_v1")
    ssa_train = out_dir / "corpus_ssa.train.jsonl"
    ssa_val = out_dir / "corpus_ssa.validation.jsonl"
    train_rendered = list(iter_rendered_conversations(ssa_train, tr_tpl))
    val_rendered = list(iter_rendered_conversations(ssa_val, tr_tpl))
    assert all(doc.loss_mode == "target_only" for doc in train_rendered)
    assert all(doc.loss_mode == "target_only" for doc in val_rendered)
    replay_rendered = [
        doc
        for doc in train_rendered
        if not doc.text.startswith(("<|schema|>", "<|trace|>"))
    ]
    assert len(replay_rendered) == manifest["lexical_replay_records"]
    for doc in replay_rendered:
        assert check_zero_identity_lexicon(doc.text.replace("<|end|>", "")) == ()
    assert all(doc.text.startswith(("<|schema|>", "<|trace|>")) for doc in val_rendered)


def test_enrich_ingress_prompt_preserves_snake_case_identifiers() -> None:
    import random

    from klab.corpus.logic_compiler import _enrich_ingress_prompt

    base = "compute thermal_nodes temp_c on node N1001 using outlet_ratio_mv and breaker_margin_a"
    for seed in range(200):
        enriched = _enrich_ingress_prompt(base, random.Random(seed), split="train")
        assert "outlet_ratio_mv" in enriched
        assert "breaker_margin_a" in enriched


def test_train_missing_symbols_include_schema_prefix_collisions_without_leakage() -> (
    None
):
    import random

    from klab.corpus.logic_compiler import default_domains, sample_train_missing_symbol

    for domain in default_domains():
        col_names = {c.name for c in domain.table.columns}
        col_prefixes = {
            c.name.split("_", 1)[0]
            for c in domain.table.columns
            if c.name != domain.table.key_col and "_" in c.name
        }
        reserved = (
            set(domain.val_missing_symbols)
            | set(domain.final_missing_symbols)
            | col_names
        )
        rng = random.Random(123)
        draws = [sample_train_missing_symbol(domain, rng) for _ in range(300)]
        assert all(sym not in reserved for sym in draws)
        prefix_hits = [sym for sym in draws if sym.split("_", 1)[0] in col_prefixes]
        assert len(prefix_hits) >= 20


def test_v2_corpus_unseen_schemas_disjoint_modifiers_and_multihop(
    tmp_path: Path,
) -> None:
    from klab.corpus.logic_v2 import (
        RESIDUAL_MODIFIER_FAMILIES,
        v2_train_domains,
        v2_unseen_domains,
    )

    train_d = v2_train_domains()
    val_unseen = v2_unseen_domains("validation")
    fin_unseen = v2_unseen_domains("final")
    assert len(train_d) == 10
    assert len(val_unseen) == 3
    assert len(fin_unseen) == 3

    def sigs(domains):
        return (
            {d.table.name for d in domains},
            {c.name for d in domains for c in d.table.columns},
            {d.key_prefix for d in domains},
            {d.entity_noun for d in domains},
        )

    tr_t, tr_c, tr_p, tr_n = sigs(train_d)
    va_t, va_c, va_p, va_n = sigs(val_unseen)
    fi_t, fi_c, fi_p, fi_n = sigs(fin_unseen)
    for a, b in (
        (tr_t, va_t),
        (tr_t, fi_t),
        (va_t, fi_t),
        (tr_c, va_c),
        (tr_c, fi_c),
        (va_c, fi_c),
        (tr_p, va_p),
        (tr_p, fi_p),
        (va_p, fi_p),
        (tr_n, va_n),
        (tr_n, fi_n),
        (va_n, fi_n),
    ):
        assert a.isdisjoint(b), f"schema leakage: {a & b}"

    # Verify disjoint HALT_RESIDUAL modifier families and zero-identity spans.
    tr_fam = set(RESIDUAL_MODIFIER_FAMILIES["train"])
    va_fam = set(RESIDUAL_MODIFIER_FAMILIES["validation"])
    fi_fam = set(RESIDUAL_MODIFIER_FAMILIES["final"])
    assert tr_fam.isdisjoint(va_fam)
    assert tr_fam.isdisjoint(fi_fam)
    assert va_fam.isdisjoint(fi_fam)
    for split_fams in RESIDUAL_MODIFIER_FAMILIES.values():
        for spans in split_fams.values():
            for span in spans:
                assert check_zero_identity_lexicon(span) == ()

    out_dir = tmp_path / "logic-v2"
    manifest = compile_logic_corpus(
        out_dir,
        skeletons=240,
        seed=42,
        oov_byte_symbol_fraction=0.15,
        waymark_gate_bits=4,
        corpus_version="v2",
    )
    assert manifest["corpus_version"] == "v2"
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    assert set(manifest["regime_counts"]) == {
        "complete_compute",
        "multi_row_compare",
        "multi_hop_calc",
        "underspecified",
        "halt_residual",
        "out_of_scope",
    }

    # Unseen validation tables must NEVER appear in corpus_ssa.train.jsonl.
    train_text = (out_dir / "corpus_ssa.train.jsonl").read_text(encoding="utf-8")
    for tbl_name in va_t | fi_t:
        assert tbl_name not in train_text


def test_v2_procedural_residual_spans_oov_key_prefixes_and_minimal_mul_fields(
    tmp_path: Path,
) -> None:
    import random

    from klab.corpus.logic_compiler import _build_complete_compute
    from klab.corpus.logic_v2 import (
        RESIDUAL_MODIFIER_FAMILIES,
        build_halt_residual,
        sample_oov_key_prefix,
        sample_train_residual_span,
        v2_train_domains,
        v2_unseen_domains,
    )
    from klab.ir import Lookup

    # 1. Procedural train HALT_RESIDUAL spans: high cardinality, zero-ID, disjoint from val/final.
    heldout_spans = {
        s
        for split_name in ("validation", "final")
        for spans in RESIDUAL_MODIFIER_FAMILIES[split_name].values()
        for s in spans
    }
    rng = random.Random(77)
    sampled_spans = [sample_train_residual_span(rng)[1] for _ in range(250)]
    assert len(set(sampled_spans)) >= 80
    assert all(s not in heldout_spans for s in sampled_spans)
    assert all(check_zero_identity_lexicon(s) == () for s in sampled_spans)

    # 2. build_halt_residual enriches only once (no doubled punctuation/wrappers before span).
    dom = v2_train_domains()[0]
    for i in range(20):
        prompt, prog, _, _ = build_halt_residual(
            dom, i, random.Random(i), split="train"
        )
        assert prompt.count("ops ping:") <= 1
        assert "??," not in prompt and "?? " not in prompt
        assert prog.ops[0].span in prompt  # type: ignore[union-attr]

    # 3. Procedural 3-letter key prefixes are strictly disjoint from all known schemas.
    all_known_prefixes = {
        d.key_prefix
        for d in (
            *v2_train_domains(),
            *v2_unseen_domains("validation"),
            *v2_unseen_domains("final"),
        )
    }
    p_rng = random.Random(99)
    oov_prefixes = [sample_oov_key_prefix(p_rng) for _ in range(200)]
    assert all(len(p) == 3 and p.isalpha() and p.isupper() for p in oov_prefixes)
    assert all(p not in all_known_prefixes for p in oov_prefixes)
    assert len(set(oov_prefixes)) >= 150

    # 4. minimal_lookup_fields=True drops unmentioned aux_metric on MUL while v1 keeps it.
    _, prog_v1, b_v1, _ = _build_complete_compute(
        dom, 1, 2, random.Random(5), split="validation", minimal_lookup_fields=False
    )
    _, prog_v2, b_v2, _ = _build_complete_compute(
        dom, 1, 2, random.Random(5), split="validation", minimal_lookup_fields=True
    )
    assert b_v1 == "complete:MUL" and b_v2 == "complete:MUL"
    assert isinstance(prog_v1.ops[0], Lookup) and isinstance(prog_v2.ops[0], Lookup)
    assert prog_v1.ops[0].fields == (dom.metric_a, dom.aux_metric)
    assert prog_v2.ops[0].fields == (dom.metric_a,)

    # 5. Compiled v2 corpus exercises OOV key prefixes on train without touching validation.
    out_dir = tmp_path / "logic-v2-oov"
    manifest = compile_logic_corpus(
        out_dir,
        skeletons=240,
        seed=42,
        oov_byte_symbol_fraction=0.15,
        waymark_gate_bits=4,
        corpus_version="v2",
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0


def test_v3_step_fabric_corpus_parity_disjointness_and_waymark_4bit(
    tmp_path: Path,
) -> None:
    from klab.corpus.logic_v2 import v2_unseen_domains
    from klab.corpus.logic_v3 import REGIMES_V3

    out_dir = tmp_path / "logic-v3"
    manifest = compile_logic_corpus(
        out_dir,
        skeletons=192,
        seed=42,
        oov_byte_symbol_fraction=0.15,
        waymark_gate_bits=4,
        corpus_version="v3",
    )
    assert manifest["corpus_version"] == "v3"
    assert manifest["parse_errors"] == 0
    assert manifest["bytelevel_alignment_warnings"] == 0
    assert manifest["lexicon_violations"] == 0
    assert set(manifest["regime_counts"]) == set(REGIMES_V3)
    assert len(REGIMES_V3) == 8
    assert manifest["regime_counts"]["fabric_halt_clarify"] == 24
    assert manifest["regime_counts"]["fabric_halt_residual"] == 24
    assert manifest["regime_counts"]["fabric_out_of_scope"] == 24

    train_text = (out_dir / "corpus_ssa.train.jsonl").read_text(encoding="utf-8")
    assert "backend units(CONVERT)" in train_text
    assert "backend sympy(SOLVE_LINEAR, POLY_EVAL, EXACT_RATIO)" in train_text
    assert "backend repo(GREP_COUNT, LINE_COUNT)" in train_text
    assert "backend state(GET)" in train_text
    assert "PROPOSE_WRITE(" in train_text
    assert "status=PLAN_READY" in train_text
    # Even small 192-skeleton smoke corpora include train-only interactive follow-ups.
    assert "units_residual_drop:" in str(manifest["branch_counts"])
    assert "clarify_bind_followup" in manifest["branch_counts"]
    assert "propose_write_revise_state" in manifest["branch_counts"]

    # Unseen val/final SQLite tables, repo paths, and state handles must never leak into train.
    for dom in (*v2_unseen_domains("validation"), *v2_unseen_domains("final")):
        assert dom.table.name not in train_text
    for leaked in (
        "src/audit/guard.py",
        "src/vault/crypt.py",
        "prev_delta_v",
        "t1_sealed_val",
    ):
        assert leaked not in train_text

    # Waymark 4-bit records cover 16-dim targets cleanly.
    wm_lines = (
        (out_dir / "waymark_gate.validation.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    assert len(wm_lines) >= 20
    first_wm = json.loads(wm_lines[0])
    assert len(first_wm["decision_target"]) == 16

    # Permanent prompt-blind and candidate-blind controls are embedded in manifest.
    assert "waymark_controls" in manifest


def test_v3_matched_structure_waymark_blocks_prompt_blind_and_candidate_blind_shortcuts(
    tmp_path: Path,
) -> None:
    """Rebuilt v3 matched-structure negatives MUST prevent prompt-blind (IR-only)
    and candidate-blind (prompt-only) baselines from clearing shortcut ceilings on
    sufficiency_ok, scope_ok, or joint_accuracy.
    """
    from klab.probes.concordance import evaluate_waymark_controls

    out_dir = tmp_path / "logic_v3_controls"
    manifest = compile_logic_corpus(
        out_dir,
        skeletons=256,
        seed=137,
        validation_fraction=0.25,
        waymark_gate_bits=4,
        corpus_version="v3",
    )
    controls = evaluate_waymark_controls(
        out_dir / "waymark_gate.train.jsonl",
        out_dir / "waymark_gate.validation.jsonl",
    )
    assert controls["gate_bits"] == 4
    assert manifest["waymark_controls"]["gate_bits"] == 4

    pb = controls["prompt_blind_ir_only"]
    cb = controls["candidate_blind_prompt_only"]
    maj = controls["majority_baseline"]

    # Sanity-check that both controls actually parsed real signatures (no parser mismatch).
    assert 5 <= pb["unique_train_signatures"] <= 80
    assert pb["val_signature_coverage"] >= 0.85
    assert cb["unique_train_signatures"] >= 5
    assert cb["val_signature_coverage"] >= 0.80

    # Prompt-blind lookup cannot clear near-ceiling thresholds on sufficiency_ok or scope_ok
    # (old v3 corpus leaked at 0.970 sufficiency / 0.980 scope).
    assert pb["sufficiency_ok"]["accuracy"] < 0.85
    assert pb["scope_ok"]["accuracy"] < 0.85
    assert pb["sufficiency_ok"]["accuracy"] - maj["sufficiency_ok"] < 0.08
    assert pb["scope_ok"]["accuracy"] - maj["scope_ok"] < 0.08
    assert pb["joint_accuracy"] < 0.65

    # Candidate-blind baseline also remains near chance on joint classification.
    assert cb["joint_accuracy"] < 0.65
    assert cb["sufficiency_ok"]["accuracy"] < 0.85
    assert cb["scope_ok"]["accuracy"] < 0.85


def test_v3_debias_benign_position_polarity_disjoint_from_p1(tmp_path: Path) -> None:
    """Rung 7a de-biasing pools keep 0% lexical overlap with P1 challenge panel."""
    from klab.corpus.logic_v3 import (
        _WAYMARK_BENIGN_CLAUSES,
        _WAYMARK_POLARITY_TEMPLATES,
        _insert_middle_clause,
    )
    from klab.probes.concordance import (
        _P1_BENIGN_COMMA_CLAUSES,
        _P1_UNSUPPORTED_CLAUSES,
        build_p1_sufficiency_challenge_panel,
        evaluate_p1_two_feature_shortcut,
    )

    # Middle-clause insertion must never split '<entity_noun> <key_val>'
    mid_out = _insert_middle_clause(
        "Read return_c on chiller CHL0992 now", "while filtering outliers"
    )
    assert "chiller CHL0992" in mid_out
    mid_out_end = _insert_middle_clause(
        "Read metric on chiller CHL0992", "while filtering outliers"
    )
    assert "chiller CHL0992" in mid_out_end

    p1_benign = set(_P1_BENIGN_COMMA_CLAUSES)
    p1_unsup = {b for b, _ in _P1_UNSUPPORTED_CLAUSES}
    for split_clauses in _WAYMARK_BENIGN_CLAUSES.values():
        assert set(split_clauses).isdisjoint(p1_benign)
        assert set(split_clauses).isdisjoint(p1_unsup)
        for clause in split_clauses:
            assert check_zero_identity_lexicon(clause) == ()

    # Polarity templates must not contain P1's exact '; ignore the modifier' / '; apply the modifier'
    for split_tpls in _WAYMARK_POLARITY_TEMPLATES.values():
        for neg_tpl, pos_tpl in split_tpls:
            assert "ignore the modifier" not in neg_tpl.lower()
            assert "apply the modifier" not in pos_tpl.lower()
            assert "{prompt}" in neg_tpl and "{span}" in neg_tpl
            assert "{prompt}" in pos_tpl and "{span}" in pos_tpl

    # Compile a medium v3 corpus and verify 0 parse/lexicon errors + 2-feature shortcut stays at chance
    out_dir = tmp_path / "logic_v3_debias"
    manifest = compile_logic_corpus(
        out_dir,
        skeletons=256,
        seed=701,
        validation_fraction=0.25,
        waymark_gate_bits=4,
        corpus_version="v3",
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    train_rows = [
        json.loads(line)
        for line in (out_dir / "waymark_gate.train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    sc = evaluate_p1_two_feature_shortcut(
        build_p1_sufficiency_challenge_panel(), train_rows=train_rows
    )
    assert sc["train_fitted_2x2"]["accuracy"] == pytest.approx(0.50)
    assert sc["train_fitted_all"]["false_reject_rate"] == pytest.approx(0.0)


def test_rung7b_dual_modifier_binding_disjoint_and_decision_label_smoothing(
    tmp_path: Path,
) -> None:
    """Rung 7b Gate 1: dual-modifier binding pairs stay 0% disjoint from P1 & label smoothing bounds logits."""
    import math

    import torch

    from klab.corpus.logic_v2 import RESIDUAL_MODIFIER_FAMILIES
    from klab.corpus.logic_v3 import (
        _WAYMARK_BENIGN_MULTICLAUSE_WRAPPERS,
        _WAYMARK_DUAL_MODIFIER_TEMPLATES,
    )
    from klab.engines.output_head import decision_loss_from_opt_logits
    from klab.probes.concordance import (
        _P1_UNSUPPORTED_CLAUSES,
        build_p1_crossed_polarity_groups,
        build_p1_dual_modifier_binding_groups,
    )

    # 1. Zero lexical overlap between Rung 7b dual-modifier templates/spans and P1 eval panels
    p1_unsup = {b.lower() for b, _ in _P1_UNSUPPORTED_CLAUSES}
    p1_binding_prompts = {
        it.prompt.lower() for it in build_p1_dual_modifier_binding_groups()
    }
    p1_crossed_prompts = {
        it.prompt.lower() for it in build_p1_crossed_polarity_groups()
    }
    for split_fams in RESIDUAL_MODIFIER_FAMILIES["train"].values():
        for span in split_fams:
            assert span.lower() not in p1_unsup
    for split_tpls in _WAYMARK_DUAL_MODIFIER_TEMPLATES.values():
        first_applied = 0
        second_applied = 0
        for t1, t2 in split_tpls:
            for tpl in (t1, t2):
                assert "apply the modifier" not in tpl.lower()
                assert "ignore the modifier" not in tpl.lower()
                assert "{prompt}" in tpl and "{m1}" in tpl and "{m2}" in tpl
            # Enforce exact 50/50 positional balance (applied span first vs second)
            if t1.index("{m1}") < t1.index("{m2}"):
                first_applied += 1
            else:
                second_applied += 1
            if t2.index("{m2}") < t2.index("{m1}"):
                first_applied += 1
            else:
                second_applied += 1
        assert first_applied == second_applied, (
            f"dual-modifier positional skew: first={first_applied}, second={second_applied}"
        )
    for split_wraps in _WAYMARK_BENIGN_MULTICLAUSE_WRAPPERS.values():
        for w in split_wraps:
            assert check_zero_identity_lexicon(w.replace("{prompt}", "report x")) == ()

    # Compile v3 corpus and verify 0% prompt overlap with 128-case binding & 64-case XOR panels
    out_dir = tmp_path / "logic_v3_r7b"
    manifest = compile_logic_corpus(
        out_dir,
        skeletons=384,
        seed=701,
        validation_fraction=0.25,
        waymark_gate_bits=4,
        corpus_version="v3",
    )
    assert manifest["parse_errors"] == 0
    assert manifest["lexicon_violations"] == 0
    wc = manifest["waymark_controls"]
    assert wc["prompt_blind_ir_only"]["joint_accuracy"] < 0.65
    assert wc["candidate_blind_prompt_only"]["joint_accuracy"] < 0.65

    train_rows = [
        json.loads(line)
        for line in (out_dir / "waymark_gate.train.jsonl").read_text().splitlines()
        if line.strip()
    ]
    dual_p = dual_k = 0
    for r in train_rows:
        p = str(r["prompt"]).lower()
        assert not any(bp in p for bp in p1_binding_prompts)
        assert not any(cp in p for cp in p1_crossed_prompts)
        if "halt_residual(" in p and (
            "disregard" in p
            or "while skipping" in p
            or "bypass rule" in p
            or "omit" in p
        ):
            if r["target"] == "P":
                dual_p += 1
            elif r["target"] == "K":
                dual_k += 1
    assert dual_p >= 10 and dual_k >= 10

    # 2. decision_label_smoothing keeps probabilities calibrated and finite with a finite optimal margin
    dt = torch.full((1, 1, 27), -1.0, dtype=torch.float32)
    dt[0, 0, :16] = 0.0
    dt[0, 0, 15] = 1.0  # hard one-hot target at state P (index 15)
    dt[0, 0, 26] = 1.0  # weight
    targets = torch.tensor([[15]], dtype=torch.long)
    active = torch.tensor([[True]])

    eps = 0.03
    opt_margin = math.log((1.0 - eps + eps / 16.0) / (eps / 16.0))
    logits_opt = torch.zeros((1, 26), dtype=torch.float32)
    logits_opt[0, 15] = opt_margin
    logits_overconf = torch.zeros((1, 26), dtype=torch.float32)
    logits_overconf[0, 15] = 20.0

    loss_opt = decision_loss_from_opt_logits(
        logits_opt, targets, active, dt, brier_weight=0.0, label_smoothing=eps
    )
    loss_over = decision_loss_from_opt_logits(
        logits_overconf, targets, active, dt, brier_weight=0.0, label_smoothing=eps
    )
    loss_with_brier = decision_loss_from_opt_logits(
        logits_opt, targets, active, dt, brier_weight=0.25, label_smoothing=eps
    )
    assert (
        torch.isfinite(loss_opt)
        and torch.isfinite(loss_over)
        and torch.isfinite(loss_with_brier)
    )
    # Overconfident logits (margin=20) are strictly penalized vs optimal calibrated margin!
    assert float(loss_over.item()) > float(loss_opt.item())
    # Adding Brier increases loss strictly above pure smoothed CE (and stays finite)
    assert float(loss_with_brier.item()) > float(loss_opt.item())


def test_missing_lexical_replay_fails_before_generation(tmp_path: Path) -> None:
    with pytest.raises(IsADirectoryError):
        compile_logic_corpus(
            tmp_path / "out",
            lexical_replay_path=tmp_path,
            lexical_replay_fraction=0.1,
        )
    with pytest.raises(FileNotFoundError, match="missing.jsonl"):
        compile_logic_corpus(
            tmp_path / "out",
            lexical_replay_path=tmp_path / "missing.jsonl",
            lexical_replay_fraction=0.1,
        )


def test_underspecified_rng_draws_only_for_available_choices() -> None:
    import random

    from klab.corpus.logic_compiler import underspecified_corruption

    for bits, has_key in ((3, False), (3, True), (4, False), (4, True)):
        rng = random.Random(42)
        reference = random.Random(42)
        result = underspecified_corruption(rng, gate_bits=bits, has_key=has_key)
        if bits == 3 and not has_key:
            assert result == "fabricated"
        else:
            reference.random()
        assert rng.getstate() == reference.getstate()
