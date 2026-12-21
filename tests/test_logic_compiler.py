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
    # and E false-refusal negatives draw from realistic OOS concepts (not a single sentinel).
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
    assert len(e_irs) >= 4
    assert all("unsupported_metric" not in ir for ir in e_irs)

    # Verify reserved heldout/final OOS concepts never appear in any domain's train pool.
    from klab.corpus.logic_compiler import default_domains

    domains = default_domains()
    all_train_oos = {c for d in domains for _, c in d.out_of_scope_queries[:-2]}
    all_val_oos = {d.out_of_scope_queries[-2][1] for d in domains}
    all_final_oos = {d.out_of_scope_queries[-1][1] for d in domains}
    assert all_train_oos.isdisjoint(all_val_oos)
    assert all_train_oos.isdisjoint(all_final_oos)
    assert all_val_oos.isdisjoint(all_final_oos)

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
