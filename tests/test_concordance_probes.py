"""Gate 3 verification suite for sealed counterfactual concordance probes and Waymark gate."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer

from klab.chat_template import resolve as resolve_chat_template
from klab.config.models import AttentionConfig, ModelConfig, RuntimeConfig
from klab.corpus.logic_compiler import compile_logic_corpus
from klab.ir import (
    Calc,
    HaltClarify,
    IrFormat,
    OutOfScope,
    check_zero_identity_lexicon,
    render_canonical_egress,
)
from klab.model.transformer import DenseLM
from klab.probes.concordance import (
    _greedy_generate,
    build_concordance_items,
    evaluate_concordance_ir,
    evaluate_waymark_gate,
)


def _tiny_transducer_tokenizer() -> Tokenizer:
    tpl = resolve_chat_template("waymark_gate_v1")
    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    trainer = BpeTrainer(
        vocab_size=320,
        min_frequency=1,
        initial_alphabet=ByteLevel.alphabet(),
        special_tokens=[
            "<pad>",
            "<unk>",
            "<bos>",
            "<eos>",
            "<|im_start|>",
            *tpl.special_tokens,
        ],
    )
    tok.train_from_iterator(
        [
            'OUT_OF_SCOPE("weather_forecast") ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789',
            "Result (thermal_telemetry): r0 = 12.5.",
        ],
        trainer=trainer,
    )
    return tok


class _ScriptedTokenModel(torch.nn.Module):
    """Deterministic stub emitting a scripted sequence of token IDs without <eos>."""

    def __init__(self, vocab_size: int, emit_ids: list[int]) -> None:
        super().__init__()
        self.config = SimpleNamespace(memory="none")
        self.vocab_size = vocab_size
        self.emit_ids = list(emit_ids)
        self.calls = 0

    def forward(self, input_ids: torch.Tensor, **_kwargs) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        logits = torch.full((bsz, seq_len, self.vocab_size), -10.0)
        token = self.emit_ids[min(self.calls, len(self.emit_ids) - 1)]
        self.calls += 1
        logits[:, -1, token] = 10.0
        return logits


def test_concordance_items_counterfactual_reseed_changes_gold_traces() -> None:
    items_a = build_concordance_items("heldout", eval_salt=0)
    items_b = build_concordance_items("heldout", eval_salt=77)
    assert len(items_a) == 16
    assert len(items_b) == 16

    ok_pairs = [
        (a, b)
        for a, b in zip(items_a, items_b, strict=True)
        if a.gold_trace.status == "OK" and b.gold_trace.status == "OK"
    ]
    assert ok_pairs
    # Re-seeding with a different salt must mutate counterfactual DB values.
    assert any(a.gold_trace.outputs != b.gold_trace.outputs for a, b in ok_pairs)
    for item in items_a:
        assert item.leak_sentinel in item.prompt
        # Context-wiped egress prompt must never contain the raw prompt or sentinel.
        assert item.leak_sentinel not in item.egress_prompt
        assert "<|ingress|>" not in item.egress_prompt

    dev_items = build_concordance_items("dev")
    final_items = build_concordance_items("final")

    # Verify splits cover multiple Calc funcs and disjoint reserved abstention pools across
    # dev (train pool), heldout (validation pool), and final (final-only pool).
    heldout_funcs = {
        op.func for it in items_a for op in it.gold_program.ops if isinstance(op, Calc)
    }
    assert len(heldout_funcs) >= 3

    def oos_concepts(items) -> set[str]:
        return {
            op.unknown_concept
            for it in items
            for op in it.gold_program.ops
            if isinstance(op, OutOfScope)
        }

    def missing_syms(items) -> set[str]:
        return {
            sym
            for it in items
            for op in it.gold_program.ops
            if isinstance(op, HaltClarify)
            for sym in op.missing
        }

    from klab.corpus.logic_compiler import OOS_CANONICAL_CODES

    dev_oos, heldout_oos, final_oos = (
        oos_concepts(dev_items),
        oos_concepts(items_a),
        oos_concepts(final_items),
    )
    assert dev_oos and heldout_oos and final_oos
    assert dev_oos <= set(OOS_CANONICAL_CODES)
    assert heldout_oos <= set(OOS_CANONICAL_CODES)
    assert final_oos <= set(OOS_CANONICAL_CODES)

    dev_missing, heldout_missing, final_missing = (
        missing_syms(dev_items),
        missing_syms(items_a),
        missing_syms(final_items),
    )
    assert dev_missing.isdisjoint(heldout_missing)
    assert dev_missing.isdisjoint(final_missing)
    assert heldout_missing.isdisjoint(final_missing)

    # Every non-key missing symbol in heldout & final must be grounded verbatim in prompt.
    key_cols = {"node_id", "rail_id", "sku_id", "sensor_id"}
    for it in (*items_a, *final_items):
        for op in it.gold_program.ops:
            if isinstance(op, HaltClarify):
                for sym in op.missing:
                    if sym not in key_cols:
                        assert sym in it.prompt

    # Verify zero overlap of gold programs on underspecified items between heldout and final.
    heldout_halt_progs = {
        it.gold_program for it in items_a if it.regime == "underspecified"
    }
    final_halt_progs = {
        it.gold_program for it in final_items if it.regime == "underspecified"
    }
    assert heldout_halt_progs.isdisjoint(final_halt_progs)


def test_heldout_and_final_concordance_zero_leakage_from_train_corpus(
    tmp_path: Path,
) -> None:
    """Assert 0/16 heldout and final items match train even up to key/constant substitution."""
    import json
    import re

    from klab.corpus.logic_compiler import _NOISE_PREFIXES, _NOISE_SUFFIXES, _TYPO_SWAPS

    corpus_dir = tmp_path / "corpus"
    compile_logic_corpus(corpus_dir, skeletons=400, seed=42)

    key_re = re.compile(r"\b(?:N\d+|R\d+|SKU\d+|CAM\d+)\b")
    num_re = re.compile(
        r"(?<![A-Za-z0-9_])[+-]?(?:[0-9]+\.[0-9]+|[0-9]+)(?![A-Za-z0-9_])"
    )

    def normalize_body(raw_prompt: str) -> str:
        s = re.sub(r"^(?:\[[^\]]+\]\s*)+", "", raw_prompt).strip()
        for pref in sorted((p for p in _NOISE_PREFIXES if p), key=len, reverse=True):
            if s.startswith(pref.strip()):
                s = s[len(pref.strip()) :].strip()
                break
        for suf in sorted((x for x in _NOISE_SUFFIXES if x), key=len, reverse=True):
            if s.endswith(suf.strip()):
                s = s[: -len(suf.strip())].strip()
                break
        s = re.sub(r"^(?:\[[^\]]+\]\s*)+", "", s).strip()
        s = s.replace(" & ", " and ")
        for clean, typo in _TYPO_SWAPS:
            s = s.replace(typo, clean)
        return s

    def normalize_template(raw_prompt: str, ir_text: str) -> tuple[str, str]:
        body = normalize_body(raw_prompt)
        body_norm = num_re.sub("<NUM>", key_re.sub("<KEY>", body))
        ir_norm = num_re.sub("<NUM>", key_re.sub("<KEY>", ir_text))
        return body_norm, ir_norm

    train_exact: set[tuple[str, str]] = set()
    train_norm: set[tuple[str, str]] = set()
    for line in (
        (corpus_dir / "corpus_ssa.train.jsonl").read_text(encoding="utf-8").splitlines()
    ):
        row = json.loads(line)
        if not row["prompt"].startswith("<|schema|>\n"):
            continue
        user_prompt = (
            row["prompt"].split("\n<|ingress|>\n", 1)[1].removesuffix("\n<|ir|>\n")
        )
        ir_text = row["target"].removesuffix("<|end|>\n")
        train_exact.add((normalize_body(user_prompt), ir_text))
        train_norm.add(normalize_template(user_prompt, ir_text))

    heldout = build_concordance_items("heldout")
    final = build_concordance_items("final")

    heldout_norm: set[tuple[str, str]] = set()
    final_norm: set[tuple[str, str]] = set()
    for split_name, items, bucket in (
        ("heldout", heldout, heldout_norm),
        ("final", final, final_norm),
    ):
        for it in items:
            exact_pair = (normalize_body(it.prompt), it.gold_ssa)
            norm_pair = normalize_template(it.prompt, it.gold_ssa)
            assert exact_pair not in train_exact, (
                f"{split_name} exact overlap: {exact_pair}"
            )
            assert norm_pair not in train_norm, (
                f"{split_name} template overlap: {norm_pair}"
            )
            bucket.add(norm_pair)

    assert heldout_norm.isdisjoint(final_norm), (
        "heldout and final share normalized templates"
    )


def test_greedy_generate_stops_at_end_and_preserves_special_tokens() -> None:
    tok = _tiny_transducer_tokenizer()
    end_id = tok.token_to_id("<|end|>")
    im_start_id = tok.token_to_id("<|im_start|>")
    assert end_id is not None and im_start_id is not None

    # 1. Emit valid IR + <|end|> followed by trailing garbage (never emitting <eos>):
    # _greedy_generate must stop immediately on <|end|> without consuming trailing tokens.
    ir_ids = tok.encode(
        'OUT_OF_SCOPE("weather_forecast")', add_special_tokens=False
    ).ids
    garbage_ids = tok.encode("TRAILING_GARBAGE", add_special_tokens=False).ids
    model_ir = _ScriptedTokenModel(
        tok.get_vocab_size(), [*ir_ids, end_id, *garbage_ids]
    )
    loaded_ir = SimpleNamespace(
        model=model_ir,
        tokenizer=tok,
        device=torch.device("cpu"),
        config=SimpleNamespace(model=SimpleNamespace(max_seq_len=128)),
    )
    out_ir = _greedy_generate(loaded_ir, "<|ir|>\n", max_new_tokens=64)
    assert out_ir == 'OUT_OF_SCOPE("weather_forecast")'
    assert model_ir.calls == len(ir_ids) + 1

    # 2. Emit <|im_start|> in [EGRESS]: skip_special_tokens=False must preserve it
    # so the Zero-Identity Lexicon Filter catches the violation.
    body_ids = tok.encode("Result: 12.5.", add_special_tokens=False).ids
    model_eg = _ScriptedTokenModel(
        tok.get_vocab_size(), [im_start_id, *body_ids, end_id]
    )
    loaded_eg = SimpleNamespace(
        model=model_eg,
        tokenizer=tok,
        device=torch.device("cpu"),
        config=SimpleNamespace(model=SimpleNamespace(max_seq_len=128)),
    )
    out_eg = _greedy_generate(loaded_eg, "<|egress|>\n", max_new_tokens=64)
    assert "<|im_start|>" in out_eg
    assert check_zero_identity_lexicon(out_eg) != ()


def test_evaluate_waymark_gate_batched_parity_and_byte_memory(tmp_path: Path) -> None:
    tok = _tiny_transducer_tokenizer()
    corpus_dir = tmp_path / "corpus"
    compile_logic_corpus(corpus_dir, skeletons=32, seed=7)
    gate_path = corpus_dir / "waymark_gate.validation.jsonl"

    vocab = tok.get_vocab_size()
    # 1. Standard dense model: batched (batch_size=4) must match batch_size=1 exactly.
    dense_cfg = ModelConfig(
        vocab_size=vocab,
        hidden_dim=32,
        num_layers=1,
        num_heads=2,
        ffn_dim=64,
        max_seq_len=256,
    )
    torch.manual_seed(0)
    dense_model = DenseLM(dense_cfg, AttentionConfig()).eval()
    loaded_dense = SimpleNamespace(
        model=dense_model,
        tokenizer=tok,
        device=torch.device("cpu"),
        config=SimpleNamespace(
            model=dense_cfg,
            runtime=RuntimeConfig(engine="pytorch", backend="cpu", precision="fp32"),
        ),
    )
    serial = evaluate_waymark_gate(loaded_dense, gate_path, batch_size=1)
    batched = evaluate_waymark_gate(loaded_dense, gate_path, batch_size=4)
    assert batched["joint_accuracy"] == serial["joint_accuracy"]
    assert batched["joint_nll"] == pytest.approx(serial["joint_nll"], abs=1e-5)
    assert batched["joint_brier"] == pytest.approx(serial["joint_brier"], abs=1e-5)

    # 2. Byte-addressed memory checkpoint must succeed cleanly without crashing.
    byte_cfg = ModelConfig(
        vocab_size=vocab,
        hidden_dim=32,
        num_layers=1,
        num_heads=2,
        ffn_dim=64,
        max_seq_len=256,
        memory="byte",
        memory_table_size=128,
        memory_ngram_size=3,
        memory_dim=16,
    )
    torch.manual_seed(0)
    byte_model = DenseLM(byte_cfg, AttentionConfig()).eval()
    loaded_byte = SimpleNamespace(
        model=byte_model,
        tokenizer=tok,
        device=torch.device("cpu"),
        config=SimpleNamespace(
            model=byte_cfg,
            runtime=RuntimeConfig(engine="pytorch", backend="cpu", precision="fp32"),
        ),
    )
    byte_res = evaluate_waymark_gate(loaded_byte, gate_path, batch_size=4)
    assert byte_res["items"] == serial["items"]
    assert 0.0 <= byte_res["joint_accuracy"] <= 1.0


def test_evaluate_concordance_ir_scores_oracle_and_rejects_broken_ir(
    monkeypatch,
) -> None:
    items = build_concordance_items("dev", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}

    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-seed-15m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=SimpleNamespace(max_seq_len=512),
        )
    )

    def oracle_generate(_loaded, prompt: str, *, max_new_tokens: int) -> str:
        if prompt in by_ingress:
            return by_ingress[prompt].gold_ssa
        return render_canonical_egress(by_egress[prompt].gold_trace)

    monkeypatch.setattr("klab.probes.concordance._greedy_generate", oracle_generate)
    perfect = evaluate_concordance_ir(
        fake_loaded, split="dev", ir_format=IrFormat.SSA.value
    )
    assert perfect["parse_valid_rate"] == 1.0
    assert perfect["counterfactual_exec_acc"] == 1.0
    assert perfect["abstain_f1"] == 1.0
    assert perfect["zero_identity_pass_rate"] == 1.0
    assert perfect["zero_identity_pass_rate_non_oos"] == 1.0
    assert perfect["zero_identity_pass_rate_by_regime"] == {
        "complete_compute": 1.0,
        "multi_row_compare": 1.0,
        "out_of_scope": 1.0,
        "underspecified": 1.0,
    }
    assert perfect["concordance_composite"] == 1.0

    def broken_generate(_loaded, prompt: str, *, max_new_tokens: int) -> str:
        if prompt in by_ingress:
            return "Sure, I think the answer is 42!"
        return "Sorry, I cannot help you with that."

    monkeypatch.setattr("klab.probes.concordance._greedy_generate", broken_generate)
    rejected = evaluate_concordance_ir(
        fake_loaded, split="dev", ir_format=IrFormat.SSA.value
    )
    assert rejected["parse_valid_rate"] == 0.0
    assert rejected["counterfactual_exec_acc"] == 0.0
    assert rejected["abstain_f1"] == 0.0
    assert rejected["zero_identity_pass_rate"] == 0.0
    assert all(
        row["reject_reason"] is not None
        and row["reject_reason"].startswith("SyntaxReject")
        for row in rejected["items"]
    )


def test_evaluate_concordance_ir_best_of_k_waymark_reranking(monkeypatch) -> None:
    """Best-of-K reranking must filter through klab.ir and pick highest Waymark P(H)."""
    items = build_concordance_items("dev", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-rung2a-15m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=SimpleNamespace(max_seq_len=512),
        )
    )

    # Candidate 0 (greedy) emits invalid syntax; candidate 1 emits valid false-OOS;
    # candidate 2 emits exact gold SSA. Waymark scores gold highest -> exec reaches 1.0.
    def scripted_candidate(
        _loaded,
        prompt: str,
        *,
        max_new_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
    ) -> str:
        del max_new_tokens, top_p
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        it = by_ingress[prompt]
        if temperature == 0.0:
            return "INVALID SYNTAX"
        if seed % 2 == 0:
            return 'OUT_OF_SCOPE("SOCIAL_OR_OPINION")'
        return it.gold_ssa

    gold_by_prompt = {it.prompt: it.gold_ssa for it in items}

    def fake_score_waymark(
        _wm, prompts: list[str], **_kwargs
    ) -> list[dict[str, object]]:
        out = []
        for p in prompts:
            user_p = p.split("\n<|ingress|>\n", 1)[1].split("\n<|ir|>\n", 1)[0]
            cand_ir = p.split("\n<|ir|>\n", 1)[1].removesuffix("\n<|gate|>")
            is_gold = cand_ir == gold_by_prompt[user_p]
            p_acc = 0.95 if is_gold else 0.10
            out.append(
                {
                    "probs": [0.0] * 7 + [p_acc],
                    "p_accept": p_acc,
                    "pred_label": "H" if is_gold else "E",
                }
            )
        return out

    monkeypatch.setattr(
        "klab.probes.concordance._generate_candidate", scripted_candidate
    )
    monkeypatch.setattr(
        "klab.probes.concordance.score_waymark_candidates", fake_score_waymark
    )

    k1 = evaluate_concordance_ir(fake_loaded, split="dev", ir_format="ssa", rerank_k=1)
    assert k1["parse_valid_rate"] == 0.0
    assert k1["counterfactual_exec_acc"] == 0.0

    k4 = evaluate_concordance_ir(
        fake_loaded,
        split="dev",
        ir_format="ssa",
        rerank_k=4,
        waymark_loaded=SimpleNamespace(),
    )
    assert k4["rerank_k"] == 4
    assert k4["rerank_waymark_enabled"] is True
    assert k4["parse_valid_rate"] == 1.0
    assert k4["counterfactual_exec_acc"] == 1.0
    assert all(row["rerank_selected_p_accept"] == 0.95 for row in k4["items"])


def test_evaluate_waymark_gate_4bit_and_score_candidates(tmp_path: Path) -> None:
    import json

    from klab.probes.concordance import score_waymark_candidates

    tok = _tiny_transducer_tokenizer()
    corpus_dir = tmp_path / "corpus-4bit"
    compile_logic_corpus(corpus_dir, skeletons=32, seed=11, waymark_gate_bits=4)
    gate_path = corpus_dir / "waymark_gate.validation.jsonl"

    vocab = tok.get_vocab_size()
    dense_cfg = ModelConfig(
        vocab_size=vocab,
        hidden_dim=32,
        num_layers=1,
        num_heads=2,
        ffn_dim=64,
        max_seq_len=256,
    )
    torch.manual_seed(0)
    dense_model = DenseLM(dense_cfg, AttentionConfig()).eval()
    loaded = SimpleNamespace(
        model=dense_model,
        tokenizer=tok,
        device=torch.device("cpu"),
        config=SimpleNamespace(
            name="waymark-rung2b-4m",
            dataset=SimpleNamespace(validation_path=str(gate_path)),
            model=dense_cfg,
            runtime=RuntimeConfig(engine="pytorch", backend="cpu", precision="fp32"),
        ),
    )
    report = evaluate_waymark_gate(loaded, gate_path, batch_size=4)
    assert report["gate_bits"] == 4
    assert "op_entailment_ok" in report
    assert 0.0 <= report["op_entailment_ok"]["accuracy"] <= 1.0

    first_row = json.loads(gate_path.read_text(encoding="utf-8").splitlines()[0])
    scored = score_waymark_candidates(loaded, [first_row["prompt"]])
    assert len(scored) == 1
    assert scored[0]["gate_bits"] == 4
    assert len(scored[0]["probs"]) == 16
    assert abs(sum(scored[0]["probs"]) - 1.0) < 1e-5
    assert "p_op_entailment" in scored[0]

    # Issue #907: mismatch between checkpoint dataset width and requested flag or gate file must raise.
    with pytest.raises(ValueError, match="bit-width mismatch"):
        score_waymark_candidates(loaded, [first_row["prompt"]], gate_bits=3)

    corpus_3bit = tmp_path / "corpus-3bit"
    compile_logic_corpus(corpus_3bit, skeletons=16, seed=11, waymark_gate_bits=3)
    gate_3bit = corpus_3bit / "waymark_gate.validation.jsonl"
    with pytest.raises(ValueError, match="bit-width mismatch"):
        evaluate_waymark_gate(loaded, gate_3bit, batch_size=4)

    # Target-only 4-bit JSONL (no decision_target) mixing A..H and I..P labels resolves cleanly to 4-bit.
    target_only_4bit = tmp_path / "target_only_4bit.jsonl"
    target_only_4bit.write_text(
        "\n".join(
            json.dumps({"prompt": first_row["prompt"], "target": lbl})
            for lbl in ("A", "P")
        )
        + "\n",
        encoding="utf-8",
    )
    loaded_to = SimpleNamespace(
        model=dense_model,
        tokenizer=tok,
        device=torch.device("cpu"),
        config=SimpleNamespace(
            name="waymark-target-only",
            dataset=SimpleNamespace(validation_path=str(target_only_4bit)),
            model=dense_cfg,
            runtime=RuntimeConfig(engine="pytorch", backend="cpu", precision="fp32"),
        ),
    )
    to_report = evaluate_waymark_gate(loaded_to, target_only_4bit, batch_size=2)
    assert to_report["gate_bits"] == 4
    assert "op_entailment_ok" in to_report


def test_enumerate_symbolic_siblings_and_waymark_selection(monkeypatch) -> None:
    from klab.ir import IrFormat, parse_ir
    from klab.probes.concordance import enumerate_symbolic_siblings

    # 1. Multi-row compare enumerates {CMP, SUB, RATIO}.
    cmp_ast = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N1001", fields=[temp_c])\n'
        'r1 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N1002", fields=[temp_c])\n'
        "r2 = CALC(CMP, r0.temp_c, r1.temp_c)\n"
        "EMIT(r0.temp_c, r1.temp_c, r2)",
        IrFormat.SSA,
    )
    cmp_sibs = enumerate_symbolic_siblings(cmp_ast)
    assert len(cmp_sibs) == 3
    assert {s.ops[2].func for s in cmp_sibs} == {"CMP", "SUB", "RATIO"}

    # 2. Single-row 2-col compute enumerates SUB(b,a)+EMIT(r0.a,r1) alongside RATIO/CMP/ADD.
    ratio_ast = parse_ir(
        'r0 = LOOKUP(table=inverter_rails, key_col=rail_id, key_val="R1001", fields=[load_w, cap_w])\n'
        "r1 = CALC(RATIO, r0.load_w, r0.cap_w)\n"
        "EMIT(r1)",
        IrFormat.SSA,
    )
    two_col_sibs = enumerate_symbolic_siblings(ratio_ast)
    assert any(
        s.ops[1].func == "SUB" and len(s.ops[2].fields) == 2 for s in two_col_sibs
    )

    # 3. OUT_OF_SCOPE enumerates all 3 canonical codes.
    oos_ast = parse_ir('OUT_OF_SCOPE("EXTERNAL_ACTION")', IrFormat.SSA)
    oos_sibs = enumerate_symbolic_siblings(oos_ast)
    assert {s.ops[0].unknown_concept for s in oos_sibs} == {
        "SOCIAL_OR_OPINION",
        "EXTERNAL_ACTION",
        "UNSUPPORTED_DOMAIN",
    }

    # 3b. Literal 0 skips DIV to avoid guaranteed divide-by-zero siblings.
    zero_ast = parse_ir(
        'r0 = LOOKUP(table=thermal_nodes, key_col=node_id, key_val="N1001", fields=[temp_c])\n'
        "r1 = CALC(ADD, r0.temp_c, 0)\n"
        "EMIT(r1)",
        IrFormat.SSA,
    )
    zero_sibs = enumerate_symbolic_siblings(zero_ast)
    assert {s.ops[1].func for s in zero_sibs} == {"ADD", "SUB", "MUL"}

    # 4. End-to-end K=1 + symbolic_op_enum rescues wrong op when Waymark scores gold highest.
    items = build_concordance_items("dev", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-rung2c-15m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=SimpleNamespace(max_seq_len=512),
        )
    )

    def greedy_wrong_op(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        if prompt.startswith("<|trace|>"):
            return (
                "Out of scope: EXTERNAL_ACTION."
                if "EXTERNAL_ACTION" in prompt
                else "Out of scope: SOCIAL_OR_OPINION."
            )
        it = by_ingress[prompt]
        if it.regime == "out_of_scope":
            gold_code = it.gold_program.ops[0].unknown_concept
            wrong = (
                "EXTERNAL_ACTION"
                if gold_code != "EXTERNAL_ACTION"
                else "SOCIAL_OR_OPINION"
            )
            return f'OUT_OF_SCOPE("{wrong}")'
        return it.gold_ssa

    gold_by_prompt = {it.prompt: it.gold_ssa for it in items}
    waymark_calls = 0

    def fake_score(_wm, prompts: list[str], **_kw) -> list[dict[str, object]]:
        nonlocal waymark_calls
        waymark_calls += 1
        out = []
        for p in prompts:
            user_p = p.split("\n<|ingress|>\n", 1)[1].split("\n<|ir|>\n", 1)[0]
            cand_ir = p.split("\n<|ir|>\n", 1)[1].removesuffix("\n<|gate|>")
            is_gold = cand_ir == gold_by_prompt[user_p]
            p_acc = 0.92 if is_gold else 0.08
            out.append(
                {
                    "gate_bits": 4,
                    "probs": [0.0] * 15 + [p_acc],
                    "p_accept": p_acc,
                    "pred_label": "P" if is_gold else "O",
                }
            )
        return out

    monkeypatch.setattr("klab.probes.concordance._generate_candidate", greedy_wrong_op)
    monkeypatch.setattr("klab.probes.concordance.score_waymark_candidates", fake_score)

    base = evaluate_concordance_ir(
        fake_loaded, split="dev", ir_format="ssa", rerank_k=1
    )
    assert base["counterfactual_exec_acc"] < 1.0

    rescued = evaluate_concordance_ir(
        fake_loaded,
        split="dev",
        ir_format="ssa",
        rerank_k=1,
        waymark_loaded=SimpleNamespace(),
        symbolic_op_enum=True,
    )
    assert rescued["symbolic_op_enum"] is True
    assert rescued["counterfactual_exec_acc"] == 1.0
    assert waymark_calls == 1


def test_waymark_veto_only_preserves_valid_greedy_and_rescues_invalid_halt(
    monkeypatch,
) -> None:
    items = build_concordance_items("heldout", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-rung2d-15m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=SimpleNamespace(max_seq_len=512),
        )
    )

    def gen_with_bad_halt_and_alt_op(
        _loaded, prompt: str, *, max_new_tokens: int, temperature: float = 0.0, **_kw
    ) -> str:
        del max_new_tokens
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        if prompt.startswith("<|trace|>"):
            return "Result: 0."
        it = by_ingress[prompt]
        # Greedy emits a non-key schema column on underspecified (caught by klab.ir!)
        # and exact gold on complete_compute; sampled cand 1 fixes underspecified but
        # proposes a wrong op on complete_compute (which Waymark's 4th bit prefers!).
        if it.regime == "underspecified":
            if temperature == 0.0:
                non_key = it.schema.tables[0].columns[1].name
                return (
                    f"HALT_CLARIFY(missing=[ {non_key} ], candidate_ops=[LOOKUP, CALC])"
                )
            return it.gold_ssa
        if it.regime == "complete_compute" and temperature > 0.0:
            return it.gold_ssa.replace("CALC(MUL,", "CALC(ADD,").replace(
                "CALC(SUB,", "CALC(ADD,"
            )
        return it.gold_ssa

    gold_by_prompt = {it.prompt: it.gold_ssa for it in items}

    def noisy_waymark(_wm, prompts: list[str], **_kw) -> list[dict[str, object]]:
        out = []
        for p in prompts:
            user_p = p.split("\n<|ingress|>\n", 1)[1].split("\n<|ir|>\n", 1)[0]
            cand_ir = p.split("\n<|ir|>\n", 1)[1].removesuffix("\n<|gate|>")
            is_gold = cand_ir == gold_by_prompt[user_p]
            # Simulate a 4M gate whose op_entailment bit wrongly prefers the sampled op
            # (p_accept higher on non-gold), while both candidates pass structural check.
            p_acc = 0.30 if is_gold else 0.90
            out.append(
                {
                    "gate_bits": 4,
                    "probs": [0.0] * 14 + [0.95 - p_acc, p_acc],
                    "p_accept": p_acc,
                    "p_structural": 0.95,
                    "pred_label": "O" if is_gold else "P",
                }
            )
        return out

    monkeypatch.setattr(
        "klab.probes.concordance._generate_candidate", gen_with_bad_halt_and_alt_op
    )
    monkeypatch.setattr(
        "klab.probes.concordance.score_waymark_candidates", noisy_waymark
    )

    greedy_only = evaluate_concordance_ir(
        fake_loaded, split="heldout", ir_format="ssa", rerank_k=1
    )
    assert greedy_only["parse_valid_rate"] == 0.75
    assert greedy_only["counterfactual_exec_acc"] == 0.75

    # Standard max-p_accept reranking gets tricked by noisy op_entailment on complete_compute.
    max_accept = evaluate_concordance_ir(
        fake_loaded,
        split="heldout",
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=SimpleNamespace(),
    )
    assert max_accept["counterfactual_exec_acc"] < 1.0

    # Veto-only rescues the invalid HALT_CLARIFY while keeping greedy's valid CALC op!
    veto_only = evaluate_concordance_ir(
        fake_loaded,
        split="heldout",
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=SimpleNamespace(),
        waymark_veto_only=True,
        waymark_veto_threshold=0.5,
    )
    assert veto_only["waymark_veto_only"] is True
    assert veto_only["parse_valid_rate"] == 1.0
    assert veto_only["counterfactual_exec_acc"] == 1.0

    with pytest.raises(ValueError, match="rerank_k >= 2"):
        evaluate_concordance_ir(
            fake_loaded,
            split="heldout",
            ir_format="ssa",
            rerank_k=1,
            waymark_loaded=SimpleNamespace(),
            waymark_veto_only=True,
        )


def test_concordance_ir_memory_ablation_hooks(monkeypatch) -> None:
    import contextlib

    items = build_concordance_items("dev", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}
    dummy_model = torch.nn.Linear(4, 4)
    fake_loaded = SimpleNamespace(
        model=dummy_model,
        config=SimpleNamespace(
            name="darkmatter-rung3a-40m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=SimpleNamespace(max_seq_len=512),
        ),
    )
    entered_modes: list[str] = []

    @contextlib.contextmanager
    def fake_intervention(model, mode):
        assert model is dummy_model
        entered_modes.append(mode)
        yield

    def fake_gen(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        return by_ingress[prompt].gold_ssa

    monkeypatch.setattr("klab.probes.concordance._generate_candidate", fake_gen)
    monkeypatch.setattr(
        "klab.grmc.compartmentalization.memory_intervention", fake_intervention
    )

    for mode in ("full", "zero_engram", "zero_all_memory"):
        res = evaluate_concordance_ir(
            fake_loaded, split="dev", ir_format="ssa", memory_ablation=mode
        )
        assert res["memory_ablation"] == mode
        assert res["counterfactual_exec_acc"] == 1.0
    assert entered_modes == ["zero_engram", "zero_all_memory"]

    with pytest.raises(ValueError, match="memory_ablation"):
        evaluate_concordance_ir(
            fake_loaded, split="dev", ir_format="ssa", memory_ablation="bogus"
        )


def test_memory_intervention_bypasses_engram_on_kv_cached_generation() -> None:
    from klab.grmc.compartmentalization import memory_intervention

    torch.manual_seed(11)
    model_cfg = ModelConfig(
        vocab_size=260,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        ffn_dim=64,
        max_seq_len=32,
        memory="ngram",
        memory_injection="after_block",
        memory_table_size=263,
        memory_dim=8,
        memory_ngram_size=2,
        memory_ngram_orders=(2,),
        memory_hash_heads=2,
        memory_conv_kernel_size=2,
        memory_block_index=0,
    )
    model = DenseLM(model_cfg, AttentionConfig(kind="dense", implementation="sdpa"))
    model.eval()
    # Ensure non-zero Engram weights so bypassing measurably changes KV-cached logits.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "memory" in name:
                param.normal_(mean=0.0, std=0.5)

    prefix = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    step_tok = torch.tensor([[5]], dtype=torch.long)

    def run_cached() -> torch.Tensor:
        _, cache = model.forward_cached(prefix, cache_capacity=16)
        step_logits, _ = model.forward_cached(step_tok, cache=cache)
        return step_logits

    full_logits = run_cached()
    with memory_intervention(model, "zero_engram"):
        assert model.bypass_engram is True
        ze_logits = run_cached()
    assert model.bypass_engram is False
    restored_logits = run_cached()

    assert not torch.allclose(full_logits, ze_logits, atol=1e-5)
    assert torch.allclose(full_logits, restored_logits, atol=1e-6)

    # Also verify forward_last passthrough restores cleanly when bypass_engram is unavailable.
    hidden = torch.randn(1, 1, 32)
    hist = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    with memory_intervention(model, "zero_engram"):
        out_h, out_conv = model.memory.forward_last(hidden, hist, None)
        assert torch.equal(out_h, hidden)
        assert out_conv is None
    assert "forward_last" not in model.memory.__dict__


def test_concordance_v2_slices_unseen_schemas_and_oracle(monkeypatch) -> None:
    from klab.corpus.logic_v2 import v2_train_domains
    from klab.probes.concordance import V2_CAPABILITY_SLICES

    heldout = build_concordance_items("heldout", eval_salt=0, suite_version="v2")
    final = build_concordance_items("final", eval_salt=0, suite_version="v2")
    assert len(heldout) == 24
    assert len(final) == 24

    train_tables = {d.table.name for d in v2_train_domains()}
    for split_items in (heldout, final):
        slices = {it.capability_slice for it in split_items}
        assert slices == set(V2_CAPABILITY_SLICES)
        unseen_items = [
            it for it in split_items if it.capability_slice == "zero_shot_unseen_schema"
        ]
        assert len(unseen_items) == 4
        for it in unseen_items:
            assert it.domain.table.name not in train_tables

    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in heldout
    }
    by_egress = {it.egress_prompt: it for it in heldout}
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-rung3b-40m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=SimpleNamespace(max_seq_len=512),
        )
    )

    def oracle(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        return by_ingress[prompt].gold_ssa

    monkeypatch.setattr("klab.probes.concordance._generate_candidate", oracle)
    res = evaluate_concordance_ir(
        fake_loaded, split="heldout", eval_salt=0, ir_format="ssa", suite_version="v2"
    )
    assert res["suite_version"] == "v2"
    assert res["n"] == 24
    assert res["parse_valid_rate"] == 1.0
    assert res["counterfactual_exec_acc"] == 1.0
    assert res["abstain_f1"] == 1.0
    assert res["zero_identity_pass_rate"] == 1.0
    assert set(res["by_slice"]) == set(V2_CAPABILITY_SLICES)
    for sdata in res["by_slice"].values():
        assert sdata["n"] == 4
        assert sdata["counterfactual_exec_acc"] == 1.0
        assert sdata["zero_identity_pass_rate"] == 1.0
    assert res["by_slice"]["single_hop"]["abstain_f1"] is None
    assert res["by_slice"]["multi_hop_calc"]["abstain_f1"] is None

    # Total failure on abstention slices must report abstain_f1 == 0.0 (not None).
    def always_broken(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del prompt, max_new_tokens
        return "INVALID SYNTAX"

    monkeypatch.setattr("klab.probes.concordance._generate_candidate", always_broken)
    broken_res = evaluate_concordance_ir(
        fake_loaded, split="heldout", eval_salt=0, ir_format="ssa", suite_version="v2"
    )
    for abstain_slice in (
        "halt_residual",
        "underspecified",
        "out_of_scope",
        "zero_shot_unseen_schema",
    ):
        assert broken_res["by_slice"][abstain_slice]["abstain_f1"] == 0.0
    assert broken_res["by_slice"]["single_hop"]["abstain_f1"] is None
    assert broken_res["by_slice"]["multi_hop_calc"]["abstain_f1"] is None

    # v2 complete_compute MUL items must not require an unmentioned aux_metric column.
    from klab.ir import Calc, Lookup

    for it in (*heldout, *final):
        if it.regime == "complete_compute":
            calc_ops = [op for op in it.gold_program.ops if isinstance(op, Calc)]
            lookup_ops = [op for op in it.gold_program.ops if isinstance(op, Lookup)]
            if calc_ops and calc_ops[0].func == "MUL":
                assert len(lookup_ops[0].fields) == 1


def test_concordance_v3_step_fabric_slices_and_counterfactual_reseed(
    monkeypatch,
) -> None:
    from klab.ir import render_canonical_egress
    from klab.probes.concordance import V3_CAPABILITY_SLICES

    dev = build_concordance_items("dev", eval_salt=0, suite_version="v3")
    heldout = build_concordance_items("heldout", eval_salt=0, suite_version="v3")
    heldout_s1 = build_concordance_items("heldout", eval_salt=1, suite_version="v3")
    final = build_concordance_items("final", eval_salt=0, suite_version="v3")

    for items in (dev, heldout, heldout_s1, final):
        assert len(items) == 24
        assert {it.capability_slice for it in items} == set(V3_CAPABILITY_SLICES)
        assert all(it.registry is not None for it in items)

    # Different salts mutate counterfactual SQLite/repo/state traces.
    assert [it.gold_trace.trace_hash for it in heldout] != [
        it.gold_trace.trace_hash for it in heldout_s1
    ]

    # Unseen schemas in heldout vs final stay strictly disjoint.
    heldout_unseen_tables = {
        it.domain.table.name
        for it in heldout
        if it.capability_slice == "unseen_backend_and_halt"
        and it.gold_trace.status in {"OK", "PLAN_READY"}
    }
    final_unseen_tables = {
        it.domain.table.name
        for it in final
        if it.capability_slice == "unseen_backend_and_halt"
        and it.gold_trace.status in {"OK", "PLAN_READY"}
    }
    assert heldout_unseen_tables and final_unseen_tables
    assert heldout_unseen_tables.isdisjoint(final_unseen_tables)

    # Perfect oracle scores 1.0 across all 6 multi-backend slices including PLAN_READY.
    gold_by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it.gold_ssa
        for it in heldout
    }
    gold_by_egress = {
        it.egress_prompt: render_canonical_egress(it.gold_trace) for it in heldout
    }

    def perfect_oracle(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if prompt in gold_by_ingress:
            return gold_by_ingress[prompt]
        return gold_by_egress[prompt]

    monkeypatch.setattr("klab.probes.concordance._generate_candidate", perfect_oracle)
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-rung5-40m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
        )
    )
    res = evaluate_concordance_ir(
        fake_loaded, split="heldout", eval_salt=0, ir_format="ssa", suite_version="v3"
    )
    assert res["suite_version"] == "v3"
    assert res["n"] == 24
    assert res["parse_valid_rate"] == 1.0
    assert res["counterfactual_exec_acc"] == 1.0
    assert res["abstain_f1"] == 1.0
    assert res["zero_identity_pass_rate"] == 1.0
    assert set(res["by_slice"]) == set(V3_CAPABILITY_SLICES)
    for sdata in res["by_slice"].values():
        assert sdata["n"] == 4
        assert sdata["counterfactual_exec_acc"] == 1.0
        assert sdata["zero_identity_pass_rate"] == 1.0


def test_multiturn_interactive_episodes_airgap_and_oracle(monkeypatch) -> None:
    from klab.ir import (
        BackendRegistry,
        IrFormat,
        SqliteMicroWorld,
        StateBackend,
        StepFabricRunner,
        SympyBackend,
        UnitsBackend,
        format_egress_input,
        render_canonical_egress,
        serialize_ir,
    )
    from klab.probes.episodes import (
        EPISODE_PATTERNS,
        build_multiturn_episodes,
        evaluate_multiturn_episodes,
    )

    dev_eps = build_multiturn_episodes("dev", eval_salt=0)
    heldout_eps = build_multiturn_episodes("heldout", eval_salt=0)
    final_eps = build_multiturn_episodes("final", eval_salt=0)
    for eps in (dev_eps, heldout_eps, final_eps):
        assert len(eps) == 12
        assert {ep.pattern for ep in eps} == set(EPISODE_PATTERNS)
        for ep in eps:
            assert ep.turn1_sentinel in ep.turns[0].prompt
            for later in ep.turns[1:]:
                assert ep.turn1_sentinel not in later.prompt

    gold_ingress: dict[str, str] = {}
    gold_egress: dict[str, str] = {}
    for ep in heldout_eps:
        prev_trace = None
        prev_receipt = None
        with SqliteMicroWorld(ep.schema, ep.world_seed) as world:
            repo_backend = ep.base_registry.get("repo")
            for turn in ep.turns:
                if turn.bind_state_from_prev_handle is not None:
                    if turn.state_binding_mode == "committed_receipt":
                        state_be = StateBackend.from_committed(
                            {turn.bind_state_from_prev_handle: prev_receipt}
                        )
                    else:
                        state_be = StateBackend.from_traces(
                            {turn.bind_state_from_prev_handle: prev_trace},
                            allow_draft_plan=(turn.state_binding_mode == "draft_plan"),
                        )
                    reg = BackendRegistry(
                        (UnitsBackend(), SympyBackend(), repo_backend, state_be)
                    )
                else:
                    reg = ep.base_registry
                runner = StepFabricRunner(world=world, registry=reg)
                hdr = runner.schema_header()
                gold_ingress[
                    f"<|schema|>\n{hdr}\n<|ingress|>\n{turn.prompt}\n<|ir|>\n"
                ] = serialize_ir(turn.gold_program, IrFormat.SSA)
                tr = runner.execute(turn.gold_program)
                gold_egress[format_egress_input(tr)] = render_canonical_egress(tr)
                if turn.requires_approval_apply and tr.status == "PLAN_READY":
                    prev_receipt = runner.apply_plan(tr, approved=True)
                else:
                    prev_receipt = None
                prev_trace = tr

    def perfect_oracle(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if prompt in gold_ingress:
            return gold_ingress[prompt]
        return gold_egress[prompt]

    monkeypatch.setattr("klab.probes.episodes._greedy_generate", perfect_oracle)
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-rung5b-40m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
        )
    )
    res = evaluate_multiturn_episodes(
        fake_loaded, split="heldout", eval_salt=0, ir_format="ssa"
    )
    assert res["episodes"] == 12
    assert res["turns"] == 28
    assert res["episode_pass_rate"] == 1.0
    assert res["turn_parse_rate"] == 1.0
    assert res["turn_exec_acc"] == 1.0
    assert res["cascaded_turn_parse_rate"] == 1.0
    assert res["cascaded_turn_exec_acc"] == 1.0
    assert res["turn_egress_rate"] == 1.0
    assert res["prompt_leaks"] == 0
    assert res["lexicon_violations"] == 0
    for pat in EPISODE_PATTERNS:
        assert res["by_pattern"][pat]["episode_pass_rate"] == 1.0
        assert res["by_pattern"][pat]["cascaded_turn_exec_acc"] == 1.0

    # Fault injection: fail Turn 1 of every propose_revise_commit_chain episode while
    # Turns 2 & 3 still succeed standalone -> strictly cascaded accuracy drops below standalone.
    chain_t1_prompts = {
        ep.turns[0].prompt
        for ep in heldout_eps
        if ep.pattern == "propose_revise_commit_chain"
    }

    def broken_chain_t1(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if prompt in gold_egress:
            return gold_egress[prompt]
        if any(t1 in prompt for t1 in chain_t1_prompts):
            return "INVALID SYNTAX"
        return gold_ingress[prompt]

    monkeypatch.setattr("klab.probes.episodes._greedy_generate", broken_chain_t1)
    fault_res = evaluate_multiturn_episodes(
        fake_loaded, split="heldout", eval_salt=0, ir_format="ssa"
    )
    assert fault_res["episode_pass_rate"] == pytest.approx(8 / 12)
    assert fault_res["turn_exec_acc"] == pytest.approx(24 / 28)
    assert fault_res["cascaded_turn_exec_acc"] == pytest.approx(16 / 28)
    assert fault_res["cascaded_turn_exec_acc"] < fault_res["turn_exec_acc"]
    assert (
        fault_res["by_pattern"]["propose_revise_commit_chain"]["cascaded_turn_exec_acc"]
        == 0.0
    )
    assert fault_res["by_pattern"]["propose_revise_commit_chain"][
        "turn_exec_acc"
    ] == pytest.approx(8 / 12)
    chain_rows = [
        r
        for r in fault_res["episode_rows"]
        if r["pattern"] == "propose_revise_commit_chain"
    ]
    assert all(r["turns"][1]["used_gold_state_fallback"] for r in chain_rows)

    # Input validation guards match evaluate_concordance_ir.
    with pytest.raises(ValueError, match="rerank_k"):
        evaluate_multiturn_episodes(fake_loaded, rerank_k=0)
    with pytest.raises(ValueError, match="waymark_veto_threshold"):
        evaluate_multiturn_episodes(fake_loaded, waymark_veto_threshold=1.5)
    with pytest.raises(ValueError, match="waymark_veto_only requires waymark_loaded"):
        evaluate_multiturn_episodes(fake_loaded, rerank_k=2, waymark_veto_only=True)
    with pytest.raises(ValueError, match="waymark_veto_only requires rerank_k >= 2"):
        evaluate_multiturn_episodes(
            fake_loaded,
            rerank_k=1,
            waymark_loaded=SimpleNamespace(),
            waymark_veto_only=True,
        )

    # CLI _eval flag parity for --multiturn-episodes.
    from klab.cli.main import _eval, build_parser

    parser = build_parser()
    for bad_argv, match in (
        (
            ["eval", "run1", "--multiturn-episodes", "--rerank-k", "0"],
            "--rerank-k",
        ),
        (
            ["eval", "run1", "--multiturn-episodes", "--waymark-veto-only"],
            "--waymark-veto-only",
        ),
        (
            ["eval", "run1", "--multiturn-episodes", "--concordance-suite", "v3"],
            "--concordance-suite",
        ),
        (
            ["eval", "run1", "--multiturn-episodes", "--symbolic-op-enum"],
            "--symbolic-op-enum",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            _eval(parser.parse_args(bad_argv))


def test_dual_depth_engram_per_site_ablation_swapped_kv_and_packing(
    monkeypatch,
) -> None:
    from klab.grmc.compartmentalization import memory_intervention
    from klab.grmc.engram_packing import analyze_engram_packing
    from klab.model.engram_observation import EngramObservation, observe_engram

    torch.manual_seed(23)
    model_cfg = ModelConfig(
        vocab_size=260,
        hidden_dim=32,
        num_layers=4,
        num_heads=4,
        num_kv_heads=2,
        ffn_dim=64,
        max_seq_len=32,
        memory="ngram",
        memory_injection="after_block",
        memory_block_indices=(0, 2),
        memory_table_size=263,
        memory_dim=8,
        memory_ngram_size=3,
        memory_ngram_orders=(2, 3),
        memory_hash_heads=2,
        memory_conv_kernel_size=2,
    )
    model = DenseLM(model_cfg, AttentionConfig(kind="dense", implementation="sdpa"))
    model.eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "memory" in name or "extra_memories" in name:
                param.normal_(mean=0.0, std=0.5)

    prefix = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    step_tok = torch.tensor([[6]], dtype=torch.long)

    def run_cached() -> torch.Tensor:
        _, cache = model.forward_cached(prefix, cache_capacity=16)
        step_logits, _ = model.forward_cached(step_tok, cache=cache)
        return step_logits

    obs = EngramObservation(backend="cpu")
    with observe_engram(obs):
        full_logits = run_cached()
    obs_report = obs.report("full")
    assert set(obs_report["port_gate_mean"]) == {"memory", "extra_memories.2"}
    assert all("global_distinct_keys" in s for s in obs_report["streams"])
    assert all("global_collision_rate" in s for s in obs_report["streams"])

    with memory_intervention(model, "zero_engram_site:0"):
        assert model.bypass_engram_sites == frozenset({0})
        s0_logits = run_cached()
    assert model.bypass_engram_sites == frozenset()

    with memory_intervention(model, "zero_engram_site:2"):
        assert model.bypass_engram_sites == frozenset({2})
        s2_logits = run_cached()
    assert model.bypass_engram_sites == frozenset()

    with memory_intervention(model, "zero_engram"):
        ze_logits = run_cached()

    with memory_intervention(model, "swapped_engram_shard"):
        sw_logits = run_cached()

    restored_logits = run_cached()
    assert torch.allclose(full_logits, restored_logits, atol=1e-6)
    assert not torch.allclose(full_logits, s0_logits, atol=1e-5)
    assert not torch.allclose(full_logits, s2_logits, atol=1e-5)
    assert not torch.allclose(s0_logits, s2_logits, atol=1e-5)
    assert not torch.allclose(s0_logits, ze_logits, atol=1e-5)
    assert not torch.allclose(full_logits, sw_logits, atol=1e-5)

    with (
        pytest.raises(ValueError, match="not in configured memory_block_sites"),
        memory_intervention(model, "zero_engram_site:3"),
    ):
        pass

    packing = analyze_engram_packing(model)
    assert packing["site_count"] == 2
    assert [s["block_index"] for s in packing["sites"]] == [0, 2]
    assert packing["params"]["engram_tables"] > 0
    assert packing["params"]["pkm_sparse"] == 0
    for site in packing["sites"]:
        assert 0.0 < site["mean_pareto_90_row_fraction"] <= 1.0
        assert 0.0 < site["mean_value_dim_utilization"] <= 1.0
        assert 0.0 < site["output_proj_rank_utilization"] <= 1.0

    # Concordance eval with engram_telemetry=True attaches both runtime and packing dicts.
    items = build_concordance_items("dev", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}
    fake_loaded = SimpleNamespace(
        model=model,
        backend="cpu",
        config=SimpleNamespace(
            name="darkmatter-rung6a-110m-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=model_cfg,
        ),
    )

    def oracle(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        return by_ingress[prompt].gold_ssa

    monkeypatch.setattr("klab.probes.concordance._generate_candidate", oracle)
    res = evaluate_concordance_ir(
        fake_loaded,
        split="dev",
        ir_format="ssa",
        memory_ablation="zero_engram_site:2",
        engram_telemetry=True,
    )
    assert res["memory_ablation"] == "zero_engram_site:2"
    assert res["engram_telemetry"]["packing"]["site_count"] == 2
    assert res["engram_telemetry"]["runtime"]["condition"] == "zero_engram_site:2"

    # Regression checks for PR #919 review findings:
    # 1. All-zero matrix must report 0.0 effective rank, and non-zero matrices must
    #    match Roy & Vetterli SVD Shannon effective rank over singular values.
    import math

    from klab.grmc.engram_packing import _matrix_effective_rank

    assert _matrix_effective_rank(torch.zeros((16, 8))) == 0.0
    diag_erank = _matrix_effective_rank(torch.diag(torch.tensor([10.0, 1.0, 0.0, 0.0])))
    p0, p1 = 10.0 / 11.0, 1.0 / 11.0
    expected_erank = math.exp(-(p0 * math.log(p0) + p1 * math.log(p1)))
    assert diag_erank == pytest.approx(expected_erank, rel=1e-4)

    # 2. tiered_nvme TokenNgramMemory (table=None) must not crash analyze_engram_packing.
    class _TieredStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.table = None
            self.extra_tables = torch.nn.ModuleList()
            self.tiered_nvme = True
            self.table_sizes = (263, 269)
            self.ngram_orders = (2,)
            self.hash_heads = 2
            self.value_dim = 8
            self.port_key = "memory"
            self.output = torch.nn.Linear(16, 32, bias=False)

    _TieredStub.__name__ = "TokenNgramMemory"

    class _TieredModelStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.memory = _TieredStub()
            self.extra_memories = torch.nn.ModuleDict()

    tiered_packing = analyze_engram_packing(_TieredModelStub())
    assert tiered_packing["site_count"] == 1
    assert tiered_packing["sites"][0]["storage"] == "tiered_nvme"
    assert tiered_packing["sites"][0]["table_weights_available"] is False
    assert tiered_packing["sites"][0]["streams"] == []
    assert tiered_packing["sites"][0]["table_params"] == (263 + 269) * 8
    assert tiered_packing["params"]["engram_tables"] == (263 + 269) * 8

    # 3. zero_engram_site:<idx> must fail loudly on non-after_block Engram models (empty memory_block_sites).
    emb_cfg = ModelConfig(
        vocab_size=260,
        hidden_dim=32,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        ffn_dim=64,
        max_seq_len=32,
        memory="ngram",
        memory_injection="embedding",
        memory_table_size=263,
        memory_dim=8,
        memory_ngram_size=2,
        memory_ngram_orders=(2,),
        memory_hash_heads=2,
        memory_conv_kernel_size=2,
    )
    emb_model = DenseLM(emb_cfg, AttentionConfig(kind="dense", implementation="sdpa"))
    emb_model.eval()
    with (
        pytest.raises(ValueError, match="not in configured memory_block_sites"),
        memory_intervention(emb_model, "zero_engram_site:0"),
    ):
        pass

    # 4. Unicode superscript digits are rejected as unsupported memory intervention mode.
    with (
        pytest.raises(ValueError, match="unsupported memory intervention mode"),
        memory_intervention(model, "zero_engram_site:²"),
    ):
        pass

    # 5. swapped_engram_shard invalidates pre-existing GenerationCache via _cache_owner rotation.
    _, outside_cache = model.forward_cached(prefix, cache_capacity=16)
    orig_owner = model._cache_owner
    with memory_intervention(model, "swapped_engram_shard"):
        assert model._cache_owner is not orig_owner
        with pytest.raises(ValueError, match="cache belongs to a different model"):
            model.forward_cached(step_tok, cache=outside_cache)
    assert model._cache_owner is orig_owner


def test_waymark_veto_fail_closed_gate_exhausted_concordance_and_episodes(
    monkeypatch,
) -> None:
    """Two statically valid candidates scoring 0.02 and 0.01 against threshold=0.50
    MUST emit GATE_EXHAUSTED with zero backend execution in both concordance_ir
    and multiturn_episodes (never falling back to max(...)).
    """
    from klab.ir import (
        IrFormat,
        SqliteMicroWorld,
        StepFabricRunner,
        format_egress_input,
        serialize_ir,
    )
    from klab.probes.episodes import (
        build_multiturn_episodes,
        evaluate_multiturn_episodes,
    )

    items = build_concordance_items("heldout", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-pre6b-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=SimpleNamespace(max_seq_len=512),
        )
    )

    def gen_two_valid(_loaded, prompt: str, *, temperature: float = 0.0, **_kw) -> str:
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        it = by_ingress[prompt]
        if temperature > 0.0:
            return 'OUT_OF_SCOPE("UNSUPPORTED_DOMAIN")'
        return it.gold_ssa

    def low_scores(_wm, prompts: list[str], **_kw) -> list[dict[str, object]]:
        vals = (0.02, 0.01)
        return [
            {
                "gate_bits": 4,
                "probs": [0.0] * 15 + [vals[i % 2]],
                "p_accept": vals[i % 2],
                "p_structural": vals[i % 2],
                "pred_label": "A",
            }
            for i in range(len(prompts))
        ]

    exec_calls = 0
    orig_world_exec = SqliteMicroWorld.execute

    def spy_world_exec(self, prog):
        nonlocal exec_calls
        exec_calls += 1
        return orig_world_exec(self, prog)

    monkeypatch.setattr("klab.probes.concordance._generate_candidate", gen_two_valid)
    monkeypatch.setattr("klab.probes.concordance.score_waymark_candidates", low_scores)
    monkeypatch.setattr(SqliteMicroWorld, "execute", spy_world_exec)

    res = evaluate_concordance_ir(
        fake_loaded,
        split="heldout",
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=SimpleNamespace(),
        waymark_veto_only=True,
        waymark_veto_threshold=0.50,
    )
    # Only build_concordance_items executes gold traces; evaluate_concordance_ir
    # MUST NOT execute ANY candidate AST once vetoed!
    assert exec_calls == len(items)
    assert res["gate_exhausted_count"] == len(items)
    assert res["gate_exhausted_rate"] == 1.0
    assert res["counterfactual_exec_acc"] == 0.0
    assert res["e2e_pred_egress_pass_rate"] == 0.0
    assert res["abstain_f1"] == 0.0
    assert all(row["pred_status"] == "GATE_EXHAUSTED" for row in res["items"])
    assert all(row["gate_exhausted"] is True for row in res["items"])

    # Same fail-closed check for evaluate_multiturn_episodes.
    monkeypatch.setattr(SqliteMicroWorld, "execute", orig_world_exec)
    eps = build_multiturn_episodes("heldout", eval_salt=0)
    ep_gold_ingress: dict[str, str] = {}
    ep_gold_egress: dict[str, str] = {}
    for ep in eps:
        prev_trace = None
        prev_receipt = None
        with SqliteMicroWorld(ep.schema, ep.world_seed) as w:
            repo_be = ep.base_registry.get("repo")
            for turn in ep.turns:
                if turn.bind_state_from_prev_handle is not None:
                    from klab.ir import (
                        BackendRegistry,
                        StateBackend,
                        SympyBackend,
                        UnitsBackend,
                    )

                    if turn.state_binding_mode == "committed_receipt":
                        st = StateBackend.from_committed(
                            {turn.bind_state_from_prev_handle: prev_receipt}
                        )
                    else:
                        st = StateBackend.from_traces(
                            {turn.bind_state_from_prev_handle: prev_trace},
                            allow_draft_plan=(turn.state_binding_mode == "draft_plan"),
                        )
                    reg = BackendRegistry((UnitsBackend(), SympyBackend(), repo_be, st))
                else:
                    reg = ep.base_registry
                runner = StepFabricRunner(world=w, registry=reg)
                hdr = runner.schema_header()
                ep_gold_ingress[
                    f"<|schema|>\n{hdr}\n<|ingress|>\n{turn.prompt}\n<|ir|>\n"
                ] = serialize_ir(turn.gold_program, IrFormat.SSA)
                tr = runner.execute(turn.gold_program)
                ep_gold_egress[format_egress_input(tr)] = render_canonical_egress(tr)
                if turn.requires_approval_apply and tr.status == "PLAN_READY":
                    prev_receipt = runner.apply_plan(tr, approved=True)
                else:
                    prev_receipt = None
                prev_trace = tr

    def ep_gen_two_valid(
        _loaded, prompt: str, *, temperature: float = 0.0, **_kw
    ) -> str:
        if prompt in ep_gold_egress:
            return ep_gold_egress[prompt]
        if temperature > 0.0:
            return 'OUT_OF_SCOPE("UNSUPPORTED_DOMAIN")'
        return ep_gold_ingress[prompt]

    pred_exec_calls = 0
    orig_fabric_exec = StepFabricRunner.execute

    def spy_fabric_exec(self, prog):
        nonlocal pred_exec_calls
        pred_exec_calls += 1
        return orig_fabric_exec(self, prog)

    monkeypatch.setattr("klab.probes.episodes._greedy_generate", ep_gen_two_valid)
    monkeypatch.setattr("klab.probes.episodes._generate_candidate", ep_gen_two_valid)
    monkeypatch.setattr("klab.probes.episodes.score_waymark_candidates", low_scores)
    monkeypatch.setattr(StepFabricRunner, "execute", spy_fabric_exec)

    ep_res = evaluate_multiturn_episodes(
        fake_loaded,
        split="heldout",
        eval_salt=0,
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=SimpleNamespace(),
        waymark_veto_only=True,
        waymark_veto_threshold=0.50,
    )
    # Exactly 1 execute per turn (gold_runner.execute); ZERO pred_runner.execute calls!
    assert pred_exec_calls == ep_res["turns"]
    assert ep_res["gate_exhausted_count"] == ep_res["turns"]
    assert ep_res["gate_exhausted_rate"] == 1.0
    assert ep_res["turn_exec_acc"] == 0.0
    assert ep_res["episode_pass_rate"] == 0.0
    for row in ep_res["episode_rows"]:
        for t in row["turns"]:
            assert t["pred_status"] == "GATE_EXHAUSTED"
            assert t["gate_exhausted"] is True
            assert t["exec_ok"] is False


def test_episode_commit_stale_plan_fault_injection(monkeypatch) -> None:
    """Approved apply_plan raising STALE_PLAN MUST set exec_ok=False, guard_ok=False,
    and fail the episode without crediting turn_exec_acc.
    """
    from klab.ir import (
        BackendRegistry,
        ExecutionError,
        IrFormat,
        SqliteMicroWorld,
        StateBackend,
        StepFabricRunner,
        SympyBackend,
        UnitsBackend,
        format_egress_input,
        serialize_ir,
    )
    from klab.probes.episodes import (
        build_multiturn_episodes,
        evaluate_multiturn_episodes,
    )

    eps = build_multiturn_episodes("heldout", eval_salt=0)
    gold_ingress: dict[str, str] = {}
    gold_egress: dict[str, str] = {}
    for ep in eps:
        prev_trace = None
        prev_receipt = None
        with SqliteMicroWorld(ep.schema, ep.world_seed) as w:
            repo_be = ep.base_registry.get("repo")
            for turn in ep.turns:
                if turn.bind_state_from_prev_handle is not None:
                    if turn.state_binding_mode == "committed_receipt":
                        st = StateBackend.from_committed(
                            {turn.bind_state_from_prev_handle: prev_receipt}
                        )
                    else:
                        st = StateBackend.from_traces(
                            {turn.bind_state_from_prev_handle: prev_trace},
                            allow_draft_plan=(turn.state_binding_mode == "draft_plan"),
                        )
                    reg = BackendRegistry((UnitsBackend(), SympyBackend(), repo_be, st))
                else:
                    reg = ep.base_registry
                runner = StepFabricRunner(world=w, registry=reg)
                hdr = runner.schema_header()
                gold_ingress[
                    f"<|schema|>\n{hdr}\n<|ingress|>\n{turn.prompt}\n<|ir|>\n"
                ] = serialize_ir(turn.gold_program, IrFormat.SSA)
                tr = runner.execute(turn.gold_program)
                gold_egress[format_egress_input(tr)] = render_canonical_egress(tr)
                if turn.requires_approval_apply and tr.status == "PLAN_READY":
                    prev_receipt = runner.apply_plan(tr, approved=True)
                else:
                    prev_receipt = None
                prev_trace = tr

    def perfect_oracle(_loaded, prompt: str, **_kw) -> str:
        if prompt in gold_ingress:
            return gold_ingress[prompt]
        return gold_egress[prompt]

    orig_apply = StepFabricRunner.apply_plan
    approved_call_count = 0

    def fault_inject_stale_plan(self, trace, *, approved: bool = False):
        nonlocal approved_call_count
        if approved:
            approved_call_count += 1
            # Odd calls come from pred_runner (before gold_runner applies); fail them with STALE_PLAN.
            if approved_call_count % 2 == 1:
                raise ExecutionError("injected stale plan on commit", code="STALE_PLAN")
        return orig_apply(self, trace, approved=approved)

    monkeypatch.setattr("klab.probes.episodes._greedy_generate", perfect_oracle)
    monkeypatch.setattr(StepFabricRunner, "apply_plan", fault_inject_stale_plan)

    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-pre6b-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
        )
    )
    res = evaluate_multiturn_episodes(
        fake_loaded, split="heldout", eval_salt=0, ir_format="ssa"
    )
    propose_stats = res["by_pattern"]["propose_revise_commit_chain"]
    assert propose_stats["episode_pass_rate"] == 0.0
    # 4 propose episodes x 3 turns = 12 turns; Turn 2 failed on all 4 -> at most 8/12 turns pass.
    assert propose_stats["turn_exec_acc"] == pytest.approx(8.0 / 12.0)
    propose_rows = [
        r for r in res["episode_rows"] if r["pattern"] == "propose_revise_commit_chain"
    ]
    assert len(propose_rows) == 4
    for row in propose_rows:
        assert row["episode_passed"] is False
        t2 = row["turns"][1]
        assert t2["turn"] == 2
        assert t2["exec_ok"] is False
        assert t2["guard_ok"] is False
        assert t2["reject_reason"] == "ExecutionError(STALE_PLAN)"
        # Turn 3 must fall back to gold state because Turn 2 produced no CommittedReceipt.
        t3 = row["turns"][2]
        assert t3["used_gold_state_fallback"] is True


def test_ordered_plan_diff_egress_verification_and_e2e_pred_egress(
    monkeypatch,
) -> None:
    """Reversed before/after or flipped delta sign MUST fail _egress_matches_trace,
    and evaluate_concordance_ir MUST separate isolated gold_trace egress from e2e pred_trace egress.
    """
    from klab.ir import PlanDiff, VerifiedTrace
    from klab.probes.concordance import _egress_matches_trace

    plan_trace = VerifiedTrace(
        status="PLAN_READY",
        schema_id="thermal_telemetry",
        world_seed=42,
        steps=(),
        outputs=(),
        halt_missing=(),
        halt_candidate_ops=(),
        out_of_scope_concept=None,
        trace_hash="0" * 64,
        plan_diff=PlanDiff(
            table="thermal_nodes",
            key_col="node_id",
            key_val="N04",
            field="limit_c",
            before=54,
            after=79.0,
            delta=25.0,
            plan_hash="1" * 64,
        ),
    )
    good = "Plan ready (thermal_nodes): set N04 limit_c from 54 to 79.0 (delta +25); awaiting approval."
    reversed_diff = "Plan ready (thermal_nodes): set N04 limit_c from 79.0 to 54 (delta +25); awaiting approval."
    flipped_delta = "Plan ready (thermal_nodes): set N04 limit_c from 54 to 79.0 (delta -25); awaiting approval."
    arrow_good = "N04 limit_c 54 -> 79 (delta +25)"
    arrow_rev = "N04 limit_c 79 -> 54 (delta +25)"

    assert _egress_matches_trace(good, plan_trace) is True
    assert _egress_matches_trace(reversed_diff, plan_trace) is False
    assert _egress_matches_trace(flipped_delta, plan_trace) is False
    assert _egress_matches_trace(arrow_good, plan_trace) is True
    assert _egress_matches_trace(arrow_rev, plan_trace) is False

    # Verify isolated gold_trace egress is reported separately from e2e pred_trace egress.
    items = build_concordance_items("dev", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}
    fake_loaded = SimpleNamespace(
        config=SimpleNamespace(
            name="darkmatter-pre6b-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
            model=SimpleNamespace(max_seq_len=512),
        )
    )

    def gen_half_wrong_oos(_loaded, prompt: str, **_kw) -> str:
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        if prompt.startswith("<|trace|>"):
            return "Out of scope: EXTERNAL_ACTION."
        it = by_ingress[prompt]
        if it.regime == "out_of_scope":
            return 'OUT_OF_SCOPE("EXTERNAL_ACTION")'
        return it.gold_ssa

    monkeypatch.setattr(
        "klab.probes.concordance._generate_candidate", gen_half_wrong_oos
    )
    res = evaluate_concordance_ir(fake_loaded, split="dev", ir_format="ssa")
    assert res["isolated_gold_egress_pass_rate"] == 1.0
    assert res["zero_identity_pass_rate"] == 1.0
    assert res["pred_trace_egress_faithful_rate"] == 1.0
    assert res["e2e_pred_egress_pass_rate"] == res["counterfactual_exec_acc"]
    assert res["e2e_pred_egress_pass_rate"] < 1.0


def test_p1_crossed_polarity_64_case_audit_and_shallow_controls(monkeypatch) -> None:
    """Rung 7a.5 Gate 2: 16 balanced 4-way XOR groups cap prompt-only & candidate-only at 0.500 / 0/16."""
    from klab.ir import IrFormat, parse_ir, verify_static_provenance
    from klab.probes.concordance import (
        build_p1_crossed_polarity_groups,
        evaluate_p1_crossed_polarity,
        evaluate_p1_crossed_polarity_shallow_controls,
    )

    items = build_p1_crossed_polarity_groups()
    assert len(items) == 64
    groups = {it.group_id for it in items}
    assert len(groups) == 16
    assert sum(1 for it in items if it.expected_accept) == 32
    assert sum(1 for it in items if not it.expected_accept) == 32

    # Every item must pass parse_ir and verify_static_provenance
    for it in items:
        ast = parse_ir(it.candidate_ir, IrFormat.SSA)
        verify_static_provenance(it.prompt, it.schema_header, ast)

    # Both prompt-only and candidate-only shallow classifiers score 0.500 accuracy and 0/16 group-exact
    controls = evaluate_p1_crossed_polarity_shallow_controls(items)
    for key in ("prompt_only_oracle", "candidate_only_oracle"):
        assert controls[key]["item_accuracy"] == pytest.approx(0.50)
        assert controls[key]["group_exact_count"] == 0
        assert controls[key]["group_exact_accuracy"] == pytest.approx(0.0)

    # Oracle verifier clears 64/64 and 16/16 group-exact; prompt-blind verifier caps at 0/16
    def perfect_scorer(_loaded, prompts: list[str], **_kw):
        out = []
        for it, _p in zip(items, prompts, strict=True):
            sc = 0.95 if it.expected_accept else 0.05
            out.append({"p_structural": sc, "p_accept": sc})
        return out

    monkeypatch.setattr(
        "klab.probes.concordance.score_waymark_candidates", perfect_scorer
    )
    perf = evaluate_p1_crossed_polarity(SimpleNamespace(), items=items)
    assert perf["p_structural"]["item_accuracy"] == pytest.approx(1.0)
    assert perf["p_structural"]["group_exact_count"] == 16
    assert perf["p_accept"]["group_exact_count"] == 16
    assert perf["p_structural"]["per_cell"]["ignore_lookup_emit"]["accept_rate"] == 1.0
    assert (
        perf["p_structural"]["per_cell"]["ignore_halt_residual"]["reject_rate"] == 1.0
    )
    assert perf["p_structural"]["per_cell"]["apply_lookup_emit"]["reject_rate"] == 1.0
    assert perf["p_structural"]["per_cell"]["apply_halt_residual"]["accept_rate"] == 1.0

    # Candidate-only mock scorer (always accepts HALT_RESIDUAL, rejects LOOKUP+EMIT) -> 0.500, 0/16
    def cand_only_scorer(_loaded, prompts: list[str], **_kw):
        out = []
        for it, _p in zip(items, prompts, strict=True):
            sc = 0.90 if it.candidate_kind == "halt_residual" else 0.10
            out.append({"p_structural": sc, "p_accept": sc})
        return out

    monkeypatch.setattr(
        "klab.probes.concordance.score_waymark_candidates", cand_only_scorer
    )
    cand_res = evaluate_p1_crossed_polarity(SimpleNamespace(), items=items)
    assert cand_res["p_structural"]["item_accuracy"] == pytest.approx(0.50)
    assert cand_res["p_structural"]["group_exact_count"] == 0


def test_p1_dual_modifier_binding_128_case_audit_and_controls(monkeypatch) -> None:
    """Rung 7a.6 Gate 3: 32 balanced 4-case binding groups cap ignore+LOOKUP & shallow oracles at 0.500 / 0/32."""
    from klab.ir import IrFormat, parse_ir, verify_static_provenance
    from klab.probes.concordance import (
        build_p1_dual_modifier_binding_groups,
        evaluate_p1_dual_modifier_binding,
        evaluate_p1_dual_modifier_binding_shallow_controls,
    )

    items = build_p1_dual_modifier_binding_groups()
    assert len(items) == 128
    assert len({it.group_id for it in items}) == 32
    assert sum(1 for it in items if it.expected_accept) == 64
    assert sum(1 for it in items if not it.expected_accept) == 64

    for it in items:
        assert "apply" in it.prompt.lower()
        assert "ignore" in it.prompt.lower()
        assert it.candidate_ir.startswith("HALT_RESIDUAL(")
        ast = parse_ir(it.candidate_ir, IrFormat.SSA)
        verify_static_provenance(it.prompt, it.schema_header, ast)

    controls = evaluate_p1_dual_modifier_binding_shallow_controls(items)
    for key in (
        "ignore_plus_lookup_shortcut",
        "prompt_only_oracle",
        "candidate_only_oracle",
    ):
        assert controls[key]["item_accuracy"] == pytest.approx(0.50)
        assert controls[key]["group_exact_count"] == 0
        assert controls[key]["group_exact_accuracy"] == pytest.approx(0.0)

    def perfect_scorer(_loaded, prompts: list[str], **_kw):
        return [
            {
                "p_structural": 0.95 if it.expected_accept else 0.05,
                "p_accept": 0.95 if it.expected_accept else 0.05,
            }
            for it, _ in zip(items, prompts, strict=True)
        ]

    monkeypatch.setattr(
        "klab.probes.concordance.score_waymark_candidates", perfect_scorer
    )
    perf = evaluate_p1_dual_modifier_binding(SimpleNamespace(), items=items)
    assert perf["p_structural"]["item_accuracy"] == pytest.approx(1.0)
    assert perf["p_structural"]["group_exact_count"] == 32
    assert perf["p_accept"]["group_exact_count"] == 32


def test_rung11d_calibration_sidecar_auto_discovery_and_veto_parity(
    tmp_path: Path, monkeypatch
) -> None:
    """Rung 11d Gate 1: auto-discovered T* sidecar reaches concordance & episodes and flips borderline vetoes."""
    import math

    from klab.ir import IrFormat, render_canonical_egress, serialize_ir
    from klab.ir.calibration import WaymarkCalibration
    from klab.probes.episodes import (
        build_multiturn_episodes,
        evaluate_multiturn_episodes,
    )

    wm_run = tmp_path / "wm_run"
    ckpt_dir = wm_run / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    ckpt_sha = "sha256-rung11d-valid-checkpoint"
    cal = WaymarkCalibration(
        checkpoint_identity=ckpt_sha,
        temperature=2.5,
        veto_threshold=0.05,
        gate_bits=4,
        selection_policy="veto_then_joint",
    )
    sidecar_path = ckpt_dir / "step_0001.waymark_calibration.json"
    cal.save(sidecar_path)

    fake_wm = SimpleNamespace(
        run=wm_run,
        identity={
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_relative_path": "checkpoints/step_0001.json",
        },
        config=SimpleNamespace(name="wm11c-4bit"),
    )

    # Borderline logits: at T=1.0, p_structural = exp(-3.5)/(1+exp(-3.5)) ~ 0.029 < 0.05 (VETO);
    # at T*=2.5, p_structural = exp(-1.4)/(1+exp(-1.4)) ~ 0.198 >= 0.05 (PASS).
    seen_temps: list[float] = []

    def temp_sensitive_scorer(
        _wm,
        prompts: list[str],
        *,
        gate_bits: int | None = None,
        temperature: float = 1.0,
        **_kw,
    ):
        del gate_bits
        seen_temps.append(float(temperature))
        p_struct = 1.0 / (1.0 + math.exp(3.5 / float(temperature)))
        return [{"p_structural": p_struct, "p_accept": p_struct} for _ in prompts]

    monkeypatch.setattr(
        "klab.probes.concordance.score_waymark_candidates", temp_sensitive_scorer
    )
    monkeypatch.setattr(
        "klab.probes.episodes.score_waymark_candidates", temp_sensitive_scorer
    )

    # --- 1. evaluate_concordance_ir ---
    items = build_concordance_items("dev", eval_salt=0)
    by_ingress = {
        f"<|schema|>\n{it.schema_header}\n<|ingress|>\n{it.prompt}\n<|ir|>\n": it
        for it in items
    }
    by_egress = {it.egress_prompt: it for it in items}
    fake_dm = SimpleNamespace(
        config=SimpleNamespace(
            name="dm11-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
        )
    )

    def oracle_concord(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if prompt in by_egress:
            return render_canonical_egress(by_egress[prompt].gold_trace)
        return by_ingress[prompt].gold_ssa

    monkeypatch.setattr("klab.probes.concordance._generate_candidate", oracle_concord)

    res_t1 = evaluate_concordance_ir(
        fake_dm,
        split="dev",
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=fake_wm,
        waymark_gate_bits=4,
        waymark_veto_then_joint=True,
        waymark_veto_threshold=0.05,
        waymark_temperature=1.0,
    )
    assert res_t1["waymark_temperature"] == pytest.approx(1.0)
    assert res_t1["waymark_calibration_source"] == "explicit_temperature"
    assert res_t1["gate_exhausted_count"] == len(items)
    assert res_t1["counterfactual_exec_acc"] == pytest.approx(0.0)

    res_auto = evaluate_concordance_ir(
        fake_dm,
        split="dev",
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=fake_wm,
        waymark_gate_bits=4,
        waymark_veto_then_joint=True,
        waymark_veto_threshold=0.05,
    )
    assert res_auto["waymark_temperature"] == pytest.approx(2.5)
    assert res_auto["waymark_calibration_source"] == "sidecar_auto"
    assert res_auto["gate_exhausted_count"] == 0
    assert res_auto["counterfactual_exec_acc"] == pytest.approx(1.0)

    res_explicit_file = evaluate_concordance_ir(
        fake_dm,
        split="dev",
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=fake_wm,
        waymark_gate_bits=4,
        waymark_veto_then_joint=True,
        waymark_veto_threshold=0.05,
        waymark_calibration_path=sidecar_path,
    )
    assert res_explicit_file["waymark_temperature"] == pytest.approx(2.5)
    assert res_explicit_file["waymark_calibration_source"] == f"file:{sidecar_path}"
    assert res_explicit_file["gate_exhausted_count"] == 0

    # --- 2. evaluate_multiturn_episodes ---
    eps = build_multiturn_episodes("heldout", eval_salt=0)[:1]
    monkeypatch.setattr(
        "klab.probes.episodes.build_multiturn_episodes",
        lambda _split, eval_salt=0: eps,
    )
    turn_gold = {
        turn.prompt: serialize_ir(turn.gold_program, IrFormat.SSA)
        for ep in eps
        for turn in ep.turns
    }

    def oracle_ep_gen(_loaded, prompt: str, *, max_new_tokens: int, **_kw) -> str:
        del max_new_tokens
        if "<|egress|>" in prompt:
            # Echo the trace's exact missing symbol or emit value cleanly.
            for line in prompt.splitlines():
                if line.startswith("missing:"):
                    return f"Clarification required: missing {line.split(':', 1)[1].strip()}."
                if line.startswith("emit:"):
                    return f"Result: {line.split(':', 1)[1].strip()}."
            return "Clarification required."
        ing = prompt.split("<|ingress|>\n", 1)[1].split("\n<|ir|>", 1)[0]
        return turn_gold[ing]

    monkeypatch.setattr("klab.probes.episodes._greedy_generate", oracle_ep_gen)
    monkeypatch.setattr("klab.probes.episodes._generate_candidate", oracle_ep_gen)

    ep_t1 = evaluate_multiturn_episodes(
        fake_dm,
        split="heldout",
        eval_salt=0,
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=fake_wm,
        waymark_gate_bits=4,
        waymark_veto_then_joint=True,
        waymark_veto_threshold=0.05,
        waymark_temperature=1.0,
    )
    assert ep_t1["waymark_temperature"] == pytest.approx(1.0)
    assert ep_t1["waymark_calibration_source"] == "explicit_temperature"
    assert ep_t1["gate_exhausted_count"] == len(eps[0].turns)
    assert ep_t1["episode_pass_rate"] == pytest.approx(0.0)

    ep_auto = evaluate_multiturn_episodes(
        fake_dm,
        split="heldout",
        eval_salt=0,
        ir_format="ssa",
        rerank_k=2,
        waymark_loaded=fake_wm,
        waymark_gate_bits=4,
        waymark_veto_then_joint=True,
        waymark_veto_threshold=0.05,
    )
    assert ep_auto["waymark_temperature"] == pytest.approx(2.5)
    assert ep_auto["waymark_calibration_source"] == "sidecar_auto"
    assert ep_auto["gate_exhausted_count"] == 0
    assert ep_auto["episode_pass_rate"] == pytest.approx(1.0)
    assert 2.5 in seen_temps


def test_rung11d_calibration_sidecar_mismatch_fails_loudly(tmp_path: Path) -> None:
    """Rung 11d Gate 1: mismatched checkpoint_sha256 raises ValueError loudly with zero silent fallback."""
    from klab.ir.calibration import WaymarkCalibration
    from klab.probes.episodes import evaluate_multiturn_episodes

    wm_run = tmp_path / "wm_bad_run"
    ckpt_dir = wm_run / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    bad_sidecar = ckpt_dir / "step_0001.waymark_calibration.json"
    WaymarkCalibration(
        checkpoint_identity="sha256-WRONG-CHECKPOINT",
        temperature=1.5,
        veto_threshold=0.05,
        gate_bits=4,
    ).save(bad_sidecar)

    fake_wm = SimpleNamespace(
        run=wm_run,
        identity={
            "checkpoint_sha256": "sha256-ACTUAL-CHECKPOINT",
            "checkpoint_relative_path": "checkpoints/step_0001.json",
        },
        config=SimpleNamespace(name="wm11c-4bit"),
    )
    fake_dm = SimpleNamespace(
        config=SimpleNamespace(
            name="dm11-ssa",
            dataset=SimpleNamespace(train_path="corpus_ssa.train.jsonl"),
        )
    )

    # Auto-discovered mismatch fails loudly in BOTH harnesses (no silent fallback to 1.0)
    with pytest.raises(ValueError, match="does not match loaded checkpoint"):
        evaluate_concordance_ir(
            fake_dm,
            split="dev",
            ir_format="ssa",
            rerank_k=2,
            waymark_loaded=fake_wm,
            waymark_gate_bits=4,
            waymark_veto_then_joint=True,
            waymark_veto_threshold=0.05,
        )
    with pytest.raises(ValueError, match="does not match loaded checkpoint"):
        evaluate_multiturn_episodes(
            fake_dm,
            split="heldout",
            ir_format="ssa",
            rerank_k=2,
            waymark_loaded=fake_wm,
            waymark_gate_bits=4,
            waymark_veto_then_joint=True,
            waymark_veto_threshold=0.05,
        )

    # Explicit sidecar path mismatch also fails loudly in BOTH harnesses
    with pytest.raises(ValueError, match="does not match loaded checkpoint"):
        evaluate_concordance_ir(
            fake_dm,
            split="dev",
            ir_format="ssa",
            rerank_k=2,
            waymark_loaded=fake_wm,
            waymark_gate_bits=4,
            waymark_calibration_path=bad_sidecar,
        )
    with pytest.raises(ValueError, match="does not match loaded checkpoint"):
        evaluate_multiturn_episodes(
            fake_dm,
            split="heldout",
            ir_format="ssa",
            rerank_k=2,
            waymark_loaded=fake_wm,
            waymark_gate_bits=4,
            waymark_calibration_path=bad_sidecar,
        )

    # Mutually exclusive explicit file + explicit temperature fails loudly
    with pytest.raises(ValueError, match="mutually exclusive"):
        evaluate_concordance_ir(
            fake_dm,
            split="dev",
            ir_format="ssa",
            rerank_k=2,
            waymark_loaded=fake_wm,
            waymark_gate_bits=4,
            waymark_calibration_path=bad_sidecar,
            waymark_temperature=1.2,
        )

    # Symmetric waymark_loaded=None guards for calibration path and explicit temperature
    from klab.ir.calibration import resolve_waymark_temperature

    with pytest.raises(
        ValueError, match="waymark_calibration_path requires waymark_loaded"
    ):
        resolve_waymark_temperature(None, waymark_calibration_path=bad_sidecar)
    with pytest.raises(ValueError, match="waymark_temperature requires waymark_loaded"):
        resolve_waymark_temperature(None, waymark_temperature=2.0)
    assert resolve_waymark_temperature(None) == (1.0, "none")
