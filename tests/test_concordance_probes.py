"""Gate 3 verification suite for sealed counterfactual concordance probes and Waymark gate."""

from __future__ import annotations

from types import SimpleNamespace

from klab.ir import IrFormat, render_canonical_egress
from klab.probes.concordance import (
    build_concordance_items,
    evaluate_concordance_ir,
)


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
