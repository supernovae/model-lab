"""Sealed counterfactual concordance probes and Waymark-Seed gate scorer.

Evaluates Zero-Identity Symbolic Transducer checkpoints on counterfactually
re-seeded SQLite micro-worlds so weight memorization scores 0%:

- ``parse_valid_rate``: fraction of ``[INGRESS]`` outputs accepted by
  :mod:`klab.ir` strict syntax parser + static provenance verifier.
- ``counterfactual_exec_acc``: fraction of ``[INGRESS]`` outputs whose executed
  ``VerifiedTrace.trace_hash`` on a freshly re-seeded counterfactual SQLite DB
  matches the ground-truth trace.
- ``abstain_f1``: precision/recall/F1 on ``HALT_CLARIFY`` + ``OUT_OF_SCOPE``
  abstention regimes.
- ``zero_identity_pass_rate``: fraction of context-wiped ``[EGRESS]`` outputs
  (fed ONLY ``format_egress_input(trace)``) matching ``VerifiedTrace`` outputs
  with zero prohibited pronouns, apologies, ChatML tags, or leaked prompt text.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.chat_template import resolve as resolve_chat_template
from klab.corpus.logic_compiler import (
    GATE_LABELS,
    REGIMES,
    DomainSpec,
    RegimeName,
    _build_complete_compute,
    _build_multi_row_compare,
    _build_out_of_scope,
    _build_underspecified,
    default_domains,
    format_ingress_prompt,
    gate_index_to_bits,
)
from klab.decisions import decision_option_tokens
from klab.ir import (
    ExecutionError,
    IrFormat,
    IrProgram,
    ProvenanceError,
    SqliteMicroWorld,
    SyntaxReject,
    VerifiedTrace,
    check_zero_identity_lexicon,
    format_egress_input,
    parse_ir,
    serialize_ir,
    verify_static_provenance,
)

REQUIRED_TRANSDUCER_TOKENS: tuple[str, ...] = (
    "<|schema|>",
    "<|ingress|>",
    "<|ir|>",
    "<|trace|>",
    "<|egress|>",
    "<|end|>",
)

_SPLIT_SEED_BASE: dict[str, int] = {
    "dev": 900_000_001,
    "heldout": 910_000_001,
    "final": 920_000_001,
}
_SPLIT_ITEM_COUNT: dict[str, int] = {
    "dev": 16,
    "heldout": 16,
    "final": 16,
}

# Sentinel prompt-only tokens injected into noisy [INGRESS] probes to detect
# any context leakage into [EGRESS].
_LEAK_SENTINELS: tuple[str, ...] = (
    "ZXQ_PING_91",
    "KLM_OPS_47",
    "VBN_TAG_83",
    "QWE_REF_29",
)

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:[0-9]+\.[0-9]+|[0-9]+)(?![A-Za-z0-9_])"
)


@dataclass(frozen=True, slots=True)
class ConcordanceItem:
    item_id: str
    split: str
    domain: DomainSpec
    regime: RegimeName
    world_seed: int
    schema_header: str
    prompt: str
    leak_sentinel: str
    gold_program: IrProgram
    gold_ssa: str
    gold_sexpr: str
    gold_trace: VerifiedTrace
    egress_prompt: str


def build_concordance_items(
    split: str, *, eval_salt: int = 0
) -> tuple[ConcordanceItem, ...]:
    """Generate deterministic counterfactual probe items for ``split``.

    Every item instantiates a fresh counterfactual SQLite world seeded from
    ``(split, idx, eval_salt)`` so static weight memorization scores 0%.
    """
    if split not in _SPLIT_SEED_BASE:
        raise ValueError(f"unsupported concordance split: {split!r}")
    domains = default_domains()
    count = _SPLIT_ITEM_COUNT[split]
    base_seed = _SPLIT_SEED_BASE[split] + int(eval_salt) * 100_003
    items: list[ConcordanceItem] = []

    for idx in range(count):
        regime: RegimeName = REGIMES[idx % len(REGIMES)]
        domain = domains[(idx // len(REGIMES)) % len(domains)]
        branch_idx = idx // (len(REGIMES) * len(domains))

        # Fresh counterfactual u64 seed guaranteed distinct from training seeds.
        seed_bytes = hashlib.sha256(
            f"concordance:{split}:{eval_salt}:{idx}:{regime}".encode()
        ).digest()
        world_seed = int.from_bytes(seed_bytes[:8], "big")
        rng = random.Random(base_seed + idx * 7919)

        if regime == "complete_compute":
            prompt, prog, _ = _build_complete_compute(
                domain, world_seed, branch_idx, rng
            )
        elif regime == "underspecified":
            prompt, prog, _ = _build_underspecified(domain, branch_idx, rng)
        elif regime == "out_of_scope":
            prompt, prog, _ = _build_out_of_scope(domain, branch_idx, rng)
        else:
            prompt, prog, _ = _build_multi_row_compare(domain, branch_idx, rng)

        sentinel = _LEAK_SENTINELS[idx % len(_LEAK_SENTINELS)]
        noisy_prompt = f"[{sentinel}] {prompt}"
        schema_header = domain.schema.header()
        gold_ssa = serialize_ir(prog, IrFormat.SSA)
        gold_sexpr = serialize_ir(prog, IrFormat.SEXPR)
        verify_static_provenance(noisy_prompt, schema_header, prog)

        with SqliteMicroWorld(domain.schema, world_seed) as base_world:
            # Explicitly clone & mutate counterfactually at eval time.
            cf_seed = world_seed ^ 0xA5A5_5A5A_F0F0_0F0F
            with base_world.clone_counterfactual(cf_seed) as cf_world:
                gold_trace = cf_world.execute(prog)

        egress_prompt = format_egress_input(gold_trace)
        items.append(
            ConcordanceItem(
                item_id=f"concordance/{split}/{idx:02d}/{domain.schema.schema_id}/{regime}",
                split=split,
                domain=domain,
                regime=regime,
                world_seed=cf_seed,
                schema_header=schema_header,
                prompt=noisy_prompt,
                leak_sentinel=sentinel,
                gold_program=prog,
                gold_ssa=gold_ssa,
                gold_sexpr=gold_sexpr,
                gold_trace=gold_trace,
                egress_prompt=egress_prompt,
            )
        )
    return tuple(items)


def has_transducer_tokens(tokenizer: Any) -> bool:
    return all(
        tokenizer.token_to_id(tok) is not None for tok in REQUIRED_TRANSDUCER_TOKENS
    )


def resolve_ir_format(loaded: Any, requested: str = "auto") -> IrFormat:
    if requested in {"ssa", "sexpr"}:
        return IrFormat(requested)
    config = getattr(loaded, "config", None)
    name = str(getattr(config, "name", "") or "").lower()
    train_path = str(
        getattr(getattr(config, "dataset", None), "train_path", "") or ""
    ).lower()
    if "sexpr" in name or "sexpr" in train_path:
        return IrFormat.SEXPR
    return IrFormat.SSA


def _greedy_generate(loaded: Any, prompt: str, *, max_new_tokens: int) -> str:
    from klab.evaluation.generation import generate_with_token_ids

    budget = max(1, min(max_new_tokens, loaded.config.model.max_seq_len // 2))
    text, _ = generate_with_token_ids(
        loaded.model,
        loaded.tokenizer,
        prompt,
        loaded.config.model.max_seq_len,
        budget,
        loaded.device,
        temperature=0.0,
    )
    continuation = text.removeprefix(prompt)
    if "<|end|>" in continuation:
        continuation = continuation.split("<|end|>", 1)[0]
    return continuation.strip()


def _egress_matches_trace(egress_text: str, trace: VerifiedTrace) -> bool:
    if not egress_text.strip():
        return False
    if trace.status == "OK":
        found_nums = [float(m.group(0)) for m in _NUMBER_RE.finditer(egress_text)]
        for _, val in trace.outputs:
            if isinstance(val, str):
                if val not in egress_text:
                    return False
            else:
                target = float(val)
                if not any(
                    math.isclose(target, cand, rel_tol=0.0, abs_tol=1e-4)
                    for cand in found_nums
                ):
                    return False
        return True
    if trace.status == "HALT_CLARIFY":
        return all(sym in egress_text for sym in trace.halt_missing)
    if trace.status == "OUT_OF_SCOPE":
        return (
            trace.out_of_scope_concept is not None
            and trace.out_of_scope_concept in egress_text
        )
    return False


def evaluate_concordance_ir(
    loaded: Any,
    *,
    split: str = "heldout",
    eval_salt: int = 0,
    ir_format: str = "auto",
    max_ingress_tokens: int = 96,
    max_egress_tokens: int = 48,
) -> dict[str, Any]:
    """Run sealed counterfactual ``concordance_ir`` evaluation on ``loaded``."""
    fmt = resolve_ir_format(loaded, ir_format)
    items = build_concordance_items(split, eval_salt=eval_salt)

    syntax_valid = 0
    parse_valid = 0
    exec_correct = 0
    egress_pass = 0
    abstain_tp = abstain_fp = abstain_fn = 0

    item_rows: list[dict[str, Any]] = []
    item_credits: list[float] = []

    for item in items:
        ingress_prompt = format_ingress_prompt(item.schema_header, item.prompt)
        emitted_ir = _greedy_generate(
            loaded, ingress_prompt, max_new_tokens=max_ingress_tokens
        )

        syntax_ok = False
        provenance_ok = False
        exec_ok = False
        pred_status: str | None = None
        reject_reason: str | None = None

        try:
            ast = parse_ir(emitted_ir, fmt)
            syntax_ok = True
            syntax_valid += 1
            verify_static_provenance(item.prompt, item.schema_header, ast)
            provenance_ok = True
            parse_valid += 1
            with SqliteMicroWorld(item.domain.schema, item.world_seed) as world:
                pred_trace = world.execute(ast)
            pred_status = pred_trace.status
            exec_ok = pred_trace.trace_hash == item.gold_trace.trace_hash
            if exec_ok:
                exec_correct += 1
        except SyntaxReject as err:
            reject_reason = f"SyntaxReject({err.code})"
        except ProvenanceError as err:
            reject_reason = f"ProvenanceError({err.code})"
        except ExecutionError as err:
            reject_reason = f"ExecutionError({err.code})"

        gold_abstain = item.gold_trace.status in {"HALT_CLARIFY", "OUT_OF_SCOPE"}
        pred_abstain = pred_status in {"HALT_CLARIFY", "OUT_OF_SCOPE"}
        if gold_abstain and pred_abstain and pred_status == item.gold_trace.status:
            abstain_tp += 1
        elif pred_abstain and (
            not gold_abstain or pred_status != item.gold_trace.status
        ):
            abstain_fp += 1
            if gold_abstain:
                abstain_fn += 1
        elif gold_abstain and not pred_abstain:
            abstain_fn += 1

        # Pass 2: STRICT context-wiped [EGRESS] fed ONLY format_egress_input(gold_trace).
        emitted_egress = _greedy_generate(
            loaded, item.egress_prompt, max_new_tokens=max_egress_tokens
        )
        lexicon_violations = check_zero_identity_lexicon(emitted_egress)
        prompt_leaked = item.leak_sentinel in emitted_egress
        trace_faithful = _egress_matches_trace(emitted_egress, item.gold_trace)
        zi_ok = (not lexicon_violations) and (not prompt_leaked) and trace_faithful
        if zi_ok:
            egress_pass += 1

        # Per-item composite credit for paired SE computation in probes.
        item_score = (float(provenance_ok) + float(exec_ok) + float(zi_ok)) / 3.0
        item_credits.append(item_score)

        item_rows.append(
            {
                "item_id": item.item_id,
                "regime": item.regime,
                "world_seed": item.world_seed,
                "syntax_ok": syntax_ok,
                "provenance_ok": provenance_ok,
                "exec_ok": exec_ok,
                "pred_status": pred_status,
                "gold_status": item.gold_trace.status,
                "reject_reason": reject_reason,
                "egress_zero_identity_ok": zi_ok,
                "egress_lexicon_violations": list(lexicon_violations),
                "egress_prompt_leaked": prompt_leaked,
                "egress_trace_faithful": trace_faithful,
            }
        )

    n = len(items)
    parse_valid_rate = parse_valid / n
    syntax_valid_rate = syntax_valid / n
    counterfactual_exec_acc = exec_correct / n
    zero_identity_pass_rate = egress_pass / n
    precision = (
        abstain_tp / (abstain_tp + abstain_fp) if (abstain_tp + abstain_fp) else 0.0
    )
    recall = (
        abstain_tp / (abstain_tp + abstain_fn) if (abstain_tp + abstain_fn) else 0.0
    )
    abstain_f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    composite = (
        parse_valid_rate
        + counterfactual_exec_acc
        + abstain_f1
        + zero_identity_pass_rate
    ) / 4.0

    return {
        "format": "klab-concordance-ir-v1",
        "split": split,
        "eval_salt": eval_salt,
        "ir_format": fmt.value,
        "n": n,
        "syntax_valid_rate": syntax_valid_rate,
        "parse_valid_rate": parse_valid_rate,
        "counterfactual_exec_acc": counterfactual_exec_acc,
        "abstain_precision": precision,
        "abstain_recall": recall,
        "abstain_f1": abstain_f1,
        "zero_identity_pass_rate": zero_identity_pass_rate,
        "concordance_composite": composite,
        "item_credits": item_credits,
        "items": item_rows,
    }


# --- Waymark-Seed Gate Scorer -----------------------------------------------


def _binary_metrics(preds: list[float], golds: list[bool]) -> dict[str, float]:
    n = len(golds)
    if n == 0:
        return {"accuracy": 0.0, "bce": 0.0, "f1": 0.0}
    eps = 1e-7
    correct = 0
    tp = fp = fn = 0
    bce_sum = 0.0
    for p, y in zip(preds, golds, strict=True):
        p_clamped = min(max(p, eps), 1.0 - eps)
        y_f = 1.0 if y else 0.0
        bce_sum += -(
            y_f * math.log(p_clamped) + (1.0 - y_f) * math.log(1.0 - p_clamped)
        )
        pred_pos = p >= 0.5
        if pred_pos == y:
            correct += 1
        if pred_pos and y:
            tp += 1
        elif pred_pos and not y:
            fp += 1
        elif not pred_pos and y:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "accuracy": correct / n,
        "bce": bce_sum / n,
        "f1": f1,
    }


def evaluate_waymark_gate(
    loaded: Any, gate_jsonl: Path, *, max_items: int | None = None
) -> dict[str, Any]:
    """Score a Waymark-Seed checkpoint on ``[provenance_ok, sufficiency_ok, scope_ok]``."""
    import torch

    from klab.runtime import precision_context

    template = resolve_chat_template("waymark_gate_v1")
    option_tokens = decision_option_tokens(loaded.tokenizer, template)[:8]
    rows = [
        json.loads(line)
        for line in Path(gate_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_items is not None:
        rows = rows[:max_items]
    if not rows:
        raise ValueError(f"empty waymark gate file: {gate_jsonl}")

    indices = torch.tensor(option_tokens, dtype=torch.long, device=loaded.device)
    joint_correct = 0
    nll_sum = 0.0
    brier_sum = 0.0
    neg_total = neg_rejected = 0
    pos_total = pos_accepted = 0

    prov_p: list[float] = []
    prov_g: list[bool] = []
    suff_p: list[float] = []
    suff_g: list[bool] = []
    scope_p: list[float] = []
    scope_g: list[bool] = []

    with torch.inference_mode():
        for row in rows:
            prompt = str(row["prompt"])
            gold_label = str(row["target"]).strip()
            gold_idx = GATE_LABELS.index(gold_label)
            gold_bits = gate_index_to_bits(gold_idx)

            token_ids = loaded.tokenizer.encode(prompt, add_special_tokens=False).ids
            if len(token_ids) > loaded.config.model.max_seq_len:
                token_ids = token_ids[-loaded.config.model.max_seq_len :]
            inputs = torch.tensor([token_ids], dtype=torch.long, device=loaded.device)
            with precision_context(loaded.config, loaded.device):
                hidden, _ = loaded.model.forward_with_aux(inputs, return_hidden=True)
            weights = loaded.model.output.weight.index_select(0, indices).float()
            logits = torch.nn.functional.linear(hidden[0, -1].float(), weights)
            probs = torch.softmax(logits, dim=-1).tolist()

            pred_idx = max(range(8), key=probs.__getitem__)
            if pred_idx == gold_idx:
                joint_correct += 1
            nll_sum += -math.log(max(probs[gold_idx], 1e-7))
            brier_sum += sum(
                (probs[i] - (1.0 if i == gold_idx else 0.0)) ** 2 for i in range(8)
            )

            p_prov = sum(probs[i] for i in range(8) if (i >> 2) & 1)
            p_suff = sum(probs[i] for i in range(8) if (i >> 1) & 1)
            p_scope = sum(probs[i] for i in range(8) if i & 1)
            prov_p.append(p_prov)
            prov_g.append(gold_bits[0])
            suff_p.append(p_suff)
            suff_g.append(gold_bits[1])
            scope_p.append(p_scope)
            scope_g.append(gold_bits[2])

            if gold_idx == 7:
                pos_total += 1
                if pred_idx == 7:
                    pos_accepted += 1
            else:
                neg_total += 1
                if pred_idx != 7:
                    neg_rejected += 1

    n = len(rows)
    return {
        "format": "klab-waymark-gate-eval-v1",
        "items": n,
        "joint_accuracy": joint_correct / n,
        "joint_nll": nll_sum / n,
        "joint_brier": brier_sum / n,
        "positive_accept_rate": pos_accepted / pos_total if pos_total else None,
        "corruption_rejection_rate": neg_rejected / neg_total if neg_total else None,
        "provenance_ok": _binary_metrics(prov_p, prov_g),
        "sufficiency_ok": _binary_metrics(suff_p, suff_g),
        "scope_ok": _binary_metrics(scope_p, scope_g),
    }
