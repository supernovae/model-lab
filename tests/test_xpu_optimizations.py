"""Tests for FFN-only activation checkpointing, bf16_sr master weights, and Muon+AdamW."""

from __future__ import annotations

import copy
import math
import random
from pathlib import Path

import numpy as np
import pytest
import torch
from pydantic import ValidationError
from test_memory_planner import _runtime
from test_training import config as make_train_config
from test_training import equal as assert_nested_equal
from torch import nn
from torch.nn import functional

from klab.config.loading import load_config
from klab.config.models import (
    ActivationCheckpointingConfig,
    AttentionConfig,
    ModelConfig,
    MuonAdamWConfig,
    RunConfig,
)
from klab.engines.base import Microbatch
from klab.engines.pytorch import (
    PyTorchEngine,
    apply_recomputation_strategy,
    compile_transformer_blocks,
)
from klab.memory import (
    compare_parallel_modes,
    estimate_memory,
    explain_levers,
    optimizer_state_bytes,
    plan_memory,
)
from klab.model.inspection import (
    inspection_report,
    named_tensor_inventory,
    parameter_inventory,
)
from klab.model.transformer import DenseLM
from klab.training.checkpoints import CheckpointManager
from klab.training.manifest import read_manifest
from klab.training.muon import (
    MuonAdamW,
    is_muon_parameter,
    newton_schulz_bf16,
    orthogonalize_update,
)
from klab.training.optimizer import build_optimizer, set_optimizer_learning_rate
from klab.training.trainer import train


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _make_microbatches(
    seed: int,
    *,
    count: int = 4,
    batch_size: int = 2,
    seq_len: int = 16,
    vocab_size: int = 128,
) -> tuple[list[Microbatch], int]:
    rng = np.random.default_rng(seed)
    batches: list[Microbatch] = []
    for idx in range(count):
        inputs = rng.integers(0, vocab_size, size=(batch_size, seq_len), dtype=np.int64)
        targets = rng.integers(
            0, vocab_size, size=(batch_size, seq_len), dtype=np.int64
        )
        if idx % 2 == 1:
            targets[:, -2:] = -100
        batches.append(Microbatch(inputs=inputs, targets=targets))
    valid_targets = sum(
        int(np.count_nonzero(batch.targets != -100)) for batch in batches
    )
    return batches, valid_targets


# ---------------------------------------------------------------------------
# 1. Selective FFN-Only Activation Checkpointing (strategy: ffn_only)
# ---------------------------------------------------------------------------


def test_ffn_only_config_validation_permits_flex_and_compiled_blocks() -> None:
    base = load_config(Path("configs/smoke_cpu.yaml")).model_dump(mode="json")
    base["attention"]["implementation"] = "flex"
    base["runtime"]["compile_transformer_blocks"] = True
    base["runtime"]["memory"]["activation_checkpointing"] = {
        "enabled": True,
        "strategy": "ffn_only",
    }
    validated = RunConfig.model_validate(base)
    assert validated.attention.implementation == "flex"
    assert validated.runtime.memory.activation_checkpointing.strategy == "ffn_only"

    base["runtime"]["memory"]["activation_checkpointing"]["strategy"] = (
        "transformer_block"
    )
    with pytest.raises(ValidationError, match="flex attention cannot be recomputed"):
        RunConfig.model_validate(base)


def test_ffn_only_recomputes_only_ffn_and_matches_uncheckpointed() -> None:
    torch.manual_seed(11)
    model_cfg = ModelConfig(
        vocab_size=260,
        hidden_dim=16,
        num_layers=2,
        num_heads=2,
        ffn_dim=32,
        max_seq_len=16,
        ffn="moe",
        num_experts=3,
        experts_per_token=2,
        shared_expert=True,
        router_aux_loss_coefficient=0.1,
    )
    attn_cfg = AttentionConfig(kind="dense", implementation="sdpa")
    plain = DenseLM(model_cfg, attn_cfg)
    ffn_only = copy.deepcopy(plain)

    attn_calls = [0, 0]
    ffn_calls = [0, 0]
    for idx, block in enumerate(ffn_only.blocks):
        orig_attn = block.attention.forward
        orig_ffn = block.ffn.forward_with_aux

        def wrap_attn(x, _orig=orig_attn, _idx=idx):
            attn_calls[_idx] += 1
            return _orig(x)

        def wrap_ffn(x, _orig=orig_ffn, _idx=idx, **kwargs):
            ffn_calls[_idx] += 1
            return _orig(x, **kwargs)

        block.attention.forward = wrap_attn  # type: ignore[method-assign]
        block.ffn.forward_with_aux = wrap_ffn  # type: ignore[method-assign]

    inputs = torch.randint(0, 260, (2, 8))
    labels = torch.randint(0, 260, (2, 8))
    labels[:, -1] = -100

    plain_logits, plain_aux = plain.forward_with_aux(
        inputs,
        valid_target_mask=labels != -100,
        activation_checkpointing=False,
        diagnostics="full",
    )
    (
        functional.cross_entropy(
            plain_logits.flatten(0, 1), labels.flatten(), ignore_index=-100
        )
        + plain_aux
    ).backward()

    ffn_logits, ffn_aux = ffn_only.forward_with_aux(
        inputs,
        valid_target_mask=labels != -100,
        activation_checkpointing=True,
        activation_checkpointing_strategy="ffn_only",
        diagnostics="full",
    )
    forward_diag = ffn_only.blocks[0].ffn.last_diagnostics
    (
        functional.cross_entropy(
            ffn_logits.flatten(0, 1), labels.flatten(), ignore_index=-100
        )
        + ffn_aux
    ).backward()

    # Attention ran once (never checkpointed); FFN ran twice (forward + recompute).
    assert attn_calls == [1, 1]
    assert ffn_calls == [2, 2]
    assert ffn_only.recomputed_block_call_ratio == 1.0
    assert ffn_only.blocks[0].ffn.last_diagnostics is forward_diag
    torch.testing.assert_close(plain_logits, ffn_logits, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(plain_aux, ffn_aux, atol=1e-6, rtol=1e-5)
    for (name, p_plain), (_, p_ffn) in zip(
        plain.named_parameters(), ffn_only.named_parameters(), strict=True
    ):
        assert p_plain.grad is not None and p_ffn.grad is not None, name
        torch.testing.assert_close(p_plain.grad, p_ffn.grad, atol=1e-6, rtol=1e-5)


def test_ffn_only_compiles_subblocks_separately() -> None:
    cfg = load_config(Path("configs/smoke_cpu.yaml"))
    cfg = cfg.model_copy(
        update={
            "runtime": cfg.runtime.model_copy(
                update={
                    "compile_transformer_blocks": True,
                    "memory": cfg.runtime.memory.model_copy(
                        update={
                            "activation_checkpointing": ActivationCheckpointingConfig(
                                enabled=True, strategy="ffn_only"
                            )
                        }
                    ),
                }
            )
        }
    )
    model = DenseLM(cfg.model, cfg.attention)
    apply_recomputation_strategy(model, cfg)
    compile_transformer_blocks(model, cfg, torch.device("cpu"))
    assert model._recomputation_strategy == "ffn_only"
    inputs = torch.randint(0, cfg.model.vocab_size, (2, 8))
    logits, aux = model.forward_with_aux(inputs, activation_checkpointing=True)
    (logits.float().square().mean() + aux).backward()
    assert model.recomputed_block_call_ratio == 1.0


def test_ffn_only_activation_memory_estimation() -> None:
    base = load_config(Path("configs/smoke_cpu.yaml"))
    base = base.model_copy(
        update={"model": base.model.model_copy(update={"num_layers": 6})}
    )
    runtime = _runtime()
    inventory = parameter_inventory(base)

    def with_ckpt(enabled: bool, strategy: str = "transformer_block") -> RunConfig:
        return base.model_copy(
            update={
                "runtime": base.runtime.model_copy(
                    update={
                        "memory": base.runtime.memory.model_copy(
                            update={
                                "activation_checkpointing": ActivationCheckpointingConfig(
                                    enabled=enabled, strategy=strategy
                                )
                            }
                        )
                    }
                )
            }
        )

    none_est = estimate_memory(with_ckpt(False), runtime, inventory)
    ffn_est = estimate_memory(with_ckpt(True, "ffn_only"), runtime, inventory)
    full_est = estimate_memory(with_ckpt(True, "transformer_block"), runtime, inventory)

    # Attention working memory stays full under ffn_only, while FFN activations drop.
    assert ffn_est.attention_working_bytes == none_est.attention_working_bytes
    assert ffn_est.attention_working_bytes > full_est.attention_working_bytes
    assert (
        full_est.activations_bytes
        < ffn_est.activations_bytes
        < none_est.activations_bytes
    )
    b, t, f, layers = (
        base.training.micro_batch_size,
        base.training.seq_len,
        base.model.ffn_dim,
        base.model.num_layers,
    )
    expected_saving = (layers - 1) * b * t * (4 * 3 * f)
    assert none_est.activations_bytes - ffn_est.activations_bytes == expected_saving


# ---------------------------------------------------------------------------
# 2. Pure BF16 Master Weights (runtime.master_weight_dtype: bf16_sr)
# ---------------------------------------------------------------------------


def test_bf16_sr_memory_accounting_explain_and_proposal() -> None:
    base = load_config(Path("configs/smoke_cpu.yaml"))
    runtime = _runtime()
    inventory = parameter_inventory(base)

    fp32_est = estimate_memory(base, runtime, inventory)
    bf16_cfg = base.model_copy(
        update={
            "runtime": base.runtime.model_copy(
                update={"master_weight_dtype": "bf16_sr"}
            )
        }
    )
    bf16_est = estimate_memory(bf16_cfg, runtime, inventory)
    assert fp32_est.resident_weights_bytes == 4 * inventory.total
    assert bf16_est.resident_weights_bytes == 2 * inventory.total
    assert inspection_report(bf16_cfg)["model_weight_bytes"] == 2 * inventory.total

    explained = {
        row["lever"]: row for row in explain_levers(base, runtime, fp32_est)["alone"]
    }
    lever = explained["bf16_master_weights"]
    assert lever["applicable"] is True
    assert lever["changes_numerics"] is True
    assert (
        lever["category_delta_bytes"]["resident_weights_bytes"] == -2 * inventory.total
    )

    constrained = base.model_copy(
        update={
            "runtime": base.runtime.model_copy(
                update={
                    "memory": base.runtime.memory.model_copy(
                        update={
                            "policy": "max_fit",
                            "budget_bytes": 1,
                            "allowed_low_precision": ("bf16_master_weights",),
                        }
                    )
                }
            )
        }
    )
    proposal = plan_memory(
        constrained, runtime, estimate_memory(constrained, runtime, inventory)
    )
    assert proposal.config["runtime"]["master_weight_dtype"] == "bf16_sr"
    assert any(
        d["requested"] == "bf16_master_weights" and d.get("scientifically_significant")
        for d in proposal.decisions
    )


def test_bf16_sr_validation_refusals() -> None:
    base = load_config(Path("configs/smoke_cpu.yaml")).model_dump(mode="json")
    base["runtime"]["master_weight_dtype"] = "bf16_sr"

    with pytest.raises(ValidationError, match="AdamW or Muon\\+AdamW"):
        RunConfig.model_validate({**base, "optimizer": {"name": "adafactor"}})

    with pytest.raises(ValidationError, match="fp16"):
        RunConfig.model_validate(
            {**base, "runtime": {**base["runtime"], "precision": "fp16"}}
        )

    with pytest.raises(ValidationError, match="fused"):
        RunConfig.model_validate(
            {**base, "optimizer": {**base["optimizer"], "fused": True}}
        )

    with pytest.raises(ValidationError, match="fsdp"):
        RunConfig.model_validate(
            {
                **base,
                "runtime": {
                    **base["runtime"],
                    "secondary_device_indices": [0],
                    "parallel": {"mode": "fsdp"},
                },
            }
        )


@pytest.mark.parametrize(
    ("optimizer_name", "state_dtype", "state_offload"),
    [
        ("adamw", "fp32", False),
        ("adamw", "bf16", False),
        ("muon_adamw", "fp32", False),
        ("muon_adamw", "bf16", False),
        ("muon_adamw", "bf16", True),
    ],
)
def test_bf16_sr_and_muon_bit_exact_interrupted_resume(
    tmp_path: Path,
    optimizer_name: str,
    state_dtype: str,
    state_offload: bool,
) -> None:
    def build_cfg(root: Path) -> RunConfig:
        base = make_train_config(root)
        payload = base.model_dump(mode="json")
        payload["runtime"]["master_weight_dtype"] = "bf16_sr"
        payload["runtime"]["memory"]["activation_checkpointing"] = {
            "enabled": True,
            "strategy": "ffn_only",
        }
        if optimizer_name == "muon_adamw":
            payload["optimizer"] = {
                "name": "muon_adamw",
                "peak": 0.02,
                "floor": 0.002,
                "warmup_steps": 2,
                "weight_decay": 0.01,
                "adamw_lr": 0.003,
                "adamw_weight_decay": 0.1,
                "state_dtype": state_dtype,
                "state_offload": state_offload,
            }
        else:
            payload["optimizer"]["state_dtype"] = state_dtype
            payload["optimizer"]["state_offload"] = state_offload
        return RunConfig.model_validate(payload)

    full = build_cfg(tmp_path / "full")
    train(full, run_id="full")
    manifest = read_manifest(full.logging.root_dir / "full/manifest.json")
    assert any(
        d.get("requested") == "bf16_master_weights" and d.get("effective") is True
        for d in manifest["resource_decisions"]
    )

    split = build_cfg(tmp_path / "split")
    train(split, run_id="part", stop_after_step=5)
    train(
        split,
        run_id="resumed",
        resume=split.logging.root_dir / "part/checkpoints/latest.json",
    )

    left = CheckpointManager(full.logging.root_dir / "full").load(
        full.logging.root_dir / "full/checkpoints/latest.json"
    )
    right = CheckpointManager(split.logging.root_dir / "resumed").load(
        split.logging.root_dir / "resumed/checkpoints/latest.json"
    )
    assert all(tensor.dtype == torch.bfloat16 for tensor in left.model.values())
    assert left.tokens_seen == right.tokens_seen
    assert left.cursor == right.cursor
    assert_nested_equal(left.model, right.model)
    assert_nested_equal(left.optimizer, right.optimizer)
    assert_nested_equal(left.rng, right.rng)


# ---------------------------------------------------------------------------
# 3. Hybrid Muon + AdamW Optimizer (routing, fused slicing, byte accounting, ZeRO)
# ---------------------------------------------------------------------------


def test_muon_adamw_parameter_routing_and_byte_accounting() -> None:
    cfg = load_config(Path("configs/smoke_combined_cpu.yaml"))
    payload = cfg.model_dump(mode="json")
    payload["optimizer"] = {
        "name": "muon_adamw",
        "peak": 0.02,
        "floor": 0.002,
        "warmup_steps": 4,
        "weight_decay": 0.01,
        "adamw_lr": 0.003,
        "adamw_weight_decay": 0.1,
        "state_dtype": "bf16",
    }
    payload["runtime"]["master_weight_dtype"] = "bf16_sr"
    muon_cfg = RunConfig.model_validate(payload)
    model = DenseLM(muon_cfg.model, muon_cfg.attention)
    optimizer = build_optimizer(model, muon_cfg)
    assert isinstance(optimizer, MuonAdamW)

    names_by_id = {id(p): name for name, p in model.named_parameters()}
    muon_names: set[str] = set()
    adamw_names: set[str] = set()
    for group in optimizer.param_groups:
        target = muon_names if group["kind"] == "muon" else adamw_names
        for param in group["params"]:
            target.add(names_by_id[id(param)])

    # All attention projections and MoE expert SwiGLU weights go to Muon.
    assert "blocks.0.attention.q_proj.weight" in muon_names
    assert "blocks.0.attention.kv_down.weight" in muon_names
    assert "blocks.0.attention.out_proj.weight" in muon_names
    assert "blocks.0.ffn.experts.0.gate.weight" in muon_names
    assert "blocks.0.ffn.experts.0.up.weight" in muon_names
    assert "blocks.0.ffn.experts.0.down.weight" in muon_names

    # Norms, embeddings, routers, and memory tables/gates go to AdamW.
    assert "embedding.weight" in adamw_names
    assert "norm.weight" in adamw_names
    assert "blocks.0.norm1.weight" in adamw_names
    assert "blocks.0.ffn.router.weight" in adamw_names
    assert "memory.table.weight" in adamw_names
    assert "memory.gate.weight" in adamw_names
    assert muon_names.isdisjoint(adamw_names)

    # The explicit AdamW peak follows the common schedule's shape. Omitting
    # it preserves the historical behavior of inheriting the Muon peak.
    for adamw_peak in (0.003, None):
        rates_payload = copy.deepcopy(payload)
        rates_payload["optimizer"]["adamw_lr"] = adamw_peak
        rates = build_optimizer(model, RunConfig.model_validate(rates_payload))
        for fraction in (1.0, 0.1):
            set_optimizer_learning_rate(rates, 0.02 * fraction)
            for group in rates.param_groups:
                target = (
                    0.02
                    if group["kind"] == "muon" or adamw_peak is None
                    else adamw_peak
                )
                assert group["lr"] == pytest.approx(target * fraction)

    # Verify exact optimizer state bytes (1 moment for Muon, 2 for AdamW).
    inventory = named_tensor_inventory(muon_cfg.model, muon_cfg.attention)
    expected_opt = 0
    for name, spec in inventory.items():
        if spec.alias_of is not None or not spec.trainable:
            continue
        moments = 1 if is_muon_parameter(name, spec.shape) else 2
        expected_opt += spec.numel * moments * 2 + 4
    assert optimizer_state_bytes(muon_cfg) == expected_opt

    # Compare against equivalent bf16 AdamW: Muon saves 1 moment per Muon matrix.
    adamw_payload = copy.deepcopy(payload)
    adamw_payload["optimizer"] = {
        "name": "adamw",
        "peak": 0.003,
        "floor": 0.0003,
        "warmup_steps": 4,
        "state_dtype": "bf16",
    }
    adamw_cfg = RunConfig.model_validate(adamw_payload)
    muon_numel = sum(
        spec.numel
        for name, spec in inventory.items()
        if spec.alias_of is None and is_muon_parameter(name, spec.shape)
    )
    assert (
        optimizer_state_bytes(adamw_cfg) - optimizer_state_bytes(muon_cfg)
        == 2 * muon_numel
    )


def test_muon_splits_fused_qkv_and_gate_up_before_orthogonalizing() -> None:
    torch.manual_seed(7)

    # 1. Fused GQA QKV (q_dim=16, kv_dim=8, hidden=16) vs separate Q/K/V.
    class FusedAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 4
            self.num_kv_heads = 2
            self.head_dim = 4
            self.qkv_proj = nn.Linear(16, 16 + 8 + 8, bias=False)

    class FusedFFN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Linear(16, 64, bias=False)

    class FusedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            block = nn.Module()
            block.attention = FusedAttn()
            block.ffn = FusedFFN()
            self.blocks = nn.ModuleList([block])

    class UnfusedModel(nn.Module):
        def __init__(self, fused: FusedModel) -> None:
            super().__init__()
            block = nn.Module()
            attn = nn.Module()
            attn.q_proj = nn.Linear(16, 16, bias=False)
            attn.k_proj = nn.Linear(16, 8, bias=False)
            attn.v_proj = nn.Linear(16, 8, bias=False)
            q_w, k_w, v_w = (
                fused.blocks[0]
                .attention.qkv_proj.weight.detach()
                .split((16, 8, 8), dim=0)
            )
            with torch.no_grad():
                attn.q_proj.weight.copy_(q_w)
                attn.k_proj.weight.copy_(k_w)
                attn.v_proj.weight.copy_(v_w)
            ffn = nn.Module()
            ffn.gate = nn.Linear(16, 32, bias=False)
            ffn.up = nn.Linear(16, 32, bias=False)
            g_w, u_w = (
                fused.blocks[0].ffn.gate_up_proj.weight.detach().split((32, 32), dim=0)
            )
            with torch.no_grad():
                ffn.gate.weight.copy_(g_w)
                ffn.up.weight.copy_(u_w)
            block.attention = attn
            block.ffn = ffn
            self.blocks = nn.ModuleList([block])

    fused = FusedModel()
    unfused = UnfusedModel(fused)
    opt_cfg = MuonAdamWConfig(peak=0.02, floor=0.002, warmup_steps=1, weight_decay=0.01)

    from klab.training.optimizer import make_muon_adamw

    opt_fused = make_muon_adamw(fused, opt_cfg, seed=42)
    opt_unfused = make_muon_adamw(unfused, opt_cfg, seed=42)

    for _ in range(3):
        grad_qkv = torch.randn(32, 16)
        grad_gu = torch.randn(64, 16)
        fused.blocks[0].attention.qkv_proj.weight.grad = grad_qkv.clone()
        fused.blocks[0].ffn.gate_up_proj.weight.grad = grad_gu.clone()
        gq, gk, gv = grad_qkv.split((16, 8, 8), dim=0)
        unfused.blocks[0].attention.q_proj.weight.grad = gq.clone()
        unfused.blocks[0].attention.k_proj.weight.grad = gk.clone()
        unfused.blocks[0].attention.v_proj.weight.grad = gv.clone()
        gg, gu = grad_gu.split((32, 32), dim=0)
        unfused.blocks[0].ffn.gate.weight.grad = gg.clone()
        unfused.blocks[0].ffn.up.weight.grad = gu.clone()
        opt_fused.step()
        opt_unfused.step()

    fq, fk, fv = fused.blocks[0].attention.qkv_proj.weight.split((16, 8, 8), dim=0)
    torch.testing.assert_close(fq, unfused.blocks[0].attention.q_proj.weight)
    torch.testing.assert_close(fk, unfused.blocks[0].attention.k_proj.weight)
    torch.testing.assert_close(fv, unfused.blocks[0].attention.v_proj.weight)
    fg, fu = fused.blocks[0].ffn.gate_up_proj.weight.split((32, 32), dim=0)
    torch.testing.assert_close(fg, unfused.blocks[0].ffn.gate.weight)
    torch.testing.assert_close(fu, unfused.blocks[0].ffn.up.weight)

    # Confirm RMS scaling matches 0.2 * sqrt(max(rows, cols)) on orthogonalized slices.
    mat = torch.randn(32, 16)
    ortho = orthogonalize_update(mat, steps=5, rms_scale=0.2)
    raw = newton_schulz_bf16(mat, steps=5).float()
    torch.testing.assert_close(ortho, raw * (0.2 * math.sqrt(32)))


@pytest.mark.parametrize(
    ("mode", "optimizer_name"),
    [
        ("zero1", "muon_adamw"),
        ("zero2", "muon_adamw"),
        ("zero1", "adamw"),
        ("zero2", "adamw"),
    ],
)
def test_sharded_zero1_zero2_with_bf16_sr_and_muon_matches_and_resumes(
    tmp_path: Path, mode: str, optimizer_name: str
) -> None:
    def build_cfg(
        root: Path, secondary: tuple[int, ...], parallel_mode: str
    ) -> RunConfig:
        base = make_train_config(root)
        payload = base.model_dump(mode="json")
        payload["training"]["gradient_accumulation"] = 3
        payload["training"]["max_tokens"] = 1024
        payload["runtime"]["master_weight_dtype"] = "bf16_sr"
        payload["runtime"]["secondary_device_indices"] = list(secondary)
        payload["runtime"]["parallel"] = {"mode": parallel_mode}
        if optimizer_name == "muon_adamw":
            payload["optimizer"] = {
                "name": "muon_adamw",
                "peak": 0.02,
                "floor": 0.002,
                "warmup_steps": 2,
                "weight_decay": 0.01,
                "adamw_lr": 0.003,
                "adamw_weight_decay": 0.1,
                "state_dtype": "bf16",
            }
        else:
            payload["optimizer"]["state_dtype"] = "bf16"
        return RunConfig.model_validate(payload)

    single_cfg = build_cfg(tmp_path / "single", (), "replicated")
    sharded_cfg = build_cfg(tmp_path / mode, (0,), mode)

    # Also check compare_parallel_modes reports zero1/zero2 available and fsdp refused.
    modes = {
        row["mode"]: row
        for row in compare_parallel_modes(
            sharded_cfg, _runtime(), parameter_inventory(sharded_cfg)
        )
    }
    assert "unavailable" not in modes["zero1"]
    assert "unavailable" not in modes["zero2"]
    assert "unavailable" in modes["fsdp"]

    ref = PyTorchEngine()
    sharded = PyTorchEngine()
    resumed = PyTorchEngine()
    try:
        _seed_all(single_cfg.seed)
        ref.initialize(single_cfg)
        _seed_all(sharded_cfg.seed)
        sharded.initialize(sharded_cfg)

        for step in (1, 2):
            batches, valid = _make_microbatches(50 + step, count=3, seq_len=16)
            expected = ref.train_update(batches, step, valid)
            actual = sharded.train_update(batches, step, valid)
            assert actual.outcome == expected.outcome == "APPLIED"
            assert actual.metrics is not None and expected.metrics is not None
            assert actual.metrics["batch/devices_used"] == 2.0
            assert actual.metrics["train/loss"] == pytest.approx(
                expected.metrics["train/loss"], rel=2e-2, abs=2e-2
            )

        # Save weights + optimizer state at step 2, continue step 3 on the live
        # sharded engine, close it, then resume from step 2 into a fresh sharded
        # engine and confirm step 3 is bit-identical.
        exported_weights = {
            item.name: (
                item.array.clone()
                if isinstance(item.array, torch.Tensor)
                else torch.from_numpy(item.array.copy())
            )
            for item in sharded.export_weights().tensors()
        }
        aliases = sharded.export_weights().aliases
        for alias, target in aliases.items():
            exported_weights[alias] = exported_weights[target]
        exported_state = copy.deepcopy(sharded.export_training_state())

        batches_3, valid_3 = _make_microbatches(53, count=3, seq_len=16)
        cont_res = sharded.train_update(batches_3, 3, valid_3)
        cont_w = {
            item.name: (
                item.array.clone()
                if isinstance(item.array, torch.Tensor)
                else torch.from_numpy(item.array.copy())
            )
            for item in sharded.export_weights().tensors()
        }
        sharded.close()

        _seed_all(999)
        resumed.initialize(sharded_cfg, initial_weights=exported_weights)
        resumed.restore_training_state(exported_state)
        resumed_res = resumed.train_update(batches_3, 3, valid_3)
        assert cont_res.metrics is not None and resumed_res.metrics is not None
        assert cont_res.metrics["train/loss"] == resumed_res.metrics["train/loss"]
        assert (
            cont_res.metrics["optimizer/grad_norm"]
            == resumed_res.metrics["optimizer/grad_norm"]
        )

        resumed_w = {
            item.name: (
                item.array
                if isinstance(item.array, torch.Tensor)
                else torch.from_numpy(item.array.copy())
            )
            for item in resumed.export_weights().tensors()
        }
        assert cont_w.keys() == resumed_w.keys()
        for name, expected_tensor in cont_w.items():
            assert torch.equal(expected_tensor, resumed_w[name]), name
    finally:
        ref.close()
        sharded.close()
        resumed.close()


def test_smoke_muon_bf16sr_cpu_config_trains_and_validates(tmp_path: Path) -> None:
    cfg_path = Path("configs/smoke_muon_bf16sr_cpu.yaml")
    loaded = load_config(cfg_path)
    assert loaded.optimizer.name == "muon_adamw"
    assert loaded.runtime.master_weight_dtype == "bf16_sr"
    assert loaded.runtime.memory.activation_checkpointing.enabled is True
    assert loaded.runtime.memory.activation_checkpointing.strategy == "ffn_only"
    est = estimate_memory(loaded, _runtime(), parameter_inventory(loaded))
    explained = {
        row["lever"]: row for row in explain_levers(loaded, _runtime(), est)["alone"]
    }
    assert explained["bf16_master_weights"]["applicable"] is False
    assert explained["adafactor"]["applicable"] is False

    # Train a tiny 4-step run derived from the checked-in smoke config.
    base_smoke = make_train_config(tmp_path)
    smoke_run = loaded.model_copy(
        update={
            "tokenizer": base_smoke.tokenizer,
            "dataset": base_smoke.dataset,
            "logging": base_smoke.logging,
            "training": loaded.training.model_copy(
                update={"max_steps": 4, "max_tokens": 512}
            ),
            "optimizer": loaded.optimizer.model_copy(update={"warmup_steps": 1}),
            "evaluation": loaded.evaluation.model_copy(
                update={"every_steps": 2, "max_batches": 1}
            ),
            "checkpoint": loaded.checkpoint.model_copy(update={"every_steps": 2}),
        }
    )
    run_id = train(smoke_run, run_id="muon-smoke")
    run_dir = smoke_run.logging.root_dir / run_id
    report = CheckpointManager(run_dir).verify(
        run_dir / "checkpoints/latest.json", expected_config=smoke_run
    )
    assert report.valid, report.errors
