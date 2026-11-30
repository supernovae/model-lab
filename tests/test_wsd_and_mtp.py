"""Tests for WSD schedule & cooldowns, 1-block MTP + self-speculation, GQA Flex/LocalSelected, XPU worker env, and the Quad B70 60B config."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import pytest
import torch
from pydantic import ValidationError
from test_memory_planner import _runtime
from test_training import config as make_train_config
from test_training import equal as assert_nested_equal

from klab import device_visibility as visibility
from klab.config.loading import load_config
from klab.config.models import RunConfig
from klab.data.tokenizer import load_tokenizer
from klab.engines.base import Microbatch
from klab.engines.pytorch import PyTorchEngine
from klab.evaluation.generation import generate_with_token_ids
from klab.evaluation.speculation import MTPSpeculation
from klab.memory import estimate_memory
from klab.model.attention.dense import DenseAttention
from klab.model.attention.local_selected import LocalSelectedAttention
from klab.model.inspection import (
    named_tensor_inventory,
    parameter_inventory,
)
from klab.model.mtp import compute_mtp_auxiliary_loss
from klab.model.transformer import DenseLM
from klab.runtime import precision_context
from klab.training.checkpoints import CheckpointManager
from klab.training.manifest import read_manifest
from klab.training.muon import is_muon_parameter
from klab.training.optimizer import learning_rate_for_step, schedule_payload
from klab.training.trainer import train

ROOT = Path(__file__).resolve().parents[1]


def _latest_checkpoint(run_dir: Path) -> Path:
    return max((run_dir / "checkpoints").glob("step_*"))


# ---------------------------------------------------------------------------
# 1. WSD schedule & branchable cooldowns
# ---------------------------------------------------------------------------


def test_wsd_schedule_math_and_refusals(tmp_path: Path) -> None:
    # Linear warmup -> flat peak indefinitely when wsd_decay_steps is None.
    assert learning_rate_for_step(
        2, 1000, 4, 0.02, 0.0002, lr_schedule="wsd"
    ) == pytest.approx(0.01)
    assert learning_rate_for_step(
        4, 1000, 4, 0.02, 0.0002, lr_schedule="wsd"
    ) == pytest.approx(0.02)
    assert learning_rate_for_step(
        500, 1000, 4, 0.02, 0.0002, lr_schedule="wsd"
    ) == pytest.approx(0.02)
    assert learning_rate_for_step(
        1000, 1000, 4, 0.02, 0.0002, lr_schedule="wsd"
    ) == pytest.approx(0.02)

    # Cooldown 1 - sqrt(t / T_decay) with warmup_steps=0 starts at peak and ends at floor.
    peak, floor, t_decay = 0.02, 0.0002, 10
    assert learning_rate_for_step(
        1, 10, 0, peak, floor, lr_schedule="wsd", wsd_decay_steps=t_decay
    ) == pytest.approx(peak)
    assert learning_rate_for_step(
        10, 10, 0, peak, floor, lr_schedule="wsd", wsd_decay_steps=t_decay
    ) == pytest.approx(floor)
    mid = learning_rate_for_step(
        5, 10, 0, peak, floor, lr_schedule="wsd", wsd_decay_steps=t_decay
    )
    assert mid == pytest.approx(floor + (peak - floor) * (1.0 - math.sqrt(4.0 / 9.0)))

    # With warmup_steps > 0, decay runs t = 1..T_decay after warmup.
    after_warmup = learning_rate_for_step(
        5, 12, 2, peak, floor, lr_schedule="wsd", wsd_decay_steps=10
    )
    assert after_warmup == pytest.approx(
        floor + (peak - floor) * (1.0 - math.sqrt(3.0 / 10.0))
    )

    # Config refusals: WSD cannot combine with cosine decay_steps, and wsd_decay_steps requires wsd.
    base = make_train_config(tmp_path).model_dump(mode="json")
    bad_combo = json.loads(json.dumps(base))
    bad_combo["optimizer"]["lr_schedule"] = "wsd"
    bad_combo["optimizer"]["decay_steps"] = 3
    with pytest.raises(ValidationError, match="wsd_decay_steps"):
        RunConfig.model_validate(bad_combo)

    bad_cosine = json.loads(json.dumps(base))
    bad_cosine["optimizer"]["wsd_decay_steps"] = 2
    with pytest.raises(ValidationError, match="lr_schedule=wsd"):
        RunConfig.model_validate(bad_cosine)

    # --wsd-decay-tokens requires --promote.
    wsd_cfg_data = json.loads(json.dumps(base))
    wsd_cfg_data["optimizer"]["lr_schedule"] = "wsd"
    wsd_cfg = RunConfig.model_validate(wsd_cfg_data)
    with pytest.raises(ValueError, match="--promote"):
        train(wsd_cfg, wsd_decay_tokens=256)


def test_wsd_promote_cooldown_with_yarn_and_local_selected(tmp_path: Path) -> None:
    base_data = make_train_config(tmp_path).model_dump(mode="json")
    base_data["model"]["num_heads"] = 4
    base_data["model"]["num_kv_heads"] = 2
    base_data["model"]["max_seq_len"] = 32
    base_data["attention"] = {"kind": "dense", "implementation": "sdpa"}
    base_data["training"]["seq_len"] = 32
    base_data["training"]["max_steps"] = 3
    base_data["training"]["max_tokens"] = 32 * 4 * 3
    base_data["optimizer"]["lr_schedule"] = "wsd"
    base_data["optimizer"]["warmup_steps"] = 1
    base_data["checkpoint"]["every_steps"] = 3
    base_data["evaluation"]["every_steps"] = 3
    pretrain_cfg = RunConfig.model_validate(base_data)

    assert schedule_payload(pretrain_cfg, 2)["kind"] == "warmup_stable_v1"
    pretrain_id = train(pretrain_cfg, run_id="wsd-pretrain")
    parent_ckpt = _latest_checkpoint(pretrain_cfg.logging.root_dir / pretrain_id)

    # Branch a child cooldown promoting 32 -> 64 context with YaRN + local_selected GQA!
    cool_data = json.loads(json.dumps(base_data))
    cool_data["model"]["max_seq_len"] = 64
    cool_data["attention"] = {
        "kind": "local_selected",
        "block_size": 8,
        "window_size": 16,
        "selected_blocks": 2,
        "selector": "mean_key",
        "rope_scaling": {
            "type": "yarn",
            "original_max_seq_len": 32,
        },
    }
    cool_data["training"]["seq_len"] = 64
    cool_data["training"]["micro_batch_size"] = 1
    cool_data["training"]["gradient_accumulation"] = 2
    cool_data["training"]["max_steps"] = 10
    cool_data["training"]["max_tokens"] = 10 * 128
    cool_data["optimizer"]["warmup_steps"] = 0
    cool_data["checkpoint"]["every_steps"] = 2
    cool_data["evaluation"]["every_steps"] = 2
    cooldown_cfg = RunConfig.model_validate(cool_data)

    # 384 tokens / (1 * 2 * 64 = 128 tokens/step) => 3 WSD decay steps.
    cool_id = train(
        cooldown_cfg,
        promote=parent_ckpt,
        wsd_decay_tokens=384,
        run_id="wsd-cooldown",
    )
    cool_run = cooldown_cfg.logging.root_dir / cool_id
    manifest = read_manifest(cool_run / "manifest.json")
    assert manifest["effective_config"]["optimizer"]["wsd_decay_steps"] == 3
    assert manifest["effective_config"]["training"]["max_steps"] == 3
    decisions = {d["kind"]: d for d in manifest["resource_decisions"]}
    assert "rope_extension" in decisions
    assert decisions["rope_extension"]["attention_kind"] == {
        "source": "dense",
        "target": "local_selected",
    }
    assert decisions["wsd_cooldown"]["wsd_decay_tokens"] == 384
    assert decisions["wsd_cooldown"]["wsd_decay_steps"] == 3

    # Verify bit-exact --resume of a WSD cooldown run.
    cool_split_1 = train(
        cooldown_cfg,
        promote=parent_ckpt,
        wsd_decay_tokens=384,
        stop_after_step=2,
        run_id="wsd-cool-part1",
    )
    part1_ckpt = _latest_checkpoint(cooldown_cfg.logging.root_dir / cool_split_1)
    cool_effective = RunConfig.model_validate(manifest["effective_config"])
    cool_split_2 = train(
        cool_effective,
        resume=part1_ckpt,
        run_id="wsd-cool-part2",
    )
    w_full = (
        CheckpointManager(cool_run).load(_latest_checkpoint(cool_run), "promote").model
    )
    w_resumed = (
        CheckpointManager(cooldown_cfg.logging.root_dir / cool_split_2)
        .load(
            _latest_checkpoint(cooldown_cfg.logging.root_dir / cool_split_2),
            "promote",
        )
        .model
    )
    assert_nested_equal(w_full, w_resumed)


# ---------------------------------------------------------------------------
# 2. Lightweight 1-Block MTP & self-speculative decoding
# ---------------------------------------------------------------------------


def test_mtp_inventory_muon_chunked_loss_and_resume(tmp_path: Path) -> None:
    cfg_data = make_train_config(tmp_path).model_dump(mode="json")
    cfg_data["model"]["mtp_heads"] = 1
    cfg_data["model"]["mtp_loss_weight"] = 0.15
    cfg_data["model"]["num_heads"] = 4
    cfg_data["model"]["num_kv_heads"] = 2
    cfg_data["attention"] = {"kind": "dense", "implementation": "sdpa"}
    cfg_data["runtime"]["master_weight_dtype"] = "bf16_sr"
    cfg_data["runtime"]["output_head_chunk_tokens"] = 8
    cfg_data["runtime"]["memory"]["activation_checkpointing"] = {
        "enabled": True,
        "strategy": "ffn_only",
    }
    cfg_data["optimizer"] = {
        "name": "muon_adamw",
        "lr_schedule": "wsd",
        "peak": 0.01,
        "floor": 0.001,
        "warmup_steps": 1,
        "adamw_lr": 0.001,
        "state_dtype": "bf16",
    }
    cfg_data["training"]["max_steps"] = 4
    cfg_data["training"]["max_tokens"] = 4 * 128
    cfg_data["checkpoint"]["every_steps"] = 2
    cfg_data["evaluation"]["every_steps"] = 2
    cfg = RunConfig.model_validate(cfg_data)

    # 1. Exact tensor inventory & disjoint ParameterInventory accounting.
    model = DenseLM(cfg.model, cfg.attention)
    inv_tensors = named_tensor_inventory(cfg.model, cfg.attention)
    actual_params = {name: tuple(p.shape) for name, p in model.named_parameters()}
    expected_canonical = {
        name: spec.shape for name, spec in inv_tensors.items() if spec.alias_of is None
    }
    assert actual_params == expected_canonical
    inv = parameter_inventory(cfg)
    assert (
        inv.embedding
        + inv.output_head
        + inv.attention
        + inv.dense_ffn
        + inv.routed_expert
        + inv.shared_expert
        + inv.router
        + inv.norm
        + inv.memory_table
        + inv.memory_adapter
    ) == inv.total

    # 2. Muon routing includes MTP decoder block 2D weights, excludes mtp.proj & norms.
    assert is_muon_parameter("mtp.block.attention.q_proj.weight", (64, 64))
    assert is_muon_parameter("mtp.block.ffn.gate.weight", (128, 64))
    assert not is_muon_parameter("mtp.proj.weight", (64, 128))
    assert not is_muon_parameter("mtp.hidden_norm.weight", (64,))

    # 3. Chunked vs unchunked MTP cross-entropy numerical parity.
    torch.manual_seed(7)
    x = torch.randint(0, cfg.model.vocab_size, (2, 16))
    y = torch.randint(0, cfg.model.vocab_size, (2, 16))
    y[1, -3:] = -100
    model.train()
    _, _ = model.forward_with_aux(x)
    h = model._last_trunk_hidden
    assert h is not None
    loss_full, diag_full = compute_mtp_auxiliary_loss(
        model,
        h,
        x,
        y,
        head_chunk=None,
        precision_context_fn=lambda: precision_context(cfg, torch.device("cpu")),
    )
    loss_chunked, diag_chunked = compute_mtp_auxiliary_loss(
        model,
        h,
        x,
        y,
        head_chunk=5,
        precision_context_fn=lambda: precision_context(cfg, torch.device("cpu")),
    )
    assert torch.allclose(loss_full, loss_chunked, atol=1e-5, rtol=1e-5)
    assert torch.allclose(diag_full["mtp/loss"], diag_chunked["mtp/loss"], atol=1e-5)

    # 4. End-to-end training & bit-exact --resume.
    full_id = train(cfg, run_id="mtp-full")
    part1_id = train(cfg, stop_after_step=2, run_id="mtp-part1")
    part1_ckpt = _latest_checkpoint(cfg.logging.root_dir / part1_id)
    part2_id = train(cfg, resume=part1_ckpt, run_id="mtp-part2")

    import sqlite3

    with sqlite3.connect(cfg.logging.root_dir / "experiments.sqlite3") as con:
        metric_names = {
            row[0]
            for row in con.execute(
                "SELECT DISTINCT name FROM metrics WHERE run_id = ?", (full_id,)
            ).fetchall()
        }
    assert any("mtp/loss" in name for name in metric_names)

    w_full = (
        CheckpointManager(cfg.logging.root_dir / full_id)
        .load(_latest_checkpoint(cfg.logging.root_dir / full_id), "promote")
        .model
    )
    w_resumed = (
        CheckpointManager(cfg.logging.root_dir / part2_id)
        .load(_latest_checkpoint(cfg.logging.root_dir / part2_id), "promote")
        .model
    )
    assert_nested_equal(w_full, w_resumed)


def test_mtp_sharded_zero2_gloo(tmp_path: Path) -> None:
    cfg_data = make_train_config(tmp_path).model_dump(mode="json")
    cfg_data["model"]["mtp_heads"] = 1
    cfg_data["runtime"]["secondary_device_indices"] = [1]
    cfg_data["runtime"]["parallel"] = {"mode": "zero2"}
    cfg_data["runtime"]["output_head_chunk_tokens"] = 8
    cfg_data["training"]["micro_batch_size"] = 1
    cfg_data["training"]["gradient_accumulation"] = (
        3  # exercises padded microbatch on rank 1
    )
    cfg = RunConfig.model_validate(cfg_data)

    engine = PyTorchEngine()
    engine.validate(cfg)
    engine.initialize(cfg)
    try:
        batches = [
            Microbatch(
                inputs=torch.randint(0, cfg.model.vocab_size, (1, 16)).numpy(),
                targets=torch.randint(0, cfg.model.vocab_size, (1, 16)).numpy(),
            )
            for _ in range(3)
        ]
        valid = sum(int((b.targets != -100).sum()) for b in batches)
        result = engine.train_update(batches, update_index=1, valid_targets=valid)
        assert result.outcome == "APPLIED"
        assert result.loss_sum is not None and math.isfinite(result.loss_sum)
        assert "mtp/loss" in result.metrics
        assert math.isfinite(result.metrics["mtp/loss"])
    finally:
        engine.close()


def test_mtp_self_speculative_decoding_lossless(tmp_path: Path) -> None:
    cfg_data = make_train_config(tmp_path).model_dump(mode="json")
    cfg_data["model"]["mtp_heads"] = 1
    cfg_data["model"]["max_seq_len"] = 64
    cfg_data["training"]["seq_len"] = 32
    cfg = RunConfig.model_validate(cfg_data)

    # Refusal on a model without MTP head.
    no_mtp_data = json.loads(json.dumps(cfg_data))
    no_mtp_data["model"]["mtp_heads"] = 0
    no_mtp_model = DenseLM(RunConfig.model_validate(no_mtp_data).model, cfg.attention)
    with pytest.raises(ValueError, match="model.mtp_heads"):
        MTPSpeculation(no_mtp_model, torch.device("cpu"))

    torch.manual_seed(123)
    model = DenseLM(cfg.model, cfg.attention)
    model.eval()
    tokenizer = load_tokenizer(cfg.tokenizer.path)
    blocked = [
        tid
        for name in ("<pad>", "<bos>", "<unk>")
        if (tid := tokenizer.token_to_id(name)) is not None
    ]

    prompt = "the quick brown fox"
    plain_text, plain_ids = generate_with_token_ids(
        model,
        tokenizer,
        prompt,
        cfg.model.max_seq_len,
        24,
        torch.device("cpu"),
        temperature=0.0,
    )
    drafter = MTPSpeculation(model, torch.device("cpu"), blocked_ids=blocked)
    mtp_text, mtp_ids = generate_with_token_ids(
        model,
        tokenizer,
        prompt,
        cfg.model.max_seq_len,
        24,
        torch.device("cpu"),
        temperature=0.0,
        speculation=drafter,
    )
    assert mtp_ids == plain_ids
    assert mtp_text == plain_text
    assert drafter.drafted_tokens > 0
    assert drafter.mtp_calls > 0


# ---------------------------------------------------------------------------
# 3. GQA Flex/SDPA/LocalSelected, XPU worker env, and Quad B70 60B config
# ---------------------------------------------------------------------------


def test_gqa_flex_sdpa_and_local_selected_equivalence() -> None:
    torch.manual_seed(0)
    x = torch.randn(2, 16, 128)
    ref = DenseAttention(
        128, 8, 32, 10000.0, num_kv_heads=2, implementation="reference"
    )
    sdpa = DenseAttention(128, 8, 32, 10000.0, num_kv_heads=2, implementation="sdpa")
    flex = DenseAttention(128, 8, 32, 10000.0, num_kv_heads=2, implementation="flex")
    sdpa.load_state_dict(ref.state_dict())
    flex.load_state_dict(ref.state_dict())

    with torch.no_grad():
        y_ref = ref(x)
        y_sdpa = sdpa(x)
        y_flex = flex(x)
    assert torch.allclose(y_ref, y_sdpa, atol=1e-5, rtol=1e-5)
    assert torch.allclose(y_ref, y_flex, atol=1e-5, rtol=1e-5)

    # LocalSelectedAttention loads the exact same GQA weights and runs forward + cached decode.
    sparse = LocalSelectedAttention(
        128,
        8,
        32,
        10000.0,
        block_size=4,
        window_size=8,
        selected_blocks=1,
        num_kv_heads=2,
    )
    sparse.load_state_dict(ref.state_dict())
    with torch.no_grad():
        y_sparse = sparse(x)
        assert y_sparse.shape == x.shape
        cache = sparse.create_cache(2, 32, device=x.device, dtype=x.dtype)
        y_cached, cache = sparse.forward_cached(x[:, :12], cache)
        y_step, cache = sparse.forward_cached(x[:, 12:], cache)
    assert torch.allclose(
        torch.cat((y_cached, y_step), dim=1), y_sparse, atol=1e-5, rtol=1e-5
    )


def test_xpu_worker_env_defaults_exported(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        *visibility.XPU_WORKER_ENV_DEFAULTS,
        "ZE_AFFINITY_MASK",
        visibility.MARKER,
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(visibility, "_enumerated", set())

    visibility.confine("xpu", 0)
    assert os.environ["ZE_AFFINITY_MASK"] == "0"
    for key, expected in visibility.XPU_WORKER_ENV_DEFAULTS.items():
        assert os.environ[key] == expected

    child = visibility.child_environment("xpu", 2, base={"PATH": "/usr/bin"})
    assert child["ZE_AFFINITY_MASK"] == "2"
    assert child[visibility.MARKER] == "xpu:2"
    for key, expected in visibility.XPU_WORKER_ENV_DEFAULTS.items():
        assert child[key] == expected

    # Explicit user overrides are preserved.
    custom = visibility.child_environment(
        "xpu",
        1,
        base={"TORCHINDUCTOR_COMPILE_THREADS": "4"},
    )
    assert custom["TORCHINDUCTOR_COMPILE_THREADS"] == "4"
    assert "CCL_ZE_CACHE_OPEN_IPC_HANDLES" not in custom
    assert custom["CCL_SYCL_ALLREDUCE_TMP_BUF"] == "1"
    assert custom["CCL_SYCL_ALLGATHERV_TMP_BUF"] == "1"
    assert custom["CCL_SYCL_BROADCAST_TMP_BUF"] == "1"
    assert custom["CCL_SYCL_ALLTOALL_TMP_BUF"] == "1"


def test_quad_b70_60b_hybrid_wsd_config_inspect() -> None:
    cfg = load_config(ROOT / "configs" / "quad_b70_60b_hybrid_wsd.yaml")
    inv = parameter_inventory(cfg)
    assert 60_000_000_000 <= inv.total <= 60_600_000_000
    assert inv.trainable == inv.total
    assert 1_800_000_000 <= inv.active_per_token <= 2_300_000_000

    b70 = _runtime(
        backend="xpu",
        total=84 * 1024**3,
        available=80 * 1024**3,
        device_total=32 * 1024**3,
        device_free=31 * 1024**3,
    )
    est = estimate_memory(cfg, b70, inv)
    assert est.parallel_mode == "zero2"
    assert est.devices == 4
    # Rank-0 Zipfian hot cache strictly bounded well below 84 GiB host RAM limit.
    assert est.host_engram_cache_bytes <= int(16.2 * 1024**3)
    assert 38 * 1024**3 <= est.nvme_engram_bytes <= 40 * 1024**3

    # Verify MTP head adds < 0.8 GiB conservative FP32-estimated peak (and < 0.5 GiB BF16).
    no_mtp_data = cfg.model_dump(mode="json")
    no_mtp_data["model"]["mtp_heads"] = 0
    cfg_no_mtp = RunConfig.model_validate(no_mtp_data)
    est_no_mtp = estimate_memory(cfg_no_mtp, b70, parameter_inventory(cfg_no_mtp))
    assert (est.peak_bytes - est_no_mtp.peak_bytes) < int(0.8 * 1024**3)
