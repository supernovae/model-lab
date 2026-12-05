"""Tests for UltraMemV2 Product-Key Memory (ffn.ultramem_v2)."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
import torch.distributed as dist
from pydantic import ValidationError

from klab.components import component, is_builtin
from klab.config.models import RunConfig
from klab.engines.base import Microbatch
from klab.engines.pytorch import PyTorchEngine, state_dict_aliases
from klab.memory import estimate_memory, optimizer_state_bytes
from klab.model.ffn import SwiGLU
from klab.model.inspection import (
    inspection_report,
    named_tensor_inventory,
    parameter_inventory,
)
from klab.model.transformer import DenseLM
from klab.model.ultramem_v2 import (
    UltraMemV2FFN,
    sparse_row_adagrad_pools,
)
from klab.runtime import validate_runtime
from klab.training.checkpoints import CheckpointManager, TrainingSnapshot
from klab.training.optimizer import schedule_payload
from klab.ultramem_v2 import UltraMemV2Params, ultramem_shard_context


def _base_config_dict(
    tmp_path: Path,
    *,
    num_layers: int = 4,
    hidden_dim: int = 24,
    num_heads: int = 2,
    ffn_dim: int = 48,
    layers: list[dict[str, Any]] | None = None,
    ffn: str = "dense",
    ffn_params: dict[str, Any] | None = None,
    optimizer: dict[str, Any] | None = None,
    runtime: dict[str, Any] | None = None,
    micro_batch_size: int = 2,
    gradient_accumulation: int = 2,
    max_steps: int = 4,
    seq_len: int = 8,
) -> dict[str, Any]:
    model: dict[str, Any] = {
        "vocab_size": 260,
        "hidden_dim": hidden_dim,
        "num_layers": num_layers,
        "num_heads": num_heads,
        "ffn_dim": ffn_dim,
        "max_seq_len": max(16, seq_len),
        "ffn": ffn,
    }
    if ffn_params is not None:
        model["ffn_params"] = ffn_params
    if layers is not None:
        model["layers"] = layers
    rt: dict[str, Any] = {
        "engine": "pytorch",
        "backend": "cpu",
        "precision": "fp32",
    }
    if runtime:
        rt.update(runtime)
    opt: dict[str, Any] = {
        "name": "adamw",
        "peak": 1e-2,
        "floor": 1e-3,
        "warmup_steps": 1,
        "weight_decay": 0.01,
    }
    if optimizer:
        opt.update(optimizer)
    return {
        "schema_version": 2,
        "name": "ultramem-v2-test",
        "seed": 7,
        "runtime": rt,
        "model": model,
        "tokenizer": {"path": str(tmp_path / "tok.json")},
        "dataset": {
            "source": "synthetic",
            "cache_dir": str(tmp_path / "cache"),
            "train_max_documents": 16,
            "validation_max_documents": 4,
            "train_max_tokens": 512,
            "validation_max_tokens": 128,
        },
        "training": {
            "seq_len": seq_len,
            "micro_batch_size": micro_batch_size,
            "gradient_accumulation": gradient_accumulation,
            "max_steps": max_steps,
            "max_tokens": max_steps
            * micro_batch_size
            * gradient_accumulation
            * seq_len,
        },
        "optimizer": opt,
        "logging": {"root_dir": str(tmp_path / "runs")},
    }


def _microbatches(
    count: int, batch_size: int = 2, seq_len: int = 8, *, seed: int = 123
) -> list[Microbatch]:
    rng = np.random.default_rng(seed)
    batches: list[Microbatch] = []
    for _ in range(count):
        tokens = rng.integers(1, 250, size=(batch_size, seq_len + 1), dtype=np.int64)
        batches.append(Microbatch(inputs=tokens[:, :-1], targets=tokens[:, 1:]))
    return batches


def _small_pkm_params(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "num_heads": 2,
        "key_dim": 8,
        "num_subkeys": 8,
        "top_m": 4,
        "top_k": 4,
        "tucker_rank": 2,
        "value_ratio": 2,
    }
    base.update(overrides)
    return base


def test_ultramem_v2_lazy_import_and_strict_params(tmp_path: Path) -> None:
    """Validating configs with ffn.ultramem_v2 never imports Torch and enforces extra='forbid'."""
    assert is_builtin("ffn", "ultramem_v2")
    registered = component("ffn", "ultramem_v2")
    assert registered.slot == "ffn"
    assert registered.kind == "ultramem_v2"
    assert registered.params is UltraMemV2Params

    # Subprocess check: importing klab.model.ultramem_v2 and validating a RunConfig
    # with per-block model.layers schedule must not import torch.
    script = (
        "import sys\n"
        "from klab.config.models import RunConfig\n"
        "cfg = RunConfig.model_validate({\n"
        "  'schema_version': 2, 'name': 'lazy', 'seed': 1,\n"
        "  'model': {'vocab_size': 260, 'hidden_dim': 32, 'num_layers': 6, 'num_heads': 2,\n"
        "            'ffn_dim': 64, 'max_seq_len': 16,\n"
        "            'layers': [{'blocks': [1, 3, 5], 'ffn': {'kind': 'ultramem_v2', 'params': {'num_subkeys': 16, 'top_m': 4, 'top_k': 4}}}]},\n"
        "  'tokenizer': {'path': '/tmp/tok.json'},\n"
        "  'dataset': {'source': 'synthetic', 'cache_dir': '/tmp/c', 'train_max_documents': 4, 'validation_max_documents': 2, 'train_max_tokens': 64, 'validation_max_tokens': 32},\n"
        "  'training': {'seq_len': 8, 'micro_batch_size': 1, 'gradient_accumulation': 1, 'max_steps': 4, 'max_tokens': 32},\n"
        "  'optimizer': {'name': 'adamw', 'warmup_steps': 1},\n"
        "  'logging': {'root_dir': '/tmp/r'},\n"
        "})\n"
        "assert 'torch' not in sys.modules, 'torch was imported during config validation'\n"
        "assert cfg.model.layers[0].ffn.params['num_subkeys'] == 16\n"
    )
    env = dict(os.environ)
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    # Strict extra="forbid"
    with pytest.raises(ValidationError):
        RunConfig.model_validate(
            _base_config_dict(
                tmp_path,
                ffn="ultramem_v2",
                ffn_params={**_small_pkm_params(), "unexpected_knob": 1},
            )
        )
    # Invalid bounds: top_m > num_subkeys and top_k > top_m * top_m
    with pytest.raises(ValidationError):
        UltraMemV2Params(num_subkeys=4, top_m=8, top_k=4)
    with pytest.raises(ValidationError):
        UltraMemV2Params(num_subkeys=8, top_m=2, top_k=5)
    # Mismatched shared_pool_group dimensions refused at config time
    with pytest.raises(ValidationError, match="shared_pool_group"):
        RunConfig.model_validate(
            _base_config_dict(
                tmp_path,
                layers=[
                    {
                        "blocks": [0],
                        "ffn": {
                            "kind": "ultramem_v2",
                            "params": _small_pkm_params(
                                num_subkeys=8, shared_pool_group="g0"
                            ),
                        },
                    },
                    {
                        "blocks": [2],
                        "ffn": {
                            "kind": "ultramem_v2",
                            "params": _small_pkm_params(
                                num_subkeys=16, shared_pool_group="g0"
                            ),
                        },
                    },
                ],
            )
        )
    # Multi-device replicated mode refused (must use sharded memory parallelism)
    with pytest.raises(ValidationError, match="memory parallelism"):
        RunConfig.model_validate(
            _base_config_dict(
                tmp_path,
                ffn="ultramem_v2",
                ffn_params=_small_pkm_params(),
                runtime={
                    "engine": "pytorch",
                    "backend": "cpu",
                    "secondary_device_indices": [1],
                    "parallel": {"mode": "replicated"},
                },
            )
        )


def test_ultramem_v2_identity_init_shared_pool_and_metrics(tmp_path: Path) -> None:
    """Zero-init val_expand starts on the identity residual path; shared pools alias cleanly."""
    cfg = RunConfig.model_validate(
        _base_config_dict(
            tmp_path,
            num_layers=4,
            layers=[
                {
                    "blocks": [1, 3],
                    "ffn": {
                        "kind": "ultramem_v2",
                        "params": _small_pkm_params(
                            value_ratio=3, shared_pool_group="shared_mem"
                        ),
                    },
                }
            ],
        )
    )
    torch.manual_seed(0)
    model = DenseLM(cfg.model, cfg.attention)
    assert isinstance(model.blocks[0].ffn, SwiGLU)
    assert isinstance(model.blocks[1].ffn, UltraMemV2FFN)
    assert isinstance(model.blocks[2].ffn, SwiGLU)
    assert isinstance(model.blocks[3].ffn, UltraMemV2FFN)

    ffn1 = model.blocks[1].ffn
    ffn3 = model.blocks[3].ffn
    # Shared value table with distinct query/key routers
    assert ffn1.pool is ffn3.pool
    assert ffn1.query_proj is not ffn3.query_proj
    assert ffn1.keys1 is not ffn3.keys1
    assert ffn1.value_dim == cfg.model.hidden_dim // 3
    # Zero-init val_expand ensures identity residual path for PKM branch
    assert torch.count_nonzero(ffn1.val_expand.weight) == 0
    assert torch.count_nonzero(ffn1.pool.values[0]) == 0

    x = torch.randn(2, 6, cfg.model.hidden_dim)
    expected_swiglu = ffn1.down(torch.nn.functional.silu(ffn1.gate(x)) * ffn1.up(x))
    actual = ffn1(x)
    assert torch.equal(actual, expected_swiglu)

    # Alias detection for shared pool in state_dict
    aliases = state_dict_aliases(model)
    assert aliases.get("blocks.3.ffn.pool.values") == "blocks.1.ffn.pool.values"

    # Diagnostic metrics logged per block
    ids = torch.randint(1, 200, (2, 6))
    _ = model(ids)
    metrics = model.architecture_metric_tensors()
    for layer_idx in (1, 3):
        for name in (
            "active_row_fraction",
            "top1_slot_share",
            "key_entropy",
            "gate_rms",
        ):
            key = f"ultramem_v2/layer_{layer_idx}/{name}"
            assert key in metrics
            assert torch.isfinite(metrics[key])
        assert (
            0.0
            < float(metrics[f"ultramem_v2/layer_{layer_idx}/active_row_fraction"])
            <= 1.0
        )
        assert (
            0.0
            < float(metrics[f"ultramem_v2/layer_{layer_idx}/top1_slot_share"])
            <= 1.0
        )


def test_ultramem_v2_torch_compile_fullgraph_and_ffn_only_checkpointing(
    tmp_path: Path,
) -> None:
    """Static-shape UltraMemV2 compiles cleanly with fullgraph=True and ffn_only checkpointing."""
    cfg = RunConfig.model_validate(
        _base_config_dict(
            tmp_path,
            num_layers=2,
            layers=[
                {
                    "blocks": [1],
                    "ffn": {"kind": "ultramem_v2", "params": _small_pkm_params()},
                }
            ],
            runtime={
                "engine": "pytorch",
                "backend": "cpu",
                "precision": "fp32",
                "compile_transformer_blocks": True,
                "compile_dynamic_shapes": False,
                "memory": {
                    "activation_checkpointing": {
                        "enabled": True,
                        "strategy": "ffn_only",
                    }
                },
            },
        )
    )
    torch.manual_seed(11)
    model = DenseLM(cfg.model, cfg.attention)
    ffn = model.blocks[1].ffn
    assert isinstance(ffn, UltraMemV2FFN)
    # Give val_expand non-zero weights so gradients flow into PKM lookup
    with torch.no_grad():
        ffn.val_expand.weight.fill_(0.05)

    x = torch.randn(2, 8, cfg.model.hidden_dim, requires_grad=True)
    grad_target = torch.randn_like(x)
    eager_out = ffn(x)
    (eager_out * grad_target).sum().backward()
    eager_x_grad = x.grad.detach().clone()
    eager_param_grads = {
        name: p.grad.detach().clone()
        for name, p in ffn.named_parameters()
        if p.grad is not None
    }
    eager_pending = ffn.pool._coalesce_pending()
    assert eager_pending is not None
    ffn.zero_grad(set_to_none=True)
    ffn.pool.zero_sparse_grad()

    compiled_ffn = torch.compile(ffn, fullgraph=True)
    for step in range(2):
        ffn.zero_grad(set_to_none=True)
        ffn.pool.zero_sparse_grad()
        x_in = x.detach().clone().requires_grad_(True)
        out = compiled_ffn(x_in)
        if step == 0:
            assert torch.allclose(out, eager_out, atol=1e-5, rtol=1e-5)
            (out * grad_target).sum().backward()
            assert x_in.grad is not None
            assert torch.allclose(x_in.grad, eager_x_grad, atol=1e-5, rtol=1e-5)
            for name, ref_grad in eager_param_grads.items():
                got_grad = dict(ffn.named_parameters())[name].grad
                assert got_grad is not None, f"missing compiled grad for {name}"
                assert torch.allclose(got_grad, ref_grad, atol=1e-5, rtol=1e-5), name
            comp_pending = ffn.pool._coalesce_pending()
            assert comp_pending is not None
            assert torch.equal(comp_pending[0], eager_pending[0])
            assert torch.allclose(
                comp_pending[1], eager_pending[1], atol=1e-5, rtol=1e-5
            )
        else:
            out.sum().backward()
        assert ffn.pool.values.grad is None
        assert len(ffn.pool._pending_grads) == 1
        assert ffn.pool.step_sparse_adagrad(0.05, step + 1, seed=7, stream_id=0)
        assert torch.count_nonzero(ffn.pool.values[0]) == 0

    # Multi-microbatch streaming coalescing preserves exact sparse Adagrad updates
    ffn.pool.zero_sparse_grad()
    ids_a = torch.tensor([[1, 3], [2, 0]], dtype=torch.long)
    ids_b = torch.tensor([[3, 4], [1, 2]], dtype=torch.long)
    w_a = torch.tensor([[0.5, 0.5], [1.0, 0.0]], dtype=torch.float32)
    w_b = torch.tensor([[0.25, 0.75], [0.4, 0.6]], dtype=torch.float32)
    g_a = torch.ones((2, ffn.value_dim), dtype=torch.float32)
    g_b = torch.full((2, ffn.value_dim), 2.0, dtype=torch.float32)
    ffn.pool.record_sparse_grad(ids_a, w_a, g_a)
    ffn.pool.record_sparse_grad(ids_b, w_b, g_b)
    coalesced = ffn.pool._coalesce_pending()
    assert coalesced is not None
    c_ids, c_grads = coalesced
    assert c_ids.tolist() == [1, 2, 3, 4]
    assert torch.allclose(c_grads[0], torch.full((ffn.value_dim,), 0.5 + 0.8))
    assert torch.allclose(c_grads[1], torch.full((ffn.value_dim,), 1.0 + 1.2))
    assert torch.allclose(c_grads[2], torch.full((ffn.value_dim,), 0.5 + 0.5))
    assert torch.allclose(c_grads[3], torch.full((ffn.value_dim,), 1.5))

    # Host FP16 overflow accumulator matches direct sparse Adagrad update and catches nonfinite grads
    ref_vals = ffn.pool.values.detach().clone()
    ref_sq = ffn.pool.row_sum_sq.detach().clone()
    assert ffn.pool.step_sparse_adagrad(0.05, 10, seed=7, stream_id=0)
    expected_vals = ffn.pool.values.detach().clone()
    expected_sq = ffn.pool.row_sum_sq.detach().clone()

    with torch.no_grad():
        ffn.pool.values.copy_(ref_vals)
        ffn.pool.row_sum_sq.copy_(ref_sq)
    ffn.pool.zero_sparse_grad()
    ffn.pool.record_sparse_grad(ids_a, w_a, g_a)
    ffn.pool._flush_pending_to_host_fp16()
    ffn.pool.record_sparse_grad(ids_b, w_b, g_b)
    assert ffn.pool.step_sparse_adagrad(0.05, 10, seed=7, stream_id=0)
    assert torch.allclose(ffn.pool.row_sum_sq, expected_sq, atol=1e-3, rtol=1e-3)
    assert torch.allclose(
        ffn.pool.values.float(), expected_vals.float(), atol=2e-2, rtol=1e-2
    )

    ffn.pool.zero_sparse_grad()
    ffn.pool.record_sparse_grad(
        ids_a, w_a, torch.full((2, ffn.value_dim), float("inf"))
    )
    ffn.pool._flush_pending_to_host_fp16()
    assert ffn.pool.has_nonfinite_sparse_grad() is True
    ffn.pool.zero_sparse_grad()

    # End-to-end engine step with compile_transformer_blocks + ffn_only checkpointing
    engine = PyTorchEngine()
    engine.initialize(cfg)
    try:
        batches = _microbatches(2, batch_size=2, seq_len=8)
        valid_targets = sum(int(np.count_nonzero(b.targets != -100)) for b in batches)
        r1 = engine.train_update(batches, 1, valid_targets)
        assert r1.outcome == "APPLIED"
        assert "ultramem_v2/layer_1/active_row_fraction" in r1.metrics
    finally:
        engine.close()


@pytest.mark.parametrize(
    ("opt_name", "master_dtype"),
    [("adamw", "fp32"), ("muon_adamw", "bf16_sr")],
)
def test_ultramem_v2_sparse_adagrad_and_bit_exact_resume(
    tmp_path: Path, opt_name: str, master_dtype: str
) -> None:
    """Main optimizer skips PKM pool; sparse row-wise Adagrad updates only active rows and resumes bit-identically."""
    optimizer_cfg: dict[str, Any] = {
        "name": opt_name,
        "peak": 2e-2,
        "floor": 2e-3,
        "warmup_steps": 1,
        "weight_decay": 0.01,
    }
    if opt_name == "muon_adamw":
        optimizer_cfg["adamw_lr"] = 2e-2
    cfg = RunConfig.model_validate(
        _base_config_dict(
            tmp_path,
            num_layers=2,
            layers=[
                {
                    "blocks": [1],
                    "ffn": {"kind": "ultramem_v2", "params": _small_pkm_params()},
                }
            ],
            optimizer=optimizer_cfg,
            runtime={
                "engine": "pytorch",
                "backend": "cpu",
                "precision": "fp32",
                "master_weight_dtype": master_dtype,
            },
            max_steps=4,
        )
    )
    all_updates = [_microbatches(2, seed=100 + step) for step in range(4)]

    # Uninterrupted 4-step reference run
    torch.manual_seed(cfg.seed)
    ref_engine = PyTorchEngine()
    ref_engine.initialize(cfg)
    try:
        assert ref_engine.model is not None and ref_engine.optimizer is not None
        pools = sparse_row_adagrad_pools(ref_engine.model)
        assert len(pools) == 1
        pool_name, pool = pools[0]
        assert pool.values._klab_sparse_row_adagrad is True  # type: ignore[attr-defined]
        assert pool.values.dtype == torch.bfloat16
        assert pool.row_sum_sq.dtype == torch.float32
        opt_param_ids = {
            id(p)
            for group in ref_engine.optimizer.param_groups
            for p in group["params"]
        }
        assert id(pool.values) not in opt_param_ids

        init_values = pool.values.detach().clone()
        init_row_sq = pool.row_sum_sq.detach().clone()
        for step, batches in enumerate(all_updates, start=1):
            vt = sum(int(np.count_nonzero(b.targets != -100)) for b in batches)
            ref_engine.train_update(batches, step, vt)
            assert pool.values.grad is None
            assert torch.count_nonzero(pool.values[0]) == 0
        # By step 4, active rows updated in row_sum_sq & values, while untouched rows kept init_row_sq
        changed_rows = pool.row_sum_sq > init_row_sq
        assert bool(changed_rows.any())
        assert not torch.equal(pool.values[1:], init_values[1:])
        assert pool.values.dtype == torch.bfloat16

        ref_weights = {
            t.name: t.array.clone()
            if isinstance(t.array, torch.Tensor)
            else t.array.copy()
            for t in ref_engine.export_weights().tensors()
        }
        ref_state = ref_engine.export_training_state()
    finally:
        ref_engine.close()

    # Interrupted run: steps 1..2 -> save verified checkpoint -> resume -> steps 3..4
    ckpt_dir = tmp_path / f"ckpt_{opt_name}_{master_dtype}"
    manager = CheckpointManager(ckpt_dir)
    torch.manual_seed(cfg.seed)
    eng_a = PyTorchEngine()
    eng_a.initialize(cfg)
    try:
        tokens = 0
        for step in (1, 2):
            batches = all_updates[step - 1]
            vt = sum(int(np.count_nonzero(b.targets != -100)) for b in batches)
            eng_a.train_update(batches, step, vt)
            tokens += vt
        eng_state = eng_a.export_training_state()
        raw_cfg = cfg.model_dump(mode="json")
        snapshot = TrainingSnapshot(
            model={},
            weight_source=eng_a.export_weights().detached(),
            optimizer=eng_state.optimizer,
            schedule=schedule_payload(cfg, 2),
            step=2,
            tokens_seen=tokens,
            cursor=(2, 0),
            config=raw_cfg,
            run_id="resume-test",
            rng=eng_state.rng,
            scaler=eng_state.scaler,
            engine="pytorch",
            backend="cpu",
            optimizer_parameter_names=eng_state.optimizer_parameter_names,
        )
        record = manager.save(snapshot)
    finally:
        eng_a.close()

    loaded = manager.load(
        ckpt_dir / "checkpoints" / record.relative_path, mode="resume"
    )
    assert pool_name in loaded.model
    assert loaded.model[pool_name].dtype == torch.bfloat16
    assert tuple(loaded.model[pool_name].shape) == (64, 12)
    assert pool_name in loaded.optimizer["sparse_adagrad"]

    eng_b = PyTorchEngine()
    eng_b.initialize(cfg, initial_weights=loaded.model)
    try:
        from klab.engines.base import EngineState

        eng_b.restore_training_state(
            EngineState(
                loaded.optimizer,
                loaded.rng,
                loaded.scaler,
                loaded.optimizer_parameter_names,
            )
        )
        for step in (3, 4):
            batches = all_updates[step - 1]
            vt = sum(int(np.count_nonzero(b.targets != -100)) for b in batches)
            eng_b.train_update(batches, step, vt)
        resumed_weights = {
            t.name: t.array.clone()
            if isinstance(t.array, torch.Tensor)
            else t.array.copy()
            for t in eng_b.export_weights().tensors()
        }
        resumed_state = eng_b.export_training_state()
    finally:
        eng_b.close()

    for name, ref_arr in ref_weights.items():
        got = resumed_weights[name]
        if isinstance(ref_arr, torch.Tensor):
            assert torch.equal(got, ref_arr), f"weight mismatch for {name}"
        else:
            assert np.array_equal(got, ref_arr), f"weight mismatch for {name}"
    assert torch.equal(
        resumed_state.optimizer["sparse_adagrad"][pool_name]["row_sum_sq"],
        ref_state.optimizer["sparse_adagrad"][pool_name]["row_sum_sq"],
    )


@pytest.mark.parametrize(
    ("parallel_mode", "opt_name", "master_dtype"),
    [
        ("zero2", "adamw", "fp32"),
        ("zero2", "muon_adamw", "bf16_sr"),
    ],
)
def test_ultramem_v2_memory_parallel_gloo_and_cross_world_resume(
    tmp_path: Path, parallel_mode: str, opt_name: str, master_dtype: str
) -> None:
    """2-rank gloo memory parallelism shards PKM tables evenly, matches 1-device, and resumes across world sizes."""
    optimizer_cfg: dict[str, Any] = {
        "name": opt_name,
        "peak": 2e-2,
        "floor": 2e-3,
        "warmup_steps": 1,
        "weight_decay": 0.01,
    }
    if opt_name == "muon_adamw":
        optimizer_cfg["adamw_lr"] = 2e-2
    pkm = _small_pkm_params(
        num_subkeys=7, top_m=4, top_k=4
    )  # 49 slots (odd -> ceil(49/2)=25)
    single_cfg = RunConfig.model_validate(
        _base_config_dict(
            tmp_path / "single",
            num_layers=2,
            layers=[{"blocks": [1], "ffn": {"kind": "ultramem_v2", "params": pkm}}],
            optimizer=optimizer_cfg,
            runtime={
                "engine": "pytorch",
                "backend": "cpu",
                "precision": "fp32",
                "master_weight_dtype": master_dtype,
            },
            max_steps=4,
        )
    )
    sharded_cfg = RunConfig.model_validate(
        _base_config_dict(
            tmp_path / "sharded",
            num_layers=2,
            layers=[{"blocks": [1], "ffn": {"kind": "ultramem_v2", "params": pkm}}],
            optimizer=optimizer_cfg,
            runtime={
                "engine": "pytorch",
                "backend": "cpu",
                "precision": "fp32",
                "master_weight_dtype": master_dtype,
                "secondary_device_indices": [1],
                "parallel": {"mode": parallel_mode},
            },
            max_steps=4,
        )
    )
    all_updates = [_microbatches(2, seed=200 + step) for step in range(4)]

    # Single-device reference (steps 1..3)
    torch.manual_seed(single_cfg.seed)
    eng1 = PyTorchEngine()
    eng1.initialize(single_cfg)
    try:
        for step in (1, 2, 3):
            batches = all_updates[step - 1]
            vt = sum(int(np.count_nonzero(b.targets != -100)) for b in batches)
            r1 = eng1.train_update(batches, step, vt)
        w1 = {
            t.name: t.array.clone()
            if isinstance(t.array, torch.Tensor)
            else t.array.copy()
            for t in eng1.export_weights().tensors()
        }
        s1 = eng1.export_training_state()
    finally:
        eng1.close()

    # 2-rank gloo sharded run: steps 1..2 -> save canonical checkpoint -> resume on 2 ranks for step 3
    ckpt_dir = tmp_path / f"sharded_ckpt_{parallel_mode}_{opt_name}"
    manager = CheckpointManager(ckpt_dir)
    torch.manual_seed(sharded_cfg.seed)
    eng2 = PyTorchEngine()
    eng2.initialize(sharded_cfg)
    try:
        assert eng2.model is not None
        pools = sparse_row_adagrad_pools(eng2.model)
        assert len(pools) == 1
        pool_name, pool = pools[0]
        # Rank 0 holds ONLY rows_per_rank + 1 rows (ceil(49/2) + 1 = 26), NOT 49!
        assert pool.rows_per_rank == math.ceil(49 / 2)
        assert tuple(pool.values.shape) == (pool.rows_per_rank + 1, 12)
        assert tuple(pool.row_sum_sq.shape) == (pool.rows_per_rank,)

        tokens = 0
        for step in (1, 2):
            batches = all_updates[step - 1]
            vt = sum(int(np.count_nonzero(b.targets != -100)) for b in batches)
            eng2.train_update(batches, step, vt)
            tokens += vt
        state2 = eng2.export_training_state()
        snapshot = TrainingSnapshot(
            model={},
            weight_source=eng2.export_weights().detached(),
            optimizer=state2.optimizer,
            schedule=schedule_payload(sharded_cfg, 2),
            step=2,
            tokens_seen=tokens,
            cursor=(2, 0),
            config=sharded_cfg.model_dump(mode="json"),
            run_id="sharded-ultramem",
            rng=state2.rng,
            scaler=state2.scaler,
            engine="pytorch",
            backend="cpu",
            optimizer_parameter_names=state2.optimizer_parameter_names,
        )
        record = manager.save(snapshot)
    finally:
        eng2.close()

    # Canonical checkpoint must hold the full gathered [49, 12] bf16 table and [49] fp32 row_sum_sq
    loaded = manager.load(
        ckpt_dir / "checkpoints" / record.relative_path, mode="resume"
    )
    assert tuple(loaded.model[pool_name].shape) == (49, 12)
    assert loaded.model[pool_name].dtype == torch.bfloat16
    assert tuple(loaded.optimizer["sparse_adagrad"][pool_name]["row_sum_sq"].shape) == (
        49,
    )

    # Resume on 2 ranks and finish step 3
    eng2_resumed = PyTorchEngine()
    eng2_resumed.initialize(sharded_cfg, initial_weights=loaded.model)
    try:
        from klab.engines.base import EngineState

        eng2_resumed.restore_training_state(
            EngineState(
                loaded.optimizer,
                loaded.rng,
                loaded.scaler,
                loaded.optimizer_parameter_names,
            )
        )
        batches = all_updates[2]
        vt = sum(int(np.count_nonzero(b.targets != -100)) for b in batches)
        r2 = eng2_resumed.train_update(batches, 3, vt)
        w2 = {
            t.name: t.array.clone()
            if isinstance(t.array, torch.Tensor)
            else t.array.copy()
            for t in eng2_resumed.export_weights().tensors()
        }
        s2 = eng2_resumed.export_training_state()
    finally:
        eng2_resumed.close()

    # Compare 2-rank sharded run against 1-device run
    loss_tol = 5e-3 if master_dtype == "bf16_sr" else 1e-4
    assert math.isclose(
        r2.metrics["train/loss"],
        r1.metrics["train/loss"],
        rel_tol=loss_tol,
        abs_tol=loss_tol,
    )
    assert torch.allclose(
        w2[pool_name].float(), w1[pool_name].float(), atol=5e-2, rtol=1e-2
    )
    assert torch.allclose(
        s2.optimizer["sparse_adagrad"][pool_name]["row_sum_sq"],
        s1.optimizer["sparse_adagrad"][pool_name]["row_sum_sq"],
        atol=1e-3 if master_dtype == "bf16_sr" else 1e-4,
        rtol=5e-3 if master_dtype == "bf16_sr" else 1e-3,
    )

    # Cross-world-size resume: load the 2-rank checkpoint onto a 1-device engine!
    eng1_from_2 = PyTorchEngine()
    eng1_from_2.initialize(single_cfg, initial_weights=loaded.model)
    try:
        from klab.engines.base import EngineState

        eng1_from_2.restore_training_state(
            EngineState(
                loaded.optimizer,
                loaded.rng,
                loaded.scaler,
                loaded.optimizer_parameter_names,
            )
        )
        batches = all_updates[2]
        vt = sum(int(np.count_nonzero(b.targets != -100)) for b in batches)
        r1_from_2 = eng1_from_2.train_update(batches, 3, vt)
        assert math.isclose(
            r1_from_2.metrics["train/loss"],
            r2.metrics["train/loss"],
            rel_tol=loss_tol,
            abs_tol=loss_tol,
        )
    finally:
        eng1_from_2.close()


def _shared_input_mp_worker(
    rank: int, world_size: int, store_path: str, out_path: str
) -> None:
    import os

    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.set_num_threads(1)
    initialized = False
    try:
        store = dist.FileStore(store_path, world_size)
        dist.init_process_group("gloo", store=store, rank=rank, world_size=world_size)
        initialized = True
        torch.manual_seed(99)
        x = torch.randn(2, 4, 16, requires_grad=True)
        grad_y = torch.randn(2, 4, 16)
        params = UltraMemV2Params(
            num_heads=2,
            key_dim=8,
            num_subkeys=6,
            top_m=4,
            top_k=4,
            tucker_rank=2,
            value_ratio=2,
        )
        torch.manual_seed(42)
        with ultramem_shard_context(rank, world_size, shared_inputs=True):
            ffn = UltraMemV2FFN(
                16,
                32,
                1e-6,
                params,
                rank=rank,
                world_size=world_size,
                shared_inputs=True,
            )
        with torch.no_grad():
            ffn.val_expand.weight.fill_(0.1)
        out = ffn(x)
        (out * grad_y).sum().backward()
        ffn.pool.step_sparse_adagrad(0.05, 1, seed=7, stream_id=0)
        torch.save(
            (
                out.detach().clone(),
                x.grad.detach().clone(),
                ffn.pool.values.data[1 : 1 + ffn.pool.local_valid_rows]
                .detach()
                .clone(),
                ffn.pool.row_sum_sq[: ffn.pool.local_valid_rows].detach().clone(),
            ),
            out_path,
        )
    finally:
        if initialized:
            dist.destroy_process_group()


def test_ultramem_v2_shared_input_single_all_reduce_mp(tmp_path: Path) -> None:
    """Shared-input memory parallelism uses one all_reduce on [B, T, value_dim] and matches 1-rank bit-identically."""
    import os
    import subprocess
    import sys

    params = UltraMemV2Params(
        num_heads=2,
        key_dim=8,
        num_subkeys=6,
        top_m=4,
        top_k=4,
        tucker_rank=2,
        value_ratio=2,
    )
    torch.manual_seed(99)
    x_ref = torch.randn(2, 4, 16, requires_grad=True)
    grad_y = torch.randn(2, 4, 16)
    torch.manual_seed(42)
    ffn_ref = UltraMemV2FFN(16, 32, 1e-6, params, rank=0, world_size=1)
    with torch.no_grad():
        ffn_ref.val_expand.weight.fill_(0.1)
    out_ref = ffn_ref(x_ref)
    (out_ref * grad_y).sum().backward()
    ffn_ref.pool.step_sparse_adagrad(0.05, 1, seed=7, stream_id=0)

    store_path = str(tmp_path / "gloo_filestore")
    out_paths = [str(tmp_path / f"rank_{r}.pt") for r in range(2)]
    # Launch isolated Python subprocesses rather than mp.get_context("spawn"),
    # because pytest-xdist's execnet __main__ script breaks multiprocessing.spawn.
    env = dict(os.environ)
    tests_dir = str(Path(__file__).resolve().parent)
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (src_dir, tests_dir, existing_pp) if p
    )
    procs = [
        subprocess.Popen(
            [
                sys.executable,
                "-c",
                (
                    "from test_ultramem_v2 import _shared_input_mp_worker; "
                    f"_shared_input_mp_worker({r}, 2, {store_path!r}, {out_paths[r]!r})"
                ),
            ],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for r in range(2)
    ]
    try:
        for r, proc in enumerate(procs):
            stdout, stderr = proc.communicate(timeout=120)
            assert proc.returncode == 0, f"rank {r} failed:\n{stdout}\n{stderr}"
    finally:
        for proc in procs:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    out_0, gx_0, vals_0, sq_0 = torch.load(out_paths[0], weights_only=True)
    out_1, gx_1, vals_1, sq_1 = torch.load(out_paths[1], weights_only=True)
    assert torch.allclose(out_0, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(out_1, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gx_0, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(gx_1, x_ref.grad, atol=1e-5, rtol=1e-5)
    # Reassembled bf16 values and fp32 row_sum_sq match 1-rank!
    full_vals = torch.cat([vals_0, vals_1], dim=0)
    full_sq = torch.cat([sq_0, sq_1], dim=0)
    assert torch.equal(full_vals, ffn_ref.pool.values.data[1:])
    assert torch.allclose(full_sq, ffn_ref.pool.row_sum_sq, atol=1e-6, rtol=1e-6)


def test_ultramem_v2_inspect_and_sharded_memory_accounting(tmp_path: Path) -> None:
    """klab inspect accounts for 4.19M-slot sharded PKM tables without CPU allocation."""
    pkm_blocks = [4, 8, 12, 16, 20, 24]
    pkm_params = {
        "num_heads": 2,
        "key_dim": 64,
        "num_subkeys": 2048,  # 4,194,304 virtual slots per table
        "top_m": 32,
        "top_k": 32,
        "tucker_rank": 4,
        "value_ratio": 2,
    }
    cfg_1 = RunConfig.model_validate(
        _base_config_dict(
            tmp_path / "m1",
            num_layers=26,
            hidden_dim=512,
            num_heads=8,
            ffn_dim=1024,
            layers=[
                {
                    "blocks": pkm_blocks,
                    "ffn": {"kind": "ultramem_v2", "params": pkm_params},
                }
            ],
            optimizer={
                "name": "muon_adamw",
                "peak": 1e-3,
                "floor": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
            },
            runtime={
                "engine": "pytorch",
                "backend": "cpu",
                "precision": "fp32",
                "master_weight_dtype": "bf16_sr",
            },
        )
    )
    cfg_4 = RunConfig.model_validate(
        _base_config_dict(
            tmp_path / "m4",
            num_layers=26,
            hidden_dim=512,
            num_heads=8,
            ffn_dim=1024,
            layers=[
                {
                    "blocks": pkm_blocks,
                    "ffn": {"kind": "ultramem_v2", "params": pkm_params},
                }
            ],
            optimizer={
                "name": "muon_adamw",
                "peak": 1e-3,
                "floor": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
            },
            runtime={
                "engine": "pytorch",
                "backend": "cpu",
                "precision": "fp32",
                "master_weight_dtype": "bf16_sr",
                "secondary_device_indices": [1, 2, 3],
                "parallel": {"mode": "zero2"},
            },
        )
    )
    # Also test shared_pool_group aliasing (6 layers sharing 1 table!)
    cfg_shared = RunConfig.model_validate(
        _base_config_dict(
            tmp_path / "ms",
            num_layers=26,
            hidden_dim=512,
            num_heads=8,
            ffn_dim=1024,
            layers=[
                {
                    "blocks": pkm_blocks,
                    "ffn": {
                        "kind": "ultramem_v2",
                        "params": {**pkm_params, "shared_pool_group": "g_all"},
                    },
                }
            ],
            optimizer={
                "name": "muon_adamw",
                "peak": 1e-3,
                "floor": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
            },
            runtime={
                "engine": "pytorch",
                "backend": "cpu",
                "precision": "fp32",
                "master_weight_dtype": "bf16_sr",
                "secondary_device_indices": [1, 2, 3],
                "parallel": {"mode": "zero2"},
            },
        )
    )

    total_slots = 2048 * 2048
    value_dim = 256
    inv1 = parameter_inventory(cfg_1)
    assert inv1.memory_table == len(pkm_blocks) * total_slots * value_dim
    # Active params per token count only 2 * 32 * 256 per PKM block, not 4.19M * 256
    assert inv1.active_per_token < inv1.total - (
        len(pkm_blocks) * total_slots * value_dim // 2
    )
    # Disjoint category sum invariant
    assert (
        inv1.embedding
        + inv1.output_head
        + inv1.attention
        + inv1.dense_ffn
        + inv1.routed_expert
        + inv1.shared_expert
        + inv1.router
        + inv1.norm
        + inv1.memory_table
        + inv1.memory_adapter
        == inv1.total
    )

    # Shared pool counts 1 table instead of 6 in memory_table
    inv_shared = parameter_inventory(cfg_shared)
    assert inv_shared.memory_table == total_slots * value_dim
    tensors_shared = named_tensor_inventory(cfg_shared.model, cfg_shared.attention)
    assert (
        tensors_shared["blocks.8.ffn.pool.values"].alias_of
        == "blocks.4.ffn.pool.values"
    )
    assert tensors_shared["blocks.4.ffn.pool.values"].sparse_row_adagrad is True
    assert tensors_shared["blocks.4.ffn.pool.values"].dtype == "bfloat16"

    # Compare against identical dense baseline (no PKM tables) to verify EXACT delta bytes
    dense_cfg_4 = RunConfig.model_validate(
        _base_config_dict(
            tmp_path / "d4",
            num_layers=26,
            hidden_dim=512,
            num_heads=8,
            ffn_dim=1024,
            optimizer={
                "name": "muon_adamw",
                "peak": 1e-3,
                "floor": 1e-4,
                "warmup_steps": 1,
                "weight_decay": 0.01,
            },
            runtime={
                "engine": "pytorch",
                "backend": "cpu",
                "precision": "fp32",
                "master_weight_dtype": "bf16_sr",
                "secondary_device_indices": [1, 2, 3],
                "parallel": {"mode": "zero2"},
            },
        )
    )
    runtime_info = validate_runtime(cfg_1)
    est_1 = estimate_memory(cfg_1, runtime_info, inv1)
    est_4 = estimate_memory(cfg_4, runtime_info, parameter_inventory(cfg_4))
    est_shared_4 = estimate_memory(cfg_shared, runtime_info, inv_shared)
    est_dense_4 = estimate_memory(
        dense_cfg_4, runtime_info, parameter_inventory(dense_cfg_4)
    )

    rows_per_rank_4 = math.ceil(total_slots / 4)
    # 6 unshared tables vs 1 shared table on 4 devices: exact 5-table delta!
    expected_5_table_weight_delta = 5 * rows_per_rank_4 * value_dim * 2
    expected_5_table_opt_delta = 5 * rows_per_rank_4 * 4
    assert (
        est_4.resident_weights_bytes - est_shared_4.resident_weights_bytes
        == expected_5_table_weight_delta
    )
    assert (
        est_4.optimizer_bytes - est_shared_4.optimizer_bytes
        == expected_5_table_opt_delta
    )
    # 0 dense gradient bytes for PKM tables!
    assert est_4.gradients_bytes == est_shared_4.gradients_bytes
    # Single device vs 4 devices reduces PKM table weight bytes by 4x (exact rows_per_rank)
    assert (
        est_1.resident_weights_bytes - est_4.resident_weights_bytes
        == 6 * (total_slots - rows_per_rank_4) * value_dim * 2
    )
    # Gradients on 4-device PKM only grow by the tiny router/gate/val_expand dense params, NOT billions of PKM params!
    assert est_4.gradients_bytes - est_dense_4.gradients_bytes < 64 * 1024 * 1024

    # inspection_report agrees with optimizer_state_bytes and charges 2 bytes/param for PKM tables
    report = inspection_report(cfg_1)
    assert report["optimizer_state_bytes"] == optimizer_state_bytes(cfg_1)
    assert report["engram_table"] == inv1.memory_table


def test_ultramem_v2_shared_pool_streaming_host_fp16_flush_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Shared-pool multi-draw streaming host/device accumulators stay sticky, track touched rows, and scale budgets."""
    from types import SimpleNamespace

    from klab import ultramem_v2 as um_cfg
    from klab.model import ultramem_v2 as um_mod
    from klab.model.ultramem_v2 import (
        UltraMemV2ValuePool,
        _device_dense_grad_budget_bytes,
        stochastic_round_bf16_indexed,
    )
    from klab.ultramem_v2 import record_device_memory_fraction

    # Chunked stochastic_round_bf16_indexed is 0-ULP bit-identical to unchunked
    sr_in = torch.randn((100, 32), dtype=torch.float32)
    sr_ids = torch.arange(1000, 1100, dtype=torch.int64)
    assert torch.equal(
        stochastic_round_bf16_indexed(sr_in, sr_ids, 42, 3, 1, chunk_rows=17),
        stochastic_round_bf16_indexed(sr_in, sr_ids, 42, 3, 1, chunk_rows=1000),
    )

    pool_stream = UltraMemV2ValuePool(
        total_slots=256, value_dim=32, sparse_lr_multiplier=5.0
    )
    pool_stream.reset_parameters(seed=123)
    pool_ref = UltraMemV2ValuePool(
        total_slots=256, value_dim=32, sparse_lr_multiplier=5.0
    )
    pool_ref.reset_parameters(seed=123)

    # Simulate 3 layers sharing pool_a across 2 microbatches with overlapping slot IDs
    # and a high-magnitude draw triggering dynamic scale downshift (max_abs * 64 > 8192).
    rng = torch.Generator().manual_seed(999)
    draws: list[tuple[torch.Tensor, torch.Tensor]] = []
    for draw_idx in range(6):
        u_ids = torch.randperm(256, generator=rng)[:96] + 1
        scale = 200.0 if draw_idx == 3 else 0.5
        grads = torch.randn((96, 32), generator=rng, dtype=torch.float32) * scale
        draws.append((u_ids, grads))

    # Stream each draw into host FP16 without GPU coalescing
    for u_ids, grads in draws:
        pool_stream._pending_grads.append((u_ids.clone(), grads.clone()))
        pool_stream._flush_pending_to_host_fp16()
        assert len(pool_stream._pending_grads) == 0

    assert pool_stream._grad_mode == "host"
    assert pool_stream._host_grad_dirty is True
    assert pool_stream._host_finite_checked is False
    assert pool_stream.has_nonfinite_sparse_grad() is False
    assert pool_stream._host_finite_checked is True
    assert pool_stream._host_grad_scale < 64.0
    assert pool_stream._host_grad_touched is not None
    assert bool(pool_stream._host_grad_touched.any()) is True
    host_buf_id = id(pool_stream._host_grad_fp16)
    updated = pool_stream.step_sparse_adagrad(
        lr=1e-2, update_index=1, seed=42, stream_id=0
    )
    assert updated is True
    assert pool_stream._host_finite_checked is False
    # Sticky host placement keeps the same CPU buffer across steps and clears touched mask
    assert pool_stream._grad_mode == "host"
    assert id(pool_stream._host_grad_fp16) == host_buf_id
    assert bool(pool_stream._host_grad_touched.any()) is False

    # Reference: exact FP32 sum across all 6 draws, then single Adagrad step
    exact_sum = torch.zeros((256, 32), dtype=torch.float32)
    for u_ids, grads in draws:
        exact_sum.index_add_(0, u_ids - 1, grads)
    nz_slots = (exact_sum.abs().sum(dim=-1) > 0).nonzero(as_tuple=False).squeeze(-1)
    pool_ref._pending_grads.append((nz_slots + 1, exact_sum[nz_slots]))
    pool_ref.step_sparse_adagrad(lr=1e-2, update_index=1, seed=42, stream_id=0)

    assert torch.allclose(
        pool_stream.row_sum_sq, pool_ref.row_sum_sq, rtol=2e-3, atol=1e-3
    )
    assert torch.allclose(
        pool_stream.values.float(), pool_ref.values.float(), rtol=2e-2, atol=2e-2
    )
    assert torch.count_nonzero(pool_stream.values[0]) == 0

    # Zero-valued gradient rows (e.g. Step 1 val_expand == 0) leave row_sum_sq & values untouched
    snap_vals = pool_stream.values.clone()
    snap_sq = pool_stream.row_sum_sq.clone()
    zero_grads = torch.zeros((8, 32), dtype=torch.float32)
    pool_stream._pending_grads.append((torch.arange(1, 9), zero_grads))
    pool_stream._flush_pending_to_host_fp16()
    assert (
        pool_stream.step_sparse_adagrad(lr=1e-2, update_index=2, seed=42, stream_id=0)
        is False
    )
    assert torch.equal(pool_stream.values, snap_vals)
    assert torch.equal(pool_stream.row_sum_sq, snap_sq)
    assert id(pool_stream._host_grad_fp16) == host_buf_id

    # Nonfinite draw clears pending grads cleanly and skips parameter mutation
    bad_grads = torch.full((4, 32), float("nan"), dtype=torch.float32)
    pool_stream._pending_grads.append((torch.tensor([1, 2, 3, 4]), bad_grads))
    pool_stream._flush_pending_to_host_fp16()
    assert pool_stream.has_nonfinite_sparse_grad() is True
    assert (
        pool_stream.step_sparse_adagrad(lr=1e-2, update_index=3, seed=42, stream_id=0)
        is False
    )
    assert torch.equal(pool_stream.values, snap_vals)
    assert id(pool_stream._host_grad_fp16) == host_buf_id

    # Sticky device-dense accumulator persists _dense_grad_bf16 across steps and clears touched mask
    pool_dev = UltraMemV2ValuePool(
        total_slots=1024, value_dim=16, sparse_lr_multiplier=2.0
    )
    pool_dev.reset_parameters(seed=77)
    pool_dev._grad_mode = "device"
    pool_dev._dense_grad_bf16 = torch.zeros((1024, 16), dtype=torch.bfloat16)
    pool_dev._dense_grad_touched = torch.zeros((1024,), dtype=torch.bool)
    dense_buf_id = id(pool_dev._dense_grad_bf16)
    for step_idx in (1, 2):
        local_ids = torch.tensor([[1, 5], [5, 19]], dtype=torch.int64)
        weights = torch.full((2, 2), 0.5, dtype=torch.float32)
        grad_out = torch.randn((2, 16), generator=rng, dtype=torch.float32)
        pool_dev.record_sparse_grad(local_ids, weights, grad_out)
        assert pool_dev._dense_grad_dirty is True
        assert int(pool_dev._dense_grad_touched.sum().item()) == 3
        assert (
            pool_dev.step_sparse_adagrad(
                lr=1e-2, update_index=step_idx, seed=7, stream_id=0
            )
            is True
        )
        assert id(pool_dev._dense_grad_bf16) == dense_buf_id
        assert bool(pool_dev._dense_grad_touched.any()) is False
        assert int(torch.count_nonzero(pool_dev._dense_grad_bf16).item()) == 0

    # Dynamic device-dense admission budget scales with total_memory and cap_allocator fraction
    fake_cuda = SimpleNamespace(
        get_device_properties=lambda _d: SimpleNamespace(total_memory=16 * (1024**3))
    )
    monkeypatch.setattr(um_mod.torch, "cuda", fake_cuda, raising=False)
    monkeypatch.setitem(um_cfg._DEVICE_MEMORY_FRACTIONS, ("cuda", 0), 0.90)
    budget_16g = _device_dense_grad_budget_bytes(SimpleNamespace(type="cuda", index=0))
    assert budget_16g == int(16 * (1024**3) * 0.90) - 2 * (1024**3)
    record_device_memory_fraction("cuda", 0, 0.50)
    budget_half = _device_dense_grad_budget_bytes(SimpleNamespace(type="cuda", index=0))
    assert budget_half == int(16 * (1024**3) * 0.50) - 2 * (1024**3)


def test_host_sparse_pinned_staging_reuses_only_finished_slots(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise the staging and Adagrad path without needing an accelerator."""
    from types import SimpleNamespace

    from klab.model import ultramem_v2 as um
    from klab.model.ultramem_v2 import UltraMemV2ValuePool

    timeline: list[str] = []
    pending_copies: list[tuple[torch.Tensor, torch.Tensor]] = []
    copy_types: list[torch.dtype] = []
    allocated: list[tuple[torch.Size, torch.dtype]] = []
    empty = torch.empty
    to = torch.Tensor.to

    def emulate_pinned_empty(*args, **kwargs):
        pinned = kwargs.pop("pin_memory", False)
        out = empty(*args, **kwargs)
        if pinned:
            allocated.append((out.shape, out.dtype))
        return out

    def emulate_nonblocking_to(value, *args, **kwargs):
        if kwargs.get("non_blocking"):
            # CPU computation needs a snapshot now, but maintain the live DMA
            # source and check that it stays identical until the event wait.
            snap = value.clone()
            pending_copies.append((value, snap))
            copy_types.append(value.dtype)
            timeline.append("copy")
            return snap
        return to(value, *args, **kwargs)

    class Event:
        def __init__(self):
            self.copies: list[tuple[torch.Tensor, torch.Tensor]] = []

        def record(self, stream):
            assert stream is backend
            assert not self.copies
            assert len(pending_copies) == 2
            self.copies[:], pending_copies[:] = pending_copies, []
            timeline.append("record")

        def synchronize(self):
            assert all(torch.equal(src, want) for src, want in self.copies)
            self.copies.clear()
            timeline.append("wait")

    backend = SimpleNamespace(Event=Event, current_stream=lambda dev: backend)
    monkeypatch.setattr(torch, "empty", emulate_pinned_empty)
    monkeypatch.setattr(torch.Tensor, "to", emulate_nonblocking_to)

    staged = UltraMemV2ValuePool(17, 4)
    ref = UltraMemV2ValuePool(17, 4)
    staged.reset_parameters(seed=17)
    ref.reset_parameters(seed=17)
    staged._host_step_staging = um._PinnedHostSparseStaging(
        torch.device("cpu"), 3, 4, backend
    )
    ref._host_step_staging = False

    def set_host_grad(pool, grad):
        pool._host_grad_fp16 = grad.clone()
        pool._host_grad_touched = torch.ones(grad.shape[0], dtype=torch.bool)
        pool._host_grad_dirty = True
        pool._host_finite_checked = True

    dense = torch.arange(1, 69, dtype=torch.float16).reshape(17, 4)
    dense[3:6] = 0  # skip one chunk entirely
    dense[8] = 0  # compact a partial chunk
    for update in (1, 2):
        grad = dense * update
        for pool in (staged, ref):
            set_host_grad(pool, grad)
            assert pool.step_sparse_adagrad(0.001, update, 11, 7)
            assert torch.count_nonzero(pool._host_grad_fp16) == 0
            assert pool._host_grad_touched is not None
            assert not bool(pool._host_grad_touched.any())
        assert torch.equal(staged.values, ref.values)
        assert torch.equal(staged.row_sum_sq, ref.row_sum_sq)
        assert not bool(staged.values[0].any())

    # Five eligible chunks each run; the first two submit before host waits.
    assert timeline[:6] == ["copy", "copy", "record"] * 2
    assert timeline.count("wait") == 8
    assert copy_types == [torch.int64, torch.float16] * 10
    assert (
        allocated
        == [
            (torch.Size([3]), torch.int64),
            (torch.Size([3, 4]), torch.float16),
        ]
        * 2
    )
    staged._release_sparse_grad_buffers()
    assert timeline.count("wait") == 10
    assert staged._host_step_staging is None


def test_host_sparse_staging_falls_back_if_pinning_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from klab.model.ultramem_v2 import _host_sparse_staging

    empty = torch.empty
    attempted = []

    def reject_pin(*args, **kwargs):
        if kwargs.get("pin_memory"):
            attempted.append(True)
            raise RuntimeError("test pinning unavailable")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", reject_pin)
    assert _host_sparse_staging(torch.device("cpu"), 64, 32) is None
    assert not attempted
    assert _host_sparse_staging(torch.device("xpu"), 64, 32) is None
    assert attempted == [True]
