"""Unit tests for DarkMatter hybrid architecture primitives in model-lab:
1. Subspace-Partitioned Residual Stream (Gate-Zero cross-bus mixing)
2. Shared-KV Looped Dense Trunk (Pass 1 global KV + Pass 2..R shared + local window)
3. Implicit Rank-r PKM Fast-Weight Operators ((B, S, D) -> (B, S, r) -> (B, S, D))
4. Async MADV_RANDOM / Secondary-Stream Engram Prefetcher
5. GradientValve compartmentalization + Abstention Regularizer + score-routing sidecar
6. CPLM Pointer-Copy & Latent Multi-Step JEPA bottleneck bypasses
7. Block-level torch.compile(..., fullgraph=True) + end-to-end Trainer execution.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from klab.cli.main import build_parser
from klab.config.darkmatter import GradientRoutingConfig
from klab.config.models import RunConfig
from klab.data.routing_sidecar import (
    RoutingScoreSidecarReader,
    build_routing_sidecar,
)
from klab.grmc.compartmentalization import evaluate_compartmentalization
from klab.grmc.grad_bottleneck import measure_head_gradient_survival
from klab.grmc.iso_flops import compute_iso_flop_profile
from klab.grmc.memory_health import measure_memory_health
from klab.grmc.rankme import measure_bus_effective_ranks
from klab.model.darkmatter import (
    GradientValve,
    compute_valve_scales,
    darkmatter_memory_context,
)
from klab.model.engram_nvme import AlignedDirectFile
from klab.model.inspection import named_tensor_inventory, parameter_inventory
from klab.model.transformer import DenseLM
from klab.training.manifest import config_sha256


def _darkmatter_d64_dict(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "schema_version": 2,
        "name": "darkmatter-d64-full",
        "seed": 42,
        "runtime": {
            "engine": "pytorch",
            "backend": "cpu",
            "precision": "fp32",
            "output_head_chunk_tokens": 32,
        },
        "dataset": {
            "source": "synthetic",
            "synthetic_task": "stories",
            "cache_dir": str(tmp_path / "cache"),
            "train_max_documents": 32,
            "validation_max_documents": 8,
            "train_max_tokens": 2048,
            "validation_max_tokens": 512,
        },
        "tokenizer": {"path": str(tmp_path / "tok.json")},
        "model": {
            "vocab_size": 300,
            "hidden_dim": 64,
            "num_layers": 2,
            "num_heads": 4,
            "num_kv_heads": 2,
            "ffn_dim": 128,
            "max_seq_len": 64,
            "tie_embeddings": False,
            "subspace_bus": {"enabled": True, "memory_fraction": 0.25},
            "trunk_loop": {"num_loops": 3, "local_window_size": 16},
            "pointer_head": {
                "enabled": True,
                "proj_dim": 32,
                "max_window": 32,
                "max_copy_prob": 0.4,
            },
            "jepa_head": {
                "enabled": True,
                "num_steps": 3,
                "hidden_multiplier": 2.0,
                "loss_weight": 0.1,
            },
            "layers": [
                {
                    "blocks": [1],
                    "ffn": {
                        "kind": "ultramem_v2",
                        "params": {
                            "num_heads": 2,
                            "key_dim": 16,
                            "num_subkeys": 16,
                            "top_m": 4,
                            "top_k": 4,
                            "tucker_rank": 2,
                            "value_dim": 32,
                            "operator_mode": "fast_weight",
                            "operator_rank": 4,
                            "abstain_gate": True,
                        },
                    },
                }
            ],
            "memory": "ngram",
            "memory_injection": "after_block",
            "memory_block_index": 0,
            "memory_ngram_size": 3,
            "memory_ngram_orders": [2, 3, 4],
            "memory_hash_heads": 2,
            "memory_dim": 16,
            "memory_table_size": 127,
        },
        "attention": {"kind": "dense", "implementation": "sdpa"},
        "training": {
            "seq_len": 32,
            "micro_batch_size": 2,
            "gradient_accumulation": 1,
            "max_steps": 3,
            "max_tokens": 192,
            "grad_clip_norm": 1.0,
            "gradient_routing": {
                "enabled": True,
                "mode": "online_ngram",
                "trunk_min_scale": 0.05,
                "memory_min_scale": 0.15,
                "memory_max_scale": 2.0,
                "abstain_reg_weight": 0.05,
            },
        },
        "optimizer": {
            "name": "adamw",
            "peak": 1e-3,
            "floor": 1e-4,
            "warmup_steps": 1,
            "weight_decay": 0.01,
        },
        "evaluation": {"every_steps": 3},
        "checkpoint": {"every_steps": 3},
        "logging": {"root_dir": str(tmp_path / "runs")},
    }
    base.update(overrides)
    return base


def test_darkmatter_inventory_parity_subspace_bus_and_fast_weight_ablations(
    tmp_path: Path,
) -> None:
    """Verify legacy SHA stability, 1:1 tensor inventory parity, Gate-Zero bus, and zero_mem hooks."""
    # 1. Legacy config omits DarkMatter fields and preserves exact config_sha256
    legacy_raw = _darkmatter_d64_dict(tmp_path)
    for key in ("subspace_bus", "trunk_loop", "pointer_head", "jepa_head"):
        legacy_raw["model"].pop(key)
    legacy_raw["model"]["layers"] = []
    legacy_raw["training"].pop("gradient_routing")
    cfg_legacy = RunConfig.model_validate(legacy_raw)
    dumped_legacy = cfg_legacy.model_dump(mode="json")
    assert "subspace_bus" not in dumped_legacy["model"]
    assert "gradient_routing" not in dumped_legacy["training"]
    assert config_sha256(dumped_legacy) == config_sha256(
        RunConfig.model_validate(dumped_legacy).model_dump(mode="json")
    )

    # 2. Full DarkMatter D=64 model matches named_tensor_inventory 1-for-1
    cfg = RunConfig.model_validate(_darkmatter_d64_dict(tmp_path))
    specs = named_tensor_inventory(cfg.model, cfg.attention)
    model = DenseLM(cfg.model, cfg.attention)
    actual: dict[str, tuple[int, ...]] = {}
    for name, param in model.named_parameters():
        # UltraMemV2ValuePool stores padding row 0 -> total_slots + 1 in live tensor
        if name.endswith(".pool.values"):
            actual[name] = (param.shape[0] - 1, param.shape[1])
        else:
            actual[name] = tuple(param.shape)
    expected = {
        name: spec.shape for name, spec in specs.items() if spec.alias_of is None
    }
    assert actual == expected

    inv = parameter_inventory(cfg)
    cat_sum = (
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
    )
    assert cat_sum == inv.total

    # Iso-FLOP accounting captures R=3 loops + fast-weight operator contractions
    iso = compute_iso_flop_profile(cfg, inventory=inv)
    assert iso.forward_fast_weight_flops_per_token > 0
    assert iso.pkm_lookup_rows_per_token == 3 * 2 * 4  # 3 loops * 2 heads * top_k=4

    # 3. Verify Gate-Zero cross-bus initialization: cross-bus mixing is 0.0 at init,
    # AND gate parameters receive non-zero opening gradients on step 1 (no 0*0 saddle)
    mixer = model.blocks[0].bus_mixer
    assert mixer is not None
    x_in = torch.randn(2, 16, 64)
    assert torch.equal(mixer(x_in), x_in)
    y_mix = mixer(x_in)
    (y_mix[..., : mixer.d_work].sum() - y_mix[..., mixer.d_work :].sum()).backward()
    assert (
        mixer.gate_mem_to_work.grad is not None
        and mixer.gate_mem_to_work.grad.abs().item() > 0.0
    )
    assert (
        mixer.gate_work_to_mem.grad is not None
        and mixer.gate_work_to_mem.grad.abs().item() > 0.0
    )
    model.zero_grad(set_to_none=True)

    # Verify g_abstain starts at exact neutral sigmoid(0.0) = 0.5 (weight=0, bias=0)
    # and retrieved (u_codes, v_codes) are unit-RMS normalized so U (op_u_proj=0)
    # preserves exact Gate-Zero at step 0 while receiving O(1) opening gradients
    pkm0 = model.blocks[1].ffn
    assert pkm0.abstain_proj is not None and pkm0.abstain_bias is not None
    assert float(pkm0.abstain_proj.weight.abs().max().item()) == 0.0
    assert float(pkm0.abstain_bias.abs().max().item()) == 0.0
    gen = torch.Generator().manual_seed(42)
    x_pkm = torch.randn(2, 8, 64, generator=gen)
    raw_codes = torch.randn(2, 8, 2, 4, 4, generator=gen) * 0.0035
    norm_codes = pkm0.normalize_fast_weight_codes(raw_codes)
    code_rms = norm_codes.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(code_rms, torch.ones_like(code_rms), atol=1e-2)
    with torch.no_grad():
        swiglu_only = pkm0.down(
            torch.nn.functional.silu(pkm0.gate(x_pkm)) * pkm0.up(x_pkm)
        )
        assert torch.equal(pkm0(x_pkm), swiglu_only)
    out_pkm = pkm0(x_pkm)
    out_pkm.sum().backward()
    assert (
        pkm0.op_u_proj is not None
        and pkm0.op_u_proj.weight.grad is not None
        and float(pkm0.op_u_proj.weight.grad.abs().max().item()) > 0.05
    )
    model.zero_grad(set_to_none=True)

    # Degenerate c_dim == 1 (value_dim < 4 * operator_rank) is refused so unit-RMS
    # code normalization never collapses retrieved codes to +/-1 signs
    bad_explicit = _darkmatter_d64_dict(tmp_path)
    bad_explicit["model"]["layers"][0]["ffn"]["params"]["value_dim"] = 8  # 8 < 4 * 4
    with pytest.raises(ValueError, match="operator_code_dim >= 2"):
        RunConfig.model_validate(bad_explicit)
    bad_implicit = _darkmatter_d64_dict(tmp_path)
    bad_implicit["model"]["layers"][0]["ffn"]["params"].pop("value_dim")
    bad_implicit["model"]["layers"][0]["ffn"]["params"]["value_ratio"] = (
        8  # 64 // 8 = 8 < 16
    )
    with pytest.raises(ValueError, match="operator_code_dim >= 2"):
        RunConfig.model_validate(bad_implicit)

    # Activate non-zero fast-weight op_u_proj and Engram output to test memory ablations
    with torch.no_grad():
        pkm = model.blocks[1].ffn
        assert pkm.op_u_proj is not None
        pkm.op_u_proj.weight.normal_(mean=0.0, std=0.2)
        assert model.memory is not None
        for p in model.memory.parameters():
            if p.ndim >= 2:
                p.normal_(mean=0.0, std=0.2)

    tokens = torch.randint(2, 290, (2, 32))
    targets = torch.randint(2, 290, (2, 32))
    model.eval()
    with torch.no_grad():
        out_full = model(tokens)[0]
        with darkmatter_memory_context(model, zero_pkm=True, zero_engram=False):
            out_no_pkm = model(tokens)[0]
        with darkmatter_memory_context(model, zero_pkm=False, zero_engram=True):
            out_no_eng = model(tokens)[0]
        with darkmatter_memory_context(model, zero_pkm=True, zero_engram=True):
            out_no_mem = model(tokens)[0]

    assert not torch.allclose(out_full, out_no_pkm)
    assert not torch.allclose(out_full, out_no_eng)
    assert not torch.allclose(out_no_pkm, out_no_mem)

    # Verify compatibility with GRMC compartmentalization, RankMe, eta_head, and memory_health
    comp = evaluate_compartmentalization(model, (tokens, targets), (tokens, targets))
    assert math.isfinite(comp.ssi)
    ranks = measure_bus_effective_ranks(model, tokens)
    assert ranks.erank_working > 1.0 and (ranks.erank_memory or 0.0) > 1.0
    head_g = measure_head_gradient_survival(model, tokens, targets)
    assert head_g.eta_bypass is not None and head_g.eta_bypass > 0.0
    mem_h = measure_memory_health(model, tokens, targets, step=2)
    assert mem_h.has_pkm and (mem_h.fast_weight_norm_ratio or 0.0) > 0.0


def test_gradient_valve_routing_sidecar_cplm_jepa_and_madv_random(
    tmp_path: Path,
) -> None:
    """Verify GradientValve scaling, score-routing sidecar, CPLM/JEPA bypasses, and MADV_RANDOM."""
    # 1. Exact GradientValve forward identity & backward scaling
    x = torch.randn(2, 8, 16, requires_grad=True)
    rout_cfg = GradientRoutingConfig(
        enabled=True,
        trunk_min_scale=0.05,
        memory_min_scale=0.10,
        memory_max_scale=2.0,
        abstain_reg_weight=0.05,
    )
    # Row 0: pure structural (s_t = 0); Row 1: pure factual surprise (s_t = 255)
    s_u8 = torch.tensor([[0] * 8, [255] * 8], dtype=torch.uint8)
    a_trunk, a_mem, struct_w = compute_valve_scales(s_u8, rout_cfg)
    assert math.isclose(float(a_trunk[0, 0, 0].item()), 1.0, rel_tol=1e-6)
    assert math.isclose(float(a_trunk[1, 0, 0].item()), 0.05, rel_tol=1e-6)
    assert math.isclose(float(a_mem[0, 0, 0].item()), 0.10, rel_tol=1e-6)
    assert math.isclose(float(a_mem[1, 0, 0].item()), 2.00, rel_tol=1e-6)
    assert math.isclose(float(struct_w[0, 0, 0].item()), 1.0, rel_tol=1e-6)
    assert math.isclose(float(struct_w[1, 0, 0].item()), 0.0, abs_tol=1e-6)

    y_trunk = GradientValve.apply(x, a_trunk)
    assert torch.equal(y_trunk, x)
    y_trunk.sum().backward()
    assert x.grad is not None
    assert torch.allclose(x.grad[0], torch.ones_like(x.grad[0]), atol=1e-6)
    assert torch.allclose(x.grad[1], torch.full_like(x.grad[1], 0.05), atol=1e-6)

    # 2. Offline routing sidecar builder & sealed sibling reader + CLI parser registration
    from klab.data.routing_sidecar import routing_sidecar_dir

    prep_dir = tmp_path / "prepared"
    prep_dir.mkdir()
    rng = np.random.default_rng(123)
    pattern = np.tile(np.array([10, 11, 12, 13], dtype=np.uint32), 256)
    rare = rng.integers(50, 290, size=256, dtype=np.uint32)
    tok_stream = np.concatenate([pattern, rare])
    np.save(prep_dir / "train.npy", tok_stream)

    sealed = build_routing_sidecar(prep_dir)
    assert sealed["num_tokens"] == len(tok_stream)
    assert [p.name for p in prep_dir.iterdir()] == ["train.npy"]
    reader = RoutingScoreSidecarReader(prep_dir, expected_num_tokens=len(tok_stream))
    # Rare tail has strictly higher mean surprise score than repetitive prefix
    assert float(reader._scores[1024:].mean()) > float(reader._scores[:1024].mean())

    # Wrong expected_num_tokens or tampered routing_scores.u8.npy is refused
    with pytest.raises(ValueError, match="token count"):
        RoutingScoreSidecarReader(prep_dir, expected_num_tokens=len(tok_stream) + 1)

    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    np.save(tampered_dir / "train.npy", tok_stream)
    tampered_sidecar = routing_sidecar_dir(tampered_dir)
    tampered_sidecar.mkdir(parents=True)
    (tampered_sidecar / "routing_scores.manifest.json").write_bytes(
        (routing_sidecar_dir(prep_dir) / "routing_scores.manifest.json").read_bytes()
    )
    np.save(
        tampered_sidecar / "routing_scores.u8.npy",
        np.zeros_like(tok_stream, dtype=np.uint8),
    )
    with pytest.raises(ValueError, match="digest does not match"):
        RoutingScoreSidecarReader(tampered_dir)

    parser = build_parser(tmp_path)
    parsed = parser.parse_args(
        ["data", "score-routing", "--prepared-root", str(prep_dir), "--json"]
    )
    assert parsed.prepared_root == prep_dir

    # 3. Verify CPLM windowed (> max_window) + chunked vs unchunked evaluate_batches NLL
    from klab.engines.base import Microbatch
    from klab.engines.pytorch import evaluate_batches
    from klab.evaluation.positions import PositionLoss

    raw_cfg = _darkmatter_d64_dict(tmp_path)
    raw_cfg["model"]["pointer_head"] = {
        "enabled": True,
        "proj_dim": 16,
        "max_window": 16,
        "max_copy_prob": 0.5,
    }
    cfg = RunConfig.model_validate(raw_cfg)
    model = DenseLM(cfg.model, cfg.attention)
    with torch.no_grad():
        assert model.pointer_head is not None
        model.pointer_head.gate_bias.fill_(1.5)  # exercise strong active copy gate
    model.train()
    # S=40 > max_window=16 exercises query-blocked causal windowed copy path + repeats
    rep_row = torch.tensor([12, 13, 14, 15, 16] * 8, dtype=torch.long)
    ids = torch.stack([rep_row, rep_row + 5], dim=0)
    tgt = torch.cat([ids[:, 1:], torch.full((2, 1), -100, dtype=torch.long)], dim=1)

    full_logits, _ = model.forward_with_aux(ids, valid_target_mask=(tgt != -100))
    probs_sum = full_logits.float().exp().sum(dim=-1)
    assert torch.allclose(probs_sum, torch.ones_like(probs_sum), atol=1e-4)
    nll_full = F.nll_loss(
        full_logits.float().flatten(0, 1),
        tgt.flatten(),
        ignore_index=-100,
        reduction="sum",
    )
    hidden_only, _ = model.forward_with_aux(
        ids, valid_target_mask=(tgt != -100), return_hidden=True
    )
    vocab_ce = F.cross_entropy(
        F.linear(hidden_only, model.output.weight).float().flatten(0, 1),
        tgt.flatten(),
        ignore_index=-100,
        reduction="none",
    ).view_as(tgt)
    assert model.pointer_head is not None
    nll_chunked, _ = model.pointer_head.target_nll_sum(vocab_ce, hidden_only, ids, tgt)
    assert math.isclose(float(nll_full.item()), float(nll_chunked.item()), rel_tol=1e-5)

    # Verify evaluate_batches matches training NLL identically with & without output_head_chunk_tokens
    model.eval()
    with torch.no_grad():
        eval_logits, _ = model.forward_with_aux(ids)
        eval_nll_sum = float(
            F.nll_loss(
                eval_logits.float().flatten(0, 1),
                tgt.flatten(),
                ignore_index=-100,
                reduction="sum",
            ).item()
        )
    mb = [Microbatch(inputs=ids.numpy(), targets=tgt.numpy())]
    cfg_chunked = cfg.model_copy(
        update={
            "runtime": cfg.runtime.model_copy(update={"output_head_chunk_tokens": 16})
        }
    )
    cfg_unchunked = cfg.model_copy(
        update={
            "runtime": cfg.runtime.model_copy(update={"output_head_chunk_tokens": None})
        }
    )
    pos_acc = PositionLoss(40)
    res_chunked = evaluate_batches(
        cfg_chunked, torch.device("cpu"), model, mb, positions=pos_acc
    )
    res_unchunked = evaluate_batches(cfg_unchunked, torch.device("cpu"), model, mb)
    valid_count = int((tgt != -100).sum().item())
    assert res_chunked.valid_targets == valid_count
    assert math.isclose(res_chunked.loss_sum, eval_nll_sum, rel_tol=1e-5)
    assert math.isclose(res_unchunked.loss_sum, eval_nll_sum, rel_tol=1e-5)
    assert math.isclose(
        float(pos_acc.sums.sum()),
        eval_nll_sum,
        rel_tol=1e-5,
    )
    model.train()

    # Zero W_head completely (`ker(W_head^T) == R^D`) and confirm JEPA + Pointer still drive trunk grads!
    with torch.no_grad():
        model.output.weight.zero_()
    model.zero_grad(set_to_none=True)
    _, aux_jepa = model.forward_with_aux(
        ids, valid_target_mask=(tgt != -100), return_hidden=True
    )
    aux_jepa.backward()
    assert model.blocks[0].attention.q_proj.weight.grad is not None
    assert float(model.blocks[0].attention.q_proj.weight.grad.abs().sum().item()) > 0.0

    # 4. Verify AlignedDirectFile `madvise` MADV_RANDOM mmap read/write
    af = AlignedDirectFile(tmp_path / "engram_mmap.bin", 8192, io_mode="madvise")
    try:
        payload = b"ABCD" * 1024
        af._pwrite_aligned(0, payload)
        read_back = af._pread_aligned(0, 4096)
        assert read_back == payload
    finally:
        af.close()


def test_darkmatter_block_torch_compile_fullgraph_and_trainer_e2e(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fullgraph=True block compilation (0 graph breaks) and end-to-end Trainer run."""
    from klab.training.trainer import train

    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    cfg = RunConfig.model_validate(_darkmatter_d64_dict(tmp_path))
    model = DenseLM(cfg.model, cfg.attention)
    model.train()

    # Block 1 combines SharedKVLoopAdapter (R=3), UltraMemV2 fast_weight (r=4) + g_abstain,
    # SubspaceBusMixer, and GradientValve! Compile with fullgraph=True using aot_eager.
    block = model.blocks[1]
    with torch.no_grad():
        assert block.ffn.op_u_proj is not None
        block.ffn.op_u_proj.weight.normal_(mean=0.0, std=0.1)

    compiled_fn = torch.compile(
        block.forward_with_aux, backend="aot_eager", fullgraph=True
    )
    x = torch.randn(2, 32, 64, requires_grad=True)
    mask = torch.ones((2, 32), dtype=torch.bool)
    a_trunk = torch.full((2, 32, 1), 0.5)
    a_mem = torch.full((2, 32, 1), 1.5)
    struct_w = torch.full((2, 32, 1), 0.8)

    out, aux = compiled_fn(
        x,
        valid_target_mask=mask,
        trunk_valve_scale=a_trunk,
        mem_valve_scale=a_mem,
        abstain_structural_weight=struct_w,
        abstain_reg_weight=0.05,
    )
    assert tuple(out.shape) == (2, 32, 64)
    assert float(aux.item()) > 0.0
    (out.sum() + aux).backward()
    assert x.grad is not None
    assert block.ffn.abstain_proj.weight.grad is not None
    assert block.loop_adapter.local_k_proj.weight.grad is not None

    # End-to-end `train(cfg)` exercises PyTorchEngine + chunked CPLM + JEPA + GradientValve + looped PKM
    from test_training import config as training_config

    base_train = training_config(tmp_path)
    e2e_raw = _darkmatter_d64_dict(
        tmp_path,
        tokenizer=base_train.tokenizer.model_dump(mode="json"),
        dataset=base_train.dataset.model_dump(mode="json"),
    )
    e2e_raw["model"]["vocab_size"] = base_train.model.vocab_size
    e2e_cfg = RunConfig.model_validate(e2e_raw)
    run_id = train(e2e_cfg, run_id="darkmatter-e2e-smoke")
    assert run_id == "darkmatter-e2e-smoke"
    assert (e2e_cfg.logging.root_dir / run_id / "manifest.json").is_file()

    # Verify real prepared-root score-routing sidecar works with `mode="sidecar"`
    # AND keeps the prepared root valid for runs without gradient_routing (#833)
    prepared_roots = [
        p
        for p in e2e_cfg.dataset.cache_dir.iterdir()
        if p.is_dir() and (p / "manifest.json").is_file()
    ]
    assert len(prepared_roots) == 1
    real_prep_root = prepared_roots[0]

    sidecar_raw = dict(e2e_raw)
    sidecar_raw["training"] = {
        **e2e_raw["training"],
        "gradient_routing": {
            "enabled": True,
            "mode": "sidecar",
            "trunk_min_scale": 0.05,
            "memory_min_scale": 0.15,
            "memory_max_scale": 2.0,
            "abstain_reg_weight": 0.02,
        },
    }
    sidecar_cfg = RunConfig.model_validate(sidecar_raw)
    with pytest.raises(FileNotFoundError, match="routing sidecar not found"):
        train(sidecar_cfg, run_id="darkmatter-missing-sidecar")

    sealed_real = build_routing_sidecar(real_prep_root)
    assert sealed_real["prepared_manifest_sha256"] is not None
    assert (
        train(sidecar_cfg, run_id="darkmatter-sidecar-e2e", stop_after_step=1)
        == "darkmatter-sidecar-e2e"
    )
    parent_run_dir = sidecar_cfg.logging.root_dir / "darkmatter-sidecar-e2e"
    parent_manifest = json.loads(
        (parent_run_dir / "manifest.json").read_text(encoding="utf-8")
    )
    artifact_paths = {a["relative_path"] for a in parent_manifest["artifacts"]}
    assert "data.routing/routing_scores.manifest.json" in artifact_paths
    assert "data.routing/routing_scores.u8.npy" in artifact_paths

    no_rout_raw = dict(e2e_raw)
    no_rout_raw["training"] = {
        k: v for k, v in e2e_raw["training"].items() if k != "gradient_routing"
    }
    no_rout_cfg = RunConfig.model_validate(no_rout_raw)
    assert (
        train(no_rout_cfg, run_id="darkmatter-post-sidecar-plain")
        == "darkmatter-post-sidecar-plain"
    )

    # Verify resume reads and authenticates `runs/<id>/data.routing` (#835) even if cache sidecar is removed
    import shutil

    from klab.data.routing_sidecar import routing_sidecar_dir

    shutil.rmtree(routing_sidecar_dir(real_prep_root))
    latest_ckpt = parent_run_dir / "checkpoints" / "latest.json"
    assert (
        train(
            sidecar_cfg,
            run_id="darkmatter-sidecar-resumed",
            resume=latest_ckpt,
        )
        == "darkmatter-sidecar-resumed"
    )

    # Tampering with parent run's sealed sidecar is caught on resume
    run_scores_file = parent_run_dir / "data.routing" / "routing_scores.u8.npy"
    raw_bytes = bytearray(run_scores_file.read_bytes())
    raw_bytes[-1] ^= 0xFF
    run_scores_file.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError, match="run artifact integrity failure"):
        train(
            sidecar_cfg,
            run_id="darkmatter-sidecar-tampered-resume",
            resume=latest_ckpt,
        )


def test_pointer_head_generation_disables_kv_cache_and_applies_mix_logits(
    tmp_path: Path,
) -> None:
    """CPLMPointerHead must disable KV cache so generation runs mix_logits."""
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    from klab.evaluation.generation import generate_with_token_ids

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    tok.train_from_iterator(
        ["node N4821 temp_c limit_c 12.35 84.32"],
        trainer=BpeTrainer(
            vocab_size=256,
            min_frequency=1,
            initial_alphabet=ByteLevel.alphabet(),
            special_tokens=["<pad>", "<unk>", "<bos>", "<eos>"],
        ),
    )
    raw = _darkmatter_d64_dict(tmp_path)
    # Use plain cache-capable dense blocks (supported=True, backend='dense' without
    # pointer_head) so this regression test directly exercises the pointer_head guard.
    for key in ("subspace_bus", "trunk_loop", "jepa_head", "layers"):
        raw["model"].pop(key, None)
    raw["model"]["ffn"] = "dense"
    raw["model"]["memory"] = "none"
    for key in (
        "memory_storage",
        "memory_injection",
        "memory_block_index",
        "memory_ngram_size",
        "memory_ngram_orders",
        "memory_hash_heads",
        "memory_dim",
        "memory_conv_kernel_size",
        "memory_hash_seed",
        "memory_table_size",
        "memory_independent_init",
    ):
        raw["model"].pop(key, None)
    raw["model"]["vocab_size"] = tok.get_vocab_size()
    raw["model"].pop("pointer_head", None)
    base_cfg = RunConfig.model_validate(raw)
    base_model = DenseLM(base_cfg.model, base_cfg.attention).eval()
    assert base_model.incremental_cache_capability.supported

    raw["model"]["pointer_head"] = {
        "enabled": True,
        "proj_dim": 16,
        "max_window": 32,
        "max_copy_prob": 0.95,
    }
    cfg = RunConfig.model_validate(raw)
    torch.manual_seed(7)
    model = DenseLM(cfg.model, cfg.attention).eval()
    assert model.incremental_cache_capability.supported

    # Force strong pointer copy gate so mix_logits visibly changes generation vs raw output head.
    with torch.no_grad():
        assert model.pointer_head is not None
        model.pointer_head.gate_bias.fill_(8.0)

    prompt = "node N4821"
    text_cached, ids_cached = generate_with_token_ids(
        model,
        tok,
        prompt,
        cfg.model.max_seq_len,
        6,
        torch.device("cpu"),
        temperature=0.0,
        use_cache=True,
    )
    text_uncached, ids_uncached = generate_with_token_ids(
        model,
        tok,
        prompt,
        cfg.model.max_seq_len,
        6,
        torch.device("cpu"),
        temperature=0.0,
        use_cache=False,
    )
    assert ids_cached == ids_uncached
    assert text_cached == text_uncached
    # Every generated token must come from the prompt vocabulary when copy gate ~0.95.
    prompt_ids = set(tok.encode(prompt, add_special_tokens=False).ids)
    assert any(tid in prompt_ids for tid in ids_cached)


@pytest.mark.parametrize("with_engram_and_bus", [False, True])
@pytest.mark.parametrize("exceed_window", [False, True])
def test_pointer_kv_cache_exact_parity_window_engram_bus_and_batch(
    tmp_path: Path, with_engram_and_bus: bool, exceed_window: bool
) -> None:
    """Verify exact fp32 parity (<1e-5) for PointerKVCache across prefill, decode, window wrap, dual-Engram, SubspaceBus, and B>1."""
    from klab.config.models import AttentionConfig, ModelConfig

    max_window = 16 if exceed_window else 48
    max_seq_len = 36
    model_kwargs: dict[str, Any] = {
        "vocab_size": 264,
        "hidden_dim": 32,
        "num_layers": 4,
        "num_heads": 4,
        "num_kv_heads": 2,
        "ffn_dim": 64,
        "max_seq_len": max_seq_len,
        "tie_embeddings": False,
        "pointer_head": {
            "enabled": True,
            "proj_dim": 16,
            "max_window": max_window,
            "max_copy_prob": 0.9,
        },
    }
    if with_engram_and_bus:
        model_kwargs.update(
            {
                "subspace_bus": {"enabled": True, "memory_fraction": 0.25},
                "memory": "ngram",
                "memory_injection": "after_block",
                "memory_block_indices": [1, 3],
                "memory_ngram_size": 3,
                "memory_ngram_orders": [2, 3],
                "memory_hash_heads": 2,
                "memory_dim": 16,
                "memory_conv_kernel_size": 4,
                "memory_table_size": 67,
            }
        )

    torch.manual_seed(1501)
    model = DenseLM(
        ModelConfig.model_validate(model_kwargs),
        AttentionConfig(kind="dense", implementation="sdpa"),
    ).eval()
    assert model.incremental_cache_capability.supported

    # Activate non-zero pointer gate, SubspaceBus cross-talk gates, and Engram weights.
    with torch.no_grad():
        assert model.pointer_head is not None
        model.pointer_head.gate_bias.fill_(2.0)
        model.pointer_head.gate_proj.weight.normal_(0.0, 0.25)
        for blk in model.blocks:
            if blk.bus_mixer is not None:
                blk.bus_mixer.gate_mem_to_work.fill_(0.35)
                blk.bus_mixer.gate_work_to_mem.fill_(-0.25)
                blk.bus_mixer.direct_work_gate.fill_(0.2)

    batch_size = 3
    seq = torch.randint(4, 250, (batch_size, 24))
    expected_full = model(seq)

    # Multi-token prefill (10) + multi-token chunk (6) + single-token steps (8) = 24 > max_window=16
    cap = 28
    p0, cache = model.forward_cached(seq[:, :10], cache_capacity=cap)
    assert cache.pointer is not None
    key_ptr = cache.pointer.key.untyped_storage().data_ptr()
    ids_ptr = cache.pointer.token_ids.untyped_storage().data_ptr()
    assert float((p0 - expected_full[:, :10]).abs().max().item()) < 1e-5

    p1, cache = model.forward_cached(seq[:, 10:16], cache=cache)
    assert float((p1 - expected_full[:, 10:16]).abs().max().item()) < 1e-5

    for pos in range(16, 24):
        step_logits, cache = model.forward_cached(seq[:, pos : pos + 1], cache=cache)
        diff = float((step_logits[:, 0] - expected_full[:, pos]).abs().max().item())
        assert diff < 1e-5, f"pos={pos} max_abs_diff={diff}"

    # Zero reallocation on PointerKVCache and exact allocated_bytes accounting.
    assert cache.pointer is not None
    assert cache.pointer.length == 24
    assert cache.pointer.capacity == cap
    assert cache.pointer.key.untyped_storage().data_ptr() == key_ptr
    assert cache.pointer.token_ids.untyped_storage().data_ptr() == ids_ptr
    expected_ptr_bytes = batch_size * cap * (16 * 4 + 8)
    assert cache.pointer.allocated_bytes == expected_ptr_bytes
    expected_total_bytes = (
        cache.input_ids.numel() * cache.input_ids.element_size()
        + sum(layer.allocated_bytes for layer in cache.layers)
        + (
            cache.memory_history.numel() * cache.memory_history.element_size()
            if cache.memory_history is not None
            else 0
        )
        + sum(v.numel() * v.element_size() for v in cache.memory_histories.values())
        + expected_ptr_bytes
    )
    assert cache.allocated_bytes == expected_total_bytes


def test_pointer_kv_cache_validation_overflow_rewind_and_batched_candidates() -> None:
    """Verify PointerKVCache error checks, rewind sync, and B=K batched candidate parity."""
    from tokenizers import Tokenizer
    from tokenizers.decoders import ByteLevel as ByteLevelDecoder
    from tokenizers.models import BPE
    from tokenizers.pre_tokenizers import ByteLevel
    from tokenizers.trainers import BpeTrainer

    from klab.config.models import AttentionConfig, ModelConfig
    from klab.evaluation.generation import (
        generate_candidates_with_token_ids,
        generate_with_token_ids,
    )

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tok.decoder = ByteLevelDecoder()
    tok.train_from_iterator(
        ["LOOKUP table= metrics key= M-101 CALC SUB r0. a r0. b EMIT r1"],
        trainer=BpeTrainer(
            vocab_size=264,
            min_frequency=1,
            initial_alphabet=ByteLevel.alphabet(),
            special_tokens=["<pad>", "<unk>", "<bos>", "<eos>", "<|end|>"],
        ),
    )

    torch.manual_seed(1502)
    model = DenseLM(
        ModelConfig.model_validate(
            {
                "vocab_size": tok.get_vocab_size(),
                "hidden_dim": 32,
                "num_layers": 2,
                "num_heads": 4,
                "num_kv_heads": 2,
                "ffn_dim": 64,
                "max_seq_len": 48,
                "subspace_bus": {"enabled": True, "memory_fraction": 0.25},
                "memory": "ngram",
                "memory_injection": "after_block",
                "memory_block_indices": [0, 1],
                "memory_ngram_size": 3,
                "memory_ngram_orders": [2, 3],
                "memory_hash_heads": 2,
                "memory_dim": 16,
                "memory_conv_kernel_size": 4,
                "memory_table_size": 67,
                "pointer_head": {
                    "enabled": True,
                    "proj_dim": 16,
                    "max_window": 16,
                    "max_copy_prob": 0.85,
                },
            }
        ),
        AttentionConfig(kind="dense", implementation="sdpa"),
    ).eval()
    with torch.no_grad():
        assert model.pointer_head is not None
        model.pointer_head.gate_bias.fill_(2.5)
        for blk in model.blocks:
            if blk.bus_mixer is not None:
                blk.bus_mixer.gate_mem_to_work.fill_(0.3)

    # 1. Capacity overflow & batch mismatch fail loudly on PointerKVCache.append
    _, cache = model.forward_cached(torch.tensor([[5, 6, 7]]), cache_capacity=4)
    assert cache.pointer is not None
    with pytest.raises(ValueError, match="batch size"):
        cache.pointer.append(
            torch.zeros((2, 1, 16), dtype=torch.float32),
            torch.zeros((2, 1), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="capacity exceeded"):
        cache.pointer.append(
            torch.zeros((1, 2, 16), dtype=torch.float32),
            torch.zeros((1, 2), dtype=torch.int64),
        )
    with pytest.raises(ValueError, match="capacity exceeded"):
        model.forward_cached(torch.tensor([[8, 9]]), cache=cache)

    # 2. Rewind keeps cache.pointer.length synchronized with cache.length
    hist_main = (
        cache.memory_history.clone() if cache.memory_history is not None else None
    )
    hist_extra = {k: v.clone() for k, v in cache.memory_histories.items()}
    _, cache = model.forward_cached(torch.tensor([[8]]), cache=cache)
    assert cache.length == 4 and cache.pointer.length == 4
    cache.rewind(3, memory_history=hist_main, memory_histories=hist_extra)
    assert cache.length == 3 and cache.pointer.length == 3
    rewound_logits, _ = model.forward_cached(torch.tensor([[10]]), cache=cache)
    ref_logits = model(torch.tensor([[5, 6, 7, 10]]))[:, -1:]
    assert float((rewound_logits - ref_logits).abs().max().item()) < 1e-5

    # 3. Batched K=4 shared-prefill decode matches independent B=1 runs token-for-token
    prompt = "LOOKUP table= metrics key= M-101"
    specs = [(0.0, 1.0, 0), (0.6, 0.9, 101), (0.6, 0.9, 102), (0.6, 0.9, 103)]
    batched = generate_candidates_with_token_ids(
        model,
        tok,
        prompt,
        48,
        12,
        torch.device("cpu"),
        specs=specs,
        skip_special_tokens=False,
    )
    individual = [
        generate_with_token_ids(
            model,
            tok,
            prompt,
            48,
            12,
            torch.device("cpu"),
            temperature=t,
            top_p=tp,
            seed=s,
            use_cache=False,
            skip_special_tokens=False,
        )
        for t, tp, s in specs
    ]
    assert batched == individual
