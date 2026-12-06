"""Conservative memory accounting, policy proposals, and update measurements."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from threading import Event, Lock, Thread
from time import monotonic
from typing import Literal

import psutil
import torch
import yaml
from pydantic import ValidationError

from klab import host_capacity
from klab.canonical import canonical_json
from klab.config.models import AdamWConfig, AttentionConfig, ParallelConfig, RunConfig
from klab.engines.base import EngineOutOfMemory
from klab.model.attention.local_selected import CHUNK_CELLS
from klab.model.inspection import (
    ParameterInventory,
    _memory_table_name,
    named_tensor_inventory,
    parameter_inventory,
)
from klab.runtime import RuntimeInfo, allocated_memory_bytes, process_rss_bytes
from klab.training.manifest import config_sha256
from klab.training.muon import is_muon_parameter
from klab.training.optimizer import offloaded_state_device_bytes

_MIB = 1024 * 1024


@dataclass(frozen=True)
class MemoryEstimate:
    """Reference-v1 estimate with disjoint byte categories."""

    version: str
    result: Literal["LIKELY_TO_FIT", "LIKELY_TO_EXCEED", "UNKNOWN"]
    peak_bytes: int
    capacity_ceiling_bytes: int | None
    resident_weights_bytes: int
    runtime_buffers_bytes: int
    gradients_bytes: int
    optimizer_bytes: int
    activations_bytes: int
    attention_working_bytes: int
    workspace_bytes: int
    headroom_bytes: int
    assumptions: tuple[str, ...]
    calibration_sample_count: int = 0
    # Optimizer state kept in host memory by ``optimizer.state_offload``; it is
    # not part of ``peak_bytes``.
    host_optimizer_bytes: int = 0
    # Bounded host RAM Zipfian Hot Cache + bitmap owned by Rank 0 when
    # ``model.memory_storage == "tiered_nvme"``; not part of ``peak_bytes``.
    host_engram_cache_bytes: int = 0
    # Total NVMe backing storage (weights + FP32 row-wise Adagrad state) when
    # ``model.memory_storage == "tiered_nvme"``; not part of ``peak_bytes``.
    nvme_engram_bytes: int = 0
    # ``runtime.parallel``: the figures above are per device, and under ``fsdp``
    # ``gather_transient_bytes`` is the parameters gathered at once on top of
    # the resident shard.
    parallel_mode: str = "replicated"
    devices: int = 1
    gather_transient_bytes: int = 0


@dataclass(frozen=True)
class ResourceProposal:
    """A complete candidate config plus ordered, non-applied decisions."""

    config: dict[str, object]
    decisions: tuple[dict[str, object], ...]
    estimate: MemoryEstimate


def _capacity_ceiling(
    config: RunConfig, runtime: RuntimeInfo
) -> tuple[int | None, str | None]:
    """Return a single physical capacity ceiling, never inventing an extra pool."""
    fraction = config.runtime.memory.max_device_memory_fraction
    if runtime.backend == "cpu":
        if runtime.system_total_bytes is None or runtime.system_available_bytes is None:
            return None, "CPU total or available RAM is unavailable"
        return max(
            0,
            min(
                int(fraction * runtime.system_total_bytes),
                runtime.system_available_bytes,
            ),
        ), None
    if runtime.backend in {"cuda", "rocm", "xpu"}:
        if runtime.device_total_bytes is None or runtime.device_free_bytes is None:
            return None, "discrete device total or free memory is unavailable"
        return max(
            0,
            min(int(fraction * runtime.device_total_bytes), runtime.device_free_bytes),
        ), None
    if runtime.backend in {"mps", "metal"}:
        if any(
            value is None
            for value in (
                runtime.device_recommended_bytes,
                runtime.system_available_bytes,
                runtime.device_driver_allocated_bytes,
            )
        ):
            return (
                None,
                "unified-memory recommendation, driver allocation or available system RAM is unavailable",
            )
        assert runtime.device_recommended_bytes is not None
        assert runtime.system_available_bytes is not None
        assert runtime.device_driver_allocated_bytes is not None
        return max(
            0,
            min(
                int(fraction * runtime.device_recommended_bytes)
                - runtime.device_driver_allocated_bytes,
                runtime.system_available_bytes,
            ),
        ), None
    return None, f"unknown backend {runtime.backend!r} has no capacity policy"


def _sparse_table_device_bytes(config: RunConfig, devices: int) -> tuple[int, int]:
    """Per-device weight and sparse row-wise Adagrad bytes for on-device sparse tables.

    - UltraMemV2 PKM tables are sharded evenly across ``devices`` in ``bf16``
      with local FP32 1D ``row_sum_sq`` (0 dense grad / Adam moment bytes).
    - On-device sparse Engram tables (``memory_storage: device`` with
      ``sparse_row_adagrad``) are replicated in ``bf16`` with 1 FP32 scalar per
      row (0 dense grad / Adam moment bytes).
    - ``tiered_nvme`` Engram tables live off-device in NVMe + Rank 0's bounded
      Zipfian Hot Cache and charge 0 device weight and 0 device optimizer bytes.
    """
    weights = 0
    optimizer = 0
    for name, spec in named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        sparse_engram=config.uses_sparse_engram,
    ).items():
        if spec.alias_of is not None or not spec.sparse_row_adagrad:
            continue
        if spec.offloaded_storage == "tiered_nvme":
            continue
        rows, dim = spec.shape
        if _memory_table_name(name):
            weights += rows * dim * 2
            if spec.trainable:
                optimizer += rows * 4
        else:
            rows_per_rank = math.ceil(rows / devices)
            weights += rows_per_rank * dim * 2
            if spec.trainable:
                optimizer += rows_per_rank * 4
    return weights, optimizer


def _tiered_nvme_engram_bytes(config: RunConfig) -> tuple[int, int]:
    """Return ``(nvme_total_bytes, host_cache_and_bitmap_bytes)`` for ``tiered_nvme``."""
    if config.model.memory != "ngram" or config.model.memory_storage != "tiered_nvme":
        return 0, 0
    nvme_weights = 0
    nvme_adagrad = 0
    total_rows = 0
    fp8 = config.model.memory_storage_dtype == "fp8_e4m3_rowscale"
    for spec in named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        sparse_engram=config.uses_sparse_engram,
    ).values():
        if spec.alias_of is not None or spec.offloaded_storage != "tiered_nvme":
            continue
        rows, dim = spec.shape
        total_rows += rows
        nvme_weights += rows * (dim + 2 if fp8 else dim * 2)
        if spec.trainable:
            nvme_adagrad += rows * 4
    if total_rows == 0:
        return 0, 0
    nvme_total = nvme_weights + nvme_adagrad
    bitmap_bytes = (total_rows + 7) // 8
    budget_bytes = int(config.model.memory_hot_cache_gib * (1024**3))
    host_cache = min(nvme_total, budget_bytes) + bitmap_bytes
    return nvme_total, host_cache


def _adafactor_state_bytes(config: RunConfig) -> int:
    """Exact factor-storage estimate from canonical trainable tensor shapes.

    Matrix states use row and column factors; vectors retain a full second-moment
    tensor. Every parameter has a scalar step counter. This is intentionally
    independent of sparse direct-use accounting: inactive expert state is resident.
    """
    total = 0
    for spec in named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        sparse_engram=config.uses_sparse_engram,
    ).values():
        if spec.alias_of is not None or not spec.trainable:
            continue
        if spec.sparse_row_adagrad:
            total += spec.shape[0] * 4
            continue
        if len(spec.shape) >= 2:
            factors = spec.numel // spec.shape[-1] + spec.numel // spec.shape[-2]
        else:
            factors = spec.numel
        total += 4 * (factors + 1)  # factor(s) and scalar step
    return total


def optimizer_state_bytes(
    config: RunConfig, inventory: ParameterInventory | None = None
) -> int:
    """Return native optimizer-state bytes without counting parameters twice."""
    del inventory
    tensors = named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        sparse_engram=config.uses_sparse_engram,
    )
    if config.optimizer.name == "adamw":
        moment_bytes = 2 if config.optimizer_state_dtype == "bf16" else 4
        total = 0
        for spec in tensors.values():
            if spec.alias_of is not None or not spec.trainable:
                continue
            if spec.sparse_row_adagrad:
                total += spec.shape[0] * 4
            else:
                total += spec.numel * 2 * moment_bytes + 4
        return total
    if config.optimizer.name == "muon_adamw":
        moment_bytes = 2 if config.optimizer_state_dtype == "bf16" else 4
        total = 0
        for name, spec in tensors.items():
            if spec.alias_of is not None or not spec.trainable:
                continue
            if spec.sparse_row_adagrad:
                total += spec.shape[0] * 4
                continue
            moments = 1 if is_muon_parameter(name, spec.shape) else 2
            total += spec.numel * moments * moment_bytes + 4
        return total
    return _adafactor_state_bytes(config)


def _largest_trainable_parameter_bytes(config: RunConfig) -> int:
    """FP32 bytes of the largest dense trainable tensor, streamed or staged alone."""
    return max(
        (
            4 * spec.numel
            for spec in named_tensor_inventory(
                config.model,
                config.attention,
                trainable_parameters=config.training.trainable_parameters,
                sparse_engram=config.uses_sparse_engram,
            ).values()
            if spec.trainable and spec.alias_of is None and not spec.sparse_row_adagrad
        ),
        default=0,
    )


def registered_runtime_buffers_bytes(config: RunConfig) -> int:
    """Account for nonpersistent RoPE caches actually registered by blocks."""
    d, layers = config.model.hidden_dim, config.model.num_layers
    head_dim = d // config.model.num_heads
    # Attention keeps no [C,C] mask buffer: masks are built per call. RoPE owns
    # fp32 inverse frequency plus fp32 cos/sin caches built through the requested T.
    rope = 4 * (head_dim // 2 + config.training.seq_len * head_dim)
    mapping_bytes = (
        8 * config.model.vocab_size * max(1, len(config.model.memory_block_sites))
        if config.model.memory_token_mapping is not None
        else 0
    )
    return (layers + config.model.mtp_heads) * rope + mapping_bytes


def assumes_fused_scores(config: RunConfig, attention: AttentionConfig) -> bool:
    """Whether the estimate charges no [T, T] scores because SDPA is fused here."""
    return (
        attention.implementation in {"sdpa", "flex"}
        and attention.kind in {"dense", "mla"}
        and config.runtime.backend in {"cuda", "xpu"}
    )


def _attention_reach(
    config: RunConfig, attention: AttentionConfig
) -> tuple[int, int, str]:
    """Keys scored per query, gathered K/V width per position, and the assumption.

    Score and probability tensors are sized by how many keys each query
    actually scores, so a bounded attention is not charged for a ``[T, T]``
    matrix it never builds.
    """
    model, t = config.model, config.training.seq_len
    if attention.kind == "local_selected":
        assert attention.block_size and attention.window_size
        assert attention.selected_blocks is not None
        slots = attention.window_size // attention.block_size + 1
        slots += attention.selected_blocks
        reach = min(t, slots * attention.block_size)
        # The learned selector's coarse branch also scores one summary per block.
        coarse = (
            -(-t // attention.block_size) + 1 if attention.selector == "learned" else 0
        )
        value_width = attention.latent_dim or model.hidden_dim
        return (
            reach + coarse,
            # Selected key and value blocks are copied once per query block.
            (reach // attention.block_size) * (model.hidden_dim + value_width),
            (
                "local_selected attention scores its local window and selected "
                "blocks only, plus one gathered copy of those keys and values"
            ),
        )
    if attention.kind == "sliding_window":
        assert attention.window_size is not None
        return (
            min(t, 2 * attention.window_size),
            0,
            "sliding-window attention scores at most two windows of keys per query",
        )
    if assumes_fused_scores(config, attention):
        return (
            0,
            0,
            (
                "fused scaled-dot-product attention on CUDA/XPU is assumed not to "
                "retain a [T, T] score matrix; verify with klab runtime attention "
                "or a measured warmup"
            ),
        )
    from klab.components import is_builtin

    if not is_builtin("attention", attention.kind):
        return (
            t,
            0,
            (
                f"{attention.kind} attention comes from another package and is "
                "charged a full [T, T] score/probability allowance and dense "
                "projections; verify with a measured warmup"
            ),
        )
    return (
        t,
        0,
        (
            "a full [T, T] score/probability allowance is kept for dense, MLA and "
            "block-sparse attention on this implementation and backend"
        ),
    )


PARALLEL_MODES = ("replicated", "zero1", "zero2", "fsdp")


def parallel_devices(config: RunConfig) -> int:
    return 1 + len(config.runtime.secondary_device_indices)


def _sharding_groups(config: RunConfig) -> dict[str, tuple[int, int]]:
    """Weight and gradient bytes of each group ``shard_model`` wraps.

    A group is one block, one token memory, or the rest (embedding, norm and
    output head); aliases are counted once.
    """
    weight_bytes = 2 if config.runtime.master_weight_dtype == "bf16_sr" else 4
    grad_bytes = 2 if config.runtime.gradient_dtype == "bf16" else 4
    groups: dict[str, list[int]] = {}
    for name, spec in named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        sparse_engram=config.uses_sparse_engram,
    ).items():
        if spec.alias_of is not None or spec.sparse_row_adagrad:
            continue
        head, _, rest = name.partition(".")
        key = (
            f"{head}.{rest.partition('.')[0]}"
            if head in {"blocks", "extra_memories"}
            else head
            if head in {"memory", "mtp"}
            else "root"
        )
        entry = groups.setdefault(key, [0, 0])
        entry[0] += weight_bytes * spec.numel
        entry[1] += grad_bytes * spec.numel * spec.trainable
    return {key: (weights, gradients) for key, (weights, gradients) in groups.items()}


def sharded_device_bytes(
    config: RunConfig,
    inventory: ParameterInventory,
    optimizer_bytes: int,
    mode: str,
) -> dict[str, int]:
    """Per-device weights, gradients, optimizer state and gather transient for ``mode``.

    ``zero1`` and ``zero2`` keep the parameters whole beside their shard (for
    ``muon_adamw``, whole parameters are assigned across ranks without an FSDP2
    master shard copy); ``fsdp`` keeps the shard and gathers the embedding
    group, the block being computed and the next one (prefetch) at a time.
    Gradients that a mode reduces per group are held whole for the embedding
    group and for the groups in flight.
    """
    n = parallel_devices(config)
    weight_bytes = 2 if config.runtime.master_weight_dtype == "bf16_sr" else 4
    grad_bytes = 2 if config.runtime.gradient_dtype == "bf16" else 4
    tensors = named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        sparse_engram=config.uses_sparse_engram,
    )
    sparse_total = sum(
        spec.numel
        for spec in tensors.values()
        if spec.alias_of is None and spec.sparse_row_adagrad
    )
    sparse_trainable = sum(
        spec.numel
        for spec in tensors.values()
        if spec.alias_of is None and spec.sparse_row_adagrad and spec.trainable
    )
    sparse_opt_all = sum(
        spec.shape[0] * 4
        for spec in tensors.values()
        if spec.alias_of is None and spec.sparse_row_adagrad and spec.trainable
    )
    sparse_weights_dev, sparse_opt_dev = _sparse_table_device_bytes(config, n)
    dense_total = inventory.total - sparse_total
    dense_trainable = inventory.trainable - sparse_trainable
    dense_optimizer_bytes = max(0, optimizer_bytes - sparse_opt_all)
    weights, gradients = (
        dense_total * weight_bytes,
        dense_trainable * grad_bytes,
    )
    shard = {
        "weights": -(-weights // n),
        "gradients": -(-gradients // n),
        "optimizer": -(-dense_optimizer_bytes // n),
    }
    groups = _sharding_groups(config)
    root_w, root_g = groups.get("root", (0, 0))
    others = [value for key, value in groups.items() if key != "root"]
    widest_w = max((w for w, _ in others), default=0)
    widest_g = max((g for _, g in others), default=0)
    whole_param_zero = config.optimizer.name == "muon_adamw"
    if mode == "zero1":
        return {
            "weights": (weights if whole_param_zero else weights + shard["weights"])
            + sparse_weights_dev,
            "gradients": gradients
            if whole_param_zero
            else gradients + shard["gradients"],
            "optimizer": shard["optimizer"] + sparse_opt_dev,
            "gather": 0,
        }
    in_flight_gradients = min(
        shard["gradients"] + root_g + 2 * widest_g,
        gradients if whole_param_zero else gradients + shard["gradients"],
    )
    if mode == "zero2":
        return {
            "weights": (weights if whole_param_zero else weights + shard["weights"])
            + sparse_weights_dev,
            "gradients": in_flight_gradients,
            "optimizer": shard["optimizer"] + sparse_opt_dev,
            "gather": 0,
        }
    return {
        "weights": shard["weights"] + sparse_weights_dev,
        "gradients": in_flight_gradients,
        "optimizer": shard["optimizer"] + sparse_opt_dev,
        "gather": root_w + 2 * widest_w,
    }


def estimate_memory(
    config: RunConfig,
    runtime_info: RuntimeInfo,
    inventory: ParameterInventory,
    *,
    calibration: float | None = None,
) -> MemoryEstimate:
    """Estimate peak training memory without model or table materialization.

    ``calibration`` is a conservative multiplier derived from a matching native
    peak observation. Callers must not derive it from sampled MPS observations.
    """
    b, t, d, l, h, v = (
        config.training.micro_batch_size,
        config.training.seq_len,
        config.model.hidden_dim,
        config.model.num_layers,
        config.model.num_heads,
        config.model.vocab_size,
    )
    model = config.model
    bf16_master = config.runtime.master_weight_dtype == "bf16_sr"
    tensors = named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        sparse_engram=config.uses_sparse_engram,
    )
    sparse_total = sum(
        spec.numel
        for spec in tensors.values()
        if spec.alias_of is None and spec.sparse_row_adagrad
    )
    sparse_trainable = sum(
        spec.numel
        for spec in tensors.values()
        if spec.alias_of is None and spec.sparse_row_adagrad and spec.trainable
    )
    sparse_opt_all = sum(
        spec.shape[0] * 4
        for spec in tensors.values()
        if spec.alias_of is None and spec.sparse_row_adagrad and spec.trainable
    )
    sparse_weights_full, sparse_opt_full = _sparse_table_device_bytes(config, 1)
    nvme_engram_bytes, host_engram_cache_bytes = _tiered_nvme_engram_bytes(config)
    weights = (inventory.total - sparse_total) * (
        2 if bf16_master else 4
    ) + sparse_weights_full
    buffers = registered_runtime_buffers_bytes(config)
    bf16_gradients = config.runtime.gradient_dtype == "bf16"
    gradients = (inventory.trainable - sparse_trainable) * (2 if bf16_gradients else 4)
    total_optimizer_state = optimizer_state_bytes(config, inventory)
    dense_optimizer = max(0, total_optimizer_state - sparse_opt_all)
    optimizer = dense_optimizer + sparse_opt_full
    largest = _largest_trainable_parameter_bytes(config)
    offloaded_optimizer = 0
    if config.optimizer.state_offload:
        # Dense state waits in host memory; on-device sparse row_sum_sq stays on device.
        offloaded_optimizer = dense_optimizer
        optimizer = (
            offloaded_state_device_bytes(dense_optimizer, largest) + sparse_opt_full
        )
    gather = 0
    if config.runtime.parallel.sharded:
        per_device = sharded_device_bytes(
            config, inventory, total_optimizer_state, config.runtime.parallel.mode
        )
        weights, gradients, optimizer, gather = (
            per_device["weights"],
            per_device["gradients"],
            per_device["optimizer"],
            per_device["gather"],
        )
    # Each block is charged for its own feed-forward and attention kind. A
    # feed-forward kind from another package is charged as one dense SwiGLU.
    nonattention: list[int] = []
    attention_side_activations: list[int] = []
    ffn_activations: list[int] = []
    attention_working_per_block: list[int] = []
    attention_notes: list[str] = []
    for layer, layer_attention in config.layer_specs:
        f = layer.ffn_dim
        attn_act = b * t * (4 * 6 * d)
        if layer.ffn == "moe":
            direct = layer.experts_per_token + int(layer.shared_expert)
            ffn_act = b * t * (4 * (3 * f * direct + 2 * layer.num_experts))
        elif layer.ffn == "ultramem_v2":
            from klab.ultramem_v2 import UltraMemV2Params

            p = UltraMemV2Params.model_validate(layer.ffn_params)
            dv = p.resolved_value_dim(d)
            ffn_act = b * t * (4 * (3 * f + 2 * d + 2 * dv + p.num_heads * p.top_k * 2))
        else:
            ffn_act = b * t * (4 * 3 * f)
        attention_side_activations.append(attn_act)
        ffn_activations.append(ffn_act)
        nonattention.append(attn_act + ffn_act)
        projected_width = (
            2 * d + (layer_attention.latent_dim or d)
            if layer_attention.kind == "mla"
            else d + 2 * (model.num_kv_heads or h) * (d // h)
        )
        keys_per_query, gathered_width, note = _attention_reach(config, layer_attention)
        if note not in attention_notes:
            attention_notes.append(note)
        scored_tokens = b * t
        if (
            layer_attention.kind == "local_selected"
            and config.runtime.memory.activation_checkpointing.enabled
            and config.runtime.memory.activation_checkpointing.strategy
            == "transformer_block_and_attention"
        ):
            # Only one chunk of query blocks holds scores and gathered keys.
            size = layer_attention.block_size
            assert size is not None and layer_attention.window_size is not None
            slots = (
                layer_attention.window_size // size
                + 1
                + (layer_attention.selected_blocks or 0)
            )
            chunk_blocks = max(1, CHUNK_CELLS // (b * h * size * slots * size))
            scored_tokens = b * min(t, chunk_blocks * size)
            note = (
                "local_selected attention recomputed per chunk holds the scores "
                "and gathered keys of one chunk of query blocks"
            )
            if note not in attention_notes:
                attention_notes.append(note)
        attention_working_per_block.append(
            4 * b * t * projected_width
            + 2 * 4 * h * scored_tokens * keys_per_query
            + 4 * scored_tokens * gathered_width
        )
    streams = (
        (len(model.memory_ngram_orders) or 1) * model.memory_hash_heads
        if model.memory == "ngram"
        else int(model.memory != "none")
    )
    # A chunked output head holds the logits of one chunk, not the microbatch.
    head_tokens = min(b * t, config.runtime.output_head_chunk_tokens or b * t)
    logits_and_memory = 2 * 4 * head_tokens * v + 2 * 4 * b * t * streams * d
    if model.mtp_heads > 0:
        # MTP adds one lightweight dense decoder block + concat(RMSNorm(h_t), embed)
        # projection while reusing the chunked output-head logit buffer sequentially.
        mtp_attn_act = b * t * (4 * 6 * d)
        mtp_ffn_act = b * t * (4 * 3 * model.ffn_dim)
        mtp_proj_act = b * t * (4 * 3 * d)
        attention_side_activations.append(mtp_attn_act + mtp_proj_act)
        ffn_activations.append(mtp_ffn_act)
        nonattention.append(mtp_attn_act + mtp_proj_act + mtp_ffn_act)
        mtp_proj_width = (
            2 * d + (config.attention.latent_dim or d)
            if config.attention.kind == "mla"
            else d + 2 * (model.num_kv_heads or h) * (d // h)
        )
        mtp_keys_per_query, mtp_gathered_width, _ = _attention_reach(
            config, config.attention
        )
        attention_working_per_block.append(
            4 * b * t * mtp_proj_width
            + 2 * 4 * h * (b * t) * mtp_keys_per_query
            + 4 * (b * t) * mtp_gathered_width
        )
    ckpt = config.runtime.memory.activation_checkpointing
    if ckpt.enabled and ckpt.strategy == "ffn_only":
        ckpt_ffn = [
            val
            for idx, val in enumerate(ffn_activations)
            if idx % ckpt.every_n_layers == 0
        ]
        unckpt_ffn = [
            val
            for idx, val in enumerate(ffn_activations)
            if idx % ckpt.every_n_layers != 0
        ]
        activations = (
            sum(attention_side_activations)
            + sum(unckpt_ffn)
            + (max(ckpt_ffn) if ckpt_ffn else 0)
            + logits_and_memory
        )
        attention_working = sum(attention_working_per_block)
    elif ckpt.enabled:
        ckpt_count = sum(1 for idx in range(l) if idx % ckpt.every_n_layers == 0)
        ckpt_nonattn = [
            val
            for idx, val in enumerate(nonattention)
            if idx < l and idx % ckpt.every_n_layers == 0
        ] + nonattention[l:]
        unckpt_nonattn = [
            val
            for idx, val in enumerate(nonattention)
            if idx < l and idx % ckpt.every_n_layers != 0
        ]
        ckpt_attn_work = [
            val
            for idx, val in enumerate(attention_working_per_block)
            if idx < l and idx % ckpt.every_n_layers == 0
        ] + attention_working_per_block[l:]
        unckpt_attn_work = [
            val
            for idx, val in enumerate(attention_working_per_block)
            if idx < l and idx % ckpt.every_n_layers != 0
        ]
        activations = (
            (ckpt_count + model.mtp_heads + 1) * 4 * b * t * d
            + sum(unckpt_nonattn)
            + (max(ckpt_nonattn) if ckpt_nonattn else 0)
            + logits_and_memory
        )
        attention_working = sum(unckpt_attn_work) + (
            max(ckpt_attn_work) if ckpt_attn_work else 0
        )
    else:
        activations = sum(nonattention) + logits_and_memory
        attention_working = sum(attention_working_per_block)
    workspace = max(
        64 * _MIB, int(0.1 * (weights + gradients + optimizer)) + 8 * head_tokens * v
    )
    subtotal = (
        weights
        + buffers
        + gradients
        + optimizer
        + gather
        + activations
        + attention_working
        + workspace
    )
    headroom = int(0.15 * subtotal)
    peak = subtotal + headroom
    if calibration is not None:
        if not math.isfinite(calibration):
            raise ValueError("calibration multiplier must be finite")
        correction = math.ceil(peak * max(1.0, calibration)) - peak
        headroom += correction
        peak += correction

    physical_ceiling, missing = _capacity_ceiling(config, runtime_info)
    budget = config.runtime.memory.budget_bytes
    ceiling = (
        min(physical_ceiling, budget)
        if physical_ceiling is not None and budget is not None
        else physical_ceiling
        if physical_ceiling is not None
        else budget
    )
    if physical_ceiling is None:
        result: Literal["LIKELY_TO_FIT", "LIKELY_TO_EXCEED", "UNKNOWN"] = (
            "LIKELY_TO_EXCEED" if budget is not None and peak > budget else "UNKNOWN"
        )
    else:
        assert ceiling is not None
        result = "LIKELY_TO_FIT" if peak <= ceiling else "LIKELY_TO_EXCEED"
    narrowed = [
        what
        for what, on in (
            ("gradients", bf16_gradients),
            (
                "optimizer moments",
                config.optimizer_state_dtype == "bf16",
            ),
        )
        if on
    ]
    master_note = (
        "reference-v2: BF16 master parameters (stochastic rounding in FP32 update registers)"
        if bf16_master
        else "reference-v2: FP32 master parameters"
    )
    assumptions = [
        master_note
        + (
            f"; bf16 {' and '.join(narrowed)} (stochastic rounding, one FP32 "
            "parameter's temporaries charged to workspace)"
            if narrowed
            else ("" if bf16_master else " and gradients")
        )
        + "; autocast does not reduce resident model or optimizer state",
        "categories are disjoint: registered buffers, retained activations, attention working tensors, workspace, and headroom",
        *attention_notes,
    ]
    if ckpt.enabled and ckpt.strategy == "ffn_only":
        assumptions.append(
            "activation checkpointing strategy ffn_only recomputes only the "
            "feed-forward sub-block; attention activations and working tensors "
            "remain retained across all layers"
        )
    if model.mtp_heads > 0:
        assumptions.append(
            f"multi-token prediction (model.mtp_heads={model.mtp_heads}, "
            f"mtp_loss_weight={model.mtp_loss_weight:g}) adds one dense decoder "
            "block and reuses the chunked output head sequentially"
        )
    if "ultramem_v2" in config.ffn_kinds:
        assumptions.append(
            "ultramem_v2 value tables are sharded across devices in bf16 "
            "(rows_per_rank * value_dim * 2 bytes/device) with local FP32 sparse "
            "row-wise Adagrad (rows_per_rank * 4 bytes/device) and 0 dense "
            "gradient or main-optimizer moment bytes"
        )
    if config.model.memory == "ngram" and config.model.memory_storage == "tiered_nvme":
        assumptions.append(
            f"engram tiered_nvme stores tables on NVMe ({config.model.memory_storage_dtype}, "
            f"{config.model.memory_io_mode}, {nvme_engram_bytes / 1024**3:.2f} GiB total) "
            f"with a single Rank-0 Zipfian hot cache bounded to "
            f"{host_engram_cache_bytes / 1024**3:.2f} GiB host RAM "
            f"(budget {config.model.memory_hot_cache_gib:g} GiB + init bitmap), "
            "0 device table/gradient/moment bytes, and incremental NVMe checkpointing"
        )
    elif config.uses_sparse_engram:
        assumptions.append(
            "engram device tables use sparse row-wise Adagrad in bf16 (2 bytes/weight, "
            "4 bytes/row FP32 accumulator, 0 dense gradient or Adam moment bytes)"
        )
    if config.runtime.memory.activation_offload.enabled:
        assumptions.append(
            "activation offload is unsupported here and receives no estimated saving"
        )
    if config.runtime.parallel.sharded:
        master_label = "BF16" if bf16_master else "FP32"
        if config.optimizer.name == "muon_adamw":
            assumptions.append(
                f"runtime.parallel {config.runtime.parallel.mode} over "
                f"{parallel_devices(config)} devices (muon_adamw): whole matrices "
                f"are assigned across ranks for the optimizer step and synced via "
                f"one {master_label} all-gather per step"
            )
        else:
            assumptions.append(
                f"runtime.parallel {config.runtime.parallel.mode} over "
                f"{parallel_devices(config)} devices: weights, gradients and "
                f"optimizer state are per device; sharded modes keep {master_label} "
                f"master shards and gather in {master_label}"
            )
    if offloaded_optimizer:
        assumptions.append(
            "optimizer state offload keeps the full state in host memory and "
            "charges the device one streamed bucket of it"
        )
    if missing:
        assumptions.append(missing)
    if budget is not None and physical_ceiling is None:
        assumptions.append(
            "artificial budget can only demonstrate an exceedance; it cannot certify a physical fit"
        )
    return MemoryEstimate(
        "reference-v2",
        result,
        peak,
        ceiling,
        weights,
        buffers,
        gradients,
        optimizer,
        activations,
        attention_working,
        workspace,
        headroom,
        tuple(assumptions),
        host_optimizer_bytes=offloaded_optimizer,
        host_engram_cache_bytes=host_engram_cache_bytes,
        nvme_engram_bytes=nvme_engram_bytes,
        parallel_mode=config.runtime.parallel.mode,
        devices=parallel_devices(config),
        gather_transient_bytes=gather,
    )


def validate_offload_headroom(
    config: RunConfig, runtime: RuntimeInfo, estimate: MemoryEstimate
) -> dict[str, object] | None:
    """Check incremental host allocations before creating a run or a large model."""
    activations = config.runtime.memory.activation_offload.enabled
    if (
        not activations
        and not estimate.host_optimizer_bytes
        and not estimate.host_engram_cache_bytes
    ):
        return None
    try:
        memory = host_capacity.measure_memory()
        rss = process_rss_bytes()
    except (OSError, psutil.Error) as error:
        raise MemoryError("offload requires readable host memory counters") from error
    staged = (
        (
            estimate.activations_bytes + estimate.attention_working_bytes
            if activations
            else 0
        )
        + estimate.host_optimizer_bytes
        + estimate.host_engram_cache_bytes
    )
    # Allow both CPU snapshots and serialization buffers, without claiming that
    # all checkpoint implementations materialize this upper bound simultaneously.
    # Tiered NVMe Engram checkpoints stream directly on NVMe in <=32 MiB chunks
    # without copying the backing store into host RAM.
    nvme_stream_buffer = 32 * _MIB if estimate.nvme_engram_bytes else 0
    checkpoint = (
        2
        * (
            estimate.resident_weights_bytes
            + estimate.runtime_buffers_bytes
            + max(estimate.optimizer_bytes, estimate.host_optimizer_bytes)
        )
        + nvme_stream_buffer
    )
    host_increment = math.ceil(1.15 * (staged + checkpoint))
    unified = runtime.backend in {"mps", "metal"}
    required = host_increment + (estimate.peak_bytes if unified else 0)
    ceiling = max(0, min(memory.available, memory.total - rss))
    if unified and estimate.capacity_ceiling_bytes is not None:
        ceiling = min(ceiling, estimate.capacity_ceiling_bytes)
    if required > ceiling:
        raise MemoryError(
            "offload host headroom is insufficient: "
            f"estimated incremental {required} bytes exceeds {ceiling} bytes; "
            f"current process RSS {rss}, offloaded state {staged}, "
            f"checkpoint staging {checkpoint}"
        )
    return {
        "process_rss_bytes": rss,
        "available_host_bytes": memory.available,
        "staged_host_bytes": staged,
        "checkpoint_staging_bytes": checkpoint,
        "incremental_peak_bytes": required,
        "ceiling_bytes": ceiling,
        "unified_memory": unified,
    }


def calibration_key(
    config: RunConfig, runtime: RuntimeInfo, *, source_digest: str
) -> str:
    """Stable key for exact execution settings; observations never cross settings."""
    model = config.model.model_dump(mode="json")
    payload = {
        "engine": runtime.engine,
        "backend": runtime.backend,
        "device": runtime.physical_device_id or runtime.device_name,
        "framework": runtime.framework_version,
        "source_identity_sha256": source_digest,
        "runtime_version": runtime.runtime_version,
        "driver_version": runtime.driver_version,
        "model": model,
        "attention": config.attention.model_dump(mode="json"),
        "precision": "fp32"
        if config.runtime.precision == "auto"
        else config.runtime.precision,
        **(
            {"master_weight_dtype": config.runtime.master_weight_dtype}
            if config.runtime.master_weight_dtype != "fp32"
            else {}
        ),
        "diagnostics": config.logging.architecture_diagnostics,
        "seq_len": config.training.seq_len,
        "micro_batch_size": config.training.micro_batch_size,
        "gradient_accumulation": config.training.gradient_accumulation,
        **(
            {"mixture_loader": config.training.mixture_loader}
            if config.training.mixture_loader == "references"
            else {}
        ),
        "optimizer": config.optimizer.name,
        "optimizer_state_offload": config.optimizer.state_offload,
        "checkpointing": config.runtime.memory.activation_checkpointing.enabled,
        "checkpointing_strategy": (
            config.runtime.memory.activation_checkpointing.strategy
        ),
        "offload": config.runtime.memory.activation_offload.enabled,
        **(
            {
                "parallel": config.runtime.parallel.mode,
                "parallel_devices": parallel_devices(config),
            }
            if config.runtime.parallel.sharded
            else {}
        ),
    }
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def calibration_multiplier(
    estimated_without_headroom: int,
    observed_native_peak: int | None,
    *,
    peak_method: str,
) -> float | None:
    """Return a non-decreasing correction only for trustworthy native peaks."""
    if (
        peak_method != "native"
        or observed_native_peak is None
        or estimated_without_headroom <= 0
        or observed_native_peak < 0
        or not math.isfinite(observed_native_peak)
    ):
        return None
    return max(1.0, observed_native_peak / estimated_without_headroom)


def calibrated_estimate(
    config: RunConfig,
    runtime: RuntimeInfo,
    inventory: ParameterInventory,
    observations: list[dict[str, object]],
) -> MemoryEstimate:
    """Apply only exact-key native observations; keep corrected categories additive."""
    multiplier = 1.0
    samples = 0
    for record in observations:
        observation = record.get("observation")
        if (
            not isinstance(observation, dict)
            or observation.get("peak_method") != "native"
        ):
            continue
        prior, observed = observation.get("estimate"), observation.get("observed")
        if not isinstance(prior, dict) or not isinstance(observed, dict):
            continue
        native_peaks = [
            observed.get(name)
            for name in (
                "memory/device_peak_allocated_bytes",
                "memory/device_peak_reserved_bytes",
            )
        ]
        peak = max(
            (
                value
                for value in native_peaks
                if type(value) in (int, float) and math.isfinite(value) and value >= 0
            ),
            default=None,
        )
        total, headroom = prior.get("peak_bytes"), prior.get("headroom_bytes")
        if any(
            type(value) not in (int, float) or not math.isfinite(value)
            for value in (peak, total, headroom)
        ):
            continue
        correction = calibration_multiplier(
            total - headroom, peak, peak_method="native"
        )
        if correction is not None:
            multiplier = max(multiplier, correction)
            samples += 1
    estimate = estimate_memory(config, runtime, inventory, calibration=multiplier)
    return replace(
        estimate,
        calibration_sample_count=samples,
        assumptions=estimate.assumptions
        + (
            f"native calibration: {samples} exact-key observations, conservative multiplier {multiplier:g}",
        )
        if samples
        else estimate.assumptions,
    )


def _refusal(error: ValidationError) -> str:
    """The config validator's own message, without pydantic's framing."""
    return str(error.errors()[0]["msg"]).removeprefix("Value error, ")


def _decision(
    name: str,
    before: MemoryEstimate,
    after: MemoryEstimate,
    reason: str,
    **extra: object,
) -> dict[str, object]:
    return {
        "requested": name,
        "reason": reason,
        "before_peak_bytes": before.peak_bytes,
        "after_peak_bytes": after.peak_bytes,
        **extra,
    }


def _replace_microbatch(
    config: RunConfig, micro_batch_size: int, effective_batch: int
) -> RunConfig:
    return config.model_copy(
        update={
            "training": config.training.model_copy(
                update={
                    "micro_batch_size": micro_batch_size,
                    "gradient_accumulation": effective_batch // micro_batch_size,
                }
            )
        }
    )


def _with_parallel_mode(config: RunConfig, mode: str) -> RunConfig:
    """``config`` under ``runtime.parallel.mode``, or ``ValidationError`` if it cannot."""
    runtime = config.runtime.model_copy(update={"parallel": ParallelConfig(mode=mode)})
    return RunConfig.model_validate(
        {
            **config.model_dump(mode="json"),
            "runtime": runtime.model_dump(mode="json"),
        }
    )


def compare_parallel_modes(
    config: RunConfig, runtime_info: RuntimeInfo, inventory: ParameterInventory
) -> list[dict[str, object]]:
    """Per-device estimate of each ``runtime.parallel`` mode for this config's devices.

    ``replicated`` is the primary device, which also holds the optimizer.
    Modes the config cannot use (see ``runtime.parallel``) are listed with the
    reason instead of figures.
    """
    rows: list[dict[str, object]] = []
    for mode in PARALLEL_MODES:
        try:
            proposed = _with_parallel_mode(config, mode)
        except ValidationError as error:
            reason = error.errors()[0]["msg"].removeprefix("Value error, ")
            rows.append({"mode": mode, "unavailable": reason})
            continue
        estimate = estimate_memory(proposed, runtime_info, inventory)
        rows.append(
            {
                "mode": mode,
                "devices": estimate.devices,
                "weights_bytes": estimate.resident_weights_bytes,
                "gradients_bytes": estimate.gradients_bytes,
                "optimizer_bytes": estimate.optimizer_bytes,
                "gather_transient_bytes": estimate.gather_transient_bytes,
                "activations_bytes": estimate.activations_bytes,
                "peak_bytes": estimate.peak_bytes,
                "result": estimate.result,
            }
        )
    return rows


def _with_activation_checkpointing(config: RunConfig, enabled: bool) -> RunConfig:
    memory = config.runtime.memory.model_copy(
        update={
            "activation_checkpointing": config.runtime.memory.activation_checkpointing.model_copy(
                update={"enabled": enabled}
            ),
        }
    )
    return config.model_copy(
        update={"runtime": config.runtime.model_copy(update={"memory": memory})}
    )


def _with_optimizer_state_offload(config: RunConfig) -> RunConfig:
    return config.model_copy(
        update={
            "optimizer": config.optimizer.model_copy(update={"state_offload": True})
        }
    )


def _with_optimizer(config: RunConfig, name: str) -> RunConfig:
    """The config with another optimizer, keeping the settings both share."""
    payload = config.model_dump(mode="json")
    payload["optimizer"] = {
        "name": name,
        **{
            field: getattr(config.optimizer, field)
            for field in (
                "peak",
                "floor",
                "warmup_steps",
                "weight_decay",
                "state_offload",
            )
        },
    }
    return RunConfig.model_validate(payload)


# Positions the output head scores at a time when chunking is proposed.
PROPOSED_HEAD_CHUNK_TOKENS = 2048


def _with_head_chunking(config: RunConfig) -> RunConfig | str:
    """Chunk the output head, or say why it cannot help or is not available."""
    from klab.objectives import DEFAULT_KIND

    tokens = config.training.micro_batch_size * config.training.seq_len
    if config.runtime.output_head_chunk_tokens is not None:
        return "already chunked"
    if config.runtime.engine != "pytorch":
        return "needs the PyTorch engine"
    if config.training.objective.kind != DEFAULT_KIND:
        return "applies to the default next-token objective only"
    if tokens <= PROPOSED_HEAD_CHUNK_TOKENS:
        return f"a microbatch is {tokens} tokens, within one chunk already"
    # Chunking replaces the compiled output head, which it cannot be combined with.
    return config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={
                    "output_head_chunk_tokens": PROPOSED_HEAD_CHUNK_TOKENS,
                    "compile_output_head_loss": False,
                }
            )
        }
    )


@dataclass(frozen=True)
class MemoryLever:
    """One setting that trades memory for something, as a config transform.

    ``apply`` returns the changed config, or the reason the lever does nothing
    here. The proposal planner and ``klab inspect --explain`` share these.
    """

    name: str
    setting: str
    cost: str
    changes_numerics: bool
    apply: Callable[[RunConfig, RuntimeInfo], RunConfig | str]


def _micro_batch_lever(config: RunConfig, runtime_info: RuntimeInfo) -> RunConfig | str:
    if config.training.micro_batch_size == 1:
        return "micro_batch_size is already 1"
    effective = config.training.micro_batch_size * config.training.gradient_accumulation
    return _replace_microbatch(config, 1, effective)


def _checkpointing_lever(
    config: RunConfig, runtime_info: RuntimeInfo
) -> RunConfig | str:
    if config.runtime.memory.activation_checkpointing.enabled:
        return "already on"
    if (
        runtime_info.engine != "pytorch"
        and "activation_checkpointing" not in runtime_info.tested_features
    ):
        return "unsupported engine"
    return _with_activation_checkpointing(config, True)


def _head_chunking_lever(
    config: RunConfig, runtime_info: RuntimeInfo
) -> RunConfig | str:
    return _with_head_chunking(config)


def _offload_lever(config: RunConfig, runtime_info: RuntimeInfo) -> RunConfig | str:
    if config.runtime.parallel.sharded:
        return "not available with runtime.parallel sharded modes"
    if config.optimizer.state_offload:
        return "already on"
    if runtime_info.engine != "pytorch" or runtime_info.backend == "cpu":
        return "needs PyTorch on an accelerator"
    return _with_optimizer_state_offload(config)


def _adafactor_lever(config: RunConfig, runtime_info: RuntimeInfo) -> RunConfig | str:
    if config.runtime.parallel.sharded:
        return "not available with runtime.parallel sharded modes"
    if config.runtime.master_weight_dtype != "fp32":
        return "not available with runtime.master_weight_dtype: bf16_sr"
    if config.runtime.gradient_dtype != "fp32":
        return "not available with runtime.gradient_dtype: bf16"
    if config.optimizer.name == "adafactor":
        return "already Adafactor"
    if runtime_info.engine != "pytorch":
        return "needs the PyTorch engine"
    return _with_optimizer(config, "adafactor")


def _bf16_gradients_lever(
    config: RunConfig, runtime_info: RuntimeInfo
) -> RunConfig | str:
    runtime = config.runtime
    if runtime.gradient_dtype == "bf16":
        return "already bf16"
    if runtime_info.engine != "pytorch":
        return "needs the PyTorch engine"
    if config.optimizer.name not in {"adamw", "muon_adamw"}:
        return "needs AdamW or Muon+AdamW"
    if runtime.precision == "fp16" or runtime.secondary_device_indices:
        return "not available with fp16 loss scaling or secondary devices"
    return config.model_copy(
        update={"runtime": runtime.model_copy(update={"gradient_dtype": "bf16"})}
    )


def _bf16_optimizer_state_lever(
    config: RunConfig, runtime_info: RuntimeInfo
) -> RunConfig | str:
    if config.optimizer.name not in {"adamw", "muon_adamw"}:
        return "only AdamW and Muon+AdamW keep full moments"
    if config.runtime.parallel.mode == "fsdp":
        return "not available with runtime.parallel.mode: fsdp"
    if config.optimizer.state_dtype == "bf16":
        return "already bf16"
    if runtime_info.engine != "pytorch":
        return "needs the PyTorch engine"
    return config.model_copy(
        update={
            "optimizer": config.optimizer.model_copy(update={"state_dtype": "bf16"})
        }
    )


def _bf16_master_weights_lever(
    config: RunConfig, runtime_info: RuntimeInfo
) -> RunConfig | str:
    runtime = config.runtime
    if runtime.master_weight_dtype == "bf16_sr":
        return "already bf16_sr"
    if runtime_info.engine != "pytorch":
        return "needs the PyTorch engine"
    if config.optimizer.name not in {"adamw", "muon_adamw"}:
        return "needs AdamW or Muon+AdamW"
    if runtime.precision == "fp16":
        return "not available with fp16 loss scaling"
    if runtime.parallel.mode == "fsdp":
        return "not available with runtime.parallel.mode: fsdp"
    if isinstance(config.optimizer, AdamWConfig) and config.optimizer.fused:
        return "not available with optimizer.fused"
    return config.model_copy(
        update={
            "runtime": runtime.model_copy(update={"master_weight_dtype": "bf16_sr"})
        }
    )


MEMORY_LEVERS: tuple[MemoryLever, ...] = (
    MemoryLever(
        "micro_batch_size",
        "training.micro_batch_size: 1, gradient_accumulation raised to keep the batch",
        "more passes per update",
        False,
        _micro_batch_lever,
    ),
    MemoryLever(
        "activation_checkpointing",
        "runtime.memory.activation_checkpointing.enabled: true",
        "one extra forward per block in backward",
        False,
        _checkpointing_lever,
    ),
    MemoryLever(
        "output_head_chunk_tokens",
        f"runtime.output_head_chunk_tokens: {PROPOSED_HEAD_CHUNK_TOKENS}",
        "output head computed twice, and not compiled (the two exclude each other)",
        False,
        _head_chunking_lever,
    ),
    MemoryLever(
        "optimizer_state_offload",
        "optimizer.state_offload: true",
        "optimizer state crosses the host link every update",
        False,
        _offload_lever,
    ),
    MemoryLever(
        "bf16_master_weights",
        "runtime.master_weight_dtype: bf16_sr",
        "master weights stored in bf16 with stochastic rounding: a numerics change",
        True,
        _bf16_master_weights_lever,
    ),
    MemoryLever(
        "bf16_gradients",
        "runtime.gradient_dtype: bf16 (FP32 master weights)",
        "gradients accumulate with stochastic rounding: a numerics change",
        True,
        _bf16_gradients_lever,
    ),
    MemoryLever(
        "bf16_optimizer_state",
        "optimizer.state_dtype: bf16",
        "moments stored with stochastic rounding: a numerics change",
        True,
        _bf16_optimizer_state_lever,
    ),
    MemoryLever(
        "adafactor",
        "optimizer.name: adafactor",
        "a different optimizer: a new experiment",
        True,
        _adafactor_lever,
    ),
)


def _margin_estimator(
    runtime_info: RuntimeInfo, estimate: MemoryEstimate, config: RunConfig
) -> Callable[[RunConfig], MemoryEstimate]:
    """Estimate a changed config, keeping the baseline's measured extra margin."""
    reference = estimate_memory(config, runtime_info, parameter_inventory(config))
    inherited_margin = max(0, estimate.peak_bytes - reference.peak_bytes)

    def candidate_estimate(proposed: RunConfig) -> MemoryEstimate:
        after = estimate_memory(proposed, runtime_info, parameter_inventory(proposed))
        if not inherited_margin:
            return after
        peak = after.peak_bytes + inherited_margin
        result = after.result
        if (
            after.capacity_ceiling_bytes is not None
            and peak > after.capacity_ceiling_bytes
        ):
            result = "LIKELY_TO_EXCEED"
        return replace(
            after,
            peak_bytes=peak,
            headroom_bytes=after.headroom_bytes + inherited_margin,
            result=result,
            assumptions=after.assumptions
            + (
                (
                    f"inherited baseline uncertainty margin: {inherited_margin} bytes; "
                    "this changed configuration has no matching calibration and requires warmup"
                ),
            ),
        )

    return candidate_estimate


_CATEGORIES = (
    "resident_weights_bytes",
    "runtime_buffers_bytes",
    "gradients_bytes",
    "optimizer_bytes",
    "activations_bytes",
    "attention_working_bytes",
    "workspace_bytes",
    "headroom_bytes",
)


def explain_levers(
    config: RunConfig, runtime_info: RuntimeInfo, estimate: MemoryEstimate
) -> dict[str, object]:
    """What each memory lever buys for this config, alone and stacked.

    ``alone`` applies one lever to the config and re-estimates it. ``stacked``
    applies, in order, every lever that changes results nothing (the others are
    new experiments) and still lowers the estimate, so the running peak shows
    where a combination lands. Both keep the baseline's calibration margin.
    """
    candidate_estimate = _margin_estimator(runtime_info, estimate, config)

    def entry(
        lever: MemoryLever, base: RunConfig, before: MemoryEstimate
    ) -> tuple[dict[str, object], RunConfig | None, MemoryEstimate | None]:
        row: dict[str, object] = {
            "lever": lever.name,
            "setting": lever.setting,
            "cost": lever.cost,
            "changes_numerics": lever.changes_numerics,
        }
        try:
            changed = lever.apply(base, runtime_info)
        except ValidationError as error:
            return {**row, "applicable": False, "reason": _refusal(error)}, None, None
        if isinstance(changed, str):
            return {**row, "applicable": False, "reason": changed}, None, None
        try:
            validated = RunConfig.model_validate(changed.model_dump(mode="json"))
        except ValidationError as error:
            return {**row, "applicable": False, "reason": _refusal(error)}, None, None
        after = candidate_estimate(validated)
        return (
            {
                **row,
                "applicable": True,
                "peak_bytes": after.peak_bytes,
                "delta_bytes": after.peak_bytes - before.peak_bytes,
                "result": after.result,
                "category_delta_bytes": {
                    name: getattr(after, name) - getattr(before, name)
                    for name in _CATEGORIES
                    if getattr(after, name) != getattr(before, name)
                },
                "host_optimizer_bytes": after.host_optimizer_bytes,
            },
            changed,
            after,
        )

    alone = [entry(lever, config, estimate)[0] for lever in MEMORY_LEVERS]
    stacked: list[dict[str, object]] = []
    current_config, current = config, estimate
    for lever in MEMORY_LEVERS:
        if lever.changes_numerics:
            continue
        _, changed, after = entry(lever, current_config, current)
        if changed is None or after is None or after.peak_bytes >= current.peak_bytes:
            continue
        stacked.append(
            {
                "lever": lever.name,
                "peak_bytes": after.peak_bytes,
                "delta_bytes": after.peak_bytes - current.peak_bytes,
                "result": after.result,
            }
        )
        current_config, current = changed, after
    return {
        "baseline_peak_bytes": estimate.peak_bytes,
        "capacity_ceiling_bytes": estimate.capacity_ceiling_bytes,
        "alone": alone,
        "stacked": stacked,
    }


def plan_memory(
    config: RunConfig, runtime_info: RuntimeInfo, estimate: MemoryEstimate
) -> ResourceProposal:
    """Produce an explicit policy-ordered proposal, retaining measured baseline correction."""
    candidate, current = config, estimate
    decisions: list[dict[str, object]] = []
    policy = config.runtime.memory.policy
    effective = config.training.micro_batch_size * config.training.gradient_accumulation
    candidate_estimate = _margin_estimator(runtime_info, estimate, config)

    def consider(
        name: str, proposed: RunConfig, reason: str, **details: object
    ) -> None:
        nonlocal candidate, current
        if proposed == candidate:
            return
        try:
            proposed = RunConfig.model_validate(proposed.model_dump(mode="json"))
        except ValidationError as error:
            # A lever the config validator refuses (for example recomputation with
            # flex attention) does not apply to this run: say so and keep planning.
            decisions.append(
                {
                    "requested": name,
                    "effective": False,
                    "reason": "not applicable to this configuration: "
                    + _refusal(error),
                }
            )
            return
        after = candidate_estimate(proposed)
        decisions.append(
            _decision(
                name,
                current,
                after,
                reason + "; changed settings require their own warmup",
                **details,
            )
        )
        candidate, current = proposed, after

    def checkpointing(enabled: bool) -> None:
        if candidate.runtime.memory.activation_checkpointing.enabled == enabled:
            return
        if (
            enabled
            and runtime_info.engine != "pytorch"
            and "activation_checkpointing" not in runtime_info.tested_features
        ):
            decisions.append(
                {
                    "requested": "activation_checkpointing",
                    "effective": False,
                    "reason": "unsupported engine; no saving was assumed",
                }
            )
            return
        consider(
            "activation_checkpointing",
            _with_activation_checkpointing(candidate, enabled),
            "trade backward recomputation against retained activations",
            effective=enabled,
        )

    def sharding() -> None:
        """Shard across the listed devices, least communication first.

        The update is unchanged up to summation order, so this comes before
        any change to the batch or the recomputation.
        """
        if candidate.runtime.parallel.sharded or parallel_devices(candidate) < 2:
            return
        for mode in PARALLEL_MODES[1:]:
            try:
                proposed = _with_parallel_mode(candidate, mode)
            except ValidationError as error:
                decisions.append(
                    {
                        "requested": "parallel",
                        "candidate": mode,
                        "effective": False,
                        "reason": "unsupported by this config: "
                        + error.errors()[0]["msg"].removeprefix("Value error, "),
                    }
                )
                return
            consider(
                "parallel",
                proposed,
                "shard optimizer state, then gradients, then parameters across "
                "the listed devices; the update is unchanged up to summation order",
                effective=mode,
                devices=parallel_devices(candidate),
            )
            if current.result == "LIKELY_TO_FIT":
                return

    if policy == "fast":
        checkpointing(False)
        if candidate.runtime.memory.activation_offload.enabled:
            memory = candidate.runtime.memory.model_copy(
                update={
                    "activation_offload": candidate.runtime.memory.activation_offload.model_copy(
                        update={"enabled": False}
                    ),
                }
            )
            consider(
                "activation_offload",
                candidate.model_copy(
                    update={
                        "runtime": candidate.runtime.model_copy(
                            update={"memory": memory}
                        )
                    }
                ),
                "avoid transfer overhead under fast policy",
                effective=False,
            )
        for micro in range(effective, candidate.training.micro_batch_size, -1):
            if effective % micro:
                continue
            proposed = _replace_microbatch(candidate, micro, effective)
            after = candidate_estimate(proposed)
            if after.result == "LIKELY_TO_FIT":
                consider(
                    "micro_batch_size",
                    proposed,
                    "larger divisible microbatch preserves effective batch",
                    effective=micro,
                    effective_batch_size=effective,
                )
                break
    else:
        if current.result != "LIKELY_TO_FIT":
            sharding()
        if policy == "max_fit" and current.result != "LIKELY_TO_FIT":
            for precision in ("bf16", "fp16"):
                supported = precision in runtime_info.tested_precisions
                decisions.append(
                    _decision(
                        "precision",
                        current,
                        current,
                        "validated compute precision but saved-tensor savings are not instrumented; no precision change or saving was assumed"
                        if supported
                        else "unsupported: precision lacks a successful runtime probe; no saving was assumed",
                        candidate=precision,
                        effective=candidate.runtime.precision,
                        supported=supported,
                        scientifically_significant=True,
                        applied=False,
                    )
                )
        if policy == "low_memory" or current.result != "LIKELY_TO_FIT":
            micros = (
                [1]
                if policy == "low_memory"
                else [
                    value
                    for value in range(candidate.training.micro_batch_size - 1, 0, -1)
                    if effective % value == 0
                ]
            )
            for micro in micros:
                consider(
                    "micro_batch_size",
                    _replace_microbatch(candidate, micro, effective),
                    "preserve effective batch while reducing activation dimensions",
                    effective=micro,
                    effective_batch_size=effective,
                )
                if current.result == "LIKELY_TO_FIT":
                    break
            if policy == "low_memory" or current.result != "LIKELY_TO_FIT":
                checkpointing(True)
            if policy == "low_memory" or current.result != "LIKELY_TO_FIT":
                chunked = _with_head_chunking(candidate)
                if not isinstance(chunked, str):
                    consider(
                        "output_head_chunk_tokens",
                        chunked,
                        "score the output head in chunks; the loss is the same "
                        "up to summation order",
                        effective=PROPOSED_HEAD_CHUNK_TOKENS,
                    )

        if policy == "max_fit" and current.result != "LIKELY_TO_FIT":
            decisions.append(
                {
                    "requested": "selective_checkpointing",
                    "effective": False,
                    "reason": "deferred; no saving was assumed",
                }
            )
            for length in sorted(
                set(config.runtime.memory.allowed_sequence_lengths), reverse=True
            ):
                if length >= candidate.training.seq_len:
                    continue
                proposed = candidate.model_copy(
                    update={
                        "training": candidate.training.model_copy(
                            update={"seq_len": length}
                        ),
                    }
                )
                consider(
                    "sequence_length",
                    proposed,
                    "explicit allowed_sequence_lengths candidate",
                    effective=length,
                    scientifically_significant=True,
                    tokens_per_update=effective * length,
                )
                if current.result == "LIKELY_TO_FIT":
                    break

        if candidate.runtime.memory.activation_offload.enabled or (
            policy in {"low_memory", "max_fit"} and current.result != "LIKELY_TO_FIT"
        ):
            decisions.append(
                {
                    "requested": "activation_offload",
                    "effective": candidate.runtime.memory.activation_offload.enabled,
                    "reason": "no validated capacity model for this backend; no saving was assumed",
                }
            )

        if (
            policy == "max_fit"
            and current.result != "LIKELY_TO_FIT"
            and runtime_info.engine == "pytorch"
            and runtime_info.backend != "cpu"
            and not candidate.optimizer.state_offload
        ):
            consider(
                "optimizer_state_offload",
                _with_optimizer_state_offload(candidate),
                "keep optimizer state in host memory and stream it per bucket; "
                "the update is unchanged",
                effective=True,
            )
        if policy == "max_fit" and current.result != "LIKELY_TO_FIT":
            precision_levers = {
                lever.name: lever
                for lever in MEMORY_LEVERS
                if lever.name
                in {"bf16_master_weights", "bf16_gradients", "bf16_optimizer_state"}
            }
            for option in config.runtime.memory.allowed_low_precision:
                if current.result == "LIKELY_TO_FIT":
                    break
                changed = precision_levers[option].apply(candidate, runtime_info)
                if isinstance(changed, str):
                    decisions.append(
                        {"requested": option, "effective": False, "reason": changed}
                    )
                    continue
                reason = (
                    "explicitly allowed bf16_sr master weights change numerics "
                    "(FP32 update registers with stochastic rounding)"
                    if option == "bf16_master_weights"
                    else "explicitly allowed reduced-precision storage changes numerics "
                    "(FP32 master weights stay)"
                )
                consider(
                    option,
                    changed,
                    reason,
                    effective=True,
                    scientifically_significant=True,
                )
        if policy == "max_fit" and current.result != "LIKELY_TO_FIT":
            for optimizer in config.runtime.memory.allowed_optimizers:
                if optimizer == candidate.optimizer.name:
                    continue
                if runtime_info.engine != "pytorch":
                    decisions.append(
                        {
                            "requested": "optimizer",
                            "candidate": optimizer,
                            "effective": candidate.optimizer.name,
                            "reason": "unsupported engine; no saving was assumed",
                        }
                    )
                    continue
                proposed = _with_optimizer(candidate, optimizer)
                after = candidate_estimate(proposed)
                if after.peak_bytes >= current.peak_bytes:
                    continue
                consider(
                    "optimizer",
                    proposed,
                    "explicit optimizer alternative changes update semantics; Adafactor uses relative step-size scaling",
                    effective=optimizer,
                    scientifically_significant=True,
                )
                if current.result == "LIKELY_TO_FIT":
                    break
            if current.result != "LIKELY_TO_FIT":
                for name in (
                    "expert_offload",
                    "parameter_offload",
                ):
                    decisions.append(
                        {
                            "requested": name,
                            "effective": False,
                            "reason": "deferred; no saving was assumed",
                        }
                    )
    return ResourceProposal(
        candidate.model_dump(mode="json"), tuple(decisions), current
    )


def write_resource_proposal(
    proposal: ResourceProposal, path: Path
) -> tuple[Path, Path]:
    """Publish a durable report first and its hash-bound YAML commit marker last."""
    config = RunConfig.model_validate(proposal.config).model_dump(mode="json")
    yaml_content = yaml.safe_dump(config, sort_keys=False, allow_unicode=True).encode(
        "utf-8"
    )
    report_content = (
        canonical_json(
            {
                "format_version": 1,
                "yaml_sha256": hashlib.sha256(yaml_content).hexdigest(),
                "config_sha256": config_sha256(config),
                "estimate": asdict(proposal.estimate),
                "decisions": proposal.decisions,
            }
        )
        + b"\n"
    )
    report_path = path.with_suffix(path.suffix + ".decisions.json")
    for destination in (path, report_path):
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(
                f"refusing to overwrite proposal artifact: {destination}"
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_files: dict[Path, Path] = {}
    created: list[Path] = []
    directory_fd = os.open(path.parent, os.O_RDONLY)
    try:
        for destination, content in (
            (report_path, report_content),
            (path, yaml_content),
        ):
            descriptor, temporary_name = tempfile.mkstemp(
                prefix=f".{destination.name}.", suffix=".tmp", dir=path.parent
            )
            temporary_files[destination] = Path(temporary_name)
            with os.fdopen(descriptor, "wb") as handle:
                handle.write(content)
                handle.flush()
                os.fsync(handle.fileno())
        # Link, never replace: a racing writer cannot be overwritten. Make the
        # report directory entry durable before exposing a usable config path.
        for destination in (report_path, path):
            os.link(temporary_files[destination], destination)
            created.append(destination)
            os.fsync(directory_fd)
    except BaseException:
        for destination in reversed(created):
            destination.unlink(missing_ok=True)
        if created:
            os.fsync(directory_fd)
        raise
    finally:
        try:
            for temporary in temporary_files.values():
                temporary.unlink(missing_ok=True)
        finally:
            os.close(directory_fd)
    return path, report_path


class DeviceMemorySpill(EngineOutOfMemory):
    """A running update outgrew device memory and would spill into host memory."""


@dataclass(frozen=True)
class SpillLimits:
    """When a training update is stopped instead of spilling.

    ``device_fraction`` of the device total (CUDA, ROCm, XPU) or of the
    recommended working set (MPS) bounds device memory in use;
    ``host_drop_fraction`` bounds how far host available memory may fall below
    its value after the first update.
    """

    device_fraction: float
    host_drop_fraction: float

    @classmethod
    def from_config(cls, config: RunConfig) -> SpillLimits | None:
        memory = config.runtime.memory
        if not memory.spill_guard.enabled:
            return None
        return cls(
            memory.max_device_memory_fraction, memory.spill_guard.host_drop_fraction
        )


def translate_torch_allocation_error(
    error: Exception, allocator_cap: SpillLimits | None
) -> Exception:
    """Normalize a PyTorch OOM without claiming a cap that was never installed."""
    if isinstance(error, EngineOutOfMemory):
        return error
    if not (
        isinstance(error, (torch.OutOfMemoryError, MemoryError))
        or (
            isinstance(error, RuntimeError)
            and re.search(
                r"\b(out of memory|cannot allocate memory|can't allocate memory|"
                r"allocation (?:failed|failure))\b",
                str(error),
                re.IGNORECASE,
            )
        )
    ):
        return error
    if allocator_cap is not None:
        return DeviceMemorySpill(
            "device memory spill: an allocation would exceed "
            f"{allocator_cap.device_fraction:g} of device memory "
            f"(runtime.memory.max_device_memory_fraction): {error}"
        )
    return EngineOutOfMemory(f"PyTorch allocation failed: {error}")


class MemoryMonitor:
    """Bounded per-update aggregates; sampled peaks are not native high-water marks."""

    def __init__(
        self,
        device: object,
        *,
        runtime_info: RuntimeInfo | None = None,
        sample_interval_seconds: float | None = None,
        spill_limits: SpillLimits | None = None,
    ) -> None:
        if sample_interval_seconds is not None and sample_interval_seconds < 0.01:
            raise ValueError("sample_interval_seconds must be at least 0.01 seconds")
        self.device = device
        self.runtime_info = runtime_info
        self.spill_limits = spill_limits
        self._host_baseline: int | None = None
        self.sample_interval_seconds = sample_interval_seconds
        self.unavailable_reasons: dict[str, str] = {}
        self._latest: dict[str, int | float | str] = {}
        self._peaks: dict[str, float] = {}
        self._sampling_seconds = 0.0
        self._native_peaks_valid = False
        self._lock, self._stop = Lock(), Event()
        self._observer: Thread | None = None
        self._observer_started: float | None = None

    @property
    def _device_type(self) -> str:
        return str(getattr(self.device, "type", self.device))

    def _native(self, name: str) -> int | None:
        kind = self._device_type
        try:
            if kind == "metal":
                import mlx.core as mx

                method = {
                    "allocated": mx.get_active_memory,
                    "peak_allocated": mx.get_peak_memory,
                    "cache": mx.get_cache_memory,
                }.get(name)
                return int(method()) if method is not None else None
            if kind in {"cuda", "xpu"}:
                api = getattr(torch, kind, None)
                method = getattr(
                    api,
                    {
                        "reserved": "memory_reserved",
                        "peak_allocated": "max_memory_allocated",
                        "peak_reserved": "max_memory_reserved",
                    }.get(name, ""),
                    None,
                )
                return int(method(self.device)) if method else None
            if kind == "mps" and name == "driver_allocated":
                method = getattr(torch.mps, "driver_allocated_memory", None)
                return int(method()) if method else None
        except ImportError, RuntimeError, AttributeError:
            return None
        return None

    def begin_update(self) -> None:
        self._stop_observer()
        with self._lock:
            self._latest.clear()
            self._peaks.clear()
            self._sampling_seconds = 0.0
            self.unavailable_reasons.clear()
        self._native_peaks_valid = False
        if self._device_type in {"cuda", "xpu"}:
            api = getattr(torch, self._device_type, None)
            reset = getattr(api, "reset_peak_memory_stats", None)
            try:
                if reset is not None:
                    reset(self.device)
                    self._native_peaks_valid = True
            except RuntimeError, AttributeError:
                pass
        elif self._device_type == "metal":
            try:
                import mlx.core as mx

                mx.reset_peak_memory()
                self._native_peaks_valid = True
            except ImportError, RuntimeError, AttributeError:
                pass
        self.sample("begin")
        if self.sample_interval_seconds is not None:
            self._stop.clear()
            self._observer_started = monotonic()
            self._observer = Thread(
                target=self._observe,
                name="klab-memory-observer",
                daemon=True,
            )
            self._observer.start()

    def _observe(self) -> None:
        while not self._stop.wait(self.sample_interval_seconds):
            self.sample("observer")

    def sample(self, phase: str) -> dict[str, int | float | str]:
        started = monotonic()
        sample: dict[str, int | float | str] = {
            "phase": phase,
            "monotonic_seconds": started,
        }
        try:
            sample["memory/process_rss_bytes"] = process_rss_bytes()
        except OSError, RuntimeError, psutil.Error:
            self.unavailable_reasons["memory/process_rss_bytes"] = (
                "process RSS API failed"
            )
        try:
            sample["memory/system_available_bytes"] = int(
                host_capacity.measure_memory().available
            )
        except OSError, RuntimeError, psutil.Error:
            self.unavailable_reasons["memory/system_available_bytes"] = (
                "system RAM API failed"
            )
        try:
            allocated = (
                self._native("allocated")
                if self._device_type == "metal"
                else allocated_memory_bytes(self.device)  # type: ignore[arg-type]
            )
        except RuntimeError, AttributeError:
            allocated = None
        if allocated is None:
            self.unavailable_reasons["memory/device_allocated_bytes"] = (
                f"{self._device_type} allocated-memory API unavailable or failed"
            )
        else:
            sample["memory/device_allocated_bytes"] = allocated
        native_metrics = [
            ("memory/device_reserved_bytes", "reserved"),
            ("memory/device_peak_allocated_bytes", "peak_allocated"),
            ("memory/device_peak_reserved_bytes", "peak_reserved"),
            ("memory/driver_allocated_bytes", "driver_allocated"),
        ]
        if self._device_type == "metal":
            native_metrics.append(("memory/device_cache_bytes", "cache"))
        for metric, native in native_metrics:
            if native.startswith("peak_") and not self._native_peaks_valid:
                self.unavailable_reasons[metric] = (
                    f"{self._device_type} per-update native peak reset unavailable or failed"
                )
                continue
            value = self._native(native)
            if value is None:
                self.unavailable_reasons[metric] = (
                    f"{self._device_type} native {native} API unavailable or failed"
                )
            else:
                sample[metric] = value
        with self._lock:
            self._latest = sample
            for metric, value in sample.items():
                if metric.startswith("memory/"):
                    self._peaks[metric] = max(
                        self._peaks.get(metric, 0.0), float(value)
                    )
            self._sampling_seconds += monotonic() - started
        if phase != "observer":
            # The observer thread cannot stop training; the next phase sample can.
            self._check_spill(sample)
        return sample

    def check_spill(self) -> None:
        """Cheap spill check between blocks: counters only, no sync, no record."""
        if self.spill_limits is None:
            return
        reading: dict[str, int | float | str] = {}
        try:
            allocated = (
                self._native("allocated")
                if self._device_type == "metal"
                else allocated_memory_bytes(self.device)  # type: ignore[arg-type]
            )
        except RuntimeError, AttributeError:
            allocated = None
        if allocated is not None:
            reading["memory/device_allocated_bytes"] = allocated
        for metric, native in (
            ("memory/device_reserved_bytes", "reserved"),
            ("memory/driver_allocated_bytes", "driver_allocated"),
        ):
            value = self._native(native)
            if value is not None:
                reading[metric] = value
        if self._host_baseline is not None:
            try:
                reading["memory/system_available_bytes"] = int(
                    host_capacity.measure_memory().available
                )
            except OSError, RuntimeError, psutil.Error:
                pass
        self._check_spill(reading)

    def _check_spill(self, sample: dict[str, int | float | str]) -> None:
        limits, runtime = self.spill_limits, self.runtime_info
        if limits is None:
            return
        gib = 1024**3
        total = None
        if runtime is not None:
            total = (
                runtime.device_recommended_bytes
                if self._device_type in {"mps", "metal"}
                else runtime.device_total_bytes
            )
        in_use = max(
            (
                float(sample[name])
                for name in (
                    "memory/device_allocated_bytes",
                    "memory/device_reserved_bytes",
                    "memory/device_peak_allocated_bytes",
                    "memory/device_peak_reserved_bytes",
                    "memory/driver_allocated_bytes",
                )
                if name in sample
            ),
            default=None,
        )
        if total and in_use is not None and in_use > limits.device_fraction * total:
            raise DeviceMemorySpill(
                f"device memory spill: {in_use / gib:.2f} GiB in use exceeds "
                f"{limits.device_fraction:g} of the device's {total / gib:.2f} GiB "
                "(runtime.memory.max_device_memory_fraction); stopped before "
                "allocations spill into host memory"
            )
        available = sample.get("memory/system_available_bytes")
        baseline = self._host_baseline
        if (
            baseline is not None
            and isinstance(available, int)
            and available < (1 - limits.host_drop_fraction) * baseline
        ):
            raise DeviceMemorySpill(
                f"device memory spill: host available memory fell from "
                f"{baseline / gib:.2f} GiB after the first update to "
                f"{available / gib:.2f} GiB, more than "
                f"{limits.host_drop_fraction:g} "
                "(runtime.memory.spill_guard.host_drop_fraction)"
            )

    def _stop_observer(self) -> float:
        if self._observer is None:
            return 0.0
        self._stop.set()
        self._observer.join()
        self._observer = None
        assert self._observer_started is not None
        seconds = monotonic() - self._observer_started
        self._observer_started = None
        return seconds

    def end_update(self) -> dict[str, float]:
        observer_seconds = self._stop_observer()
        end = self.sample("end")
        if self._host_baseline is None and isinstance(
            end.get("memory/system_available_bytes"), int
        ):
            self._host_baseline = int(end["memory/system_available_bytes"])
        with self._lock:
            result = {
                metric: float(value)
                for metric, value in self._latest.items()
                if metric.startswith("memory/")
            }
            result.update(
                {
                    metric: peak
                    for metric, peak in self._peaks.items()
                    if "peak" in metric
                }
            )
            if "memory/process_rss_bytes" in self._peaks:
                result["memory/process_peak_rss_bytes"] = self._peaks[
                    "memory/process_rss_bytes"
                ]
            if (
                self._device_type == "mps"
                and "memory/device_allocated_bytes" in self._peaks
            ):
                result["memory/device_sampled_peak_bytes"] = self._peaks[
                    "memory/device_allocated_bytes"
                ]
            result["memory/sampling_seconds"] = self._sampling_seconds
        result["memory/observer_active_seconds"] = observer_seconds
        return result

    def close(self) -> None:
        self._stop_observer()
