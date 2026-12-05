"""PyTorch implementation of XPU-friendly UltraMemV2 Product-Key Memory.

Design highlights:
- Parallel SwiGLU + gated Tucker-core Product-Key Memory residual branch with
  zero-initialized ``val_expand`` so fresh init or ``--promote`` starts cleanly
  on the identity residual path.
- Static-shape top-``m`` sub-key selection, rank-``r`` Tucker core interaction,
  and top-``k`` selection compiled through custom ops so ``torch.compile``
  (including ``fullgraph=True`` and ``activation_checkpointing.strategy:
  ffn_only``) runs without graph breaks.
- Memory-parallel value-table sharding across ranks (``rows_per_rank =
  ceil(total_slots / W)`` with a permanent zero sentinel at row ``0``): each
  rank gathers only from its local ``bf16`` shard and exchanges compact
  ``[B, T, value_dim]`` activations, with zero parameter gradient communication.
- Sparse row-wise Adagrad hook: value tables carry
  ``_klab_sparse_row_adagrad = True`` and ``requires_grad = False`` so main
  dense optimizers (AdamW / Muon+AdamW / Adafactor) and FSDP2 skip them
  entirely (0 dense gradient bytes, 0 Adam/Muon moment bytes). Updates coalesce
  active local rows via ``torch.unique``, accumulate ``grad_row.pow(2).mean(-1)``
  into FP32 1D ``row_sum_sq``, and stochastically round back to ``bf16`` using
  a global-row-keyed deterministic hash (bit-identical across world sizes and
  resumes).
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional

from klab.model.moe import diagnostic_writes_enabled
from klab.model.norm import RMSNorm
from klab.ultramem_v2 import UltraMemV2Params, device_memory_fraction

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:  # pragma: no cover - optional on CPU-only setups
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


if _HAS_TRITON:

    @triton.jit
    def _pkm_fwd_kernel(
        ids_ptr,
        w_ptr,
        val_ptr,
        out_ptr,
        M: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        d_blk = tl.program_id(1)
        d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        base_s = tok * M
        for s in range(M):
            idx = tl.load(ids_ptr + base_s + s).to(tl.int64)
            if idx > 0:
                w = tl.load(w_ptr + base_s + s).to(tl.float32)
                v = tl.load(val_ptr + idx * D + d_offs, mask=d_mask, other=0.0).to(
                    tl.float32
                )
                acc += v * w
        tl.store(out_ptr + tok * D + d_offs, acc, mask=d_mask)

    @triton.jit
    def _pkm_bwd_gw_kernel(
        ids_ptr,
        grad_out_ptr,
        val_ptr,
        gw_ptr,
        M: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        tok = tl.program_id(0).to(tl.int64)
        s = tl.program_id(1)
        idx = tl.load(ids_ptr + tok * M + s).to(tl.int64)
        if idx <= 0:
            tl.store(gw_ptr + tok * M + s, 0.0)
            return
        acc = 0.0
        for d0 in range(0, D, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < D
            v = tl.load(val_ptr + idx * D + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            g = tl.load(grad_out_ptr + tok * D + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            acc += tl.sum(v * g, axis=0)
        tl.store(gw_ptr + tok * M + s, acc)

    @triton.jit
    def _segment_sum_grad_kernel(
        perm_ptr,
        w_flat_ptr,
        g_2d_ptr,
        run_starts_ptr,
        run_ends_ptr,
        out_ptr,
        n_runs,
        M: tl.constexpr,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        run_id = tl.program_id(0).to(tl.int64)
        if run_id >= n_runs:
            return
        d_blk = tl.program_id(1)
        d_offs = d_blk * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < D
        start = tl.load(run_starts_ptr + run_id)
        end = tl.load(run_ends_ptr + run_id)
        acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in range(start, end):
            flat_pos = tl.load(perm_ptr + k).to(tl.int64)
            tok = flat_pos // M
            w = tl.load(w_flat_ptr + flat_pos).to(tl.float32)
            g = tl.load(g_2d_ptr + tok * D + d_offs, mask=d_mask, other=0.0).to(
                tl.float32
            )
            acc += g * w
        tl.store(out_ptr + run_id * D + d_offs, acc, mask=d_mask)


_POOL_REGISTRY: dict[int, weakref.ReferenceType[UltraMemV2ValuePool]] = {}
_METRICS_REGISTRY: dict[int, weakref.ReferenceType[UltraMemV2FFN]] = {}
_ACTIVE_DEVICE_GRAD_POOLS: set[int] = set()
_SHARED_POOL_SCOPE: ContextVar[dict[str, UltraMemV2ValuePool] | None] = ContextVar(
    "klab_ultramem_v2_shared_pools", default=None
)
_NEXT_HANDLE = 1


@contextmanager
def ultramem_shared_pool_scope() -> Iterator[None]:
    """Reuse ``UltraMemV2ValuePool`` instances by ``shared_pool_group`` during build.

    Prevents later layers in the same ``shared_pool_group`` from allocating
    throwaway value tables before sharing is bound.
    """
    token = _SHARED_POOL_SCOPE.set({})
    try:
        yield
    finally:
        _SHARED_POOL_SCOPE.reset(token)


def _cleanup_pool_handle(handle: int) -> None:
    _POOL_REGISTRY.pop(handle, None)
    _ACTIVE_DEVICE_GRAD_POOLS.discard(handle)


def _register_pool(pool: UltraMemV2ValuePool) -> int:
    global _NEXT_HANDLE
    handle = _NEXT_HANDLE
    _NEXT_HANDLE += 1
    _POOL_REGISTRY[handle] = weakref.ref(
        pool, lambda _ref, key=handle: _cleanup_pool_handle(key)
    )
    return handle


def _register_metrics(module: UltraMemV2FFN) -> int:
    global _NEXT_HANDLE
    handle = _NEXT_HANDLE
    _NEXT_HANDLE += 1
    _METRICS_REGISTRY[handle] = weakref.ref(
        module, lambda _ref, key=handle: _METRICS_REGISTRY.pop(key, None)
    )
    return handle


def _hash_u16(
    global_ids: Tensor,
    cols: Tensor,
    seed: int,
    step: int,
    stream_id: int,
) -> Tensor:
    """Stateless, world-size-invariant uniform 16-bit integer hash in int32.

    Every intermediate stays within ``[0, 2^59)``, avoiding signed int64
    overflow on CPU, CUDA, ROCm, and Intel XPU.
    """
    base = (
        (int(seed) * 1_000_003 + int(step)) * 1_000_033 + int(stream_id)
    ) & 0xFFFFFFFF
    h = (
        global_ids.to(torch.int64).unsqueeze(1) * 2654435761
        + cols.to(torch.int64).unsqueeze(0) * 2246822519
        + base
    ) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = ((h ^ (h >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    h = (h ^ (h >> 16)) & 0xFFFF
    return h.to(torch.int32)


def stochastic_round_bf16_indexed(
    value: Tensor,
    global_ids: Tensor,
    seed: int,
    step: int,
    stream_id: int,
    *,
    chunk_rows: int = 32_768,
) -> Tensor:
    """Round FP32 ``[U, D_v]`` rows to bf16 using per-global-row deterministic SR."""
    n_rows, width = int(value.shape[0]), int(value.shape[-1])
    if n_rows == 0:
        return torch.empty((0, width), dtype=torch.bfloat16, device=value.device)
    cols = torch.arange(width, device=value.device, dtype=torch.int64)
    if n_rows <= chunk_rows:
        noise = _hash_u16(global_ids, cols, seed, step, stream_id)
        bits = value.contiguous().view(torch.int32)
        rounded = (bits + noise) & -(1 << 16)
        return rounded.view(torch.float32).to(torch.bfloat16)
    out = torch.empty((n_rows, width), dtype=torch.bfloat16, device=value.device)
    for start in range(0, n_rows, chunk_rows):
        end = min(start + chunk_rows, n_rows)
        noise = _hash_u16(global_ids[start:end], cols, seed, step, stream_id)
        bits = value[start:end].contiguous().view(torch.int32)
        rounded = (bits + noise) & -(1 << 16)
        out[start:end] = rounded.view(torch.float32).to(torch.bfloat16)
    return out


def _deterministic_init_rows(
    global_ids: Tensor,
    value_dim: int,
    device: torch.device,
    seed: int = 0,
    *,
    chunk_rows: int = 16384,
) -> Tensor:
    """Deterministic zero-mean bf16 row initialization independent of shard layout."""
    total = int(global_ids.numel())
    if total == 0:
        return torch.empty((0, value_dim), dtype=torch.bfloat16, device=device)
    out = torch.empty((total, value_dim), dtype=torch.bfloat16, device=device)
    cols = torch.arange(value_dim, device=device, dtype=torch.int64)
    scale = math.sqrt(3.0) * 0.02
    for start in range(0, total, chunk_rows):
        end = min(start + chunk_rows, total)
        # Uniform in [-1, 1] scaled to std ~= 0.02 (sqrt(3) * 0.02 ~= 0.034641)
        u = _hash_u16(global_ids[start:end], cols, seed, 0, 0).float() / 32767.5 - 1.0
        out[start:end].copy_((u * scale).to(torch.bfloat16))
    return out


def _use_distributed(pool: UltraMemV2ValuePool) -> bool:
    return (
        pool.world_size > 1
        and dist.is_available()
        and dist.is_initialized()
        and dist.get_world_size() == pool.world_size
    )


def _use_triton_pkm(device: torch.device) -> bool:
    return _HAS_TRITON and device.type in {"cuda", "xpu"}


def _local_weighted_lookup(
    local_ids: Tensor, weights: Tensor, values: Tensor
) -> Tensor:
    """Weighted sum over ``(num_heads, top_k)`` into ``[..., value_dim]`` FP32."""
    lead_shape = local_ids.shape[:-2]
    num_heads, top_k = local_ids.shape[-2], local_ids.shape[-1]
    value_dim = values.shape[-1]
    n_rows = math.prod(lead_shape)
    slots_per_tok = num_heads * top_k
    if _use_triton_pkm(values.device) and n_rows > 0 and slots_per_tok > 0:
        ids_2d = (
            (
                local_ids.to(torch.int32)
                if values.shape[0] <= 2_147_483_647
                else local_ids
            )
            .contiguous()
            .view(n_rows, slots_per_tok)
        )
        w_2d = weights.float().contiguous().view(n_rows, slots_per_tok)
        val_c = values.contiguous()
        out = torch.empty(
            (n_rows, value_dim), dtype=torch.float32, device=values.device
        )
        block_d = (
            256 if value_dim >= 256 else max(16, triton.next_power_of_2(value_dim))
        )
        _pkm_fwd_kernel[(n_rows, triton.cdiv(value_dim, block_d))](
            ids_2d,
            w_2d,
            val_c,
            out,
            M=slots_per_tok,
            D=value_dim,
            BLOCK_D=block_d,
        )
        return out.view(*lead_shape, value_dim)

    ids_3d = local_ids.reshape(n_rows, num_heads, top_k)
    w_3d = weights.float().reshape(n_rows, num_heads, top_k)
    out = torch.empty((n_rows, value_dim), dtype=torch.float32, device=values.device)
    chunk_tokens = 1024
    for t_start in range(0, n_rows, chunk_tokens):
        t_end = min(t_start + chunk_tokens, n_rows)
        gathered = functional.embedding(ids_3d[t_start:t_end], values)
        out[t_start:t_end].copy_(
            (gathered.float() * w_3d[t_start:t_end].unsqueeze(-1)).sum(dim=(1, 2))
        )
    return out.view(*lead_shape, value_dim)


def _local_grad_weights(
    local_ids: Tensor, grad_out_f: Tensor, values: Tensor
) -> Tensor:
    """Dot product ``sum_d(values[local_ids] * grad_out_f)`` in ``[..., H, K]`` FP32."""
    lead_shape = local_ids.shape[:-2]
    num_heads, top_k = local_ids.shape[-2], local_ids.shape[-1]
    value_dim = values.shape[-1]
    n_rows = math.prod(lead_shape)
    slots_per_tok = num_heads * top_k
    if _use_triton_pkm(values.device) and n_rows > 0 and slots_per_tok > 0:
        ids_2d = (
            (
                local_ids.to(torch.int32)
                if values.shape[0] <= 2_147_483_647
                else local_ids
            )
            .contiguous()
            .view(n_rows, slots_per_tok)
        )
        g_2d = grad_out_f.contiguous().view(n_rows, value_dim)
        val_c = values.contiguous()
        gw = torch.empty(
            (n_rows, slots_per_tok), dtype=torch.float32, device=values.device
        )
        block_d = (
            256 if value_dim >= 256 else max(16, triton.next_power_of_2(value_dim))
        )
        _pkm_bwd_gw_kernel[(n_rows, slots_per_tok)](
            ids_2d,
            g_2d,
            val_c,
            gw,
            M=slots_per_tok,
            D=value_dim,
            BLOCK_D=block_d,
        )
        return gw.view(*lead_shape, num_heads, top_k)

    ids_3d = local_ids.reshape(n_rows, num_heads, top_k)
    g_2d = grad_out_f.reshape(n_rows, value_dim)
    gw = torch.empty(
        (n_rows, num_heads, top_k), dtype=torch.float32, device=values.device
    )
    chunk_tokens = 1024
    for t_start in range(0, n_rows, chunk_tokens):
        t_end = min(t_start + chunk_tokens, n_rows)
        gathered = functional.embedding(ids_3d[t_start:t_end], values)
        gw[t_start:t_end].copy_(
            (gathered.float() * g_2d[t_start:t_end].unsqueeze(1).unsqueeze(2)).sum(
                dim=-1
            )
        )
    return gw.view(*lead_shape, num_heads, top_k)


def _lookup_forward_impl(
    pool: UltraMemV2ValuePool,
    topk_ids: Tensor,
    weights: Tensor,
    values: Tensor,
) -> Tensor:
    """Forward lookup for single-device, shared-input MP, or DP memory parallelism."""
    n_tokens, num_heads, top_k = topk_ids.shape
    value_dim = values.shape[-1]
    shard_start = pool.shard_start
    shard_end = pool.shard_end
    zero = topk_ids.new_zeros(())

    if not _use_distributed(pool):
        in_shard = (topk_ids >= shard_start) & (topk_ids < shard_end)
        local_ids = torch.where(in_shard, topk_ids - shard_start + 1, zero)
        return _local_weighted_lookup(local_ids, weights, values)

    if pool.shared_inputs:
        in_shard = (topk_ids >= shard_start) & (topk_ids < shard_end)
        local_ids = torch.where(in_shard, topk_ids - shard_start + 1, zero)
        out = _local_weighted_lookup(local_ids, weights, values).contiguous()
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        return out

    # Data-parallel memory parallelism (zero1 / zero2 / fsdp): each rank has a
    # distinct microbatch of shape [N, H, K]. Pack indices + weights into one
    # collective launch (int32 IDs when total_slots <= 2^31 - 1, preserving
    # 0-ULP bit-identity across world sizes), look up against this rank's local
    # shard, and reduce-scatter compact [W, N, value_dim] partials.
    world = pool.world_size
    flat_weights = weights.float().contiguous().reshape(-1)
    if pool.total_slots <= 2_147_483_647:
        flat_ids_f32 = (
            topk_ids.to(torch.int32).contiguous().reshape(-1).view(torch.float32)
        )
        id_numel = flat_ids_f32.numel()
        send_f32 = torch.cat((flat_ids_f32, flat_weights), dim=0)
        recv_f32 = torch.empty(
            world * send_f32.numel(), dtype=torch.float32, device=send_f32.device
        )
        dist.all_gather_into_tensor(recv_f32, send_f32)
        recv_2d = recv_f32.view(world, -1)
        all_ids = (
            recv_2d[:, :id_numel]
            .contiguous()
            .view(torch.int32)
            .to(topk_ids.dtype)
            .view(world, n_tokens, num_heads, top_k)
        )
        all_weights = (
            recv_2d[:, id_numel:].contiguous().view(world, n_tokens, num_heads, top_k)
        )
    else:
        flat_ids = topk_ids.contiguous().reshape(-1)
        all_ids_flat = torch.empty(
            world * flat_ids.numel(), dtype=flat_ids.dtype, device=flat_ids.device
        )
        all_weights_flat = torch.empty(
            world * flat_weights.numel(),
            dtype=flat_weights.dtype,
            device=flat_weights.device,
        )
        dist.all_gather_into_tensor(all_ids_flat, flat_ids)
        dist.all_gather_into_tensor(all_weights_flat, flat_weights)
        all_ids = all_ids_flat.view(world, n_tokens, num_heads, top_k)
        all_weights = all_weights_flat.view(world, n_tokens, num_heads, top_k)
    in_shard = (all_ids >= shard_start) & (all_ids < shard_end)
    local_ids = torch.where(in_shard, all_ids - shard_start + 1, zero)
    if getattr(pool, "_slot_observer", None) is not None:
        pool._last_all_ids = all_ids.detach()  # type: ignore[attr-defined]
    partial_out = _local_weighted_lookup(local_ids, all_weights, values)
    out_flat = torch.empty(
        n_tokens * value_dim, dtype=torch.float32, device=values.device
    )
    dist.reduce_scatter_tensor(
        out_flat, partial_out.contiguous().reshape(-1), op=dist.ReduceOp.SUM
    )
    return out_flat.view(n_tokens, value_dim)


def _lookup_backward_impl(
    pool: UltraMemV2ValuePool,
    topk_ids: Tensor,
    weights: Tensor,
    values: Tensor,
    grad_out: Tensor,
) -> Tensor:
    """Backward routing: exact ``grad_weights`` + local sparse value grads."""
    n_tokens, num_heads, top_k = topk_ids.shape
    value_dim = values.shape[-1]
    shard_start = pool.shard_start
    shard_end = pool.shard_end
    zero = topk_ids.new_zeros(())
    grad_out_f = grad_out.float().contiguous()

    if not _use_distributed(pool):
        in_shard = (topk_ids >= shard_start) & (topk_ids < shard_end)
        local_ids = torch.where(in_shard, topk_ids - shard_start + 1, zero)
        grad_weights = _local_grad_weights(local_ids, grad_out_f, values)
        pool.record_sparse_grad(local_ids, weights, grad_out_f)
        return grad_weights.to(weights.dtype)

    if pool.shared_inputs:
        in_shard = (topk_ids >= shard_start) & (topk_ids < shard_end)
        local_ids = torch.where(in_shard, topk_ids - shard_start + 1, zero)
        grad_weights_local = _local_grad_weights(
            local_ids, grad_out_f, values
        ).contiguous()
        dist.all_reduce(grad_weights_local, op=dist.ReduceOp.SUM)
        pool.record_sparse_grad(local_ids, weights, grad_out_f)
        return grad_weights_local.to(weights.dtype)

    world = pool.world_size
    flat_weights = weights.float().contiguous().reshape(-1)
    flat_grad_out = grad_out_f.reshape(-1)
    if pool.total_slots <= 2_147_483_647:
        flat_ids_f32 = (
            topk_ids.to(torch.int32).contiguous().reshape(-1).view(torch.float32)
        )
        id_numel = flat_ids_f32.numel()
        w_numel = flat_weights.numel()
        send_f32 = torch.cat((flat_ids_f32, flat_weights, flat_grad_out), dim=0)
        recv_f32 = torch.empty(
            world * send_f32.numel(), dtype=torch.float32, device=send_f32.device
        )
        dist.all_gather_into_tensor(recv_f32, send_f32)
        recv_2d = recv_f32.view(world, -1)
        all_ids = (
            recv_2d[:, :id_numel]
            .contiguous()
            .view(torch.int32)
            .to(topk_ids.dtype)
            .view(world, n_tokens, num_heads, top_k)
        )
        all_weights = (
            recv_2d[:, id_numel : id_numel + w_numel]
            .contiguous()
            .view(world, n_tokens, num_heads, top_k)
        )
        all_grad_out = (
            recv_2d[:, id_numel + w_numel :]
            .contiguous()
            .view(world, n_tokens, value_dim)
        )
    else:
        flat_ids = topk_ids.contiguous().reshape(-1)
        all_ids_flat = torch.empty(
            world * flat_ids.numel(), dtype=flat_ids.dtype, device=flat_ids.device
        )
        all_weights_flat = torch.empty(
            world * flat_weights.numel(),
            dtype=flat_weights.dtype,
            device=flat_weights.device,
        )
        all_grad_out_flat = torch.empty(
            world * flat_grad_out.numel(),
            dtype=flat_grad_out.dtype,
            device=flat_grad_out.device,
        )
        dist.all_gather_into_tensor(all_ids_flat, flat_ids)
        dist.all_gather_into_tensor(all_weights_flat, flat_weights)
        dist.all_gather_into_tensor(all_grad_out_flat, flat_grad_out)
        all_ids = all_ids_flat.view(world, n_tokens, num_heads, top_k)
        all_weights = all_weights_flat.view(world, n_tokens, num_heads, top_k)
        all_grad_out = all_grad_out_flat.view(world, n_tokens, value_dim)
    in_shard = (all_ids >= shard_start) & (all_ids < shard_end)
    local_ids = torch.where(in_shard, all_ids - shard_start + 1, zero)
    partial_gw = _local_grad_weights(local_ids, all_grad_out, values)
    gw_flat = torch.empty(
        n_tokens * num_heads * top_k, dtype=torch.float32, device=values.device
    )
    dist.reduce_scatter_tensor(
        gw_flat, partial_gw.contiguous().reshape(-1), op=dist.ReduceOp.SUM
    )
    pool.record_sparse_grad(
        local_ids.reshape(world * n_tokens, num_heads, top_k),
        all_weights.reshape(world * n_tokens, num_heads, top_k),
        all_grad_out.reshape(world * n_tokens, value_dim),
    )
    return gw_flat.view(n_tokens, num_heads, top_k).to(weights.dtype)


@torch.library.custom_op("klab_ultramem_v2::lookup_backward", mutates_args=())
def _ultramem_lookup_backward_op(
    topk_ids: Tensor,
    weights: Tensor,
    values: Tensor,
    grad_out: Tensor,
    pool_id: int,
) -> Tensor:
    ref = _POOL_REGISTRY.get(pool_id)
    pool = ref() if ref is not None else None
    if pool is None:
        raise RuntimeError("UltraMemV2ValuePool handle expired before backward")
    return _lookup_backward_impl(pool, topk_ids, weights, values, grad_out)


@_ultramem_lookup_backward_op.register_fake
def _ultramem_lookup_backward_fake(
    topk_ids: Tensor,
    weights: Tensor,
    values: Tensor,
    grad_out: Tensor,
    pool_id: int,
) -> Tensor:
    del topk_ids, values, grad_out, pool_id
    return torch.empty_like(weights)


@torch.library.custom_op("klab_ultramem_v2::lookup", mutates_args=())
def _ultramem_lookup_op(
    topk_ids: Tensor,
    weights: Tensor,
    values: Tensor,
    pool_id: int,
) -> Tensor:
    ref = _POOL_REGISTRY.get(pool_id)
    pool = ref() if ref is not None else None
    if pool is None:
        raise RuntimeError("UltraMemV2ValuePool handle expired before forward")
    return _lookup_forward_impl(pool, topk_ids, weights, values)


@_ultramem_lookup_op.register_fake
def _ultramem_lookup_fake(
    topk_ids: Tensor,
    weights: Tensor,
    values: Tensor,
    pool_id: int,
) -> Tensor:
    del pool_id
    return weights.new_empty((topk_ids.shape[0], values.shape[-1]), dtype=torch.float32)


def _setup_lookup_context(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    del output
    topk_ids, weights, values, pool_id = inputs
    ctx.save_for_backward(topk_ids, weights, values)
    ctx.pool_id = pool_id


def _lookup_autograd_backward(
    ctx: Any, grad_out: Tensor
) -> tuple[None, Tensor, None, None]:
    topk_ids, weights, values = ctx.saved_tensors
    grad_weights = _ultramem_lookup_backward_op(
        topk_ids, weights, values, grad_out, ctx.pool_id
    )
    return None, grad_weights, None, None


_ultramem_lookup_op.register_autograd(
    _lookup_autograd_backward, setup_context=_setup_lookup_context
)


@torch.library.custom_op("klab_ultramem_v2::record_metrics", mutates_args=("sink",))
def _ultramem_record_metrics_op(
    topk_ids: Tensor,
    topk_probs: Tensor,
    gate_act: Tensor,
    sink: Tensor,
    metrics_id: int,
) -> None:
    del sink
    if diagnostic_writes_enabled():
        ref = _METRICS_REGISTRY.get(metrics_id)
        module = ref() if ref is not None else None
        if module is not None:
            module._record_metrics(topk_ids, topk_probs, gate_act)


@_ultramem_record_metrics_op.register_fake
def _ultramem_record_metrics_fake(
    topk_ids: Tensor,
    topk_probs: Tensor,
    gate_act: Tensor,
    sink: Tensor,
    metrics_id: int,
) -> None:
    del topk_ids, topk_probs, gate_act, sink, metrics_id


@torch.library.custom_op("klab_ultramem_v2::router_topk", mutates_args=())
def _router_topk_op(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    vals, idx = torch.topk(scores, k=k, dim=-1)
    return vals.clone(), idx.clone()


@_router_topk_op.register_fake
def _router_topk_fake(scores: Tensor, k: int) -> tuple[Tensor, Tensor]:
    shape = (*scores.shape[:-1], k)
    return scores.new_empty(shape), scores.new_empty(shape, dtype=torch.int64)


@torch.library.custom_op("klab_ultramem_v2::router_topk_bwd", mutates_args=())
def _router_topk_bwd_op(grad_vals: Tensor, idx: Tensor, last_dim: int) -> Tensor:
    out = grad_vals.new_zeros((*grad_vals.shape[:-1], last_dim))
    out.scatter_(-1, idx, grad_vals)
    return out


@_router_topk_bwd_op.register_fake
def _router_topk_bwd_fake(grad_vals: Tensor, idx: Tensor, last_dim: int) -> Tensor:
    del idx
    return grad_vals.new_empty((*grad_vals.shape[:-1], last_dim))


def _setup_router_topk_context(
    ctx: Any, inputs: tuple[Any, ...], output: tuple[Tensor, Tensor]
) -> None:
    scores, _k = inputs
    _vals, idx = output
    ctx.save_for_backward(idx)
    ctx.last_dim = int(scores.shape[-1])


def _router_topk_autograd_backward(
    ctx: Any, grad_vals: Tensor, _grad_idx: Tensor | None
) -> tuple[Tensor, None]:
    (idx,) = ctx.saved_tensors
    return _router_topk_bwd_op(grad_vals, idx, ctx.last_dim), None


_router_topk_op.register_autograd(
    _router_topk_autograd_backward, setup_context=_setup_router_topk_context
)


def _device_dense_grad_budget_bytes(dev: torch.device) -> int:
    """Return max live ``memory_allocated(dev)`` allowed after dense grad admission.

    Derived from ``get_device_properties(dev).total_memory`` scaled by the
    configured ``runtime.memory.max_device_memory_fraction`` (recorded by
    :func:`klab.engines.pytorch.cap_allocator`, defaulting to ``0.90``), minus
    workspace headroom so smaller GPUs fall back to host FP16 rather than OOMing.
    """
    backend_mod = getattr(torch, dev.type, None)
    get_props = getattr(backend_mod, "get_device_properties", None)
    if get_props is None:
        return 0
    total_bytes = int(get_props(dev).total_memory)
    if total_bytes <= 0:
        return 0
    fraction = device_memory_fraction(dev.type, dev.index, default=0.90)
    cap_bytes = int(total_bytes * fraction)
    headroom_bytes = max(int(2.0 * (1024**3)), int(cap_bytes * 0.08))
    return max(0, cap_bytes - headroom_bytes)


_HOST_SPARSE_STEP_CHUNK_ROWS = 32_768
# Total for both pinned gradient and index buffers, per active value pool.
_HOST_SPARSE_PIN_BUDGET_BYTES = 64 * 1024**2


def _gather_host_sparse_chunk(
    host: Tensor, slot_ids: Tensor, *, out: Tensor | None = None
) -> tuple[Tensor, Tensor] | None:
    grad = torch.index_select(host, 0, slot_ids, out=out)
    host.index_fill_(0, slot_ids, 0.0)
    nonzero = grad.abs().sum(dim=-1) > 0
    if not bool(nonzero.any()):
        return None
    if not bool(nonzero.all()):
        return slot_ids[nonzero], grad[nonzero]
    return slot_ids, grad


class _PinnedHostSparseStaging:
    """Keep host gathers ahead of accelerator work without reusing live DMA input."""

    def __init__(self, device: torch.device, rows: int, width: int, backend: Any):
        self.device = device
        self.rows = rows
        self.backend = backend
        self.slots = [
            (
                torch.empty(rows, dtype=torch.int64, device="cpu", pin_memory=True),
                torch.empty(
                    (rows, width), dtype=torch.float16, device="cpu", pin_memory=True
                ),
                backend.Event(),
            )
            for _ in range(2)
        ]
        self.inflight = [False, False]
        self.next_slot = 0

    def _wait(self, slot: int) -> None:
        if self.inflight[slot]:
            self.slots[slot][2].synchronize()
            self.inflight[slot] = False

    def close(self) -> None:
        for slot in range(len(self.slots)):
            self._wait(slot)

    def transfer(self, host: Tensor, slot_ids: Tensor) -> tuple[Tensor, Tensor] | None:
        slot = self.next_slot
        self._wait(slot)
        ids, grads, event = self.slots[slot]
        g_stage = grads[: slot_ids.numel()]
        result = _gather_host_sparse_chunk(host, slot_ids, out=g_stage)
        if result is None:
            return None
        select, values = result
        size = select.numel()
        ids[:size].copy_(select)
        if values is not g_stage:
            # Partial zero rows require compaction; the all-nonzero path
            # gathers directly into pinned storage without a pageable copy.
            grads[:size].copy_(values)
        # Use the consumer's stream. While this transfer and the subsequent
        # update run, CPU can gather the next chunk into the other slot.
        stream = self.backend.current_stream(self.device)
        try:
            idx_dev = ids[:size].to(device=self.device, non_blocking=True)
            grad_dev = grads[:size].to(device=self.device, non_blocking=True)
            event.record(stream)
        except BaseException:
            # Even if queuing the second copy or recording its fence fails,
            # do not let the caller overwrite/free a still-live pinned source.
            stream.synchronize()
            raise
        self.inflight[slot] = True
        self.next_slot = 1 - slot
        return idx_dev, grad_dev


def _host_sparse_staging(
    device: torch.device, rows: int, width: int
) -> _PinnedHostSparseStaging | None:
    if device.type not in {"cuda", "xpu"}:
        return None
    backend = getattr(torch, device.type)
    if not all(hasattr(backend, feature) for feature in ("Event", "current_stream")):
        return None
    # Half precision rows (2 bytes/value) and int64 indices (8 bytes/row),
    # each double buffered. Bound pinned usage independently of table size.
    capacity = min(
        rows,
        _HOST_SPARSE_STEP_CHUNK_ROWS,
        _HOST_SPARSE_PIN_BUDGET_BYTES // (2 * (2 * width + 8)),
    )
    if capacity < 1:
        return None
    try:
        return _PinnedHostSparseStaging(device, capacity, width, backend)
    except NotImplementedError, RuntimeError:
        # Some builds/platforms cannot pin memory, or the pinned budget is
        # exhausted. Retain the synchronous host path in those environments.
        return None


class UltraMemV2ValuePool(nn.Module):
    """Sharded BF16 PKM value table with local FP32 sparse row-wise Adagrad.

    Storage layout:
    - ``values`` has shape ``[rows_per_rank + 1, value_dim]`` in ``bfloat16``
      with index ``0`` permanently pinned to zeros (sentinel for out-of-shard
      slot IDs so XPU ``torch.compile`` keeps every index buffer static).
    - Valid local slots live at indices ``1 .. local_valid_rows``, representing
      global slots ``shard_start .. shard_end - 1``.
    - ``values`` carries ``_klab_sparse_row_adagrad = True`` and
      ``requires_grad = False`` so main dense optimizers and FSDP2 skip it
      entirely (0 dense gradient bytes, 0 Adam/Muon moment bytes).
    - ``row_sum_sq`` is a non-persistent FP32 1D buffer of shape
      ``[rows_per_rank]`` updated only for coalesced active rows.
    """

    def __init__(
        self,
        total_slots: int,
        value_dim: int,
        *,
        rank: int = 0,
        world_size: int = 1,
        shared_inputs: bool = False,
        sparse_lr_multiplier: float = 1.0,
        adagrad_eps: float = 1e-8,
        adagrad_init: float = 1e-6,
    ) -> None:
        super().__init__()
        if world_size < 1 or not 0 <= rank < world_size:
            raise ValueError(
                f"invalid UltraMemV2 shard: rank={rank}, world_size={world_size}"
            )
        self.total_slots = total_slots
        self.value_dim = value_dim
        self.rank = rank
        self.world_size = world_size
        self.shared_inputs = shared_inputs
        self.rows_per_rank = math.ceil(total_slots / world_size)
        self.shard_start = rank * self.rows_per_rank
        self.shard_end = min(total_slots, self.shard_start + self.rows_per_rank)
        self.local_valid_rows = max(0, self.shard_end - self.shard_start)
        self.sparse_lr_multiplier = sparse_lr_multiplier
        self.adagrad_eps = adagrad_eps
        self.adagrad_init = adagrad_init
        self.sparse_trainable = float(sparse_lr_multiplier) > 0.0
        self.step_count = 0

        self.values = nn.Parameter(
            torch.zeros(self.rows_per_rank + 1, value_dim, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.values._klab_sparse_row_adagrad = True  # type: ignore[attr-defined]
        self.values._klab_skip_default_init = True  # type: ignore[attr-defined]
        self.register_buffer(
            "row_sum_sq",
            torch.full((self.rows_per_rank,), adagrad_init, dtype=torch.float32),
            persistent=False,
        )
        self._pending_grads: list[tuple[Tensor, Tensor]] = []
        self._grad_mode: Literal["unset", "device", "host"] = "unset"
        self._dense_grad_bf16: Tensor | None = None
        self._dense_grad_touched: Tensor | None = None
        self._dense_grad_dirty: bool = False
        self._host_grad_fp16: Tensor | None = None
        self._host_grad_touched: Tensor | None = None
        self._host_grad_scale: float = 64.0
        self._host_grad_dirty: bool = False
        self._host_finite_checked: bool = False
        self._host_step_staging: _PinnedHostSparseStaging | Literal[False] | None = None
        self._dense_grad_draws: int = 0
        self._saw_nonfinite_grad: bool = False
        self._pool_id = _register_pool(self)

    def _release_sparse_grad_buffers(self) -> None:
        if self._host_step_staging:
            self._host_step_staging.close()
        self._host_step_staging = None
        self._pending_grads.clear()
        self._grad_mode = "unset"
        self._dense_grad_bf16 = None
        self._dense_grad_touched = None
        self._dense_grad_dirty = False
        _ACTIVE_DEVICE_GRAD_POOLS.discard(self._pool_id)
        self._host_grad_fp16 = None
        self._host_grad_touched = None
        self._host_grad_scale = 64.0
        self._host_grad_dirty = False
        self._host_finite_checked = False
        self._dense_grad_draws = 0
        self._saw_nonfinite_grad = False

    def _apply(self, fn: Any, recurse: bool = True) -> UltraMemV2ValuePool:
        prev_dev = self.values.device
        out = super()._apply(fn, recurse=recurse)
        if self.values.device != prev_dev:
            self._release_sparse_grad_buffers()
        return out

    @torch.no_grad()
    def reset_parameters(self, seed: int = 0) -> None:
        """Deterministically initialize this rank's local shard from global row IDs."""
        self.values.data.zero_()
        if self.local_valid_rows > 0:
            chunk_rows = 16384
            for offset in range(0, self.local_valid_rows, chunk_rows):
                count = min(chunk_rows, self.local_valid_rows - offset)
                global_ids = torch.arange(
                    self.shard_start + offset,
                    self.shard_start + offset + count,
                    device=self.values.device,
                    dtype=torch.int64,
                )
                self.values.data[1 + offset : 1 + offset + count].copy_(
                    _deterministic_init_rows(
                        global_ids, self.value_dim, self.values.device, seed=seed
                    )
                )
        self.row_sum_sq.fill_(self.adagrad_init)
        self.step_count = 0
        self._release_sparse_grad_buffers()

    def _save_to_state_dict(
        self, destination: dict[str, Any], prefix: str, keep_vars: bool
    ) -> None:
        # Expose valid local rows without row 0 sentinel. On single-device runs
        # this is already the canonical [total_slots, value_dim] bf16 tensor;
        # on sharded runs ShardGroup.gather_weights concatenates shards across
        # ranks into [total_slots, value_dim].
        tensor = self.values if keep_vars else self.values.detach()
        destination[prefix + "values"] = tensor[1 : 1 + self.local_valid_rows]

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        local_metadata: dict[str, Any],
        strict: bool,
        missing_keys: list[str],
        unexpected_keys: list[str],
        error_msgs: list[str],
    ) -> None:
        del local_metadata, strict, unexpected_keys
        key = prefix + "values"
        if key not in state_dict:
            missing_keys.append(key)
            return
        incoming = state_dict.pop(key)
        expected_full = (self.total_slots, self.value_dim)
        expected_local = (self.local_valid_rows, self.value_dim)
        shape = tuple(incoming.shape)
        with torch.no_grad():
            if shape == expected_full:
                shard = incoming[self.shard_start : self.shard_end]
            elif shape == expected_local:
                shard = incoming
            else:
                error_msgs.append(
                    f"size mismatch for {key}: expected {expected_full} or "
                    f"{expected_local}, got {shape}"
                )
                return
            self.values.data.zero_()
            if self.local_valid_rows > 0:
                self.values.data[1 : 1 + self.local_valid_rows].copy_(
                    shard.to(device=self.values.device, dtype=torch.bfloat16)
                )

    @torch.no_grad()
    def zero_sparse_grad(self) -> None:
        self._pending_grads.clear()
        chunk_rows = 65_536
        if self._dense_grad_bf16 is not None and self._dense_grad_dirty:
            if self._dense_grad_touched is not None:
                touched = self._dense_grad_touched.nonzero(as_tuple=True)[0]
                n_touched = int(touched.numel())
                for start in range(0, n_touched, chunk_rows):
                    self._dense_grad_bf16[
                        touched[start : min(start + chunk_rows, n_touched)]
                    ] = 0
                self._dense_grad_touched.zero_()
            else:
                self._dense_grad_bf16.zero_()
            self._dense_grad_dirty = False
        if self._host_grad_fp16 is not None and self._host_grad_dirty:
            if self._host_grad_touched is not None:
                touched = self._host_grad_touched.nonzero(as_tuple=True)[0]
                n_touched = int(touched.numel())
                for start in range(0, n_touched, chunk_rows):
                    self._host_grad_fp16.index_fill_(
                        0,
                        touched[start : min(start + chunk_rows, n_touched)],
                        0.0,
                    )
                self._host_grad_touched.zero_()
            else:
                self._host_grad_fp16.zero_()
            self._host_grad_dirty = False
        self._host_grad_scale = 64.0
        self._host_finite_checked = False
        self._dense_grad_draws = 0
        self._saw_nonfinite_grad = False

    @torch.no_grad()
    def _fold_into_dense_bf16(self, u_ids: Tensor, grad_rows: Tensor) -> None:
        if not bool(torch.isfinite(grad_rows).all()):
            self._saw_nonfinite_grad = True
            return
        assert self._dense_grad_bf16 is not None
        dev = self._dense_grad_bf16.device
        if self._dense_grad_touched is None or self._dense_grad_touched.device != dev:
            self._dense_grad_touched = torch.zeros(
                (self.local_valid_rows,), dtype=torch.bool, device=dev
            )
        self._dense_grad_draws += 1
        self._dense_grad_dirty = True
        n_rows = int(u_ids.numel())
        chunk_rows = 32_768
        for start in range(0, n_rows, chunk_rows):
            end = min(start + chunk_rows, n_rows)
            slot_chunk = u_ids[start:end].to(device=dev, dtype=torch.int64) - 1
            g_chunk = grad_rows[start:end].to(device=dev, dtype=torch.float32)
            acc_fp32 = self._dense_grad_bf16[slot_chunk].float().add_(g_chunk)
            self._dense_grad_bf16[slot_chunk] = stochastic_round_bf16_indexed(
                acc_fp32,
                slot_chunk + self.shard_start,
                0,
                self.step_count,
                self._dense_grad_draws,
            )
            self._dense_grad_touched[slot_chunk] = True

    @torch.no_grad()
    def _flush_pending_to_host_fp16(self) -> None:
        if not self._pending_grads:
            return
        nonempty = [g for _, g in self._pending_grads if g.numel() > 0]
        if not nonempty:
            self._pending_grads.clear()
            return
        stats_dev = nonempty[0].device
        if all(g.device == stats_dev for g in nonempty):
            stats = (
                torch.stack(
                    [
                        torch.stack(
                            (
                                torch.isfinite(g).all().to(dtype=torch.float32),
                                g.abs().amax().to(dtype=torch.float32),
                            )
                        )
                        for g in nonempty
                    ]
                )
                .cpu()
                .tolist()
            )
        else:
            stats = [
                [
                    float(bool(torch.isfinite(g).all())),
                    float(g.abs().amax().item()),
                ]
                for g in nonempty
            ]
        max_abs = 0.0
        for finite_flag, entry_max in stats:
            if finite_flag < 0.5 or not math.isfinite(entry_max):
                self._saw_nonfinite_grad = True
                self._pending_grads.clear()
                return
            max_abs = max(max_abs, entry_max)
        self._grad_mode = "host"
        if self._host_grad_fp16 is None:
            self._host_grad_fp16 = torch.zeros(
                (self.local_valid_rows, self.value_dim),
                dtype=torch.float16,
                device="cpu",
            )
        if self._host_grad_touched is None:
            self._host_grad_touched = torch.zeros(
                (self.local_valid_rows,),
                dtype=torch.bool,
                device="cpu",
            )
        chunk_rows = 65_536
        while (
            max_abs * self._host_grad_scale > 8192.0 and self._host_grad_scale > 1e-30
        ):
            self._host_grad_scale *= 0.125
            if self._host_grad_dirty:
                touched = self._host_grad_touched.nonzero(as_tuple=True)[0]
                n_touched = int(touched.numel())
                for start in range(0, n_touched, chunk_rows):
                    idx = touched[start : min(start + chunk_rows, n_touched)]
                    self._host_grad_fp16.index_copy_(
                        0, idx, self._host_grad_fp16.index_select(0, idx).mul_(0.125)
                    )
        while self._pending_grads:
            u_ids, grad_rows = self._pending_grads.pop(0)
            n = u_ids.numel()
            for start in range(0, n, chunk_rows):
                end = min(start + chunk_rows, n)
                slot_cpu = (u_ids[start:end] - 1).to(device="cpu", dtype=torch.int64)
                grad_cpu = (
                    grad_rows[start:end]
                    .mul(self._host_grad_scale)
                    .to(dtype=torch.float16)
                    .to(device="cpu")
                )
                self._host_grad_fp16.index_add_(0, slot_cpu, grad_cpu)
                self._host_grad_touched[slot_cpu] = True
            del u_ids, grad_rows
        self._host_grad_dirty = True
        self._host_finite_checked = False

    @torch.no_grad()
    def record_sparse_grad(
        self, local_ids: Tensor, weights: Tensor, grad_out: Tensor
    ) -> None:
        """Coalesce and record active local row gradients for this microbatch."""
        if not self.sparse_trainable or self.local_valid_rows == 0:
            return
        num_tokens = grad_out.shape[0]
        if num_tokens == 0:
            return
        ids_2d = local_ids.reshape(num_tokens, -1)
        slots_per_tok = ids_2d.shape[1]
        recorded: tuple[Tensor, Tensor] | None = None
        if (
            _use_triton_pkm(grad_out.device)
            and slots_per_tok > 0
            and num_tokens * slots_per_tok <= 2_147_483_647
        ):
            flat_ids = (
                ids_2d.to(torch.int32)
                if self.local_valid_rows < 2_147_483_647
                else ids_2d
            ).reshape(-1)
            flat_w = weights.detach().float().contiguous().reshape(-1)
            g_2d = (
                grad_out.detach()
                .float()
                .contiguous()
                .reshape(num_tokens, self.value_dim)
            )
            sorted_ids, perm = torch.sort(flat_ids)
            unique_all, counts = torch.unique_consecutive(
                sorted_ids, return_counts=True
            )
            ends = counts.cumsum(0)
            starts = ends - counts
            skip = 1 if unique_all.numel() > 0 and int(unique_all[0].item()) == 0 else 0
            u_ids = unique_all[skip:].to(torch.int64)
            n_runs = u_ids.numel()
            if n_runs > 0:
                r_starts = starts[skip:].to(torch.int32).contiguous()
                r_ends = ends[skip:].to(torch.int32).contiguous()
                grad_rows = torch.empty(
                    (n_runs, self.value_dim),
                    dtype=torch.float32,
                    device=grad_out.device,
                )
                block_d = (
                    256
                    if self.value_dim >= 256
                    else max(16, triton.next_power_of_2(self.value_dim))
                )
                _segment_sum_grad_kernel[
                    (n_runs, triton.cdiv(self.value_dim, block_d))
                ](
                    perm.to(torch.int32).contiguous(),
                    flat_w,
                    g_2d,
                    r_starts,
                    r_ends,
                    grad_rows,
                    n_runs,
                    M=slots_per_tok,
                    D=self.value_dim,
                    BLOCK_D=block_d,
                )
                recorded = (u_ids, grad_rows)
        else:
            w_2d = weights.detach().float().reshape(num_tokens, -1)
            g_2d = grad_out.detach().float().reshape(num_tokens, self.value_dim)
            mask = ids_2d > 0
            if not bool(mask.any()):
                return
            tok_idx, slot_pos = mask.nonzero(as_tuple=True)
            valid_ids = ids_2d[tok_idx, slot_pos]
            valid_w = w_2d[tok_idx, slot_pos]
            contrib = g_2d[tok_idx] * valid_w.unsqueeze(-1)
            unique_ids, inverse = torch.unique(valid_ids, return_inverse=True)
            grad_rows = torch.zeros(
                (unique_ids.numel(), self.value_dim),
                dtype=torch.float32,
                device=valid_ids.device,
            )
            grad_rows.index_add_(0, inverse, contrib)
            nonfinite = ~torch.isfinite(grad_rows).all(dim=-1)
            nonzero = grad_rows.abs().sum(dim=-1) > 0
            keep = nonfinite | nonzero
            if bool(keep.any()):
                recorded = (unique_ids[keep], grad_rows[keep])

        if recorded is None:
            return
        if self._grad_mode == "device" and self._dense_grad_bf16 is not None:
            self._fold_into_dense_bf16(recorded[0], recorded[1])
            return
        self._pending_grads.append(recorded)
        if self._grad_mode == "host" or self._host_grad_dirty:
            self._flush_pending_to_host_fp16()
            return
        dense_threshold = max(65_536, self.local_valid_rows // 4)
        pending_nbytes = sum(
            (ids.numel() * ids.element_size()) + (g.numel() * g.element_size())
            for ids, g in self._pending_grads
        )
        if (
            len(self._pending_grads) >= 2
            and sum(ids.numel() for ids, _ in self._pending_grads) >= dense_threshold
        ) or pending_nbytes >= 1024 * 1024 * 1024:
            dev = self.values.device
            table_nbytes = self.local_valid_rows * self.value_dim * 2
            dense_nbytes = table_nbytes + self.local_valid_rows
            admit_device = dev.type == "cpu"
            staged_cpu: list[tuple[Tensor, Tensor]] | None = None
            if dev.type in {"xpu", "cuda"}:
                max_dev_pools = (
                    1 if (self.rank == 0 or table_nbytes >= 2 * (1024**3)) else 2
                )
                if len(_ACTIVE_DEVICE_GRAD_POOLS) < max_dev_pools:
                    backend_mod = getattr(torch, dev.type)
                    budget_bytes = _device_dense_grad_budget_bytes(dev)
                    alloc_now = int(backend_mod.memory_allocated(dev))
                    peak_fn = getattr(backend_mod, "max_memory_allocated", None)
                    max_alloc = int(peak_fn(dev)) if peak_fn is not None else alloc_now
                    peak_before_dense = max(alloc_now, max_alloc)
                    if peak_before_dense + dense_nbytes <= budget_bytes:
                        admit_device = True
                    elif (
                        max_alloc <= alloc_now
                        and alloc_now - pending_nbytes + dense_nbytes <= budget_bytes
                    ):
                        # Offload pending draws to CPU before allocating the dense
                        # device buffer so live device bytes never exceed budget.
                        staged_cpu = [
                            (ids.to(device="cpu"), g.to(device="cpu"))
                            for ids, g in self._pending_grads
                        ]
                        self._pending_grads.clear()
                        if (
                            int(backend_mod.memory_allocated(dev)) + dense_nbytes
                            <= budget_bytes
                        ):
                            admit_device = True
                        else:
                            self._pending_grads.extend(staged_cpu)
                            staged_cpu = None
            if admit_device:
                self._grad_mode = "device"
                if dev.type in {"xpu", "cuda"}:
                    backend_mod = getattr(torch, dev.type)
                    if int(backend_mod.memory_reserved(dev)) - int(
                        backend_mod.memory_allocated(dev)
                    ) >= 2 * (1024**3):
                        backend_mod.empty_cache()
                self._dense_grad_bf16 = torch.zeros(
                    (self.local_valid_rows, self.value_dim),
                    dtype=torch.bfloat16,
                    device=dev,
                )
                self._dense_grad_touched = torch.zeros(
                    (self.local_valid_rows,),
                    dtype=torch.bool,
                    device=dev,
                )
                if dev.type != "cpu":
                    _ACTIVE_DEVICE_GRAD_POOLS.add(self._pool_id)
                pending_source = (
                    staged_cpu if staged_cpu is not None else self._pending_grads
                )
                while pending_source:
                    p_ids, p_grads = pending_source.pop(0)
                    self._fold_into_dense_bf16(p_ids, p_grads)
                    del p_ids, p_grads
            else:
                self._grad_mode = "host"
                self._flush_pending_to_host_fp16()

    @torch.no_grad()
    def _coalesce_pending(self) -> tuple[Tensor, Tensor] | None:
        if not self._pending_grads:
            return None
        if len(self._pending_grads) == 1:
            return self._pending_grads[0]
        all_ids = torch.cat([ids for ids, _ in self._pending_grads], dim=0)
        all_grads = torch.cat([grads for _, grads in self._pending_grads], dim=0)
        unique_ids, inverse = torch.unique(all_ids, return_inverse=True)
        coalesced = torch.zeros(
            (unique_ids.numel(), self.value_dim),
            dtype=torch.float32,
            device=all_ids.device,
        )
        coalesced.index_add_(0, inverse, all_grads)
        return unique_ids, coalesced

    @torch.no_grad()
    def has_nonfinite_sparse_grad(self) -> bool:
        if self._saw_nonfinite_grad:
            return True
        chunk_rows = 65_536
        if self._dense_grad_bf16 is not None and self._dense_grad_dirty:
            if self._dense_grad_touched is not None:
                touched = self._dense_grad_touched.nonzero(as_tuple=True)[0]
                n_touched = int(touched.numel())
                for start in range(0, n_touched, chunk_rows):
                    idx = touched[start : min(start + chunk_rows, n_touched)]
                    if not bool(torch.isfinite(self._dense_grad_bf16[idx]).all()):
                        return True
            else:
                n = self._dense_grad_bf16.shape[0]
                for start in range(0, n, chunk_rows):
                    if not bool(
                        torch.isfinite(
                            self._dense_grad_bf16[start : min(start + chunk_rows, n)]
                        ).all()
                    ):
                        return True
        if (
            self._host_grad_fp16 is not None
            and self._host_grad_dirty
            and not self._host_finite_checked
        ):
            if self._host_grad_touched is not None:
                touched = self._host_grad_touched.nonzero(as_tuple=True)[0]
                n_touched = int(touched.numel())
                for start in range(0, n_touched, chunk_rows):
                    idx = touched[start : min(start + chunk_rows, n_touched)]
                    if not bool(
                        torch.isfinite(self._host_grad_fp16.index_select(0, idx)).all()
                    ):
                        self._saw_nonfinite_grad = True
                        return True
            else:
                n = self._host_grad_fp16.shape[0]
                for start in range(0, n, chunk_rows):
                    if not bool(
                        torch.isfinite(
                            self._host_grad_fp16[start : min(start + chunk_rows, n)]
                        ).all()
                    ):
                        self._saw_nonfinite_grad = True
                        return True
            self._host_finite_checked = True
        for _, grad_rows in self._pending_grads:
            if not bool(torch.isfinite(grad_rows).all()):
                return True
        return False

    @torch.no_grad()
    def step_sparse_adagrad(
        self, lr: float, update_index: int, seed: int, stream_id: int
    ) -> bool:
        """Apply row-wise Adagrad with deterministic bf16 SR to active local rows."""
        if not self.sparse_trainable:
            self._release_sparse_grad_buffers()
            return False
        if float(lr) * self.sparse_lr_multiplier == 0.0:
            self.zero_sparse_grad()
            return False
        self.step_count += 1
        effective_lr = float(lr) * self.sparse_lr_multiplier
        if self._pending_grads:
            if self._grad_mode == "host" or self._host_grad_dirty:
                self._flush_pending_to_host_fp16()
            elif self._grad_mode == "device" and self._dense_grad_bf16 is not None:
                while self._pending_grads:
                    p_ids, p_grads = self._pending_grads.pop(0)
                    self._fold_into_dense_bf16(p_ids, p_grads)
                    del p_ids, p_grads
        if self._saw_nonfinite_grad:
            self.zero_sparse_grad()
            return False

        if self._host_grad_dirty and self._host_grad_fp16 is not None:
            host_buf = self._host_grad_fp16
            touched_slots = (
                self._host_grad_touched.nonzero(as_tuple=True)[0]
                if self._host_grad_touched is not None
                else torch.arange(self.local_valid_rows, dtype=torch.int64)
            )
            n_touched = int(touched_slots.numel())
            if not self._host_finite_checked:
                check_chunk = 65_536
                for start in range(0, n_touched, check_chunk):
                    idx = touched_slots[start : min(start + check_chunk, n_touched)]
                    if not bool(torch.isfinite(host_buf.index_select(0, idx)).all()):
                        self._saw_nonfinite_grad = True
                        self.zero_sparse_grad()
                        return False
            inv_scale = 1.0 / self._host_grad_scale
            dev = self.values.device
            any_updated = False
            if n_touched and self._host_step_staging is None:
                self._host_step_staging = (
                    _host_sparse_staging(dev, self.local_valid_rows, self.value_dim)
                    or False
                )
            staging = self._host_step_staging
            chunk_rows = staging.rows if staging else _HOST_SPARSE_STEP_CHUNK_ROWS
            for start in range(0, n_touched, chunk_rows):
                end = min(start + chunk_rows, n_touched)
                slot_cpu = touched_slots[start:end]
                if staging:
                    staged = staging.transfer(host_buf, slot_cpu)
                    if staged is None:
                        continue
                    slot_ids, grad_fp16 = staged
                    grad_rows = grad_fp16.float()
                else:
                    gathered = _gather_host_sparse_chunk(host_buf, slot_cpu)
                    if gathered is None:
                        continue
                    slot_cpu, g_cpu = gathered
                    slot_ids = slot_cpu.to(device=dev, dtype=torch.int64)
                    grad_rows = g_cpu.to(device=dev, dtype=torch.float32)
                active_ids = slot_ids + 1
                grad_rows.mul_(inv_scale)
                row_mean_sq = grad_rows.pow(2).mean(dim=-1)
                self.row_sum_sq.index_add_(0, slot_ids, row_mean_sq)
                denom = (
                    self.row_sum_sq[slot_ids]
                    .sqrt()
                    .add_(self.adagrad_eps)
                    .unsqueeze(-1)
                )
                updated_fp32 = (
                    self.values.data[active_ids]
                    .float()
                    .addcdiv_(grad_rows, denom, value=-effective_lr)
                )
                self.values.data[active_ids] = stochastic_round_bf16_indexed(
                    updated_fp32,
                    slot_ids + self.shard_start,
                    seed,
                    update_index,
                    stream_id,
                )
                any_updated = True
            if self._host_grad_touched is not None:
                self._host_grad_touched.zero_()
            self._host_grad_dirty = False
            self.zero_sparse_grad()
            self.values.data[0].zero_()
            return any_updated

        if self._dense_grad_dirty and self._dense_grad_bf16 is not None:
            dense_buf = self._dense_grad_bf16
            touched_slots = (
                self._dense_grad_touched.nonzero(as_tuple=True)[0]
                if self._dense_grad_touched is not None
                else torch.arange(
                    self.local_valid_rows, device=dense_buf.device, dtype=torch.int64
                )
            )
            n_touched = int(touched_slots.numel())
            any_updated = False
            chunk_rows = 32_768
            for start in range(0, n_touched, chunk_rows):
                end = min(start + chunk_rows, n_touched)
                slot_chunk = touched_slots[start:end]
                g_chunk = dense_buf[slot_chunk]
                dense_buf[slot_chunk] = 0
                nz = g_chunk.abs().sum(dim=-1) > 0
                if not bool(nz.any()):
                    continue
                if not bool(nz.all()):
                    slot_chunk = slot_chunk[nz]
                    g_chunk = g_chunk[nz]
                active_ids = slot_chunk + 1
                grad_rows = g_chunk.float()
                row_mean_sq = grad_rows.pow(2).mean(dim=-1)
                self.row_sum_sq.index_add_(0, slot_chunk, row_mean_sq)
                denom = (
                    self.row_sum_sq[slot_chunk]
                    .sqrt()
                    .add_(self.adagrad_eps)
                    .unsqueeze(-1)
                )
                updated_fp32 = (
                    self.values.data[active_ids]
                    .float()
                    .addcdiv_(grad_rows, denom, value=-effective_lr)
                )
                self.values.data[active_ids] = stochastic_round_bf16_indexed(
                    updated_fp32,
                    slot_chunk + self.shard_start,
                    seed,
                    update_index,
                    stream_id,
                )
                any_updated = True
            if self._dense_grad_touched is not None:
                self._dense_grad_touched.zero_()
            self._dense_grad_dirty = False
            self.zero_sparse_grad()
            self.values.data[0].zero_()
            return any_updated

        coalesced = self._coalesce_pending()
        self.zero_sparse_grad()
        if coalesced is None:
            return False
        active_ids, grad_rows = coalesced
        if not bool(torch.isfinite(grad_rows).all()):
            return False
        nonzero = grad_rows.abs().sum(dim=-1) > 0
        if not bool(nonzero.any()):
            return False
        active_ids = active_ids[nonzero]
        grad_rows = grad_rows[nonzero]
        n_active = int(active_ids.numel())
        chunk_rows = 32_768
        for start in range(0, n_active, chunk_rows):
            end = min(start + chunk_rows, n_active)
            act_chunk = active_ids[start:end]
            slot_chunk = act_chunk - 1
            g_chunk = grad_rows[start:end]
            row_mean_sq = g_chunk.pow(2).mean(dim=-1)
            self.row_sum_sq.index_add_(0, slot_chunk, row_mean_sq)
            denom = (
                self.row_sum_sq[slot_chunk].sqrt().add_(self.adagrad_eps).unsqueeze(-1)
            )
            updated_fp32 = (
                self.values.data[act_chunk]
                .float()
                .addcdiv_(g_chunk, denom, value=-effective_lr)
            )
            self.values.data[act_chunk] = stochastic_round_bf16_indexed(
                updated_fp32,
                slot_chunk + self.shard_start,
                seed,
                update_index,
                stream_id,
            )
        self.values.data[0].zero_()
        return True

    def export_sparse_state(self) -> dict[str, Any]:
        return {
            "step": int(self.step_count),
            "row_sum_sq": self.row_sum_sq[: self.local_valid_rows]
            .detach()
            .to("cpu", copy=True)
            .contiguous(),
        }

    @torch.no_grad()
    def load_sparse_state(self, state: Mapping[str, Any]) -> None:
        step = state.get("step")
        if type(step) is not int or step < 0:
            raise ValueError("invalid UltraMemV2 sparse Adagrad step count")
        row_sum_sq = state.get("row_sum_sq")
        if (
            not isinstance(row_sum_sq, Tensor)
            or row_sum_sq.dtype != torch.float32
            or row_sum_sq.ndim != 1
        ):
            raise ValueError("invalid UltraMemV2 row_sum_sq tensor")
        if not bool(torch.isfinite(row_sum_sq).all()) or bool((row_sum_sq < 0).any()):
            raise ValueError("UltraMemV2 row_sum_sq must be finite and nonnegative")
        if row_sum_sq.shape[0] == self.total_slots:
            shard = row_sum_sq[self.shard_start : self.shard_end]
        elif row_sum_sq.shape[0] == self.local_valid_rows:
            shard = row_sum_sq
        else:
            raise ValueError(
                f"UltraMemV2 row_sum_sq length {row_sum_sq.shape[0]} does not match "
                f"total_slots={self.total_slots} or local_valid_rows={self.local_valid_rows}"
            )
        self.row_sum_sq.fill_(self.adagrad_init)
        if self.local_valid_rows > 0:
            self.row_sum_sq[: self.local_valid_rows].copy_(
                shard.to(device=self.row_sum_sq.device, dtype=torch.float32)
            )
        self.step_count = step
        self.zero_sparse_grad()


class UltraMemV2FFN(nn.Module):
    """Parallel SwiGLU + Gated Tucker-Core Product-Key Memory feed-forward block."""

    metric_namespace = "ultramem_v2"

    def __init__(
        self,
        hidden_dim: int,
        ffn_dim: int,
        rms_norm_eps: float,
        params: UltraMemV2Params,
        *,
        rank: int = 0,
        world_size: int = 1,
        shared_inputs: bool = False,
        num_loops: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.params = params
        self.num_heads = params.num_heads
        self.key_dim = params.key_dim
        self.num_subkeys = params.num_subkeys
        self.top_m = params.top_m
        self.top_k = params.top_k
        self.tucker_rank = params.tucker_rank
        self.value_dim = params.resolved_value_dim(hidden_dim)
        self.total_slots = params.total_slots
        self.shared_pool_group = params.shared_pool_group
        self.operator_mode = params.operator_mode
        self.operator_rank = params.operator_rank
        self.uses_abstain_gate = params.uses_abstain_gate
        self.num_loops = max(1, int(num_loops))
        if (
            self.operator_mode == "fast_weight"
            and self.value_dim < 4 * self.operator_rank
        ):
            raise ValueError(
                "ultramem_v2 fast_weight mode requires resolved value_dim >= 4 * operator_rank (operator_code_dim >= 2)"
            )

        # Dense SwiGLU branch (parameter names match klab.model.ffn.SwiGLU).
        self.gate = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.up = nn.Linear(hidden_dim, ffn_dim, bias=False)
        self.down = nn.Linear(ffn_dim, hidden_dim, bias=False)

        # Product-key query & Tucker-core router branch.
        self.query_proj = nn.Linear(
            hidden_dim, self.num_heads * 2 * self.key_dim, bias=False
        )
        self.q1_norm = RMSNorm(self.key_dim, eps=rms_norm_eps)
        self.q2_norm = RMSNorm(self.key_dim, eps=rms_norm_eps)
        self.keys1 = nn.Parameter(
            torch.empty(self.num_heads, self.num_subkeys, self.key_dim)
        )
        self.keys2 = nn.Parameter(
            torch.empty(self.num_heads, self.num_subkeys, self.key_dim)
        )
        self.tucker_u1 = nn.Parameter(
            torch.empty(self.num_heads, self.num_subkeys, self.tucker_rank)
        )
        self.tucker_u2 = nn.Parameter(
            torch.empty(self.num_heads, self.num_subkeys, self.tucker_rank)
        )
        self.tucker_core = nn.Parameter(
            torch.empty(self.num_heads, self.tucker_rank, self.tucker_rank)
        )
        scope = _SHARED_POOL_SCOPE.get()
        existing_pool = (
            scope.get(self.shared_pool_group)
            if scope is not None and self.shared_pool_group is not None
            else None
        )
        if existing_pool is not None:
            if (
                existing_pool.total_slots != self.total_slots
                or existing_pool.value_dim != self.value_dim
            ):
                raise ValueError(
                    f"ultramem_v2 shared_pool_group {self.shared_pool_group!r} "
                    "requires matching total_slots and value_dim across layers"
                )
            self.pool = existing_pool
        else:
            self.pool = UltraMemV2ValuePool(
                self.total_slots,
                self.value_dim,
                rank=rank,
                world_size=world_size,
                shared_inputs=shared_inputs,
                sparse_lr_multiplier=params.sparse_lr_multiplier,
                adagrad_eps=params.adagrad_eps,
                adagrad_init=params.adagrad_init,
            )
            if scope is not None and self.shared_pool_group is not None:
                scope[self.shared_pool_group] = self.pool
        q_dim = self.num_heads * 2 * self.key_dim
        if self.num_loops > 1:
            self.loop_query_offset: nn.Parameter | None = nn.Parameter(
                torch.zeros(self.num_loops, q_dim)
            )
        else:
            self.loop_query_offset = None

        if self.operator_mode == "fast_weight":
            self.operator_code_dim = params.resolved_operator_code_dim(hidden_dim)
            self.operator_inner_dim = params.resolved_operator_inner_dim(hidden_dim)
            self.mem_gate: nn.Linear | None = None
            self.val_expand: nn.Linear | None = None
            self.op_v_proj: nn.Linear | None = nn.Linear(
                hidden_dim, self.operator_inner_dim, bias=False
            )
            self.op_u_proj: nn.Linear | None = nn.Linear(
                self.operator_inner_dim, hidden_dim, bias=False
            )
            self.op_u_proj._klab_zero_init = True  # type: ignore[attr-defined]
        else:
            self.operator_code_dim = 0
            self.operator_inner_dim = 0
            self.mem_gate = nn.Linear(hidden_dim, hidden_dim, bias=False)
            self.val_expand = nn.Linear(self.value_dim, hidden_dim, bias=False)
            self.val_expand._klab_zero_init = True  # type: ignore[attr-defined]
            self.op_v_proj = None
            self.op_u_proj = None

        if self.uses_abstain_gate:
            self.abstain_proj: nn.Linear | None = nn.Linear(q_dim, 1, bias=False)
            self.abstain_proj._klab_zero_init = True  # type: ignore[attr-defined]
            self.abstain_bias: nn.Parameter | None = nn.Parameter(torch.zeros(1))
        else:
            self.abstain_proj = None
            self.abstain_bias = None

        self._zero_pkm_branch = False
        self.register_buffer(
            "_head_subkey_offsets",
            torch.arange(self.num_heads, dtype=torch.long).view(1, self.num_heads, 1)
            * self.num_subkeys,
            persistent=False,
        )
        self.register_buffer(
            "_metrics_sink",
            torch.zeros(1, dtype=torch.int8),
            persistent=False,
        )
        self._last_metrics: dict[str, Tensor] | None = None
        self._metrics_id = _register_metrics(self)
        self._klab_init()

    @torch.no_grad()
    def _klab_init(self) -> None:
        nn.init.normal_(self.keys1, mean=0.0, std=0.02)
        nn.init.normal_(self.keys2, mean=0.0, std=0.02)
        nn.init.normal_(self.tucker_u1, mean=0.0, std=0.02)
        nn.init.normal_(self.tucker_u2, mean=0.0, std=0.02)
        nn.init.normal_(self.tucker_core, mean=0.0, std=0.02)
        if self.val_expand is not None:
            nn.init.zeros_(self.val_expand.weight)
        if self.op_u_proj is not None:
            nn.init.zeros_(self.op_u_proj.weight)
        if self.abstain_proj is not None:
            nn.init.zeros_(self.abstain_proj.weight)
        if self.abstain_bias is not None:
            nn.init.zeros_(self.abstain_bias)
        if self.loop_query_offset is not None:
            nn.init.zeros_(self.loop_query_offset)
        self.pool.reset_parameters(seed=0)

    @torch.no_grad()
    def _record_metrics(
        self, topk_ids: Tensor, topk_probs: Tensor, gate_act: Tensor
    ) -> None:
        unique_slots = torch.unique(topk_ids.detach().reshape(-1)).numel()
        active_fraction = topk_probs.new_tensor(
            float(unique_slots) / float(self.total_slots), dtype=torch.float32
        )
        top1_share = topk_probs.detach().float()[..., 0].mean()
        probs = topk_probs.detach().float().clamp_min(1e-12)
        entropy = -(probs * probs.log()).sum(dim=-1).mean()
        gate_rms = gate_act.detach().float().square().mean().clamp_min(1e-12).sqrt()
        expand_w = (
            self.op_u_proj.weight
            if self.op_u_proj is not None
            else (self.val_expand.weight if self.val_expand is not None else self.keys1)
        )
        val_expand_rms = expand_w.detach().float().square().mean().sqrt()
        self._last_metrics = {
            "active_row_fraction": active_fraction,
            "top1_slot_share": top1_share,
            "key_entropy": entropy,
            "gate_rms": gate_rms,
            "val_expand_rms": val_expand_rms,
        }
        observer = getattr(self.pool, "_slot_observer", None)
        all_ids = getattr(self.pool, "_last_all_ids", None)
        self.pool._last_all_ids = None  # type: ignore[attr-defined]
        if self.training and callable(observer):
            observer(all_ids if isinstance(all_ids, Tensor) else topk_ids)

    def normalize_fast_weight_codes(self, codes: Tensor) -> Tensor:
        """Unit-RMS normalize retrieved ``(u_codes, v_codes)`` along ``c_dim >= 2``.

        Averaging ``num_heads * top_k`` independent ``N(0, 0.02)`` rows shrinks
        ``pkm_out`` RMS to ``0.02 / sqrt(num_heads * top_k)``; parameter-free
        unit-RMS normalization keeps the bilinear ``v_codes * u_codes`` contraction
        and opening ``op_u_proj`` / ``g_abstain`` gradients ``O(1)`` while
        ``op_u_proj = 0`` preserves exact Gate-Zero output at step 0.
        """
        # Compute via fused rms_norm in fp32 with 1e-12 floor because retrieved code
        # variance starts around (0.02 / sqrt(H * top_k))^2 ~ 6e-6..1.2e-5.
        return functional.rms_norm(codes.float(), (codes.shape[-1],), eps=1e-12).to(
            dtype=codes.dtype
        )

    def metric_tensors(self) -> dict[str, Tensor]:
        return {} if self._last_metrics is None else dict(self._last_metrics)

    def _compute_forward(
        self,
        x: Tensor,
        *,
        loop_index: int = 0,
        trunk_valve_scale: Tensor | None = None,
        mem_valve_scale: Tensor | None = None,
        abstain_structural_weight: Tensor | None = None,
        abstain_reg_weight: float = 0.0,
        valid_target_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        from klab.model.darkmatter import apply_gradient_valve

        bsz, seq_len, hidden = x.shape
        n_tokens = bsz * seq_len
        x_flat = x.reshape(n_tokens, hidden)

        q_raw = self.query_proj(x_flat)
        if self.loop_query_offset is not None:
            idx = min(max(0, int(loop_index)), self.num_loops - 1)
            q_raw = q_raw + self.loop_query_offset[idx].to(dtype=q_raw.dtype)
        q = q_raw.view(n_tokens, self.num_heads, 2, self.key_dim)
        q1 = self.q1_norm(q[:, :, 0, :])
        q2 = self.q2_norm(q[:, :, 1, :])

        scale = self.key_dim**-0.5
        k1 = self.keys1 if self.keys1.dtype == q1.dtype else self.keys1.to(q1.dtype)
        k2 = self.keys2 if self.keys2.dtype == q2.dtype else self.keys2.to(q2.dtype)
        s1 = torch.bmm(q1.transpose(0, 1), k1.transpose(1, 2)).transpose(0, 1) * scale
        s2 = torch.bmm(q2.transpose(0, 1), k2.transpose(1, 2)).transpose(0, 1) * scale

        top_s1, top_i1 = _router_topk_op(s1.float(), self.top_m)
        top_s2, top_i2 = _router_topk_op(s2.float(), self.top_m)

        flat_i1 = top_i1 + self._head_subkey_offsets
        flat_i2 = top_i2 + self._head_subkey_offsets
        u1 = functional.embedding(
            flat_i1,
            self.tucker_u1.reshape(self.num_heads * self.num_subkeys, self.tucker_rank),
        ).float()
        u2 = functional.embedding(
            flat_i2,
            self.tucker_u2.reshape(self.num_heads * self.num_subkeys, self.tucker_rank),
        ).float()
        tucker_delta = torch.matmul(
            torch.matmul(u1, self.tucker_core.float().unsqueeze(0)),
            u2.transpose(-1, -2),
        )

        cand_scores = (
            top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2) + tucker_delta
        ).reshape(n_tokens, self.num_heads, self.top_m * self.top_m)
        cand_ids = (
            top_i1.unsqueeze(-1) * self.num_subkeys + top_i2.unsqueeze(-2)
        ).reshape(n_tokens, self.num_heads, self.top_m * self.top_m)

        topk_scores, topk_pos = _router_topk_op(cand_scores, self.top_k)
        topk_ids = torch.gather(cand_ids, dim=-1, index=topk_pos)
        topk_probs = torch.softmax(topk_scores, dim=-1)
        weights = topk_probs * (1.0 / self.num_heads)

        pkm_flat = _ultramem_lookup_op(
            topk_ids, weights, self.pool.values, self.pool._pool_id
        )
        pkm_out = pkm_flat.view(bsz, seq_len, self.value_dim).to(x.dtype)

        g_abstain: Tensor | None = None
        if self.abstain_proj is not None and self.abstain_bias is not None:
            g_abstain = torch.sigmoid(
                self.abstain_proj(q_raw).view(bsz, seq_len, 1)
                + self.abstain_bias.to(dtype=x.dtype)
            )

        if self.operator_mode == "fast_weight":
            assert self.op_v_proj is not None and self.op_u_proj is not None
            assert g_abstain is not None
            r = self.operator_rank
            c_dim = self.operator_code_dim
            inner = self.operator_inner_dim
            codes = self.normalize_fast_weight_codes(
                pkm_out[..., : 2 * inner].view(bsz, seq_len, 2, r, c_dim)
            )
            u_codes = codes[:, :, 0]
            v_codes = codes[:, :, 1]
            # Strict associative contraction: (B, S, D) -> (B, S, r) -> (B, S, D)
            h_v = self.op_v_proj(x).view(bsz, seq_len, r, c_dim)
            latent_r = (h_v * v_codes).sum(dim=-1) * (c_dim**-0.5)
            mod_u = (latent_r.unsqueeze(-1) * u_codes).reshape(bsz, seq_len, inner)
            mem_delta = g_abstain * self.op_u_proj(mod_u)
            gate_for_metrics = g_abstain
        else:
            assert self.mem_gate is not None and self.val_expand is not None
            gate_act = functional.silu(self.mem_gate(x))
            mem_delta = gate_act * self.val_expand(pkm_out)
            if g_abstain is not None:
                mem_delta = g_abstain * mem_delta
            gate_for_metrics = g_abstain if g_abstain is not None else gate_act

        _ultramem_record_metrics_op(
            topk_ids, topk_probs, gate_for_metrics, self._metrics_sink, self._metrics_id
        )

        swiglu_out = self.down(functional.silu(self.gate(x)) * self.up(x))
        if self._zero_pkm_branch:
            mem_delta = torch.zeros_like(swiglu_out)

        swiglu_routed = apply_gradient_valve(swiglu_out, trunk_valve_scale)
        mem_routed = apply_gradient_valve(mem_delta, mem_valve_scale)

        aux_loss: Tensor | None = None
        if (
            g_abstain is not None
            and abstain_structural_weight is not None
            and abstain_reg_weight > 0.0
        ):
            sq_gate = abstain_structural_weight.float() * g_abstain.float().square()
            if valid_target_mask is not None:
                mask3 = valid_target_mask.unsqueeze(-1).float()
                denom = mask3.sum().clamp_min(1.0)
                reg = (sq_gate * mask3).sum() / denom
            else:
                reg = sq_gate.mean()
            aux_loss = (reg * float(abstain_reg_weight)).to(dtype=x.dtype)

        return swiglu_routed + mem_routed, aux_loss

    def forward(
        self,
        x: Tensor,
        *,
        loop_index: int = 0,
        trunk_valve_scale: Tensor | None = None,
        mem_valve_scale: Tensor | None = None,
        abstain_structural_weight: Tensor | None = None,
        abstain_reg_weight: float = 0.0,
        valid_target_mask: Tensor | None = None,
        return_aux: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor | None]:
        out, aux = self._compute_forward(
            x,
            loop_index=loop_index,
            trunk_valve_scale=trunk_valve_scale,
            mem_valve_scale=mem_valve_scale,
            abstain_structural_weight=abstain_structural_weight,
            abstain_reg_weight=abstain_reg_weight,
            valid_target_mask=valid_target_mask,
        )
        return (out, aux) if return_aux else out


def is_sparse_row_adagrad_parameter(parameter: nn.Parameter) -> bool:
    """Whether ``parameter`` is updated via UltraMemV2 sparse row-wise Adagrad."""
    return bool(getattr(parameter, "_klab_sparse_row_adagrad", False))


def sparse_row_adagrad_pools(
    model: nn.Module,
) -> list[tuple[str, UltraMemV2ValuePool]]:
    """Return unique canonical ``(param_name, pool)`` pairs in module order."""
    pools: list[tuple[str, UltraMemV2ValuePool]] = []
    seen: set[int] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, UltraMemV2ValuePool) and id(module) not in seen:
            seen.add(id(module))
            param_name = f"{module_name}.values" if module_name else "values"
            pools.append((param_name, module))
    return pools


def bind_shared_ultramem_pools(model: nn.Module) -> None:
    """Share ``UltraMemV2ValuePool`` instances across layers in the same group."""
    groups: dict[str, UltraMemV2ValuePool] = {}
    for module in model.modules():
        if not isinstance(module, UltraMemV2FFN):
            continue
        group = module.shared_pool_group
        if group is None:
            continue
        existing = groups.get(group)
        if existing is None:
            groups[group] = module.pool
        else:
            if (
                existing.total_slots != module.pool.total_slots
                or existing.value_dim != module.pool.value_dim
            ):
                raise ValueError(
                    f"ultramem_v2 shared_pool_group {group!r} requires matching "
                    f"total_slots and value_dim across layers"
                )
            module.pool = existing


def zero_sparse_row_adagrad(model: nn.Module) -> None:
    from klab.model.engram_nvme import (
        sparse_device_engram_tables,
        tiered_nvme_store_of,
    )

    for _, pool in sparse_row_adagrad_pools(model):
        pool.zero_sparse_grad()
    for _, table in sparse_device_engram_tables(model):
        table.zero_sparse_grad()
    store = tiered_nvme_store_of(model)
    if store is not None:
        store.zero_sparse_grad()


def has_nonfinite_sparse_grads(model: nn.Module) -> bool:
    from klab.model.engram_nvme import (
        sparse_device_engram_tables,
        tiered_nvme_store_of,
    )

    if any(
        pool.has_nonfinite_sparse_grad() for _, pool in sparse_row_adagrad_pools(model)
    ):
        return True
    if any(
        table.has_nonfinite_sparse_grad()
        for _, table in sparse_device_engram_tables(model)
    ):
        return True
    store = tiered_nvme_store_of(model)
    return store is not None and store.has_nonfinite_sparse_grad()


def step_sparse_row_adagrad(
    model: nn.Module,
    lr: float,
    update_index: int,
    seed: int,
    *,
    distributed: bool = False,
) -> tuple[str, ...]:
    """Step all unique sparse row-wise Adagrad pools, Engram tables, and NVMe stores."""
    from klab.model.engram_nvme import (
        sparse_device_engram_tables,
        tiered_nvme_store_of,
    )

    updated: list[str] = []
    stream_id = 0
    for name, pool in sparse_row_adagrad_pools(model):
        if pool.step_sparse_adagrad(lr, update_index, seed, stream_id):
            updated.append(name)
        stream_id += 1
    for name, table in sparse_device_engram_tables(model):
        if table.step_sparse_adagrad(
            lr, update_index, seed, stream_id, distributed=distributed
        ):
            updated.append(name)
        stream_id += 1
    store = tiered_nvme_store_of(model)
    if store is not None and store.step_sparse_adagrad(lr, update_index, seed) > 0:
        updated.append("memory.tiered_nvme")
    return tuple(updated)


def export_sparse_adagrad_state(model: nn.Module) -> dict[str, dict[str, Any]]:
    """Export canonical sparse Adagrad state keyed by parameter name."""
    from klab.model.engram_nvme import sparse_device_engram_tables

    state = {
        name: pool.export_sparse_state()
        for name, pool in sparse_row_adagrad_pools(model)
    }
    for name, table in sparse_device_engram_tables(model):
        state[name] = table.export_sparse_state()
    return state


def load_sparse_adagrad_state(
    model: nn.Module, state: Mapping[str, Mapping[str, Any]]
) -> None:
    """Restore sparse Adagrad state by canonical parameter name."""
    from klab.model.engram_nvme import sparse_device_engram_tables

    targets: dict[str, Any] = dict(sparse_row_adagrad_pools(model))
    targets.update(dict(sparse_device_engram_tables(model)))
    if set(state) != set(targets):
        raise ValueError(
            "saved sparse Adagrad pool names differ from the live model: "
            f"saved={sorted(state)}, live={sorted(targets)}"
        )
    for name, target in targets.items():
        target.load_sparse_state(state[name])
