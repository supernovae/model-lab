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
from typing import Any

import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional

from klab.model.moe import diagnostic_writes_enabled
from klab.model.norm import RMSNorm
from klab.ultramem_v2 import UltraMemV2Params

_POOL_REGISTRY: dict[int, weakref.ReferenceType[UltraMemV2ValuePool]] = {}
_METRICS_REGISTRY: dict[int, weakref.ReferenceType[UltraMemV2FFN]] = {}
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


def _register_pool(pool: UltraMemV2ValuePool) -> int:
    global _NEXT_HANDLE
    handle = _NEXT_HANDLE
    _NEXT_HANDLE += 1
    _POOL_REGISTRY[handle] = weakref.ref(
        pool, lambda _ref, key=handle: _POOL_REGISTRY.pop(key, None)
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
) -> Tensor:
    """Round FP32 ``[U, D_v]`` rows to bf16 using per-global-row deterministic SR."""
    cols = torch.arange(value.shape[-1], device=value.device, dtype=torch.int64)
    noise = _hash_u16(global_ids, cols, seed, step, stream_id)
    bits = value.contiguous().view(torch.int32)
    rounded = (bits + noise) & -(1 << 16)
    return rounded.view(torch.float32).to(torch.bfloat16)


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
        gathered = functional.embedding(local_ids, values)
        return (gathered.float() * weights.float().unsqueeze(-1)).sum(dim=(1, 2))

    if pool.shared_inputs:
        in_shard = (topk_ids >= shard_start) & (topk_ids < shard_end)
        local_ids = torch.where(in_shard, topk_ids - shard_start + 1, zero)
        gathered = functional.embedding(local_ids, values)
        local_out = (gathered.float() * weights.float().unsqueeze(-1)).sum(dim=(1, 2))
        out = local_out.contiguous()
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
    partial_out = torch.empty(
        (world, n_tokens, value_dim), dtype=torch.float32, device=values.device
    )
    chunk_tokens = 1024
    for src_rank in range(world):
        for t_start in range(0, n_tokens, chunk_tokens):
            t_end = min(t_start + chunk_tokens, n_tokens)
            gathered_chunk = functional.embedding(
                local_ids[src_rank, t_start:t_end], values
            )
            partial_out[src_rank, t_start:t_end].copy_(
                (
                    gathered_chunk.float()
                    * all_weights[src_rank, t_start:t_end].unsqueeze(-1)
                ).sum(dim=(1, 2))
            )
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
        gathered = functional.embedding(local_ids, values)
        grad_weights = (gathered.float() * grad_out_f.unsqueeze(1).unsqueeze(2)).sum(
            dim=-1
        )
        pool.record_sparse_grad(local_ids, weights, grad_out_f)
        return grad_weights.to(weights.dtype)

    if pool.shared_inputs:
        in_shard = (topk_ids >= shard_start) & (topk_ids < shard_end)
        local_ids = torch.where(in_shard, topk_ids - shard_start + 1, zero)
        gathered = functional.embedding(local_ids, values)
        grad_weights_local = (
            (gathered.float() * grad_out_f.unsqueeze(1).unsqueeze(2))
            .sum(dim=-1)
            .contiguous()
        )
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
    partial_gw = torch.empty(
        (world, n_tokens, num_heads, top_k),
        dtype=torch.float32,
        device=values.device,
    )
    chunk_tokens = 1024
    for src_rank in range(world):
        for t_start in range(0, n_tokens, chunk_tokens):
            t_end = min(t_start + chunk_tokens, n_tokens)
            gathered_chunk = functional.embedding(
                local_ids[src_rank, t_start:t_end], values
            )
            partial_gw[src_rank, t_start:t_end].copy_(
                (
                    gathered_chunk.float()
                    * all_grad_out[src_rank, t_start:t_end].unsqueeze(1).unsqueeze(2)
                ).sum(dim=-1)
            )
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
        self._pool_id = _register_pool(self)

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
        self._pending_grads.clear()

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

    def zero_sparse_grad(self) -> None:
        self._pending_grads.clear()

    @torch.no_grad()
    def record_sparse_grad(
        self, local_ids: Tensor, weights: Tensor, grad_out: Tensor
    ) -> None:
        """Coalesce and record active local row gradients for this microbatch."""
        if not self.sparse_trainable or self.local_valid_rows == 0:
            return
        num_tokens = grad_out.shape[0]
        ids_2d = local_ids.reshape(num_tokens, -1)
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
            self._pending_grads.append((unique_ids[keep], grad_rows[keep]))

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
        for _, grad_rows in self._pending_grads:
            if not bool(torch.isfinite(grad_rows).all()):
                return True
        return False

    @torch.no_grad()
    def step_sparse_adagrad(
        self, lr: float, update_index: int, seed: int, stream_id: int
    ) -> bool:
        """Apply row-wise Adagrad with deterministic bf16 SR to active local rows."""
        if not self.sparse_trainable or float(lr) * self.sparse_lr_multiplier == 0.0:
            self._pending_grads.clear()
            return False
        self.step_count += 1
        coalesced = self._coalesce_pending()
        self._pending_grads.clear()
        if coalesced is None:
            return False
        active_ids, grad_rows = coalesced
        nonzero = grad_rows.abs().sum(dim=-1) > 0
        if not bool(nonzero.any()):
            return False
        active_ids = active_ids[nonzero]
        grad_rows = grad_rows[nonzero]
        slot_ids = active_ids - 1
        row_mean_sq = grad_rows.pow(2).mean(dim=-1)
        self.row_sum_sq.index_add_(0, slot_ids, row_mean_sq)
        denom = self.row_sum_sq[slot_ids].sqrt().add_(self.adagrad_eps).unsqueeze(-1)
        effective_lr = float(lr) * self.sparse_lr_multiplier
        updated_fp32 = (
            self.values.data[active_ids]
            .float()
            .addcdiv_(grad_rows, denom, value=-effective_lr)
        )
        global_ids = slot_ids + self.shard_start
        rounded = stochastic_round_bf16_indexed(
            updated_fp32, global_ids, seed, update_index, stream_id
        )
        self.values.data[active_ids] = rounded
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
        self._pending_grads.clear()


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
        self.mem_gate = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.val_expand = nn.Linear(self.value_dim, hidden_dim, bias=False)
        self.val_expand._klab_zero_init = True  # type: ignore[attr-defined]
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
        nn.init.zeros_(self.val_expand.weight)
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
        val_expand_rms = self.val_expand.weight.detach().float().square().mean().sqrt()
        self._last_metrics = {
            "active_row_fraction": active_fraction,
            "top1_slot_share": top1_share,
            "key_entropy": entropy,
            "gate_rms": gate_rms,
            "val_expand_rms": val_expand_rms,
        }

    def metric_tensors(self) -> dict[str, Tensor]:
        return {} if self._last_metrics is None else dict(self._last_metrics)

    def forward(self, x: Tensor) -> Tensor:
        bsz, seq_len, hidden = x.shape
        n_tokens = bsz * seq_len
        x_flat = x.reshape(n_tokens, hidden)

        q = self.query_proj(x_flat).view(n_tokens, self.num_heads, 2, self.key_dim)
        q1 = self.q1_norm(q[:, :, 0, :])
        q2 = self.q2_norm(q[:, :, 1, :])

        scale = self.key_dim**-0.5
        k1 = self.keys1 if self.keys1.dtype == q1.dtype else self.keys1.to(q1.dtype)
        k2 = self.keys2 if self.keys2.dtype == q2.dtype else self.keys2.to(q2.dtype)
        s1 = torch.bmm(q1.transpose(0, 1), k1.transpose(1, 2)).transpose(0, 1) * scale
        s2 = torch.bmm(q2.transpose(0, 1), k2.transpose(1, 2)).transpose(0, 1) * scale

        top_s1, top_i1 = torch.topk(s1.float(), k=self.top_m, dim=-1)
        top_s2, top_i2 = torch.topk(s2.float(), k=self.top_m, dim=-1)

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

        topk_scores, topk_pos = torch.topk(cand_scores, k=self.top_k, dim=-1)
        topk_ids = torch.gather(cand_ids, dim=-1, index=topk_pos)
        topk_probs = torch.softmax(topk_scores, dim=-1)
        weights = topk_probs * (1.0 / self.num_heads)

        pkm_flat = _ultramem_lookup_op(
            topk_ids, weights, self.pool.values, self.pool._pool_id
        )
        pkm_out = pkm_flat.view(bsz, seq_len, self.value_dim).to(x.dtype)
        gate_act = functional.silu(self.mem_gate(x))
        _ultramem_record_metrics_op(
            topk_ids, topk_probs, gate_act, self._metrics_sink, self._metrics_id
        )

        swiglu_out = self.down(functional.silu(self.gate(x)) * self.up(x))
        return swiglu_out + gate_act * self.val_expand(pkm_out)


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
