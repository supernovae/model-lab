"""Sharded data parallelism over real collectives: ZeRO-1, ZeRO-2 and FSDP.

The devices of ``runtime.device_index`` and ``runtime.secondary_device_indices``
form one :mod:`torch.distributed` group, one process per device (the primary's
is the trainer's own, rank 0; :mod:`klab.engines.multi_device` starts the rest).
Parameters are wrapped with FSDP2 (``fully_shard``), one group per transformer
block plus one for everything else; the three modes are settings of it:

``zero1``
    Optimizer state is sharded. Parameters stay gathered through the update and
    gradients accumulate whole, so one reduce-scatter per update.
``zero2``
    Gradients are also sharded: each microbatch's are reduce-scattered into
    the shard right after its backward.
``fsdp``
    Parameters are also sharded: each block is gathered for its forward and
    again for its backward, then released.

Every mode sums gradients (divide factor 1 with a plain SUM reduction): the loss is
already normalized by the update's target count, so the result equals one
device's, up to summation order. Gradient clipping and the finite checks see the
whole gradient. Checkpoints hold the consolidated, unsharded tensors in the
layout of a single-device run, so a run resumes on any device count and mode.

All ranks must run every collective in the same order, so the primary sends each
worker a command and runs the same operation itself (:meth:`ShardGroup.run`).
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable
from datetime import timedelta
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FSDPModule, fully_shard
from torch.distributed.tensor import DTensor, Shard

from klab.config.models import RunConfig
from klab.engines.base import (
    EngineNonFiniteError,
    EvaluationResult,
    Microbatch,
)
from klab.engines.multi_device import (
    ReplicaProcess,
    SecondaryReplica,
    build_replica,
    execute_replica_microbatches,
    merge_replica_outputs,
    report_failure,
    spawn_replica_process,
    stop_replica_processes,
    to_host,
)
from klab.memory import SpillLimits, translate_torch_allocation_error
from klab.model.engram_nvme import (
    EngramLookaheadPrefetcher,
    PortPrefetchBundle,
    sparse_device_engram_tables,
    tiered_nvme_store_of,
)
from klab.model.transformer import DenseLM
from klab.model.ultramem_v2 import (
    has_nonfinite_sparse_grads,
    is_sparse_row_adagrad_parameter,
    sparse_row_adagrad_pools,
    zero_sparse_row_adagrad,
)
from klab.runtime import release_cached_memory, synchronize, torch_device_for
from klab.training.optimizer import build_optimizer, set_optimizer_learning_rate

PROCESS_GROUP_BACKEND = {
    "cpu": "gloo",
    "xpu": "xccl",
    "cuda": "nccl",
    "rocm": "nccl",
}
# A rank that dies or stalls leaves the others inside a collective; this bounds it.
_GROUP_TIMEOUT = timedelta(minutes=20)
_RENDEZVOUS_HOST = "127.0.0.1"
# Seconds a worker may take to build its model and report ready.
_READY_SECONDS = 1800.0


def _route_through_call(module: torch.nn.Module) -> None:
    """Make ``module(...)`` the way ``forward_with_aux`` runs.

    FSDP gathers and releases parameters in hooks on ``forward``; the model and
    its blocks are run through ``forward_with_aux``, so the hooks would never
    fire. Inside a sharded run the module's forward *is* ``forward_with_aux``.
    """
    module.forward = module.forward_with_aux
    module.forward_with_aux = module.__call__


def shard_model(model: DenseLM, mode: str) -> DenseLM:
    """Wrap ``model`` in place for ``mode`` (``zero1``, ``zero2`` or ``fsdp``)."""
    gather_per_use = mode == "fsdp"
    sparse_params = {
        parameter
        for parameter in model.parameters()
        if is_sparse_row_adagrad_parameter(parameter)
    }
    for block in model.blocks:
        block_ignored = (
            {p for p in block.parameters() if p in sparse_params}
            if sparse_params
            else None
        )
        fully_shard(
            block,
            reshard_after_forward=gather_per_use,
            ignored_params=block_ignored or None,
        )
        _route_through_call(block)
    # Token memory (Engram tables) is gathered and released like a block; the
    # embedding, norm and output head, which the loss reads after the forward,
    # are gathered once and held through backward.
    for memory in (model.memory, *model.extra_memories.values()):
        if memory is not None:
            mem_ignored = (
                {p for p in memory.parameters() if p in sparse_params}
                if sparse_params
                else None
            )
            fully_shard(
                memory,
                reshard_after_forward=gather_per_use,
                ignored_params=mem_ignored or None,
            )
    if model.mtp is not None:
        fully_shard(
            model.mtp,
            reshard_after_forward=gather_per_use,
        )
    fully_shard(
        model,
        reshard_after_forward=False,
        ignored_params=sparse_params or None,
    )
    _route_through_call(model)
    for module in model.modules():
        if isinstance(module, FSDPModule):
            module.set_gradient_divide_factor(1.0)
            module.set_force_sum_reduction_for_comms(True)
            module.set_reshard_after_backward(gather_per_use)
    return model


def _full(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


_INTEGER_OF_WIDTH = {1: torch.int8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
_CHECKSUM_MASK = 2**64 - 1


def _checksum(tensor: torch.Tensor, offset: int = 0) -> int:
    """Position-weighted sum of a tensor's raw bits, modulo 2**64.

    Element ``i`` (in row-major order, counted from ``offset``) contributes its bits as
    an integer times ``offset + i + 1``. That is additive over shards cut along the
    first dimension when each is given its own offset, so the ranks' checksums add up
    to the whole tensor's without any rank seeing another's data, and it changes if
    shards are swapped, shifted or reordered, not only if bits are lost. Bits, not
    values: a NaN counts as itself.
    """
    if not tensor.numel():
        return 0
    width = _INTEGER_OF_WIDTH[tensor.element_size()]
    raw = tensor.contiguous().view(width).to(torch.int64).flatten()
    weights = torch.arange(
        offset + 1, offset + 1 + raw.numel(), dtype=torch.int64, device=raw.device
    )
    return int((raw * weights).sum().item()) & _CHECKSUM_MASK


def _shard_slices(
    value: torch.Tensor, parameter: Any, world_size: int
) -> list[torch.Tensor] | None:
    """``value`` cut into one slice per rank, or ``None`` if it is not sharded that way.

    A parameter sharded along its first dimension holds contiguous rows in rank order
    (``torch.chunk``, with empty slices when there are fewer rows than ranks). Each rank
    checks the slice it is handed against its own shard's shape, so a layout this does
    not match is refused instead of restored wrongly.
    """
    if (
        not isinstance(parameter, DTensor)
        or tuple(value.shape) != tuple(parameter.shape)
        or not value.ndim
        or [p for p in parameter.placements if isinstance(p, Shard)] != [Shard(0)]
    ):
        return None
    slices = list(torch.chunk(value, world_size, dim=0))
    slices += [value[:0]] * (world_size - len(slices))
    return slices


def _pack_tensor(tensor: torch.Tensor) -> tuple[np.ndarray, str]:
    """Serialize a CPU tensor as contiguous NumPy bytes (bfloat16 via uint16)."""
    host = tensor.detach().cpu().contiguous()
    if host.dtype == torch.bfloat16:
        return host.view(torch.uint16).numpy(), "bfloat16"
    return host.numpy(), str(host.dtype).removeprefix("torch.")


def _unpack_tensor(value: Any) -> Any:
    """Inverse of :func:`_pack_tensor`; also accepts plain NumPy arrays."""
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], np.ndarray)
        and isinstance(value[1], str)
    ):
        array, dtype_name = value
        ready = (
            array
            if (array.flags.c_contiguous and array.flags.writeable)
            else array.copy()
        )
        tensor = torch.from_numpy(ready)
        if dtype_name == "bfloat16":
            return tensor.view(torch.bfloat16)
        dtype = getattr(torch, dtype_name)
        return tensor.to(dtype)
    if isinstance(value, np.ndarray):
        ready = (
            value
            if (value.flags.c_contiguous and value.flags.writeable)
            else value.copy()
        )
        return torch.from_numpy(ready)
    return value


def _pack_prefetch_bundles(
    bundles_list: list[dict[str, PortPrefetchBundle]],
) -> list[dict[str, dict[str, Any]]]:
    packed: list[dict[str, dict[str, Any]]] = []
    for bundles in bundles_list:
        entry: dict[str, dict[str, Any]] = {}
        for port_key, bundle in bundles.items():
            entry[port_key] = {
                "unique_global_ids": _pack_tensor(bundle.unique_global_ids),
                "inverse_maps": _pack_tensor(bundle.inverse_maps),
                "unique_vectors": _pack_tensor(bundle.unique_vectors),
                "addresses": [_pack_tensor(a) for a in bundle.addresses],
            }
        packed.append(entry)
    return packed


def _unpack_prefetch_bundles(
    packed_list: list[dict[str, dict[str, Any]]] | None,
) -> list[dict[str, PortPrefetchBundle]] | None:
    if packed_list is None:
        return None
    unpacked: list[dict[str, PortPrefetchBundle]] = []
    for item in packed_list:
        bundles: dict[str, PortPrefetchBundle] = {}
        for port_key, data in item.items():
            bundles[port_key] = PortPrefetchBundle(
                port_key=port_key,
                unique_global_ids=_unpack_tensor(data["unique_global_ids"]),
                inverse_maps=_unpack_tensor(data["inverse_maps"]),
                unique_vectors=_unpack_tensor(data["unique_vectors"]),
                addresses=tuple(_unpack_tensor(a) for a in data["addresses"]),
            )
        unpacked.append(bundles)
    return unpacked


def _bind_worker_tiered_grad_sink(
    model: DenseLM, sink: list[tuple[torch.Tensor, torch.Tensor]]
) -> None:
    from klab.model.memory import TokenNgramMemory

    def _record(gids: torch.Tensor, grad: torch.Tensor) -> None:
        sink.append(
            (
                gids.detach().to("cpu", dtype=torch.int64),
                grad.detach().to("cpu", dtype=torch.float32),
            )
        )

    for module in (model.memory, *model.extra_memories.values()):
        if isinstance(module, TokenNgramMemory) and module.tiered_nvme:
            module._tiered_grad_sink = _record


def _clear_worker_tiered_grad_sink(model: DenseLM) -> None:
    from klab.model.memory import TokenNgramMemory

    for module in (model.memory, *model.extra_memories.values()):
        if isinstance(module, TokenNgramMemory) and module.tiered_nvme:
            module._tiered_grad_sink = None


def _step_device_only_sparse(
    model: DenseLM, lr: float, update_index: int, seed: int
) -> None:
    """Step UltraMemV2 pools and device sparse Engram tables (not tiered NVMe)."""
    stream_id = 0
    for _, pool in sparse_row_adagrad_pools(model):
        pool.step_sparse_adagrad(lr, update_index, seed, stream_id)
        stream_id += 1
    for _, table in sparse_device_engram_tables(model):
        table.step_sparse_adagrad(lr, update_index, seed, stream_id, distributed=True)
        stream_id += 1


def _assign_parameter_owners(
    model: DenseLM, world_size: int
) -> tuple[
    list[tuple[str, torch.nn.Parameter]],
    dict[str, int],
    list[list[tuple[str, torch.nn.Parameter]]],
    int,
]:
    """Deterministically assign whole trainable parameters across ranks.

    Greedy longest-processing-time assignment by parameter element count (ties
    broken by canonical name) balances both optimizer memory and Muon
    Newton-Schulz compute across ranks while keeping every 2D matrix intact on
    its owning rank.
    """
    trainable: list[tuple[str, torch.nn.Parameter]] = []
    seen: set[int] = set()
    for name, parameter in model.named_parameters():
        if (
            not parameter.requires_grad
            or is_sparse_row_adagrad_parameter(parameter)
            or id(parameter) in seen
        ):
            continue
        seen.add(id(parameter))
        trainable.append((name, parameter))
    loads = [0] * world_size
    owners: dict[str, int] = {}
    for name, parameter in sorted(
        trainable, key=lambda item: (-item[1].numel(), item[0])
    ):
        target = min(range(world_size), key=lambda rank: (loads[rank], rank))
        owners[name] = target
        loads[target] += parameter.numel()
    rank_params: list[list[tuple[str, torch.nn.Parameter]]] = [
        [] for _ in range(world_size)
    ]
    for name, parameter in trainable:
        rank_params[owners[name]].append((name, parameter))
    bucket_numel = max(
        (sum(p.numel() for _, p in items) for items in rank_params), default=0
    )
    return trainable, owners, rank_params, bucket_numel


class ShardedRank:
    """One rank's sharded model and optimizer, and the collectives that drive them."""

    def __init__(
        self,
        config: RunConfig,
        backend: str,
        rank: int,
        world_size: int,
        store: dist.Store,
        model: DenseLM,
        device: torch.device,
        compiled_output_head_loss: Any = None,
        *,
        allocator_cap: SpillLimits | None = None,
    ) -> None:
        self.config = config
        self.allocator_cap = allocator_cap
        self.mode = config.runtime.parallel.mode
        self.rank = rank
        self.world_size = world_size
        self.device = device
        self._whole_param_zero = config.optimizer.name == "muon_adamw"
        if device.type != "cpu":
            import os

            getattr(torch, device.type).set_device(device)
            if world_size > 1:
                torch.set_num_threads(max(1, (os.cpu_count() or 8) // (2 * world_size)))
        dist.init_process_group(
            PROCESS_GROUP_BACKEND[backend],
            store=store,
            rank=rank,
            world_size=world_size,
            timeout=_GROUP_TIMEOUT,
        )
        from klab.engines.pytorch import state_dict_aliases

        # Tied weights and other aliases are saved once, as in a single device.
        self.aliases = state_dict_aliases(model)
        # Optimizer-state entries taken by restore_slot, until restore_finish.
        self._restoring: dict[int, dict[str, Any]] = {}
        self._trainable_named: list[tuple[str, torch.nn.Parameter]] = []
        self._owners: dict[str, int] = {}
        self._rank_params: list[list[tuple[str, torch.nn.Parameter]]] = []
        self._bucket_numel = 0
        if self._whole_param_zero:
            (
                self._trainable_named,
                self._owners,
                self._rank_params,
                self._bucket_numel,
            ) = _assign_parameter_owners(model, world_size)
            owned_params = {parameter for _, parameter in self._rank_params[rank]}
            self.model = model
            self.optimizer = build_optimizer(
                self.model, config, owned_params=owned_params
            )
            self.replica = SecondaryReplica(
                device,
                self.model,
                compiled_output_head_loss=compiled_output_head_loss,
                sharded=False,
            )
        else:
            self.model = shard_model(model, self.mode)
            self.optimizer = build_optimizer(self.model, config)
            self.replica = SecondaryReplica(
                device,
                self.model,
                compiled_output_head_loss=compiled_output_head_loss,
                sharded=True,
            )
        self._grmc_slot_tracker: Any = None
        self._grmc_step = 0
        self._grmc_suppress_slot = False
        if (
            self.rank > 0
            and config.evaluation.grmc is not None
            and config.evaluation.grmc.enabled
        ):
            from klab.grmc.memory_health import PKMSlotHealthTracker

            tracker = PKMSlotHealthTracker(
                window_steps=config.evaluation.grmc.dead_slot_window_steps
            )
            self._grmc_slot_tracker = tracker
            for _, pool in sparse_row_adagrad_pools(self.model):
                pool._slot_observer = (  # type: ignore[attr-defined]
                    lambda topk_ids, p=pool: (
                        None
                        if self._grmc_suppress_slot
                        else tracker.record_slot_ids(
                            p, topk_ids, max(1, self._grmc_step)
                        )
                    )
                )

    def release(self) -> None:
        """Free parameters a mode keeps gathered between collectives."""
        if self._whole_param_zero:
            return
        for module in self.model.modules():
            if isinstance(module, FSDPModule):
                module.reshard()

    def _update_whole_param_zero(
        self,
        pairs: list[tuple[Microbatch, int]],
        valid_targets: int,
        lr: float,
        pad_to: int,
        pad_template: Microbatch,
        update_index: int = 0,
        prefetch_bundles: list[dict[str, PortPrefetchBundle]] | None = None,
    ) -> dict[str, Any]:
        """ZeRO-1/ZeRO-2 for Muon+AdamW with whole-matrix rank ownership.

        Each trainable parameter is deterministically owned by one rank so 2D
        Muon matrices orthogonalize intact without cross-rank splits. Under
        ``zero2`` each microbatch's gradients reduce directly to their owner
        rank and non-owned gradients are freed immediately; under ``zero1``
        gradients accumulate across microbatches and reduce-scatter once.
        After the optimizer step, updated weights are synchronized with a
        single ``all_gather_into_tensor`` per step.
        """
        from klab.engines.pytorch import output_projection_cross_entropy

        config = self.config
        self.optimizer.zero_grad(set_to_none=True)
        zero_sparse_row_adagrad(self.model)
        worker_tiered_grads: list[tuple[torch.Tensor, torch.Tensor]] = []
        is_tiered_worker = (
            config.model.memory_storage == "tiered_nvme" and self.rank > 0
        )
        if is_tiered_worker:
            _bind_worker_tiered_grad_sink(self.model, worker_tiered_grads)
        param_dtype = (
            self._trainable_named[0][1].dtype
            if self._trainable_named
            else torch.float32
        )
        name_to_idx = {name: idx for idx, (name, _) in enumerate(self._trainable_named)}
        local_has_grad = torch.zeros(
            len(self._trainable_named), dtype=torch.int32, device=self.device
        )
        owned_grad_buf: torch.Tensor | None = (
            torch.zeros(self._bucket_numel, dtype=param_dtype, device=self.device)
            if self.mode == "zero2"
            else None
        )
        chunk_numel = min(self._bucket_numel, 16 * 1024 * 1024)
        comm_chunk: torch.Tensor | None = None
        recv_chunk: torch.Tensor | None = None
        if chunk_numel > 0:
            cached = getattr(self, "_zero_comm_buffers", None)
            if cached is None or cached[0] != chunk_numel or cached[1] != param_dtype:
                cached = (
                    chunk_numel,
                    param_dtype,
                    torch.empty(
                        self.world_size * chunk_numel,
                        dtype=param_dtype,
                        device=self.device,
                    ),
                    torch.empty(chunk_numel, dtype=param_dtype, device=self.device),
                )
                self._zero_comm_buffers = cached
            comm_chunk, recv_chunk = cached[2], cached[3]

        def _reduce_scatter_grads(
            comm_buf: torch.Tensor,
            scratch: torch.Tensor,
            target_buf: torch.Tensor,
            *,
            clear_grads: bool,
        ) -> None:
            for start in range(0, self._bucket_numel, chunk_numel):
                end = min(start + chunk_numel, self._bucket_numel)
                width = end - start
                comm_buf.zero_()
                send_view = comm_buf.view(self.world_size, chunk_numel)
                for owner_rank in range(self.world_size):
                    offset = 0
                    for name, parameter in self._rank_params[owner_rank]:
                        n = parameter.numel()
                        p_end = offset + n
                        if (
                            p_end > start
                            and offset < end
                            and parameter.grad is not None
                        ):
                            local_has_grad[name_to_idx[name]] = 1
                            s0 = max(start, offset) - offset
                            s1 = min(end, p_end) - offset
                            d0 = max(start, offset) - start
                            d1 = d0 + (s1 - s0)
                            send_view[owner_rank, d0:d1].copy_(
                                parameter.grad.detach()
                                .to(param_dtype)
                                .reshape(-1)[s0:s1]
                            )
                            if clear_grads and p_end <= end:
                                parameter.grad = None
                        offset = p_end
                dist.reduce_scatter_tensor(scratch, comm_buf, op=dist.ReduceOp.SUM)
                target_buf[start:end].add_(scratch[:width])
            if clear_grads:
                for _, parameter in self._trainable_named:
                    parameter.grad = None

        def _reduce_microbatch_grads_zero2(
            _index: int,
            _count: int,
            comm_buf: torch.Tensor | None = comm_chunk,
            scratch: torch.Tensor | None = recv_chunk,
            target_buf: torch.Tensor | None = owned_grad_buf,
        ) -> None:
            if (
                chunk_numel == 0
                or comm_buf is None
                or scratch is None
                or target_buf is None
            ):
                return
            _reduce_scatter_grads(comm_buf, scratch, target_buf, clear_grads=True)

        try:
            out = execute_replica_microbatches(
                self.replica,
                config,
                pairs,
                valid_targets,
                output_projection_cross_entropy,
                pad_to=pad_to,
                pad_template=pad_template,
                after_backward=_reduce_microbatch_grads_zero2
                if self.mode == "zero2"
                else None,
                prefetch_bundles=prefetch_bundles,
            )
            if owned_grad_buf is None:
                owned_grad_buf = torch.zeros(
                    self._bucket_numel, dtype=param_dtype, device=self.device
                )
            if self.mode == "zero1" and chunk_numel > 0:
                assert comm_chunk is not None and recv_chunk is not None
                _reduce_scatter_grads(
                    comm_chunk, recv_chunk, owned_grad_buf, clear_grads=True
                )

            dist.all_reduce(local_has_grad, op=dist.ReduceOp.MAX)
            has_grad_host = local_has_grad.cpu().tolist()
            out["gradient_names"] = tuple(
                name
                for idx, (name, _) in enumerate(self._trainable_named)
                if has_grad_host[idx]
            )

            # Attach reduced gradients only to this rank's owned parameters.
            owned_grads: list[torch.Tensor] = []
            offset = 0
            for name, parameter in self._rank_params[self.rank]:
                n = parameter.numel()
                if has_grad_host[name_to_idx[name]]:
                    grad = owned_grad_buf[offset : offset + n].view_as(parameter)
                    parameter.grad = grad
                    owned_grads.append(grad)
                offset += n

            finite = out["losses_finite"].to(torch.int32).to(self.device)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            local_sparse_bad = has_nonfinite_sparse_grads(self.model) or any(
                not bool(torch.isfinite(g).all()) for _, g in worker_tiered_grads
            )
            sparse_finite = torch.tensor(
                0 if local_sparse_bad else 1,
                dtype=torch.int32,
                device=self.device,
            )
            dist.all_reduce(sparse_finite, op=dist.ReduceOp.MIN)
            local_sq = (
                sum(g.float().square().sum() for g in owned_grads)
                if owned_grads
                else torch.zeros((), device=self.device, dtype=torch.float32)
            )
            dist.all_reduce(local_sq, op=dist.ReduceOp.SUM)
            norm_value = float(local_sq.sqrt())
            synchronize(self.device)
            if not bool(finite):
                raise EngineNonFiniteError("nonfinite training loss")
            if not math.isfinite(norm_value) or not bool(sparse_finite):
                raise EngineNonFiniteError("nonfinite unscaled gradients")

            clip_coef = config.training.grad_clip_norm / (norm_value + 1e-6)
            if clip_coef < 1.0:
                for grad in owned_grads:
                    grad.mul_(clip_coef)

            _step_device_only_sparse(self.model, lr, update_index, config.seed)
            set_optimizer_learning_rate(self.optimizer, lr)
            if not self.optimizer.state:
                release_cached_memory(self.device)
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)

            # Synchronize all updated weights in chunked all-gathers reusing the
            # bounded comm buffers (<= 128 MiB gathered / <= 32 MiB per rank).
            if chunk_numel > 0:
                assert comm_chunk is not None and recv_chunk is not None
                for start in range(0, self._bucket_numel, chunk_numel):
                    end = min(start + chunk_numel, self._bucket_numel)
                    width = end - start
                    send_buf = recv_chunk[:width]
                    send_buf.zero_()
                    offset = 0
                    for _, parameter in self._rank_params[self.rank]:
                        n = parameter.numel()
                        p_end = offset + n
                        if p_end > start and offset < end:
                            s0 = max(start, offset) - offset
                            s1 = min(end, p_end) - offset
                            d0 = max(start, offset) - start
                            d1 = d0 + (s1 - s0)
                            send_buf[d0:d1].copy_(parameter.detach().view(-1)[s0:s1])
                        offset = p_end
                    gathered_flat = comm_chunk[: self.world_size * width]
                    dist.all_gather_into_tensor(gathered_flat, send_buf)
                    gathered_view = gathered_flat.view(self.world_size, width)
                    with torch.no_grad():
                        for owner_rank in range(self.world_size):
                            if owner_rank == self.rank:
                                continue
                            offset = 0
                            for _, parameter in self._rank_params[owner_rank]:
                                n = parameter.numel()
                                p_end = offset + n
                                if p_end > start and offset < end:
                                    s0 = max(start, offset) - offset
                                    s1 = min(end, p_end) - offset
                                    d0 = max(start, offset) - start
                                    d1 = d0 + (s1 - s0)
                                    parameter.detach().view(-1)[s0:s1].copy_(
                                        gathered_view[owner_rank, d0:d1]
                                    )
                                offset = p_end
                synchronize(self.device)
            del owned_grad_buf

            out["grad_norm"] = norm_value
            if is_tiered_worker:
                out["tiered_engram_grads"] = [
                    (_pack_tensor(gids), _pack_tensor(g))
                    for gids, g in worker_tiered_grads
                ]
            return out
        except BaseException:
            self.optimizer.zero_grad(set_to_none=True)
            zero_sparse_row_adagrad(self.model)
            raise
        finally:
            if is_tiered_worker:
                _clear_worker_tiered_grad_sink(self.model)
            synchronize(self.device)

    def update(
        self,
        pairs: list[tuple[Microbatch, int]],
        valid_targets: int,
        lr: float,
        pad_to: int,
        pad_template: Microbatch,
        update_index: int = 0,
        prefetch_bundles: list[dict[str, PortPrefetchBundle]] | None = None,
    ) -> dict[str, Any]:
        """Run this rank's microbatches, then clip and apply the update."""
        self._grmc_step = max(1, int(update_index))
        if self._whole_param_zero:
            return self._update_whole_param_zero(
                pairs,
                valid_targets,
                lr,
                pad_to,
                pad_template,
                update_index,
                prefetch_bundles,
            )
        from klab.engines.pytorch import output_projection_cross_entropy

        config = self.config
        model = self.model
        self.optimizer.zero_grad(set_to_none=True)
        zero_sparse_row_adagrad(model)
        worker_tiered_grads: list[tuple[torch.Tensor, torch.Tensor]] = []
        is_tiered_worker = (
            config.model.memory_storage == "tiered_nvme" and self.rank > 0
        )
        if is_tiered_worker:
            _bind_worker_tiered_grad_sink(model, worker_tiered_grads)

        def before_backward(index: int, count: int) -> None:
            # ZeRO-1 keeps whole gradients and reduces them once, on the last.
            if self.mode == "zero1":
                model.set_requires_gradient_sync(index == count - 1)

        try:
            out = execute_replica_microbatches(
                self.replica,
                config,
                pairs,
                valid_targets,
                output_projection_cross_entropy,
                pad_to=pad_to,
                pad_template=pad_template,
                before_backward=before_backward,
                prefetch_bundles=prefetch_bundles,
            )
            # Gradients live on the sharded parameters, which a mode that keeps
            # parameters gathered through backward only shows again once released.
            self.release()
            finite = out["losses_finite"].to(torch.int32).to(self.device)
            dist.all_reduce(finite, op=dist.ReduceOp.MIN)
            local_sparse_bad = has_nonfinite_sparse_grads(model) or any(
                not bool(torch.isfinite(g).all()) for _, g in worker_tiered_grads
            )
            sparse_finite = torch.tensor(
                0 if local_sparse_bad else 1,
                dtype=torch.int32,
                device=self.device,
            )
            dist.all_reduce(sparse_finite, op=dist.ReduceOp.MIN)
            norm = torch.nn.utils.clip_grad_norm_(
                [
                    p
                    for p in model.parameters()
                    if not is_sparse_row_adagrad_parameter(p)
                ],
                config.training.grad_clip_norm,
                error_if_nonfinite=False,
                foreach=False,
            )
            norm_value = float(_full(norm))
            out["gradient_names"] = tuple(
                name
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
            )
            synchronize(self.device)
            if not bool(finite):
                raise EngineNonFiniteError("nonfinite training loss")
            if not math.isfinite(norm_value) or not bool(sparse_finite):
                raise EngineNonFiniteError("nonfinite unscaled gradients")
            set_optimizer_learning_rate(self.optimizer, lr)
            self.optimizer.step()
            _step_device_only_sparse(model, lr, update_index, config.seed)
            out["grad_norm"] = norm_value
            if is_tiered_worker:
                out["tiered_engram_grads"] = [
                    (_pack_tensor(gids), _pack_tensor(g))
                    for gids, g in worker_tiered_grads
                ]
            return out
        except BaseException:
            self.optimizer.zero_grad(set_to_none=True)
            zero_sparse_row_adagrad(model)
            raise
        finally:
            if is_tiered_worker:
                _clear_worker_tiered_grad_sink(model)
            model.set_requires_gradient_sync(True)
            self.release()
            synchronize(self.device)

    def evaluate(
        self,
        batches: list[Microbatch],
        positions: Any = None,
        observer: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
        prefetch_bundles: list[dict[str, PortPrefetchBundle]] | None = None,
    ) -> EvaluationResult:
        from klab.engines.pytorch import evaluate_batches

        try:
            return evaluate_batches(
                self.config,
                self.device,
                self.model,
                batches,
                positions,
                observer,
                prefetch_bundles=prefetch_bundles,
            )
        finally:
            self.release()

    def evaluate_grmc(
        self,
        algo_batch: tuple[torch.Tensor, torch.Tensor],
        fact_batch: tuple[torch.Tensor, torch.Tensor],
        *,
        step: int,
        tokens_seen: int,
        seq_len: int,
        slot_tracker: Any = None,
        prefetch_bundles: dict[str, dict[str, PortPrefetchBundle]] | None = None,
    ) -> Any:
        from klab.engines.pytorch import precision_context
        from klab.grmc.runner import run_grmc_probe_batches

        assert self.config.evaluation.grmc is not None
        tracker = slot_tracker if slot_tracker is not None else self._grmc_slot_tracker
        self._grmc_step = max(1, int(step))
        self._grmc_suppress_slot = True
        try:
            with precision_context(self.config, self.device):
                return run_grmc_probe_batches(
                    self.model,
                    self.config.evaluation.grmc,
                    algo_batch,
                    fact_batch,
                    step=step,
                    tokens_seen=tokens_seen,
                    seq_len=seq_len,
                    slot_tracker=tracker,
                    prefetch_bundles=prefetch_bundles,
                    device=self.device,
                )
        finally:
            self._grmc_suppress_slot = False
            self.optimizer.zero_grad(set_to_none=True)
            zero_sparse_row_adagrad(self.model)
            self.release()
            synchronize(self.device)

    def gather_grmc_slot_state(self, slot_tracker: Any = None) -> dict[str, Any]:
        """Gather per-shard PKM slot-tracker arrays onto Rank 0 in canonical layout."""
        tracker = slot_tracker if slot_tracker is not None else self._grmc_slot_tracker
        gathered: dict[str, Any] = {}
        if tracker is None:
            return gathered
        for name, pool in sparse_row_adagrad_pools(self.model):
            counts_local, last_local = tracker._ensure_pool(pool, device=self.device)
            padded_c = torch.zeros(
                pool.rows_per_rank, dtype=torch.int64, device=self.device
            )
            padded_l = torch.zeros(
                pool.rows_per_rank, dtype=torch.int32, device=self.device
            )
            valid = min(pool.local_valid_rows, max(0, counts_local.numel() - 1))
            if valid > 0:
                padded_c[:valid].copy_(counts_local[1 : 1 + valid])
                padded_l[:valid].copy_(last_local[1 : 1 + valid])
            recv_c = torch.empty(
                self.world_size * pool.rows_per_rank,
                dtype=torch.int64,
                device=self.device,
            )
            recv_l = torch.empty(
                self.world_size * pool.rows_per_rank,
                dtype=torch.int32,
                device=self.device,
            )
            dist.all_gather_into_tensor(recv_c, padded_c)
            dist.all_gather_into_tensor(recv_l, padded_l)
            if self.rank == 0:
                full_c = torch.zeros((1 + pool.total_slots,), dtype=torch.int64)
                full_l = torch.zeros((1 + pool.total_slots,), dtype=torch.int32)
                full_c[1:].copy_(recv_c[: pool.total_slots].detach().cpu())
                full_l[1:].copy_(recv_l[: pool.total_slots].detach().cpu())
                gathered[name] = {
                    "counts": full_c,
                    "last_step": full_l,
                    "last_decay_step": int(tracker._last_decay_step.get(id(pool), 0)),
                }
        return gathered

    def restore_grmc_slot_state(
        self,
        shard_state: dict[str, dict[str, Any]],
        current_step: int,
        slot_tracker: Any = None,
    ) -> None:
        """Restore per-shard PKM slot-tracker arrays on this rank."""
        self._grmc_step = max(0, int(current_step))
        tracker = slot_tracker if slot_tracker is not None else self._grmc_slot_tracker
        if tracker is None:
            return
        unpacked: dict[str, dict[str, Any]] = {}
        for name, entry in shard_state.items():
            unpacked[name] = {
                "counts": _unpack_tensor(entry["counts"]),
                "last_step": _unpack_tensor(entry["last_step"]),
                "last_decay_step": int(entry.get("last_decay_step", 0)),
            }
        tracker.restore_state(sparse_row_adagrad_pools(self.model), unpacked)

    def gather_weights(self) -> dict[str, torch.Tensor]:
        """Whole tensors by name, on rank 0 only; every rank must call."""
        gathered: dict[str, torch.Tensor] = {}
        sparse_pools = dict(sparse_row_adagrad_pools(self.model))
        for name, tensor in self.model.state_dict().items():
            if name in self.aliases:
                continue
            if name in sparse_pools:
                pool = sparse_pools[name]
                cpu_out = (
                    torch.empty(
                        (pool.total_slots, pool.value_dim), dtype=torch.bfloat16
                    )
                    if self.rank == 0
                    else None
                )
                chunk_rows = 65536
                for start_row in range(0, pool.rows_per_rank, chunk_rows):
                    count = min(chunk_rows, pool.rows_per_rank - start_row)
                    valid_take = max(0, min(count, pool.local_valid_rows - start_row))
                    padded = torch.zeros(
                        (count, pool.value_dim),
                        dtype=torch.bfloat16,
                        device=self.device,
                    )
                    if valid_take > 0:
                        padded[:valid_take].copy_(
                            pool.values.data[1 + start_row : 1 + start_row + valid_take]
                        )
                    send_u8 = padded.view(torch.uint8).reshape(-1)
                    recv_u8 = torch.empty(
                        self.world_size * send_u8.numel(),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    dist.all_gather_into_tensor(recv_u8, send_u8)
                    if self.rank == 0:
                        assert cpu_out is not None
                        gathered_chunk = (
                            recv_u8.view(torch.bfloat16)
                            .view(self.world_size, count, pool.value_dim)
                            .detach()
                            .to("cpu", copy=True)
                        )
                        for src_rank in range(self.world_size):
                            dst_start = src_rank * pool.rows_per_rank + start_row
                            dst_end = min(pool.total_slots, dst_start + count)
                            if dst_start < dst_end:
                                cpu_out[dst_start:dst_end].copy_(
                                    gathered_chunk[src_rank, : dst_end - dst_start]
                                )
                if self.rank == 0:
                    assert cpu_out is not None
                    gathered[name] = cpu_out.contiguous()
                continue
            if self._whole_param_zero:
                if self.rank == 0:
                    gathered[name] = tensor.detach().to("cpu", copy=True).contiguous()
            else:
                whole = _full(tensor)
                if self.rank == 0:
                    gathered[name] = whole.detach().to("cpu", copy=True).contiguous()
        if not self._whole_param_zero:
            self.release()
        return gathered

    def _gather_sparse_optimizer_state(self) -> dict[str, dict[str, Any]]:
        gathered: dict[str, dict[str, Any]] = {}
        for name, pool in sparse_row_adagrad_pools(self.model):
            padded = torch.zeros(
                pool.rows_per_rank, dtype=torch.float32, device=self.device
            )
            if pool.local_valid_rows > 0:
                padded[: pool.local_valid_rows].copy_(
                    pool.row_sum_sq[: pool.local_valid_rows]
                )
            recv = torch.empty(
                self.world_size * pool.rows_per_rank,
                dtype=torch.float32,
                device=self.device,
            )
            dist.all_gather_into_tensor(recv, padded)
            if self.rank == 0:
                gathered[name] = {
                    "step": int(pool.step_count),
                    "row_sum_sq": recv[: pool.total_slots]
                    .detach()
                    .to("cpu", copy=True)
                    .contiguous(),
                }
        for name, table in sparse_device_engram_tables(self.model):
            if self.rank == 0:
                gathered[name] = table.export_sparse_state()
        return gathered

    def gather_optimizer_state(self) -> dict[str, Any] | None:
        """The optimizer's ``state_dict`` with whole tensors, on rank 0 only."""
        sparse_gathered = self._gather_sparse_optimizer_state()
        state = self.optimizer.state_dict()
        if self._whole_param_zero:
            packed: dict[int, dict[str, Any]] = {}
            for index in sorted(state["state"]):
                slots = state["state"][index]
                packed[index] = {
                    key: (
                        _pack_tensor(value)
                        if isinstance(value, torch.Tensor)
                        else value
                    )
                    for key, value in slots.items()
                }
            result: dict[str, Any] = {
                "state": packed,
                "param_groups": state["param_groups"],
            }
            if self.rank == 0 and sparse_gathered:
                result["sparse_adagrad"] = sparse_gathered
            return result
        whole: dict[int, dict[str, Any]] = {}
        for index in sorted(state["state"]):
            slots = state["state"][index]
            whole[index] = {}
            for key in sorted(slots):
                value = slots[key]
                if isinstance(value, DTensor):
                    value = value.full_tensor()
                    value = (
                        value.detach().to("cpu", copy=True) if self.rank == 0 else None
                    )
                whole[index][key] = value
        if self.rank != 0:
            return None
        result = {"state": whole, "param_groups": state["param_groups"]}
        if sparse_gathered:
            result["sparse_adagrad"] = sparse_gathered
        return result

    def restore_sparse_pool(
        self, name: str, step: int, row_sum_sq: Any, offset: int
    ) -> int:
        """Restore one sparse Adagrad pool or Engram table shard and return checksum."""
        pools = dict(sparse_row_adagrad_pools(self.model))
        if name in pools:
            pool = pools[name]
            shard = _unpack_tensor(row_sum_sq)
            if tuple(shard.shape) != (pool.local_valid_rows,):
                raise ValueError(
                    f"sparse Adagrad state for {name!r}: rank {self.rank} received "
                    f"{tuple(shard.shape)}, expected {(pool.local_valid_rows,)}"
                )
            pool.load_sparse_state({"step": step, "row_sum_sq": shard})
            return _checksum(pool.row_sum_sq[: pool.local_valid_rows], offset)
        tables = dict(sparse_device_engram_tables(self.model))
        table = tables[name]
        full = _unpack_tensor(row_sum_sq)
        table.load_sparse_state({"step": step, "row_sum_sq": full})
        return _checksum(table.row_sum_sq, 0)

    def _owner_of_index(self, index: int) -> int:
        parameter = self._restore_parameters()[index]
        for name, candidate in self._trainable_named:
            if candidate is parameter:
                return self._owners[name]
        raise KeyError(f"parameter index {index} has no owner rank")

    def restore_slot(
        self, index: int, key: str, value: Any, offset: int | None = None
    ) -> int | None:
        """Take one optimizer-state entry; return the checksum of this rank's shard.

        With ``offset`` the value is this rank's own slice of a sharded tensor, starting
        at that element of the whole. No rank is handed more than it keeps and nothing
        is exchanged between the cards: a collective would leave every buffer it moved
        resident in host memory for the life of the process, which cost a resumed
        1.2B-parameter run about 13 GiB of host memory per rank.
        """
        if self._whole_param_zero and value is None:
            return None
        parameter = self._restore_parameters()[index]
        value = _unpack_tensor(value)
        checksum = None
        if self._whole_param_zero and offset is not None:
            local = value.to(self.device)
            checksum = _checksum(local, offset)
            self._restoring.setdefault(index, {})[key] = local
            return checksum
        if offset is not None:
            assert isinstance(parameter, DTensor)
            expected = tuple(parameter.to_local().shape)
            if tuple(value.shape) != expected:
                raise ValueError(
                    f"optimizer state {key!r} of parameter {index}: rank {self.rank} was "
                    f"handed a slice of shape {tuple(value.shape)}, its shard is {expected}"
                )
            local = value.to(self.device)
            checksum = _checksum(local, offset)
            value = DTensor.from_local(
                local,
                parameter.device_mesh,
                parameter.placements,
                run_check=False,
                shape=parameter.shape,
                stride=parameter.stride(),
            )
        self._restoring.setdefault(index, {})[key] = value
        return checksum

    def restore_finish(self, param_groups: Any) -> None:
        """Load the entries taken by :meth:`restore_slot` into the optimizer."""
        from klab.training.checkpoints import restore_optimizer_state

        restore_optimizer_state(
            self.optimizer, {"state": self._restoring, "param_groups": param_groups}
        )
        self._restoring = {}
        # One unsharded temporary was made per entry; return the cached blocks.
        release_cached_memory(self.device)

    def _restore_parameters(self) -> list[torch.nn.Parameter]:
        return [
            parameter
            for group in self.optimizer.param_groups
            for parameter in group["params"]
        ]

    def close(self) -> None:
        if dist.is_initialized():
            dist.destroy_process_group()


def build_worker_rank(
    config: RunConfig,
    backend: str,
    device: torch.device,
    rank: int,
    world_size: int,
    store: dist.Store,
    state: dict[str, torch.Tensor],
    *,
    sparse_state: dict[str, Any] | None = None,
    built: Callable[[], None] = lambda: None,
) -> ShardedRank:
    """Build a non-primary rank's model on ``device`` and shard it.

    Nothing may outlive this call that refers to the unsharded parameters:
    ``SecondaryReplica`` keeps a tuple of them, and sharding replaces the model's
    parameters without freeing the originals, so a replica kept past this point
    pins a whole second copy of the weights on the device (4.7 GiB a card for a
    1.2B-parameter model, which was the headroom a resume needed).
    """
    unpacked_sparse = (
        {name: _unpack_tensor(value) for name, value in sparse_state.items()}
        if sparse_state is not None
        else None
    )
    replica = build_replica(
        config,
        device,
        state,
        shard_rank=rank,
        world_size=world_size,
        sparse_state=unpacked_sparse,
    )
    built()
    model, compiled_loss = replica.model, replica.compiled_output_head_loss
    allocator_cap = replica.allocator_cap
    del replica
    return ShardedRank(
        config,
        backend,
        rank,
        world_size,
        store,
        model,
        device,
        compiled_loss,
        allocator_cap=allocator_cap,
    )


def _shard_worker_main(
    connection: Any,
    config: RunConfig,
    backend: str,
    device_index: int,
    rank: int,
    world_size: int,
    rendezvous_port: int,
    state: dict[str, torch.Tensor],
    sparse_state: dict[str, Any] | None = None,
) -> None:
    """A non-primary rank: build its shard of the model, then obey commands."""
    try:
        device = torch_device_for(backend, device_index)
        store = dist.TCPStore(
            _RENDEZVOUS_HOST, rendezvous_port, world_size, timeout=_GROUP_TIMEOUT
        )
        worker = build_worker_rank(
            config,
            backend,
            device,
            rank,
            world_size,
            store,
            state,
            sparse_state=sparse_state,
            built=lambda: connection.send(("built", None)),
        )
        # Not ``del``: the spawned process's arguments hold this same dict, and its
        # tensors are the primary's weights in shared memory, a whole host copy that
        # would otherwise stay mapped for the life of the worker.
        state.clear()
        if sparse_state is not None:
            sparse_state.clear()
        connection.send(("ready", None))
    except Exception:  # noqa: BLE001 - the primary reports the rank's error
        report_failure(connection)
        return
    while True:
        message = connection.recv()
        command = message[0]
        if command == "stop":
            worker.close()
            return
        try:
            result = None
            if command == "update":
                args = list(message[1:])
                if len(args) >= 7 and args[6] is not None:
                    args[6] = _unpack_prefetch_bundles(args[6])
                result = to_host(worker.update(*args))
            elif command == "evaluate":
                eval_bundles = (
                    _unpack_prefetch_bundles(message[2])
                    if len(message) >= 3 and message[2] is not None
                    else None
                )
                worker.evaluate(message[1], prefetch_bundles=eval_bundles)
            elif command == "grmc_probe":
                p_algo_in, p_algo_tgt, p_fact_in, p_fact_tgt = message[1]
                step_i, tokens_i, seq_len_i, packed_keys, packed_list = message[2]
                probe_bundles: dict[str, dict[str, PortPrefetchBundle]] | None = None
                if packed_keys is not None and packed_list is not None:
                    unpacked_list = _unpack_prefetch_bundles(packed_list)
                    assert unpacked_list is not None
                    probe_bundles = dict(zip(packed_keys, unpacked_list, strict=True))
                worker.evaluate_grmc(
                    (_unpack_tensor(p_algo_in), _unpack_tensor(p_algo_tgt)),
                    (_unpack_tensor(p_fact_in), _unpack_tensor(p_fact_tgt)),
                    step=step_i,
                    tokens_seen=tokens_i,
                    seq_len=seq_len_i,
                    prefetch_bundles=probe_bundles,
                )
            elif command == "grmc_save":
                worker.gather_grmc_slot_state()
            elif command == "grmc_restore":
                worker.restore_grmc_slot_state(message[1], message[2])
            elif command == "weights":
                worker.gather_weights()
            elif command == "optimizer":
                result = worker.gather_optimizer_state()
            elif command == "restore_slot":
                result = worker.restore_slot(*message[1:])
            elif command == "restore_sparse":
                result = worker.restore_sparse_pool(*message[1:])
            elif command == "restore_finish":
                worker.restore_finish(message[1])
            else:
                raise ValueError(f"unknown shard command {command!r}")
            connection.send(("done", result))
        except Exception as err:  # noqa: BLE001 - the primary reports the rank's error
            error = translate_torch_allocation_error(err, worker.allocator_cap)
            if not isinstance(error, EngineNonFiniteError):
                import sys

                print(
                    f"[rank {rank}] shard worker error: {error!r}",
                    file=sys.stderr,
                    flush=True,
                )
            report_failure(connection, error)


class ShardGroup:
    """The primary's handle on a sharded run: rank 0 plus one process per other device."""

    def __init__(
        self,
        config: RunConfig,
        backend: str,
        model: DenseLM,
        device: torch.device,
        compiled_output_head_loss: Any = None,
        initial_weights: Any = None,
    ) -> None:
        indices = config.runtime.secondary_device_indices
        self.world_size = 1 + len(indices)
        # Only UltraMemV2 pools are row-sharded across ranks; device sparse Engram
        # tables are replicated in base_state so every rank initializes identically.
        sharded_pool_ids = {
            id(pool.values) for _, pool in sparse_row_adagrad_pools(model)
        }
        sparse_names = {
            name
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if id(parameter) in sharded_pool_ids
        }
        state = {
            name: tensor.detach().cpu().share_memory_()
            for name, tensor in model.state_dict().items()
            if name not in sparse_names
        }
        self.replicas: list[ReplicaProcess] = []
        self.rank: ShardedRank | None = None
        try:
            # Hold the kernel-assigned listener through rank startup. A port
            # probed and closed here could be claimed before rank 0 joins.
            store = dist.TCPStore(
                _RENDEZVOUS_HOST,
                0,
                self.world_size,
                is_master=True,
                timeout=_GROUP_TIMEOUT,
                wait_for_workers=False,
            )
            for rank, device_index in enumerate(indices, start=1):
                worker_sparse: dict[str, Any] | None = None
                if initial_weights is not None and sparse_names:
                    worker_sparse = {}
                    for name in sorted(sparse_names):
                        full = initial_weights[name]
                        total_slots = int(full.shape[0])
                        rows_per_rank = math.ceil(total_slots / self.world_size)
                        start = rank * rows_per_rank
                        end = min(total_slots, start + rows_per_rank)
                        shard = (
                            full[start:end]
                            if isinstance(full, torch.Tensor)
                            else torch.from_numpy(np.ascontiguousarray(full[start:end]))
                        )
                        worker_sparse[name] = _pack_tensor(shard)
                self.replicas.append(
                    spawn_replica_process(
                        _shard_worker_main,
                        (
                            config,
                            backend,
                            device_index,
                            rank,
                            self.world_size,
                            store.port,
                            state,
                            worker_sparse,
                        ),
                        backend,
                        device_index,
                    )
                )
            # Joining the group blocks until every rank has; only join once
            # each worker is known to be alive and built.
            for replica in self.replicas:
                replica.receive(timeout=_READY_SECONDS)
            self.rank = ShardedRank(
                config,
                backend,
                0,
                self.world_size,
                store,
                model,
                device,
                compiled_output_head_loss,
            )
            for replica in self.replicas:
                replica.receive(timeout=_READY_SECONDS)
        except Exception:
            self.close()
            raise
        self.config = config
        self.device = device

    @property
    def model(self) -> DenseLM:
        assert self.rank is not None
        return self.rank.model

    @property
    def optimizer(self) -> torch.optim.Optimizer:
        assert self.rank is not None
        return self.rank.optimizer

    def run(
        self,
        command: str,
        local: Callable[[], Any],
        arguments: list[tuple[Any, ...]] | None = None,
    ) -> tuple[Any, list[Any]]:
        """Run ``local`` here and ``command`` on every worker, as one collective step.

        ``arguments`` has one tuple per worker; the default is no arguments.
        Raises the first rank's error once every rank has answered.
        """
        for index, replica in enumerate(self.replicas):
            replica.connection.send(
                (command, *(arguments[index] if arguments is not None else ()))
            )
        failure: BaseException | None = None
        local_result = None
        try:
            local_result = local()
        except Exception as error:  # noqa: BLE001 - raised after every rank answers
            failure = error
        replies = []
        for replica in self.replicas:
            if failure is not None and not replica.connection.poll(5.0):
                stop_replica_processes(self.replicas)
                self.replicas = []
                raise failure
            try:
                replies.append(replica.receive())
            except Exception as error:  # noqa: BLE001 - raised after every rank answers
                failure = failure or error
        if failure is not None:
            raise failure
        return local_result, replies

    def update(
        self,
        active_pairs: list[tuple[Microbatch, int]],
        valid_targets: int,
        lr: float,
        microbatches: list[Microbatch],
        *,
        update_index: int = 0,
    ) -> tuple[dict[str, Any], dict[str, float]]:
        """One optimizer update over ``active_pairs``, dealt round-robin to the ranks.

        Every rank runs ``ceil(len / world)`` microbatches, the short ones
        padded with masked copies, since each forward and backward is a
        collective. Returns the summed slice results (as
        :func:`~klab.engines.multi_device.execute_replica_microbatches` reports
        them, plus ``grad_norm`` and ``gradient_names``) and timings.
        """
        assert self.rank is not None
        world = self.world_size
        pad_to = -(-len(active_pairs) // world)
        template = active_pairs[0][0]
        slices = [active_pairs[index::world] for index in range(world)]
        tiered_store = tiered_nvme_store_of(self.rank.model)
        rank_bundles: list[list[dict[str, PortPrefetchBundle]] | None] = [
            None for _ in range(world)
        ]
        if tiered_store is not None:
            # Rank 0 owns the single shared Zipfian Hot Cache + NVMe store and
            # prefetches compact [U, memory_dim] bundles across all ranks' slices
            # in parallel across CPU worker threads.
            all_padded_inputs: list[np.ndarray] = []
            for r in range(world):
                padded_inputs = [b.inputs for b, _ in slices[r]]
                while len(padded_inputs) < pad_to:
                    padded_inputs.append(template.inputs)
                all_padded_inputs.extend(padded_inputs)
            with EngramLookaheadPrefetcher(
                self.rank.model,
                tiered_store,
                all_padded_inputs,
                pin_memory=False,
                lookahead=self.config.model.memory_prefetch_lookahead,
                max_workers=self.config.model.memory_prefetch_workers,
            ) as prefetcher:
                all_bundles = [prefetcher.get(i) for i in range(len(all_padded_inputs))]
            for r in range(world):
                start_idx = r * pad_to
                rank_slice = all_bundles[start_idx : start_idx + pad_to]
                if r == 0 and self.device.type in {"cuda", "xpu"}:
                    pinned_slice: list[dict[str, PortPrefetchBundle]] = []
                    for port_map in rank_slice:
                        pinned_port: dict[str, PortPrefetchBundle] = {}
                        for pkey, bnd in port_map.items():
                            try:
                                pinned_port[pkey] = PortPrefetchBundle(
                                    port_key=bnd.port_key,
                                    unique_global_ids=bnd.unique_global_ids,
                                    inverse_maps=bnd.inverse_maps.pin_memory(),
                                    unique_vectors=bnd.unique_vectors.pin_memory(),
                                    addresses=bnd.addresses,
                                )
                            except RuntimeError:
                                pinned_port[pkey] = bnd
                        pinned_slice.append(pinned_port)
                    rank_bundles[r] = pinned_slice
                else:
                    rank_bundles[r] = rank_slice
        started = time.perf_counter()
        local, replies = self.run(
            "update",
            lambda: self.rank.update(
                slices[0],
                valid_targets,
                lr,
                pad_to,
                template,
                update_index,
                rank_bundles[0],
            ),
            [
                (
                    slices[index + 1],
                    valid_targets,
                    lr,
                    pad_to,
                    template,
                    update_index,
                    _pack_prefetch_bundles(rank_bundles[index + 1])
                    if rank_bundles[index + 1] is not None
                    else None,
                )
                for index in range(len(self.replicas))
            ],
        )
        if tiered_store is not None:
            for reply in replies:
                for packed_gids, packed_g in reply.pop("tiered_engram_grads", ()):
                    tiered_store.record_sparse_grad(
                        _unpack_tensor(packed_gids), _unpack_tensor(packed_g)
                    )
            tiered_store.step_sparse_adagrad(lr, update_index, self.config.seed)
        merged = merge_replica_outputs(local, replies, self.device, microbatches)
        merged["grad_norm"] = local["grad_norm"]
        merged["gradient_names"] = local["gradient_names"]
        return merged, {
            "performance/rank_compute_seconds": max(
                local["compute_seconds"], *(r["compute_seconds"] for r in replies)
            ),
            "performance/update_seconds": time.perf_counter() - started,
        }

    def evaluate(
        self,
        batches: Iterable[Microbatch],
        positions: Any,
        observer: Callable[[torch.Tensor, torch.Tensor], None] | None,
    ) -> EvaluationResult:
        assert self.rank is not None
        held = list(batches)
        tiered_store = tiered_nvme_store_of(self.rank.model)
        eval_bundles: list[dict[str, PortPrefetchBundle]] | None = None
        packed_eval_bundles: Any = None
        if tiered_store is not None and held:
            with EngramLookaheadPrefetcher(
                self.rank.model,
                tiered_store,
                [b.inputs for b in held],
                pin_memory=(self.device.type in {"cuda", "xpu"}),
                lookahead=self.config.model.memory_prefetch_lookahead,
                max_workers=self.config.model.memory_prefetch_workers,
            ) as prefetcher:
                eval_bundles = [prefetcher.get(i) for i in range(len(held))]
            packed_eval_bundles = _pack_prefetch_bundles(eval_bundles)
        result, _ = self.run(
            "evaluate",
            lambda: self.rank.evaluate(
                held, positions, observer, prefetch_bundles=eval_bundles
            ),
            [(held, packed_eval_bundles)] * len(self.replicas),
        )
        return result

    def evaluate_grmc(
        self,
        grmc_runner: Any,
        *,
        step: int,
        tokens_seen: int,
    ) -> Any:
        """Run GRMC telemetry probes across all sharded ranks in lockstep."""
        from klab.grmc.runner import build_grmc_prefetch_bundles

        assert self.rank is not None
        grmc_runner.notify_step(step)
        algo_in_cpu = grmc_runner.algo_batch[0].detach().cpu()
        algo_tgt_cpu = grmc_runner.algo_batch[1].detach().cpu()
        fact_in_cpu = grmc_runner.fact_batch[0].detach().cpu()
        fact_tgt_cpu = grmc_runner.fact_batch[1].detach().cpu()

        tiered_store = tiered_nvme_store_of(self.rank.model)
        local_bundles: dict[str, dict[str, PortPrefetchBundle]] | None = None
        packed_keys: list[str] | None = None
        packed_list: Any = None
        if tiered_store is not None:
            local_bundles = build_grmc_prefetch_bundles(
                self.rank.model,
                tiered_store,
                grmc_runner.config,
                (algo_in_cpu, algo_tgt_cpu),
                (fact_in_cpu, fact_tgt_cpu),
            )
            packed_keys = list(local_bundles.keys())
            packed_list = _pack_prefetch_bundles(
                [local_bundles[k] for k in packed_keys]
            )

        packed_batches = (
            _pack_tensor(algo_in_cpu),
            _pack_tensor(algo_tgt_cpu),
            _pack_tensor(fact_in_cpu),
            _pack_tensor(fact_tgt_cpu),
        )
        meta = (
            int(step),
            int(tokens_seen),
            int(grmc_runner.seq_len),
            packed_keys,
            packed_list,
        )
        grmc_runner._suppress_slot_observer = True
        try:
            snap, _ = self.run(
                "grmc_probe",
                lambda: self.rank.evaluate_grmc(
                    (algo_in_cpu, algo_tgt_cpu),
                    (fact_in_cpu, fact_tgt_cpu),
                    step=step,
                    tokens_seen=tokens_seen,
                    seq_len=grmc_runner.seq_len,
                    slot_tracker=grmc_runner.slot_tracker,
                    prefetch_bundles=local_bundles,
                ),
                [(packed_batches, meta)] * len(self.replicas),
            )
            return snap
        finally:
            grmc_runner._suppress_slot_observer = False

    def gather_grmc_slot_state(self, grmc_runner: Any) -> dict[str, Any]:
        assert self.rank is not None
        gathered, _ = self.run(
            "grmc_save",
            lambda: self.rank.gather_grmc_slot_state(grmc_runner.slot_tracker),
        )
        return gathered

    def restore_grmc_slot_state(
        self,
        pools_state: dict[str, Any],
        current_step: int,
        grmc_runner: Any,
    ) -> None:
        assert self.rank is not None
        pools = dict(sparse_row_adagrad_pools(self.rank.model))
        per_rank_payloads: list[dict[str, dict[str, Any]]] = [
            {} for _ in range(self.world_size)
        ]
        for name, pool in pools.items():
            entry = pools_state.get(name)
            if not isinstance(entry, dict):
                continue
            saved_c = entry.get("counts")
            saved_l = entry.get("last_step")
            decay = int(entry.get("last_decay_step", 0))
            if not isinstance(saved_c, torch.Tensor) or not isinstance(
                saved_l, torch.Tensor
            ):
                continue
            for r in range(self.world_size):
                start = r * pool.rows_per_rank
                end = min(pool.total_slots, start + pool.rows_per_rank)
                local_rows = max(1, end - start)
                rc = torch.zeros((1 + local_rows,), dtype=torch.int64)
                rl = torch.zeros((1 + local_rows,), dtype=torch.int32)
                if end > start and saved_c.numel() == 1 + pool.total_slots:
                    rc[1 : 1 + (end - start)].copy_(saved_c[1 + start : 1 + end])
                    rl[1 : 1 + (end - start)].copy_(saved_l[1 + start : 1 + end])
                elif r == 0 and saved_c.numel() == 1 + local_rows:
                    rc.copy_(saved_c)
                    rl.copy_(saved_l)
                per_rank_payloads[r][name] = {
                    "counts": rc if r == 0 else _pack_tensor(rc),
                    "last_step": rl if r == 0 else _pack_tensor(rl),
                    "last_decay_step": decay,
                }
        self.run(
            "grmc_restore",
            lambda: self.rank.restore_grmc_slot_state(
                per_rank_payloads[0], current_step, grmc_runner.slot_tracker
            ),
            [
                (per_rank_payloads[r], int(current_step))
                for r in range(1, self.world_size)
            ],
        )

    def weights(self) -> dict[str, torch.Tensor]:
        assert self.rank is not None
        gathered, _ = self.run("weights", self.rank.gather_weights)
        return gathered

    def optimizer_state(self) -> dict[str, Any]:
        assert self.rank is not None
        local, replies = self.run("optimizer", self.rank.gather_optimizer_state)
        if not self.rank._whole_param_zero:
            return local
        merged: dict[int, dict[str, Any]] = {}
        for part in (local, *replies):
            for index, slots in part["state"].items():
                merged[index] = {
                    key: _unpack_tensor(value) for key, value in slots.items()
                }
        result: dict[str, Any] = {
            "state": merged,
            "param_groups": local["param_groups"],
        }
        if "sparse_adagrad" in local:
            result["sparse_adagrad"] = local["sparse_adagrad"]
        return result

    def _restore_sparse_adagrad(self, sparse_state: dict[str, Any]) -> None:
        assert self.rank is not None
        pools = dict(sparse_row_adagrad_pools(self.rank.model))
        engram_tables = dict(sparse_device_engram_tables(self.rank.model))
        expected_names = set(pools) | set(engram_tables)
        if set(sparse_state) != expected_names:
            raise ValueError(
                "saved sparse Adagrad pool names differ from the live model: "
                f"saved={sorted(sparse_state)}, live={sorted(expected_names)}"
            )
        for name in sorted(sparse_state):
            entry = sparse_state[name]
            step = int(entry["step"])
            full = entry["row_sum_sq"].detach().cpu().contiguous()
            if full.dtype != torch.float32 or full.ndim != 1:
                raise ValueError(f"invalid sparse Adagrad row_sum_sq for {name!r}")
            if not bool(torch.isfinite(full).all()) or bool((full < 0).any()):
                raise ValueError(
                    f"checkpoint sparse Adagrad state for {name!r} is invalid"
                )
            if name in engram_tables:
                packed_full = _pack_tensor(full)
                mine, theirs = self.run(
                    "restore_sparse",
                    lambda name=name, step=step, piece=full: (
                        self.rank.restore_sparse_pool(name, step, piece, -1)
                    ),
                    [(name, step, packed_full, -1) for _ in range(1, self.world_size)],
                )
                expected_cs = _checksum(full)
                if any(cs != expected_cs for cs in (mine, *theirs)):
                    raise ValueError(
                        f"restored sparse Adagrad state for {name!r} differs from checkpoint"
                    )
                continue
            total_slots = full.shape[0]
            rows_per_rank = math.ceil(total_slots / self.world_size)
            slices = []
            offsets = []
            for r in range(self.world_size):
                start = r * rows_per_rank
                end = min(total_slots, start + rows_per_rank)
                slices.append(full[start:end])
                offsets.append(start)
            mine, theirs = self.run(
                "restore_sparse",
                lambda name=name, step=step, piece=slices[0]: (
                    self.rank.restore_sparse_pool(name, step, piece, 0)
                ),
                [
                    (name, step, _pack_tensor(slices[r]), offsets[r])
                    for r in range(1, self.world_size)
                ],
            )
            if (sum([mine, *theirs]) & _CHECKSUM_MASK) != _checksum(full):
                raise ValueError(
                    f"restored sparse Adagrad state for {name!r} differs from checkpoint"
                )

    def restore_optimizer_state(self, state: dict[str, Any]) -> None:
        """Hand every rank its part of each entry of ``state``; no collective runs.

        A sharded tensor is cut on the host and each rank gets only its own slice, as
        bytes over its pipe, so nothing is sent or copied to a device that the rank
        does not keep and at most one tensor is in flight. Each rank answers with the
        checksum of what it holds; they must add up to the checkpoint tensor's.
        """
        assert self.rank is not None
        workers = len(self.replicas)
        parameters = self.rank._restore_parameters()
        if self.rank._whole_param_zero:
            for index in sorted(state["state"]):
                owner = self.rank._owner_of_index(index)
                slots = state["state"][index]
                for key in sorted(slots):
                    value = slots[key]
                    if not isinstance(value, torch.Tensor):
                        self.run(
                            "restore_slot",
                            lambda index=index, key=key, value=value, owner=owner: (
                                self.rank.restore_slot(
                                    index, key, value if owner == 0 else None
                                )
                            ),
                            [
                                (index, key, value if owner == rank else None)
                                for rank in range(1, self.world_size)
                            ],
                        )
                        continue
                    value = value.detach().cpu()
                    if value.is_floating_point() and not bool(
                        torch.isfinite(value).all()
                    ):
                        raise ValueError(
                            f"checkpoint optimizer state {key!r} of parameter {index} "
                            "is non-finite; it cannot be restored"
                        )
                    packed = _pack_tensor(value)
                    offset = 0 if value.ndim > 0 else None
                    mine, theirs = self.run(
                        "restore_slot",
                        lambda index=index, key=key, value=value, owner=owner, offset=offset: (
                            self.rank.restore_slot(
                                index, key, value if owner == 0 else None, offset
                            )
                        ),
                        [
                            (
                                index,
                                key,
                                packed if owner == rank else None,
                                offset if owner == rank else None,
                            )
                            for rank in range(1, self.world_size)
                        ],
                    )
                    if offset is not None:
                        received = [c for c in (mine, *theirs) if c is not None]
                        if len(received) != 1 or received[0] != _checksum(value):
                            raise ValueError(
                                f"restored optimizer state {key!r} of parameter {index} differs "
                                "from the checkpoint: owner state did not arrive intact"
                            )
            self.run(
                "restore_finish",
                lambda: self.rank.restore_finish(state["param_groups"]),
                [(state["param_groups"],)] * workers,
            )
            if "sparse_adagrad" in state:
                self._restore_sparse_adagrad(state["sparse_adagrad"])
            return
        for index in sorted(state["state"]):
            slots = state["state"][index]
            for key in sorted(slots):
                value = slots[key]
                if not isinstance(value, torch.Tensor):
                    self.run(
                        "restore_slot",
                        lambda index=index, key=key, value=value: (
                            self.rank.restore_slot(index, key, value)
                        ),
                        [(index, key, value)] * workers,
                    )
                    continue
                value = value.detach().cpu()
                if value.is_floating_point() and not bool(torch.isfinite(value).all()):
                    raise ValueError(
                        f"checkpoint optimizer state {key!r} of parameter {index} "
                        "is non-finite; it cannot be restored"
                    )
                slices = _shard_slices(value, parameters[index], self.world_size)
                if slices is None:
                    # Bytes, not a tensor: pickling a tensor moves its storage into
                    # shared memory, and a step count sent that way would be the
                    # primary's own (the worker would increment it).
                    packed = _pack_tensor(value)
                    self.run(
                        "restore_slot",
                        lambda index=index, key=key, value=value: (
                            self.rank.restore_slot(index, key, value)
                        ),
                        [(index, key, packed)] * workers,
                    )
                    continue
                offsets, start = [], 0
                for piece in slices:
                    offsets.append(start)
                    start += piece.numel()
                mine, theirs = self.run(
                    "restore_slot",
                    lambda index=index, key=key, piece=slices[0]: (
                        self.rank.restore_slot(index, key, piece, 0)
                    ),
                    [
                        (index, key, _pack_tensor(slices[rank]), offsets[rank])
                        for rank in range(1, self.world_size)
                    ],
                )
                if (sum([mine, *theirs]) & _CHECKSUM_MASK) != _checksum(value):
                    raise ValueError(
                        f"restored optimizer state {key!r} of parameter {index} differs "
                        "from the checkpoint: a shard did not arrive intact"
                    )
        self.run(
            "restore_finish",
            lambda: self.rank.restore_finish(state["param_groups"]),
            [(state["param_groups"],)] * workers,
        )
        if "sparse_adagrad" in state:
            self._restore_sparse_adagrad(state["sparse_adagrad"])

    def close(self) -> None:
        stop_replica_processes(self.replicas)
        self.replicas = []
        if self.rank is not None:
            self.rank.close()
            self.rank = None
