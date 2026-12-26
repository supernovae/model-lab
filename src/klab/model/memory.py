"""Local causal token n-gram memory adapter."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from klab.address_hash import (
    engram_address_finish,
    engram_address_step,
    engram_multipliers,
    validate_engram_table_sizes,
)
from klab.model.engram_observation import EngramObservation, active_engram_observer
from klab.model.norm import RMSNorm

if TYPE_CHECKING:
    from klab.config.models import ModelConfig


@dataclass(frozen=True)
class MemoryDiagnostics:
    lookup_count: Tensor
    unique_addresses: Tensor
    collision_count: Tensor
    bucket_reuse_rate: Tensor
    table_utilization: Tensor
    maximum_address_fraction: Tensor
    gate_mean: Tensor
    value_norm: Tensor
    hidden_norm: Tensor
    streams: tuple[MemoryDiagnostics, ...] = ()
    document_scoped: bool = False


def _diagnostics(
    addresses: Tensor,
    gate: Tensor,
    values: Tensor,
    hidden: Tensor,
    table_size: int,
    position_mask: Tensor | None = None,
) -> MemoryDiagnostics:
    if position_mask is not None:
        # Sort within each document, with out-of-range IDs marking padding.
        # Unlike a histogram, the working shape depends on tokens, not table size.
        weights = position_mask.to(torch.float32)
        if addresses.shape[1]:
            ordered = (
                torch.where(position_mask, addresses, table_size).sort(dim=-1).values
            )
            valid = ordered < table_size
            starts = valid & F.pad(
                ordered[:, 1:] != ordered[:, :-1], (1, 0), value=True
            )
            positions = torch.arange(addresses.shape[1], device=addresses.device)
            last_start = torch.where(starts, positions, 0).cummax(dim=-1).values
            per_row_unique = starts.sum(dim=-1)
            per_row_max = torch.where(valid, positions - last_start + 1, 0).amax(dim=-1)
        else:
            per_row_unique = addresses.new_zeros(addresses.shape[0], dtype=torch.long)
            per_row_max = per_row_unique
        lookups = weights.sum()
        unique = per_row_unique.sum()
        collisions = lookups - unique
        denominator = lookups.clamp_min(1)
        lengths = weights.sum(-1)
        return MemoryDiagnostics(
            document_scoped=True,
            lookup_count=lookups.detach(),
            unique_addresses=unique.detach(),
            collision_count=collisions.detach(),
            bucket_reuse_rate=(collisions / denominator).detach(),
            table_utilization=(
                (per_row_unique * lengths).sum() / denominator / table_size
            ).detach(),
            maximum_address_fraction=(per_row_max.sum() / denominator).detach(),
            gate_mean=((gate.squeeze(-1) * weights).sum() / denominator).detach(),
            value_norm=((values.norm(dim=-1) * weights).sum() / denominator).detach(),
            hidden_norm=((hidden.norm(dim=-1) * weights).sum() / denominator).detach(),
        )
    if table_size > 65_536:
        flat = addresses.flatten()
        lookup_count = torch.full(
            (), flat.numel(), dtype=torch.long, device=addresses.device
        )
        if flat.numel() > 0:
            _, unique_counts = torch.unique(flat, return_counts=True)
            unique = torch.tensor(
                unique_counts.numel(), dtype=torch.long, device=addresses.device
            )
            max_count = unique_counts.max().float()
        else:
            unique = torch.zeros((), dtype=torch.long, device=addresses.device)
            max_count = torch.zeros((), dtype=torch.float32, device=addresses.device)
        collisions = lookup_count - unique
        denominator = lookup_count.clamp_min(1)
        return MemoryDiagnostics(
            lookup_count=lookup_count.detach(),
            unique_addresses=unique.detach(),
            collision_count=collisions.detach(),
            bucket_reuse_rate=(collisions.float() / denominator).detach(),
            table_utilization=(unique.float() / table_size).detach(),
            maximum_address_fraction=(max_count / denominator).detach(),
            gate_mean=gate.mean().detach(),
            value_norm=values.norm(dim=-1).mean().detach(),
            hidden_norm=hidden.norm(dim=-1).mean().detach(),
        )
    counts = torch.bincount(addresses.flatten(), minlength=table_size)
    lookup_count = torch.full(
        (), addresses.numel(), dtype=torch.long, device=addresses.device
    )
    unique = (counts > 0).sum()
    collisions = lookup_count - unique
    denominator = lookup_count.clamp_min(1)
    return MemoryDiagnostics(
        lookup_count=lookup_count.detach(),
        unique_addresses=unique.detach(),
        collision_count=collisions.detach(),
        bucket_reuse_rate=(collisions.float() / denominator).detach(),
        table_utilization=(unique.float() / table_size).detach(),
        maximum_address_fraction=(counts.max().float() / denominator).detach(),
        gate_mean=gate.mean().detach(),
        value_norm=values.norm(dim=-1).mean().detach(),
        hidden_norm=hidden.norm(dim=-1).mean().detach(),
    )


class ContextKeyGate(nn.Module):
    """Engram equation (4) logits; sigmoid is applied by the memory adapter."""

    def __init__(
        self, hidden_dim: int, eps: float, transform: str = "identity"
    ) -> None:
        super().__init__()
        self.query_norm = RMSNorm(hidden_dim, eps)
        self.key_norm = RMSNorm(hidden_dim, eps)
        self.scale = hidden_dim**-0.5
        self.transform = transform

    def forward(self, hidden: Tensor, key: Tensor) -> Tensor:
        query = self.query_norm(hidden).float()
        normalized_key = self.key_norm(key).float()
        logits = (query * normalized_key).sum(dim=-1, keepdim=True) * self.scale
        if self.transform == "signed_sqrt":
            logits = logits.abs().clamp_min(1e-6).sqrt() * logits.sign()
        return logits.to(hidden.dtype)


class TokenNgramMemory(nn.Module):
    """Map causal token-ID suffixes into trainable memory values."""

    def __init__(
        self,
        hidden_dim: int,
        table_size: int,
        ngram_size: int,
        value_dim: int,
        ngram_orders: tuple[int, ...] = (),
        hash_heads: int = 1,
        norm_eps: float = 1e-6,
        conv_kernel_size: int = 0,
        table_sizes: tuple[int, ...] = (),
        hash_seed: int = 0,
        token_mapping: tuple[int, ...] | None = None,
        vocab_size: int | None = None,
        layer_id: int = 0,
        padding_token_id: int = 0,
        boundary_token_ids: tuple[int, ...] = (),
        skip_address_token_ids: tuple[int, ...] = (),
        gate_transform: str = "identity",
        *,
        sparse_row_adagrad: bool = False,
        sparse_lr_multiplier: float = 5.0,
        sparse_weight_decay: float = 0.0,
        tiered_nvme: bool = False,
        port_key: str = "memory",
    ) -> None:
        super().__init__()
        self.table_size = table_size
        self.ngram_size = ngram_size
        self.ngram_orders = ngram_orders or (ngram_size,)
        self.hash_heads = hash_heads
        self.value_dim = value_dim
        self.vocab_size = vocab_size
        self.padding_token_id = padding_token_id
        self.port_key = port_key
        self.tiered_nvme = tiered_nvme
        self.sparse_row_adagrad = sparse_row_adagrad
        self.padding_id = (
            token_mapping[padding_token_id]
            if token_mapping is not None
            else padding_token_id
        )
        self.boundary_ids: tuple[int, ...] = tuple(
            sorted(
                {
                    (token_mapping[token_id] if token_mapping is not None else token_id)
                    for token_id in boundary_token_ids
                }
            )
        )
        self.skip_address_ids: tuple[int, ...] = tuple(
            sorted(
                {
                    (token_mapping[token_id] if token_mapping is not None else token_id)
                    for token_id in skip_address_token_ids
                }
            )
        )
        streams = len(self.ngram_orders) * hash_heads
        self.table_sizes = validate_engram_table_sizes(table_sizes, streams)
        if self.table_sizes[0] != table_size or vocab_size is None:
            raise ValueError(
                "token memory requires vocabulary and matching first table size"
            )
        # Fixed original-vocabulary bound isolates mapping ablations.
        self.multipliers = engram_multipliers(
            hash_seed, max(self.ngram_orders), vocab_size, layer_id=layer_id
        )
        self.register_buffer(
            "token_mapping",
            None
            if token_mapping is None
            else torch.tensor(token_mapping, dtype=torch.long),
            persistent=False,
        )

        self.conv_history_length = max(self.ngram_orders) * max(conv_kernel_size - 1, 0)
        self.conv = (
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                conv_kernel_size,
                groups=hidden_dim,
                dilation=max(self.ngram_orders),
                bias=False,
            )
            if conv_kernel_size
            else None
        )
        self.conv_norm = RMSNorm(hidden_dim, norm_eps) if conv_kernel_size else None
        self._tiered_store: Any = None
        self._tiered_stream_offset: int = 0
        self._tiered_grad_sink: Any = None
        if tiered_nvme:
            # Zero GPU/RAM table allocation: weights live in the shared
            # TieredNVMeEngramStore (bounded Zipfian Hot Cache + O_DIRECT NVMe).
            self.table = None  # type: ignore[assignment]
            self.extra_tables = nn.ModuleList()
        elif sparse_row_adagrad:
            from klab.model.engram_nvme import SparseDeviceEngramTable

            self.table = SparseDeviceEngramTable(  # type: ignore[assignment]
                table_size,
                value_dim,
                lr_multiplier=sparse_lr_multiplier,
                weight_decay=sparse_weight_decay,
            )
            self.extra_tables = nn.ModuleList(
                SparseDeviceEngramTable(
                    size,
                    value_dim,
                    lr_multiplier=sparse_lr_multiplier,
                    weight_decay=sparse_weight_decay,
                )
                for size in self.table_sizes[1:]
            )
        else:
            self.table = nn.Embedding(table_size, value_dim)
            self.extra_tables = nn.ModuleList(
                nn.Embedding(size, value_dim) for size in self.table_sizes[1:]
            )
        concatenated_dim = value_dim * len(self.ngram_orders) * hash_heads
        self.output = nn.Linear(concatenated_dim, hidden_dim, bias=False)
        self.key = nn.Linear(concatenated_dim, hidden_dim, bias=False)
        self.gate = ContextKeyGate(hidden_dim, norm_eps, gate_transform)
        self.last_diagnostics: MemoryDiagnostics | None = None

    def _shifted_inputs(self, input_ids: Tensor, max_order: int) -> list[Tensor]:
        if self.token_mapping is not None:
            input_ids = self.token_mapping[input_ids]
        batch, length = input_ids.shape
        if length == 0:
            return [input_ids] * max_order
        if self.skip_address_ids:
            device = input_ids.device
            is_skip = torch.zeros_like(input_ids, dtype=torch.bool)
            for sid in self.skip_address_ids:
                is_skip |= input_ids == sid
            pos = (
                torch.arange(length, device=device, dtype=torch.long)
                .unsqueeze(0)
                .expand(batch, length)
            )
            neg_one = torch.full_like(pos, -1)
            non_skip_pos = torch.where(~is_skip, pos, neg_one)
            last_non_skip = torch.cummax(non_skip_pos, dim=1).values
            last_boundary_before = neg_one
            if self.boundary_ids:
                is_boundary = torch.zeros_like(input_ids, dtype=torch.bool)
                for bid in self.boundary_ids:
                    is_boundary |= input_ids == bid
                boundary_pos = torch.where(is_boundary, pos, neg_one)
                last_boundary = torch.cummax(boundary_pos, dim=1).values
                last_boundary_before = torch.full_like(pos, -1)
                if length > 1:
                    last_boundary_before[:, 1:] = last_boundary[:, :-1]
            shifts = [torch.where(is_skip, self.padding_id, input_ids)]
            if max_order > 1:
                idx_1 = torch.full_like(pos, -1)
                if length > 1:
                    idx_1[:, 1:] = last_non_skip[:, :-1]
                prev = idx_1
                for offset in range(1, max_order):
                    if offset > 1:
                        prev = torch.where(
                            prev >= 0, idx_1.gather(1, prev.clamp_min(0)), neg_one
                        )
                    valid = (~is_skip) & (prev > last_boundary_before)
                    gathered = input_ids.gather(1, prev.clamp_min(0))
                    shifts.append(torch.where(valid, gathered, self.padding_id))
            return shifts
        shifts = [input_ids]
        if self.boundary_ids:
            is_boundary = torch.zeros_like(input_ids, dtype=torch.bool)
            for bid in self.boundary_ids:
                is_boundary |= input_ids == bid
        else:
            is_boundary = None
        crossed = (
            torch.zeros_like(input_ids, dtype=torch.bool)
            if is_boundary is not None
            else None
        )
        for offset in range(1, max_order):
            shifted = torch.full_like(input_ids, self.padding_id)
            if offset < length:
                shifted[:, offset:] = input_ids[:, :-offset]
                if is_boundary is not None and crossed is not None:
                    # A boundary at position t - offset breaks every shift >= offset.
                    step_boundary = torch.zeros_like(is_boundary)
                    step_boundary[:, offset:] = is_boundary[:, :-offset]
                    crossed = crossed | step_boundary
                    shifted = torch.where(crossed, self.padding_id, shifted)
            shifts.append(shifted)
        return shifts

    def _addresses_from_shifts(
        self, shifts: list[Tensor], order: int, seed: int
    ) -> Tensor:
        base = shifts[0]
        stream = self.ngram_orders.index(order) * self.hash_heads + seed
        address = torch.zeros_like(base, dtype=torch.long)
        for offset in range(order):
            address = engram_address_step(
                address, shifts[offset], self.multipliers[offset]
            )
        return engram_address_finish(address, self.table_sizes[stream])

    def addresses(
        self, input_ids: Tensor, order: int | None = None, seed: int = 0
    ) -> Tensor:
        """Hash only IDs at or before each position for one order/hash head."""
        order = self.ngram_size if order is None else order
        shifts = self._shifted_inputs(input_ids, order)
        return self._addresses_from_shifts(shifts, order, seed)

    def _all_addresses(self, input_ids: Tensor) -> list[Tensor]:
        shifts = self._shifted_inputs(input_ids, max(self.ngram_orders))
        return [
            self._addresses_from_shifts(shifts, order, head)
            for order in self.ngram_orders
            for head in range(self.hash_heads)
        ]

    def _tiered_lookup(
        self,
        hidden: Tensor,
        addresses: list[Tensor],
        lookup_timer: EngramObservation | None = None,
    ) -> tuple[Tensor, list[Tensor]]:
        from klab.model.engram_nvme import (
            _TieredLookupAutograd,
            current_engram_prefetch,
        )

        bundle = current_engram_prefetch(self.port_key)
        device = hidden.device
        if bundle is not None:
            # Wait on secondary H2D DMA stream event when double-buffered on device,
            # otherwise copy pinned host buffers asynchronously.
            if (
                bundle.ready_event is not None
                and bundle.unique_vectors.device == device
            ):
                backend_mod = getattr(torch, device.type, None)
                if backend_mod is not None and hasattr(backend_mod, "current_stream"):
                    cur_stream = backend_mod.current_stream(device)
                    cur_stream.wait_event(bundle.ready_event)
                    bundle.unique_vectors.record_stream(cur_stream)
                    bundle.inverse_maps.record_stream(cur_stream)
                unique_dev = bundle.unique_vectors
                inv_dev = bundle.inverse_maps
            else:
                unique_dev = bundle.unique_vectors.to(device, non_blocking=True)
                inv_dev = bundle.inverse_maps.to(device, non_blocking=True)
            unique_gids_cpu = bundle.unique_global_ids
        else:
            if self._tiered_store is None:
                raise RuntimeError(
                    "tiered_nvme Engram lookup requires an active store or prefetched bundle"
                )
            global_parts = [
                addr.detach().to(device="cpu", dtype=torch.int64)
                + int(
                    self._tiered_store.stream_offsets[self._tiered_stream_offset + idx]
                )
                for idx, addr in enumerate(addresses)
            ]
            stacked = torch.stack(global_parts, dim=0)
            unique_gids_cpu, inverse = torch.unique(
                stacked.reshape(-1), sorted=True, return_inverse=True
            )
            started = (
                lookup_timer.begin_cpu_lookup() if lookup_timer is not None else None
            )
            unique_cpu = self._tiered_store.fetch_unique_rows(
                unique_gids_cpu, pin_memory=(device.type in {"cuda", "xpu"})
            )
            if lookup_timer is not None:
                lookup_timer.end_cpu_lookup(started)
            unique_dev = unique_cpu.to(device, non_blocking=True)
            inv_dev = inverse.reshape(
                len(addresses), hidden.shape[0], hidden.shape[1]
            ).to(device, non_blocking=True)

        sink = (
            self._tiered_grad_sink
            if self._tiered_grad_sink is not None
            else (
                self._tiered_store.record_sparse_grad
                if self._tiered_store is not None
                else None
            )
        )
        store_trainable = (
            self._tiered_store.sparse_trainable
            if self._tiered_store is not None
            else True
        )
        if torch.is_grad_enabled() and sink is not None and store_trainable:
            unique_dev = unique_dev.detach().requires_grad_(True)
            concatenated = _TieredLookupAutograd.apply(
                unique_dev, inv_dev, unique_gids_cpu, sink
            )
        else:
            gathered = F.embedding(inv_dev, unique_dev)
            concatenated = gathered.permute(1, 2, 0, 3).reshape(
                hidden.shape[0],
                hidden.shape[1],
                len(addresses) * self.value_dim,
            )
        concatenated = concatenated.to(hidden.dtype)
        retrieved = list(torch.split(concatenated, self.value_dim, dim=-1))
        return concatenated, retrieved

    def _apply_addresses(
        self,
        hidden: Tensor,
        addresses: list[Tensor],
        history: Tensor | None = None,
        position_mask: Tensor | None = None,
        observation_shifts: list[Tensor] | None = None,
        record_diagnostics: bool = True,
    ) -> tuple[Tensor, Tensor | None]:
        observer = (
            active_engram_observer.get() if observation_shifts is not None else None
        )
        lookup_timer = (
            observer
            if observer is not None
            and observer.measure_lookup_latency
            and hidden.device.type == "cpu"
            else None
        )
        if self.tiered_nvme:
            concatenated, retrieved = self._tiered_lookup(
                hidden, addresses, lookup_timer
            )
        else:
            tables = (self.table, *self.extra_tables)
            started = (
                lookup_timer.begin_cpu_lookup() if lookup_timer is not None else None
            )
            retrieved = [
                table(address) for table, address in zip(tables, addresses, strict=True)
            ]
            if lookup_timer is not None:
                lookup_timer.end_cpu_lookup(started)
            concatenated = torch.cat(retrieved, dim=-1)
            if concatenated.dtype != hidden.dtype:
                concatenated = concatenated.to(hidden.dtype)
        values = self.output(concatenated)
        gate = torch.sigmoid(self.gate(hidden, self.key(concatenated)))
        if observer is not None:
            observer.record(self, observation_shifts, addresses, gate, position_mask)
        if record_diagnostics:
            stream_diagnostics = tuple(
                _diagnostics(address, gate, value, hidden, size, position_mask)
                for address, value, size in zip(
                    addresses, retrieved, self.table_sizes, strict=True
                )
            )
            if position_mask is not None:
                combined = stream_diagnostics
                first = combined[0]
                weights = position_mask.to(torch.float32)
                self.last_diagnostics = replace(
                    first,
                    lookup_count=sum(d.lookup_count for d in combined),
                    unique_addresses=sum(d.unique_addresses for d in combined),
                    collision_count=sum(d.collision_count for d in combined),
                    bucket_reuse_rate=torch.stack(
                        [d.bucket_reuse_rate for d in combined]
                    ).mean(),
                    table_utilization=sum(
                        d.table_utilization * size
                        for d, size in zip(combined, self.table_sizes, strict=True)
                    )
                    / sum(self.table_sizes),
                    maximum_address_fraction=torch.stack(
                        [d.maximum_address_fraction for d in combined]
                    ).mean(),
                    value_norm=(
                        (values.norm(dim=-1) * weights).sum()
                        / weights.sum().clamp_min(1)
                    ).detach(),
                    streams=stream_diagnostics,
                )
            else:
                self.last_diagnostics = replace(
                    _diagnostics(
                        torch.cat(
                            [
                                address.flatten() + sum(self.table_sizes[:index])
                                for index, address in enumerate(addresses)
                            ]
                        ),
                        gate,
                        values,
                        hidden,
                        sum(self.table_sizes),
                    ),
                    streams=stream_diagnostics,
                )
        gated = gate * values
        next_history = None
        if self.conv is not None:
            normalized = self.conv_norm(gated)
            if history is None:
                history = normalized.new_zeros(
                    (hidden.shape[0], self.conv_history_length, hidden.shape[-1])
                )
            expected = (hidden.shape[0], self.conv_history_length, hidden.shape[-1])
            if (
                history.shape != expected
                or history.device != normalized.device
                or history.dtype != normalized.dtype
            ):
                raise ValueError(
                    "memory convolution cache shape, device or dtype mismatch"
                )
            sequence = torch.cat((history, normalized), dim=1)
            refined = self.conv(sequence.transpose(1, 2)).transpose(1, 2)
            gated = gated + F.silu(refined)
            next_history = (
                sequence[:, -self.conv_history_length :].detach().clone()
                if self.conv_history_length
                else sequence[:, :0].detach().clone()
            )
        elif history is not None:
            raise ValueError("memory history supplied without convolution")
        return hidden + gated, next_history

    def forward(
        self, hidden: Tensor, input_ids: Tensor, *, position_mask: Tensor | None = None
    ) -> Tensor:
        return self._apply_addresses(
            hidden,
            self._all_addresses(input_ids),
            position_mask=position_mask,
            observation_shifts=(
                self._shifted_inputs(input_ids, max(self.ngram_orders))
                if active_engram_observer.get() is not None
                else None
            ),
        )[0]

    def forward_last(
        self,
        hidden: Tensor,
        history_ids: Tensor,
        convolution_history: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None]:
        """Apply causal n-gram memory to appended hidden states only.

        The bounded suffix retains exactly the token history each hash order
        needs, including the leading zero-padding semantics at a fresh context.
        """
        if hidden.shape[1] > history_ids.shape[1]:
            raise ValueError("n-gram history is shorter than appended hidden states")
        required = max(self.ngram_orders)
        suffix = (
            history_ids
            if self.skip_address_ids
            else history_ids[:, -max(required + hidden.shape[1] - 1, 1) :]
        )
        addresses = [
            address[:, -hidden.shape[1] :] for address in self._all_addresses(suffix)
        ]
        observation_shifts = (
            [
                shift[:, -hidden.shape[1] :]
                for shift in self._shifted_inputs(suffix, required)
            ]
            if active_engram_observer.get() is not None
            else None
        )
        return self._apply_addresses(
            hidden,
            addresses,
            convolution_history,
            observation_shifts=observation_shifts,
            record_diagnostics=False,
        )


def build_token_memory(
    model: ModelConfig, block_index: int | None = None
) -> TokenNgramMemory:
    """Construct token memory from its complete architecture-bound settings."""
    try:
        from klab.model.engram_nvme import current_engram_runtime

        runtime = current_engram_runtime() or {}
    except ImportError:
        runtime = {}

    sites = model.memory_block_sites
    block_index = sites[0] if block_index is None and sites else block_index
    if block_index is not None and block_index not in sites:
        raise ValueError("memory block is not a configured port")
    port = sites.index(block_index) if sites else 0
    streams = (len(model.memory_ngram_orders) or 1) * model.memory_hash_heads
    sizes = model.memory_table_sizes[port * streams : (port + 1) * streams]
    tiered = model.memory_storage == "tiered_nvme"
    sparse_device = bool(runtime.get("sparse_row_adagrad", False)) and not tiered
    port_key = "memory" if port == 0 else f"extra_memories.{block_index}"
    memory = TokenNgramMemory(
        model.hidden_dim,
        sizes[0] if sizes else model.memory_table_size,
        model.memory_ngram_size,
        model.memory_dim,
        model.memory_ngram_orders,
        model.memory_hash_heads,
        model.rms_norm_eps,
        model.memory_conv_kernel_size,
        table_sizes=sizes,
        hash_seed=model.memory_hash_seed,
        token_mapping=None
        if model.memory_token_mapping is None
        else model.memory_token_mapping.token_ids,
        vocab_size=model.vocab_size,
        layer_id=block_index or 0,
        padding_token_id=model.memory_padding_token_id,
        boundary_token_ids=model.memory_boundary_token_ids,
        skip_address_token_ids=model.memory_skip_address_token_ids,
        gate_transform=model.memory_gate_transform,
        sparse_row_adagrad=sparse_device,
        sparse_lr_multiplier=float(runtime.get("lr_multiplier", 5.0)),
        sparse_weight_decay=float(runtime.get("weight_decay", 0.0)),
        tiered_nvme=tiered,
        port_key=port_key,
    )
    if tiered:
        memory._tiered_store = runtime.get("tiered_store")
        memory._tiered_stream_offset = port * streams
    return memory


class ByteAddressMemory(nn.Module):
    """Apply precomputed causal byte addresses supplied by prepared data."""

    address_source = "bytes"

    def __init__(self, hidden_dim: int, table_size: int, value_dim: int) -> None:
        super().__init__()
        self.table_size = table_size
        self.table = nn.Embedding(table_size, value_dim)
        self.output = nn.Linear(value_dim, hidden_dim, bias=False)
        self.gate = nn.Linear(hidden_dim, 1, bias=False)
        self.last_diagnostics: MemoryDiagnostics | None = None

    def forward(self, hidden: Tensor, addresses: Tensor) -> Tensor:
        if addresses.shape != hidden.shape[:2]:
            raise ValueError("byte addresses must have shape [batch, sequence]")
        if addresses.dtype != torch.long:
            raise ValueError("byte addresses must be int64")
        if addresses.numel() and (
            addresses.min() < 0 or addresses.max() >= self.table_size
        ):
            raise ValueError("byte address is outside configured memory table")
        values = self.output(self.table(addresses))
        gate = torch.sigmoid(self.gate(hidden))
        self.last_diagnostics = _diagnostics(
            addresses, gate, values, hidden, self.table_size
        )
        return hidden + gate * values
