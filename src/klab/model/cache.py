"""Ephemeral, bounded inference-only key/value cache contracts.

These plain dataclasses deliberately are not modules.  A cache is owned by one
``DenseLM`` instance and one request; it is never part of a state dict,
checkpoint, or reusable model state.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass(frozen=True)
class IncrementalCacheCapability:
    """Whether an attention implementation can decode from appended K/V state."""

    supported: bool
    reason: str | None = None
    # One attention layout name, or several joined by "+" for a per-layer schedule.
    backend: str | None = None


@dataclass
class AttentionKVCache:
    """Preallocated projected K/V storage for one attention layer."""

    key: Tensor
    value: Tensor
    length: int
    position: int
    # Per-layer state an attention keeps beside K/V, such as block summaries
    # and block selections for sparse attention.
    extra: dict[str, Tensor] = field(default_factory=dict)

    @property
    def capacity(self) -> int:
        return self.key.shape[2]

    @property
    def allocated_bytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (self.key, self.value, *self.extra.values())
        )

    def append(self, key: Tensor, value: Tensor, *, position: int) -> None:
        """Append projected values without reallocating or retaining autograd state."""
        if key.ndim != 4 or value.ndim != 4:
            raise ValueError(
                "projected K/V tensors must have shape [batch, heads, sequence, dim]"
            )
        if key.shape[:3] != value.shape[:3]:
            raise ValueError(
                "KV cache key/value batch, head, and sequence shapes differ"
            )
        if (
            key.shape[:2] != self.key.shape[:2]
            or value.shape[:2] != self.value.shape[:2]
        ):
            raise ValueError("KV cache batch/head shape does not match attention input")
        if (
            key.shape[-1] != self.key.shape[-1]
            or value.shape[-1] != self.value.shape[-1]
        ):
            raise ValueError("KV cache head dimensions do not match attention input")
        if key.device != self.key.device or value.device != self.value.device:
            raise ValueError("KV cache device does not match attention input")
        if key.dtype != self.key.dtype or value.dtype != self.value.dtype:
            raise ValueError("KV cache dtype does not match attention input")
        end = self.length + key.shape[2]
        if end > self.capacity:
            raise ValueError("KV cache capacity exceeded; rebuild the active context")
        self.key[:, :, self.length : end].copy_(key.detach())
        self.value[:, :, self.length : end].copy_(value.detach())
        self.length = end
        self.position = position

    def expand_batch(self, batch_size: int) -> AttentionKVCache:
        """Clone a batch-1 cache across ``batch_size`` independent candidate lanes."""
        if self.key.shape[0] != 1 or batch_size < 1:
            raise ValueError(
                "expand_batch requires a batch-1 cache and batch_size >= 1"
            )
        key = torch.empty(
            (batch_size, *self.key.shape[1:]),
            device=self.key.device,
            dtype=self.key.dtype,
        )
        value = torch.empty(
            (batch_size, *self.value.shape[1:]),
            device=self.value.device,
            dtype=self.value.dtype,
        )
        if self.length:
            key[:, :, : self.length].copy_(
                self.key[:, :, : self.length].expand(batch_size, -1, -1, -1)
            )
            value[:, :, : self.length].copy_(
                self.value[:, :, : self.length].expand(batch_size, -1, -1, -1)
            )
        extra: dict[str, Tensor] = {}
        for name, tensor in self.extra.items():
            if tensor.ndim == 0 or tensor.shape[0] != 1:
                raise ValueError(
                    f"cannot expand_batch extra cache tensor {name!r} with shape {tuple(tensor.shape)}"
                )
            extra[name] = tensor.repeat(batch_size, *([1] * (tensor.ndim - 1))).detach()
        return AttentionKVCache(
            key=key,
            value=value,
            length=self.length,
            position=self.position,
            extra=extra,
        )


@dataclass
class PointerKVCache:
    """Preallocated projected key and token-ID storage for ``CPLMPointerHead``."""

    key: Tensor
    token_ids: Tensor
    length: int = 0

    @property
    def capacity(self) -> int:
        return self.key.shape[1]

    @property
    def allocated_bytes(self) -> int:
        return (
            self.key.numel() * self.key.element_size()
            + self.token_ids.numel() * self.token_ids.element_size()
        )

    def append(self, key: Tensor, token_ids: Tensor) -> None:
        """Append normalized pointer keys and token IDs without reallocating."""
        if key.ndim != 3:
            raise ValueError(
                "pointer key tensor must have shape [batch, sequence, proj_dim]"
            )
        if token_ids.ndim != 2:
            raise ValueError(
                "pointer token_ids tensor must have shape [batch, sequence]"
            )
        if key.shape[:2] != token_ids.shape:
            raise ValueError(
                "pointer cache key/token_ids batch and sequence shapes differ"
            )
        if (
            key.shape[0] != self.key.shape[0]
            or token_ids.shape[0] != self.token_ids.shape[0]
        ):
            raise ValueError("pointer cache batch size does not match input")
        if key.shape[-1] != self.key.shape[-1]:
            raise ValueError("pointer cache proj_dim does not match input")
        if key.device != self.key.device or token_ids.device != self.token_ids.device:
            raise ValueError("pointer cache device does not match input")
        if key.dtype != self.key.dtype:
            raise ValueError("pointer cache key dtype does not match input")
        if token_ids.dtype != self.token_ids.dtype:
            raise ValueError("pointer cache token_ids dtype does not match input")
        end = self.length + key.shape[1]
        if end > self.capacity:
            raise ValueError(
                "pointer cache capacity exceeded; rebuild the active context"
            )
        self.key[:, self.length : end].copy_(key.detach())
        self.token_ids[:, self.length : end].copy_(token_ids.detach())
        self.length = end

    def expand_batch(self, batch_size: int) -> PointerKVCache:
        """Clone a batch-1 pointer cache across ``batch_size`` candidate lanes."""
        if self.key.shape[0] != 1 or batch_size < 1:
            raise ValueError(
                "expand_batch requires a batch-1 cache and batch_size >= 1"
            )
        key = torch.empty(
            (batch_size, self.capacity, self.key.shape[2]),
            device=self.key.device,
            dtype=self.key.dtype,
        )
        token_ids = torch.empty(
            (batch_size, self.capacity),
            device=self.token_ids.device,
            dtype=self.token_ids.dtype,
        )
        if self.length:
            key[:, : self.length].copy_(
                self.key[:, : self.length].expand(batch_size, -1, -1)
            )
            token_ids[:, : self.length].copy_(
                self.token_ids[:, : self.length].expand(batch_size, -1)
            )
        return PointerKVCache(key=key, token_ids=token_ids, length=self.length)


@dataclass
class GenerationCache:
    """Bounded request-local transformer state used only by autoregressive decoding."""

    layers: list[AttentionKVCache]
    input_ids: Tensor
    length: int
    capacity: int
    mode: str
    owner: object
    batch_size: int
    device: torch.device
    input_dtype: torch.dtype
    memory_history: Tensor | None = None
    memory_histories: dict[str, Tensor] = field(default_factory=dict)
    pointer: PointerKVCache | None = None

    @property
    def allocated_bytes(self) -> int:
        memory_bytes = (
            self.memory_history.numel() * self.memory_history.element_size()
            if self.memory_history is not None
            else 0
        )
        pointer_bytes = self.pointer.allocated_bytes if self.pointer is not None else 0
        return (
            self.input_ids.numel() * self.input_ids.element_size()
            + sum(layer.allocated_bytes for layer in self.layers)
            + memory_bytes
            + sum(
                value.numel() * value.element_size()
                for value in self.memory_histories.values()
            )
            + pointer_bytes
        )

    def append_input_ids(self, input_ids: Tensor) -> None:
        """Append request IDs into preallocated storage without a ``torch.cat`` copy."""
        if input_ids.ndim != 2 or input_ids.shape[0] != self.batch_size:
            raise ValueError("generation cache batch size does not match input_ids")
        if input_ids.device != self.device or input_ids.dtype != self.input_dtype:
            raise ValueError(
                "generation cache input IDs device or dtype does not match"
            )
        end = self.length + input_ids.shape[1]
        if end > self.capacity:
            raise ValueError(
                "generation cache capacity exceeded; rebuild the active context"
            )
        self.input_ids[:, self.length : end].copy_(input_ids.detach())
        self.length = end

    def rewind(
        self,
        length: int,
        *,
        memory_history: Tensor | None,
        memory_histories: dict[str, Tensor],
    ) -> None:
        """Drop appended positions, for a caller that fed tokens speculatively.

        Stored K/V and IDs past ``length`` become unused and are overwritten by
        the next append. Rolling memory state cannot be shortened, so the caller
        supplies the histories that belong to ``length``.
        """
        if type(length) is not int or not 0 <= length <= self.length:
            raise ValueError("rewind length must be within the cached positions")
        self.length = length
        for layer in self.layers:
            layer.length = length
            layer.position = length
        if self.pointer is not None:
            self.pointer.length = length
        self.memory_history = memory_history
        self.memory_histories = dict(memory_histories)

    def expand_batch(self, batch_size: int) -> GenerationCache:
        """Clone a batch-1 request cache across ``batch_size`` candidate lanes."""
        if self.batch_size != 1 or batch_size < 1:
            raise ValueError(
                "expand_batch requires a batch-1 cache and batch_size >= 1"
            )
        input_ids = torch.empty(
            (batch_size, self.capacity),
            device=self.device,
            dtype=self.input_dtype,
        )
        if self.length:
            input_ids[:, : self.length].copy_(
                self.input_ids[:, : self.length].expand(batch_size, -1)
            )
        memory_history = (
            self.memory_history.expand(batch_size, -1, -1).contiguous().detach()
            if self.memory_history is not None
            else None
        )
        memory_histories = {
            k: v.expand(batch_size, -1, -1).contiguous().detach()
            for k, v in self.memory_histories.items()
        }
        return GenerationCache(
            layers=[layer.expand_batch(batch_size) for layer in self.layers],
            input_ids=input_ids,
            length=self.length,
            capacity=self.capacity,
            mode=self.mode,
            owner=self.owner,
            batch_size=batch_size,
            device=self.device,
            input_dtype=self.input_dtype,
            memory_history=memory_history,
            memory_histories=memory_histories,
            pointer=(
                self.pointer.expand_batch(batch_size)
                if self.pointer is not None
                else None
            ),
        )
