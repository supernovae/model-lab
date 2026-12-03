"""Torch-free schema, shard context, and lazy builder for ``ffn.ultramem_v2``.

Kept outside :mod:`klab.model` (whose package ``__init__`` imports Torch) so
configuration validation, ``klab inspect``, and component discovery stay
completely Torch-free in accordance with ``docs/components.md``.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

if TYPE_CHECKING:
    from torch import nn

    from klab.config.models import AttentionConfig, ModelConfig

_SHARD_CONTEXT: ContextVar[tuple[int, int, bool]] = ContextVar(
    "klab_ultramem_v2_shard", default=(0, 1, False)
)


@contextmanager
def ultramem_shard_context(
    rank: int, world_size: int, *, shared_inputs: bool = False
) -> Iterator[None]:
    """Scope UltraMemV2 value-table construction to one memory-parallel shard."""
    if world_size < 1 or not 0 <= rank < world_size:
        raise ValueError(
            f"invalid UltraMemV2 shard context: rank={rank}, world_size={world_size}"
        )
    token = _SHARD_CONTEXT.set((rank, world_size, shared_inputs))
    try:
        yield
    finally:
        _SHARD_CONTEXT.reset(token)


def current_ultramem_shard() -> tuple[int, int, bool]:
    """Return ``(rank, world_size, shared_inputs)`` for new UltraMemV2 pools."""
    return _SHARD_CONTEXT.get()


_DEVICE_MEMORY_FRACTIONS: dict[tuple[str, int], float] = {}


def record_device_memory_fraction(
    device_type: str, device_index: int | None, fraction: float
) -> None:
    """Record the per-process allocator cap fraction applied to an accelerator."""
    idx = 0 if device_index is None else int(device_index)
    _DEVICE_MEMORY_FRACTIONS[(device_type, idx)] = float(fraction)


def device_memory_fraction(
    device_type: str, device_index: int | None, *, default: float = 0.90
) -> float:
    """Return the configured allocator cap fraction for ``(device_type, idx)``."""
    idx = 0 if device_index is None else int(device_index)
    return _DEVICE_MEMORY_FRACTIONS.get((device_type, idx), default)


class UltraMemV2Params(BaseModel):
    """Strict parameters for the ``ffn.ultramem_v2`` Product-Key Memory block."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    num_heads: int = Field(default=2, strict=True, gt=0)
    key_dim: int = Field(default=64, strict=True, gt=0)
    num_subkeys: int = Field(default=2048, strict=True, gt=0)
    top_m: int = Field(default=32, strict=True, gt=0)
    top_k: int = Field(default=32, strict=True, gt=0)
    tucker_rank: int = Field(default=4, strict=True, gt=0)
    value_dim: int | None = Field(default=None, strict=True, gt=0)
    value_ratio: int = Field(default=2, strict=True, ge=1)
    shared_pool_group: str | None = None
    sparse_lr_multiplier: float = Field(default=1.0, ge=0.0)
    adagrad_eps: float = Field(default=1e-8, gt=0.0)
    adagrad_init: float = Field(default=1e-6, gt=0.0)
    operator_mode: Literal["additive", "fast_weight"] = Field(
        default="additive", exclude_if=lambda value: value == "additive"
    )
    operator_rank: int = Field(
        default=8, strict=True, ge=1, le=128, exclude_if=lambda value: value == 8
    )
    abstain_gate: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def _validate_bounds(self) -> UltraMemV2Params:
        if self.top_m > self.num_subkeys:
            raise ValueError("ultramem_v2 top_m cannot exceed num_subkeys")
        if self.top_k > self.top_m * self.top_m:
            raise ValueError("ultramem_v2 top_k cannot exceed top_m * top_m")
        if self.shared_pool_group is not None and not self.shared_pool_group.strip():
            raise ValueError("ultramem_v2 shared_pool_group must be non-empty")
        if (
            self.operator_mode == "fast_weight"
            and self.value_dim is not None
            and self.value_dim < 4 * self.operator_rank
        ):
            raise ValueError(
                "ultramem_v2 fast_weight mode requires value_dim >= 4 * operator_rank (operator_code_dim >= 2)"
            )
        for field_name in ("sparse_lr_multiplier", "adagrad_eps", "adagrad_init"):
            if not math.isfinite(getattr(self, field_name)):
                raise ValueError(f"ultramem_v2 {field_name} must be finite")
        return self

    @property
    def uses_abstain_gate(self) -> bool:
        return bool(self.abstain_gate or self.operator_mode == "fast_weight")

    @property
    def total_slots(self) -> int:
        return self.num_subkeys * self.num_subkeys

    def resolved_value_dim(self, hidden_dim: int) -> int:
        if self.value_dim is not None:
            return self.value_dim
        return max(1, hidden_dim // self.value_ratio)

    def resolved_operator_code_dim(self, hidden_dim: int) -> int:
        dv = self.resolved_value_dim(hidden_dim)
        return max(1, dv // (2 * self.operator_rank))

    def resolved_operator_inner_dim(self, hidden_dim: int) -> int:
        return self.operator_rank * self.resolved_operator_code_dim(hidden_dim)

    def rows_per_rank(self, world_size: int) -> int:
        if world_size < 1:
            raise ValueError("world_size must be at least 1")
        return math.ceil(self.total_slots / world_size)


def build(
    model: ModelConfig,
    attention: AttentionConfig,
    params: UltraMemV2Params | dict[str, Any] | None,
) -> nn.Module:
    """Lazily import Torch and build one ``UltraMemV2FFN`` block."""
    del attention
    from klab.model.ultramem_v2 import UltraMemV2FFN

    parsed = (
        params
        if isinstance(params, UltraMemV2Params)
        else UltraMemV2Params.model_validate(dict(params or {}))
    )
    num_loops = (
        int(model.trunk_loop.num_loops)
        if getattr(model, "trunk_loop", None) is not None
        else 1
    )
    rank, world_size, shared_inputs = current_ultramem_shard()
    return UltraMemV2FFN(
        hidden_dim=model.hidden_dim,
        ffn_dim=model.ffn_dim,
        rms_norm_eps=model.rms_norm_eps,
        params=parsed,
        rank=rank,
        world_size=world_size,
        shared_inputs=shared_inputs,
        num_loops=num_loops,
    )
