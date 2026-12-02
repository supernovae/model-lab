"""Torch-free strict configuration schemas for DarkMatter hybrid architecture."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, model_validator

from klab.config.schema import StrictModel


class SubspaceBusConfig(StrictModel):
    """Orthogonal residual bus split (``d_work`` procedural vs ``d_mem`` memory I/O)."""

    enabled: bool = Field(default=False, strict=True)
    memory_fraction: float = Field(default=0.25, gt=0.0, lt=1.0, allow_inf_nan=False)

    def memory_dim(self, hidden_dim: int) -> int:
        raw = round(float(hidden_dim) * float(self.memory_fraction))
        aligned = max(8, (raw // 8) * 8)
        if aligned >= hidden_dim:
            aligned = max(1, hidden_dim // 4)
        return aligned

    def working_dim(self, hidden_dim: int) -> int:
        return int(hidden_dim) - self.memory_dim(hidden_dim)


class TrunkLoopConfig(StrictModel):
    """Shared-KV recurrent trunk looping across ``num_loops`` passes per block."""

    num_loops: Annotated[int, Field(default=1, strict=True, ge=1, le=16)]
    local_window_size: Annotated[int, Field(default=64, strict=True, ge=4, le=4096)]


class PointerCopyHeadConfig(StrictModel):
    """Lightweight Context Pointer-Copy LM (CPLM) readout bypass."""

    enabled: bool = Field(default=False, strict=True)
    proj_dim: Annotated[int, Field(default=128, strict=True, ge=16, le=1024)]
    max_window: Annotated[int, Field(default=1024, strict=True, ge=16, le=8192)]
    max_copy_prob: float = Field(default=0.50, gt=0.0, le=1.0, allow_inf_nan=False)
    query_block_size: Annotated[
        int,
        Field(
            default=512,
            strict=True,
            ge=16,
            le=4096,
            exclude_if=lambda value: value == 512,
        ),
    ]


class LatentJEPAHeadConfig(StrictModel):
    """Latent multi-step JEPA hidden-state predictor prior to ``W_head``."""

    enabled: bool = Field(default=False, strict=True)
    num_steps: Annotated[int, Field(default=3, strict=True, ge=1, le=8)]
    hidden_multiplier: float = Field(default=2.0, gt=0.0, le=8.0, allow_inf_nan=False)
    loss_weight: float = Field(default=0.10, ge=0.0, allow_inf_nan=False)

    def resolved_predictor_dim(self, hidden_dim: int) -> int:
        raw = round(float(hidden_dim) * float(self.hidden_multiplier))
        return max(32, (raw // 32) * 32)


class GradientRoutingConfig(StrictModel):
    """GradientValve compartmentalization and PKM abstention regularizer settings."""

    enabled: bool = Field(default=False, strict=True)
    mode: Literal["sidecar", "online_ngram"] = "sidecar"
    trunk_min_scale: float = Field(default=0.05, ge=0.0, le=1.0, allow_inf_nan=False)
    memory_min_scale: float = Field(default=0.15, ge=0.0, le=2.0, allow_inf_nan=False)
    memory_max_scale: float = Field(default=2.0, ge=0.1, le=10.0, allow_inf_nan=False)
    abstain_reg_weight: float = Field(
        default=0.02, ge=0.0, le=10.0, allow_inf_nan=False
    )

    @model_validator(mode="after")
    def _check_memory_scale_bounds(self) -> GradientRoutingConfig:
        if self.memory_max_scale < self.memory_min_scale:
            raise ValueError("memory_max_scale must be >= memory_min_scale")
        return self
