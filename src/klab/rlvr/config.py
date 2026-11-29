"""Strict Pydantic configuration schema for ``klab rlvr``."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from klab.config.models import ActivationCheckpointingConfig
from klab.documents import read_document


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RLVRRuntimeConfig(_Strict):
    backend: Literal["auto", "cpu", "xpu", "cuda", "rocm", "mps"] = "auto"
    device_index: int = Field(default=0, ge=0)
    secondary_device_indices: tuple[Annotated[int, Field(strict=True, ge=0)], ...] = (
        Field(default=(), exclude_if=lambda value: not value)
    )
    precision: Literal["fp32", "bf16"] = "bf16"
    master_weight_dtype: Literal["fp32", "bf16_sr"] = "bf16_sr"
    activation_checkpointing: ActivationCheckpointingConfig = Field(
        default_factory=ActivationCheckpointingConfig,
        exclude_if=lambda value: not value.enabled,
    )


class GRPOConfig(_Strict):
    group_size: int = Field(default=8, ge=2)
    max_steps: int = Field(default=100, ge=1)
    prompts_per_step: int = Field(default=4, ge=1)
    max_new_tokens: int = Field(default=512, ge=1)
    temperature: float = Field(default=0.8, ge=0.0)
    top_k: int = Field(default=50, ge=0)
    clip_eps: float = Field(default=0.2, gt=0.0, lt=1.0)
    kl_beta: float = Field(default=0.01, ge=0.0)
    use_mtp_speculation: bool = True
    greedy_anchor: bool = True
    constrain_tools: bool = True
    effort: Literal["none", "low", "med", "high"] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    max_think_tokens: int | None = Field(
        default=None, ge=0, exclude_if=lambda value: value is None
    )
    # Decoupled post-solution overthinking penalty: penalizes ONLY redundant
    # <|think_start|> tokens generated AFTER the verified answer or tool call
    # has already been determined (never early exploratory thinking!).
    overthinking_penalty_weight: float = Field(default=0.05, ge=0.0)
    overthinking_grace_tokens: int = Field(default=16, ge=0)
    overthinking_max_penalty: float = Field(default=0.5, ge=0.0, le=0.95)


class RLVROptimizerConfig(_Strict):
    name: Literal["adamw", "muon_adamw"] = "muon_adamw"
    lr: float = Field(default=1e-5, gt=0.0)
    adamw_lr: float = Field(default=5e-6, gt=0.0)
    weight_decay: float = Field(default=0.0, ge=0.0)
    momentum: float = Field(default=0.95, gt=0.0, lt=1.0)
    ns_steps: int = Field(default=5, ge=1)
    rms_scale: float = Field(default=0.2, gt=0.0)
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = Field(default=1e-8, gt=0.0)
    state_dtype: Literal["fp32", "bf16"] = "bf16"
    grad_clip_norm: float = Field(default=1.0, gt=0.0)
    # Freeze 40B Engram & 18B UltraMemV2 tables by default so RL sharpens
    # routing/reasoning without catastrophic forgetting of pretraining facts.
    freeze_memory_tables: bool = True
    memory_table_lr_scale: float = Field(default=0.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_memory_policy(self) -> RLVROptimizerConfig:
        if self.freeze_memory_tables and self.memory_table_lr_scale != 0.0:
            raise ValueError(
                "memory_table_lr_scale must be 0.0 when freeze_memory_tables is true"
            )
        return self


class RLVRConfig(_Strict):
    schema_version: Literal[1] = 1
    name: str = Field(min_length=1)
    seed: int = Field(default=42, ge=0)
    parent_checkpoint: Path
    prompts_path: Path
    output_dir: Path
    runtime: RLVRRuntimeConfig = Field(default_factory=RLVRRuntimeConfig)
    grpo: GRPOConfig = Field(default_factory=GRPOConfig)
    optimizer: RLVROptimizerConfig = Field(default_factory=RLVROptimizerConfig)
    checkpoint_every_steps: int = Field(default=25, ge=1)


def load_rlvr_config(path: str | Path) -> RLVRConfig:
    """Read a strict RLVR YAML/JSON config and resolve paths relative to it."""
    source = Path(path).resolve()
    raw = read_document(source)
    cfg = RLVRConfig.model_validate(raw)
    base = source.parent
    return cfg.model_copy(
        update={
            "parent_checkpoint": (
                cfg.parent_checkpoint
                if cfg.parent_checkpoint.is_absolute()
                else (base / cfg.parent_checkpoint).resolve()
            ),
            "prompts_path": (
                cfg.prompts_path
                if cfg.prompts_path.is_absolute()
                else (base / cfg.prompts_path).resolve()
            ),
            "output_dir": (
                cfg.output_dir
                if cfg.output_dir.is_absolute()
                else (base / cfg.output_dir).resolve()
            ),
        }
    )
