"""Torch-free strict configuration models for GRMC telemetry and paper ledgers."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator

from klab.config.schema import StrictModel


class GRMCProbeConfig(StrictModel):
    """Opt-in early phase-transition & memory compartmentalization probe settings."""

    enabled: bool = Field(default=False, strict=True)
    probe_interval: Annotated[int, Field(default=500, strict=True, gt=0)]
    seq_len: Annotated[int, Field(default=512, strict=True, ge=16, le=8192)]
    batch_size: Annotated[int, Field(default=2, strict=True, gt=0, le=64)]
    seed: Annotated[int, Field(default=1337, strict=True, ge=0)]
    algorithmic_probe_path: Path | None = None
    factual_probe_path: Path | None = None
    factual_probe_in_corpus: bool = Field(default=False, strict=True)
    include_swapped_engram: bool = Field(default=True, strict=True)
    dead_slot_window_steps: Annotated[int, Field(default=5000, strict=True, gt=0)]
    abstain_gate_threshold: float = Field(default=0.05, ge=0.0)
    gsnr_sketch_dim: Annotated[int, Field(default=4096, strict=True, ge=64, le=65536)]
    gsnr_microbatches: Annotated[int, Field(default=4, strict=True, ge=2, le=16)]

    @field_validator("abstain_gate_threshold")
    @classmethod
    def _finite_threshold(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("abstain_gate_threshold must be finite")
        return value


class PaperLedgerConfig(StrictModel):
    """Opt-in immutable paper ledger & Iso-FLOP accounting export settings."""

    enabled: bool = Field(default=False, strict=True)
    experiment_id: Annotated[
        str,
        Field(
            default="default",
            min_length=1,
            max_length=128,
            pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$",
        ),
    ]
    ledger_root: Path | None = None
    write_parquet: bool = Field(default=True, strict=True)
    ablation_tier: Annotated[str | None, Field(default=None, max_length=64)] = None
