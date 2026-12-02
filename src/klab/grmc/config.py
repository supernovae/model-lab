"""Re-export Torch-free strict configuration models for GRMC telemetry and paper ledgers."""

from __future__ import annotations

from klab.config.grmc import GRMCProbeConfig, PaperLedgerConfig

__all__ = [
    "GRMCProbeConfig",
    "PaperLedgerConfig",
]
