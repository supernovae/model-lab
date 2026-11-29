"""Lightweight GRPO / RLVR post-training with decoupled post-solution overthinking penalties.

Torch-free at import time so configuration validation and CLI help stay Torch-free.
"""

from __future__ import annotations

from klab.rlvr.config import (
    GRPOConfig,
    RLVRConfig,
    RLVROptimizerConfig,
    RLVRRuntimeConfig,
    load_rlvr_config,
)
from klab.rlvr.rewards import (
    RolloutReward,
    compute_group_advantages,
    score_rollout_with_overthinking_penalty,
)

__all__ = [
    "GRPOConfig",
    "RLVRConfig",
    "RLVROptimizerConfig",
    "RLVRRuntimeConfig",
    "RolloutReward",
    "compute_group_advantages",
    "load_rlvr_config",
    "score_rollout_with_overthinking_penalty",
]
