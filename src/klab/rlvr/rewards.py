"""Verifiable rewards, decoupled post-solution overthinking penalties, and GRPO advantages."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from klab.tools.verifiers import (
    count_post_solution_think_tokens,
    verify_completion,
)


@dataclass(frozen=True)
class RolloutReward:
    """Reward breakdown for one GRPO rollout."""

    passed: bool
    base_reward: float
    overthinking_penalty: float
    total_reward: float
    reason: str
    post_solution_think_tokens: int
    total_think_tokens: int


def score_rollout_with_overthinking_penalty(
    text: str,
    verifier: dict[str, Any],
    *,
    tools: Sequence[dict[str, Any]] = (),
    tokenizer: Any = None,
    overthinking_penalty_weight: float = 0.05,
    overthinking_grace_tokens: int = 16,
    overthinking_max_penalty: float = 0.5,
) -> RolloutReward:
    """Score a rollout with a decoupled post-solution overthinking penalty.

    Early exploratory thinking tokens generated *before* the verified answer or
    required tool call is determined inside ``<|think_start|>...<|think_end|>``
    receive ZERO penalty. Only redundant thinking tokens generated *after* the
    solution is already determined (beyond ``overthinking_grace_tokens``) are
    penalized, and the penalty is capped below 1.0 so a verbose correct answer
    always outranks an incorrect rollout.
    """
    ver = verify_completion(text, verifier, tools=tools)
    require_all = str(verifier.get("kind", "")) == "tool_ast"
    post_tokens, total_think = count_post_solution_think_tokens(
        text,
        ver.solution_markers,
        require_all_markers=require_all,
        tokenizer=tokenizer,
    )
    penalty = 0.0
    if ver.passed and overthinking_penalty_weight > 0.0 and total_think > 0:
        excess = max(0, post_tokens - overthinking_grace_tokens)
        if excess > 0:
            # Penalize proportional to redundant post-solution excess, capped cleanly.
            raw_penalty = overthinking_penalty_weight * (excess / max(1, total_think))
            # Also add a gentle per-token ramp for long rambling tails.
            raw_penalty = max(
                raw_penalty, overthinking_penalty_weight * (excess / 64.0)
            )
            penalty = min(overthinking_max_penalty, raw_penalty)

    total_reward = max(0.0, ver.reward - penalty) if ver.passed else ver.reward
    return RolloutReward(
        passed=ver.passed,
        base_reward=ver.reward,
        overthinking_penalty=penalty,
        total_reward=total_reward,
        reason=ver.reason,
        post_solution_think_tokens=post_tokens,
        total_think_tokens=total_think,
    )


def compute_group_advantages(
    rewards: Sequence[float], *, eps: float = 1e-8
) -> tuple[list[float], bool]:
    """Compute GRPO group-normalized advantages ``(r_i - mean) / (std + eps)``.

    Returns ``(advantages, is_zero_variance)``. Zero-variance groups return all
    zeros so they contribute no noisy gradient.
    """
    if not rewards:
        return [], True
    n = len(rewards)
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < 1e-9:
        return [0.0] * n, True
    return [(r - mean) / (std + eps) for r in rewards], False
