"""Output-head cross-entropy that never holds the logits of a whole microbatch."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from torch.nn import functional
from torch.utils.checkpoint import checkpoint


def chunked_output_head_cross_entropy(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    chunk_tokens: int,
    precision: Callable[[], Any],
) -> torch.Tensor:
    """Sum cross-entropy over ``chunk_tokens`` positions at a time.

    Each chunk is projected under the run's autocast context and reduced in
    FP32, as the unchunked head does. When gradients are needed a chunk's
    logits are dropped after its loss and rebuilt during backward, so the peak
    is one chunk's logits instead of ``[tokens, vocabulary]``.
    """

    def chunk_loss(
        chunk: torch.Tensor, labels: torch.Tensor, projection: torch.Tensor
    ) -> torch.Tensor:
        with precision():
            logits = functional.linear(chunk, projection)
        return functional.cross_entropy(
            logits.float(), labels, ignore_index=-100, reduction="sum"
        )

    flat_hidden = hidden.flatten(0, 1)
    flat_targets = targets.flatten()
    recompute = torch.is_grad_enabled() and (
        flat_hidden.requires_grad or weight.requires_grad
    )
    total = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for start in range(0, flat_hidden.shape[0], chunk_tokens):
        chunk = flat_hidden[start : start + chunk_tokens]
        labels = flat_targets[start : start + chunk_tokens]
        if recompute:
            total = total + checkpoint(
                chunk_loss, chunk, labels, weight, use_reentrant=False
            )
        else:
            total = total + chunk_loss(chunk, labels, weight)
    return total


def _chunked_vocab_token_ce(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    chunk_tokens: int,
    precision: Callable[[], Any],
) -> torch.Tensor:
    def chunk_token_ce(
        chunk: torch.Tensor, labels: torch.Tensor, projection: torch.Tensor
    ) -> torch.Tensor:
        with precision():
            logits = functional.linear(chunk, projection)
        return functional.cross_entropy(
            logits.float(), labels, ignore_index=-100, reduction="none"
        )

    flat_hidden = hidden.flatten(0, 1)
    flat_targets = targets.flatten()
    recompute = torch.is_grad_enabled() and (
        flat_hidden.requires_grad or weight.requires_grad
    )
    parts: list[torch.Tensor] = []
    eff_chunk = max(1, int(chunk_tokens))
    for start in range(0, flat_hidden.shape[0], eff_chunk):
        chunk = flat_hidden[start : start + eff_chunk]
        labels = flat_targets[start : start + eff_chunk]
        if recompute:
            parts.append(
                checkpoint(chunk_token_ce, chunk, labels, weight, use_reentrant=False)
            )
        else:
            parts.append(chunk_token_ce(chunk, labels, weight))
    return torch.cat(parts, dim=0).view_as(targets)


def chunked_output_head_pointer_cross_entropy(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    pointer_head: Any,
    raw_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    chunk_tokens: int,
    precision: Callable[[], Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Chunked differentiable vocab CE combined with ``CPLMPointerHead`` copy NLL."""
    vocab_ce = _chunked_vocab_token_ce(hidden, targets, weight, chunk_tokens, precision)
    return pointer_head.target_nll_sum(vocab_ce, raw_hidden, input_ids, targets)


@torch.no_grad()
def chunked_output_head_pointer_token_losses(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    pointer_head: Any,
    raw_hidden: torch.Tensor,
    input_ids: torch.Tensor,
    chunk_tokens: int,
    precision: Callable[[], Any],
) -> torch.Tensor:
    """Evaluation-only per-target mixed vocab + copy NLL ``[batch, positions]``."""
    vocab_ce = chunked_output_head_token_losses(
        hidden, targets, weight, chunk_tokens, precision
    )
    return pointer_head.target_token_nll(vocab_ce, raw_hidden, input_ids, targets)[0]


@torch.no_grad()
def chunked_output_head_token_losses(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    chunk_tokens: int,
    precision: Callable[[], Any],
) -> torch.Tensor:
    """Per-target cross-entropy ``[batch, positions]`` (0 where masked), chunked.

    Evaluation only: the same projection and FP32 reduction as
    :func:`chunked_output_head_cross_entropy`, kept per target.
    """
    flat_hidden = hidden.flatten(0, 1)
    flat_targets = targets.flatten()
    parts = []
    for start in range(0, flat_hidden.shape[0], chunk_tokens):
        with precision():
            logits = functional.linear(
                flat_hidden[start : start + chunk_tokens], weight
            )
        parts.append(
            functional.cross_entropy(
                logits.float(),
                flat_targets[start : start + chunk_tokens],
                ignore_index=-100,
                reduction="none",
            )
        )
    return torch.cat(parts).view_as(targets)


def weighted_cross_entropy_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ref_losses: torch.Tensor,
    *,
    keep_fraction: float,
    min_weight: float,
    log_probabilities: bool = False,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Rho-1 excess-loss weighted cross-entropy sum from full ``[B, T, V]`` logits."""
    from klab.data.rho1 import compute_rho1_token_weights

    loss_fn = functional.nll_loss if log_probabilities else functional.cross_entropy
    per_tok = loss_fn(
        logits.float().flatten(0, 1),
        targets.flatten(),
        ignore_index=-100,
        reduction="none",
    ).view_as(targets)
    weights, diag = compute_rho1_token_weights(
        per_tok,
        ref_losses,
        targets,
        keep_fraction=keep_fraction,
        min_weight=min_weight,
    )
    return (per_tok * weights).sum(), {
        f"rho1/{key.removeprefix('rho1_')}": value for key, value in diag.items()
    }


def chunked_output_head_weighted_cross_entropy(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    ref_losses: torch.Tensor,
    chunk_tokens: int,
    precision: Callable[[], Any],
    *,
    keep_fraction: float,
    min_weight: float,
    pointer_context: tuple[Any, torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Chunked Rho-1 weighted cross-entropy that never holds full microbatch logits."""
    from klab.data.rho1 import compute_rho1_token_weights

    with torch.no_grad():
        if pointer_context is not None:
            ptr_head, raw_h, ptr_ids = pointer_context
            per_tok_detached = chunked_output_head_pointer_token_losses(
                hidden.detach(),
                targets,
                weight.detach(),
                ptr_head,
                raw_h.detach(),
                ptr_ids,
                chunk_tokens,
                precision,
            )
        else:
            per_tok_detached = chunked_output_head_token_losses(
                hidden.detach(), targets, weight.detach(), chunk_tokens, precision
            )
        norm_weights, diag = compute_rho1_token_weights(
            per_tok_detached,
            ref_losses,
            targets,
            keep_fraction=keep_fraction,
            min_weight=min_weight,
        )

    rho1_diag = {
        f"rho1/{key.removeprefix('rho1_')}": value for key, value in diag.items()
    }
    if pointer_context is not None:
        ptr_head, raw_h, ptr_ids = pointer_context
        vocab_ce = _chunked_vocab_token_ce(
            hidden, targets, weight, chunk_tokens, precision
        )
        token_nll, ptr_diag = ptr_head.target_token_nll(
            vocab_ce, raw_h, ptr_ids, targets
        )
        return (token_nll * norm_weights).sum(), {**rho1_diag, **ptr_diag}

    def chunk_loss(
        chunk: torch.Tensor,
        labels: torch.Tensor,
        chunk_w: torch.Tensor,
        projection: torch.Tensor,
    ) -> torch.Tensor:
        with precision():
            logits = functional.linear(chunk, projection)
        ce = functional.cross_entropy(
            logits.float(), labels, ignore_index=-100, reduction="none"
        )
        return (ce * chunk_w).sum()

    flat_hidden = hidden.flatten(0, 1)
    flat_targets = targets.flatten()
    flat_weights = norm_weights.flatten()
    recompute = torch.is_grad_enabled() and (
        flat_hidden.requires_grad or weight.requires_grad
    )
    total = torch.zeros((), device=hidden.device, dtype=torch.float32)
    for start in range(0, flat_hidden.shape[0], chunk_tokens):
        chunk = flat_hidden[start : start + chunk_tokens]
        labels = flat_targets[start : start + chunk_tokens]
        chunk_w = flat_weights[start : start + chunk_tokens]
        if recompute:
            total = total + checkpoint(
                chunk_loss, chunk, labels, chunk_w, weight, use_reentrant=False
            )
        else:
            total = total + chunk_loss(chunk, labels, chunk_w, weight)
    return total, {
        f"rho1/{key.removeprefix('rho1_')}": value for key, value in diag.items()
    }


def decision_loss_from_opt_logits(
    opt_logits: torch.Tensor,
    targets: torch.Tensor,
    active: torch.Tensor,
    dt: torch.Tensor,
    *,
    brier_weight: float = 0.0,
    label_smoothing: float = 0.0,
    weighted: bool = True,
    per_position: bool = False,
) -> torch.Tensor:
    target_probs = dt[active, :26]
    legal_mask = target_probs >= 0.0
    masked_logits = opt_logits.masked_fill(~legal_mask, float("-inf"))
    lse = torch.logsumexp(masked_logits, dim=-1, keepdim=True)
    safe_diff = torch.where(legal_mask, opt_logits - lse, torch.zeros_like(opt_logits))
    clean_targets = torch.where(
        legal_mask, target_probs, torch.zeros_like(target_probs)
    )
    if label_smoothing > 0.0:
        eps = float(label_smoothing)
        n_legal = legal_mask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        uniform = torch.where(
            legal_mask, 1.0 / n_legal, torch.zeros_like(clean_targets)
        )
        ce_targets = (1.0 - eps) * clean_targets + eps * uniform
    else:
        ce_targets = clean_targets
    per_item = -(ce_targets * safe_diff).sum(dim=-1)
    if brier_weight > 0.0:
        probs = torch.where(
            legal_mask, torch.exp(safe_diff), torch.zeros_like(safe_diff)
        )
        brier = torch.where(
            legal_mask, (probs - clean_targets) ** 2, torch.zeros_like(probs)
        ).sum(dim=-1)
        per_item = per_item + float(brier_weight) * brier
    if weighted:
        per_item = per_item * dt[active, 26]
    if per_position:
        out = torch.zeros_like(targets, dtype=torch.float32)
        out[active] = per_item
        return out
    return per_item.sum()


def decision_loss_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    option_tokens: tuple[int, ...],
    decision_targets: Any,
    *,
    brier_weight: float = 0.0,
    label_smoothing: float = 0.0,
    weighted: bool = False,
    per_position: bool = False,
) -> torch.Tensor:
    """Legal-option FP32 cross-entropy from full ``[batch, seq_len, vocab]`` logits."""
    device = logits.device
    dt = torch.as_tensor(decision_targets, device=device, dtype=torch.float32)
    active = (targets != -100) & (dt[..., 0] >= 0.0)
    if bool(torch.any((targets != -100) & ~active)):
        raise ValueError("decision_targets missing for an unmasked target position")
    if not bool(active.any()):
        if per_position:
            return torch.zeros_like(targets, dtype=torch.float32)
        return logits.float().sum() * 0.0
    opt_idx = torch.tensor(option_tokens, device=device, dtype=torch.long)
    opt_logits = logits[active].float().index_select(-1, opt_idx)
    return decision_loss_from_opt_logits(
        opt_logits,
        targets,
        active,
        dt,
        brier_weight=brier_weight,
        label_smoothing=label_smoothing,
        weighted=weighted,
        per_position=per_position,
    )


def decision_readout_loss(
    hidden: torch.Tensor,
    targets: torch.Tensor,
    weight: torch.Tensor,
    option_tokens: tuple[int, ...],
    decision_targets: Any,
    precision: Callable[[], Any],
    *,
    brier_weight: float = 0.0,
    label_smoothing: float = 0.0,
    weighted: bool = True,
    per_position: bool = False,
) -> torch.Tensor:
    """Legal-option FP32 cross-entropy (+ optional Brier score) at decision positions.

    Projects only the active decision hidden states onto the output vocabulary under
    ``precision``, slices the 26 option columns in FP32, masks inactive options, and
    reduces without materializing full ``[batch, seq_len, vocab]`` logits.
    """
    device = hidden.device
    dt = torch.as_tensor(decision_targets, device=device, dtype=torch.float32)
    active = (targets != -100) & (dt[..., 0] >= 0.0)
    if bool(torch.any((targets != -100) & ~active)):
        raise ValueError("decision_targets missing for an unmasked target position")
    if not bool(active.any()):
        if per_position:
            return torch.zeros_like(targets, dtype=torch.float32)
        return (hidden.float().sum() + weight.float().sum()) * 0.0

    active_hidden = hidden[active]
    with precision():
        active_logits = functional.linear(active_hidden, weight)
    opt_idx = torch.tensor(option_tokens, device=device, dtype=torch.long)
    opt_logits = active_logits.float().index_select(-1, opt_idx)
    return decision_loss_from_opt_logits(
        opt_logits,
        targets,
        active,
        dt,
        brier_weight=brier_weight,
        label_smoothing=label_smoothing,
        weighted=weighted,
        per_position=per_position,
    )
