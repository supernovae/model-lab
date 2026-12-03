"""LM Head Gradient Survival Ratio (``eta_head``) without retaining graphs.

Computes ``eta_head = ||W_head^T @ dL_dlogits||_F / ||dL_dlogits||_F``
analytically in chunked ``torch.no_grad()`` on one static probe micro-batch,
measuring how much prediction-error signal survives the ``V -> D`` output-head
projection (plus optional MTP / pointer / JEPA bypass projections).
"""

from __future__ import annotations

import math
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn

from klab.grmc.compartmentalization import eager_uncompiled_blocks


class HeadGradientMetrics(BaseModel):
    """LM head gradient survival ratio and optional bypass survival metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scored_tokens: int
    vocab_size: int
    hidden_dim: int
    eta_head: float
    eta_random_baseline: float
    eta_gain_over_random: float
    eta_bypass: float | None = None

    def to_scalar_metrics(self, prefix: str = "grmc") -> dict[str, float]:
        out: dict[str, float] = {
            f"{prefix}/eta_head": self.eta_head,
            f"{prefix}/eta_random_baseline": self.eta_random_baseline,
            f"{prefix}/eta_gain_over_random": self.eta_gain_over_random,
        }
        if self.eta_bypass is not None:
            out[f"{prefix}/eta_bypass"] = self.eta_bypass
        return out


def _unshard_tensor(tensor: Tensor) -> Tensor:
    from torch.distributed.tensor import DTensor

    return tensor.full_tensor() if isinstance(tensor, DTensor) else tensor


def _resolve_output_projections(
    model: nn.Module,
) -> tuple[nn.Module, Tensor, Tensor | None]:
    output_mod = getattr(model, "output", None)
    if isinstance(output_mod, nn.Linear):
        down_mod = getattr(model, "output_down", None)
        down_weight = (
            _unshard_tensor(down_mod.weight.detach())
            if isinstance(down_mod, nn.Linear)
            else None
        )
        hook_target = down_mod if isinstance(down_mod, nn.Linear) else output_mod
        return hook_target, _unshard_tensor(output_mod.weight.detach()), down_weight
    # Fallback: last nn.Linear in model
    last_linear: nn.Linear | None = None
    for module in model.modules():
        if isinstance(module, nn.Linear):
            last_linear = module
    if last_linear is None:
        raise ValueError("model exposes no Linear output head for eta_head measurement")
    return last_linear, _unshard_tensor(last_linear.weight.detach()), None


@torch.no_grad()
@torch.compiler.disable
def measure_head_gradient_survival(
    model: nn.Module,
    input_ids: Tensor,
    targets: Tensor,
    *,
    bypass_weight: Tensor | None = None,
    chunk_tokens: int = 512,
    eps: float = 1e-12,
    prefetch_bundle: dict[str, Any] | None = None,
) -> HeadGradientMetrics:
    """Compute ``eta_head`` in ``torch.no_grad()`` without retaining autograd graphs."""
    from klab.model.engram_nvme import engram_prefetch_context

    if chunk_tokens <= 0:
        raise ValueError("chunk_tokens must be positive")

    was_training = model.training
    model.eval()
    captured_hidden: list[Tensor] = []
    hook_target, head_weight, down_weight = _resolve_output_projections(model)
    handle = hook_target.register_forward_pre_hook(
        lambda _m, args: (
            captured_hidden.append(args[0].detach())
            if args and isinstance(args[0], Tensor)
            else None
        )
    )
    try:
        with eager_uncompiled_blocks(model), engram_prefetch_context(prefetch_bundle):
            _ = model(input_ids)
        if not captured_hidden:
            raise RuntimeError("failed to capture pre-head hidden states for eta_head")

        hidden = captured_hidden[-1]
        hidden_dim = int(
            down_weight.shape[1] if down_weight is not None else head_weight.shape[1]
        )
        vocab_size = int(head_weight.shape[0])

        flat_h = hidden.reshape(-1, hidden.shape[-1])
        flat_t = targets.reshape(-1)
        valid = flat_t != -100
        if not bool(valid.any()):
            raise ValueError("grad_bottleneck batch contains no valid targets")
        scored_h = flat_h[valid].float()
        scored_t = flat_t[valid].long()
        n_scored = int(scored_t.numel())

        w_out = head_weight.float()
        w_down = down_weight.float() if down_weight is not None else None

        # Optional bypass projection (explicit weight, model.bypass_head, or MTP proj)
        resolved_bypass: Tensor | None = bypass_weight
        if resolved_bypass is None:
            bypass_mod: Any = getattr(model, "bypass_head", None) or getattr(
                model, "jepa_predictor", None
            )
            if isinstance(bypass_mod, nn.Linear):
                resolved_bypass = bypass_mod.weight.detach()
            else:
                jepa_mod = getattr(model, "jepa_head", None)
                jepa_in = (
                    getattr(jepa_mod, "mlp_in", None) if jepa_mod is not None else None
                )
                ptr_mod = getattr(model, "pointer_head", None)
                ptr_q = (
                    getattr(ptr_mod, "q_proj", None) if ptr_mod is not None else None
                )
                mtp_mod = getattr(model, "mtp", None)
                mtp_proj = (
                    getattr(mtp_mod, "proj", None) if mtp_mod is not None else None
                )
                if isinstance(jepa_in, nn.Linear):
                    resolved_bypass = jepa_in.weight.detach()
                elif isinstance(ptr_q, nn.Linear):
                    resolved_bypass = ptr_q.weight.detach()
                elif isinstance(mtp_proj, nn.Linear):
                    resolved_bypass = mtp_proj.weight.detach()

        total_g_sq = 0.0
        total_proj_sq = 0.0
        for start in range(0, n_scored, chunk_tokens):
            end = min(start + chunk_tokens, n_scored)
            h_chunk = scored_h[start:end]
            t_chunk = scored_t[start:end]
            if w_down is not None:
                logits_chunk = (h_chunk @ w_down.T) @ w_out.T
            else:
                logits_chunk = h_chunk @ w_out.T
            # Exact analytical d(NLL_sum)/d(logits) = softmax(logits) - one_hot(targets)
            g_chunk = torch.softmax(logits_chunk, dim=-1)
            g_chunk[torch.arange(end - start, device=g_chunk.device), t_chunk] -= 1.0
            total_g_sq += float(g_chunk.double().square().sum().item())
            if w_down is not None:
                proj_chunk = (g_chunk @ w_out) @ w_down
            else:
                proj_chunk = g_chunk @ w_out
            total_proj_sq += float(proj_chunk.double().square().sum().item())

        denom = math.sqrt(max(total_g_sq, eps))
        eta_head = float(math.sqrt(max(total_proj_sq, 0.0)) / denom)
        eta_random = math.sqrt(min(1.0, float(hidden_dim) / float(max(1, vocab_size))))

        eta_bypass: float | None = None
        if isinstance(resolved_bypass, Tensor):
            resolved_bypass = _unshard_tensor(resolved_bypass)
        if isinstance(resolved_bypass, Tensor) and resolved_bypass.ndim == 2:
            # Measure gradient survival ratio through the bypass operator B:
            # ||B^T @ delta_h||_F / ||delta_h||_F on normalized target-prediction errors.
            bp_w = resolved_bypass.detach().to(
                device=scored_h.device, dtype=torch.float32
            )
            if bp_w.shape[0] == vocab_size:
                bp_sq = 0.0
                for start in range(0, n_scored, chunk_tokens):
                    end = min(start + chunk_tokens, n_scored)
                    h_chunk = scored_h[start:end]
                    t_chunk = scored_t[start:end]
                    logits_chunk = (
                        (h_chunk @ w_down.T) @ w_out.T
                        if w_down is not None
                        else h_chunk @ w_out.T
                    )
                    g_chunk = torch.softmax(logits_chunk, dim=-1)
                    g_chunk[
                        torch.arange(end - start, device=g_chunk.device), t_chunk
                    ] -= 1.0
                    bp_sq += float((g_chunk @ bp_w).double().square().sum().item())
                eta_bypass = float(math.sqrt(max(bp_sq, 0.0)) / denom)
            elif bp_w.shape[1] == hidden_dim or bp_w.shape[0] == hidden_dim:
                # Latent / MTP / JEPA predictor operating directly in hidden space D
                mat = bp_w if bp_w.shape[1] == hidden_dim else bp_w.T
                err = scored_h[1:] - scored_h[:-1] if n_scored > 1 else scored_h
                err_sq = float(err.double().square().sum().item())
                if err_sq > eps:
                    eta_bypass = float(
                        math.sqrt(float((err @ mat.T).double().square().sum().item()))
                        / math.sqrt(err_sq)
                    )

        return HeadGradientMetrics(
            scored_tokens=n_scored,
            vocab_size=vocab_size,
            hidden_dim=hidden_dim,
            eta_head=eta_head,
            eta_random_baseline=eta_random,
            eta_gain_over_random=eta_head / max(eta_random, eps),
            eta_bypass=eta_bypass,
        )
    finally:
        handle.remove()
        model.train(was_training)
