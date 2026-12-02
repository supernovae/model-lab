"""DarkMatter hybrid architecture modules: SubspaceBus, Shared-KV Loops,
GradientValve, Context Pointer-Copy (CPLM), and Latent Multi-Step JEPA heads.

All modules preserve 100% static tensor shapes and compile cleanly under
``torch.compile(..., fullgraph=True)`` on CPU, XPU (Intel Arc Pro B70), CUDA,
and ROCm (MI355X) without materializing ``(B, S, D, D)`` intermediate tensors.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from klab.model.norm import RMSNorm

if TYPE_CHECKING:
    from klab.config.darkmatter import (
        GradientRoutingConfig,
        LatentJEPAHeadConfig,
        PointerCopyHeadConfig,
        SubspaceBusConfig,
        TrunkLoopConfig,
    )
    from klab.model.attention.dense import DenseAttention


class GradientValve(torch.autograd.Function):
    """Static-shape identity forward with elementwise ``(B, S, 1)`` gradient scaling."""

    @staticmethod
    def forward(ctx: Any, x: Tensor, scale: Tensor) -> Tensor:
        ctx.save_for_backward(scale)
        return x

    @staticmethod
    def backward(ctx: Any, grad_output: Tensor) -> tuple[Tensor, None]:
        (scale,) = ctx.saved_tensors
        return grad_output * scale.to(dtype=grad_output.dtype), None


def apply_gradient_valve(x: Tensor, scale: Tensor | None) -> Tensor:
    """Apply ``GradientValve`` when ``scale`` is provided and gradients are active."""
    if scale is None or not torch.is_grad_enabled() or not x.requires_grad:
        return x
    return GradientValve.apply(x, scale)


def compute_valve_scales(
    routing_scores_u8: Tensor,
    cfg: GradientRoutingConfig,
) -> tuple[Tensor, Tensor, Tensor]:
    """Convert ``uint8 [B, S]`` surprise scores ``s_t`` into static ``[B, S, 1]`` scales.

    Returns ``(alpha_trunk, alpha_mem, structural_weight)``:
    - ``alpha_trunk``: ~1.0 when ``s_t -> 0`` (algorithmic/structural), damped toward
      ``trunk_min_scale`` (default 0.05) when ``s_t -> 255`` (factual surprise).
    - ``alpha_mem``: ``memory_min_scale`` on structural tokens, boosted toward
      ``memory_max_scale`` on high-surprise factual tokens.
    - ``structural_weight``: ``1 - s_t / 255`` in ``[0, 1]`` for abstention loss.
    """
    u = routing_scores_u8.to(dtype=torch.float32).clamp(0.0, 255.0).mul_(1.0 / 255.0)
    u3 = u.unsqueeze(-1)  # [B, S, 1]
    t_min = float(cfg.trunk_min_scale)
    m_min = float(cfg.memory_min_scale)
    m_max = float(cfg.memory_max_scale)
    alpha_trunk = 1.0 - (1.0 - t_min) * u3
    alpha_mem = m_min + (m_max - m_min) * u3
    structural_weight = (1.0 - u3).clamp(0.0, 1.0)
    return alpha_trunk, alpha_mem, structural_weight


def compute_online_ngram_surprise_u8(input_ids: Tensor) -> Tensor:
    """Deterministic batch-local bigram/trigram novelty fallback ``uint8 [B, S]``.

    Used when ``training.gradient_routing.mode == "online_ngram"`` (e.g. unit
    tests or synthetic runs without a precomputed ``routing_scores.u8.npy``).
    """
    with torch.no_grad():
        bsz, seq_len = input_ids.shape
        ids = input_ids.to(dtype=torch.int64)
        prev1 = F.pad(ids[:, :-1], (1, 0), value=0)
        prev2 = F.pad(ids[:, :-2], (2, 0), value=0)
        # Hash local causal 2-gram and 3-gram into 256 buckets and count repeats
        bi_key = ((prev1 * 1_000_003) ^ (ids * 97_231)) & 0xFF
        tri_key = ((prev2 * 7_340_033) ^ (prev1 * 1_000_003) ^ ids) & 0xFF
        flat_bi = bi_key.reshape(-1)
        flat_tri = tri_key.reshape(-1)
        bi_counts = torch.bincount(flat_bi, minlength=256)[flat_bi].reshape(
            bsz, seq_len
        )
        tri_counts = torch.bincount(flat_tri, minlength=256)[flat_tri].reshape(
            bsz, seq_len
        )
        # Frequent structural patterns -> low score; rare n-grams -> high surprise
        novelty = (
            1.0 / bi_counts.float().clamp_min(1.0).sqrt()
            + 1.0 / tri_counts.float().clamp_min(1.0)
        ) * 0.5
        scaled = (novelty.clamp(0.0, 1.0) * 255.0).round().to(dtype=torch.uint8)
        return scaled


@contextmanager
def darkmatter_memory_context(
    model: nn.Module,
    *,
    zero_pkm: bool = False,
    zero_engram: bool = False,
) -> Iterator[None]:
    """Context manager zeroing PKM and/or Engram outputs cleanly for ablations/probes."""
    saved_flags: list[tuple[nn.Module, str, Any]] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []

    def _zero_output_hook(_mod: nn.Module, _inputs: tuple[Any, ...], out: Any) -> Any:
        if isinstance(out, Tensor):
            return torch.zeros_like(out)
        if isinstance(out, tuple) and out and isinstance(out[0], Tensor):
            return (torch.zeros_like(out[0]), *out[1:])
        return out

    try:
        for name, mod in model.named_modules():
            if not name:
                continue
            cls_name = type(mod).__name__.lower()
            if zero_pkm and ("ultramem" in cls_name or "pkm" in cls_name):
                if hasattr(mod, "_zero_pkm_branch"):
                    saved_flags.append((mod, "_zero_pkm_branch", mod._zero_pkm_branch))
                    mod._zero_pkm_branch = True  # type: ignore[assignment]
                else:
                    handles.append(mod.register_forward_hook(_zero_output_hook))
            if zero_engram and (name == "memory" or name.startswith("extra_memories.")):

                def _passthrough(
                    _m: nn.Module, inputs: tuple[Any, ...], out: Any
                ) -> Any:
                    if inputs and isinstance(inputs[0], Tensor):
                        if isinstance(out, tuple):
                            return (inputs[0], *out[1:])
                        return inputs[0]
                    return out

                handles.append(mod.register_forward_hook(_passthrough))
        yield
    finally:
        for h in handles:
            h.remove()
        for mod, attr, prev in saved_flags:
            setattr(mod, attr, prev)


class SubspaceBusMixer(nn.Module):
    """Orthogonal ``(d_work, d_mem)`` residual bus mixer with Gate-Zero cross-talk."""

    def __init__(
        self, hidden_dim: int, cfg: SubspaceBusConfig, rms_norm_eps: float = 1e-6
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.d_mem = cfg.memory_dim(self.hidden_dim)
        self.d_work = self.hidden_dim - self.d_mem
        self.norm_work = RMSNorm(self.d_work, rms_norm_eps)
        self.norm_mem = RMSNorm(self.d_mem, rms_norm_eps)
        self.mem_to_work = nn.Linear(self.d_mem, self.d_work, bias=False)
        self.mem_to_work._klab_zero_init = True  # type: ignore[attr-defined]
        self.work_to_mem = nn.Linear(self.d_work, self.d_mem, bias=False)
        self.work_to_mem._klab_zero_init = True  # type: ignore[attr-defined]
        self.gate_mem_to_work = nn.Parameter(torch.zeros(1))
        self.gate_work_to_mem = nn.Parameter(torch.zeros(1))
        self.direct_work_gate = nn.Parameter(torch.zeros(1))

    def route_memory_delta(self, delta: Tensor) -> Tensor:
        """Deposit memory delta into ``d_mem`` while Gate-Zero damping ``d_work``."""
        dw = (
            torch.tanh(self.direct_work_gate.to(dtype=delta.dtype))
            * delta[..., : self.d_work]
        )
        dm = delta[..., self.d_work :]
        return torch.cat((dw, dm), dim=-1)

    def forward(self, x: Tensor) -> Tensor:
        w = x[..., : self.d_work]
        m = x[..., self.d_work :]
        g_m2w = torch.tanh(self.gate_mem_to_work.to(dtype=x.dtype))
        g_w2m = torch.tanh(self.gate_work_to_mem.to(dtype=x.dtype))
        dw = g_m2w * self.mem_to_work(self.norm_mem(m))
        dm = g_w2m * self.work_to_mem(self.norm_work(w))
        return torch.cat((w + dw, m + dm), dim=-1)


class SharedKVLoopAdapter(nn.Module):
    """Shared-KV recurrent trunk loop adapter over Pass-1 global KV + local window."""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        num_kv_heads: int | None,
        cfg: TrunkLoopConfig,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads or num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.kv_dim = self.num_kv_heads * self.head_dim
        self.num_loops = int(cfg.num_loops)
        self.local_window_size = int(cfg.local_window_size)

        self.pass_query_embed = nn.Parameter(
            torch.zeros(self.num_loops, self.hidden_dim)
        )
        self.pass_norm_scale = nn.Parameter(torch.ones(self.num_loops, self.hidden_dim))
        self.local_k_proj = nn.Linear(self.hidden_dim, self.kv_dim, bias=False)
        self.local_v_proj = nn.Linear(self.hidden_dim, self.kv_dim, bias=False)
        self.local_mix_logit = nn.Parameter(
            torch.full((max(1, self.num_loops - 1), self.num_heads), -2.0)
        )

    def modulate_input(self, normed_x: Tensor, loop_index: int) -> Tensor:
        scale = self.pass_norm_scale[loop_index].to(dtype=normed_x.dtype)
        bias = self.pass_query_embed[loop_index].to(dtype=normed_x.dtype)
        return normed_x * scale + bias

    def _local_sliding_sdpa(self, query: Tensor, key: Tensor, value: Tensor) -> Tensor:
        """Tiled local sliding-window causal attention without ``[S, S]`` masks."""
        length = query.shape[2]
        window = min(length, self.local_window_size)
        gqa = self.num_kv_heads != self.num_heads
        if length <= window:
            return F.scaled_dot_product_attention(
                query, key, value, dropout_p=0.0, is_causal=True, enable_gqa=gqa
            )
        tile = max(window, 128)
        chunks: list[Tensor] = []
        for start in range(0, length, tile):
            stop = min(start + tile, length)
            low = max(0, start - window + 1)
            q_pos = torch.arange(start, stop, device=query.device)
            k_pos = torch.arange(low, stop, device=query.device)
            dist = q_pos[:, None] - k_pos[None, :]
            allowed = (dist >= 0) & (dist < window)
            chunks.append(
                F.scaled_dot_product_attention(
                    query[:, :, start:stop],
                    key[:, :, low:stop],
                    value[:, :, low:stop],
                    attn_mask=allowed[None, None],
                    dropout_p=0.0,
                    is_causal=False,
                    enable_gqa=gqa,
                )
            )
        return torch.cat(chunks, dim=2)

    def forward_pass(
        self,
        attn: DenseAttention,
        normed_x: Tensor,
        *,
        loop_index: int,
        shared_kv: tuple[Tensor, Tensor] | None,
    ) -> tuple[Tensor, tuple[Tensor, Tensor]]:
        """Run Pass 1 (caching global KV) or Pass ``2..R`` (shared KV + local window)."""
        batch, length, hidden = normed_x.shape
        x_mod = self.modulate_input(normed_x, loop_index)
        query = attn.rope(attn._heads(attn.q_proj, x_mod, self.num_heads))
        gqa = self.num_kv_heads != self.num_heads

        if loop_index == 0 or shared_kv is None:
            k_shared = attn.rope(attn._heads(attn.k_proj, x_mod, self.num_kv_heads))
            v_shared = attn._heads(attn.v_proj, x_mod, self.num_kv_heads)
            if attn.window_size is not None and length > attn.window_size:
                out_heads = attn._windowed(query, k_shared, v_shared)
            else:
                out_heads = F.scaled_dot_product_attention(
                    query,
                    k_shared,
                    v_shared,
                    dropout_p=0.0,
                    is_causal=True,
                    enable_gqa=gqa,
                )
            projected = attn.out_proj(
                out_heads.transpose(1, 2).contiguous().view(batch, length, hidden)
            )
            return projected, (k_shared, v_shared)

        k_shared, v_shared = shared_kv
        global_heads = F.scaled_dot_product_attention(
            query,
            k_shared,
            v_shared,
            dropout_p=0.0,
            is_causal=True,
            enable_gqa=gqa,
        )
        k_loc = attn.rope(attn._heads(self.local_k_proj, x_mod, self.num_kv_heads))
        v_loc = attn._heads(self.local_v_proj, x_mod, self.num_kv_heads)
        local_heads = self._local_sliding_sdpa(query, k_loc, v_loc)
        mix = torch.sigmoid(
            self.local_mix_logit[min(loop_index - 1, self.local_mix_logit.shape[0] - 1)]
        ).to(dtype=global_heads.dtype)[None, :, None, None]
        blended = (1.0 - mix) * global_heads + mix * local_heads
        projected = attn.out_proj(
            blended.transpose(1, 2).contiguous().view(batch, length, hidden)
        )
        return projected, shared_kv


class CPLMPointerHead(nn.Module):
    """Lightweight Context Pointer-Copy LM (CPLM) bypass head."""

    def __init__(
        self,
        hidden_dim: int,
        vocab_size: int,
        cfg: PointerCopyHeadConfig,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.vocab_size = int(vocab_size)
        self.proj_dim = int(cfg.proj_dim)
        self.max_window = int(cfg.max_window)
        self.max_copy_prob = float(cfg.max_copy_prob)

        self.q_norm = RMSNorm(self.proj_dim, rms_norm_eps)
        self.k_norm = RMSNorm(self.proj_dim, rms_norm_eps)
        self.q_proj = nn.Linear(self.hidden_dim, self.proj_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_dim, self.proj_dim, bias=False)
        self.gate_proj = nn.Linear(self.hidden_dim, 1, bias=False)
        self.gate_proj._klab_zero_init = True  # type: ignore[attr-defined]
        self.gate_bias = nn.Parameter(torch.full((1,), -2.5))

    def _copy_window_probs_and_gate(
        self, hidden: Tensor, input_ids: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Compute windowed causal copy probabilities ``[B, S, W]``, context IDs ``[B, S, W]``, and gate ``[B, S, 1]``."""
        bsz, seq_len, _ = hidden.shape
        q = self.q_norm(self.q_proj(hidden)).float()
        k = self.k_norm(self.k_proj(hidden)).float()
        gate = (
            torch.sigmoid(self.gate_proj(hidden).float() + self.gate_bias.float())
            * self.max_copy_prob
        )  # [B, S, 1]

        scale = self.proj_dim**-0.5
        if seq_len <= self.max_window:
            scores = torch.matmul(q, k.transpose(-1, -2)) * scale  # [B, S, S]
            pos = torch.arange(seq_len, device=hidden.device)
            causal = pos[:, None] >= pos[None, :]
            scores = scores.masked_fill(~causal[None, :, :], float("-inf"))
            probs = torch.softmax(scores, dim=-1)
            ctx_ids = input_ids[:, None, :].expand(bsz, seq_len, seq_len)
            return probs, ctx_ids, gate

        w = self.max_window
        k_pad = F.pad(k, (0, 0, w - 1, 0), value=0.0)
        k_win = k_pad.unfold(dimension=1, size=w, step=1).transpose(
            -1, -2
        )  # [B, S, w, dp]
        scores = torch.einsum("bsd,bswd->bsw", q, k_win) * scale
        t_idx = torch.arange(seq_len, device=hidden.device)[:, None]
        w_idx = torch.arange(w, device=hidden.device)[None, :]
        src_pos = t_idx - (w - 1 - w_idx)
        valid_src = src_pos >= 0
        scores = scores.masked_fill(~valid_src[None, :, :], float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        ids_pad = F.pad(input_ids, (w - 1, 0), value=0)
        ctx_ids = ids_pad.unfold(dimension=1, size=w, step=1)  # [B, S, w]
        return probs, ctx_ids, gate

    def mix_logits(
        self, vocab_logits: Tensor, hidden: Tensor, input_ids: Tensor
    ) -> Tensor:
        """Interpolate dense vocabulary distribution with causal context copy distribution."""
        probs_win, ctx_ids, gate = self._copy_window_probs_and_gate(hidden, input_ids)
        log_p_vocab = F.log_softmax(vocab_logits.float(), dim=-1)
        copy_vocab = torch.zeros_like(log_p_vocab)
        copy_vocab.scatter_add_(
            -1,
            ctx_ids.clamp(0, self.vocab_size - 1),
            probs_win,
        )
        p_vocab = log_p_vocab.exp()
        mixed = ((1.0 - gate) * p_vocab + gate * copy_vocab).clamp_min(1e-12)
        return mixed.log().to(dtype=vocab_logits.dtype)

    def target_nll_sum(
        self,
        vocab_token_ce: Tensor,
        hidden: Tensor,
        input_ids: Tensor,
        targets: Tensor,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Exact target NLL sum in FP32 without materializing ``[B, S, V]``."""
        probs_win, ctx_ids, gate = self._copy_window_probs_and_gate(hidden, input_ids)
        valid = targets != -100
        safe_targets = targets.clamp_min(0).unsqueeze(-1)  # [B, S, 1]
        matches = (ctx_ids == safe_targets).to(dtype=torch.float32)
        p_copy_target = (probs_win * matches).sum(dim=-1).clamp(0.0, 1.0)  # [B, S]
        g = gate.squeeze(-1).clamp(1e-6, 1.0 - 1e-6)
        log_vocab_term = (1.0 - g).log() - vocab_token_ce.float()
        log_copy_term = torch.where(
            p_copy_target > 1e-12,
            g.log() + p_copy_target.clamp_min(1e-12).log(),
            torch.full_like(log_vocab_term, -1e9),
        )
        token_nll = -torch.logaddexp(log_vocab_term, log_copy_term)
        nll_sum = token_nll[valid].sum() if bool(valid.any()) else hidden.new_zeros(())
        mean_gate = (
            g[valid].mean().detach() if bool(valid.any()) else hidden.new_zeros(())
        )
        return nll_sum, {"pointer_copy/gate_mean": mean_gate}


class LatentJEPAHead(nn.Module):
    """Multi-step latent JEPA predictor targeting detached ``RMSNorm(h_{t+k})``."""

    def __init__(
        self,
        hidden_dim: int,
        cfg: LatentJEPAHeadConfig,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.predictor_dim = cfg.resolved_predictor_dim(self.hidden_dim)
        self.num_steps = int(cfg.num_steps)
        self.loss_weight = float(cfg.loss_weight)

        self.input_norm = RMSNorm(self.hidden_dim, rms_norm_eps)
        self.target_norm = RMSNorm(self.hidden_dim, rms_norm_eps)
        self.step_embed = nn.Parameter(torch.zeros(self.num_steps, self.hidden_dim))
        self.mlp_in = nn.Linear(self.hidden_dim, self.predictor_dim, bias=False)
        self.mlp_out = nn.Linear(self.predictor_dim, self.hidden_dim, bias=False)

    def forward(
        self, hidden: Tensor, valid_target_mask: Tensor | None = None
    ) -> Tensor:
        """Compute weighted multi-step cosine/L2 latent prediction loss across ``1..K``."""
        seq_len = hidden.shape[1]
        if self.loss_weight <= 0.0 or seq_len <= 1:
            return hidden.new_zeros(())
        normed_in = self.input_norm(hidden)
        with torch.no_grad():
            normed_tgt = F.normalize(
                self.target_norm(hidden.detach()).float(), dim=-1, eps=1e-6
            )

        max_k = min(self.num_steps, seq_len - 1)
        step_losses: list[Tensor] = []
        for k_idx in range(max_k):
            shift = k_idx + 1
            src = normed_in[:, :-shift, :] + self.step_embed[k_idx].to(
                dtype=normed_in.dtype
            )
            pred = self.mlp_out(F.silu(self.mlp_in(src))).float()
            pred_unit = F.normalize(pred, dim=-1, eps=1e-6)
            tgt_unit = normed_tgt[:, shift:, :]
            token_mse = (pred_unit - tgt_unit).square().sum(dim=-1)  # [B, S - shift]
            if valid_target_mask is not None:
                step_mask = valid_target_mask[:, :-shift] & valid_target_mask[:, shift:]
                denom = step_mask.float().sum().clamp_min(1.0)
                step_loss = (token_mse * step_mask.float()).sum() / denom
            else:
                step_loss = token_mse.mean()
            step_losses.append(step_loss)
        if not step_losses:
            return hidden.new_zeros(())
        total = torch.stack(step_losses).mean() * self.loss_weight
        return total.to(dtype=hidden.dtype)
