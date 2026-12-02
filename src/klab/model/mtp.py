"""Lightweight 1-block Multi-Token Prediction (MTP) head.

Following DeepSeek-V3 and Qwen3.8-Next, a single dense decoder block receives
``concat(RMSNorm(h_t), RMSNorm(embed(x_{t+1})))`` projected back to
``hidden_dim`` and predicts ``x_{t+2}`` by reusing the model's output head
(with chunked cross-entropy when ``runtime.output_head_chunk_tokens`` is set).
During greedy generation, the same module acts as a zero-extra-model drafter
for lossless self-speculative decoding.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, nullcontext
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional

from klab.model.cache import AttentionKVCache
from klab.model.moe import suppress_diagnostic_writes
from klab.model.norm import RMSNorm

if TYPE_CHECKING:
    from klab.config.models import AttentionConfig, ModelConfig
    from klab.model.transformer import DenseLM


def mtp_block_model_config(model: ModelConfig) -> ModelConfig:
    """Single-block dense model config used for the lightweight MTP decoder."""
    return model.model_copy(
        update={
            "ffn": "dense",
            "ffn_params": {},
            "layers": (),
            "trunk_loop": None,
            "subspace_bus": None,
        }
    )


class MTPHead(nn.Module):
    """Single-block Multi-Token Prediction module predicting ``x_{t+2}``."""

    def __init__(self, model: ModelConfig, attention: AttentionConfig) -> None:
        super().__init__()
        from klab.model.transformer import DecoderBlock

        d = model.hidden_dim
        self.hidden_norm = RMSNorm(d, model.rms_norm_eps)
        self.embed_norm = RMSNorm(d, model.rms_norm_eps)
        self.proj = nn.Linear(2 * d, d, bias=False)
        self.block = DecoderBlock(mtp_block_model_config(model), attention)
        self.norm = RMSNorm(d, model.rms_norm_eps)

    def forward(
        self,
        hidden: Tensor,
        next_embeds: Tensor,
        *,
        valid_target_mask: Tensor | None = None,
        activation_checkpointing: bool = False,
        strategy: Literal[
            "transformer_block", "transformer_block_and_attention", "ffn_only"
        ] = "transformer_block",
        diagnostics: Literal["scalar", "full"] = "scalar",
    ) -> tuple[Tensor, Tensor]:
        fused = self.proj(
            torch.cat(
                (self.hidden_norm(hidden), self.embed_norm(next_embeds)),
                dim=-1,
            )
        )
        if activation_checkpointing and self.training and torch.is_grad_enabled():
            if strategy == "ffn_only":
                x, aux = self.block.forward_with_aux(
                    fused,
                    valid_target_mask=valid_target_mask,
                    diagnostics=diagnostics,
                    checkpoint_ffn=True,
                )
            else:

                def run_block(inp: Tensor) -> tuple[Tensor, Tensor]:
                    return self.block.forward_with_aux(
                        inp,
                        valid_target_mask=valid_target_mask,
                        diagnostics=diagnostics,
                    )

                def checkpoint_context() -> tuple[object, object]:
                    return nullcontext(), suppress_diagnostic_writes()

                x, aux = torch.utils.checkpoint.checkpoint(
                    run_block,
                    fused,
                    use_reentrant=False,
                    preserve_rng_state=True,
                    context_fn=checkpoint_context,
                )
        else:
            x, aux = self.block.forward_with_aux(
                fused,
                valid_target_mask=valid_target_mask,
                diagnostics=diagnostics,
            )
        return self.norm(x), aux

    @property
    def cache_backend(self) -> str | None:
        return self.block.cache_backend

    def create_cache(
        self, batch: int, capacity: int, *, device: torch.device, dtype: torch.dtype
    ) -> AttentionKVCache:
        return self.block.attention.create_cache(
            batch, capacity, device=device, dtype=dtype
        )

    def forward_cached(
        self,
        hidden: Tensor,
        next_embeds: Tensor,
        cache: AttentionKVCache,
    ) -> tuple[Tensor, AttentionKVCache]:
        fused = self.proj(
            torch.cat(
                (self.hidden_norm(hidden), self.embed_norm(next_embeds)),
                dim=-1,
            )
        )
        x, next_cache = self.block.forward_cached(fused, cache)
        return self.norm(x), next_cache


def compute_mtp_auxiliary_loss(
    model: DenseLM,
    trunk_hidden: Tensor,
    input_ids: Tensor,
    targets: Tensor,
    *,
    head_chunk: int | None,
    precision_context_fn: Callable[[], AbstractContextManager[object]],
    activation_checkpointing: bool = False,
    strategy: Literal[
        "transformer_block", "transformer_block_and_attention", "ffn_only"
    ] = "transformer_block",
    diagnostics: Literal["scalar", "full"] = "scalar",
) -> tuple[Tensor, dict[str, Tensor]]:
    """Run the MTP head and return ``(weighted_aux_loss, mtp_diagnostics)``.

    Always executes the MTP forward (even when all MTP targets are masked in a
    padded distributed microbatch) so FSDP2/ZeRO collectives remain aligned
    across ranks.
    """
    assert model.mtp is not None
    if trunk_hidden.shape[1] < 2:
        zero = trunk_hidden.new_zeros((), dtype=torch.float32)
        return zero, {"mtp/loss": zero.detach()}
    h_prev = trunk_hidden[:, :-1, :]
    valid_prev = targets[:, :-1] != -100
    mtp_targets = torch.where(
        valid_prev,
        targets[:, 1:],
        torch.full_like(targets[:, 1:], -100),
    )
    next_token_ids = torch.where(
        valid_prev,
        targets[:, :-1],
        input_ids[:, 1:],
    ).clamp(0, model.config.vocab_size - 1)
    mtp_valid_mask = mtp_targets != -100
    mtp_valid_count = int(mtp_valid_mask.sum().item())
    with precision_context_fn():
        next_embeds = model.embedding(next_token_ids)
        mtp_hidden, mtp_block_aux = model.mtp(
            h_prev,
            next_embeds,
            valid_target_mask=mtp_valid_mask,
            activation_checkpointing=activation_checkpointing,
            strategy=strategy,
            diagnostics=diagnostics,
        )
        if model.output_down is not None:
            mtp_hidden = model.output_down(mtp_hidden)
    if mtp_valid_count == 0:
        # Keep MTP and output head in the autograd graph with zero gradient for
        # FSDP2 padded microbatches.
        zero_anchor = mtp_hidden.float().sum() * 0.0
        weighted = zero_anchor + mtp_block_aux.float()
        return weighted, {"mtp/loss": zero_anchor.detach()}
    if head_chunk is not None:
        from klab.engines.output_head import chunked_output_head_cross_entropy

        mtp_ce_sum = chunked_output_head_cross_entropy(
            mtp_hidden,
            mtp_targets,
            model.output.weight,
            head_chunk,
            precision_context_fn,
        )
    else:
        with precision_context_fn():
            mtp_logits = model.output(mtp_hidden)
        mtp_ce_sum = functional.cross_entropy(
            mtp_logits.float().flatten(0, 1),
            mtp_targets.flatten(),
            ignore_index=-100,
            reduction="sum",
        )
    mtp_mean_ce = mtp_ce_sum / mtp_valid_count
    weighted = mtp_mean_ce * model.config.mtp_loss_weight + mtp_block_aux.float()
    return weighted, {"mtp/loss": mtp_mean_ce.detach()}
