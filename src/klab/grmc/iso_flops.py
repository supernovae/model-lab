"""Iso-FLOP & Sparse-Lookup Accounting for Dense, Fast-Weight, and Engram models.

Explicitly separates per-token compute into three disjoint regimes:
1. ``dense_trunk``: embeddings, QKV/O projections, causal attention contractions,
   SwiGLU (or active MoE experts), norms, and output-head projections.
2. ``fast_weight_contractions``: PKM query projections, subkey dot-products,
   rank-``r`` Tucker core contractions, weighted value reductions, memory gates,
   value expansions, and Engram key/value adapter projections.
3. ``sparse_lookups``: ``O(1)`` host/VRAM/NVMe table row fetches (reported as
   row lookups and bytes read per token, never conflated with matrix FLOPs).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from klab.config.models import RunConfig
from klab.ultramem_v2 import UltraMemV2Params

if TYPE_CHECKING:
    from klab.model.inspection import ParameterInventory


class IsoFlopProfile(BaseModel):
    """Theoretical per-token parameter, FLOP, and sparse-lookup breakdown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    total_parameters: int
    active_parameters_per_token: int
    dense_trunk_parameters: int
    fast_weight_adapter_parameters: int
    sparse_lookup_parameters: int

    forward_dense_trunk_flops_per_token: int
    forward_fast_weight_flops_per_token: int
    forward_active_flops_per_token: int

    training_dense_trunk_flops_per_token: int
    training_fast_weight_flops_per_token: int
    training_active_flops_per_token: int

    pkm_lookup_rows_per_token: int
    engram_lookup_rows_per_token: int
    sparse_lookup_bytes_per_token: int

    def cumulative_active_petaflops(self, tokens_seen: int) -> float:
        return (
            float(max(0, tokens_seen)) * float(self.training_active_flops_per_token)
        ) / 1e15


def compute_iso_flop_profile(
    config: RunConfig, *, inventory: ParameterInventory | None = None
) -> IsoFlopProfile:
    """Compute theoretical active FLOPs/token vs sparse ``O(1)`` lookups for ``config``."""
    from klab.model.inspection import parameter_inventory

    inv = inventory or parameter_inventory(config)
    m = config.model
    d = int(m.hidden_dim)
    seq_len = int(config.training.seq_len)

    # Parameter partition: sparse tables vs adapters vs dense trunk
    sparse_lookup_params = int(inv.memory_table)
    fast_weight_adapter_params = int(inv.memory_adapter)
    dense_trunk_params = max(0, int(inv.active_per_token) - fast_weight_adapter_params)

    fwd_trunk_flops = 0
    fwd_fast_flops = 0
    pkm_rows = 0
    pkm_bytes = 0

    for layer_model, layer_attn in config.layer_specs:
        ld = int(layer_model.hidden_dim)
        lf = int(layer_model.ffn_dim)
        heads = int(layer_model.num_heads)
        kv_heads = int(layer_model.num_kv_heads or heads)
        head_dim = ld // heads
        kv_dim = kv_heads * head_dim

        # Attention projections + causal attention score/value contractions
        if layer_attn.latent_dim is not None:
            lat = int(layer_attn.latent_dim)
            attn_proj_params = ld * ld + ld * lat + lat * ld + lat * ld
        else:
            attn_proj_params = ld * ld + 2 * (ld * kv_dim) + ld * ld
        # Causal self-attention over average context length seq_len / 2:
        # QK^T (2 * seq_len/2 * ld) + AV (2 * seq_len/2 * ld) = 2 * seq_len * ld
        eff_ctx = (
            min(seq_len, int(layer_attn.window_size))
            if layer_attn.kind == "sliding_window" and layer_attn.window_size
            else (
                min(
                    seq_len,
                    int(layer_attn.block_size or 64)
                    * int(layer_attn.selected_blocks or 1),
                )
                if layer_attn.kind in {"block_sparse", "local_selected"}
                and layer_attn.block_size
                else seq_len
            )
        )
        attn_ctx_flops = 2 * eff_ctx * ld
        fwd_trunk_flops += 2 * attn_proj_params + attn_ctx_flops

        # Feed-forward & PKM fast-weight branch
        if layer_model.ffn == "dense":
            fwd_trunk_flops += 2 * (3 * ld * lf)
        elif layer_model.ffn == "moe":
            active_e = int(
                layer_model.ffn_params.get(
                    "experts_per_token", layer_model.experts_per_token
                )
            )
            shared_e = int(
                layer_model.ffn_params.get(
                    "shared_experts", int(bool(layer_model.shared_expert))
                )
            )
            num_e = int(
                layer_model.ffn_params.get("num_experts", layer_model.num_experts)
            )
            fwd_trunk_flops += 2 * (ld * num_e + (active_e + shared_e) * (3 * ld * lf))
        elif layer_model.ffn == "ultramem_v2":
            # Dense SwiGLU trunk inside UltraMemV2FFN
            fwd_trunk_flops += 2 * (3 * ld * lf)
            pkm = UltraMemV2Params.model_validate(layer_model.ffn_params)
            dv = pkm.resolved_value_dim(ld)
            h_pkm = pkm.num_heads
            kd = pkm.key_dim
            sub = pkm.num_subkeys
            tm = pkm.top_m
            tk = pkm.top_k
            r = pkm.tucker_rank

            # Fast-weight operator arithmetic FLOPs/token:
            # 1) query_proj: 2 * ld * (2 * h_pkm * kd)
            # 2) subkey scores s1, s2: 2 * (2 * h_pkm * kd * sub)
            # 3) rank-r Tucker contraction (u1 @ core @ u2^T):
            #    2 * h_pkm * (tm * r * r + tm * r * tm)
            # 4) weighted value combination: 2 * h_pkm * tk * dv
            # 5) mem_gate + val_expand: 2 * (ld * ld + dv * ld)
            pkm_flops = (
                2 * ld * (2 * h_pkm * kd)
                + 4 * h_pkm * kd * sub
                + 2 * h_pkm * (tm * r * r + tm * tm * r)
                + 2 * h_pkm * tk * dv
                + 2 * (ld * ld + dv * ld)
            )
            fwd_fast_flops += pkm_flops
            rows_this = h_pkm * tk
            pkm_rows += rows_this
            pkm_bytes += rows_this * dv * 2  # BF16 table rows
        else:
            fwd_trunk_flops += 2 * (3 * ld * lf)

    # Output head (and optional MTP head)
    if m.output_head_rank is not None:
        head_params = d * int(m.output_head_rank) + int(m.output_head_rank) * int(
            m.vocab_size
        )
    else:
        head_params = d * int(m.vocab_size)
    fwd_trunk_flops += 2 * head_params
    if m.mtp_heads > 0:
        # 1-block MTP transformer + projection
        fwd_trunk_flops += 2 * (2 * d * d + 4 * d * d + 3 * d * int(m.ffn_dim)) + (
            2 * d * seq_len
        )

    # Engram lexical memory projections vs O(1) table fetches
    engram_rows = 0
    engram_bytes = 0
    if m.memory == "ngram":
        n_sites = (
            len(m.memory_block_sites) if m.memory_injection == "after_block" else 1
        )
        n_orders = len(m.memory_ngram_orders) if m.memory_ngram_orders else 1
        h_eng = int(m.memory_hash_heads)
        md = int(m.memory_dim)
        stream_dim = n_orders * h_eng * md
        # key_proj + value_proj + ContextKeyGate dot product per site
        fwd_fast_flops += n_sites * (2 * (2 * stream_dim * d) + 2 * d)
        engram_rows = n_sites * n_orders * h_eng
        bytes_per_elem = 1 if m.memory_storage_dtype == "fp8_e4m3_rowscale" else 2
        engram_bytes = engram_rows * md * bytes_per_elem
    elif m.memory == "byte":
        md = int(m.memory_dim)
        fwd_fast_flops += 2 * md * d
        engram_rows = 1
        engram_bytes = md * 2

    fwd_active = fwd_trunk_flops + fwd_fast_flops
    # Standard 3x forward-to-training FLOP multiplier (1x fwd + 2x bwd)
    train_trunk = 3 * fwd_trunk_flops
    train_fast = 3 * fwd_fast_flops
    train_active = train_trunk + train_fast

    return IsoFlopProfile(
        total_parameters=int(inv.total),
        active_parameters_per_token=int(inv.active_per_token),
        dense_trunk_parameters=dense_trunk_params,
        fast_weight_adapter_parameters=fast_weight_adapter_params,
        sparse_lookup_parameters=sparse_lookup_params,
        forward_dense_trunk_flops_per_token=fwd_trunk_flops,
        forward_fast_weight_flops_per_token=fwd_fast_flops,
        forward_active_flops_per_token=fwd_active,
        training_dense_trunk_flops_per_token=train_trunk,
        training_fast_weight_flops_per_token=train_fast,
        training_active_flops_per_token=train_active,
        pkm_lookup_rows_per_token=pkm_rows,
        engram_lookup_rows_per_token=engram_rows,
        sparse_lookup_bytes_per_token=pkm_bytes + engram_bytes,
    )
