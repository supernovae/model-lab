"""Explicit pre-norm dense decoder language model."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import nullcontext
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn

from klab.components import build as build_component
from klab.model.cache import (
    AttentionKVCache,
    GenerationCache,
    IncrementalCacheCapability,
)
from klab.model.engram_stream_metrics import (
    MAX_STREAMS_PER_MODEL,
    MAX_STREAMS_PER_SITE,
    STREAM_METRICS,
    stream_prefix,
)
from klab.model.memory import build_token_memory
from klab.model.moe import diagnostic_writes_enabled, suppress_diagnostic_writes
from klab.model.norm import RMSNorm

if TYPE_CHECKING:
    from klab.config.darkmatter import GradientRoutingConfig
    from klab.config.models import AttentionConfig, ModelConfig


def _offers(module: nn.Module, method: str) -> bool:
    return callable(getattr(module, method, None))


class DecoderBlock(nn.Module):
    """Pre-norm block around one registered attention and one feed-forward module.

    The block knows no concrete kind. A module that offers ``forward_with_aux``
    receives the target mask and diagnostics policy and returns an auxiliary
    loss; one that offers ``create_cache``/``forward_cached`` and names a
    ``cache_backend`` can decode incrementally.
    """

    def __init__(self, model: ModelConfig, attention: AttentionConfig) -> None:
        super().__init__()
        if (
            model.num_kv_heads is not None
            and model.num_kv_heads != model.num_heads
            and (
                attention.kind in {"mla", "block_sparse"}
                or (
                    attention.kind == "local_selected"
                    and attention.latent_dim is not None
                )
            )
        ):
            raise ValueError(
                "grouped-query attention is supported only for dense, "
                "sliding_window, or non-latent local_selected attention"
            )
        self.norm1 = RMSNorm(model.hidden_dim, model.rms_norm_eps)
        self.attention: nn.Module = build_component(
            "attention", attention.kind, model, attention, attention.params
        )
        self.norm2 = RMSNorm(model.hidden_dim, model.rms_norm_eps)
        self.ffn: nn.Module = build_component(
            "ffn", model.ffn, model, attention, model.ffn_params
        )
        self._attention_aux = _offers(self.attention, "forward_with_aux")
        self._ffn_aux = _offers(self.ffn, "forward_with_aux")
        if model.subspace_bus is not None and model.subspace_bus.enabled:
            from klab.model.darkmatter import SubspaceBusMixer

            self.bus_mixer: SubspaceBusMixer | None = SubspaceBusMixer(
                model.hidden_dim, model.subspace_bus, model.rms_norm_eps
            )
        else:
            self.bus_mixer = None
        if model.trunk_loop is not None and model.trunk_loop.num_loops > 1:
            from klab.model.darkmatter import SharedKVLoopAdapter

            self.loop_adapter: SharedKVLoopAdapter | None = SharedKVLoopAdapter(
                model.hidden_dim,
                model.num_heads,
                model.num_kv_heads,
                model.trunk_loop,
            )
            self.num_loops = int(model.trunk_loop.num_loops)
        else:
            self.loop_adapter = None
            self.num_loops = 1

    def _attention_subblock(
        self,
        x: Tensor,
        *,
        valid_target_mask: Tensor | None = None,
        diagnostics: Literal["scalar", "full"] = "scalar",
        loop_index: int = 0,
        shared_kv: tuple[Tensor, Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, tuple[Tensor, Tensor] | None]:
        attention_input = self.norm1(x)
        next_kv = shared_kv
        if self.loop_adapter is not None:
            from klab.model.attention.dense import DenseAttention

            assert isinstance(self.attention, DenseAttention)
            attention, next_kv = self.loop_adapter.forward_pass(
                self.attention,
                attention_input,
                loop_index=loop_index,
                shared_kv=shared_kv,
            )
            auxiliary_loss = None
        elif self._attention_aux:
            attention, auxiliary_loss = self.attention.forward_with_aux(
                attention_input,
                valid_target_mask=valid_target_mask,
                diagnostics=diagnostics,
            )
        else:
            attention = self.attention(attention_input)
            auxiliary_loss = None
        x = x + attention
        return (
            x,
            (x.new_zeros(()) if auxiliary_loss is None else auxiliary_loss),
            next_kv,
        )

    def _ffn_subblock(
        self,
        x: Tensor,
        *,
        valid_target_mask: Tensor | None = None,
        diagnostics: Literal["scalar", "full"] = "scalar",
        loop_index: int = 0,
        trunk_valve_scale: Tensor | None = None,
        mem_valve_scale: Tensor | None = None,
        abstain_structural_weight: Tensor | None = None,
        abstain_reg_weight: float = 0.0,
    ) -> tuple[Tensor, Tensor]:
        from klab.model.darkmatter import apply_gradient_valve
        from klab.model.ultramem_v2 import UltraMemV2FFN

        if isinstance(self.ffn, UltraMemV2FFN):
            ffn_output, ffn_loss = self.ffn(
                self.norm2(x),
                loop_index=loop_index,
                trunk_valve_scale=trunk_valve_scale,
                mem_valve_scale=mem_valve_scale,
                abstain_structural_weight=abstain_structural_weight,
                abstain_reg_weight=abstain_reg_weight,
                valid_target_mask=valid_target_mask,
                return_aux=True,
            )
        elif self._ffn_aux:
            ffn_output, ffn_loss = self.ffn.forward_with_aux(
                self.norm2(x),
                valid_target_mask=valid_target_mask,
                diagnostics=diagnostics,
            )
            ffn_output = apply_gradient_valve(ffn_output, trunk_valve_scale)
        else:
            ffn_output = self.ffn(self.norm2(x))
            ffn_output = apply_gradient_valve(ffn_output, trunk_valve_scale)
            ffn_loss = None
        return ffn_output, x.new_zeros(()) if ffn_loss is None else ffn_loss

    def forward_with_aux(
        self,
        x: Tensor,
        *,
        valid_target_mask: Tensor | None = None,
        diagnostics: Literal["scalar", "full"] = "scalar",
        checkpoint_ffn: bool = False,
        on_ffn_recompute: Callable[[], None] | None = None,
        trunk_valve_scale: Tensor | None = None,
        mem_valve_scale: Tensor | None = None,
        abstain_structural_weight: Tensor | None = None,
        abstain_reg_weight: float = 0.0,
    ) -> tuple[Tensor, Tensor]:
        total_aux = x.new_zeros(())
        shared_kv: tuple[Tensor, Tensor] | None = None
        for loop_idx in range(self.num_loops):
            x, attn_aux, shared_kv = self._attention_subblock(
                x,
                valid_target_mask=valid_target_mask,
                diagnostics=diagnostics,
                loop_index=loop_idx,
                shared_kv=shared_kv,
            )
            if checkpoint_ffn and self.training and torch.is_grad_enabled():

                def run_ffn(
                    hidden: Tensor, cur_loop: int = loop_idx
                ) -> tuple[Tensor, Tensor]:
                    if not diagnostic_writes_enabled() and on_ffn_recompute is not None:
                        on_ffn_recompute()
                    return self._ffn_subblock(
                        hidden,
                        valid_target_mask=valid_target_mask,
                        diagnostics=diagnostics,
                        loop_index=cur_loop,
                        trunk_valve_scale=trunk_valve_scale,
                        mem_valve_scale=mem_valve_scale,
                        abstain_structural_weight=abstain_structural_weight,
                        abstain_reg_weight=abstain_reg_weight,
                    )

                def checkpoint_context() -> tuple[object, object]:
                    return nullcontext(), suppress_diagnostic_writes()

                ffn_output, ffn_loss = torch.utils.checkpoint.checkpoint(
                    run_ffn,
                    x,
                    use_reentrant=False,
                    preserve_rng_state=True,
                    context_fn=checkpoint_context,
                )
            else:
                ffn_output, ffn_loss = self._ffn_subblock(
                    x,
                    valid_target_mask=valid_target_mask,
                    diagnostics=diagnostics,
                    loop_index=loop_idx,
                    trunk_valve_scale=trunk_valve_scale,
                    mem_valve_scale=mem_valve_scale,
                    abstain_structural_weight=abstain_structural_weight,
                    abstain_reg_weight=abstain_reg_weight,
                )
            if (
                self.bus_mixer is not None
                and type(self.ffn).__name__ == "UltraMemV2FFN"
            ):
                # Keep SwiGLU on full stream while Gate-Zero mixing cross-bus channels
                x = x + ffn_output
                x = self.bus_mixer(x)
            else:
                x = x + ffn_output
                if self.bus_mixer is not None:
                    x = self.bus_mixer(x)
            total_aux = total_aux + attn_aux + ffn_loss
        return x, total_aux

    @property
    def cache_backend(self) -> str | None:
        """Name of the attention's incremental cache layout, or ``None``."""
        if self.loop_adapter is not None:
            return None
        if not (
            _offers(self.attention, "create_cache")
            and _offers(self.attention, "forward_cached")
        ):
            return None
        return getattr(self.attention, "cache_backend", None)

    def forward_cached(
        self, x: Tensor, cache: AttentionKVCache
    ) -> tuple[Tensor, AttentionKVCache]:
        """Inference-only incremental block evaluation without auxiliary diagnostics."""
        attention_input = self.norm1(x)
        if self.cache_backend is None:
            raise TypeError(
                f"{type(self.attention).__name__} requires prefix recomputation"
            )
        attention, next_cache = self.attention.forward_cached(attention_input, cache)
        x = x + attention
        x = x + self.ffn(self.norm2(x))
        if self.bus_mixer is not None:
            x = self.bus_mixer(x)
        return x, next_cache

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_with_aux(x)[0]


def initialize_module(module: nn.Module) -> None:
    if getattr(module, "_klab_zero_init", False) and hasattr(module, "weight"):
        nn.init.zeros_(module.weight)
        return
    init_hook = getattr(module, "_klab_init", None)
    if callable(init_hook):
        init_hook()
        return
    if isinstance(module, (nn.Linear, nn.Embedding)) and module.weight.requires_grad:
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    elif isinstance(module, RMSNorm):
        nn.init.ones_(module.weight)


class DenseLM(nn.Module):
    def __init__(self, model: ModelConfig, attention: AttentionConfig) -> None:
        super().__init__()
        self.config = model
        self.embedding = nn.Embedding(model.vocab_size, model.hidden_dim)
        if model.role_embeddings:
            self.role_embedding: nn.Embedding | None = nn.Embedding(4, model.hidden_dim)
            self.role_embedding._klab_zero_init = True  # type: ignore[attr-defined]
        else:
            self.role_embedding = None
        layer_specs = model.layer_specs(attention)
        has_ultramem = any(
            layer_model.ffn == "ultramem_v2" for layer_model, _ in layer_specs
        )
        if has_ultramem:
            from klab.model.ultramem_v2 import (
                bind_shared_ultramem_pools,
                ultramem_shared_pool_scope,
            )

            with ultramem_shared_pool_scope():
                self.blocks = nn.ModuleList(
                    DecoderBlock(layer_model, layer_attention)
                    for layer_model, layer_attention in layer_specs
                )
            bind_shared_ultramem_pools(self)
        else:
            self.blocks = nn.ModuleList(
                DecoderBlock(layer_model, layer_attention)
                for layer_model, layer_attention in layer_specs
            )
        self.norm = RMSNorm(model.hidden_dim, model.rms_norm_eps)
        independent_memory = model.memory == "ngram" and model.memory_independent_init
        memory_rng = torch.get_rng_state() if independent_memory else None
        self.memory: nn.Module | None = (
            None
            if model.memory == "none"
            else build_component(
                "memory", model.memory, model, attention, model.memory_params
            )
        )
        self.extra_memories = nn.ModuleDict(
            {
                str(site): build_token_memory(model, site)
                for site in model.memory_block_sites[1:]
            }
        )
        if memory_rng is not None:
            torch.set_rng_state(memory_rng)
        if model.memory == "ngram" and model.memory_storage == "tiered_nvme":
            from klab.model.engram_nvme import (
                TieredNVMeEngramStore,
                current_engram_runtime,
            )

            runtime = current_engram_runtime() or {}
            store = runtime.get("tiered_store")
            if store is None and not runtime.get("tiered_worker_only", False):
                assert model.memory_nvme_dir is not None
                store = TieredNVMeEngramStore(
                    model.memory_nvme_dir,
                    model.memory_table_sizes,
                    model.memory_dim,
                    storage_dtype=model.memory_storage_dtype,
                    hot_cache_gib=model.memory_hot_cache_gib,
                    io_mode=model.memory_io_mode,
                    lr_multiplier=float(runtime.get("lr_multiplier", 5.0)),
                    weight_decay=float(runtime.get("weight_decay", 0.0)),
                    init_seed=model.memory_hash_seed,
                    sizing_path=model.memory_hot_cache_sizing_path,
                )
            self._tiered_nvme_engram_store = store
            if store is not None:
                if self.memory is not None and hasattr(self.memory, "_tiered_store"):
                    self.memory._tiered_store = store
                for extra in self.extra_memories.values():
                    if hasattr(extra, "_tiered_store"):
                        extra._tiered_store = store
        else:
            self._tiered_nvme_engram_store = None
        rank = model.output_head_rank
        # A factored head projects to the rank first; ``output`` then maps
        # rank -> vocabulary, so every loss path keeps using output.weight.
        self.output_down = (
            nn.Linear(model.hidden_dim, rank, bias=False) if rank is not None else None
        )
        self.output = nn.Linear(rank or model.hidden_dim, model.vocab_size, bias=False)
        if model.mtp_heads > 0:
            from klab.model.mtp import MTPHead

            self.mtp: MTPHead | None = MTPHead(model, attention)
        else:
            self.mtp = None
        if model.pointer_head is not None and model.pointer_head.enabled:
            from klab.model.darkmatter import CPLMPointerHead

            self.pointer_head: CPLMPointerHead | None = CPLMPointerHead(
                model.hidden_dim,
                model.vocab_size,
                model.pointer_head,
                model.rms_norm_eps,
            )
        else:
            self.pointer_head = None
        if model.jepa_head is not None and model.jepa_head.enabled:
            from klab.model.darkmatter import LatentJEPAHead

            self.jepa_head: LatentJEPAHead | None = LatentJEPAHead(
                model.hidden_dim, model.jepa_head, model.rms_norm_eps
            )
        else:
            self.jepa_head = None
        self._last_trunk_hidden: Tensor | None = None
        self._last_pointer_context: tuple[Tensor, Tensor] | None = None
        self._last_cached_hidden: Tensor | None = None
        if independent_memory:
            memory, extras = self.memory, self.extra_memories
            self.memory = None
            self.extra_memories = nn.ModuleDict()
            self.apply(self._initialize)
            with torch.random.fork_rng(devices=[]):
                memory.apply(self._initialize)
                extras.apply(self._initialize)
            self.memory, self.extra_memories = memory, extras
        else:
            self.apply(self._initialize)
        if model.tie_embeddings:
            self.output.weight = self.embedding.weight
        self._forward_block_calls = 0
        self._cache_owner = object()
        self._recomputed_block_calls = 0
        self._recomputation_strategy: Literal[
            "transformer_block", "transformer_block_and_attention", "ffn_only"
        ] = "transformer_block"
        self._recomputation_every_n_layers: int = 1
        # Called before every block runs, including its recomputation during
        # backward. Training uses it to stop an update that outgrows the device.
        self.before_block: Callable[[], None] | None = None
        self._bypass_engram = False
        self._bypass_engram_sites: frozenset[int] = frozenset()

    _initialize = staticmethod(initialize_module)

    @property
    def bypass_engram(self) -> bool:
        return self._bypass_engram

    @bypass_engram.setter
    def bypass_engram(self, enabled: bool) -> None:
        if enabled and (self.training or self.config.memory != "ngram"):
            raise ValueError("Engram bypass needs an evaluation-mode ngram model")
        if enabled != self._bypass_engram:
            self._bypass_engram = enabled
            # Projected keys and values may include memory from preceding blocks.
            self._cache_owner = object()

    @property
    def bypass_engram_sites(self) -> frozenset[int]:
        return self._bypass_engram_sites

    @bypass_engram_sites.setter
    def bypass_engram_sites(
        self, sites: frozenset[int] | set[int] | tuple[int, ...]
    ) -> None:
        resolved = frozenset(int(site) for site in sites)
        if resolved and (self.training or self.config.memory != "ngram"):
            raise ValueError("Engram site bypass needs an evaluation-mode ngram model")
        if resolved != self._bypass_engram_sites:
            self._bypass_engram_sites = resolved
            self._cache_owner = object()

    def _site_engram_bypassed(self, block_index: int | None) -> bool:
        if self._bypass_engram:
            return True
        if not self._bypass_engram_sites:
            return False
        if block_index is not None:
            return block_index in self._bypass_engram_sites
        primary_sites = self.config.memory_block_sites
        if primary_sites:
            return primary_sites[0] in self._bypass_engram_sites
        return False

    def _apply_memory(
        self,
        hidden: Tensor,
        token_ids: Tensor,
        byte_addresses: Tensor | None,
        *,
        mask: Tensor | None = None,
        cache: GenerationCache | None = None,
        position_mask: Tensor | None = None,
        block_index: int | None = None,
        mem_valve_scale: Tensor | None = None,
    ) -> Tensor:
        if self._site_engram_bypassed(block_index):
            return hidden
        extra_key = str(block_index)
        memory = self.memory
        if extra_key in self.extra_memories:
            memory = self.extra_memories[extra_key]
        if memory is None:
            return hidden
        if mask is not None and (
            mask.dtype != torch.bool or mask.shape != hidden.shape[:2]
        ):
            raise ValueError("memory mask must be boolean and align with hidden states")
        if getattr(memory, "address_source", "tokens") == "bytes":
            if byte_addresses is None:
                raise ValueError(
                    "byte-addressed memory requires prepared byte addresses"
                )
            updated = memory(hidden, byte_addresses)
        elif cache is not None:
            if mask is not None and getattr(memory, "conv", None) is not None:
                raise ValueError("convolved token memory does not support memory_mask")
            if not _offers(memory, "forward_last"):
                raise TypeError(
                    f"{type(memory).__name__} requires prefix recomputation"
                )
            history = (
                cache.memory_histories.get(extra_key)
                if extra_key in self.extra_memories
                else cache.memory_history
            )
            updated, next_history = memory.forward_last(hidden, token_ids, history)
            if extra_key in self.extra_memories:
                if next_history is not None:
                    cache.memory_histories[extra_key] = next_history
            else:
                cache.memory_history = next_history
        else:
            if mask is not None and getattr(memory, "conv", None) is not None:
                raise ValueError("convolved token memory does not support memory_mask")
            updated = memory(hidden, token_ids, position_mask=position_mask)

        delta = updated - hidden
        if mem_valve_scale is not None:
            from klab.model.darkmatter import apply_gradient_valve

            delta = apply_gradient_valve(delta, mem_valve_scale)
        if (
            self.config.subspace_bus is not None
            and self.config.subspace_bus.enabled
            and len(self.blocks) > 0
        ):
            ref_block = (
                self.blocks[block_index]
                if block_index is not None and 0 <= block_index < len(self.blocks)
                else self.blocks[0]
            )
            if ref_block.bus_mixer is not None:
                delta = ref_block.bus_mixer.route_memory_delta(delta)
        routed = hidden + delta
        return (
            routed if mask is None else torch.where(mask.unsqueeze(-1), routed, hidden)
        )

    def forward_with_aux(
        self,
        input_ids: Tensor,
        *,
        byte_addresses: Tensor | None = None,
        memory_mask: Tensor | None = None,
        valid_target_mask: Tensor | None = None,
        activation_checkpointing: bool = False,
        activation_checkpointing_strategy: Literal[
            "transformer_block", "transformer_block_and_attention", "ffn_only"
        ]
        | None = None,
        activation_checkpointing_every_n_layers: int | None = None,
        diagnostics: Literal["scalar", "full"] = "scalar",
        return_hidden: bool = False,
        position_mask: Tensor | None = None,
        role_ids: Tensor | None = None,
        routing_scores: Tensor | None = None,
        gradient_routing: GradientRoutingConfig | None = None,
    ) -> tuple[Tensor, Tensor]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if input_ids.shape[1] > self.config.max_seq_len:
            raise ValueError("input sequence exceeds model.max_seq_len")
        if diagnostics not in ("scalar", "full"):
            raise ValueError(f"unknown diagnostics policy: {diagnostics}")
        self._forward_block_calls = 0
        self._recomputed_block_calls = 0
        strategy = (
            self._recomputation_strategy
            if activation_checkpointing_strategy is None
            else activation_checkpointing_strategy
        )
        every_n = (
            self._recomputation_every_n_layers
            if activation_checkpointing_every_n_layers is None
            else activation_checkpointing_every_n_layers
        )
        if every_n < 1:
            raise ValueError("activation_checkpointing_every_n_layers must be >= 1")
        trunk_valve: Tensor | None = None
        mem_valve: Tensor | None = None
        abstain_struct: Tensor | None = None
        abstain_reg_w = 0.0
        if (
            gradient_routing is not None
            and gradient_routing.enabled
            and self.training
            and torch.is_grad_enabled()
        ):
            from klab.model.darkmatter import (
                compute_online_ngram_surprise_u8,
                compute_valve_scales,
            )

            if routing_scores is not None:
                eff_scores = routing_scores
            elif gradient_routing.mode == "online_ngram":
                eff_scores = compute_online_ngram_surprise_u8(input_ids)
            else:
                raise ValueError(
                    "gradient_routing.mode='sidecar' requires batch routing_scores; "
                    "run `klab data score-routing --prepared-root <DIR>` on a TokenBlockDataset"
                )
            trunk_valve, mem_valve, abstain_struct = compute_valve_scales(
                eff_scores, gradient_routing
            )
            abstain_reg_w = float(gradient_routing.abstain_reg_weight)

        x = self.embedding(input_ids)
        if self.role_embedding is not None:
            if role_ids is None:
                x = x + self.role_embedding.weight[0]
            else:
                x = x + self.role_embedding(role_ids)
        if self.config.memory_injection == "embedding":
            x = self._apply_memory(
                x,
                input_ids,
                byte_addresses,
                mask=memory_mask,
                position_mask=position_mask,
                mem_valve_scale=mem_valve,
            )
        auxiliary_loss = x.new_zeros(())
        for block_index, block in enumerate(self.blocks):
            if self.before_block is not None:
                self.before_block()
            checkpoint_block = (
                activation_checkpointing
                and (block_index % every_n == 0)
                and self.training
                and torch.is_grad_enabled()
            )
            if checkpoint_block:
                if strategy == "ffn_only":
                    self._forward_block_calls += 1

                    def on_ffn_recompute() -> None:
                        self._recomputed_block_calls += 1
                        if self.before_block is not None:
                            self.before_block()

                    x, block_aux = block.forward_with_aux(
                        x,
                        valid_target_mask=valid_target_mask,
                        diagnostics=diagnostics,
                        checkpoint_ffn=True,
                        on_ffn_recompute=on_ffn_recompute,
                        trunk_valve_scale=trunk_valve,
                        mem_valve_scale=mem_valve,
                        abstain_structural_weight=abstain_struct,
                        abstain_reg_weight=abstain_reg_w,
                    )
                else:

                    def run_block(
                        hidden: Tensor, current: DecoderBlock = block
                    ) -> tuple[Tensor, Tensor]:
                        if diagnostic_writes_enabled():
                            self._forward_block_calls += 1
                        else:
                            self._recomputed_block_calls += 1
                            if self.before_block is not None:
                                self.before_block()
                        return current.forward_with_aux(
                            hidden,
                            valid_target_mask=valid_target_mask,
                            diagnostics=diagnostics,
                            trunk_valve_scale=trunk_valve,
                            mem_valve_scale=mem_valve,
                            abstain_structural_weight=abstain_struct,
                            abstain_reg_weight=abstain_reg_w,
                        )

                    def checkpoint_context() -> tuple[object, object]:
                        return nullcontext(), suppress_diagnostic_writes()

                    x, block_aux = torch.utils.checkpoint.checkpoint(
                        run_block,
                        x,
                        use_reentrant=False,
                        preserve_rng_state=True,
                        context_fn=checkpoint_context,
                    )
            else:
                self._forward_block_calls += 1
                x, block_aux = block.forward_with_aux(
                    x,
                    valid_target_mask=valid_target_mask,
                    diagnostics=diagnostics,
                    trunk_valve_scale=trunk_valve,
                    mem_valve_scale=mem_valve,
                    abstain_structural_weight=abstain_struct,
                    abstain_reg_weight=abstain_reg_w,
                )
            if (
                self.config.memory_injection == "after_block"
                and block_index in self.config.memory_block_sites
            ):
                x = self._apply_memory(
                    x,
                    input_ids,
                    byte_addresses,
                    mask=memory_mask,
                    position_mask=position_mask,
                    block_index=block_index,
                    mem_valve_scale=mem_valve,
                )
            auxiliary_loss = auxiliary_loss + block_aux
        x = self.norm(x)
        if self.config.memory_injection == "final":
            x = self._apply_memory(
                x,
                input_ids,
                byte_addresses,
                mask=memory_mask,
                position_mask=position_mask,
                mem_valve_scale=mem_valve,
            )
        if self.jepa_head is not None and self.training and torch.is_grad_enabled():
            auxiliary_loss = (
                auxiliary_loss
                + self.jepa_head(x, valid_target_mask=valid_target_mask).float()
            )
        self._last_trunk_hidden = (
            x
            if (self.mtp is not None and self.training and torch.is_grad_enabled())
            else None
        )
        raw_post_norm_hidden = x
        self._last_pointer_context = (
            (raw_post_norm_hidden, input_ids)
            if (self.pointer_head is not None and return_hidden)
            else None
        )
        if self.output_down is not None:
            x = self.output_down(x)
        if return_hidden:
            return x, auxiliary_loss
        out_logits = self.output(x)
        if self.pointer_head is not None:
            out_logits = self.pointer_head.mix_logits(
                out_logits, raw_post_norm_hidden, input_ids
            )
        return out_logits, auxiliary_loss

    def _record_engram_stream_metrics(self, result: dict[str, Tensor]) -> None:
        # Reuse detached counters already computed for site aggregates. There is
        # no additional hashing, reduction, or host/device transfer here.
        sites = (
            [
                (f"engram/port/{site}/", memory)
                for site, memory in [
                    (str(self.config.memory_block_sites[0]), self.memory),
                    *self.extra_memories.items(),
                ]
            ]
            if self.config.memory_block_indices
            else [("engram/", self.memory)]
        )
        emitted = 0
        for site, memory in sites:
            diagnostic = getattr(memory, "last_diagnostics", None)
            if diagnostic is None:
                continue
            for index, stream in enumerate(diagnostic.streams[:MAX_STREAMS_PER_SITE]):
                if emitted == MAX_STREAMS_PER_MODEL:
                    return
                order_index, head = divmod(index, memory.hash_heads)
                prefix = stream_prefix(site, memory.ngram_orders[order_index], head)
                for name, (field, _) in STREAM_METRICS.items():
                    result[prefix + name] = getattr(stream, field).detach()
                emitted += 1

    def architecture_metric_tensors(
        self, *, engram_stream_diagnostics: bool = False
    ) -> dict[str, Tensor]:
        """Detached scalar diagnostics from the most recent forward on this device.

        The engine deliberately materializes these only at its update boundary so
        accelerator accumulation does not synchronize once per microbatch.
        """
        result: dict[str, Tensor] = {}
        if self.memory is not None and _offers(self.memory, "metric_tensors"):
            for name, value in self.memory.metric_tensors().items():
                result[f"memory/{name}"] = value.detach()
        elif (
            self.memory is not None
            and getattr(self.memory, "last_diagnostics", None) is not None
        ):
            diagnostic = self.memory.last_diagnostics
            for name in (
                "lookup_count",
                "unique_addresses",
                "collision_count",
                "bucket_reuse_rate",
                "table_utilization",
                "maximum_address_fraction",
                "gate_mean",
                "value_norm",
                "hidden_norm",
            ):
                result[f"engram/{name}"] = getattr(diagnostic, name).detach()
            result[f"engram/injection/{self.config.memory_injection}"] = (
                diagnostic.gate_mean.new_ones(()).detach()
            )
        if self.config.memory_block_indices:
            ports = {
                str(self.config.memory_block_sites[0]): self.memory,
                **dict(self.extra_memories.items()),
            }
            for site, memory in ports.items():
                diagnostic = memory.last_diagnostics
                if diagnostic is not None:
                    for name in (
                        "lookup_count",
                        "unique_addresses",
                        "collision_count",
                        "bucket_reuse_rate",
                        "table_utilization",
                        "maximum_address_fraction",
                        "gate_mean",
                        "value_norm",
                        "hidden_norm",
                    ):
                        result[f"engram/port/{site}/{name}"] = getattr(
                            diagnostic, name
                        ).detach()
            diagnostics = [
                memory.last_diagnostics
                for memory in ports.values()
                if memory.last_diagnostics is not None
            ]
            if diagnostics:
                total_lookups = sum(item.lookup_count for item in diagnostics)
                unique = sum(item.unique_addresses for item in diagnostics)
                result["engram/lookup_count"] = total_lookups
                result["engram/unique_addresses"] = unique
                result["engram/collision_count"] = total_lookups - unique
                result["engram/bucket_reuse_rate"] = (
                    total_lookups - unique
                ).float() / total_lookups.clamp_min(1)
                if diagnostics[0].document_scoped:
                    result["engram/table_utilization"] = sum(
                        memory.last_diagnostics.table_utilization
                        * sum(memory.table_sizes)
                        for memory in ports.values()
                    ) / sum(sum(memory.table_sizes) for memory in ports.values())
                    result["engram/maximum_address_fraction"] = torch.stack(
                        [item.maximum_address_fraction for item in diagnostics]
                    ).mean()
                else:
                    result["engram/table_utilization"] = unique.float() / sum(
                        sum(memory.table_sizes) for memory in ports.values()
                    )
                    result["engram/maximum_address_fraction"] = torch.stack(
                        [
                            item.maximum_address_fraction
                            * item.lookup_count
                            / total_lookups.clamp_min(1)
                            for item in diagnostics
                        ]
                    ).max()
                for name in ("gate_mean", "value_norm", "hidden_norm"):
                    result[f"engram/{name}"] = torch.stack(
                        [getattr(item, name) for item in diagnostics]
                    ).mean()
        if engram_stream_diagnostics and self.config.memory == "ngram":
            self._record_engram_stream_metrics(result)
        tiered_store = getattr(self, "_tiered_nvme_engram_store", None)
        if tiered_store is not None:
            hits = float(tiered_store.hot_cache_hits)
            misses = float(tiered_store.hot_cache_misses)
            total_reqs = hits + misses
            hit_rate = hits / total_reqs if total_reqs > 0.0 else 1.0
            touched_frac = tiered_store.touched_row_fraction()
            result["engram/tiered_hot_cache_hit_rate"] = torch.tensor(
                hit_rate, dtype=torch.float32
            )
            result["engram/tiered_touched_row_fraction"] = torch.tensor(
                touched_frac, dtype=torch.float32
            )
            result["engram/tiered_step_count"] = torch.tensor(
                float(tiered_store.step_count), dtype=torch.float32
            )
        for index, block in enumerate(self.blocks):
            for slot, module in (("ffn", block.ffn), ("attention", block.attention)):
                if not _offers(module, "metric_tensors"):
                    continue
                namespace = getattr(module, "metric_namespace", slot)
                for name, value in module.metric_tensors().items():
                    result[f"{namespace}/layer_{index}/{name}"] = value.detach()
        return result

    @property
    def incremental_cache_capability(self) -> IncrementalCacheCapability:
        """Describe whether this architecture can decode from projected K/V state."""
        backends: list[str] = []
        for block in self.blocks:
            backend = block.cache_backend
            if backend is None:
                return IncrementalCacheCapability(
                    False,
                    getattr(
                        block.attention,
                        "cache_unsupported_reason",
                        f"{type(block.attention).__name__} keeps no incremental "
                        "cache; generation recomputes the active prefix",
                    ),
                )
            if backend not in backends:
                backends.append(backend)
        memory = self.memory
        if (
            memory is not None
            and getattr(memory, "address_source", "tokens") == "tokens"
            and not _offers(memory, "forward_last")
        ):
            return IncrementalCacheCapability(
                False,
                f"{type(memory).__name__} has no incremental lookup; generation "
                "recomputes the active prefix",
            )
        return IncrementalCacheCapability(True, backend="+".join(sorted(backends)))

    @torch.no_grad()
    def forward_cached(
        self,
        input_ids: Tensor,
        *,
        cache_capacity: int | None = None,
        cache: GenerationCache | None = None,
        byte_addresses: Tensor | None = None,
        role_ids: Tensor | None = None,
    ) -> tuple[Tensor, GenerationCache]:
        """Return logits and bounded, owner-checked inference-only request state.

        A new request must state its total prompt-plus-generation capacity.
        Callers rebuild the cache at a context rollover so absolute RoPE positions
        retain the same reset semantics as full-prefix reference generation.
        """
        if self.training:
            raise RuntimeError(
                "forward_cached is inference-only; call model.eval() first"
            )
        capability = self.incremental_cache_capability
        if not capability.supported:
            raise RuntimeError(capability.reason)
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, non-empty sequence]")
        if input_ids.device != self.embedding.weight.device:
            raise ValueError("input_ids device does not match model parameters")
        projection_dtype = (
            torch.get_autocast_dtype(input_ids.device.type)
            if torch.is_autocast_enabled(input_ids.device.type)
            else self.embedding.weight.dtype
        )
        if cache is None:
            if cache_capacity is None:
                raise ValueError(
                    "new cached requests require an explicit cache_capacity"
                )
            if type(cache_capacity) is not int:
                raise TypeError("cache_capacity must be an integer")
            if not 0 < cache_capacity <= self.config.max_seq_len:
                raise ValueError("cache_capacity must be within model.max_seq_len")
            if input_ids.shape[1] > cache_capacity:
                raise ValueError("input_ids exceed requested cache_capacity")
            layers = [
                block.attention.create_cache(
                    input_ids.shape[0],
                    cache_capacity,
                    device=input_ids.device,
                    dtype=projection_dtype,
                )
                for block in self.blocks
            ]
            pointer = (
                self.pointer_head.create_cache(
                    input_ids.shape[0],
                    cache_capacity,
                    device=input_ids.device,
                )
                if self.pointer_head is not None
                else None
            )
            cache = GenerationCache(
                layers=layers,
                input_ids=torch.empty(
                    (input_ids.shape[0], cache_capacity),
                    device=input_ids.device,
                    dtype=input_ids.dtype,
                ),
                length=0,
                capacity=cache_capacity,
                mode=capability.backend or "dense",
                owner=self._cache_owner,
                batch_size=input_ids.shape[0],
                device=input_ids.device,
                input_dtype=input_ids.dtype,
                pointer=pointer,
            )
        else:
            if cache_capacity is not None:
                raise ValueError("cache_capacity is set only when creating a cache")
            if cache.owner is not self._cache_owner:
                raise ValueError(
                    "generation cache belongs to a different model instance"
                )
            if (
                cache.mode != capability.backend
                or len(cache.layers) != len(self.blocks)
                or cache.length < 0
                or cache.length > cache.capacity
            ):
                raise ValueError("generation cache is incompatible with this model")
            if cache.length + input_ids.shape[1] > cache.capacity:
                raise ValueError(
                    "generation cache capacity exceeded; rebuild the active context"
                )
            if (
                cache.input_ids.shape != (cache.batch_size, cache.capacity)
                or cache.input_ids.device != cache.device
                or cache.input_ids.dtype != cache.input_dtype
            ):
                raise ValueError("generation cache input-ID storage is invalid")
            if any(
                layer.length != cache.length
                or layer.position != cache.length
                or layer.capacity != cache.capacity
                for layer in cache.layers
            ):
                raise ValueError("generation cache layers are inconsistent")
            for block, layer in zip(self.blocks, cache.layers, strict=True):
                layout = getattr(block.attention, "cache_layout", None)
                if layout is None:
                    continue
                kv_heads, key_dim, value_dim = layout
                if (
                    layer.key.shape
                    != (cache.batch_size, kv_heads, cache.capacity, key_dim)
                    or layer.value.shape
                    != (cache.batch_size, kv_heads, cache.capacity, value_dim)
                    or layer.key.device != input_ids.device
                    or layer.value.device != input_ids.device
                    or layer.key.dtype != projection_dtype
                    or layer.value.dtype != projection_dtype
                    or layer.key.requires_grad
                    or layer.value.requires_grad
                    or layer.key.grad_fn is not None
                    or layer.value.grad_fn is not None
                ):
                    raise ValueError(
                        "generation cache layer shape, device, or dtype is invalid"
                    )
            if self.pointer_head is not None:
                ptr = cache.pointer
                if ptr is None:
                    raise ValueError("generation cache is missing pointer cache")
                if (
                    ptr.length != cache.length
                    or ptr.capacity != cache.capacity
                    or ptr.key.shape
                    != (cache.batch_size, cache.capacity, self.pointer_head.proj_dim)
                    or ptr.token_ids.shape != (cache.batch_size, cache.capacity)
                    or ptr.key.device != input_ids.device
                    or ptr.token_ids.device != input_ids.device
                    or ptr.key.dtype != torch.float32
                    or ptr.token_ids.dtype != torch.int64
                    or ptr.key.requires_grad
                    or ptr.key.grad_fn is not None
                    or ptr.token_ids.requires_grad
                    or ptr.token_ids.grad_fn is not None
                ):
                    raise ValueError("generation cache pointer state is invalid")
            elif cache.pointer is not None:
                raise ValueError("generation cache contains unexpected pointer cache")
        if getattr(self.memory, "address_source", "tokens") == "bytes":
            if byte_addresses is None:
                raise ValueError(
                    "byte-addressed memory requires prepared byte addresses"
                )
            if (
                byte_addresses.shape != input_ids.shape
                or byte_addresses.device != input_ids.device
            ):
                raise ValueError(
                    "byte_addresses must match cached input IDs in shape and device"
                )
        primary_site = (
            self.config.memory_block_sites[0]
            if self.config.memory_block_sites
            else None
        )
        if (
            not self._site_engram_bypassed(primary_site)
            and getattr(self.memory, "conv", None) is not None
        ):
            expected_history = (
                cache.batch_size,
                self.memory.conv_history_length,
                self.config.hidden_dim,
            )
            history = cache.memory_history
            if cache.length and history is None:
                raise ValueError(
                    "generation cache is missing memory convolution history"
                )
            if history is not None and (
                history.shape != expected_history
                or history.device != input_ids.device
                or history.dtype != self.embedding.weight.dtype
                or history.requires_grad
                or history.grad_fn is not None
            ):
                raise ValueError(
                    "generation cache memory convolution history is invalid"
                )
        elif cache.memory_history is not None:
            raise ValueError("generation cache contains unexpected memory history")
        expected_extra = {
            key
            for key, memory in self.extra_memories.items()
            if not self._site_engram_bypassed(int(key))
            and getattr(memory, "conv", None) is not None
        }
        if set(cache.memory_histories) - expected_extra or (
            cache.length and set(cache.memory_histories) != expected_extra
        ):
            raise ValueError("generation cache extra memory histories mismatch")
        for key, history in cache.memory_histories.items():
            memory = self.extra_memories[key]
            if (
                history.shape
                != (
                    cache.batch_size,
                    memory.conv_history_length,
                    self.config.hidden_dim,
                )
                or history.device != input_ids.device
                or history.dtype != self.embedding.weight.dtype
                or history.requires_grad
                or history.grad_fn is not None
            ):
                raise ValueError("generation cache extra memory history is invalid")
        cache.append_input_ids(input_ids)
        full_ids = cache.input_ids[:, : cache.length]
        x = self.embedding(input_ids)
        if self.role_embedding is not None:
            if role_ids is None:
                x = x + self.role_embedding.weight[0]
            else:
                x = x + self.role_embedding(role_ids)
        if self.config.memory_injection == "embedding":
            x = self._apply_memory(x, full_ids, byte_addresses, cache=cache)
        for block_index, (block, layer_cache) in enumerate(
            zip(self.blocks, cache.layers, strict=True)
        ):
            x, _ = block.forward_cached(x, layer_cache)
            if (
                self.config.memory_injection == "after_block"
                and block_index in self.config.memory_block_sites
            ):
                x = self._apply_memory(
                    x, full_ids, byte_addresses, cache=cache, block_index=block_index
                )
        x = self.norm(x)
        if self.config.memory_injection == "final":
            x = self._apply_memory(x, full_ids, byte_addresses, cache=cache)
        self._last_cached_hidden = x if self.mtp is not None else None
        raw_post_norm_hidden = x
        if self.output_down is not None:
            x = self.output_down(x)
        out_logits = self.output(x)
        if self.pointer_head is not None:
            assert cache.pointer is not None
            out_logits = self.pointer_head.mix_logits_cached(
                out_logits, raw_post_norm_hidden, input_ids, cache.pointer
            )
        return out_logits, cache

    @torch.no_grad()
    def predict_mtp_cached(
        self,
        trunk_hidden: Tensor,
        next_token_ids: Tensor,
        mtp_cache: AttentionKVCache,
    ) -> tuple[Tensor, AttentionKVCache]:
        """Run the MTP head incrementally and project through the shared output head."""
        if self.mtp is None:
            raise RuntimeError("model has no MTP head (model.mtp_heads == 0)")
        if self.training:
            raise RuntimeError(
                "predict_mtp_cached is inference-only; call model.eval() first"
            )
        next_embeds = self.embedding(next_token_ids)
        mtp_hidden, next_cache = self.mtp.forward_cached(
            trunk_hidden, next_embeds, mtp_cache
        )
        if self.output_down is not None:
            mtp_hidden = self.output_down(mtp_hidden)
        return self.output(mtp_hidden), next_cache

    @property
    def recomputed_block_call_ratio(self) -> float:
        """Recomputed DecoderBlock calls divided by original forward block calls."""
        if not self._forward_block_calls:
            return 0.0
        return self._recomputed_block_calls / self._forward_block_calls

    def forward(
        self,
        input_ids: Tensor,
        *,
        byte_addresses: Tensor | None = None,
        memory_mask: Tensor | None = None,
        diagnostics: Literal["scalar", "full"] = "scalar",
        role_ids: Tensor | None = None,
    ) -> Tensor:
        return self.forward_with_aux(
            input_ids,
            byte_addresses=byte_addresses,
            memory_mask=memory_mask,
            diagnostics=diagnostics,
            role_ids=role_ids,
        )[0]
