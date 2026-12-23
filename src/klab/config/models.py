"""Strict, immutable run and training configuration schemas."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import (
    Field,
    SerializerFunctionWrapHandler,
    model_serializer,
    model_validator,
)

from klab.config.darkmatter import (
    GradientRoutingConfig,
    LatentJEPAHeadConfig,
    PointerCopyHeadConfig,
    SubspaceBusConfig,
    TrunkLoopConfig,
)
from klab.config.data import (  # noqa: F401 - public re-exports
    DatasetConfig,
    TokenizerConfig,
    TokenizerOrigin,
    TokenizerSampling,
    TokenizerTrainConfig,
)
from klab.config.grmc import GRMCProbeConfig, PaperLedgerConfig
from klab.config.schema import StrictModel

# Shared run/try bounds reject out-of-range seeds rather than wrapping them.
RunSeed = Annotated[int, Field(ge=0, le=2**32 - 1)]


class MemoryTokenMapping(StrictModel):
    algorithm: Literal["identity", "deepseek_v1", "deepseek_safe_v1"]
    token_ids: tuple[Annotated[int, Field(strict=True, ge=0)], ...]
    vocab_size: int = Field(strict=True, gt=0)
    memory_vocab_size: int = Field(strict=True, gt=0)
    tokenizer_sha256: str
    mapping_sha256: str

    @model_validator(mode="after")
    def validate_mapping(self) -> MemoryTokenMapping:
        from klab.memory_tokenizer import validate_memory_token_map

        validate_memory_token_map(self.model_dump(mode="json"))
        return self


def _with_default_ngram_tables(data: Any) -> Any:
    """Expand omitted n-gram table sizes to consecutive primes from the first.

    ``memory_table_size`` is rounded up to the first prime; the sizes then name
    one distinct prime per stream and memory site, so the resolved config
    always states its row counts.
    """
    if not isinstance(data, dict) or data.get("memory") != "ngram":
        return data
    size = data.get("memory_table_size")
    if data.get("memory_table_sizes") or type(size) is not int or size < 2:
        return data
    heads = data.get("memory_hash_heads", 1)
    orders = data.get("memory_ngram_orders") or (None,)
    indices = data.get("memory_block_indices") or ()
    if type(heads) is not int or heads < 1:
        return data
    sites = len(indices) if indices else 1
    from klab.address_hash import engram_table_sizes

    sizes = engram_table_sizes(size, len(orders) * heads * sites)
    return {**data, "memory_table_size": sizes[0], "memory_table_sizes": sizes}


def _with_normalized_params(
    data: Any, slot: str, kind_field: str, params_field: str, default_kind: str
) -> Any:
    """Validate a component's ``params`` and store them with defaults filled in."""
    if not isinstance(data, dict):
        return data
    params = data.get(params_field)
    kind = data.get(kind_field, default_kind)
    if not params and (not isinstance(kind, str) or kind == default_kind):
        return data
    from klab.components import component, is_builtin, normalized_params

    if not isinstance(kind, str):
        return data
    if not is_builtin(slot, kind):  # type: ignore[arg-type]
        component(slot, kind)  # type: ignore[arg-type]
    normalized = normalized_params(slot, kind, params)  # type: ignore[arg-type]
    result = dict(data)
    if normalized:
        result[params_field] = normalized
    else:
        result.pop(params_field, None)
    return result


def _validate_feed_forward(
    kind: str,
    num_experts: int,
    experts_per_token: int,
    shared_expert: bool,
    router_aux_loss_coefficient: float,
) -> None:
    if kind != "moe" and (
        num_experts != 1
        or experts_per_token != 1
        or shared_expert
        or router_aux_loss_coefficient
    ):
        raise ValueError(f"{kind} model.ffn does not accept MoE settings")
    if kind == "moe" and (num_experts < 2 or not 1 <= experts_per_token <= num_experts):
        raise ValueError("invalid MoE expert configuration")


class RopeScalingConfig(StrictModel):
    """Rescale RoPE frequencies for a context longer than the one trained.

    The scaling factor is ``model.max_seq_len / original_max_seq_len``.
    ``beta_fast``/``beta_slow`` apply to ``yarn`` and
    ``low_freq_factor``/``high_freq_factor`` to ``llama3``.
    """

    type: Literal["linear", "ntk", "yarn", "llama3"]
    original_max_seq_len: int = Field(gt=0)
    beta_fast: float | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    beta_slow: float | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    low_freq_factor: float | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    high_freq_factor: float | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_type_settings(self) -> RopeScalingConfig:
        yarn = (self.beta_fast, self.beta_slow)
        llama3 = (self.low_freq_factor, self.high_freq_factor)
        if self.type != "yarn" and any(value is not None for value in yarn):
            raise ValueError("beta_fast and beta_slow apply only to yarn")
        if self.type != "llama3" and any(value is not None for value in llama3):
            raise ValueError(
                "low_freq_factor and high_freq_factor apply only to llama3"
            )
        if self.type == "yarn" and (self.beta_fast or 32.0) <= (self.beta_slow or 1.0):
            raise ValueError("yarn beta_fast must exceed beta_slow")
        if self.type == "llama3" and (self.high_freq_factor or 4.0) <= (
            self.low_freq_factor or 1.0
        ):
            raise ValueError("llama3 high_freq_factor must exceed low_freq_factor")
        return self


class AttentionConfig(StrictModel):
    kind: str = "dense"
    params: dict[str, Any] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    # ``flex`` is compiled flex attention: causal, dense, no window, and it
    # cannot be recomputed (see RunConfig).
    implementation: Literal["reference", "sdpa", "flex"] = Field(
        default="reference", exclude_if=lambda value: value == "reference"
    )
    rope_base: float = Field(default=10000.0, gt=0)
    rope_scaling: RopeScalingConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    window_size: int | None = Field(default=None, gt=0)
    latent_dim: int | None = Field(default=None, gt=0)
    block_size: int | None = Field(default=None, gt=0)
    selected_blocks: int | None = Field(default=None, gt=0)
    selector: Literal["mean_key", "learned"] = Field(
        default="mean_key", exclude_if=lambda value: value == "mean_key"
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_params(cls, data: Any) -> Any:
        return _with_normalized_params(data, "attention", "kind", "params", "dense")

    @model_validator(mode="after")
    def validate_kind(self) -> AttentionConfig:
        from klab.components import is_builtin

        sparse = (
            self.window_size,
            self.latent_dim,
            self.block_size,
            self.selected_blocks,
        )
        if not is_builtin("attention", self.kind):
            if (
                any(value is not None for value in sparse)
                or self.selector != "mean_key"
                or self.implementation != "reference"
                or self.rope_scaling is not None
            ):
                raise ValueError(
                    f"attention kind {self.kind!r} comes from another package and "
                    "is configured through attention.params; only rope_base is "
                    "shared"
                )
            return self
        if self.kind == "dense" and any(value is not None for value in sparse):
            raise ValueError("dense attention does not accept sparse settings")
        if self.kind == "sliding_window" and (
            self.window_size is None or any(value is not None for value in sparse[1:])
        ):
            raise ValueError("sliding_window attention requires only window_size")
        if self.kind == "mla" and (
            self.latent_dim is None
            or self.window_size is not None
            or self.block_size is not None
            or self.selected_blocks is not None
        ):
            raise ValueError("mla attention requires only latent_dim")
        if self.kind == "block_sparse" and (
            self.block_size is None
            or self.selected_blocks is None
            or self.window_size is not None
            or self.latent_dim is not None
        ):
            raise ValueError(
                "block_sparse attention requires block_size and selected_blocks"
            )
        if self.kind == "local_selected":
            if (
                self.block_size is None
                or self.selected_blocks is None
                or self.window_size is None
            ):
                raise ValueError(
                    "local_selected attention requires block_size, window_size "
                    "and selected_blocks"
                )
            if self.window_size % self.block_size:
                raise ValueError(
                    "local_selected window_size must be a multiple of block_size"
                )
            if self.implementation != "reference":
                raise ValueError(
                    "local_selected attention has one implementation; "
                    "leave attention.implementation unset"
                )
        if self.selector != "mean_key" and self.kind != "local_selected":
            raise ValueError("attention.selector requires kind=local_selected")
        if self.implementation == "sdpa" and self.kind not in {
            "dense",
            "sliding_window",
            "mla",
        }:
            raise ValueError(
                "SDPA implementation requires dense, sliding_window or mla attention"
            )
        if self.implementation == "flex" and (
            self.kind != "dense" or self.window_size is not None
        ):
            raise ValueError("flex attention requires dense attention without a window")
        return self


class FeedForwardOverride(StrictModel):
    """The feed-forward settings of the layers one ``model.layers`` entry names."""

    kind: str
    ffn_dim: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    num_experts: int = Field(default=1, exclude_if=lambda value: value == 1)
    experts_per_token: int = Field(default=1, exclude_if=lambda value: value == 1)
    shared_expert: bool = Field(default=False, exclude_if=lambda value: not value)
    router_aux_loss_coefficient: float = Field(
        default=0.0, ge=0, exclude_if=lambda value: not value
    )
    params: dict[str, Any] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )

    @model_validator(mode="before")
    @classmethod
    def _normalize_params(cls, data: Any) -> Any:
        return _with_normalized_params(data, "ffn", "kind", "params", "dense")

    @model_validator(mode="after")
    def validate_kind(self) -> FeedForwardOverride:
        _validate_feed_forward(
            self.kind,
            self.num_experts,
            self.experts_per_token,
            self.shared_expert,
            self.router_aux_loss_coefficient,
        )
        return self


class LayerOverride(StrictModel):
    """Replace the attention or feed-forward of some decoder blocks.

    ``blocks`` is a list of zero-based block indices or a Python slice written
    as text (``"::2"``, ``"6:"``, ``"0:12:3"``).
    """

    blocks: str | tuple[Annotated[int, Field(strict=True, ge=0)], ...]
    attention: AttentionConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    ffn: FeedForwardOverride | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_override(self) -> LayerOverride:
        if self.attention is None and self.ffn is None:
            raise ValueError("a model.layers entry must set attention or ffn")
        if isinstance(self.blocks, str):
            parts = self.blocks.split(":")
            if not 2 <= len(parts) <= 3 or any(
                part and not part.lstrip("-").isdigit() for part in parts
            ):
                raise ValueError(
                    "model.layers blocks text must be a slice such as '::2' or '6:'"
                )
            if len(parts) == 3 and parts[2] and int(parts[2]) <= 0:
                raise ValueError("model.layers blocks slice step must be positive")
        elif not self.blocks or tuple(sorted(set(self.blocks))) != self.blocks:
            raise ValueError("model.layers blocks must be sorted unique indices")
        return self

    def indices(self, num_layers: int) -> tuple[int, ...]:
        if isinstance(self.blocks, str):
            bounds = [int(part) if part else None for part in self.blocks.split(":")]
            return tuple(range(num_layers)[slice(*bounds)])
        return self.blocks


class ModelConfig(StrictModel):
    vocab_size: int
    hidden_dim: int
    num_layers: int
    num_heads: int
    num_kv_heads: int | None = None
    ffn_dim: int
    max_seq_len: int
    rms_norm_eps: float = 1e-6
    tie_embeddings: bool = True
    # Factor the output head through a narrower width: hidden -> rank ->
    # vocabulary, so the logits have rank at most this (the softmax
    # bottleneck). Needs untied embeddings.
    output_head_rank: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None
    )
    # Optional lightweight 1-block Multi-Token Prediction head predicting x_{t+2}
    # from concat(RMSNorm(h_t), RMSNorm(embed(x_{t+1}))), reusing the output head.
    mtp_heads: Literal[0, 1] = Field(default=0, exclude_if=lambda value: value == 0)
    mtp_loss_weight: float = Field(
        default=0.15,
        ge=0.0,
        allow_inf_nan=False,
        exclude_if=lambda value: value == 0.15,
    )
    ffn: str = "dense"
    ffn_params: dict[str, Any] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    layers: tuple[LayerOverride, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    num_experts: int = 1
    experts_per_token: int = 1
    shared_expert: bool = False
    router_aux_loss_coefficient: float = Field(default=0.0, ge=0)
    memory: str = "none"
    memory_params: dict[str, Any] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    memory_injection: Literal["final", "embedding", "after_block"] = "final"
    memory_block_index: int | None = Field(
        default=None, strict=True, ge=0, exclude_if=lambda value: value is None
    )
    memory_block_indices: tuple[Annotated[int, Field(strict=True, ge=0)], ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    memory_conv_kernel_size: int = Field(
        default=0, strict=True, ge=0, le=16, exclude_if=lambda value: value == 0
    )
    memory_gate_transform: Literal["identity", "signed_sqrt"] = Field(
        default="identity", exclude_if=lambda value: value == "identity"
    )
    memory_table_sizes: tuple[Annotated[int, Field(strict=True, gt=0)], ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    memory_hash_seed: int = Field(
        default=0, strict=True, ge=0, le=2**32 - 1, exclude_if=lambda value: value == 0
    )
    memory_token_mapping: MemoryTokenMapping | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    memory_padding_token_id: int = Field(
        default=0, strict=True, ge=0, exclude_if=lambda value: value == 0
    )
    # Token IDs (e.g., <eos>=3, <|im_end|>=5, <|tool_response_end|>=13) across
    # which Engram resets its causal n-gram window to memory_padding_token_id.
    memory_boundary_token_ids: tuple[Annotated[int, Field(strict=True, ge=0)], ...] = (
        Field(default=(), exclude_if=lambda value: not value)
    )
    # Token IDs (e.g., <|think_start|>=8, <|think_end|>=9, <|effort_*|>=14..17)
    # skipped when forming Engram n-gram address windows so structural tags do
    # not pollute prime tables and lexical context bridges smoothly across them.
    memory_skip_address_token_ids: tuple[
        Annotated[int, Field(strict=True, ge=0)], ...
    ] = Field(default=(), exclude_if=lambda value: not value)
    # Optional zero-initialized Layer-0 instruction-hierarchy role embeddings
    # (0=system, 1=user, 2=assistant, 3=tool_untrusted).
    role_embeddings: bool = Field(default=False, exclude_if=lambda value: not value)
    memory_independent_init: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value
    )
    memory_table_size: int = 0
    memory_ngram_size: int = 0
    memory_dim: int = 0
    memory_ngram_orders: tuple[int, ...] = ()
    memory_hash_heads: int = Field(default=1, gt=0)
    memory_storage: Literal["device", "tiered_nvme"] = Field(
        default="device", exclude_if=lambda value: value == "device"
    )
    memory_storage_dtype: Literal["bf16", "fp8_e4m3_rowscale"] = Field(
        default="bf16", exclude_if=lambda value: value == "bf16"
    )
    memory_nvme_dir: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    memory_hot_cache_gib: float = Field(
        default=16.0,
        gt=0.0,
        allow_inf_nan=False,
        exclude_if=lambda value: value == 16.0,
    )
    memory_hot_cache_sizing_path: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    memory_io_mode: Literal["o_direct", "madvise"] = Field(
        default="o_direct", exclude_if=lambda value: value == "o_direct"
    )
    memory_prefetch_lookahead: bool = Field(
        default=True, exclude_if=lambda value: value
    )
    memory_prefetch_workers: int = Field(
        default=0, strict=True, ge=0, le=64, exclude_if=lambda value: value == 0
    )
    subspace_bus: SubspaceBusConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    trunk_loop: TrunkLoopConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    pointer_head: PointerCopyHeadConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    jepa_head: LatentJEPAHeadConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def memory_block_sites(self) -> tuple[int, ...]:
        return self.memory_block_indices or (
            () if self.memory_block_index is None else (self.memory_block_index,)
        )

    @property
    def external_memory(self) -> bool:
        """Whether the memory kind comes from another package."""
        from klab.components import is_builtin

        return not is_builtin("memory", self.memory)

    def layer_specs(
        self, attention: AttentionConfig
    ) -> tuple[tuple[ModelConfig, AttentionConfig], ...]:
        """Return each block's effective model and attention settings.

        A block's model settings carry its own feed-forward fields and no
        ``layers``; everything else is shared with the whole model.
        """
        base = self.model_copy(update={"layers": ()}) if self.layers else self
        specs = [(base, attention)] * self.num_layers
        for override in self.layers:
            for index in override.indices(self.num_layers):
                model, current = specs[index]
                if override.ffn is not None:
                    ffn = override.ffn
                    model = base.model_copy(
                        update={
                            "ffn": ffn.kind,
                            "ffn_params": ffn.params,
                            "ffn_dim": ffn.ffn_dim or base.ffn_dim,
                            "num_experts": ffn.num_experts,
                            "experts_per_token": ffn.experts_per_token,
                            "shared_expert": ffn.shared_expert,
                            "router_aux_loss_coefficient": (
                                ffn.router_aux_loss_coefficient
                            ),
                        }
                    )
                specs[index] = (model, override.attention or current)
        return tuple(specs)

    @model_validator(mode="before")
    @classmethod
    def _normalize_params(cls, data: Any) -> Any:
        data = _with_normalized_params(data, "ffn", "ffn", "ffn_params", "dense")
        data = _with_normalized_params(
            data, "memory", "memory", "memory_params", "none"
        )
        return _with_default_ngram_tables(data)

    @model_serializer(mode="wrap")
    def _serialize_legacy_final(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        result = handler(self)
        if self.memory_injection == "final":
            result.pop("memory_injection", None)
        if self.num_kv_heads is None:
            result.pop("num_kv_heads", None)
        return result

    @model_validator(mode="after")
    def validate_dimensions(self) -> ModelConfig:
        values = (
            self.vocab_size,
            self.hidden_dim,
            self.num_layers,
            self.num_heads,
            self.ffn_dim,
            self.max_seq_len,
        )
        if any(value <= 0 for value in values):
            raise ValueError("model dimensions must be positive")
        if self.vocab_size < 260:
            raise ValueError("model.vocab_size must be at least 260")
        if self.hidden_dim % self.num_heads or (self.hidden_dim // self.num_heads) % 2:
            raise ValueError("model head dimension must be even and divide hidden_dim")
        if self.num_kv_heads is not None and (
            self.num_kv_heads <= 0
            or self.num_kv_heads > self.num_heads
            or self.num_heads % self.num_kv_heads
        ):
            raise ValueError(
                "model.num_kv_heads must be positive, no greater than num_heads, "
                "and divide num_heads"
            )
        if self.rms_norm_eps <= 0:
            raise ValueError("model.rms_norm_eps must be positive")
        if any(tid >= self.vocab_size for tid in self.memory_boundary_token_ids):
            raise ValueError(
                "model.memory_boundary_token_ids entries must be smaller than model.vocab_size"
            )
        if any(tid >= self.vocab_size for tid in self.memory_skip_address_token_ids):
            raise ValueError(
                "model.memory_skip_address_token_ids entries must be smaller than model.vocab_size"
            )
        overlap = set(self.memory_boundary_token_ids) & set(
            self.memory_skip_address_token_ids
        )
        if overlap:
            raise ValueError(
                "model.memory_boundary_token_ids and model.memory_skip_address_token_ids "
                f"must be disjoint; overlap={sorted(overlap)}"
            )
        if self.output_head_rank is not None:
            if self.tie_embeddings:
                raise ValueError(
                    "model.output_head_rank needs model.tie_embeddings: false; a "
                    "factored head has no vocabulary-by-hidden matrix to share"
                )
            if self.output_head_rank > self.hidden_dim:
                raise ValueError(
                    "model.output_head_rank must not exceed model.hidden_dim"
                )
        _validate_feed_forward(
            self.ffn,
            self.num_experts,
            self.experts_per_token,
            self.shared_expert,
            self.router_aux_loss_coefficient,
        )
        claimed: dict[str, set[int]] = {"attention": set(), "ffn": set()}
        for override in self.layers:
            indices = override.indices(self.num_layers)
            if not indices or indices[-1] >= self.num_layers:
                raise ValueError(
                    "model.layers blocks must name existing decoder blocks"
                )
            for slot, value in (
                ("attention", override.attention),
                ("ffn", override.ffn),
            ):
                if value is None:
                    continue
                if claimed[slot] & set(indices):
                    raise ValueError(
                        f"model.layers sets {slot} more than once for one block"
                    )
                claimed[slot].update(indices)
        # Validate shared UltraMemV2 pool groups have matching table shapes.
        shared_ultramem: dict[str, tuple[int, int]] = {}
        for layer_model, _ in self.layer_specs(AttentionConfig()):
            if layer_model.ffn != "ultramem_v2":
                continue
            from klab.ultramem_v2 import UltraMemV2Params

            um_params = UltraMemV2Params.model_validate(layer_model.ffn_params)
            resolved_dv = um_params.resolved_value_dim(layer_model.hidden_dim)
            if (
                um_params.operator_mode == "fast_weight"
                and resolved_dv < 4 * um_params.operator_rank
            ):
                raise ValueError(
                    "ultramem_v2 fast_weight mode requires resolved value_dim >= 4 * operator_rank "
                    "(operator_code_dim >= 2)"
                )
            group = um_params.shared_pool_group
            if group is None:
                continue
            shape = (
                um_params.total_slots,
                resolved_dv,
            )
            existing = shared_ultramem.get(group)
            if existing is not None and existing != shape:
                raise ValueError(
                    f"ultramem_v2 shared_pool_group {group!r} requires matching "
                    "total_slots and value_dim across layers"
                )
            shared_ultramem[group] = shape
        if self.memory_block_indices and (
            self.memory_block_index is not None
            or tuple(sorted(set(self.memory_block_indices)))
            != self.memory_block_indices
        ):
            raise ValueError(
                "memory_block_indices must be sorted unique and excludes memory_block_index"
            )
        if self.external_memory:
            return self._validate_external_memory()
        if self.memory_injection == "after_block":
            if self.memory != "ngram" or not self.memory_block_sites:
                raise ValueError(
                    "after_block requires token ngram memory and memory_block_index or memory_block_indices"
                )
            if max(self.memory_block_sites) >= self.num_layers:
                raise ValueError(
                    "memory_block_index must identify an existing decoder block"
                )
        elif self.memory_block_index is not None or self.memory_block_indices:
            raise ValueError("memory block indices require after_block injection")
        if self.memory != "ngram" and (
            self.memory_gate_transform != "identity" or self.memory_conv_kernel_size
        ):
            raise ValueError(
                "gate transform and memory convolution require token ngram memory"
            )
        if self.memory != "ngram" and (
            self.memory_table_sizes
            or self.memory_hash_seed
            or self.memory_token_mapping is not None
            or self.memory_independent_init
            or self.memory_padding_token_id
            or self.memory_storage != "device"
            or self.memory_storage_dtype != "bf16"
            or self.memory_nvme_dir is not None
            or self.memory_hot_cache_gib != 16.0
            or self.memory_hot_cache_sizing_path is not None
            or self.memory_io_mode != "o_direct"
            or not self.memory_prefetch_lookahead
            or self.memory_prefetch_workers != 0
        ):
            raise ValueError(
                "token table sizes, seed, mapping, storage tiering and independent initialization require ngram memory"
            )
        if self.memory_storage == "tiered_nvme":
            if self.memory_nvme_dir is None:
                raise ValueError(
                    "model.memory_storage=tiered_nvme requires model.memory_nvme_dir"
                )
            if not self.memory_prefetch_lookahead and self.memory_prefetch_workers != 0:
                raise ValueError(
                    "model.memory_prefetch_workers requires model.memory_prefetch_lookahead=true"
                )
        else:
            if (
                self.memory_nvme_dir is not None
                or self.memory_hot_cache_sizing_path is not None
                or self.memory_storage_dtype != "bf16"
                or self.memory_hot_cache_gib != 16.0
                or self.memory_io_mode != "o_direct"
                or not self.memory_prefetch_lookahead
                or self.memory_prefetch_workers != 0
            ):
                raise ValueError(
                    "NVMe directory, fp8_e4m3_rowscale, hot-cache and IO settings "
                    "require model.memory_storage=tiered_nvme"
                )
        if self.memory == "ngram":
            from klab.address_hash import validate_engram_table_sizes

            streams = (len(self.memory_ngram_orders) or 1) * self.memory_hash_heads
            validate_engram_table_sizes(
                self.memory_table_sizes, streams * max(1, len(self.memory_block_sites))
            )
            if self.memory_table_sizes[0] != self.memory_table_size:
                raise ValueError("memory_table_size must equal first prime stream size")
        if self.memory_padding_token_id >= self.vocab_size:
            raise ValueError("memory padding token must belong to vocabulary")
        if (
            self.memory_token_mapping is not None
            and self.memory_token_mapping.vocab_size != self.vocab_size
        ):
            raise ValueError("memory mapping vocabulary differs from model vocabulary")
        settings = (self.memory_table_size, self.memory_ngram_size, self.memory_dim)
        if self.memory == "none" and self.memory_injection != "final":
            raise ValueError("embedding memory injection requires enabled memory")
        if self.memory == "none" and (
            any(settings) or self.memory_ngram_orders or self.memory_hash_heads != 1
        ):
            raise ValueError("disabled model.memory requires zero memory settings")
        if self.memory != "none" and (
            self.memory_table_size <= 0
            or self.memory_ngram_size < 2
            or self.memory_dim <= 0
        ):
            raise ValueError(
                "enabled model.memory requires table, dimension, and ngram size"
            )
        if self.memory_ngram_orders and (
            any(order < 2 for order in self.memory_ngram_orders)
            or tuple(sorted(set(self.memory_ngram_orders))) != self.memory_ngram_orders
        ):
            raise ValueError(
                "model.memory_ngram_orders must be sorted unique values >= 2"
            )
        if self.memory == "byte":
            from klab.address_hash import validate_byte_table_size

            validate_byte_table_size(self.memory_table_size)
        if self.memory == "byte" and self.memory_ngram_orders:
            raise ValueError("byte memory uses its configured raw-byte ngram size")
        return self

    def _validate_external_memory(self) -> ModelConfig:
        """A memory kind from another package owns its settings in memory_params."""
        defaults = type(self).model_fields
        builtin_only = sorted(
            name
            for name in defaults
            if name.startswith("memory_")
            and name not in {"memory_params", "memory_injection", "memory_block_index"}
            and getattr(self, name) != defaults[name].default
        )
        if builtin_only:
            raise ValueError(
                f"memory kind {self.memory!r} comes from another package and is "
                "configured through model.memory_params; unset "
                + ", ".join(builtin_only)
            )
        if (self.memory_injection == "after_block") != (
            self.memory_block_index is not None
        ):
            raise ValueError("after_block memory injection needs memory_block_index")
        if (
            self.memory_block_index is not None
            and self.memory_block_index >= self.num_layers
        ):
            raise ValueError(
                "memory_block_index must identify an existing decoder block"
            )
        return self


class ActivationCheckpointingConfig(StrictModel):
    enabled: bool = False
    # ``transformer_block_and_attention`` also recomputes local_selected
    # attention one chunk of query blocks at a time inside each block.
    # ``ffn_only`` leaves attention outside ``torch.utils.checkpoint`` and
    # recomputes only the feed-forward sub-block (compatible with flex attention).
    strategy: Literal[
        "transformer_block", "transformer_block_and_attention", "ffn_only"
    ] = "transformer_block"
    # Selective checkpoint cadence when ``enabled=True``: ``1`` checkpoints every
    # block; ``2`` checkpoints every second block (halving recompute FLOPs), etc.
    every_n_layers: int = Field(
        default=1, strict=True, ge=1, exclude_if=lambda value: value == 1
    )


class ActivationOffloadConfig(StrictModel):
    enabled: bool = False


class SpillGuardConfig(StrictModel):
    """Stop a running update whose memory has outgrown the device."""

    enabled: bool = True
    # Stop when host available memory falls by more than this fraction of its
    # value after the first update. The device limit is
    # ``max_device_memory_fraction`` of the device total.
    host_drop_fraction: float = Field(default=0.5, gt=0, lt=1)


class MemoryConfig(StrictModel):
    estimate_policy: Literal["enforce", "observe"] = Field(
        default="enforce", exclude_if=lambda value: value == "enforce"
    )
    spill_guard: SpillGuardConfig = Field(
        default=SpillGuardConfig(),
        exclude_if=lambda value: value == SpillGuardConfig(),
    )
    policy: Literal["fast", "balanced", "low_memory", "max_fit"] = "balanced"
    max_device_memory_fraction: float = Field(default=0.90, gt=0, le=1)
    budget_bytes: int | None = Field(default=None, gt=0)
    activation_checkpointing: ActivationCheckpointingConfig = (
        ActivationCheckpointingConfig()
    )
    activation_offload: ActivationOffloadConfig = ActivationOffloadConfig()
    allowed_sequence_lengths: tuple[int, ...] = ()
    allowed_optimizers: tuple[Literal["adamw", "adafactor", "muon_adamw"], ...] = ()
    # Reduced-precision options a proposal may turn on. They change results, so
    # a proposal never uses one the config does not list.
    allowed_low_precision: tuple[
        Literal["bf16_gradients", "bf16_optimizer_state", "bf16_master_weights"], ...
    ] = Field(default=(), exclude_if=lambda value: not value)

    @model_validator(mode="after")
    def validate_lengths(self) -> MemoryConfig:
        if any(value <= 0 for value in self.allowed_sequence_lengths):
            raise ValueError("runtime.memory.allowed_sequence_lengths must be positive")
        return self


class ParallelConfig(StrictModel):
    """How the devices in ``device_index`` + ``secondary_device_indices`` share one model.

    ``replicated`` keeps a full copy per device and sums gradients through host
    memory. The sharded modes run real collectives and split what each device
    holds: ``zero1`` the optimizer state, ``zero2`` also the gradients (summed
    after every microbatch), ``fsdp`` also the parameters (gathered per block).
    """

    mode: Literal["replicated", "zero1", "zero2", "fsdp"] = "replicated"

    @property
    def sharded(self) -> bool:
        return self.mode != "replicated"


class Int8TrainingConfig(StrictModel):
    """Fresh-absmax, symmetric decoder projection grids for eager AdamW."""

    storage: Literal["direct", "master"]
    group_size: int = Field(default=64, strict=True, gt=0, le=1024)


class RuntimeConfig(StrictModel):
    engine: Literal["pytorch", "mlx"] = "pytorch"
    backend: Literal["auto", "cpu", "mps", "cuda", "rocm", "xpu", "metal"] = "auto"
    device_index: int = Field(default=0, ge=0)
    secondary_device_indices: tuple[int, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    parallel: ParallelConfig = Field(
        default=ParallelConfig(), exclude_if=lambda value: not value.sharded
    )
    precision: Literal["auto", "fp32", "bf16", "fp16"] = "fp32"
    # Dtype of resident and master parameters. ``bf16_sr`` stores parameters in
    # bfloat16, computes optimizer updates in FP32 registers and writes back
    # with seeded stochastic rounding so resumed runs remain bit-identical.
    master_weight_dtype: Literal["fp32", "bf16_sr"] = Field(
        default="fp32", exclude_if=lambda value: value == "fp32"
    )
    int8_training: Int8TrainingConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Dtype gradients are held in between microbatches. bf16 keeps FP32 master
    # weights, accumulates with stochastic rounding and halves gradient memory.
    gradient_dtype: Literal["fp32", "bf16"] = Field(
        default="fp32", exclude_if=lambda value: value == "fp32"
    )
    memory: MemoryConfig = MemoryConfig()
    compile_dynamic_shapes: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    compile_transformer_blocks: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    compile_output_head_loss: bool = Field(
        default=False, exclude_if=lambda value: not value
    )
    output_head_chunk_tokens: int | None = Field(
        default=None, ge=1, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_block_compilation(self) -> RuntimeConfig:
        if self.compile_dynamic_shapes and not (
            self.compile_transformer_blocks or self.compile_output_head_loss
        ):
            raise ValueError("dynamic compilation requires a compiled training kernel")
        if self.compile_transformer_blocks and (
            self.engine != "pytorch" or self.memory.activation_offload.enabled
        ):
            raise ValueError(
                "block compilation requires PyTorch without activation offload"
            )
        if self.compile_output_head_loss and (
            self.engine != "pytorch"
            or self.backend != "xpu"
            or self.precision != "bf16"
            or self.memory.activation_offload.enabled
        ):
            raise ValueError(
                "compiled output head and loss require PyTorch XPU BF16 "
                "without activation offload"
            )
        if self.output_head_chunk_tokens is not None and (
            self.engine != "pytorch" or self.compile_output_head_loss
        ):
            raise ValueError(
                "output_head_chunk_tokens requires PyTorch without the compiled "
                "output head"
            )
        if self.secondary_device_indices:
            if self.engine != "pytorch" or self.backend in {"mps", "metal"}:
                raise ValueError(
                    "secondary_device_indices requires PyTorch on cpu, cuda, rocm, or xpu"
                )
            if any(idx < 0 for idx in self.secondary_device_indices):
                raise ValueError("secondary_device_indices must be non-negative")
            if len(set(self.secondary_device_indices)) != len(
                self.secondary_device_indices
            ):
                raise ValueError("secondary_device_indices must not contain duplicates")
            if (
                self.backend != "cpu"
                and self.device_index in self.secondary_device_indices
            ):
                raise ValueError(
                    "secondary_device_indices must not include the primary device_index"
                )
            if self.memory.activation_offload.enabled:
                raise ValueError(
                    "secondary_device_indices cannot be combined with activation offload"
                )
            if self.gradient_dtype != "fp32":
                raise ValueError(
                    "secondary_device_indices cannot be combined with "
                    "gradient_dtype: bf16: replicas return FP32 gradients"
                )
            if self.precision == "fp16":
                raise ValueError(
                    "secondary_device_indices cannot be combined with fp16: scaled "
                    "updates run on the primary device only; use bf16 or fp32"
                )
        if self.parallel.sharded and not self.secondary_device_indices:
            raise ValueError(
                f"runtime.parallel.mode={self.parallel.mode} shards across the "
                "devices of runtime.secondary_device_indices; list at least one"
            )
        return self


class TargetGroupTransition(StrictModel):
    """One explicit first-pass regrouping at a completed checkpoint boundary."""

    after_tokens: int = Field(strict=True, gt=0)
    previous_targets_per_update: int = Field(strict=True, gt=0)
    parent_checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class MatchedStoryConfig(StrictModel):
    """Shared document grouping; layout is the sole arm-specific setting."""

    layout: Literal["contiguous", "story"]
    targets_per_update: int = Field(default=4096, gt=0)
    unpadded_documents: bool = False
    document_batching: Literal["separate", "padded"] = Field(
        default="separate", exclude_if=lambda value: value == "separate"
    )
    padding_multiple: int = Field(
        default=128, gt=0, exclude_if=lambda value: value == 128
    )
    target_group_transition: TargetGroupTransition | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    max_padded_slots: int | None = Field(
        default=None, gt=0, exclude_if=lambda v: v is None
    )
    max_attention_cells: int | None = Field(
        default=None, gt=0, exclude_if=lambda v: v is None
    )
    frozen_update_ends: tuple[Annotated[int, Field(strict=True, gt=0)], ...] = Field(
        default=(), exclude_if=lambda value: not value
    )

    @model_validator(mode="after")
    def validate_frozen_ends(self) -> MatchedStoryConfig:
        if self.target_group_transition is not None and (
            not self.unpadded_documents or self.layout != "story"
        ):
            raise ValueError("target regrouping requires whole source-order documents")
        if self.document_batching == "padded" and not self.unpadded_documents:
            raise ValueError(
                "padded document batching requires whole unpadded documents"
            )
        if tuple(sorted(set(self.frozen_update_ends))) != self.frozen_update_ends:
            raise ValueError("frozen update ends must be sorted and unique")
        return self


class ObjectiveConfig(StrictModel):
    """What an update minimizes; kinds are looked up in ``klab.objectives``."""

    kind: str = "next_token"
    # A frozen checkpoint the objective learns from, for kinds that need one.
    teacher_checkpoint: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    params: dict[str, Any] = Field(default_factory=dict, exclude_if=lambda v: not v)

    @model_validator(mode="before")
    @classmethod
    def _normalize_params(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        from klab.objectives import DEFAULT_KIND, normalized_params

        kind = data.get("kind", DEFAULT_KIND)
        if not isinstance(kind, str):
            return data
        return {**data, "params": normalized_params(kind, data.get("params"))}

    @model_validator(mode="after")
    def validate_kind(self) -> ObjectiveConfig:
        from klab.objectives import objective

        found = objective(self.kind)
        if found.teacher and self.teacher_checkpoint is None:
            raise ValueError(
                f"objective {self.kind!r} requires training.objective.teacher_checkpoint"
            )
        if not found.teacher and self.teacher_checkpoint is not None:
            raise ValueError(f"objective {self.kind!r} does not use a teacher")
        return self


class TrainingConfig(StrictModel):
    stable_steps: int = Field(
        default=0, strict=True, ge=0, exclude_if=lambda value: value == 0
    )
    micro_batch_size: int = Field(gt=0)
    gradient_accumulation: int = Field(default=1, gt=0)
    seq_len: int = Field(gt=0)
    max_steps: int = Field(gt=0)
    max_tokens: int = Field(gt=0)
    grad_clip_norm: float = Field(default=1.0, gt=0)
    deterministic: bool = True
    mixture_loader: Literal["contiguous", "references"] = Field(
        default="contiguous", exclude_if=lambda value: value == "contiguous"
    )
    mixture_prepared_storage: Literal["contiguous", "references"] = Field(
        default="contiguous", exclude_if=lambda value: value == "contiguous"
    )
    matched_stories: MatchedStoryConfig | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    trainable_parameters: tuple[str, ...] | None = None
    # Start from this checkpoint's weights with a fresh optimizer and schedule,
    # as `train --promote` does: a run directory, a checkpoint generation or a
    # `latest.json` pointer.
    parent_checkpoint: Path | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    objective: ObjectiveConfig = Field(
        default_factory=lambda: ObjectiveConfig(),
        exclude_if=lambda value: value == ObjectiveConfig(),
    )
    decision_brier_weight: float = Field(
        default=0.0,
        ge=0.0,
        le=10.0,
        allow_inf_nan=False,
        exclude_if=lambda value: value == 0.0,
    )
    decision_label_smoothing: float = Field(
        default=0.0,
        ge=0.0,
        lt=0.5,
        allow_inf_nan=False,
        exclude_if=lambda value: value == 0.0,
    )
    token_loss_weighting: Literal["uniform", "rho1"] = Field(
        default="uniform", exclude_if=lambda value: value == "uniform"
    )
    rho1_keep_fraction: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
        exclude_if=lambda value: value is None,
    )
    rho1_min_weight: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
        exclude_if=lambda value: value is None,
    )
    gradient_routing: GradientRoutingConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_serializer(mode="wrap")
    def _serialize_optional_experiment_fields(
        self, handler: SerializerFunctionWrapHandler
    ) -> dict[str, Any]:
        result = handler(self)
        if self.trainable_parameters is None:
            result.pop("trainable_parameters", None)
        return result

    @model_validator(mode="after")
    def validate_trainable_parameters(self) -> TrainingConfig:
        names = self.trainable_parameters
        if names is not None and (
            not names
            or any(not name or not name.strip() for name in names)
            or len(names) != len(set(names))
        ):
            raise ValueError(
                "training.trainable_parameters must be a nonempty tuple of unique canonical names"
            )
        if self.token_loss_weighting != "rho1" and (
            self.rho1_keep_fraction is not None or self.rho1_min_weight is not None
        ):
            raise ValueError(
                "training.rho1_keep_fraction and training.rho1_min_weight require "
                "training.token_loss_weighting=rho1"
            )
        if self.token_loss_weighting == "rho1":
            if self.objective != ObjectiveConfig():
                raise ValueError(
                    "training.token_loss_weighting=rho1 requires the default next-token objective"
                )
            if self.matched_stories is not None:
                raise ValueError(
                    "training.token_loss_weighting=rho1 cannot be combined with matched_stories"
                )
        if self.decision_brier_weight > 0 and self.objective != ObjectiveConfig():
            raise ValueError(
                "training.decision_brier_weight requires the default next-token objective"
            )
        if self.decision_label_smoothing > 0 and self.objective != ObjectiveConfig():
            raise ValueError(
                "training.decision_label_smoothing requires the default next-token objective"
            )
        return self


class AdamWConfig(StrictModel):
    memory_table_optimizer: Literal["sparse_row_adagrad", "adamw"] = Field(
        default="sparse_row_adagrad",
        exclude_if=lambda value: value == "sparse_row_adagrad",
    )
    memory_table_lr_multiplier: float = Field(
        default=1.0, ge=0, allow_inf_nan=False, exclude_if=lambda value: value == 1.0
    )
    memory_table_weight_decay: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    name: Literal["adamw"] = "adamw"
    peak: float = Field(default=3e-4, gt=0)
    floor: float = Field(default=3e-5, ge=0)
    warmup_steps: int = Field(default=10, ge=0)
    lr_schedule: Literal["cosine", "wsd"] = Field(
        default="cosine", exclude_if=lambda value: value == "cosine"
    )
    decay_steps: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None
    )
    wsd_decay_steps: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None
    )
    weight_decay: float = Field(default=0.1, ge=0)
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = Field(default=1e-8, gt=0)
    state_offload: bool = False
    # One fused kernel for the whole AdamW update instead of one launch per
    # tensor. Same arithmetic; needs FP32 state and no state offload.
    fused: bool = Field(default=False, exclude_if=lambda value: not value)
    # Dtype of the two moments between updates. bf16 halves them and rounds
    # stochastically; the update itself runs in FP32.
    state_dtype: Literal["fp32", "bf16"] = Field(
        default="fp32", exclude_if=lambda value: value == "fp32"
    )


class AdafactorConfig(StrictModel):
    name: Literal["adafactor"] = "adafactor"
    peak: float = Field(default=3e-4, gt=0)
    floor: float = Field(default=3e-5, ge=0)
    warmup_steps: int = Field(default=10, ge=0)
    lr_schedule: Literal["cosine", "wsd"] = Field(
        default="cosine", exclude_if=lambda value: value == "cosine"
    )
    weight_decay: float = Field(default=0.1, ge=0)
    beta2_decay: float = -0.8
    eps: tuple[float | None, float] = (None, 0.001)
    d: float = Field(default=1.0, gt=0)
    state_offload: bool = False


class MuonAdamWConfig(StrictModel):
    """Hybrid Muon (2D hidden linear matrices) + SR-capable AdamW (rest)."""

    memory_table_optimizer: Literal["sparse_row_adagrad", "adamw"] = Field(
        default="sparse_row_adagrad",
        exclude_if=lambda value: value == "sparse_row_adagrad",
    )
    memory_table_lr_multiplier: float = Field(
        default=1.0, ge=0, allow_inf_nan=False, exclude_if=lambda value: value == 1.0
    )
    memory_table_weight_decay: float | None = Field(
        default=None, ge=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    name: Literal["muon_adamw"] = "muon_adamw"
    peak: float = Field(default=0.02, gt=0)
    floor: float = Field(default=0.002, ge=0)
    warmup_steps: int = Field(default=10, ge=0)
    lr_schedule: Literal["cosine", "wsd"] = Field(
        default="cosine", exclude_if=lambda value: value == "cosine"
    )
    decay_steps: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None
    )
    wsd_decay_steps: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None
    )
    weight_decay: float = Field(default=0.0, ge=0)
    momentum: float = Field(default=0.95, ge=0, lt=1)
    nesterov: bool = Field(default=True, exclude_if=lambda value: value)
    ns_steps: int = Field(
        default=5, strict=True, ge=1, le=20, exclude_if=lambda value: value == 5
    )
    rms_scale: float = Field(
        default=0.2, gt=0, allow_inf_nan=False, exclude_if=lambda value: value == 0.2
    )
    adamw_lr: float | None = Field(
        default=None, gt=0, allow_inf_nan=False, exclude_if=lambda value: value is None
    )
    adamw_weight_decay: float = Field(default=0.1, ge=0)
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = Field(default=1e-8, gt=0)
    state_offload: bool = False
    state_dtype: Literal["fp32", "bf16"] = Field(
        default="fp32", exclude_if=lambda value: value == "fp32"
    )


OptimizerConfig = Annotated[
    AdamWConfig | AdafactorConfig | MuonAdamWConfig, Field(discriminator="name")
]


class FixedValidationPanel(StrictModel):
    """Immutable prepared selection, independent of any particular checkpoint."""

    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
    prepared_path: Path
    prepared_manifest_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    tokenizer_file_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    tokenizer_canonical_sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    split: Literal["validation"]
    sampling: Literal["first_eligible_blocks"]
    sequence_length: Annotated[int, Field(strict=True, gt=0)]
    blocks: Annotated[int, Field(strict=True, gt=0)]
    supervised_targets: Annotated[int, Field(strict=True, gt=0)]
    batch_size: Annotated[int, Field(strict=True, gt=0)]
    max_forward_positions: Annotated[int, Field(strict=True, gt=0)]

    @model_validator(mode="after")
    def budget(self) -> FixedValidationPanel:
        positions = self.blocks * self.sequence_length
        if (
            positions > self.max_forward_positions
            or self.supervised_targets > positions
        ):
            raise ValueError("panel selection exceeds its forward or target budget")
        return self


class EvaluationConfig(StrictModel):
    every_steps: int | None = Field(default=25, gt=0)
    # Validate after this many trained targets. Either cadence triggers a
    # pass; set every_steps to null for a purely token-based cadence.
    every_tokens: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    max_batches: int = Field(default=16, gt=0)
    batch_size: int | None = Field(
        default=None, gt=0, exclude_if=lambda value: value is None
    )
    # Score the first this many held-out documents one by one for bits per
    # byte, which compares models with different tokenizers.
    text_documents: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None
    )
    # Also measure how much of the logit gradient the output head passes back
    # to the network, on the same held-out targets.
    gradient_bottleneck: bool = Field(
        default=False, strict=True, exclude_if=lambda value: not value
    )
    # Measure it on every Nth evaluation (the first included) to lower its cost.
    gradient_bottleneck_every: int = Field(
        default=1, strict=True, gt=0, exclude_if=lambda value: value == 1
    )
    panels: tuple[FixedValidationPanel, ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    grmc: GRMCProbeConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @property
    def batch_limit(self) -> int:
        """Actual fixed-panel batches, or the ordinary validation upper bound."""
        if self.panels:
            return sum(
                (p.blocks + p.batch_size - 1) // p.batch_size for p in self.panels
            )
        return self.max_batches

    @model_validator(mode="after")
    def unique_panels(self) -> EvaluationConfig:
        if len({p.name for p in self.panels}) != len(self.panels):
            raise ValueError("fixed validation requires distinct named panels")
        if self.every_steps is None and self.every_tokens is None:
            raise ValueError("at least one evaluation cadence is required")
        if self.gradient_bottleneck_every > 1 and not self.gradient_bottleneck:
            raise ValueError(
                "gradient_bottleneck_every needs evaluation.gradient_bottleneck"
            )
        return self


class CheckpointMilestone(StrictModel):
    name: Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,63}$")]
    step: Annotated[int, Field(strict=True, ge=0)]
    committed_targets: Annotated[int, Field(strict=True, ge=0)]


class CheckpointRetention(StrictModel):
    milestones: tuple[CheckpointMilestone, ...] = Field(max_length=128)
    terminal_step: Annotated[int, Field(strict=True, gt=0)]
    terminal_targets: Annotated[int, Field(strict=True, gt=0)]
    max_generations: Annotated[int, Field(strict=True, gt=0, le=1024)]
    max_generation_bytes: Annotated[int, Field(strict=True, gt=0)]
    max_retained_bytes: Annotated[int, Field(strict=True, gt=0)]
    max_peak_bytes: Annotated[int, Field(strict=True, gt=0)]
    reserve_free_bytes: Annotated[int, Field(strict=True, ge=0)]

    @property
    def retained_upper(self) -> int:
        # Latest, previous, best and terminal may all be distinct after recovery.
        return len(self.milestones) + 4

    @model_validator(mode="after")
    def finite_plan(self) -> CheckpointRetention:
        if len({item.name for item in self.milestones}) != len(self.milestones):
            raise ValueError("checkpoint milestone names must be unique")
        if any(
            item.step > self.terminal_step
            or item.committed_targets > self.terminal_targets
            for item in self.milestones
        ):
            raise ValueError("checkpoint milestone exceeds terminal boundary")
        if (
            self.max_generations < self.retained_upper
            or self.max_retained_bytes < self.retained_upper * self.max_generation_bytes
            or self.max_peak_bytes
            < (self.retained_upper + 1) * self.max_generation_bytes
        ):
            raise ValueError(
                "retention limits cannot fit the conservative keep-set and write headroom"
            )
        return self


class CheckpointConfig(StrictModel):
    every_steps: int | None = Field(default=50, gt=0)
    every_tokens: int | None = Field(default=None, gt=0)
    every_minutes: float | None = Field(default=None, gt=0)
    keep_periodic: bool = True
    retention: CheckpointRetention | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    steps: tuple[Annotated[int, Field(strict=True, ge=0)], ...] = Field(
        default=(), exclude_if=lambda value: not value
    )
    # Save whenever validation improves, in addition to the cadence above.
    save_on_new_best: bool = Field(default=True, exclude_if=lambda value: value)
    # Write, hash and verify off the training thread after a host-memory
    # snapshot, so devices keep training while the checkpoint is written.
    background: bool = Field(default=True, exclude_if=lambda value: value)

    @model_validator(mode="after")
    def validate_cadence(self) -> CheckpointConfig:
        if self.retention is not None and self.keep_periodic:
            raise ValueError("milestone retention requires keep_periodic=false")
        if tuple(sorted(set(self.steps))) != self.steps:
            raise ValueError("checkpoint steps must be strictly increasing and unique")
        if (
            self.every_steps is None
            and self.every_tokens is None
            and self.every_minutes is None
            and not self.steps
        ):
            raise ValueError("at least one checkpoint cadence is required")
        return self


class StagingConfig(StrictModel):
    smoke_steps: int = Field(default=2, gt=0)
    warmup_steps: int = Field(default=5, gt=0)


class LoggingConfig(StrictModel):
    root_dir: Path
    every_steps: int = Field(default=1, gt=0)
    architecture_diagnostics: Literal["scalar", "full"] = "scalar"
    engram_stream_diagnostics: bool = Field(
        default=False, strict=True, exclude_if=lambda enabled: not enabled
    )
    paper_ledger: PaperLedgerConfig | None = Field(
        default=None, exclude_if=lambda value: value is None
    )


class RunConfig(StrictModel):
    schema_version: Literal[2]
    name: str = Field(min_length=1)
    seed: RunSeed
    runtime: RuntimeConfig = RuntimeConfig()
    model: ModelConfig
    tokenizer: TokenizerConfig
    dataset: DatasetConfig
    training: TrainingConfig
    optimizer: OptimizerConfig = AdamWConfig()
    attention: AttentionConfig = AttentionConfig()
    evaluation: EvaluationConfig = EvaluationConfig()
    checkpoint: CheckpointConfig = CheckpointConfig()
    staging: StagingConfig = StagingConfig()
    logging: LoggingConfig

    @property
    def layer_specs(self) -> tuple[tuple[ModelConfig, AttentionConfig], ...]:
        """Each decoder block's effective model and attention settings."""
        return self.model.layer_specs(self.attention)

    @property
    def optimizer_state_dtype(self) -> Literal["fp32", "bf16"]:
        """Dtype of the optimizer's moments; AdamW and Muon+AdamW can narrow them."""
        if isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig)):
            return self.optimizer.state_dtype
        return "fp32"

    @property
    def uses_sparse_engram(self) -> bool:
        """Whether n-gram Engram tables train via sparse row-wise Adagrad."""
        return (
            self.model.memory == "ngram"
            and self.runtime.engine == "pytorch"
            and isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig))
            and self.optimizer.memory_table_optimizer == "sparse_row_adagrad"
        )

    @property
    def effective_memory_table_lr_multiplier(self) -> float:
        """Effective learning-rate multiplier for Engram tables."""
        if not isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig)):
            return 1.0
        if self.uses_sparse_engram and self.optimizer.memory_table_lr_multiplier == 1.0:
            return 5.0
        return self.optimizer.memory_table_lr_multiplier

    @property
    def effective_memory_table_weight_decay(self) -> float:
        """Effective weight decay for Engram tables."""
        if not isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig)):
            return self.optimizer.weight_decay
        if self.optimizer.memory_table_weight_decay is not None:
            return self.optimizer.memory_table_weight_decay
        if self.uses_sparse_engram:
            return 0.0
        if isinstance(self.optimizer, MuonAdamWConfig):
            return self.optimizer.adamw_weight_decay
        return self.optimizer.weight_decay

    @property
    def attention_kinds(self) -> frozenset[str]:
        return frozenset(attention.kind for _, attention in self.layer_specs)

    @property
    def ffn_kinds(self) -> frozenset[str]:
        return frozenset(model.ffn for model, _ in self.layer_specs)

    @property
    def external_components(self) -> dict[str, str]:
        """Package and version behind each kind Lab does not ship itself."""
        from klab.components import sources

        return sources(
            {
                "attention": self.attention_kinds,
                "ffn": self.ffn_kinds,
                "memory": {self.model.memory},
            }
        )

    @model_validator(mode="after")
    def validate_cross_section(self) -> RunConfig:
        matched = self.training.matched_stories
        if self.dataset.chat_packing == "isolated" and matched is not None:
            raise ValueError("isolated chat packing requires the standard block loader")
        if (
            self.training.mixture_prepared_storage == "references"
            and self.training.mixture_loader != "references"
        ):
            raise ValueError(
                "training.mixture_prepared_storage=references requires mixture_loader=references"
            )
        if self.training.mixture_loader == "references" and (
            self.dataset.source != "local_token_mixture"
            or self.model.memory == "byte"
            or matched is not None
        ):
            raise ValueError(
                "training.mixture_loader=references requires a token mixture without byte memory or matched stories"
            )
        if (
            matched is not None
            and matched.unpadded_documents
            and (
                matched.layout != "story"
                or (
                    self.training.micro_batch_size != 1
                    and matched.document_batching != "padded"
                )
                or self.evaluation.batch_size not in {None, 1}
                or (
                    self.training.micro_batch_size > 1
                    and self.evaluation.batch_size != 1
                )
                or self.runtime.engine != "pytorch"
                or self.model.memory not in {"none", "ngram"}
            )
        ):
            raise ValueError(
                "unpadded documents require story layout, batch size one and PyTorch none/ngram memory"
            )
        if (
            matched is not None
            and matched.document_batching == "padded"
            and (
                self.attention_kinds != {"dense"}
                or self.ffn_kinds != {"dense"}
                or self.training.gradient_accumulation != 1
            )
        ):
            raise ValueError(
                "padded document batching requires dense attention/FFN, no sidecars and accumulation one"
            )
        from klab.objectives import DEFAULT_KIND
        from klab.objectives import objective as registered_objective

        objective = registered_objective(self.training.objective.kind)
        if self.runtime.int8_training is not None:
            runtime = self.runtime
            if (
                runtime.engine != "pytorch"
                or runtime.backend not in {"cpu", "cuda", "rocm", "xpu"}
                or runtime.precision != "bf16"
                or runtime.master_weight_dtype != "fp32"
                or runtime.gradient_dtype != "fp32"
                or runtime.secondary_device_indices
                or runtime.parallel.sharded
                or runtime.compile_transformer_blocks
                or runtime.compile_output_head_loss
                or runtime.compile_dynamic_shapes
                or runtime.memory.activation_offload.enabled
                or runtime.memory.activation_checkpointing.enabled
                or self.checkpoint.background
                or self.model.memory != "none"
                or self.model.mtp_heads
                or self.model.subspace_bus is not None
                or self.model.trunk_loop is not None
                or self.model.pointer_head is not None
                or self.model.jepa_head is not None
                or self.model.role_embeddings
                or self.attention_kinds != {"dense"}
                or self.ffn_kinds != {"dense"}
                or any(attn.implementation == "flex" for _, attn in self.layer_specs)
                or not isinstance(self.optimizer, AdamWConfig)
                or self.optimizer.state_dtype != "fp32"
                or self.optimizer.state_offload
                or self.optimizer.fused
                or objective.kind != DEFAULT_KIND
                or self.training.trainable_parameters is not None
                or self.training.parent_checkpoint is not None
                or self.evaluation.grmc is not None
                or self.evaluation.gradient_bottleneck
            ):
                raise ValueError(
                    "runtime.int8_training requires single-device eager dense PyTorch "
                    "BF16, plain next-token training, unfused FP32 AdamW state, no "
                    "activation offload/recomputation, and synchronous checkpointing "
                    "without GRMC or gradient-bottleneck evaluation"
                )
        paired_data = self.dataset.source == "local_preference"
        if self.training.decision_brier_weight > 0 and (
            self.dataset.source != "local_chat" or self.runtime.engine != "pytorch"
        ):
            raise ValueError(
                "training.decision_brier_weight requires runtime.engine=pytorch and "
                "dataset.source=local_chat"
            )
        if self.training.decision_label_smoothing > 0 and (
            self.dataset.source != "local_chat" or self.runtime.engine != "pytorch"
        ):
            raise ValueError(
                "training.decision_label_smoothing requires runtime.engine=pytorch and "
                "dataset.source=local_chat"
            )
        if objective.pairs != paired_data and (
            objective.pairs or objective.kind != DEFAULT_KIND
        ):
            raise ValueError(
                f"objective {objective.kind!r} "
                + (
                    "trains on reply pairs and requires dataset.source=local_preference"
                    if objective.pairs
                    else "does not train on reply pairs; local_preference data needs "
                    "a pair objective, or next_token to tune on the chosen replies"
                )
            )
        if objective.reference and self.training.parent_checkpoint is None:
            raise ValueError(
                f"objective {objective.kind!r} measures against the parent "
                "checkpoint and requires training.parent_checkpoint"
            )
        if (objective.kind != DEFAULT_KIND or paired_data) and (
            self.runtime.engine != "pytorch"
            or self.model.memory == "byte"
            or matched is not None
            or self.runtime.compile_output_head_loss
            or self.runtime.secondary_device_indices
        ):
            raise ValueError(
                "objectives other than next_token and local_preference data require "
                "the PyTorch engine on one device, without byte memory, matched "
                "stories or the compiled output head"
            )
        # repeat_token documents are drawn from the tokenizer itself, so its
        # digest binds their content as a snapshot's digest binds text.
        if (
            self.tokenizer.origin is not None
            and self.dataset.source not in {"snapshot", "local_text", "local_chat"}
            and self.dataset.synthetic_task != "repeat_token"
        ):
            raise ValueError(
                "explicit tokenizer origin requires a content-bound consumer"
            )
        if self.evaluation.panels:
            if (
                self.runtime.engine != "pytorch"
                or self.model.memory not in {"none", "ngram"}
                or self.ffn_kinds != {"dense"}
            ):
                raise ValueError(
                    "fixed panels require dense-FFN PyTorch with no memory or token ngram memory"
                )
            if any(
                p.sequence_length != self.training.seq_len
                for p in self.evaluation.panels
            ):
                raise ValueError(
                    "fixed panel sequence length must match training.seq_len"
                )
        if self.training.seq_len > self.model.max_seq_len:
            raise ValueError("training.seq_len cannot exceed model.max_seq_len")
        grouped_query = (
            self.model.num_kv_heads is not None
            and self.model.num_kv_heads != self.model.num_heads
        )
        attentions: list[AttentionConfig] = []
        for _, layer_attention in self.layer_specs:
            if layer_attention not in attentions:
                attentions.append(layer_attention)
        for attention in attentions:
            if (
                attention.latent_dim is not None
                and attention.latent_dim % self.model.num_heads
            ):
                raise ValueError("attention.latent_dim must divide evenly across heads")
            if grouped_query and (
                attention.kind in {"mla", "block_sparse"}
                or (
                    attention.kind == "local_selected"
                    and attention.latent_dim is not None
                )
                or self.runtime.engine == "mlx"
            ):
                raise ValueError(
                    "grouped-query attention is supported only for PyTorch dense, "
                    "sliding_window, or non-latent local_selected attention"
                )
            scaling = attention.rope_scaling
            if scaling is not None:
                if self.runtime.engine != "pytorch":
                    raise ValueError(
                        "attention.rope_scaling requires the PyTorch engine"
                    )
                if scaling.original_max_seq_len >= self.model.max_seq_len:
                    raise ValueError(
                        "attention.rope_scaling.original_max_seq_len must be below "
                        "model.max_seq_len"
                    )
            if attention.implementation in {"sdpa", "flex"} and (
                self.runtime.engine != "pytorch"
            ):
                raise ValueError("SDPA and flex attention require the PyTorch engine")
            if (
                attention.implementation == "flex"
                and self.runtime.memory.activation_checkpointing.enabled
                and self.runtime.memory.activation_checkpointing.strategy != "ffn_only"
            ):
                raise ValueError(
                    "flex attention cannot be recomputed (PyTorch fails the "
                    "checkpoint's tensor-metadata check, pytorch/pytorch#166926): "
                    "turn runtime.memory.activation_checkpointing off or use "
                    "strategy: ffn_only"
                )
        if self.runtime.engine == "mlx" and self.model.output_head_rank is not None:
            raise ValueError("model.output_head_rank needs the PyTorch engine")
        if self.model.mtp_heads > 0 and self.runtime.engine != "pytorch":
            raise ValueError("model.mtp_heads requires the PyTorch engine")
        if self.model.role_embeddings and self.runtime.engine != "pytorch":
            raise ValueError("model.role_embeddings requires the PyTorch engine")
        if any(
            tid >= self.model.vocab_size for tid in self.model.memory_boundary_token_ids
        ):
            raise ValueError(
                "model.memory_boundary_token_ids entries must be smaller than model.vocab_size"
            )
        if any(
            tid >= self.model.vocab_size
            for tid in self.model.memory_skip_address_token_ids
        ):
            raise ValueError(
                "model.memory_skip_address_token_ids entries must be smaller than model.vocab_size"
            )
        overlap = set(self.model.memory_boundary_token_ids) & set(
            self.model.memory_skip_address_token_ids
        )
        if overlap:
            raise ValueError(
                "model.memory_boundary_token_ids and model.memory_skip_address_token_ids "
                f"must be disjoint; overlap={sorted(overlap)}"
            )
        if (
            self.training.token_loss_weighting == "rho1"
            and self.runtime.engine != "pytorch"
        ):
            raise ValueError(
                "training.token_loss_weighting=rho1 requires the PyTorch engine"
            )
        has_darkmatter_opts = bool(
            (self.model.subspace_bus is not None and self.model.subspace_bus.enabled)
            or (
                self.model.trunk_loop is not None
                and self.model.trunk_loop.num_loops > 1
            )
            or (self.model.pointer_head is not None and self.model.pointer_head.enabled)
            or (self.model.jepa_head is not None and self.model.jepa_head.enabled)
            or (
                self.training.gradient_routing is not None
                and self.training.gradient_routing.enabled
            )
        )
        if has_darkmatter_opts and self.runtime.engine != "pytorch":
            raise ValueError(
                "DarkMatter subspace_bus, trunk_loop, pointer_head, jepa_head, "
                "and gradient_routing require the PyTorch engine"
            )
        if (
            self.model.trunk_loop is not None
            and self.model.trunk_loop.num_loops > 1
            and any(
                layer_attn.kind not in {"dense", "sliding_window"}
                for _, layer_attn in self.layer_specs
            )
        ):
            raise ValueError(
                "model.trunk_loop (num_loops > 1) requires dense or sliding_window attention"
            )
        if self.runtime.engine == "mlx" and (
            self.model.layers
            or self.external_components
            or "ultramem_v2" in self.ffn_kinds
        ):
            raise ValueError(
                "the MLX engine builds one built-in block for every layer; "
                "model.layers, ultramem_v2, and kinds from other packages need the PyTorch engine"
            )
        if (
            "ultramem_v2" in self.ffn_kinds
            and self.runtime.secondary_device_indices
            and not self.runtime.parallel.sharded
        ):
            raise ValueError(
                "ultramem_v2 multi-device training requires sharded memory parallelism "
                "(runtime.parallel.mode: zero1, zero2, or fsdp), not replicated"
            )
        policy = self.checkpoint.retention
        if policy is not None and (
            policy.terminal_step != self.training.max_steps
            or policy.terminal_targets != self.training.max_tokens
        ):
            raise ValueError("retention terminal boundary must match training limits")
        if self.optimizer.warmup_steps >= self.training.max_steps:
            raise ValueError(
                "optimizer.warmup_steps must be smaller than training.max_steps"
            )
        if self.optimizer.lr_schedule == "wsd":
            if (
                not isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig))
                or self.runtime.engine != "pytorch"
            ):
                raise ValueError(
                    "optimizer.lr_schedule=wsd requires PyTorch AdamW or Muon+AdamW"
                )
            if self.optimizer.decay_steps is not None:
                raise ValueError(
                    "optimizer.lr_schedule=wsd uses optimizer.wsd_decay_steps or "
                    "--wsd-decay-tokens, not optimizer.decay_steps"
                )
            if self.optimizer.wsd_decay_steps is not None and (
                self.optimizer.warmup_steps
                + self.training.stable_steps
                + self.optimizer.wsd_decay_steps
                > self.training.max_steps
            ):
                raise ValueError(
                    "warmup_steps + stable_steps + wsd_decay_steps cannot exceed "
                    "training.max_steps"
                )
        elif (
            isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig))
            and self.optimizer.wsd_decay_steps is not None
        ):
            raise ValueError(
                "optimizer.wsd_decay_steps requires optimizer.lr_schedule=wsd"
            )
        if (
            isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig))
            and self.optimizer.decay_steps is not None
        ):
            if not (
                self.optimizer.warmup_steps
                < self.optimizer.decay_steps
                <= self.training.max_steps
            ):
                raise ValueError(
                    "optimizer.decay_steps must exceed warmup_steps and not exceed training.max_steps"
                )
            if self.runtime.engine == "mlx":
                raise ValueError("optimizer.decay_steps is unsupported for MLX")
        if self.training.stable_steps:
            if (
                not isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig))
                or self.runtime.engine != "pytorch"
            ):
                raise ValueError("stable_steps requires PyTorch AdamW or Muon+AdamW")
            if self.optimizer.lr_schedule == "cosine":
                horizon = self.optimizer.decay_steps or self.training.max_steps
                if self.optimizer.warmup_steps + self.training.stable_steps >= horizon:
                    raise ValueError(
                        "warmup_steps + stable_steps must be below decay horizon"
                    )
            elif (
                self.optimizer.warmup_steps + self.training.stable_steps
                > self.training.max_steps
            ):
                raise ValueError(
                    "warmup_steps + stable_steps cannot exceed training.max_steps"
                )
        if (
            isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig))
            and (
                self.optimizer.memory_table_lr_multiplier != 1.0
                or self.optimizer.memory_table_weight_decay is not None
                or self.optimizer.memory_table_optimizer != "sparse_row_adagrad"
            )
            and (self.runtime.engine != "pytorch" or self.model.memory != "ngram")
        ):
            raise ValueError(
                "memory table optimizer policy requires PyTorch ngram memory"
            )
        if self.model.memory_storage == "tiered_nvme":
            if self.runtime.engine != "pytorch":
                raise ValueError(
                    "model.memory_storage=tiered_nvme requires the PyTorch engine"
                )
            if not self.uses_sparse_engram:
                raise ValueError(
                    "model.memory_storage=tiered_nvme requires "
                    "optimizer.memory_table_optimizer=sparse_row_adagrad"
                )
            if (
                self.runtime.secondary_device_indices
                and not self.runtime.parallel.sharded
            ):
                raise ValueError(
                    "model.memory_storage=tiered_nvme multi-device training requires "
                    "a sharded parallel mode (zero1, zero2, or fsdp), not replicated"
                )
        if self.optimizer.floor > self.optimizer.peak:
            raise ValueError("optimizer.floor cannot exceed optimizer.peak")
        if isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig)) and any(
            not 0 <= beta < 1 for beta in self.optimizer.betas
        ):
            raise ValueError("optimizer.betas entries must be in [0, 1)")
        if isinstance(self.optimizer, MuonAdamWConfig) and (
            self.runtime.engine != "pytorch"
            or self.runtime.backend not in {"auto", "cpu", "cuda", "rocm", "xpu"}
        ):
            raise ValueError(
                "optimizer.name=muon_adamw requires PyTorch on cpu, cuda, rocm, or xpu"
            )
        if self.optimizer.state_offload and self.runtime.engine != "pytorch":
            raise ValueError("optimizer.state_offload requires the PyTorch engine")
        if (
            isinstance(self.optimizer, AdamWConfig)
            and self.optimizer.fused
            and (
                self.optimizer.state_offload
                or self.optimizer.state_dtype != "fp32"
                or self.runtime.master_weight_dtype != "fp32"
            )
        ):
            raise ValueError(
                "optimizer.fused needs FP32 master weights, FP32 optimizer state "
                "and no state_offload"
            )
        if self.runtime.master_weight_dtype != "fp32":
            if self.runtime.engine != "pytorch":
                raise ValueError(
                    "runtime.master_weight_dtype: bf16_sr requires the PyTorch engine"
                )
            if not isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig)):
                raise ValueError(
                    "runtime.master_weight_dtype: bf16_sr requires AdamW or Muon+AdamW"
                )
            if self.runtime.precision == "fp16":
                raise ValueError(
                    "runtime.master_weight_dtype: bf16_sr cannot be combined with "
                    "fp16 loss scaling"
                )
            if self.runtime.parallel.mode == "fsdp":
                raise ValueError(
                    "runtime.master_weight_dtype: bf16_sr supports replicated, "
                    "zero1, and zero2 parallel modes (not fsdp)"
                )
        if self.runtime.parallel.sharded and (
            not isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig))
            or self.optimizer.state_offload
            or self.evaluation.gradient_bottleneck
        ):
            raise ValueError(
                "runtime.parallel sharded modes require AdamW or Muon+AdamW without "
                "state_offload (Adafactor's factored state is not elementwise) "
                "and no evaluation.gradient_bottleneck"
            )
        if (
            isinstance(self.optimizer, MuonAdamWConfig)
            and self.runtime.parallel.mode == "fsdp"
        ):
            raise ValueError(
                "optimizer.name=muon_adamw supports replicated, zero1, and zero2 "
                "parallel modes (not fsdp)"
            )
        if self.runtime.parallel.sharded and self.runtime.gradient_dtype != "fp32":
            raise ValueError(
                "runtime.parallel sharded modes cannot be combined with gradient_dtype: bf16"
            )
        if (
            self.runtime.parallel.mode == "fsdp"
            and self.optimizer_state_dtype != "fp32"
        ):
            raise ValueError("runtime.parallel.mode=fsdp keeps FP32 optimizer state")
        low_precision = (
            self.runtime.gradient_dtype != "fp32"
            or self.optimizer_state_dtype != "fp32"
        )
        if low_precision and self.runtime.engine != "pytorch":
            raise ValueError(
                "bf16 gradients and optimizer state require the PyTorch engine"
            )
        if self.runtime.gradient_dtype != "fp32" and (
            not isinstance(self.optimizer, (AdamWConfig, MuonAdamWConfig))
            or self.runtime.precision == "fp16"
        ):
            raise ValueError(
                "runtime.gradient_dtype: bf16 requires AdamW or Muon+AdamW and no fp16 loss scaling"
            )
        if self.runtime.engine == "mlx" and self.runtime.backend != "metal":
            raise ValueError("MLX engine requires runtime.backend=metal")
        if self.runtime.engine == "pytorch" and self.runtime.backend == "metal":
            raise ValueError("PyTorch runtime does not use backend=metal")
        if (
            self.runtime.engine == "mlx"
            and self.model.num_kv_heads is not None
            and self.model.num_kv_heads != self.model.num_heads
        ):
            raise ValueError("MLX engine does not support grouped-query attention")
        return self
