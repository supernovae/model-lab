"""Truthful parameter accounting and shape-only model inspection."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import lru_cache

from torch import Tensor, nn

from klab.config.models import AttentionConfig, ModelConfig, RunConfig
from klab.model.moe import TopKMoE
from klab.model.transformer import DenseLM


@dataclass(frozen=True)
class TensorSpec:
    """One canonical model tensor, represented without allocating it."""

    shape: tuple[int, ...]
    dtype: str = "float32"
    trainable: bool = True
    alias_of: str | None = None
    sparse_row_adagrad: bool = False
    offloaded_storage: str | None = None

    @property
    def numel(self) -> int:
        result = 1
        for dimension in self.shape:
            result *= dimension
        return result


@dataclass(frozen=True)
class ParameterInventory:
    """Disjoint parameter categories for a configured decoder."""

    total: int
    trainable: int
    active_per_token: int
    embedding: int
    output_head: int
    attention: int
    dense_ffn: int
    routed_expert: int
    shared_expert: int
    router: int
    norm: int
    memory_table: int
    memory_adapter: int
    frozen: int


def _add(
    tensors: dict[str, TensorSpec],
    name: str,
    shape: tuple[int, ...],
    *,
    dtype: str = "float32",
    trainable: bool = True,
    sparse_row_adagrad: bool = False,
    offloaded_storage: str | None = None,
) -> None:
    tensors[name] = TensorSpec(
        shape,
        dtype=dtype,
        trainable=trainable,
        sparse_row_adagrad=sparse_row_adagrad,
        offloaded_storage=offloaded_storage,
    )


def _memory_table_name(name: str) -> bool:
    if name.startswith("extra_memories."):
        name = "memory." + name.split(".", 2)[2]
    return (
        name.startswith(("memory.table.", "memory.extra_tables."))
        or name == "memory.embedding.weight"
    )


@lru_cache(maxsize=64)
def _built_shapes_cached(
    slot: str, kind: str, model_json: str, attention_json: str, params_json: str
) -> tuple[tuple[str, tuple[int, ...], bool], ...]:
    import json

    from klab.components import build

    module = build(
        slot,  # type: ignore[arg-type]
        kind,
        ModelConfig.model_validate_json(model_json),
        AttentionConfig.model_validate_json(attention_json),
        json.loads(params_json),
    )
    return tuple(
        (name, tuple(parameter.shape), parameter.requires_grad)
        for name, parameter in module.named_parameters()
    )


def _built_shapes(
    slot: str,
    kind: str,
    model: ModelConfig,
    attention: AttentionConfig,
    params: Mapping[str, object],
) -> tuple[tuple[str, tuple[int, ...], bool], ...]:
    """Parameter shapes of a kind from another package, read from one instance.

    Lab knows the shapes of its own kinds without building them. Another
    package's kind is built once per distinct setting on the CPU and its
    parameters are listed; the instance is then dropped.
    """
    from klab.training.manifest import canonical_json

    return _built_shapes_cached(
        slot,
        kind,
        model.model_dump_json(),
        attention.model_dump_json(),
        canonical_json(dict(params)).decode(),
    )


def _add_built(
    tensors: dict[str, TensorSpec],
    prefix: str,
    shapes: tuple[tuple[str, tuple[int, ...], bool], ...],
) -> None:
    for name, shape, trainable in shapes:
        _add(tensors, f"{prefix}.{name}", shape, trainable=trainable)


def _add_attention(
    tensors: dict[str, TensorSpec],
    attention_prefix: str,
    m: ModelConfig,
    attention: AttentionConfig,
) -> None:
    from klab.components import is_builtin

    d = m.hidden_dim
    if not is_builtin("attention", attention.kind):
        _add_built(
            tensors,
            attention_prefix,
            _built_shapes("attention", attention.kind, m, attention, attention.params),
        )
        return
    if attention.latent_dim is not None:
        latent = attention.latent_dim
        _add(tensors, f"{attention_prefix}.q_proj.weight", (d, d))
        _add(tensors, f"{attention_prefix}.kv_down.weight", (latent, d))
        _add(tensors, f"{attention_prefix}.k_up.weight", (d, latent))
        _add(tensors, f"{attention_prefix}.out_proj.weight", (d, latent))
    else:
        kv_dim = (m.num_kv_heads or m.num_heads) * (d // m.num_heads)
        _add(tensors, f"{attention_prefix}.q_proj.weight", (d, d))
        _add(tensors, f"{attention_prefix}.k_proj.weight", (kv_dim, d))
        _add(tensors, f"{attention_prefix}.v_proj.weight", (kv_dim, d))
        _add(tensors, f"{attention_prefix}.out_proj.weight", (d, d))
    if attention.selector == "learned":
        assert attention.block_size is not None
        _add(
            tensors,
            f"{attention_prefix}.pool_logits",
            (m.num_heads, attention.block_size),
        )
        _add(tensors, f"{attention_prefix}.coarse_gate", (m.num_heads,))


def _add_feed_forward(
    tensors: dict[str, TensorSpec],
    ffn_prefix: str,
    m: ModelConfig,
    attention: AttentionConfig,
    shared_ultramem_pools: dict[str, str] | None = None,
) -> None:
    from klab.components import is_builtin

    d, f = m.hidden_dim, m.ffn_dim
    swiglu = (("gate", (f, d)), ("up", (f, d)), ("down", (d, f)))
    if not is_builtin("ffn", m.ffn):
        _add_built(
            tensors,
            ffn_prefix,
            _built_shapes("ffn", m.ffn, m, attention, m.ffn_params),
        )
    elif m.ffn == "dense":
        for projection, shape in swiglu:
            _add(tensors, f"{ffn_prefix}.{projection}.weight", shape)
    elif m.ffn == "ultramem_v2":
        from klab.ultramem_v2 import UltraMemV2Params

        params = UltraMemV2Params.model_validate(m.ffn_params)
        dv = params.resolved_value_dim(d)
        for projection, shape in swiglu:
            _add(tensors, f"{ffn_prefix}.{projection}.weight", shape)
        _add(
            tensors,
            f"{ffn_prefix}.query_proj.weight",
            (params.num_heads * 2 * params.key_dim, d),
        )
        _add(tensors, f"{ffn_prefix}.q1_norm.weight", (params.key_dim,))
        _add(tensors, f"{ffn_prefix}.q2_norm.weight", (params.key_dim,))
        _add(
            tensors,
            f"{ffn_prefix}.keys1",
            (params.num_heads, params.num_subkeys, params.key_dim),
        )
        _add(
            tensors,
            f"{ffn_prefix}.keys2",
            (params.num_heads, params.num_subkeys, params.key_dim),
        )
        _add(
            tensors,
            f"{ffn_prefix}.tucker_u1",
            (params.num_heads, params.num_subkeys, params.tucker_rank),
        )
        _add(
            tensors,
            f"{ffn_prefix}.tucker_u2",
            (params.num_heads, params.num_subkeys, params.tucker_rank),
        )
        _add(
            tensors,
            f"{ffn_prefix}.tucker_core",
            (params.num_heads, params.tucker_rank, params.tucker_rank),
        )
        pool_key = f"{ffn_prefix}.pool.values"
        group = params.shared_pool_group
        pools = shared_ultramem_pools if shared_ultramem_pools is not None else {}
        if group is not None and group in pools:
            tensors[pool_key] = TensorSpec(
                (params.total_slots, dv),
                dtype="bfloat16",
                trainable=True,
                alias_of=pools[group],
                sparse_row_adagrad=True,
            )
        else:
            _add(
                tensors,
                pool_key,
                (params.total_slots, dv),
                dtype="bfloat16",
                trainable=True,
                sparse_row_adagrad=True,
            )
            if group is not None:
                pools[group] = pool_key
        q_dim = params.num_heads * 2 * params.key_dim
        if m.trunk_loop is not None and m.trunk_loop.num_loops > 1:
            _add(
                tensors,
                f"{ffn_prefix}.loop_query_offset",
                (m.trunk_loop.num_loops, q_dim),
            )
        if params.operator_mode == "fast_weight":
            op_inner = params.resolved_operator_inner_dim(d)
            _add(tensors, f"{ffn_prefix}.op_v_proj.weight", (op_inner, d))
            _add(tensors, f"{ffn_prefix}.op_u_proj.weight", (d, op_inner))
        else:
            _add(tensors, f"{ffn_prefix}.mem_gate.weight", (d, d))
            _add(tensors, f"{ffn_prefix}.val_expand.weight", (d, dv))
        if params.uses_abstain_gate:
            _add(tensors, f"{ffn_prefix}.abstain_proj.weight", (1, q_dim))
            _add(tensors, f"{ffn_prefix}.abstain_bias", (1,))
    else:
        _add(tensors, f"{ffn_prefix}.router.weight", (m.num_experts, d))
        for expert in range(m.num_experts):
            for projection, shape in swiglu:
                _add(
                    tensors,
                    f"{ffn_prefix}.experts.{expert}.{projection}.weight",
                    shape,
                )
        if m.shared_expert:
            for projection, shape in swiglu:
                _add(
                    tensors,
                    f"{ffn_prefix}.shared_expert.{projection}.weight",
                    shape,
                )


def named_tensor_inventory(
    model_config: ModelConfig,
    attention_config: AttentionConfig | None = None,
    *,
    trainable_parameters: tuple[str, ...] | None = None,
    weight_dtype: str = "float32",
    sparse_engram: bool = False,
) -> Mapping[str, TensorSpec]:
    """Return the canonical parameter schema without constructing a model.

    Alias entries have the same shape as their stored tensor and point at its
    canonical name.
    """
    attention = attention_config or AttentionConfig()
    m = model_config
    d, v = m.hidden_dim, m.vocab_size
    tensors: dict[str, TensorSpec] = {}
    _add(tensors, "embedding.weight", (v, d))
    if m.role_embeddings:
        _add(tensors, "role_embedding.weight", (4, d))

    shared_ultramem_pools: dict[str, str] = {}
    for index, (layer, layer_attention) in enumerate(m.layer_specs(attention)):
        prefix = f"blocks.{index}"
        _add(tensors, f"{prefix}.norm1.weight", (d,))
        _add(tensors, f"{prefix}.norm2.weight", (d,))
        _add_attention(tensors, f"{prefix}.attention", layer, layer_attention)
        _add_feed_forward(
            tensors,
            f"{prefix}.ffn",
            layer,
            layer_attention,
            shared_ultramem_pools,
        )
        if layer.subspace_bus is not None and layer.subspace_bus.enabled:
            d_mem = layer.subspace_bus.memory_dim(d)
            d_work = d - d_mem
            _add(tensors, f"{prefix}.bus_mixer.norm_work.weight", (d_work,))
            _add(tensors, f"{prefix}.bus_mixer.norm_mem.weight", (d_mem,))
            _add(tensors, f"{prefix}.bus_mixer.mem_to_work.weight", (d_work, d_mem))
            _add(tensors, f"{prefix}.bus_mixer.work_to_mem.weight", (d_mem, d_work))
            _add(tensors, f"{prefix}.bus_mixer.gate_mem_to_work", (1,))
            _add(tensors, f"{prefix}.bus_mixer.gate_work_to_mem", (1,))
            _add(tensors, f"{prefix}.bus_mixer.direct_work_gate", (1,))
        if layer.trunk_loop is not None and layer.trunk_loop.num_loops > 1:
            r_loops = int(layer.trunk_loop.num_loops)
            kv_dim = (layer.num_kv_heads or layer.num_heads) * (d // layer.num_heads)
            _add(tensors, f"{prefix}.loop_adapter.pass_query_embed", (r_loops, d))
            _add(tensors, f"{prefix}.loop_adapter.pass_norm_scale", (r_loops, d))
            _add(tensors, f"{prefix}.loop_adapter.local_k_proj.weight", (kv_dim, d))
            _add(tensors, f"{prefix}.loop_adapter.local_v_proj.weight", (kv_dim, d))
            _add(
                tensors,
                f"{prefix}.loop_adapter.local_mix_logit",
                (max(1, r_loops - 1), layer.num_heads),
            )

    _add(tensors, "norm.weight", (d,))
    if m.external_memory:
        _add_built(
            tensors,
            "memory",
            _built_shapes("memory", m.memory, m, attention, m.memory_params),
        )
    elif m.memory != "none":
        streams = (
            (len(m.memory_ngram_orders) or 1) * m.memory_hash_heads
            if m.memory == "ngram"
            else 1
        )
        ports = max(1, len(m.memory_block_sites))
        engram_offloaded = (
            "tiered_nvme"
            if m.memory == "ngram" and m.memory_storage == "tiered_nvme"
            else None
        )
        engram_sparse = m.memory == "ngram" and (
            sparse_engram or engram_offloaded is not None
        )
        engram_dtype = (
            "float8_e4m3fn"
            if engram_offloaded is not None
            and m.memory_storage_dtype == "fp8_e4m3_rowscale"
            else ("bfloat16" if engram_sparse else "float32")
        )
        for port in range(ports):
            prefix = (
                "memory"
                if port == 0
                else f"extra_memories.{m.memory_block_sites[port]}"
            )
            sizes = (m.memory_table_sizes or (m.memory_table_size,) * streams * ports)[
                port * streams : (port + 1) * streams
            ]
            _add(
                tensors,
                f"{prefix}.table.weight",
                (sizes[0], m.memory_dim),
                dtype=engram_dtype,
                sparse_row_adagrad=engram_sparse,
                offloaded_storage=engram_offloaded,
            )
            if m.memory == "ngram":
                for stream in range(1, streams):
                    _add(
                        tensors,
                        f"{prefix}.extra_tables.{stream - 1}.weight",
                        (
                            sizes[stream],
                            m.memory_dim,
                        ),
                        dtype=engram_dtype,
                        sparse_row_adagrad=engram_sparse,
                        offloaded_storage=engram_offloaded,
                    )
            if m.memory == "ngram":
                _add(tensors, f"{prefix}.output.weight", (d, streams * m.memory_dim))
                _add(tensors, f"{prefix}.key.weight", (d, streams * m.memory_dim))
                _add(tensors, f"{prefix}.gate.query_norm.weight", (d,))
                _add(tensors, f"{prefix}.gate.key_norm.weight", (d,))
                if m.memory_conv_kernel_size:
                    _add(
                        tensors,
                        f"{prefix}.conv.weight",
                        (d, 1, m.memory_conv_kernel_size),
                    )
                    _add(tensors, f"{prefix}.conv_norm.weight", (d,))
            else:
                _add(tensors, f"{prefix}.output.weight", (d, m.memory_dim))
                _add(tensors, f"{prefix}.gate.weight", (1, d))

    if m.tie_embeddings:
        tensors["output.weight"] = TensorSpec((v, d), alias_of="embedding.weight")
    elif m.output_head_rank is not None:
        _add(tensors, "output_down.weight", (m.output_head_rank, d))
        _add(tensors, "output.weight", (v, m.output_head_rank))
    else:
        _add(tensors, "output.weight", (v, d))
    if m.mtp_heads > 0:
        from klab.model.mtp import mtp_block_model_config

        mtp_layer = mtp_block_model_config(m)
        _add(tensors, "mtp.hidden_norm.weight", (d,))
        _add(tensors, "mtp.embed_norm.weight", (d,))
        _add(tensors, "mtp.proj.weight", (d, 2 * d))
        _add(tensors, "mtp.block.norm1.weight", (d,))
        _add(tensors, "mtp.block.norm2.weight", (d,))
        _add_attention(tensors, "mtp.block.attention", mtp_layer, attention)
        _add_feed_forward(tensors, "mtp.block.ffn", mtp_layer, attention)
        _add(tensors, "mtp.norm.weight", (d,))
    if m.pointer_head is not None and m.pointer_head.enabled:
        dp = int(m.pointer_head.proj_dim)
        _add(tensors, "pointer_head.q_norm.weight", (dp,))
        _add(tensors, "pointer_head.k_norm.weight", (dp,))
        _add(tensors, "pointer_head.q_proj.weight", (dp, d))
        _add(tensors, "pointer_head.k_proj.weight", (dp, d))
        _add(tensors, "pointer_head.gate_proj.weight", (1, d))
        _add(tensors, "pointer_head.gate_bias", (1,))
    if m.jepa_head is not None and m.jepa_head.enabled:
        dj = m.jepa_head.resolved_predictor_dim(d)
        k_steps = int(m.jepa_head.num_steps)
        _add(tensors, "jepa_head.input_norm.weight", (d,))
        _add(tensors, "jepa_head.target_norm.weight", (d,))
        _add(tensors, "jepa_head.step_embed", (k_steps, d))
        _add(tensors, "jepa_head.mlp_in.weight", (dj, d))
        _add(tensors, "jepa_head.mlp_out.weight", (d, dj))
    if weight_dtype != "float32":
        tensors = {
            name: TensorSpec(
                spec.shape,
                dtype=spec.dtype if spec.sparse_row_adagrad else weight_dtype,
                trainable=spec.trainable,
                alias_of=spec.alias_of,
                sparse_row_adagrad=spec.sparse_row_adagrad,
                offloaded_storage=spec.offloaded_storage,
            )
            for name, spec in tensors.items()
        }
    if trainable_parameters is None:
        return tensors
    if (
        type(trainable_parameters) is not tuple
        or not trainable_parameters
        or len(trainable_parameters) != len(set(trainable_parameters))
    ):
        raise ValueError(
            "trainable_parameters must be a nonempty tuple of unique names"
        )
    unknown = set(trainable_parameters) - set(tensors)
    if unknown:
        raise ValueError(f"unknown trainable parameter names: {sorted(unknown)}")
    invalid = [
        name
        for name in trainable_parameters
        if tensors[name].alias_of is not None or not tensors[name].trainable
    ]
    if invalid:
        raise ValueError(
            "trainable parameter names must identify trainable canonical storages: "
            f"{sorted(invalid)}"
        )
    selected = set(trainable_parameters)
    return {
        name: TensorSpec(
            spec.shape,
            spec.dtype,
            trainable=(
                spec.alias_of in selected
                if spec.alias_of is not None
                else name in selected
            ),
            alias_of=spec.alias_of,
            sparse_row_adagrad=spec.sparse_row_adagrad,
            offloaded_storage=spec.offloaded_storage,
        )
        for name, spec in tensors.items()
    }


def _sum_specs(tensors: Mapping[str, TensorSpec], predicate: object) -> int:
    return sum(
        spec.numel
        for name, spec in tensors.items()
        if spec.alias_of is None and predicate(name, spec)  # type: ignore[operator]
    )


def parameter_inventory(config: RunConfig) -> ParameterInventory:
    """Aggregate the pure canonical tensor schema into disjoint categories."""
    m = config.model
    tensors = named_tensor_inventory(
        m,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        sparse_engram=config.uses_sparse_engram,
    )
    stored = lambda name, spec: spec.alias_of is None
    vocab_embedding = _sum_specs(tensors, lambda name, spec: name == "embedding.weight")
    role_embedding = _sum_specs(
        tensors, lambda name, spec: name == "role_embedding.weight"
    )
    embedding = vocab_embedding + role_embedding
    output = _sum_specs(
        tensors,
        lambda name, spec: (
            name in {"output.weight", "output_down.weight"}
            or (name.startswith("pointer_head.") and not name.endswith("_norm.weight"))
        ),
    )
    attention = _sum_specs(
        tensors,
        lambda name, spec: ".attention." in name or ".loop_adapter." in name,
    )
    dense = _sum_specs(
        tensors,
        lambda name, spec: (
            name == "mtp.proj.weight"
            or (name.startswith("jepa_head.") and not name.endswith("_norm.weight"))
            or (
                ".ffn." in name
                and ".experts." not in name
                and ".shared_expert." not in name
                and ".router." not in name
                and not spec.sparse_row_adagrad
            )
        ),
    )
    routed = _sum_specs(tensors, lambda name, spec: ".ffn.experts." in name)
    shared = _sum_specs(tensors, lambda name, spec: ".ffn.shared_expert." in name)
    router = _sum_specs(tensors, lambda name, spec: ".ffn.router." in name)
    norm = _sum_specs(
        tensors,
        lambda name, spec: (
            name
            in {
                "norm.weight",
                "mtp.hidden_norm.weight",
                "mtp.embed_norm.weight",
                "pointer_head.q_norm.weight",
                "pointer_head.k_norm.weight",
                "jepa_head.input_norm.weight",
                "jepa_head.target_norm.weight",
            }
            or ".norm" in name
        ),
    )
    engram_table = _sum_specs(
        tensors,
        lambda name, spec: _memory_table_name(name),
    )
    pkm_table = _sum_specs(
        tensors,
        lambda name, spec: spec.sparse_row_adagrad and not _memory_table_name(name),
    )
    table = engram_table + pkm_table
    adapter = _sum_specs(
        tensors,
        lambda name, spec: (
            (
                name.startswith(("memory.", "extra_memories."))
                and not (_memory_table_name(name))
            )
            or (".bus_mixer." in name and ".norm" not in name)
        ),
    )
    total = _sum_specs(tensors, stored)
    trainable = _sum_specs(tensors, lambda name, spec: spec.trainable)
    frozen = total - trainable
    active = total
    if not m.tie_embeddings:
        active -= vocab_embedding - m.hidden_dim
    if m.role_embeddings:
        active -= 3 * m.hidden_dim
    pkm_active = 0
    for layer, _ in config.layer_specs:
        if layer.ffn == "moe":
            per_expert = 3 * layer.hidden_dim * layer.ffn_dim
            active -= (layer.num_experts - layer.experts_per_token) * per_expert
        elif layer.ffn == "ultramem_v2":
            from klab.ultramem_v2 import UltraMemV2Params

            p = UltraMemV2Params.model_validate(layer.ffn_params)
            pkm_active += p.num_heads * p.top_k * p.resolved_value_dim(layer.hidden_dim)
    if pkm_table:
        active -= max(0, pkm_table - pkm_active)
    if m.memory != "none" and not m.external_memory:
        streams = (
            (len(m.memory_ngram_orders) or 1) * m.memory_hash_heads
            if m.memory == "ngram"
            else 1
        )
        active -= engram_table - streams * m.memory_dim * max(
            1, len(m.memory_block_sites)
        )
    return ParameterInventory(
        total,
        trainable,
        active,
        embedding,
        output,
        attention,
        dense,
        routed,
        shared,
        router,
        norm,
        table,
        adapter,
        frozen,
    )


# Engram paper, Table 5: Engram-27B uses 2,262,400 rows per head for a 129,280
# token vocabulary (17.5 rows per vocabulary entry); Engram-40B uses 56.
PAPER_ROWS_PER_VOCABULARY_ENTRY = 17.5
PAPER_MEMORY_SHARE = 5.7 / 26.7


def memory_advisories(config: RunConfig) -> list[dict[str, str]]:
    """Advice about n-gram memory sizing that needs no corpus statistics.

    Nothing here refuses a config. Each entry states its evidence and what
    remains unknown, because corpus n-gram statistics are not available to
    ``inspect``; ``klab data engram-sizing`` measures them.
    """
    model = config.model
    if model.memory != "ngram":
        return []
    notes = []
    smallest = min(model.memory_table_sizes)
    ratio = smallest / model.vocab_size
    if ratio < PAPER_ROWS_PER_VOCABULARY_ENTRY:
        notes.append(
            {
                "code": "memory_tables_small_for_vocabulary",
                "message": (
                    f"The smallest table has {smallest:,} rows, {ratio:.1f} per "
                    f"vocabulary entry ({model.vocab_size:,}). The Engram paper's "
                    "smallest (Engram-27B, Table 5) has 2,262,400 rows per hash "
                    f"head for 129,280 tokens, {PAPER_ROWS_PER_VOCABULARY_ENTRY} per "
                    "entry. Order 2 can address vocabulary**2 keys and order 3 "
                    "vocabulary**3, so small tables mix many n-grams into each row."
                ),
            }
        )
    inventory = parameter_inventory(config)
    share = inventory.memory_table / inventory.total
    notes.append(
        {
            "code": "memory_tables_never_measured",
            "message": (
                f"The n-gram tables are {share:.1%} of parameters (the paper's "
                f"Engram-27B: {PAPER_MEMORY_SHARE:.0%} of total, Table 1; that model "
                "is a mixture of experts, so the figures are not directly "
                "comparable). inspect does not know your corpus's distinct n-gram "
                "counts or frequencies, so whether these sizes collide on your data "
                "is unmeasured. Measure it: klab data engram-sizing PREPARED_ROOT "
                "--config CONFIG"
            ),
        }
    )
    if (
        not config.uses_sparse_engram
        and config.optimizer.memory_table_lr_multiplier == 1.0
    ):
        notes.append(
            {
                "code": "memory_table_optimizer_defaults",
                "message": (
                    "Tables train at the base learning rate with weight decay. The "
                    "paper trains its embeddings with Adam at 5x the learning rate "
                    "and no weight decay (Sec. 4.1, Table 5); see "
                    "optimizer.memory_table_lr_multiplier and "
                    "optimizer.memory_table_weight_decay."
                ),
            }
        )
    return notes


def _spec_weight_bytes(spec: TensorSpec) -> int:
    if spec.dtype == "float8_e4m3fn":
        # 1 byte FP8 payload per weight + 1 bf16 (2 bytes) scale per row.
        return spec.numel + spec.shape[0] * 2
    if spec.dtype == "bfloat16":
        return spec.numel * 2
    return spec.numel * 4


def inspection_report(config: RunConfig) -> dict[str, int | str]:
    """Return ``inspect_model``-compatible accounting from shapes alone."""
    from klab.memory import optimizer_state_bytes

    inventory = parameter_inventory(config)
    expert = inventory.routed_expert + inventory.shared_expert
    engram = inventory.memory_table + inventory.memory_adapter
    tensors = named_tensor_inventory(
        config.model,
        config.attention,
        trainable_parameters=config.training.trainable_parameters,
        weight_dtype="bfloat16"
        if config.runtime.master_weight_dtype == "bf16_sr"
        else "float32",
        sparse_engram=config.uses_sparse_engram,
    )
    weight_bytes = sum(
        _spec_weight_bytes(spec) for spec in tensors.values() if spec.alias_of is None
    )
    optimizer_bytes = optimizer_state_bytes(config, inventory)
    extra_engram: dict[str, int | str] = {}
    if config.model.memory == "ngram":
        extra_engram["memory_storage"] = config.model.memory_storage
        extra_engram["memory_table_optimizer"] = (
            "sparse_row_adagrad" if config.uses_sparse_engram else "adamw"
        )
        if config.model.memory_storage == "tiered_nvme":
            nvme_weights = sum(
                _spec_weight_bytes(spec)
                for spec in tensors.values()
                if spec.alias_of is None and spec.offloaded_storage == "tiered_nvme"
            )
            nvme_adagrad = sum(
                spec.shape[0] * 4
                for spec in tensors.values()
                if spec.alias_of is None
                and spec.offloaded_storage == "tiered_nvme"
                and spec.trainable
            )
            nvme_total = nvme_weights + nvme_adagrad
            total_rows = sum(
                spec.shape[0]
                for spec in tensors.values()
                if spec.alias_of is None and spec.offloaded_storage == "tiered_nvme"
            )
            bitmap_bytes = (total_rows + 7) // 8
            hot_cache_budget = int(config.model.memory_hot_cache_gib * (1024**3))
            extra_engram["memory_storage_dtype"] = config.model.memory_storage_dtype
            extra_engram["engram_nvme_bytes"] = nvme_total
            extra_engram["engram_hot_cache_bytes"] = (
                min(nvme_total, hot_cache_budget) + bitmap_bytes
            )
    return {
        "total": inventory.total,
        "trainable": inventory.trainable,
        "active_per_token": inventory.active_per_token,
        "embedding": inventory.embedding,
        "attention": inventory.attention,
        "ffn": inventory.dense_ffn,
        "norm": inventory.norm,
        "output_head": inventory.output_head,
        "expert": expert,
        "routed_expert": inventory.routed_expert,
        "shared_expert": inventory.shared_expert,
        "router": inventory.router,
        "engram": engram,
        "engram_table": inventory.memory_table,
        "engram_adapter": inventory.memory_adapter,
        "frozen": inventory.frozen,
        "memory_injection": "none"
        if config.model.memory == "none"
        else config.model.memory_injection,
        "memory_block_index": config.model.memory_block_index,
        **(
            {"memory_block_indices": list(config.model.memory_block_indices)}
            if config.model.memory_block_indices
            else {}
        ),
        **extra_engram,
        "expert_note": "not present in dense model"
        if "moe" not in config.ffn_kinds
        else "routed and shared expert storage; expert is a non-additive subtotal",
        "engram_note": "not present"
        if config.model.memory == "none"
        else "all tables and adapters counted in total; one row per table stream in active_per_token",
        "model_weight_bytes": weight_bytes,
        "optimizer_state_bytes": optimizer_bytes,
        "estimated_checkpoint_bytes": weight_bytes + optimizer_bytes,
    }


def _unique_numel(parameters: Iterable[nn.Parameter]) -> int:
    seen: set[int] = set()
    total = 0
    for parameter in parameters:
        if id(parameter) not in seen:
            seen.add(id(parameter))
            total += parameter.numel()
    return total


def inspect_model(model: nn.Module) -> dict[str, int | str]:
    """Count storage/direct use; optimizer fields assume FP32 AdamW.

    Use inspection_report for a configured optimizer rather than this model-only view.
    """
    if not isinstance(model, DenseLM):
        raise TypeError("inspection currently supports DenseLM")
    total = _unique_numel(model.parameters())
    trainable = _unique_numel(
        parameter for parameter in model.parameters() if parameter.requires_grad
    )
    embedding = model.embedding.weight.numel()
    tied = model.output.weight is model.embedding.weight
    attention = sum(
        _unique_numel(block.attention.parameters()) for block in model.blocks
    )
    dense_ffn = routed_expert = shared_expert = router = active_expert = 0
    for block in model.blocks:
        if isinstance(block.ffn, TopKMoE):
            routed_expert += _unique_numel(block.ffn.experts.parameters())
            active_expert += _unique_numel(
                parameter
                for expert_module in block.ffn.experts[: block.ffn.experts_per_token]
                for parameter in expert_module.parameters()
            )
            router += _unique_numel(block.ffn.router.parameters())
            if block.ffn.shared_expert is not None:
                shared_expert += _unique_numel(block.ffn.shared_expert.parameters())
                active_expert += _unique_numel(block.ffn.shared_expert.parameters())
        else:
            dense_ffn += _unique_numel(block.ffn.parameters())
    norm = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if name == "norm.weight" or ".norm" in name
    )
    output_head = (
        0
        if tied
        else model.output.weight.numel()
        + (model.output_down.weight.numel() if model.output_down is not None else 0)
    )
    active = total if tied else total - embedding + model.config.hidden_dim
    active -= routed_expert + shared_expert
    active += active_expert
    memory_parameters = memory_tables = active_memory_rows = frozen = 0
    for memory in ([model.memory] if model.memory is not None else []) + list(
        model.extra_memories.values()
    ):
        memory_parameters += _unique_numel(memory.parameters())
        frozen += sum(
            parameter.numel()
            for parameter in memory.parameters()
            if not parameter.requires_grad
        )
        for module in memory.modules():
            if isinstance(module, nn.Embedding) or getattr(
                getattr(module, "weight", None), "_klab_sparse_row_adagrad", False
            ):
                memory_tables += module.weight.numel()
                active_memory_rows += module.embedding_dim
    active -= memory_tables - active_memory_rows
    weight_bytes = sum(
        parameter.numel() * parameter.element_size() for parameter in model.parameters()
    )
    optimizer_state_bytes = trainable * 8 + 4 * sum(
        parameter.requires_grad for parameter in model.parameters()
    )
    expert = routed_expert + shared_expert
    return {
        "total": total,
        "trainable": trainable,
        "active_per_token": active,
        "embedding": embedding,
        "attention": attention,
        "ffn": dense_ffn,
        "norm": norm,
        "output_head": output_head,
        "expert": expert,
        "routed_expert": routed_expert,
        "shared_expert": shared_expert,
        "router": router,
        "engram": memory_parameters,
        "engram_table": memory_tables,
        "engram_adapter": memory_parameters - memory_tables,
        "memory_injection": "none"
        if model.memory is None
        else model.config.memory_injection,
        "memory_block_index": model.config.memory_block_index,
        **(
            {"memory_block_indices": list(model.config.memory_block_indices)}
            if model.config.memory_block_indices
            else {}
        ),
        "frozen": frozen,
        "expert_note": (
            "not present in dense model"
            if not routed_expert
            else "routed and shared expert storage; expert is a non-additive subtotal"
        ),
        "engram_note": (
            "not present"
            if model.memory is None
            else "all tables and adapters counted in total; one row per table stream in active_per_token"
        ),
        "model_weight_bytes": weight_bytes,
        "optimizer_state_bytes": optimizer_state_bytes,
        "estimated_checkpoint_bytes": weight_bytes + optimizer_state_bytes,
    }


def architecture_metrics(
    model: DenseLM, *, engram_stream_diagnostics: bool = False
) -> dict[str, Tensor]:
    """Return detached device diagnostics from the most recent model forward.

    This compatibility wrapper intentionally leaves scalar materialization to
    the execution boundary; converting accelerator tensors here would serialize
    every accumulated microbatch.
    """
    return model.architecture_metric_tensors(
        engram_stream_diagnostics=engram_stream_diagnostics
    )
