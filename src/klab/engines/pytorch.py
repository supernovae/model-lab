# Invalid persisted audit state remains a ValueError/RuntimeError contract.
"""PyTorch implementation of the engine-neutral training boundary."""

from __future__ import annotations

import random
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import replace
from typing import Any

import numpy as np
import torch
from torch.nn import functional

from klab import device_visibility
from klab.config.models import AdamWConfig, MuonAdamWConfig, RunConfig
from klab.engines.base import (
    CanonicalTensor,
    EngineNonFiniteError,
    EngineState,
    EvaluationResult,
    Microbatch,
    UpdateResult,
    WeightSource,
)
from klab.engines.multi_device import (
    ReplicaPool,
    accumulate_microbatch_diagnostics,
    compile_training_kernels,
    merge_replica_outputs,
    microbatch_position_mask,
)
from klab.engines.output_head import (
    chunked_output_head_cross_entropy,
    chunked_output_head_token_losses,
    decision_readout_loss,
)
from klab.engines.sharded import ShardGroup
from klab.evaluation.positions import PositionLoss
from klab.memory import MemoryMonitor, SpillLimits, translate_torch_allocation_error
from klab.model.engram_nvme import (
    EngramLookaheadPrefetcher,
    PortPrefetchBundle,
    engram_prefetch_context,
    engram_runtime_context,
    sparse_device_engram_tables,
    tiered_nvme_store_of,
)
from klab.model.inspection import architecture_metrics
from klab.model.transformer import DenseLM
from klab.model.ultramem_v2 import (
    export_sparse_adagrad_state,
    has_nonfinite_sparse_grads,
    load_sparse_adagrad_state,
    sparse_row_adagrad_pools,
    step_sparse_row_adagrad,
    zero_sparse_row_adagrad,
)
from klab.runtime import (
    make_grad_scaler,
    precision_context,
    synchronize,
    torch_device_for,
    validate_runtime,
)
from klab.runtime_profile import RuntimeAuthorization, require_authorization
from klab.training.int8_state import Int8Layout, Int8ProjectionState
from klab.training.objectives import Batch as ObjectiveBatch
from klab.training.objectives import Frozen, TrainingObjective, load_frozen_model
from klab.training.offload import ActivationOffload
from klab.training.optimizer import (
    OptimizerStateOffload,
    build_optimizer,
    learning_rate_for_step,
    set_optimizer_learning_rate,
)
from klab.training.pilot_progress import current_pilot_progress, pilot_phase
from klab.training.reduced_precision import Bf16GradientBuffers, cast_parameters_bf16
from klab.training.trainable import apply_trainable_parameter_filter
from klab.ultramem_v2 import ultramem_shard_context


def _rng_state(device: torch.device, backend: str) -> dict[str, object]:
    python_state = random.getstate()
    numpy_state = np.random.get_state()
    if backend in {"cuda", "rocm"}:
        device_rng = torch.cuda.get_rng_state(device)
    elif backend == "mps":
        device_rng = torch.mps.get_rng_state()
    elif backend == "xpu":
        device_rng = torch.xpu.get_rng_state(device)
    else:
        device_rng = None
    return {
        "python": python_state,
        "numpy_kind": numpy_state[0],
        "numpy_keys": torch.from_numpy(numpy_state[1].copy()),
        "numpy_pos": int(numpy_state[2]),
        "numpy_has_gauss": int(numpy_state[3]),
        "numpy_cached_gaussian": float(numpy_state[4]),
        "torch": torch.get_rng_state(),
        "device_type": backend,
        "device_index": device_visibility.physical_index(backend, device.index or 0),
        "device_rng": device_rng,
    }


def _restore_rng(state: Mapping[str, object], device: torch.device) -> None:
    random.setstate(state["python"])  # type: ignore[arg-type]
    keys = state["numpy_keys"]
    np.random.set_state(
        (
            str(state["numpy_kind"]),
            keys.numpy(),  # type: ignore[union-attr]
            int(state["numpy_pos"]),
            int(state["numpy_has_gauss"]),
            float(state["numpy_cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch"])  # type: ignore[arg-type]
    backend = state.get("device_type", "cpu")
    if backend in {"cuda", "rocm"}:
        torch.cuda.set_rng_state(state["device_rng"], device)  # type: ignore[arg-type]
    elif backend == "mps":
        torch.mps.set_rng_state(state["device_rng"])  # type: ignore[arg-type]
    elif backend == "xpu":
        torch.xpu.set_rng_state(state["device_rng"], device)  # type: ignore[arg-type]


@contextmanager
def _translate_allocation_failures(
    spill_limits: SpillLimits | None = None,
) -> Iterator[None]:
    try:
        yield
    except (RuntimeError, MemoryError) as error:
        translated = translate_torch_allocation_error(error, spill_limits)
        if translated is error:
            raise
        raise translated from error


def apply_recomputation_strategy(model: DenseLM, config: RunConfig) -> None:
    """Configure per-block recomputation (attention chunks, FFN-only, or layer cadence)."""
    recomputation = config.runtime.memory.activation_checkpointing
    model._recomputation_strategy = recomputation.strategy
    model._recomputation_every_n_layers = recomputation.every_n_layers
    chunks = (
        recomputation.enabled
        and recomputation.strategy == "transformer_block_and_attention"
    )
    for module in model.modules():
        if hasattr(module, "recompute_chunks"):
            module.recompute_chunks = chunks


def compile_transformer_blocks(
    model: DenseLM, config: RunConfig, device: torch.device
) -> None:
    """Compile each block's forward, which activation recomputation may then rerun.

    The RoPE tables are built to ``max_seq_len`` first, so a block compiles once
    against its final buffers. A table that grew during the first forward would
    give the forward and its recomputation different graphs, and recomputation
    refuses saved tensors that differ from the forward's.

    With ``strategy: ffn_only``, the attention and feed-forward sub-blocks are
    compiled separately so ``torch.utils.checkpoint`` wraps only the compiled
    feed-forward sub-block and leaves flex attention outside checkpointing.
    """
    from klab.model.rope import RoPE

    for module in model.modules():
        if isinstance(module, RoPE):
            module.reserve(config.model.max_seq_len, device)
        if getattr(module, "implementation", None) == "flex":
            module.reserve_flex_mask(config.training.seq_len, device)
    if (
        model.mtp is not None
        and getattr(model.mtp.block.attention, "implementation", None) == "flex"
        and config.training.seq_len > 1
    ):
        model.mtp.block.attention.reserve_flex_mask(config.training.seq_len - 1, device)
    dynamic = config.runtime.compile_dynamic_shapes
    recomputation = config.runtime.memory.activation_checkpointing
    ffn_only = recomputation.enabled and recomputation.strategy == "ffn_only"
    compile_blocks = list(model.blocks)
    if model.mtp is not None:
        compile_blocks.append(model.mtp.block)
    for block in compile_blocks:
        if ffn_only:
            block._attention_subblock = torch.compile(
                block._attention_subblock, dynamic=dynamic, fullgraph=dynamic
            )
            block._ffn_subblock = torch.compile(
                block._ffn_subblock, dynamic=dynamic, fullgraph=dynamic
            )
        else:
            block.forward_with_aux = torch.compile(
                block.forward_with_aux, dynamic=dynamic, fullgraph=dynamic
            )


def cap_allocator(device: torch.device, spill_limits: SpillLimits | None) -> bool:
    """Make the caching allocator refuse growth past the spill guard's limit."""
    from klab.ultramem_v2 import record_device_memory_fraction

    api = getattr(torch, device.type, None)
    cap = getattr(api, "set_per_process_memory_fraction", None)
    if spill_limits is None or device.type not in {"cuda", "xpu"} or cap is None:
        return False
    cap(spill_limits.device_fraction, device)
    record_device_memory_fraction(
        device.type, device.index, spill_limits.device_fraction
    )
    return True


def _named_optimizer_state(
    model: DenseLM,
    optimizer: torch.optim.Optimizer,
    saved_state: dict[str, object],
    saved_parameter_names: dict[int, str] | list[list[str]],
) -> dict[str, object]:
    """Validate and remap saved slots by canonical parameter name before loading.

    ``Optimizer.load_state_dict`` otherwise binds state positionally.  Reordered
    registration is permissible under recorded runtime drift, but equal-shaped
    AdamW/Adafactor slots must never silently follow that positional order.
    """
    if not isinstance(saved_parameter_names, dict):
        raise TypeError("PyTorch optimizer parameter names must be an ID-to-name map")
    saved_names: dict[int, str] = {}
    for saved_id, name in saved_parameter_names.items():
        if isinstance(saved_id, bool) or not isinstance(saved_id, (int, str)):
            raise TypeError("saved optimizer parameter ID is invalid")
        try:
            normalized_id = int(saved_id)
        except ValueError as error:
            raise ValueError("saved optimizer parameter ID is invalid") from error
        if normalized_id in saved_names or not isinstance(name, str) or not name:
            raise ValueError("saved optimizer parameter names are invalid")
        saved_names[normalized_id] = name

    if len(set(saved_names.values())) != len(saved_names):
        raise ValueError("saved optimizer parameter names are not unique")
    saved_groups = saved_state.get("param_groups")
    saved_slots = saved_state.get("state")
    if not isinstance(saved_groups, list) or not isinstance(saved_slots, dict):
        raise TypeError("saved optimizer state is malformed")
    live_state = optimizer.state_dict()
    live_groups = live_state.get("param_groups")
    if not isinstance(live_groups, list) or len(saved_groups) != len(live_groups):
        raise ValueError("saved optimizer parameter group count differs")

    parameter_names = {
        id(parameter): name for name, parameter in model.named_parameters()
    }
    live_ids_to_names: dict[int, str] = {}
    live_names_to_ids: dict[str, int] = {}
    live_names_to_parameters: dict[str, torch.nn.Parameter] = {}
    for serialized_group, live_group in zip(
        live_groups, optimizer.param_groups, strict=True
    ):
        serialized_ids = serialized_group.get("params")
        parameters = live_group.get("params")
        if not isinstance(serialized_ids, list) or not isinstance(parameters, list):
            raise TypeError("live optimizer parameter group is malformed")
        if len(serialized_ids) != len(parameters):
            raise ValueError("live optimizer parameter group is inconsistent")
        for serialized_id, parameter in zip(serialized_ids, parameters, strict=True):
            name = parameter_names.get(id(parameter))
            if name is None:
                raise ValueError("optimizer includes an unnamed parameter")
            live_ids_to_names[int(serialized_id)] = name
            live_names_to_ids[name] = int(serialized_id)
            live_names_to_parameters[name] = parameter

    if set(saved_names.values()) != set(live_ids_to_names.values()):
        raise ValueError("saved optimizer parameter names differ from the live model")
    saved_ids_in_groups: set[int] = set()
    saved_group_names: list[set[str]] = []
    for group in saved_groups:
        if not isinstance(group, dict) or not isinstance(group.get("params"), list):
            raise TypeError("saved optimizer parameter group is malformed")
        group_ids = group["params"]
        if any(not isinstance(value, int) for value in group_ids):
            raise TypeError("saved optimizer parameter group IDs are invalid")
        if len(set(group_ids)) != len(group_ids):
            raise ValueError("saved optimizer parameter group repeats a parameter")
        saved_ids_in_groups.update(group_ids)
        try:
            saved_group_names.append({saved_names[value] for value in group_ids})
        except KeyError as error:
            raise ValueError("saved optimizer group lacks a parameter name") from error
    if saved_ids_in_groups != set(saved_names):
        raise ValueError("saved optimizer names and groups disagree")

    unused_live_groups = set(range(len(live_groups)))
    saved_to_live_group: list[int] = []
    for names in saved_group_names:
        matches = [
            index
            for index in unused_live_groups
            if {live_ids_to_names[int(value)] for value in live_groups[index]["params"]}
            == names
        ]
        if len(matches) != 1:
            raise ValueError("saved optimizer parameter group membership differs")
        match = matches[0]
        unused_live_groups.remove(match)
        saved_to_live_group.append(match)

    remapped_slots: dict[int, object] = {}
    for saved_id, slots in saved_slots.items():
        if not isinstance(saved_id, int) or saved_id not in saved_names:
            raise ValueError("saved optimizer state has an unknown parameter")
        if not isinstance(slots, dict):
            raise TypeError("saved optimizer parameter state is malformed")
        name = saved_names[saved_id]
        parameter = live_names_to_parameters[name]
        factor_shapes = {}
        if parameter.ndim >= 2:
            factor_shapes = {
                "row_var": (*parameter.shape[:-1], 1),
                "col_var": (*parameter.shape[:-2], 1, parameter.shape[-1]),
            }
        for slot_name, value in slots.items():
            if not isinstance(slot_name, str):
                raise TypeError("saved optimizer state key is invalid")
            if not isinstance(value, torch.Tensor) or value.ndim == 0:
                continue
            shape = tuple(value.shape)
            if shape == tuple(parameter.shape):
                continue
            if factor_shapes.get(slot_name) == shape:
                continue
            raise ValueError(
                f"optimizer state {slot_name!r} shape {shape} does not match {name!r}"
            )
        live_id = live_names_to_ids[name]
        remapped_slots[live_id] = slots

    remapped_groups: list[dict[str, object]] = []
    for live_group_index in range(len(live_groups)):
        saved_group_index = saved_to_live_group.index(live_group_index)
        remapped_group = dict(saved_groups[saved_group_index])
        remapped_group["params"] = list(live_groups[live_group_index]["params"])
        remapped_groups.append(remapped_group)
    result: dict[str, object] = {
        "state": remapped_slots,
        "param_groups": remapped_groups,
    }
    if "sparse_adagrad" in saved_state:
        result["sparse_adagrad"] = saved_state["sparse_adagrad"]
    return result


def state_dict_aliases(
    model: torch.nn.Module,
    *,
    ignore: frozenset[str] = frozenset(),
) -> dict[str, str]:
    """Each state-dict name that shares storage with an earlier one, mapped to it."""
    aliases: dict[str, str] = {}
    seen: dict[tuple[int, int, tuple[int, ...], torch.dtype], str] = {}
    for name, tensor in model.state_dict().items():
        if name in ignore:
            continue
        key = (
            tensor.data_ptr(),
            tensor.storage_offset(),
            tuple(tensor.shape),
            tensor.dtype,
        )
        if key in seen:
            aliases[name] = seen[key]
        else:
            seen[key] = name
    return aliases


def _export_host_array(
    tensor: torch.Tensor, *, copy: bool = False
) -> np.ndarray | torch.Tensor:
    """Return a contiguous CPU NumPy array, or CPU tensor for bfloat16."""
    host = (
        tensor.detach().to("cpu", copy=True).contiguous()
        if copy
        else tensor.detach().cpu().contiguous()
    )
    return host if host.dtype == torch.bfloat16 else host.numpy()


class _PyTorchWeights(WeightSource):
    def __init__(self, model: DenseLM) -> None:
        self._model = model
        sparse_trainable = {
            id(pool.values): pool.sparse_trainable
            for _, pool in sparse_row_adagrad_pools(model)
        }
        sparse_trainable.update(
            {
                id(table.weight): table.sparse_trainable
                for _, table in sparse_device_engram_tables(model)
            }
        )
        self._trainable = {
            name: sparse_trainable.get(id(parameter), parameter.requires_grad)
            for name, parameter in model.named_parameters(remove_duplicate=False)
        }
        aliases = state_dict_aliases(model)
        self._aliases = aliases

    @property
    def aliases(self) -> Mapping[str, str]:
        return self._aliases

    def tensors(self) -> Iterator[CanonicalTensor]:
        for name, tensor in self._model.state_dict().items():
            if name in self._aliases:
                continue
            yield CanonicalTensor(
                name, _export_host_array(tensor), self._trainable.get(name, False)
            )

    def detached(self) -> WeightSource:
        """Copy every tensor to host memory now, so training can continue."""
        return _DetachedWeights(
            self._aliases,
            [
                CanonicalTensor(
                    name,
                    _export_host_array(tensor, copy=True),
                    self._trainable.get(name, False),
                )
                for name, tensor in self._model.state_dict().items()
                if name not in self._aliases
            ],
        )


class _Int8Weights(WeightSource):
    def __init__(self, model: DenseLM, state: Int8ProjectionState) -> None:
        self.model = model
        self.state = state
        self._aliases = state_dict_aliases(model, ignore=frozenset(state.entries))

    @property
    def aliases(self) -> Mapping[str, str]:
        return self._aliases

    def tensors(self) -> Iterator[CanonicalTensor]:
        for name, tensor, trainable in self.state.checkpoint_tensors(self.model):
            if name not in self._aliases:
                yield CanonicalTensor(name, _export_host_array(tensor), trainable)


class _DetachedWeights(WeightSource):
    """A host-memory copy of the weights, independent of the live model."""

    def __init__(
        self, aliases: Mapping[str, str], tensors: list[CanonicalTensor]
    ) -> None:
        self._aliases = aliases
        self._tensors = tensors

    @property
    def aliases(self) -> Mapping[str, str]:
        return self._aliases

    def detached(self) -> WeightSource:
        """Already a host copy, which the trainer snapshots without a second one."""
        return self

    def tensors(self) -> Iterator[CanonicalTensor]:
        # Release each copy once it is written.
        while self._tensors:
            yield self._tensors.pop(0)


def output_projection_cross_entropy(
    hidden: torch.Tensor, targets: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    """Project in BF16 and accumulate cross-entropy in FP32, as in training."""
    with torch.autocast(device_type=hidden.device.type, dtype=torch.bfloat16):
        logits = functional.linear(hidden, weight)
    return functional.cross_entropy(
        logits.float().flatten(0, 1),
        targets.flatten(),
        ignore_index=-100,
        reduction="sum",
    )


def evaluate_batches(
    config: RunConfig,
    device: torch.device,
    model: DenseLM,
    batches: Iterable[Microbatch],
    positions: PositionLoss | None = None,
    observer: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    *,
    objective: TrainingObjective | None = None,
    frozen: Frozen | None = None,
    prefetch_bundles: Sequence[dict[str, PortPrefetchBundle]] | None = None,
) -> EvaluationResult:
    """Held-out loss of ``model`` over ``batches``, leaving its mode as it was.

    Every rank of a sharded run calls this with the same batches: each forward
    is a collective.
    """
    was_training = model.training
    total_loss, total_targets, count = 0.0, 0, 0
    batch_list = list(batches)
    tiered_store = tiered_nvme_store_of(model)
    prefetcher = (
        EngramLookaheadPrefetcher(
            model,
            tiered_store,
            [b.inputs for b in batch_list],
            pin_memory=(device.type in {"cuda", "xpu"}),
            lookahead=config.model.memory_prefetch_lookahead,
            max_workers=config.model.memory_prefetch_workers,
        )
        if prefetch_bundles is None and tiered_store is not None and batch_list
        else None
    )
    try:
        model.eval()
        with torch.no_grad(), precision_context(config, device):
            for batch_idx, batch in enumerate(batch_list):
                bundle = (
                    prefetch_bundles[batch_idx]
                    if prefetch_bundles is not None
                    else (prefetcher.get(batch_idx) if prefetcher is not None else None)
                )
                x = torch.from_numpy(batch.inputs).to(device)
                y = torch.from_numpy(batch.targets).to(device)
                addresses = (
                    None
                    if batch.byte_addresses is None
                    else torch.from_numpy(batch.byte_addresses).to(device)
                )
                if observer is not None and (
                    objective is not None
                    or config.runtime.output_head_chunk_tokens is not None
                    or batch.decision_targets is not None
                ):
                    raise ValueError(
                        "evaluation.gradient_bottleneck needs the full logits: "
                        "unset runtime.output_head_chunk_tokens, decision_kl, and "
                        "the custom training objective"
                    )
                targets_in_batch = int(np.count_nonzero(batch.targets != -100))
                if objective is not None:
                    if positions is not None:
                        positions.unavailable = (
                            "the training objective scores whole batches, "
                            "not single targets"
                        )
                    with (
                        engram_prefetch_context(bundle)
                        if bundle is not None
                        else nullcontext()
                    ):
                        total_loss += float(
                            objective.evaluation_loss(
                                model,
                                ObjectiveBatch(x, y, targets_in_batch, x.shape[0]),
                                frozen,
                            )
                        )
                    total_targets += targets_in_batch
                    count += 1
                    continue
                role_ids = (
                    None
                    if batch.role_ids is None
                    else torch.from_numpy(batch.role_ids).to(device)
                )
                position_mask, _ = microbatch_position_mask(
                    batch, device, targets_in_batch
                )
                with (
                    engram_prefetch_context(bundle)
                    if bundle is not None
                    else nullcontext()
                ):
                    if batch.decision_targets is not None:
                        if model.pointer_head is not None:
                            raise ValueError(
                                "model.pointer_head cannot be combined with decision_targets"
                            )
                        assert batch.decision_option_tokens is not None
                        hidden, _ = model.forward_with_aux(
                            x,
                            byte_addresses=addresses,
                            return_hidden=True,
                            position_mask=position_mask,
                            role_ids=role_ids,
                        )
                        loss = decision_readout_loss(
                            hidden,
                            y,
                            model.output.weight,
                            batch.decision_option_tokens,
                            batch.decision_targets,
                            lambda: precision_context(config, device),
                            brier_weight=0.0,
                            weighted=False,
                            per_position=positions is not None,
                        )
                    elif config.runtime.output_head_chunk_tokens is not None:
                        hidden, _ = model.forward_with_aux(
                            x,
                            byte_addresses=addresses,
                            return_hidden=True,
                            position_mask=position_mask,
                            role_ids=role_ids,
                        )
                        if (
                            model.pointer_head is not None
                            and model._last_pointer_context is not None
                        ):
                            from klab.engines.output_head import (
                                chunked_output_head_pointer_cross_entropy,
                                chunked_output_head_pointer_token_losses,
                            )

                            raw_h, ptr_ids = model._last_pointer_context
                            model._last_pointer_context = None
                            if positions is None:
                                loss, _ = chunked_output_head_pointer_cross_entropy(
                                    hidden,
                                    y,
                                    model.output.weight,
                                    model.pointer_head,
                                    raw_h,
                                    ptr_ids,
                                    config.runtime.output_head_chunk_tokens,
                                    lambda: precision_context(config, device),
                                )
                            else:
                                loss = chunked_output_head_pointer_token_losses(
                                    hidden,
                                    y,
                                    model.output.weight,
                                    model.pointer_head,
                                    raw_h,
                                    ptr_ids,
                                    config.runtime.output_head_chunk_tokens,
                                    lambda: precision_context(config, device),
                                )
                        else:
                            head = (
                                chunked_output_head_cross_entropy
                                if positions is None
                                else chunked_output_head_token_losses
                            )
                            loss = head(
                                hidden,
                                y,
                                model.output.weight,
                                config.runtime.output_head_chunk_tokens,
                                lambda: precision_context(config, device),
                            )
                    else:
                        logits = model.forward_with_aux(
                            x,
                            byte_addresses=addresses,
                            position_mask=position_mask,
                            role_ids=role_ids,
                        )[0]
                        if observer is not None:
                            observer(logits, y)
                        eval_loss_fn = (
                            functional.nll_loss
                            if model.pointer_head is not None
                            else functional.cross_entropy
                        )
                        loss = eval_loss_fn(
                            logits.float().flatten(0, 1),
                            y.flatten(),
                            ignore_index=-100,
                            reduction="sum" if positions is None else "none",
                        )
                if positions is not None:
                    positions.add(loss.view_as(y), y)
                    loss = loss.sum()
                total_loss += float(loss)
                total_targets += targets_in_batch
                count += 1
    finally:
        if prefetcher is not None:
            prefetcher.close()
        model.train(was_training)
    return EvaluationResult(total_loss, total_targets, count)


class PyTorchEngine:
    """The former trainer compute path, without lifecycle or checkpoint ownership."""

    def __init__(self) -> None:
        self.config: RunConfig | None = None
        self.runtime = None
        self.device: torch.device | None = None
        self.model: DenseLM | None = None
        self.optimizer: torch.optim.Optimizer | None = None
        self.scaler: torch.amp.GradScaler | None = None
        self.monitor: MemoryMonitor | None = None
        self.offload: ActivationOffload | None = None
        self.state_offload: OptimizerStateOffload | None = None
        self._allocator_cap: SpillLimits | None = None
        self.objective: TrainingObjective | None = None
        self.frozen = Frozen()
        self.objective_identity: dict[str, object] | None = None
        self._last_gradient_parameter_names: tuple[str, ...] = ()
        self._last_update_parameter_names: tuple[str, ...] = ()
        self._replicas: ReplicaPool | None = None
        self._shard: ShardGroup | None = None
        self.gradient_buffers: Bf16GradientBuffers | None = None
        self.int8: Int8ProjectionState | None = None

    def validate(
        self, config: RunConfig, *, authorization: RuntimeAuthorization | None = None
    ):
        if config.runtime.int8_training is not None:
            # Public Python callers can pass an unchecked model_copy.
            RunConfig.model_validate(config.model_dump())
        self.runtime = validate_runtime(config, authorization=authorization)
        self.authorization = authorization
        return self.runtime

    def initialize(
        self,
        config: RunConfig,
        initial_weights: Mapping[str, object] | None = None,
    ) -> None:
        require_authorization(config, getattr(self, "authorization", None))
        runtime = self.runtime if self.runtime is not None else self.validate(config)
        device = torch_device_for(runtime.backend, config.runtime.device_index)
        with pilot_phase("model_initialization"):
            world_size = (
                1 + len(config.runtime.secondary_device_indices)
                if config.runtime.parallel.sharded
                else 1
            )
            with (
                ultramem_shard_context(0, world_size),
                engram_runtime_context(
                    sparse_row_adagrad=config.uses_sparse_engram,
                    lr_multiplier=config.effective_memory_table_lr_multiplier,
                    weight_decay=config.effective_memory_table_weight_decay,
                ),
            ):
                model = DenseLM(config.model, config.attention).to(device)
            if config.runtime.master_weight_dtype == "bf16_sr":
                cast_parameters_bf16(model)
        self.int8 = None
        if int8 := config.runtime.int8_training:
            self.int8 = Int8ProjectionState(
                model,
                Int8Layout(int8.storage, int8.group_size),
                initial_weights,  # type: ignore[arg-type]
            )
        elif initial_weights is not None:
            model.load_state_dict(initial_weights)  # type: ignore[arg-type]
        trainable_parameters = apply_trainable_parameter_filter(model, config)
        apply_recomputation_strategy(model, config)
        self._compiled_output_head_loss = compile_training_kernels(
            model, config, device
        )
        if self._shard is not None:
            self._shard.close()
            self._shard = None
        if self._replicas is not None:
            self._replicas.close()
            self._replicas = None
        with pilot_phase("optimizer_initialization"):
            if config.runtime.parallel.sharded:
                # The group shards the model, so it also builds the optimizer.
                self._shard = ShardGroup(
                    config,
                    runtime.backend,
                    model,
                    device,
                    self._compiled_output_head_loss,
                    initial_weights=initial_weights,
                )
                model, optimizer = self._shard.model, self._shard.optimizer
            else:
                optimizer = build_optimizer(model, config)
        if self._shard is None:
            selected_ids = {id(parameter) for _, parameter in trainable_parameters}
            optimizer_ids = {
                id(parameter)
                for group in optimizer.param_groups
                for parameter in group["params"]
            }
            if optimizer_ids != selected_ids:
                raise RuntimeError(
                    "optimizer parameters differ from the explicit trainable inventory"
                )
        if self.int8 is not None:
            self.int8.park()
        self.state_offload = (
            OptimizerStateOffload(optimizer, device)
            if config.optimizer.state_offload
            else None
        )
        self.gradient_buffers = (
            Bf16GradientBuffers(
                (parameter for _, parameter in trainable_parameters), config.seed
            )
            if config.runtime.gradient_dtype == "bf16"
            else None
        )
        self.config, self.runtime, self.device = config, runtime, device
        self.model, self.optimizer = model, optimizer
        self._initialize_objective(config, device, runtime.backend)
        self._last_gradient_parameter_names = ()
        self._last_update_parameter_names = ()
        self.scaler = make_grad_scaler(config, device)
        self.monitor = MemoryMonitor(
            device, runtime_info=runtime, spill_limits=SpillLimits.from_config(config)
        )
        self._allocator_cap = None
        if self.monitor.spill_limits is not None:
            # A spilling update slows inside one forward; check between blocks.
            model.before_block = self.monitor.check_spill
            if cap_allocator(device, self.monitor.spill_limits):
                self._allocator_cap = self.monitor.spill_limits
        self.offload = (
            ActivationOffload(device, model)
            if config.runtime.memory.activation_offload.enabled
            else None
        )
        if (
            config.runtime.secondary_device_indices
            and not config.runtime.parallel.sharded
        ):
            self._replicas = ReplicaPool(
                config,
                runtime.backend,
                model,
                [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ],
            )

    def _initialize_objective(
        self, config: RunConfig, device: torch.device, backend: str
    ) -> None:
        """Build the run's objective and load the frozen models it compares against.

        Plain next-token training keeps the engine's own loss path, so
        ``self.objective`` stays ``None`` for it.
        """
        from klab.objectives import DEFAULT_KIND, build, objective

        self.objective = None
        self.frozen = Frozen()
        self.objective_identity = None
        settings = config.training.objective
        registered = objective(settings.kind)
        if registered.kind == DEFAULT_KIND:
            return
        identity: dict[str, object] = {
            "kind": registered.kind,
            "source": registered.source,
            "params": dict(settings.params),
        }
        # Constructing a model draws from the RNG; the run's own stream must
        # not depend on whether an objective loads one.
        rng = _rng_state(device, backend)
        try:
            frozen: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {}
            for role, path in (
                (
                    "teacher",
                    settings.teacher_checkpoint if registered.teacher else None,
                ),
                (
                    "reference",
                    config.training.parent_checkpoint if registered.reference else None,
                ),
            ):
                if path is None:
                    continue
                module, identity[role] = load_frozen_model(
                    path, config, device, role=role
                )

                def run(
                    ids: torch.Tensor, module: torch.nn.Module = module
                ) -> torch.Tensor:
                    with torch.no_grad(), precision_context(config, device):
                        return module(ids)

                frozen[role] = run
        finally:
            _restore_rng(rng, device)
        self.frozen = Frozen(**frozen)
        self.objective = build(registered.kind, settings.params)
        self.objective_identity = identity

    def _ready(
        self,
    ) -> tuple[RunConfig, torch.device, DenseLM, torch.optim.Optimizer, MemoryMonitor]:
        if (
            self.config is None
            or self.device is None
            or self.model is None
            or self.optimizer is None
            or self.monitor is None
        ):
            raise RuntimeError("PyTorchEngine is not initialized")
        return self.config, self.device, self.model, self.optimizer, self.monitor

    def train_update(
        self, microbatches: list[Microbatch], update_index: int, valid_targets: int
    ) -> UpdateResult:
        # Strict dynamic compilation must never turn cache exhaustion or a
        # compiler failure into an apparently successful eager training run.
        strict_compile = (
            self.config is not None and self.config.runtime.compile_dynamic_shapes
        )
        with (
            _translate_allocation_failures(self._allocator_cap),
            torch._dynamo.config.patch(
                suppress_errors=False, fail_on_recompile_limit_hit=True
            )
            if strict_compile
            else nullcontext(),
        ):
            if self.int8 is None:
                return self._train_update(microbatches, update_index, valid_targets)
            # Time the dequantization and lifecycle, rather than hiding them in
            # setup. The CUDA/XPU boundary syncs belong to the elapsed window.
            _, device, _, _, _ = self._ready()
            synchronize(device)
            started = time.perf_counter()
            with self.int8.materialized():
                result = self._train_update(microbatches, update_index, valid_targets)
            synchronize(device)
            elapsed = time.perf_counter() - started
            return replace(
                result,
                elapsed_seconds=elapsed,
                metrics={
                    **result.metrics,
                    "performance/step_seconds": elapsed,
                    "performance/tokens_per_second": valid_targets / max(elapsed, 1e-9),
                },
            )

    def _train_update(
        self, microbatches: list[Microbatch], update_index: int, valid_targets: int
    ) -> UpdateResult:
        config, device, model, optimizer, monitor = self._ready()
        head_chunk = config.runtime.output_head_chunk_tokens
        chunk_counts = [
            int(np.count_nonzero(batch.targets != -100)) for batch in microbatches
        ]
        observed_targets = sum(chunk_counts)
        if observed_targets <= 0:
            raise ValueError("update needs at least one supervised target")
        if valid_targets != observed_targets:
            raise ValueError(
                "update valid-target count differs from the supplied microbatches"
            )
        window_rng = _rng_state(device, config.runtime.backend) if self.scaler else None
        prior_lrs = [group["lr"] for group in optimizer.param_groups]
        lr = learning_rate_for_step(
            update_index,
            config.training.max_steps,
            config.optimizer.warmup_steps,
            config.optimizer.peak,
            config.optimizer.floor,
            stable_steps=config.training.stable_steps,
            decay_steps=(
                config.optimizer.decay_steps
                if isinstance(config.optimizer, (AdamWConfig, MuonAdamWConfig))
                else None
            ),
            lr_schedule=config.optimizer.lr_schedule,
            wsd_decay_steps=(
                config.optimizer.wsd_decay_steps
                if isinstance(config.optimizer, (AdamWConfig, MuonAdamWConfig))
                else None
            ),
        )
        synchronize(device)
        started = time.perf_counter()
        monitor.begin_update()
        if self.offload is not None and not self.offload.reset():
            raise RuntimeError("previous update retained offloaded activation storage")
        optimizer.zero_grad(set_to_none=True)
        zero_sparse_row_adagrad(model)
        if self.gradient_buffers is not None:
            self.gradient_buffers.begin_update(update_index)
        language_sum = torch.zeros((), device=device)
        aux_sum = torch.zeros((), device=device)
        diagnostic_sums: dict[str, torch.Tensor] = {}
        diagnostic_weights: dict[str, int] = {}
        losses_finite = torch.ones((), device=device, dtype=torch.bool)
        recomputed = 0.0
        executed_microbatches = 0
        pilot_progress = current_pilot_progress()
        # Sparse Engram records gradients through activation leaves, not
        # model parameters. Restricting backward to parameters prunes both
        # the device bridge and the tiered-store lookup autograd path.
        tiered_store = tiered_nvme_store_of(model)
        sparse_engram_backward = config.uses_sparse_engram and (
            (tiered_store is not None and tiered_store.sparse_trainable)
            or any(
                table.sparse_trainable and table.lr_multiplier > 0.0
                for _, table in sparse_device_engram_tables(model)
            )
        )
        active_pairs = [
            (batch, chunk_valid)
            for batch, chunk_valid in zip(microbatches, chunk_counts, strict=True)
            if chunk_valid or batch.position_mask is not None
        ]
        devices_used = 1
        replica_timings: dict[str, float] = {}
        objective_sums: dict[str, torch.Tensor | float] = {}
        update_rows = sum(batch.inputs.shape[0] for batch, _ in active_pairs)
        sharded_norm = 0.0
        if self._shard is not None:
            devices_used = min(len(active_pairs), self._shard.world_size)
            merged, replica_timings = self._shard.update(
                active_pairs,
                valid_targets,
                lr,
                microbatches,
                update_index=update_index,
            )
            language_sum = merged["language_sum"]
            aux_sum = merged["aux_sum"]
            losses_finite = merged["losses_finite"]
            recomputed = merged["recomputed"]
            executed_microbatches = merged["executed_microbatches"]
            diagnostic_sums = merged["diagnostic_sums"]
            diagnostic_weights = merged["diagnostic_weights"]
            sharded_norm = merged["grad_norm"]
            gradient_names = merged["gradient_names"]
        elif (
            self._replicas is not None
            and len(microbatches) >= 2
            and len(active_pairs) >= 2
            and self.scaler is None
            and self.offload is None
        ):
            devices_used = min(len(active_pairs), 1 + len(self._replicas))
            trainable_inputs = (
                None
                if sparse_engram_backward
                else [
                    parameter
                    for parameter in model.parameters()
                    if parameter.requires_grad
                ]
            )

            def _run_primary_slice(
                primary_pairs: list[tuple[Microbatch, int]],
            ) -> dict[str, Any]:
                p_lang = torch.zeros((), device=device)
                p_aux = torch.zeros((), device=device)
                p_diag: dict[str, torch.Tensor] = {}
                p_weights: dict[str, int] = {}
                p_finite = torch.ones((), device=device, dtype=torch.bool)
                p_recomp = 0.0
                p_exec = 0
                for batch, chunk_valid in primary_pairs:
                    p_exec += 1
                    x, y = (
                        torch.from_numpy(batch.inputs).to(device),
                        torch.from_numpy(batch.targets).to(device),
                    )
                    addresses = (
                        None
                        if batch.byte_addresses is None
                        else torch.from_numpy(batch.byte_addresses).to(device)
                    )
                    role_ids = (
                        None
                        if batch.role_ids is None
                        else torch.from_numpy(batch.role_ids).to(device)
                    )
                    routing_scores = (
                        None
                        if batch.routing_scores is None
                        else torch.from_numpy(batch.routing_scores).to(device)
                    )
                    position_mask, position_count = microbatch_position_mask(
                        batch, device, chunk_valid
                    )
                    valid_target_mask = y != -100
                    with precision_context(config, device):
                        logits, auxiliary = model.forward_with_aux(
                            x,
                            byte_addresses=addresses,
                            valid_target_mask=valid_target_mask,
                            activation_checkpointing=config.runtime.memory.activation_checkpointing.enabled,
                            diagnostics=config.logging.architecture_diagnostics,
                            return_hidden=config.runtime.compile_output_head_loss
                            or head_chunk is not None
                            or batch.decision_targets is not None,
                            position_mask=position_mask,
                            role_ids=role_ids,
                            routing_scores=routing_scores,
                            gradient_routing=config.training.gradient_routing,
                        )
                    diagnostics = architecture_metrics(
                        model,
                        engram_stream_diagnostics=config.logging.engram_stream_diagnostics,
                    )
                    monitor.sample("forward")
                    if batch.decision_targets is not None:
                        assert batch.decision_option_tokens is not None
                        ce_sum = decision_readout_loss(
                            logits,
                            y,
                            model.output.weight,
                            batch.decision_option_tokens,
                            batch.decision_targets,
                            lambda: precision_context(config, device),
                            brier_weight=config.training.decision_brier_weight,
                            label_smoothing=config.training.decision_label_smoothing,
                            weighted=True,
                        )
                    elif (
                        model.pointer_head is not None
                        and model._last_pointer_context is not None
                    ):
                        from klab.engines.output_head import (
                            chunked_output_head_pointer_cross_entropy,
                        )

                        raw_h, ptr_ids = model._last_pointer_context
                        model._last_pointer_context = None
                        ce_sum, ptr_diag = chunked_output_head_pointer_cross_entropy(
                            logits,
                            y,
                            model.output.weight,
                            model.pointer_head,
                            raw_h,
                            ptr_ids,
                            head_chunk or 2048,
                            lambda: precision_context(config, device),
                        )
                        diagnostics = {**diagnostics, **ptr_diag}
                    elif config.runtime.compile_output_head_loss:
                        ce_sum = self._compiled_output_head_loss(
                            logits, y, model.output.weight
                        )
                    elif head_chunk is not None:
                        ce_sum = chunked_output_head_cross_entropy(
                            logits,
                            y,
                            model.output.weight,
                            head_chunk,
                            lambda: precision_context(config, device),
                        )
                    elif model.pointer_head is not None:
                        ce_sum = functional.nll_loss(
                            logits.float().flatten(0, 1),
                            y.flatten(),
                            ignore_index=-100,
                            reduction="sum",
                        )
                    else:
                        ce_sum = functional.cross_entropy(
                            logits.float().flatten(0, 1),
                            y.flatten(),
                            ignore_index=-100,
                            reduction="sum",
                        )
                    auxiliary = auxiliary.float()
                    if model.mtp is not None and model._last_trunk_hidden is not None:
                        from klab.model.mtp import compute_mtp_auxiliary_loss

                        trunk_hidden = model._last_trunk_hidden
                        model._last_trunk_hidden = None
                        mtp_aux, mtp_diag = compute_mtp_auxiliary_loss(
                            model,
                            trunk_hidden,
                            x,
                            y,
                            head_chunk=head_chunk,
                            precision_context_fn=lambda: precision_context(
                                config, device
                            ),
                            activation_checkpointing=config.runtime.memory.activation_checkpointing.enabled,
                            strategy=config.runtime.memory.activation_checkpointing.strategy,
                            diagnostics=config.logging.architecture_diagnostics,
                        )
                        auxiliary = auxiliary + mtp_aux
                        diagnostics = {**diagnostics, **mtp_diag}
                    p_finite = (
                        p_finite & torch.isfinite(ce_sum) & torch.isfinite(auxiliary)
                    )
                    backward_loss = (ce_sum + auxiliary * chunk_valid) / valid_targets
                    torch.autograd.backward(backward_loss, inputs=trainable_inputs)
                    monitor.sample("backward")
                    p_recomp += model.recomputed_block_call_ratio
                    p_lang = p_lang + ce_sum.detach()
                    p_aux = p_aux + auxiliary.detach() * chunk_valid
                    accumulate_microbatch_diagnostics(
                        p_diag,
                        p_weights,
                        diagnostics,
                        batch,
                        chunk_valid,
                        position_count,
                    )
                return {
                    "language_sum": p_lang,
                    "aux_sum": p_aux,
                    "losses_finite": p_finite,
                    "recomputed": p_recomp,
                    "executed_microbatches": p_exec,
                    "diagnostic_sums": p_diag,
                    "diagnostic_weights": p_weights,
                }

            primary_totals, replica_outs, replica_timings = self._replicas.dispatch(
                active_pairs=active_pairs,
                valid_targets=valid_targets,
                primary_fn=_run_primary_slice,
                primary_device=device,
            )
            merged = merge_replica_outputs(
                primary_totals, replica_outs, device, microbatches
            )
            language_sum = merged["language_sum"]
            aux_sum = merged["aux_sum"]
            losses_finite = merged["losses_finite"]
            recomputed = merged["recomputed"]
            executed_microbatches = merged["executed_microbatches"]
            diagnostic_sums = merged["diagnostic_sums"]
            diagnostic_weights = merged["diagnostic_weights"]
            if pilot_progress is not None:
                pilot_progress.emit(
                    "progress",
                    "optimizer_update",
                    current_step=update_index,
                    counter="items",
                    value=executed_microbatches,
                    total=len(microbatches),
                    subject=f"update_{update_index}_backward_dispatches",
                )
        else:
            serial_batches = [
                (batch, chunk_valid)
                for batch, chunk_valid in zip(microbatches, chunk_counts, strict=True)
                if chunk_valid or batch.position_mask is not None
            ]
            prefetcher = (
                EngramLookaheadPrefetcher(
                    model,
                    tiered_store,
                    [b.inputs for b, _ in serial_batches],
                    pin_memory=(device.type in {"cuda", "xpu"}),
                    lookahead=config.model.memory_prefetch_lookahead,
                    max_workers=config.model.memory_prefetch_workers,
                    target_device=device,
                )
                if tiered_store is not None and serial_batches
                else None
            )
            try:
                for mb_idx, (batch, chunk_valid) in enumerate(serial_batches):
                    bundle = prefetcher.get(mb_idx) if prefetcher is not None else None
                    executed_microbatches += 1
                    x, y = (
                        torch.from_numpy(batch.inputs).to(device),
                        torch.from_numpy(batch.targets).to(device),
                    )
                    addresses = (
                        None
                        if batch.byte_addresses is None
                        else torch.from_numpy(batch.byte_addresses).to(device)
                    )
                    role_ids = (
                        None
                        if batch.role_ids is None
                        else torch.from_numpy(batch.role_ids).to(device)
                    )
                    routing_scores = (
                        None
                        if batch.routing_scores is None
                        else torch.from_numpy(batch.routing_scores).to(device)
                    )
                    position_mask, position_count = microbatch_position_mask(
                        batch, device, chunk_valid
                    )
                    valid_target_mask = y != -100
                    if self.objective is not None:
                        # The objective owns the forward: it may reshape the batch
                        # or compare against a frozen model.
                        auxiliary_terms: list[torch.Tensor] = []

                        def objective_forward(
                            ids: torch.Tensor,
                            targets: torch.Tensor = y,
                            terms: list[torch.Tensor] = auxiliary_terms,
                            current_bundle: Any = bundle,
                        ) -> torch.Tensor:
                            with (
                                engram_prefetch_context(current_bundle)
                                if current_bundle is not None
                                else nullcontext(),
                                self.offload.hooks()
                                if self.offload is not None
                                else nullcontext(),
                                precision_context(config, device),
                            ):
                                output, term = model.forward_with_aux(
                                    ids,
                                    valid_target_mask=(targets != -100).view(ids.shape)
                                    if targets.numel() == ids.numel()
                                    else None,
                                    activation_checkpointing=config.runtime.memory.activation_checkpointing.enabled,
                                    diagnostics=config.logging.architecture_diagnostics,
                                )
                            terms.append(term.float())
                            return output

                        objective_loss = self.objective.loss(
                            objective_forward,
                            ObjectiveBatch(x, y, valid_targets, update_rows),
                            self.frozen,
                        )
                        if not auxiliary_terms:
                            raise RuntimeError(
                                "training objective never ran the model being trained"
                            )
                        ce_sum = objective_loss.total.float()
                        auxiliary = torch.stack(auxiliary_terms).sum()
                        for name, value in objective_loss.metrics.items():
                            objective_sums[name] = (
                                objective_sums.get(name, 0.0)
                                + value.detach().float() * chunk_valid
                            )
                        diagnostics = architecture_metrics(
                            model,
                            engram_stream_diagnostics=config.logging.engram_stream_diagnostics,
                        )
                        monitor.sample("forward")
                    else:
                        with (
                            engram_prefetch_context(bundle)
                            if bundle is not None
                            else nullcontext(),
                            self.offload.hooks()
                            if self.offload is not None
                            else nullcontext(),
                            precision_context(config, device),
                        ):
                            logits, auxiliary = model.forward_with_aux(
                                x,
                                byte_addresses=addresses,
                                valid_target_mask=valid_target_mask,
                                activation_checkpointing=config.runtime.memory.activation_checkpointing.enabled,
                                diagnostics=config.logging.architecture_diagnostics,
                                return_hidden=config.runtime.compile_output_head_loss
                                or head_chunk is not None
                                or batch.decision_targets is not None,
                                position_mask=position_mask,
                                role_ids=role_ids,
                                routing_scores=routing_scores,
                                gradient_routing=config.training.gradient_routing,
                            )
                        diagnostics = architecture_metrics(
                            model,
                            engram_stream_diagnostics=config.logging.engram_stream_diagnostics,
                        )
                        monitor.sample("forward")
                        if batch.decision_targets is not None:
                            assert batch.decision_option_tokens is not None
                            ce_sum = decision_readout_loss(
                                logits,
                                y,
                                model.output.weight,
                                batch.decision_option_tokens,
                                batch.decision_targets,
                                lambda: precision_context(config, device),
                                brier_weight=config.training.decision_brier_weight,
                                label_smoothing=config.training.decision_label_smoothing,
                                weighted=True,
                            )
                        elif batch.loss_weights is not None:
                            from klab.engines.output_head import (
                                chunked_output_head_weighted_cross_entropy,
                                weighted_cross_entropy_from_logits,
                            )

                            ref_losses = torch.from_numpy(batch.loss_weights).to(device)
                            kf = (
                                batch.rho1_keep_fraction
                                if batch.rho1_keep_fraction is not None
                                else 0.70
                            )
                            mw = (
                                batch.rho1_min_weight
                                if batch.rho1_min_weight is not None
                                else 0.15
                            )
                            ptr_ctx = None
                            if (
                                model.pointer_head is not None
                                and model._last_pointer_context is not None
                            ):
                                raw_h, ptr_ids = model._last_pointer_context
                                model._last_pointer_context = None
                                ptr_ctx = (model.pointer_head, raw_h, ptr_ids)
                            if head_chunk is not None or ptr_ctx is not None:
                                ce_sum, rho1_diag = (
                                    chunked_output_head_weighted_cross_entropy(
                                        logits,
                                        y,
                                        model.output.weight,
                                        ref_losses,
                                        head_chunk or 2048,
                                        lambda: precision_context(config, device),
                                        keep_fraction=kf,
                                        min_weight=mw,
                                        pointer_context=ptr_ctx,
                                    )
                                )
                            elif config.runtime.compile_output_head_loss:
                                with torch.autocast(
                                    device_type=device.type, dtype=torch.bfloat16
                                ):
                                    projected = functional.linear(
                                        logits, model.output.weight
                                    )
                                ce_sum, rho1_diag = weighted_cross_entropy_from_logits(
                                    projected,
                                    y,
                                    ref_losses,
                                    keep_fraction=kf,
                                    min_weight=mw,
                                )
                            else:
                                ce_sum, rho1_diag = weighted_cross_entropy_from_logits(
                                    logits,
                                    y,
                                    ref_losses,
                                    keep_fraction=kf,
                                    min_weight=mw,
                                    log_probabilities=model.pointer_head is not None,
                                )
                            diagnostics = {**diagnostics, **rho1_diag}
                        elif (
                            model.pointer_head is not None
                            and model._last_pointer_context is not None
                        ):
                            from klab.engines.output_head import (
                                chunked_output_head_pointer_cross_entropy,
                            )

                            raw_h, ptr_ids = model._last_pointer_context
                            model._last_pointer_context = None
                            ce_sum, ptr_diag = (
                                chunked_output_head_pointer_cross_entropy(
                                    logits,
                                    y,
                                    model.output.weight,
                                    model.pointer_head,
                                    raw_h,
                                    ptr_ids,
                                    head_chunk or 2048,
                                    lambda: precision_context(config, device),
                                )
                            )
                            diagnostics = {**diagnostics, **ptr_diag}
                        elif config.runtime.compile_output_head_loss:
                            ce_sum = self._compiled_output_head_loss(
                                logits, y, model.output.weight
                            )
                        elif head_chunk is not None:
                            ce_sum = chunked_output_head_cross_entropy(
                                logits,
                                y,
                                model.output.weight,
                                head_chunk,
                                lambda: precision_context(config, device),
                            )
                        elif model.pointer_head is not None:
                            ce_sum = functional.nll_loss(
                                logits.float().flatten(0, 1),
                                y.flatten(),
                                ignore_index=-100,
                                reduction="sum",
                            )
                        else:
                            ce_sum = functional.cross_entropy(
                                logits.float().flatten(0, 1),
                                y.flatten(),
                                ignore_index=-100,
                                reduction="sum",
                            )
                    auxiliary = auxiliary.float()
                    if (
                        self.objective is None
                        and model.mtp is not None
                        and model._last_trunk_hidden is not None
                    ):
                        from klab.model.mtp import compute_mtp_auxiliary_loss

                        trunk_hidden = model._last_trunk_hidden
                        model._last_trunk_hidden = None
                        mtp_aux, mtp_diag = compute_mtp_auxiliary_loss(
                            model,
                            trunk_hidden,
                            x,
                            y,
                            head_chunk=head_chunk,
                            precision_context_fn=lambda: precision_context(
                                config, device
                            ),
                            activation_checkpointing=config.runtime.memory.activation_checkpointing.enabled,
                            strategy=config.runtime.memory.activation_checkpointing.strategy,
                            diagnostics=config.logging.architecture_diagnostics,
                        )
                        auxiliary = auxiliary + mtp_aux
                        diagnostics = {**diagnostics, **mtp_diag}
                    else:
                        model._last_trunk_hidden = None
                    losses_finite = (
                        losses_finite
                        & torch.isfinite(ce_sum)
                        & torch.isfinite(auxiliary)
                    )
                    backward_loss = (ce_sum + auxiliary * chunk_valid) / valid_targets
                    if self.scaler is not None:
                        backward_loss = self.scaler.scale(backward_loss)
                    torch.autograd.backward(
                        backward_loss,
                        inputs=(
                            None
                            if sparse_engram_backward
                            else [
                                parameter
                                for parameter in model.parameters()
                                if parameter.requires_grad
                            ]
                        ),
                    )
                    monitor.sample("backward")
                    if pilot_progress is not None:
                        # Dispatch completion is not GPU synchronization or a committed update.
                        pilot_progress.emit(
                            "progress",
                            "optimizer_update",
                            current_step=update_index,
                            counter="items",
                            value=executed_microbatches,
                            total=len(microbatches),
                            subject=f"update_{update_index}_backward_dispatches",
                        )
                    recomputed += model.recomputed_block_call_ratio
                    language_sum = language_sum + ce_sum.detach()
                    aux_sum = aux_sum + auxiliary.detach() * chunk_valid
                    accumulate_microbatch_diagnostics(
                        diagnostic_sums,
                        diagnostic_weights,
                        diagnostics,
                        batch,
                        chunk_valid,
                        position_count,
                    )
            finally:
                if prefetcher is not None:
                    prefetcher.close()
        overflow = False
        int8_metrics: dict[str, float] = {}
        if self._shard is not None:
            # The ranks already clipped, checked and applied the update.
            norm = torch.tensor(sharded_norm)
            self._last_gradient_parameter_names = gradient_names
        else:
            if self.gradient_buffers is not None:
                self.gradient_buffers.publish()
            if self.scaler is not None:
                self.scaler.unscale_(optimizer)
            named_parameters = dict(model.named_parameters())
            gradient_names = tuple(
                name
                for name, parameter in named_parameters.items()
                if parameter.grad is not None
            )
            if config.training.trainable_parameters is not None:
                allowed_names = set(config.training.trainable_parameters)
                unexpected_gradients = set(gradient_names) - allowed_names
                if unexpected_gradients:
                    optimizer.zero_grad(set_to_none=True)
                    raise RuntimeError(
                        "gradients escaped the explicit trainable inventory: "
                        f"{sorted(unexpected_gradients)}"
                    )
            self._last_gradient_parameter_names = gradient_names
            if self.gradient_buffers is not None:
                norm = self.gradient_buffers.clip_(
                    config.training.grad_clip_norm, update_index
                )
            else:
                norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    config.training.grad_clip_norm,
                    error_if_nonfinite=False,
                    foreach=False,
                )
            gradients_finite = torch.isfinite(norm) if self.scaler is None else None
            sparse_nonfinite = has_nonfinite_sparse_grads(model)
            # One pre-step boundary checks the accumulated loss and gradients before
            # optimizer mutation. No diagnostic scalar is read per microbatch.
            synchronize(device)
            if not bool(losses_finite):
                optimizer.zero_grad(set_to_none=True)
                zero_sparse_row_adagrad(model)
                raise EngineNonFiniteError("nonfinite training loss")
            if (gradients_finite is not None and not bool(gradients_finite)) or (
                sparse_nonfinite and self.scaler is None
            ):
                optimizer.zero_grad(set_to_none=True)
                zero_sparse_row_adagrad(model)
                raise EngineNonFiniteError("nonfinite unscaled gradients")
            set_optimizer_learning_rate(optimizer, lr)
            if self.scaler is None:
                if self.int8 is not None:
                    self.int8.prepare_optimizer()
                optimizer.step()
                if self.int8 is not None:
                    int8_metrics = self.int8.commit(
                        update_index,
                        config.seed,
                        update_index == 1
                        or update_index % config.logging.every_steps == 0,
                    )
                step_sparse_row_adagrad(model, lr, update_index, config.seed)
            else:
                old_scale = self.scaler.get_scale()
                self.scaler.step(optimizer)
                self.scaler.update()
                overflow = self.scaler.get_scale() < old_scale
                if overflow or sparse_nonfinite:
                    zero_sparse_row_adagrad(model)
                else:
                    step_sparse_row_adagrad(model, lr, update_index, config.seed)
        monitor.sample("optimizer")
        if not overflow and self._replicas is not None:
            self._replicas.invalidate()
        synchronize(device)
        memory_metrics = monitor.end_update()
        elapsed = time.perf_counter() - started
        if overflow:
            optimizer.zero_grad(set_to_none=True)
            for group, old_lr in zip(optimizer.param_groups, prior_lrs, strict=True):
                group["lr"] = old_lr
            assert window_rng is not None
            _restore_rng(window_rng, device)
            return UpdateResult("OVERFLOW", None, valid_targets, 0, elapsed)
        self._last_update_parameter_names = gradient_names
        metrics = {
            "train/loss": float(language_sum) / valid_targets,
            "moe/router_auxiliary_loss": float(aux_sum) / valid_targets,
            "optimizer/learning_rate": lr,
            "optimizer/grad_norm": float(norm),
            "performance/step_seconds": elapsed,
            "performance/tokens_per_second": valid_targets / max(elapsed, 1e-9),
            "batch/micro_batch_size": float(config.training.micro_batch_size),
            "batch/accumulation_steps": float(len(microbatches)),
            **(
                {"batch/devices_used": float(devices_used)}
                if self._replicas is not None or self._shard is not None
                else {}
            ),
            **replica_timings,
            "batch/effective_batch_size": float(
                sum(batch.inputs.shape[0] for batch in microbatches)
            ),
            "batch/effective_tokens_per_update": float(valid_targets),
            "batch/compute_slots": float(
                sum(batch.inputs.size for batch in microbatches)
            ),
            "batch/real_positions": float(
                sum(
                    batch.inputs.size
                    if batch.position_mask is None
                    else batch.position_mask.sum()
                    for batch in microbatches
                )
            ),
            "batch/document_diagnostics_version": float(
                2
                if any(batch.position_mask is not None for batch in microbatches)
                else 1
            ),
            "recompute/block_call_ratio": recomputed / executed_microbatches,
            **{
                name: float(value) / diagnostic_weights[name]
                for name, value in diagnostic_sums.items()
            },
            **{
                f"objective/{name}": float(value) / valid_targets
                for name, value in objective_sums.items()
            },
            **memory_metrics,
            **int8_metrics,
        }
        if self.scaler is not None:
            metrics["optimizer/loss_scale"] = self.scaler.get_scale()
        if self.offload is not None:
            metrics.update(self.offload.metrics.as_metrics(elapsed))
        tiered_store = tiered_nvme_store_of(model)
        if tiered_store is not None:
            metrics.update(tiered_store.telemetry())
        return UpdateResult(
            "APPLIED",
            float(language_sum),
            valid_targets,
            valid_targets,
            elapsed,
            metrics,
        )

    def evaluate(
        self,
        batches: Iterable[Microbatch],
        positions: PositionLoss | None = None,
        observer: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
    ) -> EvaluationResult:
        """Held-out loss; POSITIONS also collects it by window position.

        OBSERVER sees each batch's logits and targets (the gradient-bottleneck
        measurement); it needs the full logits, so the chunked head and custom
        objectives refuse it.
        """
        with (
            _translate_allocation_failures(self._allocator_cap),
            self.int8.materialized() if self.int8 is not None else nullcontext(),
        ):
            return self._evaluate(batches, positions, observer)

    def _evaluate(
        self,
        batches: Iterable[Microbatch],
        positions: PositionLoss | None,
        observer: Callable[[torch.Tensor, torch.Tensor], None] | None,
    ) -> EvaluationResult:
        config, device, model, _, _ = self._ready()
        rng = _rng_state(device, config.runtime.backend)
        try:
            if self._shard is not None:
                return self._shard.evaluate(batches, positions, observer)
            return evaluate_batches(
                config,
                device,
                model,
                batches,
                positions,
                observer,
                objective=self.objective,
                frozen=self.frozen,
            )
        finally:
            _restore_rng(rng, device)

    def evaluate_grmc(
        self,
        grmc_runner: Any,
        *,
        step: int,
        tokens_seen: int,
    ) -> Any:
        """Execute periodic GRMC micro-probes across single-device or sharded ranks."""
        from klab.grmc.runner import build_grmc_prefetch_bundles

        config, device, model, _, _ = self._ready()
        rng = _rng_state(device, config.runtime.backend)
        try:
            if self._shard is not None:
                return self._shard.evaluate_grmc(
                    grmc_runner, step=step, tokens_seen=tokens_seen
                )
            tiered_store = tiered_nvme_store_of(model)
            prefetch_bundles = (
                build_grmc_prefetch_bundles(
                    model,
                    tiered_store,
                    grmc_runner.config,
                    grmc_runner.algo_batch,
                    grmc_runner.fact_batch,
                )
                if tiered_store is not None
                else None
            )
            with precision_context(config, device):
                return grmc_runner.evaluate(
                    model,
                    step=step,
                    tokens_seen=tokens_seen,
                    prefetch_bundles=prefetch_bundles,
                )
        finally:
            _restore_rng(rng, device)

    def save_grmc_state(self, path: Any, grmc_runner: Any) -> None:
        """Persist canonical PKM slot-tracker sidecar across single-device or sharded runs."""
        import os
        from pathlib import Path

        _, _, model, _, _ = self._ready()
        if self._shard is None:
            grmc_runner.save_state(Path(path), model)
            return
        dest = Path(path)
        payload = {
            "version": 1,
            "current_step": int(grmc_runner._current_step),
            "pools": self._shard.gather_grmc_slot_state(grmc_runner),
        }
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.{os.getpid()}.tmp")
        torch.save(payload, tmp)
        tmp.replace(dest)

    def restore_grmc_state(self, path: Any, grmc_runner: Any) -> bool:
        """Restore canonical PKM slot-tracker sidecar across single-device or sharded runs."""
        from pathlib import Path

        _, _, model, _, _ = self._ready()
        src = Path(path)
        if self._shard is None:
            return bool(grmc_runner.restore_state(src, model))
        if not src.is_file():
            return False
        payload = torch.load(src, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            return False
        step_val = payload.get("current_step")
        if isinstance(step_val, int):
            grmc_runner._current_step = step_val
        pools_state = payload.get("pools")
        if isinstance(pools_state, dict):
            self._shard.restore_grmc_slot_state(
                pools_state, int(grmc_runner._current_step), grmc_runner
            )
        return True

    def export_weights(self) -> WeightSource:
        _, _, model, _, _ = self._ready()
        if self._shard is not None:
            # Gathered whole, on the host, by every rank together.
            sparse_trainable = {
                id(pool.values): pool.sparse_trainable
                for _, pool in sparse_row_adagrad_pools(model)
            }
            sparse_trainable.update(
                {
                    id(table.weight): table.sparse_trainable
                    for _, table in sparse_device_engram_tables(model)
                }
            )
            trainable = {
                name: sparse_trainable.get(id(parameter), parameter.requires_grad)
                for name, parameter in model.named_parameters(remove_duplicate=False)
            }
            return _DetachedWeights(
                self._shard.rank.aliases,
                [
                    CanonicalTensor(
                        name,
                        _export_host_array(tensor),
                        trainable.get(name, False),
                    )
                    for name, tensor in self._shard.weights().items()
                ],
            )
        if self.int8 is not None:
            return _Int8Weights(model, self.int8)
        return _PyTorchWeights(model)

    def export_training_state(self) -> EngineState:
        _, device, model, optimizer, _ = self._ready()
        names = {id(parameter): name for name, parameter in model.named_parameters()}
        optimizer_state = (
            optimizer.state_dict()
            if self._shard is None
            else self._shard.optimizer_state()
        )
        if self._shard is None:
            sparse_state = export_sparse_adagrad_state(model)
            if sparse_state:
                optimizer_state["sparse_adagrad"] = sparse_state
        parameter_names = {
            stored_id: names[id(parameter)]
            for stored_group, live_group in zip(
                optimizer_state["param_groups"], optimizer.param_groups, strict=True
            )
            for stored_id, parameter in zip(
                stored_group["params"], live_group["params"], strict=True
            )
        }
        return EngineState(
            optimizer_state,
            _rng_state(device, self.config.runtime.backend),
            self.scaler.state_dict() if self.scaler is not None else None,
            parameter_names,  # type: ignore[arg-type]
        )

    def restore_training_state(self, state: EngineState) -> None:
        with self.int8.materialized() if self.int8 is not None else nullcontext():
            self._restore_training_state(state)

    def _restore_training_state(self, state: EngineState) -> None:
        _, device, model, optimizer, _ = self._ready()
        from klab.training.checkpoints import restore_optimizer_state

        remapped_optimizer_state = _named_optimizer_state(
            model,
            optimizer,
            state.optimizer,
            state.optimizer_parameter_names,
        )
        if self._shard is not None:
            self._shard.restore_optimizer_state(remapped_optimizer_state)
        else:
            restore_optimizer_state(optimizer, remapped_optimizer_state)
            if "sparse_adagrad" in remapped_optimizer_state:
                load_sparse_adagrad_state(
                    model,
                    remapped_optimizer_state["sparse_adagrad"],  # type: ignore[arg-type]
                )
        if self.state_offload is not None:
            # Loading places state beside each parameter; return it to the host.
            self.state_offload.to_host()
        if self.scaler is not None:
            if state.scaler is None:
                raise ValueError("fp16 resume requires saved GradScaler state")
            self.scaler.load_state_dict(state.scaler)
        _restore_rng(state.rng, device)
        if self._replicas is not None:
            self._replicas.invalidate()

    def memory_snapshot(self) -> dict[str, float]:
        _, _, _, _, monitor = self._ready()
        return {
            key: float(value)
            for key, value in monitor.sample("snapshot").items()
            if key.startswith("memory/") and isinstance(value, (int, float))
        }

    def synchronize(self) -> None:
        _, device, _, _, _ = self._ready()
        synchronize(device)

    @property
    def unavailable_memory_reasons(self) -> dict[str, str]:
        return {} if self.monitor is None else self.monitor.unavailable_reasons

    def snapshot_tiered_engram(self, destination: Any) -> dict[str, Any] | None:
        """Write an incremental NVMe snapshot for ``tiered_nvme`` Engram tables."""
        if self.model is None:
            return None
        store = tiered_nvme_store_of(self.model)
        if store is None:
            return None
        return store.snapshot_checkpoint(destination)

    def restore_tiered_engram(
        self, source: Any, *, restore_optimizer: bool = True
    ) -> None:
        """Restore ``tiered_nvme`` Engram tables from an authenticated NVMe snapshot."""
        _, _, model, _, _ = self._ready()
        store = tiered_nvme_store_of(model)
        if store is None:
            raise ValueError("tiered_nvme snapshot provided for non-tiered model")
        store.restore_checkpoint(source, restore_optimizer=restore_optimizer)

    def close(self) -> None:
        if self.model is not None:
            store = tiered_nvme_store_of(self.model)
            if store is not None:
                store.close()
        if self._replicas is not None:
            self._replicas.close()
            self._replicas = None
        if self._shard is not None:
            self._shard.close()
            self._shard = None
        if self.monitor is not None:
            self.monitor.close()
            self.monitor = None
