"""Multi-device microbatch-parallel training: one process per secondary device.

The primary process keeps the model, optimizer and checkpoints. Each secondary
device gets a replica in its own process, started with only that device
visible (:mod:`klab.device_visibility`): on a host with several Arc cards a
process that sees every card also holds its device memory in host RAM. Weights
and gradients cross between processes through shared host tensors, and
microbatches and results through a pipe. Gradients are summed on the primary
in replica order, so an update is the same as on one device.
"""

from __future__ import annotations

import multiprocessing.connection
import os
import sys
import threading
import time
import traceback
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
import torch.multiprocessing as torch_multiprocessing
from torch.nn import functional

from klab.config.models import RunConfig
from klab.device_visibility import child_environment
from klab.engines.base import Microbatch
from klab.engines.output_head import (
    chunked_output_head_cross_entropy,
    decision_readout_loss,
)
from klab.memory import SpillLimits, translate_torch_allocation_error
from klab.model.inspection import architecture_metrics
from klab.model.transformer import DenseLM
from klab.runtime import precision_context, synchronize

# Seconds between checks that a replica process is still alive while waiting.
_POLL_SECONDS = 1.0
# Seconds a replica process may take to build its model and report ready.
_READY_SECONDS = 1800.0


@dataclass
class SecondaryReplica:
    """A model replica bound to one secondary device, inside its own process."""

    device: torch.device
    model: DenseLM
    compiled_output_head_loss: Any = None
    trainable_params: tuple[torch.nn.Parameter, ...] = field(default=())
    # Parameters are sharded tensors that autograd cannot be restricted to.
    sharded: bool = False
    allocator_cap: SpillLimits | None = None

    def __post_init__(self) -> None:
        if not self.trainable_params:
            self.trainable_params = tuple(
                p
                for p in self.model.parameters()
                if p.requires_grad and not getattr(p, "_klab_sparse_row_adagrad", False)
            )


def microbatch_position_mask(
    batch: Microbatch, device: torch.device, chunk_valid: int
) -> tuple[torch.Tensor | None, int]:
    """Validate the common serial/replica right-padding contract."""
    mask = batch.position_mask
    if mask is None:
        return None, chunk_valid
    if mask.dtype != np.bool_ or mask.shape != batch.inputs.shape:
        raise ValueError("position mask must be boolean and match inputs")
    if (
        np.any((batch.targets != -100) & ~mask)
        or np.any(mask[:, 1:] & ~mask[:, :-1])
        or np.any(~mask[:, 0])
    ):
        raise ValueError(
            "position mask must be nonempty right-padded prefixes covering targets"
        )
    return torch.from_numpy(mask).to(device), int(mask.sum())


def diagnostic_is_count(name: str, batches: list[Microbatch]) -> bool:
    return (
        any(batch.position_mask is not None for batch in batches)
        and name.startswith("engram/")
        and name.rsplit("/", 1)[-1]
        in {"lookup_count", "unique_addresses", "collision_count"}
    )


def accumulate_microbatch_diagnostics(
    sums: dict[str, torch.Tensor],
    weights: dict[str, int],
    diagnostics: dict[str, torch.Tensor],
    batch: Microbatch,
    chunk_valid: int,
    position_count: int,
) -> None:
    """Keep count totals and position-weighted Engram diagnostics replica invariant."""
    for name, value in diagnostics.items():
        count_metric = diagnostic_is_count(name, [batch])
        padded_engram = batch.position_mask is not None and name.startswith("engram/")
        weight = 1 if count_metric else position_count if padded_engram else chunk_valid
        sums[name] = sums.get(name, value.new_zeros(())) + value * weight
        weights[name] = 1 if count_metric else weights.get(name, 0) + weight


def masked_copy(batch: Microbatch) -> Microbatch:
    """``batch`` with every target ignored: it runs the model and teaches it nothing."""
    return Microbatch(
        inputs=batch.inputs,
        targets=np.full_like(batch.targets, -100),
        byte_addresses=batch.byte_addresses,
        position_mask=batch.position_mask,
        role_ids=batch.role_ids,
        decision_targets=(
            np.full_like(batch.decision_targets, -1.0)
            if batch.decision_targets is not None
            else None
        ),
        decision_option_tokens=batch.decision_option_tokens,
        routing_scores=batch.routing_scores,
    )


def execute_replica_microbatches(
    replica: SecondaryReplica,
    config: RunConfig,
    pairs: list[tuple[Microbatch, int]],
    valid_targets: int,
    output_head_loss_fn: Any,
    *,
    pad_to: int = 0,
    pad_template: Microbatch | None = None,
    before_backward: Any = None,
    after_backward: Any = None,
    prefetch_bundles: list[Any] | None = None,
) -> dict[str, Any]:
    """Run one replica's slice, leaving its gradients on its parameters.

    Sharded training needs every rank to run the same number of microbatches,
    because each forward and backward is a collective. ``pad_to`` runs masked
    copies of ``pad_template`` after the real ones until that many have run;
    they carry no loss, gradient or diagnostic. ``before_backward(index, count)``
    runs before each backward.
    """
    started = time.perf_counter()
    device = replica.device
    model = replica.model
    model.zero_grad(set_to_none=True)
    language_sum = torch.zeros((), device=device)
    aux_sum = torch.zeros((), device=device)
    diagnostic_sums: dict[str, torch.Tensor] = {}
    diagnostic_weights: dict[str, int] = {}
    losses_finite = torch.ones((), device=device, dtype=torch.bool)
    recomputed = 0.0
    executed_microbatches = 0
    from klab.model.engram_nvme import sparse_device_engram_tables

    device_engram_backward = config.uses_sparse_engram and any(
        table.sparse_trainable and table.lr_multiplier > 0.0
        for _, table in sparse_device_engram_tables(model)
    )
    trainable_inputs = (
        None
        if replica.sharded or device_engram_backward
        else list(replica.trainable_params)
    )
    head_chunk = config.runtime.output_head_chunk_tokens
    work = [
        (batch, chunk_valid, True)
        for batch, chunk_valid in pairs
        if chunk_valid or batch.position_mask is not None
    ]
    if pad_to > len(work):
        if pad_template is None:
            raise ValueError("padding microbatches need a template")
        work += [(masked_copy(pad_template), 0, False)] * (pad_to - len(work))

    from contextlib import nullcontext

    from klab.model.engram_nvme import engram_prefetch_context

    def _to_device_async(array: np.ndarray) -> torch.Tensor:
        tensor = torch.from_numpy(array)
        if device.type in {"cuda", "xpu"}:
            try:
                return tensor.pin_memory().to(device, non_blocking=True)
            except RuntimeError:
                return tensor.to(device)
        return tensor.to(device)

    for index, (batch, chunk_valid, real) in enumerate(work):
        executed_microbatches += real
        x = _to_device_async(batch.inputs)
        y = _to_device_async(batch.targets)
        addresses = (
            None
            if batch.byte_addresses is None
            else _to_device_async(batch.byte_addresses)
        )
        role_ids = None if batch.role_ids is None else _to_device_async(batch.role_ids)
        routing_scores = (
            None
            if batch.routing_scores is None
            else _to_device_async(batch.routing_scores)
        )
        position_mask, position_count = microbatch_position_mask(
            batch, device, chunk_valid
        )
        valid_target_mask = y != -100
        bundle = (
            prefetch_bundles[index]
            if prefetch_bundles is not None and index < len(prefetch_bundles)
            else None
        )
        with (
            engram_prefetch_context(bundle) if bundle is not None else nullcontext(),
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
            mw = batch.rho1_min_weight if batch.rho1_min_weight is not None else 0.15
            ptr_ctx = None
            if (
                model.pointer_head is not None
                and model._last_pointer_context is not None
            ):
                raw_h, ptr_ids = model._last_pointer_context
                model._last_pointer_context = None
                ptr_ctx = (model.pointer_head, raw_h, ptr_ids)
            if head_chunk is not None or ptr_ctx is not None:
                ce_sum, rho1_diag = chunked_output_head_weighted_cross_entropy(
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
            elif config.runtime.compile_output_head_loss:
                with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
                    projected = functional.linear(logits, model.output.weight)
                ce_sum, rho1_diag = weighted_cross_entropy_from_logits(
                    projected, y, ref_losses, keep_fraction=kf, min_weight=mw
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
        elif model.pointer_head is not None and model._last_pointer_context is not None:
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
            loss_fn = replica.compiled_output_head_loss or output_head_loss_fn
            ce_sum = loss_fn(logits, y, model.output.weight)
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
                precision_context_fn=lambda: precision_context(config, device),
                activation_checkpointing=config.runtime.memory.activation_checkpointing.enabled,
                strategy=config.runtime.memory.activation_checkpointing.strategy,
                diagnostics=config.logging.architecture_diagnostics,
            )
            auxiliary = auxiliary + mtp_aux
            diagnostics = {**diagnostics, **mtp_diag}
        backward_loss = (ce_sum + auxiliary * chunk_valid) / valid_targets
        if before_backward is not None:
            before_backward(index, len(work))
        torch.autograd.backward(backward_loss, inputs=trainable_inputs)
        if after_backward is not None:
            after_backward(index, len(work))
        if not real:
            continue
        losses_finite = (
            losses_finite & torch.isfinite(ce_sum) & torch.isfinite(auxiliary)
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

    synchronize(device)
    computed = time.perf_counter()
    return {
        "compute_seconds": computed - started,
        "finished_at": computed,
        "language_sum": language_sum,
        "aux_sum": aux_sum,
        "losses_finite": losses_finite,
        "recomputed": recomputed,
        "executed_microbatches": executed_microbatches,
        "diagnostic_sums": diagnostic_sums,
        "diagnostic_weights": diagnostic_weights,
    }


def merge_replica_outputs(
    totals: dict[str, Any],
    outputs: list[dict[str, Any]],
    device: torch.device,
    microbatches: list[Microbatch],
) -> dict[str, Any]:
    """Add each replica's slice result (:func:`execute_replica_microbatches`) to ``totals``."""
    for output in outputs:
        totals["language_sum"] = totals["language_sum"] + output["language_sum"].to(
            device
        )
        totals["aux_sum"] = totals["aux_sum"] + output["aux_sum"].to(device)
        totals["losses_finite"] = totals["losses_finite"] & output["losses_finite"].to(
            device
        )
        totals["recomputed"] += float(output["recomputed"])
        totals["executed_microbatches"] += int(output["executed_microbatches"])
        sums, weights = totals["diagnostic_sums"], totals["diagnostic_weights"]
        for name, value in output["diagnostic_sums"].items():
            moved = value.to(device)
            sums[name] = sums.get(name, moved.new_zeros(())) + moved
            if diagnostic_is_count(name, microbatches):
                weights[name] = 1
            else:
                weights[name] = (
                    weights.get(name, 0) + output["diagnostic_weights"][name]
                )
    return totals


def compile_training_kernels(
    model: DenseLM, config: RunConfig, device: torch.device
) -> Any:
    """Compile the blocks in place and return the compiled output head loss, if asked.

    Compile before sharding: FSDP's hooks must stay outside the compiled region.
    """
    from klab.engines.pytorch import (
        compile_transformer_blocks,
        output_projection_cross_entropy,
    )

    runtime = config.runtime
    if runtime.compile_transformer_blocks:
        compile_transformer_blocks(model, config, device)
    if not runtime.compile_output_head_loss:
        return None
    return torch.compile(
        output_projection_cross_entropy,
        dynamic=runtime.compile_dynamic_shapes,
        fullgraph=runtime.compile_dynamic_shapes,
    )


def build_replica(
    config: RunConfig,
    device: torch.device,
    state: dict[str, torch.Tensor],
    *,
    shard_rank: int = 0,
    world_size: int = 1,
    sparse_state: dict[str, torch.Tensor] | None = None,
) -> SecondaryReplica:
    """Build the replica the primary's model would be on ``device``."""
    from klab.engines.pytorch import apply_recomputation_strategy, cap_allocator
    from klab.model.engram_nvme import (
        engram_runtime_context,
        sparse_device_engram_tables,
    )
    from klab.model.ultramem_v2 import sparse_row_adagrad_pools
    from klab.training.reduced_precision import cast_parameters_bf16
    from klab.training.trainable import apply_trainable_parameter_filter
    from klab.ultramem_v2 import ultramem_shard_context

    # The same limit as the primary: without it this rank's caching allocator grows
    # until the card is over-committed, which an Arc card answers by spilling to host
    # memory and stalling instead of raising.
    spill_limits = SpillLimits.from_config(config)
    allocator_cap = spill_limits if cap_allocator(device, spill_limits) else None
    # Built on the device: the weights are overwritten from ``state`` anyway,
    # and a host copy per replica is memory the host does not have to spare.
    with (
        device,
        ultramem_shard_context(shard_rank, world_size),
        engram_runtime_context(
            sparse_row_adagrad=config.uses_sparse_engram,
            lr_multiplier=config.effective_memory_table_lr_multiplier,
            weight_decay=config.effective_memory_table_weight_decay,
            tiered_worker_only=(
                config.model.memory_storage == "tiered_nvme" and shard_rank > 0
            ),
        ),
    ):
        model = DenseLM(config.model, config.attention)
    if config.runtime.master_weight_dtype == "bf16_sr":
        cast_parameters_bf16(model)
    merged_state = dict(state)
    has_sparse = bool(
        sparse_row_adagrad_pools(model) or sparse_device_engram_tables(model)
    )
    if sparse_state is not None:
        merged_state.update(sparse_state)
        model.load_state_dict(merged_state)
    elif has_sparse:
        sparse_keys = {
            name
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if getattr(parameter, "_klab_sparse_row_adagrad", False)
            and name not in merged_state
        }
        incompatible = model.load_state_dict(merged_state, strict=False)
        if (
            incompatible.unexpected_keys
            or set(incompatible.missing_keys) != sparse_keys
        ):
            raise RuntimeError(
                "replica state mismatch: "
                f"missing={incompatible.missing_keys}, unexpected={incompatible.unexpected_keys}"
            )
    else:
        model.load_state_dict(merged_state)
    apply_trainable_parameter_filter(model, config)
    apply_recomputation_strategy(model, config)
    compiled_loss = compile_training_kernels(model, config, device)
    return SecondaryReplica(
        device=device,
        model=model,
        compiled_output_head_loss=compiled_loss,
        allocator_cap=allocator_cap,
    )


def report_failure(
    connection: multiprocessing.connection.Connection,
    error: Exception | None = None,
) -> None:
    """Send the error and original worker traceback to the primary."""
    if error is None:
        error = sys.exc_info()[1]
    trace = traceback.format_exc()
    try:
        connection.send(("error", (error, trace)))
    except Exception:  # noqa: BLE001 - an unpicklable error still reaches the primary
        connection.send(("error", (RuntimeError(str(error)), trace)))


def to_host(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: to_host(item) for key, item in value.items()}
    return value


def _replica_main(
    connection: multiprocessing.connection.Connection,
    config: RunConfig,
    backend: str,
    device_index: int,
    state: dict[str, torch.Tensor],
    weights: list[torch.Tensor],
    gradients: list[torch.Tensor],
    has_gradient: torch.Tensor,
    sparse_weights: list[torch.Tensor] | None = None,
) -> None:
    """A secondary device's process: build the replica, then run slices on request."""
    try:
        from klab.engines.pytorch import output_projection_cross_entropy
        from klab.model.engram_nvme import sparse_device_engram_tables
        from klab.model.ultramem_v2 import zero_sparse_row_adagrad
        from klab.runtime import torch_device_for

        device = torch_device_for(backend, device_index)
        replica = build_replica(config, device, state)
        del state
        shapes = [tuple(parameter.shape) for parameter in replica.trainable_params]
        if shapes != [tuple(weight.shape) for weight in weights]:
            raise ValueError("replica trainable parameters differ from the primary's")
        sparse_tables = sparse_device_engram_tables(replica.model)
        version = -1
        connection.send(("ready", None))
    except Exception:  # noqa: BLE001 - the primary reports the replica's error
        report_failure(connection)
        return
    while True:
        message = connection.recv()
        if message[0] == "stop":
            return
        _, weights_version, pairs, valid_targets = message
        try:
            if weights_version != version:
                with torch.no_grad():
                    for parameter, weight in zip(
                        replica.trainable_params, weights, strict=True
                    ):
                        parameter.copy_(weight)
                    if sparse_weights:
                        for (_, table), weight in zip(
                            sparse_tables, sparse_weights, strict=True
                        ):
                            table.weight.data.copy_(weight)
                version = weights_version
            zero_sparse_row_adagrad(replica.model)
            result = execute_replica_microbatches(
                replica, config, pairs, valid_targets, output_projection_cross_entropy
            )
            with torch.no_grad():
                for index, parameter in enumerate(replica.trainable_params):
                    has_gradient[index] = parameter.grad is not None
                    if parameter.grad is not None:
                        gradients[index].copy_(parameter.grad)
                sparse_grads: list[tuple[str, torch.Tensor, torch.Tensor]] = []
                for name, table in sparse_tables:
                    coalesced = table._coalesce_pending()
                    if coalesced is not None:
                        ids, grads = coalesced
                        sparse_grads.append(
                            (
                                name,
                                ids.detach().cpu().contiguous(),
                                grads.detach().cpu().contiguous(),
                            )
                        )
                if sparse_grads:
                    result["sparse_engram_grads"] = sparse_grads
            replica.model.zero_grad(set_to_none=True)
            zero_sparse_row_adagrad(replica.model)
            connection.send(("done", to_host(result)))
        except Exception as error:  # noqa: BLE001 - report to the primary
            report_failure(
                connection,
                translate_torch_allocation_error(error, replica.allocator_cap),
            )


_ENVIRONMENT_LOCK = threading.Lock()


@contextmanager
def _child_start(environment: dict[str, str]) -> Iterator[None]:
    """Start a spawned child with ``environment`` and without the parent's script.

    A spawned child reads its environment when it starts. It would also re-run
    the parent's ``__main__`` (a console script, or a test runner's bootstrap
    file that cannot run on its own); the replica's entry point is importable,
    so the child is started as if the parent had no main script.
    """
    main = sys.modules["__main__"]
    with _ENVIRONMENT_LOCK:
        saved_environment = dict(os.environ)
        saved_main = {
            name: main.__dict__[name]
            for name in ("__file__", "__spec__")
            if name in main.__dict__
        }
        os.environ.clear()
        os.environ.update(environment)
        main.__dict__.pop("__file__", None)
        main.__spec__ = None
        try:
            yield
        finally:
            os.environ.clear()
            os.environ.update(saved_environment)
            main.__dict__.pop("__spec__", None)
            main.__dict__.update(saved_main)


@dataclass
class ReplicaProcess:
    device_index: int
    process: Any
    connection: multiprocessing.connection.Connection
    gradients: list[torch.Tensor] = field(default_factory=list)
    has_gradient: torch.Tensor | None = None

    def receive(self, timeout: float | None = None) -> Any:
        waited = 0.0
        while not self.connection.poll(_POLL_SECONDS):
            waited += _POLL_SECONDS
            if not self.process.is_alive():
                raise RuntimeError(
                    f"replica process for device {self.device_index} exited "
                    f"with status {self.process.exitcode}"
                )
            if timeout is not None and waited >= timeout:
                raise TimeoutError(
                    f"replica process for device {self.device_index} did not "
                    f"answer within {timeout:.0f} seconds"
                )
        kind, payload = self.connection.recv()
        if kind == "error":
            error, trace = payload
            error.add_note(f"in the replica process for device {self.device_index}:")
            error.add_note(trace)
            raise error
        return payload


def spawn_replica_process(
    target: Any, args: tuple[Any, ...], backend: str, device_index: int
) -> ReplicaProcess:
    """Start ``target(connection, *args)`` in a process that sees only ``device_index``."""
    context = torch_multiprocessing.get_context("spawn")
    parent, child = context.Pipe()
    process = context.Process(
        target=target,
        args=(child, *args),
        name=f"klab-replica-{device_index}",
        daemon=True,
    )
    with _child_start(child_environment(backend, device_index)):
        process.start()
    child.close()
    return ReplicaProcess(device_index, process, parent)


def stop_replica_processes(replicas: list[ReplicaProcess]) -> None:
    for replica in replicas:
        try:
            replica.connection.send(("stop", None))
        except BrokenPipeError, OSError:
            pass
    for replica in replicas:
        replica.process.join(timeout=30)
        if replica.process.is_alive():
            replica.process.terminate()
            replica.process.join(timeout=10)
        replica.connection.close()


class ReplicaPool:
    """The secondary devices of one run, each in its own process."""

    def __init__(
        self,
        config: RunConfig,
        backend: str,
        model: DenseLM,
        trainable_params: list[torch.nn.Parameter],
    ) -> None:
        from klab.model.engram_nvme import sparse_device_engram_tables

        self.trainable_params = trainable_params
        self.weights = [
            torch.empty(p.shape, dtype=p.dtype).share_memory_()
            for p in trainable_params
        ]
        self.sparse_engram_tables = sparse_device_engram_tables(model)
        self._sparse_table_by_name = dict(self.sparse_engram_tables)
        self.sparse_weights = [
            torch.empty(t.weight.shape, dtype=t.weight.dtype).share_memory_()
            for _, t in self.sparse_engram_tables
        ]
        # The replicas' starting state, shared once and released when all are ready.
        state = {
            name: tensor.detach().cpu().share_memory_()
            for name, tensor in model.state_dict().items()
        }
        self.replicas: list[ReplicaProcess] = []
        self.version = 0
        self.stale = True
        try:
            for device_index in config.runtime.secondary_device_indices:
                gradients = [torch.empty_like(w).share_memory_() for w in self.weights]
                has_gradient = torch.zeros(
                    len(self.weights), dtype=torch.bool
                ).share_memory_()
                replica = spawn_replica_process(
                    _replica_main,
                    (
                        config,
                        backend,
                        device_index,
                        state,
                        self.weights,
                        gradients,
                        has_gradient,
                        self.sparse_weights,
                    ),
                    backend,
                    device_index,
                )
                replica.gradients, replica.has_gradient = gradients, has_gradient
                self.replicas.append(replica)
                # One replica at a time: each builds a host copy of the model
                # while it starts, and four at once exhaust host memory.
                replica.receive(timeout=_READY_SECONDS)
        except Exception:
            self.close()
            raise

    def __len__(self) -> int:
        return len(self.replicas)

    def invalidate(self) -> None:
        """The primary's weights changed; publish them before the next slice."""
        self.stale = True

    def dispatch(
        self,
        *,
        active_pairs: list[tuple[Microbatch, int]],
        valid_targets: int,
        primary_fn: Any,
        primary_device: torch.device,
    ) -> tuple[Any, list[dict[str, Any]], dict[str, float]]:
        """Run each replica's slice in its process while the caller runs the primary's.

        Microbatches are dealt round-robin: the primary takes every
        ``1 + len(self)``-th one starting at 0, replica ``i`` those starting at
        ``i + 1``. Replica gradients are added to the primary's in replica
        order. The timings say how long publishing weights took, how long each
        side computed, how long finished devices waited for the slowest, and
        how long merging gradients took.
        """
        world_size = 1 + len(self.replicas)
        primary_pairs = active_pairs[0::world_size]
        tasks = [
            (replica, active_pairs[index + 1 :: world_size])
            for index, replica in enumerate(self.replicas)
            if active_pairs[index + 1 :: world_size]
        ]
        started = time.perf_counter()
        if self.stale:
            with torch.no_grad():
                for weight, parameter in zip(
                    self.weights, self.trainable_params, strict=True
                ):
                    weight.copy_(parameter)
                for weight, (_, table) in zip(
                    self.sparse_weights, self.sparse_engram_tables, strict=True
                ):
                    weight.copy_(table.weight.data)
            self.version += 1
            self.stale = False
        published = time.perf_counter()
        for replica, pairs in tasks:
            replica.connection.send(("run", self.version, pairs, valid_targets))
        failure: BaseException | None = None
        try:
            primary_out = primary_fn(primary_pairs)
            synchronize(primary_device)
        finally:
            primary_finished = time.perf_counter()
            replica_outs = []
            for replica, _ in tasks:
                try:
                    replica_outs.append(replica.receive())
                except Exception as error:  # noqa: BLE001 - raised after every replica answers
                    failure = failure or error
        if failure is not None:
            raise failure
        collected: list[torch.Tensor | None] = [None] * len(self.trainable_params)
        with torch.no_grad():
            for replica, _ in tasks:
                for index, gradient in enumerate(replica.gradients):
                    if not bool(replica.has_gradient[index]):
                        continue
                    moved = gradient.to(primary_device)
                    held = collected[index]
                    collected[index] = moved if held is None else held.add_(moved)
            for parameter, gradient in zip(
                self.trainable_params, collected, strict=True
            ):
                if gradient is None:
                    continue
                if parameter.grad is None:
                    parameter.grad = gradient
                else:
                    parameter.grad.add_(gradient)
            for out in replica_outs:
                for name, ids, grads in out.pop("sparse_engram_grads", ()):
                    self._sparse_table_by_name[name].record_sparse_grad(
                        ids.to(primary_device), grads.to(primary_device)
                    )
        synchronize(primary_device)
        finished = time.perf_counter()
        all_computed = max(
            [primary_finished, *(out["finished_at"] for out in replica_outs)]
        )
        timings = {
            "performance/weight_publish_seconds": published - started,
            "performance/primary_compute_seconds": primary_finished - published,
            "performance/replica_compute_seconds": max(
                (out["compute_seconds"] for out in replica_outs), default=0.0
            ),
            # Time finished devices spent waiting for the slowest one, summed.
            "performance/device_wait_seconds": sum(
                max(0.0, all_computed - out["finished_at"]) for out in replica_outs
            )
            + (all_computed - primary_finished),
            "performance/gradient_merge_seconds": finished - all_computed,
        }
        return primary_out, replica_outs, timings

    def close(self) -> None:
        stop_replica_processes(self.replicas)
        self.replicas = []
