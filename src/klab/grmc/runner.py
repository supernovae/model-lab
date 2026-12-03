"""Unified opt-in GRMC periodic telemetry runner for static micro-batches."""

from __future__ import annotations

import os
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn

from klab.grmc.compartmentalization import (
    CompartmentalizationMetrics,
    evaluate_compartmentalization,
    permute_engram_token_ids,
)
from klab.grmc.config import GRMCProbeConfig
from klab.grmc.grad_bottleneck import (
    HeadGradientMetrics,
    measure_head_gradient_survival,
)
from klab.grmc.memory_health import (
    MemoryHealthMetrics,
    PKMSlotHealthTracker,
    gsnr_slice_batches,
    measure_memory_health,
)
from klab.grmc.probe_data import (
    ALGORITHMIC_BINDING_PATH,
    FACTUAL_CLOZE_PATH,
    build_static_probe_batch,
    generate_algorithmic_binding_items,
    generate_factual_cloze_items,
    load_probe_jsonl,
)
from klab.grmc.rankme import BusRankMetrics, measure_bus_effective_ranks
from klab.model.ultramem_v2 import sparse_row_adagrad_pools


class GRMCProbeSnapshot(BaseModel):
    """Complete GRMC telemetry reading at one ``probe_interval`` boundary."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    step: int
    tokens_seen: int
    compartmentalization: CompartmentalizationMetrics
    bus_rank: BusRankMetrics
    head_gradient: HeadGradientMetrics
    memory_health: MemoryHealthMetrics

    def to_scalar_metrics(self, prefix: str = "grmc") -> dict[str, float]:
        merged: dict[str, float] = {}
        merged.update(self.compartmentalization.to_scalar_metrics(prefix=prefix))
        merged.update(self.bus_rank.to_scalar_metrics(prefix=prefix))
        merged.update(self.head_gradient.to_scalar_metrics(prefix=prefix))
        merged.update(self.memory_health.to_scalar_metrics(prefix=prefix))
        return merged


@contextmanager
def _shared_pool_inputs(model: nn.Module) -> Iterator[None]:
    """Run sharded ``UltraMemV2ValuePool``s in shared-input mode during synchronized probes."""
    saved: list[tuple[Any, bool]] = []
    for _, pool in sparse_row_adagrad_pools(model):
        saved.append((pool, bool(pool.shared_inputs)))
        pool.shared_inputs = True
    try:
        yield
    finally:
        for pool, prev in saved:
            pool.shared_inputs = prev


def build_grmc_prefetch_bundles(
    model: nn.Module,
    tiered_store: Any,
    config: GRMCProbeConfig,
    algo_batch: tuple[Tensor, Tensor],
    fact_batch: tuple[Tensor, Tensor],
) -> dict[str, dict[str, Any]]:
    """Prefetch compact ``tiered_nvme`` Engram bundles for every GRMC probe forward."""
    from klab.model.engram_nvme import EngramLookaheadPrefetcher
    from klab.model.memory import TokenNgramMemory

    algo_in_cpu = algo_batch[0].detach().cpu()
    fact_in_cpu = fact_batch[0].detach().cpu()
    fact_tgt_cpu = fact_batch[1].detach().cpu()

    bound = int(getattr(getattr(model, "config", None), "vocab_size", 0) or 0)
    pad_id = 0
    for mod in model.modules():
        if isinstance(mod, TokenNgramMemory):
            if bound <= 0:
                bound = int(mod.vocab_size or mod.table_size)
            pad_id = int(mod.padding_token_id)
            break
    if bound <= 0:
        bound = max(
            16,
            int(max(algo_in_cpu.max().item(), fact_in_cpu.max().item())) + 1,
        )

    keys: list[str] = ["algo", "fact"]
    arrays = [algo_in_cpu.numpy(), fact_in_cpu.numpy()]
    if config.include_swapped_engram:
        swap_seed = config.seed + 98_654
        keys.extend(["algo_swap", "fact_swap"])
        arrays.append(
            permute_engram_token_ids(
                algo_in_cpu, bound=bound, pad_id=pad_id, swap_seed=swap_seed
            ).numpy()
        )
        arrays.append(
            permute_engram_token_ids(
                fact_in_cpu, bound=bound, pad_id=pad_id, swap_seed=swap_seed
            ).numpy()
        )
    for idx, (sub_in, _) in enumerate(
        gsnr_slice_batches(fact_in_cpu, fact_tgt_cpu, config.gsnr_microbatches)
    ):
        keys.append(f"sub_{idx}")
        arrays.append(sub_in.numpy())

    with EngramLookaheadPrefetcher(
        model,
        tiered_store,
        arrays,
        pin_memory=False,
        lookahead=False,
    ) as prefetcher:
        fetched = [prefetcher.get(i) for i in range(len(arrays))]
    return dict(zip(keys, fetched, strict=True))


def run_grmc_probe_batches(
    model: nn.Module,
    config: GRMCProbeConfig,
    algo_batch: tuple[Tensor, Tensor],
    fact_batch: tuple[Tensor, Tensor],
    *,
    step: int,
    tokens_seen: int,
    seq_len: int,
    slot_tracker: PKMSlotHealthTracker | None = None,
    prefetch_bundles: Mapping[str, dict[str, Any]] | None = None,
    device: torch.device | None = None,
) -> GRMCProbeSnapshot:
    """Execute all four GRMC micro-probes in lockstep on ``algo_batch`` and ``fact_batch``."""
    param = next(model.parameters(), None)
    target_dev = (
        device
        if device is not None
        else (param.device if param is not None else algo_batch[0].device)
    )
    if algo_batch[0].device != target_dev:
        algo_batch = (algo_batch[0].to(target_dev), algo_batch[1].to(target_dev))
    if fact_batch[0].device != target_dev:
        fact_batch = (fact_batch[0].to(target_dev), fact_batch[1].to(target_dev))

    with _shared_pool_inputs(model):
        comp = evaluate_compartmentalization(
            model,
            algo_batch,
            fact_batch,
            include_swapped_engram=config.include_swapped_engram,
            swap_seed=config.seed + 98_654,
            prefetch_bundles=prefetch_bundles,
        )
        bus_rank = measure_bus_effective_ranks(
            model,
            algo_batch[0],
            max_tokens=max(seq_len, int(algo_batch[0].numel())),
            prefetch_bundle=(
                prefetch_bundles.get("algo") if prefetch_bundles else None
            ),
        )
        head_grad = measure_head_gradient_survival(
            model,
            fact_batch[0],
            fact_batch[1],
            chunk_tokens=seq_len,
            prefetch_bundle=(
                prefetch_bundles.get("fact") if prefetch_bundles else None
            ),
        )
        mem_health = measure_memory_health(
            model,
            fact_batch[0],
            fact_batch[1],
            step=step,
            slot_tracker=slot_tracker,
            abstain_threshold=config.abstain_gate_threshold,
            sketch_dim=config.gsnr_sketch_dim,
            gsnr_microbatches=config.gsnr_microbatches,
            prefetch_bundles=prefetch_bundles,
        )
    return GRMCProbeSnapshot(
        step=step,
        tokens_seen=tokens_seen,
        compartmentalization=comp,
        bus_rank=bus_rank,
        head_gradient=head_grad,
        memory_health=mem_health,
    )


class GRMCProbeRunner:
    """Pre-packs fixed static ``[B, seq_len]`` probe batches once and runs on cadence."""

    def __init__(
        self,
        config: GRMCProbeConfig,
        *,
        vocab_size: int,
        max_seq_len: int,
        tokenizer: Any | None = None,
        device: torch.device | str = "cpu",
    ) -> None:
        self.config = config
        eff_seq_len = min(int(config.seq_len), int(max_seq_len))
        self.seq_len = eff_seq_len
        self.device = torch.device(device)
        self.slot_tracker = PKMSlotHealthTracker(
            window_steps=config.dead_slot_window_steps
        )
        self._current_step = 0
        self._suppress_slot_observer = False

        algo_items = (
            load_probe_jsonl(config.algorithmic_probe_path)
            if config.algorithmic_probe_path is not None
            else (
                load_probe_jsonl(ALGORITHMIC_BINDING_PATH)
                if ALGORITHMIC_BINDING_PATH.is_file()
                else generate_algorithmic_binding_items(count=32, seed=config.seed)
            )
        )
        fact_items = (
            load_probe_jsonl(config.factual_probe_path)
            if config.factual_probe_path is not None
            else (
                load_probe_jsonl(FACTUAL_CLOZE_PATH)
                if FACTUAL_CLOZE_PATH.is_file()
                else generate_factual_cloze_items(count=32, seed=config.seed + 689)
            )
        )

        self.algo_batch: tuple[Tensor, Tensor] = build_static_probe_batch(
            algo_items,
            vocab_size=vocab_size,
            seq_len=eff_seq_len,
            batch_size=config.batch_size,
            tokenizer=tokenizer,
            device=self.device,
        )
        self.fact_batch: tuple[Tensor, Tensor] = build_static_probe_batch(
            fact_items,
            vocab_size=vocab_size,
            seq_len=eff_seq_len,
            batch_size=config.batch_size,
            tokenizer=tokenizer,
            device=self.device,
        )

    def attach_slot_observers(self, model: nn.Module) -> None:
        """Bind async training-only diagnostic slot observers onto PKM value pools."""
        for _, pool in sparse_row_adagrad_pools(model):
            pool._slot_observer = (  # type: ignore[attr-defined]
                lambda topk_ids, p=pool: (
                    None
                    if self._suppress_slot_observer
                    else self.slot_tracker.record_slot_ids(
                        p, topk_ids, max(1, self._current_step)
                    )
                )
            )

    def save_state(self, path: Path, model: nn.Module) -> None:
        """Persist rolling PKM slot-tracker arrays outside checkpoints for resume."""
        pools = sparse_row_adagrad_pools(model)
        payload = {
            "version": 1,
            "current_step": int(self._current_step),
            "pools": self.slot_tracker.export_state(pools),
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        torch.save(payload, tmp)
        tmp.replace(path)

    def restore_state(self, path: Path, model: nn.Module) -> bool:
        """Restore rolling PKM slot-tracker arrays from a parent run sidecar."""
        if not path.is_file():
            return False
        payload = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(payload, dict):
            return False
        step_val = payload.get("current_step")
        if isinstance(step_val, int):
            self._current_step = step_val
        pools_state = payload.get("pools")
        if isinstance(pools_state, dict):
            self.slot_tracker.restore_state(
                sparse_row_adagrad_pools(model), pools_state
            )
        return True

    def notify_step(self, step: int) -> None:
        self._current_step = int(step)

    def should_run(self, step: int) -> bool:
        return bool(
            self.config.enabled and step > 0 and step % self.config.probe_interval == 0
        )

    def evaluate(
        self,
        model: nn.Module,
        *,
        step: int,
        tokens_seen: int,
        prefetch_bundles: Mapping[str, dict[str, Any]] | None = None,
    ) -> GRMCProbeSnapshot:
        """Execute all four GRMC micro-probes on the fixed static probe batches."""
        self._current_step = int(step)
        param = next(model.parameters(), None)
        target_dev = param.device if param is not None else self.device
        if self.algo_batch[0].device != target_dev:
            self.algo_batch = (
                self.algo_batch[0].to(target_dev),
                self.algo_batch[1].to(target_dev),
            )
            self.fact_batch = (
                self.fact_batch[0].to(target_dev),
                self.fact_batch[1].to(target_dev),
            )

        self._suppress_slot_observer = True
        try:
            return run_grmc_probe_batches(
                model,
                self.config,
                self.algo_batch,
                self.fact_batch,
                step=step,
                tokens_seen=tokens_seen,
                seq_len=self.seq_len,
                slot_tracker=self.slot_tracker,
                prefetch_bundles=prefetch_bundles,
                device=target_dev,
            )
        finally:
            self._suppress_slot_observer = False
