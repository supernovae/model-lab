"""Compartmentalization Delta & Selective Specificity Index (SSI) probe suite.

Evaluates fixed deterministic algorithmic-binding and factual-cloze micro-batches
under surgical forward-only memory interventions (``full``, ``zero_engram``,
``zero_all_memory``, and ``swapped_engram_shard``) inside ``torch.no_grad()`` and
``torch.compiler.disable()`` so training ``torch.compile`` graphs are never
recompiled or invalidated.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from typing import Any, Literal

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn
from torch.nn import functional as F

MemoryInterventionMode = (
    Literal["full", "zero_engram", "zero_all_memory", "swapped_engram_shard"] | str
)


def parse_memory_intervention_mode(mode: str) -> tuple[str, int | None]:
    """Validate and parse a memory intervention mode (including ``zero_engram_site:<idx>``)."""
    if mode in {"full", "zero_engram", "zero_all_memory", "swapped_engram_shard"}:
        return mode, None
    if mode.startswith("zero_engram_site:"):
        raw = mode.split(":", 1)[1]
        if raw.isascii() and raw.isdigit():
            return "zero_engram_site", int(raw)
    raise ValueError(f"unsupported memory intervention mode: {mode!r}")


class CompartmentalizationMetrics(BaseModel):
    """Structured compartmentalization losses, accuracies, deltas, and SSI."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    loss_algo_full: float
    loss_algo_zero_engram: float
    loss_algo_no_mem: float
    loss_algo_swapped_engram: float | None = None

    loss_fact_full: float
    loss_fact_zero_engram: float
    loss_fact_no_mem: float
    loss_fact_swapped_engram: float | None = None

    acc_algo_full: float
    acc_algo_zero_engram: float
    acc_algo_no_mem: float
    acc_algo_swapped_engram: float | None = None

    acc_fact_full: float
    acc_fact_zero_engram: float
    acc_fact_no_mem: float
    acc_fact_swapped_engram: float | None = None

    delta_algo: float
    delta_fact: float
    delta_algo_engram: float
    delta_fact_engram: float
    ssi: float

    def to_scalar_metrics(self, prefix: str = "grmc") -> dict[str, float]:
        out: dict[str, float] = {
            f"{prefix}/loss_algo_full": self.loss_algo_full,
            f"{prefix}/loss_algo_zero_engram": self.loss_algo_zero_engram,
            f"{prefix}/loss_algo_no_mem": self.loss_algo_no_mem,
            f"{prefix}/loss_fact_full": self.loss_fact_full,
            f"{prefix}/loss_fact_zero_engram": self.loss_fact_zero_engram,
            f"{prefix}/loss_fact_no_mem": self.loss_fact_no_mem,
            f"{prefix}/acc_algo_full": self.acc_algo_full,
            f"{prefix}/acc_algo_no_mem": self.acc_algo_no_mem,
            f"{prefix}/acc_fact_full": self.acc_fact_full,
            f"{prefix}/acc_fact_no_mem": self.acc_fact_no_mem,
            f"{prefix}/delta_algo": self.delta_algo,
            f"{prefix}/delta_fact": self.delta_fact,
            f"{prefix}/ssi": self.ssi,
        }
        if self.loss_algo_swapped_engram is not None:
            out[f"{prefix}/loss_algo_swapped_engram"] = self.loss_algo_swapped_engram
        if self.loss_fact_swapped_engram is not None:
            out[f"{prefix}/loss_fact_swapped_engram"] = self.loss_fact_swapped_engram
        if self.acc_algo_swapped_engram is not None:
            out[f"{prefix}/acc_algo_swapped_engram"] = self.acc_algo_swapped_engram
        if self.acc_fact_swapped_engram is not None:
            out[f"{prefix}/acc_fact_swapped_engram"] = self.acc_fact_swapped_engram
        return out


def _is_engram_module(name: str, module: nn.Module) -> bool:
    cls_name = type(module).__name__
    if cls_name in {"TokenNgramMemory", "ByteNgramMemory"}:
        return True
    leaf = name.rsplit(".", 1)[-1]
    return bool(
        getattr(module, "_is_engram_memory", False)
        or (leaf in {"engram", "memory"} and not isinstance(module, nn.ModuleDict))
    )


def _is_pkm_module(name: str, module: nn.Module) -> bool:
    cls_name = type(module).__name__
    if cls_name == "UltraMemV2FFN":
        return True
    leaf = name.rsplit(".", 1)[-1]
    return bool(getattr(module, "_is_pkm_memory", False) or leaf == "pkm")


@contextmanager
def eager_uncompiled_blocks(model: nn.Module) -> Iterator[None]:
    """Temporarily unwrap ``torch.compile`` block methods so probe shapes never recompile."""
    restorations: list[tuple[Any, str, Any]] = []
    blocks = list(getattr(model, "blocks", ()))
    mtp = getattr(model, "mtp", None)
    if mtp is not None and hasattr(mtp, "block"):
        blocks.append(mtp.block)
    try:
        for blk in blocks:
            for attr in (
                "forward",
                "forward_with_aux",
                "_attention_subblock",
                "_ffn_subblock",
            ):
                fn = getattr(blk, attr, None)
                orig = getattr(fn, "_torchdynamo_orig_callable", None)
                if callable(orig):
                    restorations.append((blk, attr, fn))
                    setattr(blk, attr, orig)
        yield
    finally:
        for blk, attr, compiled_fn in restorations:
            setattr(blk, attr, compiled_fn)


def permute_engram_token_ids(
    ids: Tensor,
    *,
    bound: int,
    pad_id: int = 0,
    swap_seed: int = 99991,
) -> Tensor:
    """Deterministic zero-copy token ID permutation preserving ``pad_id``."""
    scrambled = (ids * 1_000_003 + int(swap_seed)) % max(2, int(bound))
    return torch.where(ids == int(pad_id), ids, scrambled)


@contextmanager
def memory_intervention(
    model: nn.Module,
    mode: MemoryInterventionMode = "full",
    *,
    swap_seed: int = 99991,
    swap_weights: Mapping[str, Tensor] | None = None,
) -> Iterator[None]:
    """Context manager executing ``model`` under a reversible memory ablation.

    Modes:
    - ``full``: unmodified model forward (with Dynamo disabled so static probe
      batches never trigger ``torch.compile`` recompilation).
    - ``zero_engram``: zeros additive Engram memory contributions while keeping
      both the dense trunk and PKM fast-weight operators active.
    - ``zero_all_memory``: zeros both Engram and PKM contributions, isolating
      the pure dense trunk (attention + SwiGLU).
    - ``zero_engram_site:<idx>``: zeros only the Engram site injected after
      decoder block ``<idx>``, leaving all other Engram sites and the dense trunk
      intact.
    - ``swapped_engram_shard``: either swaps explicit Engram table tensors from
      ``swap_weights`` or applies a zero-copy deterministic address-shard
      permutation so every n-gram reads an unrelated trained Engram row with
      matched embedding norm statistics.
    """
    base_mode, target_site = parse_memory_intervention_mode(mode)

    handles: list[torch.utils.hooks.RemovableHandle] = []
    saved_weights: list[tuple[nn.Parameter, Tensor]] = []
    saved_flags: list[tuple[nn.Module, str, Any]] = []
    saved_overrides: list[tuple[nn.Module, str, bool, Any]] = []

    with ExitStack() as stack:
        stack.enter_context(torch.no_grad())
        stack.enter_context(eager_uncompiled_blocks(model))
        try:
            if base_mode == "zero_engram_site":
                assert target_site is not None
                cfg = getattr(model, "config", None)
                configured_sites = (
                    tuple(getattr(cfg, "memory_block_sites", ()))
                    if cfg is not None
                    else ()
                )
                if cfg is not None and target_site not in configured_sites:
                    raise ValueError(
                        f"Engram site {target_site} not in configured memory_block_sites {configured_sites}"
                    )
                if (
                    hasattr(model, "bypass_engram_sites")
                    and not model.training
                    and getattr(cfg, "memory", None) == "ngram"
                ):
                    saved_flags.append(
                        (model, "bypass_engram_sites", model.bypass_engram_sites)
                    )
                    model.bypass_engram_sites = model.bypass_engram_sites | {
                        target_site
                    }  # type: ignore[assignment]
                primary_site = configured_sites[0] if configured_sites else None
                target_names: set[str] = {f"extra_memories.{target_site}"}
                if primary_site == target_site:
                    target_names.add("memory")
                matched_site = False
                for name, module in model.named_modules():
                    if name not in target_names or not _is_engram_module(name, module):
                        continue
                    matched_site = True

                    def _passthrough_site(
                        _mod: nn.Module, inputs: tuple[Any, ...], output: Any
                    ) -> Any:
                        if (
                            inputs
                            and isinstance(inputs[0], Tensor)
                            and isinstance(output, Tensor)
                            and output.shape == inputs[0].shape
                        ):
                            return inputs[0]
                        if isinstance(output, Tensor):
                            return torch.zeros_like(output)
                        return output

                    handles.append(module.register_forward_hook(_passthrough_site))
                    if callable(getattr(module, "forward_last", None)):
                        had_instance_attr = "forward_last" in module.__dict__
                        prev_fn = (
                            module.__dict__["forward_last"]
                            if had_instance_attr
                            else None
                        )
                        saved_overrides.append(
                            (module, "forward_last", had_instance_attr, prev_fn)
                        )

                        def _passthrough_site_last(
                            hidden: Tensor,
                            history_ids: Tensor,
                            convolution_history: Tensor | None = None,
                        ) -> tuple[Tensor, Tensor | None]:
                            del history_ids
                            return hidden, convolution_history

                        module.forward_last = _passthrough_site_last  # type: ignore[method-assign]
                if not matched_site and not saved_flags:
                    raise ValueError(
                        f"Engram site {target_site} matched no Engram module on {type(model).__name__}"
                    )

            if base_mode in {"zero_engram", "zero_all_memory"}:
                if (
                    hasattr(model, "bypass_engram")
                    and not model.training
                    and getattr(getattr(model, "config", None), "memory", None)
                    == "ngram"
                ):
                    saved_flags.append((model, "bypass_engram", model.bypass_engram))
                    model.bypass_engram = True  # type: ignore[assignment]
                for name, module in model.named_modules():
                    if not name or not _is_engram_module(name, module):
                        continue

                    def _passthrough_engram(
                        _mod: nn.Module, inputs: tuple[Any, ...], output: Any
                    ) -> Any:
                        # TokenNgramMemory / ByteNgramMemory take (hidden, ...)
                        # and return updated_hidden = hidden + gate * val.
                        if (
                            inputs
                            and isinstance(inputs[0], Tensor)
                            and isinstance(output, Tensor)
                            and output.shape == inputs[0].shape
                        ):
                            return inputs[0]
                        if isinstance(output, Tensor):
                            return torch.zeros_like(output)
                        return output

                    handles.append(module.register_forward_hook(_passthrough_engram))
                    if callable(getattr(module, "forward_last", None)):
                        had_instance_attr = "forward_last" in module.__dict__
                        prev_fn = (
                            module.__dict__["forward_last"]
                            if had_instance_attr
                            else None
                        )
                        saved_overrides.append(
                            (module, "forward_last", had_instance_attr, prev_fn)
                        )

                        def _passthrough_forward_last(
                            hidden: Tensor,
                            history_ids: Tensor,
                            convolution_history: Tensor | None = None,
                        ) -> tuple[Tensor, Tensor | None]:
                            del history_ids
                            return hidden, convolution_history

                        module.forward_last = _passthrough_forward_last  # type: ignore[method-assign]

            if base_mode == "zero_all_memory":
                for name, module in model.named_modules():
                    if not name or not _is_pkm_module(name, module):
                        continue
                    if hasattr(module, "_zero_pkm_branch"):
                        saved_flags.append(
                            (module, "_zero_pkm_branch", module._zero_pkm_branch)
                        )
                        module._zero_pkm_branch = True  # type: ignore[assignment]
                        continue
                    if (
                        hasattr(module, "gate")
                        and hasattr(module, "up")
                        and hasattr(module, "down")
                    ):
                        # UltraMemV2FFN: evaluate only the dense SwiGLU trunk branch
                        # by temporarily zeroing the memory gate output.
                        mem_gate = getattr(module, "mem_gate", None)
                        if isinstance(mem_gate, nn.Module):
                            handles.append(
                                mem_gate.register_forward_hook(
                                    lambda _m, _in, out: torch.zeros_like(out)
                                )
                            )
                            continue
                    handles.append(
                        module.register_forward_hook(
                            lambda _m, _in, out: (
                                torch.zeros_like(out)
                                if isinstance(out, Tensor)
                                else out
                            )
                        )
                    )

            if base_mode == "swapped_engram_shard":
                if hasattr(model, "_cache_owner"):
                    saved_flags.append((model, "_cache_owner", model._cache_owner))
                    model._cache_owner = object()
                if swap_weights:
                    param_map = dict(model.named_parameters())
                    for key, replacement in swap_weights.items():
                        if key in param_map:
                            param = param_map[key]
                            saved_weights.append((param, param.data.clone()))
                            param.data.copy_(
                                replacement.to(device=param.device, dtype=param.dtype)
                            )
                else:
                    for name, module in model.named_modules():
                        if not name or not _is_engram_module(name, module):
                            continue

                        def _permute_engram_addresses(
                            mod: nn.Module, args: tuple[Any, ...]
                        ) -> tuple[Any, ...] | None:
                            if len(args) < 2 or not isinstance(args[1], Tensor):
                                return None
                            ids = args[1]
                            if ids.dtype not in {
                                torch.int32,
                                torch.int64,
                            }:
                                return None
                            bound = int(
                                getattr(mod, "vocab_size", None)
                                or getattr(mod, "table_size", None)
                                or max(16, int(ids.max().item()) + 1)
                            )
                            pad_id = int(getattr(mod, "padding_token_id", 0))
                            scrambled = permute_engram_token_ids(
                                ids,
                                bound=bound,
                                pad_id=pad_id,
                                swap_seed=swap_seed,
                            )
                            return (args[0], scrambled, *args[2:])

                        handles.append(
                            module.register_forward_pre_hook(_permute_engram_addresses)
                        )
                        if callable(getattr(module, "forward_last", None)):
                            had_instance_attr = "forward_last" in module.__dict__
                            orig_fn = module.forward_last
                            prev_fn = (
                                module.__dict__["forward_last"]
                                if had_instance_attr
                                else None
                            )
                            saved_overrides.append(
                                (module, "forward_last", had_instance_attr, prev_fn)
                            )

                            def _make_permuted_forward_last(
                                mod: nn.Module, fn: Any
                            ) -> Any:
                                def _permuted_forward_last(
                                    hidden: Tensor,
                                    history_ids: Tensor,
                                    convolution_history: Tensor | None = None,
                                ) -> tuple[Tensor, Tensor | None]:
                                    bound = int(
                                        getattr(mod, "vocab_size", None)
                                        or getattr(mod, "table_size", None)
                                        or max(16, int(history_ids.max().item()) + 1)
                                    )
                                    pad_id = int(getattr(mod, "padding_token_id", 0))
                                    scrambled = permute_engram_token_ids(
                                        history_ids,
                                        bound=bound,
                                        pad_id=pad_id,
                                        swap_seed=swap_seed,
                                    )
                                    return fn(hidden, scrambled, convolution_history)

                                return _permuted_forward_last

                            module.forward_last = _make_permuted_forward_last(
                                module, orig_fn
                            )  # type: ignore[method-assign]
            yield
        finally:
            for handle in handles:
                handle.remove()
            for mod, attr, had_instance_attr, prev_fn in reversed(saved_overrides):
                if had_instance_attr:
                    setattr(mod, attr, prev_fn)
                elif attr in mod.__dict__:
                    delattr(mod, attr)
            for mod, attr, prev in reversed(saved_flags):
                setattr(mod, attr, prev)
            for param, original in saved_weights:
                param.data.copy_(original)


@torch.compiler.disable
def _forward_logits(model: nn.Module, input_ids: Tensor) -> Tensor:
    out = model(input_ids)
    if isinstance(out, tuple):
        return out[0]
    if hasattr(out, "logits"):
        return out.logits
    if not isinstance(out, Tensor):
        raise TypeError(f"expected Tensor logits from model, got {type(out).__name__}")
    return out


@torch.no_grad()
def _score_probe_batch(
    model: nn.Module,
    input_ids: Tensor,
    targets: Tensor,
    *,
    prefetch_bundle: dict[str, Any] | None = None,
) -> tuple[float, float]:
    from klab.model.engram_nvme import engram_prefetch_context

    with engram_prefetch_context(prefetch_bundle):
        logits = _forward_logits(model, input_ids)
    flat_logits = logits.reshape(-1, logits.shape[-1]).float()
    flat_targets = targets.reshape(-1)
    valid = flat_targets != -100
    if not bool(valid.any()):
        raise ValueError("compartmentalization probe batch has no valid targets")
    scored_logits = flat_logits[valid]
    scored_targets = flat_targets[valid]
    loss = float(
        F.cross_entropy(scored_logits, scored_targets, reduction="mean").item()
    )
    preds = scored_logits.argmax(dim=-1)
    acc = float((preds == scored_targets).float().mean().item())
    return loss, acc


@torch.no_grad()
def evaluate_compartmentalization(
    model: nn.Module,
    algo_batch: tuple[Tensor, Tensor],
    fact_batch: tuple[Tensor, Tensor],
    *,
    include_swapped_engram: bool = True,
    swap_seed: int = 99991,
    swap_weights: Mapping[str, Tensor] | None = None,
    prefetch_bundles: Mapping[str, dict[str, Any]] | None = None,
) -> CompartmentalizationMetrics:
    """Evaluate algorithmic vs. factual loss deltas across surgical memory modes."""
    was_training = model.training
    model.eval()
    algo_bnd = prefetch_bundles.get("algo") if prefetch_bundles else None
    fact_bnd = prefetch_bundles.get("fact") if prefetch_bundles else None
    algo_swap_bnd = (
        prefetch_bundles.get("algo_swap", algo_bnd) if prefetch_bundles else None
    )
    fact_swap_bnd = (
        prefetch_bundles.get("fact_swap", fact_bnd) if prefetch_bundles else None
    )
    try:
        algo_in, algo_tgt = algo_batch
        fact_in, fact_tgt = fact_batch

        with memory_intervention(model, "full"):
            loss_algo_full, acc_algo_full = _score_probe_batch(
                model, algo_in, algo_tgt, prefetch_bundle=algo_bnd
            )
            loss_fact_full, acc_fact_full = _score_probe_batch(
                model, fact_in, fact_tgt, prefetch_bundle=fact_bnd
            )

        with memory_intervention(model, "zero_engram"):
            loss_algo_ze, acc_algo_ze = _score_probe_batch(
                model, algo_in, algo_tgt, prefetch_bundle=algo_bnd
            )
            loss_fact_ze, acc_fact_ze = _score_probe_batch(
                model, fact_in, fact_tgt, prefetch_bundle=fact_bnd
            )

        with memory_intervention(model, "zero_all_memory"):
            loss_algo_nm, acc_algo_nm = _score_probe_batch(
                model, algo_in, algo_tgt, prefetch_bundle=algo_bnd
            )
            loss_fact_nm, acc_fact_nm = _score_probe_batch(
                model, fact_in, fact_tgt, prefetch_bundle=fact_bnd
            )

        loss_algo_sw: float | None = None
        acc_algo_sw: float | None = None
        loss_fact_sw: float | None = None
        acc_fact_sw: float | None = None
        if include_swapped_engram:
            with memory_intervention(
                model,
                "swapped_engram_shard",
                swap_seed=swap_seed,
                swap_weights=swap_weights,
            ):
                loss_algo_sw, acc_algo_sw = _score_probe_batch(
                    model, algo_in, algo_tgt, prefetch_bundle=algo_swap_bnd
                )
                loss_fact_sw, acc_fact_sw = _score_probe_batch(
                    model, fact_in, fact_tgt, prefetch_bundle=fact_swap_bnd
                )

        delta_algo = loss_algo_nm - loss_algo_full
        delta_fact = loss_fact_nm - loss_fact_full
        delta_algo_engram = loss_algo_ze - loss_algo_full
        delta_fact_engram = loss_fact_ze - loss_fact_full
        ssi = delta_fact - delta_algo

        return CompartmentalizationMetrics(
            loss_algo_full=loss_algo_full,
            loss_algo_zero_engram=loss_algo_ze,
            loss_algo_no_mem=loss_algo_nm,
            loss_algo_swapped_engram=loss_algo_sw,
            loss_fact_full=loss_fact_full,
            loss_fact_zero_engram=loss_fact_ze,
            loss_fact_no_mem=loss_fact_nm,
            loss_fact_swapped_engram=loss_fact_sw,
            acc_algo_full=acc_algo_full,
            acc_algo_zero_engram=acc_algo_ze,
            acc_algo_no_mem=acc_algo_nm,
            acc_algo_swapped_engram=acc_algo_sw,
            acc_fact_full=acc_fact_full,
            acc_fact_zero_engram=acc_fact_ze,
            acc_fact_no_mem=acc_fact_nm,
            acc_fact_swapped_engram=acc_fact_sw,
            delta_algo=delta_algo,
            delta_fact=delta_fact,
            delta_algo_engram=delta_algo_engram,
            delta_fact_engram=delta_fact_engram,
            ssi=ssi,
        )
    finally:
        model.train(was_training)
