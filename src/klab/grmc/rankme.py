"""Representation Effective Rank (RankMe) on ``working_bus`` vs ``memory_bus``.

Computes singular-value Shannon entropy effective rank
``erank(Z) = exp(-sum_i p_i log(p_i))``, ``p_i = sigma_i / ||sigma||_1``
(Roy & Vetterli 2007; Garrido et al., ICML 2023) separately on the dense
``working_bus`` stream and the sparse ``memory_bus`` stream to catch silent
representation collapse early in training.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn
from torch.nn import functional as F

from klab.grmc.compartmentalization import (
    _is_engram_module,
    _is_pkm_module,
    eager_uncompiled_blocks,
)


class BusRankMetrics(BaseModel):
    """Effective rank readings for ``working_bus``, ``memory_bus``, and combined state."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hidden_dim: int
    sampled_tokens: int
    erank_working: float
    erank_working_ratio: float
    erank_memory: float | None = None
    erank_memory_ratio: float | None = None
    erank_combined: float

    def to_scalar_metrics(self, prefix: str = "grmc") -> dict[str, float]:
        out: dict[str, float] = {
            f"{prefix}/erank_working": self.erank_working,
            f"{prefix}/erank_working_ratio": self.erank_working_ratio,
            f"{prefix}/erank_combined": self.erank_combined,
        }
        if self.erank_memory is not None:
            out[f"{prefix}/erank_memory"] = self.erank_memory
        if self.erank_memory_ratio is not None:
            out[f"{prefix}/erank_memory_ratio"] = self.erank_memory_ratio
        return out


@torch.no_grad()
def effective_rank(
    states: Tensor,
    *,
    center: bool = False,
    max_tokens: int = 512,
    eps: float = 1e-12,
) -> float:
    """Compute singular-value Shannon entropy effective rank of ``[..., D]`` states."""
    if states.ndim < 2:
        raise ValueError("states must have at least 2 dimensions [tokens, width]")
    flat = states.reshape(-1, states.shape[-1]).detach().float()
    if flat.shape[0] == 0 or flat.shape[1] == 0:
        return 0.0
    if flat.shape[0] > max_tokens:
        stride = max(1, flat.shape[0] // max_tokens)
        flat = flat[::stride][:max_tokens]
    if not bool(torch.isfinite(flat).all()):
        return 0.0
    if center and flat.shape[0] > 1:
        flat = flat - flat.mean(dim=0, keepdim=True)
    # Run SVD in FP32 on CPU when needed for backend portability (e.g. XPU/MPS).
    matrix = flat.cpu() if flat.device.type not in {"cpu", "cuda"} else flat
    singular = torch.linalg.svdvals(matrix)
    singular = singular.clamp_min(0.0)
    total = float(singular.sum().item())
    if total <= eps or not math.isfinite(total):
        return 0.0
    probs = singular / total
    nonzero = probs > eps
    entropy = -float((probs[nonzero] * probs[nonzero].log()).sum().item())
    return float(math.exp(entropy))


@torch.no_grad()
@torch.compiler.disable
def measure_bus_effective_ranks(
    model: nn.Module,
    input_ids: Tensor,
    *,
    valid_mask: Tensor | None = None,
    max_tokens: int = 512,
    prefetch_bundle: dict[str, Any] | None = None,
) -> BusRankMetrics:
    """Capture ``working_bus`` and ``memory_bus`` subspaces in one static forward."""
    from klab.model.engram_nvme import engram_prefetch_context

    was_training = model.training
    model.eval()
    handles: list[torch.utils.hooks.RemovableHandle] = []
    memory_deltas: list[Tensor] = []
    final_pre_head: list[Tensor] = []
    pkm_gate_caches: dict[int, Tensor] = {}
    has_memory_modules = False

    try:
        with eager_uncompiled_blocks(model):
            # 1. Hook Engram modules to capture exact (updated - input_hidden) deltas
            for name, module in model.named_modules():
                if not name:
                    continue
                if _is_engram_module(name, module):
                    has_memory_modules = True

                    def _capture_engram_delta(
                        _mod: nn.Module, inputs: tuple[Any, ...], output: Any
                    ) -> None:
                        if (
                            inputs
                            and isinstance(inputs[0], Tensor)
                            and isinstance(output, Tensor)
                            and inputs[0].shape == output.shape
                        ):
                            memory_deltas.append((output - inputs[0]).detach())
                        elif isinstance(output, Tensor):
                            memory_deltas.append(output.detach())

                    handles.append(module.register_forward_hook(_capture_engram_delta))

                elif _is_pkm_module(name, module):
                    has_memory_modules = True
                    mem_gate = getattr(module, "mem_gate", None)
                    val_expand = getattr(module, "val_expand", None)
                    if isinstance(mem_gate, nn.Module) and isinstance(
                        val_expand, nn.Module
                    ):
                        mod_key = id(module)

                        def _capture_gate(
                            _m: nn.Module,
                            _in: tuple[Any, ...],
                            out: Any,
                            *,
                            key: int = mod_key,
                        ) -> None:
                            if isinstance(out, Tensor):
                                pkm_gate_caches[key] = F.silu(out.detach())

                        def _capture_expand(
                            _m: nn.Module,
                            _in: tuple[Any, ...],
                            out: Any,
                            *,
                            key: int = mod_key,
                        ) -> None:
                            gate_act = pkm_gate_caches.pop(key, None)
                            if gate_act is not None and isinstance(out, Tensor):
                                memory_deltas.append((gate_act * out.detach()).detach())

                        handles.append(mem_gate.register_forward_hook(_capture_gate))
                        handles.append(
                            val_expand.register_forward_hook(_capture_expand)
                        )
                    else:
                        handles.append(
                            module.register_forward_hook(
                                lambda _m, _in, out: (
                                    memory_deltas.append(out.detach())
                                    if isinstance(out, Tensor)
                                    else None
                                )
                            )
                        )

            # 2. Hook pre-output norm / final trunk state to capture combined residual
            norm_mod = getattr(model, "norm", None)
            output_mod = getattr(model, "output_down", None) or getattr(
                model, "output", None
            )
            if isinstance(norm_mod, nn.Module):
                handles.append(
                    norm_mod.register_forward_pre_hook(
                        lambda _m, args: (
                            final_pre_head.append(args[0].detach())
                            if args and isinstance(args[0], Tensor)
                            else None
                        )
                    )
                )
            elif isinstance(output_mod, nn.Module):
                handles.append(
                    output_mod.register_forward_pre_hook(
                        lambda _m, args: (
                            final_pre_head.append(args[0].detach())
                            if args and isinstance(args[0], Tensor)
                            else None
                        )
                    )
                )

            with engram_prefetch_context(prefetch_bundle):
                out = model(input_ids)

        # Support explicit dual-bus models if exposed directly as attributes
        explicit_working = getattr(model, "last_working_bus", None)
        explicit_memory = getattr(model, "last_memory_bus", None)

        if isinstance(explicit_working, Tensor):
            working_states = explicit_working.detach()
            memory_states = (
                explicit_memory.detach()
                if isinstance(explicit_memory, Tensor)
                else None
            )
            combined_states = (
                working_states + memory_states
                if memory_states is not None
                else working_states
            )
        else:
            if final_pre_head:
                combined_states = final_pre_head[-1]
            elif isinstance(out, Tensor):
                combined_states = out.detach()
            elif isinstance(out, tuple) and isinstance(out[0], Tensor):
                combined_states = out[0].detach()
            else:
                raise RuntimeError("could not capture hidden states for RankMe")

            sub_cfg = getattr(getattr(model, "config", None), "subspace_bus", None)
            if sub_cfg is not None and getattr(sub_cfg, "enabled", False):
                d_mem = sub_cfg.memory_dim(int(combined_states.shape[-1]))
                d_work = int(combined_states.shape[-1]) - d_mem
                working_states = combined_states[..., :d_work]
                memory_states = combined_states[..., d_work:]
            else:
                matching_deltas = [
                    d for d in memory_deltas if d.shape == combined_states.shape
                ]
                if matching_deltas:
                    memory_states = torch.stack(matching_deltas, dim=0).sum(dim=0)
                    working_states = combined_states - memory_states
                else:
                    memory_states = (
                        torch.zeros_like(combined_states)
                        if has_memory_modules
                        else None
                    )
                    working_states = combined_states

        work_dim = int(working_states.shape[-1])
        comb_dim = int(combined_states.shape[-1])
        mem_dim = int(memory_states.shape[-1]) if memory_states is not None else 0
        if valid_mask is not None:
            mask_flat = valid_mask.reshape(-1).bool()
            if bool(mask_flat.any()):
                working_flat = working_states.reshape(-1, work_dim)[mask_flat]
                combined_flat = combined_states.reshape(-1, comb_dim)[mask_flat]
                memory_flat = (
                    memory_states.reshape(-1, mem_dim)[mask_flat]
                    if memory_states is not None
                    else None
                )
            else:
                working_flat = working_states.reshape(-1, work_dim)
                combined_flat = combined_states.reshape(-1, comb_dim)
                memory_flat = (
                    memory_states.reshape(-1, mem_dim)
                    if memory_states is not None
                    else None
                )
        else:
            working_flat = working_states.reshape(-1, work_dim)
            combined_flat = combined_states.reshape(-1, comb_dim)
            memory_flat = (
                memory_states.reshape(-1, mem_dim)
                if memory_states is not None
                else None
            )

        sampled_tokens = min(int(working_flat.shape[0]), max_tokens)
        work_cap = (
            float(max(1, min(work_dim, sampled_tokens)))
            if sampled_tokens > 0
            else float(max(1, work_dim))
        )
        er_work = effective_rank(working_flat, max_tokens=max_tokens)
        er_comb = effective_rank(combined_flat, max_tokens=max_tokens)
        er_mem: float | None = None
        er_mem_ratio: float | None = None
        if memory_flat is not None:
            mem_cap = (
                float(max(1, min(mem_dim, sampled_tokens)))
                if sampled_tokens > 0
                else float(max(1, mem_dim))
            )
            er_mem = effective_rank(memory_flat, max_tokens=max_tokens)
            er_mem_ratio = er_mem / mem_cap

        return BusRankMetrics(
            hidden_dim=comb_dim,
            sampled_tokens=sampled_tokens,
            erank_working=er_work,
            erank_working_ratio=er_work / work_cap,
            erank_memory=er_mem,
            erank_memory_ratio=er_mem_ratio,
            erank_combined=er_comb,
        )
    finally:
        for handle in handles:
            handle.remove()
        model.train(was_training)
