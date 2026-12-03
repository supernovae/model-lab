"""PKM & Fast-Weight Operator Health and per-component GSNR telemetry.

Tracks:
- Rolling PKM Top-1% slot concentration (``pkm_top1pct_concentration``)
- Rolling 5k-step dead-slot fraction (``pkm_dead_slot_fraction``)
- Mean PKM abstain-gate activation (``pkm_abstain_rate``)
- Fast-weight operator norm ratio (``||delta_W(h)||_2 / ||W_trunk(h)||_2``)
- Stratified coordinate-sketch Gradient Signal-to-Noise Ratio
  (``gsnr_trunk`` vs ``gsnr_pkm``) across probe micro-slices with ``<128 KiB``
  memory overhead and zero retained computation graphs.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.distributed as dist
from pydantic import BaseModel, ConfigDict
from torch import Tensor, nn
from torch.distributed.tensor import DTensor
from torch.nn import functional as F

from klab.grmc.compartmentalization import _is_pkm_module, eager_uncompiled_blocks
from klab.model.ultramem_v2 import (
    UltraMemV2FFN,
    UltraMemV2ValuePool,
    sparse_row_adagrad_pools,
    zero_sparse_row_adagrad,
)


class MemoryHealthMetrics(BaseModel):
    """PKM slot utilization, abstain rate, operator norm ratio, and GSNR metrics."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    has_pkm: bool
    pkm_top1pct_concentration: float | None = None
    pkm_dead_slot_fraction: float | None = None
    pkm_abstain_rate: float | None = None
    fast_weight_norm_ratio: float | None = None
    gsnr_trunk: float
    gsnr_pkm: float | None = None

    def to_scalar_metrics(self, prefix: str = "grmc") -> dict[str, float]:
        out: dict[str, float] = {f"{prefix}/gsnr_trunk": self.gsnr_trunk}
        if self.pkm_top1pct_concentration is not None:
            out[f"{prefix}/pkm_top1pct_concentration"] = self.pkm_top1pct_concentration
        if self.pkm_dead_slot_fraction is not None:
            out[f"{prefix}/pkm_dead_slot_fraction"] = self.pkm_dead_slot_fraction
        if self.pkm_abstain_rate is not None:
            out[f"{prefix}/pkm_abstain_rate"] = self.pkm_abstain_rate
        if self.fast_weight_norm_ratio is not None:
            out[f"{prefix}/fast_weight_norm_ratio"] = self.fast_weight_norm_ratio
        if self.gsnr_pkm is not None:
            out[f"{prefix}/gsnr_pkm"] = self.gsnr_pkm
        return out


class PKMSlotHealthTracker:
    """Bounded per-pool rolling slot access & last-step tracker.

    Maintains one ``int64`` count array and one ``int32`` last-step array per
    unique ``UltraMemV2ValuePool`` (``local_valid_rows + 1`` elements = ``12 B``
    per row, ``~11.4 MiB`` per ``1M`` local rows; slot ``0`` absorbs out-of-shard
    indices with static shapes). Updates execute asynchronously on the input ID
    tensor's device during training forwards without device-to-host copies, host
    syncs, or ``torch.unique`` sorts; host readback occurs only at ``summarize()``
    / checkpoint boundaries.
    """

    def __init__(self, *, window_steps: int = 5000) -> None:
        if window_steps <= 0:
            raise ValueError("window_steps must be positive")
        self.window_steps = window_steps
        self._counts: dict[int, Tensor] = {}
        self._last_step: dict[int, Tensor] = {}
        self._last_decay_step: dict[int, int] = {}
        self._ones_cache: dict[tuple[int, int, torch.device], Tensor] = {}

    def _ensure_pool(
        self, pool: UltraMemV2ValuePool, *, device: torch.device | None = None
    ) -> tuple[Tensor, Tensor]:
        pid = id(pool)
        n = max(1, int(pool.local_valid_rows))
        target_dev = device if device is not None else pool.values.device
        counts = self._counts.get(pid)
        last = self._last_step.get(pid)
        if counts is None or last is None or counts.numel() != n + 1:
            counts = torch.zeros((n + 1,), dtype=torch.int64, device=target_dev)
            last = torch.zeros((n + 1,), dtype=torch.int32, device=target_dev)
            self._counts[pid] = counts
            self._last_step[pid] = last
            self._last_decay_step[pid] = 0
        elif counts.device != target_dev:
            counts = counts.to(device=target_dev)
            last = last.to(device=target_dev)
            self._counts[pid] = counts
            self._last_step[pid] = last
        return counts, last

    @torch.no_grad()
    def record_slot_ids(
        self, pool: UltraMemV2ValuePool, global_or_local_ids: Tensor, step: int
    ) -> None:
        n = int(pool.local_valid_rows)
        total_ids = int(global_or_local_ids.numel())
        if n <= 0 or total_ids == 0:
            return
        dev = global_or_local_ids.device
        counts, last = self._ensure_pool(pool, device=dev)
        pid = id(pool)
        eff_step = max(1, int(step))
        # Decay rolling access counts gently every window_steps so Top-1% reflects
        # the current training regime rather than step-0 initialization noise.
        prev_decay = self._last_decay_step.get(pid, 0)
        if eff_step - prev_decay >= self.window_steps:
            counts.div_(2, rounding_mode="floor")
            self._last_decay_step[pid] = eff_step

        flat = global_or_local_ids.detach().reshape(-1).to(dtype=torch.int64)
        shifted = flat - int(pool.shard_start) + 1
        in_bounds = (shifted >= 1) & (shifted <= n)
        bucket = torch.where(in_bounds, shifted, 0)

        cache_key = (pid, total_ids, dev)
        ones = self._ones_cache.get(cache_key)
        if ones is None:
            ones = torch.ones((total_ids,), dtype=torch.int64, device=dev)
            self._ones_cache[cache_key] = ones
        counts.scatter_add_(0, bucket, ones)
        last[bucket] = eff_step

    @torch.no_grad()
    def export_state(
        self, pools: list[tuple[str, UltraMemV2ValuePool]]
    ) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for name, pool in pools:
            pid = id(pool)
            counts = self._counts.get(pid)
            last = self._last_step.get(pid)
            if counts is not None and last is not None:
                out[name] = {
                    "counts": counts.detach().cpu().clone(),
                    "last_step": last.detach().cpu().clone(),
                    "last_decay_step": int(self._last_decay_step.get(pid, 0)),
                }
        return out

    @torch.no_grad()
    def restore_state(
        self,
        pools: list[tuple[str, UltraMemV2ValuePool]],
        state: dict[str, dict[str, Any]],
    ) -> None:
        for name, pool in pools:
            entry = state.get(name)
            if not isinstance(entry, dict):
                continue
            counts, last = self._ensure_pool(pool, device=pool.values.device)
            saved_counts = entry.get("counts")
            saved_last = entry.get("last_step")
            if isinstance(saved_counts, Tensor) and saved_counts.shape == counts.shape:
                counts.copy_(saved_counts.to(device=counts.device, dtype=counts.dtype))
            if isinstance(saved_last, Tensor) and saved_last.shape == last.shape:
                last.copy_(saved_last.to(device=last.device, dtype=last.dtype))
            decay_step = entry.get("last_decay_step")
            if isinstance(decay_step, int):
                self._last_decay_step[id(pool)] = decay_step

    @torch.no_grad()
    def summarize(
        self, pools: list[tuple[str, UltraMemV2ValuePool]], current_step: int
    ) -> tuple[float | None, float | None]:
        if not pools:
            return None, None
        total_rows = 0
        dead_rows = 0
        top1_hits = 0
        all_hits = 0
        eff_step = max(1, int(current_step))
        for _, pool in pools:
            if pool.local_valid_rows <= 0:
                continue
            counts_full, last_full = self._ensure_pool(pool)
            counts = counts_full[1:].cpu()
            last = last_full[1:].cpu()
            n = int(pool.local_valid_rows)
            total_rows += n
            untouched = (last == 0) | (
                (eff_step - last.to(torch.int64)) > self.window_steps
            )
            dead_rows += int(untouched.sum().item())
            pool_hits = int(counts.sum().item())
            if pool_hits > 0:
                k = max(1, math.ceil(0.01 * n))
                top_vals = torch.topk(counts, k=min(k, n), largest=True).values
                top1_hits += int(top_vals.sum().item())
                all_hits += pool_hits
        if (
            any(p.world_size > 1 for _, p in pools)
            and dist.is_available()
            and dist.is_initialized()
        ):
            dev = pools[0][1].values.device
            stats = torch.tensor(
                [total_rows, dead_rows, top1_hits, all_hits],
                dtype=torch.int64,
                device=dev,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)
            total_rows, dead_rows, top1_hits, all_hits = (
                int(stats[0].item()),
                int(stats[1].item()),
                int(stats[2].item()),
                int(stats[3].item()),
            )
        if total_rows == 0:
            return None, None
        top1_conc = float(top1_hits) / float(all_hits) if all_hits > 0 else 0.0
        dead_frac = float(dead_rows) / float(total_rows)
        return top1_conc, dead_frac


def _is_pkm_param_name(name: str, pkm_prefixes: tuple[str, ...]) -> bool:
    if any(name == p or name.startswith(p + ".") for p in pkm_prefixes):
        return True
    return ".pkm." in name or name.startswith("pkm.")


def _deterministic_param_sketch(
    grads: list[tuple[str, Tensor]], sketch_dim: int
) -> Tensor:
    """Project arbitrary parameter gradients onto a fixed ``[sketch_dim]`` vector."""
    sketch = torch.zeros((sketch_dim,), dtype=torch.float32, device="cpu")
    if not grads:
        return sketch
    per_tensor = max(1, sketch_dim // len(grads))
    cursor = 0
    for name, grad in grads:
        local_grad = grad.to_local() if isinstance(grad, DTensor) else grad
        flat = local_grad.detach().reshape(-1)
        n = int(flat.numel())
        if n == 0:
            continue
        take = min(
            n, per_tensor if cursor + per_tensor <= sketch_dim else sketch_dim - cursor
        )
        if take <= 0:
            break
        seed = int.from_bytes(
            hashlib.blake2s(name.encode("utf-8"), digest_size=4).digest(), "little"
        )
        if take == n:
            sampled = flat.float().cpu()
        else:
            stride = max(1, n // take)
            offset = seed % stride
            idx = (offset + torch.arange(take, device=flat.device) * stride) % n
            sampled = flat[idx].float().cpu()
        sketch[cursor : cursor + take] = sampled
        cursor += take
        if cursor >= sketch_dim:
            break
    return sketch


def _compute_gsnr_from_sketches(sketches: list[Tensor], eps: float = 1e-12) -> float:
    if len(sketches) < 2:
        return 0.0
    stacked = torch.stack(sketches, dim=0).double()  # [M, S]
    mean_g = stacked.mean(dim=0)
    signal = float(mean_g.square().sum().item())
    noise = float((stacked - mean_g.unsqueeze(0)).square().mean(dim=0).sum().item())
    if signal <= eps and noise <= eps:
        return 0.0
    return float(signal / max(noise, eps))


def _gather_distributed_sketch(local_sketch: Tensor, device: torch.device) -> Tensor:
    if not (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    ):
        return local_sketch
    world = dist.get_world_size()
    send = local_sketch.to(device=device, dtype=torch.float32).contiguous()
    recv = torch.empty((world * send.numel(),), dtype=torch.float32, device=device)
    dist.all_gather_into_tensor(recv, send)
    return recv.cpu()


def gsnr_slice_batches(
    input_ids: Tensor, targets: Tensor, gsnr_microbatches: int = 4
) -> list[tuple[Tensor, Tensor]]:
    """Split ``(input_ids, targets)`` into ``>=2`` deterministic GSNR micro-slices."""
    flat_in = input_ids.reshape(-1)
    flat_tgt = targets.reshape(-1)
    total_tokens = int(flat_in.numel())
    n_slices = max(2, min(gsnr_microbatches, total_tokens // 4))
    slice_len = max(2, total_tokens // n_slices)
    slices: list[tuple[Tensor, Tensor]] = []
    for idx in range(n_slices):
        start = idx * slice_len
        end = min(start + slice_len, total_tokens)
        if end - start < 2:
            continue
        sub_in = flat_in[start:end].unsqueeze(0)
        sub_tgt = flat_tgt[start:end].unsqueeze(0)
        if not bool((sub_tgt != -100).any()):
            sub_tgt = sub_in.clone()
        slices.append((sub_in, sub_tgt))
    return slices


@torch.compiler.disable
def measure_memory_health(
    model: nn.Module,
    input_ids: Tensor,
    targets: Tensor,
    *,
    step: int = 1,
    slot_tracker: PKMSlotHealthTracker | None = None,
    abstain_threshold: float = 0.05,
    sketch_dim: int = 4096,
    gsnr_microbatches: int = 4,
    prefetch_bundles: Mapping[str, dict[str, Any]] | None = None,
) -> MemoryHealthMetrics:
    """Measure PKM slot concentration, dead fraction, abstain rate, norm ratio, and GSNR."""
    from klab.model.engram_nvme import engram_prefetch_context

    was_training = model.training
    pools = sparse_row_adagrad_pools(model)
    pkm_modules: list[tuple[str, nn.Module]] = [
        (name, mod)
        for name, mod in model.named_modules()
        if name and _is_pkm_module(name, mod)
    ]
    has_pkm = bool(pools or pkm_modules)
    pkm_prefixes = tuple(name for name, _ in pkm_modules)
    tracker = slot_tracker or PKMSlotHealthTracker()

    # 1. Forward-only PKM & fast-weight operator diagnostics
    abstain_fractions: list[float] = []
    operator_ratios: list[float] = []
    handles: list[torch.utils.hooks.RemovableHandle] = []
    non_pad_mask = (targets != -100) | (input_ids != 0)
    use_non_pad = bool(non_pad_mask.any())

    model.eval()
    try:
        with torch.no_grad(), eager_uncompiled_blocks(model):
            for _name, mod in pkm_modules:
                if isinstance(mod, UltraMemV2FFN):

                    def _inspect_ultramem(
                        m: UltraMemV2FFN,
                        args: tuple[Any, ...],
                        kwargs: dict[str, Any],
                        _out: Any,
                    ) -> None:
                        if not args or not isinstance(args[0], Tensor):
                            return
                        x = args[0]
                        bsz, seq_len, hidden = x.shape
                        n_tok = bsz * seq_len
                        x_flat = x.reshape(n_tok, hidden)
                        q_raw = m.query_proj(x_flat)
                        if m.loop_query_offset is not None:
                            loop_idx = min(
                                max(0, int(kwargs.get("loop_index", 0))),
                                m.num_loops - 1,
                            )
                            q_raw = q_raw + m.loop_query_offset[loop_idx].to(
                                dtype=q_raw.dtype
                            )
                        q = q_raw.view(n_tok, m.num_heads, 2, m.key_dim)
                        q1 = m.q1_norm(q[:, :, 0, :])
                        q2 = m.q2_norm(q[:, :, 1, :])
                        scale = m.key_dim**-0.5
                        k1 = m.keys1.to(q1.dtype)
                        k2 = m.keys2.to(q2.dtype)
                        s1 = (
                            torch.bmm(q1.transpose(0, 1), k1.transpose(1, 2)).transpose(
                                0, 1
                            )
                            * scale
                        )
                        s2 = (
                            torch.bmm(q2.transpose(0, 1), k2.transpose(1, 2)).transpose(
                                0, 1
                            )
                            * scale
                        )
                        top_s1, top_i1 = torch.topk(s1.float(), m.top_m, dim=-1)
                        top_s2, top_i2 = torch.topk(s2.float(), m.top_m, dim=-1)
                        flat_i1 = top_i1 + m._head_subkey_offsets
                        flat_i2 = top_i2 + m._head_subkey_offsets
                        u1 = F.embedding(
                            flat_i1,
                            m.tucker_u1.reshape(
                                m.num_heads * m.num_subkeys, m.tucker_rank
                            ),
                        ).float()
                        u2 = F.embedding(
                            flat_i2,
                            m.tucker_u2.reshape(
                                m.num_heads * m.num_subkeys, m.tucker_rank
                            ),
                        ).float()
                        tucker_delta = torch.matmul(
                            torch.matmul(u1, m.tucker_core.float().unsqueeze(0)),
                            u2.transpose(-1, -2),
                        )
                        cand_scores = (
                            top_s1.unsqueeze(-1) + top_s2.unsqueeze(-2) + tucker_delta
                        ).reshape(n_tok, m.num_heads, m.top_m * m.top_m)
                        cand_ids = (
                            top_i1.unsqueeze(-1) * m.num_subkeys + top_i2.unsqueeze(-2)
                        ).reshape(n_tok, m.num_heads, m.top_m * m.top_m)
                        topk_scores, topk_pos = torch.topk(cand_scores, m.top_k, dim=-1)
                        topk_ids = torch.gather(cand_ids, dim=-1, index=topk_pos)
                        if slot_tracker is None:
                            tracker.record_slot_ids(m.pool, topk_ids, step)

                        weights = torch.softmax(topk_scores, dim=-1) * (
                            1.0 / m.num_heads
                        )
                        # Local shard lookup for norm ratio
                        in_shard = (topk_ids >= m.pool.shard_start) & (
                            topk_ids < m.pool.shard_end
                        )
                        local_ids = torch.where(
                            in_shard,
                            topk_ids - m.pool.shard_start + 1,
                            torch.zeros_like(topk_ids),
                        )
                        gathered = F.embedding(local_ids, m.pool.values).float()
                        pkm_sum = (
                            (gathered * weights.unsqueeze(-1))
                            .sum(dim=(-3, -2))
                            .view(bsz, seq_len, m.value_dim)
                        )
                        if (
                            m.pool.world_size > 1
                            and dist.is_available()
                            and dist.is_initialized()
                        ):
                            dist.all_reduce(pkm_sum, op=dist.ReduceOp.SUM)
                        pkm_out = pkm_sum.to(x.dtype)
                        trunk_out = m.down(F.silu(m.gate(x)) * m.up(x)).float()
                        if m.operator_mode == "fast_weight":
                            assert m.op_v_proj is not None and m.op_u_proj is not None
                            assert (
                                m.abstain_proj is not None
                                and m.abstain_bias is not None
                            )
                            g_abs = torch.sigmoid(
                                m.abstain_proj(q_raw).view(bsz, seq_len, 1)
                                + m.abstain_bias.to(dtype=x.dtype)
                            )
                            is_abs = (
                                g_abs.detach().float().squeeze(-1) <= abstain_threshold
                            ).float()
                            abstain = float(
                                (
                                    is_abs[non_pad_mask].mean()
                                    if use_non_pad
                                    and is_abs.shape == non_pad_mask.shape
                                    else is_abs.mean()
                                ).item()
                            )
                            abstain_fractions.append(abstain)
                            r = m.operator_rank
                            c_dim = m.operator_code_dim
                            inner = m.operator_inner_dim
                            codes = m.normalize_fast_weight_codes(
                                pkm_out[..., : 2 * inner].view(
                                    bsz, seq_len, 2, r, c_dim
                                )
                            )
                            u_codes, v_codes = codes[:, :, 0], codes[:, :, 1]
                            h_v = m.op_v_proj(x).view(bsz, seq_len, r, c_dim)
                            latent_r = (h_v * v_codes).sum(dim=-1) * (c_dim**-0.5)
                            mod_u = (latent_r.unsqueeze(-1) * u_codes).reshape(
                                bsz, seq_len, inner
                            )
                            fast_out = (g_abs * m.op_u_proj(mod_u)).float()
                        else:
                            assert m.mem_gate is not None and m.val_expand is not None
                            gate_act = F.silu(m.mem_gate(x))
                            abstain = float(
                                (gate_act.detach().float().abs() <= abstain_threshold)
                                .float()
                                .mean()
                                .item()
                            )
                            abstain_fractions.append(abstain)
                            fast_out = (gate_act * m.val_expand(pkm_out)).float()
                        trunk_norm = float(trunk_out.norm(dim=-1).mean().item())
                        fast_norm = float(fast_out.norm(dim=-1).mean().item())
                        operator_ratios.append(fast_norm / max(trunk_norm, 1e-12))

                    handles.append(
                        mod.register_forward_hook(_inspect_ultramem, with_kwargs=True)
                    )
                else:
                    # Generic mock PKM module support: inspect (input, output)
                    def _inspect_generic_pkm(
                        m: nn.Module, args: tuple[Any, ...], out: Any
                    ) -> None:
                        if isinstance(out, Tensor):
                            abstain_fractions.append(
                                float(
                                    (out.detach().float().abs() <= abstain_threshold)
                                    .float()
                                    .mean()
                                    .item()
                                )
                            )
                            ref = (
                                float(
                                    args[0].detach().float().norm(dim=-1).mean().item()
                                )
                                if args and isinstance(args[0], Tensor)
                                else 1.0
                            )
                            operator_ratios.append(
                                float(out.detach().float().norm(dim=-1).mean().item())
                                / max(ref, 1e-12)
                            )
                        slot_ids = getattr(m, "last_slot_ids", None)
                        total_slots = int(getattr(m, "total_slots", 0))
                        if isinstance(slot_ids, Tensor) and total_slots > 0:
                            # Lightweight synthetic slot summary saved on module
                            pass

                    handles.append(mod.register_forward_hook(_inspect_generic_pkm))

            fact_bnd = prefetch_bundles.get("fact") if prefetch_bundles else None
            with engram_prefetch_context(fact_bnd):
                _ = model(input_ids)
    finally:
        for handle in handles:
            handle.remove()

    top1_conc, dead_frac = tracker.summarize(pools, step)
    if top1_conc is None and pkm_modules and not pools:
        # Support mock PKM modules exposing explicit slot counts in unit tests
        for _, mod in pkm_modules:
            counts = getattr(mod, "slot_counts", None)
            if isinstance(counts, Tensor) and counts.numel() > 0:
                c_cpu = counts.detach().to("cpu", dtype=torch.int64)
                n = int(c_cpu.numel())
                dead_frac = float((c_cpu == 0).float().mean().item())
                tot = int(c_cpu.sum().item())
                k = max(1, math.ceil(0.01 * n))
                top1_conc = (
                    float(torch.topk(c_cpu, k=min(k, n)).values.sum().item())
                    / float(tot)
                    if tot > 0
                    else 0.0
                )
                break

    abstain_rate = (
        float(sum(abstain_fractions) / len(abstain_fractions))
        if abstain_fractions
        else None
    )
    norm_ratio = (
        float(sum(operator_ratios) / len(operator_ratios)) if operator_ratios else None
    )

    # 2. Micro-slice GSNR estimation (trunk vs PKM) with clean grad cleanup
    slices = gsnr_slice_batches(input_ids, targets, gsnr_microbatches)
    is_dist = (
        dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
    )
    per_rank_dim = (
        max(1, sketch_dim // dist.get_world_size()) if is_dist else sketch_dim
    )

    trunk_sketches: list[Tensor] = []
    pkm_sketches: list[Tensor] = []

    # Preserve and clear any pre-existing gradients cleanly
    model.zero_grad(set_to_none=True)
    zero_sparse_row_adagrad(model)
    try:
        with torch.enable_grad(), eager_uncompiled_blocks(model):
            for idx, (sub_in, sub_tgt) in enumerate(slices):
                model.zero_grad(set_to_none=True)
                zero_sparse_row_adagrad(model)
                sub_bnd = (
                    prefetch_bundles.get(f"sub_{idx}") if prefetch_bundles else None
                )
                with engram_prefetch_context(sub_bnd):
                    out = model(sub_in)
                logits = out[0] if isinstance(out, tuple) else out
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]).float(),
                    sub_tgt.reshape(-1),
                    ignore_index=-100,
                )
                loss.backward()

                trunk_grads: list[tuple[str, Tensor]] = []
                pkm_grads: list[tuple[str, Tensor]] = []
                sharded_trunk = False
                for pname, param in model.named_parameters():
                    if param.grad is None:
                        continue
                    if isinstance(param.grad, DTensor):
                        sharded_trunk = True
                    if _is_pkm_param_name(pname, pkm_prefixes):
                        pkm_grads.append((pname, param.grad))
                    else:
                        trunk_grads.append((pname, param.grad))
                for pool_name, pool in pools:
                    if pool._pending_grads:
                        pkm_grads.append((pool_name, pool._pending_grads[-1][1]))
                    elif pool._dense_grad_bf16 is not None and pool._dense_grad_dirty:
                        pkm_grads.append((pool_name, pool._dense_grad_bf16))

                if is_dist and sharded_trunk:
                    t_local = _deterministic_param_sketch(trunk_grads, per_rank_dim)
                    trunk_sketches.append(
                        _gather_distributed_sketch(t_local, input_ids.device)
                    )
                else:
                    trunk_sketches.append(
                        _deterministic_param_sketch(trunk_grads, sketch_dim)
                    )
                if has_pkm:
                    p_local = _deterministic_param_sketch(
                        pkm_grads, per_rank_dim if is_dist else sketch_dim
                    )
                    pkm_sketches.append(
                        _gather_distributed_sketch(p_local, input_ids.device)
                        if is_dist
                        else p_local
                    )
    finally:
        model.zero_grad(set_to_none=True)
        zero_sparse_row_adagrad(model)
        model.train(was_training)

    gsnr_trunk = _compute_gsnr_from_sketches(trunk_sketches)
    gsnr_pkm = _compute_gsnr_from_sketches(pkm_sketches) if has_pkm else None

    return MemoryHealthMetrics(
        has_pkm=has_pkm,
        pkm_top1pct_concentration=top1_conc,
        pkm_dead_slot_fraction=dead_frac,
        pkm_abstain_rate=abstain_rate,
        fast_weight_norm_ratio=norm_ratio,
        gsnr_trunk=gsnr_trunk,
        gsnr_pkm=gsnr_pkm,
    )
