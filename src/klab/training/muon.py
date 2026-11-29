"""Hybrid Muon + SR-capable AdamW optimizer for PyTorch training.

True 2D hidden linear projections inside transformer blocks
(``blocks.*.attention.{q,k,v,o}``, ``blocks.*.ffn.{gate,up,down}`` and MoE
expert linear projections) are routed to Muon: Nesterov momentum followed by
5-step quintic Newton-Schulz orthogonalization in BF16 and RMS-scaled update
matching (``rms_scale * sqrt(max(rows, cols))``). Fused QKV or SwiGLU gate/up
matrices are split along dim 0 into their independent linear transformations
before orthogonalization.

1D norms, embeddings, output heads, gates, routers, selectors, and memory
tables/adapters are routed to the SR-capable AdamW groups with independently
configurable learning rate and weight decay. Both halves compute updates in
FP32 registers and support pure BF16 master weights (``bf16_sr``) and BF16
optimizer state with seeded, resume-exact stochastic rounding.
"""

from __future__ import annotations

import math
from collections.abc import Iterable

import torch
from torch import nn

from klab.training.reduced_precision import (
    seeded_generator,
    stochastic_round_bf16,
)

_EXCLUDED_MUON_SEGMENTS = frozenset(
    {
        "router",
        "norm",
        "norm1",
        "norm2",
        "pool_logits",
        "coarse_gate",
        "selector",
        "mem_gate",
        "pool",
    }
)
_FUSED_QKV_NAMES = frozenset({"qkv", "qkv_proj", "wqkv", "c_attn"})
_FUSED_GATE_UP_NAMES = frozenset(
    {"gate_up", "gate_up_proj", "w12", "w13", "gate_up_linear"}
)

# Quintic Newton-Schulz orthogonalization coefficients (Keller Jordan / Moonlight).
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315


def is_muon_parameter(name: str, shape: tuple[int, ...]) -> bool:
    """Whether ``name`` is a 2D hidden linear matrix routed to Muon."""
    if len(shape) != 2 or min(shape) <= 1 or not name.endswith(".weight"):
        return False
    parts = name.split(".")
    if len(parts) < 4 or not (
        (parts[0] == "blocks" and parts[1].isdigit())
        or (parts[0] == "mtp" and parts[1] == "block")
    ):
        return False
    slot = parts[2]
    subparts = parts[3:-1]
    if slot not in {"attention", "ffn"}:
        return False
    if any(
        part in _EXCLUDED_MUON_SEGMENTS
        or "norm" in part
        or "router" in part
        or "embed" in part
        or "selector" in part
        for part in subparts
    ):
        return False
    return not (slot == "attention" and any("gate" in part for part in subparts))


def _resolve_module_chain(
    model: nn.Module, name: str
) -> tuple[nn.Module | None, nn.Module | None]:
    """Return ``(parent_module, grandparent_module)`` for a named parameter."""
    parts = name.split(".")[:-1]
    if not parts:
        return model, None
    current: nn.Module = model
    grandparent: nn.Module | None = None
    for part in parts:
        grandparent = current
        child = current._modules.get(part)
        if child is None:
            return None, None
        current = child
    return current, grandparent


def muon_slice_sizes(
    name: str, parameter: torch.nn.Parameter, model: nn.Module
) -> tuple[int, ...] | None:
    """Split sizes along dim 0 if ``parameter`` fuses QKV or SwiGLU gate/up.

    Returns ``None`` when ``parameter`` is already an independent linear matrix.
    """
    if parameter.ndim != 2:
        return None
    rows = int(parameter.shape[0])
    parent, grandparent = _resolve_module_chain(model, name)
    if parent is not None:
        explicit = getattr(parent, "muon_slice_sizes", None)
        if explicit is not None:
            sizes = tuple(int(size) for size in explicit)
            if sum(sizes) != rows or any(size <= 0 for size in sizes):
                raise ValueError(
                    f"invalid muon_slice_sizes {sizes} for {name} with {rows} rows"
                )
            return sizes if len(sizes) > 1 else None
    parts = name.split(".")
    leaf = parts[-2] if len(parts) >= 2 else ""
    if leaf in _FUSED_QKV_NAMES:
        if (
            grandparent is not None
            and hasattr(grandparent, "num_heads")
            and hasattr(grandparent, "head_dim")
        ):
            num_heads = int(grandparent.num_heads)
            num_kv_heads = int(getattr(grandparent, "num_kv_heads", num_heads))
            head_dim = int(grandparent.head_dim)
            q_dim = num_heads * head_dim
            kv_dim = num_kv_heads * head_dim
            if q_dim + 2 * kv_dim == rows:
                return (q_dim, kv_dim, kv_dim)
        if rows % 3 == 0:
            third = rows // 3
            return (third, third, third)
    if leaf in _FUSED_GATE_UP_NAMES and rows % 2 == 0:
        half = rows // 2
        return (half, half)
    return None


def newton_schulz_bf16(
    matrix: torch.Tensor, *, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """5-step quintic Newton-Schulz orthogonalization in BF16."""
    if matrix.ndim != 2:
        raise ValueError("Newton-Schulz orthogonalization requires a 2D matrix")
    x = matrix.to(torch.bfloat16)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.transpose(0, 1)
    norm = x.float().norm().clamp_min(eps)
    x = (x.float() / norm).to(torch.bfloat16)
    for _ in range(steps):
        gram = x @ x.transpose(0, 1)
        poly = _NS_B * gram + _NS_C * (gram @ gram)
        x = _NS_A * x + poly @ x
    if transposed:
        x = x.transpose(0, 1)
    return x


def orthogonalize_update(
    update: torch.Tensor,
    *,
    steps: int = 5,
    rms_scale: float = 0.2,
    slice_sizes: tuple[int, ...] | None = None,
) -> torch.Tensor:
    """Orthogonalize a 2D update (or each fused slice) with RMS-matched scaling."""
    if slice_sizes is None:
        rows, cols = update.shape
        scale = rms_scale * math.sqrt(max(rows, cols))
        return newton_schulz_bf16(update, steps=steps).float().mul_(scale)
    parts: list[torch.Tensor] = []
    for chunk in torch.split(update, slice_sizes, dim=0):
        rows, cols = chunk.shape
        scale = rms_scale * math.sqrt(max(rows, cols))
        parts.append(newton_schulz_bf16(chunk, steps=steps).float().mul_(scale))
    return torch.cat(parts, dim=0)


class MuonAdamW(torch.optim.Optimizer):
    """Hybrid Muon + SR-capable AdamW optimizer.

    Each parameter group carries ``kind: "muon" | "adamw"``. Updates run in FP32
    registers; parameters stored in ``bfloat16`` (``bf16_sr``) and optimizer
    state stored in ``bfloat16`` are written back with seeded stochastic
    rounding keyed by ``(seed, step, param_id)``.
    """

    def __init__(
        self,
        params: Iterable[dict[str, object]],
        *,
        state_dtype: torch.dtype,
        seed: int,
        slice_sizes: dict[torch.nn.Parameter, tuple[int, ...]] | None = None,
        param_streams: dict[torch.nn.Parameter, int] | None = None,
        owned_params: set[torch.nn.Parameter] | None = None,
    ) -> None:
        if state_dtype not in {torch.float32, torch.bfloat16}:
            raise ValueError("optimizer state dtype must be float32 or bfloat16")
        groups = list(params)
        super().__init__(groups, defaults={})
        self.state_dtype = state_dtype
        self.seed = seed
        self._slice_sizes = dict(slice_sizes or {})
        self._owned_params = owned_params
        default_streams = {
            parameter: stream
            for stream, parameter in enumerate(
                parameter
                for group in self.param_groups
                for parameter in group["params"]
            )
        }
        self._stream = (
            default_streams
            if param_streams is None
            else {
                parameter: param_streams.get(parameter, stream)
                for parameter, stream in default_streams.items()
            }
        )

    def load_state_dict(self, state_dict: dict[str, object]) -> None:  # type: ignore[override]
        saved_state = state_dict.get("state", {})
        saved_groups = state_dict.get("param_groups", [])
        original_moments: dict[torch.nn.Parameter, dict[str, torch.Tensor]] = {}
        if isinstance(saved_state, dict) and isinstance(saved_groups, list):
            for saved_group, live_group in zip(
                saved_groups, self.param_groups, strict=True
            ):
                for saved_id, parameter in zip(
                    saved_group["params"], live_group["params"], strict=True
                ):
                    slots = saved_state.get(saved_id)
                    if isinstance(slots, dict):
                        kept = {
                            key: value
                            for key, value in slots.items()
                            if key in ("momentum_buffer", "exp_avg", "exp_avg_sq")
                            and isinstance(value, torch.Tensor)
                        }
                        if kept:
                            original_moments[parameter] = kept
        super().load_state_dict(state_dict)  # type: ignore[arg-type]
        for parameter, values in self.state.items():
            saved = original_moments.get(parameter, {})
            for key in ("momentum_buffer", "exp_avg", "exp_avg_sq"):
                if key not in values:
                    continue
                source = saved.get(key, values[key])
                values[key] = source.to(
                    device=parameter.device, dtype=self.state_dtype
                ).clone()

    @torch.no_grad()
    def step(self, closure: object = None) -> None:  # type: ignore[override]
        if closure is not None:
            raise ValueError("MuonAdamW does not take a closure")
        narrow_state = self.state_dtype != torch.float32
        for group in self.param_groups:
            kind = group["kind"]
            lr = float(group["lr"])
            weight_decay = float(group["weight_decay"])
            if kind == "muon":
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                ns_steps = int(group["ns_steps"])
                rms_scale = float(group["rms_scale"])
                for parameter in group["params"]:
                    if (
                        self._owned_params is not None
                        and parameter not in self._owned_params
                    ):
                        continue
                    if parameter.grad is None:
                        continue
                    state = self.state[parameter]
                    if not state:
                        state["step"] = torch.tensor(0.0)
                        state["momentum_buffer"] = torch.zeros_like(
                            parameter, dtype=self.state_dtype
                        )
                    state["step"] += 1
                    count = int(state["step"].item())
                    gradient = parameter.grad.float()
                    buf = state["momentum_buffer"]
                    buf32 = buf.float() if narrow_state else buf
                    buf32.lerp_(gradient, 1.0 - momentum)
                    update = gradient.lerp(buf32, momentum) if nesterov else buf32
                    ortho = orthogonalize_update(
                        update,
                        steps=ns_steps,
                        rms_scale=rms_scale,
                        slice_sizes=self._slice_sizes.get(parameter),
                    )
                    narrow_weights = parameter.dtype == torch.bfloat16
                    p32 = parameter.float() if narrow_weights else parameter
                    if weight_decay:
                        p32.mul_(1.0 - lr * weight_decay)
                    p32.add_(ortho, alpha=-lr)
                    if narrow_state or narrow_weights:
                        generator = seeded_generator(
                            parameter.device,
                            self.seed,
                            count,
                            self._stream[parameter],
                        )
                        if narrow_state:
                            buf.copy_(stochastic_round_bf16(buf32, generator))
                        if narrow_weights:
                            parameter.copy_(stochastic_round_bf16(p32, generator))
            elif kind == "adamw":
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])
                for parameter in group["params"]:
                    if (
                        self._owned_params is not None
                        and parameter not in self._owned_params
                    ):
                        continue
                    if parameter.grad is None:
                        continue
                    state = self.state[parameter]
                    if not state:
                        state["step"] = torch.tensor(0.0)
                        for key in ("exp_avg", "exp_avg_sq"):
                            state[key] = torch.zeros_like(
                                parameter, dtype=self.state_dtype
                            )
                    state["step"] += 1
                    count = int(state["step"].item())
                    gradient = parameter.grad.float()
                    first, second = state["exp_avg"], state["exp_avg_sq"]
                    first32 = first.float() if narrow_state else first
                    second32 = second.float() if narrow_state else second
                    narrow_weights = parameter.dtype == torch.bfloat16
                    p32 = parameter.float() if narrow_weights else parameter
                    first32.lerp_(gradient, 1.0 - beta1)
                    second32.mul_(beta2).addcmul_(gradient, gradient, value=1.0 - beta2)
                    p32.mul_(1.0 - lr * weight_decay)
                    denominator = (
                        second32.sqrt() / math.sqrt(1.0 - beta2**count)
                    ).add_(eps)
                    p32.addcdiv_(first32, denominator, value=-lr / (1.0 - beta1**count))
                    if narrow_state or narrow_weights:
                        generator = seeded_generator(
                            parameter.device,
                            self.seed,
                            count,
                            self._stream[parameter],
                        )
                        if narrow_state:
                            first.copy_(stochastic_round_bf16(first32, generator))
                            second.copy_(stochastic_round_bf16(second32, generator))
                        if narrow_weights:
                            parameter.copy_(stochastic_round_bf16(p32, generator))
            else:
                raise ValueError(f"unknown MuonAdamW parameter group kind: {kind!r}")
