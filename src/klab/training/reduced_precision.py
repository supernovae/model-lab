"""bf16 gradients, bf16 optimizer state, and pure bf16 master weights with SR.

Every optimizer update is computed in FP32 registers; what waits in memory
between operations can be narrowed to bfloat16 using deterministic stochastic
rounding so stored values are unbiased: a step smaller than bf16's spacing
still moves the stored value on average, where round-to-nearest would drop it
every time. The random bits come from a generator seeded by the run seed,
update index and parameter stream ID, so a resumed run rounds bit-identically
to an uninterrupted one.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

import torch
from torch.distributed.tensor import DTensor

from klab.config.models import RunConfig


def cast_parameters_bf16(model: torch.nn.Module) -> None:
    """Cast all floating-point parameters in place to bfloat16, keeping buffers FP32.

    Updating each unique ``nn.Parameter``'s ``.data`` preserves tied weights
    (such as ``output.weight is embedding.weight``) and leaves non-parameter
    buffers such as RoPE cos/sin caches in FP32.
    """
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.is_floating_point() and parameter.dtype != torch.bfloat16:
                parameter.data = parameter.data.to(torch.bfloat16)


def _local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if isinstance(tensor, DTensor) else tensor


def _param_stream_id(base_stream: int, parameter: torch.nn.Parameter) -> int:
    if isinstance(parameter, DTensor):
        return base_stream * 1024 + int(parameter.device_mesh.get_local_rank())
    return base_stream


@dataclass(frozen=True)
class ReducedPrecision:
    """The run's narrowed storage: what the optimizer keeps and how it rounds."""

    state_dtype: torch.dtype
    seed: int
    master_weight_dtype: torch.dtype = torch.float32

    @classmethod
    def from_config(cls, config: RunConfig) -> ReducedPrecision | None:
        """The reduced-precision settings, or ``None`` for the FP32 reference path."""
        state = config.optimizer_state_dtype
        master = config.runtime.master_weight_dtype
        if (
            state == "fp32"
            and config.runtime.gradient_dtype == "fp32"
            and master == "fp32"
        ):
            return None
        return cls(
            torch.bfloat16 if state == "bf16" else torch.float32,
            config.seed,
            torch.bfloat16 if master == "bf16_sr" else torch.float32,
        )


_ADAMW_CHUNK_NUMEL = 16 * 1024 * 1024


def _round_bf16_with_noise(value: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
    bits = value.contiguous().view(torch.int32)
    return ((bits + noise) & -(1 << 16)).view(torch.float32).to(torch.bfloat16)


def stochastic_round_bf16(
    value: torch.Tensor, generator: torch.Generator
) -> torch.Tensor:
    """Round an FP32 tensor to bf16, up with probability equal to the remainder.

    A float32 is a bfloat16 followed by sixteen more mantissa bits. Adding a
    uniform sixteen-bit integer to the bit pattern and clearing those bits
    carries into the bfloat16 part with exactly the probability of the dropped
    fraction, for either sign (the sign is a separate bit).
    """
    bits = value.contiguous().view(torch.int32)
    noise = torch.randint(
        0,
        1 << 16,
        bits.shape,
        dtype=torch.int32,
        device=bits.device,
        generator=generator,
    )
    rounded = (bits + noise) & -(1 << 16)
    return rounded.view(torch.float32).to(torch.bfloat16)


def adamw_step_tensor(
    p_local: torch.Tensor,
    g_raw: torch.Tensor,
    first_local: torch.Tensor,
    second_local: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    beta1: float,
    beta2: float,
    eps: float,
    count: int,
    narrow_state: bool,
    seed: int,
    stream: int,
) -> None:
    """In-place AdamW update on one parameter/shard with bounded FP32 scratch."""
    narrow_weights = p_local.dtype == torch.bfloat16
    bias1 = 1.0 - beta1**count
    bias2_sqrt = math.sqrt(1.0 - beta2**count)
    decay = 1.0 - lr * weight_decay
    step_size = -lr / bias1
    numel = p_local.numel()

    if numel <= _ADAMW_CHUNK_NUMEL or not (narrow_state or narrow_weights):
        g_local = g_raw.float()
        first32 = first_local.float() if narrow_state else first_local
        second32 = second_local.float() if narrow_state else second_local
        p32 = p_local.float() if narrow_weights else p_local
        first32.lerp_(g_local, 1.0 - beta1)
        second32.mul_(beta2).addcmul_(g_local, g_local, value=1.0 - beta2)
        del g_local
        p32.mul_(decay)
        denominator = (second32.sqrt() / bias2_sqrt).add_(eps)
        p32.addcdiv_(first32, denominator, value=step_size)
        del denominator
        if narrow_state or narrow_weights:
            generator = seeded_generator(p_local.device, seed, count, stream)
            if narrow_state:
                first_local.copy_(stochastic_round_bf16(first32, generator))
                del first32
                second_local.copy_(stochastic_round_bf16(second32, generator))
                del second32
            if narrow_weights:
                p_local.copy_(stochastic_round_bf16(p32, generator))
        return

    generator = seeded_generator(p_local.device, seed, count, stream)
    g_flat = g_raw.reshape(-1)
    f_flat = first_local.reshape(-1)
    s_flat = second_local.reshape(-1)
    p32 = p_local.float() if narrow_weights else p_local
    p32_flat = p32.reshape(-1)

    noise_first = (
        torch.randint(
            0,
            1 << 16,
            p_local.shape,
            dtype=torch.int32,
            device=p_local.device,
            generator=generator,
        ).reshape(-1)
        if narrow_state
        else None
    )
    for start in range(0, numel, _ADAMW_CHUNK_NUMEL):
        end = min(start + _ADAMW_CHUNK_NUMEL, numel)
        g_c = g_flat[start:end].float()
        f_c = f_flat[start:end].float() if narrow_state else f_flat[start:end]
        f_c.lerp_(g_c, 1.0 - beta1)
        s_c = (
            s_flat[start:end].float().mul_(beta2).addcmul_(g_c, g_c, value=1.0 - beta2)
            if narrow_state
            else s_flat[start:end].mul_(beta2).addcmul_(g_c, g_c, value=1.0 - beta2)
        )
        denom_c = (s_c.sqrt() / bias2_sqrt).add_(eps)
        p32_flat[start:end].mul_(decay).addcdiv_(f_c, denom_c, value=step_size)
        if noise_first is not None:
            f_flat[start:end].copy_(_round_bf16_with_noise(f_c, noise_first[start:end]))
    del noise_first

    if narrow_state:
        noise_second = torch.randint(
            0,
            1 << 16,
            p_local.shape,
            dtype=torch.int32,
            device=p_local.device,
            generator=generator,
        ).reshape(-1)
        for start in range(0, numel, _ADAMW_CHUNK_NUMEL):
            end = min(start + _ADAMW_CHUNK_NUMEL, numel)
            g_c = g_flat[start:end].float()
            s_c = (
                s_flat[start:end]
                .float()
                .mul_(beta2)
                .addcmul_(g_c, g_c, value=1.0 - beta2)
            )
            s_flat[start:end].copy_(
                _round_bf16_with_noise(s_c, noise_second[start:end])
            )
        del noise_second

    if narrow_weights:
        p_local.copy_(stochastic_round_bf16(p32, generator))


def seeded_generator(
    device: torch.device, seed: int, index: int, stream: int = 0
) -> torch.Generator:
    """A generator fixed by the run seed, the update ``index`` and a ``stream``."""
    generator = torch.Generator(device)
    generator.manual_seed(((seed * 1_000_003 + index) * 1_000_033 + stream) % (1 << 63))
    return generator


class ReducedPrecisionAdamW(torch.optim.AdamW):
    """AdamW with the arithmetic of ``torch.optim.AdamW`` and narrower storage.

    ``state_dtype`` is the dtype the two moments are kept in between steps. The
    gradient may be bf16 or FP32. Each parameter is updated in FP32 from its
    moments and gradient, then the moments are written back, stochastically
    rounded when ``state_dtype`` is bf16. With FP32 state and FP32 gradients
    the result equals ``torch.optim.AdamW``.
    """

    def __init__(
        self,
        params: Iterable[object],
        *,
        state_dtype: torch.dtype,
        seed: int,
        param_streams: dict[torch.nn.Parameter, int] | None = None,
        **options: object,
    ) -> None:
        if state_dtype not in {torch.float32, torch.bfloat16}:
            raise ValueError("optimizer state dtype must be float32 or bfloat16")
        super().__init__(params, foreach=False, **options)  # type: ignore[arg-type]
        self.state_dtype = state_dtype
        self.seed = seed
        # Each parameter rounds with its own stream, so the result does not
        # depend on the order or the buckets an offloaded step visits it in.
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
        # Capture moment tensors before super().load_state_dict casts floating
        # state to parameter.dtype (which would truncate FP32 moments when
        # parameters are stored in bfloat16 under bf16_sr).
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
                            if key in ("exp_avg", "exp_avg_sq")
                            and isinstance(value, torch.Tensor)
                        }
                        if kept:
                            original_moments[parameter] = kept
        super().load_state_dict(state_dict)  # type: ignore[arg-type]
        for parameter, values in self.state.items():
            saved = original_moments.get(parameter, {})
            for key in ("exp_avg", "exp_avg_sq"):
                if key not in values:
                    continue
                source = saved.get(key, values[key])
                if isinstance(source, DTensor):
                    values[key] = (
                        source
                        if source.dtype == self.state_dtype
                        else source.to(self.state_dtype)
                    )
                else:
                    values[key] = source.to(
                        device=parameter.device, dtype=self.state_dtype
                    ).clone()

    @torch.no_grad()
    def step(self, closure: object = None) -> None:  # type: ignore[override]
        if closure is not None:
            raise ValueError("ReducedPrecisionAdamW does not take a closure")
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state["step"] = torch.tensor(0.0)
                    for key in ("exp_avg", "exp_avg_sq"):
                        state[key] = torch.zeros_like(parameter, dtype=self.state_dtype)
                state["step"] += 1
                count = int(state["step"].item())
                p_local = _local_tensor(parameter)
                if p_local.numel() == 0:
                    continue
                adamw_step_tensor(
                    p_local,
                    _local_tensor(parameter.grad),
                    _local_tensor(state["exp_avg"]),
                    _local_tensor(state["exp_avg_sq"]),
                    lr=float(group["lr"]),
                    weight_decay=float(group["weight_decay"]),
                    beta1=float(beta1),
                    beta2=float(beta2),
                    eps=float(group["eps"]),
                    count=count,
                    narrow_state=self.state_dtype != torch.float32,
                    seed=self.seed,
                    stream=_param_stream_id(self._stream[parameter], parameter),
                )


class Bf16GradientBuffers:
    """Hold each parameter's gradient in bf16 between microbatches.

    Autograd still produces an FP32 gradient per parameter, but it lives only
    until a hook folds it into a persistent bf16 buffer with stochastic
    rounding and drops it, so at most one parameter's FP32 gradient exists at a
    time. ``publish`` hands the buffers to the optimizer as ``parameter.grad``.
    """

    def __init__(self, parameters: Iterable[torch.nn.Parameter], seed: int) -> None:
        self.seed = seed
        self._buffers: dict[torch.nn.Parameter, torch.Tensor] = {}
        self._filled: set[torch.nn.Parameter] = set()
        self._generator: torch.Generator | None = None
        for parameter in parameters:
            if parameter.requires_grad and not getattr(
                parameter, "_klab_sparse_row_adagrad", False
            ):
                self._buffers[parameter] = torch.zeros_like(
                    parameter, dtype=torch.bfloat16
                )
                # The hook consumes autograd's FP32 gradient; the bf16 buffer is
                # published as ``grad`` afterwards, which grad_dtype must allow.
                parameter.grad_dtype = None
                parameter.register_post_accumulate_grad_hook(self._fold)
        self._device = next(iter(self._buffers.values())).device

    def begin_update(self, update_index: int) -> None:
        """Forget the previous update's gradients and seed this update's rounding."""
        self._filled.clear()
        self._generator = seeded_generator(self._device, self.seed, update_index)

    def _fold(self, parameter: torch.nn.Parameter) -> None:
        assert self._generator is not None, "begin_update must precede backward"
        gradient, parameter.grad = parameter.grad, None
        assert gradient is not None
        buffer = self._buffers[parameter]
        total = gradient.float()
        if parameter in self._filled:
            total = total + buffer.float()
        self._filled.add(parameter)
        buffer.copy_(stochastic_round_bf16(total, self._generator))

    def publish(self) -> None:
        """Expose the accumulated bf16 gradients as ``parameter.grad``."""
        for parameter in self._filled:
            parameter.grad = self._buffers[parameter]

    def clip_(self, max_norm: float, update_index: int) -> torch.Tensor:
        """Clip the published gradients to ``max_norm`` and return the FP32 norm.

        The norm is taken in FP32, and the scaling is rounded stochastically,
        so a bf16 gradient is clipped as accurately as it is accumulated.
        """
        # In parameter order: the rounding stream is consumed in this order.
        buffers = [
            buffer
            for parameter, buffer in self._buffers.items()
            if parameter in self._filled
        ]
        if not buffers:
            return torch.zeros(())
        norm = torch.linalg.vector_norm(
            torch.stack(
                [torch.linalg.vector_norm(b, dtype=torch.float32) for b in buffers]
            )
        )
        coefficient = torch.clamp(max_norm / (norm + 1e-6), max=1.0)
        if float(coefficient) >= 1.0:
            return norm
        generator = seeded_generator(self._device, self.seed, ~update_index)
        for buffer in buffers:
            buffer.copy_(stochastic_round_bf16(buffer.float() * coefficient, generator))
        return norm
