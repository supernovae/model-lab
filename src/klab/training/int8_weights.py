"""Fixed symmetric INT8 weight grids for numerical training ablations.

This is a numerical reference, not an INT8 matmul, a training loop, or a
checkpoint reader. A caller chooses which matrices to quantize and owns the
scale, code and FP32 AdamW state lifecycle.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import torch

from klab.training.reduced_precision import adamw_step_tensor, seeded_generator

QMAX = 127


@dataclass(frozen=True)
class FixedInt8Grid:
    """Groups along input columns, with FP32 scale and no zero point."""

    scales: torch.Tensor
    group_size: int
    input_width: int | None = None

    def __post_init__(self) -> None:
        if (
            self.scales.ndim != 3
            or self.scales.shape[-1] != 1
            or self.scales.numel() == 0
            or self.scales.dtype != torch.float32
        ):
            raise ValueError("expected FP32 scales shaped [rows, groups, 1]")
        if type(self.group_size) is not int or self.group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if self.input_width is not None and (
            type(self.input_width) is not int
            or self.input_width < 1
            or (self.input_width + self.group_size - 1) // self.group_size
            != self.scales.shape[1]
        ):
            raise ValueError("input_width does not match the number of INT8 groups")

    @property
    def width(self) -> int:
        return (
            self.input_width
            if self.input_width is not None
            else (self.scales.shape[1] * self.group_size)
        )

    @classmethod
    @torch.no_grad()
    def from_initial_weights(
        cls, weights: torch.Tensor, *, group_size: int, headroom: float
    ) -> FixedInt8Grid:
        if weights.ndim != 2 or weights.numel() == 0 or not weights.is_floating_point():
            raise ValueError("INT8 grid requires a nonempty floating point matrix")
        if type(group_size) is not int or group_size < 1:
            raise ValueError("group_size must be a positive integer")
        if not math.isfinite(headroom) or headroom < 1:
            raise ValueError("headroom must be finite and at least 1")
        width = weights.shape[1]
        grouped = weights.detach().float()
        if padding := (-width) % group_size:
            grouped = torch.nn.functional.pad(grouped, (0, padding))
        maxima = (
            grouped.reshape(weights.shape[0], -1, group_size)
            .abs()
            .amax(dim=-1, keepdim=True)
        )
        # A whole zero group must have an explicit nonzero grid. If every
        # group is zero, require a caller-declared scale rather than guess one.
        maximum = maxima.amax()
        if not bool(torch.isfinite(maximum)) or float(maximum) == 0:
            raise ValueError(
                "supply a fixed scale explicitly for all-zero weights; reject nonfinite weights"
            )
        fallback = torch.where(maxima > 0, maxima, maximum)
        scales = fallback * (headroom / QMAX)
        if not bool((torch.isfinite(scales) & (scales > 0)).all()):
            raise ValueError("scale must be finite and positive")
        return cls(scales, group_size, width)

    def _groups(self, value: torch.Tensor) -> torch.Tensor:
        rows, groups, _ = self.scales.shape
        if value.shape != (rows, self.width) or value.device != self.scales.device:
            raise ValueError("tensor shape or device does not match its INT8 grid")
        if padding := groups * self.group_size - self.width:
            value = torch.nn.functional.pad(value, (0, padding))
        return value.reshape(rows, groups, self.group_size)

    def _unpad(self, groups: torch.Tensor) -> torch.Tensor:
        return groups.flatten(1)[:, : self.width]

    @torch.no_grad()
    def refreshed(
        self, weights: torch.Tensor, *, headroom: float = 1.0
    ) -> FixedInt8Grid:
        """Fresh absmax; a zero group retains its previously declared scale."""
        if not math.isfinite(headroom) or headroom < 1:
            raise ValueError("headroom must be finite and at least 1")
        maxima = self._groups(weights).float().abs().amax(dim=-1, keepdim=True)
        candidate = maxima * (headroom / QMAX)
        return FixedInt8Grid(
            torch.where(candidate > 0, candidate, self.scales),
            self.group_size,
            self.width,
        )

    def _round_codes(
        self,
        grid_units: torch.Tensor,
        generator: torch.Generator | None,
    ) -> torch.Tensor:
        grid_units = grid_units.clamp(-QMAX, QMAX)
        if generator is None:
            rounded = grid_units.round()
        else:
            lower = grid_units.floor()
            noise = torch.rand(
                grid_units.shape,
                dtype=torch.float32,
                device=grid_units.device,
                generator=generator,
            )
            rounded = lower + (noise < (grid_units - lower))
        return self._unpad(rounded).to(
            dtype=torch.int8, memory_format=torch.contiguous_format
        )

    @torch.no_grad()
    def quantize(
        self, weights: torch.Tensor, *, generator: torch.Generator | None = None
    ) -> torch.Tensor:
        return self._round_codes(self._groups(weights).float() / self.scales, generator)

    @torch.no_grad()
    def dequantize(
        self, codes: torch.Tensor, *, dtype: torch.dtype = torch.float32
    ) -> torch.Tensor:
        if codes.dtype != torch.int8:
            raise ValueError("expected signed INT8 codes")
        dequantized = self._unpad(self._groups(codes).float() * self.scales)
        return dequantized.to(
            dtype=dtype,
            copy=(self.width % self.group_size != 0),
            memory_format=torch.contiguous_format,
        )


@dataclass(frozen=True)
class Int8UpdateCounts:
    """Device scalars; materialize only at declared telemetry checkpoints."""

    weight_count: int
    subgrid_updates: torch.Tensor
    clipped_targets: torch.Tensor
    changed_codes: torch.Tensor
    changed_scales: torch.Tensor
    code_movement_ss: torch.Tensor
    scale_movement_ss: torch.Tensor
    effective_movement_ss: torch.Tensor


@torch.no_grad()
def adamw_update_int8(
    codes: torch.Tensor,
    grid: FixedInt8Grid,
    gradient: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    *,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    update: int,
    seed: int,
    stream: int,
    diagnostics: bool = False,
    scale_policy: Literal["fixed", "absmax"] = "fixed",
    headroom: float = 1.0,
) -> Int8UpdateCounts | None:
    """Direct AdamW update; only INT8 codes and FP32 moments persist.

    This allocates one matrix of scratch FP32 weights. Distinct named
    matrices must get distinct stable stream IDs; stochastic rounding then
    resumes from the recorded seed, optimizer update number, and stream ID,
    with no new persistent RNG stream or residual buffer. This reference
    assumes the caller handles clipping, finite-gradient gating, and optimizer
    schedule coherently before invoking this primitive.
    """
    if (
        codes.dtype != torch.int8
        or first.dtype != torch.float32
        or second.dtype != torch.float32
    ):
        raise ValueError("INT8 codes and FP32 AdamW moments are required")
    for tensor in (gradient, first, second):
        if tensor.shape != codes.shape or tensor.device != codes.device:
            raise ValueError("gradient and moments must match code shape and device")
    if update < 1:
        raise ValueError("optimizer update must be positive")
    if scale_policy not in ("fixed", "absmax"):
        raise ValueError("scale_policy must be fixed or absmax")
    target = grid.dequantize(codes)
    adamw_step_tensor(
        target,
        gradient,
        first,
        second,
        lr=lr,
        weight_decay=weight_decay,
        beta1=betas[0],
        beta2=betas[1],
        eps=eps,
        count=update,
        narrow_state=False,
        seed=seed,
        stream=stream,
    )
    return writeback_int8(
        codes,
        grid,
        target,
        seed=seed,
        update=update,
        stream=stream,
        diagnostics=diagnostics,
        scale_policy=scale_policy,
        headroom=headroom,
    )


@torch.no_grad()
def writeback_int8(
    codes: torch.Tensor,
    grid: FixedInt8Grid,
    target: torch.Tensor,
    *,
    seed: int,
    update: int,
    stream: int,
    diagnostics: bool = False,
    scale_policy: Literal["fixed", "absmax"] = "fixed",
    headroom: float = 1.0,
) -> Int8UpdateCounts | None:
    if codes.dtype != torch.int8 or not target.is_floating_point():
        raise ValueError("INT8 writeback requires INT8 codes and a floating target")
    if scale_policy not in ("fixed", "absmax") or update < 1:
        raise ValueError("invalid INT8 scale policy or update")
    target_groups = grid._groups(target)
    new_grid = (
        grid.refreshed(target, headroom=headroom) if scale_policy == "absmax" else grid
    )
    old_code_groups = grid._groups(codes).float()
    delta = target_groups - old_code_groups * grid.scales
    # Preserve no-op updates exactly where the scale hasn't changed. Computing
    # float(code * scale) / scale can spuriously land off the lattice.
    anchored = old_code_groups + delta / grid.scales
    if scale_policy == "absmax":
        units = torch.where(
            new_grid.scales == grid.scales, anchored, target_groups / new_grid.scales
        )
    else:
        units = anchored
    stored = grid._round_codes(
        units, seeded_generator(codes.device, seed, update, stream)
    )
    result = None
    if diagnostics:
        intended = delta.abs()
        subgrid = (intended > 0) & (intended < grid.scales)
        # Ignore FP32 roundoff at a group's computed absmax boundary.
        edge = QMAX * (1 + 2 * torch.finfo(torch.float32).eps)
        clipped = (target_groups / new_grid.scales).abs() > edge
        code_delta = (grid._groups(stored).float() - old_code_groups) * new_grid.scales
        scale_delta = old_code_groups * (new_grid.scales - grid.scales)
        result = Int8UpdateCounts(
            weight_count=codes.numel(),
            subgrid_updates=grid._unpad(subgrid).sum(),
            clipped_targets=grid._unpad(clipped).sum(),
            changed_codes=(stored != codes).sum(),
            changed_scales=(new_grid.scales != grid.scales).sum(),
            code_movement_ss=grid._unpad(code_delta).square().sum(),
            scale_movement_ss=grid._unpad(scale_delta).square().sum(),
            effective_movement_ss=grid._unpad(code_delta + scale_delta).square().sum(),
        )
    if scale_policy == "absmax":
        grid.scales.copy_(new_grid.scales)
    codes.copy_(stored)
    return result
