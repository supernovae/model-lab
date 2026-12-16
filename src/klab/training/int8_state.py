"""Opt-in INT8 projection state for the native eager PyTorch engine."""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Literal

import torch
from torch import nn

from klab.engines.base import EngineNonFiniteError
from klab.training.int8_weights import FixedInt8Grid, Int8UpdateCounts, writeback_int8

SCALE = ".int8_scale"
CODE = ".int8_code"
PROJECTION = re.compile(
    r"blocks\.[0-9]+\.(?:attention\.(?:q_proj|k_proj|v_proj|out_proj)|ffn\.(?:gate|up|down))\.weight"
)


def is_projection(name: str) -> bool:
    return PROJECTION.fullmatch(name) is not None


@dataclass(frozen=True)
class Int8Layout:
    """Manifest-bound checkpoint format; no projection-wide master in direct mode."""

    storage: Literal["direct", "master"]
    group_size: int

    @classmethod
    def parse(cls, value: object) -> Int8Layout:
        if (
            not isinstance(value, dict)
            or set(value) != {"storage", "group_size"}
            or value["storage"] not in ("direct", "master")
            or type(value["group_size"]) is not int
            or not 1 <= value["group_size"] <= 1024
        ):
            raise ValueError("invalid INT8 checkpoint layout")
        return cls(value["storage"], value["group_size"])

    def record(self) -> dict[str, str | int]:
        return {"storage": self.storage, "group_size": self.group_size}

    def code_name(self, name: str) -> str:
        return name if self.storage == "direct" else name + CODE

    def scale_shape(self, shape: tuple[int, int]) -> tuple[int, int, int]:
        rows, width = shape
        return rows, math.ceil(width / self.group_size), 1

    def packed(
        self, weights: Mapping[str, torch.Tensor], *, check_values: bool = True
    ) -> dict[str, tuple[torch.Tensor, FixedInt8Grid]]:
        """Check scope, actual storage, dimensions and optional tensor values."""
        names = {name for name in weights if is_projection(name)}
        scale_names = {key for key in weights if key.endswith(SCALE)}
        code_names = {key for key in weights if key.endswith(CODE)}
        if (
            not names
            or scale_names != {name + SCALE for name in names}
            or (
                code_names
                != (
                    {name + CODE for name in names}
                    if self.storage == "master"
                    else set()
                )
            )
        ):
            raise ValueError("INT8 checkpoint projection/scale inventory differs")
        result = {}
        for name in sorted(names):
            codes = weights[self.code_name(name)]
            scales = weights[name + SCALE]
            if (
                codes.ndim != 2
                or codes.numel() == 0
                or codes.dtype != torch.int8
                or tuple(scales.shape) != self.scale_shape(tuple(codes.shape))
                or scales.dtype != torch.float32
                or (
                    self.storage == "master"
                    and (
                        weights[name].dtype != torch.float32
                        or weights[name].shape != codes.shape
                    )
                )
            ):
                raise ValueError(
                    f"INT8 checkpoint tensors have the wrong dtype or shape: {name}"
                )
            if check_values and (
                not bool((torch.isfinite(scales) & (scales > 0)).all())
                or bool((codes == -128).any())
                or (
                    self.storage == "master"
                    and not bool(torch.isfinite(weights[name]).all())
                )
            ):
                raise ValueError(f"INT8 checkpoint tensors have invalid values: {name}")
            result[name] = (
                codes,
                FixedInt8Grid(scales, self.group_size, codes.shape[1]),
            )
        return result

    def materialize(
        self, weights: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """A read-only inference view; never used as state for INT8 resume."""
        tensors = {
            n: t
            for n, t in weights.items()
            if not n.endswith((SCALE, CODE)) and not is_projection(n)
        }
        for name, (codes, grid) in self.packed(weights).items():
            tensors[name] = grid.dequantize(codes)
        return tensors


@dataclass(frozen=True)
class ProjectionState:
    parameter: nn.Parameter
    codes: torch.Tensor
    grid: FixedInt8Grid


class Int8ProjectionState:
    """Owns the INT8 resident view; model Parameter identities stay stable.

    The direct arm has empty FP32 Parameter storage between windows. Both arms
    execute the same original dense modules with temporary FP32 dequantized
    Parameters and BF16 autocast. AdamW is the native optimizer in both arms.
    """

    def __init__(
        self,
        model: nn.Module,
        layout: Int8Layout,
        initial_weights: Mapping[str, torch.Tensor] | None,
    ) -> None:
        self.layout = layout
        selected = {
            name: param
            for name, param in sorted(model.named_parameters())
            if is_projection(name)
        }
        if not selected or any(
            p.dtype != torch.float32 or p.ndim != 2 for p in selected.values()
        ):
            raise ValueError("INT8 training needs unique FP32 dense block projections")
        restored = (
            layout.packed(initial_weights) if initial_weights is not None else None
        )
        if restored is not None and restored.keys() != selected.keys():
            raise ValueError("INT8 checkpoint projection names differ from model")
        if initial_weights is not None:
            other = {
                name: tensor
                for name, tensor in initial_weights.items()
                if not name.endswith((SCALE, CODE))
                and (layout.storage == "master" or name not in selected)
            }
            missing, unexpected = model.load_state_dict(other, strict=False)
            expected_missing = set(selected) if layout.storage == "direct" else set()
            if set(missing) != expected_missing or unexpected:
                raise ValueError("INT8 checkpoint ordinary weights differ from model")
        self.entries: dict[str, ProjectionState] = {}
        for name, param in selected.items():
            if restored is None:
                grid = FixedInt8Grid.from_initial_weights(
                    param, group_size=layout.group_size, headroom=1.0
                )
                codes = grid.quantize(param)
                if layout.storage == "master":
                    param.data = grid.dequantize(codes)
            else:
                codes, saved_grid = restored[name]
                if codes.shape != param.shape:
                    raise ValueError(f"INT8 projection shape mismatch: {name}")
                grid = FixedInt8Grid(
                    saved_grid.scales.to(param.device),
                    layout.group_size,
                    codes.shape[1],
                )
                codes = codes.to(param.device)
            self.entries[name] = ProjectionState(param, codes, grid)
        self._active = False
        self._optimizer_ready = False
        self._masters: dict[str, torch.Tensor] = {}
        self._sentinels: dict[str, torch.Tensor] = {}
        # Leave original shapes in place until native AdamW groups are built.

    def park(self) -> None:
        for name, entry in self.entries.items():
            entry.parameter.grad = None
            if self.layout.storage == "direct":
                if name not in self._sentinels:
                    self._sentinels[name] = entry.parameter.new_empty((0, 0))
                entry.parameter.data = self._sentinels[name]
            elif name in self._masters:
                entry.parameter.data = self._masters[name]
        self._masters.clear()
        self._active = False
        self._optimizer_ready = False

    @contextmanager
    def materialized(self) -> Iterator[None]:
        if self._active:
            raise RuntimeError("nested INT8 projection materialization is unsupported")
        self._active = True
        try:
            for name, entry in self.entries.items():
                if self.layout.storage == "master":
                    self._masters[name] = entry.parameter.detach()
                entry.parameter.data = entry.grid.dequantize(entry.codes)
            yield
        finally:
            self.park()

    def prepare_optimizer(self) -> None:
        if not self._active or self._optimizer_ready:
            raise RuntimeError(
                "INT8 optimizer preparation requires a live update window"
            )
        for name, master in self._masters.items():
            self.entries[name].parameter.data = master
        self._optimizer_ready = True

    def commit(self, update: int, seed: int, diagnostics: bool) -> dict[str, float]:
        if not self._active or not self._optimizer_ready:
            raise RuntimeError("INT8 writeback requires a prepared optimizer update")
        if not bool(
            torch.stack(
                [
                    torch.isfinite(entry.parameter).all()
                    for entry in self.entries.values()
                ]
            ).all()
        ):
            raise EngineNonFiniteError("nonfinite INT8 AdamW projection target")
        totals: list[Int8UpdateCounts] = []
        for stream, entry in enumerate(self.entries.values()):
            count = writeback_int8(
                entry.codes,
                entry.grid,
                entry.parameter,
                seed=seed,
                update=update,
                stream=stream,
                scale_policy="absmax",
                diagnostics=diagnostics,
            )
            if count is not None:
                totals.append(count)
        if not totals:
            return {}
        return {
            "int8/weight_count": float(sum(count.weight_count for count in totals)),
            **{
                f"int8/{field}": float(
                    torch.stack([getattr(c, field) for c in totals]).sum()
                )
                for field in (
                    "subgrid_updates",
                    "clipped_targets",
                    "changed_codes",
                    "changed_scales",
                    "code_movement_ss",
                    "scale_movement_ss",
                    "effective_movement_ss",
                )
            },
        }

    def checkpoint_tensors(
        self, model: nn.Module
    ) -> Iterator[tuple[str, torch.Tensor, bool]]:
        if self._active:
            raise RuntimeError("cannot checkpoint temporary INT8 projection views")
        trainable = {
            n
            for n, p in model.named_parameters(remove_duplicate=False)
            if p.requires_grad
        }
        for name, tensor in model.state_dict().items():
            entry = self.entries.get(name)
            if entry is None:
                yield name, tensor, name in trainable
                continue
            if self.layout.storage == "master":
                yield name, tensor, True
            yield (
                self.layout.code_name(name),
                entry.codes,
                self.layout.storage == "direct",
            )
            yield name + SCALE, entry.grid.scales, False
