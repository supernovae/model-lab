"""Shared checkpoint-bound WaymarkCalibration sidecar loading and discovery."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

_VALID_SELECTION_POLICIES: frozenset[str] = frozenset(
    {"veto_then_joint", "veto_only", "4bit_joint"}
)


@dataclass(frozen=True, slots=True)
class WaymarkCalibration:
    """Checkpoint-bound calibration sidecar for production Waymark gating."""

    checkpoint_identity: str
    temperature: float
    veto_threshold: float
    gate_bits: int = 4
    selection_policy: Literal["veto_then_joint", "veto_only", "4bit_joint"] = (
        "veto_then_joint"
    )
    run_id: str | None = None
    checkpoint_relative_path: str | None = None
    diff_visible: bool = False
    spec_visible: bool = False
    min_p_accept: float | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.checkpoint_identity, str)
            or not self.checkpoint_identity.strip()
        ):
            raise ValueError(
                "WaymarkCalibration requires a non-empty checkpoint_identity"
            )
        if isinstance(self.temperature, bool):
            raise TypeError("WaymarkCalibration temperature cannot be bool")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError(
                f"WaymarkCalibration temperature must be finite and > 0, got {self.temperature!r}"
            )
        if isinstance(self.veto_threshold, bool):
            raise TypeError("WaymarkCalibration veto_threshold cannot be bool")
        if not math.isfinite(self.veto_threshold) or not (
            0.0 <= self.veto_threshold <= 1.0
        ):
            raise ValueError(
                f"WaymarkCalibration veto_threshold must be in [0.0, 1.0], got {self.veto_threshold!r}"
            )
        if isinstance(self.gate_bits, bool):
            raise TypeError("WaymarkCalibration gate_bits cannot be bool")
        if self.gate_bits not in (3, 4):
            raise ValueError(
                f"WaymarkCalibration gate_bits must be 3 or 4, got {self.gate_bits!r}"
            )
        if self.selection_policy not in _VALID_SELECTION_POLICIES:
            raise ValueError(
                f"WaymarkCalibration selection_policy must be one of {sorted(_VALID_SELECTION_POLICIES)}, "
                f"got {self.selection_policy!r}"
            )
        if self.min_p_accept is not None:
            if isinstance(self.min_p_accept, bool):
                raise TypeError("WaymarkCalibration min_p_accept cannot be bool")
            if not math.isfinite(self.min_p_accept) or not (
                0.0 <= self.min_p_accept <= 1.0
            ):
                raise ValueError(
                    "WaymarkCalibration min_p_accept must be in [0.0, 1.0], "
                    f"got {self.min_p_accept!r}"
                )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": "klab-waymark-calibration-v1",
            "checkpoint_identity": self.checkpoint_identity,
            "checkpoint_sha256": self.checkpoint_identity,
            "temperature": float(self.temperature),
            "veto_threshold": float(self.veto_threshold),
            "gate_bits": int(self.gate_bits),
            "selection_policy": self.selection_policy,
        }
        if self.run_id is not None:
            payload["run_id"] = self.run_id
        if self.checkpoint_relative_path is not None:
            payload["checkpoint_relative_path"] = self.checkpoint_relative_path
        if self.diff_visible:
            payload["diff_visible"] = True
        if self.spec_visible:
            payload["spec_visible"] = True
        if self.min_p_accept is not None:
            payload["min_p_accept"] = float(self.min_p_accept)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> WaymarkCalibration:
        ident = raw.get("checkpoint_identity") or raw.get("checkpoint_sha256")
        if not ident:
            raise ValueError(
                "WaymarkCalibration sidecar must include checkpoint_identity or checkpoint_sha256"
            )
        if (
            raw.get("checkpoint_identity")
            and raw.get("checkpoint_sha256")
            and str(raw["checkpoint_identity"]) != str(raw["checkpoint_sha256"])
        ):
            raise ValueError(
                "WaymarkCalibration checkpoint_identity disagrees with checkpoint_sha256"
            )
        raw_temp = raw["temperature"]
        raw_thresh = raw["veto_threshold"]
        raw_bits = raw.get("gate_bits", 4)
        if isinstance(raw_temp, bool):
            raise TypeError("WaymarkCalibration temperature cannot be bool")
        if isinstance(raw_thresh, bool):
            raise TypeError("WaymarkCalibration veto_threshold cannot be bool")
        if isinstance(raw_bits, bool):
            raise TypeError("WaymarkCalibration gate_bits cannot be bool")
        raw_diff_vis = raw.get("diff_visible", False)
        if not isinstance(raw_diff_vis, bool):
            raise TypeError("WaymarkCalibration diff_visible must be bool")
        raw_spec_vis = raw.get("spec_visible", False)
        if not isinstance(raw_spec_vis, bool):
            raise TypeError("WaymarkCalibration spec_visible must be bool")
        raw_min_pa = raw.get("min_p_accept")
        if isinstance(raw_min_pa, bool):
            raise TypeError("WaymarkCalibration min_p_accept cannot be bool")
        return cls(
            checkpoint_identity=str(ident),
            temperature=float(raw_temp),
            veto_threshold=float(raw_thresh),
            gate_bits=int(raw_bits),
            selection_policy=str(raw.get("selection_policy", "veto_then_joint")),  # type: ignore[arg-type]
            run_id=str(raw["run_id"]) if raw.get("run_id") is not None else None,
            checkpoint_relative_path=(
                str(raw["checkpoint_relative_path"])
                if raw.get("checkpoint_relative_path") is not None
                else None
            ),
            diff_visible=raw_diff_vis,
            spec_visible=raw_spec_vis,
            min_p_accept=float(raw_min_pa) if raw_min_pa is not None else None,
        )

    @classmethod
    def from_file(cls, path: Path) -> WaymarkCalibration:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, Mapping):
            raise TypeError(
                f"WaymarkCalibration file must contain a JSON object: {path}"
            )
        return cls.from_dict(raw)

    def save(self, path: Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def verify_against_loaded(self, waymark_loaded: Any) -> None:
        """Fail loudly if the loaded Waymark checkpoint identity does not match."""
        identity = getattr(waymark_loaded, "identity", None)
        loaded_sha = (
            identity.get("checkpoint_sha256")
            if isinstance(identity, Mapping)
            else getattr(waymark_loaded, "checkpoint_sha256", None)
        )
        if not loaded_sha:
            raise ValueError(
                "loaded Waymark checkpoint is missing identity['checkpoint_sha256']; "
                "refusing unverified calibration replay"
            )
        if str(loaded_sha) != self.checkpoint_identity:
            raise ValueError(
                f"Waymark calibration checkpoint_identity {self.checkpoint_identity!r} "
                f"does not match loaded checkpoint {str(loaded_sha)!r}"
            )


def load_waymark_calibration(
    path: Path,
    waymark_loaded: Any | None = None,
) -> WaymarkCalibration:
    """Load a ``WaymarkCalibration`` sidecar and verify it against ``waymark_loaded`` if given."""
    cal = WaymarkCalibration.from_file(Path(path))
    if waymark_loaded is not None:
        cal.verify_against_loaded(waymark_loaded)
    return cal


def discover_waymark_calibration(waymark_loaded: Any) -> WaymarkCalibration | None:
    """Discover and verify an adjacent calibration sidecar for ``waymark_loaded`` if present."""
    run_dir = getattr(waymark_loaded, "run", None)
    if not isinstance(run_dir, Path) or not run_dir.is_dir():
        return None
    candidates: list[Path] = []
    identity = getattr(waymark_loaded, "identity", None)
    rel_path = (
        identity.get("checkpoint_relative_path")
        if isinstance(identity, Mapping)
        else None
    )
    if rel_path:
        ckpt_path = run_dir / str(rel_path)
        candidates.append(
            ckpt_path.with_name(f"{ckpt_path.stem}.waymark_calibration.json")
        )
    candidates.append(run_dir / "waymark_calibration.json")
    for path in candidates:
        if path.is_file():
            return load_waymark_calibration(path, waymark_loaded)
    return None


def resolve_waymark_temperature(
    waymark_loaded: Any | None,
    *,
    waymark_calibration_path: Path | None = None,
    waymark_temperature: float | None = None,
) -> tuple[float, str]:
    """Resolve effective Waymark logit temperature and its provenance tag.

    Precedence:
    1. Explicit ``waymark_calibration_path`` (loaded & SHA-256 verified loudly).
    2. Explicit ``waymark_temperature`` (mutually exclusive with ``waymark_calibration_path``).
    3. Auto-discovered adjacent ``*.waymark_calibration.json`` sidecar (verified loudly).
    4. Default ``1.0`` when no sidecar exists.
    """
    if waymark_temperature is not None:
        if isinstance(waymark_temperature, bool):
            raise TypeError("waymark_temperature cannot be bool")
        if not math.isfinite(waymark_temperature) or waymark_temperature <= 0.0:
            raise ValueError(
                f"waymark_temperature must be finite and > 0, got {waymark_temperature!r}"
            )
    if waymark_calibration_path is not None and waymark_temperature is not None:
        raise ValueError(
            "waymark_calibration_path and waymark_temperature are mutually exclusive"
        )
    if waymark_loaded is None:
        if waymark_calibration_path is not None:
            raise ValueError("waymark_calibration_path requires waymark_loaded")
        if waymark_temperature is not None:
            raise ValueError("waymark_temperature requires waymark_loaded")
        return (1.0, "none")
    if waymark_calibration_path is not None:
        cal = load_waymark_calibration(Path(waymark_calibration_path), waymark_loaded)
        return (float(cal.temperature), f"file:{Path(waymark_calibration_path)}")
    if waymark_temperature is not None:
        return (float(waymark_temperature), "explicit_temperature")
    discovered = discover_waymark_calibration(waymark_loaded)
    if discovered is not None:
        return (float(discovered.temperature), "sidecar_auto")
    return (1.0, "default_uncalibrated")


__all__ = [
    "WaymarkCalibration",
    "discover_waymark_calibration",
    "load_waymark_calibration",
    "resolve_waymark_temperature",
]
