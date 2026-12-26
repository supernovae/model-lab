"""Regression tests: MLX checkpoint JSON rejects numbers that overflow to infinity.

``parse_constant`` only fires for the literal ``NaN``/``Infinity`` tokens, so a
numeric literal such as ``1e999`` used to reach the default float parser and
load as ``inf`` despite the codec's finiteness contract.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from klab.training.mlx_checkpoints import load_native_state, strict_json


def _write_state(directory: Path, body: str) -> Path:
    path = directory / "training_state.json"
    path.write_text(body, encoding="utf-8")
    return path


@pytest.mark.parametrize("literal", ["1e999", "-1e999", "1E999", "2.0e308"])
def test_strict_json_rejects_overflowing_numbers(tmp_path: Path, literal: str) -> None:
    path = _write_state(tmp_path, f'{{"cumulative_wall_seconds": {literal}}}')
    with pytest.raises(ValueError, match="non-finite JSON number"):
        strict_json(path)


def test_strict_json_rejects_overflow_with_the_offending_literal(
    tmp_path: Path,
) -> None:
    path = _write_state(tmp_path, '{"lineage_best": 1e999}')
    with pytest.raises(ValueError, match=r"non-finite JSON number: 1e999"):
        strict_json(path)


def test_strict_json_accepts_finite_floats(tmp_path: Path) -> None:
    path = _write_state(tmp_path, '{"a": 2.5, "b": 1e-3, "c": 3, "d": 1.7976931348623157e308}')
    state = strict_json(path)
    assert state == {
        "a": 2.5,
        "b": 1e-3,
        "c": 3,
        "d": 1.7976931348623157e308,
    }


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity"])
def test_strict_json_still_rejects_nonfinite_constants(
    tmp_path: Path, literal: str
) -> None:
    path = _write_state(tmp_path, f'{{"a": {literal}}}')
    with pytest.raises(ValueError, match="non-finite JSON number"):
        strict_json(path)


def test_strict_json_still_rejects_duplicate_keys(tmp_path: Path) -> None:
    path = _write_state(tmp_path, '{"a": 1, "a": 2}')
    with pytest.raises(ValueError):
        strict_json(path)


def test_load_native_state_rejects_overflowing_number(tmp_path: Path) -> None:
    _write_state(tmp_path, '{"cumulative_wall_seconds": 1e999}')
    with pytest.raises(ValueError, match=r"non-finite JSON number: 1e999"):
        load_native_state(tmp_path)
