"""Check the public analytical path and its integrity refusals."""

import json
import sys

import pytest

from klab.cli.main import main


def _study():
    return {
        "variables": 6,
        "budget": 23,
        "seeds": [7],
        "test_masks": [7, 11, 13, 19, 21, 26, 37, 42],
        "terms": [[0, 1, 2]],
        "worlds": [
            {
                "name": "three-way",
                "kind": "polynomial",
                "coefficients": [
                    {"term": [0, 1], "value": 2},
                    {"term": [0, 1, 2], "value": 3},
                ],
            }
        ],
    }


def _command(tmp_path, monkeypatch, study):
    source = tmp_path / "study.json"
    result = tmp_path / "result.json"
    source.write_text(json.dumps(study), encoding="utf-8")
    monkeypatch.setattr(
        sys,
        "argv",
        ["klab", "data", "binary-design", str(source), "--output", str(result)],
    )
    return result


def test_native_design_recovers_ground_truth_only_with_identifying_information(
    tmp_path, monkeypatch
):
    result = _command(tmp_path, monkeypatch, _study())
    main()
    report = json.loads(result.read_text(encoding="utf-8"))
    assert report["configuration_count"] == 64
    assert report["design_columns"] == 23
    assert len(report["study_sha256"]) == 64
    designs = report["runs"][0]["designs"]
    for case in designs.values():
        assert case["observations"] == 23
        assert not set(case["train_masks"]) & set(report["test_masks"])
        assert case["oracle_rmse"] == 0
    good = designs["informative"]
    assert good["interaction"]["rank"] == 23
    assert good["interaction"]["condition"] >= 1
    assert good["interaction"]["rmse"] < 1e-10
    assert good["interaction"]["coefficient_rmse"] < 1e-10
    assert good["additive"]["rmse"] > 1
    assert good["lookup_rmse"] > 1
    bad = designs["restricted"]
    assert all(mask % 2 == 0 for mask in bad["train_masks"])
    assert bad["interaction"]["rank"] < 23
    assert bad["interaction"]["condition"] is None
    assert "coefficient_rmse" not in bad["interaction"]
    assert bad["interaction"]["rmse"] > 1


def test_duplicate_holdout_is_refused_without_output(tmp_path, monkeypatch):
    spec = _study()
    spec["test_masks"].append(spec["test_masks"][0])
    result = _command(tmp_path, monkeypatch, spec)
    with pytest.raises(SystemExit, match="test masks must be nonempty and unique"):
        main()
    assert not result.exists()
