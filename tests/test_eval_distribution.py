"""A cohort unit is a full native run, not an evaluation receipt."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from klab.cli.entry import main
from klab.evaluation.distribution import compare_distribution


def _study(root: Path) -> Path:
    cohorts = {"repeat": [], "coverage": []}
    for arm, scores in {
        "repeat": {41: (0.4, 0.9, 0.6), 47: (0.2, 0.4, 0.8)},
        "coverage": {41: (0.5, 0.8, 0.9), 47: (0.3, 0.5)},
    }.items():
        for seed, values in scores.items():
            for step, value in enumerate(values, 1):
                run = f"{arm}-{seed}"
                name = f"{run}-{step}.json"
                receipt = {
                    "source": "standalone_decisions",
                    "identity": {
                        "run_id": run,
                        "checkpoint_sha256": hashlib.sha256(name.encode()).hexdigest(),
                        "step": step,
                        "tokens_seen": 100 * step,
                        "config": {"seed": seed},
                        "runtime": {
                            "engine": "pytorch",
                            "backend": "cpu",
                            "precision": "fp32",
                            "framework_version": "test",
                        },
                    },
                    "decisions": {
                        "dataset_sha256": "0" * 64,
                        "protocol": "chatml-single-token-v1",
                        "temperature": 1,
                        "calibration": None,
                        "option_projection_precision": "fp32",
                        "overall": {"accuracy": value},
                    },
                }
                (root / name).write_text(json.dumps(receipt))
                cohorts[arm].append(name)
    path = root / "study.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "evaluation": "decisions",
                "metric": ["overall", "accuracy"],
                "budgets": [100, 200, 300],
                "threshold": 0.75,
                "direction": "at_least",
                "baseline": "repeat",
                "candidate": "coverage",
                "paired_by_seed": True,
                "cohorts": cohorts,
            }
        )
    )
    return path


def test_eval_distribution_cli_counts_seeds_and_reports_incomplete_followup(
    tmp_path,
    monkeypatch,
    capsys,
):
    manifest = _study(tmp_path)
    work_dir = tmp_path / "not-created"
    monkeypatch.setattr(
        sys,
        "argv",
        ["klab", "--work-dir", str(work_dir), "eval-distribution", str(manifest)],
    )
    main()
    output = json.loads(capsys.readouterr().out)
    assert not work_dir.exists()
    assert len(output["trajectories"]["repeat"]) == 2
    at_end = output["budgets"][-1]
    assert at_end["cohorts"]["coverage"] == {
        "empirical_cdf": [
            {"value": 0.9, "count_at_or_below": 1, "fraction_at_or_below": 1.0}
        ],
        "n": 1,
        "min": 0.9,
        "median": 0.9,
        "max": 0.9,
        "total_runs": 2,
        "passing_runs": 1,
    }
    assert at_end["paired_candidate_minus_baseline"]["median"] == pytest.approx(0.3)
    assert at_end["paired_candidate_minus_baseline"]["n"] == 1
    assert (
        output["trajectories"]["repeat"][0]["acquisition"]["status"]
        == "not_sustained_by_horizon"
    )
    assert output["trajectories"]["coverage"][0]["acquisition"] == {
        "status": "interval_censored",
        "lower_exclusive_targets": 100,
        "upper_inclusive_targets": 200,
    }
    assert (
        output["trajectories"]["coverage"][1]["acquisition"]["status"]
        == "incomplete_followup"
    )


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("panel", "evaluation panel, protocol or runtime differs"),
        ("duplicate", "checkpoint receipt was included more than once"),
        ("gap", "contiguous prefix"),
        ("seed_alias", "reuse of a seed"),
    ],
)
def test_eval_distribution_refuses_incompatible_or_duplicate_evidence(
    tmp_path, mutation, message
):
    manifest = _study(tmp_path)
    study = json.loads(manifest.read_text())
    path = tmp_path / "coverage-41-2.json"
    receipt = json.loads(path.read_text())
    if mutation == "panel":
        receipt["decisions"]["dataset_sha256"] = "1" * 64
    elif mutation == "duplicate":
        study["cohorts"]["coverage"].append(path.name)
    elif mutation == "gap":
        study["cohorts"]["coverage"].remove(path.name)
    elif mutation == "seed_alias":
        receipt["identity"]["config"]["seed"] = 61
    path.write_text(json.dumps(receipt))
    manifest.write_text(json.dumps(study))
    with pytest.raises(ValueError, match=message):
        compare_distribution(manifest)
