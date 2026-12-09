"""A cohort unit is a full native run, not an evaluation receipt."""

import hashlib
import json
import sys
from pathlib import Path

import pytest

from klab.cli.entry import main
from klab.evaluation.distribution import compare_distribution


def _study(root: Path, scores_by_arm=None) -> Path:
    cohorts = {"repeat": [], "coverage": []}
    if scores_by_arm is None:
        scores_by_arm = {
            "repeat": {41: (0.4, 0.9, 0.6), 47: (0.2, 0.4, 0.8)},
            "coverage": {41: (0.5, 0.8, 0.9), 47: (0.3, 0.5)},
        }
    for arm, scores in scores_by_arm.items():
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


def test_equal_marginals_can_hide_opposite_matched_flips(tmp_path):
    seeds = (41, 43, 47, 49)
    manifest = _study(
        tmp_path,
        {
            "repeat": dict(zip(seeds, [(0,), (0,), (1,), (1,)], strict=True)),
            "coverage": dict(zip(seeds, [(0,), (1,), (0,), (1,)], strict=True)),
        },
    )
    # JSON integer thresholds are valid, and distinct labels may still be trimmed.
    study = json.loads(manifest.read_text())
    study["threshold"] = 1
    study["cohorts"]["coverage "] = study["cohorts"].pop("coverage")
    manifest.write_text(json.dumps(study))
    result = compare_distribution(manifest)
    at_first, _, at_last = result["budgets"]
    assert at_first["cohorts"]["repeat"] == at_first["cohorts"]["coverage"]
    paired = at_first["paired_candidate_minus_baseline"]
    assert paired["threshold_transitions"] == {
        "fail_to_fail": 1,
        "fail_to_pass": 1,
        "pass_to_fail": 1,
        "pass_to_pass": 1,
    }
    assert [d["delta"] for d in paired["by_seed"]] == [0, 1, -1, 0]
    missing = at_last["paired_candidate_minus_baseline"]
    assert missing["missing_pairs"] == 4 and missing["n"] == 0
    assert sum(missing["threshold_transitions"].values()) == 0


def test_eval_distribution_cli_refuses_cohort_collision(tmp_path, monkeypatch, capsys):
    manifest = _study(tmp_path)
    study = json.loads(manifest.read_text())
    # In an unpaired comparison the old parser silently used the shorter list.
    study["paired_by_seed"] = False
    study["cohorts"]["repeat "] = [
        name for name in study["cohorts"]["repeat"] if name.startswith("repeat-47-")
    ]
    manifest.write_text(json.dumps(study))

    monkeypatch.setattr(sys, "argv", ["klab", "eval-distribution", str(manifest)])
    with pytest.raises(
        SystemExit, match="cohort labels collide after whitespace normalization"
    ):
        main()
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize(
    ("field", "value"),
    [("threshold", True), ("threshold", "0.75"), ("paired_by_seed", "yes")],
)
def test_eval_distribution_refuses_manifest_type_coercion(tmp_path, field, value):
    manifest = _study(tmp_path)
    study = json.loads(manifest.read_text())
    study[field] = value
    manifest.write_text(json.dumps(study))
    with pytest.raises(ValueError, match=field):
        compare_distribution(manifest)


@pytest.mark.parametrize(
    ("answer_fields", "accepted"),
    [
        ({"evaluation_mode": "weights_only_answer"}, True),
        ({}, True),  # Legacy native greedy receipt.
        ({"tool_execution": None}, False),
        ({"evaluation_mode": "tool_assisted"}, False),
        ({"protocol": "unrecognized-answer-v1"}, False),
    ],
)
def test_eval_distribution_uses_shared_weights_only_answer_contract(
    tmp_path, answer_fields, accepted
):
    manifest = _study(tmp_path)
    study = json.loads(manifest.read_text())
    study["evaluation"] = "answers"
    manifest.write_text(json.dumps(study))
    for paths in study["cohorts"].values():
        for name in paths:
            path = tmp_path / name
            receipt = json.loads(path.read_text())
            decisions = receipt.pop("decisions")
            receipt["source"] = "standalone_answers"
            receipt["answers"] = {
                "sha256": decisions["dataset_sha256"],
                "protocol": "greedy_first_line_v1",
                "max_new_tokens": 8,
                "overall": decisions["overall"],
                **answer_fields,
            }
            path.write_text(json.dumps(receipt))

    if accepted:
        result = compare_distribution(manifest)
        assert result["budgets"][0]["cohorts"]["repeat"]["n"] == 2
    else:
        with pytest.raises(ValueError, match="expected a weights-only answer receipt"):
            compare_distribution(manifest)
