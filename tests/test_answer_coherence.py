"""Controls separate statistical agreement from conditional dependence and truth."""

import itertools
import json
import sys

import pytest

from klab.cli.entry import main
from klab.evaluation.coherence import summarize_coherence


def test_heterogeneous_but_conditionally_independent_fixture():
    # Enumerate the product measure exactly in each context, not a finite lucky draw.
    worlds, strata = {}, {}
    for label, cutoff in (("easy", 3), ("hard", 1)):
        for i, coordinates in enumerate(itertools.product(range(4), repeat=4)):
            key = f"{label}-{i}"
            worlds[key] = tuple(x < cutoff for x in coordinates)
            strata[key] = label
    report = summarize_coherence(worlds, strata=strata, draws=999, seed=77)
    pooled, adjusted, null = (
        report["pooled"],
        report["difficulty_adjusted"],
        report["permutation_null"],
    )
    assert pooled["slot_accuracy"] == [0.5] * 4
    assert pooled["independence_baseline"] == 1 / 16
    assert pooled["complete_worlds"] == 82
    assert pooled["maximum_feasible"] == 0.5
    assert pooled["normalized_excess"] > 0.22
    assert adjusted["independence_baseline"] == 82 / 512
    assert adjusted["normalized_excess"] == 0
    assert null["central_95_interval"][0] <= 82 / 512 <= null["central_95_interval"][1]
    assert null["mean"] == adjusted["independence_baseline"]
    assert 0 < null["monte_carlo_se_of_mean"]
    assert summarize_coherence(worlds, strata=strata, draws=999, seed=77) == report


def test_a_stable_incorrect_shortcut_can_maximize_coherence():
    # Scalar rule 2*x, where a spurious output of 0 always agrees with itself.
    # Whole-answer scoring (not coherence) refuses the intervention x=1.
    worlds = {str(x): tuple(0 == 2 * x for _ in range(4)) for x in (0, 1)}
    report = summarize_coherence(worlds, draws=99)
    assert report["pooled"]["normalized_excess"] == 1
    assert report["pooled"]["complete_world_accuracy"] == 0.5
    assert report["pooled"]["correct_member_counts"] == [1, 0, 0, 0, 1]
    assert report["difficulty_adjusted"] is None


def test_negative_excess_and_zero_headroom_are_not_clamped():
    report = summarize_coherence({"a": (True, False), "b": (False, True)}, draws=99)
    assert report["pooled"]["normalized_excess"] == -1
    for row in ((False, False), (True, True)):
        degenerate = summarize_coherence({"a": row}, strata={"a": "one"}, draws=99)
        assert degenerate["pooled"]["normalized_status"] == "zero_headroom"
        assert degenerate["pooled"]["normalized_excess"] is None
        assert degenerate["difficulty_adjusted"]["normalized_excess"] is None


def _receipt(checkpoint, worlds):
    items, groups = [], []
    for idx, flags in enumerate(worlds):
        members = [f"w{idx}-{j}" for j in range(len(flags))]
        items.extend(
            {"id": key, "correct": result}
            for key, result in zip(members, flags, strict=True)
        )
        groups.append(
            {
                "id": f"w{idx}",
                "category": "joint",
                "members": members,
                "correct": all(flags),
            }
        )
    return {
        "source": "standalone_answers",
        "identity": {"checkpoint_sha256": checkpoint, "runtime": {"backend": "cpu"}},
        "answers": {
            "sha256": "a" * 64,
            "protocol": "greedy_first_line_v1",
            "max_new_tokens": 8,
            "items": items,
            "groups": {"items": groups},
        },
    }


def test_answer_coherence_cli_batches_existing_receipts_without_a_run_store(
    tmp_path, monkeypatch, capsys
):
    first, second, strata = (
        tmp_path / f"{name}.json" for name in ("one", "two", "strata")
    )
    first.write_text(json.dumps(_receipt("1" * 64, [(True, True), (False, False)])))
    second.write_text(json.dumps(_receipt("2" * 64, [(False, True), (True, False)])))
    strata.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "category": "joint",
                "panel_sha256": "a" * 64,
                "world_strata": {"w0": "same", "w1": "same"},
            }
        )
    )
    workdir = tmp_path / "not-created"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "klab",
            "--work-dir",
            str(workdir),
            "answer-coherence",
            str(first),
            str(second),
            "--category",
            "joint",
            "--strata",
            str(strata),
        ],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert not workdir.exists()
    assert [r["pooled"]["normalized_excess"] for r in report["receipts"]] == [1, -1]
    assert report["panel_sha256"] == "a" * 64
    assert len(report["strata_sha256"]) == 64


@pytest.mark.parametrize(
    ("mutator", "message"),
    [
        ("overlap", "disjoint members"),
        ("membership", "ordered group membership"),
        ("bad_void", "native group verdict"),
        ("bad_strata", "every selected world"),
        ("padded_strata", "unpadded"),
        ("plain", "no native groups"),
        ("missing_category", "no worlds in category"),
    ],
)
def test_refuses_incompatible_coherence_inputs(tmp_path, mutator, message):
    from klab.evaluation.coherence import score_answer_coherence

    receipt = _receipt("1" * 64, [(True, True), (False, False)])
    a, b, strata = (tmp_path / f"{name}.json" for name in ("one", "two", "strata"))
    a.write_text(json.dumps(receipt))
    receipt["identity"]["checkpoint_sha256"] = "2" * 64
    groups = receipt["answers"]["groups"]["items"]
    if mutator == "overlap":
        groups[1]["members"][0] = groups[0]["members"][0]
    elif mutator == "membership":
        groups[0]["members"].reverse()
    elif mutator == "bad_void":
        groups[0]["correct"] = False
    elif mutator == "plain":
        receipt["answers"].pop("groups")
    elif mutator == "missing_category":
        for group in groups:
            group["category"] = "other"
    else:
        strata.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "category": "joint",
                    "panel_sha256": "a" * 64,
                    "world_strata": (
                        {"w0": "same", "w1": "same "}
                        if mutator == "padded_strata"
                        else {"w0": "same"}
                    ),
                }
            )
        )
    b.write_text(json.dumps(receipt))
    with pytest.raises(ValueError, match=message):
        score_answer_coherence(
            [a, b], "joint", strata if strata.exists() else None, draws=99, seed=12
        )


def test_permutation_null_matches_two_row_enumeration():
    # Of the four permutations of the two remaining columns, only one
    # places both successes on the first slot's one correct row.
    worlds = {"a": (True, True, True), "b": (False, False, False)}
    null = summarize_coherence(worlds, draws=10_000, seed=7)["permutation_null"]
    assert null["mean"] == 1 / 8
    assert null["simulated_mean"] == pytest.approx(1 / 8, abs=0.01)
    assert null["p_at_or_above"] == pytest.approx(0.25, abs=0.02)
    assert null["p_at_or_below"] == 1.0


@pytest.mark.parametrize("indent", [None, 2])
def test_duplicate_receipt_ignores_serialization(tmp_path, indent):
    from klab.evaluation.coherence import score_answer_coherence

    receipt = _receipt("1" * 64, [(True, True), (False, False)])
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps(receipt))
    b.write_text(json.dumps(receipt, sort_keys=indent is not None, indent=indent))
    with pytest.raises(ValueError, match="duplicate answer receipt"):
        score_answer_coherence([a, b], "joint", None, draws=20, seed=42)
