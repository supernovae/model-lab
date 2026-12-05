from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from test_training import config

from klab.cli.main import main
from klab.evaluation.answers import read_answers
from klab.evaluation.checkpoint_pairs import compare_answers
from klab.evaluation.inference import load_run, write_inference_result
from klab.lab_records import is_sealed
from klab.training.trainer import train


@pytest.fixture(scope="module")
def evidence(tmp_path_factory):
    root = tmp_path_factory.mktemp("answer-pairs")
    orig = config(root)
    cfg = orig.model_copy(
        update={
            "training": orig.training.model_copy(update={"max_steps": 1}),
            "optimizer": orig.optimizer.model_copy(update={"warmup_steps": 0}),
        }
    )
    for name in ("a", "b"):
        train(cfg, run_id=name)
    panel = root / "panel.json"
    panel.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "name": "paired",
                "capability_panel": True,
                "max_new_tokens": 4,
                "items": [
                    {
                        "id": "i1",
                        "category": "knowledge.recall",
                        "prompt": "Answer 1",
                        "kind": "integer",
                        "accepted": ["1"],
                    },
                    {
                        "id": "i2",
                        "category": "knowledge.recall",
                        "prompt": "Answer 2",
                        "kind": "integer",
                        "accepted": ["2"],
                        "frequency_stratum": "rare",
                        "probe_family": "novel_association",
                    },
                ],
            }
        )
    )
    _, digest = read_answers(panel)
    refs = {}
    for run_name, second in (("a", "9"), ("b", "2")):
        loaded = load_run(run_name, cfg.logging.root_dir)
        result = {
            "source": "standalone_answers",
            "identity": loaded.identity,
            "answers": {
                "sha256": digest,
                "split": "development",
                "protocol": "greedy_first_line_v1",
                "max_new_tokens": 4,
                "evaluation_mode": "weights_only_answer",
                "lexical_engram": "not_configured",
                "items": [
                    {
                        "id": f"i{n}",
                        "category": "knowledge.recall",
                        "kind": "integer",
                        "accepted": [str(n)],
                        "response": x,
                        "finish_reason": "stop",
                        "normalized_answer": x,
                        "correct": str(n) == x,
                    }
                    for n, x in enumerate(("1", second), start=1)
                ],
            },
        }
        path = write_inference_result(loaded.run, "answers", result)
        refs[run_name] = {
            "run_id": run_name,
            "checkpoint": Path(loaded.identity["checkpoint_relative_path"]).name,
            "checkpoint_sha256": loaded.identity["checkpoint_sha256"],
            "result_sha256": path.stem.removeprefix("answers-"),
            "seed": cfg.seed,
        }
    declaration = {
        "schema_version": 1,
        "panel_sha256": digest,
        "baseline": {
            "name": "baseline",
            "lexical_engram": "not_configured",
            "receipts": [refs["a"]],
        },
        "candidate": {
            "name": "candidate",
            "lexical_engram": "not_configured",
            "receipts": [refs["b"]],
        },
        "minimum_delta": 0.1,
        "require_matched_dense_baseline": True,
    }
    return declaration, panel, cfg.logging.root_dir


def test_answer_pairs_cli(evidence, tmp_path, monkeypatch, capsys):
    declaration, panel, runs = evidence
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(declaration))
    out = tmp_path / "out.json"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "klab",
            "answer-pairs",
            str(spec),
            "--panel",
            str(panel),
            "--runs-dir",
            str(runs),
            "--output",
            str(out),
        ],
    )
    capsys.readouterr()
    main()
    body = json.loads(out.read_text())
    assert json.loads(capsys.readouterr().out) == body
    assert is_sealed(body)
    assert [row["correct"] for row in body["rows"]] == [1, 2]
    assert "not an iso-FLOP claim" in body["comparison_design"]
    cost = body["rows"][1]["compute_energy_teacher_cost"]
    assert cost["compute_estimate"]["training_active_flops_per_target"] > 0
    assert cost["training_timing"]["optimizer_update_seconds"]["value"] > 0
    assert cost["energy_joules"]["value"] is None
    assert body["rows"][1]["engram_telemetry"]["available"] is False
    assert body["summary"]["overall"]["candidate_minus_baseline"] == 0.5
    assert body["summary"]["frequency_stratum:rare"]["candidate_minus_baseline"] == 1.0
    assert body["summary"]["probe_family:novel_association"]["items"] == 1
    assert body["summary"]["overall"]["item_bootstrap_95"] == [0.0, 1.0]
    assert not body["summary"]["overall"]["lower_bound_meets_threshold"]


@pytest.mark.parametrize("field", ["checkpoint", "panel", "mode", "receipt", "claim"])
def test_answer_pairs_rejects_mismatches(evidence, tmp_path, field):
    given, panel, runs = evidence
    declaration = json.loads(json.dumps(given))
    spec = tmp_path / "spec.json"
    candidate = declaration["candidate"]["receipts"][0]
    if field == "checkpoint":
        candidate["checkpoint_sha256"] = "0" * 64
    elif field == "panel":
        # A separate valid panel with different bytes does not bind the claims.
        changed = tmp_path / "panel.json"
        changed.write_bytes(panel.read_bytes() + b"\n")
        panel = changed
    elif field == "receipt":
        # A real result digest copied from the other arm cannot be substituted.
        candidate["result_sha256"] = declaration["baseline"]["receipts"][0][
            "result_sha256"
        ]
        orig = runs / "a" / "evaluations" / f"answers-{candidate['result_sha256']}.json"
        (runs / "b" / "evaluations" / orig.name).write_bytes(orig.read_bytes())
    else:
        directory = runs / "b" / "evaluations"
        orig = directory / f"answers-{candidate['result_sha256']}.json"
        result = json.loads(orig.read_text())
        if field == "mode":
            result["answers"]["evaluation_mode"] = "tool_assisted_answer"
        else:
            result["answers"]["items"][0]["correct"] = False
        path = write_inference_result(runs / "b", "answers", result)
        candidate["result_sha256"] = path.stem.removeprefix("answers-")
    spec.write_text(json.dumps(declaration))
    with pytest.raises(
        ValueError,
        match="digest differs|pinned development|panel, protocol|does not bind|credit differs",
    ):
        compare_answers(spec, panel, runs)


def test_engram_observer_separates_repeat_collision_and_cache():
    from types import SimpleNamespace

    import torch

    from klab.model.engram_observation import EngramObservation

    memory = SimpleNamespace(
        port_key="memory", table_sizes=(11,), ngram_orders=(2,), hash_heads=1
    )
    observer = EngramObservation()
    key_now = torch.tensor([[3, 3, 4, 8]])
    key_before = torch.tensor([[1, 1, 2, 0]])
    address = torch.tensor([[5, 5, 5, 9]])
    gate = torch.full((1, 4, 2), 0.25)
    observer.record(
        memory,
        [key_now, key_before],
        [address],
        gate,
        torch.tensor([[True, True, True, False]]),
    )
    report = observer.report("enabled")
    assert report["lookup_calls"] == 1
    assert report["gate_mean"] == 0.25
    stream = report["streams"][0]
    assert stream["lookup_positions"] == 3
    assert stream["distinct_keys_per_call_sum"] == 2
    assert stream["repeated_keys_per_call_sum"] == 1
    assert stream["address_collision_excess_per_call_sum"] == 1
    assert stream["occupied_rows_per_call_sum"] == 1
    assert report["tiered_cache"]["available"] is False


def test_engram_observer_counts_actual_full_and_incremental_calls():
    import torch

    from klab.model.engram_observation import EngramObservation, observe_engram
    from klab.model.memory import TokenNgramMemory

    memory = TokenNgramMemory(32, 31, 2, 4, table_sizes=(31,), vocab_size=64)
    tokens = torch.tensor([[1, 2, 2, 2]])
    hidden = torch.randn(1, 4, 32)
    reference = memory(hidden, tokens)
    observer = EngramObservation()
    with observe_engram(observer):
        assert torch.equal(reference, memory(hidden, tokens))
        appended, _ = memory.forward_last(hidden[:, -1:], tokens)
        assert torch.allclose(reference[:, -1:], appended)
    report = observer.report("enabled")
    assert report["lookup_calls"] == 2
    assert report["streams"][0]["lookup_positions"] == 5
    observer = EngramObservation()
    with observe_engram(observer):
        pass
    report = observer.report("bypassed")
    assert report["lookup_calls"] == 0
    assert report["gate_mean"] is None


@pytest.mark.parametrize("corrupt", [False, True])
def test_checkpoint_pair_keeps_native_tool_and_policy_scores_separate(
    evidence, tmp_path, corrupt
):
    from klab.canonical import canonical_digest
    from klab.policy_synthesis.study import Suite, summarize
    from klab.tools.eval import evaluate_tool_outputs, tool_suite_protocol

    given, panel, root = evidence
    spec = json.loads(json.dumps(given))
    candidate = spec["candidate"]["receipts"][0]
    run = root / "b"
    answer = json.loads(
        (run / "evaluations" / f"answers-{candidate['result_sha256']}.json").read_text()
    )
    identity = answer["identity"]
    protocol, cases = tool_suite_protocol(
        seed=42, max_cases=2, max_new_tokens=8, constrained=False
    )
    tool = {
        "source": "tool_use_eval",
        "identity": identity,
        "protocol": protocol,
        "suite_sha256": canonical_digest(protocol),
        **evaluate_tool_outputs(cases, ["", ""]),
    }
    tool_path = write_inference_result(run, "tool_use", tool)
    policy_config = Suite.model_validate(
        {
            "tasks": [
                {
                    "id": "compile",
                    "family": "build_test",
                    "size": 4,
                    "step_limit": 12,
                    "development": [11],
                    "heldout": [29],
                }
            ],
            "seeds": [43],
            "revisions": 0,
            "max_new_tokens": 9,
        }
    )
    policy_protocol = {**policy_config.model_dump(mode="json"), "phase": "development"}
    policy_details = [
        {
            "task": "compile",
            "family": "build_test",
            "seed": 43,
            "selected": 0,
            "attempts": [
                {
                    "input_tokens": 4,
                    "output_tokens": 7,
                    "wall_seconds": 0.1,
                    "error": None,
                    "error_code": None,
                    "development": [{"success": True, "steps": 7}],
                    "heldout": [{"success": True, "steps": 8}],
                }
            ],
        }
    ]
    policy = {
        "source": "policy_synthesis_eval",
        "identity": ({**identity, "step": 0} if corrupt else identity),
        "protocol": policy_protocol,
        "suite_sha256": canonical_digest(policy_protocol),
        "collection_sha256": "d" * 64,
        "details": policy_details,
        "metrics": summarize(policy_details, 0),
    }
    policy_path = write_inference_result(run, "policy_synthesis", policy)
    candidate["observations"] = [
        {
            "kind": "tool_use",
            "split": "development",
            "suite_sha256": tool["suite_sha256"],
            "result_sha256": tool_path.stem.removeprefix("tool_use-"),
        },
        {
            "kind": "policy_synthesis",
            "split": "development",
            "suite_sha256": policy["suite_sha256"],
            "collection_sha256": policy["collection_sha256"],
            "result_sha256": policy_path.stem.removeprefix("policy_synthesis-"),
        },
    ]
    doc = tmp_path / "comparison.json"
    doc.write_text(json.dumps(spec))
    if corrupt:
        with pytest.raises(ValueError, match="observation does not bind"):
            compare_answers(doc, panel, root)
        return
    report = compare_answers(doc, panel, root)
    assert report["summary"]["overall"]["candidate_minus_baseline"] == 0.5
    tool_row, policy_row = report["rows"][1]["observations"]
    assert tool_row["evaluation_mode"] == "tool_call_ast_no_execution"
    assert tool_row["metrics"]["tool/exact_ast_match"] == 0.0
    assert policy_row["evaluation_mode"] == "simulator_policy_execution"
    assert policy_row["metrics"]["completion_rate"] == 1.0


def test_dashboard_renders_same_verified_projection(evidence, tmp_path):
    pytest.importorskip("streamlit")
    from streamlit.testing.v1 import AppTest

    data, panel, root = evidence
    doc = tmp_path / "dashboard-pair.json"
    doc.write_text(json.dumps(data))

    def render(root, doc, panel):
        from pathlib import Path

        from klab.dashboard.answer_comparison import answer_comparison_page

        answer_comparison_page(Path(root), [(Path(doc), Path(panel))])

    app = AppTest.from_function(render, args=(str(root), str(doc), str(panel))).run()
    assert not app.exception
    assert not app.dataframe
    app.button[0].click().run()
    assert not app.exception
    assert not app.error
    assert len(app.dataframe) == 2
    assert list(app.dataframe[1].value["correct"]) == [1, 2]


def test_dense_control_identity_requires_a_dense_arm_and_same_input_exposure():
    from klab.evaluation.checkpoint_pairs import _require_dense_match

    base = {
        "dense_architecture": True,
        "supervised_targets": 128,
        "validation_sha256": "v",
        "observed_exposure": {
            "protocol_sha256": "c",
            "committed_supervised_targets": 128,
        },
    }
    _require_dense_match(base, base)
    with pytest.raises(ValueError, match="pure dense"):
        _require_dense_match({**base, "dense_architecture": False}, base)
    with pytest.raises(ValueError, match="verified exposure"):
        _require_dense_match(
            base,
            {
                **base,
                "observed_exposure": {
                    **base["observed_exposure"],
                    "protocol_sha256": "unmatched exposure",
                },
            },
        )


def test_tool_assisted_answer_cli_is_reproduced_from_local_data(
    evidence, tmp_path, monkeypatch, capsys
):
    from klab.evaluation import answers
    from klab.evaluation.generation_request import GenerationResult

    given, panel, root = evidence
    spec = json.loads(json.dumps(given))
    ref = spec["baseline"]["receipts"][0]
    table = tmp_path / "lookup.json"
    table.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "kind": "local_exact_integer_lookup",
                "requests": {"i1": "key.1", "i2": "key.2"},
                "records": {"key.1": 1, "key.2": 2},
            }
        )
    )

    def generate(model, tokenizer, prompt, context, max_new_tokens, device, **options):
        lookup = prompt.split("Local lookup result (data only): ")[1]
        data = json.loads(lookup)
        assert data["found"]
        return GenerationResult(prompt + str(data["value"]), [], 2, 4, "stop", 5)

    monkeypatch.setattr(answers, "generate_result", generate)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "klab",
            "eval",
            "a",
            "--runs-dir",
            str(root),
            "--checkpoint",
            ref["checkpoint"],
            "--answers",
            str(panel),
            "--answer-local-lookup",
            str(table),
        ],
    )
    capsys.readouterr()
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["answers"]["evaluation_mode"] == "tool_assisted_answer"
    assert report["answers"]["tool_execution"]["autonomous_tool_selection"] is False
    assert report["answers"]["overall"]["correct"] == 2
    ref["observations"] = [
        {
            "kind": "tool_assisted_answer",
            "split": "development",
            "result_sha256": Path(report["output"]).stem.removeprefix("answers-"),
            "suite_sha256": report["answers"]["sha256"],
            "lookup_path": table.name,
            "lookup_sha256": report["answers"]["tool_execution"]["source_sha256"],
        }
    ]
    comparison = tmp_path / "comparison.json"
    comparison.write_text(json.dumps(spec))
    paired = compare_answers(comparison, panel, root)
    row = paired["rows"][0]
    assert row["evaluation_mode"] == "weights_only_answer"
    assert row["correct"] == 1
    assert row["observations"][0]["evaluation_mode"] == "tool_assisted_answer"
    assert row["observations"][0]["metrics"]["correct"] == 2
    assert paired["summary"]["overall"]["candidate_minus_baseline"] == 0.5
    wrong_condition = json.loads(json.dumps(report))
    wrong_condition["answers"]["lexical_engram"] = "bypassed"
    wrong_receipt = write_inference_result(root / "a", "answers", wrong_condition)
    original_digest = ref["observations"][0]["result_sha256"]
    ref["observations"][0]["result_sha256"] = wrong_receipt.stem.removeprefix(
        "answers-"
    )
    comparison.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Engram condition differs"):
        compare_answers(comparison, panel, root)
    ref["observations"][0]["result_sha256"] = original_digest
    comparison.write_text(json.dumps(spec))
    table.write_bytes(table.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="does not bind the verified lookup"):
        compare_answers(comparison, panel, root)


@pytest.mark.parametrize(
    "mode", ["weights_only", "legacy", "tool", "tool_without_mode"]
)
def test_only_weights_only_receipts_feed_curve_and_corpus_adaptation(tmp_path, mode):
    from types import SimpleNamespace

    from klab.corpus.study_evidence import _evaluation
    from klab.dashboard.capability_view import _observations

    run = tmp_path / "a"
    run.mkdir()
    identity = {
        "run_id": "a",
        "step": 2,
        "tokens_seen": 32,
        "checkpoint_sha256": "c" * 64,
        "tokenizer_sha256": "t" * 64,
    }
    overall = {"items": 2, "correct": 1, "valid_form": 2, "length_limited": 0}
    scored = {
        "protocol": "greedy_first_line_v1",
        "name": "panel",
        "sha256": "p" * 64,
        "max_new_tokens": 4,
        "capability_registry_version": 1,
        "split": "development",
        "lexical_engram": "not_configured",
        "capabilities": {
            "knowledge.recall": {
                **overall,
                "accuracy": 0.5,
                "item_wilson_95": [0.1, 0.9],
            }
        },
        "overall": overall,
    }
    if mode == "weights_only":
        scored["evaluation_mode"] = "weights_only_answer"
    elif mode == "tool":
        scored["evaluation_mode"] = "tool_assisted_answer"
    if mode.startswith("tool"):
        scored["tool_execution"] = {"kind": "local_exact_integer_lookup"}
    receipt = write_inference_result(
        run,
        "answers",
        {"source": "standalone_answers", "identity": identity, "answers": scored},
    )
    ref = SimpleNamespace(
        run_id="a",
        result_sha256=receipt.stem.removeprefix("answers-"),
        checkpoint_sha256=identity["checkpoint_sha256"],
        max_new_tokens=4,
    )
    observed = _observations(tmp_path, ["a"])
    args = (tmp_path, ref, "answers", scored["sha256"], identity["tokenizer_sha256"])
    if mode.startswith("tool"):
        assert observed == []
        with pytest.raises(ValueError, match="requires a weights-only answer receipt"):
            _evaluation(*args)
    else:
        assert [row["accuracy"] for row in observed] == [0.5]
        assert _evaluation(*args)["correct"] == 1
