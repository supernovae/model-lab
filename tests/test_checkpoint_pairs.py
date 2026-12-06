from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from test_training import config

from klab.cli.main import main
from klab.evaluation.answers import _accuracy, read_answers, summarize_answer_rows
from klab.evaluation.checkpoint_pairs import compare_answers
from klab.evaluation.inference import load_run, write_inference_result
from klab.lab_records import is_sealed
from klab.training import manifest as artifact_manifest
from klab.training.trainer import train
from klab.verification_proofs import ProofStore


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
                        "category": "reasoning.deduction",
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
    panel_spec, digest = read_answers(panel)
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
                        "category": panel_spec.items[n - 1].category,
                        "kind": "integer",
                        "accepted": [str(n)],
                        "response": x,
                        "finish_reason": "stop",
                        "normalized_answer": x,
                        "correct": str(n) == x,
                        "completion_tokens": 1,
                        "forward_input_positions": 4,
                    }
                    for n, x in enumerate(("1", second), start=1)
                ],
            },
        }
        items = result["answers"]["items"]
        result["answers"].update(
            overall=summarize_answer_rows(items),
            capabilities={
                row["category"]: {
                    **summarize_answer_rows([row]),
                    **_accuracy(row["correct"], 1),
                }
                for row in items
            },
        )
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
    assert all(len(row["architecture_sha256"]) == 64 for row in body["rows"])
    singleton = next(
        row
        for name, row in body["summary"].items()
        if name.startswith("capability:") and row["candidate_minus_baseline"] == 1.0
    )
    assert singleton["items"] == 1
    assert singleton["item_bootstrap_95"] is None
    assert singleton["lower_bound_meets_threshold"] is None


def test_matched_inventory_reuse_preserves_report_and_refuses_same_size_edits(
    evidence, tmp_path, monkeypatch, capsys
):
    declaration, panel, runs = evidence
    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps(declaration))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "private-config"))
    arrays = {
        runs / run_id / "data" / f"{split}.npy"
        for run_id in ("a", "b")
        for split in ("train", "validation")
    }
    bytes_reads = Counter()
    sha256_file = artifact_manifest.sha256_file

    def count_array_reads(path):
        if path in arrays:
            bytes_reads[path] += 1
        return sha256_file(path)

    monkeypatch.setattr(artifact_manifest, "sha256_file", count_array_reads)
    once_per_array = Counter(dict.fromkeys(arrays, 1))
    cold = compare_answers(spec, panel, runs)
    assert bytes_reads == once_per_array
    bytes_reads.clear()
    root = runs.parent
    monkeypatch.setenv("KLAB_WORK_DIR", str(root))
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
            "--reuse-verified-inventory",
        ],
    )
    capsys.readouterr()
    main()  # first invocation hashes and signs the exact artifact bytes
    assert json.loads(capsys.readouterr().out) == cold
    assert bytes_reads == once_per_array
    bytes_reads.clear()

    store = ProofStore(root)
    assert (
        compare_answers(
            spec, panel, runs, proof_store=store, verification_mode="verified_reuse"
        )
        == cold
    )
    assert not bytes_reads
    hits = {
        event.get("path")
        for event in store.diagnostics()["events"]
        if event["reason"] == "hit"
    }
    assert str(runs / "a" / "data" / "train.npy") in hits

    train_path = runs / "a" / "data" / "train.npy"
    original = train_path.read_bytes()
    info = train_path.stat()
    try:
        train_path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        os.utime(train_path, ns=(info.st_atime_ns, info.st_mtime_ns))
        with pytest.raises(ValueError, match="digest mismatch.*train.npy"):
            compare_answers(
                spec, panel, runs, proof_store=store, verification_mode="verified_reuse"
            )
    finally:
        train_path.write_bytes(original)
    assert bytes_reads[train_path] == 1


@pytest.mark.parametrize(
    "field",
    ["checkpoint", "panel", "mode", "receipt", "claim", "overall", "capabilities"],
)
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
        elif field == "overall":
            result["answers"]["overall"]["correct"] = 48
        elif field == "capabilities":
            result["answers"]["capabilities"]["knowledge.recall"]["correct"] = 48
        else:
            result["answers"]["items"][0]["correct"] = False
        path = write_inference_result(runs / "b", "answers", result)
        candidate["result_sha256"] = path.stem.removeprefix("answers-")
    spec.write_text(json.dumps(declaration))
    with pytest.raises(
        ValueError,
        match="digest differs|pinned development|panel, protocol|does not bind|credit differs|summary differs",
    ):
        compare_answers(spec, panel, runs)


def test_answer_pairs_rejects_mixed_architecture_across_real_seeds(evidence, tmp_path):
    from klab.config.models import RunConfig

    given, panel, runs = evidence
    spec = json.loads(json.dumps(given))
    for arm, template_name in (("baseline", "a"), ("candidate", "b")):
        original = runs / template_name
        raw = json.loads((original / "resolved_config.yaml").read_text())
        raw["seed"] += 1
        if arm == "candidate":
            raw["model"]["ffn_dim"] *= 2
        cfg = RunConfig.model_validate(raw)
        run_id = f"{template_name}-second-seed"
        train(cfg, run_id=run_id)
        loaded = load_run(run_id, runs)
        initial = spec[arm]["receipts"][0]
        template = original / "evaluations" / f"answers-{initial['result_sha256']}.json"
        result = json.loads(template.read_text())
        result["identity"] = loaded.identity
        receipt = write_inference_result(loaded.run, "answers", result)
        spec[arm]["receipts"].append(
            {
                "run_id": run_id,
                "checkpoint": Path(loaded.identity["checkpoint_relative_path"]).name,
                "checkpoint_sha256": loaded.identity["checkpoint_sha256"],
                "result_sha256": receipt.stem.removeprefix("answers-"),
                "seed": cfg.seed,
            }
        )
    doc = tmp_path / "mixed-architectures.json"
    doc.write_text(json.dumps(spec))
    with pytest.raises(
        ValueError, match="architecture differs across seeds within arm: candidate"
    ):
        compare_answers(doc, panel, runs)


@pytest.mark.parametrize("effect", [-1.0, 1.0])
def test_constant_item_deltas_keep_observed_effect_but_do_not_decide(effect):
    from klab.evaluation.checkpoint_pairs import _summarize_paired_delta

    summary = _summarize_paired_delta(np.full(4, effect), 0.1)
    assert summary["items"] == 4
    assert summary["candidate_minus_baseline"] == effect
    assert summary["item_bootstrap_95"] == [effect, effect]
    assert summary["lower_bound_meets_threshold"] is None
    assert "degenerate" in summary["threshold_unavailable_reason"]


def test_heterogeneous_item_deltas_can_decide():
    from klab.evaluation.checkpoint_pairs import _summarize_paired_delta

    delta = np.tile([0.5, 1.0], 32)
    for minimum, decision in ((0.4, True), (0.9, False)):
        summary = _summarize_paired_delta(delta, minimum)
        assert summary["candidate_minus_baseline"] == 0.75
        assert summary["lower_bound_meets_threshold"] is decision
        assert summary["threshold_unavailable_reason"] is None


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


def test_cpu_lookup_timing_respects_enable_and_bounded_sampling(monkeypatch):
    import itertools

    import torch

    from klab.model import engram_observation
    from klab.model.engram_observation import EngramObservation, observe_engram
    from klab.model.memory import TokenNgramMemory

    ticks = itertools.count(start=0, step=42)
    clock_calls = []

    def clock():
        clock_calls.append(True)
        return next(ticks)

    monkeypatch.setattr(engram_observation, "perf_counter_ns", clock)
    memory = TokenNgramMemory(32, 31, 2, 4, table_sizes=(31,), vocab_size=64)
    tokens = torch.tensor([[1, 2, 2, 2]])
    hidden = torch.randn(1, 4, 32)
    disabled = EngramObservation()
    reference = memory(hidden, tokens)
    with observe_engram(disabled):
        assert torch.equal(reference, memory(hidden, tokens))
    assert not clock_calls
    assert not disabled.report("enabled")["lookup_latency"]["available"]

    timing = EngramObservation(measure_lookup_latency=True)
    monkeypatch.setattr(timing, "_LOOKUP_SAMPLE_LIMIT", 2)
    with observe_engram(timing):
        for _ in range(11):
            assert torch.equal(reference, memory(hidden, tokens))
    report = timing.report("enabled")["lookup_latency"]
    assert report["scope"] == "device-resident CPU table lookup"
    assert report["eligible_lookup_calls"] == 11
    assert report["sample_count"] == 2
    assert report["p50_ns"] == report["p95_ns"] == 42
    assert len(clock_calls) == 4

    unsupported = EngramObservation(measure_lookup_latency=True, backend="cuda")
    assert unsupported.report("enabled")["lookup_latency"] == {
        "available": False,
        "reason": "lookup latency is supported on CPU only",
    }


@pytest.mark.parametrize(
    ("corrupt", "message"),
    [
        (None, None),
        ("wrong_step", "observation does not bind"),
        ("identity_list", "observation does not bind"),
        ("metrics_list", "missing policy execution scores"),
    ],
)
def test_checkpoint_pair_keeps_native_tool_and_policy_scores_separate(
    evidence, tmp_path, corrupt, message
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
        "identity": {**identity, "step": 0} if corrupt == "wrong_step" else identity,
        "protocol": policy_protocol,
        "suite_sha256": canonical_digest(policy_protocol),
        "collection_sha256": "d" * 64,
        "details": policy_details,
        "metrics": summarize(policy_details, 0),
    }
    if corrupt == "identity_list":
        policy["identity"] = []
    elif corrupt == "metrics_list":
        policy["metrics"] = []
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
    if message:
        with pytest.raises(
            TypeError if corrupt == "metrics_list" else ValueError, match=message
        ):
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
    scatter = json.loads(app.get("plotly_chart")[0].proto.spec)["data"][0]
    overall = scatter["y"].index("overall")
    singleton = scatter["y"].index("frequency_stratum:rare")
    assert scatter["error_x"]["array"][overall] is not None
    assert scatter["error_x"]["array"][singleton] is None
    assert scatter["error_x"]["arrayminus"][singleton] is None
    assert scatter["customdata"][singleton] == [1, "fewer than two items"]


@pytest.mark.parametrize("variant", ["matched", "schedule", "validation"])
def test_dense_control_with_real_ngram_checkpoint(evidence, tmp_path, variant):
    from klab.config.models import RunConfig

    declaration, panel, runs = evidence
    spec = json.loads(json.dumps(declaration))
    original = runs / "a"
    raw = json.loads((original / "resolved_config.yaml").read_text())
    raw["model"].update(
        memory="ngram", memory_table_size=257, memory_ngram_size=3, memory_dim=16
    )
    if variant == "schedule":
        # Same 32 committed targets but a different block schedule.
        raw["training"].update(seq_len=8, micro_batch_size=4)
    if variant == "validation":
        raw["dataset"]["validation_max_tokens"] = 1024
    cfg = RunConfig.model_validate(raw)
    name = f"ngram-{variant}"
    train(cfg, run_id=name)
    loaded = load_run(name, runs)
    candidate = spec["candidate"]
    previous = candidate["receipts"][0]
    template = runs / "b" / "evaluations" / f"answers-{previous['result_sha256']}.json"
    result = json.loads(template.read_text())
    result["identity"] = loaded.identity
    result["answers"]["lexical_engram"] = "enabled"
    path = write_inference_result(loaded.run, "answers", result)
    candidate["lexical_engram"] = "enabled"
    previous.update(
        run_id=name,
        checkpoint=Path(loaded.identity["checkpoint_relative_path"]).name,
        checkpoint_sha256=loaded.identity["checkpoint_sha256"],
        result_sha256=path.stem.removeprefix("answers-"),
    )
    doc = tmp_path / "comparison.json"
    doc.write_text(json.dumps(spec))
    if variant != "matched":
        with pytest.raises(
            ValueError, match="verified exposure protocol and validation bytes"
        ):
            compare_answers(doc, panel, runs)
        return
    report = compare_answers(doc, panel, runs)
    baseline, engram = report["rows"]
    assert baseline["dense_architecture"]
    assert not engram["dense_architecture"]
    assert baseline["training_sha256"] == engram["training_sha256"]
    assert baseline["validation_sha256"] == engram["validation_sha256"]
    assert (
        baseline["observed_exposure"]["protocol_sha256"]
        != engram["observed_exposure"]["protocol_sha256"]
    )
    assert baseline["matched_exposure"] == engram["matched_exposure"]

    # A same-size mutation must not be accepted from saved digests alone.
    validation = loaded.run / "data" / "validation.npy"
    contents = validation.read_bytes()
    validation.write_bytes(contents[:-1] + bytes([contents[-1] ^ 1]))
    with pytest.raises(ValueError, match="validation.npy"):
        compare_answers(doc, panel, runs)


def test_dense_control_rejects_other_mixers(tmp_path):
    from klab.config.darkmatter import SubspaceBusConfig
    from klab.evaluation.checkpoint_pairs import _dense_baseline

    cfg = config(tmp_path)
    assert _dense_baseline(cfg)
    model = cfg.model.model_copy(
        update={"subspace_bus": SubspaceBusConfig(enabled=True)}
    )
    assert not _dense_baseline(cfg.model_copy(update={"model": model}))
    for kind in ("sliding_window", "mla", "gated_deltanet"):
        attention = cfg.attention.model_copy(update={"kind": kind})
        assert not _dense_baseline(cfg.model_copy(update={"attention": attention}))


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
    assert row["observations"][0]["engram_telemetry"]["available"] is False
    assert paired["summary"]["overall"]["candidate_minus_baseline"] == 0.5
    wrong_telemetry = json.loads(json.dumps(report))
    wrong_telemetry["answers"]["engram_telemetry"] = {
        "available": True,
        "condition": "bypassed",
    }
    wrong_receipt = write_inference_result(root / "a", "answers", wrong_telemetry)
    original_digest = ref["observations"][0]["result_sha256"]
    ref["observations"][0]["result_sha256"] = wrong_receipt.stem.removeprefix(
        "answers-"
    )
    comparison.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="Engram telemetry condition differs"):
        compare_answers(comparison, panel, root)
    ref["observations"][0]["result_sha256"] = original_digest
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


def test_answer_pairs_exports_native_staging_and_immediate_parent(evidence, tmp_path):
    from klab.config.models import RunConfig
    from klab.staging import stage

    given, panel, runs = evidence
    spec = json.loads(json.dumps(given))
    parent = spec["baseline"]["receipts"][0]
    raw = json.loads((runs / "a" / "resolved_config.yaml").read_text())
    raw["training"]["parent_checkpoint"] = str(
        runs / "a" / "checkpoints" / parent["checkpoint"]
    )
    cfg = RunConfig.model_validate(raw)
    bundle = stage(cfg, tmp_path / "stage", through="warmup")
    name = train(cfg, run_id="promoted-phase", stage_bundle=bundle)
    loaded = load_run(name, runs)
    ref = spec["candidate"]["receipts"][0]
    previous = runs / "b" / "evaluations" / f"answers-{ref['result_sha256']}.json"
    result = json.loads(previous.read_text())
    result["identity"] = loaded.identity
    receipt = write_inference_result(loaded.run, "answers", result)
    ref.update(
        run_id=name,
        checkpoint=Path(loaded.identity["checkpoint_relative_path"]).name,
        checkpoint_sha256=loaded.identity["checkpoint_sha256"],
        result_sha256=receipt.stem.removeprefix("answers-"),
    )
    doc = tmp_path / "comparison.json"
    doc.write_text(json.dumps(spec))

    rows = compare_answers(doc, panel, runs)["rows"]
    fresh, child = [row["phase_lineage"] for row in rows]
    assert fresh["continuation_kind"] == "FRESH"
    assert not fresh["staging"]["available"]
    assert not fresh["immediate_parent"]["available"]
    assert child["continuation_kind"] == "PROMOTED"
    assert child["run_purpose"] == "training"
    assert child["immediate_parent"]["checkpoint_sha256"] == parent["checkpoint_sha256"]
    assert child["immediate_parent"]["run_id"] == "a"
    assert child["exposure"]["scope"]["origin_run_id"] == name
    assert child["exposure"]["scope"]["counter_basis"] == "new run"
    staged = child["staging"]
    assert [row["stage"] for row in staged["stages"]] == [
        "CONFIGURED",
        "INSPECTED",
        "VALIDATED",
        "SMOKE_TEST",
        "WARMUP",
    ]
    assert [row["purpose"] for row in staged["pilot_reports"]] == ["smoke", "warmup"]
    assert (
        staged["stage_bundle_sha256"]
        == json.loads((bundle / "bundle.json").read_text())["sha256"]
    )
    assert rows[1]["compute_energy_teacher_cost"]["teacher_cost"]["value"] is None

    artifact = loaded.run / "stage_evidence.json"
    original = artifact.read_bytes()
    mutated = original.replace(b"WARMUP", b"FAILED", 1)
    assert len(mutated) == len(original) and mutated != original
    artifact.write_bytes(mutated)
    # Fail via the lineage verifier itself, even without the full input audit.
    spec["require_matched_dense_baseline"] = False
    doc.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="stage_evidence.json"):
        compare_answers(doc, panel, runs)


def test_phase_lineage_refuses_inconsistent_native_receipts(tmp_path):
    from klab.evaluation.checkpoint_pairs import _bound_phase_lineage

    manifest = {
        "run_id": "child",
        "continuation_kind": "RESUMED",
        "checkpoint_sha256": "a" * 64,
    }
    checkpoint = {"parent_checkpoint_sha256": "b" * 64, "manifest_sha256": "c" * 64}
    with pytest.raises(ValueError, match="disagree about the immediate parent"):
        _bound_phase_lineage(tmp_path, {}, manifest, checkpoint)
    checkpoint.update(
        parent_checkpoint_sha256=manifest["checkpoint_sha256"],
        exposure={"scope": {"run_id": "different", "continuation": "RESUMED"}},
    )
    with pytest.raises(ValueError, match="exposure lineage disagrees"):
        _bound_phase_lineage(tmp_path, {}, manifest, checkpoint)
