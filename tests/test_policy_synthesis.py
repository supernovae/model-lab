"""Policy synthesis checks through the public collection and evaluation commands."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace

import pytest
from tokenizers import Tokenizer, models

from klab.chat_template import BUILTIN
from klab.cli.main import main
from klab.config.loading import load_config
from klab.data.conversations import iter_rendered_conversations
from klab.tools.protocol import EFFORT_NONE

BUILD = {
    "rules": [
        {"action": "build", "where": {"ready": True, "built": False}},
        {"action": "test", "where": {"built": True, "tested": False}},
    ],
    "default": {"action": "stop"},
}
RERUN = {
    "rules": [
        {"action": "repair", "where": {"repair_needed": True}},
        {"action": "rerun", "where": {"retryable": True, "passed": False}},
        {"action": "rerun", "where": {"repaired": True, "passed": False}},
    ],
    "default": {"action": "stop"},
}


@pytest.fixture
def collection(tmp_path, monkeypatch, capsys):
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            calls.append(request)
            user = request["messages"][-1]["content"]
            if "Simulator source and scoring" in user or "development feedback" in user:
                program = BUILD if "Build and test" in user else RERUN
            else:
                program = {"rules": [], "default": {"action": "execute"}}
            content = json.dumps(program)
            if program["default"]["action"] == "execute" and "Build and test" in user:
                content = "```json\n" + content + "\n```"
            response = json.dumps(
                {
                    "model": request["model"],
                    "choices": [{"message": {"content": content}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 40},
                }
            ).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(response)

    tasks = [
        {
            "id": "compile",
            "family": "build_test",
            "size": 4,
            "step_limit": 8,
            "development": [10],
            "heldout": [20],
        },
        {
            "id": "rerun",
            "family": "targeted_rerun",
            "size": 7,
            "step_limit": 14,
            "development": [10],
            "heldout": [20],
        },
    ]
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(tempfile, "tempdir", tempfile.tempdir)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = threading.Thread(target=server.serve_forever)
        worker.start()
        try:
            config = tmp_path / "study.json"
            config.write_text(
                json.dumps(
                    {
                        "tasks": tasks,
                        "validation_tasks": ["rerun"],
                        "revisions": 1,
                        "seeds": [1],
                        "teacher": {
                            "endpoint": f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                            "model": "fixture",
                            "revision": "a" * 40,
                            "response_format": "json_schema",
                        },
                    }
                )
            )
            monkeypatch.setattr(
                sys,
                "argv",
                ["klab", "data", "synthesize-policies", str(config), "--id", "pilot"],
            )
            main()
        finally:
            server.shutdown()
            worker.join()
    receipt = json.loads(capsys.readouterr().out)
    return config, receipt, calls


def test_verified_policy_exports_fresh_grouped_actions(
    collection, monkeypatch, capsys, tmp_path
):
    from klab.decisions import read_decisions

    _, receipt, _ = collection
    bundle = tmp_path / "action-data"
    task = {
        "id": "compile",
        "family": "build_test",
        "size": 5,
        "step_limit": 10,
        "development": [101, 102],
        "heldout": [201],
    }
    declaration = tmp_path / "actions.json"
    declaration.write_text(
        json.dumps(
            {
                "policy_collection": receipt["output"],
                "teacher_seed": 1,
                "decision_tasks": [task],
            }
        )
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["klab", "data", "policy-decisions", str(declaration), "--output", str(bundle)],
    )
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["policy_receipt_sha256"] == receipt["receipt_sha256"]
    train, _ = read_decisions(bundle / "train.decisions.jsonl")
    validation, _ = read_decisions(bundle / "validation.decisions.jsonl")
    assert {row.group for row in train}.isdisjoint(row.group for row in validation)
    terminal = validation[-1]
    assert terminal.options[terminal.target.index(1)] == "stop"

    from klab.policy_synthesis import decisions

    class BuildReadout:
        def __init__(self, _loaded):
            pass

        def log_probs(self, item, order):
            state = json.loads(item.state)
            for part in state["items"]:
                if part["ready"] and not part["built"]:
                    option = f"build item {part['item']}"
                    break
                if part["built"] and not part["tested"]:
                    option = f"test item {part['item']}"
                    break
            return [float(item.options[i] == option) for i in order], 1

    monkeypatch.setattr(decisions, "DecisionReadout", BuildReadout)
    rollout = tmp_path / "rollout.json"
    rollout_config = {
        "training_actions": str(bundle),
        "rollout_tasks": [{**task, "development": [301], "heldout": [401]}],
    }
    rollout.write_text(json.dumps(rollout_config))
    result = decisions.score_rollouts(SimpleNamespace(identity={}), rollout)
    assert result["rollouts"]["overall"]["success_rate"] == 1
    assert result["rollouts"]["overall"]["mean_excess_success_steps"] == 0
    rollout_config["rollout_tasks"][0]["development"] = [101]
    rollout.write_text(json.dumps(rollout_config))
    with pytest.raises(ValueError, match="reused simulator layout"):
        decisions.score_rollouts(SimpleNamespace(identity={}), rollout)


def test_policy_collection_revises_and_exports_verified_chat(
    collection, monkeypatch, capsys
):
    _, receipt, calls = collection
    assert len(calls) == 8
    assert receipt["trace_pairs"] == receipt["validation_traces"] == 1
    interface = receipt["metrics"]["interface"]["overall"]
    assert interface["attempts"][0]["invalid_program_rate"] == 1.0
    assert interface["attempts"][0]["invalid_program_counts"] == {
        "markdown_fence": 1,
        "invalid_action": 1,
    }
    assert receipt["protocol"]["teacher"]["response_format"] == "json_schema"
    for family, offset in (("build_test", 0), ("targeted_rerun", 4)):
        declared = receipt["response_formats"][family]
        assert declared == calls[offset]["response_format"]
        assert all(
            call["response_format"] == declared for call in calls[offset : offset + 4]
        )
        assert declared["json_schema"]["name"] == f"{family}_program"
    assert (
        receipt["response_formats"]["build_test"]
        != receipt["response_formats"]["targeted_rerun"]
    )
    assert (
        interface["attempts"][1]["completion_rate"]
        == interface["selected"]["completion_rate"]
        == 1.0
    )
    assert interface["selected"]["output_tokens"] == 160
    bundle = Path(receipt["output"])
    revised = json.loads((bundle / "revised.jsonl").read_text())
    assert "development feedback" in revised["messages"][1]["content"]
    rendered = next(
        iter_rendered_conversations(bundle / "revised.jsonl", BUILTIN["agentic_v1"])
    )
    assert rendered.loss_mode == "assistant_only"
    assert all(
        "development feedback" not in rendered.text[start:end]
        for start, end in rendered.supervision_spans
    )
    monkeypatch.setattr(
        sys, "argv", ["klab", "data", "synthesize-policies", "--verify", str(bundle)]
    )
    main()
    assert (
        json.loads(capsys.readouterr().out)["receipt_sha256"]
        == receipt["receipt_sha256"]
    )
    (bundle / "revised.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="output digest differs"):
        main()


def test_checkpoint_evaluation_refuses_exposed_layouts(
    collection, tmp_path, monkeypatch, capsys
):
    config, receipt, _ = collection
    study = json.loads(config.read_text())
    path = tmp_path / "evaluation.json"
    evaluation = {
        "collection": receipt["output"],
        "tasks": [study["tasks"][0]],
        "seeds": [1],
        "revisions": 1,
    }
    path.write_text(json.dumps(evaluation))
    runtime_run = Path(receipt["output"]).parents[1] / "runs/fixture"
    runtime_run.mkdir(parents=True)
    cpu = load_config(Path("examples/post-training/1-instruct.yaml"))
    (runtime_run / "resolved_config.yaml").write_text(cpu.model_dump_json())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "klab",
            "eval",
            "fixture",
            "--checkpoint",
            "step_00000001_gen_000001",
            "--policy-synthesis",
            str(path),
        ],
    )
    with pytest.raises(
        SystemExit, match="overlaps a previously exposed simulator layout"
    ):
        main()

    evaluation["tasks"][0].update(id="transfer", size=5, step_limit=10)
    path.write_text(json.dumps(evaluation))
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.add_special_tokens(list(BUILTIN["agentic_v1"].special_tokens))
    run = tmp_path / "run"
    loaded = SimpleNamespace(
        run=run,
        identity={"checkpoint_sha256": "fixture"},
        config=SimpleNamespace(model=SimpleNamespace(max_seq_len=1024)),
        model=None,
        tokenizer=tokenizer,
        device="cpu",
        engine=None,
    )
    monkeypatch.setattr(
        "klab.evaluation.inference.load_run", lambda *_args, **_kwargs: loaded
    )

    def generate(_model, _tokenizer, prompt, *_args, **_kwargs):
        assert prompt.endswith(BUILTIN["agentic_v1"].generation_prompt + EFFORT_NONE)
        assert "Simulator source and scoring" in prompt
        if "development feedback" not in prompt:
            return prompt + "<|reserved_agent_4|>" * 256, [1] * 256
        assert len(prompt.split("Revise using this development feedback.")[-1]) < 1024
        return prompt + json.dumps(BUILD), [1]

    monkeypatch.setattr("klab.evaluation.generation.generate_with_token_ids", generate)
    main()
    result = json.loads(capsys.readouterr().out)
    assert result["metrics"]["attempts"][0]["invalid_program_rate"] == 1.0
    assert result["metrics"]["selected"]["completion_rate"] == 1.0
    assert result["collection_sha256"] == receipt["receipt_sha256"]
    assert Path(result["output"]).is_file()
