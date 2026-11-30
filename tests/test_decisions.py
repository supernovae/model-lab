"""Native preparation, checkpoint scoring, and HTTP readout for typed decisions."""

from __future__ import annotations

import json
import sys

import pytest
from test_serving import request, running
from test_training import config

from klab.canonical import canonical_digest
from klab.cli.main import main
from klab.config.models import DatasetConfig, RunConfig, TokenizerTrainConfig
from klab.data.tokenizer import train_tokenizer
from klab.decisions import LABELS, Decision, DecisionReadout
from klab.evaluation.inference import load_run
from klab.training.manifest import sha256_file
from klab.training.trainer import train


def decision(number, **changes):
    return {
        "id": f"d-{number}",
        "group": f"case-{number}",
        "category": "dispatch",
        "kind": "choice",
        "state": f"Bay {number} is open. Bay 0 is closed.",
        "question": "Where should the cart go?",
        "options": [f"bay-{number}: The open bay", "bay-0: The closed bay"],
        "target": [1, 0],
        **changes,
    }


def write_data(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return str(path)


def cli(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["klab", *map(str, args)])
    main()


@pytest.mark.parametrize("layout", ["paired_truth", "system_one"])
def test_import_grouped_decisions(tmp_path, monkeypatch, capsys, layout):
    from klab.data import sources

    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(sources, "hub_identity", lambda *args, **kwargs: {})
    if layout == "paired_truth":
        mapping = {
            "layout": layout,
            "category": "dispatch",
            "original_state": "original",
            "edited_state": "edited",
            "original_label": "before",
            "edited_label": "after",
        }
        kinds = {"truth": "truth"}

        def row(number):
            return {
                "id": str(number),
                "question": "Can delivery proceed?",
                "original": [f"Truck {number} is here.", "Bay is free."],
                "edited": [f"Truck {number} is here.", "Bay is occupied."],
                "before": "yes",
                "after": "no",
            }

        invalid = {**row(3), "edited": ["The truck left.", "Bay is occupied."]}
        splits = {"train": [invalid, row(1), row(4)], "validation": [row(2)]}
    else:
        mapping = {"layout": layout, "category": None}
        kinds = {"score": "ordinal", "noul": "truth"}

        def row(number):
            return {
                "id": str(number),
                "state": f"Delivery {number} uses the west bay.",
                "questions": json.dumps(
                    {
                        "open": {
                            "type": "noul",
                            "instructions": "Is the west bay open?",
                        },
                        "load": {
                            "type": "score",
                            "instructions": "How busy is the bay?",
                            "criteria": ["Idle", "Busy"],
                        },
                    }
                ),
                "answers": json.dumps(
                    {
                        "open": {"type": "noul", "noul": 0.25},
                        "load": {"type": "score", "probabilities": {"1": 1, "0": 0}},
                    }
                ),
            }

        splits = {"train": [row(1), row(4)], "validation": [row(2)]}
    monkeypatch.setattr(
        sources, "stream_hub", lambda *args, label, **kwargs: iter(splits[label])
    )
    declaration = tmp_path / "source.json"
    declaration.write_text(
        json.dumps(
            {
                "decision_source": {
                    "kind": "huggingface",
                    "repo_id": "example/dispatch",
                    "revision": "a" * 40,
                    "config": "dispatch",
                },
                "license": "CC0-1.0",
                "attribution": "Dispatch exercise",
                "decision_columns": mapping,
                "kinds": kinds,
                "allowed_categories": ["dispatch"],
                "splits": {"train": "train", "validation": "validation"},
                "max_source_rows": 10,
                "max_selected_rows": 3,
            }
        )
    )
    output = tmp_path / "imported"
    cli(monkeypatch, "data", "import-decisions", declaration, "--output", output)
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["rows"] == {"train": 2, "validation": 2}
    first, second = map(
        json.loads, (output / "train.decisions.jsonl").read_text().splitlines()
    )
    assert first["group"] == second["group"] == "dispatch:1"
    if layout == "paired_truth":
        assert receipt["selection"]["train"]["pair_edit_excluded"] == 1
        assert first["question"] == second["question"]
        assert (first["target"], second["target"]) == ([0, 1], [1, 0])
    else:
        assert first["target"] == [0.75, 0.25]
        assert second["target"] == [0, 1]
        assert second["options"] == ["0: Idle", "1: Busy"]


def test_typed_decisions_use_verified_checkpoint_and_native_serving(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "state"))
    train_path = write_data(tmp_path / "train.jsonl", map(decision, range(1, 17)))
    validation_path = write_data(
        tmp_path / "val.jsonl",
        [
            decision(17, complexity=2),
            decision(18, kind="truth", options=["no", "yes"], target=[0.2, 0.8]),
            decision(19, kind="ordinal", options=["0: low", "1: high"]),
        ],
    )
    bundle = tmp_path / "decisions"
    cli(
        monkeypatch,
        "data",
        "prepare-decisions",
        "--train",
        train_path,
        "--validation",
        validation_path,
        "--output",
        bundle,
    )
    assert json.loads(capsys.readouterr().out)["rows"] == {"train": 16, "validation": 3}
    data = DatasetConfig(
        source="local_chat",
        chat_template="chatml",
        license="CC0-1.0",
        train_path=bundle / "train.jsonl",
        validation_path=bundle / "validation.jsonl",
        cache_dir=tmp_path / "prepared",
        train_max_documents=16,
        validation_max_documents=3,
        train_max_tokens=4096,
        validation_max_tokens=1024,
    )
    tokenizer = train_tokenizer(
        TokenizerTrainConfig(
            schema_version=1,
            vocab_size=320,
            min_frequency=1,
            max_documents=16,
            output_dir=tmp_path / "decision-tokenizer",
            dataset=data,
        )
    )
    options = config(tmp_path).model_dump()
    options["dataset"] = data.model_dump()
    options["tokenizer"]["path"] = tokenizer
    options["model"].update(vocab_size=320, max_seq_len=256)
    options["training"].update(seq_len=128, max_steps=1)
    options["optimizer"]["warmup_steps"] = 0
    settings = RunConfig.model_validate(options)
    train(settings, run_id="decisions")
    capsys.readouterr()
    evaluation_path = tmp_path / "evaluation.jsonl"
    evaluation_path.write_text(
        (tmp_path / "val.jsonl").read_text()
        + json.dumps(decision(21, kind="truth", options=["no", "yes"]))
        + "\n"
        + json.dumps(
            decision(20, state="unknown " * 300, kind="truth", options=["yes", "no"])
        )
        + "\n"
    )
    cli(
        monkeypatch,
        "eval",
        "decisions",
        "--runs-dir",
        settings.logging.root_dir,
        "--decisions",
        evaluation_path,
    )
    result = json.loads(capsys.readouterr().out)["decisions"]
    assert result["overall"]["items"] == 5
    assert result["overall"]["answer_coverage"] == 0.8
    assert result["items"][-1]["error"] == "context_length_exceeded"
    assert result["slices"]["kind"]["truth"]["truth_recall"] == {
        "yes": {"items": 1, "recall": 0.0},
        "no": {"items": 1, "recall": result["items"][-2]["accuracy"]},
    }
    assert (
        result["overall"]["truth_balanced_accuracy"]
        == result["items"][-2]["accuracy"] / 2
    )
    assert result["slices"]["complexity"]["2"]["items"] == 1
    assert set(result["slices"]["kind"]) == {"choice", "ordinal", "truth"}
    loaded = load_run("decisions", settings.logging.root_dir)
    with running(loaded, decisions=True) as server:
        status, response = request(
            server,
            "/v1/systemone",
            {
                "model": "test-model",
                "state": decision(17)["state"],
                "questions": {
                    "decision": {
                        "type": "choice",
                        "instructions": decision(17)["question"],
                        "criteria": {
                            "bay-17": "The open bay",
                            "bay-0": "The closed bay",
                        },
                    },
                    "fact": {
                        "type": "noul",
                        "instructions": "Is Bay 17 open?",
                        "criteria": {"true": "Open", "false": "Closed"},
                    },
                },
            },
        )
        assert status == 200
        assert response["usage"]["completion_tokens"] == 0
        assert 0 <= response["answers"]["fact"]["noul"] <= 1
        refused, _ = request(
            server,
            "/v1/systemone",
            {
                "model": "test-model",
                "state": "unknown " * 300,
                "questions": {
                    "fact": {"type": "noul", "instructions": "Is this known?"}
                },
            },
        )
        assert refused == 422
        distribution = response["answers"]["decision"]["probabilities"]
        assert sum(distribution.values()) == pytest.approx(1)
        assert list(distribution.values()) == pytest.approx(
            list(result["items"][0]["probabilities"].values())
        )
    assert (
        result["items"][0]["rotated_probabilities"].keys()
        == result["items"][0]["probabilities"].keys()
    )
    assert sum(result["items"][0]["rotated_probabilities"].values()) == pytest.approx(1)

    import torch

    readout = DecisionReadout(loaded)
    head = torch.nn.Linear(1, loaded.config.model.vocab_size, bias=False)
    with torch.no_grad():
        head.weight[readout.option_tokens[0], 0] = 40
        head.weight[readout.option_tokens[1], 0] = 40.03
    monkeypatch.setattr(loaded.model, "output", head)
    monkeypatch.setattr(
        loaded.model,
        "forward_with_aux",
        lambda *_args, **_kwargs: (torch.ones(1, 1, 1), None),
    )
    monkeypatch.setattr(
        "klab.runtime.precision_context",
        lambda *_: torch.autocast("cpu", dtype=torch.bfloat16),
    )
    values, _ = readout.log_probs(Decision.model_validate(decision(17)), [0, 1])
    assert values[1] - values[0] == pytest.approx(0.03, abs=1e-5)


def test_decision_preparation_refuses_group_overlap(tmp_path, monkeypatch, capsys):
    train_path = write_data(tmp_path / "train.jsonl", [decision(1)])
    val_path = write_data(tmp_path / "val.jsonl", [decision(2, group="case-1")])
    output = tmp_path / "result"
    with pytest.raises(SystemExit, match="decision group.*overlaps"):
        cli(
            monkeypatch,
            "data",
            "prepare-decisions",
            "--train",
            train_path,
            "--validation",
            val_path,
            "--output",
            output,
        )
    assert not output.exists()


def test_prepare_decisions_mixes_shards_and_rotates_only_training(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "state"))
    first = decision(1, options=["north", "east", "west"], target=[0, 1, 0])
    second = decision(2)
    train = write_data(tmp_path / "train.jsonl", [first])
    extra = write_data(tmp_path / "extra.jsonl", [second])
    validation = write_data(tmp_path / "val.jsonl", [decision(3)])
    base = ["data", "prepare-decisions", "--train", train, "--validation", validation]
    original = tmp_path / "original"
    cli(monkeypatch, *base, "--output", original)
    capsys.readouterr()
    augmented = tmp_path / "augmented"
    cli(
        monkeypatch,
        *base,
        "--train",
        extra,
        "--rotate-train-options",
        "--output",
        augmented,
    )
    receipt = json.loads(capsys.readouterr().out)
    digests = [sha256_file(tmp_path / name) for name in ("train.jsonl", "extra.jsonl")]
    assert receipt["train_shards"] == digests
    assert receipt["inputs"]["train"] == canonical_digest(digests)
    assert receipt["train_option_order"] == "cyclic"
    assert receipt["rendered_training_rows"] == 5
    assert receipt["rows"] == {"train": 2, "validation": 1}
    assert (augmented / "validation.jsonl").read_bytes() == (
        original / "validation.jsonl"
    ).read_bytes()

    labels = []
    for line in (augmented / "train.jsonl").read_text().splitlines():
        prompt, reply = json.loads(line)["messages"]
        options = json.loads(prompt["content"])["options"]
        if len(options) == 3:
            label = reply["content"]
            assert options[label] == "east"
            labels.append(label)
    assert sorted(labels) == list(LABELS[:3])

    duplicate = tmp_path / "duplicate"
    with pytest.raises(SystemExit, match="duplicate training decision ID"):
        cli(monkeypatch, *base, "--train", train, "--output", duplicate)
    assert not duplicate.exists()


def test_prepare_decisions_balances_hard_truth_per_category(
    tmp_path, monkeypatch, capsys
):
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "state"))
    truth = {"kind": "truth", "options": ["no", "yes"]}
    train = write_data(
        tmp_path / "train.jsonl",
        [
            decision(1, **truth),
            decision(2, **truth),
            decision(3, target=[0, 1], **truth),
            decision(4, target=[0.3, 0.7], **truth),
            decision(5),
            decision(7, category="returns", **truth),
            decision(8, category="returns", target=[0, 1], **truth),
            decision(9, category="returns", target=[0, 1], **truth),
            decision(10, category="returns", target=[1, 0.0000005], **truth),
        ],
    )
    validation = write_data(tmp_path / "val.jsonl", [decision(6)])
    bundle = tmp_path / "bundle"
    cli(
        monkeypatch,
        "data",
        "prepare-decisions",
        "--train",
        train,
        "--validation",
        validation,
        "--balance-train-truth",
        "--rotate-train-options",
        "--output",
        bundle,
    )
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["train_truth_balance"] == {
        "dispatch": {"before": {"yes": 1, "no": 2}, "after": {"yes": 2, "no": 2}},
        "returns": {"before": {"yes": 2, "no": 1}, "after": {"yes": 2, "no": 2}},
    }
    assert receipt["rows"]["train"] == 9
    assert receipt["rendered_training_rows"] == 22
    assert len((bundle / "train.decisions.jsonl").read_text().splitlines()) == 9
    renders = (bundle / "train.jsonl").read_text().splitlines()
    assert sum("Bay 3 is open" in line for line in renders) == 4
    assert sum("Bay 4 is open" in line for line in renders) == 2
