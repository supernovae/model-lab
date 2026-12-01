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


def test_isolated_soft_decisions_calibration_and_serving(tmp_path, monkeypatch, capsys):
    import numpy as np
    import torch

    from klab.data.packing import TokenBlockDataset, prepare_data
    from klab.data.tokenizer import load_tokenizer
    from klab.decisions import load_decision_calibration

    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "state"))
    train_rows = [
        decision(1, target=[0.25, 0.75]),
        decision(
            2,
            options=["north", "east", "west"],
            target=[0.1, 0.7, 0.2],
        ),
        decision(3, kind="truth", options=["no", "yes"], target=[0.15, 0.85]),
        decision(4, kind="ordinal", options=["0: idle", "1: busy"], target=[0.4, 0.6]),
    ]
    val_rows = [
        decision(11, target=[0.2, 0.8]),
        decision(12, kind="truth", options=["no", "yes"], target=[0.1, 0.9]),
        decision(13, kind="ordinal", options=["0: idle", "1: busy"], target=[0.3, 0.7]),
    ]
    cal_rows = [
        decision(21, kind="truth", options=["no", "yes"], target=[0.0, 1.0]),
        decision(22, kind="truth", options=["no", "yes"], target=[0.0, 1.0]),
        decision(23, kind="truth", options=["no", "yes"], target=[0.0, 1.0]),
        decision(24, kind="truth", options=["no", "yes"], target=[1.0, 0.0]),
        decision(25, target=[1.0, 0.0]),
        decision(26, target=[0.0, 1.0]),
        decision(27, target=[1.0, 0.0]),
        decision(28, target=[0.0, 1.0]),
    ]
    train_path = write_data(tmp_path / "soft-train.jsonl", train_rows)
    val_path = write_data(tmp_path / "soft-val.jsonl", val_rows)
    cal_path = write_data(tmp_path / "soft-cal.jsonl", cal_rows)
    bundle = tmp_path / "soft-bundle"
    cli(
        monkeypatch,
        "data",
        "prepare-decisions",
        "--train",
        train_path,
        "--validation",
        val_path,
        "--loss-mode",
        "decision_kl",
        "--rotate-train-options",
        "--balance-rotations",
        "--output",
        bundle,
    )
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["loss_mode"] == "decision_kl"
    assert receipt["train_rotation_weighting"] == "inverse_option_count"
    assert receipt["rendered_training_rows"] == 9

    data_cfg = DatasetConfig(
        source="local_chat",
        chat_template="chatml",
        license="CC0-1.0",
        train_path=bundle / "train.jsonl",
        validation_path=bundle / "validation.jsonl",
        cache_dir=tmp_path / "prepared-soft",
        train_max_documents=16,
        validation_max_documents=8,
        train_max_tokens=4096,
        validation_max_tokens=2048,
    )
    tok_path = train_tokenizer(
        TokenizerTrainConfig(
            schema_version=1,
            vocab_size=320,
            min_frequency=1,
            max_documents=16,
            output_dir=tmp_path / "soft-tok",
            dataset=data_cfg,
        )
    )
    options = config(tmp_path).model_dump()
    options["dataset"] = data_cfg.model_dump()
    options["tokenizer"]["path"] = tok_path
    options["model"].update(vocab_size=320, max_seq_len=256)
    options["training"].update(
        seq_len=160,
        max_steps=2,
        max_tokens=8,
        micro_batch_size=2,
        gradient_accumulation=2,
        isolate_documents=True,
        decision_brier_weight=0.25,
    )
    options["optimizer"]["warmup_steps"] = 0
    settings = RunConfig.model_validate(options)

    # Refusal check: a document exceeding seq_len must fail closed under isolate_documents.
    too_small = settings.model_copy(
        update={
            "dataset": settings.dataset.model_copy(
                update={"cache_dir": tmp_path / "prepared-too-small"}
            ),
            "training": settings.training.model_copy(update={"seq_len": 24}),
        }
    )
    with pytest.raises(ValueError, match="longest isolated document needs"):
        prepare_data(too_small, load_tokenizer(tok_path))

    # Context-isolation check (#817): mutating conversation 0 leaves conversation 1's
    # packed block and model logits bitwise identical.
    alt_lines = (bundle / "train.jsonl").read_text().splitlines()
    first_obj = json.loads(alt_lines[0])
    first_obj["messages"][0]["content"] = (
        '{"kind":"choice","options":{"A":"north","B":"east"},'
        '"question":"Different preceding context entirely?","state":"Bay 999 overflow."}'
    )
    alt_train = tmp_path / "alt-train.jsonl"
    alt_train.write_text("\n".join([json.dumps(first_obj), *alt_lines[1:]]) + "\n")
    alt_settings = settings.model_copy(
        update={
            "dataset": settings.dataset.model_copy(
                update={
                    "train_path": alt_train,
                    "cache_dir": tmp_path / "prepared-alt",
                }
            )
        }
    )
    tok = load_tokenizer(tok_path)
    prep_a = prepare_data(settings, tok)
    prep_b = prepare_data(alt_settings, tok)
    ds_a = TokenBlockDataset(
        prep_a.train,
        settings.training.seq_len,
        supervision=prep_a.train_supervision,
        decision_index=prep_a.train_decision_index,
        decision_targets=prep_a.train_decision_targets,
        decision_option_tokens=prep_a.decision_option_tokens,
    )
    ds_b = TokenBlockDataset(
        prep_b.train,
        alt_settings.training.seq_len,
        supervision=prep_b.train_supervision,
        decision_index=prep_b.train_decision_index,
        decision_targets=prep_b.train_decision_targets,
        decision_option_tokens=prep_b.decision_option_tokens,
    )
    in_a, tgt_a, _ = ds_a.numpy_block(1)
    in_b, tgt_b, _ = ds_b.numpy_block(1)
    assert np.array_equal(in_a, in_b)
    assert np.array_equal(tgt_a, tgt_b)
    assert np.array_equal(ds_a.numpy_block_decisions(1), ds_b.numpy_block_decisions(1))

    train(settings, run_id="soft-decisions")
    capsys.readouterr()
    loaded = load_run("soft-decisions", settings.logging.root_dir)
    with torch.no_grad():
        logits_a = loaded.model(torch.from_numpy(in_a).unsqueeze(0))
        logits_b = loaded.model(torch.from_numpy(in_b).unsqueeze(0))
    assert torch.equal(logits_a, logits_b)

    cli(
        monkeypatch,
        "eval",
        "soft-decisions",
        "--runs-dir",
        settings.logging.root_dir,
        "--decisions",
        val_path,
        "--decision-calibration",
        cal_path,
    )
    eval_out = json.loads(capsys.readouterr().out)["decisions"]
    cal = eval_out["calibration"]
    assert set(cal["kind_temperatures"]) == {"choice", "truth"}
    assert "truth_yes_bias" in cal
    eval_artifacts = sorted((loaded.run / "evaluations").glob("decisions-*.json"))
    assert eval_artifacts
    reloaded_cal = load_decision_calibration(loaded, eval_artifacts[-1])
    assert reloaded_cal["kind_temperatures"] == cal["kind_temperatures"]
    assert reloaded_cal["truth_yes_bias"] == pytest.approx(cal["truth_yes_bias"])

    with running(
        loaded,
        decisions=True,
        decision_temperature=float(cal["temperature"]),
        decision_calibration=reloaded_cal,
    ) as server:
        status, response = request(
            server,
            "/v1/systemone",
            {
                "model": "test-model",
                "state": val_rows[1]["state"],
                "questions": {
                    "fact": {
                        "type": "noul",
                        "instructions": val_rows[1]["question"],
                    }
                },
            },
        )
        assert status == 200
        assert response["answers"]["fact"]["noul"] == pytest.approx(
            eval_out["items"][1]["probabilities"]["yes"], abs=1e-5
        )


def test_import_decisions_license_language_and_group_split(
    tmp_path, monkeypatch, capsys
):
    from klab.data import sources

    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "state"))
    monkeypatch.setattr(sources, "hub_identity", lambda *args, **kwargs: {})
    upstream = [
        {
            "example_id": f"ex-{i}",
            "group_id": f"grp-{i}",
            "task_family": f"family-{i % 2}",
            "decision_type": "truth" if i % 2 == 0 else "choice",
            "state": json.dumps({"bay": i}),
            "state_is_json": True,
            "question": f"Is bay {i} ready?",
            "options": (
                [
                    {"option_id": "no", "text": "No"},
                    {"option_id": "yes", "text": "Yes"},
                ]
                if i % 2 == 0
                else [
                    {"option_id": "left", "text": "Left bay"},
                    {"option_id": "right", "text": "Right bay"},
                ]
            ),
            "target_distribution": [0.2, 0.8] if i % 2 == 0 else None,
            "label": 1,
            "source_license": "mit" if i < 10 else "cc-by-nc-4.0",
            "language": None if i == 0 else ("en" if i < 11 else "de"),
        }
        for i in range(12)
    ]
    upstream.append(
        {
            **upstream[0],
            "example_id": "ex-bad-truth",
            "group_id": "grp-bad",
            "options": [
                {"option_id": "maybe", "text": "Maybe"},
                {"option_id": "yes", "text": "Yes"},
            ],
        }
    )
    monkeypatch.setattr(sources, "stream_hub", lambda *args, **kwargs: iter(upstream))
    decl = tmp_path / "bank.json"
    decl.write_text(
        json.dumps(
            {
                "decision_source": {
                    "kind": "huggingface",
                    "repo_id": "example/bank",
                    "revision": "b" * 40,
                    "config": "default",
                },
                "license": "MIT",
                "attribution": "Permissive slice",
                "decision_columns": {
                    "id": "example_id",
                    "group": "group_id",
                    "category": "task_family",
                    "kind": "decision_type",
                    "state": "state",
                    "question": "question",
                    "options": "options",
                    "target": "target_distribution",
                    "option_id": "option_id",
                    "option_text": "text",
                    "fallback_label": "label",
                    "state_is_json": "state_is_json",
                    "license_column": "source_license",
                    "language_column": "language",
                },
                "kinds": {"choice": "choice", "truth": "truth"},
                "allowed_categories": ["*"],
                "allowed_licenses": ["mit", "apache-2.0"],
                "allowed_languages": ["en"],
                "include_null_language": True,
                "splits": {"train": "train"},
                "group_split_fractions": {"validation": 0.3},
                "loss_mode": "decision_kl",
                "max_source_rows": 50,
                "max_selected_rows": 50,
            }
        )
    )
    out = tmp_path / "bank-out"
    cli(monkeypatch, "data", "import-decisions", decl, "--output", out)
    receipt = json.loads(capsys.readouterr().out)
    assert receipt["selection"]["train"]["license_excluded"] == 2
    assert receipt["selection"]["train"]["truth_options_excluded"] == 1
    assert sum(receipt["rows"].values()) == 10
    assert receipt["rows"]["train"] > 0 and receipt["rows"]["validation"] > 0
    first_chat = json.loads((out / "train.jsonl").read_text().splitlines()[0])
    assert first_chat["loss_mode"] == "decision_kl"
    assert "decision_target" in first_chat
