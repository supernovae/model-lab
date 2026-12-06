"""The build path: a local corpus becomes a model with only the Build commands."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from klab.cli.main import BUILD_COMMANDS, main
from klab.config.loading import load_config

EXAMPLE = Path(__file__).resolve().parents[1] / "examples/build-local-text"


def test_local_corpus_builds_a_model_with_only_build_commands(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "work" / "project"
    shutil.copytree(EXAMPLE, project)
    model = project / "model.yaml"
    config = yaml.safe_load(model.read_text())
    # The shipped declarations name only generic source kinds and settings.
    assert config["dataset"]["source"] == "local_text"
    config["training"].update(max_steps=4, max_tokens=4 * 8 * 64)
    config["optimizer"]["warmup_steps"] = 1
    config["evaluation"]["every_steps"] = 4
    config["checkpoint"]["every_steps"] = 4
    model.write_text(yaml.safe_dump(config, sort_keys=False))
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.chdir(project)

    def klab(*args: str) -> str:
        assert args[0] in BUILD_COMMANDS
        monkeypatch.setattr(sys, "argv", ["klab", *args])
        main()
        return capsys.readouterr().out

    klab("tokenizer", "train", "tokenizer.yaml")
    assert "LIKELY_TO_FIT" in klab("inspect", "model.yaml")
    assert "Memory levers" in klab("inspect", "model.yaml", "--explain")
    prepared = Path(klab("data", "prepare", "model.yaml").strip().splitlines()[-1])
    receipt = prepared.with_name(prepared.name + ".preparation.json")
    first_hash_bytes = json.loads(receipt.read_text())["source_hash_bytes"]
    assert first_hash_bytes > 0
    assert (
        Path(klab("data", "prepare", "model.yaml").strip().splitlines()[-1]) == prepared
    )
    warm = json.loads(receipt.read_text())
    assert warm["source_hash_bytes"] == 0
    assert warm["reused_source_hash_bytes"] == first_hash_bytes
    klab("data", "prepare", "model.yaml", "--cold-verify")
    assert json.loads(receipt.read_text())["source_hash_bytes"] == first_hash_bytes
    dataset = load_config(model).dataset
    watched = {
        dataset.train_path,
        dataset.validation_path,
        prepared / "train.npy",
        prepared / "validation.npy",
    }
    reads = set()
    open_path = Path.open

    def track_reads(path, mode="r", *args, **kwargs):
        if mode == "rb" and path in watched:
            reads.add(path)
        return open_path(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", track_reads)
        report = (
            "--prepared-root",
            str(prepared),
            "--config",
            "model.yaml",
            "--json",
        )
        covered = json.loads(klab("data", "coverage", *report))
        budget = json.loads(
            klab(
                "data",
                "budget",
                *report,
                "--passes",
                "1",
                "--no-require-full",
                "--output",
                str(project / "one-pass.yaml"),
            )
        )
        assert budget["coverage"] == covered
        assert reads == set()
        assert json.loads(klab("data", "coverage", *report, "--cold-verify")) == covered
        assert reads == watched
    klab("train", "model.yaml", "--run-id", "first")
    assert (project / "work/runs/first/checkpoints").is_dir()
    text = klab(
        "generate",
        "first",
        "--runs-dir",
        "work/runs",
        "--prompt",
        "The baker counts",
        "--max-new-tokens",
        "4",
    )
    assert text.startswith("The baker counts")


def test_drafters_for_generate_never_change_its_tokens(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "project"
    shutil.copytree(EXAMPLE, project)
    config = yaml.safe_load((project / "model.yaml").read_text())
    config["training"].update(max_steps=2, max_tokens=2 * 8 * 64)
    config["optimizer"]["warmup_steps"] = 1
    config["evaluation"]["every_steps"] = 2
    config["checkpoint"]["every_steps"] = 2
    (project / "model.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    config["model"]["num_layers"] = 1
    (project / "draft.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.chdir(project)

    def klab(*args: str) -> str:
        monkeypatch.setattr(sys, "argv", ["klab", *args])
        main()
        return capsys.readouterr().out

    klab("tokenizer", "train", "tokenizer.yaml")
    klab("train", "model.yaml", "--run-id", "target")
    klab("train", "draft.yaml", "--run-id", "draft")
    request = ["generate", "target", "--runs-dir", "work/runs", "--json"]
    request += ["--prompt", "The baker counts", "--max-new-tokens", "12"]
    plain = json.loads(klab(*request))
    drafted = json.loads(klab(*request, "--draft-run", "draft"))
    assert drafted["response"] == plain["response"]
    report = drafted["speculation"]
    assert report["drafter"] == "draft_model"
    assert report["draft_identity"]["run_id"] == "draft"
    assert report["draft_model_calls"] > 0 and report["wall_seconds"] > 0
    with pytest.raises(ValueError, match="choose one drafter"):
        klab(*request, "--draft-run", "draft", "--prompt-lookup", "2")

    table = tmp_path / "table"
    built = json.loads(
        klab(
            "data",
            "ngram-table",
            "target",
            "--output",
            str(table),
            "--runs-dir",
            "work/runs",
            "--order",
            "1",
        )
    )
    assert built["source"]["run_id"] == "target" and built["filled_slots"] > 0
    tabled = json.loads(klab(*request, "--ngram-table", str(table)))
    assert tabled["response"] == plain["response"]
    assert tabled["speculation"]["drafter"] == "corpus_ngram"
    assert (
        tabled["speculation"]["table_identity"]["manifest_sha256"]
        == built["manifest_sha256"]
    )
    assert tabled["speculation"]["drafted_tokens"] > 0
    with pytest.raises(ValueError, match="choose one drafter"):
        klab(*request, "--ngram-table", str(table), "--draft-run", "draft")

    measured = json.loads(
        klab(
            "speculation",
            "target",
            "--runs-dir",
            "work/runs",
            "--backend",
            "cpu",
            "--prompt-lookup",
            "2",
            "--ngram-table",
            str(table),
            "--draft-run",
            "draft",
            "--prompt-count",
            "2",
            "--prompt-tokens",
            "4",
            "--max-new-tokens",
            "8",
            "--repeats",
            "1",
            "--json",
        )
    )
    assert measured["status"] == "complete"
    assert set(measured["results"]) == {
        "plain",
        "prompt_lookup:2",
        f"ngram_table:{built['manifest_sha256'][:12]}",
        "draft_model:draft",
    }
    assert all(result["matches_plain"] for result in measured["results"].values())
    assert measured["results"]["draft_model:draft"]["drafted_tokens"] > 0
    assert measured["host"]["backend"] == "cpu"
    assert "SPECULATION" in klab("report", measured["speculation_id"])

    sampling = (
        "--temperature",
        "0.8",
        "--top-k",
        "16",
        "--top-p",
        "0.9",
        "--seed",
        "43",
    )
    sampled = json.loads(klab(*request, "--draft-run", "draft", *sampling))
    assert sampled["speculation"]["verification"] == "rejection_residual_v1"
    assert sampled["speculation"]["drafted_tokens"] > 0
    assert (
        sampled["response"]
        == json.loads(klab(*request, "--draft-run", "draft", *sampling))["response"]
    )
    prompts = tmp_path / "fixed-prompts.json"
    prompts.write_text(json.dumps(["The baker counts", "The apprentice writes"]))
    sampled_measurement = json.loads(
        klab(
            "speculation",
            "target",
            "--runs-dir",
            "work/runs",
            "--backend",
            "cpu",
            "--draft-run",
            "draft",
            "--prompts",
            str(prompts),
            "--repeats",
            "3",
            "--max-new-tokens",
            "12",
            "--json",
            *sampling,
        )
    )
    assert sampled_measurement["status"] == "complete"
    assert (
        sampled_measurement["protocol"]["protocol"] == "speculation-sampling-bench-v1"
    )
    assert sampled_measurement["protocol"]["top_p"] == 0.9
    assert all(
        row["repeatable"] and "matches_plain" not in row
        for row in sampled_measurement["results"].values()
    )
    pair = sampled_measurement["results"]["draft_model:draft"]
    assert pair["drafted_tokens"] > 0 and 0 <= pair["acceptance_rate"] <= 1
    assert pair["tokens_per_second"] > 0
    assert "sampling" in klab("report", sampled_measurement["speculation_id"])
