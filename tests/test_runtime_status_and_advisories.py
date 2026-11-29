from __future__ import annotations

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest
from lab_fixtures import write_smoke_inputs

from klab.cli.main import main as cli_main
from klab.config.loading import load_config
from klab.runtime_advisories import (
    evaluate_rlvr_advisories,
    evaluate_rsd_advisories,
    evaluate_training_advisories,
    write_phase_status,
)
from klab.training.trainer import train


def _run_cli(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> str:
    monkeypatch.setattr(sys, "argv", ["klab", *argv])
    cli_main()
    return capsys.readouterr().out


def test_train_emits_telemetry_and_wsd_pivot_to_runtime_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    cfg_path = write_smoke_inputs(tmp_path, max_steps=2)
    base = load_config(cfg_path)
    values = base.model_dump(mode="json")
    values["logging"]["root_dir"] = str(tmp_path / "runs")
    values["optimizer"]["lr_schedule"] = "wsd"
    values["optimizer"]["warmup_steps"] = 1
    values["checkpoint"]["every_steps"] = 2
    values["evaluation"]["every_steps"] = 1
    cfg = base.model_validate(values)

    run_id = train(cfg, run_id="wsd-smoke")
    capsys.readouterr()

    json_out = _run_cli(
        monkeypatch,
        capsys,
        ["runtime", "status", run_id, "--runs-dir", str(tmp_path / "runs"), "--json"],
    )
    payload = json.loads(json_out)
    assert payload["availability"] == "available"
    assert payload["telemetry_summary"]["train_loss"] is not None
    assert payload["telemetry_summary"]["latest_validation_loss"] is not None
    codes = {item["code"] for item in payload["advisories"]}
    assert "wsd_branch_milestone" in codes

    text_out = _run_cli(
        monkeypatch,
        capsys,
        ["runtime", "status", run_id, "--runs-dir", str(tmp_path / "runs")],
    )
    assert "wsd-smoke" in text_out
    assert "wsd_branch_milestone" in text_out

    dir_out = _run_cli(
        monkeypatch,
        capsys,
        ["runtime", "status", str(tmp_path / "runs" / run_id), "--json"],
    )
    dir_payload = json.loads(dir_out)
    assert dir_payload["availability"] == "available"
    assert dir_payload["state"] == "COMPLETE"


def test_stale_phase_status_withdraws_eta_and_flags_no_progress(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    stale_time = (datetime.now(UTC) - timedelta(seconds=600)).isoformat(
        timespec="milliseconds"
    )
    out_dir = tmp_path / "rsd_out"
    status_file = tmp_path / ".rsd_out.status.json"
    write_phase_status(
        status_file,
        {
            "schema_version": 1,
            "phase": "distill_rsd",
            "run_id": "rsd_out",
            "state": "RUNNING",
            "observed_at_utc": stale_time,
            "completed_work": 12,
            "total_work": 100,
            "unit": "prompts",
            "eta_seconds": 440.0,
            "advisories": [],
        },
    )

    raw = _run_cli(
        monkeypatch,
        capsys,
        [
            "runtime",
            "status",
            str(out_dir),
            "--runs-dir",
            str(tmp_path / "runs"),
            "--json",
        ],
    )
    payload = json.loads(raw)
    assert payload["phase"] == "distill_rsd"
    assert payload["state"] == "NO_PROGRESS"
    assert payload["eta_seconds"] is None
    assert any(item["code"] == "stale_heartbeat" for item in payload["advisories"])


def test_engram_sizing_writes_pollable_phase_status_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    tokens_path = tmp_path / "tokens.npy"
    rng = np.random.default_rng(7)
    np.save(tokens_path, rng.integers(1, 128, size=4096, dtype=np.int32))
    out_path = tmp_path / "sizing.json"

    _run_cli(
        monkeypatch,
        capsys,
        [
            "data",
            "engram-sizing",
            str(tokens_path),
            "--orders",
            "2,3",
            "--heads",
            "2",
            "--vocab-size",
            "256",
            "--memory-dim",
            "32",
            "--sizes",
            "256,512",
            "--max-tokens",
            "4096",
            "--blocks",
            "4",
            "--output",
            str(out_path),
            "--json",
        ],
    )
    status_raw = _run_cli(
        monkeypatch,
        capsys,
        ["runtime", "status", str(tmp_path / ".sizing.json.status.json"), "--json"],
    )
    status = json.loads(status_raw)
    assert status["phase"] == "engram_sizing"
    assert status["state"] == "COMPLETE"
    assert status["completed_work"] == 2.0


def test_advisory_thresholds_cover_training_rsd_and_rlvr_branches() -> None:
    train_adv = evaluate_training_advisories(
        step=25,
        completed_tokens=50_000,
        max_tokens=100_000,
        elapsed_seconds=300.0,
        checkpoint_seconds=45.0,
        live_summary={
            "recent_targets_per_second": 600.0,
            "long_targets_per_second": 1000.0,
        },
        latest_metrics={
            "train/loss": 2.5,
            "optimizer/grad_norm": 6.2,
            "engram/tiered_hot_cache_hit_rate": 0.42,
            "ultramem_v2/layer_3/top1_slot_share": 0.91,
            "ultramem_v2/layer_3/val_expand_rms": 0.19,
        },
        validation_losses=[3.000, 2.999, 2.998],
        grad_clip_norm=1.0,
        lr_schedule="wsd",
        wsd_decay_steps=None,
    )
    assert {item["code"] for item in train_adv} == {
        "throughput_degradation",
        "engram_hot_cache_thrash",
        "checkpoint_sync_overhead",
        "grad_norm_spike",
        "pkm_slot_collapse",
        "sparse_coadaptation_check",
        "validation_loss_plateau",
        "wsd_branch_milestone",
    }

    rsd_adv = evaluate_rsd_advisories(
        completed_prompts=20,
        accepted_count=1,
        high_surprisal_reject_count=16,
    )
    assert {item["code"] for item in rsd_adv} == {
        "low_accept_rate",
        "high_surprisal_rejection",
    }

    rlvr_adv = evaluate_rlvr_advisories(
        zero_variance_history=[0.85, 0.90, 0.95],
        mean_post_solution_think_tokens=92.0,
    )
    assert {item["code"] for item in rlvr_adv} == {
        "zero_advantage_collapse",
        "post_solution_overthinking",
    }
