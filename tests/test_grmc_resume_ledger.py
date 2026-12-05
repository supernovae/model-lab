"""Checkpoint-bound continuation for paper-ledger comparisons."""

from pathlib import Path

import pytest

from klab.config.loading import load_config
from klab.grmc.config import PaperLedgerConfig
from klab.grmc.ledger import PaperLedgerWriter, load_experiment_runs

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def test_resume_uses_verified_step_even_if_child_logs_late(tmp_path: Path) -> None:
    cfg = load_config(CONFIGS / "smoke_cpu.yaml")
    ledger = PaperLedgerConfig(
        enabled=True, experiment_id="resume", ledger_root=tmp_path, write_parquet=False
    )

    def append(writer: PaperLedgerWriter, step: int, tokens: int) -> None:
        writer.append_metrics(
            step=step,
            tokens_seen=tokens,
            elapsed_seconds=float(step),
            metrics={"performance/tokens_per_second": 10.0},
        )

    parent = PaperLedgerWriter(
        ledger, run_id="parent", config=cfg, continuation_kind="FRESH"
    )
    for step in range(1, 6):
        append(parent, step, step * 10)
    parent.finalize()

    resumed = PaperLedgerWriter(
        ledger,
        run_id="child",
        config=cfg,
        parent_run_id="parent",
        continuation_kind="RESUMED",
        resume_from_step=2,
        resume_from_tokens=20,
    )
    # Logging is sparse; parent steps 3-5 came from updates discarded at resume.
    append(resumed, 5, 50)
    resumed.finalize()
    branches = load_experiment_runs("resume", ledger_root=tmp_path)
    assert [branch.manifest.run_id for branch in branches] == ["child"]
    assert [row["step"] for row in branches[0].events] == [1, 2, 5]


def test_promotion_keeps_parent_visible_and_omits_parent_metrics(
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIGS / "smoke_cpu.yaml")
    ledger = PaperLedgerConfig(
        enabled=True, experiment_id="promote", ledger_root=tmp_path, write_parquet=False
    )
    parent = PaperLedgerWriter(
        ledger, run_id="parent", config=cfg, continuation_kind="FRESH"
    )
    parent.append_metrics(
        step=1, tokens_seen=10, elapsed_seconds=1, metrics={"validation/loss": 1}
    )
    promoted = PaperLedgerWriter(
        ledger,
        run_id="promoted",
        config=cfg,
        continuation_kind="PROMOTED",
        parent_run_id="parent",
    )
    promoted.append_metrics(
        step=5, tokens_seen=50, elapsed_seconds=5, metrics={"validation/loss": 2}
    )
    runs = {
        r.manifest.run_id: r
        for r in load_experiment_runs("promote", ledger_root=tmp_path)
    }
    assert set(runs) == {"parent", "promoted"}
    assert runs["promoted"].manifest.parent_run_id == "parent"
    assert [row["step"] for row in runs["promoted"].events] == [5]


def test_resumed_ledger_without_updates_reports_checkpoint_coordinates(
    tmp_path: Path,
) -> None:
    cfg = load_config(CONFIGS / "smoke_cpu.yaml")
    ledger = PaperLedgerConfig(
        enabled=True, experiment_id="empty", ledger_root=tmp_path, write_parquet=False
    )
    with pytest.raises(ValueError, match="checkpoint coordinates"):
        PaperLedgerWriter(
            ledger,
            run_id="invalid",
            config=cfg,
            parent_run_id="parent",
            continuation_kind="RESUMED",
            resume_from_step=4,
        )
    stopped = PaperLedgerWriter(
        ledger,
        run_id="stopped",
        config=cfg,
        parent_run_id="parent",
        continuation_kind="RESUMED",
        resume_from_step=4,
        resume_from_tokens=128,
    )
    stopped.finalize()
    (program,) = load_experiment_runs("empty", ledger_root=tmp_path)
    assert program.manifest.completed_steps == 4
    assert program.manifest.completed_tokens == 128
