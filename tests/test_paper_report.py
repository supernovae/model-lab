from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from xml.etree import ElementTree

from klab.canonical import canonical_digest
from klab.config.loading import load_config
from klab.grmc.config import PaperLedgerConfig
from klab.grmc.ledger import PaperLedgerWriter

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def _paper(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "klab", "--work-dir", str(tmp_path), "paper", *args],
        capture_output=True,
        text=True,
        check=False,
    )


def _evidence(output: Path) -> dict:
    content = json.loads((output / "evidence.json").read_text())
    assert content.pop("sha256") == canonical_digest(content)
    return content


def test_model_definition_only_large_hybrid_is_shape_only(tmp_path: Path) -> None:
    config = CONFIGS / "quad_b70_60b_hybrid_wsd.yaml"
    output = tmp_path / "report"
    result = _paper(tmp_path, "model", str(config), "--output", str(output))
    assert result.returncode == 0, result.stderr
    report = _evidence(output)
    definition = report["definition"]
    assert definition["yaml_sha256"] == hashlib.sha256(config.read_bytes()).hexdigest()
    profile = definition["analytical_estimate"]
    assert profile["sparse_lookup_parameters"] > 10_000_000_000
    assert profile["total_parameters"] > profile["active_parameters_per_token"]
    assert (
        profile["training_active_flops_per_token"]
        == 3 * profile["forward_active_flops_per_token"]
    )
    assert len(definition["architecture"]["blocks"]) == 26
    assert not report["runs"]
    assert "No run ledger was supplied" in (output / "report.md").read_text()
    ElementTree.parse(output / "architecture.svg")


def test_model_research_share_real_ledger_and_keep_scope(tmp_path: Path) -> None:
    config = CONFIGS / "smoke_memory_cpu.yaml"
    cfg = load_config(config)
    ledger = PaperLedgerConfig(
        enabled=True, experiment_id="probe", ledger_root=tmp_path, write_parquet=False
    )
    first = PaperLedgerWriter(ledger, run_id="a", config=cfg)
    first.append_metrics(
        step=1, tokens_seen=8, elapsed_seconds=1, metrics={"validation/loss": 2.5}
    )
    first.append_metrics(
        step=2,
        tokens_seen=16,
        elapsed_seconds=2,
        metrics={"validation/loss": 2.0, "novel/custom": 0.5},
    )
    first.finalize(sustained_tokens_per_sec=12, terminal_status="completed")
    other = PaperLedgerWriter(
        ledger,
        run_id="b",
        config=load_config(CONFIGS / "smoke_cpu.yaml"),
        parent_run_id="a",
    )
    other.append_metrics(
        step=1, tokens_seen=4, elapsed_seconds=1, metrics={"novel/custom": 0.125}
    )
    for run_id, outcome in (("c", "failed"), ("d", "interrupted"), ("e", None)):
        closed = PaperLedgerWriter(ledger, run_id=run_id, config=cfg)
        closed.append_metrics(
            step=1, tokens_seen=4, elapsed_seconds=1, metrics={"novel/custom": 0.25}
        )
        closed.finalize(terminal_status=outcome)
        if outcome is None:
            # Older writers did not put an outcome field in the sealed payload.
            assert "terminal_status" not in json.loads(
                closed.manifest_path.read_bytes()
            )
    paths = ["--exp", "probe", "--ledger-root", str(tmp_path)]
    output = tmp_path / "model"
    result = _paper(
        tmp_path, "model", str(config), *paths, "--run", "a", "--output", str(output)
    )
    assert result.returncode == 0, result.stderr
    run = _evidence(output)["runs"][0]
    assert run["run_scope"] == "Matches full config"
    assert run["terminal_status"] == "completed"
    assert run["sustained_targets_per_second"] == 12
    assert run["series"]["validation/loss"] == [[8, 2.5], [16, 2]]
    assert run["manifest_sha256"] == first.manifest_sha256
    ElementTree.parse(output / run["figures"]["validation/loss"])
    assert str(tmp_path) not in (output / "evidence.json").read_text()
    mismatch = _paper(
        tmp_path, "model", str(config), *paths, "--output", str(tmp_path / "refuse")
    )
    assert mismatch.returncode != 0
    assert "architecture differs" in mismatch.stderr
    research = tmp_path / "research"
    result = _paper(
        tmp_path,
        "research",
        *paths,
        "--metric",
        "novel/custom",
        "--output",
        str(research),
    )
    assert result.returncode == 0, result.stderr
    runs = _evidence(research)["runs"]
    assert [(r["run_id"], r["terminal_status"]) for r in runs] == [
        ("a", "completed"),
        ("b", None),
        ("c", "failed"),
        ("d", "interrupted"),
        ("e", None),
    ]
    assert runs[1]["parent_run_id"] == "a"
    assert not runs[1]["finalized"]
    assert runs[1]["completed_tokens"] is None
    assert runs[1]["series"] == {"novel/custom": [[4, 0.125]]}
    assert all(r["finalized"] and r["completed_tokens"] == 4 for r in runs[2:])
    markdown = (research / "report.md").read_text()
    for outcome in ("completed", "failed", "interrupted"):
        assert f"Recorded terminal status: {outcome}." in markdown
    assert "Finalized ledger; terminal outcome was not recorded." in markdown
    assert "Unfinalized ledger snapshot; completion is not established." in markdown
    assert (
        _paper(tmp_path, "research", *paths, "--output", str(research)).returncode != 0
    )
    first.manifest_path.write_text("{}", encoding="utf-8")
    broken = _paper(tmp_path, "research", *paths, "--output", str(tmp_path / "broken"))
    assert broken.returncode != 0
    assert "failed SHA-256 seal check" in broken.stderr
