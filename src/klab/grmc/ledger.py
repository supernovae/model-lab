"""Immutable Paper Ledger & Iso-FLOP Experiment Store.

Writes per-run sealed ``run_manifest.json``, append-only ``metrics.jsonl``, and
optional ``metrics.parquet`` rollups under
``<ledger_root>/<experiment_id>/<run_id>/`` (defaulting ``<ledger_root>`` to
``resolve_work_dir() / "experiments"`` outside Git).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import median
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from klab.canonical import canonical_digest, canonical_json, reject_duplicate_keys
from klab.config.models import RunConfig
from klab.grmc.config import PaperLedgerConfig
from klab.grmc.iso_flops import IsoFlopProfile, compute_iso_flop_profile
from klab.training.manifest import architecture_sha256, config_sha256
from klab.workdir import resolve_work_dir

if TYPE_CHECKING:
    from klab.runtime import RuntimeInfo

PAPER_MANIFEST_VERSION = 1
PaperContinuationKind = Literal["FRESH", "RESUMED", "PROMOTED"]
PaperTerminalStatus = Literal["completed", "interrupted", "failed"]


class StackIdentity(BaseModel):
    """Host kernel, Python, PyTorch, Triton, and accelerator runtime stack."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    os_system: str
    os_kernel: str
    python_version: str
    engine: str
    backend: str
    pytorch_version: str | None = None
    triton_version: str | None = None
    accelerator_runtime_version: str | None = None
    driver_version: str | None = None
    device_name: str | None = None
    device_count: int = 1


class GitProvenance(BaseModel):
    """Git commit SHA and hashed dirty working-tree diff."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    git_commit: str | None = None
    git_dirty: bool | None = None
    git_dirty_diff_sha256: str | None = None


class PaperRunManifest(BaseModel):
    """Canonical sealed ``run_manifest.json`` schema for publication ledgers."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    paper_manifest_version: int = PAPER_MANIFEST_VERSION
    experiment_id: str
    run_id: str
    parent_run_id: str | None = None
    # None is used only for pre-anchor ledgers and older API callers.
    continuation_kind: PaperContinuationKind | None = None
    resume_from_step: int | None = Field(default=None, ge=0)
    resume_from_tokens: int | None = Field(default=None, ge=0)
    run_name: str
    ablation_tier: str | None = None
    created_at: str
    finalized_at: str | None = None
    terminal_status: PaperTerminalStatus | None = None
    seed: int
    git: GitProvenance
    config_sha256: str
    architecture_sha256: str
    config: dict[str, Any]
    stack: StackIdentity
    iso_flops: IsoFlopProfile
    sustained_tokens_per_sec: float | None = None
    completed_steps: int = 0
    completed_tokens: int = 0

    @model_validator(mode="after")
    def verify_lifecycle(self) -> PaperRunManifest:
        if self.terminal_status is not None and self.finalized_at is None:
            raise ValueError("paper terminal status requires a finalized ledger")
        if self.continuation_kind == "RESUMED":
            if (
                self.parent_run_id is None
                or self.resume_from_step is None
                or self.resume_from_tokens is None
            ):
                raise ValueError(
                    "a resumed paper run requires its parent and checkpoint coordinates"
                )
        elif self.resume_from_step is not None or self.resume_from_tokens is not None:
            raise ValueError(
                "resume coordinates are only valid for a resumed paper run"
            )
        return self


@dataclass(frozen=True)
class LoadedLedgerRun:
    """Verified ledger run (manifest + time-ordered JSONL metric events)."""

    run_dir: Path
    manifest: PaperRunManifest
    manifest_sha256: str
    events: tuple[dict[str, Any], ...]


def detect_git_provenance(repo_dir: Path | None = None) -> GitProvenance:
    """Capture ``HEAD`` SHA and SHA-256 of ``git diff HEAD`` when dirty."""
    cwd = Path(__file__).resolve().parents[3] if repo_dir is None else Path(repo_dir)
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if head.returncode != 0:
            return GitProvenance()
        commit = head.stdout.strip() or None
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        dirty = bool(status.stdout.strip()) if status.returncode == 0 else None
        diff_sha: str | None = None
        if dirty:
            diff = subprocess.run(
                ["git", "diff", "--binary", "HEAD"],
                cwd=cwd,
                capture_output=True,
                timeout=10,
                check=False,
            )
            if diff.returncode == 0:
                diff_sha = hashlib.sha256(diff.stdout).hexdigest()
        return GitProvenance(
            git_commit=commit,
            git_dirty=dirty,
            git_dirty_diff_sha256=diff_sha,
        )
    except OSError, subprocess.SubprocessError:
        return GitProvenance()


def detect_stack_identity(
    config: RunConfig, runtime_info: RuntimeInfo | None = None
) -> StackIdentity:
    """Capture kernel, Python, PyTorch, Triton, and XPU/CUDA/ROCm versions."""
    uname = platform.uname()
    torch_ver: str | None = None
    triton_ver: str | None = None
    try:
        import torch

        torch_ver = str(torch.__version__)
    except ImportError:
        pass
    try:
        import triton

        triton_ver = str(getattr(triton, "__version__", None) or "")
    except ImportError:
        triton_ver = None

    devices = 1 + len(config.runtime.secondary_device_indices)
    backend = (
        runtime_info.backend
        if runtime_info is not None
        else str(config.runtime.backend)
    )
    return StackIdentity(
        os_system=uname.system.lower(),
        os_kernel=uname.release,
        python_version=platform.python_version(),
        engine=str(config.runtime.engine),
        backend=backend,
        pytorch_version=(
            runtime_info.framework_version
            if runtime_info is not None and config.runtime.engine == "pytorch"
            else torch_ver
        ),
        triton_version=triton_ver or None,
        accelerator_runtime_version=(
            runtime_info.runtime_version if runtime_info is not None else None
        ),
        driver_version=(
            runtime_info.driver_version if runtime_info is not None else None
        ),
        device_name=(runtime_info.device_name if runtime_info is not None else None),
        device_count=devices,
    )


def resolve_experiment_dir(
    experiment_id: str,
    *,
    ledger_root: Path | None = None,
    work_dir: Path | None = None,
) -> Path:
    base = (
        Path(ledger_root)
        if ledger_root is not None
        else resolve_work_dir(work_dir) / "experiments"
    )
    return base / experiment_id


def _write_sealed_manifest(path: Path, manifest: PaperRunManifest) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = manifest.model_dump(mode="json")
    if manifest.terminal_status is None:
        payload.pop("terminal_status")
    digest = canonical_digest(payload)
    sealed = {**payload, "sha256": digest}
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(canonical_json(sealed) + b"\n")
    os.replace(tmp, path)
    return digest


def read_paper_manifest(path: Path) -> tuple[PaperRunManifest, str]:
    """Read and cryptographically verify a ``run_manifest.json`` file."""
    raw = json.loads(
        Path(path).read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys,
    )
    if not isinstance(raw, dict):
        raise TypeError(f"paper manifest {path} must be a JSON object")
    recorded_sha = raw.pop("sha256", None)
    if not isinstance(recorded_sha, str) or canonical_digest(raw) != recorded_sha:
        raise ValueError(f"paper manifest {path} failed SHA-256 seal check")
    return PaperRunManifest.model_validate(raw), recorded_sha


class PaperLedgerWriter:
    """Append-only JSONL + Parquet telemetry writer with sealed ``run_manifest.json``."""

    def __init__(
        self,
        ledger_cfg: PaperLedgerConfig,
        *,
        run_id: str,
        config: RunConfig,
        parent_run_id: str | None = None,
        continuation_kind: PaperContinuationKind | None = None,
        resume_from_step: int | None = None,
        resume_from_tokens: int | None = None,
        runtime_info: RuntimeInfo | None = None,
        iso_flops: IsoFlopProfile | None = None,
        repo_dir: Path | None = None,
    ) -> None:
        self.ledger_cfg = ledger_cfg
        self.run_id = run_id
        self.experiment_dir = resolve_experiment_dir(
            ledger_cfg.experiment_id, ledger_root=ledger_cfg.ledger_root
        )
        self.run_dir = self.experiment_dir / run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.run_dir / "run_manifest.json"
        self.metrics_jsonl_path = self.run_dir / "metrics.jsonl"
        self.metrics_parquet_path = self.run_dir / "metrics.parquet"

        cfg_dump = config.model_dump(mode="json")
        self.iso_flops = iso_flops or compute_iso_flop_profile(config)
        self._tps_samples: list[float] = []
        self._rows: list[dict[str, Any]] = []
        self._last_step = resume_from_step or 0
        self._last_tokens = resume_from_tokens or 0

        self._manifest = PaperRunManifest(
            experiment_id=ledger_cfg.experiment_id,
            run_id=run_id,
            parent_run_id=parent_run_id,
            continuation_kind=continuation_kind,
            resume_from_step=resume_from_step,
            resume_from_tokens=resume_from_tokens,
            run_name=config.name,
            ablation_tier=ledger_cfg.ablation_tier,
            created_at=datetime.now(UTC).isoformat(),
            seed=int(config.seed),
            git=detect_git_provenance(repo_dir=repo_dir),
            config_sha256=config_sha256(cfg_dump),
            architecture_sha256=architecture_sha256(cfg_dump),
            config=cfg_dump,
            stack=detect_stack_identity(config, runtime_info),
            iso_flops=self.iso_flops,
            completed_steps=self._last_step,
            completed_tokens=self._last_tokens,
        )
        self.manifest_sha256 = _write_sealed_manifest(
            self.manifest_path, self._manifest
        )

    def append_metrics(
        self,
        *,
        step: int,
        tokens_seen: int,
        elapsed_seconds: float,
        metrics: Mapping[str, float],
        kind: str = "step",
    ) -> None:
        """Append one canonical JSONL line and record TPS samples."""
        clean_metrics: dict[str, float] = {}
        for key, value in metrics.items():
            fval = float(value)
            clean_metrics[str(key)] = fval
        if "performance/tokens_per_second" in clean_metrics:
            tps = clean_metrics["performance/tokens_per_second"]
            if tps > 0.0:
                self._tps_samples.append(tps)

        petaflops = self.iso_flops.cumulative_active_petaflops(tokens_seen)
        record: dict[str, Any] = {
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "cumulative_active_petaflops": petaflops,
            "elapsed_seconds": float(elapsed_seconds),
            "kind": str(kind),
            "metrics": clean_metrics,
        }
        line = canonical_json(record) + b"\n"
        with self.metrics_jsonl_path.open("ab") as handle:
            handle.write(line)

        flat_row: dict[str, Any] = {
            "run_id": self.run_id,
            "experiment_id": self.ledger_cfg.experiment_id,
            "step": int(step),
            "tokens_seen": int(tokens_seen),
            "cumulative_active_petaflops": petaflops,
            "elapsed_seconds": float(elapsed_seconds),
            "kind": str(kind),
            **clean_metrics,
        }
        self._rows.append(flat_row)
        self._last_step = max(self._last_step, int(step))
        self._last_tokens = max(self._last_tokens, int(tokens_seen))

    def flush_parquet(self) -> Path | None:
        """Write a consolidated Parquet table from recorded JSONL rows."""
        if not self.ledger_cfg.write_parquet or not self._rows:
            return None
        import pyarrow as pa
        import pyarrow.parquet as pq

        # Unify dynamic metric columns across step/validation/probe records
        all_keys: list[str] = [
            "run_id",
            "experiment_id",
            "step",
            "tokens_seen",
            "cumulative_active_petaflops",
            "elapsed_seconds",
            "kind",
        ]
        seen = set(all_keys)
        for row in self._rows:
            for key in sorted(row):
                if key not in seen:
                    seen.add(key)
                    all_keys.append(key)
        normalized = [{k: row.get(k) for k in all_keys} for row in self._rows]
        table = pa.Table.from_pylist(normalized)
        tmp = self.metrics_parquet_path.with_name(
            f".{self.metrics_parquet_path.name}.{os.getpid()}.tmp"
        )
        pq.write_table(table, tmp)
        os.replace(tmp, self.metrics_parquet_path)
        return self.metrics_parquet_path

    def finalize(
        self,
        *,
        sustained_tokens_per_sec: float | None = None,
        terminal_status: PaperTerminalStatus | None = None,
        lock_readonly: bool = False,
    ) -> str:
        """Seal recorded progress and the outcome, if the runner knows it."""
        # Ignore step-1 compile warmup when >= 3 step TPS observations exist
        samples = (
            self._tps_samples[1:] if len(self._tps_samples) >= 3 else self._tps_samples
        )
        computed_tps = (
            float(sustained_tokens_per_sec)
            if sustained_tokens_per_sec is not None
            else (float(median(samples)) if samples else None)
        )
        self._manifest = PaperRunManifest.model_validate(
            {
                **self._manifest.model_dump(),
                "finalized_at": datetime.now(UTC).isoformat(),
                "terminal_status": terminal_status,
                "sustained_tokens_per_sec": computed_tps,
                "completed_steps": self._last_step,
                "completed_tokens": self._last_tokens,
            }
        )
        self.manifest_sha256 = _write_sealed_manifest(
            self.manifest_path, self._manifest
        )
        self.flush_parquet()
        if lock_readonly:
            self.manifest_path.chmod(0o444)
        return self.manifest_sha256


def _stitch_resumed_runs(runs: list[LoadedLedgerRun]) -> list[LoadedLedgerRun]:
    """Join ``parent_run_id`` continuation chains into unified trajectories."""
    by_id = {r.manifest.run_id: r for r in runs}

    def resume_parent(run: LoadedLedgerRun) -> str | None:
        # A promoter inherits weights but intentionally resets the optimizer and
        # counters. It remains a comparison arm, not a continuation segment.
        if run.manifest.continuation_kind in {"FRESH", "PROMOTED"}:
            return None
        return run.manifest.parent_run_id

    superseded = {
        parent
        for run in runs
        if (parent := resume_parent(run)) is not None and parent in by_id
    }
    stitched: list[LoadedLedgerRun] = []
    for leaf in runs:
        if leaf.manifest.run_id in superseded:
            continue
        chain: list[LoadedLedgerRun] = [leaf]
        seen_ids = {leaf.manifest.run_id}
        parent_id = resume_parent(leaf)
        while (
            parent_id is not None and parent_id in by_id and parent_id not in seen_ids
        ):
            parent_run = by_id[parent_id]
            chain.append(parent_run)
            seen_ids.add(parent_id)
            parent_id = resume_parent(parent_run)
        if len(chain) == 1:
            stitched.append(leaf)
            continue
        chain.reverse()
        merged_by_key: dict[tuple[int, str], dict[str, Any]] = {}
        for idx, seg in enumerate(chain):
            max_parent_step: int | None = None
            max_parent_tokens: int | None = None
            if idx + 1 < len(chain):
                child = chain[idx + 1]
                max_parent_step = child.manifest.resume_from_step
                max_parent_tokens = child.manifest.resume_from_tokens
                if max_parent_step is None and child.events:
                    # Legacy manifests lacked an exact checkpoint boundary.
                    max_parent_step = min(int(ev.get("step", 0)) for ev in child.events)
            for ev in seg.events:
                ev_step = int(ev.get("step", 0))
                if max_parent_step is not None and ev_step > max_parent_step:
                    continue
                if (
                    max_parent_tokens is not None
                    and int(ev.get("tokens_seen", 0)) > max_parent_tokens
                ):
                    continue
                ev_kind = str(ev.get("kind", "step"))
                merged_by_key[(ev_step, ev_kind)] = ev
        ordered_events = tuple(
            ev
            for (_, _), ev in sorted(
                merged_by_key.items(), key=lambda kv: (kv[0][0], kv[0][1])
            )
        )
        stitched.append(
            LoadedLedgerRun(
                run_dir=leaf.run_dir,
                manifest=leaf.manifest,
                manifest_sha256=leaf.manifest_sha256,
                events=ordered_events,
            )
        )
    return stitched


def load_experiment_runs(
    experiment_id_or_dir: str | Path,
    *,
    ledger_root: Path | None = None,
    stitch_resumed: bool = True,
) -> list[LoadedLedgerRun]:
    """Load and verify all ``<run_id>/`` ledgers inside an experiment directory."""
    candidate = Path(experiment_id_or_dir)
    exp_dir = (
        candidate
        if candidate.is_dir()
        else resolve_experiment_dir(str(experiment_id_or_dir), ledger_root=ledger_root)
    )
    if not exp_dir.is_dir():
        raise ValueError(f"experiment ledger directory not found: {exp_dir}")

    loaded: list[LoadedLedgerRun] = []
    for run_dir in sorted(p for p in exp_dir.iterdir() if p.is_dir()):
        manifest_file = run_dir / "run_manifest.json"
        if not manifest_file.is_file():
            continue
        manifest, digest = read_paper_manifest(manifest_file)
        events: list[dict[str, Any]] = []
        metrics_file = run_dir / "metrics.jsonl"
        if metrics_file.is_file():
            for line in metrics_file.read_text(encoding="utf-8").splitlines():
                stripped = line.strip()
                if stripped:
                    parsed = json.loads(
                        stripped, object_pairs_hook=reject_duplicate_keys
                    )
                    if isinstance(parsed, dict):
                        events.append(parsed)
        loaded.append(
            LoadedLedgerRun(
                run_dir=run_dir,
                manifest=manifest,
                manifest_sha256=digest,
                events=tuple(events),
            )
        )
    if not loaded:
        raise ValueError(f"no sealed run_manifest.json runs found under {exp_dir}")
    return _stitch_resumed_runs(loaded) if stitch_resumed else loaded
