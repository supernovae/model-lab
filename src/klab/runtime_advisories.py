"""Torch-free operational advisories, phase status writers, and status formatting.

Long training, data-scoring, sizing, distillation, and RLVR phases write small
atomic JSON status files alongside their ProgressReporter heartbeats. Polling
``klab runtime status`` inspects either an ``ExperimentStore`` run ID or a phase
status path, surfaces stale heartbeats honestly, and reports structured health
warnings and optimization/branching pivot points without mutating any run state.
"""

from __future__ import annotations

import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

STATUS_SCHEMA_VERSION = 1
DEFAULT_STALLED_AFTER_SECONDS = 300.0


def _finite_float(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def make_advisory(
    code: str,
    *,
    severity: str,
    metric: str,
    observed: float | None,
    threshold: float | None,
    summary: str,
    recommended_action: str,
) -> dict[str, object]:
    if severity not in {"info", "warn", "pivot"}:
        raise ValueError(f"unsupported advisory severity: {severity!r}")
    return {
        "code": code,
        "severity": severity,
        "metric": metric,
        "observed": round(observed, 6)
        if observed is not None and math.isfinite(observed)
        else None,
        "threshold": round(threshold, 6)
        if threshold is not None and math.isfinite(threshold)
        else None,
        "summary": summary,
        "recommended_action": recommended_action,
    }


def write_phase_status(path: Path, payload: Mapping[str, object]) -> None:
    """Atomically write an operational phase status JSON file."""
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
        temp.write_text(
            json.dumps(dict(payload), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temp, target)
    except OSError as error:
        print(
            f"klab status warning: could not write phase status {target}: {error}",
            file=sys.stderr,
        )


def phase_status_path_for_output(output_path: Path) -> Path:
    """Return the hidden sibling ``.<name>.status.json`` path for an output target."""
    resolved = Path(output_path)
    return resolved.with_name(f".{resolved.name}.status.json")


def build_telemetry_summary(
    latest_metrics: Mapping[str, float],
    validation_losses: Sequence[float],
) -> dict[str, float | None]:
    """Summarize latest training, sparse-memory, and validation scalars safely."""
    pkm_top1_shares = [
        val
        for key, raw in latest_metrics.items()
        if key.startswith("ultramem_v2/layer_")
        and key.endswith("/top1_slot_share")
        and (val := _finite_float(raw)) is not None
    ]
    pkm_expand_rms = [
        val
        for key, raw in latest_metrics.items()
        if key.startswith("ultramem_v2/layer_")
        and key.endswith("/val_expand_rms")
        and (val := _finite_float(raw)) is not None
    ]
    finite_val = [v for v in validation_losses if math.isfinite(v)]
    summary: dict[str, float | None] = {
        "train_loss": _finite_float(latest_metrics.get("train/loss")),
        "grad_norm": _finite_float(latest_metrics.get("optimizer/grad_norm")),
        "lr": _finite_float(latest_metrics.get("optimizer/lr")),
        "tokens_per_second": _finite_float(
            latest_metrics.get("performance/tokens_per_second")
        ),
        "latest_validation_loss": finite_val[-1] if finite_val else None,
        "best_validation_loss": min(finite_val) if finite_val else None,
    }
    if "engram/tiered_hot_cache_hit_rate" in latest_metrics:
        summary["engram_hot_cache_hit_rate"] = _finite_float(
            latest_metrics.get("engram/tiered_hot_cache_hit_rate")
        )
    if "engram/tiered_nvme_read_rows" in latest_metrics:
        summary["engram_nvme_read_rows"] = _finite_float(
            latest_metrics.get("engram/tiered_nvme_read_rows")
        )
    if pkm_top1_shares:
        summary["pkm_max_top1_slot_share"] = max(pkm_top1_shares)
    if pkm_expand_rms:
        summary["pkm_max_val_expand_rms"] = max(pkm_expand_rms)
    if "grmc/ssi" in latest_metrics:
        summary["grmc_ssi"] = _finite_float(latest_metrics.get("grmc/ssi"))
    if "grmc/erank_working_ratio" in latest_metrics:
        summary["grmc_erank_working_ratio"] = _finite_float(
            latest_metrics.get("grmc/erank_working_ratio")
        )
    return {
        key: (round(val, 6) if val is not None else None)
        for key, val in summary.items()
    }


def evaluate_training_advisories(
    *,
    step: int,
    completed_tokens: int,
    max_tokens: int,
    elapsed_seconds: float,
    checkpoint_seconds: float,
    live_summary: Mapping[str, object],
    latest_metrics: Mapping[str, float],
    validation_losses: Sequence[float],
    grad_clip_norm: float,
    lr_schedule: str,
    wsd_decay_steps: int | None,
    grmc_factual_probe_in_corpus: bool = False,
) -> list[dict[str, object]]:
    """Derive actionable health warnings and pivot advisories from live training telemetry."""
    advisories: list[dict[str, object]] = []

    raw_loss = latest_metrics.get("train/loss")
    raw_grad = latest_metrics.get("optimizer/grad_norm")
    if (isinstance(raw_loss, (int, float)) and not math.isfinite(float(raw_loss))) or (
        isinstance(raw_grad, (int, float)) and not math.isfinite(float(raw_grad))
    ):
        advisories.append(
            make_advisory(
                "non_finite_metric",
                severity="warn",
                metric="train/loss",
                observed=None,
                threshold=None,
                summary="Non-finite loss or gradient norm observed in latest step.",
                recommended_action=(
                    "Inspect learning rate, batch provenance, and precision settings immediately; "
                    "do not promote checkpoints after a non-finite update."
                ),
            )
        )

    recent_tps = _finite_float(live_summary.get("recent_targets_per_second"))
    long_tps = _finite_float(live_summary.get("long_targets_per_second"))
    if (
        step >= 10
        and recent_tps is not None
        and long_tps is not None
        and long_tps > 0.0
        and recent_tps < 0.70 * long_tps
    ):
        advisories.append(
            make_advisory(
                "throughput_degradation",
                severity="warn",
                metric="recent_targets_per_second",
                observed=recent_tps,
                threshold=0.70 * long_tps,
                summary=(
                    f"Recent throughput ({recent_tps:,.0f} tok/s) dropped more than 30% below "
                    f"the 10-minute window ({long_tps:,.0f} tok/s)."
                ),
                recommended_action=(
                    "Check PCIe/NVMe contention, thermal throttling, competing host processes, "
                    "or background checkpoint writeback stalls."
                ),
            )
        )

    hot_hit = _finite_float(latest_metrics.get("engram/tiered_hot_cache_hit_rate"))
    if step >= 10 and hot_hit is not None and hot_hit < 0.60:
        advisories.append(
            make_advisory(
                "engram_hot_cache_thrash",
                severity="warn",
                metric="engram/tiered_hot_cache_hit_rate",
                observed=hot_hit,
                threshold=0.60,
                summary=(
                    f"Tiered Engram RAM hot-cache hit rate is {hot_hit:.1%} (< 60%), "
                    "increasing cold NVMe pread traffic."
                ),
                recommended_action=(
                    "Verify Zipfian hot-row seeding (`klab data engram-sizing --hot-rows-limit`), "
                    "increase `memory_hot_cache_rows` if host RAM permits, or raise "
                    "`memory_prefetch_workers`."
                ),
            )
        )

    if elapsed_seconds >= 120.0 and checkpoint_seconds > 0.10 * elapsed_seconds:
        share = checkpoint_seconds / elapsed_seconds
        advisories.append(
            make_advisory(
                "checkpoint_sync_overhead",
                severity="warn",
                metric="checkpoint_wall_fraction",
                observed=share,
                threshold=0.10,
                summary=(
                    f"Synchronous checkpointing consumed {share:.1%} of wall time "
                    f"({checkpoint_seconds:.1f}s / {elapsed_seconds:.1f}s)."
                ),
                recommended_action=(
                    "Enable `checkpoint.background: true` so snapshot serialization overlaps "
                    "optimizer updates, or widen checkpoint intervals."
                ),
            )
        )

    grad_norm = _finite_float(latest_metrics.get("optimizer/grad_norm"))
    if (
        grad_norm is not None
        and grad_clip_norm > 0.0
        and grad_norm > 5.0 * grad_clip_norm
    ):
        advisories.append(
            make_advisory(
                "grad_norm_spike",
                severity="warn",
                metric="optimizer/grad_norm",
                observed=grad_norm,
                threshold=5.0 * grad_clip_norm,
                summary=(
                    f"Pre-clip gradient norm ({grad_norm:.2f}) exceeded 5x "
                    f"`grad_clip_norm` ({grad_clip_norm:.2f})."
                ),
                recommended_action=(
                    "Inspect recent training batches or warmup schedule before altering "
                    "model architecture or precision."
                ),
            )
        )

    pkm_top1 = [
        val
        for key, raw in latest_metrics.items()
        if key.startswith("ultramem_v2/layer_")
        and key.endswith("/top1_slot_share")
        and (val := _finite_float(raw)) is not None
    ]
    if step >= 10 and pkm_top1 and max(pkm_top1) > 0.85:
        worst_share = max(pkm_top1)
        advisories.append(
            make_advisory(
                "pkm_slot_collapse",
                severity="warn",
                metric="ultramem_v2/max_top1_slot_share",
                observed=worst_share,
                threshold=0.85,
                summary=(
                    f"PKM top-1 slot traffic concentration reached {worst_share:.1%} (> 85%), "
                    "indicating sparse router collapse."
                ),
                recommended_action=(
                    "Check `memory_key_lr_scale` and router initialization; avoid lowering "
                    "sparse key learning rates silently."
                ),
            )
        )

    pkm_rms = [
        val
        for key, raw in latest_metrics.items()
        if key.startswith("ultramem_v2/layer_")
        and key.endswith("/val_expand_rms")
        and (val := _finite_float(raw)) is not None
    ]
    if step >= 10 and pkm_rms and max(pkm_rms) >= 0.15:
        peak_rms = max(pkm_rms)
        advisories.append(
            make_advisory(
                "sparse_coadaptation_check",
                severity="pivot",
                metric="ultramem_v2/max_val_expand_rms",
                observed=peak_rms,
                threshold=0.15,
                summary=(
                    f"PKM value-expansion RMS reached {peak_rms:.3f} (>= 0.15); sparse memory "
                    "is carrying substantial activation mass."
                ),
                recommended_action=(
                    "Run a core-only verification (`klab weights export --strip-sparse-memory` + "
                    "`klab probe`) at the next checkpoint to confirm the dense backbone remains strong."
                ),
            )
        )

    finite_val = [v for v in validation_losses if math.isfinite(v)]
    if len(finite_val) >= 3:
        older = finite_val[-3]
        newest = finite_val[-1]
        rel_gain = (older - newest) / max(abs(older), 1e-9)
        if rel_gain < 0.002:
            advisories.append(
                make_advisory(
                    "validation_loss_plateau",
                    severity="pivot",
                    metric="validation/relative_improvement_3evals",
                    observed=rel_gain,
                    threshold=0.002,
                    summary=(
                        f"Validation loss improved by {rel_gain:.2%} over the last 3 evaluations "
                        f"({older:.4f} -> {newest:.4f})."
                    ),
                    recommended_action=(
                        "Evaluate a WSD decay branch (`--wsd-decay-tokens`), run `klab probe`, "
                        "or inspect Rho-1 / mixture token weights for saturation."
                    ),
                )
            )

    if lr_schedule == "wsd" and wsd_decay_steps is None and max_tokens > 0:
        progress_fraction = completed_tokens / max_tokens
        crossed = [m for m in (0.25, 0.50, 0.75, 1.00) if progress_fraction >= m]
        if crossed:
            milestone = crossed[-1]
            advisories.append(
                make_advisory(
                    "wsd_branch_milestone",
                    severity="pivot",
                    metric="tokens_progress_fraction",
                    observed=progress_fraction,
                    threshold=milestone,
                    summary=(
                        f"WSD constant-LR trunk reached the {milestone:.0%} token milestone "
                        f"({completed_tokens:,} / {max_tokens:,} tokens)."
                    ),
                    recommended_action=(
                        "Trunk stays open-ended; you can fork a `1 - sqrt(t/T)` cooldown branch "
                        "from the latest checkpoint (`--resume ... --wsd-decay-tokens`) without "
                        "capping or stopping the trunk."
                    ),
                )
            )

    ssi_val = _finite_float(latest_metrics.get("grmc/ssi"))
    if (
        grmc_factual_probe_in_corpus
        and 150_000_000 <= completed_tokens <= 300_000_000
        and ssi_val is not None
        and ssi_val <= 0.0
    ):
        advisories.append(
            make_advisory(
                "grmc_ssi_non_positive",
                severity="warn",
                metric="grmc/ssi",
                observed=ssi_val,
                threshold=0.0,
                summary=(
                    f"Selective Specificity Index (SSI={ssi_val:.4f} <= 0) at "
                    f"{completed_tokens:,} tokens: facts are not localizing in sparse memory."
                ),
                recommended_action=(
                    "Run `klab grmc advise --exp <id>` and inspect sparse-memory learning rate "
                    "multipliers or gate initialization before continuing past 300M tokens."
                ),
            )
        )

    erank_ratio = _finite_float(latest_metrics.get("grmc/erank_working_ratio"))
    if step >= 10 and erank_ratio is not None and erank_ratio < 0.20:
        advisories.append(
            make_advisory(
                "grmc_erank_collapse",
                severity="warn",
                metric="grmc/erank_working_ratio",
                observed=erank_ratio,
                threshold=0.20,
                summary=(
                    f"Working-bus effective rank dropped to {erank_ratio:.1%} "
                    "(< 20% of max rank min(D, N_tokens)), indicating representation collapse."
                ),
                recommended_action=(
                    "Inspect RMSNorm placement, learning-rate warmup, or residual scaling; "
                    "consider early stopping this run."
                ),
            )
        )

    return advisories


def evaluate_rsd_advisories(
    *,
    completed_prompts: int,
    accepted_count: int,
    high_surprisal_reject_count: int,
) -> list[dict[str, object]]:
    """Evaluate Reverse Speculative Decoding acceptance and surprisal advisories."""
    advisories: list[dict[str, object]] = []
    if completed_prompts < 10:
        return advisories
    accept_rate = accepted_count / completed_prompts
    surprisal_rate = high_surprisal_reject_count / completed_prompts
    if accept_rate < 0.10:
        advisories.append(
            make_advisory(
                "low_accept_rate",
                severity="warn",
                metric="rsd/accept_rate",
                observed=accept_rate,
                threshold=0.10,
                summary=(
                    f"RSD acceptance rate is {accept_rate:.1%} ({accepted_count}/{completed_prompts} prompts)."
                ),
                recommended_action=(
                    "Increase `--samples-per-prompt`, check verifier strictness, or use "
                    "`--mode interactive` so low-probability teacher tokens resample from the student."
                ),
            )
        )
    if surprisal_rate > 0.70:
        advisories.append(
            make_advisory(
                "high_surprisal_rejection",
                severity="warn",
                metric="rsd/high_surprisal_reject_rate",
                observed=surprisal_rate,
                threshold=0.70,
                summary=(
                    f"{surprisal_rate:.1%} of prompts were rejected due to high student surprisal."
                ),
                recommended_action=(
                    "Do not bypass RSD with raw teacher SFT; switch to `--mode interactive` or "
                    "adjust `--prob-threshold` / `--max-low-prob-fraction` incrementally."
                ),
            )
        )
    return advisories


def evaluate_rlvr_advisories(
    *,
    zero_variance_history: Sequence[float],
    mean_post_solution_think_tokens: float,
) -> list[dict[str, object]]:
    """Evaluate GRPO / RLVR rollout variance and overthinking advisories."""
    advisories: list[dict[str, object]] = []
    if len(zero_variance_history) >= 3 and all(
        rate >= 0.80 for rate in zero_variance_history[-3:]
    ):
        latest_rate = float(zero_variance_history[-1])
        advisories.append(
            make_advisory(
                "zero_advantage_collapse",
                severity="warn",
                metric="rlvr/zero_variance_group_rate",
                observed=latest_rate,
                threshold=0.80,
                summary=(
                    f"Zero-variance rollout groups stayed >= 80% for 3 consecutive steps "
                    f"(latest {latest_rate:.1%}), starving policy gradients."
                ),
                recommended_action=(
                    "Prompts are either saturated (all pass) or out of reach (all fail); "
                    "rebalance prompt difficulty, raise `group_size`, or adjust `temperature`."
                ),
            )
        )
    if mean_post_solution_think_tokens > 64.0:
        advisories.append(
            make_advisory(
                "post_solution_overthinking",
                severity="warn",
                metric="rlvr/mean_post_solution_think_tokens",
                observed=mean_post_solution_think_tokens,
                threshold=64.0,
                summary=(
                    f"Rollouts average {mean_post_solution_think_tokens:.1f} reasoning tokens "
                    "after already reaching the answer (> 64)."
                ),
                recommended_action=(
                    "Increase `grpo.overthinking_penalty_weight` or tighten "
                    "`grpo.overthinking_grace_tokens`."
                ),
            )
        )
    return advisories


def _parse_age_seconds(payload: Mapping[str, object], file_path: Path) -> float | None:
    observed_raw = payload.get("observed_at_utc")
    if isinstance(observed_raw, str):
        try:
            observed = datetime.fromisoformat(observed_raw)
            if observed.tzinfo is None:
                observed = observed.replace(tzinfo=UTC)
            return max((datetime.now(UTC) - observed).total_seconds(), 0.0)
        except ValueError:
            pass
    updated_unix = _finite_float(payload.get("updated_unix"))
    if updated_unix is not None:
        return max(datetime.now(UTC).timestamp() - updated_unix, 0.0)
    try:
        return max(datetime.now(UTC).timestamp() - file_path.stat().st_mtime, 0.0)
    except OSError:
        return None


def resolve_status_file(target: Path) -> Path | None:
    """Locate a phase status or progress JSON file for ``target`` if one exists."""
    candidate = Path(target)
    if candidate.is_file():
        return candidate
    sibling = phase_status_path_for_output(candidate)
    if candidate.is_dir():
        for inner in (
            candidate / "progress.json",
            candidate / ".score_rho1.status.json",
            sibling,
            candidate / "rlvr_receipt.json",
        ):
            if inner.is_file():
                return inner
        return None
    if sibling.is_file():
        return sibling
    return None


def inspect_phase_status_target(
    target: Path,
    *,
    stalled_after_seconds: float = DEFAULT_STALLED_AFTER_SECONDS,
) -> dict[str, object] | None:
    """Read and normalize a phase status or run ``progress.json`` file."""
    status_file = resolve_status_file(target)
    if status_file is None:
        return None
    raw = json.loads(status_file.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"status file {status_file} must contain a JSON object")

    age_seconds = _parse_age_seconds(raw, status_file)
    phase = str(
        raw.get("phase")
        or ("training" if "runtime_forecast" in raw else None)
        or ("rlvr" if raw.get("format") == "klab_rlvr_v1" else None)
        or "phase"
    )
    raw_state = str(raw.get("state") or raw.get("status") or "UNKNOWN").upper()
    terminal_states = {
        "COMPLETE",
        "COMPLETED",
        "FINISHED",
        "FAILED",
        "INTERRUPTED",
    }
    state = "COMPLETE" if raw_state in {"COMPLETED", "FINISHED"} else raw_state

    advisories_raw = raw.get("advisories")
    if advisories_raw is None and isinstance(raw.get("runtime_forecast"), dict):
        advisories_raw = raw["runtime_forecast"].get("advisories")
    advisories: list[dict[str, object]] = (
        [dict(item) for item in advisories_raw if isinstance(item, dict)]
        if isinstance(advisories_raw, list)
        else []
    )

    telemetry_raw = raw.get("telemetry_summary")
    if telemetry_raw is None and isinstance(raw.get("runtime_forecast"), dict):
        telemetry_raw = raw["runtime_forecast"].get("telemetry_summary")
    if telemetry_raw is None and isinstance(raw.get("latest_metrics"), dict):
        telemetry_raw = raw.get("latest_metrics")
    telemetry_summary = dict(telemetry_raw) if isinstance(telemetry_raw, dict) else None

    eta_seconds = _finite_float(raw.get("eta_seconds"))
    if eta_seconds is None and isinstance(raw.get("runtime_forecast"), dict):
        live = raw["runtime_forecast"].get("live")
        if isinstance(live, dict):
            eta_seconds = _finite_float(live.get("eta_high_seconds"))

    if (
        state not in terminal_states
        and age_seconds is not None
        and age_seconds >= stalled_after_seconds
    ):
        state = "NO_PROGRESS"
        eta_seconds = None
        advisories.append(
            make_advisory(
                "stale_heartbeat",
                severity="warn",
                metric="snapshot_age_seconds",
                observed=age_seconds,
                threshold=stalled_after_seconds,
                summary=(
                    f"Stored status was still '{raw_state}', but no update has been written "
                    f"for {age_seconds:.0f}s (>= {stalled_after_seconds:.0f}s)."
                ),
                recommended_action=(
                    "Do not treat a stored 'running' status as an active heartbeat; verify "
                    "whether the process exited or stalled before resuming."
                ),
            )
        )

    completed = _finite_float(
        raw.get("completed_work")
        if "completed_work" in raw
        else raw.get("tokens_seen", raw.get("step"))
    )
    total = _finite_float(
        raw.get("total_work")
        if "total_work" in raw
        else raw.get("max_steps", raw.get("total_steps"))
    )
    if total is None and isinstance(raw.get("runtime_forecast"), dict):
        sig = raw["runtime_forecast"].get("planning")
        if isinstance(sig, dict):
            total = _finite_float(sig.get("target_tokens"))

    return {
        "schema_version": STATUS_SCHEMA_VERSION,
        "run_id": str(raw.get("run_id") or Path(target).name),
        "target_path": str(status_file),
        "phase": phase,
        "availability": "available",
        "reason": None,
        "state": state,
        "snapshot_age_seconds": round(age_seconds, 3)
        if age_seconds is not None
        else None,
        "completed_work": completed,
        "total_work": total,
        "unit": raw.get("unit"),
        "eta_seconds": round(eta_seconds, 2) if eta_seconds is not None else None,
        "telemetry_summary": telemetry_summary,
        "advisories": advisories,
        "latest": raw,
        "final_observed": raw.get("runtime_forecast", {}).get("final_observed")
        if isinstance(raw.get("runtime_forecast"), dict)
        else None,
        "records": [],
    }


def render_runtime_status_text(result: Mapping[str, object]) -> str:
    """Render a concise operational summary for ``klab runtime status`` (without ``--json``)."""
    run_id = result.get("run_id", "unknown")
    if result.get("availability") != "available":
        reason = result.get("reason") or "unavailable"
        return f"status: unavailable ({run_id}) - {reason}"

    latest = result.get("latest")
    latest_dict = latest if isinstance(latest, dict) else {}
    phase = str(result.get("phase") or latest_dict.get("phase") or "training")
    state = str(
        result.get("state")
        or latest_dict.get("state")
        or latest_dict.get("status")
        or "UNKNOWN"
    )
    age = _finite_float(result.get("snapshot_age_seconds"))
    age_str = f"{age:.1f}s ago" if age is not None else "age unknown"

    completed = _finite_float(
        result.get("completed_work")
        if "completed_work" in result
        else latest_dict.get("completed_work")
    )
    total = _finite_float(
        result.get("total_work")
        if "total_work" in result
        else latest_dict.get("total_work")
    )
    unit = result.get("unit") or latest_dict.get("unit") or "units"

    eta_low: float | None = None
    eta_high = _finite_float(result.get("eta_seconds"))
    derived = latest_dict.get("derived")
    derived_dict = derived if isinstance(derived, dict) else {}
    live = derived_dict.get("live")
    if isinstance(live, dict):
        eta_low = _finite_float(live.get("eta_low_seconds"))
        eta_high = _finite_float(live.get("eta_high_seconds")) or eta_high

    lines = [f"{phase} [{state}] id={run_id} (observed {age_str})"]
    if completed is not None:
        if total is not None and total > 0:
            pct = 100.0 * completed / total
            lines.append(
                f"  progress: {completed:,.0f} / {total:,.0f} {unit} ({pct:.1f}%)"
            )
        else:
            lines.append(f"  progress: {completed:,.0f} {unit}")

    if eta_low is not None and eta_high is not None and eta_low != eta_high:
        lines.append(f"  eta: {eta_low:.1f}s .. {eta_high:.1f}s")
    elif eta_high is not None:
        lines.append(f"  eta: {eta_high:.1f}s")

    telemetry = result.get("telemetry_summary") or derived_dict.get("telemetry_summary")
    if isinstance(telemetry, dict):
        shown = [f"{k}={v}" for k, v in telemetry.items() if v is not None]
        if shown:
            lines.append("  telemetry: " + ", ".join(shown))

    advisories = result.get("advisories") or derived_dict.get("advisories")
    if isinstance(advisories, list) and advisories:
        lines.append(f"  advisories ({len(advisories)}):")
        for item in advisories:
            if not isinstance(item, dict):
                continue
            sev = str(item.get("severity", "info")).upper()
            code = item.get("code", "advisory")
            summary = item.get("summary", "")
            action = item.get("recommended_action", "")
            lines.append(f"    [{sev}] {code}: {summary}")
            if action:
                lines.append(f"      action: {action}")
    else:
        lines.append("  advisories: none")

    return "\n".join(lines)
