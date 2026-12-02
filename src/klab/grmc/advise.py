"""Successive Halving & Early-Stop Advisor for GRMC / Fast-Weight Experiments.

Screens experiment runs across the ``[min_tokens, max_tokens]`` milestone window
(default: ``150M - 300M`` tokens) and flags runs for early stopping when:
1. ``ssi <= 0.0`` (facts fail to compartmentalize into sparse memory vs trunk).
2. ``erank_working < 0.20 * hidden_dim`` (silent representation rank collapse).
3. ``tokens_per_sec`` regresses by ``> 10%`` against the matched Iso-FLOP baseline.

CLI usage:
    klab grmc advise --exp <experiment_id> [--ledger-root DIR] [--json]
    python -m klab.grmc.advise --exp <experiment_id> [--ledger-root DIR] [--json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict

from klab.grmc.ledger import LoadedLedgerRun, load_experiment_runs

DEFAULT_MIN_TOKENS = 150_000_000
DEFAULT_MAX_TOKENS = 300_000_000
DEFAULT_ERANK_MIN_RATIO = 0.20
DEFAULT_TPS_MAX_REGRESSION = 0.10
DEFAULT_ISO_FLOP_TOLERANCE = 0.05


class RunAdvisoryFlag(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    metric: str
    observed: float
    threshold: float
    reason: str


class RunAdviseReport(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    run_name: str
    ablation_tier: str | None = None
    verdict: Literal["CONTINUE", "EARLY_STOP", "PENDING_WINDOW"]
    evaluated_tokens: int
    training_active_flops_per_token: int
    matched_baseline_run_id: str | None = None
    factual_probe_in_corpus: bool = False
    ssi: float | None = None
    erank_working: float | None = None
    erank_working_ratio: float | None = None
    tokens_per_sec: float | None = None
    baseline_tokens_per_sec: float | None = None
    flags: tuple[RunAdvisoryFlag, ...] = ()


class ExperimentAdviseSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    experiment_id: str
    min_tokens: int
    max_tokens: int
    runs: tuple[RunAdviseReport, ...]


def _window_metrics(
    run: LoadedLedgerRun, *, min_tokens: int, max_tokens: int
) -> tuple[int, dict[str, float], float | None]:
    """Aggregate latest probe scalars and median TPS inside ``[min_tokens, max_tokens]``."""
    in_window = [
        ev
        for ev in run.events
        if min_tokens <= int(ev.get("tokens_seen", 0)) <= max_tokens
    ]
    max_seen = max(
        [int(ev.get("tokens_seen", 0)) for ev in run.events]
        + [int(run.manifest.completed_tokens)],
        default=0,
    )
    if not in_window:
        # If the run already passed max_tokens without an exact event inside the
        # window, inspect the earliest event after min_tokens (or latest overall).
        after_min = [
            ev for ev in run.events if int(ev.get("tokens_seen", 0)) >= min_tokens
        ]
        if after_min:
            in_window = [after_min[0]]
        else:
            return max_seen, {}, run.manifest.sustained_tokens_per_sec

    merged_scalars: dict[str, float] = {}
    tps_vals: list[float] = []
    eval_tokens = int(in_window[-1].get("tokens_seen", max_seen))
    for ev in in_window:
        m = ev.get("metrics", {})
        if isinstance(m, dict):
            for k, v in m.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    merged_scalars[str(k)] = float(v)
            tps = m.get("performance/tokens_per_second")
            if isinstance(tps, (int, float)) and float(tps) > 0.0:
                tps_vals.append(float(tps))

    eff_tps = (
        float(median(tps_vals)) if tps_vals else run.manifest.sustained_tokens_per_sec
    )
    return eval_tokens, merged_scalars, eff_tps


def _pick_matched_baseline(
    target: LoadedLedgerRun,
    candidates: Sequence[LoadedLedgerRun],
    tps_by_run: dict[str, float | None],
    *,
    explicit_baseline_id: str | None = None,
    flop_tolerance: float = DEFAULT_ISO_FLOP_TOLERANCE,
) -> LoadedLedgerRun | None:
    if explicit_baseline_id is not None:
        for cand in candidates:
            if cand.manifest.run_id == explicit_baseline_id:
                return cand
        raise ValueError(
            f"baseline run {explicit_baseline_id!r} not found in experiment"
        )

    target_flops = float(target.manifest.iso_flops.training_active_flops_per_token)
    if target_flops <= 0:
        return None

    matched: list[LoadedLedgerRun] = []
    for cand in candidates:
        if cand.manifest.run_id == target.manifest.run_id:
            continue
        cand_flops = float(cand.manifest.iso_flops.training_active_flops_per_token)
        rel_diff = abs(cand_flops - target_flops) / target_flops
        if rel_diff <= flop_tolerance and tps_by_run.get(cand.manifest.run_id):
            matched.append(cand)
    if not matched:
        return None
    # Prefer a run explicitly tagged as baseline/dense, otherwise the highest-TPS
    # matched-FLOP reference run.
    for cand in matched:
        tier = (cand.manifest.ablation_tier or "").lower()
        name = cand.manifest.run_name.lower()
        if "baseline" in tier or "dense" in tier or "baseline" in name:
            return cand
    return max(matched, key=lambda r: tps_by_run.get(r.manifest.run_id) or 0.0)


def advise_experiment(
    runs: Sequence[LoadedLedgerRun],
    *,
    min_tokens: int = DEFAULT_MIN_TOKENS,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    erank_min_ratio: float = DEFAULT_ERANK_MIN_RATIO,
    tps_max_regression: float = DEFAULT_TPS_MAX_REGRESSION,
    iso_flop_tolerance: float = DEFAULT_ISO_FLOP_TOLERANCE,
    baseline_run_id: str | None = None,
    require_ssi: bool = False,
) -> ExperimentAdviseSummary:
    """Evaluate Successive Halving / Early-Stop rules across ``runs``."""
    if not runs:
        raise ValueError("advise_experiment requires at least one LoadedLedgerRun")
    if min_tokens < 0 or max_tokens < min_tokens:
        raise ValueError("invalid [min_tokens, max_tokens] window")

    extracted: dict[str, tuple[int, dict[str, float], float | None]] = {}
    tps_by_run: dict[str, float | None] = {}
    for run in runs:
        tok, scalars, tps = _window_metrics(
            run, min_tokens=min_tokens, max_tokens=max_tokens
        )
        extracted[run.manifest.run_id] = (tok, scalars, tps)
        tps_by_run[run.manifest.run_id] = tps

    reports: list[RunAdviseReport] = []
    for run in runs:
        rid = run.manifest.run_id
        eval_tokens, scalars, tps = extracted[rid]
        hidden_dim = int(
            run.manifest.config.get("model", {}).get("hidden_dim", 1)
            if isinstance(run.manifest.config.get("model"), dict)
            else 1
        )
        matched_base = _pick_matched_baseline(
            run,
            runs,
            tps_by_run,
            explicit_baseline_id=baseline_run_id,
            flop_tolerance=iso_flop_tolerance,
        )
        base_id = (
            matched_base.manifest.run_id
            if matched_base is not None and matched_base.manifest.run_id != rid
            else None
        )
        base_tps = tps_by_run.get(base_id) if base_id is not None else None

        eval_cfg = run.manifest.config.get("evaluation")
        grmc_cfg = (
            eval_cfg.get("grmc")
            if isinstance(eval_cfg, dict) and isinstance(eval_cfg.get("grmc"), dict)
            else {}
        )
        factual_attested = bool(grmc_cfg.get("factual_probe_in_corpus"))

        if eval_tokens < min_tokens:
            reports.append(
                RunAdviseReport(
                    run_id=rid,
                    run_name=run.manifest.run_name,
                    ablation_tier=run.manifest.ablation_tier,
                    verdict="PENDING_WINDOW",
                    evaluated_tokens=eval_tokens,
                    training_active_flops_per_token=(
                        run.manifest.iso_flops.training_active_flops_per_token
                    ),
                    matched_baseline_run_id=base_id,
                    factual_probe_in_corpus=factual_attested,
                    tokens_per_sec=tps,
                    baseline_tokens_per_sec=base_tps,
                )
            )
            continue

        ssi = scalars.get("grmc/ssi")
        erank_work = scalars.get("grmc/erank_working")
        erank_ratio = (
            scalars.get("grmc/erank_working_ratio")
            if "grmc/erank_working_ratio" in scalars
            else (
                erank_work / float(max(1, hidden_dim))
                if erank_work is not None
                else None
            )
        )

        flags: list[RunAdvisoryFlag] = []
        has_sparse_memory = run.manifest.iso_flops.sparse_lookup_parameters > 0
        if (
            ssi is not None
            and has_sparse_memory
            and (factual_attested or require_ssi)
            and ssi <= 0.0
        ):
            flags.append(
                RunAdvisoryFlag(
                    code="ssi_non_positive",
                    metric="grmc/ssi",
                    observed=ssi,
                    threshold=0.0,
                    reason=(
                        f"Selective Specificity Index (SSI={ssi:.4f} <= 0): factual "
                        "memory gain does not exceed algorithmic memory leakage."
                    ),
                )
            )

        if erank_ratio is not None and erank_ratio < erank_min_ratio:
            flags.append(
                RunAdvisoryFlag(
                    code="erank_collapse",
                    metric="grmc/erank_working_ratio",
                    observed=erank_ratio,
                    threshold=erank_min_ratio,
                    reason=(
                        f"Working-bus effective rank ratio ({erank_ratio:.1%}) fell below "
                        f"{erank_min_ratio:.0%} of max rank min(D={hidden_dim}, N_tokens)"
                        + (
                            f" (erank={erank_work:.2f})."
                            if erank_work is not None
                            else "."
                        )
                    ),
                )
            )

        if (
            tps is not None
            and base_tps is not None
            and base_tps > 0.0
            and tps < (1.0 - tps_max_regression) * base_tps
        ):
            min_allowed_tps = (1.0 - tps_max_regression) * base_tps
            drop_pct = (1.0 - (tps / base_tps)) * 100.0
            flags.append(
                RunAdvisoryFlag(
                    code="throughput_regression",
                    metric="performance/tokens_per_second",
                    observed=tps,
                    threshold=min_allowed_tps,
                    reason=(
                        f"Throughput ({tps:,.1f} tok/s) regressed by {drop_pct:.1f}% "
                        f"(> {tps_max_regression:.0%}) vs Iso-FLOP baseline {base_id} "
                        f"({base_tps:,.1f} tok/s)."
                    ),
                )
            )

        verdict: Literal["CONTINUE", "EARLY_STOP"] = (
            "EARLY_STOP" if flags else "CONTINUE"
        )
        reports.append(
            RunAdviseReport(
                run_id=rid,
                run_name=run.manifest.run_name,
                ablation_tier=run.manifest.ablation_tier,
                verdict=verdict,
                evaluated_tokens=eval_tokens,
                training_active_flops_per_token=(
                    run.manifest.iso_flops.training_active_flops_per_token
                ),
                matched_baseline_run_id=base_id,
                factual_probe_in_corpus=factual_attested,
                ssi=ssi,
                erank_working=erank_work,
                erank_working_ratio=erank_ratio,
                tokens_per_sec=tps,
                baseline_tokens_per_sec=base_tps,
                flags=tuple(flags),
            )
        )

    return ExperimentAdviseSummary(
        experiment_id=runs[0].manifest.experiment_id,
        min_tokens=min_tokens,
        max_tokens=max_tokens,
        runs=tuple(reports),
    )


def format_advise_table(summary: ExperimentAdviseSummary) -> str:
    lines = [
        (
            f"Experiment: {summary.experiment_id}  "
            f"(Screening window: {summary.min_tokens:,} .. {summary.max_tokens:,} tokens)"
        ),
        "-" * 96,
        f"{'RUN ID':<24} {'VERDICT':<15} {'TOKENS':>12} {'SSI':>9} {'ERANK/D':>9} {'TOK/S':>11}  FLAGS",
        "-" * 96,
    ]
    for r in summary.runs:
        ssi_str = f"{r.ssi:+.4f}" if r.ssi is not None else "n/a"
        er_str = (
            f"{r.erank_working_ratio * 100.0:6.1f}%"
            if r.erank_working_ratio is not None
            else "n/a"
        )
        tps_str = f"{r.tokens_per_sec:,.1f}" if r.tokens_per_sec is not None else "n/a"
        flag_codes = ", ".join(f.code for f in r.flags) if r.flags else "-"
        if flag_codes == "-" and r.ssi is not None and not r.factual_probe_in_corpus:
            flag_codes = "note:ssi_unattested"
        lines.append(
            f"{r.run_id:<24} {r.verdict:<15} {r.evaluated_tokens:>12,} "
            f"{ssi_str:>9} {er_str:>9} {tps_str:>11}  {flag_codes}"
        )
        for flag in r.flags:
            lines.append(f"    -> [{flag.code}] {flag.reason}")
    return "\n".join(lines)


def build_advise_argparser(
    parser: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(
        prog="klab grmc advise",
        description="Successive Halving / Early-Stop Advisor for GRMC & Fast-Weight runs.",
    )
    p.add_argument(
        "--exp",
        required=True,
        help="Experiment ID or path to experiment ledger directory.",
    )
    p.add_argument(
        "--ledger-root",
        type=Path,
        default=None,
        help="Optional root directory containing <experiment_id>/<run_id>/ ledgers.",
    )
    p.add_argument(
        "--baseline",
        default=None,
        help="Optional explicit baseline run_id for throughput comparison.",
    )
    p.add_argument(
        "--min-tokens",
        type=int,
        default=DEFAULT_MIN_TOKENS,
        help="Start of early-screening token window (default: 150,000,000).",
    )
    p.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="End of early-screening token window (default: 300,000,000).",
    )
    p.add_argument(
        "--erank-min-ratio",
        type=float,
        default=DEFAULT_ERANK_MIN_RATIO,
        help="Minimum working_bus effective-rank / width ratio (default: 0.20).",
    )
    p.add_argument(
        "--tps-max-regression",
        type=float,
        default=DEFAULT_TPS_MAX_REGRESSION,
        help="Maximum allowed throughput regression vs Iso-FLOP baseline (default: 0.10).",
    )
    p.add_argument(
        "--require-ssi",
        action="store_true",
        help=(
            "Enforce SSI > 0 early-stop screening even if the run manifest did not "
            "set evaluation.grmc.factual_probe_in_corpus=true."
        ),
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON summary.",
    )
    return p


def run_advise_cli(args: argparse.Namespace) -> int:
    runs = load_experiment_runs(args.exp, ledger_root=args.ledger_root)
    summary = advise_experiment(
        runs,
        min_tokens=args.min_tokens,
        max_tokens=args.max_tokens,
        erank_min_ratio=args.erank_min_ratio,
        tps_max_regression=args.tps_max_regression,
        baseline_run_id=args.baseline,
        require_ssi=bool(getattr(args, "require_ssi", False)),
    )
    if args.json:
        print(json.dumps(summary.model_dump(mode="json"), indent=2, sort_keys=True))
    else:
        print(format_advise_table(summary))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_advise_argparser()
    parsed = parser.parse_args(argv)
    try:
        return run_advise_cli(parsed)
    except (OSError, ValueError, TypeError) as error:
        if parsed.json:
            print(json.dumps({"status": "error", "error": str(error)}))
        else:
            print(f"klab grmc advise: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
