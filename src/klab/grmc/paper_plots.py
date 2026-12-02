"""Deterministic Publication Figure & Table Generator for GRMC & Fast-Weights.

Reads sealed ``run_manifest.json`` and ``metrics.jsonl`` experiment ledgers and
renders vector ``.pdf`` + ``.svg`` figures alongside Markdown and LaTeX
``booktabs`` summary tables:

1. ``fig1_iso_flop_pareto.{pdf,svg}``: Validation perplexity & probe accuracy vs
   cumulative active PetaFLOPs across ablation tiers, highlighting the Pareto frontier.
2. ``fig2_compartmentalization_divergence.{pdf,svg}``: Dual-axis trajectory of
   ``delta_fact`` vs ``delta_algo`` and Selective Specificity Index (``SSI``).
3. ``fig3_surgical_amnesia_swap.{pdf,svg}``: Grouped bar comparison of ``full``,
   ``zero_engram``, ``zero_all_memory``, and ``swapped_engram_shard`` across
   factual vs algorithmic tasks.
4. ``fig4_gradient_survival_rankme.{pdf,svg}``: LM head ``eta_head`` vs bypass
   projections and ``working_bus`` vs ``memory_bus`` RankMe trajectories.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from klab.grmc.advise import advise_experiment
from klab.grmc.ledger import LoadedLedgerRun, load_experiment_runs

# Okabe-Ito colorblind-safe publication palette (matches klab.dashboard.ui.SERIES)
PALETTE = (
    "#0072B2",  # blue
    "#D55E00",  # vermilion
    "#009E73",  # bluish green
    "#CC79A7",  # reddish purple
    "#E69F00",  # orange
    "#56B4E9",  # sky blue
    "#6E7781",  # neutral slate
)

_RC_STYLE = {
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "klab-grmc-paper-v1",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.grid": True,
    "grid.alpha": 0.22,
    "grid.linestyle": "--",
}


def _run_label(run: LoadedLedgerRun) -> str:
    if run.manifest.ablation_tier:
        return f"{run.manifest.ablation_tier} ({run.manifest.run_id})"
    return f"{run.manifest.run_name} ({run.manifest.run_id})"


def _extract_series(
    run: LoadedLedgerRun, metric_key: str, *, x_key: str = "tokens_seen"
) -> tuple[list[float], list[float]]:
    xs: list[float] = []
    ys: list[float] = []
    for ev in run.events:
        m = ev.get("metrics", {})
        if not isinstance(m, dict) or metric_key not in m:
            continue
        raw_y = m[metric_key]
        raw_x = ev.get(x_key, 0.0)
        if (
            isinstance(raw_y, (int, float))
            and not isinstance(raw_y, bool)
            and math.isfinite(float(raw_y))
            and isinstance(raw_x, (int, float))
        ):
            xs.append(float(raw_x))
            ys.append(float(raw_y))
    return xs, ys


def _latest_scalar(run: LoadedLedgerRun, metric_key: str) -> float | None:
    _, ys = _extract_series(run, metric_key)
    return ys[-1] if ys else None


def _pareto_frontier_min_y(
    points: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Non-dominated frontier where both lower X (FLOPs) and lower Y (PPL) win."""
    ordered = sorted(points, key=lambda p: (p[0], p[1]))
    frontier: list[tuple[float, float]] = []
    best_y = float("inf")
    for x, y in ordered:
        if y < best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def _pareto_frontier_max_y(
    points: list[tuple[float, float]],
) -> list[tuple[float, float]]:
    """Non-dominated frontier where lower X (FLOPs) and higher Y (accuracy) win."""
    ordered = sorted(points, key=lambda p: (p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    best_y = float("-inf")
    for x, y in ordered:
        if y > best_y:
            frontier.append((x, y))
            best_y = y
    return frontier


def _save_vector_pair(fig: Any, out_dir: Path, stem: str) -> tuple[Path, Path]:
    pdf_path = out_dir / f"{stem}.pdf"
    svg_path = out_dir / f"{stem}.svg"
    fig.savefig(
        pdf_path,
        format="pdf",
        bbox_inches="tight",
        metadata={"CreationDate": None, "Producer": "klab-grmc"},
    )
    fig.savefig(
        svg_path,
        format="svg",
        bbox_inches="tight",
        metadata={"Date": None, "Creator": "klab-grmc"},
    )
    return pdf_path, svg_path


def _plot_iso_flop_pareto(
    plt: Any, runs: Sequence[LoadedLedgerRun], out_dir: Path
) -> tuple[Path, Path]:
    fig, (ax_ppl, ax_acc) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150)
    ppl_terminal: list[tuple[float, float]] = []
    acc_terminal: list[tuple[float, float]] = []

    for idx, run in enumerate(runs):
        color = PALETTE[idx % len(PALETTE)]
        label = _run_label(run)

        xs_pf, ys_ppl = _extract_series(
            run, "validation/perplexity", x_key="cumulative_active_petaflops"
        )
        if not ys_ppl:
            xs_pf, ys_loss = _extract_series(
                run, "validation/loss", x_key="cumulative_active_petaflops"
            )
            ys_ppl = [math.exp(min(v, 20.0)) for v in ys_loss]
        if xs_pf and ys_ppl:
            ax_ppl.plot(
                xs_pf,
                ys_ppl,
                marker="o",
                markersize=4,
                linewidth=1.6,
                color=color,
                label=label,
            )
            ppl_terminal.append((xs_pf[-1], ys_ppl[-1]))

        xs_acc_f, ys_acc_f = _extract_series(
            run, "grmc/acc_fact_full", x_key="cumulative_active_petaflops"
        )
        _, ys_acc_a = _extract_series(
            run, "grmc/acc_algo_full", x_key="cumulative_active_petaflops"
        )
        if xs_acc_f and ys_acc_f:
            if len(ys_acc_a) == len(ys_acc_f):
                mean_acc = [
                    0.5 * (f + a) * 100.0
                    for f, a in zip(ys_acc_f, ys_acc_a, strict=True)
                ]
            else:
                mean_acc = [f * 100.0 for f in ys_acc_f]
            ax_acc.plot(
                xs_acc_f,
                mean_acc,
                marker="s",
                markersize=4,
                linewidth=1.6,
                color=color,
                label=label,
            )
            acc_terminal.append((xs_acc_f[-1], mean_acc[-1]))

    if len(ppl_terminal) >= 2:
        front = _pareto_frontier_min_y(ppl_terminal)
        ax_ppl.plot(
            [p[0] for p in front],
            [p[1] for p in front],
            linestyle=":",
            linewidth=1.8,
            color="#111111",
            label="Iso-FLOP Pareto frontier",
        )
    if len(acc_terminal) >= 2:
        front_a = _pareto_frontier_max_y(acc_terminal)
        ax_acc.plot(
            [p[0] for p in front_a],
            [p[1] for p in front_a],
            linestyle=":",
            linewidth=1.8,
            color="#111111",
            label="Iso-FLOP Pareto frontier",
        )

    ax_ppl.set_title("A. Validation Perplexity vs. Active PetaFLOPs")
    ax_ppl.set_xlabel("Cumulative Active PetaFLOPs (Dense + Fast-Weight)")
    ax_ppl.set_ylabel("Validation Perplexity (lower is better)")
    if ax_ppl.get_legend_handles_labels()[0]:
        ax_ppl.legend(loc="best", frameon=False)

    ax_acc.set_title("B. Probe Accuracy vs. Active PetaFLOPs")
    ax_acc.set_xlabel("Cumulative Active PetaFLOPs (Dense + Fast-Weight)")
    ax_acc.set_ylabel("Mean Probe Accuracy (%)")
    if ax_acc.get_legend_handles_labels()[0]:
        ax_acc.legend(loc="best", frameon=False)

    fig.tight_layout()
    try:
        return _save_vector_pair(fig, out_dir, "fig1_iso_flop_pareto")
    finally:
        plt.close(fig)


def _plot_compartmentalization_divergence(
    plt: Any, runs: Sequence[LoadedLedgerRun], out_dir: Path
) -> tuple[Path, Path]:
    fig, ax_left = plt.subplots(figsize=(6.8, 4.0), dpi=150)
    ax_right = ax_left.twinx()
    ax_right.spines["top"].set_visible(False)

    for idx, run in enumerate(runs):
        c_fact = PALETTE[(2 * idx) % len(PALETTE)]
        c_algo = PALETTE[(2 * idx + 1) % len(PALETTE)]
        c_ssi = PALETTE[(2 * idx + 2) % len(PALETTE)]
        short = run.manifest.ablation_tier or run.manifest.run_id

        xs_f, d_fact = _extract_series(run, "grmc/delta_fact")
        xs_a, d_algo = _extract_series(run, "grmc/delta_algo")
        xs_s, ssi = _extract_series(run, "grmc/ssi")

        if xs_f and d_fact:
            ax_left.plot(
                [x / 1e6 for x in xs_f],
                d_fact,
                marker="o",
                markersize=3.8,
                linewidth=1.8,
                color=c_fact,
                label=f"{short}: delta_fact (no_mem - full)",
            )
        if xs_a and d_algo:
            ax_left.plot(
                [x / 1e6 for x in xs_a],
                d_algo,
                marker="^",
                markersize=3.8,
                linestyle="--",
                linewidth=1.5,
                color=c_algo,
                label=f"{short}: delta_algo (no_mem - full)",
            )
        if xs_s and ssi:
            ax_right.plot(
                [x / 1e6 for x in xs_s],
                ssi,
                linestyle="-.",
                linewidth=1.7,
                color=c_ssi,
                alpha=0.88,
                label=f"{short}: SSI (delta_fact - delta_algo)",
            )

    ax_left.axhline(0.0, color="#555555", linewidth=0.9, linestyle=":")
    ax_left.set_title("Compartmentalization Divergence & Selective Specificity Index")
    ax_left.set_xlabel("Training Tokens (Millions)")
    ax_left.set_ylabel("Memory Ablation Loss Delta (nats)")
    ax_right.set_ylabel("Selective Specificity Index (SSI, nats)")

    h1, l1 = ax_left.get_legend_handles_labels()
    h2, l2 = ax_right.get_legend_handles_labels()
    if h1 or h2:
        ax_left.legend(h1 + h2, l1 + l2, loc="best", frameon=False)

    fig.tight_layout()
    try:
        return _save_vector_pair(fig, out_dir, "fig2_compartmentalization_divergence")
    finally:
        plt.close(fig)


def _plot_surgical_amnesia(
    plt: Any, runs: Sequence[LoadedLedgerRun], out_dir: Path
) -> tuple[Path, Path]:
    # Choose the primary memory-augmented run (highest sparse_lookup_parameters, else first)
    primary = max(
        runs,
        key=lambda r: (r.manifest.iso_flops.sparse_lookup_parameters, len(r.events)),
    )
    modes = [
        ("full", "Full Model", "#0072B2"),
        ("zero_engram", "Zero Engram", "#E69F00"),
        ("no_mem", "Zero All Memory", "#D55E00"),
        ("swapped_engram", "Swapped Engram Shard", "#CC79A7"),
    ]
    fact_losses: list[float] = []
    algo_losses: list[float] = []
    active_labels: list[str] = []
    active_colors: list[str] = []

    for suffix, label, color in modes:
        fl = _latest_scalar(primary, f"grmc/loss_fact_{suffix}")
        al = _latest_scalar(primary, f"grmc/loss_algo_{suffix}")
        if fl is not None and al is not None:
            fact_losses.append(fl)
            algo_losses.append(al)
            active_labels.append(label)
            active_colors.append(color)

    fig, ax = plt.subplots(figsize=(6.8, 3.9), dpi=150)
    if active_labels:
        n_m = len(active_labels)
        width = 0.8 / max(1, n_m)
        base_positions = [0.0, 1.2]
        for idx, (lbl, col, fl, al) in enumerate(
            zip(active_labels, active_colors, fact_losses, algo_losses, strict=True)
        ):
            offset = (idx - (n_m - 1) / 2.0) * width
            bars = ax.bar(
                [base_positions[0] + offset, base_positions[1] + offset],
                [fl, al],
                width=width * 0.92,
                color=col,
                label=lbl,
                edgecolor="white",
                linewidth=0.6,
            )
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    h + 0.02 * max(1.0, h),
                    f"{h:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.5,
                )
        ax.set_xticks(base_positions)
        ax.set_xticklabels(
            ["Factual Cloze (Associative)", "Algorithmic Binding (Reasoning)"]
        )
        ax.legend(loc="best", frameon=False)
    ax.set_ylabel("Probe Cross-Entropy Loss (nats)")
    ax.set_title(f"Surgical Amnesia & Zero-Shot Shard Swap — {_run_label(primary)}")
    fig.tight_layout()
    try:
        return _save_vector_pair(fig, out_dir, "fig3_surgical_amnesia_swap")
    finally:
        plt.close(fig)


def _plot_gradient_and_rankme(
    plt: Any, runs: Sequence[LoadedLedgerRun], out_dir: Path
) -> tuple[Path, Path]:
    fig, (ax_eta, ax_rank) = plt.subplots(1, 2, figsize=(9.6, 3.8), dpi=150)

    for idx, run in enumerate(runs):
        color = PALETTE[idx % len(PALETTE)]
        short = run.manifest.ablation_tier or run.manifest.run_id

        xs_e, ys_eta = _extract_series(run, "grmc/eta_head")
        xs_b, ys_byp = _extract_series(run, "grmc/eta_bypass")
        if xs_e and ys_eta:
            ax_eta.plot(
                [x / 1e6 for x in xs_e],
                ys_eta,
                marker="o",
                markersize=3.8,
                linewidth=1.6,
                color=color,
                label=f"{short}: LM head (eta_head)",
            )
        if xs_b and ys_byp:
            ax_eta.plot(
                [x / 1e6 for x in xs_b],
                ys_byp,
                marker="d",
                markersize=3.8,
                linestyle="--",
                linewidth=1.5,
                color=color,
                alpha=0.8,
                label=f"{short}: Bypass / JEPA / MTP",
            )

        xs_w, ys_wr = _extract_series(run, "grmc/erank_working_ratio")
        xs_m, ys_mr = _extract_series(run, "grmc/erank_memory_ratio")
        if xs_w and ys_wr:
            ax_rank.plot(
                [x / 1e6 for x in xs_w],
                [v * 100.0 for v in ys_wr],
                marker="o",
                markersize=3.8,
                linewidth=1.6,
                color=color,
                label=f"{short}: working_bus",
            )
        if xs_m and ys_mr:
            ax_rank.plot(
                [x / 1e6 for x in xs_m],
                [v * 100.0 for v in ys_mr],
                marker="s",
                markersize=3.5,
                linestyle="--",
                linewidth=1.4,
                color=color,
                alpha=0.75,
                label=f"{short}: memory_bus",
            )

    ax_eta.set_title("A. LM Head vs. Bypass Gradient Survival")
    ax_eta.set_xlabel("Training Tokens (Millions)")
    ax_eta.set_ylabel("Gradient Survival Ratio (eta)")
    if ax_eta.get_legend_handles_labels()[0]:
        ax_eta.legend(loc="best", frameon=False)

    ax_rank.axhline(
        20.0,
        color="#CF222E",
        linestyle=":",
        linewidth=1.3,
        label="20% max-rank collapse threshold",
    )
    ax_rank.set_title("B. RankMe Effective Rank (% of min(D, N))")
    ax_rank.set_xlabel("Training Tokens (Millions)")
    ax_rank.set_ylabel("Effective Rank / min(D, N) (%)")
    if ax_rank.get_legend_handles_labels()[0]:
        ax_rank.legend(loc="best", frameon=False)

    fig.tight_layout()
    try:
        return _save_vector_pair(fig, out_dir, "fig4_gradient_survival_rankme")
    finally:
        plt.close(fig)


def _tex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def render_summary_tables(
    runs: Sequence[LoadedLedgerRun], out_dir: Path
) -> tuple[Path, Path]:
    """Write Markdown and booktabs LaTeX summary tables across experiment runs."""
    advise = advise_experiment(runs, min_tokens=0, max_tokens=10**15)
    verdict_by_id = {r.run_id: r.verdict for r in advise.runs}

    md_lines = [
        f"# Experiment Summary — `{runs[0].manifest.experiment_id}`",
        "",
        "| Run | Tier | Active Params | Sparse Params | Train FLOPs/tok | Lookup B/tok | Val PPL | SSI | erank_work/D | eta_head | tok/s | Verdict |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    tex_lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\small",
        "\\begin{tabular}{llrrrrrrrrrl}",
        "\\toprule",
        "Run & Tier & Active (M) & Sparse (M) & GFLOPs/tok & Lookup B & Val PPL & SSI & erank/$D$ & $\\eta_{\\text{head}}$ & tok/s & Verdict \\\\",
        "\\midrule",
    ]

    for run in runs:
        mf = run.manifest
        iso = mf.iso_flops
        ppl = _latest_scalar(run, "validation/perplexity")
        if ppl is None:
            vloss = _latest_scalar(run, "validation/loss")
            ppl = math.exp(min(vloss, 20.0)) if vloss is not None else None
        ssi = _latest_scalar(run, "grmc/ssi")
        er_ratio = _latest_scalar(run, "grmc/erank_working_ratio")
        eta = _latest_scalar(run, "grmc/eta_head")
        tps = mf.sustained_tokens_per_sec or _latest_scalar(
            run, "performance/tokens_per_second"
        )
        verdict = verdict_by_id.get(mf.run_id, "CONTINUE")

        tier = mf.ablation_tier or "default"
        act_m = iso.active_parameters_per_token / 1e6
        sp_m = iso.sparse_lookup_parameters / 1e6
        gflops = iso.training_active_flops_per_token / 1e9
        lookup_b = iso.sparse_lookup_bytes_per_token

        ppl_s = f"{ppl:.2f}" if ppl is not None else "—"
        ssi_s = f"{ssi:+.3f}" if ssi is not None else "—"
        er_s = f"{er_ratio * 100.0:.1f}%" if er_ratio is not None else "—"
        eta_s = f"{eta:.3f}" if eta is not None else "—"
        tps_s = f"{tps:,.0f}" if tps is not None else "—"

        md_lines.append(
            f"| `{mf.run_id}` | {tier} | {act_m:,.2f}M | {sp_m:,.2f}M | "
            f"{gflops:,.3f}G | {lookup_b:,} | {ppl_s} | {ssi_s} | {er_s} | "
            f"{eta_s} | {tps_s} | `{verdict}` |"
        )
        tex_er = f"{er_ratio * 100.0:.1f}\\%" if er_ratio is not None else "--"
        tex_lines.append(
            f"{_tex_escape(mf.run_id)} & {_tex_escape(tier)} & "
            f"{act_m:.2f} & {sp_m:.2f} & {gflops:.3f} & {lookup_b} & "
            f"{ppl_s if ppl is not None else '--'} & "
            f"{ssi_s if ssi is not None else '--'} & {tex_er} & "
            f"{eta_s if eta is not None else '--'} & "
            f"{tps_s if tps is not None else '--'} & {_tex_escape(verdict)} \\\\"
        )

    tex_lines.extend(
        [
            "\\bottomrule",
            "\\end{tabular}",
            f"\\caption{{GRMC \\& Fast-Weight Iso-FLOP Summary ({_tex_escape(runs[0].manifest.experiment_id)}).}}",
            "\\end{table}",
        ]
    )

    md_path = out_dir / "summary_table.md"
    tex_path = out_dir / "summary_table.tex"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    tex_path.write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    return md_path, tex_path


def generate_paper_artifacts(
    runs: Sequence[LoadedLedgerRun], output_dir: Path
) -> dict[str, list[str]]:
    """Render all 4 vector PDF/SVG figures and Markdown/LaTeX summary tables."""
    if not runs:
        raise ValueError("generate_paper_artifacts requires at least one run")
    try:
        import matplotlib

        matplotlib.use("Agg", force=True)
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "klab grmc plots requires matplotlib; install with `uv sync --locked --extra plots`"
        ) from exc

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    figures: list[str] = []
    with plt.rc_context(_RC_STYLE):
        for builder in (
            _plot_iso_flop_pareto,
            _plot_compartmentalization_divergence,
            _plot_surgical_amnesia,
            _plot_gradient_and_rankme,
        ):
            pdf_p, svg_p = builder(plt, runs, out)
            figures.extend([str(pdf_p), str(svg_p)])

    md_p, tex_p = render_summary_tables(runs, out)
    return {
        "figures": figures,
        "tables": [str(md_p), str(tex_p)],
    }


def build_plots_argparser(
    parser: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    p = parser or argparse.ArgumentParser(
        prog="klab grmc plots",
        description="Render vector PDF/SVG paper figures and Markdown/LaTeX tables.",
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
        "--output",
        type=Path,
        required=True,
        help="Destination directory for PDF/SVG figures and summary tables.",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit generated file paths as JSON.",
    )
    return p


def run_plots_cli(args: argparse.Namespace) -> int:
    runs = load_experiment_runs(args.exp, ledger_root=args.ledger_root)
    artifacts = generate_paper_artifacts(runs, Path(args.output))
    if args.json:
        print(json.dumps({"status": "ok", **artifacts}, indent=2, sort_keys=True))
    else:
        for path in artifacts["figures"] + artifacts["tables"]:
            print(path)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_plots_argparser()
    parsed = parser.parse_args(argv)
    try:
        return run_plots_cli(parsed)
    except (OSError, ValueError, TypeError) as error:
        if parsed.json:
            print(json.dumps({"status": "error", "error": str(error)}))
        else:
            print(f"klab grmc plots: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
