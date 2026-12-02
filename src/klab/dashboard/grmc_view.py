"""The Compartmentalization (GRMC & Fast-Weight) tab in ``klab dashboard``.

Visualizes Iso-FLOP compute partitioning, Selective Specificity Index (SSI),
Surgical Amnesia / Zero-Shot Shard Swap ablations, ``working_bus`` vs
``memory_bus`` RankMe trajectories, ``eta_head`` gradient survival, and PKM
operator health using Lab's WCAG AA colorblind-safe palette.
"""

from __future__ import annotations

import html
import math
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from klab.config.models import RunConfig
from klab.dashboard import ui
from klab.dashboard.inspection import latest_metrics
from klab.dashboard.queries import DashboardSnapshot, RunRecord
from klab.grmc.iso_flops import compute_iso_flop_profile

GRMC_HELP = (Path(__file__).parent / "help" / "compartmentalization.md").read_text(
    encoding="utf-8"
)

PRIMER = """
**Gradient-Routed Memory Compartmentalization (GRMC)** tracks whether a hybrid
architecture separates *reasoning* from *memorization* at matched active FLOPs:

- **Compartmentalization Delta & SSI (`delta_fact - delta_algo`):** Every
  `probe_interval` steps, Lab scores deterministic algorithmic variable-tracking
  prompts and rare factual cloze prompts under four forward modes (`full`,
  `zero_engram`, `zero_all_memory`, and `swapped_engram_shard`). Rising
  `delta_fact` with near-zero `delta_algo` yields a positive **Selective
  Specificity Index (`SSI > 0`)**: facts live in replaceable memory while
  algorithmic circuits stay in the dense trunk.
- **Subspace RankMe (`working_bus` vs `memory_bus`):** Measures singular-value
  Shannon entropy effective rank separately on the dense trunk stream and the
  sparse memory stream. A drop below **20% of width `D`** warns of silent
  representation collapse.
- **Head Gradient Survival (`eta_head`) & Operator Health:** Measures how much
  logit-gradient norm survives the `V -> D` vocabulary bottleneck alongside PKM
  Top-1% concentration, 5k-step dead slots, fast-weight operator norm ratio, and
  `trunk` vs `PKM` Gradient Signal-to-Noise Ratio (`GSNR`).
"""

OPT_IN_SNIPPET = """```yaml
evaluation:
  grmc:
    enabled: true
    probe_interval: 500
    seq_len: 512
logging:
  paper_ledger:
    enabled: true
    experiment_id: darkmatter-grmc
```"""


def _finite(value: object) -> float | None:
    return (
        float(value)
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
        else None
    )


def _run_series(
    view: DashboardSnapshot, run_id: str
) -> dict[str, list[tuple[int, int, float]]]:
    """Return ``metric_name -> [(step, tokens_seen, value), ...]`` sorted by step."""
    out: dict[str, list[tuple[int, int, float]]] = {}
    for row in view.metrics:
        if row.get("run_id") != run_id:
            continue
        name = str(row.get("name", ""))
        val = _finite(row.get("value"))
        if val is None:
            continue
        step = int(row.get("step") or 0)
        toks = int(row.get("tokens_seen") or 0)
        out.setdefault(name, []).append((step, toks, val))
    for pts in out.values():
        pts.sort(key=lambda item: item[0])
    return out


def _latest(
    series: dict[str, list[tuple[int, int, float]]], key: str
) -> tuple[int, int, float] | None:
    pts = series.get(key)
    return pts[-1] if pts else None


def _iso_flops_dict(record: RunRecord | None) -> dict[str, Any] | None:
    if record is None:
        return None
    saved = record.metadata.get("iso_flops")
    if isinstance(saved, dict) and "training_active_flops_per_token" in saved:
        return saved
    try:
        cfg = RunConfig.model_validate(record.config)
        return compute_iso_flop_profile(cfg).model_dump(mode="json")
    except Exception:  # noqa: BLE001 - partial/synthetic test fixtures
        return None


def _render_verdict_banner(
    run_id: str,
    series: dict[str, list[tuple[int, int, float]]],
    hidden_dim: int | None,
    *,
    factual_attested: bool = False,
) -> None:
    ssi_pt = _latest(series, "grmc/ssi")
    erank_pt = _latest(series, "grmc/erank_working_ratio")
    if ssi_pt is None and erank_pt is None:
        return

    issues: list[str] = []
    if factual_attested and ssi_pt is not None and ssi_pt[2] <= 0.0:
        issues.append(
            f"SSI = {ssi_pt[2]:+.4f} nats (<= 0: factual reliance does not yet exceed algorithmic leakage)"
        )
    if erank_pt is not None and erank_pt[2] < 0.20:
        issues.append(
            f"working_bus effective rank = {erank_pt[2]:.1%} (< 20% of min(D={hidden_dim or '?'}, N_tokens))"
        )

    step = (ssi_pt or erank_pt)[0]  # type: ignore[index]
    tokens = (ssi_pt or erank_pt)[1]  # type: ignore[index]
    if issues:
        level = "warn" if tokens < 150_000_000 else "fail"
        title = (
            "Early-screening watch"
            if level == "warn"
            else "Successive Halving / Early-Stop Alert"
        )
        detail = (
            " · ".join(issues) + f" (at step {step:,}, {ui.compact(tokens)} tokens)."
        )
    else:
        level = "pass"
        title = "Compartmentalizing cleanly"
        parts = []
        if ssi_pt is not None:
            suffix = "" if factual_attested else " (unattested corpus)"
            parts.append(f"SSI {ssi_pt[2]:+.4f} nats{suffix}")
        if erank_pt is not None:
            parts.append(f"working_bus rank {erank_pt[2]:.1%} of min(D, N)")
        detail = " · ".join(parts) + f" at step {step:,} ({ui.compact(tokens)} tokens)."

    color = ui.STATUS_COLOR[level]
    icon = ui.STATUS_ICON[level]
    st.markdown(
        f"<div class='pb-banner' style='background:{color}'>"
        f"<h3>{icon} {html.escape(run_id)}: {html.escape(title)}</h3>"
        f"<div>{html.escape(detail)}</div>"
        f"</div>",
        unsafe_allow_html=True,
    )


def _iso_flop_tiles(iso: dict[str, Any]) -> str:
    act_p = int(iso.get("active_parameters_per_token", 0))
    sp_p = int(iso.get("sparse_lookup_parameters", 0))
    tr_trunk = int(iso.get("training_dense_trunk_flops_per_token", 0))
    tr_fast = int(iso.get("training_fast_weight_flops_per_token", 0))
    tr_total = int(iso.get("training_active_flops_per_token", 0))
    lookup_b = int(iso.get("sparse_lookup_bytes_per_token", 0))
    pkm_rows = int(iso.get("pkm_lookup_rows_per_token", 0))
    eng_rows = int(iso.get("engram_lookup_rows_per_token", 0))

    fast_share = (tr_fast / tr_total * 100.0) if tr_total > 0 else 0.0
    return ui.tiles(
        [
            (
                "Active params / token",
                ui.compact(act_p),
                "Dense trunk + active routers/gates/adapters participating in each token's matrix math.",
            ),
            (
                "Sparse lookup params",
                ui.compact(sp_p),
                "Total parameters stored in O(1)-addressed PKM value pools and Engram n-gram tables.",
            ),
            (
                "Dense trunk FLOPs / tok",
                f"{tr_trunk / 1e9:.2f} GFLOPs",
                "Forward + backward arithmetic FLOPs per token in embeddings, attention, SwiGLU, and head.",
            ),
            (
                "Fast-weight FLOPs / tok",
                f"{tr_fast / 1e9:.3f} GFLOPs",
                f"PKM query, rank-r Tucker core, gates, and Engram projections ({fast_share:.1f}% of active FLOPs).",
            ),
            (
                "O(1) table reads / tok",
                f"{lookup_b:,} B",
                f"{pkm_rows} PKM rows + {eng_rows} Engram rows fetched per token (bandwidth, not matrix FLOPs).",
            ),
        ],
        minimum=210,
    )


def _pareto_figure(
    view: DashboardSnapshot,
    selected_ids: list[str],
    by_id: dict[str, RunRecord],
) -> go.Figure | None:
    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Validation Perplexity vs. Active PetaFLOPs",
            "Mean Probe Accuracy vs. Active PetaFLOPs",
        ),
        horizontal_spacing=0.10,
    )
    palette = list(ui.SERIES.values())
    has_traces = False

    for idx, run_id in enumerate(selected_ids):
        record = by_id.get(run_id)
        iso = _iso_flops_dict(record)
        if iso is None:
            continue
        flops_per_tok = float(iso.get("training_active_flops_per_token", 0))
        if flops_per_tok <= 0:
            continue
        series = _run_series(view, run_id)
        color = palette[idx % len(palette)]

        ppl_pts = series.get("validation/perplexity")
        if not ppl_pts and "validation/loss" in series:
            ppl_pts = [
                (s, t, math.exp(min(v, 20.0))) for s, t, v in series["validation/loss"]
            ]
        if ppl_pts:
            has_traces = True
            fig.add_trace(
                go.Scatter(
                    x=[(t * flops_per_tok) / 1e15 for _, t, _ in ppl_pts],
                    y=[v for _, _, v in ppl_pts],
                    name=run_id,
                    legendgroup=run_id,
                    mode="lines+markers",
                    line={"color": color, "width": 2.0},
                    hovertemplate=(
                        f"<b>{html.escape(run_id)}</b><br>"
                        "Active PetaFLOPs: %{x:.4f}<br>Val PPL: %{y:.2f}<extra></extra>"
                    ),
                ),
                row=1,
                col=1,
            )

        acc_f = series.get("grmc/acc_fact_full", [])
        acc_a_by_step = {s: v for s, _, v in series.get("grmc/acc_algo_full", [])}
        if acc_f:
            has_traces = True
            fig.add_trace(
                go.Scatter(
                    x=[(t * flops_per_tok) / 1e15 for _, t, _ in acc_f],
                    y=[
                        0.5 * (vf + acc_a_by_step.get(s, vf)) * 100.0
                        for s, _, vf in acc_f
                    ],
                    name=run_id,
                    legendgroup=run_id,
                    showlegend=not bool(ppl_pts),
                    mode="lines+markers",
                    line={"color": color, "width": 2.0, "dash": "solid"},
                    hovertemplate=(
                        f"<b>{html.escape(run_id)}</b><br>"
                        "Active PetaFLOPs: %{x:.4f}<br>Mean Probe Acc: %{y:.1f}%<extra></extra>"
                    ),
                ),
                row=1,
                col=2,
            )

    if not has_traces:
        return None
    fig.update_xaxes(title_text="Cumulative Active PetaFLOPs", row=1, col=1)
    fig.update_xaxes(title_text="Cumulative Active PetaFLOPs", row=1, col=2)
    fig.update_yaxes(title_text="Validation Perplexity", row=1, col=1)
    fig.update_yaxes(title_text="Probe Accuracy (%)", row=1, col=2)
    return ui.figure_layout(fig, height=360)


def _run_diagnostics_figure(
    series: dict[str, list[tuple[int, int, float]]],
) -> go.Figure:
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=(
            "1. Compartmentalization Divergence & SSI",
            "2. Surgical Amnesia & Shard Swap (Latest Loss)",
            "3. RankMe Effective Rank (% of Width D)",
            "4. LM Head Gradient Survival & Operator Health",
        ),
        horizontal_spacing=0.10,
        vertical_spacing=0.18,
    )

    # Panel 1: delta_fact, delta_algo, SSI
    for key, label, color, dash in (
        (
            "grmc/delta_fact",
            "delta_fact (no_mem - full)",
            ui.SERIES["candidate"],
            "solid",
        ),
        ("grmc/delta_algo", "delta_algo (no_mem - full)", ui.SERIES["control"], "dash"),
        ("grmc/ssi", "SSI (delta_fact - delta_algo)", ui.SERIES["accent"], "dot"),
    ):
        pts = series.get(key, [])
        if pts:
            fig.add_trace(
                go.Scatter(
                    x=[t for _, t, _ in pts],
                    y=[v for _, _, v in pts],
                    name=label,
                    mode="lines+markers",
                    line={"color": color, "width": 2.0, "dash": dash},
                ),
                row=1,
                col=1,
            )
    fig.add_hline(y=0.0, line_dash="dot", line_color="#6e7781", row=1, col=1)

    # Panel 2: Surgical Amnesia grouped bars
    bar_modes = (
        ("full", "Full", ui.SERIES["candidate"]),
        ("zero_engram", "Zero Engram", ui.SERIES["control"]),
        ("no_mem", "Zero All Mem", "#cf222e"),
        ("swapped_engram", "Swapped Shard", ui.SERIES["reference"]),
    )
    for suffix, label, color in bar_modes:
        fl = _latest(series, f"grmc/loss_fact_{suffix}")
        al = _latest(series, f"grmc/loss_algo_{suffix}")
        if fl is not None and al is not None:
            fig.add_trace(
                go.Bar(
                    x=["Factual Cloze", "Algorithmic Binding"],
                    y=[fl[2], al[2]],
                    name=label,
                    marker_color=color,
                ),
                row=1,
                col=2,
            )

    # Panel 3: RankMe working_bus vs memory_bus (% of D)
    for key, label, color, dash in (
        (
            "grmc/erank_working_ratio",
            "working_bus erank / D",
            ui.SERIES["candidate"],
            "solid",
        ),
        (
            "grmc/erank_memory_ratio",
            "memory_bus erank / D",
            ui.SERIES["reference"],
            "dash",
        ),
    ):
        pts = series.get(key, [])
        if pts:
            fig.add_trace(
                go.Scatter(
                    x=[t for _, t, _ in pts],
                    y=[v * 100.0 for _, _, v in pts],
                    name=label,
                    mode="lines+markers",
                    line={"color": color, "width": 2.0, "dash": dash},
                ),
                row=2,
                col=1,
            )
    fig.add_hline(
        y=20.0,
        line_dash="dot",
        line_color="#cf222e",
        annotation_text="20% collapse floor",
        row=2,
        col=1,
    )

    # Panel 4: eta_head, eta_bypass, fast_weight_norm_ratio
    for key, label, color, dash in (
        (
            "grmc/eta_head",
            "eta_head (LM head survival)",
            ui.SERIES["candidate"],
            "solid",
        ),
        ("grmc/eta_bypass", "eta_bypass (MTP/JEPA)", ui.SERIES["accent"], "dash"),
        (
            "grmc/fast_weight_norm_ratio",
            "||delta_W(h)|| / ||W_trunk(h)||",
            ui.SERIES["control"],
            "dot",
        ),
    ):
        pts = series.get(key, [])
        if pts:
            fig.add_trace(
                go.Scatter(
                    x=[t for _, t, _ in pts],
                    y=[v for _, _, v in pts],
                    name=label,
                    mode="lines+markers",
                    line={"color": color, "width": 1.8, "dash": dash},
                ),
                row=2,
                col=2,
            )

    fig.update_layout(barmode="group")
    fig.update_xaxes(title_text="Tokens seen", row=1, col=1)
    fig.update_xaxes(title_text="Tokens seen", row=2, col=1)
    fig.update_xaxes(title_text="Tokens seen", row=2, col=2)
    fig.update_yaxes(title_text="Loss delta (nats)", row=1, col=1)
    fig.update_yaxes(title_text="Cross-entropy (nats)", row=1, col=2)
    fig.update_yaxes(title_text="Effective rank (% of D)", row=2, col=1)
    fig.update_yaxes(title_text="Ratio", row=2, col=2)
    return ui.figure_layout(fig, height=680)


def _health_tiles(series: dict[str, list[tuple[int, int, float]]]) -> str:
    def fmt(key: str, spec: str) -> str:
        pt = _latest(series, key)
        return "Unavailable" if pt is None else format(pt[2], spec)

    return ui.tiles(
        [
            (
                "SSI",
                fmt("grmc/ssi", "+.4f"),
                "Selective Specificity Index (delta_fact - delta_algo). Positive means facts localize in sparse memory.",
            ),
            (
                "Working erank / D",
                fmt("grmc/erank_working_ratio", ".1%"),
                "Dense working_bus effective rank as a share of hidden width D (< 20% warns of collapse).",
            ),
            (
                "Memory erank / D",
                fmt("grmc/erank_memory_ratio", ".1%"),
                "Sparse memory_bus effective rank as a share of hidden width D.",
            ),
            (
                "LM head survival (eta)",
                fmt("grmc/eta_head", ".3f"),
                "Frobenius share of logit-gradient norm transmitted through W_head^T.",
            ),
            (
                "PKM Top-1% share",
                fmt("grmc/pkm_top1pct_concentration", ".1%"),
                "Share of rolling PKM slot lookups absorbed by the hottest 1% of slots.",
            ),
            (
                "PKM 5k dead slots",
                fmt("grmc/pkm_dead_slot_fraction", ".1%"),
                "Fraction of PKM slots untouched over the rolling 5,000-step window.",
            ),
            (
                "PKM abstain rate",
                fmt("grmc/pkm_abstain_rate", ".1%"),
                "Fraction of PKM gate activations inside the near-zero abstain band.",
            ),
            (
                "Operator norm ratio",
                fmt("grmc/fast_weight_norm_ratio", ".3f"),
                "Fast-weight push ||delta_W(h)||_2 divided by SwiGLU trunk ||W_trunk(h)||_2.",
            ),
            (
                "GSNR (trunk / PKM)",
                f"{fmt('grmc/gsnr_trunk', '.3f')} / {fmt('grmc/gsnr_pkm', '.3f')}",
                "Stratified micro-slice Gradient Signal-to-Noise Ratio for trunk vs PKM parameters.",
            ),
        ],
        minimum=205,
    )


def grmc_page(
    view: DashboardSnapshot, selected_ids: list[str], records: list[RunRecord]
) -> None:
    """Render the Compartmentalization & Iso-FLOP telemetry view."""
    st.header("Compartmentalization & Iso-FLOP telemetry")
    ui.explainer("How GRMC & Fast-Weight telemetry works", PRIMER)
    if not selected_ids:
        st.info(
            "Select one or more runs in the sidebar to inspect compartmentalization and Iso-FLOP accounting."
        )
        return

    by_id = {r.run_id: r for r in records}
    pareto_fig = _pareto_figure(view, selected_ids, by_id)
    if pareto_fig is not None:
        st.subheader("Iso-FLOP Pareto comparison")
        st.plotly_chart(pareto_fig, width="stretch", key="grmc-pareto-frontier")
        st.caption(
            "X-axis counts only active dense + fast-weight arithmetic PetaFLOPs; "
            "O(1) host/VRAM/NVMe table row fetches are accounted separately as lookup bandwidth."
        )

    for run_id in selected_ids:
        record = by_id.get(run_id)
        iso = _iso_flops_dict(record)
        series = _run_series(view, run_id)
        has_grmc = any(k.startswith("grmc/") for k in series)
        hidden_dim = (
            int(record.config["model"]["hidden_dim"])
            if record
            and isinstance(record.config.get("model"), dict)
            and isinstance(record.config["model"].get("hidden_dim"), int)
            else None
        )

        eval_cfg = (
            record.config.get("evaluation")
            if record and isinstance(record.config.get("evaluation"), dict)
            else {}
        )
        grmc_cfg = (
            eval_cfg.get("grmc")
            if isinstance(eval_cfg, dict) and isinstance(eval_cfg.get("grmc"), dict)
            else {}
        )
        factual_attested = bool(grmc_cfg.get("factual_probe_in_corpus"))

        with st.container(border=True):
            st.subheader(run_id)
            _render_verdict_banner(
                run_id, series, hidden_dim, factual_attested=factual_attested
            )
            if iso is not None:
                st.markdown("##### Iso-FLOP & Sparse-Lookup Partition")
                st.markdown(
                    _iso_flop_tiles(iso) + "<div style='height:10px'></div>",
                    unsafe_allow_html=True,
                )

            if not has_grmc:
                st.info(
                    "No periodic `grmc/*` compartmentalization probes were recorded for this run. "
                    "Enable opt-in probes in your run config to populate live SSI, RankMe, `eta_head`, and PKM operator curves:"
                )
                st.markdown(OPT_IN_SNIPPET)
                continue

            st.markdown("##### Latest Compartmentalization & Operator Readings")
            st.markdown(
                _health_tiles(series) + "<div style='height:12px'></div>",
                unsafe_allow_html=True,
            )
            st.markdown("##### Trajectories & Surgical Memory Interventions")
            st.plotly_chart(
                _run_diagnostics_figure(series),
                width="stretch",
                key=f"grmc-diagnostics-{run_id}",
            )

            ledger_cfg = (
                record.config.get("logging", {}).get("paper_ledger")
                if record and isinstance(record.config.get("logging"), dict)
                else None
            )
            exp_id = (
                ledger_cfg.get("experiment_id", "<experiment_id>")
                if isinstance(ledger_cfg, dict)
                else "<experiment_id>"
            )
            st.caption(
                f"CLI advisor & vector PDF/SVG export: "
                f"`klab grmc advise --exp {exp_id}` · "
                f"`klab grmc plots --exp {exp_id} --output figures/`"
            )

    rows = [
        row
        for row in latest_metrics(view, selected_ids)
        if str(row.get("metric", "")).startswith("grmc/")
    ]
    if rows:
        with st.expander("Every recorded GRMC metric and step delta"):
            st.dataframe(rows, hide_index=True, width="stretch")
            st.markdown(GRMC_HELP)
