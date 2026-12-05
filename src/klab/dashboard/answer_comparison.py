"""View the same verified evidence projection as the answer-pairs CLI."""

from __future__ import annotations

import json
from pathlib import Path

import plotly.graph_objects as go
import streamlit as st

from klab.evaluation.checkpoint_pairs import compare_answers


def answer_comparison_page(root: Path, sources: list[tuple[Path, Path]]) -> None:
    st.header("Capability answer comparison")
    declaration, panel = st.selectbox(
        "Pinned comparison",
        sources,
        format_func=lambda source: f"{source[0].name} / {source[1].name}",
    )
    st.caption(
        "Verification reads the selected checkpoint bytes. It does not run evaluation or load a model."
    )
    if not st.button("Verify and compare", key="verify-answer-comparison"):
        return
    try:
        report = compare_answers(declaration, panel, root)
    except (OSError, ValueError, TypeError) as error:
        st.error(f"Cannot verify the comparison: {error}")
        return
    summary = report["summary"]
    labels = [name.removeprefix("capability:") for name in summary]
    values = [row["candidate_minus_baseline"] for row in summary.values()]
    errors = [
        (
            max(0.0, row["item_bootstrap_95"][1] - value),
            max(0.0, value - row["item_bootstrap_95"][0]),
        )
        for value, row in zip(values, summary.values(), strict=True)
    ]
    figure = go.Figure(
        go.Scatter(
            x=values,
            y=labels,
            mode="markers",
            error_x={
                "type": "data",
                "array": [high for high, _ in errors],
                "arrayminus": [low for _, low in errors],
                "symmetric": False,
            },
        )
    )
    figure.add_vline(
        x=summary["overall"]["minimum_delta"], line_dash="dash", line_color="gray"
    )
    figure.update_layout(xaxis_title="Candidate minus baseline accuracy")
    st.plotly_chart(figure, width="stretch")
    st.caption(report["uncertainty_scope"])
    st.dataframe(report["pair_deltas_by_seed"], hide_index=True)
    st.dataframe(
        [
            {
                key: row[key]
                for key in (
                    "arm",
                    "seed",
                    "run_id",
                    "correct",
                    "items",
                    "lexical_engram",
                    "supervised_targets",
                )
            }
            for row in report["rows"]
        ],
        hide_index=True,
    )
    st.download_button(
        "Download verified JSON",
        data=json.dumps(report, sort_keys=True, indent=2),
        file_name="paired-capability-answers.json",
        mime="application/json",
    )
