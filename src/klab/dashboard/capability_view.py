"""Read checkpoint capability observations from the ordinary evaluation store."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import plotly.express as px
import streamlit as st

from klab.evaluation.capabilities import (
    CAPABILITY_REGISTRY_VERSION,
    is_weights_only_answer,
)


def _observations(root: Path, run_ids: list[str]) -> list[dict]:
    rows = []
    for run_id in run_ids:
        evaluations = (root / run_id / "evaluations").resolve()
        if not evaluations.is_relative_to(root.resolve()):
            continue
        for path in sorted(evaluations.glob("answers-*.json")):
            if path.is_symlink():
                continue
            try:
                with path.open("rb") as stream:
                    data = stream.read(32 * 1024**2 + 1)
                if len(data) > 32 * 1024**2:
                    raise ValueError("evaluation artifact exceeds dashboard limit")
                if path.stem != f"answers-{hashlib.sha256(data).hexdigest()}":
                    raise ValueError("evaluation artifact digest mismatch")
                result = json.loads(data)
                identity, panel = result["identity"], result["answers"]
                if (
                    identity["run_id"] != run_id
                    or panel.get("capability_registry_version")
                    != CAPABILITY_REGISTRY_VERSION
                    or panel.get("split") != "development"
                    or not is_weights_only_answer(panel)
                ):
                    continue
                artifact_rows = [
                    {
                        "run": run_id,
                        "step": identity["step"],
                        "training tokens": identity["tokens_seen"],
                        "checkpoint": identity["checkpoint_sha256"],
                        "panel": panel["name"],
                        "panel digest": panel["sha256"],
                        "capability": capability,
                        "Engram": panel["lexical_engram"],
                        "accuracy": score["accuracy"],
                        "items": score["items"],
                        "correct": score["correct"],
                        "95% item interval low": score["item_wilson_95"][0],
                        "95% item interval high": score["item_wilson_95"][1],
                    }
                    for capability, score in panel["capabilities"].items()
                ]
            except OSError, ValueError, TypeError, KeyError, AttributeError, IndexError:
                st.warning(
                    f"Could not read capability evidence for {run_id}: {path.name}"
                )
                continue
            rows.extend(artifact_rows)
    return rows


def render_capabilities(root: Path, run_ids: list[str]) -> None:
    st.subheader("Checkpoint capabilities")
    rows = _observations(root, run_ids)
    if not rows:
        st.info(
            "No weights-only development capability observations for the selected runs."
        )
        return
    panels = {row["panel digest"]: row["panel"] for row in rows}
    chosen = st.selectbox(
        "Development panel",
        sorted(panels),
        format_func=lambda digest: f"{panels[digest]} · {digest[:12]}",
    )
    points = sorted(
        (row for row in rows if row["panel digest"] == chosen),
        key=lambda row: (row["run"], row["training tokens"], row["step"]),
    )
    capabilities = sorted({row["capability"] for row in points})
    capability = st.selectbox("Capability", capabilities)
    series = [row for row in points if row["capability"] == capability]
    figure = px.line(
        series,
        x="training tokens",
        y="accuracy",
        color="run",
        line_dash="Engram",
        markers=True,
        hover_data=["step", "items", "checkpoint"],
    )
    figure.update_yaxes(range=[0, 1], tickformat=".0%")
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "Intervals describe variation across items in this panel. Use paired seeds to estimate training variation."
    )
    st.dataframe(points, hide_index=True, width="stretch")
    missing = sorted(set(run_ids) - {row["run"] for row in points})
    if missing:
        st.info(f"No observations for this panel in {', '.join(missing)}.")
