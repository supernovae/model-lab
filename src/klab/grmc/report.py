"""Evidence-backed, model-agnostic publication drafts from Lab declarations and ledgers."""

from __future__ import annotations

import argparse
import hashlib
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from klab.canonical import canonical_digest, canonical_json
from klab.config.loading import load_config
from klab.grmc.iso_flops import compute_iso_flop_profile
from klab.grmc.ledger import LoadedLedgerRun, load_experiment_runs
from klab.training.manifest import architecture_sha256, config_sha256
from klab.workdir import resolve_work_dir

_DEFAULT_METRICS = (
    "validation/loss",
    "validation/perplexity",
    "performance/tokens_per_second",
)


def add_commands(subparsers: Any) -> None:
    """Register publication drafts independently of GRMC-specific chart commands."""
    paper = subparsers.add_parser(
        "paper", help="Export an evidence-backed publication draft"
    )
    kinds = paper.add_subparsers(dest="paper_kind", required=True)
    model = kinds.add_parser(
        "model", help="Model technical report from a validated definition"
    )
    model.add_argument("config", type=Path)
    research = kinds.add_parser(
        "research", help="Research report from an experiment ledger"
    )
    for parser in (model, research):
        parser.add_argument(
            "--exp",
            required=parser is research,
            help="Ledger experiment ID or directory",
        )
        parser.add_argument("--ledger-root", type=Path)
        parser.add_argument(
            "--run", action="append", help="Select a ledger run ID (repeatable)"
        )
        parser.add_argument(
            "--metric", action="append", help="Ledger metric to plot (repeatable)"
        )
        parser.add_argument("--title", help="Draft title")
        parser.add_argument(
            "--output", type=Path, required=True, help="New or empty output directory"
        )
        parser.set_defaults(handler=run_report_cli)


def definition_evidence(path: Path) -> dict[str, Any]:
    """Collect only publishable structured fields; never export the raw config."""
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    config = load_config(path, expected_sha256=digest)
    resolved = config.model_dump(mode="json")
    model = config.model
    layers: list[dict[str, Any]] = []
    for i, (layer, attention) in enumerate(config.layer_specs, start=1):
        layers.append(
            {
                "block": i,
                "attention": attention.kind,
                "heads": layer.num_heads,
                "kv_heads": layer.num_kv_heads or layer.num_heads,
                "attention_implementation": attention.implementation,
                "ffn": layer.ffn,
                "ffn_width": layer.ffn_dim,
                "passes": layer.trunk_loop.num_loops if layer.trunk_loop else 1,
            }
        )
    return {
        "name": config.name,
        "yaml_sha256": digest,
        "config_sha256": config_sha256(resolved),
        "architecture_sha256": architecture_sha256(resolved),
        "architecture": {
            "hidden_width": model.hidden_dim,
            "vocabulary": model.vocab_size,
            "configured_context_limit": model.max_seq_len,
            "tied_embeddings": model.tie_embeddings,
            "memory": model.memory,
            "memory_injection": model.memory_injection
            if model.memory != "none"
            else None,
            "memory_block_sites_zero_based": list(model.memory_block_sites)
            if model.memory != "none"
            else [],
            "engram_orders": list(
                model.memory_ngram_orders or (model.memory_ngram_size,)
            )
            if model.memory == "ngram"
            else [],
            "engram_hash_heads": model.memory_hash_heads
            if model.memory == "ngram"
            else None,
            "subspace_memory_width": (
                model.subspace_bus.memory_dim(model.hidden_dim)
                if model.subspace_bus and model.subspace_bus.enabled
                else None
            ),
            "blocks": layers,
        },
        "training_plan": {
            "dataset_source_kind": config.dataset.source,
            "sequence_length": config.training.seq_len,
            "micro_batch_size": config.training.micro_batch_size,
            "gradient_accumulation": config.training.gradient_accumulation,
            "max_steps": config.training.max_steps,
            "max_tokens": config.training.max_tokens,
            "optimizer": config.optimizer.name,
            "peak_learning_rate": config.optimizer.peak,
            "floor_learning_rate": config.optimizer.floor,
            "warmup_steps": config.optimizer.warmup_steps,
            "max_gradient_norm": config.training.grad_clip_norm,
            "lr_schedule": config.optimizer.lr_schedule,
            "backend_requested": config.runtime.backend,
            "precision_requested": config.runtime.precision,
        },
        "analytical_estimate": compute_iso_flop_profile(config).model_dump(),
    }


def _observation(value: Any) -> int | float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        converted = float(value)
    except OverflowError:
        return None
    return value if math.isfinite(converted) else None


def _run_evidence(run: LoadedLedgerRun, metrics: Sequence[str]) -> dict[str, Any]:
    manifest = run.manifest
    series: dict[str, list[list[int | float]]] = {}
    for key in metrics:
        # Keep the last observation at a token coordinate (e.g. an end-of-run eval).
        points: dict[int | float, int | float] = {}
        for event in run.events:
            values = event.get("metrics")
            x = _observation(event.get("tokens_seen"))
            y = _observation(values.get(key)) if isinstance(values, dict) else None
            if x is not None and x >= 0 and y is not None:
                points[x] = y
        if points:
            series[key] = [list(item) for item in sorted(points.items())]
    return {
        "experiment_id": manifest.experiment_id,
        "run_id": manifest.run_id,
        "parent_run_id": manifest.parent_run_id,
        "manifest_sha256": run.manifest_sha256,
        "config_sha256": manifest.config_sha256,
        "architecture_sha256": manifest.architecture_sha256,
        "seed": manifest.seed,
        "backend": manifest.stack.backend,
        "device": manifest.stack.device_name,
        "device_count": manifest.stack.device_count,
        "git_commit": manifest.git.git_commit,
        "git_dirty": manifest.git.git_dirty,
        "finalized": manifest.finalized_at is not None,
        "terminal_status": manifest.terminal_status,
        "completed_steps": manifest.completed_steps if manifest.finalized_at else None,
        "completed_tokens": manifest.completed_tokens
        if manifest.finalized_at
        else None,
        "sustained_targets_per_second": _observation(manifest.sustained_tokens_per_sec),
        "analytical_estimate": manifest.iso_flops.model_dump(),
        "series": series,
    }


def _md(value: Any) -> str:
    if value is None:
        return "Not recorded"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:.6g}"
    return (
        escape(" ".join(str(value).split()))
        .replace("|", "&#124;")
        .replace("[", "&#91;")
        .replace("]", "&#93;")
    )


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> list[str]:
    return [
        "| " + " | ".join(map(_md, row)) + " |"
        for row in (headers, ["---"] * len(headers), *rows)
    ]


def _plot_svg(metric: str, run_id: str, points: list[list[int | float]]) -> str:
    """One run/scope per figure; a one-point series is rendered as a dot."""
    xmin, xmax = points[0][0], points[-1][0]
    ymin, ymax = min(p[1] for p in points), max(p[1] for p in points)

    def project(v: float, lo: float, hi: float, size: float) -> float:
        if lo == hi:
            return size / 2
        width = hi - lo
        if math.isfinite(width):
            return size * ((v - lo) / width)
        # Scale first only when finite, opposite-sign extreme bounds overflow.
        magnitude = max(abs(lo), abs(hi))
        return (
            size
            * ((v / magnitude) - (lo / magnitude))
            / ((hi / magnitude) - (lo / magnitude))
        )

    xy = [
        (90 + project(x, xmin, xmax, 590), 260 - project(y, ymin, ymax, 180))
        for x, y in points
    ]
    title = escape(f"{metric} · {run_id}")
    dots = "".join(
        f'<circle cx="{x:.2f}" cy="{y:.2f}" r="2" fill="#0072b2"/>' for x, y in xy
    )
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in xy)
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="330" viewBox="0 0 720 330" role="img">'
        f'<title>{title}</title><rect width="720" height="330" fill="white"/>'
        '<g font-family="sans-serif" font-size="13" fill="#192838">'
        f'<text x="24" y="30">{title}</text>'
        '<path d="M90 80V260H680" fill="none" stroke="#637487"/>'
        f'<text x="82" y="86" text-anchor="end">{ymax:.5g}</text>'
        f'<text x="82" y="260" text-anchor="end">{ymin:.5g}</text>'
        f'<text x="90" y="282">{xmin:.5g}</text>'
        f'<text x="680" y="282" text-anchor="end">{xmax:.5g}</text>'
        '<text x="360" y="309" text-anchor="middle">Recorded training targets seen</text></g>'
        f'<polyline points="{coords}" fill="none" stroke="#0072b2" stroke-width="2"/>{dots}</svg>\n'
    )


def _architecture_svg(architecture: dict[str, Any]) -> str:
    """Block-order schematic; repeat counts describe execution, not extra weights."""
    blocks = architecture["blocks"]
    labels = ["Token embeddings"]
    if (
        architecture["memory"] != "none"
        and architecture["memory_injection"] == "embedding"
    ):
        labels.append(f"{architecture['memory']} memory injection")
    sites = set(architecture["memory_block_sites_zero_based"])
    for block in blocks:
        labels.append(
            f"Block {block['block']}: {block['attention']} attention → {block['ffn']} × {block['passes']} pass(es)"
        )
        if (
            architecture["memory_injection"] == "after_block"
            and block["block"] - 1 in sites
        ):
            labels.append(f"{architecture['memory']} memory injection")
    if architecture["memory"] != "none" and architecture["memory_injection"] == "final":
        labels.append(f"{architecture['memory']} memory injection")
    labels.append("Output head")
    height = 54 * len(labels) + 20
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="680" height="{height}" role="img">',
        "<title>Declared decoder block order</title>",
        '<rect width="100%" height="100%" fill="white"/>',
    ]
    for i, label in enumerate(labels):
        y = 10 + 54 * i
        if i:
            svg.append(f'<path d="M340 {y - 18}v18" stroke="#637487"/>')
        svg.append(
            f'<rect x="60" y="{y}" width="560" height="36" rx="6" fill="#edf5f8" stroke="#0072b2"/>'
        )
        svg.append(
            f'<text x="340" y="{y + 23}" text-anchor="middle" font-family="sans-serif" font-size="14">{escape(label)}</text>'
        )
    return "\n".join([*svg, "</svg>", ""])


def _render(report: dict[str, Any]) -> str:
    definition = report["definition"]
    lines = [
        f"# {_md(report['title'])}",
        "",
        "Publication draft. Declared design, analytical estimates, and observed run evidence are separate.",
        "",
    ]
    if definition is not None:
        arch = definition["architecture"]
        lines += [
            "## Architecture (declared)",
            "",
            "![Configured block order](architecture.svg)",
            "",
        ]
        lines += _table(
            ("Property", "Declared value"),
            [(k.replace("_", " "), v) for k, v in arch.items() if k != "blocks"],
        )
        lines += ["", "### Decoder block schedule", ""]
        lines += _table(
            (
                "Block",
                "Attention",
                "Q heads",
                "KV heads",
                "Implementation",
                "FFN",
                "FFN width",
                "Repeated passes",
            ),
            [tuple(b.values()) for b in arch["blocks"]],
        )
        lines += ["", "## Model size and compute (analytical estimates)", ""]
        lines += _table(
            ("Quantity", "Estimate"),
            [
                (k.replace("_", " "), v)
                for k, v in definition["analytical_estimate"].items()
            ],
        )
        lines += [
            "",
            (
                "Lab's Iso-FLOP accounting uses configured training sequence length; "
                "training active FLOPs/token = 3 × (forward dense trunk + forward memory adapter FLOPs/token). "
                "Sparse lookup rows and bytes are accounted separately; these are neither profiled device "
                "FLOPs nor a memory-bandwidth benchmark."
            ),
            "",
            "## Training method and data (declared)",
            "",
        ]
        lines += _table(
            ("Property", "Declared value"),
            [(k.replace("_", " "), v) for k, v in definition["training_plan"].items()],
        )
        lines += ["", "### Definition identities", ""]
        lines += _table(
            ("Identity", "SHA-256"),
            [
                (k, definition[k])
                for k in ("yaml_sha256", "config_sha256", "architecture_sha256")
            ],
        )
        lines += [""]
    else:
        lines += [
            "## Research question and method",
            "",
            "Author notes needed: hypothesis, experimental protocol and evaluation design.",
            "",
        ]
    lines += ["## Run evidence", ""]
    if not report["runs"]:
        lines += [
            "No run ledger was supplied. This definition does not establish that a run started or completed.",
            "",
        ]
    for run in report["runs"]:
        lines += [
            f"### {_md(run['run_id'])}",
            "",
            f"Recorded terminal status: {run['terminal_status']}."
            if run["terminal_status"] is not None
            else "Finalized ledger; terminal outcome was not recorded."
            if run["finalized"]
            else "Unfinalized ledger snapshot; completion is not established.",
            "",
        ]
        lines += _table(
            ("Field", "Recorded value"),
            [
                (k.replace("_", " "), run[k])
                for k in (
                    "experiment_id",
                    "parent_run_id",
                    "seed",
                    "backend",
                    "device",
                    "device_count",
                    "completed_steps",
                    "completed_tokens",
                    "sustained_targets_per_second",
                    "git_commit",
                    "git_dirty",
                    "run_scope",
                    "manifest_sha256",
                    "config_sha256",
                    "architecture_sha256",
                )
            ],
        )
        lines += [""]
        profile = run["analytical_estimate"]
        lines += _table(
            (
                "Active parameters/token",
                "Sparse lookup parameters",
                "Estimated training active FLOPs/token",
            ),
            [
                (
                    profile["active_parameters_per_token"],
                    profile["sparse_lookup_parameters"],
                    profile["training_active_flops_per_token"],
                )
            ],
        )
        lines += [""]
        if run["series"]:
            lines += _table(
                (
                    "Ledger metric",
                    "Observations",
                    "Latest recorded targets seen",
                    "Latest recorded value",
                ),
                [
                    (name, len(points), points[-1][0], points[-1][1])
                    for name, points in run["series"].items()
                ],
            )
            lines += [""]
        for name, asset in run["figures"].items():
            lines += [f"![{_md(name)}]({asset})", ""]
    lines += [
        "## Evidence gaps and limitations",
        "",
        (
            "A manifest seal identifies the ledger declaration. Metric points are reported telemetry, not "
            "independent reproduction or a claim about a specific checkpoint. Compare runs only after "
            "checking data, splits, budgets, metrics and hardware scope."
        ),
        "",
        *[f"- {item}" for item in report["evidence_gaps"]],
        "",
        "The companion `evidence.json` contains exact plotted points and is suitable for downstream rendering.",
        "",
    ]
    return "\n".join(lines)


def export_report(
    output: Path,
    *,
    definition: dict[str, Any] | None,
    runs: Sequence[LoadedLedgerRun] = (),
    title: str | None = None,
    metrics: Sequence[str] = _DEFAULT_METRICS,
) -> None:
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("paper output must be a new or empty directory")
    if len(metrics) > 16:
        raise ValueError("select at most 16 metrics per report")
    if definition is None and not runs:
        raise ValueError("a research report requires at least one run")
    run_evidence = [_run_evidence(run, metrics) for run in runs]
    assets: dict[str, str] = {}
    gaps = [
        "Attach a tokenizer, dataset provenance, evaluation split and checkpoint receipt before claiming independent reproducibility.",
        "Document intended use, exclusions, failure cases and release terms; these are not inferred from a recipe.",
    ]
    if definition:
        assets["architecture.svg"] = _architecture_svg(definition["architecture"])
    if not run_evidence:
        gaps.append(
            "No measured loss, inference performance, or training throughput can be inferred from a definition."
        )
    for i, run in enumerate(run_evidence, start=1):
        run["run_scope"] = (
            "Matches full config"
            if definition and run["config_sha256"] == definition["config_sha256"]
            else "Architecture only; training/runtime config differs"
            if definition
            else "Experiment ledger run"
        )
        run["figures"] = {}
        for j, (metric, points) in enumerate(run["series"].items(), start=1):
            name = f"run-{i:02d}-metric-{j:02d}.svg"
            run["figures"][metric] = name
            assets[name] = _plot_svg(metric, run["run_id"], points)
        if missing := [
            key for key in dict.fromkeys(metrics) if key not in run["series"]
        ]:
            gaps.append(
                f"{_md(run['run_id'])}: no finite observations for {', '.join(map(_md, missing))}."
            )
    report = {
        "report_schema_version": 1,
        "report_kind": "model_technical_report"
        if definition
        else "experiment_research_report",
        "title": title
        or (
            f"{definition['name']} · Model Technical Report"
            if definition
            else "Experiment Research Report"
        ),
        "definition": definition,
        "runs": run_evidence,
        "evidence_gaps": gaps,
    }
    payload = {**report, "sha256": canonical_digest(report)}
    markdown = _render(report)
    output.mkdir(parents=True, exist_ok=True)
    for name, data in assets.items():
        (output / name).write_text(data, encoding="utf-8")
    (output / "evidence.json").write_bytes(canonical_json(payload) + b"\n")
    (output / "report.md").write_text(markdown, encoding="utf-8")


def run_report_cli(args: argparse.Namespace) -> None:
    try:
        definition = (
            definition_evidence(args.config) if args.paper_kind == "model" else None
        )
        if not args.exp and (args.run or args.ledger_root or args.metric):
            raise ValueError("--run, --metric and --ledger-root require --exp")
        # Keep lineage visible; stitched telemetry could otherwise mix separate run scopes.
        runs = (
            load_experiment_runs(
                args.exp,
                ledger_root=args.ledger_root
                or resolve_work_dir(args.work_dir) / "experiments",
                stitch_resumed=False,
            )
            if args.exp
            else []
        )
        if args.run:
            found = {r.manifest.run_id for r in runs}
            if missing := sorted(set(args.run) - found):
                raise ValueError(f"ledger run IDs not found: {', '.join(missing)}")
            runs = [r for r in runs if r.manifest.run_id in args.run]
        if definition and runs:
            incompatible = sorted(
                r.manifest.run_id
                for r in runs
                if r.manifest.architecture_sha256 != definition["architecture_sha256"]
            )
            if incompatible:
                raise ValueError(
                    f"ledger architecture differs from definition for {', '.join(incompatible)}; select matching runs with --run or use paper research"
                )
        export_report(
            args.output,
            definition=definition,
            runs=runs,
            title=args.title,
            metrics=tuple(dict.fromkeys(args.metric))
            if args.metric
            else _DEFAULT_METRICS,
        )
    except (OSError, ValueError, TypeError) as error:
        raise SystemExit(f"klab paper {args.paper_kind}: {error}") from error
    print(args.output / "report.md")
