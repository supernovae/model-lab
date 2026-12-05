"""CLI subcommands for ``klab grmc`` (advise, plots, generate-probes)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def _handle_advise(args: argparse.Namespace) -> None:
    from klab.grmc.advise import run_advise_cli

    code = run_advise_cli(args)
    if code != 0:
        raise SystemExit(code)


def _handle_plots(args: argparse.Namespace) -> None:
    from klab.grmc.paper_plots import run_plots_cli

    code = run_plots_cli(args)
    if code != 0:
        raise SystemExit(code)


def _handle_generate_probes(args: argparse.Namespace) -> None:
    from klab.grmc.probe_data import write_default_probe_files

    digests = write_default_probe_files(
        output_dir=args.output,
        count=args.count,
        canary_corpus_out=args.canary_corpus_out,
    )
    if args.json:
        print(json.dumps({"status": "ok", **digests}, indent=2, sort_keys=True))
    else:
        for key, sha in sorted(digests.items()):
            print(f"{key}: {sha}")


def add_commands(subparsers: Any) -> None:
    """Register GRMC and shared paper ledger commands on the main CLI parser."""
    from klab.grmc.advise import build_advise_argparser
    from klab.grmc.paper_plots import build_plots_argparser
    from klab.grmc.report import add_commands as add_paper_commands

    add_paper_commands(subparsers)

    grmc = subparsers.add_parser(
        "grmc",
        help="Memory compartmentalization advisories, probe generation, and paper figures",
    )
    grmc_sub = grmc.add_subparsers(dest="grmc_command", required=True)

    advise = grmc_sub.add_parser(
        "advise",
        help="Run Successive Halving / Early-Stop screening across an experiment ledger",
    )
    build_advise_argparser(advise)
    advise.set_defaults(handler=_handle_advise)

    plots = grmc_sub.add_parser(
        "plots",
        help="Render vector PDF/SVG publication figures and Markdown/LaTeX tables",
    )
    build_plots_argparser(plots)
    plots.set_defaults(handler=_handle_plots)

    gen = grmc_sub.add_parser(
        "generate-probes",
        help="Deterministically generate algorithmic_binding.jsonl and factual_cloze.jsonl",
    )
    gen.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Destination directory (defaults to packaged klab/grmc/data/).",
    )
    gen.add_argument(
        "--count",
        type=int,
        default=32,
        help="Items per synthetic micro-probe suite (default: 32).",
    )
    gen.add_argument(
        "--canary-corpus-out",
        type=Path,
        default=None,
        help=(
            "Optional path to write a deterministic training-stratum JSONL "
            "containing the factual_cloze statements for corpus planting."
        ),
    )
    gen.add_argument(
        "--json",
        action="store_true",
        help="Emit SHA-256 digests as JSON.",
    )
    gen.set_defaults(handler=_handle_generate_probes)
