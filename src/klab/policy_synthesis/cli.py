"""CLI for collecting and verifying policy synthesis traces."""

import argparse
import json
import re
from pathlib import Path

from klab.policy_synthesis.study import collect, load_collection, verify_collection
from klab.workdir import resolve_work_dir


def register_policy_synthesis(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "synthesize-policies", help="Collect and verify source-grounded policy traces"
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("declaration", type=Path, nargs="?", metavar="CONFIG")
    inputs.add_argument("--verify", type=Path, metavar="BUNDLE")
    parser.add_argument("--id", help="New bundle name under the work root")
    parser.set_defaults(handler=_handle)


def _handle(args: argparse.Namespace) -> None:
    try:
        _run(args)
    except (OSError, ValueError) as error:
        raise SystemExit(f"klab: {error}") from None


def _run(args: argparse.Namespace) -> None:
    if args.verify is not None:
        if args.id is not None:
            raise ValueError("--id applies to collection")
        output = args.verify
        receipt = verify_collection(output)
    else:
        if args.id is None or not re.fullmatch(
            r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}", args.id
        ):
            raise ValueError(
                "policy synthesis requires --id with a portable bundle name"
            )
        config = load_collection(args.declaration)
        output = resolve_work_dir(args.work_dir) / "policy-synthesis" / args.id
        receipt = collect(config, output)
    print(json.dumps({**receipt, "output": str(output)}, indent=2))
