"""Publish native assistant-only chat inputs from disjoint decision splits."""

from __future__ import annotations

import argparse
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import TemporaryDirectory

from klab.canonical import canonical_digest, canonical_json
from klab.decisions import Decision, read_decisions
from klab.result_publication import sync_directory
from klab.safe_io import rename_noreplace, write_canonical_json
from klab.training.manifest import sha256_file


def write_rows(path: Path, rows: Iterable[dict]) -> str:
    with path.open("xb") as handle:
        for row in rows:
            handle.write(canonical_json(row) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    return sha256_file(path)


def publish(root: Path, files: dict[str, Iterable[dict]], metadata: dict) -> dict:
    root.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root.parent, prefix=f".{root.name}-") as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        outputs = {name: write_rows(stage / name, rows) for name, rows in files.items()}
        body = {**metadata, "outputs": outputs}
        receipt = {**body, "receipt_sha256": canonical_digest(body)}
        write_canonical_json(stage / "receipt.json", receipt, exclusive=True)
        sync_directory(stage)
        rename_noreplace(stage, root)
        sync_directory(root.parent)
    return receipt


def require_disjoint(splits: dict[str, list[Decision]]) -> None:
    groups = {}
    ids = {}
    content = {}
    for split, rows in splits.items():
        for row in rows:
            if row.group in groups and groups[row.group] != split:
                raise ValueError(f"decision group {row.group!r} overlaps across splits")
            if row.id in ids and ids[row.id] != split:
                raise ValueError(f"decision ID {row.id!r} overlaps across splits")
            if row.content_key in content and content[row.content_key] != split:
                raise ValueError(f"decision content {row.id!r} overlaps across splits")
            groups[row.group] = split
            ids[row.id] = split
            content[row.content_key] = split


def chat_rows(items: list[Decision], *, loss_mode: str, seed: int) -> Iterator[dict]:
    import random

    # One reproducible draw per item preserves uncertainty in expectation and
    # avoids assigning every tied reference to its first option.
    for item in items:
        rng = random.Random(canonical_digest([seed, item.id]))
        order = rng.sample(range(len(item.options)), k=len(item.options))
        selected = rng.choices(range(len(item.options)), weights=item.target)[0]
        yield item.chat(order, selected, loss_mode=loss_mode)


def build_chat(
    splits: dict[str, list[Decision]],
    root: Path,
    *,
    metadata: dict,
    loss_mode: str,
    seed: int,
) -> dict:
    require_disjoint(splits)
    files = {}
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"no decision rows in {split}")
        files[f"{split}.decisions.jsonl"] = (
            row.model_dump(mode="json") for row in rows
        )
        if split in {"train", "validation"}:
            files[f"{split}.jsonl"] = chat_rows(rows, loss_mode=loss_mode, seed=seed)
    return publish(
        root,
        files,
        {
            **metadata,
            "format": "klab-decision-chat-v1",
            "loss_mode": loss_mode,
            "sampling_seed": seed,
            "rows": {split: len(rows) for split, rows in splits.items()},
        },
    )


def register_decisions(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "prepare-decisions", help="Render typed decisions as native chat training data"
    )
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--loss-mode",
        choices=("assistant_only", "all_tokens"),
        default="assistant_only",
    )
    parser.add_argument("--seed", type=int, default=1)
    parser.set_defaults(handler=_prepare)

    from klab.data.decision_import import register_decision_import
    from klab.policy_synthesis.decisions import register_policy_decisions

    register_decision_import(commands)
    register_policy_decisions(commands)


def _prepare(args: argparse.Namespace) -> None:
    try:
        train, train_digest = read_decisions(args.train)
        validation, validation_digest = read_decisions(args.validation)
        receipt = build_chat(
            {"train": train, "validation": validation},
            args.output,
            metadata={
                "inputs": {"train": train_digest, "validation": validation_digest}
            },
            loss_mode=args.loss_mode,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"klab: {error}") from None
    print(json.dumps({**receipt, "output": str(args.output)}, indent=2))
