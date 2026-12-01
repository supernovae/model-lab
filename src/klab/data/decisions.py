"""Publish native assistant-only chat inputs from disjoint decision splits."""

from __future__ import annotations

import argparse
import json
import os
import random
from collections import defaultdict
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


def _samples(
    items: list[Decision], seed: int
) -> Iterator[tuple[Decision, list[int], int]]:
    # One reproducible draw per item preserves uncertainty in expectation and
    # avoids assigning every tied reference to its first option.
    for item in items:
        rng = random.Random(canonical_digest([seed, item.id]))
        order = rng.sample(range(len(item.options)), k=len(item.options))
        selected = rng.choices(range(len(item.options)), weights=item.target)[0]
        yield item, order, selected


def _balance_truth(
    samples: list[tuple[Decision, list[int], int]], seed: int
) -> tuple[list[tuple[Decision, list[int], int]], dict]:
    buckets = defaultdict(lambda: {"yes": [], "no": []})
    for sample in samples:
        item, _, _ = sample
        label = item.hard_truth_label
        if label is not None:
            buckets[item.category][label].append(sample)
    extras = []
    counts = {}
    for category, bucket in buckets.items():
        before = {label: len(rows) for label, rows in bucket.items()}
        size = max(before.values())
        if not min(before.values()):
            raise ValueError(f"truth balancing needs both hard labels in {category!r}")
        rng = random.Random(canonical_digest([seed, category, "truth-balance"]))
        for rows in bucket.values():
            rng.shuffle(rows)
            extras.extend(rows[index % len(rows)] for index in range(size - len(rows)))
        counts[category] = {"before": before, "after": {"yes": size, "no": size}}
    return samples + extras, counts


def _render_chat(
    samples: Iterable[tuple[Decision, list[int], int]],
    *,
    loss_mode: str,
    seed: int,
    rotate_options: bool = False,
    balance_rotations: bool = False,
    shuffle: bool = False,
) -> Iterator[dict]:
    if rotate_options:
        samples = (
            (item, order[offset:] + order[:offset], selected)
            for item, order, selected in samples
            for offset in range(len(order))
        )
    if rotate_options or shuffle:
        views = list(samples)
        random.Random(seed).shuffle(views)
        samples = views
    for item, order, selected in samples:
        weight = (1.0 / len(order)) if (rotate_options and balance_rotations) else None
        yield item.chat(order, selected, loss_mode=loss_mode, decision_weight=weight)


def build_chat(
    splits: dict[str, list[Decision]],
    root: Path,
    *,
    metadata: dict,
    loss_mode: str,
    seed: int,
    rotate_train_options: bool = False,
    balance_train_truth: bool = False,
    balance_rotations: bool = False,
) -> dict:
    if balance_rotations and (not rotate_train_options or loss_mode != "decision_kl"):
        raise ValueError(
            "--balance-rotations requires --rotate-train-options and --loss-mode decision_kl"
        )
    require_disjoint(splits)
    files = {}
    for split, rows in splits.items():
        if not rows:
            raise ValueError(f"no decision rows in {split}")
        files[f"{split}.decisions.jsonl"] = (
            row.model_dump(mode="json") for row in rows
        )
        if split == "train" and (rotate_train_options or balance_train_truth):
            samples = list(_samples(rows, seed))
            if balance_train_truth:
                samples, counts = _balance_truth(samples, seed)
                metadata = {**metadata, "train_truth_balance": counts}
            metadata = {
                **metadata,
                "rendered_training_rows": (
                    sum(len(order) for _, order, _ in samples)
                    if rotate_train_options
                    else len(samples)
                ),
            }
            files["train.jsonl"] = _render_chat(
                samples,
                loss_mode=loss_mode,
                seed=seed,
                rotate_options=rotate_train_options,
                balance_rotations=balance_rotations,
                shuffle=balance_train_truth,
            )
        elif split in {"train", "validation"}:
            files[f"{split}.jsonl"] = _render_chat(
                _samples(rows, seed), loss_mode=loss_mode, seed=seed
            )
    if rotate_train_options:
        metadata = {**metadata, "train_option_order": "cyclic"}
    if balance_rotations:
        metadata = {**metadata, "train_rotation_weighting": "inverse_option_count"}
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
    parser.add_argument(
        "--train",
        action="append",
        type=Path,
        required=True,
        help="Training JSONL, repeatable",
    )
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument(
        "--rotate-train-options",
        action="store_true",
        help="Render every cyclic option rotation for training rows",
    )
    parser.add_argument(
        "--balance-rotations",
        action="store_true",
        help="Weight each rotated decision_kl training view by 1 / len(options)",
    )
    parser.add_argument(
        "--balance-train-truth",
        action="store_true",
        help="Oversample the minority hard yes/no label within each training category",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--loss-mode",
        choices=("assistant_only", "all_tokens", "decision_kl"),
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
        train = []
        train_digests = []
        seen = set()
        for path in args.train:
            rows, digest = read_decisions(path)
            for row in rows:
                if row.id in seen:
                    raise ValueError(
                        f"duplicate training decision ID {row.id!r} in {path}"
                    )
                seen.add(row.id)
            train.extend(rows)
            train_digests.append(digest)
        validation, validation_digest = read_decisions(args.validation)
        metadata = {
            "inputs": {"train": train_digests[0], "validation": validation_digest}
        }
        if len(train_digests) > 1:
            metadata["inputs"]["train"] = canonical_digest(train_digests)
            metadata["train_shards"] = train_digests
        receipt = build_chat(
            {"train": train, "validation": validation},
            args.output,
            metadata=metadata,
            loss_mode=args.loss_mode,
            seed=args.seed,
            rotate_train_options=args.rotate_train_options,
            balance_train_truth=args.balance_train_truth,
            balance_rotations=args.balance_rotations,
        )
    except (OSError, ValueError) as error:
        raise SystemExit(f"klab: {error}") from None
    print(json.dumps({**receipt, "output": str(args.output)}, indent=2))
