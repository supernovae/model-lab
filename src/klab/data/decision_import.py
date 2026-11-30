"""Import distribution-labeled decisions through Lab's pinned Hub reader."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from klab.canonical import canonical_digest, canonical_json
from klab.config.models import StrictModel
from klab.data.conversion import HubSource
from klab.decisions import LABELS, Decision
from klab.documents import read_document
from klab.workdir import resolve_work_dir


class DecisionColumns(StrictModel):
    id: str = "id"
    group: str = "group_id"
    category: str = "source"
    kind: str = "kind"
    state: str = "state"
    state_is_json: bool = False
    question: str = "question"
    options: str = "options"
    option_text: str | None = None
    target: str = "target"


class DecisionImport(StrictModel):
    decision_source: HubSource
    license: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    decision_columns: DecisionColumns
    kinds: dict[str, Literal["choice", "truth", "ordinal"]]
    allowed_categories: list[str] = Field(min_length=1)
    splits: dict[Literal["train", "validation", "calibration", "test", "ood"], str]
    max_source_rows: int = Field(gt=0, le=2_000_000)
    max_selected_rows: int = Field(gt=0, le=200_000)
    max_input_bytes: int = Field(gt=0, le=512_000, default=8192)
    loss_mode: Literal["assistant_only", "all_tokens"] = "assistant_only"
    sampling_seed: int = 1

    @model_validator(mode="after")
    def valid_splits(self) -> DecisionImport:
        if not self.kinds or not {"train", "validation"} <= self.splits.keys():
            raise ValueError(
                "decision import requires mapped kinds and train and validation splits"
            )
        if len(set(self.splits.values())) != len(self.splits):
            raise ValueError("use distinct source splits")
        return self


def convert_rows(
    rows: Iterator[dict], declaration: DecisionImport, counts: Counter
) -> list[Decision]:
    columns = declaration.decision_columns
    selected = []
    seen = set()
    categories = set(declaration.allowed_categories)
    for row in itertools.islice(rows, declaration.max_source_rows):
        counts["source_rows"] += 1
        category = row[columns.category]
        if category not in categories:
            counts["category_excluded"] += 1
            continue
        kind = declaration.kinds.get(row[columns.kind])
        if kind is None:
            counts["kind_excluded"] += 1
            continue
        options = row[columns.options]
        if options is None or not 2 <= len(options) <= len(LABELS):
            counts["option_count_excluded"] += 1
            continue
        if columns.option_text is not None:
            options = [option[columns.option_text] for option in options]
        state = row[columns.state]
        if columns.state_is_json:
            state = json.loads(state)
        state_text = state if isinstance(state, str) else canonical_json(state).decode()
        record = {
            "id": row[columns.id],
            "group": row[columns.group],
            "category": category,
            "kind": kind,
            "state": state_text,
            "question": row[columns.question],
            "options": options,
            "target": row[columns.target],
        }
        if len(canonical_json(record)) > declaration.max_input_bytes:
            counts["input_bytes_excluded"] += 1
            continue
        item = Decision.model_validate(record)
        if item.id in seen:
            raise ValueError(f"duplicate upstream decision ID {item.id!r}")
        seen.add(item.id)
        selected.append(item)
        if len(selected) == declaration.max_selected_rows:
            break
    return selected


def register_decision_import(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "import-decisions", help="Import and render pinned Hub decision datasets"
    )
    parser.add_argument("declaration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> None:
    from klab.data.decisions import build_chat
    from klab.data.sources import hub_identity, stream_hub

    try:
        config = DecisionImport.model_validate(read_document(args.declaration))
        source = config.decision_source
        cache = resolve_work_dir(args.work_dir) / "dataset-cache"
        inventory = hub_identity(
            source.repo_id,
            source.revision,
            source.config,
            config.splits,
            cache_dir=cache,
        )
        counts = {split: Counter() for split in config.splits}
        inputs = {
            split: convert_rows(
                stream_hub(
                    source.repo_id,
                    source.revision,
                    inventory,
                    split,
                    cache,
                    label=upstream,
                ),
                config,
                counts[split],
            )
            for split, upstream in config.splits.items()
        }
        protocol = config.model_dump(mode="json")
        receipt = build_chat(
            inputs,
            args.output,
            seed=config.sampling_seed,
            loss_mode=config.loss_mode,
            metadata={
                "declaration": protocol,
                "declaration_sha256": canonical_digest(protocol),
                "source_inventory": inventory,
                "selection": counts,
            },
        )
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise SystemExit(f"klab: {error}") from None
    print(json.dumps({**receipt, "output": str(args.output)}, indent=2))
