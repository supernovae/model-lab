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

from klab.canonical import canonical_digest, canonical_json, reject_duplicate_keys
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


class PairedTruthColumns(StrictModel):
    layout: Literal["paired_truth"]
    category: str = Field(min_length=1)
    id: str = "id"
    question: str = "question"
    question_prefix: str = ""
    original_state: str
    edited_state: str
    original_label: str
    edited_label: str
    validation: str | None = None


class SystemOneColumns(StrictModel):
    layout: Literal["system_one"]
    id: str = "id"
    category: str | None = "task"
    state: str = "state"
    questions: str = "questions"
    answers: str = "answers"


class DecisionImport(StrictModel):
    decision_source: HubSource
    license: str = Field(min_length=1)
    attribution: str = Field(min_length=1)
    decision_columns: DecisionColumns | PairedTruthColumns | SystemOneColumns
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
        if isinstance(self.decision_columns, PairedTruthColumns) and (
            self.kinds != {"truth": "truth"} or self.max_selected_rows < 2
        ):
            raise ValueError(
                "paired truth imports require a truth mapping and room for a pair"
            )
        return self


def _state_text(state) -> str:
    return state if isinstance(state, str) else canonical_json(state).decode()


def _object(value) -> dict:
    if isinstance(value, str):
        value = json.loads(value, object_pairs_hook=reject_duplicate_keys)
    if not isinstance(value, dict):
        raise TypeError("expected an object in a decision source column")
    return value


def _pairs(row: dict, columns: PairedTruthColumns, counts: Counter) -> list[dict]:
    if columns.validation and _object(row[columns.validation]).get("valid") is not True:
        counts["validation_excluded"] += 1
        return []
    labels = [row[field] for field in (columns.original_label, columns.edited_label)]
    if sorted(labels) != ["no", "yes"]:
        raise ValueError("paired truth labels must contain one yes and one no")
    original = row[columns.original_state]
    edited = row[columns.edited_state]
    if original == edited:
        raise ValueError("paired truth states must differ")
    if (
        isinstance(original, list)
        and isinstance(edited, list)
        and (
            len(original) != len(edited)
            or sum(a != b for a, b in zip(original, edited)) != 1
        )
    ):
        counts["pair_edit_excluded"] += 1
        return []
    group = f"{columns.category}:{row[columns.id]}"
    question = columns.question_prefix + row[columns.question]
    return [
        {
            "id": f"{group}:{side}",
            "group": group,
            "category": columns.category,
            "kind": "truth",
            "state": _state_text(state),
            "question": question,
            "options": ["no", "yes"],
            "target": [1.0, 0.0] if label == "no" else [0.0, 1.0],
        }
        for side, state, label in zip(
            ("original", "edited"), (original, edited), labels, strict=True
        )
    ]


def _system_one(
    row: dict,
    columns: SystemOneColumns,
    category: str,
    kinds: dict[str, str],
    counts: Counter,
) -> Iterator[dict]:
    questions = _object(row[columns.questions])
    answers = _object(row[columns.answers])
    if questions.keys() != answers.keys():
        raise ValueError("System One question and answer IDs must match")
    group = f"{category}:{row[columns.id]}"
    state = _state_text(row[columns.state])
    for key, question in questions.items():
        source_kind = question["type"]
        kind = kinds.get(source_kind)
        if kind is None:
            counts["kind_excluded"] += 1
            continue
        answer = answers[key]
        if answer["type"] != source_kind:
            raise ValueError(
                f"System One question {key!r} has a mismatched answer type"
            )
        if kind == "truth":
            yes = answer["noul"]
            if type(yes) not in (int, float) or not 0 <= yes <= 1:
                raise ValueError(
                    f"System One question {key!r} has an invalid yes probability"
                )
            options = ["no", "yes"]
            target = [1 - yes, yes]
        else:
            criteria = question["criteria"]
            if kind == "ordinal":
                labels = [str(i) for i in range(len(criteria))]
                options = [f"{i}: {text}" for i, text in enumerate(criteria)]
            else:
                labels = list(criteria)
                options = [
                    f"{label}: {criteria[label]}" if criteria[label] else label
                    for label in labels
                ]
            probabilities = answer["probabilities"]
            if probabilities.keys() != set(labels):
                raise ValueError(
                    f"System One question {key!r} has mismatched probability labels"
                )
            target = [probabilities[label] for label in labels]
        yield {
            "id": f"{group}:{key}",
            "group": group,
            "category": category,
            "kind": kind,
            "state": state,
            "question": question["instructions"],
            "options": options,
            "target": target,
        }


def _convert_grouped(
    rows: Iterator[dict], declaration: DecisionImport, counts: Counter
) -> list[Decision]:
    columns = declaration.decision_columns
    selected = []
    seen = set()
    categories = set(declaration.allowed_categories)
    for row in itertools.islice(rows, declaration.max_source_rows):
        counts["source_rows"] += 1
        paired = isinstance(columns, PairedTruthColumns)
        if paired:
            category = columns.category
        else:
            category = (
                row[columns.category]
                if columns.category
                else declaration.decision_source.config
            )
        if category not in categories:
            counts["category_excluded"] += 1
            continue
        records = (
            _pairs(row, columns, counts)
            if paired
            else list(_system_one(row, columns, category, declaration.kinds, counts))
        )
        accepted = []
        for record in records:
            if not 2 <= len(record["options"]) <= len(LABELS):
                counts["option_count_excluded"] += 1
                continue
            if len(canonical_json(record)) > declaration.max_input_bytes:
                counts["input_bytes_excluded"] += 1
                continue
            accepted.append(Decision.model_validate(record))
        if paired and len(accepted) != len(records):
            counts["incomplete_pair_excluded"] += 1
            continue
        if len(selected) + len(accepted) > declaration.max_selected_rows:
            break
        for item in accepted:
            if item.id in seen:
                raise ValueError(f"duplicate upstream decision ID {item.id!r}")
            seen.add(item.id)
        selected.extend(accepted)
        if len(selected) == declaration.max_selected_rows:
            break
    return selected


def convert_rows(
    rows: Iterator[dict], declaration: DecisionImport, counts: Counter
) -> list[Decision]:
    columns = declaration.decision_columns
    if not isinstance(columns, DecisionColumns):
        return _convert_grouped(rows, declaration, counts)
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
        state_text = _state_text(state)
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
