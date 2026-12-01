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
    state_is_json: bool | str = False
    question: str = "question"
    options: str = "options"
    option_id: str | None = None
    option_text: str | None = None
    target: str = "target"
    fallback_label: str | None = None
    license_column: str | None = None
    language_column: str | None = None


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
    allowed_licenses: list[str] | None = None
    allowed_languages: list[str] | None = None
    include_null_language: bool = False
    splits: dict[Literal["train", "validation", "calibration", "test", "ood"], str]
    group_split_fractions: (
        dict[Literal["validation", "calibration", "test"], float] | None
    ) = None
    max_source_rows: int = Field(gt=0, le=2_000_000)
    max_selected_rows: int = Field(gt=0, le=200_000)
    max_input_bytes: int = Field(gt=0, le=512_000, default=8192)
    loss_mode: Literal["assistant_only", "all_tokens", "decision_kl"] = "assistant_only"
    sampling_seed: int = 1

    @model_validator(mode="after")
    def valid_splits(self) -> DecisionImport:
        effective_splits = set(self.splits) | set(self.group_split_fractions or {})
        if not self.kinds or not {"train", "validation"} <= effective_splits:
            raise ValueError(
                "decision import requires mapped kinds and train and validation splits"
            )
        if len(set(self.splits.values())) != len(self.splits):
            raise ValueError("use distinct source splits")
        if self.group_split_fractions is not None:
            if not self.group_split_fractions or set(self.splits) & set(
                self.group_split_fractions
            ):
                raise ValueError(
                    "group_split_fractions must be nonempty and disjoint from explicit splits"
                )
            if (
                any(
                    not 0.0 < value < 1.0
                    for value in self.group_split_fractions.values()
                )
                or sum(self.group_split_fractions.values()) >= 0.9
            ):
                raise ValueError(
                    "group_split_fractions must be positive and leave at least 10% for train"
                )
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
    wildcard_category = "*" in categories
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
        if not wildcard_category and category not in categories:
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


def _partition_by_group(
    rows: list[Decision], fractions: dict[str, float], seed: int
) -> dict[str, list[Decision]]:
    buckets: dict[str, list[Decision]] = {"train": [], **{k: [] for k in fractions}}
    thresholds: list[tuple[str, float]] = []
    running = 0.0
    for split, frac in fractions.items():
        running += frac
        thresholds.append((split, running))
    for item in rows:
        draw = int(
            canonical_digest([seed, "group-split", item.group])[:16], 16
        ) / float(1 << 64)
        chosen = "train"
        for split, cutoff in thresholds:
            if draw < cutoff:
                chosen = split
                break
        buckets[chosen].append(item)
    return buckets


def convert_rows(
    rows: Iterator[dict], declaration: DecisionImport, counts: Counter
) -> list[Decision]:
    columns = declaration.decision_columns
    if not isinstance(columns, DecisionColumns):
        return _convert_grouped(rows, declaration, counts)
    selected = []
    seen = set()
    categories = set(declaration.allowed_categories)
    wildcard_category = "*" in categories
    licenses = (
        {lic.lower() for lic in declaration.allowed_licenses}
        if declaration.allowed_licenses is not None
        else None
    )
    languages = (
        {lang.lower() for lang in declaration.allowed_languages}
        if declaration.allowed_languages is not None
        else None
    )
    for row in itertools.islice(rows, declaration.max_source_rows):
        counts["source_rows"] += 1
        if licenses is not None:
            if columns.license_column is None:
                raise ValueError(
                    "allowed_licenses requires decision_columns.license_column"
                )
            raw_lic = row.get(columns.license_column)
            if not isinstance(raw_lic, str) or raw_lic.strip().lower() not in licenses:
                counts["license_excluded"] += 1
                continue
        if languages is not None:
            if columns.language_column is None:
                raise ValueError(
                    "allowed_languages requires decision_columns.language_column"
                )
            raw_lang = row.get(columns.language_column)
            if raw_lang is None:
                if not declaration.include_null_language:
                    counts["language_excluded"] += 1
                    continue
            elif (
                not isinstance(raw_lang, str)
                or raw_lang.strip().lower() not in languages
            ):
                counts["language_excluded"] += 1
                continue
        category = row[columns.category]
        if not wildcard_category and category not in categories:
            counts["category_excluded"] += 1
            continue
        kind = declaration.kinds.get(row[columns.kind])
        if kind is None:
            counts["kind_excluded"] += 1
            continue
        raw_options = row[columns.options]
        if raw_options is None or not 2 <= len(raw_options) <= len(LABELS):
            counts["option_count_excluded"] += 1
            continue
        if columns.option_id is not None and columns.option_text is not None:
            if kind == "truth":
                options = [
                    str(option[columns.option_id]).strip().lower()
                    for option in raw_options
                ]
            elif kind == "ordinal":
                options = [
                    f"{i}: {option[columns.option_text]}"
                    if option.get(columns.option_text)
                    else str(i)
                    for i, option in enumerate(raw_options)
                ]
            else:
                options = [
                    f"{option[columns.option_id]}: {option[columns.option_text]}"
                    if option.get(columns.option_text)
                    else str(option[columns.option_id])
                    for option in raw_options
                ]
        elif columns.option_text is not None:
            options = [option[columns.option_text] for option in raw_options]
        else:
            options = raw_options
        if kind == "truth" and set(options) != {"yes", "no"}:
            counts["truth_options_excluded"] += 1
            continue
        if any(not isinstance(opt, str) or not opt.strip() for opt in options):
            counts["empty_text_excluded"] += 1
            continue
        if len(set(options)) != len(options):
            counts["duplicate_options_excluded"] += 1
            continue
        target = row.get(columns.target)
        if target is None and columns.fallback_label is not None:
            label_idx = row.get(columns.fallback_label)
            if (
                isinstance(label_idx, bool)
                or not isinstance(label_idx, int)
                or not 0 <= label_idx < len(options)
            ):
                counts["invalid_target_excluded"] += 1
                continue
            target = [1.0 if i == label_idx else 0.0 for i in range(len(options))]
        elif isinstance(target, list) and len(target) == len(options):
            total = sum(
                float(v)
                for v in target
                if isinstance(v, (int, float)) and not isinstance(v, bool)
            )
            if abs(total - 1.0) <= 1e-3 and total > 0:
                target = [float(v) / total for v in target]
        else:
            counts["invalid_target_excluded"] += 1
            continue
        state = row[columns.state]
        parse_json = (
            bool(row.get(columns.state_is_json))
            if isinstance(columns.state_is_json, str)
            else columns.state_is_json
        )
        if parse_json:
            state = json.loads(state)
        state_text = _state_text(state)
        question_text = row.get(columns.question)
        if (
            not isinstance(question_text, str)
            or not question_text.strip()
            or not state_text.strip()
        ):
            counts["empty_text_excluded"] += 1
            continue
        record = {
            "id": str(row[columns.id]),
            "group": str(row[columns.group]),
            "category": str(category),
            "kind": kind,
            "state": state_text,
            "question": question_text,
            "options": options,
            "target": target,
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
        if config.group_split_fractions is not None:
            partitioned = _partition_by_group(
                inputs["train"], config.group_split_fractions, config.sampling_seed
            )
            inputs = {**inputs, **partitioned}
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
