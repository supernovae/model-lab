"""Evaluate bounded greedy responses against independently supplied answers."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from klab.canonical import reject_duplicate_keys
from klab.config.models import StrictModel
from klab.evaluation.answer_tool import LocalLookup, augmented_prompt, lookup_receipt
from klab.evaluation.capabilities import CAPABILITY_IDS, CAPABILITY_REGISTRY_VERSION
from klab.evaluation.generation_request import generate_result
from klab.evaluation.inference import InferenceRun

_MAX_PANEL_BYTES = 4 * 1024**2
Label = Annotated[str, StringConstraints(min_length=1, max_length=128)]
Answer = Annotated[str, StringConstraints(min_length=1, max_length=1024)]
AnswerKind = Literal["integer", "yes_no", "text"]


def _normalize(kind: AnswerKind, text: str) -> str | None:
    line = text.strip()
    if not line or line.splitlines() != [line]:
        return None
    if kind == "integer":
        if not re.fullmatch(r"[+-]?[0-9]+", line):
            return None
        digits = line.lstrip("+-").lstrip("0")
        return ("-" if line.startswith("-") and digits else "") + (digits or "0")
    if kind == "yes_no":
        value = line.lower().removesuffix(".")
        return value if value in ("yes", "no") else None
    return line


class AnswerItem(StrictModel):
    id: Label
    category: Label
    prompt: Annotated[str, StringConstraints(min_length=1, max_length=8192)]
    kind: AnswerKind
    frequency_stratum: Literal["unseen", "rare", "common"] | None = None
    probe_family: (
        Literal["recall", "novel_association", "compositional_transfer", "override"]
        | None
    ) = None
    accepted: Annotated[list[Answer], Field(min_length=1, max_length=16)]

    @model_validator(mode="after")
    def valid_answers(self):
        if not self.prompt.strip():
            raise ValueError("answer prompt must have visible text")
        normalized = {_normalize(self.kind, value) for value in self.accepted}
        if None in normalized or len(normalized) != len(self.accepted):
            raise ValueError(
                "accepted answers must be valid and distinct after normalization"
            )
        return self


class AnswerGroup(StrictModel):
    id: Label
    category: Label
    members: Annotated[list[Label], Field(min_length=2, max_length=2000)]

    @model_validator(mode="after")
    def unique_members(self):
        if any(
            value.strip() != value or not value for value in (self.id, self.category)
        ):
            raise ValueError(
                "answer group ID and category must be nonblank and unpadded"
            )
        if len(set(self.members)) != len(self.members):
            raise ValueError(f"answer group {self.id}: members must be unique")
        return self


class AnswerPanel(StrictModel):
    schema_version: Literal[1]
    name: Label
    capability_panel: bool = False
    split: Literal["development", "final"] = "development"
    max_new_tokens: Annotated[int, Field(strict=True, ge=1, le=32)]
    items: Annotated[list[AnswerItem], Field(min_length=1, max_length=2000)]
    groups: Annotated[list[AnswerGroup], Field(max_length=2000)] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def distinct_ids(self):
        item_ids = {item.id for item in self.items}
        if len(item_ids) != len(self.items):
            raise ValueError("answer item IDs must be unique")
        if len({group.id for group in self.groups}) != len(self.groups):
            raise ValueError("answer group IDs must be unique")
        seen_groups = set()
        for group in self.groups:
            members = frozenset(group.members)
            unknown_members = members - item_ids
            if unknown_members:
                raise ValueError(
                    f"answer group {group.id}: unknown members: {', '.join(sorted(unknown_members))}"
                )
            key = (group.category, members)
            if key in seen_groups:
                raise ValueError(
                    f"answer group {group.id}: duplicate membership in category"
                )
            seen_groups.add(key)
        if self.capability_panel:
            unknown = {item.category for item in self.items} - CAPABILITY_IDS
            if unknown:
                raise ValueError(
                    f"unknown capability IDs: {', '.join(sorted(unknown))}"
                )
        return self


def read_answers(path: Path) -> tuple[AnswerPanel, str]:
    with path.open("rb") as stream:
        data = stream.read(_MAX_PANEL_BYTES + 1)
    if len(data) > _MAX_PANEL_BYTES:
        raise ValueError("answer declaration exceeds 4 MiB")
    raw = json.loads(data, object_pairs_hook=reject_duplicate_keys)
    return AnswerPanel.model_validate(raw), hashlib.sha256(data).hexdigest()


def _accuracy(correct: int, items: int) -> dict:
    """Wilson score interval over items, conditional on this checkpoint and panel."""
    rate = correct / items
    z = 1.959963984540054
    denominator = 1 + z**2 / items
    center = (rate + z**2 / (2 * items)) / denominator
    radius = z * math.sqrt(rate * (1 - rate) / items + z**2 / (4 * items**2))
    return {
        "accuracy": rate,
        "item_wilson_95": [
            max(0.0, (center - radius) / denominator),
            min(1.0, (center + radius) / denominator),
        ],
    }


def summarize_answer_rows(rows):
    return {
        "items": len(rows),
        "correct": sum(row["correct"] for row in rows),
        "valid_form": sum(row["normalized_answer"] is not None for row in rows),
        "length_limited": sum(row["finish_reason"] == "length" for row in rows),
        "completion_tokens": sum(row["completion_tokens"] for row in rows),
        "forward_input_positions": sum(row["forward_input_positions"] for row in rows),
    }


def _summarize_groups(groups: list[AnswerGroup], rows: list[dict]) -> dict:
    correctness = {row["id"]: row["correct"] for row in rows}
    scores = []
    categories = defaultdict(list)
    for group in groups:
        failures = [member for member in group.members if not correctness[member]]
        score = {
            "id": group.id,
            "category": group.category,
            "members": group.members,
            "incorrect_members": failures,
            "correct": not failures,
        }
        scores.append(score)
        categories[group.category].append(score)

    def aggregate(group_scores: list[dict]) -> dict:
        count = len(group_scores)
        hits = sum(score["correct"] for score in group_scores)
        return {"groups": count, "correct": hits, "accuracy": hits / count}

    return {
        "overall": aggregate(scores),
        "categories": {
            category: aggregate(subset)
            for category, subset in sorted(categories.items())
        },
        "items": scores,
    }


def receipt_engram_telemetry(answers: dict, condition: str) -> dict:
    """Project saved observer evidence without attributing another condition's work."""
    if "engram_telemetry" not in answers:
        return {
            "available": False,
            "reason": "answer receipt did not collect Engram telemetry",
        }
    telemetry = answers["engram_telemetry"]
    if not isinstance(telemetry, dict) or type(telemetry.get("available")) is not bool:
        raise ValueError("invalid Engram telemetry receipt")
    if telemetry["available"] and telemetry.get("condition") != condition:
        raise ValueError("Engram telemetry condition differs from the answer receipt")
    return telemetry


def score_answers(
    loaded: InferenceRun,
    panel: AnswerPanel,
    digest: str,
    *,
    engram_off: bool = False,
    engram_telemetry: bool = False,
    engram_lookup_latency: bool = False,
    local_lookup: tuple[LocalLookup, str] | None = None,
) -> dict:
    if local_lookup is not None and not panel.capability_panel:
        raise ValueError("local lookup requires a capability answer panel")
    if engram_telemetry or engram_lookup_latency:
        if not panel.capability_panel:
            raise ValueError("Engram telemetry requires a capability answer panel")
        from klab.model.engram_nvme import tiered_nvme_store_of
        from klab.model.engram_observation import EngramObservation, observe_engram
        from klab.model.transformer import DenseLM

        if isinstance(loaded.model, DenseLM) and loaded.config.model.memory == "ngram":
            observer = EngramObservation(
                tiered_nvme_store_of(loaded.model),
                measure_lookup_latency=engram_lookup_latency,
                backend=str(loaded.device).split(":", 1)[0],
            )
            with observe_engram(observer):
                report = score_answers(
                    loaded,
                    panel,
                    digest,
                    engram_off=engram_off,
                    local_lookup=local_lookup,
                )
            report["answers"]["engram_telemetry"] = observer.report(
                report["answers"]["lexical_engram"]
            )
        else:
            report = score_answers(
                loaded, panel, digest, engram_off=engram_off, local_lookup=local_lookup
            )
            report["answers"]["engram_telemetry"] = {
                "available": False,
                "reason": "checkpoint has no PyTorch lexical Engram observer",
            }
        return report
    if engram_off:
        from klab.model.transformer import DenseLM

        if not panel.capability_panel:
            raise ValueError("Engram bypass requires a capability answer panel")
        if (
            not isinstance(loaded.model, DenseLM)
            or loaded.config.model.memory != "ngram"
        ):
            raise ValueError("Engram bypass requires a PyTorch ngram memory checkpoint")
        original = loaded.model.bypass_engram
        loaded.model.bypass_engram = True
        try:
            return _score_answers(
                loaded,
                panel,
                digest,
                engram_condition="bypassed",
                local_lookup=local_lookup,
            )
        finally:
            loaded.model.bypass_engram = original
    condition = "enabled" if loaded.config.model.memory == "ngram" else "not_configured"
    return _score_answers(
        loaded, panel, digest, engram_condition=condition, local_lookup=local_lookup
    )


def _score_answers(
    loaded: InferenceRun,
    panel: AnswerPanel,
    digest: str,
    *,
    engram_condition: str,
    local_lookup: tuple[LocalLookup, str] | None = None,
) -> dict:
    tool_receipt = (
        lookup_receipt(*local_lookup, [item.id for item in panel.items])
        if local_lookup is not None
        else None
    )
    by_id = (
        {row["item_id"]: row for row in tool_receipt["requests"]}
        if tool_receipt
        else {}
    )
    results = []
    categories = defaultdict(list)
    kinds = defaultdict(list)
    for item in panel.items:
        prompt = (
            augmented_prompt(item.prompt, by_id[item.id])
            if tool_receipt is not None
            else item.prompt
        )
        try:
            response = generate_result(
                loaded.model,
                loaded.tokenizer,
                prompt,
                loaded.config.model.max_seq_len,
                panel.max_new_tokens,
                loaded.device,
                temperature=0,
                stop_sequences=("\n",),
                strict_context=True,
                engine=loaded.engine,
                accounting_label=f"answers:{loaded.identity['checkpoint_sha256']}:{digest}:{item.id}"
                + (
                    ":" + tool_receipt["execution_sha256"]
                    if tool_receipt is not None
                    else ""
                ),
            )
        except ValueError as error:
            raise ValueError(f"answer item {item.id}: {error}") from error
        text = response.text[len(prompt) :]
        answer = (
            _normalize(item.kind, text) if response.finish_reason == "stop" else None
        )
        row = {
            "id": item.id,
            "category": item.category,
            "kind": item.kind,
            "accepted": item.accepted,
            "response": text,
            "normalized_answer": answer,
            "correct": answer is not None
            and answer in {_normalize(item.kind, value) for value in item.accepted},
            "finish_reason": response.finish_reason,
            "prompt_tokens": response.prompt_tokens,
            "completion_tokens": response.completion_tokens,
            "forward_input_positions": response.forward_input_positions,
        }
        results.append(row)
        categories[item.category].append(row)
        kinds[item.kind].append(row)

    capability_report = {}
    if panel.capability_panel:
        capability_report = {
            "capability_registry_version": CAPABILITY_REGISTRY_VERSION,
            "split": panel.split,
            "evaluation_mode": "tool_assisted_answer"
            if tool_receipt
            else "weights_only_answer",
            **({"tool_execution": tool_receipt} if tool_receipt else {}),
            "lexical_engram": engram_condition,
            "capabilities": {
                key: {
                    **summarize_answer_rows(rows),
                    **_accuracy(sum(row["correct"] for row in rows), len(rows)),
                }
                for key, rows in sorted(categories.items())
            },
            "unmeasured_capabilities": sorted(CAPABILITY_IDS - categories.keys()),
        }
    return {
        "source": "standalone_answers",
        "identity": loaded.identity,
        "answers": {
            "name": panel.name,
            "sha256": digest,
            "protocol": "greedy_first_line_v1",
            "max_new_tokens": panel.max_new_tokens,
            "overall": summarize_answer_rows(results),
            "categories": {
                key: summarize_answer_rows(rows) for key, rows in categories.items()
            },
            "kinds": {key: summarize_answer_rows(rows) for key, rows in kinds.items()},
            "items": results,
            **(
                {"groups": _summarize_groups(panel.groups, results)}
                if panel.groups
                else {}
            ),
            **capability_report,
        },
    }
