"""Distill verified policy programs into decisions on fresh simulator layouts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from klab.canonical import canonical_json
from klab.config.models import StrictModel
from klab.data.decisions import build_chat
from klab.decisions import LABELS, Decision
from klab.documents import read_document
from klab.policy_synthesis import simulators
from klab.policy_synthesis.study import simulator_digest, verify_collection


class PolicyDecisionStudy(StrictModel):
    policy_collection: Path
    condition: Literal["source", "interface"] = "source"
    attempt: Literal["first", "selected"] = "selected"
    teacher_seed: int = Field(ge=0, lt=2**32)
    decision_tasks: list[simulators.Task] = Field(min_length=1, max_length=64)
    loss_mode: Literal["assistant_only", "all_tokens"] = "assistant_only"
    sampling_seed: int = 1

    @model_validator(mode="after")
    def check_tasks(self) -> PolicyDecisionStudy:
        if len({task.id for task in self.decision_tasks}) != len(self.decision_tasks):
            raise ValueError("decision task IDs must be unique")
        for task in self.decision_tasks:
            if 2 * task.size + 1 > len(LABELS):
                raise ValueError("too many simulator actions for the decision readout")
            if set(task.development) & set(task.heldout):
                raise ValueError("training and validation seeds must differ")
        return self


def _programs(bundle: Path, receipt: dict, config: PolicyDecisionStudy) -> dict:
    with (bundle / "attempts.jsonl").open() as stream:
        rows = {}
        for line in stream:
            row = json.loads(line)
            if (
                "evaluation" in row
                and row["condition"] == config.condition
                and row["seed"] == config.teacher_seed
            ):
                rows[row["task"]] = row["evaluation"]
    programs = {}
    for task in receipt["protocol"]["tasks"]:
        result = rows.get(task["id"])
        if result is None:
            continue
        index = result["selected"] if config.attempt == "selected" else 0
        if index is None:
            continue
        attempt = result["attempts"][index]
        if attempt["error"] is None and all(
            row["success"] for row in attempt["development"]
        ):
            programs[task["id"]] = (
                task["family"],
                simulators.parse_program(attempt["raw"].strip(), task["family"]),
            )
    return programs


def _episode_decisions(
    task: simulators.Task, seed: int, program: simulators.Program
) -> list[Decision]:
    family = task.family
    episode = simulators.episode_digest(task, seed)
    simulator = simulators.SIMULATORS[family]
    action_text = {
        (action, target): f"{action} item {target + 1}"
        for action in simulator.actions
        if action != "stop"
        for target in range(task.size)
    }
    action_text["stop", None] = "stop"
    options = list(action_text.values())
    layout = simulators.layout(task, seed)
    if family == "build_test":
        layout_text = [
            {"dependencies": [p + 1 for p in dependencies], "cached": cached}
            for dependencies, cached in layout
        ]
    else:
        layout_text = [
            {
                "initial_status": (
                    "already passing",
                    "transient failure",
                    "requires repair",
                )[fault]
            }
            for (fault,) in layout
        ]
    rows = []

    def on_action(items, action, target, remaining):
        state = canonical_json(
            {
                "goal": simulator.goal,
                "items": [
                    {"item": index, **initial, **observed}
                    for index, (initial, observed) in enumerate(
                        zip(layout_text, items, strict=True), start=1
                    )
                ],
            }
        ).decode()
        index = options.index(action_text[action, target])
        rows.append(
            Decision(
                id=f"{episode}:{len(rows)}",
                group=episode,
                category=family,
                kind="choice",
                state=state,
                question="Which action should be taken next?",
                options=options,
                target=[float(i == index) for i in range(len(options))],
                complexity=max(1, remaining),
            )
        )

    result = simulators.run_episode(task, seed, program, on_action=on_action)
    return rows if result["success"] else []


def export_policy_decisions(
    config: PolicyDecisionStudy, bundle: Path, output: Path
) -> dict:
    receipt = verify_collection(bundle)
    if receipt["simulator_sha256"] != simulator_digest():
        raise ValueError("policy collection was made with different simulator code")
    programs = _programs(bundle, receipt, config)
    used = set(receipt["layouts"])
    splits = defaultdict(list)
    outcomes = defaultdict(dict)
    for task in config.decision_tasks:
        selected = programs.get(task.id)
        if not selected or selected[0] != task.family:
            raise ValueError(f"no development-verified policy for task {task.id!r}")
        for split, seeds in (("train", task.development), ("validation", task.heldout)):
            for seed in seeds:
                episode = simulators.episode_digest(task, seed)
                if episode in used:
                    raise ValueError(
                        f"reused simulator layout for task {task.id!r}, seed {seed}"
                    )
                used.add(episode)
                rows = _episode_decisions(task, seed, selected[1])
                splits[split].extend(rows)
                outcomes[split][episode] = len(rows)
    return build_chat(
        {split: splits[split] for split in ("train", "validation")},
        output,
        seed=config.sampling_seed,
        loss_mode=config.loss_mode,
        metadata={
            "policy_receipt_sha256": receipt["receipt_sha256"],
            "condition": config.condition,
            "attempt": config.attempt,
            "teacher_seed": config.teacher_seed,
            "episodes": outcomes,
            "complexity": "unfinished items, floored at one",
        },
    )


def register_policy_decisions(commands: argparse._SubParsersAction) -> None:
    parser = commands.add_parser(
        "policy-decisions",
        help="Distill a verified simulator policy into typed action decisions",
    )
    parser.add_argument("declaration", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.set_defaults(handler=_run)


def _run(args: argparse.Namespace) -> None:
    try:
        config = PolicyDecisionStudy.model_validate(read_document(args.declaration))
        bundle = args.declaration.parent / config.policy_collection
        receipt = export_policy_decisions(config, bundle, args.output)
    except (OSError, ValueError) as error:
        raise SystemExit(f"klab: {error}") from None
    print(json.dumps({**receipt, "output": str(args.output)}, indent=2))
