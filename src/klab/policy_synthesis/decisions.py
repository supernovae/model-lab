"""Distill verified policy programs into decisions on fresh simulator layouts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from klab.canonical import canonical_digest, canonical_json
from klab.config.models import StrictModel
from klab.data.decisions import build_chat
from klab.decisions import LABELS, Decision, DecisionQuestion, DecisionReadout
from klab.documents import read_document
from klab.policy_synthesis import simulators
from klab.policy_synthesis.study import simulator_digest, verify_collection
from klab.training.manifest import sha256_file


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


def _actions(task: simulators.Task) -> dict[tuple[str, int | None], str]:
    actions = {
        (action, target): f"{action} item {target + 1}"
        for action in simulators.SIMULATORS[task.family].actions
        if action != "stop"
        for target in range(task.size)
    }
    actions["stop", None] = "stop"
    return actions


def _initial_state(task: simulators.Task, seed: int) -> list[dict]:
    layout = simulators.layout(task, seed)
    if task.family == "build_test":
        return [
            {"dependencies": [p + 1 for p in dependencies], "cached": cached}
            for dependencies, cached in layout
        ]
    return [
        {
            "initial_status": (
                "already passing",
                "transient failure",
                "requires repair",
            )[fault]
        }
        for (fault,) in layout
    ]


def _question(task, key, initial, items, options) -> DecisionQuestion:
    goal = simulators.SIMULATORS[task.family].goal
    state = canonical_json(
        {
            "goal": goal,
            "items": [
                {"item": index, **metadata, **observed}
                for index, (metadata, observed) in enumerate(
                    zip(initial, items, strict=True), start=1
                )
            ],
        }
    ).decode()
    return DecisionQuestion(
        id=key,
        kind="choice",
        state=state,
        question="Which action should be taken next?",
        options=options,
    )


def _episode_decisions(
    task: simulators.Task, seed: int, program: simulators.Program
) -> list[Decision]:
    episode = simulators.episode_digest(task, seed)
    actions = _actions(task)
    options = list(actions.values())
    initial = _initial_state(task, seed)
    rows = []

    def on_action(items, action, target, remaining):
        question = _question(task, f"{episode}:{len(rows)}", initial, items, options)
        index = options.index(actions[action, target])
        rows.append(
            Decision(
                **question.model_dump(),
                group=episode,
                category=task.family,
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
            "collection_layouts": receipt["layouts"],
            "condition": config.condition,
            "attempt": config.attempt,
            "teacher_seed": config.teacher_seed,
            "episodes": outcomes,
            "complexity": "unfinished items, floored at one",
        },
    )


class DecisionRollout(StrictModel):
    training_actions: Path
    rollout_tasks: list[simulators.Task] = Field(min_length=1, max_length=64)
    option_seed: int = Field(default=1, ge=0, lt=2**32)


def _rollout(readout, task, seed, episode, option_seed) -> dict:
    import random

    actions = _actions(task)
    keys = list(actions)
    options = list(actions.values())
    initial = _initial_state(task, seed)
    world = simulators.layout(task, seed)
    if task.family == "build_test":
        minimum_steps = task.size + sum(not cached for _, cached in world)
    else:
        minimum_steps = sum(fault for (fault,) in world)
    rng = random.Random(canonical_digest([option_seed, episode]))
    order = rng.sample(range(len(options)), k=len(options))
    forward_count = 0

    def choose(items, _remaining):
        nonlocal forward_count
        question = _question(task, episode, initial, items, options)
        values, _ = readout.log_probs(question, order)
        forward_count += 1
        pick = max(range(len(values)), key=values.__getitem__)
        return keys[order[pick]]

    result = simulators.run_controller(task, seed, choose)
    return {
        "task": task.id,
        "family": task.family,
        "seed": seed,
        "layout": episode,
        "minimum_steps": minimum_steps,
        "forward_passes": forward_count,
        **result,
    }


def score_rollouts(loaded, path: Path) -> dict:
    config = DecisionRollout.model_validate(read_document(path))
    bundle = path.parent / config.training_actions
    receipt = read_document(bundle / "receipt.json")
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if (
        receipt.get("format") != "klab-decision-chat-v1"
        or canonical_digest(body) != receipt.get("receipt_sha256")
        or not receipt.get("episodes")
    ):
        raise ValueError("rollouts require a verified simulator action receipt")
    for name in ("train.decisions.jsonl", "validation.decisions.jsonl"):
        if sha256_file(bundle / name) != receipt["outputs"].get(name):
            raise ValueError(f"training action bundle digest differs: {name}")
    seen = set(receipt.get("collection_layouts", ()))
    seen.update(episode for split in receipt["episodes"].values() for episode in split)
    tasks = {task.id for task in config.rollout_tasks}
    if len(tasks) != len(config.rollout_tasks):
        raise ValueError("rollout tasks must have unique IDs")
    prepared = []
    for task in config.rollout_tasks:
        if 2 * task.size + 1 > len(LABELS):
            raise ValueError("too many simulator actions for the decision readout")
        for seed in task.development + task.heldout:
            episode = simulators.episode_digest(task, seed)
            if episode in seen:
                raise ValueError(
                    f"rollout includes a reused simulator layout: {task.id}, seed {seed}"
                )
            seen.add(episode)
            prepared.append((task, seed, episode))
    readout = DecisionReadout(loaded)
    outcomes = [
        _rollout(readout, task, seed, episode, config.option_seed)
        for task, seed, episode in prepared
    ]

    def summarize(rows: list[dict]) -> dict:
        successful = [row for row in rows if row["success"]]
        return {
            "episodes": len(rows),
            "success_rate": len(successful) / len(rows),
            "mean_forward_passes": sum(row["forward_passes"] for row in rows)
            / len(rows),
            "mean_excess_success_steps": (
                sum(row["steps"] - row["minimum_steps"] for row in successful)
                / len(successful)
                if successful
                else None
            ),
        }

    return {
        "source": "decision_rollouts",
        "identity": loaded.identity,
        "rollouts": {
            "config": config.model_dump(mode="json"),
            "training_actions_sha256": receipt["receipt_sha256"],
            "overall": summarize(outcomes),
            "families": {
                family: summarize([row for row in outcomes if row["family"] == family])
                for family in sorted({row["family"] for row in outcomes})
            },
            "items": outcomes,
        },
    }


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
