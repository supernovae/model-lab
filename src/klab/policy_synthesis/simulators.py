"""Deterministic developer workflow simulators and their decision-program interface."""

from __future__ import annotations

import inspect
import json
import random
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from pydantic import Field, StrictBool, field_validator

from klab.canonical import canonical_digest, reject_duplicate_keys
from klab.config.models import StrictModel

Family = Literal["build_test", "targeted_rerun"]
Item = dict[str, bool]
MAX_PROGRAM_BYTES = 8192


class Rule(StrictModel):
    action: str
    where: dict[str, StrictBool] = Field(default_factory=dict, max_length=8)


class Program(StrictModel):
    rules: list[Rule] = Field(max_length=16)
    default: Rule


@dataclass(frozen=True)
class Simulator:
    goal: str
    actions: tuple[str, ...]
    fields: tuple[str, ...]


SIMULATORS: dict[Family, Simulator] = {
    "build_test": Simulator(
        "Build and test all packages.",
        ("build", "test", "stop"),
        ("ready", "built", "tested", "cached"),
    ),
    "targeted_rerun": Simulator(
        "Get all failing checks to pass.",
        ("repair", "rerun", "stop"),
        ("passed", "retryable", "repair_needed", "repaired"),
    ),
}


class Task(StrictModel):
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]{0,63}$")
    family: Family
    size: int = Field(ge=4, le=24)
    step_limit: int = Field(ge=1, le=128)
    development: list[int] = Field(min_length=1, max_length=16)
    heldout: list[int] = Field(min_length=1, max_length=64)

    @field_validator("development", "heldout")
    @classmethod
    def validate_seeds(cls, seeds: list[int]) -> list[int]:
        if any(not 0 <= seed < 2**32 for seed in seeds) or len(set(seeds)) != len(
            seeds
        ):
            raise ValueError("episode seeds must be distinct unsigned 32-bit values")
        return seeds


def layout(task: Task, seed: int) -> list[tuple]:
    rng = random.Random(seed)
    if task.family == "build_test":
        order = rng.sample(range(task.size), task.size)
        positions = {item: position for position, item in enumerate(order)}
        return [
            (
                tuple(
                    sorted(
                        rng.sample(
                            order[: positions[item]],
                            rng.randint(0, min(3, positions[item])),
                        )
                    )
                ),
                rng.random() < 0.25,
            )
            for item in range(task.size)
        ]
    # 0: already passing; 1: transient; 2: requires repair.
    faults = rng.choices((0, 1, 2), weights=(2, 3, 3), k=task.size)
    faults[rng.randrange(task.size)] = 1
    return [(fault,) for fault in faults]


def episode_digest(task: Task, seed: int) -> str:
    # Ignore budget and task labels: changing them does not make a layout fresh.
    return canonical_digest([task.family, layout(task, seed)])


def observe_build(graph: list[tuple], built: set[int], tested: set[int]) -> list[Item]:
    return [
        {
            "ready": all(parent in built for parent in parents),
            "built": index in built,
            "tested": index in tested,
            "cached": cached,
        }
        for index, (parents, cached) in enumerate(graph)
    ]


def build_step(
    items: list[Item], action: str, target: int, built: set[int], tested: set[int]
) -> str:
    item = items[target]
    if action == "build" and item["ready"] and not item["built"]:
        built.add(target)
        if item["cached"]:
            tested.add(target)
        return "built"
    if action == "test" and item["built"] and not item["tested"]:
        tested.add(target)
        return "passed"
    return "no progress"


def observe_rerun(
    faults: list[tuple], passed: set[int], repaired: set[int]
) -> list[Item]:
    return [
        {
            "passed": index in passed,
            "retryable": fault == 1,
            "repair_needed": fault == 2 and index not in repaired,
            "repaired": index in repaired,
        }
        for index, (fault,) in enumerate(faults)
    ]


def rerun_step(
    items: list[Item], action: str, target: int, passed: set[int], repaired: set[int]
) -> str:
    item = items[target]
    if item["passed"]:
        return "already passed"
    if action == "repair" and item["repair_needed"]:
        repaired.add(target)
        return "repaired"
    if action == "rerun" and (item["retryable"] or item["repaired"]):
        passed.add(target)
        return "passed"
    return "no progress"


def parse_program(raw: str, family: Family) -> Program:
    if len(raw.encode("utf-8")) > MAX_PROGRAM_BYTES:
        raise ValueError("program exceeds byte limit")
    try:
        program = Program.model_validate(
            json.loads(raw, object_pairs_hook=reject_duplicate_keys)
        )
    except ValueError, RecursionError:
        raise ValueError("expected a valid JSON decision program") from None
    simulator = SIMULATORS[family]
    for rule in [*program.rules, program.default]:
        if rule.action not in simulator.actions:
            raise ValueError("program action is outside the simulator interface")
        if set(rule.where) - set(simulator.fields) or (
            rule.action == "stop" and rule.where
        ):
            raise ValueError("program filter is outside the simulator interface")
    return program


def decide(program: Program, items: list[Item]) -> tuple[str, int | None]:
    for rule in [*program.rules, program.default]:
        if rule.action == "stop":
            break
        for index, item in enumerate(items):
            if all(item[field] == value for field, value in rule.where.items()):
                return rule.action, index
    return "stop", None


def run_episode(
    task: Task,
    seed: int,
    program: Program,
    *,
    on_action: Callable[[list[Item], str, int | None, int], None] | None = None,
) -> dict:
    return run_controller(
        task,
        seed,
        lambda items, _remaining: decide(program, items),
        on_action=on_action,
    )


def run_controller(
    task: Task,
    seed: int,
    choose: Callable[[list[Item], int], tuple[str, int | None]],
    *,
    on_action: Callable[[list[Item], str, int | None, int], None] | None = None,
) -> dict:
    world = layout(task, seed)
    if task.family == "build_test":
        primary: set[int] = set()
        completed: set[int] = set()

        def observe() -> list[Item]:
            return observe_build(world, primary, completed)

        def step(items: list[Item], action: str, target: int) -> str:
            return build_step(items, action, target, primary, completed)
    else:
        completed = {index for index, (fault,) in enumerate(world) if fault == 0}
        repaired: set[int] = set()

        def observe() -> list[Item]:
            return observe_rerun(world, completed, repaired)

        def step(items: list[Item], action: str, target: int) -> str:
            return rerun_step(items, action, target, completed, repaired)

    steps = 0
    last_decision = None
    while len(completed) < task.size and steps < task.step_limit:
        items = observe()
        action, target = choose(items, task.size - len(completed))
        if on_action is not None:
            on_action(items, action, target, task.size - len(completed))
        if target is None:
            break
        outcome = step(items, action, target)
        last_decision = {
            "action": action,
            "observation": items[target],
            "outcome": outcome,
        }
        steps += 1
    if on_action is not None and len(completed) == task.size:
        on_action(observe(), "stop", None, 0)
    return {
        "success": len(completed) == task.size,
        "steps": steps,
        "remaining": task.size - len(completed),
        "last_decision": last_decision,
    }


def readable_source(family: Family) -> str:
    functions = (
        (observe_build, build_step)
        if family == "build_test"
        else (observe_rerun, rerun_step)
    )
    ending = (
        "Build starts with empty built and tested sets; success means all items tested."
        if family == "build_test"
        else "Checks with fault 0 start passed, and the repaired set starts empty; success means all checks passed."
    )
    return "\n".join([*(inspect.getsource(function) for function in functions), ending])
