"""Generate, score and retain source-grounded developer policy traces."""

from __future__ import annotations

import ipaddress
import json
import os
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlsplit

from pydantic import Field, field_validator, model_validator

from klab.canonical import canonical_digest, canonical_json
from klab.chat_template import BUILTIN
from klab.config.models import StrictModel
from klab.data.conversations import iter_rendered_conversations, render_conversation
from klab.documents import read_document
from klab.policy_synthesis import simulators
from klab.policy_synthesis.output import (
    TeacherOutput,
    program_error_code,
    teacher_response_format,
)
from klab.result_publication import sync_directory
from klab.safe_io import rename_noreplace, write_canonical_json
from klab.tools.protocol import strip_invisible_unicode_tags
from klab.training.manifest import sha256_file, source_identity

FORMAT = "klab_policy_synthesis_v1"
OUTPUTS = (
    "attempts.jsonl",
    "one-shot.jsonl",
    "revised.jsonl",
    "validation.jsonl",
    "excluded.jsonl",
)
SYSTEM = "You design deterministic controllers for simulated developer workflows."
POLICY_EFFORT = "none"
Chat = list[dict[str, str]]
Generate = Callable[[Chat, int], tuple[str, int, int]]
LIMIT_RESPONSE_BYTES = 128 * 1024


class Suite(StrictModel):
    tasks: list[simulators.Task] = Field(min_length=1, max_length=64)
    seeds: list[int] = Field(
        default_factory=lambda: [1, 2, 3], min_length=1, max_length=8
    )
    revisions: int = Field(2, ge=0, le=2)
    max_new_tokens: int = Field(512, ge=1, le=2048)

    @field_validator("seeds")
    @classmethod
    def validate_seeds(cls, seeds: list[int]) -> list[int]:
        return simulators.Task.validate_seeds(seeds)

    @model_validator(mode="after")
    def check_tasks(self) -> Suite:
        ids = {task.id for task in self.tasks}
        goals = {(task.family, task.size, task.step_limit) for task in self.tasks}
        if len(ids) != len(self.tasks) or len(goals) != len(self.tasks):
            raise ValueError("task IDs and workflow goals must be unique")
        layout_digests(self)
        return self


class Teacher(StrictModel):
    endpoint: str
    model: str = Field(min_length=1, max_length=256)
    revision: str = Field(pattern=r"^[a-f0-9]{40}$|^[a-f0-9]{64}$")
    temperature: float = Field(0.2, ge=0, le=2, allow_inf_nan=False)
    response_format: TeacherOutput = "text"

    @field_validator("endpoint")
    @classmethod
    def local_endpoint(cls, endpoint: str) -> str:
        url = urlsplit(endpoint)
        try:
            local = ipaddress.ip_address(url.hostname or "").is_loopback
        except ValueError:
            local = url.hostname == "localhost"
        if (
            url.scheme != "http"
            or not local
            or url.username is not None
            or url.query
            or url.fragment
            or not url.path.endswith("/chat/completions")
        ):
            raise ValueError(
                "teacher endpoint must be a local HTTP chat completions URL"
            )
        return endpoint


class Collection(Suite):
    teacher: Teacher
    validation_tasks: list[str] = Field(min_length=1)
    replay_train: Path | None = None
    replay_validation: Path | None = None

    @model_validator(mode="after")
    def check_splits(self) -> Collection:
        reserved = set(self.validation_tasks)
        tasks = {task.id for task in self.tasks}
        if len(reserved) != len(self.validation_tasks) or not reserved < tasks:
            raise ValueError(
                "reserve distinct validation task IDs and at least one training task"
            )
        if (self.replay_train is None) != (self.replay_validation is None):
            raise ValueError("replay requires separate train and validation inputs")
        if self.revisions == 0:
            raise ValueError("trace collection requires at least one revision")
        return self


def layout_digests(suite: Suite) -> set[str]:
    layouts: set[str] = set()
    for task in suite.tasks:
        if set(task.development) & set(task.heldout):
            raise ValueError(f"task {task.id} repeats an episode seed across splits")
        for seed in [*task.development, *task.heldout]:
            digest = simulators.episode_digest(task, seed)
            if digest in layouts:
                raise ValueError(f"task {task.id} repeats a simulator layout")
            layouts.add(digest)
    return layouts


def simulator_digest() -> str:
    return sha256_file(Path(simulators.__file__))


def load_collection(path: Path) -> Collection:
    config = Collection.model_validate(read_document(path))
    return config.model_copy(
        update={
            name: (path.parent / value).resolve()
            for name in ("replay_train", "replay_validation")
            if (value := getattr(config, name)) is not None
        }
    )


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # type: ignore[no-untyped-def]
        return None


def teacher_generator(
    teacher: Teacher, max_new_tokens: int, *, response_format: dict | None
) -> Generate:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect())

    def generate(messages: Chat, seed: int) -> tuple[str, int, int]:
        body = {
            "model": teacher.model,
            "messages": messages,
            "seed": seed,
            "max_tokens": max_new_tokens,
            "temperature": teacher.temperature,
        }
        if response_format is not None:
            body["response_format"] = response_format
        request = urllib.request.Request(
            teacher.endpoint,
            data=canonical_json(body),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with opener.open(request, timeout=120) as response:
                raw = response.read(LIMIT_RESPONSE_BYTES + 1)
            if len(raw) > LIMIT_RESPONSE_BYTES:
                raise ValueError("response exceeds byte limit")
            payload = json.loads(raw)
            text = payload["choices"][0]["message"]["content"]
            usage = payload["usage"]
            counts = usage["prompt_tokens"], usage["completion_tokens"]
            if payload["model"] != teacher.model:
                raise ValueError("response model differs from the declared teacher")
            if not isinstance(text, str) or any(
                type(count) is not int or count < 0 for count in counts
            ):
                raise ValueError("response lacks text or integer token accounting")
            if counts[1] > max_new_tokens:
                raise ValueError(
                    "teacher exceeded the declared completion token budget"
                )
        except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError(f"local policy teacher failed: {error}") from None
        return text, *counts

    return generate


def prompt(task: simulators.Task, *, with_source: bool) -> str:
    simulator = simulators.SIMULATORS[task.family]
    text = (
        f"{simulator.goal} You have {task.step_limit} actions for {task.size} items. "
        f"Allowed actions: {', '.join(simulator.actions)}. "
        f"Item observations have boolean fields: {', '.join(simulator.fields)}.\n"
        'Return only a JSON program: {"rules":[{"action":"ACTION","where":{"FIELD":true}}],'
        '"default":{"action":"stop"}}. At each step the first matching rule acts on the '
        "first matching item. Filters use boolean equality and all fields must match. "
        "An empty filter matches any item. The default is tried last. Stop ends the episode "
        "and has no filter. Use at most 16 rules. The same program runs on unseen layouts."
    )
    if with_source:
        text += "\n\nSimulator source and scoring:\n" + simulators.readable_source(
            task.family
        )
    return text


def _program_text(program: simulators.Program) -> str:
    return canonical_json(program.model_dump(mode="json")).decode()


def _episodes(
    task: simulators.Task, seeds: list[int], program: simulators.Program | None
) -> list[dict]:
    if program is None:
        return [
            {
                "success": False,
                "steps": 0,
                "remaining": task.size,
                "last_decision": None,
            }
            for _ in seeds
        ]
    return [simulators.run_episode(task, seed, program) for seed in seeds]


def _score(episodes: list[dict]) -> tuple[int, int]:
    return sum(episode["success"] for episode in episodes), -sum(
        episode["steps"] for episode in episodes
    )


def _feedback(row: dict) -> dict:
    if row["error"]:
        return {"invalid_program": row["error"]}
    episodes = row["development"]
    example = next(
        (episode for episode in episodes if not episode["success"]), episodes[0]
    )
    return {
        "successes": _score(episodes)[0],
        "episodes": len(episodes),
        "example": example,
    }


def _record(user: str, program: simulators.Program) -> dict:
    row = {
        "format_version": 2,
        "loss_mode": "assistant_only",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
            {
                "role": "assistant",
                "content": _program_text(program),
                "effort": POLICY_EFFORT,
            },
        ],
    }
    render_conversation(row, "policy synthesis", BUILTIN["agentic_v1"])
    return row


def _revision_context(raw: str) -> str:
    raw = strip_invisible_unicode_tags(raw.strip())
    # Quote prompt delimiters in teacher text before it enters a local chat record.
    escaped = raw.replace("<", "\\u003c").replace(">", "\\u003e")
    # A malformed completion can expand substantially during escaping. The
    # journal retains it in full, and revisions need just a diagnostic sample.
    return escaped[:512]


def synthesize(
    task: simulators.Task,
    *,
    seed: int,
    with_source: bool,
    revisions: int,
    generate: Generate,
    retain: Callable[[dict], None] = lambda _row: None,
) -> tuple[dict, list[dict | None]]:
    initial = prompt(task, with_source=with_source)
    user = initial
    previous = []
    attempts = []
    programs = []
    records = []
    for index in range(revisions + 1):
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ]
        started = time.monotonic()
        raw, input_tokens, output_tokens = generate(messages, seed)
        program = None
        error = None
        error_code = None
        try:
            program = simulators.parse_program(raw.strip(), task.family)
        except ValueError as failure:
            error = str(failure)
            error_code = program_error_code(raw, failure)
        development = _episodes(task, task.development, program)
        row = {
            "attempt": index,
            "prompt_sha256": canonical_digest(messages),
            "raw_sha256": canonical_digest(raw),
            "raw": raw,
            "program_sha256": canonical_digest(program.model_dump(mode="json"))
            if program
            else None,
            "error": error,
            "error_code": error_code,
            "development": development,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "wall_seconds": time.monotonic() - started,
        }
        attempts.append(row)
        programs.append(program)
        records.append(_record(user, program) if program else None)
        retain(row)
        previous.append(
            {
                "proposed_program": _program_text(program)
                if program
                else _revision_context(raw),
                "feedback": _feedback(row),
            }
        )
        user = (
            initial
            + "\n\nRevise using this development feedback.\n"
            + canonical_json(previous).decode()
        )

    valid = [index for index, row in enumerate(attempts) if row["error"] is None]
    chosen = max(
        valid, key=lambda index: _score(attempts[index]["development"]), default=None
    )
    for row, program in zip(attempts, programs, strict=True):
        started = time.monotonic()
        row["heldout"] = _episodes(task, task.heldout, program)
        row["wall_seconds"] += time.monotonic() - started
    return {"attempts": attempts, "selected": chosen}, records


def _aggregate(rows: list[dict]) -> dict:
    trials = [episode for row in rows for episode in row["heldout"]]
    successes, negative_steps = _score(trials)
    return {
        "programs": len(rows),
        "episodes": len(trials),
        "completion_rate": successes / len(trials),
        "invalid_program_rate": sum(row["error"] is not None for row in rows)
        / len(rows),
        "invalid_program_counts": dict(
            Counter(row["error_code"] for row in rows if row["error_code"] is not None)
        ),
        "heldout_steps": -negative_steps,
        "development_steps": sum(
            episode["steps"] for row in rows for episode in row["development"]
        ),
        "input_tokens": sum(row["input_tokens"] for row in rows),
        "output_tokens": sum(row["output_tokens"] for row in rows),
        "wall_seconds": sum(row["wall_seconds"] for row in rows),
    }


def summarize(results: list[dict], revisions: int) -> dict:
    selected = []
    for row in results:
        attempts = row["attempts"]
        chosen = row["selected"]
        winner = dict(attempts[chosen if chosen is not None else 0])
        for cost in ("input_tokens", "output_tokens", "wall_seconds"):
            winner[cost] = sum(attempt[cost] for attempt in attempts)
        winner["development"] = [
            episode for attempt in attempts for episode in attempt["development"]
        ]
        selected.append(winner)
    return {
        "attempts": [
            _aggregate([row["attempts"][index] for row in results])
            for index in range(revisions + 1)
        ],
        "selected": _aggregate(selected),
    }


def _trace_pair(result: dict, records: list[dict | None]) -> tuple[dict, dict] | None:
    attempts = result["attempts"]
    first = records[0]
    if first is None or not all(
        episode["success"] for episode in attempts[0]["development"]
    ):
        return None
    # Choose among passing revisions for the curriculum. The benchmark winner
    # can still be attempt zero if the revisions didn't improve its score.
    qualified = [
        index
        for index, row in enumerate(attempts[1:], start=1)
        if records[index] is not None
        and all(episode["success"] for episode in row["development"])
    ]
    if not qualified:
        return None
    best = max(qualified, key=lambda index: _score(attempts[index]["development"]))
    revised = records[best]
    assert revised is not None
    return first, revised


def _append(handle, row: dict) -> None:
    handle.write(canonical_json(row) + b"\n")
    handle.flush()


def _copy_replay(path: Path | None, target) -> None:
    if path is None:
        return
    with path.open("rb") as source:
        for raw, rendered in zip(
            source,
            iter_rendered_conversations(path, BUILTIN["agentic_v1"]),
            strict=True,
        ):
            if rendered.loss_mode != "assistant_only":
                raise ValueError(f"replay must use assistant_only supervision: {path}")
            target.write(raw.rstrip(b"\r\n") + b"\n")


def _write_chat(path: Path, rows: list[dict], replay: Path | None) -> None:
    with path.open("xb") as handle:
        for row in rows:
            _append(handle, row)
        _copy_replay(replay, handle)
        handle.flush()
        os.fsync(handle.fileno())


def collect(config: Collection, output: Path) -> dict:
    """Collect both paired conditions and publish an independently verified bundle."""
    started = time.monotonic()
    if (
        config.replay_train
        and config.replay_validation
        and sha256_file(config.replay_train) == sha256_file(config.replay_validation)
    ):
        raise ValueError("replay train and validation must be distinct")
    if output.exists():
        raise FileExistsError(f"policy synthesis output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f".{output.name}.incomplete")
    staging.mkdir()
    response_formats = {
        family: teacher_response_format(config.teacher.response_format, family)
        for family in sorted({task.family for task in config.tasks})
    }
    generators = {
        family: teacher_generator(
            config.teacher, config.max_new_tokens, response_format=response_format
        )
        for family, response_format in response_formats.items()
    }
    protocol = config.model_dump(
        mode="json", exclude={"replay_train", "replay_validation"}
    )
    identity = {
        "format": FORMAT,
        "protocol": protocol,
        "response_formats": response_formats,
        "layouts": sorted(layout_digests(config)),
        "simulator_sha256": simulator_digest(),
        "source_sha256": source_identity()["sha256"],
        "replay": {
            split: sha256_file(path) if path is not None else None
            for split, path in (
                ("train", config.replay_train),
                ("validation", config.replay_validation),
            )
        },
    }
    write_canonical_json(staging / "study.json", identity, exclusive=True)
    pairs = {}
    results = {"source": [], "interface": []}
    with (staging / "attempts.jsonl").open("xb") as journal:
        try:
            for task in config.tasks:
                for seed in config.seeds:
                    for condition, runs in results.items():
                        context = {
                            "task": task.id,
                            "family": task.family,
                            "seed": seed,
                            "condition": condition,
                        }

                        def retain(row: dict, context: dict = context) -> None:
                            _append(journal, {**context, "development_attempt": row})

                        result, records = synthesize(
                            task,
                            seed=seed,
                            with_source=condition == "source",
                            revisions=config.revisions,
                            generate=generators[task.family],
                            retain=retain,
                        )
                        _append(journal, {**context, "evaluation": result})
                        runs.append({**context, **result})
                        if (
                            condition == "source"
                            and task.id not in pairs
                            and (pair := _trace_pair(result, records))
                        ):
                            pairs[task.id] = pair
        except (Exception, KeyboardInterrupt) as error:
            _append(
                journal,
                {
                    "status": "interrupted"
                    if isinstance(error, KeyboardInterrupt)
                    else "failed",
                    "error": str(error),
                },
            )
            raise
        finally:
            journal.flush()
            os.fsync(journal.fileno())

    validation = [
        pair[0] for task_id, pair in pairs.items() if task_id in config.validation_tasks
    ]
    train = [
        pair
        for task_id, pair in pairs.items()
        if task_id not in config.validation_tasks
    ]
    excluded = [
        {"task": task.id, "reason": "no paired verified source traces"}
        for task in config.tasks
        if task.id not in pairs
    ]
    _write_chat(
        staging / "one-shot.jsonl", [pair[0] for pair in train], config.replay_train
    )
    _write_chat(
        staging / "revised.jsonl", [pair[1] for pair in train], config.replay_train
    )
    _write_chat(staging / "validation.jsonl", validation, config.replay_validation)
    # Refuse input bytes changing while generating the paired files.
    for split, path in (
        ("train", config.replay_train),
        ("validation", config.replay_validation),
    ):
        if path is not None and sha256_file(path) != identity["replay"][split]:
            raise ValueError(f"{split} replay changed during policy synthesis")
    _write_chat(staging / "excluded.jsonl", excluded, None)

    families = {task.family for task in config.tasks}
    body = {
        **identity,
        "metrics": {
            condition: {
                "overall": summarize(runs, config.revisions),
                "by_seed": {
                    str(seed): summarize(
                        [row for row in runs if row["seed"] == seed], config.revisions
                    )
                    for seed in config.seeds
                },
                "by_family": {
                    family: summarize(
                        [row for row in runs if row["family"] == family],
                        config.revisions,
                    )
                    for family in sorted(families)
                },
            }
            for condition, runs in results.items()
        },
        "trace_pairs": len(train),
        "changed_program_pairs": sum(
            first["messages"][-1] != revised["messages"][-1] for first, revised in train
        ),
        "validation_traces": len(validation),
        "training_inputs_ready": bool(train and validation),
        "collection_wall_seconds": time.monotonic() - started,
        "outputs": {
            name: sha256_file(staging / name) for name in (*OUTPUTS, "study.json")
        },
    }
    receipt = {**body, "receipt_sha256": canonical_digest(body)}
    write_canonical_json(staging / "receipt.json", receipt, exclusive=True)
    verify_collection(staging)
    sync_directory(staging)
    rename_noreplace(staging, output)
    sync_directory(output.parent)
    return receipt


def verify_collection(output: Path) -> dict:
    path = output / "receipt.json"
    receipt = read_document(path)
    body = {key: value for key, value in receipt.items() if key != "receipt_sha256"}
    if receipt.get("format") != FORMAT or receipt.get(
        "receipt_sha256"
    ) != canonical_digest(body):
        raise ValueError(f"invalid policy synthesis receipt: {path}")
    outputs = receipt.get("outputs")
    if not isinstance(outputs, dict) or set(outputs) != {*OUTPUTS, "study.json"}:
        raise ValueError(f"invalid policy synthesis output inventory: {path}")
    for name, digest in outputs.items():
        if sha256_file(output / name) != digest:
            raise ValueError(f"policy synthesis output digest differs: {output / name}")
    return receipt
