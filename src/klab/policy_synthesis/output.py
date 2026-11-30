"""Public decision-program decoding constraints and rejection diagnostics."""

from __future__ import annotations

import json
from typing import Literal

from klab.canonical import reject_duplicate_keys
from klab.policy_synthesis.simulators import SIMULATORS, Family

TeacherOutput = Literal["text", "json_object", "json_schema"]


def teacher_response_format(mode: TeacherOutput, family: Family) -> dict | None:
    if mode == "text":
        return None
    if mode == "json_object":
        return {"type": mode}
    simulator = SIMULATORS[family]

    def rule(actions: list[str], fields: tuple[str, ...]) -> dict:
        return {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": actions},
                "where": {
                    "type": "object",
                    "properties": {field: {"type": "boolean"} for field in fields},
                    "additionalProperties": False,
                },
            },
            "required": ["action"],
            "additionalProperties": False,
        }

    decision = {
        "anyOf": [
            rule(
                [action for action in simulator.actions if action != "stop"],
                simulator.fields,
            ),
            rule(["stop"], ()),
        ]
    }
    schema = {
        "type": "object",
        "properties": {
            "rules": {"type": "array", "items": decision, "maxItems": 16},
            "default": decision,
        },
        "required": ["rules", "default"],
        "additionalProperties": False,
    }
    return {
        "type": mode,
        "json_schema": {"name": f"{family}_program", "strict": True, "schema": schema},
    }


def program_error_code(raw: str, failure: ValueError) -> str:
    reason = {
        "program exceeds byte limit": "byte_limit",
        "program action is outside the simulator interface": "invalid_action",
        "program filter is outside the simulator interface": "invalid_filter",
    }.get(str(failure))
    if reason is not None:
        return reason
    if raw.lstrip().startswith("```"):
        return "markdown_fence"
    # Classify rejected JSON without changing the simulator or its artifact digest.
    try:
        json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    except ValueError, RecursionError:
        return "malformed_json"
    return "invalid_shape"
