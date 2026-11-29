"""Finite-state tool-call parser and JSON Schema validator for ``agentic_v1`` outputs."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.canonical import reject_duplicate_keys
from klab.tools.protocol import (
    IM_END,
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
)


@dataclass(frozen=True)
class ToolCall:
    """One parsed, structured assistant tool invocation."""

    id: str
    name: str
    arguments: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {"id": self.id, "name": self.name, "arguments": self.arguments}


@dataclass(frozen=True)
class ParsedAssistantTurn:
    """Structured view of one assistant completion."""

    reasoning: str | None
    tool_calls: tuple[ToolCall, ...]
    content: str
    think_leakage: bool = False
    invalid_tool_blocks: tuple[str, ...] = ()


_TAG_RE = re.compile(
    "|".join(
        re.escape(tag)
        for tag in (THINK_START, THINK_END, TOOL_CALL_START, TOOL_CALL_END, IM_END)
    )
)


def parse_assistant_output(text: str) -> ParsedAssistantTurn:
    """Parse reasoning, parallel tool calls, and prose without scanning inside think blocks.

    If ``<|tool_call_start|>`` appears inside an unclosed ``<|think_start|>`` block,
    it is NEVER executed as a tool call and ``think_leakage`` is flagged True.
    """
    state = "NORMAL"
    pos = 0
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    invalid_blocks: list[str] = []
    current_tool_parts: list[str] = []
    think_leakage = False

    for match in _TAG_RE.finditer(text):
        chunk = text[pos : match.start()]
        tag = match.group(0)
        pos = match.end()

        if state == "IN_THINK":
            if tag == THINK_END:
                reasoning_parts.append(chunk)
                state = "NORMAL"
            elif tag == TOOL_CALL_START:
                think_leakage = True
                reasoning_parts.append(chunk + tag)
            elif tag == IM_END:
                reasoning_parts.append(chunk)
                break
            else:
                reasoning_parts.append(chunk + tag)
            continue

        if state == "IN_TOOL":
            if tag == TOOL_CALL_END:
                current_tool_parts.append(chunk)
                raw_json = "".join(current_tool_parts).strip()
                current_tool_parts.clear()
                parsed = _parse_single_tool_json(raw_json, len(tool_calls))
                if parsed is None:
                    invalid_blocks.append(raw_json)
                else:
                    tool_calls.append(parsed)
                state = "NORMAL"
            elif tag == IM_END:
                current_tool_parts.append(chunk)
                invalid_blocks.append("".join(current_tool_parts).strip())
                current_tool_parts.clear()
                break
            else:
                current_tool_parts.append(chunk + tag)
            continue

        # state == "NORMAL"
        if chunk:
            content_parts.append(chunk)
        if tag == THINK_START:
            state = "IN_THINK"
        elif tag == TOOL_CALL_START:
            state = "IN_TOOL"
            current_tool_parts.clear()
        elif tag == IM_END:
            break
        elif tag in (THINK_END, TOOL_CALL_END):
            # Stranded closing marker outside its opening tag; keep ignored from prose.
            continue

    tail = text[pos:]
    if tail:
        if state == "IN_THINK":
            reasoning_parts.append(tail)
        elif state == "IN_TOOL":
            current_tool_parts.append(tail)
            invalid_blocks.append("".join(current_tool_parts).strip())
        else:
            content_parts.append(tail)

    reasoning = "".join(reasoning_parts).strip() if reasoning_parts else None
    content = "".join(content_parts).strip()
    return ParsedAssistantTurn(
        reasoning=reasoning or None,
        tool_calls=tuple(tool_calls),
        content=content,
        think_leakage=think_leakage,
        invalid_tool_blocks=tuple(invalid_blocks),
    )


def _parse_single_tool_json(raw: str, index: int) -> ToolCall | None:
    if not raw:
        return None
    try:
        obj = json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    fn = obj.get("function") if isinstance(obj.get("function"), dict) else obj
    name = fn.get("name")
    if not isinstance(name, str) or not name.strip():
        return None
    raw_args = fn.get("arguments", {})
    if isinstance(raw_args, str):
        try:
            raw_args = json.loads(raw_args, object_pairs_hook=reject_duplicate_keys)
        except ValueError:
            return None
    if not isinstance(raw_args, dict):
        return None
    raw_id = obj.get("id")
    call_id = (
        raw_id.strip()
        if isinstance(raw_id, str) and raw_id.strip()
        else f"call_{index}"
    )
    return ToolCall(id=call_id, name=name.strip(), arguments=raw_args)


def _tool_spec(tool: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Extract ``(name, parameters_schema)`` from OpenAI or MCP tool definitions."""
    fn = tool.get("function") if isinstance(tool.get("function"), dict) else tool
    name = str(fn.get("name", ""))
    params = fn.get("parameters") or fn.get("inputSchema") or {}
    if not isinstance(params, dict):
        params = {}
    return name, params


def _matches_json_type(value: Any, expected_type: str | list[str]) -> bool:
    if isinstance(expected_type, list):
        return any(_matches_json_type(value, t) for t in expected_type)
    if expected_type == "string":
        return isinstance(value, str)
    if expected_type == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected_type == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected_type == "boolean":
        return isinstance(value, bool)
    if expected_type == "array":
        return isinstance(value, list)
    if expected_type == "object":
        return isinstance(value, dict)
    if expected_type == "null":
        return value is None
    return True


def validate_tool_call_schema(
    call: ToolCall, tools: Sequence[dict[str, Any]]
) -> tuple[bool, str | None]:
    """Validate a parsed ``ToolCall`` against declared tool names and JSON Schemas."""
    specs = dict(_tool_spec(t) for t in tools)
    if call.name not in specs:
        return False, f"undeclared tool name: {call.name!r}"
    schema = specs[call.name]
    args = call.arguments
    if not isinstance(args, dict):
        return False, "tool arguments must be a JSON object"
    required = schema.get("required") or ()
    for req in required:
        if req not in args:
            return False, f"missing required argument {req!r} for tool {call.name!r}"
    properties = schema.get("properties") or {}
    if schema.get("additionalProperties") is False:
        unknown = set(args) - set(properties)
        if unknown:
            return (
                False,
                f"unexpected arguments {sorted(unknown)} for tool {call.name!r}",
            )
    for key, val in args.items():
        prop = properties.get(key)
        if not isinstance(prop, dict):
            continue
        expected_type = prop.get("type")
        if expected_type is not None and not _matches_json_type(val, expected_type):
            return (
                False,
                f"argument {key!r} has wrong type for tool {call.name!r} (expected {expected_type})",
            )
        if "enum" in prop and val not in prop["enum"]:
            return (
                False,
                f"argument {key!r}={val!r} not in enum {prop['enum']!r}",
            )
    return True, None


def load_tools_schema(path: Path) -> list[dict[str, Any]]:
    """Load a list of tool definitions from JSON or YAML (list or ``{"tools": [...]}``)."""
    import yaml

    raw_text = Path(path).read_text(encoding="utf-8")
    if Path(path).suffix.lower() == ".json":
        data = json.loads(raw_text, object_pairs_hook=reject_duplicate_keys)
    else:
        data = yaml.safe_load(raw_text)
    if isinstance(data, dict) and isinstance(data.get("tools"), list):
        data = data["tools"]
    if not isinstance(data, list) or not all(isinstance(t, dict) for t in data):
        raise ValueError(f"tools file must hold a list of tool objects: {path}")
    for idx, tool in enumerate(data):
        name, _ = _tool_spec(tool)
        if not name.strip():
            raise ValueError(f"tool {idx} in {path} is missing a nonblank name")
    return data
