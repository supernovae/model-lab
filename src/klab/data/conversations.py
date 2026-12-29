"""Strict streaming reader for licensed local chat corpora."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from klab.canonical import reject_duplicate_keys
from klab.chat_template import PLAIN, ChatTemplate
from klab.evaluation.chat import ChatMessage, format_chat_prompt
from klab.tools.protocol import (
    EFFORT_LEVELS,
    EFFORT_TOKENS,
    IM_END,
    IM_START,
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_TOOL_UNTRUSTED,
    ROLE_USER,
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
    TOOL_RESPONSE_END,
    TOOL_RESPONSE_START,
    TOOLS_END,
    TOOLS_START,
    canonical_tool_schema_json,
    strip_invisible_unicode_tags,
)


@dataclass(frozen=True)
class ConversationSegment:
    """One contiguous text slice with its role ID, supervision flag, and trust level."""

    text: str
    role_id: int
    supervised: bool
    untrusted_literal: bool = False


@dataclass(frozen=True)
class RenderedConversation:
    """Rendered corpus document and character spans which receive chat loss."""

    text: str
    supervision_spans: tuple[tuple[int, int], ...]
    loss_mode: str
    segments: tuple[ConversationSegment, ...] = ()
    decision_target: tuple[float, ...] | None = None
    decision_weight: float = 1.0


@dataclass(frozen=True)
class RenderedPair:
    """One preference record: a shared prompt and its two candidate replies."""

    prompt: str
    chosen: str
    rejected: str


class ConversationRecordError(ValueError):
    """A malformed row with a detail that can be reported at a global line number."""

    detail: str


def _error(path: Path, line_number: int, detail: str) -> ConversationRecordError:
    error = ConversationRecordError(f"{path}:{line_number}: {detail}")
    error.detail = detail
    return error


def _nonblank_string(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _canonical_tool_calls(
    value: object, path: Path, line_number: int, index: int
) -> str:
    if not isinstance(value, list) or not value:
        raise _error(path, line_number, f"message {index} tool_calls must be nonempty")
    calls: list[dict[str, object]] = []
    for call_index, call in enumerate(value):
        if not isinstance(call, dict) or set(call) != {"id", "name", "arguments"}:
            raise _error(
                path,
                line_number,
                f"message {index} tool call {call_index} has invalid keys",
            )
        if not _nonblank_string(call["id"]) or not _nonblank_string(call["name"]):
            raise _error(
                path,
                line_number,
                f"message {index} tool call {call_index} needs id and name",
            )
        arguments = call["arguments"]
        if not isinstance(arguments, dict):
            raise _error(
                path,
                line_number,
                f"message {index} tool call {call_index} arguments must be an object",
            )
        try:
            encoded = json.dumps(
                call,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        except (TypeError, ValueError) as error:
            raise _error(
                path,
                line_number,
                f"message {index} tool call {call_index} is not canonical JSON: {error}",
            ) from error
        # json.dumps accepts non-string mapping keys; canonical JSON does not.
        if json.loads(encoded, object_pairs_hook=reject_duplicate_keys) != call:
            raise _error(
                path,
                line_number,
                f"message {index} tool call {call_index} is not canonical JSON",
            )
        calls.append(call)
    ids = [str(call["id"]) for call in calls]
    if len(ids) != len(set(ids)):
        raise _error(path, line_number, f"message {index} has duplicate tool call IDs")
    return json.dumps(
        calls,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _v1_document(
    record: object, path: Path, line_number: int, template: ChatTemplate
) -> RenderedConversation:
    if not isinstance(record, dict) or set(record) != {"messages"}:
        raise _error(path, line_number, "record must contain only messages")
    messages = record["messages"]
    if not isinstance(messages, list):
        raise _error(path, line_number, "messages must be an array")
    parsed: list[ChatMessage] = []
    system: str | None = None
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or set(message) != {"role", "content"}:
            raise _error(
                path, line_number, f"message {index} must contain only role and content"
            )
        role, content = message["role"], message["content"]
        if not isinstance(role, str) or role not in {"system", "user", "assistant"}:
            raise _error(path, line_number, f"message {index} has unsupported role")
        if not _nonblank_string(content):
            raise _error(
                path, line_number, f"message {index} content must not be blank"
            )
        if role == "system":
            if index != 0:
                raise _error(path, line_number, "system message is allowed only first")
            system = content
        else:
            parsed.append(ChatMessage(role, content))
    if len(parsed) < 2 or len(parsed) % 2:
        raise _error(
            path, line_number, "conversation requires complete user/assistant pairs"
        )
    for index in range(0, len(parsed), 2):
        if parsed[index].role != "user" or parsed[index + 1].role != "assistant":
            raise _error(
                path, line_number, "messages must alternate user then assistant"
            )
    history: list[ChatMessage] = []
    document = ""
    for index in range(0, len(parsed), 2):
        user, assistant = parsed[index : index + 2]
        prompt = format_chat_prompt(
            history, user.content, system=system, template=template
        )
        if document and not prompt.startswith(document):
            raise AssertionError("chat transcript rendering is not append-only")
        document = (
            f"{prompt}{template.answer_lead}{assistant.content.strip()}"
            f"{template.answer_tail}"
        )
        history.extend((user, assistant))
    return RenderedConversation(document, ((0, len(document)),), "all_tokens")


def _validate_tools(
    value: object, path: Path, line_number: int
) -> list[dict[str, object]]:
    if not isinstance(value, list) or not value:
        raise _error(path, line_number, "tools must be a nonempty array")
    validated: list[dict[str, object]] = []
    for idx, item in enumerate(value):
        if not isinstance(item, dict):
            raise _error(path, line_number, f"tool {idx} must be an object")
        try:
            encoded = json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            if json.loads(encoded, object_pairs_hook=reject_duplicate_keys) != item:
                raise ValueError("non-canonical JSON")
        except (TypeError, ValueError) as error:
            raise _error(
                path, line_number, f"tool {idx} is not canonical JSON: {error}"
            ) from error
        validated.append(item)
    return validated


def _agentic_v2_document(
    record: dict[str, object],
    path: Path,
    line_number: int,
    template: ChatTemplate,
    tools: list[dict[str, object]] | None,
) -> RenderedConversation:
    """Render an agentic_v1 conversation with atomic control tokens, STI safety, and role IDs."""
    loss_mode = str(record["loss_mode"])
    messages = record["messages"]
    assert isinstance(messages, list)
    supervise_all = loss_mode == "all_tokens"
    segments: list[ConversationSegment] = []
    spans: list[tuple[int, int]] = []
    rendered_parts: list[str] = []
    cursor = 0

    def emit(
        text: str,
        *,
        role_id: int,
        supervised: bool,
        untrusted_literal: bool = False,
    ) -> None:
        nonlocal cursor
        if not text:
            return
        eff_sup = True if supervise_all else supervised
        start = cursor
        rendered_parts.append(text)
        cursor += len(text)
        segments.append(
            ConversationSegment(
                text=text,
                role_id=role_id,
                supervised=eff_sup,
                untrusted_literal=untrusted_literal,
            )
        )
        if eff_sup:
            if spans and spans[-1][1] == start:
                spans[-1] = (spans[-1][0], cursor)
            else:
                spans.append((start, cursor))

    system_text: str | None = None
    msg_start = 0
    if (
        messages
        and isinstance(messages[0], dict)
        and messages[0].get("role") == "system"
    ):
        sys_msg = messages[0]
        if set(sys_msg) != {"role", "content"} or not _nonblank_string(
            sys_msg.get("content")
        ):
            raise _error(
                path,
                line_number,
                "system message is allowed only first with nonblank content",
            )
        system_text = str(sys_msg["content"]).strip()
        msg_start = 1

    if system_text is not None or tools is not None:
        emit(f"{IM_START}system\n", role_id=ROLE_SYSTEM, supervised=False)
        if system_text is not None:
            emit(system_text, role_id=ROLE_SYSTEM, supervised=False)
        if tools is not None:
            if system_text is not None:
                emit("\n", role_id=ROLE_SYSTEM, supervised=False)
            emit(
                f"{TOOLS_START}{canonical_tool_schema_json(tools)}{TOOLS_END}",
                role_id=ROLE_SYSTEM,
                supervised=False,
            )
        emit(f"{IM_END}\n", role_id=ROLE_SYSTEM, supervised=False)

    pending: list[tuple[str, str]] = []
    seen_call_ids: set[str] = set()
    expect_user = True
    had_exchange = False

    for index, message in enumerate(messages[msg_start:], start=msg_start):
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise _error(
                path, line_number, f"message {index} must be an object with a role"
            )
        role = message["role"]
        if role == "system":
            raise _error(
                path,
                line_number,
                "system message is allowed only first with nonblank content",
            )
        if role == "user":
            if (
                pending
                or not expect_user
                or set(message) != {"role", "content"}
                or not _nonblank_string(message.get("content"))
            ):
                raise _error(
                    path, line_number, f"message {index} is not a complete user turn"
                )
            user_body = strip_invisible_unicode_tags(str(message["content"])).strip()
            if not user_body:
                raise _error(
                    path,
                    line_number,
                    f"message {index} user content blank after sanitization",
                )
            emit(f"{IM_START}user\n", role_id=ROLE_USER, supervised=False)
            emit(
                user_body,
                role_id=ROLE_USER,
                supervised=False,
                untrusted_literal=True,
            )
            emit(f"{IM_END}\n", role_id=ROLE_USER, supervised=False)
            expect_user = False
            continue
        if role == "assistant":
            allowed_keys = {
                "role",
                "content",
                "tool_calls",
                "reasoning_content",
                "effort",
            }
            if expect_user or pending or not set(message).issubset(allowed_keys):
                raise _error(
                    path,
                    line_number,
                    f"message {index} is not an expected assistant turn",
                )
            calls = message.get("tool_calls")
            content = message.get("content")
            reasoning = message.get("reasoning_content")
            effort = message.get("effort")
            if effort is not None and (
                not isinstance(effort, str) or effort not in EFFORT_LEVELS
            ):
                raise _error(
                    path,
                    line_number,
                    f"message {index} effort must be one of {EFFORT_LEVELS}",
                )
            if reasoning is not None and not isinstance(reasoning, str):
                raise _error(
                    path,
                    line_number,
                    f"message {index} reasoning_content must be a string",
                )
            if content is not None and not isinstance(content, str):
                raise _error(
                    path,
                    line_number,
                    f"message {index} content must be a string or null",
                )
            header = f"{IM_START}assistant\n"
            if isinstance(effort, str):
                header += EFFORT_TOKENS[effort]
            emit(header, role_id=ROLE_ASSISTANT, supervised=False)
            if isinstance(reasoning, str) and reasoning.strip():
                emit(
                    f"{THINK_START}{reasoning.strip()}{THINK_END}",
                    role_id=ROLE_ASSISTANT,
                    supervised=True,
                )
            if calls is not None:
                # Validate canonical tool calls and serialize each parallel call atomically.
                _canonical_tool_calls(calls, path, line_number, index)
                call_pairs: list[tuple[str, str]] = []
                for call in calls:  # type: ignore[union-attr]
                    cid = str(call["id"])
                    cname = str(call["name"])
                    if cid in seen_call_ids:
                        raise _error(
                            path, line_number, f"message {index} reuses a tool call ID"
                        )
                    seen_call_ids.add(cid)
                    call_pairs.append((cid, cname))
                    call_json = json.dumps(
                        {"arguments": call["arguments"], "id": cid, "name": cname},
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                    emit(
                        f"{TOOL_CALL_START}{call_json}{TOOL_CALL_END}",
                        role_id=ROLE_ASSISTANT,
                        supervised=True,
                    )
                if isinstance(content, str) and content.strip():
                    emit(content.strip(), role_id=ROLE_ASSISTANT, supervised=True)
                emit(IM_END, role_id=ROLE_ASSISTANT, supervised=True)
                emit("\n", role_id=ROLE_ASSISTANT, supervised=False)
                pending = call_pairs
                had_exchange = True
                continue
            if not _nonblank_string(content):
                raise _error(
                    path,
                    line_number,
                    f"message {index} final assistant answer must have nonblank content",
                )
            emit(str(content).strip(), role_id=ROLE_ASSISTANT, supervised=True)
            emit(IM_END, role_id=ROLE_ASSISTANT, supervised=True)
            emit("\n", role_id=ROLE_ASSISTANT, supervised=False)
            expect_user = True
            had_exchange = True
            continue
        if role == "tool":
            allowed_tool_keys = {"role", "tool_call_id", "content", "name"}
            if (
                not pending
                or not set(message).issubset(allowed_tool_keys)
                or not {"role", "tool_call_id", "content"}.issubset(message)
                or not _nonblank_string(message.get("tool_call_id"))
                or not _nonblank_string(message.get("content"))
            ):
                raise _error(
                    path,
                    line_number,
                    f"message {index} is not a valid pending tool result",
                )
            call_id = str(message["tool_call_id"])
            expected_id, expected_name = pending[0]
            if call_id != expected_id:
                raise _error(
                    path,
                    line_number,
                    f"message {index} tool results must match pending calls in order",
                )
            pending.pop(0)
            tool_name = str(message.get("name") or expected_name)
            tool_content = strip_invisible_unicode_tags(str(message["content"])).strip()
            payload = json.dumps(
                {"content": tool_content, "id": call_id, "name": tool_name},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            emit(
                f"{IM_START}tool\n{TOOL_RESPONSE_START}",
                role_id=ROLE_TOOL_UNTRUSTED,
                supervised=False,
            )
            emit(
                payload,
                role_id=ROLE_TOOL_UNTRUSTED,
                supervised=False,
                untrusted_literal=True,
            )
            emit(
                f"{TOOL_RESPONSE_END}{IM_END}\n",
                role_id=ROLE_TOOL_UNTRUSTED,
                supervised=False,
            )
            continue
        raise _error(path, line_number, f"message {index} has unsupported role")

    if messages[-1].get("role") != "assistant":
        raise _error(
            path,
            line_number,
            "conversation must end with an assistant turn",
        )
    if not had_exchange:
        raise _error(
            path,
            line_number,
            "conversation requires at least one user/assistant exchange",
        )
    rendered = "".join(rendered_parts)
    return RenderedConversation(
        rendered,
        tuple(spans) if loss_mode == "assistant_only" else ((0, len(rendered)),),
        loss_mode,
        tuple(segments),
    )


def _validate_decision_target_values(
    record: dict[str, object],
    reply: str,
    path: Path,
    line_number: int,
) -> tuple[tuple[float, ...], float]:
    import math
    import string

    raw_target = record.get("decision_target")
    if not isinstance(raw_target, list) or not 2 <= len(raw_target) <= len(
        string.ascii_uppercase
    ):
        raise _error(
            path,
            line_number,
            "decision_kl requires decision_target with 2..26 option probabilities",
        )
    target: list[float] = []
    for item in raw_target:
        if (
            isinstance(item, bool)
            or not isinstance(item, (int, float))
            or not math.isfinite(float(item))
            or not 0.0 <= float(item) <= 1.0
        ):
            raise _error(
                path,
                line_number,
                "decision_target entries must be finite probabilities in [0, 1]",
            )
        target.append(float(item))
    if not math.isclose(sum(target), 1.0, abs_tol=1e-6):
        raise _error(path, line_number, "decision_target probabilities must sum to 1")
    raw_weight = record.get("decision_weight", 1.0)
    if (
        isinstance(raw_weight, bool)
        or not isinstance(raw_weight, (int, float))
        or not math.isfinite(float(raw_weight))
        or not 0.0 < float(raw_weight) <= 100.0
    ):
        raise _error(
            path, line_number, "decision_weight must be a finite number in (0, 100]"
        )
    if reply not in set(string.ascii_uppercase[: len(target)]):
        raise _error(
            path,
            line_number,
            "decision_kl target must be a legal option label A..Z",
        )
    return tuple(target), float(raw_weight)


def _validate_decision_v2(
    record: dict[str, object],
    messages: list[object],
    path: Path,
    line_number: int,
) -> tuple[tuple[float, ...], float]:
    assistant_turns = [
        m for m in messages if isinstance(m, dict) and m.get("role") == "assistant"
    ]
    if (
        len(assistant_turns) != 1
        or not isinstance(messages[-1], dict)
        or (messages[-1].get("role") != "assistant")
    ):
        raise _error(
            path,
            line_number,
            "decision_kl requires a single terminal assistant label turn",
        )
    reply = str(assistant_turns[0].get("content", "")).strip()
    return _validate_decision_target_values(record, reply, path, line_number)


def _transducer_v2_document(
    record: dict[str, object],
    path: Path,
    line_number: int,
    template: ChatTemplate,
) -> RenderedConversation:
    """Render a zero-identity ``prompt``/``target`` v2 record without persona roles."""
    allowed = {
        "format_version",
        "loss_mode",
        "prompt",
        "target",
        "decision_target",
        "decision_weight",
    }
    if (
        not {"format_version", "loss_mode", "prompt", "target"}.issubset(record)
        or not set(record).issubset(allowed)
        or type(record["format_version"]) is not int
        or record["format_version"] != 2
    ):
        raise _error(
            path,
            line_number,
            "transducer v2 record must contain format_version=2, loss_mode, prompt, and target",
        )
    loss_mode = record["loss_mode"]
    if not isinstance(loss_mode, str) or loss_mode not in {
        "target_only",
        "all_tokens",
        "decision_kl",
    }:
        raise _error(
            path,
            line_number,
            "transducer v2 loss_mode must be target_only, all_tokens, or decision_kl",
        )
    prompt = record["prompt"]
    target = record["target"]
    if not isinstance(prompt, str) or (
        loss_mode != "all_tokens" and not prompt.strip()
    ):
        raise _error(path, line_number, "transducer prompt must be a nonblank string")
    if not isinstance(target, str) or not target.strip():
        raise _error(path, line_number, "transducer target must be a nonblank string")
    # Explicit full-text records can supervise the prompt. Compiler-generated
    # lexical replay always uses target_only and leaves its lead-in unscored.
    if loss_mode in {"target_only", "all_tokens"}:
        if "decision_target" in record or "decision_weight" in record:
            raise _error(
                path,
                line_number,
                "decision_target and decision_weight require loss_mode=decision_kl",
            )
        rendered = f"{prompt}{target}"
        spans = (
            ((0, len(rendered)),)
            if loss_mode == "all_tokens"
            else ((len(prompt), len(rendered)),)
        )
        return RenderedConversation(
            rendered,
            spans,
            loss_mode,
        )
    if template.name != "waymark_gate_v1":
        raise _error(
            path,
            line_number,
            "transducer decision_kl requires chat_template=waymark_gate_v1",
        )
    if not prompt.endswith(template.generation_prompt):
        raise _error(
            path,
            line_number,
            f"waymark_gate_v1 prompt must end with {template.generation_prompt!r}",
        )
    label = target.strip()
    decision_target, decision_weight = _validate_decision_target_values(
        record, label, path, line_number
    )
    rendered = f"{prompt}{label}{template.answer_tail}"
    return RenderedConversation(
        rendered,
        ((len(prompt), len(prompt) + len(label)),),
        "decision_kl",
        decision_target=decision_target,
        decision_weight=decision_weight,
    )


def _v2_document(
    record: dict[str, object],
    path: Path,
    line_number: int,
    template: ChatTemplate = PLAIN,
) -> RenderedConversation:
    if "prompt" in record or "target" in record:
        return _transducer_v2_document(record, path, line_number, template)
    allowed_top = {
        "format_version",
        "loss_mode",
        "messages",
        "tools",
        "decision_target",
        "decision_weight",
    }
    required_top = {"format_version", "loss_mode", "messages"}
    if (
        not required_top.issubset(record)
        or not set(record).issubset(allowed_top)
        or type(record["format_version"]) is not int
        or record["format_version"] != 2
    ):
        raise _error(
            path,
            line_number,
            "v2 record must contain format_version=2, loss_mode, and messages",
        )
    loss_mode = record["loss_mode"]
    if not isinstance(loss_mode, str) or loss_mode not in {
        "assistant_only",
        "all_tokens",
        "decision_kl",
    }:
        raise _error(
            path,
            line_number,
            "v2 loss_mode must be assistant_only, all_tokens, or decision_kl",
        )
    if loss_mode != "decision_kl" and (
        "decision_target" in record or "decision_weight" in record
    ):
        raise _error(
            path,
            line_number,
            "decision_target and decision_weight require loss_mode=decision_kl",
        )
    messages = record["messages"]
    if not isinstance(messages, list):
        raise _error(path, line_number, "messages must be an array")
    tools = (
        _validate_tools(record["tools"], path, line_number)
        if "tools" in record and record["tools"] is not None
        else None
    )
    decision_target: tuple[float, ...] | None = None
    decision_weight = 1.0
    if loss_mode == "decision_kl":
        if tools is not None or template.name != "chatml":
            raise _error(
                path,
                line_number,
                "decision_kl requires chat_template=chatml without tools",
            )
        decision_target, decision_weight = _validate_decision_v2(
            record, messages, path, line_number
        )
    has_agentic_fields = any(
        isinstance(m, dict) and ("reasoning_content" in m or "effort" in m)
        for m in messages
    )
    if template.name == "agentic_v1" or tools is not None or has_agentic_fields:
        return _agentic_v2_document(record, path, line_number, template, tools)
    system: str | None = None
    rendered = ""
    spans: list[tuple[int, int]] = []
    pending: list[str] = []
    seen_call_ids: set[str] = set()
    expect_user = True
    for index, message in enumerate(messages):
        if not isinstance(message, dict) or not isinstance(message.get("role"), str):
            raise _error(
                path, line_number, f"message {index} must be an object with a role"
            )
        role = message["role"]
        if role == "system":
            if (
                index != 0
                or set(message) != {"role", "content"}
                or not _nonblank_string(message.get("content"))
            ):
                raise _error(
                    path,
                    line_number,
                    "system message is allowed only first with nonblank content",
                )
            system = str(message["content"])
            continue
        if role == "user":
            if (
                pending
                or not expect_user
                or set(message) != {"role", "content"}
                or not _nonblank_string(message.get("content"))
            ):
                raise _error(
                    path, line_number, f"message {index} is not a complete user turn"
                )
            rendered += (
                format_chat_prompt(
                    [], str(message["content"]), system=system, template=template
                )
                if not rendered
                else template.separator
                + template.message("user", str(message["content"]))
                + template.separator
                + template.generation_prompt
            )
            expect_user = False
            continue
        if role == "assistant":
            if (
                expect_user
                or pending
                or not set(message).issubset({"role", "content", "tool_calls"})
            ):
                raise _error(
                    path,
                    line_number,
                    f"message {index} is not an expected assistant turn",
                )
            calls = message.get("tool_calls")
            content = message.get("content")
            if calls is None:
                if set(message) != {"role", "content"} or not _nonblank_string(content):
                    raise _error(
                        path,
                        line_number,
                        f"message {index} final assistant answer must have nonblank content",
                    )
                answer = str(content).strip()
                start = len(rendered)
                rendered += template.answer_lead + answer + template.answer_tail
                if loss_mode == "decision_kl":
                    lead_end = start + len(template.answer_lead)
                    spans.append((lead_end, lead_end + len(answer)))
                else:
                    spans.append((start, len(rendered)))
                expect_user = True
                continue
            if set(message) != {"role", "content", "tool_calls"} or (
                content is not None and not isinstance(content, str)
            ):
                raise _error(
                    path,
                    line_number,
                    f"message {index} tool-call assistant has invalid content",
                )
            encoded_calls = _canonical_tool_calls(calls, path, line_number, index)
            call_ids = [str(call["id"]) for call in calls]  # type: ignore[index]
            if seen_call_ids.intersection(call_ids):
                raise _error(
                    path, line_number, f"message {index} reuses a tool call ID"
                )
            seen_call_ids.update(call_ids)
            if isinstance(content, str) and content:
                start = len(rendered)
                rendered += template.answer_lead + content
                spans.append((start, len(rendered)))
            rendered += "\nToolCalls[v1]:"
            start = len(rendered)
            rendered += " " + encoded_calls
            spans.append((start, len(rendered)))
            pending = call_ids
            continue
        if role == "tool":
            if (
                not pending
                or set(message) != {"role", "tool_call_id", "content"}
                or not _nonblank_string(message.get("tool_call_id"))
                or not _nonblank_string(message.get("content"))
            ):
                raise _error(
                    path,
                    line_number,
                    f"message {index} is not a valid pending tool result",
                )
            call_id = str(message["tool_call_id"])
            if call_id != pending[0]:
                raise _error(
                    path,
                    line_number,
                    f"message {index} tool results must match pending calls in order",
                )
            pending.pop(0)
            result = json.dumps(
                {"tool_call_id": call_id, "content": str(message["content"]).strip()},
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            rendered += f"\nToolResult[v1]: {result}"
            if not pending:
                rendered += template.separator + template.generation_prompt
            continue
        raise _error(path, line_number, f"message {index} has unsupported role")
    if pending or not expect_user:
        raise _error(
            path,
            line_number,
            "conversation must end with a complete assistant final answer",
        )
    if not rendered:
        raise _error(
            path,
            line_number,
            "conversation requires at least one user/assistant exchange",
        )
    return RenderedConversation(
        rendered,
        tuple(spans) if loss_mode != "all_tokens" else ((0, len(rendered)),),
        str(loss_mode),
        decision_target=decision_target,
        decision_weight=decision_weight,
    )


def _conversation_document(
    record: object, path: Path, line_number: int, template: ChatTemplate
) -> RenderedConversation:
    if isinstance(record, dict) and "format_version" in record:
        return _v2_document(record, path, line_number, template)
    return _v1_document(record, path, line_number, template)


def _preference_pair(
    record: object, path: Path, line_number: int, template: ChatTemplate
) -> RenderedPair:
    if not isinstance(record, dict) or set(record) != {
        "messages",
        "chosen",
        "rejected",
    }:
        raise _error(
            path,
            line_number,
            "preference record must contain exactly messages, chosen and rejected",
        )
    chosen, rejected = record["chosen"], record["rejected"]
    if not _nonblank_string(chosen) or not _nonblank_string(rejected):
        raise _error(path, line_number, "chosen and rejected must not be blank")
    if str(chosen).strip() == str(rejected).strip():
        raise _error(path, line_number, "chosen and rejected must differ")
    messages = record["messages"]
    if not isinstance(messages, list) or not messages:
        raise _error(path, line_number, "messages must be a nonempty array")
    system: str | None = None
    turns: list[tuple[str, str]] = []
    for index, message in enumerate(messages):
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or not _nonblank_string(message["content"])
        ):
            raise _error(
                path,
                line_number,
                f"message {index} must contain only role and nonblank content",
            )
        role, content = message["role"], str(message["content"])
        if role == "system" and index == 0:
            system = content
        elif role == ("user", "assistant")[len(turns) % 2]:
            turns.append((role, content))
        else:
            raise _error(
                path,
                line_number,
                "messages must be an optional system message, then alternate "
                "user and assistant",
            )
    if len(turns) % 2 != 1:
        raise _error(path, line_number, "messages must end with a user message")

    def reply(text: object) -> str:
        return template.answer_lead + str(text).strip() + template.answer_tail

    return RenderedPair(
        template.prompt(turns[:-1], turns[-1][1], system=system),
        reply(chosen),
        reply(rejected),
    )


def _decode_record(line: str | bytes, path: Path, line_number: int) -> object:
    try:
        return json.loads(
            line.decode("utf-8") if isinstance(line, bytes) else line,
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=lambda value: (_ for _ in ()).throw(
                ValueError(f"nonfinite JSON value: {value}")
            ),
        )
    except ValueError as error:
        raise _error(path, line_number, f"invalid JSON: {error}") from error


def _records(path: Path) -> Iterator[tuple[int, object]]:
    with path.open("r", encoding="utf-8", newline="") as source:
        for line_number, line in enumerate(source, start=1):
            yield line_number, _decode_record(line, path, line_number)


def render_conversation_line(
    line: str | bytes, path: Path, line_number: int, template: ChatTemplate = PLAIN
) -> RenderedConversation:
    """Decode and render one physical JSONL line, with its location on errors."""
    record = _decode_record(line, path, line_number)
    return _conversation_document(record, path, line_number, template)


def render_conversation(
    record: object, origin: str, template: ChatTemplate = PLAIN
) -> RenderedConversation:
    """Validate and render one local-chat record exactly as the reader would."""
    return _conversation_document(record, Path(origin), 0, template)


def iter_rendered_conversations(
    path: Path, template: ChatTemplate = PLAIN
) -> Iterator[RenderedConversation]:
    """Yield validated local-chat records with explicit loss spans for v2."""
    with path.open("r", encoding="utf-8", newline="") as source:
        for line_number, line in enumerate(source, start=1):
            yield render_conversation_line(line, path, line_number, template)


def iter_preference_pairs(
    path: Path, template: ChatTemplate = PLAIN
) -> Iterator[RenderedPair]:
    """Yield validated preference records: one prompt, a chosen and a rejected reply."""
    for line_number, record in _records(path):
        yield _preference_pair(record, path, line_number, template)


def iter_conversations(path: Path, template: ChatTemplate = PLAIN) -> Iterator[str]:
    """Yield each conversation's rendered text."""
    yield from (
        conversation.text
        for conversation in iter_rendered_conversations(path, template)
    )
