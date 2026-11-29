"""Plain-transcript chat over local generation."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from klab.chat_template import PLAIN, ChatTemplate

if TYPE_CHECKING:
    import torch
    from tokenizers import Tokenizer

    from klab.engines.mlx import MLXEngine


@dataclass(frozen=True)
class ChatMessage:
    role: str
    content: str
    tool_call_id: str | None = None
    name: str | None = None

    def __post_init__(self) -> None:
        if self.role not in {"user", "assistant", "tool"}:
            raise ValueError(f"unsupported chat role: {self.role}")
        if self.role == "user" and not self.content.strip():
            raise ValueError("user chat messages must not be blank")


def _system_with_tools(
    system: str | None, tools: Sequence[dict[str, Any]] | None
) -> str | None:
    if not tools:
        return system
    from klab.tools.protocol import TOOLS_END, TOOLS_START, canonical_tool_schema_json

    block = f"{TOOLS_START}{canonical_tool_schema_json(tools)}{TOOLS_END}"
    if system and system.strip():
        return f"{system.strip()}\n{block}"
    return block


def apply_interleaved_thinking(
    history: Sequence[ChatMessage], *, has_new_user_message: bool = True
) -> list[ChatMessage]:
    """Implement 2026 Interleaved Thinking history retention.

    - When ``has_new_user_message`` is True, all entries in ``history`` belong
      to completed prior user turns, so historical ``<|think_start|>...<|think_end|>``
      spans are stripped from prior assistant messages.
    - When ``has_new_user_message`` is False (continuing an active user turn
      after a ``tool`` response), ``<|think_start|>...<|think_end|>`` spans are
      preserved across ALL intermediate ``assistant -> tool -> assistant`` steps
      after the last ``user`` message, and stripped ONLY from completed prior
      user turns before the last ``user`` message (preserving KV-cache prefix
      stability within the active tool loop).
    """
    from klab.tools.protocol import strip_thinking_blocks

    if not history:
        return []
    if has_new_user_message:
        cutoff = len(history)
    else:
        last_user = -1
        for idx, item in enumerate(history):
            if item.role == "user":
                last_user = idx
        cutoff = max(0, last_user)

    pruned: list[ChatMessage] = []
    for idx, item in enumerate(history):
        if item.role == "assistant" and idx < cutoff:
            pruned.append(
                ChatMessage(
                    role=item.role,
                    content=strip_thinking_blocks(item.content),
                    tool_call_id=item.tool_call_id,
                    name=item.name,
                )
            )
        else:
            pruned.append(item)
    return pruned


def _render_agentic_history(
    history: Sequence[ChatMessage],
    message: str | None,
    *,
    system: str | None = None,
    tools: Sequence[dict[str, Any]] | None = None,
    effort: str | None = None,
) -> str:
    """Render an ``agentic_v1`` prompt with Interleaved Thinking and discrete effort."""
    import json

    from klab.tools.protocol import (
        IM_END,
        IM_START,
        TOOL_RESPONSE_END,
        TOOL_RESPONSE_START,
        effort_token,
    )

    pruned = apply_interleaved_thinking(
        history, has_new_user_message=(message is not None)
    )
    sys_content = _system_with_tools(system, tools)
    parts: list[str] = []
    if sys_content is not None and sys_content.strip():
        parts.append(f"{IM_START}system\n{sys_content.strip()}{IM_END}\n")
    for item in pruned:
        if item.role == "user":
            parts.append(f"{IM_START}user\n{item.content.strip()}{IM_END}\n")
        elif item.role == "assistant":
            parts.append(f"{IM_START}assistant\n{item.content.strip()}{IM_END}\n")
        elif item.role == "tool":
            payload = json.dumps(
                {
                    "content": item.content.strip(),
                    "id": item.tool_call_id or "",
                    "name": item.name or "",
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
            parts.append(
                f"{IM_START}tool\n{TOOL_RESPONSE_START}{payload}{TOOL_RESPONSE_END}{IM_END}\n"
            )
    if message is not None:
        if not message.strip():
            raise ValueError("user chat messages must not be blank")
        parts.append(f"{IM_START}user\n{message.strip()}{IM_END}\n")
    gen_prefix = f"{IM_START}assistant\n"
    if effort is not None:
        gen_prefix += effort_token(effort)
    parts.append(gen_prefix)
    return "".join(parts)


def format_chat_prompt(
    history: Sequence[ChatMessage],
    message: str | None,
    *,
    system: str | None = None,
    template: ChatTemplate = PLAIN,
    tools: Sequence[dict[str, Any]] | None = None,
    effort: str | None = None,
) -> str:
    """Render a transcript that ends where the assistant's reply begins."""
    if template.name == "agentic_v1" or any(item.role == "tool" for item in history):
        return _render_agentic_history(
            history, message, system=system, tools=tools, effort=effort
        )
    if message is None:
        raise ValueError("message is required when not continuing an agentic tool loop")
    prompt = template.prompt(
        [(item.role, item.content) for item in history],
        message,
        system=_system_with_tools(system, tools),
    )
    if effort is not None:
        from klab.tools.protocol import effort_token

        prompt += effort_token(effort)
    return prompt


def _group_user_turns(history: Sequence[ChatMessage]) -> list[list[ChatMessage]]:
    """Group history into user-turn blocks (supporting multi-step tool loops)."""
    if not history:
        return []
    if all(item.role in {"user", "assistant"} for item in history):
        _validate_complete_turns(history)
        return [[history[i], history[i + 1]] for i in range(0, len(history), 2)]
    groups: list[list[ChatMessage]] = []
    for item in history:
        if item.role == "user":
            groups.append([item])
        else:
            if not groups:
                raise ValueError("chat history must begin with a user turn")
            groups[-1].append(item)
    return groups


def _validate_complete_turns(history: Sequence[ChatMessage]) -> None:
    if len(history) % 2:
        raise ValueError("chat history must contain complete user/assistant turns")
    for index in range(0, len(history), 2):
        if history[index].role != "user" or history[index + 1].role != "assistant":
            raise ValueError("chat history must alternate user and assistant turns")


def prepare_chat_prompt(
    history: Sequence[ChatMessage],
    message: str | None,
    tokenizer: Tokenizer,
    max_seq_len: int,
    max_new_tokens: int,
    *,
    system: str | None = None,
    template: ChatTemplate = PLAIN,
    tools: Sequence[dict[str, Any]] | None = None,
    effort: str | None = None,
) -> tuple[str, int]:
    """Return a completion-reserved chat prompt and dropped complete-turn count.

    History is removed only as whole oldest user turns (including any nested
    tool calls/responses). The system and current user turn are never cropped:
    if those cannot fit, callers receive a clear error rather than an altered
    question.
    """
    if max_seq_len <= 0:
        raise ValueError("max_seq_len must be positive")
    if max_new_tokens < 0:
        raise ValueError("max_new_tokens must not be negative")
    budget = max_seq_len - max_new_tokens
    if budget < 0:
        raise ValueError("max_new_tokens exceeds max_seq_len")

    groups = _group_user_turns(list(history))
    # Never drop the active user turn when continuing after a tool response (message is None).
    droppable = len(groups) if message is not None else max(0, len(groups) - 1)
    dropped = 0
    while True:
        kept = [item for group in groups[dropped:] for item in group]
        prompt = format_chat_prompt(
            kept,
            message,
            system=system,
            template=template,
            tools=tools,
            effort=effort,
        )
        if len(tokenizer.encode(prompt, add_special_tokens=False).ids) <= budget:
            return prompt, dropped
        if dropped == droppable:
            raise ValueError(
                "current chat turn and completion budget exceed max_seq_len"
            )
        dropped += 1


def assistant_reply(
    completion: str, prompt: str, template: ChatTemplate = PLAIN
) -> str:
    """Extract one assistant turn and stop where the template says a reply ends."""
    if not completion.startswith(prompt):
        raise ValueError("completion does not begin with its chat prompt")
    reply = completion.removeprefix(prompt)
    for marker in template.stop:
        reply = reply.split(marker, 1)[0]
    return reply.strip()


def chat_turn(
    model: Any,
    tokenizer: Tokenizer,
    history: Sequence[ChatMessage],
    message: str,
    max_seq_len: int,
    max_new_tokens: int,
    device: torch.device | str,
    *,
    system: str | None = None,
    temperature: float = 0.0,
    top_k: int = 0,
    seed: int = 0,
    engine: MLXEngine | None = None,
    template: ChatTemplate = PLAIN,
    tools: Sequence[dict[str, Any]] | None = None,
    effort: str | None = None,
    logits_processor: Any = None,
    skip_special_tokens: bool | None = None,
) -> tuple[str, str]:
    """Generate one bounded assistant turn and return its prompt and reply."""
    from klab.evaluation.generation import generate

    prompt, _ = prepare_chat_prompt(
        history,
        message,
        tokenizer,
        max_seq_len,
        max_new_tokens,
        system=system,
        template=template,
        tools=tools,
        effort=effort,
    )
    if skip_special_tokens is None and (
        tools
        or effort is not None
        or logits_processor is not None
        or template.name == "agentic_v1"
    ):
        skip_special_tokens = False
    completion = generate(
        model,
        tokenizer,
        prompt,
        max_seq_len,
        max_new_tokens,
        device,
        temperature=temperature,
        top_k=top_k,
        seed=seed,
        stop_sequences=template.stop,
        stop_token_ids=template.stop_token_ids(tokenizer),
        strict_context=True,
        engine=engine,
        logits_processor=logits_processor,
        skip_special_tokens=skip_special_tokens,
    )
    return prompt, assistant_reply(completion, prompt, template)
