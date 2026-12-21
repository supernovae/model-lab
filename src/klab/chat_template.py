"""Chat templates: how a conversation becomes the text a model reads.

One template renders training conversations, builds the prompt for ``klab chat``
and the local API, names where a reply stops, and exports as the Jinja template
Hugging Face tokenizers carry. Lab ships the common formats; a config may also
declare its own::

    dataset:
      chat_template: chatml            # plain | chatml | llama3

    dataset:
      chat_template:
        name: bracketed
        system: "[SYS] {content}\n"
        user: "[USER] {content}\n"
        assistant: "[BOT] {content}\n"
        generation_prompt: "[BOT]"
        stop: ["\n[USER]"]

Each role is a pattern containing ``{content}`` exactly once. The assistant
pattern starts with ``generation_prompt``; everything after that prompt, the
closing text included, is what an assistant-only loss supervises. Text listed
under ``special_tokens`` becomes single tokens when a tokenizer is trained with
the same template.

This module does not import Torch.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator

_SLOT = "{content}"


class ChatTemplate(BaseModel):
    """Role patterns, the prompt that opens a reply, and where a reply ends."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[a-z][a-z0-9_]{0,63}$")
    system: str
    user: str
    assistant: str
    generation_prompt: str = Field(min_length=1)
    # Text placed between consecutive messages.
    separator: str = ""
    stop: tuple[str, ...] = Field(min_length=1)
    special_tokens: tuple[str, ...] = ()
    default_system_prompt: str | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_patterns(self) -> ChatTemplate:
        for role in ("system", "user", "assistant"):
            if getattr(self, role).count(_SLOT) != 1:
                raise ValueError(
                    f"chat template {role} pattern must contain {_SLOT} exactly once"
                )
        if not self.assistant.startswith(self.generation_prompt) or (
            _SLOT in self.generation_prompt
        ):
            raise ValueError(
                "chat template assistant pattern must start with generation_prompt"
            )
        if any(not stop for stop in self.stop):
            raise ValueError("chat template stop strings must not be empty")
        if len(set(self.special_tokens)) != len(self.special_tokens) or any(
            not token.strip() for token in self.special_tokens
        ):
            raise ValueError("chat template special_tokens must be unique and nonblank")
        if (
            self.default_system_prompt is not None
            and not self.default_system_prompt.strip()
        ):
            raise ValueError("chat template default_system_prompt must not be blank")
        return self

    @property
    def answer_lead(self) -> str:
        """Assistant text between the generation prompt and the reply."""
        return self.assistant.split(_SLOT)[0][len(self.generation_prompt) :]

    @property
    def answer_tail(self) -> str:
        """Assistant text that closes a reply."""
        return self.assistant.split(_SLOT)[1]

    def message(self, role: str, content: str) -> str:
        if role not in {"system", "user", "assistant"}:
            raise ValueError(f"unsupported chat role: {role}")
        return getattr(self, role).replace(_SLOT, content.strip())

    def prompt(
        self,
        history: Sequence[tuple[str, str]],
        message: str,
        *,
        system: str | None = None,
    ) -> str:
        """Render ``(role, content)`` turns and a new user message, ready for a reply."""
        if not message.strip():
            raise ValueError("chat message must not be blank")
        effective_system = system if system is not None else self.default_system_prompt
        parts = [self.message("system", effective_system)] if effective_system else []
        parts.extend(self.message(role, content) for role, content in history)
        parts.extend((self.message("user", message), self.generation_prompt))
        return self.separator.join(parts)

    def stop_token_ids(self, tokenizer: Any) -> tuple[int, ...]:
        """IDs of stop strings the tokenizer holds as single tokens."""
        ids = (tokenizer.token_to_id(stop) for stop in self.stop)
        return tuple(token for token in ids if token is not None)

    def missing_special_tokens(self, tokenizer: Any) -> tuple[str, ...]:
        return tuple(
            token
            for token in self.special_tokens
            if tokenizer.token_to_id(token) is None
        )

    def to_jinja(self, *, default_system_prompt: str | None = None) -> str:
        """The same rendering as a Hugging Face ``chat_template`` string."""
        effective_default = (
            default_system_prompt
            if default_system_prompt is not None
            else self.default_system_prompt
        )
        if self.name == "agentic_v1":
            return agentic_v1_jinja_template(default_system_prompt=effective_default)

        def literal(text: str) -> str:
            return "{{ " + json.dumps(text) + " }}" if text else ""

        sys_before, sys_after = self.system.split(_SLOT)
        default_prefix = (
            "{%- set has_system = messages and messages[0]['role'] == 'system' -%}"
            "{%- if not has_system -%}"
            + literal(sys_before + effective_default.strip() + sys_after)
            + (
                "{%- if messages -%}" + literal(self.separator) + "{%- endif -%}"
                if self.separator
                else ""
            )
            + "{%- endif -%}"
            if effective_default
            else ""
        )
        branches = []
        for index, role in enumerate(("system", "user", "assistant")):
            before, after = getattr(self, role).split(_SLOT)
            keyword = "if" if index == 0 else "elif"
            branches.append(
                f"{{%- {keyword} message['role'] == '{role}' -%}}"
                f"{literal(before)}{{{{ message['content'] | trim }}}}{literal(after)}"
            )
        return (
            default_prefix
            + "{%- for message in messages -%}"
            + (
                "{%- if not loop.first -%}" + literal(self.separator) + "{%- endif -%}"
                if self.separator
                else ""
            )
            + "".join(branches)
            + "{%- endif -%}{%- endfor -%}"
            "{%- if add_generation_prompt -%}"
            + literal(self.separator + self.generation_prompt)
            + "{%- endif -%}"
        )


def agentic_v1_jinja_template(*, default_system_prompt: str | None = None) -> str:
    """Drop-in Hugging Face / vLLM (hermes + XGrammar-2) Jinja2 chat template.

    Implements 2026 Interleaved Thinking retention and discrete thinking effort:
    - Preserves ``<|think_start|>...<|think_end|>`` across all intermediate
      ``assistant -> tool -> assistant`` steps within the active user turn
      (preserving KV-cache prefix stability during multi-step tool loops).
    - Strips ``<|think_start|>...<|think_end|>`` only from completed prior user
      turns.
    - Supports top-level ``tools``, ``reasoning_effort``
      (``'none'|'low'|'med'|'high'`` -> ``<|effort_*|>``), ``enable_thinking``,
      ``reasoning_content``, parallel ``tool_calls``, ``tool`` responses, and an
      optional ``default_system_prompt`` overridden cleanly by any caller-supplied
      ``system`` message.
    """
    if default_system_prompt is not None and default_system_prompt.strip():
        sys_lit = json.dumps(default_system_prompt.strip())
        system_header = (
            f"{{%- set default_sys = {sys_lit} -%}}"
            "{%- set has_system = messages and messages[0]['role'] == 'system' -%}"
            "{%- set sys_text = (messages[0]['content'] | trim) if has_system else default_sys -%}"
            "{%- if sys_text or tools -%}"
            "<|im_start|>system{{ '\n' }}"
            "{%- if sys_text -%}{{ sys_text }}{%- endif -%}"
            "{%- if tools -%}"
            "{%- if sys_text -%}{{ '\n' }}{%- endif -%}"
            "<|tools_start|>{{ tools | tojson }}<|tools_end|>"
            "{%- endif -%}"
            "<|im_end|>{{ '\n' }}"
            "{%- endif -%}"
        )
    else:
        system_header = (
            "{%- set has_system = messages and messages[0]['role'] == 'system' -%}"
            "{%- if has_system or tools -%}"
            "<|im_start|>system{{ '\n' }}"
            "{%- if has_system -%}{{ messages[0]['content'] | trim }}{%- endif -%}"
            "{%- if tools -%}"
            "{%- if has_system -%}{{ '\n' }}{%- endif -%}"
            "<|tools_start|>{{ tools | tojson }}<|tools_end|>"
            "{%- endif -%}"
            "<|im_end|>{{ '\n' }}"
            "{%- endif -%}"
        )
    return (
        "{%- set ns = namespace(last_user_idx=-1) -%}"
        "{%- for message in messages -%}"
        "{%- if message['role'] == 'user' -%}"
        "{%- set ns.last_user_idx = loop.index0 -%}"
        "{%- endif -%}"
        "{%- endfor -%}" + system_header + "{%- for message in messages -%}"
        "{%- if loop.first and message['role'] == 'system' -%}"
        "{%- elif message['role'] == 'user' -%}"
        "<|im_start|>user{{ '\n' }}{{ message['content'] | trim }}<|im_end|>{{ '\n' }}"
        "{%- elif message['role'] == 'assistant' -%}"
        "<|im_start|>assistant{{ '\n' }}"
        "{%- if message.get('effort') in ['none', 'low', 'med', 'high'] -%}"
        "<|effort_{{ message['effort'] }}|>"
        "{%- endif -%}"
        "{%- set in_active_turn = (loop.index0 > ns.last_user_idx) -%}"
        "{%- if in_active_turn and message.get('reasoning_content') -%}"
        "<|think_start|>{{ message['reasoning_content'] | trim }}<|think_end|>"
        "{%- endif -%}"
        "{%- if message.get('tool_calls') -%}"
        "{%- for call in message['tool_calls'] -%}"
        "{%- set fn = call.get('function', call) -%}"
        "{%- set args = fn.get('arguments', {}) -%}"
        '<|tool_call_start|>{"arguments":{{ args if args is string else (args | tojson) }},'
        "\"id\":{{ (call.get('id', 'call_' ~ loop.index0)) | tojson }},"
        "\"name\":{{ fn['name'] | tojson }}}<|tool_call_end|>"
        "{%- endfor -%}"
        "{%- endif -%}"
        "{%- if message.get('content') -%}"
        "{%- set raw_content = message['content'] | trim -%}"
        "{%- if (not in_active_turn) and ('<|think_start|>' in raw_content) and ('<|think_end|>' in raw_content) -%}"
        "{{ raw_content.split('<|think_end|>')[-1] | trim }}"
        "{%- else -%}"
        "{{ raw_content }}"
        "{%- endif -%}"
        "{%- endif -%}"
        "<|im_end|>{{ '\n' }}"
        "{%- elif message['role'] == 'tool' -%}"
        "<|im_start|>tool{{ '\n' }}"
        "<|tool_response_start|>{\"content\":{{ (message['content'] | string | trim) | tojson }},"
        "\"id\":{{ (message.get('tool_call_id', message.get('id', ''))) | tojson }},"
        "\"name\":{{ (message.get('name', '')) | tojson }}}<|tool_response_end|>"
        "<|im_end|>{{ '\n' }}"
        "{%- endif -%}"
        "{%- endfor -%}"
        "{%- if add_generation_prompt -%}"
        "<|im_start|>assistant{{ '\n' }}"
        "{%- if reasoning_effort is defined and reasoning_effort in ['none', 'low', 'med', 'high'] -%}"
        "<|effort_{{ reasoning_effort }}|>"
        "{%- elif enable_thinking is defined and not enable_thinking -%}"
        "<|effort_none|>"
        "{%- endif -%}"
        "{%- endif -%}"
    )


BUILTIN: dict[str, ChatTemplate] = {
    template.name: template
    for template in (
        # Readable text with no added tokens; works with any tokenizer.
        ChatTemplate(
            name="plain",
            system="System: {content}",
            user="User: {content}",
            assistant="Assistant: {content}",
            generation_prompt="Assistant:",
            separator="\n\n",
            stop=("\nUser:", "\nSystem:", "\nAssistant:"),
        ),
        # ChatML, as used by Qwen, SmolLM and many fine-tunes.
        ChatTemplate(
            name="chatml",
            system="<|im_start|>system\n{content}<|im_end|>\n",
            user="<|im_start|>user\n{content}<|im_end|>\n",
            assistant="<|im_start|>assistant\n{content}<|im_end|>\n",
            generation_prompt="<|im_start|>assistant\n",
            stop=("<|im_end|>",),
            special_tokens=("<|im_start|>", "<|im_end|>"),
        ),
        # Llama 3 header format.
        ChatTemplate(
            name="llama3",
            system="<|start_header_id|>system<|end_header_id|>\n\n{content}<|eot_id|>",
            user="<|start_header_id|>user<|end_header_id|>\n\n{content}<|eot_id|>",
            assistant=(
                "<|start_header_id|>assistant<|end_header_id|>\n\n{content}<|eot_id|>"
            ),
            generation_prompt="<|start_header_id|>assistant<|end_header_id|>\n\n",
            stop=("<|eot_id|>",),
            special_tokens=("<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>"),
        ),
        # Day-0 atomic agentic_v1 control protocol (IDs 4..19).
        ChatTemplate(
            name="agentic_v1",
            system="<|im_start|>system\n{content}<|im_end|>\n",
            user="<|im_start|>user\n{content}<|im_end|>\n",
            assistant="<|im_start|>assistant\n{content}<|im_end|>\n",
            generation_prompt="<|im_start|>assistant\n",
            stop=("<|im_end|>",),
            special_tokens=(
                "<|im_start|>",
                "<|im_end|>",
                "<|tools_start|>",
                "<|tools_end|>",
                "<|think_start|>",
                "<|think_end|>",
                "<|tool_call_start|>",
                "<|tool_call_end|>",
                "<|tool_response_start|>",
                "<|tool_response_end|>",
                "<|effort_none|>",
                "<|effort_low|>",
                "<|effort_med|>",
                "<|effort_high|>",
                "<|reserved_agent_4|>",
                "<|reserved_agent_5|>",
            ),
        ),
        # Zero-identity symbolic transducer protocol (no persona/assistant tokens).
        ChatTemplate(
            name="zero_transducer_v1",
            system="<|schema|>\n{content}\n",
            user="<|ingress|>\n{content}\n",
            assistant="<|ir|>\n{content}<|end|>\n",
            generation_prompt="<|ir|>\n",
            stop=("<|end|>",),
            special_tokens=(
                "<|schema|>",
                "<|ingress|>",
                "<|ir|>",
                "<|trace|>",
                "<|egress|>",
                "<|halt_clarify|>",
                "<|out_of_scope|>",
                "<|end|>",
            ),
        ),
        # Zero-identity Waymark-Seed discriminative gate protocol (no ChatML).
        ChatTemplate(
            name="waymark_gate_v1",
            system="<|schema|>\n{content}\n",
            user="<|ingress|>\n{content}\n",
            assistant="<|gate|>{content}<|end|>\n",
            generation_prompt="<|gate|>",
            stop=("<|end|>",),
            special_tokens=(
                "<|schema|>",
                "<|ingress|>",
                "<|ir|>",
                "<|trace|>",
                "<|egress|>",
                "<|halt_clarify|>",
                "<|out_of_scope|>",
                "<|gate|>",
                "<|end|>",
            ),
        ),
    )
}
PLAIN = BUILTIN["plain"]


def resolve(value: str | ChatTemplate | dict[str, Any] | None) -> ChatTemplate:
    """Return the template for a built-in name, a mapping or a template."""
    if value is None:
        return PLAIN
    if isinstance(value, ChatTemplate):
        return value
    if isinstance(value, str):
        if value not in BUILTIN:
            raise ValueError(
                f"unknown chat template {value!r}: Lab ships "
                f"{', '.join(BUILTIN)}; declare any other as a mapping"
            )
        return BUILTIN[value]
    template = ChatTemplate.model_validate(value)
    if template.name in BUILTIN and template != BUILTIN[template.name]:
        raise ValueError(
            f"chat template name {template.name!r} is built in; choose another name"
        )
    return template
