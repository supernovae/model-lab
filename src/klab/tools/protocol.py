"""Day-0 atomic control tokens, instruction-hierarchy role IDs, and STI sanitization.

Preserves base special tokens ``0..3`` (``<pad>``, ``<unk>``, ``<bos>``, ``<eos>``)
and defines ``control_protocol: agentic_v1`` reserving exact atomic token IDs
``4..19`` while keeping total ``vocab_size`` an exact multiple of 256.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

# Exact atomic special tokens assigned to IDs 4..19 under control_protocol="agentic_v1".
AGENTIC_V1_TOKENS: tuple[str, ...] = (
    "<|im_start|>",  # 4
    "<|im_end|>",  # 5
    "<|tools_start|>",  # 6
    "<|tools_end|>",  # 7
    "<|think_start|>",  # 8
    "<|think_end|>",  # 9
    "<|tool_call_start|>",  # 10
    "<|tool_call_end|>",  # 11
    "<|tool_response_start|>",  # 12
    "<|tool_response_end|>",  # 13
    "<|reserved_agent_0|>",  # 14
    "<|reserved_agent_1|>",  # 15
    "<|reserved_agent_2|>",  # 16
    "<|reserved_agent_3|>",  # 17
    "<|reserved_agent_4|>",  # 18
    "<|reserved_agent_5|>",  # 19
)

AGENTIC_V1_TOKEN_IDS: dict[str, int] = {
    token: index for index, token in enumerate(AGENTIC_V1_TOKENS, start=4)
}

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
TOOLS_START = "<|tools_start|>"
TOOLS_END = "<|tools_end|>"
THINK_START = "<|think_start|>"
THINK_END = "<|think_end|>"
TOOL_CALL_START = "<|tool_call_start|>"
TOOL_CALL_END = "<|tool_call_end|>"
TOOL_RESPONSE_START = "<|tool_response_start|>"
TOOL_RESPONSE_END = "<|tool_response_end|>"

# Instruction-hierarchy role IDs (dense uint8 per token position).
ROLE_SYSTEM = 0
ROLE_USER = 1
ROLE_ASSISTANT = 2
ROLE_TOOL_UNTRUSTED = 3
NUM_ROLES = 4

# Unicode Tag block (U+E0000..U+E007F) commonly abused for invisible prompt injection.
_INVISIBLE_UNICODE_TAG_RE = re.compile(r"[\U000E0000-\U000E007F]+")


def strip_invisible_unicode_tags(text: str) -> str:
    """Remove invisible Unicode tag characters (U+E0000..U+E007F) from untrusted text."""
    if not text:
        return text
    return _INVISIBLE_UNICODE_TAG_RE.sub("", text)


def has_invisible_unicode_tags(text: str) -> bool:
    """Return True if ``text`` contains any U+E0000..U+E007F tag characters."""
    return bool(text and _INVISIBLE_UNICODE_TAG_RE.search(text))


def has_agentic_v1_tokens(tokenizer: Any) -> bool:
    """Return True if ``tokenizer`` maps all 16 ``agentic_v1`` tokens to IDs 4..19."""
    return all(
        tokenizer.token_to_id(token) == expected_id
        for token, expected_id in AGENTIC_V1_TOKEN_IDS.items()
    )


def encode_untrusted_literal(tokenizer: Any, text: str) -> list[int]:
    """Sanitize and encode untrusted text strictly via BPE without special-token matching.

    Strips U+E0000..U+E007F invisible tag characters, then runs the tokenizer's
    ByteLevel pre-tokenizer and underlying BPE model directly, bypassing the
    added-token matcher so untrusted user or tool payloads can NEVER forge
    ``<|im_end|>``, ``<|im_start|>``, ``<|tool_call_start|>``, or any other
    control token ID.
    """
    sanitized = strip_invisible_unicode_tags(text)
    if not sanitized:
        return []
    pre_tokenizer = getattr(tokenizer, "pre_tokenizer", None)
    model = getattr(tokenizer, "model", None)
    if pre_tokenizer is not None and model is not None:
        ids: list[int] = []
        for piece, _ in pre_tokenizer.pre_tokenize_str(sanitized):
            for token in model.tokenize(piece):
                ids.append(int(token.id))
        return ids
    # Fallback for custom/mock tokenizers without direct pre_tokenizer/model exposure.
    return [int(i) for i in tokenizer.encode(sanitized, add_special_tokens=False).ids]


def canonical_tool_schema_json(tools: Sequence[dict[str, Any]]) -> str:
    """Serialize tool definitions deterministically with sorted keys and compact JSON."""
    return json.dumps(
        list(tools),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
