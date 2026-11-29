"""Security-hardened agentic tool-calling protocol, parsing, constrained decoding, and evaluation.

Torch-free at import time so configuration, tokenization, and inspection stay
completely Torch-free.
"""

from __future__ import annotations

from klab.tools.protocol import (
    AGENTIC_V1_TOKEN_IDS,
    AGENTIC_V1_TOKENS,
    EFFORT_HIGH,
    EFFORT_LEVELS,
    EFFORT_LOW,
    EFFORT_MAX_THINK_TOKENS,
    EFFORT_MED,
    EFFORT_NONE,
    EFFORT_TOKEN_TO_LEVEL,
    EFFORT_TOKENS,
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_TOOL_UNTRUSTED,
    ROLE_USER,
    canonical_tool_schema_json,
    classify_thinking_effort,
    effort_token,
    encode_untrusted_literal,
    estimate_thinking_tokens,
    has_agentic_v1_tokens,
    has_invisible_unicode_tags,
    strip_invisible_unicode_tags,
    strip_thinking_blocks,
)

__all__ = [
    "AGENTIC_V1_TOKENS",
    "AGENTIC_V1_TOKEN_IDS",
    "EFFORT_HIGH",
    "EFFORT_LEVELS",
    "EFFORT_LOW",
    "EFFORT_MAX_THINK_TOKENS",
    "EFFORT_MED",
    "EFFORT_NONE",
    "EFFORT_TOKENS",
    "EFFORT_TOKEN_TO_LEVEL",
    "ROLE_ASSISTANT",
    "ROLE_SYSTEM",
    "ROLE_TOOL_UNTRUSTED",
    "ROLE_USER",
    "canonical_tool_schema_json",
    "classify_thinking_effort",
    "effort_token",
    "encode_untrusted_literal",
    "estimate_thinking_tokens",
    "has_agentic_v1_tokens",
    "has_invisible_unicode_tags",
    "strip_invisible_unicode_tags",
    "strip_thinking_blocks",
]
