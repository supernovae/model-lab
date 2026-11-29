"""Security-hardened agentic tool-calling protocol, parsing, constrained decoding, and evaluation.

Torch-free at import time so configuration, tokenization, and inspection stay
completely Torch-free.
"""

from __future__ import annotations

from klab.tools.protocol import (
    AGENTIC_V1_TOKEN_IDS,
    AGENTIC_V1_TOKENS,
    ROLE_ASSISTANT,
    ROLE_SYSTEM,
    ROLE_TOOL_UNTRUSTED,
    ROLE_USER,
    canonical_tool_schema_json,
    encode_untrusted_literal,
    has_agentic_v1_tokens,
    has_invisible_unicode_tags,
    strip_invisible_unicode_tags,
)

__all__ = [
    "AGENTIC_V1_TOKENS",
    "AGENTIC_V1_TOKEN_IDS",
    "ROLE_ASSISTANT",
    "ROLE_SYSTEM",
    "ROLE_TOOL_UNTRUSTED",
    "ROLE_USER",
    "canonical_tool_schema_json",
    "encode_untrusted_literal",
    "has_agentic_v1_tokens",
    "has_invisible_unicode_tags",
    "strip_invisible_unicode_tags",
]
