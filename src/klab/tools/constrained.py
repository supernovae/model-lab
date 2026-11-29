"""Lightweight finite-state constrained logits processor for ``agentic_v1`` tool calls.

Guarantees two structural invariants during ``klab generate`` / ``klab chat``:
1. While an unclosed ``<|think_start|>`` block is active, ``<|tool_call_start|>``
   is hard-masked to ``-inf`` (eliminating tool-call-inside-thinking leakage).
2. Inside ``<|tool_call_start|>...<|tool_call_end|>``, enforces valid JSON
   object structure matching declared tool names and JSON Schema required keys
   and types before allowing ``<|tool_call_end|>``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Any

import torch

from klab.tools.parser import (
    _parse_single_tool_json,
    _tool_spec,
    validate_tool_call_schema,
)
from klab.tools.protocol import (
    IM_END,
    IM_START,
    THINK_END,
    THINK_START,
    TOOL_CALL_END,
    TOOL_CALL_START,
    TOOL_RESPONSE_END,
    TOOL_RESPONSE_START,
)

_NAME_PREFIX_RE = re.compile(r'"name"\s*:\s*"([^"]*)$')


def _is_valid_json_object_prefix(prefix: str, allowed_names: set[str]) -> bool:
    """Fast structural check that ``prefix`` can still extend into a valid JSON object."""
    stripped = prefix.lstrip()
    if not stripped:
        return True
    if not stripped.startswith("{"):
        return False
    # Track brace/bracket depth and string escaping.
    depth_brace = 0
    depth_bracket = 0
    in_string = False
    escape = False
    for idx, ch in enumerate(stripped):
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            elif ord(ch) < 0x20:
                return False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
            if depth_brace < 0:
                return False
            # Reject non-whitespace trailing tokens after top-level object closes.
            if depth_brace == 0 and stripped[idx + 1 :].strip():
                return False
        elif ch == "[":
            depth_bracket += 1
        elif ch == "]":
            depth_bracket -= 1
            if depth_bracket < 0:
                return False
    if allowed_names:
        # If currently writing the "name" string value, require prefix match against declared tools.
        match = _NAME_PREFIX_RE.search(stripped)
        if match is not None:
            partial = match.group(1)
            if not any(name.startswith(partial) for name in allowed_names):
                return False
        # If "name": "..." is already closed, verify it names a declared tool.
        closed = re.search(r'"name"\s*:\s*"([^"]+)"', stripped)
        if closed is not None and closed.group(1) not in allowed_names:
            return False
    # If balanced at top level, it must already parse as a valid JSON dict!
    if (
        depth_brace == 0
        and depth_bracket == 0
        and not in_string
        and stripped.endswith("}")
    ):
        try:
            obj = json.loads(stripped)
        except ValueError:
            return False
        return isinstance(obj, dict)
    return True


class ToolCallLogitsProcessor:
    """Finite-state logits processor enforcing think/tool isolation and JSON Schema validity."""

    def __init__(
        self,
        tokenizer: Any,
        tools: Sequence[dict[str, Any]] = (),
        *,
        candidate_topk: int = 256,
    ) -> None:
        self.tokenizer = tokenizer
        self.tools = list(tools)
        self.allowed_names = {_tool_spec(t)[0] for t in self.tools if _tool_spec(t)[0]}
        self.candidate_topk = candidate_topk
        self._id_im_start = tokenizer.token_to_id(IM_START)
        self._id_im_end = tokenizer.token_to_id(IM_END)
        self._id_think_start = tokenizer.token_to_id(THINK_START)
        self._id_think_end = tokenizer.token_to_id(THINK_END)
        self._id_call_start = tokenizer.token_to_id(TOOL_CALL_START)
        self._id_call_end = tokenizer.token_to_id(TOOL_CALL_END)
        self._id_resp_start = tokenizer.token_to_id(TOOL_RESPONSE_START)
        self._id_resp_end = tokenizer.token_to_id(TOOL_RESPONSE_END)
        self._id_eos = tokenizer.token_to_id("<eos>")
        self._forbidden_in_tool = [
            tid
            for tid in (
                self._id_im_start,
                self._id_im_end,
                self._id_think_start,
                self._id_think_end,
                self._id_call_start,
                self._id_resp_start,
                self._id_resp_end,
                self._id_eos,
            )
            if tid is not None
        ]
        self._piece_cache: dict[int, str] = {}
        self.state: str = "NORMAL"
        self._tool_token_ids: list[int] = []
        self._tool_buffer: str = ""

    def reset(self, prompt_ids: Sequence[int] = ()) -> None:
        """Reset FSM state, honoring any already-open tag at the end of the prompt."""
        self.state = "NORMAL"
        self._tool_token_ids.clear()
        self._tool_buffer = ""
        for tid in prompt_ids:
            self.observe(int(tid))

    def _decode_piece(self, token_id: int) -> str:
        piece = self._piece_cache.get(token_id)
        if piece is None:
            piece = self.tokenizer.decode([token_id], skip_special_tokens=False)
            self._piece_cache[token_id] = piece
        return piece

    def observe(self, token_id: int) -> None:
        """Advance the FSM after ``token_id`` is committed."""
        if self.state == "NORMAL":
            if self._id_think_start is not None and token_id == self._id_think_start:
                self.state = "IN_THINK"
            elif self._id_call_start is not None and token_id == self._id_call_start:
                self.state = "IN_TOOL_CALL"
                self._tool_token_ids.clear()
                self._tool_buffer = ""
        elif self.state == "IN_THINK":
            if self._id_think_end is not None and token_id == self._id_think_end:
                self.state = "NORMAL"
        elif self.state == "IN_TOOL_CALL":
            if self._id_call_end is not None and token_id == self._id_call_end:
                self.state = "NORMAL"
                self._tool_token_ids.clear()
                self._tool_buffer = ""
            else:
                self._tool_token_ids.append(token_id)
                self._tool_buffer = self.tokenizer.decode(
                    self._tool_token_ids, skip_special_tokens=False
                )

    def _current_tool_call_complete_and_valid(self) -> bool:
        buf = self._tool_buffer.strip()
        if not buf or not buf.endswith("}"):
            return False
        parsed = _parse_single_tool_json(buf, 0)
        if parsed is None:
            return False
        if not self.tools:
            return True
        ok, _ = validate_tool_call_schema(parsed, self.tools)
        return ok

    def __call__(self, logits: torch.Tensor) -> torch.Tensor:
        """Return masked logits respecting the active FSM state."""
        scores = logits.clone()
        vocab = scores.numel()

        def mask(tid: int | None) -> None:
            if tid is not None and 0 <= tid < vocab:
                scores[tid] = -torch.inf

        if self.state == "IN_THINK":
            # Hard-mask tool_call_start/end inside active thinking!
            mask(self._id_call_start)
            mask(self._id_call_end)
            mask(self._id_think_start)
            return scores

        if self.state == "NORMAL":
            mask(self._id_call_end)
            mask(self._id_think_end)
            mask(self._id_resp_start)
            mask(self._id_resp_end)
            return scores

        # state == "IN_TOOL_CALL"
        for tid in self._forbidden_in_tool:
            mask(tid)

        if self._current_tool_call_complete_and_valid():
            # Complete schema-valid JSON object: close immediately with <|tool_call_end|>.
            if self._id_call_end is not None and 0 <= self._id_call_end < vocab:
                best = scores[self._id_call_end].item()
                scores.fill_(-torch.inf)
                scores[self._id_call_end] = best if best != -torch.inf else 0.0
            return scores

        # Incomplete or schema-invalid: cannot emit <|tool_call_end|> yet.
        mask(self._id_call_end)

        # Validate top-K candidate tokens (or full vocab for small vocabularies)
        # so the chosen next token preserves a valid JSON object prefix.
        k = min(vocab, vocab if vocab <= 2048 else self.candidate_topk)
        top_vals, top_ids = torch.topk(scores, k)
        valid_ids: list[int] = []
        for idx in range(k):
            if top_vals[idx].item() == -torch.inf:
                continue
            tid = int(top_ids[idx].item())
            candidate_text = self._tool_buffer + self._decode_piece(tid)
            if _is_valid_json_object_prefix(candidate_text, self.allowed_names):
                valid_ids.append(tid)
        if valid_ids:
            masked = torch.full_like(scores, -torch.inf)
            for tid in valid_ids:
                masked[tid] = scores[tid]
            return masked
        return scores
