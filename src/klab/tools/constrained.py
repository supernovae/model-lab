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
    EFFORT_MAX_THINK_TOKENS,
    EFFORT_TOKENS,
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
    """Finite-state logits processor enforcing think/tool isolation, thinking budgets, and JSON Schema validity.

    Enforces three structural invariants during ``klab generate`` / ``klab chat``:
    1. While an unclosed ``<|think_start|>`` block is active, ``<|tool_call_start|>``
       is hard-masked to ``-inf`` (0% tool-call-inside-thinking leakage).
    2. Discrete thinking budgets (``effort`` / ``max_think_tokens``):
       - ``effort="none"`` (or ``max_think_tokens=0``) masks ``<|think_start|>``
         so 0 thinking tokens are generated.
       - Active ``<|think_start|>`` spans receive a soft logit nudge toward
         ``<|think_end|>`` after ``soft_budget_ratio`` of the budget and are
         hard-closed cleanly with ``\\n<|think_end|>\\n`` upon reaching the cap.
    3. Inside ``<|tool_call_start|>...<|tool_call_end|>``, enforces valid JSON
       object structure matching declared tool names and JSON Schema required
       keys and types before allowing ``<|tool_call_end|>``.
    """

    def __init__(
        self,
        tokenizer: Any,
        tools: Sequence[dict[str, Any]] = (),
        *,
        candidate_topk: int = 256,
        effort: str | None = None,
        max_think_tokens: int | None = None,
        soft_budget_ratio: float = 0.90,
    ) -> None:
        if effort is not None and effort not in EFFORT_MAX_THINK_TOKENS:
            raise ValueError(
                f"unsupported effort {effort!r}; expected one of {tuple(EFFORT_MAX_THINK_TOKENS)}"
            )
        if max_think_tokens is not None and max_think_tokens < 0:
            raise ValueError("max_think_tokens must be non-negative")
        self.tokenizer = tokenizer
        self.tools = list(tools)
        self.allowed_names = {_tool_spec(t)[0] for t in self.tools if _tool_spec(t)[0]}
        self.candidate_topk = candidate_topk
        self.effort = effort
        self._explicit_max_think_tokens = (
            max_think_tokens
            if max_think_tokens is not None
            else (EFFORT_MAX_THINK_TOKENS[effort] if effort is not None else None)
        )
        self.active_max_think_tokens: int | None = self._explicit_max_think_tokens
        self.soft_budget_ratio = soft_budget_ratio
        self._id_im_start = tokenizer.token_to_id(IM_START)
        self._id_im_end = tokenizer.token_to_id(IM_END)
        self._id_think_start = tokenizer.token_to_id(THINK_START)
        self._id_think_end = tokenizer.token_to_id(THINK_END)
        self._id_call_start = tokenizer.token_to_id(TOOL_CALL_START)
        self._id_call_end = tokenizer.token_to_id(TOOL_CALL_END)
        self._id_resp_start = tokenizer.token_to_id(TOOL_RESPONSE_START)
        self._id_resp_end = tokenizer.token_to_id(TOOL_RESPONSE_END)
        self._id_eos = tokenizer.token_to_id("<eos>")
        self._effort_id_to_budget: dict[int, int] = {}
        for level, tok in EFFORT_TOKENS.items():
            tid = tokenizer.token_to_id(tok)
            if tid is not None:
                self._effort_id_to_budget[int(tid)] = EFFORT_MAX_THINK_TOKENS[level]
        # Clean closing sequence `\n<|think_end|>\n` when a thinking span hits its hard cap.
        nl_ids = tokenizer.encode("\n", add_special_tokens=False).ids
        self._nl_id: int | None = int(nl_ids[0]) if len(nl_ids) == 1 else None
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
        self._think_tokens_in_span: int = 0
        self._forced_queue: list[int] = []
        self.budget_enforced_closes: int = 0

    def reset(self, prompt_ids: Sequence[int] = ()) -> None:
        """Reset FSM state, honoring any effort tag or already-open tag in the prompt."""
        self.state = "NORMAL"
        self._tool_token_ids.clear()
        self._tool_buffer = ""
        self._think_tokens_in_span = 0
        self._forced_queue.clear()
        self.budget_enforced_closes = 0
        self.active_max_think_tokens = self._explicit_max_think_tokens
        # Auto-detect <|effort_*|> in the active assistant prefix when no explicit cap was given.
        if self._explicit_max_think_tokens is None and self._effort_id_to_budget:
            last_start = 0
            if self._id_im_start is not None:
                for idx, tid in enumerate(prompt_ids):
                    if int(tid) == self._id_im_start:
                        last_start = idx
            for tid in prompt_ids[last_start:]:
                budget = self._effort_id_to_budget.get(int(tid))
                if budget is not None:
                    self.active_max_think_tokens = budget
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
        if self._forced_queue and token_id == self._forced_queue[0]:
            self._forced_queue.pop(0)
        if self.state == "NORMAL":
            if self._id_think_start is not None and token_id == self._id_think_start:
                self.state = "IN_THINK"
                self._think_tokens_in_span = 0
            elif self._id_call_start is not None and token_id == self._id_call_start:
                self.state = "IN_TOOL_CALL"
                self._tool_token_ids.clear()
                self._tool_buffer = ""
        elif self.state == "IN_THINK":
            if self._id_think_end is not None and token_id == self._id_think_end:
                self.state = "NORMAL"
                self._think_tokens_in_span = 0
            else:
                self._think_tokens_in_span += 1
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

    def _force_single_token(self, scores: torch.Tensor, tid: int) -> torch.Tensor:
        best = scores[tid].item()
        scores.fill_(-torch.inf)
        scores[tid] = best if best != -torch.inf else 0.0
        return scores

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
        """Return masked logits respecting the active FSM state and thinking budget."""
        scores = logits.clone()
        vocab = scores.numel()

        def mask(tid: int | None) -> None:
            if tid is not None and 0 <= tid < vocab:
                scores[tid] = -torch.inf

        if self._forced_queue:
            forced_tid = self._forced_queue[0]
            if 0 <= forced_tid < vocab:
                return self._force_single_token(scores, forced_tid)
            self._forced_queue.clear()

        if self.state == "IN_THINK":
            # Hard-mask tool_call_start/end inside active thinking!
            mask(self._id_call_start)
            mask(self._id_call_end)
            mask(self._id_think_start)
            cap = self.active_max_think_tokens
            if (
                cap is not None
                and self._id_think_end is not None
                and 0 <= self._id_think_end < vocab
            ):
                if self._think_tokens_in_span >= cap:
                    # Hard budget cap reached: force-emit `\n<|think_end|>\n` cleanly!
                    self.budget_enforced_closes += 1
                    if self._nl_id is not None and 0 <= self._nl_id < vocab:
                        self._forced_queue = [
                            self._nl_id,
                            self._id_think_end,
                            self._nl_id,
                        ]
                    else:
                        self._forced_queue = [self._id_think_end]
                    return self._force_single_token(scores, self._forced_queue[0])
                if cap > 0:
                    soft_start = int(cap * self.soft_budget_ratio)
                    if self._think_tokens_in_span >= soft_start:
                        # Soft nudge toward closing `<|think_end|>` smoothly.
                        progress = (self._think_tokens_in_span - soft_start) / max(
                            1, cap - soft_start
                        )
                        scores[self._id_think_end] = (
                            scores[self._id_think_end] + 2.0 + 4.0 * progress
                        )
            return scores

        if self.state == "NORMAL":
            mask(self._id_call_end)
            mask(self._id_think_end)
            mask(self._id_resp_start)
            mask(self._id_resp_end)
            if self.active_max_think_tokens == 0:
                # effort_none: 0 thinking tokens permitted -> immediate answer or tool call!
                mask(self._id_think_start)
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
