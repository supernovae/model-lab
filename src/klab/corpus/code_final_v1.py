"""Strictly SEALED 30-task one-shot final qualification suite (``code_final_v1``).

WARNING — ONE-SHOT SEALED BENCHMARK:
``CODE_FINAL_V1_SEALED = True``. Do NOT use ``CODE_FINAL_V1_SUITE`` for model
selection, prompt tuning, corpus iteration, or routine development evaluations.
Use the 10-task ``HELD_OUT_CODE_ORACLE_SUITE`` as the development/regression
tracker, and reserve ``CODE_FINAL_V1_SUITE`` strictly for one-shot final
qualification once Lobe 4 scaling and gating milestones are frozen.

Properties enforced by ``tests/test_code_final_v1.py``:
- 30 distinct, realistic Python bug-repair problems across 6 balanced categories
  (5 tasks per category): ``stateful_sequence``, ``stack_parser``,
  ``interval_schedule``, ``mapping_graph``, ``multibranch_validation``, and
  ``cache_state_machine``.
- Every ``buggy_body`` parses cleanly and FAILS its visible tests.
- Every ``fixed_body`` passes syntax, isolated Ruff (``E4,E7,E9,F``), visible
  tests, and independent fail-closed hidden oracle tests.
- 0% parameter-permutation-invariant ``canonical_python_ast_digest`` overlap and
  0% module/symbol identifier overlap against all train/val archetypes in
  ``code_synth_corpus.py``, all 10 tasks in ``HELD_OUT_CODE_ORACLE_SUITE``, and
  all ``CODE_AIRLOCK_RESERVED_AST_DIGESTS``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import asdict
from typing import Any

from klab.corpus.code_synth_corpus import CodeSynthTaskSpec

CODE_FINAL_V1_SEALED: bool = True
CODE_FINAL_V1_VERSION: str = "code_final_v1"
CODE_FINAL_V1_MANIFEST_SHA256: str = (
    "6b9a479fc77353b8a32b0a9187c29116f2604fe09e7d945e5e2840a863b6cd0f"
)

CODE_FINAL_V1_CATEGORIES: tuple[str, ...] = (
    "stateful_sequence",
    "stack_parser",
    "interval_schedule",
    "mapping_graph",
    "multibranch_validation",
    "cache_state_machine",
)


def _spec(
    *,
    task_id: str,
    category: str,
    module_path: str,
    test_path: str,
    symbol: str,
    module_prefix: str = "",
    buggy_body: str,
    fixed_body: str,
    visible_tests: str,
    hidden_oracle_tests: str,
    prompt: str,
) -> CodeSynthTaskSpec:
    return CodeSynthTaskSpec(
        task_id=task_id,
        category=category,
        module_path=module_path,
        test_path=test_path,
        symbol=symbol,
        helper_source=module_prefix,
        buggy_body=buggy_body.strip(),
        fixed_body=fixed_body.strip(),
        visible_test_source=visible_tests.strip() + "\n",
        hidden_oracle_source=hidden_oracle_tests.strip() + "\n",
        intent_prompts=(prompt,),
        repair_feedbacks=(),
    )


CODE_FINAL_V1_SUITE: tuple[CodeSynthTaskSpec, ...] = (
    # =========================================================================
    # Category 1: stateful_sequence (5 tasks)
    # =========================================================================
    _spec(
        task_id="cf01_max_drawdown_pct",
        category="stateful_sequence",
        module_path="src/seq_ops/drawdown.py",
        test_path="tests/test_drawdown.py",
        symbol="max_drawdown_pct",
        buggy_body="""
def max_drawdown_pct(prices: list[float]) -> float:
    if not prices:
        return 0.0
    if any(p <= 0.0 for p in prices):
        raise ValueError("prices must be strictly positive")
    peak = prices[0]
    worst = 0.0
    for price in prices[1:]:
        if price > peak:
            peak = price
        else:
            drop = ((peak - price) / price) * 100.0
            if drop > worst:
                worst = drop
    return round(worst, 2)
""",
        fixed_body="""
def max_drawdown_pct(prices: list[float]) -> float:
    if not prices:
        return 0.0
    if any(p <= 0.0 for p in prices):
        raise ValueError("prices must be strictly positive")
    peak = prices[0]
    worst = 0.0
    for price in prices[1:]:
        if price > peak:
            peak = price
        else:
            drop = ((peak - price) / peak) * 100.0
            if drop > worst:
                worst = drop
    return round(worst, 2)
""",
        visible_tests="""
from seq_ops.drawdown import max_drawdown_pct


def test_max_drawdown_basic() -> None:
    assert max_drawdown_pct([100.0, 120.0, 90.0, 110.0]) == 25.0
    assert max_drawdown_pct([10.0, 20.0, 30.0]) == 0.0
""",
        hidden_oracle_tests="""
import pytest
from seq_ops.drawdown import max_drawdown_pct


def test_max_drawdown_hidden() -> None:
    assert max_drawdown_pct([]) == 0.0
    assert max_drawdown_pct([50.0]) == 0.0
    assert max_drawdown_pct([200.0, 100.0, 150.0, 50.0]) == 75.0
    with pytest.raises(ValueError):
        max_drawdown_pct([10.0, 0.0, 5.0])
    with pytest.raises(ValueError):
        max_drawdown_pct([-2.0, 5.0])
""",
        prompt=(
            "Fix max_drawdown_pct in src/seq_ops/drawdown.py so drawdown divides "
            "(peak - price) by peak instead of price."
        ),
    ),
    _spec(
        task_id="cf02_circular_subarray_max",
        category="stateful_sequence",
        module_path="src/seq_ops/ring_sum.py",
        test_path="tests/test_ring_sum.py",
        symbol="max_ring_subarray_sum",
        buggy_body="""
def max_ring_subarray_sum(nums: list[int]) -> int:
    if not nums:
        raise ValueError("nums must be non-empty")
    total = 0
    cur_max = 0
    best_max = nums[0]
    cur_min = 0
    best_min = nums[0]
    for x in nums:
        cur_max = max(x, cur_max + x)
        best_max = max(best_max, cur_max)
        cur_min = min(x, cur_min + x)
        best_min = min(best_min, cur_min)
        total += x
    return max(best_max, total - best_min)
""",
        fixed_body="""
def max_ring_subarray_sum(nums: list[int]) -> int:
    if not nums:
        raise ValueError("nums must be non-empty")
    total = 0
    cur_max = 0
    best_max = nums[0]
    cur_min = 0
    best_min = nums[0]
    for x in nums:
        cur_max = max(x, cur_max + x)
        best_max = max(best_max, cur_max)
        cur_min = min(x, cur_min + x)
        best_min = min(best_min, cur_min)
        total += x
    if best_max < 0:
        return best_max
    return max(best_max, total - best_min)
""",
        visible_tests="""
from seq_ops.ring_sum import max_ring_subarray_sum


def test_ring_subarray_all_negative() -> None:
    assert max_ring_subarray_sum([-3, -2, -5]) == -2
    assert max_ring_subarray_sum([5, -3, 5]) == 10
""",
        hidden_oracle_tests="""
import pytest
from seq_ops.ring_sum import max_ring_subarray_sum


def test_ring_subarray_hidden() -> None:
    assert max_ring_subarray_sum([-8]) == -8
    assert max_ring_subarray_sum([1, -2, 3, -2]) == 3
    assert max_ring_subarray_sum([3, -1, 2, -1]) == 4
    assert max_ring_subarray_sum([-10, -1, -4, -7]) == -1
    with pytest.raises(ValueError):
        max_ring_subarray_sum([])
""",
        prompt=(
            "Fix max_ring_subarray_sum in src/seq_ops/ring_sum.py so an all-negative "
            "array returns best_max instead of 0 (total - best_min)."
        ),
    ),
    _spec(
        task_id="cf03_trapped_rainwater",
        category="stateful_sequence",
        module_path="src/seq_ops/basin.py",
        test_path="tests/test_basin.py",
        symbol="trapped_basin_volume",
        buggy_body="""
def trapped_basin_volume(heights: list[int]) -> int:
    if any(h < 0 for h in heights):
        raise ValueError("heights must be non-negative")
    if len(heights) < 3:
        return 0
    left = 0
    right = len(heights) - 1
    left_max = 0
    right_max = 0
    water = 0
    while left < right:
        if heights[left] <= heights[right]:
            if heights[left] > left_max:
                left_max = heights[left]
            else:
                water += heights[right] - heights[left]
            left += 1
        else:
            if heights[right] > right_max:
                right_max = heights[right]
            else:
                water += right_max - heights[right]
            right -= 1
    return water
""",
        fixed_body="""
def trapped_basin_volume(heights: list[int]) -> int:
    if any(h < 0 for h in heights):
        raise ValueError("heights must be non-negative")
    if len(heights) < 3:
        return 0
    left = 0
    right = len(heights) - 1
    left_max = 0
    right_max = 0
    water = 0
    while left < right:
        if heights[left] <= heights[right]:
            if heights[left] > left_max:
                left_max = heights[left]
            else:
                water += left_max - heights[left]
            left += 1
        else:
            if heights[right] > right_max:
                right_max = heights[right]
            else:
                water += right_max - heights[right]
            right -= 1
    return water
""",
        visible_tests="""
from seq_ops.basin import trapped_basin_volume


def test_trapped_basin_basic() -> None:
    assert trapped_basin_volume([0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1]) == 6
    assert trapped_basin_volume([4, 2, 0, 3, 2, 5]) == 9
""",
        hidden_oracle_tests="""
import pytest
from seq_ops.basin import trapped_basin_volume


def test_trapped_basin_hidden() -> None:
    assert trapped_basin_volume([]) == 0
    assert trapped_basin_volume([3, 1]) == 0
    assert trapped_basin_volume([2, 0, 2]) == 2
    assert trapped_basin_volume([1, 2, 3, 4]) == 0
    assert trapped_basin_volume([5, 1, 2, 1, 5]) == 11
    with pytest.raises(ValueError):
        trapped_basin_volume([2, -1, 3])
""",
        prompt=(
            "Fix trapped_basin_volume in src/seq_ops/basin.py so trapped water on the "
            "left pointer is bounded by left_max rather than heights[right]."
        ),
    ),
    _spec(
        task_id="cf04_rolling_median_odd",
        category="stateful_sequence",
        module_path="src/seq_ops/median_win.py",
        test_path="tests/test_median_win.py",
        symbol="rolling_median_odd",
        buggy_body="""
def rolling_median_odd(values: list[float], width: int) -> list[float]:
    if width < 1 or width % 2 == 0:
        raise ValueError("width must be a positive odd integer")
    if len(values) < width:
        return []
    mid = width // 2
    out: list[float] = []
    for start in range(len(values) - width + 1):
        window = values[start : start + width]
        out.append(float(window[mid]))
    return out
""",
        fixed_body="""
def rolling_median_odd(values: list[float], width: int) -> list[float]:
    if width < 1 or width % 2 == 0:
        raise ValueError("width must be a positive odd integer")
    if len(values) < width:
        return []
    mid = width // 2
    out: list[float] = []
    for start in range(len(values) - width + 1):
        window = sorted(values[start : start + width])
        out.append(float(window[mid]))
    return out
""",
        visible_tests="""
from seq_ops.median_win import rolling_median_odd


def test_rolling_median_basic() -> None:
    assert rolling_median_odd([9.0, 1.0, 5.0, 2.0, 8.0], 3) == [5.0, 2.0, 5.0]
""",
        hidden_oracle_tests="""
import pytest
from seq_ops.median_win import rolling_median_odd


def test_rolling_median_hidden() -> None:
    assert rolling_median_odd([4.0, 2.0], 3) == []
    assert rolling_median_odd([7.0, 3.0, 1.0], 1) == [7.0, 3.0, 1.0]
    assert rolling_median_odd([10.0, -2.0, 4.0, 100.0, 3.0], 5) == [4.0]
    with pytest.raises(ValueError):
        rolling_median_odd([1.0, 2.0], 2)
    with pytest.raises(ValueError):
        rolling_median_odd([1.0], 0)
""",
        prompt=(
            "Fix rolling_median_odd in src/seq_ops/median_win.py so each window "
            "is sorted before selecting the middle element."
        ),
    ),
    _spec(
        task_id="cf05_cooldown_triggers",
        category="stateful_sequence",
        module_path="src/seq_ops/cooldown.py",
        test_path="tests/test_cooldown.py",
        symbol="count_cooled_triggers",
        buggy_body="""
def count_cooled_triggers(
    events: list[tuple[int, float]],
    limit: float,
    min_gap: int,
) -> int:
    if min_gap < 0:
        raise ValueError("min_gap must be non-negative")
    fired = 0
    last_ts: int | None = None
    for ts, val in events:
        if val >= limit:
            if last_ts is None or (ts - last_ts) > min_gap:
                fired += 1
                last_ts = ts
    return fired
""",
        fixed_body="""
def count_cooled_triggers(
    events: list[tuple[int, float]],
    limit: float,
    min_gap: int,
) -> int:
    if min_gap < 0:
        raise ValueError("min_gap must be non-negative")
    fired = 0
    last_ts: int | None = None
    for ts, val in events:
        if val >= limit:
            if last_ts is None or (ts - last_ts) >= min_gap:
                fired += 1
                last_ts = ts
    return fired
""",
        visible_tests="""
from seq_ops.cooldown import count_cooled_triggers


def test_cooled_triggers_exact_gap() -> None:
    ev = [(0, 10.0), (5, 12.0), (10, 15.0), (14, 15.0), (20, 10.0)]
    assert count_cooled_triggers(ev, 10.0, 10) == 3
""",
        hidden_oracle_tests="""
import pytest
from seq_ops.cooldown import count_cooled_triggers


def test_cooled_triggers_hidden() -> None:
    assert count_cooled_triggers([], 5.0, 3) == 0
    assert count_cooled_triggers([(1, 9.0), (2, 11.0), (2, 12.0)], 10.0, 0) == 2
    assert count_cooled_triggers([(0, 10.0), (4, 10.0), (5, 10.0), (10, 10.0)], 10.0, 5) == 3
    with pytest.raises(ValueError):
        count_cooled_triggers([], 1.0, -1)
""",
        prompt=(
            "Fix count_cooled_triggers in src/seq_ops/cooldown.py so a trigger "
            "fires when elapsed time since the previous trigger is at least min_gap."
        ),
    ),
    # =========================================================================
    # Category 2: stack_parser (5 tasks)
    # =========================================================================
    _spec(
        task_id="cf06_infix_precedence_eval",
        category="stack_parser",
        module_path="src/parse_ops/infix_calc.py",
        test_path="tests/test_infix_calc.py",
        symbol="eval_infix_precedence",
        buggy_body="""
def eval_infix_precedence(expr: str) -> int:
    s = expr.replace(" ", "")
    if not s:
        raise ValueError("empty expression")
    vals: list[int] = []
    ops: list[str] = []
    prec = {"+": 1, "-": 1, "*": 2, "/": 2}

    def apply_top() -> None:
        op = ops.pop()
        rhs = vals.pop()
        lhs = vals.pop()
        if op == "+":
            vals.append(lhs + rhs)
        elif op == "-":
            vals.append(lhs - rhs)
        elif op == "*":
            vals.append(lhs * rhs)
        else:
            if rhs == 0:
                raise ValueError("division by zero")
            vals.append(int(lhs / rhs))

    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isdigit():
            num = 0
            while i < len(s) and s[i].isdigit():
                num = num * 10 + int(s[i])
                i += 1
            vals.append(num)
            continue
        if ch == "(":
            ops.append(ch)
        elif ch == ")":
            while ops and ops[-1] != "(":
                apply_top()
            if not ops:
                raise ValueError("unmatched )")
            ops.pop()
        elif ch in prec:
            while ops and ops[-1] in prec and prec[ops[-1]] > prec[ch]:
                apply_top()
            ops.append(ch)
        else:
            raise ValueError(f"unexpected character: {ch}")
        i += 1
    while ops:
        if ops[-1] == "(":
            raise ValueError("unmatched (")
        apply_top()
    if len(vals) != 1:
        raise ValueError("malformed expression")
    return vals[0]
""",
        fixed_body="""
def eval_infix_precedence(expr: str) -> int:
    s = expr.replace(" ", "")
    if not s:
        raise ValueError("empty expression")
    vals: list[int] = []
    ops: list[str] = []
    prec = {"+": 1, "-": 1, "*": 2, "/": 2}

    def apply_top() -> None:
        op = ops.pop()
        rhs = vals.pop()
        lhs = vals.pop()
        if op == "+":
            vals.append(lhs + rhs)
        elif op == "-":
            vals.append(lhs - rhs)
        elif op == "*":
            vals.append(lhs * rhs)
        else:
            if rhs == 0:
                raise ValueError("division by zero")
            vals.append(int(lhs / rhs))

    i = 0
    while i < len(s):
        ch = s[i]
        if ch.isdigit():
            num = 0
            while i < len(s) and s[i].isdigit():
                num = num * 10 + int(s[i])
                i += 1
            vals.append(num)
            continue
        if ch == "(":
            ops.append(ch)
        elif ch == ")":
            while ops and ops[-1] != "(":
                apply_top()
            if not ops:
                raise ValueError("unmatched )")
            ops.pop()
        elif ch in prec:
            while ops and ops[-1] in prec and prec[ops[-1]] >= prec[ch]:
                apply_top()
            ops.append(ch)
        else:
            raise ValueError(f"unexpected character: {ch}")
        i += 1
    while ops:
        if ops[-1] == "(":
            raise ValueError("unmatched (")
        apply_top()
    if len(vals) != 1:
        raise ValueError("malformed expression")
    return vals[0]
""",
        visible_tests="""
from parse_ops.infix_calc import eval_infix_precedence


def test_infix_left_associativity() -> None:
    assert eval_infix_precedence("10 - 3 - 2") == 5
    assert eval_infix_precedence("2 + 3 * (4 - 1)") == 11
""",
        hidden_oracle_tests="""
import pytest
from parse_ops.infix_calc import eval_infix_precedence


def test_infix_hidden() -> None:
    assert eval_infix_precedence("20 / 4 / 2") == 2
    assert eval_infix_precedence("(18 - 6) / 3 + 7 - 2 * 3") == 5
    assert eval_infix_precedence("42") == 42
    with pytest.raises(ValueError):
        eval_infix_precedence("")
    with pytest.raises(ValueError):
        eval_infix_precedence("5 / 0")
    with pytest.raises(ValueError):
        eval_infix_precedence("(1 + 2")
""",
        prompt=(
            "Fix eval_infix_precedence in src/parse_ops/infix_calc.py so equal-precedence "
            "operators evaluate left-to-right (>= instead of >)."
        ),
    ),
    _spec(
        task_id="cf07_decode_repeat_expr",
        category="stack_parser",
        module_path="src/parse_ops/repeat_dec.py",
        test_path="tests/test_repeat_dec.py",
        symbol="decode_counted_groups",
        buggy_body="""
def decode_counted_groups(encoded: str) -> str:
    stack: list[tuple[list[str], int]] = []
    cur: list[str] = []
    count = 0
    for ch in encoded:
        if ch.isdigit():
            count = int(ch)
        elif ch == "[":
            stack.append((cur, count))
            cur = []
            count = 0
        elif ch == "]":
            if not stack:
                raise ValueError("unmatched closing bracket")
            prev, mult = stack.pop()
            cur = prev + ["".join(cur) * mult]
        else:
            cur.append(ch)
    if stack:
        raise ValueError("unclosed bracket")
    return "".join(cur)
""",
        fixed_body="""
def decode_counted_groups(encoded: str) -> str:
    stack: list[tuple[list[str], int]] = []
    cur: list[str] = []
    count = 0
    for ch in encoded:
        if ch.isdigit():
            count = count * 10 + int(ch)
        elif ch == "[":
            stack.append((cur, count))
            cur = []
            count = 0
        elif ch == "]":
            if not stack:
                raise ValueError("unmatched closing bracket")
            prev, mult = stack.pop()
            cur = prev + ["".join(cur) * mult]
        else:
            cur.append(ch)
    if stack:
        raise ValueError("unclosed bracket")
    return "".join(cur)
""",
        visible_tests="""
from parse_ops.repeat_dec import decode_counted_groups


def test_decode_counted_groups_multidigit() -> None:
    assert decode_counted_groups("12[a]") == "a" * 12
    assert decode_counted_groups("2[ab3[c]]") == "abcccabccc"
""",
        hidden_oracle_tests="""
import pytest
from parse_ops.repeat_dec import decode_counted_groups


def test_decode_counted_groups_hidden() -> None:
    assert decode_counted_groups("") == ""
    assert decode_counted_groups("0[xyz]ok") == "ok"
    assert decode_counted_groups("3[a2[b]]10[c]") == "abbabbabb" + "c" * 10
    with pytest.raises(ValueError):
        decode_counted_groups("2[abc")
    with pytest.raises(ValueError):
        decode_counted_groups("abc]")
""",
        prompt=(
            "Fix decode_counted_groups in src/parse_ops/repeat_dec.py so "
            "multi-digit repeat counts accumulate via count * 10 + int(ch)."
        ),
    ),
    _spec(
        task_id="cf08_csv_quoted_split",
        category="stack_parser",
        module_path="src/parse_ops/csv_row.py",
        test_path="tests/test_csv_row.py",
        symbol="split_quoted_csv",
        buggy_body="""
def split_quoted_csv(line: str) -> list[str]:
    fields: list[str] = []
    buf: list[str] = []
    in_quotes = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == '"':
            if in_quotes and i + 1 < len(line) and line[i + 1] == '"':
                buf.append('"')
                i += 2
                continue
            in_quotes = not in_quotes
        elif ch == ",":
            fields.append("".join(buf))
            buf.clear()
        else:
            buf.append(ch)
        i += 1
    if in_quotes:
        raise ValueError("unclosed quote")
    fields.append("".join(buf))
    return fields
""",
        fixed_body="""
def split_quoted_csv(line: str) -> list[str]:
    fields: list[str] = []
    buf: list[str] = []
    in_quotes = False
    i = 0
    while i < len(line):
        ch = line[i]
        if ch == '"':
            if in_quotes and i + 1 < len(line) and line[i + 1] == '"':
                buf.append('"')
                i += 2
                continue
            in_quotes = not in_quotes
        elif ch == "," and not in_quotes:
            fields.append("".join(buf))
            buf.clear()
        else:
            buf.append(ch)
        i += 1
    if in_quotes:
        raise ValueError("unclosed quote")
    fields.append("".join(buf))
    return fields
""",
        visible_tests='''
from parse_ops.csv_row import split_quoted_csv


def test_split_quoted_csv_basic() -> None:
    assert split_quoted_csv('a,"b,c",d') == ["a", "b,c", "d"]
    assert split_quoted_csv('"say ""hi""",42') == ['say "hi"', "42"]
''',
        hidden_oracle_tests="""
import pytest
from parse_ops.csv_row import split_quoted_csv


def test_split_quoted_csv_hidden() -> None:
    assert split_quoted_csv("") == [""]
    assert split_quoted_csv(',"x,y,z",') == ["", "x,y,z", ""]
    assert split_quoted_csv('"a,""b"",c",1,2') == ['a,"b",c', "1", "2"]
    with pytest.raises(ValueError):
        split_quoted_csv('a,"unterminated')
""",
        prompt=(
            "Fix split_quoted_csv in src/parse_ops/csv_row.py so commas inside "
            "double-quoted fields are kept inside the field rather than splitting."
        ),
    ),
    _spec(
        task_id="cf09_html_tag_depth",
        category="stack_parser",
        module_path="src/parse_ops/tags.py",
        test_path="tests/test_tags.py",
        symbol="max_tag_nesting",
        buggy_body="""
def max_tag_nesting(tokens: list[str]) -> int:
    stack: list[str] = []
    max_depth = 0
    for tok in tokens:
        if tok.startswith("</") and tok.endswith(">"):
            if not stack:
                raise ValueError("unexpected closing tag")
            stack.pop()
        elif tok.startswith("<") and tok.endswith(">"):
            tag = tok[1:-1]
            stack.append(tag)
            if len(stack) > max_depth:
                max_depth = len(stack)
    return max_depth
""",
        fixed_body="""
def max_tag_nesting(tokens: list[str]) -> int:
    stack: list[str] = []
    max_depth = 0
    for tok in tokens:
        if tok.startswith("</") and tok.endswith(">"):
            tag = tok[2:-1]
            if not stack or stack[-1] != tag:
                raise ValueError("mismatched closing tag")
            stack.pop()
        elif tok.startswith("<") and tok.endswith(">"):
            tag = tok[1:-1]
            stack.append(tag)
            if len(stack) > max_depth:
                max_depth = len(stack)
    if stack:
        raise ValueError("unclosed tag")
    return max_depth
""",
        visible_tests="""
import pytest
from parse_ops.tags import max_tag_nesting


def test_tag_nesting_basic() -> None:
    assert max_tag_nesting(["<a>", "<b>", "</b>", "</a>"]) == 2
    with pytest.raises(ValueError):
        max_tag_nesting(["<a>", "<b>", "</a>", "</b>"])
""",
        hidden_oracle_tests="""
import pytest
from parse_ops.tags import max_tag_nesting


def test_tag_nesting_hidden() -> None:
    assert max_tag_nesting([]) == 0
    assert max_tag_nesting(["<x>", "<y>", "<z>", "</z>", "</y>", "</x>"]) == 3
    with pytest.raises(ValueError):
        max_tag_nesting(["<a>", "<b>", "</b>"])
    with pytest.raises(ValueError):
        max_tag_nesting(["</a>"])
""",
        prompt=(
            "Fix max_tag_nesting in src/parse_ops/tags.py so closing tags must "
            "match the top of the stack and any unclosed tags raise ValueError."
        ),
    ),
    _spec(
        task_id="cf10_indent_blocks",
        category="stack_parser",
        module_path="src/parse_ops/blocks.py",
        test_path="tests/test_blocks.py",
        symbol="max_indent_depth",
        buggy_body="""
def max_indent_depth(lines: list[str], tab_width: int = 4) -> int:
    if tab_width <= 0:
        raise ValueError("tab_width must be positive")
    prev_level = 0
    max_level = 0
    for line in lines:
        if not line.strip():
            continue
        spaces = len(line) - len(line.lstrip(" "))
        if spaces % tab_width != 0:
            raise ValueError("misaligned indentation")
        level = spaces // tab_width
        if level > max_level:
            max_level = level
        prev_level = level
    return max_level
""",
        fixed_body="""
def max_indent_depth(lines: list[str], tab_width: int = 4) -> int:
    if tab_width <= 0:
        raise ValueError("tab_width must be positive")
    prev_level = 0
    max_level = 0
    for line in lines:
        if not line.strip():
            continue
        spaces = len(line) - len(line.lstrip(" "))
        if spaces % tab_width != 0:
            raise ValueError("misaligned indentation")
        level = spaces // tab_width
        if level > prev_level + 1:
            raise ValueError("indentation jump exceeds one level")
        if level > max_level:
            max_level = level
        prev_level = level
    return max_level
""",
        visible_tests="""
import pytest
from parse_ops.blocks import max_indent_depth


def test_indent_depth_basic() -> None:
    assert max_indent_depth(["a", "    b", "        c", "d"]) == 2
    with pytest.raises(ValueError):
        max_indent_depth(["a", "        jumped"])
""",
        hidden_oracle_tests="""
import pytest
from parse_ops.blocks import max_indent_depth


def test_indent_depth_hidden() -> None:
    assert max_indent_depth(["", "   "]) == 0
    assert max_indent_depth(["root", "  child", "    leaf"], tab_width=2) == 2
    with pytest.raises(ValueError):
        max_indent_depth(["   odd"], tab_width=2)
    with pytest.raises(ValueError):
        max_indent_depth(["        leading_jump"])
    with pytest.raises(ValueError):
        max_indent_depth(["a"], tab_width=0)
""",
        prompt=(
            "Fix max_indent_depth in src/parse_ops/blocks.py so increasing "
            "indentation by more than one level in a single step raises ValueError."
        ),
    ),
    # =========================================================================
    # Category 3: interval_schedule (5 tasks)
    # =========================================================================
    _spec(
        task_id="cf11_weighted_job_schedule",
        category="interval_schedule",
        module_path="src/sched_ops/weighted_jobs.py",
        test_path="tests/test_weighted_jobs.py",
        symbol="max_nonoverlap_weight",
        buggy_body="""
def max_nonoverlap_weight(jobs: list[tuple[int, int, int]]) -> int:
    valid = [(s, e, w) for s, e, w in jobs if e > s and w > 0]
    if not valid:
        return 0
    valid.sort(key=lambda j: j[1])
    ends = [j[1] for j in valid]
    dp = [0] * (len(valid) + 1)
    for i, (start, _end, weight) in enumerate(valid, start=1):
        lo, hi = 0, i - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ends[mid] < start:
                lo = mid + 1
            else:
                hi = mid
        take = weight + dp[lo]
        dp[i] = max(dp[i - 1], take)
    return dp[-1]
""",
        fixed_body="""
def max_nonoverlap_weight(jobs: list[tuple[int, int, int]]) -> int:
    valid = [(s, e, w) for s, e, w in jobs if e > s and w > 0]
    if not valid:
        return 0
    valid.sort(key=lambda j: j[1])
    ends = [j[1] for j in valid]
    dp = [0] * (len(valid) + 1)
    for i, (start, _end, weight) in enumerate(valid, start=1):
        lo, hi = 0, i - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if ends[mid] <= start:
                lo = mid + 1
            else:
                hi = mid
        take = weight + dp[lo]
        dp[i] = max(dp[i - 1], take)
    return dp[-1]
""",
        visible_tests="""
from sched_ops.weighted_jobs import max_nonoverlap_weight


def test_weighted_jobs_touching() -> None:
    jobs = [(0, 3, 5), (3, 6, 6), (1, 5, 10)]
    assert max_nonoverlap_weight(jobs) == 11
    assert max_nonoverlap_weight([(0, 4, 7), (2, 6, 9)]) == 9
""",
        hidden_oracle_tests="""
from sched_ops.weighted_jobs import max_nonoverlap_weight


def test_weighted_jobs_hidden() -> None:
    assert max_nonoverlap_weight([]) == 0
    assert max_nonoverlap_weight([(5, 5, 10), (4, 2, 8), (0, 2, 0)]) == 0
    jobs = [(0, 2, 4), (2, 4, 5), (4, 6, 6), (1, 5, 12)]
    assert max_nonoverlap_weight(jobs) == 15
    jobs2 = [(0, 10, 20), (0, 3, 5), (3, 7, 6), (7, 10, 7)]
    assert max_nonoverlap_weight(jobs2) == 20
""",
        prompt=(
            "Fix max_nonoverlap_weight in src/sched_ops/weighted_jobs.py so back-to-back "
            "half-open jobs where prev_end == start are compatible (<= instead of <)."
        ),
    ),
    _spec(
        task_id="cf12_interval_point_cover",
        category="interval_schedule",
        module_path="src/sched_ops/stab_pts.py",
        test_path="tests/test_stab_pts.py",
        symbol="min_stabbing_points",
        buggy_body="""
def min_stabbing_points(spans: list[tuple[int, int]]) -> list[int]:
    if any(lo > hi for lo, hi in spans):
        raise ValueError("interval start exceeds end")
    if not spans:
        return []
    ordered = sorted(spans)
    points: list[int] = []
    for lo, hi in ordered:
        if not points or points[-1] < lo:
            points.append(hi)
    return points
""",
        fixed_body="""
def min_stabbing_points(spans: list[tuple[int, int]]) -> list[int]:
    if any(lo > hi for lo, hi in spans):
        raise ValueError("interval start exceeds end")
    if not spans:
        return []
    ordered = sorted(spans, key=lambda pair: (pair[1], pair[0]))
    points: list[int] = []
    for lo, hi in ordered:
        if not points or points[-1] < lo:
            points.append(hi)
    return points
""",
        visible_tests="""
from sched_ops.stab_pts import min_stabbing_points


def test_stabbing_nested_intervals() -> None:
    spans = [(0, 100), (2, 5), (10, 12)]
    assert min_stabbing_points(spans) == [5, 12]
""",
        hidden_oracle_tests="""
import pytest
from sched_ops.stab_pts import min_stabbing_points


def test_stabbing_hidden() -> None:
    assert min_stabbing_points([]) == []
    assert min_stabbing_points([(1, 4), (2, 5), (3, 6)]) == [4]
    assert min_stabbing_points([(0, 10), (1, 3), (4, 6), (7, 9)]) == [3, 6, 9]
    assert min_stabbing_points([(5, 5), (5, 8)]) == [5]
    with pytest.raises(ValueError):
        min_stabbing_points([(8, 3)])
""",
        prompt=(
            "Fix min_stabbing_points in src/sched_ops/stab_pts.py so closed intervals "
            "are sorted greedily by right endpoint (pair[1], pair[0]) rather than start."
        ),
    ),
    _spec(
        task_id="cf13_interval_intersect",
        category="interval_schedule",
        module_path="src/sched_ops/intersect.py",
        test_path="tests/test_intersect.py",
        symbol="intersect_sorted_spans",
        buggy_body="""
def intersect_sorted_spans(
    first: list[tuple[int, int]],
    second: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    i = 0
    j = 0
    result: list[tuple[int, int]] = []
    while i < len(first) and j < len(second):
        lo = max(first[i][0], second[j][0])
        hi = min(first[i][1], second[j][1])
        if lo < hi:
            result.append((lo, hi))
        i += 1
        j += 1
    return result
""",
        fixed_body="""
def intersect_sorted_spans(
    first: list[tuple[int, int]],
    second: list[tuple[int, int]],
) -> list[tuple[int, int]]:
    i = 0
    j = 0
    result: list[tuple[int, int]] = []
    while i < len(first) and j < len(second):
        lo = max(first[i][0], second[j][0])
        hi = min(first[i][1], second[j][1])
        if lo < hi:
            result.append((lo, hi))
        if first[i][1] < second[j][1]:
            i += 1
        else:
            j += 1
    return result
""",
        visible_tests="""
from sched_ops.intersect import intersect_sorted_spans


def test_intersect_sorted_basic() -> None:
    a = [(0, 10), (15, 25)]
    b = [(2, 4), (6, 18), (20, 30)]
    assert intersect_sorted_spans(a, b) == [(2, 4), (6, 10), (15, 18), (20, 25)]
""",
        hidden_oracle_tests="""
from sched_ops.intersect import intersect_sorted_spans


def test_intersect_sorted_hidden() -> None:
    assert intersect_sorted_spans([], [(1, 5)]) == []
    assert intersect_sorted_spans([(0, 5)], [(5, 10)]) == []
    assert intersect_sorted_spans([(0, 100)], [(1, 2), (10, 20), (50, 60)]) == [
        (1, 2),
        (10, 20),
        (50, 60),
    ]
""",
        prompt=(
            "Fix intersect_sorted_spans in src/sched_ops/intersect.py to advance "
            "only the pointer whose interval ends earlier instead of both."
        ),
    ),
    _spec(
        task_id="cf14_clipped_overlap_hours",
        category="interval_schedule",
        module_path="src/sched_ops/span_clip.py",
        test_path="tests/test_span_clip.py",
        symbol="clipped_overlap_hours",
        buggy_body="""
def clipped_overlap_hours(
    spans: list[tuple[float, float]],
    win_start: float,
    win_end: float,
) -> float:
    if win_start > win_end:
        raise ValueError("win_start must not exceed win_end")
    total = 0.0
    for s, e in spans:
        lo = max(s, win_start)
        hi = min(e, win_end)
        if hi > lo:
            total += hi - lo
    return round(total, 4)
""",
        fixed_body="""
def clipped_overlap_hours(
    spans: list[tuple[float, float]],
    win_start: float,
    win_end: float,
) -> float:
    if win_start > win_end:
        raise ValueError("win_start must not exceed win_end")
    clipped: list[tuple[float, float]] = []
    for s, e in spans:
        lo = max(s, win_start)
        hi = min(e, win_end)
        if hi > lo:
            clipped.append((lo, hi))
    if not clipped:
        return 0.0
    clipped.sort()
    merged_lo, merged_hi = clipped[0]
    total = 0.0
    for lo, hi in clipped[1:]:
        if lo <= merged_hi:
            if hi > merged_hi:
                merged_hi = hi
        else:
            total += merged_hi - merged_lo
            merged_lo, merged_hi = lo, hi
    total += merged_hi - merged_lo
    return round(total, 4)
""",
        visible_tests="""
from sched_ops.span_clip import clipped_overlap_hours


def test_clipped_overlap_merges() -> None:
    assert clipped_overlap_hours([(0.0, 6.0), (4.0, 10.0)], 2.0, 8.0) == 6.0
""",
        hidden_oracle_tests="""
import pytest
from sched_ops.span_clip import clipped_overlap_hours


def test_clipped_overlap_hidden() -> None:
    assert clipped_overlap_hours([], 0.0, 10.0) == 0.0
    assert clipped_overlap_hours([(1.0, 5.0), (2.0, 3.0), (7.0, 9.0)], 0.0, 10.0) == 6.0
    assert clipped_overlap_hours([(12.0, 15.0)], 0.0, 10.0) == 0.0
    with pytest.raises(ValueError):
        clipped_overlap_hours([], 5.0, 2.0)
""",
        prompt=(
            "Fix clipped_overlap_hours in src/sched_ops/span_clip.py so overlapping "
            "clipped intervals are merged before summing covered duration."
        ),
    ),
    _spec(
        task_id="cf15_earliest_deadline",
        category="interval_schedule",
        module_path="src/sched_ops/edf.py",
        test_path="tests/test_edf.py",
        symbol="max_on_time_jobs",
        module_prefix="import heapq\n",
        buggy_body="""
def max_on_time_jobs(jobs: list[tuple[int, int]]) -> int:
    ordered = sorted(jobs, key=lambda pair: pair[0])
    elapsed = 0
    done = 0
    for duration, deadline in ordered:
        if duration <= 0:
            raise ValueError("duration must be positive")
        if elapsed + duration <= deadline:
            elapsed += duration
            done += 1
    return done
""",
        fixed_body="""
def max_on_time_jobs(jobs: list[tuple[int, int]]) -> int:
    ordered = sorted(jobs, key=lambda pair: pair[1])
    elapsed = 0
    max_heap: list[int] = []
    for duration, deadline in ordered:
        if duration <= 0:
            raise ValueError("duration must be positive")
        elapsed += duration
        heapq.heappush(max_heap, -duration)
        if elapsed > deadline:
            elapsed += heapq.heappop(max_heap)
    return len(max_heap)
""",
        visible_tests="""
from sched_ops.edf import max_on_time_jobs


def test_max_on_time_jobs_basic() -> None:
    jobs = [(5, 5), (4, 6), (2, 7)]
    assert max_on_time_jobs(jobs) == 2
    assert max_on_time_jobs([(3, 4), (4, 5), (2, 6), (2, 7)]) == 3
""",
        hidden_oracle_tests="""
import pytest
from sched_ops.edf import max_on_time_jobs


def test_max_on_time_jobs_hidden() -> None:
    assert max_on_time_jobs([]) == 0
    assert max_on_time_jobs([(10, 5)]) == 0
    assert max_on_time_jobs([(100, 200), (200, 1300), (1000, 1250), (2000, 3200)]) == 3
    with pytest.raises(ValueError):
        max_on_time_jobs([(0, 5)])
""",
        prompt=(
            "Fix max_on_time_jobs in src/sched_ops/edf.py to sort by deadline "
            "and drop the longest scheduled job whenever elapsed exceeds deadline."
        ),
    ),
    # =========================================================================
    # Category 4: mapping_graph (5 tasks)
    # =========================================================================
    _spec(
        task_id="cf16_topo_order",
        category="mapping_graph",
        module_path="src/graph_ops/topo.py",
        test_path="tests/test_topo.py",
        symbol="lex_topo_sort",
        module_prefix="import heapq\n",
        buggy_body="""
def lex_topo_sort(edges: dict[str, list[str]]) -> list[str]:
    indeg: dict[str, int] = {node: 0 for node in edges}
    for src, nbrs in edges.items():
        for dst in nbrs:
            indeg.setdefault(dst, 0)
            indeg[dst] += 1
    ready = [n for n, deg in indeg.items() if deg == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        cur = heapq.heappop(ready)
        order.append(cur)
        for dst in edges.get(cur, ()):
            indeg[dst] -= 1
            if indeg[dst] == 0:
                heapq.heappush(ready, dst)
    return order
""",
        fixed_body="""
def lex_topo_sort(edges: dict[str, list[str]]) -> list[str]:
    indeg: dict[str, int] = {node: 0 for node in edges}
    for src, nbrs in edges.items():
        for dst in nbrs:
            indeg.setdefault(dst, 0)
            indeg[dst] += 1
    ready = [n for n, deg in indeg.items() if deg == 0]
    heapq.heapify(ready)
    order: list[str] = []
    while ready:
        cur = heapq.heappop(ready)
        order.append(cur)
        for dst in edges.get(cur, ()):
            indeg[dst] -= 1
            if indeg[dst] == 0:
                heapq.heappush(ready, dst)
    if len(order) != len(indeg):
        raise ValueError("cycle detected in dependency graph")
    return order
""",
        visible_tests="""
import pytest
from graph_ops.topo import lex_topo_sort


def test_lex_topo_sort_basic() -> None:
    assert lex_topo_sort({"b": ["c"], "a": ["c"], "c": []}) == ["a", "b", "c"]
    with pytest.raises(ValueError):
        lex_topo_sort({"a": ["b"], "b": ["a"]})
""",
        hidden_oracle_tests="""
import pytest
from graph_ops.topo import lex_topo_sort


def test_lex_topo_sort_hidden() -> None:
    assert lex_topo_sort({}) == []
    assert lex_topo_sort({"z": ["m"], "a": ["m"]}) == ["a", "z", "m"]
    with pytest.raises(ValueError):
        lex_topo_sort({"a": ["b"], "b": ["c"], "c": ["b"]})
""",
        prompt=(
            "Fix lex_topo_sort in src/graph_ops/topo.py so graphs containing a "
            "cycle raise ValueError instead of returning a partial ordering."
        ),
    ),
    _spec(
        task_id="cf17_shortest_hops",
        category="mapping_graph",
        module_path="src/graph_ops/bfs.py",
        test_path="tests/test_bfs.py",
        symbol="shortest_hop_distance",
        module_prefix="from collections import deque\n",
        buggy_body="""
def shortest_hop_distance(adj: dict[str, list[str]], src: str, dst: str) -> int:
    if src not in adj:
        return -1
    visited = {src}
    queue: deque[tuple[str, int]] = deque([(src, 0)])
    while queue:
        node, dist = queue.popleft()
        for nbr in adj.get(node, ()):
            if nbr == dst:
                return dist + 1
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, dist + 1))
    return -1
""",
        fixed_body="""
def shortest_hop_distance(adj: dict[str, list[str]], src: str, dst: str) -> int:
    if src == dst:
        return 0 if src in adj else -1
    if src not in adj:
        return -1
    visited = {src}
    queue: deque[tuple[str, int]] = deque([(src, 0)])
    while queue:
        node, dist = queue.popleft()
        for nbr in adj.get(node, ()):
            if nbr == dst:
                return dist + 1
            if nbr not in visited:
                visited.add(nbr)
                queue.append((nbr, dist + 1))
    return -1
""",
        visible_tests="""
from graph_ops.bfs import shortest_hop_distance


def test_shortest_hops_basic() -> None:
    g = {"a": ["b", "c"], "b": ["d"], "c": ["d"], "d": []}
    assert shortest_hop_distance(g, "a", "a") == 0
    assert shortest_hop_distance(g, "a", "d") == 2
""",
        hidden_oracle_tests="""
from graph_ops.bfs import shortest_hop_distance


def test_shortest_hops_hidden() -> None:
    g = {"a": ["b"], "b": ["a"], "c": []}
    assert shortest_hop_distance(g, "a", "a") == 0
    assert shortest_hop_distance(g, "a", "c") == -1
    assert shortest_hop_distance(g, "missing", "missing") == -1
    assert shortest_hop_distance({"x": ["y"], "y": ["z"], "z": []}, "x", "z") == 2
""",
        prompt=(
            "Fix shortest_hop_distance in src/graph_ops/bfs.py so src == dst "
            "returns 0 when src exists in the graph and -1 otherwise."
        ),
    ),
    _spec(
        task_id="cf18_bipartite_check",
        category="mapping_graph",
        module_path="src/graph_ops/bipartite.py",
        test_path="tests/test_bipartite.py",
        symbol="bipartite_max_part",
        module_prefix="from collections import deque\n",
        buggy_body="""
def bipartite_max_part(edges: list[tuple[str, str]]) -> int:
    adj: dict[str, set[str]] = {}
    for u, v in edges:
        if u == v:
            return -1
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    color: dict[str, int] = {}
    best_total = 0
    for start in sorted(adj):
        if start in color:
            continue
        color[start] = 0
        counts = [1, 0]
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            for nbr in adj[cur]:
                if nbr not in color:
                    color[nbr] = 1 - color[cur]
                    counts[color[nbr]] += 1
                    queue.append(nbr)
                elif color[nbr] != color[cur]:
                    return -1
        best_total += max(counts)
    return best_total
""",
        fixed_body="""
def bipartite_max_part(edges: list[tuple[str, str]]) -> int:
    adj: dict[str, set[str]] = {}
    for u, v in edges:
        if u == v:
            return -1
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)
    color: dict[str, int] = {}
    best_total = 0
    for start in sorted(adj):
        if start in color:
            continue
        color[start] = 0
        counts = [1, 0]
        queue: deque[str] = deque([start])
        while queue:
            cur = queue.popleft()
            for nbr in adj[cur]:
                if nbr not in color:
                    color[nbr] = 1 - color[cur]
                    counts[color[nbr]] += 1
                    queue.append(nbr)
                elif color[nbr] == color[cur]:
                    return -1
        best_total += max(counts)
    return best_total
""",
        visible_tests="""
from graph_ops.bipartite import bipartite_max_part


def test_bipartite_star_and_odd_cycle() -> None:
    assert bipartite_max_part([("a", "b"), ("a", "c"), ("a", "d")]) == 3
    assert bipartite_max_part([("a", "b"), ("b", "c"), ("c", "a")]) == -1
""",
        hidden_oracle_tests="""
from graph_ops.bipartite import bipartite_max_part


def test_bipartite_hidden() -> None:
    assert bipartite_max_part([]) == 0
    assert bipartite_max_part([("x", "x")]) == -1
    # Two disconnected bipartite components: K_{1,2} (max 2) + even 4-cycle (max 2)
    edges = [("a", "b"), ("a", "c"), ("p", "q"), ("q", "r"), ("r", "s"), ("s", "p")]
    assert bipartite_max_part(edges) == 4
""",
        prompt=(
            "Fix bipartite_max_part in src/graph_ops/bipartite.py so an odd-cycle "
            "conflict triggers when color[nbr] == color[cur] instead of !=."
        ),
    ),
    _spec(
        task_id="cf19_connected_components",
        category="mapping_graph",
        module_path="src/graph_ops/cc.py",
        test_path="tests/test_cc.py",
        symbol="count_undirected_components",
        buggy_body="""
def count_undirected_components(adj: dict[str, list[str]]) -> int:
    visited: set[str] = set()
    components = 0
    for node in adj:
        if node in visited:
            continue
        components += 1
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for nbr in adj.get(cur, ()):
                if nbr not in visited:
                    stack.append(nbr)
    return components
""",
        fixed_body="""
def count_undirected_components(adj: dict[str, list[str]]) -> int:
    undirected: dict[str, set[str]] = {n: set() for n in adj}
    for src, nbrs in adj.items():
        for dst in nbrs:
            undirected.setdefault(dst, set()).add(src)
            undirected[src].add(dst)
    visited: set[str] = set()
    components = 0
    for node in undirected:
        if node in visited:
            continue
        components += 1
        stack = [node]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for nbr in undirected[cur]:
                if nbr not in visited:
                    stack.append(nbr)
    return components
""",
        visible_tests="""
from graph_ops.cc import count_undirected_components


def test_undirected_components_asymmetric_input() -> None:
    assert count_undirected_components({"a": ["b"], "b": [], "c": ["b"]}) == 1
    assert count_undirected_components({"a": ["b"], "c": ["d"]}) == 2
""",
        hidden_oracle_tests="""
from graph_ops.cc import count_undirected_components


def test_undirected_components_hidden() -> None:
    assert count_undirected_components({}) == 0
    assert count_undirected_components({"x": [], "y": [], "z": []}) == 3
    assert count_undirected_components({"n1": ["n2"], "n3": ["n2"], "n4": ["n3"]}) == 1
""",
        prompt=(
            "Fix count_undirected_components in src/graph_ops/cc.py so edges "
            "are symmetrized into an undirected graph before traversing components."
        ),
    ),
    _spec(
        task_id="cf20_transitive_deps",
        category="mapping_graph",
        module_path="src/graph_ops/dep_closure.py",
        test_path="tests/test_dep_closure.py",
        symbol="collect_transitive_deps",
        buggy_body="""
def collect_transitive_deps(graph: dict[str, list[str]], root: str) -> list[str]:
    seen: set[str] = set()
    stack = list(graph.get(root, ()))
    while stack:
        cur = stack.pop()
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in graph.get(cur, ()):
            if nxt not in seen:
                stack.append(nxt)
    return sorted(seen)
""",
        fixed_body="""
def collect_transitive_deps(graph: dict[str, list[str]], root: str) -> list[str]:
    seen: set[str] = set()
    stack = list(graph.get(root, ()))
    while stack:
        cur = stack.pop()
        if cur == root or cur in seen:
            continue
        seen.add(cur)
        for nxt in graph.get(cur, ()):
            if nxt != root and nxt not in seen:
                stack.append(nxt)
    return sorted(seen)
""",
        visible_tests="""
from graph_ops.dep_closure import collect_transitive_deps


def test_transitive_deps_cycle() -> None:
    g = {"app": ["lib"], "lib": ["core", "app"], "core": ["lib"]}
    assert collect_transitive_deps(g, "app") == ["core", "lib"]
""",
        hidden_oracle_tests="""
from graph_ops.dep_closure import collect_transitive_deps


def test_transitive_deps_hidden() -> None:
    assert collect_transitive_deps({}, "missing") == []
    assert collect_transitive_deps({"a": ["a"]}, "a") == []
    g = {"r": ["b", "a"], "a": ["c"], "b": ["c", "r"], "c": ["d"]}
    assert collect_transitive_deps(g, "r") == ["a", "b", "c", "d"]
""",
        prompt=(
            "Fix collect_transitive_deps in src/graph_ops/dep_closure.py so cyclic "
            "edges back to root never include root in the returned dependency list."
        ),
    ),
    # =========================================================================
    # Category 5: multibranch_validation (5 tasks)
    # =========================================================================
    _spec(
        task_id="cf21_roman_numeral_parse",
        category="multibranch_validation",
        module_path="src/num_ops/roman_num.py",
        test_path="tests/test_roman_num.py",
        symbol="parse_roman_strict",
        buggy_body="""
def parse_roman_strict(text: str) -> int:
    clean = text.strip().upper()
    if not clean:
        raise ValueError("empty numeral")
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    valid_subs = {("I", "V"), ("I", "X"), ("X", "L"), ("X", "C"), ("C", "D"), ("C", "M")}
    total = 0
    run = 0
    prev_ch = ""
    i = 0
    while i < len(clean):
        ch = clean[i]
        if ch not in values:
            raise ValueError(f"invalid symbol: {ch}")
        if ch == prev_ch:
            run += 1
            if ch in {"V", "L", "D"} or run > 3:
                raise ValueError("invalid repetition")
        else:
            run = 1
            prev_ch = ch
        if i + 1 < len(clean) and values[ch] < values[clean[i + 1]]:
            nxt = clean[i + 1]
            if nxt not in values or (ch, nxt) not in valid_subs or run > 1:
                raise ValueError("invalid subtractive pair")
            total += values[ch] + values[nxt]
            i += 2
            prev_ch = ""
            run = 0
        else:
            total += values[ch]
            i += 1
    return total
""",
        fixed_body="""
def parse_roman_strict(text: str) -> int:
    clean = text.strip().upper()
    if not clean:
        raise ValueError("empty numeral")
    values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
    valid_subs = {("I", "V"), ("I", "X"), ("X", "L"), ("X", "C"), ("C", "D"), ("C", "M")}
    total = 0
    run = 0
    prev_ch = ""
    i = 0
    while i < len(clean):
        ch = clean[i]
        if ch not in values:
            raise ValueError(f"invalid symbol: {ch}")
        if ch == prev_ch:
            run += 1
            if ch in {"V", "L", "D"} or run > 3:
                raise ValueError("invalid repetition")
        else:
            run = 1
            prev_ch = ch
        if i + 1 < len(clean) and values[ch] < values[clean[i + 1]]:
            nxt = clean[i + 1]
            if nxt not in values or (ch, nxt) not in valid_subs or run > 1:
                raise ValueError("invalid subtractive pair")
            total += values[nxt] - values[ch]
            i += 2
            prev_ch = ""
            run = 0
        else:
            total += values[ch]
            i += 1
    return total
""",
        visible_tests="""
from num_ops.roman_num import parse_roman_strict


def test_roman_subtractive_pairs() -> None:
    assert parse_roman_strict("XIV") == 14
    assert parse_roman_strict("MCMXCIV") == 1994
""",
        hidden_oracle_tests="""
import pytest
from num_ops.roman_num import parse_roman_strict


def test_roman_hidden() -> None:
    assert parse_roman_strict("XLII") == 42
    assert parse_roman_strict("cdxliv") == 444
    assert parse_roman_strict("MMXXV") == 2025
    with pytest.raises(ValueError):
        parse_roman_strict("")
    with pytest.raises(ValueError):
        parse_roman_strict("IIII")
    with pytest.raises(ValueError):
        parse_roman_strict("VV")
    with pytest.raises(ValueError):
        parse_roman_strict("IC")
""",
        prompt=(
            "Fix parse_roman_strict in src/num_ops/roman_num.py so valid subtractive "
            "pairs add (values[nxt] - values[ch]) instead of adding both symbols."
        ),
    ),
    _spec(
        task_id="cf22_semver_compare",
        category="multibranch_validation",
        module_path="src/ver_ops/semver.py",
        test_path="tests/test_semver.py",
        symbol="compare_semver_triples",
        buggy_body="""
def compare_semver_triples(lhs: str, rhs: str) -> int:
    l_parts = lhs.split(".")
    r_parts = rhs.split(".")
    if len(l_parts) != 3 or len(r_parts) != 3:
        raise ValueError("expected MAJOR.MINOR.PATCH")
    if l_parts < r_parts:
        return -1
    if l_parts > r_parts:
        return 1
    return 0
""",
        fixed_body="""
def compare_semver_triples(lhs: str, rhs: str) -> int:
    l_parts = lhs.split(".")
    r_parts = rhs.split(".")
    if len(l_parts) != 3 or len(r_parts) != 3:
        raise ValueError("expected MAJOR.MINOR.PATCH")
    l_nums = tuple(int(p) for p in l_parts)
    r_nums = tuple(int(p) for p in r_parts)
    if any(n < 0 for n in l_nums) or any(n < 0 for n in r_nums):
        raise ValueError("version components must be non-negative")
    if l_nums < r_nums:
        return -1
    if l_nums > r_nums:
        return 1
    return 0
""",
        visible_tests="""
from ver_ops.semver import compare_semver_triples


def test_semver_numeric_order() -> None:
    assert compare_semver_triples("1.10.0", "1.2.0") == 1
    assert compare_semver_triples("2.0.3", "2.0.3") == 0
""",
        hidden_oracle_tests="""
import pytest
from ver_ops.semver import compare_semver_triples


def test_semver_hidden() -> None:
    assert compare_semver_triples("0.9.99", "0.10.0") == -1
    assert compare_semver_triples("10.0.0", "2.9.9") == 1
    with pytest.raises(ValueError):
        compare_semver_triples("1.2", "1.2.0")
    with pytest.raises(ValueError):
        compare_semver_triples("1.-1.0", "1.0.0")
    with pytest.raises(ValueError):
        compare_semver_triples("1.a.0", "1.0.0")
""",
        prompt=(
            "Fix compare_semver_triples in src/ver_ops/semver.py to parse and "
            "compare non-negative integer components instead of lexicographic strings."
        ),
    ),
    _spec(
        task_id="cf23_cidr_mask_hosts",
        category="multibranch_validation",
        module_path="src/net_ops/subnet.py",
        test_path="tests/test_subnet.py",
        symbol="usable_ipv4_hosts",
        buggy_body="""
def usable_ipv4_hosts(prefix_len: int) -> int:
    if prefix_len < 0 or prefix_len > 32:
        raise ValueError("prefix_len must be in 0..32")
    return (1 << (32 - prefix_len)) - 2
""",
        fixed_body="""
def usable_ipv4_hosts(prefix_len: int) -> int:
    if prefix_len < 0 or prefix_len > 32:
        raise ValueError("prefix_len must be in 0..32")
    if prefix_len == 32:
        return 1
    if prefix_len == 31:
        return 2
    return (1 << (32 - prefix_len)) - 2
""",
        visible_tests="""
from net_ops.subnet import usable_ipv4_hosts


def test_ipv4_hosts_edge_prefixes() -> None:
    assert usable_ipv4_hosts(24) == 254
    assert usable_ipv4_hosts(31) == 2
    assert usable_ipv4_hosts(32) == 1
""",
        hidden_oracle_tests="""
import pytest
from net_ops.subnet import usable_ipv4_hosts


def test_ipv4_hosts_hidden() -> None:
    assert usable_ipv4_hosts(30) == 2
    assert usable_ipv4_hosts(16) == 65534
    assert usable_ipv4_hosts(0) == (1 << 32) - 2
    with pytest.raises(ValueError):
        usable_ipv4_hosts(-1)
    with pytest.raises(ValueError):
        usable_ipv4_hosts(33)
""",
        prompt=(
            "Fix usable_ipv4_hosts in src/net_ops/subnet.py so /31 returns 2 "
            "usable hosts (RFC 3021) and /32 returns 1 host route."
        ),
    ),
    _spec(
        task_id="cf24_loan_amort_interest",
        category="multibranch_validation",
        module_path="src/fin_ops/loan.py",
        test_path="tests/test_loan.py",
        symbol="monthly_interest_portion",
        buggy_body="""
def monthly_interest_portion(
    principal: float,
    apr_pct: float,
    months: int,
) -> float:
    if principal < 0.0:
        raise ValueError("principal must be non-negative")
    if apr_pct < 0.0 or apr_pct > 100.0:
        raise ValueError("apr_pct must be in [0, 100]")
    return round(principal * (apr_pct / 100.0) / 100.0, 2)
""",
        fixed_body="""
def monthly_interest_portion(
    principal: float,
    apr_pct: float,
    months: int,
) -> float:
    if principal < 0.0:
        raise ValueError("principal must be non-negative")
    if apr_pct < 0.0 or apr_pct > 100.0:
        raise ValueError("apr_pct must be in [0, 100]")
    if months < 1:
        raise ValueError("months must be at least 1")
    return round(principal * (apr_pct / 100.0) / 12.0, 2)
""",
        visible_tests="""
import pytest
from fin_ops.loan import monthly_interest_portion


def test_monthly_interest_basic() -> None:
    assert monthly_interest_portion(12000.0, 6.0, 36) == 60.0
    with pytest.raises(ValueError):
        monthly_interest_portion(1000.0, 5.0, 0)
""",
        hidden_oracle_tests="""
import pytest
from fin_ops.loan import monthly_interest_portion


def test_monthly_interest_hidden() -> None:
    assert monthly_interest_portion(0.0, 12.0, 12) == 0.0
    assert monthly_interest_portion(24000.0, 9.0, 60) == 180.0
    with pytest.raises(ValueError):
        monthly_interest_portion(-100.0, 5.0, 12)
    with pytest.raises(ValueError):
        monthly_interest_portion(100.0, 120.0, 12)
    with pytest.raises(ValueError):
        monthly_interest_portion(100.0, 5.0, -3)
""",
        prompt=(
            "Fix monthly_interest_portion in src/fin_ops/loan.py to reject "
            "months < 1 and divide annual interest by 12.0 instead of 100.0."
        ),
    ),
    _spec(
        task_id="cf25_ph_classification",
        category="multibranch_validation",
        module_path="src/chem_ops/acidity.py",
        test_path="tests/test_acidity.py",
        symbol="classify_ph_band",
        buggy_body="""
def classify_ph_band(ph: float) -> str:
    if ph <= 6.5:
        return "acidic"
    if ph < 7.5:
        return "neutral"
    return "alkaline"
""",
        fixed_body="""
def classify_ph_band(ph: float) -> str:
    if ph < 0.0 or ph > 14.0:
        raise ValueError("pH must lie in [0.0, 14.0]")
    if ph < 6.5:
        return "acidic"
    if ph <= 7.5:
        return "neutral"
    return "alkaline"
""",
        visible_tests="""
import pytest
from chem_ops.acidity import classify_ph_band


def test_classify_ph_boundaries() -> None:
    assert classify_ph_band(6.5) == "neutral"
    assert classify_ph_band(7.5) == "neutral"
    with pytest.raises(ValueError):
        classify_ph_band(15.0)
""",
        hidden_oracle_tests="""
import pytest
from chem_ops.acidity import classify_ph_band


def test_classify_ph_hidden() -> None:
    assert classify_ph_band(0.0) == "acidic"
    assert classify_ph_band(6.49) == "acidic"
    assert classify_ph_band(7.0) == "neutral"
    assert classify_ph_band(7.51) == "alkaline"
    assert classify_ph_band(14.0) == "alkaline"
    with pytest.raises(ValueError):
        classify_ph_band(-0.1)
""",
        prompt=(
            "Fix classify_ph_band in src/chem_ops/acidity.py to validate "
            "0.0 <= ph <= 14.0 and treat [6.5, 7.5] inclusively as neutral."
        ),
    ),
    # =========================================================================
    # Category 6: cache_state_machine (5 tasks)
    # =========================================================================
    _spec(
        task_id="cf26_token_bucket",
        category="cache_state_machine",
        module_path="src/state_ops/bucket.py",
        test_path="tests/test_bucket.py",
        symbol="simulate_token_bucket",
        buggy_body="""
def simulate_token_bucket(
    requests: list[tuple[float, float]],
    capacity: float,
    refill_per_sec: float,
) -> int:
    if capacity <= 0.0 or refill_per_sec < 0.0:
        raise ValueError("invalid bucket parameters")
    tokens = capacity
    last_t: float | None = None
    accepted = 0
    for ts, cost in requests:
        if last_t is not None and ts > last_t:
            tokens = tokens + (ts - last_t) * refill_per_sec
        last_t = ts
        if tokens >= cost:
            tokens -= cost
            accepted += 1
    return accepted
""",
        fixed_body="""
def simulate_token_bucket(
    requests: list[tuple[float, float]],
    capacity: float,
    refill_per_sec: float,
) -> int:
    if capacity <= 0.0 or refill_per_sec < 0.0:
        raise ValueError("invalid bucket parameters")
    tokens = capacity
    last_t: float | None = None
    accepted = 0
    for ts, cost in requests:
        if last_t is not None and ts > last_t:
            tokens = min(capacity, tokens + (ts - last_t) * refill_per_sec)
        last_t = ts
        if tokens >= cost:
            tokens -= cost
            accepted += 1
    return accepted
""",
        visible_tests="""
from state_ops.bucket import simulate_token_bucket


def test_token_bucket_cap() -> None:
    reqs = [(0.0, 2.0), (100.0, 6.0), (100.0, 4.0)]
    assert simulate_token_bucket(reqs, capacity=5.0, refill_per_sec=1.0) == 2
""",
        hidden_oracle_tests="""
import pytest
from state_ops.bucket import simulate_token_bucket


def test_token_bucket_hidden() -> None:
    assert simulate_token_bucket([], 10.0, 1.0) == 0
    reqs = [(0.0, 5.0), (2.0, 3.0), (5.0, 4.0), (5.0, 2.0)]
    assert simulate_token_bucket(reqs, capacity=5.0, refill_per_sec=1.0) == 2
    with pytest.raises(ValueError):
        simulate_token_bucket([], 0.0, 1.0)
    with pytest.raises(ValueError):
        simulate_token_bucket([], 5.0, -0.5)
""",
        prompt=(
            "Fix simulate_token_bucket in src/state_ops/bucket.py so refilled "
            "tokens are capped at capacity."
        ),
    ),
    _spec(
        task_id="cf27_vending_change_fsm",
        category="cache_state_machine",
        module_path="src/state_ops/coin_till.py",
        test_path="tests/test_coin_till.py",
        symbol="process_till_sales",
        buggy_body="""
def process_till_sales(
    initial_till: dict[int, int],
    sales: list[tuple[int, dict[int, int]]],
) -> tuple[int, dict[int, int]]:
    till = {int(k): int(v) for k, v in initial_till.items() if v > 0}
    completed = 0
    for price, tendered in sales:
        paid = sum(denom * cnt for denom, cnt in tendered.items())
        if price < 0 or paid < price:
            continue
        for denom, cnt in tendered.items():
            if cnt > 0:
                till[denom] = till.get(denom, 0) + cnt
        need = paid - price
        dispensed: dict[int, int] = {}
        for denom in sorted(till.keys(), reverse=True):
            if need <= 0:
                break
            avail = till.get(denom, 0)
            take = min(avail, need // denom)
            if take > 0:
                dispensed[denom] = take
                need -= take * denom
        if need == 0:
            for denom, take in dispensed.items():
                till[denom] -= take
            completed += 1
    return completed, {k: v for k, v in sorted(till.items()) if v > 0}
""",
        fixed_body="""
def process_till_sales(
    initial_till: dict[int, int],
    sales: list[tuple[int, dict[int, int]]],
) -> tuple[int, dict[int, int]]:
    till = {int(k): int(v) for k, v in initial_till.items() if v > 0}
    completed = 0
    for price, tendered in sales:
        paid = sum(denom * cnt for denom, cnt in tendered.items())
        if price < 0 or paid < price:
            continue
        trial = dict(till)
        for denom, cnt in tendered.items():
            if cnt > 0:
                trial[denom] = trial.get(denom, 0) + cnt
        need = paid - price
        for denom in sorted(trial.keys(), reverse=True):
            if need <= 0:
                break
            avail = trial.get(denom, 0)
            take = min(avail, need // denom)
            if take > 0:
                trial[denom] -= take
                need -= take * denom
        if need == 0:
            till = trial
            completed += 1
    return completed, {k: v for k, v in sorted(till.items()) if v > 0}
""",
        visible_tests="""
from state_ops.coin_till import process_till_sales


def test_till_rollback_on_unmakeable_change() -> None:
    done, till = process_till_sales(
        {5: 1},
        [(5, {20: 1}), (5, {10: 1})],
    )
    assert done == 1
    assert till == {10: 1}
""",
        hidden_oracle_tests="""
from state_ops.coin_till import process_till_sales


def test_till_hidden() -> None:
    done, till = process_till_sales({1: 2, 5: 1}, [(3, {5: 1}), (4, {10: 1})])
    assert done == 1
    assert till == {5: 2}
    done2, till2 = process_till_sales({}, [(10, {10: 1}), (5, {1: 3})])
    assert done2 == 1
    assert till2 == {10: 1}
""",
        prompt=(
            "Fix process_till_sales in src/state_ops/coin_till.py so failed "
            "transactions where exact change cannot be made roll back tendered coins."
        ),
    ),
    _spec(
        task_id="cf28_lru_hits",
        category="cache_state_machine",
        module_path="src/state_ops/lru.py",
        test_path="tests/test_lru.py",
        symbol="count_lru_hits",
        module_prefix="from collections import OrderedDict\n",
        buggy_body="""
def count_lru_hits(keys: list[str], cap: int) -> int:
    if cap < 0:
        raise ValueError("cap must be non-negative")
    if cap == 0:
        return 0
    cache: OrderedDict[str, None] = OrderedDict()
    hits = 0
    for key in keys:
        if key in cache:
            hits += 1
        else:
            if len(cache) >= cap:
                cache.popitem(last=False)
            cache[key] = None
    return hits
""",
        fixed_body="""
def count_lru_hits(keys: list[str], cap: int) -> int:
    if cap < 0:
        raise ValueError("cap must be non-negative")
    if cap == 0:
        return 0
    cache: OrderedDict[str, None] = OrderedDict()
    hits = 0
    for key in keys:
        if key in cache:
            hits += 1
            cache.move_to_end(key)
        else:
            if len(cache) >= cap:
                cache.popitem(last=False)
            cache[key] = None
    return hits
""",
        visible_tests="""
from state_ops.lru import count_lru_hits


def test_lru_refreshes_on_hit() -> None:
    assert count_lru_hits(["a", "b", "a", "c", "a"], cap=2) == 2
""",
        hidden_oracle_tests="""
import pytest
from state_ops.lru import count_lru_hits


def test_lru_hidden() -> None:
    assert count_lru_hits(["a", "a", "a"], cap=0) == 0
    assert count_lru_hits(["x", "y", "z", "x", "w", "x"], cap=3) == 2
    assert count_lru_hits(["a", "b", "c", "a", "b", "d", "b"], cap=2) == 1
    with pytest.raises(ValueError):
        count_lru_hits(["a"], cap=-1)
""",
        prompt=(
            "Fix count_lru_hits in src/state_ops/lru.py so cache hits move the "
            "accessed key to most-recently-used position."
        ),
    ),
    _spec(
        task_id="cf29_debounce_events",
        category="cache_state_machine",
        module_path="src/state_ops/debounce.py",
        test_path="tests/test_debounce.py",
        symbol="emit_debounced_timestamps",
        buggy_body="""
def emit_debounced_timestamps(timestamps: list[int], quiet_ms: int) -> list[int]:
    if quiet_ms < 0:
        raise ValueError("quiet_ms must be non-negative")
    if not timestamps:
        return []
    emitted: list[int] = []
    for i in range(len(timestamps) - 1):
        if timestamps[i + 1] - timestamps[i] > quiet_ms:
            emitted.append(timestamps[i])
    return emitted
""",
        fixed_body="""
def emit_debounced_timestamps(timestamps: list[int], quiet_ms: int) -> list[int]:
    if quiet_ms < 0:
        raise ValueError("quiet_ms must be non-negative")
    if not timestamps:
        return []
    emitted: list[int] = []
    for i in range(len(timestamps) - 1):
        if timestamps[i + 1] - timestamps[i] > quiet_ms:
            emitted.append(timestamps[i])
    emitted.append(timestamps[-1])
    return emitted
""",
        visible_tests="""
from state_ops.debounce import emit_debounced_timestamps


def test_debounce_emits_trailing_burst() -> None:
    assert emit_debounced_timestamps([10, 15, 20, 100, 105], quiet_ms=20) == [20, 105]
""",
        hidden_oracle_tests="""
import pytest
from state_ops.debounce import emit_debounced_timestamps


def test_debounce_hidden() -> None:
    assert emit_debounced_timestamps([], 10) == []
    assert emit_debounced_timestamps([50], 10) == [50]
    assert emit_debounced_timestamps([0, 10, 20, 31], 10) == [20, 31]
    with pytest.raises(ValueError):
        emit_debounced_timestamps([1], -5)
""",
        prompt=(
            "Fix emit_debounced_timestamps in src/state_ops/debounce.py so the "
            "final burst's trailing timestamp is emitted at the end of the stream."
        ),
    ),
    _spec(
        task_id="cf30_sliding_rate_limit",
        category="cache_state_machine",
        module_path="src/state_ops/burst_window.py",
        test_path="tests/test_burst_window.py",
        symbol="count_allowed_requests",
        module_prefix="from collections import deque\n",
        buggy_body="""
def count_allowed_requests(
    timestamps: list[int],
    window: int,
    max_req: int,
) -> int:
    if window <= 0 or max_req < 0:
        raise ValueError("invalid limiter settings")
    recent: deque[int] = deque()
    allowed = 0
    for ts in timestamps:
        cutoff = ts - window
        while recent and recent[0] <= cutoff:
            recent.popleft()
        recent.append(ts)
        if len(recent) <= max_req:
            allowed += 1
    return allowed
""",
        fixed_body="""
def count_allowed_requests(
    timestamps: list[int],
    window: int,
    max_req: int,
) -> int:
    if window <= 0 or max_req < 0:
        raise ValueError("invalid limiter settings")
    recent: deque[int] = deque()
    allowed = 0
    for ts in timestamps:
        cutoff = ts - window
        while recent and recent[0] <= cutoff:
            recent.popleft()
        if len(recent) < max_req:
            recent.append(ts)
            allowed += 1
    return allowed
""",
        visible_tests="""
from state_ops.burst_window import count_allowed_requests


def test_sliding_rate_limit_ignores_rejected() -> None:
    ts = [0, 1, 2, 3, 10, 11]
    assert count_allowed_requests(ts, window=10, max_req=2) == 4
""",
        hidden_oracle_tests="""
import pytest
from state_ops.burst_window import count_allowed_requests


def test_sliding_rate_limit_hidden() -> None:
    assert count_allowed_requests([], 10, 2) == 0
    assert count_allowed_requests([1, 2, 3], 10, 0) == 0
    assert count_allowed_requests([0, 0, 0, 5, 10, 10], 10, 2) == 4
    with pytest.raises(ValueError):
        count_allowed_requests([], 0, 2)
    with pytest.raises(ValueError):
        count_allowed_requests([], 10, -1)
""",
        prompt=(
            "Fix count_allowed_requests in src/state_ops/burst_window.py so "
            "rejected requests are not recorded in the sliding window quota."
        ),
    ),
)


def code_final_v1_manifest() -> dict[str, Any]:
    """Return a deterministic digest & category summary for sealed ``code_final_v1``.

    Hashes ``dataclasses.asdict(sp)`` for every task (including ``intent_prompts``,
    ``test_path``, ``helper_source``, ``repair_feedbacks``, bodies, and oracles)
    so any modification to any field changes the sealed suite digest.
    """
    cat_counts = Counter(sp.category for sp in CODE_FINAL_V1_SUITE)
    canonical_rows = [asdict(sp) for sp in CODE_FINAL_V1_SUITE]
    digest = hashlib.sha256(
        json.dumps(canonical_rows, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return {
        "format": "klab-code-final-manifest-v1",
        "version": CODE_FINAL_V1_VERSION,
        "sealed": CODE_FINAL_V1_SEALED,
        "total_tasks": len(CODE_FINAL_V1_SUITE),
        "category_counts": dict(sorted(cat_counts.items())),
        "sha256": digest,
    }


__all__ = [
    "CODE_FINAL_V1_CATEGORIES",
    "CODE_FINAL_V1_MANIFEST_SHA256",
    "CODE_FINAL_V1_SEALED",
    "CODE_FINAL_V1_SUITE",
    "CODE_FINAL_V1_VERSION",
    "code_final_v1_manifest",
]
