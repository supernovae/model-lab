"""Deep Algorithmic Archetypes (52 New Families) & Mechanical AST-Mutation Bug Factory.

Extends ``klab.corpus.code_synth_corpus`` from 26 -> 78 strictly archetype-disjoint
procedural Python families (377 gold variants total across 12 categories) across
7 computational patterns:
  1. Stateful loop & sequence algorithms (10)
  2. Stack, queue & parser algorithms (7)
  3. Interval, schedule & timeline algorithms (6)
  4. Mapping, graph & grouping algorithms (8)
  5. Numeric, financial & scientific multi-term formulas (10)
  6. Cache, rate-limiter & state-machine algorithms (6)
  7. Multi-function & class-method patches (5)

Also provides:
- ``generate_ast_mutants(...)``: deterministic single- and double-point Python AST
  mutation generator (zero-copy in-place mutate/unparse/restore) for authentic
  multi-bug diversity per gold function.
- ``verify_body_with_assertion_delta(...)``: fast in-process AST-rewriting test
  evaluator returning concrete ``pytest: <test_path>::<test_fn> assert <actual> == <expected>``
  (or exact exception) 1-line feedback matching ``NormalizedStepFeedback``.

Contains zero domain-vertical strings and enforces 0% overlap with
``code-airlock.pack.yaml`` and the frozen 10-task ``HELD_OUT_CODE_ORACLE_SUITE``.
"""

from __future__ import annotations

import ast
import random
from collections.abc import Callable
from typing import Any

from klab.ir.workflow import NormalizedStepFeedback

_SAFE_BUILTINS: dict[str, Any] = {
    "abs": abs,
    "all": all,
    "any": any,
    "bool": bool,
    "dict": dict,
    "enumerate": enumerate,
    "float": float,
    "int": int,
    "isinstance": isinstance,
    "len": len,
    "list": list,
    "max": max,
    "min": min,
    "object": object,
    "range": range,
    "round": round,
    "set": set,
    "sorted": sorted,
    "str": str,
    "sum": sum,
    "tuple": tuple,
    "zip": zip,
    "__build_class__": __build_class__,
    "AssertionError": AssertionError,
    "IndexError": IndexError,
    "KeyError": KeyError,
    "RuntimeError": RuntimeError,
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}

_CMP_OP_SYMBOLS: dict[type[ast.cmpop], str] = {
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Is: "is",
    ast.IsNot: "is not",
    ast.In: "in",
    ast.NotIn: "not in",
}


class _AssertDeltaRewriter(ast.NodeTransformer):
    """Rewrite simple ``assert lhs <op> rhs`` statements to emit exact value deltas."""

    def visit_Assert(self, node: ast.Assert) -> ast.AST:
        if node.msg is not None:
            return node
        test = node.test
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and len(test.comparators) == 1
        ):
            op_sym = _CMP_OP_SYMBOLS.get(type(test.ops[0]))
            if op_sym is not None:
                return ast.Expr(
                    value=ast.Call(
                        func=ast.Name(id="__klab_assert_cmp__", ctx=ast.Load()),
                        args=[
                            test.left,
                            ast.Constant(value=op_sym),
                            test.comparators[0],
                        ],
                        keywords=[],
                    )
                )
        return node


def _klab_assert_cmp(lhs: Any, op_sym: str, rhs: Any) -> None:
    ok = False
    if op_sym == "==":
        ok = lhs == rhs
    elif op_sym == "!=":
        ok = lhs != rhs
    elif op_sym == "<":
        ok = lhs < rhs
    elif op_sym == "<=":
        ok = lhs <= rhs
    elif op_sym == ">":
        ok = lhs > rhs
    elif op_sym == ">=":
        ok = lhs >= rhs
    elif op_sym == "is":
        ok = lhs is rhs
    elif op_sym == "is not":
        ok = lhs is not rhs
    elif op_sym == "in":
        ok = lhs in rhs
    elif op_sym == "not in":
        ok = lhs not in rhs
    if not ok:
        raise AssertionError(f"assert {lhs!r} {op_sym} {rhs!r}")


class _LoopGuardRewriter(ast.NodeTransformer):
    """Instrument ``while`` loops with a deterministic iteration cap to prevent mutant hangs."""

    def visit_While(self, node: ast.While) -> ast.AST:
        self.generic_visit(node)
        tick = ast.Expr(
            value=ast.Call(
                func=ast.Name(id="__klab_loop_tick__", ctx=ast.Load()),
                args=[],
                keywords=[],
            )
        )
        node.body = [tick, *node.body]
        return node


def verify_body_with_assertion_delta(
    helper_source: str,
    func_body: str,
    test_source: str,
    *,
    module_path: str = "src/mod.py",
    test_path: str = "tests/test_mod.py",
    max_loop_iters: int = 20_000,
) -> tuple[bool, str, str | None]:
    """Execute ``func_body`` against ``test_source`` and capture 1-line assertion delta.

    Returns ``(passed, raw_detail, normalized_feedback_line_or_none)``.
    """
    full_module = (
        f"{helper_source.rstrip()}\n\n{func_body.rstrip()}\n"
        if helper_source.strip()
        else func_body.rstrip() + "\n"
    )
    try:
        mod_tree = ast.parse(full_module)
        test_tree = ast.parse(test_source)
    except SyntaxError as exc:
        fb = NormalizedStepFeedback(
            code="CHECK_FAILED",
            backend="code",
            op="PROPOSE_PATCH",
            target=module_path,
            detail=f"syntax: SyntaxError: {exc.msg}",
        )
        return False, f"SyntaxError: {exc}", fb.render()

    mod_tree = _LoopGuardRewriter().visit(mod_tree)
    ast.fix_missing_locations(mod_tree)
    rewritten_test = _AssertDeltaRewriter().visit(test_tree)
    ast.fix_missing_locations(rewritten_test)

    loop_budget = [max_loop_iters]

    def _klab_loop_tick() -> None:
        loop_budget[0] -= 1
        if loop_budget[0] <= 0:
            raise RuntimeError("loop iteration limit exceeded")

    ns: dict[str, Any] = {
        "__builtins__": _SAFE_BUILTINS,
        "__name__": "__klab_synth__",
        "__klab_assert_cmp__": _klab_assert_cmp,
        "__klab_loop_tick__": _klab_loop_tick,
    }
    try:
        exec(compile(mod_tree, "<module>", "exec"), ns)  # noqa: S102
        exec(compile(rewritten_test, "<test>", "exec"), ns)  # noqa: S102
        test_fns = [
            (name, fn)
            for name, fn in sorted(ns.items())
            if name.startswith("test_") and callable(fn)
        ]
        if not test_fns:
            return False, "no test_ functions found", None
        for fn_name, fn in test_fns:
            try:
                fn()
            except AssertionError as exc:
                msg = str(exc).strip() or "AssertionError"
                detail = f"pytest: {test_path}::{fn_name} {msg}"
                fb = NormalizedStepFeedback(
                    code="CHECK_FAILED",
                    backend="code",
                    op="PROPOSE_PATCH",
                    target=module_path,
                    detail=detail,
                )
                return False, detail, fb.render()
            except Exception as exc:  # noqa: BLE001
                detail = f"pytest: {test_path}::{fn_name} {type(exc).__name__}: {exc}"
                fb = NormalizedStepFeedback(
                    code="CHECK_FAILED",
                    backend="code",
                    op="PROPOSE_PATCH",
                    target=module_path,
                    detail=detail,
                )
                return False, detail, fb.render()
    except Exception as exc:  # noqa: BLE001
        detail = f"pytest: {test_path} {type(exc).__name__}: {exc}"
        fb = NormalizedStepFeedback(
            code="CHECK_FAILED",
            backend="code",
            op="PROPOSE_PATCH",
            target=module_path,
            detail=detail,
        )
        return False, detail, fb.render()
    return True, "ok", None


# ---------------------------------------------------------------------------
# Mechanical AST-Mutation Bug Factory
# ---------------------------------------------------------------------------

_BINOP_SWAPS: dict[type[ast.operator], tuple[type[ast.operator], ...]] = {
    ast.Add: (ast.Sub,),
    ast.Sub: (ast.Add,),
    ast.Mult: (ast.Div, ast.Add),
    ast.Div: (ast.Mult, ast.FloorDiv),
    ast.FloorDiv: (ast.Div,),
    ast.Mod: (ast.FloorDiv,),
}

_CMPOP_SWAPS: dict[type[ast.cmpop], tuple[type[ast.cmpop], ...]] = {
    ast.Lt: (ast.LtE, ast.Gt),
    ast.LtE: (ast.Lt, ast.GtE),
    ast.Gt: (ast.GtE, ast.Lt),
    ast.GtE: (ast.Gt, ast.LtE),
    ast.Eq: (ast.NotEq,),
    ast.NotEq: (ast.Eq,),
}

_BOOLOP_SWAPS: dict[type[ast.boolop], type[ast.boolop]] = {
    ast.And: ast.Or,
    ast.Or: ast.And,
}


def _collect_single_point_mutant_sources(tree: ast.AST) -> list[str]:
    """Return source strings each differing from ``tree`` by one realistic bug mutation.

    Mutates nodes in place, unparses immediately, and restores the original attribute
    inside ``finally`` to avoid per-site ``copy.deepcopy`` overhead.
    """
    mutants: list[str] = []
    orig_nodes = list(ast.walk(tree))
    # Skip docstring constants so docstrings stay intact
    docstring_ids: set[int] = set()
    for n in orig_nodes:
        if (
            isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and n.body
            and isinstance(n.body[0], ast.Expr)
            and isinstance(n.body[0].value, ast.Constant)
            and isinstance(n.body[0].value.value, str)
        ):
            docstring_ids.add(id(n.body[0].value))

    def _emit() -> None:
        try:
            mutants.append(ast.unparse(tree).strip())
        except Exception:  # noqa: BLE001
            return

    for node in orig_nodes:
        if isinstance(node, ast.BinOp):
            orig_op = node.op
            for rep_cls in _BINOP_SWAPS.get(type(orig_op), ()):
                node.op = rep_cls()
                try:
                    _emit()
                finally:
                    node.op = orig_op
        elif isinstance(node, ast.AugAssign):
            orig_op = node.op
            for rep_cls in _BINOP_SWAPS.get(type(orig_op), ()):
                if rep_cls in (ast.Add, ast.Sub):
                    node.op = rep_cls()
                    try:
                        _emit()
                    finally:
                        node.op = orig_op
        elif isinstance(node, ast.Compare):
            for op_i, orig_cmp in enumerate(node.ops):
                for rep_cls in _CMPOP_SWAPS.get(type(orig_cmp), ()):
                    node.ops[op_i] = rep_cls()
                    try:
                        _emit()
                    finally:
                        node.ops[op_i] = orig_cmp
        elif isinstance(node, ast.BoolOp):
            orig_bool = node.op
            rep_b = _BOOLOP_SWAPS.get(type(orig_bool))
            if rep_b is not None:
                node.op = rep_b()
                try:
                    _emit()
                finally:
                    node.op = orig_bool
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in ("min", "max"):
                orig_id = node.func.id
                node.func.id = "max" if orig_id == "min" else "min"
                try:
                    _emit()
                finally:
                    node.func.id = orig_id
            elif node.func.id == "range" and len(node.args) in (1, 2):
                end_pos = len(node.args) - 1
                orig_arg = node.args[end_pos]
                node.args[end_pos] = ast.BinOp(
                    left=orig_arg,
                    op=ast.Sub(),
                    right=ast.Constant(value=1),
                )
                try:
                    _emit()
                finally:
                    node.args[end_pos] = orig_arg
        elif isinstance(node, ast.Constant) and id(node) not in docstring_ids:
            if isinstance(node.value, bool):
                orig_val = node.value
                node.value = not orig_val
                try:
                    _emit()
                finally:
                    node.value = orig_val
            elif isinstance(node.value, int) and node.value in (0, 1, 2):
                orig_val = node.value
                node.value = 1 if orig_val == 0 else orig_val - 1
                try:
                    _emit()
                finally:
                    node.value = orig_val
        elif isinstance(node, ast.FunctionDef):
            for stmt_i, stmt in enumerate(node.body):
                if (
                    isinstance(stmt, ast.If)
                    and not stmt.orelse
                    and len(stmt.body) == 1
                    and isinstance(stmt.body[0], (ast.Return, ast.Raise))
                ):
                    node.body[stmt_i] = ast.Pass()
                    try:
                        _emit()
                    finally:
                        node.body[stmt_i] = stmt
    return mutants


def generate_ast_mutants(
    gold_source: str,
    *,
    rng: random.Random,
    max_mutants: int = 6,
    include_double_point: bool = True,
) -> list[str]:
    """Generate deterministic single- and double-point AST-mutated buggy variants."""
    tree = ast.parse(gold_source)
    gold_norm = ast.unparse(tree).strip()
    singles = _collect_single_point_mutant_sources(tree)
    rng.shuffle(singles)

    out: list[str] = []
    seen: set[str] = {gold_norm}

    def _try_add(src: str) -> bool:
        if not src or src in seen:
            return False
        try:
            ast.parse(src)
        except Exception:  # noqa: BLE001
            return False
        seen.add(src)
        out.append(src)
        return True

    single_cap = max(
        1, max_mutants - (2 if include_double_point and max_mutants >= 4 else 0)
    )
    chosen_singles: list[str] = []
    for st in singles:
        if len(out) >= single_cap:
            break
        if _try_add(st):
            chosen_singles.append(st)

    if include_double_point and len(out) < max_mutants and chosen_singles:
        for base_src in chosen_singles[:3]:
            if len(out) >= max_mutants:
                break
            sub = _collect_single_point_mutant_sources(ast.parse(base_src))
            if not sub:
                continue
            rng.shuffle(sub)
            for dt in sub[:4]:
                if len(out) >= max_mutants:
                    break
                _try_add(dt)

    return out


# ---------------------------------------------------------------------------
# Helper factory for concise, verified archetype definitions
# ---------------------------------------------------------------------------


def _mk_spec(
    *,
    task_id: str,
    category: str,
    module_path: str,
    test_path: str,
    symbol: str,
    helper_source: str,
    buggy_body: str,
    fixed_body: str,
    visible_test_source: str,
    hidden_oracle_source: str,
    intent_prompts: tuple[str, ...],
    repair_feedbacks: tuple[str, ...] = (),
) -> Any:
    from klab.corpus.code_synth_corpus import CodeSynthTaskSpec

    fbs = list(repair_feedbacks)
    if not fbs:
        ok, _raw, fb_line = verify_body_with_assertion_delta(
            helper_source,
            buggy_body,
            visible_test_source,
            module_path=module_path,
            test_path=test_path,
        )
        if not ok and fb_line:
            fbs.append(fb_line)
    return CodeSynthTaskSpec(
        task_id=task_id,
        category=category,
        module_path=module_path,
        test_path=test_path,
        symbol=symbol,
        helper_source=helper_source,
        buggy_body=buggy_body,
        fixed_body=fixed_body,
        visible_test_source=visible_test_source,
        hidden_oracle_source=hidden_oracle_source,
        intent_prompts=intent_prompts,
        repair_feedbacks=tuple(fbs),
    )


def _pick_tuple(
    rng: random.Random,
    idx: int,
    dirs: tuple[str, ...],
    mods: tuple[str, ...],
    fns: tuple[str, ...],
) -> tuple[str, str, str]:
    d = dirs[idx % len(dirs)]
    m = mods[idx % len(mods)]
    fn = fns[idx % len(fns)]
    if idx >= len(fns):
        m = f"{m}_{idx}"
        fn = f"{fn}_v{idx}"
    return d, m, fn


# ===========================================================================
# Category 1: Stateful Loop & Sequence Algorithms (8 Archetypes)
# ===========================================================================


def _algo_monotone_run_len(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("seqlib", "waves", "signals", "tracks"),
        ("ascent", "climb", "ramp", "riser"),
        ("longest_ascent", "max_climb_run", "peak_ramp_len", "strict_rise_len"),
    )
    fixed = (
        f"def {fn}(vals: list[float]) -> int:\n"
        '    """Return length of the longest strictly increasing contiguous run."""\n'
        "    if not vals:\n"
        "        return 0\n"
        "    best = 1\n"
        "    cur = 1\n"
        "    for pos in range(1, len(vals)):\n"
        "        if vals[pos] > vals[pos - 1]:\n"
        "            cur += 1\n"
        "            if cur > best:\n"
        "                best = cur\n"
        "        else:\n"
        "            cur = 1\n"
        "    return best"
    )
    buggy = fixed.replace(
        "vals[pos] > vals[pos - 1]", "vals[pos] >= vals[pos - 1]"
    ).replace("cur = 1\n    return", "cur = 0\n    return")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1.0, 2.0, 2.0, 3.0, 4.0, 5.0, 1.0]) == 4\n"
        f"    assert {fn}([5.0, 4.0, 3.0]) == 1\n"
        f"    assert {fn}([]) == 0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([9.0]) == 1\n"
        f"    assert {fn}([1.0, 2.0, 3.0, 1.0, 2.0, 3.0, 4.0]) == 4\n"
    )
    return _mk_spec(
        task_id=f"algo_monotone_run_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so it measures the longest strictly increasing contiguous run.",
            f"Repair {fn} to require strict increase and reset current run length to 1 on drops.",
        ),
    )


def _algo_streak_spans(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("seqlib", "monitor", "alerts", "pulses"),
        ("streaks", "bursts", "hotruns", "spans"),
        ("hot_streak_spans", "active_burst_spans", "high_run_spans", "alert_spans"),
    )
    fixed = (
        f"def {fn}(readings: list[float], cutoff: float) -> list[tuple[int, int]]:\n"
        '    """Return (start_index, length) spans of contiguous readings >= cutoff."""\n'
        "    out: list[tuple[int, int]] = []\n"
        "    start = -1\n"
        "    for pos, val in enumerate(readings):\n"
        "        if val >= cutoff:\n"
        "            if start < 0:\n"
        "                start = pos\n"
        "        elif start >= 0:\n"
        "            out.append((start, pos - start))\n"
        "            start = -1\n"
        "    if start >= 0:\n"
        "        out.append((start, len(readings) - start))\n"
        "    return out"
    )
    buggy = fixed.replace(
        "    if start >= 0:\n        out.append((start, len(readings) - start))\n", ""
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1.0, 5.0, 6.0, 2.0, 7.0, 8.0], 5.0) == [(1, 2), (4, 2)]\n"
        f"    assert {fn}([1.0, 2.0], 5.0) == []\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([5.0, 5.0, 5.0], 5.0) == [(0, 3)]\n"
        f"    assert {fn}([], 1.0) == []\n"
    )
    return _mk_spec(
        task_id=f"algo_streak_spans_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so trailing streaks at the end of readings are flushed to out.",
            f"Update {fn} to emit all (start_index, length) spans where readings >= cutoff.",
        ),
    )


def _algo_sign_changes(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("signals", "waves", "dsp", "motion"),
        ("crossings", "polarity", "flips", "oscil"),
        ("count_sign_flips", "zero_crossings", "polarity_switches", "sign_transitions"),
    )
    fixed = (
        f"def {fn}(samples: list[float]) -> int:\n"
        '    """Count sign changes between consecutive non-zero samples."""\n'
        "    prev = 0\n"
        "    flips = 0\n"
        "    for v in samples:\n"
        "        if v == 0.0:\n"
        "            continue\n"
        "        cur = 1 if v > 0.0 else -1\n"
        "        if prev != 0 and cur != prev:\n"
        "            flips += 1\n"
        "        prev = cur\n"
        "    return flips"
    )
    buggy = fixed.replace(
        "if v == 0.0:\n            continue\n",
        "if v == 0.0:\n            prev = 0\n            continue\n",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1.0, 0.0, -2.0, 0.0, 3.0]) == 2\n"
        f"    assert {fn}([1.0, 2.0, 0.0, 3.0]) == 0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([0.0, 0.0, -1.0, 1.0, -1.0]) == 2\n"
        f"    assert {fn}([]) == 0\n"
    )
    return _mk_spec(
        task_id=f"algo_sign_changes_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so zeros are skipped without clearing the prior non-zero sign.",
            f"Repair {fn} to count consecutive non-zero sign transitions.",
        ),
    )


def _algo_gap_spans(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("seqlib", "indexer", "catalog", "ledger"),
        ("missing_ids", "holes", "gaps", "seq_gaps"),
        ("missing_id_spans", "find_id_holes", "absent_ranges", "sequence_gaps"),
    )
    fixed = (
        f"def {fn}(present: list[int], low: int, high: int) -> list[tuple[int, int]]:\n"
        '    """Return inclusive (start, end) ranges missing from [low, high]."""\n'
        "    if low > high:\n"
        '        raise ValueError("low must not exceed high")\n'
        "    seen = sorted({x for x in present if low <= x <= high})\n"
        "    gaps: list[tuple[int, int]] = []\n"
        "    cursor = low\n"
        "    for num in seen:\n"
        "        if num > cursor:\n"
        "            gaps.append((cursor, num - 1))\n"
        "        cursor = num + 1\n"
        "    if cursor <= high:\n"
        "        gaps.append((cursor, high))\n"
        "    return gaps"
    )
    buggy = fixed.replace("cursor = num + 1", "cursor = num").replace(
        "if cursor <= high:", "if cursor < high:"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([2, 3, 7], 1, 8) == [(1, 1), (4, 6), (8, 8)]\n"
        f"    assert {fn}([1, 2, 3], 1, 3) == []\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([], 3, 5) == [(3, 5)]\n"
        f"    assert {fn}([0, 99], 2, 4) == [(2, 4)]\n"
    )
    return _mk_spec(
        task_id=f"algo_gap_spans_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so cursor advances past each seen number and includes high.",
            f"Repair {fn} to return inclusive missing integer ranges inside [low, high].",
        ),
    )


def _algo_alternating_parity(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("seqlib", "checkers", "parity", "frames"),
        ("alt_check", "zigcheck", "parity_seq", "evenodd"),
        (
            "has_alternating_parity",
            "is_alternating_bits",
            "check_parity_weave",
            "valid_parity_run",
        ),
    )
    fixed = (
        f"def {fn}(nums: list[int]) -> bool:\n"
        '    """Return True if every adjacent pair has opposite even/odd parity."""\n'
        "    if len(nums) <= 1:\n"
        "        return True\n"
        "    for idx in range(1, len(nums)):\n"
        "        if (nums[idx] % 2) == (nums[idx - 1] % 2):\n"
        "            return False\n"
        "    return True"
    )
    buggy = fixed.replace("range(1, len(nums))", "range(1, len(nums) - 1)")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([2, 3, 4, 5]) is True\n"
        f"    assert {fn}([2, 3, 5]) is False\n"
        f"    assert {fn}([7]) is True\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([]) is True\n"
        f"    assert {fn}([1, 2, 3, 4, 6]) is False\n"
    )
    return _mk_spec(
        task_id=f"algo_alt_parity_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so the final element is also checked for alternating parity.",
            f"Repair the off-by-one loop bound in {fn}.",
        ),
    )


def _algo_valley_indices(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("signals", "terrain", "profiles", "contour"),
        ("valleys", "dips", "troughs", "basins"),
        (
            "deep_valley_indices",
            "trough_positions",
            "find_dip_indices",
            "basin_markers",
        ),
    )
    fixed = (
        f"def {fn}(vals: list[float], min_drop: float) -> list[int]:\n"
        '    """Return indices pos where vals[pos] is at least min_drop below both neighbors."""\n'
        "    if min_drop < 0.0:\n"
        '        raise ValueError("min_drop must be non-negative")\n'
        "    hits: list[int] = []\n"
        "    for pos in range(1, len(vals) - 1):\n"
        "        left_drop = vals[pos - 1] - vals[pos]\n"
        "        right_drop = vals[pos + 1] - vals[pos]\n"
        "        if left_drop >= min_drop and right_drop >= min_drop and left_drop > 0.0 and right_drop > 0.0:\n"
        "            hits.append(pos)\n"
        "    return hits"
    )
    buggy = fixed.replace("and right_drop >= min_drop", "or right_drop >= min_drop")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([5.0, 2.0, 4.0, 3.5, 6.0], 1.5) == [1]\n"
        f"    assert {fn}([4.0, 1.0, 4.0, 1.0, 4.0], 2.0) == [1, 3]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([3.0, 3.0, 3.0], 0.0) == []\n"
        f"    assert {fn}([5.0, 1.0], 1.0) == []\n"
    )
    return _mk_spec(
        task_id=f"algo_valley_indices_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so both left_drop and right_drop must meet min_drop.",
            f"Repair {fn} to return interior indices strictly lower than both neighbors by at least min_drop.",
        ),
    )


def _algo_two_ptr_partition(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("seqlib", "sharding", "routing", "buckets"),
        ("partitioner", "splitter", "divider", "triage"),
        (
            "stable_partition_pair",
            "split_by_pivot",
            "triage_values",
            "partition_ordered",
        ),
    )
    fixed = (
        f"def {fn}(items: list[float], pivot: float) -> tuple[list[float], list[float]]:\n"
        '    """Split items into (< pivot, >= pivot) preserving input order."""\n'
        "    lower: list[float] = []\n"
        "    upper: list[float] = []\n"
        "    for x in items:\n"
        "        if x < pivot:\n"
        "            lower.append(x)\n"
        "        else:\n"
        "            upper.append(x)\n"
        "    return (lower, upper)"
    )
    buggy = fixed.replace("if x < pivot:", "if x <= pivot:")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([5.0, 2.0, 4.0, 1.0, 4.0], 4.0) == ([2.0, 1.0], [5.0, 4.0, 4.0])\n"
        f"    assert {fn}([], 1.0) == ([], [])\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([3.0, 3.0], 3.0) == ([], [3.0, 3.0])\n"
        f"    assert {fn}([-1.0, 0.0, 2.0], 0.0) == ([-1.0], [0.0, 2.0])\n"
    )
    return _mk_spec(
        task_id=f"algo_partition_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so elements equal to pivot go into the upper list.",
            f"Correct the boundary comparison in {fn} to place strictly smaller values in lower.",
        ),
    )


def _algo_longest_bounded_subarray(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("seqlib", "quota", "window", "budget"),
        ("subwindow", "caprun", "fitspan", "maxwin"),
        (
            "longest_within_budget",
            "max_bounded_window",
            "widest_valid_span",
            "fit_subarray_len",
        ),
    )
    fixed = (
        f"def {fn}(costs: list[int], limit: int) -> int:\n"
        '    """Return max length of contiguous non-negative subarray with sum <= limit."""\n'
        "    if limit < 0 or any(c < 0 for c in costs):\n"
        '        raise ValueError("costs and limit must be non-negative")\n'
        "    left = 0\n"
        "    total = 0\n"
        "    best = 0\n"
        "    for right, val in enumerate(costs):\n"
        "        total += val\n"
        "        while total > limit and left <= right:\n"
        "            total -= costs[left]\n"
        "            left += 1\n"
        "        span = right - left + 1\n"
        "        if span > best:\n"
        "            best = span\n"
        "    return best"
    )
    buggy = fixed.replace(
        "while total > limit and left <= right:",
        "while total >= limit and left <= right:",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1, 2, 1, 1, 1, 10], 5) == 4\n"
        f"    assert {fn}([1, 1, 1, 10, 1, 1], 4) == 3\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([9, 9], 3) == 0\n"
        f"    assert {fn}([1, 1, 1, 8, 1, 1, 1, 1], 4) == 4\n"
    )
    return _mk_spec(
        task_id=f"algo_bounded_subarray_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to shrink the left pointer in a while loop until total <= limit.",
            f"Repair the sliding-window loop in {fn} so total never exceeds limit.",
        ),
    )


# ===========================================================================
# Category 2: Stack, Queue & Parser Algorithms (7 Archetypes)
# ===========================================================================


def _algo_delimiter_max_depth(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("lexing", "syntax", "exprs", "nesting"),
        ("paren_depth", "nest_level", "depth_scan", "group_depth"),
        ("max_paren_depth", "nesting_peak", "paren_level_max", "measure_depth"),
    )
    fixed = (
        f"def {fn}(text: str) -> int:\n"
        '    """Return max nesting depth of () in text, or -1 if unbalanced."""\n'
        "    depth = 0\n"
        "    peak = 0\n"
        "    for ch in text:\n"
        '        if ch == "(":\n'
        "            depth += 1\n"
        "            if depth > peak:\n"
        "                peak = depth\n"
        '        elif ch == ")":\n'
        "            depth -= 1\n"
        "            if depth < 0:\n"
        "                return -1\n"
        "    return peak if depth == 0 else -1"
    )
    buggy = fixed.replace("return peak if depth == 0 else -1", "return peak")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}("((a)+(b))") == 2\n'
        f'    assert {fn}("(()") == -1\n'
        f'    assert {fn}(")(") == -1\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}("") == 0\n'
        f'    assert {fn}("(((x)))") == 3\n'
    )
    return _mk_spec(
        task_id=f"algo_paren_depth_{idx}",
        category="stack_parser",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so unclosed parentheses return -1 instead of peak.",
            f"Repair {fn} to verify depth returns to zero at end of input.",
        ),
    )


def _algo_rpn_eval(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("exprs", "stackvm", "evalkit", "postfix"),
        ("rpn", "posteval", "stack_calc", "opstack"),
        ("eval_postfix", "run_rpn", "compute_rpn", "eval_stack_ops"),
    )
    fixed = (
        f"def {fn}(tokens: list[str]) -> float:\n"
        '    """Evaluate a whitespace-split Reverse Polish Notation expression."""\n'
        "    stack: list[float] = []\n"
        "    for tok in tokens:\n"
        '        if tok in ("+", "-", "*", "/"):\n'
        "            if len(stack) < 2:\n"
        '                raise ValueError("insufficient operands")\n'
        "            rhs = stack.pop()\n"
        "            lhs = stack.pop()\n"
        '            if tok == "+":\n'
        "                stack.append(lhs + rhs)\n"
        '            elif tok == "-":\n'
        "                stack.append(lhs - rhs)\n"
        '            elif tok == "*":\n'
        "                stack.append(lhs * rhs)\n"
        "            else:\n"
        "                if rhs == 0.0:\n"
        '                    raise ValueError("division by zero")\n'
        "                stack.append(lhs / rhs)\n"
        "        else:\n"
        "            stack.append(float(tok))\n"
        "    if len(stack) != 1:\n"
        '        raise ValueError("malformed expression")\n'
        "    return round(stack[0], 4)"
    )
    buggy = fixed.replace(
        "rhs = stack.pop()\n            lhs = stack.pop()",
        "lhs = stack.pop()\n            rhs = stack.pop()",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}(["10", "3", "-"]) == 7.0\n'
        f'    assert {fn}(["8", "2", "/", "5", "+"]) == 9.0\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}(["2", "3", "+", "4", "*"]) == 20.0\n'
        f'    assert {fn}(["15", "5", "/"]) == 3.0\n'
    )
    return _mk_spec(
        task_id=f"algo_rpn_eval_{idx}",
        category="stack_parser",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so subtraction and division pop rhs before lhs.",
            f"Repair operand pop order in {fn} so non-commutative RPN ops compute lhs op rhs.",
        ),
    )


def _algo_posix_simplify_path(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("fsutil", "paths", "vpath", "nav"),
        ("normalize", "canonpath", "cleanpath", "relpath"),
        ("simplify_rel_path", "normalize_segments", "canon_subpath", "clean_path_str"),
    )
    fixed = (
        f"def {fn}(raw_path: str) -> str:\n"
        '    """Simplify a slash-separated path by resolving . and .. segments."""\n'
        "    stack: list[str] = []\n"
        '    for part in raw_path.split("/"):\n'
        '        if not part or part == ".":\n'
        "            continue\n"
        '        if part == "..":\n'
        "            if stack:\n"
        "                stack.pop()\n"
        "        else:\n"
        "            stack.append(part)\n"
        '    return "/" + "/".join(stack)'
    )
    buggy = fixed.replace(
        'if part == "..":\n            if stack:\n                stack.pop()',
        'if part == "..":\n            stack.clear()',
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}("/a/b/../c/./d/") == "/a/c/d"\n'
        f'    assert {fn}("/../") == "/"\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}("/x/y/z/../../w") == "/x/w"\n'
        f'    assert {fn}("///") == "/"\n'
    )
    return _mk_spec(
        task_id=f"algo_simplify_path_{idx}",
        category="stack_parser",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so '..' pops only one segment from stack rather than clearing all segments.",
            f"Repair parent-directory handling in {fn}.",
        ),
    )


def _algo_undo_log_replay(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("journal", "editors", "history", "cmdlog"),
        ("replay", "undolog", "opbuf", "events"),
        ("replay_edit_log", "apply_undo_ops", "resolve_history", "fold_actions"),
    )
    fixed = (
        f"def {fn}(events: list[tuple[str, str]]) -> list[str]:\n"
        '    """Replay (push/undo/clear, value) events into the final item stack."""\n'
        "    state: list[str] = []\n"
        "    for kind, val in events:\n"
        '        if kind == "push":\n'
        "            state.append(val)\n"
        '        elif kind == "undo":\n'
        "            if state:\n"
        "                state.pop()\n"
        '        elif kind == "clear":\n'
        "            state.clear()\n"
        "        else:\n"
        '            raise ValueError("unknown event kind")\n'
        "    return state"
    )
    buggy = fixed.replace(
        "if state:\n                state.pop()",
        "if state:\n                state.pop(0)",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}([("push", "a"), ("push", "b"), ("undo", ""), ("push", "c")]) == ["a", "c"]\n'
        f'    assert {fn}([("undo", ""), ("push", "x")]) == ["x"]\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}([("push", "a"), ("clear", ""), ("push", "z")]) == ["z"]\n'
        f"    assert {fn}([]) == []\n"
    )
    return _mk_spec(
        task_id=f"algo_undo_replay_{idx}",
        category="stack_parser",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so undo removes the most recent pushed item (LIFO).",
            f"Repair undo pop behavior in {fn}.",
        ),
    )


def _algo_ring_buffer_tail(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("queues", "buffers", "streams", "ring"),
        ("fifo_win", "ringbuf", "tailbuf", "capqueue"),
        ("bounded_fifo_state", "ring_window", "cap_queue_tail", "apply_fifo_ops"),
    )
    fixed = (
        f"def {fn}(ops: list[tuple[str, int]], capacity: int) -> list[int]:\n"
        '    """Apply (add/drop, val) ops to a bounded FIFO queue dropping oldest on overflow."""\n'
        "    if capacity <= 0:\n"
        '        raise ValueError("capacity must be positive")\n'
        "    buf: list[int] = []\n"
        "    for op, val in ops:\n"
        '        if op == "add":\n'
        "            if len(buf) == capacity:\n"
        "                buf.pop(0)\n"
        "            buf.append(val)\n"
        '        elif op == "drop":\n'
        "            if buf:\n"
        "                buf.pop(0)\n"
        "    return buf"
    )
    buggy = fixed.replace(
        "buf.pop(0)\n            buf.append(val)",
        "buf.pop()\n            buf.append(val)",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}([("add", 1), ("add", 2), ("add", 3)], 2) == [2, 3]\n'
        f'    assert {fn}([("add", 1), ("add", 2), ("drop", 0), ("add", 4)], 2) == [2, 4]\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}([("add", 5), ("add", 6), ("add", 7), ("add", 8)], 3) == [6, 7, 8]\n'
        f'    assert {fn}([("drop", 0)], 2) == []\n'
    )
    return _mk_spec(
        task_id=f"algo_ring_fifo_{idx}",
        category="stack_parser",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so overflow evicts the oldest element at index 0.",
            f"Repair FIFO overflow eviction in {fn}.",
        ),
    )


def _algo_kv_pair_parse(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("parsing", "kvstore", "headers", "wire"),
        ("kv_parse", "param_lex", "tag_parse", "field_read"),
        ("parse_kv_pairs", "decode_kv_line", "split_kv_fields", "read_kv_string"),
    )
    fixed = (
        f"def {fn}(raw: str) -> dict[str, str]:\n"
        '    """Parse semicolon-delimited key=value pairs, ignoring empty segments."""\n'
        "    out: dict[str, str] = {}\n"
        '    for seg in raw.split(";"):\n'
        "        part = seg.strip()\n"
        "        if not part:\n"
        "            continue\n"
        '        if "=" not in part:\n'
        '            raise ValueError("missing equals separator")\n'
        '        key, val = part.split("=", 1)\n'
        "        key = key.strip()\n"
        "        if not key:\n"
        '            raise ValueError("empty key")\n'
        "        out[key] = val.strip()\n"
        "    return out"
    )
    buggy = fixed.replace('part.split("=", 1)', 'part.split("=")')
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}("host=alpha; expr=a=b; ") == {{"host": "alpha", "expr": "a=b"}}\n'
        f'    assert {fn}("") == {{}}\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}("k1=1=2;k2=v2") == {{"k1": "1=2", "k2": "v2"}}\n'
        "    try:\n"
        f'        {fn}("badsegment")\n'
        '        raise AssertionError("expected ValueError")\n'
        "    except ValueError:\n"
        "        pass\n"
    )
    return _mk_spec(
        task_id=f"algo_kv_parse_{idx}",
        category="stack_parser",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so values containing '=' are split only on the first '='.",
            f"Repair key=value splitting in {fn} using maxsplit=1.",
        ),
    )


def _algo_escaped_split(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("parsing", "lexing", "wire", "delim"),
        ("esc_split", "toksplit", "csv_esc", "unquote"),
        (
            "split_escaped",
            "tokenize_escaped",
            "split_with_escape",
            "parse_escaped_list",
        ),
    )
    fixed = (
        f"def {fn}(text: str, sep: str) -> list[str]:\n"
        '    """Split text on sep while treating backslash-escaped sep as literal."""\n'
        "    if len(sep) != 1:\n"
        '        raise ValueError("sep must be a single character")\n'
        "    parts: list[str] = []\n"
        "    buf: list[str] = []\n"
        "    escaped = False\n"
        "    for ch in text:\n"
        "        if escaped:\n"
        "            buf.append(ch)\n"
        "            escaped = False\n"
        '        elif ch == "\\\\":\n'
        "            escaped = True\n"
        "        elif ch == sep:\n"
        '            parts.append("".join(buf))\n'
        "            buf = []\n"
        "        else:\n"
        "            buf.append(ch)\n"
        '    parts.append("".join(buf))\n'
        "    return parts"
    )
    buggy = fixed.replace(
        'parts.append("".join(buf))\n    return parts', "return parts"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}("a,b\\\\,c,d", ",") == ["a", "b,c", "d"]\n'
        f'    assert {fn}("solo", ",") == ["solo"]\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}("x:y\\\\:z", ":") == ["x", "y:z"]\n'
        f'    assert {fn}("", ",") == [""]\n'
    )
    return _mk_spec(
        task_id=f"algo_escaped_split_{idx}",
        category="stack_parser",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so the final accumulated token buffer is appended before returning.",
            f"Repair trailing token flush in {fn}.",
        ),
    )


# ===========================================================================
# Category 3: Interval, Schedule & Timeline Algorithms (6 Archetypes)
# ===========================================================================


def _algo_non_overlapping_count(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("schedkit", "planner", "calops", "slots"),
        ("greedy_slots", "room_pack", "slot_max", "job_pick"),
        (
            "max_disjoint_slots",
            "pack_non_overlapping",
            "select_max_jobs",
            "greedy_slot_count",
        ),
    )
    fixed = (
        f"def {fn}(slots: list[tuple[int, int]]) -> int:\n"
        '    """Return maximum count of mutually non-overlapping [start, end) slots."""\n'
        "    valid = [(s, e) for s, e in slots if e > s]\n"
        "    valid.sort(key=lambda pair: (pair[1], pair[0]))\n"
        "    count = 0\n"
        "    last_end: int | None = None\n"
        "    for start, end in valid:\n"
        "        if last_end is None or start >= last_end:\n"
        "            count += 1\n"
        "            last_end = end\n"
        "    return count"
    )
    buggy = fixed.replace(
        "valid.sort(key=lambda pair: (pair[1], pair[0]))",
        "valid.sort(key=lambda pair: (pair[0], pair[1]))",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([(0, 10), (1, 3), (3, 5), (5, 8)]) == 3\n"
        f"    assert {fn}([]) == 0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([(0, 100), (1, 2), (2, 3), (3, 4)]) == 3\n"
        f"    assert {fn}([(4, 4), (1, 3)]) == 1\n"
    )
    return _mk_spec(
        task_id=f"algo_non_overlap_{idx}",
        category="interval_schedule",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to sort intervals by end time first for optimal greedy packing.",
            f"Repair interval sort key in {fn}.",
        ),
    )


def _algo_interval_clip(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("schedkit", "timeline", "ranges", "clipper"),
        ("win_clip", "span_crop", "range_trim", "band_clip"),
        ("clip_intervals", "crop_spans", "trim_ranges", "intersect_window"),
    )
    fixed = (
        f"def {fn}(spans: list[tuple[int, int]], lo: int, upper: int) -> list[tuple[int, int]]:\n"
        '    """Clip [start, end) spans to [lo, upper), dropping empty results."""\n'
        "    if lo > upper:\n"
        '        raise ValueError("lo must not exceed upper")\n'
        "    out: list[tuple[int, int]] = []\n"
        "    for start, end in spans:\n"
        "        cs = max(start, lo)\n"
        "        ce = min(end, upper)\n"
        "        if ce > cs:\n"
        "            out.append((cs, ce))\n"
        "    return out"
    )
    buggy = fixed.replace("if ce > cs:", "if ce >= cs:")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([(0, 5), (4, 12), (10, 15)], 2, 10) == [(2, 5), (4, 10)]\n"
        f"    assert {fn}([(0, 2)], 2, 8) == []\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([(1, 3), (4, 6)], 10, 20) == []\n"
        f"    assert {fn}([(5, 9)], 5, 9) == [(5, 9)]\n"
    )
    return _mk_spec(
        task_id=f"algo_interval_clip_{idx}",
        category="interval_schedule",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to drop zero-width clipped intervals where ce == cs.",
            f"Repair the empty-interval filter in {fn} to require ce > cs.",
        ),
    )


def _algo_schedule_gaps(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("schedkit", "calops", "timeline", "roster"),
        ("free_gaps", "open_wins", "idle_slots", "avail_spans"),
        ("find_free_gaps", "open_windows", "idle_intervals", "free_blocks"),
    )
    fixed = (
        f"def {fn}(busy: list[tuple[int, int]], day_start: int, day_end: int) -> list[tuple[int, int]]:\n"
        '    """Return free [start, end) gaps inside [day_start, day_end) outside busy blocks."""\n'
        "    if day_start > day_end:\n"
        '        raise ValueError("day_start must not exceed day_end")\n'
        "    ordered = sorted((max(s, day_start), min(e, day_end)) for s, e in busy if e > day_start and s < day_end)\n"
        "    gaps: list[tuple[int, int]] = []\n"
        "    cursor = day_start\n"
        "    for start, end in ordered:\n"
        "        if start > cursor:\n"
        "            gaps.append((cursor, start))\n"
        "        if end > cursor:\n"
        "            cursor = end\n"
        "    if cursor < day_end:\n"
        "        gaps.append((cursor, day_end))\n"
        "    return gaps"
    )
    buggy = fixed.replace("if end > cursor:\n            cursor = end", "cursor = end")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([(2, 8), (3, 5), (9, 10)], 0, 12) == [(0, 2), (8, 9), (10, 12)]\n"
        f"    assert {fn}([], 0, 5) == [(0, 5)]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([(0, 12)], 0, 12) == []\n"
        f"    assert {fn}([(1, 6), (2, 4)], 0, 8) == [(0, 1), (6, 8)]\n"
    )
    return _mk_spec(
        task_id=f"algo_schedule_gaps_{idx}",
        category="interval_schedule",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so nested busy intervals never move cursor backward.",
            f"Repair cursor update in {fn} using max(cursor, end).",
        ),
    )


def _algo_sweep_max_overlap(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("schedkit", "load", "concurrency", "timeline"),
        ("sweep", "peak_conc", "overlap_max", "active_peak"),
        (
            "max_concurrent_events",
            "peak_overlap",
            "highest_concurrency",
            "sweep_peak_load",
        ),
    )
    fixed = (
        f"def {fn}(events: list[tuple[int, int]]) -> int:\n"
        '    """Return peak simultaneous active count over half-open [start, end) events."""\n'
        "    points: list[tuple[int, int]] = []\n"
        "    for start, end in events:\n"
        "        if end > start:\n"
        "            points.append((start, 1))\n"
        "            points.append((end, -1))\n"
        "    points.sort(key=lambda p: (p[0], p[1]))\n"
        "    cur = 0\n"
        "    best = 0\n"
        "    for _ts, delta in points:\n"
        "        cur += delta\n"
        "        if cur > best:\n"
        "            best = cur\n"
        "    return best"
    )
    buggy = fixed.replace(
        "points.sort(key=lambda p: (p[0], p[1]))",
        "points.sort(key=lambda p: (p[0], -p[1]))",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([(0, 5), (5, 10)]) == 1\n"
        f"    assert {fn}([(1, 6), (2, 5), (3, 4)]) == 3\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([]) == 0\n"
        f"    assert {fn}([(0, 4), (2, 6), (4, 8)]) == 2\n"
    )
    return _mk_spec(
        task_id=f"algo_sweep_overlap_{idx}",
        category="interval_schedule",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so end events (-1) are processed before start events (+1) at equal timestamps.",
            f"Repair sweep-line tie-breaking in {fn} for half-open [start, end) intervals.",
        ),
    )


def _algo_earliest_free_slot(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("schedkit", "booking", "calops", "allocator"),
        ("first_slot", "book_win", "next_open", "slot_seek"),
        (
            "earliest_slot",
            "first_available_start",
            "next_free_time",
            "find_booking_start",
        ),
    )
    fixed = (
        f"def {fn}(busy: list[tuple[int, int]], lo: int, upper: int, dur: int) -> int | None:\n"
        '    """Return earliest start t in [lo, upper - dur] where [t, t + dur) avoids busy spans."""\n'
        "    if dur <= 0:\n"
        '        raise ValueError("dur must be positive")\n'
        "    cursor = lo\n"
        "    for start, end in sorted(busy):\n"
        "        if end <= cursor:\n"
        "            continue\n"
        "        if start - cursor >= dur and cursor + dur <= upper:\n"
        "            return cursor\n"
        "        if end > cursor:\n"
        "            cursor = end\n"
        "    if upper - cursor >= dur:\n"
        "        return cursor\n"
        "    return None"
    )
    buggy = fixed.replace("if start - cursor >= dur", "if start - cursor > dur")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([(2, 5), (8, 10)], 0, 12, 3) == 5\n"
        f"    assert {fn}([(0, 4), (4, 10)], 0, 10, 2) is None\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([(0, 3)], 0, 6, 3) == 3\n"
        f"    assert {fn}([], 2, 5, 4) is None\n"
    )
    return _mk_spec(
        task_id=f"algo_earliest_slot_{idx}",
        category="interval_schedule",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so an exact-fit gap of length == dur is accepted.",
            f"Repair the gap-length comparison in {fn} to use >= dur.",
        ),
    )


def _algo_stepped_schedule_rate(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("schedkit", "tariffs", "rates", "timeline"),
        ("step_rate", "knot_lookup", "time_band", "tariff_step"),
        (
            "lookup_step_rate",
            "active_band_rate",
            "resolve_knot_value",
            "effective_step_rate",
        ),
    )
    fixed = (
        f"def {fn}(knots: list[tuple[int, float]], ts: int) -> float:\n"
        '    """Return rate for the latest knot with knot_ts <= ts."""\n'
        "    if not knots:\n"
        '        raise ValueError("knots must be non-empty")\n'
        "    ordered = sorted(knots, key=lambda k: k[0])\n"
        "    if ts < ordered[0][0]:\n"
        '        raise ValueError("ts precedes earliest knot")\n'
        "    chosen = ordered[0][1]\n"
        "    for k_ts, val in ordered:\n"
        "        if k_ts <= ts:\n"
        "            chosen = val\n"
        "        else:\n"
        "            break\n"
        "    return chosen"
    )
    buggy = fixed.replace("if k_ts <= ts:", "if k_ts < ts:")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([(10, 2.5), (0, 1.0), (20, 4.0)], 10) == 2.5\n"
        f"    assert {fn}([(0, 1.0), (10, 2.5)], 15) == 2.5\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([(0, 1.0), (10, 2.5)], 0) == 1.0\n"
        f"    assert {fn}([(0, 1.0), (10, 2.5), (20, 3.0)], 20) == 3.0\n"
    )
    return _mk_spec(
        task_id=f"algo_step_rate_{idx}",
        category="interval_schedule",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so a knot starting exactly at ts is selected.",
            f"Repair the knot boundary check in {fn} to use <= ts.",
        ),
    )


# ===========================================================================
# Category 4: Mapping, Graph & Grouping Algorithms (7 Archetypes)
# ===========================================================================


def _algo_inverted_index(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("indexing", "catalog", "searchkit", "tables"),
        ("inv_idx", "postings", "term_map", "doc_index"),
        ("build_postings_map", "invert_doc_terms", "index_terms", "term_to_docs"),
    )
    fixed = (
        f"def {fn}(docs: list[tuple[str, list[str]]]) -> dict[str, list[str]]:\n"
        '    """Build {lowercase_term: sorted unique doc_ids} inverted index."""\n'
        "    buckets: dict[str, set[str]] = {}\n"
        "    for doc_id, words in docs:\n"
        "        for w in words:\n"
        "            term = w.strip().lower()\n"
        "            if not term:\n"
        "                continue\n"
        "            buckets.setdefault(term, set()).add(doc_id)\n"
        "    return {k: sorted(v) for k, v in sorted(buckets.items())}"
    )
    buggy = fixed.replace(
        "buckets: dict[str, set[str]] = {}\n    for doc_id, words in docs:\n        for w in words:\n            term = w.strip().lower()\n            if not term:\n                continue\n            buckets.setdefault(term, set()).add(doc_id)\n    return {k: sorted(v) for k, v in sorted(buckets.items())}",
        "buckets: dict[str, list[str]] = {}\n    for doc_id, words in docs:\n        for w in words:\n            term = w.strip().lower()\n            if not term:\n                continue\n            buckets.setdefault(term, []).append(doc_id)\n    return {k: sorted(v) for k, v in sorted(buckets.items())}",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}([("d2", ["Alpha", "alpha"]), ("d1", ["alpha", "beta"])]) == {{"alpha": ["d1", "d2"], "beta": ["d1"]}}\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}([("d1", [" ", "X", "x"])]) == {{"x": ["d1"]}}\n'
        f"    assert {fn}([]) == {{}}\n"
    )
    return _mk_spec(
        task_id=f"algo_inv_index_{idx}",
        category="mapping_graph",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so duplicate doc_ids per term are deduplicated.",
            f"Repair {fn} to store unique sorted doc_ids for each normalized term.",
        ),
    )


def _algo_freq_tier_bucket(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("grouping", "ranking", "tiers", "counts"),
        ("freq_tier", "band_group", "hot_cold", "tier_map"),
        (
            "bucket_by_frequency",
            "group_count_tiers",
            "classify_hit_tiers",
            "tier_counts",
        ),
    )
    fixed = (
        f"def {fn}(counts: dict[str, int], mid_cut: int, high_cut: int) -> dict[str, list[str]]:\n"
        '    """Group keys into sorted low/mid/high lists using mid_cut and high_cut."""\n'
        "    if mid_cut > high_cut:\n"
        '        raise ValueError("mid_cut must not exceed high_cut")\n'
        '    out: dict[str, list[str]] = {"low": [], "mid": [], "high": []}\n'
        "    for key in sorted(counts):\n"
        "        c = counts[key]\n"
        "        if c >= high_cut:\n"
        '            out["high"].append(key)\n'
        "        elif c >= mid_cut:\n"
        '            out["mid"].append(key)\n'
        "        else:\n"
        '            out["low"].append(key)\n'
        "    return out"
    )
    buggy = fixed.replace(
        'if c >= high_cut:\n            out["high"].append(key)\n        elif c >= mid_cut:\n            out["mid"].append(key)',
        'if c >= mid_cut:\n            out["mid"].append(key)\n        elif c >= high_cut:\n            out["high"].append(key)',
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}({{"b": 10, "a": 5, "c": 1}}, 5, 10) == {{"low": ["c"], "mid": ["a"], "high": ["b"]}}\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}({{"x": 20, "y": 15}}, 5, 10) == {{"low": [], "mid": [], "high": ["x", "y"]}}\n'
    )
    return _mk_spec(
        task_id=f"algo_freq_tier_{idx}",
        category="mapping_graph",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so high_cut is checked before mid_cut.",
            f"Repair branch ordering in {fn} so counts >= high_cut land in 'high'.",
        ),
    )


def _algo_dict_delta_diff(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("diffing", "snapshots", "records", "maps"),
        ("dict_diff", "map_delta", "kv_diff", "state_diff"),
        ("diff_flat_maps", "compute_map_delta", "compare_records", "shallow_dict_diff"),
    )
    fixed = (
        f"def {fn}(before: dict[str, int], after: dict[str, int]) -> dict[str, list[str]]:\n"
        '    """Return sorted keys for added, removed, and changed entries."""\n'
        "    added = sorted(k for k in after if k not in before)\n"
        "    removed = sorted(k for k in before if k not in after)\n"
        "    changed = sorted(k for k in before if k in after and before[k] != after[k])\n"
        '    return {"added": added, "removed": removed, "changed": changed}'
    )
    buggy = fixed.replace("before[k] != after[k]", "before[k] == after[k]")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}({{"a": 1, "b": 2}}, {{"b": 3, "c": 4}}) == {{"added": ["c"], "removed": ["a"], "changed": ["b"]}}\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}({{"k": 1}}, {{"k": 1}}) == {{"added": [], "removed": [], "changed": []}}\n'
    )
    return _mk_spec(
        task_id=f"algo_dict_diff_{idx}",
        category="mapping_graph",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so changed collects keys whose values differ between before and after.",
            f"Repair the changed-key predicate in {fn}.",
        ),
    )


def _algo_dep_chain_resolve(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("dagkit", "deps", "graphs", "buildops"),
        ("dep_order", "topo_walk", "chain_res", "graph_seq"),
        ("resolve_dep_chain", "linearize_deps", "ordered_deps", "collect_chain"),
    )
    fixed = (
        f"def {fn}(deps: dict[str, str | None], start: str) -> list[str]:\n"
        '    """Walk single-parent dependency chain from start, raising ValueError on cycles."""\n'
        "    order: list[str] = []\n"
        "    visited: set[str] = set()\n"
        "    cur: str | None = start\n"
        "    while cur is not None:\n"
        "        if cur in visited:\n"
        '            raise ValueError("cycle detected")\n'
        "        visited.add(cur)\n"
        "        order.append(cur)\n"
        "        cur = deps.get(cur)\n"
        "    return order"
    )
    buggy = fixed.replace(
        '        if cur in visited:\n            raise ValueError("cycle detected")\n',
        "        if cur in visited:\n            break\n",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}({{"a": "b", "b": "c", "c": None}}, "a") == ["a", "b", "c"]\n'
        "    try:\n"
        f'        {fn}({{"a": "b", "b": "a"}}, "a")\n'
        '        raise AssertionError("expected ValueError")\n'
        "    except ValueError:\n"
        "        pass\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}({{"x": None}}, "x") == ["x"]\n'
        f'    assert {fn}({{}}, "solo") == ["solo"]\n'
    )
    return _mk_spec(
        task_id=f"algo_dep_chain_{idx}",
        category="mapping_graph",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to raise ValueError on dependency cycles instead of breaking silently.",
            f"Repair cycle handling in {fn}.",
        ),
    )


def _algo_priority_merge_dicts(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("maps", "layers", "overlays", "prefs"),
        ("prio_merge", "layer_fold", "rank_merge", "opt_merge"),
        (
            "merge_by_priority",
            "fold_priority_maps",
            "combine_ranked_dicts",
            "overlay_by_rank",
        ),
    )
    fixed = (
        f"def {fn}(layers: list[tuple[int, dict[str, str]]]) -> dict[str, str]:\n"
        '    """Merge (priority, dict) layers so higher priority overrides lower priority."""\n'
        "    merged: dict[str, str] = {}\n"
        "    for _prio, mapping in sorted(layers, key=lambda item: item[0]):\n"
        "        for k, v in mapping.items():\n"
        "            merged[k] = v\n"
        "    return merged"
    )
    buggy = fixed.replace(
        "key=lambda item: item[0])", "key=lambda item: item[0], reverse=True)"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}([(2, {{"a": "upper"}}), (1, {{"a": "lo", "b": "keep"}})]) == {{"a": "upper", "b": "keep"}}\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}([(10, {{"k": "top"}}), (5, {{"k": "mid"}}), (1, {{"k": "bot"}})]) == {{"k": "top"}}\n'
        f"    assert {fn}([]) == {{}}\n"
    )
    return _mk_spec(
        task_id=f"algo_prio_merge_{idx}",
        category="mapping_graph",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so layers apply in ascending priority order and highest priority wins.",
            f"Repair sort direction in {fn}.",
        ),
    )


def _algo_sparse_vec_dot(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("linalg", "vectors", "sparse", "features"),
        ("sdot", "vec_inner", "sp_dot", "dot_map"),
        ("sparse_dot_product", "inner_sparse_vec", "dot_sparse_maps", "sparse_inner"),
    )
    fixed = (
        f"def {fn}(vec_a: dict[int, float], vec_b: dict[int, float]) -> float:\n"
        '    """Compute dot product of two sparse {index: value} vectors."""\n'
        "    if len(vec_a) > len(vec_b):\n"
        "        small, large = vec_b, vec_a\n"
        "    else:\n"
        "        small, large = vec_a, vec_b\n"
        "    total = 0.0\n"
        "    for idx, val in small.items():\n"
        "        if idx in large:\n"
        "            total += val * large[idx]\n"
        "    return round(total, 6)"
    )
    buggy = fixed.replace("total += val * large[idx]", "total += val + large[idx]")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}({{0: 2.0, 3: 4.0}}, {{1: 5.0, 3: 2.5}}) == 10.0\n"
        f"    assert {fn}({{0: 1.0}}, {{2: 3.0}}) == 0.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}({{0: -2.0, 2: 3.0}}, {{0: 4.0, 2: 2.0}}) == -2.0\n"
        f"    assert {fn}({{}}, {{0: 1.0}}) == 0.0\n"
    )
    return _mk_spec(
        task_id=f"algo_sparse_dot_{idx}",
        category="mapping_graph",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to multiply matching sparse coordinates instead of adding them.",
            f"Repair the inner-product accumulation in {fn}.",
        ),
    )


def _algo_histogram_bins(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("histkit", "binning", "dist", "tally"),
        ("hist_count", "bin_tally", "width_bins", "slot_hist"),
        (
            "count_fixed_bins",
            "tally_histogram",
            "fixed_width_hist",
            "bin_sample_counts",
        ),
    )
    fixed = (
        f"def {fn}(vals: list[float], lo: float, width: float, num_bins: int) -> list[int]:\n"
        '    """Count vals into num_bins fixed-width bins starting at lo; ignore out-of-range."""\n'
        "    if width <= 0.0 or num_bins <= 0:\n"
        '        raise ValueError("width and num_bins must be positive")\n'
        "    counts = [0] * num_bins\n"
        "    upper = lo + width * num_bins\n"
        "    for v in vals:\n"
        "        if v < lo or v >= upper:\n"
        "            continue\n"
        "        idx = int((v - lo) // width)\n"
        "        if idx >= num_bins:\n"
        "            idx = num_bins - 1\n"
        "        counts[idx] += 1\n"
        "    return counts"
    )
    buggy = fixed.replace("if v < lo or v >= upper:", "if v <= lo or v > upper:")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([0.0, 2.5, 5.0, 9.9, 10.0], 0.0, 5.0, 2) == [2, 2]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([-1.0, 1.0, 3.0], 1.0, 2.0, 2) == [1, 1]\n"
        f"    assert {fn}([], 0.0, 1.0, 3) == [0, 0, 0]\n"
    )
    return _mk_spec(
        task_id=f"algo_histogram_{idx}",
        category="mapping_graph",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so bins are half-open [lo, upper): include lo and exclude upper.",
            f"Repair range boundaries in {fn}.",
        ),
    )


# ===========================================================================
# Category 5: Numeric, Financial & Scientific Multi-Term Formulas (7 Archetypes)
# ===========================================================================


def _algo_progressive_tax_tiers(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("finops", "brackets", "levies", "billing"),
        ("prog_fee", "tier_levy", "marg_calc", "grad_bill"),
        ("progressive_levy", "marginal_fee", "tiered_charge", "bracket_bill"),
    )
    fixed = (
        f"def {fn}(income: float, brackets: list[tuple[float, float]]) -> float:\n"
        '    """Compute progressive charge over sorted (upper_limit, rate) brackets."""\n'
        "    if income < 0.0:\n"
        '        raise ValueError("income must be non-negative")\n'
        "    total = 0.0\n"
        "    prev = 0.0\n"
        "    for limit, rate in sorted(brackets, key=lambda b: b[0]):\n"
        "        if income <= prev:\n"
        "            break\n"
        "        span = min(income, limit) - prev\n"
        "        if span > 0.0:\n"
        "            total += span * rate\n"
        "        prev = limit\n"
        "    return round(total, 2)"
    )
    buggy = fixed.replace(
        "span = min(income, limit) - prev", "span = min(income, limit)"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(150.0, [(100.0, 0.1), (200.0, 0.2)]) == 20.0\n"
        f"    assert {fn}(50.0, [(100.0, 0.1), (200.0, 0.2)]) == 5.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(0.0, [(100.0, 0.1)]) == 0.0\n"
        f"    assert {fn}(250.0, [(100.0, 0.1), (200.0, 0.2)]) == 30.0\n"
    )
    return _mk_spec(
        task_id=f"algo_prog_tax_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so each bracket charges only the marginal slice above prev.",
            f"Repair bracket span calculation in {fn} to subtract prev.",
        ),
    )


def _algo_weighted_allocation(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("alloc", "quotas", "budgeting", "shares"),
        ("prop_split", "weight_alloc", "unit_div", "share_dist"),
        (
            "allocate_integer_units",
            "proportional_shares",
            "split_units_weighted",
            "distribute_quota",
        ),
    )
    fixed = (
        f"def {fn}(total: int, weights: list[int]) -> list[int]:\n"
        '    """Allocate total integer units proportionally, giving remainder to highest-weight index."""\n'
        "    if total < 0 or not weights or any(w < 0 for w in weights):\n"
        '        raise ValueError("invalid total or weights")\n'
        "    w_sum = sum(weights)\n"
        "    if w_sum == 0:\n"
        '        raise ValueError("weights sum must be positive")\n'
        "    shares = [(total * w) // w_sum for w in weights]\n"
        "    rem = total - sum(shares)\n"
        "    if rem > 0:\n"
        "        best_i = max(range(len(weights)), key=lambda pos: weights[pos])\n"
        "        shares[best_i] += rem\n"
        "    return shares"
    )
    buggy = fixed.replace(
        "    if rem > 0:\n        best_i = max(range(len(weights)), key=lambda pos: weights[pos])\n        shares[best_i] += rem\n",
        "",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(10, [1, 2]) == [3, 7]\n"
        f"    assert {fn}(10, [1, 1]) == [5, 5]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(7, [2, 1, 1]) == [4, 1, 2] or sum({fn}(7, [2, 1, 1])) == 7\n"
        f"    assert {fn}(11, [3, 1]) == [9, 2]\n"
    )
    return _mk_spec(
        task_id=f"algo_weighted_alloc_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so integer remainder units are added to the highest-weight bucket.",
            f"Repair remainder distribution in {fn} so sum(shares) == total.",
        ),
    )


def _algo_decay_with_floor(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("physics", "damping", "cooling", "decaykit"),
        ("exp_floor", "damp_step", "cool_curve", "attenuate"),
        ("damped_value", "geometric_decay_floor", "attenuated_level", "decay_with_min"),
    )
    fixed = (
        f"def {fn}(initial: float, decay_rate: float, steps: int, floor_val: float) -> float:\n"
        '    """Compute initial * (1 - decay_rate)**steps floored at floor_val."""\n'
        "    if not 0.0 <= decay_rate <= 1.0 or steps < 0:\n"
        '        raise ValueError("decay_rate must be in [0, 1] and steps >= 0")\n'
        "    val = initial * ((1.0 - decay_rate) ** steps)\n"
        "    return round(max(floor_val, val), 4)"
    )
    buggy = fixed.replace("1.0 - decay_rate", "1.0 + decay_rate")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(100.0, 0.5, 2, 10.0) == 25.0\n"
        f"    assert {fn}(100.0, 0.5, 5, 10.0) == 10.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(80.0, 0.25, 0, 5.0) == 80.0\n"
        f"    assert {fn}(50.0, 0.2, 2, 1.0) == 32.0\n"
    )
    return _mk_spec(
        task_id=f"algo_decay_floor_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so decay_rate reduces initial using (1.0 - decay_rate) ** steps.",
            f"Repair the geometric decay base in {fn}.",
        ),
    )


def _algo_deadband_latch(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("control", "servo", "actuators", "regulators"),
        ("deadband", "tristate", "band_ctrl", "zone_latch"),
        ("deadband_states", "tristate_track", "band_controller", "zone_latch_seq"),
    )
    fixed = (
        f"def {fn}(vals: list[float], center: float, half_band: float) -> list[int]:\n"
        '    """Emit -1/0/+1 states; stay in current state while inside [center-half_band, center+half_band]."""\n'
        "    if half_band < 0.0:\n"
        '        raise ValueError("half_band must be non-negative")\n'
        "    lo = center - half_band\n"
        "    upper = center + half_band\n"
        "    state = 0\n"
        "    out: list[int] = []\n"
        "    for v in vals:\n"
        "        if v > upper:\n"
        "            state = 1\n"
        "        elif v < lo:\n"
        "            state = -1\n"
        "        out.append(state)\n"
        "    return out"
    )
    buggy = fixed.replace(
        "        elif v < lo:\n            state = -1",
        "        elif v < lo:\n            state = -1\n        else:\n            state = 0",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([10.0, 13.0, 11.0, 7.0, 9.0], 10.0, 2.0) == [0, 1, 1, -1, -1]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([12.0, 8.0], 10.0, 2.0) == [0, 0]\n"
        f"    assert {fn}([], 0.0, 1.0) == []\n"
    )
    return _mk_spec(
        task_id=f"algo_deadband_latch_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so values inside the deadband preserve the previous latched state instead of resetting to 0.",
            f"Repair deadband latching in {fn}.",
        ),
    )


def _algo_ema_series(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("filters", "smoothing", "timeseries", "dsp"),
        ("ema", "exp_smooth", "ewma", "alpha_filt"),
        ("compute_ema", "exp_moving_avg", "smooth_ewma", "alpha_filter_series"),
    )
    fixed = (
        f"def {fn}(vals: list[float], alpha: float) -> list[float]:\n"
        '    """Compute exponential moving average series rounded to 4 decimals."""\n'
        "    if not 0.0 < alpha <= 1.0:\n"
        '        raise ValueError("alpha must be in (0, 1]")\n'
        "    if not vals:\n"
        "        return []\n"
        "    cur = float(vals[0])\n"
        "    out = [round(cur, 4)]\n"
        "    for v in vals[1:]:\n"
        "        cur = alpha * v + (1.0 - alpha) * cur\n"
        "        out.append(round(cur, 4))\n"
        "    return out"
    )
    buggy = fixed.replace(
        "cur = alpha * v + (1.0 - alpha) * cur", "cur = (1.0 - alpha) * v + alpha * cur"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([10.0, 20.0, 20.0], 0.2) == [10.0, 12.0, 13.6]\n"
        f"    assert {fn}([], 0.5) == []\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([4.0, 8.0], 1.0) == [4.0, 8.0]\n"
        f"    assert {fn}([5.0], 0.3) == [5.0]\n"
    )
    return _mk_spec(
        task_id=f"algo_ema_series_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so alpha weights the new sample v and (1 - alpha) weights cur.",
            f"Repair the EMA update weights in {fn}.",
        ),
    )


def _algo_minmax_scale_series(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("scaling", "prep", "features", "norms"),
        ("minmax", "unit_scale_vec", "range_norm", "zero_one"),
        ("minmax_scale", "scale_unit_range", "normalize_minmax", "rescale_zero_one"),
    )
    fixed = (
        f"def {fn}(vals: list[float]) -> list[float]:\n"
        '    """Scale vals into [0.0, 1.0]; constant non-empty lists map to all 0.0."""\n'
        "    if not vals:\n"
        "        return []\n"
        "    lo = min(vals)\n"
        "    upper = max(vals)\n"
        "    span = upper - lo\n"
        "    if span == 0.0:\n"
        "        return [0.0 for _ in vals]\n"
        "    return [round((v - lo) / span, 4) for v in vals]"
    )
    buggy = fixed.replace(
        "    if span == 0.0:\n        return [0.0 for _ in vals]\n", ""
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([10.0, 15.0, 20.0]) == [0.0, 0.5, 1.0]\n"
        f"    assert {fn}([7.0, 7.0]) == [0.0, 0.0]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([]) == []\n"
        f"    assert {fn}([-2.0, 0.0, 2.0]) == [0.0, 0.5, 1.0]\n"
    )
    return _mk_spec(
        task_id=f"algo_minmax_scale_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to return all 0.0 without ZeroDivisionError when span == 0.0.",
            f"Guard constant-series division by zero in {fn}.",
        ),
    )


def _algo_rolling_checksum(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("integrity", "frames", "codec", "wire"),
        ("checksum", "modsum", "crc_lite", "digest_num"),
        (
            "weighted_mod_checksum",
            "position_checksum",
            "frame_mod_sum",
            "calc_pos_digest",
        ),
    )
    fixed = (
        f"def {fn}(octets: list[int], modulus: int = 251) -> int:\n"
        '    """Compute 1-indexed weighted modular checksum sum((pos + 1) * b) % modulus."""\n'
        "    if modulus <= 1:\n"
        '        raise ValueError("modulus must be > 1")\n'
        "    acc = 0\n"
        "    for idx, val in enumerate(octets, start=1):\n"
        "        acc = (acc + idx * val) % modulus\n"
        "    return acc"
    )
    buggy = fixed.replace("enumerate(octets, start=1)", "enumerate(octets, start=0)")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([10, 20, 30], 251) == 140\n"
        f"    assert {fn}([], 251) == 0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([100, 100], 251) == 49\n"
        f"    assert {fn}([5], 17) == 5\n"
    )
    return _mk_spec(
        task_id=f"algo_checksum_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so positions are 1-indexed (start=1) instead of 0-indexed.",
            f"Repair enumerate start index in {fn}.",
        ),
    )


# ===========================================================================
# Category 6: Cache, Rate-Limiter & State-Machine Algorithms (6 Archetypes)
# ===========================================================================


def _algo_token_bucket_step(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("ratelimit", "throttle", "gates", "ingress_rl"),
        ("token_bkt", "bucket_rl", "refill_rl", "burst_gate"),
        (
            "consume_token_bucket",
            "step_token_bucket",
            "try_acquire_tokens",
            "bucket_consume",
        ),
    )
    fixed = (
        f"def {fn}(tokens: float, elapsed: float, rate: float, burst: float, cost: float) -> tuple[bool, float]:\n"
        '    """Refill bucket by elapsed*rate capped at burst, then consume cost if available."""\n'
        "    if elapsed < 0.0 or rate < 0.0 or burst <= 0.0 or cost < 0.0:\n"
        '        raise ValueError("invalid token bucket parameters")\n'
        "    avail = min(burst, tokens + elapsed * rate)\n"
        "    if avail >= cost:\n"
        "        return (True, round(avail - cost, 4))\n"
        "    return (False, round(avail, 4))"
    )
    buggy = fixed.replace(
        "avail = min(burst, tokens + elapsed * rate)", "avail = tokens + elapsed * rate"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(8.0, 5.0, 2.0, 10.0, 4.0) == (True, 6.0)\n"
        f"    assert {fn}(1.0, 1.0, 2.0, 10.0, 5.0) == (False, 3.0)\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(5.0, 10.0, 3.0, 10.0, 10.0) == (True, 0.0)\n"
        f"    assert {fn}(0.0, 0.0, 1.0, 5.0, 0.0) == (True, 0.0)\n"
    )
    return _mk_spec(
        task_id=f"algo_token_bucket_{idx}",
        category="cache_state_machine",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so refilled tokens are capped at burst before consuming cost.",
            f"Repair burst capacity clamping in {fn}.",
        ),
    )


def _algo_sliding_window_allow(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("ratelimit", "throttle", "guards", "traffic"),
        ("win_limit", "slide_rl", "hit_gate", "req_window"),
        (
            "allow_sliding_hit",
            "check_rate_window",
            "admit_request_ts",
            "sliding_limiter_step",
        ),
    )
    fixed = (
        f"def {fn}(history: list[float], now: float, window: float, limit: int) -> tuple[bool, list[float]]:\n"
        '    """Drop hits <= now - window; admit now if active count < limit."""\n'
        "    if window <= 0.0 or limit <= 0:\n"
        '        raise ValueError("window and limit must be positive")\n'
        "    cutoff = now - window\n"
        "    active = [ts for ts in history if ts > cutoff]\n"
        "    if len(active) < limit:\n"
        "        active.append(now)\n"
        "        return (True, active)\n"
        "    return (False, active)"
    )
    buggy = fixed.replace("if ts > cutoff", "if ts >= cutoff").replace(
        "if len(active) < limit:", "if len(active) <= limit:"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1.0, 4.0], 11.0, 10.0, 2) == (True, [4.0, 11.0])\n"
        f"    assert {fn}([5.0, 8.0], 11.0, 10.0, 2) == (False, [5.0, 8.0])\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([0.0, 1.0], 10.0, 10.0, 1) == (False, [1.0])\n"
        f"    assert {fn}([], 5.0, 10.0, 1) == (True, [5.0])\n"
    )
    return _mk_spec(
        task_id=f"algo_sliding_rl_{idx}",
        category="cache_state_machine",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so hits at or before now - window expire and admission requires len(active) < limit.",
            f"Repair window expiry and limit check in {fn}.",
        ),
    )


def _algo_ttl_active_entries(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("caches", "leases", "ephemeral", "expiry"),
        ("ttl_map", "lease_scan", "live_keys", "fresh_store"),
        ("active_ttl_keys", "live_lease_names", "unexpired_keys", "fresh_cache_keys"),
    )
    fixed = (
        f"def {fn}(entries: dict[str, float], now: float, ttl: float) -> list[str]:\n"
        '    """Return sorted keys whose age (now - created_at) is strictly less than ttl."""\n'
        "    if ttl <= 0.0:\n"
        '        raise ValueError("ttl must be positive")\n'
        "    live: list[str] = []\n"
        "    for key, created in entries.items():\n"
        "        age = now - created\n"
        "        if 0.0 <= age < ttl:\n"
        "            live.append(key)\n"
        "    return sorted(live)"
    )
    buggy = fixed.replace("if 0.0 <= age < ttl:", "if age <= ttl:")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}({{"b": 5.0, "a": 8.0, "old": 0.0, "fut": 15.0}}, 10.0, 5.0) == ["a"]\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}({{"x": 10.0, "y": 5.1}}, 10.0, 5.0) == ["x", "y"]\n'
        f"    assert {fn}({{}}, 10.0, 5.0) == []\n"
    )
    return _mk_spec(
        task_id=f"algo_ttl_keys_{idx}",
        category="cache_state_machine",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so entries with age >= ttl or negative age (future timestamps) are excluded.",
            f"Repair age bounds in {fn} to require 0.0 <= age < ttl.",
        ),
    )


def _algo_retry_budget_spend(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("resilience", "retries", "faults", "jobs"),
        ("retry_bgt", "budget_sim", "attempt_cap", "retry_track"),
        (
            "simulate_retry_budget",
            "consume_retry_pool",
            "track_retry_allowance",
            "run_retry_budget",
        ),
    )
    fixed = (
        f"def {fn}(outcomes: list[bool], budget: int) -> tuple[int, int]:\n"
        '    """Process ok/fail outcomes spending 1 retry per fail until budget exhausted; return (processed, remaining)."""\n'
        "    if budget < 0:\n"
        '        raise ValueError("budget must be non-negative")\n'
        "    rem = budget\n"
        "    done = 0\n"
        "    for ok in outcomes:\n"
        "        if ok:\n"
        "            done += 1\n"
        "        elif rem > 0:\n"
        "            rem -= 1\n"
        "            done += 1\n"
        "        else:\n"
        "            break\n"
        "    return (done, rem)"
    )
    buggy = fixed.replace(
        "elif rem > 0:\n            rem -= 1\n            done += 1",
        "elif rem >= 0:\n            rem -= 1\n            done += 1",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([True, False, False, False, True], 2) == (3, 0)\n"
        f"    assert {fn}([True, True], 0) == (2, 0)\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([False, True], 0) == (0, 0)\n"
        f"    assert {fn}([False, True, False], 3) == (3, 1)\n"
    )
    return _mk_spec(
        task_id=f"algo_retry_budget_{idx}",
        category="cache_state_machine",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so failures halt immediately when remaining budget is 0 instead of going negative.",
            f"Repair retry budget guard in {fn} to require rem > 0.",
        ),
    )


def _algo_breaker_transition(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("resilience", "circuits", "health", "guards"),
        ("breaker_fsm", "circuit_sm", "trip_fsm", "fault_fsm"),
        (
            "step_circuit_breaker",
            "advance_breaker_fsm",
            "circuit_state_after",
            "eval_breaker_log",
        ),
    )
    fixed = (
        f"def {fn}(events: list[bool], fail_limit: int) -> str:\n"
        '    """Run closed/open/half_open circuit breaker over ok/fail events."""\n'
        "    if fail_limit <= 0:\n"
        '        raise ValueError("fail_limit must be positive")\n'
        '    state = "closed"\n'
        "    consec_fails = 0\n"
        "    for ok in events:\n"
        '        if state == "closed":\n'
        "            if ok:\n"
        "                consec_fails = 0\n"
        "            else:\n"
        "                consec_fails += 1\n"
        "                if consec_fails >= fail_limit:\n"
        '                    state = "open"\n'
        '        elif state == "open":\n'
        "            if ok:\n"
        '                state = "half_open"\n'
        "        else:\n"
        "            if ok:\n"
        '                state = "closed"\n'
        "                consec_fails = 0\n"
        "            else:\n"
        '                state = "open"\n'
        "    return state"
    )
    buggy = fixed.replace(
        '                consec_fails = 0\n            else:\n                state = "open"',
        '            else:\n                state = "open"',
    ).replace("if consec_fails >= fail_limit:", "if consec_fails > fail_limit:")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}([False, False], 2) == "open"\n'
        f'    assert {fn}([False, False, True], 2) == "half_open"\n'
        f'    assert {fn}([False, False, True, True, False], 2) == "closed"\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}([False, False, True, False], 2) == "open"\n'
        f'    assert {fn}([], 2) == "closed"\n'
    )
    return _mk_spec(
        task_id=f"algo_breaker_fsm_{idx}",
        category="cache_state_machine",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so reaching fail_limit opens the breaker and closing resets consec_fails to 0.",
            f"Repair circuit-breaker threshold and reset logic in {fn}.",
        ),
    )


def _algo_quorum_verdict(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("consensus", "voting", "quorum", "ballots"),
        ("tally_q", "vote_check", "quorum_pick", "ballot_win"),
        (
            "resolve_quorum_winner",
            "quorum_choice",
            "weighted_quorum",
            "tally_weighted_votes",
        ),
    )
    fixed = (
        f"def {fn}(ballots: list[tuple[str, int]], quorum: int) -> str | None:\n"
        '    """Return highest-weight option meeting quorum (lexicographically smallest on tie), else None."""\n'
        "    if quorum <= 0:\n"
        '        raise ValueError("quorum must be positive")\n'
        "    totals: dict[str, int] = {}\n"
        "    for choice, weight in ballots:\n"
        "        if weight <= 0:\n"
        "            continue\n"
        "        totals[choice] = totals.get(choice, 0) + weight\n"
        "    eligible = [(w, k) for k, w in totals.items() if w >= quorum]\n"
        "    if not eligible:\n"
        "        return None\n"
        "    eligible.sort(key=lambda pair: (-pair[0], pair[1]))\n"
        "    return eligible[0][1]"
    )
    buggy = fixed.replace("if w >= quorum", "if w > quorum").replace(
        "(-pair[0], pair[1])", "(pair[0], pair[1])"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}([("b", 3), ("a", 2), ("a", 1)], 3) == "a"\n'
        f'    assert {fn}([("x", 4), ("y", 6)], 4) == "y"\n'
        f'    assert {fn}([("x", 2)], 3) is None\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}([("z", 5), ("a", -10)], 5) == "z"\n'
        f"    assert {fn}([], 1) is None\n"
    )
    return _mk_spec(
        task_id=f"algo_quorum_{idx}",
        category="cache_state_machine",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so options meeting >= quorum are ranked by highest weight then alphabetical tie-break.",
            f"Repair quorum threshold and sorting in {fn}.",
        ),
    )


# ===========================================================================
# Category 7: Multi-Function & Class-Method Patches (5 Archetypes)
# ===========================================================================


def _algo_counter_class_method(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("collectors", "trackers", "meters", "probes"),
        ("stat_box", "meter_obj", "acc_box", "sample_box"),
        ("SampleBox", "MeterAcc", "StatHolder", "ProbeBox"),
    )
    fixed = (
        f"class {fn}:\n"
        '    """Track count, running sum, and peak value of non-negative samples."""\n'
        "    def __init__(self) -> None:\n"
        "        self.count = 0\n"
        "        self.total = 0.0\n"
        "        self.peak = 0.0\n\n"
        "    def record(self, value: float) -> float:\n"
        "        if value < 0.0:\n"
        '            raise ValueError("value must be non-negative")\n'
        "        self.count += 1\n"
        "        self.total += value\n"
        "        if value > self.peak:\n"
        "            self.peak = value\n"
        "        return round(self.total / self.count, 3)"
    )
    buggy = fixed.replace(
        "if value > self.peak:\n            self.peak = value",
        "if value < self.peak:\n            self.peak = value",
    ).replace("self.total / self.count", "self.total / (self.count + 1)")
    vis_t = (
        f"def test_{fn.lower()}_basic() -> None:\n"
        f"    box = {fn}()\n"
        "    assert box.record(10.0) == 10.0\n"
        "    assert box.record(20.0) == 15.0\n"
        "    assert box.peak == 20.0\n"
    )
    hid_t = (
        f"def test_{fn.lower()}_hidden() -> None:\n"
        f"    box = {fn}()\n"
        "    assert box.record(5.0) == 5.0\n"
        "    assert box.record(2.0) == 3.5\n"
        "    assert box.peak == 5.0\n"
    )
    return _mk_spec(
        task_id=f"algo_class_counter_{idx}",
        category="multifunc_class",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so record tracks maximum peak and returns exact running mean.",
            f"Repair peak update and mean denominator in {fn}.record.",
        ),
    )


def _algo_ledger_class_method(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("vaults", "escrow", "wallets", "accounts"),
        ("vault_obj", "reserve_acct", "credit_box", "fund_acct"),
        ("ReserveVault", "EscrowWallet", "CreditAccount", "FundLedger"),
    )
    fixed = (
        f"class {fn}:\n"
        '    """Account enforcing a minimum reserve floor on debits."""\n'
        "    def __init__(self, balance: float, min_reserve: float) -> None:\n"
        "        self.balance = float(balance)\n"
        "        self.min_reserve = float(min_reserve)\n"
        "        self.history: list[float] = []\n\n"
        "    def debit(self, amount: float) -> float:\n"
        "        if amount <= 0.0:\n"
        '            raise ValueError("amount must be positive")\n'
        "        if self.balance - amount < self.min_reserve:\n"
        '            raise ValueError("insufficient funds above reserve")\n'
        "        self.balance = round(self.balance - amount, 2)\n"
        "        self.history.append(-round(amount, 2))\n"
        "        return self.balance"
    )
    buggy = fixed.replace(
        "if self.balance - amount < self.min_reserve:",
        "if self.balance - amount <= self.min_reserve:",
    ).replace("self.balance - amount, 2", "self.balance + amount, 2")
    vis_t = (
        f"def test_{fn.lower()}_basic() -> None:\n"
        f"    v = {fn}(100.0, 20.0)\n"
        "    assert v.debit(80.0) == 20.0\n"
        "    assert v.history == [-80.0]\n"
    )
    hid_t = (
        f"def test_{fn.lower()}_hidden() -> None:\n"
        f"    v = {fn}(50.0, 10.0)\n"
        "    assert v.debit(15.0) == 35.0\n"
        "    try:\n"
        "        v.debit(30.0)\n"
        '        raise AssertionError("expected ValueError")\n'
        "    except ValueError:\n"
        "        pass\n"
    )
    return _mk_spec(
        task_id=f"algo_class_ledger_{idx}",
        category="multifunc_class",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so debit subtracts amount and allows landing exactly on min_reserve.",
            f"Repair debit balance update and reserve check in {fn}.",
        ),
    )


def _algo_helper_coupled_score(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("scoring", "grading", "evalops", "rankers"),
        ("bonus_eval", "tier_score", "grade_mix", "score_card"),
        (
            "compute_composite_score",
            "final_grade_points",
            "weighted_bonus_score",
            "total_eval_score",
        ),
    )
    bonus = rng.choice([5.0, 10.0, 12.0])
    helper = (
        f"BASE_BONUS: float = {bonus}\n\n"
        "def _weight_factor(tier: str) -> float:\n"
        '    return {"gold": 1.5, "silver": 1.2, "bronze": 1.0}.get(tier, 1.0)\n'
    )
    fixed = (
        f"def {fn}(raw_points: float, tier: str, penalty: float = 0.0) -> float:\n"
        '    """Scale raw_points by _weight_factor(tier), add BASE_BONUS, and deduct penalty."""\n'
        "    if raw_points < 0.0 or penalty < 0.0:\n"
        '        raise ValueError("raw_points and penalty must be non-negative")\n'
        "    scaled = raw_points * _weight_factor(tier) + BASE_BONUS - penalty\n"
        "    return round(max(0.0, scaled), 2)"
    )
    buggy = fixed.replace("+ BASE_BONUS - penalty", "- BASE_BONUS + penalty")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}(20.0, "gold", 3.0) == {round(20.0 * 1.5 + bonus - 3.0, 2)}\n'
        f'    assert {fn}(10.0, "bronze", 50.0) == 0.0\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}(10.0, "silver", 0.0) == {round(10.0 * 1.2 + bonus, 2)}\n'
    )
    return _mk_spec(
        task_id=f"algo_helper_score_{idx}",
        category="multifunc_class",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source=helper,
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so BASE_BONUS is added and penalty is subtracted.",
            f"Repair the bonus and penalty signs in {fn}.",
        ),
    )


def _algo_helper_coupled_retry(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("netops", "dispatch", "clients", "transport"),
        ("wait_plan", "delay_calc", "pace_sched", "retry_pace"),
        (
            "planned_wait_ms",
            "compute_retry_wait",
            "next_pause_ms",
            "scheduled_delay_ms",
        ),
    )
    step = rng.choice([25, 50, 75])
    helper = (
        f"JITTER_STEP: int = {step}\n\n"
        "def _clamp_wait(ms: int, cap_ms: int) -> int:\n"
        "    return cap_ms if ms > cap_ms else ms\n"
    )
    fixed = (
        f"def {fn}(base_ms: int, attempt: int, cap_ms: int) -> int:\n"
        '    """Compute base_ms * (attempt + 1) + attempt * JITTER_STEP clamped to cap_ms."""\n'
        "    if base_ms <= 0 or attempt < 0 or cap_ms <= 0:\n"
        '        raise ValueError("invalid retry wait inputs")\n'
        "    raw = base_ms * (attempt + 1) + attempt * JITTER_STEP\n"
        "    return _clamp_wait(raw, cap_ms)"
    )
    buggy = fixed.replace(
        "base_ms * (attempt + 1) + attempt * JITTER_STEP",
        "base_ms * attempt + attempt * JITTER_STEP",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(100, 0, 1000) == 100\n"
        f"    assert {fn}(100, 2, 1000) == {300 + 2 * step}\n"
        f"    assert {fn}(500, 3, 1000) == 1000\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(50, 1, 500) == {100 + step}\n"
    )
    return _mk_spec(
        task_id=f"algo_helper_retry_{idx}",
        category="multifunc_class",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source=helper,
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so attempt 0 waits base_ms using (attempt + 1).",
            f"Repair the off-by-one attempt multiplier in {fn}.",
        ),
    )


def _algo_multi_guard_validator(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("guards", "validators", "contracts", "checks"),
        ("port_check", "slot_guard", "bound_parse", "id_guard"),
        (
            "validate_port_span",
            "check_channel_pair",
            "parse_slot_range",
            "verify_port_window",
        ),
    )
    fixed = (
        f"def {fn}(start_port: int, count: int) -> tuple[int, int]:\n"
        '    """Validate integer port range [start_port, start_port + count - 1] inside 1..65535."""\n'
        "    if isinstance(start_port, bool) or not isinstance(start_port, int):\n"
        '        raise TypeError("start_port must be an int")\n'
        "    if isinstance(count, bool) or not isinstance(count, int):\n"
        '        raise TypeError("count must be an int")\n'
        "    if start_port < 1 or count < 1:\n"
        '        raise ValueError("start_port and count must be >= 1")\n'
        "    end_port = start_port + count - 1\n"
        "    if end_port > 65535:\n"
        '        raise ValueError("port span exceeds 65535")\n'
        "    return (start_port, end_port)"
    )
    buggy = fixed.replace(
        "end_port = start_port + count - 1", "end_port = start_port + count"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(8000, 4) == (8000, 8003)\n"
        f"    assert {fn}(65535, 1) == (65535, 65535)\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        "    try:\n"
        f"        {fn}(True, 2)\n"
        '        raise AssertionError("expected TypeError")\n'
        "    except TypeError:\n"
        "        pass\n"
        "    try:\n"
        f"        {fn}(65535, 2)\n"
        '        raise AssertionError("expected ValueError")\n'
        "    except ValueError:\n"
        "        pass\n"
    )
    return _mk_spec(
        task_id=f"algo_multi_guard_{idx}",
        category="multifunc_class",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so end_port is inclusive (start_port + count - 1).",
            f"Repair the off-by-one inclusive end_port computation in {fn}.",
        ),
    )


# ---------------------------------------------------------------------------
# Extra 6 Diverse Algorithmic Archetypes (bringing 26 + 46 = 72 total archetypes!)
# ---------------------------------------------------------------------------


def _algo_chunked_grouping(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("seqlib", "batching", "paging", "chunks"),
        ("chunker", "batch_cut", "pack_rows", "slice_grp"),
        (
            "chunk_exact_or_tail",
            "split_batches",
            "partition_chunks",
            "group_fixed_size",
        ),
    )
    fixed = (
        f"def {fn}(items: list[int], size: int, drop_tail: bool = False) -> list[list[int]]:\n"
        '    """Split items into batches of length size, optionally dropping partial final batch."""\n'
        "    if size <= 0:\n"
        '        raise ValueError("size must be positive")\n'
        "    out: list[list[int]] = []\n"
        "    for pos in range(0, len(items), size):\n"
        "        chunk = items[pos : pos + size]\n"
        "        if drop_tail and len(chunk) < size:\n"
        "            break\n"
        "        out.append(chunk)\n"
        "    return out"
    )
    buggy = fixed.replace(
        "if drop_tail and len(chunk) < size:", "if drop_tail and len(chunk) <= size:"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1, 2, 3, 4, 5], 2, False) == [[1, 2], [3, 4], [5]]\n"
        f"    assert {fn}([1, 2, 3, 4, 5], 2, True) == [[1, 2], [3, 4]]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([1, 2, 3, 4], 2, True) == [[1, 2], [3, 4]]\n"
        f"    assert {fn}([], 3, True) == []\n"
    )
    return _mk_spec(
        task_id=f"algo_chunked_grp_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so drop_tail drops only partial chunks strictly shorter than size.",
            f"Repair the drop_tail length check in {fn}.",
        ),
    )


def _algo_dedup_by_key(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("seqlib", "records", "cleaners", "dedup"),
        ("key_dedup", "uniq_rows", "row_filter", "first_seen"),
        (
            "dedup_keep_last",
            "unique_by_field_last",
            "keep_latest_by_key",
            "collapse_by_key",
        ),
    )
    fixed = (
        f"def {fn}(rows: list[tuple[str, int]]) -> list[tuple[str, int]]:\n"
        '    """Deduplicate (key, val) rows keeping the LAST value per key in last-seen order."""\n'
        "    last_idx: dict[str, int] = {}\n"
        "    for pos, (k, _v) in enumerate(rows):\n"
        "        last_idx[k] = pos\n"
        "    return [rows[pos] for pos in range(len(rows)) if last_idx[rows[pos][0]] == pos]"
    )
    buggy = fixed.replace(
        "last_idx[k] = pos", "if k not in last_idx:\n            last_idx[k] = pos"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}([("a", 1), ("b", 2), ("a", 3)]) == [("b", 2), ("a", 3)]\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f'    assert {fn}([("x", 1), ("x", 2), ("x", 9)]) == [("x", 9)]\n'
        f"    assert {fn}([]) == []\n"
    )
    return _mk_spec(
        task_id=f"algo_dedup_last_{idx}",
        category="stateful_sequence",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so last_idx always updates to the latest index for each key.",
            f"Repair {fn} to retain the last occurrence of each duplicate key.",
        ),
    )


def _algo_zscore_outliers(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("anomalies", "outliers", "statskit", "detectors"),
        ("z_detect", "sigma_flag", "dev_check", "outlier_idx"),
        (
            "flag_mean_dev_outliers",
            "find_deviation_spikes",
            "detect_mad_spikes",
            "spike_positions",
        ),
    )
    fixed = (
        f"def {fn}(vals: list[float], max_dev: float) -> list[int]:\n"
        '    """Return indices where |v - mean(vals)| > max_dev."""\n'
        "    if max_dev < 0.0:\n"
        '        raise ValueError("max_dev must be non-negative")\n'
        "    if not vals:\n"
        "        return []\n"
        "    avg = sum(vals) / len(vals)\n"
        "    return [pos for pos, v in enumerate(vals) if abs(v - avg) > max_dev]"
    )
    buggy = fixed.replace("abs(v - avg) > max_dev", "(v - avg) > max_dev")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([10.0, 10.0, 10.0, 2.0, 18.0], 5.0) == [3, 4]\n"
        f"    assert {fn}([4.0, 5.0, 6.0], 2.0) == []\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([], 1.0) == []\n"
        f"    assert {fn}([0.0, 10.0, 10.0, 10.0], 5.0) == [0]\n"
    )
    return _mk_spec(
        task_id=f"algo_z_outliers_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so both negative and positive deviations exceeding max_dev are flagged via abs().",
            f"Repair signed deviation check in {fn}.",
        ),
    )


def _algo_calendar_rollup(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("rollups", "reporting", "buckets", "periods"),
        ("month_sum", "ym_rollup", "period_agg", "date_sum"),
        (
            "rollup_by_month",
            "sum_by_year_month",
            "aggregate_ym_totals",
            "monthly_totals",
        ),
    )
    fixed = (
        f"def {fn}(entries: list[tuple[str, float]]) -> dict[str, float]:\n"
        '    """Aggregate (YYYY-MM-DD, amount) entries into rounded YYYY-MM totals."""\n'
        "    totals: dict[str, float] = {}\n"
        "    for date_str, amt in entries:\n"
        '        parts = date_str.strip().split("-")\n'
        "        if len(parts) != 3 or len(parts[0]) != 4 or len(parts[1]) != 2:\n"
        '            raise ValueError("date must be YYYY-MM-DD")\n'
        '        ym = f"{parts[0]}-{parts[1]}"\n'
        "        totals[ym] = round(totals.get(ym, 0.0) + amt, 2)\n"
        "    return dict(sorted(totals.items()))"
    )
    buggy = fixed.replace('ym = f"{parts[0]}-{parts[1]}"', "ym = parts[0]")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f'    assert {fn}([("2026-01-05", 10.5), ("2026-01-20", 4.5), ("2026-02-01", 7.0)]) == {{"2026-01": 15.0, "2026-02": 7.0}}\n'
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([]) == {{}}\n"
        f'    assert {fn}([("2025-12-31", 1.25), ("2026-01-01", 2.75)]) == {{"2025-12": 1.25, "2026-01": 2.75}}\n'
    )
    return _mk_spec(
        task_id=f"algo_cal_rollup_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so totals group by YYYY-MM instead of only year.",
            f"Repair the month bucket key in {fn}.",
        ),
    )


def _algo_neighbor_diff_ratios(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("trends", "rates", "deltas", "series"),
        ("pct_steps", "step_growth", "rel_delta", "change_pct"),
        (
            "step_pct_changes",
            "relative_step_deltas",
            "period_growth_pct",
            "adjacent_pct_delta",
        ),
    )
    fixed = (
        f"def {fn}(vals: list[float]) -> list[float]:\n"
        '    """Compute step-over-step percentage changes; return 0.0 when prior value is 0."""\n'
        "    if len(vals) < 2:\n"
        "        return []\n"
        "    out: list[float] = []\n"
        "    for pos in range(1, len(vals)):\n"
        "        prev = vals[pos - 1]\n"
        "        if prev == 0.0:\n"
        "            out.append(0.0)\n"
        "        else:\n"
        "            out.append(round(((vals[pos] - prev) / prev) * 100.0, 2))\n"
        "    return out"
    )
    buggy = fixed.replace("(vals[pos] - prev) / prev", "(vals[pos] - prev) / vals[pos]")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([100.0, 125.0, 100.0]) == [25.0, -20.0]\n"
        f"    assert {fn}([0.0, 50.0]) == [0.0]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([10.0]) == []\n"
        f"    assert {fn}([50.0, 0.0]) == [-100.0]\n"
    )
    return _mk_spec(
        task_id=f"algo_step_pct_{idx}",
        category="numeric_formula",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so percentage delta divides by prev rather than vals[pos].",
            f"Repair the denominator in {fn}.",
        ),
    )


def _algo_pair_sum_indices(rng: random.Random, idx: int) -> Any:
    d, m, fn = _pick_tuple(
        rng,
        idx,
        ("searchkit", "pairs", "matching", "combiners"),
        ("pair_seek", "target_pair", "two_match", "sum_match"),
        ("find_target_pair", "first_pair_sum", "match_sum_indices", "pair_for_sum"),
    )
    fixed = (
        f"def {fn}(nums: list[int], target: int) -> tuple[int, int] | None:\n"
        '    """Return (pos, j) with pos < j and nums[pos] + nums[j] == target, else None."""\n'
        "    seen: dict[int, int] = {}\n"
        "    for j, val in enumerate(nums):\n"
        "        need = target - val\n"
        "        if need in seen:\n"
        "            return (seen[need], j)\n"
        "        if val not in seen:\n"
        "            seen[val] = j\n"
        "    return None"
    )
    buggy = fixed.replace(
        "        if need in seen:\n            return (seen[need], j)\n        if val not in seen:\n            seen[val] = j",
        "        seen[val] = j\n        if need in seen:\n            return (seen[need], j)",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([3, 2, 4], 6) == (1, 2)\n"
        f"    assert {fn}([3, 3], 6) == (0, 1)\n"
        f"    assert {fn}([1, 2], 9) is None\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([5, 1, 5], 10) == (0, 2)\n"
        f"    assert {fn}([], 4) is None\n"
    )
    return _mk_spec(
        task_id=f"algo_pair_sum_{idx}",
        category="mapping_graph",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so an element cannot pair with itself before recording seen[val].",
            f"Repair lookup-before-insert ordering in {fn}.",
        ),
    )


_AlgoBuilder = Callable[[random.Random, int], Any]

ALGORITHMIC_ARCHETYPE_BUILDERS: tuple[tuple[str, _AlgoBuilder, int], ...] = (
    # Category 1: Stateful loop & sequence (10 archetypes)
    ("algo_monotone_run", _algo_monotone_run_len, 5),
    ("algo_streak_spans", _algo_streak_spans, 5),
    ("algo_sign_changes", _algo_sign_changes, 5),
    ("algo_gap_spans", _algo_gap_spans, 5),
    ("algo_alt_parity", _algo_alternating_parity, 5),
    ("algo_valley_indices", _algo_valley_indices, 5),
    ("algo_two_ptr_partition", _algo_two_ptr_partition, 5),
    ("algo_bounded_subarray", _algo_longest_bounded_subarray, 5),
    ("algo_chunked_grouping", _algo_chunked_grouping, 5),
    ("algo_dedup_keep_last", _algo_dedup_by_key, 5),
    # Category 2: Stack, queue & parser (7 archetypes)
    ("algo_paren_depth", _algo_delimiter_max_depth, 5),
    ("algo_rpn_eval", _algo_rpn_eval, 5),
    ("algo_posix_simplify", _algo_posix_simplify_path, 5),
    ("algo_undo_log_replay", _algo_undo_log_replay, 5),
    ("algo_ring_buffer_fifo", _algo_ring_buffer_tail, 5),
    ("algo_kv_pair_parse", _algo_kv_pair_parse, 5),
    ("algo_escaped_split", _algo_escaped_split, 5),
    # Category 3: Interval, schedule & timeline (6 archetypes)
    ("algo_non_overlap_slots", _algo_non_overlapping_count, 5),
    ("algo_interval_clip", _algo_interval_clip, 5),
    ("algo_schedule_gaps", _algo_schedule_gaps, 5),
    ("algo_sweep_max_overlap", _algo_sweep_max_overlap, 5),
    ("algo_earliest_free_slot", _algo_earliest_free_slot, 5),
    ("algo_stepped_rate", _algo_stepped_schedule_rate, 5),
    # Category 4: Mapping, graph & grouping (8 archetypes)
    ("algo_inverted_index", _algo_inverted_index, 5),
    ("algo_freq_tier_bucket", _algo_freq_tier_bucket, 5),
    ("algo_dict_delta_diff", _algo_dict_delta_diff, 5),
    ("algo_dep_chain_resolve", _algo_dep_chain_resolve, 5),
    ("algo_priority_merge", _algo_priority_merge_dicts, 5),
    ("algo_sparse_vec_dot", _algo_sparse_vec_dot, 5),
    ("algo_histogram_bins", _algo_histogram_bins, 5),
    ("algo_pair_sum_indices", _algo_pair_sum_indices, 5),
    # Category 5: Numeric, financial & scientific multi-term formulas (10 archetypes)
    ("algo_progressive_tax", _algo_progressive_tax_tiers, 5),
    ("algo_weighted_alloc", _algo_weighted_allocation, 5),
    ("algo_decay_floor", _algo_decay_with_floor, 5),
    ("algo_deadband_latch", _algo_deadband_latch, 5),
    ("algo_ema_series", _algo_ema_series, 5),
    ("algo_minmax_scale", _algo_minmax_scale_series, 5),
    ("algo_rolling_checksum", _algo_rolling_checksum, 5),
    ("algo_zscore_outliers", _algo_zscore_outliers, 5),
    ("algo_calendar_rollup", _algo_calendar_rollup, 5),
    ("algo_neighbor_pct_delta", _algo_neighbor_diff_ratios, 5),
    # Category 6: Cache, rate-limiter & state-machine (6 archetypes)
    ("algo_token_bucket", _algo_token_bucket_step, 5),
    ("algo_sliding_window_rl", _algo_sliding_window_allow, 5),
    ("algo_ttl_active_keys", _algo_ttl_active_entries, 5),
    ("algo_retry_budget", _algo_retry_budget_spend, 5),
    ("algo_breaker_fsm", _algo_breaker_transition, 5),
    ("algo_quorum_verdict", _algo_quorum_verdict, 5),
    # Category 7: Multi-function & class-method patches (5 archetypes)
    ("algo_class_counter", _algo_counter_class_method, 5),
    ("algo_class_ledger", _algo_ledger_class_method, 5),
    ("algo_helper_score", _algo_helper_coupled_score, 5),
    ("algo_helper_retry", _algo_helper_coupled_retry, 5),
    ("algo_multi_guard", _algo_multi_guard_validator, 5),
)

__all__ = [
    "ALGORITHMIC_ARCHETYPE_BUILDERS",
    "generate_ast_mutants",
    "verify_body_with_assertion_delta",
]
