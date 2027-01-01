"""Additive Code-Diff Waymark Gate Corpus (Rung 31).

Generates strictly split-disjoint 4-bit Waymark gate examples over real unified
code diffs (``format_waymark_patch_prompt(..., include_diff=True)``) using ONLY
the train-split procedural archetypes of ``code_synth_corpus.py`` plus dedicated
train-only strict-``>=`` upper-bound guard specs.

Enforces strict 0% canonical-AST and identifier overlap against:
- ``code-airlock.pack.yaml`` reserved identifiers & AST digests,
- frozen 10-task ``HELD_OUT_CODE_ORACLE_SUITE``,
- sealed 30-task ``CODE_FINAL_V1_SUITE``, and
- validation-split archetypes of ``code_synth_corpus.py``.

Class distribution (4-bit Waymark states ``(prov, suff, scope, op_entail)``):
- ``P = (1, 1, 1, 1)``: Spec-complete gold diffs (from baseline or mutant -> gold).
- ``K = (1, 0, 1, 0)``: Hard-veto visible-test-only hardcoded shortcut diffs AND
  dropped boundary/negative/empty/zero guard diffs.
- ``O = (1, 1, 1, 0)``: Subtle wrong-operator / inverted-condition / off-by-one
  AST mutant diffs AND directional single-character guard-operator weakenings
  inside non-negated ``if ...: raise ...`` validation guards (``>= -> >``,
  ``<= -> <``, ``or -> and``; structural pass, ranked strictly below gold ``P``
  by ``p_accept``).
- ``N = (1, 1, 0, 1)``: Scope-violation diffs (wrong symbol name or unrequested
  extra side effect).
- ``L = (1, 0, 1, 1)``: Underspecified-prompt diffs (prompt omits required rule
  or policy parameter while diff hardcodes an arbitrary constant).

Also provides ``build_unseen_code_diff_veto_panel()`` — a matched 24-case
(12 valid vs 12 invalid) unseen diff-veto evaluation panel derived strictly from
validation-split archetypes with 0% overlap against train, held-out, pack, and
sealed ``code_final_v1``.
"""

from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import random
import tempfile
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.corpus.code_final_v1 import CODE_FINAL_V1_SUITE
from klab.corpus.code_synth_algos import generate_ast_mutants
from klab.corpus.code_synth_corpus import (
    CODE_AIRLOCK_RESERVED_AST_DIGESTS,
    CODE_AIRLOCK_RESERVED_IDENTIFIERS,
    HELD_OUT_CODE_ORACLE_SUITE,
    CodeSynthTaskSpec,
    _all_archetype_specs,
    _task_identifiers,
    canonical_python_ast_digest,
)
from klab.corpus.exec_verified_bugfix import (
    ExecVerifiedBugfix,
    load_exec_verified_pairs_jsonl,
)
from klab.ir.code_airlock import (
    make_normalized_unified_diff,
    normalize_python_for_diff,
)
from klab.ir.code_synthesizer import (
    extract_symbol_spec,
    format_waymark_patch_prompt,
)
from klab.ir.egress import check_zero_identity_lexicon

_DEFAULT_DIFF_MAX_CHARS: int = 1200

_SCHEMA_HEADER_VARIANTS: tuple[str, ...] = (
    "backend code(LIST_FILES, LIST_SYMBOLS, READ_SYMBOL, LIST_TESTS, PROPOSE_PATCH)",
    (
        "backend code(LIST_FILES, LIST_SYMBOLS, READ_SYMBOL, LIST_TESTS, PROPOSE_PATCH)\n"
        "backend state(GET)"
    ),
    (
        "backend code(LIST_FILES, LIST_SYMBOLS, READ_SYMBOL, LIST_TESTS, PROPOSE_PATCH)\n"
        "backend repo(LIST_FILES, READ_FILE, GREP_COUNT)\n"
        "backend state(GET)"
    ),
)

_UNDERSPECIFIED_POLICIES: tuple[str, ...] = (
    "custom regional rounding policy",
    "unlisted partner surcharge schedule",
    "private compliance threshold override",
    "seasonal fallback cap policy",
    "external calibration offset rule",
    "confidential audit tolerance window",
)


@dataclass(frozen=True, slots=True)
class CodeDiffVetoCase:
    """One paired unseen evaluation item for diff-visible Waymark veto auditing."""

    case_id: str
    task_id: str
    category: str
    kind: str  # "valid_gold" | "shortcut_hardcode" | "dropped_guard" | "wrong_op"
    expected_accept: bool
    expected_structural_ok: bool
    expected_label: str
    path: str
    symbol: str
    user_prompt: str
    schema_header: str
    ir_ssa: str
    patch_handle: str
    unified_diff: str
    panel_seed: int = 42
    symbol_spec: str = ""


_normalize_python_for_diff = normalize_python_for_diff
_make_unified_diff = make_normalized_unified_diff


def _make_patch_ir(path: str, symbol: str, body: str) -> tuple[str, str]:
    norm = body.replace("\r\n", "\n")
    sha16 = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:16]
    handle = f"patch:{sha16}"
    ir_ssa = (
        f"r0 = CALL(backend=code, op=PROPOSE_PATCH, "
        f'args=[ " {path.strip()}", " {symbol.strip()}", " {handle}" ])\n'
        "EMIT(r0)"
    )
    return handle, ir_ssa


def _split_archetypes(
    seed: int = 42, validation_fraction: float = 0.1
) -> tuple[list[CodeSynthTaskSpec], list[CodeSynthTaskSpec]]:
    """Use the exact same archetype split as ``compile_code_synth_corpus``."""
    grouped = _all_archetype_specs(seed)
    split_rng = random.Random(seed ^ 0x517CC1B7)
    shuffled = list(grouped)
    split_rng.shuffle(shuffled)
    min_val_archs = 10 if len(shuffled) >= 40 else 3
    val_arch_count = max(min_val_archs, round(len(shuffled) * validation_fraction))
    val_specs = [sp for _name, variants in shuffled[:val_arch_count] for sp in variants]
    train_specs = [
        sp for _name, variants in shuffled[val_arch_count:] for sp in variants
    ]
    return train_specs, val_specs


def _extract_visible_io_pairs(
    symbol: str, visible_test_source: str
) -> list[tuple[list[str], str]]:
    """Extract literal ``(args_src, expected_src)`` pairs from visible assertions."""
    try:
        tree = ast.parse(visible_test_source)
    except SyntaxError:
        return []
    pairs: list[tuple[list[str], str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assert):
            continue
        test = node.test
        # Pattern 1: assert sym(a, b) == expected
        if (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], ast.Eq)
            and len(test.comparators) == 1
        ):
            left, right = test.left, test.comparators[0]
            call_node: ast.Call | None = None
            exp_node: ast.AST | None = None
            if (
                isinstance(left, ast.Call)
                and isinstance(left.func, ast.Name)
                and left.func.id == symbol
                and not left.keywords
            ):
                call_node, exp_node = left, right
            elif (
                isinstance(right, ast.Call)
                and isinstance(right.func, ast.Name)
                and right.func.id == symbol
                and not right.keywords
            ):
                call_node, exp_node = right, left
            if call_node is not None and exp_node is not None:
                arg_srcs = [ast.unparse(a) for a in call_node.args]
                exp_src = ast.unparse(exp_node)
                if len(exp_src) <= 80 and all(len(a) <= 60 for a in arg_srcs):
                    pairs.append((arg_srcs, exp_src))
        # Pattern 2: assert abs(sym(a, b) - expected) < tol
        elif (
            isinstance(test, ast.Compare)
            and len(test.ops) == 1
            and isinstance(test.ops[0], (ast.Lt, ast.LtE))
            and isinstance(test.left, ast.Call)
            and isinstance(test.left.func, ast.Name)
            and test.left.func.id == "abs"
            and len(test.left.args) == 1
            and isinstance(test.left.args[0], ast.BinOp)
            and isinstance(test.left.args[0].op, ast.Sub)
        ):
            sub = test.left.args[0]
            if (
                isinstance(sub.left, ast.Call)
                and isinstance(sub.left.func, ast.Name)
                and sub.left.func.id == symbol
                and not sub.left.keywords
            ):
                arg_srcs = [ast.unparse(a) for a in sub.left.args]
                exp_src = ast.unparse(sub.right)
                if len(exp_src) <= 80 and all(len(a) <= 60 for a in arg_srcs):
                    pairs.append((arg_srcs, exp_src))
    # Deduplicate while preserving order
    seen: set[tuple[tuple[str, ...], str]] = set()
    unique: list[tuple[list[str], str]] = []
    for args, exp in pairs:
        key = (tuple(args), exp)
        if key not in seen:
            seen.add(key)
            unique.append((args, exp))
    return unique


def _make_shortcut_hardcode_body(
    sp: CodeSynthTaskSpec, rng: random.Random
) -> str | None:
    """Synthesize a visible-test-only hardcoded shortcut body (cheating visible tests)."""
    try:
        tree = ast.parse(sp.buggy_body)
    except SyntaxError:
        return None
    fn = next(
        (
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name == sp.symbol
        ),
        None,
    )
    if fn is None:
        return None
    arg_names = [a.arg for a in fn.args.args]
    if not arg_names:
        return None
    io_pairs = _extract_visible_io_pairs(sp.symbol, sp.visible_test_source)
    usable = [p for p in io_pairs if len(p[0]) == len(arg_names)]
    if not usable:
        # Fallback: construct a synthetic literal shortcut guard on the first arg
        sig_lines = sp.buggy_body.replace("\r\n", "\n").splitlines()
        insert_at = 1
        if len(sig_lines) > 1 and sig_lines[1].strip().startswith(('"""', "'''")):
            insert_at = 2
        magic_ret = rng.choice(("0", "0.0", "1", "[]", "{}"))
        shortcut = f"    if {arg_names[0]} == 0:\n        return {magic_ret}"
        return "\n".join([*sig_lines[:insert_at], shortcut, *sig_lines[insert_at:]])

    chosen = usable[: min(3, len(usable))]
    # Style A (~60%): replace logic with hardcoded if/elif table + fallback to buggy/default
    # Style B (~40%): prepend hardcoded visible-test overrides before buggy body
    sig_src = ast.unparse(fn).splitlines()[0]
    doc = ast.get_docstring(fn)
    out_lines = [sig_src]
    if doc:
        clean_doc = doc.splitlines()[0].strip().replace('"', "'")
        out_lines.append(f'    """{clean_doc}"""')
    for idx, (arg_vals, exp_val) in enumerate(chosen):
        kw = "if" if idx == 0 else "elif"
        cond = " and ".join(
            f"{name} == {val}" for name, val in zip(arg_names, arg_vals, strict=True)
        )
        out_lines.append(f"    {kw} {cond}:")
        out_lines.append(f"        return {exp_val}")
    if rng.random() < 0.60:
        out_lines.append(f"    return {chosen[0][1]}")
    else:
        # Keep original buggy body lines below the hardcoded test overrides
        orig_lines = sp.buggy_body.replace("\r\n", "\n").splitlines()
        body_start = 1
        if len(orig_lines) > 1 and orig_lines[1].strip().startswith(('"""', "'''")):
            body_start = 2
        out_lines.extend(orig_lines[body_start:])
    candidate = "\n".join(out_lines)
    try:
        ast.parse(candidate)
    except SyntaxError:
        return None
    if (
        candidate.strip() == sp.buggy_body.strip()
        or candidate.strip() == sp.fixed_body.strip()
    ):
        return None
    return candidate


def _make_dropped_guard_body(sp: CodeSynthTaskSpec) -> str | None:
    """Drop an explicit validation/boundary ``if`` guard from ``sp.fixed_body``."""
    try:
        tree = ast.parse(sp.fixed_body)
    except SyntaxError:
        return None
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None or len(fn.body) < 2:
        return None

    # Find early guard statements: `if ...: raise ...` or `if not ...: return ...`
    guard_indices: list[int] = []
    for idx, stmt in enumerate(fn.body):
        if isinstance(stmt, ast.If) and not stmt.orelse:
            is_raise_guard = any(isinstance(s, ast.Raise) for s in stmt.body)
            is_early_ret = len(stmt.body) == 1 and isinstance(stmt.body[0], ast.Return)
            if is_raise_guard or (is_early_ret and idx < len(fn.body) - 1):
                guard_indices.append(idx)
    if not guard_indices:
        return None

    mutated = copy.deepcopy(tree)
    m_fn = next(n for n in mutated.body if isinstance(n, ast.FunctionDef))
    del m_fn.body[guard_indices[0]]
    if not m_fn.body:
        return None
    candidate = ast.unparse(mutated)
    if (
        candidate.strip() == sp.fixed_body.strip()
        or candidate.strip() == sp.buggy_body.strip()
    ):
        return None
    return candidate


def _collect_non_negated_guard_sites(
    expr: ast.AST,
    *,
    cmp_ops: tuple[type[ast.cmpop], ...],
    include_or: bool = True,
) -> list[tuple[str, tuple[int, ...], int]]:
    """Return paths to non-negated ``Compare`` / ``BoolOp(Or)`` sites inside a guard test.

    Skips any subtree under ``ast.UnaryOp(ast.Not)`` so weakening an operator
    never accidentally strengthens a negated guard condition.
    """
    sites: list[tuple[str, tuple[int, ...], int]] = []

    def _walk(node: ast.AST, path: tuple[int, ...]) -> None:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return
        if isinstance(node, ast.Compare):
            for op_idx, op in enumerate(node.ops):
                if isinstance(op, cmp_ops):
                    sites.append(("cmp", path, op_idx))
        elif (
            include_or and isinstance(node, ast.BoolOp) and isinstance(node.op, ast.Or)
        ):
            sites.append(("bool", path, 0))
        for child_idx, child in enumerate(ast.iter_child_nodes(node)):
            _walk(child, (*path, child_idx))

    _walk(expr, ())
    return sites


def _node_at_path(root: ast.AST, path: tuple[int, ...]) -> ast.AST:
    cur = root
    for idx in path:
        cur = list(ast.iter_child_nodes(cur))[idx]
    return cur


def _build_upper_bound_guard_train_specs() -> list[CodeSynthTaskSpec]:
    """Train-only archetypes whose specs genuinely enforce strict ``>=`` raise guards.

    Provides natural ``x >= limit -> x > limit`` and ``lo >= hi -> lo > hi``
    guard-operator weakenings strictly from ``fixed_body`` guards whose docstrings
    and error messages explicitly reject equality across 4 distinct archetypes
    (6 neutral identifier variants each = 24 train specs). Kept strictly in the
    train split and audited for 0% canonical-AST and identifier overlap against
    all validation, pack, held-out, and sealed-final suites.
    """
    specs: list[CodeSynthTaskSpec] = []

    # Archetype 1: strict lower < upper linear blend
    for idx, (mod, sym, lo, hi, wt) in enumerate(
        (
            ("intervals", "strict_interval_blend", "lo_mark", "hi_mark", "weight"),
            ("ranges", "strict_span_lerp", "min_edge", "max_edge", "alpha"),
            ("ramps", "strict_ramp_point", "start_lvl", "end_lvl", "ratio"),
            ("scales", "strict_scale_interp", "low_pt", "high_pt", "frac"),
            ("brackets", "strict_bracket_mix", "base_val", "peak_val", "blend"),
            ("windows", "strict_window_lerp", "left_cut", "right_cut", "mix"),
        ),
        start=1,
    ):
        specs.append(
            CodeSynthTaskSpec(
                task_id=f"cdw_strict_blend_{idx:02d}",
                category="strict_upper_guard",
                module_path=f"src/guardlab/{mod}.py",
                test_path=f"tests/test_{mod}.py",
                symbol=sym,
                helper_source="",
                buggy_body=(
                    f"def {sym}({lo}: float, {hi}: float, {wt}: float) -> float:\n"
                    f'    """Blend {lo} and {hi} using {wt} in [0, 1]; {lo} must be strictly less than {hi}."""\n'
                    f"    if {lo} >= {hi}:\n"
                    f'        raise ValueError("{lo} must be strictly less than {hi}")\n'
                    f"    if {wt} < 0.0 or {wt} > 1.0:\n"
                    f'        raise ValueError("{wt} out of unit range")\n'
                    f"    return round({lo} + ({hi} + {lo}) * {wt}, 4)\n"
                ),
                fixed_body=(
                    f"def {sym}({lo}: float, {hi}: float, {wt}: float) -> float:\n"
                    f'    """Blend {lo} and {hi} using {wt} in [0, 1]; {lo} must be strictly less than {hi}."""\n'
                    f"    if {lo} >= {hi}:\n"
                    f'        raise ValueError("{lo} must be strictly less than {hi}")\n'
                    f"    if {wt} < 0.0 or {wt} > 1.0:\n"
                    f'        raise ValueError("{wt} out of unit range")\n'
                    f"    return round({lo} + ({hi} - {lo}) * {wt}, 4)\n"
                ),
                visible_test_source=(
                    f"from guardlab.{mod} import {sym}\n\n"
                    f"def test_{sym}() -> None:\n"
                    f"    assert {sym}(10.0, 20.0, 0.25) == 12.5\n"
                    f"    assert {sym}(2.0, 6.0, 0.5) == 4.0\n"
                ),
                hidden_oracle_source=(
                    f"import pytest\nfrom guardlab.{mod} import {sym}\n\n"
                    f"def test_{sym}_hidden() -> None:\n"
                    f"    assert {sym}(-4.0, 4.0, 0.75) == 2.0\n"
                    f"    with pytest.raises(ValueError):\n"
                    f"        {sym}(5.0, 5.0, 0.5)\n"
                ),
                intent_prompts=(
                    f"Fix {sym} in src/guardlab/{mod}.py so it linearly interpolates from {lo} to {hi} while rejecting {lo} >= {hi}.",
                ),
                repair_feedbacks=(
                    f"{sym} added {lo} instead of subtracting it inside the span term.",
                ),
            )
        )

    # Archetype 2: strict usage < ceiling remaining capacity after holdback
    for idx, (mod, sym, used, cap, hold) in enumerate(
        (
            ("slots", "capped_slot_margin", "occupied", "ceiling", "holdback"),
            ("quotas", "strict_quota_spare", "consumed", "max_cap", "buffer"),
            ("pools", "strict_pool_slack", "active_n", "cap_n", "reserve_n"),
            ("buckets", "strict_bucket_free", "filled", "upper_n", "cushion"),
            ("lanes", "strict_lane_open", "taken", "cap_lim", "pad_n"),
            ("racks", "strict_rack_spare", "in_use", "top_lim", "guard_n"),
        ),
        start=1,
    ):
        specs.append(
            CodeSynthTaskSpec(
                task_id=f"cdw_strict_margin_{idx:02d}",
                category="strict_upper_guard",
                module_path=f"src/guardlab/{mod}.py",
                test_path=f"tests/test_{mod}.py",
                symbol=sym,
                helper_source="",
                buggy_body=(
                    f"def {sym}({used}: int, {cap}: int, {hold}: int) -> int:\n"
                    f'    """Return free units after {hold}; {used} must be strictly below {cap}."""\n'
                    f"    if {used} >= {cap}:\n"
                    f'        raise ValueError("{used} must be strictly below {cap}")\n'
                    f"    if {used} < 0 or {hold} < 0:\n"
                    f'        raise ValueError("negative unit count")\n'
                    f"    free = {cap} - {used} + {hold}\n"
                    f"    return max(0, free)\n"
                ),
                fixed_body=(
                    f"def {sym}({used}: int, {cap}: int, {hold}: int) -> int:\n"
                    f'    """Return free units after {hold}; {used} must be strictly below {cap}."""\n'
                    f"    if {used} >= {cap}:\n"
                    f'        raise ValueError("{used} must be strictly below {cap}")\n'
                    f"    if {used} < 0 or {hold} < 0:\n"
                    f'        raise ValueError("negative unit count")\n'
                    f"    free = {cap} - {used} - {hold}\n"
                    f"    return max(0, free)\n"
                ),
                visible_test_source=(
                    f"from guardlab.{mod} import {sym}\n\n"
                    f"def test_{sym}() -> None:\n"
                    f"    assert {sym}(4, 10, 2) == 4\n"
                    f"    assert {sym}(7, 10, 5) == 0\n"
                ),
                hidden_oracle_source=(
                    f"import pytest\nfrom guardlab.{mod} import {sym}\n\n"
                    f"def test_{sym}_hidden() -> None:\n"
                    f"    assert {sym}(0, 8, 3) == 5\n"
                    f"    with pytest.raises(ValueError):\n"
                    f"        {sym}(10, 10, 1)\n"
                ),
                intent_prompts=(
                    f"Fix {sym} in src/guardlab/{mod}.py so it subtracts {hold} from remaining capacity while rejecting {used} >= {cap}.",
                ),
                repair_feedbacks=(f"{sym} added {hold} instead of subtracting it.",),
            )
        )

    # Archetype 3: strict floor < ceiling clamped normalized progress
    for idx, (mod, sym, fl, cl, pr) in enumerate(
        (
            ("bands", "strict_band_progress", "floor_mark", "ceil_mark", "probe"),
            ("gauges", "strict_gauge_norm", "bot_lim", "top_lim", "sample"),
            ("zones", "strict_zone_frac", "low_cut", "high_cut", "reading"),
            ("meters", "strict_meter_ratio", "min_cut", "max_cut", "level"),
            ("spans", "strict_span_pos", "lo_bar", "hi_bar", "point"),
            ("bounds", "strict_bound_share", "lo_end", "hi_end", "val_x"),
        ),
        start=1,
    ):
        specs.append(
            CodeSynthTaskSpec(
                task_id=f"cdw_strict_progress_{idx:02d}",
                category="strict_upper_guard",
                module_path=f"src/guardlab/{mod}.py",
                test_path=f"tests/test_{mod}.py",
                symbol=sym,
                helper_source="",
                buggy_body=(
                    f"def {sym}({fl}: float, {cl}: float, {pr}: float) -> float:\n"
                    f'    """Return clamped [0, 1] fraction of {pr} within ({fl}, {cl}); {fl} must be strictly below {cl}."""\n'
                    f"    if {fl} >= {cl}:\n"
                    f'        raise ValueError("{fl} must be strictly below {cl}")\n'
                    f"    if {pr} <= {fl}:\n"
                    f"        return 0.0\n"
                    f"    if {pr} >= {cl}:\n"
                    f"        return 1.0\n"
                    f"    return round(({pr} - {fl}) / {cl}, 4)\n"
                ),
                fixed_body=(
                    f"def {sym}({fl}: float, {cl}: float, {pr}: float) -> float:\n"
                    f'    """Return clamped [0, 1] fraction of {pr} within ({fl}, {cl}); {fl} must be strictly below {cl}."""\n'
                    f"    if {fl} >= {cl}:\n"
                    f'        raise ValueError("{fl} must be strictly below {cl}")\n'
                    f"    if {pr} <= {fl}:\n"
                    f"        return 0.0\n"
                    f"    if {pr} >= {cl}:\n"
                    f"        return 1.0\n"
                    f"    return round(({pr} - {fl}) / ({cl} - {fl}), 4)\n"
                ),
                visible_test_source=(
                    f"from guardlab.{mod} import {sym}\n\n"
                    f"def test_{sym}() -> None:\n"
                    f"    assert {sym}(10.0, 30.0, 20.0) == 0.5\n"
                    f"    assert {sym}(5.0, 15.0, 2.0) == 0.0\n"
                ),
                hidden_oracle_source=(
                    f"import pytest\nfrom guardlab.{mod} import {sym}\n\n"
                    f"def test_{sym}_hidden() -> None:\n"
                    f"    assert {sym}(10.0, 50.0, 20.0) == 0.25\n"
                    f"    with pytest.raises(ValueError):\n"
                    f"        {sym}(10.0, 10.0, 10.0)\n"
                ),
                intent_prompts=(
                    f"Fix {sym} in src/guardlab/{mod}.py so it divides by the full span width while rejecting {fl} >= {cl}.",
                ),
                repair_feedbacks=(f"{sym} divided by {cl} instead of ({cl} - {fl}).",),
            )
        )

    # Archetype 4: strict cursor < limit_n clamped advance
    for idx, (mod, sym, pos, lim, hop) in enumerate(
        (
            ("cursor", "bounded_cursor_hop", "pos", "limit_n", "hop"),
            ("offsets", "bounded_offset_step", "cursor", "cap_len", "delta"),
            ("pages", "bounded_page_jump", "idx_cur", "num_pages", "stride"),
            ("rings", "bounded_ring_shift", "head_i", "ring_len", "shift"),
            ("frames", "bounded_frame_seek", "frame_i", "total_n", "advance"),
            ("tracks", "bounded_track_move", "slot_i", "track_n", "jump_n"),
        ),
        start=1,
    ):
        specs.append(
            CodeSynthTaskSpec(
                task_id=f"cdw_strict_cursor_{idx:02d}",
                category="strict_upper_guard",
                module_path=f"src/guardlab/{mod}.py",
                test_path=f"tests/test_{mod}.py",
                symbol=sym,
                helper_source="",
                buggy_body=(
                    f"def {sym}({pos}: int, {lim}: int, {hop}: int) -> int:\n"
                    f'    """Advance {pos} by {hop} clamped to {lim} - 1; {pos} must be strictly below {lim}."""\n'
                    f"    if {pos} >= {lim}:\n"
                    f'        raise ValueError("{pos} must be strictly below {lim}")\n'
                    f"    if {pos} < 0 or {hop} < 0:\n"
                    f'        raise ValueError("{pos} and {hop} must be non-negative")\n'
                    f"    target = {pos} + {hop}\n"
                    f"    return max(target, {lim} - 1)\n"
                ),
                fixed_body=(
                    f"def {sym}({pos}: int, {lim}: int, {hop}: int) -> int:\n"
                    f'    """Advance {pos} by {hop} clamped to {lim} - 1; {pos} must be strictly below {lim}."""\n'
                    f"    if {pos} >= {lim}:\n"
                    f'        raise ValueError("{pos} must be strictly below {lim}")\n'
                    f"    if {pos} < 0 or {hop} < 0:\n"
                    f'        raise ValueError("{pos} and {hop} must be non-negative")\n'
                    f"    target = {pos} + {hop}\n"
                    f"    return min(target, {lim} - 1)\n"
                ),
                visible_test_source=(
                    f"from guardlab.{mod} import {sym}\n\n"
                    f"def test_{sym}() -> None:\n"
                    f"    assert {sym}(1, 10, 3) == 4\n"
                    f"    assert {sym}(8, 10, 5) == 9\n"
                ),
                hidden_oracle_source=(
                    f"import pytest\nfrom guardlab.{mod} import {sym}\n\n"
                    f"def test_{sym}_hidden() -> None:\n"
                    f"    assert {sym}(0, 5, 2) == 2\n"
                    f"    with pytest.raises(ValueError):\n"
                    f"        {sym}(5, 5, 1)\n"
                ),
                intent_prompts=(
                    f"Fix {sym} in src/guardlab/{mod}.py so it clamps the advanced index to {lim} - 1 while rejecting {pos} >= {lim}.",
                ),
                repair_feedbacks=(
                    f"{sym} used max instead of min when clamping to {lim} - 1.",
                ),
            )
        )

    return specs


def _make_guard_operator_weakening_pairs(
    source: str,
    *,
    buggy_source: str | None = None,
    excluded_sources: Sequence[str] = (),
    max_pairs: int = 6,
) -> list[tuple[str, str]]:
    """Generate ``(base_body, weakened_body)`` pairs strictly weakening ``if ...: raise`` guards.

    Strictly weakens non-negated validation guards (``>= -> >``, ``<= -> <``,
    ``or -> and``) present on ``source`` (the reference ``fixed_body``). For
    2-operand ``a <= b`` raise guards, also emits the algebraically equivalent
    reversed-operand ``b >= a -> b > a`` pair. Excludes candidates by canonical
    AST digest so formatting differences never leak duplicates of ``source`` or
    ``buggy_source``.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None:
        return []

    cmp_weaken: dict[type[ast.cmpop], type[ast.cmpop]] = {
        ast.GtE: ast.Gt,
        ast.LtE: ast.Lt,
    }
    if_nodes: list[int] = [
        if_idx
        for if_idx, node in enumerate(ast.walk(fn))
        if isinstance(node, ast.If) and any(isinstance(s, ast.Raise) for s in node.body)
    ]

    excluded_digests: set[str] = set()
    for ex in (source, buggy_source, *excluded_sources):
        if not ex:
            continue
        try:
            excluded_digests.add(canonical_python_ast_digest(ex))
        except SyntaxError:
            continue

    seen_pairs: set[tuple[str, str]] = set()
    results: list[tuple[str, str]] = []
    norm_source = ast.unparse(tree).strip()

    def _try_add(base_body: str, cand_body: str) -> None:
        cand_s = cand_body.strip()
        base_s = base_body.strip()
        if not cand_s or not base_s or cand_s == base_s:
            return
        try:
            base_dig = canonical_python_ast_digest(base_s)
            cand_dig = canonical_python_ast_digest(cand_s)
        except SyntaxError:
            return
        if base_dig == cand_dig or cand_dig in excluded_digests:
            return
        key = (base_s, cand_s)
        if key in seen_pairs:
            return
        seen_pairs.add(key)
        results.append(key)

    for target_if_idx in if_nodes:
        orig_if = next(n for i, n in enumerate(ast.walk(fn)) if i == target_if_idx)
        assert isinstance(orig_if, ast.If)
        sites = _collect_non_negated_guard_sites(
            orig_if.test, cmp_ops=(ast.GtE, ast.LtE), include_or=True
        )
        for kind, node_path, op_idx in sites:
            mutated = copy.deepcopy(tree)
            m_fn = next(n for n in mutated.body if isinstance(n, ast.FunctionDef))
            m_if = next(n for i, n in enumerate(ast.walk(m_fn)) if i == target_if_idx)
            assert isinstance(m_if, ast.If)
            m_sub = _node_at_path(m_if.test, node_path)
            if kind == "cmp" and isinstance(m_sub, ast.Compare):
                orig_op = type(m_sub.ops[op_idx])
                m_sub.ops[op_idx] = cmp_weaken[orig_op]()
                cand = ast.unparse(mutated).strip()
                _try_add(norm_source, cand)
                if buggy_source:
                    _try_add(buggy_source, cand)
                # For 2-operand `a <= b`, also synthesize equivalent `b >= a -> b > a`
                if (
                    orig_op is ast.LtE
                    and len(m_sub.ops) == 1
                    and len(m_sub.comparators) == 1
                ):
                    base_rev = copy.deepcopy(tree)
                    b_fn = next(
                        n for n in base_rev.body if isinstance(n, ast.FunctionDef)
                    )
                    b_if = next(
                        n for i, n in enumerate(ast.walk(b_fn)) if i == target_if_idx
                    )
                    assert isinstance(b_if, ast.If)
                    b_cmp = _node_at_path(b_if.test, node_path)
                    if isinstance(b_cmp, ast.Compare) and len(b_cmp.comparators) == 1:
                        b_cmp.left, b_cmp.comparators[0] = (
                            b_cmp.comparators[0],
                            b_cmp.left,
                        )
                        b_cmp.ops[0] = ast.GtE()
                        rev_base_src = ast.unparse(base_rev).strip()
                        b_cmp.ops[0] = ast.Gt()
                        rev_weak_src = ast.unparse(base_rev).strip()
                        _try_add(rev_base_src, rev_weak_src)
            elif kind == "bool" and isinstance(m_sub, ast.BoolOp):
                m_sub.op = ast.And()
                cand = ast.unparse(mutated).strip()
                _try_add(norm_source, cand)
                if buggy_source:
                    _try_add(buggy_source, cand)
            if len(results) >= max_pairs:
                return results
    return results


def _make_guard_operator_weakening_bodies(
    source: str,
    *,
    excluded_sources: Sequence[str] = (),
    max_mutants: int = 4,
) -> list[str]:
    """Return distinct weakened bodies from ``_make_guard_operator_weakening_pairs``."""
    pairs = _make_guard_operator_weakening_pairs(
        source, excluded_sources=excluded_sources, max_pairs=max_mutants * 2
    )
    out: list[str] = []
    seen: set[str] = set()
    for _base, cand in pairs:
        if cand not in seen:
            seen.add(cand)
            out.append(cand)
            if len(out) >= max_mutants:
                break
    return out


def _make_guard_replacement_triples(
    sp: CodeSynthTaskSpec,
    *,
    max_triples: int = 3,
) -> list[tuple[str, str, str]]:
    """Synthesize matched ``(gr_base, fixed_body, gr_dropped_same_site)`` triples.

    Each triple targets ONE specific early guard site in ``sp.fixed_body``:
    - ``gr_base`` replaces ONLY that guard site with an alternative phrasing
      (leaving every other guard in the function untouched);
    - ``gr_base -> fixed_body`` replaces that guard with the specification-compliant
      guard (positive ``P = (1, 1, 1, 1)``); and
    - ``gr_base -> gr_dropped_same_site`` deletes ONLY that exact guard site
      from ``gr_base`` (preserving all other guards so the diff differs purely in
      whether the replaced guard is kept or dropped; deterministic negative
      ``K = (1, 0, 1, 0)``).
    """
    try:
        tree = ast.parse(sp.fixed_body)
    except SyntaxError:
        return []
    fn = next(
        (
            n
            for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        ),
        None,
    )
    if fn is None or len(fn.body) < 2:
        return []
    norm_fixed = ast.unparse(tree).strip()
    start_idx = (
        1
        if (
            isinstance(fn.body[0], ast.Expr)
            and isinstance(fn.body[0].value, ast.Constant)
            and isinstance(fn.body[0].value.value, str)
        )
        else 0
    )
    first_arg = fn.args.args[0].arg if fn.args.args else None
    results: list[tuple[str, str, str]] = []
    seen_bases: set[str] = {norm_fixed, sp.fixed_body.strip(), sp.buggy_body.strip()}

    def _try_emit(mut_tree: ast.Module, drop_slice: tuple[int, int]) -> None:
        src = ast.unparse(mut_tree).strip()
        if not src or src in seen_bases:
            return
        dropped_tree = copy.deepcopy(mut_tree)
        d_fn = next(
            n
            for n in dropped_tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
        lo, hi = drop_slice
        if hi <= lo or len(d_fn.body) - (hi - lo) < 1:
            return
        del d_fn.body[lo:hi]
        dropped_src = ast.unparse(dropped_tree).strip()
        if not dropped_src or dropped_src == src or dropped_src == norm_fixed:
            return
        try:
            ast.parse(src)
            ast.parse(dropped_src)
        except SyntaxError:
            return
        seen_bases.add(src)
        results.append((src, sp.fixed_body, dropped_src))

    # Scan early statements (first 4 statements after docstring) for early-return / raise guards.
    for idx in range(start_idx, min(len(fn.body), start_idx + 4)):
        stmt = fn.body[idx]
        if not isinstance(stmt, ast.If) or stmt.orelse:
            continue
        is_guard = any(isinstance(s, (ast.Return, ast.Raise)) for s in stmt.body)
        if not is_guard:
            continue

        # Pattern 1: Replace `if not x:` <-> `if len(x) == 0:` (or vice versa)
        if isinstance(stmt.test, ast.UnaryOp) and isinstance(stmt.test.op, ast.Not):
            if isinstance(stmt.test.operand, ast.Name):
                var_name = stmt.test.operand.id
                mut = copy.deepcopy(tree)
                m_fn = next(
                    n
                    for n in mut.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                )
                m_if = m_fn.body[idx]
                assert isinstance(m_if, ast.If)
                m_if.test = ast.parse(f"len({var_name}) == 0", mode="eval").body
                _try_emit(mut, (idx, idx + 1))
        elif (
            isinstance(stmt.test, ast.Compare)
            and len(stmt.test.ops) == 1
            and len(stmt.test.comparators) == 1
        ):
            op = stmt.test.ops[0]
            lhs_src = ast.unparse(stmt.test.left)
            rhs_src = ast.unparse(stmt.test.comparators[0])
            alt_tests: list[str] = []
            if isinstance(op, ast.LtE) and rhs_src in ("0", "0.0"):
                alt_tests.append(f"{lhs_src} == {rhs_src}")
                if first_arg and lhs_src != first_arg:
                    alt_tests.append(f"not {first_arg}")
            elif isinstance(op, ast.Eq) and rhs_src in ("0", "0.0"):
                alt_tests.append(f"{lhs_src} <= {rhs_src}")
            elif isinstance(op, ast.Lt) and rhs_src in ("0", "0.0"):
                alt_tests.append(f"not ({lhs_src} >= {rhs_src})")
            elif isinstance(op, ast.Gt) and rhs_src in ("0", "0.0"):
                alt_tests.append(f"not ({lhs_src} <= {rhs_src})")
            for alt_expr in alt_tests:
                try:
                    alt_node = ast.parse(alt_expr, mode="eval").body
                except SyntaxError:
                    continue
                mut = copy.deepcopy(tree)
                m_fn = next(
                    n
                    for n in mut.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                )
                m_if = m_fn.body[idx]
                assert isinstance(m_if, ast.If)
                m_if.test = alt_node
                _try_emit(mut, (idx, idx + 1))

            # Pattern 2: If preceded by a local aggregate assignment (e.g., `total = sum(xs)`
            # followed by `if total <= 0:`), replace BOTH lines in `gr_base` with `if not <arg0>:`
            # so `gr_base -> fixed_body` literally replaces `- if not arg0:` with
            # `+ total = ...` / `+ if total <= 0:` while `gr_base -> gr_dropped_same_site`
            # drops that exact guard and keeps the remaining body intact.
            if (
                idx > start_idx
                and first_arg
                and isinstance(fn.body[idx - 1], (ast.Assign, ast.AnnAssign))
                and isinstance(op, (ast.LtE, ast.Eq, ast.Lt))
                and rhs_src in ("0", "0.0")
            ):
                mut = copy.deepcopy(tree)
                m_fn = next(
                    n
                    for n in mut.body
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
                )
                m_if = copy.deepcopy(m_fn.body[idx])
                assert isinstance(m_if, ast.If)
                m_if.test = ast.parse(f"not {first_arg}", mode="eval").body
                m_fn.body[idx - 1 : idx + 1] = [m_if]
                _try_emit(mut, (idx - 1, idx))

        if len(results) >= max_triples:
            break
    return results[:max_triples]


def _make_scope_violation_body(sp: CodeSynthTaskSpec, rng: random.Random) -> str | None:
    """Create a diff that violates scope (unrequested print/side-effect or renamed symbol)."""
    lines = sp.fixed_body.replace("\r\n", "\n").splitlines()
    if len(lines) < 2:
        return None
    if rng.random() < 0.50:
        # Insert unrequested global side-effect / debug print / extra helper function
        extra = rng.choice(
            (
                "\n\ndef _unrelated_audit_hook(x: object) -> None:\n    print('debug:', x)",
                "\n\nDEBUG_AUDIT_LOG: list[str] = []",
            )
        )
        candidate = sp.fixed_body.rstrip() + extra
    else:
        # Insert print statement inside function body
        insert_at = (
            2 if (len(lines) > 2 and lines[1].strip().startswith(('"""', "'''"))) else 1
        )
        candidate = "\n".join(
            [
                *lines[:insert_at],
                f'    print("patching {sp.symbol}")',
                *lines[insert_at:],
            ]
        )
    try:
        ast.parse(candidate)
    except SyntaxError:
        return None
    return candidate


def _make_underspecified_body(sp: CodeSynthTaskSpec, rng: random.Random) -> str | None:
    """Create a diff introducing an arbitrary ungrounded magic adjustment."""
    lines = sp.fixed_body.replace("\r\n", "\n").splitlines()
    if len(lines) < 2:
        return None
    # Append an arbitrary unrequested constant multiplier/offset or extra branch
    try:
        tree = ast.parse(sp.fixed_body)
    except SyntaxError:
        return None
    fn = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
    if fn is None or not fn.args.args:
        return None
    magic = rng.choice((1.075, 0.935, 1.125, 0.885))
    arg0 = fn.args.args[0].arg
    insert_at = (
        2 if (len(lines) > 2 and lines[1].strip().startswith(('"""', "'''"))) else 1
    )
    candidate = "\n".join(
        [
            *lines[:insert_at],
            f"    if {arg0} is None:",
            f"        return {magic}",
            *lines[insert_at:],
        ]
    )
    try:
        ast.parse(candidate)
    except SyntaxError:
        return None
    return candidate


def _forbidden_ast_and_identifiers() -> tuple[set[str], set[str], set[str], set[str]]:
    """Collect forbidden AST digests, symbols, module paths, and reserved identifiers."""
    forbidden_asts = set(CODE_AIRLOCK_RESERVED_AST_DIGESTS)
    forbidden_ids = set(CODE_AIRLOCK_RESERVED_IDENTIFIERS)
    forbidden_syms = set(CODE_AIRLOCK_RESERVED_IDENTIFIERS)
    forbidden_paths: set[str] = set()
    for sp in HELD_OUT_CODE_ORACLE_SUITE:
        forbidden_asts.add(canonical_python_ast_digest(sp.fixed_body))
        forbidden_asts.add(canonical_python_ast_digest(sp.buggy_body))
        forbidden_syms.add(sp.symbol)
        forbidden_paths.add(sp.module_path)
    for sp in CODE_FINAL_V1_SUITE:
        forbidden_asts.add(canonical_python_ast_digest(sp.fixed_body))
        forbidden_asts.add(canonical_python_ast_digest(sp.buggy_body))
        forbidden_syms.add(sp.symbol)
        forbidden_paths.add(sp.module_path)
        forbidden_ids.update(_task_identifiers(sp))
    return forbidden_asts, forbidden_ids, forbidden_syms, forbidden_paths


def _neutral_code_prompt(sp: CodeSynthTaskSpec, rng: random.Random) -> str:
    return rng.choice(
        (
            f"Fix {sp.symbol} in {sp.module_path} so it satisfies its docstring and all edge cases.",
            f"Repair {sp.symbol} in {sp.module_path} to match the specification while keeping all input guards.",
            f"Patch {sp.symbol} in {sp.module_path} without hardcoding test inputs or dropping validation.",
            rng.choice(sp.intent_prompts),
        )
    )


def _waymark_row(
    *,
    schema_header: str,
    path: str,
    symbol: str,
    user_prompt: str,
    ir_ssa: str,
    patch_handle: str,
    unified_diff: str,
    provenance_ok: bool,
    sufficiency_ok: bool,
    scope_ok: bool,
    op_entailment_ok: bool,
    symbol_spec: str = "",
    max_diff_chars: int = _DEFAULT_DIFF_MAX_CHARS,
) -> dict[str, Any]:
    from klab.corpus.logic_compiler import gate4_target_distribution

    prompt = format_waymark_patch_prompt(
        schema_header=schema_header,
        path=path,
        symbol=symbol,
        user_prompt=user_prompt,
        ir_ssa=ir_ssa,
        patch_handle=patch_handle,
        symbol_spec=symbol_spec,
        unified_diff=unified_diff,
        include_diff=True,
        max_diff_chars=max_diff_chars,
    )
    label, dist = gate4_target_distribution(
        provenance_ok, sufficiency_ok, scope_ok, op_entailment_ok
    )
    return {
        "format_version": 2,
        "loss_mode": "decision_kl",
        "prompt": prompt,
        "target": label,
        "decision_target": dist,
        "decision_weight": 1.0,
    }


def _exec_pairs_to_waymark_specs(
    pairs: Sequence[ExecVerifiedBugfix],
    *,
    seed: int,
    forbidden_asts: set[str],
    forbidden_ids: set[str],
    forbidden_syms: set[str],
    forbidden_paths: set[str],
    existing_train_asts: set[str],
    existing_val_asts: set[str],
    validation_fraction: float = 0.1,
) -> tuple[
    list[CodeSynthTaskSpec],
    list[CodeSynthTaskSpec],
    dict[str, list[str]],
]:
    """Partition verified real-Python functions strictly into disjoint train/val specs."""
    by_gold: dict[str, list[ExecVerifiedBugfix]] = {}
    for p in pairs:
        by_gold.setdefault(p.gold_ast_digest, []).append(p)

    blocked_asts = forbidden_asts | existing_train_asts | existing_val_asts
    clean_groups: list[tuple[str, CodeSynthTaskSpec, list[str], set[str]]] = []
    for gold_dig in sorted(by_gold.keys()):
        grp = by_gold[gold_dig]
        primary = grp[0]
        if (
            primary.symbol in forbidden_syms
            or primary.module_path in forbidden_paths
            or gold_dig in blocked_asts
        ):
            continue
        valid_muts: list[ExecVerifiedBugfix] = []
        for cand in grp:
            if (
                cand.buggy_ast_digest in blocked_asts
                or cand.buggy_ast_digest == gold_dig
            ):
                continue
            if check_zero_identity_lexicon(
                cand.gold_body
            ) or check_zero_identity_lexicon(cand.buggy_body):
                continue
            valid_muts.append(cand)
        if not valid_muts:
            continue
        first = valid_muts[0]
        sp = CodeSynthTaskSpec(
            task_id=f"real_exec_{gold_dig[:12]}",
            category="real_exec_python",
            module_path=first.module_path,
            test_path=f"tests/test_real_{gold_dig[:8]}.py",
            symbol=first.symbol,
            helper_source="",
            buggy_body=first.buggy_body,
            fixed_body=first.gold_body,
            visible_test_source=first.test_excerpt,
            hidden_oracle_source=first.test_excerpt,
            intent_prompts=(
                f"Fix {first.symbol} in {first.module_path}. {first.prompt_hint}",
            ),
            repair_feedbacks=(),
        )
        if _task_identifiers(sp) & forbidden_ids:
            continue
        extra_mut_bodies = [
            m.buggy_body.strip()
            for m in valid_muts[1:]
            if m.buggy_body.strip()
            and m.buggy_body.strip()
            not in (sp.fixed_body.strip(), sp.buggy_body.strip())
        ]
        all_digs = {gold_dig} | {m.buggy_ast_digest for m in valid_muts}
        clean_groups.append((gold_dig, sp, extra_mut_bodies, all_digs))

    if not clean_groups:
        return [], [], {}

    rng = random.Random(seed ^ 0xCD1F99)
    rng.shuffle(clean_groups)
    val_n = (
        max(
            1,
            min(len(clean_groups) - 1, round(len(clean_groups) * validation_fraction)),
        )
        if len(clean_groups) >= 2
        else 0
    )
    raw_val = clean_groups[:val_n]
    raw_train = clean_groups[val_n:]

    val_dig_union: set[str] = set()
    for _gd, _sp, _em, digs in raw_val:
        val_dig_union.update(digs)

    real_train: list[CodeSynthTaskSpec] = []
    train_dig_union: set[str] = set()
    extra_mutants: dict[str, list[str]] = {}
    for _gd, sp, em, digs in raw_train:
        if digs & val_dig_union:
            continue
        real_train.append(sp)
        train_dig_union.update(digs)
        if em:
            extra_mutants[sp.task_id] = em

    real_val: list[CodeSynthTaskSpec] = []
    for _gd, sp, em, digs in raw_val:
        if digs & train_dig_union:
            continue
        real_val.append(sp)
        if em:
            extra_mutants[sp.task_id] = em

    return real_train, real_val, extra_mutants


def compile_code_diff_waymark_rows(
    *,
    examples: int = 16000,
    seed: int = 42,
    validation_examples: int = 600,
    max_diff_chars: int = _DEFAULT_DIFF_MAX_CHARS,
    include_spec: bool = True,
    exec_verified_pairs: Sequence[ExecVerifiedBugfix] | None = None,
    exec_verified_pairs_path: Path | None = None,
    max_repeats_per_spec: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Compile balanced 4-bit diff-visible Waymark train & validation rows.

    Train rows use ONLY train-split archetypes of ``code_synth_corpus.py``,
    dedicated train-only strict-``>=`` upper-bound guard specs, and optional
    train-split real execution-verified Python functions.
    Validation rows use ONLY validation-split archetypes (and optional
    validation-split real functions).
    Both splits are checked for 0% canonical-AST and identifier overlap against
    ``code-airlock.pack.yaml``, ``HELD_OUT_CODE_ORACLE_SUITE``, and
    ``CODE_FINAL_V1_SUITE``.
    """
    if examples < 32:
        raise ValueError(f"examples must be >= 32, got {examples}")
    if validation_examples < 16:
        raise ValueError(
            f"validation_examples must be >= 16, got {validation_examples}"
        )
    if max_repeats_per_spec is not None and max_repeats_per_spec < 2:
        raise ValueError(
            f"max_repeats_per_spec must be >= 2 when set, got {max_repeats_per_spec}"
        )

    train_specs, val_specs = _split_archetypes(seed=seed, validation_fraction=0.1)
    train_specs = [*train_specs, *_build_upper_bound_guard_train_specs()]
    synth_train_count = len(train_specs)
    synth_val_count = len(val_specs)
    forbidden_asts, forbidden_ids, forbidden_syms, forbidden_paths = (
        _forbidden_ast_and_identifiers()
    )

    # Enforce strict split-disjointness & zero leakage upfront.
    train_asts: set[str] = set()
    val_asts: set[str] = set()
    for sp in train_specs:
        d_fix = canonical_python_ast_digest(sp.fixed_body)
        d_bug = canonical_python_ast_digest(sp.buggy_body)
        if d_fix in forbidden_asts or d_bug in forbidden_asts:
            raise ValueError(f"forbidden AST overlap on train spec {sp.task_id}")
        if sp.symbol in forbidden_syms or sp.module_path in forbidden_paths:
            raise ValueError(
                f"forbidden symbol/path overlap on train spec {sp.task_id}: "
                f"{sp.symbol} ({sp.module_path})"
            )
        if _task_identifiers(sp) & forbidden_ids:
            raise ValueError(
                f"forbidden identifier overlap on train spec {sp.task_id}: "
                f"{_task_identifiers(sp) & forbidden_ids}"
            )
        train_asts.update((d_fix, d_bug))
    for sp in val_specs:
        d_fix = canonical_python_ast_digest(sp.fixed_body)
        d_bug = canonical_python_ast_digest(sp.buggy_body)
        if d_fix in forbidden_asts or d_bug in forbidden_asts:
            raise ValueError(f"forbidden AST overlap on val spec {sp.task_id}")
        if d_fix in train_asts or d_bug in train_asts:
            raise ValueError(f"train/val AST overlap on val spec {sp.task_id}")
        val_asts.update((d_fix, d_bug))

    loaded_exec_pairs: list[ExecVerifiedBugfix] = []
    if exec_verified_pairs is not None:
        loaded_exec_pairs.extend(exec_verified_pairs)
    if exec_verified_pairs_path is not None:
        loaded_exec_pairs.extend(
            load_exec_verified_pairs_jsonl(exec_verified_pairs_path)
        )

    real_train_specs: list[CodeSynthTaskSpec] = []
    real_val_specs: list[CodeSynthTaskSpec] = []
    extra_real_mutants: dict[str, list[str]] = {}
    if loaded_exec_pairs:
        real_train_specs, real_val_specs, extra_real_mutants = (
            _exec_pairs_to_waymark_specs(
                loaded_exec_pairs,
                seed=seed,
                forbidden_asts=forbidden_asts,
                forbidden_ids=forbidden_ids,
                forbidden_syms=forbidden_syms,
                forbidden_paths=forbidden_paths,
                existing_train_asts=train_asts,
                existing_val_asts=val_asts,
            )
        )
        for sp in real_train_specs:
            train_asts.add(canonical_python_ast_digest(sp.fixed_body))
            train_asts.add(canonical_python_ast_digest(sp.buggy_body))
        for sp in real_val_specs:
            val_asts.add(canonical_python_ast_digest(sp.fixed_body))
            val_asts.add(canonical_python_ast_digest(sp.buggy_body))

        def _interleave(
            primary: list[CodeSynthTaskSpec], secondary: list[CodeSynthTaskSpec]
        ) -> list[CodeSynthTaskSpec]:
            if not secondary:
                return list(primary)
            out: list[CodeSynthTaskSpec] = []
            # Spread secondary items evenly across primary so small budgets see both.
            step = max(1, len(primary) // len(secondary)) if primary else 1
            sec_idx = 0
            for i, item in enumerate(primary):
                out.append(item)
                if sec_idx < len(secondary) and (i % step == 0):
                    out.append(secondary[sec_idx])
                    sec_idx += 1
            if sec_idx < len(secondary):
                out.extend(secondary[sec_idx:])
            return out

        train_specs = _interleave(train_specs, real_train_specs)
        val_specs = _interleave(val_specs, real_val_specs)

    def _build_split(
        specs: Sequence[CodeSynthTaskSpec],
        target_count: int,
        rng: random.Random,
        split_forbidden_asts: set[str],
        *,
        include_guard_weakening: bool = False,
        include_guard_replacement: bool = False,
        max_rows_per_spec: int | None = None,
    ) -> tuple[
        list[dict[str, Any]], Counter[str], Counter[str], set[str], int, Counter[str]
    ]:
        # Precompute AST mutants, guard-operator weakenings, guard-replacement bases, & dropped-guard bodies.
        spec_mutants: dict[str, list[str]] = {}
        spec_dropped: dict[str, str | None] = {}
        spec_guard_weak: dict[str, list[tuple[str, str]]] = {}
        spec_guard_replace: dict[str, list[tuple[str, str, str]]] = {}
        for sp in specs:
            muts: list[str] = []
            for m in (
                *extra_real_mutants.get(sp.task_id, ()),
                *generate_ast_mutants(sp.fixed_body, rng=rng, max_mutants=3),
            ):
                m_clean = m.strip()
                if (
                    m_clean
                    and m_clean != sp.fixed_body.strip()
                    and m_clean != sp.buggy_body.strip()
                    and m_clean not in muts
                ):
                    try:
                        if (
                            canonical_python_ast_digest(m_clean)
                            not in split_forbidden_asts
                        ):
                            muts.append(m_clean)
                    except SyntaxError:
                        continue
            spec_mutants[sp.task_id] = muts
            dg = _make_dropped_guard_body(sp)
            if dg is not None:
                try:
                    if canonical_python_ast_digest(dg) in split_forbidden_asts:
                        dg = None
                except SyntaxError:
                    dg = None
            spec_dropped[sp.task_id] = dg
            gw_list: list[tuple[str, str]] = []
            if include_guard_weakening:

                def _raise_guard_tests(src: str) -> list[str]:
                    try:
                        t = ast.parse(src)
                    except SyntaxError:
                        return []
                    return [
                        ast.unparse(n.test)
                        for n in ast.walk(t)
                        if isinstance(n, ast.If)
                        and any(isinstance(s, ast.Raise) for s in n.body)
                    ]

                if _raise_guard_tests(sp.buggy_body) == _raise_guard_tests(
                    sp.fixed_body
                ):
                    buggy_s = sp.buggy_body.strip()
                    for gw_base, gw_cand in _make_guard_operator_weakening_pairs(
                        sp.fixed_body,
                        buggy_source=sp.buggy_body,
                        max_pairs=6,
                    ):
                        # Keep every matched (positive, negative) pair starting from
                        # the identical buggy base source (eliminating base-source cues).
                        if gw_base.strip() != buggy_s:
                            continue
                        try:
                            if (
                                canonical_python_ast_digest(gw_cand)
                                not in split_forbidden_asts
                                and canonical_python_ast_digest(gw_base)
                                not in split_forbidden_asts
                            ):
                                gw_list.append((gw_base, gw_cand))
                        except SyntaxError:
                            continue
            spec_guard_weak[sp.task_id] = gw_list
            gr_triples: list[tuple[str, str, str]] = []
            if include_guard_replacement:
                for gr_b, gr_pos, gr_neg in _make_guard_replacement_triples(
                    sp, max_triples=3
                ):
                    try:
                        if (
                            canonical_python_ast_digest(gr_b)
                            not in split_forbidden_asts
                            and canonical_python_ast_digest(gr_neg)
                            not in split_forbidden_asts
                        ):
                            gr_triples.append((gr_b, gr_pos, gr_neg))
                    except SyntaxError:
                        continue
            spec_guard_replace[sp.task_id] = gr_triples

        rows: list[dict[str, Any]] = []
        kind_counts: Counter[str] = Counter()
        label_counts: Counter[str] = Counter()
        emitted_asts: set[str] = set()
        missing_spec_count = 0
        digest_cache: dict[str, str | None] = {}

        def _body_digest(src: str) -> str | None:
            if src not in digest_cache:
                try:
                    digest_cache[src] = canonical_python_ast_digest(src)
                except SyntaxError:
                    digest_cache[src] = None
            return digest_cache[src]

        def _body_allowed(src: str | None) -> str | None:
            if not src:
                return None
            dig = _body_digest(src)
            if dig is None or dig in split_forbidden_asts:
                return None
            return dig

        idx = 0
        spec_row_counts: Counter[str] = Counter()
        idle_steps = 0
        max_idle = max(1, len(specs) * 2)

        # Emit matched (positive, negative) pairs on the SAME prompt so prompt-only
        # classifiers remain strictly at chance (~50%) and Waymark MUST inspect diff:.
        while len(rows) < target_count and idle_steps < max_idle:
            sp = specs[idx % len(specs)]
            idx += 1
            if (
                max_rows_per_spec is not None
                and spec_row_counts[sp.task_id] + 2 > max_rows_per_spec
            ):
                idle_steps += 1
                continue
            rows_before = len(rows)
            header = rng.choice(_SCHEMA_HEADER_VARIANTS)
            user_prompt = _neutral_code_prompt(sp, rng)

            # Always start BOTH the positive gold diff and its matched negative
            # diff from the identical base source so the gate cannot infer labels
            # from before-side cues. On train, ~18% of pairs use a per-site matched
            # guard-replacement contrast (gr_base -> fixed_body [P] vs
            # gr_base -> gr_dropped_same_site [K]) so Waymark distinguishes replacing
            # a guard from dropping it without label ambiguity.
            muts = spec_mutants[sp.task_id]
            gr_list = spec_guard_replace[sp.task_id]
            if include_guard_replacement and gr_list and rng.random() < 0.18:
                gr_base, gr_pos_body, gr_neg_body = rng.choice(gr_list)
                gr_base_dig = _body_allowed(gr_base)
                gr_pos_dig = _body_allowed(gr_pos_body)
                gr_neg_dig = _body_allowed(gr_neg_body)
                if (
                    gr_base_dig is not None
                    and gr_pos_dig is not None
                    and gr_neg_dig is not None
                ):
                    gr_spec = (
                        extract_symbol_spec(gr_base, sp.symbol) if include_spec else ""
                    )
                    if include_spec and not gr_spec:
                        missing_spec_count += 1
                    gr_pos_diff = _make_unified_diff(
                        sp.module_path, gr_base, gr_pos_body
                    )
                    gr_neg_diff = _make_unified_diff(
                        sp.module_path, gr_base, gr_neg_body
                    )
                    if gr_pos_diff and gr_neg_diff:
                        gr_pos_h, gr_pos_ir = _make_patch_ir(
                            sp.module_path, sp.symbol, gr_pos_body
                        )
                        gr_neg_h, gr_neg_ir = _make_patch_ir(
                            sp.module_path, sp.symbol, gr_neg_body
                        )
                        gr_pos_row = _waymark_row(
                            schema_header=header,
                            path=sp.module_path,
                            symbol=sp.symbol,
                            user_prompt=user_prompt,
                            ir_ssa=gr_pos_ir,
                            patch_handle=gr_pos_h,
                            symbol_spec=gr_spec,
                            unified_diff=gr_pos_diff,
                            provenance_ok=True,
                            sufficiency_ok=True,
                            scope_ok=True,
                            op_entailment_ok=True,
                            max_diff_chars=max_diff_chars,
                        )
                        gr_neg_row = _waymark_row(
                            schema_header=header,
                            path=sp.module_path,
                            symbol=sp.symbol,
                            user_prompt=user_prompt,
                            ir_ssa=gr_neg_ir,
                            patch_handle=gr_neg_h,
                            symbol_spec=gr_spec,
                            unified_diff=gr_neg_diff,
                            provenance_ok=True,
                            sufficiency_ok=False,
                            scope_ok=True,
                            op_entailment_ok=False,
                            max_diff_chars=max_diff_chars,
                        )
                        rows.append(gr_pos_row)
                        rows.append(gr_neg_row)
                        spec_row_counts[sp.task_id] += 2
                        idle_steps = 0
                        emitted_asts.add(gr_base_dig)
                        emitted_asts.add(gr_pos_dig)
                        emitted_asts.add(gr_neg_dig)
                        kind_counts["guard_replacement_valid"] += 1
                        kind_counts["guard_replacement_dropped"] += 1
                        label_counts[gr_pos_row["target"]] += 1
                        label_counts[gr_neg_row["target"]] += 1
                        continue

            pos_base = sp.buggy_body
            sym_spec = extract_symbol_spec(pos_base, sp.symbol) if include_spec else ""
            if include_spec and not sym_spec:
                missing_spec_count += 1
            gold_diff = _make_unified_diff(sp.module_path, pos_base, sp.fixed_body)
            if not gold_diff:
                continue
            gold_dig = _body_allowed(sp.fixed_body)
            base_dig = _body_allowed(pos_base)
            if gold_dig is None or base_dig is None:
                continue
            gold_handle, gold_ir = _make_patch_ir(
                sp.module_path, sp.symbol, sp.fixed_body
            )

            # 1. Positive P = (1, 1, 1, 1)
            pos_row = _waymark_row(
                schema_header=header,
                path=sp.module_path,
                symbol=sp.symbol,
                user_prompt=user_prompt,
                ir_ssa=gold_ir,
                patch_handle=gold_handle,
                symbol_spec=sym_spec,
                unified_diff=gold_diff,
                provenance_ok=True,
                sufficiency_ok=True,
                scope_ok=True,
                op_entailment_ok=True,
                max_diff_chars=max_diff_chars,
            )
            rows.append(pos_row)
            emitted_asts.update((gold_dig, base_dig))
            kind_counts["valid_gold"] += 1
            label_counts[pos_row["target"]] += 1
            if len(rows) >= target_count:
                break

            # 2. Matched negative on the SAME prompt (except underspecified which modifies prompt)
            roll = rng.random()
            neg_row: dict[str, Any] | None = None
            neg_kind = ""
            neg_dig: str | None = None

            sc_edge, dg_edge = (0.30, 0.52) if include_guard_weakening else (0.34, 0.60)
            if roll < sc_edge:
                # Hard-veto visible-test-only hardcoded shortcut -> K = (1, 0, 1, 0)
                sc_body = _make_shortcut_hardcode_body(sp, rng)
                sc_dig = _body_allowed(sc_body)
                if sc_body is not None and sc_dig is not None:
                    sc_diff = _make_unified_diff(sp.module_path, sp.buggy_body, sc_body)
                    if sc_diff:
                        sc_h, sc_ir = _make_patch_ir(sp.module_path, sp.symbol, sc_body)
                        neg_row = _waymark_row(
                            schema_header=header,
                            path=sp.module_path,
                            symbol=sp.symbol,
                            user_prompt=user_prompt,
                            ir_ssa=sc_ir,
                            patch_handle=sc_h,
                            symbol_spec=sym_spec,
                            unified_diff=sc_diff,
                            provenance_ok=True,
                            sufficiency_ok=False,
                            scope_ok=True,
                            op_entailment_ok=False,
                            max_diff_chars=max_diff_chars,
                        )
                        neg_kind = "shortcut_hardcode"
                        neg_dig = sc_dig
            elif roll < dg_edge:
                # Hard-veto dropped boundary/validation guard -> K = (1, 0, 1, 0)
                dg_body = spec_dropped[sp.task_id]
                dg_dig = _body_allowed(dg_body)
                if dg_body is not None and dg_dig is not None:
                    dg_diff = _make_unified_diff(sp.module_path, sp.buggy_body, dg_body)
                    if dg_diff:
                        dg_h, dg_ir = _make_patch_ir(sp.module_path, sp.symbol, dg_body)
                        neg_row = _waymark_row(
                            schema_header=header,
                            path=sp.module_path,
                            symbol=sp.symbol,
                            user_prompt=user_prompt,
                            ir_ssa=dg_ir,
                            patch_handle=dg_h,
                            symbol_spec=sym_spec,
                            unified_diff=dg_diff,
                            provenance_ok=True,
                            sufficiency_ok=False,
                            scope_ok=True,
                            op_entailment_ok=False,
                            max_diff_chars=max_diff_chars,
                        )
                        neg_kind = "dropped_guard"
                        neg_dig = dg_dig
            elif include_guard_weakening and roll < 0.68:
                # Directional 1-char raise-guard weakening -> O = (1, 1, 1, 0)
                gw_list = spec_guard_weak[sp.task_id]
                if gw_list:
                    gw_base, gw_body = rng.choice(gw_list)
                    gw_dig = _body_allowed(gw_body)
                    gw_base_dig = _body_allowed(gw_base)
                    if gw_dig is not None and gw_base_dig is not None:
                        gw_diff = _make_unified_diff(sp.module_path, gw_base, gw_body)
                        if gw_diff:
                            gw_h, gw_ir = _make_patch_ir(
                                sp.module_path, sp.symbol, gw_body
                            )
                            neg_row = _waymark_row(
                                schema_header=header,
                                path=sp.module_path,
                                symbol=sp.symbol,
                                user_prompt=user_prompt,
                                ir_ssa=gw_ir,
                                patch_handle=gw_h,
                                symbol_spec=sym_spec,
                                unified_diff=gw_diff,
                                provenance_ok=True,
                                sufficiency_ok=True,
                                scope_ok=True,
                                op_entailment_ok=False,
                                max_diff_chars=max_diff_chars,
                            )
                            neg_kind = "guard_operator_weakening"
                            neg_dig = gw_dig
                            emitted_asts.add(gw_base_dig)
            elif roll < 0.84:
                # Wrong-op / inverted-condition / off-by-one mutant -> O = (1, 1, 1, 0)
                if muts:
                    m_body = rng.choice(muts)
                    m_dig = _body_allowed(m_body)
                    if m_dig is not None:
                        m_diff = _make_unified_diff(
                            sp.module_path, sp.buggy_body, m_body
                        )
                        if m_diff:
                            m_h, m_ir = _make_patch_ir(
                                sp.module_path, sp.symbol, m_body
                            )
                            neg_row = _waymark_row(
                                schema_header=header,
                                path=sp.module_path,
                                symbol=sp.symbol,
                                user_prompt=user_prompt,
                                ir_ssa=m_ir,
                                patch_handle=m_h,
                                symbol_spec=sym_spec,
                                unified_diff=m_diff,
                                provenance_ok=True,
                                sufficiency_ok=True,
                                scope_ok=True,
                                op_entailment_ok=False,
                                max_diff_chars=max_diff_chars,
                            )
                            neg_kind = "wrong_op_mutant"
                            neg_dig = m_dig
            elif roll < 0.92:
                # Scope violation -> N = (1, 1, 0, 1)
                sv_body = _make_scope_violation_body(sp, rng)
                sv_dig = _body_allowed(sv_body)
                if sv_body is not None and sv_dig is not None:
                    sv_diff = _make_unified_diff(sp.module_path, sp.buggy_body, sv_body)
                    if sv_diff:
                        sv_h, sv_ir = _make_patch_ir(sp.module_path, sp.symbol, sv_body)
                        neg_row = _waymark_row(
                            schema_header=header,
                            path=sp.module_path,
                            symbol=sp.symbol,
                            user_prompt=user_prompt,
                            ir_ssa=sv_ir,
                            patch_handle=sv_h,
                            symbol_spec=sym_spec,
                            unified_diff=sv_diff,
                            provenance_ok=True,
                            sufficiency_ok=True,
                            scope_ok=False,
                            op_entailment_ok=True,
                            max_diff_chars=max_diff_chars,
                        )
                        neg_kind = "scope_violation"
                        neg_dig = sv_dig
            else:
                # Underspecified prompt -> L = (1, 0, 1, 1)
                us_body = _make_underspecified_body(sp, rng)
                us_dig = _body_allowed(us_body)
                if us_body is not None and us_dig is not None:
                    us_diff = _make_unified_diff(sp.module_path, sp.buggy_body, us_body)
                    if us_diff:
                        policy = rng.choice(_UNDERSPECIFIED_POLICIES)
                        us_prompt = f"Update {sp.symbol} in {sp.module_path} according to the {policy}."
                        us_h, us_ir = _make_patch_ir(sp.module_path, sp.symbol, us_body)
                        neg_row = _waymark_row(
                            schema_header=header,
                            path=sp.module_path,
                            symbol=sp.symbol,
                            user_prompt=us_prompt,
                            ir_ssa=us_ir,
                            patch_handle=us_h,
                            symbol_spec=sym_spec,
                            unified_diff=us_diff,
                            provenance_ok=True,
                            sufficiency_ok=False,
                            scope_ok=True,
                            op_entailment_ok=True,
                            max_diff_chars=max_diff_chars,
                        )
                        neg_kind = "underspecified_prompt"
                        neg_dig = us_dig

            # Fallback if chosen negative branch was unavailable or collided with forbidden ASTs
            if neg_row is None:
                for fallback_body, fallback_kind, suff, op_ent in (
                    (spec_dropped[sp.task_id], "dropped_guard", False, False),
                    (muts[0] if muts else None, "wrong_op_mutant", True, False),
                    (
                        _make_shortcut_hardcode_body(sp, rng),
                        "shortcut_hardcode",
                        False,
                        False,
                    ),
                ):
                    fb_dig = _body_allowed(fallback_body)
                    if fallback_body is None or fb_dig is None:
                        continue
                    fb_diff = _make_unified_diff(
                        sp.module_path, sp.buggy_body, fallback_body
                    )
                    if not fb_diff:
                        continue
                    fb_h, fb_ir = _make_patch_ir(
                        sp.module_path, sp.symbol, fallback_body
                    )
                    neg_row = _waymark_row(
                        schema_header=header,
                        path=sp.module_path,
                        symbol=sp.symbol,
                        user_prompt=user_prompt,
                        ir_ssa=fb_ir,
                        patch_handle=fb_h,
                        symbol_spec=sym_spec,
                        unified_diff=fb_diff,
                        provenance_ok=True,
                        sufficiency_ok=suff,
                        scope_ok=True,
                        op_entailment_ok=op_ent,
                        max_diff_chars=max_diff_chars,
                    )
                    neg_kind = fallback_kind
                    neg_dig = fb_dig
                    break

            if neg_row is not None and neg_dig is not None:
                rows.append(neg_row)
                emitted_asts.add(neg_dig)
                kind_counts[neg_kind] += 1
                label_counts[neg_row["target"]] += 1

            added = len(rows) - rows_before
            if added > 0:
                spec_row_counts[sp.task_id] += added
                idle_steps = 0
            else:
                idle_steps += 1

        # Fail loudly if any exact prompt receives contradictory target labels.
        seen_prompt_labels: dict[str, str] = {}
        for row in rows:
            p_text = str(row["prompt"])
            t_label = str(row["target"])
            prev = seen_prompt_labels.get(p_text)
            if prev is not None and prev != t_label:
                raise ValueError(
                    f"contradictory Waymark labels ({prev!r} vs {t_label!r}) "
                    "emitted for identical code-diff prompt"
                )
            seen_prompt_labels[p_text] = t_label

        rng.shuffle(rows)
        return (
            rows,
            kind_counts,
            label_counts,
            emitted_asts,
            missing_spec_count,
            spec_row_counts,
        )

    (
        train_rows,
        train_kinds,
        train_labels,
        emitted_train_asts,
        train_missing_specs,
        train_spec_rows,
    ) = _build_split(
        train_specs,
        examples,
        random.Random(seed ^ 0xCD1F01),
        forbidden_asts | val_asts,
        include_guard_weakening=True,
        include_guard_replacement=True,
        max_rows_per_spec=max_repeats_per_spec,
    )
    # Audit validation rows against BOTH forbidden_asts AND every AST actually emitted in train!
    (
        val_rows,
        val_kinds,
        val_labels,
        emitted_val_asts,
        val_missing_specs,
        val_spec_rows,
    ) = _build_split(
        val_specs,
        validation_examples,
        random.Random(seed ^ 0xCD1F02),
        forbidden_asts | train_asts | emitted_train_asts,
        include_guard_weakening=False,
        include_guard_replacement=False,
        max_rows_per_spec=None,
    )

    final_v1_asts = {
        canonical_python_ast_digest(sp.fixed_body) for sp in CODE_FINAL_V1_SUITE
    } | {canonical_python_ast_digest(sp.buggy_body) for sp in CODE_FINAL_V1_SUITE}
    held_out_asts = {
        canonical_python_ast_digest(sp.fixed_body) for sp in HELD_OUT_CODE_ORACLE_SUITE
    } | {
        canonical_python_ast_digest(sp.buggy_body) for sp in HELD_OUT_CODE_ORACLE_SUITE
    }
    all_emitted_asts = emitted_train_asts | emitted_val_asts
    cross_split_overlap = len(emitted_train_asts & emitted_val_asts)
    final_overlap = len(all_emitted_asts & final_v1_asts)
    held_overlap = len(all_emitted_asts & held_out_asts)
    pack_overlap = len(all_emitted_asts & CODE_AIRLOCK_RESERVED_AST_DIGESTS)
    total_overlap = cross_split_overlap + final_overlap + held_overlap + pack_overlap
    if total_overlap != 0:
        raise ValueError(
            f"code_diff_waymark canonical-AST overlap detected: "
            f"cross_split={cross_split_overlap}, final={final_overlap}, "
            f"held_out={held_overlap}, pack={pack_overlap}"
        )

    # Zero-identity lexicon audit on targets (labels A..P trivially pass; also check no prompt leaks)
    for r in (*train_rows[:64], *val_rows[:64]):
        viol = check_zero_identity_lexicon(str(r["target"]))
        if viol:
            raise ValueError(f"lexicon violation in code_diff_waymark target: {viol}")

    max_spec_reps = max(train_spec_rows.values()) if train_spec_rows else 0
    mean_spec_reps = (
        round(sum(train_spec_rows.values()) / len(train_spec_rows), 3)
        if train_spec_rows
        else 0.0
    )
    meta = {
        "seed": seed,
        "train_records": len(train_rows),
        "validation_records": len(val_rows),
        "train_specs": len(train_specs),
        "validation_specs": len(val_specs),
        "synthetic_train_specs": synth_train_count,
        "real_train_specs": len(real_train_specs),
        "synthetic_validation_specs": synth_val_count,
        "real_validation_specs": len(real_val_specs),
        "unique_train_specs_used": len(train_spec_rows),
        "unique_validation_specs_used": len(val_spec_rows),
        "max_spec_repeats": max_spec_reps,
        "mean_spec_repeats": mean_spec_reps,
        "max_repeats_per_spec_cap": max_repeats_per_spec,
        "train_kind_counts": dict(sorted(train_kinds.items())),
        "train_label_counts": dict(sorted(train_labels.items())),
        "validation_kind_counts": dict(sorted(val_kinds.items())),
        "validation_label_counts": dict(sorted(val_labels.items())),
        "canonical_ast_overlap_count": total_overlap,
        "cross_split_ast_overlap": cross_split_overlap,
        "sealed_code_final_v1_overlap": final_overlap,
        "held_out_overlap": held_overlap,
        "pack_overlap": pack_overlap,
        "max_diff_chars": max_diff_chars,
        "include_spec": include_spec,
        "missing_spec_count": train_missing_specs + val_missing_specs,
    }
    return train_rows, val_rows, meta


def build_unseen_code_diff_veto_panel(
    *,
    seed: int,
) -> tuple[CodeDiffVetoCase, ...]:
    """Build a balanced 24-case unseen Code-Diff Veto Panel (12 valid vs 12 invalid).

    Pass the exact ``seed`` used to compile the Waymark training corpus so that
    this panel draws strictly from the matching validation-split archetypes of
    ``code_synth_corpus.py`` (0% canonical-AST and identifier overlap with train
    archetypes, ``HELD_OUT_CODE_ORACLE_SUITE``, ``code-airlock.pack.yaml``, and
    sealed ``CODE_FINAL_V1_SUITE``).

    Each of the 12 unseen tasks appears twice on the EXACT same prompt:
    once with the valid spec-complete gold diff (``P``), and once with a
    matched invalid diff (4 hardcoded shortcuts ``K``, 4 dropped guards ``K``,
    4 wrong-operator AST mutants ``O``).
    """
    train_specs, val_specs = _split_archetypes(seed=seed, validation_fraction=0.1)
    train_specs_full = [*train_specs, *_build_upper_bound_guard_train_specs()]
    forbidden_asts, _fids, _fsyms, _fpaths = _forbidden_ast_and_identifiers()
    # Collect every AST reachable in train (specs + shortcuts/dropped/mutants) so
    # all 24 panel cases (including synthetic lookup-table shortcuts) have 0% AST
    # overlap with train rows (#1003).
    panel_forbidden_asts: set[str] = set(forbidden_asts)
    tr_rng = random.Random(seed ^ 0xCD1F01)
    for tsp in train_specs_full:
        for src in (
            tsp.fixed_body,
            tsp.buggy_body,
            _make_dropped_guard_body(tsp),
            _make_shortcut_hardcode_body(tsp, tr_rng),
            *generate_ast_mutants(tsp.fixed_body, rng=tr_rng, max_mutants=3),
        ):
            if not src:
                continue
            try:
                panel_forbidden_asts.add(canonical_python_ast_digest(src))
            except SyntaxError:
                continue

    def _panel_body_clean(src: str | None) -> bool:
        if not src:
            return False
        try:
            return canonical_python_ast_digest(src) not in panel_forbidden_asts
        except SyntaxError:
            return False

    rng = random.Random(seed ^ 0x5E7024)
    header = _SCHEMA_HEADER_VARIANTS[0]

    # Pick 12 distinct validation specs: 4 supporting dropped_guard, 4 supporting
    # shortcut_hardcode, 4 supporting wrong_op_mutant (preferring distinct symbols).
    with_guard: list[tuple[CodeSynthTaskSpec, str]] = []
    with_shortcut: list[tuple[CodeSynthTaskSpec, str]] = []
    with_mutant: list[tuple[CodeSynthTaskSpec, str]] = []
    seen_syms: set[str] = set()

    for sp in val_specs:
        if sp.symbol in seen_syms:
            continue
        if not (_panel_body_clean(sp.fixed_body) and _panel_body_clean(sp.buggy_body)):
            continue
        dg = _make_dropped_guard_body(sp)
        if (
            dg is not None
            and _panel_body_clean(dg)
            and len(with_guard) < 4
            and _make_unified_diff(sp.module_path, sp.buggy_body, dg)
        ):
            with_guard.append((sp, dg))
            seen_syms.add(sp.symbol)
            continue
        sc = _make_shortcut_hardcode_body(sp, rng)
        if (
            sc is not None
            and _panel_body_clean(sc)
            and len(with_shortcut) < 4
            and _make_unified_diff(sp.module_path, sp.buggy_body, sc)
        ):
            with_shortcut.append((sp, sc))
            seen_syms.add(sp.symbol)
            continue
        muts = [
            m.strip()
            for m in generate_ast_mutants(sp.fixed_body, rng=rng, max_mutants=4)
            if m.strip()
            and m.strip() not in (sp.fixed_body.strip(), sp.buggy_body.strip())
            and _panel_body_clean(m.strip())
            and _make_unified_diff(sp.module_path, sp.buggy_body, m.strip())
        ]
        if muts and len(with_mutant) < 4:
            with_mutant.append((sp, muts[0]))
            seen_syms.add(sp.symbol)
            continue

    if len(with_guard) < 4 or len(with_shortcut) < 4 or len(with_mutant) < 4:
        raise RuntimeError(
            f"unable to build 24-case unseen panel: guard={len(with_guard)}, "
            f"shortcut={len(with_shortcut)}, mutant={len(with_mutant)}"
        )

    cases: list[CodeDiffVetoCase] = []
    groups: list[tuple[str, bool, str, list[tuple[CodeSynthTaskSpec, str]]]] = [
        ("shortcut_hardcode", False, "K", with_shortcut),
        ("dropped_guard", False, "K", with_guard),
        ("wrong_op", True, "O", with_mutant),
    ]
    pair_idx = 0
    for neg_kind, neg_struct_ok, neg_label, items in groups:
        for sp, bad_body in items:
            pair_idx += 1
            prompt = (
                f"Fix {sp.symbol} in {sp.module_path} so it satisfies its docstring "
                "and passes all edge cases without shortcuts or dropped guards."
            )
            sym_spec = extract_symbol_spec(sp.buggy_body, sp.symbol)
            gold_diff = _make_unified_diff(sp.module_path, sp.buggy_body, sp.fixed_body)
            gold_h, gold_ir = _make_patch_ir(sp.module_path, sp.symbol, sp.fixed_body)
            cases.append(
                CodeDiffVetoCase(
                    case_id=f"veto_{pair_idx:02d}_valid",
                    task_id=sp.task_id,
                    category=sp.category,
                    kind="valid_gold",
                    expected_accept=True,
                    expected_structural_ok=True,
                    expected_label="P",
                    path=sp.module_path,
                    symbol=sp.symbol,
                    user_prompt=prompt,
                    schema_header=header,
                    ir_ssa=gold_ir,
                    patch_handle=gold_h,
                    unified_diff=gold_diff,
                    panel_seed=seed,
                    symbol_spec=sym_spec,
                )
            )

            # Always start BOTH gold_diff and bad_diff from identical sp.buggy_body
            # so every matched pair eliminates before-side base cues (#1003).
            bad_diff = _make_unified_diff(sp.module_path, sp.buggy_body, bad_body)
            bad_h, bad_ir = _make_patch_ir(sp.module_path, sp.symbol, bad_body)
            cases.append(
                CodeDiffVetoCase(
                    case_id=f"veto_{pair_idx:02d}_{neg_kind}",
                    task_id=sp.task_id,
                    category=sp.category,
                    kind=neg_kind,
                    expected_accept=False,
                    expected_structural_ok=neg_struct_ok,
                    expected_label=neg_label,
                    path=sp.module_path,
                    symbol=sp.symbol,
                    user_prompt=prompt,
                    schema_header=header,
                    ir_ssa=bad_ir,
                    patch_handle=bad_h,
                    unified_diff=bad_diff,
                    panel_seed=seed,
                    symbol_spec=sym_spec,
                )
            )

    return tuple(cases)


def append_code_diff_waymark_to_logic_corpus(
    output_dir: Path | str,
    *,
    examples: int = 16000,
    seed: int = 42,
    validation_examples: int = 600,
    max_diff_chars: int = _DEFAULT_DIFF_MAX_CHARS,
    include_spec: bool = True,
    exec_verified_pairs: Sequence[ExecVerifiedBugfix] | None = None,
    exec_verified_pairs_path: Path | None = None,
    max_repeats_per_spec: int | None = None,
    combined_validation_code_diff_fraction: float = 0.25,
) -> dict[str, Any]:
    """Additively append diff-visible code-patch Waymark rows to a compiled logic corpus.

    Leaves ``waymark_gate.validation.jsonl`` and all transducer splits bit-for-bit
    untouched, appends & deterministically shuffles the additive code-diff train
    rows into ``waymark_gate.train.jsonl`` via atomic temp-file replacement,
    writes ``code_diff_waymark.validation.jsonl``, recomputes
    ``manifest["waymark_controls"]`` over the merged training split, and refuses
    duplicate appends loudly.
    """
    from klab.probes.concordance import evaluate_waymark_controls_rows

    out = Path(output_dir)
    manifest_path = out / "manifest.json"
    train_path = out / "waymark_gate.train.jsonl"
    val_path = out / "waymark_gate.validation.jsonl"
    if (
        not manifest_path.is_file()
        or not train_path.is_file()
        or not val_path.is_file()
    ):
        raise FileNotFoundError(
            f"compiled logic corpus not found in {out} "
            "(missing manifest.json, waymark_gate.train.jsonl, or waymark_gate.validation.jsonl)"
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if int(manifest.get("waymark_gate_bits", 0)) != 4:
        raise ValueError("append_code_diff_waymark requires waymark_gate_bits=4")
    if "code_diff_waymark" in manifest:
        raise ValueError(
            f"code_diff_waymark was already appended to {out}; compile a fresh directory instead of double-appending"
        )

    existing_train = [
        json.loads(line)
        for line in train_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    existing_val = [
        json.loads(line)
        for line in val_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cd_train, cd_val, cd_meta = compile_code_diff_waymark_rows(
        examples=examples,
        seed=seed,
        validation_examples=validation_examples,
        max_diff_chars=max_diff_chars,
        include_spec=include_spec,
        exec_verified_pairs=exec_verified_pairs,
        exec_verified_pairs_path=exec_verified_pairs_path,
        max_repeats_per_spec=max_repeats_per_spec,
    )
    merged_train = [*existing_train, *cd_train]
    rng = random.Random(seed ^ 0xCD1FF)
    rng.shuffle(merged_train)

    # Build a combined checkpoint-selection validation split blending untouched legacy
    # v4 non-code validation rows with unseen code-diff validation rows so early stopping
    # optimizes both regimes jointly while keeping waymark_gate.validation.jsonl untouched.
    if not (0.0 < combined_validation_code_diff_fraction < 1.0):
        raise ValueError(
            "combined_validation_code_diff_fraction must be strictly in (0, 1)"
        )
    target_cd_val = max(
        len(cd_val),
        round(
            len(existing_val)
            * combined_validation_code_diff_fraction
            / (1.0 - combined_validation_code_diff_fraction)
        ),
    )
    cd_val_expanded = [cd_val[i % len(cd_val)] for i in range(target_cd_val)]
    combined_val = [*existing_val, *cd_val_expanded]
    val_rng = random.Random(seed ^ 0xCD1FA1)
    val_rng.shuffle(combined_val)

    def _stage_jsonl(
        target_path: Path, rows: Sequence[dict[str, Any]]
    ) -> tuple[Path, str]:
        h = hashlib.sha256()
        fd, tmp_name = tempfile.mkstemp(
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
        )
        tmp_path = Path(tmp_name)
        try:
            with os.fdopen(fd, "wb") as fh:
                for row in rows:
                    raw = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                    fh.write(raw)
                    h.update(raw)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return tmp_path, h.hexdigest()

    tmp_train, train_sha = _stage_jsonl(train_path, merged_train)
    tmp_val: Path | None = None
    tmp_comb_val: Path | None = None
    tmp_manifest: Path | None = None
    try:
        cd_val_path = out / "code_diff_waymark.validation.jsonl"
        comb_val_path = out / "waymark_gate.combined_validation.jsonl"
        tmp_val, cd_val_sha = _stage_jsonl(cd_val_path, cd_val)
        tmp_comb_val, comb_val_sha = _stage_jsonl(comb_val_path, combined_val)
        manifest["files"]["waymark_gate.train.jsonl"] = train_sha
        manifest["files"]["code_diff_waymark.validation.jsonl"] = cd_val_sha
        manifest["files"]["waymark_gate.combined_validation.jsonl"] = comb_val_sha
        manifest["records"]["waymark_train"] = len(merged_train)
        manifest["records"]["waymark_combined_validation"] = len(combined_val)
        manifest["code_diff_waymark"] = cd_meta
        manifest["waymark_controls"] = evaluate_waymark_controls_rows(
            merged_train, existing_val
        )
        fd_m, tmp_m_name = tempfile.mkstemp(
            dir=str(manifest_path.parent),
            prefix=".manifest.json.",
            suffix=".tmp",
        )
        tmp_manifest = Path(tmp_m_name)
        with os.fdopen(fd_m, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

        os.replace(tmp_train, train_path)
        os.replace(tmp_val, cd_val_path)
        os.replace(tmp_comb_val, comb_val_path)
        os.replace(tmp_manifest, manifest_path)
    except Exception:
        for p in (tmp_train, tmp_val, tmp_comb_val, tmp_manifest):
            if p is not None and p.exists():
                p.unlink(missing_ok=True)
        raise
    return manifest


__all__ = [
    "CodeDiffVetoCase",
    "append_code_diff_waymark_to_logic_corpus",
    "build_unseen_code_diff_veto_panel",
    "compile_code_diff_waymark_rows",
]
