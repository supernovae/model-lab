"""Procedural Multi-Line Python Code Synthesis & Bounded Markov Repair Corpus (Lobe 4).

Compiles verified, strictly zero-identity ``zero_transducer_v1`` training and
validation splits for Lobe 4 across 377 procedural gold variants grouped into
78 archetypes spanning 12 functional categories (split strictly by archetype
with zero canonical-AST overlap across emitted train, validation, held-out,
and reserved pack bodies):

1. Core arithmetic, boundary, unit-scale, sequence/aggregation, and multi-branch
   validation families (26 archetypes, 117 variants).
2. Deep algorithmic families from ``code_synth_algos`` (52 archetypes, 260 variants):
   stateful loops, stack/queue parsers, interval schedules, mapping/graph algorithms,
   multi-term numeric formulas, cache/rate-limiter state machines, and class/helper
   patches.

Row modes per split:
- **Round-0 baseline delta (~45%):** Buggy source + visible tests + 1-line
  ``NormalizedStepFeedback`` assertion delta + truthful prompt -> fixed ``<|patch|>``.
- **Bounded Markov repair with failed attempt (~33%):** Buggy source + visible
  tests + prior ``failed_attempt:`` (verified failing AST mutant, verified
  function-body ``ruff F841``, or verified ``SyntaxError``) + matching 1-line
  feedback -> fixed ``<|patch|>``.
- **Novel synthesis (~14%):** Buggy source + visible tests + truthful prompt
  (no feedback line, target fix never pasted) -> fixed ``<|patch|>``.
- **Explicit multi-line spec (~8%):** Exact target body supplied in ``<|ingress|>``
  -> verbatim fenced ``<|patch|>...<|/patch|>`` emission.

Every generated gold body is mechanically checked via ``ast.parse`` and executed
in an isolated namespace against BOTH visible AND hidden oracle assertions,
while every buggy baseline and retained AST mutant is verified to fail at least
one visible assertion. Enforces strict 0% identifier and canonical-AST overlap
with ``code-airlock.pack.yaml`` and the frozen 10-task ``HELD_OUT_CODE_ORACLE_SUITE``.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import itertools
import json
import math
import random
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.corpus.code_synth_algos import (
    ALGORITHMIC_ARCHETYPE_BUILDERS,
    generate_ast_mutants,
    verify_body_with_assertion_delta,
)
from klab.ir.code_airlock import (
    apply_hunk_blocks_to_span,
    build_line_range_hunk_payload,
    build_localized_line_range_hunk_payload,
    build_minimal_hunk_payload,
    classify_python_defect_class,
    extract_fenced_patch_body,
    extract_fenced_patch_or_hunk,
)
from klab.ir.code_synthesizer import (
    format_code_synth_hunk_target,
    format_code_synth_prompt,
    format_code_synth_target,
)
from klab.ir.egress import check_zero_identity_lexicon

# Opaque canonical alpha-renamed AST SHA-256 digests of reserved pack functions
# (seed + fixed variants; enforces 0% structural AST leakage without pack source).
CODE_AIRLOCK_RESERVED_AST_DIGESTS: frozenset[str] = frozenset(
    {
        "0bde6989edae4835",
        "212769257a27daea",
        "292fff0eea6c0a5c",
        "2d37251d7a2f7406",
        "508b366492e5dace",
        "66a44de05283dc5a",
        "67c1dd9f940e5529",
        "8488921af73d95f5",
        "fcaf3a85b542f279",
    }
)
CODE_AIRLOCK_RESERVED_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "pkg",
        "config",
        "pricing",
        "metrics",
        "clamp_discount_pct",
        "apply_discount",
        "compute_total",
        "error_rate",
        "mean_latency_ms",
        "DEFAULT_TAX_RATE",
        "MAX_DISCOUNT_PCT",
    }
)


@dataclass(frozen=True, slots=True)
class CodeSynthTaskSpec:
    """One verified procedural or held-out multi-line Python synthesis task."""

    task_id: str
    category: str
    module_path: str
    test_path: str
    symbol: str
    helper_source: str
    buggy_body: str
    fixed_body: str
    visible_test_source: str
    hidden_oracle_source: str
    intent_prompts: tuple[str, ...]
    repair_feedbacks: tuple[str, ...]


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
    "TypeError": TypeError,
    "ValueError": ValueError,
    "ZeroDivisionError": ZeroDivisionError,
}


def _verify_python_body_against_tests(
    helper_source: str,
    func_body: str,
    test_source: str,
) -> tuple[bool, str]:
    """Compile and execute ``func_body`` + ``test_source`` in an isolated namespace."""
    full_module = (
        f"{helper_source.rstrip()}\n\n{func_body.rstrip()}\n"
        if helper_source.strip()
        else func_body.rstrip() + "\n"
    )
    try:
        ast.parse(full_module)
        ast.parse(test_source)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc}"
    ns: dict[str, Any] = {"__builtins__": _SAFE_BUILTINS, "__name__": "__klab_synth__"}
    try:
        exec(compile(full_module, "<module>", "exec"), ns)  # noqa: S102
        exec(compile(test_source, "<test>", "exec"), ns)  # noqa: S102
        test_fns = [
            fn
            for name, fn in sorted(ns.items())
            if name.startswith("test_") and callable(fn)
        ]
        if not test_fns:
            return False, "no test_ functions found"
        for fn in test_fns:
            fn()
    except Exception as exc:  # noqa: BLE001
        return False, f"{type(exc).__name__}: {exc}"
    return True, "ok"


# ---------------------------------------------------------------------------
# 26 Core Procedural Archetype Builders (117 Core Variants; 78 Archetypes /
# 377 Variants Total with ALGORITHMIC_ARCHETYPE_BUILDERS)
# ---------------------------------------------------------------------------

_FamilyBuilder = Callable[[random.Random, int], CodeSynthTaskSpec]


def _pick_quotes(rng: random.Random) -> tuple[str, str]:
    """Alternate double-quoted and single-quoted string literals (~70% double quotes)."""
    if rng.random() < 0.70:
        return '"', '"""'
    return "'", '"""'


def _fam_pct_reduction(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("core", "lib", "domain", "engine", "ops")
    mods = (
        "rebate",
        "markdown",
        "deduction",
        "allowance",
        "markdown_calc",
        "concession",
    )
    fns = (
        "apply_rebate",
        "net_after_markdown",
        "deduct_allowance",
        "reduced_fee",
        "apply_concession",
        "trimmed_fare",
    )
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    cap = rng.choice([25.0, 40.0, 50.0, 60.0])
    q, dq = _pick_quotes(rng)
    helper = (
        f"MAX_CAP: float = {cap}\n\n"
        "def _bound_pct(p: float) -> float:\n"
        "    return min(max(0.0, float(p)), MAX_CAP)\n"
    )
    buggy = (
        f"def {fn}(amount: float, flat_fee: float, pct: float) -> float:\n"
        f"    {dq}Deduct flat_fee and bounded percentage from amount, floored at 0.0.{dq}\n"
        "    if amount < 0.0 or flat_fee < 0.0:\n"
        f"        raise ValueError({q}amount and flat_fee must be non-negative{q})\n"
        "    after_fee = max(0.0, amount - flat_fee)\n"
        "    bounded = _bound_pct(pct)\n"
        "    return round(after_fee * (1.0 + bounded / 100.0), 2)"
    )
    fixed = buggy.replace("1.0 + bounded / 100.0", "1.0 - bounded / 100.0")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(110.0, 10.0, 20.0) == 80.0\n"
        f"    assert {fn}(220.0, 20.0, {cap + 20.0}) == {round(200.0 * (1.0 - cap / 100.0), 2)}\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(160.0, 10.0, 10.0) == 135.0\n"
        f"    assert {fn}(5.0, 10.0, 10.0) == 0.0\n"
        "    try:\n"
        f"        {fn}(-1.0, 0.0, 10.0)\n"
        "        raise AssertionError('expected ValueError')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"fee_pct_deduct_{idx}",
        category="inverted_arithmetic",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source=helper,
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so the bounded percentage subtracts from after_fee instead of adding to it.",
            f"Repair the inverted sign bug in {fn} so positive percentages reduce after_fee.",
            f"Update {fn} in src/{d}/{m}.py to pass tests/test_{m}.py without removing validation.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 120.0 == 80.0)",
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, ruff: F841 Local variable `tmp` is assigned to but never used)",
        ),
    )


def _fam_surcharge_markup(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("core", "lib", "engine", "finance")
    mods = ("surcharge", "levy", "tariff", "uplift", "adder")
    fns = (
        "apply_surcharge",
        "add_levy",
        "with_tariff",
        "apply_uplift",
        "gross_with_adder",
    )
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(subtotal: float, rate: float = 0.08) -> float:\n"
        f"    {dq}Apply a non-negative fractional surcharge rate.{dq}\n"
        "    if subtotal < 0.0 or rate < 0.0:\n"
        f"        raise ValueError({q}subtotal and rate must be non-negative{q})\n"
        "    return round(subtotal * (1.0 - rate), 2)"
    )
    fixed = buggy.replace("1.0 - rate", "1.0 + rate")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(100.0, 0.10) == 110.0\n"
        f"    assert {fn}(50.0) == 54.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(250.0, 0.05) == 262.5\n"
        f"    assert {fn}(0.0, 0.20) == 0.0\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"surcharge_markup_{idx}",
        category="inverted_arithmetic",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so the surcharge increases subtotal rather than decreasing it.",
            f"Correct the rate sign in {fn} to add the surcharge fraction.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 90.0 == 110.0)",
        ),
    )


def _fam_headroom_diff(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("sysops", "infra", "runtime", "hw")
    mods = ("breaker", "pool", "buffer", "channel", "valve", "busbar")
    fns = (
        "remaining_headroom",
        "spare_budget",
        "available_slack",
        "net_clearance",
        "free_margin",
        "open_headroom",
    )
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(limit_val: float, current_val: float) -> float:\n"
        f"    {dq}Return remaining non-negative headroom below limit_val.{dq}\n"
        "    if limit_val < 0.0 or current_val < 0.0:\n"
        f"        raise ValueError({q}inputs must be non-negative{q})\n"
        "    return round(max(0.0, current_val - limit_val), 3)"
    )
    fixed = buggy.replace("current_val - limit_val", "limit_val - current_val")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(100.0, 62.5) == 37.5\n"
        f"    assert {fn}(50.0, 75.0) == 0.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(20.0, 20.0) == 0.0\n"
        f"    assert {fn}(12.5, 4.25) == 8.25\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"headroom_diff_{idx}",
        category="inverted_arithmetic",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix operand order in {fn} so it returns limit_val minus current_val clamped at 0.0.",
            f"Repair {fn} in src/{d}/{m}.py: headroom should be positive when current_val is below limit_val.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 0.0 == 37.5)",
        ),
    )


def _fam_ratio_float_guard(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("stats", "monitor", "probes", "audit")
    mods = ("rates", "ratios", "yields", "hits", "success", "rejects")
    fns = (
        "failure_ratio",
        "hit_rate",
        "yield_fraction",
        "drop_ratio",
        "miss_rate",
        "pass_ratio",
    )
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(hits: int, total: int) -> float:\n"
        f"    {dq}Return hits / total rounded to 4 decimals (0.0 when total <= 0).{dq}\n"
        "    if hits < 0:\n"
        f"        raise ValueError({q}hits must be non-negative{q})\n"
        "    if total <= 0:\n"
        "        return 1.0\n"
        "    return round(total / hits, 4)"
    )
    fixed = (
        f"def {fn}(hits: int, total: int) -> float:\n"
        f"    {dq}Return hits / total rounded to 4 decimals (0.0 when total <= 0).{dq}\n"
        "    if hits < 0:\n"
        f"        raise ValueError({q}hits must be non-negative{q})\n"
        "    if total <= 0:\n"
        "        return 0.0\n"
        "    return round(float(hits) / float(total), 4)"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(3, 100) == 0.03\n"
        f"    assert {fn}(0, 0) == 0.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(0, 50) == 0.0\n"
        f"    assert {fn}(1, 8) == 0.125\n"
        "    try:\n"
        f"        {fn}(-2, 10)\n"
        "        raise AssertionError('expected ValueError')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"ratio_guard_{idx}",
        category="inverted_arithmetic",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so it returns 0.0 when total <= 0 and divides hits by total.",
            f"Repair the inverted division and zero-total fallback in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 33.3333 == 0.03)",
        ),
    )


def _fam_clamp_bounds(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("core", "ctrl", "waveform", "limits")
    mods = ("bounds", "clip", "guard", "range_cap", "saturate")
    fns = ("clamp_value", "clip_level", "bound_signal", "cap_setting", "saturate_pct")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    lo = rng.choice([0.0, 1.0, 5.0])
    hi = rng.choice([50.0, 100.0, 250.0])
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(val: float, low: float = {lo}, high: float = {hi}) -> float:\n"
        f"    {dq}Clamp val into [low, high].{dq}\n"
        "    if low > high:\n"
        f"        raise ValueError({q}low must not exceed high{q})\n"
        "    if val > low:\n"
        "        return float(low)\n"
        "    if val < high:\n"
        "        return float(high)\n"
        "    return float(val)"
    )
    fixed = (
        f"def {fn}(val: float, low: float = {lo}, high: float = {hi}) -> float:\n"
        f"    {dq}Clamp val into [low, high].{dq}\n"
        "    if low > high:\n"
        f"        raise ValueError({q}low must not exceed high{q})\n"
        "    if val < low:\n"
        "        return float(low)\n"
        "    if val > high:\n"
        "        return float(high)\n"
        "    return float(val)"
    )
    mid = round((lo + hi) / 2.0, 1)
    vis_t = (
        f"def test_{fn}_bounds() -> None:\n"
        f"    assert {fn}({lo - 10.0}) == {lo}\n"
        f"    assert {fn}({hi + 25.0}) == {hi}\n"
        f"    assert {fn}({mid}) == {mid}\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}({lo}) == {lo}\n"
        f"    assert {fn}({hi}) == {hi}\n"
        f"    assert {fn}(15.0, 10.0, 20.0) == 15.0\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"clamp_bounds_{idx}",
        category="boundary_inequality",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix the reversed comparisons in {fn} so values are clamped inside [low, high].",
            f"Repair {fn} in src/{d}/{m}.py so it returns low when below low and high when above high.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_bounds assert {hi} == {lo})",
        ),
    )


def _fam_unit_scale(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    specs = (
        (
            "src/conv/timing.py",
            "tests/test_timing.py",
            "seconds_to_ms",
            "sec",
            1000.0,
            "/",
            "*",
            2.5,
            2500.0,
            0.25,
            250.0,
        ),
        (
            "src/conv/power.py",
            "tests/test_power.py",
            "kw_to_watts",
            "kw",
            1000.0,
            "/",
            "*",
            1.5,
            1500.0,
            0.05,
            50.0,
        ),
        (
            "src/conv/storage.py",
            "tests/test_storage.py",
            "mb_to_kb",
            "mb",
            1024.0,
            "/",
            "*",
            4.0,
            4096.0,
            0.5,
            512.0,
        ),
        (
            "src/conv/bps.py",
            "tests/test_bps.py",
            "bps_to_ratio",
            "bps",
            10000.0,
            "*",
            "/",
            250.0,
            0.025,
            50.0,
            0.005,
        ),
        (
            "src/conv/voltage.py",
            "tests/test_voltage.py",
            "mv_to_volts",
            "mv",
            1000.0,
            "*",
            "/",
            3300.0,
            3.3,
            500.0,
            0.5,
        ),
        (
            "src/conv/mass.py",
            "tests/test_mass.py",
            "grams_to_kg",
            "grams",
            1000.0,
            "*",
            "/",
            2500.0,
            2.5,
            125.0,
            0.125,
        ),
        (
            "src/conv/freq.py",
            "tests/test_freq.py",
            "khz_to_hz",
            "khz",
            1000.0,
            "/",
            "*",
            3.2,
            3200.0,
            0.4,
            400.0,
        ),
        (
            "src/conv/pct.py",
            "tests/test_pct.py",
            "pct_to_fraction",
            "pct",
            100.0,
            "*",
            "/",
            12.5,
            0.125,
            40.0,
            0.4,
        ),
    )
    mp, tp, fn, arg, factor, bad_op, good_op, x1, y1, x2, y2 = specs[idx % len(specs)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}({arg}: float) -> float:\n"
        f"    {dq}Convert {arg} using scale factor {factor}.{dq}\n"
        f"    if {arg} < 0.0:\n"
        f"        raise ValueError({q}{arg} must be non-negative{q})\n"
        f"    return round({arg} {bad_op} {factor}, 6)"
    )
    fixed = (
        f"def {fn}({arg}: float) -> float:\n"
        f"    {dq}Convert {arg} using scale factor {factor}.{dq}\n"
        f"    if {arg} < 0.0:\n"
        f"        raise ValueError({q}{arg} must be non-negative{q})\n"
        f"    return round({arg} {good_op} {factor}, 6)"
    )
    vis_t = f"def test_{fn}_basic() -> None:\n    assert {fn}({x1}) == {y1}\n"
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}({x2}) == {y2}\n    assert {fn}(0.0) == 0.0\n"
    return CodeSynthTaskSpec(
        task_id=f"unit_scale_{idx}",
        category="unit_scale",
        module_path=mp,
        test_path=tp,
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix the inverted scale operator in {fn} ({mp}) so conversion matches the unit factor.",
            f"Repair {fn} in {mp} to multiply/divide by {factor} in the right direction.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, {mp}, pytest: {tp}::test_{fn}_basic AssertionError: expected {y1})",
        ),
    )


def _fam_arithmetic_mean(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("agg", "series", "summary", "stats")
    mods = ("avg", "samples", "readings", "window_avg", "telemetry_avg")
    fns = ("mean_reading", "average_sample", "series_mean", "compute_mean", "avg_value")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    _, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(values: list[float]) -> float:\n"
        f"    {dq}Return trimmed mean dropping min and max (0.0 if fewer than 3 values).{dq}\n"
        "    if len(values) < 3:\n"
        "        return 0.0\n"
        "    ordered = sorted(values)\n"
        "    middle = ordered[1:-1]\n"
        "    return round(float(sum(middle)) / len(values), 2)"
    )
    fixed = (
        f"def {fn}(values: list[float]) -> float:\n"
        f"    {dq}Return trimmed mean dropping min and max (0.0 if fewer than 3 values).{dq}\n"
        "    if len(values) < 3:\n"
        "        return 0.0\n"
        "    ordered = sorted(values)\n"
        "    middle = ordered[1:-1]\n"
        "    return round(float(sum(middle)) / len(middle), 2)"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1.0, 10.0, 20.0, 100.0]) == 15.0\n"
        f"    assert {fn}([5.0, 10.0]) == 0.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([]) == 0.0\n"
        f"    assert {fn}([2.0, 4.0, 6.0, 8.0, 50.0]) == 6.0\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"trimmed_mean_{idx}",
        category="aggregation_state",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so the trimmed mean divides by len(middle) instead of len(values).",
            f"Repair the denominator in {fn} to average only the middle slice after dropping min and max.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 7.5 == 15.0)",
        ),
    )


def _fam_weighted_mean(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("agg", "score", "waveform", "ranking")
    mods = ("weighted", "blend", "combine", "composite")
    fns = ("weighted_avg", "blended_score", "weighted_metric", "combined_mean")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(values: list[float], weights: list[float]) -> float:\n"
        f"    {dq}Return weighted mean rounded to 4 decimals (0.0 if weight sum <= 0).{dq}\n"
        "    if len(values) != len(weights):\n"
        f"        raise ValueError({q}length mismatch{q})\n"
        "    if not values:\n"
        "        return 0.0\n"
        "    return round(sum(values) / len(values), 4)"
    )
    fixed = (
        f"def {fn}(values: list[float], weights: list[float]) -> float:\n"
        f"    {dq}Return weighted mean rounded to 4 decimals (0.0 if weight sum <= 0).{dq}\n"
        "    if len(values) != len(weights):\n"
        f"        raise ValueError({q}length mismatch{q})\n"
        "    total_w = sum(weights)\n"
        "    if total_w <= 0.0:\n"
        "        return 0.0\n"
        "    num = sum(v * w for v, w in zip(values, weights))\n"
        "    return round(float(num) / float(total_w), 4)"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([10.0, 20.0], [1.0, 3.0]) == 17.5\n"
        f"    assert {fn}([], []) == 0.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([4.0, 8.0, 12.0], [2.0, 1.0, 1.0]) == 7.0\n"
        f"    assert {fn}([10.0], [0.0]) == 0.0\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"weighted_mean_{idx}",
        category="aggregation_state",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to compute the weighted average sum(v*w)/sum(w) with zero-weight guard.",
            f"Repair {fn}: it currently ignores weights and computes an unweighted average.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 15.0 == 17.5)",
        ),
    )


def _fam_dedup_order(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("seq", "lists", "clean", "pipe")
    mods = ("dedup", "unique", "distinct", "compact")
    fns = ("unique_ordered", "dedup_preserve", "distinct_items", "stable_unique")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    _, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(items: list[str]) -> list[str]:\n"
        f"    {dq}Deduplicate items while preserving first-seen order.{dq}\n"
        "    return sorted(set(items))"
    )
    fixed = (
        f"def {fn}(items: list[str]) -> list[str]:\n"
        f"    {dq}Deduplicate items while preserving first-seen order.{dq}\n"
        "    seen: set[str] = set()\n"
        "    out: list[str] = []\n"
        "    for item in items:\n"
        "        if item not in seen:\n"
        "            seen.add(item)\n"
        "            out.append(item)\n"
        "    return out"
    )
    vis_t = (
        f"def test_{fn}_order() -> None:\n"
        f"    assert {fn}(['c', 'a', 'c', 'b', 'a']) == ['c', 'a', 'b']\n"
        f"    assert {fn}([]) == []\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(['z', 'm', 'z', 'a', 'm']) == ['z', 'm', 'a']\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"dedup_order_{idx}",
        category="aggregation_state",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so it preserves first-seen order instead of sorting.",
            f"Repair {fn} to remove duplicates while keeping the original input ordering.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_order assert ['a', 'b', 'c'] == ['c', 'a', 'b'])",
        ),
    )


def _fam_filter_threshold(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("pipe", "filter", "selector", "alerts")
    mods = ("thresh", "gate", "screen", "sieve")
    fns = ("above_threshold", "keep_ge", "filter_eligible", "select_passing")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    _, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(scores: list[float], cutoff: float) -> list[float]:\n"
        f"    {dq}Return all scores greater than or equal to cutoff in original order.{dq}\n"
        "    return [s for s in scores if s < cutoff]"
    )
    fixed = (
        f"def {fn}(scores: list[float], cutoff: float) -> list[float]:\n"
        f"    {dq}Return all scores greater than or equal to cutoff in original order.{dq}\n"
        "    return [s for s in scores if s >= cutoff]"
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1.0, 5.0, 3.0, 5.5], 5.0) == [5.0, 5.5]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}([2.0, 2.0, 1.9], 2.0) == [2.0, 2.0]\n"
        f"    assert {fn}([], 1.0) == []\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"filter_thresh_{idx}",
        category="boundary_inequality",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to keep scores >= cutoff (inclusive) instead of < cutoff.",
            f"Repair the predicate polarity in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert [1.0, 3.0] == [5.0, 5.5])",
        ),
    )


def _fam_piecewise_tier(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("rates", "tier", "plan", "quota")
    mods = ("brackets", "tiers", "steps", "bands")
    fns = ("tiered_cost", "bracket_fee", "step_charge", "band_total")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(units: int) -> float:\n"
        f"    {dq}First 10 units cost 2.0 each; units above 10 cost 1.5 each.{dq}\n"
        "    if units < 0:\n"
        f"        raise ValueError({q}units must be non-negative{q})\n"
        "    if units <= 10:\n"
        "        return round(units * 2.0, 2)\n"
        "    return round(units * 1.5, 2)"
    )
    fixed = (
        f"def {fn}(units: int) -> float:\n"
        f"    {dq}First 10 units cost 2.0 each; units above 10 cost 1.5 each.{dq}\n"
        "    if units < 0:\n"
        f"        raise ValueError({q}units must be non-negative{q})\n"
        "    if units <= 10:\n"
        "        return round(units * 2.0, 2)\n"
        "    return round(10 * 2.0 + (units - 10) * 1.5, 2)"
    )
    vis_t = (
        f"def test_{fn}_tiers() -> None:\n"
        f"    assert {fn}(5) == 10.0\n"
        f"    assert {fn}(14) == 26.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(0) == 0.0\n"
        f"    assert {fn}(10) == 20.0\n"
        f"    assert {fn}(20) == 35.0\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"piecewise_tier_{idx}",
        category="multibranch_validation",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so units above 10 pay 2.0 for the first 10 units and 1.5 only for the excess.",
            f"Repair the progressive tier calculation in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_tiers assert 21.0 == 26.0)",
        ),
    )


def _fam_backoff_cap(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("net", "planner", "client", "retry")
    mods = ("delay", "wait", "pace", "throttle")
    fns = ("retry_wait_ms", "compute_delay", "paced_wait", "capped_backoff")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(attempt: int, base_ms: int = 100, cap_ms: int = 1000) -> int:\n"
        f"    {dq}Exponential backoff base_ms * 2**attempt capped at cap_ms.{dq}\n"
        "    if attempt < 0:\n"
        f"        raise ValueError({q}attempt must be non-negative{q})\n"
        "    raw = base_ms * (2 ** attempt)\n"
        "    return max(raw, cap_ms)"
    )
    fixed = buggy.replace("max(raw, cap_ms)", "min(raw, cap_ms)")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(0) == 100\n"
        f"    assert {fn}(2) == 400\n"
        f"    assert {fn}(5) == 1000\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(1, 50, 500) == 100\n"
        f"    assert {fn}(4, 50, 500) == 500\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"backoff_cap_{idx}",
        category="multibranch_validation",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to cap the backoff at cap_ms with min() instead of max().",
            f"Repair the ceiling clamp in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 1000 == 100)",
        ),
    )


def _fam_prefix_sum(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("seq", "mathops", "series", "curve")
    mods = ("cumsum", "running", "accum", "totals")
    fns = ("prefix_totals", "running_sum", "cumulative_vals", "rolling_total")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    _, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(nums: list[int]) -> list[int]:\n"
        f"    {dq}Return cumulative prefix sums of nums.{dq}\n"
        "    acc = 0\n"
        "    out: list[int] = []\n"
        "    for n in nums:\n"
        "        acc = n\n"
        "        out.append(acc)\n"
        "    return out"
    )
    fixed = buggy.replace("acc = n", "acc += n")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1, 2, 3, 4]) == [1, 3, 6, 10]\n"
        f"    assert {fn}([]) == []\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n    assert {fn}([5, -2, 7]) == [5, 3, 10]\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"prefix_sum_{idx}",
        category="aggregation_state",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so acc accumulates with += n instead of overwriting acc.",
            f"Repair the running accumulation in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert [1, 2, 3, 4] == [1, 3, 6, 10])",
        ),
    )


def _fam_top_k_desc(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("rank", "selector", "order", "heap")
    mods = ("topk", "leaders", "highest", "peaks")
    fns = ("top_k_values", "highest_k", "leading_scores", "peak_k")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(vals: list[float], k: int) -> list[float]:\n"
        f"    {dq}Return the k largest values in descending order.{dq}\n"
        "    if k < 0:\n"
        f"        raise ValueError({q}k must be non-negative{q})\n"
        "    return sorted(vals)[:k]"
    )
    fixed = buggy.replace("sorted(vals)[:k]", "sorted(vals, reverse=True)[:k]")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([3.0, 9.0, 1.0, 7.0], 2) == [9.0, 7.0]\n"
        f"    assert {fn}([4.0, 2.0], 0) == []\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}([5.0, 5.0, 2.0], 2) == [5.0, 5.0]\n"
    return CodeSynthTaskSpec(
        task_id=f"top_k_desc_{idx}",
        category="aggregation_state",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to sort in descending order (reverse=True) before slicing [:k].",
            f"Repair {fn}: it currently returns the smallest k values instead of the largest.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert [1.0, 3.0] == [9.0, 7.0])",
        ),
    )


def _fam_slice_page(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("api", "store", "cursor", "view")
    mods = ("pager", "chunk", "slice_view", "batcher")
    fns = ("page_items", "slice_window", "fetch_page", "window_slice")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(rows: list[int], page: int, size: int) -> list[int]:\n"
        f"    {dq}Return 0-indexed page of size elements.{dq}\n"
        "    if page < 0 or size <= 0:\n"
        f"        raise ValueError({q}invalid page or size{q})\n"
        "    start = page * size\n"
        "    return rows[start : start + size - 1]"
    )
    fixed = buggy.replace("start + size - 1", "start + size")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([10, 20, 30, 40, 50], 0, 2) == [10, 20]\n"
        f"    assert {fn}([10, 20, 30, 40, 50], 1, 2) == [30, 40]\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n    assert {fn}([1, 2, 3], 1, 2) == [3]\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"slice_page_{idx}",
        category="boundary_inequality",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix the off-by-one slice end in {fn} (src/{d}/{m}.py) so each page has up to size elements.",
            f"Repair {fn}: the slice drops the last element of every page.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert [10] == [10, 20])",
        ),
    )


def _fam_lerp_polarity(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("geom", "interp", "dsp", "mix")
    mods = ("lerp", "fade", "mixer", "tween")
    fns = ("linear_blend", "interp_value", "mix_endpoints", "tween_scalar")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(start: float, end: float, t: float) -> float:\n"
        f"    {dq}Linearly interpolate from start (t=0) to end (t=1).{dq}\n"
        "    if t < 0.0 or t > 1.0:\n"
        f"        raise ValueError({q}t must lie in [0.0, 1.0]{q})\n"
        "    return round(start * t + end * (1.0 - t), 4)"
    )
    fixed = buggy.replace("start * t + end * (1.0 - t)", "start * (1.0 - t) + end * t")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(10.0, 20.0, 0.25) == 12.5\n"
        f"    assert {fn}(10.0, 20.0, 0.0) == 10.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n    assert {fn}(0.0, 100.0, 1.0) == 100.0\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"lerp_polarity_{idx}",
        category="inverted_arithmetic",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so t=0 returns start and t=1 returns end.",
            f"Repair the swapped interpolation weights in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 17.5 == 12.5)",
        ),
    )


def _fam_temp_convert(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("phys", "env", "climate", "lab")
    mods = ("kelvin", "celsius", "temp_ops", "thermo")
    fns = ("celsius_to_kelvin", "c_to_k", "to_kelvin_scale", "convert_c_to_k")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(temp_c: float) -> float:\n"
        f"    {dq}Convert degrees Celsius to Kelvin.{dq}\n"
        "    if temp_c < -273.15:\n"
        f"        raise ValueError({q}below absolute zero{q})\n"
        "    return round(temp_c - 273.15, 2)"
    )
    fixed = buggy.replace("temp_c - 273.15", "temp_c + 273.15")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(0.0) == 273.15\n"
        f"    assert {fn}(25.0) == 298.15\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}(-273.15) == 0.0\n"
    return CodeSynthTaskSpec(
        task_id=f"temp_convert_{idx}",
        category="unit_scale",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to add 273.15 instead of subtracting it.",
            f"Repair the Kelvin offset sign in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert -273.15 == 273.15)",
        ),
    )


def _fam_safe_dict_fallback(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("cfg", "envmap", "lookup", "opts")
    mods = ("flags", "params", "settings", "defaults")
    fns = ("read_positive", "fetch_positive", "get_positive_opt", "positive_setting")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(mapping: dict[str, float], key: str, default: float = 1.0) -> float:\n"
        f"    {dq}Return mapping[key] if present, else default; reject <= 0 values.{dq}\n"
        "    if default <= 0.0:\n"
        f"        raise ValueError({q}default must be positive{q})\n"
        "    val = mapping[key]\n"
        "    if val <= 0.0:\n"
        f"        raise ValueError({q}value must be positive{q})\n"
        "    return float(val)"
    )
    fixed = buggy.replace("val = mapping[key]", "val = mapping.get(key, default)")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}({{'a': 3.5}}, 'a') == 3.5\n"
        f"    assert {fn}({{'a': 3.5}}, 'missing', 2.0) == 2.0\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}({{}}, 'x', 4.5) == 4.5\n"
    return CodeSynthTaskSpec(
        task_id=f"safe_dict_{idx}",
        category="multibranch_validation",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to fall back to default via mapping.get(key, default) when key is absent.",
            f"Repair the KeyError on missing keys in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic KeyError: 'missing')",
        ),
    )


def _fam_range_inclusive(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("check", "valid", "rules", "policy")
    mods = ("interval", "span", "band", "bounds_chk")
    fns = ("in_closed_range", "within_band", "inside_interval", "check_span")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(x: float, lower: float, upper: float) -> bool:\n"
        f"    {dq}Return True iff lower <= x <= upper.{dq}\n"
        "    if lower > upper:\n"
        f"        raise ValueError({q}lower must not exceed upper{q})\n"
        "    return lower < x < upper"
    )
    fixed = buggy.replace("lower < x < upper", "lower <= x <= upper")
    vis_t = (
        f"def test_{fn}_edges() -> None:\n"
        f"    assert {fn}(0.0, 0.0, 10.0) is True\n"
        f"    assert {fn}(10.0, 0.0, 10.0) is True\n"
        f"    assert {fn}(11.0, 0.0, 10.0) is False\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}(5.0, 5.0, 5.0) is True\n"
    return CodeSynthTaskSpec(
        task_id=f"range_inclusive_{idx}",
        category="boundary_inequality",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so both endpoints lo and hi are included (<=).",
            f"Repair the strict boundary inequalities in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_edges assert False is True)",
        ),
    )


def _fam_compound_growth(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("fin", "model", "proj", "growth")
    mods = ("compound", "accrual", "forecast", "decay")
    fns = ("compound_balance", "accrued_total", "projected_value", "stepped_growth")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(principal: float, rate: float, periods: int) -> float:\n"
        f"    {dq}Return principal * (1 + rate) ** periods rounded to 2 decimals.{dq}\n"
        "    if principal < 0.0 or periods < 0:\n"
        f"        raise ValueError({q}principal and periods must be non-negative{q})\n"
        "    return round(principal * (1.0 + rate * periods), 2)"
    )
    fixed = buggy.replace("(1.0 + rate * periods)", "((1.0 + rate) ** periods)")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(100.0, 0.10, 2) == 121.0\n"
        f"    assert {fn}(100.0, 0.10, 0) == 100.0\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n    assert {fn}(200.0, 0.05, 3) == 231.53\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"compound_growth_{idx}",
        category="inverted_arithmetic",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to use compound exponentiation (1.0 + rate) ** periods instead of simple interest.",
            f"Repair {fn}: multi-period compounding is currently linear.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert 120.0 == 121.0)",
        ),
    )


def _fam_bucket_count(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("hist", "tally", "counts", "bins")
    mods = ("counter", "tally_ops", "freq_map", "histogram")
    fns = ("count_by_tag", "tally_labels", "label_histogram", "freq_counts")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    _, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(tags: list[str]) -> dict[str, int]:\n"
        f"    {dq}Count occurrences of each non-empty stripped tag.{dq}\n"
        "    counts: dict[str, int] = {}\n"
        "    for raw in tags:\n"
        "        key = raw.strip()\n"
        "        if not key:\n"
        "            continue\n"
        "        counts[key] = 1\n"
        "    return counts"
    )
    fixed = buggy.replace("counts[key] = 1", "counts[key] = counts.get(key, 0) + 1")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(['x', 'y', ' x ', '']) == {{'x': 2, 'y': 1}}\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}(['a', 'a', 'a']) == {{'a': 3}}\n"
    return CodeSynthTaskSpec(
        task_id=f"bucket_count_{idx}",
        category="aggregation_state",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so repeated tags increment counts[key] instead of resetting to 1.",
            f"Repair the frequency tally in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert {{'x': 1, 'y': 1}} == {{'x': 2, 'y': 1}})",
        ),
    )


def _fam_type_guard(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("guard", "schema", "validate", "parse")
    mods = ("ports", "ids", "codes", "slots")
    fns = ("validate_port", "check_slot", "parse_index", "normalize_port")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(value: int) -> int:\n"
        f"    {dq}Validate integer port in [1, 65535], rejecting booleans.{dq}\n"
        "    if not isinstance(value, int):\n"
        f"        raise TypeError({q}port must be int{q})\n"
        "    if value < 1 or value > 65535:\n"
        f"        raise ValueError({q}port out of range{q})\n"
        "    return value"
    )
    fixed = buggy.replace(
        "if not isinstance(value, int):",
        "if isinstance(value, bool) or not isinstance(value, int):",
    )
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}(8080) == 8080\n"
        "    try:\n"
        f"        {fn}(True)\n"
        "        raise AssertionError('bool should fail')\n"
        "    except TypeError:\n"
        "        pass\n"
    )
    hid_t = (
        f"def test_{fn}_hidden() -> None:\n"
        f"    assert {fn}(1) == 1\n"
        f"    assert {fn}(65535) == 65535\n"
        "    try:\n"
        f"        {fn}(0)\n"
        "        raise AssertionError('0 should fail')\n"
        "    except ValueError:\n"
        "        pass\n"
    )
    return CodeSynthTaskSpec(
        task_id=f"type_guard_{idx}",
        category="multibranch_validation",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so booleans (True/False) raise TypeError.",
            f"Repair {fn}: Python bool is a subclass of int and currently slips past validation.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic AssertionError: bool should fail)",
        ),
    )


def _fam_running_minmax(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("series", "trend", "track", "envelope")
    mods = ("peaks", "crest", "envelope", "bounds_seq")
    fns = ("running_max", "peak_envelope", "cumulative_high", "max_so_far")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    _, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(xs: list[float]) -> list[float]:\n"
        f"    {dq}Return running maximum at each position.{dq}\n"
        "    if not xs:\n"
        "        return []\n"
        "    best = xs[0]\n"
        "    out: list[float] = []\n"
        "    for v in xs:\n"
        "        if v < best:\n"
        "            best = v\n"
        "        out.append(best)\n"
        "    return out"
    )
    fixed = buggy.replace("if v < best:", "if v > best:")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([2.0, 5.0, 3.0, 8.0]) == [2.0, 5.0, 5.0, 8.0]\n"
        f"    assert {fn}([]) == []\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}([-4.0, -1.0, -3.0]) == [-4.0, -1.0, -1.0]\n"
    return CodeSynthTaskSpec(
        task_id=f"running_max_{idx}",
        category="boundary_inequality",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so it tracks the running maximum (> best) instead of minimum.",
            f"Repair the comparison direction in {fn}.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert [2.0, 2.0, 2.0, 2.0] == [2.0, 5.0, 5.0, 8.0])",
        ),
    )


def _fam_sliding_window_sum(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("win", "stream", "dsp", "waveform")
    mods = ("rolling", "moving", "window_ops", "frames")
    fns = ("window_sums", "rolling_sums", "moving_totals", "frame_sums")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(xs: list[int], width: int) -> list[int]:\n"
        f"    {dq}Return sums of every contiguous slice of length width.{dq}\n"
        "    if width <= 0:\n"
        f"        raise ValueError({q}width must be positive{q})\n"
        "    if width > len(xs):\n"
        "        return []\n"
        "    return [sum(xs[idx : idx + width]) for idx in range(len(xs) - width)]"
    )
    fixed = buggy.replace("range(len(xs) - width)", "range(len(xs) - width + 1)")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1, 2, 3, 4], 2) == [3, 5, 7]\n"
        f"    assert {fn}([5, 6], 2) == [11]\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}([1, 2], 3) == []\n"
    return CodeSynthTaskSpec(
        task_id=f"sliding_sum_{idx}",
        category="boundary_inequality",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix the off-by-one loop bound in {fn} (src/{d}/{m}.py) so the final window is included.",
            f"Repair {fn}: it omits the last contiguous window of length width.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert [3, 5] == [3, 5, 7])",
        ),
    )


def _fam_normalize_dist(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("prob", "norm", "dist", "vector")
    mods = ("simplex", "probs", "normalize", "shares")
    fns = ("normalize_shares", "to_probabilities", "unit_shares", "scale_to_one")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(weights: list[float]) -> list[float]:\n"
        f"    {dq}Normalize non-negative weights to sum to 1.0 (empty -> []).{dq}\n"
        "    if any(w < 0.0 for w in weights):\n"
        f"        raise ValueError({q}weights must be non-negative{q})\n"
        "    total = sum(weights)\n"
        "    if total == 0.0:\n"
        "        return [0.0 for _ in weights]\n"
        "    return [round(w * total, 4) for w in weights]"
    )
    fixed = buggy.replace("w * total", "w / total")
    vis_t = (
        f"def test_{fn}_basic() -> None:\n"
        f"    assert {fn}([1.0, 3.0]) == [0.25, 0.75]\n"
        f"    assert {fn}([0.0, 0.0]) == [0.0, 0.0]\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}([2.0, 2.0, 4.0]) == [0.25, 0.25, 0.5]\n"
    return CodeSynthTaskSpec(
        task_id=f"normalize_dist_{idx}",
        category="inverted_arithmetic",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py to divide each weight by total instead of multiplying.",
            f"Repair normalization in {fn} so shares sum to 1.0.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_basic assert [4.0, 12.0] == [0.25, 0.75])",
        ),
    )


def _fam_optional_fallback(rng: random.Random, idx: int) -> CodeSynthTaskSpec:
    dirs = ("opt", "cfg", "resolve", "merge")
    mods = ("coalesce", "override", "fallback", "resolve_val")
    fns = ("resolve_limit", "effective_cap", "pick_threshold", "coalesce_bound")
    d, m, fn = dirs[idx % len(dirs)], mods[idx % len(mods)], fns[idx % len(fns)]
    q, dq = _pick_quotes(rng)
    buggy = (
        f"def {fn}(override: float | None, baseline: float) -> float:\n"
        f"    {dq}Use override when not None (even if 0.0), else baseline.{dq}\n"
        "    if baseline < 0.0:\n"
        f"        raise ValueError({q}baseline must be non-negative{q})\n"
        "    chosen = override or baseline\n"
        "    if chosen < 0.0:\n"
        f"        raise ValueError({q}effective value must be non-negative{q})\n"
        "    return float(chosen)"
    )
    fixed = buggy.replace(
        "chosen = override or baseline",
        "chosen = baseline if override is None else override",
    )
    vis_t = (
        f"def test_{fn}_zero_override() -> None:\n"
        f"    assert {fn}(0.0, 50.0) == 0.0\n"
        f"    assert {fn}(None, 50.0) == 50.0\n"
    )
    hid_t = f"def test_{fn}_hidden() -> None:\n    assert {fn}(12.5, 50.0) == 12.5\n"
    return CodeSynthTaskSpec(
        task_id=f"optional_fallback_{idx}",
        category="multibranch_validation",
        module_path=f"src/{d}/{m}.py",
        test_path=f"tests/test_{m}.py",
        symbol=fn,
        helper_source="",
        buggy_body=buggy,
        fixed_body=fixed,
        visible_test_source=vis_t,
        hidden_oracle_source=hid_t,
        intent_prompts=(
            f"Fix {fn} in src/{d}/{m}.py so an explicit 0.0 override is honored instead of falling back to baseline.",
            f"Repair the truthiness bug in {fn} by checking override is None explicitly.",
        ),
        repair_feedbacks=(
            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, src/{d}/{m}.py, pytest: tests/test_{m}.py::test_{fn}_zero_override assert 50.0 == 0.0)",
        ),
    )


_FAMILY_BUILDERS: tuple[tuple[str, _FamilyBuilder, int], ...] = (
    ("fee_pct_deduct", _fam_pct_reduction, 6),
    ("surcharge_markup", _fam_surcharge_markup, 5),
    ("headroom_diff", _fam_headroom_diff, 6),
    ("ratio_guard", _fam_ratio_float_guard, 6),
    ("clamp_bounds", _fam_clamp_bounds, 5),
    ("unit_scale", _fam_unit_scale, 8),
    ("trimmed_mean", _fam_arithmetic_mean, 5),
    ("weighted_mean", _fam_weighted_mean, 4),
    ("dedup_order", _fam_dedup_order, 4),
    ("filter_thresh", _fam_filter_threshold, 4),
    ("piecewise_tier", _fam_piecewise_tier, 4),
    ("backoff_cap", _fam_backoff_cap, 4),
    ("prefix_sum", _fam_prefix_sum, 4),
    ("top_k_desc", _fam_top_k_desc, 4),
    ("slice_page", _fam_slice_page, 4),
    ("lerp_polarity", _fam_lerp_polarity, 4),
    ("temp_convert", _fam_temp_convert, 4),
    ("safe_dict", _fam_safe_dict_fallback, 4),
    ("range_inclusive", _fam_range_inclusive, 4),
    ("compound_growth", _fam_compound_growth, 4),
    ("bucket_count", _fam_bucket_count, 4),
    ("type_guard", _fam_type_guard, 4),
    ("running_max", _fam_running_minmax, 4),
    ("sliding_sum", _fam_sliding_window_sum, 4),
    ("normalize_dist", _fam_normalize_dist, 4),
    ("optional_fallback", _fam_optional_fallback, 4),
    *ALGORITHMIC_ARCHETYPE_BUILDERS,
)

_ALGO_ARCHETYPE_NAMES: frozenset[str] = frozenset(
    name for name, _, _ in ALGORITHMIC_ARCHETYPE_BUILDERS
)
_CORE_ARCHETYPE_NAMES: frozenset[str] = frozenset(
    name for name, _, _ in _FAMILY_BUILDERS if name not in _ALGO_ARCHETYPE_NAMES
)

# Total distinct procedural families = 377 variants across 78 archetypes (>= 64 required!).
TRAIN_FAMILY_COUNT: int = sum(n for _, _, n in _FAMILY_BUILDERS)


# ---------------------------------------------------------------------------
# Strictly Disjoint Held-Out Hidden-Oracle Benchmark Suite (10 Novel Bugs)
# 0% module/symbol/AST overlap with all 377 training/val variants & code-airlock.pack.yaml
# ---------------------------------------------------------------------------

HELD_OUT_CODE_ORACLE_SUITE: tuple[CodeSynthTaskSpec, ...] = (
    CodeSynthTaskSpec(
        task_id="ho_01_jitter_spread",
        category="inverted_arithmetic",
        module_path="src/telemetry/jitter.py",
        test_path="tests/test_jitter.py",
        symbol="jitter_spread",
        helper_source="",
        buggy_body=(
            "def jitter_spread(latencies_ms: list[float]) -> float:\n"
            '    """Return max - min latency spread (0.0 if fewer than 2 samples)."""\n'
            "    if any(v < 0.0 for v in latencies_ms):\n"
            '        raise ValueError("latencies must be non-negative")\n'
            "    if len(latencies_ms) < 2:\n"
            "        return 0.0\n"
            "    return round(min(latencies_ms) - max(latencies_ms), 3)"
        ),
        fixed_body=(
            "def jitter_spread(latencies_ms: list[float]) -> float:\n"
            '    """Return max - min latency spread (0.0 if fewer than 2 samples)."""\n'
            "    if any(v < 0.0 for v in latencies_ms):\n"
            '        raise ValueError("latencies must be non-negative")\n'
            "    if len(latencies_ms) < 2:\n"
            "        return 0.0\n"
            "    return round(max(latencies_ms) - min(latencies_ms), 3)"
        ),
        visible_test_source=(
            "from telemetry.jitter import jitter_spread\n\n"
            "def test_jitter_basic() -> None:\n"
            "    assert jitter_spread([12.0, 18.5, 14.0]) == 6.5\n"
            "    assert jitter_spread([5.0]) == 0.0\n"
        ),
        hidden_oracle_source=(
            "from telemetry.jitter import jitter_spread\n\n"
            "def test_jitter_oracle() -> None:\n"
            "    assert jitter_spread([2.25, 9.75, 4.0]) == 7.5\n"
            "    assert jitter_spread([]) == 0.0\n"
            "    try:\n"
            "        jitter_spread([-1.0, 2.0])\n"
            "        raise AssertionError('expected ValueError')\n"
            "    except ValueError:\n"
            "        pass\n"
        ),
        intent_prompts=(
            "Fix jitter_spread in src/telemetry/jitter.py so it computes max minus min instead of min minus max.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/telemetry/jitter.py, pytest: tests/test_jitter.py::test_jitter_basic assert -6.5 == 6.5)",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_02_run_length_encode",
        category="aggregation_state",
        module_path="src/codec/rle.py",
        test_path="tests/test_rle.py",
        symbol="run_length_encode",
        helper_source="",
        buggy_body=(
            "def run_length_encode(tokens: list[str]) -> list[tuple[str, int]]:\n"
            '    """Collapse consecutive equal tokens into (token, count) pairs."""\n'
            "    if not tokens:\n"
            "        return []\n"
            "    runs: list[tuple[str, int]] = []\n"
            "    cur = tokens[0]\n"
            "    count = 1\n"
            "    for item in tokens[1:]:\n"
            "        if item == cur:\n"
            "            count += 1\n"
            "        else:\n"
            "            runs.append((cur, count))\n"
            "            cur = item\n"
            "            count = 1\n"
            "    return runs"
        ),
        fixed_body=(
            "def run_length_encode(tokens: list[str]) -> list[tuple[str, int]]:\n"
            '    """Collapse consecutive equal tokens into (token, count) pairs."""\n'
            "    if not tokens:\n"
            "        return []\n"
            "    runs: list[tuple[str, int]] = []\n"
            "    cur = tokens[0]\n"
            "    count = 1\n"
            "    for item in tokens[1:]:\n"
            "        if item == cur:\n"
            "            count += 1\n"
            "        else:\n"
            "            runs.append((cur, count))\n"
            "            cur = item\n"
            "            count = 1\n"
            "    runs.append((cur, count))\n"
            "    return runs"
        ),
        visible_test_source=(
            "from codec.rle import run_length_encode\n\n"
            "def test_rle_basic() -> None:\n"
            "    assert run_length_encode(['A', 'A', 'B', 'C', 'C', 'C']) == [('A', 2), ('B', 1), ('C', 3)]\n"
            "    assert run_length_encode([]) == []\n"
        ),
        hidden_oracle_source=(
            "from codec.rle import run_length_encode\n\n"
            "def test_rle_oracle() -> None:\n"
            "    assert run_length_encode(['Z']) == [('Z', 1)]\n"
            "    assert run_length_encode(['X', 'Y', 'X', 'X']) == [('X', 1), ('Y', 1), ('X', 2)]\n"
        ),
        intent_prompts=(
            "Fix run_length_encode in src/codec/rle.py so the final (cur, count) run is appended before returning.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/codec/rle.py, pytest: tests/test_rle.py::test_rle_basic assert [('A', 2), ('B', 1)] == [('A', 2), ('B', 1), ('C', 3)])",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_03_prorated_charge",
        category="inverted_arithmetic",
        module_path="src/billing/prorate.py",
        test_path="tests/test_prorate.py",
        symbol="prorated_charge",
        helper_source="",
        buggy_body=(
            "def prorated_charge(monthly_usd: float, active_days: int, cycle_days: int = 30) -> float:\n"
            '    """Prorate monthly_usd across active_days / cycle_days."""\n'
            "    if monthly_usd < 0.0 or active_days < 0 or cycle_days <= 0:\n"
            '        raise ValueError("invalid proration inputs")\n'
            "    if active_days > cycle_days:\n"
            "        active_days = cycle_days\n"
            "    return round(monthly_usd * (cycle_days / active_days), 2)"
        ),
        fixed_body=(
            "def prorated_charge(monthly_usd: float, active_days: int, cycle_days: int = 30) -> float:\n"
            '    """Prorate monthly_usd across active_days / cycle_days."""\n'
            "    if monthly_usd < 0.0 or active_days < 0 or cycle_days <= 0:\n"
            '        raise ValueError("invalid proration inputs")\n'
            "    if active_days > cycle_days:\n"
            "        active_days = cycle_days\n"
            "    return round(monthly_usd * (float(active_days) / float(cycle_days)), 2)"
        ),
        visible_test_source=(
            "from billing.prorate import prorated_charge\n\n"
            "def test_prorate_basic() -> None:\n"
            "    assert prorated_charge(90.0, 10, 30) == 30.0\n"
            "    assert prorated_charge(60.0, 0, 30) == 0.0\n"
        ),
        hidden_oracle_source=(
            "from billing.prorate import prorated_charge\n\n"
            "def test_prorate_oracle() -> None:\n"
            "    assert prorated_charge(120.0, 15, 30) == 60.0\n"
            "    assert prorated_charge(100.0, 45, 30) == 100.0\n"
        ),
        intent_prompts=(
            "Fix prorated_charge in src/billing/prorate.py so it multiplies by active_days / cycle_days instead of cycle_days / active_days.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/billing/prorate.py, pytest: tests/test_prorate.py::test_prorate_basic assert 270.0 == 30.0)",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_04_merged_interval_span",
        category="aggregation_state",
        module_path="src/schedule/intervals.py",
        test_path="tests/test_intervals.py",
        symbol="merged_interval_span",
        helper_source="",
        buggy_body=(
            "def merged_interval_span(windows: list[tuple[int, int]]) -> int:\n"
            '    """Merge overlapping [start, end] windows and return total covered span."""\n'
            "    if not windows:\n"
            "        return 0\n"
            "    total = 0\n"
            "    for start, end in windows:\n"
            "        if end < start:\n"
            '            raise ValueError("interval end must be >= start")\n'
            "        total += end - start\n"
            "    return total"
        ),
        fixed_body=(
            "def merged_interval_span(windows: list[tuple[int, int]]) -> int:\n"
            '    """Merge overlapping [start, end] windows and return total covered span."""\n'
            "    if not windows:\n"
            "        return 0\n"
            "    for start, end in windows:\n"
            "        if end < start:\n"
            '            raise ValueError("interval end must be >= start")\n'
            "    ordered = sorted(windows)\n"
            "    cur_start, cur_end = ordered[0]\n"
            "    total = 0\n"
            "    for start, end in ordered[1:]:\n"
            "        if start <= cur_end:\n"
            "            if end > cur_end:\n"
            "                cur_end = end\n"
            "        else:\n"
            "            total += cur_end - cur_start\n"
            "            cur_start, cur_end = start, end\n"
            "    total += cur_end - cur_start\n"
            "    return total"
        ),
        visible_test_source=(
            "from schedule.intervals import merged_interval_span\n\n"
            "def test_intervals_basic() -> None:\n"
            "    assert merged_interval_span([(1, 5), (3, 8), (10, 12)]) == 9\n"
            "    assert merged_interval_span([]) == 0\n"
        ),
        hidden_oracle_source=(
            "from schedule.intervals import merged_interval_span\n\n"
            "def test_intervals_oracle() -> None:\n"
            "    assert merged_interval_span([(5, 10), (1, 6), (2, 4)]) == 9\n"
            "    assert merged_interval_span([(0, 2), (2, 5)]) == 5\n"
        ),
        intent_prompts=(
            "Fix merged_interval_span in src/schedule/intervals.py to sort and merge overlapping intervals before summing spans.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/schedule/intervals.py, pytest: tests/test_intervals.py::test_intervals_basic assert 11 == 9)",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_05_backoff_delay_ms",
        category="unit_scale",
        module_path="src/routing/retry.py",
        test_path="tests/test_retry.py",
        symbol="backoff_delay_ms",
        helper_source="",
        buggy_body=(
            "def backoff_delay_ms(base_sec: float, retries: int, max_ms: int = 5000) -> int:\n"
            '    """Convert base_sec * 2**retries into milliseconds capped at max_ms."""\n'
            "    if base_sec < 0.0 or retries < 0:\n"
            '        raise ValueError("base_sec and retries must be non-negative")\n'
            "    ms = int(round((base_sec / 1000.0) * (2 ** retries)))\n"
            "    return min(ms, max_ms)"
        ),
        fixed_body=(
            "def backoff_delay_ms(base_sec: float, retries: int, max_ms: int = 5000) -> int:\n"
            '    """Convert base_sec * 2**retries into milliseconds capped at max_ms."""\n'
            "    if base_sec < 0.0 or retries < 0:\n"
            '        raise ValueError("base_sec and retries must be non-negative")\n'
            "    ms = int(round((base_sec * 1000.0) * (2 ** retries)))\n"
            "    return min(ms, max_ms)"
        ),
        visible_test_source=(
            "from routing.retry import backoff_delay_ms\n\n"
            "def test_retry_basic() -> None:\n"
            "    assert backoff_delay_ms(0.25, 2) == 1000\n"
            "    assert backoff_delay_ms(2.0, 3, 5000) == 5000\n"
        ),
        hidden_oracle_source=(
            "from routing.retry import backoff_delay_ms\n\n"
            "def test_retry_oracle() -> None:\n"
            "    assert backoff_delay_ms(0.5, 0) == 500\n"
            "    assert backoff_delay_ms(0.1, 3) == 800\n"
        ),
        intent_prompts=(
            "Fix backoff_delay_ms in src/routing/retry.py to multiply base_sec by 1000.0 instead of dividing by 1000.0.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/routing/retry.py, pytest: tests/test_retry.py::test_retry_basic assert 0 == 1000)",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_06_eviction_count",
        category="boundary_inequality",
        module_path="src/cache/quota.py",
        test_path="tests/test_quota.py",
        symbol="eviction_count",
        helper_source="",
        buggy_body=(
            "def eviction_count(current_items: int, max_items: int) -> int:\n"
            '    """Return how many items must be evicted to satisfy max_items."""\n'
            "    if current_items < 0 or max_items < 0:\n"
            '        raise ValueError("counts must be non-negative")\n'
            "    if current_items >= max_items:\n"
            "        return 0\n"
            "    return current_items - max_items"
        ),
        fixed_body=(
            "def eviction_count(current_items: int, max_items: int) -> int:\n"
            '    """Return how many items must be evicted to satisfy max_items."""\n'
            "    if current_items < 0 or max_items < 0:\n"
            '        raise ValueError("counts must be non-negative")\n'
            "    if current_items <= max_items:\n"
            "        return 0\n"
            "    return current_items - max_items"
        ),
        visible_test_source=(
            "from cache.quota import eviction_count\n\n"
            "def test_quota_basic() -> None:\n"
            "    assert eviction_count(120, 100) == 20\n"
            "    assert eviction_count(80, 100) == 0\n"
        ),
        hidden_oracle_source=(
            "from cache.quota import eviction_count\n\n"
            "def test_quota_oracle() -> None:\n"
            "    assert eviction_count(100, 100) == 0\n"
            "    assert eviction_count(15, 0) == 15\n"
        ),
        intent_prompts=(
            "Fix eviction_count in src/cache/quota.py so it returns 0 when current_items <= max_items and current_items - max_items otherwise.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/cache/quota.py, pytest: tests/test_quota.py::test_quota_basic assert 0 == 20)",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_07_effective_lux",
        category="inverted_arithmetic",
        module_path="src/optics/exposure.py",
        test_path="tests/test_exposure.py",
        symbol="effective_lux",
        helper_source="",
        buggy_body=(
            "def effective_lux(incident_lux: float, attenuation_pct: float) -> float:\n"
            '    """Apply optical filter attenuation percentage in [0.0, 100.0]."""\n'
            "    if incident_lux < 0.0:\n"
            '        raise ValueError("incident_lux must be non-negative")\n'
            "    if attenuation_pct < 0.0 or attenuation_pct > 100.0:\n"
            '        raise ValueError("attenuation_pct must lie in [0.0, 100.0]")\n'
            "    return round(incident_lux * (1.0 + attenuation_pct / 100.0), 2)"
        ),
        fixed_body=(
            "def effective_lux(incident_lux: float, attenuation_pct: float) -> float:\n"
            '    """Apply optical filter attenuation percentage in [0.0, 100.0]."""\n'
            "    if incident_lux < 0.0:\n"
            '        raise ValueError("incident_lux must be non-negative")\n'
            "    if attenuation_pct < 0.0 or attenuation_pct > 100.0:\n"
            '        raise ValueError("attenuation_pct must lie in [0.0, 100.0]")\n'
            "    return round(incident_lux * (1.0 - attenuation_pct / 100.0), 2)"
        ),
        visible_test_source=(
            "from optics.exposure import effective_lux\n\n"
            "def test_exposure_basic() -> None:\n"
            "    assert effective_lux(1000.0, 25.0) == 750.0\n"
            "    assert effective_lux(400.0, 100.0) == 0.0\n"
        ),
        hidden_oracle_source=(
            "from optics.exposure import effective_lux\n\n"
            "def test_exposure_oracle() -> None:\n"
            "    assert effective_lux(200.0, 0.0) == 200.0\n"
            "    assert effective_lux(500.0, 40.0) == 300.0\n"
        ),
        intent_prompts=(
            "Fix effective_lux in src/optics/exposure.py so attenuation subtracts from incident_lux instead of increasing it.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/optics/exposure.py, pytest: tests/test_exposure.py::test_exposure_basic assert 1250.0 == 750.0)",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_08_hysteresis_trips",
        category="aggregation_state",
        module_path="src/control/latch.py",
        test_path="tests/test_latch.py",
        symbol="hysteresis_trips",
        helper_source="",
        buggy_body=(
            "def hysteresis_trips(readings: list[float], low_thresh: float, high_thresh: float) -> int:\n"
            '    """Count rising alarm trips with hysteresis reset at or below low_thresh."""\n'
            "    if low_thresh >= high_thresh:\n"
            '        raise ValueError("low_thresh must be strictly less than high_thresh")\n'
            "    trips = 0\n"
            "    for val in readings:\n"
            "        if val >= high_thresh:\n"
            "            trips += 1\n"
            "    return trips"
        ),
        fixed_body=(
            "def hysteresis_trips(readings: list[float], low_thresh: float, high_thresh: float) -> int:\n"
            '    """Count rising alarm trips with hysteresis reset at or below low_thresh."""\n'
            "    if low_thresh >= high_thresh:\n"
            '        raise ValueError("low_thresh must be strictly less than high_thresh")\n'
            "    trips = 0\n"
            "    active = False\n"
            "    for val in readings:\n"
            "        if not active and val >= high_thresh:\n"
            "            trips += 1\n"
            "            active = True\n"
            "        elif active and val <= low_thresh:\n"
            "            active = False\n"
            "    return trips"
        ),
        visible_test_source=(
            "from control.latch import hysteresis_trips\n\n"
            "def test_latch_basic() -> None:\n"
            "    assert hysteresis_trips([2.0, 8.0, 9.0, 6.0, 8.5, 3.0, 9.0], 4.0, 8.0) == 2\n"
            "    assert hysteresis_trips([], 4.0, 8.0) == 0\n"
        ),
        hidden_oracle_source=(
            "from control.latch import hysteresis_trips\n\n"
            "def test_latch_oracle() -> None:\n"
            "    assert hysteresis_trips([8.0, 8.0, 4.0, 8.0], 4.0, 8.0) == 2\n"
            "    assert hysteresis_trips([1.0, 7.9, 5.0], 4.0, 8.0) == 0\n"
        ),
        intent_prompts=(
            "Fix hysteresis_trips in src/control/latch.py to latch active once val >= high_thresh and re-arm only after val <= low_thresh.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/control/latch.py, pytest: tests/test_latch.py::test_latch_basic assert 4 == 2)",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_09_balanced_brackets",
        category="aggregation_state",
        module_path="src/parser/brackets.py",
        test_path="tests/test_brackets.py",
        symbol="balanced_brackets",
        helper_source="",
        buggy_body=(
            "def balanced_brackets(expr: str) -> bool:\n"
            '    """Return True iff (), [], and {} brackets in expr are properly nested."""\n'
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    stack: list[str] = []\n"
            "    for ch in expr:\n"
            "        if ch in '([{':\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not stack:\n"
            "                return False\n"
            "            stack.pop()\n"
            "    return True"
        ),
        fixed_body=(
            "def balanced_brackets(expr: str) -> bool:\n"
            '    """Return True iff (), [], and {} brackets in expr are properly nested."""\n'
            "    pairs = {')': '(', ']': '[', '}': '{'}\n"
            "    stack: list[str] = []\n"
            "    for ch in expr:\n"
            "        if ch in '([{':\n"
            "            stack.append(ch)\n"
            "        elif ch in pairs:\n"
            "            if not stack or stack[-1] != pairs[ch]:\n"
            "                return False\n"
            "            stack.pop()\n"
            "    return not stack"
        ),
        visible_test_source=(
            "from parser.brackets import balanced_brackets\n\n"
            "def test_brackets_basic() -> None:\n"
            "    assert balanced_brackets('([a + b] * {c})') is True\n"
            "    assert balanced_brackets('([)]') is False\n"
            "    assert balanced_brackets('(((') is False\n"
        ),
        hidden_oracle_source=(
            "from parser.brackets import balanced_brackets\n\n"
            "def test_brackets_oracle() -> None:\n"
            "    assert balanced_brackets('') is True\n"
            "    assert balanced_brackets('{[()]}') is True\n"
            "    assert balanced_brackets(']') is False\n"
            "    assert balanced_brackets('{[}') is False\n"
        ),
        intent_prompts=(
            "Fix balanced_brackets in src/parser/brackets.py to verify the top of stack matches pairs[ch] and return not stack.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/parser/brackets.py, pytest: tests/test_brackets.py::test_brackets_basic assert True is False)",
        ),
    ),
    CodeSynthTaskSpec(
        task_id="ho_10_peak_count",
        category="boundary_inequality",
        module_path="src/extrema/peaks.py",
        test_path="tests/test_peaks.py",
        symbol="peak_count",
        helper_source="",
        buggy_body=(
            "def peak_count(series: list[float]) -> int:\n"
            '    """Count strict interior local maxima where series[idx-1] < series[idx] > series[idx+1]."""\n'
            "    if len(series) < 3:\n"
            "        return 0\n"
            "    found = 0\n"
            "    for idx in range(1, len(series) - 1):\n"
            "        if series[idx - 1] <= series[idx] >= series[idx + 1]:\n"
            "            found += 1\n"
            "    return found"
        ),
        fixed_body=(
            "def peak_count(series: list[float]) -> int:\n"
            '    """Count strict interior local maxima where series[idx-1] < series[idx] > series[idx+1]."""\n'
            "    if len(series) < 3:\n"
            "        return 0\n"
            "    found = 0\n"
            "    for idx in range(1, len(series) - 1):\n"
            "        if series[idx - 1] < series[idx] > series[idx + 1]:\n"
            "            found += 1\n"
            "    return found"
        ),
        visible_test_source=(
            "from extrema.peaks import peak_count\n\n"
            "def test_peaks_basic() -> None:\n"
            "    assert peak_count([1.0, 4.0, 2.0, 5.0, 5.0, 1.0]) == 1\n"
            "    assert peak_count([1.0, 3.0, 2.0, 6.0, 3.0]) == 2\n"
        ),
        hidden_oracle_source=(
            "from extrema.peaks import peak_count\n\n"
            "def test_peaks_oracle() -> None:\n"
            "    assert peak_count([2.0, 2.0, 2.0]) == 0\n"
            "    assert peak_count([9.0, 1.0]) == 0\n"
            "    assert peak_count([0.0, 2.0, 1.0, 3.0, 0.0, 4.0, 2.0]) == 3\n"
        ),
        intent_prompts=(
            "Fix peak_count in src/extrema/peaks.py so interior local maxima use strict inequalities < and > rather than <= and >=.",
        ),
        repair_feedbacks=(
            "feedback CHECK_FAILED(code.PROPOSE_PATCH, src/extrema/peaks.py, pytest: tests/test_peaks.py::test_peaks_basic assert 3 == 1)",
        ),
    ),
)

_CANON_KEEP_NAMES: frozenset[str] = frozenset(
    {
        "abs",
        "all",
        "any",
        "bool",
        "dict",
        "enumerate",
        "float",
        "int",
        "len",
        "list",
        "max",
        "min",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
        "zip",
        "ValueError",
        "TypeError",
        "KeyError",
        "IndexError",
        "True",
        "False",
        "None",
    }
)


class _CanonicalAstNormalizer(ast.NodeTransformer):
    """Alpha-rename identifiers to v0..vN, strip docstrings/annotations, normalize literals."""

    def __init__(self, initial_map: dict[str, str] | None = None) -> None:
        super().__init__()
        self._var_map: dict[str, str] = dict(initial_map) if initial_map else {}

    def _rename(self, name: str) -> str:
        if name in _CANON_KEEP_NAMES:
            return name
        if name not in self._var_map:
            self._var_map[name] = f"v{len(self._var_map)}"
        return self._var_map[name]

    @staticmethod
    def _strip_docstring(body: list[ast.stmt]) -> list[ast.stmt]:
        if (
            body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            return body[1:]
        return body

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "fn"
        node.returns = None
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = "fn"
        node.returns = None
        node.body = self._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = self._rename(node.arg)
        node.annotation = None
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        visited = self.generic_visit(node)
        assert isinstance(visited, ast.AnnAssign)
        if visited.value is not None:
            return ast.Assign(targets=[visited.target], value=visited.value)
        return visited

    def visit_Name(self, node: ast.Name) -> ast.AST:
        node.id = self._rename(node.id)
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        visited = self.generic_visit(node)
        assert isinstance(visited, ast.UnaryOp)
        if (
            isinstance(visited.op, (ast.USub, ast.UAdd))
            and isinstance(visited.operand, ast.Constant)
            and visited.operand.value == "<NUM>"
        ):
            return ast.Constant(value="<NUM>")
        return visited

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        visited = self.generic_visit(node)
        assert isinstance(visited, ast.BoolOp)
        visited.values = sorted(
            visited.values, key=lambda v: ast.dump(v, include_attributes=False)
        )
        return visited

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool) or node.value is None:
            return node
        if isinstance(node.value, (int, float)):
            return ast.Constant(value="<NUM>")
        if isinstance(node.value, str):
            return ast.Constant(value="<STR>")
        return node


class _CanonicalAstStructuralPrep(ast.NodeTransformer):
    """Single-pass structural canonicalizer (docstrings, annotations, literals) that
    records renamable ``arg``/``Name`` nodes and ``BoolOp`` nodes for zero-reparse
    permutation fingerprinting."""

    def __init__(self) -> None:
        super().__init__()
        self.renamables: list[tuple[ast.arg | ast.Name, str]] = []
        self.boolops: list[ast.BoolOp] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "fn"
        node.returns = None
        node.body = _CanonicalAstNormalizer._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> ast.AST:
        node.name = "fn"
        node.returns = None
        node.body = _CanonicalAstNormalizer._strip_docstring(node.body)
        return self.generic_visit(node)

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.annotation = None
        self.renamables.append((node, node.arg))
        return self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.AST:
        visited = self.generic_visit(node)
        assert isinstance(visited, ast.AnnAssign)
        if visited.value is not None:
            return ast.Assign(targets=[visited.target], value=visited.value)
        return visited

    def visit_Name(self, node: ast.Name) -> ast.AST:
        self.renamables.append((node, node.id))
        return node

    def visit_UnaryOp(self, node: ast.UnaryOp) -> ast.AST:
        visited = self.generic_visit(node)
        assert isinstance(visited, ast.UnaryOp)
        if (
            isinstance(visited.op, (ast.USub, ast.UAdd))
            and isinstance(visited.operand, ast.Constant)
            and visited.operand.value == "<NUM>"
        ):
            return ast.Constant(value="<NUM>")
        return visited

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.AST:
        visited = self.generic_visit(node)
        assert isinstance(visited, ast.BoolOp)
        self.boolops.append(visited)
        return visited

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, bool) or node.value is None:
            return node
        if isinstance(node.value, (int, float)):
            return ast.Constant(value="<NUM>")
        if isinstance(node.value, str):
            return ast.Constant(value="<STR>")
        return node


def canonical_ast_signature(source: str) -> str:
    """Return an alpha-renamed canonical AST dump invariant to renaming and constants."""
    tree = ast.parse(source)
    norm = _CanonicalAstNormalizer().visit(tree)
    return ast.dump(norm, include_attributes=False)


@functools.lru_cache(maxsize=8192)
def canonical_python_ast_digest(source: str) -> str:
    """Return a 16-hex SHA-256 canonical AST fingerprint invariant to parameter permutations."""
    tree = ast.parse(source)
    fn_nodes = [
        n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    arg_names = [a.arg for a in fn_nodes[0].args.args] if len(fn_nodes) == 1 else []
    n_args = len(arg_names)
    can_permute = 1 < n_args <= 4

    prep = _CanonicalAstStructuralPrep()
    tree = prep.visit(tree)

    if not can_permute:
        var_map: dict[str, str] = {n: f"v{idx}" for idx, n in enumerate(arg_names)}
        for node, orig in prep.renamables:
            if orig in _CANON_KEEP_NAMES:
                renamed = orig
            else:
                renamed = var_map.get(orig)
                if renamed is None:
                    renamed = f"v{len(var_map)}"
                    var_map[orig] = renamed
            if isinstance(node, ast.arg):
                node.arg = renamed
            else:
                node.id = renamed
        for bop in prep.boolops:
            bop.values = sorted(
                bop.values, key=lambda v: ast.dump(v, include_attributes=False)
            )
        return hashlib.sha256(
            ast.dump(tree, include_attributes=False).encode("utf-8")
        ).hexdigest()[:16]

    # Single-parse permutation search: pre-assign all non-parameter locals once
    # (their encounter order and v{n_args}.. numbering are invariant across arg
    # permutations because initial_map always seeds all n_args parameter keys).
    arg_index = {n: idx for idx, n in enumerate(arg_names)}
    local_map: dict[str, str] = {}
    next_local = n_args
    param_nodes: list[tuple[ast.arg | ast.Name, int]] = []
    single_fn = len(tree.body) == 1 and isinstance(
        tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
    )
    fn_args_set = {id(a) for a in tree.body[0].args.args} if single_fn else set()

    for node, orig in prep.renamables:
        if orig in _CANON_KEEP_NAMES:
            renamed = orig
        elif orig in arg_index:
            param_nodes.append((node, arg_index[orig]))
            continue
        else:
            renamed = local_map.get(orig)
            if renamed is None:
                renamed = f"v{next_local}"
                next_local += 1
                local_map[orig] = renamed
        if isinstance(node, ast.arg):
            node.arg = renamed
        else:
            node.id = renamed

    # Fast template path when there are no BoolOps, a single top-level FunctionDef,
    # and no parameter name collides with _CANON_KEEP_NAMES: dump the AST ONCE with
    # ASCII sentinel markers and substitute per permutation in microseconds.
    if (
        not prep.boolops
        and single_fn
        and not (set(arg_names) & _CANON_KEEP_NAMES)
        and "__KLAB_PARAM_" not in source
    ):
        assert isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
        for idx, arg_node in enumerate(tree.body[0].args.args):
            arg_node.arg = f"v{idx}"
        for node, p_idx in param_nodes:
            if id(node) in fn_args_set:
                continue
            sentinel = f"__KLAB_PARAM_{p_idx}__"
            if isinstance(node, ast.arg):
                node.arg = sentinel
            else:
                node.id = sentinel
        dumped = ast.dump(tree, include_attributes=False)
        pieces = dumped.split("__KLAB_PARAM_")
        # pieces[0] is the prefix before the first marker; each subsequent piece starts
        # with "<idx>__" followed by the next literal chunk.
        chunk_lits = [pieces[0]]
        slot_indices: list[int] = []
        for tail in pieces[1:]:
            idx_str, lit = tail.split("__", 1)
            slot_indices.append(int(idx_str))
            chunk_lits.append(lit)
        best: str | None = None
        for perm in itertools.permutations(range(n_args)):
            inv = [""] * n_args
            for pos, orig_idx in enumerate(perm):
                inv[orig_idx] = f"v{pos}"
            out_parts = [chunk_lits[0]]
            for s_idx, lit in zip(slot_indices, chunk_lits[1:], strict=True):
                out_parts.append(inv[s_idx])
                out_parts.append(lit)
            d = hashlib.sha256("".join(out_parts).encode("utf-8")).hexdigest()[:16]
            if best is None or d < best:
                best = d
        assert best is not None
        return best

    # General single-parse in-place path (functions with BoolOps or multi-stmt body)
    orig_arg_objs = (
        list(tree.body[0].args.args)
        if single_fn
        and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef))
        else []
    )
    best = None
    for perm in itertools.permutations(range(n_args)):
        if single_fn and isinstance(
            tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)
        ):
            tree.body[0].args.args = [orig_arg_objs[i] for i in perm]
        inv = [""] * n_args
        for pos, orig_idx in enumerate(perm):
            inv[orig_idx] = f"v{pos}"
        for node, p_idx in param_nodes:
            renamed = inv[p_idx]
            if isinstance(node, ast.arg):
                node.arg = renamed
            else:
                node.id = renamed
        for bop in prep.boolops:
            bop.values = sorted(
                bop.values, key=lambda v: ast.dump(v, include_attributes=False)
            )
        d = hashlib.sha256(
            ast.dump(tree, include_attributes=False).encode("utf-8")
        ).hexdigest()[:16]
        if best is None or d < best:
            best = d
    assert best is not None
    return best


def _top_level_package(module_path: str) -> str:
    parts = [p for p in module_path.strip().lstrip("/").split("/") if p]
    if parts and parts[0] == "src":
        parts = parts[1:]
    return parts[0].removesuffix(".py") if parts else ""


def _all_archetype_specs(seed: int) -> list[tuple[str, list[CodeSynthTaskSpec]]]:
    rng = random.Random(seed)
    grouped: list[tuple[str, list[CodeSynthTaskSpec]]] = []
    for name, builder, count in _FAMILY_BUILDERS:
        variants = [builder(rng, idx) for idx in range(count)]
        grouped.append((name, variants))
    return grouped


def _all_family_specs(seed: int) -> list[CodeSynthTaskSpec]:
    return [sp for _name, variants in _all_archetype_specs(seed) for sp in variants]


def _task_identifiers(spec: CodeSynthTaskSpec) -> set[str]:
    out = {spec.symbol}
    mp = Path(spec.module_path)
    out.add(mp.stem)
    for part in mp.parts:
        if part not in ("src", "tests") and not part.endswith(".py"):
            out.add(part)
    return out


def compile_code_synth_corpus(
    output_dir: Path,
    *,
    examples: int = 12000,
    seed: int = 42,
    validation_fraction: float = 0.1,
    lexical_replay_path: Path | None = None,
    lexical_replay_fraction: float = 0.0,
    lexical_replay_max_chars: int = 400,
    core_family_weight: float = 1.0,
    hunk_fraction: float = 0.0,
    hunk_style: str = "line",
    localize_hunks: bool = False,
) -> dict[str, Any]:
    """Compile mechanically verified Lobe 4 multi-line code synthesis & repair corpus."""
    from klab.corpus.logic_compiler import (
        load_zero_identity_replay_records,
        validate_lexical_replay,
    )

    if examples < 100:
        raise ValueError(f"examples must be >= 100, got {examples}")
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be in [0.05, 0.5]")
    if not (
        isinstance(core_family_weight, (int, float))
        and not isinstance(core_family_weight, bool)
        and math.isfinite(float(core_family_weight))
        and float(core_family_weight) > 0.0
    ):
        raise ValueError(
            f"core_family_weight must be a finite positive number, got {core_family_weight!r}"
        )
    if (
        isinstance(hunk_fraction, bool)
        or not isinstance(hunk_fraction, (int, float))
        or not math.isfinite(float(hunk_fraction))
        or not (0.0 <= float(hunk_fraction) <= 1.0)
    ):
        raise ValueError(
            f"hunk_fraction must be a finite number in [0.0, 1.0], got {hunk_fraction!r}"
        )
    if hunk_style not in ("line", "old"):
        raise ValueError(f"hunk_style must be 'line' or 'old', got {hunk_style!r}")
    use_numbered_lines = hunk_style == "line"
    validate_lexical_replay(lexical_replay_path, lexical_replay_fraction)

    grouped_archetypes = _all_archetype_specs(seed)
    all_specs = [sp for _name, variants in grouped_archetypes for sp in variants]

    # 1. Verify zero stdlib-shadowing package names across all specs & held-out suite,
    #    and strict 0% identifier AND canonical-AST overlap with code-airlock.pack.yaml
    #    and HELD_OUT_CODE_ORACLE_SUITE!
    for sp in (*all_specs, *HELD_OUT_CODE_ORACLE_SUITE):
        pkg_top = _top_level_package(sp.module_path)
        if pkg_top in sys.stdlib_module_names:
            raise ValueError(
                f"module_path {sp.module_path!r} ({sp.task_id}) shadows stdlib module {pkg_top!r}"
            )
    held_out_syms = {s.symbol for s in HELD_OUT_CODE_ORACLE_SUITE}
    held_out_paths = {s.module_path for s in HELD_OUT_CODE_ORACLE_SUITE}
    held_out_ast_digests = {
        canonical_python_ast_digest(s.fixed_body): s.task_id
        for s in HELD_OUT_CODE_ORACLE_SUITE
    }
    for sp in all_specs:
        if sp.symbol in CODE_AIRLOCK_RESERVED_IDENTIFIERS or sp.symbol in held_out_syms:
            raise ValueError(f"overlap detected on symbol {sp.symbol!r}")
        if sp.module_path in held_out_paths:
            raise ValueError(f"overlap detected on module_path {sp.module_path!r}")
        if _task_identifiers(sp) & CODE_AIRLOCK_RESERVED_IDENTIFIERS:
            raise ValueError(
                f"overlap detected with code-airlock reserved identifiers: {_task_identifiers(sp) & CODE_AIRLOCK_RESERVED_IDENTIFIERS}"
            )
        sp_digest = canonical_python_ast_digest(sp.fixed_body)
        if sp_digest in held_out_ast_digests:
            raise ValueError(
                f"canonical-AST overlap between {sp.task_id!r} and held-out task "
                f"{held_out_ast_digests[sp_digest]!r}"
            )
        if sp_digest in CODE_AIRLOCK_RESERVED_AST_DIGESTS:
            raise ValueError(
                f"canonical-AST overlap between {sp.task_id!r} and reserved code-airlock "
                f"pack function digest {sp_digest!r}"
            )
        if sp.helper_source.strip():
            for hnode in ast.parse(sp.helper_source).body:
                if isinstance(hnode, ast.FunctionDef):
                    hdig = canonical_python_ast_digest(ast.unparse(hnode))
                    if hdig in CODE_AIRLOCK_RESERVED_AST_DIGESTS:
                        raise ValueError(
                            f"canonical-AST overlap between helper {hnode.name!r} in "
                            f"{sp.task_id!r} and reserved pack digest {hdig!r}"
                        )

    # 2. Mechanically verify every single family spec (buggy FAILS visible; fixed PASSES visible + hidden!)
    for sp in all_specs:
        bug_ok, _ = _verify_python_body_against_tests(
            sp.helper_source, sp.buggy_body, sp.visible_test_source
        )
        if bug_ok:
            raise ValueError(
                f"buggy baseline unexpectedly passed tests for {sp.task_id}"
            )
        vis_ok, vis_err = _verify_python_body_against_tests(
            sp.helper_source, sp.fixed_body, sp.visible_test_source
        )
        if not vis_ok:
            raise ValueError(
                f"gold fix failed visible tests for {sp.task_id}: {vis_err}"
            )
        hid_ok, hid_err = _verify_python_body_against_tests(
            sp.helper_source, sp.fixed_body, sp.hidden_oracle_source
        )
        if not hid_ok:
            raise ValueError(
                f"gold fix failed hidden oracle for {sp.task_id}: {hid_err}"
            )

    # 3. Partition strictly by ARCHETYPE (builder name) so validation tests genuinely
    #    unseen archetypes with 0% canonical-AST overlap against train!
    split_rng = random.Random(seed ^ 0x517CC1B7)
    shuffled_archetypes = list(grouped_archetypes)
    split_rng.shuffle(shuffled_archetypes)
    min_val_archs = 10 if len(shuffled_archetypes) >= 40 else 3
    val_arch_count = max(
        min_val_archs, round(len(shuffled_archetypes) * validation_fraction)
    )
    val_arch_groups = shuffled_archetypes[:val_arch_count]
    train_arch_groups = shuffled_archetypes[val_arch_count:]
    train_archetype_names = sorted(name for name, _ in train_arch_groups)
    val_archetype_names = sorted(name for name, _ in val_arch_groups)
    val_specs = [sp for _name, variants in val_arch_groups for sp in variants]
    train_specs = [sp for _name, variants in train_arch_groups for sp in variants]
    train_core_ids = {
        sp.task_id
        for name, variants in train_arch_groups
        if name in _CORE_ARCHETYPE_NAMES
        for sp in variants
    }

    train_ast_sigs = {canonical_python_ast_digest(sp.fixed_body) for sp in train_specs}
    val_ast_sigs = {canonical_python_ast_digest(sp.fixed_body) for sp in val_specs}
    train_base_sigs = train_ast_sigs | {
        canonical_python_ast_digest(sp.buggy_body) for sp in train_specs
    }
    val_base_sigs = val_ast_sigs | {
        canonical_python_ast_digest(sp.buggy_body) for sp in val_specs
    }
    global_forbidden_sigs = (
        set(held_out_ast_digests) | CODE_AIRLOCK_RESERVED_AST_DIGESTS
    )
    train_val_ast_overlap = train_base_sigs & val_base_sigs
    if train_val_ast_overlap:
        raise ValueError(
            f"canonical-AST overlap between train and validation archetypes "
            f"({len(train_val_ast_overlap)} shared signatures)"
        )
    if (train_base_sigs | val_base_sigs) & global_forbidden_sigs:
        raise ValueError(
            "canonical-AST overlap between baseline/gold bodies and held-out/reserved suites"
        )

    # 4. Mechanical AST-Mutation Bug Factory:
    #    Generate deterministic single- & double-point AST mutants per gold variant,
    #    mechanically execute each against visible tests, drop ANY mutant whose
    #    canonical-AST digest overlaps the opposite split, held-out suite, or reserved
    #    pack functions, and retain verified failing mutants with their exact runtime
    #    1-line NormalizedStepFeedback assertion delta.
    mut_rng = random.Random(seed ^ 0x4D555441)
    verified_baseline: dict[str, tuple[str, str]] = {}
    verified_ast_mutants: dict[str, list[tuple[str, str]]] = {}
    total_verified_ast_mutants = 0
    train_mutant_sigs: set[str] = set()
    val_mutant_sigs: set[str] = set()
    train_ids = {sp.task_id for sp in train_specs}

    for sp in (*train_specs, *val_specs):
        is_train = sp.task_id in train_ids
        base_norm = sp.buggy_body.strip()
        ok_b, _raw_b, fb_b = verify_body_with_assertion_delta(
            sp.helper_source,
            base_norm,
            sp.visible_test_source,
            module_path=sp.module_path,
            test_path=sp.test_path,
        )
        if not ok_b and fb_b:
            verified_baseline[sp.task_id] = (base_norm, fb_b)
        else:
            fb_fallback = (
                sp.repair_feedbacks[0]
                if sp.repair_feedbacks
                else f"feedback CHECK_FAILED(code.PROPOSE_PATCH, {sp.module_path}, pytest: {sp.test_path} AssertionError)"
            )
            verified_baseline[sp.task_id] = (base_norm, fb_fallback)

        forbidden_for_split = (
            global_forbidden_sigs | val_base_sigs | val_mutant_sigs
            if is_train
            else global_forbidden_sigs | train_base_sigs | train_mutant_sigs
        )
        mut_pool: list[tuple[str, str]] = []
        seen_bodies: set[str] = {base_norm}
        for cand_body in generate_ast_mutants(
            sp.fixed_body, rng=mut_rng, max_mutants=6
        ):
            norm_b = cand_body.strip()
            if not norm_b or norm_b in seen_bodies:
                continue
            seen_bodies.add(norm_b)
            cand_dig = canonical_python_ast_digest(norm_b)
            if cand_dig in forbidden_for_split:
                continue
            ok, raw_err, fb_line = verify_body_with_assertion_delta(
                sp.helper_source,
                norm_b,
                sp.visible_test_source,
                module_path=sp.module_path,
                test_path=sp.test_path,
            )
            if not ok and fb_line and "loop iteration limit exceeded" not in raw_err:
                mut_pool.append((norm_b, fb_line))
                if is_train:
                    train_mutant_sigs.add(cand_dig)
                else:
                    val_mutant_sigs.add(cand_dig)
        verified_ast_mutants[sp.task_id] = mut_pool
        total_verified_ast_mutants += len(mut_pool)

    def _neutral_intent(sp: CodeSynthTaskSpec, rng: random.Random) -> str:
        return rng.choice(
            (
                f"Fix {sp.symbol} in {sp.module_path} so it satisfies its docstring and passes all tests.",
                f"Repair the failing logic in {sp.symbol} ({sp.module_path}) based on the tests and feedback.",
                f"Update {sp.symbol} in {sp.module_path} so all visible tests pass while keeping input validation.",
                f"Debug {sp.symbol} in {sp.module_path} to match the expected behavior in its docstring and tests.",
            )
        )

    def _make_lint_or_syntax_attempt(
        sp: CodeSynthTaskSpec,
        rng: random.Random,
        forbidden_sigs: set[str],
    ) -> tuple[str, str]:
        """Build a verified ruff (F841) or SyntaxError failed attempt + exact 1-line feedback."""
        lines = sp.fixed_body.rstrip().splitlines()
        if rng.random() < 0.55:
            # Locate an actual FunctionDef/AsyncFunctionDef body via AST so class-only
            # patches receive a real local variable inside a method (triggering F841),
            # never a class attribute.
            try:
                tree = ast.parse(sp.fixed_body)
                func_nodes = [
                    n
                    for n in ast.walk(tree)
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.body
                ]
            except SyntaxError:
                func_nodes = []
            if func_nodes:
                fn_node = func_nodes[0]
                first_stmt = fn_node.body[0]
                is_doc = (
                    isinstance(first_stmt, ast.Expr)
                    and isinstance(first_stmt.value, ast.Constant)
                    and isinstance(first_stmt.value.value, str)
                )
                target_stmt = (
                    fn_node.body[1]
                    if (is_doc and len(fn_node.body) > 1)
                    else first_stmt
                )
                insert_line = max(1, int(target_stmt.lineno) - 1)
                indent = " " * max(4, int(target_stmt.col_offset))
                body_with_unused = "\n".join(
                    [
                        *lines[:insert_line],
                        f"{indent}unused_tmp = 0",
                        *lines[insert_line:],
                    ]
                )
                try:
                    ast.parse(body_with_unused)
                    if (
                        canonical_python_ast_digest(body_with_unused)
                        not in forbidden_sigs
                    ):
                        fb = (
                            f"feedback CHECK_FAILED(code.PROPOSE_PATCH, {sp.module_path}, "
                            "ruff: F841 Local variable `unused_tmp` is assigned to but never used)"
                        )
                        return body_with_unused, fb
                except SyntaxError:
                    pass

        # Guaranteed SyntaxError verified via ast.parse (never editing inside a string literal).
        candidate_syntax: str | None = None
        for idx in range(len(lines) - 1, 0, -1):
            ln = lines[idx]
            if ")" in ln:
                pos = ln.rfind(")")
                trial = "\n".join(
                    [*lines[:idx], ln[:pos] + ln[pos + 1 :], *lines[idx + 1 :]]
                )
                try:
                    ast.parse(trial)
                except SyntaxError:
                    candidate_syntax = trial
                    break
        if candidate_syntax is None:
            # Append an unclosed parenthesis on a guaranteed code line
            bad_lines = list(lines)
            bad_lines[-1] = bad_lines[-1] + " ("
            candidate_syntax = "\n".join(bad_lines)
        try:
            ast.parse(candidate_syntax)
        except SyntaxError as exc:
            err_msg = exc.msg or "'(' was never closed"
            fb = (
                f"feedback CHECK_FAILED(code.PROPOSE_PATCH, {sp.module_path}, "
                f"syntax: {sp.module_path}: {err_msg})"
            )
            return candidate_syntax, fb
        raise ValueError(
            f"failed to synthesize invalid syntax attempt for {sp.task_id}"
        )

    n_val = max(16, round(examples * validation_fraction))
    n_train = examples - n_val

    mode_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    target_format_counts: Counter[str] = Counter()

    def _build_rows(
        specs: Sequence[CodeSynthTaskSpec],
        count: int,
        rng: random.Random,
        forbidden_sigs: set[str],
        *,
        fmt_rng: random.Random,
        core_ids: set[str] | None = None,
        core_weight: float = 1.0,
    ) -> tuple[list[dict[str, Any]], set[str], int]:
        rows: list[dict[str, Any]] = []
        emitted_sigs: set[str] = set()
        checked_src: set[str] = set()
        if core_ids and core_weight != 1.0:
            # Deterministic water-filling quota allocation: compute exact proportional
            # shares count * w_i / sum(w), clamping any spec below 1 to quota=1 when
            # count >= len(specs) and redistributing the remaining budget proportionally
            # among unclamped specs via largest-remainder. Keeps 100% spec coverage
            # while hitting the exact requested weight ratio whenever feasible.
            raw_weights = [
                float(core_weight) if sp.task_id in core_ids else 1.0 for sp in specs
            ]
            n_specs = len(specs)
            quotas = [0] * n_specs
            if count >= n_specs:
                unclamped = list(range(n_specs))
                rem_budget = count
                while unclamped:
                    w_sum = sum(raw_weights[i] for i in unclamped)
                    to_clamp = [
                        i
                        for i in unclamped
                        if rem_budget * (raw_weights[i] / w_sum) < 1.0
                    ]
                    if not to_clamp:
                        break
                    for i in to_clamp:
                        quotas[i] = 1
                    rem_budget -= len(to_clamp)
                    clamp_set = set(to_clamp)
                    unclamped = [i for i in unclamped if i not in clamp_set]
                if unclamped and rem_budget > 0:
                    w_sum = sum(raw_weights[i] for i in unclamped)
                    exact = {
                        i: rem_budget * (raw_weights[i] / w_sum) for i in unclamped
                    }
                    for i in unclamped:
                        quotas[i] = math.floor(exact[i])
                    leftover = rem_budget - sum(quotas[i] for i in unclamped)
                    order = sorted(
                        unclamped,
                        key=lambda idx: (exact[idx] - quotas[idx], -idx),
                        reverse=True,
                    )
                    for idx in order[:leftover]:
                        quotas[idx] += 1
            else:
                total_w = sum(raw_weights)
                exact_list = [count * (w / total_w) for w in raw_weights]
                quotas = [math.floor(x) for x in exact_list]
                leftover = count - sum(quotas)
                order = sorted(
                    range(n_specs),
                    key=lambda idx: (exact_list[idx] - quotas[idx], -idx),
                    reverse=True,
                )
                for idx in order[:leftover]:
                    quotas[idx] += 1
            chosen_specs = [
                sp for sp, q in zip(specs, quotas, strict=True) for _ in range(q)
            ]
            rng.shuffle(chosen_specs)
        else:
            chosen_specs = [specs[i % len(specs)] for i in range(count)]
        core_row_count = (
            sum(1 for sp in chosen_specs if sp.task_id in core_ids) if core_ids else 0
        )
        for i, sp in enumerate(chosen_specs):
            orig_buggy, orig_delta = verified_baseline[sp.task_id]
            ast_pool = verified_ast_mutants[sp.task_id]

            # 50% natural spec buggy_body (paired with truthful bug-specific sp.intent_prompts);
            # 50% verified AST mutant (paired STRICTLY with neutral truthful intent — NEVER
            # contradicting the mutant's actual bug!).
            use_ast_mutant = bool(ast_pool) and (rng.random() < 0.50)
            if use_ast_mutant:
                base_buggy, base_delta = ast_pool[
                    (i // max(1, len(specs))) % len(ast_pool)
                ]
                truthful_intent = _neutral_intent(sp, rng)
            else:
                base_buggy, base_delta = orig_buggy, orig_delta
                truthful_intent = rng.choice(sp.intent_prompts)

            roll = rng.random()
            failed_attempt: str | None = None
            if roll < 0.45:
                mode = "round0_baseline_delta"
                fb: str | None = base_delta
                intent = truthful_intent
            elif roll < 0.78:
                mode = "markov_repair_with_attempt"
                sub_roll = rng.random()
                if sub_roll < 0.30:
                    failed_attempt, fb = _make_lint_or_syntax_attempt(
                        sp, rng, forbidden_sigs
                    )
                else:
                    all_alts = [
                        m
                        for m in [(orig_buggy, orig_delta), *ast_pool]
                        if m[0] != base_buggy
                    ]
                    if all_alts:
                        failed_attempt, fb = rng.choice(all_alts)
                    else:
                        fb = (
                            rng.choice(sp.repair_feedbacks)
                            if sp.repair_feedbacks
                            else base_delta
                        )
                intent = truthful_intent
            elif roll < 0.92:
                mode = "novel_synthesis"
                fb = None
                intent = truthful_intent
            else:
                mode = "explicit_multiline_spec"
                fb = None
                intent = rng.choice(
                    (
                        f"Patch symbol {sp.symbol} in {sp.module_path} using code with:\n{sp.fixed_body}",
                        f"Update {sp.symbol} in {sp.module_path} with code to:\n{sp.fixed_body}",
                        f"Replace function {sp.symbol} in {sp.module_path} via code:\n{sp.fixed_body}",
                    )
                )

            # Record canonical-AST digests of every parseable body emitted in this row
            if sp.fixed_body not in checked_src:
                checked_src.add(sp.fixed_body)
                emitted_sigs.add(canonical_python_ast_digest(sp.fixed_body))
            if base_buggy not in checked_src:
                checked_src.add(base_buggy)
                emitted_sigs.add(canonical_python_ast_digest(base_buggy))
            if failed_attempt is not None and failed_attempt not in checked_src:
                checked_src.add(failed_attempt)
                try:
                    emitted_sigs.add(canonical_python_ast_digest(failed_attempt))
                except SyntaxError:
                    pass

            prompt = format_code_synth_prompt(
                path=sp.module_path,
                symbol=sp.symbol,
                symbol_source=base_buggy,
                helper_source=sp.helper_source,
                test_excerpt=f"# {sp.test_path}\n{sp.visible_test_source.strip()}",
                feedback_line=fb,
                failed_attempt=failed_attempt,
                user_prompt=intent,
                number_symbol_lines=use_numbered_lines,
            )
            # Consume target-format RNG strictly independently of problem RNG so
            # hunk_fraction never perturbs prompts, mutants, modes, or splits.
            fmt_draw = fmt_rng.random()
            use_hunk = (
                float(hunk_fraction) > 0.0
                and mode != "explicit_multiline_spec"
                and base_buggy.replace("\r\n", "\n").strip()
                != sp.fixed_body.replace("\r\n", "\n").strip()
                and fmt_draw < float(hunk_fraction)
            )
            if use_hunk:
                if hunk_style == "line":
                    if localize_hunks:
                        hunk_inner = build_localized_line_range_hunk_payload(
                            base_buggy,
                            sp.fixed_body,
                            symbol=sp.symbol,
                            defect_class=classify_python_defect_class(
                                base_buggy, sp.fixed_body
                            ),
                        )
                    else:
                        hunk_inner = build_line_range_hunk_payload(
                            base_buggy, sp.fixed_body
                        )
                else:
                    hunk_inner = build_minimal_hunk_payload(
                        base_buggy, sp.fixed_body, context_lines=1
                    )
                target_core = format_code_synth_hunk_target(hunk_inner)
                kind_rt, parsed_hunk = extract_fenced_patch_or_hunk(target_core)
                if kind_rt != "hunk":
                    raise ValueError(f"hunk fence round-trip mismatch on {sp.task_id}")
                applied_rt = apply_hunk_blocks_to_span(base_buggy, parsed_hunk)
                if applied_rt.rstrip("\n") != sp.fixed_body.replace(
                    "\r\n", "\n"
                ).rstrip("\n"):
                    raise ValueError(f"hunk apply round-trip mismatch on {sp.task_id}")
                target_format_counts["hunk"] += 1
            else:
                target_core = format_code_synth_target(sp.fixed_body)
                if extract_fenced_patch_body(target_core) != sp.fixed_body.replace(
                    "\r\n", "\n"
                ):
                    raise ValueError(f"fence round-trip mismatch on {sp.task_id}")
                target_format_counts["patch"] += 1
            lex_viol = check_zero_identity_lexicon(target_core)
            if lex_viol:
                raise ValueError(
                    f"zero-identity violation in target for {sp.task_id}: {lex_viol}"
                )

            mode_counts[mode] += 1
            category_counts[sp.category] += 1
            rows.append(
                {
                    "format_version": 2,
                    "loss_mode": "target_only",
                    "prompt": prompt,
                    "target": f"{target_core}<|end|>\n",
                }
            )
        rng.shuffle(rows)
        return rows, emitted_sigs, core_row_count

    train_forbidden = global_forbidden_sigs | val_base_sigs | val_mutant_sigs
    val_forbidden = global_forbidden_sigs | train_base_sigs | train_mutant_sigs
    train_rows, emitted_train_sigs, core_train_rows = _build_rows(
        train_specs,
        n_train,
        random.Random(seed ^ 0x1111),
        train_forbidden,
        fmt_rng=random.Random(seed ^ 0x5A174855),
        core_ids=train_core_ids,
        core_weight=float(core_family_weight),
    )
    val_rows, emitted_val_sigs, _ = _build_rows(
        val_specs,
        n_val,
        random.Random(seed ^ 0x2222),
        val_forbidden | emitted_train_sigs,
        fmt_rng=random.Random(seed ^ 0x5A174856),
    )
    realized_core_train_share = round(core_train_rows / max(1, len(train_rows)), 6)

    # Audit canonical-AST overlap across EVERY emitted gold, source, and parseable failed_attempt
    emitted_overlap = (
        (emitted_train_sigs & emitted_val_sigs)
        | (emitted_train_sigs & global_forbidden_sigs)
        | (emitted_val_sigs & global_forbidden_sigs)
    )
    if emitted_overlap:
        raise ValueError(
            f"emitted canonical-AST leakage detected ({len(emitted_overlap)} overlapping signatures)"
        )

    replay_records = 0
    replay_unique = 0
    if lexical_replay_fraction > 0.0 and lexical_replay_path is not None:
        replay_count = max(
            1,
            round(
                len(train_rows)
                * lexical_replay_fraction
                / (1.0 - lexical_replay_fraction)
            ),
        )
        replay_rows, replay_unique = load_zero_identity_replay_records(
            Path(lexical_replay_path),
            replay_count,
            seed=seed ^ 0x9999,
            max_chars=lexical_replay_max_chars,
        )
        replay_records = len(replay_rows)
        train_rows.extend(replay_rows)
        mix_rng = random.Random(seed ^ 0x7777)
        mix_rng.shuffle(train_rows)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    def _write(path: Path, rows: list[dict[str, Any]]) -> str:
        h = hashlib.sha256()
        with path.open("wb") as fh:
            for row in rows:
                line = (json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8")
                fh.write(line)
                h.update(line)
        return h.hexdigest()

    files = {
        "code_synth.train.jsonl": _write(
            output_dir / "code_synth.train.jsonl", train_rows
        ),
        "code_synth.validation.jsonl": _write(
            output_dir / "code_synth.validation.jsonl", val_rows
        ),
    }
    synth_train_prompts = {r["prompt"] for r in train_rows if "prompt" in r}
    synth_train_targets = {r["target"] for r in train_rows if "target" in r}
    synth_val_prompts = {r["prompt"] for r in val_rows if "prompt" in r}
    synth_val_targets = {r["target"] for r in val_rows if "target" in r}

    manifest = {
        "format": "klab-code-synth-corpus-v1",
        "seed": seed,
        "examples_requested": examples,
        "total_archetypes": len(grouped_archetypes),
        "train_archetypes": train_archetype_names,
        "validation_archetypes": val_archetype_names,
        "total_families": len(all_specs),
        "train_families": len(train_specs),
        "validation_families": len(val_specs),
        "verified_baselines_total": len(verified_baseline),
        "verified_ast_mutants_total": total_verified_ast_mutants,
        "core_family_weight": float(core_family_weight),
        "realized_core_train_share": realized_core_train_share,
        "canonical_ast_overlap_count": len(emitted_overlap),
        "records": {
            "train": len(train_rows),
            "validation": len(val_rows),
            "lexical_replay": replay_records,
        },
        "uniqueness": {
            "unique_train_prompts": len(synth_train_prompts),
            "unique_train_targets": len(synth_train_targets),
            "unique_validation_prompts": len(synth_val_prompts),
            "unique_validation_targets": len(synth_val_targets),
        },
        "lexical_replay_fraction": lexical_replay_fraction,
        "lexical_replay_unique": replay_unique,
        "hunk_fraction": float(hunk_fraction),
        "hunk_style": hunk_style,
        "localize_hunks": bool(localize_hunks),
        "number_symbol_lines": use_numbered_lines,
        "target_format_counts": dict(sorted(target_format_counts.items())),
        "mode_counts": dict(sorted(mode_counts.items())),
        "category_counts": dict(sorted(category_counts.items())),
        "mechanical_oracle_verified": True,
        "lexicon_violations": 0,
        "files": files,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "CODE_AIRLOCK_RESERVED_AST_DIGESTS",
    "CODE_AIRLOCK_RESERVED_IDENTIFIERS",
    "HELD_OUT_CODE_ORACLE_SUITE",
    "TRAIN_FAMILY_COUNT",
    "CodeSynthTaskSpec",
    "canonical_ast_signature",
    "canonical_python_ast_digest",
    "compile_code_synth_corpus",
    "generate_ast_mutants",
    "verify_body_with_assertion_delta",
]
