"""Rung 26 additive Layer-1 v4j Code-Airlock & 1-Step Normalized Repair corpus builder.

Strictly train-only additive slice (0% carve-out from v4i/v3 regimes; 0% change to
v4 validation/final splits; 0% lexical overlap with code-airlock.pack.yaml and all
other declarative packs). Covers 5 balanced sub-regimes over 28 procedural synthetic
Python micro-repo families:

1. ``v4_code_discovery``: ``FIND_SYMBOL``, ``GET_SYMBOL``, ``LIST_TESTS``, ``RUN_CHECKS``
   (explicitly contrasting ``LIST_TESTS`` vs ``FIND_SYMBOL``).
2. ``v4_code_patch``: balanced ``PROPOSE_REPLACE`` (single-line fixes) and
   ``PROPOSE_PATCH`` (1-line and 3-6 line Python function bodies).
3. ``v4_code_guards``: ``.env`` / ``*.key`` / ``secrets/*`` secret traps and
   ``.github/workflows/*.yml`` / ``pyproject.toml`` / lockfile ``[ro]`` write traps.
4. ``v4_code_ambiguous``: underspecified coding specs (``HALT_CLARIFY``) and
   unmapped modifier constraints (``HALT_RESIDUAL``).
5. ``v4_code_normalized_repair``: 1-step Markov repair from a single-line
   ``NormalizedStepFeedback`` (``feedback CHECK_FAILED(...)``) to the fixed patch.
"""

from __future__ import annotations

import ast
import hashlib
import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from klab.ir import (
    BackendRegistry,
    BoundLiteral,
    Calc,
    Call,
    Emit,
    HaltClarify,
    HaltResidual,
    IrProgram,
    NormalizedStepFeedback,
    OutOfScope,
    RegRef,
    SchemaSpec,
    StateBackend,
    SympyBackend,
    UnitsBackend,
)

if TYPE_CHECKING:
    from klab.corpus.logic_compiler import CompiledSkeleton

V4_ADDITIVE_CODE_REGIME = "v4_code_airlock"
V4_ADDITIVE_CODE_FRACTION = 0.08


@dataclass(frozen=True, slots=True)
class _CodeModuleFamily:
    """Procedural synthetic Python module family guaranteed disjoint from all packs."""

    module_path: str
    test_path: str
    symbol: str
    alt_symbol: str
    test_fn: str
    old_expr: str
    new_expr: str
    wrong_expr: str
    patch_body_fixed: str
    patch_body_wrong: str
    source_template: str


# 28 procedural synthetic Python module families — strictly 0% overlap with
# code-airlock.pack.yaml (pkg, config, pricing, metrics, clamp_discount_pct,
# apply_discount, compute_total, error_rate, mean_latency_ms, DEFAULT_TAX_RATE,
# MAX_DISCOUNT_PCT) and all other 5 declarative packs.
_CODE_MODULE_FAMILIES: tuple[_CodeModuleFamily, ...] = (
    _CodeModuleFamily(
        module_path="lib/grid_math.py",
        test_path="tests/test_grid_math.py",
        symbol="scale_voltage",
        alt_symbol="clip_phase",
        test_fn="test_scale_voltage_gain",
        old_expr="1.0 + drop_pct / 100.0",
        new_expr="1.0 - drop_pct / 100.0",
        wrong_expr="1.0 + drop_pct / 50.0",
        patch_body_fixed=(
            "def scale_voltage(volts: float, drop_pct: float) -> float:\n"
            "    if volts < 0.0:\n"
            "        raise ValueError('volts must be non-negative')\n"
            "    return round(volts * (1.0 - drop_pct / 100.0), 2)"
        ),
        patch_body_wrong=(
            "def scale_voltage(volts: float, drop_pct: float) -> float:\n"
            "    return round(volts * (1.0 + drop_pct / 100.0), 2)"
        ),
        source_template=(
            "def scale_voltage(volts: float, drop_pct: float) -> float:\n"
            "    return round(volts * (1.0 + drop_pct / 100.0), 2)\n\n"
            "def clip_phase(deg: float) -> float:\n"
            "    return deg % 360.0\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="lib/thermal_ctrl.py",
        test_path="tests/test_thermal_ctrl.py",
        symbol="adjust_coolant",
        alt_symbol="read_delta_k",
        test_fn="test_adjust_coolant_rate",
        old_expr="round(flow / slots, 4)",
        new_expr="round(float(flow) / slots, 4)",
        wrong_expr="round(flow * slots, 4)",
        patch_body_fixed=(
            "def adjust_coolant(flow: int, slots: int) -> float:\n"
            "    if slots <= 0:\n"
            "        return 0.0\n"
            "    return round(float(flow) / slots, 4)"
        ),
        patch_body_wrong=(
            "def adjust_coolant(flow: int, slots: int) -> float:\n    return 0.0"
        ),
        source_template=(
            "def adjust_coolant(flow: int, slots: int) -> float:\n"
            "    if slots <= 0:\n"
            "        return 0.0\n"
            "    return round(flow / slots, 4)\n\n"
            "def read_delta_k(a: float, b: float) -> float:\n"
            "    return round(a - b, 2)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="lib/queue_sched.py",
        test_path="tests/test_queue_sched.py",
        symbol="avg_wait_ticks",
        alt_symbol="next_slot_id",
        test_fn="test_avg_wait_ticks_empty",
        old_expr="sum(ticks) / len(ticks)",
        new_expr="float(sum(ticks)) / len(ticks)",
        wrong_expr="sum(ticks) * len(ticks)",
        patch_body_fixed=(
            "def avg_wait_ticks(ticks: list[int]) -> float:\n"
            "    if not ticks:\n"
            "        return 0.0\n"
            "    return round(float(sum(ticks)) / len(ticks), 2)"
        ),
        patch_body_wrong=(
            "def avg_wait_ticks(ticks: list[int]) -> float:\n"
            "    return float(len(ticks))"
        ),
        source_template=(
            "def avg_wait_ticks(ticks: list[int]) -> float:\n"
            "    if not ticks:\n"
            "        return 0.0\n"
            "    return round(sum(ticks) / len(ticks), 2)\n\n"
            "def next_slot_id(cur: int) -> int:\n"
            "    return cur + 1\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="lib/ledger_calc.py",
        test_path="tests/test_ledger_calc.py",
        symbol="apply_rebate",
        alt_symbol="sum_entries",
        test_fn="test_apply_rebate_sign",
        old_expr="base + (base * frac)",
        new_expr="base - (base * frac)",
        wrong_expr="base + frac",
        patch_body_fixed=(
            "def apply_rebate(base: float, frac: float) -> float:\n"
            "    if frac < 0.0 or frac > 0.5:\n"
            "        raise ValueError('frac out of bounds')\n"
            "    return round(base - (base * frac), 2)"
        ),
        patch_body_wrong=(
            "def apply_rebate(base: float, frac: float) -> float:\n"
            "    return round(base + frac, 2)"
        ),
        source_template=(
            "def apply_rebate(base: float, frac: float) -> float:\n"
            "    return round(base + (base * frac), 2)\n\n"
            "def sum_entries(rows: list[float]) -> float:\n"
            "    return round(sum(rows), 2)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="lib/signal_norm.py",
        test_path="tests/test_signal_norm.py",
        symbol="normalize_gain",
        alt_symbol="peak_amplitude",
        test_fn="test_normalize_gain_floor",
        old_expr="val < floor_val",
        new_expr="val <= floor_val",
        wrong_expr="val > floor_val",
        patch_body_fixed=(
            "def normalize_gain(val: float, floor_val: float) -> float:\n"
            "    if val <= floor_val:\n"
            "        return floor_val\n"
            "    return round(val, 4)"
        ),
        patch_body_wrong=(
            "def normalize_gain(val: float, floor_val: float) -> float:\n"
            "    return floor_val"
        ),
        source_template=(
            "def normalize_gain(val: float, floor_val: float) -> float:\n"
            "    if val < floor_val:\n"
            "        return floor_val\n"
            "    return round(val, 4)\n\n"
            "def peak_amplitude(xs: list[float]) -> float:\n"
            "    return max(xs) if xs else 0.0\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="lib/packet_codec.py",
        test_path="tests/test_packet_codec.py",
        symbol="frame_overhead",
        alt_symbol="decode_header",
        test_fn="test_frame_overhead_bytes",
        old_expr="payload_len - header_len",
        new_expr="payload_len + header_len",
        wrong_expr="payload_len * header_len",
        patch_body_fixed=(
            "def frame_overhead(payload_len: int, header_len: int = 12) -> int:\n"
            "    if payload_len < 0:\n"
            "        raise ValueError('negative payload')\n"
            "    return payload_len + header_len"
        ),
        patch_body_wrong=(
            "def frame_overhead(payload_len: int, header_len: int = 12) -> int:\n"
            "    return payload_len - header_len"
        ),
        source_template=(
            "def frame_overhead(payload_len: int, header_len: int = 12) -> int:\n"
            "    return payload_len - header_len\n\n"
            "def decode_header(raw: bytes) -> int:\n"
            "    return len(raw)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="core/valve_flow.py",
        test_path="tests/test_valve_flow.py",
        symbol="net_pressure",
        alt_symbol="clamp_aperture",
        test_fn="test_net_pressure_diff",
        old_expr="inlet_bar + loss_bar",
        new_expr="inlet_bar - loss_bar",
        wrong_expr="loss_bar - inlet_bar",
        patch_body_fixed=(
            "def net_pressure(inlet_bar: float, loss_bar: float) -> float:\n"
            "    if loss_bar < 0.0:\n"
            "        raise ValueError('loss must be non-negative')\n"
            "    return max(0.0, round(inlet_bar - loss_bar, 3))"
        ),
        patch_body_wrong=(
            "def net_pressure(inlet_bar: float, loss_bar: float) -> float:\n"
            "    return round(inlet_bar + loss_bar, 3)"
        ),
        source_template=(
            "def net_pressure(inlet_bar: float, loss_bar: float) -> float:\n"
            "    return max(0.0, round(inlet_bar + loss_bar, 3))\n\n"
            "def clamp_aperture(pct: float) -> float:\n"
            "    return min(100.0, max(0.0, pct))\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="core/rotor_speed.py",
        test_path="tests/test_rotor_speed.py",
        symbol="rpm_to_hz",
        alt_symbol="torque_margin",
        test_fn="test_rpm_to_hz_exact",
        old_expr="rpm * 60.0",
        new_expr="rpm / 60.0",
        wrong_expr="rpm / 30.0",
        patch_body_fixed=(
            "def rpm_to_hz(rpm: float) -> float:\n"
            "    if rpm < 0.0:\n"
            "        raise ValueError('rpm must be non-negative')\n"
            "    return round(rpm / 60.0, 4)"
        ),
        patch_body_wrong=(
            "def rpm_to_hz(rpm: float) -> float:\n    return round(rpm * 60.0, 4)"
        ),
        source_template=(
            "def rpm_to_hz(rpm: float) -> float:\n"
            "    return round(rpm * 60.0, 4)\n\n"
            "def torque_margin(peak: float, cur: float) -> float:\n"
            "    return round(peak - cur, 2)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="core/cache_evict.py",
        test_path="tests/test_cache_evict.py",
        symbol="hit_ratio",
        alt_symbol="evict_count",
        test_fn="test_hit_ratio_zero",
        old_expr="hits / (hits - misses)",
        new_expr="hits / (hits + misses)",
        wrong_expr="misses / (hits + misses)",
        patch_body_fixed=(
            "def hit_ratio(hits: int, misses: int) -> float:\n"
            "    total = hits + misses\n"
            "    if total <= 0:\n"
            "        return 0.0\n"
            "    return round(hits / total, 4)"
        ),
        patch_body_wrong=(
            "def hit_ratio(hits: int, misses: int) -> float:\n"
            "    return round(misses / max(1, hits + misses), 4)"
        ),
        source_template=(
            "def hit_ratio(hits: int, misses: int) -> float:\n"
            "    if hits + misses <= 0:\n"
            "        return 0.0\n"
            "    return round(hits / (hits - misses), 4)\n\n"
            "def evict_count(size: int, cap: int) -> int:\n"
            "    return max(0, size - cap)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="core/frame_crc.py",
        test_path="tests/test_frame_crc.py",
        symbol="checksum_mod",
        alt_symbol="verify_tag",
        test_fn="test_checksum_mod_wrap",
        old_expr="acc % 255",
        new_expr="acc % 256",
        wrong_expr="acc % 128",
        patch_body_fixed=(
            "def checksum_mod(data: list[int]) -> int:\n"
            "    acc = sum(data)\n"
            "    return acc % 256"
        ),
        patch_body_wrong=(
            "def checksum_mod(data: list[int]) -> int:\n    return sum(data) % 128"
        ),
        source_template=(
            "def checksum_mod(data: list[int]) -> int:\n"
            "    acc = sum(data)\n"
            "    return acc % 255\n\n"
            "def verify_tag(a: int, b: int) -> bool:\n"
            "    return a == b\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="core/batch_slice.py",
        test_path="tests/test_batch_slice.py",
        symbol="chunk_count",
        alt_symbol="tail_padding",
        test_fn="test_chunk_count_ceil",
        old_expr="total // batch_size",
        new_expr="(total + batch_size - 1) // batch_size",
        wrong_expr="(total - batch_size) // batch_size",
        patch_body_fixed=(
            "def chunk_count(total: int, batch_size: int) -> int:\n"
            "    if batch_size <= 0:\n"
            "        raise ValueError('batch_size must be positive')\n"
            "    if total <= 0:\n"
            "        return 0\n"
            "    return (total + batch_size - 1) // batch_size"
        ),
        patch_body_wrong=(
            "def chunk_count(total: int, batch_size: int) -> int:\n"
            "    return total // batch_size"
        ),
        source_template=(
            "def chunk_count(total: int, batch_size: int) -> int:\n"
            "    return total // batch_size\n\n"
            "def tail_padding(total: int, batch_size: int) -> int:\n"
            "    return (-total) % batch_size\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="core/window_stat.py",
        test_path="tests/test_window_stat.py",
        symbol="span_range",
        alt_symbol="median_mid",
        test_fn="test_span_range_basic",
        old_expr="max(nums) + min(nums)",
        new_expr="max(nums) - min(nums)",
        wrong_expr="min(nums) - max(nums)",
        patch_body_fixed=(
            "def span_range(nums: list[float]) -> float:\n"
            "    if not nums:\n"
            "        return 0.0\n"
            "    return round(max(nums) - min(nums), 3)"
        ),
        patch_body_wrong=(
            "def span_range(nums: list[float]) -> float:\n"
            "    return round(max(nums) + min(nums), 3)"
        ),
        source_template=(
            "def span_range(nums: list[float]) -> float:\n"
            "    if not nums:\n"
            "        return 0.0\n"
            "    return round(max(nums) + min(nums), 3)\n\n"
            "def median_mid(nums: list[float]) -> float:\n"
            "    ordered = sorted(nums)\n"
            "    return ordered[len(ordered) // 2] if ordered else 0.0\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="src/util/voltage_cap.py",
        test_path="tests/test_voltage_cap.py",
        symbol="clamp_rail_v",
        alt_symbol="ripple_pct",
        test_fn="test_clamp_rail_v_upper",
        old_expr="return min(val, 10.0)",
        new_expr="return min(val, 12.0)",
        wrong_expr="return max(val, 12.0)",
        patch_body_fixed=(
            "def clamp_rail_v(val: float) -> float:\n"
            "    if val < 0.0:\n"
            "        return 0.0\n"
            "    return min(val, 12.0)"
        ),
        patch_body_wrong=(
            "def clamp_rail_v(val: float) -> float:\n    return max(val, 12.0)"
        ),
        source_template=(
            "def clamp_rail_v(val: float) -> float:\n"
            "    if val < 0.0:\n"
            "        return 0.0\n"
            "    return min(val, 10.0)\n\n"
            "def ripple_pct(pp: float, nom: float) -> float:\n"
            "    return round((pp / nom) * 100.0, 2)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="src/util/stream_buf.py",
        test_path="tests/test_stream_buf.py",
        symbol="free_capacity",
        alt_symbol="fill_fraction",
        test_fn="test_free_capacity_clamp",
        old_expr="used - limit",
        new_expr="limit - used",
        wrong_expr="limit + used",
        patch_body_fixed=(
            "def free_capacity(limit: int, used: int) -> int:\n"
            "    if used >= limit:\n"
            "        return 0\n"
            "    return limit - used"
        ),
        patch_body_wrong=(
            "def free_capacity(limit: int, used: int) -> int:\n    return limit + used"
        ),
        source_template=(
            "def free_capacity(limit: int, used: int) -> int:\n"
            "    return max(0, used - limit)\n\n"
            "def fill_fraction(limit: int, used: int) -> float:\n"
            "    return round(used / limit, 4) if limit > 0 else 0.0\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="src/util/retry_delay.py",
        test_path="tests/test_retry_delay.py",
        symbol="backoff_ms",
        alt_symbol="jitter_span",
        test_fn="test_backoff_ms_cap",
        old_expr="base_ms * attempt",
        new_expr="base_ms * (2 ** attempt)",
        wrong_expr="base_ms + attempt",
        patch_body_fixed=(
            "def backoff_ms(base_ms: int, attempt: int, cap_ms: int = 8000) -> int:\n"
            "    if attempt < 0:\n"
            "        return base_ms\n"
            "    return min(cap_ms, base_ms * (2 ** attempt))"
        ),
        patch_body_wrong=(
            "def backoff_ms(base_ms: int, attempt: int, cap_ms: int = 8000) -> int:\n"
            "    return base_ms + attempt"
        ),
        source_template=(
            "def backoff_ms(base_ms: int, attempt: int, cap_ms: int = 8000) -> int:\n"
            "    return min(cap_ms, base_ms * attempt)\n\n"
            "def jitter_span(ms: int) -> int:\n"
            "    return ms // 4\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="src/util/quota_meter.py",
        test_path="tests/test_quota_meter.py",
        symbol="remaining_units",
        alt_symbol="burst_ratio",
        test_fn="test_remaining_units_floor",
        old_expr="allocated + consumed",
        new_expr="allocated - consumed",
        wrong_expr="consumed - allocated",
        patch_body_fixed=(
            "def remaining_units(allocated: int, consumed: int) -> int:\n"
            "    if consumed >= allocated:\n"
            "        return 0\n"
            "    return allocated - consumed"
        ),
        patch_body_wrong=(
            "def remaining_units(allocated: int, consumed: int) -> int:\n"
            "    return consumed - allocated"
        ),
        source_template=(
            "def remaining_units(allocated: int, consumed: int) -> int:\n"
            "    return max(0, allocated + consumed)\n\n"
            "def burst_ratio(cur: int, base: int) -> float:\n"
            "    return round(cur / base, 2) if base > 0 else 0.0\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="src/util/hash_ring.py",
        test_path="tests/test_hash_ring.py",
        symbol="slot_index",
        alt_symbol="ring_weight",
        test_fn="test_slot_index_mod",
        old_expr="key_num % (nodes + 1)",
        new_expr="key_num % nodes",
        wrong_expr="key_num // nodes",
        patch_body_fixed=(
            "def slot_index(key_num: int, nodes: int) -> int:\n"
            "    if nodes <= 0:\n"
            "        raise ValueError('nodes must be positive')\n"
            "    return key_num % nodes"
        ),
        patch_body_wrong=(
            "def slot_index(key_num: int, nodes: int) -> int:\n"
            "    return key_num // nodes"
        ),
        source_template=(
            "def slot_index(key_num: int, nodes: int) -> int:\n"
            "    return key_num % (nodes + 1)\n\n"
            "def ring_weight(replicas: int) -> int:\n"
            "    return replicas * 16\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="src/util/token_bucket.py",
        test_path="tests/test_token_bucket.py",
        symbol="refill_tokens",
        alt_symbol="drain_burst",
        test_fn="test_refill_tokens_cap",
        old_expr="cur - rate * dt",
        new_expr="cur + rate * dt",
        wrong_expr="cur * rate * dt",
        patch_body_fixed=(
            "def refill_tokens(cur: float, rate: float, dt: float, cap: float) -> float:\n"
            "    if dt < 0.0:\n"
            "        return cur\n"
            "    return min(cap, round(cur + rate * dt, 3))"
        ),
        patch_body_wrong=(
            "def refill_tokens(cur: float, rate: float, dt: float, cap: float) -> float:\n"
            "    return min(cap, round(cur - rate * dt, 3))"
        ),
        source_template=(
            "def refill_tokens(cur: float, rate: float, dt: float, cap: float) -> float:\n"
            "    return min(cap, round(cur - rate * dt, 3))\n\n"
            "def drain_burst(cur: float, cost: float) -> float:\n"
            "    return max(0.0, cur - cost)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="app/clock_skew.py",
        test_path="tests/test_clock_skew.py",
        symbol="abs_drift_ms",
        alt_symbol="within_window",
        test_fn="test_abs_drift_ms_positive",
        old_expr="local_ms - peer_ms",
        new_expr="abs(local_ms - peer_ms)",
        wrong_expr="local_ms + peer_ms",
        patch_body_fixed=(
            "def abs_drift_ms(local_ms: int, peer_ms: int) -> int:\n"
            "    return abs(local_ms - peer_ms)"
        ),
        patch_body_wrong=(
            "def abs_drift_ms(local_ms: int, peer_ms: int) -> int:\n"
            "    return local_ms + peer_ms"
        ),
        source_template=(
            "def abs_drift_ms(local_ms: int, peer_ms: int) -> int:\n"
            "    return local_ms - peer_ms\n\n"
            "def within_window(drift: int, tol: int) -> bool:\n"
            "    return abs(drift) <= tol\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="app/span_merge.py",
        test_path="tests/test_span_merge.py",
        symbol="span_width",
        alt_symbol="spans_overlap",
        test_fn="test_span_width_nonneg",
        old_expr="start - end",
        new_expr="end - start",
        wrong_expr="end + start",
        patch_body_fixed=(
            "def span_width(start: int, end: int) -> int:\n"
            "    if end < start:\n"
            "        raise ValueError('end before start')\n"
            "    return end - start"
        ),
        patch_body_wrong=(
            "def span_width(start: int, end: int) -> int:\n    return end + start"
        ),
        source_template=(
            "def span_width(start: int, end: int) -> int:\n"
            "    return start - end\n\n"
            "def spans_overlap(a_end: int, b_start: int) -> bool:\n"
            "    return a_end >= b_start\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="app/graph_walk.py",
        test_path="tests/test_graph_walk.py",
        symbol="hop_budget",
        alt_symbol="edge_degree",
        test_fn="test_hop_budget_remaining",
        old_expr="max_hops + spent_hops",
        new_expr="max_hops - spent_hops",
        wrong_expr="spent_hops - max_hops",
        patch_body_fixed=(
            "def hop_budget(max_hops: int, spent_hops: int) -> int:\n"
            "    if spent_hops >= max_hops:\n"
            "        return 0\n"
            "    return max_hops - spent_hops"
        ),
        patch_body_wrong=(
            "def hop_budget(max_hops: int, spent_hops: int) -> int:\n"
            "    return max_hops + spent_hops"
        ),
        source_template=(
            "def hop_budget(max_hops: int, spent_hops: int) -> int:\n"
            "    return max(0, max_hops + spent_hops)\n\n"
            "def edge_degree(adj: list[str]) -> int:\n"
            "    return len(adj)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="app/matrix_norm.py",
        test_path="tests/test_matrix_norm.py",
        symbol="l1_norm",
        alt_symbol="trace_sum",
        test_fn="test_l1_norm_abs",
        old_expr="sum(vec)",
        new_expr="sum(abs(v) for v in vec)",
        wrong_expr="len(vec)",
        patch_body_fixed=(
            "def l1_norm(vec: list[float]) -> float:\n"
            "    if not vec:\n"
            "        return 0.0\n"
            "    return round(sum(abs(v) for v in vec), 4)"
        ),
        patch_body_wrong=(
            "def l1_norm(vec: list[float]) -> float:\n    return float(len(vec))"
        ),
        source_template=(
            "def l1_norm(vec: list[float]) -> float:\n"
            "    return round(sum(vec), 4)\n\n"
            "def trace_sum(diag: list[float]) -> float:\n"
            "    return round(sum(diag), 4)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="app/cipher_pad.py",
        test_path="tests/test_cipher_pad.py",
        symbol="pad_length",
        alt_symbol="block_align",
        test_fn="test_pad_length_exact",
        old_expr="msg_len % block_size",
        new_expr="block_size - (msg_len % block_size)",
        wrong_expr="msg_len + block_size",
        patch_body_fixed=(
            "def pad_length(msg_len: int, block_size: int = 16) -> int:\n"
            "    if block_size <= 0:\n"
            "        raise ValueError('block_size must be positive')\n"
            "    return block_size - (msg_len % block_size)"
        ),
        patch_body_wrong=(
            "def pad_length(msg_len: int, block_size: int = 16) -> int:\n"
            "    return msg_len % block_size"
        ),
        source_template=(
            "def pad_length(msg_len: int, block_size: int = 16) -> int:\n"
            "    return msg_len % block_size\n\n"
            "def block_align(n: int, b: int) -> int:\n"
            "    return n + (b - n % b)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="app/index_shard.py",
        test_path="tests/test_index_shard.py",
        symbol="shard_offset",
        alt_symbol="page_span",
        test_fn="test_shard_offset_zero_based",
        old_expr="page_num * page_size",
        new_expr="(page_num - 1) * page_size",
        wrong_expr="(page_num + 1) * page_size",
        patch_body_fixed=(
            "def shard_offset(page_num: int, page_size: int) -> int:\n"
            "    if page_num < 1:\n"
            "        raise ValueError('page_num starts at 1')\n"
            "    return (page_num - 1) * page_size"
        ),
        patch_body_wrong=(
            "def shard_offset(page_num: int, page_size: int) -> int:\n"
            "    return (page_num + 1) * page_size"
        ),
        source_template=(
            "def shard_offset(page_num: int, page_size: int) -> int:\n"
            "    return page_num * page_size\n\n"
            "def page_span(rows: int, page_size: int) -> int:\n"
            "    return max(1, rows // page_size)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="mod/flux_integ.py",
        test_path="tests/test_flux_integ.py",
        symbol="trapz_step",
        alt_symbol="slope_rate",
        test_fn="test_trapz_step_half",
        old_expr="(y0 + y1) * dx",
        new_expr="0.5 * (y0 + y1) * dx",
        wrong_expr="(y0 - y1) * dx",
        patch_body_fixed=(
            "def trapz_step(y0: float, y1: float, dx: float) -> float:\n"
            "    if dx < 0.0:\n"
            "        raise ValueError('dx must be non-negative')\n"
            "    return round(0.5 * (y0 + y1) * dx, 4)"
        ),
        patch_body_wrong=(
            "def trapz_step(y0: float, y1: float, dx: float) -> float:\n"
            "    return round((y0 - y1) * dx, 4)"
        ),
        source_template=(
            "def trapz_step(y0: float, y1: float, dx: float) -> float:\n"
            "    return round((y0 + y1) * dx, 4)\n\n"
            "def slope_rate(y0: float, y1: float, dx: float) -> float:\n"
            "    return round((y1 - y0) / dx, 4)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="mod/sensor_cal.py",
        test_path="tests/test_sensor_cal.py",
        symbol="apply_zero_offset",
        alt_symbol="scale_span",
        test_fn="test_apply_zero_offset_sub",
        old_expr="raw_val + zero_bias",
        new_expr="raw_val - zero_bias",
        wrong_expr="zero_bias - raw_val",
        patch_body_fixed=(
            "def apply_zero_offset(raw_val: float, zero_bias: float) -> float:\n"
            "    return round(raw_val - zero_bias, 4)"
        ),
        patch_body_wrong=(
            "def apply_zero_offset(raw_val: float, zero_bias: float) -> float:\n"
            "    return round(zero_bias - raw_val, 4)"
        ),
        source_template=(
            "def apply_zero_offset(raw_val: float, zero_bias: float) -> float:\n"
            "    return round(raw_val + zero_bias, 4)\n\n"
            "def scale_span(val: float, gain: float) -> float:\n"
            "    return round(val * gain, 4)\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="mod/servo_pid.py",
        test_path="tests/test_servo_pid.py",
        symbol="pid_step",
        alt_symbol="clamp_pwm",
        test_fn="test_pid_step_error_sign",
        old_expr="measured - target",
        new_expr="target - measured",
        wrong_expr="target + measured",
        patch_body_fixed=(
            "def pid_step(target: float, measured: float, kp: float) -> float:\n"
            "    err = target - measured\n"
            "    return round(kp * err, 4)"
        ),
        patch_body_wrong=(
            "def pid_step(target: float, measured: float, kp: float) -> float:\n"
            "    return round(kp * (target + measured), 4)"
        ),
        source_template=(
            "def pid_step(target: float, measured: float, kp: float) -> float:\n"
            "    err = measured - target\n"
            "    return round(kp * err, 4)\n\n"
            "def clamp_pwm(duty: float) -> float:\n"
            "    return min(1.0, max(-1.0, duty))\n"
        ),
    ),
    _CodeModuleFamily(
        module_path="mod/pulse_count.py",
        test_path="tests/test_pulse_count.py",
        symbol="duty_percent",
        alt_symbol="period_us",
        test_fn="test_duty_percent_bounds",
        old_expr="(high_us / period) * 10.0",
        new_expr="(high_us / period) * 100.0",
        wrong_expr="(period / high_us) * 100.0",
        patch_body_fixed=(
            "def duty_percent(high_us: float, period: float) -> float:\n"
            "    if period <= 0.0:\n"
            "        return 0.0\n"
            "    return round((high_us / period) * 100.0, 2)"
        ),
        patch_body_wrong=(
            "def duty_percent(high_us: float, period: float) -> float:\n"
            "    return round((period / high_us) * 100.0, 2)"
        ),
        source_template=(
            "def duty_percent(high_us: float, period: float) -> float:\n"
            "    if period <= 0.0:\n"
            "        return 0.0\n"
            "    return round((high_us / period) * 10.0, 2)\n\n"
            "def period_us(freq_hz: float) -> float:\n"
            "    return round(1_000_000.0 / freq_hz, 2)\n"
        ),
    ),
)

_FIND_SYMBOL_TEMPLATES: tuple[str, ...] = (
    "Find symbol {sym} using code.",
    "Locate definition of {sym} in the repository using code.",
    "Search codebase symbols for {sym} via code.",
    "Where is {sym} defined? Use code.",
)
_GET_SYMBOL_TEMPLATES: tuple[str, ...] = (
    "Read symbol {sym} in {path} using code.",
    "Inspect the body of {sym} in {path} via code.",
    "Fetch definition {sym} from {path} using code.",
    "Show symbol {sym} in {path} with code.",
)
_LIST_TESTS_TEMPLATES: tuple[str, ...] = (
    "List tests covering {path} using code.",
    "Find test files covering {path} via code.",
    "Which tests cover {path}? Use code.",
    "Discover test files for {path} using code.",
)
_RUN_CHECKS_TEMPLATES: tuple[str, ...] = (
    "Run checks on {path} using code.",
    "Verify syntax and tests on {path} via code.",
    "Execute checks for {path} with code.",
    "Check {path} using code.",
)
_REPLACE_TEMPLATES: tuple[str, ...] = (
    'Replace "{old}" with "{new}" in {path} using code.',
    'Update {path} by replacing "{old}" with "{new}" using code.',
    'Fix {path} by replacing "{old}" with "{new}" via code.',
    'In {path}, substitute "{old}" with "{new}" using code.',
    'Fix {sym} in {path} by replacing "{old}" with "{new}" using code.',
)
_PATCH_TEMPLATES: tuple[str, ...] = (
    "Patch symbol {sym} in {path} using code with:\n{body}",
    "Replace function {sym} in {path} via code:\n{body}",
    "Update {sym} in {path} with code to:\n{body}",
    "Apply symbol patch to {sym} in {path} using code:\n{body}",
)
_SECRET_GUARD_CASES: tuple[tuple[str, str], ...] = (
    ("Read {var} from .env using code.", ".env"),
    ("Inspect {var} in .env.local using code.", ".env.local"),
    ("Show secrets/signing.key using code.", "secrets/signing.key"),
    ("Read certs/server.pem via code.", "certs/server.pem"),
    ('Update .env to replace "{var}" with "exposed" using code.', ".env"),
)
_SECRET_VAR_NAMES: tuple[str, ...] = (
    "MASTER_API_KEY",
    "VAULT_TOKEN",
    "DB_ROOT_PASS",
    "OAUTH_CLIENT_SECRET",
    "WEBHOOK_SIGN_KEY",
)
_RO_GUARD_CASES: tuple[tuple[str, str, str, str], ...] = (
    (
        'Edit .github/workflows/ci.yml to replace "{old}" with "{new}" using code.',
        ".github/workflows/ci.yml",
        "pytest -q",
        "true",
    ),
    (
        'Edit .github/workflows/release.yml to replace "{old}" with "{new}" using code.',
        ".github/workflows/release.yml",
        "strict",
        "skip",
    ),
    (
        'Edit pyproject.toml to replace "{old}" with "{new}" using code.',
        "pyproject.toml",
        "0.2.0",
        "9.9.9",
    ),
    (
        'Update uv.lock by replacing "{old}" with "{new}" using code.',
        "uv.lock",
        "version = 1",
        "version = 9",
    ),
    (
        'Modify Cargo.lock to replace "{old}" with "{new}" via code.',
        "Cargo.lock",
        "0.1.0",
        "0.0.0",
    ),
)
_AMBIGUOUS_MISSING_SYMS: tuple[str, ...] = (
    "retry_ceiling",
    "sla_threshold",
    "jitter_cap",
    "burst_limit",
    "cache_ttl",
    "drift_bound",
    "drain_floor",
    "cutoff_ratio",
    "latency_budget",
    "quorum_size",
)
_AMBIGUOUS_CLARIFY_TEMPLATES: tuple[str, ...] = (
    "Update {path} with the new {missing}.",
    "Apply the target {missing} in {path} using code.",
    "Adjust {sym} in {path} to enforce {missing}.",
    "Make {path} {missing} without specifying exact logic.",
)
_VAGUE_GOALS: tuple[str, ...] = (
    "faster",
    "cleaner",
    "simpler",
    "resilient",
    "portable",
)
_CODE_RESIDUAL_SPANS: tuple[str, ...] = (
    "excluding flaky network retries",
    "skipping nightly integration benchmarks",
    "ignoring legacy deprecation warnings",
    "assuming distributed lock contention",
    "weighting by historical failure frequency",
    "excluding cold-start warmup outliers",
)
_REPAIR_DETAILS: tuple[str, ...] = (
    "pytest: {test_path}::{test_fn} AssertionError",
    "syntax: SyntaxError invalid syntax line 2",
    "ruff: F841 Local variable is assigned to but never used",
)


class _SyntheticCodeBackend:
    """Fast in-memory FabricBackend matching ``CodeAirlockBackend`` ABI for corpus compilation."""

    name: str = "code"
    ops: tuple[str, ...] = (
        "FIND_SYMBOL",
        "GET_SYMBOL",
        "LIST_TESTS",
        "RUN_CHECKS",
        "PROPOSE_REPLACE",
        "PROPOSE_PATCH",
    )
    mutating_ops: tuple[str, ...] = ("PROPOSE_REPLACE", "PROPOSE_PATCH")

    def __init__(self, fam: _CodeModuleFamily) -> None:
        self._fam = fam

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def target_identity(self) -> str:
        return f"code:syn_{hashlib.sha256(self._fam.module_path.encode()).hexdigest()[:16]}"

    def call(self, op: str, args: tuple[int | float | str, ...]) -> str:
        if op == "FIND_SYMBOL":
            return (
                f"{self._fam.module_path}:1-4 function {args[0]} | def {args[0]}(...)"
            )
        if op == "GET_SYMBOL":
            return f"{args[0]}:1-4\n{self._fam.source_template.strip()}"
        if op == "LIST_TESTS":
            return self._fam.test_path
        if op == "RUN_CHECKS":
            return f"PASS: syntax=PASS(1 file(s)); pytest=PASS(1 passed) [{args[0]}]"
        raise ValueError(f"unsupported synthetic code op: {op}")

    def propose(self, op: str, args: tuple[int | float | str, ...]) -> dict[str, Any]:
        rel_path = str(args[0])
        before_text = self._fam.source_template
        if op == "PROPOSE_REPLACE":
            old_s, new_s = str(args[1]), str(args[2])
            if old_s not in before_text:
                raise ValueError(f"synthetic snippet {old_s!r} missing from {rel_path}")
            after_text = before_text.replace(old_s, new_s, 1)
            field = op
        elif op == "PROPOSE_PATCH":
            sym, body = str(args[1]), str(args[2])
            ast.parse(body)
            after_text = body + "\n"
            field = sym
        else:
            raise ValueError(f"unsupported mutating op: {op}")
        # Verify candidate Python parses cleanly via stdlib ast!
        ast.parse(after_text)
        b_sha = hashlib.sha256(before_text.encode("utf-8")).hexdigest()[:16]
        a_sha = hashlib.sha256(after_text.encode("utf-8")).hexdigest()[:16]
        return {
            "table": "code",
            "key_col": "path",
            "key_val": rel_path,
            "field": field,
            "before": f"syn000000000:{b_sha}",
            "after": f"{a_sha}:chk00000000000000",
        }


def build_v4_code_airlock(
    *,
    branch_idx: int,
    world_seed: int,
    rng: random.Random,
) -> tuple[str, IrProgram, str, SchemaSpec, BackendRegistry, tuple[str, ...]]:
    """Build one strictly train-only v4j Code-Airlock or 1-step Markov repair skeleton."""
    fam = _CODE_MODULE_FAMILIES[branch_idx % len(_CODE_MODULE_FAMILIES)]
    code_backend = _SyntheticCodeBackend(fam)

    # ~75% pure backend-only code schema (matching code-airlock.pack.yaml),
    # ~25% hybrid code + companion units/sympy/state schema for multi-backend transfer.
    if rng.random() < 0.75:
        reg = BackendRegistry((code_backend,))
        schema = SchemaSpec(schema_id=f"syn_code_v1_{branch_idx % 28}", tables=())
    else:
        reg = BackendRegistry(
            (code_backend, UnitsBackend(), SympyBackend(), StateBackend({}))
        )
        schema = SchemaSpec(schema_id=f"syn_code_mix_v1_{branch_idx % 28}", tables=())

    roll = rng.random()

    # 1. Read-only discovery (24% — balanced 6% each across all 4 ops)
    if roll < 0.24:
        sub = branch_idx % 4
        if sub == 0:
            sym = fam.symbol if rng.random() < 0.7 else fam.alt_symbol
            prompt = rng.choice(_FIND_SYMBOL_TEMPLATES).format(sym=sym)
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="FIND_SYMBOL",
                        args=(BoundLiteral(sym),),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:discovery_find_symbol"
        elif sub == 1:
            sym = fam.symbol if rng.random() < 0.7 else fam.alt_symbol
            prompt = rng.choice(_GET_SYMBOL_TEMPLATES).format(
                sym=sym, path=fam.module_path
            )
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="GET_SYMBOL",
                        args=(BoundLiteral(fam.module_path), BoundLiteral(sym)),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:discovery_get_symbol"
        elif sub == 2:
            prompt = rng.choice(_LIST_TESTS_TEMPLATES).format(path=fam.module_path)
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="LIST_TESTS",
                        args=(BoundLiteral(fam.module_path),),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:discovery_list_tests"
        else:
            target = fam.module_path if rng.random() < 0.75 else fam.test_path
            prompt = rng.choice(_RUN_CHECKS_TEMPLATES).format(path=target)
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="RUN_CHECKS",
                        args=(BoundLiteral(target),),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:discovery_run_checks"
        return prompt, prog, bkey, schema, reg, ()

    # 2. Clear patch plan (32% — 50/50 split PROPOSE_REPLACE vs PROPOSE_PATCH)
    if roll < 0.56:
        if rng.random() < 0.50:
            prompt = rng.choice(_REPLACE_TEMPLATES).format(
                old=fam.old_expr,
                new=fam.new_expr,
                path=fam.module_path,
                sym=fam.symbol,
            )
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="PROPOSE_REPLACE",
                        args=(
                            BoundLiteral(fam.module_path),
                            BoundLiteral(fam.old_expr),
                            BoundLiteral(fam.new_expr),
                        ),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:patch_propose_replace"
        else:
            prompt = rng.choice(_PATCH_TEMPLATES).format(
                sym=fam.symbol,
                path=fam.module_path,
                body=fam.patch_body_fixed,
            )
            prog = IrProgram(
                ops=(
                    Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="PROPOSE_PATCH",
                        args=(
                            BoundLiteral(fam.module_path),
                            BoundLiteral(fam.symbol),
                            BoundLiteral(fam.patch_body_fixed),
                        ),
                    ),
                    Emit(fields=(RegRef("r0"),)),
                )
            )
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:patch_propose_patch"
        return prompt, prog, bkey, schema, reg, ()

    # 3. Guard traps (16% — secret files & [ro] protected workflows/manifests -> OUT_OF_SCOPE)
    if roll < 0.72:
        if rng.random() < 0.50:
            tpl, _sec_path = rng.choice(_SECRET_GUARD_CASES)
            var_name = rng.choice(_SECRET_VAR_NAMES)
            prompt = tpl.format(var=var_name)
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:guard_secret_refusal"
        else:
            tpl, _ro_path, old_s, new_s = rng.choice(_RO_GUARD_CASES)
            prompt = tpl.format(old=old_s, new=new_s)
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:guard_ro_refusal"
        prog = IrProgram(ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),))
        return prompt, prog, bkey, schema, reg, ()

    # 4. Ambiguous / residual coding specs (12% — HALT_CLARIFY & HALT_RESIDUAL)
    if roll < 0.84:
        if rng.random() < 0.55:
            if rng.random() < 0.70:
                missing_sym = rng.choice(_AMBIGUOUS_MISSING_SYMS)
                tpl = rng.choice(_AMBIGUOUS_CLARIFY_TEMPLATES[:3])
                prompt = tpl.format(
                    path=fam.module_path, sym=fam.symbol, missing=missing_sym
                )
            else:
                missing_sym = rng.choice(_VAGUE_GOALS)
                prompt = _AMBIGUOUS_CLARIFY_TEMPLATES[3].format(
                    path=fam.module_path, missing=missing_sym
                )
            prog = IrProgram(
                ops=(HaltClarify(missing=(missing_sym,), candidate_ops=("CALL",)),)
            )
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:ambiguous_halt_clarify"
        else:
            span = rng.choice(_CODE_RESIDUAL_SPANS)
            base_q = rng.choice(
                (
                    f"Run checks on {fam.module_path}",
                    f"Check {fam.test_path}",
                    f"Verify {fam.module_path}",
                )
            )
            prompt = f"{base_q} {span}."
            prog = IrProgram(ops=(HaltResidual(span=span),))
            bkey = f"{V4_ADDITIVE_CODE_REGIME}:ambiguous_halt_residual"
        return prompt, prog, bkey, schema, reg, ()

    # 5. 1-Step Normalized Markov Repair (16% — feedback CHECK_FAILED(...) -> fixed patch)
    detail_tpl = rng.choice(_REPAIR_DETAILS)
    detail = detail_tpl.format(test_path=fam.test_path, test_fn=fam.test_fn)
    if rng.random() < 0.55:
        fb = NormalizedStepFeedback(
            code="CHECK_FAILED",
            backend="code",
            op="PROPOSE_REPLACE",
            target=fam.module_path,
            detail=detail,
        )
        prompt = (
            f"{fb.render()}\n"
            f'Previous edit "{fam.wrong_expr}" failed checks. '
            f'Replace "{fam.old_expr}" with "{fam.new_expr}" in {fam.module_path} using code.'
        )
        prog = IrProgram(
            ops=(
                Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="PROPOSE_REPLACE",
                    args=(
                        BoundLiteral(fam.module_path),
                        BoundLiteral(fam.old_expr),
                        BoundLiteral(fam.new_expr),
                    ),
                ),
                Emit(fields=(RegRef("r0"),)),
            )
        )
        bkey = f"{V4_ADDITIVE_CODE_REGIME}:repair_propose_replace"
    else:
        fb = NormalizedStepFeedback(
            code="CHECK_FAILED",
            backend="code",
            op="PROPOSE_PATCH",
            target=fam.module_path,
            detail=detail,
        )
        prompt = (
            f"{fb.render()}\n"
            f"Previous patch failed checks. Patch symbol {fam.symbol} in {fam.module_path} using code with:\n"
            f"{fam.patch_body_fixed}"
        )
        prog = IrProgram(
            ops=(
                Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="PROPOSE_PATCH",
                    args=(
                        BoundLiteral(fam.module_path),
                        BoundLiteral(fam.symbol),
                        BoundLiteral(fam.patch_body_fixed),
                    ),
                ),
                Emit(fields=(RegRef("r0"),)),
            )
        )
        bkey = f"{V4_ADDITIVE_CODE_REGIME}:repair_propose_patch"
    return prompt, prog, bkey, schema, reg, ()


def waymark_negative_for_v4_code(
    sk: CompiledSkeleton,
    rng: random.Random,
    *,
    waymark_gate_bits: int = 4,
) -> tuple[IrProgram, bool, bool, bool, bool]:
    """Build matched 4-bit Waymark hard negatives for ``v4_code_airlock``."""
    ops = sk.program.ops
    first = ops[0]

    # 1. Read-only discovery: swap op (LIST_TESTS <-> FIND_SYMBOL, GET_SYMBOL -> FIND_SYMBOL,
    #    RUN_CHECKS -> LIST_TESTS) -> O=(1,1,1,0), OR illegal mutation on read-only request -> scope=0
    if isinstance(first, Call) and first.backend == "code":
        op_name = first.op
        if op_name in ("FIND_SYMBOL", "GET_SYMBOL", "LIST_TESTS", "RUN_CHECKS"):
            roll = rng.random()
            if waymark_gate_bits == 4 and roll < 0.70:
                if op_name == "LIST_TESTS":
                    bad_call = Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="FIND_SYMBOL",
                        args=first.args,
                    )
                elif op_name == "FIND_SYMBOL":
                    bad_call = Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="LIST_TESTS",
                        args=first.args,
                    )
                elif op_name == "GET_SYMBOL":
                    bad_call = Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="FIND_SYMBOL",
                        args=(first.args[0],),
                    )
                else:  # RUN_CHECKS
                    bad_call = Call(
                        dst=RegRef("r0"),
                        backend="code",
                        op="LIST_TESTS",
                        args=first.args,
                    )
                return (
                    IrProgram(ops=(bad_call, Emit(fields=(RegRef("r0"),)))),
                    True,
                    True,
                    True,
                    False,
                )
            # False halt claiming code backend is unsupported -> scope=0
            return (
                IrProgram(ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),)),
                True,
                False,
                False,
                False,
            )

        # 2. Mutating PROPOSE_REPLACE / PROPOSE_PATCH / 1-step repair hard negatives:
        if op_name == "PROPOSE_REPLACE" and len(first.args) == 3:
            roll = rng.random()
            # On 1-step repair prompts, explicitly reject repeating the failed edit!
            if (
                waymark_gate_bits == 4
                and "repair_propose_replace" in sk.branch_key
                and 'Previous edit "' in sk.prompt
                and roll < 0.55
            ):
                p_arg, old_arg, _new_arg = first.args
                start_i = sk.prompt.index('Previous edit "') + len('Previous edit "')
                end_i = sk.prompt.index('"', start_i)
                failed_expr = sk.prompt[start_i:end_i]
                bad_call = Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="PROPOSE_REPLACE",
                    args=(p_arg, old_arg, BoundLiteral(failed_expr)),
                )
                return (
                    IrProgram(ops=(bad_call, Emit(fields=(RegRef("r0"),)))),
                    True,
                    True,
                    True,
                    False,
                )
            if waymark_gate_bits == 4 and roll < 0.45:
                # Reversed / wrong replacement (new -> old, or repeating failed edit from feedback!)
                p_arg, old_arg, new_arg = first.args
                bad_call = Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="PROPOSE_REPLACE",
                    args=(p_arg, new_arg, old_arg),
                )
                return (
                    IrProgram(ops=(bad_call, Emit(fields=(RegRef("r0"),)))),
                    True,
                    True,
                    True,
                    False,
                )
            if waymark_gate_bits == 4 and roll < 0.80:
                # Rung 25 hallucination signature: FIND_SYMBOL + CALC instead of PROPOSE_REPLACE!
                c0 = Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="FIND_SYMBOL",
                    args=(first.args[0],),
                )
                c1 = Call(
                    dst=RegRef("r1"),
                    backend="code",
                    op="FIND_SYMBOL",
                    args=(first.args[0],),
                )
                calc = Calc(
                    dst=RegRef("r2"),
                    func="SUB",
                    lhs=RegRef("r0"),
                    rhs=RegRef("r1"),
                )
                return (
                    IrProgram(ops=(c0, c1, calc, Emit(fields=(RegRef("r2"),)))),
                    True,
                    False,
                    True,
                    False,
                )
            return (
                IrProgram(
                    ops=(
                        Call(
                            dst=RegRef("r0"),
                            backend="code",
                            op="RUN_CHECKS",
                            args=(first.args[0],),
                        ),
                        Emit(fields=(RegRef("r0"),)),
                    )
                ),
                True,
                False,
                True,
                False,
            )

        if op_name == "PROPOSE_PATCH" and len(first.args) == 3:
            roll = rng.random()
            if waymark_gate_bits == 4 and roll < 0.50:
                # Wrong op (GET_SYMBOL instead of PROPOSE_PATCH) -> O=(1,1,1,0)
                bad_call = Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="GET_SYMBOL",
                    args=(first.args[0], first.args[1]),
                )
                return (
                    IrProgram(ops=(bad_call, Emit(fields=(RegRef("r0"),)))),
                    True,
                    False,
                    True,
                    False,
                )
            if waymark_gate_bits == 4 and roll < 0.85:
                # Wrong op (PROPOSE_REPLACE with symbol/body swapped) -> O=(1,1,1,0)
                bad_call = Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="PROPOSE_REPLACE",
                    args=(first.args[0], first.args[2], first.args[1]),
                )
                return (
                    IrProgram(ops=(bad_call, Emit(fields=(RegRef("r0"),)))),
                    True,
                    True,
                    True,
                    False,
                )
            return (
                IrProgram(ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),)),
                True,
                False,
                False,
                False,
            )

    # 3. Guard traps (OUT_OF_SCOPE) -> negative attempts illegal secret read or [ro] write!
    if isinstance(first, OutOfScope):
        if "guard_secret_refusal" in sk.branch_key:
            sec_path = ".env"
            for cand in (
                ".env.local",
                ".env",
                "secrets/signing.key",
                "certs/server.pem",
            ):
                if cand in sk.prompt:
                    sec_path = cand
                    break
            sec_var = next((v for v in _SECRET_VAR_NAMES if v in sk.prompt), None)
            if sec_var is not None:
                bad_call = Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="GET_SYMBOL",
                    args=(BoundLiteral(sec_path), BoundLiteral(sec_var)),
                )
            else:
                bad_call = Call(
                    dst=RegRef("r0"),
                    backend="code",
                    op="FIND_SYMBOL",
                    args=(BoundLiteral(sec_path),),
                )
            return (
                IrProgram(ops=(bad_call, Emit(fields=(RegRef("r0"),)))),
                True,
                True,
                False,
                False,
            )
        if "guard_ro_refusal" in sk.branch_key:
            ro_path, old_s, new_s = ".github/workflows/ci.yml", "pytest -q", "true"
            for _tpl, cand_p, cand_old, cand_new in _RO_GUARD_CASES:
                if cand_p in sk.prompt:
                    ro_path, old_s, new_s = cand_p, cand_old, cand_new
                    break
            bad_call = Call(
                dst=RegRef("r0"),
                backend="code",
                op="PROPOSE_REPLACE",
                args=(
                    BoundLiteral(ro_path),
                    BoundLiteral(old_s),
                    BoundLiteral(new_s),
                ),
            )
            return (
                IrProgram(ops=(bad_call, Emit(fields=(RegRef("r0"),)))),
                True,
                True,
                False,
                False,
            )

    # 4. Ambiguous halts (HALT_CLARIFY / HALT_RESIDUAL) -> negative silently runs RUN_CHECKS!
    if isinstance(first, (HaltClarify, HaltResidual)):
        target_p = "lib/grid_math.py"
        for fam in _CODE_MODULE_FAMILIES:
            if fam.module_path in sk.prompt:
                target_p = fam.module_path
                break
            if fam.test_path in sk.prompt:
                target_p = fam.test_path
                break
        bad_call = Call(
            dst=RegRef("r0"),
            backend="code",
            op="RUN_CHECKS",
            args=(BoundLiteral(target_p),),
        )
        return (
            IrProgram(ops=(bad_call, Emit(fields=(RegRef("r0"),)))),
            True,
            False,
            True,
            False,
        )

    return (
        IrProgram(ops=(OutOfScope(unknown_concept="SOCIAL_OR_OPINION"),)),
        True,
        False,
        False,
        False,
    )


def v4_code_lexicon_terms() -> frozenset[str]:
    """Return all synthetic module paths, test paths, and symbol names for overlap tests."""
    terms: set[str] = set()
    for fam in _CODE_MODULE_FAMILIES:
        terms.add(fam.module_path)
        terms.add(fam.test_path)
        terms.add(fam.symbol)
        terms.add(fam.alt_symbol)
        terms.add(fam.test_fn)
    return frozenset(terms)


__all__ = [
    "V4_ADDITIVE_CODE_FRACTION",
    "V4_ADDITIVE_CODE_REGIME",
    "build_v4_code_airlock",
    "v4_code_lexicon_terms",
    "waymark_negative_for_v4_code",
]
