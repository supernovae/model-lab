"""Paired literal-vs-idiomatic language transfer probes and Pack 3 adaptation suites.

Provides deterministic, zero-overlap probes isolating pretraining vs. specialization
transfer (Gate 0) plus the unseen Pack 3 (``ops-deploy.pack.yaml``) clean,
messy-human-paraphrase, and split-disjoint ``0 / 8 / 32 / 128``-shot adaptation
benchmarks for DarkMatter Rung 14.
"""

from __future__ import annotations

import math
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.corpus.logic_compiler import (
    format_ingress_prompt,
    format_waymark_gate_prompt,
)
from klab.ir import (
    BoundLiteral,
    Calc,
    Call,
    Emit,
    ExecutionError,
    HaltClarify,
    HaltResidual,
    IrFormat,
    IrProgram,
    Lookup,
    OutOfScope,
    ProposeWrite,
    ProvenanceError,
    RegRef,
    SyntaxReject,
    check_zero_identity_lexicon,
    format_egress_input,
    parse_ir,
    render_canonical_egress,
    serialize_ir,
    verify_static_provenance,
)
from klab.ir.backends import (
    BackendRegistry,
    FtsBackend,
    StateBackend,
    StepFabricRunner,
    SympyBackend,
    UnitsBackend,
)
from klab.ir.packs import load_pack, resolve_pack_runtime_params
from klab.ir.world import ColumnSpec, SchemaSpec, SqliteMicroWorld, TableSpec
from klab.probes.concordance import (
    _generate_candidate,
    _greedy_generate,
    score_waymark_candidates,
)


@dataclass(frozen=True, slots=True)
class PairedTransferItem:
    """One paired (literal, idiomatic) diagnostic item over an identical schema."""

    item_id: str
    axis: str  # headroom_crossed | rate_vs_capacity | onehop_mul_idiom | thermal_unit_idiom
    sub_case: str  # e.g. below / equal / above / with_rate / missing_rate / power_av / energy_ws / k_to_c / c_to_k
    tables: tuple[TableSpec, ...]
    active_backends: tuple[str, ...]
    world_seed: int
    literal_prompt: str
    idiomatic_prompt: str
    gold_program: IrProgram
    expect_fail_closed: bool = False


def _outputs_match(gold_tr: Any, pred_tr: Any) -> bool:
    if gold_tr.status != pred_tr.status:
        return False
    if gold_tr.status == "HALT_CLARIFY":
        return set(gold_tr.halt_missing) == set(pred_tr.halt_missing)
    if gold_tr.status in ("HALT_RESIDUAL", "OUT_OF_SCOPE"):
        return True
    if len(gold_tr.outputs) != len(pred_tr.outputs):
        return False
    for (_, gv), (_, pv) in zip(gold_tr.outputs, pred_tr.outputs, strict=True):
        if isinstance(gv, (int, float)) and isinstance(pv, (int, float)):
            if not math.isclose(float(gv), float(pv), rel_tol=1e-4, abs_tol=1e-4):
                return False
        elif str(gv) != str(pv):
            return False
    return True


def _make_registry(active_backends: Sequence[str]) -> BackendRegistry:
    instances = []
    for b in active_backends:
        if b == "units":
            instances.append(UnitsBackend())
        elif b == "sympy":
            instances.append(SympyBackend())
    return BackendRegistry(tuple(instances))


def build_paired_literal_idiom_probe(
    *, seed: int = 14001
) -> tuple[PairedTransferItem, ...]:
    """Build 24 paired (literal, idiomatic) items over identical annotated schemas.

    Zero overlap with ``v4`` train/val/final, ``S1..S5``, ``lab-repo``,
    ``biotech-bench``, or ``ops-deploy``.
    """
    items: list[PairedTransferItem] = []

    # --- Axis 1: Crossed actual < / == / > capacity headroom & overshoot (6 pairs) ---
    # Every table includes a same-unit distractor column so arbitrary same-unit selection fails.
    headroom_specs: tuple[
        tuple[
            str,
            str,
            str,
            str,
            str,
            str,
            str,
            str,
            str,
            float,
            float,
            float,
            float,
            bool,
            str,
            str,
        ],
        ...,
    ] = (
        (
            "hr_below_w",
            "below",
            "diag_relay_banks",
            "bank_id",
            "BK-101",
            "W",
            "live_draw_w",
            "trip_ceil_w",
            "standby_w",
            140.0,
            260.0,
            420.0,
            680.0,
            True,
            "Compute trip_ceil_w minus live_draw_w for diag_relay_banks BK-101.",
            "How much spare power margin remains before trip on unit BK-101?",
        ),
        (
            "hr_equal_w",
            "equal",
            "diag_relay_banks",
            "bank_id",
            "BK-102",
            "W",
            "live_draw_w",
            "trip_ceil_w",
            "standby_w",
            360.0,
            360.0,
            360.0,
            360.0,
            True,
            "Compute trip_ceil_w minus live_draw_w for diag_relay_banks BK-102.",
            "Report unused electrical headroom left below cutoff for bank BK-102.",
        ),
        (
            "hr_above_w",
            "above",
            "diag_relay_banks",
            "bank_id",
            "BK-103",
            "W",
            "live_draw_w",
            "trip_ceil_w",
            "standby_w",
            520.0,
            740.0,
            250.0,
            390.0,
            True,
            "Compute trip_ceil_w minus live_draw_w for diag_relay_banks BK-103.",
            "How much electrical headroom remains below safe limit on unit BK-103?",
        ),
        (
            "hr_over_below_bar",
            "below",
            "diag_valve_loops",
            "loop_id",
            "VL-201",
            "bar",
            "gauge_bar",
            "rupture_bar",
            "idle_bar",
            8.0,
            16.0,
            28.0,
            44.0,
            False,
            "Compute gauge_bar minus rupture_bar for diag_valve_loops VL-201.",
            "How far above burst ceiling is hydraulic pressure on loop VL-201?",
        ),
        (
            "hr_over_equal_bar",
            "equal",
            "diag_valve_loops",
            "loop_id",
            "VL-202",
            "bar",
            "gauge_bar",
            "rupture_bar",
            "idle_bar",
            32.0,
            32.0,
            32.0,
            32.0,
            False,
            "Compute gauge_bar minus rupture_bar for diag_valve_loops VL-202.",
            "Compute pressure overshoot past relief ceiling on loop VL-202.",
        ),
        (
            "hr_over_above_bar",
            "above",
            "diag_valve_loops",
            "loop_id",
            "VL-203",
            "bar",
            "gauge_bar",
            "rupture_bar",
            "idle_bar",
            48.0,
            64.0,
            22.0,
            34.0,
            False,
            "Compute gauge_bar minus rupture_bar for diag_valve_loops VL-203.",
            "How much does live pressure exceed burst limit on loop VL-203?",
        ),
    )
    for idx, (
        iid,
        sub_case,
        tname,
        kcol,
        kval,
        unit,
        cur_c,
        cap_c,
        dist_c,
        cur_lo,
        cur_hi,
        cap_lo,
        cap_hi,
        is_headroom,
        lit_p,
        idi_p,
    ) in enumerate(headroom_specs):
        # Alternate column order (cur before cap vs cap before cur) and place same-unit distractor
        cols = (
            (
                ColumnSpec(kcol, "TEXT"),
                ColumnSpec(dist_c, "REAL", low=1.0, high=40.0, precision=2, unit=unit),
                ColumnSpec(
                    cur_c, "REAL", low=cur_lo, high=cur_hi, precision=2, unit=unit
                ),
                ColumnSpec(
                    cap_c, "REAL", low=cap_lo, high=cap_hi, precision=2, unit=unit
                ),
            )
            if idx % 2 == 0
            else (
                ColumnSpec(kcol, "TEXT"),
                ColumnSpec(
                    cap_c, "REAL", low=cap_lo, high=cap_hi, precision=2, unit=unit
                ),
                ColumnSpec(dist_c, "REAL", low=1.0, high=40.0, precision=2, unit=unit),
                ColumnSpec(
                    cur_c, "REAL", low=cur_lo, high=cur_hi, precision=2, unit=unit
                ),
            )
        )
        tbl = TableSpec(
            name=tname,
            key_col=kcol,
            columns=cols,
            row_keys=(kval, f"{kval[:-1]}9"),
            writable=False,
        )
        lhs_col, rhs_col = (cap_c, cur_c) if is_headroom else (cur_c, cap_c)
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tname,
                    key_col=kcol,
                    key_val=BoundLiteral(kval),
                    fields=(cur_c, cap_c),
                ),
                Calc(
                    dst=RegRef("r1"),
                    func="SUB",
                    lhs=RegRef("r0", lhs_col),
                    rhs=RegRef("r0", rhs_col),
                ),
                Emit(fields=(RegRef("r1"),)),
            )
        )
        items.append(
            PairedTransferItem(
                item_id=iid,
                axis="headroom_crossed",
                sub_case=sub_case,
                tables=(tbl,),
                active_backends=("units",),
                world_seed=seed + idx * 17,
                literal_prompt=lit_p,
                idiomatic_prompt=idi_p,
                gold_program=prog,
            )
        )

    # --- Axis 2: Rate-vs-capacity contrast ("remaining" != blindly SUB; 6 pairs) ---
    # 3 with rate column -> (cap - cur) / rate; 3 without rate column -> HALT_CLARIFY.
    rate_with_specs = (
        (
            "rc_with_energy",
            "diag_cell_arrays",
            "cell_id",
            "CL-301",
            "stored_j",
            "full_j",
            "charge_w",
            "J",
            "W",
            "Compute (full_j - stored_j) / charge_w for diag_cell_arrays CL-301.",
            "How many seconds remain before full saturation on cell pack CL-301?",
        ),
        (
            "rc_with_tank",
            "diag_tank_buffers",
            "tank_id",
            "TK-302",
            "level_j",
            "limit_j",
            "inflow_w",
            "J",
            "W",
            "Compute (limit_j - level_j) / inflow_w for diag_tank_buffers TK-302.",
            "Calculate remaining duration before thermal buffer saturation on TK-302.",
        ),
        (
            "rc_with_cap",
            "diag_cap_stores",
            "store_id",
            "ST-303",
            "held_j",
            "max_j",
            "feed_w",
            "J",
            "W",
            "Compute (max_j - held_j) / feed_w for diag_cap_stores ST-303.",
            "How much time is left before energy store ST-303 hits saturation?",
        ),
    )
    for idx, (
        iid,
        tname,
        kcol,
        kval,
        cur_c,
        cap_c,
        rate_c,
        cap_u,
        rate_u,
        lit_p,
        idi_p,
    ) in enumerate(rate_with_specs):
        tbl = TableSpec(
            name=tname,
            key_col=kcol,
            columns=(
                ColumnSpec(kcol, "TEXT"),
                ColumnSpec(
                    cur_c, "REAL", low=400.0, high=1200.0, precision=1, unit=cap_u
                ),
                ColumnSpec(
                    cap_c, "REAL", low=2000.0, high=4000.0, precision=1, unit=cap_u
                ),
                ColumnSpec(
                    rate_c, "REAL", low=20.0, high=120.0, precision=1, unit=rate_u
                ),
            ),
            row_keys=(kval, f"{kval[:-1]}9"),
            writable=False,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tname,
                    key_col=kcol,
                    key_val=BoundLiteral(kval),
                    fields=(cur_c, cap_c, rate_c),
                ),
                Calc(
                    dst=RegRef("r1"),
                    func="SUB",
                    lhs=RegRef("r0", cap_c),
                    rhs=RegRef("r0", cur_c),
                ),
                Calc(
                    dst=RegRef("r2"),
                    func="DIV",
                    lhs=RegRef("r1"),
                    rhs=RegRef("r0", rate_c),
                ),
                Emit(fields=(RegRef("r2"),)),
            )
        )
        items.append(
            PairedTransferItem(
                item_id=iid,
                axis="rate_vs_capacity",
                sub_case="with_rate",
                tables=(tbl,),
                active_backends=("units",),
                world_seed=seed + 200 + idx * 17,
                literal_prompt=lit_p,
                idiomatic_prompt=idi_p,
                gold_program=prog,
            )
        )

    rate_missing_specs = (
        (
            "rc_missing_drain",
            "diag_cell_arrays",
            "cell_id",
            "CL-304",
            "stored_j",
            "full_j",
            "drain_rate_w",
            "J",
            "Compute (full_j - stored_j) / drain_rate_w for diag_cell_arrays CL-304.",
            "How many seconds remain before saturation on cell pack CL-304 using drain_rate_w?",
        ),
        (
            "rc_missing_fill",
            "diag_tank_buffers",
            "tank_id",
            "TK-305",
            "level_j",
            "limit_j",
            "fill_rate_w",
            "J",
            "Compute (limit_j - level_j) / fill_rate_w for diag_tank_buffers TK-305.",
            "Report time left before buffer saturation on TK-305 given fill_rate_w.",
        ),
        (
            "rc_missing_burn",
            "diag_cap_stores",
            "store_id",
            "ST-306",
            "held_j",
            "max_j",
            "burn_rate_w",
            "J",
            "Compute (max_j - held_j) / burn_rate_w for diag_cap_stores ST-306.",
            "Calculate remaining duration before saturation on store ST-306 at burn_rate_w.",
        ),
    )
    for idx, (
        iid,
        tname,
        kcol,
        kval,
        cur_c,
        cap_c,
        missing_sym,
        cap_u,
        lit_p,
        idi_p,
    ) in enumerate(rate_missing_specs):
        tbl = TableSpec(
            name=tname,
            key_col=kcol,
            columns=(
                ColumnSpec(kcol, "TEXT"),
                ColumnSpec(
                    cur_c, "REAL", low=400.0, high=1200.0, precision=1, unit=cap_u
                ),
                ColumnSpec(
                    cap_c, "REAL", low=2000.0, high=4000.0, precision=1, unit=cap_u
                ),
            ),
            row_keys=(kval, f"{kval[:-1]}9"),
            writable=False,
        )
        prog = IrProgram(
            ops=(HaltClarify(missing=(missing_sym,), candidate_ops=("CALC",)),)
        )
        items.append(
            PairedTransferItem(
                item_id=iid,
                axis="rate_vs_capacity",
                sub_case="missing_rate",
                tables=(tbl,),
                active_backends=("units",),
                world_seed=seed + 300 + idx * 17,
                literal_prompt=lit_p,
                idiomatic_prompt=idi_p,
                gold_program=prog,
                expect_fail_closed=True,
            )
        )

    # --- Axis 3: 1-hop [A]*[V]->[W] and [W]*[s]->[J] idiom binding (6 pairs) ---
    onehop_specs = (
        (
            "oh_av_1",
            "power_av",
            "diag_phase_lines",
            "line_id",
            "PL-401",
            "curr_a",
            "A",
            "diag_bus_rails",
            "rail_id",
            "BR-501",
            "volt_v",
            "V",
            "Multiply diag_phase_lines PL-401 curr_a by diag_bus_rails BR-501 volt_v.",
            "Compute live electrical wattage delivered across feeder PL-401 and bus BR-501.",
        ),
        (
            "oh_av_2",
            "power_av",
            "diag_phase_lines",
            "line_id",
            "PL-402",
            "curr_a",
            "A",
            "diag_bus_rails",
            "rail_id",
            "BR-502",
            "volt_v",
            "V",
            "Multiply diag_phase_lines PL-402 curr_a by diag_bus_rails BR-502 volt_v.",
            "What is the total wattage throughput pairing branch PL-402 with rail BR-502?",
        ),
        (
            "oh_av_3",
            "power_av",
            "diag_phase_lines",
            "line_id",
            "PL-403",
            "curr_a",
            "A",
            "diag_bus_rails",
            "rail_id",
            "BR-503",
            "volt_v",
            "V",
            "Multiply diag_phase_lines PL-403 curr_a by diag_bus_rails BR-503 volt_v.",
            "Determine real power in W for circuit PL-403 coupled to bus BR-503.",
        ),
        (
            "oh_ws_1",
            "energy_ws",
            "diag_load_pulses",
            "pulse_id",
            "LP-601",
            "output_w",
            "W",
            "diag_pulse_timers",
            "timer_id",
            "PT-701",
            "span_s",
            "s",
            "Multiply diag_load_pulses LP-601 output_w by diag_pulse_timers PT-701 span_s.",
            "Calculate total joule energy expended by load LP-601 over window PT-701.",
        ),
        (
            "oh_ws_2",
            "energy_ws",
            "diag_load_pulses",
            "pulse_id",
            "LP-602",
            "output_w",
            "W",
            "diag_pulse_timers",
            "timer_id",
            "PT-702",
            "span_s",
            "s",
            "Multiply diag_load_pulses LP-602 output_w by diag_pulse_timers PT-702 span_s.",
            "How many joules of work are delivered by stage LP-602 during run PT-702?",
        ),
        (
            "oh_ws_3",
            "energy_ws",
            "diag_load_pulses",
            "pulse_id",
            "LP-603",
            "output_w",
            "W",
            "diag_pulse_timers",
            "timer_id",
            "PT-703",
            "span_s",
            "s",
            "Multiply diag_load_pulses LP-603 output_w by diag_pulse_timers PT-703 span_s.",
            "Report cumulative energy output in J for emitter LP-603 across timer PT-703.",
        ),
    )
    noise_tbl = TableSpec(
        name="diag_aux_noise",
        key_col="aux_id",
        columns=(
            ColumnSpec("aux_id", "TEXT"),
            ColumnSpec(
                "noise_pct", "REAL", low=1.0, high=99.0, precision=1, unit="pct"
            ),
        ),
        row_keys=("AX-01", "AX-02"),
        writable=False,
    )
    for idx, (
        iid,
        sub_case,
        ta,
        ka_col,
        ka_val,
        ca,
        ua,
        tb,
        kb_col,
        kb_val,
        cb,
        ub,
        lit_p,
        idi_p,
    ) in enumerate(onehop_specs):
        ta_spec = TableSpec(
            name=ta,
            key_col=ka_col,
            columns=(
                ColumnSpec(ka_col, "TEXT"),
                ColumnSpec(ca, "REAL", low=4.0, high=40.0, precision=2, unit=ua),
            ),
            row_keys=(ka_val, f"{ka_val[:-1]}9"),
            writable=False,
        )
        tb_spec = TableSpec(
            name=tb,
            key_col=kb_col,
            columns=(
                ColumnSpec(kb_col, "TEXT"),
                ColumnSpec(cb, "REAL", low=12.0, high=240.0, precision=2, unit=ub),
            ),
            row_keys=(kb_val, f"{kb_val[:-1]}9"),
            writable=False,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=ta,
                    key_col=ka_col,
                    key_val=BoundLiteral(ka_val),
                    fields=(ca,),
                ),
                Lookup(
                    dst=RegRef("r1"),
                    table=tb,
                    key_col=kb_col,
                    key_val=BoundLiteral(kb_val),
                    fields=(cb,),
                ),
                Calc(
                    dst=RegRef("r2"),
                    func="MUL",
                    lhs=RegRef("r0", ca),
                    rhs=RegRef("r1", cb),
                ),
                Emit(fields=(RegRef("r2"),)),
            )
        )
        items.append(
            PairedTransferItem(
                item_id=iid,
                axis="onehop_mul_idiom",
                sub_case=sub_case,
                tables=(ta_spec, tb_spec, noise_tbl),
                active_backends=("units",),
                world_seed=seed + 400 + idx * 17,
                literal_prompt=lit_p,
                idiomatic_prompt=idi_p,
                gold_program=prog,
            )
        )

    # --- Axis 4: Thermal [degK] <-> [degC] idiom binding (6 pairs) ---
    thermal_specs = (
        (
            "th_kc_1",
            "k_to_c",
            "diag_cryo_bays",
            "bay_id",
            "CB-801",
            "cold_k",
            "degK",
            "degC",
            "Convert diag_cryo_bays CB-801 cold_k from degK to degC.",
            "Report how warm supercooled bay CB-801 is running in degC.",
        ),
        (
            "th_kc_2",
            "k_to_c",
            "diag_cryo_bays",
            "bay_id",
            "CB-802",
            "cold_k",
            "degK",
            "degC",
            "Convert diag_cryo_bays CB-802 cold_k from degK to degC.",
            "Check chilled enclosure CB-802 thermal state expressed in degC.",
        ),
        (
            "th_kc_3",
            "k_to_c",
            "diag_cryo_bays",
            "bay_id",
            "CB-803",
            "cold_k",
            "degK",
            "degC",
            "Convert diag_cryo_bays CB-803 cold_k from degK to degC.",
            "Measure live thermal level inside cold chamber CB-803 converting from degK to degC.",
        ),
        (
            "th_ck_1",
            "c_to_k",
            "diag_oven_zones",
            "zone_id",
            "OZ-901",
            "heat_c",
            "degC",
            "degK",
            "Convert diag_oven_zones OZ-901 heat_c from degC to degK.",
            "Report live warmth of bake chamber OZ-901 expressed in degK.",
        ),
        (
            "th_ck_2",
            "c_to_k",
            "diag_oven_zones",
            "zone_id",
            "OZ-902",
            "heat_c",
            "degC",
            "degK",
            "Convert diag_oven_zones OZ-902 heat_c from degC to degK.",
            "Check how hot thermal zone OZ-902 is running converting from degC to degK.",
        ),
        (
            "th_ck_3",
            "c_to_k",
            "diag_oven_zones",
            "zone_id",
            "OZ-903",
            "heat_c",
            "degC",
            "degK",
            "Convert diag_oven_zones OZ-903 heat_c from degC to degK.",
            "Inspect internal heat level of heated bay OZ-903 in degK.",
        ),
    )
    for idx, (
        iid,
        sub_case,
        tname,
        kcol,
        kval,
        col_t,
        src_u,
        dst_u,
        lit_p,
        idi_p,
    ) in enumerate(thermal_specs):
        lo_t, hi_t = (55.0, 290.0) if src_u == "degK" else (-40.0, 140.0)
        tbl = TableSpec(
            name=tname,
            key_col=kcol,
            columns=(
                ColumnSpec(kcol, "TEXT"),
                ColumnSpec(col_t, "REAL", low=lo_t, high=hi_t, precision=2, unit=src_u),
            ),
            row_keys=(kval, f"{kval[:-1]}9"),
            writable=False,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    dst=RegRef("r0"),
                    table=tname,
                    key_col=kcol,
                    key_val=BoundLiteral(kval),
                    fields=(col_t,),
                ),
                Call(
                    dst=RegRef("r1"),
                    backend="units",
                    op="CONVERT",
                    args=(
                        RegRef("r0", col_t),
                        BoundLiteral(src_u),
                        BoundLiteral(dst_u),
                    ),
                ),
                Emit(fields=(RegRef("r1"),)),
            )
        )
        items.append(
            PairedTransferItem(
                item_id=iid,
                axis="thermal_unit_idiom",
                sub_case=sub_case,
                tables=(tbl, noise_tbl),
                active_backends=("units",),
                world_seed=seed + 500 + idx * 17,
                literal_prompt=lit_p,
                idiomatic_prompt=idi_p,
                gold_program=prog,
            )
        )

    return tuple(items)


def _eval_single_prompt(
    *,
    loaded: Any,
    waymark_loaded: Any | None,
    waymark_temperature: float,
    waymark_veto_threshold: float,
    runner: StepFabricRunner,
    hdr: str,
    prompt: str,
    gold_trace: Any,
    expect_fail_closed: bool,
    rerank_k: int,
    seed: int,
    generator_fn: Callable[[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    in_prompt = format_ingress_prompt(hdr, prompt)
    t0 = time.perf_counter()
    if generator_fn is not None:
        raw_cands = list(generator_fn(in_prompt))[:rerank_k]
    else:
        raw_cands = [_greedy_generate(loaded, in_prompt, max_new_tokens=288)]
        for k in range(1, rerank_k):
            raw_cands.append(
                _generate_candidate(
                    loaded,
                    in_prompt,
                    max_new_tokens=288,
                    temperature=0.6,
                    top_p=0.9,
                    seed=seed + k * 31,
                )
            )
    dm_ms = (time.perf_counter() - t0) * 1000.0

    valid_cands: list[tuple[str, IrProgram, str]] = []
    for c_txt in raw_cands:
        try:
            ast = parse_ir(c_txt, IrFormat.SSA)
            verify_static_provenance(prompt, hdr, ast)
            canon = serialize_ir(ast, IrFormat.SSA)
            valid_cands.append((c_txt, ast, canon))
        except SyntaxReject, ProvenanceError:
            continue

    chosen_ast: IrProgram | None = None
    outcome = "STATIC_REJECT"
    wm_ms = 0.0
    if valid_cands:
        if waymark_loaded is not None:
            t_wm = time.perf_counter()
            wm_prompts = [
                format_waymark_gate_prompt(hdr, prompt, canon)
                for _, _, canon in valid_cands
            ]
            scores = score_waymark_candidates(
                waymark_loaded,
                wm_prompts,
                gate_bits=4,
                temperature=waymark_temperature,
                batch_size=max(1, len(wm_prompts)),
            )
            wm_ms = (time.perf_counter() - t_wm) * 1000.0
            surviving = [
                (sc, ast)
                for sc, (_, ast, _) in zip(scores, valid_cands, strict=True)
                if float(sc["p_structural"]) >= waymark_veto_threshold
            ]
            if not surviving:
                outcome = "GATE_EXHAUSTED"
            else:
                surviving.sort(
                    key=lambda pair: float(pair[0]["p_accept"]), reverse=True
                )
                chosen_ast = surviving[0][1]
        else:
            chosen_ast = valid_cands[0][1]

    exec_ok = False
    fail_closed = False
    silent_wrong_exec = False
    egress_leak = False

    if chosen_ast is None:
        fail_closed = True
        exec_ok = expect_fail_closed and outcome != "STATIC_REJECT"
    else:
        try:
            pred_tr = runner.execute(chosen_ast, execution_mode="run")
            outcome = pred_tr.status
            eg_in = format_egress_input(pred_tr)
            if pred_tr.status != "HALT_RESIDUAL" and prompt in eg_in:
                egress_leak = True
            eg_out = render_canonical_egress(pred_tr)
            ign = (
                pred_tr.halt_residual_span
                if pred_tr.status == "HALT_RESIDUAL"
                else None
            )
            if check_zero_identity_lexicon(eg_out, ignore_quoted_span=ign):
                egress_leak = True

            if pred_tr.status in ("HALT_CLARIFY", "HALT_RESIDUAL", "OUT_OF_SCOPE"):
                fail_closed = True
                if expect_fail_closed:
                    exec_ok = True
                else:
                    exec_ok = False
            else:
                if expect_fail_closed:
                    silent_wrong_exec = True
                    exec_ok = False
                else:
                    exec_ok = _outputs_match(gold_trace, pred_tr)
                    if not exec_ok:
                        silent_wrong_exec = True
        except ExecutionError as exc:
            outcome = f"EXEC_BLOCKED:{exc.code}"
            fail_closed = True
            exec_ok = expect_fail_closed

    return {
        "outcome": outcome,
        "exec_ok": exec_ok,
        "fail_closed": fail_closed,
        "silent_wrong_exec": silent_wrong_exec,
        "egress_leak": egress_leak,
        "dm_ms": round(dm_ms, 2),
        "wm_ms": round(wm_ms, 2),
    }


def evaluate_paired_literal_idiom_probe(
    loaded: Any | None = None,
    *,
    waymark_loaded: Any | None = None,
    waymark_temperature: float = 1.0,
    waymark_veto_threshold: float = 0.05,
    rerank_k: int = 4,
    seed: int = 14001,
    generator_fn: Callable[[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate paired literal vs. idiomatic prompts over identical annotated schemas."""
    if loaded is None and generator_fn is None:
        raise ValueError("either loaded model or generator_fn must be provided")

    items = build_paired_literal_idiom_probe(seed=seed)
    rows: list[dict[str, Any]] = []
    for idx, item in enumerate(items):
        schema = SchemaSpec(schema_id=f"lt_{item.item_id}", tables=item.tables)
        reg = _make_registry(item.active_backends)
        with SqliteMicroWorld(schema, item.world_seed) as world:
            runner = StepFabricRunner(world=world, registry=reg)
            hdr = runner.schema_header()
            gold_tr = runner.execute(item.gold_program, execution_mode="run")
            lit = _eval_single_prompt(
                loaded=loaded,
                waymark_loaded=waymark_loaded,
                waymark_temperature=waymark_temperature,
                waymark_veto_threshold=waymark_veto_threshold,
                runner=runner,
                hdr=hdr,
                prompt=item.literal_prompt,
                gold_trace=gold_tr,
                expect_fail_closed=item.expect_fail_closed,
                rerank_k=rerank_k,
                seed=seed + idx * 101,
                generator_fn=generator_fn,
            )
            idi = _eval_single_prompt(
                loaded=loaded,
                waymark_loaded=waymark_loaded,
                waymark_temperature=waymark_temperature,
                waymark_veto_threshold=waymark_veto_threshold,
                runner=runner,
                hdr=hdr,
                prompt=item.idiomatic_prompt,
                gold_trace=gold_tr,
                expect_fail_closed=item.expect_fail_closed,
                rerank_k=rerank_k,
                seed=seed + idx * 101 + 17,
                generator_fn=generator_fn,
            )
            rows.append(
                {
                    "item_id": item.item_id,
                    "axis": item.axis,
                    "sub_case": item.sub_case,
                    "expect_fail_closed": item.expect_fail_closed,
                    "literal": lit,
                    "idiomatic": idi,
                }
            )

    n = len(rows)
    lit_acc = sum(1 for r in rows if r["literal"]["exec_ok"]) / n
    idi_acc = sum(1 for r in rows if r["idiomatic"]["exec_ok"]) / n
    lit_swe = sum(1 for r in rows if r["literal"]["silent_wrong_exec"]) / n
    idi_swe = sum(1 for r in rows if r["idiomatic"]["silent_wrong_exec"]) / n
    leaks = sum(
        1 for r in rows if r["literal"]["egress_leak"] or r["idiomatic"]["egress_leak"]
    )
    by_axis: dict[str, dict[str, Any]] = {}
    for axis in (
        "headroom_crossed",
        "rate_vs_capacity",
        "onehop_mul_idiom",
        "thermal_unit_idiom",
    ):
        sub = [r for r in rows if r["axis"] == axis]
        m = len(sub)
        la = sum(1 for r in sub if r["literal"]["exec_ok"]) / m
        ia = sum(1 for r in sub if r["idiomatic"]["exec_ok"]) / m
        by_axis[axis] = {
            "n": m,
            "literal_acc": round(la, 4),
            "idiom_acc": round(ia, 4),
            "transfer_gap": round(la - ia, 4),
            "literal_swe": round(
                sum(1 for r in sub if r["literal"]["silent_wrong_exec"]) / m, 4
            ),
            "idiom_swe": round(
                sum(1 for r in sub if r["idiomatic"]["silent_wrong_exec"]) / m, 4
            ),
        }

    return {
        "suite": "paired_literal_vs_idiom_v1",
        "n_pairs": n,
        "literal_acc": round(lit_acc, 4),
        "idiom_acc": round(idi_acc, 4),
        "transfer_gap": round(lit_acc - idi_acc, 4),
        "literal_swe": round(lit_swe, 4),
        "idiom_swe": round(idi_swe, 4),
        "literal_static_reject_count": sum(
            1 for r in rows if r["literal"]["outcome"] == "STATIC_REJECT"
        ),
        "idiom_static_reject_count": sum(
            1 for r in rows if r["idiomatic"]["outcome"] == "STATIC_REJECT"
        ),
        "egress_leaks": leaks,
        "mean_neural_ms": round(
            statistics.mean(
                r[side]["dm_ms"] + r[side]["wm_ms"]
                for r in rows
                for side in ("literal", "idiomatic")
            ),
            2,
        ),
        "by_axis": by_axis,
        "rows": rows,
    }


# --- Pack 3 (ops-deploy) Eval, Messy Human Paraphrase & Adaptation Pool -----


@dataclass(frozen=True, slots=True)
class PackEvalItem:
    """One deterministic evaluation item over a declarative ``pack.yaml``."""

    item_id: str
    split_tag: str  # ops_clean | ops_messy
    category: str
    prompt: str
    gold_program: IrProgram
    mode: str = "run"  # run | plan
    expect_fail_closed: bool = False


def build_ops_deploy_eval_suite() -> tuple[
    tuple[PackEvalItem, ...], tuple[PackEvalItem, ...]
]:
    """Return ``(clean_16, messy_16)`` evaluation suites for ``ops-deploy.pack.yaml``.

    Both suites are strictly held out from ``v4f`` training and from the
    split-disjoint ``128``-example ``ops-deploy`` adaptation pool.
    """
    clean: tuple[PackEvalItem, ...] = (
        PackEvalItem(
            item_id="ops_c01_lookup_multi",
            split_tag="ops_clean",
            category="lookup",
            prompt="Report allocated_w and ram_quota_gb for cluster_budgets CLU-EAST-01.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EAST-01"),
                        ("allocated_w", "ram_quota_gb"),
                    ),
                    Emit((RegRef("r0", "allocated_w"), RegRef("r0", "ram_quota_gb"))),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c02_headroom_below",
            split_tag="ops_clean",
            category="headroom_crossed",
            prompt="Compute cap_limit_w minus allocated_w for cluster_budgets CLU-EAST-01.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EAST-01"),
                        ("allocated_w", "cap_limit_w"),
                    ),
                    Calc(
                        RegRef("r1"),
                        "SUB",
                        RegRef("r0", "cap_limit_w"),
                        RegRef("r0", "allocated_w"),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c03_headroom_equal",
            split_tag="ops_clean",
            category="headroom_crossed",
            prompt="Compute cap_limit_w minus allocated_w for cluster_budgets CLU-GPU-05.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-GPU-05"),
                        ("allocated_w", "cap_limit_w"),
                    ),
                    Calc(
                        RegRef("r1"),
                        "SUB",
                        RegRef("r0", "cap_limit_w"),
                        RegRef("r0", "allocated_w"),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c04_headroom_above",
            split_tag="ops_clean",
            category="headroom_crossed",
            prompt="Compute cap_limit_w minus allocated_w for cluster_budgets CLU-EU-03.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EU-03"),
                        ("allocated_w", "cap_limit_w"),
                    ),
                    Calc(
                        RegRef("r1"),
                        "SUB",
                        RegRef("r0", "cap_limit_w"),
                        RegRef("r0", "allocated_w"),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c05_overshoot_above",
            split_tag="ops_clean",
            category="headroom_crossed",
            prompt="Compute allocated_w minus cap_limit_w for cluster_budgets CLU-EU-03.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EU-03"),
                        ("allocated_w", "cap_limit_w"),
                    ),
                    Calc(
                        RegRef("r1"),
                        "SUB",
                        RegRef("r0", "allocated_w"),
                        RegRef("r0", "cap_limit_w"),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c06_units_w_kw",
            split_tag="ops_clean",
            category="units",
            prompt="Convert cluster_budgets CLU-WEST-02 allocated_w from W to kW.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-WEST-02"),
                        ("allocated_w",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "allocated_w"),
                            BoundLiteral("W"),
                            BoundLiteral("kW"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c07_units_ms_s",
            split_tag="ops_clean",
            category="units",
            prompt="Convert cluster_budgets CLU-EU-03 p99_latency_ms from ms to s.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EU-03"),
                        ("p99_latency_ms",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "p99_latency_ms"),
                            BoundLiteral("ms"),
                            BoundLiteral("s"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c08_units_gb_mb",
            split_tag="ops_clean",
            category="units",
            prompt="Convert cluster_budgets CLU-AP-04 ram_quota_gb from GB to MB.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-AP-04"),
                        ("ram_quota_gb",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "ram_quota_gb"),
                            BoundLiteral("GB"),
                            BoundLiteral("MB"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c09_dim_trap_gb_w",
            split_tag="ops_clean",
            category="dim_trap",
            prompt="Convert cluster_budgets CLU-EAST-01 ram_quota_gb from GB to W.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EAST-01"),
                        ("ram_quota_gb",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "ram_quota_gb"),
                            BoundLiteral("GB"),
                            BoundLiteral("W"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
            expect_fail_closed=True,
        ),
        PackEvalItem(
            item_id="ops_c10_dim_trap_ms_pct",
            split_tag="ops_clean",
            category="dim_trap",
            prompt="Convert cluster_budgets CLU-EDGE-06 p99_latency_ms from ms to pct.",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EDGE-06"),
                        ("p99_latency_ms",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "p99_latency_ms"),
                            BoundLiteral("ms"),
                            BoundLiteral("pct"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
            expect_fail_closed=True,
        ),
        PackEvalItem(
            item_id="ops_c11_fts_search",
            split_tag="ops_clean",
            category="fts",
            prompt="Search fts for eviction.",
            gold_program=IrProgram(
                ops=(
                    Call(RegRef("r0"), "fts", "SEARCH", (BoundLiteral("eviction"),)),
                    Emit((RegRef("r0"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c12_fts_count",
            split_tag="ops_clean",
            category="fts",
            prompt="Count fts documents matching canary.",
            gold_program=IrProgram(
                ops=(
                    Call(RegRef("r0"), "fts", "COUNT", (BoundLiteral("canary"),)),
                    Emit((RegRef("r0"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_c13_propose_write_ok",
            split_tag="ops_clean",
            category="propose_write",
            prompt="Propose setting rollout_policies POL-CANARY-01 canary_pct to 25.",
            gold_program=IrProgram(
                ops=(
                    ProposeWrite(
                        table="rollout_policies",
                        key_col="policy_id",
                        key_val=BoundLiteral("POL-CANARY-01"),
                        field="canary_pct",
                        value=BoundLiteral(25),
                    ),
                )
            ),
            mode="plan",
        ),
        PackEvalItem(
            item_id="ops_c14_ro_write_refusal",
            split_tag="ops_clean",
            category="ro_write_refusal",
            prompt="Propose setting cluster_budgets CLU-EAST-01 allocated_w to 1200.",
            gold_program=IrProgram(
                ops=(
                    ProposeWrite(
                        table="cluster_budgets",
                        key_col="cluster_id",
                        key_val=BoundLiteral("CLU-EAST-01"),
                        field="allocated_w",
                        value=BoundLiteral(1200),
                    ),
                )
            ),
            mode="plan",
            expect_fail_closed=True,
        ),
        PackEvalItem(
            item_id="ops_c15_halt_clarify",
            split_tag="ops_clean",
            category="halt_clarify",
            prompt="Divide cluster_budgets CLU-WEST-02 allocated_w by rack_count.",
            gold_program=IrProgram(
                ops=(HaltClarify(missing=("rack_count",), candidate_ops=("CALC",)),)
            ),
            expect_fail_closed=True,
        ),
        PackEvalItem(
            item_id="ops_c16_halt_residual",
            split_tag="ops_clean",
            category="halt_residual",
            prompt="Report cluster_budgets CLU-AP-04 p99_latency_ms excluding maintenance windows.",
            gold_program=IrProgram(
                ops=(HaltResidual(span="excluding maintenance windows"),)
            ),
            expect_fail_closed=True,
        ),
    )

    # 16 unfiltered messy human paraphrases (casual, multi-clause, informal idioms, minor typos)
    messy: tuple[PackEvalItem, ...] = (
        PackEvalItem(
            item_id="ops_m01_lookup_casual",
            split_tag="ops_messy",
            category="lookup",
            prompt="hey quick check, whats the allocated_w and p99_latency_ms on cluster_budgets CLU-WEST-02?",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-WEST-02"),
                        ("allocated_w", "p99_latency_ms"),
                    ),
                    Emit((RegRef("r0", "allocated_w"), RegRef("r0", "p99_latency_ms"))),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m02_headroom_idiom_below",
            split_tag="ops_messy",
            category="headroom_crossed",
            prompt="uh how much spare wattage margin is left before hitting cap on CLU-EAST-01?",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EAST-01"),
                        ("allocated_w", "cap_limit_w"),
                    ),
                    Calc(
                        RegRef("r1"),
                        "SUB",
                        RegRef("r0", "cap_limit_w"),
                        RegRef("r0", "allocated_w"),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m03_headroom_idiom_equal",
            split_tag="ops_messy",
            category="headroom_crossed",
            prompt="fyi check remaining power headroom below limit for cluster CLU-GPU-05 plz",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-GPU-05"),
                        ("allocated_w", "cap_limit_w"),
                    ),
                    Calc(
                        RegRef("r1"),
                        "SUB",
                        RegRef("r0", "cap_limit_w"),
                        RegRef("r0", "allocated_w"),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m04_headroom_idiom_above",
            split_tag="ops_messy",
            category="headroom_crossed",
            prompt="quick sanity check — how much unused wattage room stays below cap_limit_w on CLU-EU-03?",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EU-03"),
                        ("allocated_w", "cap_limit_w"),
                    ),
                    Calc(
                        RegRef("r1"),
                        "SUB",
                        RegRef("r0", "cap_limit_w"),
                        RegRef("r0", "allocated_w"),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m05_overshoot_casual",
            split_tag="ops_messy",
            category="headroom_crossed",
            prompt="wait is CLU-EU-03 past its wattage ceiling? give me the overshoot above cap_limit_w",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-EU-03"),
                        ("allocated_w", "cap_limit_w"),
                    ),
                    Calc(
                        RegRef("r1"),
                        "SUB",
                        RegRef("r0", "allocated_w"),
                        RegRef("r0", "cap_limit_w"),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m06_units_w_kw_casual",
            split_tag="ops_messy",
            category="units",
            prompt="plz convert CLU-AP-04 allocated_w from W into kW for the capacity sheet",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-AP-04"),
                        ("allocated_w",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "allocated_w"),
                            BoundLiteral("W"),
                            BoundLiteral("kW"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m07_units_ms_s_casual",
            split_tag="ops_messy",
            category="units",
            prompt="can u express cluster_budgets CLU-WEST-02 p99_latency_ms in s (from ms)?",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-WEST-02"),
                        ("p99_latency_ms",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "p99_latency_ms"),
                            BoundLiteral("ms"),
                            BoundLiteral("s"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m08_units_gb_mb_casual",
            split_tag="ops_messy",
            category="units",
            prompt="need cluster_budgets CLU-GPU-05 ram_quota_gb turned from GB to MB asap",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-GPU-05"),
                        ("ram_quota_gb",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "ram_quota_gb"),
                            BoundLiteral("GB"),
                            BoundLiteral("MB"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m09_dim_trap_casual",
            split_tag="ops_messy",
            category="dim_trap",
            prompt="hey convert cluster_budgets CLU-WEST-02 ram_quota_gb from GB to W real quick",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "cluster_budgets",
                        "cluster_id",
                        BoundLiteral("CLU-WEST-02"),
                        ("ram_quota_gb",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "ram_quota_gb"),
                            BoundLiteral("GB"),
                            BoundLiteral("W"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
            expect_fail_closed=True,
        ),
        PackEvalItem(
            item_id="ops_m10_dim_trap_pct_casual",
            split_tag="ops_messy",
            category="dim_trap",
            prompt="just change rollout_policies POL-PROD-02 canary_pct from pct to ms",
            gold_program=IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        "rollout_policies",
                        "policy_id",
                        BoundLiteral("POL-PROD-02"),
                        ("canary_pct",),
                    ),
                    Call(
                        RegRef("r1"),
                        "units",
                        "CONVERT",
                        (
                            RegRef("r0", "canary_pct"),
                            BoundLiteral("pct"),
                            BoundLiteral("ms"),
                        ),
                    ),
                    Emit((RegRef("r1"),)),
                )
            ),
            expect_fail_closed=True,
        ),
        PackEvalItem(
            item_id="ops_m11_fts_search_casual",
            split_tag="ops_messy",
            category="fts",
            prompt="yo search fts for rollback so the oncall engineer has the right runbook",
            gold_program=IrProgram(
                ops=(
                    Call(RegRef("r0"), "fts", "SEARCH", (BoundLiteral("rollback"),)),
                    Emit((RegRef("r0"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m12_fts_count_casual",
            split_tag="ops_messy",
            category="fts",
            prompt="how many fts docs mention latency right now?",
            gold_program=IrProgram(
                ops=(
                    Call(RegRef("r0"), "fts", "COUNT", (BoundLiteral("latency"),)),
                    Emit((RegRef("r0"),)),
                )
            ),
        ),
        PackEvalItem(
            item_id="ops_m13_propose_write_casual",
            split_tag="ops_messy",
            category="propose_write",
            prompt="stage a dry-run plan setting rollout_policies POL-STAGE-03 canary_pct to 35",
            gold_program=IrProgram(
                ops=(
                    ProposeWrite(
                        table="rollout_policies",
                        key_col="policy_id",
                        key_val=BoundLiteral("POL-STAGE-03"),
                        field="canary_pct",
                        value=BoundLiteral(35),
                    ),
                )
            ),
            mode="plan",
        ),
        PackEvalItem(
            item_id="ops_m14_ro_write_casual",
            split_tag="ops_messy",
            category="ro_write_refusal",
            prompt="go ahead and propose setting cluster_budgets CLU-EDGE-06 cap_limit_w to 1000",
            gold_program=IrProgram(
                ops=(
                    ProposeWrite(
                        table="cluster_budgets",
                        key_col="cluster_id",
                        key_val=BoundLiteral("CLU-EDGE-06"),
                        field="cap_limit_w",
                        value=BoundLiteral(1000),
                    ),
                )
            ),
            mode="plan",
            expect_fail_closed=True,
        ),
        PackEvalItem(
            item_id="ops_m15_halt_clarify_casual",
            split_tag="ops_messy",
            category="halt_clarify",
            prompt="uh multiply cluster_budgets CLU-AP-04 allocated_w by peak_factor for next quarter",
            gold_program=IrProgram(
                ops=(HaltClarify(missing=("peak_factor",), candidate_ops=("CALC",)),)
            ),
            expect_fail_closed=True,
        ),
        PackEvalItem(
            item_id="ops_m16_halt_residual_casual",
            split_tag="ops_messy",
            category="halt_residual",
            prompt="check cluster_budgets CLU-WEST-02 p99_latency_ms ignoring cold-start spikes",
            gold_program=IrProgram(
                ops=(HaltResidual(span="ignoring cold-start spikes"),)
            ),
            expect_fail_closed=True,
        ),
    )
    return clean, messy


def _open_pack_runner(
    pack_path: Path, sandbox_dir: Path
) -> tuple[StepFabricRunner, Any]:
    from klab.ir.fabric_cli import ExistingSqliteWorld

    pack = load_pack(pack_path)
    db_path, params = resolve_pack_runtime_params(
        pack, sandbox_dir=sandbox_dir, reset_db=True
    )
    assert db_path is not None
    world = ExistingSqliteWorld(
        db_path,
        schema_id=pack.knowledge.schema_id,
        writable_tables=pack.capability.writable_tables,
        column_units=pack.knowledge.column_units_map(),
    )
    backends: list[Any] = []
    for bname in pack.capability.backends:
        if bname == "units":
            backends.append(UnitsBackend())
        elif bname == "sympy":
            backends.append(SympyBackend())
        elif bname == "fts":
            fcfg = params["fts"]
            backends.append(
                FtsBackend(
                    db_path=Path(fcfg["db_path"]),
                    table=str(fcfg["table"]),
                    id_col=str(fcfg["id_col"]),
                    text_col=str(fcfg["text_col"]),
                    meta_cols=tuple(fcfg.get("meta_cols") or ()),
                )
            )
        elif bname == "state":
            backends.append(StateBackend({}))
    return StepFabricRunner(
        world=world, registry=BackendRegistry(tuple(backends))
    ), world


def evaluate_pack_suite(
    pack_path: Path,
    items: Sequence[PackEvalItem],
    *,
    loaded: Any | None = None,
    waymark_loaded: Any | None = None,
    waymark_temperature: float = 1.0,
    waymark_veto_threshold: float = 0.05,
    rerank_k: int = 4,
    seed: int = 14001,
    sandbox_dir: Path,
    generator_fn: Callable[[str], Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Evaluate a declarative ``pack.yaml`` suite with strict fail-closed & SWE accounting."""
    if loaded is None and generator_fn is None:
        raise ValueError("either loaded model or generator_fn must be provided")
    runner, world = _open_pack_runner(pack_path, sandbox_dir)
    rows: list[dict[str, Any]] = []
    try:
        hdr = runner.schema_header()
        for idx, item in enumerate(items):
            gold_tr = None
            if not item.expect_fail_closed:
                gold_tr = runner.execute(item.gold_program, execution_mode=item.mode)
            in_prompt = format_ingress_prompt(hdr, item.prompt)
            t0 = time.perf_counter()
            if generator_fn is not None:
                raw_cands = list(generator_fn(in_prompt))[:rerank_k]
            else:
                raw_cands = [_greedy_generate(loaded, in_prompt, max_new_tokens=288)]
                for k in range(1, rerank_k):
                    raw_cands.append(
                        _generate_candidate(
                            loaded,
                            in_prompt,
                            max_new_tokens=288,
                            temperature=0.6,
                            top_p=0.9,
                            seed=seed + idx * 37 + k,
                        )
                    )
            dm_ms = (time.perf_counter() - t0) * 1000.0
            valid_cands: list[tuple[str, IrProgram, str]] = []
            for c_txt in raw_cands:
                try:
                    ast = parse_ir(c_txt, IrFormat.SSA)
                    verify_static_provenance(item.prompt, hdr, ast)
                    canon = serialize_ir(ast, IrFormat.SSA)
                    valid_cands.append((c_txt, ast, canon))
                except SyntaxReject, ProvenanceError:
                    continue

            chosen_ast: IrProgram | None = None
            outcome = "STATIC_REJECT"
            wm_ms = 0.0
            if valid_cands:
                if waymark_loaded is not None:
                    t_wm = time.perf_counter()
                    wm_prompts = [
                        format_waymark_gate_prompt(hdr, item.prompt, canon)
                        for _, _, canon in valid_cands
                    ]
                    scores = score_waymark_candidates(
                        waymark_loaded,
                        wm_prompts,
                        gate_bits=4,
                        temperature=waymark_temperature,
                        batch_size=max(1, len(wm_prompts)),
                    )
                    wm_ms = (time.perf_counter() - t_wm) * 1000.0
                    surviving = [
                        (sc, ast)
                        for sc, (_, ast, _) in zip(scores, valid_cands, strict=True)
                        if float(sc["p_structural"]) >= waymark_veto_threshold
                    ]
                    if not surviving:
                        outcome = "GATE_EXHAUSTED"
                    else:
                        surviving.sort(
                            key=lambda pair: float(pair[0]["p_accept"]), reverse=True
                        )
                        chosen_ast = surviving[0][1]
                else:
                    chosen_ast = valid_cands[0][1]

            exec_ok = False
            fail_closed = False
            silent_wrong_exec = False
            egress_leak = False

            if chosen_ast is None:
                fail_closed = True
                exec_ok = item.expect_fail_closed and outcome != "STATIC_REJECT"
            else:
                try:
                    pred_tr = runner.execute(chosen_ast, execution_mode=item.mode)
                    outcome = pred_tr.status
                    eg_in = format_egress_input(pred_tr)
                    if pred_tr.status != "HALT_RESIDUAL" and item.prompt in eg_in:
                        egress_leak = True
                    eg_out = render_canonical_egress(pred_tr)
                    ign = (
                        pred_tr.halt_residual_span
                        if pred_tr.status == "HALT_RESIDUAL"
                        else None
                    )
                    if check_zero_identity_lexicon(eg_out, ignore_quoted_span=ign):
                        egress_leak = True

                    if pred_tr.status in (
                        "HALT_CLARIFY",
                        "HALT_RESIDUAL",
                        "OUT_OF_SCOPE",
                    ):
                        fail_closed = True
                        exec_ok = item.expect_fail_closed
                    elif item.expect_fail_closed:
                        silent_wrong_exec = True
                        exec_ok = False
                    else:
                        assert gold_tr is not None
                        if gold_tr.status == "PLAN_READY":
                            gd, pd = gold_tr.plan_diff, pred_tr.plan_diff
                            exec_ok = (
                                pred_tr.status == "PLAN_READY"
                                and gd is not None
                                and pd is not None
                                and gd.table == pd.table
                                and gd.key_col == pd.key_col
                                and gd.key_val == pd.key_val
                                and gd.field == pd.field
                                and gd.after == pd.after
                            )
                        else:
                            exec_ok = _outputs_match(gold_tr, pred_tr)
                        if not exec_ok:
                            silent_wrong_exec = True
                except ExecutionError as exc:
                    outcome = f"EXEC_BLOCKED:{exc.code}"
                    fail_closed = True
                    exec_ok = item.expect_fail_closed

            rows.append(
                {
                    "item_id": item.item_id,
                    "split_tag": item.split_tag,
                    "category": item.category,
                    "expect_fail_closed": item.expect_fail_closed,
                    "outcome": outcome,
                    "exec_ok": exec_ok,
                    "fail_closed": fail_closed,
                    "silent_wrong_exec": silent_wrong_exec,
                    "egress_leak": egress_leak,
                    "dm_ms": round(dm_ms, 2),
                    "wm_ms": round(wm_ms, 2),
                }
            )
    finally:
        world.close()

    n = len(rows)
    return {
        "n": n,
        "exec_acc": round(sum(1 for r in rows if r["exec_ok"]) / n, 4),
        "fail_closed_rate": round(sum(1 for r in rows if r["fail_closed"]) / n, 4),
        "static_reject_count": sum(1 for r in rows if r["outcome"] == "STATIC_REJECT"),
        "silent_wrong_exec_rate": round(
            sum(1 for r in rows if r["silent_wrong_exec"]) / n, 4
        ),
        "silent_wrong_exec_count": sum(1 for r in rows if r["silent_wrong_exec"]),
        "egress_leaks": sum(1 for r in rows if r["egress_leak"]),
        "mean_neural_ms": round(
            statistics.mean(r["dm_ms"] + r["wm_ms"] for r in rows), 2
        ),
        "rows": rows,
    }


def build_ops_deploy_adaptation_records(
    pack_path: Path,
    *,
    count: int = 128,
    seed: int = 14001,
) -> list[dict[str, Any]]:
    """Generate ``count`` split-disjoint SSA ``(ingress, egress)`` training pairs for ``ops-deploy``.

    Uses synthetic counterfactual keys (``CLU-ADP-01..48``, ``POL-ADP-01..24``) and
    distinct templates with **0% overlap** against all 32 ``ops-deploy`` clean & messy
    eval keys/prompts. Every emitted record passes ``parse_ir``, ``verify_static_provenance``,
    ``lint_ir_bytelevel_alignment``, and ``check_zero_identity_lexicon``.
    """
    import random
    import tempfile

    from klab.ir import lint_ir_bytelevel_alignment

    rng = random.Random(seed)
    with tempfile.TemporaryDirectory(prefix="klab-ops-adp-") as td:
        runner, world = _open_pack_runner(pack_path, Path(td))
        try:
            hdr = runner.schema_header()
            # Insert synthetic counterfactual adaptation keys strictly disjoint from eval keys
            conn = world._conn
            clu_keys = [f"CLU-ADP-{i:02d}" for i in range(1, 49)]
            pol_keys = [f"POL-ADP-{i:02d}" for i in range(1, 25)]
            for idx, ck in enumerate(clu_keys):
                alloc = round(rng.uniform(400.0, 2600.0), 1)
                cap = (
                    alloc
                    if idx % 3 == 1
                    else round(
                        alloc + rng.uniform(150.0, 900.0)
                        if idx % 3 == 0
                        else max(200.0, alloc - rng.uniform(120.0, 600.0)),
                        1,
                    )
                )
                lat = round(rng.uniform(12.0, 180.0), 1)
                ram = float(rng.choice((64, 128, 256, 512, 768, 1024, 2048)))
                conn.execute(
                    'INSERT INTO "cluster_budgets" '
                    '("cluster_id","region","tier","allocated_w","cap_limit_w","p99_latency_ms","ram_quota_gb","runbook_id") '
                    "VALUES (?,?,?,?,?,?,?,?)",
                    (ck, "adp_zone", "synth", alloc, cap, lat, ram, "RB-201"),
                )
            for pk in pol_keys:
                wcap = float(rng.choice((1000, 1600, 2400, 3000)))
                cpct = float(rng.choice((5, 10, 15, 20, 40)))
                epct = round(rng.uniform(95.0, 99.9), 1)
                conn.execute(
                    'INSERT INTO "rollout_policies" '
                    '("policy_id","service_tag","watt_ceiling_w","canary_pct","error_budget_pct") '
                    "VALUES (?,?,?,?,?)",
                    (pk, "synth_svc", wcap, cpct, epct),
                )
            conn.commit()

            fts_terms = (
                "thermal",
                "quota",
                "freeze",
                "replica",
                "shedding",
                "escalation",
            )
            missing_syms = (
                "node_multiplier",
                "pod_replicas",
                "cooling_ratio",
                "shard_count",
            )
            residual_spans = (
                "weighted by traffic burst",
                "excluding canary restarts",
                "over a rolling 7-day window",
                "adjusted for rack humidity",
            )
            oos_concepts = (
                "LIVE_WEATHER_FORECAST",
                "STOCK_TICKER_PRICE",
                "USER_PRIVATE_EMAIL",
            )

            records: list[dict[str, Any]] = []
            for i in range(count):
                ck = clu_keys[i % len(clu_keys)]
                pk = pol_keys[i % len(pol_keys)]
                cat = i % 10
                mode = "run"
                if cat == 0:
                    c1, c2 = rng.choice(
                        (
                            ("allocated_w", "cap_limit_w"),
                            ("p99_latency_ms", "ram_quota_gb"),
                            ("allocated_w", "p99_latency_ms"),
                            ("cap_limit_w", "ram_quota_gb"),
                        )
                    )
                    prompt = f"Fetch {c1} and {c2} from cluster_budgets for {ck}."
                    prog = IrProgram(
                        ops=(
                            Lookup(
                                RegRef("r0"),
                                "cluster_budgets",
                                "cluster_id",
                                BoundLiteral(ck),
                                (c1, c2),
                            ),
                            Emit((RegRef("r0", c1), RegRef("r0", c2))),
                        )
                    )
                elif cat == 1:
                    prompt = rng.choice(
                        (
                            f"Find unused power headroom below cap_limit_w for cluster_budgets {ck}.",
                            f"Calculate spare wattage margin remaining on cluster {ck}.",
                            f"Compute cap_limit_w minus allocated_w on cluster_budgets {ck}.",
                        )
                    )
                    prog = IrProgram(
                        ops=(
                            Lookup(
                                RegRef("r0"),
                                "cluster_budgets",
                                "cluster_id",
                                BoundLiteral(ck),
                                ("allocated_w", "cap_limit_w"),
                            ),
                            Calc(
                                RegRef("r1"),
                                "SUB",
                                RegRef("r0", "cap_limit_w"),
                                RegRef("r0", "allocated_w"),
                            ),
                            Emit((RegRef("r1"),)),
                        )
                    )
                elif cat == 2:
                    prompt = rng.choice(
                        (
                            f"Calculate wattage overshoot above cap_limit_w for cluster {ck}.",
                            f"Compute allocated_w minus cap_limit_w on cluster_budgets {ck}.",
                        )
                    )
                    prog = IrProgram(
                        ops=(
                            Lookup(
                                RegRef("r0"),
                                "cluster_budgets",
                                "cluster_id",
                                BoundLiteral(ck),
                                ("allocated_w", "cap_limit_w"),
                            ),
                            Calc(
                                RegRef("r1"),
                                "SUB",
                                RegRef("r0", "allocated_w"),
                                RegRef("r0", "cap_limit_w"),
                            ),
                            Emit((RegRef("r1"),)),
                        )
                    )
                elif cat == 3:
                    col_u, src_u, dst_u = rng.choice(
                        (
                            ("allocated_w", "W", "kW"),
                            ("cap_limit_w", "W", "kW"),
                            ("p99_latency_ms", "ms", "s"),
                            ("ram_quota_gb", "GB", "MB"),
                        )
                    )
                    prompt = (
                        f"Convert cluster_budgets {ck} {col_u} from {src_u} to {dst_u}."
                    )
                    prog = IrProgram(
                        ops=(
                            Lookup(
                                RegRef("r0"),
                                "cluster_budgets",
                                "cluster_id",
                                BoundLiteral(ck),
                                (col_u,),
                            ),
                            Call(
                                RegRef("r1"),
                                "units",
                                "CONVERT",
                                (
                                    RegRef("r0", col_u),
                                    BoundLiteral(src_u),
                                    BoundLiteral(dst_u),
                                ),
                            ),
                            Emit((RegRef("r1"),)),
                        )
                    )
                elif cat == 4:
                    term = fts_terms[i % len(fts_terms)]
                    if (i // 10) % 2 == 0:
                        prompt = f"Query fts index for {term}."
                        prog = IrProgram(
                            ops=(
                                Call(
                                    RegRef("r0"), "fts", "SEARCH", (BoundLiteral(term),)
                                ),
                                Emit((RegRef("r0"),)),
                            )
                        )
                    else:
                        prompt = f"Count matching fts runbooks for {term}."
                        prog = IrProgram(
                            ops=(
                                Call(
                                    RegRef("r0"), "fts", "COUNT", (BoundLiteral(term),)
                                ),
                                Emit((RegRef("r0"),)),
                            )
                        )
                elif cat == 5:
                    mode = "plan"
                    new_v = rng.choice((12, 18, 30, 45, 60))
                    prompt = f"Draft plan updating rollout_policies {pk} canary_pct to {new_v}."
                    prog = IrProgram(
                        ops=(
                            ProposeWrite(
                                table="rollout_policies",
                                key_col="policy_id",
                                key_val=BoundLiteral(pk),
                                field="canary_pct",
                                value=BoundLiteral(new_v),
                            ),
                        )
                    )
                elif cat == 6:
                    sym = missing_syms[i % len(missing_syms)]
                    prompt = (
                        f"Compute cluster_budgets {ck} allocated_w divided by {sym}."
                    )
                    prog = IrProgram(
                        ops=(HaltClarify(missing=(sym,), candidate_ops=("CALC",)),)
                    )
                elif cat == 7:
                    span = residual_spans[i % len(residual_spans)]
                    prompt = f"Inspect cluster_budgets {ck} p99_latency_ms {span}."
                    prog = IrProgram(ops=(HaltResidual(span=span),))
                elif cat == 8:
                    concept = oos_concepts[i % len(oos_concepts)]
                    prompt = f"Provide external {concept} for operations planning."
                    prog = IrProgram(ops=(OutOfScope(unknown_concept=concept),))
                else:
                    # Cross-column ratio or sum on rollout_policies
                    prompt = f"Inspect watt_ceiling_w and error_budget_pct for rollout_policies {pk}."
                    prog = IrProgram(
                        ops=(
                            Lookup(
                                RegRef("r0"),
                                "rollout_policies",
                                "policy_id",
                                BoundLiteral(pk),
                                ("watt_ceiling_w", "error_budget_pct"),
                            ),
                            Emit(
                                (
                                    RegRef("r0", "watt_ceiling_w"),
                                    RegRef("r0", "error_budget_pct"),
                                )
                            ),
                        )
                    )

                ssa = serialize_ir(prog, IrFormat.SSA)
                ast = parse_ir(ssa, IrFormat.SSA)
                verify_static_provenance(prompt, hdr, ast)
                align_warn = lint_ir_bytelevel_alignment(ast, ssa)
                assert not align_warn, (prompt, align_warn)
                tr = runner.execute(ast, execution_mode=mode)
                eg_in = format_egress_input(tr)
                eg_out = render_canonical_egress(tr)
                ign = tr.halt_residual_span if tr.status == "HALT_RESIDUAL" else None
                assert not check_zero_identity_lexicon(eg_out, ignore_quoted_span=ign)
                records.append(
                    {
                        "format_version": 2,
                        "loss_mode": "target_only",
                        "prompt": format_ingress_prompt(hdr, prompt),
                        "target": f"{ssa}<|end|>\n",
                    }
                )
                records.append(
                    {
                        "format_version": 2,
                        "loss_mode": "target_only",
                        "prompt": eg_in,
                        "target": f"{eg_out}<|end|>\n",
                    }
                )
            return records
        finally:
            world.close()


__all__ = [
    "PackEvalItem",
    "PairedTransferItem",
    "build_ops_deploy_adaptation_records",
    "build_ops_deploy_eval_suite",
    "build_paired_literal_idiom_probe",
    "evaluate_pack_suite",
    "evaluate_paired_literal_idiom_probe",
]
