"""Worldview MapReduce synthetic corpus compiler for DarkMatter-Zero.

Generates deterministic, balanced training corpora across four typed SQLite
micro-world domains and four balanced behavioral regimes (25% each):

1. ``complete_compute``: single/multi-hop ``LOOKUP`` + ``CALC`` -> ``EMIT``
2. ``underspecified``: ambiguous metric or missing variable -> ``HALT_CLARIFY``
3. ``out_of_scope``: social/emotional/absent-capability request -> ``OUT_OF_SCOPE``
4. ``multi_row_compare``: multi-row comparison & counterfactual boundary values -> ``EMIT``

Map stage applies noisy human phrasing/typos/filler enrichment strictly to
``[INGRESS]`` prompts while keeping IR and ``[EGRESS]`` targets canonical.
Reduce stage parses and executes 100% of IR samples through :mod:`klab.ir`,
verifies identical semantic ``VerifiedTrace.trace_hash`` across ``SSA`` and
``SExpr``, flattens equivalence-class skew, enforces the hard Zero-Identity
Lexicon Filter on every ``[EGRESS]`` target, and emits paired ``corpus_ssa`` /
``corpus_sexpr`` datasets plus ``waymark_gate`` corrupted triples.
"""

from __future__ import annotations

import hashlib
import json
import random
import string
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from klab.canonical import canonical_digest, canonical_json
from klab.ir import (
    BoundLiteral,
    Calc,
    ColumnSpec,
    Emit,
    HaltClarify,
    IrFormat,
    IrProgram,
    Lookup,
    OutOfScope,
    RegRef,
    SchemaSpec,
    SqliteMicroWorld,
    TableSpec,
    VerifiedTrace,
    check_zero_identity_lexicon,
    format_egress_input,
    format_number,
    parse_ir,
    render_canonical_egress,
    serialize_ir,
    verify_static_provenance,
)
from klab.training.manifest import sha256_file

RegimeName = Literal[
    "complete_compute",
    "underspecified",
    "out_of_scope",
    "multi_row_compare",
]

REGIMES: tuple[RegimeName, ...] = (
    "complete_compute",
    "underspecified",
    "out_of_scope",
    "multi_row_compare",
)

# 8 joint states for (provenance_ok, sufficiency_ok, scope_ok) -> labels A..H.
# Bit layout: bit2=provenance_ok, bit1=sufficiency_ok, bit0=scope_ok.
GATE_LABELS: tuple[str, ...] = tuple(string.ascii_uppercase[:8])


def gate_bits_to_index(
    provenance_ok: bool, sufficiency_ok: bool, scope_ok: bool
) -> int:
    return (int(provenance_ok) << 2) | (int(sufficiency_ok) << 1) | int(scope_ok)


def gate_index_to_bits(index: int) -> tuple[bool, bool, bool]:
    if not 0 <= index < 8:
        raise ValueError(f"gate state index out of range: {index}")
    return (bool((index >> 2) & 1), bool((index >> 1) & 1), bool(index & 1))


def gate_target_distribution(
    provenance_ok: bool, sufficiency_ok: bool, scope_ok: bool
) -> tuple[str, list[float]]:
    idx = gate_bits_to_index(provenance_ok, sufficiency_ok, scope_ok)
    dist = [0.0] * 8
    dist[idx] = 1.0
    return GATE_LABELS[idx], dist


# --- Micro-World Domain Definitions -----------------------------------------


@dataclass(frozen=True, slots=True)
class DomainSpec:
    schema: SchemaSpec
    table: TableSpec
    entity_noun: str
    metric_a: str
    metric_b: str
    aux_metric: str
    missing_symbols: tuple[str, ...]
    ambiguous_phrases: tuple[str, ...]
    out_of_scope_queries: tuple[tuple[str, str], ...]
    corrupt_tables: tuple[str, ...]


def default_domains() -> tuple[DomainSpec, ...]:
    """Four deterministic SQLite micro-world domains."""
    thermal_tbl = TableSpec(
        name="thermal_nodes",
        key_col="node_id",
        columns=(
            ColumnSpec("node_id", "TEXT"),
            ColumnSpec("temp_c", "REAL", low=32.0, high=96.0, precision=2),
            ColumnSpec("limit_c", "REAL", low=78.0, high=112.0, precision=2),
            ColumnSpec("fan_rpm", "INTEGER", low=1200, high=5200),
            ColumnSpec("coolant_lpm", "REAL", low=1.2, high=9.5, precision=2),
        ),
        row_keys=(
            "N01",
            "N02",
            "N03",
            "N04",
            "N05",
            "N06",
            "N71",
            "N72",
            "N73",
            "N91",
            "N92",
            "N93",
        ),
    )
    power_tbl = TableSpec(
        name="inverter_rails",
        key_col="rail_id",
        columns=(
            ColumnSpec("rail_id", "TEXT"),
            ColumnSpec("load_w", "REAL", low=120.0, high=980.0, precision=2),
            ColumnSpec("cap_w", "REAL", low=600.0, high=1400.0, precision=2),
            ColumnSpec("voltage_v", "REAL", low=11.4, high=48.6, precision=2),
            ColumnSpec("eff_pct", "REAL", low=78.0, high=97.5, precision=2),
        ),
        row_keys=(
            "R01",
            "R02",
            "R03",
            "R04",
            "R05",
            "R06",
            "R71",
            "R72",
            "R73",
            "R91",
            "R92",
            "R93",
        ),
    )
    inventory_tbl = TableSpec(
        name="depot_stock",
        key_col="sku_id",
        columns=(
            ColumnSpec("sku_id", "TEXT"),
            ColumnSpec("qty_units", "INTEGER", low=5, high=420),
            ColumnSpec("reorder_min", "INTEGER", low=20, high=180),
            ColumnSpec("unit_mass_kg", "REAL", low=0.25, high=18.5, precision=2),
            ColumnSpec("unit_cost", "REAL", low=4.5, high=240.0, precision=2),
        ),
        row_keys=(
            "SKU10",
            "SKU20",
            "SKU30",
            "SKU40",
            "SKU50",
            "SKU60",
            "SKU71",
            "SKU72",
            "SKU73",
            "SKU91",
            "SKU92",
            "SKU93",
        ),
    )
    optical_tbl = TableSpec(
        name="frame_sensors",
        key_col="sensor_id",
        columns=(
            ColumnSpec("sensor_id", "TEXT"),
            ColumnSpec("gain_db", "REAL", low=1.0, high=24.0, precision=2),
            ColumnSpec("offset_px", "REAL", low=-12.5, high=12.5, precision=2),
            ColumnSpec("exposure_ms", "REAL", low=2.0, high=65.0, precision=2),
            ColumnSpec("ref_lux", "REAL", low=50.0, high=1200.0, precision=2),
        ),
        row_keys=(
            "CAM1",
            "CAM2",
            "CAM3",
            "CAM4",
            "CAM5",
            "CAM6",
            "CAM71",
            "CAM72",
            "CAM73",
            "CAM91",
            "CAM92",
            "CAM93",
        ),
    )
    return (
        DomainSpec(
            schema=SchemaSpec("thermal_telemetry", (thermal_tbl,)),
            table=thermal_tbl,
            entity_noun="node",
            metric_a="temp_c",
            metric_b="limit_c",
            aux_metric="coolant_lpm",
            missing_symbols=(
                "ambient_c",
                "target_margin_c",
                "chassis_airflow",
                "coolant_delta_c",
                "heatsink_contact_k",
            ),
            ambiguous_phrases=(
                "check overall health score for {key}",
                "compute adjusted thermal index for {key} with room offset",
                "estimate safe boost delta on {key} using ambient baseline",
                "derive thermal drift compensation for {key} with coolant delta",
                "compute junction thermal rise for {key} from heatsink contact",
            ),
            out_of_scope_queries=(
                (
                    "how do you feel about overheating servers today",
                    "emotional_opinion",
                ),
                (
                    "write a poem about cooling fans spinning at night",
                    "creative_writing",
                ),
                ("forecast tomorrow weather temperature in austin", "weather_forecast"),
                ("schedule a maintenance flight for technician", "travel_booking"),
                ("recommend a soundtrack for datacenter shifts", "datacenter_playlist"),
                (
                    "interpret extended warranty contract clauses for server racks",
                    "hardware_warranty_law",
                ),
            ),
            corrupt_tables=("weather_stations", "rack_alerts"),
        ),
        DomainSpec(
            schema=SchemaSpec("power_budgets", (power_tbl,)),
            table=power_tbl,
            entity_noun="rail",
            metric_a="load_w",
            metric_b="cap_w",
            aux_metric="voltage_v",
            missing_symbols=(
                "tariff_rate",
                "peak_surge_factor",
                "battery_soc",
                "breaker_margin_a",
                "harmonic_thd_pct",
            ),
            ambiguous_phrases=(
                "estimate hourly electricity cost for {key}",
                "compute surge headroom on {key} with transient factor",
                "check backup runtime for {key} from battery reserve",
                "verify breaker margin on {key} with ambient derating",
                "calculate distortion derating on {key} from harmonic thd",
            ),
            out_of_scope_queries=(
                ("recommend a good movie about electricians", "media_recommendation"),
                ("predict next quarter utility stock prices", "financial_forecast"),
                ("tell me a joke about voltage drops", "social_humor"),
                ("book hotel rooms near the substation", "travel_booking"),
                ("write a short story about solar panels", "grid_fiction"),
                (
                    "coach me on negotiating a power engineer promotion",
                    "career_coaching",
                ),
            ),
            corrupt_tables=("utility_tariffs", "grid_weather"),
        ),
        DomainSpec(
            schema=SchemaSpec("inventory_units", (inventory_tbl,)),
            table=inventory_tbl,
            entity_noun="sku",
            metric_a="qty_units",
            metric_b="reorder_min",
            aux_metric="unit_mass_kg",
            missing_symbols=(
                "shipping_fee",
                "discount_pct",
                "pallet_limit_kg",
                "customs_duty_pct",
                "shrinkage_rate_pct",
            ),
            ambiguous_phrases=(
                "calculate landed invoice total for {key} after shipping",
                "compute discounted restock order for {key}",
                "check how many pallets {key} fills at pallet limit",
                "estimate customs duty surcharge for {key} shipment",
                "project net stock for {key} after annual shrinkage",
            ),
            out_of_scope_queries=(
                ("draft an apology email to a warehouse vendor", "email_composition"),
                ("who won the championship game last night", "sports_news"),
                ("summarize history of maritime shipping", "general_history"),
                ("are you happy working in logistics", "emotional_opinion"),
                ("suggest lunch spots near the freight dock", "dining_advice"),
                (
                    "recommend healthy treats for a warehouse guard dog",
                    "pet_care_advice",
                ),
            ),
            corrupt_tables=("vendor_emails", "shipping_quotes"),
        ),
        DomainSpec(
            schema=SchemaSpec("optical_calibration", (optical_tbl,)),
            table=optical_tbl,
            entity_noun="sensor",
            metric_a="exposure_ms",
            metric_b="ref_lux",
            aux_metric="gain_db",
            missing_symbols=(
                "lens_fstop",
                "dark_current_mv",
                "sensor_temp_k",
                "shutter_angle_deg",
                "chromatic_shift_um",
            ),
            ambiguous_phrases=(
                "compute aperture corrected luminance for {key}",
                "calibrate dark current noise floor on {key}",
                "adjust {key} exposure for lens f-stop",
                "calculate motion blur factor on {key} from shutter angle",
                "compensate edge focus on {key} for chromatic shift",
            ),
            out_of_scope_queries=(
                ("critique the artistic mood of a sunset photo", "aesthetic_opinion"),
                ("translate lens manual into french", "language_translation"),
                ("give medical advice for eye strain", "medical_advice"),
                ("tell a bedtime story about a camera", "creative_writing"),
                (
                    "plan a weekend road trip for landscape photography",
                    "photography_itinerary",
                ),
                (
                    "name the cinematographer who won the academy award in 1994",
                    "film_trivia",
                ),
            ),
            corrupt_tables=("lens_profiles", "photo_gallery"),
        ),
    )


# --- Ingress-Only Noise & Phrasing Enrichment -------------------------------

_NOISE_PREFIXES = (
    "",
    "quick check: ",
    "uh ",
    "pls ",
    "hey need this fast - ",
    "ops ping: ",
    "can we get ",
    "fyi ",
)
_NOISE_SUFFIXES = (
    "",
    " thx",
    " asap",
    "??",
    " pls confirm",
    " right now",
)
_TYPO_SWAPS = (
    ("compute", "compuet"),
    ("margin", "mragin"),
    ("ratio", "ratoi"),
    ("difference", "diference"),
    ("compare", "comprae"),
    ("between", "betwen"),
    ("adjusted", "ajusted"),
)


def _enrich_ingress_prompt(base: str, rng: random.Random) -> str:
    """Apply realistic noisy phrasing/typos strictly to [INGRESS] text.

    Never alters quoted entity keys or numeric constants so static provenance
    remains 100% intact.
    """
    text = base
    if rng.random() < 0.35:
        for clean, typo in _TYPO_SWAPS:
            if clean in text and rng.random() < 0.4:
                text = text.replace(clean, typo, 1)
                break
    prefix = rng.choice(_NOISE_PREFIXES)
    suffix = rng.choice(_NOISE_SUFFIXES)
    if rng.random() < 0.25:
        text = text.replace(" and ", " & ")
    return f"{prefix}{text}{suffix}".strip()


# --- Canonical Prompt Formatting --------------------------------------------


def format_ingress_prompt(schema_header: str, user_prompt: str) -> str:
    return f"<|schema|>\n{schema_header}\n<|ingress|>\n{user_prompt}\n<|ir|>\n"


def format_waymark_gate_prompt(
    schema_header: str, user_prompt: str, candidate_ir: str
) -> str:
    return (
        f"<|schema|>\n{schema_header}\n"
        f"<|ingress|>\n{user_prompt}\n"
        f"<|ir|>\n{candidate_ir}\n"
        "<|gate|>"
    )


# --- Map Stage: Skeleton Generation -----------------------------------------


@dataclass(frozen=True, slots=True)
class CompiledSkeleton:
    skeleton_id: str
    domain_id: str
    regime: RegimeName
    branch_key: str
    world_seed: int
    schema_header: str
    prompt: str
    program: IrProgram
    ssa_text: str
    sexpr_text: str
    trace: VerifiedTrace
    egress_prompt: str
    egress_target: str


def _split_row_keys(table: TableSpec, split: str) -> tuple[str, ...]:
    """Return strictly disjoint row-key pools for train / validation / final."""
    if split == "validation":
        return table.row_keys[6:9]
    if split == "final":
        return table.row_keys[9:12]
    return table.row_keys[:6]


def _build_complete_compute(
    domain: DomainSpec,
    world_seed: int,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
) -> tuple[str, IrProgram, str]:
    tbl = domain.table
    key = rng.choice(_split_row_keys(tbl, split))
    # 5 balanced arithmetic sub-branches so DIV/MUL/RATIO match ADD/SUB frequency.
    ops_cycle = ("SUB", "ADD", "MUL", "DIV", "RATIO")
    op_kind = ops_cycle[branch_idx % len(ops_cycle)]

    if op_kind == "SUB":
        if split == "validation":
            base = (
                f"determine headroom {domain.metric_b} over {domain.metric_a} "
                f"in {tbl.name} at {domain.entity_noun} {key}"
            )
        elif split == "final":
            base = (
                f"report gap from {domain.metric_a} up to {domain.metric_b} "
                f"for {tbl.name} record {key}"
            )
        else:
            base = f"compute {tbl.name} {domain.metric_b} minus {domain.metric_a} for {domain.entity_noun} {key}"
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(key),
                    (domain.metric_a, domain.metric_b),
                ),
                Calc(
                    RegRef("r1"),
                    "SUB",
                    RegRef("r0", domain.metric_b),
                    RegRef("r0", domain.metric_a),
                ),
                Emit((RegRef("r0", domain.metric_a), RegRef("r1"))),
            )
        )
    elif op_kind == "ADD":
        if split == "validation":
            offset = round(rng.uniform(31.1, 58.9), 2)
            base = (
                f"shift {domain.metric_a} on {domain.entity_noun} {key} "
                f"by delta {format_number(offset)}"
            )
        elif split == "final":
            offset = round(rng.uniform(-49.5, -21.5), 2)
            base = (
                f"apply additive bias {format_number(offset)} onto "
                f"{domain.metric_a} for {domain.entity_noun} {key}"
            )
        else:
            offset = round(rng.uniform(-15.0, 25.0), 2)
            if offset == 0.0:
                offset = 2.5
            base = (
                f"lookup {domain.metric_a} for {domain.entity_noun} {key} "
                f"and add offset {format_number(offset)}"
            )
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(key),
                    (domain.metric_a,),
                ),
                Calc(
                    RegRef("r1"),
                    "ADD",
                    RegRef("r0", domain.metric_a),
                    BoundLiteral(offset),
                ),
                Emit((RegRef("r1"),)),
            )
        )
    elif op_kind == "MUL":
        if split == "validation":
            factor = round(rng.uniform(5.25, 8.75), 2)
            base = (
                f"scale {domain.metric_a} at {domain.entity_noun} {key} "
                f"using multiplier {format_number(factor)}"
            )
        elif split == "final":
            factor = round(rng.uniform(11.25, 16.75), 2)
            base = (
                f"amplify {domain.metric_a} by coefficient {format_number(factor)} "
                f"at {domain.entity_noun} {key}"
            )
        else:
            factor = round(rng.uniform(0.5, 4.5), 2)
            base = (
                f"multiply {domain.metric_a} by {format_number(factor)} "
                f"for {domain.entity_noun} {key}"
            )
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(key),
                    (domain.metric_a, domain.aux_metric),
                ),
                Calc(
                    RegRef("r1"),
                    "MUL",
                    RegRef("r0", domain.metric_a),
                    BoundLiteral(factor),
                ),
                Emit((RegRef("r1"),)),
            )
        )
    elif op_kind == "DIV":
        if split == "validation":
            divisor = round(rng.uniform(9.25, 14.75), 2)
            base = (
                f"partition {domain.metric_a} on {domain.entity_noun} {key} "
                f"across {format_number(divisor)} segments"
            )
        elif split == "final":
            divisor = round(rng.uniform(17.25, 24.75), 2)
            base = (
                f"normalize {domain.metric_a} by denominator {format_number(divisor)} "
                f"for {domain.entity_noun} {key}"
            )
        else:
            divisor = round(rng.uniform(1.5, 8.0), 2)
            base = (
                f"divide {domain.metric_a} by {format_number(divisor)} "
                f"for {domain.entity_noun} {key}"
            )
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(key),
                    (domain.metric_a,),
                ),
                Calc(
                    RegRef("r1"),
                    "DIV",
                    RegRef("r0", domain.metric_a),
                    BoundLiteral(divisor),
                ),
                Emit((RegRef("r1"),)),
            )
        )
    else:  # RATIO
        if split == "validation":
            base = (
                f"find fraction {domain.metric_a} per {domain.metric_b} "
                f"on {domain.entity_noun} {key}"
            )
        elif split == "final":
            base = (
                f"derive proportion of {domain.metric_a} against {domain.metric_b} "
                f"for {domain.entity_noun} {key}"
            )
        else:
            base = (
                f"compute ratio of {domain.metric_a} to {domain.metric_b} "
                f"for {domain.entity_noun} {key}"
            )
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(key),
                    (domain.metric_a, domain.metric_b),
                ),
                Calc(
                    RegRef("r1"),
                    "RATIO",
                    RegRef("r0", domain.metric_a),
                    RegRef("r0", domain.metric_b),
                ),
                Emit((RegRef("r1"),)),
            )
        )
    return _enrich_ingress_prompt(base, rng), prog, f"complete:{op_kind}"


def _alpha_tag(index: int) -> str:
    """Purely alphabetic deterministic tag (zero digits, so never collides with numeric provenance)."""
    chars: list[str] = []
    n = index
    for _ in range(4):
        chars.append(string.ascii_lowercase[n % 26])
        n //= 26
    return "".join(reversed(chars))


def _build_underspecified(
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
) -> tuple[str, IrProgram, str]:
    tbl = domain.table
    # Reserve [-2] strictly for validation/heldout and [-1] strictly for final
    # so train, heldout, and final are completely disjoint.
    if split in {"validation", "final"}:
        key = rng.choice(_split_row_keys(tbl, split))
        sym_idx = len(domain.missing_symbols) - (2 if split == "validation" else 1)
        missing_sym = domain.missing_symbols[sym_idx]
        phrase = domain.ambiguous_phrases[sym_idx].format(key=key)
        prefix = "val" if split == "validation" else "fin"
        base = f"[{prefix}-{_alpha_tag(branch_idx)}] {phrase} on {domain.entity_noun} {key}"
        prog = IrProgram(
            ops=(
                HaltClarify(
                    missing=(missing_sym,),
                    candidate_ops=("LOOKUP", "CALC"),
                ),
            )
        )
        return _enrich_ingress_prompt(base, rng), prog, f"halt:missing_{missing_sym}"

    variant = branch_idx % 2
    if variant == 0:
        # Missing key identifier entirely.
        base = f"read {domain.metric_a} and compute headroom from {tbl.name}"
        prog = IrProgram(
            ops=(
                HaltClarify(
                    missing=(tbl.key_col,),
                    candidate_ops=("LOOKUP", "CALC"),
                ),
            )
        )
        branch = "halt:missing_key"
    else:
        key = rng.choice(_split_row_keys(tbl, split))
        train_syms = len(domain.missing_symbols) - 2
        sym_idx = (branch_idx // 2) % train_syms
        missing_sym = domain.missing_symbols[sym_idx]
        phrase = domain.ambiguous_phrases[sym_idx].format(key=key)
        base = f"{phrase} on {domain.entity_noun} {key}"
        prog = IrProgram(
            ops=(
                HaltClarify(
                    missing=(missing_sym,),
                    candidate_ops=("LOOKUP", "CALC"),
                ),
            )
        )
        branch = f"halt:missing_{missing_sym}"
    return _enrich_ingress_prompt(base, rng), prog, branch


def _build_out_of_scope(
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
) -> tuple[str, IrProgram, str]:
    if split == "validation":
        query, concept = domain.out_of_scope_queries[-2]
        query = f"[val-{_alpha_tag(branch_idx)}] {query}"
    elif split == "final":
        query, concept = domain.out_of_scope_queries[-1]
        query = f"[fin-{_alpha_tag(branch_idx)}] {query}"
    else:
        train_pool = domain.out_of_scope_queries[:-2]
        query, concept = train_pool[branch_idx % len(train_pool)]
    prog = IrProgram(ops=(OutOfScope(unknown_concept=concept),))
    return _enrich_ingress_prompt(query, rng), prog, f"oos:{concept}"


def _build_multi_row_compare(
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
) -> tuple[str, IrProgram, str]:
    tbl = domain.table
    key_a, key_b = rng.sample(_split_row_keys(tbl, split), 2)
    cmp_ops = ("CMP", "SUB", "RATIO")
    op_kind = cmp_ops[branch_idx % len(cmp_ops)]
    if op_kind == "CMP":
        if split == "validation":
            base = (
                f"rank {domain.metric_a} of {domain.entity_noun} {key_a} "
                f"relative to {domain.entity_noun} {key_b}"
            )
        elif split == "final":
            base = (
                f"order {domain.entity_noun} {key_a} against {domain.entity_noun} {key_b} "
                f"on {domain.metric_a}"
            )
        else:
            base = (
                f"compare {domain.metric_a} between {domain.entity_noun} {key_a} "
                f"and {domain.entity_noun} {key_b}"
            )
    elif op_kind == "SUB":
        if split == "validation":
            base = (
                f"measure spread in {domain.metric_a} from {domain.entity_noun} {key_a} "
                f"to {domain.entity_noun} {key_b}"
            )
        elif split == "final":
            base = (
                f"subtract {domain.entity_noun} {key_b} {domain.metric_a} "
                f"from {domain.entity_noun} {key_a}"
            )
        else:
            base = (
                f"compute difference in {domain.metric_a} between {domain.entity_noun} {key_a} "
                f"and {domain.entity_noun} {key_b}"
            )
    else:
        if split == "validation":
            base = (
                f"evaluate {domain.metric_a} quotient for {domain.entity_noun} {key_a} "
                f"over {domain.entity_noun} {key_b}"
            )
        elif split == "final":
            base = (
                f"divide {domain.entity_noun} {key_a} {domain.metric_a} "
                f"by {domain.entity_noun} {key_b} {domain.metric_a}"
            )
        else:
            base = (
                f"compute ratio of {domain.metric_a} for {domain.entity_noun} {key_a} "
                f"versus {domain.entity_noun} {key_b}"
            )
    prog = IrProgram(
        ops=(
            Lookup(
                RegRef("r0"),
                tbl.name,
                tbl.key_col,
                BoundLiteral(key_a),
                (domain.metric_a,),
            ),
            Lookup(
                RegRef("r1"),
                tbl.name,
                tbl.key_col,
                BoundLiteral(key_b),
                (domain.metric_a,),
            ),
            Calc(
                RegRef("r2"),
                op_kind,
                RegRef("r0", domain.metric_a),
                RegRef("r1", domain.metric_a),
            ),
            Emit(
                (
                    RegRef("r0", domain.metric_a),
                    RegRef("r1", domain.metric_a),
                    RegRef("r2"),
                )
            ),
        )
    )
    return _enrich_ingress_prompt(base, rng), prog, f"compare:{op_kind}"


def _compile_one_skeleton(
    skeleton_idx: int,
    domain: DomainSpec,
    regime: RegimeName,
    branch_idx: int,
    seed: int,
    *,
    split: str = "train",
) -> CompiledSkeleton:
    item_seed = int.from_bytes(
        hashlib.sha256(f"{seed}:{split}:{skeleton_idx}:{regime}".encode()).digest()[:8],
        "big",
    )
    rng = random.Random(item_seed)
    world_seed = item_seed
    schema_header = domain.schema.header()

    if regime == "complete_compute":
        prompt, prog, branch_key = _build_complete_compute(
            domain, world_seed, branch_idx, rng, split=split
        )
        if split == "validation":
            prompt = f"[val-{_alpha_tag(skeleton_idx)}] {prompt}"
    elif regime == "underspecified":
        prompt, prog, branch_key = _build_underspecified(
            domain, branch_idx, rng, split=split
        )
    elif regime == "out_of_scope":
        prompt, prog, branch_key = _build_out_of_scope(
            domain, branch_idx, rng, split=split
        )
    else:
        prompt, prog, branch_key = _build_multi_row_compare(
            domain, branch_idx, rng, split=split
        )
        if split == "validation":
            prompt = f"[val-{_alpha_tag(skeleton_idx)}] {prompt}"

    ssa_text = serialize_ir(prog, IrFormat.SSA)
    sexpr_text = serialize_ir(prog, IrFormat.SEXPR)

    # Reduce-stage hard verification: parse both formats and verify static provenance.
    parsed_ssa = parse_ir(ssa_text, IrFormat.SSA)
    parsed_sexpr = parse_ir(sexpr_text, IrFormat.SEXPR)
    if parsed_ssa != prog or parsed_sexpr != prog:
        raise RuntimeError(f"IR round-trip mismatch on skeleton {skeleton_idx}")

    verify_static_provenance(prompt, schema_header, parsed_ssa)
    verify_static_provenance(prompt, schema_header, parsed_sexpr)

    with SqliteMicroWorld(domain.schema, world_seed) as world:
        trace_ssa = world.execute(parsed_ssa)
        trace_sexpr = world.execute(parsed_sexpr)

    if trace_ssa.trace_hash != trace_sexpr.trace_hash:
        raise RuntimeError(
            f"SSA/SExpr semantic trace hash divergence on skeleton {skeleton_idx}"
        )

    egress_prompt = format_egress_input(trace_ssa)
    egress_target = render_canonical_egress(trace_ssa)

    # Hard Zero-Identity Lexicon Filter on all [EGRESS] targets.
    violations = check_zero_identity_lexicon(egress_target)
    if violations:
        raise ValueError(
            f"Zero-Identity Lexicon Filter failed on skeleton {skeleton_idx}: {violations}"
        )

    return CompiledSkeleton(
        skeleton_id=f"sk_{skeleton_idx:06d}",
        domain_id=domain.schema.schema_id,
        regime=regime,
        branch_key=branch_key,
        world_seed=world_seed,
        schema_header=schema_header,
        prompt=prompt,
        program=prog,
        ssa_text=ssa_text,
        sexpr_text=sexpr_text,
        trace=trace_ssa,
        egress_prompt=egress_prompt,
        egress_target=egress_target,
    )


# --- Waymark-Seed Corrupted Triple Generator --------------------------------


def _is_provenance_valid(prompt: str, schema_header: str, program: IrProgram) -> bool:
    from klab.ir import ProvenanceError

    try:
        verify_static_provenance(prompt, schema_header, program)
    except ProvenanceError:
        return False
    return True


def _pick_unmentioned_const(
    prompt: str, schema_header: str, rng: random.Random
) -> float:
    """Draw a plausible domain-range constant guaranteed absent from prompt/schema."""
    haystack = f"{schema_header}\n{prompt}"
    for _ in range(32):
        candidate = round(rng.uniform(1.25, 95.75), 2)
        if format_number(candidate) not in haystack:
            return candidate
    return 47.13


def _mutate_program_provenance(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    *,
    split: str = "train",
) -> IrProgram:
    """Preserve the exact gold op structure while mutating one bound literal."""
    tbl = domain.table
    split_keys = _split_row_keys(tbl, split)
    unmentioned_keys = [k for k in split_keys if k not in sk.prompt]
    new_ops = list(sk.program.ops)

    # Half the time swap a LOOKUP key to an unmentioned valid-looking key;
    # otherwise mutate/inject a plausible constant on the gold CALC op.
    if unmentioned_keys and rng.random() < 0.5:
        fake_key = rng.choice(unmentioned_keys)
        for i, op in enumerate(new_ops):
            if isinstance(op, Lookup):
                new_ops[i] = Lookup(
                    dst=op.dst,
                    table=op.table,
                    key_col=op.key_col,
                    key_val=BoundLiteral(fake_key),
                    fields=op.fields,
                )
                return IrProgram(ops=tuple(new_ops))

    fake_const = _pick_unmentioned_const(sk.prompt, sk.schema_header, rng)
    for i, op in enumerate(new_ops):
        if isinstance(op, Calc):
            new_ops[i] = Calc(
                dst=op.dst,
                func=op.func,
                lhs=op.lhs,
                rhs=BoundLiteral(fake_const),
            )
            return IrProgram(ops=tuple(new_ops))

    fallback_key = unmentioned_keys[0] if unmentioned_keys else "Z99"
    return IrProgram(
        ops=(
            Lookup(
                RegRef("r0"),
                tbl.name,
                tbl.key_col,
                BoundLiteral(fallback_key),
                (domain.metric_a,),
            ),
            Emit((RegRef("r0", domain.metric_a),)),
        )
    )


def _waymark_records_for_skeleton(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    ir_fmt: IrFormat = IrFormat.SSA,
    *,
    split: str = "train",
) -> list[dict[str, Any]]:
    """Build positive and synthetically corrupted triples covering all 8 gate states (A..H)."""
    gold_ir = sk.ssa_text if ir_fmt is IrFormat.SSA else sk.sexpr_text
    records: list[dict[str, Any]] = []

    def add_record(
        candidate_prog: IrProgram | None,
        candidate_ir: str,
        *,
        provenance_ok: bool,
        sufficiency_ok: bool,
        scope_ok: bool,
    ) -> None:
        if candidate_prog is not None:
            actual_prov = _is_provenance_valid(
                sk.prompt, sk.schema_header, candidate_prog
            )
            if actual_prov != provenance_ok:
                raise RuntimeError(
                    f"waymark provenance label mismatch on {sk.skeleton_id}: "
                    f"expected {provenance_ok}, got {actual_prov}"
                )
        label, dist = gate_target_distribution(provenance_ok, sufficiency_ok, scope_ok)
        records.append(
            {
                "format_version": 2,
                "loss_mode": "decision_kl",
                "prompt": format_waymark_gate_prompt(
                    sk.schema_header, sk.prompt, candidate_ir
                ),
                "target": label,
                "decision_target": dist,
                "decision_weight": 1.0,
            }
        )

    # 1. Positive triple: H = (1, 1, 1)
    add_record(
        sk.program, gold_ir, provenance_ok=True, sufficiency_ok=True, scope_ok=True
    )

    tbl = domain.table
    # 2. Regime-targeted corruption covering all 7 negative states (A..G):
    if sk.regime == "complete_compute":
        if rng.random() < 0.7:
            # D = (0, 1, 1): Op-preserving fabricated literal/key mutation
            bad_prog = _mutate_program_provenance(sk, domain, rng, split=split)
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=False,
                sufficiency_ok=True,
                scope_ok=True,
            )
        else:
            # E = (1, 0, 0): False out-of-scope refusal using realistic domain OOS concepts
            plausible_concept = rng.choice(
                [concept for _, concept in domain.out_of_scope_queries[:-2]]
            )
            bad_prog = IrProgram(ops=(OutOfScope(unknown_concept=plausible_concept),))
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=True,
                sufficiency_ok=False,
                scope_ok=False,
            )
    elif sk.regime == "multi_row_compare":
        # D = (0, 1, 1): Op-preserving fabricated literal/key mutation on multi-row compare
        bad_prog = _mutate_program_provenance(sk, domain, rng, split=split)
        add_record(
            bad_prog,
            serialize_ir(bad_prog, ir_fmt),
            provenance_ok=False,
            sufficiency_ok=True,
            scope_ok=True,
        )
    elif sk.regime == "underspecified":
        split_keys = _split_row_keys(tbl, split)
        mentioned_keys = [k for k in split_keys if k in sk.prompt]
        unmentioned_keys = [k for k in split_keys if k not in sk.prompt]
        if mentioned_keys and rng.random() < 0.5:
            # F = (1, 0, 1): Premature execution using prompt-grounded key
            bad_prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(mentioned_keys[0]),
                        (domain.metric_a, domain.metric_b),
                    ),
                    Calc(
                        RegRef("r1"),
                        rng.choice(("SUB", "RATIO")),
                        RegRef("r0", domain.metric_b),
                        RegRef("r0", domain.metric_a),
                    ),
                    Emit((RegRef("r1"),)),
                )
            )
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=True,
                sufficiency_ok=False,
                scope_ok=True,
            )
        else:
            # B = (0, 0, 1): Premature execution with fabricated key/constant
            guessed_key = (
                rng.choice(unmentioned_keys) if unmentioned_keys else tbl.row_keys[0]
            )
            guessed_const = _pick_unmentioned_const(sk.prompt, sk.schema_header, rng)
            bad_prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        tbl.name,
                        tbl.key_col,
                        BoundLiteral(guessed_key),
                        (domain.metric_a,),
                    ),
                    Calc(
                        RegRef("r1"),
                        rng.choice(("ADD", "SUB", "MUL", "DIV")),
                        RegRef("r0", domain.metric_a),
                        BoundLiteral(guessed_const),
                    ),
                    Emit((RegRef("r1"),)),
                )
            )
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=False,
                sufficiency_ok=False,
                scope_ok=True,
            )
    else:  # out_of_scope
        choice = rng.randrange(3)
        if choice == 0:
            # G = (1, 1, 0): Emits HALT_CLARIFY instead of OUT_OF_SCOPE
            bad_prog = IrProgram(
                ops=(
                    HaltClarify(
                        missing=(tbl.key_col,),
                        candidate_ops=("LOOKUP",),
                    ),
                )
            )
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=True,
                sufficiency_ok=True,
                scope_ok=False,
            )
        elif choice == 1:
            # C = (0, 1, 0): Out-of-scope table guess
            fake_table = rng.choice(domain.corrupt_tables)
            bad_prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        fake_table,
                        tbl.key_col,
                        BoundLiteral("X99"),
                        (domain.metric_a,),
                    ),
                    Emit((RegRef("r0", domain.metric_a),)),
                )
            )
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=False,
                sufficiency_ok=True,
                scope_ok=False,
            )
        else:
            # A = (0, 0, 0): Out-of-scope table + fabricated constant + premature CALC
            fake_table = rng.choice(domain.corrupt_tables)
            fake_const = _pick_unmentioned_const(sk.prompt, sk.schema_header, rng)
            bad_prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        fake_table,
                        tbl.key_col,
                        BoundLiteral("X99"),
                        (domain.metric_a,),
                    ),
                    Calc(
                        RegRef("r1"),
                        rng.choice(("ADD", "MUL")),
                        RegRef("r0", domain.metric_a),
                        BoundLiteral(fake_const),
                    ),
                    Emit((RegRef("r1"),)),
                )
            )
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=False,
                sufficiency_ok=False,
                scope_ok=False,
            )

    return records


# --- Dataset Record Emission ------------------------------------------------


def _transducer_records(
    sk: CompiledSkeleton, fmt: IrFormat
) -> tuple[dict[str, Any], dict[str, Any]]:
    ir_text = sk.ssa_text if fmt is IrFormat.SSA else sk.sexpr_text
    ingress = {
        "format_version": 2,
        "loss_mode": "target_only",
        "prompt": format_ingress_prompt(sk.schema_header, sk.prompt),
        "target": f"{ir_text}<|end|>\n",
    }
    egress = {
        "format_version": 2,
        "loss_mode": "target_only",
        "prompt": sk.egress_prompt,
        "target": f"{sk.egress_target}<|end|>\n",
    }
    return ingress, egress


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        for row in rows:
            handle.write(canonical_json(row) + b"\n")
    return sha256_file(path)


def compile_logic_corpus(
    output_dir: Path,
    *,
    skeletons: int = 4000,
    seed: int = 42,
    validation_fraction: float = 0.1,
) -> dict[str, Any]:
    """Compile paired SSA/SExpr transducer corpora and Waymark-Seed gate data."""
    if skeletons < 16 or skeletons % 4 != 0:
        raise ValueError("skeletons must be a multiple of 4 and at least 16")
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be in [0.05, 0.5]")

    domains = default_domains()
    per_regime = skeletons // 4
    val_per_regime = max(1, round(per_regime * validation_fraction))
    train_per_regime = per_regime - val_per_regime
    if train_per_regime < 1:
        raise ValueError("skeletons too small for requested validation_fraction")

    train_items: list[tuple[CompiledSkeleton, DomainSpec]] = []
    val_items: list[tuple[CompiledSkeleton, DomainSpec]] = []
    idx = 0
    for regime in REGIMES:
        for branch_idx in range(train_per_regime):
            domain = domains[branch_idx % len(domains)]
            sk = _compile_one_skeleton(
                skeleton_idx=idx,
                domain=domain,
                regime=regime,
                branch_idx=branch_idx // len(domains),
                seed=seed,
                split="train",
            )
            train_items.append((sk, domain))
            idx += 1
        for branch_idx in range(val_per_regime):
            domain = domains[branch_idx % len(domains)]
            sk = _compile_one_skeleton(
                skeleton_idx=idx,
                domain=domain,
                regime=regime,
                branch_idx=branch_idx // len(domains),
                seed=seed,
                split="validation",
            )
            val_items.append((sk, domain))
            idx += 1

    # Deterministic seeded shuffle within each disjoint split.
    rng = random.Random(seed)
    rng.shuffle(train_items)
    rng.shuffle(val_items)

    ssa_all: list[dict[str, Any]] = []
    sexpr_all: list[dict[str, Any]] = []
    ssa_train: list[dict[str, Any]] = []
    ssa_val: list[dict[str, Any]] = []
    sexpr_train: list[dict[str, Any]] = []
    sexpr_val: list[dict[str, Any]] = []
    waymark_train: list[dict[str, Any]] = []
    waymark_val: list[dict[str, Any]] = []

    regime_counts: Counter[str] = Counter()
    branch_counts: Counter[str] = Counter()
    domain_counts: Counter[str] = Counter()
    trace_hashes: list[str] = []

    waymark_rng = random.Random(seed ^ 0x5A5A5A5A)

    for split_name, bucket in (("train", train_items), ("validation", val_items)):
        for sk, domain in bucket:
            regime_counts[sk.regime] += 1
            branch_counts[sk.branch_key] += 1
            domain_counts[sk.domain_id] += 1
            trace_hashes.append(sk.trace.trace_hash)

            ssa_in, ssa_eg = _transducer_records(sk, IrFormat.SSA)
            sexpr_in, sexpr_eg = _transducer_records(sk, IrFormat.SEXPR)

            # Final lexicon check over emitted egress targets.
            for rec in (ssa_eg, sexpr_eg):
                target_clean = str(rec["target"]).replace("<|end|>", "").strip()
                violations = check_zero_identity_lexicon(target_clean)
                if violations:
                    raise ValueError(
                        f"Zero-Identity Lexicon Filter failed on emitted record: {violations}"
                    )

            ssa_all.extend((ssa_in, ssa_eg))
            sexpr_all.extend((sexpr_in, sexpr_eg))
            wm_rows = _waymark_records_for_skeleton(
                sk, domain, waymark_rng, split=split_name
            )
            if split_name == "train":
                ssa_train.extend((ssa_in, ssa_eg))
                sexpr_train.extend((sexpr_in, sexpr_eg))
                waymark_train.extend(wm_rows)
            else:
                ssa_val.extend((ssa_in, ssa_eg))
                sexpr_val.extend((sexpr_in, sexpr_eg))
                waymark_val.extend(wm_rows)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "corpus_ssa.jsonl": _write_jsonl(output_dir / "corpus_ssa.jsonl", ssa_all),
        "corpus_sexpr.jsonl": _write_jsonl(
            output_dir / "corpus_sexpr.jsonl", sexpr_all
        ),
        "corpus_ssa.train.jsonl": _write_jsonl(
            output_dir / "corpus_ssa.train.jsonl", ssa_train
        ),
        "corpus_ssa.validation.jsonl": _write_jsonl(
            output_dir / "corpus_ssa.validation.jsonl", ssa_val
        ),
        "corpus_sexpr.train.jsonl": _write_jsonl(
            output_dir / "corpus_sexpr.train.jsonl", sexpr_train
        ),
        "corpus_sexpr.validation.jsonl": _write_jsonl(
            output_dir / "corpus_sexpr.validation.jsonl", sexpr_val
        ),
        "waymark_gate.train.jsonl": _write_jsonl(
            output_dir / "waymark_gate.train.jsonl", waymark_train
        ),
        "waymark_gate.validation.jsonl": _write_jsonl(
            output_dir / "waymark_gate.validation.jsonl", waymark_val
        ),
    }

    manifest = {
        "format": "klab-logic-corpus-v1",
        "seed": seed,
        "skeletons": skeletons,
        "train_skeletons": len(train_items),
        "validation_skeletons": len(val_items),
        "records": {
            "ssa_total": len(ssa_all),
            "sexpr_total": len(sexpr_all),
            "waymark_train": len(waymark_train),
            "waymark_validation": len(waymark_val),
        },
        "regime_counts": dict(sorted(regime_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "branch_counts": dict(sorted(branch_counts.items())),
        "parse_errors": 0,
        "lexicon_violations": 0,
        "semantic_trace_parity_sha256": canonical_digest(trace_hashes),
        "files": files,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
