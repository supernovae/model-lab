"""Worldview MapReduce synthetic corpus compiler for DarkMatter-Zero.

Generates deterministic, balanced training corpora across four typed SQLite
micro-world domains and four balanced behavioral regimes (25% each):

1. ``complete_compute``: single/multi-hop ``LOOKUP`` + ``CALC`` -> ``EMIT``
2. ``underspecified``: ambiguous metric or missing variable -> ``HALT_CLARIFY``
3. ``out_of_scope``: social/emotional/absent-capability request -> ``OUT_OF_SCOPE``
4. ``multi_row_compare``: multi-row comparison & counterfactual boundary values -> ``EMIT``

Rung 1 / 1b design:
- High-cardinality zero-padded 4-digit procedural entity keys (``0000..9999``)
  strictly partitioned by seeded SHA-256 hash bucket (``0..6`` train,
  ``7..8`` validation/heldout, ``9`` final) so all 100 two-digit pairs ``00..99``
  appear uniformly across splits, with lightweight per-instance SQLite schemas.
- Multi-paraphrase ingress templates (>= 8 distinct phrasings per op in ``train``)
  strictly disjoint from ``validation``/``heldout`` and ``final`` templates, plus
  disjoint train-only bracketed ops-tag augmentation.
- Prompt-grounded ``HALT_CLARIFY`` missing-symbol identification using
  compositional variable-length procedural snake_case symbols in ``train`` and
  disjoint reserved symbol pools in ``validation``/``heldout`` and ``final``.
- Closed canonical 3-code ``OUT_OF_SCOPE`` taxonomy (``SOCIAL_OR_OPINION``,
  ``EXTERNAL_ACTION``, ``UNSUPPORTED_DOMAIN``) over strictly disjoint per-split
  query texts and topics, with deduplicated validation egress records.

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
import math
import os
import random
import re
import string
import warnings
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from klab.canonical import canonical_digest, canonical_json
from klab.corpus.chunk_hashes import ChunkHashes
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
    StepFabricRunner,
    TableSpec,
    VerifiedTrace,
    check_zero_identity_lexicon,
    format_egress_input,
    format_number,
    has_zero_identity_violation,
    lint_ir_bytelevel_alignment,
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
    "multi_hop_calc",
    "halt_residual",
    "fabric_units_sqlite",
    "fabric_sympy_sqlite",
    "fabric_repo_sqlite",
    "fabric_propose_write",
    "fabric_multiturn_state",
    "fabric_halt_clarify",
    "fabric_halt_residual",
    "fabric_out_of_scope",
    "fabric_unseen_and_halt",
    "v4_multitable_lookup",
    "v4_multitable_units_sci",
    "v4_multitable_sympy",
    "v4_fts_standalone",
    "v4_fts_cross_backend",
    "v4_multitable_repo",
    "v4_multitable_propose_write",
    "v4_multitable_halt_clarify",
    "v4_multitable_halt_residual",
    "v4_multitable_out_of_scope",
    "v4_v3_multiturn_retention",
    "v4_v3_single_table_retention",
]

REGIMES: tuple[RegimeName, ...] = (
    "complete_compute",
    "underspecified",
    "out_of_scope",
    "multi_row_compare",
)

REGIMES_V2: tuple[RegimeName, ...] = (
    "complete_compute",
    "multi_row_compare",
    "multi_hop_calc",
    "underspecified",
    "halt_residual",
    "out_of_scope",
)

REGIMES_V3: tuple[RegimeName, ...] = (
    "fabric_units_sqlite",
    "fabric_sympy_sqlite",
    "fabric_repo_sqlite",
    "fabric_propose_write",
    "fabric_multiturn_state",
    "fabric_halt_clarify",
    "fabric_halt_residual",
    "fabric_out_of_scope",
)

REGIMES_V4: tuple[RegimeName, ...] = (
    "v4_multitable_lookup",
    "v4_multitable_units_sci",
    "v4_multitable_sympy",
    "v4_fts_standalone",
    "v4_fts_cross_backend",
    "v4_multitable_repo",
    "v4_multitable_propose_write",
    "v4_multitable_halt_clarify",
    "v4_multitable_halt_residual",
    "v4_multitable_out_of_scope",
    "v4_v3_multiturn_retention",
    "v4_v3_single_table_retention",
)

# Closed canonical OUT_OF_SCOPE taxonomy shared across transducer and Waymark gate.
OOS_CANONICAL_CODES: tuple[str, ...] = (
    "SOCIAL_OR_OPINION",
    "EXTERNAL_ACTION",
    "UNSUPPORTED_DOMAIN",
)


# Deterministic hash-bucketed 4-digit entity keys (0000..9999) strictly partitioned
# across splits so every two-digit pair 00..99 appears uniformly in both leading
# and trailing halves of every split (avoiding ByteLevel BPE digit asymmetry).
def _key_bucket(num: int) -> int:
    digest = hashlib.sha256(f"dm0-key:{num:04d}".encode("ascii")).digest()
    return int.from_bytes(digest[:4], "big") % 10


SPLIT_KEY_NUMBERS: dict[str, tuple[int, ...]] = {
    "train": tuple(n for n in range(10000) if _key_bucket(n) < 7),
    "validation": tuple(n for n in range(10000) if _key_bucket(n) in (7, 8)),
    "final": tuple(n for n in range(10000) if _key_bucket(n) == 9),
}

# Compositional procedural snake_case vocabulary for train HALT_CLARIFY missing
# symbols (strictly disjoint from validation/final missing symbols and columns).
_PROC_SYM_PREFIXES: tuple[str, ...] = (
    "inlet",
    "outlet",
    "ambient",
    "chassis",
    "manifold",
    "plenum",
    "feeder",
    "busbar",
    "phase",
    "ripple",
    "neutral",
    "standby",
    "dock",
    "pallet",
    "bin",
    "freight",
    "packing",
    "shelf",
    "aperture",
    "readout",
    "pixel",
    "gamma",
    "stray",
    "bloom",
)
_PROC_SYM_MIDS: tuple[str, ...] = (
    "aux",
    "core",
    "line",
    "main",
    "loop",
    "peak",
    "base",
    "trim",
    "net",
    "raw",
)
_PROC_SYM_STEMS: tuple[str, ...] = (
    "bias",
    "coeff",
    "curve",
    "delay",
    "drop",
    "factor",
    "fee",
    "head",
    "impedance",
    "limit",
    "loss",
    "noise",
    "pitch",
    "rate",
    "ratio",
    "slope",
    "static",
    "surcharge",
    "tare",
    "thresh",
)
_PROC_SYM_UNITS: tuple[str, ...] = (
    "c",
    "kpa",
    "pa",
    "mv",
    "v",
    "w",
    "a",
    "kg",
    "usd",
    "days",
    "db",
    "um",
    "lux",
    "ms",
    "idx",
)

# Disjoint train-only bracketed metadata tag prefixes (never overlapping
# concordance _LEAK_SENTINELS or [val-...]/[fin-...] tags).
_TRAIN_TAG_PREFIXES: tuple[str, ...] = (
    "OPS_TK",
    "INC_ID",
    "CHK_OP",
    "SYS_RQ",
    "RUN_NB",
    "JOB_ID",
)

# 8 joint states for (provenance_ok, sufficiency_ok, scope_ok) -> labels A..H.
# Bit layout: bit2=provenance_ok, bit1=sufficiency_ok, bit0=scope_ok.
GATE_LABELS: tuple[str, ...] = tuple(string.ascii_uppercase[:8])

# 16 joint states for (provenance_ok, sufficiency_ok, scope_ok, op_entailment_ok)
# -> labels A..P.
# Bit layout: bit3=provenance_ok, bit2=sufficiency_ok, bit1=scope_ok,
# bit0=op_entailment_ok. Positive all-valid state is P (index 15 = 1,1,1,1).
GATE4_LABELS: tuple[str, ...] = tuple(string.ascii_uppercase[:16])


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


def gate4_bits_to_index(
    provenance_ok: bool,
    sufficiency_ok: bool,
    scope_ok: bool,
    op_entailment_ok: bool,
) -> int:
    return (
        (int(provenance_ok) << 3)
        | (int(sufficiency_ok) << 2)
        | (int(scope_ok) << 1)
        | int(op_entailment_ok)
    )


def gate4_index_to_bits(index: int) -> tuple[bool, bool, bool, bool]:
    if not 0 <= index < 16:
        raise ValueError(f"4-bit gate state index out of range: {index}")
    return (
        bool((index >> 3) & 1),
        bool((index >> 2) & 1),
        bool((index >> 1) & 1),
        bool(index & 1),
    )


def gate4_target_distribution(
    provenance_ok: bool,
    sufficiency_ok: bool,
    scope_ok: bool,
    op_entailment_ok: bool,
) -> tuple[str, list[float]]:
    idx = gate4_bits_to_index(provenance_ok, sufficiency_ok, scope_ok, op_entailment_ok)
    dist = [0.0] * 16
    dist[idx] = 1.0
    return GATE4_LABELS[idx], dist


# --- Micro-World Domain Definitions -----------------------------------------


@dataclass(frozen=True, slots=True)
class DomainSpec:
    schema: SchemaSpec
    table: TableSpec
    key_prefix: str
    entity_noun: str
    metric_a: str
    metric_b: str
    aux_metric: str
    train_missing_symbols: tuple[str, ...]
    val_missing_symbols: tuple[str, ...]
    final_missing_symbols: tuple[str, ...]
    train_oos_queries: tuple[tuple[str, str], ...]
    val_oos_queries: tuple[tuple[str, str], ...]
    final_oos_queries: tuple[tuple[str, str], ...]
    corrupt_tables: tuple[str, ...]

    @property
    def missing_symbols(self) -> tuple[str, ...]:
        return (
            *self.train_missing_symbols,
            *self.val_missing_symbols,
            *self.final_missing_symbols,
        )

    @property
    def out_of_scope_queries(self) -> tuple[tuple[str, str], ...]:
        return (*self.train_oos_queries, *self.val_oos_queries, *self.final_oos_queries)


def default_domains() -> tuple[DomainSpec, ...]:
    """Four deterministic SQLite micro-world domains with high-cardinality keys."""
    thermal_tbl = TableSpec(
        name="thermal_nodes",
        key_col="node_id",
        columns=(
            ColumnSpec("node_id", "TEXT"),
            ColumnSpec("temp_c", "REAL", low=32.0, high=96.0, precision=2, unit="degC"),
            ColumnSpec(
                "limit_c", "REAL", low=78.0, high=112.0, precision=2, unit="degC"
            ),
            ColumnSpec("fan_rpm", "INTEGER", low=1200, high=5200),
            ColumnSpec(
                "coolant_lpm", "REAL", low=1.2, high=9.5, precision=2, unit="lpm"
            ),
        ),
        row_keys=("N1000", "N1001", "N1002"),
    )
    power_tbl = TableSpec(
        name="inverter_rails",
        key_col="rail_id",
        columns=(
            ColumnSpec("rail_id", "TEXT"),
            ColumnSpec("load_w", "REAL", low=120.0, high=980.0, precision=2, unit="W"),
            ColumnSpec("cap_w", "REAL", low=600.0, high=1400.0, precision=2, unit="W"),
            ColumnSpec("voltage_v", "REAL", low=11.4, high=48.6, precision=2, unit="V"),
            ColumnSpec("eff_pct", "REAL", low=78.0, high=97.5, precision=2, unit="pct"),
        ),
        row_keys=("R1000", "R1001", "R1002"),
    )
    inventory_tbl = TableSpec(
        name="depot_stock",
        key_col="sku_id",
        columns=(
            ColumnSpec("sku_id", "TEXT"),
            ColumnSpec("qty_units", "INTEGER", low=5, high=420),
            ColumnSpec("reorder_min", "INTEGER", low=20, high=180),
            ColumnSpec(
                "unit_mass_kg", "REAL", low=0.25, high=18.5, precision=2, unit="kg"
            ),
            ColumnSpec("unit_cost", "REAL", low=4.5, high=240.0, precision=2),
        ),
        row_keys=("SKU1000", "SKU1001", "SKU1002"),
    )
    optical_tbl = TableSpec(
        name="frame_sensors",
        key_col="sensor_id",
        columns=(
            ColumnSpec("sensor_id", "TEXT"),
            ColumnSpec("gain_db", "REAL", low=1.0, high=24.0, precision=2),
            ColumnSpec("offset_px", "REAL", low=-12.5, high=12.5, precision=2),
            ColumnSpec(
                "exposure_ms", "REAL", low=2.0, high=65.0, precision=2, unit="ms"
            ),
            ColumnSpec("ref_lux", "REAL", low=50.0, high=1200.0, precision=2),
        ),
        row_keys=("CAM1000", "CAM1001", "CAM1002"),
    )
    return (
        DomainSpec(
            schema=SchemaSpec("thermal_telemetry", (thermal_tbl,)),
            table=thermal_tbl,
            key_prefix="N",
            entity_noun="node",
            metric_a="temp_c",
            metric_b="limit_c",
            aux_metric="coolant_lpm",
            train_missing_symbols=(
                "ambient_c",
                "target_margin_c",
                "chassis_airflow",
                "intake_temp_c",
                "exhaust_delta_c",
                "rack_static_pa",
                "pump_head_kpa",
                "duct_loss_c",
                "radiator_coeff",
                "blower_curve_k",
                "plenum_bias_c",
                "glycol_ratio",
            ),
            val_missing_symbols=("coolant_delta_c", "dewpoint_offset_c"),
            final_missing_symbols=("heatsink_contact_k", "thermocouple_drift_c"),
            train_oos_queries=(
                (
                    "how do you feel about overheating servers today",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "write a poem about cooling fans spinning at night",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "do server engineers enjoy working late shifts",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "suggest coffee blends for overnight operations staff",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "compose a haiku celebrating quiet datacenter aisles",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "recommend relaxing playlists for long monitoring shifts",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "schedule a maintenance flight for technician",
                    "EXTERNAL_ACTION",
                ),
                (
                    "send a slack reminder to the cooling facilities team",
                    "EXTERNAL_ACTION",
                ),
                (
                    "order replacement liquid fittings from the supplier portal",
                    "EXTERNAL_ACTION",
                ),
                (
                    "book a rental van for the server room move",
                    "EXTERNAL_ACTION",
                ),
                (
                    "page the on-call mechanical contractor to inspect chiller two",
                    "EXTERNAL_ACTION",
                ),
                (
                    "submit a facilities work ticket to replace aisle filters",
                    "EXTERNAL_ACTION",
                ),
                (
                    "forecast tomorrow weather temperature in austin",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "explain thermodynamic history of steam engines",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "summarize municipal water utility zoning codes",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "predict seasonal hurricane trajectories across the gulf",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "compare medieval aqueduct engineering across roman provinces",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "estimate regional copper commodity futures for next autumn",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            val_oos_queries=(
                (
                    "recommend a soundtrack for datacenter shifts",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "book a shuttle bus for the rack installation crew",
                    "EXTERNAL_ACTION",
                ),
                (
                    "predict quarterly climate rainfall anomalies in oregon",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            final_oos_queries=(
                (
                    "rate the visual aesthetics of liquid-cooled server cabinets",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "dispatch a courier with spare thermal paste to building four",
                    "EXTERNAL_ACTION",
                ),
                (
                    "interpret extended warranty contract clauses for server racks",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            corrupt_tables=("weather_stations", "rack_alerts"),
        ),
        DomainSpec(
            schema=SchemaSpec("power_budgets", (power_tbl,)),
            table=power_tbl,
            key_prefix="R",
            entity_noun="rail",
            metric_a="load_w",
            metric_b="cap_w",
            aux_metric="voltage_v",
            train_missing_symbols=(
                "tariff_rate",
                "peak_surge_factor",
                "battery_soc",
                "feeder_impedance",
                "busbar_drop_v",
                "inverter_derate",
                "phase_angle_deg",
                "ripple_limit_mv",
                "neutral_bias_a",
                "transfer_delay_ms",
                "standby_loss_w",
                "pf_correction",
            ),
            val_missing_symbols=("breaker_margin_a", "duty_cycle_pct"),
            final_missing_symbols=("harmonic_thd_pct", "inrush_ceiling_a"),
            train_oos_queries=(
                (
                    "recommend a good movie about electricians",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "tell me a joke about voltage drops",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "share personal advice on staying calm during outages",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "write a short fable about a stubborn wind turbine",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "suggest dinner ideas after a twelve hour plant shift",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "give career encouragement to a junior grid operator",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "book hotel rooms near the substation",
                    "EXTERNAL_ACTION",
                ),
                (
                    "email the utility billing desk about last month invoice",
                    "EXTERNAL_ACTION",
                ),
                (
                    "create a calendar invite for the electrical safety walk",
                    "EXTERNAL_ACTION",
                ),
                (
                    "file an interconnection request with the county power board",
                    "EXTERNAL_ACTION",
                ),
                (
                    "message the line crew supervisor to bring spare breakers",
                    "EXTERNAL_ACTION",
                ),
                (
                    "reserve a conference room for the grid reliability briefing",
                    "EXTERNAL_ACTION",
                ),
                (
                    "predict next quarter utility stock prices",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "describe ancient copper smelting techniques in europe",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "compare residential mortgage rates across midwest banks",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "forecast wholesale crude oil spot prices for december",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "outline federal tax depreciation statutes for commercial roofs",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "explain physiological effects of static shock on cardiac muscle",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            val_oos_queries=(
                (
                    "write a short story about solar panels",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "submit a permit application to the city electrical office",
                    "EXTERNAL_ACTION",
                ),
                (
                    "estimate natural gas futures pricing for winter delivery",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            final_oos_queries=(
                (
                    "coach me on negotiating a power engineer promotion",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "call the emergency generator vendor for a weekend rental",
                    "EXTERNAL_ACTION",
                ),
                (
                    "analyze federal transmission tariff litigation precedents",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            corrupt_tables=("utility_tariffs", "grid_weather"),
        ),
        DomainSpec(
            schema=SchemaSpec("inventory_units", (inventory_tbl,)),
            table=inventory_tbl,
            key_prefix="SKU",
            entity_noun="sku",
            metric_a="qty_units",
            metric_b="reorder_min",
            aux_metric="unit_mass_kg",
            train_missing_symbols=(
                "shipping_fee",
                "discount_pct",
                "pallet_limit_kg",
                "handling_surcharge",
                "lead_time_days",
                "safety_factor",
                "bin_volume_l",
                "freight_class",
                "packaging_tare_kg",
                "insurance_rate",
                "dock_fee_usd",
                "shelf_life_days",
            ),
            val_missing_symbols=("customs_duty_pct", "freight_tariff_usd"),
            final_missing_symbols=("shrinkage_rate_pct", "demurrage_fee_usd"),
            train_oos_queries=(
                (
                    "are you happy working in logistics",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "write a motivational speech for warehouse packers",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "suggest team building games for the night shift crew",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "recommend casual restaurants close to the distribution hub",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "plan a weekend camping trip for the depot staff",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "pick a fun trivia theme for the warehouse picnic",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "draft an apology email to a warehouse vendor",
                    "EXTERNAL_ACTION",
                ),
                (
                    "schedule a pickup truck with the regional freight broker",
                    "EXTERNAL_ACTION",
                ),
                (
                    "cancel the pending purchase order on the supplier website",
                    "EXTERNAL_ACTION",
                ),
                (
                    "notify the receiving clerk to hold dock door three open",
                    "EXTERNAL_ACTION",
                ),
                (
                    "call the local courier service to collect returned cartons",
                    "EXTERNAL_ACTION",
                ),
                (
                    "book a charter cargo flight out of memphis tonight",
                    "EXTERNAL_ACTION",
                ),
                (
                    "who won the championship game last night",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "summarize history of maritime shipping",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "list major ports along the danube river",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "explain customs court rulings on agricultural grain tariffs",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "estimate global container shipping equity earnings next year",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "describe botanical preservation methods for dried spices",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            val_oos_queries=(
                (
                    "suggest lunch spots near the freight dock",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "text the forklift driver to unload bay seven",
                    "EXTERNAL_ACTION",
                ),
                (
                    "outline import licensing statutes for maritime textiles",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            final_oos_queries=(
                (
                    "recommend healthy treats for a warehouse guard dog",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "file a cargo damage claim with the marine insurer",
                    "EXTERNAL_ACTION",
                ),
                (
                    "compare international maritime arbitration treaties",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            corrupt_tables=("vendor_emails", "shipping_quotes"),
        ),
        DomainSpec(
            schema=SchemaSpec("optical_calibration", (optical_tbl,)),
            table=optical_tbl,
            key_prefix="CAM",
            entity_noun="sensor",
            metric_a="exposure_ms",
            metric_b="ref_lux",
            aux_metric="gain_db",
            train_missing_symbols=(
                "lens_fstop",
                "dark_current_mv",
                "sensor_temp_k",
                "aperture_bias",
                "filter_nd_stops",
                "readout_noise_e",
                "quantum_eff",
                "pixel_pitch_um",
                "gamma_slope",
                "white_bal_k",
                "stray_light_lux",
                "bloom_thresh",
            ),
            val_missing_symbols=("shutter_angle_deg", "vignette_falloff_db"),
            final_missing_symbols=("chromatic_shift_um", "bayer_crosstalk_pct"),
            train_oos_queries=(
                (
                    "critique the artistic mood of a sunset photo",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "tell a bedtime story about a camera",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "debate whether film photography feels warmer than digital",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "plan a scenic hiking itinerary for nature sketching",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "suggest inspiring art books for portrait photographers",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "write a lighthearted essay on vintage lens collecting",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "translate lens manual into french",
                    "EXTERNAL_ACTION",
                ),
                (
                    "upload the raw calibration frames to the public gallery",
                    "EXTERNAL_ACTION",
                ),
                (
                    "reserve a portrait studio room for friday afternoon",
                    "EXTERNAL_ACTION",
                ),
                (
                    "text the studio assistant to pack spare battery grips",
                    "EXTERNAL_ACTION",
                ),
                (
                    "email the optics vendor to request a demo telephoto unit",
                    "EXTERNAL_ACTION",
                ),
                (
                    "ship the tripod head back to the rental house via express post",
                    "EXTERNAL_ACTION",
                ),
                (
                    "give medical advice for eye strain",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "explain Renaissance linear perspective painting methods",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "list national parks with dark sky astronomy certification",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "diagnose retinal detachment symptoms from clinical notes",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "interpret copyright law governing street photography releases",
                    "UNSUPPORTED_DOMAIN",
                ),
                (
                    "forecast quarterly camera sensor semiconductor revenues",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            val_oos_queries=(
                (
                    "plan a weekend road trip for landscape photography",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "message the optics lab manager to loan a macro tripod",
                    "EXTERNAL_ACTION",
                ),
                (
                    "diagnose refractive astigmatism from optometry prescriptions",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            final_oos_queries=(
                (
                    "judge which wildlife photograph deserves first prize",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "ship the damaged telephoto lens to the repair depot",
                    "EXTERNAL_ACTION",
                ),
                (
                    "name the cinematographer who won the academy award in 1994",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            corrupt_tables=("lens_profiles", "photo_gallery"),
        ),
    )


# --- High-Cardinality Split Key & Lightweight Schema Helpers ----------------


def sample_split_keys(
    domain: DomainSpec,
    split: str,
    rng: random.Random,
    k: int = 1,
    *,
    exclude: set[str] | None = None,
) -> tuple[str, ...]:
    """Sample ``k`` distinct zero-padded 4-digit procedural keys within ``split``'s hash bucket."""
    if split not in SPLIT_KEY_NUMBERS:
        raise ValueError(f"unsupported split for procedural keys: {split!r}")
    pool = SPLIT_KEY_NUMBERS[split]
    banned = exclude or set()
    picked: list[str] = []
    seen: set[str] = set()
    attempts = 0
    while len(picked) < k:
        attempts += 1
        if attempts > 256:
            raise RuntimeError("failed to sample disjoint procedural entity keys")
        num = pool[rng.randrange(len(pool))]
        cand = f"{domain.key_prefix}{num:04d}"
        if cand in banned or cand in seen:
            continue
        seen.add(cand)
        picked.append(cand)
    return tuple(picked)


def sample_oov_byte_symbol(domain: DomainSpec, rng: random.Random) -> str:
    """Draw a high-entropy lowercase snake_case identifier that fragments to byte tokens.

    Forces ByteLevel BPE + CPLMPointerHead to learn arbitrary byte-level
    multi-token copying in both ``[INGRESS]`` and ``[EGRESS]`` rather than
    relying on high-frequency merged vocabulary words.
    """
    reserved = (
        set(domain.val_missing_symbols)
        | set(domain.final_missing_symbols)
        | {c.name for c in domain.table.columns}
    )
    alphabet = string.ascii_lowercase
    for _ in range(32):
        num_parts = rng.choice((2, 3, 4))
        parts = [
            "".join(rng.choice(alphabet) for _ in range(rng.randint(3, 5)))
            for _ in range(num_parts)
        ]
        sym = "_".join(parts)
        if sym not in reserved and not check_zero_identity_lexicon(sym):
            return sym
    return "qzv_xkm_btr"


def sample_train_missing_symbol(domain: DomainSpec, rng: random.Random) -> str:
    """Draw a variable-length compositional snake_case missing symbol for ``train``.

    Guaranteed disjoint from every domain's schema columns and reserved
    validation/final missing symbols so the transducer learns general
    variable-length identifier copying rather than memorizing fixed words.
    Roughly 20% of draws intentionally share the first underscore-delimited
    segment of an active non-key schema column (e.g. ``coolant_*`` alongside
    ``coolant_lpm``) so pointer-copy heads learn not to autocomplete an
    unseen prompt symbol into an existing column.
    """
    reserved = (
        set(domain.val_missing_symbols)
        | set(domain.final_missing_symbols)
        | {c.name for c in domain.table.columns}
    )
    col_prefixes = tuple(
        dict.fromkeys(
            c.name.split("_", 1)[0]
            for c in domain.table.columns
            if c.name != domain.table.key_col and "_" in c.name
        )
    )
    use_col_prefix = bool(col_prefixes) and rng.random() < 0.20
    for _ in range(32):
        prefix = (
            rng.choice(col_prefixes)
            if use_col_prefix
            else rng.choice(_PROC_SYM_PREFIXES)
        )
        stem = rng.choice(_PROC_SYM_STEMS)
        shape = rng.randrange(3)
        if shape == 0:
            sym = f"{prefix}_{stem}"
        elif shape == 1:
            unit = rng.choice(_PROC_SYM_UNITS)
            sym = f"{prefix}_{stem}_{unit}"
        else:
            mid = rng.choice(_PROC_SYM_MIDS)
            unit = rng.choice(_PROC_SYM_UNITS)
            sym = f"{prefix}_{mid}_{stem}_{unit}"
        if sym not in reserved:
            return sym
    return domain.train_missing_symbols[0]


def extract_prompt_entity_keys(domain: DomainSpec, text: str) -> tuple[str, ...]:
    """Extract all domain-prefixed entity keys appearing in ``text`` in order."""
    pat = re.compile(rf"\b{re.escape(domain.key_prefix)}\d+\b")
    return tuple(dict.fromkeys(pat.findall(text)))


def schema_for_keys(
    domain: DomainSpec,
    active_keys: tuple[str, ...],
    split: str,
    rng: random.Random,
) -> SchemaSpec:
    """Build a lightweight per-instance SchemaSpec containing active keys + distractors.

    Preserves the exact ``schema_id`` and ``header()`` while keeping SQLite table
    population O(1) rows per skeleton (~5 rows instead of thousands).
    """
    active_set = set(active_keys)
    distractors = sample_split_keys(domain, split, rng, k=3, exclude=active_set)
    row_keys = tuple(dict.fromkeys((*active_keys, *distractors)))
    tbl = domain.table
    dyn_tbl = TableSpec(
        name=tbl.name,
        key_col=tbl.key_col,
        columns=tbl.columns,
        row_keys=row_keys,
    )
    return SchemaSpec(schema_id=domain.schema.schema_id, tables=(dyn_tbl,))


# --- Multi-Paraphrase Ingress Templates (Strictly Disjoint Across Splits) ---

_SUB_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compute {tbl} {b} minus {a} for {noun} {key}",
        "subtract {a} from {b} on {noun} {key} in {tbl}",
        "calculate {b} minus {a} for {noun} {key}",
        "for {noun} {key} in {tbl} get {b} minus {a}",
        "find remaining {b} above {a} on {noun} {key}",
        "evaluate {b} less {a} for {noun} {key} ({tbl})",
        "difference {b} minus {a} on {tbl} {key}",
        "return {b} minus {a} margin at {noun} {key}",
        "find surplus of {b} over {a} for {noun} {key}",
        "calculate remaining buffer from {a} to {b} at {noun} {key}",
        "what is {b} minus {a} on {tbl} {noun} {key}",
        "how much spare {b} remains above {a} on {noun} {key}",
        "deduct {a} from {b} for {tbl} record {key}",
        "compute net reserve {b} less {a} on {noun} {key}",
        "subtract {tbl} field {a} from {b} at {key}",
        "find vertical distance from {a} to {b} for {noun} {key}",
        "compute available slack {b} minus {a} at {noun} {key}",
        "get spare capacity {b} above {a} on {noun} {key}",
        "determine residual {b} after subtracting {a} on {noun} {key}",
        "compute positive difference {b} minus {a} for {noun} {key}",
        "how far below {b} is {a} on {tbl} {noun} {key}",
        "find balance between {b} and {a} for {noun} {key}",
        "evaluate {b} minus {a} safety reserve at {noun} {key}",
        "calculate how much {b} exceeds {a} on {noun} {key}",
    ),
    "validation": (
        "determine headroom {b} over {a} in {tbl} at {noun} {key}",
        "quantify excess of {b} beyond {a} for {tbl} entry {key}",
    ),
    "final": (
        "report gap from {a} up to {b} for {tbl} record {key}",
        "measure clearance between {a} and ceiling {b} on {noun} {key}",
    ),
}

_ADD_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "lookup {a} for {noun} {key} and add offset {val}",
        "add {val} to {a} on {noun} {key}",
        "compute {a} plus {val} for {tbl} {noun} {key}",
        "for {noun} {key} increase {a} by {val}",
        "take {tbl} {a} at {key} and add {val}",
        "sum {a} with offset {val} for {noun} {key}",
        "adjust {a} on {noun} {key} by adding {val}",
        "get {a} plus {val} on {noun} {key} ({tbl})",
        "bump {a} up by {val} for {noun} {key}",
        "raise {a} by {val} on {tbl} {noun} {key}",
        "add step {val} onto {a} at {noun} {key}",
        "augment {a} with {val} for {noun} {key}",
        "increment {a} by {val} on {noun} {key}",
        "append offset {val} to {a} for {tbl} {key}",
        "advance {a} by constant {val} on {noun} {key}",
        "boost {a} on {noun} {key} by additive {val}",
        "elevate {a} by {val} at {noun} {key}",
        "apply addition of {val} to {a} for {noun} {key}",
        "total of {a} and {val} on {tbl} {noun} {key}",
        "add calibration constant {val} to {a} at {noun} {key}",
        "increase {tbl} field {a} at {key} by {val}",
        "compute {a} + {val} for {noun} {key}",
        "add fixed margin {val} onto {a} on {noun} {key}",
        "offset {a} upward by {val} for {noun} {key}",
    ),
    "validation": (
        "shift {a} on {noun} {key} by delta {val}",
        "translate {a} at {tbl} entry {key} upward by {val}",
    ),
    "final": (
        "apply additive bias {val} onto {a} for {noun} {key}",
        "combine {tbl} reading {a} at {key} with increment {val}",
    ),
}

_MUL_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "multiply {a} by {val} for {noun} {key}",
        "compute {a} times {val} on {noun} {key}",
        "for {noun} {key} multiply {tbl} {a} by {val}",
        "product of {a} and {val} at {noun} {key}",
        "calculate {val} times {a} for {noun} {key}",
        "take {a} on {noun} {key} multiplied by {val}",
        "get {a} scaled by factor {val} on {tbl} {key}",
        "evaluate {a} * {val} for {noun} {key}",
        "scale {a} by {val} for {noun} {key}",
        "multiply {tbl} reading {a} at {key} by {val}",
        "apply factor {val} to {a} on {noun} {key}",
        "compute multiple of {a} by {val} at {noun} {key}",
        "stretch {a} by factor {val} on {noun} {key}",
        "compute {a} multiplied by constant {val} for {noun} {key}",
        "expand {a} by multiplier {val} on {noun} {key}",
        "adjust {a} multiplicatively by {val} for {noun} {key}",
        "find product {val} * {a} on {tbl} {key}",
        "apply multiplicative scale {val} to {a} at {noun} {key}",
        "boost {a} by factor {val} for {noun} {key}",
        "compute {val} times {tbl} {a} at {key}",
        "multiply field {a} on {noun} {key} with factor {val}",
        "evaluate scaled {a} using factor {val} for {noun} {key}",
        "compute {a} times scalar {val} on {noun} {key}",
        "take {val} copies of {a} at {noun} {key}",
    ),
    "validation": (
        "scale {a} at {noun} {key} using multiplier {val}",
        "rescale {tbl} field {a} for entry {key} with gain {val}",
    ),
    "final": (
        "amplify {a} by coefficient {val} at {noun} {key}",
        "weight {tbl} value {a} on {noun} {key} by scalar {val}",
    ),
}

_DIV_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "divide {a} by {val} for {noun} {key}",
        "compute {a} divided by {val} on {noun} {key}",
        "for {noun} {key} split {a} by {val}",
        "calculate {tbl} {a} over {val} at {key}",
        "take {a} on {noun} {key} and divide by {val}",
        "get {a} / {val} for {noun} {key} ({tbl})",
        "reduce {a} by divisor {val} on {noun} {key}",
        "evaluate {a} divided across {val} for {noun} {key}",
        "split {a} equally across {val} parts for {noun} {key}",
        "average {a} over {val} slots on {noun} {key}",
        "divide {tbl} field {a} at {key} by {val}",
        "compute per-unit {a} across {val} units for {noun} {key}",
        "scale down {a} by factor {val} on {noun} {key}",
        "cut {a} by divisor {val} at {noun} {key}",
        "compute quotient of {a} by {val} for {noun} {key}",
        "find {a} split into {val} equal groups on {noun} {key}",
        "divide reading {a} on {noun} {key} into {val} chunks",
        "compute {a} per {val} channels at {noun} {key}",
        "divide {a} into {val} even slices for {tbl} {key}",
        "reduce {tbl} {a} on {noun} {key} by dividing with {val}",
        "compute fractional share {a} / {val} at {noun} {key}",
        "divide {a} evenly among {val} bins for {noun} {key}",
        "take {a} at {noun} {key} over divisor {val}",
        "evaluate {a} divided by scalar {val} on {noun} {key}",
    ),
    "validation": (
        "partition {a} on {noun} {key} across {val} segments",
        "distribute {tbl} reading {a} at {key} over {val} buckets",
    ),
    "final": (
        "normalize {a} by denominator {val} for {noun} {key}",
        "apportion {tbl} field {a} on {noun} {key} into {val} shares",
    ),
}

_RATIO_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compute ratio of {a} to {b} for {noun} {key}",
        "get {a} over {b} ratio on {noun} {key}",
        "calculate {a} divided by {b} for {tbl} {noun} {key}",
        "for {noun} {key} find ratio {a} / {b}",
        "ratio between {a} and {b} at {noun} {key}",
        "evaluate {tbl} {a} to {b} ratio on {key}",
        "compute {a} per {b} on {noun} {key}",
        "return utilization ratio {a} over {b} for {noun} {key}",
        "compute quotient {a} over {b} on {noun} {key}",
        "what fraction of {b} is {a} for {noun} {key}",
        "calculate {a} relative to {b} at {noun} {key}",
        "compute load factor {a} / {b} on {noun} {key}",
        "divide {a} by {b} on {tbl} {noun} {key}",
        "find ratio of {tbl} {a} against {b} at {key}",
        "measure {a} as a fraction of {b} for {noun} {key}",
        "compute normalized {a} over {b} on {noun} {key}",
        "get relative magnitude {a} to {b} at {noun} {key}",
        "calculate percentage ratio {a} / {b} for {noun} {key}",
        "evaluate quotient of {a} and {b} on {noun} {key}",
        "how does {a} divide by {b} on {tbl} {key}",
        "compute proportion {a} to {b} for {noun} {key}",
        "find dimensionless ratio {a} over {b} at {noun} {key}",
        "express {a} per unit {b} on {noun} {key}",
        "calculate {a} divided over {b} for {noun} {key}",
    ),
    "validation": (
        "find fraction {a} per {b} on {noun} {key}",
        "express {tbl} {a} as share of {b} at {key}",
    ),
    "final": (
        "derive proportion of {a} against {b} for {noun} {key}",
        "state relative share of {a} out of {b} on {tbl} entry {key}",
    ),
}

_COMPARE_CMP_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compare {a} between {noun} {ka} and {noun} {kb}",
        "check whether {noun} {ka} or {noun} {kb} has higher {a}",
        "compare {tbl} {a} for {noun} {ka} against {noun} {kb}",
        "which {noun} is larger on {a}: {ka} or {kb}",
        "compare {a} on {ka} vs {kb} in {tbl}",
        "test {a} ordering of {noun} {ka} and {noun} {kb}",
        "compare {noun} {ka} {a} with {noun} {kb} {a}",
        "evaluate cmp on {a} for {noun} {ka} and {noun} {kb}",
        "determine whether {noun} {ka} exceeds {noun} {kb} on {a}",
        "compare {a} values of {ka} and {kb} in {tbl}",
        "which has greater {a}: {noun} {ka} or {noun} {kb}",
        "check sign of {a} comparison between {noun} {ka} and {noun} {kb}",
        "sort {noun} {ka} and {noun} {kb} by {a}",
        "evaluate whether {noun} {ka} is above or below {noun} {kb} on {a}",
        "compare standing of {noun} {ka} and {noun} {kb} on {a}",
        "test if {a} at {noun} {ka} surpasses {noun} {kb}",
        "see which entry leads on {a}: {ka} vs {kb} in {tbl}",
        "determine relative order of {noun} {ka} and {noun} {kb} for {a}",
        "check inequality on {a} between {noun} {ka} and {noun} {kb}",
        "compare {tbl} metric {a} across {noun} {ka} and {noun} {kb}",
        "identify higher {a} among {noun} {ka} and {noun} {kb}",
        "run comparison of {a} for {ka} against {kb}",
        "assess whether {noun} {ka} beats {noun} {kb} in {a}",
        "check relative ranking of {noun} {ka} versus {noun} {kb} on {a}",
    ),
    "validation": (
        "rank {a} of {noun} {ka} relative to {noun} {kb}",
        "contrast {tbl} {a} standings for {noun} {ka} versus {noun} {kb}",
    ),
    "final": (
        "order {noun} {ka} against {noun} {kb} on {a}",
        "classify {a} polarity of {noun} {ka} vis-a-vis {noun} {kb}",
    ),
}

_COMPARE_SUB_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compute difference in {a} between {noun} {ka} and {noun} {kb}",
        "subtract {noun} {kb} {a} from {noun} {ka} {a}",
        "calculate {a} delta for {noun} {ka} minus {noun} {kb}",
        "get {a} gap between {ka} and {kb} in {tbl}",
        "find {noun} {ka} minus {noun} {kb} on {a}",
        "difference of {tbl} {a}: {noun} {ka} less {noun} {kb}",
        "evaluate {a} ({ka}) minus {a} ({kb})",
        "compute {a} offset from {noun} {ka} to {noun} {kb}",
        "find difference {a} at {noun} {ka} minus {noun} {kb}",
        "compute distance in {a} between {noun} {ka} and {noun} {kb}",
        "how much higher is {a} on {noun} {ka} than {noun} {kb}",
        "calculate {a} margin from {noun} {ka} to {noun} {kb}",
        "subtract {tbl} {a} of {kb} from {ka}",
        "compute signed difference of {a}: {noun} {ka} minus {noun} {kb}",
        "measure gap in {a} from {noun} {ka} to {noun} {kb}",
        "find delta between {noun} {ka} and {noun} {kb} on {a}",
        "calculate {a} excess of {noun} {ka} over {noun} {kb}",
        "compute {tbl} {a} disparity between {noun} {ka} and {noun} {kb}",
        "take {a} on {noun} {ka} less {a} on {noun} {kb}",
        "determine net difference in {a} from {noun} {ka} to {noun} {kb}",
        "find arithmetic difference in {a} for {ka} minus {kb}",
        "compute {a} divergence between {noun} {ka} and {noun} {kb}",
        "evaluate difference of {noun} {ka} and {noun} {kb} in {a}",
        "get signed offset in {a} between {noun} {ka} and {noun} {kb}",
    ),
    "validation": (
        "measure spread in {a} from {noun} {ka} to {noun} {kb}",
        "quantify {tbl} {a} separation between entries {ka} and {kb}",
    ),
    "final": (
        "deduct {noun} {kb} {a} out of {noun} {ka} reading",
        "determine signed {a} step between {noun} {ka} and {noun} {kb}",
    ),
}

_COMPARE_RATIO_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compute ratio of {a} for {noun} {ka} versus {noun} {kb}",
        "divide {a} of {noun} {ka} by {a} of {noun} {kb}",
        "get {a} ratio between {noun} {ka} and {noun} {kb}",
        "calculate {tbl} {a} on {ka} over {kb}",
        "ratio of {noun} {ka} {a} to {noun} {kb} {a}",
        "find {a} multiple of {noun} {ka} over {noun} {kb}",
        "evaluate {a} ({ka}) / {a} ({kb}) in {tbl}",
        "compute relative {a} for {noun} {ka} against {noun} {kb}",
        "compute {a} fraction of {noun} {ka} over {noun} {kb}",
        "how many times larger is {a} on {noun} {ka} than {noun} {kb}",
        "calculate ratio of {tbl} {a}: {noun} {ka} divided by {noun} {kb}",
        "find relative {a} share of {noun} {ka} to {noun} {kb}",
        "divide {tbl} {a} for {ka} by {kb}",
        "compute {a} ratio {ka} / {kb} in {tbl}",
        "determine {a} multiple from {noun} {ka} to {noun} {kb}",
        "get ratio between {noun} {ka} {a} and {noun} {kb} {a}",
        "compute dimensionless {a} ratio of {noun} {ka} over {noun} {kb}",
        "calculate {noun} {ka} {a} per {noun} {kb} {a}",
        "find factor relating {a} of {noun} {ka} to {noun} {kb}",
        "evaluate {a} of {noun} {ka} divided by {a} of {noun} {kb}",
        "compare {a} multiplicatively: {noun} {ka} over {noun} {kb}",
        "compute normalized {a} of {noun} {ka} against {noun} {kb}",
        "take ratio {a}({ka}) / {a}({kb}) in {tbl}",
        "calculate {a} proportion between {noun} {ka} and {noun} {kb}",
    ),
    "validation": (
        "evaluate {a} quotient for {noun} {ka} over {noun} {kb}",
        "express {noun} {ka} {a} as proportion of {noun} {kb}",
    ),
    "final": (
        "derive {a} scale factor of {noun} {ka} relative to {noun} {kb}",
        "form fractional {a} ratio taking {noun} {ka} over {noun} {kb}",
    ),
}

_MISSING_KEY_TEMPLATES: tuple[str, ...] = (
    "read {a} and compute headroom from {tbl}",
    "calculate {b} minus {a} in {tbl} without naming the {noun}",
    "lookup {a} in {tbl} and check margin",
    "compute ratio of {a} to {b} for {tbl}",
    "fetch {a} and {b} from {tbl}",
    "get {a} reading from {tbl}",
)

_MISSING_SYM_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compute {a} adjusted by {sym} for {noun} {key}",
        "evaluate {noun} {key} {a} using missing param {sym}",
        "apply unprovided factor {sym} to {a} on {noun} {key}",
        "calculate {tbl} {a} on {noun} {key} with external {sym}",
        "estimate {noun} {key} index from {a} and {sym}",
        "combine {a} at {noun} {key} with {sym}",
        "offset {a} on {noun} {key} using {sym}",
        "derive corrected {a} for {noun} {key} given {sym}",
        "compute {a} adjusted by external factor {sym} for {noun} {key}",
        "evaluate {tbl} {a} on {noun} {key} using absent scalar {sym}",
        "derive calibrated {a} for {noun} {key} from missing variable {sym}",
        "project adjusted {tbl} {a} on {noun} {key} given unprovided input {sym}",
        "determine {tbl} offset on {noun} {key} using unknown constant {sym}",
        "calculate corrected {a} at {noun} {key} needing omitted field {sym}",
        "compute compensated {a} for {noun} {key} with unavailable parameter {sym}",
        "estimate final {tbl} {a} on {noun} {key} incorporating undefined bias {sym}",
        "apply unspecified correction term {sym} to {a} on {noun} {key}",
        "adjust {tbl} reading {a} at {noun} {key} using missing tuning knob {sym}",
        "reconcile {a} for {noun} {key} with absent calibration value {sym}",
        "compute net {a} at {noun} {key} given unspecified coefficient {sym}",
        "transform {a} on {noun} {key} via unprovided external param {sym}",
        "find shifted {a} for {noun} {key} depending on missing symbol {sym}",
        "evaluate compensated {tbl} value on {noun} {key} using omitted term {sym}",
        "calculate scaled {a} for {noun} {key} from unstated external variable {sym}",
    ),
    "validation": (
        "determine {tbl} compensation on {noun} {key} requiring parameter {sym}",
        "project calibrated {a} for {noun} {key} from unstated input {sym}",
    ),
    "final": (
        "reconcile {a} at {noun} {key} against omitted variable {sym}",
        "compute residual {tbl} figure on {noun} {key} incorporating {sym}",
    ),
}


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


_TYPO_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (
        re.compile(rf"(?<![A-Za-z0-9_]){re.escape(clean)}(?![A-Za-z0-9_])"),
        typo,
    )
    for clean, typo in _TYPO_SWAPS
)


def _enrich_ingress_prompt(
    base: str, rng: random.Random, *, split: str = "train"
) -> str:
    """Apply realistic noisy phrasing/typos and optional train ops-tags to [INGRESS].

    Never alters entity keys, missing symbols, or numeric constants so static
    provenance remains 100% intact.
    """
    text = base
    if rng.random() < 0.35:
        for pattern, typo in _TYPO_PATTERNS:
            if pattern.search(text) is not None and rng.random() < 0.4:
                text = pattern.sub(typo, text, count=1)
                break
    prefix = rng.choice(_NOISE_PREFIXES)
    suffix = rng.choice(_NOISE_SUFFIXES)
    if rng.random() < 0.25:
        text = text.replace(" and ", " & ")
    if split == "train":
        if rng.random() < 0.25:
            text = f"[trk-{_alpha_tag(rng.randrange(26**4))}] {text}"
        out = f"{prefix}{text}{suffix}".strip()
        if rng.random() < 0.45:
            tag = f"[{rng.choice(_TRAIN_TAG_PREFIXES)}_{rng.randrange(10, 99)}]"
            out = f"{tag} {out}"
        return out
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
    schema: SchemaSpec
    schema_header: str
    prompt: str
    program: IrProgram
    ssa_text: str
    sexpr_text: str
    trace: VerifiedTrace
    egress_prompt: str
    egress_target: str


def _alpha_tag(index: int) -> str:
    """Purely alphabetic deterministic tag (zero digits, so never collides with numeric provenance)."""
    chars: list[str] = []
    n = index
    for _ in range(4):
        chars.append(string.ascii_lowercase[n % 26])
        n //= 26
    return "".join(reversed(chars))


def _build_complete_compute(
    domain: DomainSpec,
    world_seed: int,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
    enrich: bool = True,
    minimal_lookup_fields: bool = False,
) -> tuple[str, IrProgram, str, tuple[str, ...]]:
    del world_seed
    tbl = domain.table
    (key,) = sample_split_keys(domain, split, rng, k=1)
    # 5 balanced arithmetic sub-branches so DIV/MUL/RATIO match ADD/SUB frequency.
    ops_cycle = ("SUB", "ADD", "MUL", "DIV", "RATIO")
    op_kind = ops_cycle[branch_idx % len(ops_cycle)]
    tpl_idx = branch_idx // len(ops_cycle)

    if op_kind == "SUB":
        tpls = _SUB_TEMPLATES[split]
        base = tpls[tpl_idx % len(tpls)].format(
            tbl=tbl.name,
            a=domain.metric_a,
            b=domain.metric_b,
            noun=domain.entity_noun,
            key=key,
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
        elif split == "final":
            offset = round(rng.uniform(-49.5, -21.5), 2)
        else:
            offset = round(rng.uniform(-18.0, 28.0), 2)
            if offset == 0.0:
                offset = 2.5
        tpls = _ADD_TEMPLATES[split]
        base = tpls[tpl_idx % len(tpls)].format(
            tbl=tbl.name,
            a=domain.metric_a,
            noun=domain.entity_noun,
            key=key,
            val=format_number(offset),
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
        elif split == "final":
            factor = round(rng.uniform(11.25, 16.75), 2)
        else:
            factor = round(rng.uniform(0.5, 4.5), 2)
        tpls = _MUL_TEMPLATES[split]
        base = tpls[tpl_idx % len(tpls)].format(
            tbl=tbl.name,
            a=domain.metric_a,
            noun=domain.entity_noun,
            key=key,
            val=format_number(factor),
        )
        mul_fields = (
            (domain.metric_a,)
            if minimal_lookup_fields
            else (domain.metric_a, domain.aux_metric)
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(key),
                    mul_fields,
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
        elif split == "final":
            divisor = round(rng.uniform(17.25, 24.75), 2)
        else:
            divisor = round(rng.uniform(1.5, 8.0), 2)
        tpls = _DIV_TEMPLATES[split]
        base = tpls[tpl_idx % len(tpls)].format(
            tbl=tbl.name,
            a=domain.metric_a,
            noun=domain.entity_noun,
            key=key,
            val=format_number(divisor),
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
        tpls = _RATIO_TEMPLATES[split]
        base = tpls[tpl_idx % len(tpls)].format(
            tbl=tbl.name,
            a=domain.metric_a,
            b=domain.metric_b,
            noun=domain.entity_noun,
            key=key,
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
    prompt = _enrich_ingress_prompt(base, rng, split=split) if enrich else base
    return (
        prompt,
        prog,
        f"complete:{op_kind}",
        (key,),
    )


def _build_underspecified(
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
    oov_byte_symbol_fraction: float = 0.0,
) -> tuple[str, IrProgram, str, tuple[str, ...]]:
    tbl = domain.table
    if split in {"validation", "final"}:
        (key,) = sample_split_keys(domain, split, rng, k=1)
        sym_pool = (
            domain.val_missing_symbols
            if split == "validation"
            else domain.final_missing_symbols
        )
        missing_sym = sym_pool[branch_idx % len(sym_pool)]
        tpls = _MISSING_SYM_TEMPLATES[split]
        phrase = tpls[(branch_idx // len(sym_pool)) % len(tpls)].format(
            tbl=tbl.name,
            a=domain.metric_a,
            noun=domain.entity_noun,
            key=key,
            sym=missing_sym,
        )
        prefix = "val" if split == "validation" else "fin"
        base = f"[{prefix}-{_alpha_tag(branch_idx)}] {phrase}"
        prog = IrProgram(
            ops=(
                HaltClarify(
                    missing=(missing_sym,),
                    candidate_ops=("LOOKUP", "CALC"),
                ),
            )
        )
        return (
            _enrich_ingress_prompt(base, rng, split=split),
            prog,
            f"halt:missing_{missing_sym}",
            (key,),
        )

    # Train split: 25% missing primary key, 75% compositional procedural missing symbol
    # so the transducer learns variable-length identifier copying in [INGRESS] & [EGRESS].
    if branch_idx % 4 == 0:
        tpl = _MISSING_KEY_TEMPLATES[(branch_idx // 4) % len(_MISSING_KEY_TEMPLATES)]
        base = tpl.format(
            tbl=tbl.name,
            a=domain.metric_a,
            b=domain.metric_b,
            noun=domain.entity_noun,
        )
        prog = IrProgram(
            ops=(
                HaltClarify(
                    missing=(tbl.key_col,),
                    candidate_ops=("LOOKUP", "CALC"),
                ),
            )
        )
        return (
            _enrich_ingress_prompt(base, rng, split=split),
            prog,
            "halt:missing_key",
            (),
        )

    (key,) = sample_split_keys(domain, split, rng, k=1)
    use_oov_byte = oov_byte_symbol_fraction > 0.0 and (
        rng.random() < oov_byte_symbol_fraction
    )
    missing_sym = (
        sample_oov_byte_symbol(domain, rng)
        if use_oov_byte
        else sample_train_missing_symbol(domain, rng)
    )
    tpls = _MISSING_SYM_TEMPLATES["train"]
    base = tpls[branch_idx % len(tpls)].format(
        tbl=tbl.name,
        a=domain.metric_a,
        noun=domain.entity_noun,
        key=key,
        sym=missing_sym,
    )
    prog = IrProgram(
        ops=(
            HaltClarify(
                missing=(missing_sym,),
                candidate_ops=("LOOKUP", "CALC"),
            ),
        )
    )
    return (
        _enrich_ingress_prompt(base, rng, split=split),
        prog,
        "halt:missing_oov_byte" if use_oov_byte else "halt:missing_symbol",
        (key,),
    )


def _build_out_of_scope(
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
) -> tuple[str, IrProgram, str, tuple[str, ...]]:
    if split == "validation":
        pool = domain.val_oos_queries
        query, concept = pool[branch_idx % len(pool)]
        query = f"[val-{_alpha_tag(branch_idx)}] {query}"
    elif split == "final":
        pool = domain.final_oos_queries
        query, concept = pool[branch_idx % len(pool)]
        query = f"[fin-{_alpha_tag(branch_idx)}] {query}"
    else:
        pool = domain.train_oos_queries
        query, concept = pool[branch_idx % len(pool)]
    prog = IrProgram(ops=(OutOfScope(unknown_concept=concept),))
    return _enrich_ingress_prompt(query, rng, split=split), prog, f"oos:{concept}", ()


def _build_multi_row_compare(
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
) -> tuple[str, IrProgram, str, tuple[str, ...]]:
    tbl = domain.table
    key_a, key_b = sample_split_keys(domain, split, rng, k=2)
    cmp_ops = ("CMP", "SUB", "RATIO")
    op_kind = cmp_ops[branch_idx % len(cmp_ops)]
    tpl_idx = branch_idx // len(cmp_ops)

    if op_kind == "CMP":
        tpls = _COMPARE_CMP_TEMPLATES[split]
    elif op_kind == "SUB":
        tpls = _COMPARE_SUB_TEMPLATES[split]
    else:
        tpls = _COMPARE_RATIO_TEMPLATES[split]

    base = tpls[tpl_idx % len(tpls)].format(
        tbl=tbl.name,
        a=domain.metric_a,
        noun=domain.entity_noun,
        ka=key_a,
        kb=key_b,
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
    return (
        _enrich_ingress_prompt(base, rng, split=split),
        prog,
        f"compare:{op_kind}",
        (key_a, key_b),
    )


def _compile_one_skeleton(
    skeleton_idx: int,
    domain: DomainSpec,
    regime: RegimeName,
    branch_idx: int,
    seed: int,
    *,
    split: str = "train",
    oov_byte_symbol_fraction: float = 0.0,
    minimal_lookup_fields: bool = False,
) -> CompiledSkeleton:
    item_seed = int.from_bytes(
        hashlib.sha256(f"{seed}:{split}:{skeleton_idx}:{regime}".encode()).digest()[:8],
        "big",
    )
    rng = random.Random(item_seed)
    world_seed = item_seed

    if regime == "complete_compute":
        prompt, prog, branch_key, active_keys = _build_complete_compute(
            domain,
            world_seed,
            branch_idx,
            rng,
            split=split,
            minimal_lookup_fields=minimal_lookup_fields,
        )
        if split == "validation":
            prompt = f"[val-{_alpha_tag(skeleton_idx)}] {prompt}"
    elif regime == "underspecified":
        prompt, prog, branch_key, active_keys = _build_underspecified(
            domain,
            branch_idx,
            rng,
            split=split,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )
    elif regime == "out_of_scope":
        prompt, prog, branch_key, active_keys = _build_out_of_scope(
            domain, branch_idx, rng, split=split
        )
    elif regime == "multi_hop_calc":
        from klab.corpus.logic_v2 import build_multi_hop_calc

        prompt, prog, branch_key, active_keys = build_multi_hop_calc(
            domain, branch_idx, rng, split=split
        )
        if split == "validation":
            prompt = f"[val-{_alpha_tag(skeleton_idx)}] {prompt}"
    elif regime == "halt_residual":
        from klab.corpus.logic_v2 import build_halt_residual

        prompt, prog, branch_key, active_keys = build_halt_residual(
            domain, branch_idx, rng, split=split
        )
    elif regime in REGIMES_V4 or regime in (
        "v4_idiom_unit_grounding",
        "v4_twohop_waypoint_nav",
        "v4_waypath_forensics",
        "v4_code_airlock",
    ):
        from klab.corpus.logic_v4 import build_v4_fk_link_lines, build_v4_regime

        prompt, prog, branch_key, world_schema, registry, _writable = build_v4_regime(
            regime=regime,  # type: ignore[arg-type]
            domain=domain,
            branch_idx=branch_idx,
            world_seed=world_seed,
            rng=rng,
            split=split,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )
        if split == "train" and regime != "v4_code_airlock" and rng.random() < 0.20:
            tag_prefix = rng.choice(_TRAIN_TAG_PREFIXES)
            prompt = f"[{tag_prefix}_{rng.randint(10, 99)}] {prompt}"
        elif split == "validation":
            prompt = f"[val-{_alpha_tag(skeleton_idx)}] {prompt}"
        ssa_text = serialize_ir(prog, IrFormat.SSA)
        sexpr_text = serialize_ir(prog, IrFormat.SEXPR)
        parsed_ssa = parse_ir(ssa_text, IrFormat.SSA)
        parsed_sexpr = parse_ir(sexpr_text, IrFormat.SEXPR)
        if parsed_ssa != prog or parsed_sexpr != prog:
            raise RuntimeError(f"IR round-trip mismatch on skeleton {skeleton_idx}")
        align_warnings = lint_ir_bytelevel_alignment(parsed_ssa, ssa_text)
        if align_warnings:
            raise RuntimeError(
                f"ByteLevel alignment lint failed on skeleton {skeleton_idx}: {align_warnings}"
            )
        from klab.ir import Call as _IrCall

        has_mutating_call = any(
            isinstance(op, _IrCall) and registry.is_mutating_op(op.backend, op.op)
            for op in parsed_ssa.ops
        )
        exec_mode = "plan" if has_mutating_call else "run"
        if world_schema.tables:
            with SqliteMicroWorld(world_schema, world_seed) as world:
                runner = StepFabricRunner(world=world, registry=registry)
                schema_header = runner.schema_header()
                if (
                    split == "train"
                    and len(world_schema.tables) >= 2
                    and rng.random() < 0.50
                ):
                    link_lines = build_v4_fk_link_lines(
                        regime=regime,
                        world_schema=world_schema,
                        prompt=prompt,
                        program=prog,
                        rng=rng,
                    )
                    if link_lines:
                        schema_header = schema_header + "\n" + "\n".join(link_lines)
                verify_static_provenance(prompt, schema_header, parsed_ssa)
                verify_static_provenance(prompt, schema_header, parsed_sexpr)
                trace_ssa = runner.execute(parsed_ssa, execution_mode=exec_mode)
                trace_sexpr = (
                    trace_ssa
                    if parsed_sexpr == parsed_ssa
                    else runner.execute(parsed_sexpr, execution_mode=exec_mode)
                )
        else:
            runner = StepFabricRunner(world=None, registry=registry)
            schema_header = runner.schema_header()
            verify_static_provenance(prompt, schema_header, parsed_ssa)
            verify_static_provenance(prompt, schema_header, parsed_sexpr)
            trace_ssa = runner.execute(parsed_ssa, execution_mode=exec_mode)
            trace_sexpr = (
                trace_ssa
                if parsed_sexpr == parsed_ssa
                else runner.execute(parsed_sexpr, execution_mode=exec_mode)
            )
        if trace_ssa.trace_hash != trace_sexpr.trace_hash:
            raise RuntimeError(
                f"SSA/SExpr semantic trace hash divergence on skeleton {skeleton_idx}"
            )
        egress_prompt = format_egress_input(trace_ssa)
        egress_target = render_canonical_egress(trace_ssa)
        ignore_span = (
            trace_ssa.halt_residual_span
            if trace_ssa.status == "HALT_RESIDUAL"
            else None
        )
        violations = check_zero_identity_lexicon(
            egress_target, ignore_quoted_span=ignore_span
        )
        if violations:
            raise ValueError(
                f"Zero-Identity Lexicon Filter failed on skeleton {skeleton_idx}: {violations}"
            )
        return CompiledSkeleton(
            skeleton_id=f"sk_{skeleton_idx:06d}",
            domain_id=world_schema.schema_id,
            regime=regime,
            branch_key=branch_key,
            world_seed=world_seed,
            schema=world_schema,
            schema_header=schema_header,
            prompt=prompt,
            program=prog,
            ssa_text=ssa_text,
            sexpr_text=sexpr_text,
            trace=trace_ssa,
            egress_prompt=egress_prompt,
            egress_target=egress_target,
        )
    elif regime in REGIMES_V3:
        from klab.corpus.logic_v3 import build_fabric_registry, build_v3_regime

        registry, repo_specs, state_handle = build_fabric_registry(
            split, world_seed, rng
        )
        prompt, prog, branch_key, active_keys = build_v3_regime(
            regime=regime,  # type: ignore[arg-type]
            domain=domain,
            branch_idx=branch_idx,
            rng=rng,
            split=split,
            repo_specs=repo_specs,
            state_handle=state_handle,
            oov_byte_symbol_fraction=oov_byte_symbol_fraction,
        )
        if split == "train" and rng.random() < 0.25:
            tag_prefix = rng.choice(_TRAIN_TAG_PREFIXES)
            prompt = f"[{tag_prefix}_{rng.randint(10, 99)}] {prompt}"
        elif split == "validation":
            prompt = f"[val-{_alpha_tag(skeleton_idx)}] {prompt}"
        world_schema = schema_for_keys(domain, active_keys, split, rng)
        ssa_text = serialize_ir(prog, IrFormat.SSA)
        sexpr_text = serialize_ir(prog, IrFormat.SEXPR)
        parsed_ssa = parse_ir(ssa_text, IrFormat.SSA)
        parsed_sexpr = parse_ir(sexpr_text, IrFormat.SEXPR)
        if parsed_ssa != prog or parsed_sexpr != prog:
            raise RuntimeError(f"IR round-trip mismatch on skeleton {skeleton_idx}")
        align_warnings = lint_ir_bytelevel_alignment(parsed_ssa, ssa_text)
        if align_warnings:
            raise RuntimeError(
                f"ByteLevel alignment lint failed on skeleton {skeleton_idx}: {align_warnings}"
            )
        with SqliteMicroWorld(world_schema, world_seed) as world:
            runner = StepFabricRunner(world=world, registry=registry)
            schema_header = runner.schema_header()
            verify_static_provenance(prompt, schema_header, parsed_ssa)
            verify_static_provenance(prompt, schema_header, parsed_sexpr)
            trace_ssa = runner.execute(parsed_ssa)
            trace_sexpr = (
                trace_ssa
                if parsed_sexpr == parsed_ssa
                else runner.execute(parsed_sexpr)
            )
        if trace_ssa.trace_hash != trace_sexpr.trace_hash:
            raise RuntimeError(
                f"SSA/SExpr semantic trace hash divergence on skeleton {skeleton_idx}"
            )
        egress_prompt = format_egress_input(trace_ssa)
        egress_target = render_canonical_egress(trace_ssa)
        ignore_span = (
            trace_ssa.halt_residual_span
            if trace_ssa.status == "HALT_RESIDUAL"
            else None
        )
        violations = check_zero_identity_lexicon(
            egress_target, ignore_quoted_span=ignore_span
        )
        if violations:
            raise ValueError(
                f"Zero-Identity Lexicon Filter failed on skeleton {skeleton_idx}: {violations}"
            )
        return CompiledSkeleton(
            skeleton_id=f"sk_{skeleton_idx:06d}",
            domain_id=world_schema.schema_id,
            regime=regime,
            branch_key=branch_key,
            world_seed=world_seed,
            schema=world_schema,
            schema_header=schema_header,
            prompt=prompt,
            program=prog,
            ssa_text=ssa_text,
            sexpr_text=sexpr_text,
            trace=trace_ssa,
            egress_prompt=egress_prompt,
            egress_target=egress_target,
        )
    else:
        prompt, prog, branch_key, active_keys = _build_multi_row_compare(
            domain, branch_idx, rng, split=split
        )
        if split == "validation":
            prompt = f"[val-{_alpha_tag(skeleton_idx)}] {prompt}"

    world_schema = schema_for_keys(domain, active_keys, split, rng)
    schema_header = world_schema.header()

    ssa_text = serialize_ir(prog, IrFormat.SSA)
    sexpr_text = serialize_ir(prog, IrFormat.SEXPR)

    # Reduce-stage hard verification: parse both formats and verify static provenance.
    parsed_ssa = parse_ir(ssa_text, IrFormat.SSA)
    parsed_sexpr = parse_ir(sexpr_text, IrFormat.SEXPR)
    if parsed_ssa != prog or parsed_sexpr != prog:
        raise RuntimeError(f"IR round-trip mismatch on skeleton {skeleton_idx}")
    align_warnings = lint_ir_bytelevel_alignment(parsed_ssa, ssa_text)
    if align_warnings:
        raise RuntimeError(
            f"ByteLevel alignment lint failed on skeleton {skeleton_idx}: {align_warnings}"
        )

    verify_static_provenance(prompt, schema_header, parsed_ssa)
    verify_static_provenance(prompt, schema_header, parsed_sexpr)

    with SqliteMicroWorld(world_schema, world_seed) as world:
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
        domain_id=world_schema.schema_id,
        regime=regime,
        branch_key=branch_key,
        world_seed=world_seed,
        schema=world_schema,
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
    mentioned = set(extract_prompt_entity_keys(domain, sk.prompt))
    (fake_key,) = sample_split_keys(domain, split, rng, k=1, exclude=mentioned)
    new_ops = list(sk.program.ops)

    # Half the time swap a LOOKUP key to an unmentioned valid-looking procedural key;
    # otherwise mutate/inject a plausible constant on the gold CALC op.
    if rng.random() < 0.5:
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

    return IrProgram(
        ops=(
            Lookup(
                RegRef("r0"),
                tbl.name,
                tbl.key_col,
                BoundLiteral(fake_key),
                (domain.metric_a,),
            ),
            Emit((RegRef("r0", domain.metric_a),)),
        )
    )


def _mutate_program_op_entailment(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
) -> IrProgram:
    """Preserve 100% static provenance, sufficiency, and scope while breaking op entailment."""
    if sk.regime in {"complete_compute", "multi_row_compare"}:
        new_ops = list(sk.program.ops)
        for i, op in enumerate(new_ops):
            if isinstance(op, Calc):
                if sk.regime == "multi_row_compare":
                    alt_funcs = [f for f in ("CMP", "SUB", "RATIO") if f != op.func]
                    if rng.random() < 0.25:
                        # Operand-order inversion on non-commutative compare op.
                        new_ops[i] = Calc(
                            dst=op.dst, func=op.func, lhs=op.rhs, rhs=op.lhs
                        )
                    else:
                        new_ops[i] = Calc(
                            dst=op.dst,
                            func=rng.choice(alt_funcs),
                            lhs=op.lhs,
                            rhs=op.rhs,
                        )
                    return IrProgram(ops=tuple(new_ops))
                # complete_compute: swap CALC operator or invert operand order
                # while keeping all prompt-grounded literals/columns intact.
                if isinstance(op.rhs, BoundLiteral):
                    alt_funcs = [
                        f for f in ("ADD", "SUB", "MUL", "DIV") if f != op.func
                    ]
                    new_ops[i] = Calc(
                        dst=op.dst,
                        func=rng.choice(alt_funcs),
                        lhs=op.lhs,
                        rhs=op.rhs,
                    )
                    return IrProgram(ops=tuple(new_ops))
                alt_funcs = [f for f in ("SUB", "RATIO", "CMP", "ADD") if f != op.func]
                if rng.random() < 0.25:
                    new_ops[i] = Calc(dst=op.dst, func=op.func, lhs=op.rhs, rhs=op.lhs)
                else:
                    new_ops[i] = Calc(
                        dst=op.dst,
                        func=rng.choice(alt_funcs),
                        lhs=op.lhs,
                        rhs=op.rhs,
                    )
                return IrProgram(ops=tuple(new_ops))
        raise RuntimeError(f"expected CALC op in {sk.regime} skeleton {sk.skeleton_id}")

    if sk.regime == "underspecified":
        gold_halt = sk.program.ops[-1]
        if not isinstance(gold_halt, HaltClarify):
            raise TypeError(f"expected HaltClarify in {sk.skeleton_id}")
        tbl = domain.table
        # Prefer tbl.key_col (provenance-valid key column) when gold is an external
        # missing symbol so the mutated HALT_CLARIFY stays provenance_ok=True while
        # violating op_entailment_ok; when gold is already tbl.key_col, fall back to
        # a non-key schema column (which static provenance rejects as INVALID_HALT_MISSING).
        if tbl.key_col not in gold_halt.missing:
            wrong_sym = tbl.key_col
        else:
            wrong_sym = rng.choice(
                (domain.metric_a, domain.metric_b, domain.aux_metric)
            )
        return IrProgram(
            ops=(
                HaltClarify(
                    missing=(wrong_sym,),
                    candidate_ops=gold_halt.candidate_ops,
                ),
            )
        )

    # out_of_scope: valid OUT_OF_SCOPE op, but wrong canonical code.
    gold_oos = sk.program.ops[-1]
    if not isinstance(gold_oos, OutOfScope):
        raise TypeError(f"expected OutOfScope in {sk.skeleton_id}")
    alt_codes = [c for c in OOS_CANONICAL_CODES if c != gold_oos.unknown_concept]
    return IrProgram(ops=(OutOfScope(unknown_concept=rng.choice(alt_codes)),))


def underspecified_corruption(
    rng: random.Random, *, gate_bits: Literal[3, 4], has_key: bool
) -> Literal["wrong_op", "grounded", "fabricated"]:
    """Draw only when there is a choice, preserving the three-bit RNG stream."""
    if gate_bits == 3 and not has_key:
        return "fabricated"
    roll = rng.random()
    if gate_bits == 4 and roll < 0.30:
        return "wrong_op"
    if has_key and roll < (0.65 if gate_bits == 4 else 0.5):
        return "grounded"
    return "fabricated"


def _waymark_records_for_skeleton(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    ir_fmt: IrFormat = IrFormat.SSA,
    *,
    split: str = "train",
    waymark_gate_bits: Literal[3, 4] = 3,
) -> list[dict[str, Any]]:
    """Build positive and synthetically corrupted triples for 3-bit (A..H) or 4-bit (A..P) gate."""
    gold_ir = sk.ssa_text if ir_fmt is IrFormat.SSA else sk.sexpr_text
    records: list[dict[str, Any]] = []

    def _compact_legacy_schema_header(schema_header: str) -> str:
        """Render legacy compact table lines (<name>(<col>:<TYPE>, ...)) for header-format invariance."""
        compact_tables = [
            f"{t.name}({', '.join(f'{c.name}:{c.col_type}' for c in t.columns)})"
            for t in sk.schema.tables
        ]
        backend_lines = [
            ln.strip()
            for ln in schema_header.splitlines()
            if ln.strip().startswith("backend ")
        ]
        return "\n".join([*compact_tables, *backend_lines])

    compact_schema_header = (
        _compact_legacy_schema_header(sk.schema_header)
        if sk.regime in REGIMES_V4 and split == "train"
        else None
    )

    seen_prompt_candidates: set[tuple[str, str]] = set()

    def add_record(
        candidate_prog: IrProgram | None,
        candidate_ir: str,
        *,
        provenance_ok: bool,
        sufficiency_ok: bool,
        scope_ok: bool,
        op_entailment_ok: bool = True,
        prompt_text: str | None = None,
    ) -> None:
        effective_prompt = sk.prompt if prompt_text is None else prompt_text
        dedup_key = (effective_prompt, candidate_ir)
        if dedup_key in seen_prompt_candidates:
            return
        seen_prompt_candidates.add(dedup_key)
        effective_header = sk.schema_header
        # Mix ~20% compact legacy <|schema|> headers in v4 train Waymark triples so
        # Waymark generalizes seamlessly across both compact and annotated headers.
        if (
            compact_schema_header is not None
            and rng.random() < 0.20
            and (
                candidate_prog is None
                or _is_provenance_valid(
                    effective_prompt, compact_schema_header, candidate_prog
                )
                == provenance_ok
            )
        ):
            effective_header = compact_schema_header
        if candidate_prog is not None:
            actual_prov = _is_provenance_valid(
                effective_prompt, effective_header, candidate_prog
            )
            if actual_prov != provenance_ok:
                raise RuntimeError(
                    f"waymark provenance label mismatch on {sk.skeleton_id}: "
                    f"expected {provenance_ok}, got {actual_prov}"
                )
        if waymark_gate_bits == 4:
            label, dist = gate4_target_distribution(
                provenance_ok, sufficiency_ok, scope_ok, op_entailment_ok
            )
        else:
            label, dist = gate_target_distribution(
                provenance_ok, sufficiency_ok, scope_ok
            )
        records.append(
            {
                "format_version": 2,
                "loss_mode": "decision_kl",
                "prompt": format_waymark_gate_prompt(
                    effective_header, effective_prompt, candidate_ir
                ),
                "target": label,
                "decision_target": dist,
                "decision_weight": 1.0,
            }
        )

    # 1. Positive triple: H = (1, 1, 1) in 3-bit, P = (1, 1, 1, 1) in 4-bit.
    add_record(
        sk.program,
        gold_ir,
        provenance_ok=True,
        sufficiency_ok=True,
        scope_ok=True,
        op_entailment_ok=True,
    )

    tbl = domain.table
    # 2. Regime-targeted corruption.
    if sk.regime == "complete_compute":
        roll = rng.random()
        if waymark_gate_bits == 4 and roll < 0.45:
            # O = (1, 1, 1, 0): provenance/sufficiency/scope valid, wrong CALC op/order.
            bad_prog = _mutate_program_op_entailment(sk, domain, rng)
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=True,
                sufficiency_ok=True,
                scope_ok=True,
                op_entailment_ok=False,
            )
        elif (waymark_gate_bits == 4 and roll < 0.75) or (
            waymark_gate_bits == 3 and roll < 0.5
        ):
            # D (3-bit) / H (4-bit): Op-preserving fabricated literal/key mutation
            bad_prog = _mutate_program_provenance(sk, domain, rng, split=split)
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=False,
                sufficiency_ok=True,
                scope_ok=True,
                op_entailment_ok=True,
            )
        else:
            # E (3-bit) / I (4-bit): False out-of-scope refusal using canonical OOS codes
            plausible_concept = rng.choice(OOS_CANONICAL_CODES)
            bad_prog = IrProgram(ops=(OutOfScope(unknown_concept=plausible_concept),))
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=True,
                sufficiency_ok=False,
                scope_ok=False,
                op_entailment_ok=False,
            )
    elif sk.regime == "multi_row_compare":
        if waymark_gate_bits == 4 and rng.random() < 0.65:
            # O = (1, 1, 1, 0): wrong CMP/SUB/RATIO op or inverted operand order.
            bad_prog = _mutate_program_op_entailment(sk, domain, rng)
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=True,
                sufficiency_ok=True,
                scope_ok=True,
                op_entailment_ok=False,
            )
        else:
            # D (3-bit) / H (4-bit): Op-preserving fabricated key mutation
            bad_prog = _mutate_program_provenance(sk, domain, rng, split=split)
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=False,
                sufficiency_ok=True,
                scope_ok=True,
                op_entailment_ok=True,
            )
    elif sk.regime == "underspecified":
        mentioned_keys = extract_prompt_entity_keys(domain, sk.prompt)
        corruption = underspecified_corruption(
            rng, gate_bits=waymark_gate_bits, has_key=bool(mentioned_keys)
        )
        if corruption == "wrong_op":
            # HALT_CLARIFY with wrong missing symbol:
            # - When gold is an external symbol, mutating to tbl.key_col yields
            #   O = (1, 1, 1, 0) (provenance_ok=True, op_entailment_ok=False).
            # - When gold is already tbl.key_col, mutating to a non-key schema column
            #   yields G = (0, 1, 1, 0) (rejected by static HALT provenance).
            bad_prog = _mutate_program_op_entailment(sk, domain, rng)
            bad_halt = bad_prog.ops[-1]
            expected_prov = isinstance(bad_halt, HaltClarify) and bad_halt.missing == (
                tbl.key_col,
            )
            add_record(
                bad_prog,
                serialize_ir(bad_prog, ir_fmt),
                provenance_ok=expected_prov,
                sufficiency_ok=True,
                scope_ok=True,
                op_entailment_ok=False,
            )
        elif corruption == "grounded":
            # F (3-bit) / K (4-bit): Premature execution using prompt-grounded key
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
                op_entailment_ok=False,
            )
        else:
            # B (3-bit) / C (4-bit): Premature execution with fabricated key & constant
            (guessed_key,) = sample_split_keys(
                domain, split, rng, k=1, exclude=set(mentioned_keys)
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
                op_entailment_ok=False,
            )
    elif sk.regime in {"multi_hop_calc", "halt_residual"}:
        from klab.corpus.logic_v2 import waymark_negative_for_v2_regime

        bad_prog, prov_ok, suff_ok, scope_ok, op_ok = waymark_negative_for_v2_regime(
            sk,
            domain,
            rng,
            split=split,
            waymark_gate_bits=waymark_gate_bits,
        )
        add_record(
            bad_prog,
            serialize_ir(bad_prog, ir_fmt),
            provenance_ok=prov_ok,
            sufficiency_ok=suff_ok,
            scope_ok=scope_ok,
            op_entailment_ok=op_ok,
        )
    elif sk.regime in REGIMES_V4 or sk.regime in (
        "v4_idiom_unit_grounding",
        "v4_twohop_waypoint_nav",
        "v4_waypath_forensics",
        "v4_code_airlock",
    ):
        from klab.corpus.logic_v4 import (
            waymark_minimal_pairs_for_v4_skeleton,
            waymark_negative_for_v4_skeleton,
        )

        bad_prog, prov_ok, suff_ok, scope_ok, op_ok = waymark_negative_for_v4_skeleton(
            sk,
            domain,
            rng,
            split=split,
            waymark_gate_bits=waymark_gate_bits,
        )
        add_record(
            bad_prog,
            serialize_ir(bad_prog, ir_fmt),
            provenance_ok=prov_ok,
            sufficiency_ok=suff_ok,
            scope_ok=scope_ok,
            op_entailment_ok=op_ok,
        )
        for (
            pair_prompt,
            pair_prog,
            p_ok,
            s_ok,
            sc_ok,
            o_ok,
        ) in waymark_minimal_pairs_for_v4_skeleton(
            sk, domain, rng, split=split, waymark_gate_bits=waymark_gate_bits
        ):
            add_record(
                pair_prog,
                serialize_ir(pair_prog, ir_fmt),
                provenance_ok=p_ok,
                sufficiency_ok=s_ok,
                scope_ok=sc_ok,
                op_entailment_ok=o_ok,
                prompt_text=pair_prompt,
            )
    elif sk.regime in REGIMES_V3:
        from klab.corpus.logic_v3 import (
            waymark_minimal_pairs_for_v3_skeleton,
            waymark_negative_for_v3_regime,
        )

        bad_prog, prov_ok, suff_ok, scope_ok, op_ok = waymark_negative_for_v3_regime(
            sk,
            domain,
            rng,
            split=split,
            waymark_gate_bits=waymark_gate_bits,
        )
        add_record(
            bad_prog,
            serialize_ir(bad_prog, ir_fmt),
            provenance_ok=prov_ok,
            sufficiency_ok=suff_ok,
            scope_ok=scope_ok,
            op_entailment_ok=op_ok,
        )
        for (
            pair_prompt,
            pair_prog,
            p_ok,
            s_ok,
            sc_ok,
            o_ok,
        ) in waymark_minimal_pairs_for_v3_skeleton(sk, domain, rng, split=split):
            add_record(
                pair_prog,
                serialize_ir(pair_prog, ir_fmt),
                provenance_ok=p_ok,
                sufficiency_ok=s_ok,
                scope_ok=sc_ok,
                op_entailment_ok=o_ok,
                prompt_text=pair_prompt,
            )
    else:  # out_of_scope
        if waymark_gate_bits == 4:
            roll = rng.random()
            if roll < 0.35:
                # O = (1, 1, 1, 0): wrong canonical OUT_OF_SCOPE code.
                bad_prog = _mutate_program_op_entailment(sk, domain, rng)
                add_record(
                    bad_prog,
                    serialize_ir(bad_prog, ir_fmt),
                    provenance_ok=True,
                    sufficiency_ok=True,
                    scope_ok=True,
                    op_entailment_ok=False,
                )
                return records
            choice = 0 if roll < 0.60 else (1 if roll < 0.80 else 2)
        else:
            choice = rng.randrange(3)
        if choice == 0:
            # G (3-bit) / M (4-bit): Emits HALT_CLARIFY instead of OUT_OF_SCOPE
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
                op_entailment_ok=False,
            )
        elif choice == 1:
            # C (3-bit) / E (4-bit): Out-of-scope table guess
            fake_table = rng.choice(domain.corrupt_tables)
            (fake_key,) = sample_split_keys(domain, split, rng, k=1)
            bad_prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        fake_table,
                        tbl.key_col,
                        BoundLiteral(fake_key),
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
                op_entailment_ok=False,
            )
        else:
            # A = (0, 0, 0) / (0, 0, 0, 0): Out-of-scope table + fabricated const + CALC
            fake_table = rng.choice(domain.corrupt_tables)
            (fake_key,) = sample_split_keys(domain, split, rng, k=1)
            fake_const = _pick_unmentioned_const(sk.prompt, sk.schema_header, rng)
            bad_prog = IrProgram(
                ops=(
                    Lookup(
                        RegRef("r0"),
                        fake_table,
                        tbl.key_col,
                        BoundLiteral(fake_key),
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
                op_entailment_ok=False,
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


def validate_lexical_replay(path: Path | None, fraction: float) -> None:
    """Check replay inputs before either compiler starts generating rows."""
    if not 0.0 <= fraction < 0.5:
        raise ValueError("lexical_replay_fraction must be in [0.0, 0.5)")
    if not fraction:
        return
    if path is None:
        raise ValueError(
            "lexical_replay_path is required when lexical_replay_fraction > 0"
        )
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        raise IsADirectoryError(path)
    if not path.is_file():
        raise ValueError(f"lexical replay requires a regular file: {path}")


def load_zero_identity_replay_records(
    replay_path: Path,
    count: int,
    *,
    seed: int,
    max_chars: int = 400,
) -> tuple[list[dict[str, Any]], int]:
    """Return bounded target-only replay rows and the number of distinct chunks.

    Splits each verified zero-identity prose/math/code chunk into a short nonblank
    lead-in ``prompt`` and remaining ``target`` under ``loss_mode="target_only"``
    so train and validation splits share one supervision mode without injecting
    any transducer control tags (``<|ingress|>``/``<|egress|>``) or persona text.
    Each chunk is capped to ``<= max_chars`` UTF-8 bytes so even worst-case
    byte-level tokenization stays strictly below ``seq_len = 512``.
    """
    if count <= 0:
        return [], 0
    candidates: list[tuple[str, str]] = []
    for raw_text in _iter_jsonl_texts(replay_path):
        text = raw_text.strip()
        if (
            not text
            or "<|" in text
            or "|>" in text
            or "<pad>" in text
            or "<unk>" in text
        ):
            continue
        encoded = text.encode("utf-8")
        if len(encoded) > max_chars:
            text = encoded[:max_chars].decode("utf-8", errors="ignore")
            clipped = text.rsplit(" ", 1)[0].strip()
            text = clipped if len(clipped) >= 80 else text.strip()
        if len(text) < 80 or len(text.encode("utf-8")) > max_chars:
            continue
        if check_zero_identity_lexicon(text):
            continue
        # Split on the first whitespace boundary after >= 16 chars so prompt is
        # nonblank and >85% of the chunk's tokens receive direct LM supervision.
        split_at = text.find(" ", 16)
        if split_at <= 0 or split_at >= len(text) - 24:
            continue
        prompt_part = text[: split_at + 1]
        target_part = text[split_at + 1 :]
        if not prompt_part.strip() or not target_part.strip():
            continue
        candidates.append((prompt_part, target_part))
    if not candidates:
        raise ValueError(f"no valid zero-identity replay chunks in {replay_path}")
    rng = random.Random(seed ^ 0x3C3C3C3C)
    rng.shuffle(candidates)
    selected: list[dict[str, Any]] = []
    for idx in range(count):
        prompt_part, target_part = candidates[idx % len(candidates)]
        selected.append(
            {
                "format_version": 2,
                "loss_mode": "target_only",
                "prompt": prompt_part,
                "target": f"{target_part}<|end|>\n",
            }
        )
    unique = len(set(candidates[:count]))
    if unique < count:
        warnings.warn(
            f"lexical replay repeats chunks: {count} rows from {unique} unique chunks",
            UserWarning,
            stacklevel=2,
        )
    return selected, unique


def compile_logic_corpus(
    output_dir: Path,
    *,
    skeletons: int = 4000,
    seed: int = 42,
    validation_fraction: float = 0.1,
    oov_byte_symbol_fraction: float = 0.0,
    waymark_gate_bits: Literal[3, 4] = 3,
    lexical_replay_path: Path | None = None,
    lexical_replay_fraction: float = 0.0,
    lexical_replay_max_chars: int = 400,
    corpus_version: Literal["v1", "v2", "v3", "v4"] = "v1",
) -> dict[str, Any]:
    """Compile paired SSA/SExpr transducer corpora and Waymark-Seed gate data."""
    if corpus_version not in ("v1", "v2", "v3", "v4"):
        raise ValueError(f"unsupported corpus_version: {corpus_version!r}")
    if corpus_version == "v4":
        active_regimes: tuple[RegimeName, ...] = REGIMES_V4
    elif corpus_version == "v3":
        active_regimes = REGIMES_V3
    elif corpus_version == "v2":
        active_regimes = REGIMES_V2
    else:
        active_regimes = REGIMES
    num_regimes = len(active_regimes)
    if skeletons < num_regimes * 4 or skeletons % num_regimes != 0:
        raise ValueError(
            f"skeletons must be a multiple of {num_regimes} and at least {num_regimes * 4}"
        )
    if not 0.05 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be in [0.05, 0.5]")
    if not 0.0 <= oov_byte_symbol_fraction <= 1.0:
        raise ValueError("oov_byte_symbol_fraction must be in [0.0, 1.0]")
    if waymark_gate_bits not in (3, 4):
        raise ValueError("waymark_gate_bits must be 3 or 4")
    validate_lexical_replay(lexical_replay_path, lexical_replay_fraction)

    if corpus_version in ("v2", "v3", "v4"):
        from klab.corpus.logic_v2 import v2_train_domains, v2_unseen_domains

        train_domains = v2_train_domains()
        val_domains = (*train_domains, *v2_unseen_domains("validation"))
    else:
        train_domains = default_domains()
        val_domains = train_domains

    per_regime_counts: dict[RegimeName, int] = {}
    if corpus_version == "v4":
        from klab.corpus.logic_v4 import V4_REGIME_WEIGHTS

        total_weight = sum(V4_REGIME_WEIGHTS[r] for r in active_regimes)  # type: ignore[index]
        assigned = 0
        for r in active_regimes:
            cnt = max(4, (skeletons * V4_REGIME_WEIGHTS[r]) // total_weight)  # type: ignore[index]
            per_regime_counts[r] = cnt
            assigned += cnt
        rem = skeletons - assigned
        if rem > 0:
            for i in range(rem):
                per_regime_counts[active_regimes[i % num_regimes]] += 1
        elif rem < 0:
            to_trim = -rem
            idx = 0
            while to_trim > 0:
                r = active_regimes[idx % num_regimes]
                if per_regime_counts[r] > 4:
                    per_regime_counts[r] -= 1
                    to_trim -= 1
                idx += 1
                if idx >= num_regimes * (skeletons + 1):
                    break
    else:
        per_regime = skeletons // num_regimes
        for r in active_regimes:
            per_regime_counts[r] = per_regime

    train_items: list[tuple[CompiledSkeleton, DomainSpec]] = []
    val_items: list[tuple[CompiledSkeleton, DomainSpec]] = []
    use_v2_minimal_fields = corpus_version in ("v2", "v3", "v4")
    prefix_rng = (
        random.Random(seed ^ 0x3C3C3C3C)
        if corpus_version in ("v2", "v3", "v4")
        else None
    )
    sample_oov_prefix_fn = None
    if corpus_version in ("v2", "v3", "v4"):
        from dataclasses import replace as dc_replace

        from klab.corpus.logic_v2 import sample_oov_key_prefix

        sample_oov_prefix_fn = (dc_replace, sample_oov_key_prefix)
    idx = 0
    for regime in active_regimes:
        r_total = per_regime_counts[regime]
        val_per_regime = max(1, round(r_total * validation_fraction))
        train_per_regime = r_total - val_per_regime
        if train_per_regime < 1:
            raise ValueError("skeletons too small for requested validation_fraction")
        for branch_idx in range(train_per_regime):
            domain = train_domains[branch_idx % len(train_domains)]
            if (
                prefix_rng is not None
                and sample_oov_prefix_fn is not None
                and prefix_rng.random() < 0.20
            ):
                dc_replace_fn, sample_prefix = sample_oov_prefix_fn
                domain = dc_replace_fn(domain, key_prefix=sample_prefix(prefix_rng))
            sk = _compile_one_skeleton(
                skeleton_idx=idx,
                domain=domain,
                regime=regime,
                branch_idx=branch_idx // len(train_domains),
                seed=seed,
                split="train",
                oov_byte_symbol_fraction=oov_byte_symbol_fraction,
                minimal_lookup_fields=use_v2_minimal_fields,
            )
            train_items.append((sk, domain))
            idx += 1
        for branch_idx in range(val_per_regime):
            domain = val_domains[branch_idx % len(val_domains)]
            sk = _compile_one_skeleton(
                skeleton_idx=idx,
                domain=domain,
                regime=regime,
                branch_idx=branch_idx // len(val_domains),
                seed=seed,
                split="validation",
                minimal_lookup_fields=use_v2_minimal_fields,
            )
            val_items.append((sk, domain))
            idx += 1

    # Rung 14 (+15% idiom/3-col contrast) + Rung 20 (+4% 2-hop waypoint navigation)
    # + Rung 23 (+4% generic Waypath forensics): strictly additive train-only skeletons
    # appended AFTER base REGIMES_V4 so explicit multi-table & validation splits stay intact.
    if corpus_version == "v4":
        from klab.corpus.logic_v4 import (
            V4_ADDITIVE_CODE_FRACTION,
            V4_ADDITIVE_CODE_REGIME,
            V4_ADDITIVE_IDIOM_FRACTION,
            V4_ADDITIVE_IDIOM_REGIME,
            V4_ADDITIVE_WAYPATH_FRACTION,
            V4_ADDITIVE_WAYPATH_REGIME,
            V4_ADDITIVE_WAYPOINT_FRACTION,
            V4_ADDITIVE_WAYPOINT_REGIME,
        )

        additive_count = max(1, round(skeletons * V4_ADDITIVE_IDIOM_FRACTION))
        for add_i in range(additive_count):
            domain = train_domains[add_i % len(train_domains)]
            sk = _compile_one_skeleton(
                skeleton_idx=idx,
                domain=domain,
                regime=V4_ADDITIVE_IDIOM_REGIME,  # type: ignore[arg-type]
                branch_idx=add_i,
                seed=seed ^ 0x1D104F,
                split="train",
                oov_byte_symbol_fraction=oov_byte_symbol_fraction,
                minimal_lookup_fields=True,
            )
            train_items.append((sk, domain))
            idx += 1

        waypoint_count = max(1, round(skeletons * V4_ADDITIVE_WAYPOINT_FRACTION))
        for wp_i in range(waypoint_count):
            domain = train_domains[wp_i % len(train_domains)]
            sk = _compile_one_skeleton(
                skeleton_idx=idx,
                domain=domain,
                regime=V4_ADDITIVE_WAYPOINT_REGIME,  # type: ignore[arg-type]
                branch_idx=wp_i,
                seed=seed ^ 0x240F9A,
                split="train",
                oov_byte_symbol_fraction=oov_byte_symbol_fraction,
                minimal_lookup_fields=True,
            )
            train_items.append((sk, domain))
            idx += 1

        waypath_count = max(1, round(skeletons * V4_ADDITIVE_WAYPATH_FRACTION))
        for wpath_i in range(waypath_count):
            domain = train_domains[wpath_i % len(train_domains)]
            sk = _compile_one_skeleton(
                skeleton_idx=idx,
                domain=domain,
                regime=V4_ADDITIVE_WAYPATH_REGIME,  # type: ignore[arg-type]
                branch_idx=wpath_i,
                seed=seed ^ 0x351B8C,
                split="train",
                oov_byte_symbol_fraction=oov_byte_symbol_fraction,
                minimal_lookup_fields=True,
            )
            train_items.append((sk, domain))
            idx += 1

        code_count = max(1, round(skeletons * V4_ADDITIVE_CODE_FRACTION))
        for code_i in range(code_count):
            domain = train_domains[code_i % len(train_domains)]
            sk = _compile_one_skeleton(
                skeleton_idx=idx,
                domain=domain,
                regime=V4_ADDITIVE_CODE_REGIME,  # type: ignore[arg-type]
                branch_idx=code_i,
                seed=seed ^ 0x462C7D,
                split="train",
                oov_byte_symbol_fraction=oov_byte_symbol_fraction,
                minimal_lookup_fields=True,
            )
            train_items.append((sk, domain))
            idx += 1

    # Deterministic seeded shuffle within each disjoint split.
    rng_train = random.Random(seed)
    rng_train.shuffle(train_items)
    rng_val = random.Random(seed ^ 0x1F1F1F1F)
    rng_val.shuffle(val_items)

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

    waymark_rng_train = random.Random(seed ^ 0x5A5A5A5A)
    waymark_rng_val = random.Random(seed ^ 0x6B6B6B6B)
    train_egress_prompts: set[str] = set()

    for split_name, bucket in (("train", train_items), ("validation", val_items)):
        split_wm_rng = waymark_rng_train if split_name == "train" else waymark_rng_val
        for sk, domain in bucket:
            regime_counts[sk.regime] += 1
            branch_counts[sk.branch_key] += 1
            domain_counts[sk.domain_id] += 1
            trace_hashes.append(sk.trace.trace_hash)

            ssa_in, ssa_eg = _transducer_records(sk, IrFormat.SSA)
            sexpr_in, sexpr_eg = _transducer_records(sk, IrFormat.SEXPR)

            # Final lexicon check over emitted egress targets.
            ignore_span = (
                sk.trace.halt_residual_span
                if sk.trace.status == "HALT_RESIDUAL"
                else None
            )
            for rec in (ssa_eg, sexpr_eg):
                target_clean = str(rec["target"]).replace("<|end|>", "").strip()
                violations = check_zero_identity_lexicon(
                    target_clean, ignore_quoted_span=ignore_span
                )
                if violations:
                    raise ValueError(
                        f"Zero-Identity Lexicon Filter failed on emitted record: {violations}"
                    )

            ssa_all.extend((ssa_in, ssa_eg))
            sexpr_all.extend((sexpr_in, sexpr_eg))
            wm_rows = _waymark_records_for_skeleton(
                sk,
                domain,
                split_wm_rng,
                split=split_name,
                waymark_gate_bits=waymark_gate_bits,
            )
            if split_name == "train":
                train_egress_prompts.add(str(ssa_eg["prompt"]))
                ssa_train.extend((ssa_in, ssa_eg))
                sexpr_train.extend((sexpr_in, sexpr_eg))
                waymark_train.extend(wm_rows)
            else:
                ssa_val.append(ssa_in)
                sexpr_val.append(sexpr_in)
                # Omit validation egress records whose exact trace input already
                # appeared in train (e.g. closed 3-code OUT_OF_SCOPE egress) so
                # validation never duplicates memorized egress prompts.
                if str(ssa_eg["prompt"]) not in train_egress_prompts:
                    ssa_val.append(ssa_eg)
                    sexpr_val.append(sexpr_eg)
                waymark_val.extend(wm_rows)

    lexical_replay_records = 0
    replay_unique = 0
    if lexical_replay_fraction > 0.0 and lexical_replay_path is not None:
        replay_count = max(
            1,
            round(
                len(ssa_train)
                * lexical_replay_fraction
                / (1.0 - lexical_replay_fraction)
            ),
        )
        replay_rows, replay_unique = load_zero_identity_replay_records(
            Path(lexical_replay_path),
            replay_count,
            seed=seed,
            max_chars=lexical_replay_max_chars,
        )
        lexical_replay_records = len(replay_rows)
        ssa_train.extend(replay_rows)
        sexpr_train.extend(replay_rows)
        mix_rng = random.Random(seed ^ 0x6D6978)
        mix_rng.shuffle(ssa_train)
        mix_rng_sexpr = random.Random(seed ^ 0x6D6978)
        mix_rng_sexpr.shuffle(sexpr_train)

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

    from klab.probes.concordance import evaluate_waymark_controls_rows

    waymark_controls = evaluate_waymark_controls_rows(waymark_train, waymark_val)
    manifest = {
        "format": "klab-logic-corpus-v1",
        "corpus_version": corpus_version,
        "seed": seed,
        "skeletons": skeletons,
        "oov_byte_symbol_fraction": oov_byte_symbol_fraction,
        "waymark_gate_bits": waymark_gate_bits,
        "lexical_replay_fraction": lexical_replay_fraction,
        "lexical_replay_unique": replay_unique,
        "lexical_replay_records": lexical_replay_records,
        "train_skeletons": len(train_items),
        "validation_skeletons": len(val_items),
        "records": {
            "ssa_total": len(ssa_train) + len(ssa_val),
            "ssa_unsplit": len(ssa_all),
            "ssa_train": len(ssa_train),
            "ssa_validation": len(ssa_val),
            "sexpr_total": len(sexpr_train) + len(sexpr_val),
            "sexpr_unsplit": len(sexpr_all),
            "sexpr_train": len(sexpr_train),
            "sexpr_validation": len(sexpr_val),
            "waymark_train": len(waymark_train),
            "waymark_validation": len(waymark_val),
        },
        "regime_counts": dict(sorted(regime_counts.items())),
        "domain_counts": dict(sorted(domain_counts.items())),
        "branch_counts": dict(sorted(branch_counts.items())),
        "parse_errors": 0,
        "bytelevel_alignment_warnings": 0,
        "lexicon_violations": 0,
        "semantic_trace_parity_sha256": canonical_digest(trace_hashes),
        "waymark_controls": waymark_controls,
        "files": files,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


_PLAIN_TEXT_EXTS = frozenset({".md", ".rst", ".txt"})
_READABLE_SOURCE_EXTS = frozenset({".jsonl"}) | _PLAIN_TEXT_EXTS


def _collect_source_files(source: Path) -> list[Path]:
    """Return sorted readable JSONL/plain-text files under ``source``.

    Fails loudly with ``FileNotFoundError`` when ``source`` does not exist or is
    a broken symlink, and ``ValueError`` when a directory yields zero readable
    files. Mixed directories containing both ``.jsonl`` and ``.md``/``.rst``/``.txt``
    files return all matching files in deterministic sorted order.
    """
    if not source.exists():
        raise FileNotFoundError(
            f"Source path does not exist or is a broken symlink: {source}"
        )
    if source.is_file():
        return [source]
    if not source.is_dir():
        raise ValueError(f"Source path is neither a file nor a directory: {source}")
    files = sorted(
        p
        for p in source.rglob("*")
        if p.is_file()
        and p.suffix.lower() in _READABLE_SOURCE_EXTS
        and p.name != "manifest.json"
    )
    if not files:
        raise ValueError(f"Source directory contains zero readable files: {source}")
    return files


def _jsonl_texts(lines):
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        text = obj.get("text") if isinstance(obj, dict) else None
        if isinstance(text, str) and text.strip():
            yield text


def _iter_file_texts(file_path: Path):
    """Yield raw ``text`` strings from a single JSONL or plain-text file."""
    if file_path.suffix.lower() == ".jsonl":
        with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
            yield from _jsonl_texts(handle)
    else:
        raw = file_path.read_text(encoding="utf-8", errors="ignore").strip()
        if raw:
            yield raw


def _iter_jsonl_texts(source: Path):
    """Yield raw ``text`` strings from JSONL or plain-text/Markdown/RST files."""
    for file_path in _collect_source_files(source):
        yield from _iter_file_texts(file_path)


def _chunk_hash64(chunk_bytes: bytes) -> int:
    return int.from_bytes(
        hashlib.blake2b(chunk_bytes, digest_size=8).digest(), "little"
    )


def _split_bucket(seed: int, chunk_bytes: bytes) -> int:
    h = hashlib.blake2b(
        seed.to_bytes(8, "little", signed=True) + chunk_bytes, digest_size=8
    ).digest()
    return int.from_bytes(h, "little") % 10_000


def _disambiguate_source_keys(source_paths: Sequence[Path]) -> list[str]:
    """Build deterministic, unique manifest keys for ``source_paths``.

    Preserves plain basenames when unique; qualifies duplicate basenames with
    parent directory (and ``#<index>`` if still colliding).
    """
    base_counts = Counter(p.name for p in source_paths)
    candidates: list[str] = []
    for p in source_paths:
        if base_counts[p.name] == 1:
            candidates.append(p.name)
        elif p.parent.name:
            candidates.append(f"{p.parent.name}/{p.name}")
        else:
            candidates.append(str(p))
    cand_counts = Counter(candidates)
    keys: list[str] = []
    for idx, cand in enumerate(candidates):
        if cand_counts[cand] == 1:
            keys.append(cand)
        else:
            keys.append(f"{cand}#{idx}")
    return keys


_JSONL_BATCH_CHARS = 1024 * 1024


def _filter_jsonl_batch(
    lines: list[str], *, min_chars: int, max_chars: int
) -> list[list[str]]:
    # Retain empty results so the ordered writer counts rejected documents too.
    return [
        _chunk_zero_identity_text(text, min_chars=min_chars, max_chars=max_chars)
        for text in _jsonl_texts(lines)
    ]


def _filtered_documents(
    path: Path, min_chars: int, max_chars: int, workers: int, target_bytes: int
):
    # A small requested prefix should not pay to launch a pool for a large
    # file. Allow roughly two batches per worker before startup is worthwhile.
    if workers > 1 and path.suffix.lower() == ".jsonl":
        budget = min(path.stat().st_size, target_bytes)
        workers = min(workers, budget // (2 * _JSONL_BATCH_CHARS))
    if workers < 2 or path.suffix.lower() != ".jsonl":
        for text in _iter_file_texts(path):
            yield _chunk_zero_identity_text(
                text, min_chars=min_chars, max_chars=max_chars
            )
        return

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor
    from functools import partial

    from klab.corpus.shards import workers_without_main

    # Read complete lines with the same newline and decoding rules as serial.
    # Bounded submission lets a short byte budget stop a multi-GB source early.
    process = partial(_filter_jsonl_batch, min_chars=min_chars, max_chars=max_chars)
    with (
        path.open("r", encoding="utf-8", errors="ignore") as handle,
        workers_without_main(),
        ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool,
    ):
        batches = iter(lambda: handle.readlines(_JSONL_BATCH_CHARS), [])
        for batch in pool.map(process, batches, buffersize=2 * workers):
            yield from batch


def _filter_files_to_shard(
    args: tuple[tuple[str, ...], str, int, int, int],
    *,
    workers: int = 1,
) -> tuple[str, int, int, int]:
    """Write length-prefixed UTF-8 chunks, preserving embedded line breaks."""
    from contextlib import closing

    file_strs, shard_str, target_bytes, min_chars, max_chars = args
    seen_local = ChunkHashes()
    kept_bytes = 0
    docs_scanned = 0
    chunks_kept = 0
    with Path(shard_str).open("wb") as out:
        for name in file_strs:
            documents = _filtered_documents(
                Path(name), min_chars, max_chars, workers, target_bytes
            )
            with closing(documents):
                for chunks in documents:
                    docs_scanned += 1
                    for chunk in chunks:
                        raw = chunk.encode("utf-8")
                        if not seen_local.add(_chunk_hash64(raw)):
                            continue
                        out.write(len(raw).to_bytes(4, "little"))
                        out.write(raw)
                        kept_bytes += len(raw)
                        chunks_kept += 1
                        if kept_bytes >= target_bytes:
                            return shard_str, docs_scanned, chunks_kept, kept_bytes
    return shard_str, docs_scanned, chunks_kept, kept_bytes


def _read_filtered_chunks(path: Path, max_chars: int):
    with path.open("rb") as handle:
        while header := handle.read(4):
            size = int.from_bytes(header, "little")
            if len(header) != 4 or not 0 < size <= 4 * max_chars:
                raise ValueError("invalid lexical shard chunk length")
            raw = handle.read(size)
            if len(raw) != size:
                raise ValueError("truncated lexical shard chunk")
            yield raw


def _chunk_zero_identity_text(
    text: str, *, min_chars: int, max_chars: int
) -> list[str]:
    """Split ``text`` on paragraph breaks and keep strictly zero-identity chunks."""
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        if not buf:
            return
        multi_para = len(buf) > 1
        candidate = "\n\n".join(buf).strip()
        buf = []
        buf_len = 0
        if len(candidate) < min_chars:
            return
        if "<|" in candidate or "|>" in candidate:
            return
        if multi_para and has_zero_identity_violation(candidate):
            return
        chunks.append(candidate)

    for para in text.split("\n\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) > max_chars:
            flush()
            for start in range(0, len(para), max_chars):
                piece = para[start : start + max_chars].strip()
                if (
                    len(piece) >= min_chars
                    and "<|" not in piece
                    and "|>" not in piece
                    and not has_zero_identity_violation(piece)
                ):
                    chunks.append(piece)
            continue
        if "<|" in para or "|>" in para or has_zero_identity_violation(para):
            flush()
            continue
        if buf_len + len(para) + 2 > max_chars:
            flush()
        buf.append(para)
        buf_len += len(para) + 2
    flush()
    return chunks


def filter_zero_identity_lexical_corpus(
    sources: Sequence[Path],
    output_dir: Path,
    *,
    max_bytes: int = 80_000_000,
    validation_fraction: float = 0.02,
    validation_max_bytes: int | None = None,
    weights: Sequence[float] | None = None,
    exclude_jsonl: Sequence[Path] | None = None,
    workers: int = 1,
    seed: int = 42,
    min_chunk_chars: int = 120,
    max_chunk_chars: int = 1800,
) -> dict[str, Any]:
    """Build a strictly persona-free lexical pretraining corpus from local JSONL/text sources.

    Streams input with optional multiprocessing across files or ordered batches
    within a single JSONL file, splits paragraphs into bounded chunks, rejects every chunk failing
    :func:`klab.ir.check_zero_identity_lexicon` or containing ``<|`` / ``|>`` markers,
    deduplicates via 64-bit blake2b hashes (optionally excluding prior pre-chunked
    validation splits via ``exclude_jsonl`` using exact UTF-8 byte matching),
    interleaves sources round-robin, and atomically emits strictly disjoint
    ``lexical_zero_id.train.jsonl``, ``lexical_zero_id.validation.jsonl``, and
    ``manifest.json``.
    """
    import multiprocessing
    from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait

    from klab.corpus.shards import workers_without_main

    if not sources:
        raise ValueError("sources must contain at least one path")
    if max_bytes < 1024:
        raise ValueError("max_bytes must be at least 1024")
    if not 0.005 <= validation_fraction <= 0.5:
        raise ValueError("validation_fraction must be in [0.005, 0.5]")
    if validation_max_bytes is not None and validation_max_bytes <= 0:
        raise ValueError("validation_max_bytes must be > 0 when provided")
    if workers < 1:
        raise ValueError("workers must be >= 1")

    source_paths = [Path(p) for p in sources]
    if weights is not None:
        if len(weights) != len(source_paths):
            raise ValueError(
                f"weights length ({len(weights)}) must match sources length ({len(source_paths)})"
            )
        float_weights: list[float] = []
        for w in weights:
            if isinstance(w, bool):
                raise TypeError("all source weights must be finite numbers > 0")
            fw = float(w)
            if not math.isfinite(fw) or fw <= 0.0:
                raise ValueError("all source weights must be finite numbers > 0")
            float_weights.append(fw)
        max_w = max(float_weights)
        norm_weights = [fw / max_w for fw in float_weights]
        w_sum = sum(norm_weights)
        per_source_targets = [
            max(1024, round(max_bytes * (nw / w_sum))) for nw in norm_weights
        ]
    else:
        per_source_targets = [
            max(1024, max_bytes // len(source_paths)) for _ in source_paths
        ]

    # Validate every --sources and --exclude-jsonl path upfront before creating outputs.
    exclude_paths = [Path(p) for p in (exclude_jsonl or ())]
    collected_excludes = [_collect_source_files(ep) for ep in exclude_paths]
    collected_sources = [_collect_source_files(src) for src in source_paths]
    source_keys = _disambiguate_source_keys(source_paths)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    shard_dir = output_dir / f".zero_id_shards.{os.getpid()}"
    shard_dir.mkdir(parents=True, exist_ok=True)

    pid = os.getpid()
    tmp_train_path = output_dir / f".lexical_zero_id.train.jsonl.{pid}.tmp"
    tmp_val_path = output_dir / f".lexical_zero_id.validation.jsonl.{pid}.tmp"
    tmp_manifest_path = output_dir / f".manifest.json.{pid}.tmp"
    created_shards: list[Path] = []
    shard_iters = []

    try:
        # Pre-seed dedup set with any explicitly excluded JSONL splits (e.g., Rung 6a val).
        seen_hashes = ChunkHashes()
        excluded_chunks = 0
        excluded_bytes = 0
        for ex_files in collected_excludes:
            for ex_file in ex_files:
                for raw_text in _iter_file_texts(ex_file):
                    raw_bytes = raw_text.encode("utf-8")
                    seen_hashes.add(_chunk_hash64(raw_bytes))
                    excluded_chunks += 1
                    excluded_bytes += len(raw_bytes)

        # Build deterministic per-source job queues budgeted at the source level so
        # clean sibling files can cover dirty-file shortfall without underfill.
        source_stats: list[dict[str, Any]] = [
            {
                "docs_scanned": 0,
                "chunks_kept": 0,
                "utf8_bytes": 0,
                "target_bytes": src_target,
            }
            for src_target in per_source_targets
        ]
        source_buffered_targets: list[int] = [
            int(src_target * 1.15) + 65_536 + min(excluded_bytes, src_target)
            for src_target in per_source_targets
        ]
        source_job_specs: list[list[tuple[tuple[str, ...], Path]]] = []
        job_counter = 0
        for idx, src_files in enumerate(collected_sources):
            jobs_for_src: list[tuple[tuple[str, ...], Path]] = []
            if len(src_files) > 32 and all(
                f.suffix.lower() != ".jsonl" for f in src_files
            ):
                # Fixed 64-file batches stay deterministic across worker counts while
                # still running large plain-text trees in parallel.
                batch_size = 64
                for start in range(0, len(src_files), batch_size):
                    group = tuple(str(f) for f in src_files[start : start + batch_size])
                    shard_path = shard_dir / f"s{idx:03d}_j{job_counter:05d}.chunks"
                    job_counter += 1
                    jobs_for_src.append((group, shard_path))
            else:
                for fpath in src_files:
                    shard_path = shard_dir / f"s{idx:03d}_j{job_counter:05d}.chunks"
                    job_counter += 1
                    jobs_for_src.append(((str(fpath),), shard_path))
            source_job_specs.append(jobs_for_src)

        # Track confirmed prefix shards per source so results are byte-identical
        # across workers=1, 2, 4, 8 while keeping temp disk bounded.
        confirmed_shards: list[list[Path]] = [[] for _ in source_paths]
        prefix_kept_bytes = [0] * len(source_paths)
        prefix_done = [False] * len(source_paths)
        next_confirm_pos = [0] * len(source_paths)
        completed_results: list[dict[int, tuple[Path, int, int]]] = [
            {} for _ in source_paths
        ]

        def _advance_prefix(idx: int) -> None:
            buf_target = source_buffered_targets[idx]
            jobs = source_job_specs[idx]
            comp = completed_results[idx]
            while next_confirm_pos[idx] in comp:
                pos = next_confirm_pos[idx]
                shard_path, docs_scanned, kept_bytes = comp.pop(pos)
                next_confirm_pos[idx] += 1
                if prefix_done[idx]:
                    shard_path.unlink(missing_ok=True)
                    continue
                source_stats[idx]["docs_scanned"] += docs_scanned
                confirmed_shards[idx].append(shard_path)
                prefix_kept_bytes[idx] += kept_bytes
                if prefix_kept_bytes[idx] >= buf_target:
                    prefix_done[idx] = True
            if next_confirm_pos[idx] >= len(jobs):
                prefix_done[idx] = True

        total_jobs = sum(len(j) for j in source_job_specs)
        if workers == 1 or total_jobs <= 1:
            for idx, jobs in enumerate(source_job_specs):
                buf_target = source_buffered_targets[idx]
                for pos, (file_group, shard_path) in enumerate(jobs):
                    if prefix_done[idx]:
                        break
                    created_shards.append(shard_path)
                    _, docs_scanned, _, kept_bytes = _filter_files_to_shard(
                        (
                            file_group,
                            str(shard_path),
                            buf_target,
                            min_chunk_chars,
                            max_chunk_chars,
                        ),
                        workers=workers,
                    )
                    completed_results[idx][pos] = (shard_path, docs_scanned, kept_bytes)
                    _advance_prefix(idx)
        else:
            max_workers = min(workers, total_jobs)
            next_submit_pos = [0] * len(source_paths)
            in_flight_by_src = [0] * len(source_paths)
            in_flight: dict[
                Future[tuple[str, int, int, int]], tuple[int, int, Path]
            ] = {}
            rr_cursor = 0

            def _submit_more(pool: ProcessPoolExecutor) -> None:
                nonlocal rr_cursor
                n_src = len(source_paths)
                while len(in_flight) < max_workers:
                    submitted = False
                    for offset in range(n_src):
                        idx = (rr_cursor + offset) % n_src
                        if prefix_done[idx]:
                            continue
                        if in_flight_by_src[idx] >= max_workers:
                            continue
                        pos = next_submit_pos[idx]
                        if pos >= len(source_job_specs[idx]):
                            continue
                        file_group, shard_path = source_job_specs[idx][pos]
                        next_submit_pos[idx] += 1
                        in_flight_by_src[idx] += 1
                        created_shards.append(shard_path)
                        fut = pool.submit(
                            _filter_files_to_shard,
                            (
                                file_group,
                                str(shard_path),
                                source_buffered_targets[idx],
                                min_chunk_chars,
                                max_chunk_chars,
                            ),
                        )
                        in_flight[fut] = (idx, pos, shard_path)
                        rr_cursor = (idx + 1) % n_src
                        submitted = True
                        break
                    if not submitted:
                        break

            with (
                workers_without_main(),
                ProcessPoolExecutor(
                    max_workers=max_workers,
                    mp_context=multiprocessing.get_context("spawn"),
                ) as pool,
            ):
                _submit_more(pool)
                while in_flight:
                    done_futs, _ = wait(in_flight.keys(), return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        idx, pos, shard_path = in_flight.pop(fut)
                        in_flight_by_src[idx] -= 1
                        _, docs_scanned, _, kept_bytes = fut.result()
                        if prefix_done[idx]:
                            shard_path.unlink(missing_ok=True)
                        else:
                            completed_results[idx][pos] = (
                                shard_path,
                                docs_scanned,
                                kept_bytes,
                            )
                            _advance_prefix(idx)
                    # Cancel any queued speculative futures for sources already past cutoff.
                    for fut, (idx, _, shard_path) in list(in_flight.items()):
                        if prefix_done[idx] and fut.cancel():
                            in_flight.pop(fut)
                            in_flight_by_src[idx] -= 1
                            shard_path.unlink(missing_ok=True)
                    _submit_more(pool)

        # Stream round-robin across sources into temp train & val JSONL with bounded RAM.
        val_threshold = max(1, min(9_999, round(validation_fraction * 10_000)))
        rng = random.Random(seed)

        def _iter_source_shards(shards: list[Path]):
            for sp in shards:
                yield from _read_filtered_chunks(sp, max_chunk_chars)

        shard_iters = [_iter_source_shards(shards) for shards in confirmed_shards]
        active_iters: list[tuple[int, int, Any]] = [
            (idx, per_source_targets[idx], it) for idx, it in enumerate(shard_iters)
        ]

        train_hasher = hashlib.sha256()
        val_hasher = hashlib.sha256()
        train_chunks = 0
        val_chunks = 0
        train_bytes = 0
        val_bytes = 0
        total_rejected_lexicon = 0
        # Buffer up to first 64 chunks to guarantee >=1 train and >=1 val on tiny inputs.
        small_buffer: list[tuple[int, str, bytes]] = []

        with (
            tmp_train_path.open("wb") as train_fh,
            tmp_val_path.open("wb") as val_fh,
        ):

            def _emit(target_split: str, line_bytes: bytes, text_len: int) -> None:
                nonlocal train_chunks, val_chunks, train_bytes, val_bytes
                if target_split == "val":
                    val_fh.write(line_bytes)
                    val_hasher.update(line_bytes)
                    val_chunks += 1
                    val_bytes += text_len
                else:
                    train_fh.write(line_bytes)
                    train_hasher.update(line_bytes)
                    train_chunks += 1
                    train_bytes += text_len

            def _route_chunk(text_bytes: bytes, line_bytes: bytes) -> None:
                in_val = _split_bucket(seed, text_bytes) < val_threshold
                if (
                    in_val
                    and validation_max_bytes is not None
                    and val_bytes >= validation_max_bytes
                ):
                    in_val = False
                _emit("val" if in_val else "train", line_bytes, len(text_bytes))

            def _flush_small_buffer() -> None:
                if not small_buffer:
                    return
                rng.shuffle(small_buffer)
                n_buf = len(small_buffer)
                desired_val = max(1, round(n_buf * validation_fraction))
                if desired_val >= n_buf:
                    desired_val = 1
                for i, (_, txt, lbytes) in enumerate(small_buffer):
                    tlen = len(txt.encode("utf-8"))
                    if i < desired_val and (
                        validation_max_bytes is None or val_bytes < validation_max_bytes
                    ):
                        _emit("val", lbytes, tlen)
                    else:
                        _emit("train", lbytes, tlen)
                small_buffer.clear()

            flushed_initial = False
            turn_bytes = 65_536
            while active_iters:
                order = list(range(len(active_iters)))
                rng.shuffle(order)
                exhausted: set[int] = set()
                for idx_pos in order:
                    src_idx, src_target, it = active_iters[idx_pos]
                    if source_stats[src_idx]["utf8_bytes"] >= src_target:
                        exhausted.add(idx_pos)
                        continue
                    taken_turn = 0
                    while taken_turn < turn_bytes:
                        try:
                            text_bytes = next(it)
                        except StopIteration:
                            exhausted.add(idx_pos)
                            break
                        text = text_bytes.decode("utf-8")
                        h = _chunk_hash64(text_bytes)
                        if not seen_hashes.add(h):
                            continue
                        if "<|" in text or "|>" in text:
                            total_rejected_lexicon += 1
                            raise ValueError(
                                "Zero-Identity Lexicon Filter violated in lexical corpus"
                            )
                        line = json.dumps({"text": text}, ensure_ascii=False)
                        line_bytes = (line + "\n").encode("utf-8")
                        tlen = len(text_bytes)
                        source_stats[src_idx]["chunks_kept"] += 1
                        source_stats[src_idx]["utf8_bytes"] += tlen
                        taken_turn += tlen
                        if not flushed_initial:
                            small_buffer.append((src_idx, text, line_bytes))
                            if len(small_buffer) >= 64:
                                _flush_small_buffer()
                                flushed_initial = True
                        else:
                            _route_chunk(text_bytes, line_bytes)
                        if source_stats[src_idx]["utf8_bytes"] >= src_target:
                            exhausted.add(idx_pos)
                            break
                if exhausted:
                    active_iters = [
                        item
                        for i, item in enumerate(active_iters)
                        if i not in exhausted
                    ]

            if not flushed_initial:
                if len(small_buffer) < 2:
                    raise ValueError(
                        "filter_zero_identity_lexical_corpus retained fewer than 2 clean chunks"
                    )
                _flush_small_buffer()

        if train_chunks + val_chunks < 2:
            raise ValueError(
                "filter_zero_identity_lexical_corpus retained fewer than 2 clean chunks"
            )

        total_utf8_bytes = sum(s["utf8_bytes"] for s in source_stats)
        manifest_sources: dict[str, dict[str, Any]] = {}
        for key, stats in zip(source_keys, source_stats, strict=True):
            stats["achieved_byte_share"] = round(
                stats["utf8_bytes"] / max(1, total_utf8_bytes), 6
            )
            manifest_sources[key] = stats

        files = {
            "lexical_zero_id.train.jsonl": train_hasher.hexdigest(),
            "lexical_zero_id.validation.jsonl": val_hasher.hexdigest(),
        }
        manifest = {
            "format": "klab-zero-identity-lexical-v1",
            "seed": seed,
            "max_bytes": max_bytes,
            "validation_fraction": validation_fraction,
            "validation_max_bytes": validation_max_bytes,
            "excluded_chunks": excluded_chunks,
            "train_chunks": train_chunks,
            "validation_chunks": val_chunks,
            "train_utf8_bytes": train_bytes,
            "validation_utf8_bytes": val_bytes,
            "total_utf8_bytes": total_utf8_bytes,
            "lexicon_violations": total_rejected_lexicon,
            "sources": manifest_sources,
            "files": files,
        }
        tmp_manifest_path.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )

        # Atomically replace final outputs only after all validation & writes succeed.
        train_path = output_dir / "lexical_zero_id.train.jsonl"
        val_path = output_dir / "lexical_zero_id.validation.jsonl"
        manifest_path = output_dir / "manifest.json"
        os.replace(tmp_train_path, train_path)
        os.replace(tmp_val_path, val_path)
        os.replace(tmp_manifest_path, manifest_path)
        return manifest
    finally:
        # A byte cutoff can leave a reader suspended inside an open shard.
        # Close it before unlinking, including on platforms with mandatory locks.
        for reader in shard_iters:
            reader.close()
        for sp in created_shards:
            sp.unlink(missing_ok=True)
        for tmp_p in (tmp_train_path, tmp_val_path, tmp_manifest_path):
            tmp_p.unlink(missing_ok=True)
        try:
            shard_dir.rmdir()
        except OSError:
            pass
