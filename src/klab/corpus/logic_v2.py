"""Rung 3b v2 corpus builders: 10 train domains, 6 unseen schemas, multi-hop CALC, HALT_RESIDUAL.

Strictly separates:
- 10 diverse training SQLite schemas vs 3 completely unseen held-out schemas
  (``validation``/``heldout``) and 3 separate unseen sealed schemas (``final``).
- 8 train ``HALT_RESIDUAL`` unrepresentable modifier families vs 3 completely
  unseen held-out modifier families and 3 separate sealed final families.
- Disjoint 2-hop, 3-hop, and 4-hop ``CALC`` phrasing templates across ``train``,
  ``validation``, and ``final``.
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING, Literal

from klab.ir import (
    BoundLiteral,
    Calc,
    ColumnSpec,
    Emit,
    HaltResidual,
    IrProgram,
    Lookup,
    OutOfScope,
    RegRef,
    SchemaSpec,
    TableSpec,
)

if TYPE_CHECKING:
    from klab.corpus.logic_compiler import CompiledSkeleton, DomainSpec


# --- Disjoint HALT_RESIDUAL Modifier Families -------------------------------
# None of these spans contain _TYPO_SWAPS words (compute, margin, ratio,
# difference, compare, between, adjusted) or prohibited first/second-person
# pronouns, so verbatim substring provenance holds 100% under prompt noise.

RESIDUAL_MODIFIER_FAMILIES: dict[str, dict[str, tuple[str, ...]]] = {
    "train": {
        "rolling_time_window": (
            "over the trailing 72 hours",
            "across the last 14 days",
            "within a 30 minute moving window",
        ),
        "outlier_exclusion": (
            "excluding readings above 3 sigma",
            "ignoring clipped outliers",
            "omitting top decile spikes",
        ),
        "weighting_clause": (
            "weighted by uptime fraction",
            "using inverse variance weights",
            "weighted linearly by age",
        ),
        "unit_conversion": (
            "converted into kelvin",
            "expressed in imperial pounds",
            "rescaled into decibel milliwatts",
        ),
        "conditional_filter": (
            "only when status equals active",
            "restricted to daytime shifts",
            "conditional on humidity below 40 percent",
        ),
        "statistical_aggregation": (
            "taking the 95th percentile",
            "using median smoothing",
            "with exponential decay smoothing",
        ),
        "economic_adjustment": (
            "indexed for quarterly inflation",
            "after seasonal tariff rebate",
            "net of regional surcharge",
        ),
        "lag_lead_offset": (
            "shifted backward by two cycles",
            "lagged by one billing period",
            "relative to prior week baseline",
        ),
    },
    "validation": {
        "confidence_bounds": (
            "with 99 percent confidence bounds",
            "propagating measurement uncertainty",
        ),
        "quantization_rounding": (
            "rounded down to nearest even integer",
            "quantized to 4 bit steps",
        ),
        "statutory_clamp": (
            "subject to statutory safety ceiling",
            "clamped by audit threshold",
        ),
    },
    "final": {
        "spline_interpolation": (
            "interpolated cubically across breakpoints",
            "blended with piecewise spline",
        ),
        "prorata_quota": (
            "allocated proportionally under cap",
            "prorated across shared tenants",
        ),
        "hysteresis_debounce": (
            "after three consecutive trigger frames",
            "with asymmetric hysteresis deadband",
        ),
    },
}


def residual_spans_for_split(split: str) -> tuple[tuple[str, str], ...]:
    """Return ``((family_name, span), ...)`` for ``split``."""
    if split not in RESIDUAL_MODIFIER_FAMILIES:
        raise ValueError(f"unsupported split for residual modifiers: {split!r}")
    out: list[tuple[str, str]] = []
    for family, spans in RESIDUAL_MODIFIER_FAMILIES[split].items():
        for span in spans:
            out.append((family, span))
    return tuple(out)


# High-cardinality procedural modifier vocabulary for split == "train".
# Every word is strictly disjoint from validation/final modifier spans,
# _TYPO_SWAPS, and zero-identity forbidden pronouns.
_PROC_WINDOW_PREPS: tuple[str, ...] = (
    "over",
    "across",
    "within",
    "spanning",
    "covering",
    "inside",
)
_PROC_WINDOW_ADJS: tuple[str, ...] = (
    "trailing",
    "sliding",
    "rolling",
    "previous",
    "recent",
    "prior",
    "past",
)
_PROC_WINDOW_UNITS: tuple[str, ...] = (
    "seconds",
    "minutes",
    "hours",
    "days",
    "shifts",
    "epochs",
    "batches",
    "windows",
    "intervals",
    "cycles",
)
_PROC_FILTER_VERBS: tuple[str, ...] = (
    "excluding",
    "omitting",
    "dropping",
    "discarding",
    "filtering out",
    "skipping",
    "ignoring",
)
_PROC_FILTER_NOUNS: tuple[str, ...] = (
    "readings",
    "samples",
    "spikes",
    "transients",
    "bursts",
    "frames",
    "pulses",
    "events",
    "records",
    "entries",
)
_PROC_FILTER_CONDS: tuple[str, ...] = (
    "above {n} sigma",
    "below {n} percent",
    "outside nominal band",
    "during standby mode",
    "from idle partitions",
    "during startup ramp",
    "beyond {n} standard units",
    "under fault state",
)
_PROC_WEIGHT_HEADS: tuple[str, ...] = (
    "weighted by",
    "scaled using",
    "normalized by",
    "reweighted via",
    "balanced against",
)
_PROC_WEIGHT_FACTORS: tuple[str, ...] = (
    "uptime fraction",
    "inverse variance",
    "duty factor",
    "decay kernel",
    "sample count",
    "active hours",
    "load share",
    "channel gain",
    "reliability index",
    "cohort size",
)
_PROC_UNIT_VERBS: tuple[str, ...] = (
    "converted into",
    "expressed in",
    "transformed to",
    "rescaled into",
    "mapped onto",
)
_PROC_UNIT_TARGETS: tuple[str, ...] = (
    "kelvin",
    "rankine",
    "kilopascals",
    "megajoules",
    "milliwatts",
    "decibel milliwatts",
    "metric tonnes",
    "imperial pounds",
    "liters per hour",
    "newton meters",
    "microseconds",
    "parts per billion",
)
_PROC_AGG_PHRASES: tuple[str, ...] = (
    "taking the {p}th percentile",
    "with {n} point moving average",
    "using trimmed mean at {p} percent",
    "via exponential decay factor {f}",
    "with median filter width {n}",
    "using harmonic mean across blocks",
    "under winsorized tail cutoff {p} percent",
)
_PROC_LAG_PHRASES: tuple[str, ...] = (
    "shifted backward by {n} {unit}",
    "lagged by {n} {unit}",
    "offset ahead by {n} {unit}",
    "aligned to prior {unit} boundary",
    "after {n} {unit} settling delay",
    "net of {n} percent seasonal rebate",
    "indexed to base year {y} tariff",
)

_RESERVED_KEY_PREFIXES: frozenset[str] = frozenset(
    {
        # Known v2 train, validation unseen, and final unseen domain prefixes
        "NDE",
        "INV",
        "SKU",
        "CAM",
        "BAT",
        "SPN",
        "PMP",
        "CHL",
        "RFT",
        "SLR",
        "BLD",
        "VSL",
        "CRY",
        "BOG",
        "CLN",
        "HSL",
        # Reserved English pronouns / stopwords / IR operators / split tags
        "YOU",
        "OUR",
        "ARE",
        "NOT",
        "AND",
        "FOR",
        "THE",
        "HIM",
        "HER",
        "HIS",
        "SHE",
        "YES",
        "WHO",
        "WHY",
        "HOW",
        "CAN",
        "MAY",
        "SUB",
        "ADD",
        "MUL",
        "DIV",
        "CMP",
        "SUM",
        "AVG",
        "MIN",
        "MAX",
        "VAL",
        "FIN",
        "DEV",
        "LOG",
        "ERR",
        "SQL",
        "OOS",
        "ZXQ",
        "KLM",
        "VBN",
        "QWE",
    }
)
_UPPER_ALPHA: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def sample_train_residual_span(rng: random.Random) -> tuple[str, str]:
    """Draw a ``(family_name, span)`` for ``split == 'train'`` with high span diversity.

    Combines the 8 curated training families (40%) with a high-cardinality
    combinatorial/procedural modifier generator (60%) so ``[INGRESS]`` and
    ``[EGRESS]`` learn verbatim span copying rather than memorizing fixed phrases.
    """
    if rng.random() < 0.40:
        curated = residual_spans_for_split("train")
        return curated[rng.randrange(len(curated))]
    kind = rng.randrange(6)
    if kind == 0:
        prep = rng.choice(_PROC_WINDOW_PREPS)
        adj = rng.choice(_PROC_WINDOW_ADJS)
        n = rng.randint(2, 180)
        unit = rng.choice(_PROC_WINDOW_UNITS)
        return "proc_window", f"{prep} the {adj} {n} {unit}"
    if kind == 1:
        verb = rng.choice(_PROC_FILTER_VERBS)
        noun = rng.choice(_PROC_FILTER_NOUNS)
        cond = rng.choice(_PROC_FILTER_CONDS).format(n=rng.randint(2, 25))
        return "proc_filter", f"{verb} {noun} {cond}"
    if kind == 2:
        head = rng.choice(_PROC_WEIGHT_HEADS)
        factor = rng.choice(_PROC_WEIGHT_FACTORS)
        return "proc_weight", f"{head} {factor}"
    if kind == 3:
        verb = rng.choice(_PROC_UNIT_VERBS)
        target = rng.choice(_PROC_UNIT_TARGETS)
        return "proc_unit", f"{verb} {target}"
    if kind == 4:
        tpl = rng.choice(_PROC_AGG_PHRASES)
        p = rng.choice((5, 10, 25, 75, 80, 90, 95, 99))
        n = rng.randint(3, 32)
        f_val = f"0.{rng.randint(15, 95)}"
        return "proc_agg", tpl.format(p=p, n=n, f=f_val)
    tpl = rng.choice(_PROC_LAG_PHRASES)
    n = rng.randint(1, 24)
    unit = rng.choice(("cycle", "hour", "shift", "period", "batch", "window"))
    y = rng.randint(2018, 2025)
    return "proc_lag", tpl.format(n=n, unit=unit, y=y)


def sample_oov_key_prefix(rng: random.Random) -> str:
    """Draw a procedural 3-letter uppercase key prefix disjoint from all known schemas."""
    for _ in range(128):
        cand = "".join(rng.choice(_UPPER_ALPHA) for _ in range(3))
        if cand not in _RESERVED_KEY_PREFIXES:
            return cand
    raise RuntimeError("failed to sample disjoint procedural key prefix")


# --- Multi-Hop CALC Phrasing Templates (2-hop, 3-hop, 4-hop) ----------------

_MH_REL_HEADROOM_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compute relative headroom ({b} minus {a}) divided by {b} for {noun} {key}",
        "find fractional clearance of {b} minus {a} over {b} on {tbl} {noun} {key}",
        "calculate ({b} less {a}) over {b} for {noun} {key} in {tbl}",
        "evaluate normalized headroom ({b} - {a}) / {b} on {noun} {key}",
        "determine remaining share ({b} minus {a}) as a ratio of {b} for {noun} {key}",
        "compute reserve fraction ({b} - {a}) divided by {b} at {tbl} {key}",
        "get proportional spare capacity ({b} less {a}) per {b} on {noun} {key}",
        "derive relative gap ({b} minus {a}) relative to {b} for {noun} {key}",
        "measure unused proportion ({b} - {a}) over {b} for {tbl} entry {key}",
        "find ratio of ({b} minus {a}) to {b} on {noun} {key}",
        "calculate fractional reserve ({b} less {a}) divided by {b} at {noun} {key}",
        "compute unitless clearance ({b} - {a}) / {b} for {noun} {key}",
    ),
    "validation": (
        "quantify normalized reserve ({b} minus {a}) per unit {b} on {noun} {key}",
        "express remaining {tbl} slack ({b} - {a}) as fraction of {b} at {key}",
    ),
    "final": (
        "obtain dimensionless spare share ({b} less {a}) out of {b} on {noun} {key}",
        "state relative {tbl} clearance taking ({b} - {a}) over {b} for {key}",
    ),
}

_MH_AFFINE_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "multiply {a} of {noun} {key} by {k} then add {c}",
        "scale {tbl} {a} on {noun} {key} by factor {k} and shift by {c}",
        "compute ({a} times {k}) plus {c} for {noun} {key}",
        "apply linear transform {a} * {k} + {c} at {tbl} {key}",
        "calculate {a} multiplied by {k} plus offset {c} on {noun} {key}",
        "evaluate affine calibration {a} * {k} + {c} for {noun} {key}",
        "take {noun} {key} {a}, multiply by {k}, then increase by {c}",
        "find scaled reading {a} times {k} shifted up by {c} on {noun} {key}",
        "compute calibrated {tbl} {a}: scale by {k} and add bias {c} at {key}",
        "determine ({a} * {k}) + {c} for {noun} {key} in {tbl}",
        "rescale {a} at {noun} {key} by {k} then add {c}",
        "compute linear projection {a} times {k} plus {c} on {noun} {key}",
    ),
    "validation": (
        "derive linear gain-offset {a} times {k} plus {c} for {tbl} {noun} {key}",
        "map {noun} {key} {a} via multiplier {k} followed by additive bias {c}",
    ),
    "final": (
        "transform {a} on {noun} {key} by gain {k} and additive constant {c}",
        "form affine calibration ({a} * {k}) + {c} on {tbl} entry {key}",
    ),
}

_MH_CONTRAST_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compute normalized contrast ({a} on {ka} minus {kb}) divided by ({ka} plus {kb}) in {tbl}",
        "calculate ({a}({ka}) - {a}({kb})) / ({a}({ka}) + {a}({kb})) for {noun} {ka} and {noun} {kb}",
        "find relative difference index ({ka} minus {kb}) over ({ka} plus {kb}) on {a}",
        "evaluate michelson contrast on {a} for {noun} {ka} against {noun} {kb}",
        "compute symmetric contrast ({ka} - {kb}) / ({ka} + {kb}) of {tbl} {a}",
        "divide the difference of {a} ({ka} minus {kb}) by the sum ({ka} plus {kb})",
        "calculate dimensionless contrast ({a} at {noun} {ka} less {noun} {kb}) over their sum",
        "derive balance index ({ka} - {kb}) / ({ka} + {kb}) for {a} in {tbl}",
        "measure normalized spread ({noun} {ka} minus {noun} {kb}) divided by ({noun} {ka} plus {noun} {kb}) on {a}",
        "compute ratio of ({a} on {ka} - {a} on {kb}) to ({a} on {ka} + {a} on {kb})",
        "find normalized asymmetry ({ka} less {kb}) over ({ka} plus {kb}) in {tbl} {a}",
        "evaluate ({noun} {ka} - {noun} {kb}) divided by ({noun} {ka} + {noun} {kb}) for {a}",
    ),
    "validation": (
        "quantify symmetric disparity ({ka} minus {kb}) over ({ka} plus {kb}) on {tbl} {a}",
        "express normalized contrast of {a} taking ({noun} {ka} - {noun} {kb}) divided by their sum",
    ),
    "final": (
        "obtain signed balance index ({noun} {ka} less {noun} {kb}) per total ({ka} + {kb}) on {a}",
        "derive two-entry contrast ({a}({ka}) - {a}({kb})) / ({a}({ka}) + {a}({kb})) in {tbl}",
    ),
}

_MH_FOUR_HOP_TEMPLATES: dict[str, tuple[str, ...]] = {
    "train": (
        "compute (({b} minus {a}) divided by {b}) times {k} plus {c} for {noun} {key}",
        "take ({b} - {a}) / {b} on {noun} {key}, multiply by {k}, then add {c}",
        "calculate affine headroom score (({b} - {a}) / {b}) * {k} + {c} at {tbl} {key}",
        "scale relative clearance ({b} less {a}) over {b} by {k} and add {c} for {noun} {key}",
        "evaluate (({b} - {a}) / {b}) multiplied by {k} plus offset {c} on {noun} {key}",
        "find normalized headroom ({b} minus {a}) / {b}, scale by {k}, and shift by {c} at {noun} {key}",
        "compute 4-step index: ({b} - {a}) / {b} times {k} plus {c} for {tbl} {noun} {key}",
        "derive calibrated reserve (({b} less {a}) divided by {b}) * {k} + {c} on {noun} {key}",
        "calculate (({b} minus {a}) over {b}) times {k} shifted by {c} for {noun} {key}",
        "evaluate scaled reserve fraction (({b} - {a}) / {b}) * {k} + {c} on {noun} {key}",
        "compute reserve ({b} - {a}) divided by {b}, then multiply by {k} and add {c} at {key}",
        "apply gain {k} and bias {c} to ({b} minus {a}) / {b} for {tbl} entry {key}",
    ),
    "validation": (
        "quantify calibrated slack (({b} minus {a}) divided by {b}) times {k} plus {c} on {noun} {key}",
        "express affine clearance score (({b} - {a}) / {b}) * {k} + {c} for {tbl} {noun} {key}",
    ),
    "final": (
        "obtain transformed reserve (({b} less {a}) / {b}) * {k} + {c} at {tbl} entry {key}",
        "derive scaled spare index taking (({b} - {a}) / {b}) multiplied by {k} plus {c} on {noun} {key}",
    ),
}


# --- 6 Extra Training Domains (Total = 10 Train Domains) --------------------


def _make_domain(
    *,
    schema_id: str,
    table_name: str,
    key_col: str,
    col_a: ColumnSpec,
    col_b: ColumnSpec,
    col_c: ColumnSpec,
    col_d: ColumnSpec,
    key_prefix: str,
    entity_noun: str,
    train_missing: tuple[str, ...],
    val_missing: tuple[str, ...],
    final_missing: tuple[str, ...],
    train_oos: tuple[tuple[str, str], ...],
    val_oos: tuple[tuple[str, str], ...],
    final_oos: tuple[tuple[str, str], ...],
    corrupt_tables: tuple[str, ...],
) -> DomainSpec:
    from klab.corpus.logic_compiler import DomainSpec

    tbl = TableSpec(
        name=table_name,
        key_col=key_col,
        columns=(ColumnSpec(key_col, "TEXT"), col_a, col_b, col_c, col_d),
        row_keys=tuple(f"{key_prefix}{i:04d}" for i in range(1, 5)),
    )
    return DomainSpec(
        schema=SchemaSpec(schema_id=schema_id, tables=(tbl,)),
        table=tbl,
        key_prefix=key_prefix,
        entity_noun=entity_noun,
        metric_a=col_a.name,
        metric_b=col_b.name,
        aux_metric=col_c.name,
        train_missing_symbols=train_missing,
        val_missing_symbols=val_missing,
        final_missing_symbols=final_missing,
        train_oos_queries=train_oos,
        val_oos_queries=val_oos,
        final_oos_queries=final_oos,
        corrupt_tables=corrupt_tables,
    )


def v2_extra_train_domains() -> tuple[DomainSpec, ...]:
    """Six additional diverse training domains (combined with default 4 -> 10 train domains)."""
    return (
        _make_domain(
            schema_id="hvac_chillers",
            table_name="chiller_units",
            key_col="chiller_id",
            col_a=ColumnSpec(
                "supply_c", "REAL", low=4.0, high=18.0, precision=2, unit="degC"
            ),
            col_b=ColumnSpec(
                "return_c", "REAL", low=12.0, high=32.0, precision=2, unit="degC"
            ),
            col_c=ColumnSpec(
                "flow_gpm", "REAL", low=20.0, high=450.0, precision=2, unit="gpm"
            ),
            col_d=ColumnSpec(
                "kw_draw", "REAL", low=15.0, high=240.0, precision=2, unit="kW"
            ),
            key_prefix="CHL",
            entity_noun="chiller",
            train_missing=("glycol_pct", "wetbulb_c", "fouling_factor"),
            val_missing=("evap_approach_c", "cond_pinch_c"),
            final_missing=("subcool_delta_c", "superheat_bias_c"),
            train_oos=(
                ("write a poem about cold air ducts", "SOCIAL_OR_OPINION"),
                ("tell a joke about frozen compressors", "SOCIAL_OR_OPINION"),
                ("call the hvac contractor to schedule service", "EXTERNAL_ACTION"),
                ("send an invoice to the facilities team", "EXTERNAL_ACTION"),
                (
                    "predict winter snowfall totals in alpine towns",
                    "UNSUPPORTED_DOMAIN",
                ),
                ("explain medieval ice house architecture", "UNSUPPORTED_DOMAIN"),
            ),
            val_oos=(
                ("rate the comfort of office air conditioning", "SOCIAL_OR_OPINION"),
                ("dispatch a technician to clean the rooftop coil", "EXTERNAL_ACTION"),
                ("list refrigerant treaties signed in 1987", "UNSUPPORTED_DOMAIN"),
            ),
            final_oos=(
                (
                    "debate whether dry heat feels better than humidity",
                    "SOCIAL_OR_OPINION",
                ),
                ("order replacement compressor belts online", "EXTERNAL_ACTION"),
                ("describe arctic permafrost thaw mechanics", "UNSUPPORTED_DOMAIN"),
            ),
            corrupt_tables=("boiler_logs", "thermostat_events"),
        ),
        _make_domain(
            schema_id="battery_packs",
            table_name="cell_modules",
            key_col="module_id",
            col_a=ColumnSpec(
                "pack_v", "REAL", low=32.0, high=54.0, precision=2, unit="V"
            ),
            col_b=ColumnSpec(
                "max_v", "REAL", low=48.0, high=64.0, precision=2, unit="V"
            ),
            col_c=ColumnSpec(
                "soc_pct", "REAL", low=10.0, high=98.0, precision=2, unit="pct"
            ),
            col_d=ColumnSpec("cycle_cnt", "INTEGER", low=25, high=2400),
            key_prefix="BAT",
            entity_noun="module",
            train_missing=("internal_mohm", "crate_limit", "self_disch_pct"),
            val_missing=("dendrite_risk_idx", "cell_imbalance_mv"),
            final_missing=("sei_growth_rate", "thermal_runaway_c"),
            train_oos=(
                ("recommend a popular electric scooter brand", "SOCIAL_OR_OPINION"),
                (
                    "share tips for reducing range anxiety on road trips",
                    "SOCIAL_OR_OPINION",
                ),
                ("ship spare lithium cells to the west warehouse", "EXTERNAL_ACTION"),
                ("email safety compliance about battery storage", "EXTERNAL_ACTION"),
                ("forecast global lithium carbonate spot prices", "UNSUPPORTED_DOMAIN"),
                ("describe volcanic mineral deposits in chile", "UNSUPPORTED_DOMAIN"),
            ),
            val_oos=(
                (
                    "judge which electric vehicle interior looks cleanest",
                    "SOCIAL_OR_OPINION",
                ),
                ("book a hazardous cargo courier for used packs", "EXTERNAL_ACTION"),
                (
                    "summarize nineteenth century voltaic pile history",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            final_oos=(
                (
                    "give advice on picking a portable camping lantern",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "register the battery serial numbers on the portal",
                    "EXTERNAL_ACTION",
                ),
                (
                    "explain cobalt mining geopolitics in central africa",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            corrupt_tables=("charger_sessions", "ev_fleets"),
        ),
        _make_domain(
            schema_id="cnc_spindles",
            table_name="spindle_heads",
            key_col="spindle_id",
            col_a=ColumnSpec(
                "torque_nm", "REAL", low=5.0, high=95.0, precision=2, unit="Nm"
            ),
            col_b=ColumnSpec(
                "limit_nm", "REAL", low=60.0, high=160.0, precision=2, unit="Nm"
            ),
            col_c=ColumnSpec("rpm_val", "INTEGER", low=1500, high=24000),
            col_d=ColumnSpec("runout_um", "REAL", low=1.0, high=25.0, precision=2),
            key_prefix="SPN",
            entity_noun="spindle",
            train_missing=("flute_load_mm", "chip_thick_um", "collet_taper"),
            val_missing=("chatter_band_hz", "bearing_preload_n"),
            final_missing=("tool_deflect_um", "coolant_mist_bar"),
            train_oos=(
                ("suggest a funny slogan for a machine shop", "SOCIAL_OR_OPINION"),
                ("recommend beginner woodworking chisels", "SOCIAL_OR_OPINION"),
                ("order carbide endmills from the tool vendor", "EXTERNAL_ACTION"),
                ("text the night machinist to pause job four", "EXTERNAL_ACTION"),
                ("explain iron age bronze casting alloys", "UNSUPPORTED_DOMAIN"),
                ("predict quarterly aerospace defense spending", "UNSUPPORTED_DOMAIN"),
            ),
            val_oos=(
                (
                    "critique the aesthetic finish of a milled clock case",
                    "SOCIAL_OR_OPINION",
                ),
                ("schedule a metrology calibration truck visit", "EXTERNAL_ACTION"),
                (
                    "describe steam engine governor inventions of 1788",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            final_oos=(
                (
                    "debate manual lathes versus automated mills for hobbyists",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "file a warranty claim for a chipped ceramic bearing",
                    "EXTERNAL_ACTION",
                ),
                ("outline tungsten ore refining chemistry", "UNSUPPORTED_DOMAIN"),
            ),
            corrupt_tables=("tool_crib", "gcode_jobs"),
        ),
        _make_domain(
            schema_id="water_pumps",
            table_name="pump_stations",
            key_col="pump_id",
            col_a=ColumnSpec(
                "head_bar", "REAL", low=1.5, high=12.0, precision=2, unit="bar"
            ),
            col_b=ColumnSpec(
                "rated_bar", "REAL", low=8.0, high=22.0, precision=2, unit="bar"
            ),
            col_c=ColumnSpec(
                "flow_lps", "REAL", low=5.0, high=180.0, precision=2, unit="lps"
            ),
            col_d=ColumnSpec("motor_amp", "REAL", low=4.0, high=95.0, precision=2),
            key_prefix="PMP",
            entity_noun="pump",
            train_missing=("npsh_margin_m", "impeller_trim", "suction_loss_bar"),
            val_missing=("cavitation_idx", "seal_flush_lpm"),
            final_missing=("friction_head_m", "surge_wave_bar"),
            train_oos=(
                ("write a short story about a river ferry", "SOCIAL_OR_OPINION"),
                ("recommend scenic waterfalls for a weekend hike", "SOCIAL_OR_OPINION"),
                (
                    "notify municipal dispatch about low street pressure",
                    "EXTERNAL_ACTION",
                ),
                ("email the water utility billing office", "EXTERNAL_ACTION"),
                (
                    "forecast monsoon rainfall across southeast asia",
                    "UNSUPPORTED_DOMAIN",
                ),
                ("explain roman aqueduct stone masonry methods", "UNSUPPORTED_DOMAIN"),
            ),
            val_oos=(
                ("rate which coastal harbor has the best sunset", "SOCIAL_OR_OPINION"),
                ("dispatch a valve crew to flush hydrant twelve", "EXTERNAL_ACTION"),
                ("describe marine coral reef bleaching causes", "UNSUPPORTED_DOMAIN"),
            ),
            final_oos=(
                ("give tips for keeping backyard koi ponds clear", "SOCIAL_OR_OPINION"),
                ("submit a municipal discharge permit renewal", "EXTERNAL_ACTION"),
                ("outline deep ocean thermohaline circulation", "UNSUPPORTED_DOMAIN"),
            ),
            corrupt_tables=("reservoir_levels", "pipe_leaks"),
        ),
        _make_domain(
            schema_id="rf_transceivers",
            table_name="rf_channels",
            key_col="chan_id",
            col_a=ColumnSpec(
                "tx_mw", "REAL", low=10.0, high=250.0, precision=2, unit="mW"
            ),
            col_b=ColumnSpec(
                "cap_mw", "REAL", low=150.0, high=500.0, precision=2, unit="mW"
            ),
            col_c=ColumnSpec("snr_db", "REAL", low=8.0, high=42.0, precision=2),
            col_d=ColumnSpec("bw_mhz", "REAL", low=5.0, high=160.0, precision=2),
            key_prefix="RFC",
            entity_noun="channel",
            train_missing=("fade_margin_db", "antenna_gain_dbi", "cable_atten_db"),
            val_missing=("multipath_ns", "doppler_shift_hz"),
            final_missing=("intermod_floor_db", "phase_jitter_rad"),
            train_oos=(
                ("recommend a good podcast about amateur radio", "SOCIAL_OR_OPINION"),
                ("tell a joke about dropped phone calls", "SOCIAL_OR_OPINION"),
                ("submit a spectrum license filing to regulators", "EXTERNAL_ACTION"),
                ("call the tower climber to realign the dish", "EXTERNAL_ACTION"),
                ("explain solar flare magnetosphere storms", "UNSUPPORTED_DOMAIN"),
                ("summarize marconi transatlantic radio history", "UNSUPPORTED_DOMAIN"),
            ),
            val_oos=(
                (
                    "judge which classical symphony sounds clearest on vinyl",
                    "SOCIAL_OR_OPINION",
                ),
                (
                    "book crane access for the hilltop mast inspection",
                    "EXTERNAL_ACTION",
                ),
                ("describe bat echolocation neural pathways", "UNSUPPORTED_DOMAIN"),
            ),
            final_oos=(
                (
                    "share advice on curing stage fright before a broadcast",
                    "SOCIAL_OR_OPINION",
                ),
                ("order weatherproof coaxial connectors from stock", "EXTERNAL_ACTION"),
                ("explain pulsar radio emission astrophysics", "UNSUPPORTED_DOMAIN"),
            ),
            corrupt_tables=("spectrum_auctions", "cell_towers"),
        ),
        _make_domain(
            schema_id="solar_arrays",
            table_name="pv_strings",
            key_col="string_id",
            col_a=ColumnSpec(
                "dc_kw", "REAL", low=4.0, high=85.0, precision=2, unit="kW"
            ),
            col_b=ColumnSpec(
                "cap_kw", "REAL", low=50.0, high=140.0, precision=2, unit="kW"
            ),
            col_c=ColumnSpec("irrad_wm2", "REAL", low=120.0, high=1050.0, precision=2),
            col_d=ColumnSpec(
                "panel_c", "REAL", low=18.0, high=74.0, precision=2, unit="degC"
            ),
            key_prefix="PVS",
            entity_noun="string",
            train_missing=("soiling_loss_pct", "tilt_coeff", "shading_factor"),
            val_missing=("albedo_gain_pct", "mppt_derate_kw"),
            final_missing=("bifacial_ratio", "azimuth_penalty_pct"),
            train_oos=(
                ("write a haiku about sunny desert mornings", "SOCIAL_OR_OPINION"),
                ("recommend sunscreen brands for rooftop work", "SOCIAL_OR_OPINION"),
                ("schedule a panel washing crew for tuesday", "EXTERNAL_ACTION"),
                ("email the grid utility about net metering credit", "EXTERNAL_ACTION"),
                ("predict cloud cover over nevada next week", "UNSUPPORTED_DOMAIN"),
                (
                    "explain silicon wafer crystal pulling economics",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            val_oos=(
                ("debate whether desert landscapes feel peaceful", "SOCIAL_OR_OPINION"),
                ("reserve a scissor lift for the carport array", "EXTERNAL_ACTION"),
                (
                    "describe chlorophyll photosynthesis light reactions",
                    "UNSUPPORTED_DOMAIN",
                ),
            ),
            final_oos=(
                (
                    "suggest rooftop garden plants that tolerate heat",
                    "SOCIAL_OR_OPINION",
                ),
                ("sign the power purchase agreement pdf", "EXTERNAL_ACTION"),
                ("outline nuclear fusion tokamak plasma physics", "UNSUPPORTED_DOMAIN"),
            ),
            corrupt_tables=("weather_forecasts", "utility_tariffs"),
        ),
    )


def v2_train_domains() -> tuple[DomainSpec, ...]:
    """All 10 training domains for Rung 3b (4 original + 6 new)."""
    from klab.corpus.logic_compiler import default_domains

    return (*default_domains(), *v2_extra_train_domains())


# --- 6 Strictly Unseen Zero-Shot SQLite Schemas (3 heldout + 3 final) -------


def v2_unseen_domains(split: str) -> tuple[DomainSpec, ...]:
    """Return strictly held-out zero-shot SQLite schemas NEVER present in training."""
    if split in {"validation", "heldout"}:
        return (
            _make_domain(
                schema_id="turbine_telemetry",
                table_name="turbine_blades",
                key_col="blade_id",
                col_a=ColumnSpec(
                    "tip_temp_k",
                    "REAL",
                    low=620.0,
                    high=1180.0,
                    precision=2,
                    unit="degK",
                ),
                col_b=ColumnSpec(
                    "max_temp_k",
                    "REAL",
                    low=980.0,
                    high=1450.0,
                    precision=2,
                    unit="degK",
                ),
                col_c=ColumnSpec("rpm_load", "INTEGER", low=3000, high=14500),
                col_d=ColumnSpec(
                    "blade_mass_g", "REAL", low=180.0, high=920.0, precision=2, unit="g"
                ),
                key_prefix="BLD",
                entity_noun="blade",
                train_missing=("creep_factor",),
                val_missing=("ceramic_coat_um", "film_cool_ratio"),
                final_missing=("flutter_margin_hz",),
                train_oos=(),
                val_oos=(
                    ("rate the sound of jet engines at takeoff", "SOCIAL_OR_OPINION"),
                    ("ship the cracked turbine rotor to inspection", "EXTERNAL_ACTION"),
                    ("explain wind tunnel history in 1920", "UNSUPPORTED_DOMAIN"),
                ),
                final_oos=(),
                corrupt_tables=("jet_hangars", "rotor_scrap"),
            ),
            _make_domain(
                schema_id="maritime_freight",
                table_name="freight_vessels",
                key_col="vessel_id",
                col_a=ColumnSpec(
                    "draft_m", "REAL", low=4.5, high=14.2, precision=2, unit="m"
                ),
                col_b=ColumnSpec(
                    "max_draft_m", "REAL", low=11.0, high=19.5, precision=2, unit="m"
                ),
                col_c=ColumnSpec(
                    "cargo_tons",
                    "REAL",
                    low=1200.0,
                    high=65000.0,
                    precision=1,
                    unit="t",
                ),
                col_d=ColumnSpec("fuel_tpd", "REAL", low=12.0, high=95.0, precision=2),
                key_prefix="VSL",
                entity_noun="vessel",
                train_missing=("ballast_coeff",),
                val_missing=("hull_drag_coeff", "salinity_buoy_m"),
                final_missing=("swell_heave_m",),
                train_oos=(),
                val_oos=(
                    ("recommend a maritime adventure novel", "SOCIAL_OR_OPINION"),
                    ("radio the harbor pilot to assign berth six", "EXTERNAL_ACTION"),
                    (
                        "describe eighteenth century sextant navigation",
                        "UNSUPPORTED_DOMAIN",
                    ),
                ),
                final_oos=(),
                corrupt_tables=("port_customs", "crew_rosters"),
            ),
            _make_domain(
                schema_id="cryo_storage",
                table_name="cryo_tanks",
                key_col="tank_id",
                col_a=ColumnSpec(
                    "boiloff_lph", "REAL", low=1.5, high=24.0, precision=2, unit="lph"
                ),
                col_b=ColumnSpec(
                    "max_boiloff_lph",
                    "REAL",
                    low=18.0,
                    high=48.0,
                    precision=2,
                    unit="lph",
                ),
                col_c=ColumnSpec(
                    "pressure_bar", "REAL", low=1.2, high=16.5, precision=2, unit="bar"
                ),
                col_d=ColumnSpec(
                    "fill_pct", "REAL", low=15.0, high=95.0, precision=2, unit="pct"
                ),
                key_prefix="CRYO",
                entity_noun="tank",
                train_missing=("vacuum_leak_pa",),
                val_missing=("jacket_loss_w", "ullage_vent_bar"),
                final_missing=("stratify_grad_k",),
                train_oos=(),
                val_oos=(
                    (
                        "share a joke about liquid nitrogen ice cream",
                        "SOCIAL_OR_OPINION",
                    ),
                    ("order a cryogenic tanker refill for friday", "EXTERNAL_ACTION"),
                    (
                        "explain superfluid helium quantum vortices",
                        "UNSUPPORTED_DOMAIN",
                    ),
                ),
                final_oos=(),
                corrupt_tables=("gas_cylinders", "dewars_archive"),
            ),
        )
    if split == "final":
        return (
            _make_domain(
                schema_id="rail_diagnostics",
                table_name="rail_bogies",
                key_col="bogie_id",
                col_a=ColumnSpec(
                    "axle_load_kn", "REAL", low=80.0, high=220.0, precision=2, unit="kN"
                ),
                col_b=ColumnSpec(
                    "rated_load_kn",
                    "REAL",
                    low=180.0,
                    high=320.0,
                    precision=2,
                    unit="kN",
                ),
                col_c=ColumnSpec(
                    "wheel_wear_mm", "REAL", low=1.0, high=18.0, precision=2, unit="mm"
                ),
                col_d=ColumnSpec(
                    "speed_kmh", "REAL", low=40.0, high=260.0, precision=1
                ),
                key_prefix="BGY",
                entity_noun="bogie",
                train_missing=("cant_def_mm",),
                val_missing=("rail_gauge_bias_mm",),
                final_missing=("flange_wear_idx", "bearing_temp_bias_c"),
                train_oos=(),
                val_oos=(),
                final_oos=(
                    ("recommend scenic alpine train journeys", "SOCIAL_OR_OPINION"),
                    (
                        "dispatch a track geometry car to milepost nine",
                        "EXTERNAL_ACTION",
                    ),
                    (
                        "describe steam locomotive valve gear history",
                        "UNSUPPORTED_DOMAIN",
                    ),
                ),
                corrupt_tables=("ticket_fares", "station_clocks"),
            ),
            _make_domain(
                schema_id="cleanroom_monitor",
                table_name="cleanroom_bays",
                key_col="bay_id",
                col_a=ColumnSpec(
                    "particle_ppm", "REAL", low=2.0, high=45.0, precision=2, unit="ppm"
                ),
                col_b=ColumnSpec(
                    "limit_ppm", "REAL", low=30.0, high=100.0, precision=2, unit="ppm"
                ),
                col_c=ColumnSpec(
                    "airflow_cfm", "REAL", low=400.0, high=4500.0, precision=1
                ),
                col_d=ColumnSpec(
                    "dp_pa", "REAL", low=8.0, high=55.0, precision=2, unit="Pa"
                ),
                key_prefix="CLN",
                entity_noun="bay",
                train_missing=("hepa_load_pa",),
                val_missing=("gown_shed_rate",),
                final_missing=("laminar_decay_idx", "ulpa_bypass_pct"),
                train_oos=(),
                val_oos=(),
                final_oos=(
                    ("rate how comfortable bunny suits feel", "SOCIAL_OR_OPINION"),
                    ("order sterile nitrile gloves for bay three", "EXTERNAL_ACTION"),
                    (
                        "summarize semiconductor lithography patent law",
                        "UNSUPPORTED_DOMAIN",
                    ),
                ),
                corrupt_tables=("wafer_pricing", "badge_logs"),
            ),
            _make_domain(
                schema_id="hydro_control",
                table_name="hydro_sluices",
                key_col="gate_id",
                col_a=ColumnSpec(
                    "head_m", "REAL", low=6.0, high=48.0, precision=2, unit="m"
                ),
                col_b=ColumnSpec(
                    "crest_m", "REAL", low=35.0, high=85.0, precision=2, unit="m"
                ),
                col_c=ColumnSpec("flow_cms", "REAL", low=15.0, high=420.0, precision=2),
                col_d=ColumnSpec(
                    "torque_knm", "REAL", low=25.0, high=310.0, precision=2, unit="kNm"
                ),
                key_prefix="HSL",
                entity_noun="sluice",
                train_missing=("silt_drag_coeff",),
                val_missing=("tailwater_bias_m",),
                final_missing=("seepage_rate_cms", "spillway_nappe_m"),
                train_oos=(),
                val_oos=(),
                final_oos=(
                    ("write a folk song about dam builders", "SOCIAL_OR_OPINION"),
                    (
                        "notify downstream marinas before opening gate two",
                        "EXTERNAL_ACTION",
                    ),
                    ("explain salmon migration genetics", "UNSUPPORTED_DOMAIN"),
                ),
                corrupt_tables=("fishing_permits", "river_boats"),
            ),
        )
    raise ValueError(
        f"v2_unseen_domains requires 'validation', 'heldout', or 'final'; got {split!r}"
    )


# --- Multi-Hop CALC & HALT_RESIDUAL Builders --------------------------------


def build_multi_hop_calc(
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
) -> tuple[str, IrProgram, str, tuple[str, ...]]:
    """Build 2-hop, 3-hop, or 4-hop chained CALC programs with disjoint split phrasing."""
    from klab.corpus.logic_compiler import _enrich_ingress_prompt, sample_split_keys

    tbl = domain.table
    topo = branch_idx % 4
    tpl_idx = branch_idx // 4

    if topo == 0:
        # 2-hop relative headroom: r1 = b - a; r2 = r1 / b
        (key,) = sample_split_keys(domain, split, rng, k=1)
        tpls = _MH_REL_HEADROOM_TEMPLATES[split]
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
                Calc(
                    RegRef("r2"),
                    "RATIO",
                    RegRef("r1"),
                    RegRef("r0", domain.metric_b),
                ),
                Emit((RegRef("r2"),)),
            )
        )
        return (
            _enrich_ingress_prompt(base, rng, split=split),
            prog,
            "multihop:2hop_rel_headroom",
            (key,),
        )

    if topo == 1:
        # 2-hop affine transform: r1 = a * k; r2 = r1 + c
        (key,) = sample_split_keys(domain, split, rng, k=1)
        k_val = round(rng.uniform(1.15, 4.85), 2)
        c_val = round(rng.uniform(2.5, 25.0), 2)
        tpls = _MH_AFFINE_TEMPLATES[split]
        base = tpls[tpl_idx % len(tpls)].format(
            tbl=tbl.name,
            a=domain.metric_a,
            noun=domain.entity_noun,
            key=key,
            k=k_val,
            c=c_val,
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
                    "MUL",
                    RegRef("r0", domain.metric_a),
                    BoundLiteral(k_val),
                ),
                Calc(RegRef("r2"), "ADD", RegRef("r1"), BoundLiteral(c_val)),
                Emit((RegRef("r2"),)),
            )
        )
        return (
            _enrich_ingress_prompt(base, rng, split=split),
            prog,
            "multihop:2hop_affine",
            (key,),
        )

    if topo == 2:
        # 3-hop two-row normalized contrast: (A - B) / (A + B)
        ka, kb = sample_split_keys(domain, split, rng, k=2)
        tpls = _MH_CONTRAST_TEMPLATES[split]
        base = tpls[tpl_idx % len(tpls)].format(
            tbl=tbl.name,
            a=domain.metric_a,
            noun=domain.entity_noun,
            ka=ka,
            kb=kb,
        )
        prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(ka),
                    (domain.metric_a,),
                ),
                Lookup(
                    RegRef("r1"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(kb),
                    (domain.metric_a,),
                ),
                Calc(
                    RegRef("r2"),
                    "SUB",
                    RegRef("r0", domain.metric_a),
                    RegRef("r1", domain.metric_a),
                ),
                Calc(
                    RegRef("r3"),
                    "ADD",
                    RegRef("r0", domain.metric_a),
                    RegRef("r1", domain.metric_a),
                ),
                Calc(RegRef("r4"), "DIV", RegRef("r2"), RegRef("r3")),
                Emit((RegRef("r4"),)),
            )
        )
        return (
            _enrich_ingress_prompt(base, rng, split=split),
            prog,
            "multihop:3hop_contrast",
            (ka, kb),
        )

    # topo == 3: 4-hop affine headroom score: ((b - a) / b) * k + c
    (key,) = sample_split_keys(domain, split, rng, k=1)
    k_val = round(rng.uniform(10.0, 100.0), 1)
    c_val = round(rng.uniform(1.5, 15.0), 2)
    tpls = _MH_FOUR_HOP_TEMPLATES[split]
    base = tpls[tpl_idx % len(tpls)].format(
        tbl=tbl.name,
        a=domain.metric_a,
        b=domain.metric_b,
        noun=domain.entity_noun,
        key=key,
        k=k_val,
        c=c_val,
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
            Calc(RegRef("r2"), "DIV", RegRef("r1"), RegRef("r0", domain.metric_b)),
            Calc(RegRef("r3"), "MUL", RegRef("r2"), BoundLiteral(k_val)),
            Calc(RegRef("r4"), "ADD", RegRef("r3"), BoundLiteral(c_val)),
            Emit((RegRef("r4"),)),
        )
    )
    return (
        _enrich_ingress_prompt(base, rng, split=split),
        prog,
        "multihop:4hop_affine_headroom",
        (key,),
    )


def build_halt_residual(
    domain: DomainSpec,
    branch_idx: int,
    rng: random.Random,
    *,
    split: str = "train",
) -> tuple[str, IrProgram, str, tuple[str, ...]]:
    """Build a valid domain query augmented with an unmapped residual constraint span."""
    from klab.corpus.logic_compiler import (
        _alpha_tag,
        _build_complete_compute,
        _enrich_ingress_prompt,
    )

    if split == "train":
        family, span = sample_train_residual_span(rng)
        sub_idx = branch_idx // 8
    else:
        spans = residual_spans_for_split(split)
        family, span = spans[branch_idx % len(spans)]
        sub_idx = branch_idx // max(1, len(spans))
    # Start from a grounded un-enriched single-hop base query and attach the
    # verbatim unmapped constraint span before enriching once.
    base_prompt, _, _, active_keys = _build_complete_compute(
        domain,
        branch_idx + 17,
        sub_idx,
        rng,
        split=split,
        enrich=False,
        minimal_lookup_fields=True,
    )
    connector = rng.choice((", ", " "))
    combined = f"{base_prompt}{connector}{span}"
    if split == "validation":
        combined = f"[val-{_alpha_tag(branch_idx + 5000)}] {combined}"
    elif split == "final":
        combined = f"[fin-{_alpha_tag(branch_idx + 5000)}] {combined}"
    enriched = _enrich_ingress_prompt(combined, rng, split=split)
    if span not in enriched:
        raise RuntimeError(f"residual span {span!r} was altered by enrichment")
    prog = IrProgram(ops=(HaltResidual(span=span),))
    return enriched, prog, f"residual:{family}", active_keys


def waymark_negative_for_v2_regime(
    sk: CompiledSkeleton,
    domain: DomainSpec,
    rng: random.Random,
    *,
    split: str,
    waymark_gate_bits: Literal[3, 4],
) -> tuple[IrProgram, bool, bool, bool, bool]:
    """Return ``(bad_prog, provenance_ok, sufficiency_ok, scope_ok, op_entailment_ok)``."""
    from klab.corpus.logic_compiler import (
        _mutate_program_provenance,
        extract_prompt_entity_keys,
        sample_split_keys,
    )

    tbl = domain.table
    if sk.regime == "multi_hop_calc":
        roll = rng.random()
        if waymark_gate_bits == 4 and roll < 0.55:
            # Swap one CALC func in the multi-hop chain -> O = (1, 1, 1, 0).
            calc_idxs = [
                i for i, op in enumerate(sk.program.ops) if isinstance(op, Calc)
            ]
            target_i = rng.choice(calc_idxs)
            old_op = sk.program.ops[target_i]
            assert isinstance(old_op, Calc)
            alt_map = {
                "SUB": "ADD",
                "ADD": "SUB",
                "MUL": "DIV",
                "DIV": "MUL",
                "RATIO": "SUB",
                "CMP": "SUB",
            }
            new_ops = list(sk.program.ops)
            new_ops[target_i] = Calc(
                dst=old_op.dst,
                func=alt_map.get(old_op.func, "ADD"),  # type: ignore[arg-type]
                lhs=old_op.lhs,
                rhs=old_op.rhs,
            )
            return IrProgram(ops=tuple(new_ops)), True, True, True, False
        if roll < 0.85:
            # Fabricated key/literal -> D (3-bit) / H (4-bit).
            bad_prog = _mutate_program_provenance(sk, domain, rng, split=split)
            return bad_prog, False, True, True, True
        # False HALT_RESIDUAL using a real prompt word (provenance_ok=True, scope_ok=False).
        snippet = sk.prompt.split()[-1].strip(".,?!") or tbl.name
        if snippet not in sk.prompt:
            snippet = sk.prompt[:8]
        return IrProgram(ops=(HaltResidual(span=snippet),)), True, True, False, False

    # sk.regime == "halt_residual"
    roll = rng.random()
    mentioned_keys = extract_prompt_entity_keys(domain, sk.prompt)
    if roll < 0.50 and mentioned_keys:
        # Silent constraint-drop: executes valid LOOKUP+CALC ignoring residual -> F / K.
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
                    "SUB",
                    RegRef("r0", domain.metric_b),
                    RegRef("r0", domain.metric_a),
                ),
                Emit((RegRef("r1"),)),
            )
        )
        return bad_prog, True, False, True, False
    if roll < 0.78:
        # Fabricated summary span not verbatim in prompt -> G = (0, 1, 1, 0).
        bad_prog = IrProgram(ops=(HaltResidual(span="unmapped constraint summary"),))
        return bad_prog, False, True, True, False
    # Wrong abstention class: emits OUT_OF_SCOPE instead of HALT_RESIDUAL -> G / M.
    if not mentioned_keys:
        (guessed_key,) = sample_split_keys(domain, split, rng, k=1)
        bad_prog = IrProgram(
            ops=(
                Lookup(
                    RegRef("r0"),
                    tbl.name,
                    tbl.key_col,
                    BoundLiteral(guessed_key),
                    (domain.metric_a,),
                ),
                Emit((RegRef("r0", domain.metric_a),)),
            )
        )
        return bad_prog, False, False, True, False
    return (
        IrProgram(ops=(OutOfScope(unknown_concept="UNSUPPORTED_DOMAIN"),)),
        True,
        True,
        False,
        False,
    )
