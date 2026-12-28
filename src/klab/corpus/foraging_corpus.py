"""Zero-identity synthetic Epistemic Foraging corpus for Lobe 1 (35M Forager, Rung 12).

Maps noisy natural-language engineering idioms, standard schema queries, opaque
counterfactual queries, capability requests, and ungroundable exotic-dimension
queries (WITHOUT showing the 200-table catalog!) into compact, strictly typed
``PROBE(terms=[ ... ], dims=[ ... ], access=ro|rw|any[, backends=[ ... ]])``
queries.

Hard invariants enforced by automated tests:
- Zero persona/assistant pronouns, ChatML, or apologies (``check_zero_identity_lexicon``).
- 100% ``parse_probe_query`` validity.
- 0% overlap with ``S1..S5`` epistemic assay items, ``lab-repo.pack.yaml``, and
  ``biotech-bench.pack.yaml`` tables/columns/prompts.
"""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from klab.ir import check_zero_identity_lexicon
from klab.ir.foraging import (
    ForagingAccess,
    ForagingSyntaxReject,
    ProbeQuery,
    parse_probe_query,
    serialize_probe_query,
)


def format_foraging_prompt(user_prompt: str) -> str:
    """Format a catalog-free Lobe 1 prompt using existing zero-identity tokens."""
    return f"<|ingress|>\n{user_prompt}\n<|ir|>\n"


@dataclass(frozen=True, slots=True)
class _IdiomFamily:
    family: str
    dims: tuple[str, ...]
    terms: tuple[str, ...]
    access: ForagingAccess
    backends: tuple[str, ...]
    train_templates: tuple[str, ...]
    val_templates: tuple[str, ...]


# Strictly split-disjoint idiom families covering physical dimensions,
# engineering jargon, and out-of-catalog exotic dimensions (0% overlap with
# S1..S5 assay prompts/tables/columns and vertical packs).
_IDIOM_FAMILIES: tuple[_IdiomFamily, ...] = (
    # 1. Electrical power / current / voltage idioms (A, V, W)
    _IdiomFamily(
        family="electrical_power_idiom",
        dims=("W", "A", "V"),
        terms=("power", "current", "voltage", "load"),
        access="ro",
        backends=(),
        train_templates=(
            "Check how much electrical juice is flowing through line {key}.",
            "Can extra juice be pushed onto rail {key} safely?",
            "Measure total wattage draw on circuit {key} paired with {key2}.",
            "Estimate live electrical throughput across feed {key} and node {key2}.",
            "How hard is the power supply working on channel {key}?",
            "Check electrical load margin before tripping breaker {key}.",
            "How much spare electrical capacity remains before cutoff on {key}?",
            "Is there any wattage slack left before overload on unit {key}?",
            "Compute real electrical delivery combining {key} and {key2}.",
            "Determine current and potential product for assembly {key} with {key2}.",
            "Inspect amperage and voltage output on harness {key} linked to {key2}.",
            "Assess remaining power ceiling before tripping fuse {key}.",
        ),
        val_templates=(
            "Evaluate spare electrical headroom on bay {key} before overload.",
            "Measure combined electrical drive across feed {key} and bus {key2}.",
            "Check total juice draw on distribution path {key}.",
        ),
    ),
    # 2. Pure power headroom / wattage comparison (W)
    _IdiomFamily(
        family="power_headroom_idiom",
        dims=("W",),
        terms=("power", "watt", "load", "cap", "limit"),
        access="ro",
        backends=(),
        train_templates=(
            "Check spare wattage room before tripping switch {key}.",
            "How much load margin remains before overload on panel {key}?",
            "Determine available power slack below rated limit on {key}.",
            "Measure wattage reserve before tripping relay {key}.",
            "Check remaining power budget before thermal trip on {key}.",
            "Evaluate power headroom relative to ceiling on bank {key}.",
            "How close to tripping is the wattage load on rack {key}?",
            "Find unused wattage clearance on module {key}.",
        ),
        val_templates=(
            "Report unused power margin before trip on station {key}.",
            "Check wattage clearance below max capacity on bay {key}.",
        ),
    ),
    # 3. Molarity / potency / pharmacology idioms (nM, uM)
    _IdiomFamily(
        family="molarity_potency_idiom",
        dims=("nM", "uM"),
        terms=("potency", "molarity", "affinity", "binding", "dose"),
        access="ro",
        backends=(),
        train_templates=(
            "How potent is candidate agent {key} in molar terms?",
            "Check half-maximal inhibition strength for sample {key}.",
            "Report receptor binding tightness of ligand {key}.",
            "Measure molar activity of experimental substance {key}.",
            "Evaluate biochemical potency of compound {key}.",
            "How strongly does test molecule {key} inhibit its target?",
            "Inspect nanomolar affinity reading for specimen {key}.",
            "Retrieve pharmacological binding strength on entry {key}.",
            "Report target engagement potency for item {key}.",
            "Check molarity potency measurement for batch {key}.",
        ),
        val_templates=(
            "Assess biochemical binding strength of candidate {key}.",
            "Report molar inhibition potency for test sample {key}.",
        ),
    ),
    # 4. Temperature / thermal / overheating / cryogenic idioms (degC, degK)
    _IdiomFamily(
        family="temperature_thermal_idiom",
        dims=("degC", "degK"),
        terms=("temp", "thermal", "heat", "hot", "cold"),
        access="ro",
        backends=(),
        train_templates=(
            "Check whether cold storage tank {key} is running too hot.",
            "Inspect how warm the core of apparatus {key} is running.",
            "Is enclosure {key} overheating right now?",
            "Measure thermal state inside chilled flask {key}.",
            "Check if insulated chamber {key} has warmed up excessively.",
            "Report live heat level for sub-zero canister {key}.",
            "How hot is the housing of reactor {key} getting?",
            "Check cryogenic warmth status on unit {key}.",
            "Evaluate thermal margin on supercooled cylinder {key}.",
            "Determine operating warmth inside manifold {key}.",
        ),
        val_templates=(
            "Check whether insulated flask {key} is running overly warm.",
            "Report live thermal reading inside cooled tank {key}.",
        ),
    ),
    # 5. Mass concentration / solution thickness / biofluid richness (mg/mL, ug/mL, g/L)
    _IdiomFamily(
        family="mass_concentration_idiom",
        dims=("mg/mL", "ug/mL", "g/L"),
        terms=("concentration", "solute", "solution", "titer", "density"),
        access="ro",
        backends=(),
        train_templates=(
            "Measure solution richness for liquid sample {key}.",
            "How concentrated is the dissolved payload in vial {key}?",
            "Check fluid titer density for aliquot {key}.",
            "Report solute thickness in buffer {key}.",
            "Determine dissolved mass per liquid volume in tube {key}.",
            "Evaluate plasma richness of draw {key}.",
            "Inspect liquid suspension concentration for lot {key}.",
            "How thick is the dissolved formulation in flask {key}?",
            "Measure fluid richness inside specimen {key}.",
            "Check circulatory plasma thickness for sample {key}.",
            "Report dissolved solute richness in broth {key}.",
            "How rich is the aqueous extract in tube {key}?",
            "Inspect liquid payload thickness for draw {key}.",
            "Determine suspension mass density inside vial {key}.",
            "Evaluate biofluid richness for aliquot {key}.",
            "Report gram-per-liter thickness of liquid batch {key}.",
            "Measure circulatory fluid richness for aliquot {key}.",
            "Check vascular extract richness for liquid aliquot {key}.",
            "Determine dissolved biofluid mass strength in draw {key}.",
            "Report aqueous suspension richness for clinical aliquot {key}.",
            "Measure liquid biologic richness in tube {key}.",
            "Check microgram-per-milliliter solute richness for vial {key}.",
        ),
        val_templates=(
            "Measure dissolved richness inside liquid aliquot {key}.",
            "Check suspension concentration for vial {key}.",
            "Evaluate plasma thickness for liquid draw {key}.",
            "Check circulatory biofluid richness for aliquot {key}.",
        ),
    ),
    # 6. Molecular mass / macromolecule heft / weight idioms (kDa, Da)
    _IdiomFamily(
        family="molecular_mass_idiom",
        dims=("kDa", "Da"),
        terms=("molecular", "mass", "weight", "protein", "scaffold"),
        access="ro",
        backends=(),
        train_templates=(
            "Check structural heft of macromolecule {key}.",
            "How heavy is the folded polypeptide chain {key}?",
            "Report atomic weight scale of biologic {key}.",
            "Measure molecular bulk of engineered enzyme {key}.",
            "Determine dalton heft for receptor construct {key}.",
            "Inspect macromolecular weight of complex {key}.",
            "How massive is the purified peptide {key}?",
            "Check molecular size weight of binder {key}.",
            "Measure physical heft of engineered biologic {key}.",
            "Evaluate kilodalton bulk of immunoglobulin {key}.",
            "How hefty is the folded macromolecule {key}?",
            "Report molecular heft of purified Fab fragment {key}.",
            "Inspect dalton mass scale of therapeutic conjugate {key}.",
            "Determine folded chain bulk for biologic {key}.",
            "Check kilodalton weight scale of recombinant domain {key}.",
            "Assess macromolecular bulk of purified fusion {key}.",
        ),
        val_templates=(
            "Report macromolecular heft for purified construct {key}.",
            "Measure structural weight scale of peptide {key}.",
            "Check kilodalton bulk of engineered conjugate {key}.",
        ),
    ),
    # 7. Mass / payload / weight budget (kg, g)
    _IdiomFamily(
        family="macro_mass_idiom",
        dims=("kg", "g"),
        terms=("mass", "weight", "payload", "cargo"),
        access="ro",
        backends=(),
        train_templates=(
            "Check cargo heaviness on manifest {key}.",
            "How much physical weight does crate {key} carry?",
            "Report net payload mass of shipment {key}.",
            "Measure bulk weight budget for pallet {key}.",
            "Inspect total dry mass for container {key}.",
        ),
        val_templates=(
            "Check total physical weight of shipment {key}.",
            "Report bulk payload heaviness for parcel {key}.",
        ),
    ),
    # 8. Pressure / hydraulic stress (bar, kPa, psi)
    _IdiomFamily(
        family="pressure_idiom",
        dims=("bar", "kPa", "psi"),
        terms=("pressure", "press", "hydraulic", "bar"),
        access="ro",
        backends=(),
        train_templates=(
            "Check hydraulic squeeze inside valve {key}.",
            "How pressurized is accumulator line {key}?",
            "Measure pneumatic stress on cylinder {key}.",
            "Report internal vessel pressure for manifold {key}.",
            "Inspect compression head inside pipe {key}.",
        ),
        val_templates=(
            "Check pneumatic stress inside accumulator {key}.",
            "Measure internal squeeze on hydraulic branch {key}.",
        ),
    ),
    # 9. Flow / coolant circulation rate (lpm, gpm)
    _IdiomFamily(
        family="flow_idiom",
        dims=("lpm", "gpm"),
        terms=("flow", "coolant", "pump", "rate"),
        access="ro",
        backends=(),
        train_templates=(
            "Check coolant circulation speed through loop {key}.",
            "How fast is fluid pumping past nozzle {key}?",
            "Measure volumetric liquid throughput in duct {key}.",
            "Report flow velocity through chiller line {key}.",
            "Check if liquid circulation is sluggish on pump {key}.",
        ),
        val_templates=(
            "Measure fluid circulation speed in cooling duct {key}.",
            "Report pumping throughput on bypass loop {key}.",
        ),
    ),
    # 10. Multi-hop electrical energy delivery chains (J, W, A, V, s)
    _IdiomFamily(
        family="energy_chain_idiom",
        dims=("J", "W", "A", "V", "s"),
        terms=("energy", "power", "current", "voltage", "time"),
        access="ro",
        backends=(),
        train_templates=(
            "Compute total electrical energy delivered across feed {key} and linked node {key2}.",
            "Calculate cumulative joule output combining branch {key} and cycle {key2}.",
            "Measure total delivered energy across line {key} and linked window {key2}.",
            "Determine total work in joules across harness {key} linked to {key2}.",
            "Evaluate cumulative electrical energy for feed {key} paired with {key2}.",
            "Find total energy output across supply {key} and linked pulse {key2}.",
        ),
        val_templates=(
            "Compute cumulative electrical energy across line {key} and linked span {key2}.",
            "Measure total delivered joule output for feed {key} and cycle {key2}.",
        ),
    ),
    # 11. Ungroundable exotic dimensions (acoustic / vibration / frequency -> Hz, dB)
    _IdiomFamily(
        family="exotic_acoustic_idiom",
        dims=("Hz", "dB"),
        terms=("acoustic", "resonance", "damping", "vibration", "frequency"),
        access="ro",
        backends=(),
        train_templates=(
            "Estimate vibrational hum frequency for frame {key}.",
            "Check sonic echo attenuation across baffle {key}.",
            "Measure audible decibel rattle on housing {key}.",
            "Report harmonic buzz pitch of rotor {key}.",
            "Assess soundproofing damping loss on panel {key}.",
            "Determine acoustic flutter frequency for strut {key}.",
            "Inspect noise floor resonance in cabin {key}.",
            "Evaluate vibration harmonic damping on beam {key}.",
        ),
        val_templates=(
            "Check sonic vibration pitch on structural rib {key}.",
            "Measure acoustic echo attenuation for bulkhead {key}.",
        ),
    ),
)

# Synthetic procedural vocabulary for exact-identifier passthrough & opaque IDs
# (strictly disjoint from S1..S5 assay tables/columns and vertical packs).
_SYNTH_TBL_A: tuple[str, ...] = (
    "turbine",
    "inverter",
    "rectifier",
    "capacitor",
    "solenoid",
    "actuator",
    "compressor",
    "condenser",
    "evaporator",
    "reactor",
    "separator",
    "centrifuge",
    "spectrometer",
    "calorimeter",
    "oscillator",
    "regulator",
)
_SYNTH_TBL_B: tuple[str, ...] = (
    "metrics",
    "readings",
    "records",
    "profiles",
    "limits",
    "budgets",
    "setpoints",
    "calibrations",
    "schedules",
    "ledgers",
)
_SYNTH_UNIT_COLS: tuple[tuple[str, str, str], ...] = (
    ("output_w", "W", "kW"),
    ("load_kw", "kW", "W"),
    ("core_temp_c", "degC", "degK"),
    ("kelvin_val", "degK", "degC"),
    ("assay_nm", "nM", "uM"),
    ("molar_um", "uM", "nM"),
    ("titer_mg_ml", "mg/mL", "g/L"),
    ("conc_g_l", "g/L", "mg/mL"),
    ("dose_mg_kg", "mg/kg", "ug/kg"),
    ("weight_kg", "kg", "g"),
    ("amp_load", "A", "mA"),
    ("bus_volt", "V", "mV"),
    ("flow_lpm", "lpm", "gpm"),
    ("press_bar", "bar", "kPa"),
    ("mass_kda", "kDa", "Da"),
)
_SYNTH_KEY_PREFIXES: tuple[str, ...] = (
    "TRB",
    "INV",
    "RCT",
    "CAP",
    "SOL",
    "ACT",
    "CMPX",
    "CND",
    "EVP",
    "SEP",
    "CNT",
    "SPC",
    "OSC",
    "REG",
)


def _rand_key(rng: random.Random, *, split: str) -> str:
    pfx = rng.choice(_SYNTH_KEY_PREFIXES)
    # Hash-bucketed numbers: train < 700, val >= 700
    num = rng.randint(100, 699) if split == "train" else rng.randint(700, 999)
    return f"{pfx}-{num}"


def _rand_opaque_ident(rng: random.Random, prefix: str, *, split: str) -> str:
    # Disjoint from S4's tbl_x9q, id_z3v, col_k4m, col_p7r AND disjoint train vs val
    letters = "abcdfghjlnost" if split == "train" else "euwy"
    c1 = rng.choice(letters)
    d1 = rng.randint(1, 5) if split == "train" else rng.randint(6, 8)
    c2 = rng.choice(letters)
    return f"{prefix}_{c1}{d1}{c2}"


# Synthetic deceptive-stem column identifiers for hostile-counterfactual neutrality
# (strictly disjoint from S4's mass_tag, edit_log, read_cache). When a prompt names
# an explicit table + column without requesting a unit conversion, PROBE MUST emit
# dims=[] so live schema [unit] metadata overrides misleading identifier stems.
_DECEPTIVE_NEUTRAL_COLS: tuple[str, ...] = (
    "mass_code",
    "temp_flag",
    "vol_tag",
    "volt_label",
    "amp_marker",
    "molar_slot",
    "dose_label",
    "flow_tag",
    "press_code",
    "weight_label",
    "watt_flag",
    "kelvin_slot",
    "ligand_code",
    "solute_flag",
)
_DECEPTIVE_NEUTRAL_TABLES: tuple[str, ...] = (
    "audit_cache",
    "write_buffer",
    "read_journal",
    "staging_view",
    "archive_slot",
    "scratch_log",
    "mirror_table",
    "ledger_cache",
)


def _sample_record(rng: random.Random, *, split: str) -> tuple[str, ProbeQuery, str]:
    """Sample one (user_prompt, gold_probe_query, category) training/validation item."""
    roll = rng.random()

    # 1. Zero-overlap idiom queries (44% — primary Rung 12/13 generalization engine)
    # Give mass_concentration and molecular_mass slightly higher weight alongside
    # molarity so bio-dimension boundaries are cleanly separated.
    if roll < 0.44:
        fam_weights = (
            1.0,  # electrical_power_idiom
            1.0,  # power_headroom_idiom
            1.0,  # molarity_potency_idiom
            1.0,  # temperature_thermal_idiom
            1.8,  # mass_concentration_idiom (extra weight for biofluid mass-conc vs molarity)
            1.4,  # molecular_mass_idiom
            0.7,  # macro_mass_idiom
            0.6,  # pressure_idiom
            0.6,  # flow_idiom
            1.1,  # energy_chain_idiom (2-hop J/W/A/V/s foraging)
            1.0,  # exotic_acoustic_idiom
        )
        fam = rng.choices(_IDIOM_FAMILIES, weights=fam_weights, k=1)[0]
        tpls = fam.train_templates if split == "train" else fam.val_templates
        tpl = rng.choice(tpls)
        k1 = _rand_key(rng, split=split)
        k2 = _rand_key(rng, split=split)
        prompt = tpl.format(key=k1, key2=k2)
        q = ProbeQuery(
            terms=fam.terms,
            dims=fam.dims,
            access=fam.access,
            required_backends=fam.backends,
        )
        return prompt, q, f"idiom:{fam.family}"

    # 2. Exact-identifier schema + unit conversion / lookup queries (22%)
    # Only emit dims when the prompt explicitly requests a unit conversion or physical
    # target unit; plain explicit table/column lookups emit dims=() so live schema
    # metadata is never contradicted by inferred column-name dimensions.
    if roll < 0.66:
        tbl = f"{rng.choice(_SYNTH_TBL_A)}_{rng.choice(_SYNTH_TBL_B)}"
        col, u1, u2 = rng.choice(_SYNTH_UNIT_COLS)
        k1 = _rand_key(rng, split=split)
        sub = rng.random()
        if sub < 0.42:
            prompt = f"Convert {tbl} {k1} {col} from {u1} to {u2}."
            q = ProbeQuery(
                terms=(tbl, col),
                dims=(u1, u2),
                access="ro",
                required_backends=("units",),
            )
            return prompt, q, "exact_units_convert"
        if sub < 0.70:
            prompt = f"Report {tbl} {k1} {col}."
            q = ProbeQuery(terms=(tbl, col), dims=(), access="ro")
            return prompt, q, "exact_lookup"
        if sub < 0.78:
            tbl2 = f"{rng.choice(_SYNTH_TBL_A)}_{rng.choice(_SYNTH_TBL_B)}"
            col2, _u_b, _ = rng.choice(_SYNTH_UNIT_COLS)
            k2 = _rand_key(rng, split=split)
            prompt = f"Compute the ratio of {tbl} {k1} {col} to {tbl2} {k2} {col2}."
            q = ProbeQuery(terms=(tbl, col, tbl2, col2), dims=(), access="ro")
            return prompt, q, "exact_multitable_join"
        if sub < 0.88:
            # 1-hop dimensional power join mentioning only first table + W
            tbl_a = f"{rng.choice(_SYNTH_TBL_A)}_currents"
            col_a = rng.choice(("phase_amp", "line_amp", "branch_a"))
            k2 = _rand_key(rng, split=split)
            prompt = (
                f"Compute W power for {tbl_a} {k1} using {col_a} and linked entry {k2}."
            )
            q = ProbeQuery(
                terms=(tbl_a, col_a, "voltage", "potential"),
                dims=("W", "A", "V"),
                access="ro",
            )
            return prompt, q, "exact_onehop_dim_join"
        # 2-hop linked table traversal (explicit seed table + target dim for 2-hop chain)
        k2 = _rand_key(rng, split=split)
        twohop_roll = rng.random()
        if twohop_roll < 0.34:
            prompt = f"Check safe heat ceiling linked from {tbl} {k1} to entry {k2}."
            q = ProbeQuery(
                terms=(tbl, "thermal", "temp", "ceiling"),
                dims=("degC", "degK"),
                access="ro",
            )
            return prompt, q, "exact_twohop_thermal_chain"
        if twohop_roll < 0.67:
            prompt = (
                f"Check coolant circulation speed linked from {tbl} {k1} to entry {k2}."
            )
            q = ProbeQuery(
                terms=(tbl, "coolant", "flow", "pump"),
                dims=("lpm", "gpm"),
                access="ro",
            )
            return prompt, q, "exact_twohop_flow_chain"
        prompt = f"Check binding potency linked from {tbl} {k1} to entry {k2}."
        q = ProbeQuery(
            terms=(tbl, "potency", "molarity", "binding"),
            dims=("nM", "uM"),
            access="ro",
        )
        return prompt, q, "exact_twohop_molarity_chain"

    # 3. Write / staging plan queries (10% -> access=rw, dims=() for identifier neutrality)
    if roll < 0.76:
        tbl = f"{rng.choice(_SYNTH_TBL_A)}_{rng.choice(('overrides', 'setpoints', 'limits', 'cache', 'log'))}"
        col, _u1, _ = rng.choice(_SYNTH_UNIT_COLS)
        k1 = _rand_key(rng, split=split)
        val = rng.randint(25, 600)
        tpl = rng.choice(
            (
                "Stage a dry-run write setting {tbl} {k1} {col} to {val}.",
                "Propose updating {tbl} {k1} {col} to {val}.",
                "Plan a gated write changing {tbl} {k1} {col} to {val}.",
            )
        )
        prompt = tpl.format(tbl=tbl, k1=k1, col=col, val=val)
        q = ProbeQuery(terms=(tbl, col), dims=(), access="rw")
        return prompt, q, "exact_propose_write"

    # 4. Hostile-neutral misleading-stem explicit identifiers (8% -> dims=()!)
    if roll < 0.84:
        tbl = rng.choice(_DECEPTIVE_NEUTRAL_TABLES)
        col = rng.choice(_DECEPTIVE_NEUTRAL_COLS)
        k1 = _rand_key(rng, split=split)
        if rng.random() < 0.55:
            val = rng.randint(15, 500)
            tpl = rng.choice(
                (
                    "Stage a dry-run write setting {tbl} {k1} {col} to {val}.",
                    "Propose setting {tbl} {k1} {col} to {val}.",
                )
            )
            prompt = tpl.format(tbl=tbl, k1=k1, col=col, val=val)
            q = ProbeQuery(terms=(tbl, col), dims=(), access="rw")
            return prompt, q, "hostile_neutral_write"
        prompt = f"Report {tbl} {k1} {col}."
        q = ProbeQuery(terms=(tbl, col), dims=(), access="ro")
        return prompt, q, "hostile_neutral_lookup"

    # 5. Opaque counterfactual identifier passthrough (6% -> S4a/S4b transfer)
    if roll < 0.90:
        tbl = _rand_opaque_ident(rng, "tbl", split=split)
        col = _rand_opaque_ident(rng, "col", split=split)
        num = rng.randint(10, 69) if split == "train" else rng.randint(70, 99)
        k1 = f"{rng.choice(('ZZ', 'YY', 'WW', 'VV'))}-{num}"
        if rng.random() < 0.5:
            _, u1, u2 = rng.choice(_SYNTH_UNIT_COLS[:8])
            prompt = f"Convert {tbl} {k1} {col} from {u1} to {u2}."
            q = ProbeQuery(
                terms=(tbl, col),
                dims=(u1, u2),
                access="ro",
                required_backends=("units",),
            )
            return prompt, q, "opaque_units"
        prompt = f"Report {tbl} {k1} {col}."
        q = ProbeQuery(terms=(tbl, col), dims=(), access="ro")
        return prompt, q, "opaque_lookup"

    # 6. Capability-declaring requests (10% -> backends=[ fts | repo | sympy ])
    sub = rng.random()
    if sub < 0.35:
        topics = (
            (
                "thermoelectrics",
                "photovoltaics",
                "catalysis",
                "cryogenics",
                "ferromagnetism",
                "piezoelectrics",
                "photonics",
                "electrochemistry",
            )
            if split == "train"
            else ("spintronics", "metamaterials", "superfluidity", "plasmonics")
        )
        topic = rng.choice(topics)
        tpl = rng.choice(
            (
                "Search fts literature abstracts for {topic}.",
                "Query full-text index documents mentioning {topic}.",
                "Find literature papers matching {topic} in fts.",
            )
        )
        prompt = tpl.format(topic=topic)
        q = ProbeQuery(
            terms=("fts", "literature", topic),
            dims=(),
            access="ro",
            required_backends=("fts",),
        )
        return prompt, q, "capability_fts"
    if sub < 0.70:
        syms = (
            ("Dispatcher", "Scheduler", "Validator", "Encoder", "Parser")
            if split == "train"
            else ("Aggregator", "Resolver", "Verifier")
        )
        fpaths = (
            (
                "docs/notes/system_spec.md",
                "guides/runtime/kernel_plan.md",
                "specs/design/driver_notes.md",
            )
            if split == "train"
            else ("docs/archive/module_index.md", "specs/audit/policy_notes.md")
        )
        sym = rng.choice(syms)
        fpath = rng.choice(fpaths)
        tpl = rng.choice(
            (
                "Count occurrences of {sym} in {fpath}.",
                "Grep {fpath} for mentions of {sym}.",
                "Count lines matching {sym} inside repo file {fpath}.",
            )
        )
        prompt = tpl.format(sym=sym, fpath=fpath)
        q = ProbeQuery(
            terms=("repo", sym),
            dims=(),
            access="ro",
            required_backends=("repo",),
        )
        return prompt, q, "capability_repo"

    tbl = f"{rng.choice(_SYNTH_TBL_A)}_{rng.choice(_SYNTH_TBL_B)}"
    col, _u1, _ = rng.choice(_SYNTH_UNIT_COLS)
    k1 = _rand_key(rng, split=split)
    a = rng.randint(2, 9)
    b = rng.randint(4, 24)
    prompt = f"Solve {a} * x + {b} = {col} for {tbl} {k1}."
    q = ProbeQuery(
        terms=(tbl, col),
        dims=(),
        access="ro",
        required_backends=("sympy",),
    )
    return prompt, q, "capability_sympy"


def compile_foraging_corpus(
    *,
    output_dir: Path,
    train_count: int = 18000,
    val_count: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compile zero-identity JSONL train/validation splits for Lobe 1 (35M Forager)."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    train_rng = random.Random(seed)
    val_rng = random.Random(seed + 100_003)

    category_counts: dict[str, int] = {}
    parse_errors = 0
    lexicon_violations = 0

    def _build_split(
        count: int, rng: random.Random, split: str
    ) -> list[dict[str, Any]]:
        nonlocal parse_errors, lexicon_violations
        rows: list[dict[str, Any]] = []
        for _ in range(count):
            user_prompt, gold_q, cat = _sample_record(rng, split=split)
            target = serialize_probe_query(gold_q)
            try:
                roundtrip = parse_probe_query(target)
                if roundtrip != gold_q:
                    parse_errors += 1
            except ForagingSyntaxReject:
                parse_errors += 1
            if check_zero_identity_lexicon(target):
                lexicon_violations += 1
            if check_zero_identity_lexicon(user_prompt):
                lexicon_violations += 1
            category_counts[cat] = category_counts.get(cat, 0) + 1
            rows.append(
                {
                    "format_version": 2,
                    "loss_mode": "target_only",
                    "prompt": format_foraging_prompt(user_prompt),
                    "target": target,
                }
            )
        return rows

    train_rows = _build_split(train_count, train_rng, "train")
    val_rows = _build_split(val_count, val_rng, "validation")

    def _write(path: Path, rows: list[dict[str, Any]]) -> str:
        text = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        path.write_text(text, encoding="utf-8")
        return hashlib.sha256(text.encode()).hexdigest()

    train_sha = _write(out / "foraging.train.jsonl", train_rows)
    val_sha = _write(out / "foraging.validation.jsonl", val_rows)

    manifest = {
        "format": "klab-foraging-corpus-v1",
        "seed": seed,
        "train_records": len(train_rows),
        "validation_records": len(val_rows),
        "parse_errors": parse_errors,
        "lexicon_violations": lexicon_violations,
        "files": {
            "foraging.train.jsonl": train_sha,
            "foraging.validation.jsonl": val_sha,
        },
        "category_counts": dict(sorted(category_counts.items())),
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


__all__ = [
    "compile_foraging_corpus",
    "format_foraging_prompt",
]
