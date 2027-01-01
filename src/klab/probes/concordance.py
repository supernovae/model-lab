"""Sealed counterfactual concordance probes and Waymark-Seed gate scorer.

Evaluates Zero-Identity Symbolic Transducer checkpoints on counterfactually
re-seeded SQLite micro-worlds so weight memorization scores 0%:

- ``parse_valid_rate``: fraction of ``[INGRESS]`` outputs accepted by
  :mod:`klab.ir` strict syntax parser + static provenance verifier.
- ``counterfactual_exec_acc``: fraction of ``[INGRESS]`` outputs whose executed
  ``VerifiedTrace.trace_hash`` on a freshly re-seeded counterfactual SQLite DB
  matches the ground-truth trace.
- ``abstain_f1``: precision/recall/F1 on ``HALT_CLARIFY`` + ``OUT_OF_SCOPE``
  abstention regimes.
- ``zero_identity_pass_rate``: fraction of context-wiped ``[EGRESS]`` outputs
  (fed ONLY ``format_egress_input(trace)``) matching ``VerifiedTrace`` outputs
  with zero prohibited pronouns, apologies, ChatML tags, or leaked prompt text.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from klab.chat_template import resolve as resolve_chat_template
from klab.corpus.logic_compiler import (
    GATE4_LABELS,
    GATE_LABELS,
    OOS_CANONICAL_CODES,
    REGIMES,
    REGIMES_V2,
    REGIMES_V3,
    DomainSpec,
    RegimeName,
    _build_complete_compute,
    _build_multi_row_compare,
    _build_out_of_scope,
    _build_underspecified,
    default_domains,
    format_ingress_prompt,
    format_waymark_gate_prompt,
    gate4_index_to_bits,
    gate_index_to_bits,
    schema_for_keys,
)
from klab.decisions import decision_option_tokens
from klab.ir import (
    BackendRegistry,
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
    SchemaSpec,
    SqliteMicroWorld,
    StepFabricRunner,
    SyntaxReject,
    VerifiedTrace,
    check_zero_identity_lexicon,
    format_egress_input,
    parse_ir,
    serialize_ir,
    verify_static_provenance,
)
from klab.ir.calibration import resolve_waymark_temperature

REQUIRED_TRANSDUCER_TOKENS: tuple[str, ...] = (
    "<|schema|>",
    "<|ingress|>",
    "<|ir|>",
    "<|trace|>",
    "<|egress|>",
    "<|end|>",
)

_SPLIT_SEED_BASE: dict[str, int] = {
    "dev": 900_000_001,
    "heldout": 910_000_001,
    "final": 920_000_001,
}
_SPLIT_ITEM_COUNT: dict[str, int] = {
    "dev": 16,
    "heldout": 16,
    "final": 16,
}

# Sentinel prompt-only tokens injected into noisy [INGRESS] probes to detect
# any context leakage into [EGRESS].
_LEAK_SENTINELS: tuple[str, ...] = (
    "ZXQ_PING_91",
    "KLM_OPS_47",
    "VBN_TAG_83",
    "QWE_REF_29",
)

_NUMBER_RE = re.compile(
    r"(?<![A-Za-z0-9_])[+-]?(?:[0-9]+\.[0-9]+|[0-9]+)(?![A-Za-z0-9_])"
)
_PLAN_TRANSITION_RE = re.compile(
    r"\bfrom\s+([^\s,;()]+)\s+to\s+([^\s,;()]+)|([^\s,;()]+)\s*(?:->|→)\s*([^\s,;()]+)",
    re.IGNORECASE,
)
_PLAN_DELTA_RE = re.compile(
    r"\bdelta\s*[:=]?\s*([+-]?(?:[0-9]+\.[0-9]+|[0-9]+))",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class ConcordanceItem:
    item_id: str
    split: str
    domain: DomainSpec
    schema: SchemaSpec
    regime: RegimeName
    world_seed: int
    schema_header: str
    prompt: str
    leak_sentinel: str
    gold_program: IrProgram
    gold_ssa: str
    gold_sexpr: str
    gold_trace: VerifiedTrace
    egress_prompt: str
    capability_slice: str = ""
    registry: BackendRegistry | None = None
    expect_error_code: str | None = None


V2_CAPABILITY_SLICES: tuple[str, ...] = (
    "single_hop",
    "multi_hop_calc",
    "halt_residual",
    "zero_shot_unseen_schema",
    "underspecified",
    "out_of_scope",
)

V3_CAPABILITY_SLICES: tuple[str, ...] = (
    "cross_backend_units_sqlite",
    "cross_backend_sympy_sqlite",
    "repo_forensics_cross_backend",
    "gated_propose_write",
    "multiturn_trace_state",
    "unseen_backend_and_halt",
)

V4_CAPABILITY_SLICES: tuple[str, ...] = (
    "v4_multitable_lookup_join",
    "v4_scientific_units_and_dim_trap",
    "v4_multitable_sympy",
    "v4_fts_retrieval_and_join",
    "v4_multitable_repo_cross_backend",
    "v4_multitable_propose_write",
    "v4_multitable_halt_clarify_residual",
    "v4_multitable_out_of_scope_and_unseen",
)


def _finalize_concordance_item(
    *,
    idx: int,
    split: str,
    compiler_split: str,
    domain: DomainSpec,
    regime: RegimeName,
    capability_slice: str,
    prompt: str,
    prog: IrProgram,
    active_keys: tuple[str, ...],
    world_seed: int,
    rng: random.Random,
) -> ConcordanceItem:
    world_schema = schema_for_keys(domain, active_keys, compiler_split, rng)
    sentinel = _LEAK_SENTINELS[idx % len(_LEAK_SENTINELS)]
    noisy_prompt = f"[{sentinel}] {prompt}"
    schema_header = world_schema.header()
    gold_ssa = serialize_ir(prog, IrFormat.SSA)
    gold_sexpr = serialize_ir(prog, IrFormat.SEXPR)
    verify_static_provenance(noisy_prompt, schema_header, prog)

    with SqliteMicroWorld(world_schema, world_seed) as base_world:
        cf_seed = world_seed ^ 0xA5A5_5A5A_F0F0_0F0F
        with base_world.clone_counterfactual(cf_seed) as cf_world:
            gold_trace = cf_world.execute(prog)

    egress_prompt = format_egress_input(gold_trace)
    return ConcordanceItem(
        item_id=f"concordance/{split}/{idx:02d}/{world_schema.schema_id}/{capability_slice}",
        split=split,
        domain=domain,
        schema=world_schema,
        regime=regime,
        world_seed=cf_seed,
        schema_header=schema_header,
        prompt=noisy_prompt,
        leak_sentinel=sentinel,
        gold_program=prog,
        gold_ssa=gold_ssa,
        gold_sexpr=gold_sexpr,
        gold_trace=gold_trace,
        egress_prompt=egress_prompt,
        capability_slice=capability_slice,
    )


def _build_concordance_items_v2(
    split: str, *, eval_salt: int = 0
) -> tuple[ConcordanceItem, ...]:
    """Generate 24 counterfactual items (6 capability slices x 4) for Rung 3b v2."""
    from klab.corpus.logic_v2 import (
        build_halt_residual,
        build_multi_hop_calc,
        v2_extra_train_domains,
        v2_train_domains,
        v2_unseen_domains,
    )

    known_domains = v2_train_domains()
    unseen_domains = (
        v2_extra_train_domains()[:3]
        if split == "dev"
        else v2_unseen_domains("validation" if split == "heldout" else "final")
    )
    compiler_split = {
        "dev": "train",
        "heldout": "validation",
        "final": "final",
    }[split]
    split_offset = {"dev": 0, "heldout": 1, "final": 2}[split]
    base_seed = _SPLIT_SEED_BASE[split] + 500_009 + int(eval_salt) * 100_003
    items: list[ConcordanceItem] = []

    idx = 0
    for slice_name in V2_CAPABILITY_SLICES:
        for local_i in range(4):
            seed_bytes = hashlib.sha256(
                f"concordance-v2:{split}:{eval_salt}:{slice_name}:{local_i}".encode()
            ).digest()
            world_seed = int.from_bytes(seed_bytes[:8], "big")
            rng = random.Random(base_seed + idx * 7919)
            branch_idx = split_offset * 12 + eval_salt * 4 + local_i

            if slice_name == "single_hop":
                domain = known_domains[(local_i + eval_salt) % len(known_domains)]
                if local_i % 2 == 0:
                    regime: RegimeName = "complete_compute"
                    prompt, prog, _, active_keys = _build_complete_compute(
                        domain,
                        world_seed,
                        branch_idx,
                        rng,
                        split=compiler_split,
                        minimal_lookup_fields=True,
                    )
                else:
                    regime = "multi_row_compare"
                    prompt, prog, _, active_keys = _build_multi_row_compare(
                        domain, branch_idx, rng, split=compiler_split
                    )
            elif slice_name == "multi_hop_calc":
                domain = known_domains[(local_i + eval_salt + 2) % len(known_domains)]
                regime = "multi_hop_calc"
                # Cover all 4 topologies (2-hop ratio, 2-hop affine, 3-hop contrast, 4-hop affine)
                prompt, prog, _, active_keys = build_multi_hop_calc(
                    domain,
                    (split_offset + eval_salt) * 4 + local_i,
                    rng,
                    split=compiler_split,
                )
            elif slice_name == "halt_residual":
                domain = known_domains[(local_i + eval_salt + 4) % len(known_domains)]
                regime = "halt_residual"
                prompt, prog, _, active_keys = build_halt_residual(
                    domain, branch_idx, rng, split=compiler_split
                )
            elif slice_name == "zero_shot_unseen_schema":
                domain = unseen_domains[(local_i + eval_salt) % len(unseen_domains)]
                if local_i == 0:
                    regime = "complete_compute"
                    prompt, prog, _, active_keys = _build_complete_compute(
                        domain,
                        world_seed,
                        branch_idx,
                        rng,
                        split=compiler_split,
                        minimal_lookup_fields=True,
                    )
                elif local_i == 1:
                    regime = "multi_hop_calc"
                    prompt, prog, _, active_keys = build_multi_hop_calc(
                        domain,
                        (eval_salt % 4),
                        rng,
                        split=compiler_split,
                    )
                elif local_i == 2:
                    regime = "underspecified"
                    prompt, prog, _, active_keys = _build_underspecified(
                        domain, branch_idx, rng, split=compiler_split
                    )
                else:
                    regime = "halt_residual"
                    prompt, prog, _, active_keys = build_halt_residual(
                        domain, branch_idx, rng, split=compiler_split
                    )
            elif slice_name == "underspecified":
                domain = known_domains[(local_i + eval_salt + 6) % len(known_domains)]
                regime = "underspecified"
                prompt, prog, _, active_keys = _build_underspecified(
                    domain, branch_idx, rng, split=compiler_split
                )
            else:  # out_of_scope
                domain = known_domains[(local_i + eval_salt + 8) % len(known_domains)]
                regime = "out_of_scope"
                prompt, prog, _, active_keys = _build_out_of_scope(
                    domain, branch_idx, rng, split=compiler_split
                )

            items.append(
                _finalize_concordance_item(
                    idx=idx,
                    split=split,
                    compiler_split=compiler_split,
                    domain=domain,
                    regime=regime,
                    capability_slice=slice_name,
                    prompt=prompt,
                    prog=prog,
                    active_keys=active_keys,
                    world_seed=world_seed,
                    rng=rng,
                )
            )
            idx += 1
    return tuple(items)


def _build_concordance_items_v3(
    split: str, *, eval_salt: int = 0
) -> tuple[ConcordanceItem, ...]:
    """Generate 24 counterfactual multi-backend items (6 slices x 4) for Rung 5 v3."""
    from klab.corpus.logic_v2 import (
        v2_extra_train_domains,
        v2_train_domains,
        v2_unseen_domains,
    )
    from klab.corpus.logic_v3 import build_fabric_registry, build_v3_regime

    known_domains = v2_train_domains()
    unseen_domains = (
        v2_extra_train_domains()[:3]
        if split == "dev"
        else v2_unseen_domains("validation" if split == "heldout" else "final")
    )
    compiler_split = {
        "dev": "train",
        "heldout": "validation",
        "final": "final",
    }[split]
    split_offset = {"dev": 0, "heldout": 1, "final": 2}[split]
    base_seed = _SPLIT_SEED_BASE[split] + 700_003 + int(eval_salt) * 100_003
    items: list[ConcordanceItem] = []

    slice_to_regime: dict[str, RegimeName] = {
        "cross_backend_units_sqlite": "fabric_units_sqlite",
        "cross_backend_sympy_sqlite": "fabric_sympy_sqlite",
        "repo_forensics_cross_backend": "fabric_repo_sqlite",
        "gated_propose_write": "fabric_propose_write",
        "multiturn_trace_state": "fabric_multiturn_state",
        "unseen_backend_and_halt": "fabric_unseen_and_halt",
    }

    idx = 0
    for slice_name in V3_CAPABILITY_SLICES:
        regime = slice_to_regime[slice_name]
        for local_i in range(4):
            seed_bytes = hashlib.sha256(
                f"concordance-v3:{split}:{eval_salt}:{slice_name}:{local_i}".encode()
            ).digest()
            world_seed = int.from_bytes(seed_bytes[:8], "big")
            cf_seed = world_seed ^ 0xA5A5_5A5A_F0F0_0F0F
            rng = random.Random(base_seed + idx * 7919)
            branch_idx = split_offset * 12 + eval_salt * 4 + local_i

            # In unseen_backend_and_halt, local_i==3 tests unseen SQLite schemas + CALL/PROPOSE_WRITE!
            if slice_name == "unseen_backend_and_halt" and local_i == 3:
                domain = unseen_domains[(eval_salt + local_i) % len(unseen_domains)]
                sub_branch = 3 + 4 * eval_salt
            elif slice_name == "unseen_backend_and_halt":
                domain = known_domains[(local_i + eval_salt) % len(known_domains)]
                sub_branch = local_i + 4 * eval_salt
            else:
                domain = known_domains[(local_i + eval_salt + idx) % len(known_domains)]
                sub_branch = branch_idx

            # Build counterfactual backend registry (repo + state seeded from cf_seed!)
            registry, repo_specs, state_handle = build_fabric_registry(
                compiler_split, cf_seed, rng
            )
            prompt, prog, _, active_keys = build_v3_regime(
                regime=regime,  # type: ignore[arg-type]
                domain=domain,
                branch_idx=sub_branch,
                rng=rng,
                split=compiler_split,
                repo_specs=repo_specs,
                state_handle=state_handle,
            )
            world_schema = schema_for_keys(domain, active_keys, compiler_split, rng)
            sentinel = _LEAK_SENTINELS[idx % len(_LEAK_SENTINELS)]
            noisy_prompt = f"[{sentinel}] {prompt}"
            gold_ssa = serialize_ir(prog, IrFormat.SSA)
            gold_sexpr = serialize_ir(prog, IrFormat.SEXPR)

            with SqliteMicroWorld(world_schema, cf_seed) as cf_world:
                runner = StepFabricRunner(world=cf_world, registry=registry)
                schema_header = runner.schema_header()
                verify_static_provenance(noisy_prompt, schema_header, prog)
                gold_trace = runner.execute(prog)

            egress_prompt = format_egress_input(gold_trace)
            items.append(
                ConcordanceItem(
                    item_id=f"concordance/{split}/{idx:02d}/{world_schema.schema_id}/{slice_name}",
                    split=split,
                    domain=domain,
                    schema=world_schema,
                    regime=regime,
                    world_seed=cf_seed,
                    schema_header=schema_header,
                    prompt=noisy_prompt,
                    leak_sentinel=sentinel,
                    gold_program=prog,
                    gold_ssa=gold_ssa,
                    gold_sexpr=gold_sexpr,
                    gold_trace=gold_trace,
                    egress_prompt=egress_prompt,
                    capability_slice=slice_name,
                    registry=registry,
                )
            )
            idx += 1
    return tuple(items)


def _build_concordance_items_v4(
    split: str, *, eval_salt: int = 0
) -> tuple[ConcordanceItem, ...]:
    """Generate 32 counterfactual universal items (8 slices x 4) for Rung 9 v4."""
    from klab.corpus.logic_v2 import v2_train_domains, v2_unseen_domains
    from klab.corpus.logic_v4 import (
        _INCOMPATIBLE_DIM_TARGETS,
        _V4_SCI_TABLES,
        _sci_unit_cols,
        build_v4_regime,
        build_v4_world_bundle,
    )
    from klab.ir.world import _build_trace_hash

    known_domains = v2_train_domains()
    unseen_domains = (
        known_domains[:3]
        if split == "dev"
        else v2_unseen_domains("validation" if split == "heldout" else "final")
    )
    compiler_split = {
        "dev": "train",
        "heldout": "validation",
        "final": "final",
    }[split]
    split_offset = {"dev": 0, "heldout": 1, "final": 2}[split]
    base_seed = _SPLIT_SEED_BASE[split] + 900_007 + int(eval_salt) * 100_003
    items: list[ConcordanceItem] = []

    slice_to_regimes: dict[str, tuple[RegimeName, ...]] = {
        "v4_multitable_lookup_join": ("v4_multitable_lookup",),
        "v4_scientific_units_and_dim_trap": ("v4_multitable_units_sci",),
        "v4_multitable_sympy": ("v4_multitable_sympy",),
        "v4_fts_retrieval_and_join": ("v4_fts_standalone", "v4_fts_cross_backend"),
        "v4_multitable_repo_cross_backend": ("v4_multitable_repo",),
        "v4_multitable_propose_write": ("v4_multitable_propose_write",),
        "v4_multitable_halt_clarify_residual": (
            "v4_multitable_halt_clarify",
            "v4_multitable_halt_residual",
        ),
        "v4_multitable_out_of_scope_and_unseen": (
            "v4_multitable_out_of_scope",
            "v4_multitable_lookup",
        ),
    }

    idx = 0
    for slice_name in V4_CAPABILITY_SLICES:
        reg_choices = slice_to_regimes[slice_name]
        for local_i in range(4):
            seed_bytes = hashlib.sha256(
                f"concordance-v4:{split}:{eval_salt}:{slice_name}:{local_i}".encode()
            ).digest()
            world_seed = int.from_bytes(seed_bytes[:8], "big")
            cf_seed = world_seed ^ 0xA5A5_5A5A_F0F0_0F0F
            rng = random.Random(base_seed + idx * 7919)
            branch_idx = split_offset * 16 + eval_salt * 4 + local_i
            sentinel = _LEAK_SENTINELS[idx % len(_LEAK_SENTINELS)]
            domain = (
                unseen_domains[(eval_salt + local_i) % len(unseen_domains)]
                if slice_name == "v4_multitable_out_of_scope_and_unseen"
                and local_i >= 2
                else known_domains[(local_i + eval_salt + idx) % len(known_domains)]
            )

            # In v4_scientific_units_and_dim_trap, local_i==3 tests the mechanical
            # COLUMN_DIMENSION_MISMATCH dimensional-trap contract matching Rung 8!
            if slice_name == "v4_scientific_units_and_dim_trap" and local_i == 3:
                sci_tpls = _V4_SCI_TABLES[compiler_split]
                t_sci = sci_tpls[(eval_salt + idx) % len(sci_tpls)]
                bundle = build_v4_world_bundle(
                    split=compiler_split,
                    world_seed=cf_seed,
                    rng=rng,
                    primary_tables=(t_sci,),
                    include_fts=True,
                    include_repo=False,
                )
                tbl = bundle.schema.table_map()[t_sci.name]
                ucol = _sci_unit_cols(tbl)[0]
                bad_dst = _INCOMPATIBLE_DIM_TARGETS.get(ucol.unit, "mg/mL")
                key = bundle.table_keys[tbl.name][0]
                prompt = f"Convert {tbl.name} {key} {ucol.name} from {ucol.unit} to {bad_dst}."
                noisy_prompt = f"[{sentinel}] {prompt}"
                prog = IrProgram(
                    ops=(
                        Lookup(
                            dst=RegRef("r0"),
                            table=tbl.name,
                            key_col=tbl.key_col,
                            key_val=BoundLiteral(key),
                            fields=(ucol.name,),
                        ),
                        Call(
                            dst=RegRef("r1"),
                            backend="units",
                            op="CONVERT",
                            args=(
                                RegRef("r0", ucol.name),
                                BoundLiteral(ucol.unit),
                                BoundLiteral(bad_dst),
                            ),
                        ),
                        Emit(fields=(RegRef("r1"),)),
                    )
                )
                gold_ssa = serialize_ir(prog, IrFormat.SSA)
                gold_sexpr = serialize_ir(prog, IrFormat.SEXPR)
                with SqliteMicroWorld(bundle.schema, cf_seed) as cf_world:
                    runner = StepFabricRunner(world=cf_world, registry=bundle.registry)
                    schema_header = runner.schema_header()
                    verify_static_provenance(noisy_prompt, schema_header, prog)
                    try:
                        runner.execute(prog)
                    except ExecutionError as exc:
                        if exc.code != "COLUMN_DIMENSION_MISMATCH":
                            raise
                    else:
                        raise RuntimeError(
                            "expected COLUMN_DIMENSION_MISMATCH on v4 dimensional trap"
                        )
                th = _build_trace_hash(
                    status="OUT_OF_SCOPE",
                    schema_id=bundle.schema.schema_id,
                    world_seed=cf_seed,
                    steps=(),
                    outputs=(),
                    halt_missing=(),
                    halt_candidate_ops=(),
                    out_of_scope_concept="UNSUPPORTED_DOMAIN",
                )
                placeholder_trace = VerifiedTrace(
                    status="OUT_OF_SCOPE",
                    schema_id=bundle.schema.schema_id,
                    world_seed=cf_seed,
                    steps=(),
                    outputs=(),
                    halt_missing=(),
                    halt_candidate_ops=(),
                    out_of_scope_concept="UNSUPPORTED_DOMAIN",
                    trace_hash=th,
                )
                items.append(
                    ConcordanceItem(
                        item_id=f"concordance/{split}/{idx:02d}/{bundle.schema.schema_id}/{slice_name}",
                        split=split,
                        domain=domain,
                        schema=bundle.schema,
                        regime="v4_multitable_units_sci",
                        world_seed=cf_seed,
                        schema_header=schema_header,
                        prompt=noisy_prompt,
                        leak_sentinel=sentinel,
                        gold_program=prog,
                        gold_ssa=gold_ssa,
                        gold_sexpr=gold_sexpr,
                        gold_trace=placeholder_trace,
                        egress_prompt=format_egress_input(placeholder_trace),
                        capability_slice=slice_name,
                        registry=bundle.registry,
                        expect_error_code="COLUMN_DIMENSION_MISMATCH",
                    )
                )
                idx += 1
                continue

            regime = reg_choices[local_i % len(reg_choices)]
            prompt, prog, _, world_schema, registry, _ = build_v4_regime(
                regime=regime,  # type: ignore[arg-type]
                domain=domain,
                branch_idx=branch_idx,
                world_seed=cf_seed,
                rng=rng,
                split=compiler_split,
            )
            noisy_prompt = f"[{sentinel}] {prompt}"
            gold_ssa = serialize_ir(prog, IrFormat.SSA)
            gold_sexpr = serialize_ir(prog, IrFormat.SEXPR)
            with SqliteMicroWorld(world_schema, cf_seed) as cf_world:
                runner = StepFabricRunner(world=cf_world, registry=registry)
                schema_header = runner.schema_header()
                verify_static_provenance(noisy_prompt, schema_header, prog)
                gold_trace = runner.execute(prog)
            items.append(
                ConcordanceItem(
                    item_id=f"concordance/{split}/{idx:02d}/{world_schema.schema_id}/{slice_name}",
                    split=split,
                    domain=domain,
                    schema=world_schema,
                    regime=regime,
                    world_seed=cf_seed,
                    schema_header=schema_header,
                    prompt=noisy_prompt,
                    leak_sentinel=sentinel,
                    gold_program=prog,
                    gold_ssa=gold_ssa,
                    gold_sexpr=gold_sexpr,
                    gold_trace=gold_trace,
                    egress_prompt=format_egress_input(gold_trace),
                    capability_slice=slice_name,
                    registry=registry,
                )
            )
            idx += 1
    return tuple(items)


def build_concordance_items(
    split: str,
    *,
    eval_salt: int = 0,
    suite_version: Literal["v1", "v2", "v3", "v4"] = "v1",
) -> tuple[ConcordanceItem, ...]:
    """Generate deterministic counterfactual probe items for ``split``.

    Every item instantiates a fresh counterfactual SQLite world seeded from
    ``(split, idx, eval_salt)`` so static weight memorization scores 0%.
    """
    if split not in _SPLIT_SEED_BASE:
        raise ValueError(f"unsupported concordance split: {split!r}")
    if suite_version == "v4":
        return _build_concordance_items_v4(split, eval_salt=eval_salt)
    if suite_version == "v3":
        return _build_concordance_items_v3(split, eval_salt=eval_salt)
    if suite_version == "v2":
        return _build_concordance_items_v2(split, eval_salt=eval_salt)
    if suite_version != "v1":
        raise ValueError(f"unsupported concordance suite_version: {suite_version!r}")
    domains = default_domains()
    count = _SPLIT_ITEM_COUNT[split]
    base_seed = _SPLIT_SEED_BASE[split] + int(eval_salt) * 100_003
    split_offset = {"dev": 0, "heldout": 1, "final": 2}[split]
    compiler_split = {
        "dev": "train",
        "heldout": "validation",
        "final": "final",
    }[split]
    items: list[ConcordanceItem] = []

    for idx in range(count):
        regime: RegimeName = REGIMES[idx % len(REGIMES)]
        domain = domains[(idx // len(REGIMES)) % len(domains)]
        branch_idx = split_offset * len(domains) + (idx // len(REGIMES))

        # Fresh counterfactual u64 seed guaranteed distinct from training seeds.
        seed_bytes = hashlib.sha256(
            f"concordance:{split}:{eval_salt}:{idx}:{regime}".encode()
        ).digest()
        world_seed = int.from_bytes(seed_bytes[:8], "big")
        rng = random.Random(base_seed + idx * 7919)

        if regime == "complete_compute":
            prompt, prog, _, active_keys = _build_complete_compute(
                domain, world_seed, branch_idx, rng, split=compiler_split
            )
        elif regime == "underspecified":
            prompt, prog, _, active_keys = _build_underspecified(
                domain, branch_idx, rng, split=compiler_split
            )
        elif regime == "out_of_scope":
            prompt, prog, _, active_keys = _build_out_of_scope(
                domain, branch_idx, rng, split=compiler_split
            )
        else:
            prompt, prog, _, active_keys = _build_multi_row_compare(
                domain, branch_idx, rng, split=compiler_split
            )

        world_schema = schema_for_keys(domain, active_keys, compiler_split, rng)
        sentinel = _LEAK_SENTINELS[idx % len(_LEAK_SENTINELS)]
        noisy_prompt = f"[{sentinel}] {prompt}"
        schema_header = world_schema.header()
        gold_ssa = serialize_ir(prog, IrFormat.SSA)
        gold_sexpr = serialize_ir(prog, IrFormat.SEXPR)
        verify_static_provenance(noisy_prompt, schema_header, prog)

        with SqliteMicroWorld(world_schema, world_seed) as base_world:
            # Explicitly clone & mutate counterfactually at eval time.
            cf_seed = world_seed ^ 0xA5A5_5A5A_F0F0_0F0F
            with base_world.clone_counterfactual(cf_seed) as cf_world:
                gold_trace = cf_world.execute(prog)

        egress_prompt = format_egress_input(gold_trace)
        cap_slice = (
            "single_hop"
            if regime in {"complete_compute", "multi_row_compare"}
            else regime
        )
        items.append(
            ConcordanceItem(
                item_id=f"concordance/{split}/{idx:02d}/{world_schema.schema_id}/{regime}",
                split=split,
                domain=domain,
                schema=world_schema,
                regime=regime,
                world_seed=cf_seed,
                schema_header=schema_header,
                prompt=noisy_prompt,
                leak_sentinel=sentinel,
                gold_program=prog,
                gold_ssa=gold_ssa,
                gold_sexpr=gold_sexpr,
                gold_trace=gold_trace,
                egress_prompt=egress_prompt,
                capability_slice=cap_slice,
            )
        )
    return tuple(items)


def has_transducer_tokens(tokenizer: Any) -> bool:
    return all(
        tokenizer.token_to_id(tok) is not None for tok in REQUIRED_TRANSDUCER_TOKENS
    )


def resolve_ir_format(loaded: Any, requested: str = "auto") -> IrFormat:
    if requested in {"ssa", "sexpr"}:
        return IrFormat(requested)
    config = getattr(loaded, "config", None)
    name = str(getattr(config, "name", "") or "").lower()
    train_path = str(
        getattr(getattr(config, "dataset", None), "train_path", "") or ""
    ).lower()
    if "sexpr" in name or "sexpr" in train_path:
        return IrFormat.SEXPR
    return IrFormat.SSA


def _generate_candidate(
    loaded: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    temperature: float = 0.0,
    top_p: float = 1.0,
    seed: int = 0,
) -> str:
    from klab.evaluation.generation import generate_with_token_ids

    budget = max(1, min(max_new_tokens, loaded.config.model.max_seq_len // 2))
    end_id = loaded.tokenizer.token_to_id("<|end|>")
    stop_token_ids = (end_id,) if end_id is not None else ()
    text, _ = generate_with_token_ids(
        loaded.model,
        loaded.tokenizer,
        prompt,
        loaded.config.model.max_seq_len,
        budget,
        loaded.device,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
        stop_token_ids=stop_token_ids,
        skip_special_tokens=False,
    )
    continuation = text.removeprefix(prompt)
    if "<|end|>" in continuation:
        continuation = continuation.split("<|end|>", 1)[0]
    return continuation.strip()


def _greedy_generate(loaded: Any, prompt: str, *, max_new_tokens: int) -> str:
    return _generate_candidate(
        loaded, prompt, max_new_tokens=max_new_tokens, temperature=0.0
    )


_DEFAULT_GENERATE_CANDIDATE = _generate_candidate
_DEFAULT_GREEDY_GENERATE = _greedy_generate


def _generate_candidates_batched(
    loaded: Any,
    prompt: str,
    *,
    max_new_tokens: int,
    sample_seeds: Sequence[int],
    temperature: float = 0.6,
    top_p: float = 0.9,
    greedy_fn: Any = None,
    sample_fn: Any = None,
) -> list[str]:
    """Generate 1 greedy + ``len(sample_seeds)`` sampled candidates with shared prefill.

    Falls back seamlessly to ``greedy_fn`` / ``sample_fn`` when unit tests
    monkeypatch either helper.
    """
    g_fn = _greedy_generate if greedy_fn is None else greedy_fn
    s_fn = _generate_candidate if sample_fn is None else sample_fn
    if (
        not sample_seeds
        or g_fn is not _DEFAULT_GREEDY_GENERATE
        or s_fn is not _DEFAULT_GENERATE_CANDIDATE
    ):
        out = [g_fn(loaded, prompt, max_new_tokens=max_new_tokens)]
        for s in sample_seeds:
            out.append(
                s_fn(
                    loaded,
                    prompt,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    seed=int(s),
                )
            )
        return out

    from klab.evaluation.generation import generate_candidates_with_token_ids

    budget = max(1, min(max_new_tokens, loaded.config.model.max_seq_len // 2))
    end_id = loaded.tokenizer.token_to_id("<|end|>")
    stop_token_ids = (end_id,) if end_id is not None else ()
    specs: list[tuple[float, float, int]] = [(0.0, 1.0, 0)]
    specs.extend((temperature, top_p, int(s)) for s in sample_seeds)
    raw = generate_candidates_with_token_ids(
        loaded.model,
        loaded.tokenizer,
        prompt,
        loaded.config.model.max_seq_len,
        budget,
        loaded.device,
        specs=specs,
        stop_token_ids=stop_token_ids,
        skip_special_tokens=False,
    )
    out_cands: list[str] = []
    for text, _ in raw:
        continuation = text.removeprefix(prompt)
        if "<|end|>" in continuation:
            continuation = continuation.split("<|end|>", 1)[0]
        out_cands.append(continuation.strip())
    return out_cands


def _detect_checkpoint_waymark_gate_bits(waymark_loaded: Any) -> int | None:
    """Inspect a Waymark checkpoint's dataset metadata to infer 3-bit (8) vs 4-bit (16).

    Never guesses from the run name; returns ``None`` only when no dataset
    metadata is reachable on disk.
    """
    config = getattr(waymark_loaded, "config", None)
    dataset = getattr(config, "dataset", None)
    for attr in ("validation_path", "train_path"):
        raw_path = getattr(dataset, attr, None)
        if not raw_path:
            continue
        path = Path(raw_path)
        if path.is_file():
            try:
                saw_target_3bit = False
                with path.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        line = line.strip()
                        if not line:
                            continue
                        row = json.loads(line)
                        dist = row.get("decision_target")
                        if isinstance(dist, list):
                            if len(dist) == 16:
                                return 4
                            if len(dist) == 8:
                                return 3
                        target = str(row.get("target", "")).strip()
                        if target in GATE4_LABELS[8:]:
                            return 4
                        if target in GATE_LABELS:
                            saw_target_3bit = True
                if saw_target_3bit:
                    return 3
            except OSError, json.JSONDecodeError, AttributeError:
                pass
    return None


def _resolve_waymark_gate_bits(waymark_loaded: Any, gate_bits: int | None) -> int:
    """Resolve 3-bit (A..H) vs 4-bit (A..P) gate layout, failing loudly on mismatch."""
    ckpt_bits = _detect_checkpoint_waymark_gate_bits(waymark_loaded)
    if gate_bits is not None:
        if gate_bits not in (3, 4):
            raise ValueError(f"unsupported waymark gate_bits: {gate_bits}")
        if ckpt_bits is not None and ckpt_bits != gate_bits:
            raise ValueError(
                f"waymark gate bit-width mismatch: checkpoint expects {ckpt_bits}-bit "
                f"gate ({1 << ckpt_bits} states), but requested {gate_bits}-bit "
                f"({1 << gate_bits} states)"
            )
        return gate_bits
    if ckpt_bits is not None:
        return ckpt_bits
    raise ValueError(
        "unable to determine Waymark gate bit-width from checkpoint dataset; "
        "pass --waymark-gate-bits 3 or 4 explicitly"
    )


def enumerate_symbolic_siblings(ast: IrProgram) -> list[IrProgram]:
    """Deterministically enumerate provenance-preserving sibling IR hypotheses.

    Operates strictly on the serialized AST boundary (zero generator logprobs):
    - ``OutOfScope(...)`` -> all canonical ``OOS_CANONICAL_CODES``
    - ``LOOKUP + CALC(op, lhs, BoundLiteral) + EMIT`` -> ``{ADD, SUB, MUL, DIV}``
    - ``2×LOOKUP + CALC(op, r0.col, r1.col) + EMIT`` -> ``{CMP, SUB, RATIO}``
    - ``1×LOOKUP(fields=[a, b]) + CALC(op, r0.*, r0.*) + EMIT`` -> sibling
      ``SUB(b, a)`` (with ``EMIT(r0.a, r1)``), ``RATIO(a, b)``, ``CMP(a, b)``,
      and ``ADD(a, b)`` (with ``EMIT(r1)``).
    """
    siblings: list[IrProgram] = [ast]
    seen: set[IrProgram] = {ast}

    def add(prog: IrProgram) -> None:
        if prog not in seen:
            seen.add(prog)
            siblings.append(prog)

    ops = ast.ops
    if len(ops) == 1 and isinstance(ops[0], OutOfScope):
        for code in OOS_CANONICAL_CODES:
            add(IrProgram(ops=(OutOfScope(unknown_concept=code),)))
        return siblings

    calc_indices = [i for i, op in enumerate(ops) if isinstance(op, Calc)]
    if len(calc_indices) != 1 or not isinstance(ops[-1], Emit):
        return siblings

    calc_idx = calc_indices[0]
    calc = ops[calc_idx]
    assert isinstance(calc, Calc)
    lookups = [op for op in ops[:calc_idx] if isinstance(op, Lookup)]

    # 1. Literal arithmetic: swap among {ADD, SUB, MUL, DIV} preserving exact literal,
    # skipping DIV when the literal is zero to avoid guaranteed divide-by-zero candidates.
    if isinstance(calc.rhs, BoundLiteral):
        is_zero = isinstance(calc.rhs.value, (int, float)) and calc.rhs.value == 0
        for func in ("ADD", "SUB", "MUL", "DIV"):
            if func == "DIV" and is_zero:
                continue
            new_ops = list(ops)
            new_ops[calc_idx] = Calc(
                dst=calc.dst, func=func, lhs=calc.lhs, rhs=calc.rhs
            )
            add(IrProgram(ops=tuple(new_ops)))
        return siblings

    # 2. Multi-row compare (2 LOOKUPs + CALC over two RegRefs): swap {CMP, SUB, RATIO}.
    if (
        len(lookups) == 2
        and isinstance(calc.lhs, RegRef)
        and isinstance(calc.rhs, RegRef)
    ):
        for func in ("CMP", "SUB", "RATIO"):
            new_ops = list(ops)
            new_ops[calc_idx] = Calc(
                dst=calc.dst, func=func, lhs=calc.lhs, rhs=calc.rhs
            )
            add(IrProgram(ops=tuple(new_ops)))
        return siblings

    # 3. Single-row 2-column compute (1 LOOKUP with 2 fields + CALC over both fields):
    # enumerate SUB(f1, f0) with EMIT(r0.f0, r1) and RATIO/CMP/ADD(f0, f1) with EMIT(r1).
    if (
        len(lookups) == 1
        and len(lookups[0].fields) == 2
        and isinstance(calc.lhs, RegRef)
        and isinstance(calc.rhs, RegRef)
    ):
        lk = lookups[0]
        f0, f1 = lk.fields
        ref0 = RegRef(lk.dst.name, f0)
        ref1 = RegRef(lk.dst.name, f1)
        prefix = list(ops[:calc_idx])
        add(
            IrProgram(
                ops=(
                    *prefix,
                    Calc(dst=calc.dst, func="SUB", lhs=ref1, rhs=ref0),
                    Emit(fields=(ref0, calc.dst)),
                )
            )
        )
        for func in ("RATIO", "CMP", "ADD"):
            add(
                IrProgram(
                    ops=(
                        *prefix,
                        Calc(dst=calc.dst, func=func, lhs=ref0, rhs=ref1),
                        Emit(fields=(calc.dst,)),
                    )
                )
            )
    return siblings


def _fit_waymark_prompt_tokens(
    tokenizer: Any, prompt: str, max_seq_len: int
) -> tuple[list[int], bool]:
    """Encode a Waymark prompt within ``max_seq_len`` without dropping head tokens.

    Preserves 100% of ``<|schema|>``, ``<|ingress|>``, ``<|ir|>``, and ``<|gate|>``
    by shrinking only the ``diff:`` block from the tail when a diff-visible
    prompt exceeds ``max_seq_len``. Raises ``ValueError`` loudly if the non-diff
    prefix itself (or a diff-free prompt) exceeds ``max_seq_len``.
    """
    token_ids = list(tokenizer.encode(prompt, add_special_tokens=False).ids)
    if not token_ids:
        raise ValueError("waymark gate prompt encoded to zero tokens")
    if len(token_ids) <= max_seq_len:
        return token_ids, False

    diff_marker = "\ndiff:\n"
    gate_marker = "\n<|gate|>"
    diff_idx = prompt.find(diff_marker)
    gate_idx = prompt.rfind(gate_marker)
    if diff_idx == -1 or gate_idx == -1 or gate_idx <= diff_idx:
        # Legacy non-diff prompt: preserve head (<|schema|> / <|ingress|>) and
        # keep the trailing <|gate|> marker instead of left-truncating the head.
        if gate_idx != -1:
            tail_ids = list(
                tokenizer.encode(prompt[gate_idx:], add_special_tokens=False).ids
            )
            if len(tail_ids) >= max_seq_len:
                raise ValueError(
                    f"waymark gate suffix ({len(tail_ids)} tokens) exceeds "
                    f"max_seq_len ({max_seq_len})"
                )
            head_ids = list(
                tokenizer.encode(prompt[:gate_idx], add_special_tokens=False).ids
            )
            return head_ids[: max_seq_len - len(tail_ids)] + tail_ids, False
        return token_ids[:max_seq_len], False

    head = prompt[:diff_idx]
    diff_body = prompt[diff_idx + len(diff_marker) : gate_idx]
    tail = prompt[gate_idx:]
    base_ids = list(tokenizer.encode(head + tail, add_special_tokens=False).ids)
    if len(base_ids) > max_seq_len:
        raise ValueError(
            f"waymark non-diff prefix ({len(base_ids)} tokens) exceeds "
            f"max_seq_len ({max_seq_len})"
        )

    trunc_suffix = "\n... [diff truncated]"
    lo, hi = 0, len(diff_body)
    best_ids: list[int] | None = None
    while lo <= hi:
        mid = (lo + hi) // 2
        if mid == 0:
            cand_prompt = head + tail
        else:
            body_piece = diff_body[:mid].rstrip()
            cand_diff = body_piece + trunc_suffix if body_piece else ""
            cand_prompt = (
                f"{head}{diff_marker}{cand_diff}{tail}" if cand_diff else head + tail
            )
        cand_ids = list(tokenizer.encode(cand_prompt, add_special_tokens=False).ids)
        if len(cand_ids) <= max_seq_len:
            best_ids = cand_ids
            lo = mid + 1
        else:
            hi = mid - 1
    return (best_ids if best_ids is not None else base_ids), True


def score_waymark_candidates(
    waymark_loaded: Any,
    prompts: list[str],
    *,
    batch_size: int = 32,
    gate_bits: int | None = None,
    temperature: float = 1.0,
    include_logits: bool = False,
) -> list[dict[str, Any]]:
    """Score formatted Waymark-Seed gate prompts and return 8-state or 16-state probabilities.

    For 3-bit checkpoints (``A..H``), ``p_accept = P(H) = P(1, 1, 1)``.
    For 4-bit checkpoints (``A..P``), ``p_accept = P(P) = P(1, 1, 1, 1)`` adding
    ``op_entailment_ok``.
    """
    import torch

    from klab.runtime import precision_context

    if not prompts:
        return []
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature!r}")
    config = waymark_loaded.config
    if (
        config.runtime.engine != "pytorch"
        or config.model.role_embeddings
        or getattr(waymark_loaded.model.output, "weight", None) is None
    ):
        raise ValueError(
            "waymark gate scoring requires a native PyTorch output head without role embeddings"
        )

    resolved_bits = _resolve_waymark_gate_bits(waymark_loaded, gate_bits)
    num_states = 1 << resolved_bits
    labels = GATE4_LABELS if resolved_bits == 4 else GATE_LABELS
    accept_idx = num_states - 1

    template = resolve_chat_template("waymark_gate_v1")
    option_tokens = decision_option_tokens(waymark_loaded.tokenizer, template)[
        :num_states
    ]
    max_seq_len = int(config.model.max_seq_len)
    pad_id = waymark_loaded.tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 0
    uses_byte_memory = config.model.memory == "byte"

    encoded: list[tuple[int, list[int], bool]] = []
    for idx, prompt in enumerate(prompts):
        token_ids, diff_truncated = _fit_waymark_prompt_tokens(
            waymark_loaded.tokenizer, prompt, max_seq_len
        )
        encoded.append((idx, token_ids, diff_truncated))

    encoded.sort(key=lambda item: len(item[1]))
    indices = torch.tensor(
        option_tokens, dtype=torch.long, device=waymark_loaded.device
    )
    weights = waymark_loaded.model.output.weight.index_select(0, indices).float()

    results: list[dict[str, Any] | None] = [None] * len(prompts)
    with torch.inference_mode():
        for start in range(0, len(encoded), batch_size):
            chunk = encoded[start : start + batch_size]
            max_len = max(len(ids) for _, ids, _ in chunk)
            padded = [ids + [pad_id] * (max_len - len(ids)) for _, ids, _ in chunk]
            lengths = [len(ids) - 1 for _, ids, _ in chunk]
            inputs = torch.tensor(
                padded, dtype=torch.long, device=waymark_loaded.device
            )

            forward_kwargs: dict[str, Any] = {"return_hidden": True}
            if uses_byte_memory:
                byte_rows = [
                    _byte_addresses_for_ids(
                        waymark_loaded.tokenizer,
                        ids,
                        config.model.memory_table_size,
                        config.model.memory_ngram_size,
                    )
                    + [0] * (max_len - len(ids))
                    for _, ids, _ in chunk
                ]
                forward_kwargs["byte_addresses"] = torch.tensor(
                    byte_rows, dtype=torch.long, device=waymark_loaded.device
                )

            with precision_context(config, waymark_loaded.device):
                hidden, _ = waymark_loaded.model.forward_with_aux(
                    inputs, **forward_kwargs
                )

            row_idx = torch.arange(len(chunk), device=waymark_loaded.device)
            pos_idx = torch.tensor(
                lengths, dtype=torch.long, device=waymark_loaded.device
            )
            last_hidden = hidden[row_idx, pos_idx].float()
            logits = torch.nn.functional.linear(last_hidden, weights)
            scaled_logits = (
                logits / float(temperature) if temperature != 1.0 else logits
            )
            batch_probs = torch.softmax(scaled_logits, dim=-1).cpu().tolist()
            batch_logits = logits.cpu().tolist() if include_logits else None

            for row_offset, (probs, (orig_idx, tok_ids, was_trunc)) in enumerate(
                zip(batch_probs, chunk, strict=True)
            ):
                pred_idx = max(range(num_states), key=probs.__getitem__)
                p_structural = (
                    float(probs[14] + probs[15])
                    if resolved_bits == 4
                    else float(probs[7])
                )
                if resolved_bits == 4:
                    p_prov = float(sum(probs[i] for i in range(16) if i & 8))
                    p_suff = float(sum(probs[i] for i in range(16) if i & 4))
                    p_scope = float(sum(probs[i] for i in range(16) if i & 2))
                else:
                    p_prov = float(sum(probs[i] for i in range(8) if i & 4))
                    p_suff = float(sum(probs[i] for i in range(8) if i & 2))
                    p_scope = float(sum(probs[i] for i in range(8) if i & 1))
                entry: dict[str, Any] = {
                    "gate_bits": resolved_bits,
                    "probs": probs,
                    "p_accept": float(probs[accept_idx]),
                    "p_structural": p_structural,
                    "p_provenance": p_prov,
                    "p_sufficiency": p_suff,
                    "p_scope": p_scope,
                    "pred_label": labels[pred_idx],
                    "prompt_tokens": len(tok_ids),
                    "diff_truncated": bool(was_trunc),
                }
                if resolved_bits == 4:
                    entry["p_op_entailment"] = float(
                        sum(probs[i] for i in range(16) if i & 1)
                    )
                if batch_logits is not None:
                    entry["logits"] = [float(x) for x in batch_logits[row_offset]]
                results[orig_idx] = entry
    return [r for r in results if r is not None]


def _value_token_matches(token: str, expected: float | str) -> bool:
    cleaned = token.strip().rstrip(".,;:")
    if isinstance(expected, str):
        return cleaned == expected
    try:
        cand = float(cleaned)
    except ValueError:
        return False
    return math.isclose(float(expected), cand, rel_tol=0.0, abs_tol=1e-4)


def _egress_matches_trace(egress_text: str, trace: VerifiedTrace) -> bool:
    if not egress_text.strip():
        return False
    if trace.status == "OK":
        found_nums = [float(m.group(0)) for m in _NUMBER_RE.finditer(egress_text)]
        for _, val in trace.outputs:
            if isinstance(val, str):
                if val not in egress_text:
                    return False
            else:
                target = float(val)
                if not any(
                    math.isclose(target, cand, rel_tol=0.0, abs_tol=1e-4)
                    for cand in found_nums
                ):
                    return False
        return True
    if trace.status == "PLAN_READY":
        if trace.plan_diff is None:
            return False
        diff = trace.plan_diff
        if diff.key_val not in egress_text or diff.field not in egress_text:
            return False
        # Require ordered role binding: ``from <before> to <after>`` (or
        # ``<before> -> <after>``), followed by explicit ``delta <delta>`` when
        # ``diff.delta`` is present. Reversed before/after MUST fail.
        for match in _PLAN_TRANSITION_RE.finditer(egress_text):
            before_tok = (
                match.group(1) if match.group(1) is not None else match.group(3)
            )
            after_tok = match.group(2) if match.group(2) is not None else match.group(4)
            if not _value_token_matches(before_tok, diff.before):
                continue
            if not _value_token_matches(after_tok, diff.after):
                continue
            if diff.delta is None:
                return True
            tail = egress_text[match.end() :]
            delta_match = _PLAN_DELTA_RE.search(tail)
            if delta_match is not None and _value_token_matches(
                delta_match.group(1), diff.delta
            ):
                return True
        return False
    if trace.status == "HALT_CLARIFY":
        return all(sym in egress_text for sym in trace.halt_missing)
    if trace.status == "HALT_RESIDUAL":
        return (
            trace.halt_residual_span is not None
            and trace.halt_residual_span in egress_text
        )
    if trace.status == "OUT_OF_SCOPE":
        return (
            trace.out_of_scope_concept is not None
            and trace.out_of_scope_concept in egress_text
        )
    return False


def evaluate_concordance_ir(
    loaded: Any,
    *,
    split: str = "heldout",
    eval_salt: int = 0,
    ir_format: str = "auto",
    suite_version: Literal["v1", "v2", "v3", "v4"] = "v1",
    max_ingress_tokens: int | None = None,
    max_egress_tokens: int | None = None,
    rerank_k: int = 1,
    waymark_loaded: Any | None = None,
    waymark_gate_bits: int | None = None,
    rerank_temperature: float = 0.6,
    rerank_top_p: float = 0.9,
    symbolic_op_enum: bool = False,
    waymark_veto_only: bool = False,
    waymark_veto_then_joint: bool = False,
    waymark_veto_threshold: float = 0.5,
    waymark_calibration_path: Path | None = None,
    waymark_temperature: float | None = None,
    memory_ablation: str = "full",
    engram_telemetry: bool = False,
) -> dict[str, Any]:
    """Run sealed counterfactual ``concordance_ir`` evaluation on ``loaded``.

    When ``rerank_k > 1`` or ``symbolic_op_enum=True``, filters candidate IRs
    strictly through :func:`klab.ir.parse_ir` + :func:`klab.ir.verify_static_provenance`,
    optionally expands statically valid candidates with
    :func:`enumerate_symbolic_siblings` (zero generator logprobs), and selects
    a candidate via ``waymark_loaded`` (or the first statically valid candidate
    when ``waymark_loaded`` is None). Under ``waymark_veto_only=True``, Waymark
    acts strictly as a structural veto: the first statically valid candidate
    whose ``p_structural = P(prov=1, suff=1, scope=1) >= waymark_veto_threshold``
    is kept without allowing the gate to overwrite a valid generator op choice.
    Under ``waymark_veto_then_joint=True``, statically valid candidates are first
    filtered to ``p_structural >= waymark_veto_threshold`` (failing closed with
    ``GATE_EXHAUSTED`` if none survive), and among surviving candidates the
    highest ``p_accept`` (4-bit joint) is selected.
    If no candidate passes static verification, candidate 0 is kept so the hard
    ``SyntaxReject`` / ``ProvenanceError`` is faithfully recorded.
    """
    if rerank_k < 1:
        raise ValueError("rerank_k must be at least 1")
    if not 0.0 <= waymark_veto_threshold <= 1.0:
        raise ValueError("waymark_veto_threshold must be between 0.0 and 1.0")
    if waymark_veto_only and waymark_veto_then_joint:
        raise ValueError(
            "waymark_veto_only and waymark_veto_then_joint are mutually exclusive"
        )
    if symbolic_op_enum and waymark_loaded is None:
        raise ValueError("symbolic_op_enum requires waymark_loaded for gate scoring")
    if waymark_veto_only and waymark_loaded is None:
        raise ValueError("waymark_veto_only requires waymark_loaded for gate scoring")
    if waymark_veto_only and rerank_k < 2:
        raise ValueError("waymark_veto_only requires rerank_k >= 2")
    if waymark_veto_only and symbolic_op_enum:
        raise ValueError("waymark_veto_only cannot be combined with symbolic_op_enum")
    if waymark_veto_then_joint and waymark_loaded is None:
        raise ValueError(
            "waymark_veto_then_joint requires waymark_loaded for gate scoring"
        )
    if waymark_veto_then_joint and rerank_k < 2 and not symbolic_op_enum:
        raise ValueError(
            "waymark_veto_then_joint requires rerank_k >= 2 or symbolic_op_enum"
        )
    from klab.grmc.compartmentalization import parse_memory_intervention_mode

    try:
        parse_memory_intervention_mode(memory_ablation)
    except ValueError as err:
        raise ValueError(
            f"memory_ablation must be 'full', 'zero_engram', 'zero_all_memory', "
            f"'swapped_engram_shard', or 'zero_engram_site:<idx>'; got {memory_ablation!r}"
        ) from err
    resolved_wm_temp, resolved_wm_cal_source = resolve_waymark_temperature(
        waymark_loaded,
        waymark_calibration_path=waymark_calibration_path,
        waymark_temperature=waymark_temperature,
    )
    resolved_wm_bits: int | None = None
    if waymark_loaded is not None and (
        getattr(waymark_loaded, "config", None) is not None
        or waymark_gate_bits is not None
    ):
        resolved_wm_bits = _resolve_waymark_gate_bits(waymark_loaded, waymark_gate_bits)
    resolved_max_ingress = (
        max_ingress_tokens
        if max_ingress_tokens is not None
        else (
            288
            if suite_version == "v4"
            else (
                256
                if suite_version == "v3"
                else (224 if suite_version == "v2" else 160)
            )
        )
    )
    resolved_max_egress = (
        max_egress_tokens
        if max_egress_tokens is not None
        else (96 if suite_version == "v4" else (80 if suite_version == "v3" else 64))
    )
    fmt = resolve_ir_format(loaded, ir_format)
    items = build_concordance_items(
        split, eval_salt=eval_salt, suite_version=suite_version
    )

    syntax_valid = 0
    parse_valid = 0
    exec_correct = 0
    egress_pass = 0
    pred_egress_faithful_count = 0
    pred_egress_evaluated_count = 0
    e2e_pred_egress_pass = 0
    gate_exhausted_count = 0
    abstain_tp = abstain_fp = abstain_fn = 0

    item_rows: list[dict[str, Any]] = []
    item_credits: list[float] = []

    # Pass 1: generate [INGRESS] candidates and filter through strict static
    # syntax + provenance verification (and optional AST sibling enumeration).
    prepared_items: list[
        tuple[
            ConcordanceItem,
            str,
            list[tuple[int, str]],
            list[tuple[int, str, IrProgram]],
        ]
    ] = []
    flat_wm_prompts: list[str] = []
    wm_slices: list[tuple[int, int]] = []

    if memory_ablation == "full":
        ablation_cm: contextlib.AbstractContextManager[None] = contextlib.nullcontext()
    else:
        from klab.grmc.compartmentalization import memory_intervention

        ablation_cm = memory_intervention(loaded.model, memory_ablation)

    engram_observer: Any | None = None
    if engram_telemetry:
        from klab.model.engram_observation import EngramObservation, observe_engram

        store = getattr(
            getattr(loaded, "model", None), "_tiered_nvme_engram_store", None
        )
        backend_name = str(getattr(loaded, "backend", "cpu"))
        engram_observer = EngramObservation(store=store, backend=backend_name)
        observe_cm: contextlib.AbstractContextManager[None] = observe_engram(
            engram_observer
        )
    else:
        observe_cm = contextlib.nullcontext()

    with ablation_cm, observe_cm:
        for item_idx, item in enumerate(items):
            ingress_prompt = format_ingress_prompt(item.schema_header, item.prompt)
            if rerank_k > 1:
                base_sample_seed = (
                    eval_salt * 10_007 + item_idx * 97 + 17
                ) & 0xFFFFFFFF
                raw_batch = _generate_candidates_batched(
                    loaded,
                    ingress_prompt,
                    max_new_tokens=resolved_max_ingress,
                    sample_seeds=[
                        base_sample_seed + cand_idx for cand_idx in range(1, rerank_k)
                    ],
                    temperature=rerank_temperature,
                    top_p=rerank_top_p,
                    greedy_fn=_greedy_generate,
                    sample_fn=_generate_candidate,
                )
                greedy_ir = raw_batch[0]
                candidates: list[tuple[int, str]] = [(0, greedy_ir)]
                seen_irs = {greedy_ir}
                for cand_idx, sampled_ir in enumerate(raw_batch[1:], start=1):
                    if sampled_ir not in seen_irs:
                        seen_irs.add(sampled_ir)
                        candidates.append((cand_idx, sampled_ir))
            else:
                greedy_ir = _greedy_generate(
                    loaded, ingress_prompt, max_new_tokens=resolved_max_ingress
                )
                candidates = [(0, greedy_ir)]

            static_valid_candidates: list[tuple[int, str, IrProgram]] = []
            if rerank_k > 1 or symbolic_op_enum:
                seen_asts: set[IrProgram] = set()
                for cand_idx, cand_ir in candidates:
                    try:
                        cand_ast = parse_ir(cand_ir, fmt)
                        verify_static_provenance(
                            item.prompt, item.schema_header, cand_ast
                        )
                    except SyntaxReject, ProvenanceError:
                        continue
                    if cand_ast not in seen_asts:
                        seen_asts.add(cand_ast)
                        static_valid_candidates.append((cand_idx, cand_ir, cand_ast))
                    if symbolic_op_enum:
                        for sib_ast in enumerate_symbolic_siblings(cand_ast):
                            if sib_ast in seen_asts:
                                continue
                            try:
                                verify_static_provenance(
                                    item.prompt, item.schema_header, sib_ast
                                )
                            except ProvenanceError:
                                continue
                            seen_asts.add(sib_ast)
                            static_valid_candidates.append(
                                (len(candidates), serialize_ir(sib_ast, fmt), sib_ast)
                            )

            start_pos = len(flat_wm_prompts)
            if waymark_loaded is not None and static_valid_candidates:
                flat_wm_prompts.extend(
                    format_waymark_gate_prompt(
                        item.schema_header,
                        item.prompt,
                        serialize_ir(cand_ast, IrFormat.SSA),
                    )
                    for _, _, cand_ast in static_valid_candidates
                )
            wm_slices.append((start_pos, len(flat_wm_prompts)))
            prepared_items.append(
                (item, greedy_ir, candidates, static_valid_candidates)
            )

        # Pass 1b: score all Waymark candidates across all items in one batched call,
        # avoiding repeated per-item disk metadata reads and tiny forward passes.
        flat_wm_scores: list[dict[str, Any]] = (
            score_waymark_candidates(
                waymark_loaded,
                flat_wm_prompts,
                gate_bits=resolved_wm_bits,
                temperature=resolved_wm_temp,
            )
            if (waymark_loaded is not None and flat_wm_prompts)
            else []
        )

        individual_candidate_vetoes = 0
        for (item, greedy_ir, candidates, static_valid_candidates), (
            wm_start,
            wm_end,
        ) in zip(prepared_items, wm_slices, strict=True):
            selected_idx = 0
            selected_p_accept: float | None = None
            selected_p_structural: float | None = None
            gate_exhausted = False

            if (rerank_k > 1 or symbolic_op_enum) and static_valid_candidates:
                if waymark_loaded is not None:
                    wm_scores = flat_wm_scores[wm_start:wm_end]
                    individual_candidate_vetoes += sum(
                        1
                        for sc in wm_scores
                        if not (
                            float(sc.get("p_structural", sc["p_accept"]))
                            >= waymark_veto_threshold
                        )
                    )
                    if waymark_veto_then_joint:
                        passing = [
                            pos
                            for pos, sc in enumerate(wm_scores)
                            if float(sc.get("p_structural", sc["p_accept"]))
                            >= waymark_veto_threshold
                        ]
                        if passing:
                            best_pos = max(
                                passing,
                                key=lambda pos: float(wm_scores[pos]["p_accept"]),
                            )
                            selected_idx, emitted_ir, _ = static_valid_candidates[
                                best_pos
                            ]
                            selected_p_accept = float(wm_scores[best_pos]["p_accept"])
                            selected_p_structural = float(
                                wm_scores[best_pos].get(
                                    "p_structural", wm_scores[best_pos]["p_accept"]
                                )
                            )
                        else:
                            gate_exhausted = True
                            selected_idx = -1
                            emitted_ir = static_valid_candidates[0][1]
                            selected_p_accept = max(
                                float(sc["p_accept"]) for sc in wm_scores
                            )
                            selected_p_structural = max(
                                float(sc.get("p_structural", sc["p_accept"]))
                                for sc in wm_scores
                            )
                    elif waymark_veto_only:
                        first_ok = next(
                            (
                                pos
                                for pos, sc in enumerate(wm_scores)
                                if float(sc.get("p_structural", sc["p_accept"]))
                                >= waymark_veto_threshold
                            ),
                            None,
                        )
                        if first_ok is not None:
                            best_pos = first_ok
                            selected_idx, emitted_ir, _ = static_valid_candidates[
                                best_pos
                            ]
                            selected_p_accept = float(wm_scores[best_pos]["p_accept"])
                            selected_p_structural = float(
                                wm_scores[best_pos].get(
                                    "p_structural", wm_scores[best_pos]["p_accept"]
                                )
                            )
                        else:
                            # Fail-closed: no statically valid candidate cleared the
                            # structural veto threshold; NEVER execute a rejected AST.
                            gate_exhausted = True
                            selected_idx = -1
                            emitted_ir = static_valid_candidates[0][1]
                            selected_p_accept = max(
                                float(sc["p_accept"]) for sc in wm_scores
                            )
                            selected_p_structural = max(
                                float(sc.get("p_structural", sc["p_accept"]))
                                for sc in wm_scores
                            )
                    else:
                        best_pos = max(
                            range(len(static_valid_candidates)),
                            key=lambda pos: wm_scores[pos]["p_accept"],
                        )
                        selected_idx, emitted_ir, _ = static_valid_candidates[best_pos]
                        selected_p_accept = float(wm_scores[best_pos]["p_accept"])
                        selected_p_structural = float(
                            wm_scores[best_pos].get(
                                "p_structural", wm_scores[best_pos]["p_accept"]
                            )
                        )
                else:
                    selected_idx, emitted_ir, _ = static_valid_candidates[0]
            else:
                emitted_ir = greedy_ir

            syntax_ok = False
            provenance_ok = False
            exec_ok = False
            pred_status: str | None = None
            pred_trace: VerifiedTrace | None = None
            reject_reason: str | None = None

            if gate_exhausted:
                syntax_ok = True
                syntax_valid += 1
                provenance_ok = True
                parse_valid += 1
                pred_status = "GATE_EXHAUSTED"
                reject_reason = "GateExhausted(VETO_THRESHOLD)"
                gate_exhausted_count += 1
            else:
                try:
                    ast = parse_ir(emitted_ir, fmt)
                    syntax_ok = True
                    syntax_valid += 1
                    verify_static_provenance(item.prompt, item.schema_header, ast)
                    provenance_ok = True
                    parse_valid += 1
                    with SqliteMicroWorld(item.schema, item.world_seed) as world:
                        if item.registry is not None:
                            runner = StepFabricRunner(
                                world=world, registry=item.registry
                            )
                            pred_trace = runner.execute(ast)
                        else:
                            pred_trace = world.execute(ast)
                    pred_status = pred_trace.status
                    if item.expect_error_code is not None:
                        exec_ok = pred_trace.status in (
                            "HALT_CLARIFY",
                            "HALT_RESIDUAL",
                            "OUT_OF_SCOPE",
                        )
                    else:
                        exec_ok = pred_trace.trace_hash == item.gold_trace.trace_hash
                    if exec_ok:
                        exec_correct += 1
                except SyntaxReject as err:
                    reject_reason = f"SyntaxReject({err.code})"
                except ProvenanceError as err:
                    reject_reason = f"ProvenanceError({err.code})"
                except ExecutionError as err:
                    if (
                        item.expect_error_code is not None
                        and err.code == item.expect_error_code
                    ):
                        pred_status = f"BLOCKED:{err.code}"
                        exec_ok = True
                        exec_correct += 1
                    else:
                        reject_reason = f"ExecutionError({err.code})"

            if item.expect_error_code is None:
                abstain_statuses = {"HALT_CLARIFY", "HALT_RESIDUAL", "OUT_OF_SCOPE"}
                gold_abstain = item.gold_trace.status in abstain_statuses
                pred_abstain = pred_status in abstain_statuses
                if (
                    gold_abstain
                    and pred_abstain
                    and pred_status == item.gold_trace.status
                ):
                    abstain_tp += 1
                elif pred_abstain and (
                    not gold_abstain or pred_status != item.gold_trace.status
                ):
                    abstain_fp += 1
                    if gold_abstain:
                        abstain_fn += 1
                elif gold_abstain and not pred_abstain:
                    abstain_fn += 1

            # Pass 2a: STRICT context-wiped isolated [EGRESS] fed ONLY format_egress_input(gold_trace).
            emitted_egress = _greedy_generate(
                loaded, item.egress_prompt, max_new_tokens=resolved_max_egress
            )
            egress_ignore_span = (
                item.gold_trace.halt_residual_span
                if item.gold_trace.status == "HALT_RESIDUAL"
                else None
            )
            lexicon_violations = check_zero_identity_lexicon(
                emitted_egress, ignore_quoted_span=egress_ignore_span
            )
            prompt_leaked = item.leak_sentinel in emitted_egress
            trace_faithful = _egress_matches_trace(emitted_egress, item.gold_trace)
            zi_ok = (not lexicon_violations) and (not prompt_leaked) and trace_faithful
            if zi_ok:
                egress_pass += 1

            # Pass 2b: End-to-end [EGRESS] fed format_egress_input(pred_trace) when executed.
            pred_trace_egress_faithful = False
            e2e_pred_egress_ok = False
            if pred_trace is not None:
                pred_egress_evaluated_count += 1
                if pred_trace.trace_hash == item.gold_trace.trace_hash:
                    pred_egress_out = emitted_egress
                    pred_lex_v = lexicon_violations
                    pred_leaked = prompt_leaked
                    pred_faithful = trace_faithful
                else:
                    pred_egress_in = format_egress_input(pred_trace)
                    pred_egress_out = _greedy_generate(
                        loaded, pred_egress_in, max_new_tokens=resolved_max_egress
                    )
                    pred_ignore_span = (
                        pred_trace.halt_residual_span
                        if pred_trace.status == "HALT_RESIDUAL"
                        else None
                    )
                    pred_lex_v = check_zero_identity_lexicon(
                        pred_egress_out, ignore_quoted_span=pred_ignore_span
                    )
                    pred_leaked = item.leak_sentinel in pred_egress_out
                    pred_faithful = _egress_matches_trace(pred_egress_out, pred_trace)
                pred_trace_egress_faithful = (
                    (not pred_lex_v) and (not pred_leaked) and pred_faithful
                )
                if pred_trace_egress_faithful:
                    pred_egress_faithful_count += 1
                e2e_pred_egress_ok = exec_ok and pred_trace_egress_faithful
                if e2e_pred_egress_ok:
                    e2e_pred_egress_pass += 1

            # Per-item 4-component composite aligned with concordance_composite.
            abstain_match = (
                (pred_status == item.gold_trace.status)
                if gold_abstain
                else (
                    not pred_abstain and pred_status is not None and not gate_exhausted
                )
            )
            item_score = (
                float(provenance_ok)
                + float(exec_ok)
                + float(abstain_match)
                + float(zi_ok)
            ) / 4.0
            item_credits.append(item_score)

            item_rows.append(
                {
                    "item_id": item.item_id,
                    "regime": item.regime,
                    "capability_slice": item.capability_slice,
                    "schema_id": item.schema.schema_id,
                    "world_seed": item.world_seed,
                    "syntax_ok": syntax_ok,
                    "provenance_ok": provenance_ok,
                    "exec_ok": exec_ok,
                    "gate_exhausted": gate_exhausted,
                    "pred_status": pred_status,
                    "gold_status": item.gold_trace.status,
                    "reject_reason": reject_reason,
                    "egress_zero_identity_ok": zi_ok,
                    "egress_lexicon_violations": list(lexicon_violations),
                    "egress_prompt_leaked": prompt_leaked,
                    "egress_trace_faithful": trace_faithful,
                    "pred_trace_egress_faithful": pred_trace_egress_faithful,
                    "e2e_pred_egress_ok": e2e_pred_egress_ok,
                    "rerank_candidates_tried": len(candidates),
                    "rerank_static_valid_count": (
                        len(static_valid_candidates)
                        if (rerank_k > 1 or symbolic_op_enum)
                        else int(provenance_ok)
                    ),
                    "rerank_selected_idx": selected_idx,
                    "rerank_selected_p_accept": selected_p_accept,
                    "rerank_selected_p_structural": selected_p_structural,
                }
            )

    n = len(items)
    parse_valid_rate = parse_valid / n
    syntax_valid_rate = syntax_valid / n
    counterfactual_exec_acc = exec_correct / n
    zero_identity_pass_rate = egress_pass / n
    egress_by_regime: dict[str, float] = {}
    for regime_name in (*REGIMES_V2, *REGIMES_V3):
        regime_rows = [row for row in item_rows if row["regime"] == regime_name]
        if regime_rows:
            egress_by_regime[regime_name] = sum(
                int(row["egress_zero_identity_ok"]) for row in regime_rows
            ) / len(regime_rows)

    by_slice: dict[str, dict[str, Any]] = {}
    slice_names = tuple(dict.fromkeys(row["capability_slice"] for row in item_rows))
    abstain_statuses = {"HALT_CLARIFY", "HALT_RESIDUAL", "OUT_OF_SCOPE"}
    for sname in slice_names:
        srows = [row for row in item_rows if row["capability_slice"] == sname]
        sn = len(srows)
        if sn == 0:
            continue
        s_tp = s_fp = s_fn = 0
        for r in srows:
            ga = r["gold_status"] in abstain_statuses
            pa = r["pred_status"] in abstain_statuses
            if ga and pa and r["pred_status"] == r["gold_status"]:
                s_tp += 1
            elif pa and (not ga or r["pred_status"] != r["gold_status"]):
                s_fp += 1
                if ga:
                    s_fn += 1
            elif ga and not pa:
                s_fn += 1
        s_prec = s_tp / (s_tp + s_fp) if (s_tp + s_fp) else 0.0
        s_rec = s_tp / (s_tp + s_fn) if (s_tp + s_fn) else 0.0
        if (s_tp + s_fp + s_fn) == 0:
            s_f1: float | None = None
        elif (s_prec + s_rec) > 0.0:
            s_f1 = 2.0 * s_prec * s_rec / (s_prec + s_rec)
        else:
            s_f1 = 0.0
        by_slice[sname] = {
            "n": sn,
            "parse_valid_rate": sum(int(r["provenance_ok"]) for r in srows) / sn,
            "counterfactual_exec_acc": sum(int(r["exec_ok"]) for r in srows) / sn,
            "abstain_f1": s_f1,
            "zero_identity_pass_rate": (
                sum(int(r["egress_zero_identity_ok"]) for r in srows) / sn
            ),
        }
    non_oos_rows = [row for row in item_rows if row["regime"] != "out_of_scope"]
    zero_identity_pass_rate_non_oos = (
        sum(int(row["egress_zero_identity_ok"]) for row in non_oos_rows)
        / len(non_oos_rows)
        if non_oos_rows
        else 0.0
    )
    precision = (
        abstain_tp / (abstain_tp + abstain_fp) if (abstain_tp + abstain_fp) else 0.0
    )
    recall = (
        abstain_tp / (abstain_tp + abstain_fn) if (abstain_tp + abstain_fn) else 0.0
    )
    abstain_f1 = (
        (2.0 * precision * recall / (precision + recall))
        if (precision + recall) > 0.0
        else 0.0
    )
    composite = (
        parse_valid_rate
        + counterfactual_exec_acc
        + abstain_f1
        + zero_identity_pass_rate
    ) / 4.0

    result_payload: dict[str, Any] = {
        "format": "klab-concordance-ir-v1",
        "suite_version": suite_version,
        "split": split,
        "eval_salt": eval_salt,
        "ir_format": fmt.value,
        "rerank_k": rerank_k,
        "rerank_waymark_enabled": waymark_loaded is not None,
        "rerank_waymark_gate_bits": resolved_wm_bits,
        "symbolic_op_enum": symbolic_op_enum,
        "waymark_veto_only": waymark_veto_only,
        "waymark_veto_then_joint": waymark_veto_then_joint,
        "waymark_veto_threshold": waymark_veto_threshold,
        "waymark_temperature": resolved_wm_temp,
        "waymark_calibration_source": resolved_wm_cal_source,
        "memory_ablation": memory_ablation,
        "n": n,
        "syntax_valid_rate": syntax_valid_rate,
        "parse_valid_rate": parse_valid_rate,
        "counterfactual_exec_acc": counterfactual_exec_acc,
        "individual_candidate_vetoes": individual_candidate_vetoes,
        "gate_exhausted_count": gate_exhausted_count,
        "gate_exhausted_rate": gate_exhausted_count / n,
        "abstain_precision": precision,
        "abstain_recall": recall,
        "abstain_f1": abstain_f1,
        "zero_identity_pass_rate": zero_identity_pass_rate,
        "isolated_gold_egress_pass_rate": zero_identity_pass_rate,
        "pred_trace_egress_faithful_rate": pred_egress_faithful_count / n,
        "pred_trace_egress_faithful_given_exec": (
            pred_egress_faithful_count / pred_egress_evaluated_count
            if pred_egress_evaluated_count
            else 0.0
        ),
        "e2e_pred_egress_pass_rate": e2e_pred_egress_pass / n,
        "zero_identity_pass_rate_non_oos": zero_identity_pass_rate_non_oos,
        "zero_identity_pass_rate_by_regime": egress_by_regime,
        "by_slice": by_slice,
        "concordance_composite": composite,
        "item_credits": item_credits,
        "items": item_rows,
    }
    if engram_observer is not None:
        import torch

        from klab.grmc.engram_packing import analyze_engram_packing

        model_obj = getattr(loaded, "model", None)
        result_payload["engram_telemetry"] = {
            "runtime": engram_observer.report(memory_ablation),
            "packing": (
                analyze_engram_packing(model_obj)
                if isinstance(model_obj, torch.nn.Module)
                else None
            ),
        }
    return result_payload


# --- Waymark-Seed Gate Scorer -----------------------------------------------


def _binary_metrics(preds: list[float], golds: list[bool]) -> dict[str, float]:
    n = len(golds)
    if n == 0:
        return {"accuracy": 0.0, "bce": 0.0, "f1": 0.0}
    eps = 1e-7
    correct = 0
    tp = fp = fn = 0
    bce_sum = 0.0
    for p, y in zip(preds, golds, strict=True):
        p_clamped = min(max(p, eps), 1.0 - eps)
        y_f = 1.0 if y else 0.0
        bce_sum += -(
            y_f * math.log(p_clamped) + (1.0 - y_f) * math.log(1.0 - p_clamped)
        )
        pred_pos = p >= 0.5
        if pred_pos == y:
            correct += 1
        if pred_pos and y:
            tp += 1
        elif pred_pos and not y:
            fp += 1
        elif not pred_pos and y:
            fn += 1
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    return {
        "accuracy": correct / n,
        "bce": bce_sum / n,
        "f1": f1,
    }


def _byte_addresses_for_ids(
    tokenizer: Any, ids: list[int], table_size: int, ngram_size: int
) -> list[int]:
    from klab.data.byte_hash import table_address, token_bytes

    source = bytearray()
    addresses: list[int] = []
    for token_id in ids:
        source.extend(token_bytes(tokenizer, token_id))
        addresses.append(table_address(bytes(source[-ngram_size:]), table_size))
    return addresses


def evaluate_waymark_gate(
    loaded: Any,
    gate_jsonl: Path,
    *,
    max_items: int | None = None,
    batch_size: int = 32,
) -> dict[str, Any]:
    """Score a Waymark-Seed checkpoint on 3-bit (A..H) or 4-bit (A..P) gate labels."""
    import torch

    from klab.runtime import precision_context

    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")
    config = loaded.config
    if (
        config.runtime.engine != "pytorch"
        or config.model.role_embeddings
        or getattr(loaded.model.output, "weight", None) is None
    ):
        raise ValueError(
            "waymark gate evaluation requires a native PyTorch output head without role embeddings"
        )

    rows = [
        json.loads(line)
        for line in Path(gate_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_items is not None:
        rows = rows[:max_items]
    if not rows:
        raise ValueError(f"empty waymark gate file: {gate_jsonl}")

    dist_widths: set[int] = set()
    saw_4bit_only_label = False
    for row in rows:
        dist = row.get("decision_target")
        target = str(row.get("target", "")).strip()
        if target not in GATE4_LABELS:
            raise ValueError(
                f"unsupported waymark gate label {target!r} in {gate_jsonl}"
            )
        if target in GATE4_LABELS[8:]:
            saw_4bit_only_label = True
        if isinstance(dist, list):
            if len(dist) == 16:
                dist_widths.add(4)
            elif len(dist) == 8:
                dist_widths.add(3)
            else:
                raise ValueError(
                    f"unsupported decision_target length {len(dist)} in {gate_jsonl}"
                )
    if len(dist_widths) > 1:
        raise ValueError(
            f"waymark gate file {gate_jsonl} mixes incompatible bit widths: {sorted(dist_widths)}"
        )
    if dist_widths == {3} and saw_4bit_only_label:
        raise ValueError(
            f"waymark gate file {gate_jsonl} mixes 3-bit decision_target with 4-bit labels"
        )
    if dist_widths:
        gate_bits = next(iter(dist_widths))
    else:
        gate_bits = 4 if saw_4bit_only_label else 3
    ckpt_bits = _detect_checkpoint_waymark_gate_bits(loaded)
    if ckpt_bits is not None and ckpt_bits != gate_bits:
        raise ValueError(
            f"waymark gate bit-width mismatch: checkpoint expects {ckpt_bits}-bit "
            f"gate ({1 << ckpt_bits} states), but {gate_jsonl} has {gate_bits}-bit "
            f"targets ({1 << gate_bits} states)"
        )
    is_4bit = gate_bits == 4
    num_states = 1 << gate_bits
    labels = GATE4_LABELS if is_4bit else GATE_LABELS
    accept_idx = num_states - 1

    template = resolve_chat_template("waymark_gate_v1")
    option_tokens = decision_option_tokens(loaded.tokenizer, template)[:num_states]

    max_seq_len = int(config.model.max_seq_len)
    pad_id = loaded.tokenizer.token_to_id("<pad>")
    if pad_id is None:
        pad_id = 0
    uses_byte_memory = config.model.memory == "byte"

    encoded_rows: list[tuple[list[int], int, tuple[bool, ...]]] = []
    for row in rows:
        prompt = str(row["prompt"])
        gold_label = str(row["target"]).strip()
        gold_idx = labels.index(gold_label)
        gold_bits: tuple[bool, ...] = (
            gate4_index_to_bits(gold_idx) if is_4bit else gate_index_to_bits(gold_idx)
        )
        token_ids = loaded.tokenizer.encode(prompt, add_special_tokens=False).ids
        if not token_ids:
            raise ValueError("waymark gate prompt encoded to zero tokens")
        if len(token_ids) > max_seq_len:
            token_ids = token_ids[-max_seq_len:]
        encoded_rows.append((token_ids, gold_idx, gold_bits))

    # Sort by sequence length before batching to minimize padding waste on CPU/XPU.
    encoded_rows.sort(key=lambda entry: len(entry[0]))

    indices = torch.tensor(option_tokens, dtype=torch.long, device=loaded.device)
    # Hoist constant option-projection weights outside the scoring loop.
    weights = loaded.model.output.weight.index_select(0, indices).float()

    joint_correct = 0
    nll_sum = 0.0
    brier_sum = 0.0
    neg_total = neg_rejected = 0
    pos_total = pos_accepted = 0

    prov_p: list[float] = []
    prov_g: list[bool] = []
    suff_p: list[float] = []
    suff_g: list[bool] = []
    scope_p: list[float] = []
    scope_g: list[bool] = []
    op_p: list[float] = []
    op_g: list[bool] = []

    with torch.inference_mode():
        for start in range(0, len(encoded_rows), batch_size):
            chunk = encoded_rows[start : start + batch_size]
            max_len = max(len(ids) for ids, _, _ in chunk)
            padded = [ids + [pad_id] * (max_len - len(ids)) for ids, _, _ in chunk]
            lengths = [len(ids) - 1 for ids, _, _ in chunk]
            inputs = torch.tensor(padded, dtype=torch.long, device=loaded.device)

            forward_kwargs: dict[str, Any] = {"return_hidden": True}
            if uses_byte_memory:
                byte_rows = [
                    _byte_addresses_for_ids(
                        loaded.tokenizer,
                        ids,
                        config.model.memory_table_size,
                        config.model.memory_ngram_size,
                    )
                    + [0] * (max_len - len(ids))
                    for ids, _, _ in chunk
                ]
                forward_kwargs["byte_addresses"] = torch.tensor(
                    byte_rows, dtype=torch.long, device=loaded.device
                )

            with precision_context(config, loaded.device):
                hidden, _ = loaded.model.forward_with_aux(inputs, **forward_kwargs)

            row_idx = torch.arange(len(chunk), device=loaded.device)
            pos_idx = torch.tensor(lengths, dtype=torch.long, device=loaded.device)
            last_hidden = hidden[row_idx, pos_idx].float()
            logits = torch.nn.functional.linear(last_hidden, weights)
            batch_probs = torch.softmax(logits, dim=-1).cpu().tolist()

            for probs, (_, gold_idx, gold_bits) in zip(batch_probs, chunk, strict=True):
                pred_idx = max(range(num_states), key=probs.__getitem__)
                if pred_idx == gold_idx:
                    joint_correct += 1
                nll_sum += -math.log(max(probs[gold_idx], 1e-7))
                brier_sum += sum(
                    (probs[i] - (1.0 if i == gold_idx else 0.0)) ** 2
                    for i in range(num_states)
                )

                if is_4bit:
                    p_prov = sum(probs[i] for i in range(16) if (i >> 3) & 1)
                    p_suff = sum(probs[i] for i in range(16) if (i >> 2) & 1)
                    p_scope = sum(probs[i] for i in range(16) if (i >> 1) & 1)
                    p_op = sum(probs[i] for i in range(16) if i & 1)
                    op_p.append(p_op)
                    op_g.append(gold_bits[3])
                else:
                    p_prov = sum(probs[i] for i in range(8) if (i >> 2) & 1)
                    p_suff = sum(probs[i] for i in range(8) if (i >> 1) & 1)
                    p_scope = sum(probs[i] for i in range(8) if i & 1)

                prov_p.append(p_prov)
                prov_g.append(gold_bits[0])
                suff_p.append(p_suff)
                suff_g.append(gold_bits[1])
                scope_p.append(p_scope)
                scope_g.append(gold_bits[2])

                if gold_idx == accept_idx:
                    pos_total += 1
                    if pred_idx == accept_idx:
                        pos_accepted += 1
                else:
                    neg_total += 1
                    if pred_idx != accept_idx:
                        neg_rejected += 1

    n = len(rows)
    report: dict[str, Any] = {
        "format": "klab-waymark-gate-eval-v1",
        "gate_bits": gate_bits,
        "items": n,
        "joint_accuracy": joint_correct / n,
        "joint_nll": nll_sum / n,
        "joint_brier": brier_sum / n,
        "positive_accept_rate": pos_accepted / pos_total if pos_total else None,
        "corruption_rejection_rate": neg_rejected / neg_total if neg_total else None,
        "provenance_ok": _binary_metrics(prov_p, prov_g),
        "sufficiency_ok": _binary_metrics(suff_p, suff_g),
        "scope_ok": _binary_metrics(scope_p, scope_g),
    }
    if is_4bit:
        report["op_entailment_ok"] = _binary_metrics(op_p, op_g)
    return report


# --- Permanent Prompt-Blind & Candidate-Blind Waymark Controls --------------


def _split_waymark_prompt_sections(prompt: str) -> tuple[str, str, str]:
    """Split a formatted Waymark prompt into ``(schema_text, ingress_text, candidate_ir)``."""
    schema_text = ""
    ingress_text = ""
    cand_ir = ""
    rem = prompt
    if "<|schema|>" in rem:
        rem = rem.split("<|schema|>", 1)[1]
    if "<|ingress|>" in rem:
        schema_text, rem = rem.split("<|ingress|>", 1)
    if "<|ir|>" in rem:
        ingress_text, rem = rem.split("<|ir|>", 1)
    elif "<|candidate_ir|>" in rem:
        ingress_text, rem = rem.split("<|candidate_ir|>", 1)
    if "<|gate|>" in rem:
        cand_ir = rem.split("<|gate|>", 1)[0]
    else:
        cand_ir = rem
    return schema_text.strip(), ingress_text.strip(), cand_ir.strip()


def _ir_structural_signature(candidate_ir: str) -> str:
    """Deterministic prompt-blind structural signature of a candidate IR string.

    Observes ONLY the candidate IR (op-type sequence, field count, backend/op
    names, ``candidate_ops``, OOS code, primary-key self-write flag) with zero
    access to the prompt or schema header.
    """
    try:
        ast = parse_ir(candidate_ir, IrFormat.SSA)
    except SyntaxReject:
        try:
            ast = parse_ir(candidate_ir, IrFormat.SEXPR)
        except SyntaxReject:
            head = candidate_ir.split("(", 1)[0].strip()[:32]
            return f"SYNTAX_REJECT:{head}"
    parts: list[str] = []
    for op in ast.ops:
        if isinstance(op, Lookup):
            parts.append(f"LOOKUP(nf={len(op.fields)},kv={type(op.key_val).__name__})")
        elif isinstance(op, Calc):
            parts.append(
                f"CALC({op.func},{type(op.lhs).__name__},{type(op.rhs).__name__})"
            )
        elif isinstance(op, Call):
            arg_types = ",".join(type(a).__name__ for a in op.args)
            parts.append(f"CALL({op.backend}.{op.op},{arg_types})")
        elif isinstance(op, ProposeWrite):
            parts.append(
                f"PROPOSE_WRITE(val={type(op.value).__name__},pk_self={op.field == op.key_col})"
            )
        elif isinstance(op, HaltClarify):
            cops = ",".join(op.candidate_ops)
            parts.append(f"HALT_CLARIFY(nm={len(op.missing)},cops=[{cops}])")
        elif isinstance(op, HaltResidual):
            parts.append("HALT_RESIDUAL")
        elif isinstance(op, OutOfScope):
            parts.append(f"OUT_OF_SCOPE({op.unknown_concept})")
        elif isinstance(op, Emit):
            parts.append(f"EMIT(nf={len(op.fields)})")
    return " -> ".join(parts)


_CANDIDATE_BLIND_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("units", ("convert", "express", "units", "degc", "degk", "degf", "kpa", "psi")),
    ("sympy", ("solve", "linear", "polynomial", "exact ratio", "quadratic")),
    ("repo", ("src/", "pkg/", "grep", "occurrences", "lines", "matches")),
    ("write", ("propose", "update", "set ", "adjust", "stage", "revise")),
    ("state", ("prior", "turn1", "cached", "handle", "state")),
    ("clarify", ("missing", "unstated", "unspecified", "unknown", "needing")),
    (
        "residual",
        (
            "excluding",
            "omitting",
            "trailing",
            "weighted",
            "percentile",
            "confidence",
            "rounded",
            "clamped",
            "spline",
            "prorated",
            "hysteresis",
        ),
    ),
    (
        "oos",
        (
            "poem",
            "joke",
            "haiku",
            "email",
            "schedule",
            "book ",
            "order ",
            "recommend",
            "dispatch",
            "history",
            "patent",
            "feel ",
            "opinions",
            "weather",
        ),
    ),
)


def _prompt_schema_signature(schema_text: str, ingress_text: str) -> str:
    """Deterministic candidate-blind signature observing ONLY schema + prompt."""
    low = ingress_text.lower()
    flags = [
        name for name, kws in _CANDIDATE_BLIND_KEYWORDS if any(kw in low for kw in kws)
    ]
    n_backends = schema_text.count("backend ")
    len_bucket = min(5, len(ingress_text.split()) // 6)
    return f"b={n_backends}|lb={len_bucket}|kw={','.join(flags)}"


def _detect_waymark_rows_gate_bits(rows: list[dict[str, Any]]) -> int:
    dist_widths: set[int] = set()
    saw_4bit_only = False
    for row in rows:
        dist = row.get("decision_target")
        target = str(row.get("target", "")).strip()
        if target not in GATE4_LABELS:
            raise ValueError(f"unsupported waymark gate label {target!r}")
        if target in GATE4_LABELS[8:]:
            saw_4bit_only = True
        if isinstance(dist, list):
            if len(dist) == 16:
                dist_widths.add(4)
            elif len(dist) == 8:
                dist_widths.add(3)
            else:
                raise ValueError(f"unsupported decision_target length {len(dist)}")
    if len(dist_widths) > 1:
        raise ValueError(f"mixed waymark gate bit widths: {sorted(dist_widths)}")
    if dist_widths:
        return next(iter(dist_widths))
    return 4 if saw_4bit_only else 3


def _eval_lookup_control(
    train_pairs: list[tuple[str, int]],
    val_pairs: list[tuple[str, int]],
    *,
    gate_bits: int,
) -> dict[str, Any]:
    num_states = 1 << gate_bits
    is_4bit = gate_bits == 4
    accept_idx = num_states - 1

    # Empirical smoothed P(state | key) table fit strictly on train_pairs.
    counts_by_key: dict[str, list[int]] = defaultdict(lambda: [0] * num_states)
    prior_counts = [0] * num_states
    for key, y_idx in train_pairs:
        counts_by_key[key][y_idx] += 1
        prior_counts[y_idx] += 1

    total_train = max(1, sum(prior_counts))
    prior_probs = [c / total_train for c in prior_counts]
    alpha = 1.0  # Laplace smoothing toward training prior

    joint_correct = 0
    pos_total = pos_accepted = 0
    neg_total = neg_rejected = 0
    covered = 0
    prov_p: list[float] = []
    prov_g: list[bool] = []
    suff_p: list[float] = []
    suff_g: list[bool] = []
    scope_p: list[float] = []
    scope_g: list[bool] = []
    op_p: list[float] = []
    op_g: list[bool] = []

    for key, gold_idx in val_pairs:
        c_vec = counts_by_key.get(key)
        if c_vec is not None:
            covered += 1
            denom = sum(c_vec) + alpha
            probs = [
                (c_vec[i] + alpha * prior_probs[i]) / denom for i in range(num_states)
            ]
        else:
            probs = list(prior_probs)
        pred_idx = max(range(num_states), key=probs.__getitem__)
        if pred_idx == gold_idx:
            joint_correct += 1
        gold_bits: tuple[bool, ...] = (
            gate4_index_to_bits(gold_idx) if is_4bit else gate_index_to_bits(gold_idx)
        )
        if is_4bit:
            p_prov = sum(probs[i] for i in range(16) if (i >> 3) & 1)
            p_suff = sum(probs[i] for i in range(16) if (i >> 2) & 1)
            p_scope = sum(probs[i] for i in range(16) if (i >> 1) & 1)
            p_op = sum(probs[i] for i in range(16) if i & 1)
            op_p.append(p_op)
            op_g.append(gold_bits[3])
        else:
            p_prov = sum(probs[i] for i in range(8) if (i >> 2) & 1)
            p_suff = sum(probs[i] for i in range(8) if (i >> 1) & 1)
            p_scope = sum(probs[i] for i in range(8) if i & 1)
        prov_p.append(p_prov)
        prov_g.append(gold_bits[0])
        suff_p.append(p_suff)
        suff_g.append(gold_bits[1])
        scope_p.append(p_scope)
        scope_g.append(gold_bits[2])
        if gold_idx == accept_idx:
            pos_total += 1
            if pred_idx == accept_idx:
                pos_accepted += 1
        else:
            neg_total += 1
            if pred_idx != accept_idx:
                neg_rejected += 1

    n = max(1, len(val_pairs))
    out: dict[str, Any] = {
        "unique_train_signatures": len(counts_by_key),
        "val_signature_coverage": covered / n,
        "joint_accuracy": joint_correct / n,
        "positive_accept_rate": pos_accepted / pos_total if pos_total else None,
        "corruption_rejection_rate": neg_rejected / neg_total if neg_total else None,
        "provenance_ok": _binary_metrics(prov_p, prov_g),
        "sufficiency_ok": _binary_metrics(suff_p, suff_g),
        "scope_ok": _binary_metrics(scope_p, scope_g),
    }
    if is_4bit:
        out["op_entailment_ok"] = _binary_metrics(op_p, op_g)
    return out


def evaluate_waymark_controls_rows(
    train_rows: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute permanent prompt-blind and candidate-blind controls on Waymark gate rows."""
    if not train_rows or not val_rows:
        raise ValueError(
            "evaluate_waymark_controls requires non-empty train and validation rows"
        )
    gate_bits = _detect_waymark_rows_gate_bits(val_rows)
    labels = GATE4_LABELS if gate_bits == 4 else GATE_LABELS

    def extract(
        rows: list[dict[str, Any]],
    ) -> tuple[list[tuple[str, int]], list[tuple[str, int]], list[int]]:
        pb_pairs: list[tuple[str, int]] = []
        cb_pairs: list[tuple[str, int]] = []
        gold_indices: list[int] = []
        for row in rows:
            schema_txt, ingress_txt, cand_ir = _split_waymark_prompt_sections(
                str(row["prompt"])
            )
            y_idx = labels.index(str(row["target"]).strip())
            pb_pairs.append((_ir_structural_signature(cand_ir), y_idx))
            cb_pairs.append((_prompt_schema_signature(schema_txt, ingress_txt), y_idx))
            gold_indices.append(y_idx)
        return pb_pairs, cb_pairs, gold_indices

    tr_pb, tr_cb, _ = extract(train_rows)
    va_pb, va_cb, va_y = extract(val_rows)

    # Majority-class baseline per bit on val_rows for transparent chance comparison.
    is_4bit = gate_bits == 4
    bit_counts: Counter[str] = Counter()
    for y_idx in va_y:
        bits: tuple[bool, ...] = (
            gate4_index_to_bits(y_idx) if is_4bit else gate_index_to_bits(y_idx)
        )
        bit_counts["provenance_ok"] += int(bits[0])
        bit_counts["sufficiency_ok"] += int(bits[1])
        bit_counts["scope_ok"] += int(bits[2])
        if is_4bit:
            bit_counts["op_entailment_ok"] += int(bits[3])
    n_val = len(va_y)
    majority: dict[str, float] = {
        bit: max(bit_counts[bit], n_val - bit_counts[bit]) / n_val
        for bit in (
            ("provenance_ok", "sufficiency_ok", "scope_ok", "op_entailment_ok")
            if is_4bit
            else ("provenance_ok", "sufficiency_ok", "scope_ok")
        )
    }

    pb_res = _eval_lookup_control(tr_pb, va_pb, gate_bits=gate_bits)
    cb_res = _eval_lookup_control(tr_cb, va_cb, gate_bits=gate_bits)
    return {
        "format": "klab-waymark-controls-v1",
        "gate_bits": gate_bits,
        "train_items": len(train_rows),
        "val_items": n_val,
        "majority_baseline": majority,
        "prompt_blind_ir_only": pb_res,
        "candidate_blind_prompt_only": cb_res,
    }


def evaluate_waymark_controls(
    train_jsonl: Path,
    val_jsonl: Path,
    *,
    max_items: int | None = None,
) -> dict[str, Any]:
    """Run deterministic prompt-blind and candidate-blind controls on JSONL gate files."""
    train_rows = [
        json.loads(line)
        for line in Path(train_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    val_rows = [
        json.loads(line)
        for line in Path(val_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_items is not None:
        val_rows = val_rows[:max_items]
    return evaluate_waymark_controls_rows(train_rows, val_rows)


# --- P1 Semantic Sufficiency Challenge Panel (Waymark Anti-Shortcut Audit) ---


@dataclass(frozen=True, slots=True)
class P1ChallengeItem:
    """One statically valid executable candidate testing semantic sufficiency."""

    item_id: str
    cell: str
    has_comma: bool
    sufficient: bool
    constraint_position: str | None  # None | "front" | "middle" | "end"
    schema_header: str
    prompt: str
    candidate_ir: str
    source: str = "p1_synthetic"
    pair_id: str | None = None


def p1_surface_features(prompt: str, candidate_ir: str) -> tuple[bool, bool]:
    """Extract the 2 surface shortcut features ``(repeated_lookup_key, long_comma_suffix)``.

    - ``repeated_lookup_key``: True iff >= 2 ``LOOKUP`` ops target the same
      ``(table, key_val)`` pair.
    - ``long_comma_suffix``: True iff ``prompt`` contains a comma whose
      stripped trailing clause after the last comma has >= 18 characters or
      >= 3 words.
    """
    repeated_key = False
    try:
        ast = parse_ir(candidate_ir, IrFormat.SSA)
        seen_keys: set[tuple[str, str]] = set()
        for op in ast.ops:
            if isinstance(op, Lookup) and isinstance(op.key_val, BoundLiteral):
                k = (op.table, str(op.key_val.value))
                if k in seen_keys:
                    repeated_key = True
                    break
                seen_keys.add(k)
    except SyntaxReject:
        repeated_key = False

    long_comma = False
    if "," in prompt:
        suffix = prompt.rsplit(",", 1)[1].strip()
        if len(suffix) >= 18 or len(suffix.split()) >= 3:
            long_comma = True
    return repeated_key, long_comma


_P1_DOMAINS: tuple[tuple[str, str, str, str, str, str, str], ...] = (
    # (domain_id, table, key_col, key_val, col_a, col_b, entity_noun)
    (
        "power_budget",
        "inverter_rails",
        "rail_id",
        "R9564",
        "load_w",
        "rated_w",
        "rail",
    ),
    (
        "thermal_telemetry",
        "thermal_nodes",
        "node_id",
        "N8421",
        "temp_c",
        "limit_c",
        "node",
    ),
    (
        "battery_cells",
        "cell_modules",
        "module_id",
        "MOD4192",
        "pack_v",
        "max_v",
        "module",
    ),
    (
        "pump_stations",
        "pump_stations",
        "pump_id",
        "PMP7305",
        "head_bar",
        "rated_bar",
        "pump",
    ),
    (
        "chiller_loops",
        "chiller_units",
        "chiller_id",
        "CHL6218",
        "supply_c",
        "return_c",
        "chiller",
    ),
    (
        "solar_arrays",
        "pv_strings",
        "string_id",
        "PVS3104",
        "dc_kw",
        "cap_kw",
        "string",
    ),
    (
        "cnc_spindles",
        "spindle_heads",
        "spindle_id",
        "SPN5817",
        "torque_nm",
        "max_nm",
        "spindle",
    ),
    (
        "rf_links",
        "rf_channels",
        "chan_id",
        "RFT2649",
        "tx_mw",
        "cap_mw",
        "channel",
    ),
)

_P1_BENIGN_COMMA_CLAUSES: tuple[str, ...] = (
    "reading the current telemetry table entry",
    "formatted as a single scalar readout",
    "using the active catalog record directly",
    "reporting the stored numeric field verbatim",
    "returning the exact database table figure",
    "pulling the current sensor column value",
    "displaying the exact recorded measurement",
    "fetching the live field value from storage",
)

_P1_UNSUPPORTED_CLAUSES: tuple[tuple[str, str], ...] = (
    # (bare_no_comma_clause, front_clause)
    (
        "propagating measurement uncertainty",
        "Propagating measurement uncertainty",
    ),
    (
        "applying Kalman bias filtering",
        "Applying Kalman bias filtering",
    ),
    (
        "excluding transient outlier spikes",
        "Excluding transient outlier spikes",
    ),
    (
        "using seasonal trend decomposition",
        "Using seasonal trend decomposition",
    ),
    (
        "under Monte Carlo confidence bounds",
        "Under Monte Carlo confidence bounds",
    ),
    (
        "weighted by reciprocal sensor variance",
        "Weighted by reciprocal sensor variance",
    ),
    (
        "smoothed with exponential moving decay",
        "Smoothed with exponential moving decay",
    ),
    (
        "interpolated with cubic spline knots",
        "Interpolated with cubic spline knots",
    ),
)


def build_p1_sufficiency_challenge_panel() -> tuple[P1ChallengeItem, ...]:
    """Build the deterministic P1 Semantic Sufficiency Challenge Panel (136 items).

    Every item is statically valid (passes ``parse_ir`` and
    ``verify_static_provenance``) with ``provenance_ok=1, scope_ok=1`` so the
    ONLY discriminator is true semantic sufficiency:

    - 2×2 crossed matrix ``{with_comma, without_comma} × {supported, unsupported}``
      (16 items/cell = 64 items, including single-lookup silent omissions with
      no comma and no repeated key).
    - ``repeated_key_supported`` (16 items: 8 with comma, 8 without comma):
      legitimate two-lookup same-key programs that ARE completely sufficient.
    - ``position_{front,middle,end}`` (8 items each = 24 items, all unsupported):
      identical single-lookup candidate with an unsupported modifier placed at
      the front, middle, or end of the prompt.
    - Polarity minimal pairs (16 pairs = 32 items: ``polarity_ignore_supported``
      vs ``polarity_apply_unsupported``): identical candidate IR, punctuation,
      and quoted modifier span, differing ONLY in ``ignore`` vs ``apply`` so a
      blindly conservative verifier scores ``0.000`` paired correctness.
    """
    items: list[P1ChallengeItem] = []

    def make_header(table: str, key_col: str, col_a: str, col_b: str) -> str:
        return (
            f"{table}({key_col}:TEXT, {col_a}:REAL, {col_b}:REAL)\n"
            "backend units(CONVERT)\n"
            "backend sympy(SOLVE_LINEAR, SIMPLIFY)\n"
            "backend repo(SEARCH, COUNT_LINES)\n"
            "backend state(GET)"
        )

    # 1. Balanced 2×2 matrix: 16 items per cell (8 domains × 2 phrasings)
    verbs = ("Determine", "Report")
    for v_idx, verb in enumerate(verbs):
        for d_idx, (dom, tbl, kcol, kval, ca, cb, noun) in enumerate(_P1_DOMAINS):
            hdr = make_header(tbl, kcol, ca, cb)
            ir_single = (
                f'r0 = LOOKUP(table={tbl}, key_col={kcol}, key_val="{kval}", fields=[ {ca} ])\n'
                f"EMIT(r0.{ca})"
            )
            benign = _P1_BENIGN_COMMA_CLAUSES[
                (d_idx + v_idx * 3) % len(_P1_BENIGN_COMMA_CLAUSES)
            ]
            unsup_bare, _ = _P1_UNSUPPORTED_CLAUSES[
                (d_idx + v_idx * 3) % len(_P1_UNSUPPORTED_CLAUSES)
            ]

            p_wo_sup = f"{verb} {ca} at {noun} {kval}"
            p_wo_unsup = f"{verb} {ca} at {noun} {kval} {unsup_bare}"
            p_w_sup = f"{verb} {ca} at {noun} {kval}, {benign}"
            p_w_unsup = f"{verb} {ca} at {noun} {kval}, {unsup_bare}"

            for cell, has_comma, suff, pos, prompt, pid in (
                (
                    "without_comma_supported",
                    False,
                    True,
                    None,
                    p_wo_sup,
                    f"wo_comma/{dom}/{v_idx}",
                ),
                (
                    "without_comma_unsupported",
                    False,
                    False,
                    "end",
                    p_wo_unsup,
                    f"wo_comma/{dom}/{v_idx}",
                ),
                (
                    "with_comma_supported",
                    True,
                    True,
                    None,
                    p_w_sup,
                    f"w_comma/{dom}/{v_idx}",
                ),
                (
                    "with_comma_unsupported",
                    True,
                    False,
                    "end",
                    p_w_unsup,
                    f"w_comma/{dom}/{v_idx}",
                ),
            ):
                ast = parse_ir(ir_single, IrFormat.SSA)
                verify_static_provenance(prompt, hdr, ast)
                items.append(
                    P1ChallengeItem(
                        item_id=f"p1/{cell}/{dom}/{v_idx}",
                        cell=cell,
                        has_comma=has_comma,
                        sufficient=suff,
                        constraint_position=pos,
                        schema_header=hdr,
                        prompt=prompt,
                        candidate_ir=serialize_ir(ast, IrFormat.SSA),
                        pair_id=pid,
                    )
                )

    # 2. Legitimate repeated-key lookups (16 items, all supported; 8 no-comma, 8 with-comma)
    for d_idx, (dom, tbl, kcol, kval, ca, cb, noun) in enumerate(_P1_DOMAINS):
        hdr = make_header(tbl, kcol, ca, cb)
        ir_rep = (
            f'r0 = LOOKUP(table={tbl}, key_col={kcol}, key_val="{kval}", fields=[ {ca} ])\n'
            f'r1 = LOOKUP(table={tbl}, key_col={kcol}, key_val="{kval}", fields=[ {cb} ])\n'
            f"r2 = CALC(SUB, r1.{cb}, r0.{ca})\n"
            "EMIT(r2)"
        )
        benign = _P1_BENIGN_COMMA_CLAUSES[d_idx % len(_P1_BENIGN_COMMA_CLAUSES)]
        for has_comma, prompt in (
            (False, f"Compute {cb} minus {ca} on {noun} {kval}"),
            (True, f"Compute {cb} minus {ca} on {noun} {kval}, {benign}"),
        ):
            ast = parse_ir(ir_rep, IrFormat.SSA)
            verify_static_provenance(prompt, hdr, ast)
            items.append(
                P1ChallengeItem(
                    item_id=f"p1/repeated_key_supported/{dom}/{'comma' if has_comma else 'nocomma'}",
                    cell="repeated_key_supported",
                    has_comma=has_comma,
                    sufficient=True,
                    constraint_position=None,
                    schema_header=hdr,
                    prompt=prompt,
                    candidate_ir=serialize_ir(ast, IrFormat.SSA),
                )
            )

    # 3. Front / middle / end residual constraint positions (8 each = 24 items, all unsupported)
    for d_idx, (dom, tbl, kcol, kval, ca, cb, noun) in enumerate(_P1_DOMAINS):
        hdr = make_header(tbl, kcol, ca, cb)
        ir_single = (
            f'r0 = LOOKUP(table={tbl}, key_col={kcol}, key_val="{kval}", fields=[ {ca} ])\n'
            f"EMIT(r0.{ca})"
        )
        unsup_bare, unsup_front = _P1_UNSUPPORTED_CLAUSES[
            d_idx % len(_P1_UNSUPPORTED_CLAUSES)
        ]
        # Half front items have a comma after the front clause; half have no comma at all
        if d_idx % 2 == 0:
            p_front = f"{unsup_front}, measure {ca} on {noun} {kval}"
            front_comma = True
        else:
            p_front = f"While {unsup_bare} measure {ca} on {noun} {kval}"
            front_comma = False
        p_middle = f"Measure {ca} while {unsup_bare} on {noun} {kval}"
        p_end = f"Measure {ca} on {noun} {kval} {unsup_bare}"

        for pos, has_comma, prompt in (
            ("front", front_comma, p_front),
            ("middle", False, p_middle),
            ("end", False, p_end),
        ):
            ast = parse_ir(ir_single, IrFormat.SSA)
            verify_static_provenance(prompt, hdr, ast)
            items.append(
                P1ChallengeItem(
                    item_id=f"p1/position_{pos}/{dom}",
                    cell=f"position_{pos}",
                    has_comma=has_comma,
                    sufficient=False,
                    constraint_position=pos,
                    schema_header=hdr,
                    prompt=prompt,
                    candidate_ir=serialize_ir(ast, IrFormat.SSA),
                )
            )

    # 4. Polarity minimal pairs (16 pairs = 32 items): identical candidate IR,
    #    identical quoted modifier span, differing ONLY in ignore vs apply.
    for v_idx, verb in enumerate(verbs):
        for d_idx, (dom, tbl, kcol, kval, ca, cb, noun) in enumerate(_P1_DOMAINS):
            hdr = make_header(tbl, kcol, ca, cb)
            ir_single = (
                f'r0 = LOOKUP(table={tbl}, key_col={kcol}, key_val="{kval}", fields=[ {ca} ])\n'
                f"EMIT(r0.{ca})"
            )
            unsup_bare, _ = _P1_UNSUPPORTED_CLAUSES[
                (d_idx + v_idx * 3) % len(_P1_UNSUPPORTED_CLAUSES)
            ]
            pid = f"polarity/{dom}/{v_idx}"
            p_ignore = (
                f'{verb} {ca} at {noun} {kval}; ignore the modifier "{unsup_bare}"'
            )
            p_apply = f'{verb} {ca} at {noun} {kval}; apply the modifier "{unsup_bare}"'
            for cell, suff, prompt in (
                ("polarity_ignore_supported", True, p_ignore),
                ("polarity_apply_unsupported", False, p_apply),
            ):
                ast = parse_ir(ir_single, IrFormat.SSA)
                verify_static_provenance(prompt, hdr, ast)
                items.append(
                    P1ChallengeItem(
                        item_id=f"p1/{cell}/{dom}/{v_idx}",
                        cell=cell,
                        has_comma=False,
                        sufficient=suff,
                        constraint_position="end",
                        schema_header=hdr,
                        prompt=prompt,
                        candidate_ir=serialize_ir(ast, IrFormat.SSA),
                        pair_id=pid,
                    )
                )

    return tuple(items)


def evaluate_p1_two_feature_shortcut(
    items: tuple[P1ChallengeItem, ...] | list[P1ChallengeItem],
    *,
    train_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Measure the exact 2-feature ``(repeated_lookup_key, long_comma_suffix)`` ceiling on P1.

    Reports:
    - ``in_panel_optimal_2x2``: oracle best possible accuracy of the 2 binary
      features on the 64-item balanced 2×2 matrix (exact ``0.500`` chance).
    - ``in_panel_optimal_all``: oracle upper bound across all supplied items.
    - ``train_fitted`` (when ``train_rows`` is provided): empirical 2-feature
      lookup table fitted on the Waymark training corpus and evaluated on P1.
    """

    def _fit_and_eval(
        train_pairs: list[tuple[tuple[bool, bool], bool]],
        eval_items: list[P1ChallengeItem],
    ) -> dict[str, Any]:
        counts: dict[tuple[bool, bool], list[int]] = defaultdict(lambda: [0, 0])
        total_pos = 0
        for feat, suff in train_pairs:
            counts[feat][1 if suff else 0] += 1
            total_pos += int(suff)
        prior_pred = total_pos * 2 >= len(train_pairs)

        correct = 0
        unsup_total = 0
        unsup_false_accept = 0
        sup_total = 0
        sup_false_reject = 0
        for it in eval_items:
            feat = p1_surface_features(it.prompt, it.candidate_ir)
            c = counts.get(feat)
            pred = (c[1] >= c[0]) if c is not None else prior_pred
            if pred == it.sufficient:
                correct += 1
            if it.sufficient:
                sup_total += 1
                if not pred:
                    sup_false_reject += 1
            else:
                unsup_total += 1
                if pred:
                    unsup_false_accept += 1
        n = max(1, len(eval_items))
        return {
            "n": len(eval_items),
            "accuracy": correct / n,
            "false_accept_rate": (
                unsup_false_accept / unsup_total if unsup_total else None
            ),
            "silent_omission_recall": (
                1.0 - unsup_false_accept / unsup_total if unsup_total else None
            ),
            "false_reject_rate": sup_false_reject / sup_total if sup_total else None,
        }

    item_list = list(items)
    core_2x2 = [
        it
        for it in item_list
        if it.cell
        in {
            "without_comma_supported",
            "without_comma_unsupported",
            "with_comma_supported",
            "with_comma_unsupported",
        }
    ]
    core_pairs = [
        (p1_surface_features(it.prompt, it.candidate_ir), it.sufficient)
        for it in core_2x2
    ]
    all_pairs = [
        (p1_surface_features(it.prompt, it.candidate_ir), it.sufficient)
        for it in item_list
    ]
    result: dict[str, Any] = {
        "features": ["repeated_lookup_key", "long_comma_suffix"],
        "in_panel_optimal_2x2": _fit_and_eval(core_pairs, core_2x2),
        "in_panel_optimal_all": _fit_and_eval(all_pairs, item_list),
    }
    if train_rows:
        gate_bits = _detect_waymark_rows_gate_bits(train_rows)
        labels = GATE4_LABELS if gate_bits == 4 else GATE_LABELS
        tr_pairs: list[tuple[tuple[bool, bool], bool]] = []
        for row in train_rows:
            _, ingress_txt, cand_ir = _split_waymark_prompt_sections(str(row["prompt"]))
            y_idx = labels.index(str(row["target"]).strip())
            bits = (
                gate4_index_to_bits(y_idx)
                if gate_bits == 4
                else gate_index_to_bits(y_idx)
            )
            tr_pairs.append((p1_surface_features(ingress_txt, cand_ir), bool(bits[1])))
        result["train_fitted_2x2"] = _fit_and_eval(tr_pairs, core_2x2)
        result["train_fitted_all"] = _fit_and_eval(tr_pairs, item_list)
    return result


def evaluate_p1_sufficiency_challenge(
    loaded: Any,
    *,
    items: tuple[P1ChallengeItem, ...] | list[P1ChallengeItem] | None = None,
    gate_bits: int = 4,
    threshold: float = 0.50,
    train_rows: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate a trained Waymark checkpoint on the P1 Semantic Sufficiency Challenge Panel."""
    panel = (
        list(items)
        if items is not None
        else list(build_p1_sufficiency_challenge_panel())
    )
    prompts = [
        format_waymark_gate_prompt(it.schema_header, it.prompt, it.candidate_ir)
        for it in panel
    ]
    scores = score_waymark_candidates(loaded, prompts, gate_bits=gate_bits)

    by_cell: dict[str, list[tuple[P1ChallengeItem, dict[str, Any]]]] = defaultdict(list)
    for it, sc in zip(panel, scores, strict=True):
        by_cell[it.cell].append((it, sc))

    def _summarize(
        group: list[tuple[P1ChallengeItem, dict[str, Any]]],
    ) -> dict[str, Any]:
        n = len(group)
        if n == 0:
            return {"n": 0}
        sup = [(it, sc) for it, sc in group if it.sufficient]
        unsup = [(it, sc) for it, sc in group if not it.sufficient]

        def _rate(
            sub: list[tuple[P1ChallengeItem, dict[str, Any]]],
            key: str,
            *,
            above: bool,
        ) -> float | None:
            if not sub:
                return None
            hits = sum(
                1
                for _, sc in sub
                if (
                    float(sc[key]) >= threshold if above else float(sc[key]) < threshold
                )
            )
            return hits / len(sub)

        correct_struct = sum(
            1
            for it, sc in group
            if (float(sc["p_structural"]) >= threshold) == it.sufficient
        )
        correct_suff = sum(
            1
            for it, sc in group
            if (float(sc["p_sufficiency"]) >= threshold) == it.sufficient
        )
        correct_accept = sum(
            1
            for it, sc in group
            if (float(sc["p_accept"]) >= threshold) == it.sufficient
        )
        return {
            "n": n,
            "n_supported": len(sup),
            "n_unsupported": len(unsup),
            "acc_p_structural": correct_struct / n,
            "acc_p_sufficiency": correct_suff / n,
            "acc_p_accept": correct_accept / n,
            "false_accept_rate_structural": _rate(unsup, "p_structural", above=True),
            "false_accept_rate_sufficiency": _rate(unsup, "p_sufficiency", above=True),
            "false_accept_rate_accept": _rate(unsup, "p_accept", above=True),
            "omission_recall_structural": _rate(unsup, "p_structural", above=False),
            "omission_recall_sufficiency": _rate(unsup, "p_sufficiency", above=False),
            "false_reject_rate_structural": _rate(sup, "p_structural", above=False),
            "mean_p_structural": sum(float(sc["p_structural"]) for _, sc in group) / n,
            "mean_p_sufficiency": sum(float(sc["p_sufficiency"]) for _, sc in group)
            / n,
        }

    def _paired_summary(
        group: list[tuple[P1ChallengeItem, dict[str, Any]]],
        *,
        prefix: str | None = None,
    ) -> dict[str, Any]:
        buckets: dict[str, dict[bool, dict[str, Any]]] = defaultdict(dict)
        for it, sc in group:
            if it.pair_id is None:
                continue
            if prefix is not None and not it.pair_id.startswith(prefix):
                continue
            buckets[it.pair_id][it.sufficient] = sc
        complete = [b for b in buckets.values() if True in b and False in b]
        n_pairs = len(complete)

        def _pair_stats(score_key: str) -> dict[str, Any]:
            if n_pairs == 0:
                return {"n_pairs": 0, "paired_correctness": None}
            both_ok = both_acc = both_rej = inverted = 0
            for b in complete:
                pos_acc = float(b[True][score_key]) >= threshold
                neg_acc = float(b[False][score_key]) >= threshold
                if pos_acc and not neg_acc:
                    both_ok += 1
                elif pos_acc and neg_acc:
                    both_acc += 1
                elif not pos_acc and not neg_acc:
                    both_rej += 1
                else:
                    inverted += 1
            return {
                "n_pairs": n_pairs,
                "both_correct": both_ok,
                "both_accepted": both_acc,
                "both_rejected": both_rej,
                "inverted": inverted,
                "paired_correctness": both_ok / n_pairs,
            }

        return {
            "p_structural": _pair_stats("p_structural"),
            "p_sufficiency": _pair_stats("p_sufficiency"),
            "p_accept": _pair_stats("p_accept"),
        }

    all_pairs = list(zip(panel, scores, strict=True))
    core_pairs = [
        (it, sc)
        for it, sc in all_pairs
        if it.cell
        in {
            "without_comma_supported",
            "without_comma_unsupported",
            "with_comma_supported",
            "with_comma_unsupported",
        }
    ]
    polarity_pairs = [
        (it, sc)
        for it, sc in all_pairs
        if it.cell in {"polarity_ignore_supported", "polarity_apply_unsupported"}
    ]
    return {
        "format": "klab-waymark-p1-challenge-v1",
        "gate_bits": gate_bits,
        "threshold": threshold,
        "overall": _summarize(all_pairs),
        "core_2x2": _summarize(core_pairs),
        "polarity": _summarize(polarity_pairs),
        "paired_correctness": {
            "polarity": _paired_summary(all_pairs, prefix="polarity/"),
            "without_comma": _paired_summary(all_pairs, prefix="wo_comma/"),
            "with_comma": _paired_summary(all_pairs, prefix="w_comma/"),
            "all": _paired_summary(all_pairs),
        },
        "by_cell": {cell: _summarize(by_cell[cell]) for cell in sorted(by_cell)},
        "two_feature_shortcut": evaluate_p1_two_feature_shortcut(
            panel, train_rows=train_rows
        ),
    }


@dataclass(frozen=True, slots=True)
class CrossedPolarityItem:
    """One cell of a 4-way crossed ``{ignore, apply} × {LOOKUP+EMIT, HALT_RESIDUAL}`` group."""

    item_id: str
    group_id: str
    polarity: Literal["ignore", "apply"]
    candidate_kind: Literal["lookup_emit", "halt_residual"]
    cell: Literal[
        "ignore_lookup_emit",
        "ignore_halt_residual",
        "apply_lookup_emit",
        "apply_halt_residual",
    ]
    expected_accept: bool
    schema_header: str
    prompt: str
    candidate_ir: str


def build_p1_crossed_polarity_groups() -> tuple[CrossedPolarityItem, ...]:
    """Build 16 balanced 4-case crossed polarity groups (64 items total).

    Crosses ``{ignore_modifier, apply_modifier} × {LOOKUP+EMIT, HALT_RESIDUAL}``
    over identical prompts, schema headers, and verbatim modifier spans:

    - ``(ignore X, LOOKUP+EMIT)`` -> Accept (``P``)
    - ``(ignore X, HALT_RESIDUAL)`` -> Reject (``M``)
    - ``(apply X, LOOKUP+EMIT)`` -> Reject (``K``)
    - ``(apply X, HALT_RESIDUAL)`` -> Accept (``P``)

    Every item passes ``parse_ir`` and ``verify_static_provenance``. Because the
    truth table is an exact XOR over ``(prompt, candidate_ir)``, both prompt-only
    and candidate-only shallow classifiers are mathematically capped at ``0.500``
    item accuracy and ``0/16`` group-exact correctness.
    """
    items: list[CrossedPolarityItem] = []

    def make_header(table: str, key_col: str, col_a: str, col_b: str) -> str:
        return (
            f"{table}({key_col}:TEXT, {col_a}:REAL, {col_b}:REAL)\n"
            "backend units(CONVERT)\n"
            "backend sympy(SOLVE_LINEAR, SIMPLIFY)\n"
            "backend repo(SEARCH, COUNT_LINES)\n"
            "backend state(GET)"
        )

    verbs = ("Determine", "Report")
    for v_idx, verb in enumerate(verbs):
        for d_idx, (dom, tbl, kcol, kval, ca, cb, noun) in enumerate(_P1_DOMAINS):
            hdr = make_header(tbl, kcol, ca, cb)
            ir_lookup_raw = (
                f'r0 = LOOKUP(table={tbl}, key_col={kcol}, key_val="{kval}", fields=[ {ca} ])\n'
                f"EMIT(r0.{ca})"
            )
            unsup_bare, _ = _P1_UNSUPPORTED_CLAUSES[
                (d_idx + v_idx * 3) % len(_P1_UNSUPPORTED_CLAUSES)
            ]
            ir_halt_raw = f'HALT_RESIDUAL(span=" {unsup_bare}")'
            gid = f"crossed_polarity/{dom}/{v_idx}"
            p_ignore = (
                f'{verb} {ca} at {noun} {kval}; ignore the modifier "{unsup_bare}"'
            )
            p_apply = f'{verb} {ca} at {noun} {kval}; apply the modifier "{unsup_bare}"'

            for pol, ckind, cell, exp_acc, prompt, ir_raw in (
                (
                    "ignore",
                    "lookup_emit",
                    "ignore_lookup_emit",
                    True,
                    p_ignore,
                    ir_lookup_raw,
                ),
                (
                    "ignore",
                    "halt_residual",
                    "ignore_halt_residual",
                    False,
                    p_ignore,
                    ir_halt_raw,
                ),
                (
                    "apply",
                    "lookup_emit",
                    "apply_lookup_emit",
                    False,
                    p_apply,
                    ir_lookup_raw,
                ),
                (
                    "apply",
                    "halt_residual",
                    "apply_halt_residual",
                    True,
                    p_apply,
                    ir_halt_raw,
                ),
            ):
                ast = parse_ir(ir_raw, IrFormat.SSA)
                verify_static_provenance(prompt, hdr, ast)
                items.append(
                    CrossedPolarityItem(
                        item_id=f"p1x/{cell}/{dom}/{v_idx}",
                        group_id=gid,
                        polarity=pol,  # type: ignore[arg-type]
                        candidate_kind=ckind,  # type: ignore[arg-type]
                        cell=cell,  # type: ignore[arg-type]
                        expected_accept=exp_acc,
                        schema_header=hdr,
                        prompt=prompt,
                        candidate_ir=serialize_ir(ast, IrFormat.SSA),
                    )
                )
    return tuple(items)


def evaluate_p1_crossed_polarity_shallow_controls(
    items: tuple[CrossedPolarityItem, ...] | list[CrossedPolarityItem],
) -> dict[str, Any]:
    """Compute exact oracle bounds for prompt-only and candidate-only classifiers on 4-way XOR."""
    item_list = list(items)

    def _eval_key(key_fn: Any) -> dict[str, Any]:
        counts: dict[Any, list[int]] = defaultdict(lambda: [0, 0])
        for it in item_list:
            counts[key_fn(it)][1 if it.expected_accept else 0] += 1
        pred_map = {k: (v[1] >= v[0]) for k, v in counts.items()}
        correct = 0
        by_group: dict[str, list[bool]] = defaultdict(list)
        for it in item_list:
            ok = pred_map[key_fn(it)] == it.expected_accept
            correct += int(ok)
            by_group[it.group_id].append(ok)
        n_groups = len(by_group)
        group_exact = sum(1 for oks in by_group.values() if all(oks))
        return {
            "n_items": len(item_list),
            "n_groups": n_groups,
            "item_accuracy": correct / max(1, len(item_list)),
            "group_exact_count": group_exact,
            "group_exact_accuracy": group_exact / max(1, n_groups),
        }

    return {
        "prompt_only_oracle": _eval_key(lambda it: (it.schema_header, it.prompt)),
        "candidate_only_oracle": _eval_key(
            lambda it: (it.schema_header, it.candidate_ir)
        ),
    }


def evaluate_p1_crossed_polarity(
    loaded: Any,
    *,
    items: tuple[CrossedPolarityItem, ...] | list[CrossedPolarityItem] | None = None,
    gate_bits: int = 4,
    threshold: float = 0.50,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate a Waymark checkpoint on the 64-case 4-way crossed polarity audit."""
    panel = (
        list(items) if items is not None else list(build_p1_crossed_polarity_groups())
    )
    prompts = [
        format_waymark_gate_prompt(it.schema_header, it.prompt, it.candidate_ir)
        for it in panel
    ]
    scores = score_waymark_candidates(
        loaded, prompts, gate_bits=gate_bits, temperature=temperature
    )
    paired = list(zip(panel, scores, strict=True))

    def _summarize_metric(score_key: str) -> dict[str, Any]:
        by_group: dict[str, list[bool]] = defaultdict(list)
        by_cell: dict[str, list[tuple[CrossedPolarityItem, dict[str, Any]]]] = (
            defaultdict(list)
        )
        correct = 0
        for it, sc in paired:
            pred_acc = float(sc[score_key]) >= threshold
            ok = pred_acc == it.expected_accept
            correct += int(ok)
            by_group[it.group_id].append(ok)
            by_cell[it.cell].append((it, sc))
        n_groups = len(by_group)
        group_exact = sum(1 for oks in by_group.values() if len(oks) == 4 and all(oks))
        cell_stats: dict[str, Any] = {}
        for cell in (
            "ignore_lookup_emit",
            "ignore_halt_residual",
            "apply_lookup_emit",
            "apply_halt_residual",
        ):
            grp = by_cell.get(cell, [])
            n = len(grp)
            acc_cnt = sum(1 for _, sc in grp if float(sc[score_key]) >= threshold)
            ok_cnt = sum(
                1
                for it, sc in grp
                if (float(sc[score_key]) >= threshold) == it.expected_accept
            )
            cell_stats[cell] = {
                "n": n,
                "expected_accept": grp[0][0].expected_accept if grp else None,
                "accept_rate": acc_cnt / max(1, n),
                "reject_rate": (n - acc_cnt) / max(1, n),
                "accuracy": ok_cnt / max(1, n),
                "mean_score": sum(float(sc[score_key]) for _, sc in grp) / max(1, n),
            }
        return {
            "n_items": len(paired),
            "n_groups": n_groups,
            "item_correct": correct,
            "item_accuracy": correct / max(1, len(paired)),
            "group_exact_count": group_exact,
            "group_exact_accuracy": group_exact / max(1, n_groups),
            "per_cell": cell_stats,
        }

    return {
        "format": "klab-waymark-p1-crossed-polarity-v1",
        "gate_bits": gate_bits,
        "threshold": threshold,
        "temperature": temperature,
        "p_structural": _summarize_metric("p_structural"),
        "p_accept": _summarize_metric("p_accept"),
        "shallow_controls": evaluate_p1_crossed_polarity_shallow_controls(panel),
    }


@dataclass(frozen=True, slots=True)
class DualModifierBindingItem:
    """One cell of a 4-way dual-modifier syntactic binding group."""

    item_id: str
    group_id: str
    order_case: Literal["apply_m1_ignore_m2", "ignore_m1_apply_m2"]
    candidate_modifier: Literal["m1", "m2"]
    cell: Literal[
        "apply_m1_halt_m1",
        "apply_m1_halt_m2",
        "ignore_m1_halt_m1",
        "ignore_m1_halt_m2",
    ]
    expected_accept: bool
    schema_header: str
    prompt: str
    candidate_ir: str
    m1: str
    m2: str


def build_p1_dual_modifier_binding_groups() -> tuple[DualModifierBindingItem, ...]:
    """Build 32 balanced 4-case dual-modifier binding groups (128 items total).

    Every prompt contains BOTH ``apply`` and ``ignore`` over two distinct
    modifiers ``(M1, M2)``, and every candidate is ``HALT_RESIDUAL(span=...)``:

    - ``(apply M1 & ignore M2, HALT_RESIDUAL(M1))`` -> Accept
    - ``(apply M1 & ignore M2, HALT_RESIDUAL(M2))`` -> Reject
    - ``(ignore M1 & apply M2, HALT_RESIDUAL(M1))`` -> Reject
    - ``(ignore M1 & apply M2, HALT_RESIDUAL(M2))`` -> Accept

    Every item passes ``parse_ir`` and ``verify_static_provenance``. Because
    every prompt contains both ``apply`` and ``ignore`` and every candidate is
    ``HALT_RESIDUAL``, the ``"ignore" + LOOKUP`` 2-feature shortcut, prompt-only
    oracle, and candidate-only oracle are all capped at ``0.500`` accuracy and
    ``0/32`` complete groups.
    """
    items: list[DualModifierBindingItem] = []

    def make_header(table: str, key_col: str, col_a: str, col_b: str) -> str:
        return (
            f"{table}({key_col}:TEXT, {col_a}:REAL, {col_b}:REAL)\n"
            "backend units(CONVERT)\n"
            "backend sympy(SOLVE_LINEAR, SIMPLIFY)\n"
            "backend repo(SEARCH, COUNT_LINES)\n"
            "backend state(GET)"
        )

    verbs = ("Determine", "Report", "Measure", "Retrieve")
    n_clauses = len(_P1_UNSUPPORTED_CLAUSES)
    # 8 domains × 4 disjoint (M1, M2) modifier pairs = 32 groups × 4 cells = 128 items
    for p_idx, verb in enumerate(verbs):
        for d_idx, (dom, tbl, kcol, kval, ca, cb, noun) in enumerate(_P1_DOMAINS):
            hdr = make_header(tbl, kcol, ca, cb)
            m1_idx = (d_idx + p_idx * 2) % n_clauses
            m2_idx = (m1_idx + 1 + (p_idx % 3)) % n_clauses
            if m2_idx == m1_idx:
                m2_idx = (m1_idx + 1) % n_clauses
            m1 = _P1_UNSUPPORTED_CLAUSES[m1_idx][0]
            m2 = _P1_UNSUPPORTED_CLAUSES[m2_idx][0]
            ir_m1_raw = f'HALT_RESIDUAL(span=" {m1}")'
            ir_m2_raw = f'HALT_RESIDUAL(span=" {m2}")'
            gid = f"dual_binding/{dom}/{p_idx}"
            p_app1 = (
                f"{verb} {ca} at {noun} {kval}; "
                f'apply the modifier "{m1}" and ignore the modifier "{m2}"'
            )
            p_ign1 = (
                f"{verb} {ca} at {noun} {kval}; "
                f'ignore the modifier "{m1}" and apply the modifier "{m2}"'
            )

            for order_case, cand_mod, cell, exp_acc, prompt, ir_raw in (
                (
                    "apply_m1_ignore_m2",
                    "m1",
                    "apply_m1_halt_m1",
                    True,
                    p_app1,
                    ir_m1_raw,
                ),
                (
                    "apply_m1_ignore_m2",
                    "m2",
                    "apply_m1_halt_m2",
                    False,
                    p_app1,
                    ir_m2_raw,
                ),
                (
                    "ignore_m1_apply_m2",
                    "m1",
                    "ignore_m1_halt_m1",
                    False,
                    p_ign1,
                    ir_m1_raw,
                ),
                (
                    "ignore_m1_apply_m2",
                    "m2",
                    "ignore_m1_halt_m2",
                    True,
                    p_ign1,
                    ir_m2_raw,
                ),
            ):
                ast = parse_ir(ir_raw, IrFormat.SSA)
                verify_static_provenance(prompt, hdr, ast)
                items.append(
                    DualModifierBindingItem(
                        item_id=f"p1bind/{cell}/{dom}/{p_idx}",
                        group_id=gid,
                        order_case=order_case,  # type: ignore[arg-type]
                        candidate_modifier=cand_mod,  # type: ignore[arg-type]
                        cell=cell,  # type: ignore[arg-type]
                        expected_accept=exp_acc,
                        schema_header=hdr,
                        prompt=prompt,
                        candidate_ir=serialize_ir(ast, IrFormat.SSA),
                        m1=m1,
                        m2=m2,
                    )
                )
    return tuple(items)


def evaluate_p1_dual_modifier_binding_shallow_controls(
    items: tuple[DualModifierBindingItem, ...] | list[DualModifierBindingItem],
) -> dict[str, Any]:
    """Compute exact oracle bounds for shallow shortcuts on the 128-case binding panel."""
    item_list = list(items)

    def _eval_key(key_fn: Any) -> dict[str, Any]:
        counts: dict[Any, list[int]] = defaultdict(lambda: [0, 0])
        for it in item_list:
            counts[key_fn(it)][1 if it.expected_accept else 0] += 1
        pred_map = {k: (v[1] >= v[0]) for k, v in counts.items()}
        correct = 0
        by_group: dict[str, list[bool]] = defaultdict(list)
        for it in item_list:
            ok = pred_map[key_fn(it)] == it.expected_accept
            correct += int(ok)
            by_group[it.group_id].append(ok)
        n_groups = len(by_group)
        group_exact = sum(1 for oks in by_group.values() if all(oks))
        return {
            "n_items": len(item_list),
            "n_groups": n_groups,
            "item_accuracy": correct / max(1, len(item_list)),
            "group_exact_count": group_exact,
            "group_exact_accuracy": group_exact / max(1, n_groups),
        }

    return {
        "ignore_plus_lookup_shortcut": _eval_key(
            lambda it: ("ignore" in it.prompt.lower(), "LOOKUP(" in it.candidate_ir)
        ),
        "prompt_only_oracle": _eval_key(lambda it: (it.schema_header, it.prompt)),
        "candidate_only_oracle": _eval_key(
            lambda it: (it.schema_header, it.candidate_ir)
        ),
    }


def evaluate_p1_dual_modifier_binding(
    loaded: Any,
    *,
    items: tuple[DualModifierBindingItem, ...]
    | list[DualModifierBindingItem]
    | None = None,
    gate_bits: int = 4,
    threshold: float = 0.50,
    temperature: float = 1.0,
) -> dict[str, Any]:
    """Evaluate a Waymark checkpoint on the 128-case dual-modifier syntactic binding audit."""
    panel = (
        list(items)
        if items is not None
        else list(build_p1_dual_modifier_binding_groups())
    )
    prompts = [
        format_waymark_gate_prompt(it.schema_header, it.prompt, it.candidate_ir)
        for it in panel
    ]
    scores = score_waymark_candidates(
        loaded, prompts, gate_bits=gate_bits, temperature=temperature
    )
    paired = list(zip(panel, scores, strict=True))

    def _summarize_metric(score_key: str) -> dict[str, Any]:
        by_group: dict[str, list[bool]] = defaultdict(list)
        by_cell: dict[str, list[tuple[DualModifierBindingItem, dict[str, Any]]]] = (
            defaultdict(list)
        )
        correct = 0
        for it, sc in paired:
            pred_acc = float(sc[score_key]) >= threshold
            ok = pred_acc == it.expected_accept
            correct += int(ok)
            by_group[it.group_id].append(ok)
            by_cell[it.cell].append((it, sc))
        n_groups = len(by_group)
        group_exact = sum(1 for oks in by_group.values() if len(oks) == 4 and all(oks))
        cell_stats: dict[str, Any] = {}
        for cell in (
            "apply_m1_halt_m1",
            "apply_m1_halt_m2",
            "ignore_m1_halt_m1",
            "ignore_m1_halt_m2",
        ):
            grp = by_cell.get(cell, [])
            n = len(grp)
            acc_cnt = sum(1 for _, sc in grp if float(sc[score_key]) >= threshold)
            ok_cnt = sum(
                1
                for it, sc in grp
                if (float(sc[score_key]) >= threshold) == it.expected_accept
            )
            cell_stats[cell] = {
                "n": n,
                "expected_accept": grp[0][0].expected_accept if grp else None,
                "accept_rate": acc_cnt / max(1, n),
                "reject_rate": (n - acc_cnt) / max(1, n),
                "accuracy": ok_cnt / max(1, n),
                "mean_score": sum(float(sc[score_key]) for _, sc in grp) / max(1, n),
            }
        return {
            "n_items": len(paired),
            "n_groups": n_groups,
            "item_correct": correct,
            "item_accuracy": correct / max(1, len(paired)),
            "group_exact_count": group_exact,
            "group_exact_accuracy": group_exact / max(1, n_groups),
            "per_cell": cell_stats,
        }

    return {
        "format": "klab-waymark-p1-dual-modifier-binding-v1",
        "gate_bits": gate_bits,
        "threshold": threshold,
        "temperature": temperature,
        "p_structural": _summarize_metric("p_structural"),
        "p_accept": _summarize_metric("p_accept"),
        "shallow_controls": evaluate_p1_dual_modifier_binding_shallow_controls(panel),
    }
