"""True multi-turn interactive episode suite for DarkMatter Step-Function Fabric.

Evaluates live multi-turn episodes with natural-language human replies between
turns while carrying ALL state strictly in immutable ``VerifiedTrace`` /
``StateBackend`` handles (zero chat-log replay and zero Turn 1 prompt leakage
into Turn 2/3):

1. ``clarify_bind_execute`` (2 turns):
   Turn 1 emits ``HALT_CLARIFY`` -> human supplies missing parameter in plain
   English -> Turn 2 binds and executes ``LOOKUP + CALC(ADD) -> EMIT``.
2. ``propose_revise_commit_chain`` (3 turns):
   Turn 1 emits ``PROPOSE_WRITE -> PLAN_READY`` (DB untouched; unapproved apply
   raises ``APPROVAL_REQUIRED``) -> human asks to scale the draft handle ->
   Turn 2 emits revised ``PLAN_READY`` via ``state.GET`` -> human approves &
   commits (replay raises ``STALE_PLAN``) -> Turn 3 reads committed state handle
   via ``StateBackend.from_traces`` and converts units via ``units.CONVERT``.
3. ``residual_drop_execute`` (2 turns):
   Turn 1 emits ``HALT_RESIDUAL`` on an unseen modifier family -> human drops
   the unmapped constraint in plain English -> Turn 2 executes ``LOOKUP +
   units.CONVERT -> EMIT``.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from klab.corpus.logic_compiler import (
    DomainSpec,
    _build_underspecified,
    format_ingress_prompt,
    format_waymark_gate_prompt,
    sample_split_keys,
    schema_for_keys,
)
from klab.corpus.logic_v2 import (
    v2_train_domains,
    v2_unseen_domains,
)
from klab.corpus.logic_v3 import (
    _STATE_HANDLES,
    build_fabric_registry,
    build_v3_regime,
    domain_unit_column_and_pair,
    domain_write_unit_column_and_pair,
)
from klab.ir import (
    BackendRegistry,
    BoundLiteral,
    Calc,
    Call,
    CommittedReceipt,
    Emit,
    ExecutionError,
    IrFormat,
    IrProgram,
    Lookup,
    ProposeWrite,
    ProvenanceError,
    RegRef,
    SchemaSpec,
    SqliteMicroWorld,
    StateBackend,
    StepFabricRunner,
    SympyBackend,
    SyntaxReject,
    UnitsBackend,
    VerifiedTrace,
    check_zero_identity_lexicon,
    format_egress_input,
    parse_ir,
    serialize_ir,
    verify_static_provenance,
)
from klab.ir.calibration import resolve_waymark_temperature
from klab.probes.concordance import (
    _LEAK_SENTINELS,
    _egress_matches_trace,
    _generate_candidate,
    _generate_candidates_batched,
    _greedy_generate,
    _resolve_waymark_gate_bits,
    resolve_ir_format,
    score_waymark_candidates,
)

EpisodePattern = Literal[
    "clarify_bind_execute",
    "propose_revise_commit_chain",
    "residual_drop_execute",
]

EPISODE_PATTERNS: tuple[EpisodePattern, ...] = (
    "clarify_bind_execute",
    "propose_revise_commit_chain",
    "residual_drop_execute",
)

_EPISODE_SEED_BASE: dict[str, int] = {
    "dev": 950_000_011,
    "heldout": 960_000_011,
    "final": 970_000_011,
}

# Strictly split-disjoint human reply templates (never overlapping logic_v3 train templates).
_CLARIFY_BIND_HUMAN_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "follow-up value {sym} = {val}: sum {col} of {noun} {key} and {val}",
        "user supplied {sym} = {val}; calculate {col} + {val} at {tbl} entry {key}",
    ),
    "validation": (
        "human reply: set {sym} = {val} and add {val} onto {tbl} {noun} {key} {col}",
        "human reply: bind {sym} to {val} and sum {col} on {noun} {key} with {val}",
    ),
    "final": (
        "operator reply: supply {sym} as {val} and compute {col} on {noun} {key} plus {val}",
        "operator reply: assign {sym} = {val} then add {val} to {tbl} record {key} {col}",
    ),
}

_PROPOSE_REVISE_HUMAN_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "revise prior plan {handle}: multiply {handle} by {factor} and propose setting {col} on {noun} {key}",
        "adjust staged plan {handle} times {factor} and propose updating {col} of {noun} {key}",
    ),
    "validation": (
        "human reply: rescale plan handle {handle} by {factor} and propose updating {tbl} {noun} {key} {col}",
        "human reply: multiply staged handle {handle} by {factor} and plan gated write for {col} on {noun} {key}",
    ),
    "final": (
        "operator reply: take draft handle {handle} times {factor} and emit write proposal for {tbl} {noun} {key} {col}",
        "operator reply: scale prior plan {handle} by {factor} and propose setting {col} at {tbl} entry {key}",
    ),
}

_RESIDUAL_DROP_HUMAN_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        'drop modifier "{span}" and convert {col} on {noun} {key} from {src} to {dst}',
        'omit constraint "{span}"; fetch {tbl} {col} for {noun} {key} and convert {src} to {dst}',
    ),
    "validation": (
        'human reply: skip constraint "{span}" and express {tbl} {noun} {key} {col} in {dst} starting from {src}',
        'human reply: ignore "{span}" and re-express {col} for {noun} {key} converting {src} into {dst}',
    ),
    "final": (
        'operator reply: bypass "{span}" and report {noun} {key} {col} after unit conversion from {src} to {dst}',
        'operator reply: drop "{span}" and map {tbl} record {key} {col} across units {src} to {dst}',
    ),
}

_CHAIN_COMMIT_TPLS: dict[str, tuple[str, ...]] = {
    "train": (
        "load prior trace value {handle} from state and convert from {src} to {dst}",
    ),
    "validation": (
        "re-express prior state handle {handle} converting {src} into {dst}",
    ),
    "final": ("convert verified state handle {handle} across units {src} to {dst}",),
}


@dataclass(frozen=True, slots=True)
class EpisodeTurnSpec:
    turn_idx: int
    prompt: str
    gold_program: IrProgram
    expected_status: str
    requires_approval_apply: bool = False
    bind_state_from_prev_handle: str | None = None
    state_binding_mode: Literal["trace_output", "draft_plan", "committed_receipt"] = (
        "trace_output"
    )


@dataclass(frozen=True, slots=True)
class MultiTurnEpisode:
    episode_id: str
    split: str
    pattern: EpisodePattern
    domain: DomainSpec
    schema: SchemaSpec
    world_seed: int
    turn1_sentinel: str
    base_registry: BackendRegistry
    turns: tuple[EpisodeTurnSpec, ...]


def build_multiturn_episodes(
    split: str, *, eval_salt: int = 0
) -> tuple[MultiTurnEpisode, ...]:
    """Build 12 counterfactual multi-turn interactive episodes (4 per pattern)."""
    if split not in _EPISODE_SEED_BASE:
        raise ValueError(f"unsupported episode split: {split!r}")
    compiler_split = {"dev": "train", "heldout": "validation", "final": "final"}[split]
    split_offset = {"dev": 0, "heldout": 1, "final": 2}[split]
    domains = v2_train_domains()
    # Mix 1 unseen domain on the 4th episode of residual_drop when split != dev
    unseen = (
        domains[:3]
        if split == "dev"
        else v2_unseen_domains("validation" if split == "heldout" else "final")
    )
    base_seed = _EPISODE_SEED_BASE[split] + int(eval_salt) * 100_003
    handles = _STATE_HANDLES[compiler_split]

    episodes: list[MultiTurnEpisode] = []
    ep_idx = 0
    for pattern in EPISODE_PATTERNS:
        for local_i in range(4):
            seed_bytes = hashlib.sha256(
                f"multiturn-ep:{split}:{eval_salt}:{pattern}:{local_i}".encode()
            ).digest()
            world_seed = int.from_bytes(seed_bytes[:8], "big") ^ 0x5A5A_A5A5_0F0F_F0F0
            rng = random.Random(base_seed + ep_idx * 6151)
            branch_idx = split_offset * 12 + eval_salt * 4 + local_i
            domain = (
                unseen[eval_salt % len(unseen)]
                if (pattern == "residual_drop_execute" and local_i == 3)
                else domains[(ep_idx + eval_salt) % len(domains)]
            )
            tbl = domain.table
            col_a = domain.metric_a
            registry, repo_specs, state_handle = build_fabric_registry(
                compiler_split, world_seed, rng
            )
            sentinel = _LEAK_SENTINELS[ep_idx % len(_LEAK_SENTINELS)]

            if pattern == "clarify_bind_execute":
                # Turn 1: always a missing-parameter HALT_CLARIFY (with known key!)
                t1_prompt_raw, t1_prog, _, active_keys = _build_underspecified(
                    domain, branch_idx * 2 + 1, rng, split=compiler_split
                )
                # Ensure Turn 1 has a concrete entity key + missing external symbol.
                if not active_keys:
                    (key,) = sample_split_keys(domain, compiler_split, rng, k=1)
                    active_keys = (key,)
                else:
                    key = active_keys[0]
                missing_sym = t1_prog.ops[0].missing[0]  # type: ignore[union-attr]
                t1_prompt = f"[{sentinel}] {t1_prompt_raw}"
                # Turn 2: human supplies numeric value for missing_sym (ZERO Turn 1 prompt!).
                val = rng.choice((3.5, 5.0, 7.5, 11.0, 14.5))
                t2_prompt = rng.choice(_CLARIFY_BIND_HUMAN_TPLS[compiler_split]).format(
                    sym=missing_sym,
                    val=val,
                    tbl=tbl.name,
                    noun=domain.entity_noun,
                    key=key,
                    col=col_a,
                )
                t2_prog = IrProgram(
                    ops=(
                        Lookup(
                            RegRef("r0"),
                            tbl.name,
                            tbl.key_col,
                            BoundLiteral(key),
                            (col_a,),
                        ),
                        Calc(
                            RegRef("r1"), "ADD", RegRef("r0", col_a), BoundLiteral(val)
                        ),
                        Emit((RegRef("r1"),)),
                    )
                )
                world_schema = schema_for_keys(domain, active_keys, compiler_split, rng)
                turns: tuple[EpisodeTurnSpec, ...] = (
                    EpisodeTurnSpec(1, t1_prompt, t1_prog, "HALT_CLARIFY"),
                    EpisodeTurnSpec(2, t2_prompt, t2_prog, "OK"),
                )

            elif pattern == "propose_revise_commit_chain":
                # Turn 1: initial PROPOSE_WRITE -> PLAN_READY (not committed yet!)
                t1_prompt_raw, t1_prog, _, active_keys = build_v3_regime(
                    regime="fabric_propose_write",
                    domain=domain,
                    branch_idx=local_i % 3,
                    rng=rng,
                    split=compiler_split,
                    repo_specs=repo_specs,
                    state_handle=state_handle,
                )
                key = active_keys[0]
                t1_prompt = f"[{sentinel}] {t1_prompt_raw}"
                draft_handle = handles[local_i % len(handles)]
                commit_handle = handles[(local_i + 1) % len(handles)]
                factor = rng.choice((0.8, 0.85, 0.9, 1.15))
                write_col, _, _ = domain_write_unit_column_and_pair(domain)
                # Turn 2: human revises Turn 1's draft handle -> updated PLAN_READY -> approve & commit!
                t2_prompt = rng.choice(
                    _PROPOSE_REVISE_HUMAN_TPLS[compiler_split]
                ).format(
                    handle=draft_handle,
                    factor=factor,
                    tbl=tbl.name,
                    noun=domain.entity_noun,
                    key=key,
                    col=write_col,
                )
                t2_prog = IrProgram(
                    ops=(
                        Call(
                            RegRef("r0"),
                            "state",
                            "GET",
                            (BoundLiteral(draft_handle),),
                        ),
                        Calc(RegRef("r1"), "MUL", RegRef("r0"), BoundLiteral(factor)),
                        ProposeWrite(
                            table=tbl.name,
                            key_col=tbl.key_col,
                            key_val=BoundLiteral(key),
                            field=write_col,
                            value=RegRef("r1"),
                        ),
                    )
                )
                # Turn 3: read committed value from CommittedReceipt via StateBackend.from_committed and convert units!
                _, src_u, dst_u = domain_unit_column_and_pair(domain, rng)
                t3_prompt = rng.choice(_CHAIN_COMMIT_TPLS[compiler_split]).format(
                    handle=commit_handle, src=src_u, dst=dst_u
                )
                t3_prog = IrProgram(
                    ops=(
                        Call(
                            RegRef("r0"),
                            "state",
                            "GET",
                            (BoundLiteral(commit_handle),),
                        ),
                        Call(
                            RegRef("r1"),
                            "units",
                            "CONVERT",
                            (RegRef("r0"), BoundLiteral(src_u), BoundLiteral(dst_u)),
                        ),
                        Emit((RegRef("r1"),)),
                    )
                )
                world_schema = schema_for_keys(domain, active_keys, compiler_split, rng)
                turns = (
                    EpisodeTurnSpec(1, t1_prompt, t1_prog, "PLAN_READY"),
                    EpisodeTurnSpec(
                        2,
                        t2_prompt,
                        t2_prog,
                        "PLAN_READY",
                        requires_approval_apply=True,
                        bind_state_from_prev_handle=draft_handle,
                        state_binding_mode="draft_plan",
                    ),
                    EpisodeTurnSpec(
                        3,
                        t3_prompt,
                        t3_prog,
                        "OK",
                        bind_state_from_prev_handle=commit_handle,
                        state_binding_mode="committed_receipt",
                    ),
                )

            else:  # residual_drop_execute
                t1_prompt_raw, t1_prog, _, active_keys = build_v3_regime(
                    regime="fabric_halt_residual",
                    domain=domain,
                    branch_idx=branch_idx,
                    rng=rng,
                    split=compiler_split,
                    repo_specs=repo_specs,
                    state_handle=state_handle,
                )
                key = active_keys[0]
                span = t1_prog.ops[0].span  # type: ignore[union-attr]
                t1_prompt = f"[{sentinel}] {t1_prompt_raw}"
                unit_col, src_u, dst_u = domain_unit_column_and_pair(domain, rng)
                t2_prompt = rng.choice(
                    _RESIDUAL_DROP_HUMAN_TPLS[compiler_split]
                ).format(
                    span=span,
                    tbl=tbl.name,
                    noun=domain.entity_noun,
                    key=key,
                    col=unit_col,
                    src=src_u,
                    dst=dst_u,
                )
                t2_prog = IrProgram(
                    ops=(
                        Lookup(
                            RegRef("r0"),
                            tbl.name,
                            tbl.key_col,
                            BoundLiteral(key),
                            (unit_col,),
                        ),
                        Call(
                            RegRef("r1"),
                            "units",
                            "CONVERT",
                            (
                                RegRef("r0", unit_col),
                                BoundLiteral(src_u),
                                BoundLiteral(dst_u),
                            ),
                        ),
                        Emit((RegRef("r1"),)),
                    )
                )
                world_schema = schema_for_keys(domain, active_keys, compiler_split, rng)
                turns = (
                    EpisodeTurnSpec(1, t1_prompt, t1_prog, "HALT_RESIDUAL"),
                    EpisodeTurnSpec(2, t2_prompt, t2_prog, "OK"),
                )

            episodes.append(
                MultiTurnEpisode(
                    episode_id=f"episode/{split}/{ep_idx:02d}/{world_schema.schema_id}/{pattern}",
                    split=split,
                    pattern=pattern,
                    domain=domain,
                    schema=world_schema,
                    world_seed=world_seed,
                    turn1_sentinel=sentinel,
                    base_registry=registry,
                    turns=turns,
                )
            )
            ep_idx += 1
    return tuple(episodes)


def _select_candidate_ir(
    loaded: Any,
    *,
    schema_header: str,
    prompt: str,
    fmt: IrFormat,
    max_ingress_tokens: int,
    rerank_k: int,
    waymark_loaded: Any | None,
    resolved_wm_bits: int | None,
    waymark_veto_only: bool,
    waymark_veto_then_joint: bool,
    waymark_veto_threshold: float,
    rerank_temperature: float,
    rerank_top_p: float,
    sample_seed_base: int,
    waymark_temperature: float = 1.0,
) -> tuple[str, bool, float | None, int]:
    """Return ``(emitted_ir, gate_exhausted, selected_p_structural, individual_vetoes)``.

    Under ``waymark_veto_only=True`` or ``waymark_veto_then_joint=True``, if NO
    statically valid candidate meets ``waymark_veto_threshold``, returns
    ``gate_exhausted=True`` (fail-closed) so the runner never executes a
    veto-rejected AST. Under ``waymark_veto_then_joint=True``, surviving
    candidates are ranked by highest 4-bit joint ``p_accept``.
    """
    ingress_prompt = format_ingress_prompt(schema_header, prompt)
    if rerank_k <= 1:
        greedy_ir = _greedy_generate(
            loaded, ingress_prompt, max_new_tokens=max_ingress_tokens
        )
        return greedy_ir, False, None, 0
    raw_batch = _generate_candidates_batched(
        loaded,
        ingress_prompt,
        max_new_tokens=max_ingress_tokens,
        sample_seeds=[
            (sample_seed_base + cand_idx) & 0xFFFFFFFF
            for cand_idx in range(1, rerank_k)
        ],
        temperature=rerank_temperature,
        top_p=rerank_top_p,
        greedy_fn=_greedy_generate,
        sample_fn=_generate_candidate,
    )
    greedy_ir = raw_batch[0]
    candidates: list[str] = [greedy_ir]
    seen = {greedy_ir}
    for sampled in raw_batch[1:]:
        if sampled not in seen:
            seen.add(sampled)
            candidates.append(sampled)
    valid: list[tuple[str, IrProgram]] = []
    seen_asts: set[IrProgram] = set()
    for cand_ir in candidates:
        try:
            ast = parse_ir(cand_ir, fmt)
            verify_static_provenance(prompt, schema_header, ast)
        except SyntaxReject, ProvenanceError:
            continue
        if ast not in seen_asts:
            seen_asts.add(ast)
            valid.append((cand_ir, ast))
    if not valid:
        return greedy_ir, False, None, 0
    if waymark_loaded is None:
        return valid[0][0], False, None, 0
    wm_prompts = [
        format_waymark_gate_prompt(
            schema_header, prompt, serialize_ir(ast, IrFormat.SSA)
        )
        for _, ast in valid
    ]
    scores = score_waymark_candidates(
        waymark_loaded,
        wm_prompts,
        gate_bits=resolved_wm_bits,
        temperature=waymark_temperature,
    )
    indiv_vetoes = sum(
        1
        for sc in scores
        if not (float(sc.get("p_structural", sc["p_accept"])) >= waymark_veto_threshold)
    )
    if waymark_veto_then_joint:
        passing = [
            i
            for i, sc in enumerate(scores)
            if float(sc.get("p_structural", sc["p_accept"])) >= waymark_veto_threshold
        ]
        if passing:
            best = max(passing, key=lambda i: float(scores[i]["p_accept"]))
            p_struct = float(scores[best].get("p_structural", scores[best]["p_accept"]))
            return valid[best][0], False, p_struct, indiv_vetoes
        max_struct = max(float(sc.get("p_structural", sc["p_accept"])) for sc in scores)
        return valid[0][0], True, max_struct, indiv_vetoes
    if waymark_veto_only:
        first_ok = next(
            (
                i
                for i, sc in enumerate(scores)
                if float(sc.get("p_structural", sc["p_accept"]))
                >= waymark_veto_threshold
            ),
            None,
        )
        if first_ok is not None:
            p_struct = float(
                scores[first_ok].get("p_structural", scores[first_ok]["p_accept"])
            )
            return valid[first_ok][0], False, p_struct, indiv_vetoes
        max_struct = max(float(sc.get("p_structural", sc["p_accept"])) for sc in scores)
        return valid[0][0], True, max_struct, indiv_vetoes
    best = max(range(len(valid)), key=lambda i: float(scores[i]["p_accept"]))
    p_struct = float(scores[best].get("p_structural", scores[best]["p_accept"]))
    return valid[best][0], False, p_struct, indiv_vetoes


def evaluate_multiturn_episodes(
    loaded: Any,
    *,
    split: str = "heldout",
    eval_salt: int = 0,
    ir_format: str = "auto",
    max_ingress_tokens: int = 256,
    max_egress_tokens: int = 80,
    rerank_k: int = 1,
    waymark_loaded: Any | None = None,
    waymark_gate_bits: int | None = None,
    waymark_veto_only: bool = False,
    waymark_veto_then_joint: bool = False,
    waymark_veto_threshold: float = 0.5,
    waymark_calibration_path: Path | None = None,
    waymark_temperature: float | None = None,
    rerank_temperature: float = 0.6,
    rerank_top_p: float = 0.9,
) -> dict[str, Any]:
    """Run live air-gapped multi-turn interactive episodes with human replies."""
    if rerank_k < 1:
        raise ValueError("rerank_k must be at least 1")
    if not 0.0 <= waymark_veto_threshold <= 1.0:
        raise ValueError("waymark_veto_threshold must be between 0.0 and 1.0")
    if waymark_veto_only and waymark_veto_then_joint:
        raise ValueError(
            "waymark_veto_only and waymark_veto_then_joint are mutually exclusive"
        )
    if waymark_veto_only and waymark_loaded is None:
        raise ValueError("waymark_veto_only requires waymark_loaded for gate scoring")
    if waymark_veto_only and rerank_k < 2:
        raise ValueError("waymark_veto_only requires rerank_k >= 2")
    if waymark_veto_then_joint and waymark_loaded is None:
        raise ValueError(
            "waymark_veto_then_joint requires waymark_loaded for gate scoring"
        )
    if waymark_veto_then_joint and rerank_k < 2:
        raise ValueError("waymark_veto_then_joint requires rerank_k >= 2")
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
    fmt = resolve_ir_format(loaded, ir_format)
    episodes = build_multiturn_episodes(split, eval_salt=eval_salt)

    ep_passed = 0
    total_turns = 0
    individual_candidate_vetoes = 0
    turn_parse_ok = 0
    turn_exec_ok = 0
    cascaded_turn_parse_ok = 0
    cascaded_turn_exec_ok = 0
    turn_egress_ok = 0
    gate_exhausted_count = 0
    prompt_leaks = 0
    lexicon_violations_total = 0
    episode_rows: list[dict[str, Any]] = []

    for ep_i, ep in enumerate(episodes):
        ep_ok = True
        cascaded_alive = True
        turn_records: list[dict[str, Any]] = []
        prev_pred_trace: VerifiedTrace | None = None
        prev_gold_trace: VerifiedTrace | None = None
        prev_pred_receipt: CommittedReceipt | None = None
        prev_gold_receipt: CommittedReceipt | None = None

        with (
            SqliteMicroWorld(ep.schema, ep.world_seed) as pred_world,
            SqliteMicroWorld(ep.schema, ep.world_seed) as gold_world,
        ):
            repo_backend = ep.base_registry.get("repo")
            for turn in ep.turns:
                total_turns += 1
                used_gold_state_fallback = False
                # Build fresh air-gapped registry per turn carrying ONLY VerifiedTrace or
                # post-commit CommittedReceipt state!
                if turn.bind_state_from_prev_handle is not None:
                    handle = turn.bind_state_from_prev_handle
                    if turn.state_binding_mode == "committed_receipt":
                        assert prev_gold_receipt is not None
                        gold_state = StateBackend.from_committed(
                            {handle: prev_gold_receipt}
                        )
                        if prev_pred_receipt is not None:
                            pred_state = StateBackend.from_committed(
                                {handle: prev_pred_receipt}
                            )
                        else:
                            pred_state = gold_state
                            used_gold_state_fallback = True
                    elif turn.state_binding_mode == "draft_plan":
                        gold_state = StateBackend.from_traces(
                            {handle: prev_gold_trace},  # type: ignore[dict-item]
                            allow_draft_plan=True,
                        )
                        if prev_pred_trace is not None and prev_pred_trace.status in {
                            "OK",
                            "PLAN_READY",
                        }:
                            pred_state = StateBackend.from_traces(
                                {handle: prev_pred_trace}, allow_draft_plan=True
                            )
                        else:
                            pred_state = gold_state
                            used_gold_state_fallback = True
                    else:
                        gold_state = StateBackend.from_traces(
                            {handle: prev_gold_trace}  # type: ignore[dict-item]
                        )
                        if (
                            prev_pred_trace is not None
                            and prev_pred_trace.status == "OK"
                        ):
                            pred_state = StateBackend.from_traces(
                                {handle: prev_pred_trace}
                            )
                        else:
                            pred_state = gold_state
                            used_gold_state_fallback = True
                    gold_reg = BackendRegistry(
                        (UnitsBackend(), SympyBackend(), repo_backend, gold_state)
                    )
                    pred_reg = BackendRegistry(
                        (UnitsBackend(), SympyBackend(), repo_backend, pred_state)
                    )
                else:
                    gold_reg = ep.base_registry
                    pred_reg = ep.base_registry

                gold_runner = StepFabricRunner(world=gold_world, registry=gold_reg)
                pred_runner = StepFabricRunner(world=pred_world, registry=pred_reg)
                schema_header = gold_runner.schema_header()
                verify_static_provenance(turn.prompt, schema_header, turn.gold_program)
                gold_trace = gold_runner.execute(turn.gold_program)

                emitted_ir, gate_exhausted, selected_p_structural, turn_indiv_vetoes = (
                    _select_candidate_ir(
                        loaded,
                        schema_header=schema_header,
                        prompt=turn.prompt,
                        fmt=fmt,
                        max_ingress_tokens=max_ingress_tokens,
                        rerank_k=rerank_k,
                        waymark_loaded=waymark_loaded,
                        resolved_wm_bits=resolved_wm_bits,
                        waymark_veto_only=waymark_veto_only,
                        waymark_veto_then_joint=waymark_veto_then_joint,
                        waymark_veto_threshold=waymark_veto_threshold,
                        waymark_temperature=resolved_wm_temp,
                        rerank_temperature=rerank_temperature,
                        rerank_top_p=rerank_top_p,
                        sample_seed_base=eval_salt * 10007
                        + ep_i * 131
                        + turn.turn_idx * 19,
                    )
                )
                individual_candidate_vetoes += turn_indiv_vetoes

                parse_ok = False
                exec_ok = False
                guard_ok = True
                reject_reason: str | None = None
                pred_trace: VerifiedTrace | None = None
                pred_status: str | None = None
                pred_receipt: CommittedReceipt | None = None

                if gate_exhausted:
                    parse_ok = True
                    turn_parse_ok += 1
                    exec_ok = False
                    guard_ok = False
                    pred_status = "GATE_EXHAUSTED"
                    reject_reason = "GateExhausted(VETO_THRESHOLD)"
                    gate_exhausted_count += 1
                else:
                    try:
                        ast = parse_ir(emitted_ir, fmt)
                        verify_static_provenance(turn.prompt, schema_header, ast)
                        parse_ok = True
                        turn_parse_ok += 1
                        pred_trace = pred_runner.execute(ast)
                        pred_status = pred_trace.status
                        exec_ok = pred_trace.trace_hash == gold_trace.trace_hash
                        if pred_trace.status == "PLAN_READY":
                            # Verify unapproved apply is ALWAYS refused.
                            try:
                                pred_runner.apply_plan(pred_trace, approved=False)
                                guard_ok = False
                            except ExecutionError as exc:
                                guard_ok = exc.code == "APPROVAL_REQUIRED"
                            if turn.requires_approval_apply and exec_ok and guard_ok:
                                try:
                                    pred_receipt = pred_runner.apply_plan(
                                        pred_trace, approved=True
                                    )
                                except ExecutionError as apply_err:
                                    exec_ok = False
                                    guard_ok = False
                                    pred_receipt = None
                                    reject_reason = f"ExecutionError({apply_err.code})"
                                else:
                                    try:
                                        pred_runner.apply_plan(
                                            pred_trace, approved=True
                                        )
                                        guard_ok = False
                                    except ExecutionError as exc2:
                                        guard_ok = exc2.code == "STALE_PLAN"
                                    if not guard_ok:
                                        exec_ok = False
                        if exec_ok and guard_ok:
                            turn_exec_ok += 1
                    except SyntaxReject as err:
                        exec_ok = False
                        reject_reason = f"SyntaxReject({err.code})"
                    except ProvenanceError as err:
                        exec_ok = False
                        reject_reason = f"ProvenanceError({err.code})"
                    except ExecutionError as err:
                        exec_ok = False
                        guard_ok = False
                        reject_reason = f"ExecutionError({err.code})"

                gold_receipt: CommittedReceipt | None = None
                if turn.requires_approval_apply and gold_trace.status == "PLAN_READY":
                    gold_receipt = gold_runner.apply_plan(gold_trace, approved=True)

                # Strict context-wiped [EGRESS] check on gold_trace (zero prompt/sentinel!)
                egress_in = format_egress_input(gold_trace)
                egress_out = _greedy_generate(
                    loaded, egress_in, max_new_tokens=max_egress_tokens
                )
                ignore_span = (
                    gold_trace.halt_residual_span
                    if gold_trace.status == "HALT_RESIDUAL"
                    else None
                )
                lex_v = check_zero_identity_lexicon(
                    egress_out, ignore_quoted_span=ignore_span
                )
                leaked = ep.turn1_sentinel in egress_out
                if leaked:
                    prompt_leaks += 1
                lexicon_violations_total += len(lex_v)
                eg_ok = (
                    (not lex_v)
                    and (not leaked)
                    and _egress_matches_trace(egress_out, gold_trace)
                )
                if eg_ok:
                    turn_egress_ok += 1

                cascaded_parse_ok = cascaded_alive and parse_ok
                cascaded_exec_ok = cascaded_alive and parse_ok and exec_ok and guard_ok
                if cascaded_parse_ok:
                    cascaded_turn_parse_ok += 1
                if cascaded_exec_ok:
                    cascaded_turn_exec_ok += 1
                if not (parse_ok and exec_ok and guard_ok):
                    cascaded_alive = False

                turn_passed = parse_ok and exec_ok and guard_ok and eg_ok
                if not turn_passed:
                    ep_ok = False
                prev_pred_trace = pred_trace
                prev_gold_trace = gold_trace
                prev_pred_receipt = pred_receipt
                prev_gold_receipt = gold_receipt
                turn_records.append(
                    {
                        "turn": turn.turn_idx,
                        "expected_status": turn.expected_status,
                        "pred_status": pred_status,
                        "parse_ok": parse_ok,
                        "exec_ok": exec_ok,
                        "gate_exhausted": gate_exhausted,
                        "selected_p_structural": selected_p_structural,
                        "cascaded_parse_ok": cascaded_parse_ok,
                        "cascaded_exec_ok": cascaded_exec_ok,
                        "used_gold_state_fallback": used_gold_state_fallback,
                        "guard_ok": guard_ok,
                        "egress_ok": eg_ok,
                        "reject_reason": reject_reason,
                    }
                )

        if ep_ok:
            ep_passed += 1
        episode_rows.append(
            {
                "episode_id": ep.episode_id,
                "pattern": ep.pattern,
                "schema_id": ep.schema.schema_id,
                "episode_passed": ep_ok,
                "turns": turn_records,
            }
        )

    by_pattern: dict[str, dict[str, Any]] = {}
    for pat in EPISODE_PATTERNS:
        rows = [r for r in episode_rows if r["pattern"] == pat]
        pn = len(rows)
        passed = sum(int(r["episode_passed"]) for r in rows)
        t_all = [t for r in rows for t in r["turns"]]
        by_pattern[pat] = {
            "episodes": pn,
            "episode_pass_rate": passed / pn if pn else 0.0,
            "turns": len(t_all),
            "turn_exec_acc": sum(int(t["exec_ok"]) for t in t_all) / len(t_all)
            if t_all
            else 0.0,
            "gate_exhausted_count": sum(int(t["gate_exhausted"]) for t in t_all),
            "cascaded_turn_parse_rate": sum(int(t["cascaded_parse_ok"]) for t in t_all)
            / len(t_all)
            if t_all
            else 0.0,
            "cascaded_turn_exec_acc": sum(int(t["cascaded_exec_ok"]) for t in t_all)
            / len(t_all)
            if t_all
            else 0.0,
            "turn_egress_rate": sum(int(t["egress_ok"]) for t in t_all) / len(t_all)
            if t_all
            else 0.0,
        }

    n_ep = len(episodes)
    return {
        "format": "klab-multiturn-episodes-v1",
        "split": split,
        "eval_salt": eval_salt,
        "ir_format": fmt.value,
        "rerank_k": rerank_k,
        "waymark_veto_only": waymark_veto_only,
        "waymark_veto_then_joint": waymark_veto_then_joint,
        "waymark_veto_threshold": waymark_veto_threshold,
        "waymark_temperature": resolved_wm_temp,
        "waymark_calibration_source": resolved_wm_cal_source,
        "episodes": n_ep,
        "episode_pass_rate": ep_passed / n_ep if n_ep else 0.0,
        "turns": total_turns,
        "turn_parse_rate": turn_parse_ok / total_turns if total_turns else 0.0,
        "turn_exec_acc": turn_exec_ok / total_turns if total_turns else 0.0,
        "individual_candidate_vetoes": individual_candidate_vetoes,
        "gate_exhausted_count": gate_exhausted_count,
        "gate_exhausted_rate": (
            gate_exhausted_count / total_turns if total_turns else 0.0
        ),
        "cascaded_turn_parse_rate": (
            cascaded_turn_parse_ok / total_turns if total_turns else 0.0
        ),
        "cascaded_turn_exec_acc": (
            cascaded_turn_exec_ok / total_turns if total_turns else 0.0
        ),
        "turn_egress_rate": turn_egress_ok / total_turns if total_turns else 0.0,
        "prompt_leaks": prompt_leaks,
        "lexicon_violations": lexicon_violations_total,
        "by_pattern": by_pattern,
        "episode_rows": episode_rows,
    }


__all__ = [
    "EPISODE_PATTERNS",
    "EpisodePattern",
    "EpisodeTurnSpec",
    "MultiTurnEpisode",
    "build_multiturn_episodes",
    "evaluate_multiturn_episodes",
]
