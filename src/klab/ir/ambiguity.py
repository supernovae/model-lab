"""Deterministic SSA AST-diff ambiguity computation engine.

Operates strictly over surviving statically and semantically valid ``IrProgram``
ASTs (zero neural generation, zero persona/pronouns, zero raw prompt leakage):

1. Read-only outcome equivalence: if all surviving candidates are read-only
   (terminating in ``EMIT`` with no mutating backend ops) and produce identical
   ``VerifiedTrace`` output values on the active runner/world, suppress
   unnecessary clarification and return ``status="EQUIVALENT"``.
2. Deterministic structural divergence extraction: otherwise diff competing ASTs
   op-by-op to isolate exact divergence axes:
   - ``COLUMN_DIVERGENCE`` (differ only on target metric/column)
   - ``OP_DIVERGENCE`` (differ only on ``CALC`` operator)
   - ``LITERAL_DIVERGENCE`` (differ only on bound literal constants)
   - ``BACKEND_DIVERGENCE`` (differ only on ``CALL`` backend/op dispatch)
   - ``STRUCTURAL_DIVERGENCE`` (broader control-flow or multi-axis difference)
3. Render a path-grounded, pronoun-free clarification prompt verified via
   :func:`klab.ir.egress.require_zero_identity`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

from klab.ir.ast import (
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
    Op,
    OutOfScope,
    ProposeWrite,
    RegRef,
    Slot,
    format_number,
)
from klab.ir.backends import StepFabricRunner
from klab.ir.egress import require_zero_identity
from klab.ir.parser import serialize_ir

AmbiguityKind = Literal[
    "EQUIVALENT",
    "COLUMN_DIVERGENCE",
    "OP_DIVERGENCE",
    "LITERAL_DIVERGENCE",
    "BACKEND_DIVERGENCE",
    "STRUCTURAL_DIVERGENCE",
]


@dataclass(frozen=True, slots=True)
class DivergenceDetail:
    """One deterministic AST divergence point across competing valid programs."""

    kind: Literal[
        "COLUMN_DIVERGENCE",
        "OP_DIVERGENCE",
        "LITERAL_DIVERGENCE",
        "BACKEND_DIVERGENCE",
        "STRUCTURAL_DIVERGENCE",
    ]
    axis: str
    op_index: int
    op_name: str
    values: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "axis": self.axis,
            "op_index": self.op_index,
            "op_name": self.op_name,
            "values": list(self.values),
        }


@dataclass(frozen=True, slots=True)
class AmbiguityReport:
    """Structured deterministic ambiguity report over competing flat-SSA ASTs."""

    status: AmbiguityKind
    is_ambiguous: bool
    candidate_count: int
    distinct_ast_count: int
    canonical_candidates: tuple[str, ...]
    divergences: tuple[DivergenceDetail, ...]
    clarification_prompt: str | None
    equivalent_outputs: tuple[tuple[str, int | float | str], ...] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "format": "klab-ssa-ambiguity-v1",
            "status": self.status,
            "is_ambiguous": self.is_ambiguous,
            "candidate_count": self.candidate_count,
            "distinct_ast_count": self.distinct_ast_count,
            "canonical_candidates": list(self.canonical_candidates),
            "divergences": [d.to_dict() for d in self.divergences],
            "clarification_prompt": self.clarification_prompt,
        }
        if self.equivalent_outputs is not None:
            payload["equivalent_outputs"] = [[k, v] for k, v in self.equivalent_outputs]
        return payload


def _op_label(op: Op) -> str:
    match op:
        case Lookup():
            return "LOOKUP"
        case Calc():
            return "CALC"
        case Call():
            return "CALL"
        case ProposeWrite():
            return "PROPOSE_WRITE"
        case Emit():
            return "EMIT"
        case HaltClarify():
            return "HALT_CLARIFY"
        case HaltResidual():
            return "HALT_RESIDUAL"
        case OutOfScope():
            return "OUT_OF_SCOPE"


def _format_slot(slot: Slot) -> str:
    match slot:
        case BoundLiteral(value=val):
            return val if isinstance(val, str) else format_number(val)
        case RegRef():
            return slot.canonical()
        case _:
            return repr(slot)


def _unique_ordered(vals: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(vals))


def _is_readonly_emit(program: IrProgram, runner: StepFabricRunner | None) -> bool:
    if not isinstance(program.ops[-1], Emit):
        return False
    for op in program.ops:
        if isinstance(op, ProposeWrite):
            return False
        if (
            isinstance(op, Call)
            and runner is not None
            and runner.registry.is_mutating_op(op.backend, op.op)
        ):
            return False
    return True


def _normalize_trace_value(val: float | str) -> str:
    if isinstance(val, str):
        return f"str:{val}"
    return f"num:{format_number(val)}"


def _diff_slot_list(
    slots: Sequence[Slot],
    *,
    op_index: int,
    op_name: str,
    axis_prefix: str,
) -> DivergenceDetail | None:
    if len(set(slots)) <= 1:
        return None
    if all(isinstance(s, BoundLiteral) for s in slots):
        return DivergenceDetail(
            kind="LITERAL_DIVERGENCE",
            axis=f"{axis_prefix}_literal",
            op_index=op_index,
            op_name=op_name,
            values=_unique_ordered([_format_slot(s) for s in slots]),
        )
    if (
        all(isinstance(s, RegRef) for s in slots)
        and len({s.name for s in slots if isinstance(s, RegRef)}) == 1
        and all(isinstance(s, RegRef) and s.field is not None for s in slots)
    ):
        fields = _unique_ordered(
            [s.field for s in slots if isinstance(s, RegRef) and s.field is not None]
        )
        return DivergenceDetail(
            kind="COLUMN_DIVERGENCE",
            axis=f"{axis_prefix}_field",
            op_index=op_index,
            op_name=op_name,
            values=fields,
        )
    return DivergenceDetail(
        kind="STRUCTURAL_DIVERGENCE",
        axis=f"{axis_prefix}_slot",
        op_index=op_index,
        op_name=op_name,
        values=_unique_ordered([_format_slot(s) for s in slots]),
    )


def render_ambiguity_clarification(report: AmbiguityReport) -> str:
    """Render a deterministic, zero-identity clarification prompt for ``report``."""
    if not report.is_ambiguous:
        return ""
    primary = report.divergences[0] if report.divergences else None
    if report.status == "COLUMN_DIVERGENCE" and primary is not None:
        opts = " | ".join(primary.values)
        template = (
            "Ambiguity detected (COLUMN_DIVERGENCE): competing target columns "
            "[{opts}]. Specify the required column."
        )
    elif report.status == "OP_DIVERGENCE" and primary is not None:
        opts = " | ".join(primary.values)
        template = (
            "Ambiguity detected (OP_DIVERGENCE): competing operations "
            f"[{{opts}}] at step {primary.op_index} ({primary.op_name}). "
            "Specify the required operation."
        )
    elif report.status == "LITERAL_DIVERGENCE" and primary is not None:
        opts = " | ".join(primary.values)
        template = (
            "Ambiguity detected (LITERAL_DIVERGENCE): competing constants "
            f"[{{opts}}] at step {primary.op_index} ({primary.op_name}). "
            "Specify the exact constant."
        )
    elif report.status == "BACKEND_DIVERGENCE" and primary is not None:
        opts = " | ".join(primary.values)
        template = (
            "Ambiguity detected (BACKEND_DIVERGENCE): competing backend calls "
            f"[{{opts}}] at step {primary.op_index} ({primary.op_name}). "
            "Specify the required backend operation."
        )
    else:
        opts = (
            " | ".join(primary.values)
            if primary is not None
            else f"{report.distinct_ast_count} plans"
        )
        template = (
            "Ambiguity detected (STRUCTURAL_DIVERGENCE): competing execution plans "
            "[{opts}]. Specify the intended constraint or operation."
        )
    # Enforce zero-identity strictly on the compiler-authored wrapper so valid
    # user/database data literals (e.g. key_val="my tag" or verbatim residual
    # spans) never trigger false crashes.
    require_zero_identity(template.replace("{opts}", "OPTION"))
    return template.replace("{opts}", opts)


def analyze_ssa_ambiguity(
    candidates: Sequence[IrProgram],
    *,
    runner: StepFabricRunner | None = None,
) -> AmbiguityReport:
    """Deterministically analyze surviving valid ``IrProgram`` candidates for ambiguity."""
    if not candidates:
        raise ValueError("analyze_ssa_ambiguity requires at least one IrProgram")

    unique_asts: list[IrProgram] = []
    seen_asts: set[IrProgram] = set()
    for ast in candidates:
        if ast not in seen_asts:
            seen_asts.add(ast)
            unique_asts.append(ast)

    canonical = tuple(serialize_ir(ast, IrFormat.SSA) for ast in unique_asts)
    if len(unique_asts) == 1:
        return AmbiguityReport(
            status="EQUIVALENT",
            is_ambiguous=False,
            candidate_count=len(candidates),
            distinct_ast_count=1,
            canonical_candidates=canonical,
            divergences=(),
            clarification_prompt=None,
        )

    # 1. Read-only outcome equivalence suppression on active runner/world.
    if runner is not None and all(
        _is_readonly_emit(ast, runner) for ast in unique_asts
    ):
        try:
            traces = [runner.execute(ast, execution_mode="run") for ast in unique_asts]
        except ExecutionError:
            traces = []
        if traces and all(tr.status == "OK" for tr in traces):
            signatures = {
                (
                    tuple(_normalize_trace_value(v) for _, v in tr.outputs),
                    tuple(u for _, u in tr.output_units),
                )
                for tr in traces
            }
            if len(signatures) == 1:
                return AmbiguityReport(
                    status="EQUIVALENT",
                    is_ambiguous=False,
                    candidate_count=len(candidates),
                    distinct_ast_count=len(unique_asts),
                    canonical_candidates=canonical,
                    divergences=(),
                    clarification_prompt=None,
                    equivalent_outputs=traces[0].outputs,
                )

    # 2. Deterministic op-by-op structural AST diff.
    divergences: list[DivergenceDetail] = []
    op_lengths = {len(ast.ops) for ast in unique_asts}
    same_shape = len(op_lengths) == 1 and all(
        len({type(ast.ops[i]) for ast in unique_asts}) == 1
        for i in range(len(unique_asts[0].ops))
    )

    if not same_shape:
        term_labels = _unique_ordered([_op_label(ast.ops[-1]) for ast in unique_asts])
        if len(term_labels) > 1:
            divergences.append(
                DivergenceDetail(
                    kind="STRUCTURAL_DIVERGENCE",
                    axis="terminal_op",
                    op_index=min(len(ast.ops) for ast in unique_asts) - 1,
                    op_name="TERMINAL",
                    values=term_labels,
                )
            )
        else:
            skeletons = _unique_ordered(
                ["->".join(_op_label(op) for op in ast.ops) for ast in unique_asts]
            )
            divergences.append(
                DivergenceDetail(
                    kind="STRUCTURAL_DIVERGENCE",
                    axis="op_sequence",
                    op_index=0,
                    op_name="PROGRAM",
                    values=skeletons,
                )
            )
    else:
        n_ops = len(unique_asts[0].ops)
        for i in range(n_ops):
            ops_i = [ast.ops[i] for ast in unique_asts]
            first = ops_i[0]
            op_name = _op_label(first)

            if isinstance(first, Lookup):
                lops = [op for op in ops_i if isinstance(op, Lookup)]
                if len({op.table for op in lops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="STRUCTURAL_DIVERGENCE",
                            axis="lookup_table",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered([op.table for op in lops]),
                        )
                    )
                if len({op.key_col for op in lops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="STRUCTURAL_DIVERGENCE",
                            axis="lookup_key_col",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered([op.key_col for op in lops]),
                        )
                    )
                if len({op.fields for op in lops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="COLUMN_DIVERGENCE",
                            axis="lookup_fields",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered(
                                [",".join(op.fields) for op in lops]
                            ),
                        )
                    )
                key_div = _diff_slot_list(
                    [op.key_val for op in lops],
                    op_index=i,
                    op_name=op_name,
                    axis_prefix="lookup_key",
                )
                if key_div is not None:
                    divergences.append(key_div)

            elif isinstance(first, Calc):
                cops = [op for op in ops_i if isinstance(op, Calc)]
                if len({op.func for op in cops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="OP_DIVERGENCE",
                            axis="calc_op",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered([op.func for op in cops]),
                        )
                    )
                lhs_div = _diff_slot_list(
                    [op.lhs for op in cops],
                    op_index=i,
                    op_name=op_name,
                    axis_prefix="calc_lhs",
                )
                if lhs_div is not None:
                    divergences.append(lhs_div)
                rhs_div = _diff_slot_list(
                    [op.rhs for op in cops],
                    op_index=i,
                    op_name=op_name,
                    axis_prefix="calc_rhs",
                )
                if rhs_div is not None:
                    divergences.append(rhs_div)

            elif isinstance(first, Call):
                call_ops = [op for op in ops_i if isinstance(op, Call)]
                if len({(op.backend, op.op) for op in call_ops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="BACKEND_DIVERGENCE",
                            axis="backend_call",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered(
                                [f"{op.backend}.{op.op}" for op in call_ops]
                            ),
                        )
                    )
                else:
                    arg_lens = {len(op.args) for op in call_ops}
                    if len(arg_lens) > 1:
                        divergences.append(
                            DivergenceDetail(
                                kind="STRUCTURAL_DIVERGENCE",
                                axis="call_arity",
                                op_index=i,
                                op_name=op_name,
                                values=_unique_ordered(
                                    [str(len(op.args)) for op in call_ops]
                                ),
                            )
                        )
                    else:
                        for arg_idx in range(len(call_ops[0].args)):
                            arg_div = _diff_slot_list(
                                [op.args[arg_idx] for op in call_ops],
                                op_index=i,
                                op_name=op_name,
                                axis_prefix=f"call_arg_{arg_idx}",
                            )
                            if arg_div is not None:
                                divergences.append(arg_div)

            elif isinstance(first, ProposeWrite):
                wops = [op for op in ops_i if isinstance(op, ProposeWrite)]
                if len({op.table for op in wops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="STRUCTURAL_DIVERGENCE",
                            axis="write_table",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered([op.table for op in wops]),
                        )
                    )
                if len({op.key_col for op in wops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="STRUCTURAL_DIVERGENCE",
                            axis="write_key_col",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered([op.key_col for op in wops]),
                        )
                    )
                if len({op.field for op in wops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="COLUMN_DIVERGENCE",
                            axis="write_field",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered([op.field for op in wops]),
                        )
                    )
                key_div = _diff_slot_list(
                    [op.key_val for op in wops],
                    op_index=i,
                    op_name=op_name,
                    axis_prefix="write_key",
                )
                if key_div is not None:
                    divergences.append(key_div)
                val_div = _diff_slot_list(
                    [op.value for op in wops],
                    op_index=i,
                    op_name=op_name,
                    axis_prefix="write_value",
                )
                if val_div is not None:
                    divergences.append(val_div)

            elif isinstance(first, Emit):
                eops = [op for op in ops_i if isinstance(op, Emit)]
                if len({len(op.fields) for op in eops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="STRUCTURAL_DIVERGENCE",
                            axis="emit_arity",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered(
                                [str(len(op.fields)) for op in eops]
                            ),
                        )
                    )
                else:
                    for f_idx in range(len(eops[0].fields)):
                        f_div = _diff_slot_list(
                            [op.fields[f_idx] for op in eops],
                            op_index=i,
                            op_name=op_name,
                            axis_prefix=f"emit_field_{f_idx}",
                        )
                        if f_div is not None:
                            divergences.append(f_div)

            elif isinstance(first, HaltClarify):
                hops = [op for op in ops_i if isinstance(op, HaltClarify)]
                if len({op.missing for op in hops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="STRUCTURAL_DIVERGENCE",
                            axis="halt_missing",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered(
                                [",".join(op.missing) for op in hops]
                            ),
                        )
                    )

            elif isinstance(first, HaltResidual):
                rops = [op for op in ops_i if isinstance(op, HaltResidual)]
                if len({op.span for op in rops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="STRUCTURAL_DIVERGENCE",
                            axis="halt_residual_span",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered([op.span for op in rops]),
                        )
                    )

            elif isinstance(first, OutOfScope):
                oops = [op for op in ops_i if isinstance(op, OutOfScope)]
                if len({op.unknown_concept for op in oops}) > 1:
                    divergences.append(
                        DivergenceDetail(
                            kind="STRUCTURAL_DIVERGENCE",
                            axis="out_of_scope_concept",
                            op_index=i,
                            op_name=op_name,
                            values=_unique_ordered([op.unknown_concept for op in oops]),
                        )
                    )

    if not divergences:
        # Distinct ASTs that only differ in SSA register names or non-semantic details
        divergences.append(
            DivergenceDetail(
                kind="STRUCTURAL_DIVERGENCE",
                axis="register_layout",
                op_index=0,
                op_name="PROGRAM",
                values=tuple(f"candidate_{idx}" for idx in range(len(unique_asts))),
            )
        )

    kinds = {d.kind for d in divergences}
    if len(kinds) == 1:
        status: AmbiguityKind = next(iter(kinds))
    else:
        status = "STRUCTURAL_DIVERGENCE"

    draft = AmbiguityReport(
        status=status,
        is_ambiguous=True,
        candidate_count=len(candidates),
        distinct_ast_count=len(unique_asts),
        canonical_candidates=canonical,
        divergences=tuple(divergences),
        clarification_prompt=None,
    )
    clarification = render_ambiguity_clarification(draft)
    return AmbiguityReport(
        status=draft.status,
        is_ambiguous=True,
        candidate_count=draft.candidate_count,
        distinct_ast_count=draft.distinct_ast_count,
        canonical_candidates=draft.canonical_candidates,
        divergences=draft.divergences,
        clarification_prompt=clarification,
    )


__all__ = [
    "AmbiguityKind",
    "AmbiguityReport",
    "DivergenceDetail",
    "analyze_ssa_ambiguity",
    "render_ambiguity_clarification",
]
