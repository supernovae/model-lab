"""Exhaustive frozen algebraic data types for the DarkMatter-Zero IR kernel."""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from decimal import Decimal
from enum import Enum
from typing import Literal

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_REG_RE = re.compile(r"^r[0-9]+$")


class SyntaxReject(ValueError):
    """Hard syntax failure from strict zero-fallback IR parsing."""

    def __init__(self, message: str, *, code: str = "SYNTAX_REJECT") -> None:
        super().__init__(message)
        self.code = code


class ProvenanceError(ValueError):
    """Static provenance violation: fabricated literal or unknown schema identifier."""

    def __init__(self, message: str, *, code: str = "PROVENANCE_ERROR") -> None:
        super().__init__(message)
        self.code = code


class ExecutionError(ValueError):
    """Deterministic micro-world execution failure (e.g. division by zero, missing row)."""

    def __init__(self, message: str, *, code: str = "EXECUTION_ERROR") -> None:
        super().__init__(message)
        self.code = code


class IrFormat(str, Enum):
    SSA = "ssa"
    SEXPR = "sexpr"


type CalcFuncName = Literal["ADD", "SUB", "MUL", "DIV", "RATIO", "CMP"]
VALID_CALC_FUNCS: frozenset[str] = frozenset(
    {"ADD", "SUB", "MUL", "DIV", "RATIO", "CMP"}
)
VALID_OP_NAMES: frozenset[str] = frozenset(
    {
        "LOOKUP",
        "CALC",
        "CALL",
        "PROPOSE_WRITE",
        "HALT_CLARIFY",
        "HALT_RESIDUAL",
        "OUT_OF_SCOPE",
        "EMIT",
    }
)


def _require_ident(value: str, label: str) -> str:
    if not isinstance(value, str) or not _IDENT_RE.fullmatch(value):
        raise SyntaxReject(f"invalid {label} identifier: {value!r}")
    return value


def _require_reg_name(value: str) -> str:
    if not isinstance(value, str) or not _REG_RE.fullmatch(value):
        raise SyntaxReject(f"invalid register name: {value!r}")
    return value


def format_number(value: float) -> str:
    """Human-facing finite numeric presentation formatting (.6f max).

    Presentation only: never use this for identity, equality, or hashing; use
    :func:`canonical_scalar_key` instead.
    """
    if isinstance(value, bool):
        raise SyntaxReject("boolean literals are not numeric values")
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise SyntaxReject(f"non-finite numeric literal: {value!r}")
    if value == 0.0:
        return "0.0"
    rendered = f"{value:.6f}".rstrip("0")
    if rendered.endswith("."):
        rendered += "0"
    if rendered == "-0.0":
        return "0.0"
    return rendered


def format_ir_number(value: float) -> str:
    """Lossless decimal numeric serialization for IR syntax (Python/Rust parity).

    Uses crisp ``.6f`` rendering whenever it round-trips bit-identically in
    IEEE-754 float64, and falls back to exact fixed-decimal expansion otherwise
    so high-precision literals like ``1.0000001`` or ``1e-7`` round-trip through
    ``parse_ir`` without truncation.
    """
    if isinstance(value, bool):
        raise SyntaxReject("boolean literals are not numeric values")
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise SyntaxReject(f"non-finite numeric literal: {value!r}")
    if value == 0.0:
        return "0.0"
    rendered = f"{value:.6f}".rstrip("0")
    if rendered.endswith("."):
        rendered += "0"
    if rendered == "-0.0":
        rendered = "0.0"
    if float(rendered) == value:
        return rendered
    exact = format(Decimal(repr(value)), "f")
    if "." in exact:
        exact = exact.rstrip("0")
        if exact.endswith("."):
            exact += "0"
    else:
        exact += ".0"
    if float(exact) != value:
        raise SyntaxReject(
            f"float literal {value!r} cannot be represented losslessly in IR decimal syntax"
        )
    return exact


def canonical_scalar_key(
    value: float | str, *, preserve_int_float_type: bool = True
) -> str:
    """Exact canonical identity key for IR scalars (decoupled from presentation formatting).

    - Rejects booleans and non-finite floats (``NaN``, ``+Inf``, ``-Inf``) loudly.
    - Normalizes ``-0.0`` to ``+0.0``.
    - Preserves full arbitrary-precision ``int`` and full IEEE-754 ``float64``
      bit identity via ``float.hex()`` so distinct numbers like ``1.0000001`` vs
      ``1.0000002`` or ``1e-7`` vs ``2e-7`` never collide.
    - When ``preserve_int_float_type=False``, mathematically equal ``int`` and
      exact-integer ``float`` values (e.g. ``5`` and ``5.0``) share ``int:5``
      while non-integer floats retain full ``float.hex()`` precision.
    """
    if isinstance(value, bool):
        raise SyntaxReject("boolean literals are not valid IR scalars")
    if isinstance(value, str):
        return f"str:{value}"
    if isinstance(value, int):
        return f"int:{value}"
    if isinstance(value, float):
        if not math.isfinite(value):
            raise SyntaxReject(f"non-finite numeric value: {value!r}")
        if value == 0.0:
            return "float:0x0.0p+0" if preserve_int_float_type else "int:0"
        if not preserve_int_float_type and value.is_integer():
            return f"int:{int(value)}"
        return f"float:{value.hex()}"
    raise SyntaxReject(f"unsupported scalar type: {type(value).__name__}")


def format_string(value: str) -> str:
    """Canonical double-quoted JSON string literal."""
    return json.dumps(value, ensure_ascii=False)


# --- Slot ADT ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BoundLiteral:
    value: int | float | str

    def __post_init__(self) -> None:
        if isinstance(self.value, bool):
            raise SyntaxReject("BoundLiteral does not accept booleans")
        if isinstance(self.value, float) and not math.isfinite(self.value):
            raise SyntaxReject(f"non-finite BoundLiteral: {self.value!r}")
        if not isinstance(self.value, (int, float, str)):
            raise SyntaxReject(
                f"unsupported BoundLiteral type: {type(self.value).__name__}"
            )


@dataclass(frozen=True, slots=True)
class ColumnRef:
    table: str
    column: str

    def __post_init__(self) -> None:
        _require_ident(self.table, "table")
        _require_ident(self.column, "column")


@dataclass(frozen=True, slots=True)
class RegRef:
    name: str
    field: str | None = None

    def __post_init__(self) -> None:
        _require_reg_name(self.name)
        if self.field is not None:
            _require_ident(self.field, "register field")

    def canonical(self) -> str:
        return f"{self.name}.{self.field}" if self.field is not None else self.name


@dataclass(frozen=True, slots=True)
class UnboundVar:
    symbol: str
    reason: str

    def __post_init__(self) -> None:
        _require_ident(self.symbol, "unbound symbol")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise SyntaxReject("UnboundVar reason must be a non-empty string")


type Slot = BoundLiteral | ColumnRef | RegRef | UnboundVar


# --- Op ADT -----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Lookup:
    dst: RegRef
    table: str
    key_col: str
    key_val: Slot
    fields: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.dst.field is not None:
            raise SyntaxReject(
                f"Lookup dst cannot include a field projection: {self.dst}"
            )
        _require_ident(self.table, "table")
        _require_ident(self.key_col, "key_col")
        if not self.fields:
            raise SyntaxReject("Lookup requires at least one field")
        for field in self.fields:
            _require_ident(field, "lookup field")
        if len(set(self.fields)) != len(self.fields):
            raise SyntaxReject(f"Lookup fields must be unique: {self.fields}")


@dataclass(frozen=True, slots=True)
class Calc:
    dst: RegRef
    func: CalcFuncName
    lhs: Slot
    rhs: Slot

    def __post_init__(self) -> None:
        if self.dst.field is not None:
            raise SyntaxReject(
                f"Calc dst cannot include a field projection: {self.dst}"
            )
        if self.func not in VALID_CALC_FUNCS:
            raise SyntaxReject(f"unsupported Calc func: {self.func!r}")


@dataclass(frozen=True, slots=True)
class Call:
    dst: RegRef
    backend: str
    op: str
    args: tuple[Slot, ...]

    def __post_init__(self) -> None:
        if self.dst.field is not None:
            raise SyntaxReject(
                f"Call dst cannot include a field projection: {self.dst}"
            )
        _require_ident(self.backend, "backend")
        _require_ident(self.op, "backend op")
        if not self.args:
            raise SyntaxReject(
                "Call requires at least one argument", code="INVALID_CALL"
            )
        for arg in self.args:
            if (
                isinstance(arg, BoundLiteral)
                and isinstance(arg.value, str)
                and not arg.value.strip()
            ):
                raise SyntaxReject(
                    "Call string argument must be non-empty", code="INVALID_CALL"
                )


@dataclass(frozen=True, slots=True)
class ProposeWrite:
    table: str
    key_col: str
    key_val: Slot
    field: str
    value: Slot

    def __post_init__(self) -> None:
        _require_ident(self.table, "table")
        _require_ident(self.key_col, "key_col")
        _require_ident(self.field, "field")


@dataclass(frozen=True, slots=True)
class HaltClarify:
    missing: tuple[str, ...]
    candidate_ops: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.missing:
            raise SyntaxReject("HaltClarify requires at least one missing symbol")
        for sym in self.missing:
            _require_ident(sym, "missing symbol")
        if len(set(self.missing)) != len(self.missing):
            raise SyntaxReject(
                f"HaltClarify missing symbols must be unique: {self.missing}"
            )
        if not self.candidate_ops:
            raise SyntaxReject("HaltClarify requires at least one candidate op")
        for op_name in self.candidate_ops:
            if op_name not in VALID_OP_NAMES:
                raise SyntaxReject(f"invalid candidate op in HaltClarify: {op_name!r}")


@dataclass(frozen=True, slots=True)
class HaltResidual:
    span: str

    def __post_init__(self) -> None:
        if not isinstance(self.span, str) or not self.span.strip():
            raise SyntaxReject(
                "HaltResidual span must be a non-empty string",
                code="INVALID_HALT_RESIDUAL",
            )


@dataclass(frozen=True, slots=True)
class OutOfScope:
    unknown_concept: str

    def __post_init__(self) -> None:
        if (
            not isinstance(self.unknown_concept, str)
            or not self.unknown_concept.strip()
        ):
            raise SyntaxReject("OutOfScope unknown_concept must be non-empty")


@dataclass(frozen=True, slots=True)
class Emit:
    fields: tuple[RegRef, ...]

    def __post_init__(self) -> None:
        if not self.fields:
            raise SyntaxReject("Emit requires at least one RegRef")


type Op = (
    Lookup | Calc | Call | ProposeWrite | HaltClarify | HaltResidual | OutOfScope | Emit
)


@dataclass(frozen=True, slots=True)
class IrProgram:
    """Validated SSA/SExpr program with exhaustive static register checks."""

    ops: tuple[Op, ...]

    def __post_init__(self) -> None:
        if not self.ops:
            raise SyntaxReject("IR program must contain at least one operation")
        defined: dict[str, tuple[str, ...] | None] = {}
        terminated = False

        def check_slot(slot: Slot) -> None:
            if isinstance(slot, RegRef):
                if slot.name not in defined:
                    raise SyntaxReject(
                        f"register {slot.name!r} used before definition",
                        code="UNDEFINED_REGISTER",
                    )
                lookup_fields = defined[slot.name]
                if slot.field is not None:
                    if lookup_fields is None:
                        raise SyntaxReject(
                            f"scalar register {slot.name!r} has no field {slot.field!r}",
                            code="INVALID_FIELD_ACCESS",
                        )
                    if slot.field not in lookup_fields:
                        raise SyntaxReject(
                            f"register {slot.name!r} does not define field {slot.field!r}",
                            code="INVALID_FIELD_ACCESS",
                        )
                elif lookup_fields is not None and len(lookup_fields) != 1:
                    raise SyntaxReject(
                        f"multi-field register {slot.name!r} requires explicit .field projection",
                        code="AMBIGUOUS_REGISTER_ACCESS",
                    )

        for op in self.ops:
            if terminated:
                raise SyntaxReject(
                    "operations after terminal EMIT/PROPOSE_WRITE/HALT_CLARIFY/HALT_RESIDUAL/OUT_OF_SCOPE are forbidden",
                    code="TRAILING_OP",
                )
            match op:
                case Lookup(dst=dst, key_val=key_val, fields=fields):
                    check_slot(key_val)
                    if dst.name in defined:
                        raise SyntaxReject(
                            f"duplicate SSA register assignment: {dst.name!r}",
                            code="DUPLICATE_REGISTER",
                        )
                    defined[dst.name] = fields
                case Calc(dst=dst, lhs=lhs, rhs=rhs):
                    check_slot(lhs)
                    check_slot(rhs)
                    if dst.name in defined:
                        raise SyntaxReject(
                            f"duplicate SSA register assignment: {dst.name!r}",
                            code="DUPLICATE_REGISTER",
                        )
                    defined[dst.name] = None
                case Call(dst=dst, args=args):
                    for arg in args:
                        check_slot(arg)
                    if dst.name in defined:
                        raise SyntaxReject(
                            f"duplicate SSA register assignment: {dst.name!r}",
                            code="DUPLICATE_REGISTER",
                        )
                    defined[dst.name] = None
                case ProposeWrite(key_val=key_val, value=value):
                    check_slot(key_val)
                    check_slot(value)
                    terminated = True
                case Emit(fields=emit_fields):
                    for ref in emit_fields:
                        check_slot(ref)
                    terminated = True
                case HaltClarify() | HaltResidual() | OutOfScope():
                    terminated = True
        if not terminated:
            raise SyntaxReject(
                "IR program must terminate with EMIT, PROPOSE_WRITE, HALT_CLARIFY, HALT_RESIDUAL, or OUT_OF_SCOPE",
                code="MISSING_TERMINAL",
            )


@dataclass(frozen=True, slots=True)
class TraceStep:
    op: str
    detail: str
    result: str


@dataclass(frozen=True, slots=True)
class PlanDiff:
    """Dry-run mutation plan emitted by PROPOSE_WRITE or mutating backend CALL; never auto-applied."""

    table: str
    key_col: str
    key_val: str
    field: str
    before: int | float | str
    after: int | float | str
    delta: int | float | None
    plan_hash: str
    unit: str | None = None
    world_identity: str | None = None
    backend_name: str | None = None
    backend_op: str | None = None
    backend_args: tuple[int | float | str, ...] = ()
    backend_params: str | None = None
    backend_target_identity: str | None = None


@dataclass(frozen=True, slots=True)
class VerifiedTrace:
    """Immutable deterministic execution trace; strictly excludes raw user prompts."""

    status: Literal["OK", "PLAN_READY", "HALT_CLARIFY", "HALT_RESIDUAL", "OUT_OF_SCOPE"]
    schema_id: str
    world_seed: int
    steps: tuple[TraceStep, ...]
    outputs: tuple[tuple[str, int | float | str], ...]
    halt_missing: tuple[str, ...]
    halt_candidate_ops: tuple[str, ...]
    out_of_scope_concept: str | None
    trace_hash: str
    halt_residual_span: str | None = None
    plan_diff: PlanDiff | None = None
    output_units: tuple[tuple[str, str | None], ...] = ()
