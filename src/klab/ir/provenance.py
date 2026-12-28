"""Static provenance verifier for candidate IR ASTs.

Every BoundLiteral (string or normalized numeric value) in an AST must appear
in the prompt or schema header, and every referenced table/column must exist in
the live schema header. Hallucinated defaults or fabricated constants are
rejected hard with :class:`ProvenanceError`.
"""

from __future__ import annotations

import math
import re

from klab.ir.ast import (
    BoundLiteral,
    Calc,
    Call,
    ColumnRef,
    Emit,
    HaltClarify,
    HaltResidual,
    IrProgram,
    Lookup,
    OutOfScope,
    ProposeWrite,
    ProvenanceError,
    Slot,
    UnboundVar,
)

_SCHEMA_LINE_RE = re.compile(
    r"^\s*(?:table\s+)?([A-Za-z_][A-Za-z0-9_]*)(?:\s*\[(?:ro|rw)\])?\s*\(([^()]*)\)\s*$"
)
_BACKEND_LINE_RE = re.compile(
    r"^\s*backend\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)\s*$"
)
_LINK_LINE_RE = re.compile(
    r"^\s*link\s+([A-Za-z_][A-Za-z0-9_]*)\s*->\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(([^()]*)\)\s*$"
)
_NUMERIC_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_])([+-]?(?:[0-9]+\.[0-9]+|[0-9]+))(?![A-Za-z0-9_])"
)


def parse_schema_capabilities(
    schema_header: str,
) -> tuple[dict[str, tuple[str, ...]], dict[str, frozenset[str]]]:
    """Parse table lines and ``backend name(OP1, OP2)`` capability declarations."""
    tables: dict[str, tuple[str, ...]] = {}
    backends_mut: dict[str, set[str]] = {}
    for raw_line in schema_header.replace(";", "\n").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        link_match = _LINK_LINE_RE.match(line)
        if link_match is not None:
            if not link_match.group(3).strip():
                raise ProvenanceError(
                    f"malformed link header line: {line!r}",
                    code="INVALID_SCHEMA_HEADER",
                )
            continue
        backend_match = _BACKEND_LINE_RE.match(line)
        if backend_match is not None:
            backend_name = backend_match.group(1)
            ops = {
                part.strip()
                for part in backend_match.group(2).split(",")
                if part.strip()
            }
            if not ops:
                raise ProvenanceError(
                    f"backend {backend_name!r} declares no ops",
                    code="INVALID_SCHEMA_HEADER",
                )
            backends_mut.setdefault(backend_name, set()).update(ops)
            continue
        match = _SCHEMA_LINE_RE.match(line)
        if match is None:
            raise ProvenanceError(
                f"malformed schema header line: {line!r}", code="INVALID_SCHEMA_HEADER"
            )
        table_name = match.group(1)
        cols: list[str] = []
        seen: set[str] = set()
        for part in match.group(2).split(","):
            entry = part.strip()
            if not entry:
                continue
            col_name = entry.split(":", 1)[0].strip()
            if not col_name:
                raise ProvenanceError(
                    f"empty column declaration in {table_name!r}",
                    code="INVALID_SCHEMA_HEADER",
                )
            if col_name not in seen:
                seen.add(col_name)
                cols.append(col_name)
        if not cols:
            raise ProvenanceError(
                f"table {table_name!r} declares no columns",
                code="INVALID_SCHEMA_HEADER",
            )
        tables[table_name] = tuple(cols)
    if not tables and not backends_mut:
        raise ProvenanceError("empty schema header", code="INVALID_SCHEMA_HEADER")
    return tables, {name: frozenset(ops) for name, ops in backends_mut.items()}


def parse_schema_header(schema_header: str) -> dict[str, frozenset[str]]:
    """Parse ``table(col1:TYPE, col2:TYPE, ...)`` lines into ``{table: {cols}}``."""
    tables, _ = parse_schema_capabilities(schema_header)
    return {table: frozenset(cols) for table, cols in tables.items()}


def _is_ident_char(ch: str) -> bool:
    return ch.isascii() and (ch.isalnum() or ch == "_")


def _contains_bounded_literal(text: str, lit: str) -> bool:
    """Return True iff ``lit`` appears in ``text`` respecting identifier boundaries.

    Prevents partial word/unit fragments like ``"deg"`` matching ``"degC"`` or
    ``"in"`` matching ``"spindle"``/``"into"`` while allowing exact unit tokens,
    entity keys, and punctuation-delimited paths like ``"src/core/engine.py"``.
    """
    if not lit:
        return False
    check_left = _is_ident_char(lit[0])
    check_right = _is_ident_char(lit[-1])
    start = 0
    n = len(text)
    m = len(lit)
    while start <= n - m:
        pos = text.find(lit, start)
        if pos == -1:
            return False
        end = pos + m
        prev_ok = (not check_left) or pos == 0 or not _is_ident_char(text[pos - 1])
        next_ok = (not check_right) or end == n or not _is_ident_char(text[end])
        if prev_ok and next_ok:
            return True
        start = pos + 1
    return False


def _contains_identifier(text: str, sym: str) -> bool:
    return (
        bool(sym)
        and re.search(rf"(?<![A-Za-z0-9_]){re.escape(sym)}(?![A-Za-z0-9_])", text)
        is not None
    )


def _extract_numeric_literals(text: str) -> tuple[float, ...]:
    values: list[float] = []
    for match in _NUMERIC_TOKEN_RE.finditer(text):
        val = float(match.group(1))
        if math.isfinite(val):
            values.append(val)
    return tuple(values)


def _check_literal(
    lit: BoundLiteral,
    *,
    haystack: str,
    haystack_numbers: tuple[float, ...],
) -> None:
    if isinstance(lit.value, str):
        if not _contains_bounded_literal(haystack, lit.value):
            raise ProvenanceError(
                f"fabricated string literal {lit.value!r} absent from prompt and schema",
                code="FABRICATED_LITERAL",
            )
        return
    target = float(lit.value)
    if not any(
        math.isclose(target, candidate, rel_tol=0.0, abs_tol=1e-9)
        for candidate in haystack_numbers
    ):
        raise ProvenanceError(
            f"fabricated numeric literal {lit.value!r} absent from prompt and schema",
            code="FABRICATED_LITERAL",
        )


def _check_slot(
    slot: Slot,
    *,
    schema_tables: dict[str, frozenset[str]],
    haystack: str,
    haystack_numbers: tuple[float, ...],
    terminates_with_emit: bool,
) -> None:
    match slot:
        case BoundLiteral():
            _check_literal(slot, haystack=haystack, haystack_numbers=haystack_numbers)
        case ColumnRef(table=table, column=column):
            if table not in schema_tables:
                raise ProvenanceError(
                    f"unknown table {table!r} in ColumnRef",
                    code="UNKNOWN_TABLE",
                )
            if column not in schema_tables[table]:
                raise ProvenanceError(
                    f"unknown column {column!r} on table {table!r}",
                    code="UNKNOWN_COLUMN",
                )
        case UnboundVar(symbol=sym):
            if terminates_with_emit:
                raise ProvenanceError(
                    f"unbound variable {sym!r} cannot appear in an EMIT program",
                    code="UNBOUND_IN_EMIT",
                )
        case _:
            return


def verify_static_provenance(prompt: str, schema_header: str, ast: IrProgram) -> None:
    """Verify every literal and schema reference in ``ast`` against ``prompt`` + ``schema_header``."""
    ordered_tables, backends = parse_schema_capabilities(schema_header)
    schema_tables = {table: frozenset(cols) for table, cols in ordered_tables.items()}
    key_cols = {cols[0] for cols in ordered_tables.values()}
    non_key_cols = {
        col for cols in ordered_tables.values() for col in cols[1:]
    } - key_cols
    haystack = f"{schema_header}\n{prompt}"
    haystack_numbers = _extract_numeric_literals(haystack)
    terminates_with_exec = isinstance(ast.ops[-1], (Emit, ProposeWrite))

    for op in ast.ops:
        match op:
            case Lookup(table=table, key_col=key_col, key_val=key_val, fields=fields):
                if table not in schema_tables:
                    raise ProvenanceError(
                        f"unknown table {table!r} in LOOKUP",
                        code="UNKNOWN_TABLE",
                    )
                cols = schema_tables[table]
                if key_col not in cols:
                    raise ProvenanceError(
                        f"unknown key column {key_col!r} on table {table!r}",
                        code="UNKNOWN_COLUMN",
                    )
                for field in fields:
                    if field not in cols:
                        raise ProvenanceError(
                            f"unknown field {field!r} on table {table!r}",
                            code="UNKNOWN_COLUMN",
                        )
                _check_slot(
                    key_val,
                    schema_tables=schema_tables,
                    haystack=haystack,
                    haystack_numbers=haystack_numbers,
                    terminates_with_emit=terminates_with_exec,
                )
            case Calc(lhs=lhs, rhs=rhs):
                _check_slot(
                    lhs,
                    schema_tables=schema_tables,
                    haystack=haystack,
                    haystack_numbers=haystack_numbers,
                    terminates_with_emit=terminates_with_exec,
                )
                _check_slot(
                    rhs,
                    schema_tables=schema_tables,
                    haystack=haystack,
                    haystack_numbers=haystack_numbers,
                    terminates_with_emit=terminates_with_exec,
                )
            case Call(backend=backend, op=backend_op, args=args):
                if backend not in backends:
                    raise ProvenanceError(
                        f"unknown backend {backend!r} in CALL",
                        code="UNKNOWN_BACKEND",
                    )
                if backend_op not in backends[backend]:
                    raise ProvenanceError(
                        f"unknown op {backend_op!r} on backend {backend!r}",
                        code="UNKNOWN_BACKEND_OP",
                    )
                for arg in args:
                    _check_slot(
                        arg,
                        schema_tables=schema_tables,
                        haystack=haystack,
                        haystack_numbers=haystack_numbers,
                        terminates_with_emit=terminates_with_exec,
                    )
            case ProposeWrite(
                table=table, key_col=key_col, key_val=key_val, field=field, value=value
            ):
                if table not in schema_tables:
                    raise ProvenanceError(
                        f"unknown table {table!r} in PROPOSE_WRITE",
                        code="UNKNOWN_TABLE",
                    )
                cols = schema_tables[table]
                if key_col not in cols:
                    raise ProvenanceError(
                        f"unknown key column {key_col!r} on table {table!r}",
                        code="UNKNOWN_COLUMN",
                    )
                if field not in cols:
                    raise ProvenanceError(
                        f"unknown target field {field!r} on table {table!r}",
                        code="UNKNOWN_COLUMN",
                    )
                primary_key = ordered_tables[table][0]
                if key_col != primary_key:
                    raise ProvenanceError(
                        f"PROPOSE_WRITE key_col {key_col!r} must be primary key {primary_key!r} on table {table!r}",
                        code="INVALID_WRITE_KEY_COLUMN",
                    )
                if field == key_col or field == primary_key:
                    raise ProvenanceError(
                        f"PROPOSE_WRITE cannot mutate key column {field!r} on table {table!r}",
                        code="IMMUTABLE_KEY_COLUMN",
                    )
                _check_slot(
                    key_val,
                    schema_tables=schema_tables,
                    haystack=haystack,
                    haystack_numbers=haystack_numbers,
                    terminates_with_emit=terminates_with_exec,
                )
                _check_slot(
                    value,
                    schema_tables=schema_tables,
                    haystack=haystack,
                    haystack_numbers=haystack_numbers,
                    terminates_with_emit=terminates_with_exec,
                )
            case HaltClarify(missing=missing):
                for sym in missing:
                    if sym in key_cols:
                        continue
                    if sym in non_key_cols:
                        raise ProvenanceError(
                            f"HALT_CLARIFY missing symbol {sym!r} is an existing non-key schema column",
                            code="INVALID_HALT_MISSING",
                        )
                    if not _contains_identifier(prompt, sym):
                        raise ProvenanceError(
                            f"HALT_CLARIFY missing symbol {sym!r} absent from prompt",
                            code="INVALID_HALT_MISSING",
                        )
            case HaltResidual(span=span):
                if not span.strip() or span not in prompt:
                    raise ProvenanceError(
                        f"HALT_RESIDUAL span {span!r} is not a verbatim substring of prompt",
                        code="INVALID_HALT_RESIDUAL_SPAN",
                    )
            case OutOfScope() | Emit():
                continue
