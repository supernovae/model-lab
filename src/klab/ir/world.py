"""Deterministic 4-op SQLite micro-world state machine with counterfactual re-seeding."""

from __future__ import annotations

import hashlib
import math
import os
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Self

from klab.canonical import canonical_digest
from klab.ir.ast import (
    BoundLiteral,
    Calc,
    ColumnRef,
    Emit,
    ExecutionError,
    HaltClarify,
    HaltResidual,
    IrProgram,
    Lookup,
    OutOfScope,
    PlanDiff,
    RegRef,
    Slot,
    TraceStep,
    UnboundVar,
    VerifiedTrace,
    canonical_scalar_key,
    format_number,
)

ColumnType = Literal["TEXT", "REAL", "INTEGER"]


@dataclass(frozen=True, slots=True)
class ColumnSpec:
    name: str
    col_type: ColumnType
    low: float = 0.0
    high: float = 100.0
    precision: int = 2
    unit: str = ""
    text_pool: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TableSpec:
    name: str
    key_col: str
    columns: tuple[ColumnSpec, ...]
    row_keys: tuple[str, ...]
    writable: bool | None = None

    def header_line(self) -> str:
        cols = ", ".join(
            f"{col.name}:{col.col_type}[{col.unit}]"
            if col.unit
            else f"{col.name}:{col.col_type}"
            for col in self.columns
        )
        rw_tag = ""
        if self.writable is True:
            rw_tag = " [rw]"
        elif self.writable is False:
            rw_tag = " [ro]"
        return f"table {self.name}{rw_tag} ( {cols} )"


@dataclass(frozen=True, slots=True)
class SchemaSpec:
    schema_id: str
    tables: tuple[TableSpec, ...]

    def header(self) -> str:
        return "\n".join(table.header_line() for table in self.tables)

    def table_map(self) -> dict[str, TableSpec]:
        return {table.name: table for table in self.tables}


def _seeded_u64(seed: int, *parts: str) -> int:
    h = hashlib.sha256()
    h.update(str(seed).encode("utf-8"))
    for part in parts:
        h.update(b"\x1f")
        h.update(part.encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "big")


def _cell_value(
    seed: int, table: str, row_key: str, col: ColumnSpec
) -> int | float | str:
    raw = _seeded_u64(seed, table, row_key, col.name)
    if col.col_type == "TEXT":
        if col.text_pool:
            return col.text_pool[raw % len(col.text_pool)]
        return f"v_{raw % 10000:04d}"
    frac = (raw % 1_000_000) / 1_000_000.0
    span = col.high - col.low
    if col.col_type == "INTEGER":
        return round(col.low + frac * span)
    return round(col.low + frac * span, col.precision)


def _format_value(val: float | str) -> str:
    if isinstance(val, str):
        return val
    return format_number(val)


def _build_trace_hash(
    *,
    status: str,
    schema_id: str,
    world_seed: int,
    steps: tuple[TraceStep, ...],
    outputs: tuple[tuple[str, int | float | str], ...],
    halt_missing: tuple[str, ...],
    halt_candidate_ops: tuple[str, ...],
    out_of_scope_concept: str | None,
    halt_residual_span: str | None = None,
    plan_diff: PlanDiff | None = None,
) -> str:
    payload: dict[str, object] = {
        "status": status,
        "schema_id": schema_id,
        "world_seed": world_seed,
        "steps": [{"op": s.op, "detail": s.detail, "result": s.result} for s in steps],
        "outputs": [[k, canonical_scalar_key(v)] for k, v in outputs],
        "halt_missing": list(halt_missing),
        "halt_candidate_ops": list(halt_candidate_ops),
        "out_of_scope_concept": out_of_scope_concept,
    }
    if halt_residual_span is not None:
        payload["halt_residual_span"] = halt_residual_span
    if plan_diff is not None:
        payload["plan_diff"] = {
            "table": plan_diff.table,
            "key_col": plan_diff.key_col,
            "key_val": plan_diff.key_val,
            "field": plan_diff.field,
            "before": canonical_scalar_key(plan_diff.before),
            "after": canonical_scalar_key(plan_diff.after),
            "delta": canonical_scalar_key(plan_diff.delta)
            if plan_diff.delta is not None
            else None,
            "plan_hash": plan_diff.plan_hash,
        }
    return canonical_digest(payload)


def sqlite_world_identity(conn: sqlite3.Connection, db_path: Path) -> str:
    """Compute a durable identity digest binding a SQLite DB file path, inode, and schema DDL."""
    resolved = Path(db_path).resolve()
    st = os.stat(resolved)
    ddl_rows = conn.execute(
        "SELECT type, name, tbl_name, sql FROM sqlite_master "
        "WHERE name NOT LIKE 'sqlite_%' ORDER BY type, name"
    ).fetchall()
    schema_ddl = [[str(r[0]), str(r[1]), str(r[2]), str(r[3] or "")] for r in ddl_rows]
    return canonical_digest(
        {
            "kind": "sqlite_file_v1",
            "resolved_path": str(resolved),
            "dev": int(st.st_dev),
            "ino": int(st.st_ino),
            "schema_ddl": schema_ddl,
        }
    )


class SqliteMicroWorld:
    """Ephemeral seeded SQLite state machine executing validated IR programs."""

    def __init__(
        self,
        schema: SchemaSpec,
        seed: int,
        *,
        db_path: Path | None = None,
        row_overrides: dict[str, dict[str, dict[str, int | float | str]]] | None = None,
    ) -> None:
        if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2**64:
            raise ValueError(f"world seed must be u64 in [0, 2^64), got {seed!r}")
        self.schema = schema
        self.seed = seed
        self._db_path = db_path
        self._tables = schema.table_map()
        target = ":memory:" if db_path is None else str(db_path)
        self._conn = sqlite3.connect(target)
        self._conn.row_factory = sqlite3.Row
        self._populate(row_overrides or {})
        self.world_identity: str | None = (
            sqlite_world_identity(self._conn, db_path) if db_path is not None else None
        )

    def _populate(
        self,
        row_overrides: dict[str, dict[str, dict[str, int | float | str]]],
    ) -> None:
        cur = self._conn.cursor()
        for table in self.schema.tables:
            col_defs = []
            for col in table.columns:
                suffix = " PRIMARY KEY" if col.name == table.key_col else " NOT NULL"
                col_defs.append(f'"{col.name}" {col.col_type}{suffix}')
            cur.execute(f'CREATE TABLE "{table.name}" ({", ".join(col_defs)})')
            col_names = [col.name for col in table.columns]
            placeholders = ", ".join("?" for _ in col_names)
            quoted_cols = ", ".join(f'"{name}"' for name in col_names)
            overrides_for_table = row_overrides.get(table.name, {})
            for row_key in table.row_keys:
                override_row = overrides_for_table.get(row_key, {})
                values = []
                for col in table.columns:
                    if col.name == table.key_col:
                        values.append(row_key)
                    elif col.name in override_row:
                        values.append(override_row[col.name])
                    else:
                        values.append(_cell_value(self.seed, table.name, row_key, col))
                cur.execute(
                    f'INSERT INTO "{table.name}" ({quoted_cols}) VALUES ({placeholders})',
                    values,
                )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def clone_counterfactual(self, new_seed: int) -> SqliteMicroWorld:
        """Clone schema and re-seed every cell with a counterfactual seed."""
        return SqliteMicroWorld(self.schema, new_seed)

    def fetch_row(self, table: str, key_val: str) -> dict[str, int | float | str]:
        spec = self._tables[table]
        row = self._conn.execute(
            f'SELECT * FROM "{spec.name}" WHERE "{spec.key_col}" = ?',
            (key_val,),
        ).fetchone()
        if row is None:
            raise ExecutionError(
                f"row {key_val!r} not found in {table!r}", code="MISSING_ROW"
            )
        return dict(row)

    def lookup_fields(
        self,
        *,
        table: str,
        key_col: str,
        key_val: float | str,
        fields: tuple[str, ...],
    ) -> dict[str, int | float | str]:
        if table not in self._tables:
            raise ExecutionError(f"unknown table {table!r}", code="UNKNOWN_TABLE")
        spec = self._tables[table]
        known_cols = {c.name for c in spec.columns}
        if key_col not in known_cols or any(f not in known_cols for f in fields):
            raise ExecutionError(
                f"unknown column in lookup on {table!r}", code="UNKNOWN_COLUMN"
            )
        quoted_fields = ", ".join(f'"{f}"' for f in fields)
        row = self._conn.execute(
            f'SELECT {quoted_fields} FROM "{table}" WHERE "{key_col}" = ?',
            (key_val,),
        ).fetchone()
        if row is None:
            raise ExecutionError(
                f"no row matching {table}.{key_col}={key_val!r}",
                code="MISSING_ROW",
            )
        return {f: row[f] for f in fields}

    def apply_checked_update(
        self,
        *,
        table: str,
        key_col: str,
        key_val: str,
        field: str,
        expected_before: float | str,
        new_value: float | str,
    ) -> dict[str, int | float | str]:
        """Optimistically checked SQLite UPDATE used only after explicit plan approval."""
        if table not in self._tables:
            raise ExecutionError(f"unknown table {table!r}", code="UNKNOWN_TABLE")
        spec = self._tables[table]
        known_cols = {c.name for c in spec.columns}
        if key_col not in known_cols or field not in known_cols:
            raise ExecutionError(
                f"unknown column in update on {table!r}", code="UNKNOWN_COLUMN"
            )
        if key_col != spec.key_col:
            raise ExecutionError(
                f"update key_col {key_col!r} must match primary key {spec.key_col!r} on {table!r}",
                code="INVALID_WRITE_KEY_COLUMN",
            )
        if field == key_col or field == spec.key_col:
            raise ExecutionError(
                f"cannot mutate key column {field!r} on {table!r}",
                code="IMMUTABLE_KEY_COLUMN",
            )
        current = self.lookup_fields(
            table=table, key_col=key_col, key_val=key_val, fields=(field,)
        )[field]
        if canonical_scalar_key(
            current, preserve_int_float_type=False
        ) != canonical_scalar_key(expected_before, preserve_int_float_type=False):
            raise ExecutionError(
                f"stale plan on {table}.{key_val}.{field}: expected {_format_value(expected_before)}, found {_format_value(current)}",
                code="STALE_PLAN",
            )
        cur = self._conn.execute(
            f'UPDATE "{table}" SET "{field}" = ? WHERE "{key_col}" = ?',
            (new_value, key_val),
        )
        if cur.rowcount != 1:
            self._conn.rollback()
            raise ExecutionError(
                f"expected single-row update on {table}.{key_val}, matched {cur.rowcount}",
                code="NON_UNIQUE_WRITE",
            )
        try:
            updated = self.fetch_row(table, key_val)
        except Exception:
            self._conn.rollback()
            raise
        self._conn.commit()
        return updated

    def execute(self, program: IrProgram) -> VerifiedTrace:
        """Execute a validated IrProgram deterministically and return VerifiedTrace."""
        regs: dict[str, dict[str, int | float | str] | int | float | str] = {}
        steps: list[TraceStep] = []

        def resolve(slot: Slot) -> int | float | str:
            match slot:
                case BoundLiteral(value=val):
                    return val
                case RegRef(name=name, field=field):
                    stored = regs[name]
                    if isinstance(stored, dict):
                        if field is not None:
                            return stored[field]
                        if len(stored) == 1:
                            return next(iter(stored.values()))
                        raise ExecutionError(
                            f"ambiguous multi-field register {name!r}",
                            code="AMBIGUOUS_REG",
                        )
                    if field is not None:
                        raise ExecutionError(
                            f"scalar register {name!r} has no field {field!r}",
                            code="INVALID_FIELD",
                        )
                    return stored
                case UnboundVar(symbol=sym):
                    raise ExecutionError(
                        f"cannot evaluate unbound symbol {sym!r}", code="UNBOUND_VAR"
                    )
                case ColumnRef(table=t, column=c):
                    raise ExecutionError(
                        f"bare ColumnRef {t}.{c} is not bound to a row",
                        code="UNBOUND_COLUMN",
                    )

        for op in program.ops:
            match op:
                case Lookup(
                    dst=dst,
                    table=table,
                    key_col=key_col,
                    key_val=key_val,
                    fields=fields,
                ):
                    if isinstance(key_val, UnboundVar):
                        return self._halt_trace(
                            steps,
                            missing=(key_val.symbol,),
                            candidate_ops=("LOOKUP",),
                        )
                    if table not in self._tables:
                        raise ExecutionError(
                            f"unknown table {table!r}", code="UNKNOWN_TABLE"
                        )
                    spec = self._tables[table]
                    known_cols = {c.name for c in spec.columns}
                    if key_col not in known_cols or any(
                        f not in known_cols for f in fields
                    ):
                        raise ExecutionError(
                            f"unknown column in lookup on {table!r}",
                            code="UNKNOWN_COLUMN",
                        )
                    resolved_key = resolve(key_val)
                    quoted_fields = ", ".join(f'"{f}"' for f in fields)
                    row = self._conn.execute(
                        f'SELECT {quoted_fields} FROM "{table}" WHERE "{key_col}" = ?',
                        (resolved_key,),
                    ).fetchone()
                    if row is None:
                        raise ExecutionError(
                            f"no row matching {table}.{key_col}={resolved_key!r}",
                            code="MISSING_ROW",
                        )
                    record = {f: row[f] for f in fields}
                    regs[dst.name] = record
                    rendered_vals = ",".join(
                        f"{f}={_format_value(record[f])}" for f in fields
                    )
                    steps.append(
                        TraceStep(
                            op="LOOKUP",
                            detail=f"{table}:{key_col}={_format_value(resolved_key)}",
                            result=rendered_vals,
                        )
                    )
                case Calc(dst=dst, func=func, lhs=lhs, rhs=rhs):
                    unbound = [
                        s.symbol for s in (lhs, rhs) if isinstance(s, UnboundVar)
                    ]
                    if unbound:
                        return self._halt_trace(
                            steps,
                            missing=tuple(dict.fromkeys(unbound)),
                            candidate_ops=("CALC",),
                        )
                    left = resolve(lhs)
                    right = resolve(rhs)
                    if isinstance(left, str) or isinstance(right, str):
                        raise ExecutionError(
                            f"CALC {func} requires numeric operands, got {left!r}, {right!r}",
                            code="TYPE_ERROR",
                        )
                    lf, rf = float(left), float(right)
                    if func == "ADD":
                        out: int | float = round(lf + rf, 6)
                    elif func == "SUB":
                        out = round(lf - rf, 6)
                    elif func == "MUL":
                        out = round(lf * rf, 6)
                    elif func == "DIV":
                        if abs(rf) < 1e-12:
                            raise ExecutionError("division by zero", code="DIV_ZERO")
                        out = round(lf / rf, 6)
                    elif func == "RATIO":
                        if abs(rf) < 1e-12:
                            raise ExecutionError(
                                "ratio denominator zero", code="DIV_ZERO"
                            )
                        out = round(lf / rf, 4)
                    elif func == "CMP":
                        if lf < rf - 1e-9:
                            out = -1
                        elif lf > rf + 1e-9:
                            out = 1
                        else:
                            out = 0
                    else:
                        raise ExecutionError(f"unsupported CALC func {func!r}")
                    if isinstance(out, float) and not math.isfinite(out):
                        raise ExecutionError(
                            "non-finite CALC result", code="NON_FINITE"
                        )
                    regs[dst.name] = out
                    steps.append(
                        TraceStep(
                            op="CALC",
                            detail=f"{func}:{_format_value(left)},{_format_value(right)}",
                            result=_format_value(out),
                        )
                    )
                case HaltClarify(missing=missing, candidate_ops=candidate_ops):
                    return self._halt_trace(
                        steps, missing=missing, candidate_ops=candidate_ops
                    )
                case HaltResidual(span=span):
                    step_tuple = tuple(steps)
                    trace_hash = _build_trace_hash(
                        status="HALT_RESIDUAL",
                        schema_id=self.schema.schema_id,
                        world_seed=self.seed,
                        steps=step_tuple,
                        outputs=(),
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                        halt_residual_span=span,
                    )
                    return VerifiedTrace(
                        status="HALT_RESIDUAL",
                        schema_id=self.schema.schema_id,
                        world_seed=self.seed,
                        steps=step_tuple,
                        outputs=(),
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                        trace_hash=trace_hash,
                        halt_residual_span=span,
                    )
                case OutOfScope(unknown_concept=concept):
                    step_tuple = tuple(steps)
                    trace_hash = _build_trace_hash(
                        status="OUT_OF_SCOPE",
                        schema_id=self.schema.schema_id,
                        world_seed=self.seed,
                        steps=step_tuple,
                        outputs=(),
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=concept,
                    )
                    return VerifiedTrace(
                        status="OUT_OF_SCOPE",
                        schema_id=self.schema.schema_id,
                        world_seed=self.seed,
                        steps=step_tuple,
                        outputs=(),
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=concept,
                        trace_hash=trace_hash,
                    )
                case Emit(fields=emit_fields):
                    outputs = tuple(
                        (ref.canonical(), resolve(ref)) for ref in emit_fields
                    )
                    step_tuple = tuple(steps)
                    trace_hash = _build_trace_hash(
                        status="OK",
                        schema_id=self.schema.schema_id,
                        world_seed=self.seed,
                        steps=step_tuple,
                        outputs=outputs,
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                    )
                    return VerifiedTrace(
                        status="OK",
                        schema_id=self.schema.schema_id,
                        world_seed=self.seed,
                        steps=step_tuple,
                        outputs=outputs,
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                        trace_hash=trace_hash,
                    )
        raise ExecutionError("program ended without terminal op")

    def _halt_trace(
        self,
        steps: list[TraceStep],
        *,
        missing: tuple[str, ...],
        candidate_ops: tuple[str, ...],
    ) -> VerifiedTrace:
        step_tuple = tuple(steps)
        trace_hash = _build_trace_hash(
            status="HALT_CLARIFY",
            schema_id=self.schema.schema_id,
            world_seed=self.seed,
            steps=step_tuple,
            outputs=(),
            halt_missing=missing,
            halt_candidate_ops=candidate_ops,
            out_of_scope_concept=None,
        )
        return VerifiedTrace(
            status="HALT_CLARIFY",
            schema_id=self.schema.schema_id,
            world_seed=self.seed,
            steps=step_tuple,
            outputs=(),
            halt_missing=missing,
            halt_candidate_ops=candidate_ops,
            out_of_scope_concept=None,
            trace_hash=trace_hash,
        )
