"""Pluggable deterministic multi-backend Step-Function Fabric for DarkMatter.

Executes a single flat-SSA IR DAG across heterogeneous deterministic engines
(SQLite tables, dimensional physics units, exact SymPy algebra, ripgrep-style
virtual repo forensics, and air-gapped multi-turn VerifiedTrace state handles)
plus dry-run gated ``PROPOSE_WRITE`` diff plans requiring explicit approval.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import math
import re
import sqlite3
import threading
import weakref
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import sympy as sp

from klab.canonical import canonical_digest
from klab.ir.ast import (
    BoundLiteral,
    Calc,
    Call,
    ColumnRef,
    Emit,
    ExecutionError,
    HaltClarify,
    HaltResidual,
    IrProgram,
    Lookup,
    OutOfScope,
    PlanDiff,
    ProposeWrite,
    RegRef,
    Slot,
    TraceStep,
    UnboundVar,
    VerifiedTrace,
    canonical_scalar_key,
)
from klab.ir.world import SqliteMicroWorld, _build_trace_hash, _format_value


@runtime_checkable
class FabricBackend(Protocol):
    """Deterministic callable backend registered into a ``BackendRegistry``."""

    @property
    def name(self) -> str: ...

    @property
    def ops(self) -> tuple[str, ...]: ...

    def capability_line(self) -> str: ...

    def call(
        self, op: str, args: tuple[int | float | str, ...]
    ) -> int | float | str: ...


# --- 1. Dimensional Physics Units Backend (pint-compatible, zero-dep) -------

# Each entry: (dimension, scale_to_base, offset_to_base)
# Base value = value * scale + offset; inverse: (base - offset) / scale
_UNIT_DEFS: dict[str, tuple[str, float, float]] = {
    # Temperature (base: Kelvin)
    "degK": ("temperature", 1.0, 0.0),
    "degC": ("temperature", 1.0, 273.15),
    "degF": ("temperature", 5.0 / 9.0, 459.67 * 5.0 / 9.0),
    # Pressure (base: Pa)
    "Pa": ("pressure", 1.0, 0.0),
    "kPa": ("pressure", 1_000.0, 0.0),
    "MPa": ("pressure", 1_000_000.0, 0.0),
    "bar": ("pressure", 100_000.0, 0.0),
    "psi": ("pressure", 6_894.757293168, 0.0),
    # Power (base: W)
    "mW": ("power", 0.001, 0.0),
    "W": ("power", 1.0, 0.0),
    "kW": ("power", 1_000.0, 0.0),
    "MW": ("power", 1_000_000.0, 0.0),
    "hp": ("power", 745.6998715822702, 0.0),
    # Energy (base: J)
    "J": ("energy", 1.0, 0.0),
    "Wh": ("energy", 3_600.0, 0.0),
    "kWh": ("energy", 3_600_000.0, 0.0),
    "MJ": ("energy", 1_000_000.0, 0.0),
    "BTU": ("energy", 1_055.05585262, 0.0),
    # Length (base: m)
    "m": ("length", 1.0, 0.0),
    "mm": ("length", 0.001, 0.0),
    "cm": ("length", 0.01, 0.0),
    "km": ("length", 1_000.0, 0.0),
    "ft": ("length", 0.3048, 0.0),
    "in": ("length", 0.0254, 0.0),
    # Volumetric flow (base: L/s)
    "lps": ("flow", 1.0, 0.0),
    "lpm": ("flow", 1.0 / 60.0, 0.0),
    "lph": ("flow", 1.0 / 3_600.0, 0.0),
    "gpm": ("flow", 3.785411784 / 60.0, 0.0),
    "m3_h": ("flow", 1_000.0 / 3_600.0, 0.0),
    # Mass (base: kg)
    "kg": ("mass", 1.0, 0.0),
    "g": ("mass", 0.001, 0.0),
    "lb": ("mass", 0.45359237, 0.0),
    "t": ("mass", 1_000.0, 0.0),
    # Time (base: s)
    "s": ("time", 1.0, 0.0),
    "ms": ("time", 0.001, 0.0),
    "us": ("time", 1e-6, 0.0),
    "min": ("time", 60.0, 0.0),
    # Force (base: N)
    "N": ("force", 1.0, 0.0),
    "kN": ("force", 1_000.0, 0.0),
    "lbf": ("force", 4.4482216152605, 0.0),
    # Electric potential / voltage (base: V)
    "mV": ("voltage", 0.001, 0.0),
    "V": ("voltage", 1.0, 0.0),
    "kV": ("voltage", 1_000.0, 0.0),
    # Torque (base: Nm)
    "Nm": ("torque", 1.0, 0.0),
    "kNm": ("torque", 1_000.0, 0.0),
    "lbf_ft": ("torque", 1.3558179483314004, 0.0),
    # Concentration / fraction (base: ppm)
    "ppb": ("concentration", 0.001, 0.0),
    "ppm": ("concentration", 1.0, 0.0),
    "pct": ("concentration", 10_000.0, 0.0),
    # Molarity (base: M)
    "pM": ("molarity", 1e-12, 0.0),
    "nM": ("molarity", 1e-9, 0.0),
    "uM": ("molarity", 1e-6, 0.0),
    "mM": ("molarity", 1e-3, 0.0),
    "M": ("molarity", 1.0, 0.0),
    # Mass concentration (base: g/L)
    "ng/mL": ("mass_concentration", 1e-6, 0.0),
    "ug/mL": ("mass_concentration", 1e-3, 0.0),
    "mg/mL": ("mass_concentration", 1.0, 0.0),
    "g/L": ("mass_concentration", 1.0, 0.0),
    # Mass dose (base: g/kg)
    "ug/kg": ("mass_dose", 1e-6, 0.0),
    "mg/kg": ("mass_dose", 1e-3, 0.0),
    "g/kg": ("mass_dose", 1.0, 0.0),
    # Molecular mass (base: Da)
    "Da": ("molecular_mass", 1.0, 0.0),
    "kDa": ("molecular_mass", 1_000.0, 0.0),
    # Data size (base: B, SI decimal powers matching kW/kPa/kDa)
    "B": ("data_size", 1.0, 0.0),
    "KB": ("data_size", 1_000.0, 0.0),
    "MB": ("data_size", 1_000_000.0, 0.0),
    "GB": ("data_size", 1_000_000_000.0, 0.0),
    "TB": ("data_size", 1_000_000_000_000.0, 0.0),
}

# Dimensions whose scale spans many orders of magnitude (e.g. 1e-7 M or B->TB)
# and must preserve exact IEEE-754 float64 precision without 4-decimal rounding.
_EXACT_FLOAT64_DIMENSIONS: frozenset[str] = frozenset(
    {"molarity", "mass_concentration", "mass_dose", "molecular_mass", "data_size"}
)


@dataclass(frozen=True, slots=True)
class Quantity:
    """Typed scalar carrying explicit physical dimension and unit metadata."""

    value: int | float
    dimension: str
    unit: str


def is_known_unit(unit: str) -> bool:
    """Return True iff ``unit`` is registered in the dimensional physics table."""
    return unit in _UNIT_DEFS


def unit_dimension(unit: str) -> str:
    """Return the physical dimension name for ``unit`` or raise ``UNKNOWN_UNIT``."""
    entry = _UNIT_DEFS.get(unit)
    if entry is None:
        raise ExecutionError(f"unknown unit {unit!r}", code="UNKNOWN_UNIT")
    return entry[0]


def make_quantity(value: float, unit: str) -> Quantity:
    """Construct a validated :class:`Quantity` for ``(value, unit)``."""
    return Quantity(value=value, dimension=unit_dimension(unit), unit=unit)


class UnitsBackend:
    """Strict dimensional-analysis conversion backend (pint-compatible)."""

    name: str = "units"
    ops: tuple[str, ...] = ("CONVERT",)

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def call(self, op: str, args: tuple[int | float | str, ...]) -> int | float | str:
        if op != "CONVERT":
            raise ExecutionError(
                f"unsupported units op {op!r}", code="UNKNOWN_BACKEND_OP"
            )
        if len(args) != 3:
            raise ExecutionError(
                f"units.CONVERT requires 3 args (value, src_unit, dst_unit), got {len(args)}",
                code="INVALID_ARITY",
            )
        raw_val, src_unit, dst_unit = args
        if isinstance(raw_val, (str, bool)):
            raise ExecutionError(
                f"units.CONVERT value must be numeric, got {raw_val!r}",
                code="TYPE_ERROR",
            )
        if not isinstance(src_unit, str) or not isinstance(dst_unit, str):
            raise ExecutionError(
                "units.CONVERT src_unit and dst_unit must be strings",
                code="TYPE_ERROR",
            )
        src_def = _UNIT_DEFS.get(src_unit)
        dst_def = _UNIT_DEFS.get(dst_unit)
        if src_def is None:
            raise ExecutionError(f"unknown unit {src_unit!r}", code="UNKNOWN_UNIT")
        if dst_def is None:
            raise ExecutionError(f"unknown unit {dst_unit!r}", code="UNKNOWN_UNIT")
        src_dim, src_scale, src_offset = src_def
        dst_dim, dst_scale, dst_offset = dst_def
        if src_dim != dst_dim:
            raise ExecutionError(
                f"cannot convert {src_unit!r} ({src_dim}) to {dst_unit!r} ({dst_dim})",
                code="DIMENSIONAL_MISMATCH",
            )
        if not math.isfinite(float(raw_val)):
            raise ExecutionError("non-finite unit conversion", code="NON_FINITE")
        if src_dim in _EXACT_FLOAT64_DIMENSIONS:
            exact = (
                sp.Rational(str(raw_val)) * sp.Rational(str(src_scale))
            ) / sp.Rational(str(dst_scale))
            out = float(exact)
        else:
            base_val = float(raw_val) * src_scale + src_offset
            out = round((base_val - dst_offset) / dst_scale, 4)
        if not math.isfinite(out):
            raise ExecutionError("non-finite unit conversion", code="NON_FINITE")
        return out


# --- 2. Exact Symbolic Algebra Backend (SymPy) ------------------------------


def _to_rational(val: float | str, label: str) -> sp.Rational:
    if isinstance(val, (str, bool)):
        raise ExecutionError(
            f"sympy {label} must be numeric, got {val!r}", code="TYPE_ERROR"
        )
    if isinstance(val, float) and not math.isfinite(val):
        raise ExecutionError(f"non-finite sympy operand {val!r}", code="NON_FINITE")
    return sp.Rational(str(val))


class SympyBackend:
    """Exact rational symbolic algebra backend powered by ``sympy``."""

    name: str = "sympy"
    ops: tuple[str, ...] = ("SOLVE_LINEAR", "POLY_EVAL", "EXACT_RATIO")

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def call(self, op: str, args: tuple[int | float | str, ...]) -> int | float | str:
        if op == "SOLVE_LINEAR":
            if len(args) != 3:
                raise ExecutionError(
                    f"sympy.SOLVE_LINEAR requires 3 args (a, b, c) for a*x + b = c, got {len(args)}",
                    code="INVALID_ARITY",
                )
            a = _to_rational(args[0], "a")
            b = _to_rational(args[1], "b")
            c = _to_rational(args[2], "c")
            if a == 0:
                raise ExecutionError(
                    "singular linear equation (a = 0)", code="SINGULAR_EQUATION"
                )
            sol = (c - b) / a
            return round(float(sol), 4)
        if op == "POLY_EVAL":
            if len(args) != 4:
                raise ExecutionError(
                    f"sympy.POLY_EVAL requires 4 args (a, b, c, x) for a*x^2 + b*x + c, got {len(args)}",
                    code="INVALID_ARITY",
                )
            a = _to_rational(args[0], "a")
            b = _to_rational(args[1], "b")
            c = _to_rational(args[2], "c")
            x_val = _to_rational(args[3], "x")
            expr = a * x_val**2 + b * x_val + c
            return round(float(expr), 4)
        if op == "EXACT_RATIO":
            if len(args) != 2:
                raise ExecutionError(
                    f"sympy.EXACT_RATIO requires 2 args (num, den), got {len(args)}",
                    code="INVALID_ARITY",
                )
            num = _to_rational(args[0], "num")
            den = _to_rational(args[1], "den")
            if den == 0:
                raise ExecutionError(
                    "sympy exact ratio denominator is zero", code="DIV_ZERO"
                )
            return round(float(num / den), 4)
        raise ExecutionError(f"unsupported sympy op {op!r}", code="UNKNOWN_BACKEND_OP")


# --- 3. Virtual Repo Forensics Backend (ripgrep-style) ----------------------


def _repo_u64(seed: int, *parts: str) -> int:
    h = hashlib.sha256()
    h.update(str(seed).encode("utf-8"))
    for part in parts:
        h.update(b"\x1e")
        h.update(part.encode("utf-8"))
    return int.from_bytes(h.digest()[:8], "big")


@dataclass(frozen=True, slots=True)
class RepoFileSpec:
    path: str
    symbols: tuple[str, ...]
    min_lines: int = 20
    max_lines: int = 140


class RepoBackend:
    """Deterministic ripgrep-style codebase search backend (virtual or sandboxed root)."""

    name: str = "repo"
    ops: tuple[str, ...] = ("GREP_COUNT", "LINE_COUNT")
    _MAX_FILE_BYTES: int = 4 * 1024 * 1024

    def __init__(
        self,
        files: dict[str, tuple[str, ...]] | None = None,
        *,
        root_dir: Path | str | None = None,
    ) -> None:
        self._files = dict(files or {})
        self._root_dir: Path | None = (
            Path(root_dir).resolve() if root_dir is not None else None
        )
        if self._root_dir is not None and not self._root_dir.is_dir():
            raise ValueError(f"repo_root directory does not exist: {self._root_dir}")

    @classmethod
    def from_directory(cls, root_dir: Path | str) -> RepoBackend:
        """Create a strictly contained read-only repo backend rooted at ``root_dir``."""
        return cls(files={}, root_dir=root_dir)

    def _resolve_contained_path(self, rel_path: str) -> Path:
        assert self._root_dir is not None
        if not rel_path or "\x00" in rel_path:
            raise ExecutionError(
                f"invalid repo path {rel_path!r}", code="PATH_ESCAPE_DENIED"
            )
        candidate = Path(rel_path)
        if candidate.is_absolute():
            raise ExecutionError(
                f"absolute path {rel_path!r} escapes repo_root",
                code="PATH_ESCAPE_DENIED",
            )
        resolved = (self._root_dir / candidate).resolve()
        try:
            resolved.relative_to(self._root_dir)
        except ValueError as exc:
            raise ExecutionError(
                f"path {rel_path!r} escapes repo_root", code="PATH_ESCAPE_DENIED"
            ) from exc
        if not resolved.is_file():
            raise ExecutionError(f"missing repo file {rel_path!r}", code="MISSING_FILE")
        if resolved.stat().st_size > self._MAX_FILE_BYTES:
            raise ExecutionError(
                f"repo file {rel_path!r} exceeds size limit", code="FILE_TOO_LARGE"
            )
        return resolved

    def _read_lines(self, path: str) -> tuple[str, ...]:
        if self._root_dir is not None:
            resolved = self._resolve_contained_path(path)
            return tuple(
                resolved.read_text(encoding="utf-8", errors="replace").splitlines()
            )
        lines = self._files.get(path)
        if lines is None:
            raise ExecutionError(f"missing repo file {path!r}", code="MISSING_FILE")
        return lines

    @classmethod
    def from_seed(cls, seed: int, specs: tuple[RepoFileSpec, ...]) -> RepoBackend:
        """Deterministically materialize counterfactual repo files from ``seed``."""
        files: dict[str, tuple[str, ...]] = {}
        for spec in specs:
            raw_len = _repo_u64(seed, "len", spec.path)
            span = max(1, spec.max_lines - spec.min_lines + 1)
            total_lines = spec.min_lines + (raw_len % span)
            lines: list[str] = []
            # Seed deterministic occurrences for every symbol in spec.symbols.
            sym_counts: dict[str, int] = {}
            for sym in spec.symbols:
                raw_cnt = _repo_u64(seed, "cnt", spec.path, sym)
                # Keep count bounded by total_lines // len(symbols) so lines are clean.
                max_per = max(1, min(18, total_lines // max(1, len(spec.symbols))))
                sym_counts[sym] = 1 + (raw_cnt % max_per)
            for sym, cnt in sym_counts.items():
                for idx in range(cnt):
                    lines.append(f"def {sym}_{idx}(): return {sym}")
            while len(lines) < total_lines:
                lines.append(f"# filler line {len(lines)}")
            files[spec.path] = tuple(lines[:total_lines])
        return cls(files)

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def file_paths(self) -> tuple[str, ...]:
        return tuple(self._files.keys())

    def call(self, op: str, args: tuple[int | float | str, ...]) -> int | float | str:
        if op == "GREP_COUNT":
            if len(args) != 2:
                raise ExecutionError(
                    f"repo.GREP_COUNT requires 2 args (path, pattern), got {len(args)}",
                    code="INVALID_ARITY",
                )
            path, pattern = args
            if not isinstance(path, str) or not isinstance(pattern, str):
                raise ExecutionError(
                    "repo.GREP_COUNT path and pattern must be strings",
                    code="TYPE_ERROR",
                )
            lines = self._read_lines(path)
            return sum(1 for line in lines if pattern in line)
        if op == "LINE_COUNT":
            if len(args) != 1:
                raise ExecutionError(
                    f"repo.LINE_COUNT requires 1 arg (path), got {len(args)}",
                    code="INVALID_ARITY",
                )
            path = args[0]
            if not isinstance(path, str):
                raise ExecutionError(
                    "repo.LINE_COUNT path must be a string", code="TYPE_ERROR"
                )
            lines = self._read_lines(path)
            return len(lines)
        raise ExecutionError(f"unsupported repo op {op!r}", code="UNKNOWN_BACKEND_OP")


# --- 3b. Generic SQLite FTS5 Full-Text Search Backend (READ_ONLY) -----------

_SQL_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _require_sql_ident(name: str, label: str) -> str:
    if not isinstance(name, str) or not _SQL_IDENT_RE.fullmatch(name):
        raise ValueError(f"invalid SQL identifier for {label}: {name!r}")
    return name


def _normalize_fts_query(raw: str) -> str:
    """Turn a plain text query into a safe FTS5 MATCH expression."""
    tokens = re.findall(r"[A-Za-z0-9_]+", raw)
    if not tokens:
        raise ExecutionError(
            f"empty FTS search query: {raw!r}", code="INVALID_FTS_QUERY"
        )
    return " AND ".join(f'"{tok}"' for tok in tokens)


class FtsBackend:
    """Generic READ_ONLY SQLite FTS5 document search backend (zero domain logic)."""

    name: str = "fts"
    ops: tuple[str, ...] = ("SEARCH", "GET_DOC", "COUNT")

    def __init__(
        self,
        *,
        db_path: Path | str | None = None,
        table: str,
        id_col: str = "doc_id",
        text_col: str = "body",
        meta_cols: Sequence[str] = (),
        docs: Sequence[Mapping[str, str]] | None = None,
    ) -> None:
        if db_path is None and docs is None:
            raise ValueError("FtsBackend requires either db_path or in-memory docs")
        if db_path is not None and docs is not None:
            raise ValueError("FtsBackend accepts either db_path or docs, not both")
        self._db_path: Path | None = (
            Path(db_path).resolve() if db_path is not None else None
        )
        if self._db_path is not None and not self._db_path.is_file():
            raise FileNotFoundError(f"FTS SQLite database not found: {self._db_path}")
        self._table = _require_sql_ident(table, "table")
        self._id_col = _require_sql_ident(id_col, "id_col")
        self._text_col = _require_sql_ident(text_col, "text_col")
        if isinstance(meta_cols, (str, bytes)):
            raise TypeError(
                "fts 'meta_cols' must be a sequence of column names, not a string"
            )
        self._meta_cols = tuple(_require_sql_ident(c, "meta_col") for c in meta_cols)
        self._docs: tuple[tuple[str, ...], ...] | None = None
        self._mem_conn: sqlite3.Connection | None = None
        self._mem_lock = threading.Lock()
        self._finalizer: weakref.finalize | None = None
        if docs is not None:
            all_cols = (self._id_col, *self._meta_cols, self._text_col)
            self._docs = tuple(tuple(str(d[c]) for c in all_cols) for d in docs)
            conn = sqlite3.connect(":memory:", check_same_thread=False)
            conn.row_factory = sqlite3.Row
            col_expr = ", ".join(f'"{c}"' for c in all_cols)
            placeholders = ", ".join("?" for _ in all_cols)
            conn.execute(f'CREATE VIRTUAL TABLE "{self._table}" USING fts5({col_expr})')
            conn.executemany(
                f'INSERT INTO "{self._table}" ({col_expr}) VALUES ({placeholders})',
                self._docs,
            )
            conn.execute("PRAGMA query_only = ON")
            self._mem_conn = conn
            self._finalizer = weakref.finalize(self, conn.close)

    def close(self) -> None:
        """Close the cached in-memory FTS5 connection if present."""
        if self._finalizer is not None and self._finalizer.alive:
            self._finalizer()
        self._mem_conn = None

    @classmethod
    def from_docs(
        cls,
        *,
        table: str,
        docs: Sequence[Mapping[str, str]],
        id_col: str = "doc_id",
        text_col: str = "body",
        meta_cols: Sequence[str] = (),
    ) -> FtsBackend:
        """Create an in-memory READ_ONLY SQLite FTS5 backend from immutable doc rows."""
        return cls(
            db_path=None,
            table=table,
            id_col=id_col,
            text_col=text_col,
            meta_cols=meta_cols,
            docs=docs,
        )

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def _connect(self) -> sqlite3.Connection:
        assert self._db_path is not None
        conn = sqlite3.connect(f"file:{self._db_path}?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    @contextlib.contextmanager
    def _query_conn(self) -> Iterator[sqlite3.Connection]:
        if self._mem_conn is not None:
            with self._mem_lock:
                yield self._mem_conn
            return
        with contextlib.closing(self._connect()) as conn:
            yield conn

    def call(self, op: str, args: tuple[int | float | str, ...]) -> int | float | str:
        if op == "SEARCH":
            if len(args) != 1 or not isinstance(args[0], str):
                raise ExecutionError(
                    "fts.SEARCH requires 1 string arg (query)", code="INVALID_ARITY"
                )
            match_expr = _normalize_fts_query(args[0])
            sel_cols = ", ".join(
                f'"{c}"' for c in (self._id_col, *self._meta_cols, self._text_col)
            )
            sql = (
                f'SELECT {sel_cols} FROM "{self._table}" '
                f'WHERE "{self._table}" MATCH ? '
                f'ORDER BY bm25("{self._table}"), "{self._id_col}" ASC LIMIT 3'
            )
            with self._query_conn() as conn:
                rows = conn.execute(sql, (match_expr,)).fetchall()
            if not rows:
                return "NO_MATCH"
            parts: list[str] = []
            for row in rows:
                doc_id = str(row[self._id_col])
                meta = ", ".join(
                    f"{c}={row[c]}" for c in self._meta_cols if row[c] is not None
                )
                snippet = str(row[self._text_col]).strip()
                if len(snippet) > 160:
                    snippet = snippet[:157] + "..."
                prefix = f"{doc_id} ({meta})" if meta else doc_id
                parts.append(f"{prefix}: {snippet}")
            return " | ".join(parts)
        if op == "GET_DOC":
            if len(args) != 1 or not isinstance(args[0], str):
                raise ExecutionError(
                    "fts.GET_DOC requires 1 string arg (doc_id)", code="INVALID_ARITY"
                )
            sel_cols = ", ".join(
                f'"{c}"' for c in (self._id_col, *self._meta_cols, self._text_col)
            )
            sql = f'SELECT {sel_cols} FROM "{self._table}" WHERE "{self._id_col}" = ? LIMIT 1'
            with self._query_conn() as conn:
                row = conn.execute(sql, (args[0],)).fetchone()
            if row is None:
                raise ExecutionError(
                    f"document {args[0]!r} not found in FTS table {self._table!r}",
                    code="MISSING_DOC",
                )
            meta = ", ".join(
                f"{c}={row[c]}" for c in self._meta_cols if row[c] is not None
            )
            body = str(row[self._text_col]).strip()
            return (
                f"{row[self._id_col]} ({meta}): {body}"
                if meta
                else f"{row[self._id_col]}: {body}"
            )
        if op == "COUNT":
            if len(args) != 1 or not isinstance(args[0], str):
                raise ExecutionError(
                    "fts.COUNT requires 1 string arg (query)", code="INVALID_ARITY"
                )
            match_expr = _normalize_fts_query(args[0])
            sql = f'SELECT COUNT(*) FROM "{self._table}" WHERE "{self._table}" MATCH ?'
            with self._query_conn() as conn:
                row = conn.execute(sql, (match_expr,)).fetchone()
            return int(row[0]) if row is not None else 0
        raise ExecutionError(f"unsupported fts op {op!r}", code="UNKNOWN_BACKEND_OP")


# --- 4. Air-Gapped Multi-Turn VerifiedTrace & CommittedReceipt State --------


def _compute_receipt_hash(
    *,
    schema_id: str,
    world_seed: int,
    table: str,
    key_col: str,
    key_val: str,
    field: str,
    before: float | str,
    committed_value: float | str,
    plan_hash: str,
    unit: str | None = None,
    world_identity: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "schema_id": schema_id,
        "world_seed": world_seed,
        "table": table,
        "key_col": key_col,
        "key_val": key_val,
        "field": field,
        "before": canonical_scalar_key(before),
        "committed_value": canonical_scalar_key(committed_value),
        "plan_hash": plan_hash,
    }
    if unit is not None:
        payload["unit"] = unit
    if world_identity:
        payload["world_identity"] = world_identity
    return canonical_digest(payload)


@dataclass(frozen=True, slots=True)
class CommittedReceipt:
    """Immutable post-commit database receipt returned by ``apply_plan``.

    Separates verified post-commit DB state (read back from SQLite after
    ``COMMIT``) from unapplied ``PLAN_READY`` drafts. Implements mapping-style
    read access (``receipt[col]``) to the committed row for compatibility.
    """

    schema_id: str
    world_seed: int
    table: str
    key_col: str
    key_val: str
    field: str
    before: int | float | str
    committed_value: int | float | str
    plan_hash: str
    receipt_hash: str
    row: tuple[tuple[str, int | float | str], ...]
    unit: str | None = None
    world_identity: str | None = None

    def verify_hash(self) -> None:
        """Recompute and verify ``receipt_hash`` and committed row consistency."""
        expected = _compute_receipt_hash(
            schema_id=self.schema_id,
            world_seed=self.world_seed,
            table=self.table,
            key_col=self.key_col,
            key_val=self.key_val,
            field=self.field,
            before=self.before,
            committed_value=self.committed_value,
            plan_hash=self.plan_hash,
            unit=self.unit,
            world_identity=self.world_identity,
        )
        if self.receipt_hash != expected:
            raise ExecutionError(
                "CommittedReceipt receipt_hash mismatch; refusing tampered receipt",
                code="RECEIPT_HASH_MISMATCH",
            )
        row_val = self.get(self.field)
        if row_val is None or canonical_scalar_key(
            row_val, preserve_int_float_type=False
        ) != canonical_scalar_key(self.committed_value, preserve_int_float_type=False):
            raise ExecutionError(
                "CommittedReceipt row value does not match committed_value",
                code="RECEIPT_HASH_MISMATCH",
            )

    def row_dict(self) -> dict[str, int | float | str]:
        return dict(self.row)

    def __getitem__(self, col: str) -> int | float | str:
        for k, v in self.row:
            if k == col:
                return v
        raise KeyError(col)

    def __contains__(self, col: object) -> bool:
        return any(k == col for k, _ in self.row)

    def get(
        self, col: str, default: float | str | None = None
    ) -> int | float | str | None:
        for k, v in self.row:
            if k == col:
                return v
        return default

    def keys(self) -> tuple[str, ...]:
        return tuple(k for k, _ in self.row)

    def items(self) -> tuple[tuple[str, int | float | str], ...]:
        return self.row


class StateBackend:
    """Multi-turn state backend exposing ONLY verified prior-turn trace scalars & units."""

    name: str = "state"
    ops: tuple[str, ...] = ("GET",)

    def __init__(
        self,
        handles: dict[str, int | float | str],
        *,
        units: Mapping[str, str | None] | None = None,
    ) -> None:
        self._handles = dict(handles)
        self._units: dict[str, str | None] = {
            h: (units.get(h) if units is not None else None) for h in self._handles
        }

    def unit_for(self, handle: str) -> str | None:
        """Return the physical unit preserved for ``handle``, or ``None``."""
        return self._units.get(handle)

    @classmethod
    def from_committed(
        cls, named_receipts: dict[str, CommittedReceipt]
    ) -> StateBackend:
        """Bind post-commit database values & units strictly from :class:`CommittedReceipt`."""
        handles: dict[str, int | float | str] = {}
        units: dict[str, str | None] = {}
        for handle, receipt in named_receipts.items():
            if not isinstance(receipt, CommittedReceipt):
                raise ExecutionError(
                    f"expected CommittedReceipt for handle {handle!r}, got {type(receipt).__name__}",
                    code="UNCOMMITTED_PLAN_STATE",
                )
            receipt.verify_hash()
            handles[handle] = receipt.committed_value
            units[handle] = receipt.unit
        return cls(handles, units=units)

    @classmethod
    def from_traces(
        cls,
        named_traces: dict[str, VerifiedTrace | CommittedReceipt],
        *,
        allow_draft_plan: bool = False,
    ) -> StateBackend:
        """Bind verified prior-turn outputs/units or post-commit receipts.

        Uncommitted ``PLAN_READY`` drafts are refused with
        ``UNCOMMITTED_PLAN_STATE`` unless ``allow_draft_plan=True`` is
        explicitly passed (for pre-commit draft revision turns).
        """
        handles: dict[str, int | float | str] = {}
        units: dict[str, str | None] = {}
        for handle, item in named_traces.items():
            if isinstance(item, CommittedReceipt):
                item.verify_hash()
                handles[handle] = item.committed_value
                units[handle] = item.unit
            elif item.status == "OK" and item.outputs:
                handles[handle] = item.outputs[-1][1]
                units[handle] = item.output_units[-1][1] if item.output_units else None
            elif item.status == "PLAN_READY" and item.plan_diff is not None:
                if not allow_draft_plan:
                    raise ExecutionError(
                        f"cannot bind uncommitted PLAN_READY draft to handle {handle!r}; "
                        "commit via apply_plan and pass CommittedReceipt (or set allow_draft_plan=True for draft revision)",
                        code="UNCOMMITTED_PLAN_STATE",
                    )
                handles[handle] = item.plan_diff.after
                units[handle] = item.plan_diff.unit
            else:
                raise ExecutionError(
                    f"cannot bind non-value trace status {item.status!r} to handle {handle!r}",
                    code="INVALID_STATE_TRACE",
                )
        return cls(handles, units=units)

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"

    def handle_names(self) -> tuple[str, ...]:
        return tuple(self._handles.keys())

    def call(self, op: str, args: tuple[int | float | str, ...]) -> int | float | str:
        if op != "GET":
            raise ExecutionError(
                f"unsupported state op {op!r}", code="UNKNOWN_BACKEND_OP"
            )
        if len(args) != 1 or not isinstance(args[0], str):
            raise ExecutionError(
                "state.GET requires 1 string handle argument", code="INVALID_ARITY"
            )
        handle = args[0]
        if handle not in self._handles:
            raise ExecutionError(
                f"unknown verified-trace handle {handle!r}", code="UNKNOWN_HANDLE"
            )
        return self._handles[handle]


# --- Registry & Multi-Backend Step-Function Fabric Runner -------------------


def canonical_backend_params(params: Mapping[str, Any] | None) -> str:
    """Return a canonical, key-sorted JSON digest representation of backend params."""
    if not params:
        return "{}"
    return json.dumps(
        dict(params), sort_keys=True, separators=(",", ":"), allow_nan=False
    )


class BackendRegistry:
    """Ordered registry of deterministic backends attached to a StepFabricRunner."""

    def __init__(
        self,
        backends: tuple[FabricBackend, ...] = (),
        *,
        mutating_ops: Mapping[str, tuple[str, ...]] | None = None,
        backend_params: Mapping[str, Mapping[str, Any] | None] | None = None,
    ) -> None:
        self._backends: dict[str, FabricBackend] = {}
        self._mutating_ops: dict[str, frozenset[str]] = {}
        self._backend_params: dict[str, str] = {}
        explicit_mut = dict(mutating_ops or {})
        explicit_params = dict(backend_params or {})
        for backend in backends:
            self.register(
                backend,
                mutating_ops=explicit_mut.get(backend.name),
                params=explicit_params.get(backend.name),
            )

    def register(
        self,
        backend: FabricBackend,
        *,
        mutating_ops: Sequence[str] | None = None,
        params: Mapping[str, Any] | None = None,
    ) -> None:
        if backend.name in self._backends:
            raise ValueError(f"duplicate backend registration: {backend.name!r}")
        self._backends[backend.name] = backend
        self._backend_params[backend.name] = canonical_backend_params(params)
        declared: set[str] = set(getattr(backend, "mutating_ops", ()) or ())
        if mutating_ops is not None:
            declared.update(mutating_ops)
        try:
            declared.update(backend_spec(backend.name).mutating_ops)
        except ValueError:
            pass
        self._mutating_ops[backend.name] = frozenset(declared)

    def backend_params_canonical(self, name: str) -> str:
        """Return canonicalized JSON params bound to registered backend ``name``."""
        return self._backend_params.get(name, "{}")

    def backend_target_identity(self, name: str) -> str | None:
        """Return optional plugin-supplied ``target_identity()`` string for ``name``."""
        backend = self.get(name)
        target_fn = getattr(backend, "target_identity", None)
        if callable(target_fn):
            val = target_fn()
            return str(val) if val is not None else None
        return None

    def is_mutating_op(self, backend_name: str, op: str) -> bool:
        """Return True iff ``backend_name.op`` is declared MUTATING."""
        return op in self._mutating_ops.get(backend_name, frozenset())

    def capability_lines(self) -> tuple[str, ...]:
        return tuple(b.capability_line() for b in self._backends.values())

    def get(self, name: str) -> FabricBackend:
        backend = self._backends.get(name)
        if backend is None:
            raise ExecutionError(
                f"unregistered backend {name!r}", code="UNKNOWN_BACKEND"
            )
        return backend

    def call(
        self, backend_name: str, op: str, args: tuple[int | float | str, ...]
    ) -> int | float | str:
        return self.get(backend_name).call(op, args)

    @classmethod
    def from_names(
        cls,
        names: Sequence[str],
        *,
        params: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> BackendRegistry:
        """Construct a registry from built-in and ``klab.backends`` entry-point names."""
        params_map = params or {}
        instances = []
        mut_map: dict[str, tuple[str, ...]] = {}
        for name in names:
            spec = backend_spec(name)
            instances.append(build_backend(name, params_map.get(name)))
            if spec.mutating_ops:
                mut_map[name] = spec.mutating_ops
        return cls(tuple(instances), mutating_ops=mut_map, backend_params=params_map)


# --- 5. Pluggable Entry-Point Registry (`klab.backends`) --------------------

BACKEND_ENTRY_POINT_GROUP = "klab.backends"
_BACKEND_NAME_RE = re.compile(r"[a-z][a-z0-9_]{0,63}")
_BACKEND_OP_RE = re.compile(r"[A-Z][A-Z0-9_]{0,63}")

BackendBuilder = Callable[[Mapping[str, Any] | None], FabricBackend]


@dataclass(frozen=True, slots=True)
class BackendSpec:
    """Typed declaration of one deterministic backend registered in ``klab.backends``.

    External packages expose custom backends without modifying Lab core by
    declaring an entry point in the ``klab.backends`` group whose name matches
    ``BackendSpec.name``::

        [project.entry-points."klab.backends"]
        "duckdb" = "my_pkg.duckdb_backend:BACKEND_SPEC"
    """

    name: str
    ops: tuple[str, ...]
    build: BackendBuilder
    mutating_ops: tuple[str, ...] = ()
    description: str = ""
    source: str = "klab"

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _BACKEND_NAME_RE.fullmatch(self.name):
            raise ValueError(
                f"backend name must be lowercase letters, digits and underscores: {self.name!r}"
            )
        if not self.ops:
            raise ValueError(f"backend {self.name!r} must declare at least one op")
        for op in self.ops:
            if not isinstance(op, str) or not _BACKEND_OP_RE.fullmatch(op):
                raise ValueError(
                    f"backend {self.name!r} op must be UPPER_SNAKE_CASE: {op!r}"
                )
        for mop in self.mutating_ops:
            if mop not in self.ops:
                raise ValueError(
                    f"mutating op {mop!r} on backend {self.name!r} must be listed in ops"
                )
        if not callable(self.build):
            raise TypeError(f"backend {self.name!r} build must be callable")

    def capability_line(self) -> str:
        return f"backend {self.name}({', '.join(self.ops)})"


def _build_units_backend(params: Mapping[str, Any] | None) -> FabricBackend:
    if params:
        raise ValueError("built-in 'units' backend accepts no parameters")
    return UnitsBackend()


def _build_sympy_backend(params: Mapping[str, Any] | None) -> FabricBackend:
    if params:
        raise ValueError("built-in 'sympy' backend accepts no parameters")
    return SympyBackend()


def _build_repo_backend(params: Mapping[str, Any] | None) -> FabricBackend:
    cfg = dict(params or {})
    if not cfg:
        return RepoBackend({})
    keys = set(cfg)
    if keys == {"repo_root"}:
        return RepoBackend.from_directory(Path(str(cfg["repo_root"])))
    if keys == {"files"}:
        raw_files = cfg["files"]
        if not isinstance(raw_files, Mapping):
            raise ValueError("repo backend 'files' param must map path -> lines")
        files = {
            str(path): tuple(str(line) for line in lines)
            for path, lines in raw_files.items()
        }
        return RepoBackend(files)
    if keys == {"seed", "specs"}:
        specs = tuple(
            s if isinstance(s, RepoFileSpec) else RepoFileSpec(**dict(s))
            for s in cfg["specs"]
        )
        return RepoBackend.from_seed(int(cfg["seed"]), specs)
    raise ValueError(
        "built-in 'repo' backend accepts {'repo_root': ...}, {'files': ...}, or {'seed': ..., 'specs': ...}, "
        f"got keys {sorted(keys)!r}"
    )


def _build_fts_backend(params: Mapping[str, Any] | None) -> FabricBackend:
    cfg = dict(params or {})
    allowed = {"db_path", "table", "id_col", "text_col", "meta_cols"}
    extra = set(cfg) - allowed
    if extra:
        raise ValueError(
            f"built-in 'fts' backend got unexpected keys {sorted(extra)!r}"
        )
    if "db_path" not in cfg or "table" not in cfg:
        raise ValueError("built-in 'fts' backend requires 'db_path' and 'table'")
    raw_meta = cfg.get("meta_cols", ())
    if isinstance(raw_meta, (str, bytes)) or not isinstance(raw_meta, Sequence):
        raise TypeError(
            "built-in 'fts' backend 'meta_cols' must be a sequence of column names, not a string"
        )
    return FtsBackend(
        db_path=str(cfg["db_path"]),
        table=str(cfg["table"]),
        id_col=str(cfg.get("id_col", "doc_id")),
        text_col=str(cfg.get("text_col", "body")),
        meta_cols=tuple(str(c) for c in raw_meta),
    )


def _build_waypath_backend(params: Mapping[str, Any] | None) -> FabricBackend:
    from klab.ir.waypath import WaypathBackend

    cfg = dict(params or {})
    allowed = {
        "snapshots",
        "allowed_domains",
        "blocked_domains",
        "domain_tiers",
        "as_of_utc",
        "allow_loopback",
        "fetch_workers",
        "simhash_max_hamming",
        "min_shingle_jaccard",
        "min_shingle_containment",
    }
    extra = set(cfg) - allowed
    if extra:
        raise ValueError(
            f"built-in 'waypath' backend got unexpected keys {sorted(extra)!r}"
        )
    raw_snapshots = cfg.get("snapshots", ())
    if isinstance(raw_snapshots, (str, bytes)) or not isinstance(
        raw_snapshots, Sequence
    ):
        raise TypeError("built-in 'waypath' backend 'snapshots' must be a sequence")
    raw_allowed = cfg.get("allowed_domains", ())
    if isinstance(raw_allowed, (str, bytes)) or not isinstance(raw_allowed, Sequence):
        raise TypeError(
            "built-in 'waypath' backend 'allowed_domains' must be a sequence"
        )
    raw_blocked = cfg.get("blocked_domains", ())
    if isinstance(raw_blocked, (str, bytes)) or not isinstance(raw_blocked, Sequence):
        raise TypeError(
            "built-in 'waypath' backend 'blocked_domains' must be a sequence"
        )
    raw_tiers = cfg.get("domain_tiers")
    if raw_tiers is not None and not isinstance(raw_tiers, Mapping):
        raise TypeError("built-in 'waypath' backend 'domain_tiers' must be a mapping")
    return WaypathBackend(
        snapshots=tuple(raw_snapshots),
        allowed_domains=tuple(str(d) for d in raw_allowed),
        blocked_domains=tuple(str(d) for d in raw_blocked),
        domain_tiers=dict(raw_tiers) if raw_tiers is not None else None,
        as_of_utc=str(cfg.get("as_of_utc", "2026-12-28T00:00:00Z")),
        allow_loopback=bool(cfg.get("allow_loopback", False)),
        fetch_workers=cfg.get("fetch_workers", 1),
        simhash_max_hamming=int(cfg.get("simhash_max_hamming", 8)),
        min_shingle_jaccard=float(cfg.get("min_shingle_jaccard", 0.28)),
        min_shingle_containment=float(cfg.get("min_shingle_containment", 0.45)),
    )


def _build_code_airlock_backend(params: Mapping[str, Any] | None) -> FabricBackend:
    from klab.ir.code_airlock import (
        DEFAULT_CHECKS,
        DEFAULT_READ_ONLY_GLOBS,
        DEFAULT_SECRET_GLOBS,
        DEFAULT_TIMEOUT_S,
        CodeAirlockBackend,
    )

    cfg = dict(params or {})
    allowed = {
        "repo_root",
        "toolchain",
        "checks",
        "read_only_globs",
        "secret_globs",
        "timeout_s",
        "allow_unsandboxed_checks",
        "payload_store_dir",
    }
    extra = set(cfg) - allowed
    if extra:
        raise ValueError(
            f"built-in 'code' backend got unexpected keys {sorted(extra)!r}"
        )
    if "repo_root" not in cfg:
        raise ValueError("built-in 'code' backend requires 'repo_root'")
    raw_checks = cfg.get("checks", DEFAULT_CHECKS)
    if isinstance(raw_checks, (str, bytes)) or not isinstance(raw_checks, Sequence):
        raise TypeError("built-in 'code' backend 'checks' must be a sequence")
    raw_ro = cfg.get("read_only_globs", DEFAULT_READ_ONLY_GLOBS)
    if isinstance(raw_ro, (str, bytes)) or not isinstance(raw_ro, Sequence):
        raise TypeError("built-in 'code' backend 'read_only_globs' must be a sequence")
    raw_sec = cfg.get("secret_globs", DEFAULT_SECRET_GLOBS)
    if isinstance(raw_sec, (str, bytes)) or not isinstance(raw_sec, Sequence):
        raise TypeError("built-in 'code' backend 'secret_globs' must be a sequence")
    return CodeAirlockBackend(
        repo_root=str(cfg["repo_root"]),
        toolchain=str(cfg.get("toolchain", "python")),
        checks=tuple(str(c) for c in raw_checks),
        read_only_globs=tuple(str(g) for g in raw_ro),
        secret_globs=tuple(str(g) for g in raw_sec),
        timeout_s=float(cfg.get("timeout_s", DEFAULT_TIMEOUT_S)),
        allow_unsandboxed_checks=bool(cfg.get("allow_unsandboxed_checks", False)),
        payload_store_dir=cfg.get("payload_store_dir"),
    )


def _build_state_backend(params: Mapping[str, Any] | None) -> FabricBackend:
    cfg = dict(params or {})
    extra = set(cfg) - {"handles", "units"}
    if extra:
        raise ValueError(
            f"built-in 'state' backend accepts only 'handles'/'units', got unexpected keys {sorted(extra)!r}"
        )
    handles = cfg.get("handles")
    units = cfg.get("units")
    if handles is None:
        return StateBackend({})
    if not isinstance(handles, Mapping):
        raise TypeError("state backend 'handles' param must be a mapping")
    if units is not None and not isinstance(units, Mapping):
        raise TypeError("state backend 'units' param must be a mapping")
    return StateBackend(dict(handles), units=dict(units) if units is not None else None)


BUILTIN_BACKENDS: Mapping[str, BackendSpec] = {
    spec.name: spec
    for spec in (
        BackendSpec(
            name="units",
            ops=UnitsBackend.ops,
            build=_build_units_backend,
            description="Dimensional physics unit conversion (pint-compatible)",
        ),
        BackendSpec(
            name="sympy",
            ops=SympyBackend.ops,
            build=_build_sympy_backend,
            description="Exact rational symbolic algebra powered by SymPy",
        ),
        BackendSpec(
            name="repo",
            ops=RepoBackend.ops,
            build=_build_repo_backend,
            description="Deterministic ripgrep-style virtual or sandboxed codebase search",
        ),
        BackendSpec(
            name="fts",
            ops=FtsBackend.ops,
            build=_build_fts_backend,
            description="Generic READ_ONLY SQLite FTS5 full-text document search",
        ),
        BackendSpec(
            name="waypath",
            ops=("SEARCH", "GET_DOC", "COUNT"),
            build=_build_waypath_backend,
            description="Generic READ_ONLY messy-web forensics, deduplication, and injection quarantine",
        ),
        BackendSpec(
            name="code",
            ops=(
                "FIND_SYMBOL",
                "GET_SYMBOL",
                "LIST_TESTS",
                "RUN_CHECKS",
                "PROPOSE_REPLACE",
                "PROPOSE_PATCH",
            ),
            mutating_ops=("PROPOSE_REPLACE", "PROPOSE_PATCH"),
            build=_build_code_airlock_backend,
            description="Generic code discovery & ephemeral git-worktree verified patch airlock",
        ),
        BackendSpec(
            name="state",
            ops=StateBackend.ops,
            build=_build_state_backend,
            description="Air-gapped multi-turn VerifiedTrace / CommittedReceipt handles",
        ),
    )
}


def builtin_backend_names() -> tuple[str, ...]:
    """Return names of all deterministic backends shipped in Lab core."""
    return tuple(BUILTIN_BACKENDS.keys())


def is_builtin_backend(name: str) -> bool:
    """Return True iff ``name`` is a built-in deterministic backend."""
    return name in BUILTIN_BACKENDS


def _load_external_backend(
    name: str, *, matches: Sequence[Any] | None = None
) -> BackendSpec | None:
    resolved = (
        list(matches)
        if matches is not None
        else [
            entry
            for entry in entry_points(group=BACKEND_ENTRY_POINT_GROUP)
            if entry.name == name
        ]
    )
    if not resolved:
        return None
    if len(resolved) > 1:
        owners = sorted(
            entry.dist.name if entry.dist is not None else entry.value
            for entry in resolved
        )
        raise ValueError(
            f"backend {name!r} is registered by more than one package: "
            + ", ".join(owners)
        )
    entry = resolved[0]
    loaded = entry.load()
    if not isinstance(loaded, BackendSpec):
        raise TypeError(
            f"entry point {name!r} ({entry.value}) must name a klab.ir.backends.BackendSpec"
        )
    if loaded.name != name:
        raise ValueError(
            f"entry point {name!r} names backend {loaded.name!r}; the two must match"
        )
    source = (
        f"{entry.dist.name} {entry.dist.version}"
        if entry.dist is not None
        else entry.value
    )
    return replace(loaded, source=source)


def discover_backends(*, include_builtins: bool = True) -> dict[str, BackendSpec]:
    """Discover all available built-in and installed ``klab.backends`` entry points."""
    specs: dict[str, BackendSpec] = dict(BUILTIN_BACKENDS) if include_builtins else {}
    by_name: dict[str, list[Any]] = {}
    for entry in entry_points(group=BACKEND_ENTRY_POINT_GROUP):
        by_name.setdefault(entry.name, []).append(entry)
    for name in sorted(by_name):
        if name in BUILTIN_BACKENDS:
            raise ValueError(
                f"external klab.backends entry point {name!r} collides with built-in backend"
            )
        loaded = _load_external_backend(name, matches=by_name[name])
        if loaded is not None:
            specs[name] = loaded
    return specs


def backend_spec(name: str) -> BackendSpec:
    """Resolve ``name`` from built-in backends or ``klab.backends`` entry points."""
    found = BUILTIN_BACKENDS.get(name)
    if found is None and isinstance(name, str) and _BACKEND_NAME_RE.fullmatch(name):
        found = _load_external_backend(name)
    if found is None:
        raise ValueError(
            f"unknown backend {name!r}: Lab ships {', '.join(builtin_backend_names())}; "
            f"external backends must register a {BACKEND_ENTRY_POINT_GROUP!r} entry point named {name!r}"
        )
    return found


def build_backend(name: str, params: Mapping[str, Any] | None = None) -> FabricBackend:
    """Instantiate a validated :class:`FabricBackend` by registered name."""
    spec = backend_spec(name)
    instance = spec.build(params)
    if not isinstance(instance, FabricBackend):
        raise TypeError(
            f"backend builder for {name!r} returned {type(instance).__name__}, expected FabricBackend"
        )
    if instance.name != spec.name:
        raise ValueError(
            f"backend builder for {name!r} returned backend named {instance.name!r}"
        )
    if tuple(instance.ops) != spec.ops:
        raise ValueError(
            f"backend builder for {name!r} returned ops {tuple(instance.ops)!r}, expected {spec.ops!r}"
        )
    return instance


def _compute_plan_hash(
    *,
    schema_id: str,
    world_seed: int,
    table: str,
    key_col: str,
    key_val: str,
    field: str,
    before: float | str,
    after: float | str,
    unit: str | None = None,
    world_identity: str | None = None,
    backend_name: str | None = None,
    backend_op: str | None = None,
    backend_args: tuple[int | float | str, ...] = (),
    backend_params: str | None = None,
    backend_target_identity: str | None = None,
) -> str:
    payload: dict[str, Any] = {
        "schema_id": schema_id,
        "world_seed": world_seed,
        "table": table,
        "key_col": key_col,
        "key_val": key_val,
        "field": field,
        "before": canonical_scalar_key(before),
        "after": canonical_scalar_key(after),
    }
    if unit:
        payload["unit"] = unit
    if world_identity:
        payload["world_identity"] = world_identity
    if backend_name:
        payload["backend_name"] = backend_name
        payload["backend_op"] = backend_op
        payload["backend_args"] = [canonical_scalar_key(a) for a in backend_args]
        if backend_params is not None:
            payload["backend_params"] = backend_params
        if backend_target_identity is not None:
            payload["backend_target_identity"] = backend_target_identity
    return canonical_digest(payload)


class StepFabricRunner:
    """Deterministic multi-backend step-function executor for DarkMatter IR.

    Executes ``LOOKUP`` (SQLite), ``CALC`` (arithmetic), ``CALL`` (any registered
    backend: ``units``, ``sympy``, ``repo``, ``state``, ...), and dry-run
    ``PROPOSE_WRITE`` diff plans in a single flat-SSA pass.
    """

    def __init__(
        self,
        *,
        world: SqliteMicroWorld | None = None,
        registry: BackendRegistry | None = None,
        schema_id: str | None = None,
        world_seed: int | None = None,
        world_identity: str | None = None,
    ) -> None:
        self.world = world
        self.registry = registry or BackendRegistry()
        self.schema_id = (
            schema_id
            if schema_id is not None
            else (world.schema.schema_id if world is not None else "fabric")
        )
        self.world_seed = (
            world_seed
            if world_seed is not None
            else (world.seed if world is not None else 0)
        )
        self.world_identity: str | None = (
            world_identity
            if world_identity is not None
            else getattr(world, "world_identity", None)
        )

    def schema_header(self) -> str:
        lines: list[str] = []
        if self.world is not None:
            lines.append(self.world.schema.header())
        lines.extend(self.registry.capability_lines())
        return "\n".join(line for line in lines if line)

    def execute(
        self,
        program: IrProgram,
        *,
        execution_mode: Literal["run", "plan"] = "run",
    ) -> VerifiedTrace:
        """Execute ``program`` across SQLite + all registered backends without side effects."""
        regs: dict[str, dict[str, int | float | str] | int | float | str] = {}
        reg_units: dict[str, dict[str, str] | str] = {}
        steps: list[TraceStep] = []

        def resolve_unit(slot: Slot) -> str:
            if not isinstance(slot, RegRef):
                return ""
            stored = reg_units.get(slot.name)
            if stored is None:
                return ""
            if isinstance(stored, dict):
                if slot.field is not None:
                    return stored.get(slot.field, "")
                if len(stored) == 1:
                    return next(iter(stored.values()))
                return ""
            return stored if slot.field is None else ""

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
                        return self._halt_clarify(
                            steps, missing=(key_val.symbol,), candidate_ops=("LOOKUP",)
                        )
                    if self.world is None:
                        raise ExecutionError(
                            "LOOKUP requires an attached SqliteMicroWorld",
                            code="NO_SQLITE_WORLD",
                        )
                    resolved_key = resolve(key_val)
                    record = self.world.lookup_fields(
                        table=table,
                        key_col=key_col,
                        key_val=resolved_key,
                        fields=fields,
                    )
                    regs[dst.name] = record
                    tbl_spec = self.world.schema.table_map().get(table)
                    if tbl_spec is not None:
                        col_units = {c.name: c.unit for c in tbl_spec.columns if c.unit}
                        reg_units[dst.name] = {
                            f: col_units[f] for f in fields if f in col_units
                        }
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
                        return self._halt_clarify(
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
                        out = -1 if lf < rf - 1e-9 else (1 if lf > rf + 1e-9 else 0)
                    else:
                        raise ExecutionError(f"unsupported CALC func {func!r}")
                    if isinstance(out, float) and not math.isfinite(out):
                        raise ExecutionError(
                            "non-finite CALC result", code="NON_FINITE"
                        )
                    lhs_u = resolve_unit(lhs)
                    rhs_u = resolve_unit(rhs)
                    if func in ("ADD", "SUB"):
                        if lhs_u and rhs_u and lhs_u != rhs_u:
                            lhs_dim = unit_dimension(lhs_u)
                            rhs_dim = unit_dimension(rhs_u)
                            if lhs_dim != rhs_dim:
                                raise ExecutionError(
                                    f"CALC {func} cannot combine incompatible dimensions "
                                    f"{lhs_u!r} ({lhs_dim}) and {rhs_u!r} ({rhs_dim})",
                                    code="COLUMN_DIMENSION_MISMATCH",
                                )
                            raise ExecutionError(
                                f"CALC {func} cannot combine mismatched units "
                                f"{lhs_u!r} and {rhs_u!r} without explicit conversion",
                                code="COLUMN_UNIT_MISMATCH",
                            )
                        if lhs_u:
                            reg_units[dst.name] = lhs_u
                        elif rhs_u:
                            reg_units[dst.name] = rhs_u
                    elif func in ("MUL", "DIV"):
                        if lhs_u and not rhs_u:
                            reg_units[dst.name] = lhs_u
                        elif func == "MUL" and rhs_u and not lhs_u:
                            reg_units[dst.name] = rhs_u
                    regs[dst.name] = out
                    steps.append(
                        TraceStep(
                            op="CALC",
                            detail=f"{func}:{_format_value(left)},{_format_value(right)}",
                            result=_format_value(out),
                        )
                    )
                case Call(dst=dst, backend=backend, op=backend_op, args=args):
                    unbound = [s.symbol for s in args if isinstance(s, UnboundVar)]
                    if unbound:
                        return self._halt_clarify(
                            steps,
                            missing=tuple(dict.fromkeys(unbound)),
                            candidate_ops=("CALL",),
                        )
                    resolved_args = tuple(resolve(arg) for arg in args)
                    # P0 effect enforcement BEFORE any plugin dispatch!
                    if self.registry.is_mutating_op(backend, backend_op):
                        if execution_mode != "plan":
                            raise ExecutionError(
                                f"mutating backend op {backend}.{backend_op} is forbidden in 'run' mode; "
                                "use 'klab fabric plan' -> 'klab fabric apply --plan-hash'",
                                code="MUTATING_OP_REQUIRES_PLAN",
                            )
                        backend_obj = self.registry.get(backend)
                        propose_fn = getattr(backend_obj, "propose", None)
                        if not callable(propose_fn):
                            raise ExecutionError(
                                f"mutating backend {backend!r} does not implement dry-run propose() for {backend_op!r}",
                                code="MUTATING_OP_NO_DRY_RUN",
                            )
                        proposal = propose_fn(backend_op, resolved_args)
                        if not isinstance(proposal, Mapping):
                            raise ExecutionError(
                                f"mutating backend {backend!r}.propose() must return a mapping describing the diff",
                                code="INVALID_PROPOSAL",
                            )
                        p_table = str(proposal.get("table", backend))
                        p_key_col = str(proposal.get("key_col", "target"))
                        p_key_val = str(
                            proposal.get(
                                "key_val",
                                resolved_args[0] if resolved_args else backend_op,
                            )
                        )
                        p_field = str(proposal.get("field", backend_op))
                        p_before: int | float | str = proposal.get("before", "")
                        p_after: int | float | str = proposal.get(
                            "after",
                            resolved_args[-1] if resolved_args else "",
                        )
                        p_delta: int | float | None = proposal.get("delta")
                        if (
                            p_delta is None
                            and not isinstance(p_before, str)
                            and not isinstance(p_after, str)
                        ):
                            p_delta = round(float(p_after) - float(p_before), 4)
                        p_unit = str(proposal["unit"]) if proposal.get("unit") else None
                        b_params = self.registry.backend_params_canonical(backend)
                        b_target = self.registry.backend_target_identity(backend)
                        plan_hash = _compute_plan_hash(
                            schema_id=self.schema_id,
                            world_seed=self.world_seed,
                            table=p_table,
                            key_col=p_key_col,
                            key_val=p_key_val,
                            field=p_field,
                            before=p_before,
                            after=p_after,
                            unit=p_unit,
                            world_identity=self.world_identity,
                            backend_name=backend,
                            backend_op=backend_op,
                            backend_args=resolved_args,
                            backend_params=b_params,
                            backend_target_identity=b_target,
                        )
                        diff = PlanDiff(
                            table=p_table,
                            key_col=p_key_col,
                            key_val=p_key_val,
                            field=p_field,
                            before=p_before,
                            after=p_after,
                            delta=p_delta,
                            plan_hash=plan_hash,
                            unit=p_unit,
                            world_identity=self.world_identity,
                            backend_name=backend,
                            backend_op=backend_op,
                            backend_args=resolved_args,
                            backend_params=b_params,
                            backend_target_identity=b_target,
                        )
                        rendered_args = ",".join(
                            _format_value(a) for a in resolved_args
                        )
                        steps.append(
                            TraceStep(
                                op="PROPOSE_CALL",
                                detail=f"{backend}.{backend_op}:{rendered_args}",
                                result=f"{_format_value(p_before)}->{_format_value(p_after)}",
                            )
                        )
                        step_tuple = tuple(steps)
                        trace_hash = _build_trace_hash(
                            status="PLAN_READY",
                            schema_id=self.schema_id,
                            world_seed=self.world_seed,
                            steps=step_tuple,
                            outputs=(),
                            halt_missing=(),
                            halt_candidate_ops=(),
                            out_of_scope_concept=None,
                            plan_diff=diff,
                        )
                        return VerifiedTrace(
                            status="PLAN_READY",
                            schema_id=self.schema_id,
                            world_seed=self.world_seed,
                            steps=step_tuple,
                            outputs=(),
                            halt_missing=(),
                            halt_candidate_ops=(),
                            out_of_scope_concept=None,
                            trace_hash=trace_hash,
                            plan_diff=diff,
                        )
                    if (
                        backend == "units"
                        and backend_op == "CONVERT"
                        and len(args) == 3
                    ):
                        val_unit = resolve_unit(args[0])
                        src_unit_val = resolved_args[1]
                        dst_unit_val = resolved_args[2]
                        if val_unit and isinstance(src_unit_val, str):
                            # Validate src_unit first so UNKNOWN_UNIT keeps precedence.
                            src_dim = unit_dimension(src_unit_val)
                            val_dim = unit_dimension(val_unit)
                            if val_dim != src_dim:
                                raise ExecutionError(
                                    f"column/register unit {val_unit!r} ({val_dim}) is dimensionally "
                                    f"incompatible with units.CONVERT source unit {src_unit_val!r} ({src_dim})",
                                    code="COLUMN_DIMENSION_MISMATCH",
                                )
                            if val_unit != src_unit_val:
                                raise ExecutionError(
                                    f"column/register unit {val_unit!r} does not match "
                                    f"units.CONVERT source unit {src_unit_val!r}",
                                    code="COLUMN_UNIT_MISMATCH",
                                )
                            if isinstance(dst_unit_val, str):
                                dst_dim = unit_dimension(dst_unit_val)
                                if val_dim != dst_dim:
                                    raise ExecutionError(
                                        f"column/register unit {val_unit!r} ({val_dim}) is dimensionally "
                                        f"incompatible with units.CONVERT target unit {dst_unit_val!r} ({dst_dim})",
                                        code="COLUMN_DIMENSION_MISMATCH",
                                    )
                        result_val = self.registry.call(
                            backend, backend_op, resolved_args
                        )
                        if isinstance(dst_unit_val, str) and is_known_unit(
                            dst_unit_val
                        ):
                            reg_units[dst.name] = dst_unit_val
                    else:
                        result_val = self.registry.call(
                            backend, backend_op, resolved_args
                        )
                        if (
                            backend == "state"
                            and backend_op == "GET"
                            and len(resolved_args) == 1
                            and isinstance(resolved_args[0], str)
                        ):
                            state_b = self.registry.get("state")
                            if isinstance(state_b, StateBackend):
                                preserved_unit = state_b.unit_for(resolved_args[0])
                                if preserved_unit:
                                    reg_units[dst.name] = preserved_unit
                    regs[dst.name] = result_val
                    rendered_args = ",".join(_format_value(a) for a in resolved_args)
                    steps.append(
                        TraceStep(
                            op="CALL",
                            detail=f"{backend}.{backend_op}:{rendered_args}",
                            result=_format_value(result_val),
                        )
                    )
                case ProposeWrite(
                    table=table,
                    key_col=key_col,
                    key_val=key_val,
                    field=field,
                    value=value,
                ):
                    unbound = [
                        s.symbol for s in (key_val, value) if isinstance(s, UnboundVar)
                    ]
                    if unbound:
                        return self._halt_clarify(
                            steps,
                            missing=tuple(dict.fromkeys(unbound)),
                            candidate_ops=("PROPOSE_WRITE",),
                        )
                    if self.world is None:
                        raise ExecutionError(
                            "PROPOSE_WRITE requires an attached SqliteMicroWorld",
                            code="NO_SQLITE_WORLD",
                        )
                    spec = self.world.schema.table_map().get(table)
                    if spec is None:
                        raise ExecutionError(
                            f"unknown table {table!r}", code="UNKNOWN_TABLE"
                        )
                    writable_tables = getattr(self.world, "writable_tables", None)
                    if writable_tables is not None and table not in writable_tables:
                        raise ExecutionError(
                            f"table {table!r} is read-only in active knowledge graph",
                            code="READ_ONLY_TABLE",
                        )
                    if key_col != spec.key_col:
                        raise ExecutionError(
                            f"PROPOSE_WRITE key_col {key_col!r} must match primary key {spec.key_col!r} on {table!r}",
                            code="INVALID_WRITE_KEY_COLUMN",
                        )
                    if field == spec.key_col:
                        raise ExecutionError(
                            f"cannot mutate key column {field!r} on {table!r}",
                            code="IMMUTABLE_KEY_COLUMN",
                        )
                    target_col_spec = next(
                        (c for c in spec.columns if c.name == field), None
                    )
                    val_unit = resolve_unit(value)
                    if (
                        target_col_spec is not None
                        and target_col_spec.unit
                        and val_unit
                    ):
                        target_dim = unit_dimension(target_col_spec.unit)
                        val_dim = unit_dimension(val_unit)
                        if target_dim != val_dim:
                            raise ExecutionError(
                                f"PROPOSE_WRITE value unit {val_unit!r} ({val_dim}) is dimensionally "
                                f"incompatible with {table}.{field} unit {target_col_spec.unit!r} ({target_dim})",
                                code="COLUMN_DIMENSION_MISMATCH",
                            )
                        if val_unit != target_col_spec.unit:
                            raise ExecutionError(
                                f"PROPOSE_WRITE value unit {val_unit!r} does not match "
                                f"{table}.{field} unit {target_col_spec.unit!r}",
                                code="COLUMN_UNIT_MISMATCH",
                            )
                    resolved_key = str(resolve(key_val))
                    resolved_val = resolve(value)
                    row = self.world.lookup_fields(
                        table=table,
                        key_col=key_col,
                        key_val=resolved_key,
                        fields=(field,),
                    )
                    before = row[field]
                    after: int | float | str = (
                        round(float(resolved_val), 4)
                        if isinstance(resolved_val, float)
                        else resolved_val
                    )
                    delta: int | float | None = None
                    if not isinstance(before, str) and not isinstance(after, str):
                        delta = round(float(after) - float(before), 4)
                    plan_unit = (
                        target_col_spec.unit
                        if (target_col_spec is not None and target_col_spec.unit)
                        else (val_unit or None)
                    )
                    plan_hash = _compute_plan_hash(
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
                        table=table,
                        key_col=key_col,
                        key_val=resolved_key,
                        field=field,
                        before=before,
                        after=after,
                        unit=plan_unit,
                        world_identity=self.world_identity,
                    )
                    diff = PlanDiff(
                        table=table,
                        key_col=key_col,
                        key_val=resolved_key,
                        field=field,
                        before=before,
                        after=after,
                        delta=delta,
                        plan_hash=plan_hash,
                        unit=plan_unit,
                        world_identity=self.world_identity,
                    )
                    steps.append(
                        TraceStep(
                            op="PROPOSE_WRITE",
                            detail=f"{table}:{resolved_key}.{field}",
                            result=f"{_format_value(before)}->{_format_value(after)}",
                        )
                    )
                    step_tuple = tuple(steps)
                    trace_hash = _build_trace_hash(
                        status="PLAN_READY",
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
                        steps=step_tuple,
                        outputs=(),
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                        plan_diff=diff,
                    )
                    return VerifiedTrace(
                        status="PLAN_READY",
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
                        steps=step_tuple,
                        outputs=(),
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                        trace_hash=trace_hash,
                        plan_diff=diff,
                    )
                case HaltClarify(missing=missing, candidate_ops=candidate_ops):
                    return self._halt_clarify(
                        steps, missing=missing, candidate_ops=candidate_ops
                    )
                case HaltResidual(span=span):
                    step_tuple = tuple(steps)
                    trace_hash = _build_trace_hash(
                        status="HALT_RESIDUAL",
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
                        steps=step_tuple,
                        outputs=(),
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                        halt_residual_span=span,
                    )
                    return VerifiedTrace(
                        status="HALT_RESIDUAL",
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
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
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
                        steps=step_tuple,
                        outputs=(),
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=concept,
                    )
                    return VerifiedTrace(
                        status="OUT_OF_SCOPE",
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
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
                    output_units = tuple(
                        (ref.canonical(), resolve_unit(ref) or None)
                        for ref in emit_fields
                    )
                    step_tuple = tuple(steps)
                    trace_hash = _build_trace_hash(
                        status="OK",
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
                        steps=step_tuple,
                        outputs=outputs,
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                    )
                    return VerifiedTrace(
                        status="OK",
                        schema_id=self.schema_id,
                        world_seed=self.world_seed,
                        steps=step_tuple,
                        outputs=outputs,
                        halt_missing=(),
                        halt_candidate_ops=(),
                        out_of_scope_concept=None,
                        trace_hash=trace_hash,
                        output_units=output_units,
                    )
        raise ExecutionError("program ended without terminal op")

    def apply_plan(
        self, trace: VerifiedTrace, *, approved: bool = False
    ) -> CommittedReceipt:
        """Apply a ``PLAN_READY`` trace to SQLite ONLY after explicit approval.

        Verifies optimistic concurrency (current value == ``diff.before``) and
        ``plan_hash`` integrity before committing, then returns an immutable
        :class:`CommittedReceipt` read back from SQLite after ``COMMIT``.
        """
        if not approved:
            raise ExecutionError(
                "PROPOSE_WRITE plan cannot be applied without approved=True",
                code="APPROVAL_REQUIRED",
            )
        if trace.status != "PLAN_READY" or trace.plan_diff is None:
            raise ExecutionError(
                f"expected PLAN_READY trace with plan_diff, got status={trace.status!r}",
                code="INVALID_PLAN_TRACE",
            )
        diff = trace.plan_diff
        if trace.schema_id != self.schema_id or trace.world_seed != self.world_seed:
            raise ExecutionError(
                f"plan trace world ({trace.schema_id}, seed={trace.world_seed}) "
                f"does not match runner ({self.schema_id}, seed={self.world_seed})",
                code="WORLD_MISMATCH",
            )
        if diff.world_identity != self.world_identity:
            raise ExecutionError(
                f"plan target world_identity {diff.world_identity!r} does not match "
                f"runner world_identity {self.world_identity!r}",
                code="WORLD_MISMATCH",
            )
        # Validate parameterized plugin destination identity BEFORE hash/apply!
        current_b_params: str | None = None
        current_b_target: str | None = None
        if diff.backend_name is not None:
            current_b_params = self.registry.backend_params_canonical(diff.backend_name)
            current_b_target = self.registry.backend_target_identity(diff.backend_name)
            if diff.backend_target_identity != current_b_target:
                raise ExecutionError(
                    f"plan plugin target_identity {diff.backend_target_identity!r} does not match "
                    f"live backend {diff.backend_name!r} target_identity {current_b_target!r}",
                    code="WORLD_MISMATCH",
                )
            if (
                diff.backend_params is not None
                and diff.backend_params != current_b_params
            ):
                raise ExecutionError(
                    f"plan backend_params {diff.backend_params!r} do not match "
                    f"live backend {diff.backend_name!r} params {current_b_params!r}",
                    code="WORLD_MISMATCH",
                )
        expected_hash = _compute_plan_hash(
            schema_id=self.schema_id,
            world_seed=self.world_seed,
            table=diff.table,
            key_col=diff.key_col,
            key_val=diff.key_val,
            field=diff.field,
            before=diff.before,
            after=diff.after,
            unit=diff.unit or None,
            world_identity=self.world_identity,
            backend_name=diff.backend_name,
            backend_op=diff.backend_op,
            backend_args=diff.backend_args,
            backend_params=(
                current_b_params if diff.backend_params is not None else None
            ),
            backend_target_identity=current_b_target,
        )
        if diff.plan_hash != expected_hash:
            raise ExecutionError(
                "plan_hash verification failed; refusing to mutate database",
                code="PLAN_HASH_MISMATCH",
            )
        # Mutating plugin plan path (apply via backend.apply after explicit approval)
        if diff.backend_name is not None:
            if not diff.backend_op:
                raise ExecutionError(
                    "mutating plugin plan is missing backend_op",
                    code="INVALID_PLAN_TRACE",
                )
            backend_obj = self.registry.get(diff.backend_name)
            apply_fn = getattr(backend_obj, "apply", None)
            if not callable(apply_fn):
                raise ExecutionError(
                    f"mutating backend {diff.backend_name!r} does not implement apply()",
                    code="MUTATING_OP_NO_APPLY",
                )
            committed_value = apply_fn(diff.backend_op, diff.backend_args, diff)
            col_unit = diff.unit or None
            receipt_hash = _compute_receipt_hash(
                schema_id=self.schema_id,
                world_seed=self.world_seed,
                table=diff.table,
                key_col=diff.key_col,
                key_val=diff.key_val,
                field=diff.field,
                before=diff.before,
                committed_value=committed_value,
                plan_hash=diff.plan_hash,
                unit=col_unit,
                world_identity=self.world_identity,
            )
            return CommittedReceipt(
                schema_id=self.schema_id,
                world_seed=self.world_seed,
                table=diff.table,
                key_col=diff.key_col,
                key_val=diff.key_val,
                field=diff.field,
                before=diff.before,
                committed_value=committed_value,
                plan_hash=diff.plan_hash,
                receipt_hash=receipt_hash,
                row=((diff.key_col, diff.key_val), (diff.field, committed_value)),
                unit=col_unit,
                world_identity=self.world_identity,
            )

        if self.world is None:
            raise ExecutionError(
                "apply_plan requires an attached SqliteMicroWorld",
                code="NO_SQLITE_WORLD",
            )
        committed_row = self.world.apply_checked_update(
            table=diff.table,
            key_col=diff.key_col,
            key_val=diff.key_val,
            field=diff.field,
            expected_before=diff.before,
            new_value=diff.after,
        )
        committed_value = committed_row[diff.field]
        tbl_spec = self.world.schema.table_map().get(diff.table)
        col_unit = (
            next(
                (c.unit for c in tbl_spec.columns if c.name == diff.field and c.unit),
                None,
            )
            if tbl_spec is not None
            else None
        ) or diff.unit
        receipt_hash = _compute_receipt_hash(
            schema_id=self.schema_id,
            world_seed=self.world_seed,
            table=diff.table,
            key_col=diff.key_col,
            key_val=diff.key_val,
            field=diff.field,
            before=diff.before,
            committed_value=committed_value,
            plan_hash=diff.plan_hash,
            unit=col_unit,
            world_identity=self.world_identity,
        )
        return CommittedReceipt(
            schema_id=self.schema_id,
            world_seed=self.world_seed,
            table=diff.table,
            key_col=diff.key_col,
            key_val=diff.key_val,
            field=diff.field,
            before=diff.before,
            committed_value=committed_value,
            plan_hash=diff.plan_hash,
            receipt_hash=receipt_hash,
            row=tuple(committed_row.items()),
            unit=col_unit,
            world_identity=self.world_identity,
        )

    def _halt_clarify(
        self,
        steps: list[TraceStep],
        *,
        missing: tuple[str, ...],
        candidate_ops: tuple[str, ...],
    ) -> VerifiedTrace:
        step_tuple = tuple(steps)
        trace_hash = _build_trace_hash(
            status="HALT_CLARIFY",
            schema_id=self.schema_id,
            world_seed=self.world_seed,
            steps=step_tuple,
            outputs=(),
            halt_missing=missing,
            halt_candidate_ops=candidate_ops,
            out_of_scope_concept=None,
        )
        return VerifiedTrace(
            status="HALT_CLARIFY",
            schema_id=self.schema_id,
            world_seed=self.world_seed,
            steps=step_tuple,
            outputs=(),
            halt_missing=missing,
            halt_candidate_ops=candidate_ops,
            out_of_scope_concept=None,
            trace_hash=trace_hash,
        )


__all__ = [
    "BACKEND_ENTRY_POINT_GROUP",
    "BUILTIN_BACKENDS",
    "BackendBuilder",
    "BackendRegistry",
    "BackendSpec",
    "CommittedReceipt",
    "FabricBackend",
    "FtsBackend",
    "Quantity",
    "RepoBackend",
    "RepoFileSpec",
    "StateBackend",
    "StepFabricRunner",
    "SympyBackend",
    "UnitsBackend",
    "backend_spec",
    "build_backend",
    "builtin_backend_names",
    "canonical_backend_params",
    "discover_backends",
    "is_builtin_backend",
    "is_known_unit",
    "make_quantity",
    "unit_dimension",
]
