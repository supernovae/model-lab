"""Bounded, read-only upstream Epistemic Foraging compiler stage (Rung 12).

Sits strictly upstream of the executable flat-SSA transducer (Lobe 2), Rust
compiler wall (``crates/klab-ir``), Waymark gate (Lobe 3), and
``StepFabricRunner`` without modifying any downstream ABI or executing any
state-mutating operation.

Pipeline::

    Prompt -> Lobe 1 (35M Forager: PROBE) -> ForagingRunner (INSPECT + dim pruning)
           -> Grounded Mini-Schema | PROVEN_ABSENT | HALT_BUDGET_EXHAUSTED
"""

from __future__ import annotations

import hashlib
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from klab.ir.backends import is_known_unit, unit_dimension
from klab.ir.world import TableSpec

ForagingAccess = Literal["ro", "rw", "any"]
ForagingStatus = Literal["GROUNDED", "PROVEN_ABSENT", "HALT_BUDGET_EXHAUSTED"]
ForagingConflictKind = Literal["DIM_CONFLICT", "ACCESS_CONFLICT"]

_TOKEN_RE = re.compile(r"[A-Za-z0-9_/]+")
_PROBE_RE = re.compile(
    r"^\s*PROBE\s*\((?P<body>.*)\)\s*$",
    re.DOTALL,
)
_LIST_ARG_RE = re.compile(r"(?P<key>[a-z_]+)\s*=\s*\[(?P<val>[^\]]*)\]")
_SCALAR_ARG_RE = re.compile(
    r"(?P<key>[a-z_]+)\s*=\s*(?P<val>[A-Za-z0-9_]+)(?=\s*(?:,|$))"
)

_CANONICAL_DIMENSIONS: frozenset[str] = frozenset(
    {
        "power",
        "current",
        "voltage",
        "temperature",
        "mass",
        "time",
        "flow",
        "pressure",
        "ratio",
        "molarity",
        "mass_concentration",
        "mass_dose",
        "molecular_mass",
        "length",
        "energy",
        "frequency",
        "acoustic",
        "data_size",
    }
)

# Physical-dimension compositional unifications supported across bounded FK edges:
# target_dim -> tuple of dimension sets whose union grounds target_dim.
_DIM_UNIFICATIONS: dict[str, tuple[frozenset[str], ...]] = {
    "power": (frozenset({"current", "voltage"}),),
    "energy": (
        frozenset({"power", "time"}),
        frozenset({"current", "voltage", "time"}),
    ),
}

# Unit aliases (canonical + lowercase) -> physical dimension name.
# Extends UnitsBackend's known units with standard SI aliases so PROBE queries
# like dims=[ A, V, W, K, degC, nM ] normalize cleanly without a master ontology.
_EXTRA_UNIT_DIMS: dict[str, str] = {
    "a": "current",
    "ma": "current",
    "amp": "current",
    "amps": "current",
    "v": "voltage",
    "mv": "voltage",
    "kv": "voltage",
    "volt": "voltage",
    "volts": "voltage",
    "w": "power",
    "kw": "power",
    "mw": "power",
    "watt": "power",
    "watts": "power",
    "k": "temperature",
    "degk": "temperature",
    "degc": "temperature",
    "degf": "temperature",
    "c": "temperature",
    "nm": "molarity",
    "um": "molarity",
    "pm": "molarity",
    "mg/ml": "mass_concentration",
    "ug/ml": "mass_concentration",
    "ng/ml": "mass_concentration",
    "g/l": "mass_concentration",
    "mg/kg": "mass_dose",
    "ug/kg": "mass_dose",
    "g/kg": "mass_dose",
    "da": "molecular_mass",
    "kda": "molecular_mass",
    "kg": "mass",
    "g": "mass",
    "lb": "mass",
    "lpm": "flow",
    "gpm": "flow",
    "flow_rate": "flow",
    "bar": "pressure",
    "psi": "pressure",
    "kpa": "pressure",
    "pa": "pressure",
    "pct": "ratio",
    "ms": "time",
    "s": "time",
    "j": "energy",
    "kj": "energy",
    "mj": "energy",
    "wh": "energy",
    "kwh": "energy",
    "hz": "frequency",
    "khz": "frequency",
    "db": "acoustic",
    "b": "data_size",
    "kb": "data_size",
    "mb": "data_size",
    "gb": "data_size",
    "tb": "data_size",
}

_KNOWN_BACKENDS: frozenset[str] = frozenset(
    {"units", "sympy", "fts", "repo", "state", "sqlite", "waypath", "code"}
)


class ForagingSyntaxReject(ValueError):
    """Hard syntax rejection for malformed PROBE(...) expressions (zero soft fallback)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def normalize_dimension_token(raw: str) -> str | None:
    """Normalize a unit symbol or dimension name into a canonical physical dimension."""
    tok = raw.strip()
    if not tok:
        return None
    if is_known_unit(tok):
        return unit_dimension(tok).lower()
    low = tok.lower()
    if low in _CANONICAL_DIMENSIONS:
        return low
    if low in _EXTRA_UNIT_DIMS:
        return _EXTRA_UNIT_DIMS[low]
    return None


@dataclass(frozen=True, slots=True)
class ProbeQuery:
    """Strictly typed read-only upstream PROBE query."""

    terms: tuple[str, ...] = ()
    dims: tuple[str, ...] = ()
    access: ForagingAccess = "any"
    max_k: int = 3
    required_backends: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.access not in ("ro", "rw", "any"):
            raise ForagingSyntaxReject(
                "INVALID_ACCESS",
                f"access must be ro|rw|any, got {self.access!r}",
            )
        if self.max_k < 1 or self.max_k > 16:
            raise ForagingSyntaxReject(
                "INVALID_MAX_K",
                f"max_k must be in [1, 16], got {self.max_k!r}",
            )

    def normalized_dims(self) -> frozenset[str]:
        out: set[str] = set()
        for d in self.dims:
            norm = normalize_dimension_token(d)
            out.add(norm if norm is not None else d.strip().lower())
        return frozenset(x for x in out if x)


@dataclass(frozen=True, slots=True)
class TypedHoleSketch:
    """Required physical dimensions, access mode, and capabilities for grounding."""

    required_dims: tuple[str, ...] = ()
    access: ForagingAccess = "any"
    required_backends: tuple[str, ...] = ()

    def normalized_dims(self) -> frozenset[str]:
        out: set[str] = set()
        for d in self.required_dims:
            norm = normalize_dimension_token(d)
            out.add(norm if norm is not None else d.strip().lower())
        return frozenset(x for x in out if x)


@dataclass(frozen=True, slots=True)
class ForagingConflictObservation:
    """Structured live schema/unit/access conflict observed during upstream foraging."""

    kind: ForagingConflictKind
    table: str
    column: str
    requested_dim: str | None = None
    live_unit: str | None = None
    live_dim: str | None = None
    live_access: Literal["ro", "rw"] = "ro"
    round_index: int = 1


@dataclass(frozen=True, slots=True)
class ForagingBudget:
    """Hard deterministic resource ceiling for upstream foraging."""

    max_probe_steps: int = 2
    max_inspect_hops: int = 1
    max_tables: int = 3
    max_rounds: int = 2
    max_inspected_tables: int | None = None

    def __post_init__(self) -> None:
        for field_name, min_val in (
            ("max_probe_steps", 1),
            ("max_inspect_hops", 0),
            ("max_tables", 1),
            ("max_rounds", 1),
        ):
            val = getattr(self, field_name)
            if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                raise ValueError(f"{field_name} must be an integer >= {min_val}")
        if self.max_inspected_tables is not None and (
            isinstance(self.max_inspected_tables, bool)
            or not isinstance(self.max_inspected_tables, int)
            or self.max_inspected_tables < 1
        ):
            raise ValueError("max_inspected_tables must be an integer >= 1")

    @property
    def effective_max_tables(self) -> int:
        if self.max_inspected_tables is None:
            return self.max_tables
        return min(self.max_tables, self.max_inspected_tables)


def format_fk_link_lines(
    edges: Sequence[tuple[str, str, str]],
    allowed_tables: Sequence[str] | frozenset[str] | set[str],
) -> tuple[str, ...]:
    """Format discovered FK edges between ``allowed_tables`` as ``link a -> b (rel)`` lines."""
    allowed = set(allowed_tables)
    lines: list[str] = []
    seen: set[tuple[str, str, str]] = set()
    for src, dst, rel in edges:
        if src in allowed and dst in allowed:
            key = (src, dst, rel)
            if key not in seen:
                seen.add(key)
                lines.append(f"link {src} -> {dst} ({rel})")
    return tuple(lines)


@dataclass(frozen=True, slots=True)
class ForagingTrace:
    """Immutable receipt of bounded read-only upstream foraging."""

    status: ForagingStatus
    queries: tuple[ProbeQuery, ...]
    selected_tables: tuple[TableSpec, ...]
    inspected_edges: tuple[tuple[str, str, str], ...]
    grounded_dims: tuple[str, ...]
    ungrounded_dims: tuple[str, ...]
    absent_capabilities: tuple[str, ...]
    steps_used: int
    probe_ms: float
    note: str = ""
    conflicts: tuple[ForagingConflictObservation, ...] = ()
    rounds_used: int = 1

    def link_lines(self) -> tuple[str, ...]:
        """Return deduplicated ``link <src> -> <dst> (<rel>)`` metadata lines for selected tables."""
        return format_fk_link_lines(
            self.inspected_edges, {t.name for t in self.selected_tables}
        )


def serialize_probe_query(query: ProbeQuery) -> str:
    """Serialize ``ProbeQuery`` with ByteLevel Ġ-aligned inner spacing."""
    terms_str = ", ".join(query.terms)
    dims_str = ", ".join(query.dims)
    parts = [
        f"terms=[ {terms_str} ]" if terms_str else "terms=[]",
        f"dims=[ {dims_str} ]" if dims_str else "dims=[]",
        f"access={query.access}",
    ]
    if query.required_backends:
        b_str = ", ".join(query.required_backends)
        parts.append(f"backends=[ {b_str} ]")
    if query.max_k != 3:
        parts.append(f"max_k={query.max_k}")
    return f"PROBE({', '.join(parts)})"


def parse_probe_query(text: str) -> ProbeQuery:
    """Strictly parse a single ``PROBE(...)`` expression with zero soft fallback."""
    stripped = text.strip()
    if "\n" in stripped:
        first_non_empty = next(
            (ln.strip() for ln in stripped.splitlines() if ln.strip()), ""
        )
        # Reject multi-statement outputs unless all other lines are empty
        non_empty = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        if len(non_empty) != 1:
            raise ForagingSyntaxReject(
                "MULTI_LINE_PROBE",
                f"expected single PROBE(...) statement, got {len(non_empty)} lines",
            )
        stripped = first_non_empty

    m = _PROBE_RE.match(stripped)
    if m is None:
        raise ForagingSyntaxReject(
            "INVALID_PROBE_SYNTAX",
            f"expected PROBE(...), got {stripped[:80]!r}",
        )
    body = m.group("body").strip()
    if not body:
        raise ForagingSyntaxReject("EMPTY_PROBE", "PROBE() requires arguments")

    list_args: dict[str, tuple[str, ...]] = {}
    consumed_spans: list[tuple[int, int]] = []
    for lm in _LIST_ARG_RE.finditer(body):
        key = lm.group("key")
        if key in list_args:
            raise ForagingSyntaxReject("DUPLICATE_ARG", f"duplicate arg {key!r}")
        raw_items = [x.strip() for x in lm.group("val").split(",") if x.strip()]
        for item in raw_items:
            if not re.fullmatch(r"[A-Za-z0-9_/\-]+", item):
                raise ForagingSyntaxReject(
                    "INVALID_TOKEN", f"illegal token {item!r} in {key}"
                )
        list_args[key] = tuple(raw_items)
        consumed_spans.append(lm.span())

    # Mask out parsed list args before scanning scalar args
    chars = list(body)
    for start, end in consumed_spans:
        for i in range(start, end):
            chars[i] = " "
    rem = "".join(chars)

    scalar_args: dict[str, str] = {}
    for sm in _SCALAR_ARG_RE.finditer(rem):
        key = sm.group("key")
        if key in scalar_args or key in list_args:
            raise ForagingSyntaxReject("DUPLICATE_ARG", f"duplicate arg {key!r}")
        scalar_args[key] = sm.group("val")
        s, e = sm.span()
        for i in range(s, e):
            chars[i] = " "

    leftover = "".join(chars).replace(",", "").strip()
    if leftover:
        raise ForagingSyntaxReject(
            "UNPARSED_PROBE_ARG", f"unrecognized PROBE syntax: {leftover!r}"
        )

    list_keys = {"terms", "dims", "backends"}
    scalar_keys = {"access", "max_k"}
    allowed_keys = list_keys | scalar_keys
    unknown = (set(list_args) | set(scalar_args)) - allowed_keys
    if unknown:
        raise ForagingSyntaxReject(
            "UNKNOWN_PROBE_ARG", f"unknown PROBE args: {sorted(unknown)}"
        )
    bad_list_keys = set(list_args) - list_keys
    if bad_list_keys:
        raise ForagingSyntaxReject(
            "INVALID_ARG_KIND",
            f"expected scalar value for PROBE args: {sorted(bad_list_keys)}",
        )
    bad_scalar_keys = set(scalar_args) - scalar_keys
    if bad_scalar_keys:
        raise ForagingSyntaxReject(
            "INVALID_ARG_KIND",
            f"expected list value [...] for PROBE args: {sorted(bad_scalar_keys)}",
        )

    access_raw = scalar_args.get("access", "any")
    if access_raw not in ("ro", "rw", "any"):
        raise ForagingSyntaxReject(
            "INVALID_ACCESS", f"invalid access mode {access_raw!r}"
        )
    max_k = 3
    if "max_k" in scalar_args:
        try:
            max_k = int(scalar_args["max_k"])
        except ValueError as exc:
            raise ForagingSyntaxReject(
                "INVALID_MAX_K", f"max_k must be integer, got {scalar_args['max_k']!r}"
            ) from exc

    terms = list_args.get("terms", ())
    dims = list_args.get("dims", ())
    backends = list_args.get("backends", ())
    if not terms and not dims and not backends:
        raise ForagingSyntaxReject(
            "EMPTY_PROBE_CRITERIA",
            "PROBE must specify at least one term, dim, or backend",
        )
    return ProbeQuery(
        terms=terms,
        dims=dims,
        access=access_raw,  # type: ignore[arg-type]
        max_k=max_k,
        required_backends=backends,
    )


def _tokenize_ident(text: str) -> set[str]:
    out: set[str] = set()
    for tok in _TOKEN_RE.findall(text):
        low = tok.lower()
        out.add(low)
        if len(low) >= 4 and low.endswith("s") and not low.endswith("ss"):
            out.add(low[:-1])
        for part in low.split("_"):
            if len(part) >= 2:
                out.add(part)
                if len(part) >= 4 and part.endswith("s") and not part.endswith("ss"):
                    out.add(part[:-1])
    return out


@dataclass(frozen=True, slots=True)
class _IndexedTable:
    table: TableSpec
    exact_names: frozenset[str]
    sub_tokens: frozenset[str]
    units_lower: frozenset[str]
    dims: frozenset[str]
    writable: bool


def _index_table(tbl: TableSpec) -> _IndexedTable:
    exact = frozenset(
        {tbl.name.lower(), tbl.key_col.lower(), *(c.name.lower() for c in tbl.columns)}
    )
    sub = frozenset(_tokenize_ident(" ".join(exact)))
    units: set[str] = set()
    dims: set[str] = set()
    for c in tbl.columns:
        if c.unit:
            units.add(c.unit.lower())
            dim = normalize_dimension_token(c.unit)
            if dim is not None:
                dims.add(dim)
    return _IndexedTable(
        table=tbl,
        exact_names=exact,
        sub_tokens=sub,
        units_lower=frozenset(units),
        dims=frozenset(dims),
        writable=bool(tbl.writable),
    )


def _dims_grounded_by_tables(
    required_dims: frozenset[str],
    tables: Sequence[_IndexedTable],
    inspected_edges: Sequence[tuple[str, str, str]],
) -> tuple[frozenset[str], frozenset[str]]:
    """Determine which required physical dimensions are grounded directly or via bounded FK unifications."""
    if not required_dims:
        return frozenset(), frozenset()
    available_dims: set[str] = set()
    by_name = {it.table.name: it for it in tables}
    for it in tables:
        available_dims.update(it.dims)

    # Build connected components across inspected FK edges so both 1-hop
    # ([A] + [V] -> [W]) and 2-hop ([A] -> [V] -> [s] -> [J]) unifications resolve cleanly.
    adj: dict[str, set[str]] = {name: set() for name in by_name}
    for src, dst, _rel in inspected_edges:
        if src in adj and dst in adj:
            adj[src].add(dst)
            adj[dst].add(src)
    component_dims_list: list[set[str]] = []
    visited: set[str] = set()
    for name in by_name:
        if name in visited:
            continue
        stack = [name]
        comp_dims: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            comp_dims.update(by_name[cur].dims)
            stack.extend(nb for nb in adj[cur] if nb not in visited)
        component_dims_list.append(comp_dims)

    unified_dims: set[str] = set()
    for target_dim, combos in _DIM_UNIFICATIONS.items():
        if target_dim in available_dims:
            continue
        for combo in combos:
            if combo.issubset(available_dims) and any(
                combo.issubset(cd) for cd in component_dims_list
            ):
                unified_dims.add(target_dim)
                break

    all_grounded = available_dims | unified_dims
    grounded = frozenset(d for d in required_dims if d in all_grounded)
    ungrounded = frozenset(d for d in required_dims if d not in all_grounded)
    return grounded, ungrounded


def index_table_catalog(
    catalog: Sequence[TableSpec],
) -> dict[str, _IndexedTable]:
    """Pre-index a reusable table catalog so repeated ``ForagingRunner`` calls avoid re-tokenizing."""
    return {t.name: _index_table(t) for t in catalog}


class ForagingRunner:
    """Strictly read-only, bounded upstream foraging engine over a 200+ table catalog."""

    def __init__(
        self,
        catalog: Sequence[TableSpec],
        *,
        fk_edges: Sequence[tuple[str, str, str]] = (),
        active_backends: Sequence[str] = ("units", "sympy"),
        seed: int = 10101,
        precomputed_index: Mapping[str, _IndexedTable] | None = None,
        code_backend: Any | None = None,
    ) -> None:
        indexed_list: list[_IndexedTable] = []
        for t in catalog:
            cached = (
                precomputed_index.get(t.name) if precomputed_index is not None else None
            )
            if cached is not None and cached.table == t:
                indexed_list.append(cached)
            else:
                indexed_list.append(_index_table(t))
        self._indexed: tuple[_IndexedTable, ...] = tuple(indexed_list)
        self._by_name: dict[str, _IndexedTable] = {
            it.table.name: it for it in self._indexed
        }
        self._fk_edges: tuple[tuple[str, str, str], ...] = tuple(fk_edges)
        fk_adj: dict[str, list[tuple[str, tuple[str, str, str]]]] = {}
        for edge in self._fk_edges:
            src, dst, _rel = edge
            if src in self._by_name and dst in self._by_name:
                fk_adj.setdefault(src, []).append((dst, edge))
                fk_adj.setdefault(dst, []).append((src, edge))
        self._fk_adj: dict[str, tuple[tuple[str, tuple[str, str, str]], ...]] = {
            name: tuple(neighbors) for name, neighbors in fk_adj.items()
        }
        backends_set = {b.lower() for b in active_backends}
        if code_backend is not None:
            backends_set.add("code")
        self._active_backends: frozenset[str] = frozenset(backends_set)
        self._code_backend: Any | None = code_backend
        self._seed = int(seed)

    def forage_code_symbols(
        self,
        query: ProbeQuery,
        *,
        max_k: int | None = None,
    ) -> tuple[Any, ...]:
        """Read-only code symbol discovery via attached ``CodeAirlockBackend`` (never exposes ``secret_globs``)."""
        if self._code_backend is None:
            return ()
        k = max_k if max_k is not None else query.max_k
        symbols = self._code_backend.index_symbols()
        q_exact = {t.lower() for t in query.terms}
        q_sub = _tokenize_ident(" ".join(query.terms))
        scored: list[tuple[float, str, Any]] = []
        for entry in symbols:
            sym_low = entry.symbol.lower()
            path_low = entry.path.lower()
            sig_low = entry.signature.lower()
            entry_toks = _tokenize_ident(
                f"{entry.symbol} {entry.path} {entry.signature}"
            )
            score = 0.0
            if sym_low in q_exact or any(sym_low.endswith(f".{t}") for t in q_exact):
                score += 12.0
            score += 3.0 * len(entry_toks & q_sub)
            if any(t in path_low or t in sig_low for t in q_exact):
                score += 4.0
            if score > 0.0:
                scored.append((score, f"{entry.path}:{entry.symbol}", entry))
        scored.sort(key=lambda row: (-row[0], row[1]))
        return tuple(row[2] for row in scored[:k])

    @property
    def active_backends(self) -> frozenset[str]:
        return self._active_backends

    def check_declared_capabilities(
        self,
        *,
        required_backends: Sequence[str] = (),
        access: ForagingAccess = "any",
    ) -> tuple[str, ...]:
        """Exhaustively check declared registry/catalog capabilities -> PROVEN_ABSENT causes."""
        absent: list[str] = []
        for b in required_backends:
            b_low = b.strip().lower()
            if (
                b_low in _KNOWN_BACKENDS
                and b_low != "sqlite"
                and b_low not in self._active_backends
            ):
                absent.append(f"backend:{b_low}")
        if access == "rw" and not any(it.writable for it in self._indexed):
            absent.append("access:rw")
        return tuple(sorted(set(absent)))

    def probe_scored(
        self,
        query: ProbeQuery,
        *,
        item_id: str = "",
    ) -> list[tuple[float, bytes, _IndexedTable]]:
        """Score every table in the catalog deterministically with seeded SHA-256 tie-breaking."""
        q_exact = {t.lower() for t in query.terms}
        q_sub = _tokenize_ident(" ".join(query.terms))
        q_units = {d.lower() for d in query.dims}
        primary_unit = query.dims[0].lower() if query.dims else ""
        q_dims = query.normalized_dims()

        # Include component dimensions for composite requests (e.g., requesting W
        # also boosts A and V tables so 1-hop INSPECT can unify them).
        component_dims: set[str] = set()
        for d in q_dims:
            for combo in _DIM_UNIFICATIONS.get(d, ()):
                component_dims.update(combo)

        scored: list[tuple[float, bytes, _IndexedTable]] = []
        for it in self._indexed:
            # Strict access filter penalty/boost
            if query.access == "rw" and not it.writable:
                continue
            score = 0.0
            if it.table.name.lower() in q_exact:
                score += 10.0
            for col in it.table.columns:
                if col.name.lower() in q_exact:
                    score += 6.0
            score += 2.0 * len(it.sub_tokens & q_sub)
            score += 5.0 * len(it.units_lower & q_units)
            if primary_unit and primary_unit in it.units_lower:
                score += 1.5
            score += 4.5 * len(it.dims & q_dims)
            if component_dims:
                score += 2.5 * len(it.dims & component_dims)
            if query.access == "rw" and it.writable:
                score += 1.5
            elif query.access == "ro" and not it.writable:
                score += 0.5
            # Guard against scoring 0-match tables purely on access=="ro" bonus
            if (
                not (it.exact_names & q_exact)
                and not (it.sub_tokens & q_sub)
                and not (it.units_lower & q_units)
                and not (it.dims & q_dims)
                and not (it.dims & component_dims)
            ):
                score = 0.0

            tie_hash = hashlib.sha256(
                f"{self._seed}:{item_id}:{it.table.name}".encode()
            ).digest()
            scored.append((score, tie_hash, it))

        scored.sort(key=lambda row: (-row[0], row[1]))
        return scored

    def probe(
        self,
        query: ProbeQuery,
        *,
        item_id: str = "",
        max_k: int | None = None,
    ) -> tuple[TableSpec, ...]:
        """Return top-K tables for ``query`` (read-only)."""
        k = max_k if max_k is not None else query.max_k
        scored = self.probe_scored(query, item_id=item_id)
        return tuple(row[2].table for row in scored[:k])

    def inspect(
        self,
        seed_tables: Sequence[TableSpec],
        *,
        max_hops: int = 1,
        sketch: TypedHoleSketch | None = None,
        max_tables: int = 3,
        query_terms: Sequence[str] = (),
    ) -> tuple[tuple[TableSpec, ...], tuple[tuple[str, str, str], ...]]:
        """Lazily expand up to ``max_hops`` FK neighbors, prioritizing dimensional unification."""
        picked: list[_IndexedTable] = []
        seen: set[str] = set()
        for tbl in seed_tables:
            if len(picked) >= max_tables:
                break
            it = self._by_name.get(tbl.name)
            if it is not None and tbl.name not in seen:
                picked.append(it)
                seen.add(tbl.name)

        # Record any direct FK edges already linking the initial seed tables
        # so dimensional unification ([A] + [V] -> [W]) recognizes links between
        # co-retrieved tables as well as 1-hop expanded neighbors.
        used_edges: list[tuple[str, str, str]] = [
            edge for edge in self._fk_edges if edge[0] in seen and edge[1] in seen
        ]
        if max_hops <= 0 or not self._fk_edges or len(picked) >= max_tables:
            return tuple(it.table for it in picked), tuple(used_edges)

        q_sub = _tokenize_ident(" ".join(query_terms)) if query_terms else set()
        req_dims = sketch.normalized_dims() if sketch is not None else frozenset()
        comp_dims_needed: set[str] = set()
        for d in req_dims:
            for combo in _DIM_UNIFICATIONS.get(d, ()):
                comp_dims_needed.update(combo)
        fk_adj = self._fk_adj
        frontier = list(picked)
        deferred_neighbors: list[
            tuple[int, str, _IndexedTable, tuple[str, str, str]]
        ] = []
        for hop_idx in range(max_hops):
            if len(picked) >= max_tables or not frontier:
                break
            remaining_hops = max_hops - 1 - hop_idx
            # Reserve at least ``remaining_hops`` slots while deeper hops remain
            # (while always permitting at least 1 expansion step) so a branching
            # seed table cannot fill every slot with 1-hop siblings and starve
            # hop-2 chain recovery. Unused reserved slots are backfilled below.
            hop_table_limit = (
                min(max_tables, max(len(picked) + 1, max_tables - remaining_hops))
                if remaining_hops > 0
                else max_tables
            )
            cur_dims = {d for it in picked for d in it.dims}
            missing_dims = req_dims - cur_dims
            # Gather 1-hop neighbors across the current frontier and prioritize
            # those completing a typed-hole unification or bridging to missing dims.
            best_by_nb: dict[
                str, tuple[int, str, _IndexedTable, tuple[str, str, str]]
            ] = {}
            for cur in frontier:
                for nb_name, edge in fk_adj.get(cur.table.name, ()):
                    if nb_name in seen:
                        continue
                    nb = self._by_name[nb_name]
                    if sketch is not None and sketch.access == "rw" and not nb.writable:
                        # Still allow read-only lookup table needed for a join, just lower priority
                        prio = 0
                    else:
                        prio = 1
                    if nb.dims & missing_dims:
                        prio += 10
                    if nb.dims & (comp_dims_needed - cur_dims):
                        prio += 8
                    if q_sub:
                        rel_toks = _tokenize_ident(edge[2])
                        prio += 3 * len((nb.sub_tokens | rel_toks) & q_sub)
                    for md in missing_dims:
                        for combo in _DIM_UNIFICATIONS.get(md, ()):
                            if combo.issubset(cur_dims | nb.dims) and (nb.dims & combo):
                                prio += 15
                    if hop_idx + 1 < max_hops:
                        # Bounded 1-step lookahead along FK edges to favor bridges to missing dims
                        hop2_entries = [
                            (self._by_name[n2], e2)
                            for n2, e2 in fk_adj.get(nb_name, ())
                            if n2 not in seen and n2 != cur.table.name
                        ]
                        if any(
                            bool(n2.dims & missing_dims)
                            or bool(n2.dims & (comp_dims_needed - cur_dims))
                            for n2, _e2 in hop2_entries
                        ):
                            prio += 12
                        elif hop2_entries:
                            prio += 3
                        if q_sub and hop2_entries:
                            best_hop2_lex = max(
                                len((n2.sub_tokens | _tokenize_ident(e2[2])) & q_sub)
                                for n2, e2 in hop2_entries
                            )
                            prio += 4 * best_hop2_lex
                    prev = best_by_nb.get(nb_name)
                    cand_row = (prio, nb_name, nb, edge)
                    if prev is None or (prio > prev[0]):
                        best_by_nb[nb_name] = cand_row
            cand_neighbors = sorted(
                best_by_nb.values(), key=lambda row: (-row[0], row[1])
            )
            next_frontier: list[_IndexedTable] = []
            for row in cand_neighbors:
                _prio, nb_name, nb, edge = row
                if nb_name in seen:
                    continue
                if len(picked) < hop_table_limit:
                    picked.append(nb)
                    seen.add(nb_name)
                    used_edges.append(edge)
                    next_frontier.append(nb)
                else:
                    deferred_neighbors.append(row)
            frontier = next_frontier

        # Backfill any unused reserved slots from earlier-hop deferred siblings
        # (e.g. 1-hop star graphs with no deeper FK edges).
        if len(picked) < max_tables and deferred_neighbors:
            deferred_neighbors.sort(key=lambda row: (-row[0], row[1]))
            for _prio, nb_name, nb, edge in deferred_neighbors:
                if len(picked) >= max_tables:
                    break
                if nb_name not in seen:
                    picked.append(nb)
                    seen.add(nb_name)
                    used_edges.append(edge)

        # Record any additional FK edges now linking the final picked tables
        used_edge_set = set(used_edges)
        for edge in self._fk_edges:
            if edge[0] in seen and edge[1] in seen and edge not in used_edge_set:
                used_edges.append(edge)
                used_edge_set.add(edge)

        return tuple(it.table for it in picked[:max_tables]), tuple(used_edges)

    def _detect_access_conflicts(
        self,
        queries: Sequence[ProbeQuery],
        *,
        eff_access: ForagingAccess,
        round_index: int,
    ) -> tuple[ForagingConflictObservation, ...]:
        """Detect when an exact catalog table/column matched under ``access=rw`` is read-only."""
        if eff_access != "rw":
            return ()
        q_exact = {t.lower() for q in queries for t in q.terms}
        if not q_exact:
            return ()
        # If any writable table matches an exact table name in q_exact, no access conflict.
        if any(
            it.writable and it.table.name.lower() in q_exact for it in self._indexed
        ):
            return ()
        ro_matches: list[ForagingConflictObservation] = []
        rw_col_matches = any(
            it.writable and bool(it.exact_names & q_exact) for it in self._indexed
        )
        for it in self._indexed:
            if it.writable:
                continue
            table_hit = it.table.name.lower() in q_exact
            col_hits = [c for c in it.table.columns if c.name.lower() in q_exact]
            if table_hit or (col_hits and not rw_col_matches):
                col = col_hits[0] if col_hits else it.table.columns[0]
                live_dim = normalize_dimension_token(col.unit) if col.unit else None
                ro_matches.append(
                    ForagingConflictObservation(
                        kind="ACCESS_CONFLICT",
                        table=it.table.name,
                        column=col.name,
                        requested_dim=None,
                        live_unit=col.unit or None,
                        live_dim=live_dim,
                        live_access="ro",
                        round_index=round_index,
                    )
                )
        return tuple(ro_matches)

    def _detect_dim_conflicts(
        self,
        queries: Sequence[ProbeQuery],
        selected_indexed: Sequence[_IndexedTable],
        ungrounded_dims: frozenset[str],
        *,
        round_index: int,
    ) -> tuple[ForagingConflictObservation, ...]:
        """Detect live unit/dimension conflicts on tables with an exact identifier match."""
        if not ungrounded_dims:
            return ()
        q_exact = {t.lower() for q in queries for t in q.terms}
        if not q_exact:
            return ()
        req_dim = min(ungrounded_dims)
        conflicts: list[ForagingConflictObservation] = []
        seen_keys: set[tuple[str, str]] = set()
        for it in selected_indexed:
            exact_hits = it.exact_names & q_exact
            if not exact_hits:
                continue
            # Prefer exact-matched columns carrying a live unit; otherwise fall back to
            # unit-bearing columns on an exact-matched standalone table (never overriding
            # a downstream FK target dimension with a seed table's own local column unit).
            matched_unit_cols = [
                c for c in it.table.columns if c.name.lower() in q_exact and c.unit
            ]
            if (
                not matched_unit_cols
                and it.table.name.lower() in q_exact
                and it.table.name not in self._fk_adj
            ):
                matched_unit_cols = [c for c in it.table.columns if c.unit]
            for col in matched_unit_cols:
                live_dim = normalize_dimension_token(col.unit)
                if live_dim is not None and live_dim not in ungrounded_dims:
                    key = (it.table.name, col.name)
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    conflicts.append(
                        ForagingConflictObservation(
                            kind="DIM_CONFLICT",
                            table=it.table.name,
                            column=col.name,
                            requested_dim=req_dim,
                            live_unit=col.unit,
                            live_dim=live_dim,
                            live_access="rw" if it.writable else "ro",
                            round_index=round_index,
                        )
                    )
        return tuple(conflicts)

    @staticmethod
    def _default_reprobe_on_dim_conflict(
        queries: Sequence[ProbeQuery],
        conflicts: Sequence[ForagingConflictObservation],
    ) -> tuple[ProbeQuery, ...]:
        """Relax conflicting guessed dims to authoritative live catalog units for Round 2."""
        live_units = tuple(
            dict.fromkeys(
                c.live_unit
                for c in conflicts
                if c.kind == "DIM_CONFLICT" and c.live_unit
            )
        )
        conflict_tables = tuple(
            dict.fromkeys(c.table for c in conflicts if c.kind == "DIM_CONFLICT")
        )
        reprobed: list[ProbeQuery] = []
        for q in queries:
            new_terms = tuple(dict.fromkeys((*q.terms, *conflict_tables)))
            reprobed.append(
                ProbeQuery(
                    terms=new_terms,
                    dims=live_units,
                    access=q.access,
                    max_k=q.max_k,
                    required_backends=q.required_backends,
                )
            )
        return tuple(reprobed)

    def run(
        self,
        queries: Sequence[ProbeQuery],
        *,
        sketch: TypedHoleSketch | None = None,
        budget: ForagingBudget | None = None,
        item_id: str = "",
        reprobe_fn: Callable[
            [tuple[ProbeQuery, ...], tuple[ForagingConflictObservation, ...]],
            Sequence[ProbeQuery],
        ]
        | None = None,
    ) -> ForagingTrace:
        """Execute bounded closed-loop PROBE -> INSPECT -> conflict observation -> RE-PROBE."""
        t0 = time.perf_counter()
        b = budget or ForagingBudget()
        effective_queries = tuple(queries[: b.max_probe_steps])

        # 1. Exhaustive capability check -> PROVEN_ABSENT (never confused with budget exhaustion)
        req_backends: set[str] = set(sketch.required_backends if sketch else ())
        eff_access: ForagingAccess = sketch.access if sketch else "any"
        for q in effective_queries:
            req_backends.update(q.required_backends)
            if eff_access == "any" and q.access != "any":
                eff_access = q.access
        absent = self.check_declared_capabilities(
            required_backends=sorted(req_backends),
            access=eff_access,
        )
        if absent:
            access_conflicts = (
                self._detect_access_conflicts(
                    effective_queries, eff_access=eff_access, round_index=1
                )
                if "access:rw" in absent
                else ()
            )
            return ForagingTrace(
                status="PROVEN_ABSENT",
                queries=effective_queries,
                selected_tables=(),
                inspected_edges=(),
                grounded_dims=(),
                ungrounded_dims=tuple(sorted(sketch.normalized_dims()))
                if sketch
                else (),
                absent_capabilities=absent,
                steps_used=0,
                probe_ms=(time.perf_counter() - t0) * 1000.0,
                note=f"declared registry exhaustively lacks {list(absent)}",
                conflicts=access_conflicts,
                rounds_used=1,
            )

        if not effective_queries:
            return ForagingTrace(
                status="HALT_BUDGET_EXHAUSTED",
                queries=(),
                selected_tables=(),
                inspected_edges=(),
                grounded_dims=(),
                ungrounded_dims=tuple(sorted(sketch.normalized_dims()))
                if sketch
                else (),
                absent_capabilities=(),
                steps_used=0,
                probe_ms=(time.perf_counter() - t0) * 1000.0,
                note="no valid PROBE queries supplied within budget",
                conflicts=(),
                rounds_used=1,
            )

        # 1b. Table-specific ACCESS_CONFLICT when catalog has writable tables elsewhere,
        #     but the exact named table/column in query.terms is read-only.
        access_conflicts = self._detect_access_conflicts(
            effective_queries, eff_access=eff_access, round_index=1
        )
        if access_conflicts:
            absent_ro = tuple(
                sorted({f"access:rw:{c.table}" for c in access_conflicts})
            )
            return ForagingTrace(
                status="PROVEN_ABSENT",
                queries=effective_queries,
                selected_tables=(),
                inspected_edges=(),
                grounded_dims=(),
                ungrounded_dims=tuple(sorted(sketch.normalized_dims()))
                if sketch
                else (),
                absent_capabilities=absent_ro,
                steps_used=0,
                probe_ms=(time.perf_counter() - t0) * 1000.0,
                note=f"live schema access conflict: read-only target {[c.table for c in access_conflicts]}",
                conflicts=access_conflicts,
                rounds_used=1,
            )

        # 2. Bounded closed-loop PROBE + INSPECT + conflict observation -> RE-PROBE
        all_queries_history: list[ProbeQuery] = []
        all_conflicts: list[ForagingConflictObservation] = []
        round_queries = effective_queries
        total_steps = 0

        for round_idx in range(1, b.max_rounds + 1):
            round_queries = tuple(round_queries[: b.max_probe_steps])
            all_queries_history.extend(round_queries)
            accumulated: dict[str, tuple[float, bytes, _IndexedTable]] = {}
            positive_hits = 0
            all_query_dims: set[str] = set(sketch.normalized_dims() if sketch else ())
            for q in round_queries:
                total_steps += 1
                all_query_dims.update(q.normalized_dims())
                scored = self.probe_scored(q, item_id=item_id)
                for sc, th, it in scored[: b.max_tables]:
                    if sc > 0.0:
                        positive_hits += 1
                        prev = accumulated.get(it.table.name)
                        if prev is None or sc > prev[0]:
                            accumulated[it.table.name] = (sc, th, it)

            if positive_hits == 0:
                return ForagingTrace(
                    status="HALT_BUDGET_EXHAUSTED",
                    queries=tuple(all_queries_history),
                    selected_tables=(),
                    inspected_edges=(),
                    grounded_dims=(),
                    ungrounded_dims=tuple(sorted(all_query_dims)),
                    absent_capabilities=(),
                    steps_used=total_steps,
                    probe_ms=(time.perf_counter() - t0) * 1000.0,
                    note="zero catalog matches within foraging step budget",
                    conflicts=tuple(all_conflicts),
                    rounds_used=round_idx,
                )

            cap_tables = b.effective_max_tables
            ranked_seeds = sorted(
                accumulated.values(), key=lambda row: (-row[0], row[1])
            )
            seed_limit = (
                max(1, cap_tables - b.max_inspect_hops)
                if (b.max_inspect_hops > 0 and self._fk_edges and cap_tables >= 2)
                else cap_tables
            )
            seed_tables = [row[2].table for row in ranked_seeds[:seed_limit]]
            effective_sketch = sketch or TypedHoleSketch(
                required_dims=tuple(sorted(all_query_dims)),
                access=eff_access,
                required_backends=tuple(sorted(req_backends)),
            )
            round_terms = tuple(
                dict.fromkeys(t for q in round_queries for t in q.terms)
            )
            inspected_tables, used_edges = self.inspect(
                seed_tables,
                max_hops=b.max_inspect_hops,
                sketch=effective_sketch,
                max_tables=cap_tables,
                query_terms=round_terms,
            )
            picked_list = list(inspected_tables)
            picked_names = {t.name for t in picked_list}
            for _sc, _th, it in ranked_seeds:
                if len(picked_list) >= cap_tables:
                    break
                if it.table.name not in picked_names:
                    picked_list.append(it.table)
                    picked_names.add(it.table.name)

            selected_indexed = [self._by_name[t.name] for t in picked_list]
            req_dims = effective_sketch.normalized_dims()
            grounded_dims, ungrounded_dims = _dims_grounded_by_tables(
                req_dims, selected_indexed, used_edges
            )

            insufficient_dims = (sketch is not None and bool(ungrounded_dims)) or (
                bool(req_dims) and not grounded_dims
            )
            if not insufficient_dims:
                return ForagingTrace(
                    status="GROUNDED",
                    queries=tuple(all_queries_history),
                    selected_tables=tuple(picked_list),
                    inspected_edges=used_edges,
                    grounded_dims=tuple(sorted(grounded_dims)),
                    ungrounded_dims=tuple(sorted(ungrounded_dims)),
                    absent_capabilities=(),
                    steps_used=total_steps,
                    probe_ms=(time.perf_counter() - t0) * 1000.0,
                    note=(
                        "grounded via closed-loop conflict RE-PROBE"
                        if round_idx > 1
                        else "grounded via bounded PROBE+INSPECT"
                    ),
                    conflicts=tuple(all_conflicts),
                    rounds_used=round_idx,
                )

            round_conflicts = self._detect_dim_conflicts(
                round_queries,
                selected_indexed,
                ungrounded_dims,
                round_index=round_idx,
            )
            if round_conflicts:
                all_conflicts.extend(round_conflicts)

            # Closed-loop Round 2 resolution ONLY when a live DIM_CONFLICT was observed
            # on an exact-matched catalog identifier and round budget remains.
            if round_conflicts and round_idx < b.max_rounds and sketch is None:
                if reprobe_fn is not None:
                    next_q = tuple(reprobe_fn(round_queries, round_conflicts))
                else:
                    next_q = self._default_reprobe_on_dim_conflict(
                        round_queries, round_conflicts
                    )
                if next_q:
                    round_queries = next_q
                    continue

            return ForagingTrace(
                status="HALT_BUDGET_EXHAUSTED",
                queries=tuple(all_queries_history),
                selected_tables=tuple(picked_list),
                inspected_edges=used_edges,
                grounded_dims=tuple(sorted(grounded_dims)),
                ungrounded_dims=tuple(sorted(ungrounded_dims)),
                absent_capabilities=(),
                steps_used=total_steps,
                probe_ms=(time.perf_counter() - t0) * 1000.0,
                note=f"foraging budget exhausted before grounding dims {sorted(ungrounded_dims)}",
                conflicts=tuple(all_conflicts),
                rounds_used=round_idx,
            )

        raise AssertionError("unreachable foraging loop exit")


__all__ = [
    "ForagingAccess",
    "ForagingBudget",
    "ForagingConflictKind",
    "ForagingConflictObservation",
    "ForagingRunner",
    "ForagingStatus",
    "ForagingSyntaxReject",
    "ForagingTrace",
    "ProbeQuery",
    "TypedHoleSketch",
    "format_fk_link_lines",
    "index_table_catalog",
    "normalize_dimension_token",
    "parse_probe_query",
    "serialize_probe_query",
]
