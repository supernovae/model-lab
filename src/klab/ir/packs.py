"""Declarative 3-Graph Knowledge Pack loader for DarkMatter Step-Function Fabric.

A ``pack.yaml`` manifest drives an entire domain vertical with ZERO domain
Python inside ``model-lab`` by declaring three orthogonal graphs:

1. **Knowledge Graph:** SQLite database path (or declarative seed tables/rows),
   per-column typed physical units, optional SQLite FTS5 document index, and
   optional sandboxed ``repo_root`` directory.
2. **Capability Graph:** Active built-in or ``klab.backends`` plugin names,
   parameters, optional crystallized ``MacroStore`` path, and explicit
   ``writable_tables`` policy for dry-run ``PROPOSE_WRITE -> PLAN_READY``.
3. **Neural Specialization Graph:** Optional transducer checkpoint, Waymark
   gate checkpoint, and checkpoint-bound ``WaymarkCalibration`` sidecar.
"""

from __future__ import annotations

import re
import sqlite3
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from klab.ir.backends import (
    _require_sql_ident,
    discover_backends,
    is_known_unit,
)
from klab.ir.code_airlock import (
    DEFAULT_CHECKS as _DEFAULT_CODE_CHECKS,
)
from klab.ir.code_airlock import (
    DEFAULT_READ_ONLY_GLOBS as _DEFAULT_CODE_RO_GLOBS,
)
from klab.ir.code_airlock import (
    DEFAULT_SECRET_GLOBS as _DEFAULT_CODE_SECRET_GLOBS,
)
from klab.ir.code_airlock import (
    DEFAULT_TIMEOUT_S as _DEFAULT_CODE_TIMEOUT_S,
)
from klab.ir.code_airlock import (
    CodeAirlockBackend,
    build_toolchain,
    discover_toolchains,
    materialize_seed_git_repo,
)
from klab.ir.world import ColumnSpec, SchemaSpec, TableSpec

_PACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,63}$")
_VALID_COL_TYPES = frozenset({"TEXT", "INTEGER", "REAL"})


@dataclass(frozen=True, slots=True)
class PackTableSpec:
    """Declarative SQLite table specification inside a ``pack.yaml``."""

    name: str
    key_col: str
    columns: tuple[ColumnSpec, ...]
    writable: bool = False
    seed_rows: tuple[dict[str, int | float | str], ...] = ()

    def to_table_spec(self, *, writable: bool | None = None) -> TableSpec:
        return TableSpec(
            name=self.name,
            key_col=self.key_col,
            columns=self.columns,
            row_keys=tuple(str(r[self.key_col]) for r in self.seed_rows),
            writable=self.writable if writable is None else writable,
        )


@dataclass(frozen=True, slots=True)
class PackFtsSpec:
    """Declarative generic SQLite FTS5 index descriptor."""

    table: str
    id_col: str = "doc_id"
    text_col: str = "body"
    meta_cols: tuple[str, ...] = ()
    seed_docs: tuple[dict[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class PackWaypathSpec:
    """Declarative generic read-only Waypath messy-web forensics descriptor."""

    as_of_utc: str = "2026-12-28T00:00:00Z"
    allowed_domains: tuple[str, ...] = ()
    blocked_domains: tuple[str, ...] = ()
    domain_tiers: dict[str, str] = None  # type: ignore[assignment]
    allow_loopback: bool = False
    simhash_max_hamming: int = 8
    min_shingle_jaccard: float = 0.28
    min_shingle_containment: float = 0.45
    snapshots_path: Path | None = None
    snapshots: tuple[dict[str, Any], ...] = ()
    fetch_workers: int = 1

    def __post_init__(self) -> None:
        if self.domain_tiers is None:
            object.__setattr__(self, "domain_tiers", {})


@dataclass(frozen=True, slots=True)
class PackCodeAirlockSpec:
    """Declarative generic Code Airlock descriptor inside ``knowledge.code_airlock``."""

    toolchain: str = "python"
    checks: tuple[str, ...] = _DEFAULT_CODE_CHECKS
    read_only_globs: tuple[str, ...] = _DEFAULT_CODE_RO_GLOBS
    secret_globs: tuple[str, ...] = _DEFAULT_CODE_SECRET_GLOBS
    timeout_s: float = _DEFAULT_CODE_TIMEOUT_S
    repo_root: Path | None = None
    seed_files: tuple[tuple[str, str], ...] = ()


@dataclass(frozen=True, slots=True)
class KnowledgeGraphSpec:
    """Graph 1: Knowledge sources (SQLite tables, units, FTS5, Waypath, code airlock, repo root, or OpenAPI 3.x)."""

    schema_id: str
    db_path: Path | None = None
    tables: tuple[PackTableSpec, ...] = ()
    fts: PackFtsSpec | None = None
    waypath: PackWaypathSpec | None = None
    code_airlock: PackCodeAirlockSpec | None = None
    repo_root: Path | None = None
    world_seed: int = 42
    openapi_spec: Path | None = None
    base_url: str | None = None
    env_tag: str = "default"
    fk_edges: tuple[tuple[str, str, str], ...] = ()
    openapi_spec_sha256: str | None = None
    openapi_endpoint_count: int = 0

    def column_units_map(self) -> dict[str, dict[str, str]]:
        out: dict[str, dict[str, str]] = {}
        for tbl in self.tables:
            units = {c.name: c.unit for c in tbl.columns if c.unit}
            if units:
                out[tbl.name] = units
        return out

    def schema_spec(self) -> SchemaSpec:
        return SchemaSpec(
            schema_id=self.schema_id,
            tables=tuple(t.to_table_spec() for t in self.tables),
        )


@dataclass(frozen=True, slots=True)
class CapabilityGraphSpec:
    """Graph 2: Active deterministic backends, macros, and write permissions."""

    backends: tuple[str, ...]
    backend_params: dict[str, dict[str, Any]]
    macro_store: Path | None = None
    writable_tables: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class NeuralGraphSpec:
    """Graph 3: Optional transducer + calibrated Waymark specialization."""

    transducer_run_id: str | None = None
    transducer_runs_dir: Path | None = None
    transducer_checkpoint: str | None = None
    waymark_run_id: str | None = None
    waymark_runs_dir: Path | None = None
    waymark_checkpoint: str | None = None
    waymark_calibration: Path | None = None
    backend: str = "cpu"


@dataclass(frozen=True, slots=True)
class PackPresetSpec:
    """Declarative UI/CLI demonstration preset stored inside ``pack.yaml``."""

    preset_id: str
    title: str
    badge: str
    prompt: str
    mode: str = "run"
    replay_ir: str | None = None
    replay_action: str | None = None
    description: str = ""
    macro_name: str | None = None


@dataclass(frozen=True, slots=True)
class KnowledgePack:
    """Validated 3-Graph declarative pack loaded from ``pack.yaml``."""

    pack_id: str
    name: str
    description: str
    pack_path: Path
    knowledge: KnowledgeGraphSpec
    capability: CapabilityGraphSpec
    neural: NeuralGraphSpec
    presets: tuple[PackPresetSpec, ...] = ()

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "format": "klab-fabric-pack-v1",
            "pack_id": self.pack_id,
            "name": self.name,
            "description": self.description,
            "knowledge": {
                "schema_id": self.knowledge.schema_id,
                "db_path": (
                    str(self.knowledge.db_path)
                    if self.knowledge.db_path is not None
                    else None
                ),
                "tables": [
                    {
                        "name": t.name,
                        "key_col": t.key_col,
                        "writable": t.name in self.capability.writable_tables,
                        "seed_row_count": len(t.seed_rows),
                        "columns": [
                            {
                                "name": c.name,
                                "col_type": c.col_type,
                                "unit": c.unit or None,
                            }
                            for c in t.columns
                        ],
                    }
                    for t in self.knowledge.tables
                ],
                "fts": (
                    {
                        "table": self.knowledge.fts.table,
                        "id_col": self.knowledge.fts.id_col,
                        "text_col": self.knowledge.fts.text_col,
                        "meta_cols": list(self.knowledge.fts.meta_cols),
                        "seed_doc_count": len(self.knowledge.fts.seed_docs),
                    }
                    if self.knowledge.fts is not None
                    else None
                ),
                "waypath": (
                    {
                        "as_of_utc": self.knowledge.waypath.as_of_utc,
                        "allowed_domains": list(self.knowledge.waypath.allowed_domains),
                        "blocked_domains": list(self.knowledge.waypath.blocked_domains),
                        "domain_tiers": dict(self.knowledge.waypath.domain_tiers),
                        "snapshot_count": len(self.knowledge.waypath.snapshots),
                    }
                    if self.knowledge.waypath is not None
                    else None
                ),
                "code_airlock": (
                    {
                        "toolchain": self.knowledge.code_airlock.toolchain,
                        "checks": list(self.knowledge.code_airlock.checks),
                        "read_only_globs": list(
                            self.knowledge.code_airlock.read_only_globs
                        ),
                        "secret_globs": list(self.knowledge.code_airlock.secret_globs),
                        "timeout_s": self.knowledge.code_airlock.timeout_s,
                        "repo_root": (
                            str(self.knowledge.code_airlock.repo_root)
                            if self.knowledge.code_airlock.repo_root is not None
                            else None
                        ),
                        "seed_file_count": len(self.knowledge.code_airlock.seed_files),
                    }
                    if self.knowledge.code_airlock is not None
                    else None
                ),
                "repo_root": (
                    str(self.knowledge.repo_root)
                    if self.knowledge.repo_root is not None
                    else None
                ),
                "openapi_spec": (
                    str(self.knowledge.openapi_spec)
                    if self.knowledge.openapi_spec is not None
                    else None
                ),
                "base_url": self.knowledge.base_url,
                "env_tag": self.knowledge.env_tag,
                "openapi_endpoint_count": self.knowledge.openapi_endpoint_count,
                "fk_edge_count": len(self.knowledge.fk_edges),
                "world_seed": self.knowledge.world_seed,
            },
            "capability": {
                "backends": list(self.capability.backends),
                "writable_tables": list(self.capability.writable_tables),
                "macro_store": (
                    str(self.capability.macro_store)
                    if self.capability.macro_store is not None
                    else None
                ),
            },
            "neural": {
                "transducer_run_id": self.neural.transducer_run_id,
                "waymark_run_id": self.neural.waymark_run_id,
                "waymark_calibration": (
                    str(self.neural.waymark_calibration)
                    if self.neural.waymark_calibration is not None
                    else None
                ),
                "backend": self.neural.backend,
            },
            "presets": [
                {
                    "id": p.preset_id,
                    "title": p.title,
                    "badge": p.badge,
                    "prompt": p.prompt,
                    "mode": p.mode,
                    "replay_ir": p.replay_ir,
                    "replay_action": p.replay_action,
                    "description": p.description,
                    "macro_name": p.macro_name,
                }
                for p in self.presets
            ],
        }


def _resolve_rel(base_dir: Path, raw: Any) -> Path | None:
    if raw is None or raw == "":
        return None
    p = Path(str(raw))
    return p if p.is_absolute() else (base_dir / p).resolve()


def load_pack(path: Path | str) -> KnowledgePack:
    """Load and strictly validate a declarative 3-Graph ``pack.yaml`` manifest."""
    pack_path = Path(path).resolve()
    if not pack_path.is_file():
        raise FileNotFoundError(f"pack manifest not found: {pack_path}")
    raw = yaml.safe_load(pack_path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping):
        raise TypeError(f"pack manifest must be a YAML mapping: {pack_path}")
    if raw.get("kind") not in ("fabric_pack", None):
        raise ValueError(f"unexpected pack kind {raw.get('kind')!r} in {pack_path}")

    pack_id = str(raw.get("pack_id") or pack_path.stem).strip()
    if not _PACK_ID_RE.fullmatch(pack_id):
        raise ValueError(
            f"invalid pack_id {pack_id!r}; expected lowercase slug matching {_PACK_ID_RE.pattern}"
        )
    name = str(raw.get("name") or pack_id).strip()
    description = str(raw.get("description") or "").strip()
    base_dir = pack_path.parent

    # --- Graph 1: Knowledge Graph ---
    k_raw = raw.get("knowledge")
    if not isinstance(k_raw, Mapping):
        raise TypeError(f"pack {pack_id!r} missing required 'knowledge' mapping")
    schema_id = str(k_raw.get("schema_id") or pack_id.replace("-", "_")).strip()
    _require_sql_ident(schema_id, "schema_id")
    db_path = _resolve_rel(base_dir, k_raw.get("db_path"))
    repo_root = _resolve_rel(base_dir, k_raw.get("repo_root"))
    openapi_spec = _resolve_rel(base_dir, k_raw.get("openapi_spec"))
    raw_base_url = str(k_raw.get("base_url") or "").strip() or None
    env_tag = str(k_raw.get("env_tag") or "default").strip() or "default"
    world_seed = int(k_raw.get("world_seed", 42))

    tables: list[PackTableSpec] = []
    seen_tables: set[str] = set()
    writable_from_tables: list[str] = []
    fk_edges: tuple[tuple[str, str, str], ...] = ()
    openapi_spec_sha256: str | None = None
    openapi_endpoint_count = 0

    if openapi_spec is not None:
        from klab.ir.openapi import (
            load_openapi_spec,
            openapi_to_schema_and_edges,
            validate_http_base_url,
        )

        spec_dict, spec_sha = load_openapi_spec(openapi_spec)
        catalog = openapi_to_schema_and_edges(
            spec_dict, spec_sha256=spec_sha, schema_id=schema_id
        )
        openapi_spec_sha256 = catalog.spec_sha256
        openapi_endpoint_count = catalog.endpoint_count
        fk_edges = catalog.fk_edges
        if raw_base_url is None and catalog.base_url:
            raw_base_url = catalog.base_url
        if raw_base_url is not None and raw_base_url != "mock://local":
            raw_base_url = validate_http_base_url(raw_base_url)
        for res in catalog.resources.values():
            seen_tables.add(res.table_name)
            if res.writable:
                writable_from_tables.append(res.table_name)
            tables.append(
                PackTableSpec(
                    name=res.table_name,
                    key_col=res.key_col,
                    columns=res.columns,
                    writable=res.writable,
                    seed_rows=res.seed_rows,
                )
            )
    elif raw_base_url is not None:
        from klab.ir.openapi import validate_http_base_url

        if raw_base_url != "mock://local":
            raw_base_url = validate_http_base_url(raw_base_url)
    for t_raw in k_raw.get("tables") or ():
        if not isinstance(t_raw, Mapping):
            raise TypeError(f"pack {pack_id!r}: table entry must be a mapping")
        t_name = _require_sql_ident(str(t_raw["name"]), "table name")
        if t_name in seen_tables:
            raise ValueError(f"pack {pack_id!r}: duplicate table {t_name!r}")
        seen_tables.add(t_name)
        key_col = _require_sql_ident(str(t_raw["key_col"]), "key_col")
        cols: list[ColumnSpec] = []
        col_names: set[str] = set()
        for c_raw in t_raw.get("columns") or ():
            if not isinstance(c_raw, Mapping):
                raise TypeError(
                    f"pack {pack_id!r}: column entry on {t_name!r} must be a mapping"
                )
            c_name = _require_sql_ident(str(c_raw["name"]), "column name")
            if c_name in col_names:
                raise ValueError(
                    f"pack {pack_id!r}: duplicate column {c_name!r} on {t_name!r}"
                )
            col_names.add(c_name)
            c_type = str(c_raw.get("type", "TEXT")).upper()
            if c_type not in _VALID_COL_TYPES:
                raise ValueError(
                    f"pack {pack_id!r}: invalid column type {c_type!r} on {t_name}.{c_name}"
                )
            c_unit = str(c_raw.get("unit") or "").strip()
            if c_unit and not is_known_unit(c_unit):
                raise ValueError(
                    f"pack {pack_id!r}: unknown unit {c_unit!r} on {t_name}.{c_name}"
                )
            cols.append(ColumnSpec(c_name, c_type, unit=c_unit))  # type: ignore[arg-type]
        if key_col not in col_names:
            raise ValueError(
                f"pack {pack_id!r}: key_col {key_col!r} not in columns of {t_name!r}"
            )
        cols.sort(key=lambda c: 0 if c.name == key_col else 1)
        writable = bool(t_raw.get("writable", False))
        if writable:
            writable_from_tables.append(t_name)
        seed_rows: list[dict[str, int | float | str]] = []
        for row_raw in t_raw.get("seed_rows") or ():
            if not isinstance(row_raw, Mapping):
                raise TypeError(f"pack {pack_id!r}: seed_row must be a mapping")
            missing = col_names - set(row_raw.keys())
            if missing:
                raise ValueError(
                    f"pack {pack_id!r}: seed_row in {t_name!r} missing columns {sorted(missing)}"
                )
            seed_rows.append({c.name: row_raw[c.name] for c in cols})
        tables.append(
            PackTableSpec(
                name=t_name,
                key_col=key_col,
                columns=tuple(cols),
                writable=writable,
                seed_rows=tuple(seed_rows),
            )
        )

    fts_spec: PackFtsSpec | None = None
    fts_raw = k_raw.get("fts")
    if fts_raw is not None:
        if not isinstance(fts_raw, Mapping):
            raise TypeError(f"pack {pack_id!r}: knowledge.fts must be a mapping")
        fts_table = _require_sql_ident(str(fts_raw["table"]), "fts.table")
        id_col = _require_sql_ident(str(fts_raw.get("id_col", "doc_id")), "fts.id_col")
        text_col = _require_sql_ident(
            str(fts_raw.get("text_col", "body")), "fts.text_col"
        )
        meta_cols = tuple(
            _require_sql_ident(str(c), "fts.meta_col")
            for c in (fts_raw.get("meta_cols") or ())
        )
        seed_docs: list[dict[str, str]] = []
        req_fts_cols = {id_col, text_col, *meta_cols}
        for d_raw in fts_raw.get("seed_docs") or ():
            if not isinstance(d_raw, Mapping):
                raise TypeError(f"pack {pack_id!r}: fts seed_doc must be a mapping")
            missing = req_fts_cols - set(d_raw.keys())
            if missing:
                raise ValueError(
                    f"pack {pack_id!r}: fts seed_doc missing fields {sorted(missing)}"
                )
            seed_docs.append({k: str(d_raw[k]) for k in (id_col, *meta_cols, text_col)})
        fts_spec = PackFtsSpec(
            table=fts_table,
            id_col=id_col,
            text_col=text_col,
            meta_cols=meta_cols,
            seed_docs=tuple(seed_docs),
        )

    waypath_spec: PackWaypathSpec | None = None
    wp_raw = k_raw.get("waypath")
    if wp_raw is not None:
        if not isinstance(wp_raw, Mapping):
            raise TypeError(f"pack {pack_id!r}: knowledge.waypath must be a mapping")
        allowed_wp_keys = {
            "as_of_utc",
            "allowed_domains",
            "blocked_domains",
            "domain_tiers",
            "allow_loopback",
            "fetch_workers",
            "simhash_max_hamming",
            "min_shingle_jaccard",
            "min_shingle_containment",
            "snapshots_path",
            "snapshots",
        }
        extra_wp_keys = set(wp_raw.keys()) - allowed_wp_keys
        if extra_wp_keys:
            raise ValueError(
                f"pack {pack_id!r}: unexpected keys under knowledge.waypath: {sorted(extra_wp_keys)!r}"
            )
        raw_allow_loop = wp_raw.get("allow_loopback", False)
        if not isinstance(raw_allow_loop, bool):
            raise TypeError(
                f"pack {pack_id!r}: knowledge.waypath.allow_loopback must be a boolean, got {raw_allow_loop!r}"
            )
        raw_allowed = wp_raw.get("allowed_domains") or ()
        if isinstance(raw_allowed, (str, bytes)) or not isinstance(
            raw_allowed, Sequence
        ):
            raise TypeError(
                f"pack {pack_id!r}: knowledge.waypath.allowed_domains must be a list"
            )
        raw_blocked = wp_raw.get("blocked_domains") or ()
        if isinstance(raw_blocked, (str, bytes)) or not isinstance(
            raw_blocked, Sequence
        ):
            raise TypeError(
                f"pack {pack_id!r}: knowledge.waypath.blocked_domains must be a list"
            )
        raw_tiers = wp_raw.get("domain_tiers") or {}
        if not isinstance(raw_tiers, Mapping):
            raise TypeError(
                f"pack {pack_id!r}: knowledge.waypath.domain_tiers must be a mapping"
            )
        snapshots_path = _resolve_rel(base_dir, wp_raw.get("snapshots_path"))
        raw_snaps: list[Any] = list(wp_raw.get("snapshots") or ())
        if snapshots_path is not None:
            if not snapshots_path.is_file():
                raise FileNotFoundError(
                    f"pack {pack_id!r}: waypath snapshots_path not found: {snapshots_path}"
                )
            loaded_snaps = yaml.safe_load(snapshots_path.read_text(encoding="utf-8"))
            if isinstance(loaded_snaps, Mapping):
                loaded_snaps = loaded_snaps.get("snapshots", [])
            if not isinstance(loaded_snaps, list):
                raise TypeError(
                    f"pack {pack_id!r}: waypath snapshots file must contain a list"
                )
            raw_snaps.extend(loaded_snaps)
        parsed_snaps: list[dict[str, Any]] = []
        for s_raw in raw_snaps:
            if not isinstance(s_raw, Mapping):
                raise TypeError(
                    f"pack {pack_id!r}: waypath snapshot entry must be a mapping"
                )
            if not s_raw.get("doc_id") or not s_raw.get("url"):
                raise ValueError(
                    f"pack {pack_id!r}: waypath snapshot requires 'doc_id' and 'url'"
                )
            if (
                s_raw.get("html") is None
                and s_raw.get("body") is None
                and not bool(s_raw.get("fetch", False))
            ):
                raise ValueError(
                    f"pack {pack_id!r}: waypath snapshot {s_raw.get('doc_id')!r} requires 'html', 'body', or fetch=True"
                )
            parsed_snaps.append(dict(s_raw))
        waypath_spec = PackWaypathSpec(
            as_of_utc=str(wp_raw.get("as_of_utc", "2026-12-28T00:00:00Z")),
            allowed_domains=tuple(str(d) for d in raw_allowed),
            blocked_domains=tuple(str(d) for d in raw_blocked),
            domain_tiers={str(k): str(v) for k, v in raw_tiers.items()},
            allow_loopback=raw_allow_loop,
            fetch_workers=wp_raw.get("fetch_workers", 1),
            simhash_max_hamming=int(wp_raw.get("simhash_max_hamming", 8)),
            min_shingle_jaccard=float(wp_raw.get("min_shingle_jaccard", 0.28)),
            min_shingle_containment=float(wp_raw.get("min_shingle_containment", 0.45)),
            snapshots_path=snapshots_path,
            snapshots=tuple(parsed_snaps),
        )

    code_airlock_spec: PackCodeAirlockSpec | None = None
    ca_raw = k_raw.get("code_airlock")
    if ca_raw is not None:
        if not isinstance(ca_raw, Mapping):
            raise TypeError(
                f"pack {pack_id!r}: knowledge.code_airlock must be a mapping"
            )
        allowed_ca_keys = {
            "toolchain",
            "checks",
            "read_only_globs",
            "secret_globs",
            "timeout_s",
            "repo_root",
            "seed_files",
        }
        extra_ca_keys = set(ca_raw.keys()) - allowed_ca_keys
        if extra_ca_keys:
            raise ValueError(
                f"pack {pack_id!r}: unexpected keys under knowledge.code_airlock: {sorted(extra_ca_keys)!r}"
            )
        ca_toolchain = str(ca_raw.get("toolchain", "python")).strip()
        avail_tc = discover_toolchains(include_builtins=True)
        if ca_toolchain not in avail_tc:
            raise ValueError(
                f"pack {pack_id!r}: unknown code_airlock toolchain {ca_toolchain!r}; available: {sorted(avail_tc)}"
            )
        raw_checks = ca_raw.get("checks", _DEFAULT_CODE_CHECKS)
        if isinstance(raw_checks, (str, bytes)) or not isinstance(raw_checks, Sequence):
            raise TypeError(
                f"pack {pack_id!r}: knowledge.code_airlock.checks must be a list"
            )
        raw_ro = ca_raw.get("read_only_globs", _DEFAULT_CODE_RO_GLOBS)
        if isinstance(raw_ro, (str, bytes)) or not isinstance(raw_ro, Sequence):
            raise TypeError(
                f"pack {pack_id!r}: knowledge.code_airlock.read_only_globs must be a list"
            )
        raw_sec = ca_raw.get("secret_globs", _DEFAULT_CODE_SECRET_GLOBS)
        if isinstance(raw_sec, (str, bytes)) or not isinstance(raw_sec, Sequence):
            raise TypeError(
                f"pack {pack_id!r}: knowledge.code_airlock.secret_globs must be a list"
            )
        ca_repo_root = _resolve_rel(base_dir, ca_raw.get("repo_root"))
        raw_seed_files = ca_raw.get("seed_files")
        parsed_seed_files: list[tuple[str, str]] = []
        if raw_seed_files is not None:
            if not isinstance(raw_seed_files, Mapping):
                raise TypeError(
                    f"pack {pack_id!r}: knowledge.code_airlock.seed_files must be a mapping of rel_path -> content"
                )
            for rel_p, body in sorted(raw_seed_files.items()):
                parsed_seed_files.append((str(rel_p), str(body)))
        if ca_repo_root is None and not parsed_seed_files:
            raise ValueError(
                f"pack {pack_id!r}: knowledge.code_airlock requires 'repo_root' or non-empty 'seed_files'"
            )
        code_airlock_spec = PackCodeAirlockSpec(
            toolchain=ca_toolchain,
            checks=tuple(str(c) for c in raw_checks),
            read_only_globs=tuple(str(g) for g in raw_ro),
            secret_globs=tuple(str(g) for g in raw_sec),
            timeout_s=float(ca_raw.get("timeout_s", _DEFAULT_CODE_TIMEOUT_S)),
            repo_root=ca_repo_root,
            seed_files=tuple(parsed_seed_files),
        )

    knowledge = KnowledgeGraphSpec(
        schema_id=schema_id,
        db_path=db_path,
        tables=tuple(tables),
        fts=fts_spec,
        waypath=waypath_spec,
        code_airlock=code_airlock_spec,
        repo_root=repo_root,
        world_seed=world_seed,
        openapi_spec=openapi_spec,
        base_url=raw_base_url,
        env_tag=env_tag,
        fk_edges=fk_edges,
        openapi_spec_sha256=openapi_spec_sha256,
        openapi_endpoint_count=openapi_endpoint_count,
    )

    # --- Graph 2: Capability Graph ---
    c_raw = raw.get("capability")
    if not isinstance(c_raw, Mapping):
        raise TypeError(f"pack {pack_id!r} missing required 'capability' mapping")
    available_backends = discover_backends(include_builtins=True)
    raw_backends = tuple(str(b).strip() for b in (c_raw.get("backends") or ()))
    if not raw_backends:
        raise ValueError(
            f"pack {pack_id!r}: capability.backends must list at least one backend"
        )
    for b_name in raw_backends:
        if b_name not in available_backends:
            raise ValueError(
                f"pack {pack_id!r}: unknown backend {b_name!r}; available: {sorted(available_backends)}"
            )
    if "fts" in raw_backends and knowledge.fts is None:
        raise ValueError(
            f"pack {pack_id!r}: capability enables 'fts' but knowledge.fts is not declared"
        )
    if "waypath" in raw_backends and knowledge.waypath is None:
        raise ValueError(
            f"pack {pack_id!r}: capability enables 'waypath' but knowledge.waypath is not declared"
        )
    if "code" in raw_backends and knowledge.code_airlock is None:
        raise ValueError(
            f"pack {pack_id!r}: capability enables 'code' but knowledge.code_airlock is not declared"
        )
    raw_bparams = c_raw.get("backend_params") or {}
    if not isinstance(raw_bparams, Mapping):
        raise TypeError(
            f"pack {pack_id!r}: capability.backend_params must be a mapping"
        )
    backend_params = {str(k): dict(v) for k, v in raw_bparams.items()}
    macro_store = _resolve_rel(base_dir, c_raw.get("macro_store"))
    explicit_writable = [str(t) for t in (c_raw.get("writable_tables") or ())]
    writable_tables = tuple(dict.fromkeys([*writable_from_tables, *explicit_writable]))
    if seen_tables:
        for wt in writable_tables:
            if wt not in seen_tables:
                raise ValueError(
                    f"pack {pack_id!r}: writable table {wt!r} is not declared in knowledge.tables"
                )
    capability = CapabilityGraphSpec(
        backends=raw_backends,
        backend_params=backend_params,
        macro_store=macro_store,
        writable_tables=writable_tables,
    )

    # --- Graph 3: Neural Specialization Graph (Optional) ---
    n_raw = raw.get("neural") or {}
    if not isinstance(n_raw, Mapping):
        raise TypeError(f"pack {pack_id!r}: neural section must be a mapping")
    neural = NeuralGraphSpec(
        transducer_run_id=(
            str(n_raw["transducer_run_id"])
            if n_raw.get("transducer_run_id") is not None
            else None
        ),
        transducer_runs_dir=_resolve_rel(base_dir, n_raw.get("transducer_runs_dir")),
        transducer_checkpoint=(
            str(n_raw["transducer_checkpoint"])
            if n_raw.get("transducer_checkpoint") is not None
            else None
        ),
        waymark_run_id=(
            str(n_raw["waymark_run_id"])
            if n_raw.get("waymark_run_id") is not None
            else None
        ),
        waymark_runs_dir=_resolve_rel(base_dir, n_raw.get("waymark_runs_dir")),
        waymark_checkpoint=(
            str(n_raw["waymark_checkpoint"])
            if n_raw.get("waymark_checkpoint") is not None
            else None
        ),
        waymark_calibration=_resolve_rel(base_dir, n_raw.get("waymark_calibration")),
        backend=str(n_raw.get("backend", "cpu")),
    )

    # --- Optional Declarative Presets ---
    presets: list[PackPresetSpec] = []
    for p_raw in raw.get("presets") or ():
        if not isinstance(p_raw, Mapping):
            raise TypeError(f"pack {pack_id!r}: preset entry must be a mapping")
        presets.append(
            PackPresetSpec(
                preset_id=str(p_raw["id"]),
                title=str(p_raw["title"]),
                badge=str(p_raw.get("badge", "DEMO")),
                prompt=str(p_raw["prompt"]),
                mode=str(p_raw.get("mode", "run")),
                replay_ir=(
                    str(p_raw["replay_ir"])
                    if p_raw.get("replay_ir") is not None
                    else None
                ),
                replay_action=(
                    str(p_raw["replay_action"])
                    if p_raw.get("replay_action") is not None
                    else None
                ),
                description=str(p_raw.get("description", "")),
                macro_name=(
                    str(p_raw["macro_name"])
                    if p_raw.get("macro_name") is not None
                    else None
                ),
            )
        )

    return KnowledgePack(
        pack_id=pack_id,
        name=name,
        description=description,
        pack_path=pack_path,
        knowledge=knowledge,
        capability=capability,
        neural=neural,
        presets=tuple(presets),
    )


def materialize_pack_db(
    pack: KnowledgePack,
    target_db_path: Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Materialize a pack's declarative SQLite tables + FTS5 index onto disk."""
    target = Path(target_db_path).resolve()
    if target.exists():
        if not overwrite:
            return target
        target.unlink()
    target.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(target))
    try:
        for tbl in pack.knowledge.tables:
            col_defs: list[str] = []
            for col in tbl.columns:
                pk = " PRIMARY KEY" if col.name == tbl.key_col else ""
                col_defs.append(f'"{col.name}" {col.col_type} NOT NULL{pk}')
            conn.execute(f'CREATE TABLE "{tbl.name}" ({", ".join(col_defs)})')
            if tbl.seed_rows:
                col_list = ", ".join(f'"{c.name}"' for c in tbl.columns)
                placeholders = ", ".join("?" for _ in tbl.columns)
                rows_to_insert = [
                    tuple(row[c.name] for c in tbl.columns) for row in tbl.seed_rows
                ]
                conn.executemany(
                    f'INSERT INTO "{tbl.name}" ({col_list}) VALUES ({placeholders})',
                    rows_to_insert,
                )
        if pack.knowledge.fts is not None:
            fts = pack.knowledge.fts
            all_fts_cols = (fts.id_col, *fts.meta_cols, fts.text_col)
            col_expr = ", ".join(f'"{c}"' for c in all_fts_cols)
            conn.execute(f'CREATE VIRTUAL TABLE "{fts.table}" USING fts5({col_expr})')
            if fts.seed_docs:
                placeholders = ", ".join("?" for _ in all_fts_cols)
                docs_to_insert = [
                    tuple(doc[c] for c in all_fts_cols) for doc in fts.seed_docs
                ]
                conn.executemany(
                    f'INSERT INTO "{fts.table}" ({col_expr}) VALUES ({placeholders})',
                    docs_to_insert,
                )
        conn.commit()
    finally:
        conn.close()
    return target


def resolve_pack_runtime_params(
    pack: KnowledgePack,
    *,
    sandbox_dir: Path | None = None,
    reset_db: bool = False,
) -> tuple[Path | None, dict[str, dict[str, Any]]]:
    """Resolve active SQLite DB path and backend_params for ``pack``.

    If ``pack.knowledge.db_path`` points to an existing DB file, uses it unless
    ``sandbox_dir`` is provided for isolated write sandboxing. Otherwise
    materializes declarative ``seed_rows`` / ``seed_docs`` into ``sandbox_dir``.
    """
    db_path: Path | None = pack.knowledge.db_path
    is_pure_openapi = (
        pack.knowledge.openapi_spec is not None
        and pack.knowledge.fts is None
        and db_path is None
    )
    if (
        not is_pure_openapi
        and (db_path is None or not db_path.is_file() or sandbox_dir is not None)
        and (pack.knowledge.tables or pack.knowledge.fts is not None)
    ):
        base = (
            Path(sandbox_dir).resolve()
            if sandbox_dir is not None
            else (pack.pack_path.parent / ".pack_cache").resolve()
        )
        target = base / f"{pack.pack_id}.sqlite"
        if db_path is not None and db_path.is_file() and sandbox_dir is not None:
            if reset_db or not target.is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(db_path.read_bytes())
            db_path = target
        else:
            db_path = materialize_pack_db(pack, target, overwrite=reset_db)

    params: dict[str, dict[str, Any]] = {
        k: dict(v) for k, v in pack.capability.backend_params.items()
    }
    if "fts" in pack.capability.backends and pack.knowledge.fts is not None:
        if db_path is None:
            raise ValueError(
                f"pack {pack.pack_id!r} enables fts but no SQLite database could be resolved"
            )
        fts = pack.knowledge.fts
        fts_cfg = dict(params.get("fts", {}))
        fts_cfg.setdefault("db_path", str(db_path))
        fts_cfg.setdefault("table", fts.table)
        fts_cfg.setdefault("id_col", fts.id_col)
        fts_cfg.setdefault("text_col", fts.text_col)
        fts_cfg.setdefault("meta_cols", list(fts.meta_cols))
        params["fts"] = fts_cfg
    if "repo" in pack.capability.backends and pack.knowledge.repo_root is not None:
        repo_cfg = dict(params.get("repo", {}))
        repo_cfg.setdefault("repo_root", str(pack.knowledge.repo_root))
        params["repo"] = repo_cfg
    if "waypath" in pack.capability.backends and pack.knowledge.waypath is not None:
        wp = pack.knowledge.waypath
        wp_cfg = dict(params.get("waypath", {}))
        wp_cfg.setdefault("as_of_utc", wp.as_of_utc)
        wp_cfg.setdefault("allowed_domains", list(wp.allowed_domains))
        wp_cfg.setdefault("blocked_domains", list(wp.blocked_domains))
        wp_cfg.setdefault("domain_tiers", dict(wp.domain_tiers))
        wp_cfg.setdefault("allow_loopback", wp.allow_loopback)
        wp_cfg.setdefault("fetch_workers", wp.fetch_workers)
        wp_cfg.setdefault("simhash_max_hamming", wp.simhash_max_hamming)
        wp_cfg.setdefault("min_shingle_jaccard", wp.min_shingle_jaccard)
        wp_cfg.setdefault("min_shingle_containment", wp.min_shingle_containment)
        wp_cfg.setdefault("snapshots", [dict(s) for s in wp.snapshots])
        params["waypath"] = wp_cfg
    if "code" in pack.capability.backends and pack.knowledge.code_airlock is not None:
        ca = pack.knowledge.code_airlock
        code_cfg = dict(params.get("code", {}))
        if ca.seed_files:
            base = (
                Path(sandbox_dir).resolve()
                if sandbox_dir is not None
                else (pack.pack_path.parent / ".pack_cache").resolve()
            )
            repo_dir = materialize_seed_git_repo(
                dict(ca.seed_files),
                base / f"{pack.pack_id}_code_repo",
                overwrite=reset_db,
            )
            code_cfg["repo_root"] = str(repo_dir)
        elif ca.repo_root is not None:
            code_cfg.setdefault("repo_root", str(ca.repo_root))
        code_cfg.setdefault("toolchain", ca.toolchain)
        code_cfg.setdefault("checks", list(ca.checks))
        code_cfg.setdefault("read_only_globs", list(ca.read_only_globs))
        code_cfg.setdefault("secret_globs", list(ca.secret_globs))
        code_cfg.setdefault("timeout_s", ca.timeout_s)
        params["code"] = code_cfg
    return db_path, params


def validate_pack(path: Path | str) -> dict[str, Any]:
    """Validate a ``pack.yaml`` manifest including schema, units, backends & replay IRs."""
    from klab.ir import IrFormat, parse_ir
    from klab.ir.waypath import WaypathBackend

    pack = load_pack(path)
    if pack.knowledge.repo_root is not None and not pack.knowledge.repo_root.is_dir():
        raise FileNotFoundError(
            f"pack {pack.pack_id!r}: repo_root does not exist: {pack.knowledge.repo_root}"
        )
    if (
        pack.knowledge.db_path is not None
        and not pack.knowledge.db_path.is_file()
        and not pack.knowledge.tables
        and pack.knowledge.fts is None
    ):
        raise FileNotFoundError(
            f"pack {pack.pack_id!r}: db_path does not exist and no seed tables declared: {pack.knowledge.db_path}"
        )
    if pack.knowledge.waypath is not None:
        wp = pack.knowledge.waypath
        WaypathBackend(
            snapshots=wp.snapshots,
            allowed_domains=wp.allowed_domains,
            blocked_domains=wp.blocked_domains,
            domain_tiers=wp.domain_tiers,
            as_of_utc=wp.as_of_utc,
            allow_loopback=wp.allow_loopback,
            fetch_workers=wp.fetch_workers,
            simhash_max_hamming=wp.simhash_max_hamming,
            min_shingle_jaccard=wp.min_shingle_jaccard,
            min_shingle_containment=wp.min_shingle_containment,
        )
    if pack.knowledge.code_airlock is not None:
        import tempfile as _tmp

        ca = pack.knowledge.code_airlock
        build_toolchain(ca.toolchain)
        if ca.seed_files:
            with _tmp.TemporaryDirectory(prefix="klab-pack-validate-code-") as td:
                repo_dir = materialize_seed_git_repo(
                    dict(ca.seed_files), Path(td) / "repo", overwrite=True
                )
                CodeAirlockBackend(
                    repo_root=repo_dir,
                    toolchain=ca.toolchain,
                    checks=ca.checks,
                    read_only_globs=ca.read_only_globs,
                    secret_globs=ca.secret_globs,
                    timeout_s=ca.timeout_s,
                )
        elif ca.repo_root is not None:
            if not ca.repo_root.is_dir():
                raise FileNotFoundError(
                    f"pack {pack.pack_id!r}: code_airlock repo_root does not exist: {ca.repo_root}"
                )
            CodeAirlockBackend(
                repo_root=ca.repo_root,
                toolchain=ca.toolchain,
                checks=ca.checks,
                read_only_globs=ca.read_only_globs,
                secret_globs=ca.secret_globs,
                timeout_s=ca.timeout_s,
            )
    for preset in pack.presets:
        if preset.replay_ir is not None:
            parse_ir(preset.replay_ir, IrFormat.SSA)
    return {
        "valid": True,
        "pack_id": pack.pack_id,
        "name": pack.name,
        "tables": len(pack.knowledge.tables),
        "has_fts": pack.knowledge.fts is not None,
        "has_waypath": pack.knowledge.waypath is not None,
        "waypath_snapshots": (
            len(pack.knowledge.waypath.snapshots)
            if pack.knowledge.waypath is not None
            else 0
        ),
        "has_code_airlock": pack.knowledge.code_airlock is not None,
        "code_toolchain": (
            pack.knowledge.code_airlock.toolchain
            if pack.knowledge.code_airlock is not None
            else None
        ),
        "has_repo_root": pack.knowledge.repo_root is not None,
        "has_openapi": pack.knowledge.openapi_spec is not None,
        "openapi_endpoints": pack.knowledge.openapi_endpoint_count,
        "fk_edges": len(pack.knowledge.fk_edges),
        "backends": list(pack.capability.backends),
        "writable_tables": list(pack.capability.writable_tables),
        "presets": len(pack.presets),
    }


__all__ = [
    "CapabilityGraphSpec",
    "KnowledgeGraphSpec",
    "KnowledgePack",
    "NeuralGraphSpec",
    "PackCodeAirlockSpec",
    "PackFtsSpec",
    "PackPresetSpec",
    "PackTableSpec",
    "PackWaypathSpec",
    "load_pack",
    "materialize_pack_db",
    "resolve_pack_runtime_params",
    "validate_pack",
]
