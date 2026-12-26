"""Generic declarative OpenAPI 3.x adapter for DarkMatter Step-Function Fabric.

Projects any OpenAPI 3.0/3.1 YAML or JSON specification directly into DarkMatter
Graph 1 (annotated ``TableSpec``s with ``[ro|rw]``, physical units, and FK edges)
and Graph 2 (spec-bound HTTP ``GET`` / dry-run ``PROPOSE_WRITE -> PLAN_READY ->
PATCH`` execution with ``world_identity`` ``WORLD_MISMATCH`` and ``ETag`` /
``If-Match`` ``412`` ``STALE_PLAN`` guards).

Contains zero domain-vertical strings, zero arbitrary URL construction, and zero
outbound network calls unless explicitly directed at a validated HTTP(S) base URL.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self

import yaml

from klab.canonical import canonical_digest
from klab.ir.ast import ExecutionError, canonical_scalar_key
from klab.ir.backends import _require_sql_ident, is_known_unit
from klab.ir.foraging import normalize_dimension_token
from klab.ir.world import ColumnSpec, ColumnType, SchemaSpec, TableSpec

_PATH_PARAM_RE = re.compile(r"\{([A-Za-z0-9_.\-]+)\}")
_SAFE_KEY_RE = re.compile(r"^[A-Za-z0-9_.\-:]+$")
_ALLOWED_HTTP_SCHEMES = frozenset({"http", "https"})
# Field-level updates use PATCH/PUT/POST; DELETE is excluded so GET+DELETE-only
# endpoints remain read-only ([ro]) and never trigger resource deletion on updates.
_MUTATING_METHODS = ("patch", "put", "post")
_YAML_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
_SPEC_CACHE_MAX = 64
_SPEC_CACHE_LOCK = threading.RLock()
# Maps (resolved_path, mtime_ns, size) -> (spec_sha256, serialized_json_or_none, spec_dict)
_SPEC_CACHE: OrderedDict[
    tuple[Path, int, int], tuple[str, str | None, dict[str, Any]]
] = OrderedDict()


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Block all HTTP 3xx redirects so OpenApiWorld cannot follow off-spec hosts/paths."""

    def redirect_request(  # type: ignore[override]
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise ExecutionError(
            f"HTTP redirect blocked ({code}) on {req.get_method()} {req.full_url}",
            code="HTTP_REDIRECT_BLOCKED",
        )


_NO_REDIRECT_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _normalize_ident(raw: str, label: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_]+", "_", raw.strip()).strip("_")
    if cleaned and cleaned[0].isdigit():
        cleaned = f"t_{cleaned}"
    return _require_sql_ident(cleaned, label)


def validate_http_base_url(base_url: str) -> str:
    """Validate and canonicalize an HTTP(S) base URL (blocks non-HTTP schemes and SSRF tricks)."""
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in base_url):
        raise ValueError("OpenAPI base_url must not contain control characters")
    raw = base_url.strip()
    if not raw:
        raise ValueError("base_url must be a non-empty http:// or https:// URL")
    if any(ch.isspace() for ch in raw):
        raise ValueError("OpenAPI base_url must not contain whitespace")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in _ALLOWED_HTTP_SCHEMES:
        raise ValueError(
            f"unsupported OpenAPI server scheme {parsed.scheme!r}; only http and https are permitted"
        )
    if not parsed.netloc or not parsed.hostname:
        raise ValueError(f"OpenAPI base_url missing host/netloc: {base_url!r}")
    if "@" in parsed.netloc or parsed.username or parsed.password:
        raise ValueError("OpenAPI base_url must not embed credentials")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid port in OpenAPI base_url: {base_url!r}") from exc
    if parsed.query or parsed.fragment:
        raise ValueError("OpenAPI base_url must not contain query or fragment")
    return raw.rstrip("/")


def load_openapi_spec(path: Path | str) -> tuple[dict[str, Any], str]:
    """Load and validate an OpenAPI 3.0/3.1 YAML or JSON file and return ``(spec, sha256)``."""
    spec_path = Path(path).resolve()
    if not spec_path.is_file():
        raise FileNotFoundError(f"OpenAPI spec not found: {spec_path}")
    st = spec_path.stat()
    cache_key = (spec_path, st.st_mtime_ns, st.st_size)
    with _SPEC_CACHE_LOCK:
        cached = _SPEC_CACHE.get(cache_key)
        if cached is not None:
            _SPEC_CACHE.move_to_end(cache_key)
            cached_sha, cached_json, cached_dict = cached
            if cached_json is not None:
                return json.loads(cached_json), cached_sha
            return copy.deepcopy(cached_dict), cached_sha

    raw_bytes = spec_path.read_bytes()
    spec_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    spec = yaml.load(raw_bytes.decode("utf-8"), Loader=_YAML_LOADER)
    if not isinstance(spec, Mapping):
        raise TypeError(f"OpenAPI spec must be a YAML/JSON mapping: {spec_path}")
    version = str(spec.get("openapi") or "").strip()
    if not version.startswith("3."):
        raise ValueError(
            f"unsupported OpenAPI version {version!r}; expected OpenAPI 3.0 or 3.1"
        )
    paths = spec.get("paths")
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError(
            f"OpenAPI spec must declare a non-empty 'paths' mapping: {spec_path}"
        )
    for srv in spec.get("servers") or ():
        if isinstance(srv, Mapping) and srv.get("url"):
            validate_http_base_url(str(srv["url"]))
    spec_dict = dict(spec)
    try:
        serialized: str | None = json.dumps(spec_dict)
    except TypeError:
        serialized = None
    with _SPEC_CACHE_LOCK:
        _SPEC_CACHE[cache_key] = (
            spec_sha256,
            serialized,
            spec_dict if serialized is None else {},
        )
        _SPEC_CACHE.move_to_end(cache_key)
        while len(_SPEC_CACHE) > _SPEC_CACHE_MAX:
            _SPEC_CACHE.popitem(last=False)
    return (
        json.loads(serialized) if serialized is not None else copy.deepcopy(spec_dict),
        spec_sha256,
    )


def _resolve_schema_node(
    node: Any,
    root_spec: Mapping[str, Any],
    seen_refs: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Resolve local JSON-Pointer ``$ref`` nodes (strictly forbids external URLs)."""
    if not isinstance(node, Mapping):
        return {}
    if "$ref" not in node:
        return dict(node)
    ref = str(node["$ref"]).strip()
    if not ref.startswith("#/"):
        raise ValueError(
            f"external OpenAPI $ref {ref!r} is forbidden; only local '#/' refs are allowed"
        )
    if ref in seen_refs:
        raise ValueError(f"cyclic OpenAPI $ref detected: {ref!r}")
    cur: Any = root_spec
    for part in ref[2:].split("/"):
        unescaped = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(cur, Mapping) or unescaped not in cur:
            raise ValueError(f"unresolved OpenAPI $ref {ref!r}")
        cur = cur[unescaped]
    resolved = _resolve_schema_node(cur, root_spec, seen_refs | {ref})
    # Preserve sibling extensions (e.g., x-klab-unit, x-klab-fk) on OpenAPI 3.1 refs
    for k, v in node.items():
        if k != "$ref" and k not in resolved:
            resolved[k] = v
    return resolved


def _openapi_type_to_col_type(prop_schema: Mapping[str, Any]) -> ColumnType:
    raw_type = prop_schema.get("type", "string")
    if isinstance(raw_type, list):
        non_null = [t for t in raw_type if t != "null"]
        raw_type = non_null[0] if non_null else "string"
    t_low = str(raw_type).lower()
    if t_low == "integer":
        return "INTEGER"
    if t_low == "number":
        return "REAL"
    return "TEXT"


def _extract_response_schema(
    get_op: Mapping[str, Any], root_spec: Mapping[str, Any]
) -> dict[str, Any]:
    responses = get_op.get("responses")
    if not isinstance(responses, Mapping):
        return {}
    resp = None
    for code in ("200", 200, "201", 201):
        if code in responses:
            resp = responses[code]
            break
    if resp is None:
        for k, v in responses.items():
            if str(k).startswith("2"):
                resp = v
                break
    if not isinstance(resp, Mapping):
        return {}
    resp = _resolve_schema_node(resp, root_spec)
    content = resp.get("content")
    if not isinstance(content, Mapping):
        return {}
    media = content.get("application/json")
    if not isinstance(media, Mapping):
        media = next(
            (v for k, v in content.items() if "json" in str(k).lower()),
            None,
        )
    if not isinstance(media, Mapping):
        return {}
    return _resolve_schema_node(media.get("schema") or {}, root_spec)


@dataclass(frozen=True, slots=True)
class OpenApiResourceSpec:
    """One addressable resource projected from an OpenAPI 3.x path item."""

    table_name: str
    path_template: str
    key_param: str
    key_col: str
    columns: tuple[ColumnSpec, ...]
    writable: bool
    write_method: str | None = None
    seed_rows: tuple[dict[str, int | float | str], ...] = ()

    def to_table_spec(self) -> TableSpec:
        return TableSpec(
            name=self.table_name,
            key_col=self.key_col,
            columns=self.columns,
            row_keys=tuple(str(r[self.key_col]) for r in self.seed_rows),
            writable=self.writable,
        )

    def render_path(self, key_val: str) -> str:
        """Render the spec-declared path template safely (blocks traversal/SSRF)."""
        val = str(key_val).strip()
        if not val or ".." in val or not _SAFE_KEY_RE.fullmatch(val):
            raise ExecutionError(
                f"invalid OpenAPI path key value {key_val!r} for {self.table_name}",
                code="INVALID_KEY_VALUE",
            )
        encoded = urllib.parse.quote(val, safe="")
        return self.path_template.replace(f"{{{self.key_param}}}", encoded)


@dataclass(frozen=True, slots=True)
class OpenApiCatalog:
    """Projected Graph-1 catalog from an OpenAPI 3.x specification."""

    schema_id: str
    spec_sha256: str
    base_url: str
    resources: Mapping[str, OpenApiResourceSpec]
    tables: tuple[TableSpec, ...]
    fk_edges: tuple[tuple[str, str, str], ...]
    writable_tables: tuple[str, ...]
    endpoint_count: int

    def schema_spec(
        self, selected_tables: Sequence[TableSpec] | None = None
    ) -> SchemaSpec:
        tbls = tuple(selected_tables) if selected_tables is not None else self.tables
        return SchemaSpec(schema_id=self.schema_id, tables=tbls)

    def seed_rows_map(self) -> dict[str, tuple[dict[str, int | float | str], ...]]:
        return {
            name: res.seed_rows for name, res in self.resources.items() if res.seed_rows
        }


def openapi_to_schema_and_edges(
    spec: Mapping[str, Any],
    *,
    spec_sha256: str = "",
    schema_id: str = "openapi_catalog",
) -> OpenApiCatalog:
    """Project an OpenAPI 3.x mapping into ``TableSpec``s, ``fk_edges``, and write permissions."""
    version = str(spec.get("openapi") or "").strip()
    if not version.startswith("3."):
        raise ValueError(
            f"unsupported OpenAPI version {version!r}; expected OpenAPI 3.0 or 3.1"
        )
    paths = spec.get("paths")
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("OpenAPI spec must declare a non-empty 'paths' mapping")

    base_url = ""
    servers = spec.get("servers")
    if isinstance(servers, Sequence) and servers and isinstance(servers[0], Mapping):
        raw_url = str(servers[0].get("url") or "").strip()
        if raw_url:
            base_url = validate_http_base_url(raw_url)

    effective_sha = spec_sha256 or canonical_digest(dict(spec))
    resources: dict[str, OpenApiResourceSpec] = {}
    raw_fk_links: list[tuple[str, str, str]] = []
    endpoint_count = 0

    for raw_path, raw_item in paths.items():
        if not isinstance(raw_item, Mapping):
            continue
        path_str = str(raw_path).strip()
        if not path_str.startswith("/"):
            raise ValueError(f"OpenAPI path must start with '/': {path_str!r}")
        ops_present = [
            m
            for m in ("get", "patch", "put", "post", "delete", "head", "options")
            if isinstance(raw_item.get(m), Mapping)
        ]
        endpoint_count += len(ops_present)

        params = _PATH_PARAM_RE.findall(path_str)
        if len(params) != 1 or not isinstance(raw_item.get("get"), Mapping):
            continue

        key_param = params[0]
        key_col = _normalize_ident(key_param, "key_col")
        if raw_item.get("x-klab-table"):
            table_name = _normalize_ident(str(raw_item["x-klab-table"]), "table name")
        else:
            static_segs = [
                seg
                for seg in path_str.split("/")
                if seg and not _PATH_PARAM_RE.fullmatch(seg)
            ]
            if not static_segs:
                raise ValueError(
                    f"cannot derive resource table name from path {path_str!r}"
                )
            table_name = _normalize_ident(static_segs[-1], "table name")

        if table_name in resources:
            raise ValueError(
                f"duplicate OpenAPI resource table name {table_name!r} for path {path_str!r}"
            )

        write_method: str | None = None
        for m in _MUTATING_METHODS:
            if isinstance(raw_item.get(m), Mapping):
                write_method = m.upper()
                break
        writable = write_method is not None

        resp_schema = _extract_response_schema(raw_item["get"], spec)
        raw_props = resp_schema.get("properties")
        props = raw_props if isinstance(raw_props, Mapping) else {}

        cols: list[ColumnSpec] = []
        seen_cols: set[str] = set()
        for prop_name, raw_prop in props.items():
            prop = _resolve_schema_node(raw_prop, spec)
            c_name = _normalize_ident(str(prop_name), "column name")
            if c_name in seen_cols:
                continue
            seen_cols.add(c_name)
            c_type = _openapi_type_to_col_type(prop)
            raw_unit = str(prop.get("x-klab-unit") or prop.get("x-unit") or "").strip()
            if (
                raw_unit
                and not is_known_unit(raw_unit)
                and normalize_dimension_token(raw_unit) is None
            ):
                raise ValueError(
                    f"unknown unit {raw_unit!r} on OpenAPI resource {table_name}.{c_name}"
                )
            cols.append(ColumnSpec(c_name, c_type, unit=raw_unit))

            fk_meta = prop.get("x-klab-fk")
            if isinstance(fk_meta, Mapping) and fk_meta.get("table"):
                dst_tbl = _normalize_ident(str(fk_meta["table"]), "fk table")
                rel = str(fk_meta.get("rel") or f"{c_name}->{dst_tbl}")
                raw_fk_links.append((table_name, dst_tbl, rel))
            elif isinstance(fk_meta, str) and fk_meta.strip():
                dst_tbl = _normalize_ident(fk_meta.split(".", 1)[0], "fk table")
                raw_fk_links.append(
                    (table_name, dst_tbl, f"{c_name}->{fk_meta.strip()}")
                )

        if key_col not in seen_cols:
            cols.insert(0, ColumnSpec(key_col, "TEXT"))
        else:
            cols.sort(key=lambda c: 0 if c.name == key_col else 1)

        # Path-level x-klab-fk declarations (optional list of {table, rel})
        for fk_entry in raw_item.get("x-klab-fk") or ():
            if isinstance(fk_entry, Mapping) and fk_entry.get("table"):
                dst_tbl = _normalize_ident(str(fk_entry["table"]), "fk table")
                rel = str(fk_entry.get("rel") or f"{table_name}->{dst_tbl}")
                raw_fk_links.append((table_name, dst_tbl, rel))

        seed_rows: list[dict[str, int | float | str]] = []
        col_names = {c.name for c in cols}
        for row_raw in raw_item.get("x-klab-seed-rows") or ():
            if not isinstance(row_raw, Mapping):
                raise TypeError(
                    f"x-klab-seed-rows entry on {table_name!r} must be a mapping"
                )
            missing = col_names - set(row_raw.keys())
            if missing:
                raise ValueError(
                    f"x-klab-seed-rows on {table_name!r} missing columns {sorted(missing)}"
                )
            seed_rows.append({c.name: row_raw[c.name] for c in cols})

        resources[table_name] = OpenApiResourceSpec(
            table_name=table_name,
            path_template=path_str,
            key_param=key_param,
            key_col=key_col,
            columns=tuple(cols),
            writable=writable,
            write_method=write_method,
            seed_rows=tuple(seed_rows),
        )

    if not resources:
        raise ValueError(
            "OpenAPI spec declared zero addressable GET /.../{id} resources"
        )

    valid_edges: list[tuple[str, str, str]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for src, dst, rel in raw_fk_links:
        if src in resources and dst in resources and src != dst:
            edge = (src, dst, rel)
            if edge not in seen_edges:
                seen_edges.add(edge)
                valid_edges.append(edge)

    tables = tuple(res.to_table_spec() for res in resources.values())
    writable_tables = tuple(
        res.table_name for res in resources.values() if res.writable
    )
    return OpenApiCatalog(
        schema_id=_require_sql_ident(schema_id, "schema_id"),
        spec_sha256=effective_sha,
        base_url=base_url,
        resources=resources,
        tables=tables,
        fk_edges=tuple(valid_edges),
        writable_tables=writable_tables,
        endpoint_count=endpoint_count,
    )


def openapi_world_identity(*, base_url: str, env_tag: str, spec_sha256: str) -> str:
    """Compute a durable target identity binding ``(base_url, env_tag, spec_sha256)``."""
    return canonical_digest(
        {
            "kind": "openapi_http_v1",
            "base_url": validate_http_base_url(base_url),
            "env_tag": str(env_tag).strip() or "default",
            "spec_sha256": str(spec_sha256),
        }
    )


class OpenApiWorld:
    """Spec-bound HTTP world adapter plugging directly into ``StepFabricRunner``.

    Enforces strict spec containment (zero arbitrary URLs/SSRF), durable
    ``world_identity`` (``base_url`` + ``env_tag`` + ``spec_sha256``),
    ``READ_ONLY_TABLE`` on ``GET``-only endpoints, and ``ETag`` / ``If-Match``
    ``412`` -> ``STALE_PLAN`` optimistic concurrency on approved mutations.
    """

    def __init__(
        self,
        catalog: OpenApiCatalog,
        *,
        base_url: str | None = None,
        env_tag: str = "default",
        selected_tables: Sequence[TableSpec] | None = None,
        world_seed: int = 42,
        timeout_s: float = 5.0,
    ) -> None:
        resolved_base = base_url if base_url is not None else catalog.base_url
        self.base_url = validate_http_base_url(resolved_base)
        self.env_tag = str(env_tag).strip() or "default"
        self.catalog = catalog
        self.schema = catalog.schema_spec(selected_tables)
        self.seed = int(world_seed)
        self.timeout_s = float(timeout_s)
        allowed_names = {t.name for t in self.schema.tables}
        self.writable_tables: frozenset[str] = frozenset(
            name for name in catalog.writable_tables if name in allowed_names
        )
        self.world_identity: str = openapi_world_identity(
            base_url=self.base_url,
            env_tag=self.env_tag,
            spec_sha256=catalog.spec_sha256,
        )
        self._last_etags: dict[tuple[str, str], str] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def close(self) -> None:
        return None

    def seed_etag(self, table: str, key_val: str, etag: str) -> None:
        """Restore a planned resource ETag for cross-process ``apply_plan`` verification."""
        self._last_etags[(table, str(key_val))] = str(etag)

    def last_etag(self, table: str, key_val: str) -> str | None:
        return self._last_etags.get((table, str(key_val)))

    def _resource(self, table: str) -> OpenApiResourceSpec:
        if table not in self.schema.table_map() or table not in self.catalog.resources:
            raise ExecutionError(
                f"unknown OpenAPI resource {table!r}", code="UNKNOWN_TABLE"
            )
        return self.catalog.resources[table]

    def _request_json(
        self,
        method: str,
        url: str,
        *,
        body: Mapping[str, Any] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> tuple[int, dict[str, Any], str | None]:
        req_headers = {"Accept": "application/json"}
        data: bytes | None = None
        if body is not None:
            data = json.dumps(body).encode("utf-8")
            req_headers["Content-Type"] = "application/json"
        if headers:
            req_headers.update(headers)
        req = urllib.request.Request(url, data=data, headers=req_headers, method=method)
        try:
            with _NO_REDIRECT_OPENER.open(req, timeout=self.timeout_s) as resp:
                status = int(resp.status)
                if 300 <= status < 400:
                    raise ExecutionError(
                        f"HTTP redirect blocked ({status}) on {method} {url}",
                        code="HTTP_REDIRECT_BLOCKED",
                    )
                etag = resp.headers.get("ETag")
                raw = resp.read().decode("utf-8")
                payload = json.loads(raw) if raw.strip() else {}
                if not isinstance(payload, Mapping):
                    raise ExecutionError(
                        f"expected JSON object from {method} {url}",
                        code="INVALID_HTTP_PAYLOAD",
                    )
                return status, dict(payload), etag
        except urllib.error.HTTPError as err:
            code_num = int(err.code)
            if 300 <= code_num < 400:
                raise ExecutionError(
                    f"HTTP redirect blocked ({code_num}) on {method} {url}",
                    code="HTTP_REDIRECT_BLOCKED",
                ) from None
            if code_num == 404:
                raise ExecutionError(
                    f"OpenAPI resource not found ({method} {url})",
                    code="MISSING_ROW",
                ) from None
            if code_num == 405:
                raise ExecutionError(
                    f"OpenAPI resource is read-only ({method} {url})",
                    code="READ_ONLY_TABLE",
                ) from None
            if code_num == 412:
                raise ExecutionError(
                    f"OpenAPI ETag precondition failed (412) on {method} {url}",
                    code="STALE_PLAN",
                ) from None
            raise ExecutionError(
                f"OpenAPI HTTP error {code_num} on {method} {url}",
                code=f"HTTP_{code_num}",
            ) from None
        except urllib.error.URLError as err:
            raise ExecutionError(
                f"OpenAPI transport error on {method} {url}: {err.reason}",
                code="HTTP_TRANSPORT_ERROR",
            ) from None

    @staticmethod
    def _coerce_value(col: ColumnSpec, raw: Any) -> int | float | str:
        if col.col_type == "INTEGER":
            return int(raw)
        if col.col_type == "REAL":
            return float(raw)
        return str(raw)

    def lookup_fields(
        self,
        *,
        table: str,
        key_col: str,
        key_val: float | str,
        fields: tuple[str, ...],
    ) -> dict[str, int | float | str]:
        res = self._resource(table)
        col_map = {c.name: c for c in res.columns}
        if key_col != res.key_col:
            raise ExecutionError(
                f"OpenAPI key_col {key_col!r} does not match path param {res.key_col!r} on {table!r}",
                code="UNKNOWN_COLUMN",
            )
        for f in fields:
            if f not in col_map:
                raise ExecutionError(
                    f"unknown column {f!r} on OpenAPI resource {table!r}",
                    code="UNKNOWN_COLUMN",
                )
        url = f"{self.base_url}{res.render_path(str(key_val))}"
        _, payload, etag = self._request_json("GET", url)
        if etag:
            self._last_etags[(table, str(key_val))] = etag
        out: dict[str, int | float | str] = {}
        for f in fields:
            if f not in payload:
                raise ExecutionError(
                    f"OpenAPI response for {table}/{key_val} missing field {f!r}",
                    code="MISSING_FIELD",
                )
            out[f] = self._coerce_value(col_map[f], payload[f])
        return out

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
        res = self._resource(table)
        if (
            not res.writable
            or res.write_method is None
            or table not in self.writable_tables
        ):
            raise ExecutionError(
                f"OpenAPI resource {table!r} is read-only",
                code="READ_ONLY_TABLE",
            )
        col_map = {c.name: c for c in res.columns}
        if key_col != res.key_col:
            raise ExecutionError(
                f"update key_col {key_col!r} must match {res.key_col!r} on {table!r}",
                code="INVALID_WRITE_KEY_COLUMN",
            )
        if field not in col_map:
            raise ExecutionError(
                f"unknown column {field!r} on OpenAPI resource {table!r}",
                code="UNKNOWN_COLUMN",
            )
        if field == res.key_col:
            raise ExecutionError(
                f"cannot mutate key column {field!r} on {table!r}",
                code="IMMUTABLE_KEY_COLUMN",
            )

        url = f"{self.base_url}{res.render_path(str(key_val))}"
        planned_etag = self._last_etags.get((table, str(key_val)))
        if planned_etag is None:
            # Verify optimistic before-value via GET when no prior ETag was cached
            _, current_payload, fetched_etag = self._request_json("GET", url)
            if field not in current_payload:
                raise ExecutionError(
                    f"OpenAPI response for {table}/{key_val} missing field {field!r}",
                    code="MISSING_FIELD",
                )
            current_val = self._coerce_value(col_map[field], current_payload[field])
            if canonical_scalar_key(
                current_val, preserve_int_float_type=False
            ) != canonical_scalar_key(expected_before, preserve_int_float_type=False):
                raise ExecutionError(
                    f"stale plan on {table}.{key_val}.{field}: expected {expected_before!r}, found {current_val!r}",
                    code="STALE_PLAN",
                )
            planned_etag = fetched_etag

        headers = {"If-Match": planned_etag} if planned_etag else {}
        _, updated_payload, new_etag = self._request_json(
            res.write_method,
            url,
            body={field: new_value},
            headers=headers,
        )
        if new_etag:
            self._last_etags[(table, str(key_val))] = new_etag
        return {
            c.name: self._coerce_value(c, updated_payload[c.name])
            for c in res.columns
            if c.name in updated_payload
        }


OpenApiHttpAdapter = OpenApiWorld


class OpenApiMockServer:
    """Deterministic local loopback HTTP server (127.0.0.1) backed by an ``OpenApiCatalog``.

    Enforces real HTTP ``GET`` / ``PATCH`` / ``PUT``, ``405`` on ``GET``-only
    resources, and strong ``ETag`` / ``If-Match`` ``412 Precondition Failed``
    optimistic concurrency for offline CI and live Glass-Box demos.
    """

    def __init__(
        self,
        catalog: OpenApiCatalog,
        *,
        seed_rows: Mapping[str, Sequence[Mapping[str, Any]]] | None = None,
        host: str = "127.0.0.1",
        port: int = 0,
    ) -> None:
        if host not in ("127.0.0.1", "localhost"):
            raise ValueError(
                f"OpenApiMockServer only binds loopback (127.0.0.1/localhost), got {host!r}"
            )
        self.catalog = catalog
        self._lock = threading.RLock()
        self.request_log: list[dict[str, Any]] = []
        self._store: dict[str, dict[str, dict[str, int | float | str]]] = {}
        # O(1) route index for standard single-segment path params:
        # (segment_count, param_idx) -> {static_segments_tuple: OpenApiResourceSpec}
        self._indexed_routes: dict[
            tuple[int, int], dict[tuple[str, ...], OpenApiResourceSpec]
        ] = {}
        self._fallback_route_patterns: list[
            tuple[re.Pattern[str], OpenApiResourceSpec]
        ] = []

        merged_seeds: dict[str, Sequence[Mapping[str, Any]]] = dict(
            catalog.seed_rows_map()
        )
        if seed_rows:
            merged_seeds.update(seed_rows)

        for name, res in catalog.resources.items():
            table_rows: dict[str, dict[str, int | float | str]] = {}
            for row in merged_seeds.get(name, ()):
                kval = str(row[res.key_col])
                table_rows[kval] = {c.name: row[c.name] for c in res.columns}
            self._store[name] = table_rows
            placeholder = f"{{{res.key_param}}}"
            segs = res.path_template.strip("/").split("/")
            if placeholder in segs:
                param_idx = segs.index(placeholder)
                static_key = tuple(s for i, s in enumerate(segs) if i != param_idx)
                self._indexed_routes.setdefault((len(segs), param_idx), {})[
                    static_key
                ] = res
            else:
                escaped = re.escape(res.path_template).replace(
                    re.escape(placeholder), r"(?P<key>[^/]+)"
                )
                self._fallback_route_patterns.append((re.compile(f"^{escaped}$"), res))

        mock = self

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return None

            def _send(
                self,
                status: int,
                payload: Mapping[str, Any],
                *,
                etag: str | None = None,
            ) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                if etag is not None:
                    self.send_header("ETag", etag)
                self.end_headers()
                self.wfile.write(body)

            def _match(self) -> tuple[OpenApiResourceSpec, str] | None:
                path = urllib.parse.urlparse(self.path).path
                req_segs = path.strip("/").split("/")
                seg_count = len(req_segs)
                for (r_len, param_idx), bucket in mock._indexed_routes.items():
                    if r_len != seg_count:
                        continue
                    static_key = tuple(
                        s for i, s in enumerate(req_segs) if i != param_idx
                    )
                    res = bucket.get(static_key)
                    if res is not None:
                        return res, urllib.parse.unquote(req_segs[param_idx])
                for pat, res in mock._fallback_route_patterns:
                    m = pat.fullmatch(path)
                    if m is not None:
                        return res, urllib.parse.unquote(m.group("key"))
                return None

            def do_GET(self) -> None:
                with mock._lock:
                    mock.request_log.append({"method": "GET", "path": self.path})
                    matched = self._match()
                    if matched is None:
                        self._send(HTTPStatus.NOT_FOUND, {"error": "undeclared_path"})
                        return
                    res, key_val = matched
                    row = mock._store.get(res.table_name, {}).get(key_val)
                    if row is None:
                        self._send(HTTPStatus.NOT_FOUND, {"error": "missing_row"})
                        return
                    etag = mock._etag_for(row)
                    self._send(HTTPStatus.OK, row, etag=etag)

            def _handle_mutate(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or "0")
                raw_body = self.rfile.read(length) if length > 0 else b"{}"
                with mock._lock:
                    mock.request_log.append(
                        {
                            "method": method,
                            "path": self.path,
                            "if_match": self.headers.get("If-Match"),
                        }
                    )
                    matched = self._match()
                    if matched is None:
                        self._send(HTTPStatus.NOT_FOUND, {"error": "undeclared_path"})
                        return
                    res, key_val = matched
                    if not res.writable:
                        self._send(
                            HTTPStatus.METHOD_NOT_ALLOWED,
                            {"error": "read_only_resource"},
                        )
                        return
                    row = mock._store.get(res.table_name, {}).get(key_val)
                    if row is None:
                        self._send(HTTPStatus.NOT_FOUND, {"error": "missing_row"})
                        return
                    cur_etag = mock._etag_for(row)
                    if_match = self.headers.get("If-Match")
                    if if_match is not None and if_match.strip() != cur_etag:
                        self._send(
                            HTTPStatus.PRECONDITION_FAILED,
                            {"error": "etag_mismatch", "current_etag": cur_etag},
                            etag=cur_etag,
                        )
                        return
                    try:
                        patch_obj = json.loads(raw_body.decode("utf-8"))
                    except json.JSONDecodeError:
                        self._send(HTTPStatus.BAD_REQUEST, {"error": "invalid_json"})
                        return
                    if not isinstance(patch_obj, Mapping):
                        self._send(HTTPStatus.BAD_REQUEST, {"error": "expected_object"})
                        return
                    col_map = {c.name: c for c in res.columns}
                    for k, v in patch_obj.items():
                        if k == res.key_col or k not in col_map:
                            self._send(
                                HTTPStatus.BAD_REQUEST,
                                {"error": f"invalid_field:{k}"},
                            )
                            return
                        row[k] = OpenApiWorld._coerce_value(col_map[k], v)
                    new_etag = mock._etag_for(row)
                    self._send(HTTPStatus.OK, row, etag=new_etag)

            def do_PATCH(self) -> None:
                self._handle_mutate("PATCH")

            def do_PUT(self) -> None:
                self._handle_mutate("PUT")

            def do_POST(self) -> None:
                self._handle_mutate("POST")

        self._httpd = ThreadingHTTPServer((host, port), _Handler)
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()

    @staticmethod
    def _etag_for(row: Mapping[str, Any]) -> str:
        canonical_row = {k: canonical_scalar_key(v) for k, v in sorted(row.items())}
        return f'"{canonical_digest(canonical_row)[:16]}"'

    @property
    def base_url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def mutate_row(self, table: str, key_val: str, updates: Mapping[str, Any]) -> str:
        """Simulate an external concurrent write on the server (bumping its ETag)."""
        with self._lock:
            row = self._store[table][str(key_val)]
            for k, v in updates.items():
                row[k] = v
            return self._etag_for(row)

    def get_row(self, table: str, key_val: str) -> dict[str, int | float | str]:
        with self._lock:
            return dict(self._store[table][str(key_val)])

    def close(self) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=2.0)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


__all__ = [
    "OpenApiCatalog",
    "OpenApiHttpAdapter",
    "OpenApiMockServer",
    "OpenApiResourceSpec",
    "OpenApiWorld",
    "load_openapi_spec",
    "openapi_to_schema_and_edges",
    "openapi_world_identity",
    "validate_http_base_url",
]
