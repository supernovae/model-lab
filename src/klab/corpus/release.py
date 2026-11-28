"""Immutable publication, verification and read-only corpus inspection."""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
from array import array
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import pairwise, zip_longest
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from klab.canonical import canonical_digest, canonical_json
from klab.corpus import hash_checkpoints
from klab.corpus.bounded_metadata import metadata_operation, read_metadata
from klab.corpus.build_stages import StageStore, run_stage
from klab.corpus.document_coverage import document_coverage
from klab.corpus.jsonl_records import iter_rows
from klab.corpus.measurement_inputs import MeasurementTokenizer
from klab.corpus.normalized_documents import (
    DOCUMENT_REFERENCES,
    DOCUMENTS,
    DocumentText,
    document_chunks,
    document_range,
    overlay_dependencies,
    overlay_inventory,
)
from klab.corpus.normalized_spans import (
    NORMALIZED_SPANS,
    SPAN_MEMBER,
    has_span_projection,
    span_dependencies,
    span_partitions,
    verify_span_projection,
)
from klab.corpus.project import NormalizerOptions
from klab.corpus.quota import require_estimated_supply
from klab.corpus.release_index_cache import run_index
from klab.corpus.release_members import (
    DOCUMENT_MEMBERS,
    LM_VIEW_MEMBERS,
    SHARED_DOCUMENT,
    SHARED_LM_VIEW,
    SHARED_STAGE,
    ReleasePlacement,
    SharedPublication,
    normalized_retention_lease,
    publish_shared_members,
    release_retention_lease,
    shared_member_path,
    shared_members,
)
from klab.corpus.release_receipt import lookup as lookup_receipt
from klab.corpus.release_receipt import receipt_first, verifier_digest
from klab.corpus.release_receipt import record as record_receipt
from klab.corpus.release_verify import (
    INVENTORY_RECEIPT_MIN_BYTES,
    current_settings,
    hash_inventory,
    inventory_hash_generation,
    line_boundaries,
    open_progress,
    range_records,
    scratch_root,
    verification_settings,
    worker_count,
)
from klab.corpus.shards import (
    ShardPlan,
    chunk_ranges,
    range_file_identity,
    run_sharded_files,
    run_tasks,
)
from klab.corpus.split_assignments import document_assignments
from klab.corpus.view_checkpoints import ViewCheckpoints
from klab.experiments.artifacts import snapshot_dependencies
from klab.host_capacity import sha_work_plan
from klab.safe_io import symlinked
from klab.training.manifest import sha256_file

if TYPE_CHECKING:
    from klab.corpus.progress import BuildProgress
    from klab.verification_proofs import (
        ArtifactFingerprint,
        ProofStore,
        VerificationMode,
    )


@dataclass(frozen=True)
class _VerifiedRelease:
    """A release verified in this operation and the stat fingerprint it was verified at."""

    manifest: dict[str, Any]
    fingerprint: str


_verified_releases: ContextVar[dict[Path, _VerifiedRelease] | None] = ContextVar(
    "verified_releases", default=None
)


@contextmanager
def _verification_operation():
    """Share full authentication, snapshots included, with nested consumers, never across operations."""
    if _verified_releases.get() is not None:
        yield
        return
    from klab.corpus.release_receipt import fingerprint

    verified: dict[Path, _VerifiedRelease] = {}
    token, snapshots = _verified_releases.set(verified), _snapshot_receipts.set({})
    try:
        yield
        for path, proof in verified.items():
            if fingerprint(path) != proof.fingerprint:
                raise ValueError("release changed during verification operation")
    finally:
        _snapshot_receipts.reset(snapshots)
        _verified_releases.reset(token)


_snapshot_receipts: ContextVar[dict[tuple[Path, bool], dict[str, Any]] | None] = (
    ContextVar("release_snapshot_receipts", default=None)
)


def _verified_snapshot(
    path: Path,
    *,
    proof_store: ProofStore | None,
    verification_mode: VerificationMode,
    include_retrieval: bool,
) -> dict[str, Any]:
    from klab.corpus.acquisition import verify_snapshot

    memo = _snapshot_receipts.get()
    key = path, include_retrieval
    if memo is not None and key in memo:
        return memo[key]
    manifest = verify_snapshot(
        path, proof_store=proof_store, verification_mode=verification_mode
    )
    # Release replay needs the declaration and file inventory. Drop acquisition
    # details such as selected-row evidence before verifying the next source.
    receipt = {
        name: manifest[name]
        for name in ("snapshot_sha256", "declaration", "declaration_sha256", "files")
    }
    if include_retrieval:
        receipt["retrieval"] = manifest["retrieval"]
    if memo is not None:
        memo[key] = receipt
    return receipt


def _load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _safe(root: Path, relative: str) -> Path:
    path = Path(relative)
    if path.is_absolute() or ".." in path.parts or str(path) in {"", "."}:
        raise ValueError("unsafe release artifact path")
    target = root / path
    if target.is_symlink() or not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("release artifact escapes directory")
    return target


def _files(
    root: Path,
    inventory: dict[str, Any],
    progress: BuildProgress | None = None,
    *,
    stage_outputs: frozenset[str] = frozenset(),
    checked_shared: dict[Path, list[int]] | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
) -> None:
    if not isinstance(inventory, dict):
        raise TypeError("missing artifact inventory")
    actual = {
        str(path.relative_to(root))
        for path in root.rglob("*")
        if path.is_file() or path.is_symlink()
    }
    shared = shared_members(root, inventory)
    parts = span_partitions(root, inventory)
    if any(
        inventory[name]["storage"] == SHARED_STAGE and name not in stage_outputs
        for name in shared
    ):
        raise ValueError("shared member is not a declared stage output")
    external = set(shared)
    if parts:
        external.add(SPAN_MEMBER)
    if actual != inventory.keys() - external:
        raise ValueError("release artifact inventory mismatch")
    eligible = {
        name: entry for name, entry in inventory.items() if name not in stage_outputs
    }
    reused = {
        name
        for name, path in shared.items()
        if checked_shared
        and path in checked_shared
        and name in eligible
        and range_file_identity(path) == checked_shared[path]
    }
    if (
        parts
        and checked_shared
        and all(
            path in checked_shared and range_file_identity(path) == checked_shared[path]
            for path in span_dependencies(parts)
        )
    ):
        reused.add(SPAN_MEMBER)
    verified_separately = reused | ({SPAN_MEMBER} if parts else set())
    to_hash = (
        {
            name: entry
            for name, entry in eligible.items()
            if name not in verified_separately
        }
        if verified_separately
        else eligible
    )
    normalized_documents = overlay_inventory(root, inventory)
    if progress is not None:
        progress.start_phase(
            "hash_files",
            expected_input_bytes=sum(entry["size"] for entry in eligible.values())
            + sum(entry["size"] for entry in normalized_documents.values()),
        )
        if reused:
            progress.update(
                input_bytes_reused=sum(eligible[name]["size"] for name in reused)
            )
    hash_inventory(
        root,
        to_hash,
        lambda base, name: shared[name] if name in shared else _safe(base, name),
        progress,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    if parts and SPAN_MEMBER not in reused:
        verify_span_projection(
            parts,
            inventory[SPAN_MEMBER],
            on_read=(lambda size: progress.update(input_bytes=size))
            if progress is not None
            else None,
        )
    if normalized_documents:
        members = {
            "/".join(path.parts[-3:]): (path, entry)
            for path, entry in normalized_documents.items()
        }
        pending = {
            name: entry
            for name, (path, entry) in members.items()
            if not (
                checked_shared
                and path in checked_shared
                and range_file_identity(path) == checked_shared[path]
            )
        }
        hash_inventory(
            root,
            pending,
            lambda _, name: members[name][0],
            progress,
            proof_store=proof_store,
            verification_mode=verification_mode,
        )


def _verify_rights_files(
    root: Path,
    sources: dict[str, dict[str, Any]],
    snapshots: dict[str, dict[str, Any]],
) -> dict[tuple[str, str], dict[str, Any]]:
    """Bind prospective file decisions to the pinned bytes and metadata."""
    from klab.corpus.rights import (
        RightsPolicy,
        reported_spdx_expression,
        resolve_file_rights,
        verify_record_admission,
    )

    report = _load(root / "license-report.json")
    if report.get("schema_version") != 1 or report.get("sources") != list(
        sources.values()
    ):
        raise ValueError("prospective rights report/source mismatch")
    rows = report["files"]
    indexed = {(row["source_id"], row["path"]): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate rights file entry")
    expected = {
        (source_id, item["path"])
        for source_id, snapshot in snapshots.items()
        for item in snapshot["files"]
    }
    if set(indexed) != expected:
        raise ValueError("rights file inventory differs from pinned snapshots")
    identity = _load(
        root / ("build.json" if (root / "build.json").exists() else "manifest.json")
    ).get("identity")
    if identity is None:
        identity = _load(root / "manifest.json")["build_identity"]
    admission_reference = identity["release"].get("record_admission")
    admission: dict[tuple[str, str], dict[str, Any]] = {}
    if admission_reference is not None:
        admission_path = root / "record-admission.json"
        if (
            admission_path.is_symlink()
            or sha256_file(admission_path) != admission_reference["sha256"].lower()
        ):
            raise ValueError("record admission reference differs from frozen bytes")
        admission = verify_record_admission(
            read_metadata(admission_path),
            {source_id: identity["sources"][source_id] for source_id in sources},
            snapshots,
            root.parent.parent / "snapshots",
        )
    elif (root / "record-admission.json").exists():
        raise ValueError("undeclared record admission artifact")
    for source_id, snapshot in snapshots.items():
        source = sources[source_id]
        policy = RightsPolicy.model_validate(source["rights_policy"])
        nested_path = policy.nested_metadata_path
        folder = (
            root.parent.parent
            / "snapshots"
            / source_id
            / source["snapshot_sha256"]
            / "files"
        )
        metadata = (
            {nested_path: _load(_safe(folder, nested_path))} if nested_path else {}
        )
        for file in snapshot["files"]:
            path = file["path"]
            recorded = indexed[source_id, path]
            if any(
                recorded.get(key) != value
                for key, value in (
                    ("sha256", file["sha256"]),
                    ("size", file["size"]),
                    ("canonical_uri", source["canonical_uri"]),
                    ("revision", source["revision"]),
                )
            ):
                raise ValueError("rights source file attribution mismatch")
            if path == nested_path:
                if recorded["role"] != "license_metadata" or "rights" in recorded:
                    raise ValueError("invalid rights metadata role")
                continue
            if recorded["role"] not in {"document", "transform_input"}:
                raise ValueError("unexpected rights file role")
            # The resolver examines only the first 30 lines (and no lines for
            # dataset shards). Never materialize a whole source shard here.
            with _safe(folder, path).open("rb") as stream:
                raw = (
                    b""
                    if path.endswith((".jsonl", ".json", ".parquet"))
                    else b"".join(stream.readline() for _ in range(30))
                )
            admitted = admission.get((source_id, path))
            resolved = (
                admitted["rights"]
                if admitted is not None
                else resolve_file_rights(
                    policy,
                    path,
                    raw,
                    nested_metadata=metadata,
                    prospective_private_research=source.get(
                        "explicit_training_restriction"
                    )
                    == "none_found",
                )
            )
            if recorded["rights"] != resolved.model_dump(mode="json") or (
                recorded.get("license_url") != source["license_url"]
            ):
                raise ValueError("rights decision differs from pinned file evidence")
            if admitted is not None:
                if "admission_policy_spdx_expression" not in recorded or any(
                    recorded.get(key) != value
                    for key, value in (
                        ("admission_policy_id", admitted["policy_id"]),
                        ("admission_policy_sha256", admitted["policy_sha256"]),
                        ("admission_license_label", admitted["license_label"]),
                        (
                            "admission_policy_spdx_expression",
                            admitted["policy_spdx_expression"],
                        ),
                    )
                ):
                    raise ValueError("file admission policy attribution mismatch")
                if "decisions" in admitted:
                    recorded["_admission_decisions"] = admitted["decisions"]
                else:
                    recorded["_admission_file_decision"] = admitted["decision"]
            elif any(key.startswith("admission_") for key in recorded):
                raise ValueError("undeclared file admission policy")
    if admission:
        expected_spdx = Counter(
            reported_spdx_expression(
                row, sources[row["source_id"]]["rights_policy"]["spdx_expression"]
            )
            for row in rows
            if row["role"] == "document"
        )
        if report.get("spdx_expressions") != dict(expected_spdx):
            raise ValueError("admission SPDX summary differs from reviewed file policy")
    return indexed


def _release_normalizer(identity: dict[str, Any]) -> NormalizerOptions:
    return NormalizerOptions.model_validate(identity["release"]["normalizer"])


def _verify_structure_replay(
    doc: dict[str, Any], raw_text: str, *, options: NormalizerOptions
) -> None:
    """Recreate the declared cleaning from the authenticated source text."""
    if (doc.get("structure") or {}).get("normalizer") != options.identity:
        raise ValueError("structured document normalizer mismatch")
    original, replay = _replay_structure(raw_text, doc["source_id"], options)
    if (
        replay["text"] != doc["text"]
        or replay["structure"] != doc.get("structure")
        or (
            "#row=" in doc["source_location"]
            and hashlib.sha256(original.encode()).hexdigest()
            != doc["raw_content_sha256"]
        )
    ):
        raise ValueError("structured document replay mismatch")


def _replay_structure(raw_text: str, source_id: str, options: NormalizerOptions):
    from klab.corpus.document_normalization import normalize_text
    from klab.corpus.structure_cleaning import clean_structure

    original = normalize_text(raw_text)
    return original, clean_structure(original, source_id=source_id, options=options)


def _verify_cleaning_decision(doc: dict[str, Any], options: NormalizerOptions) -> None:
    excluded = (
        options.structure_cleaning
        and (doc.get("structure") or {}).get("decision") == "exclude_lm_metadata_only"
    )
    if (doc.get("drop_reason") == "metadata_only_front_matter") != excluded:
        raise ValueError("metadata-only cleaning decision mismatch")


def _verify_source_snapshots(
    root: Path,
    sources: dict[str, dict[str, Any]],
    identity: dict[str, Any],
    *,
    proof_store: ProofStore | None,
    verification_mode: VerificationMode,
) -> dict[str, dict[str, Any]]:
    """Bind each source row to the build identity, and the identity to its snapshot.

    Rights, licenses and restriction state are build inputs: the build identity
    records every source's full declaration, and a source row must be exactly
    the row derived from it. A snapshot records only the acquisition identity,
    which must match that declaration and the identity's lock.
    """
    from klab.corpus.acquisition import declaration_sha256
    from klab.corpus.build_outputs import source_row
    from klab.corpus.project import SourceDeclaration, acquisition_identity_payload

    declared = identity["sources"]
    if set(declared) != set(sources):
        raise ValueError("source inventory differs from build identity")
    snapshots: dict[str, dict[str, Any]] = {}
    for source in sources.values():
        declaration = declared[source["id"]]
        if source != source_row(declaration, source["snapshot_sha256"]):
            raise ValueError("source row differs from its build identity declaration")
        snapshot_id = source["snapshot_sha256"]
        if not snapshot_id:
            continue
        snapshot = _verified_snapshot(
            root.parent.parent / "snapshots" / source["id"] / snapshot_id,
            proof_store=proof_store,
            verification_mode=verification_mode,
            include_retrieval=identity["release"].get("record_admission") is not None,
        )
        snapshots[source["id"]] = snapshot
        declared_source = SourceDeclaration.model_validate(declaration)
        if (
            snapshot["declaration"] != acquisition_identity_payload(declared_source)
            or snapshot["declaration_sha256"] != declaration_sha256(declared_source)
            or identity["lock"][source["id"]]["declaration_sha256"]
            != snapshot["declaration_sha256"]
        ):
            raise ValueError("source acquisition differs from build identity")
    return snapshots


def streaming_verification(identity: dict[str, Any]) -> bool:
    """Whether the bounded-memory row validator applies (no reviewed admission)."""
    from klab.corpus.train_selection import minimum_train_bytes, train_row_selection

    release = identity["release"]
    transforms = identity["transforms"]
    row_selection = train_row_selection(transforms, identity.get("sources"))
    lm_only = (
        not release["chat"]["selected"]
        and all(spec["kind"] == "lm_text" for spec in transforms)
        and release.get("fraction") is None
    )
    if not lm_only and minimum_train_bytes(identity["transforms"]) is not None:
        raise ValueError(
            "minimum TRAIN text size requires ordinary disk LM verification"
        )
    if not lm_only and row_selection is not None:
        raise ValueError("TRAIN row selection requires native disk LM verification")
    return lm_only and release.get("record_admission") is None


# Lines per parallel LM-view task; both files of a view are cut at the same line.
VIEW_LINES = 50_000


def _readonly(database: str) -> sqlite3.Connection:
    return sqlite3.connect(Path(database).resolve().as_uri() + "?mode=ro", uri=True)


def _span_rows(
    files_database: str,
    spans: str,
    start: int,
    end: int,
    source_file: tuple[str, str] | None,
):
    with closing(_readonly(files_database)) as db:

        @lru_cache(maxsize=128)
        def file(source_id, raw_path):
            row = db.execute(
                "SELECT id,snapshot,raw_sha,normalizer FROM files "
                "WHERE source=? AND path=?",
                (source_id, raw_path),
            ).fetchone()
            if row is None:
                raise ValueError("document lacks pinned file rights")
            return row

        rows = []
        for span, _, _ in range_records(Path(spans), start, end):
            source = span["source_id"], span["raw_path"]
            if source_file is not None and source != source_file:
                raise ValueError("span is outside its normalized source partition")
            file_id, snapshot, raw_sha, normalizer = file(*source)
            if (span["snapshot_sha256"], span["raw_sha256"]) != (snapshot, raw_sha):
                raise ValueError("document snapshot span mismatch")
            if span.get("normalizer") != normalizer:
                raise ValueError("document snapshot identity mismatch")
            start_line, end_line, byte_start, byte_end = (
                span["line_start"],
                span["line_end"],
                span["byte_start"],
                span["byte_end"],
            )
            if any(type(value) is not int for value in (start_line, end_line)):
                raise ValueError("document raw line range mismatch")
            if any(
                value is not None and type(value) is not int
                for value in (byte_start, byte_end)
            ):
                raise ValueError("document raw byte range mismatch")
            rows.append(
                (
                    _compact_digest(span["record_id"]),
                    file_id,
                    start_line,
                    end_line,
                    byte_start,
                    byte_end,
                    _compact_digest(span["raw_content_sha256"]),
                    bytes.fromhex(canonical_digest(span.get("section_path"))),
                )
            )
    return rows, end - start


_REPLAY_DIGEST = re.compile("[0-9a-f]{64}")


def _compact_digest(value: str) -> bytes | str:
    # Encode canonical digests losslessly. Distinct text stays distinct until
    # source replay authenticates it.
    return bytes.fromhex(value) if _REPLAY_DIGEST.fullmatch(value) else value


def _declared_keys(
    doc: dict[str, Any], methods: tuple[str, ...]
) -> Iterator[tuple[int, bytes | str]]:
    """Yield the exact policy keys in disjoint namespaces."""
    from klab.corpus.duplicate_evidence import origin_keys

    for method in methods:
        match method:
            case "raw":
                yield 0, _compact_digest(doc["raw_content_sha256"])
            case "normalized":
                yield 1, _compact_digest(doc["content_sha256"])
            case "canonical_origin":
                yield from ((2, key) for key in origin_keys(doc))
            case _:
                raise ValueError(f"unknown duplicate key: {method}")


def _document_rows(
    span_database: str,
    files_database: str,
    documents: str,
    start: int,
    end: int,
    options: NormalizerOptions,
    keys: tuple[str, ...],
    include_text_bytes: bool = False,
    row_selection=None,
):
    with (
        closing(_readonly(span_database)) as db,
        closing(_readonly(files_database)) as files,
    ):

        @lru_cache(maxsize=128)
        def file(file_id):
            source, path, snapshot, raw_sha, normalizer, rights = files.execute(
                "SELECT source,path,snapshot,raw_sha,normalizer,rights FROM files WHERE id=?",
                (file_id,),
            ).fetchone()
            if rights is None:
                raise ValueError("document rights attribution mismatch")
            return source, path, snapshot, raw_sha, normalizer, json.loads(rights)

        rows, replay_rows, duplicate_keys = [], [], []
        for doc, _, _ in document_range(documents, start, end):
            encoded_text = doc["text"].encode("utf-8")
            content_digest = hashlib.sha256(encoded_text).digest()
            text_bytes = len(encoded_text)
            del encoded_text
            if doc["content_sha256"] != content_digest.hex():
                raise ValueError("document content digest mismatch")
            _verify_cleaning_decision(doc, options)
            span = db.execute(
                "SELECT file, line_start, line_end, byte_start, byte_end, raw_content_sha, "
                "section_sha FROM spans WHERE id=?",
                (_compact_digest(doc["document_id"]),),
            ).fetchone()
            if span is None:
                raise ValueError("document evidence span inventory mismatch")
            (
                file_id,
                start_line,
                end_line,
                byte_start,
                byte_end,
                raw_content,
                section,
            ) = span
            source, path, snapshot, raw_sha, normalizer, rights = file(file_id)
            if [
                doc["source_revision"],
                doc["source_family"],
                doc.get("rights"),
                doc.get("file_sha256"),
                doc["license"],
                doc["redistribution"],
            ] != rights:
                raise ValueError("document rights attribution mismatch")
            if source != doc["source_id"] or raw_content != _compact_digest(
                doc["raw_content_sha256"]
            ):
                raise ValueError("document snapshot span mismatch")
            location = doc["source_location"]
            if doc["document_id"] != canonical_digest(
                [snapshot, location, raw_sha, normalizer]
            ) or section != bytes.fromhex(canonical_digest(doc["section_path"])):
                raise ValueError("document snapshot identity mismatch")
            _verify_replay_location(
                location, path, start_line, end_line, byte_start, byte_end
            )
            structure = None
            if options.structure_cleaning and normalizer == options.identity:
                if (doc.get("structure") or {}).get("normalizer") != options.identity:
                    raise ValueError("structured document normalizer mismatch")
                structure = bytes.fromhex(canonical_digest(doc["structure"]))
            selection_reason = (
                row_selection.document_decision(doc)
                if row_selection is not None
                and doc["split"] == "train"
                and doc["drop_reason"] is None
                else None
            )
            rows.append(
                (
                    doc["document_id"],
                    doc["source_id"],
                    doc["split"],
                    doc["representative_id"],
                    doc["drop_reason"],
                    content_digest,
                    doc["source_family"],
                    doc["modality"],
                    json.dumps(doc["domains"]),
                    *((text_bytes,) if include_text_bytes else ()),
                    *((selection_reason,) if row_selection is not None else ()),
                )
            )
            replay_rows.append(
                (
                    file_id,
                    start_line,
                    bytes.fromhex(doc["document_id"]),
                    end_line,
                    byte_start,
                    byte_end,
                    raw_content,
                    content_digest
                    if byte_start is None or structure is not None
                    else None,
                    structure,
                    *((selection_reason,) if row_selection is not None else ()),
                )
            )
            representative = doc["representative_id"]
            compact = _compact_digest(representative)
            duplicate_keys.extend(
                (method, key, compact) for method, key in _declared_keys(doc, keys)
            )
        return rows, replay_rows, duplicate_keys, end - start


def _verify_replay_location(location, path, start, end, byte_start, byte_end):
    if "#lines=" in location:
        if start < 1 or end < start:
            raise ValueError("document raw line range mismatch")
        if byte_start is None or byte_end is None:
            raise ValueError("document raw byte range mismatch")
        if location != f"{path}#lines={start}-{end}":
            raise ValueError("document source location mismatch")
    elif "#row=" in location and Path(path).suffix == ".jsonl":
        if (
            start < 1
            or end != start
            or location != f"{path}#row={start}"
            or byte_start is not None
            or byte_end is not None
        ):
            raise ValueError("document raw row range mismatch")
    else:
        raise ValueError("unsupported document snapshot span")


def _raw_group(
    database: str,
    file_id: int,
    source_id: str,
    raw_name: str,
    raw_path: Path,
    raw_sha: str,
    text_field: str | None,
    options: NormalizerOptions,
    row_selection=None,
    code: bool = False,
    checkpoint: hash_checkpoints.SemanticCheckpoint | None = None,
    byte_generation: ArtifactFingerprint | None = None,
):
    """Replay one raw file using checked facts from the document index."""
    from klab.corpus.document_normalization import normalize_text
    from klab.corpus.jsonl_records import iter_jsonl_records, verified_line_replay

    with (
        closing(_readonly(database)) as db,
        verified_line_replay(
            raw_path,
            expected_sha256=raw_sha,
            checkpoint=checkpoint,
            byte_generation=byte_generation,
        ) as raw_stream,
    ):
        state = raw_stream.state
        count = state.get("rows", 0)
        current_line = origin_line = state.get("source_line", 0)
        current_offset = raw_stream.origin
        next_index_line = state.get("next_line", 1)
        next_checkpoint = raw_stream.origin + hash_checkpoints.CHECKPOINT_BYTES
        raw_rows = iter_jsonl_records(
            raw_stream, source=str(raw_path), line_offset=raw_stream.origin_line
        )
        selection_column = "selection_reason" if row_selection is not None else "NULL"
        rows = (
            db.execute(
                "SELECT line_start,line_end,byte_start,byte_end,raw_content_sha256,"
                f"content_sha256,structure_sha256,{selection_column} FROM replay "
                "WHERE file=? AND line_start>=? ORDER BY line_start,document",
                (file_id, next_index_line),
            )
            if next_index_line
            else ()
        )
        for (
            start,
            end,
            byte_start,
            byte_end,
            raw_digest,
            content_digest,
            structure,
            selection_reason,
        ) in rows:
            # A safe seam has consumed every earlier SQL record, and the next
            # source span starts beyond the line cursor. Later rewinds may keep
            # this origin because source starts are nondecreasing.
            if (
                checkpoint is not None
                and checkpoint.writable
                and raw_stream.position >= next_checkpoint
                and raw_stream.position == raw_stream.hashed_through
                and start > current_line
            ):
                raw_stream.save(start, count, current_line)
                next_checkpoint = (
                    raw_stream.position + hash_checkpoints.CHECKPOINT_BYTES
                )
            count += 1
            if start <= current_line:
                raw_stream.rewind()
                raw_rows = iter_jsonl_records(
                    raw_stream, source=str(raw_path), line_offset=raw_stream.origin_line
                )
                current_line, current_offset = origin_line, raw_stream.origin
            if byte_start is not None:
                while current_line < start - 1:
                    line = raw_stream.readline()
                    if not line:
                        raise ValueError("document raw line range mismatch")
                    current_line += 1
                    current_offset += len(line)
                observed_start = current_offset
                digest = hashlib.sha256()
                lines = []
                while current_line < end:
                    line = raw_stream.readline()
                    if not line:
                        raise ValueError("document raw line range mismatch")
                    current_line += 1
                    current_offset += len(line)
                    digest.update(line)
                    if structure is not None:
                        lines.append(line)
                if (byte_start, byte_end) != (
                    observed_start,
                    current_offset,
                ) or digest.digest() != raw_digest:
                    raise ValueError("document raw byte range mismatch")
                if selection_reason is not None:
                    row_selection.verify_source_decision(
                        selection_reason, None, source_id, code=code
                    )
                if structure is None:
                    continue
                text = b"".join(lines).decode("utf-8")
            else:
                while current_line < start:
                    parsed = next(raw_rows, None)
                    if parsed is None:
                        raise ValueError("document raw row range mismatch")
                    current_line += 1
                item = parsed.value
                if not isinstance(item, dict) or not isinstance(
                    item.get(text_field), str
                ):
                    raise ValueError("document raw row content mismatch")
                text = item[text_field]
                if selection_reason is not None:
                    row_selection.verify_source_decision(
                        selection_reason, item, source_id, code=code
                    )
                if structure is None:
                    seen = hashlib.sha256(normalize_text(text).encode("utf-8")).digest()
                    if seen != raw_digest or seen != content_digest:
                        raise ValueError("document raw row content mismatch")
                    continue
            original, cleaned = _replay_structure(text, source_id, options)
            if (
                hashlib.sha256(cleaned["text"].encode("utf-8")).digest()
                != content_digest
                or bytes.fromhex(canonical_digest(cleaned["structure"])) != structure
                or (
                    byte_start is None
                    and hashlib.sha256(original.encode("utf-8")).digest() != raw_digest
                )
            ):
                raise ValueError("structured document replay mismatch")
        raw_stream.completed = (count, current_line)
        size = raw_path.stat().st_size
        reused = raw_stream.origin
        if byte_generation is not None:
            reused += size - raw_stream.hashed_through
    return source_id, raw_name, count, size, reused


def _replay_sources(
    root: Path,
    database: str,
    groups: list[tuple[str, str, int, int]],
    receipt: dict[str, Any],
    sources: dict[str, dict],
    snapshots: dict[str, dict],
    rights: dict[tuple[str, str], dict],
    options: NormalizerOptions,
    progress: BuildProgress | None,
    *,
    checked_inputs: dict[Path, list[int]],
    proof_store: ProofStore | None,
    verification_mode: VerificationMode,
    row_selection=None,
) -> None:
    """Replay source files or reuse checks of the exact sealed replay inputs."""
    from klab.corpus import release_receipt
    from klab.corpus.train_selection import source_language_code_context

    files_roots = {
        source_id: root.parent.parent
        / "snapshots"
        / source_id
        / sources[source_id]["snapshot_sha256"]
        / "files"
        for source_id in {source for source, _, _, _ in groups}
    }
    build_identity = receipt.get("identity", receipt.get("build_identity"))
    members = ReleaseMembers(root, receipt)
    documents = [members.member(DOCUMENTS)]
    support = [members.member(name) for name in ("license-report.json", "sources.json")]
    parts = span_partitions(root, receipt["files"])
    span_files = {part.source_file: part.spans for part in parts}
    normalized = {}
    if DOCUMENT_REFERENCES in receipt["files"]:
        documents.append(members.member(DOCUMENT_REFERENCES))
        normalized = {
            part.source_file: path
            for part, path in zip(
                parts, overlay_dependencies(root, receipt["files"]), strict=True
            )
        }
    inline_spans = None if parts else members.member(SPAN_MEMBER)
    use_receipts = proof_store is not None and verification_mode == "verified_reuse"
    if use_receipts:
        from klab.verification_proofs import ProofStore

        # Workers need signing access, not the coordinator's accumulated
        # proof diagnostics. Preserve the exact private store and host key.
        worker_proofs = ProofStore(proof_store.root, read_only=proof_store.read_only)
        worker_proofs.directory = proof_store.directory
        worker_proofs.config_root = proof_store.config_root
        worker_proofs.key_path = proof_store.key_path
        database_generation = range_file_identity(Path(database))
        # The path separates build, staged, and release checks at distinct locations.
        replay_inputs = canonical_digest(
            [
                str(root),
                receipt["build_id"],
                [
                    receipt["files"][name]
                    for name in (
                        *DOCUMENT_MEMBERS,
                        "license-report.json",
                        "sources.json",
                    )
                ],
            ]
        )
    tasks = []
    unfinished = {}
    total = reused = 0
    for source_id, raw_name, count, file_id in groups:
        checkpoint = byte_generation = None
        raw_path = _safe(files_roots[source_id], raw_name)
        spans = (
            inline_spans
            if inline_spans is not None
            else span_files.get((source_id, raw_name))
        )
        if spans is None:
            raise ValueError(
                f"missing normalized span partition: {source_id}/{raw_name}"
            )
        size = raw_path.stat().st_size
        total += size
        file = rights.get((source_id, raw_name))
        if file is None or file["role"] != "document":
            raise ValueError("document lacks pinned file rights")
        if use_receipts and size >= INVENTORY_RECEIPT_MIN_BYTES:
            dependencies = [*documents, spans, *support]
            if normalized:
                dependencies.append(normalized[source_id, raw_name])
            identity = canonical_digest(
                [
                    replay_inputs,
                    source_id,
                    raw_name,
                    count,
                    sources[source_id]["snapshot_sha256"],
                    file["sha256"],
                ]
            )
            check = release_receipt.lookup(
                proof_store, "raw_replay", raw_path, identity, dependencies
            )
            if any(
                range_file_identity(path) != checked_inputs[path]
                for path in dependencies
            ):
                raise ValueError("release row index inputs changed")
            if check.hit:
                reused += size
                continue
            if check.index is not None:
                unfinished[source_id, raw_name] = (
                    raw_path,
                    identity,
                    check.index,
                    dependencies,
                )
                if size >= hash_checkpoints.CHECKPOINT_BYTES and proof_store.trusted(
                    raw_path
                ):
                    byte_generation = inventory_hash_generation(
                        raw_path, file["sha256"], proof_store
                    )
                    if (
                        byte_generation is not None
                        or hash_checkpoints.checkpoint_backend() is not None
                    ):
                        checkpoint = hash_checkpoints.SemanticCheckpoint(
                            worker_proofs,
                            raw_path,
                            "raw-replay",
                            identity,
                            inputs=(
                                check.index[0],
                                database_generation,
                                byte_generation is not None,
                            ),
                        )
        code = (
            row_selection is not None
            and row_selection.language is not None
            and source_language_code_context(
                build_identity["sources"][source_id],
                build_identity["release"]["policy"]["documents"],
                raw_path,
            )
        )
        tasks.append(
            (
                database,
                file_id,
                source_id,
                raw_name,
                raw_path,
                file["sha256"],
                snapshots[source_id]["declaration"]["acquisition"].get("text_field"),
                options,
                row_selection,
                code,
                checkpoint,
                byte_generation,
            )
        )

    if progress is not None:
        progress.start_phase("raw_replay", expected_input_bytes=total)
        progress.update(input_bytes_reused=reused)

    def consume(result):
        source_id, raw_name, count, size, recovered = result
        if proof := unfinished.pop((source_id, raw_name), None):
            if range_file_identity(Path(database)) != database_generation:
                raise ValueError("release replay index changed during verification")
            path, identity, index, dependencies = proof
            release_receipt.record(
                proof_store, "raw_replay", path, identity, dependencies, index=index
            )
        if progress is not None:
            progress.update(
                documents=count,
                input_bytes=size - recovered,
                input_bytes_reused=recovered,
            )

    if tasks:
        run_tasks(_raw_group, tasks, consume, total_bytes=total - reused)
    if use_receipts and range_file_identity(Path(database)) != database_generation:
        raise ValueError("release replay index changed during verification")
    if any(
        range_file_identity(path) != stamp for path, stamp in checked_inputs.items()
    ):
        raise ValueError("release row index inputs changed")


def _lineage_rows(database: str, lineage: str, start: int, end: int, origins):
    from klab.corpus.provenance import shape_for_record, validate_lineage

    db = _readonly(database)
    try:
        ids = array("q")
        for row, _, _ in range_records(Path(lineage), start, end):
            record_id = row["record_id"]
            found = db.execute(
                "SELECT representative, dropped, source, split, content_sha256, "
                "source_family, modality, domains, rowid FROM docs WHERE id=?",
                (record_id,),
            ).fetchone()
            if found is None or row["record_kind"] != "document":
                raise ValueError("unexpected LM-only lineage record")
            (
                representative,
                dropped,
                source,
                split,
                digest,
                family,
                modality,
                domains,
                ordinal,
            ) = found
            domains = json.loads(domains)
            validate_lineage(row)
            if (
                row["parent_document_ids"] != [record_id]
                or row["original_parent_document_ids"] != [record_id]
                or row["representative_parent_document_ids"] != [representative]
                or row["representative_id"] != representative
                or row["drop_reason"] != dropped
                or row["source_family_ids"] != [family]
                or row["split"] != split
                or row["origin"] != origins[source]
                or row["modalities"] != [modality]
                or row["domains"] != domains
                or row["shape"]
                != shape_for_record(
                    "document",
                    "raw_document",
                    domains=domains,
                    parent_document_ids=[record_id],
                )
                or row["verification"]["status"] != "schema_validated"
                or row["verification"]["evidence"].get("schema_id")
                != "normalized_document_v1"
                or row["rendered_sha256"] != digest.hex()
            ):
                raise ValueError("document lineage mismatch")
            ids.append(ordinal)
        return ids, end - start
    finally:
        db.close()


def _write_coverage_range(check, directory: Path, *task):
    ids, size = check(*task)
    if sys.byteorder != "little":
        ids.byteswap()
    with (directory / "rows.bin").open("xb") as stream:
        ids.tofile(stream)
    return {"records": len(ids), "input_bytes": size}


def _verified_coverage_ranges(
    check, tasks, *, scope, members, total_bytes, database, store
):
    """Retain checked ordinals for one exact generation of the replay inputs."""
    index = Path(database)
    generations = {path: range_file_identity(path) for path, _ in members}
    generations[index] = range_file_identity(index)
    inputs = {
        "scope": scope,
        "producer": verifier_digest("release"),
        "index": {"path": str(index), "generation": generations[index]},
        "members": {
            str(path): {"sha256": digest, "generation": generations[path]}
            for path, digest in members
        },
    }
    parent = store.root / "coverage-ranges" / canonical_digest(scope)
    work = parent / store.key(inputs)
    if any(path.is_symlink() for path in (parent.parent, parent, work)):
        raise ValueError("unsafe release coverage checkpoint workspace")
    parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    for candidate in parent.iterdir():
        if candidate != work and candidate.is_dir() and not candidate.is_symlink():
            shutil.rmtree(candidate)

    plan = ShardPlan(
        "release verification", list(tasks), total_bytes, inputs=inputs, store=work
    )
    reused: set[Path] = set()
    with closing(
        run_sharded_files(
            plan,
            partial(_write_coverage_range, check),
            on_reuse=reused.add,
            reclaim_incomplete=True,
        )
    ) as ranges:
        for directory, receipt in ranges:
            payload = directory / "rows.bin"
            rows = array("q")
            count, size = receipt["records"], receipt["input_bytes"]
            if (
                type(count) is not int
                or type(size) is not int
                or not 0 <= count <= size
                or count * 8 != payload.stat().st_size
            ):
                raise ValueError("invalid release coverage checkpoint")
            with payload.open("rb") as stream:
                rows.fromfile(stream, count)
            if sys.byteorder != "little":
                rows.byteswap()
            hit = directory in reused
            reused.discard(directory)
            yield rows, size, hit
    if any(range_file_identity(path) != value for path, value in generations.items()):
        raise ValueError("release coverage inputs changed")


def _stage_rows(
    database: str,
    path: str,
    start: int,
    end: int,
    selected: tuple[str, ...],
    minimum: int | None = None,
    check_selection: bool = False,
):
    selected = frozenset(selected)
    db = _readonly(database)
    try:
        ids = array("q")
        selection_column = ", selection_reason" if check_selection else ""
        for row, _, _ in range_records(Path(path), start, end):
            if (
                not isinstance(row, dict)
                or set(row) != {"record_id", "text", "split"}
                or not isinstance(row["text"], str)
            ):
                raise ValueError("LM stage record differs from selected document")
            doc = db.execute(
                "SELECT content_sha256, split, source, dropped, rowid"
                f"{selection_column} FROM docs WHERE id=?",
                (row["record_id"],),
            ).fetchone()
            text = row["text"].encode("utf-8")
            if (
                doc is None
                or hashlib.sha256(text).digest() != doc[0]
                or row["split"] != doc[1]
                or (selected and doc[2] not in selected)
                or doc[3] is not None
                or (minimum is not None and doc[1] == "train" and len(text) < minimum)
                or (check_selection and doc[5])
            ):
                raise ValueError("LM stage record differs from selected document")
            ids.append(doc[4])
        return ids, end - start
    finally:
        db.close()


def _view_rows(
    database: str,
    split: str,
    view: str,
    links: str,
    view_start: int,
    link_start: int,
    count: int,
    eligible_sources: tuple[str, ...],
    minimum: int | None = None,
    check_selection: bool = False,
):
    eligible_sources = frozenset(eligible_sources)
    db = _readonly(database)
    try:
        ids, size = array("q"), 0
        selection_column = ", selection_reason" if check_selection else ""
        with Path(view).open("rb") as payloads, Path(links).open("rb") as refs:
            payloads.seek(view_start)
            refs.seek(link_start)
            for _ in range(count):
                payload, link = payloads.readline(), refs.readline()
                size += len(payload) + len(link)
                row, ref = json.loads(payload), json.loads(link)
                if (
                    set(row) != {"text"}
                    or not isinstance(row["text"], str)
                    or not row["text"].strip()
                    or ref.get("split") != split
                ):
                    raise ValueError("invalid LM record or lineage")
                found = db.execute(
                    "SELECT content_sha256, split, dropped, source, rowid"
                    f"{selection_column} FROM docs WHERE id=?",
                    (ref["record_id"],),
                ).fetchone()
                text = row["text"].encode("utf-8")
                if (
                    found is None
                    or (
                        hashlib.sha256(text).digest(),
                        split,
                        None,
                    )
                    != found[:3]
                    or (
                        minimum is not None and split == "train" and len(text) < minimum
                    )
                    or (check_selection and found[5])
                ):
                    raise ValueError("invalid LM record or lineage")
                if found[3] not in eligible_sources:
                    raise ValueError("LM view includes an unselected document")
                ids.append(found[4])
        return ids, size
    finally:
        db.close()


def _view_boundaries(path: Path, *, digest, scope, store, progress=None):
    """Find or restore chunk offsets for one verified view member."""
    if store is None:
        return line_boundaries(path, VIEW_LINES, progress=progress)

    generation = range_file_identity(path)
    size = generation[2]
    root = store.root / "view-boundaries"
    workspace = root / canonical_digest(scope)
    partial_path = workspace / "partial"
    if any(candidate.is_symlink() for candidate in (root, workspace, partial_path)):
        raise ValueError("unsafe release view boundary workspace")
    boundaries = StageStore(workspace)
    inputs = {
        "member": str(path),
        "generation": generation,
        "sha256": digest,
        "every": VIEW_LINES,
        "producer": verifier_digest("release"),
    }

    def write(directory, _):
        partial_path.mkdir(mode=0o700, exist_ok=True)
        offsets, lines = line_boundaries(
            path,
            VIEW_LINES,
            checkpoints=ViewCheckpoints(partial_path, boundaries.key(inputs)),
            progress=progress,
        )
        if range_file_identity(path) != generation:
            raise ValueError("release view changed during boundary scan")
        (directory / "boundaries.json").write_bytes(canonical_json((offsets, lines)))

    boundaries.discard_incomplete("boundaries")
    directory, _ = run_stage(
        boundaries,
        "boundaries",
        inputs,
        write,
        on_reuse=lambda: (
            progress.update(input_bytes_reused=size) if progress is not None else None
        ),
    )
    boundaries.prune("boundaries", keep=1, protect=boundaries.key(inputs))
    if partial_path.is_dir():
        shutil.rmtree(partial_path)
    offsets, lines = json.loads((directory / "boundaries.json").read_bytes())
    if (
        type(lines) is not int
        or not 0 <= lines <= size
        or not isinstance(offsets, list)
        or len(offsets) != (lines + VIEW_LINES - 1) // VIEW_LINES
        or (offsets and offsets[0] != 0)
        or any(type(value) is not int or not 0 <= value < size for value in offsets)
        or any(a >= b for a, b in pairwise(offsets))
    ):
        raise ValueError("invalid release view boundaries")
    if range_file_identity(path) != generation:
        raise ValueError("release view changed during boundary scan")
    return offsets, lines


def release_index_workspace(root: Path, scratch: Path) -> Path:
    """Locate row index checkpoints for this verification path."""
    return scratch / "release-indexes" / canonical_digest(str(root.resolve()))


REVIEWED_INDEX_MEMBERS = {
    "reviewed-spans": SPAN_MEMBER,
    "reviewed-documents": DOCUMENTS,
}
NATIVE_INDEX_PHASES = (
    "span-input",
    "spans",
    "documents",
    "document-decisions",
    "raw-replay-order",
)


@contextmanager
def _release_index_store(root, verification_mode):
    """Own temporary index checkpoints until the row verdict completes."""
    from klab.verification_proofs import verification_options

    settings = current_settings()
    if settings.scratch_dir is None or verification_mode != "verified_reuse":
        yield None
        return
    scratch = scratch_root()
    trust = verification_options(scratch, read_only=True)["proof_store"]
    if trust is None:
        if settings.echo is not None:
            print(
                "release row index checkpoints require owned scratch",
                file=settings.echo,
            )
        yield None
        return
    workspace = release_index_workspace(root, scratch)
    parent = workspace.parent
    parent.mkdir(exist_ok=True, mode=0o700)
    if not trust.trusted(parent):
        raise ValueError(f"unsafe release index root: {parent}")
    workspace.mkdir(exist_ok=True, mode=0o700)
    if not trust.trusted(workspace):
        raise ValueError(f"unsafe release index workspace: {workspace}")
    descriptor = os.open(
        workspace / "lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600
    )
    with os.fdopen(descriptor, "wb") as lock:
        # Process record locks are released on crash even if a worker inherits the fd.
        fcntl.lockf(lock, fcntl.LOCK_EX)
        for abandoned in workspace.glob(".verify-corpus-*"):
            if abandoned.is_dir() and not abandoned.is_symlink():
                shutil.rmtree(abandoned)
        store = StageStore(workspace)
        yield store
        for stage in (*NATIVE_INDEX_PHASES, *REVIEWED_INDEX_MEMBERS):
            store.prune(stage, keep=0)
        for name in ("coverage-ranges", "view-boundaries"):
            checkpoints = workspace / name
            if checkpoints.is_dir() and not checkpoints.is_symlink():
                shutil.rmtree(checkpoints)


@contextmanager
def _row_index_writer(path, *, cache_kib: int = 65536):
    with closing(sqlite3.connect(path)) as db:
        db.execute("PRAGMA journal_mode=OFF")
        db.execute("PRAGMA synchronous=OFF")
        db.execute("PRAGMA temp_store=FILE")
        db.execute(f"PRAGMA cache_size=-{cache_kib}")
        yield db
        db.commit()


_REPLAY_SUPPORT = ("sources.json", "license-report.json")
RELEASE_ROW_INDEX_MEMBERS = (*DOCUMENT_MEMBERS, *_REPLAY_SUPPORT)
_REPLAY_COLUMNS = (
    "file INTEGER, line_start INTEGER, document BLOB, line_end INTEGER, "
    "byte_start INTEGER, byte_end INTEGER, raw_content_sha256 BLOB, "
    "content_sha256 BLOB, structure_sha256 BLOB"
)


def release_row_index_inputs(
    paths: dict[str, tuple[Path, ...]],
    files: dict[str, Any],
    identity: dict[str, Any],
    options: NormalizerOptions,
    *,
    checkpointed: bool,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Bind the row index keys to the exact files and verification rules."""
    from klab.corpus.train_selection import minimum_train_bytes, train_row_selection

    producer = verifier_digest("release") if checkpointed else None
    file_bindings = {
        name: {
            "entry": files[name],
            "generation": [range_file_identity(path) for path in members],
        }
        for name, members in paths.items()
    }
    common = {"producer": producer, "normalizer": options.model_dump(mode="json")}
    transforms = identity.get("transforms", ())
    row_selection = train_row_selection(transforms)
    return (
        {
            **common,
            "files": {
                name: binding
                for name, binding in file_bindings.items()
                if name != "documents.jsonl"
            },
        },
        {
            **common,
            "files": file_bindings,
            "keys": identity["release"]["policy"]["duplicates"]["keys"],
            **(
                {"include_text_bytes": True}
                if minimum_train_bytes(transforms) is not None
                or row_selection is not None
                else {}
            ),
            **(
                {"train_row_selection": row_selection.report()}
                if row_selection is not None
                else {}
            ),
        },
    )


def _write_replay_files(path, sources, rights, options):
    """Bind exact source and file rights once, independently of document order."""
    with _row_index_writer(path, cache_kib=8192) as db:
        db.execute(
            "CREATE TABLE files (id INTEGER PRIMARY KEY,source TEXT,path TEXT,"
            "snapshot TEXT,raw_sha TEXT,normalizer TEXT,rights BLOB,UNIQUE(source,path))"
        )
        for (source_id, name), file in rights.items():
            if file["role"] != "document":
                continue
            source, decision = sources[source_id], file["rights"]
            expected_rights = None
            if source.get(
                "explicit_training_restriction", "none_found"
            ) == "none_found" and decision["training_eligibility"] in (
                "eligible",
                "eligible_with_obligations",
            ):
                expected_rights = canonical_json(
                    [
                        source["revision"],
                        source["source_family"],
                        decision,
                        file["sha256"],
                        decision["detected_spdx_expression"]
                        or source["rights_policy"]["spdx_expression"]
                        or source["license"],
                        decision["redistribution_mode"],
                    ]
                )
            normalizer = (
                "cnxml-text-v1"
                if Path(name).suffix.lower() == ".cnxml"
                else options.identity
            )
            db.execute(
                "INSERT INTO files(source,path,snapshot,raw_sha,normalizer,rights) VALUES (?,?,?,?,?,?)",
                (
                    source_id,
                    name,
                    source["snapshot_sha256"],
                    file["sha256"],
                    normalizer,
                    expected_rights,
                ),
            )


def _release_row_indexes(
    root,
    receipt,
    identity,
    options,
    sources,
    rights,
    support_generations,
    temporary,
    store,
    phase,
    advance,
    progress,
):
    """Build or restore the checked indexes used by downstream replay queries."""
    from klab.corpus.train_selection import train_row_selection
    from klab.verification_proofs import ProofStore

    members = ReleaseMembers(root, receipt)
    parts = span_partitions(root, receipt["files"])
    span_sources = (
        tuple((part.spans, part.source_file) for part in parts)
        if parts
        else ((members.member(SPAN_MEMBER), None),)
    )
    spans_paths = tuple(path for path, _ in span_sources)
    documents_path = members.member("documents.jsonl")
    inputs_by_name = {
        name: members.member_paths(name) for name in RELEASE_ROW_INDEX_MEMBERS
    }
    span_inputs, document_inputs = release_row_index_inputs(
        inputs_by_name,
        receipt["files"],
        identity,
        options,
        checkpointed=store is not None,
    )
    file_bindings = document_inputs["files"]
    checked_inputs = {
        path: stamp
        for name, binding in file_bindings.items()
        for path, stamp in zip(inputs_by_name[name], binding["generation"], strict=True)
    }
    if any(
        checked_inputs[path] != stamp for path, stamp in support_generations.items()
    ):
        raise ValueError("release source metadata changed during verification")

    def check_inputs(files):
        if any(
            [range_file_identity(path) for path in inputs_by_name[name]]
            != item["generation"]
            for name, item in files.items()
        ):
            raise ValueError("release row index inputs changed")

    proofs = ProofStore(store.root.parent.parent) if store is not None else None

    def run(name, inputs, produce, *, upstream=(), source_bytes=0):
        if store is None:
            result = {}
            produce(temporary, result)
            return temporary, result

        def reused():
            if progress is not None:
                progress.update(input_bytes_reused=source_bytes)
                progress.record(f"reused_release_{name.replace('-', '_')}_index")

        def checked(directory, result):
            produce(directory, result)
            check_inputs(inputs["files"])

        dependencies = [
            path for name in inputs["files"] for path in inputs_by_name[name]
        ]
        return run_index(
            store,
            proofs,
            name,
            inputs,
            [*dependencies, *upstream],
            checked,
            on_reuse=reused,
        )

    span_columns = (
        "file INTEGER, line_start INTEGER, line_end INTEGER, "
        "byte_start INTEGER, byte_end INTEGER, raw_content_sha BLOB, section_sha BLOB"
    )

    def read_spans(directory, result):
        files_database = directory / "files.sqlite"
        _write_replay_files(files_database, sources, rights, options)
        # Span input keeps source order; document replay looks up IDs in order.
        # Write the B-tree in ID order once rather than maintaining it through the
        # shuffled input or keeping a second lookup tree over the sealed rows.
        spool = directory / "span-order.sqlite"
        with _row_index_writer(spool) as db:
            db.execute(f"CREATE TABLE spans (id BLOB, {span_columns})")

            def load(result):
                rows, size = result
                db.executemany("INSERT INTO spans VALUES (?,?,?,?,?,?,?,?)", rows)
                advance(len(rows), size)

            run_tasks(
                _span_rows,
                (
                    (str(files_database), str(path), start, end, source_file)
                    for path, source_file in span_sources
                    for start, end in chunk_ranges(path)
                ),
                load,
                total_bytes=file_bindings["spans.jsonl"]["entry"]["size"],
            )

    def build_spans(directory, result):
        scanned, _ = run(
            "span-input",
            span_inputs,
            read_spans,
            source_bytes=file_bindings["spans.jsonl"]["entry"]["size"],
        )
        spool = scanned / "span-order.sqlite"
        files = scanned / "files.sqlite"
        scan_stamps = {path: range_file_identity(path) for path in (spool, files)}
        if directory != scanned:
            shutil.copyfile(files, directory / "files.sqlite")
        if progress is not None:
            progress.start_phase("span_index_order")
        with _row_index_writer(directory / "spans.sqlite") as db:
            db.execute(
                f"CREATE TABLE spans (id BLOB PRIMARY KEY, {span_columns}) WITHOUT ROWID"
            )
            db.execute(
                "ATTACH DATABASE ? AS spool",
                (spool.resolve().as_uri() + "?mode=ro",),
            )
            db.execute("PRAGMA spool.cache_size=-8192")
            try:
                result["rows"] = db.execute(
                    "INSERT INTO spans SELECT * FROM spool.spans ORDER BY id"
                ).rowcount
            except sqlite3.IntegrityError as error:
                raise ValueError("duplicate evidence span") from error
        if any(
            range_file_identity(path) != stamp for path, stamp in scan_stamps.items()
        ):
            raise ValueError("release span scan changed during verification")
        if store is None:
            spool.unlink()

    include_text_bytes = document_inputs.get("include_text_bytes", False)
    row_selection = (
        train_row_selection(identity["transforms"])
        if "train_row_selection" in document_inputs
        else None
    )
    byte_column = ", utf8_bytes INTEGER" if include_text_bytes else ""
    selection_column = ", selection_reason INTEGER" if row_selection is not None else ""
    replay_columns = _REPLAY_COLUMNS + selection_column
    placeholders = ",".join(
        "?" for _ in range(9 + include_text_bytes + (row_selection is not None))
    )
    replay_placeholders = ",".join("?" for _ in range(9 + (row_selection is not None)))

    def build_documents(directory, result):
        phase("spans", *spans_paths)
        span_directory, spans = run(
            "spans",
            span_inputs,
            build_spans,
            source_bytes=file_bindings["spans.jsonl"]["entry"]["size"],
        )
        if store is not None:
            store.prune("span-input", keep=0)
        span_database = str(span_directory / "spans.sqlite")
        files_database = str(span_directory / "files.sqlite")

        def index_documents(db, evidence, spool):
            db.execute(
                "CREATE TABLE docs (id TEXT, source TEXT, split TEXT, "
                "representative TEXT, dropped TEXT, content_sha256 BLOB, "
                f"source_family TEXT, modality TEXT, domains TEXT{byte_column}{selection_column})"
            )
            db.execute("CREATE UNIQUE INDEX docs_id ON docs(id)")
            db.execute(
                "ATTACH DATABASE ? AS span_files",
                (Path(files_database).resolve().as_uri() + "?mode=ro",),
            )
            db.execute(
                "CREATE TABLE files (id INTEGER PRIMARY KEY,source TEXT,path TEXT)"
            )
            db.execute("INSERT INTO files SELECT id,source,path FROM span_files.files")

            def load(rows):
                docs, replay, keys, size = rows
                try:
                    db.executemany(f"INSERT INTO docs VALUES ({placeholders})", docs)
                except sqlite3.IntegrityError as error:
                    raise ValueError("duplicate document identity") from error
                spool.executemany(
                    f"INSERT INTO replay VALUES ({replay_placeholders})", replay
                )
                evidence.executemany("INSERT INTO duplicate_keys VALUES (?,?,?)", keys)
                advance(len(docs), size)

            total = phase("documents", *members.member_paths(DOCUMENTS))
            run_tasks(
                _document_rows,
                (
                    (
                        span_database,
                        files_database,
                        str(documents_path),
                        start,
                        end,
                        options,
                        tuple(document_inputs["keys"]),
                        include_text_bytes,
                        row_selection,
                    )
                    for start, end in document_chunks(documents_path)
                ),
                load,
                total_bytes=total,
                ordered=True,
            )
            if db.execute("SELECT COUNT(*) FROM docs").fetchone()[0] != spans["rows"]:
                raise ValueError("document evidence span inventory mismatch")

        span_stamps = {
            path: range_file_identity(path)
            for path in (Path(span_database), Path(files_database))
        }
        with (
            _row_index_writer(
                directory / "duplicate-keys.sqlite", cache_kib=8192
            ) as evidence,
            _row_index_writer(directory / "raw-order.sqlite", cache_kib=8192) as spool,
            _row_index_writer(directory / "documents.sqlite") as db,
        ):
            evidence.execute(
                "CREATE TABLE duplicate_keys "
                "(method INTEGER NOT NULL, key BLOB NOT NULL, representative BLOB NOT NULL)"
            )
            spool.execute(f"CREATE TABLE replay ({replay_columns})")
            index_documents(db, evidence, spool)
        if any(
            range_file_identity(path) != stamp for path, stamp in span_stamps.items()
        ):
            raise ValueError("release span index changed during verification")
        result["rows"] = spans["rows"]

    phase("documents", documents_path, *spans_paths)
    document_directory, document_rows = run(
        "documents",
        document_inputs,
        build_documents,
        source_bytes=sum(item["entry"]["size"] for item in file_bindings.values()),
    )
    index_path = document_directory / "documents.sqlite"
    evidence_path = document_directory / "duplicate-keys.sqlite"
    spool_path = document_directory / "raw-order.sqlite"

    def check_decisions(_directory, _result):
        if progress is not None:
            progress.start_phase("document_duplicates")
        with closing(_readonly(str(index_path))) as db:
            db.execute("PRAGMA cache_size=-65536")
            if db.execute(
                "SELECT COUNT(*) FROM docs AS doc LEFT JOIN docs AS representative "
                "ON doc.representative=representative.id WHERE representative.id IS NULL "
                "OR representative.representative!=representative.id OR "
                "(doc.id=doc.representative AND doc.dropped IS NOT NULL "
                "AND doc.dropped!='metadata_only_front_matter') OR "
                "(doc.id!=doc.representative AND doc.dropped IS NULL) OR "
                "(doc.dropped NOT IN ('duplicate','contaminated_heldout',"
                "'metadata_only_front_matter')) OR "
                "(doc.split!='train' AND representative.split!=doc.split) OR "
                "(doc.dropped='contaminated_heldout' AND "
                "(doc.split!='train' OR representative.split='train')) OR "
                "(doc.dropped='duplicate' AND doc.split='train' "
                "AND representative.split!='train')"
            ).fetchone()[0]:
                raise ValueError("invalid duplicate representative identity")

        with closing(_readonly(str(evidence_path))) as evidence:
            evidence.execute("PRAGMA cache_size=-8192")
            evidence.execute("PRAGMA temp_store=FILE")
            # Every row already has a valid, non-null representative. Extremes
            # differ exactly when a key connects different representatives.
            if evidence.execute(
                "SELECT 1 FROM duplicate_keys GROUP BY method, key "
                "HAVING MIN(representative)!=MAX(representative) LIMIT 1"
            ).fetchone():
                raise ValueError("duplicate group representative mismatch")

    run(
        "document-decisions",
        document_inputs,
        check_decisions,
        upstream=(index_path, evidence_path),
    )
    if store is None:
        evidence_path.unlink()

    def order_replay(directory, result):
        # The primary key is also the storage order. Binary document IDs sort
        # the same as their canonical hex form when source positions tie.
        if progress is not None:
            progress.start_phase("raw_replay_order")
        with _row_index_writer(directory / "replay.sqlite") as db:
            db.execute(
                "ATTACH DATABASE ? AS replay_input",
                (spool_path.resolve().as_uri() + "?mode=ro",),
            )
            db.execute("PRAGMA replay_input.cache_size=-8192")
            db.execute(
                f"CREATE TABLE replay ({replay_columns}, "
                "PRIMARY KEY(file,line_start,document)) WITHOUT ROWID"
            )
            copied = db.execute(
                "INSERT INTO replay SELECT * FROM replay_input.replay "
                "ORDER BY file,line_start,document"
            ).rowcount
            if copied != document_rows["rows"]:
                raise ValueError("document replay inventory mismatch")
            db.execute(
                "ATTACH DATABASE ? AS document_index",
                (index_path.resolve().as_uri() + "?mode=ro",),
            )
            result["groups"] = db.execute(
                "SELECT files.source,files.path,g.records,g.file FROM files JOIN "
                "(SELECT file,COUNT(*) AS records FROM replay GROUP BY file) g "
                "ON files.id=g.file ORDER BY g.records DESC,files.source,files.path"
            ).fetchall()
        if progress is not None:
            progress.record("ordered_replay_facts")

    replay_directory, replay = run(
        "raw-replay-order",
        document_inputs,
        order_replay,
        upstream=(index_path, spool_path),
    )
    if store is None:
        spool_path.unlink()
    database = str(index_path)
    replay_database = replay_directory / "replay.sqlite"
    check_inputs(file_bindings)

    if identity["split"].get("assignment_file") is not None:
        if progress is not None:
            progress.start_phase("document_assignments")
        with metadata_operation(temporary, max_database_bytes=None):
            assignments = document_assignments(root, identity)
            with closing(_readonly(database)) as db:
                for document_id, split in db.execute("SELECT id, split FROM docs"):
                    assignments.verify_document(document_id, split)
    return database, str(replay_database), replay["groups"], checked_inputs


def _validate_rows_streaming(
    root: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    progress: BuildProgress | None = None,
) -> None:
    """Validate LM-only source evidence in parallel using narrow indexes.

    The scratch index binds document and source identities, digests and
    raw offsets during the initial scan. Replay reads the pinned source file
    and the checked facts without revisiting the release payloads.
    """
    from klab.corpus.train_selection import (
        minimum_train_bytes,
        train_row_selection,
        verify_train_selection_report,
    )

    support_generations = {
        root / name: range_file_identity(root / name) for name in _REPLAY_SUPPORT
    }
    source_rows = _load(root / "sources.json")
    sources = {row["id"]: row for row in source_rows}
    if len(sources) != len(source_rows):
        raise ValueError("duplicate source identity")
    receipt = _load(
        root / ("build.json" if (root / "build.json").exists() else "manifest.json")
    )
    members = ReleaseMembers(root, receipt)
    identity = receipt.get("identity", receipt.get("build_identity"))
    minimum = minimum_train_bytes(identity["transforms"])
    row_selection = train_row_selection(identity["transforms"])
    options = _release_normalizer(identity)
    pinned_snapshots = {row["source_id"]: row["sha256"] for row in receipt["snapshots"]}
    if len(pinned_snapshots) != len(receipt["snapshots"]) or pinned_snapshots != {
        source["id"]: source["snapshot_sha256"]
        for source in source_rows
        if source["snapshot_sha256"]
    }:
        raise ValueError("source snapshot inventory mismatch")
    snapshots = _verify_source_snapshots(
        root,
        sources,
        identity,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    rights = _verify_rights_files(root, sources, snapshots)
    origins = {
        source_id: source.get("origin", "primary_source")
        for source_id, source in sources.items()
    }

    def phase(name: str, *paths: Path) -> int:
        total = sum(path.stat().st_size for path in paths)
        if progress is not None:
            progress.start_phase(name, expected_input_bytes=total)
        return total

    def advance(documents: int = 0, size: int = 0) -> None:
        if progress is not None:
            progress.update(documents=documents, input_bytes=size)

    with (
        _release_index_store(root, verification_mode) as store,
        tempfile.TemporaryDirectory(
            prefix=".verify-corpus-",
            dir=store.root if store is not None else scratch_root(),
        ) as temporary,
        progress.track_scratch(store.root if store is not None else Path(temporary))
        if progress is not None
        else nullcontext(),
    ):
        database, replay_database, groups, checked_inputs = _release_row_indexes(
            root,
            receipt,
            identity,
            options,
            sources,
            rights,
            support_generations,
            Path(temporary),
            store,
            phase,
            advance,
            progress,
        )
        coverage_path = Path(temporary) / "coverage.bits"
        with closing(_readonly(database)) as db:
            db.execute("PRAGMA temp_store=FILE")
            db.execute("PRAGMA cache_size=-65536")

            _replay_sources(
                root,
                replay_database,
                groups,
                receipt,
                sources,
                snapshots,
                rights,
                options,
                progress,
                checked_inputs=checked_inputs,
                proof_store=proof_store,
                verification_mode=verification_mode,
                row_selection=row_selection,
            )

            # The index inserts dense positive row IDs and never deletes rows.
            documents = sum(count for _, _, count, _ in groups)
            quality_documents = 0
            if row_selection and row_selection.quality:
                kept_by_source = {}
                for source, count, kept in db.execute(
                    "SELECT source, COUNT(*), SUM(dropped IS NULL) FROM docs GROUP BY source"
                ):
                    kept_by_source[source] = kept
                    if source in row_selection.quality:
                        quality_documents += count
            else:
                kept_by_source = dict(
                    db.execute(
                        "SELECT source, COUNT(*) FROM docs WHERE dropped IS NULL GROUP BY source"
                    )
                )
            size_exclusions = {}
            if minimum is not None:
                size_exclusions = dict(
                    db.execute(
                        "SELECT source, COUNT(*) FROM docs WHERE dropped IS NULL AND split='train' "
                        "AND utf8_bytes < ? GROUP BY source",
                        (minimum,),
                    )
                )
            excluded_by_source = Counter(size_exclusions)
            reasons = row_selection.reasons() if row_selection else {}
            row_exclusions = Counter(dict.fromkeys(reasons.values(), 0))
            if row_selection is not None:
                transform_sources = (
                    frozenset(identity["transforms"][0]["inputs"]) or sources.keys()
                )
                for source, reason, count in db.execute(
                    "SELECT source, selection_reason, COUNT(*) FROM docs "
                    "WHERE dropped IS NULL AND split='train' AND selection_reason>0 "
                    "AND utf8_bytes>=? GROUP BY source, selection_reason",
                    (minimum or 0,),
                ):
                    excluded_by_source[source] += count
                    if source in transform_sources:
                        row_exclusions[reasons[reason]] += count

            def expected_rows(selected):
                return sum(
                    kept_by_source.get(source, 0) - excluded_by_source.get(source, 0)
                    for source in selected
                )

            def consume(coverage, result):
                rows, size = result
                coverage.add(rows)
                advance(len(rows), size)

            def verify_coverage(check, tasks, coverage, *, scope, members, total):
                if store is None:
                    run_tasks(
                        check, tasks, partial(consume, coverage), total_bytes=total
                    )
                    return
                with closing(
                    _verified_coverage_ranges(
                        check,
                        tasks,
                        scope=scope,
                        members=tuple(
                            (path, receipt["files"][name]["sha256"])
                            for name, path in members
                        ),
                        total_bytes=total,
                        database=database,
                        store=store,
                    )
                ) as ranges:
                    for rows, size, reused in ranges:
                        coverage.add(rows)
                        if progress is not None:
                            if reused:
                                progress.update(input_bytes_reused=size)
                            else:
                                advance(len(rows), size)

            lineage_path = root / "lineage.jsonl"
            total = phase("lineage", lineage_path)
            with document_coverage(
                coverage_path, documents, duplicate="duplicate lineage ID"
            ) as coverage:
                verify_coverage(
                    _lineage_rows,
                    (
                        (database, str(lineage_path), start, end, origins)
                        for start, end in chunk_ranges(lineage_path)
                    ),
                    coverage,
                    scope="lineage",
                    members=(("lineage.jsonl", lineage_path),),
                    total=total,
                )
                if coverage.count != documents:
                    raise ValueError("document lineage mismatch")

            transforms = identity["transforms"]
            for stage in receipt["stages"]:
                transform = next(
                    spec for spec in transforms if spec["id"] == stage["id"]
                )
                selected = tuple(sorted(set(transform["inputs"]).intersection(sources)))
                stage_member = f"stages/{stage['id']}.jsonl"
                stage_path = members.member(stage_member)
                total = phase(f"stage:{stage['id']}", stage_path)
                expected = expected_rows(selected or sources)
                with document_coverage(
                    coverage_path, documents, duplicate="duplicate LM stage identity"
                ) as coverage:
                    verify_coverage(
                        _stage_rows,
                        (
                            (
                                database,
                                str(stage_path),
                                start,
                                end,
                                selected,
                                minimum,
                                row_selection is not None,
                            )
                            for start, end in chunk_ranges(stage_path)
                        ),
                        coverage,
                        scope=f"stage:{stage['id']}",
                        members=((stage_member, stage_path),),
                        total=total,
                    )
                    if coverage.count != expected:
                        raise ValueError("LM stage omitted selected documents")

            release = identity["release"]
            allowed_sources = set().union(
                *(
                    set(spec["inputs"]).intersection(sources) or sources.keys()
                    for spec in transforms
                )
            )
            shapes = release.get("include_shapes")
            wanted_origins = release.get("include_origins")
            eligible_sources = tuple(
                sorted(
                    source
                    for source in allowed_sources
                    if (shapes is None or "raw_document" in shapes)
                    and (wanted_origins is None or origins[source] in wanted_origins)
                )
            )
            if minimum is not None or row_selection is not None:
                available = Counter()
                row_filter = (
                    "AND selection_reason=0 " if row_selection is not None else ""
                )
                for source, domains, size in db.execute(
                    "SELECT source, domains, SUM(utf8_bytes) FROM docs "
                    "WHERE dropped IS NULL AND split='train' AND utf8_bytes>=? "
                    f"{row_filter}GROUP BY source, domains",
                    (minimum or 0,),
                ):
                    if source in eligible_sources:
                        for domain in json.loads(domains):
                            available[domain] += size
                verify_train_selection_report(
                    _load(root / "report.json"),
                    release,
                    minimum,
                    sum(size_exclusions.get(source, 0) for source in allowed_sources),
                    available,
                    documents,
                    row_selection=row_selection,
                    row_exclusions=row_exclusions,
                    quality_documents=quality_documents,
                )
            expected = expected_rows(eligible_sources)
            with document_coverage(
                coverage_path, documents, duplicate="duplicate LM view identity"
            ) as coverage:
                for split in ("train", "validation", "test"):
                    names = (f"lm/{split}.jsonl", f"lm/{split}.lineage.jsonl")
                    bindings = tuple((name, members.member(name)) for name in names)
                    (_, view), (_, links) = bindings
                    phase(f"view:{split}:boundaries", view, links)
                    (view_starts, view_lines), (link_starts, link_lines) = (
                        _view_boundaries(
                            path,
                            digest=receipt["files"][name]["sha256"],
                            scope=name,
                            store=store,
                            progress=progress,
                        )
                        for name, path in bindings
                    )
                    if view_lines != link_lines:
                        raise ValueError("LM lineage count mismatch")
                    total = phase(f"view:{split}", view, links)
                    verify_coverage(
                        _view_rows,
                        (
                            (
                                database,
                                split,
                                str(view),
                                str(links),
                                view_start,
                                link_start,
                                min(VIEW_LINES, view_lines - index * VIEW_LINES),
                                eligible_sources,
                                minimum,
                                row_selection is not None,
                            )
                            for index, (view_start, link_start) in enumerate(
                                zip(view_starts, link_starts, strict=True)
                            )
                        ),
                        coverage,
                        scope=f"view:{split}",
                        members=bindings,
                        total=total,
                    )
                    for name in (f"chat/{split}.jsonl", f"chat/{split}.lineage.jsonl"):
                        if (root / name).stat().st_size:
                            raise ValueError(
                                "unexpected chat records in LM-only release"
                            )
                if coverage.count != expected:
                    raise ValueError("LM view omitted selected documents")
            for name in (
                "chat/records.jsonl",
                "scenarios.jsonl",
                "generations.jsonl",
                "lexical/candidates.jsonl",
                "semantic/candidates.jsonl",
                "tool_episodes.jsonl",
            ):
                if (root / name).stat().st_size:
                    raise ValueError("unexpected generated records in LM-only release")


def _validate_rows(
    root: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    progress: BuildProgress | None = None,
) -> None:
    if progress is not None:
        progress.start_phase("reviewed_rows")
    from klab.corpus.admission_coverage import AdmissionCoverage
    from klab.corpus.row_index import EvidenceFiles

    with (
        _release_index_store(root, verification_mode)
        if proof_store is not None
        else nullcontext() as store,
        ExitStack() as operation,
    ):
        temporary = (
            Path(
                operation.enter_context(
                    tempfile.TemporaryDirectory(
                        prefix=".verify-corpus-", dir=store.root
                    )
                )
            )
            if store is not None
            else scratch_root()
        )
        metadata = operation.enter_context(
            metadata_operation(temporary, max_database_bytes=None)
        )
        coverage = operation.enter_context(AdmissionCoverage(metadata.connection))
        replay_stack = operation.enter_context(ExitStack())
        evidence_files = operation.enter_context(EvidenceFiles())
        indexes = (
            operation.enter_context(closing(sqlite3.connect(":memory:", uri=True)))
            if store is not None
            else metadata.connection
        )
        if store is not None:
            indexes.execute("PRAGMA temp_store=FILE")
            indexes.execute("PRAGMA cache_size=-4096")
        if progress is not None:
            operation.enter_context(
                progress.track_scratch(
                    store.root if store is not None else Path(metadata.temporary.name)
                )
            )
        _validate_rows_stored(
            root,
            replay_stack=replay_stack,
            coverage=coverage,
            row_connection=metadata.connection,
            evidence_files=evidence_files,
            index_connection=indexes,
            index_store=store,
            proof_store=proof_store,
            verification_mode=verification_mode,
            progress=progress,
        )


def reviewed_row_index_inputs(root, receipt, *, checkpointed=True):
    """Bind independent reviewed indexes to their exact release and input generations."""
    members = ReleaseMembers(root, receipt)
    identity = receipt.get("identity", receipt.get("build_identity"))
    for stage, member in REVIEWED_INDEX_MEMBERS.items():
        names = [member]
        if stage == "reviewed-documents" and (
            assignment := identity["split"].get("assignment_file")
        ):
            names.append(f"assignments-{assignment['sha256']}.jsonl")
        paths = {name: members.member(name) for name in names}
        inputs = {
            "artifact": receipt.get("release_id", receipt["build_id"]),
            "producer": verifier_digest("release") if checkpointed else None,
            "files": {
                name: {
                    "entry": receipt["files"][name],
                    "generation": range_file_identity(path),
                }
                for name, path in paths.items()
            },
        }
        yield stage, inputs, paths


def _reviewed_row_indexes(
    root, receipt, connection, files, store, proof_store, document_projection, progress
):
    from klab.corpus.row_index import FileRowIndex

    for stage, inputs, paths in reviewed_row_index_inputs(
        root, receipt, checkpointed=store is not None
    ):
        member = REVIEWED_INDEX_MEMBERS[stage]
        path = paths[member]
        documents = member == DOCUMENTS
        options = {
            "duplicate": "duplicate document identity"
            if documents
            else "duplicate evidence identity",
            "order": (lambda row: (row["source_id"], None))
            if documents
            else (lambda row: (row["raw_path"], row["line_start"])),
            "progress": progress,
        }
        key_name = "document_id" if documents else "record_id"

        def row_key(_, row, name=key_name):
            return row[name]

        if progress is not None:
            progress.start_phase(
                stage.replace("-", "_") + "_index",
                expected_input_bytes=path.stat().st_size,
            )
        if store is None:
            if documents:
                options["projection"] = document_projection()
            yield FileRowIndex(connection, files, {"": path}, row_key, **options)
            continue
        key = store.key(inputs)
        destination = store.directory(stage, key)
        if symlinked(destination):
            raise ValueError(f"unsafe reviewed row index directory: {destination}")
        dependencies = list(paths.values())
        generations = {
            value: inputs["files"][name]["generation"] for name, value in paths.items()
        }
        if (
            destination.is_dir()
            and lookup_receipt(
                proof_store,
                "reviewed_row_index",
                destination,
                key,
                dependencies,
                skip_index_on_missing=True,
            ).hit
        ):
            if progress is not None:
                progress.update(input_bytes_reused=path.stat().st_size)
                progress.record("reused_" + stage.replace("-", "_") + "_index")
        else:
            if destination.exists():
                shutil.rmtree(destination)
            store.discard_incomplete(stage)
            if documents:
                options["projection"] = document_projection()
            with (
                store.build(stage, inputs) as (staging, _),
                _row_index_writer(staging / "index.sqlite") as database,
            ):
                FileRowIndex(
                    database, files, {"": path}, row_key, table="records", **options
                )
                if any(
                    range_file_identity(value) != stamp
                    for value, stamp in generations.items()
                ):
                    raise ValueError("reviewed row index inputs changed")
            record_receipt(
                proof_store,
                "reviewed_row_index",
                destination,
                key,
                dependencies,
                shared_generations=generations,
            )
            store.prune(stage, keep=1, protect=key)
        index = FileRowIndex.attach(
            connection,
            files,
            path,
            destination / "index.sqlite",
            stage.replace("-", "_"),
        )
        if any(
            range_file_identity(value) != stamp for value, stamp in generations.items()
        ):
            raise ValueError("reviewed row index inputs changed")
        yield index


def _validate_rows_stored(
    root: Path,
    *,
    replay_stack: ExitStack,
    coverage,
    row_connection,
    evidence_files,
    index_connection,
    index_store,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    progress: BuildProgress | None = None,
) -> None:
    receipt = _load(
        root / ("build.json" if (root / "build.json").exists() else "manifest.json")
    )
    identity = receipt.get("identity", receipt.get("build_identity"))
    options = _release_normalizer(identity)
    selected_normalizer = options.identity
    from klab.corpus.row_index import FileRowIndex
    from klab.corpus.train_selection import (
        minimum_train_bytes,
        source_language_code_context,
        train_row_selection,
    )

    minimum = minimum_train_bytes(identity["transforms"])
    row_selection = train_row_selection(identity["transforms"])
    filtering = minimum is not None or row_selection is not None

    def rows(path):
        return (record.value for record in evidence_files.records(path))

    def row_index(path, key="record_id", **options):
        return FileRowIndex(
            row_connection,
            evidence_files,
            {"": path},
            lambda _, row: row[key],
            **options,
        )

    def checked_document(doc, *, assignments):
        text = doc["text"].encode()
        if doc["content_sha256"] != hashlib.sha256(text).hexdigest():
            raise ValueError("document content digest mismatch")
        _verify_cleaning_decision(doc, options)
        if assignments is not None:
            assignments.verify_document(doc["document_id"], doc["split"])
        metadata = {
            name: doc[name]
            for name in (
                "document_id",
                "source_id",
                "split",
                "representative_id",
                "drop_reason",
                "content_sha256",
            )
        }
        if filtering:
            metadata.update(utf8_bytes=len(text), domains=doc["domains"])
        if (
            row_selection is not None
            and doc["split"] == "train"
            and doc["drop_reason"] is None
        ):
            metadata["selection_reason"] = row_selection.document_decision(doc)
        return metadata

    members = ReleaseMembers(root, receipt)
    spans, document_map = _reviewed_row_indexes(
        root,
        receipt,
        index_connection,
        evidence_files,
        index_store,
        proof_store,
        lambda: partial(
            checked_document, assignments=document_assignments(root, identity)
        ),
        progress,
    )
    sources = {item["id"]: item for item in _load(root / "sources.json")}

    source_origins = {
        key: value.get("origin", "primary_source") for key, value in sources.items()
    }

    snapshots = _verify_source_snapshots(
        root,
        sources,
        identity,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    rights_files = _verify_rights_files(root, sources, snapshots)
    if not spans.same_keys(document_map):
        raise ValueError("document evidence span inventory mismatch")
    if progress is not None:
        progress.start_phase("reviewed_replay")
    previous_file: Path | None = None
    raw = b""
    offsets: list[int] = []
    sample_rows = None
    code = False
    for doc, span in document_map.source_order(spans):
        source = sources[doc["source_id"]]
        if (
            doc["source_revision"] != source["revision"]
            or doc["source_family"] != source["source_family"]
        ):
            raise ValueError("document attribution mismatch")
        file = rights_files.get((doc["source_id"], span["raw_path"]))
        if file is None or file["role"] != "document":
            raise ValueError("document lacks pinned file rights")
        decision = file["rights"]
        if source.get("explicit_training_restriction", "none_found") != "none_found":
            raise ValueError("document source has unresolved training restriction")
        if (
            decision["training_eligibility"]
            not in ("eligible", "eligible_with_obligations")
            or doc.get("rights") != decision
            or doc.get("file_sha256") != file["sha256"]
            or doc["license"]
            != (
                file.get("admission_license_label")
                or decision["detected_spdx_expression"]
                or source["rights_policy"]["spdx_expression"]
                or source["license"]
            )
            or doc["redistribution"] != decision["redistribution_mode"]
        ):
            raise ValueError("document rights attribution mismatch")
        if file.get("_admission_file_decision", "qualify") != "qualify":
            raise ValueError("document lacks qualifying file admission")
        if "_admission_decisions" in file:
            metadata = doc.get("metadata") or {}
            index = metadata.get("source_row_index")
            choice = file["_admission_decisions"].get(index)
            if (
                type(index) is not int
                or choice is None
                or choice["decision"] != "qualify"
                or metadata.get("source_row_sha256") != choice["source_row_sha256"]
            ):
                raise ValueError("document lacks qualifying record admission")
            coverage.observe(doc["source_id"], span["raw_path"], index, unique=True)
        snapshot = (
            root.parent.parent
            / "snapshots"
            / doc["source_id"]
            / source["snapshot_sha256"]
        )
        raw_path = _safe(snapshot / "files", span["raw_path"])
        raw_sha = file["sha256"]
        if raw_path != previous_file:
            # Finishing the previous cursor validates trailing unselected rows.
            replay_stack.close()
            offsets = [0]
            sample_rows = None
            needs_rows = ("_admission_decisions" in file) or (
                options.structure_cleaning and "#row=" in doc["source_location"]
            )
            if row_selection and (
                row_selection.language or doc["source_id"] in row_selection.quality
            ):
                needs_rows |= raw_path.suffix == ".jsonl"
            if row_selection and row_selection.language:
                code = source_language_code_context(
                    identity["sources"][doc["source_id"]],
                    identity["release"]["policy"]["documents"],
                    raw_path,
                )
            if needs_rows and raw_path.suffix == ".jsonl":
                from klab.corpus.jsonl_records import forward_rows

                raw = b""
                sample_rows = replay_stack.enter_context(
                    forward_rows(
                        raw_path,
                        max_record_bytes=(
                            8 * 1024**2 if "_admission_decisions" in file else None
                        ),
                        expected_sha256=raw_sha,
                    )
                )
            else:
                raw = raw_path.read_bytes()
                if hashlib.sha256(raw).hexdigest() != raw_sha:
                    raise ValueError(f"source replay SHA-256 mismatch: {raw_path}")
                if "#lines=" in doc["source_location"]:
                    for line in raw.split(b"\n")[:-1]:
                        offsets.append(offsets[-1] + len(line) + 1)
                    if raw and not raw.endswith(b"\n"):
                        offsets.append(len(raw))
                if needs_rows:
                    from klab.corpus.jsonl_records import records_from_bytes

                    sample_rows = list(records_from_bytes(raw, source=str(raw_path)))
            previous_file = raw_path
        selected_row = None
        if sample_rows is not None:
            from klab.corpus.jsonl_records import ForwardRows

            ordinal = span["line_start"]
            if isinstance(sample_rows, ForwardRows):
                selected_row = sample_rows.get(ordinal).value
            elif type(ordinal) is int and 1 <= ordinal <= len(sample_rows):
                selected_row = sample_rows[ordinal - 1].value
            else:
                raise ValueError("source replay row exceeds source inventory")
        text_field = (
            snapshots[doc["source_id"]]["declaration"]
            .get("acquisition", {})
            .get("text_field", "text")
        )
        if (
            span["source_id"] != doc["source_id"]
            or span["snapshot_sha256"] != source["snapshot_sha256"]
            or raw_sha != span["raw_sha256"]
            or span["raw_content_sha256"] != doc["raw_content_sha256"]
        ):
            raise ValueError("document snapshot span mismatch")
        expected_normalizer = (
            "cnxml-text-v1"
            if raw_path.suffix.lower() == ".cnxml"
            else selected_normalizer
        )
        if options.structure_cleaning and (
            span.get("normalizer") != expected_normalizer
            or doc["document_id"]
            != canonical_digest(
                [
                    source["snapshot_sha256"],
                    doc["source_location"],
                    raw_sha,
                    expected_normalizer,
                ]
            )
        ):
            raise ValueError("structured document identity mismatch")
        if "_admission_decisions" in file:
            from klab.corpus.document_normalization import normalize_text

            line_number = span["line_start"]
            if (
                selected_row is None
                or type(line_number) is not int
                or line_number < 1
                or span["line_end"] != line_number
                or doc["source_location"] != f"{span['raw_path']}#row={line_number}"
                or (
                    not options.structure_cleaning
                    and normalize_text(selected_row[text_field]) != doc["text"]
                )
            ):
                raise ValueError("admitted document differs from selected source row")
        if options.structure_cleaning and "#row=" in doc["source_location"]:
            if selected_row is None:
                raise ValueError("structured source row unavailable")
            _verify_structure_replay(doc, selected_row[text_field], options=options)
        if (
            row_selection is not None
            and (row_selection.language or doc["source_id"] in row_selection.quality)
            and doc["split"] == "train"
            and doc["drop_reason"] is None
        ):
            if "_admission_decisions" in file:
                upstream = selected_row["_klab_source"]
                if (
                    upstream["source_row_index"] != index
                    or upstream["source_row_sha256"] != choice["source_row_sha256"]
                ):
                    raise ValueError("selection source differs from reviewed admission")
            elif "#row=" in doc["source_location"]:
                from klab.corpus.document_normalization import normalize_text

                ordinal = span["line_start"]
                if (
                    selected_row is None
                    or span["line_end"] != ordinal
                    or doc["source_location"] != f"{span['raw_path']}#row={ordinal}"
                    or (
                        not options.structure_cleaning
                        and normalize_text(selected_row[text_field]) != doc["text"]
                    )
                ):
                    raise ValueError(
                        "selection evidence differs from the pinned source row"
                    )
            elif "#lines=" not in doc["source_location"]:
                raise ValueError("selection evidence requires a verified document span")
            row_selection.verify_source_decision(
                row_selection.document_decision(doc, include_privacy=False),
                selected_row,
                doc["source_id"],
                code=code if row_selection.language else False,
            )
        if "#lines=" in doc["source_location"]:
            start, end = span["line_start"], span["line_end"]
            if start < 1 or end < start or end >= len(offsets):
                raise ValueError("document raw line range mismatch")
            byte_start, byte_end = span["byte_start"], span["byte_end"]
            if (
                byte_start != offsets[start - 1]
                or byte_end != offsets[end]
                or hashlib.sha256(raw[byte_start:byte_end]).hexdigest()
                != doc["raw_content_sha256"]
            ):
                raise ValueError("document raw byte range mismatch")
            if options.structure_cleaning and expected_normalizer != "cnxml-text-v1":
                _verify_structure_replay(
                    doc, raw[byte_start:byte_end].decode("utf-8"), options=options
                )
    replay_stack.close()
    for (source_id, path), file in rights_files.items():
        for index, choice in file.get("_admission_decisions", {}).items():
            if choice["decision"] == "qualify":
                coverage.expect(source_id, path, index)
    coverage.verify()
    if progress is not None:
        progress.start_phase("reviewed_lineage")
    lineage_path = root / "lineage.jsonl"
    lineage_map = row_index(lineage_path, duplicate="duplicate lineage ID")
    classified = any("origin" in row for row in rows(lineage_path))
    if classified:
        from klab.corpus.pipeline import _path_scenario, _scenario, _scenario_shape
        from klab.corpus.provenance import (
            rendered_digest,
            shape_for_record,
            validate_lineage,
        )
        from klab.data.conversations import _v2_document

        def stage_key(stage, record):
            if record.get("record_id") or record.get("scenario_id"):
                return stage, record.get("record_id", record.get("scenario_id"))
            return None

        stage_rows = (
            FileRowIndex(
                row_connection,
                evidence_files,
                {
                    stage["id"]: members.member(f"stages/{stage['id']}.jsonl")
                    for stage in receipt["stages"]
                },
                stage_key,
            )
            if not filtering
            else None
        )
        chats = row_index(root / "chat/records.jsonl")
        scenarios = row_index(root / "scenarios.jsonl", "scenario_id")
        generations = row_index(root / "generations.jsonl")
        semantic = row_index(root / "semantic/candidates.jsonl")
        for row in rows(lineage_path):
            if filtering and row["record_kind"] != "document":
                raise ValueError("reviewed TRAIN selection requires document lineage")
            validate_lineage(row, documents=document_map)
            expected_origin = (
                source_origins[document_map[row["record_id"]]["source_id"]]
                if row["record_kind"] == "document"
                else "deterministic_synthetic"
                if row["record_kind"] in {"scenario", "tool_episode"}
                or row["record_kind"] == "chat_sft"
                and row.get("scenario_id")
                else "multi_source_synthetic"
                if len(
                    {
                        document_map[parent]["source_id"]
                        for parent in row["parent_document_ids"]
                    }
                )
                > 1
                else "free_generated_synthetic"
                if row["record_kind"] == "generation"
                and not row["parent_document_ids"]
                or row["record_kind"] == "chat_sft"
                and row.get("generation_id")
                and not row["parent_document_ids"]
                else "source_transformed_synthetic"
            )
            if row["origin"] != expected_origin:
                raise ValueError("lineage origin disagrees with source and transform")
            expected_domains = (
                sorted(document_map[row["record_id"]]["domains"])
                if row["record_kind"] == "document"
                else ["systems_scenarios"]
                if row.get("generator_world_id")
                else sorted(
                    {
                        domain
                        for parent in row["parent_document_ids"]
                        for domain in document_map[parent]["domains"]
                    }
                )
            )
            if (
                sorted(row.get("domains", [])) != expected_domains
                or row["shape"]["attributes"]["source_domains"] != expected_domains
            ):
                raise ValueError("shape source domain attribution mismatch")
            evidence = row["verification"]["evidence"]
            if row["verification"]["status"] == "oracle_verified":
                scenario = scenarios.get(row.get("scenario_id", row["record_id"]))
                if scenario is None:
                    raise ValueError("oracle scenario reference mismatch")
                world = scenario["world_state"]
                generator_id = scenario["generator_id"]
                if generator_id == "pathlib_path_suffix_v1":
                    expected_scenario = _path_scenario(
                        scenario["world_seed"],
                        scenario["scenario_family_id"],
                        scenario["transform_id"],
                    )
                    expected_result = PurePosixPath(world["path"]).suffix
                else:
                    expected_scenario = _scenario(
                        generator_id,
                        scenario["world_seed"],
                        scenario["scenario_family_id"],
                        scenario["template_family_id"],
                        scenario["transform_id"],
                    )
                    expected_result = expected_scenario["oracle_answer"]
                implementation = receipt.get("identity", receipt.get("build_identity"))[
                    "implementation_sha256"
                ]
                if (
                    evidence["oracle_answer"] != scenario["oracle_answer"]
                    or evidence["generator_world_id"] != scenario["generator_world_id"]
                    or evidence["oracle_identity"]
                    != canonical_digest([world, scenario["oracle_answer"]])
                    or evidence["world_state"] != world
                    or scenario["generator_id"].rsplit("_v", 1)[-1]
                    != evidence["oracle_version"]
                    or evidence["oracle_implementation"] != implementation
                    or evidence["interpreter"] != scenario["interpreter"]
                    or evidence["actual_result"] != expected_result
                    or evidence["comparison_status"] != "match"
                    or expected_result != scenario["oracle_answer"]
                    or expected_scenario
                    != {key: value for key, value in scenario.items() if key != "split"}
                    or (
                        evidence.get("receipt") != scenario.get("oracle_receipt")
                        if generator_id != "pathlib_path_suffix_v1"
                        else "receipt" in evidence
                    )
                ):
                    raise ValueError("oracle verification evidence mismatch")
            kind = row["record_kind"]
            shape_id = row["shape"]["id"]
            attributes = row["shape"]["attributes"]
            if kind == "document" and (
                shape_id != "raw_document"
                or row["shape"]
                != shape_for_record(
                    kind,
                    shape_id,
                    domains=row["domains"],
                    parent_document_ids=row["parent_document_ids"],
                )
            ):
                raise ValueError("document shape mismatch")
            if kind == "document":
                if (
                    row["verification"]["status"] != "schema_validated"
                    or evidence.get("schema_id") != "normalized_document_v1"
                ):
                    raise ValueError("document verification classification mismatch")
                continue
            if kind in {"chat_sft", "tool_episode"}:
                record = chats.get(row["record_id"])
                payload = (
                    {
                        key: record[key]
                        for key in ("format_version", "loss_mode", "messages")
                    }
                    if record is not None
                    else None
                )
            else:
                payload = stage_rows.get((row["transform_id"], row["record_id"]))
            source_payload = record if kind in {"chat_sft", "tool_episode"} else payload
            expected_shape = {
                "lexical_candidate": "lexical_inventory",
                "semantic_candidate": "definition",
                "scenario": _scenario_shape(source_payload, "scenario")
                if source_payload is not None
                else None,
                "generation": (source_payload.get("parsed_output") or {}).get(
                    "shape", "direct_qa"
                )
                if source_payload is not None
                else None,
                "tool_episode": "tool_trace",
                "chat_sft": (
                    source_payload.get("semantic_shape")
                    or (
                        "troubleshooting_scenario"
                        if source_payload.get("scenario_id")
                        else "direct_qa"
                    )
                )
                if source_payload is not None
                else None,
            }.get(kind)
            if (
                shape_id != expected_shape
                or attributes["task_family"] != expected_shape
            ):
                raise ValueError("lineage shape classification mismatch")
            if row["shape"] != shape_for_record(
                kind,
                shape_id,
                domains=row["domains"],
                parent_document_ids=row["parent_document_ids"],
                scenario_id=row.get("scenario_id"),
            ):
                raise ValueError("lineage shape attributes mismatch")
            if source_payload is not None:
                evidence_payload = (
                    generations.get(source_payload["generation_id"])
                    if source_payload.get("generation_id")
                    else semantic.get(source_payload["semantic_id"])
                    if source_payload.get("semantic_id")
                    else source_payload
                )
                if (
                    kind == "generation"
                    or kind == "chat_sft"
                    and source_payload.get("generation_id")
                ) and row.get("generator") != evidence_payload.get("generator"):
                    raise ValueError("lineage generator metadata mismatch")
                if (
                    kind != "generation"
                    and not (kind == "chat_sft" and source_payload.get("generation_id"))
                    and "generator" in row
                ):
                    raise ValueError("unexpected lineage generator metadata")
                expected_status = (
                    "oracle_verified"
                    if kind == "scenario" or source_payload.get("scenario_id")
                    else evidence_payload.get("validation_status", "schema_validated")
                )
                if (
                    row["verification"]["status"] != expected_status
                    or row.get("validation_status") != expected_status
                ):
                    raise ValueError(
                        "lineage verification differs from recorded status"
                    )
                if (
                    expected_status == "schema_validated"
                    and evidence.get("schema_id") != f"{kind}_v1"
                ):
                    raise ValueError("lineage schema evidence mismatch")
            if row["verification"]["status"] == "source_entailed":
                expected_answer = (
                    source_payload["messages"][-1]["content"]
                    if kind == "chat_sft"
                    else source_payload["parsed_output"]["answer"]
                    if kind == "generation"
                    else source_payload["value"]
                )
                if evidence.get("answer") != expected_answer:
                    raise ValueError(
                        "source-entailed answer differs from rendered record"
                    )
            if payload is None:
                raise ValueError("lineage payload missing")
            if kind in {"chat_sft", "tool_episode"}:
                actual_rendered = rendered_digest(
                    _v2_document(payload, Path("<corpus-record>"), 1).text, text=True
                )
            else:
                actual_rendered = rendered_digest(payload)
            if actual_rendered != row["rendered_sha256"]:
                raise ValueError("lineage rendered digest mismatch")
            if kind == "generation":
                generation = generations.get(row["record_id"])
                if row["verification"]["status"] == "source_entailed" and (
                    generation["parsed_output"] is None
                    or generation["parsed_output"]["answer"] not in evidence["passage"]
                    or generation["parsed_output"]["citation_id"]
                    != evidence["document_id"]
                ):
                    raise ValueError("generation answer not entailed by citation")
                if generation != payload or canonical_digest(
                    generation["generator"]
                ) != row.get("generator_identity"):
                    raise ValueError("generation identity mismatch")
            elif kind == "scenario":
                scenario = scenarios.get(row["record_id"])
                if scenario != payload or canonical_digest(
                    [scenario["generator_id"]]
                ) != row.get("generator_identity"):
                    raise ValueError("scenario generator identity mismatch")
            elif kind in {"chat_sft", "tool_episode"}:
                if generation_id := row.get("generation_id"):
                    source = generations.get(generation_id)
                    if source is None or source["generator_identity"] != row.get(
                        "generator_identity"
                    ):
                        raise ValueError("chat generation identity mismatch")
                    if source.get("parsed_output") is None or row["verification"][
                        "status"
                    ] != source["validation_status"].replace(
                        "source_grounded", "source_entailed"
                    ):
                        raise ValueError("chat verification differs from generation")
                elif scenario_id := row.get("scenario_id"):
                    source = scenarios.get(scenario_id)
                    if source is None or canonical_digest(
                        [source["generator_id"]]
                    ) != row.get("generator_identity"):
                        raise ValueError("chat scenario identity mismatch")
                elif semantic_id := row.get("semantic_id"):
                    fact = semantic.get(semantic_id)
                    if (
                        fact is None
                        or record.get("semantic_id") != semantic_id
                        or row.get("generator_identity")
                        != canonical_digest(
                            [
                                "semantic_chat_v1",
                                row["transform_id"],
                                record["semantic_shape"],
                            ]
                        )
                        or evidence["document_id"] != fact["evidence_document_id"]
                        or evidence["passage"] != fact["evidence_passage"]
                        or evidence["span"] != fact["evidence_span"]
                        or record["messages"][-1]["content"]
                        not in fact["evidence_passage"]
                    ):
                        raise ValueError("semantic chat generator/evidence mismatch")
                else:
                    raise ValueError("chat missing generator reference")
    for row in rows(lineage_path):
        parents = row["parent_document_ids"]
        try:
            parent_rows = [document_map.metadata(parent) for parent in parents]
        except KeyError:
            raise ValueError("dangling lineage or invalid split") from None
        if row["split"] not in {"train", "validation", "test"} and not (
            row["record_kind"] == "lexical_candidate" and row["split"] == "inventory"
        ):
            raise ValueError("dangling lineage or invalid split")
        if any(
            parent not in document_map
            for parent in row["representative_parent_document_ids"]
        ):
            raise ValueError("invalid representative lineage")
        if row["split"] == "inventory":
            if len({parent["split"] for parent in parent_rows}) < 2:
                raise ValueError("unnecessary cross-split lexical inventory")
        elif any(parent["split"] != row["split"] for parent in parent_rows):
            raise ValueError("cross-split lineage")
        if row["representative_parent_document_ids"] != sorted(
            {parent["representative_id"] for parent in parent_rows}
        ):
            raise ValueError("incorrect duplicate representative lineage")

    def checked_lineage():
        with closing(document_map.metadata_rows()) as metadata:
            for doc in metadata:
                row = lineage_map.get(doc["document_id"])
                if (
                    row is None
                    or row["record_kind"] != "document"
                    or row["split"] != doc["split"]
                    or filtering
                    and classified
                    and row["rendered_sha256"] != doc["content_sha256"]
                ):
                    raise ValueError("document lineage mismatch")
                yield doc

    with closing(checked_lineage()) as documents:
        if filtering:
            if progress is not None:
                progress.start_phase("reviewed_train_selection")
            _verify_reviewed_train_selection(
                root,
                identity,
                minimum,
                source_origins,
                documents,
                members,
                rows,
                row_selection=row_selection,
            )
        else:
            for _ in documents:
                pass
    if not classified:
        chats = row_index(root / "chat/records.jsonl")
    if progress is not None:
        progress.start_phase("reviewed_views")
    for split in ("train", "validation", "test"):
        if not filtering:
            lm = rows(members.member(f"lm/{split}.jsonl"))
            lm_lineage = rows(members.member(f"lm/{split}.lineage.jsonl"))
            for row, link in zip_longest(lm, lm_lineage):
                if row is None or link is None:
                    raise ValueError("LM lineage count mismatch")
                doc = document_map.metadata(link["record_id"])
                if (
                    set(row) != {"text"}
                    or not isinstance(row["text"], str)
                    or not row["text"].strip()
                ):
                    raise ValueError("invalid LM record or lineage")
                digest = hashlib.sha256(row["text"].encode("utf-8")).hexdigest()
                if classified and (
                    link["split"] != split
                    or lineage_map[link["record_id"]]["record_kind"] != "document"
                    or lineage_map[link["record_id"]]["rendered_sha256"] != digest
                ):
                    raise ValueError("LM selected-view lineage mismatch")
                if (
                    doc["content_sha256"] != digest
                    or doc["split"] != split
                    or doc["drop_reason"]
                ):
                    raise ValueError("invalid LM record or lineage")

        chat = rows(root / "chat" / f"{split}.jsonl")
        chat_lineage = rows(root / "chat" / f"{split}.lineage.jsonl")
        for row, link in zip_longest(chat, chat_lineage):
            if row is None or link is None:
                raise ValueError("chat lineage count mismatch")
            record = chats[link["record_id"]]
            if classified and (
                link["split"] != split
                or lineage_map[link["record_id"]]["record_kind"]
                not in {"chat_sft", "tool_episode"}
                or lineage_map[link["record_id"]]["rendered_sha256"]
                != hashlib.sha256(
                    _v2_document(row, Path("<corpus-record>"), 1).text.encode("utf-8")
                ).hexdigest()
            ):
                raise ValueError("chat selected-view lineage mismatch")
            if (
                record["split"] != split
                or lineage_map[link["record_id"]]["split"] != split
                or row
                != {
                    key: record[key]
                    for key in ("format_version", "loss_mode", "messages")
                }
            ):
                raise ValueError("invalid chat record lineage")
        from klab.data.conversations import iter_rendered_conversations

        for _ in iter_rendered_conversations(root / "chat" / f"{split}.jsonl"):
            pass


def _verify_reviewed_train_selection(
    root,
    identity,
    minimum,
    source_origins,
    documents,
    members,
    rows,
    *,
    row_selection=None,
):
    """Match ordered native output to the reviewed document metadata scan."""
    from klab.corpus.provenance import HUMAN_ORIGIN, SOURCE_ORIGIN
    from klab.corpus.train_selection import (
        verify_train_selection_report,
    )

    [transform] = identity["transforms"]
    release = identity["release"]
    stage_sources = set(transform["inputs"]) or source_origins.keys()
    shapes = release.get("include_shapes")
    origins = release.get("include_origins")
    view_sources = {
        source
        for source in stage_sources
        if (shapes is None or "raw_document" in shapes)
        and (
            origins is None
            or (
                HUMAN_ORIGIN
                if source_origins[source] == HUMAN_ORIGIN
                else SOURCE_ORIGIN
            )
            in origins
        )
    }
    available = Counter()
    reasons = row_selection.reasons() if row_selection else {}
    row_exclusions = Counter(dict.fromkeys(reasons.values(), 0))
    quality_sources = row_selection.quality if row_selection else {}
    count = excluded = quality_documents = 0
    with ExitStack() as streams:

        def open_rows(name):
            return streams.enter_context(closing(rows(members.member(name))))

        stage = open_rows(f"stages/{transform['id']}.jsonl")
        views = {
            split: (
                open_rows(f"lm/{split}.jsonl"),
                open_rows(f"lm/{split}.lineage.jsonl"),
            )
            for split in ("train", "validation", "test")
        }
        for doc in documents:
            count += 1
            source = doc["source_id"]
            quality_documents += source in quality_sources
            if doc["drop_reason"] is not None or source not in stage_sources:
                continue
            split = doc["split"]
            if split == "train":
                if minimum is not None and doc["utf8_bytes"] < minimum:
                    excluded += 1
                    continue
                if row_selection is not None and doc["selection_reason"]:
                    row_exclusions[reasons[doc["selection_reason"]]] += 1
                    continue
            link = {"record_id": doc["document_id"], "split": split}
            emitted = next(stage, {})
            text = emitted.get("text")
            if (
                not isinstance(text, str)
                or emitted != {**link, "text": text}
                or hashlib.sha256(text.encode("utf-8")).hexdigest()
                != doc["content_sha256"]
            ):
                raise ValueError(
                    "reviewed TRAIN selection stage differs from verified documents"
                )
            if source not in view_sources:
                continue
            view, lineage = views[split]
            if (
                not text.strip()
                or next(view, None) != {"text": text}
                or next(lineage, None) != link
            ):
                raise ValueError(
                    "reviewed TRAIN selection view differs from verified documents"
                )
            if split == "train":
                for domain in doc["domains"]:
                    available[domain] += doc["utf8_bytes"]
        if next(stage, None) is not None:
            raise ValueError("reviewed TRAIN selection stage includes extra rows")
        for view, lineage in views.values():
            if next(view, None) is not None or next(lineage, None) is not None:
                raise ValueError("reviewed TRAIN selection view includes extra rows")
    verify_train_selection_report(
        _load(root / "report.json"),
        release,
        minimum,
        excluded,
        available,
        count,
        row_selection=row_selection,
        row_exclusions=row_exclusions,
        quality_documents=quality_documents,
    )


def _canonical_lines(path: str, start: int, end: int) -> tuple[int, int]:
    """Count the rows in a range, refusing any line that is not canonical JSON."""
    count = 0
    with Path(path).open("rb") as stream:
        stream.seek(start)
        offset = start
        for line in stream:
            if offset >= end:
                break
            offset += len(line)
            if not line.strip():
                continue
            if canonical_json(json.loads(line)) != line.rstrip(b"\n"):
                raise ValueError("stage receipt does not match output")
            count += 1
    return count, end - start


def _verify_stages(
    root: Path,
    stages: list[dict[str, Any]],
    identity: dict[str, Any],
    inventory: dict[str, Any],
    progress: BuildProgress | None = None,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
) -> None:
    declarations = {spec["id"]: spec for spec in identity["transforms"]}
    if len(stages) != len(declarations) or {stage["id"] for stage in stages} != set(
        declarations
    ):
        raise ValueError("stage receipt inventory mismatch")
    for stage in stages:
        declaration = declarations[stage["id"]]
        if (
            stage["kind"] != declaration["kind"]
            or stage["version"] != declaration["version"]
            or stage["parameters_sha256"] != canonical_digest(declaration["parameters"])
            or stage["inputs"] != declaration["inputs"]
            or stage["implementation_sha256"] != identity["implementation_sha256"]
        ):
            raise ValueError("stage declaration identity mismatch")
        name = f"stages/{stage['id']}.jsonl"
        entry = inventory[name]
        output = shared_member_path(root, name, entry) or _safe(root, name)
        if not output.is_file():
            raise ValueError(f"tampered artifact: {name}")
        generation = range_file_identity(output)
        if generation[2] != entry["size"]:
            raise ValueError(f"tampered artifact: {name}")
        if stage["output_sha256"] != entry["sha256"]:
            raise ValueError("stage receipt does not match output")
        checkpoint = None
        if (
            proof_store is not None
            and verification_mode == "verified_reuse"
            and entry["size"] >= INVENTORY_RECEIPT_MIN_BYTES
        ):
            identity_digest = canonical_digest({"stage": stage, "file": entry})
            if (
                generation[2] >= hash_checkpoints.CHECKPOINT_BYTES
                and proof_store.trusted(output)
                and hash_checkpoints.checkpoint_backend() is not None
            ):
                checkpoint = hash_checkpoints.SemanticCheckpoint(
                    proof_store, output, "canonical-stage", identity_digest
                )
            receipt_first(
                "stage_output",
                output,
                identity_digest,
                [],
                proof_store,
                verification_mode,
                partial(
                    _verify_stage_output,
                    output,
                    stage,
                    generation,
                    progress,
                    checkpoint,
                ),
                partial(progress.update, input_bytes_reused=2 * generation[2])
                if progress is not None
                else lambda: None,
            )
        else:
            _verify_stage_output(output, stage, generation, progress)


def _verify_stage_output(
    output: Path,
    stage: dict[str, Any],
    generation: list[int],
    progress: BuildProgress | None,
    checkpoint: hash_checkpoints.SemanticCheckpoint | None = None,
) -> None:
    """Fold each verified range into the ordered hashes while it is still in cache."""
    total = generation[2]
    with output.open("rb") as stream, ExitStack() as resources:
        state = checkpoint.open(stream) if checkpoint is not None else {}
        size, count = state.get("offset", 0), state.get("rows", 0)
        if not 0 <= size <= total or not 0 <= count <= stage["output_count"]:
            raise ValueError("invalid canonical stage checkpoint")
        if checkpoint is None:
            file_digest, identity_digest = hashlib.sha256(), hashlib.sha256()
        else:
            file_digest = checkpoint.sha256(state.get("file"))
            identity_digest = checkpoint.sha256(state.get("identity"))
        if size:
            if state["file"]["size"] != size:
                raise ValueError("invalid canonical stage hash checkpoint")
            stream.seek(size)
            if progress is not None:
                progress.update(input_bytes_reused=2 * size)
        else:
            identity_digest.update(canonical_json([stage["id"]])[:-1] + b",[")
        next_checkpoint = size + hash_checkpoints.CHECKPOINT_BYTES
        pending: Future | None = None
        hash_thread = None
        if (
            checkpoint is not None
            and total - size >= hash_checkpoints.CHECKPOINT_BYTES
            and worker_count() >= 3
        ):
            try:
                workers = sha_work_plan(operator_cap=worker_count()).workers
            except ValueError:
                workers = 1
            if workers >= 3:
                # Reserve one worker slot for the independent native file hash.
                resources.enter_context(verification_settings(workers=workers - 1))
                hash_thread = resources.enter_context(ThreadPoolExecutor(max_workers=1))

        def consume(result: tuple[int, int]) -> None:
            nonlocal count, size, next_checkpoint, pending
            rows, width = result
            expected_count = count + rows
            end = size + width
            if hash_thread is None:
                while size < end and (line := stream.readline()):
                    file_digest.update(line)
                    size += len(line)
                    if not line.strip():
                        continue
                    if count:
                        identity_digest.update(b",")
                    identity_digest.update(line.rstrip(b"\n"))
                    count += 1
            else:
                while size < end and (
                    block := stream.read(min(4 * 1024**2, end - size))
                ):
                    if not block.endswith(b"\n"):
                        block += stream.readline(end - size - len(block))
                    if pending is not None:
                        pending.result()
                    pending = hash_thread.submit(file_digest.update, block)
                    records = [line for line in block.split(b"\n") if line.strip()]
                    if records:
                        if count:
                            identity_digest.update(b",")
                        identity_digest.update(b",".join(records))
                        count += len(records)
                    size += len(block)
            if size != end or count != expected_count:
                raise ValueError("stage receipt does not match output")
            if (
                checkpoint is not None
                and checkpoint.writable
                and size >= next_checkpoint
            ):
                if pending is not None:
                    pending.result()
                checkpoint.commit(
                    {
                        "offset": size,
                        "rows": count,
                        "file": file_digest.checkpoint(),
                        "identity": identity_digest.checkpoint(),
                    }
                )
                next_checkpoint = size + hash_checkpoints.CHECKPOINT_BYTES
            if progress is not None:
                progress.update(input_bytes=2 * width)

        run_tasks(
            _canonical_lines,
            (
                (str(output), start, end)
                for start, end in chunk_ranges(output, start=size)
            ),
            consume,
            total_bytes=total - size,
            ordered=True,
        )
        if pending is not None:
            pending.result()
    identity_digest.update(b"]]")
    if range_file_identity(output) != generation:
        raise ValueError(f"stage output changed during verification: {output}")
    if (
        size != total
        or file_digest.hexdigest() != stage["output_sha256"]
        or count != stage["output_count"]
        or identity_digest.hexdigest() != stage["output_id"]
    ):
        raise ValueError("stage receipt does not match output")


def _verify_native_outputs(
    path: Path,
    manifest: dict[str, Any],
    identity: dict[str, Any],
    metadata_name: str,
    progress: BuildProgress,
    *,
    proof_store: ProofStore | None,
    verification_mode: VerificationMode,
    checked_shared: dict[Path, list[int]] | None = None,
) -> None:
    """Check file membership, deferring stage checksums to ordered stage replay."""
    metadata = path / metadata_name
    inventory = {
        **manifest["files"],
        metadata_name: {
            "sha256": sha256_file(metadata),
            "size": metadata.stat().st_size,
        },
    }
    stages = manifest["stages"]
    stage_outputs = frozenset(f"stages/{stage['id']}.jsonl" for stage in stages)
    if not stage_outputs <= inventory.keys():
        raise ValueError("stage output missing from artifact inventory")
    _files(
        path,
        inventory,
        progress,
        stage_outputs=stage_outputs,
        checked_shared=checked_shared,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    progress.start_phase(
        "stage_receipts",
        expected_input_bytes=2 * sum(inventory[name]["size"] for name in stage_outputs),
    )
    _verify_stages(
        path,
        stages,
        identity,
        inventory,
        progress,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )


def verify_build(
    path: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
) -> dict[str, Any]:
    """Verify staged build and its pinned snapshots, by receipt when one still holds."""
    path = Path(path).resolve()
    if (released := consumed_release(path)) is not None:
        raise ValueError(
            f"build was frozen in place into release {released}; verify the release"
        )
    with _verification_operation():
        manifest = _load(path / "build.json")
        verified, _ = receipt_first(
            "build",
            path,
            manifest["build_id"],
            list(snapshot_dependencies(path, "build.json")),
            proof_store,
            verification_mode,
            lambda: _verify_build_cold(
                path, proof_store=proof_store, verification_mode=verification_mode
            ),
            lambda: manifest,
        )
        return verified


def _verify_build_cold(
    path: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
) -> dict[str, Any]:
    """Verify all staged outputs and their claimed immutable input snapshots."""
    path = Path(path).resolve()
    manifest = _load(path / "build.json")
    from klab.corpus.completed_preparation import (
        local_scope,
        verify_completed_build,
    )

    if local_scope(manifest) is not None:
        return verify_completed_build(path, manifest)
    if (
        manifest["schema_version"] != 1
        or manifest["build_id"] != path.name
        or canonical_digest(manifest["identity"]) != path.name
    ):
        raise ValueError("invalid build identity")
    if (DOCUMENT_REFERENCES in manifest["files"]) != bool(
        manifest["identity"].get("reference_normalized_documents")
    ):
        raise ValueError("build document overlay differs from its identity")
    if has_span_projection(manifest["files"]) != bool(
        manifest["identity"].get("reference_normalized_spans")
    ):
        raise ValueError("build span placement differs from its identity")
    progress = open_progress(manifest["build_id"], verification_mode=verification_mode)
    _verify_native_outputs(
        path,
        manifest,
        manifest["identity"],
        "build.json",
        progress,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    progress.start_phase("snapshots")
    for snapshot in manifest["snapshots"]:
        receipt = _verified_snapshot(
            path.parent.parent
            / "snapshots"
            / snapshot["source_id"]
            / snapshot["sha256"],
            proof_store=proof_store,
            verification_mode=verification_mode,
            include_retrieval=manifest["identity"]["release"].get("record_admission")
            is not None,
        )
        if receipt["snapshot_sha256"] != snapshot["sha256"]:
            raise ValueError("build snapshot identity mismatch")
    (
        _validate_rows_streaming
        if streaming_verification(manifest["identity"])
        else _validate_rows
    )(
        path,
        proof_store=proof_store,
        verification_mode=verification_mode,
        progress=progress,
    )
    progress.close()
    return manifest


_INLINE_PLACEMENT = ReleasePlacement()


def release_manifest_payload(
    build: dict[str, Any], *, placement: ReleasePlacement = _INLINE_PLACEMENT
) -> dict[str, Any]:
    """Resolve the ordinary freeze payload before computing the release identity."""
    if placement.shared:
        from klab.corpus.preparation_inputs import local_scope

        if local_scope(build) is not None:
            raise ValueError(
                "shared release artifacts require an ordinary Corpus build"
            )
    files = {key: value for key, value in build["files"].items() if key != "build.json"}
    projected_spans = has_span_projection(files)
    if placement.stages:
        for stage in build["stages"]:
            name = f"stages/{stage['id']}.jsonl"
            files[name] = {**files[name], "storage": SHARED_STAGE}
    if placement.documents:
        for name in DOCUMENT_MEMBERS:
            if (name != SPAN_MEMBER or not projected_spans) and (
                name != DOCUMENTS or DOCUMENT_REFERENCES not in files
            ):
                files[name] = {**files[name], "storage": SHARED_DOCUMENT}
    if placement.lm_views:
        for name in LM_VIEW_MEMBERS:
            files[name] = {**files[name], "storage": SHARED_LM_VIEW}
    if placement.normalized_spans and not projected_spans:
        if not build.get("span_partitions") or not streaming_verification(
            build["identity"]
        ):
            raise ValueError(
                "normalized spans require a native build with a span partition inventory"
            )
        files[SPAN_MEMBER] = {
            **files[SPAN_MEMBER],
            "storage": NORMALIZED_SPANS,
            "partitions": build["span_partitions"],
        }
    return {
        "schema_version": 1,
        "corpus_id": build["identity"]["project_id"],
        "build_id": build["build_id"],
        "build_identity": build["identity"],
        "stages": build["stages"],
        "snapshots": build["snapshots"],
        "files": files,
    }


def freeze(
    build_dir: Path,
    work_root: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    reuse_completed_preparation: bool = False,
    share_stage_artifacts: bool = False,
    share_document_artifacts: bool = False,
    reference_normalized_spans: bool = False,
    share_lm_views: bool = False,
) -> Path:
    """Publish a release identity, optionally retaining its completed local payload."""
    build_dir = Path(build_dir).resolve()
    work_root = Path(work_root).resolve()
    placement = ReleasePlacement(
        stages=share_stage_artifacts,
        documents=share_document_artifacts,
        normalized_spans=reference_normalized_spans,
        lm_views=share_lm_views,
    )
    if placement.shared and build_dir.parent.parent.parent != work_root / "corpora":
        raise ValueError(
            "shared release artifacts require a build in the selected work root"
        )
    if reuse_completed_preparation:
        from klab.corpus.completed_release import freeze_retained

        if placement.shared:
            raise ValueError("shared release artifacts require ordinary Corpus freeze")
        return freeze_retained(build_dir, work_root)
    # One operation, so a snapshot authenticated for the build is hashed once.
    with (
        _verification_operation(),
        normalized_retention_lease(work_root),
    ):
        return _freeze(build_dir, work_root, proof_store, verification_mode, placement)


CONSUMED = "consumed.json"


def consumed_release(build_dir: Path) -> str | None:
    """The release a build was frozen into, or None if the build still holds its files."""
    marker = Path(build_dir) / CONSUMED
    return _load(marker)["release_id"] if marker.is_file() else None


def _freeze(
    build_dir: Path,
    work_root: Path,
    proof_store: ProofStore | None,
    verification_mode: VerificationMode,
    placement: ReleasePlacement,
) -> Path:
    """Publish the verified build directory as the release by renaming it.

    The payload is never copied. The build directory is renamed to a hidden
    staging name next to the release, `manifest.json` replaces `build.json`
    there, and one more rename publishes it under the release ID. The build's
    path is left as a small tombstone (its `build.json` and a `consumed.json`
    naming the release): the build is consumed, so its files exist once. A
    freeze that stopped part way finds the staging directory on the next run and
    authenticates it before publication.
    """
    from klab.corpus.preparation_inputs import local_scope
    from klab.corpus.release_receipt import (
        fingerprint,
        freeze_handoff_index,
        record_freeze_handoff,
    )

    releases = Path(work_root) / "corpora" / build_dir.parent.parent.name / "releases"
    staging = releases / f".freezing-{build_dir.name}"
    # Between the first rename and the tombstone the build is only in staging.
    manifest = _load(
        build_dir / "build.json"
        if not staging.exists()
        else _resume_source(staging, build_dir)
    )
    projected_spans = has_span_projection(manifest["files"])
    if projected_spans and build_dir.parents[2] != work_root / "corpora":
        raise ValueError("referenced spans require freeze in the build's work area")
    prospective = (
        release_manifest_payload(manifest, placement=placement)
        if placement.shared
        else None
    )
    if staging.exists():
        return _publish(
            staging,
            build_dir,
            manifest,
            releases,
            proof_store,
            verification_mode=verification_mode,
            verified=False,
            placement=placement,
        )
    if (released := consumed_release(build_dir)) is not None:
        if placement.shared and canonical_digest(prospective) != released:
            raise ValueError("build was already frozen with different shared placement")
        destination = releases / released
        verify_release(
            destination, proof_store=proof_store, verification_mode=verification_mode
        )
        return destination
    verified_sources = (
        {
            name: range_file_identity(build_dir / name)
            for name in shared_members(staging, prospective["files"])
        }
        if prospective is not None
        else None
    )
    before = fingerprint(build_dir, "build.json")
    build = verify_build(
        build_dir, proof_store=proof_store, verification_mode=verification_mode
    )
    release_config = build["identity"]["release"]
    for view in ("lm", "chat"):
        selected = release_config[view]
        if not selected.get("selected", False):
            continue
        for split in selected.get("training_splits", ("train", "validation")):
            if split not in {"train", "validation"}:
                raise ValueError("test split cannot be a training view")
            with (build_dir / view / f"{split}.jsonl").open("rb") as stream:
                if not any(
                    chunk.strip() for chunk in iter(lambda: stream.read(64 * 1024), b"")
                ):
                    raise ValueError(f"selected {view}/{split} training view is empty")
    require_estimated_supply(_load(build_dir / "report.json"))
    payload = release_manifest_payload(build, placement=placement)
    release_id = canonical_digest(payload)
    destination = releases / release_id
    shared_members(destination, payload["files"])
    if destination.exists():
        verify_release(
            destination, proof_store=proof_store, verification_mode=verification_mode
        )
        if _load(destination / "manifest.json") != {
            **payload,
            "release_id": release_id,
        }:
            raise ValueError("existing release has different identity")
        return destination
    parts = span_partitions(destination, payload["files"])
    checked_spans = None
    if parts:
        checked_spans = (
            {
                path: range_file_identity(path)
                for path in (
                    *span_dependencies(parts),
                    *overlay_dependencies(destination, payload["files"]),
                )
            }
            if projected_spans
            else verify_span_projection(parts, payload["files"][SPAN_MEMBER])
        )
    handoff = None
    if (
        proof_store is not None
        and not placement.shared
        and not parts
        and build_dir.parent == releases.parent / "builds"
        and local_scope(build) is None
    ):
        dependencies = list(snapshot_dependencies(build_dir, "build.json"))
        handoff = freeze_handoff_index(build_dir, dependencies)
    # A file written between verifying the build and renaming it would be
    # published unverified; the stat index is what notices.
    if fingerprint(build_dir, "build.json") != before:
        raise ValueError("build changed while it was being verified")
    if handoff is not None:
        assert proof_store is not None
        record_freeze_handoff(proof_store, build_dir, release_id, dependencies, handoff)
    releases.mkdir(parents=True, exist_ok=True)
    from klab.safe_io import rename_noreplace

    rename_noreplace(build_dir, staging)
    return _publish(
        staging,
        build_dir,
        build,
        releases,
        proof_store,
        verification_mode=verification_mode,
        verified=True,
        placement=placement,
        checked_spans=checked_spans,
        verified_sources=verified_sources,
    )


def _publish(
    staging: Path,
    build_dir: Path,
    build: dict[str, Any],
    releases: Path,
    proof_store: ProofStore | None,
    *,
    verification_mode: VerificationMode,
    verified: bool,
    placement: ReleasePlacement,
    checked_spans: dict[Path, list[int]] | None = None,
    verified_sources: dict[str, list[int]] | None = None,
) -> Path:
    """Finish a freeze from the renamed build: tombstone, manifest, one rename.

    `verified` says the staged files are the ones just verified. A resumed freeze
    needs a check of the staging path itself before publishing.
    """
    from klab.corpus.release_receipt import lookup_freeze_handoff, stat_index
    from klab.result_publication import sync_directory
    from klab.safe_io import rename_noreplace

    payload = release_manifest_payload(build, placement=placement)
    release_id = canonical_digest(payload)
    destination = releases / release_id
    if destination.exists():
        raise ValueError(
            f"release {release_id} exists and so does {staging.name}; "
            "the earlier freeze finished, remove the staging directory"
        )
    sealed = canonical_json({**payload, "release_id": release_id}) + b"\n"
    parts = span_partitions(staging, payload["files"])
    shared_placement = placement.shared or bool(parts)
    # Keep a staged manifest visible before any shared payload can be moved.
    # The durable manifest protects the files during subsequent cold replay.
    with (
        release_retention_lease(staging.parents[3])
        if shared_placement
        else nullcontext()
    ):
        tombstone_json = staging / "build.json"
        if tombstone_json.is_file():
            build_dir.mkdir(exist_ok=True)
            if not (build_dir / "build.json").exists():
                _write_durably(build_dir / "build.json", tombstone_json.read_bytes())
        marker = canonical_json({"release_id": release_id}) + b"\n"
        previous_release = consumed_release(build_dir)
        if previous_release is None:
            _write_durably(build_dir / CONSUMED, marker)
        elif previous_release != release_id:
            raise ValueError("retry the staged release with the same freeze options")
        sync_directory(build_dir)
        manifest_path = staging / "manifest.json"
        if manifest_path.is_symlink():
            raise ValueError("symlinked staged release manifest")
        if manifest_path.exists():
            if manifest_path.read_bytes() != sealed:
                raise ValueError("staged release manifest differs from its build")
        else:
            _write_durably(manifest_path, sealed)
        sync_directory(staging)
        sync_directory(releases)
        shared = (
            publish_shared_members(
                staging,
                payload["files"],
                verified=verified,
                proof_store=proof_store,
                verification_mode=verification_mode,
                verified_sources=verified_sources,
            )
            if placement.shared
            else SharedPublication({}, {})
        )
        if parts:
            inline = staging / SPAN_MEMBER
            inline_present = inline.exists()
            projected_spans = has_span_projection(build["files"])
            if inline.is_symlink() or (inline_present and projected_spans):
                raise ValueError("unexpected inline span payload in staging")
            if inline_present:
                checked_spans = checked_spans or verify_span_projection(
                    parts, payload["files"][SPAN_MEMBER]
                )
            elif verified and not projected_spans:
                raise ValueError("verified build is missing its inline span payload")
            if checked_spans:
                if any(
                    range_file_identity(path) != stamp
                    for path, stamp in checked_spans.items()
                ):
                    raise ValueError("normalized inputs changed before publication")
                shared.generations.update(checked_spans)
                shared.checked.update(checked_spans)
            if inline_present:
                inline.unlink()
                sync_directory(staging)
        tombstone_json.unlink(missing_ok=True)
    if not verified:
        # Staging will be renamed, so keep this check out of the operation's
        # memo of releases whose paths must still exist when the call returns.
        staged_path = staging.absolute()
        dependencies = list(snapshot_dependencies(staged_path, "manifest.json"))

        def verified_handoff() -> bool:
            return (
                not shared_placement
                and proof_store is not None
                and lookup_freeze_handoff(
                    proof_store,
                    build_dir,
                    staged_path,
                    release_id,
                    lambda: dependencies,
                )
            )

        _, generation = receipt_first(
            "staged_release",
            staged_path,
            release_id,
            dependencies,
            proof_store,
            verification_mode,
            partial(
                _verify_release_cold,
                staged_path,
                expected_id=release_id,
                proof_store=proof_store,
                verification_mode=verification_mode,
                checked_shared=shared.checked,
            ),
            lambda: None,
            verified_handoff=verified_handoff,
        )
    for entry in sorted(staging.rglob("*"), reverse=True):
        if entry.is_dir():
            sync_directory(entry)
    sync_directory(staging)
    if any(
        range_file_identity(path) != before
        for path, before in shared.generations.items()
    ):
        raise ValueError("shared payload changed before release publication")
    if (
        not verified
        and stat_index([staged_path, *dependencies], strict=False)[0] != generation
    ):
        raise ValueError("staged release changed while it was being verified")
    rename_noreplace(staging, destination)
    sync_directory(releases)
    # The files are the verified build's, unchanged; record that for the release.
    _record_frozen(destination, release_id, proof_store, shared.generations)
    return destination


def _resume_source(staging: Path, build_dir: Path) -> Path:
    """Where an interrupted freeze can still read the build's `build.json`."""
    return (
        staging / "build.json"
        if (staging / "build.json").is_file()
        else build_dir / "build.json"
    )


def _write_durably(path: Path, content: bytes) -> None:
    """Write a file that is either absent or complete, even if the process is killed."""
    partial = path.with_name(f".{path.name}.partial")
    with partial.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    partial.replace(path)


def _record_frozen(
    release: Path,
    release_id: str,
    proof_store: ProofStore | None,
    shared_generations: dict[Path, list[int]],
) -> None:
    """Receipt a release whose files were verified as the build it was renamed from."""
    if proof_store is None:
        return
    from klab.corpus import release_receipt

    release_receipt.record(
        proof_store,
        "release",
        release,
        release_id,
        list(snapshot_dependencies(release, "manifest.json")),
        shared_generations=shared_generations,
    )


def verify_release(
    path: Path,
    *,
    expected_id: str | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode | None = None,
) -> dict[str, Any]:
    """Verify a release, by signed receipt when one still holds and the mode allows.

    A caller passing `verification_mode` decides for itself. Otherwise the
    receipt store chosen by `verification_settings` applies, which is how every
    command that reads a release shares one verification.
    """
    if verification_mode is None:
        ambient = current_settings()
        proof_store, verification_mode = (
            ambient.proof_store,
            ambient.verification_mode,
        )
    path = Path(path).resolve()
    with _verification_operation():
        proofs = _verified_releases.get()
        assert proofs is not None
        if path in proofs:
            return proofs[path].manifest
        manifest = _load(path / "manifest.json")
        identity = manifest["release_id"]
        if identity != _release_location_id(path, manifest, expected_id):
            raise ValueError("release directory identity mismatch")
        manifest, fingerprint = receipt_first(
            "release",
            path,
            identity,
            list(snapshot_dependencies(path, "manifest.json")),
            proof_store,
            verification_mode,
            lambda: _verify_release_cold(
                path,
                expected_id=expected_id,
                proof_store=proof_store,
                verification_mode=verification_mode,
            ),
            lambda: manifest,
        )
        proofs[path] = _VerifiedRelease(manifest, fingerprint)
        return manifest


def _release_location_id(path, manifest, expected_id):
    from klab.corpus.completed_release import in_place

    if expected_id is not None:
        return expected_id
    return manifest["release_id"] if in_place(path, manifest) else path.name


def _verify_release_cold(
    path: Path,
    *,
    expected_id: str | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    checked_shared: dict[Path, list[int]] | None = None,
) -> dict[str, Any]:
    """Verify the complete release including snapshotted source and lineage evidence."""
    path = Path(path).resolve()
    manifest = _load(path / "manifest.json")
    from klab.corpus.completed_preparation import (
        local_scope,
        verify_completed_release,
    )

    if local_scope(manifest) is not None:
        from klab.corpus.completed_release import in_place, verify_retained_release

        manifest = (
            verify_retained_release(path, manifest, expected_id=expected_id)
            if in_place(path, manifest)
            else verify_completed_release(path, manifest, expected_id=expected_id)
        )
        return manifest
    release_id = manifest.get("release_id")
    if release_id != (expected_id or path.name) or len(release_id) != 64:
        raise ValueError("release directory identity mismatch")
    if (
        canonical_digest(
            {key: value for key, value in manifest.items() if key != "release_id"}
        )
        != release_id
    ):
        raise ValueError("release manifest identity mismatch")
    if canonical_digest(manifest["build_identity"]) != manifest["build_id"]:
        raise ValueError("release build identity differs from its build")
    if manifest["build_identity"].get(
        "reference_normalized_spans"
    ) and not has_span_projection(manifest["files"]):
        raise ValueError("release span placement differs from its build identity")
    progress = open_progress(release_id, verification_mode=verification_mode)
    _verify_native_outputs(
        path,
        manifest,
        manifest["build_identity"],
        "manifest.json",
        progress,
        proof_store=proof_store,
        verification_mode=verification_mode,
        checked_shared=checked_shared,
    )
    progress.start_phase("snapshots")
    for snapshot in manifest["snapshots"]:
        receipt = _verified_snapshot(
            path.parent.parent
            / "snapshots"
            / snapshot["source_id"]
            / snapshot["sha256"],
            proof_store=proof_store,
            verification_mode=verification_mode,
            include_retrieval=manifest["build_identity"]["release"].get(
                "record_admission"
            )
            is not None,
        )
        if receipt["snapshot_sha256"] != snapshot["sha256"]:
            raise ValueError("release snapshot identity mismatch")
    (
        _validate_rows_streaming
        if streaming_verification(manifest["build_identity"])
        else _validate_rows
    )(
        path,
        proof_store=proof_store,
        verification_mode=verification_mode,
        progress=progress,
    )
    progress.close()
    return manifest


def describe(
    path: Path, *, tokenizer: Path | None = None, mixture: Path | None = None
) -> dict[str, Any]:
    if mixture is not None and tokenizer is None:
        raise ValueError("--mixture needs --tokenizer to count tokens")
    with open_release(path) as release:
        bound = (
            MeasurementTokenizer.from_path(tokenizer) if tokenizer is not None else None
        )
        result = _describe_verified(release, bound, mixture)
        if bound is not None:
            bound.require_unchanged()
        return result


def _description_measurements(
    release: ReleaseReader, tokenizer: MeasurementTokenizer | None
) -> dict[str, Any]:
    settings = current_settings()
    store = settings.proof_store
    base = store.root / "cache" if store is not None else settings.scratch_dir
    cache = (
        base / "describe" / release.manifest["release_id"] if base is not None else None
    )

    def measure() -> dict[str, Any]:
        from klab.corpus.measurement import measure_source_rights, measure_views

        return {
            "views": measure_views(
                release,
                tokenizer,
                release_spec=release.manifest["build_identity"]["release"],
                cache=cache,
            ),
            "rights": measure_source_rights(release, tokenizer, cache=cache)
            if tokenizer is not None
            else None,
        }

    if cache is None:
        return measure()
    inputs = {
        "release_id": release.manifest["release_id"],
        "tokenizer": tokenizer.identity() if tokenizer is not None else None,
        "implementation": verifier_digest("release"),
    }
    stages = StageStore(cache)
    locks = cache / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{stages.key(inputs)}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        data = bytearray()
        if (
            stages.verified(
                "description", inputs, hash_chunks={"measurement.json": data.extend}
            )
            is not None
        ):
            if settings.echo is not None:
                print("describe: reused completed measurement", file=settings.echo)
            return json.loads(data)
        del data
        with stages.build("description", inputs) as (staging, _):
            from klab.corpus.build_outputs import write_json

            value = measure()
            write_json(staging / "measurement.json", value)
            if tokenizer is not None:
                tokenizer.require_unchanged()
            release.require_unchanged()
        return value


def _describe_verified(
    release: ReleaseReader,
    tokenizer: MeasurementTokenizer | None,
    mixture: Path | None,
) -> dict[str, Any]:
    report = _load(release.member("report.json"))
    completed = _description_measurements(release, tokenizer)
    measured, counted = completed["views"], completed["rights"]
    if counted is not None:
        rights = report["rights"]
        report = {
            **report,
            "rights": {
                **rights,
                "training_eligibility": {
                    state: {
                        **info,
                        "training_documents": counted[state]["documents"],
                        "source_tokens": counted[state]["source_tokens"],
                        "token_count_reason": (
                            None
                            if counted[state]["source_tokens"] is not None
                            else "not_eligible_for_training"
                        ),
                    }
                    for state, info in rights["training_eligibility"].items()
                },
            },
        }
    result = {
        "release_id": release.manifest["release_id"],
        "report": report,
        "measurement": measured,
    }
    if tokenizer is not None:
        result["tokenizer_sha256"] = measured["tokenizer_sha256"]
        result["token_totals"] = {
            f"{view}/{split}": item["actual_tokens"]
            for view, splits in measured["views"].items()
            for split, item in splits.items()
        }
    if mixture is not None:
        from klab.corpus.quota import require_supply, template_requirements

        quotas, exposures = template_requirements(mixture)
        domains = measured["views"]["lm"]["train"]["dimensions"]["source_domain"]
        require_supply(
            # The mixture writer schedules one EOS target per retained record.
            {
                stratum: row["actual_tokens"] + row["records"]
                for stratum, row in domains.items()
            },
            quotas,
            exposures,
        )
    return result


@dataclass(frozen=True)
class ReleaseMembers:
    """Map logical Corpus member names through a release manifest."""

    root: Path
    manifest: dict[str, Any]

    def member(self, name: str) -> Path:
        if name not in self.manifest["files"]:
            raise ValueError(f"release does not declare member: {name}")
        entry = self.manifest["files"][name]
        if name == SPAN_MEMBER and entry.get("storage") == NORMALIZED_SPANS:
            raise ValueError("referenced spans have multiple backing files")
        return shared_member_path(self.root, name, entry) or _safe(self.root, name)

    def member_paths(self, name: str) -> tuple[Path, ...]:
        if name == DOCUMENTS:
            return (
                self.member(name),
                *overlay_dependencies(self.root, self.manifest["files"]),
                *(
                    (self.member(DOCUMENT_REFERENCES),)
                    if DOCUMENT_REFERENCES in self.manifest["files"]
                    else ()
                ),
            )
        if name == SPAN_MEMBER:
            parts = span_partitions(self.root, self.manifest["files"])
            if parts:
                return tuple(part.spans for part in parts)
        return (self.member(name),)

    def rows(
        self, name: str, *, document_text: bool = True
    ) -> Iterator[dict[str, Any]]:
        if name == DOCUMENTS and DOCUMENT_REFERENCES in self.manifest["files"]:
            path = self.member(name)
            if document_text:
                yield from (
                    row for row, _, _ in document_range(path, 0, path.stat().st_size)
                )
            else:
                yield from iter_rows(path)
            return
        for path in self.member_paths(name):
            yield from iter_rows(path)


@dataclass(frozen=True)
class ReleaseReader(ReleaseMembers):
    """Logical release members bound to the generation verified in this operation."""

    generation: str

    def require_unchanged(self) -> None:
        """Check the verified generation before publishing a dependent artifact."""
        from klab.corpus.release_receipt import fingerprint

        if fingerprint(self.root) != self.generation:
            raise ValueError("release changed after verification")


@contextmanager
def open_release(
    path: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode | None = None,
) -> Iterator[ReleaseReader]:
    """Verify once and check that the inspected release generation stays stable."""
    root = Path(path).resolve()
    with _verification_operation():
        manifest = verify_release(
            root, proof_store=proof_store, verification_mode=verification_mode
        )
        proofs = _verified_releases.get()
        assert proofs is not None
        yield ReleaseReader(root, manifest, proofs[root].fingerprint)


def resolve_release_reference(value: str, work_root: Path) -> Path:
    """Resolve a directory or a full Corpus release reference to its location."""
    if "@" in value and not Path(value).exists():
        corpus_id, digest = value.split("@", 1)
        if not re.fullmatch(r"[a-z][a-z0-9_-]*", corpus_id) or not re.fullmatch(
            r"[0-9a-f]{64}", digest
        ):
            raise ValueError("release reference must be <corpus-id>@<full-sha256>")
        return work_root / "corpora" / corpus_id / "releases" / digest
    return Path(value).resolve()


def sources(path: Path) -> dict[str, Any]:
    with open_release(path) as release:
        return {"sources": _load(release.member("sources.json"))}


def audit(path: Path) -> dict[str, Any]:
    with open_release(path) as release:
        return _load(release.member("audit.json"))


def _parent_domain_index(release: ReleaseReader, stack: ExitStack):
    """Spill only document IDs and domains when lineage needs supplementary domains."""
    from klab.corpus.row_index import RowIndex

    temporary = Path(
        stack.enter_context(
            tempfile.TemporaryDirectory(prefix="sample-domains-", dir=scratch_root())
        )
    )
    db = stack.enter_context(closing(sqlite3.connect(temporary / "domains.sqlite")))
    db.execute("PRAGMA cache_size=-4096")
    return RowIndex(
        db,
        (
            {"id": row["document_id"], "domains": row["domains"]}
            for row in release.rows(DOCUMENTS, document_text=False)
        ),
        lambda row: row["id"],
    )


def sample(
    path: Path,
    *,
    domain: str | None = None,
    kind: str | None = None,
    status: str | None = None,
    limit: int = 10,
) -> dict[str, Any]:
    if limit < 0 or limit > 1000:
        raise ValueError("sample limit must be between 0 and 1000")
    kinds = {"chat_sft", "tool_episode"} if kind == "chat" else {kind}
    result: list[dict[str, Any]] = []
    with open_release(path) as release, ExitStack() as stack:
        if limit == 0:
            return {"records": result}
        parent_domains = None
        for row in release.rows("lineage.jsonl"):
            if kind and row["record_kind"] not in kinds:
                continue
            if status and row.get("validation_status") != status:
                continue
            domains = set(row.get("domains", []))
            parents = row["parent_document_ids"]
            # Classified lineage pins its parent domain union. Generated worlds
            # pin their own domain and can also need source domains for inspection.
            if parents and ("origin" not in row or row.get("generator_world_id")):
                if parent_domains is None:
                    parent_domains = _parent_domain_index(release, stack)
                for parent in parents:
                    domains.update(parent_domains[parent]["domains"])
            if domain and domain not in domains:
                continue
            result.append({**row, "domains": sorted(domains)})
            if len(result) >= limit:
                break
        return {"records": result}


def review(path: Path, **filters: Any) -> dict[str, Any]:
    return sample(path, **filters)


def _find_rows(
    release: ReleaseReader, name: str, field: str, wanted: set[str]
) -> dict[str, dict[str, Any]]:
    found = {}
    with ExitStack() as stack:
        text = (
            stack.enter_context(DocumentText(release.member(name)))
            if name == DOCUMENTS
            else None
        )
        for row in release.rows(name, document_text=False):
            key = row[field]
            if key in wanted:
                found[key] = text.hydrate(row) if text else row
                if len(found) == len(wanted):
                    return found
    return found


def lineage(path: Path, record_id: str) -> dict[str, Any]:
    with open_release(path) as release:
        row = _find_rows(release, "lineage.jsonl", "record_id", {record_id}).get(
            record_id
        )
        if row is None:
            raise ValueError(f"unknown record ID: {record_id}")
        parents = []
        if wanted := set(row["parent_document_ids"]):
            documents = _find_rows(release, "documents.jsonl", "document_id", wanted)
            spans = _find_rows(release, "spans.jsonl", "record_id", wanted)
            sources_map = {
                item["id"]: item for item in _load(release.member("sources.json"))
            }
            parents = [
                {
                    "document": documents[key],
                    "span": spans[key],
                    "source": sources_map[documents[key]["source_id"]],
                }
                for key in row["parent_document_ids"]
            ]
        result = {"lineage": row, "parents": parents}
        if scenario_id := row.get("scenario_id"):
            result["scenario"] = _find_rows(
                release, "scenarios.jsonl", "scenario_id", {scenario_id}
            )[scenario_id]
        if generation_id := row.get("generation_id"):
            result["generation"] = _find_rows(
                release, "generations.jsonl", "record_id", {generation_id}
            )[generation_id]
        return result


def consumers(path: Path, runs_dir: Path) -> dict[str, Any]:
    manifest = verify_release(path)
    release = Path(path)
    result = []
    from klab.training.manifest import read_manifest

    evidence = ("manifest.json", "report.json", "license-report.json", "audit.json")
    for run_manifest in sorted(Path(runs_dir).rglob("manifest.json")):
        if run_manifest.parent.name == "corpus":
            continue
        run = run_manifest.parent
        try:
            record = read_manifest(run_manifest)
            dataset = record["effective_config"]["dataset"]
            if dataset.get("revision") != manifest["release_id"]:
                continue
            inventory = {item["relative_path"]: item for item in record["artifacts"]}
            for name in (*evidence, "export.json"):
                relative = f"corpus/{name}"
                artifact = inventory[relative]
                owned = _safe(run, relative)
                if (
                    owned.stat().st_size != artifact["size_bytes"]
                    or sha256_file(owned) != artifact["sha256"]
                ):
                    raise ValueError("tampered run evidence artifact")
                if name != "export.json" and sha256_file(owned) != sha256_file(
                    release / name
                ):
                    raise ValueError("run corpus evidence does not match release")
            export = _load(run / "corpus/export.json")
            if export.get("release_id") != manifest["release_id"]:
                raise ValueError("run export release mismatch")
            checkpoints = [
                {"path": str(file.relative_to(run)), "sha256": sha256_file(file)}
                for file in sorted((run / "checkpoints").rglob("manifest.json"))
            ]
            result.append(
                {
                    "run_id": record["run_id"],
                    "run_path": str(run),
                    "checkpoints": checkpoints,
                }
            )
        except OSError, ValueError, KeyError, TypeError:
            continue
    return {"release_id": manifest["release_id"], "consumers": result}
