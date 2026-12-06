"""Read authenticated native preparation offsets for additive mixtures.

This consumes executed split/build checkpoints, rather than reconstructing an
index by reading every old document body. It never creates a historical proof.
"""

from __future__ import annotations

import hashlib
import heapq
import itertools
import json
import mmap
import os
import re
import sqlite3
import struct
import threading
from collections import OrderedDict
from contextlib import ExitStack, closing
from pathlib import Path

from klab.canonical import canonical_digest
from klab.corpus.admission_inspection_cache import (
    InspectionCache,
    capture,
    unchanged,
)
from klab.corpus.build_stages import implementation_digests
from klab.corpus.completed_preparation import completed_build_producer
from klab.corpus.completed_release import verify_retained_release
from klab.corpus.jsonl_records import records_from_path
from klab.corpus.mixture_index import MAX_ROW_BYTES, MixtureIndex, document_rank
from klab.corpus.release import ReleaseMembers
from klab.corpus.split_runs import (
    SplitStages,
    checkpoint_stamp,
    external_sort,
    rows,
    write_rows,
)
from klab.corpus.train_selection import (
    minimum_train_bytes,
    train_row_selection,
    train_selection_options_match,
)
from klab.verification_proofs import read_trusted_small as _small

_DOCUMENT_ID = re.compile(r"[0-9a-f]{64}")


def _phase(
    root,
    stage_root,
    name,
    *,
    expected_producer,
):
    """Authenticate the latest live phase and its original signed binding."""
    root, stage_root = Path(root), Path(stage_root)
    if not stage_root.is_relative_to(root) or not stage_root.is_dir():
        raise ValueError("retained mixture stage is outside the work root")
    previous, active = None, {}
    for path in sorted(stage_root.glob("completion-*.json")):
        event = json.loads(_small(path, root))
        body = event["record"]
        if (
            event["sha256"] != canonical_digest(body)
            or body["previous"] != previous
            or body["request"] != stage_root.name
        ):
            raise ValueError("retained mixture completion chain differs")
        phase = body["phase"]
        if phase in active:
            for key in list(active)[list(active).index(phase) :]:
                del active[key]
        active[phase] = (event, path)
        previous = event["sha256"]
    if name not in active:
        raise ValueError(f"retained mixture phase unavailable: {name}")
    event, completion_path = active[name]
    payload = event["record"]["result"]
    request = {"request": stage_root.name, "completion": event["sha256"]}
    cache = InspectionCache(root)
    if cache.proofs is None:
        raise ValueError("retained mixture proof store unavailable")
    cache.directory = stage_root / "sealed"
    cache.authority = {
        **cache.authority,
        "streaming_producer": completed_build_producer(),
    }
    cache_path = cache.entry_path("split-phase", request)
    raw = _small(cache_path, root)
    value = json.loads(raw)
    if set(value) != {"dependencies", "payload"} or value["payload"] != payload:
        raise ValueError("retained mixture phase cache differs")
    paths = value["dependencies"]
    if not isinstance(paths, list) or any(
        not isinstance(p, str)
        or not Path(p).is_absolute()
        or ".." in Path(p).parts
        or not Path(p).is_relative_to(root)
        for p in paths
    ):
        raise ValueError("unsafe retained mixture dependencies")
    dependencies = capture(paths)
    binding = cache.entry_binding(cache_path, raw, request, dependencies)
    proof_path = cache.proofs.receipt_path(binding)
    old_raw = _small(proof_path, root, private=True)
    saved = json.loads(old_raw)["proof"]["binding"]
    if not cache.proofs.lookup_recorded_execution(saved):
        raise ValueError("retained mixture historical proof invalid")
    before, after = saved["upstream_identities"], binding["upstream_identities"]
    producer = before["authority"].get("streaming_producer")
    if (
        not producer
        or (expected_producer is not None and producer != expected_producer)
        or before.get("mutable_dependencies", {})
        or after.get("mutable_dependencies", {})
    ):
        raise ValueError("retained mixture producer changed")
    normalized = {
        **binding,
        "upstream_identities": {**after, "authority": before["authority"]},
    }
    if "mutable_dependencies" not in before:
        normalized["upstream_identities"].pop("mutable_dependencies", None)
    normalized["manifest_inventory_sha256"] = canonical_digest(
        normalized["upstream_identities"]
    )
    if normalized != saved:
        raise ValueError("retained mixture semantic binding differs")
    allowed_roots = [stage_root]
    if name in {
        "build-frozen-family-bindings",
        "build-duplicate-keys",
        "build-deduplicate",
    }:
        scoped = stage_root.parents[1] / "build-row-stages"
        allowed_roots.append(scoped / name)
        if name == "build-frozen-family-bindings":
            # The family join keeps the ordinal IDs from split assignment.
            allowed_roots.append(scoped / "build-join-splits")
    for item in payload["files"]:
        path = Path(item["path"])
        if (
            ".." in path.parts
            or not any(path.is_relative_to(directory) for directory in allowed_roots)
            or checkpoint_stamp(path) != item["stamp"]
        ):
            raise ValueError("retained mixture stage output changed")
    unchanged(dependencies)
    evidence = {
        "completion_sha256": event["sha256"],
        "historical_proof_sha256": hashlib.sha256(old_raw).hexdigest(),
        "completion_path": str(completion_path),
        "cache_path": str(cache_path),
        "proof_path": str(cache.proofs.receipt_path(binding)),
    }
    return payload, evidence


def prepared_release(root, release):
    """Resolve executed reference and source offsets for one retained release."""
    root, release = Path(root).resolve(strict=True), Path(release).resolve(strict=True)
    if not release.is_relative_to(root):
        raise ValueError("retained mixture release escapes work root")
    manifest = verify_retained_release(release)
    identity = manifest["build_identity"]
    members = ReleaseMembers(release, manifest)
    report = json.loads(members.member("report.json").read_bytes())
    minimum = minimum_train_bytes(identity["transforms"])
    row_selection = train_row_selection(identity["transforms"])
    view_count = report["view_counts"]["lm"]["train"]
    selection = None
    if minimum is None and row_selection is None:
        if view_count != report["split_counts"]["train"]:
            raise ValueError(
                "additive release TRAIN view does not cover its kept TRAIN documents"
            )
    else:
        recorded = report["train_selection"]
        if (
            not train_selection_options_match(recorded, minimum, row_selection)
            or recorded["source_render_ids"]
            != identity["completed_preparation"]["source_stage_ids"]
        ):
            raise ValueError("retained TRAIN selection evidence differs from its build")
        name = "lm/train.lineage.jsonl"
        selection = {
            "path": str(members.member(name)),
            "sha256": manifest["files"][name]["sha256"],
            "rows": view_count,
        }
    request = identity["completed_preparation"]["request"]
    workspace = release.parent.parent
    stage_root = workspace / "build-stages" / canonical_digest(request)
    refs, refs_proof = _phase(
        root,
        stage_root,
        "build-frozen-family-bindings",
        expected_producer=request["producer"],
    )
    dedupe, dedupe_proof = _phase(
        root, stage_root, "build-deduplicate", expected_producer=request["producer"]
    )
    origins, origins_proof = _phase(
        root, stage_root, "build-duplicate-keys", expected_producer=request["producer"]
    )
    sources, source_proofs = [], {}
    for source_id in sorted(identity["lock"]):
        source_root = workspace / "source-build-stages" / source_id
        stage_ids = identity["completed_preparation"].get("source_stage_ids")
        if stage_ids is None:
            # Historical receipts precede exact stage selectors. Retain their
            # original unambiguous selection and global admission binding.
            events = list(source_root.glob("*/completion-*.json"))
        else:
            stage_id = stage_ids.get(source_id)
            if not isinstance(stage_id, str) or not re.fullmatch(
                "[0-9a-f]{64}", stage_id
            ):
                raise ValueError("invalid retained source render identity")
            events = list((source_root / stage_id).glob("completion-*.json"))
        if len(events) != 1:
            raise ValueError("retained source render is missing or ambiguous")
        payload, proof = _phase(
            root,
            events[0].parent,
            "native-shard-render",
            # Exact stage IDs were committed in the authenticated build identity.
            # Their digests bind the source producer even when it is narrower.
            expected_producer=request["producer"] if stage_ids is None else None,
        )
        prepared = Path(payload["prepared"])
        receipt = json.loads(_small(prepared / "receipt.json", root))
        row = receipt["identity"]
        provenance = row if stage_ids is None else receipt["provenance"]
        if (
            stage_ids is None
            and row["admission_sha256"]
            != identity["release"]["record_admission"]["sha256"]
        ):
            raise ValueError("retained source admission identity differs")
        if (
            row["source_id"] != source_id
            or provenance["build_id"] != events[0].parent.name
            or row["snapshot_sha256"] != identity["lock"][source_id]["snapshot_sha256"]
        ):
            raise ValueError("retained source render identity differs")
        docs = prepared / "docs.jsonl"
        if not any(item["path"] == str(docs) for item in payload["files"]):
            raise ValueError("retained source document output unavailable")
        sources.append(str(docs))
        source_proofs[source_id] = proof
    return {
        "release_id": manifest["release_id"],
        "release_path": str(release),
        "manifest": manifest,
        "references": refs["references"],
        "documents": refs["documents"],
        "parents": dedupe["parents"],
        "origins": origins["origins"],
        "selection": selection,
        "sources": sources,
        "source_ids": sorted(identity["lock"]),
        "evidence": {
            "references": refs_proof,
            "deduplication": dedupe_proof,
            "origins": origins_proof,
            "sources": source_proofs,
        },
    }


def verify_additive_anchor(base, delta):
    """Require the delta split to have been built against this prior release."""
    if base["release_id"] == delta["release_id"]:
        raise ValueError("additive release duplicates its base")
    inputs = delta["manifest"]["build_identity"]["completed_preparation"]["request"][
        "inputs"
    ]
    matches = []
    for name in inputs:
        if not name.endswith(".receipt.json"):
            continue
        path = Path(name)
        if path.is_file() and path.stat().st_size <= 4 * 1024**2:
            before = capture([path])
            if before.get(name) != inputs[name]:
                raise ValueError("additive split receipt fingerprint differs")
            receipt = json.loads(path.read_bytes())
            unchanged(before)
            if receipt.get("prior_family_inventory"):
                matches.append((path, receipt["prior_family_inventory"]))
    if len(matches) != 1:
        raise ValueError("additive release lacks a unique prior split binding")
    path, prior = matches[0]
    if (
        prior.get("release_id") != base["release_id"]
        or prior.get("inventory_sha256")
        != base["manifest"]["files"]["family-inventory.jsonl"]["sha256"]
    ):
        raise ValueError("additive release prior split differs from base")
    return {
        "release_id": delta["release_id"],
        "split_receipt": str(path),
        "prior": prior,
    }


def _cross_release_isolation(directory, cohorts):
    """Merge signed duplicate-key indexes; refuse cross-release conflicts."""

    def tagged(index, path):
        for row in rows(path):
            if len(row) != 6 or row[0] not in (0, 1):
                raise ValueError("invalid retained duplicate-key row")
            yield (row[0], row[1], index, row[4], row[5])

    streams = [tagged(i, cohort["origins"]) for i, cohort in enumerate(cohorts)]
    merged = heapq.merge(*streams, key=lambda row: row[:2])
    overlaps = 0
    for (method, _key), values in itertools.groupby(merged, key=lambda row: row[:2]):
        owners, splits = set(), set()
        first_signature, incompatible = None, False
        for _, _, owner, split, signature in values:
            if split not in {"train", "validation", "test"}:
                raise ValueError("invalid retained duplicate-key split")
            owners.add(owner)
            splits.add(split)
            if method == 1:
                if first_signature is None:
                    first_signature = signature
                elif signature != first_signature:
                    incompatible = True
        if len(owners) < 2:
            continue
        if len(splits) != 1:
            raise ValueError("cross-release exact text overlaps different splits")
        if incompatible:
            raise ValueError("cross-release duplicate text has incompatible rights")
        overlaps += 1
    item = write_rows(
        directory / "cross-release-isolation.jsonl", [{"overlaps": overlaps}]
    )
    return {"files": [item], "overlaps": overlaps}


def _selected_train_ids(selection):
    """Stream the manifest-bound LM selection without reading its text payload."""
    previous, count = "", 0
    source = records_from_path(
        Path(selection["path"]),
        max_record_bytes=4096,
        expected_sha256=selection["sha256"],
    )
    with closing(source):
        for record in source:
            row = record.value
            doc_id = row.get("record_id") if isinstance(row, dict) else None
            if (
                not isinstance(doc_id, str)
                or not _DOCUMENT_ID.fullmatch(doc_id)
                or set(row) != {"record_id", "split"}
                or row["split"] != "train"
                or doc_id <= previous
            ):
                raise ValueError("invalid or unordered retained TRAIN selection")
            previous = doc_id
            count += 1
            yield doc_id
    if count != selection["rows"]:
        raise ValueError("retained TRAIN selection count differs from its release")


def _ranked(directory, cohorts, seed, strata, order_policy=None):
    """Sort kept TRAIN offsets from prior native metadata, not document bodies."""

    def candidates():
        for cohort_index, cohort in enumerate(cohorts):
            count = cohort["documents"]
            with ExitStack() as stack:
                stream = stack.enter_context(Path(cohort["parents"]).open("rb"))
                if Path(cohort["parents"]).stat().st_size != count * 8:
                    raise ValueError("retained deduplication index size differs")
                selection = cohort.get("selection")
                selected = (
                    stack.enter_context(closing(_selected_train_ids(selection)))
                    if selection is not None
                    else None
                )
                wanted = next(selected, None) if selected is not None else None
                if not count:
                    if wanted is not None:
                        raise ValueError(
                            "retained TRAIN selection lacks a kept reference"
                        )
                    continue
                with mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as parents:
                    seen = 0
                    for ordinal, row in enumerate(rows(cohort["references"])):
                        if len(row) != 13 or ordinal >= count:
                            raise ValueError("invalid retained mixture reference")
                        seen += 1
                        current = ordinal
                        while (
                            parent := struct.unpack_from("<Q", parents, current * 8)[0]
                        ) != current:
                            if parent >= current:
                                raise ValueError(
                                    "invalid retained deduplication parent"
                                )
                            current = parent
                        if current != ordinal or row[8] or row[4] != "train":
                            continue
                        doc_id = row[0]
                        if selected is not None:
                            if wanted is None or doc_id < wanted:
                                continue
                            if doc_id != wanted:
                                raise ValueError(
                                    "retained TRAIN selection lacks a kept reference"
                                )
                            wanted = next(selected, None)
                        shard = row[1]
                        if type(shard) is not int or not 0 <= shard < len(
                            cohort["sources"]
                        ):
                            raise ValueError("retained source index differs")
                        stratum, family = row[12], row[11]
                        source_id = cohort["source_ids"][shard]
                        if strata.get(source_id) != stratum or stratum not in row[10]:
                            raise ValueError("retained source stratum differs")
                        yield [
                            stratum,
                            document_rank(seed, stratum, family, doc_id, order_policy),
                            doc_id,
                            cohort_index,
                            shard,
                            row[2],
                            row[3],
                            row[6],
                            family,
                            source_id,
                        ]
                    if seen != count:
                        raise ValueError("retained reference count differs")
                    if wanted is not None:
                        raise ValueError(
                            "retained TRAIN selection lacks a kept reference"
                        )

    ordered = external_sort(candidates(), directory / "ranked")
    return {"files": [ordered], "ranked": ordered["path"], "rows": ordered["rows"]}


class RetainedMixtureIndex(MixtureIndex):
    """Use signed source offsets and a bounded file-handle cache."""

    def cached_document(self, doc_id, source, content):
        # Ranked references do not carry per-record rights. A content-cache hit
        # from another document cannot authorize this record: read and check it.
        return None

    def candidate_bytes(self, source_bytes, content):
        return source_bytes

    def __init__(self, scratch, work_root, cohorts, seed, strata, order_policy=None):
        if not 1 <= len(cohorts) <= 2:
            raise ValueError("at most one additional release is supported")
        self.work_root = Path(work_root)
        self.cohorts = cohorts
        self.handles = OrderedDict()
        self.handle_lock = threading.Lock()
        total_sources = sum(len(cohort["sources"]) for cohort in cohorts)
        if not total_sources:
            raise ValueError("retained mixture has no source renders")
        try:
            import resource

            limit = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
            available = (
                total_sources if limit == resource.RLIM_INFINITY else max(1, limit - 64)
            )
        except ImportError, OSError, ValueError:
            available = 64
        self.handle_limit = min(total_sources, available, 64)
        paths = []
        for cohort in cohorts:
            paths.extend(
                [
                    cohort["references"],
                    cohort["parents"],
                    cohort["origins"],
                    *cohort["sources"],
                ]
            )
            if selection := cohort.get("selection"):
                paths.append(selection["path"])
            if "release_path" in cohort:
                release = Path(cohort["release_path"])
                members = ReleaseMembers(release, cohort["manifest"])
                paths.extend(
                    [
                        release / "manifest.json",
                        release / "release-publication.json",
                        members.member("sources.json"),
                        members.member("report.json"),
                    ]
                )
            if cohort.get("anchor"):
                paths.append(cohort["anchor"]["split_receipt"])
            proofs = cohort["evidence"]
            for proof in [
                proofs["references"],
                proofs["deduplication"],
                proofs["origins"],
                *proofs["sources"].values(),
            ]:
                paths.extend([proof["completion_path"], proof["cache_path"]])
                if proof.get("proof_path"):
                    paths.append(proof["proof_path"])
        self.dependencies = capture(paths)
        request = {
            "producer": implementation_digests(
                "retained_mixture.py", "split_runs.py", "mixture.py", "jsonl_records.py"
            ),
            "releases": [cohort["release_id"] for cohort in cohorts],
            "evidence": [cohort["evidence"] for cohort in cohorts],
            "seed": seed,
            "order_policy": order_policy,
            "source_strata": strata,
            "inputs": self.dependencies,
        }
        stages = SplitStages(
            self.work_root
            / "corpora"
            / cohorts[0]["manifest"]["corpus_id"]
            / "mixture-reference-stages",
            request,
            work_root=self.work_root,
        )
        if stages.cache.proofs is None or not stages.cache.writable:
            raise ValueError(
                "retained mixture references require native completion storage"
            )
        isolation = stages.phase(
            "cross-release-isolation", lambda d: _cross_release_isolation(d, cohorts)
        )
        result = stages.phase(
            "ranked-train-references",
            lambda d: _ranked(d, cohorts, seed, strata, order_policy),
        )
        self.ranked = result["ranked"]
        self.records = iter(rows(self.ranked))
        self.current = next(self.records, None)
        self.reference_evidence = {
            "request_sha256": stages.identity,
            "reused": "ranked-train-references" in stages.reused,
            "cross_release_overlaps": isolation["overlaps"],
        }
        self.tokens = (Path(scratch) / "encoded.jsonl").open("xb+")
        try:
            self.db = sqlite3.connect(Path(scratch) / "mixture.sqlite")
            self.db.executescript("""
            PRAGMA cache_size=-4096;
            PRAGMA temp_store=FILE;
            PRAGMA journal_mode=OFF;
            CREATE TABLE encoded(ordinal INTEGER PRIMARY KEY, offset INTEGER,
                family TEXT, stratum TEXT);
            CREATE TABLE seen(content TEXT PRIMARY KEY);
            CREATE INDEX encoded_order ON encoded(stratum,ordinal);
            CREATE INDEX encoded_families ON encoded(stratum,family);
            """)
        except BaseException:
            if hasattr(self, "db"):
                self.db.close()
            self.tokens.close()
            self.records.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.records.close()
        for handle in self.handles.values():
            handle.close()
        self.tokens.close()
        self.db.close()

    def _read_document(self, row):
        stratum, _, doc_id, cohort, shard, offset, size, content, _family, source = row
        if (
            type(offset) is not int
            or type(size) is not int
            or offset < 0
            or not 0 < size <= MAX_ROW_BYTES
        ):
            raise ValueError("invalid retained document offset")
        # Duplicate under the cache lock so eviction cannot close an active
        # reader's descriptor. pread keeps parallel readers' offsets independent.
        key = (cohort, shard)
        with self.handle_lock:
            stream = self.handles.pop(key, None)
            if stream is None:
                if len(self.handles) >= self.handle_limit:
                    self.handles.popitem(last=False)[1].close()
                stream = Path(self.cohorts[cohort]["sources"][shard]).open("rb")  # noqa: SIM115 - owned by the bounded index cache
            self.handles[key] = stream
            descriptor = os.dup(stream.fileno())
        try:
            raw = os.pread(descriptor, size, offset)
        finally:
            os.close(descriptor)
        if len(raw) != size:
            raise ValueError("retained source document changed")
        doc = json.loads(raw)
        if (
            doc.get("document_id") != doc_id
            or doc.get("source_id") != source
            or doc.get("content_sha256") != content
            or stratum not in doc.get("domains", [])
            or doc.get("rights", {}).get("training_eligibility")
            not in {"eligible", "eligible_with_obligations"}
        ):
            raise ValueError(
                "retained source document disagrees with executed metadata"
            )
        doc["split"] = "train"
        doc["drop_reason"] = None
        return doc

    def candidates(self, stratum, frontier=None, *, workers=1):
        from klab.corpus.mixture_pipeline import ordered_fetch

        if frontier is None:
            self.db.execute("DELETE FROM seen")

        # Byte cursors refer to the authenticated ranked reference file, not
        # source bodies. Resume never parses the committed reference prefix.
        def references():
            with Path(self.ranked).open("rb") as stream:
                stream.seek(frontier or getattr(self, "frontier", 0))
                while raw := stream.readline(MAX_ROW_BYTES + 1):
                    if len(raw) > MAX_ROW_BYTES:
                        raise ValueError("mixture reference-byte cap exceeded")
                    row = json.loads(raw)
                    if row[0] != stratum:
                        break
                    yield row, stream.tell()

        for item, doc in ordered_fetch(
            references(),
            lambda item: self._read_document(item[0]),
            workers=workers,
            size=lambda item: self.candidate_bytes(item[0][6], item[0][7]),
            metrics=getattr(self, "pipeline_metrics", None),
            cached=lambda item: self.cached_document(
                item[0][2], item[0][9], item[0][7]
            ),
        ):
            self.frontier = item[1]
            yield doc, item[0][8]

    def verify_inputs(self):
        unchanged(self.dependencies)
