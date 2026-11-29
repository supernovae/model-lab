"""Measure acquisition replay with local fixtures and no network."""

from __future__ import annotations

import argparse
import bz2
import gzip
import hashlib
import io
import json
import os
import random
import statistics
import subprocess
import sys
import tarfile
import tempfile
import time
import xml.etree.ElementTree as ET
from contextlib import nullcontext
from pathlib import Path

import huggingface_hub
import psutil
import pytest

from klab.canonical import canonical_digest
from klab.corpus import acquisition, wikimedia_ranges
from klab.corpus.project import WikimediaDumpAcquisition, load_project
from klab.corpus.release_verify import verification_settings, worker_count
from klab.corpus.transport_budget import source_file_name
from klab.training.manifest import sha256_file
from klab.verification_proofs import verification_options

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from corpus_fixtures import (
    serve_pinned_acquisition,
    write_acquisition_recipe,
)

MIB = 1024**2
CACHE_CASES = {"archive", "mediawiki_dump", "wikimedia_dump", "git", "http_document"}
DUMP_CASES = ("mediawiki_dump", "wikimedia_dump")
INDEXED_INTERRUPTS = ("member-checkpoint", "plan-group")
COPY_INTERRUPTS = ("mid-body", "mid-selection")
CASES = (
    "archive",
    "mediawiki_dump",
    "wikimedia_dump",
    "git",
    "huggingface_dataset",
    "local",
    "http_document",
)


class Interrupted(OSError):
    """Simulate interruption at the requested replay boundary."""


def synthetic_records(size: int, count: int) -> list[bytes]:
    generator = random.Random(485)
    return [
        generator.randbytes(size // count // 2).hex().encode() for _ in range(count)
    ]


def write_archive(
    destination: Path, records: list[bytes], *, format: str, excluded_mib: int
) -> None:
    with (
        destination.open("xb") as raw,
        (
            gzip.GzipFile(filename="", fileobj=raw, mode="wb", compresslevel=1, mtime=0)
            if format == "tar.gz"
            else nullcontext(raw)
        ) as stream,
        tarfile.open(fileobj=stream, mode="w|") as archive,
    ):
        if excluded_mib:
            excluded = tarfile.TarInfo("unselected.bin")
            excluded.size = excluded_mib * MIB
            # Write real bytes with a fixed, bounded buffer, including on ZFS.
            block = random.Random(485).randbytes(MIB)
            with tempfile.TemporaryFile(dir=destination.parent) as payload:
                for _ in range(excluded_mib):
                    payload.write(block)
                payload.seek(0)
                archive.addfile(excluded, payload)
        for index, record in enumerate(records, 1):
            member = tarfile.TarInfo(f"doc-{index:03d}.txt")
            member.size = len(record)
            archive.addfile(member, io.BytesIO(record))


def wiki_xml(records: list[bytes], dbname: str) -> bytes:
    prefix = (
        '<mediawiki xmlns="http://www.mediawiki.org/xml/export-0.11/" xml:lang="en">'
        f"<siteinfo><dbname>{dbname}</dbname></siteinfo>"
    )
    output = io.BytesIO(prefix.encode())
    output.seek(0, io.SEEK_END)
    for index, record in enumerate(records, 1):
        output.write(
            f"<page><title>Article {index}</title><ns>0</ns><id>{index}</id>"
            f"<revision><id>{index + len(records)}</id>"
            "<timestamp>2026-10-01T00:00:00Z</timestamp><text>".encode()
        )
        output.write(record)
        output.write(b"</text></revision></page>")
    output.write(b"</mediawiki>")
    return output.getvalue()


def indexed_wiki_xml(
    xml: bytes, index_uri: str, pages_per_member: int
) -> tuple[bytes, bytes, dict]:
    header, _, articles = xml.partition(b"<page>")
    pages = (b"<page>" + articles).split(b"</page>")
    footer = pages.pop()
    parts = [header]
    parts.extend(
        b"".join(page + b"</page>" for page in pages[start : start + pages_per_member])
        for start in range(0, len(pages), pages_per_member)
    )
    parts.append(footer)
    body = io.BytesIO()
    rows = []
    for number, part in enumerate(parts):
        if 0 < number < len(parts) - 1:
            rows.extend(
                f"{body.tell()}:{page}:Article {page}\n"
                for page in range(
                    (number - 1) * pages_per_member + 1,
                    min(number * pages_per_member, len(pages)) + 1,
                )
            )
        body.write(bz2.compress(part, compresslevel=3))
    index_xml = "".join(rows).encode()
    index = bz2.compress(index_xml)
    return (
        body.getvalue(),
        index,
        {
            "uri": index_uri,
            "expected_sha256": hashlib.sha256(index).hexdigest(),
            "max_bytes": len(index),
            "max_expanded_bytes": len(index_xml),
            "max_members": len(parts),
            "max_member_expanded_bytes": max(map(len, parts)),
        },
    )


def git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()


def fixture(
    root: Path,
    kind: str,
    size: int,
    patch: pytest.MonkeyPatch,
    *,
    pages_per_member: int | None = None,
    selected_pages: int | None = None,
    range_body_sizes: list[int] | None = None,
    archive_format: str = "tar.gz",
    archive_excluded_mib: int = 0,
):
    records = synthetic_records(size, 256 if kind in CASES[:3] else 64)
    site = "https://fixture.example"
    uri, revision, license_id = f"{site}/manual.txt", "fixture", "MIT"
    bodies: dict[str, bytes | Path] = {}
    hub_calls: list[str] = []
    if kind == "archive":
        name = f"documents.{archive_format}"
        uri = f"{site}/{name}"
        body = bodies[uri] = root / name
        write_archive(
            body, records, format=archive_format, excluded_mib=archive_excluded_mib
        )
        spec = {
            "expected_sha256": sha256_file(body),
            "format": archive_format,
            "include": ["*.txt"],
            "max_archive_bytes": body.stat().st_size,
            "max_expanded_bytes": size
            + archive_excluded_mib * MIB
            + len(records) * 2048
            + 16384,
            "max_members": len(records),
            "max_member_bytes": len(records[0]),
            "max_bytes": size,
        }
    elif kind in ("mediawiki_dump", "wikimedia_dump"):
        revision, license_id = "20261101", "CC-BY-SA-4.0"
        official = kind == "wikimedia_dump"
        dbname = "enwiki" if official else "fixturewiki"
        xml = wiki_xml(records, dbname)
        if official:
            prefix = f"https://dumps.wikimedia.org/enwiki/{revision}"
            name = f"enwiki-{revision}-pages-articles-multistream1.xml-p1p256.bz2"
            uri = f"{prefix}/{name}"
            checksum_uri = f"{prefix}/enwiki-{revision}-sha1sums.txt"
            index_uri = uri.replace("multistream1.xml", "multistream-index1.txt")
            if pages_per_member is not None:
                body, index_data, index = indexed_wiki_xml(
                    xml, index_uri, pages_per_member
                )
                spec = {"multistream_index": index}
            else:
                body = bz2.compress(xml, compresslevel=3)
                spec = {}
            bodies[uri] = body
            sha1 = hashlib.sha1(body).hexdigest()
            bodies[checksum_uri] = f"{sha1}  {name}\n".encode()
            spec.update(checksum_uri=checksum_uri, expected_sha1=sha1)
            if pages_per_member is not None:
                bodies[index_uri] = index_data
        else:
            uri = f"{site}/fixturewiki-{revision}.xml.gz"
            body = bodies[uri] = gzip.compress(xml, compresslevel=1, mtime=0)
            spec = {
                "compression": "gzip",
                "dbname": dbname,
                "language": "en",
                "site_url": site,
            }
        spec.update(
            expected_sha256=hashlib.sha256(body).hexdigest(),
            max_compressed_bytes=len(body),
            max_decompressed_bytes=len(xml),
            max_scanned_pages=len(records),
            max_selected_pages=selected_pages or len(records),
            max_emitted_bytes=len(xml) + size,
        )
    elif kind == "http_document":
        body = bodies[uri] = b"".join(records)
        spec = {
            "expected_sha256": hashlib.sha256(body).hexdigest(),
            "max_bytes": size,
        }
    else:
        revision = "d" * 40 if kind == "huggingface_dataset" else revision
        upstream = root / "upstream"
        folder = (
            upstream / revision / "default/train"
            if kind == "huggingface_dataset"
            else upstream
        )
        folder.mkdir(parents=True)
        files = []
        for index, record in enumerate(records, 1):
            path = folder / f"doc-{index:03d}.txt"
            if kind == "huggingface_dataset":
                path = path.with_suffix(".jsonl")
                record = b'{"text":"' + record + b'"}\n'
            path.write_bytes(record)
            files.append({"name": path.name, "path": str(path)})
        spec = {"max_bytes": size}
        if kind == "git":
            git(upstream, "init", "--object-format=sha1")
            git(upstream, "add", ".")
            git(
                upstream,
                "-c",
                "user.name=Fixture",
                "-c",
                "user.email=fixture@example.test",
                "commit",
                "-m",
                "Synthetic acquisition replay",
            )
            revision, uri = git(upstream, "rev-parse", "HEAD"), str(upstream)
            spec["include"] = ["*.txt"]
        elif kind == "local":
            spec["files"] = files
        else:
            uri = "fixture/benchmark"
            spec.update(
                config="default",
                split="train",
                include=["default/train/*.jsonl"],
                text_field="text",
                max_rows=len(records),
                max_bytes=size + len(records) * 12,
            )

            def snapshot_download(**kwargs) -> str:
                hub_calls.append(kwargs["repo_id"])
                return str(upstream / revision)

            patch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    http_calls = serve_pinned_acquisition(
        patch, bodies, range_body_sizes=range_body_sizes
    )
    recipe = write_acquisition_recipe(
        root,
        kind=kind,
        acquisition=spec,
        revision=revision,
        uri=uri,
        license=license_id,
    )
    body = bodies.get(uri, b"")
    body_size = body.stat().st_size if isinstance(body, Path) else len(body)
    return load_project(recipe), http_calls, hub_calls, body_size


def retained_wikimedia_fixture(recipe, inputs, patch):
    project = load_project(recipe)
    if len(project.sources) != 1:
        raise ValueError("retained benchmark recipe must declare exactly one source")
    (source,) = project.sources
    spec = source.acquisition
    if not isinstance(spec, WikimediaDumpAcquisition) or spec.multistream_index is None:
        raise ValueError("retained benchmark recipe must declare indexed Wikimedia")
    bodies = {
        uri: inputs / source_file_name(uri)
        for uri in (source.canonical_uri, spec.checksum_uri, spec.multistream_index.uri)
    }
    requests = serve_pinned_acquisition(patch, bodies)
    return project, requests, bodies


def advise_drop(paths):
    for path in paths:
        if path.is_file() and not path.is_symlink():
            with path.open("rb") as stream:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def io_delta(process, before):
    if before is None:
        return {}
    after = process.io_counters()
    return {
        name: getattr(after, name) - getattr(before, name)
        for name in ("read_chars", "write_chars", "read_bytes", "write_bytes")
        if hasattr(after, name)
    }


def median_io(samples):
    return {
        name: statistics.median(sample[name] for sample in samples)
        for name in (samples[0] if samples else {})
    }


def benchmark(
    root: Path,
    kind: str,
    size: int,
    trials: int,
    interruption: str,
    prefetch_bytes: int,
    parse_bytes: int,
    checkpoint_members: int,
    selected_pages: int | None,
    recipe: Path | None,
    inputs: Path | None,
    interrupt_after: int,
    drop_replay_cache: bool,
    archive_format: str,
    archive_excluded_mib: int,
) -> None:
    with pytest.MonkeyPatch.context() as patch:
        indexed = interruption in INDEXED_INTERRUPTS
        range_body_sizes = [] if interruption == "mid-body" else None
        retained_bodies = {}
        if recipe is None:
            project, http, hub, pinned_bytes = fixture(
                root,
                kind,
                size,
                patch,
                pages_per_member={"plan-group": 2, "member-checkpoint": 100}.get(
                    interruption
                ),
                selected_pages=selected_pages,
                range_body_sizes=range_body_sizes,
                archive_format=archive_format,
                archive_excluded_mib=archive_excluded_mib,
            )
        else:
            project, http, retained_bodies = retained_wikimedia_fixture(
                recipe, inputs, patch
            )
            pinned_bytes = (
                retained_bodies[project.sources[0].canonical_uri].stat().st_size
            )
            hub = []
        process = psutil.Process()
        io_counters = getattr(process, "io_counters", lambda: None)
        (source,) = project.sources
        fetches: list[str] = []
        blob_processes: list[str] = []
        popen = subprocess.Popen

        def record_git(args, *options, **kwargs):
            if isinstance(args, list) and args[0] == "git":
                if "fetch" in args:
                    fetches.append("git fetch")
                if "cat-file" in args:
                    blob_processes.append("git cat-file")
            return popen(args, *options, **kwargs)

        patch.setattr(subprocess, "Popen", record_git)
        verify = acquisition.verify_snapshot
        iterparse = ET.iterparse
        run_stage = acquisition.run_stage
        run_plan_stage = wikimedia_ranges.run_stage
        copy_stream = acquisition._copy_stream
        copy_http_body = acquisition._copy_hf_body
        observe_staging = acquisition._AcquisitionResources.observe
        staging_observations = 0
        staging_observation_seconds = 0.0

        def record_staging_observation(resources):
            nonlocal staging_observations, staging_observation_seconds
            started = time.perf_counter()
            result = observe_staging(resources)
            staging_observations += 1
            staging_observation_seconds += time.perf_counter() - started
            return result

        if kind == "archive":
            patch.setattr(
                acquisition._AcquisitionResources, "observe", record_staging_observation
            )

        def interrupt(path, **options):
            if options.get("_staged"):
                raise Interrupted("replay benchmark")
            return verify(path, **options)

        def interrupt_xml(*args, **options):
            midpoint = project.sources[0].acquisition.max_selected_pages // 2
            pages = 0
            for event, element in iterparse(*args, **options):
                yield event, element
                if event == "end" and element.tag.endswith("}page"):
                    pages += 1
                    if pages == midpoint:
                        raise Interrupted("replay benchmark")

        commits = 0

        def stop_after_commit(stage, target):
            nonlocal commits
            if stage != target:
                return
            commits += 1
            if commits == interrupt_after:
                raise Interrupted("replay benchmark")

        def interrupt_member(store, stage, inputs, produce):
            result = run_stage(store, stage, inputs, produce)
            stop_after_commit(stage, "wikimedia-member")
            return result

        def interrupt_plan_group(store, stage, inputs, produce, **options):
            result = run_plan_stage(store, stage, inputs, produce, **options)
            stop_after_commit(stage, "wikimedia-plan-group")
            return result

        stop_after = "doc-129.txt" if kind == "archive" else "doc-032.txt"
        selected_bytes = 0

        def interrupt_body(response, *args, **options):
            read = response.read
            remaining = pinned_bytes // 2

            def read_prefix(size):
                nonlocal remaining
                if remaining == 0:
                    raise Interrupted("archive body benchmark")
                block = read(min(size, remaining))
                remaining -= len(block)
                return block

            with pytest.MonkeyPatch.context() as body_fault:
                body_fault.setattr(response, "read", read_prefix)
                return copy_http_body(response, *args, **options)

        def interrupt_copy(source, target, *args, **options):
            nonlocal selected_bytes
            result = copy_stream(source, target, *args, **options)
            if interruption == "mid-selection" and target.suffix == ".txt":
                selected_bytes += result[1]
                if target.name == stop_after:
                    raise Interrupted("selected file benchmark")
            return result

        modes = (
            (False, True)
            if recipe is None and kind in CACHE_CASES and interruption != "mid-body"
            else (False,)
        )
        expected_digest = None
        for cached in modes:
            elapsed = []
            observations = []
            observation_times = []
            cold_elapsed = []
            cold_first_member = []
            cold_io = []
            retry_io = []
            interrupted_body_bytes = None
            interrupted_selected_bytes = None
            for _ in range(trials):
                with tempfile.TemporaryDirectory(dir=root) as attempt:
                    trial_root = Path(attempt)
                    cold_entry = None
                    if indexed and not cached:
                        first = None
                        if drop_replay_cache:
                            advise_drop(retained_bodies.values())
                        before = io_counters()
                        started = time.perf_counter()

                        def time_member(
                            store, stage, inputs, produce, *, started=started
                        ):
                            nonlocal first
                            result = run_stage(store, stage, inputs, produce)
                            if stage == "wikimedia-member" and first is None:
                                first = time.perf_counter() - started
                            return result

                        with pytest.MonkeyPatch.context() as timing:
                            timing.setattr(acquisition, "run_stage", time_member)
                            cold_lock = acquisition.acquire(
                                project,
                                trial_root / "cold",
                                **verification_options(root),
                                wikimedia_prefetch_bytes=prefetch_bytes,
                                wikimedia_parse_bytes=parse_bytes,
                                wikimedia_checkpoint_members=checkpoint_members,
                            )
                        cold_elapsed.append(time.perf_counter() - started)
                        cold_io.append(io_delta(process, before))
                        if first is None:
                            raise RuntimeError(
                                "cold acquisition did not commit a member"
                            )
                        cold_first_member.append(first)
                        cold_entry = cold_lock["sources"][source.id]
                    if interruption in COPY_INTERRUPTS or interruption == "mid-xml":
                        if drop_replay_cache and kind == "archive":
                            advise_drop([root / f"documents.{archive_format}"])
                        before = io_counters()
                        started = time.perf_counter()
                        cold_lock = acquisition.acquire(project, trial_root / "cold")
                        cold_elapsed.append(time.perf_counter() - started)
                        cold_io.append(io_delta(process, before))
                        cold_entry = cold_lock["sources"][source.id]
                    work = trial_root / "work"
                    cache = trial_root / "cache" if cached else None
                    parent = work / "corpora" / project.config.id
                    snapshots = parent / "snapshots" / source.id
                    with pytest.MonkeyPatch.context() as fault:
                        commits = 0
                        if interruption == "mid-xml":
                            fault.setattr(ET, "iterparse", interrupt_xml)
                        elif interruption == "member-checkpoint":
                            fault.setattr(acquisition, "run_stage", interrupt_member)
                        elif interruption == "plan-group":
                            fault.setattr(
                                wikimedia_ranges, "run_stage", interrupt_plan_group
                            )
                        elif interruption == "mid-body":
                            fault.setattr(acquisition, "_copy_hf_body", interrupt_body)
                        elif interruption == "mid-selection":
                            selected_bytes = 0
                            fault.setattr(acquisition, "_copy_stream", interrupt_copy)
                        else:
                            fault.setattr(acquisition, "verify_snapshot", interrupt)
                        try:
                            acquisition.acquire(
                                project,
                                work,
                                **verification_options(root),
                                transport_cache=cache,
                                wikimedia_prefetch_bytes=prefetch_bytes,
                                wikimedia_parse_bytes=parse_bytes,
                                wikimedia_checkpoint_members=checkpoint_members,
                            )
                        except (Interrupted, ValueError) as error:
                            # The range planner wraps I/O errors.
                            if not isinstance(error, Interrupted) and not isinstance(
                                error.__cause__, Interrupted
                            ):
                                raise
                        else:
                            raise RuntimeError(
                                "did not reach the interruption boundary"
                            )
                    if (parent / "acquisition.json").exists() or list(
                        snapshots.glob("*/manifest.json")
                    ):
                        raise RuntimeError(
                            "interrupted acquisition published a snapshot or lock"
                        )
                    if interruption == "mid-body":
                        (parts,) = snapshots.glob(".archive-parts-*")
                        interrupted_body_bytes = sum(
                            path.stat().st_size
                            for path in (parts / "input").iterdir()
                            if path.is_file()
                        )
                    if interruption == "mid-selection":
                        interrupted_selected_bytes = selected_bytes
                    for calls in (http, hub, fetches, blob_processes):
                        calls.clear()
                    if range_body_sizes is not None:
                        range_body_sizes.clear()
                    staging_observations = 0
                    staging_observation_seconds = 0.0
                    if drop_replay_cache:
                        advise_drop(work.rglob("*"))
                    before = io_counters()
                    started = time.perf_counter()
                    lock = acquisition.acquire(
                        project,
                        work,
                        **verification_options(root),
                        transport_cache=cache,
                        wikimedia_prefetch_bytes=prefetch_bytes,
                        wikimedia_parse_bytes=parse_bytes,
                        wikimedia_checkpoint_members=checkpoint_members,
                    )
                    elapsed.append(time.perf_counter() - started)
                    retry_io.append(io_delta(process, before))
                    if kind == "archive":
                        observations.append(staging_observations)
                        observation_times.append(staging_observation_seconds)
                    entry = lock["sources"][source.id]
                    if (
                        cold_entry
                        and entry["snapshot_sha256"] != cold_entry["snapshot_sha256"]
                    ):
                        raise RuntimeError("snapshot identity changed on resume")
                    manifest = verify(Path(entry["snapshot_path"]))
                    digest = canonical_digest(manifest["files"])
                    if expected_digest is None:
                        expected_digest = digest
                    if digest != expected_digest:
                        raise RuntimeError(
                            "payload identity changed across retries or cache modes"
                        )
                    receipts = [
                        json.loads(path.read_text())
                        for path in (snapshots / ".resource-receipts").glob(
                            "attempt-*.json"
                        )
                    ]
                    completed = [
                        receipt["resources"]
                        for receipt in receipts
                        if receipt["status"] == "complete"
                    ]
                    peak = (
                        manifest["retrieval"]
                        .get("resources", {})
                        .get("peak_staging_bytes")
                    )
                    if peak is None:
                        peak = max(
                            (readings["peak_staging_bytes"] for readings in completed),
                            default=None,
                        )
            print(
                json.dumps(
                    {
                        "adapter": kind,
                        "archive_format": archive_format if kind == "archive" else None,
                        "archive_excluded_bytes": (
                            archive_excluded_mib * MIB if kind == "archive" else None
                        ),
                        "interruption": interruption,
                        "warm_transport_cache": cached,
                        "worker_limit": worker_count(),
                        "wikimedia_prefetch_bytes": prefetch_bytes,
                        "wikimedia_parse_bytes": parse_bytes,
                        "wikimedia_checkpoint_members": checkpoint_members,
                        "selected_pages_limit": selected_pages,
                        "median_cold_seconds": round(statistics.median(cold_elapsed), 6)
                        if cold_elapsed
                        else None,
                        "median_cold_first_member_seconds": round(
                            statistics.median(cold_first_member), 6
                        )
                        if cold_first_member
                        else None,
                        "median_retry_seconds": round(statistics.median(elapsed), 6),
                        "median_retry_staging_observations": (
                            statistics.median(observations) if observations else None
                        ),
                        "median_retry_staging_observation_seconds": (
                            round(statistics.median(observation_times), 6)
                            if observation_times
                            else None
                        ),
                        "trials": trials,
                        "pinned_body_bytes": pinned_bytes or None,
                        "emitted_bytes": sum(
                            file["size"] for file in manifest["files"]
                        ),
                        "interrupted_body_bytes": interrupted_body_bytes,
                        "interrupted_selected_bytes": interrupted_selected_bytes,
                        "reused_archive_members": manifest["retrieval"].get(
                            "reused_members"
                        ),
                        "reused_archive_bytes": manifest["retrieval"].get(
                            "reused_member_bytes"
                        ),
                        "reused_wiki_scanned_pages": completed[0].get(
                            "reused_scanned_pages"
                        )
                        if completed
                        else None,
                        "reused_wiki_output_bytes": completed[0].get(
                            "reused_output_bytes"
                        )
                        if completed
                        else None,
                        "payload_inventory_sha256": digest,
                        "snapshot_sha256": entry["snapshot_sha256"],
                        "peak_staging_bytes": peak,
                        "cache_eviction_advised": drop_replay_cache,
                        "interrupt_after": interrupt_after,
                        "median_cold_io": median_io(cold_io),
                        "median_retry_io": median_io(retry_io),
                        "retry_expanded_bytes": completed[0]["expanded_bytes"]
                        if completed
                        else None,
                        "http_requests": len(http),
                        "retry_http_body_bytes": (
                            sum(range_body_sizes)
                            if range_body_sizes is not None
                            else None
                        ),
                        "hub_lookups": len(hub),
                        "git_fetches": len(fetches),
                        "git_cat_file_processes": len(blob_processes),
                    }
                ),
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", choices=CASES, action="append")
    parser.add_argument(
        "--size-mib", type=int, choices=range(1, 65), default=16, metavar="1..64"
    )
    parser.add_argument(
        "--trials", type=int, choices=range(1, 11), default=3, metavar="1..10"
    )
    parser.add_argument("--scratch-dir", type=Path, default=None)
    parser.add_argument("--archive-format", choices=("tar", "tar.gz"), default="tar.gz")
    parser.add_argument(
        "--archive-excluded-mib",
        type=int,
        choices=range(2049),
        default=0,
        metavar="0..2048",
        help="Add one unselected member of this size to a plain TAR fixture",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--wikimedia-prefetch-bytes", type=int, default=0)
    parser.add_argument("--wikimedia-parse-bytes", type=int, default=0)
    parser.add_argument(
        "--wikimedia-recipe", type=Path, help="One-source recipe for a retained dump"
    )
    parser.add_argument(
        "--wikimedia-input-dir", type=Path, help="Private directory of pinned inputs"
    )
    parser.add_argument(
        "--interrupt-after",
        type=int,
        default=1,
        help="Indexed commit to interrupt after",
    )
    parser.add_argument(
        "--advise-drop-replay-cache",
        action="store_true",
        help="Request per-file cache eviction before fresh acquisition and retry",
    )
    parser.add_argument(
        "--wikimedia-checkpoint-members",
        type=int,
        choices=range(1, 65),
        default=1,
        metavar="1..64",
    )
    parser.add_argument(
        "--selected-pages", type=int, choices=range(1, 257), metavar="1..256"
    )
    parser.add_argument(
        "--interrupt-at",
        choices=("prepublish", "mid-xml", *INDEXED_INTERRUPTS, *COPY_INTERRUPTS),
        default="prepublish",
        help="Choose a fault boundary during transfer, parsing, or publication",
    )
    args = parser.parse_args()
    allowed = DUMP_CASES if args.interrupt_at == "mid-xml" else CASES
    if args.interrupt_at in INDEXED_INTERRUPTS:
        allowed = ("wikimedia_dump",)
    elif args.interrupt_at == "mid-body":
        allowed = ("archive",)
    elif args.interrupt_at == "mid-selection":
        allowed = ("archive", "git")
    kinds = args.adapter or allowed
    if any(kind not in allowed for kind in kinds):
        parser.error("--interrupt-at requires an eligible adapter")
    if args.archive_excluded_mib and (
        args.archive_format != "tar" or tuple(kinds) != ("archive",)
    ):
        parser.error(
            "--archive-excluded-mib requires --adapter archive --archive-format tar"
        )
    if args.selected_pages is not None and args.interrupt_at not in INDEXED_INTERRUPTS:
        parser.error("--selected-pages requires an indexed interruption case")
    if args.interrupt_after < 1 or (
        args.interrupt_after != 1 and args.interrupt_at not in INDEXED_INTERRUPTS
    ):
        parser.error("--interrupt-after must be positive and requires an indexed case")
    if (args.wikimedia_recipe is None) != (args.wikimedia_input_dir is None):
        parser.error(
            "--wikimedia-recipe and --wikimedia-input-dir must be supplied together"
        )
    if args.wikimedia_recipe is not None and (
        args.interrupt_at not in INDEXED_INTERRUPTS or args.selected_pages is not None
    ):
        parser.error(
            "a retained recipe requires an indexed case and sets its own limits"
        )
    if args.advise_drop_replay_cache and (
        (args.wikimedia_recipe is None and tuple(kinds) != ("archive",))
        or not hasattr(os, "posix_fadvise")
    ):
        parser.error(
            "--advise-drop-replay-cache requires an archive or retained dump and posix_fadvise"
        )
    if (
        args.workers < 1
        or min(args.wikimedia_prefetch_bytes, args.wikimedia_parse_bytes) < 0
    ):
        parser.error(
            "--workers must be positive and the Wikimedia byte budgets nonnegative"
        )
    for kind in kinds:
        with (
            tempfile.TemporaryDirectory(
                prefix="klab-replay-", dir=args.scratch_dir
            ) as scratch,
            pytest.MonkeyPatch.context() as patch,
            verification_settings(workers=args.workers),
        ):
            root = Path(scratch)
            patch.setenv("XDG_CONFIG_HOME", str(root / "config"))
            patch.delenv("KLAB_TRANSPORT_CACHE", raising=False)
            benchmark(
                root,
                kind,
                args.size_mib * MIB,
                args.trials,
                args.interrupt_at,
                args.wikimedia_prefetch_bytes,
                args.wikimedia_parse_bytes,
                args.wikimedia_checkpoint_members,
                args.selected_pages,
                args.wikimedia_recipe,
                args.wikimedia_input_dir,
                args.interrupt_after,
                args.advise_drop_replay_cache,
                args.archive_format,
                args.archive_excluded_mib,
            )


if __name__ == "__main__":
    main()
