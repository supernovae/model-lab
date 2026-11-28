"""Bounded, parallel and observable machinery for verifying immutable releases.

Verification never changes what is checked, only how: files are hashed
concurrently, large JSONL files are split into line-aligned byte ranges that
worker processes read independently, and the one disposable index lives under
an operator-chosen scratch directory. Nothing here is evidence.
"""

from __future__ import annotations

import json
import os
import tempfile
import threading
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, Any, TextIO

from klab.corpus import hash_checkpoints
from klab.corpus.progress import BuildProgress, recent_progress
from klab.training import manifest as file_manifest

if TYPE_CHECKING:
    from klab.corpus.view_checkpoints import ViewCheckpoints
    from klab.verification_proofs import ProofStore, VerificationMode

INVENTORY_RECEIPT_MIN_BYTES = 64 * 1024**2
_HASH_CHUNK_BYTES = 8 * 1024**2
_LINE_SCAN_BYTES = 16 * 1024**2
_LINE_CHECKPOINT_BYTES = 256 * 1024**2


def default_workers() -> int:
    """Half the cores: corpus stages share the host with whatever else it runs."""
    return max(1, (os.cpu_count() or 1) // 2)


@dataclass(frozen=True)
class VerificationSettings:
    """Operator choices that change speed and placement, never the verdict."""

    scratch_dir: Path | None = None
    workers: int = field(default_factory=default_workers)
    echo: TextIO | None = None
    proof_store: ProofStore | None = None
    verification_mode: VerificationMode = "cold"


_settings: ContextVar[VerificationSettings | None] = ContextVar(
    "release_verification_settings", default=None
)


def current_settings() -> VerificationSettings:
    return _settings.get() or VerificationSettings()


@contextmanager
def verification_settings(
    *,
    scratch_dir: Path | None = None,
    workers: int | None = None,
    echo: TextIO | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode | None = None,
):
    """Select scratch, parallelism, live progress and receipt reuse for nested verifiers.

    `proof_store` and `verification_mode` take the keywords of
    `verification_options`; a `verify_release` call that passes neither uses them.
    """
    if workers is not None and workers < 1:
        raise ValueError("verification workers must be at least 1")
    current = current_settings()
    token = _settings.set(
        VerificationSettings(
            scratch_dir=Path(scratch_dir).resolve()
            if scratch_dir is not None
            else current.scratch_dir,
            workers=workers if workers is not None else current.workers,
            echo=echo if echo is not None else current.echo,
            proof_store=proof_store if proof_store is not None else current.proof_store,
            verification_mode=verification_mode or current.verification_mode,
        )
    )
    try:
        yield
    finally:
        _settings.reset(token)


def scratch_location() -> Path:
    """Resolve the configured verification scratch path without creating it."""
    chosen = current_settings().scratch_dir
    return chosen if chosen is not None else Path(tempfile.gettempdir())


def scratch_root() -> Path:
    """Directory for disposable verification state, created when it is first used."""
    root = scratch_location()
    root.mkdir(parents=True, exist_ok=True)
    return root


def add_workers_flag(command: Any) -> None:
    """Give a command the one `--workers` option every parallel corpus pass honours."""
    command.add_argument(
        "--workers",
        type=int,
        help="Worker limit for parallel corpus passes (default: "
        f"half the CPU count, {default_workers()} here; 1 runs serially)",
    )


def worker_count() -> int:
    return max(1, min(current_settings().workers, os.cpu_count() or 1))


def _verification_journal(scratch: Path, artifact_id: str) -> Path:
    return scratch / f"verify-{artifact_id[:16]}.progress.jsonl"


def open_progress(
    release_id: str, *, verification_mode: VerificationMode
) -> BuildProgress:
    """Journal verification progress next to the scratch it uses, and echo it live."""
    settings = current_settings()
    return BuildProgress(
        _verification_journal(scratch_root(), release_id),
        release_id,
        interval_seconds=10.0,
        echo=settings.echo,
        verification_mode=verification_mode,
    )


def verification_scratch_observation(
    scratch: Path, artifact_id: str
) -> dict[str, Any] | None:
    """Read the last usable scratch observation for this ID from a bounded journal tail."""
    for row in recent_progress(_verification_journal(scratch, artifact_id)):
        try:
            observation = row["scratch"]
            counters = {
                key: observation[key]
                for key in (
                    "samples",
                    "incomplete_samples",
                    "observed_peak_logical_bytes",
                    "observed_peak_allocated_bytes",
                )
            }
            if (
                row["build_id"] == artifact_id
                and isinstance(row["attempt"], str)
                and row["verification_mode"] in {"cold", "verified_reuse"}
                and all(
                    type(value) is int and value >= 0 for value in counters.values()
                )
                and counters["samples"] > counters["incomplete_samples"]
            ):
                return {
                    "attempt": row["attempt"],
                    "verification_mode": row["verification_mode"],
                    "completed": row["event"] == "complete",
                    **counters,
                }
        except KeyError, TypeError, ValueError:
            continue
    return None


def hash_inventory(
    root: Path,
    inventory: dict[str, Any],
    resolve: Callable[[Path, str], Path],
    progress: BuildProgress | None = None,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    chunk_size: int = _HASH_CHUNK_BYTES,
    mismatch: str = "tampered artifact",
) -> None:
    """Check each size and SHA-256, with signed recovery for large files."""

    lock = threading.Lock()
    settings = current_settings()

    def advance(chunk: bytes) -> None:
        if progress is not None:
            with lock:
                progress.update(input_bytes=len(chunk))

    def note(message: str) -> None:
        if settings.echo is not None:
            with lock:
                print(message, file=settings.echo, flush=True)

    def verify_large(path: Path, expected: str, store: ProofStore) -> bool:
        from klab.corpus.release_receipt import receipt_first, stat_index

        def restore(offset: int) -> None:
            if progress is not None:
                with lock:
                    progress.update(input_bytes_reused=offset)
            note(f"inventory hash: reused {offset} prefix bytes of {path}")

        def verify() -> bool:
            backend = hash_checkpoints.checkpoint_backend()
            if backend is None:
                note(
                    "inventory prefix checkpoint unavailable with this SHA-256 provider"
                )
                digest = file_manifest.sha256_file(
                    path,
                    chunk_size=chunk_size,
                    hash_chunk=advance if progress is not None else None,
                )
            else:
                digest = hash_checkpoints.checkpointed_sha256(
                    path,
                    expected=expected,
                    store=store,
                    backend=backend,
                    chunk_size=chunk_size,
                    on_read=advance,
                    on_reuse=restore,
                    note=note,
                )
            if digest != expected:
                raise ValueError("inventory SHA-256 mismatch")
            return False

        reused, generation = receipt_first(
            "inventory_hash",
            path,
            expected,
            [],
            store,
            verification_mode,
            verify,
            lambda: True,
        )
        if stat_index([path], strict=False)[0] != generation:
            raise ValueError(f"inventory file changed during hashing: {path}")
        return reused

    def check(name: str) -> int | None:
        path = resolve(root, name)
        entry = inventory[name]
        size, expected = entry["size"], entry["sha256"]
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"{mismatch}: {name}")
        if (
            proof_store is not None
            and verification_mode == "verified_reuse"
            and size >= INVENTORY_RECEIPT_MIN_BYTES
        ):
            from klab.data.verification import verify_file

            try:
                if size >= hash_checkpoints.CHECKPOINT_BYTES and proof_store.trusted(
                    path
                ):
                    reused = verify_large(path, expected, proof_store)
                else:
                    proof = verify_file(
                        path,
                        expected_sha256=expected,
                        proof_store=proof_store,
                        verification_mode=verification_mode,
                        chunk_size=chunk_size,
                        hash_chunk=advance if progress is not None else None,
                    )
                    if proof.size_bytes != size or proof.sha256 != expected:
                        raise ValueError("file differs from the inventory")
                    reused = not proof.cold_verified
            except ValueError as error:
                raise ValueError(f"{mismatch}: {name}: {error}") from error
            if reused:
                if progress is not None:
                    with lock:
                        progress.update(input_bytes_reused=size)
                return size
        elif (
            file_manifest.sha256_file(
                path,
                chunk_size=chunk_size,
                hash_chunk=advance if progress is not None else None,
            )
            != expected
        ):
            raise ValueError(f"{mismatch}: {name}")
        return None

    names = sorted(inventory, key=lambda name: -inventory[name]["size"])
    workers = min(worker_count(), len(names))
    if workers < 2:
        reused = [size for name in names if (size := check(name)) is not None]
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            reused = [
                size
                for size in pool.map(check, names, buffersize=workers)
                if size is not None
            ]
    if reused and settings.echo is not None:
        print(
            f"inventory hashes: reused {len(reused)}/{len(names)} files, {sum(reused)} bytes",
            file=settings.echo,
            flush=True,
        )


def inventory_hash_generation(path: Path, expected: str, store: ProofStore):
    """Return the exact generation covered by a completed large-file hash."""
    from klab.corpus.release_receipt import lookup
    from klab.verification_proofs import artifact_fingerprint

    if not store.trusted(path):
        return None
    before = artifact_fingerprint(path)
    if not lookup(
        store, "inventory_hash", path, expected, [], skip_index_on_missing=True
    ).hit:
        return None
    if artifact_fingerprint(path) != before:
        raise ValueError(f"inventory file changed after verification: {path}")
    return before


def range_records(path: Path, start: int, end: int) -> Iterator[tuple[Any, int, int]]:
    """Yield (value, byte offset, byte length) for each nonblank JSON line in a range."""
    with path.open("rb") as stream:
        stream.seek(start)
        offset = start
        for raw in stream:
            if offset >= end:
                return
            position, offset = offset, offset + len(raw)
            if not raw.strip():
                continue
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError as error:
                raise ValueError(
                    f"invalid UTF-8 in {path} at byte {position}"
                ) from error
            try:
                yield json.loads(decoded), position, len(raw)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"malformed JSON in {path} at byte {position}: {error.msg}"
                ) from error


def line_boundaries(
    path: Path,
    every: int,
    *,
    checkpoints: ViewCheckpoints | None = None,
    progress: BuildProgress | None = None,
) -> tuple[list[int], int]:
    """Byte offsets of every `every`-th line start, and the file's line count."""
    from klab.verification_proofs import artifact_fingerprint

    generation = artifact_fingerprint(path) if checkpoints is not None else None
    state = checkpoints.restore() if checkpoints is not None else {}
    starts = state.get("starts", [0])
    lines = state.get("newlines", 0)
    position = state.get("position", 0)
    terminated = state.get("terminated", True)
    if state and (
        type(position) is not int
        or type(lines) is not int
        or position <= 0
        or not 0 <= lines <= position <= path.stat().st_size
        or type(terminated) is not bool
        or not isinstance(starts, list)
        or len(starts) != 1 + lines // every
        or starts[0] != 0
        or any(type(value) is not int or not 0 <= value <= position for value in starts)
        or any(a >= b for a, b in pairwise(starts))
    ):
        raise ValueError("invalid release view boundary checkpoint")
    target = (lines // every + 1) * every
    committed = position
    if progress is not None and position:
        progress.update(input_bytes_reused=position)

    with path.open("rb") as stream:

        def publish():
            if checkpoints is not None:
                if (
                    artifact_fingerprint(path) != generation
                    or artifact_fingerprint(stream.fileno()) != generation
                ):
                    raise ValueError("release view changed during boundary scan")
                checkpoints.commit(
                    {
                        "position": position,
                        "newlines": lines,
                        "starts": starts,
                        "terminated": terminated,
                    }
                )
            if progress is not None:
                progress.update(input_bytes=position - committed)
            return position

        if position:
            stream.seek(position)
        while block := stream.read(_LINE_SCAN_BYTES):
            newlines = block.count(b"\n")
            index, consumed = -1, 0
            while target - lines <= newlines:
                need = target - lines - consumed
                for _ in range(need):
                    index = block.find(b"\n", index + 1)
                consumed += need
                starts.append(position + index + 1)
                target += every
            lines += newlines
            position += len(block)
            terminated = block.endswith(b"\n")
            if (
                checkpoints is not None
                and position - committed >= _LINE_CHECKPOINT_BYTES
            ):
                committed = publish()
        if position != committed:
            publish()
    if not terminated:
        lines += 1
    if starts[-1] >= position:
        starts.pop()
    return starts, lines
