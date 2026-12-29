"""Read physical LF-delimited JSON records without Unicode line splitting.

Blank physical lines are ignored, as in the existing corpus JSONL readers.
The physical line number still includes them; source-row ordinals count only
nonblank records. Source bytes are never rewritten by this reader.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

if TYPE_CHECKING:
    from klab.corpus.hash_checkpoints import SemanticCheckpoint
    from klab.verification_proofs import ArtifactFingerprint


@dataclass(frozen=True)
class JSONLRecord:
    physical_line: int
    value: Any
    raw: bytes
    byte_offset: int = 0


def iter_lf_lines(
    stream: BinaryIO, *, max_record_bytes: int | None = None
) -> Iterator[tuple[int, bytes]]:
    """Yield raw physical lines, including blank lines and a final unterminated line."""
    if max_record_bytes is None:
        yield from enumerate(stream, 1)
        return
    if type(max_record_bytes) is not int or max_record_bytes <= 0:
        raise ValueError("record-byte cap must be a positive integer")
    physical_line = 0
    while raw := stream.readline(max_record_bytes + 1):
        if len(raw) > max_record_bytes:
            raise ValueError("JSONL record-byte cap exceeded")
        physical_line += 1
        yield physical_line, raw


def iter_jsonl_records(
    stream: BinaryIO,
    *,
    source: str,
    max_record_bytes: int | None = None,
    line_offset: int = 0,
) -> Iterator[JSONLRecord]:
    """Decode UTF-8 strictly and parse one JSON value per nonblank LF record."""
    offset = 0
    for physical_line, raw in iter_lf_lines(stream, max_record_bytes=max_record_bytes):
        physical_line += line_offset
        start = offset
        offset += len(raw)
        if not raw.strip():
            continue
        try:
            decoded = raw.decode("utf-8")
        except UnicodeDecodeError as error:
            raise ValueError(
                f"invalid UTF-8 in {source} physical line {physical_line}"
            ) from error
        try:
            value = json.loads(decoded)
        except json.JSONDecodeError as error:
            raise ValueError(
                f"malformed JSON in {source} physical line {physical_line}: {error.msg}"
            ) from error
        yield JSONLRecord(physical_line, value, raw, start)


def records_from_bytes(raw: bytes, *, source: str) -> Iterator[JSONLRecord]:
    return iter_jsonl_records(io.BytesIO(raw), source=source)


def iter_rows(path: Path) -> Iterator[Any]:
    """Yield each nonblank JSON value of a file."""
    for record in records_from_path(path):
        yield record.value


def read_rows(path: Path) -> list[Any]:
    return list(iter_rows(path))


class _HashingLines:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def readline(self, size=-1):
        raw = self.stream.readline(size)
        self.digest.update(raw)
        return raw

    def __iter__(self):
        return self

    def __next__(self):
        raw = self.readline()
        if not raw:
            raise StopIteration
        return raw


def records_from_path(
    path: Path,
    *,
    max_record_bytes: int | None = None,
    expected_sha256: str | None = None,
) -> Iterator[JSONLRecord]:
    """Validate the whole-file hash in the parsing pass, including blank lines."""
    with path.open("rb") as stream:
        reader = _HashingLines(stream) if expected_sha256 is not None else stream
        yield from iter_jsonl_records(
            reader, source=str(path), max_record_bytes=max_record_bytes
        )
        if expected_sha256 is not None and reader.digest.hexdigest() != expected_sha256:
            raise ValueError("JSONL source SHA-256 mismatch")


class _ReplayLines:
    """Hash the first visit to each byte of a line-oriented replay."""

    def __init__(self, stream: BinaryIO, checkpoint, state, digest):
        self.stream = stream
        self.digest = digest
        self.journal = checkpoint
        self.state = state
        self.origin = state.get("offset", 0)
        self.origin_line = state.get("physical_line", 0)
        self.hashed_through = self.origin
        self.completed = (0, 0)
        self.rewind()

    def rewind(self) -> None:
        self.stream.seek(self.origin)
        self.position = self.origin
        self.physical_line = self.origin_line

    def readline(self) -> bytes:
        raw = self.stream.readline()
        start = self.position
        self.position += len(raw)
        self.physical_line += bool(raw)
        if self.position > self.hashed_through:
            if self.digest is not None:
                self.digest.update(
                    raw
                    if start == self.hashed_through
                    else raw[self.hashed_through - start :]
                )
            self.hashed_through = self.position
        return raw

    def __iter__(self) -> Iterator[bytes]:
        return iter(self.readline, b"")

    def save(self, next_line: int, rows: int, source_line: int) -> None:
        self.journal.commit(
            {
                "offset": self.position,
                "physical_line": self.physical_line,
                "source_line": source_line,
                "next_line": next_line,
                "rows": rows,
                "hash": self.digest.checkpoint() if self.digest is not None else None,
            }
        )

    def finish(self, rows: int, source_line: int) -> str | None:
        if self.digest is None:
            return None
        from klab.corpus import hash_checkpoints

        if self.position != self.hashed_through:
            self.stream.seek(self.hashed_through)
            self.position = self.hashed_through
        boundary = self.origin + hash_checkpoints.CHECKPOINT_BYTES
        while block := self.stream.read(1024**2):
            self.digest.update(block)
            self.position += len(block)
            if (
                self.journal is not None
                and self.journal.writable
                and self.position >= boundary
            ):
                self.save(0, rows, source_line)
                boundary = self.position + hash_checkpoints.CHECKPOINT_BYTES
        return self.digest.hexdigest()


@contextmanager
def verified_line_replay(
    path: Path,
    *,
    expected_sha256: str,
    checkpoint: SemanticCheckpoint | None = None,
    byte_generation: ArtifactFingerprint | None = None,
) -> Iterator[_ReplayLines]:
    """Replay lines under a generation-matched byte proof or an independent hash."""
    from klab.verification_proofs import artifact_fingerprint

    with path.open("rb") as stream:
        before = artifact_fingerprint(stream.fileno())
        if byte_generation is not None and byte_generation != before:
            raise ValueError(f"source changed after inventory verification: {path}")
        state = checkpoint.open(stream) if checkpoint is not None else {}
        if state and (
            not 0 < state["offset"] <= before[0][4]
            or min(
                state["physical_line"],
                state["source_line"],
                state["rows"],
                state["next_line"],
            )
            < 0
            or (byte_generation is None and state["hash"]["size"] != state["offset"])
        ):
            raise ValueError("invalid raw replay checkpoint")
        digest = None
        if byte_generation is None:
            digest = (
                hashlib.sha256()
                if checkpoint is None
                else checkpoint.sha256(state.get("hash"))
            )
        reader = _ReplayLines(stream, checkpoint, state, digest)
        yield reader
        if digest is not None and reader.finish(*reader.completed) != expected_sha256:
            raise ValueError(f"source replay SHA-256 mismatch: {path}")
        if (
            artifact_fingerprint(stream.fileno()) != before
            or artifact_fingerprint(path) != before
        ):
            raise ValueError(f"source changed during replay: {path}")


class ForwardRows:
    """One-row replay cursor for callers ordered by nonblank source ordinal."""

    def __init__(self, rows: Iterator[JSONLRecord]):
        self.rows = rows
        self.failure: ValueError | None = None
        self.ordinal = 0
        self.current = None

    def get(self, ordinal: int) -> JSONLRecord:
        if self.failure is not None:
            raise self.failure
        if type(ordinal) is not int or ordinal < 1 or ordinal < self.ordinal:
            raise ValueError("source replay requires increasing positive row ordinals")
        while self.ordinal < ordinal:
            try:
                self.current = next(self.rows)
            except ValueError as error:
                # A failed record iterator cannot validate the remaining bytes.
                self.failure = error
                raise
            except StopIteration as error:
                raise ValueError(
                    "source replay row exceeds source inventory"
                ) from error
            self.ordinal += 1
        assert self.current is not None
        return self.current


@contextmanager
def forward_rows(
    path: Path, *, max_record_bytes: int | None, expected_sha256: str
) -> Iterator[ForwardRows]:
    """Validate skipped/trailing rows and close the reader on every exit path."""
    with path.open("rb") as stream:
        before = os.fstat(stream.fileno())
        reader = _HashingLines(stream)
        with closing(
            iter_jsonl_records(
                reader, source=str(path), max_record_bytes=max_record_bytes
            )
        ) as rows:
            cursor = ForwardRows(rows)
            yield cursor
            if cursor.failure is not None:
                raise cursor.failure
            # Preserve complete JSON validation even for rows with no kept document.
            for _ in rows:
                pass
        # The digest covers consumed bytes. Metadata checks are best effort
        # for concurrent edits to buffered data. Snapshots must be immutable.
        after = os.fstat(stream.fileno())
        if (
            reader.digest.hexdigest() != expected_sha256
            or before.st_size != after.st_size
            or before.st_mtime_ns != after.st_mtime_ns
            or before.st_ctime_ns != after.st_ctime_ns
            or not os.path.samestat(after, path.stat())
        ):
            raise ValueError("source replay file changed")
