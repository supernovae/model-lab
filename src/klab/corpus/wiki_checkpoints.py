"""Signed output prefixes for sequential MediaWiki and Wikimedia selection."""

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

from klab.canonical import canonical_digest, canonical_json
from klab.corpus.acquisition_parts import CheckedCheckpoint, PinnedBody, PinnedBodyParts
from klab.corpus.view_checkpoints import ViewOutput
from klab.result_publication import sync_directory
from klab.safe_io import symlinked
from klab.training.manifest import sha256_file
from klab.verification_proofs import ProofStore, artifact_fingerprint

_PAGES = 4096
_ROWS = 128
_BYTES = 64 * 1024**2


def wiki_checkpoint_limit(spec: Any) -> int:
    groups = (
        spec.max_scanned_pages // _PAGES
        + spec.max_selected_pages // _ROWS
        + spec.max_emitted_bytes // _BYTES
    )
    return (
        min(64 * 1024**2, spec.max_selected_pages * 512 + groups * 1024)
        if groups
        else 0
    )


@dataclass(frozen=True)
class WrittenWiki:
    file: CheckedCheckpoint[dict[str, Any]]
    pages: list[dict[str, str]]


class WikiCheckpoints:
    def __init__(
        self, parts: PinnedBodyParts, body: CheckedCheckpoint[PinnedBody], limit: int
    ) -> None:
        self.parts = parts
        self.body = body
        self.limit = limit
        self.proofs = ProofStore(parts.root)
        self.binding = {
            "request": parts.identity,
            "body_sha256": body.value.sha256,
            "checkpoint_producer": sha256_file(Path(__file__)),
        }
        self.number = self.scanned = self.rows = self.receipt_bytes = 0
        self.previous: str | None = None
        self.written: WrittenWiki | None = None
        self.writable = limit > 0

    @property
    def receipt(self) -> Path:
        return self.proofs.directory / f"wiki-output-{self.number:012d}.json"

    def require_body(self) -> None:
        if not self.body.matches(self.parts.body):
            raise ValueError("pinned wiki body changed during extraction")

    def open(self, path: Path) -> BinaryIO:
        self.require_body()
        if symlinked(self.proofs.directory):
            raise ValueError("unsafe wiki checkpoint directory")
        self.path = path.absolute()
        existing = self.parts.staged_file_size(self.path)
        return self.path.open("x+b" if existing is None else "r+b")

    def restore(
        self,
        stream: BinaryIO,
        rows: list[dict[str, str]],
        limits: tuple[int, int, int, int],
    ) -> None:
        _, scan_limit, row_limit, output_limit = limits
        self.output = ViewOutput(stream)
        generation = artifact_fingerprint(stream.fileno())
        while (proof := self.proofs.load(self.receipt)) is not None:
            if (
                proof.get("binding") != self.binding
                or proof.get("previous") != self.previous
            ):
                break
            added, scanned, part = proof["pages"], proof["scanned"], proof["output"]
            if (
                not self.scanned < scanned <= scan_limit
                or len(rows) + len(added) > row_limit
                or len(added) > scanned - self.scanned
                or not self.output.offset <= part["end"] <= output_limit
            ):
                break
            digest = self.output.validated_prefix(part)
            if digest is None:
                break
            rows.extend(added)
            self.output.whole = digest
            self.output.offset = part["end"]
            self.scanned = scanned
            self.rows = len(rows)
            self.previous = canonical_digest(proof)
            self.receipt_bytes += self.receipt.stat().st_size
            self.number += 1
        if artifact_fingerprint(self.path) != generation:
            raise ValueError("wiki output changed during checkpoint verification")
        stream.seek(self.output.offset)
        if os.fstat(stream.fileno()).st_size != self.output.offset:
            stream.truncate()

    def commit(self, scanned: int, rows: list[dict[str, str]], emitted: int) -> None:
        if not self.writable or (
            scanned - self.scanned < _PAGES
            and len(rows) - self.rows < _ROWS
            and emitted - self.output.offset < _BYTES
        ):
            return
        payload = {
            "binding": self.binding,
            "previous": self.previous,
            "scanned": scanned,
            "pages": rows[self.rows :],
            "output": self.output.seal(),
        }
        size = len(canonical_json(payload)) + 128
        if size > 16 * 1024**2 or self.receipt_bytes + size > self.limit:
            self._disable("wiki checkpoint metadata cap exhausted")
            return
        stamp = artifact_fingerprint(self.output.stream.fileno())

        def unchanged() -> bool:
            self.require_body()
            return artifact_fingerprint(self.path) == stamp

        if not self.number:
            sync_directory(self.path.parent)
            sync_directory(self.parts.staging)
        try:
            published = self.proofs.publish(
                self.receipt, payload, before_replace=unchanged
            )
        except OSError as error:
            self._disable(f"cannot write signed wiki checkpoint ({error})")
            return
        if not published:
            self._disable("signed wiki checkpoint unavailable")
            return
        if self.number == 0:
            sync_directory(self.proofs.directory.parent)
            sync_directory(self.parts.root)
        self.receipt_bytes += size
        self.scanned = scanned
        self.rows = len(rows)
        self.output.offset = emitted
        self.previous = canonical_digest(payload)
        self.number += 1

    def finish(self, rows: list[dict[str, str]], emitted: int) -> None:
        self.require_body()
        self.output.offset = emitted
        digest = self.output.file_digest()
        self.written = WrittenWiki(
            CheckedCheckpoint(
                self.path,
                {"path": self.path.name, "sha256": digest.sha256, "size": digest.size},
                digest.generation,
            ),
            rows,
        )

    def _disable(self, reason: str) -> None:
        print(f"{reason}: {self.parts.root}", file=sys.stderr)
        self.writable = False
