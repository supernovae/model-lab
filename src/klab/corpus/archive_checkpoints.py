"""Signed member groups inside the pinned archive's private staging generation."""

import sys
from pathlib import Path
from typing import Any

from klab.canonical import canonical_json
from klab.corpus.acquisition_parts import CheckedCheckpoint, PinnedBody, PinnedBodyParts
from klab.result_publication import sync_directory
from klab.training.manifest import sha256_file
from klab.verification_proofs import ProofStore

MEMBERS_PER_CHECKPOINT = 128
BYTES_PER_CHECKPOINT = 64 * 1024**2


def archive_checkpoint_limit(members: int, output_bytes: int) -> int:
    """Cap optional recovery metadata independently of selected payload bytes."""
    if members < MEMBERS_PER_CHECKPOINT and output_bytes < BYTES_PER_CHECKPOINT:
        return 0
    return min(64 * 1024**2, members * 4096)


class ArchiveCheckpoints:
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
        self.number = 0
        self.receipt_bytes = 0
        self.previous: dict[str, Any] | None = None
        self.loaded = False
        self.pending: list[CheckedCheckpoint[dict[str, Any]]] = []
        self.pending_bytes = 0
        self.unavailable = False

    def require_body(self) -> None:
        if not self.body.matches(self.parts.body):
            raise ValueError("pinned archive body changed during extraction")

    @property
    def receipt(self) -> Path:
        return self.proofs.directory / f"archive-members-{self.number:012d}.json"

    def reuse(
        self, path: Path, member: str, size: int
    ) -> CheckedCheckpoint[dict[str, Any]] | None:
        if not self.loaded:
            self.previous = self.proofs.load(self.receipt)
            self.loaded = True
        if self.previous is None:
            return None
        try:
            if (
                self.previous["binding"] != self.binding
                or self.previous["group"] != self.number
            ):
                return None
            row = self.previous["members"][len(self.pending)]
            entry = row["entry"]
            if entry["path"] != member or entry["size"] != size:
                return None
            checked = CheckedCheckpoint(
                path, entry, tuple(tuple(values) for values in row["fingerprint"])
            )
            return checked if checked.matches(path) else None
        except KeyError, TypeError, IndexError:
            return None

    def append(self, checked: CheckedCheckpoint[dict[str, Any]]) -> None:
        self.pending.append(checked)
        self.pending_bytes += checked.value["size"]
        if (
            len(self.pending) >= MEMBERS_PER_CHECKPOINT
            or self.pending_bytes >= BYTES_PER_CHECKPOINT
        ):
            self._commit()
            self.number += 1
            self.previous = None
            self.loaded = False
            self.pending.clear()
            self.pending_bytes = 0

    def _commit(self) -> None:
        if self.unavailable:
            return
        payload = {
            "binding": self.binding,
            "group": self.number,
            "members": [
                {
                    "entry": item.value,
                    "fingerprint": [list(row) for row in item.fingerprint],
                }
                for item in self.pending
            ],
        }
        size = len(canonical_json(payload)) + 128  # Signed envelope and newline.
        if self.receipt_bytes + size > self.limit:
            self._disable("archive checkpoint metadata cap exhausted")
            return
        self.receipt_bytes += size
        if payload == self.previous:
            return
        staging = self.parts.staging.resolve(strict=True)
        directories = {
            directory
            for item in self.pending
            for directory in item.path.parents
            if directory.is_relative_to(staging)
        }
        for directory in sorted(directories, key=lambda path: -len(path.parts)):
            sync_directory(directory)

        def unchanged() -> bool:
            self.require_body()
            return all(item.matches(item.path) for item in self.pending)

        try:
            if not self.proofs.publish(self.receipt, payload, before_replace=unchanged):
                self._disable("signed archive checkpoint unavailable")
                return
        except OSError as error:
            self._disable(f"cannot write signed archive checkpoint ({error})")
            return
        sync_directory(self.proofs.directory.parent)
        sync_directory(self.parts.root)

    def _disable(self, reason: str) -> None:
        print(f"{reason}: {self.parts.root}", file=sys.stderr)
        self.unavailable = True
