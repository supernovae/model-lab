"""Private staging and checkpoints for pinned, bounded acquisition."""

from __future__ import annotations

import fcntl
import hashlib
import os
import re
import shutil
import stat
import sys
import tempfile
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psutil

from klab.canonical import canonical_digest, canonical_json
from klab.corpus.project import HFBoundedShard, PdfAcquisition, PdfDocument
from klab.result_publication import (
    read_canonical,
    sync_directory,
    write_bytes_exclusive,
)
from klab.safe_io import rename_noreplace, symlinked
from klab.training.manifest import sha256_file
from klab.verification_proofs import (
    ArtifactFingerprint,
    ProofStore,
    artifact_fingerprint,
    writable_by_others,
)

_DISPOSABLE_STAGING = ".disposable-staging"
_DISPOSABLE_ATTEMPT_PREFIX = "snapshot-"


def _checkpoint_fingerprint(path: Path) -> ArtifactFingerprint | None:
    try:
        return artifact_fingerprint(path)
    except OSError, ValueError:
        return None


@dataclass(frozen=True)
class CheckedCheckpoint[T]:
    """Verification evidence bound to the observed artifact generation."""

    path: Path
    value: T
    fingerprint: ArtifactFingerprint | None

    def matches(self, path: Path, *, renamed: bool = False) -> bool:
        if not renamed and self.path != path:
            return False
        return self._matches_fingerprint(_checkpoint_fingerprint(path), renamed=renamed)

    def _matches_fingerprint(
        self, current: ArtifactFingerprint | None, *, renamed: bool
    ) -> bool:
        if self.fingerprint is None or current is None:
            return False
        if renamed:
            # The atomic directory rename can change the root's ctime.
            # Require the same inode and all other metadata, including member ctimes.
            return (
                current[0][:-1] == self.fingerprint[0][:-1]
                and current[1:] == self.fingerprint[1:]
            )
        return current == self.fingerprint

    def after_rename(self, path: Path) -> CheckedCheckpoint[T]:
        """Bind checked bytes to the same artifact after an atomic rename."""
        current = _checkpoint_fingerprint(path)
        if not self._matches_fingerprint(current, renamed=True):
            raise ValueError(f"checkpoint changed during promotion: {path}")
        return CheckedCheckpoint(path, self.value, current)


def check_checkpoint[T](
    path: Path, verify: Callable[[Path], T | None]
) -> CheckedCheckpoint[T] | None:
    before = _checkpoint_fingerprint(path)
    value = verify(path)
    if value is None:
        return None
    if before is not None and before != _checkpoint_fingerprint(path):
        raise ValueError(f"checkpoint changed during verification: {path}")
    return CheckedCheckpoint(path, value, before)


class AcquisitionParts:
    """Keep completed parts in a private staging tree until snapshot publication."""

    def __init__(self, parent: Path, identity: str, *, adapter: str):
        self.adapter = adapter
        self.root = parent / f".{adapter}-parts-{identity}"
        self.staging = self.root / "snapshot"
        self.identity = identity

    def _check_root(self) -> None:
        if symlinked(self.staging):
            raise ValueError(f"unsafe acquisition checkpoint root: {self.root}")
        for path in (self.root, self.staging):
            try:
                info = path.lstat()
            except FileNotFoundError:
                continue
            if (
                not stat.S_ISDIR(info.st_mode)
                or info.st_uid != os.getuid()
                or stat.S_IMODE(info.st_mode) != 0o700
            ):
                raise ValueError(
                    f"acquisition checkpoint must be privately owned: {path}"
                )

    def staged_file_size(self, path: Path) -> int | None:
        if symlinked(path):
            raise ValueError(f"unsafe acquisition checkpoint file: {path}")
        try:
            info = path.lstat()
        except FileNotFoundError:
            return None
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
        ):
            raise ValueError(f"unsafe acquisition checkpoint file: {path}")
        return info.st_size

    def verified_size(self, path: Path, expected: str, limit: int) -> int | None:
        self._check_root()
        size = self.staged_file_size(path)
        return (
            size
            if size is not None and size <= limit and sha256_file(path) == expected
            else None
        )

    def sync_path(self, path: Path) -> None:
        parent = path.parent
        while parent != self.root:
            sync_directory(parent)
            parent = parent.parent


@dataclass(frozen=True)
class PinnedBody:
    sha256: str
    size: int
    sha1: str | None = None


class PinnedBodyParts(AcquisitionParts):
    """Retain one pinned input independently of its derived snapshot."""

    BODY_PROOF_BYTES = 4096

    def __init__(
        self,
        parent: Path,
        identity: str,
        *,
        adapter: str,
        name: str,
        sha256: str | None,
        max_bytes: int,
        sha1: str | None = None,
    ):
        super().__init__(parent, identity, adapter=adapter)
        self.name = name
        self.sha256 = sha256
        self.sha1 = sha1
        self.max_bytes = max_bytes
        self.body = self.root / "input" / name
        self.manifest = self.staging / "manifest.json"

    @property
    def download(self) -> Path:
        return self.body.with_name(
            ".download" if self.body.name != ".download" else ".partial-download"
        )

    @property
    def cache_download(self) -> Path:
        return self.body.with_name(".cache-download")

    def checked_body(
        self, previous: CheckedCheckpoint[PinnedBody] | None = None
    ) -> CheckedCheckpoint[PinnedBody] | None:
        self._check_root()
        if previous is not None and previous.matches(self.body):
            return previous
        return check_checkpoint(self.body, self._verify_body)

    @property
    def body_proof(self) -> Path:
        return ProofStore(self.root).directory / "pinned-body-v1.json"

    def reuse_body_proof(self) -> CheckedCheckpoint[PinnedBody] | None:
        """Look up a signed pin check for the current private body generation."""
        self._check_root()
        proofs = ProofStore(self.root)
        if not proofs.trusted(self.body):
            return None
        receipt = self.body_proof
        try:
            if (
                not proofs.trusted(receipt)
                or receipt.stat().st_size > self.BODY_PROOF_BYTES
            ):
                return None
        except OSError:
            return None
        proof = proofs.load(receipt)
        if proof is None or proof.get("request") != self.identity:
            return None
        try:
            body = PinnedBody(**proof["body"])
            stamp = tuple(tuple(row) for row in proof["generation"])
        except KeyError, TypeError:
            return None
        if (
            body.sha1 != self.sha1
            or (self.sha256 is not None and body.sha256 != self.sha256)
            or self.staged_file_size(self.body) != body.size
            or body.size > self.max_bytes
        ):
            return None
        checked = CheckedCheckpoint(self.body, body, stamp)
        return checked if checked.matches(self.body) else None

    def record_body_proof(self, body: CheckedCheckpoint[PinnedBody]) -> None:
        """Record bytes already pinned and synced by the acquisition writer."""
        proofs = ProofStore(self.root)
        try:
            recorded = proofs.trusted(self.body) and proofs.publish(
                self.body_proof,
                {
                    "request": self.identity,
                    "body": {
                        "size": body.value.size,
                        "sha1": body.value.sha1,
                        "sha256": body.value.sha256,
                    },
                    "generation": body.fingerprint,
                },
                before_replace=lambda: body.matches(self.body),
            )
            if recorded:
                sync_directory(proofs.directory.parent)
                sync_directory(self.root)
                return
        except OSError as error:
            print(
                f"cannot record pinned body proof at {self.body}: {error}",
                file=sys.stderr,
            )
            return
        print(f"signed pinned body proof unavailable at {self.body}", file=sys.stderr)

    def _sibling_parts(self, root: Path) -> PinnedBodyParts | None:
        prefix = f".{self.adapter}-parts-"
        identity = root.name.removeprefix(prefix)
        if (
            root == self.root
            or root.parent != self.root.parent
            or not root.name.startswith(prefix)
            or not re.fullmatch(r"[0-9a-f]{64}", identity)
        ):
            return None
        return PinnedBodyParts(
            root.parent,
            identity,
            adapter=self.adapter,
            name=self.name,
            sha256=self.sha256,
            max_bytes=self.max_bytes,
            sha1=self.sha1,
        )

    def checked_previous_body(self) -> CheckedCheckpoint[PinnedBody] | None:
        """Check at most one older body against this request's pins and size cap."""
        parent = self.root.parent
        if not parent.is_dir():
            return None
        device = (self.root if self.root.exists() else parent).stat().st_dev
        newest: tuple[int, str] | None = None
        candidate = None
        for root in parent.glob(f".{self.adapter}-parts-*"):
            sibling = self._sibling_parts(root)
            if sibling is None:
                continue
            try:
                if sibling.staged_file_size(sibling.body) is None:
                    continue
                sibling._check_root()
                info = sibling.body.lstat()
            except OSError, ValueError:
                continue
            if info.st_size > self.max_bytes or info.st_dev != device:
                continue
            rank = (info.st_mtime_ns, root.name)
            if newest is None or rank > newest:
                newest, candidate = rank, sibling
        if candidate is None:
            return None
        try:
            return candidate.checked_body()
        except (OSError, ValueError) as error:
            print(
                f"cannot reuse staged acquisition body at {candidate.body}: {error}",
                file=sys.stderr,
            )
            return None

    def adopt_previous_body(
        self, checked: CheckedCheckpoint[PinnedBody]
    ) -> CheckedCheckpoint[PinnedBody]:
        """Move a verified body while holding the source's shared adapter lock."""
        sibling = self._sibling_parts(checked.path.parent.parent)
        if (
            sibling is None
            or sibling.body != checked.path
            or sibling.staged_file_size(checked.path) != checked.value.size
        ):
            raise ValueError(
                f"previous acquisition body changed before reuse: {checked.path}"
            )
        sibling._check_root()
        self.body.parent.mkdir(exist_ok=True)
        sync_directory(self.root)
        promoted = self.promote_body(checked)
        sync_directory(checked.path.parent)
        print(f"reused verified acquisition body from {checked.path}", file=sys.stderr)
        sibling._reclaim_empty()
        return promoted

    def reclaim_empty_previous(self, root: Path) -> bool:
        """Remove an abandoned empty generation under the source adapter lock."""
        sibling = self._sibling_parts(root)
        return sibling is not None and sibling._reclaim_empty()

    def _reclaim_empty(self) -> bool:
        # Walk only the known scaffold. An unexpected entry can be usable work,
        # and even a large files directory only needs one entry to retain it.
        scaffold = {
            self.root: ("input", "snapshot", "cache"),
            self.root / "input": (),
            self.staging: ("files",),
            self.staging / "files": (),
            self.root / "cache": ("verification-v1",),
            self.body_proof.parent: (),
        }
        empty = []
        try:
            self._check_root()
            if not self.body.exists() and ProofStore(self.root).trusted(
                self.body_proof
            ):
                self.body_proof.unlink(missing_ok=True)
            for path, allowed in scaffold.items():
                try:
                    info = path.lstat()
                except FileNotFoundError:
                    continue
                if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
                    return False
                with os.scandir(path) as entries:
                    if any(entry.name not in allowed for entry in entries):
                        return False
                empty.append(path)
            if not empty:
                return False
            for path in reversed(empty):
                path.rmdir()
            sync_directory(self.root.parent)
        except (OSError, ValueError) as error:
            print(
                f"cannot reclaim empty acquisition staging at {self.root}: {error}",
                file=sys.stderr,
            )
            return False
        print(f"reclaimed empty acquisition staging at {self.root}", file=sys.stderr)
        return True

    def promote_body(
        self, checked: CheckedCheckpoint[PinnedBody]
    ) -> CheckedCheckpoint[PinnedBody]:
        if not checked.matches(checked.path):
            raise ValueError(f"checkpoint changed before promotion: {checked.path}")
        rename_noreplace(checked.path, self.body)
        sync_directory(self.body.parent)
        return checked.after_rename(self.body)

    def recover_download(self) -> CheckedCheckpoint[PinnedBody] | None:
        """Recheck the official-download candidate before discarding it."""
        self._check_root()
        self.staged_file_size(self.cache_download)
        self.cache_download.unlink(missing_ok=True)
        checked = check_checkpoint(self.download, self._verify_body)
        if checked is None:
            self.download.unlink(missing_ok=True)
            return None
        with self.download.open("rb") as body:
            os.fsync(body.fileno())
        return self.promote_body(checked)

    def _verify_body(self, path: Path) -> PinnedBody | None:
        if self.sha1 is None:
            assert self.sha256 is not None
            size = self.verified_size(path, self.sha256, self.max_bytes)
            return PinnedBody(self.sha256, size) if size is not None else None
        size = self.staged_file_size(path)
        if size is None or size > self.max_bytes:
            return None
        sha1 = hashlib.sha1()
        sha256 = sha256_file(path, hash_chunk=sha1.update)
        if sha1.hexdigest() != self.sha1 or (self.sha256 and sha256 != self.sha256):
            return None
        return PinnedBody(sha256, size, self.sha1)

    def manifest_size(self) -> int | None:
        self._check_root()
        return self.staged_file_size(self.manifest)

    def reset_derivation(self, *, keep_members: bool = False) -> None:
        self.manifest.unlink(missing_ok=True)
        if keep_members:
            return
        files = self.staging / "files"
        if files.exists() or files.is_symlink():
            shutil.rmtree(files)

    def discard_body(self) -> None:
        # The directory removal on success also handles unsafe input entries
        # without following links.
        if symlinked(self.body.parent):
            return
        try:
            self.body.unlink()
        except FileNotFoundError:
            return
        sync_directory(self.body.parent)

    def reclaim_published(self) -> None:
        """A moved snapshot leaves no usable derivation in this request root."""
        if not self.root.exists() or self.staging.exists():
            return
        with _parts_lock(self) as locked:
            if not locked:
                print(
                    f"existing acquisition staging retained at {self.root}",
                    file=sys.stderr,
                )
                return
            if self.root.exists() and not self.staging.exists():
                shutil.rmtree(self.root)
                sync_directory(self.root.parent)


class ReceiptedParts(AcquisitionParts):
    """Bind derived output receipts to their request and logical part."""

    def __init__(
        self,
        parent: Path,
        identity: str,
        *,
        adapter: str,
        receipt_limit: int | None,
    ):
        super().__init__(parent, identity, adapter=adapter)
        self.receipt_limit = receipt_limit

    def _marker(self, name: str) -> Path:
        return self.root / ("part-" + canonical_digest(name) + ".json")

    def _read_result(self, name: str) -> dict[str, Any] | None:
        self._check_root()
        marker = self._marker(name)
        try:
            if (
                self.receipt_limit is not None
                and marker.stat().st_size > self.receipt_limit
            ):
                return None
            entry = read_canonical(marker)
            body = entry["body"]
            if (
                canonical_digest(body) != entry["sha256"]
                or body["identity"] != self.identity
                or body["part"] != name
                or not isinstance(body["result"], dict)
            ):
                return None
            return body["result"]
        except FileNotFoundError, ValueError, TypeError, KeyError:
            return None

    def _discard_marker(self, name: str) -> bool:
        try:
            self._marker(name).unlink()
        except FileNotFoundError:
            return False
        return True

    def receipt_bytes(self) -> int:
        self._check_root()
        return sum(path.lstat().st_size for path in self.root.glob("part-*.json"))

    def _commit(self, name: str, output: Path, result: dict[str, Any]) -> None:
        self.sync_path(output)
        body = {"identity": self.identity, "part": name, "result": result}
        encoded = (
            canonical_json({"body": body, "sha256": canonical_digest(body)}) + b"\n"
        )
        if (
            self.receipt_limit is not None
            and self.receipt_bytes() + len(encoded) > self.receipt_limit
        ):
            raise ValueError("acquisition step checkpoint metadata cap exceeded")
        write_bytes_exclusive(self._marker(name), encoded)


class HFParts(ReceiptedParts):
    """Keep receipts for selected rows and verify the raw bodies of unfinished shards."""

    def __init__(
        self, parent: Path, identity: str, *, receipt_limit: int | None = None
    ):
        super().__init__(parent, identity, adapter="hf", receipt_limit=receipt_limit)

    def body(self, shard: HFBoundedShard) -> Path:
        return self.staging / "hf-input" / shard.path

    def output(self, shard: HFBoundedShard) -> Path:
        return self.staging / "files" / (shard.path + ".sample.jsonl")

    def verified_body(self, shard: HFBoundedShard) -> int | None:
        return self.verified_size(
            self.body(shard), shard.expected_sha256.lower(), shard.max_shard_bytes
        )

    def verified_part(
        self,
        shard: HFBoundedShard,
        max_bytes: int,
    ) -> tuple[dict[str, Any] | None, dict[str, Any]] | None:
        result = self._read_result(shard.path)
        if result is None:
            return None
        try:
            inventory, receipt = result["inventory"], result["receipt"]
            if (
                receipt["source_shard_path"] != shard.path
                or receipt["source_shard_sha256"] != shard.expected_sha256.lower()
                or receipt["output_path"] != (inventory["path"] if inventory else None)
                or not isinstance(receipt["selected_rows"], list)
                or bool(receipt["selected_rows"]) != (inventory is not None)
            ):
                return None
            if inventory is not None:
                path = self.output(shard)
                size = self.verified_size(path, inventory["sha256"], max_bytes)
                if (
                    size is None
                    or size != inventory["size"]
                    or inventory["path"] != shard.path + ".sample.jsonl"
                ):
                    return None
            elif self.output(shard).exists() or self.output(shard).is_symlink():
                return None
            return inventory, receipt
        except FileNotFoundError, ValueError, TypeError, KeyError:
            return None

    def discard_marker(self, shard: HFBoundedShard) -> bool:
        return self._discard_marker(shard.path)

    def commit(
        self,
        shard: HFBoundedShard,
        inventory: dict[str, Any] | None,
        receipt: dict[str, Any],
    ) -> None:
        self._commit(
            shard.path, self.output(shard), {"inventory": inventory, "receipt": receipt}
        )


def pinned_pdf_path(name: str) -> str:
    """Relative path of the original PDF in a snapshot's pinned inventory."""
    return name.removesuffix(".txt") + ".pdf"


class PDFParts(ReceiptedParts):
    """Checkpoints for pinned PDF bodies and completed text extraction."""

    def __init__(
        self, parent: Path, identity: str, *, receipt_limit: int | None = None
    ):
        super().__init__(parent, identity, adapter="pdf", receipt_limit=receipt_limit)

    def body(self, document: PdfDocument) -> Path:
        return self.staging / "pinned" / pinned_pdf_path(document.name)

    def output(self, document: PdfDocument) -> Path:
        return self.staging / "files" / document.name

    def verified_document(
        self, document: PdfDocument, spec: PdfAcquisition
    ) -> tuple[int | None, tuple[str, int, int] | None]:
        """Return verified original bytes and, when valid, the extracted text receipt."""
        body_size = self.verified_size(
            self.body(document), document.expected_sha256, document.max_bytes
        )
        if body_size is None:
            return None, None
        return body_size, self._verified_text(document, spec)

    def _verified_text(
        self, document: PdfDocument, spec: PdfAcquisition
    ) -> tuple[str, int, int] | None:
        result = self._read_result(document.name)
        if result is None:
            return None
        try:
            pages, digest = result["pages"], result["text_sha256"]
            if type(pages) is not int or not 0 < pages <= spec.max_pages:
                return None
            size = self.verified_size(
                self.output(document), digest, spec.max_text_bytes
            )
            if size is None or size != result["text_bytes"]:
                return None
            return digest, size, pages
        except TypeError, KeyError:
            return None

    def discard_marker(self, document: PdfDocument) -> bool:
        return self._discard_marker(document.name)

    def commit(self, document: PdfDocument, digest: str, size: int, pages: int) -> None:
        self._commit(
            document.name,
            self.output(document),
            {"pages": pages, "text_sha256": digest, "text_bytes": size},
        )


@contextmanager
def _acquisition_lock(path: Path) -> Iterator[bool]:
    descriptor = os.open(
        path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600
    )
    try:
        info = os.fstat(descriptor)
        if (
            not stat.S_ISREG(info.st_mode)
            or info.st_uid != os.getuid()
            or info.st_nlink != 1
            or writable_by_others(info)
        ):
            raise ValueError(f"unsafe acquisition staging lock: {path}")
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
        else:
            yield True
    finally:
        os.close(descriptor)


@contextmanager
def _parts_lock(parts: AcquisitionParts) -> Iterator[bool]:
    parts._check_root()
    with _acquisition_lock(
        parts.root.parent / f".{parts.adapter}-parts.lock"
    ) as locked:
        if locked:
            parts._check_root()
        yield locked


def _staging_inventory(directory: Path, device: int) -> tuple[int, int]:
    files = size = 0
    with os.scandir(directory) as entries:
        for entry in entries:
            info = entry.stat(follow_symlinks=False)
            if info.st_dev != device or info.st_uid != os.getuid():
                raise ValueError(f"unsafe acquisition staging entry: {entry.path}")
            if stat.S_ISDIR(info.st_mode):
                nested_files, nested_size = _staging_inventory(Path(entry.path), device)
                files += nested_files
                size += nested_size
            elif stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                files += 1
                size += info.st_size
            else:
                raise ValueError(f"unsafe acquisition staging entry: {entry.path}")
    return files, size


def prune_staging_generation(
    current: AcquisitionParts, identity: str, *, apply: bool
) -> dict[str, Any]:
    """Inspect or discard one expressly selected older checkpoint generation."""
    if not re.fullmatch(r"[0-9a-f]{64}", identity):
        raise ValueError("an exact 64-character staging generation is required")
    if identity == current.identity:
        raise ValueError("the current acquisition staging generation is protected")
    parent = current.root.parent
    target = AcquisitionParts(parent, identity, adapter=current.adapter)
    target._check_root()
    info = parent.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or writable_by_others(info)
    ):
        raise ValueError(f"unsafe acquisition staging parent: {parent}")
    with _parts_lock(target) if apply else nullcontext(True) as locked:
        if not locked:
            raise ValueError("another acquisition is writing this source")
        if target.root.lstat().st_dev != info.st_dev:
            raise ValueError(
                f"acquisition staging uses another filesystem: {target.root}"
            )
        root = target.root.absolute()
        for partition in psutil.disk_partitions(all=True):
            if Path(partition.mountpoint).is_relative_to(root):
                raise ValueError(
                    f"mounted acquisition staging entry: {partition.mountpoint}"
                )
        files, size = _staging_inventory(target.root, info.st_dev)
        if apply:
            if not shutil.rmtree.avoids_symlink_attacks:
                raise ValueError("safe directory removal is unavailable on this host")
            shutil.rmtree(target.root)
            sync_directory(parent)
    return {
        "adapter": current.adapter,
        "generation": identity,
        "path": str(target.root),
        "files": files,
        "logical_bytes": size,
        "removed": apply,
    }


@contextmanager
def _disposable_lock(parent: Path) -> Iterator[bool]:
    info = parent.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or writable_by_others(info)
        or symlinked(parent)
    ):
        raise ValueError(f"unsafe acquisition staging parent: {parent}")
    with _acquisition_lock(parent / f"{_DISPOSABLE_STAGING}.lock") as locked:
        yield locked


def _check_disposable_root(root: Path, *, create: bool) -> bool:
    if create:
        root.mkdir(mode=0o700, exist_ok=True)
    info = root.lstat()
    recovery = "Stop acquisitions for this source, then inspect and move the staging directory aside before retrying."
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.getuid()
        or stat.S_IMODE(info.st_mode) & 0o077
    ):
        raise ValueError(f"unsafe acquisition staging directory: {root}. {recovery}")
    # An empty marker is created atomically in the private staging directory.
    # Keep it outside the payload so it survives publication or interrupted cleanup.
    owner = root / ".klab-disposable"
    if not os.path.lexists(owner) and not any(root.iterdir()):
        if not create:
            return False
        with owner.open("xb"):
            pass
        sync_directory(root)
        sync_directory(root.parent)
    try:
        info = owner.lstat()
    except FileNotFoundError as error:
        raise ValueError(
            f"unmarked acquisition staging directory: {root}. {recovery}"
        ) from error
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or info.st_size != 0
    ):
        raise ValueError(
            f"invalid acquisition staging owner marker: {owner}. {recovery}"
        )
    return True


def _discard_disposable_snapshot(snapshot: Path) -> bool:
    try:
        info = snapshot.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid():
        raise ValueError(f"unsafe acquisition staging payload: {snapshot}")
    shutil.rmtree(snapshot)
    return True


def _reclaim_disposable_attempts(root: Path) -> None:
    removed = False
    for snapshot in root.glob(f"{_DISPOSABLE_ATTEMPT_PREFIX}*"):
        if _discard_disposable_snapshot(snapshot):
            removed = True
            print(
                f"reclaimed abandoned acquisition staging at {snapshot}",
                file=sys.stderr,
            )
    if removed:
        sync_directory(root)


def reclaim_disposable_staging(parent: Path) -> None:
    """Reclaim a stopped attempt without disturbing a live writer or checkpoints."""
    root = parent / _DISPOSABLE_STAGING
    if not os.path.lexists(root):
        return
    try:
        with _disposable_lock(parent) as locked:
            if locked and _check_disposable_root(root, create=False):
                _reclaim_disposable_attempts(root)
    except (OSError, ValueError) as error:
        print(f"cannot reclaim acquisition staging at {root}: {error}", file=sys.stderr)


@contextmanager
def acquisition_staging(parent: Path, parts: AcquisitionParts | None) -> Iterator[Path]:
    for sibling in sorted((*parent.glob(".acquire-*"), *parent.glob(".reuse-*"))):
        if not sibling.is_symlink() and sibling.is_dir():
            print(
                f"existing acquisition staging retained at {sibling}",
                file=sys.stderr,
            )
    if parts is None:
        root = parent / _DISPOSABLE_STAGING
        with _disposable_lock(parent) as locked:
            if not locked:
                raise ValueError("another acquisition is writing this source")
            _check_disposable_root(root, create=True)
            _reclaim_disposable_attempts(root)
            # Give each attempt its own publication path even if a filesystem
            # fails to coordinate locks across its clients.
            snapshot = Path(
                tempfile.mkdtemp(prefix=_DISPOSABLE_ATTEMPT_PREFIX, dir=root)
            )
            sync_directory(root)
            try:
                yield snapshot
            finally:
                _discard_disposable_snapshot(snapshot)
                sync_directory(root)
        return
    with _parts_lock(parts) as locked:
        if not locked:
            raise ValueError("another acquisition is writing this source")
        for sibling in sorted(parent.glob(f".{parts.adapter}-parts-*")):
            if sibling != parts.root and not sibling.is_symlink() and sibling.is_dir():
                if isinstance(parts, PinnedBodyParts) and parts.reclaim_empty_previous(
                    sibling
                ):
                    continue
                print(
                    f"older acquisition staging found at {sibling}",
                    file=sys.stderr,
                )
        parts.root.mkdir(mode=0o700, exist_ok=True)
        sync_directory(parent)
        parts.staging.mkdir(mode=0o700, exist_ok=True)
        sync_directory(parts.root)
        yield parts.staging
        shutil.rmtree(parts.root)
