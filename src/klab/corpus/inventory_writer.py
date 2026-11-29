"""Checkpointed publication for ordered split and family inventories."""

from __future__ import annotations

import fcntl
import os
import shutil
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from klab.canonical import canonical_digest
from klab.corpus.hash_checkpoints import SemanticCheckpoint, checkpoint_backend
from klab.corpus.inventory_digest import record_published_inventory
from klab.corpus.release_verify import current_settings
from klab.corpus.view_checkpoints import ViewCheckpoints, ViewFileDigest
from klab.result_publication import read_canonical, sync_directory
from klab.training.manifest import sha256_file
from klab.verification_proofs import artifact_fingerprint, writable_by_others

INVENTORY_WINDOW_BYTES = 64 * 1024**2


class _InventoryDigest:
    """Use the existing portable hash state without finalizing the live digest."""

    def __init__(self, checkpoint, state=None):
        self.signer = checkpoint
        self.digest = checkpoint.sha256(state)

    def update(self, data):
        self.digest.update(data)

    def checkpoint(self):
        return self.digest.checkpoint()

    def copy(self):
        return _InventoryDigest(self.signer, self.checkpoint())

    def hexdigest(self):
        return self.copy().digest.hexdigest()


class _InventoryCheckpoints(ViewCheckpoints):
    def __init__(self, root, identity, prefix=None):
        super().__init__(root, identity)
        self.prefix = prefix

    def restore(self):
        if self.prefix is not None:
            ((name, view),) = self.outputs.items()
            saved = self.prefix.open(view.stream)
            self.view = view
            view.whole = _InventoryDigest(self.prefix)
            if saved and self._restore_prefix(name, view, saved):
                echo = current_settings().echo
                if echo is not None:
                    print(
                        f"inventory: reused {view.offset} signed prefix bytes",
                        file=echo,
                    )
                return self.state
        self.state = super().restore()
        return self.state

    def _restore_prefix(self, name, view, saved):
        try:
            sequence, offset = saved["sequence"], saved["offset"]
            if (
                type(sequence) is not int
                or sequence < 1
                or type(offset) is not int
                or offset != os.fstat(view.stream.fileno()).st_size
                or saved["hash"]["size"] != offset
            ):
                return False
            last = self.root / f"commit-{sequence - 1:012d}.json"
            entry = read_canonical(last)
            body = entry["body"]
            if (
                canonical_digest(body) != saved["previous"]
                or entry["sha256"] != saved["previous"]
                or body["identity"] != self.identity
                or body["outputs"][name]["end"] != offset
                or not isinstance(body["state"], dict)
            ):
                return False
            digest = _InventoryDigest(self.prefix, saved["hash"])
        except OSError, ValueError, KeyError, TypeError:
            return False
        if not self.prefix.unchanged():
            raise ValueError("inventory changed during prefix recovery")
        # A later cursor-only commit can survive without its signed receipt.
        # Resume from the signed cursor and regenerate that metadata if needed.
        for path in self.root.glob("commit-*.json"):
            if path.name > last.name:
                path.unlink()
        self.sequence = sequence
        self.previous = saved["previous"]
        self.state = body["state"]
        view.whole = digest
        view.offset = offset
        view.stream.seek(offset)
        return True

    def commit(self, state):
        super().commit(state)
        self.state = dict(state)
        if self.prefix is not None and self.prefix.writable:
            view = self.view
            self.prefix.open(view.stream)
            if os.fstat(
                view.stream.fileno()
            ).st_size != view.offset or not self.prefix.store.trusted(self.prefix.path):
                raise ValueError("inventory prefix became untrusted while writing")
            self.prefix.commit(
                {
                    "sequence": self.sequence,
                    "offset": view.offset,
                    "previous": self.previous,
                    "hash": view.whole.checkpoint(),
                }
            )


@dataclass(frozen=True)
class _ReadyInventory:
    written: ViewFileDigest

    def file_digest(self) -> ViewFileDigest:
        return self.written


def _remove_receipt(receipt, echo):
    try:
        receipt.unlink(missing_ok=True)
    except OSError:
        if echo is not None:
            print(f"inventory: unable to remove receipt {receipt}", file=echo)


def _ready_inventory(store, receipt, payload, output, stream, published):
    proof = store.load(receipt) if receipt is not None else None
    if not proof or not store.trusted(payload.parent):
        return None
    info = os.fstat(stream.fileno())
    generation = artifact_fingerprint(stream.fileno())
    recorded = proof["generation"]
    if generation != artifact_fingerprint(payload):
        raise ValueError(f"staged inventory changed: {payload}")
    digest = proof["sha256"]
    if published:
        # Linking changes ctime. Authenticate the visible bytes once, and
        # only for the exact pair of names left by an interrupted publisher.
        if (
            info.st_nlink != 2
            or info.st_uid != os.getuid()
            or writable_by_others(info)
            or not store.trusted(output.parent)
            or generation != artifact_fingerprint(output)
            or list(generation[0][:-1]) != recorded[:-1]
            or sha256_file(payload) != digest
        ):
            return None
        if (
            artifact_fingerprint(payload) != generation
            or artifact_fingerprint(output) != generation
        ):
            raise ValueError(f"linked inventory changed during recovery: {output}")
    elif list(generation[0]) != recorded or not store.trusted(payload):
        return None
    return _ReadyInventory(ViewFileDigest(digest, info.st_size, generation)), proof[
        "state"
    ]


@contextmanager
def inventory_writer(output: Path, identity: str, *, record_digest: bool = False):
    """Commit an ordered inventory in place and link its completed payload."""
    directory = output.parent / (".inventory-" + canonical_digest(output.name)[:24])
    if output.is_symlink() or (output.exists() and not directory.is_dir()):
        raise ValueError(f"inventory output already exists: {output}")
    missing_parents = []
    parent = output.parent
    while not parent.exists():
        missing_parents.append(parent)
        parent = parent.parent
    output.parent.mkdir(parents=True, exist_ok=True)
    for parent in reversed(missing_parents):
        sync_directory(parent.parent)
    directory.mkdir(mode=0o700, exist_ok=True)
    descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(descriptor)
        if info.st_uid != os.getuid() or writable_by_others(info):
            raise ValueError(f"unsafe inventory staging directory: {directory}")
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        if output.is_symlink():
            raise ValueError(f"inventory output already exists: {output}")
        if directory.stat().st_ino != info.st_ino:
            raise ValueError(f"inventory staging directory changed: {directory}")
        payload = directory / "build" / "inventory.jsonl"
        if payload.is_symlink() or payload.parent.is_symlink():
            raise ValueError(f"symlinked inventory payload: {payload}")
        published = output.exists()
        if published and (not output.is_file() or not payload.is_file()):
            raise ValueError(f"inventory output already exists: {output}")
        payload.parent.mkdir(exist_ok=True)
        settings = current_settings()
        store = (
            settings.proof_store
            if settings.verification_mode == "verified_reuse"
            else None
        )
        receipt = (
            store.directory
            / (
                "inventory-ready-"
                + canonical_digest([str(output.absolute()), identity])
                + ".json"
            )
            if store is not None
            else None
        )
        with payload.open("rb" if published else "a+b") as stream:
            ready = _ready_inventory(store, receipt, payload, output, stream, published)
            if published and ready is None:
                raise ValueError(f"inventory output already exists: {output}")
            prefix = None
            if (
                ready is None
                and store is not None
                and store.trusted(payload)
                and checkpoint_backend() is not None
            ):
                prefix = SemanticCheckpoint(
                    store, payload.absolute(), "inventory-append", identity
                )
            checkpoints = _InventoryCheckpoints(directory, identity, prefix)
            if ready is None:
                view = checkpoints.add(payload.name, stream)
                state = checkpoints.restore()
            else:
                view, state = ready
                if settings.echo is not None:
                    print(
                        f"inventory: reused completed payload ({view.written.size} bytes)",
                        file=settings.echo,
                    )
            yield checkpoints, view, state
            written = view.file_digest()

            def unchanged():
                return artifact_fingerprint(payload) == written.generation and (
                    not published or artifact_fingerprint(output) == written.generation
                )

            if not unchanged():
                raise ValueError(f"inventory changed before publication: {output}")
            saved = ready is not None
            if ready is None and receipt is not None:
                try:
                    saved = store.trusted(payload) and store.publish(
                        receipt,
                        {
                            "generation": list(written.generation[0]),
                            "sha256": written.sha256,
                            "state": {**checkpoints.state, "complete": True},
                        },
                        before_replace=unchanged,
                    )
                except OSError:
                    saved = False
                if not saved and settings.echo is not None:
                    print(
                        f"inventory: ready receipt unavailable for {output}",
                        file=settings.echo,
                    )
            if saved and prefix is not None:
                # The complete payload receipt now covers this generation.
                _remove_receipt(prefix.receipt, settings.echo)
                prefix = None
            if not published:
                os.link(payload, output)
            sync_directory(output.parent)
            shutil.rmtree(directory)
            sync_directory(output.parent)
            if record_digest:
                record_published_inventory(
                    output, written.sha256, written.generation, stream.fileno()
                )
            if saved:
                _remove_receipt(receipt, settings.echo)
            if prefix is not None:
                _remove_receipt(prefix.receipt, settings.echo)
    finally:
        os.close(descriptor)
