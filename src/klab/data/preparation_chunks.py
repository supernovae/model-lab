"""Identity-bound, recoverable raw chunks for streaming prepared-data arrays.

A chunk receipt commits its raw files. Cold recovery checks the bytes of
each committed chunk before using it. Receipt-backed recovery can reuse the
checked source frontier and the last durable prefix of each NPY output.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import stat
import time
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Self

import numpy as np

from klab.canonical import canonical_digest, canonical_json
from klab.corpus.hash_checkpoints import SemanticCheckpoint
from klab.corpus.release_receipt import Untrustable, stat_index
from klab.corpus.view_checkpoints import ViewOutput
from klab.data.verification import (
    VerifiedFile,
    VerifiedPreparedData,
    _receipt_from_proofs,
    _verify_file_with_hasher,
    _written_file,
    required_arrays,
    verify_file,
)
from klab.data.verification import (
    _fingerprint as _verified_fingerprint,
)
from klab.result_publication import sync_directory
from klab.safe_io import write_canonical_json
from klab.verification_proofs import (
    ProofStore,
    VerificationMode,
    file_binding,
    writable_by_others,
)
from klab.verifier_authority import verifier_authority

_after_sealed_chunk: Callable[[str, int, Path], None] | None = None
_after_unsealed_chunk_write: Callable[[str, int, Path], None] | None = None
_ASSEMBLY_WINDOW = 2 * 1024**3
_LOG = logging.getLogger(__name__)


def _load_document(path: Path) -> tuple[dict[str, object], str]:
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"staging entry is not a regular file: {path}")
    raw = path.read_bytes()
    document = json.loads(raw)
    if not isinstance(document, dict) or canonical_json(document) + b"\n" != raw:
        raise ValueError(f"noncanonical staging receipt: {path}")
    checksum = document.pop("checksum", None)
    if not isinstance(checksum, str) or checksum != canonical_digest(document):
        raise ValueError(f"staging receipt checksum mismatch: {path}")
    return document, checksum


def _document(path: Path) -> dict[str, object]:
    return _load_document(path)[0]


def _store_document(path: Path, payload: dict[str, object]) -> str:
    checksum = canonical_digest(payload)
    complete = {**payload, "checksum": checksum}
    temporary = path.with_name(path.name + ".tmp")
    write_canonical_json(temporary, complete, exclusive=True)
    temporary.replace(path)
    sync_directory(path.parent)
    return checksum


def _fingerprint(path: Path) -> tuple[int, int, int, int, int]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"staging entry is not a regular file: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _cleanup_generation(path: Path) -> list[int] | None:
    info = path.lstat()
    if (
        not stat.S_ISREG(info.st_mode)
        or info.st_uid != os.getuid()
        or info.st_nlink != 1
        or writable_by_others(info)
    ):
        return None
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _prepared_receipt(store: ProofStore, path: Path, kind: str) -> Path:
    key = canonical_digest(str(path.resolve()))
    return store.directory / f"prepared-{kind}-{key}.json"


class _PublicationProofs(ProofStore):
    """Expose authenticated publisher generations to the ordinary file verifier."""

    def __init__(
        self,
        store: ProofStore,
        root: Path,
        arrays: dict,
        *,
        reason: str = "prepared_publication",
    ) -> None:
        super().__init__(store.root, read_only=True)
        self._store = store
        self._bundle = root.resolve()
        self._arrays = arrays
        self._reason = reason

    def lookup(self, binding: dict[str, object]) -> bool:
        path = Path(binding["path"])
        entry = self._arrays.get(path.name)
        if (
            path.parent == self._bundle
            and entry is not None
            and binding["sha256"] == entry["sha256"]
            and binding["members"] == [[".", *entry["generation"]]]
            and _cleanup_generation(path) is not None
        ):
            self._store.hits += 1
            self._store.record_event(
                binding, self._reason, bytes_avoided=entry["generation"][3]
            )
            return True
        return self._store.lookup(binding)

    def hashed(self, binding: dict[str, object], size: int) -> None:
        self._store.hashed(binding, size)

    def record(self, binding: dict[str, object], evidence: object) -> None:
        self._store.record(binding, evidence)


def published_array_proofs(
    root: Path,
    manifest_sha256: str | None,
    store: ProofStore | None,
    *,
    cleanup_digest: str | None = None,
) -> ProofStore | None:
    """Find the publisher's signed evidence for this manifest and placement."""
    if store is None or not isinstance(manifest_sha256, str) or not store.trusted(root):
        return None
    saved = store.load(_prepared_receipt(store, root, "publication"))
    if (
        saved is None
        or saved.get("manifest_sha256") != manifest_sha256
        or (cleanup_digest is not None and saved.get("marker") != cleanup_digest)
    ):
        return None
    return _PublicationProofs(store, root, saved["arrays"])


def staged_prepared_publication(
    destination: Path, store: ProofStore
) -> tuple[Path, str, ProofStore] | None:
    """Find the private, complete mixture publication named by a signed receipt."""
    saved = store.load(_prepared_receipt(store, destination, "publication"))
    if saved is None or not isinstance(saved.get("staging"), str):
        return None
    staging = _trusted_staging(destination, store, Path(saved["staging"]))
    if staging is None:
        return None
    return (
        staging,
        saved["manifest_sha256"],
        _PublicationProofs(store, staging, saved["arrays"]),
    )


def _trusted_staging(
    destination: Path, store: ProofStore, staging: Path
) -> Path | None:
    if (
        staging.parent != destination.parent.resolve()
        or not staging.name.startswith(f".{destination.name}-")
        or staging.is_symlink()
    ):
        raise ValueError(f"invalid prepared publication staging path: {staging}")
    if not staging.exists():
        return None
    if not staging.is_dir() or not store.trusted(staging):
        raise ValueError(f"untrusted prepared publication staging path: {staging}")
    return staging


def _writer_generations(staging: Path, proofs: dict[str, VerifiedFile]) -> dict:
    arrays = {}
    for name, proof in proofs.items():
        path = staging / name
        if _cleanup_generation(path) is not None:
            if (
                _verified_fingerprint(path) != proof.fingerprint
                or proof.path != path.resolve()
            ):
                raise ValueError(f"prepared file changed before publication: {path}")
            arrays[name] = {
                "sha256": proof.sha256,
                "generation": list(proof.fingerprint),
            }
    return arrays


def record_prepared_publication(
    store: ProofStore,
    staging: Path,
    destination: Path,
    manifest_sha256: str,
    proofs: dict[str, VerifiedFile],
    *,
    cleanup_digest: str | None = None,
) -> None:
    """Carry writer-owned file generations across an atomic directory rename."""
    if store.read_only:
        return
    if not store.trusted(staging) or not store.trusted(destination.parent):
        _LOG.warning(
            "prepared publication receipt root is outside trusted storage: %s", staging
        )
        return
    arrays = _writer_generations(staging, proofs)
    try:
        saved = store.publish(
            _prepared_receipt(store, destination, "publication"),
            {
                "marker": cleanup_digest,
                "manifest_sha256": manifest_sha256,
                "arrays": arrays,
                **(
                    {"staging": str(staging.resolve())}
                    if cleanup_digest is None
                    else {}
                ),
            },
        )
    except OSError as error:
        _LOG.warning("prepared publication receipt unavailable (%s)", error)
    else:
        if not saved:
            _LOG.warning("prepared publication receipt store unavailable")


class PreparedMixtureCheckpoint:
    """Sign completed packing splits in the private publication directory."""

    def __init__(self, store: ProofStore, receipt: Path, state: dict) -> None:
        self._store = store
        self._receipt = receipt
        self._state = state
        self.root = Path(state["staging"])

    @classmethod
    def load(cls, store: ProofStore, destination: Path, identity: str) -> Self | None:
        receipt = _prepared_receipt(store, destination, "mixture-checkpoint")
        state = store.load(receipt)
        if state is None:
            return None
        if state["identity"] != identity:
            raise ValueError(
                f"prepared mixture checkpoint identity mismatch: {destination}"
            )
        root = _trusted_staging(destination, store, Path(state["staging"]))
        if root is None:
            return None
        info = root.stat()
        if state["directory"] != [info.st_dev, info.st_ino]:
            raise ValueError(f"prepared mixture checkpoint directory changed: {root}")
        return cls(store, receipt, state)

    @classmethod
    def start(
        cls, store: ProofStore, destination: Path, identity: str, root: Path
    ) -> Self | None:
        if not store.trusted(root):
            _LOG.warning(
                "prepared mixture checkpoint root is outside trusted storage: %s", root
            )
            return None
        info = root.stat()
        checkpoint = cls(
            store,
            _prepared_receipt(store, destination, "mixture-checkpoint"),
            {
                "identity": identity,
                "staging": str(root.resolve()),
                "directory": [info.st_dev, info.st_ino],
                "splits": {},
            },
        )
        sync_directory(root.parent)
        checkpoint._save()
        return checkpoint

    def _save(self) -> None:
        try:
            saved = self._store.publish(self._receipt, self._state)
        except OSError as error:
            _LOG.warning("prepared mixture checkpoint unavailable (%s)", error)
        else:
            if not saved:
                _LOG.warning("prepared mixture checkpoint store unavailable")

    def restore(
        self,
        split: str,
        members: tuple[str, ...],
        *,
        hash_file: Callable[[Path], str],
    ) -> tuple[dict[str, VerifiedFile], dict, dict | None] | None:
        saved = self._state["splits"].get(split)
        if saved is None:
            return None
        arrays = saved["arrays"]
        if set(arrays) != set(members):
            raise ValueError(f"prepared mixture checkpoint members differ for {split}")
        store = _PublicationProofs(
            self._store, self.root, arrays, reason="prepared_mixture_checkpoint"
        )
        proofs = {}
        for name in members:
            path = self.root / name
            if not self._store.trusted(path) or _cleanup_generation(path) is None:
                raise ValueError(
                    f"missing or unsafe prepared mixture checkpoint member: {path}"
                )
            proofs[name] = _verify_file_with_hasher(
                path,
                expected_sha256=arrays[name]["sha256"],
                hash_file=hash_file,
                proof_store=store,
                verification_mode="verified_reuse",
            )
        return proofs, saved["stats"], saved["logical_array"]

    def clear_uncommitted(
        self,
        proofs: dict[str, VerifiedFile],
        members: tuple[str, ...],
        *,
        packing_members: tuple[str, ...] = (),
    ) -> int:
        """Discard only uncommitted files inside this signed private directory."""
        scratch = {"manifest.json", *members, *packing_members}
        scratch.update(
            f"{Path(name).stem}.tmp.npy"
            for name in (*members, *packing_members)
            if name.endswith(".npy")
        )
        copies = tuple(f".{name}." for name in members if not name.endswith(".npy"))
        uncommitted = {}
        for path in self.root.iterdir():
            if path.name in proofs:
                continue
            info = path.lstat()
            if (
                (path.name not in scratch and not path.name.startswith(copies))
                or not stat.S_ISREG(info.st_mode)
                or info.st_uid != os.getuid()
                or writable_by_others(info)
            ):
                raise ValueError(f"unsafe uncommitted prepared mixture file: {path}")
            uncommitted[path] = info
        # Owned copies briefly link a temporary inode to its final name. Both
        # names may survive a crash. Every link must be in the scratch inventory.
        links = Counter((info.st_dev, info.st_ino) for info in uncommitted.values())
        for path, info in uncommitted.items():
            if links[info.st_dev, info.st_ino] != info.st_nlink:
                raise ValueError(
                    f"uncommitted prepared mixture file has external links: {path}"
                )
        spools = set(packing_members)
        spools.update(f"{Path(name).stem}.tmp.npy" for name in packing_members)
        retained_bytes = 0
        for path, info in uncommitted.items():
            if path.name not in spools:
                path.unlink()
            else:
                retained_bytes += min(info.st_size, info.st_blocks * 512)
        return retained_bytes

    def packing_frontier(self, split: str, source: Path) -> SemanticCheckpoint:
        return SemanticCheckpoint(
            self._store,
            source,
            f"prepared-mixture-{split}-packing",
            canonical_digest(
                [self._state["identity"], str(self.root), self._state["directory"]]
            ),
        )

    def seal(
        self,
        split: str,
        proofs: dict[str, VerifiedFile],
        stats: dict,
        *,
        logical_array: dict | None = None,
    ) -> None:
        if self._store.read_only:
            return
        arrays = _writer_generations(self.root, proofs)
        if set(arrays) != proofs.keys():
            _LOG.warning(
                "prepared mixture checkpoint files are outside trusted storage: %s",
                self.root,
            )
            return
        sync_directory(self.root)
        self._state["splits"][split] = {
            "arrays": arrays,
            "stats": stats,
            "logical_array": logical_array,
        }
        self._save()


class PreparationChunks:
    """Own the exact inventory of one <identity>.tmp staging directory."""

    def __init__(
        self,
        root: Path,
        *,
        cache_identity: dict[str, object],
        binding: dict[str, object],
        arrays: dict[str, np.dtype],
        record_limit: int = 4096,
        raw_byte_limit: int = 16_777_216,
        telemetry: object | None = None,
        proof_store: ProofStore | None = None,
        verification_mode: VerificationMode = "cold",
    ) -> None:
        if (
            not arrays
            or set(arrays) - {"ids", "byte_addresses", "supervision"}
            or "ids" not in arrays
        ):
            raise ValueError(
                "chunk arrays must contain ids and optional byte_addresses/supervision"
            )
        if (
            type(record_limit) is not int
            or record_limit < 1
            or type(raw_byte_limit) is not int
            or raw_byte_limit < 1
        ):
            raise ValueError("chunk limits must be positive integers")
        self.root = root
        self.arrays = {key: np.dtype(value) for key, value in arrays.items()}
        if any(dtype.hasobject or dtype.itemsize < 1 for dtype in self.arrays.values()):
            raise ValueError("chunk arrays require fixed-width dtypes")
        self.record_limit = record_limit
        self.raw_byte_limit = raw_byte_limit
        self.telemetry = telemetry
        self._splits: dict[str, SplitChunks] = {}
        owner = {
            "schema_version": 1,
            "cache_identity": cache_identity,
            "binding": binding,
            "arrays": {name: dtype.str for name, dtype in self.arrays.items()},
        }
        self._owner = owner
        self.check_binding_collision(
            root, cache_identity=cache_identity, binding=binding
        )
        if root.is_symlink():
            raise ValueError(f"staging root is a symlink: {root}")
        if root.exists():
            if not root.is_dir():
                raise ValueError(f"staging root is not a directory: {root}")
            marker = root / "staging.json"
            staged = _document(marker)
            # No cleanup starts until the atomic directory rename succeeds.
            staged.pop("cleanup", None)
            if staged != owner:
                raise ValueError(f"staging identity or binding mismatch: {root}")
        else:
            root.mkdir(parents=True, exist_ok=False)
            _store_document(root / "staging.json", owner)
        self.proofs = (
            proof_store
            if verification_mode == "verified_reuse"
            and proof_store is not None
            and proof_store.trusted(root)
            else None
        )
        if verification_mode == "verified_reuse" and proof_store and not self.proofs:
            _LOG.warning(
                "prepared assembly checkpoint root is outside trusted storage: %s", root
            )
        self._inspect_inventory()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        for split in self._splits.values():
            for stream in split._streams.values():
                stream.close()
            split._streams.clear()

    def work_chunks(
        self, split: str, sequence: int, *, telemetry=None
    ) -> PreparationChunks:
        """Exclusive scratch namespace for one bounded, uncommitted worker batch."""
        if (
            split not in {"train", "validation"}
            or type(sequence) is not int
            or sequence < 0
        ):
            raise ValueError("invalid preparation work coordinate")
        root = self.root / f"work-{split}-{sequence:09d}"
        if root.exists() or root.is_symlink():
            raise ValueError(f"preparation work already exists: {root}")
        return PreparationChunks(
            root,
            cache_identity={"parent_owner_sha256": canonical_digest(self._owner)},
            binding={"split": split, "sequence": sequence},
            arrays=self.arrays,
            record_limit=self.record_limit,
            raw_byte_limit=self.raw_byte_limit,
            telemetry=telemetry,
        )

    def discard_work(self, root: Path) -> None:
        """Discard only owned scratch names, never an unexpected file or symlink.

        Worker receipts are not the parent commit frontier. After a crash they
        may reference raw files already adopted into that frontier.
        """
        if root.parent != self.root or not re.fullmatch(
            r"work-(train|validation)-[0-9]{9,}", root.name
        ):
            raise ValueError("invalid preparation work path")
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"invalid preparation work directory: {root}")
        entries = list(root.iterdir())
        for entry in entries:
            allowed = entry.name in {"staging.json", "staging.json.tmp"}
            match = re.fullmatch(r"(train|validation)-[0-9]{6,}\.(.+)", entry.name)
            if match:
                allowed = match[2] in {"receipt.json", "receipt.json.tmp"} | {
                    f"{name}.raw{suffix}"
                    for name in self.arrays
                    for suffix in ("", ".tmp")
                }
            if not allowed or entry.is_symlink() or not entry.is_file():
                raise ValueError(f"unexpected preparation work entry: {entry}")
        for entry in entries:
            entry.unlink()
        root.rmdir()
        sync_directory(self.root)

    def _inspect_inventory(self) -> None:
        for entry in list(self.root.iterdir()):
            if re.fullmatch(r"work-(train|validation)-[0-9]{9,}", entry.name):
                self.discard_work(entry)
        allowed = {"staging.json", "manifest.json", "manifest.json.tmp"}
        for split in ("train", "validation"):
            prefix = f"{split}-"
            receipts = sorted(
                entry
                for entry in self.root.iterdir()
                if entry.name.startswith(prefix)
                and entry.name.endswith(".receipt.json")
            )
            for index, receipt in enumerate(receipts):
                expected = self.root / f"{split}-{index:06d}.receipt.json"
                if receipt != expected:
                    raise ValueError(f"noncontiguous sealed staging chunk: {receipt}")
                payload = _document(receipt)
                self._validate_receipt(split, index, payload)
                allowed.add(receipt.name)
                allowed.update(
                    f"{split}-{index:06d}.{name}.raw" for name in self.arrays
                )
            # The only unsealed material that can be discarded belongs to the next
            # chunk. A receipt temp is untrusted even when its JSON looks complete.
            next_prefix = f"{split}-{len(receipts):06d}."
            allowed.update({next_prefix + "receipt.json.tmp"})
            for name in self.arrays:
                allowed.update(
                    {next_prefix + f"{name}.raw.tmp", next_prefix + f"{name}.raw"}
                )
            for name in self.arrays:
                final = f"{split}{'' if name == 'ids' else '_' + name}.npy"
                allowed.update({final, final.replace(".npy", ".tmp.npy")})
        for entry in self.root.iterdir():
            if entry.name not in allowed or entry.is_symlink() or not entry.is_file():
                raise ValueError(f"unexpected staging entry: {entry}")
        for split in ("train", "validation"):
            count = sum(
                1
                for entry in self.root.iterdir()
                if entry.name.startswith(f"{split}-")
                and entry.name.endswith(".receipt.json")
            )
            next_prefix = f"{split}-{count:06d}."
            for entry in list(self.root.iterdir()):
                if entry.name.startswith(next_prefix):
                    entry.unlink()
        for stale_name in ("manifest.json", "manifest.json.tmp"):
            (self.root / stale_name).unlink(missing_ok=True)
        sync_directory(self.root)

    def _validate_receipt(
        self, split: str, index: int, payload: dict[str, object]
    ) -> None:
        if (
            set(payload)
            != {
                "schema_version",
                "split",
                "index",
                "first_acquired_index",
                "acquired_documents",
                "retained_documents",
                "skipped_documents",
                "truncated_documents",
                "output_tokens",
                "arrays",
            }
            or payload["schema_version"] != 1
            or payload["split"] != split
            or payload["index"] != index
        ):
            raise ValueError(f"invalid staging chunk receipt: {split} {index}")
        for key in (
            "first_acquired_index",
            "acquired_documents",
            "retained_documents",
            "skipped_documents",
            "truncated_documents",
            "output_tokens",
        ):
            if type(payload[key]) is not int or payload[key] < 0:
                raise ValueError(f"invalid staging chunk {key}: {split} {index}")
        if (
            payload["acquired_documents"] < 1
            or payload["acquired_documents"] > self.record_limit
            or payload["retained_documents"] + payload["skipped_documents"]
            != payload["acquired_documents"]
            or payload["truncated_documents"] != 0
        ):
            raise ValueError(f"invalid staging chunk counts: {split} {index}")
        if payload["output_tokens"] < payload["retained_documents"]:
            raise ValueError(f"invalid staging chunk token count: {split} {index}")
        metadata = payload["arrays"]
        if not isinstance(metadata, dict) or set(metadata) != set(self.arrays):
            raise ValueError(f"invalid staging chunk arrays: {split} {index}")
        total = 0
        for name, dtype in self.arrays.items():
            entry = metadata[name]
            if (
                not isinstance(entry, dict)
                or set(entry) != {"dtype", "length", "sha256"}
                or entry["dtype"] != dtype.str
                or type(entry["length"]) is not int
                or entry["length"] < 0
                or not isinstance(entry["sha256"], str)
                or len(entry["sha256"]) != 64
            ):
                raise ValueError(
                    f"invalid staging raw metadata: {split} {index} {name}"
                )
            if entry["length"] != payload["output_tokens"] * dtype.itemsize:
                raise ValueError(f"staging raw length mismatch: {split} {index} {name}")
            total += entry["length"]
        if total > self.raw_byte_limit:
            raise ValueError(f"staging chunk exceeds raw-byte limit: {split} {index}")

    def prepare_publication(
        self,
        destination: Path,
        manifest: dict,
        proofs: dict[str, VerifiedFile],
    ) -> dict:
        """Commit deletion intent and verification evidence before directory rename."""
        root = self.root
        expected = {"manifest.json", "staging.json"}
        owned = set()
        for split in ("train", "validation"):
            ledger = self._splits.get(split)
            if ledger is None or ledger._pending["acquired_documents"]:
                raise ValueError(f"split not finalized before publication: {split}")
            for name in self.arrays:
                expected.add(f"{split}{'' if name == 'ids' else '_' + name}.npy")
            for index in range(len(ledger._sealed)):
                owned.add(f"{split}-{index:06d}.receipt.json")
                owned.update(f"{split}-{index:06d}.{name}.raw" for name in self.arrays)
        expected.update(owned)
        present = set()
        for entry in root.iterdir():
            if (
                entry.name not in expected | {"staging.json.tmp"}
                or entry.is_symlink()
                or not entry.is_file()
            ):
                raise ValueError(f"unexpected published staging entry: {entry}")
            present.add(entry.name)
        if present - {"staging.json.tmp"} != expected:
            raise ValueError("published staging inventory is incomplete")
        files = {}
        for split, ledger in self._splits.items():
            for index, (payload, fingerprints) in enumerate(ledger._sealed):
                receipt_name = f"{split}-{index:06d}.receipt.json"
                receipt = root / receipt_name
                stamp = _cleanup_generation(receipt) if self.proofs else None
                raw = receipt.read_bytes()
                if stamp is not None and _cleanup_generation(receipt) != stamp:
                    raise ValueError(
                        f"staging receipt changed during publication: {receipt}"
                    )
                files[receipt_name] = {
                    "size_bytes": len(raw),
                    "sha256": hashlib.sha256(raw).hexdigest(),
                    "generation": stamp,
                }
                for name, metadata in payload["arrays"].items():
                    filename = f"{split}-{index:06d}.{name}.raw"
                    stamp = (
                        _cleanup_generation(root / filename) if self.proofs else None
                    )
                    if stamp is not None and tuple(stamp) != fingerprints[name]:
                        raise ValueError(
                            f"sealed staging chunk changed before publication: {filename}"
                        )
                    files[filename] = {
                        "size_bytes": metadata["length"],
                        "sha256": metadata["sha256"],
                        "generation": stamp,
                    }
        cleanup = {"manifest_sha256": manifest["manifest_sha256"], "files": files}
        required = required_arrays(manifest)
        if set(required) != set(proofs):
            raise ValueError("prepared manifest does not match written arrays")
        for name, proof in proofs.items():
            metadata, _, _ = required[name]
            path = root / name
            if (
                metadata.get("sha256") != proof.sha256
                or metadata.get("size_bytes") != proof.size_bytes
                or _verified_fingerprint(path) != proof.fingerprint
            ):
                raise ValueError(f"prepared array changed before publication: {path}")
        (root / "staging.json.tmp").unlink(missing_ok=True)
        marker = {**self._owner, "cleanup": cleanup}
        marker_digest = _store_document(root / "staging.json", marker)
        if self.proofs is not None:
            record_prepared_publication(
                self.proofs,
                root,
                destination,
                manifest["manifest_sha256"],
                proofs,
                cleanup_digest=marker_digest,
            )
        return cleanup

    def cleanup_published(self, root: Path, cleanup: dict) -> None:
        """Remove owned scratch after publication by the same live producer."""
        self._finish_cleanup(root, cleanup, verify_bytes=False)

    def _finish_cleanup(
        self,
        root: Path,
        cleanup: dict[str, object],
        *,
        verify_bytes: bool,
        reuse_generations: bool = False,
    ) -> None:
        if (
            not isinstance(cleanup, dict)
            or set(cleanup) != {"manifest_sha256", "files"}
            or not isinstance(cleanup["files"], dict)
        ):
            raise ValueError("invalid published cleanup receipt")
        files = cleanup["files"]
        for name, metadata in files.items():
            match = re.fullmatch(
                r"(train|validation)-[0-9]{6}\.(receipt\.json|ids\.raw|byte_addresses\.raw|supervision\.raw)",
                name,
            )
            if not match or (
                name.endswith("byte_addresses.raw")
                and "byte_addresses" not in self.arrays
            ):
                raise ValueError("invalid owned cleanup filename")
            if (
                not isinstance(metadata, dict)
                or set(metadata) != {"sha256", "size_bytes", "generation"}
                or type(metadata["size_bytes"]) is not int
                or metadata["size_bytes"] < 0
                or not isinstance(metadata["sha256"], str)
                or re.fullmatch(r"[0-9a-f]{64}", metadata["sha256"]) is None
            ):
                raise ValueError("invalid owned cleanup metadata")
        final = {"manifest.json", "staging.json"}
        final.update(
            f"{split}{'' if name == 'ids' else '_' + name}.npy"
            for split in ("train", "validation")
            for name in self.arrays
        )
        present = {entry.name for entry in root.iterdir()}
        if not final <= present or present - (
            final | set(files) | {"staging.json.tmp"}
        ):
            raise ValueError("unexpected published cleanup inventory")
        for entry in root.iterdir():
            if entry.is_symlink() or not entry.is_file():
                raise ValueError(f"unexpected published cleanup entry: {entry}")
        if verify_bytes:
            for name in sorted(set(files) & present):
                path = root / name
                metadata = files[name]
                stamp = metadata["generation"]
                if (
                    reuse_generations
                    and stamp is not None
                    and _cleanup_generation(path) == stamp
                ):
                    if self.telemetry is not None:
                        self.telemetry.reused_input_bytes += metadata["size_bytes"]
                    continue
                started = time.monotonic()
                proof = verify_file(path, expected_sha256=metadata["sha256"])
                if proof.size_bytes != metadata["size_bytes"]:
                    raise ValueError("published cleanup raw size mismatch")
                if self.telemetry is not None:
                    self.telemetry.add(
                        "deep_verification_hash_seconds", time.monotonic() - started
                    )
        for name in sorted(files):
            (root / name).unlink(missing_ok=True)
        (root / "staging.json.tmp").unlink(missing_ok=True)
        sync_directory(root)
        (root / "staging.json").unlink()
        sync_directory(root)

    @staticmethod
    def check_binding_collision(
        root: Path, *, cache_identity: dict[str, object], binding: dict[str, object]
    ) -> None:
        """Reject an interrupted same-operation sibling with changed identity."""
        if root.parent.exists():
            for sibling in root.parent.glob("*.tmp"):
                if sibling == root or sibling.is_symlink() or not sibling.is_dir():
                    continue
                marker = sibling / "staging.json"
                if not marker.exists() and not marker.is_symlink():
                    continue
                other = _document(marker)
                if (
                    other.get("binding") == binding
                    and other.get("cache_identity") != cache_identity
                ):
                    raise ValueError(
                        f"interrupted preparation for the same source has changed identity: {sibling}"
                    )

    @classmethod
    def recover_published(
        cls,
        root: Path,
        *,
        cache_identity: dict[str, object],
        binding: dict[str, object],
        arrays: dict[str, np.dtype],
        telemetry: object | None = None,
        proof_store: ProofStore | None = None,
        verification_mode: VerificationMode = "cold",
    ) -> VerifiedPreparedData:
        """Complete cleanup after a crash between atomic publish and cleanup.

        Reuse only exact signed generations. Every other survivor is hashed
        before any file is removed.
        """
        if root.is_symlink() or not root.is_dir():
            raise ValueError(f"invalid published staging root: {root}")
        owner = cls.__new__(cls)
        owner.root = root
        owner.arrays = {name: np.dtype(dtype) for name, dtype in arrays.items()}
        owner.telemetry = telemetry
        owner._owner = {
            "schema_version": 1,
            "cache_identity": cache_identity,
            "binding": binding,
            "arrays": {name: dtype.str for name, dtype in owner.arrays.items()},
        }
        marker, marker_digest = _load_document(root / "staging.json")
        cleanup = marker.get("cleanup")
        if marker != {**owner._owner, "cleanup": cleanup} or not isinstance(
            cleanup, dict
        ):
            raise ValueError("published staging identity or binding mismatch")
        manifest_path = root / "manifest.json"
        if not stat.S_ISREG(manifest_path.lstat().st_mode):
            raise ValueError("published manifest is not a regular file")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(manifest, dict):
            raise ValueError("published manifest must be an object")  # noqa: TRY004 - invalid serialized schema
        signed = dict(manifest)
        signature = signed.pop("manifest_sha256", None)
        if (
            not isinstance(signature, str)
            or canonical_digest(signed) != signature
            or manifest.get("cache_identity") != cache_identity
            or manifest.get("settings_sha256") != canonical_digest(cache_identity)
        ):
            raise ValueError("published staging manifest or identity mismatch")
        required = required_arrays(manifest)
        expected_arrays = {
            f"{split}{'' if name == 'ids' else '_' + name}.npy"
            for split in ("train", "validation")
            for name in owner.arrays
        }
        if set(required) != expected_arrays:
            raise ValueError("published staging arrays do not match owner")
        if cleanup.get("manifest_sha256") != signature:
            raise ValueError("published cleanup manifest identity mismatch")
        witness = (
            published_array_proofs(
                root, signature, proof_store, cleanup_digest=marker_digest
            )
            if verification_mode == "verified_reuse"
            else None
        )
        proofs = {}
        for name, (metadata, dtype, ndim) in required.items():
            path = root / name
            started = time.monotonic()
            proof = verify_file(
                path,
                expected_sha256=metadata.get("sha256"),
                proof_store=witness,
                verification_mode=verification_mode,
            )
            if telemetry is not None:
                if proof.cold_verified:
                    telemetry.add(
                        "deep_verification_hash_seconds", time.monotonic() - started
                    )
                else:
                    telemetry.reused_assembly_bytes += proof.size_bytes
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            if (
                values.ndim != ndim
                or values.dtype != np.dtype(dtype)
                or metadata.get("shape") != list(values.shape)
                or metadata.get("dtype") != values.dtype.name
                or metadata.get("tokens") != values.shape[0]
                or metadata.get("size_bytes") != proof.size_bytes
                or values.shape[0] == 0
                or _verified_fingerprint(path) != proof.fingerprint
            ):
                raise ValueError(f"published staging array metadata mismatch: {name}")
            proofs[name] = proof
        owner._finish_cleanup(
            root, cleanup, verify_bytes=True, reuse_generations=witness is not None
        )
        return _receipt_from_proofs(root, manifest, proofs)

    def open_split(self, split: str) -> SplitChunks:
        if split not in {"train", "validation"}:
            raise ValueError(f"unknown preparation split: {split}")
        if split not in self._splits:
            self._splits[split] = SplitChunks(self, split)
        return self._splits[split]


class SplitChunks:
    def __init__(self, owner: PreparationChunks, split: str) -> None:
        self.owner = owner
        self.telemetry = owner.telemetry
        self.split = split
        self.root = owner.root
        self._sealed: list[
            tuple[dict[str, object], dict[str, tuple[int, int, int, int, int]]]
        ] = []
        state = {
            key: 0
            for key in (
                "acquired_documents",
                "retained_documents",
                "skipped_documents",
                "truncated_documents",
                "output_tokens",
            )
        }
        for index in range(1_000_000_000):
            receipt = self._receipt_path(index)
            if not receipt.exists():
                break
            payload = _document(receipt)
            owner._validate_receipt(split, index, payload)
            if payload["first_acquired_index"] != state["acquired_documents"] + 1:
                raise ValueError(
                    f"noncontiguous acquired records in staging: {receipt}"
                )
            fingerprints = {}
            for name in owner.arrays:
                path = self._raw_path(index, name)
                before = _fingerprint(path)
                if before[2] != payload["arrays"][name]["length"]:
                    raise ValueError(f"staging raw length mismatch: {path}")
                fingerprints[name] = before
            self._sealed.append((payload, fingerprints))
            for key in state:
                state[key] += payload[key]
        inputs = self._assembly_inputs() if self._sealed else None
        self._verified_inputs = (
            inputs if self._load_checkpoint("chunks", inputs) is not None else None
        )
        if self._verified_inputs is None:
            for index, (payload, fingerprints) in enumerate(self._sealed):
                for name, before in fingerprints.items():
                    path = self._raw_path(index, name)
                    started = time.monotonic()
                    try:
                        verify_file(
                            path, expected_sha256=payload["arrays"][name]["sha256"]
                        )
                    except ValueError as error:
                        raise ValueError(
                            f"sealed staging chunk changed: {path}"
                        ) from error
                    if _fingerprint(path) != before:
                        raise ValueError(f"sealed staging chunk changed: {path}")
                    if owner.telemetry is not None:
                        owner.telemetry.add(
                            "deep_verification_hash_seconds", time.monotonic() - started
                        )
        elif owner.telemetry is not None:
            owner.telemetry.reused_input_bytes += sum(
                stamp[2]
                for _, fingerprints in self._sealed
                for stamp in fingerprints.values()
            )
        self._state = state
        self._pending = {key: 0 for key in state}
        self._streams: dict[str, object] = {}
        self._hashes: dict[str, object] = {}
        self._sizes = {name: 0 for name in owner.arrays}

    @property
    def state(self) -> dict[str, int]:
        """Only committed records count toward resume's tokenizer-free source skip."""
        return dict(self._state)

    @property
    def ready_for_assembly(self) -> bool:
        """A previously checked source frontier reached array finalization."""
        return self._verified_inputs is not None

    def _prefix(self, index: int) -> str:
        return f"{self.split}-{index:06d}"

    def _receipt_path(self, index: int) -> Path:
        return self.root / f"{self._prefix(index)}.receipt.json"

    def _raw_path(self, index: int, name: str) -> Path:
        return self.root / f"{self._prefix(index)}.{name}.raw"

    def append_record(
        self, acquired_index: int, values: dict[str, list[int] | np.ndarray] | None
    ) -> None:
        if (
            type(acquired_index) is not int
            or acquired_index
            != self._state["acquired_documents"]
            + self._pending["acquired_documents"]
            + 1
        ):
            raise ValueError(
                f"noncontiguous acquired record for {self.split}: {acquired_index}"
            )
        data = None
        if values is not None:
            if set(values) != set(self.owner.arrays):
                raise ValueError("record sidecars do not match chunk arrays")
            data = {}
            for name, dtype in self.owner.arrays.items():
                array = np.asarray(values[name], dtype=dtype)
                if array.ndim != 1:
                    raise ValueError("chunk record arrays must be one-dimensional")
                data[name] = array.tobytes()
            if not data["ids"] or any(
                len(raw) // self.owner.arrays[name].itemsize
                != len(data["ids"]) // self.owner.arrays["ids"].itemsize
                for name, raw in data.items()
            ):
                raise ValueError("chunk record sidecar lengths must match nonempty ids")
            additional = sum(map(len, data.values()))
            if additional > self.owner.raw_byte_limit:
                raise ValueError(
                    f"{self.split} encoded document exceeds chunk raw-byte cap ({additional} > {self.owner.raw_byte_limit}); lower the source/token cap"
                )
        else:
            additional = 0
        if self._pending["acquired_documents"] and (
            self._pending["acquired_documents"] == self.owner.record_limit
            or sum(self._sizes.values()) + additional > self.owner.raw_byte_limit
        ):
            self.seal()
        if not self._streams:
            index = len(self._sealed)
            self._streams = {
                name: self._raw_path(index, name)
                .with_name(self._raw_path(index, name).name + ".tmp")
                .open("xb")
                for name in self.owner.arrays
            }
            self._hashes = {name: hashlib.sha256() for name in self.owner.arrays}
        self._pending["acquired_documents"] += 1
        if data is None:
            self._pending["skipped_documents"] += 1
        else:
            self._pending["retained_documents"] += 1
            self._pending["output_tokens"] += (
                len(data["ids"]) // self.owner.arrays["ids"].itemsize
            )
            started = time.monotonic()
            for name, raw in data.items():
                if self._streams[name].write(raw) != len(raw):
                    raise OSError("short staging raw write")
                self._hashes[name].update(raw)
                self._sizes[name] += len(raw)
                if _after_unsealed_chunk_write is not None:
                    self._streams[name].flush()
                    os.fsync(self._streams[name].fileno())
                    _after_unsealed_chunk_write(
                        self.split, len(self._sealed), Path(self._streams[name].name)
                    )
            if self.telemetry is not None:
                self.telemetry.add("spool_write_seconds", time.monotonic() - started)

    def seal(self) -> None:
        if not self._pending["acquired_documents"]:
            return
        index = len(self._sealed)
        started = time.monotonic()
        metadata = {}
        fingerprints = {}
        for name, dtype in self.owner.arrays.items():
            stream = self._streams[name]
            stream.flush()
            os.fsync(stream.fileno())
            stream.close()
            path = self._raw_path(index, name)
            Path(stream.name).replace(path)
            metadata[name] = {
                "dtype": dtype.str,
                "length": self._sizes[name],
                "sha256": self._hashes[name].hexdigest(),
            }
            fingerprints[name] = _fingerprint(path)
        sync_directory(self.root)
        receipt = self._receipt_path(index)
        payload = {
            "schema_version": 1,
            "split": self.split,
            "index": index,
            "first_acquired_index": self._state["acquired_documents"] + 1,
            **self._pending,
            "arrays": metadata,
        }
        self.owner._validate_receipt(self.split, index, payload)
        _store_document(receipt, payload)
        self._sealed.append((payload, fingerprints))
        for key in self._state:
            self._state[key] += self._pending[key]
        self._pending = {key: 0 for key in self._state}
        self._streams = {}
        self._hashes = {}
        self._sizes = {name: 0 for name in self.owner.arrays}
        if self.telemetry is not None:
            self.telemetry.add("finalize_fsync_seconds", time.monotonic() - started)
        if _after_sealed_chunk is not None:
            _after_sealed_chunk(self.split, index, receipt)

    def adopt(self, work: SplitChunks, *, first_acquired_index: int) -> None:
        """Commit independently written chunks in source order without copying bytes."""
        if (
            self._pending["acquired_documents"]
            or work._pending["acquired_documents"]
            or work.owner.root.parent != self.root
            or work.split != self.split
            or work.owner.arrays != self.owner.arrays
            or work.owner._owner["cache_identity"]
            != {"parent_owner_sha256": canonical_digest(self.owner._owner)}
            or not re.fullmatch(f"work-{self.split}-[0-9]{{9,}}", work.root.name)
            or work.root.is_symlink()
            or _document(work.root / "staging.json") != work.owner._owner
            or first_acquired_index != self._state["acquired_documents"] + 1
        ):
            raise ValueError(
                "worker chunks do not extend the committed source frontier"
            )
        for source_index, (payload, fingerprints) in enumerate(work._sealed):
            if _document(work._receipt_path(source_index)) != payload:
                raise ValueError("worker receipt changed before adoption")
            index = len(self._sealed)
            committed = {
                **payload,
                "index": index,
                "first_acquired_index": first_acquired_index
                + payload["first_acquired_index"]
                - 1,
            }
            self.owner._validate_receipt(self.split, index, committed)
            if (
                committed["first_acquired_index"]
                != self._state["acquired_documents"] + 1
            ):
                raise ValueError("worker chunk source frontier is not contiguous")
            for name in self.owner.arrays:
                source = work._raw_path(source_index, name)
                destination = self._raw_path(index, name)
                if _fingerprint(source) != fingerprints[name]:
                    raise ValueError("worker raw chunk changed before adoption")
                if destination.exists() or destination.is_symlink():
                    raise ValueError("worker adoption destination already exists")
                source.rename(destination)
                renamed = _fingerprint(destination)
                if renamed[:-1] != fingerprints[name][:-1]:
                    raise ValueError("worker raw chunk changed during adoption")
                fingerprints[name] = renamed
            sync_directory(self.root)
            _store_document(self._receipt_path(index), committed)
            self._sealed.append((committed, fingerprints))
            for key in self._state:
                self._state[key] += committed[key]
            if _after_sealed_chunk is not None:
                _after_sealed_chunk(self.split, index, self._receipt_path(index))
        self.owner.discard_work(work.root)

    def _assembly_inputs(self) -> str | None:
        if self.owner.proofs is None:
            return None
        paths = []
        for index, (_, stamps) in enumerate(self._sealed):
            paths.append(self._receipt_path(index))
            for name, stamp in stamps.items():
                path = self._raw_path(index, name)
                if _fingerprint(path) != stamp:
                    raise ValueError(f"sealed staging chunk changed: {path}")
                paths.append(path)
        try:
            index, _ = stat_index(paths)
        except (OSError, Untrustable) as error:
            _LOG.warning("prepared %s checkpoint unavailable (%s)", self.split, error)
            return None
        return canonical_digest(
            [
                self.owner._owner,
                self.split,
                verifier_authority("prepared_data", 1),
                index,
                [payload for payload, _ in self._sealed],
            ]
        )

    def _checkpoint_path(self, name: str) -> Path:
        key = canonical_digest([str(self.root.resolve()), self.split, name])
        return self.owner.proofs.directory / f"prepared-assembly-{key}.json"

    def _load_checkpoint(self, name: str, inputs: str | None) -> dict | None:
        if inputs is None:
            return None
        receipt = self.owner.proofs.load(self._checkpoint_path(name))
        if receipt is not None and receipt.get("inputs") == inputs:
            return receipt["state"]
        return None

    def _record_checkpoint(self, name: str, inputs: str, state: dict) -> bool:
        try:
            saved = self.owner.proofs.publish(
                self._checkpoint_path(name), {"inputs": inputs, "state": state}
            )
        except OSError as error:
            _LOG.warning("prepared %s checkpoint unavailable (%s)", name, error)
            return False
        if not saved:
            _LOG.warning("prepared %s checkpoint store unavailable", name)
        return saved

    def _copy_chunk(self, index: int, name: str, output: ViewOutput) -> None:
        receipt, fingerprints = self._sealed[index]
        source_path = self._raw_path(index, name)
        if _fingerprint(source_path) != fingerprints[name]:
            raise ValueError(
                f"sealed staging chunk changed before finalization: {source_path}"
            )
        size = 0
        with source_path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                output.write(block)
                size += len(block)
        if (
            _fingerprint(source_path) != fingerprints[name]
            or size != receipt["arrays"][name]["length"]
        ):
            raise ValueError(
                f"sealed staging chunk changed during finalization: {source_path}"
            )

    def _finish_array(
        self, name: str, dtype: np.dtype, inputs: str | None
    ) -> VerifiedFile:
        field = "" if name == "ids" else "_" + name
        path = self.root / f"{self.split}{field}.npy"
        temporary = path.with_name(path.stem + ".tmp.npy")
        count = self._state["output_tokens"]
        header = io.BytesIO()
        np.lib.format.write_array_header_1_0(
            header,
            {
                "descr": np.lib.format.dtype_to_descr(dtype),
                "fortran_order": False,
                "shape": (count,),
            },
        )
        expected_size = header.tell() + count * dtype.itemsize
        for candidate in (path, temporary):
            if candidate.is_symlink() or (
                candidate.exists() and not candidate.is_file()
            ):
                raise ValueError(f"unexpected staging output: {candidate}")
        state = self._load_checkpoint(path.name, inputs)
        if state is not None and (
            type(state.get("next_chunk")) is not int
            or not 0 <= state["next_chunk"] <= len(self._sealed)
        ):
            state = None
        completed = state is not None and state["next_chunk"] == len(self._sealed)
        if completed and path.is_file() and not temporary.exists():
            proof = verify_file(
                path,
                expected_sha256=state["prefix_sha256"],
                proof_store=self.owner.proofs,
                verification_mode="verified_reuse",
            )
            if proof.size_bytes != expected_size or proof.size_bytes != state["end"]:
                raise ValueError(f"prepared assembly size mismatch: {path}")
            if self.telemetry is not None:
                self.telemetry.reused_assembly_bytes += proof.size_bytes
            return proof

        # A stale final array must not overlap a complete replacement on disk.
        path.unlink(missing_ok=True)
        indexed = 0
        started = time.monotonic()
        reusable = state is not None and self.owner.proofs.trusted(temporary)
        if not reusable:
            temporary.unlink(missing_ok=True)
        with temporary.open("r+b" if reusable else "xb") as stream:
            output = ViewOutput(stream)
            if reusable:
                indexed = state["next_chunk"]
                expected_end = header.tell() + sum(
                    self._sealed[index][0]["arrays"][name]["length"]
                    for index in range(indexed)
                )
                digest = (
                    output.validated_prefix(state)
                    if state["end"] == expected_end
                    else None
                )
                if digest is not None:
                    output.whole, output.offset = digest, state["end"]
                    stream.seek(output.offset)
                    if os.fstat(stream.fileno()).st_size != output.offset:
                        stream.truncate()
                        os.fsync(stream.fileno())
                    if self.telemetry is not None:
                        self.telemetry.reused_assembly_bytes += output.offset
                else:
                    indexed = 0
            if output.offset == 0:
                stream.seek(0)
                stream.truncate()
                output.write(header.getvalue())
            if inputs is not None:
                # The marker can survive a stop only once the path itself is durable.
                sync_directory(self.root)
            saved_at = output.offset
            for index in range(indexed, len(self._sealed)):
                self._copy_chunk(index, name, output)
                if (
                    inputs is not None
                    and stream.tell() - saved_at >= _ASSEMBLY_WINDOW
                    and index + 1 < len(self._sealed)
                ):
                    part = output.seal()
                    if not self._record_checkpoint(
                        path.name, inputs, {**part, "next_chunk": index + 1}
                    ):
                        inputs = None
                    saved_at = part["end"]
                    output.offset = saved_at
            seal_started = time.monotonic()
            part = output.seal()
            if part["end"] != expected_size:
                raise ValueError(f"prepared assembly size mismatch: {path}")
            if inputs is not None:
                self._record_checkpoint(
                    path.name, inputs, {**part, "next_chunk": len(self._sealed)}
                )
            written = _fingerprint(temporary)
        temporary.replace(path)
        sync_directory(self.root)
        if _fingerprint(path)[:-1] != written[:-1]:
            raise ValueError(
                f"prepared array changed during assembly publication: {path}"
            )
        proof = _written_file(path, part["prefix_sha256"], part["end"])
        if inputs is not None:
            self.owner.proofs.record(file_binding(path, proof.sha256), proof)
        if self.telemetry is not None:
            self.telemetry.add("spool_write_seconds", seal_started - started)
            self.telemetry.add(
                "finalize_fsync_seconds", time.monotonic() - seal_started
            )
        return proof

    def finish(self) -> tuple[dict[str, VerifiedFile], dict[str, int]]:
        self.seal()
        inputs = self._assembly_inputs()
        if (
            inputs is not None
            and inputs != self._verified_inputs
            and not self._record_checkpoint("chunks", inputs, {})
        ):
            inputs = None
        proofs = {}
        for name, dtype in self.owner.arrays.items():
            proof = self._finish_array(name, dtype, inputs)
            proofs[proof.path.name] = proof
        if inputs is not None and self._assembly_inputs() != inputs:
            raise ValueError("sealed staging chunks changed during assembly")
        stats = {
            **self.state,
            "artifact_bytes": sum(proof.size_bytes for proof in proofs.values()),
            "artifact_files": len(proofs),
        }
        if self.telemetry is not None:
            self.telemetry.logical_output_bytes += stats["artifact_bytes"]
        return proofs, stats
