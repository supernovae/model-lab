"""In-process evidence for immutable prepared arrays; disk metadata is never authority."""

from __future__ import annotations

import hashlib
import json
import os
import stat
import weakref
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import MappingProxyType

import numpy as np

from klab.training import manifest as manifest_module
from klab.verification_proofs import (
    ProofStore,
    VerificationMode,
    file_binding,
    validate_mode,
)

_SEAL = object()
_FILES: weakref.WeakSet[VerifiedFile] = weakref.WeakSet()


def _fingerprint(path: Path) -> tuple[int, int, int, int, int, int]:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode):
        raise ValueError(f"prepared file is not a regular file: {path}")
    return (
        info.st_dev,
        info.st_ino,
        info.st_mode,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    )


@dataclass(frozen=True, init=False, eq=False)
class VerifiedFile:
    """A SHA proof bound to a regular file and its identity in this process."""

    path: Path
    sha256: str
    fingerprint: tuple[int, int, int, int, int, int]
    cold_verified: bool
    _seal: object
    _issuer_pid: int

    def __init__(
        self,
        path: Path,
        sha256: str,
        fingerprint: tuple[int, int, int, int, int, int],
        *,
        _seal: object = None,
        cold_verified: bool = False,
    ) -> None:
        if _seal is not _SEAL:
            raise TypeError("VerifiedFile cannot be constructed from unsigned metadata")
        object.__setattr__(self, "path", path.resolve(strict=True))
        object.__setattr__(self, "sha256", sha256)
        object.__setattr__(self, "fingerprint", fingerprint)
        object.__setattr__(self, "_seal", _SEAL)
        object.__setattr__(self, "cold_verified", cold_verified)
        object.__setattr__(self, "_issuer_pid", os.getpid())
        _FILES.add(self)

    @property
    def size_bytes(self) -> int:
        return self.fingerprint[3]


def _owned_file(proof: object) -> bool:
    """Reject metadata, reconstructed objects, and inherited cross-process proofs."""
    return (
        isinstance(proof, VerifiedFile)
        and proof in _FILES
        and proof._issuer_pid == os.getpid()
        and proof._seal is _SEAL
    )


class HashingWriter:
    """Hash exactly the bytes handed to the final temporary file."""

    def __init__(self, handle: object) -> None:
        self.handle = handle
        self.digest = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes) -> int:
        count = self.handle.write(data)
        if count != len(data):
            raise OSError("short prepared array write")
        self.digest.update(data)
        self.size += count
        return count

    def seal(self, path: Path) -> VerifiedFile:
        """Sync a new private file and bind its generation to the written bytes."""
        os.fchmod(self.handle.fileno(), 0o600)
        self.handle.flush()
        os.fsync(self.handle.fileno())
        return _written_file(path, self.digest.hexdigest(), self.size)


@dataclass(frozen=True, init=False)
class VerifiedPreparedData:
    root: Path
    manifest_sha256: str
    proofs: Mapping[str, VerifiedFile]
    _seal: object

    def __init__(
        self,
        root: Path,
        manifest_sha256: str,
        proofs: dict[str, VerifiedFile],
        *,
        _seal: object = None,
    ) -> None:
        if _seal is not _SEAL:
            raise TypeError(
                "VerifiedPreparedData cannot be constructed from unsigned metadata"
            )
        object.__setattr__(self, "root", root.resolve(strict=True))
        object.__setattr__(self, "manifest_sha256", manifest_sha256)
        object.__setattr__(self, "proofs", MappingProxyType(dict(proofs)))
        object.__setattr__(self, "_seal", _SEAL)


def verify_file(
    path: Path,
    *,
    expected_sha256: str | None = None,
    memo: dict[object, VerifiedFile] | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    binding: dict[str, object] | None = None,
    hash_chunk: Callable[[bytes], None] | None = None,
    chunk_size: int = 1024**2,
) -> VerifiedFile:
    """Hash actual bytes, or reuse a fingerprint-matched same-operation proof."""
    hasher = manifest_module.sha256_file
    if hash_chunk is not None or chunk_size != 1024**2:
        hasher = partial(hasher, chunk_size=chunk_size, hash_chunk=hash_chunk)
    return _verify_file_with_hasher(
        path,
        expected_sha256=expected_sha256,
        memo=memo,
        hash_file=hasher,
        proof_store=proof_store,
        verification_mode=verification_mode,
        binding=binding,
    )


def _verify_file_with_hasher(
    path: Path,
    *,
    expected_sha256: str | None = None,
    memo: dict[object, VerifiedFile] | None = None,
    hash_file: Callable[[Path], str],
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    binding: dict[str, object] | None = None,
) -> VerifiedFile:
    """Internal wrapper for instrumenting the actual file hashing path."""
    validate_mode(verification_mode)
    signed_binding = binding
    if signed_binding is None and expected_sha256 is not None:
        signed_binding = file_binding(path, expected_sha256)
    fingerprint = _fingerprint(path)
    canonical = path.resolve(strict=True)
    if signed_binding is not None and (
        signed_binding.get("path") != str(canonical)
        or signed_binding.get("sha256") != expected_sha256
    ):
        raise ValueError("file proof binding differs from requested path or SHA")
    key = (canonical, fingerprint)
    proof = memo.get(key) if memo is not None else None
    if (
        not _owned_file(proof)
        or proof.fingerprint != fingerprint
        or proof.path != canonical
        or (verification_mode == "cold" and not proof.cold_verified)
    ):
        hit = (
            verification_mode == "verified_reuse"
            and proof_store is not None
            and signed_binding is not None
            and proof_store.lookup(signed_binding)
        )
        digest = expected_sha256 if hit else hash_file(path)
        if not hit and proof_store is not None and signed_binding is not None:
            if verification_mode == "verified_reuse":
                proof_store.hashed(signed_binding, fingerprint[3])
            else:
                proof_store.cold(signed_binding, bytes_hashed=fingerprint[3])
        if _fingerprint(path) != fingerprint:
            raise ValueError(f"prepared file changed during hashing: {path}")
        proof = VerifiedFile(
            path, digest, fingerprint, _seal=_SEAL, cold_verified=not hit
        )
        if (
            not hit
            and verification_mode == "verified_reuse"
            and proof_store is not None
            and signed_binding is not None
        ):
            # Reject mismatches before a cold proof can be published.
            if expected_sha256 is not None and digest != expected_sha256:
                raise ValueError(f"prepared file digest mismatch: {path}")
            proof_store.record(signed_binding, proof)
        if memo is not None:
            memo[key] = proof
    if expected_sha256 is not None and proof.sha256 != expected_sha256:
        raise ValueError(f"prepared file digest mismatch: {path}")
    return proof


def _written_file(path: Path, digest: str, size: int) -> VerifiedFile:
    """Private mint, called only with a digest accumulated by the final writer."""
    fingerprint = _fingerprint(path)
    if fingerprint[3] != size:
        raise ValueError(f"prepared write size changed: {path}")
    return VerifiedFile(path, digest, fingerprint, _seal=_SEAL, cold_verified=True)


def _relocate_proofs(
    root: Path, proofs: dict[str, VerifiedFile]
) -> dict[str, VerifiedFile]:
    """Rebind proofs after atomic directory rename without re-reading array bytes."""
    relocated = {}
    for name, proof in proofs.items():
        path = root / name
        if not _owned_file(proof) or _fingerprint(path) != proof.fingerprint:
            raise ValueError(f"prepared array changed during publication: {path}")
        relocated[name] = VerifiedFile(
            path,
            proof.sha256,
            proof.fingerprint,
            _seal=_SEAL,
            cold_verified=proof.cold_verified,
        )
    return relocated


def required_arrays(
    manifest: dict[str, object],
) -> dict[str, tuple[dict[str, object], str, int]]:
    """Describe the exact files a prepared bundle must hold."""
    if manifest.get("packing_version") != "contiguous-eos-v6":
        raise ValueError(
            "prepared data uses an unsupported packing version; prepare it again"
        )
    result: dict[str, tuple[dict[str, object], str, int]] = {}
    for split in ("train", "validation"):
        entry = manifest.get(split)
        if not isinstance(entry, dict):
            raise ValueError("missing prepared split metadata")  # noqa: TRY004 - invalid serialized schema
        if split != "train" or "train_reference" not in manifest:
            result[f"{split}.npy"] = (entry, "int32", 1)
    supervision = manifest.get("supervision")
    if (
        isinstance(supervision, dict)
        and supervision.get("kind") == "token-loss-mask-v1"
    ):
        if (
            not isinstance(supervision, dict)
            or supervision.get("kind") != "token-loss-mask-v1"
            or set(supervision) != {"kind", "train", "validation"}
        ):
            raise ValueError("invalid supervision descriptor")
        for split in ("train", "validation"):
            entry = supervision.get(split)
            if not isinstance(entry, dict) or entry.get("shape") != manifest[split].get(
                "shape"
            ):
                raise ValueError("supervision shape differs from token IDs")
            result[f"{split}_supervision.npy"] = (entry, "bool", 1)
    elif supervision != {"kind": "all_tokens"}:
        raise ValueError("invalid all-token supervision descriptor")
    byte = manifest.get("byte_addressing")
    if byte is not None:
        if not isinstance(byte, dict) or byte.get("kind") != "raw-utf8-suffix-v1":
            raise ValueError("invalid byte-address descriptor")
        for split in ("train", "validation"):
            entry = byte.get(split)
            if not isinstance(entry, dict) or entry.get("shape") != manifest[split].get(
                "shape"
            ):
                raise ValueError("byte address shape differs from token IDs")
            result[f"{split}_byte_addresses.npy"] = (entry, "int32", 1)
    role_ids = manifest.get("role_ids")
    if role_ids is not None:
        if not isinstance(role_ids, dict) or role_ids.get("kind") != "role-ids-v1":
            raise ValueError("invalid role_ids descriptor")
        for split in ("train", "validation"):
            entry = role_ids.get(split)
            if not isinstance(entry, dict) or entry.get("shape") != manifest[split].get(
                "shape"
            ):
                raise ValueError("role_ids shape differs from token IDs")
            result[f"{split}_role_ids.npy"] = (entry, "uint8", 1)
    decision_targets = manifest.get("decision_targets")
    if decision_targets is not None:
        option_ids = (
            decision_targets.get("option_token_ids")
            if isinstance(decision_targets, dict)
            else None
        )
        if (
            not isinstance(decision_targets, dict)
            or decision_targets.get("kind") != "legal-option-probs-v1"
            or not isinstance(option_ids, list)
            or len(option_ids) != 26
            or any(
                isinstance(v, bool) or not isinstance(v, int) or v < 0
                for v in option_ids
            )
            or len(set(option_ids)) != 26
        ):
            raise ValueError("invalid decision_targets descriptor")
        for split in ("train", "validation"):
            idx_entry = decision_targets.get(f"{split}_index")
            tgt_entry = decision_targets.get(f"{split}_targets")
            tgt_shape = tgt_entry.get("shape") if isinstance(tgt_entry, dict) else None
            if (
                not isinstance(idx_entry, dict)
                or idx_entry.get("shape") != manifest[split].get("shape")
                or not isinstance(tgt_entry, dict)
                or not isinstance(tgt_shape, list)
                or len(tgt_shape) != 2
                or tgt_shape[0] < 1
                or tgt_shape[1] != 27
            ):
                raise ValueError("decision_targets shape mismatch")
            result[f"{split}_decision_index.npy"] = (idx_entry, "int32", 1)
            result[f"{split}_decision_targets.npy"] = (tgt_entry, "float32", 2)
    return result


def required_prepared_members(manifest: dict) -> dict:
    """Describe prepared files, including byte files in a reference bundle."""
    members = required_arrays(manifest)
    rho1 = manifest.get("rho1_loss_weights")
    if rho1 is not None:
        if (
            not isinstance(rho1, dict)
            or rho1.get("filename")
            not in {"loss_weights.fp16.npy", "loss_weights.u8.npy"}
            or rho1.get("encoding") != "ref_loss_nats"
            or rho1.get("shape") != manifest["train"].get("shape")
            or rho1.get("tokens") != manifest["train"].get("tokens")
            or (
                rho1.get("filename") == "loss_weights.fp16.npy"
                and rho1.get("dtype") != "float16"
            )
            or (
                rho1.get("filename") == "loss_weights.u8.npy"
                and rho1.get("dtype") != "uint8"
            )
            or not isinstance(rho1.get("keep_fraction"), (int, float))
            or not 0.0 < float(rho1["keep_fraction"]) <= 1.0
            or not isinstance(rho1.get("min_weight"), (int, float))
            or not 0.0 <= float(rho1["min_weight"]) <= 1.0
            or not isinstance(rho1.get("ref_checkpoint_sha256"), str)
            or len(rho1["ref_checkpoint_sha256"]) != 64
        ):
            raise ValueError("invalid rho1_loss_weights manifest metadata")
        members[rho1["filename"]] = (rho1, rho1["dtype"], 1)
    reference_only = "train_reference" in manifest
    packing = (manifest.get("cache_identity") or {}).get("packing") or {}
    if reference_only != (packing.get("mixture_prepared_storage") == "references"):
        raise ValueError("prepared storage differs from its packing settings")
    if not reference_only:
        return members
    reference = manifest["train_reference"]
    mixture = manifest.get("token_mixture")
    schedule = mixture.get("token_schedule") if isinstance(mixture, dict) else None
    train = manifest["train"]
    positions = train.get("tokens")
    if (
        manifest.get("source") != "local_token_mixture"
        or manifest.get("byte_addressing") is not None
        or "train_supervision.npy" not in members
        or not isinstance(reference, dict)
        or set(reference) != {"cache_root", "bos", "pad", "seq_len"}
        or not isinstance(reference["cache_root"], str)
        or not Path(reference["cache_root"]).is_absolute()
        or ".." in Path(reference["cache_root"]).parts
        or any(
            type(reference[k]) is not int or not 0 <= reference[k] < 2**31
            for k in ("bos", "pad")
        )
        or type(reference["seq_len"]) is not int
        or reference["seq_len"] <= 0
        or reference["seq_len"] != packing.get("mixture_row_tokens")
        or not isinstance(schedule, dict)
        or train.get("dtype") != "int32"
        or type(positions) is not int
        or positions < 2
        or train.get("shape") != [positions]
        or (positions - 1) % reference["seq_len"]
        or type(train.get("size_bytes")) is not int
        or train["size_bytes"] <= 4 * positions
    ):
        raise ValueError("invalid reference-only prepared training descriptor")
    files = {
        "train.schedule.bin": (schedule.get("sha256"), schedule.get("bytes")),
        "train.records.jsonl": (
            mixture.get("train_records_sha256"),
            mixture.get("train_records_bytes"),
        ),
    }
    for name, (digest, size) in {
        **files,
        "logical train": (train.get("sha256"), train["size_bytes"]),
    }.items():
        if (
            not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
            or type(size) is not int
            or size <= 0
        ):
            raise ValueError(f"invalid prepared reference file metadata: {name}")
    members.update(
        {
            name: ({"sha256": digest, "size_bytes": size}, None, 0)
            for name, (digest, size) in files.items()
        }
    )
    return members


def _receipt_from_proofs(
    root: Path, manifest: dict[str, object], proofs: dict[str, VerifiedFile]
) -> VerifiedPreparedData:
    """Validate file proofs against signed manifest, NPY headers, and exact inventory."""
    from klab.canonical import canonical_digest

    if root.is_symlink():
        raise ValueError("prepared root is a symlink")
    root = root.resolve(strict=True)
    if not root.is_dir():
        raise ValueError("prepared root is not a directory")
    manifest_path = root / "manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("prepared manifest is a symlink")
    if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("prepared manifest changed during verification")
    signed = dict(manifest)
    digest = signed.pop("manifest_sha256", None)
    if not isinstance(digest, str) or canonical_digest(signed) != digest:
        raise ValueError("prepared manifest signature mismatch")
    required = required_prepared_members(manifest)
    if set(proofs) != set(required):
        raise ValueError("prepared array proofs do not match manifest inventory")
    expected = {*required, "manifest.json"}
    if (root / ".klab-cache-owner.json").exists() or (
        root / ".klab-cache-owner.json"
    ).is_symlink():
        expected.add(".klab-cache-owner.json")
    if {entry.name for entry in root.iterdir()} != expected:
        raise ValueError("unexpected prepared file inventory")
    for entry in root.iterdir():
        if entry.is_symlink() or not entry.is_file():
            raise ValueError(
                f"prepared inventory contains symlink or non-file: {entry}"
            )
    for name, (metadata, dtype, ndim) in required.items():
        path = root / name
        proof = proofs[name]
        if (
            not _owned_file(proof)
            or proof.path != path
            or proof.fingerprint != _fingerprint(path)
        ):
            raise ValueError(f"prepared proof is stale or forged: {path}")
        if dtype is None:
            if (
                metadata.get("sha256") != proof.sha256
                or metadata.get("size_bytes") != proof.size_bytes
            ):
                raise ValueError(f"prepared file metadata mismatch: {path}")
            continue
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        shape = metadata.get("shape")
        if (
            values.ndim != ndim
            or values.dtype != np.dtype(dtype)
            or len(values) == 0
            or not isinstance(shape, list)
            or len(shape) != ndim
            or any(type(dimension) is not int or dimension <= 0 for dimension in shape)
            or shape != list(values.shape)
            or type(metadata.get("dtype")) is not str
            or metadata["dtype"] != values.dtype.name
            or type(metadata.get("tokens")) is not int
            or metadata["tokens"] != values.shape[0]
            or type(metadata.get("sha256")) is not str
            or metadata["sha256"] != proof.sha256
            or type(metadata.get("size_bytes")) is not int
            or metadata["size_bytes"] != proof.size_bytes
        ):
            raise ValueError(f"prepared array metadata mismatch: {path}")
        if proof.fingerprint != _fingerprint(path):
            raise ValueError(f"prepared array changed during header validation: {path}")
    return VerifiedPreparedData(root, digest, proofs, _seal=_SEAL)
