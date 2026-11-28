"""Transfer a verified inventory digest between local corpus commands."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

from klab.canonical import canonical_digest
from klab.corpus.release_verify import current_settings
from klab.training.manifest import sha256_file
from klab.verification_proofs import artifact_fingerprint
from klab.verifier_authority import verifier_authority

if TYPE_CHECKING:
    from klab.verification_proofs import ArtifactFingerprint


def _binding(path: Path, generation: ArtifactFingerprint):
    return {
        "path": str(path),
        "generation": list(generation[0]),
        "authority": canonical_digest(verifier_authority("file", 1)),
    }


def _receipt_path(store, path):
    return store.directory / ("family-digest-" + canonical_digest(str(path)) + ".json")


def record_inventory_digest(
    path: Path, digest: str, generation: ArtifactFingerprint
) -> None:
    """Retain byte evidence for an already checked immutable inventory."""
    settings = current_settings()
    store = settings.proof_store
    if store is None or store.read_only:
        return
    if not store.trusted(path):
        if settings.echo is not None:
            print(
                f"family digest: no receipt for untrusted path {path}",
                file=settings.echo,
            )
        return

    def unchanged():
        return artifact_fingerprint(path) == generation

    if not unchanged():
        raise ValueError(f"family inventory changed before receipt: {path}")
    try:
        retained = store.publish(
            _receipt_path(store, path),
            {"binding": _binding(path, generation), "sha256": digest},
            before_replace=unchanged,
        )
    except OSError as error:
        if settings.echo is not None:
            print(
                f"family digest: unable to record {path} ({error})", file=settings.echo
            )
        return
    if not retained and settings.echo is not None:
        print(
            f"family digest: receipt store unavailable for {path}", file=settings.echo
        )


def record_published_inventory(
    path: Path, digest: str, before: ArtifactFingerprint, descriptor: int
) -> None:
    """Check that the final path names the file just published by its writer."""
    after = artifact_fingerprint(descriptor)
    # Linking and unlinking the staging name legitimately changes ctime.
    if after[0][:-1] != before[0][:-1] or artifact_fingerprint(path) != after:
        raise ValueError(f"family inventory changed during publication: {path}")
    record_inventory_digest(path, digest, after)


@lru_cache(maxsize=16)
def _read_digest(path: Path, generation: ArtifactFingerprint) -> str:
    digest = sha256_file(path)
    if artifact_fingerprint(path) != generation:
        raise ValueError(f"family inventory changed during hashing: {path}")
    return digest


def inventory_digest(path: Path, *, cold: bool = False) -> str:
    """Read the same-generation byte receipt or independently hash the file."""
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"family inventory is not a file: {path}")
    generation = artifact_fingerprint(path)
    settings = current_settings()
    store = (
        settings.proof_store if settings.verification_mode == "verified_reuse" else None
    )
    if not cold and store is not None and store.trusted(path):
        receipt = store.load(_receipt_path(store, path))
        if (
            receipt is not None
            and receipt.get("binding") == _binding(path, generation)
            and artifact_fingerprint(path) == generation
        ):
            return receipt["sha256"]
    digest = sha256_file(path) if cold else _read_digest(path, generation)
    if artifact_fingerprint(path) != generation:
        raise ValueError(f"family inventory changed during hashing: {path}")
    if store is not None:
        record_inventory_digest(path, digest, generation)
    return digest
