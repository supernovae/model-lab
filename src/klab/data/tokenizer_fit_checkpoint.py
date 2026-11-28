"""Host-local proof of fitted and audited tokenizer output generations."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import tokenizers

from klab.canonical import canonical_digest
from klab.result_publication import sync_directory
from klab.verification_proofs import ArtifactFingerprint, artifact_fingerprint
from klab.verifier_authority import verifier_authority

if TYPE_CHECKING:
    from klab.verification_proofs import ProofStore

_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class FittedTokenizer:
    sha256: str
    generation: ArtifactFingerprint

    def require_unchanged(self, path: Path) -> None:
        if artifact_fingerprint(path) != self.generation:
            raise ValueError(f"fitted tokenizer changed: {path}")


class FitCheckpoint:
    """Reuse the exact writer's fit or completed audit across local retries."""

    def __init__(self, store: ProofStore, output: Path, request: dict) -> None:
        self._store = store
        destination = str(output.absolute())
        self._path = store.directory / (
            "tokenizer-fit-" + canonical_digest(destination) + ".json"
        )
        self._identity = canonical_digest(
            {
                "destination": destination,
                "request": request,
                "tokenizers": tokenizers.__version__,
                "authority": verifier_authority("tokenizer", 1)["sha256"],
            }
        )

    def load(self, directory: Path, *, audited: bool = False) -> FittedTokenizer | None:
        saved = self._store.load(self._path)
        if (
            saved is None
            or saved.get("identity") != self._identity
            or saved.get("audited") != audited
            or not isinstance(saved.get("sha256"), str)
        ):
            return None
        files = saved.get("files")
        expected = (
            {"tokenizer.json", "tokenizer_manifest.json"}
            if audited
            else {"tokenizer.json"}
        )
        if not isinstance(files, dict) or set(files) != expected:
            return None
        try:
            for name, generation in files.items():
                path = directory / name
                if not self._store.trusted(path) or artifact_fingerprint(path) != tuple(
                    map(tuple, generation)
                ):
                    return None
        except OSError:
            return None
        return FittedTokenizer(
            saved["sha256"],
            tuple(map(tuple, files["tokenizer.json"])),
        )

    def record(
        self,
        directory: Path,
        fitted: FittedTokenizer,
        *,
        manifest_generation: ArtifactFingerprint | None = None,
    ) -> None:
        if self._store.read_only:
            return
        files = {"tokenizer.json": fitted.generation}
        if manifest_generation is not None:
            files["tokenizer_manifest.json"] = manifest_generation
        if any(not self._store.trusted(directory / name) for name in files):
            _LOG.warning(
                "tokenizer fit receipt root is outside trusted storage: %s", directory
            )
            return

        def unchanged() -> bool:
            return all(
                artifact_fingerprint(directory / name) == generation
                for name, generation in files.items()
            )

        sync_directory(directory)
        try:
            saved = self._store.publish(
                self._path,
                {
                    "identity": self._identity,
                    "audited": manifest_generation is not None,
                    "sha256": fitted.sha256,
                    "files": files,
                },
                before_replace=unchanged,
            )
        except OSError as error:
            _LOG.warning("tokenizer fit receipt unavailable (%s)", error)
        else:
            if not saved:
                _LOG.warning("tokenizer fit receipt store unavailable")
