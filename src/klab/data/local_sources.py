"""Byte identity and exact split audits for local preparation inputs."""

from __future__ import annotations

import hashlib
import logging
import stat
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from klab.canonical import canonical_digest
from klab.data.conversations import iter_rendered_conversations
from klab.data.datasets import iter_documents
from klab.training.manifest import sha256_file
from klab.verification_proofs import (
    ArtifactFingerprint,
    ProofStore,
    artifact_fingerprint,
)
from klab.verifier_authority import scoped_modules, verifier_authority

if TYPE_CHECKING:
    from klab.config.models import DatasetConfig
    from klab.corpus.export import AuthenticatedExport
    from klab.data.preparation_telemetry import PreparationTelemetry

_LOG = logging.getLogger(__name__)
_SPLITS = ("train", "validation")
_LOCAL_SOURCES = {"local_text", "local_chat", "local_preference"}


@dataclass(frozen=True)
class SourceFile:
    path: Path
    resolved: Path
    generation: ArtifactFingerprint

    @classmethod
    def capture(cls, path: Path) -> SourceFile:
        resolved = path.resolve(strict=True)
        if not stat.S_ISREG(resolved.lstat().st_mode):
            raise ValueError(f"local source is not a regular file: {path}")
        return cls(path, resolved, artifact_fingerprint(resolved))

    def unchanged(self) -> bool:
        try:
            return (
                self.path.resolve(strict=True) == self.resolved
                and stat.S_ISREG(self.resolved.lstat().st_mode)
                and artifact_fingerprint(self.resolved) == self.generation
            )
        except OSError:
            return False

    def digest(
        self, store: ProofStore | None, telemetry: PreparationTelemetry | None
    ) -> str:
        if store is not None and not store.trusted(self.path):
            store = None
        receipt = None
        body = None
        if store is not None:
            key = canonical_digest(str(self.resolved))
            receipt = store.directory / f"local-source-sha256-{key}.json"
            body = {
                "path": str(self.resolved),
                "generation": list(self.generation[0]),
                "verifier": verifier_authority("file", 1)["sha256"],
            }
            saved = store.load(receipt)
            if saved is not None and saved.get("input") == body and self.unchanged():
                if telemetry is not None:
                    telemetry.reused_source_hash_bytes += self.generation[0][4]
                return saved["sha256"]
        started = time.monotonic()
        digest = sha256_file(self.resolved)
        if not self.unchanged():
            raise ValueError(f"local source changed during hashing: {self.path}")
        if telemetry is not None:
            telemetry.add("source_identity_hash_seconds", time.monotonic() - started)
            telemetry.source_hash_bytes += self.generation[0][4]
        if receipt is not None:
            _save(
                store,
                receipt,
                {"input": body, "sha256": digest},
                unchanged=self.unchanged,
            )
        return digest


@dataclass(frozen=True)
class LocalSources:
    train: SourceFile
    validation: SourceFile

    @classmethod
    def for_dataset(cls, config: DatasetConfig) -> LocalSources | None:
        if config.source not in _LOCAL_SOURCES:
            return None
        paths = (config.train_path, config.validation_path)
        if not all(isinstance(path, Path) and path.is_file() for path in paths):
            raise ValueError(
                f"{config.source} requires readable train_path and validation_path"
            )
        return cls(SourceFile.capture(paths[0]), SourceFile.capture(paths[1]))

    def unchanged(self) -> bool:
        return self.train.unchanged() and self.validation.unchanged()

    def require_unchanged(self) -> None:
        if not self.unchanged():
            raise ValueError("local source changed during preparation")

    def identity(
        self,
        *,
        export: AuthenticatedExport | None = None,
        store: ProofStore | None = None,
        telemetry: PreparationTelemetry | None = None,
    ) -> dict[str, str]:
        if export is not None:
            return {
                f"{split}_sha256": str(export.binding[f"{split}_sha256"])
                for split in _SPLITS
            }
        return {
            f"{split}_sha256": getattr(self, split).digest(store, telemetry)
            for split in _SPLITS
        }


def _save(
    store: ProofStore,
    receipt: Path,
    evidence: dict[str, object],
    *,
    unchanged: Callable[[], bool],
) -> None:
    try:
        if store.publish(receipt, evidence, before_replace=unchanged):
            return
    except OSError as error:
        _LOG.warning(
            "local preparation receipt unavailable for %s (%s)", receipt, error
        )
        return
    _LOG.warning("local preparation receipt store unavailable for %s", receipt)


def require_isolated_splits(
    config: DatasetConfig, *, local_text_source_bytes: int | None = None
) -> None:
    """Check all source records, retaining only held-out text digests in memory."""
    if config.source not in _LOCAL_SOURCES:
        return

    def texts(split: str, modes: set[str]) -> Iterator[str]:
        if config.source == "local_chat":
            for item in iter_rendered_conversations(
                getattr(config, f"{split}_path"), config.template
            ):
                modes.add(item.loss_mode)
                yield item.text
        else:
            yield from iter_documents(
                config, split, local_text_source_bytes=local_text_source_bytes
            )

    train_modes, validation_modes = set(), set()
    heldout, candidates = set(), set()
    for text in texts("validation", validation_modes):
        candidates.add(hash(text))
        heldout.add(hashlib.sha256(text.encode("utf-8")).digest())
    # The process-local hash only rejects nonmatches. Confirm every candidate
    # with the same full rendered-text digest used in the exact audit.
    for text in texts("train", train_modes):
        if (
            hash(text) in candidates
            and hashlib.sha256(text.encode("utf-8")).digest() in heldout
        ):
            raise ValueError(
                f"{config.source} train and validation contain an overlapping conversation"
            )
    if config.source == "local_chat" and (
        len(train_modes) != 1 or train_modes != validation_modes
    ):
        raise ValueError(
            "local_chat training and validation must use one matching supervision mode"
        )


def audit_local_sources(
    config: DatasetConfig,
    sources: LocalSources,
    identity: dict[str, str],
    *,
    store: ProofStore | None,
    local_text_source_bytes: int | None,
    telemetry: PreparationTelemetry,
) -> None:
    """Reuse the audit only for identical split bytes, parsing and rendering."""
    receipt = None
    evidence = None
    if store is not None:
        settings = [
            config.source,
            config.template.model_dump(mode="json"),
            local_text_source_bytes,
        ]
        code = scoped_modules(
            data=("data.datasets", "data.conversations", "data.local_sources"),
            leaves=("token_encode_worker", "chat_template", "evaluation.chat"),
        )
        key = canonical_digest([settings, identity, code])
        receipt = store.directory / f"local-source-audit-{key}.json"
        evidence = {"audit": key}
        if store.load(receipt) == evidence:
            sources.require_unchanged()
            telemetry.source_audit_reused = True
            return

    started = time.monotonic()
    require_isolated_splits(config, local_text_source_bytes=local_text_source_bytes)
    sources.require_unchanged()
    telemetry.add("source_audit_seconds", time.monotonic() - started)
    if receipt is not None:
        _save(store, receipt, evidence, unchanged=sources.unchanged)
