"""Verify existing typed experiment inputs without acquiring or preparing data."""

from __future__ import annotations

import json
import os
import re
import weakref
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import Field, model_validator

from klab.canonical import canonical_json
from klab.config.models import StrictModel
from klab.experiments.artifact_paths import artifact_path
from klab.training.manifest import sha256_file
from klab.verification_proofs import (
    ArtifactFingerprint,
    ProofStore,
    VerificationMode,
    artifact_binding,
    artifact_fingerprint,
    validate_mode,
)

_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_HEX = re.compile(r"^[0-9a-f]{64}$")


class Artifact(StrictModel):
    """An external immutable input: its kind, producer, identity and location."""

    kind: Literal[
        "source_snapshot",
        "dataset_snapshot",
        "corpus_build",
        "corpus_release",
        "corpus_export",
        "tokenizer",
        "prepared_data",
        "stage_bundle",
        "checkpoint",
    ]
    version: int = Field(ge=1)
    producer: str
    identifier: str
    sha256: str
    path: str
    state: Literal["full", "weights"] | None = None

    @model_validator(mode="after")
    def valid_reference(self) -> Artifact:
        if not _ID.fullmatch(self.identifier) or not self.producer:
            raise ValueError("artifact requires safe identifier and producer")
        if not _HEX.fullmatch(self.sha256):
            raise ValueError(f"{self.kind} artifact requires a full SHA-256")
        return self


if TYPE_CHECKING:
    from klab.config.models import DatasetConfig
    from klab.data.verification import VerifiedPreparedData


def _safe_path(reference: str, source: Path) -> Path:
    target = artifact_path(reference, source)
    if not target.exists():
        raise ValueError(f"missing artifact: {target}")
    for component in (target, *target.parents):
        if component.is_symlink():
            raise ValueError(f"symlinked artifact path: {component}")
    if target.is_dir():
        for member in target.rglob("*"):
            if member.is_symlink():
                raise ValueError(f"symlinked artifact member: {member}")
    elif not target.is_file():
        raise ValueError(f"artifact is not a regular file or directory: {target}")
    return target


def _json_file(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise TypeError(f"artifact manifest must be an object: {path}")
    return raw


def _require_directory(path: Path, manifest: str) -> dict[str, Any]:
    if not path.is_dir():
        raise ValueError(f"expected a directory with {manifest}: {path}")
    return _json_file(path / manifest)


def _identity(artifact: Artifact, actual: object, digest: object) -> None:
    if actual != artifact.identifier:
        raise ValueError(
            f"logical identifier mismatch: expected {artifact.identifier}, got {actual}"
        )
    if digest != artifact.sha256:
        raise ValueError(
            f"domain digest mismatch: expected {artifact.sha256}, got {digest}"
        )


def _check_snapshot_paths(path: Path, manifest: dict[str, Any]) -> None:
    snapshots = manifest.get("snapshots")
    if not isinstance(snapshots, list):
        raise TypeError("missing build/release snapshot inventory")
    for item in snapshots:
        if not isinstance(item, dict):
            raise TypeError("invalid snapshot inventory entry")
        source_id, digest = item.get("source_id"), item.get("sha256")
        if (
            not isinstance(source_id, str)
            or not source_id
            or Path(source_id).name != source_id
            or not isinstance(digest, str)
            or len(digest) != 64
            or any(character not in "0123456789abcdef" for character in digest)
        ):
            raise ValueError("invalid snapshot identity")
        _safe_path(str(path.parent.parent / "snapshots" / source_id / digest), path)


def _same_snapshot_metadata(left: dict, right: dict) -> bool:
    from klab.corpus.bounded_metadata import DiskRows

    # The bounded reader always spills a valid snapshot's file inventory.
    # With two ordinary manifests, keep the built-in container comparison.
    if not isinstance(left.get("files"), DiskRows) and not isinstance(
        right.get("files"), DiskRows
    ):
        return left == right

    def equal(first, second) -> bool:
        if isinstance(first, DiskRows) and isinstance(second, DiskRows):
            if first.store is second.store and first.identifier == second.identifier:
                # A cache hit authenticated the same materialized collection.
                # Comparing its rows individually would decode both views again.
                return len(first) == len(second)
            return first == second
        if isinstance(first, DiskRows) or isinstance(second, DiskRows):
            return first == second
        if isinstance(first, dict) and isinstance(second, dict):
            return first.keys() == second.keys() and all(
                equal(value, second[key]) for key, value in first.items()
            )
        if isinstance(first, list) and isinstance(second, list):
            return len(first) == len(second) and all(
                equal(left_row, right_row)
                for left_row, right_row in zip(first, second, strict=True)
            )
        return first == second

    return equal(left, right)


def _verify_domain(
    artifact: Artifact,
    path: Path,
    *,
    dataset: DatasetConfig | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    snapshot: _SourceSnapshot | None = None,
) -> None:
    kind = artifact.kind
    if kind == "dataset_snapshot":
        from klab.data.sources import verify_snapshot

        if artifact.version != 1 or not path.is_file() or path.name != "manifest.json":
            raise ValueError("dataset snapshot requires version 1 and manifest.json")
        verified = verify_snapshot(path, verification_mode="cold")
        if verified.get("format") != "klab-dataset-snapshot-v1":
            raise ValueError("dataset snapshot requires a native source-lock manifest")
        _identity(
            artifact, verified["lock"]["lock_sha256"], verified["manifest_sha256"]
        )
    elif kind == "source_snapshot":
        from klab.corpus.acquisition import verify_snapshot

        assert snapshot is not None
        verified = verify_snapshot(
            path,
            proof_store=proof_store,
            verification_mode=verification_mode,
            _domain_cold=True,
        )
        if (
            not _same_snapshot_metadata(snapshot.manifest, verified)
            or verified.get("schema_version") != artifact.version
        ):
            raise ValueError("snapshot manifest/version mismatch")
        _identity(artifact, verified["source_id"], verified["snapshot_sha256"])
    elif kind == "corpus_build":
        from klab.corpus.release import verify_build

        manifest = _require_directory(path, "build.json")
        if manifest.get("schema_version") != artifact.version:
            raise ValueError("build format version mismatch")
        _check_snapshot_paths(path, manifest)
        verified = verify_build(
            path, proof_store=proof_store, verification_mode=verification_mode
        )
        _identity(artifact, verified["build_id"], verified["build_id"])
    elif kind == "corpus_release":
        from klab.corpus.release import verify_release

        manifest = _require_directory(path, "manifest.json")
        if manifest.get("schema_version") != artifact.version:
            raise ValueError("release format version mismatch")
        _check_snapshot_paths(path, manifest)
        verified = verify_release(
            path, proof_store=proof_store, verification_mode=verification_mode
        )
        _identity(artifact, verified["release_id"], verified["release_id"])
    elif kind == "corpus_export":
        from klab.config.models import RunConfig
        from klab.corpus.export import verify_release_export

        manifest = _require_directory(path, "export.json")
        if manifest.get("schema_version") != artifact.version:
            raise ValueError("export format version mismatch")
        run = RunConfig.model_validate(
            yaml.safe_load((path / "run.yaml").read_text(encoding="utf-8"))
        )
        if run.dataset.corpus_export_path != path:
            raise ValueError(
                "export run configuration references another export directory"
            )
        if run.dataset.corpus_release_path is None:
            raise ValueError("export lacks a pinned release")
        _safe_path(str(run.dataset.corpus_release_path), path)
        verified = verify_release_export(
            run.dataset, proof_store=proof_store, verification_mode=verification_mode
        )
        _identity(artifact, path.name, path.name)
        if verified["export_sha256"] != sha256_file(path / "export.json"):
            raise ValueError("export sidecar changed")
    elif kind == "tokenizer":
        from klab.data.tokenizer import load_tokenizer, verify_tokenizer_artifact

        if not path.is_file() or path.name != "tokenizer.json":
            raise ValueError(
                "tokenizer requires tokenizer.json and its provenance manifest"
            )
        manifest = _json_file(
            _safe_path(str(path.with_name("tokenizer_manifest.json")), path)
        )
        if artifact.version != 1:
            raise ValueError("unsupported tokenizer artifact version")
        source, revision, vocab = (
            manifest.get("source"),
            manifest.get("revision"),
            manifest.get("vocab_size"),
        )
        if not isinstance(source, str) or type(vocab) is not int:
            raise ValueError("invalid tokenizer provenance")
        supplied_dataset = dataset
        dataset = None
        bakeoff = manifest.get("corpus_forge_bakeoff")
        if bakeoff is not None:
            if (
                source != "local_text"
                or not isinstance(bakeoff, dict)
                or not isinstance(bakeoff.get("release_id"), str)
            ):
                raise ValueError("invalid bakeoff tokenizer provenance")
            _safe_path(str(path.parent.parent.parent), path)
            report = _json_file(path.parent.parent.parent / "report.json")
            _safe_path(report["identity"]["release_path"], path)
        elif manifest.get("corpus_export") is not None:
            from klab.config.models import RunConfig

            export = path.parent.parent
            _safe_path(str(export), path)
            run = RunConfig.model_validate(
                yaml.safe_load((export / "run.yaml").read_text(encoding="utf-8"))
            )
            if run.tokenizer.path != path or run.dataset.corpus_export_path != export:
                raise ValueError("tokenizer is not bound to its corpus export")
            if run.dataset.corpus_release_path is None:
                raise ValueError("corpus tokenizer lacks a pinned release")
            _safe_path(str(run.dataset.corpus_release_path), path)
            dataset = run.dataset
        elif source == "snapshot":
            if supplied_dataset is None or supplied_dataset.source != source:
                raise ValueError(f"{source} tokenizer requires a pinned source dataset")
            dataset = supplied_dataset
        verify_tokenizer_artifact(
            path,
            source=source,
            revision=revision,
            vocab_size=vocab,
            dataset=dataset,
            proof_store=proof_store,
            verification_mode=verification_mode,
            _domain_cold=True,
        )
        tokenizer = load_tokenizer(path)
        if tokenizer.get_vocab_size() != vocab:
            raise ValueError("tokenizer vocabulary differs from manifest")
        _identity(
            artifact,
            path.parent.name,
            sha256_file(path),
        )
    elif kind == "prepared_data":
        _load_verified_prepared(
            artifact, path, proof_store=proof_store, verification_mode=verification_mode
        )
    elif kind == "stage_bundle":
        from klab.config.models import RunConfig
        from klab.staging import verify_stage_bundle

        inputs = _require_directory(path, "inputs.json")
        if artifact.version != 1:
            raise ValueError("unsupported stage-bundle version")
        config = RunConfig.model_validate(inputs["requested_config"])
        verified = verify_stage_bundle(
            path, config, proof_store=proof_store, verification_mode=verification_mode
        )
        _identity(artifact, verified.get("sha256"), verified.get("sha256"))
    elif kind == "checkpoint":
        from klab.training.checkpoints import FORMAT_VERSION, CheckpointManager

        raw = _require_directory(path, "manifest.json")
        if (
            path.name in {"latest.json", "best.json"}
            or artifact.version != FORMAT_VERSION
        ):
            raise ValueError("checkpoint must pin a supported immutable generation")
        if path.parent.name != "checkpoints":
            raise ValueError(
                "checkpoint must be a generation under a run's checkpoints directory"
            )
        if artifact.state not in {"full", "weights"}:
            raise ValueError("checkpoint state must be full or weights")
        expected_level = "full" if artifact.state == "full" else "weights_only"
        if raw.get("resume_level") != expected_level:
            raise ValueError(f"checkpoint does not have {expected_level} state")
        report = CheckpointManager(path.parent.parent).verify(
            path, require_training_state=artifact.state == "full"
        )
        if not report.valid:
            raise ValueError(f"checkpoint generation invalid: {report.errors}")
        if raw.get("format_version") != artifact.version:
            raise ValueError("checkpoint format version mismatch")
        _identity(artifact, path.name, raw.get("sha256"))
    else:
        raise ValueError(f"no immutable external verifier for {kind}")


def _load_verified_prepared(
    artifact: Artifact,
    path: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
) -> VerifiedPreparedData:
    from klab.data.packing import load_prepared_data

    manifest = _require_directory(path, "manifest.json")
    if artifact.version != 1:
        raise ValueError("unsupported prepared-data artifact version")
    data = load_prepared_data(
        path,
        byte_enabled=manifest.get("byte_addressing") is not None,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    _identity(
        artifact, manifest.get("settings_sha256"), manifest.get("manifest_sha256")
    )
    return data.receipt


_MEMO_SEAL = object()


class _VerifiedArtifact:
    __slots__ = (
        "__weakref__",
        "_seal",
        "cold_verified",
        "identity",
        "issuer_pid",
        "key",
    )

    def __init__(
        self,
        identity: dict[str, object],
        key: tuple[object, ...],
        *,
        _seal: object = None,
        cold_verified: bool = True,
    ) -> None:
        if _seal is not _MEMO_SEAL:
            raise TypeError("artifact evidence cannot be constructed from metadata")
        object.__setattr__(self, "identity", MappingProxyType(dict(identity)))
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "_seal", _MEMO_SEAL)
        object.__setattr__(self, "issuer_pid", os.getpid())
        object.__setattr__(self, "cold_verified", cold_verified)

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError("sealed artifact evidence is immutable")


_MINTED_ARTIFACTS: weakref.WeakSet[_VerifiedArtifact] = weakref.WeakSet()


def _retained_snapshot_parent(declaration: dict[str, Any]) -> Path | None:
    subset = declaration.get("acquisition", {}).get("retained_subset")
    if subset is None:
        return None
    from klab.corpus.project import RetainedSubset
    from klab.safe_io import symlinked

    reference = RetainedSubset.model_validate(subset)
    parent = reference.snapshot_path
    if (
        parent.name != reference.snapshot_sha256
        or ".." in parent.parts
        or symlinked(parent)
        or not parent.is_dir()
    ):
        raise ValueError(f"missing or unsafe retained parent snapshot: {parent}")
    return parent


def snapshot_dependencies(path: Path, manifest_name: str) -> tuple[Path, ...]:
    """Return snapshots and external payloads needed to authenticate the release."""
    manifest = _json_file(path / manifest_name)
    from klab.corpus.normalized_documents import overlay_dependencies
    from klab.corpus.normalized_spans import span_dependencies, span_partitions
    from klab.corpus.preparation_inputs import (
        corpus_work_root,
        local_dependencies,
        local_scope,
    )
    from klab.corpus.release_members import shared_members

    if local_scope(manifest) is not None:
        dependencies = local_dependencies(manifest, work_root=corpus_work_root(path))
        if manifest_name == "manifest.json":
            return (*dependencies, path.parent.parent / "builds" / manifest["build_id"])
        return dependencies
    _check_snapshot_paths(path, manifest)
    snapshots = [
        path.parent.parent / "snapshots" / item["source_id"] / item["sha256"]
        for item in manifest["snapshots"]
    ]
    files = manifest.get("files", {})
    shared = shared_members(path, files)
    for name, member in shared.items():
        if not member.is_file():
            raise ValueError(f"missing shared release payload: {name}")
        if member.stat().st_nlink != 1:
            raise ValueError(f"hard-linked shared release payload: {name}")
        snapshots.append(member)
    snapshots.extend(span_dependencies(span_partitions(path, files)))
    snapshots.extend(overlay_dependencies(path, files))
    identity = manifest.get("build_identity", manifest.get("identity", {}))
    sources = identity.get("sources", {})
    # Cold replay needs the retained parent as well as the derived bytes.
    # The build identity pins this declaration, so checking the dependency
    # requires no additional read of each source's row-level manifest.
    for item in manifest["snapshots"]:
        parent = _retained_snapshot_parent(sources.get(item["source_id"], {}))
        if parent is not None:
            snapshots.append(parent)
    return tuple(dict.fromkeys(snapshots))


def _dependent_paths(artifact: Artifact, path: Path) -> tuple[Path, ...]:
    """Track external files read by domain verifiers alongside the artifact tree."""
    if artifact.kind == "dataset_snapshot":
        # The manifest identity covers sibling split/exclusion/event payloads.
        # Include all of them in memo and persistent proof invalidation.
        return (path.parent,)
    if artifact.kind == "tokenizer":
        manifest = path.with_name("tokenizer_manifest.json")
        paths = [manifest]
        provenance = _json_file(manifest)
        release = None
        if provenance.get("corpus_forge_bakeoff") is not None:
            selection = path.parent.parent.parent
            paths.append(selection)
            release = Path(
                _json_file(selection / "report.json")["identity"]["release_path"]
            )
        elif provenance.get("corpus_export") is not None:
            export = path.parent.parent
            paths.append(export)
            run = yaml.safe_load((export / "run.yaml").read_text(encoding="utf-8"))
            release = Path(run["dataset"]["corpus_release_path"])
        if release is not None:
            paths.append(release)
            paths.extend(snapshot_dependencies(release, "manifest.json"))
        return tuple(paths)
    if artifact.kind in {"corpus_build", "corpus_release"}:
        return snapshot_dependencies(
            path, "build.json" if artifact.kind == "corpus_build" else "manifest.json"
        )
    if artifact.kind == "corpus_export":
        run = yaml.safe_load((path / "run.yaml").read_text(encoding="utf-8"))
        release = Path(run["dataset"]["corpus_release_path"])
        return (release, *snapshot_dependencies(release, "manifest.json"))
    return ()


@dataclass(frozen=True)
class _SourceSnapshot:
    manifest: dict[str, Any]
    sha256: str
    members: ArtifactFingerprint

    @classmethod
    def read(cls, path: Path) -> _SourceSnapshot:
        from klab.corpus.bounded_metadata import read_metadata_with_digest

        if not path.is_dir():
            raise ValueError(f"expected a snapshot directory: {path}")
        members = artifact_fingerprint(path)
        manifest, digest = read_metadata_with_digest(path / "manifest.json")
        if not isinstance(manifest, dict):
            raise TypeError(f"source snapshot manifest must be an object: {path}")
        return cls(manifest, digest, members)


def _manifest_binding(
    path: Path, dependencies: tuple[Path, ...], snapshot: _SourceSnapshot | None
) -> str:
    """Bind manifests and exact typed upstream identities, not an invented DAG."""
    manifests = []
    upstream = []
    for member in (path, *dependencies):
        if member.is_file():
            candidates = (
                [member.with_name("tokenizer_manifest.json")]
                if member.name == "tokenizer.json"
                else []
            )
        else:
            candidates = [
                member / name
                for name in ("manifest.json", "build.json", "export.json")
                if (member / name).is_file()
            ]
        for candidate in candidates:
            if snapshot is not None and candidate == path / "manifest.json":
                raw, digest = snapshot.manifest, snapshot.sha256
            else:
                raw, digest = _json_file(candidate), sha256_file(candidate)
            manifests.append((str(candidate.absolute()), digest))
            if "release_id" in raw:
                upstream.append(
                    {
                        "kind": "corpus_release",
                        "version": raw.get("schema_version"),
                        "identifier": raw["release_id"],
                        "sha256": raw["release_id"],
                    }
                )
            elif "snapshot_sha256" in raw:
                upstream.append(
                    {
                        "kind": "source_snapshot",
                        "version": raw.get("schema_version"),
                        "identifier": raw.get("source_id"),
                        "sha256": raw["snapshot_sha256"],
                    }
                )
            elif "build_id" in raw:
                upstream.append(
                    {
                        "kind": "corpus_build",
                        "version": raw.get("schema_version"),
                        "identifier": raw["build_id"],
                        "sha256": raw["build_id"],
                    }
                )
            elif "export_id" in raw:
                upstream.append(
                    {
                        "kind": "corpus_export",
                        "version": raw.get("schema_version"),
                        "identifier": raw["export_id"],
                        "sha256": raw["export_id"],
                    }
                )
    return canonical_json({"manifests": manifests, "upstream": upstream}).decode(
        "utf-8"
    )


def _artifact_key(
    artifact: Artifact,
    path: Path,
    dataset: DatasetConfig | None = None,
    snapshot: _SourceSnapshot | None = None,
) -> tuple[object, ...]:
    if snapshot is None:
        paths = _dependent_paths(artifact, path)
    else:
        parent = _retained_snapshot_parent(snapshot.manifest["declaration"])
        paths = (parent,) if parent is not None else ()
    dependencies = tuple(
        (
            str(dependency.absolute()),
            artifact_fingerprint(_safe_path(str(dependency), path)),
        )
        for dependency in paths
    )
    manifest_binding = _manifest_binding(path, paths, snapshot)
    if (
        artifact.kind == "tokenizer"
        and _json_file(path.with_name("tokenizer_manifest.json")).get("source")
        == "snapshot"
    ):
        source = "snapshot"
        if dataset is None or dataset.source != source:
            raise ValueError(f"{source} tokenizer requires a pinned source dataset")
        assert dataset.source_manifest_path is not None
        manifest = _json_file(_safe_path(str(dataset.source_manifest_path), path))
        members = (
            dataset.source_manifest_path,
            dataset.train_path,
            dataset.validation_path,
            dataset.source_manifest_path.parent / manifest["excluded"]["path"],
        )
        # The generic verifier authenticates the whole snapshot inventory,
        # including its event journal and any additional declared splits.
        members += (dataset.source_manifest_path.parent,)
        dependencies += tuple(
            (str(member), artifact_fingerprint(_safe_path(str(member), path)))
            for member in members
        )
        manifest_binding = canonical_json(
            {
                **json.loads(manifest_binding),
                "dataset_context": {
                    "source": dataset.source,
                    "revision": dataset.revision,
                    "license": dataset.license,
                    "source_manifest_sha256": sha256_file(dataset.source_manifest_path),
                },
            }
        ).decode("utf-8")
    return (
        path.resolve(strict=True),
        artifact.kind,
        artifact.version,
        artifact.identifier,
        artifact.sha256,
        artifact_fingerprint(path) if snapshot is None else snapshot.members,
        dependencies,
        artifact.state,
        manifest_binding,
    )


def verify_source_snapshot_artifact(
    path: Path,
    *,
    proof_store: ProofStore,
) -> dict[str, Any]:
    """Authenticate and return the same source manifest used to bind the proof."""
    resolved = _safe_path(str(path.absolute()), path / "manifest.json")
    snapshot = _SourceSnapshot.read(resolved)
    manifest = snapshot.manifest
    _verify_artifact(
        Artifact(
            kind="source_snapshot",
            version=manifest["schema_version"],
            producer="klab",
            identifier=manifest["source_id"],
            sha256=manifest["snapshot_sha256"],
            path=str(resolved),
        ),
        resolved / "manifest.json",
        proof_store=proof_store,
        verification_mode="verified_reuse",
        _snapshot=snapshot,
    )
    return manifest


def verify_artifact(
    artifact: Artifact,
    source: Path,
    *,
    dataset: DatasetConfig | None = None,
    memo: dict[tuple[object, ...], _VerifiedArtifact] | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
) -> dict[str, object]:
    """Verify one pinned external identity and return JSON-native identity/availability."""
    return _verify_artifact(
        artifact,
        source,
        dataset=dataset,
        memo=memo,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )


def _verify_artifact(
    artifact: Artifact,
    source: Path,
    *,
    dataset: DatasetConfig | None = None,
    memo: dict[tuple[object, ...], _VerifiedArtifact] | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    _snapshot: _SourceSnapshot | None = None,
) -> dict[str, object]:
    validate_mode(verification_mode)
    try:
        path = (
            Path(artifact.path)
            if _snapshot is not None
            else _safe_path(artifact.path, source)
        )
        if artifact.kind in {"corpus_build", "corpus_release", "corpus_export"}:
            # Builds, releases and exports are trusted through their own receipt,
            # which costs a stat walk; a second per-artifact receipt would only
            # re-hash their manifests.
            _verify_domain(
                artifact,
                path,
                proof_store=proof_store,
                verification_mode=verification_mode,
            )
            return {
                "kind": artifact.kind,
                "version": artifact.version,
                "identifier": artifact.identifier,
                "sha256": artifact.sha256,
                "path": str(path),
            }
        snapshot = (
            (_snapshot or _SourceSnapshot.read(path))
            if artifact.kind == "source_snapshot"
            else None
        )
        key = _artifact_key(artifact, path, dataset, snapshot)
        cached = memo.get(key) if memo is not None else None
        if (
            isinstance(cached, _VerifiedArtifact)
            and cached._seal is _MEMO_SEAL
            and cached.issuer_pid == os.getpid()
            and cached.key == key
            and cached in _MINTED_ARTIFACTS
            and (verification_mode != "cold" or cached.cold_verified)
        ):
            return dict(cached.identity)
        identity = {
            "kind": artifact.kind,
            "version": artifact.version,
            "identifier": artifact.identifier,
            "sha256": artifact.sha256,
            "path": str(path),
        }
        binding = artifact_binding(key, identity)
        hit = (
            verification_mode == "verified_reuse"
            and proof_store is not None
            and proof_store.lookup(binding)
        )
        if not hit:
            if snapshot is not None:
                _verify_domain(
                    artifact,
                    path,
                    proof_store=proof_store,
                    verification_mode=verification_mode,
                    snapshot=snapshot,
                )
            elif proof_store is None or verification_mode == "cold":
                if (
                    artifact.kind == "tokenizer"
                    and dataset is not None
                    and dataset.source == "snapshot"
                ):
                    _verify_domain(artifact, path, dataset=dataset)
                else:
                    _verify_domain(artifact, path)
            else:
                _verify_domain(
                    artifact,
                    path,
                    dataset=dataset,
                    proof_store=proof_store,
                    verification_mode=verification_mode,
                )
        if snapshot is None:
            unchanged = _artifact_key(artifact, path, dataset) == key
        else:
            # Retain the second byte check even on filesystems with coarse
            # timestamps. The first pass already parsed the bound metadata.
            unchanged = (
                all(
                    sha256_file(Path(name)) == digest
                    for name, digest in json.loads(key[8])["manifests"]
                )
                and artifact_fingerprint(path) == key[5]
                and all(
                    artifact_fingerprint(Path(name)) == stamp for name, stamp in key[6]
                )
            )
        if not unchanged:
            raise ValueError(f"artifact changed during verification: {path}")
    except (
        OSError,
        ValueError,
        TypeError,
        KeyError,
        json.JSONDecodeError,
        yaml.YAMLError,
    ) as error:
        raise ValueError(
            f"invalid {artifact.kind} artifact at {artifact.path}: {error}"
        ) from error
    verified = {
        "kind": artifact.kind,
        "version": artifact.version,
        "identifier": artifact.identifier,
        "sha256": artifact.sha256,
        "path": str(path),
    }
    evidence = _VerifiedArtifact(verified, key, _seal=_MEMO_SEAL, cold_verified=not hit)
    _MINTED_ARTIFACTS.add(evidence)
    if not hit and verification_mode == "verified_reuse" and proof_store is not None:
        proof_store.record(binding, evidence)
    if memo is not None:
        memo[key] = evidence
    return dict(verified)
