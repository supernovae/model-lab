"""Immutable, engine-neutral dispatch bundles for independent workers."""

from __future__ import annotations

import fcntl
import hashlib
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

from klab.canonical import canonical_digest, canonical_json
from klab.config.models import RunConfig
from klab.corpus.mixture_schedule import PORTABLE_SEGMENTS
from klab.data.packing import (
    PreparedData,
    _publish_prepared_directory,
    load_prepared_data,
)
from klab.data.tokenizer import load_tokenizer
from klab.data.verification import (
    VerifiedFile,
    _receipt_from_proofs,
    _relocate_proofs,
    required_prepared_members,
    verify_file,
)
from klab.owned_copy import owned_copy
from klab.staging import (
    materialize_prepared_inputs,
    scoped_source_sha256,
    stage_mixture_dependencies,
    verify_prepared_inputs,
    verify_stage_bundle,
)
from klab.training.checkpoints import (
    CheckpointManager,
    _fsync_directory,
    _safe_member,
    strict_json,
)
from klab.training.manifest import (
    ArtifactIdentity,
    config_sha256,
    read_manifest,
    sha256_file,
    source_identity,
)
from klab.verification_proofs import (
    ProofStore,
    file_binding,
    validate_mode,
)

_CACHE = ".dispatch-cache"


def _models() -> Any:
    from klab.workers import models

    return models


def _atomic_copy(source: Path, destination: Path) -> VerifiedFile:
    destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    return owned_copy(source, destination).proof


def _copy_tree(source: Path, destination: Path) -> None:
    if source.is_symlink():
        raise ValueError(f"symlinked dispatch source: {source}")
    if source.is_file():
        _atomic_copy(source, destination)
        return
    if not source.is_dir():
        raise ValueError(f"missing dispatch source: {source}")
    destination.mkdir(parents=True, mode=0o700)
    for child in sorted(source.rglob("*")):
        target = destination / child.relative_to(source)
        if child.is_symlink():
            raise ValueError(f"symlinked dispatch source: {child}")
        if child.is_dir():
            target.mkdir(mode=0o700)
        elif child.is_file():
            _atomic_copy(child, target)
        else:
            raise ValueError(f"unsupported dispatch source member: {child}")


def _inventory(
    root: Path, *, seals: Mapping[str, VerifiedFile] | None = None
) -> list[ArtifactIdentity]:
    from klab.data.verification import _fingerprint, _owned_file

    result: list[ArtifactIdentity] = []
    for member in sorted(root.rglob("*")):
        if member.is_symlink():
            raise ValueError(f"symlinked bundle member: {member}")
        if member.is_file():
            name = member.relative_to(root).as_posix()
            seal = seals.get(name) if seals is not None else None
            if seal is not None and (
                not _owned_file(seal)
                or seal.path != member.resolve(strict=True)
                or seal.fingerprint != _fingerprint(member)
            ):
                raise ValueError(f"dispatch inventory member changed: {name}")
            result.append(
                ArtifactIdentity(
                    name,
                    seal.sha256 if seal is not None else sha256_file(member),
                    seal.size_bytes if seal is not None else member.stat().st_size,
                )
            )
    return result


def _require_safe(
    root: Path,
    identity: ArtifactIdentity,
    *,
    seal: VerifiedFile | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: Literal["cold", "verified_reuse"] = "cold",
) -> VerifiedFile:
    path = _safe_member(root, identity.relative_path)
    if path is None or not path.is_file() or path.stat().st_size != identity.size_bytes:
        raise ValueError(f"missing or unsafe bundle asset: {identity.relative_path}")
    memo = {(seal.path, seal.fingerprint): seal} if seal is not None else None
    return verify_file(
        path,
        expected_sha256=identity.sha256,
        memo=memo,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )


def _destination(root: Path, name: str) -> Path:
    relative = Path(name)
    if (
        not name
        or any(ord(character) < 32 for character in name)
        or relative.is_absolute()
        or ".." in relative.parts
    ):
        raise ValueError("unsafe dispatch member path")
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.parent.resolve().is_relative_to(root.resolve()):
        raise ValueError("unsafe dispatch member destination")
    return path


def _manifest_payload(manifest: Any) -> bytes:
    return canonical_json(manifest.model_dump(mode="json"))


def _write_bundle_manifest(path: Path, manifest: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        os.chmod(path, 0o600)
        handle.write(_manifest_payload(manifest))
        handle.write(b"\n")
        handle.flush()
        os.fsync(handle.fileno())


def _read_bundle_manifest(path: Path) -> Any:
    import json

    from klab.canonical import reject_duplicate_keys
    from klab.training.manifest import _reject_nonfinite

    try:
        raw = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
            parse_constant=_reject_nonfinite,
        )
    except (OSError, ValueError) as error:
        raise ValueError(f"invalid dispatch bundle manifest: {error}") from error
    return _models().BundleManifest.model_validate(raw)


def _selected_run(selected: Path) -> tuple[Path, Path]:
    selected = selected.resolve(strict=True)
    if selected.name in {"latest.json", "best.json"}:
        pointer = strict_json(selected)
        relative = pointer.get("relative_path")
        if not isinstance(relative, str):
            raise ValueError("invalid checkpoint pointer")
        selected = _safe_member(selected.parent, relative)
        if selected is None:
            raise ValueError("unsafe checkpoint pointer")
    if not selected.is_dir() or selected.parent.name != "checkpoints":
        raise ValueError("continuation must select a finalized checkpoint generation")
    return selected.parent.parent, selected


def _versions() -> dict[str, object]:
    return _models().current_required_versions()


def _drift_authorized(continuation: Any) -> bool:
    return continuation.kind == "RESUMED" and continuation.allow_runtime_drift


def _verify_parent_closure(
    config: RunConfig, selected: Path, *, resume: bool, budget_extension: bool = False
) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, VerifiedFile]]:
    """Verify a selected generation and every parent-declared local input."""
    run, generation = _selected_run(selected)
    parent = read_manifest(run / "manifest.json")
    parent_digest = canonical_digest(parent)
    # Reconstitute the already-verified sealed representation for the bundle.
    parent["sha256"] = parent_digest
    manager = CheckpointManager(run)
    report = manager.verify(
        selected,
        expected_manifest=parent_digest,
        require_training_state=resume,
        expected_config=(
            RunConfig.model_validate(parent["effective_config"])
            if budget_extension
            else config
        ),
    )
    if not report.valid:
        raise ValueError(f"selected continuation is invalid: {report.errors}")
    generation_manifest = strict_json(generation / "manifest.json")
    generation_digest = generation_manifest.get("sha256")
    if not isinstance(generation_digest, str):
        raise TypeError("selected generation has no embedded digest")
    artifacts = parent.get("artifacts")
    if not isinstance(artifacts, list):
        raise TypeError("parent manifest artifact inventory is invalid")
    identities = [ArtifactIdentity(**item) for item in artifacts]
    by_name = {item.relative_path: item for item in identities}
    if len(by_name) != len(identities):
        raise ValueError("parent manifest has duplicate artifact entries")
    seals = {item.relative_path: _require_safe(run, item) for item in identities}
    required = {"tokenizer.json"}
    if resume:
        if "data/manifest.json" not in seals:
            raise ValueError("selected continuation lacks bound run-owned artifacts")
        prepared = strict_json(run / "data/manifest.json")
        required.update(
            {
                "data/manifest.json",
                *(f"data/{name}" for name in required_prepared_members(prepared)),
            }
        )
    if not required <= by_name.keys():
        raise ValueError("selected continuation lacks bound run-owned artifacts")
    parent_config = RunConfig.model_validate(parent["effective_config"])
    if parent_config.model.vocab_size != config.model.vocab_size:
        raise ValueError("continuation tokenizer/model vocabulary differs")
    return run, parent, generation_manifest, seals


def _continuation_assets(
    destination: Path, selected: Path, *, resume: bool, reference_resume: bool
) -> None:
    run, generation = _selected_run(selected)
    manifest = read_manifest(run / "manifest.json")
    _copy_tree(
        run / "manifest.json", destination / "continuation" / "parent_manifest.json"
    )
    for name in ("resolved_config.yaml", "tokenizer.json", "tokenizer_manifest.json"):
        candidate = run / name
        if candidate.is_file():
            _copy_tree(candidate, destination / "continuation" / name)
    _copy_tree(
        generation, destination / "continuation" / "checkpoints" / generation.name
    )
    artifacts = {item["relative_path"] for item in manifest.get("artifacts", [])}
    for name in sorted(artifacts):
        if reference_resume and name.startswith(("data/", f"{PORTABLE_SEGMENTS}/")):
            continue  # The sealed dispatch assets already carry these bytes.
        if resume or name == "tokenizer.json":
            source = _safe_member(run, name)
            if source is None:
                raise ValueError(f"unsafe continuation artifact: {name}")
            _copy_tree(source, destination / "continuation" / "run_assets" / name)


def verify_portable_corpus_binding(
    config: RunConfig,
    assets: Path,
    *,
    proofs: Mapping[str, VerifiedFile] | None = None,
) -> dict[str, object]:
    """Authenticate relocated corpus/tokenizer evidence without source locations."""
    memo = {(proof.path, proof.fingerprint): proof for proof in (proofs or {}).values()}

    def matches(name: str, expected: object) -> bool:
        if not isinstance(expected, str):
            return False
        try:
            verify_file(
                assets / name,
                expected_sha256=expected,
                memo=memo,
                verification_mode="verified_reuse",
            )
        except ValueError:
            return False
        return True

    evidence = strict_json(assets / "corpus" / "binding.json")
    manifest = strict_json(assets / "tokenizer_manifest.json")
    bakeoff = (
        isinstance(evidence, dict)
        and evidence.get("format") == "klab-portable-corpus-binding-v2"
    )
    origin_key = "tokenizer_bakeoff" if bakeoff else "tokenizer_export"
    if (
        not isinstance(evidence, dict)
        or set(evidence)
        != {
            "format",
            "dataset_sha256",
            "tokenizer_sha256",
            "tokenizer_manifest_sha256",
            "corpus_export",
            origin_key,
            "files",
        }
        or evidence["format"] != f"klab-portable-corpus-binding-v{2 if bakeoff else 1}"
    ):
        raise ValueError("invalid portable corpus binding")
    if evidence["dataset_sha256"] != config_sha256(
        config.dataset.model_dump(mode="json")
    ):
        raise ValueError("portable corpus dataset differs from requested configuration")
    if (
        not matches("tokenizer.json", evidence["tokenizer_sha256"])
        or not matches("tokenizer_manifest.json", evidence["tokenizer_manifest_sha256"])
        or manifest.get("sha256") != evidence["tokenizer_sha256"]
        or manifest.get("vocab_size") != config.model.vocab_size
        or (
            not bakeoff
            and (
                manifest.get("corpus_export") != evidence["tokenizer_export"]
                or manifest.get("training_contract", {}).get("corpus_export")
                != evidence["tokenizer_export"]
            )
        )
        or (
            bakeoff
            and (
                manifest.get("corpus_forge_bakeoff") != evidence["tokenizer_bakeoff"]
                or manifest.get("source") != "local_text"
                or manifest.get("corpus_export") is not None
                or manifest.get("training_contract", {}).get("corpus_export")
                is not None
            )
        )
    ):
        raise ValueError("portable tokenizer corpus identity mismatch")
    expected = {
        "manifest.json",
        "report.json",
        "license-report.json",
        "audit.json",
        "export.json",
    }
    if bakeoff:
        expected.add("tokenizer-selection.json")
    files = evidence["files"]
    if not isinstance(files, dict) or set(files) != expected:
        raise ValueError("portable corpus evidence inventory is incomplete")
    for name, digest in files.items():
        if not matches(f"corpus/{name}", digest):
            raise ValueError(f"portable corpus evidence changed: {name}")
    export = strict_json(assets / "corpus" / "export.json")
    release = strict_json(assets / "corpus" / "manifest.json")
    binding = evidence["corpus_export"]
    view = "lm" if config.dataset.source == "local_text" else "chat"
    splits = export.get("splits")
    release_files = release.get("files")
    if (
        not isinstance(splits, dict)
        or not isinstance(release_files, dict)
        or not isinstance(binding, dict)
        or release.get("release_id")
        != hashlib.sha256(
            canonical_json(
                {key: value for key, value in release.items() if key != "release_id"}
            )
        ).hexdigest()
        or export.get("release_id") != release.get("release_id")
        or export.get("release_id") != config.dataset.revision
        or export.get("view") != view
        or export.get("vocab_size") != config.model.vocab_size
        or export.get("release_manifest_sha256") != files["manifest.json"]
        or export.get("report_sha256") != files["report.json"]
        or export.get("license_report_sha256") != files["license-report.json"]
        or any(
            not isinstance(release_files.get(name), dict)
            or release_files[name].get("sha256") != files[name]
            for name in ("report.json", "license-report.json", "audit.json")
        )
        or any(
            not isinstance(splits.get(split), dict)
            or splits[split].get("path") != f"{view}/{split}.jsonl"
            or splits[split].get("sha256") != binding.get(f"{split}_sha256")
            for split in ("train", "validation")
        )
    ):
        raise ValueError("portable corpus release/export inner identity mismatch")
    tokenizer_binding = evidence[origin_key]
    if bakeoff:
        from klab.corpus.tokenizer_bakeoff import (
            VOCABS,
            Declaration,
            choose_candidate,
        )

        selection = strict_json(assets / "corpus" / "tokenizer-selection.json")
        declaration = Declaration.model_validate(selection["identity"]["declaration"])
        candidates = selection["candidates"]
        chosen = choose_candidate(candidates, declaration.near_best_ratio)
        candidate = next(item for item in candidates if item["vocab_size"] == chosen)
        if (
            not isinstance(tokenizer_binding, dict)
            or selection["release_binding"] != tokenizer_binding
            or selection["identity"]["release_id"] != config.dataset.revision
            or tokenizer_binding.get("release_id") != config.dataset.revision
            or tokenizer_binding.get("release_manifest_sha256")
            != files["manifest.json"]
            or tokenizer_binding.get("lm_train_sha256") != binding["train_sha256"]
            or tokenizer_binding.get("lm_validation_sha256")
            != binding["validation_sha256"]
            or tokenizer_binding.get("fit_sample_sha256") != manifest.get("revision")
            or tokenizer_binding.get("sample_receipt_sha256")
            != canonical_digest(selection["sample_receipt"])
            or tokenizer_binding.get("declaration_sha256")
            != selection["identity"]["declaration_sha256"]
            or [item["vocab_size"] for item in candidates] != list(VOCABS)
            or chosen != config.model.vocab_size
            or selection["selected_vocab_size"] != chosen
            or selection["selected_tokenizer"] != candidate["tokenizer_path"]
            or candidate["tokenizer_sha256"] != evidence["tokenizer_sha256"]
            or candidate["manifest_sha256"] != evidence["tokenizer_manifest_sha256"]
            or candidate["manifest"] != manifest
        ):
            raise ValueError("portable selected-tokenizer origin mismatch")
    elif (
        not isinstance(tokenizer_binding, dict)
        or tokenizer_binding.get("release_id") != manifest.get("revision")
        or tokenizer_binding.get("vocab_size") != config.model.vocab_size
    ):
        raise ValueError("portable tokenizer origin export identity mismatch")
    if (
        not isinstance(binding, dict)
        or binding.get("export_sha256") != files["export.json"]
        or binding.get("release_id") != config.dataset.revision
        or binding.get("report_sha256") != files["report.json"]
        or binding.get("license_report_sha256") != files["license-report.json"]
        or binding.get("vocab_size") != config.model.vocab_size
    ):
        raise ValueError("portable corpus export evidence mismatch")
    return evidence


def copy_portable_corpus(
    config: RunConfig,
    assets: Path,
    *,
    proofs: Mapping[str, VerifiedFile] | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: Literal["cold", "verified_reuse"] = "cold",
) -> dict[str, VerifiedFile]:
    """Copy authenticated control evidence and carry the new owned file seals."""
    from klab.corpus.export import authenticate_release_export
    from klab.experiments.artifacts import Artifact, verify_artifact

    authenticated = authenticate_release_export(
        config.dataset, proof_store=proof_store, verification_mode=verification_mode
    )
    binding = authenticated.binding
    tokenizer = config.tokenizer.path
    tokenizer_sha = sha256_file(tokenizer)
    verify_artifact(
        Artifact(
            kind="tokenizer",
            version=1,
            producer="klab",
            identifier=tokenizer.parent.name,
            sha256=tokenizer_sha,
            path=str(tokenizer),
        ),
        tokenizer.parent.parent / "run.yaml",
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    manifest = strict_json(tokenizer.with_name("tokenizer_manifest.json"))
    if (
        manifest.get("vocab_size") != config.model.vocab_size
        or load_tokenizer(tokenizer).get_vocab_size() != config.model.vocab_size
    ):
        raise ValueError("selected tokenizer vocabulary differs from model")
    corpus = assets / "corpus"
    corpus.mkdir()
    copied = {}
    with authenticated.release_members() as release:
        for name in ("report.json", "license-report.json", "audit.json"):
            copied[name] = owned_copy(
                release.member(name),
                corpus / name,
                expected_sha256=release.manifest["files"][name]["sha256"],
            ).proof
        copied["manifest.json"] = owned_copy(
            release.root / "manifest.json",
            corpus / "manifest.json",
            expected_sha256=strict_json(authenticated.sidecar)[
                "release_manifest_sha256"
            ],
        ).proof
        copied["export.json"] = owned_copy(
            authenticated.sidecar,
            corpus / "export.json",
            expected_sha256=binding["export_sha256"],
        ).proof
    bakeoff = manifest.get("corpus_forge_bakeoff")
    if bakeoff is not None:
        copied["tokenizer-selection.json"] = owned_copy(
            tokenizer.parent.parent.parent / "report.json",
            corpus / "tokenizer-selection.json",
        ).proof
    evidence = {
        "format": f"klab-portable-corpus-binding-v{2 if bakeoff is not None else 1}",
        "dataset_sha256": config_sha256(config.dataset.model_dump(mode="json")),
        "tokenizer_sha256": tokenizer_sha,
        "tokenizer_manifest_sha256": sha256_file(
            tokenizer.with_name("tokenizer_manifest.json")
        ),
        "corpus_export": binding,
        "tokenizer_bakeoff" if bakeoff is not None else "tokenizer_export": (
            bakeoff if bakeoff is not None else manifest["corpus_export"]
        ),
        "files": {name: proof.sha256 for name, proof in copied.items()},
    }
    (corpus / "binding.json").write_bytes(canonical_json(evidence) + b"\n")
    seals = {f"corpus/{name}": proof for name, proof in copied.items()}
    verify_portable_corpus_binding(config, assets, proofs={**(proofs or {}), **seals})
    return seals


def prepare_dispatch_bundle(
    config: RunConfig,
    output: Path,
    *,
    stage_bundle: Path | None = None,
    promote: Path | None = None,
    resume: Path | None = None,
    extend_budget: Path | None = None,
    allow_runtime_drift: bool = False,
    include_referenced_token_segments: bool = False,
    project_referenced_token_segments: bool = False,
    proof_store: ProofStore | None = None,
    verification_mode: Literal["cold", "verified_reuse"] = "cold",
) -> Any:
    """Freeze offline inputs and verified parent state without probing a device."""
    references = config.training.mixture_prepared_storage == "references"
    if include_referenced_token_segments and project_referenced_token_segments:
        raise ValueError("choose whole or selected token segments for dispatch")
    portable_mixture = (
        (
            "selected"
            if project_referenced_token_segments
            else "whole"
            if include_referenced_token_segments
            else None
        )
        if references
        else None
    )
    if references and portable_mixture is None:
        raise ValueError(
            "offline reference training requires --project-referenced-token-segments or "
            "--include-referenced-token-segments; whole sealed segments can include tokens outside the mixture"
        )
    if config.training.mixture_loader == "references" and not references:
        raise ValueError(
            "offline reference loading requires training.mixture_prepared_storage=references"
        )
    if sum(path is not None for path in (promote, resume, extend_budget)) > 1:
        raise ValueError(
            "promotion, full resume and budget extension are mutually exclusive"
        )
    if allow_runtime_drift and resume is None:
        raise ValueError("runtime drift requires an explicit full resume")
    selected = resume or extend_budget or promote
    full_resume = resume is not None or extend_budget is not None
    parent_details = (
        _verify_parent_closure(
            config,
            selected,
            resume=full_resume,
            budget_extension=extend_budget is not None,
        )
        if selected is not None
        else None
    )
    evidence = None
    stage_seals: dict[str, VerifiedFile] = {}
    if stage_bundle is not None:
        verified_stage = verify_stage_bundle(
            stage_bundle,
            config,
            allow_runtime_drift=allow_runtime_drift,
            proof_store=proof_store,
            verification_mode=verification_mode,
            _proofs=stage_seals,
        )
        evidence = {"stage_bundle_sha256": verified_stage["sha256"]}
    output = output.resolve()
    if output.exists():
        raise FileExistsError(f"dispatch bundle exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{output.name}.", dir=output.parent
    ) as temp:
        work = Path(temp)
        prepared_seals: dict[str, VerifiedFile] = {}
        if parent_details is not None and full_resume and stage_bundle is None:
            _, _, _, parent_seals = parent_details
            for name, seal in parent_seals.items():
                target = _destination(work, f"assets/{name}")
                prepared_seals[f"assets/{name}"] = owned_copy(
                    seal.path, target, proof=seal
                ).proof
            assets = work / "assets"
            if portable_mixture is not None:
                from klab.corpus.mixture_projection import PROJECTION_MANIFEST

                store = assets / PORTABLE_SEGMENTS
                if store.exists() and (store / PROJECTION_MANIFEST).is_file() != (
                    portable_mixture == "selected"
                ):
                    raise ValueError(
                        "resume requires the parent's portable token segment mode"
                    )
                if not store.exists():
                    data = _load_bundle_data(
                        assets,
                        config,
                        prepared_seals,
                        proof_store=proof_store,
                        verification_mode=verification_mode,
                    )
                    prepared_seals.update(
                        (f"assets/{name}", proof)
                        for name, proof in stage_mixture_dependencies(
                            data, assets, portable_mixture
                        ).items()
                    )
        else:
            prepared_config = config
            if parent_details is not None:
                run = parent_details[0]
                parent_tokenizer = run / "tokenizer.json"
                if (
                    not config.tokenizer.path.is_file()
                    or config.tokenizer.path.is_symlink()
                    or sha256_file(config.tokenizer.path)
                    != sha256_file(parent_tokenizer)
                ):
                    raise ValueError("promotion requires matching tokenizer identity")
                if config.dataset.corpus_release_path is None:
                    prepared_config = config.model_copy(
                        update={
                            "tokenizer": config.tokenizer.model_copy(
                                update={"path": parent_tokenizer}
                            )
                        }
                    )
                # Forge preparation also seals the tokenizer's original export
                # provenance. Keep that verified source context; the copied bytes
                # are checked against the parent again below.
            prepared = work / "prepared"
            materialize_prepared_inputs(
                prepared_config,
                prepared,
                prepared_inputs=stage_bundle,
                proof_store=proof_store,
                verification_mode=verification_mode,
                _proofs=prepared_seals,
                _prepared_seals=stage_seals,
                _publish_receipts=False,
                portable_mixture=portable_mixture,
            )
            _publish_prepared_directory(prepared / "assets", work / "assets")
            prepared_seals = {
                f"assets/{name}": seal
                for name, seal in _relocate_proofs(
                    work / "assets", prepared_seals
                ).items()
            }
        if config.dataset.corpus_release_path is not None:
            assets = work / "assets"
            if (assets / "corpus" / "binding.json").is_file():
                verify_portable_corpus_binding(config, assets, proofs=prepared_seals)
            elif (
                parent_details is not None
                and (parent_details[0] / "corpus" / "binding.json").is_file()
                and strict_json(parent_details[0] / "corpus" / "binding.json").get(
                    "dataset_sha256"
                )
                == config_sha256(config.dataset.model_dump(mode="json"))
            ):
                if (assets / "corpus").exists():
                    raise ValueError("parent corpus evidence lacks a portable binding")
                _copy_tree(parent_details[0] / "corpus", assets / "corpus")
                verify_portable_corpus_binding(config, assets)
            else:
                if (assets / "corpus").exists():
                    raise ValueError("parent corpus evidence lacks a portable binding")
                copied_corpus = copy_portable_corpus(
                    config,
                    assets,
                    proof_store=proof_store,
                    verification_mode=verification_mode,
                )
                prepared_seals.update(
                    {f"assets/{name}": proof for name, proof in copied_corpus.items()}
                )
        if parent_details is not None:
            run, parent, generation_manifest, _ = parent_details
            continuation = _models().ContinuationSpec.model_validate(
                {
                    "kind": "RESUMED" if full_resume else "PROMOTED",
                    "parent_run_id": parent["run_id"],
                    "checkpoint_sha256": generation_manifest["sha256"],
                    "artifact_identity": {
                        "relative_path": "continuation/parent_manifest.json",
                        "sha256": parent["sha256"],
                        "size_bytes": (run / "manifest.json").stat().st_size,
                    },
                    "allow_runtime_drift": allow_runtime_drift,
                    "budget_extension": extend_budget is not None,
                }
            )
            assert selected is not None
            _continuation_assets(
                work,
                selected,
                resume=full_resume,
                reference_resume=full_resume and references,
            )
        else:
            continuation = _models().ContinuationSpec(kind="FRESH")
        manifest = _models().BundleManifest.model_validate(
            {
                "schema_version": 1,
                "config": config.model_dump(mode="json"),
                "config_sha256": config_sha256(config.model_dump(mode="json")),
                "required_versions": _versions(),
                "source_identity_sha256": source_identity()["sha256"],
                "continuation": continuation.model_dump(mode="json"),
                "files": [
                    item.__dict__ for item in _inventory(work, seals=prepared_seals)
                ],
                "stage_evidence": evidence,
            }
        )
        _write_bundle_manifest(work / "bundle.json", manifest)
        verify_dispatch_bundle(
            work,
            _seals=prepared_seals,
            proof_store=proof_store,
            verification_mode=verification_mode,
        )
        _publish_prepared_directory(work, output)
        _fsync_directory(output.parent)
    return manifest


def _verify_embedded_continuation(root: Path, manifest: Any, config: RunConfig) -> None:
    continuation = manifest.continuation
    if continuation.kind == "FRESH":
        if any(
            item.relative_path.startswith("continuation/") for item in manifest.files
        ):
            raise ValueError("fresh bundle contains continuation assets")
        return
    identity = continuation.artifact_identity
    if (
        identity is None
        or identity.relative_path != "continuation/parent_manifest.json"
    ):
        raise ValueError("continuation parent manifest identity is invalid")
    parent_path = root / identity.relative_path
    parent = read_manifest(parent_path)
    parent_digest = canonical_digest(parent)
    if (
        parent_digest != identity.sha256
        or parent_path.stat().st_size != identity.size_bytes
    ):
        raise ValueError("embedded parent manifest identity mismatch")
    if parent.get("run_id") != continuation.parent_run_id:
        raise ValueError("embedded parent run ID mismatch")
    generations = [
        path
        for path in (root / "continuation" / "checkpoints").glob("step_*_gen_*")
        if path.is_dir() and not path.is_symlink()
    ]
    if len(generations) != 1:
        raise ValueError("embedded continuation must contain exactly one generation")
    generation = generations[0]
    report = CheckpointManager(root).verify(
        generation,
        expected_manifest=parent_digest,
        require_training_state=continuation.kind == "RESUMED",
        expected_config=(
            RunConfig.model_validate(parent["effective_config"])
            if continuation.budget_extension
            else config
        ),
    )
    if not report.valid:
        raise ValueError(f"embedded continuation verification failed: {report.errors}")
    raw = strict_json(generation / "manifest.json")
    if raw.get("sha256") != continuation.checkpoint_sha256:
        raise ValueError("embedded continuation digest mismatch")
    parent_assets = {
        item["relative_path"]: item
        for item in parent.get("artifacts", [])
        if isinstance(item, dict)
    }
    bundle_assets = {item.relative_path: item for item in manifest.files}
    required = {"tokenizer.json"}
    if continuation.kind == "RESUMED":
        prepared = strict_json(root / "assets/data/manifest.json")
        required.update(
            {
                "data/manifest.json",
                *(f"data/{name}" for name in required_prepared_members(prepared)),
            }
        )
        if config.training.mixture_prepared_storage == "references":
            required.update(
                name
                for name in parent_assets
                if name.startswith(("data/", f"{PORTABLE_SEGMENTS}/"))
            )
    for name in required:
        staged = bundle_assets.get(f"assets/{name}")
        parent_item = parent_assets.get(name)
        if (
            staged is None
            or parent_item is None
            or (staged.sha256, staged.size_bytes)
            != (parent_item.get("sha256"), parent_item.get("size_bytes"))
        ):
            raise ValueError(f"embedded continuation {name} differs from bundle")


def verify_dispatch_bundle(
    root: Path,
    *,
    _seals: Mapping[str, VerifiedFile] | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: Literal["cold", "verified_reuse"] = "cold",
) -> Any:
    root = root.resolve(strict=True)
    manifest = _read_bundle_manifest(root / "bundle.json")
    _models().validate_required_versions(manifest.required_versions)
    config = RunConfig.model_validate(manifest.config)
    if manifest.config_sha256 != config_sha256(config.model_dump(mode="json")):
        raise ValueError("dispatch bundle config hash mismatch")
    if manifest.source_identity_sha256 != source_identity()[
        "sha256"
    ] and not _drift_authorized(manifest.continuation):
        raise ValueError("dispatch bundle source identity differs")
    cache_assets = (
        root.parent.parent / "assets"
        if not (root / "assets").is_dir() and root.parent.name == "bundles"
        else None
    )
    names: set[str] = set()
    seals: dict[str, VerifiedFile] = {}
    for value in manifest.files:
        identity = ArtifactIdentity(
            **(value.model_dump() if hasattr(value, "model_dump") else value)
        )
        if identity.relative_path in names:
            raise ValueError("duplicate dispatch bundle asset")
        names.add(identity.relative_path)
        if cache_assets is None:
            seals[identity.relative_path] = _require_safe(
                root,
                identity,
                seal=(_seals or {}).get(identity.relative_path),
                proof_store=proof_store,
                verification_mode=verification_mode,
            )
        else:
            _require_safe(
                cache_assets,
                ArtifactIdentity(identity.sha256, identity.sha256, identity.size_bytes),
            )
    if not {"assets/tokenizer.json", "assets/data/manifest.json"} <= names:
        raise ValueError("dispatch bundle lacks required offline assets")
    if cache_assets is None:
        if config.training.mixture_prepared_storage == "references":
            segment_assets = root / "assets" / PORTABLE_SEGMENTS
            actual = {
                path.relative_to(root).as_posix()
                for path in segment_assets.rglob("*")
                if path.is_file() or path.is_symlink()
            }
            advertised = {
                name
                for name in names
                if name.startswith(f"assets/{PORTABLE_SEGMENTS}/")
            }
            if actual != advertised:
                raise ValueError(
                    "dispatch portable token segment inventory differs from bundle"
                )
        _verify_bundle_inputs(
            root,
            config,
            seals=seals,
            proof_store=proof_store,
            verification_mode=verification_mode,
        )
        _verify_embedded_continuation(root, manifest, config)
    return manifest


def _verify_bundle_inputs(
    bundle_root: Path,
    config: RunConfig,
    *,
    seals: Mapping[str, VerifiedFile],
    proof_store: ProofStore | None,
    verification_mode: Literal["cold", "verified_reuse"],
) -> None:
    """Verify offline inputs, reusing only owned destination seals in this operation."""
    assets = bundle_root / "assets"
    data = _load_bundle_data(
        assets,
        config,
        seals,
        require_portable_segments=config.training.mixture_prepared_storage
        == "references",
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    tokenizer = load_tokenizer(assets / "tokenizer.json")
    if tokenizer.get_vocab_size() != config.model.vocab_size:
        raise ValueError("bundle tokenizer vocabulary does not match model")
    if config.dataset.corpus_release_path is not None:
        verify_portable_corpus_binding(config, assets)
    if (data.train is None) != (
        config.training.mixture_prepared_storage == "references"
    ):
        raise ValueError("offline prepared storage differs from the configuration")
    if config.training.mixture_loader == "references" and data.train is not None:
        raise ValueError(
            "offline reference loading requires reference-only prepared data"
        )
    if not data.train_tokens or not len(data.validation):
        raise ValueError("bundle prepared data is empty")


def _load_bundle_data(
    assets: Path,
    config: RunConfig,
    seals: Mapping[str, VerifiedFile],
    *,
    require_portable_segments: bool = False,
    proof_store: ProofStore | None = None,
    verification_mode: Literal["cold", "verified_reuse"] = "cold",
) -> PreparedData:
    prepared = assets / "data"
    metadata = strict_json(prepared / "manifest.json")
    names = required_prepared_members(metadata)
    if not {f"assets/data/{name}" for name in names} <= seals.keys():
        raise ValueError("dispatch bundle lacks verified prepared data members")
    receipt = _receipt_from_proofs(
        prepared, metadata, {name: seals[f"assets/data/{name}"] for name in names}
    )
    return load_prepared_data(
        prepared,
        byte_enabled=config.model.memory == "byte",
        verification="structural",
        receipt=receipt,
        require_portable_segments=require_portable_segments,
        proof_store=proof_store,
        verification_mode=verification_mode,
        dependency_proofs=[
            proof
            for name, proof in seals.items()
            if name.startswith(f"assets/{PORTABLE_SEGMENTS}/")
        ],
    )


def _cache_paths(worker_root: Path, digest: str) -> tuple[Path, Path]:
    cache = worker_root / _CACHE
    for directory in (
        cache,
        cache / "assets",
        cache / "bundles",
        cache / "bundles" / digest,
    ):
        if directory.is_symlink():
            raise ValueError("symlinked dispatch cache directory")
    return cache / "assets", cache / "bundles" / digest


def _cache_binding(
    path: Path, item: ArtifactIdentity, bundle_digest: str
) -> dict[str, object]:
    return file_binding(
        path,
        item.sha256,
        kind="dispatch_cache_asset",
        identifier=item.sha256,
        # The digest already commits the whole inventory and continuation.
        closure={"bundle_digest": bundle_digest},
    )


def _cached_asset(
    assets: Path,
    item: ArtifactIdentity,
    bundle_digest: str,
    *,
    proof_store: ProofStore | None,
    verification_mode: Literal["cold", "verified_reuse"],
) -> VerifiedFile | None:
    path = assets / item.sha256
    if path.is_symlink():
        raise ValueError("symlinked cached dispatch asset")
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size != item.size_bytes:
        raise ValueError("cached dispatch asset is missing or corrupt")
    try:
        binding = _cache_binding(path, item, bundle_digest)
        hit = (
            verification_mode == "verified_reuse"
            and proof_store is not None
            and proof_store.lookup(binding)
        )
        return verify_file(
            path,
            expected_sha256=item.sha256,
            proof_store=proof_store if hit else None,
            verification_mode=verification_mode if hit else "cold",
            binding=binding,
        )
    except ValueError as error:
        raise ValueError("cached dispatch asset is missing or corrupt") from error


def install_dispatch_bundle(
    worker_root: Path,
    manifest: Any,
    attachments: Mapping[str, Path],
    *,
    check_only: bool,
    proof_store: ProofStore | None = None,
    verification_mode: Literal["cold", "verified_reuse"] = "cold",
    copy_observations: list[dict[str, object]] | None = None,
) -> dict[str, object]:
    """Install only missing immutable content-addressed files, then publish manifest."""
    validate_mode(verification_mode)
    worker_root = worker_root.resolve()
    config = RunConfig.model_validate(manifest.config)
    _models().validate_required_versions(manifest.required_versions)
    if manifest.config_sha256 != config_sha256(config.model_dump(mode="json")):
        raise ValueError("dispatch bundle schema or config identity mismatch")
    if manifest.source_identity_sha256 != source_identity()[
        "sha256"
    ] and not _drift_authorized(manifest.continuation):
        raise ValueError("dispatch bundle source identity mismatch")
    bundle_digest = manifest.digest()
    assets, bundle_dir = _cache_paths(worker_root, bundle_digest)
    assets.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(assets.parent, 0o700)
    os.chmod(assets, 0o700)
    bundle_dir.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(bundle_dir.parent, 0o700)
    missing: list[str] = []
    identities = [
        ArtifactIdentity(**(item.model_dump() if hasattr(item, "model_dump") else item))
        for item in manifest.files
    ]
    names = [item.relative_path for item in identities]
    if len(set(names)) != len(names):
        raise ValueError("duplicate dispatch bundle asset")
    if not {"assets/tokenizer.json", "assets/data/manifest.json"} <= set(names):
        raise ValueError("dispatch bundle lacks required offline assets")
    cached_seals: dict[str, VerifiedFile] = {}
    for item in identities:
        seal = _cached_asset(
            assets,
            item,
            bundle_digest,
            proof_store=proof_store,
            verification_mode=verification_mode,
        )
        if seal is None:
            missing.append(item.sha256)
        else:
            cached_seals[item.sha256] = seal
    if copy_observations is not None:
        copy_observations.append(
            {
                "operation": "install",
                "cache_hits": len(identities) - len(missing),
                "cache_misses": len(set(missing)),
            }
        )
    if check_only:
        return {
            "bundle_digest": bundle_digest,
            "missing_asset_digests": sorted(set(missing)),
            "installed": False,
        }
    required = {f"assets/{digest}" for digest in set(missing)}
    allowed = {f"assets/{item.sha256}" for item in identities}
    asset_attachments = {
        name: path for name, path in attachments.items() if name != "bundle.json"
    }
    if not required <= set(asset_attachments) <= allowed:
        raise ValueError(
            "install attachments must cover missing assets and belong to the bundle"
        )
    need = sum(
        next(item.size_bytes for item in identities if item.sha256 == digest)
        for digest in set(missing)
    )
    if shutil.disk_usage(worker_root).free < need:
        raise OSError("insufficient free disk for dispatch bundle")
    for item in identities:
        incoming = asset_attachments.get(f"assets/{item.sha256}")
        if incoming is None:
            continue
        if incoming.is_symlink() or incoming.stat().st_size != item.size_bytes:
            raise ValueError("dispatch attachment integrity failure")
        source_seal = verify_file(incoming, expected_sha256=item.sha256)
        if item.sha256 in cached_seals:
            continue
        target = assets / item.sha256
        try:
            result = owned_copy(
                incoming, target, proof=source_seal, expected_sha256=item.sha256
            )
            cached_seals[item.sha256] = result.proof
            if copy_observations is not None:
                copy_observations.append(
                    {
                        "operation": "transfer",
                        "mechanism": result.mechanism,
                        "logical_bytes": result.logical_bytes,
                    }
                )
        except FileExistsError:
            # A competing installer published this digest; never repair it silently.
            seal = _cached_asset(
                assets,
                item,
                bundle_digest,
                proof_store=proof_store,
                verification_mode=verification_mode,
            )
            if seal is None:
                raise ValueError("conflicting cached dispatch asset")
            cached_seals[item.sha256] = seal
    # Only a cold-verified semantic closure may authorize new cache receipts.
    if any(seal.cold_verified for seal in cached_seals.values()):
        with tempfile.TemporaryDirectory(prefix=".verify.", dir=assets.parent) as check:
            root = Path(check)
            checked_seals: dict[str, VerifiedFile] = {}
            for item in identities:
                checked = owned_copy(
                    assets / item.sha256,
                    _destination(root, item.relative_path),
                    proof=cached_seals[item.sha256],
                    expected_sha256=item.sha256,
                )
                checked_seals[item.relative_path] = checked.proof
                if copy_observations is not None:
                    copy_observations.append(
                        {
                            "operation": "transfer_semantic_check",
                            "mechanism": checked.mechanism,
                            "logical_bytes": checked.logical_bytes,
                        }
                    )
            _verify_bundle_inputs(
                root,
                config,
                seals=checked_seals,
                proof_store=proof_store,
                verification_mode=verification_mode,
            )
            _verify_embedded_continuation(root, manifest, config)
        if proof_store is not None and verification_mode == "verified_reuse":
            for item in {entry.sha256: entry for entry in identities}.values():
                seal = cached_seals[item.sha256]
                if seal.cold_verified:
                    proof_store.record(
                        _cache_binding(assets / item.sha256, item, bundle_digest), seal
                    )
    with (worker_root / _CACHE / ".lock").open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if bundle_dir.exists():
            existing = _read_bundle_manifest(bundle_dir / "bundle.json")
            if existing.digest() != bundle_digest:
                raise ValueError("conflicting bundle digest publication")
        else:
            with tempfile.TemporaryDirectory(
                prefix=f".{bundle_dir.name}.", dir=bundle_dir.parent
            ) as directory:
                temporary = Path(directory)
                _write_bundle_manifest(temporary / "bundle.json", manifest)
                # Cache files were authenticated above against this exact closure.
                _publish_prepared_directory(temporary, bundle_dir)
                _fsync_directory(bundle_dir.parent)
    if _read_bundle_manifest(bundle_dir / "bundle.json").digest() != bundle_digest:
        raise ValueError("conflicting bundle digest publication")
    return {
        "bundle_digest": bundle_digest,
        "missing_asset_digests": [],
        "installed": True,
    }


def materialize_dispatch_bundle(
    worker_root: Path,
    bundle_digest: str,
    destination: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: Literal["cold", "verified_reuse"] = "cold",
    copy_observations: list[dict[str, object]] | None = None,
) -> Any:
    """Make an isolated worker-private layout from an already verified cache."""
    validate_mode(verification_mode)
    assets, bundle_dir = _cache_paths(worker_root.resolve(), bundle_digest)
    manifest = _read_bundle_manifest(bundle_dir / "bundle.json")
    _models().validate_required_versions(manifest.required_versions)
    config = RunConfig.model_validate(manifest.config)
    if manifest.config_sha256 != config_sha256(config.model_dump(mode="json")):
        raise ValueError("cached dispatch bundle config identity mismatch")
    if manifest.source_identity_sha256 != source_identity()[
        "sha256"
    ] and not _drift_authorized(manifest.continuation):
        raise ValueError("cached dispatch bundle source identity differs")
    if manifest.digest() != bundle_digest:
        raise ValueError("bundle digest mismatch")
    destination = destination.resolve()
    if destination.exists():
        raise FileExistsError("dispatch materialization destination exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=f".{destination.name}.", dir=destination.parent
    ) as temp:
        work = Path(temp)
        copied_seals: dict[str, VerifiedFile] = {}
        for value in manifest.files:
            item = ArtifactIdentity(
                **(value.model_dump() if hasattr(value, "model_dump") else value)
            )
            seal = _cached_asset(
                assets,
                item,
                bundle_digest,
                proof_store=proof_store,
                verification_mode=verification_mode,
            )
            if seal is None:
                raise ValueError("cached dispatch asset is missing or corrupt")
            target = _destination(work, item.relative_path)
            result = owned_copy(
                assets / item.sha256,
                target,
                proof=seal,
                expected_sha256=item.sha256,
            )
            copied_seals[item.relative_path] = result.proof
            if copy_observations is not None:
                copy_observations.append(
                    {
                        "operation": "materialize",
                        "mechanism": result.mechanism,
                        "logical_bytes": result.logical_bytes,
                        "cache_hit": not seal.cold_verified,
                    }
                )
        _verify_bundle_inputs(
            work,
            config,
            seals=copied_seals,
            proof_store=proof_store,
            verification_mode=verification_mode,
        )
        _verify_embedded_continuation(
            work, manifest, RunConfig.model_validate(manifest.config)
        )
        _write_bundle_manifest(work / "bundle.json", manifest)
        # staging consumes this standardized input root without source paths.
        input_root = work
        payload = {
            "format_version": 1,
            "requested_config": manifest.config.model_dump(mode="json"),
            "source_identity_sha256": scoped_source_sha256("prepared_data"),
            "artifacts": [
                item.__dict__
                for item in _inventory(
                    input_root / "assets",
                    seals={
                        name.removeprefix("assets/"): seal
                        for name, seal in copied_seals.items()
                        if name.startswith("assets/")
                    },
                )
            ],
        }
        with (input_root / "inputs.json").open("wb") as stream:
            os.fchmod(stream.fileno(), 0o600)
            stream.write(
                canonical_json(
                    {
                        **payload,
                        "sha256": canonical_digest(payload),
                    }
                )
                + b"\n"
            )
            stream.flush()
            os.fsync(stream.fileno())
        verify_prepared_inputs(
            input_root,
            RunConfig.model_validate(manifest.config),
            proof_store=proof_store,
            verification_mode=verification_mode,
            _seals={
                name.removeprefix("assets/"): seal
                for name, seal in copied_seals.items()
                if name.startswith("assets/")
            },
        )
        _publish_prepared_directory(work, destination)
        _fsync_directory(destination.parent)
    return manifest
