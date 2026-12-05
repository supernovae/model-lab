"""Authenticated, immutable target-token mixture over a frozen corpus release.

The family inventory is JSONL with one row per kept document: document_id,
family_id, split, stratum and content_sha256. It is deliberately separate from
the release's source-family label, which identifies a source rather than a work.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, nullcontext
from datetime import datetime, timedelta
from pathlib import Path
from typing import Literal

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from klab.canonical import canonical_digest, canonical_json
from klab.config.data import DatasetConfig
from klab.config.loading import load_tokenizer_config
from klab.corpus.inventory_digest import inventory_digest
from klab.corpus.mixture_index import (
    MAX_RECEIPT_BYTES,
    MAX_ROW_BYTES,
    MixtureIndex,
    rows,
)
from klab.corpus.mixture_schedule import (
    TRAIN_SCHEDULE,
    VerifiedSchedule,
    token_cache_root,
    verify_schedule,
    write_schedule,
)
from klab.corpus.quota import shortfall_message
from klab.corpus.release import ReleaseMembers, _verification_operation, verify_release
from klab.corpus.release_verify import current_settings
from klab.corpus.shards import range_file_identity
from klab.data.row_layout import document_rows
from klab.data.tokenizer import load_tokenizer, verify_tokenizer_artifact
from klab.result_publication import sync_directory
from klab.safe_io import rename_noreplace, symlinked, write_canonical_json
from klab.training.manifest import sha256_file

MIXTURE_BATCH_SOURCE_BYTES = 2 * 1024**2
PROGRESS_INTERVAL_SECONDS = 5
# A mixture output is the scheduled targets as raw little-endian int32 plus one
# small JSON row per scheduled record; token IDs are never written as JSON.
TRAIN_TOKENS = "train.tokens.ids"
TRAIN_RECORDS = "train.records.jsonl"
_TOKEN_STORE_SOURCE = Path(__file__).parents[1] / "data" / "token_store.py"
MIXTURE_COMMIT_SEGMENT_BYTES = 64 * 1024**2
MIXTURE_COMMIT_INTERVAL_SECONDS = 30


class ObservationFile(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")


class TokenizerObservation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    method: Literal["post_run_observation"]
    observed_at_utc: datetime
    files: dict[str, ObservationFile]

    @model_validator(mode="after")
    def exact_inputs(self) -> TokenizerObservation:
        if self.observed_at_utc.utcoffset() != timedelta(0):
            raise ValueError("tokenizer observation requires UTC")
        if set(self.files) != {
            "job_spec",
            "session_spec",
            "job_report",
            "session_report",
            "container_report",
            "stdout",
            "stderr",
            "tokenizer_config",
            "tokenizer",
            "tokenizer_manifest",
            "export",
        }:
            raise ValueError(
                "tokenizer observation requires exact completed-job inputs"
            )
        return self


class AdditiveRelease(BaseModel):
    model_config = ConfigDict(extra="forbid")

    release_path: Path


class StratumPolicy(BaseModel):
    """Settings for one stratum; an unset field keeps the mixture-wide rule."""

    model_config = ConfigDict(extra="forbid")

    max_exposures: int | None = Field(
        default=None, strict=True, ge=1, exclude_if=lambda value: value is None
    )
    # Under document_start packing, a record of at least this many targets
    # (its EOS included) starts at a row boundary.
    min_document_tokens: int | None = Field(
        default=None, strict=True, ge=1, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def nonempty(self) -> StratumPolicy:
        if self.max_exposures is None and self.min_document_tokens is None:
            raise ValueError("a stratum policy must set at least one field")
        return self


class NeighborhoodEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: Path
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    max_neighborhoods: int = Field(default=16, strict=True, ge=1, le=32)


class SequenceOrder(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["source", "lexical", "links", "entities", "semantic_knn"]
    base_declaration: Path
    base_output: Path
    max_topics: int | None = Field(
        default=None, strict=True, ge=1, le=32, exclude_if=lambda value: value is None
    )
    lsh_bands: int | None = Field(
        default=None, strict=True, ge=1, le=32, exclude_if=lambda value: value is None
    )
    max_bucket_size: int | None = Field(
        default=None,
        strict=True,
        ge=16,
        le=65536,
        exclude_if=lambda value: value is None,
    )
    links: NeighborhoodEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    entities: NeighborhoodEvidence | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    @model_validator(mode="after")
    def validate_grouping(self):
        if self.kind != "lexical" and self.max_topics is not None:
            raise ValueError("max_topics requires lexical sequence ordering")
        if self.kind != "semantic_knn" and (
            self.lsh_bands is not None or self.max_bucket_size is not None
        ):
            raise ValueError(
                "lsh_bands and max_bucket_size require semantic_knn sequence ordering"
            )
        if (self.kind == "links") != (self.links is not None):
            raise ValueError(
                "links evidence is required exactly for link sequence ordering"
            )
        if (self.kind == "entities") != (self.entities is not None):
            raise ValueError(
                "entities evidence is required exactly for entity sequence ordering"
            )
        return self


class CapabilityIntervalSource(BaseModel):
    """Opt-in resampling from an already authenticated Corpus mixture."""

    model_config = ConfigDict(extra="forbid")
    declaration: Path
    output: Path
    receipt_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    consumed_prefixes: ObservationFile | None = None


def interval_prefixes(link):
    """Read the exact, sorted document prefixes pinned by the controller."""
    binding = link.consumed_prefixes if link else None
    if binding is None:
        return {}
    if symlinked(binding.path) or not binding.path.is_file():
        raise ValueError("consumed prefix inventory is not an ordinary file")
    digest = hashlib.sha256()
    prefixes = {}
    last = ""
    for row in rows(binding.path, hash_chunk=digest.update):
        document = row["content_sha256"]
        end = row["end"]
        stratum = row["stratum"]
        if (
            not isinstance(document, str)
            or not re.fullmatch(r"[0-9a-f]{64}", document)
            or document <= last
            or type(end) is not int
            or end <= 0
            or not isinstance(stratum, str)
            or not stratum
        ):
            raise ValueError("invalid consumed document prefix")
        prefixes[document] = (end, stratum)
        last = document
    if digest.hexdigest() != binding.sha256:
        raise ValueError("consumed prefix inventory digest differs")
    return prefixes


class MixtureDeclaration(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1]
    release_path: Path
    tokenizer_config: Path
    family_inventory: Path
    additional_releases: list[AdditiveRelease] = Field(
        default_factory=list, max_length=1, exclude_if=lambda value: not value
    )
    source_strata: dict[str, str]
    target_quotas: dict[str, int]
    seed: int
    max_exposures: Literal[1, 2]
    unique_train_content_floors: dict[str, int] | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    order_policy: Literal["kml-card03-v1"] | None = None
    # Reuse an authenticated tokenizer fitted to an earlier frozen release.
    # Absent for legacy declarations, preserving their canonical identity.
    tokenizer_origin_release_id: str | None = Field(
        default=None, pattern=r"^[0-9a-f]{64}$"
    )
    tokenizer_observation: TokenizerObservation | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    # Unset fields are excluded, so declarations without them keep their
    # identity and their receipts.
    strata: dict[str, StratumPolicy] = Field(
        default_factory=dict, exclude_if=lambda value: not value
    )
    packing: Literal["contiguous", "document_start"] = Field(
        default="contiguous", exclude_if=lambda value: value == "contiguous"
    )
    row_tokens: int | None = Field(
        default=None, strict=True, gt=0, exclude_if=lambda value: value is None
    )
    token_cache: Literal["append", "sealed"] = Field(
        default="append", exclude_if=lambda value: value == "append"
    )
    segment_dtype: Literal["int32", "uint16"] = Field(
        default="int32", exclude_if=lambda value: value == "int32"
    )
    token_output: Literal["contiguous", "references"] = Field(
        default="contiguous", exclude_if=lambda value: value == "contiguous"
    )
    sequence_order: SequenceOrder | None = Field(
        default=None, exclude_if=lambda value: value is None
    )
    capability_interval: CapabilityIntervalSource | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

    def referenced_cache_root(self, output: Path) -> Path:
        origin = self.sequence_order.base_output if self.sequence_order else output
        return token_cache_root(self.release_path.resolve(), origin.resolve().parent)

    @field_validator("max_exposures", mode="before")
    @classmethod
    def strict_exposure_limit(cls, value: object) -> object:
        if type(value) is not int:
            raise ValueError("max_exposures must be integer 1 or 2")
        return value

    @field_validator("unique_train_content_floors", mode="before")
    @classmethod
    def strict_content_floors(cls, value):
        if value is not None and (
            not isinstance(value, dict)
            or any(type(item) is not int for item in value.values())
        ):
            raise ValueError("unique TRAIN content floors must be integers")
        return value

    @model_validator(mode="after")
    def valid(self) -> MixtureDeclaration:
        if self.token_output == "references" and self.token_cache != "sealed":
            raise ValueError("reference token output requires token_cache: sealed")
        if self.segment_dtype == "uint16" and self.token_cache != "sealed":
            raise ValueError("segment_dtype: uint16 requires token_cache: sealed")
        if self.sequence_order is not None and (
            self.token_output != "references" or self.packing != "contiguous"
        ):
            raise ValueError(
                "sequence ordering requires reference output and contiguous packing"
            )
        if (
            not self.source_strata
            or not self.target_quotas
            or set(self.source_strata.values()) != set(self.target_quotas)
            or any(not key or not value for key, value in self.source_strata.items())
            or any(
                not key or type(value) is not int or value <= 0
                for key, value in self.target_quotas.items()
            )
        ):
            raise ValueError(
                "mixture requires positive quotas for exactly the mapped strata"
            )
        if self.unique_train_content_floors is not None and (
            set(self.unique_train_content_floors) != set(self.target_quotas)
            or any(
                type(value) is not int or value <= 0
                for value in self.unique_train_content_floors.values()
            )
        ):
            raise ValueError(
                "unique TRAIN content floors must cover the exact mixture strata"
            )
        if not set(self.strata) <= set(self.target_quotas):
            raise ValueError("stratum policies must name mixture strata")
        document_start = self.packing == "document_start"
        if document_start != (self.row_tokens is not None) or document_start != bool(
            minimum_document_tokens(self)
        ):
            raise ValueError(
                "document_start packing requires row_tokens and at least one "
                "stratum min_document_tokens, and they require document_start"
            )
        return self


def stratum_exposures(spec, stratum: str) -> int:
    """A stratum's own repeat limit, else the mixture-wide one."""
    policy = spec.strata.get(stratum)
    if policy is not None and policy.max_exposures is not None:
        return policy.max_exposures
    return spec.max_exposures


def minimum_document_tokens(spec) -> dict[str, int]:
    return {
        stratum: policy.min_document_tokens
        for stratum, policy in sorted(spec.strata.items())
        if policy.min_document_tokens is not None
    }


class _RecordSummary:
    """Accumulate the exposure and row-layout evidence from parsed records."""

    def __init__(self, policy: dict):
        exposures = policy.get("stratum_max_exposures")
        self.counts = (
            {
                stratum: {"records": [0] * limit, "target_tokens": [0] * limit}
                for stratum, limit in exposures.items()
            }
            if exposures is not None
            else None
        )
        self.layout = (
            document_rows(policy["row_layout"]) if "row_layout" in policy else None
        )

    def add(self, row: dict) -> None:
        if self.counts is not None:
            entry = self.counts[row["stratum"]]
            entry["records"][row["exposure"] - 1] += 1
            entry["target_tokens"][row["exposure"] - 1] += row["tokens"]
        if self.layout is not None:
            self.layout.place(row["stratum"], row["tokens"])

    def result(self) -> dict:
        summary = {}
        if self.counts is not None:
            summary["stratum_exposures"] = self.counts
        if self.layout is not None:
            summary["row_layout"] = self.layout.summary()
        return summary


def record_summary(lines, policy: dict, *, digest=None) -> dict:
    """Compute the receipt's exposure and row layout from encoded records."""
    summary = _RecordSummary(policy)
    for line in lines:
        if digest is not None:
            digest.update(line)
        summary.add(json.loads(line))
    return summary.result()


def receipt_policy(spec) -> dict:
    """The effective per-stratum settings a receipt records, if any are declared."""
    policy = {}
    if spec.strata:
        policy["stratum_max_exposures"] = {
            stratum: stratum_exposures(spec, stratum)
            for stratum in sorted(spec.target_quotas)
        }
    if spec.packing == "document_start":
        policy["row_layout"] = {
            "row_tokens": spec.row_tokens,
            "strata": {
                stratum: {"min_document_tokens": minimum}
                for stratum, minimum in minimum_document_tokens(spec).items()
            },
        }
    return policy


def _record_policy(receipt):
    return {
        key: receipt[key]
        for key in ("stratum_max_exposures", "row_layout")
        if key in receipt
    }


def _verified_record_lengths(output, receipt):
    """Pair each parsed record with its range while hashing the same bytes."""
    digest = hashlib.sha256()
    policy = _record_policy(receipt)
    summary = _RecordSummary(policy) if policy else None
    for row in rows(output / TRAIN_RECORDS, hash_chunk=digest.update):
        if summary is not None:
            summary.add(row)
        yield row["tokens"]
    _check_record_digest(
        receipt, digest.hexdigest(), summary.result() if summary else {}
    )


def _verify_records(output: Path, receipt: dict) -> None:
    """Verify bytes and any recorded exposure or row layout in one pass."""
    policy = _record_policy(receipt)
    path = output / TRAIN_RECORDS
    if policy:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            summary = record_summary(stream, policy, digest=digest)
        actual = digest.hexdigest()
    else:
        summary = {}
        actual = sha256_file(path)
    _check_record_digest(receipt, actual, summary)


def _check_record_digest(receipt, actual, summary):
    if actual != receipt["train_records_sha256"]:
        raise ValueError("mixture token export digest mismatch")
    if any(receipt.get(key) != value for key, value in summary.items()):
        raise ValueError(
            "mixture exposure counts or document rows differ from the receipt"
        )


_rows = rows


def validate_source_strata(sources_path: Path, source_strata: dict[str, str]) -> None:
    """Require complete stratum assignments and an eligible source rights path."""
    sources = json.loads(sources_path.read_text(encoding="utf-8"))
    source_map = {row["id"]: row for row in sources}
    if set(source_map) != set(source_strata):
        raise ValueError(
            "source strata must cover exactly the verified release sources"
        )
    for row in sources:
        rights = row.get("rights_policy")
        if (
            row.get("explicit_training_restriction") not in {None, "none_found"}
            or not isinstance(rights, dict)
            or rights.get("training_eligibility")
            not in {"eligible", "eligible_with_obligations", "review_required"}
        ):
            raise ValueError("source lacks a reviewed training rights path")


def _verified_members(path: Path) -> ReleaseMembers:
    return ReleaseMembers(path, verify_release(path))


def _tokenizer(spec: MixtureDeclaration, release: ReleaseMembers):
    config = load_tokenizer_config(spec.tokenizer_config)
    dataset = config.dataset
    release_id = release.manifest["release_id"]
    origin = spec.tokenizer_origin_release_id or release_id
    if (
        dataset.source != "local_text"
        or dataset.corpus_release_path is None
        or (
            dataset.corpus_release_path.resolve().name != origin
            and not (
                dataset.corpus_release_path.resolve() == release.root
                and origin == release_id
            )
        )
        or dataset.revision != origin
        or (
            spec.tokenizer_origin_release_id is None
            and dataset.corpus_release_path.resolve() != release.root
        )
    ):
        raise ValueError("tokenizer configuration is not bound to this release")
    path = config.output_dir / "tokenizer.json"
    if getattr(spec, "tokenizer_observation", None) is not None:
        from klab.corpus.tokenizer_observation import verify_observed_tokenizer

        observed = verify_observed_tokenizer(
            spec.tokenizer_observation, spec.tokenizer_config, config, release
        )
        digest = observed["tokenizer_sha256"]
    else:
        # The operator's receipts apply here as to the release: a tokenizer whose
        # export, files and release are unchanged is not re-derived.
        settings = current_settings()
        digest = verify_tokenizer_artifact(
            path,
            source=dataset.source,
            revision=dataset.revision,
            vocab_size=config.vocab_size,
            dataset=dataset,
            proof_store=settings.proof_store,
            verification_mode=settings.verification_mode,
        )["sha256"]
    tokenizer = load_tokenizer(path)
    if spec.segment_dtype == "uint16" and any(
        not 0 <= token < 2**16 for token in tokenizer.get_vocab().values()
    ):
        raise ValueError("tokenizer vocabulary IDs must fit uint16 storage")
    return tokenizer, digest


def materialize_mixture(declaration: Path, output: Path) -> dict:
    """Publish exact token IDs only after all quotas and closure checks pass."""
    from klab.corpus.mixture_pipeline import mixture_writer

    with mixture_writer(output), _verification_operation():
        return _materialize_mixture(declaration, output)


def _sequence_order_result(
    spec: MixtureDeclaration, raw: bytes, destination: Path, *, audit_base: bool
) -> tuple[dict, VerifiedSchedule]:
    from klab.corpus.sequence_order import order_sequences

    order = spec.sequence_order
    assert order is not None
    base_raw = order.base_declaration.read_bytes()
    base_config = MixtureDeclaration.model_validate(yaml.safe_load(base_raw))
    if base_config != spec.model_copy(update={"sequence_order": None}):
        raise ValueError(
            "sequence ordering requires the same selection declaration as its base"
        )
    base, schedule = _verify_mixture(
        order.base_declaration, order.base_output, audit=audit_base
    )
    if base["declaration_sha256"] != hashlib.sha256(base_raw).hexdigest():
        raise ValueError(
            "sequence ordering base declaration changed during verification"
        )
    if schedule is None:
        raise ValueError("sequence ordering requires a verified reference schedule")
    topic_scope = nullcontext()
    neighborhood_scope = nullcontext()
    semantic_scope = nullcontext()
    if order.kind == "lexical":
        from klab.corpus.lexical_topics import lexical_topics

        topic_scope = lexical_topics(
            spec, base, audit_directory=destination if audit_base else None
        )
    elif order.kind in {"links", "entities"}:
        from klab.corpus.neighborhood_index import open_neighborhood_index

        neighborhood_scope = open_neighborhood_index(
            spec, base, audit_directory=destination if audit_base else None
        )
    elif order.kind == "semantic_knn":
        from klab.corpus.semantic_knn import open_semantic_knn_index

        semantic_scope = open_semantic_knn_index(
            spec, base, audit_directory=destination if audit_base else None
        )
    with (
        topic_scope as topics,
        neighborhood_scope as neighborhoods,
        semantic_scope as semantic,
    ):
        members, coverage = order_sequences(
            order.base_output / TRAIN_RECORDS,
            base,
            schedule,
            destination,
            spec.source_strata,
            {
                stratum: stratum_exposures(spec, stratum)
                for stratum in spec.target_quotas
            },
            topics=topics,
            neighborhoods=neighborhoods,
            semantic=semantic,
        )
    receipt = {
        **base,
        **members,
        "declaration_sha256": hashlib.sha256(raw).hexdigest(),
        "sequence_order": {
            "kind": order.kind,
            "base_receipt_sha256": canonical_digest(base),
            "base_schedule_sha256": schedule.schedule.sha256,
            **coverage,
        },
    }
    if len(canonical_json(receipt)) + 1 > MAX_RECEIPT_BYTES:
        raise ValueError("mixture receipt-byte cap exceeded")
    return receipt, schedule


def _publish_sequence_order(spec: MixtureDeclaration, raw: bytes, output: Path) -> dict:
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix=".sequence-order-", dir=output.parent
    ) as path:
        staging = Path(path)
        receipt, _ = _sequence_order_result(spec, raw, staging, audit_base=False)
        if receipt.get("completed_preparation"):
            _require_completed_mixture_storage(spec, output)
        manifest = _verified_members(spec.release_path.resolve()).manifest
        _publish_mixture(
            spec, raw, staging, output, manifest, receipt["tokenizer_sha256"], receipt
        )
    return receipt


def _rename_mixture(staging, output):
    rename_noreplace(staging, output)
    sync_directory(output.parent)
    if staging.parent != output.parent:
        sync_directory(staging.parent)


def _publish_mixture(
    spec, raw, staging, output, manifest, tokenizer_sha, receipt, *, assembly=None
):
    write_canonical_json(staging / "receipt.json", receipt, exclusive=True)
    sync_directory(staging)
    _seal_mixture(
        spec,
        raw,
        output,
        manifest,
        tokenizer_sha,
        receipt,
        staging=staging,
        assembly=assembly,
    )
    _rename_mixture(staging, output)


def _clean_mixture_assembly(assembly):
    # The published output and its sealed receipt are the record now.
    # Keep the request and progress report.
    for marker in assembly.glob("commit-*.json"):
        marker.unlink()
    for segment in assembly.glob("segment-*"):
        if segment.is_dir() and not segment.is_symlink():
            shutil.rmtree(segment)


def _finish_mixture_rename(output, completion):
    sync_directory(output.parent)
    source = completion.get("assembly")
    if source is not None:
        name, device, inode = source
        assembly = output.parent / name
        if assembly.is_dir() and not assembly.is_symlink():
            info = assembly.stat()
            if (info.st_dev, info.st_ino) == (device, inode):
                sync_directory(assembly)
                _clean_mixture_assembly(assembly)


def _verify_interval_source(spec: MixtureDeclaration) -> dict[str, tuple[int, str]]:
    """Authenticate the exact base and retain its release/admission constraints."""
    link = spec.capability_interval
    if link is None:
        return {}
    base = MixtureDeclaration.model_validate(
        yaml.safe_load(link.declaration.read_bytes())
    )
    if (
        base.capability_interval is not None
        or base.sequence_order is not None
        or base.packing != "contiguous"
        or base.token_output != "contiguous"
        or base.additional_releases
        or base.strata
    ):
        raise ValueError(
            "capability interval requires a contiguous, non-derived base mixture"
        )
    plain = spec.model_dump(
        mode="json",
        exclude={
            "capability_interval",
            "target_quotas",
            "seed",
            "max_exposures",
            "strata",
        },
    )
    original = base.model_dump(
        mode="json",
        exclude={
            "capability_interval",
            "target_quotas",
            "seed",
            "max_exposures",
            "strata",
        },
    )
    if (
        plain != original
        or spec.max_exposures != 1
        or spec.strata
        or set(spec.target_quotas) != set(base.target_quotas)
    ):
        raise ValueError(
            "capability interval may change only quotas, seed and tighten the exposure bound"
        )
    receipt = verify_mixture(link.declaration, link.output)
    prefixes = interval_prefixes(link)
    excluded = Counter()
    for end, stratum in prefixes.values():
        excluded[stratum] += end
    if (
        canonical_digest(receipt) != link.receipt_sha256
        or set(excluded) - spec.target_quotas.keys()
        or any(
            quota > receipt["available_unique_positions"][stratum] - excluded[stratum]
            for stratum, quota in spec.target_quotas.items()
        )
    ):
        raise ValueError(
            "capability interval differs from its verified base receipt or supply"
        )
    return prefixes


def _materialize_mixture(
    declaration: Path, output: Path, *, reuse_tokens: bool = True
) -> dict:
    raw = declaration.read_bytes()
    spec = MixtureDeclaration.model_validate(yaml.safe_load(raw))
    release = spec.release_path.resolve()
    output = output.resolve()
    if output.exists():
        return _verify_mixture(declaration, output, audit=False, finish_rename=True)[0]
    if spec.sequence_order is not None:
        return _publish_sequence_order(spec, raw, output)
    # Everything that can refuse this output for its own sake refuses now, before
    # the hours of verification and indexing below.
    assembly, early_tokenizer_sha = (
        _early_assembly(spec, raw, output, release)
        if reuse_tokens and not spec.additional_releases
        else (None, None)
    )
    members = _verified_members(release)
    manifest = members.manifest
    cohorts = None
    additive_evidence = []
    if spec.additional_releases:
        from klab.corpus.completed_preparation import corpus_work_root
        from klab.corpus.retained_mixture import (
            prepared_release,
            verify_additive_anchor,
        )

        root = corpus_work_root(release)
        paths = [
            release,
            *(item.release_path.resolve() for item in spec.additional_releases),
        ]
        if len(set(paths)) != len(paths) or any(
            not path.is_relative_to(root) for path in paths
        ):
            raise ValueError(
                "additive releases must be distinct and inside the same work root"
            )
        if spec.family_inventory.resolve() != members.member("family-inventory.jsonl"):
            raise ValueError(
                "additive mixture requires the base release family inventory"
            )
        cohorts = [prepared_release(root, path) for path in paths]
        for cohort in cohorts[1:]:
            anchor = verify_additive_anchor(cohorts[0], cohort)
            cohort["anchor"] = anchor
            additive_evidence.append(anchor)
        source_ids = [source for cohort in cohorts for source in cohort["source_ids"]]
        if len(source_ids) != len(set(source_ids)) or set(source_ids) != set(
            spec.source_strata
        ):
            raise ValueError(
                "additive mixture sources must be disjoint and fully mapped"
            )
        for cohort in cohorts:
            mapped = {
                source: spec.source_strata[source] for source in cohort["source_ids"]
            }
            cohort_members = ReleaseMembers(
                Path(cohort["release_path"]), cohort["manifest"]
            )
            validate_source_strata(cohort_members.member("sources.json"), mapped)
    else:
        validate_source_strata(members.member("sources.json"), spec.source_strata)
    report = json.loads(members.member("report.json").read_bytes())
    verified_selection = False
    if "train_selection" in report:
        from klab.corpus.train_selection import minimum_train_bytes, train_row_selection

        specs = manifest["build_identity"]["transforms"]
        verified_selection = (
            minimum_train_bytes(specs) is not None
            or train_row_selection(specs) is not None
        )
    prefixes = _verify_interval_source(spec)
    requested = report.get("requested_mixture")
    total_quota = sum(spec.target_quotas.values())
    if (
        not isinstance(requested, dict)
        or set(requested) != set(spec.target_quotas)
        or (
            spec.capability_interval is None
            and any(
                abs(float(requested[stratum]) - quota / total_quota) > 1e-8
                for stratum, quota in spec.target_quotas.items()
            )
        )
    ):
        raise ValueError(
            "target quotas disagree with verified release requested mixture"
        )
    tokenizer, tokenizer_sha = _tokenizer(spec, members)
    if early_tokenizer_sha not in {None, tokenizer_sha}:
        raise ValueError("tokenizer changed while the mixture was being checked")
    from klab.corpus.completed_preparation import local_scope

    completed = local_scope(manifest)
    eos = tokenizer.token_to_id("<eos>")
    if eos is None:
        raise ValueError("verified tokenizer lacks EOS token")
    if completed is not None:
        _require_completed_mixture_storage(spec, output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if reuse_tokens:
        from klab.corpus.mixture_pipeline import claim_assembly

        checkpoint_cache, checkpoint_request = _native_mixture_completion(
            spec, raw, output, manifest, tokenizer_sha
        )
        assembly = assembly or claim_assembly(output, checkpoint_request)
        staging = assembly / "payload"
        if symlinked(staging):
            raise ValueError("unsafe mixture checkpoint payload")
        staging.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(
            path.name
            not in {TRAIN_TOKENS, TRAIN_RECORDS, TRAIN_SCHEDULE, "receipt.json"}
            or path.is_symlink()
            or not path.is_file()
            or path.stat().st_nlink != 1
            for path in staging.iterdir()
        ):
            raise ValueError("unsafe mixture checkpoint payload inventory")
        if (staging / "receipt.json").is_file():
            try:
                staged_receipt = _read_mixture_receipt(staging)
            except ValueError:
                staged_receipt = None
            if isinstance(staged_receipt, dict) and _authenticate_mixture_receipt(
                spec,
                raw,
                output,
                manifest,
                tokenizer_sha,
                staged_receipt,
                artifact=staging,
            ):
                schedule = _reference_schedule(
                    spec,
                    staging,
                    staged_receipt,
                    tokenizer,
                    tokenizer_sha,
                    cache_output=output,
                )
                if schedule is not None:
                    schedule.require_unchanged()
                if current_settings().verification_mode == "cold":
                    _verify_mixture_bytes(staging, staged_receipt)
                _rename_mixture(staging, output)
                _clean_mixture_assembly(assembly)
                return staged_receipt
        # These directories only contain rebuildable SQL state. A killed writer
        # cannot run TemporaryDirectory cleanup, so reclaim it under the lease.
        for scratch in assembly.glob(".mixture-index-*"):
            if scratch.is_dir() and not scratch.is_symlink():
                shutil.rmtree(scratch)
    else:
        staging = Path(tempfile.mkdtemp(prefix=".mixture-", dir=output.parent))
    try:
        with tempfile.TemporaryDirectory(
            prefix=".mixture-index-", dir=assembly if reuse_tokens else staging
        ) as scratch:
            preflight = None
            if cohorts is None:
                from klab.corpus.mixture_pipeline import MixturePreflight

                # The release manifest already carries the documents and lineage
                # digests; only the family inventory is outside it.
                documents = members.member("documents.jsonl")
                lineage = members.member("lm/train.lineage.jsonl")
                family_generation = range_file_identity(spec.family_inventory)
                family_sha256 = inventory_digest(
                    spec.family_inventory, cold=not reuse_tokens
                )
                digests = {
                    documents: manifest["files"]["documents.jsonl"]["sha256"],
                    lineage: manifest["files"]["lm/train.lineage.jsonl"]["sha256"],
                    spec.family_inventory: family_sha256,
                }

                if reuse_tokens:
                    preflight = MixturePreflight(
                        checkpoint_cache,
                        digests,
                        seed=spec.seed,
                        order_policy=spec.order_policy,
                        strata=spec.source_strata,
                        verified_selection=verified_selection,
                    )
                index = MixtureIndex(
                    Path(scratch),
                    documents,
                    digests,
                    prepared=preflight.snapshot if preflight else None,
                )
            else:
                from klab.corpus.retained_mixture import RetainedMixtureIndex

                family_sha256 = manifest["files"]["family-inventory.jsonl"]["sha256"]
                index = RetainedMixtureIndex(
                    Path(scratch),
                    root,
                    cohorts,
                    spec.seed,
                    spec.source_strata,
                    spec.order_policy,
                )
            with index:
                if (
                    cohorts is None
                    and range_file_identity(spec.family_inventory) != family_generation
                ):
                    raise ValueError(
                        "family inventory changed before mixture selection"
                    )
                if cohorts is None and not index.prepared:
                    index.inventory(
                        spec.family_inventory,
                        spec.source_strata,
                        spec.seed,
                        spec.order_policy,
                    )
                    index.select(lineage, verified_selection=verified_selection)
                    if preflight is not None:
                        preflight.publish(index)
                frontier = None
                if reuse_tokens:
                    from klab.corpus.mixture_pipeline import (
                        MixtureFrontier,
                        pipeline_request,
                    )

                    assert assembly is not None
                    frontier = MixtureFrontier(
                        assembly,
                        checkpoint_cache,
                        pipeline_request(checkpoint_request, index),
                    )
                receipt, written_schedule = _schedule(
                    spec,
                    raw,
                    members,
                    tokenizer,
                    tokenizer_sha,
                    eos,
                    index,
                    staging,
                    family_sha256=family_sha256,
                    reuse_tokens=reuse_tokens,
                    frontier=frontier,
                    prefixes=prefixes,
                )
                index.verify_inputs()
                if cohorts is not None:
                    composite = {
                        "base_release_id": manifest["release_id"],
                        "additional_release_ids": [
                            item["release_id"] for item in additive_evidence
                        ],
                    }
                    receipt["release_id"] = hashlib.sha256(
                        canonical_json(composite)
                    ).hexdigest()
                    receipt["additive_release_binding"] = {
                        **composite,
                        "evidence": additive_evidence,
                    }
                    receipt["retained_reference_execution"] = index.reference_evidence
        if spec.tokenizer_observation is not None:
            from klab.corpus.tokenizer_observation import verify_observed_tokenizer

            observed = verify_observed_tokenizer(
                spec.tokenizer_observation,
                spec.tokenizer_config,
                load_tokenizer_config(spec.tokenizer_config),
                members,
            )
            if observed["tokenizer_sha256"] != tokenizer_sha:
                raise ValueError("observed tokenizer changed during mixture execution")
            receipt["tokenizer_observation"] = observed
        if completed is not None:
            receipt["completed_preparation"] = {
                "policy": completed["policy"],
                "verification_scope": "native executed mixture schedule and unique-content counts; no later schedule replay",
            }
        if frontier is not None:
            for name, digest in frontier.output_digests.items():
                digest.inventory_entry(staging / name)
        if "token_schedule" in receipt:
            assert written_schedule is not None
            schedule = verify_schedule(
                staging,
                token_cache_root(release, output.parent),
                receipt,
                eos,
                memo={
                    (
                        written_schedule.path,
                        written_schedule.fingerprint,
                    ): written_schedule
                },
            )
            schedule.require_unchanged()
        if reuse_tokens:
            (staging / "receipt.json").unlink(missing_ok=True)
        _publish_mixture(
            spec,
            raw,
            staging,
            output,
            manifest,
            tokenizer_sha,
            receipt,
            assembly=None if frontier is None else frontier.root,
        )
        if frontier is not None:
            _clean_mixture_assembly(frontier.root)
        return receipt
    except BaseException:
        if not reuse_tokens and staging.exists():
            shutil.rmtree(staging)
        raise


def _schedule(
    spec,
    raw,
    release: ReleaseMembers,
    tokenizer,
    tokenizer_sha,
    eos,
    index,
    staging,
    *,
    family_sha256: str,
    reuse_tokens=True,
    frontier=None,
    prefixes=None,
):
    manifest = release.manifest
    totals: Counter[str] = Counter()
    unique: Counter[str] = Counter()
    available_unique: Counter[str] = Counter()
    available_content: Counter[str] = Counter()
    eligible_families: Counter[str] = Counter()
    source_totals: Counter[str] = Counter()
    records = 0
    excluded: list[dict] = []
    excluded_bytes = 0
    prefixes = prefixes or {}
    interval = getattr(spec, "capability_interval", None) is not None

    def exclude(doc, reason):
        nonlocal excluded_bytes
        row = {"document_id": doc["document_id"], "reason": reason}
        excluded_bytes += len(canonical_json(row)) + 1
        if excluded_bytes > MAX_RECEIPT_BYTES // 2:
            raise ValueError("mixture exclusion receipt-byte cap exceeded")
        excluded.append(row)

    from klab.corpus.mixture_pipeline import encode_ahead
    from klab.corpus.view_checkpoints import ViewOutput
    from klab.data import encoding
    from klab.data.encoding import PreparationEncoder
    from klab.data.token_store import ContentTokens

    work_parent = frontier.root.parent if frontier is not None else staging.parent
    token_root = token_cache_root(release.root, work_parent)
    sealed_cache = reuse_tokens and spec.token_cache == "sealed"
    reference_rows = spec.token_output == "references"
    reference_output = reference_rows and reuse_tokens
    cache_type = ContentTokens
    cache_options = {}
    if sealed_cache:
        from klab.data.token_segments import SealedContentTokens

        cache_type = SealedContentTokens
        cache_options["storage"] = spec.segment_dtype
    mode = "ab+" if frontier is not None else "wb+"
    with (
        ExitStack() as encoders,
        (
            cache_type(token_root, tokenizer_sha, **cache_options)
            if reuse_tokens
            else nullcontext(None)
        ) as tokens,
        (staging / TRAIN_RECORDS).open(mode) as record_stream,
    ):
        outputs = {TRAIN_RECORDS: ViewOutput(record_stream)}
        if not reference_output:
            stream = encoders.enter_context((staging / TRAIN_TOKENS).open(mode))
            outputs[TRAIN_TOKENS] = ViewOutput(stream)
        from klab.corpus.release_verify import worker_count
        from klab.host_capacity import plan_host_workers

        workers = plan_host_workers(
            "mixture",
            worker_memory_bytes=512 * 1024**2,
            reserve_bytes=1024**3,
            operator_cap=worker_count(),
        ).workers
        # The encoder workers read and tokenize; only an index that reads
        # source rows itself (retained references) uses reader threads.
        read_workers = max(1, workers // 4) if workers > 1 else 0
        metrics = {"workers": workers, "read_workers": read_workers}
        index.pipeline_metrics = metrics
        index.token_lookup = tokens.lookup if tokens is not None else None
        started = time.monotonic()
        selected = Counter()
        done = []
        resumed = None
        candidate_cursor = None
        emission_exposure = emission_ordinal = 0
        candidates = Counter()
        if frontier is not None:
            encoders.callback(frontier.close, index)
            frontier.restore(index, outputs, excluded)
            if frontier.state is not None:
                resumed = frontier.state["state"]
                for counter, name in (
                    (totals, "totals"),
                    (unique, "unique"),
                    (available_unique, "available_unique"),
                    (available_content, "available_content"),
                    (eligible_families, "eligible_families"),
                    (source_totals, "source_totals"),
                    (candidates, "candidates"),
                    (selected, "selected"),
                ):
                    counter.update(resumed[name])
                records = resumed["records"]
                excluded_bytes = resumed["excluded_bytes"]
                done = list(resumed["done"])
            if not frontier.output_digests:
                frontier.begin(index)

        commit_candidates = int(
            os.environ.get("KLAB_MIXTURE_COMMIT_CANDIDATES", "4096")
        )
        if commit_candidates < 1:
            raise ValueError("KLAB_MIXTURE_COMMIT_CANDIDATES must be positive")
        committed_at = time.monotonic()
        reported_at = float("-inf")

        def checkpoint(stratum, available, *, force=False):
            nonlocal committed_at, reported_at
            commit_started = time.monotonic()
            committed = (
                frontier.state["state"]
                if frontier is not None and frontier.state
                else {}
            )
            pending_bytes = (
                frontier.event_file.tell() + frontier.pending_bytes(outputs)
                if frontier is not None
                else 0
            )
            due = (
                force
                or sum(candidates.values())
                - sum(committed.get("candidates", {}).values())
                >= commit_candidates
                or records - committed.get("records", 0) >= commit_candidates
                or pending_bytes >= MIXTURE_COMMIT_SEGMENT_BYTES
                or commit_started - committed_at >= MIXTURE_COMMIT_INTERVAL_SECONDS
            )
            if frontier is not None and due:
                frontier.commit(
                    {
                        "stratum": stratum,
                        "cursor": candidate_cursor,
                        "emission_exposure": emission_exposure,
                        "emission_ordinal": emission_ordinal,
                        "available": available,
                        "done": list(done),
                        "totals": dict(totals),
                        "unique": dict(unique),
                        "available_unique": dict(available_unique),
                        "available_content": dict(available_content),
                        "eligible_families": dict(eligible_families),
                        "source_totals": dict(source_totals),
                        "candidates": dict(candidates),
                        "selected": dict(selected),
                        "records": records,
                        "excluded_bytes": excluded_bytes,
                    },
                    outputs,
                    excluded,
                    index,
                    len(done) == len(spec.target_quotas),
                )
                committed_at = time.monotonic()
                committed = frontier.state["state"]
                pending_bytes = 0
            metrics["checkpoint_seconds"] = (
                metrics.get("checkpoint_seconds", 0) + time.monotonic() - commit_started
            )
            if not force and time.monotonic() - reported_at < PROGRESS_INTERVAL_SECONDS:
                return
            reported_at = time.monotonic()
            from klab.corpus.mixture_pipeline import process_tree_sample

            observation = process_tree_sample(
                encoder.pids() if encoder is not None else []
            )
            child_cpu_seconds = observation["child_cpu_seconds"]
            metrics.update(
                {
                    "elapsed_seconds": time.monotonic() - started,
                    "candidates": dict(candidates),
                    "selected": dict(selected),
                    "committed_candidates": committed.get("candidates", {}),
                    "committed_target_tokens": committed.get("totals", {}),
                    "pending_segment_bytes": pending_bytes,
                    "commit_candidate_limit": commit_candidates,
                    "commit_segment_bytes": MIXTURE_COMMIT_SEGMENT_BYTES,
                    "commit_interval_seconds": MIXTURE_COMMIT_INTERVAL_SECONDS,
                    "cache_hits": tokens.hits if tokens is not None else 0,
                    "cache_misses": tokens.misses if tokens is not None else 0,
                    "cache_lookup_seconds": tokens.lookup_seconds
                    if tokens is not None
                    else 0,
                    "cache_write_seconds": tokens.write_seconds
                    if tokens is not None
                    else 0,
                    **observation,
                    "encoder_rayon_threads": encoder.rayon_threads
                    if encoder is not None
                    else 0,
                    "encoder_cpu_seconds": child_cpu_seconds,
                    "encoder_utilization": (
                        child_cpu_seconds
                        / max(
                            1e-9,
                            (time.monotonic() - started)
                            * (encoder.rayon_threads if encoder is not None else 1),
                        )
                        if observation["child_sample_complete"]
                        else None
                    ),
                    "commits": frontier.sequence if frontier is not None else 0,
                }
            )
            metrics["read_utilization"] = metrics.get("read_worker_seconds", 0) / max(
                1e-9, metrics["elapsed_seconds"] * max(1, read_workers)
            )
            if sealed_cache:
                metrics.update(
                    sealed_token_cache_hits=tokens.sealed_hits,
                    published_token_segments=tokens.published_segments,
                    sealed_token_dtype=tokens.storage,
                )
            progress = (
                frontier.root if frontier is not None else staging
            ) / "progress.json"
            temporary = progress.with_suffix(".partial")
            temporary.write_bytes(canonical_json(metrics) + b"\n")
            os.replace(temporary, progress)

        def emit(doc, stratum, quota, exposure):
            nonlocal records
            remaining = quota - totals[stratum]
            if remaining <= 0:
                return
            start = doc.get("start", 0)
            cut = False
            if reference_output:
                take = min(doc["token_count"], remaining)
            else:
                ids = doc["token_ids"]
                take = min(len(ids), remaining)
                targets = np.asarray(ids[:take], dtype="<i4")
                cut = take != len(ids)
                if cut:
                    targets = targets.copy()
                    targets[-1] = eos
                outputs[TRAIN_TOKENS].write(targets.tobytes())
            row = {
                "document_id": doc["document_id"],
                "family_id": doc["family_id"],
                "source_id": doc["source_id"],
                "stratum": stratum,
                "exposure": exposure,
                "content_token_start": start,
                "content_token_end": start + take - 1,
                "tokens": take,
            }
            if reference_rows or interval:
                row["content_sha256"] = doc["content_sha256"]
            if interval and cut:
                row["synthetic_boundary_eos"] = True
            encoded_row = canonical_json(row) + b"\n"
            outputs[TRAIN_RECORDS].write(encoded_row)
            totals[stratum] += take
            source_totals[doc["source_id"]] += take
            if exposure == 1:
                unique[stratum] += take
            records += 1

        # A padded or stand-in tokenizer is encoded here, one text at a time.
        encoder = (
            encoders.enter_context(PreparationEncoder(tokenizer, max_workers=workers))
            if len(done) < len(spec.target_quotas)
            and getattr(tokenizer, "padding", None) is None
            and callable(getattr(tokenizer, "to_str", None))
            else None
        )

        for stratum, quota in sorted(spec.target_quotas.items()):
            if stratum in done:
                if hasattr(index, "ranked") and resumed is not None:
                    index.frontier = resumed["cursor"]
                continue
            continuing = resumed is not None and resumed["stratum"] == stratum
            candidate_cursor = resumed["cursor"] if continuing else None
            available = resumed["available"] if continuing else 0
            emission_exposure = resumed["emission_exposure"] if continuing else 0
            emission_ordinal = resumed["emission_ordinal"] if continuing else 0
            if not continuing:
                index.record_event(["reset", None])
            exposures = stratum_exposures(spec, stratum)
            # A single exposure is emitted as it is encoded; only repeats need
            # the index to retain encoded documents.
            direct = exposures == 1

            def process(
                doc, family, ids, *, stratum=stratum, quota=quota, direct=direct
            ):
                nonlocal available
                if not len(ids):
                    exclude(doc, "zero_encoded_targets")
                    return
                selected[stratum] += 1
                count = len(ids) + 1
                start, prior_stratum = prefixes.get(doc["content_sha256"], (0, stratum))
                if start > count or prior_stratum != stratum:
                    raise ValueError(
                        "consumed prefix differs from its verified document"
                    )
                available_content[stratum] += len(ids)
                if start == count:
                    return
                if 4 * count > MAX_ROW_BYTES and (direct or reference_output):
                    raise ValueError("mixture encoded record-byte cap exceeded")
                encoded_doc = {
                    "document_id": doc["document_id"],
                    "source_id": doc["source_id"],
                    "family_id": family,
                    "stratum": stratum,
                    "start": start,
                }
                if reference_rows or interval:
                    encoded_doc["content_sha256"] = doc["content_sha256"]
                if reference_output:
                    encoded_doc["token_count"] = count
                else:
                    targets = np.empty(count, dtype="<i4")
                    targets[:-1] = ids
                    targets[-1] = eos
                    encoded_doc["token_ids"] = (
                        targets[start:] if direct else targets.tolist()
                    )
                if direct:
                    index.record_family(stratum, family)
                    emit(encoded_doc, stratum, quota, 1)
                else:
                    index.append(encoded_doc)
                available += count - start

            candidate_rows = (
                ()
                if emission_exposure
                else encode_ahead(
                    index.candidates(stratum, candidate_cursor, workers=read_workers),
                    position=lambda: index.frontier,
                    encoder=encoder,
                    tokenizer=tokenizer,
                    tokens=tokens,
                    documents=encoding.TOKENIZER_BATCH_DOCUMENTS,
                    source_bytes=MIXTURE_BATCH_SOURCE_BYTES,
                    metrics=metrics,
                )
            )
            if hasattr(candidate_rows, "close"):
                encoders.callback(candidate_rows.close)
            applied = 0
            for doc, family, cursor, ids in candidate_rows:
                candidate_cursor = cursor
                candidates[stratum] += 1
                if index.seen(doc["content_sha256"]):
                    exclude(doc, "duplicate_train_content")
                else:
                    process(doc, family, ids)
                applied += 1
                if applied >= encoding.TOKENIZER_BATCH_DOCUMENTS:
                    applied = 0
                    checkpoint(stratum, available)
            checkpoint(stratum, available)
            if (
                spec.unique_train_content_floors is not None
                and available_content[stratum]
                < spec.unique_train_content_floors[stratum]
            ):
                raise ValueError(
                    f"unique TRAIN content supply below floor for {stratum}: "
                    f"{available_content[stratum]} available, "
                    f"{spec.unique_train_content_floors[stratum]} required (EOS excluded)"
                )
            if message := shortfall_message(stratum, available, quota, exposures):
                raise ValueError(message)
            available_unique[stratum] = available
            eligible_families[stratum] = index.family_count(stratum)
            if not direct:
                start_exposure = emission_exposure or 1
                for exposure in range(start_exposure, exposures + 1):
                    after = emission_ordinal if exposure == start_exposure else 0
                    emission_exposure = exposure
                    for doc in index.encoded(stratum, after=after):
                        if totals[stratum] >= quota:
                            break
                        emit(doc, stratum, quota, exposure)
                        emission_ordinal = index.encoded_frontier
                        if records % encoding.TOKENIZER_BATCH_DOCUMENTS == 0:
                            checkpoint(stratum, available)
                    if totals[stratum] == quota:
                        break
            if totals[stratum] != quota:
                raise ValueError(f"unfilled quota for {stratum}")
            done.append(stratum)
            if sealed_cache and len(done) == len(spec.target_quotas):
                tokens.finish()
            checkpoint(stratum, available, force=True)
        if frontier is None:
            for output_file in outputs.values():
                output_file.offset = output_file.seal()["end"]
        digests = (
            frontier.output_digests
            if frontier is not None and frontier.output_digests
            else {
                name: output_file.file_digest() for name, output_file in outputs.items()
            }
        )
        if frontier is not None:
            frontier.output_digests = digests
        policy = receipt_policy(spec)
        summary = _RecordSummary(policy) if policy and reference_output else None
        schedule = written_schedule = None
        if reference_output:
            schedule, written_schedule = write_schedule(
                staging / TRAIN_SCHEDULE,
                staging / TRAIN_RECORDS,
                tokens,
                eos,
                observe=summary.add if summary is not None else None,
            )
    receipt = {
        "schema_version": 2,
        "release_id": manifest["release_id"],
        "release_manifest_sha256": sha256_file(release.root / "manifest.json"),
        "tokenizer_sha256": tokenizer_sha,
        "declaration_sha256": hashlib.sha256(raw).hexdigest(),
        "family_inventory_sha256": family_sha256,
        "seed": spec.seed,
        **({"order_policy": spec.order_policy} if spec.order_policy else {}),
        "requested_target_quotas": spec.target_quotas,
        "actual_target_tokens": dict(totals),
        "unique_target_positions": dict(unique),
        "available_unique_positions": dict(available_unique),
        "eligible_train_families": dict(eligible_families),
        "source_target_tokens": dict(source_totals),
        "max_exposures": spec.max_exposures,
        "target_semantics": "ordered encoded content IDs plus segment EOS; counts are scheduled IDs before any trainer shift or block-edge loss",
        "training_supervision_verified": False,
        "records": records,
        "excluded": excluded,
        "quota_shortfalls": {
            stratum: spec.target_quotas[stratum] - totals[stratum]
            for stratum in spec.target_quotas
        },
        "train_tokens_format": "int32-le",
        "train_tokens_bytes": 4 * sum(totals.values()),
        "train_records_sha256": digests[TRAIN_RECORDS].sha256,
        "train_records_bytes": digests[TRAIN_RECORDS].size,
    }
    if schedule is None:
        receipt["train_tokens_sha256"] = digests[TRAIN_TOKENS].sha256
    else:
        receipt["token_schedule"] = schedule
    if spec.unique_train_content_floors is not None:
        receipt["available_unique_content_tokens"] = dict(available_content)
        receipt["unique_train_content_floors"] = spec.unique_train_content_floors
    if summary is not None:
        receipt.update(policy | summary.result())
    elif policy:
        with (staging / TRAIN_RECORDS).open("rb") as lines:
            receipt.update(policy | record_summary(lines, policy))
    if len(canonical_json(receipt)) + 1 > MAX_RECEIPT_BYTES:
        raise ValueError("mixture receipt-byte cap exceeded")
    return receipt, written_schedule


def _completed_mixture_cache(spec):
    from klab.corpus.admission_inspection_cache import InspectionCache
    from klab.corpus.completed_preparation import corpus_work_root

    cache = InspectionCache(corpus_work_root(spec.release_path.resolve()))
    cache.authority = {
        **cache.authority,
        "mixture": {
            name: sha256_file(Path(__file__).with_name(name))
            for name in (
                "mixture.py",
                "mixture_index.py",
                "mixture_pipeline.py",
                "mixture_schedule.py",
            )
        }
        | {"data/token_store.py": sha256_file(_TOKEN_STORE_SOURCE)},
    }
    if spec.additional_releases:
        cache.authority["mixture"]["retained_mixture.py"] = sha256_file(
            Path(__file__).with_name("retained_mixture.py")
        )
    if spec.sequence_order is not None:
        cache.authority["mixture"]["sequence_order.py"] = sha256_file(
            Path(__file__).with_name("sequence_order.py")
        )
        if spec.sequence_order.kind == "lexical":
            cache.authority["mixture"]["lexical_topics.py"] = sha256_file(
                Path(__file__).with_name("lexical_topics.py")
            )
        elif spec.sequence_order.kind in {"links", "entities"}:
            cache.authority["mixture"]["neighborhood_index.py"] = sha256_file(
                Path(__file__).with_name("neighborhood_index.py")
            )
        elif spec.sequence_order.kind == "semantic_knn":
            cache.authority["mixture"]["semantic_knn.py"] = sha256_file(
                Path(__file__).with_name("semantic_knn.py")
            )
    return cache


def _require_completed_mixture_storage(spec, output):
    cache = _completed_mixture_cache(spec)
    bound = [
        output,
        spec.family_inventory.resolve(),
        spec.tokenizer_config.resolve(),
        load_tokenizer_config(spec.tokenizer_config).output_dir.resolve(),
        *(item.release_path.resolve() for item in spec.additional_releases),
    ]
    if (
        cache.proofs is None
        or not cache.writable
        or any(not p.is_relative_to(cache.root) for p in bound)
    ):
        raise ValueError(
            "completed mixture requires existing trusted work-root completion storage"
        )


def _completed_mixture_request(spec, raw, output, manifest, tokenizer_sha):
    return {
        "declaration_sha256": hashlib.sha256(raw).hexdigest(),
        "release_id": manifest["release_id"],
        "tokenizer_sha256": tokenizer_sha,
        "release_path": str(spec.release_path.resolve()),
        "output": str(output.resolve()),
        "tokenizer_config": str(spec.tokenizer_config.resolve()),
        "family_inventory": str(spec.family_inventory.resolve()),
    }


def _completed_mixture_dependencies(spec, manifest):
    from klab.corpus.admission_inspection_cache import capture
    from klab.corpus.completed_preparation import (
        corpus_work_root,
        local_dependencies,
    )

    release = spec.release_path.resolve()
    additive_dependencies = []
    for item in spec.additional_releases:
        path = item.release_path.resolve()
        additive = verify_release(path)
        additive_dependencies.extend(
            [path, *local_dependencies(additive, work_root=corpus_work_root(path))]
        )
    return capture(
        [
            spec.family_inventory,
            spec.tokenizer_config,
            load_tokenizer_config(spec.tokenizer_config).output_dir,
            release,
            *local_dependencies(manifest, work_root=corpus_work_root(release)),
            *additive_dependencies,
        ]
    )


def _is_completed_mixture(receipt):
    completed = receipt.get("completed_preparation")
    return (
        isinstance(completed, dict)
        and completed.get("policy") == "completed_local_preparation"
    )


def _native_mixture_request(
    spec, raw, output, release_id, tokenizer_sha, *, family_sha256=None
):
    return {
        "declaration_sha256": hashlib.sha256(raw).hexdigest(),
        "release_id": release_id,
        "release_manifest_sha256": sha256_file(spec.release_path / "manifest.json"),
        "family_inventory_sha256": family_sha256
        or inventory_digest(spec.family_inventory),
        "tokenizer_sha256": tokenizer_sha,
        "output": str(output),
    }


def _early_assembly(spec, raw, output, release):
    """Name this request's checkpoint directory and refuse a conflicting one now.

    Uses only what is cheap to read (declaration, manifest, inventory and
    tokenizer bytes). Verification later confirms the tokenizer digest it
    assumed here.
    """
    from klab.corpus.mixture_pipeline import claim_assembly

    tokenizer_sha = sha256_file(
        load_tokenizer_config(spec.tokenizer_config).output_dir / "tokenizer.json"
    )
    # The manifest digest already determines the release id.
    request = _native_mixture_request(spec, raw, output, None, tokenizer_sha)
    del request["release_id"]
    return claim_assembly(output, request), tokenizer_sha


def _native_mixture_completion(
    spec, raw, output, manifest, tokenizer_sha, *, family_sha256=None
):
    from klab.corpus.admission_inspection_cache import InspectionCache
    from klab.verification_proofs import ProofStore
    from klab.verifier_authority import scoped_authority

    # Native artifact verification owns its key beside the work, without a
    # writable user configuration directory or any supervisor dependency.
    proofs = ProofStore(output.parent)
    proofs.config_root = output.parent / "cache" / "native-mixture-identity"
    proofs.key_path = proofs.config_root / "klab" / "verification-key-v1"
    cache = InspectionCache(output.parent, proof_store=proofs)
    # Keyed on the modules that tokenize, mix and write a mixture, not on the
    # whole corpus package: unrelated Lab changes keep a completed mixture valid.
    cache.authority = {**cache.authority, "corpus": scoped_authority("native_mixture")}
    request = _native_mixture_request(
        spec,
        raw,
        output,
        manifest["release_id"],
        tokenizer_sha,
        family_sha256=family_sha256,
    )
    return cache, request


def _mixture_completion(
    spec, raw, output, manifest, tokenizer_sha, receipt, *, family_sha256=None
):
    if _is_completed_mixture(receipt):
        from klab.corpus.completed_preparation import local_scope

        if local_scope(manifest) is None:
            raise ValueError(
                "completed mixture has no matching local preparation scope"
            )
        return (
            _completed_mixture_cache(spec),
            "completed-mixture",
            _completed_mixture_request(spec, raw, output, manifest, tokenizer_sha),
        )
    cache, request = _native_mixture_completion(
        spec, raw, output, manifest, tokenizer_sha, family_sha256=family_sha256
    )
    return cache, "native-mixture", request


def _mixture_completion_payload(artifact, receipt, cache, *, observed=None):
    from klab.corpus.admission_inspection_cache import capture

    members = capture([artifact])[str(artifact)]
    if observed is not None and members != observed[str(artifact)]:
        raise ValueError("mixture output changed before completion")
    if not (
        cache.proofs is not None
        and artifact.is_dir()
        and all(cache.proofs.trusted(artifact / row[0]) for row in members)
    ):
        return None
    # Atomic rename can change directory ctime. The directory inode and
    # every member's full generation must survive the move.
    return {
        "receipt_sha256": canonical_digest(receipt),
        "members": [members[0][:-1], *members[1:]],
    }


def _seal_mixture(
    spec,
    raw,
    output,
    manifest,
    tokenizer_sha,
    receipt,
    *,
    staging=None,
    assembly=None,
    output_dependencies=None,
):
    from klab.corpus.admission_inspection_cache import capture, unchanged

    artifact = output if staging is None else staging
    observed = (
        capture([artifact]) if output_dependencies is None else output_dependencies
    )
    cache, kind, request = _mixture_completion(
        spec, raw, output, manifest, tokenizer_sha, receipt
    )
    if kind == "native-mixture" and (
        request["family_inventory_sha256"] != receipt["family_inventory_sha256"]
    ):
        raise ValueError("family inventory changed before mixture receipt publication")
    dependencies = (
        _completed_mixture_dependencies(spec, manifest)
        if kind == "completed-mixture"
        else {}
    )
    payload = _mixture_completion_payload(artifact, receipt, cache, observed=observed)
    if payload is not None:
        completion = {"output": payload}
        if assembly is not None:
            info = assembly.stat()
            completion["assembly"] = [assembly.name, info.st_dev, info.st_ino]
        cache.publish(kind, request, completion, dependencies, limit=MAX_RECEIPT_BYTES)
        unchanged(observed)
    if payload is None or not cache.writable:
        echo = current_settings().echo
        if echo is not None:
            print(f"mixture: completion receipt unavailable for {output}", file=echo)


def verify_mixture(
    declaration: Path, output: Path, *, audit: bool = False, reseal: bool = False
) -> dict:
    """Authenticate completed execution; replay only for an explicit audit."""
    return _verify_or_reseal(declaration, output, audit=audit, reseal=reseal)[0]


def inspect_mixture_transfer(
    declaration: Path, output: Path, *, audit: bool = False, reseal: bool = False
) -> tuple[dict, dict]:
    """Inspect which physical token ranges an authenticated mixture uses."""
    from klab.corpus.mixture_transfer import plan_transfer

    receipt, schedule = _verify_or_reseal(
        declaration, output, audit=audit, reseal=reseal
    )
    if schedule is None:
        raise ValueError("transfer inspection requires a reference mixture schedule")
    return receipt, plan_transfer(schedule)


def inspect_mixture_neighborhood(
    declaration, output, key, *, kind, after=None, limit=20
):
    """Page over verified evidence using the signed mixture receipt as authority."""
    from klab.corpus.neighborhood_index import open_neighborhood_index

    with _verification_operation():
        raw = declaration.read_bytes()
        spec = MixtureDeclaration.model_validate(yaml.safe_load(raw))
        if (
            kind not in {"links", "entities"}
            or spec.sequence_order is None
            or spec.sequence_order.kind != kind
        ):
            raise ValueError(f"{kind} inspection requires a matching ordered mixture")
        index_field = "link_index" if kind == "links" else "entity_index"
        output = output.resolve()
        receipt = _read_mixture_receipt(output)
        release = _verified_members(spec.release_path.resolve())
        _, tokenizer_sha = _tokenizer(spec, release)
        _authenticate_mixture_receipt(
            spec,
            raw,
            output,
            release.manifest,
            tokenizer_sha,
            receipt,
            # Locate the signed receipt by its claimed digest, then require equality.
            # The index independently checks the inventory generation or hashes it.
            family_sha256=receipt["family_inventory_sha256"],
        )
        with open_neighborhood_index(spec, receipt) as index:
            if receipt["sequence_order"][index_field] != index.receipt:
                raise ValueError(
                    "neighborhood index differs from the authenticated mixture receipt"
                )
            return {
                "release_id": receipt["release_id"],
                index_field: index.receipt,
                **index.page(key, after=after, limit=limit),
            }


def _verify_or_reseal(
    declaration: Path, output: Path, *, audit: bool, reseal: bool
) -> tuple[dict, VerifiedSchedule | None]:
    if audit and reseal:
        raise ValueError("--audit replays the mixture; --reseal never does")
    # One operation, so the release and export are authenticated once, however
    # many of the checks below reach for them.
    with _verification_operation():
        if reseal:
            return _reseal_mixture(declaration, output.resolve())
        return _verify_mixture(declaration, output, audit=audit)


def mixture_train_file(receipt: dict) -> str:
    return TRAIN_SCHEDULE if "token_schedule" in receipt else TRAIN_TOKENS


def _reference_schedule(
    spec, output, receipt, tokenizer, tokenizer_sha, *, memo=None, cache_output=None
):
    reference = spec.token_output == "references"
    if (
        reference != ("token_schedule" in receipt)
        or reference == ("train_tokens_sha256" in receipt)
        or receipt["tokenizer_sha256"] != tokenizer_sha
    ):
        raise ValueError("mixture token storage differs from declaration")
    if not reference:
        return None
    schedule = verify_schedule(
        output,
        spec.referenced_cache_root(output if cache_output is None else cache_output),
        receipt,
        tokenizer.token_to_id("<eos>"),
        memo=memo,
    )
    if schedule.token_dtype.name != spec.segment_dtype:
        raise ValueError("mixture segment encoding differs from the declaration")
    return schedule


def _replay_sequence_order(spec, raw, receipt, output, *, audit_base):
    with tempfile.TemporaryDirectory(
        prefix=".verify-sequence-order-", dir=output.parent
    ) as path:
        expected, base = _sequence_order_result(
            spec, raw, Path(path), audit_base=audit_base
        )
    if receipt != expected:
        raise ValueError("ordered mixture differs from its verified base selection")
    return {
        (file.path, file.fingerprint): file for file in (*base.tokens, *base.indexes)
    }


_DIGEST_CHUNK = 16 * 1024 * 1024


def _reseal_mixture(
    declaration: Path, output: Path
) -> tuple[dict, VerifiedSchedule | None]:
    """Re-record completion for an output a builder already sealed, without replay.

    Proves the files are byte-identical to the receipt and that the receipt
    matches this declaration, release and tokenizer. It does not re-derive the
    schedule: only --audit shows the receipt follows from the inputs.
    """
    from klab.corpus.admission_inspection_cache import capture

    checked_output = capture([output])
    with (output / "receipt.json").open("rb") as stream:
        raw_receipt = stream.read(MAX_RECEIPT_BYTES + 1)
    if len(raw_receipt) > MAX_RECEIPT_BYTES:
        raise ValueError("mixture receipt-byte cap exceeded")
    receipt = json.loads(raw_receipt)
    raw = declaration.read_bytes()
    spec = MixtureDeclaration.model_validate(yaml.safe_load(raw))
    release = _verified_members(spec.release_path.resolve())
    manifest = release.manifest
    tokenizer, tokenizer_sha = _tokenizer(spec, release)
    expected = {
        "schema_version": 2,
        "declaration_sha256": hashlib.sha256(raw).hexdigest(),
        "release_manifest_sha256": sha256_file(spec.release_path / "manifest.json"),
        "tokenizer_sha256": tokenizer_sha,
        "seed": spec.seed,
        "requested_target_quotas": spec.target_quotas,
        "max_exposures": spec.max_exposures,
        "train_tokens_format": "int32-le",
        "order_policy": spec.order_policy,
    }
    if not spec.additional_releases:
        expected |= {
            "release_id": manifest["release_id"],
            "family_inventory_sha256": inventory_digest(spec.family_inventory),
        }
    if any(receipt.get(key) != value for key, value in expected.items()):
        raise ValueError("mixture receipt does not match this declaration and release")
    actual = receipt["actual_target_tokens"]
    if (
        set(actual) != set(spec.target_quotas)
        or receipt["quota_shortfalls"]
        != {s: spec.target_quotas[s] - actual[s] for s in spec.target_quotas}
        or sum(receipt["source_target_tokens"].values()) != sum(actual.values())
        or any(
            receipt["unique_target_positions"][s] > actual[s]
            for s in spec.target_quotas
        )
        or receipt["train_tokens_bytes"] != 4 * sum(actual.values())
    ):
        raise ValueError("mixture receipt counts are not self-consistent")
    from concurrent.futures import ThreadPoolExecutor

    if (output / TRAIN_RECORDS).stat().st_size != receipt["train_records_bytes"]:
        raise ValueError("mixture token export digest mismatch")
    memo = (
        _replay_sequence_order(spec, raw, receipt, output, audit_base=False)
        if spec.sequence_order
        else None
    )
    schedule = _reference_schedule(
        spec, output, receipt, tokenizer, tokenizer_sha, memo=memo
    )
    if schedule is not None:
        schedule.validate_counts(_verified_record_lengths(output, receipt))
        schedule.require_unchanged()
    else:
        if (output / TRAIN_TOKENS).stat().st_size != receipt["train_tokens_bytes"]:
            raise ValueError("mixture token export digest mismatch")
        with ThreadPoolExecutor(2) as pool:
            tokens = pool.submit(sha256_file, output / TRAIN_TOKENS, _DIGEST_CHUNK)
            _verify_records(output, receipt)
            if tokens.result() != receipt["train_tokens_sha256"]:
                raise ValueError("mixture token export digest mismatch")
    _seal_mixture(
        spec,
        raw,
        output,
        manifest,
        tokenizer_sha,
        receipt,
        output_dependencies=checked_output,
    )
    return receipt, schedule


def _read_mixture_receipt(output):
    with (output / "receipt.json").open("rb") as stream:
        raw = stream.read(MAX_RECEIPT_BYTES + 1)
    if len(raw) > MAX_RECEIPT_BYTES:
        raise ValueError("mixture receipt-byte cap exceeded")
    return json.loads(raw)


def _authenticate_mixture_receipt(
    spec,
    raw,
    output,
    manifest,
    tokenizer_sha,
    receipt,
    *,
    family_sha256=None,
    artifact=None,
):
    cache, kind, request = _mixture_completion(
        spec, raw, output, manifest, tokenizer_sha, receipt, family_sha256=family_sha256
    )
    cached = cache.load(kind, request, limit=MAX_RECEIPT_BYTES)
    if cached is not None:
        payload = _mixture_completion_payload(
            output if artifact is None else artifact, receipt, cache
        )
        if payload is not None and cached[0].get("output") == payload:
            return cached[0]
    if artifact is not None:
        return False
    if kind == "completed-mixture":
        raise ValueError(
            "completed native mixture evidence unavailable; no automatic schedule replay"
        )
    raise ValueError(
        "native mixture completion unavailable or changed; run verify-mixture --reseal (cheap) or --audit (full replay)"
    )


def _verify_mixture_bytes(output, receipt, *, check_records=True):
    if (
        "token_schedule" not in receipt
        and sha256_file(output / TRAIN_TOKENS) != receipt["train_tokens_sha256"]
    ) or (output / TRAIN_RECORDS).stat().st_size != receipt["train_records_bytes"]:
        raise ValueError("mixture token export digest mismatch")
    if check_records:
        _verify_records(output, receipt)


def _verify_mixture(
    declaration: Path, output: Path, *, audit: bool, finish_rename=False
):
    from klab.corpus.admission_inspection_cache import capture

    output = output.resolve()
    checked_output = capture([output]) if audit else None
    receipt = _read_mixture_receipt(output)
    if receipt.get("schema_version") != 2:
        raise ValueError("mixture token export digest mismatch")
    raw = declaration.read_bytes()
    spec = MixtureDeclaration.model_validate(yaml.safe_load(raw))
    _verify_interval_source(spec)
    # Routine verification authenticates the exact output generation below.
    # Cold verification and schedule replay still check the original bytes.
    if audit or current_settings().verification_mode == "cold":
        # A reference selection replay validates records alongside its ranges.
        replay_checks_records = (
            audit and not spec.sequence_order and "token_schedule" in receipt
        )
        _verify_mixture_bytes(output, receipt, check_records=not replay_checks_records)
    release = _verified_members(spec.release_path.resolve())
    manifest = release.manifest
    tokenizer, tokenizer_sha = _tokenizer(spec, release)
    if not audit:
        completion = _authenticate_mixture_receipt(
            spec, raw, output, manifest, tokenizer_sha, receipt
        )
        schedule = _reference_schedule(spec, output, receipt, tokenizer, tokenizer_sha)
        if finish_rename:
            _finish_mixture_rename(output, completion)
        return receipt, schedule
    if spec.sequence_order:
        memo = _replay_sequence_order(spec, raw, receipt, output, audit_base=True)
        schedule = _reference_schedule(
            spec, output, receipt, tokenizer, tokenizer_sha, memo=memo
        )
    else:
        schedule = _reference_schedule(spec, output, receipt, tokenizer, tokenizer_sha)
        _replay_selection(declaration, output, receipt, schedule)
    # Explicit audit can recover an unsigned/legacy output without replacing it.
    _seal_mixture(
        spec,
        raw,
        output,
        manifest,
        tokenizer_sha,
        receipt,
        output_dependencies=checked_output,
    )
    return receipt, schedule


def _replay_selection(declaration, output, receipt, schedule):
    with tempfile.TemporaryDirectory(
        prefix=".verify-mixture-", dir=output.parent
    ) as temp:
        with _verification_operation():
            replay = _materialize_mixture(
                declaration, Path(temp) / "replay", reuse_tokens=False
            )
        comparison = receipt
        if schedule is not None:
            digest = hashlib.sha256()
            for block in schedule.blocks(
                _DIGEST_CHUNK,
                lengths=_verified_record_lengths(output, receipt),
            ):
                digest.update(block)
            comparison = {
                key: value for key, value in receipt.items() if key != "token_schedule"
            }
            comparison["train_tokens_sha256"] = digest.hexdigest()
        if replay != comparison:
            raise ValueError("mixture receipt differs from authenticated replay")


def verify_mixture_tokenizer_origin(
    declaration: Path, tokenizer_path: Path, vocab_size: int
) -> dict:
    """Verify only the fit-tokenizer closure, not a consumer's mixture schedule.

    An explicit tokenizer origin reuses the declaration's native fit/observation
    verification. It does not claim that the mixture itself was materialized or
    that a post-run observation is a historical output-digest attestation.
    """
    spec = MixtureDeclaration.model_validate(yaml.safe_load(declaration.read_bytes()))
    release = spec.release_path.resolve()
    fit = load_tokenizer_config(spec.tokenizer_config)
    if (
        tokenizer_path.resolve() != (fit.output_dir / "tokenizer.json").resolve()
        or vocab_size != fit.vocab_size
    ):
        raise ValueError("tokenizer origin path or vocabulary mismatch")
    with _verification_operation():
        _, digest = _tokenizer(spec, _verified_members(release))
    result = json.loads(
        tokenizer_path.with_name("tokenizer_manifest.json").read_bytes()
    )
    if result["sha256"] != digest:
        raise ValueError("tokenizer origin digest mismatch")
    return result


def verify_mixture_dataset(
    dataset: DatasetConfig, tokenizer_path: Path, vocab_size: int
) -> dict:
    """Bind a token-ID consumer to the replayed mix and its fit tokenizer."""
    return verified_mixture_dataset(dataset, tokenizer_path, vocab_size)[0]


def verified_mixture_dataset(
    dataset: DatasetConfig, tokenizer_path: Path, vocab_size: int
):
    """Return the receipt and, for reference outputs, the checked range reader."""
    if (
        dataset.source != "local_token_mixture"
        or dataset.mixture_declaration_path is None
        or dataset.mixture_output_path is None
        or dataset.train_path is None
        or dataset.validation_path is None
    ):
        raise ValueError("complete local token-mixture dataset required")
    with _verification_operation():
        return _verify_mixture_dataset_members(dataset, tokenizer_path, vocab_size)


def _verify_mixture_dataset_members(
    dataset: DatasetConfig, tokenizer_path: Path, vocab_size: int
):
    spec = MixtureDeclaration.model_validate(
        yaml.safe_load(dataset.mixture_declaration_path.read_bytes())
    )
    fit_generation = (
        range_file_identity(spec.tokenizer_config)
        if spec.tokenizer_config.is_file()
        else None
    )
    fit = load_tokenizer_config(spec.tokenizer_config)
    fit_dataset = getattr(fit, "dataset", None)
    receipt, schedule = _verify_mixture(
        dataset.mixture_declaration_path, dataset.mixture_output_path, audit=False
    )
    if (
        fit_generation is not None
        and range_file_identity(spec.tokenizer_config) != fit_generation
    ):
        raise ValueError("tokenizer config changed while verifying mixture dataset")
    release = _verified_members(spec.release_path.resolve())
    validation = release.member("lm/validation.jsonl")
    if (
        dataset.train_path.resolve()
        != (dataset.mixture_output_path / mixture_train_file(receipt)).resolve()
        or dataset.validation_path.resolve() != validation.resolve()
        or dataset.revision != receipt["release_id"]
        or dataset.train_max_tokens != sum(receipt["actual_target_tokens"].values())
        or dataset.train_max_documents != receipt["records"]
        or tokenizer_path.resolve() != (fit.output_dir / "tokenizer.json").resolve()
        or vocab_size != fit.vocab_size
    ):
        raise ValueError("token mixture dataset or tokenizer identity mismatch")
    checked_export = (
        fit_generation is not None
        and fit_dataset is not None
        and fit_dataset.corpus_export_path is not None
        and fit_dataset.corpus_release_path is not None
        and fit_dataset.corpus_release_path.resolve() == release.root
        and fit_dataset.validation_path is not None
        and fit_dataset.validation_path.resolve() == validation.resolve()
    )
    if spec.tokenizer_observation is not None or checked_export:
        # verify_mixture has just checked the observed export and its generated
        # dataset for this release and held-out view. Carry its bounds forward.
        expected_license = fit.dataset.license
        records = fit.dataset.validation_max_documents
        token_budget = fit.dataset.validation_max_tokens
    else:
        from klab.corpus.export import verified_release_licenses, verified_split_stats

        settings = current_settings()
        records, rendered_bytes = verified_split_stats(
            release,
            "lm",
            "validation",
            settings.proof_store,
            settings.verification_mode,
        )
        token_budget = rendered_bytes + records + 1
        expected_license = verified_release_licenses(
            release, settings.proof_store, settings.verification_mode
        )
    if (
        dataset.license != expected_license
        or records != dataset.validation_max_documents
        or dataset.validation_max_tokens != token_budget
    ):
        raise ValueError("token mixture validation split count or budget mismatch")
    return receipt, schedule
