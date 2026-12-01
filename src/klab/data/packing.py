"""Immutable contiguous-EOS packing with optional causal byte-address arrays."""

from __future__ import annotations

import ctypes
import hashlib
import io
import json
import mmap
import os
import shutil
import sys
import tempfile
import time
from bisect import bisect_left
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing, contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from functools import lru_cache, partial, wraps
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from tokenizers import Tokenizer

from klab.canonical import canonical_json
from klab.config.data import DatasetConfig
from klab.config.models import RunConfig
from klab.corpus.export import authenticate_release_export
from klab.corpus.hash_checkpoints import CHECKPOINT_BYTES as MIXTURE_CHECKPOINT_BYTES
from klab.corpus.hash_checkpoints import checkpoint_backend
from klab.corpus.view_checkpoints import ViewOutput
from klab.data.byte_hash import table_address, token_bytes
from klab.data.conversations import (
    RenderedConversation,
    iter_preference_pairs,
    iter_rendered_conversations,
)
from klab.data.datasets import iter_documents, iter_local_text
from klab.data.encoding import (
    TOKENIZER_BATCH_DOCUMENTS,
    TOKENIZER_BATCH_SOURCE_BYTES,
    PreparationEncoder,
    validate_tokenizer_batch_limits,
)
from klab.data.local_sources import (
    LocalSources,
    SourceFile,
    audit_local_sources,
    require_isolated_splits,
)
from klab.data.preparation_chunks import (
    PreparationChunks,
    PreparedMixtureCheckpoint,
    published_array_proofs,
    record_prepared_publication,
    staged_prepared_publication,
)
from klab.data.preparation_telemetry import PreparationTelemetry
from klab.data.preparation_workers import (
    PreparationWorkers,
    collect_parallel_stream,
)
from klab.data.repeat_token import symbols as repeat_symbols
from klab.data.token_store import TokenStore
from klab.data.verification import (
    HashingWriter,
    VerifiedFile,
    VerifiedPreparedData,
    _receipt_from_proofs,
    _relocate_proofs,
    _verify_file_with_hasher,
    _written_file,
    required_arrays,
    required_prepared_members,
    verify_file,
)
from klab.host_capacity import run_ordered, sha_work_plan
from klab.progress import progress_phase
from klab.resource_envelope import (
    ResourceEnvelope,
    check_envelope,
    current_process_rss_bytes,
)
from klab.result_publication import sync_directory
from klab.safe_io import write_canonical_json
from klab.training import manifest as manifest_module
from klab.training.manifest import source_identity
from klab.verification_proofs import (
    ProofStore,
    VerificationMode,
    artifact_fingerprint,
    file_binding,
)
from klab.workdir import ensure_work_dir
from klab.workspace_cleanup import mark_prepared_cache, workspace_lock

if TYPE_CHECKING:
    from klab.bottleneck_observations import BottleneckObserver
    from klab.corpus.export import AuthenticatedExport
    from klab.corpus.hash_checkpoints import SemanticCheckpoint
    from klab.corpus.mixture_schedule import VerifiedSchedule
    from klab.data.mixture_batches import ReferencedTokenArray
    from klab.data.preparation_chunks import SplitChunks

PACKING_VERSION = "contiguous-eos-v6"
_MIXTURE_COPY_BYTES = 64 * 1024**2
_MIXTURE_RECORD_PLAN = "train-record-plan.npy"
_VALIDATION_CHECKPOINT_BYTES = 16 * 1024**2
_VALIDATION_CHECKPOINT_DOCUMENTS = 4096


@dataclass(frozen=True)
class PreparedData:
    root: Path
    train: np.ndarray | None
    validation: np.ndarray
    train_supervision: np.ndarray | None
    validation_supervision: np.ndarray | None
    train_byte_addresses: np.ndarray | None
    validation_byte_addresses: np.ndarray | None
    manifest: dict[str, object]
    receipt: VerifiedPreparedData
    mixture_schedule: VerifiedSchedule | None = None
    train_loss_weights: np.ndarray | None = None
    rho1_metadata: dict[str, object] | None = None
    train_role_ids: np.ndarray | None = None
    validation_role_ids: np.ndarray | None = None
    train_decision_index: np.ndarray | None = None
    train_decision_targets: np.ndarray | None = None
    validation_decision_index: np.ndarray | None = None
    validation_decision_targets: np.ndarray | None = None
    decision_option_tokens: tuple[int, ...] | None = None

    @property
    def train_tokens(self) -> int:
        return self.manifest["train"]["tokens"]

    @property
    def portable_schedule(self) -> VerifiedSchedule | None:
        from klab.corpus.mixture_schedule import PORTABLE_SEGMENTS

        if (
            self.mixture_schedule is not None
            and self.mixture_schedule.cache_root
            == self.root.resolve().parent / PORTABLE_SEGMENTS
        ):
            return self.mixture_schedule
        return None

    @contextmanager
    def open_train(self) -> Iterator[np.ndarray | ReferencedTokenArray]:
        """Open packed positions from the array or the authenticated segment view."""
        if self.train is not None:
            yield self.train
            return
        from klab.data.mixture_batches import ReferencedTokenArray

        assert self.mixture_schedule is not None
        reference = self.manifest["train_reference"]
        with ReferencedTokenArray(
            self.mixture_schedule,
            self.root / "train.records.jsonl",
            self.manifest["token_mixture"],
            seq_len=reference["seq_len"],
            bos=reference["bos"],
            pad=reference["pad"],
            verified_placement=True,
        ) as source:
            if len(source) != self.train_tokens:
                raise ValueError(
                    "reference training length differs from the prepared mixture"
                )
            yield source

    def verify_logical_train(self) -> None:
        """Authenticate a relocated stream against the prepared logical NPY digest."""
        writer = _LogicalTokenArray(self.train_tokens)
        step = _MIXTURE_COPY_BYTES // np.dtype(np.int32).itemsize
        with self.open_train() as source:
            for start in range(0, self.train_tokens, step):
                writer.append_array(
                    np.ascontiguousarray(source[start : start + step], dtype=np.int32)
                )
        if writer.metadata()["sha256"] != self.manifest["train"]["sha256"]:
            raise ValueError(
                "selected token projection changed the logical training stream"
            )


@dataclass(frozen=True)
class PreparedPrefix:
    """Explicitly pinned immutable parent for a whole-document token prefix.

    The parent must have the same preparation source fingerprint. A pin binds
    bytes; it does not establish equivalence between different producers.
    """

    root: Path
    manifest_sha256: str


@dataclass(frozen=True)
class PreparedAppend:
    """Same-producer parent for an authenticated fresh local_text tail."""

    root: Path
    manifest_sha256: str


def prepared_dataset_identity(dataset: DatasetConfig) -> dict[str, object]:
    """Dataset selection identity; verified content binds operational locations."""
    return {
        key: value
        for key, value in dataset.model_dump(mode="json").items()
        if key
        not in {
            "cache_dir",
            "train_path",
            "validation_path",
            "source_manifest_path",
            "corpus_release_path",
            "corpus_export_path",
            "mixture_declaration_path",
            "mixture_output_path",
        }
    }


def packing_identity(config: RunConfig) -> dict[str, object]:
    """Model and training settings that change the packed arrays."""
    return {
        "memory": config.model.memory,
        "memory_table_size": config.model.memory_table_size,
        "memory_ngram_size": config.model.memory_ngram_size,
        # Preference pairs are padded to rows of this many tokens.
        **(
            {"pair_row_tokens": config.training.seq_len}
            if config.dataset.source == "local_preference"
            else {}
        ),
        **(
            {"isolated_row_tokens": config.training.seq_len}
            if config.training.isolate_documents
            else {}
        ),
        **(
            {"mixture_row_tokens": config.training.seq_len}
            if config.dataset.source == "local_token_mixture"
            else {}
        ),
        **(
            {"mixture_prepared_storage": "references"}
            if getattr(config.training, "mixture_prepared_storage", "contiguous")
            == "references"
            else {}
        ),
    }


def preparation_source_identity(inventory: dict[str, str] | None = None) -> str:
    """Conservative reader/transform/packing fingerprint, not acquisition code.

    The snapshot writer publishes inputs. Coverage and the loader benchmark
    inspect prepared data. Snapshot verification and all preparation modules
    (including newly added ones) remain fail-closed.
    """
    config_modules = ("chat_template.py", "config/data.py", "config/schema.py")
    if inventory is None:
        root = Path(__file__).parents[1]
        paths = sorted((root / "data").glob("*.py"))
        paths.extend(root / name for name in config_modules)
        inventory = {str(path.relative_to(root)): _sha256(path) for path in paths}
    names = sorted(
        name
        for name in inventory
        if name.startswith("data/")
        and name.endswith(".py")
        and name.count("/") == 1
        and name
        not in {
            "data/snapshot_writer.py",
            "data/coverage.py",
            "data/loader_benchmark.py",
            "data/rho1.py",
        }
    )
    names.extend(config_modules)
    return hashlib.sha256(
        canonical_json([(name, inventory[name]) for name in names])
    ).hexdigest()


def prepared_source_matches(identity: dict, package_sha256: str) -> bool:
    """Match preparation semantics, retaining explicit package-bound artifacts."""
    recorded = identity["source_identity_sha256"]
    return recorded in {preparation_source_identity(), package_sha256}


def _sha256(path: Path) -> str:
    return manifest_module.sha256_file(path)


def canonical_tokenizer_sha256(tokenizer: Tokenizer) -> str:
    """Hash the complete tokenizer, not merely its vocabulary."""
    return hashlib.sha256(tokenizer.to_str().encode("utf-8")).hexdigest()


def supervision_requires_mask(manifest: dict[str, object]) -> bool:
    required_arrays(manifest)
    return manifest["supervision"]["kind"] == "token-loss-mask-v1"


def _verified_receipt(
    root: Path,
    manifest: dict[str, object],
    identity: dict[str, object],
    *,
    byte_enabled: bool,
    verification: str,
    receipt: VerifiedPreparedData | None,
    telemetry: PreparationTelemetry | None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
) -> VerifiedPreparedData:
    if (
        manifest.get("cache_identity") != identity
        or manifest.get("settings_sha256")
        != hashlib.sha256(canonical_json(identity)).hexdigest()
    ):
        raise ValueError("prepared cache identity mismatch")
    required = required_prepared_members(manifest)
    byte = manifest.get("byte_addressing")
    if (byte is not None) != byte_enabled:
        raise ValueError("prepared byte-address mode mismatch")
    if byte is not None and (
        byte.get("table_size") != identity["packing"]["memory_table_size"]
        or byte.get("ngram_size") != identity["packing"]["memory_ngram_size"]
    ):
        raise ValueError("prepared byte-address settings mismatch")
    if verification == "structural":
        if (
            not isinstance(receipt, VerifiedPreparedData)
            or receipt._seal is not _verification_seal()
            or receipt.root != root.resolve(strict=True)
            or receipt.manifest_sha256 != manifest.get("manifest_sha256")
        ):
            raise ValueError(
                "structural loading requires a matching in-process sealed receipt"
            )
        return _receipt_from_proofs(root, manifest, receipt.proofs)
    if verification != "deep":
        raise ValueError(f"unknown prepared verification mode: {verification}")

    if verification_mode == "verified_reuse" and manifest.get("source") in {
        "local_text",
        "local_token_mixture",
        "snapshot",
    }:
        proof_store = (
            published_array_proofs(root, manifest.get("manifest_sha256"), proof_store)
            or proof_store
        )

    def authenticate(name: str) -> tuple[str, VerifiedFile, float]:
        metadata, _, _ = required[name]
        started = time.monotonic()
        proof = _verify_file_with_hasher(
            root / name,
            expected_sha256=metadata.get("sha256"),
            hash_file=_sha256,
            proof_store=proof_store,
            verification_mode=verification_mode,
            binding=file_binding(
                root / name,
                metadata.get("sha256"),
                kind="prepared_array",
                closure={"metadata": metadata, "cache_identity": identity},
            ),
        )
        return name, proof, time.monotonic() - started

    # One full native SHA per independent member; never a chunk-tree digest.
    # Serial default retained until comparable storage profiling proves otherwise.
    proofs: dict[str, VerifiedFile] = {}
    for name, proof, elapsed in run_ordered(
        sorted(required), authenticate, plan=sha_work_plan()
    ):
        proofs[name] = proof
        if telemetry is not None:
            telemetry.add("deep_verification_hash_seconds", elapsed)
    return _receipt_from_proofs(root, manifest, proofs)


def _verification_seal() -> object:
    # No public unsigned receipt mint: the verification module owns this identity.
    from klab.data import verification

    return verification._SEAL


def load_prepared_data(
    root: Path,
    *,
    byte_enabled: bool,
    expected_identity: dict[str, object] | None = None,
    telemetry: PreparationTelemetry | None = None,
    verification: str = "deep",
    receipt: VerifiedPreparedData | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    mixture_schedule: VerifiedSchedule | None = None,
    dependency_proofs: Sequence[VerifiedFile] = (),
    require_portable_segments: bool = False,
) -> PreparedData:
    """Open a verified immutable cache or run-owned copy without reacquiring data."""
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict):
        raise TypeError(f"prepared-data manifest must be an object: {root}")
    identity = (
        expected_identity
        if expected_identity is not None
        else manifest.get("cache_identity")
    )
    train, validation = root / "train.npy", root / "validation.npy"
    train_supervision, validation_supervision = (
        root / "train_supervision.npy",
        root / "validation_supervision.npy",
    )
    train_byte, validation_byte = (
        root / "train_byte_addresses.npy",
        root / "validation_byte_addresses.npy",
    )
    if not isinstance(identity, dict):
        raise ValueError(f"prepared-data cache identity check failed: {root}")  # noqa: TRY004 - invalid serialized schema
    verified = _verified_receipt(
        root,
        manifest,
        identity,
        byte_enabled=byte_enabled,
        verification=verification,
        receipt=receipt,
        telemetry=telemetry,
        proof_store=proof_store,
        verification_mode=verification_mode,
    )
    has_supervision = supervision_requires_mask(manifest)
    reference = manifest.get("train_reference")
    if require_portable_segments and reference is None:
        raise ValueError(
            "offline reference training requires reference-only prepared data"
        )
    if reference is not None:
        from klab.corpus.mixture_projection import PROJECTION_MANIFEST, load_projection
        from klab.corpus.mixture_schedule import PORTABLE_SEGMENTS, verify_schedule
        from klab.corpus.release_verify import verification_settings

        mixture = manifest["token_mixture"]
        store = root.parent / PORTABLE_SEGMENTS
        if store.is_symlink():
            raise ValueError("unsafe portable token segment store")
        portable = store.exists()
        if (portable or require_portable_segments) and not store.is_dir():
            raise ValueError(
                "offline reference training requires bundled token segments"
            )
        if not portable:
            store = Path(reference["cache_root"])
        files = [*verified.proofs.values(), *dependency_proofs]
        if mixture_schedule is not None:
            files.extend((*mixture_schedule.tokens, *mixture_schedule.indexes))
        memo = {(file.path, file.fingerprint): file for file in files}
        with verification_settings(
            proof_store=proof_store, verification_mode=verification_mode
        ):
            marker = store / PROJECTION_MANIFEST
            if portable and (marker.exists() or marker.is_symlink()):
                mixture_schedule = load_projection(store, manifest, memo=memo)
            else:
                mixture_schedule = verify_schedule(
                    root,
                    store,
                    mixture,
                    mixture["token_schedule"]["eos"],
                    memo=memo,
                    portable=portable,
                )
    rho1_meta = manifest.get("rho1_loss_weights")
    train_loss_weights = (
        np.load(root / rho1_meta["filename"], mmap_mode="r", allow_pickle=False)
        if isinstance(rho1_meta, dict)
        else None
    )
    has_roles = isinstance(manifest.get("role_ids"), dict)
    train_role_ids = (
        np.load(root / "train_role_ids.npy", mmap_mode="r", allow_pickle=False)
        if has_roles
        else None
    )
    validation_role_ids = (
        np.load(root / "validation_role_ids.npy", mmap_mode="r", allow_pickle=False)
        if has_roles
        else None
    )
    decision_meta = manifest.get("decision_targets")
    has_decisions = isinstance(decision_meta, dict)
    data = PreparedData(
        root,
        np.load(train, mmap_mode="r", allow_pickle=False)
        if reference is None
        else None,
        np.load(validation, mmap_mode="r", allow_pickle=False),
        np.load(train_supervision, mmap_mode="r", allow_pickle=False)
        if has_supervision
        else None,
        np.load(validation_supervision, mmap_mode="r", allow_pickle=False)
        if has_supervision
        else None,
        np.load(train_byte, mmap_mode="r", allow_pickle=False)
        if byte_enabled
        else None,
        np.load(validation_byte, mmap_mode="r", allow_pickle=False)
        if byte_enabled
        else None,
        manifest,
        verified,
        mixture_schedule,
        train_loss_weights=train_loss_weights,
        rho1_metadata=rho1_meta if isinstance(rho1_meta, dict) else None,
        train_role_ids=train_role_ids,
        validation_role_ids=validation_role_ids,
        train_decision_index=(
            np.load(
                root / "train_decision_index.npy", mmap_mode="r", allow_pickle=False
            )
            if has_decisions
            else None
        ),
        train_decision_targets=(
            np.load(
                root / "train_decision_targets.npy", mmap_mode="r", allow_pickle=False
            )
            if has_decisions
            else None
        ),
        validation_decision_index=(
            np.load(
                root / "validation_decision_index.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            if has_decisions
            else None
        ),
        validation_decision_targets=(
            np.load(
                root / "validation_decision_targets.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            if has_decisions
            else None
        ),
        decision_option_tokens=(
            tuple(int(v) for v in decision_meta["option_token_ids"])
            if has_decisions
            else None
        ),
    )
    if mixture_schedule is not None and mixture_schedule.projection_files:
        from klab.corpus.mixture_projection import verify_projection_replay

        verify_projection_replay(
            data, proof_store=proof_store, verification_mode=verification_mode
        )
    return data


def _encoded_token_bytes(
    tokenizer: Tokenizer, ids: list[int], document: str
) -> list[bytes]:
    pieces = [token_bytes(tokenizer, token_id) for token_id in ids]
    if b"".join(pieces) != document.encode("utf-8"):
        raise ValueError("tokenizer token bytes do not reconstruct the source document")
    return pieces


def local_source_identity(
    config: DatasetConfig, *, export: AuthenticatedExport | None = None
) -> dict[str, str] | None:
    """Bind local inputs to their bytes or the export authenticated for this dataset."""
    sources = LocalSources.for_dataset(config)
    return sources.identity(export=export) if sources is not None else None


def _supervision_for_encoding(
    document: RenderedConversation | None,
    offsets: list[tuple[int, int]],
    token_count: int,
) -> list[bool]:
    if document is None or document.loss_mode == "all_tokens":
        return [True] * token_count
    spans = document.supervision_spans
    # A token crossing a role boundary cannot be partially supervised. Spans
    # include the assistant's leading separator space, but never role markers.
    return [
        any(
            start < end and span_start <= start and end <= span_end
            for span_start, span_end in spans
        )
        for start, end in offsets[:token_count]
    ]


def _source_documents(
    config: DatasetConfig,
    split: str,
    *,
    local_text_source_bytes: int | None = None,
    tokenizer: Tokenizer | None = None,
) -> Iterator[RenderedConversation]:
    if config.source == "local_chat":
        path = config.train_path if split == "train" else config.validation_path
        assert path is not None
        yield from iter_rendered_conversations(path, config.template)
        return
    documents = (
        iter_documents(config, split, tokenizer=tokenizer)
        if local_text_source_bytes is None
        else iter_documents(
            config,
            split,
            local_text_source_bytes=local_text_source_bytes,
            tokenizer=tokenizer,
        )
    )
    for text in documents:
        yield RenderedConversation(text, ((0, len(text)),), "all_tokens")


def _collect(
    config: DatasetConfig,
    tokenizer: Tokenizer,
    split: str,
    *,
    root: Path | None = None,
    proofs: dict[str, VerifiedFile] | None = None,
    byte_table_size: int | None = None,
    byte_ngram_size: int | None = None,
    frontier: SemanticCheckpoint | None = None,
    input_file: SourceFile | None = None,
    telemetry: PreparationTelemetry | None = None,
    role_ids_sink: list[np.ndarray] | None = None,
    isolate_seq_len: int | None = None,
    decisions_sink: dict[str, object] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, int]]:
    with ExitStack() as packing:
        max_documents = (
            config.train_max_documents
            if split == "train"
            else config.validation_max_documents
        )
        max_tokens = (
            config.train_max_tokens
            if split == "train"
            else config.validation_max_tokens
        )
        eos = tokenizer.token_to_id("<eos>")
        if eos is None:
            raise ValueError("tokenizer has no <eos> special token")
        pad: int | None = None
        if isolate_seq_len is not None:
            if frontier is not None or root is not None:
                raise ValueError(
                    "document isolation does not use streaming mixture frontiers"
                )
            pad = tokenizer.token_to_id("<pad>")
            if pad is None:
                raise ValueError("document isolation requires a <pad> special token")
        saved = {}
        if frontier is not None:
            assert (
                input_file is not None and root is not None and byte_table_size is None
            )
            stream = packing.enter_context(input_file.resolved.open("rb"))
            saved = frontier.open(stream)
            if (
                frontier.generation != input_file.generation
                or not input_file.unchanged()
            ):
                raise ValueError("mixture validation source changed after verification")
        positions = saved.get("positions", 0)
        arrays = saved.get("arrays", {})
        if root is None:
            values, supervision = [], []
        else:
            values = _mixture_spool(
                packing,
                root / f"{split}.npy",
                np.dtype(np.int32),
                None,
                frontier,
                arrays.get("ids"),
                positions,
                telemetry,
            )
            supervision = _mixture_spool(
                packing,
                root / f"{split}_supervision.npy",
                np.dtype(bool),
                None,
                frontier,
                arrays.get("mask"),
                positions,
                telemetry,
            )
        byte_addresses = (
            (
                []
                if root is None
                else _ArraySpool(
                    root / f"{split}_byte_addresses.npy", np.dtype(np.int32)
                )
            )
            if byte_table_size is not None
            else None
        )
        if isinstance(byte_addresses, _ArraySpool):
            packing.callback(byte_addresses.stream.close)
        stats = saved.get(
            "stats",
            {
                "acquired_documents": 0,
                "retained_documents": 0,
                "skipped_documents": 0,
                "truncated_documents": 0,
            },
        )
        reused_documents = stats["acquired_documents"]
        source_offset = saved.get("source_offset", 0)
        reused_offset = source_offset
        if frontier is not None:
            records = iter_local_text(
                input_file.resolved,
                source_bytes=TOKENIZER_BATCH_SOURCE_BYTES,
                offset=source_offset,
                number=reused_documents + 1,
                stream=stream,
            )
            documents = (
                (RenderedConversation(text, (), "all_tokens"), end)
                for text, end in records
            )
        else:
            documents = (
                (document, 0)
                for document in _source_documents(
                    config,
                    split,
                    local_text_source_bytes=TOKENIZER_BATCH_SOURCE_BYTES
                    if root is not None
                    else None,
                    tokenizer=tokenizer,
                )
            )
        if telemetry is not None and saved:
            telemetry.reused_input_bytes += reused_offset
            telemetry.shards[split] = {
                "reused_validation_documents": reused_documents,
                "reused_validation_source_bytes": reused_offset,
                "reused_validation_positions": positions,
            }
        checkpoint_io = (
            packing.enter_context(ThreadPoolExecutor(max_workers=1))
            if frontier is not None and frontier.writable
            else None
        )
        pending_checkpoint = None
        last_checkpoint = (reused_offset, reused_documents)
        source_wait_seconds = 0.0
        encoding_seconds = 0.0
        source_bytes = reused_source_bytes = saved.get("source_bytes", 0)
        encoded_tokens = reused_encoded_tokens = saved.get("encoded_tokens", 0)
        source_digest = _packing_digest(frontier, saved.get("source_hash"))
        started = time.monotonic()
        longest_isolated = 0
        with progress_phase(
            f"data_{split}_document_iteration_and_collection",
            completed_work=reused_documents,
            unit="documents",
            raw_counters={
                **stats,
                "source_bytes": source_bytes,
                "encoded_tokens": encoded_tokens,
                "reused_documents": reused_documents,
            },
        ) as progress:
            while (
                stats["acquired_documents"] < max_documents and len(values) < max_tokens
            ):
                if (
                    isolate_seq_len is not None
                    and len(values) + isolate_seq_len + 1 > max_tokens
                ):
                    break
                if (
                    checkpoint_io is not None
                    and frontier.writable
                    and (
                        source_offset - last_checkpoint[0]
                        >= _VALIDATION_CHECKPOINT_BYTES
                        or stats["acquired_documents"] - last_checkpoint[1]
                        >= _VALIDATION_CHECKPOINT_DOCUMENTS
                    )
                ):
                    if pending_checkpoint is not None:
                        pending_checkpoint.result()
                    output_state = {
                        "ids": values.checkpoint(),
                        "mask": supervision.checkpoint(),
                    }
                    if not last_checkpoint[0]:
                        sync_directory(root)
                    pending_checkpoint = checkpoint_io.submit(
                        _commit_mixture_packing,
                        frontier,
                        (values.stream.fileno(), supervision.stream.fileno()),
                        {
                            "source_offset": source_offset,
                            "stats": stats.copy(),
                            "positions": len(values),
                            "arrays": output_state,
                            "source_bytes": source_bytes,
                            "encoded_tokens": encoded_tokens,
                            "source_hash": {"hash": source_digest.checkpoint()},
                        },
                    )
                    last_checkpoint = (source_offset, stats["acquired_documents"])
                read_started = time.monotonic()
                try:
                    rendered, source_offset = next(documents)
                except StopIteration:
                    break
                finally:
                    source_wait_seconds += time.monotonic() - read_started
                stats["acquired_documents"] += 1
                document = rendered.text
                if not document:
                    stats["skipped_documents"] += 1
                    continue
                encoded_bytes = document.encode("utf-8")
                source_bytes += len(encoded_bytes)
                source_digest.update(encoded_bytes)
                source_digest.update(b"\0")
                encode_started = time.monotonic()
                raw_roles: list[int] | None = None
                base_supervision: list[bool] | None = None
                encoding_offsets: list[tuple[int, int]] | None = None
                if rendered.segments:
                    from klab.tools.protocol import encode_untrusted_literal

                    doc_ids: list[int] = []
                    doc_sup: list[bool] = []
                    doc_roles: list[int] = []
                    for seg in rendered.segments:
                        seg_ids = (
                            encode_untrusted_literal(tokenizer, seg.text)
                            if seg.untrusted_literal
                            else tokenizer.encode(
                                seg.text, add_special_tokens=False
                            ).ids
                        )
                        doc_ids.extend(seg_ids)
                        doc_sup.extend([seg.supervised] * len(seg_ids))
                        doc_roles.extend([seg.role_id] * len(seg_ids))
                    encoding_seconds += time.monotonic() - encode_started
                    raw_ids_for_bytes = doc_ids
                    base_supervision = doc_sup
                    raw_roles = doc_roles
                else:
                    encoding = tokenizer.encode(document, add_special_tokens=False)
                    encoding_seconds += time.monotonic() - encode_started
                    raw_ids_for_bytes = encoding.ids
                    encoding_offsets = encoding.offsets
                encoded_tokens += len(raw_ids_for_bytes)
                if isolate_seq_len is not None:
                    assert pad is not None
                    if pad in raw_ids_for_bytes:
                        raise ValueError(
                            f"{split}: an isolated document contains the <pad> token"
                        )
                    row_needed = len(raw_ids_for_bytes) + 1
                    longest_isolated = max(longest_isolated, row_needed)
                    if row_needed > isolate_seq_len:
                        continue
                    selected_count = len(raw_ids_for_bytes)
                    trailing_pads = isolate_seq_len - row_needed
                    doc_sup_selected = (
                        base_supervision[:selected_count]
                        if base_supervision is not None
                        else _supervision_for_encoding(
                            rendered, encoding_offsets or [], selected_count
                        )
                    )
                    supervise_eos = rendered.loss_mode == "all_tokens" or (
                        rendered.loss_mode == "assistant_only"
                        and bool(rendered.supervision_spans)
                    )
                    selected = [*raw_ids_for_bytes, eos, *([pad] * trailing_pads)]
                    selected_supervision = [
                        *doc_sup_selected,
                        supervise_eos,
                        *([False] * trailing_pads),
                    ]
                    selected_supervision[0] = False
                else:
                    remaining = max_tokens - len(values)
                    if remaining <= 1:
                        break
                    selected_count = min(len(raw_ids_for_bytes), remaining - 1)
                    trailing_pads = 0
                    doc_sup_selected = (
                        base_supervision[:selected_count]
                        if base_supervision is not None
                        else _supervision_for_encoding(
                            rendered, encoding_offsets or [], selected_count
                        )
                    )
                    supervise_eos = rendered.loss_mode == "all_tokens" or (
                        rendered.loss_mode == "assistant_only"
                        and selected_count == len(raw_ids_for_bytes)
                        and bool(rendered.supervision_spans)
                    )
                    selected = raw_ids_for_bytes[:selected_count] + [eos]
                    selected_supervision = [*doc_sup_selected, supervise_eos]
                    if selected_count < len(raw_ids_for_bytes):
                        stats["truncated_documents"] += 1
                if role_ids_sink is not None and raw_roles is not None:
                    eos_role = raw_roles[selected_count - 1] if selected_count else 0
                    role_ids_sink.append(
                        np.asarray(
                            [
                                *raw_roles[:selected_count],
                                eos_role,
                                *([0] * trailing_pads),
                            ],
                            dtype=np.uint8,
                        )
                    )
                if decisions_sink is not None:
                    if rendered.decision_target is not None:
                        decisions_sink["saw_decision_kl"] = True
                        if decisions_sink["option_token_ids"] is None:
                            from klab.decisions import decision_option_tokens

                            decisions_sink["option_token_ids"] = decision_option_tokens(
                                tokenizer, config.template
                            )
                        option_token_ids = decisions_sink["option_token_ids"]
                        sup_positions = [
                            idx for idx, flag in enumerate(selected_supervision) if flag
                        ]
                        if not sup_positions and selected_count < len(
                            raw_ids_for_bytes
                        ):
                            decisions_sink["index"].extend([-1] * len(selected))
                        else:
                            if (
                                len(sup_positions) != 1
                                or sup_positions[0] < 1
                                or selected[sup_positions[0]]
                                not in option_token_ids[: len(rendered.decision_target)]
                            ):
                                raise ValueError(
                                    "decision_kl conversation must supervise a single "
                                    "legal option token after a non-empty prompt"
                                )
                            pos = sup_positions[0]
                            row_id = len(decisions_sink["targets"])
                            decisions_sink["targets"].append(
                                [
                                    *rendered.decision_target,
                                    *([-1.0] * (26 - len(rendered.decision_target))),
                                    rendered.decision_weight,
                                ]
                            )
                            doc_idx = [-1] * len(selected)
                            doc_idx[pos] = row_id
                            decisions_sink["index"].extend(doc_idx)
                    else:
                        if any(selected_supervision):
                            decisions_sink["saw_other_supervised"] = True
                        decisions_sink["index"].extend([-1] * len(selected))
                if byte_addresses is not None:
                    assert byte_ngram_size is not None
                    prefix = bytearray()
                    for token_piece in _encoded_token_bytes(
                        tokenizer, raw_ids_for_bytes, document
                    )[:selected_count]:
                        prefix.extend(token_piece)
                        byte_addresses.append(
                            table_address(
                                bytes(prefix[-byte_ngram_size:]), byte_table_size
                            )
                        )
                    byte_addresses.append(0)
                    if trailing_pads:
                        byte_addresses.extend([0] * trailing_pads)
                values.extend(selected)
                supervision.extend(selected_supervision)
                stats["retained_documents"] += 1
                if stats["acquired_documents"] % 500 == 0:
                    progress.update(
                        completed_work=stats["acquired_documents"],
                        unit="documents",
                        raw_counters={
                            **stats,
                            "source_bytes": source_bytes,
                            "encoded_tokens": encoded_tokens,
                            "retained_tokens": len(values),
                        },
                    )
            if isolate_seq_len is not None:
                if longest_isolated > isolate_seq_len:
                    raise ValueError(
                        f"{split}: the longest isolated document needs "
                        f"{longest_isolated} tokens; raise training.seq_len from "
                        f"{isolate_seq_len} or remove the documents that do not fit"
                    )
                if values:
                    assert pad is not None
                    values.append(pad)
                    supervision.append(False)
                    if byte_addresses is not None:
                        byte_addresses.append(0)
                    if role_ids_sink is not None and role_ids_sink:
                        role_ids_sink.append(np.asarray([0], dtype=np.uint8))
                    if decisions_sink is not None:
                        decisions_sink["index"].append(-1)
            if pending_checkpoint is not None:
                pending_checkpoint.result()
            if frontier is not None and (
                not frontier.unchanged() or not input_file.unchanged()
            ):
                raise ValueError("mixture validation source changed during packing")
            elapsed = max(time.monotonic() - started, 1e-9)
            construction_seconds = max(
                0.0, elapsed - source_wait_seconds - encoding_seconds
            )
            progress.update(
                completed_work=stats["acquired_documents"],
                unit="documents",
                raw_counters={
                    **stats,
                    "source_bytes": source_bytes,
                    "encoded_tokens": encoded_tokens,
                    "source_content_sha256": source_digest.hexdigest(),
                    "encoded_tokens_per_second": (
                        encoded_tokens - reused_encoded_tokens
                    )
                    / max(encoding_seconds, 1e-9),
                    "construction_tokens_per_second": (len(values) - positions)
                    / max(construction_seconds, 1e-9),
                    "output_tokens": len(values),
                    "source_iteration_seconds": source_wait_seconds,
                    "tokenizer_encoding_seconds": encoding_seconds,
                    "python_array_construction_seconds": construction_seconds,
                    "documents_per_second": (
                        stats["acquired_documents"] - reused_documents
                    )
                    / elapsed,
                    "source_bytes_per_second": (source_bytes - reused_source_bytes)
                    / elapsed,
                    "output_tokens_per_second": (len(values) - positions) / elapsed,
                },
            )
        if root is not None:
            for spool in (values, supervision, byte_addresses):
                if spool is not None:
                    proof = spool.finish()
                    if proofs is not None:
                        proofs[spool.path.name] = proof
            return (
                np.load(values.path, mmap_mode="r", allow_pickle=False),
                np.load(supervision.path, mmap_mode="r", allow_pickle=False),
                None
                if byte_addresses is None
                else np.load(byte_addresses.path, mmap_mode="r", allow_pickle=False),
                stats,
            )
        return (
            np.asarray(values, dtype=np.int32),
            np.asarray(supervision, dtype=bool),
            None
            if byte_addresses is None
            else np.asarray(byte_addresses, dtype=np.int32),
            stats,
        )


def _collect_pairs(
    config: DatasetConfig, tokenizer: Tokenizer, split: str, seq_len: int
) -> tuple[np.ndarray, np.ndarray, None, dict[str, int]]:
    """Pack preference pairs as two padded rows each: chosen, then rejected.

    The stored loss mask covers the chosen reply only, so every next-token
    reader sees an ordinary assistant-only dataset. :class:`PairedBlockDataset`
    recovers the rejected reply's targets from the shared prompt length and the
    padding. A pair that does not fit in ``seq_len`` tokens is refused.
    """
    path = config.train_path if split == "train" else config.validation_path
    assert path is not None
    max_documents = (
        config.train_max_documents
        if split == "train"
        else config.validation_max_documents
    )
    max_tokens = (
        config.train_max_tokens if split == "train" else config.validation_max_tokens
    )
    eos, pad = tokenizer.token_to_id("<eos>"), tokenizer.token_to_id("<pad>")
    if eos is None or pad is None:
        raise ValueError("preference packing requires <eos> and <pad> tokens")
    values: list[int] = []
    supervision: list[bool] = []
    stats = {
        "acquired_documents": 0,
        "retained_documents": 0,
        "skipped_documents": 0,
        "truncated_documents": 0,
    }
    longest = 0
    for pair in iter_preference_pairs(path, config.template):
        if (
            stats["acquired_documents"] >= max_documents
            or len(values) + 2 * seq_len + 1 > max_tokens
        ):
            break
        stats["acquired_documents"] += 1
        rows = []
        for reply in (pair.chosen, pair.rejected):
            encoding = tokenizer.encode(pair.prompt + reply, add_special_tokens=False)
            # A token that straddles the prompt boundary belongs to the prompt.
            prompt_tokens = sum(
                start < len(pair.prompt) for start, _ in encoding.offsets
            )
            rows.append((encoding.ids, prompt_tokens))
        (chosen, prompt_tokens), (rejected, rejected_prompt_tokens) = rows
        if pad in chosen or pad in rejected:
            raise ValueError(f"{path}: a preference record contains the <pad> token")
        if (
            prompt_tokens == 0
            or prompt_tokens != rejected_prompt_tokens
            or chosen[:prompt_tokens] != rejected[:prompt_tokens]
            or prompt_tokens in {len(chosen), len(rejected)}
        ):
            raise ValueError(
                f"{path}: chosen and rejected replies do not share one tokenized "
                "prompt; end the chat template's generation prompt at a token boundary"
            )
        longest = max(longest, max(len(chosen), len(rejected)) + 1)
        if longest > seq_len:
            continue
        for index, ids in enumerate((chosen, rejected)):
            values.extend([*ids, eos, *([pad] * (seq_len - len(ids) - 1))])
            supervision.extend(
                index == 0 and prompt_tokens <= position <= len(ids)
                for position in range(seq_len)
            )
        stats["retained_documents"] += 1
    if longest > seq_len:
        # A preference over a truncated reply is a different preference, and
        # dropping pairs would change the dataset without saying so.
        raise ValueError(
            f"{path}: the longest preference pair needs {longest} tokens per "
            f"reply; raise training.seq_len from {seq_len} or remove the pairs "
            "that do not fit"
        )
    # The final row's last target position needs a following token.
    values.append(pad)
    supervision.append(False)
    return (
        np.asarray(values, dtype=np.int32),
        np.asarray(supervision, dtype=bool),
        None,
        stats,
    )


def _build_mixture_record_plan(path, receipt, seq_len):
    from array import array

    from klab.data.row_layout import packed_mixture_records

    records = receipt["records"]
    if (
        type(records) is not int
        or not 0 < records <= sum(receipt["actual_target_tokens"].values())
        or records > path.stat().st_size
    ):
        raise ValueError("token mixture record count differs from verified receipt")
    ends = np.empty(records, dtype=np.int64)
    gaps = array("q")
    scheduled = 0
    for ordinal, (count, gap) in enumerate(
        packed_mixture_records(path, receipt, seq_len)
    ):
        if ordinal >= records:
            raise ValueError("token mixture record count differs from verified receipt")
        if gap:
            gaps.extend((scheduled, gap))
        scheduled += count
        ends[ordinal] = scheduled
    return np.concatenate((ends, np.asarray(gaps, dtype=np.int64))) if gaps else ends


def _mixture_record_plan(path, receipt, seq_len, plan_file, checkpoint):
    if plan_file is None:
        return _build_mixture_record_plan(path, receipt, seq_len), False
    frontier = checkpoint.packing_frontier("train-records", path.resolve(strict=True))
    expected = {
        "records_sha256": receipt["train_records_sha256"],
        "records": receipt["records"],
        "row_layout": receipt.get("row_layout"),
        "seq_len": seq_len,
    }
    with path.open("rb") as stream:
        saved = frontier.open(stream)
        if (
            saved.get("layout") == expected
            and plan_file.is_file()
            and frontier.store.trusted(plan_file)
            and list(artifact_fingerprint(plan_file)[0]) == saved["generation"]
        ):
            plan = np.load(plan_file, allow_pickle=False)
            if (
                list(artifact_fingerprint(plan_file)[0]) != saved["generation"]
                or not frontier.unchanged()
            ):
                raise ValueError("mixture record plan changed during recovery")
            return plan, True
        plan = _build_mixture_record_plan(path, receipt, seq_len)
        if not frontier.unchanged():
            raise ValueError("mixture records changed during planning")
        if frontier.writable:
            plan_file.with_name(plan_file.stem + ".tmp.npy").unlink(missing_ok=True)
            proof = _atomic_array(plan_file, plan)
            sync_directory(plan_file.parent)
            if frontier.store.trusted(plan_file):
                frontier.commit(
                    {"layout": expected, "generation": [".", *proof.fingerprint]}
                )
    return plan, False


def collect_token_mixture(
    config: RunConfig,
    tokenizer: Tokenizer,
    receipt: dict[str, object],
    root: Path,
    *,
    proofs: dict[str, VerifiedFile] | None = None,
    schedule: VerifiedSchedule | None = None,
    store_train: bool = True,
    checkpoint: PreparedMixtureCheckpoint | None = None,
    telemetry: PreparationTelemetry | None = None,
) -> tuple[np.ndarray | _LogicalTokenArray, np.ndarray, dict[str, object]]:
    """Pack exact scheduled targets with BOS and masked block-end padding.

    The mixture stores its targets as raw int32 beside one small JSON row per
    record, so packing is a checked copy: no token is parsed from text. A
    ``document_start`` mixture also places masked filler, ending in EOS, so
    each long record starts at a training row.
    """
    dataset = config.dataset
    assert dataset.train_path is not None
    target_count = sum(receipt["actual_target_tokens"].values())
    seq_len = config.training.seq_len
    records = receipt["records"]
    bos = tokenizer.token_to_id("<bos>")
    eos = tokenizer.token_to_id("<eos>")
    pad = tokenizer.token_to_id("<pad>")
    if any(value is None for value in (bos, eos, pad)):
        raise ValueError("token mixture tokenizer requires BOS, EOS and PAD")
    if schedule is None and dataset.train_path.stat().st_size != 4 * target_count:
        raise ValueError("token mixture target count differs from verified receipt")
    if checkpoint is not None and _mixture_packing_members(target_count, store_train):
        frontier = checkpoint.packing_frontier("train", dataset.train_path)
    else:
        frontier = None
    plan_file = root / _MIXTURE_RECORD_PLAN if frontier is not None else None
    plan, reused_plan = _mixture_record_plan(
        dataset.train_path.with_name("train.records.jsonl"),
        receipt,
        seq_len,
        plan_file,
        checkpoint,
    )
    ends = plan[:records]
    gap_offsets, gap_lengths = plan[records:].reshape(-1, 2).T
    filler = int(gap_lengths.sum())
    padded_targets = -(-(target_count + filler) // seq_len) * seq_len
    if telemetry is not None and reused_plan:
        telemetry.shards.setdefault("train", {})["reused_mixture_records"] = records
    if schedule is not None and frontier is not None:
        from klab.corpus.mixture_schedule import open_verified_schedule_member

        source = open_verified_schedule_member(schedule.schedule)
    elif schedule is None:
        source = dataset.train_path.open("rb")
    else:
        source = nullcontext()

    with source as stream, ExitStack() as arrays:
        saved = frontier.open(stream) if frontier is not None else {}
        position = saved.get("targets", 0)
        record = int(np.searchsorted(ends, position, side="right"))
        if not 0 <= position <= target_count or (
            schedule is not None and position and position != ends[record - 1]
        ):
            raise ValueError("invalid prepared mixture checkpoint cursor")
        progress = arrays.enter_context(
            progress_phase(
                "data_mixture_packing",
                completed_work=position,
                total_work=target_count,
                unit="targets",
                raw_counters={"reused_mixture_targets": position},
            )
        )
        packed = (
            1 + position + int(gap_lengths[: bisect_left(gap_offsets, position)].sum())
        )
        restored = saved.get("arrays", {})
        ids_state = restored.get("ids")
        mask_state = restored.get("mask")
        if store_train:
            ids = _mixture_spool(
                arrays,
                root / "train.npy",
                np.dtype(np.int32),
                padded_targets + 1,
                frontier,
                ids_state,
                packed,
                telemetry,
            )
        else:
            ids = _LogicalTokenArray(
                padded_targets + 1,
                digest=_packing_digest(frontier, ids_state),
                saved_size=ids_state["hash"]["size"] if saved else 0,
                written=packed if saved else 0,
            )
        mask = _mixture_spool(
            arrays,
            root / "train_supervision.npy",
            np.dtype(bool),
            padded_targets + 1,
            frontier,
            mask_state,
            packed,
            telemetry,
        )
        spools = (ids, mask) if store_train else (mask,)
        if telemetry is not None and saved:
            telemetry.shards.setdefault("train", {}).update(
                reused_mixture_targets=position,
                mixture_targets_to_pack=target_count - position,
            )
        if not saved:
            ids.append([bos])
            mask.append([False])
        token_digest = _packing_digest(frontier, saved.get("input_hash"))
        if schedule is None:
            stream.seek(4 * position)
            blocks = iter(lambda: stream.read(_MIXTURE_COPY_BYTES), b"")
        else:
            blocks = arrays.enter_context(
                closing(
                    schedule.blocks(
                        _MIXTURE_COPY_BYTES,
                        lengths=np.diff(ends[record:], prepend=position),
                        start_record=record,
                        checkpoint_safe=frontier is not None,
                    )
                )
            )
        checkpoint_io = (
            arrays.enter_context(ThreadPoolExecutor(max_workers=1))
            if frontier is not None and frontier.writable
            else None
        )
        pending_checkpoint = None
        last_checkpoint = position
        for block in blocks:
            if schedule is None:
                token_digest.update(block)
            values = np.frombuffer(block, dtype="<i4")
            # Every record ends inside exactly one block, at its EOS.
            last = int(np.searchsorted(ends, position + len(values), side="right"))
            if (
                int(values.min()) < 0
                or int(values.max()) >= config.model.vocab_size
                or np.any(values[ends[record:last] - 1 - position] != eos)
            ):
                raise ValueError("invalid token mixture target row")
            values = np.ascontiguousarray(values, dtype=np.int32)
            first = bisect_left(gap_offsets, position)
            stop = bisect_left(gap_offsets, position + len(values), lo=first)
            cuts = [
                (gap_offsets[index] - position, gap_lengths[index])
                for index in range(first, stop)
            ]
            cursor = 0
            for cut, gap in [*cuts, (len(values), 0)]:
                if cut > cursor:
                    if (
                        cursor == 0
                        and cut == len(values)
                        and isinstance(block, bytes)
                        and values.dtype == np.dtype("<i4")
                    ):
                        ids.append_bytes(block)
                    else:
                        ids.append_array(values[cursor:cut])
                    mask.append_bytes(b"\x01" * int(cut - cursor))
                if gap:
                    # Masked filler; its final EOS is the context a row-start
                    # document is read after, as in a contiguous stream.
                    ids.append([pad] * (gap - 1) + [eos])
                    mask.append([False] * gap)
                cursor = cut
            position += len(values)
            record = last
            progress.update(completed_work=position, emit=False)
            if (
                checkpoint_io is not None
                and frontier.writable
                and position < target_count
                and 4 * (position - last_checkpoint) >= MIXTURE_CHECKPOINT_BYTES
            ):
                if pending_checkpoint is not None:
                    pending_checkpoint.result()
                output_state = {"ids": ids.checkpoint(), "mask": mask.checkpoint()}
                if not last_checkpoint:
                    sync_directory(root)
                pending_checkpoint = checkpoint_io.submit(
                    _commit_mixture_packing,
                    frontier,
                    tuple(spool.stream.fileno() for spool in spools),
                    {
                        "targets": position,
                        "arrays": output_state,
                        "input_hash": {"hash": token_digest.checkpoint()}
                        if schedule is None
                        else None,
                    },
                )
                last_checkpoint = position
        if pending_checkpoint is not None:
            pending_checkpoint.result()
        if position != target_count or (
            schedule is None
            and token_digest.hexdigest() != receipt["train_tokens_sha256"]
        ):
            raise ValueError("token mixture target count differs from verified receipt")
        if frontier is not None and not frontier.unchanged():
            raise ValueError("token mixture packing input changed")
        remaining_padding = padded_targets - target_count - filler
        while remaining_padding:
            count = min(remaining_padding, 65_536)
            ids.append([pad] * count)
            mask.append([False] * count)
            remaining_padding -= count
        for spool in spools:
            proof = spool.finish()
            if proofs is not None:
                proofs[spool.path.name] = proof
        if plan_file is not None:
            plan_file.unlink(missing_ok=True)
    stats = {
        "acquired_documents": records,
        "retained_documents": records,
        "skipped_documents": 0,
        "truncated_documents": 0,
        "scheduled_target_positions": target_count,
        "supervised_target_positions": target_count,
        "supervised_target_positions_by_stratum": receipt["actual_target_tokens"],
        "masked_padding_positions": padded_targets - target_count,
    }
    return (
        np.load(root / "train.npy", mmap_mode="r", allow_pickle=False)
        if store_train
        else ids,
        np.load(root / "train_supervision.npy", mmap_mode="r", allow_pickle=False),
        stats,
    )


def _mixture_packing_members(targets: int, store_train: bool) -> tuple[str, ...]:
    if 4 * targets <= MIXTURE_CHECKPOINT_BYTES or checkpoint_backend() is None:
        return ()
    members = ("train.npy",) if store_train else ()
    return (*members, "train_supervision.npy", _MIXTURE_RECORD_PLAN)


def _validation_packing_members(
    config: DatasetConfig, source: SourceFile
) -> tuple[str, ...]:
    if checkpoint_backend() is None or (
        config.validation_max_documents <= _VALIDATION_CHECKPOINT_DOCUMENTS
        and source.generation[0][4] <= _VALIDATION_CHECKPOINT_BYTES
    ):
        return ()
    return ("validation.npy", "validation_supervision.npy")


def _commit_mixture_packing(
    frontier: SemanticCheckpoint, descriptors: tuple[int, ...], state: dict
) -> None:
    # The producer flushed the prefix before submitting it. Further appends
    # can change its generation but cannot invalidate the durable byte prefix.
    for descriptor in descriptors:
        os.fsync(descriptor)
    frontier.commit(state)


class _ResumableDigest:
    def __init__(self, frontier: SemanticCheckpoint, state: dict | None = None):
        self.frontier = frontier
        self.native = frontier.sha256(state)

    def update(self, raw: bytes | memoryview) -> None:
        # The native backend accepts bytes directly and buffers small writes.
        self.native.update(bytes(raw) if len(raw) >= 1024**2 else raw)

    def checkpoint(self) -> dict:
        return self.native.checkpoint()

    def hexdigest(self) -> str:
        return self.frontier.sha256(self.checkpoint()).hexdigest()


def _packing_digest(frontier: SemanticCheckpoint | None, saved: dict | None):
    if frontier is None:
        return hashlib.sha256()
    return _ResumableDigest(frontier, saved["hash"] if saved is not None else None)


def _mixture_spool(
    stack: ExitStack,
    path: Path,
    dtype: np.dtype,
    positions: int | None,
    frontier: SemanticCheckpoint | None,
    saved: dict | None,
    count: int,
    telemetry: PreparationTelemetry | None,
) -> _ArraySpool:
    if frontier is not None and saved is None:
        # Only names in the checked, private preparation directory can exist.
        path.unlink(missing_ok=True)
        path.with_name(path.stem + ".tmp.npy").unlink(missing_ok=True)
    spool = _ArraySpool(
        path,
        dtype,
        telemetry if saved is not None else None,
        positions=positions,
        digest=_packing_digest(frontier, saved) if frontier is not None else None,
        saved=saved,
        count=count if saved is not None else 0,
    )
    stack.callback(spool.stream.close)
    return spool


def _npy_header(stream, dtype: np.dtype, tokens: int) -> None:
    np.lib.format.write_array_header_1_0(
        stream,
        {
            "descr": np.lib.format.dtype_to_descr(dtype),
            "fortran_order": False,
            "shape": (tokens,),
        },
    )


class _LogicalTokenArray:
    """Compute the exact logical NPY digest without writing token payloads."""

    def __init__(self, positions: int, *, digest=None, saved_size=0, written=0):
        self.positions = positions
        self.digest = hashlib.sha256() if digest is None else digest
        self.size = saved_size
        self.written = written
        if not saved_size:
            _npy_header(self, np.dtype(np.int32), positions)

    def checkpoint(self) -> dict:
        return {"hash": self.digest.checkpoint()}

    def write(self, raw: bytes | memoryview) -> int:
        self.digest.update(raw)
        self.size += len(raw)
        return len(raw)

    def append(self, values: list[int]) -> None:
        self.append_array(np.asarray(values, dtype=np.int32))

    def append_array(self, values: np.ndarray) -> None:
        self.written += len(values)
        self.write(memoryview(values).cast("B"))

    def append_bytes(self, raw: bytes) -> None:
        self.written += len(raw) // np.dtype(np.int32).itemsize
        self.write(raw)

    def __len__(self) -> int:
        return self.written

    def metadata(self) -> dict:
        if self.written != self.positions:
            raise ValueError("logical mixture size differs from its packed shape")
        return {
            "dtype": "int32",
            "shape": [self.positions],
            "tokens": self.positions,
            "sha256": self.digest.hexdigest(),
            "size_bytes": self.size,
        }


class _ArraySpool:
    """Append bounded batches directly to a staged NPY file."""

    def __init__(
        self,
        path: Path,
        dtype: np.dtype,
        telemetry: PreparationTelemetry | None = None,
        *,
        positions: int | None = None,
        digest=None,
        saved: dict | None = None,
        count: int = 0,
    ) -> None:
        self.telemetry = telemetry
        self.path = path
        self.dtype = np.dtype(dtype)
        self.temporary = path.with_name(path.stem + ".tmp.npy")
        self.stream = (
            self.temporary.open("xb")
            if saved is None
            else self._restore(saved, positions, count)
        )
        self.positions = positions
        # Variable-length arrays replace the header at finish. Their resumable
        # digest covers the payload, while fixed-length arrays hash the header too.
        self.writer = (
            HashingWriter(self.stream)
            if positions is not None or digest is not None
            else self.stream
        )
        if digest is not None:
            self.writer.digest = digest
        if saved is None:
            _npy_header(
                self.writer if positions is not None else self.stream,
                self.dtype,
                positions if positions is not None else 0,
            )
        self.header_bytes = self.stream.tell() - count * self.dtype.itemsize
        self.buffer: list[int | bool] = []
        self.count = count

    def _restore(self, saved: dict, positions: int | None, count: int):
        source = self.temporary if self.temporary.exists() else self.path
        if not source.is_file():
            raise ValueError(f"missing prepared packing checkpoint: {source}")
        stream = source.open("r+b")
        try:
            generation = artifact_fingerprint(stream.fileno())
            header = io.BytesIO()
            _npy_header(header, self.dtype, positions if positions is not None else 0)
            offset = header.tell() if positions is None else 0
            end = offset + saved["hash"]["size"]
            if (
                generation != artifact_fingerprint(source)
                or end != header.tell() + count * self.dtype.itemsize
                or end > os.fstat(stream.fileno()).st_size
            ):
                raise ValueError(f"incomplete prepared packing checkpoint: {source}")
            if list(generation[0]) != saved["generation"]:
                started = time.monotonic()
                output = ViewOutput(stream)
                output.offset = offset
                candidate = output.validated_prefix(
                    {"end": end, "prefix_sha256": saved["sha256"]}
                )
                if (
                    candidate is None
                    or artifact_fingerprint(source) != generation
                    or artifact_fingerprint(stream.fileno()) != generation
                ):
                    raise ValueError(
                        f"prepared packing checkpoint digest mismatch: {source}"
                    )
                if self.telemetry is not None:
                    self.telemetry.add(
                        "deep_verification_hash_seconds", time.monotonic() - started
                    )
            if source != self.temporary:
                source.replace(self.temporary)
            if os.fstat(stream.fileno()).st_size != end:
                stream.truncate(end)
            stream.seek(end)
        except BaseException:
            stream.close()
            raise
        if self.telemetry is not None:
            self.telemetry.reused_assembly_bytes += end
        return stream

    def checkpoint(self) -> dict:
        self.flush()
        self.stream.flush()
        generation = artifact_fingerprint(self.stream.fileno())
        if artifact_fingerprint(self.temporary) != generation:
            raise ValueError(f"prepared packing checkpoint changed: {self.temporary}")
        return {
            "hash": self.writer.digest.checkpoint(),
            "sha256": self.writer.digest.hexdigest(),
            "generation": list(generation[0]),
        }

    def __len__(self):
        return self.count

    def append(self, values: list[int] | list[bool] | int | bool) -> None:
        if isinstance(values, (int, bool)):
            values = [values]
        self.buffer.extend(values)
        self.count += len(values)
        if len(self.buffer) >= 65_536:
            self.flush()

    extend = append

    def _write(self, data: bytes | memoryview) -> None:
        if self.writer.write(data) != len(data):
            raise OSError("short prepared array write")

    def append_array(self, values: np.ndarray) -> None:
        """Copy verified contiguous IDs without per-token Python conversion."""
        if (
            values.ndim != 1
            or values.dtype != self.dtype
            or not values.flags.c_contiguous
        ):
            raise ValueError(
                "spool array must have matching contiguous one-dimensional dtype"
            )
        self.append_bytes(memoryview(values).cast("B"))

    def append_bytes(self, raw: bytes | memoryview) -> None:
        count, trailing = divmod(len(raw), self.dtype.itemsize)
        if trailing:
            raise ValueError("partial prepared array element")
        self.flush()
        self._write(raw)
        self.count += count

    def flush(self) -> None:
        if self.buffer:
            started = time.monotonic()
            self._write(np.asarray(self.buffer, dtype=self.dtype).tobytes())
            self.buffer.clear()
            if self.telemetry is not None:
                self.telemetry.add("spool_write_seconds", time.monotonic() - started)

    def finish(self) -> VerifiedFile:
        started = time.monotonic()
        with self.stream:
            self.flush()
            if self.positions is not None and self.count != self.positions:
                raise ValueError("prepared array length differs from its packed shape")
            if self.positions is None:
                # NumPy reserves space for the final shape in a one-dimensional header.
                header = io.BytesIO()
                _npy_header(header, self.dtype, self.count)
                if header.tell() != self.header_bytes:
                    raise ValueError(
                        "prepared array header length changed during assembly"
                    )
                self.stream.seek(0)
                if self.stream.write(header.getbuffer()) != self.header_bytes:
                    raise OSError("short prepared array header write")
            self.stream.flush()
            os.fsync(self.stream.fileno())
            staged = artifact_fingerprint(self.stream.fileno())
        if self.telemetry is not None:
            self.telemetry.add("finalize_fsync_seconds", time.monotonic() - started)
        if self.positions is not None:
            digest = self.writer.digest.hexdigest()
        else:
            hash_started = time.monotonic()
            digest = verify_file(self.temporary).sha256
            if self.telemetry is not None:
                self.telemetry.add(
                    "deep_verification_hash_seconds", time.monotonic() - hash_started
                )
        if artifact_fingerprint(self.temporary) != staged:
            raise ValueError(
                f"staged array changed during finalization: {self.temporary}"
            )
        self.temporary.replace(self.path)
        # The rename updates ctime. The staged inode, size and mtime stay fixed.
        if artifact_fingerprint(self.path)[0][:-1] != staged[0][:-1]:
            raise ValueError(f"staged array changed during publication: {self.path}")
        return _written_file(
            self.path, digest, self.header_bytes + self.count * self.dtype.itemsize
        )


def _streaming_values(
    tokenizer, encoded_ids, text, *, eos, byte_table_size=None, byte_ngram_size=None
):
    values = {"ids": encoded_ids + [eos]}
    if byte_table_size is not None:
        assert byte_ngram_size is not None
        prefix = bytearray()
        addresses = []
        for piece in _encoded_token_bytes(tokenizer, encoded_ids, text):
            prefix.extend(piece)
            addresses.append(
                table_address(bytes(prefix[-byte_ngram_size:]), byte_table_size)
            )
        addresses.append(0)
        values["byte_addresses"] = addresses
    return values


def _collect_streaming(
    config: DatasetConfig,
    tokenizer: Tokenizer,
    split: str,
    root: Path,
    *,
    selected_documents: int,
    byte_table_size: int | None = None,
    byte_ngram_size: int | None = None,
    resource_envelope: ResourceEnvelope | None = None,
    telemetry: PreparationTelemetry | None = None,
    encoder: PreparationEncoder | None = None,
    tokenizer_batch_documents: int = TOKENIZER_BATCH_DOCUMENTS,
    proofs: dict[str, VerifiedFile] | None = None,
    tokenizer_batch_source_bytes: int = TOKENIZER_BATCH_SOURCE_BYTES,
    chunks: SplitChunks | None = None,
) -> dict[str, int]:
    """Pack every selected story, refusing a partial document or short source."""
    tokenizer_batch_documents, tokenizer_batch_source_bytes = (
        validate_tokenizer_batch_limits(
            tokenizer_batch_documents, tokenizer_batch_source_bytes
        )
    )
    if resource_envelope is not None:
        if not resource_envelope.spill_to_disk:
            raise ValueError(
                "streaming preparation requires resource_envelope.spill_to_disk=true"
            )
        check_envelope(
            resource_envelope,
            workspace=root,
            rss_bytes=current_process_rss_bytes()
            if telemetry is None
            else telemetry.snapshot()["current_rss_bytes"],
            pending_workers=0,
            queue_depth=0,
        )
    if encoder is None:
        with PreparationEncoder(
            tokenizer,
            max_workers=None
            if resource_envelope is None
            else resource_envelope.max_workers,
        ) as owned_encoder:
            return _collect_streaming(
                config,
                tokenizer,
                split,
                root,
                selected_documents=selected_documents,
                byte_table_size=byte_table_size,
                byte_ngram_size=byte_ngram_size,
                resource_envelope=resource_envelope,
                telemetry=telemetry,
                encoder=owned_encoder,
                tokenizer_batch_documents=tokenizer_batch_documents,
                proofs=proofs,
                tokenizer_batch_source_bytes=tokenizer_batch_source_bytes,
                chunks=chunks,
            )
    if telemetry is not None:
        telemetry.tokenizer_rayon_threads = encoder.rayon_threads
        telemetry.tokenizer_host_work_plan = asdict(encoder.host_work_plan)
    tokenizer_spec = json.loads(tokenizer.to_str())
    byte_token_bound = (
        tokenizer_spec.get("model", {}).get("type") == "BPE"
        and tokenizer_spec.get("pre_tokenizer", {}).get("type") == "ByteLevel"
        and tokenizer_spec.get("normalizer") is None
    )
    max_tokens = (
        config.train_max_tokens if split == "train" else config.validation_max_tokens
    )
    eos = tokenizer.token_to_id("<eos>")
    if eos is None:
        raise ValueError("tokenizer has no <eos> special token")
    ids = (
        _ArraySpool(root / f"{split}.npy", np.dtype(np.int32), telemetry)
        if chunks is None
        else None
    )
    supervision = None
    byte_addresses = (
        _ArraySpool(root / f"{split}_byte_addresses.npy", np.dtype(np.int32), telemetry)
        if byte_table_size is not None and chunks is None
        else None
    )
    stats = (
        {
            "acquired_documents": 0,
            "retained_documents": 0,
            "skipped_documents": 0,
            "truncated_documents": 0,
        }
        if chunks is None
        else {
            key: chunks.state[key]
            for key in (
                "acquired_documents",
                "retained_documents",
                "skipped_documents",
                "truncated_documents",
            )
        }
    )
    output_tokens = 0 if chunks is None else chunks.state["output_tokens"]
    with progress_phase(
        f"data_{split}_document_iteration_and_collection",
        completed_work=0,
        total_work=selected_documents,
        unit="documents",
        raw_counters=stats
        if telemetry is None
        else {**telemetry.snapshot(), **stats, "output_tokens": output_tokens},
    ) as progress:
        documents = iter(
            _source_documents(
                config,
                split,
                local_text_source_bytes=(
                    tokenizer_batch_source_bytes
                    if config.source == "local_text"
                    else None
                ),
                tokenizer=tokenizer,
            )
        )
        if chunks is not None:
            if telemetry is not None:
                telemetry.output_tokens += output_tokens
            for skipped_index in range(stats["acquired_documents"]):
                read_started = time.monotonic()
                try:
                    restored = next(documents)
                except StopIteration as error:
                    raise ValueError(
                        f"{split} source ended before recovered record {skipped_index + 1}"
                    ) from error
                if telemetry is not None:
                    telemetry.add(
                        "source_iteration_seconds", time.monotonic() - read_started
                    )
                    source_bytes = len(restored.text.encode("utf-8"))
                    telemetry.records += 1
                    telemetry.source_bytes += source_bytes
                    telemetry.logical_input_bytes += source_bytes
        split_started = time.monotonic()
        pending: list[tuple[RenderedConversation, int]] = []
        pending_bytes = 0
        pending_upper_tokens = 0

        def flush() -> None:
            nonlocal pending_bytes, pending_upper_tokens, output_tokens
            if not pending:
                return
            if resource_envelope is not None:
                check_envelope(
                    resource_envelope,
                    workspace=root,
                    rss_bytes=current_process_rss_bytes(),
                    pending_workers=0,
                    queue_depth=1,
                )
            encode_started = time.monotonic()
            assert encoder is not None
            encodings = encoder.encode([rendered.text for rendered, _ in pending])
            if telemetry is not None:
                telemetry.add(
                    "tokenizer_encoding_seconds", time.monotonic() - encode_started
                )
            for (rendered, acquired_index), encoded_ids in zip(
                pending, encodings, strict=True
            ):
                bookkeeping_started = time.monotonic()
                values = _streaming_values(
                    tokenizer,
                    encoded_ids,
                    rendered.text,
                    eos=eos,
                    byte_table_size=byte_table_size,
                    byte_ngram_size=byte_ngram_size,
                )
                selected = values["ids"]
                if output_tokens + len(selected) > max_tokens:
                    raise ValueError(
                        f"{split} token cap would truncate selected story "
                        f"{acquired_index}: {output_tokens + len(selected)} > {max_tokens}"
                    )
                if chunks is None:
                    assert ids is not None
                    ids.append(selected)
                    if byte_addresses is not None:
                        byte_addresses.append(values["byte_addresses"])
                else:
                    chunks.append_record(acquired_index, values)
                output_tokens += len(selected)
                stats["retained_documents"] += 1
                if telemetry is not None:
                    telemetry.output_tokens += len(selected)
                    telemetry.add(
                        "python_bookkeeping_seconds",
                        time.monotonic() - bookkeeping_started,
                    )
                if stats["acquired_documents"] % 500 == 0:
                    progress.update(
                        completed_work=stats["retained_documents"],
                        total_work=selected_documents,
                        unit="documents",
                        raw_counters={
                            **({} if telemetry is None else telemetry.snapshot()),
                            **stats,
                            "output_tokens": output_tokens,
                        },
                    )
            pending.clear()
            pending_bytes = 0
            pending_upper_tokens = 0

        while stats["retained_documents"] + len(pending) < selected_documents:
            # UTF-8 bytes plus EOS bound unnormalized ByteLevel BPE outputs.
            # Other tokenizers are encoded before acquiring the next record.
            if pending and (
                not byte_token_bound
                or output_tokens + pending_upper_tokens >= max_tokens
            ):
                flush()
            read_started = time.monotonic()
            try:
                rendered = next(documents)
            except StopIteration:
                break
            finally:
                if telemetry is not None:
                    telemetry.add(
                        "source_iteration_seconds", time.monotonic() - read_started
                    )
            stats["acquired_documents"] += 1
            bookkeeping_started = time.monotonic()
            document = rendered.text
            if telemetry is not None:
                telemetry.records += 1
            if not document:
                if chunks is not None:
                    flush()
                    chunks.append_record(stats["acquired_documents"], None)
                stats["skipped_documents"] += 1
                if telemetry is not None:
                    telemetry.add(
                        "python_bookkeeping_seconds",
                        time.monotonic() - bookkeeping_started,
                    )
                continue
            encoded_bytes = len(document.encode("utf-8"))
            if encoded_bytes > tokenizer_batch_source_bytes:
                raise ValueError(
                    f"{split} source document {stats['acquired_documents']} exceeds "
                    f"tokenizer_batch_source_bytes ({encoded_bytes} > "
                    f"{tokenizer_batch_source_bytes})"
                )
            if telemetry is not None:
                telemetry.source_bytes += encoded_bytes
                telemetry.logical_input_bytes += encoded_bytes
                telemetry.add(
                    "python_bookkeeping_seconds", time.monotonic() - bookkeeping_started
                )
            if pending and (
                len(pending) == tokenizer_batch_documents
                or pending_bytes + encoded_bytes > tokenizer_batch_source_bytes
                or output_tokens + pending_upper_tokens + encoded_bytes + 1 > max_tokens
            ):
                flush()
            pending.append((rendered, stats["acquired_documents"]))
            pending_bytes += encoded_bytes
            pending_upper_tokens += encoded_bytes + 1
            if (
                len(pending) == tokenizer_batch_documents
                or pending_bytes == tokenizer_batch_source_bytes
                or output_tokens + pending_upper_tokens >= max_tokens
            ):
                flush()
        flush()
        if stats["retained_documents"] != selected_documents:
            raise ValueError(
                f"{split} snapshot has only {stats['retained_documents']} "
                f"selected distinct stories; required {selected_documents}"
            )
        if resource_envelope is not None:
            check_envelope(
                resource_envelope,
                workspace=root,
                rss_bytes=(
                    None
                    if telemetry is None
                    else telemetry.snapshot()["current_rss_bytes"]
                ),
                pending_workers=0,
                queue_depth=0,
            )
        if chunks is None:
            finished = {}
            for spool in (ids, supervision, byte_addresses):
                if spool is not None:
                    finished[spool.path.name] = spool.finish()
            stats["output_tokens"] = output_tokens
            stats["artifact_bytes"] = sum(
                proof.size_bytes for proof in finished.values()
            )
            stats["artifact_files"] = len(finished)
        else:
            finished, stats = chunks.finish()
        if proofs is not None:
            proofs.update(finished)
        if telemetry is not None and chunks is None:
            telemetry.logical_output_bytes += stats["artifact_bytes"]
        progress.update(
            completed_work=selected_documents,
            total_work=selected_documents,
            unit="documents",
            raw_counters={
                **({} if telemetry is None else telemetry.snapshot()),
                **stats,
                "split_elapsed_seconds": time.monotonic() - split_started,
            },
        )
    return stats


def _serial_encoding_reason(tokenizer: Tokenizer) -> str | None:
    """Why batched, parallel and one-at-a-time encoding could give different IDs."""
    tokenizer_spec = json.loads(tokenizer.to_str())
    bpe = tokenizer_spec.get("model", {})
    pre_tokenizer = tokenizer_spec.get("pre_tokenizer") or {}
    checks = (
        (bpe.get("type") == "BPE", "the model is not BPE"),
        (bpe.get("dropout") in (None, 0.0), "BPE dropout is enabled"),
        (not bpe.get("byte_fallback", False), "byte fallback is enabled"),
        (
            bpe.get("continuing_subword_prefix") in (None, "")
            and bpe.get("end_of_word_suffix") in (None, ""),
            "a subword prefix or word suffix is set",
        ),
        (
            pre_tokenizer.get("type") == "ByteLevel",
            "the pre-tokenizer is not ByteLevel",
        ),
        (tokenizer_spec.get("normalizer") is None, "a normalizer is set"),
        (
            pre_tokenizer.get("add_prefix_space") is False,
            "ByteLevel add_prefix_space is not false",
        ),
        (tokenizer_spec.get("padding") is None, "padding is enabled"),
    )
    return next((reason for passed, reason in checks if not passed), None)


def _documents_encode_independently(tokenizer: Tokenizer) -> bool:
    """Whether batched, parallel and one-at-a-time encoding give the same IDs."""
    return _serial_encoding_reason(tokenizer) is None


# Staging directories of the token-store path, removed if preparation fails.
_STORE_STAGING: ContextVar[list[Path] | None] = ContextVar(
    "klab_token_store_staging", default=None
)
# The reusable token store is used for eligible sources; tests compare it with
# the chunked path by turning it off.
TOKEN_STORE_ENABLED = True


def _discard_store_staging_on_failure(function):
    """Leave no token-store staging directory behind when preparation fails."""

    @wraps(function)
    def guarded(*args, **kwargs):
        token = _STORE_STAGING.set([])
        try:
            return function(*args, **kwargs)
        except BaseException:
            for staging in _STORE_STAGING.get() or []:
                shutil.rmtree(staging, ignore_errors=True)
            raise
        finally:
            _STORE_STAGING.reset(token)

    return guarded


def token_store_root(cache_dir: Path) -> Path:
    """Where a dataset cache directory keeps its reusable token shards.

    The store sits beside the cache directory, so every run that shares a cache
    directory shares its tokens, and a cache directory in a private or
    temporary location keeps its tokens there too.
    """
    return cache_dir.with_name(cache_dir.name + "-tokens")


def _token_stores(
    config: RunConfig,
    tokenizer: Tokenizer,
    source_sha256: dict[str, str],
    *,
    tokenizer_batch_source_bytes: int,
    resource_envelope: ResourceEnvelope | None,
    telemetry: PreparationTelemetry,
) -> dict[str, tuple[TokenStore, int, int]] | None:
    """Build or extend the token store for both splits of a local_text source.

    Returns each split's store with its selected document and token counts, or
    ``None`` when the source is not eligible and the chunked path must run. The
    checks and messages are those of the chunked path, so a selection it would
    refuse is refused here in the same words.
    """
    eos = tokenizer.token_to_id("<eos>")
    if eos is None:
        raise ValueError("tokenizer has no <eos> special token")
    from klab.data.encoding import tokenizer_work_plan
    from klab.workspace_preflight import check_storage, require_storage

    workers = tokenizer_work_plan(
        None if resource_envelope is None else resource_envelope.max_workers,
        default_cap=None,
    ).workers
    base = token_store_root(config.dataset.cache_dir)
    selected = {}
    for split in ("train", "validation"):
        source = getattr(config.dataset, f"{split}_path")
        documents = getattr(config.dataset, f"{split}_max_documents")
        max_tokens = getattr(config.dataset, f"{split}_max_tokens")
        store = TokenStore.open(
            base,
            source_sha256=source_sha256[f"{split}_sha256"],
            tokenizer_sha256=canonical_tokenizer_sha256(tokenizer),
            eos=eos,
        )
        if not store.complete and store.documents < documents:
            # ByteLevel BPE never yields more tokens than bytes; real text is
            # near four bytes per token, so two is a safe planning bound.
            unread = source.stat().st_size - (
                int(store.shards[-1]["source_end"]) if store.shards else 0
            )
            require_storage(
                [
                    check_storage(
                        base,
                        projected_bytes=min(
                            4 * max(max_tokens - store.tokens, 0), 2 * unread
                        ),
                    )
                ]
            )
        started = time.monotonic()
        with progress_phase(
            f"data_{split}_token_store",
            completed_work=store.documents,
            total_work=documents,
            unit="documents",
        ) as progress:
            store.extend(
                source,
                tokenizer,
                documents=documents,
                max_tokens=max_tokens,
                source_bytes=tokenizer_batch_source_bytes,
                workers=workers,
                split=split,
                progress=lambda done, tokens, progress=progress, total=documents: (
                    progress.update(
                        completed_work=done,
                        total_work=total,
                        unit="documents",
                        raw_counters={"output_tokens": tokens},
                    )
                ),
            )
        telemetry.add("tokenizer_encoding_seconds", time.monotonic() - started)
        ends = store.ends()[:documents]
        if len(ends) and int(ends[-1]) > max_tokens:
            first = int(np.searchsorted(ends, max_tokens, side="right"))
            raise ValueError(
                f"{split} token cap would truncate selected story "
                f"{first + 1}: {int(ends[first])} > {max_tokens}"
            )
        if len(ends) != documents:
            raise ValueError(
                f"{split} snapshot has only {len(ends)} "
                f"selected distinct stories; required {documents}"
            )
        if store.max_document_bytes(documents) > tokenizer_batch_source_bytes:
            # Stored under a looser document cap: let the chunked path name the
            # offending document.
            return None
        selected[split] = (store, documents, int(ends[-1]))
    return selected


def _copy_from_token_store(
    store: TokenStore, tokens: int, path: Path, telemetry: PreparationTelemetry
) -> VerifiedFile:
    """Write the first ``tokens`` stored IDs as a prepared ``.npy`` array."""
    temporary = path.with_name(path.stem + ".tmp.npy")
    started = time.monotonic()
    with temporary.open("xb") as output:
        writer = HashingWriter(output)
        np.lib.format.write_array_header_1_0(
            writer,
            {
                "descr": np.lib.format.dtype_to_descr(np.dtype(np.int32)),
                "fortran_order": False,
                "shape": (tokens,),
            },
        )
        store.copy_tokens(tokens, writer.write)
        output.flush()
        os.fsync(output.fileno())
    temporary.replace(path)
    telemetry.add("spool_write_seconds", time.monotonic() - started)
    return _written_file(path, writer.digest.hexdigest(), writer.size)


def _atomic_array(path: Path, values: np.ndarray) -> VerifiedFile:
    temporary = path.with_name(path.stem + ".tmp.npy")
    if not values.flags.c_contiguous:
        values = np.ascontiguousarray(values)
    with progress_phase(
        f"data_array_write_fsync_{path.name}",
        completed_work=0,
        unit="bytes",
        raw_counters={"artifact": path.name},
    ) as progress:
        with temporary.open("xb") as output:
            writer = HashingWriter(output)
            np.lib.format.write_array_header_1_0(
                writer,
                {
                    "descr": np.lib.format.dtype_to_descr(values.dtype),
                    "fortran_order": False,
                    "shape": values.shape,
                },
            )
            writer.write(memoryview(values).cast("B"))
            output.flush()
            os.fsync(output.fileno())
        temporary.replace(path)
        progress.update(
            completed_work=writer.size,
            total_work=writer.size,
            unit="bytes",
            raw_counters={"artifact": path.name, "artifact_bytes": writer.size},
        )
    return _written_file(path, writer.digest.hexdigest(), writer.size)


def _write_preparation_receipt(
    root: Path, manifest_sha256: str, telemetry: PreparationTelemetry, *, reused: bool
) -> None:
    receipt = root.with_name(root.name + ".preparation.json")
    payload = {
        "schema_version": 1,
        "manifest_sha256": manifest_sha256,
        "cache_reused": reused,
        **telemetry.snapshot(),
    }
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=root.parent, prefix=receipt.name + ".", delete=False
        ) as handle:
            temporary = Path(handle.name)
            handle.write(canonical_json(payload) + b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(receipt)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _publish_prepared_directory(staged: Path, destination: Path) -> None:
    """Atomically publish without replacing a previously published cache."""
    if os.name == "nt":
        # Windows rename fails whenever the destination already exists.
        os.rename(staged, destination)
        return
    libc = ctypes.CDLL(None, use_errno=True)
    if sys.platform == "darwin":
        rename = getattr(libc, "renamex_np", None)
        if rename is None:
            raise RuntimeError(
                "atomic no-replace preparation publication requires renamex_np"
            )
        rename.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]
        rename.restype = ctypes.c_int
        result = rename(os.fsencode(staged), os.fsencode(destination), 4)  # RENAME_EXCL
    else:
        rename = getattr(libc, "renameat2", None)
        if rename is None:
            raise RuntimeError(
                "atomic no-replace preparation publication requires renameat2"
            )
        rename.argtypes = [
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.c_char_p,
            ctypes.c_uint,
        ]
        rename.restype = ctypes.c_int
        result = rename(-100, os.fsencode(staged), -100, os.fsencode(destination), 1)
    if result != 0:
        error = ctypes.get_errno()
        raise OSError(
            error,
            f"cannot publish prepared cache without replacing existing destination: {destination}",
        )


def _prepare_verified_prefix(
    config: RunConfig,
    tokenizer: Tokenizer,
    request: PreparedPrefix,
    *,
    identity: dict,
    root: Path,
    telemetry: PreparationTelemetry,
    resource_envelope: ResourceEnvelope | None,
) -> PreparedData:
    """Derive exact IDs from a cold-verified parent, without calling an encoder."""
    if (
        config.dataset.source != "local_text"
        or config.dataset.corpus_release_path is not None
        or config.model.memory == "byte"
    ):
        raise ValueError("prepared prefix requires plain all-token local_text")
    parent_manifest = json.loads((request.root / "manifest.json").read_text())
    if parent_manifest.get("manifest_sha256") != request.manifest_sha256:
        raise ValueError("prepared prefix parent manifest pin mismatch")
    parent = load_prepared_data(request.root, byte_enabled=False)
    manifest = parent.manifest
    if manifest["manifest_sha256"] != request.manifest_sha256:
        raise ValueError(
            "prepared prefix parent manifest pin changed during verification"
        )
    if manifest["packing_version"] != PACKING_VERSION or manifest.get(
        "supervision"
    ) != {"kind": "all_tokens"}:
        raise ValueError(
            "prepared prefix requires current all-token arrays without sidecars"
        )
    parent_identity = manifest["cache_identity"]
    expected = {**identity, "dataset": dict(identity["dataset"])}
    # Only selection size may differ. A pin alone cannot authorize relabeling
    # another producer's IDs under the current ordinary preparation cache key.
    for key in ("train_max_documents", "train_max_tokens"):
        expected["dataset"][key] = parent_identity["dataset"][key]
    if expected != parent_identity:
        raise ValueError("prepared prefix source/tokenizer/selection identity mismatch")
    count = config.dataset.train_max_documents
    tokens = config.dataset.train_max_tokens
    parent_count = parent_identity["dataset"]["train_max_documents"]
    if not (0 < count < parent_count and 0 < tokens < len(parent.train)):
        raise ValueError("prepared prefix must reduce both document and token counts")
    for split, values in (("train", parent.train), ("validation", parent.validation)):
        stats = manifest[split]
        documents = parent_identity["dataset"][f"{split}_max_documents"]
        if (
            stats.get("acquired_documents") != documents
            or stats.get("retained_documents") != documents
            or stats.get("skipped_documents") != 0
            or stats.get("truncated_documents") != 0
            or stats.get("tokens") != len(values)
        ):
            raise ValueError(
                "prepared prefix requires complete unskipped parent documents"
            )
    eos = tokenizer.token_to_id("<eos>")
    if eos is None or parent.train[tokens - 1] != eos:
        raise ValueError(
            "prepared prefix token cap is not a whole-document EOS boundary"
        )
    # Bound temporary memory even for billion-token parents. Counting the whole
    # parent also rejects embedded EOS tokens, which cannot identify documents.
    parent_eos = prefix_eos = 0
    for start in range(0, len(parent.train), 1_048_576):
        end = min(start + 1_048_576, len(parent.train))
        parent_eos += int(np.count_nonzero(parent.train[start:end] == eos))
        if start < tokens:
            prefix_eos += int(
                np.count_nonzero(parent.train[start : min(end, tokens)] == eos)
            )
        if resource_envelope is not None:
            check_envelope(
                resource_envelope,
                workspace=root.parent,
                rss_bytes=current_process_rss_bytes(),
            )
    if parent_eos != parent_count or prefix_eos != count:
        raise ValueError("prepared prefix document count/EOS boundary mismatch")
    matched = config.training.matched_stories
    if matched is not None and matched.unpadded_documents:
        from klab.data.story_packing import MatchedStoryDataset

        for values in (parent.train[:tokens], parent.validation):
            MatchedStoryDataset(
                values,
                config.training.seq_len,
                eos,
                layout="story",
                targets_per_update=1,
                unpadded_documents=True,
            )
    elif (
        tokens < config.training.seq_len + 1
        or len(parent.validation) < config.training.seq_len + 1
    ):
        raise ValueError("prepared split lacks a full next-token block")
    if (root / "manifest.json").is_file():
        return load_prepared_data(root, byte_enabled=False, expected_identity=identity)
    if root.exists() or root.is_symlink():
        raise RuntimeError(f"unverified prepared-data destination exists: {root}")
    from klab.workspace_preflight import check_storage, require_storage

    require_storage(
        [
            check_storage(
                root, projected_bytes=(tokens + len(parent.validation)) * 4 + 65536
            )
        ]
    )
    root.parent.mkdir(parents=True, exist_ok=True)
    # Separate staging leaves any failed streaming chunks intact and auditable.
    staged = Path(tempfile.mkdtemp(prefix=root.name + ".prefix-", dir=root.parent))
    proofs = {}
    result = dict(manifest)
    for split, values in (
        ("train", parent.train[:tokens]),
        ("validation", parent.validation),
    ):
        if resource_envelope is not None:
            check_envelope(
                resource_envelope,
                workspace=staged,
                rss_bytes=current_process_rss_bytes(),
            )
        proof = _atomic_array(staged / f"{split}.npy", values)
        telemetry.logical_output_bytes += proof.size_bytes
        telemetry.output_tokens += len(values)
        proofs[f"{split}.npy"] = proof
        result[split] = {
            **manifest[split],
            "shape": [len(values)],
            "tokens": len(values),
            "sha256": proof.sha256,
            "size_bytes": proof.size_bytes,
            "artifact_bytes": proof.size_bytes,
            "output_tokens": len(values),
        }
        if split == "train":
            result[split].update(acquired_documents=count, retained_documents=count)
    # Revalidate the sealed parent's file fingerprints after reading/copying.
    load_prepared_data(
        request.root,
        byte_enabled=False,
        verification="structural",
        receipt=parent.receipt,
    )
    result.update(
        cache_identity=identity,
        settings_sha256=hashlib.sha256(canonical_json(identity)).hexdigest(),
        source_identity_sha256=source_identity()["sha256"],
        prefix_derivation={
            "kind": "verified-whole-document-prefix-v1",
            "parent_manifest_sha256": request.manifest_sha256,
            "parent_cache_identity": parent_identity,
            "parent_train_sha256": manifest["train"]["sha256"],
            "train_documents": count,
            "train_tokens": tokens,
        },
    )
    result.pop("manifest_sha256", None)
    result["manifest_sha256"] = hashlib.sha256(canonical_json(result)).hexdigest()
    write_canonical_json(staged / "manifest.json", result, exclusive=True)
    fd = os.open(staged, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    if resource_envelope is not None:
        check_envelope(
            resource_envelope, workspace=staged, rss_bytes=current_process_rss_bytes()
        )
    _publish_prepared_directory(staged, root)
    fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    sealed = _receipt_from_proofs(root, result, _relocate_proofs(root, proofs))
    prepared = load_prepared_data(
        root,
        byte_enabled=False,
        expected_identity=identity,
        verification="structural",
        receipt=sealed,
    )
    _write_preparation_receipt(root, result["manifest_sha256"], telemetry, reused=False)
    return prepared


def _prepare_verified_append(
    config: RunConfig,
    tokenizer: Tokenizer,
    request: PreparedAppend,
    *,
    identity: dict,
    root: Path,
    telemetry: PreparationTelemetry,
    resource_envelope: ResourceEnvelope | None,
    tokenizer_batch_documents: int,
    tokenizer_batch_source_bytes: int,
) -> PreparedData:
    """Authenticate old raw bytes/IDs, then encode only the fresh JSONL tail."""
    if (
        config.dataset.source != "local_text"
        or config.dataset.corpus_release_path is not None
        or config.model.memory == "byte"
    ):
        raise ValueError("prepared append requires plain all-token local_text")
    parent = load_prepared_data(request.root, byte_enabled=False)
    manifest = parent.manifest
    if manifest["manifest_sha256"] != request.manifest_sha256:
        raise ValueError("prepared append parent manifest pin mismatch")
    if manifest["packing_version"] != PACKING_VERSION or manifest.get(
        "supervision"
    ) != {"kind": "all_tokens"}:
        raise ValueError(
            "prepared append requires current all-token arrays without sidecars"
        )
    parent_identity = manifest["cache_identity"]
    expected = {
        **identity,
        "dataset": dict(identity["dataset"]),
        "local_chat_source": dict(identity["local_chat_source"]),
    }
    for key in ("revision", "train_max_documents", "train_max_tokens"):
        expected["dataset"][key] = parent_identity["dataset"][key]
    expected["local_chat_source"]["train_sha256"] = parent_identity[
        "local_chat_source"
    ]["train_sha256"]
    if expected != parent_identity:
        raise ValueError(
            "prepared append source/tokenizer/producer/validation identity mismatch"
        )
    old_count = parent_identity["dataset"]["train_max_documents"]
    count = config.dataset.train_max_documents
    tokens = config.dataset.train_max_tokens
    if not (0 < old_count < count and len(parent.train) < tokens):
        raise ValueError("prepared append must increase both document and token counts")
    for split, values in (("train", parent.train), ("validation", parent.validation)):
        stats = manifest[split]
        documents = parent_identity["dataset"][f"{split}_max_documents"]
        if (
            stats.get("acquired_documents") != documents
            or stats.get("retained_documents") != documents
            or stats.get("skipped_documents") != 0
            or stats.get("truncated_documents") != 0
            or stats.get("tokens") != len(values)
        ):
            raise ValueError(
                "prepared append requires complete unskipped parent documents"
            )
    eos = tokenizer.token_to_id("<eos>")
    if eos is None or parent.train[-1] != eos:
        raise ValueError("prepared append parent must end at EOS")
    matched = config.training.matched_stories
    if matched is not None and len(parent.train) not in matched.frozen_update_ends:
        raise ValueError("prepared append requires the frozen parent update boundary")

    def envelope():
        if resource_envelope is not None:
            check_envelope(
                resource_envelope,
                workspace=root.parent,
                rss_bytes=current_process_rss_bytes(),
            )

    parent_eos = 0
    for start in range(0, len(parent.train), 1_048_576):
        parent_eos += int(
            np.count_nonzero(parent.train[start : start + 1_048_576] == eos)
        )
        envelope()
    if parent_eos != old_count:
        raise ValueError("prepared append parent document/EOS count mismatch")
    cached = (root / "manifest.json").is_file()
    if not cached and (root.exists() or root.is_symlink()):
        raise RuntimeError(f"unverified prepared-data destination exists: {root}")
    from klab.workspace_preflight import check_storage, require_storage

    path = config.dataset.train_path
    assert path is not None
    # Final plus spool, tail array plus spool, validation and raw tail staging.
    projected = (
        (2 * tokens + 2 * (tokens - len(parent.train)) + len(parent.validation)) * 4
        + path.stat().st_size
        + 65536
    )
    staged = tail_dir = tail_file = None
    if not cached:
        require_storage([check_storage(root, projected_bytes=projected)])
        root.parent.mkdir(parents=True, exist_ok=True)
        staged = Path(tempfile.mkdtemp(prefix=root.name + ".append-", dir=root.parent))
        tail_dir = staged / "tail"
        tail_dir.mkdir()
        tail_file = tail_dir / "source.jsonl"
    prefix_digest = hashlib.sha256()
    tail_digest = hashlib.sha256()
    whole_digest = hashlib.sha256()
    raw_limit = 6 * tokenizer_batch_source_bytes + 1024
    raw_prefix_bytes = 0
    # One record per line, as required by the native local_text reader. Hash the
    # exact first N lines against the parent's whole raw-source digest; parents
    # that selected only part of a larger raw file are deliberately ineligible.
    with (
        path.open("rb") as source,
        tail_file.open("xb") if tail_file else nullcontext(None) as output,
    ):
        for number in range(count):
            line = source.readline(raw_limit + 1)
            if not line or len(line) > raw_limit or not line.endswith(b"\n"):
                raise ValueError(
                    "prepared append requires bounded complete JSONL records"
                )
            whole_digest.update(line)
            if number < old_count:
                prefix_digest.update(line)
                raw_prefix_bytes += len(line)
            else:
                tail_digest.update(line)
                if output is not None:
                    output.write(line)
            if number % 1024 == 0:
                envelope()
        if source.read(1):
            raise ValueError(
                "prepared append requires the exact complete selected raw source"
            )
        if output is not None:
            output.flush()
            os.fsync(output.fileno())
    if (
        prefix_digest.hexdigest()
        != parent_identity["local_chat_source"]["train_sha256"]
    ):
        raise ValueError("prepared append historical raw prefix digest mismatch")
    if whole_digest.hexdigest() != identity["local_chat_source"]["train_sha256"]:
        raise ValueError("prepared append source changed during verification")
    if cached:
        return load_prepared_data(root, byte_enabled=False, expected_identity=identity)
    assert staged is not None and tail_dir is not None and tail_file is not None
    tail_config = config.dataset.model_copy(
        update={
            "train_path": tail_file,
            "train_max_documents": count - old_count,
            "train_max_tokens": tokens - len(parent.train),
        }
    )
    # The authenticated parent already checked its history against the identical
    # validation source. Apply that same native check to every new tail document.
    require_isolated_splits(
        tail_config, local_text_source_bytes=tokenizer_batch_source_bytes
    )
    tail_proofs: dict[str, VerifiedFile] = {}
    _collect_streaming(
        tail_config,
        tokenizer,
        "train",
        tail_dir,
        selected_documents=count - old_count,
        resource_envelope=resource_envelope,
        telemetry=telemetry,
        tokenizer_batch_documents=tokenizer_batch_documents,
        tokenizer_batch_source_bytes=tokenizer_batch_source_bytes,
        proofs=tail_proofs,
    )
    tail = np.load(tail_dir / "train.npy", mmap_mode="r", allow_pickle=False)
    tail_eos = 0
    for start in range(0, len(tail), 1_048_576):
        tail_eos += int(np.count_nonzero(tail[start : start + 1_048_576] == eos))
        envelope()
    if len(parent.train) + len(tail) != tokens or tail_eos != count - old_count:
        raise ValueError("prepared append tail token/document count mismatch")
    spool = _ArraySpool(
        staged / "train.npy", np.dtype(np.int32), telemetry, positions=tokens
    )
    for values in (parent.train, tail):
        for start in range(0, len(values), 1_048_576):
            spool.append_array(values[start : start + 1_048_576])
            envelope()
    proofs = {
        "train.npy": spool.finish(),
        "validation.npy": _atomic_array(staged / "validation.npy", parent.validation),
    }
    train = np.load(staged / "train.npy", mmap_mode="r", allow_pickle=False)
    if matched is not None and matched.unpadded_documents:
        from klab.data.story_packing import MatchedStoryDataset

        for values in (train, parent.validation):
            MatchedStoryDataset(
                values,
                config.training.seq_len,
                eos,
                layout="story",
                targets_per_update=1,
                unpadded_documents=True,
            )
    elif min(len(train), len(parent.validation)) < config.training.seq_len + 1:
        raise ValueError("prepared split lacks a full next-token block")
    # Verify sources and parent file fingerprints again before publication.
    if local_source_identity(config.dataset) != identity["local_chat_source"]:
        raise ValueError("prepared append source changed before publication")
    load_prepared_data(
        request.root,
        byte_enabled=False,
        verification="structural",
        receipt=parent.receipt,
    )
    result = dict(manifest)
    result.pop("prefix_derivation", None)
    result.update(
        revision=config.dataset.revision,
        cache_identity=identity,
        settings_sha256=hashlib.sha256(canonical_json(identity)).hexdigest(),
        source_identity_sha256=source_identity()["sha256"],
        train={
            **manifest["train"],
            "shape": [tokens],
            "tokens": tokens,
            "acquired_documents": count,
            "retained_documents": count,
            "output_tokens": tokens,
            "artifact_bytes": proofs["train.npy"].size_bytes,
            "sha256": proofs["train.npy"].sha256,
            "size_bytes": proofs["train.npy"].size_bytes,
        },
        append_derivation={
            "kind": "verified-whole-document-append-v1",
            "parent_manifest_sha256": request.manifest_sha256,
            "parent_cache_identity": parent_identity,
            "parent_train_sha256": manifest["train"]["sha256"],
            "parent_train_tokens": len(parent.train),
            "parent_train_documents": old_count,
            "parent_raw_prefix_bytes": raw_prefix_bytes,
            "parent_raw_prefix_sha256": prefix_digest.hexdigest(),
            "tail_raw_sha256": tail_digest.hexdigest(),
            "tail_array_sha256": tail_proofs["train.npy"].sha256,
            "tail_documents": count - old_count,
            "tail_tokens": len(tail),
        },
    )
    result.pop("manifest_sha256", None)
    result["manifest_sha256"] = hashlib.sha256(canonical_json(result)).hexdigest()
    write_canonical_json(staged / "manifest.json", result, exclusive=True)
    # Tail files are owned scratch, not extra published artifact dependencies.
    del tail
    shutil.rmtree(tail_dir)
    fd = os.open(staged, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    envelope()
    _publish_prepared_directory(staged, root)
    fd = os.open(root.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    sealed = _receipt_from_proofs(root, result, _relocate_proofs(root, proofs))
    prepared = load_prepared_data(
        root,
        byte_enabled=False,
        expected_identity=identity,
        verification="structural",
        receipt=sealed,
    )
    _write_preparation_receipt(root, result["manifest_sha256"], telemetry, reused=False)
    return prepared


def _prepare_data(
    config: RunConfig,
    tokenizer: Tokenizer,
    *,
    resource_envelope: ResourceEnvelope | None = None,
    tokenizer_batch_documents: int = TOKENIZER_BATCH_DOCUMENTS,
    tokenizer_batch_source_bytes: int = TOKENIZER_BATCH_SOURCE_BYTES,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    observer: BottleneckObserver | None = None,
    prefix_from: PreparedPrefix | None = None,
    append_from: PreparedAppend | None = None,
    require_prepared: bool = False,
    before_packing: Callable[[], None] | None = None,
) -> PreparedData:
    """Prepare immutable IDs and causal sidecars."""
    tokenizer_batch_documents, tokenizer_batch_source_bytes = (
        validate_tokenizer_batch_limits(
            tokenizer_batch_documents, tokenizer_batch_source_bytes
        )
    )
    streaming = config.dataset.source in {"local_text", "snapshot"}
    if (
        streaming
        and resource_envelope is not None
        and not resource_envelope.spill_to_disk
    ):
        raise ValueError(
            "streaming preparation requires resource_envelope.spill_to_disk=true"
        )
    telemetry = PreparationTelemetry(config.dataset.cache_dir, observer=observer)
    if resource_envelope is not None:
        check_envelope(
            resource_envelope,
            workspace=config.dataset.cache_dir,
            rss_bytes=telemetry.snapshot()["current_rss_bytes"],
        )
    generic_snapshot = None
    token_mixture = None
    mixture_schedule = None
    validation_input = None
    reference_storage = config.training.mixture_prepared_storage == "references"
    if config.dataset.source == "local_token_mixture":
        from klab.corpus.mixture import verified_mixture_dataset

        if config.model.memory == "byte":
            raise ValueError("token-ID mixture has no verified byte-address sidecar")
        if config.dataset.validation_path is None:
            raise ValueError("token mixture requires a validation source")
        validation_input = SourceFile.capture(config.dataset.validation_path)
        token_mixture, mixture_schedule = verified_mixture_dataset(
            config.dataset, config.tokenizer.path, config.model.vocab_size
        )
        if not validation_input.unchanged():
            raise ValueError("mixture validation source changed during verification")
        if config.training.mixture_loader == "references" and mixture_schedule is None:
            raise ValueError(
                "training.mixture_loader=references requires a reference mixture schedule"
            )
        if (
            tokenizer.to_str()
            != Tokenizer.from_file(str(config.tokenizer.path)).to_str()
        ):
            raise ValueError(
                "supplied tokenizer differs from verified token mixture tokenizer"
            )
    if config.dataset.source == "snapshot":
        from klab.data.sources import verify_snapshot as verify_generic_snapshot

        generic_snapshot = verify_generic_snapshot(config.dataset)
    if config.dataset.source == "snapshot" or config.tokenizer.origin is not None:
        from klab.data.tokenizer import verify_run_tokenizer

        verify_run_tokenizer(
            config, proof_store=proof_store, verification_mode=verification_mode
        )
        if (
            tokenizer.to_str()
            != Tokenizer.from_file(str(config.tokenizer.path)).to_str()
        ):
            raise ValueError(
                "supplied tokenizer differs from verified snapshot tokenizer"
            )
    local_sources = LocalSources.for_dataset(config.dataset)
    export = (
        authenticate_release_export(
            config.dataset, proof_store=proof_store, verification_mode=verification_mode
        )
        if config.dataset.corpus_release_path is not None
        else None
    )
    corpus_export = export.binding if export is not None else None
    if (
        corpus_export is not None
        and corpus_export["vocab_size"] != config.model.vocab_size
    ):
        raise ValueError("corpus export vocabulary size does not match run model")
    if export is not None and local_sources is not None:
        local_sources.require_unchanged()
    source_store = proof_store if verification_mode == "verified_reuse" else None
    local_chat = (
        local_sources.identity(export=export, store=source_store, telemetry=telemetry)
        if local_sources is not None
        else None
    )
    missing_tokens = config.dataset.template.missing_special_tokens(tokenizer)
    if missing_tokens:
        raise ValueError(
            f"chat template {config.dataset.template.name!r} needs special tokens "
            f"the tokenizer lacks: {', '.join(missing_tokens)}; train the "
            "tokenizer with the same chat_template"
        )
    # Data caches depend on the preparation implementation, not training,
    # reporting or docs.
    source_digest = preparation_source_identity()
    cache_identity = {
        "dataset": prepared_dataset_identity(config.dataset),
        "local_chat_source": local_chat,
        **(
            {
                "token_mixture_receipt_sha256": _sha256(
                    config.dataset.mixture_output_path / "receipt.json"
                )
            }
            if token_mixture is not None
            else {}
        ),
        **({"corpus_export": corpus_export} if corpus_export is not None else {}),
        **(
            {
                "snapshot_source_sha256": hashlib.sha256(
                    canonical_json(generic_snapshot)
                ).hexdigest()
            }
            if generic_snapshot is not None
            else {}
        ),
        "packing": packing_identity(config),
        "packing_version": PACKING_VERSION,
        "source_identity_sha256": source_digest,
        "tokenizer_sha256": canonical_tokenizer_sha256(tokenizer),
    }
    binding = (
        {
            "dataset": {
                key: str(value.resolve()) if isinstance(value, Path) else value
                for key, value in config.dataset.model_dump(mode="python").items()
                if key
                in {
                    "source",
                    "train_path",
                    "validation_path",
                    "source_manifest_path",
                    "corpus_release_path",
                    "corpus_export_path",
                    "train_max_documents",
                    "validation_max_documents",
                    "train_max_tokens",
                    "validation_max_tokens",
                }
            },
            "tokenizer_path": str(config.tokenizer.path.resolve()),
            "packing": cache_identity["packing"],
            "packing_version": PACKING_VERSION,
        }
        if streaming
        else None
    )
    settings_digest = hashlib.sha256(canonical_json(cache_identity)).hexdigest()
    root = config.dataset.cache_dir / settings_digest[:16]
    if append_from is not None:
        return _prepare_verified_append(
            config,
            tokenizer,
            append_from,
            identity=cache_identity,
            root=root,
            telemetry=telemetry,
            resource_envelope=resource_envelope,
            tokenizer_batch_documents=tokenizer_batch_documents,
            tokenizer_batch_source_bytes=tokenizer_batch_source_bytes,
        )
    if prefix_from is not None:
        return _prepare_verified_prefix(
            config,
            tokenizer,
            prefix_from,
            identity=cache_identity,
            root=root,
            telemetry=telemetry,
            resource_envelope=resource_envelope,
        )
    manifest_path = root / "manifest.json"
    _train_path, _validation_path = root / "train.npy", root / "validation.npy"
    _train_supervision_path, _validation_supervision_path = (
        root / "train_supervision.npy",
        root / "validation_supervision.npy",
    )
    byte_enabled = config.model.memory == "byte"
    _train_byte_path, _validation_byte_path = (
        root / "train_byte_addresses.npy",
        root / "validation_byte_addresses.npy",
    )
    chunk_arrays = {"ids": np.dtype(np.int32)}
    if byte_enabled:
        chunk_arrays["byte_addresses"] = np.dtype(np.int32)
    recovered_receipt = None
    if streaming:
        assert binding is not None
        PreparationChunks.check_binding_collision(
            root.with_name(root.name + ".tmp"),
            cache_identity=cache_identity,
            binding=binding,
        )
        if (root / "staging.json").exists() or (root / "staging.json").is_symlink():
            telemetry.shard_workers = 0
            recovered_receipt = PreparationChunks.recover_published(
                root,
                cache_identity=cache_identity,
                binding=binding,
                arrays=chunk_arrays,
                telemetry=telemetry,
                proof_store=proof_store,
                verification_mode=verification_mode,
            )
    if (
        token_mixture is not None
        and verification_mode == "verified_reuse"
        and proof_store is not None
        and not require_prepared
        and not root.exists()
        and not root.is_symlink()
        and (publication := staged_prepared_publication(root, proof_store)) is not None
    ):
        staged, digest, staged_proofs = publication
        marker = staged / "manifest.json"
        if marker.is_symlink() or not marker.is_file():
            raise ValueError(
                f"missing or unsafe prepared publication manifest: {marker}"
            )
        staged_manifest = json.loads(marker.read_bytes())
        if (
            not isinstance(staged_manifest, dict)
            or staged_manifest.get("manifest_sha256") != digest
        ):
            raise ValueError(f"prepared publication manifest changed: {staged}")
        staged_receipt = _verified_receipt(
            staged,
            staged_manifest,
            cache_identity,
            byte_enabled=byte_enabled,
            verification="deep",
            receipt=None,
            telemetry=telemetry,
            proof_store=staged_proofs,
            verification_mode=verification_mode,
        )
        _publish_prepared_directory(staged, root)
        sync_directory(root.parent)
        recovered_receipt = _receipt_from_proofs(
            root, staged_manifest, _relocate_proofs(root, dict(staged_receipt.proofs))
        )
    if manifest_path.is_file():
        with (
            progress_phase(
                "data_cache_validation",
                completed_work=0,
                total_work=1,
                unit="cache_verifications",
                raw_counters={
                    "cache_reused": True,
                    "verification_only": True,
                    **telemetry.snapshot(),
                },
            ) as progress,
            (
                observer.phase(
                    "prepared_cache_validation",
                    host_kind="verification_bound",
                    cache_event="hit",
                )
                if observer is not None
                else nullcontext()
            ),
        ):
            cached = load_prepared_data(
                root,
                byte_enabled=byte_enabled,
                expected_identity=cache_identity,
                telemetry=telemetry,
                verification="deep" if recovered_receipt is None else "structural",
                receipt=recovered_receipt,
                proof_store=proof_store,
                verification_mode=verification_mode,
                mixture_schedule=mixture_schedule if reference_storage else None,
            )
            if (
                config.training.decision_brier_weight > 0
                and cached.decision_option_tokens is None
            ):
                raise ValueError(
                    "training.decision_brier_weight > 0 requires local_chat data "
                    "prepared with loss_mode='decision_kl'"
                )
            if export is not None:
                export.require_unchanged()
            if local_sources is not None:
                local_sources.require_unchanged()
            _write_preparation_receipt(
                root, cached.manifest["manifest_sha256"], telemetry, reused=True
            )
            progress.update(
                completed_work=1,
                total_work=1,
                unit="cache_verifications",
                raw_counters={
                    "cache_reused": True,
                    "verification_only": True,
                    **telemetry.snapshot(),
                },
            )
            return (
                replace(cached, mixture_schedule=mixture_schedule)
                if config.training.mixture_loader == "references"
                and not reference_storage
                else cached
            )
    if require_prepared:
        raise PreparedDataMissing(
            f"prepared data is not published at {root}; run `klab data prepare` "
            "with this config before training with --require-prepared"
        )
    if before_packing is not None:
        before_packing()
    if root.exists() or root.is_symlink():
        raise RuntimeError(f"unverified prepared-data destination exists: {root}")
    if local_sources is not None:
        assert local_chat is not None
        audit_local_sources(
            config.dataset,
            local_sources,
            local_chat,
            store=source_store,
            local_text_source_bytes=(
                tokenizer_batch_source_bytes
                if config.dataset.source == "local_text"
                else None
            ),
            telemetry=telemetry,
        )
    from klab.workspace_preflight import (
        check_storage,
        projected_data_bytes,
        require_storage,
    )

    if resource_envelope is not None:
        check_envelope(
            resource_envelope,
            workspace=root.parent,
            rss_bytes=telemetry.snapshot()["current_rss_bytes"],
        )
    writable_ancestor = root.parent
    while not writable_ancestor.exists():
        writable_ancestor = writable_ancestor.parent
    if not writable_ancestor.is_dir() or not os.access(
        writable_ancestor, os.W_OK | os.X_OK
    ):
        raise PermissionError(
            f"prepared-data spill root is not writable: {root.parent}"
        )
    mixture_checkpoint = None
    restored_splits = {}
    proofs: dict[str, VerifiedFile] = {}
    train_members = (
        ("train_supervision.npy", "train.schedule.bin", "train.records.jsonl")
        if reference_storage
        else ("train_supervision.npy", "train.npy")
    )
    validation_members = ("validation.npy", "validation_supervision.npy")
    validation_packing = (
        _validation_packing_members(config.dataset, validation_input)
        if validation_input is not None and verification_mode == "verified_reuse"
        else ()
    )
    retained_packing_bytes = 0
    mixture_proof_store = (
        proof_store
        if token_mixture is not None and verification_mode == "verified_reuse"
        else None
    )
    if mixture_proof_store is not None:
        mixture_checkpoint = PreparedMixtureCheckpoint.load(
            mixture_proof_store, root, settings_digest
        )
        if mixture_checkpoint is not None:
            for split, members in (
                ("train", train_members),
                ("validation", validation_members),
            ):
                restored = mixture_checkpoint.restore(split, members, hash_file=_sha256)
                if restored is not None:
                    split_proofs, stats, logical_array = restored
                    proofs.update(split_proofs)
                    restored_splits[split] = (stats, logical_array)
            retained_packing_bytes = mixture_checkpoint.clear_uncommitted(
                proofs,
                train_members + validation_members,
                packing_members=(
                    _mixture_packing_members(
                        config.dataset.train_max_tokens, not reference_storage
                    )
                    if "train" not in restored_splits
                    else ()
                )
                + (validation_packing if "validation" not in restored_splits else ()),
            )
            telemetry.reused_assembly_bytes += sum(
                proof.size_bytes for proof in proofs.values()
            )
    projected_bytes = projected_data_bytes(
        config,
        include_train="train" not in restored_splits,
        include_validation="validation" not in restored_splits,
    )
    if (
        mixture_proof_store is not None
        and "train" not in restored_splits
        and _mixture_packing_members(
            config.dataset.train_max_tokens, not reference_storage
        )
    ):
        bytes_per_record = 24 if "row_layout" in token_mixture else 8
        projected_bytes += bytes_per_record * token_mixture["records"] + 128
    require_storage(
        [
            check_storage(
                root, projected_bytes=max(0, projected_bytes - retained_packing_bytes)
            )
        ]
    )
    temporary_root = root.with_name(root.name + ".tmp")
    chunks_owner = None
    token_stores = None
    if (
        TOKEN_STORE_ENABLED
        and config.dataset.source == "local_text"
        and not byte_enabled
        and _documents_encode_independently(tokenizer)
    ):
        assert local_chat is not None
        token_stores = _token_stores(
            config,
            tokenizer,
            local_chat,
            tokenizer_batch_source_bytes=tokenizer_batch_source_bytes,
            resource_envelope=resource_envelope,
            telemetry=telemetry,
        )
    if token_stores is not None:
        # Tokens come from the reusable store, so staging holds only the final
        # arrays; it is removed if anything fails before publication.
        root.parent.mkdir(parents=True, exist_ok=True)
        temporary_root = Path(
            tempfile.mkdtemp(prefix=f".{root.name}-", dir=root.parent)
        )
        staged = _STORE_STAGING.get()
        if staged is not None:
            staged.append(temporary_root)
    elif streaming:
        assert binding is not None
        chunks_owner = PreparationChunks(
            temporary_root,
            cache_identity=cache_identity,
            binding=binding,
            arrays=chunk_arrays,
            telemetry=telemetry,
            proof_store=proof_store,
            verification_mode=verification_mode,
        )
    elif token_mixture is not None:
        assert validation_input is not None
        if mixture_checkpoint is not None:
            temporary_root = mixture_checkpoint.root
        else:
            root.parent.mkdir(parents=True, exist_ok=True)
            temporary_root = Path(
                tempfile.mkdtemp(prefix=f".{root.name}-", dir=root.parent)
            )
            if mixture_proof_store is not None and not mixture_proof_store.read_only:
                mixture_checkpoint = PreparedMixtureCheckpoint.start(
                    mixture_proof_store, root, settings_digest, temporary_root
                )
    else:
        if temporary_root.exists() or temporary_root.is_symlink():
            raise RuntimeError(
                f"incomplete prepared-data sibling exists: {temporary_root}"
            )
        temporary_root.mkdir(parents=True, exist_ok=False)
    logical_train = None
    settings = (
        {
            "byte_table_size": config.model.memory_table_size,
            "byte_ngram_size": config.model.memory_ngram_size,
        }
        if byte_enabled
        else {}
    )
    train_role_arr: np.ndarray | None = None
    validation_role_arr: np.ndarray | None = None
    train_decision_idx_arr: np.ndarray | None = None
    train_decision_tgt_arr: np.ndarray | None = None
    validation_decision_idx_arr: np.ndarray | None = None
    validation_decision_tgt_arr: np.ndarray | None = None
    decision_option_tokens_arr: tuple[int, ...] | None = None
    if token_stores is not None:
        results = {}
        for split, (store, documents, tokens) in token_stores.items():
            proofs[f"{split}.npy"] = _copy_from_token_store(
                store, tokens, temporary_root / f"{split}.npy", telemetry
            )
            results[split] = {
                "acquired_documents": documents,
                "retained_documents": documents,
                "skipped_documents": 0,
                "truncated_documents": 0,
                "output_tokens": tokens,
                "artifact_bytes": proofs[f"{split}.npy"].size_bytes,
                "artifact_files": 1,
            }
            telemetry.records += documents
            telemetry.output_tokens += tokens
            telemetry.logical_output_bytes += proofs[f"{split}.npy"].size_bytes
            telemetry.shards[split] = {
                "token_store": str(store.root),
                "token_store_shards": len(store.shards),
            }
        train_stats = results["train"]
        validation_stats = results["validation"]
        train = np.load(temporary_root / "train.npy", mmap_mode="r", allow_pickle=False)
        validation = np.load(
            temporary_root / "validation.npy", mmap_mode="r", allow_pickle=False
        )
    elif config.dataset.source in {"local_text", "snapshot"}:
        assert chunks_owner is not None
        serial_reason = _serial_encoding_reason(tokenizer)
        parallel_supported = serial_reason is None
        if serial_reason is not None:
            print(
                "klab: tokenizing with one worker and without the reusable "
                f"token store, because {serial_reason}",
                file=sys.stderr,
            )
        results = {}
        workers = None
        telemetry.shard_workers = 0
        with chunks_owner, ExitStack() as encoding:
            for split in ("train", "validation"):
                chunks = chunks_owner.open_split(split)
                measured = PreparationTelemetry(temporary_root)
                chunks.telemetry = measured
                if workers is None and not chunks.ready_for_assembly:
                    workers = encoding.enter_context(
                        PreparationWorkers(
                            tokenizer,
                            temporary_root,
                            envelope=resource_envelope,
                            parallel_supported=parallel_supported,
                            token_budget=config.dataset.train_max_tokens
                            + config.dataset.validation_max_tokens,
                        )
                    )
                    telemetry.shard_workers = workers.count
                    telemetry.tokenizer_host_work_plan = asdict(workers.plan)
                    telemetry.tokenizer_rayon_threads = sum(
                        e.rayon_threads for e in workers.encoders
                    )
                count = getattr(config.dataset, f"{split}_max_documents")
                if generic_snapshot is not None:
                    count = min(count, generic_snapshot["splits"][split]["count"])
                diagnostics = {}
                if chunks.ready_for_assembly:
                    split_proofs, stats = chunks.finish()
                    proofs.update(split_proofs)
                elif workers is not None and workers.count > 1:
                    eos = tokenizer.token_to_id("<eos>")
                    if eos is None:
                        raise ValueError("tokenizer has no <eos> special token")
                    stats, shard_proofs, diagnostics = collect_parallel_stream(
                        _source_documents(
                            config.dataset,
                            split,
                            local_text_source_bytes=tokenizer_batch_source_bytes
                            if config.dataset.source == "local_text"
                            else None,
                            tokenizer=tokenizer,
                        ),
                        chunks,
                        workers,
                        selected_documents=count,
                        max_tokens=getattr(config.dataset, f"{split}_max_tokens"),
                        batch_documents=tokenizer_batch_documents,
                        batch_source_bytes=tokenizer_batch_source_bytes,
                        transform=partial(_streaming_values, eos=eos, **settings),
                        telemetry=measured,
                    )
                    proofs.update(shard_proofs)
                else:
                    assert workers is not None
                    stats = _collect_streaming(
                        config.dataset,
                        tokenizer,
                        split,
                        temporary_root,
                        selected_documents=count,
                        resource_envelope=resource_envelope,
                        telemetry=measured,
                        encoder=workers.encoders[0],
                        tokenizer_batch_documents=tokenizer_batch_documents,
                        tokenizer_batch_source_bytes=tokenizer_batch_source_bytes,
                        proofs=proofs,
                        chunks=chunks,
                        **settings,
                    )
                results[split] = stats
                telemetry.shards[split] = {**measured.snapshot(), **diagnostics}
                for name in (
                    "records",
                    "source_bytes",
                    "output_tokens",
                    "logical_input_bytes",
                    "logical_output_bytes",
                    "reused_input_bytes",
                    "reused_assembly_bytes",
                ):
                    setattr(
                        telemetry,
                        name,
                        getattr(telemetry, name) + getattr(measured, name),
                    )
                for name, elapsed in measured.durations.items():
                    telemetry.add(name, elapsed)
            if workers is not None:
                telemetry.workers = workers.snapshot()
        train_stats = results["train"]
        validation_stats = results["validation"]
        train = np.load(temporary_root / "train.npy", mmap_mode="r", allow_pickle=False)
        validation = np.load(
            temporary_root / "validation.npy", mmap_mode="r", allow_pickle=False
        )
    elif token_mixture is not None:
        if "train" in restored_splits:
            train_stats, logical_train = restored_splits["train"]
            train = (
                None
                if reference_storage
                else np.load(
                    temporary_root / "train.npy", mmap_mode="r", allow_pickle=False
                )
            )
        else:
            train, train_supervision, train_stats = collect_token_mixture(
                config,
                tokenizer,
                token_mixture,
                temporary_root,
                proofs=proofs,
                schedule=mixture_schedule,
                store_train=not reference_storage,
                checkpoint=mixture_checkpoint,
                telemetry=telemetry,
            )
            if reference_storage:
                from klab.owned_copy import owned_copy

                assert mixture_schedule is not None
                schedule = mixture_schedule.schedule
                records = schedule.path.with_name("train.records.jsonl")
                proofs[schedule.path.name] = owned_copy(
                    schedule.path, temporary_root / schedule.path.name, proof=schedule
                ).proof
                proofs[records.name] = owned_copy(
                    records,
                    temporary_root / records.name,
                    expected_sha256=token_mixture["train_records_sha256"],
                ).proof
                logical_train = train.metadata()
            if mixture_checkpoint is not None:
                mixture_checkpoint.seal(
                    "train",
                    {name: proofs[name] for name in train_members},
                    train_stats,
                    logical_array=logical_train,
                )
        train_byte = None
        if "validation" in restored_splits:
            validation_stats, _ = restored_splits["validation"]
            validation = np.load(
                temporary_root / "validation.npy", mmap_mode="r", allow_pickle=False
            )
        else:
            validation, validation_supervision, validation_byte, validation_stats = (
                _collect(
                    config.dataset,
                    tokenizer,
                    "validation",
                    root=temporary_root,
                    proofs=proofs,
                    frontier=(
                        mixture_checkpoint.packing_frontier(
                            "validation", validation_input.resolved
                        )
                        if mixture_checkpoint is not None and validation_packing
                        else None
                    ),
                    input_file=validation_input,
                    telemetry=telemetry,
                    **settings,
                )
            )
            if not validation_input.unchanged():
                raise ValueError("mixture validation source changed during packing")
            if mixture_checkpoint is not None:
                mixture_checkpoint.seal(
                    "validation",
                    {name: proofs[name] for name in validation_members},
                    validation_stats,
                )
    elif config.dataset.source == "local_preference":
        train_role_arr = validation_role_arr = None
        train, train_supervision, train_byte, train_stats = _collect_pairs(
            config.dataset, tokenizer, "train", config.training.seq_len
        )
        validation, validation_supervision, validation_byte, validation_stats = (
            _collect_pairs(
                config.dataset, tokenizer, "validation", config.training.seq_len
            )
        )
    else:
        train_role_chunks: list[np.ndarray] = []
        validation_role_chunks: list[np.ndarray] = []
        collect_roles = config.dataset.source == "local_chat"
        isolate_seq_len = (
            config.training.seq_len if config.training.isolate_documents else None
        )
        train_decisions: dict[str, object] | None = (
            {
                "option_token_ids": None,
                "index": [],
                "targets": [],
                "saw_decision_kl": False,
                "saw_other_supervised": False,
            }
            if collect_roles
            else None
        )
        validation_decisions: dict[str, object] | None = (
            {
                "option_token_ids": None,
                "index": [],
                "targets": [],
                "saw_decision_kl": False,
                "saw_other_supervised": False,
            }
            if collect_roles
            else None
        )
        train, train_supervision, train_byte, train_stats = _collect(
            config.dataset,
            tokenizer,
            "train",
            role_ids_sink=train_role_chunks if collect_roles else None,
            isolate_seq_len=isolate_seq_len,
            decisions_sink=train_decisions,
            **settings,
        )
        validation, validation_supervision, validation_byte, validation_stats = (
            _collect(
                config.dataset,
                tokenizer,
                "validation",
                role_ids_sink=validation_role_chunks if collect_roles else None,
                isolate_seq_len=isolate_seq_len,
                decisions_sink=validation_decisions,
                **settings,
            )
        )
        train_role_arr = (
            np.concatenate(train_role_chunks)
            if train_role_chunks
            and sum(len(c) for c in train_role_chunks) == len(train)
            else None
        )
        validation_role_arr = (
            np.concatenate(validation_role_chunks)
            if validation_role_chunks
            and sum(len(c) for c in validation_role_chunks) == len(validation)
            else None
        )
        if (
            train_decisions is not None
            and validation_decisions is not None
            and (
                train_decisions["saw_decision_kl"]
                or validation_decisions["saw_decision_kl"]
            )
        ):
            if (
                not train_decisions["saw_decision_kl"]
                or not validation_decisions["saw_decision_kl"]
                or train_decisions["saw_other_supervised"]
                or validation_decisions["saw_other_supervised"]
                or not train_decisions["targets"]
                or not validation_decisions["targets"]
            ):
                raise ValueError(
                    "decision_kl requires both train and validation splits to "
                    "supervise decision_kl conversations exclusively"
                )
            decision_option_tokens_arr = train_decisions["option_token_ids"]
            train_decision_idx_arr = np.asarray(
                train_decisions["index"], dtype=np.int32
            )
            train_decision_tgt_arr = np.asarray(
                train_decisions["targets"], dtype=np.float32
            )
            validation_decision_idx_arr = np.asarray(
                validation_decisions["index"], dtype=np.int32
            )
            validation_decision_tgt_arr = np.asarray(
                validation_decisions["targets"], dtype=np.float32
            )
    roles_enabled = train_role_arr is not None and validation_role_arr is not None
    decisions_enabled = (
        train_decision_idx_arr is not None
        and train_decision_tgt_arr is not None
        and validation_decision_idx_arr is not None
        and validation_decision_tgt_arr is not None
        and decision_option_tokens_arr is not None
    )
    if config.training.decision_brier_weight > 0 and not decisions_enabled:
        raise ValueError(
            "training.decision_brier_weight > 0 requires local_chat data prepared "
            "with loss_mode='decision_kl'"
        )
    unpadded = (
        config.training.matched_stories is not None
        and config.training.matched_stories.unpadded_documents
    )
    if unpadded:
        from klab.data.story_packing import MatchedStoryDataset

        eos = tokenizer.token_to_id("<eos>")
        if eos is None:
            raise ValueError("whole-document preparation requires EOS")
        for values in (train, validation):
            MatchedStoryDataset(
                values,
                config.training.seq_len,
                eos,
                layout="story",
                targets_per_update=1,
                unpadded_documents=True,
            )
    else:
        train_positions = (
            logical_train["tokens"] if logical_train is not None else len(train)
        )
        if min(train_positions, len(validation)) < config.training.seq_len + 1:
            raise ValueError("prepared split lacks a full next-token block")
    mask_enabled = (
        config.training.isolate_documents
        or decisions_enabled
        or config.dataset.source
        in {
            "local_token_mixture",
            "local_preference",
        }
        or (
            config.dataset.source == "local_chat"
            and (
                not bool(np.all(train_supervision))
                or not bool(np.all(validation_supervision))
            )
        )
    )
    if config.dataset.source not in {
        "local_text",
        "snapshot",
        "local_token_mixture",
    }:
        proofs["train.npy"] = _atomic_array(temporary_root / "train.npy", train)
        proofs["validation.npy"] = _atomic_array(
            temporary_root / "validation.npy", validation
        )
        if mask_enabled:
            proofs["train_supervision.npy"] = _atomic_array(
                temporary_root / "train_supervision.npy", train_supervision
            )
            proofs["validation_supervision.npy"] = _atomic_array(
                temporary_root / "validation_supervision.npy", validation_supervision
            )
        if byte_enabled:
            assert train_byte is not None and validation_byte is not None
            proofs["train_byte_addresses.npy"] = _atomic_array(
                temporary_root / "train_byte_addresses.npy", train_byte
            )
            proofs["validation_byte_addresses.npy"] = _atomic_array(
                temporary_root / "validation_byte_addresses.npy", validation_byte
            )
        if roles_enabled:
            assert train_role_arr is not None and validation_role_arr is not None
            proofs["train_role_ids.npy"] = _atomic_array(
                temporary_root / "train_role_ids.npy", train_role_arr
            )
            proofs["validation_role_ids.npy"] = _atomic_array(
                temporary_root / "validation_role_ids.npy", validation_role_arr
            )
        if decisions_enabled:
            assert (
                train_decision_idx_arr is not None
                and train_decision_tgt_arr is not None
                and validation_decision_idx_arr is not None
                and validation_decision_tgt_arr is not None
            )
            proofs["train_decision_index.npy"] = _atomic_array(
                temporary_root / "train_decision_index.npy", train_decision_idx_arr
            )
            proofs["train_decision_targets.npy"] = _atomic_array(
                temporary_root / "train_decision_targets.npy", train_decision_tgt_arr
            )
            proofs["validation_decision_index.npy"] = _atomic_array(
                temporary_root / "validation_decision_index.npy",
                validation_decision_idx_arr,
            )
            proofs["validation_decision_targets.npy"] = _atomic_array(
                temporary_root / "validation_decision_targets.npy",
                validation_decision_tgt_arr,
            )
    attributions = {
        "huggingface": {
            "license": config.dataset.license,
            "source_attribution": f"{config.dataset.dataset_id}@{config.dataset.revision}",
        },
        "local_chat": {
            "license": config.dataset.license,
            "source_attribution": "user-provided local_chat",
        },
        "local_preference": {
            "license": config.dataset.license,
            "source_attribution": "user-provided local_preference",
        },
        "local_text": {
            "license": config.dataset.license,
            "source_attribution": "frozen corpus local_text export",
        },
        "local_token_mixture": {
            "license": config.dataset.license,
            "source_attribution": "verified frozen corpus token mixture",
        },
        "snapshot": {
            "license": config.dataset.license,
            "source_attribution": "declarative pinned dataset snapshot",
        },
        "synthetic": {
            "license": "synthetic fixture",
            "source_attribution": "klab synthetic"
            if config.dataset.synthetic_task == "stories"
            else f"klab {config.dataset.synthetic_task}",
        },
    }

    def metadata(path: Path, **kwargs: object) -> dict[str, object]:
        values = np.load(path, mmap_mode="r", allow_pickle=False)
        proof = proofs[path.name]
        expected_dtype = np.dtype(kwargs.get("dtype", np.int32))
        if values.ndim != kwargs.get("dimensions", 1) or values.dtype != expected_dtype:
            raise ValueError(f"packed array has unexpected shape or dtype: {path}")
        return {
            "dtype": values.dtype.name,
            "shape": list(values.shape),
            "tokens": int(values.shape[0]),
            "sha256": proof.sha256,
            "size_bytes": proof.size_bytes,
        }

    manifest = {
        "packing_version": PACKING_VERSION,
        "cache_identity": cache_identity,
        **(
            {"dataset_snapshot": generic_snapshot}
            if generic_snapshot is not None
            else {}
        ),
        "source": config.dataset.source,
        "revision": config.dataset.revision,
        "dataset_config": config.dataset.dataset_config,
        **({"token_mixture": token_mixture} if token_mixture is not None else {}),
        **(
            {
                "train_reference": {
                    "cache_root": str(mixture_schedule.cache_root),
                    "seq_len": config.training.seq_len,
                    "bos": tokenizer.token_to_id("<bos>"),
                    "pad": tokenizer.token_to_id("<pad>"),
                }
            }
            if reference_storage
            else {}
        ),
        **(
            {"repeat_token_symbols": len(repeat_symbols(tokenizer))}
            if config.dataset.source == "synthetic"
            and config.dataset.synthetic_task == "repeat_token"
            else {}
        ),
        **attributions[config.dataset.source],
        **({"corpus_export": corpus_export} if corpus_export is not None else {}),
        "tokenizer_sha256": canonical_tokenizer_sha256(tokenizer),
        "settings_sha256": settings_digest,
        "source_identity_sha256": source_identity()["sha256"],
        "train": {
            **train_stats,
            **(
                logical_train
                if logical_train is not None
                else metadata(temporary_root / "train.npy")
            ),
        },
        "validation": {
            **validation_stats,
            **metadata(temporary_root / "validation.npy"),
        },
        "supervision": {"kind": "all_tokens"}
        if not mask_enabled
        else {
            "kind": "token-loss-mask-v1",
            "train": metadata(
                temporary_root / "train_supervision.npy", dtype=np.dtype(bool)
            ),
            "validation": metadata(
                temporary_root / "validation_supervision.npy", dtype=np.dtype(bool)
            ),
        },
        "byte_addressing": None
        if not byte_enabled
        else {
            "kind": "raw-utf8-suffix-v1",
            "table_size": config.model.memory_table_size,
            "ngram_size": config.model.memory_ngram_size,
            "train": metadata(temporary_root / "train_byte_addresses.npy"),
            "validation": metadata(temporary_root / "validation_byte_addresses.npy"),
        },
        **(
            {
                "role_ids": {
                    "kind": "role-ids-v1",
                    "train": metadata(
                        temporary_root / "train_role_ids.npy", dtype=np.dtype(np.uint8)
                    ),
                    "validation": metadata(
                        temporary_root / "validation_role_ids.npy",
                        dtype=np.dtype(np.uint8),
                    ),
                }
            }
            if roles_enabled
            else {}
        ),
        **(
            {
                "decision_targets": {
                    "kind": "legal-option-probs-v1",
                    "option_token_ids": list(decision_option_tokens_arr or ()),
                    "train_index": metadata(
                        temporary_root / "train_decision_index.npy"
                    ),
                    "train_targets": metadata(
                        temporary_root / "train_decision_targets.npy",
                        dtype=np.dtype(np.float32),
                        dimensions=2,
                    ),
                    "validation_index": metadata(
                        temporary_root / "validation_decision_index.npy"
                    ),
                    "validation_targets": metadata(
                        temporary_root / "validation_decision_targets.npy",
                        dtype=np.dtype(np.float32),
                        dimensions=2,
                    ),
                }
            }
            if decisions_enabled
            else {}
        ),
    }
    manifest["manifest_sha256"] = hashlib.sha256(canonical_json(manifest)).hexdigest()
    if resource_envelope is not None:
        check_envelope(
            resource_envelope,
            workspace=temporary_root,
            rss_bytes=telemetry.snapshot()["current_rss_bytes"],
            pending_workers=0,
            queue_depth=0,
        )
    manifest_path = temporary_root / "manifest.json"
    if export is not None:
        export.require_unchanged()
    if local_sources is not None:
        local_sources.require_unchanged()
    finalize_started = time.monotonic()
    write_canonical_json(manifest_path, manifest, exclusive=True)
    staging_fd = os.open(temporary_root, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(staging_fd)
    finally:
        os.close(staging_fd)
    telemetry.add("finalize_fsync_seconds", time.monotonic() - finalize_started)
    root.parent.mkdir(parents=True, exist_ok=True)
    if resource_envelope is not None:
        check_envelope(
            resource_envelope,
            workspace=root.parent,
            rss_bytes=telemetry.snapshot()["current_rss_bytes"],
            pending_workers=0,
            queue_depth=0,
        )
    finalize_started = time.monotonic()
    cleanup = (
        chunks_owner.prepare_publication(root, manifest, proofs)
        if chunks_owner is not None
        else None
    )
    if (
        token_mixture is not None
        and proof_store is not None
        and verification_mode == "verified_reuse"
    ):
        sealed = _receipt_from_proofs(temporary_root, manifest, proofs)
        record_prepared_publication(
            proof_store, temporary_root, root, sealed.manifest_sha256, proofs
        )
    _publish_prepared_directory(temporary_root, root)
    directory_fd = os.open(root.parent, os.O_RDONLY)
    try:
        os.fsync(directory_fd)
    finally:
        os.close(directory_fd)
    telemetry.add("finalize_fsync_seconds", time.monotonic() - finalize_started)
    relocated = _relocate_proofs(root, proofs)
    if chunks_owner is not None:
        assert cleanup is not None
        chunks_owner.cleanup_published(root, cleanup)
    with (
        progress_phase(
            "data_cache_validation",
            completed_work=0,
            total_work=1,
            unit="cache_verifications",
            raw_counters=telemetry.snapshot(),
        ) as progress,
        (
            observer.phase(
                "prepared_publication_validation",
                host_kind="verification_bound",
                cache_event="miss",
            )
            if observer is not None
            else nullcontext()
        ),
    ):
        sealed = _receipt_from_proofs(root, manifest, relocated)
        prepared = load_prepared_data(
            root,
            byte_enabled=byte_enabled,
            expected_identity=cache_identity,
            telemetry=telemetry,
            verification="structural",
            receipt=sealed,
            proof_store=proof_store,
            verification_mode=verification_mode,
            mixture_schedule=mixture_schedule if reference_storage else None,
        )
        _write_preparation_receipt(
            root, manifest["manifest_sha256"], telemetry, reused=False
        )
        progress.update(
            completed_work=1,
            total_work=1,
            unit="cache_verifications",
            raw_counters=telemetry.snapshot(),
        )
    return (
        replace(prepared, mixture_schedule=mixture_schedule)
        if config.training.mixture_loader == "references" and not reference_storage
        else prepared
    )


@_discard_store_staging_on_failure
def prepare_data(
    config: RunConfig,
    tokenizer: Tokenizer,
    *,
    resource_envelope: ResourceEnvelope | None = None,
    tokenizer_batch_documents: int = TOKENIZER_BATCH_DOCUMENTS,
    tokenizer_batch_source_bytes: int = TOKENIZER_BATCH_SOURCE_BYTES,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    observer: BottleneckObserver | None = None,
    prefix_from: PreparedPrefix | None = None,
    append_from: PreparedAppend | None = None,
    require_prepared: bool = False,
    before_packing: Callable[[], None] | None = None,
) -> PreparedData:
    """Prepare data and mark only new caches owned by the selected workspace.

    ``prefix_from`` explicitly derives a smaller, whole-document local_text
    selection from a pinned parent cache. Sources and parent bytes are verified;
    validation is unchanged and no document is re-encoded. Other dataset kinds,
    masks and sidecars are deliberately rejected.

    ``append_from`` authenticates a same-producer complete raw JSONL prefix,
    copies historical IDs unchanged and encodes only the fresh complete tail.
    Matched-story callers must freeze the parent update boundary; full-state
    continuation additionally verifies the historical group settings/cursor.

    ``require_prepared`` refuses to tokenize or pack: an already published cache
    is verified and returned, and a miss raises ``PreparedDataMissing``.

    ``before_packing`` runs only on a cache miss, before any tokenization or
    allocation, so a caller can refuse work it could not finish.
    """
    if prefix_from is not None and append_from is not None:
        raise ValueError("prepared prefix and append are mutually exclusive")
    if config.model.memory_token_mapping is not None:
        from klab.memory_tokenizer import validate_memory_token_map

        validate_memory_token_map(
            config.model.memory_token_mapping.model_dump(mode="json"),
            tokenizer_path=config.tokenizer.path,
        )
        from klab.data.tokenizer import load_tokenizer

        if canonical_tokenizer_sha256(tokenizer) != canonical_tokenizer_sha256(
            load_tokenizer(config.tokenizer.path)
        ):
            raise ValueError(
                "memory mapping tokenizer object differs from configured tokenizer"
            )
    tokenizer_batch_documents, tokenizer_batch_source_bytes = (
        validate_tokenizer_batch_limits(
            tokenizer_batch_documents, tokenizer_batch_source_bytes
        )
    )
    if resource_envelope is not None:
        if (
            config.dataset.source in {"local_text", "snapshot"}
            and not resource_envelope.spill_to_disk
        ):
            raise ValueError(
                "streaming preparation requires resource_envelope.spill_to_disk=true"
            )
        check_envelope(
            resource_envelope,
            workspace=config.dataset.cache_dir,
            rss_bytes=current_process_rss_bytes(),
        )
    workspace = ensure_work_dir()
    base = config.dataset.cache_dir
    if (
        base.is_symlink()
        or not base.resolve().is_relative_to(workspace)
        or base.resolve() == workspace
    ):
        with (
            workspace_lock(base),
            observer.phase("data_prepare") if observer is not None else nullcontext(),
        ):
            return _prepare_data(
                config,
                tokenizer,
                resource_envelope=resource_envelope,
                tokenizer_batch_documents=tokenizer_batch_documents,
                tokenizer_batch_source_bytes=tokenizer_batch_source_bytes,
                proof_store=proof_store,
                verification_mode=verification_mode,
                observer=observer,
                prefix_from=prefix_from,
                append_from=append_from,
                require_prepared=require_prepared,
                before_packing=before_packing,
            )
    with (
        workspace_lock(base),
        workspace_lock(workspace),
        observer.phase("data_prepare") if observer is not None else nullcontext(),
    ):
        existing = {child.name for child in base.iterdir()} if base.is_dir() else set()
        prepared = _prepare_data(
            config,
            tokenizer,
            resource_envelope=resource_envelope,
            tokenizer_batch_documents=tokenizer_batch_documents,
            tokenizer_batch_source_bytes=tokenizer_batch_source_bytes,
            proof_store=proof_store,
            verification_mode=verification_mode,
            observer=observer,
            prefix_from=prefix_from,
            append_from=append_from,
            require_prepared=require_prepared,
            before_packing=before_packing,
        )
        if prepared.root.name not in existing:
            mark_prepared_cache(workspace, prepared.root)
        return prepared


def _supervised_blocks(
    supervision: np.ndarray, candidates: int, seq_len: int
) -> np.ndarray:
    """Indices of full blocks with at least one supervised target, in bounded chunks."""
    chunk = max(1, (1 << 26) // seq_len)
    kept = [np.empty(0, dtype=np.int64)]
    for first in range(0, candidates, chunk):
        last = min(candidates, first + chunk)
        targets = np.asarray(supervision[first * seq_len + 1 : last * seq_len + 1])
        kept.append(
            first + np.flatnonzero(targets.reshape(last - first, seq_len).any(axis=1))
        )
    return np.concatenate(kept).astype(np.int64, copy=False)


class TokenBlockDataset:
    def __init__(
        self,
        ids: np.ndarray | ReferencedTokenArray,
        seq_len: int,
        byte_addresses: np.ndarray | None = None,
        supervision: np.ndarray | None = None,
        loss_weights: np.ndarray | None = None,
        rho1_metadata: Mapping[str, object] | None = None,
        role_ids: np.ndarray | None = None,
        decision_index: np.ndarray | None = None,
        decision_targets: np.ndarray | None = None,
        decision_option_tokens: tuple[int, ...] | None = None,
    ) -> None:
        if ids.ndim != 1 or ids.dtype != np.dtype(np.int32):
            raise ValueError("packed IDs must be one-dimensional int32")
        if supervision is not None and (
            supervision.ndim != 1
            or supervision.dtype != np.dtype(bool)
            or len(supervision) != len(ids)
        ):
            raise ValueError(
                "supervision mask must be one-dimensional bool aligned with IDs"
            )
        if byte_addresses is not None and len(byte_addresses) != len(ids):
            raise ValueError("byte address array must align with packed IDs")
        if loss_weights is not None and len(loss_weights) != len(ids):
            raise ValueError("loss weights array must align with packed IDs")
        if role_ids is not None and len(role_ids) != len(ids):
            raise ValueError("role_ids array must align with packed IDs")
        if (decision_index is None) != (decision_targets is None) or (
            decision_index is None
        ) != (decision_option_tokens is None):
            raise ValueError(
                "decision_index, decision_targets, and decision_option_tokens "
                "must be set together"
            )
        if decision_index is not None and len(decision_index) != len(ids):
            raise ValueError("decision_index array must align with packed IDs")
        if decision_targets is not None and (
            decision_targets.ndim != 2 or decision_targets.shape[1] != 27
        ):
            raise ValueError("decision_targets array must have shape [N, 27]")
        self.ids, self.seq_len = ids, seq_len
        self.byte_addresses, self.supervision = byte_addresses, supervision
        self.loss_weights = loss_weights
        self.rho1_metadata = rho1_metadata
        self.role_ids = role_ids
        self.decision_index = decision_index
        self.decision_targets = decision_targets
        self.decision_option_tokens = decision_option_tokens
        candidates = (len(ids) - 1) // seq_len
        self.block_indices = (
            np.arange(candidates, dtype=np.int64)
            if supervision is None
            else _supervised_blocks(supervision, candidates, seq_len)
        )

    def __len__(self) -> int:
        return len(self.block_indices)

    def exposure_supply(self) -> dict[str, int]:
        """One prepared-data pass, using the same full blocks and target mask."""
        full_blocks = max(0, (len(self.ids) - 1) // self.seq_len)
        end = 1 + full_blocks * self.seq_len
        targets = (
            full_blocks * self.seq_len
            if self.supervision is None
            else int(np.count_nonzero(self.supervision[1:end]))
        )
        return {
            "raw_packed_positions": len(self.ids),
            "full_blocks": full_blocks,
            "eligible_blocks": len(self),
            "zero_target_blocks_skipped": full_blocks - len(self),
            "trailing_target_positions": max(0, len(self.ids) - end),
            "usable_supervised_targets_per_pass": targets,
        }

    def advise(self, indices: Sequence[int]) -> None:
        """Ask the kernel to start reading these blocks; never changes results.

        Training reads each update's blocks at random offsets of a memory-mapped
        file. Cold pages cost a disk read on the critical path while every
        device waits, so the trainer announces the next update's blocks and the
        kernel reads them while the current update computes. Arrays that are not
        memory-mapped, and platforms without ``madvise``, are left alone.
        """
        for array in (
            self.ids,
            self.supervision,
            self.byte_addresses,
            self.loss_weights,
            self.decision_index,
        ):
            mapped = getattr(array, "_mmap", None)
            if mapped is None or not hasattr(mapped, "madvise"):
                continue
            base = getattr(array, "offset", 0)
            width = array.dtype.itemsize
            for index in indices:
                start = base + int(self.block_indices[index]) * self.seq_len * width
                aligned = start - start % mmap.ALLOCATIONGRANULARITY
                length = min(
                    start + (self.seq_len + 1) * width - aligned,
                    mapped.size() - aligned,
                )
                if length > 0:
                    try:
                        mapped.madvise(mmap.MADV_WILLNEED, aligned, length)
                    except OSError, ValueError:
                        return

    def numpy_block(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        block = int(self.block_indices[index])
        start = block * self.seq_len
        values = np.asarray(self.ids[start : start + self.seq_len + 1], dtype=np.int64)
        targets = values[1:].copy()
        if self.supervision is not None:
            targets[~self.supervision[start + 1 : start + self.seq_len + 1]] = -100
        addresses = (
            None
            if self.byte_addresses is None
            else np.asarray(
                self.byte_addresses[start : start + self.seq_len], dtype=np.int64
            )
        )
        return values[:-1], targets, addresses

    def numpy_microblock(
        self, index: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        return self.numpy_block(index)

    def numpy_block_loss_weights(self, index: int) -> np.ndarray | None:
        """Per-target offline reference losses ``[seq_len]`` in float32, or None."""
        if self.loss_weights is None:
            return None
        block = int(self.block_indices[index])
        start = block * self.seq_len
        raw = np.asarray(self.loss_weights[start + 1 : start + self.seq_len + 1])
        if raw.dtype == np.dtype(np.uint8):
            max_nats = float(
                (self.rho1_metadata or {}).get("quantization_max_nats") or 16.0
            )
            return raw.astype(np.float32) * (max_nats / 255.0)
        return raw.astype(np.float32)

    def numpy_block_role_ids(self, index: int) -> np.ndarray | None:
        """Per-input instruction-hierarchy role IDs ``[seq_len]`` in int64, or None."""
        if self.role_ids is None:
            return None
        block = int(self.block_indices[index])
        start = block * self.seq_len
        return np.asarray(self.role_ids[start : start + self.seq_len], dtype=np.int64)

    def numpy_block_decisions(self, index: int) -> np.ndarray | None:
        """Per-target legal-option target probabilities + weight ``[seq_len, 27]`` in float32, or None."""
        if self.decision_index is None or self.decision_targets is None:
            return None
        block = int(self.block_indices[index])
        start = block * self.seq_len
        idx = np.asarray(
            self.decision_index[start + 1 : start + self.seq_len + 1], dtype=np.int64
        )
        out = np.full((self.seq_len, 27), -1.0, dtype=np.float32)
        valid = idx >= 0
        if np.any(valid):
            out[valid] = np.asarray(self.decision_targets[idx[valid]], dtype=np.float32)
        return out

    def __getitem__(
        self, index: int
    ) -> (
        tuple[torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        inputs, targets, addresses = self.numpy_block(index)
        if addresses is None:
            return torch.from_numpy(inputs), torch.from_numpy(targets)
        return (
            torch.from_numpy(inputs),
            torch.from_numpy(targets),
            torch.from_numpy(addresses),
        )


class PairedBlockDataset:
    """Preference pairs as ``[2, seq_len]`` rows: the chosen reply, then the rejected.

    Reads the layout :func:`_collect_pairs` writes. Indexing is by pair, so the
    trainer's shuffling and budgets never separate the two replies.
    """

    def __init__(
        self, ids: np.ndarray, seq_len: int, supervision: np.ndarray, pad: int
    ) -> None:
        if (
            ids.ndim != 1
            or supervision.shape != ids.shape
            or (len(ids) - 1) % (2 * seq_len)
        ):
            raise ValueError(
                "preference data is not packed as pairs of training.seq_len rows"
            )
        self.ids, self.seq_len, self.supervision, self.pad = (
            ids,
            seq_len,
            supervision,
            pad,
        )

    def __len__(self) -> int:
        return (len(self.ids) - 1) // (2 * self.seq_len)

    def exposure_supply(self) -> dict[str, int]:
        """One pass over the pairs, counting both replies' targets."""
        rows = 2 * len(self)
        return {
            "raw_packed_positions": len(self.ids),
            "full_blocks": rows,
            "eligible_blocks": rows,
            "zero_target_blocks_skipped": 0,
            "trailing_target_positions": 0,
            "usable_supervised_targets_per_pass": sum(
                int(np.count_nonzero(self.numpy_microblock(index)[1] != -100))
                for index in range(len(self))
            ),
        }

    def advise(self, indices: Sequence[int]) -> None:
        """Preference sets are small; nothing is read ahead."""

    def numpy_microblock(self, index: int) -> tuple[np.ndarray, np.ndarray, None]:
        width = self.seq_len
        start = index * 2 * width
        tokens = np.asarray(self.ids[start : start + 2 * width + 1], dtype=np.int64)
        target_mask = np.array(self.supervision[start + 1 : start + 2 * width + 1])
        prompt_tokens = int(np.argmax(self.supervision[start : start + width]))
        # The rejected reply: everything after the shared prompt up to padding.
        rejected = tokens[width + 1 : 2 * width + 1]
        target_mask[width + prompt_tokens - 1 : 2 * width - 1] = (
            rejected[prompt_tokens - 1 : width - 1] != self.pad
        )
        target_mask[2 * width - 1] = False
        targets = np.where(target_mask, tokens[1:], -100)
        return (
            tokens[:-1].reshape(2, width),
            targets.reshape(2, width),
            None,
        )


class PreparedDataMissing(RuntimeError):
    """Training required an already prepared cache and none is published."""


@dataclass(frozen=True)
class BatchCursor:
    epoch: int = 0
    next_block: int = 0


@lru_cache(maxsize=2)
def epoch_order(num_blocks: int, seed: int, epoch: int) -> torch.Tensor:
    """One epoch's block permutation, kept so each update does not redraw it.

    The permutation is a pure function of its arguments and costs O(num_blocks),
    which is seconds and hundreds of MB at tens of billions of tokens. Callers
    only index the shared result.
    """
    return torch.randperm(
        num_blocks, generator=torch.Generator().manual_seed(seed + epoch)
    )
