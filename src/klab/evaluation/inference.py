"""Load one frozen checkpoint through its native engine and run-owned artifacts."""

from __future__ import annotations

import hashlib
import json
import tempfile
import weakref
from collections.abc import Callable
from contextlib import ExitStack, nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

from klab.canonical import canonical_digest, canonical_json
from klab.config.models import RunConfig
from klab.data.packing import (
    TokenBlockDataset,
    load_prepared_data,
    supervision_requires_mask,
)
from klab.data.tokenizer import load_tokenizer
from klab.data.verification import _receipt_from_proofs, required_prepared_members
from klab.engines.base import Microbatch
from klab.engines.mlx import MLXEngine, preserve_rng_state
from klab.evaluation.evidence import _validated_artifacts
from klab.model.inspection import inspection_report
from klab.model.transformer import DenseLM
from klab.runtime import (
    discover_runtimes,
    precision_context,
    select_device,
    torch_device_for,
)
from klab.runtime_profile import RuntimeAuthorization, require_authorization
from klab.training.checkpoints import CheckpointManager, VerificationReport
from klab.training.manifest import read_manifest
from klab.verification_proofs import ProofStore, VerificationMode


@dataclass(frozen=True)
class InferenceRun:
    run: Path
    config: RunConfig
    model: Any
    tokenizer: Tokenizer
    device: torch.device | str
    identity: dict[str, Any]
    engine: MLXEngine | None = None

    def validation_dataset(self) -> TokenBlockDataset:
        if self.identity.get("run_data_hashed") is False:
            raise ValueError(
                "this run was loaded without hashing its data; reload it to evaluate"
            )
        root = self.run / "data"
        addresses = root / "validation_byte_addresses.npy"
        supervision = root / "validation_supervision.npy"
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        needs_mask = supervision_requires_mask(manifest)
        if supervision.is_file() != needs_mask:
            raise ValueError(
                "validation supervision inventory differs from packing descriptor"
            )
        has_roles = manifest.get("role_ids") is not None
        decision_meta = manifest.get("decision_targets")
        has_decisions = isinstance(decision_meta, dict)
        return TokenBlockDataset(
            np.load(root / "validation.npy", mmap_mode="r", allow_pickle=False),
            self.config.training.seq_len,
            np.load(addresses, mmap_mode="r", allow_pickle=False)
            if self.config.model.memory == "byte"
            else None,
            np.load(supervision, mmap_mode="r", allow_pickle=False)
            if needs_mask
            else None,
            role_ids=(
                np.load(
                    root / "validation_role_ids.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                )
                if has_roles
                else None
            ),
            decision_index=(
                np.load(
                    root / "validation_decision_index.npy",
                    mmap_mode="r",
                    allow_pickle=False,
                )
                if has_decisions
                else None
            ),
            decision_targets=(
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

    def evaluate(
        self, observer: Callable[[Any, Any], None] | None = None
    ) -> dict[str, float | int | str | None]:
        """Evaluate through the run's native engine without changing its RNG or mode.

        ``observer(logits, targets)`` sees each scored PyTorch batch.
        """
        dataset = self.validation_dataset()
        if self.engine is None:
            from klab.evaluation.language_model import evaluate

            assert isinstance(self.device, torch.device)
            return evaluate(
                self.model,
                dataset,
                batch_size=self.config.evaluation.batch_size
                or self.config.training.micro_batch_size,
                max_batches=self.config.evaluation.max_batches,
                device=self.device,
                observer=observer,
                autocast=precision_context(self.config, self.device),
            )
        if observer is not None:
            raise ValueError("evaluation observers need the PyTorch engine")
        batch_size = (
            self.config.evaluation.batch_size or self.config.training.micro_batch_size
        )
        limit = min(len(dataset), batch_size * self.config.evaluation.max_batches)

        def batches() -> Any:
            for start in range(0, limit, batch_size):
                records = [
                    dataset.numpy_block(index)
                    for index in range(start, min(start + batch_size, limit))
                ]
                inputs, targets, addresses = zip(*records, strict=True)
                if any(address is not None for address in addresses):
                    raise ValueError(
                        "MLX evaluation does not support byte-address memory"
                    )
                yield Microbatch(np.stack(inputs), np.stack(targets))

        return self.engine.evaluate(batches()).to_report()

    def text_bits(self, count: int | None = None) -> dict[str, Any] | None:
        """Bits per byte on the first COUNT held-out documents.

        COUNT defaults to ``evaluation.text_documents``; None when neither is set.
        """
        count = count or self.config.evaluation.text_documents
        if count is None:
            return None
        if self.engine is not None:
            raise ValueError("bits per byte needs the PyTorch engine")
        from klab.evaluation.text_bits import heldout_documents, score_documents

        return score_documents(
            self,
            heldout_documents(self.run, self.tokenizer, count),
            batch_size=self.config.evaluation.batch_size
            or self.config.training.micro_batch_size,
        )


def _verified_checkpoint(
    run: Path,
    checkpoint: str | None,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    hash_training_state: bool = True,
    check_config: Callable[[RunConfig], None] | None = None,
) -> tuple[
    RunConfig,
    dict[str, Any],
    Path,
    dict[str, Any],
    CheckpointManager,
    VerificationReport,
]:
    config = RunConfig.model_validate_json((run / "resolved_config.yaml").read_text())
    manifest = read_manifest(run / "manifest.json")
    manifest_digest = canonical_digest(manifest)
    if RunConfig.model_validate(manifest["effective_config"]) != config:
        raise ValueError("resolved config differs from the verified run manifest")
    if check_config is not None:
        check_config(config)
    selected = Path(checkpoint or "latest.json")
    if not selected.is_absolute() and not selected.exists():
        selected = (
            run / selected
            if selected.parts[0] == "checkpoints"
            else run / "checkpoints" / selected
        )
    selected = selected.resolve()
    expected_digest = None
    if selected.name in {"latest.json", "best.json"}:
        pointer = json.loads(selected.read_text())
        relative = pointer.get("relative_path")
        if (
            not isinstance(relative, str)
            or Path(relative).is_absolute()
            or ".." in Path(relative).parts
        ):
            raise ValueError("inference requires a validated v2 checkpoint pointer")
        expected_digest = pointer["manifest_sha256"]
        selected = (selected.parent / relative).resolve()
    if selected.parent != run / "checkpoints" or not selected.is_dir():
        raise ValueError(
            "selected checkpoint must be a generation belonging to this run"
        )
    metadata = json.loads((selected / "manifest.json").read_text())
    if expected_digest is not None and metadata["sha256"] != expected_digest:
        raise ValueError("checkpoint pointer digest does not match selected generation")
    if ("int8_weight_grid" in metadata) != (config.runtime.int8_training is not None):
        raise ValueError("checkpoint INT8 representation differs from the run")
    manager = CheckpointManager(run, manifest_sha256=manifest_digest)
    report = manager.verify(
        selected,
        expected_manifest=manifest_digest,
        expected_config=config if config.runtime.int8_training is not None else None,
        require_training_state=False,
        proof_store=proof_store,
        verification_mode=verification_mode,
        hash_training_state=hash_training_state,
    )
    if not report.valid:
        raise ValueError(f"invalid checkpoint: {report.errors}")
    if (
        metadata["engine"] != config.runtime.engine
        or metadata["backend"] != config.runtime.backend
    ):
        raise ValueError(
            "checkpoint runtime differs from the verified run configuration"
        )
    return config, manifest, selected, metadata, manager, report


def _ephemeral_config(config: RunConfig, backend: str | None) -> RunConfig:
    requested = backend or config.runtime.backend
    if config.runtime.engine == "mlx" and backend not in {None, "auto", "metal"}:
        raise ValueError(
            "MLX inference only supports the stored metal backend; "
            "backend overrides cannot select a PyTorch device"
        )
    return config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={"backend": requested, "precision": "fp32", "device_index": 0}
            )
        }
    )


def load_run(
    run_id: str,
    runs_dir: Path,
    checkpoint: str | None = None,
    backend: str | None = None,
    *,
    authorization: RuntimeAuthorization | None = None,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
    expected_checkpoint_sha256: str | None = None,
    quantized: Path | None = None,
    hash_training_state: bool = True,
    hash_run_data: bool = True,
    check_config: Callable[[RunConfig], None] | None = None,
) -> InferenceRun:
    """Load a verified checkpoint; QUANTIZED applies a ``weights quantize``
    artifact made from exactly this checkpoint (PyTorch engine only).

    ``hash_training_state=False`` skips re-hashing the optimizer state the loader never
    reads (the Generate preview); its size is still checked and the identity's
    ``training_state_hashed`` says whether it was hashed.

    ``hash_run_data=False`` likewise skips hashing the run's own prepared arrays
    (``data/*.npy``, tens of GB for a pretraining run), which generation never reads:
    their sizes are still checked against the manifest, the identity carries
    ``run_data_hashed: False`` and ``validation_dataset`` refuses such a load.

    ``check_config`` can refuse a bound run configuration before reading or
    allocating checkpoint tensors.
    """
    run = (runs_dir / run_id).resolve()
    config, manifest, selected, metadata, manager, report = _verified_checkpoint(
        run,
        checkpoint,
        proof_store=proof_store,
        verification_mode=verification_mode,
        hash_training_state=hash_training_state,
        check_config=check_config,
    )
    if (
        expected_checkpoint_sha256 is not None
        and metadata["sha256"] != expected_checkpoint_sha256
    ):
        raise ValueError("checkpoint digest differs from the sealed lab record")
    runtime_config = _ephemeral_config(config, backend)
    requested = runtime_config.runtime.backend
    require_authorization(runtime_config, authorization)
    artifacts, input_proofs = _validated_artifacts(
        run,
        manifest,
        proof_store=proof_store,
        verification_mode=verification_mode,
        hash_data=hash_run_data,
    )
    required = {"tokenizer.json", "data/manifest.json"}
    data_manifest = json.loads((run / "data" / "manifest.json").read_text())
    if not isinstance(data_manifest, dict):
        raise TypeError("prepared-data manifest must be an object")
    required.update(f"data/{name}" for name in required_prepared_members(data_manifest))
    if not required <= artifacts.keys():
        raise ValueError(
            f"run lacks verified artifacts: {sorted(required - artifacts.keys())}"
        )
    if hash_run_data:
        receipt = _receipt_from_proofs(
            run / "data",
            data_manifest,
            {name: proof for name, proof in input_proofs.items() if "/" not in name},
        )
        load_prepared_data(
            run / "data",
            byte_enabled=config.model.memory == "byte",
            verification="structural",
            receipt=receipt,
            proof_store=proof_store,
            verification_mode=verification_mode,
            dependency_proofs=[
                proof for name, proof in input_proofs.items() if "/" in name
            ],
        )

    # The checkpoint and training runtime were verified before authorization.
    if config.model.memory_token_mapping is not None:
        from klab.memory_tokenizer import validate_memory_token_map

        validate_memory_token_map(
            config.model.memory_token_mapping.model_dump(mode="json"),
            tokenizer_path=run / "tokenizer.json",
        )
    tokenizer = load_tokenizer(run / "tokenizer.json")
    if tokenizer.get_vocab_size() != config.model.vocab_size:
        raise ValueError("run tokenizer vocabulary differs from model configuration")

    snapshot = manager.load(
        selected,
        "promote",
        proof_store=proof_store,
        verification_mode=verification_mode,
        hash_training_state=hash_training_state,
        verified=report,
    )
    weights = snapshot.model
    identity = {
        "run_id": run_id,
        "checkpoint_sha256": metadata["sha256"],
        "checkpoint_relative_path": str(selected.relative_to(run)),
        "step": metadata["step"],
        "tokens_seen": metadata["tokens_seen"],
        "config": config.model_dump(mode="json"),
        "tokenizer_sha256": artifacts["tokenizer.json"],
        "data_sha256": {
            "train": data_manifest["train"]["sha256"]
            if "train_reference" in data_manifest
            else artifacts["data/train.npy"],
            "validation": artifacts["data/validation.npy"],
        },
        "source_identity_sha256": manifest["source_identity"]["sha256"],
        "training_runtime": {
            key: manifest["runtime"][key]
            for key in (
                "engine",
                "backend",
                "device_index",
                "device_name",
                "framework_version",
                "os",
            )
        },
    }
    if "int8_weight_grid" in metadata:
        identity["training_int8_weight_grid"] = metadata["int8_weight_grid"]
    identity["training_state_hashed"] = hash_training_state
    identity["run_data_hashed"] = hash_run_data
    if quantized is not None and config.runtime.engine != "pytorch":
        raise ValueError("quantized weights need the PyTorch engine (not MLX)")
    if config.runtime.engine == "mlx":
        # Native construction changes MLX/Python/NumPy state.  Weight loading
        # does not need caller RNG, and no Torch model is constructed here.
        with torch.random.fork_rng(devices=[]), preserve_rng_state():
            engine = MLXEngine()
            engine.validate(runtime_config, authorization=authorization)
            engine.initialize(runtime_config, initial_weights=weights)
            model = engine.model
            assert model is not None
            model.eval()
            runtime = engine.runtime
        del weights
        assert model is not None and runtime is not None
        identity.update(
            {
                "runtime": {
                    **runtime.as_dict(),
                    "engine": "mlx",
                    "backend": "metal",
                    "device_index": 0,
                    "precision": "fp32",
                },
                "parameter_inventory": inspection_report(config),
            }
        )
        return InferenceRun(run, config, model, tokenizer, "metal", identity, engine)

    if config.runtime.engine != "pytorch":
        raise ValueError(f"unsupported inference engine: {config.runtime.engine}")
    selected_device = select_device(requested)
    actual_backend = (
        "rocm"
        if selected_device.type == "cuda" and torch.version.hip
        else selected_device.type
    )
    device = torch_device_for(actual_backend, runtime_config.runtime.device_index)
    with ExitStack() as resources, torch.random.fork_rng(devices=[]):
        memory_context = nullcontext()
        if config.model.memory_storage == "tiered_nvme":
            from klab.model.engram_nvme import (
                TieredNVMeEngramStore,
                engram_runtime_context,
            )
            from klab.workdir import ensure_scratch_dir

            if snapshot.engram_nvme_snapshot_dir is None:
                raise ValueError(
                    "tiered Engram inference needs a verified checkpoint snapshot"
                )
            directory = resources.enter_context(
                tempfile.TemporaryDirectory(
                    prefix="engram-inference-", dir=ensure_scratch_dir()
                )
            )
            store = TieredNVMeEngramStore(
                Path(directory),
                config.model.memory_table_sizes,
                config.model.memory_dim,
                storage_dtype=config.model.memory_storage_dtype,
                hot_cache_gib=config.model.memory_hot_cache_gib,
                io_mode=config.model.memory_io_mode,
                lr_multiplier=0.0,
                init_seed=config.model.memory_hash_seed,
            )
            resources.callback(store.close)
            store.restore_checkpoint(
                snapshot.engram_nvme_snapshot_dir, restore_optimizer=False
            )
            memory_context = engram_runtime_context(tiered_store=store)
            identity["engram_snapshot_restored"] = True
        with memory_context:
            model = DenseLM(config.model, config.attention)
            model.load_state_dict(weights)
        if identity.get("engram_snapshot_restored"):
            weakref.finalize(model, resources.pop_all().close)
    del weights, snapshot
    quantization = None
    if quantized is not None:
        from klab.evaluation.quantization import apply_artifact

        quantization = apply_artifact(
            model, quantized, checkpoint_sha256=metadata["sha256"]
        )
    model.to(device).eval()
    runtime = next(
        info
        for info in discover_runtimes()
        if info.engine == "pytorch" and info.backend == actual_backend
    )
    device_name = runtime.device_name
    if device.type == "cuda":
        device_name = torch.cuda.get_device_name(device)
    elif device.type == "xpu":
        device_name = torch.xpu.get_device_name(device)
    identity.update(
        {
            "runtime": {
                "engine": "pytorch",
                "backend": actual_backend,
                "device_index": runtime_config.runtime.device_index,
                "device_name": device_name,
                "framework_version": runtime.framework_version,
                "os": runtime.os,
                "precision": "fp32",
            },
            "parameter_inventory": inspection_report(config),
        }
    )
    if quantization is not None:
        identity["quantization"] = quantization
    return InferenceRun(run, config, model, tokenizer, device, identity)


def write_inference_result(run: Path, kind: str, result: dict[str, Any]) -> Path:
    """Content-addressed results preserve earlier checkpoints and observations."""
    content = canonical_json(result) + b"\n"
    digest = hashlib.sha256(content).hexdigest()
    path = run / "evaluations" / f"{kind}-{digest}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise ValueError(f"result artifact conflict: {path}")
    else:
        with path.open("xb") as handle:
            handle.write(content)
    return path
