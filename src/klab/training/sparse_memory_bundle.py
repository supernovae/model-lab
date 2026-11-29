"""Modular extraction, stripping, and re-attachment of sparse orbital memory.

Supports lifecycle operations for hybrid architectures combining a dense
transformer trunk ("gravity core") with ``ultramem_v2`` Product-Key Memory and
``ngram`` Engram memory (``device`` or ``tiered_nvme``):

- :func:`strip_sparse_memory`: derive an exact dense trunk ``RunConfig`` and
  weight map by retaining each ``ultramem_v2`` block's ``SwiGLU`` branch and
  removing ``ultramem_v2`` / ``ngram`` memory tensors.
- :func:`export_sparse_memory`: seal a standalone orbital memory bundle
  (``memory_bundle.json``, ``memory.safetensors``, and optional authenticated
  ``engram_nvme_snapshot/``).
- :func:`attach_sparse_memory`: verify and attach or swap an orbital memory
  bundle onto a compatible dense or hybrid checkpoint, producing a verified
  ``weights_only`` run directory ready for ``klab train --promote``,
  ``klab probe``, ``klab generate``, or ``klab chat``.
"""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
import yaml
from safetensors.torch import load_file, save_file

from klab.canonical import canonical_digest, canonical_json, reject_duplicate_keys
from klab.config.models import RunConfig
from klab.model.inspection import named_tensor_inventory
from klab.training.checkpoints import CheckpointManager, _fsync_directory
from klab.training.manifest import (
    ArtifactIdentity,
    RunManifest,
    architecture_sha256,
    checkpoint_selection,
    sha256_file,
    source_identity,
    write_manifest,
)
from klab.training.objectives import read_checkpoint
from klab.training.weight_import import (
    offline_runtime_info,
    write_weights_only_checkpoint,
)

BUNDLE_FORMAT = "klab_sparse_memory_v1"

_ULTRAMEM_TENSOR_SUFFIXES = frozenset(
    {
        "keys1",
        "keys2",
        "query_proj.weight",
        "q1_norm.weight",
        "q2_norm.weight",
        "tucker_u1",
        "tucker_u2",
        "tucker_core",
        "pool.values",
        "mem_gate.weight",
        "val_expand.weight",
    }
)

_ENGRAM_MODEL_FIELDS = (
    "memory",
    "memory_params",
    "memory_injection",
    "memory_block_index",
    "memory_block_indices",
    "memory_conv_kernel_size",
    "memory_gate_transform",
    "memory_table_sizes",
    "memory_hash_seed",
    "memory_token_mapping",
    "memory_padding_token_id",
    "memory_boundary_token_ids",
    "memory_skip_address_token_ids",
    "memory_independent_init",
    "memory_table_size",
    "memory_ngram_size",
    "memory_dim",
    "memory_ngram_orders",
    "memory_hash_heads",
    "memory_storage",
    "memory_storage_dtype",
    "memory_nvme_dir",
    "memory_hot_cache_gib",
    "memory_hot_cache_sizing_path",
    "memory_io_mode",
    "memory_prefetch_lookahead",
    "memory_prefetch_workers",
)


def _is_sparse_memory_tensor(name: str) -> bool:
    if name.startswith(("memory.", "extra_memories.")):
        return True
    if name.startswith("blocks.") and ".ffn." in name:
        suffix = name.split(".ffn.", 1)[1]
        return suffix in _ULTRAMEM_TENSOR_SUFFIXES
    return False


def strip_sparse_memory(
    config: RunConfig, weights: Mapping[str, Any]
) -> tuple[RunConfig, dict[str, torch.Tensor]]:
    """Return a dense-core ``(RunConfig, tensors)`` with PKM and Engram removed."""
    has_ultramem = "ultramem_v2" in config.ffn_kinds
    has_engram = config.model.memory == "ngram"
    if not has_ultramem and not has_engram:
        raise ValueError(
            "checkpoint has no sparse memory (ultramem_v2 or ngram) to strip"
        )
    raw = config.model_dump(mode="json")
    model_raw: dict[str, Any] = dict(raw["model"])
    if model_raw.get("ffn") == "ultramem_v2":
        model_raw["ffn"] = "dense"
        model_raw.pop("ffn_params", None)
    if "layers" in model_raw:
        new_layers: list[dict[str, Any]] = []
        for entry in model_raw["layers"]:
            entry_copy = dict(entry)
            ffn_entry = entry_copy.get("ffn")
            if isinstance(ffn_entry, dict) and ffn_entry.get("kind") == "ultramem_v2":
                if ffn_entry.get("ffn_dim") is not None:
                    entry_copy["ffn"] = {
                        "kind": "dense",
                        "ffn_dim": ffn_entry["ffn_dim"],
                    }
                else:
                    entry_copy.pop("ffn", None)
            if (
                entry_copy.get("ffn") is not None
                or entry_copy.get("attention") is not None
            ):
                new_layers.append(entry_copy)
        if new_layers:
            model_raw["layers"] = new_layers
        else:
            model_raw.pop("layers", None)
    if has_engram:
        for field_name in _ENGRAM_MODEL_FIELDS:
            model_raw.pop(field_name, None)
        model_raw["memory"] = "none"
    raw["model"] = model_raw
    # If parallel mode or trainable_parameters referenced sparse memory, normalize
    if raw.get("training", {}).get("trainable_parameters") is not None:
        raw["training"].pop("trainable_parameters", None)
    stripped_config = RunConfig.model_validate(raw)
    stripped_tensors: dict[str, torch.Tensor] = {
        name: torch.as_tensor(tensor).detach().cpu().contiguous()
        for name, tensor in weights.items()
        if not _is_sparse_memory_tensor(name)
    }
    expected = named_tensor_inventory(stripped_config.model, stripped_config.attention)
    if set(stripped_tensors) != set(expected):
        raise ValueError(
            "stripped dense-core tensors differ from expected inventory: "
            f"missing={sorted(set(expected) - set(stripped_tensors))}, "
            f"extra={sorted(set(stripped_tensors) - set(expected))}"
        )
    for name, spec in expected.items():
        if spec.alias_of is not None:
            stripped_tensors[name] = stripped_tensors[spec.alias_of]
    return stripped_config, stripped_tensors


def _resolve_checkpoint_dir(path: Path) -> Path:
    selected = checkpoint_selection(Path(path))
    if selected.name in {"latest.json", "best.json"}:
        root = selected.parent.parent.resolve()
        manager = CheckpointManager(root)
        return manager._resolve(selected)
    return selected.resolve()


def export_sparse_memory(checkpoint: Path, output: Path) -> dict[str, Any]:
    """Export standalone ``ultramem_v2`` and/or ``ngram`` memory to ``output``."""
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(
            f"refusing to overwrite sparse-memory bundle destination: {output}"
        )
    config, snapshot, manifest = read_checkpoint(Path(checkpoint), role="memory-export")
    has_ultramem = "ultramem_v2" in config.ffn_kinds
    has_engram = config.model.memory == "ngram"
    if not has_ultramem and not has_engram:
        raise ValueError(
            f"run {manifest['run_id']} has no sparse orbital memory "
            "(ultramem_v2 or ngram) to export"
        )
    run_root = Path(manifest["run_root"])
    tokenizer_sha = sha256_file(run_root / "tokenizer.json")
    ckpt_dir = _resolve_checkpoint_dir(Path(checkpoint))

    sparse_tensors: dict[str, torch.Tensor] = {
        name: torch.as_tensor(tensor).detach().cpu().contiguous().clone()
        for name, tensor in snapshot.model.items()
        if _is_sparse_memory_tensor(name)
    }
    model_raw = config.model.model_dump(mode="json")
    ultramem_payload: dict[str, Any] | None = None
    if has_ultramem:
        ultramem_layers: list[dict[str, Any]] = []
        if model_raw.get("ffn") == "ultramem_v2":
            ultramem_layers.append(
                {
                    "blocks": list(range(config.model.num_layers)),
                    "ffn": {
                        "kind": "ultramem_v2",
                        "params": model_raw.get("ffn_params", {}),
                    },
                }
            )
        for entry in model_raw.get("layers", ()):
            ffn_entry = entry.get("ffn")
            if isinstance(ffn_entry, dict) and ffn_entry.get("kind") == "ultramem_v2":
                ultramem_layers.append(
                    {"blocks": list(entry["blocks"]), "ffn": dict(ffn_entry)}
                )
        ultramem_payload = {"layers": ultramem_layers}

    engram_payload: dict[str, Any] | None = None
    nvme_src: Path | None = None
    if has_engram:
        engram_settings = {
            key: model_raw[key]
            for key in _ENGRAM_MODEL_FIELDS
            if key in model_raw
            and key not in {"memory_nvme_dir", "memory_hot_cache_sizing_path"}
        }
        engram_payload = {"settings": engram_settings}
        if config.model.memory_storage == "tiered_nvme":
            nvme_src = ckpt_dir / "engram_nvme_snapshot"
            if not nvme_src.is_dir():
                raise ValueError(
                    f"tiered_nvme checkpoint {ckpt_dir} is missing engram_nvme_snapshot"
                )
            from klab.model.engram_nvme import TieredNVMeEngramStore

            nvme_meta = TieredNVMeEngramStore.verify_checkpoint(nvme_src)
            engram_payload["tiered_nvme_snapshot"] = {
                "directory": "engram_nvme_snapshot",
                "sha256": nvme_meta["sha256"],
                "touched_rows": nvme_meta["touched_rows"],
                "storage_dtype": nvme_meta["storage_dtype"],
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    staged = Path(
        tempfile.mkdtemp(prefix=f".{output.name}.memexport.", dir=output.parent)
    )
    try:
        save_file(
            sparse_tensors,
            staged / "memory.safetensors",
            metadata={"format": "pt", "bundle_format": BUNDLE_FORMAT},
        )
        files_map = {"memory.safetensors": sha256_file(staged / "memory.safetensors")}
        if nvme_src is not None:
            shutil.copytree(nvme_src, staged / "engram_nvme_snapshot")
        body: dict[str, Any] = {
            "format": BUNDLE_FORMAT,
            "source_run_id": manifest["run_id"],
            "source_checkpoint_sha256": snapshot.checkpoint_sha256,
            "tokenizer_sha256": tokenizer_sha,
            "backbone": {
                "vocab_size": config.model.vocab_size,
                "hidden_dim": config.model.hidden_dim,
                "num_layers": config.model.num_layers,
            },
            "ultramem_v2": ultramem_payload,
            "engram": engram_payload,
            "tensor_names": sorted(sparse_tensors),
            "parameters": sum(int(t.numel()) for t in sparse_tensors.values()),
            "files": files_map,
        }
        digest = canonical_digest(body)
        bundle_doc = {**body, "sha256": digest}
        (staged / "memory_bundle.json").write_bytes(canonical_json(bundle_doc) + b"\n")
        with (staged / "memory_bundle.json").open("rb") as handle:
            os.fsync(handle.fileno())
        staged.replace(output)
        _fsync_directory(output.parent)
        return bundle_doc
    finally:
        if staged.exists():
            shutil.rmtree(staged, ignore_errors=True)


def verify_sparse_memory_bundle(bundle_dir: Path) -> dict[str, Any]:
    """Authenticate ``memory_bundle.json``, ``memory.safetensors``, and NVMe files."""
    bundle_dir = Path(bundle_dir).resolve()
    manifest_path = bundle_dir / "memory_bundle.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError(f"missing or symlinked memory_bundle.json in {bundle_dir}")
    doc = json.loads(
        manifest_path.read_text(encoding="utf-8"),
        object_pairs_hook=reject_duplicate_keys,
    )
    if not isinstance(doc, dict) or doc.get("format") != BUNDLE_FORMAT:
        raise ValueError(f"unsupported sparse-memory bundle format in {bundle_dir}")
    recorded_sha = doc.get("sha256")
    body = {k: v for k, v in doc.items() if k != "sha256"}
    if recorded_sha != canonical_digest(body):
        raise ValueError("sparse-memory bundle manifest digest mismatch")
    files = doc.get("files", {})
    if not isinstance(files, dict) or "memory.safetensors" not in files:
        raise ValueError("sparse-memory bundle files inventory is incomplete")
    for rel_name, expected_sha in files.items():
        member = bundle_dir / rel_name
        if member.is_symlink() or not member.is_file():
            raise ValueError(f"missing or symlinked bundle member: {rel_name}")
        if sha256_file(member) != expected_sha:
            raise ValueError(f"sparse-memory bundle hash mismatch for {rel_name}")
    engram = doc.get("engram")
    if isinstance(engram, dict) and "tiered_nvme_snapshot" in engram:
        from klab.model.engram_nvme import TieredNVMeEngramStore

        snap_meta = engram["tiered_nvme_snapshot"]
        snap_dir = bundle_dir / snap_meta["directory"]
        verified = TieredNVMeEngramStore.verify_checkpoint(snap_dir)
        if verified["sha256"] != snap_meta["sha256"]:
            raise ValueError("tiered_nvme snapshot digest differs from bundle manifest")
    return doc


def attach_sparse_memory(
    base_checkpoint: Path,
    bundle_dir: Path,
    destination_run_dir: Path,
    *,
    reset_routers: bool = False,
    nvme_dir: Path | None = None,
) -> dict[str, Any]:
    """Attach a verified sparse-memory bundle onto ``base_checkpoint``."""
    destination_run_dir = Path(destination_run_dir).resolve()
    if destination_run_dir.exists():
        raise FileExistsError(
            f"refusing to overwrite destination run directory: {destination_run_dir}"
        )
    bundle_doc = verify_sparse_memory_bundle(Path(bundle_dir))
    base_config, base_snapshot, base_manifest = read_checkpoint(
        Path(base_checkpoint), role="memory-attach"
    )
    base_run_root = Path(base_manifest["run_root"])
    base_tok_path = base_run_root / "tokenizer.json"
    base_tok_sha = sha256_file(base_tok_path)
    if base_tok_sha != bundle_doc["tokenizer_sha256"]:
        raise ValueError(
            "sparse-memory attach requires matching tokenizer_sha256: "
            f"base={base_tok_sha}, bundle={bundle_doc['tokenizer_sha256']}"
        )
    backbone = bundle_doc["backbone"]
    if base_config.model.vocab_size != backbone["vocab_size"]:
        raise ValueError("sparse-memory attach requires matching model.vocab_size")
    if base_config.model.hidden_dim != backbone["hidden_dim"]:
        raise ValueError(
            "sparse-memory attach requires matching model.hidden_dim: "
            f"base={base_config.model.hidden_dim}, bundle={backbone['hidden_dim']}"
        )

    # Start from pure dense trunk if base already had sparse memory
    if "ultramem_v2" in base_config.ffn_kinds or base_config.model.memory == "ngram":
        trunk_config, merged_tensors = strip_sparse_memory(
            base_config, base_snapshot.model
        )
    else:
        trunk_config = base_config
        merged_tensors = {
            name: torch.as_tensor(t).detach().cpu().contiguous().clone()
            for name, t in base_snapshot.model.items()
        }

    raw = trunk_config.model_dump(mode="json")
    model_raw: dict[str, Any] = dict(raw["model"])
    existing_layers: list[dict[str, Any]] = list(model_raw.get("layers", []))

    ultramem_info = bundle_doc.get("ultramem_v2")
    if isinstance(ultramem_info, dict):
        for entry in ultramem_info["layers"]:
            blocks = entry["blocks"]
            if max(blocks) >= base_config.model.num_layers:
                raise ValueError(
                    f"bundle ultramem_v2 block {max(blocks)} exceeds base "
                    f"num_layers={base_config.model.num_layers}"
                )
            existing_layers.append(dict(entry))
        if existing_layers:
            model_raw["layers"] = existing_layers

    engram_info = bundle_doc.get("engram")
    nvme_snapshot_src: Path | None = None
    if isinstance(engram_info, dict):
        settings = dict(engram_info["settings"])
        sites = settings.get("memory_block_indices") or (
            [settings["memory_block_index"]]
            if settings.get("memory_block_index") is not None
            else []
        )
        if sites and max(sites) >= base_config.model.num_layers:
            raise ValueError(
                f"bundle engram block {max(sites)} exceeds base "
                f"num_layers={base_config.model.num_layers}"
            )
        model_raw.update(settings)
        if settings.get("memory_storage") == "tiered_nvme":
            resolved_nvme = (
                Path(nvme_dir).resolve()
                if nvme_dir is not None
                else (destination_run_dir / "engram_nvme_live")
            )
            model_raw["memory_nvme_dir"] = str(resolved_nvme)
            snap_meta = engram_info["tiered_nvme_snapshot"]
            nvme_snapshot_src = Path(bundle_dir).resolve() / snap_meta["directory"]

    raw["model"] = model_raw
    raw["tokenizer"]["path"] = str(destination_run_dir / "tokenizer.json")
    target_config = RunConfig.model_validate(raw)

    sparse_tensors = load_file(str(Path(bundle_dir).resolve() / "memory.safetensors"))
    for name, tensor in sparse_tensors.items():
        t_copy = tensor.detach().cpu().contiguous().clone()
        if reset_routers and (
            name.endswith(".val_expand.weight")
            or name == "memory.output.weight"
            or (name.startswith("extra_memories.") and name.endswith(".output.weight"))
        ):
            t_copy.zero_()
        merged_tensors[name] = t_copy

    expected = named_tensor_inventory(
        target_config.model,
        target_config.attention,
        sparse_engram=target_config.uses_sparse_engram,
    )
    expected_in_safetensors = {
        name: spec
        for name, spec in expected.items()
        if spec.offloaded_storage != "tiered_nvme"
    }
    if set(merged_tensors) != set(expected_in_safetensors):
        raise ValueError(
            "attached tensor inventory differs from target architecture: "
            f"missing={sorted(set(expected_in_safetensors) - set(merged_tensors))}, "
            f"extra={sorted(set(merged_tensors) - set(expected_in_safetensors))}"
        )
    for name, spec in expected_in_safetensors.items():
        if spec.alias_of is not None:
            merged_tensors[name] = merged_tensors[spec.alias_of]

    parent = destination_run_dir.parent
    parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(
        tempfile.mkdtemp(prefix=f".{destination_run_dir.name}.attach.", dir=parent)
    )
    try:
        tok_dest = temporary / "tokenizer.json"
        shutil.copyfile(base_tok_path, tok_dest)
        with tok_dest.open("rb") as handle:
            os.fsync(handle.fileno())
        (temporary / "resolved_config.yaml").write_text(
            yaml.safe_dump(target_config.model_dump(mode="json"), sort_keys=False),
            encoding="utf-8",
        )
        with (temporary / "resolved_config.yaml").open("rb") as handle:
            os.fsync(handle.fileno())
        artifacts = (
            ArtifactIdentity("tokenizer.json", base_tok_sha, tok_dest.stat().st_size),
            ArtifactIdentity(
                "resolved_config.yaml",
                sha256_file(temporary / "resolved_config.yaml"),
                (temporary / "resolved_config.yaml").stat().st_size,
            ),
        )
        manifest = RunManifest(
            run_id=destination_run_dir.name,
            name=target_config.name,
            runtime=offline_runtime_info("offline sparse-memory attach"),
            requested_config=target_config.model_dump(mode="json"),
            effective_config=target_config.model_dump(mode="json"),
            architecture_sha256=architecture_sha256(
                target_config.model_dump(mode="json")
            ),
            source_identity=source_identity(),
            worker_id="offline-sparse-memory-attach",
            continuation_kind="PROMOTED",
            purpose="training",
            artifacts=artifacts,
            resource_decisions=(
                {
                    "kind": "sparse_memory_attach",
                    "base_checkpoint_sha256": base_snapshot.checkpoint_sha256,
                    "bundle_sha256": bundle_doc["sha256"],
                    "tokenizer_sha256": base_tok_sha,
                    "reset_routers": reset_routers,
                    "resume_level": "weights_only",
                    "reason": "validated offline sparse orbital memory attachment",
                },
            ),
        )
        manifest_digest = write_manifest(temporary / "manifest.json", manifest)
        ckpt_path, ckpt_digest = write_weights_only_checkpoint(
            temporary,
            merged_tensors,
            target_config,
            manifest_digest,
            parent_checkpoint_sha256=base_snapshot.checkpoint_sha256,
            engram_nvme_snapshot_src=nvme_snapshot_src,
            write_latest_pointer=True,
        )
        temporary.replace(destination_run_dir)
        _fsync_directory(parent)
        return {
            "destination_run_dir": str(destination_run_dir),
            "checkpoint": str(destination_run_dir / ckpt_path.relative_to(temporary)),
            "checkpoint_sha256": ckpt_digest,
            "base_checkpoint_sha256": base_snapshot.checkpoint_sha256,
            "bundle_sha256": bundle_doc["sha256"],
            "tokenizer_sha256": base_tok_sha,
            "reset_routers": reset_routers,
        }
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)
