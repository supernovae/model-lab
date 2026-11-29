"""GRPO / RLVR trainer with MTP-accelerated rollouts, BF16+SR, Muon/AdamW, and memory-table freezing."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from klab.canonical import canonical_digest, canonical_json
from klab.data.rsd import RSDPromptItem, _render_rsd_prompt, load_rsd_prompts
from klab.progress import ProgressReporter
from klab.result_publication import sync_directory
from klab.rlvr.config import RLVRConfig
from klab.rlvr.rewards import (
    compute_group_advantages,
    score_rollout_with_overthinking_penalty,
)
from klab.runtime_advisories import evaluate_rlvr_advisories, write_phase_status
from klab.safe_io import write_canonical_json
from klab.tools.protocol import IM_END
from klab.training.manifest import (
    ArtifactIdentity,
    RunManifest,
    architecture_sha256,
    config_sha256,
    sha256_file,
    source_identity,
    write_manifest,
)

FORMAT = "klab_rlvr_grpo_v1"


def is_sparse_memory_table_parameter(name: str) -> bool:
    """Identify Engram (40B) and UltraMemV2 PKM (18B) value-table parameters.

    Freezing or lowering LR on these massive lookup tables during RLVR sharpens
    routing and reasoning without catastrophic forgetting of pretraining facts.
    """
    from klab.training.optimizer import is_ngram_table_parameter

    if is_ngram_table_parameter(name):
        return True
    parts = name.split(".")
    return "pool" in parts and parts[-1] in {"values", "row_sum_sq"}


def _select_device(backend: str, device_index: int) -> Any:
    import torch

    if backend == "cpu":
        return torch.device("cpu")
    if backend == "xpu":
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device(f"xpu:{device_index}")
        raise RuntimeError(
            "XPU backend requested for RLVR but torch.xpu is unavailable"
        )
    if backend == "cuda":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{device_index}")
        raise RuntimeError(
            "CUDA backend requested for RLVR but torch.cuda is unavailable"
        )
    if backend == "rocm":
        if torch.cuda.is_available():
            return torch.device(f"cuda:{device_index}")
        raise RuntimeError(
            "ROCm backend requested for RLVR but HIP device is unavailable"
        )
    if backend == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("MPS backend requested for RLVR but MPS is unavailable")
    # auto
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device(f"xpu:{device_index}")
    if torch.cuda.is_available():
        return torch.device(f"cuda:{device_index}")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _build_rlvr_optimizer(model: Any, config: RLVRConfig) -> tuple[Any, int, int]:
    """Build MuonAdamW or AdamW with Engram/PKM table freezing or LR scaling."""
    import torch

    from klab.training.muon import MuonAdamW, is_muon_parameter, muon_slice_sizes

    opt_cfg = config.optimizer
    frozen_memory_params = 0
    trainable_params = 0

    muon_params: list[torch.nn.Parameter] = []
    adamw_decay: list[torch.nn.Parameter] = []
    adamw_nodecay: list[torch.nn.Parameter] = []
    mem_params: list[torch.nn.Parameter] = []
    slice_sizes: dict[torch.nn.Parameter, tuple[int, ...]] = {}
    param_streams: dict[torch.nn.Parameter, int] = {}
    seen: set[int] = set()

    if opt_cfg.freeze_memory_tables:
        for module in model.modules():
            if hasattr(module, "sparse_trainable"):
                module.sparse_trainable = False
            tiered_store = getattr(module, "_tiered_store", None)
            if tiered_store is not None and hasattr(tiered_store, "sparse_trainable"):
                tiered_store.sparse_trainable = False

    for stream_idx, (name, param) in enumerate(model.named_parameters()):
        if id(param) in seen:
            continue
        seen.add(id(param))
        if is_sparse_memory_table_parameter(name):
            if opt_cfg.freeze_memory_tables:
                param.requires_grad_(False)
                frozen_memory_params += param.numel()
                continue
            param.requires_grad_(True)
            trainable_params += param.numel()
            mem_params.append(param)
            param_streams[param] = stream_idx
            continue
        param.requires_grad_(True)
        trainable_params += param.numel()
        param_streams[param] = stream_idx
        if opt_cfg.name == "muon_adamw" and is_muon_parameter(name, tuple(param.shape)):
            muon_params.append(param)
            slices = muon_slice_sizes(name, param, model)
            if slices is not None:
                slice_sizes[param] = slices
        elif param.ndim >= 2 and "norm" not in name and "embedding" not in name:
            adamw_decay.append(param)
        else:
            adamw_nodecay.append(param)

    if trainable_params == 0:
        raise ValueError("RLVR has zero trainable parameters")

    state_dtype = (
        torch.bfloat16
        if opt_cfg.state_dtype == "bf16" and config.runtime.precision == "bf16"
        else torch.float32
    )
    groups: list[dict[str, object]] = []
    if opt_cfg.name == "muon_adamw":
        if muon_params:
            groups.append(
                {
                    "kind": "muon",
                    "params": muon_params,
                    "lr": opt_cfg.lr,
                    "momentum": opt_cfg.momentum,
                    "nesterov": True,
                    "ns_steps": opt_cfg.ns_steps,
                    "rms_scale": opt_cfg.rms_scale,
                    "weight_decay": opt_cfg.weight_decay,
                }
            )
        if adamw_decay:
            groups.append(
                {
                    "kind": "adamw",
                    "params": adamw_decay,
                    "lr": opt_cfg.adamw_lr,
                    "betas": opt_cfg.betas,
                    "eps": opt_cfg.eps,
                    "weight_decay": opt_cfg.weight_decay,
                }
            )
        if adamw_nodecay:
            groups.append(
                {
                    "kind": "adamw",
                    "params": adamw_nodecay,
                    "lr": opt_cfg.adamw_lr,
                    "betas": opt_cfg.betas,
                    "eps": opt_cfg.eps,
                    "weight_decay": 0.0,
                }
            )
        if mem_params:
            groups.append(
                {
                    "kind": "adamw",
                    "params": mem_params,
                    "lr": opt_cfg.adamw_lr * opt_cfg.memory_table_lr_scale,
                    "betas": opt_cfg.betas,
                    "eps": opt_cfg.eps,
                    "weight_decay": 0.0,
                }
            )
        optimizer = MuonAdamW(
            groups,
            state_dtype=state_dtype,
            seed=config.seed,
            slice_sizes=slice_sizes,
            param_streams=param_streams,
        )
        return optimizer, trainable_params, frozen_memory_params

    # Plain AdamW (or BF16+SR via MuonAdamW's SR-capable AdamW groups when bf16_sr is active).
    if adamw_decay:
        groups.append(
            {
                "kind": "adamw",
                "params": adamw_decay,
                "lr": opt_cfg.lr,
                "betas": opt_cfg.betas,
                "eps": opt_cfg.eps,
                "weight_decay": opt_cfg.weight_decay,
            }
        )
    if adamw_nodecay:
        groups.append(
            {
                "kind": "adamw",
                "params": adamw_nodecay,
                "lr": opt_cfg.lr,
                "betas": opt_cfg.betas,
                "eps": opt_cfg.eps,
                "weight_decay": 0.0,
            }
        )
    if mem_params:
        groups.append(
            {
                "kind": "adamw",
                "params": mem_params,
                "lr": opt_cfg.lr * opt_cfg.memory_table_lr_scale,
                "betas": opt_cfg.betas,
                "eps": opt_cfg.eps,
                "weight_decay": 0.0,
            }
        )
    if config.runtime.master_weight_dtype == "bf16_sr":
        optimizer = MuonAdamW(
            groups,
            state_dtype=state_dtype,
            seed=config.seed,
            param_streams=param_streams,
        )
    else:
        optimizer = torch.optim.AdamW(
            [{k: v for k, v in group.items() if k != "kind"} for group in groups]
        )
    return optimizer, trainable_params, frozen_memory_params


def _completion_token_logprobs(
    model: Any,
    prompt_ids: list[int],
    comp_ids: list[int],
    device: Any,
    autocast_ctx: Any,
    *,
    activation_checkpointing: bool = False,
    activation_checkpointing_strategy: str | None = None,
) -> Any:
    """Compute exact per-token log-probabilities ``log P(y_t | prompt, y_{<t})``."""
    import torch
    from torch.nn import functional

    full_ids = prompt_ids + comp_ids
    max_seq = int(model.config.max_seq_len)
    if len(full_ids) > max_seq:
        keep_prompt = max(1, max_seq - len(comp_ids))
        prompt_ids = prompt_ids[-keep_prompt:]
        comp_ids = comp_ids[: max_seq - len(prompt_ids)]
        full_ids = prompt_ids + comp_ids
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    with autocast_ctx():
        if activation_checkpointing and hasattr(model, "forward_with_aux"):
            logits = model.forward_with_aux(
                inp,
                activation_checkpointing=True,
                activation_checkpointing_strategy=activation_checkpointing_strategy,
            )[0][0]  # [T, V]
        else:
            logits = model(inp)[0]  # [T, V]
    start = len(prompt_ids) - 1
    pred = logits[start : start + len(comp_ids)].float()
    targets = torch.tensor(comp_ids, dtype=torch.long, device=device)
    log_probs = functional.log_softmax(pred, dim=-1)
    return log_probs.gather(1, targets.unsqueeze(1)).squeeze(1)


def _save_rlvr_run_checkpoint(
    output_dir: Path,
    parent_config: Any,
    parent_manifest: dict[str, Any],
    parent_checkpoint_sha256: str,
    tokenizer_source: Path,
    model: Any,
    step: int,
    tokens_seen: int,
    rlvr_config: RLVRConfig,
    summary_metrics: dict[str, Any],
) -> tuple[Path, str]:
    """Publish a verified Lab run + weights-only checkpoint compatible with load_run."""
    from dataclasses import asdict

    import torch

    from klab.training.checkpoints import (
        FORMAT_VERSION,
        CheckpointManager,
        CheckpointRecord,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer_dest = output_dir / "tokenizer.json"
    if not tokenizer_dest.exists():
        shutil.copyfile(tokenizer_source, tokenizer_dest)
    resolved_cfg_path = output_dir / "resolved_config.yaml"
    if not resolved_cfg_path.exists():
        resolved_cfg_path.write_bytes(
            canonical_json(parent_config.model_dump(mode="json")) + b"\n"
        )
    artifacts_list = [
        ArtifactIdentity(
            "tokenizer.json",
            sha256_file(tokenizer_dest),
            tokenizer_dest.stat().st_size,
        ),
        ArtifactIdentity(
            "resolved_config.yaml",
            sha256_file(resolved_cfg_path),
            resolved_cfg_path.stat().st_size,
        ),
    ]
    parent_data_dir = tokenizer_source.parent / "data"
    if parent_data_dir.is_dir():
        dest_data_dir = output_dir / "data"
        if not dest_data_dir.exists():
            shutil.copytree(parent_data_dir, dest_data_dir)
        for item in sorted(dest_data_dir.rglob("*")):
            if item.is_file():
                rel = item.relative_to(output_dir).as_posix()
                artifacts_list.append(
                    ArtifactIdentity(rel, sha256_file(item), item.stat().st_size)
                )
    artifacts = tuple(artifacts_list)
    import platform

    device_type = str(next(model.parameters()).device.type)
    manifest = RunManifest(
        run_id=output_dir.name,
        name=rlvr_config.name,
        runtime={
            "engine": "pytorch",
            "backend": device_type,
            "device_index": rlvr_config.runtime.device_index,
            "device_name": device_type,
            "framework_version": str(torch.__version__),
            "os": platform.platform(),
            "precision": rlvr_config.runtime.precision,
            "master_weight_dtype": rlvr_config.runtime.master_weight_dtype,
        },
        requested_config=parent_config.model_dump(mode="json"),
        effective_config=parent_config.model_dump(mode="json"),
        architecture_sha256=architecture_sha256(parent_config.model_dump(mode="json")),
        source_identity=source_identity(),
        worker_id="klab-rlvr",
        continuation_kind="PROMOTED",
        purpose="training",
        artifacts=artifacts,
        resource_decisions=(
            {
                "kind": "rlvr_grpo",
                "parent_run_id": parent_manifest.get("run_id"),
                "parent_checkpoint_sha256": parent_checkpoint_sha256,
                "rlvr_config": rlvr_config.model_dump(mode="json"),
                "summary": summary_metrics,
                "resume_level": "weights_only",
            },
        ),
    )
    manifest_digest = write_manifest(output_dir / "manifest.json", manifest)
    manager = CheckpointManager(output_dir, manifest_sha256=manifest_digest)
    ckpt_root = output_dir / "checkpoints"
    ckpt_root.mkdir(exist_ok=True)
    generation_id = max(1, step)
    final = ckpt_root / f"step_{step:08d}_gen_{generation_id:06d}"
    if final.exists():
        shutil.rmtree(final)
    temporary = Path(tempfile.mkdtemp(prefix=".rlvr.", dir=ckpt_root))
    try:
        tensors = {
            name: tensor.detach().cpu().contiguous()
            for name, tensor in model.state_dict().items()
        }
        index, shards = manager._save_weights(temporary, tensors)
        content: dict[str, object] = {
            "format_version": 2,
            "generation_id": generation_id,
            "step": step,
            "tokens_seen": tokens_seen,
            "created_at": datetime.now(UTC).isoformat(),
            "validation_loss": None,
            "manifest_sha256": manifest_digest,
            "engine": "pytorch",
            "backend": str(next(model.parameters()).device.type),
            "resume_level": "weights_only",
            "state_codec": None,
            "state_codec_version": None,
            "files": shards,
            "weights": index,
            "config_sha256": config_sha256(parent_config.model_dump(mode="json")),
            "architecture_sha256": architecture_sha256(
                parent_config.model_dump(mode="json")
            ),
            "source_identity_sha256": None,
            "parent_checkpoint_sha256": parent_checkpoint_sha256,
            "lineage_best": None,
        }
        digest = canonical_digest(content)
        (temporary / "manifest.json").write_bytes(
            canonical_json({**content, "sha256": digest}) + b"\n"
        )
        with (temporary / "manifest.json").open("rb") as handle:
            os.fsync(handle.fileno())
        report = manager.verify(
            temporary, expected_manifest=manifest_digest, require_training_state=False
        )
        if not report.valid:
            raise ValueError(f"RLVR checkpoint failed verification: {report.errors}")
        temporary.replace(final)
        total_bytes = sum(p.stat().st_size for p in final.rglob("*") if p.is_file())
        record = CheckpointRecord(
            generation_id=generation_id,
            relative_path=final.name,
            manifest_sha256=digest,
            step=step,
            tokens_seen=tokens_seen,
            created_at=str(content["created_at"]),
            bytes=total_bytes,
            validation_loss=None,
            engine="pytorch",
            backend=str(content["backend"]),
            verification_status="verified",
            resume_level="weights_only",
        )
        write_canonical_json(
            ckpt_root / "latest.json",
            {"format_version": FORMAT_VERSION, **asdict(record)},
        )
        sync_directory(ckpt_root)
        return final, digest
    finally:
        if temporary.exists():
            shutil.rmtree(temporary, ignore_errors=True)


def run_rlvr(config: RLVRConfig) -> dict[str, Any]:
    """Execute GRPO / RLVR post-training and return a sealed receipt."""
    import torch

    from klab.data.tokenizer import load_tokenizer
    from klab.evaluation.generation import generate_with_token_ids
    from klab.evaluation.speculation import MTPSpeculation
    from klab.model.transformer import DenseLM
    from klab.tools.constrained import ToolCallLogitsProcessor
    from klab.training.objectives import read_checkpoint
    from klab.training.reduced_precision import cast_parameters_bf16

    output_dir = Path(config.output_dir).resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"refusing to overwrite non-empty RLVR output directory: {output_dir}"
        )

    prompts: list[RSDPromptItem] = load_rsd_prompts(config.prompts_path)
    parent_config, snapshot, parent_manifest = read_checkpoint(
        config.parent_checkpoint, role="rlvr_parent"
    )
    parent_run_root = Path(parent_manifest["run_root"])
    tokenizer_source = parent_run_root / "tokenizer.json"
    tokenizer = load_tokenizer(tokenizer_source)

    device = _select_device(config.runtime.backend, config.runtime.device_index)
    use_bf16 = config.runtime.precision == "bf16"
    autocast_ctx = (
        (lambda: torch.autocast(device_type=device.type, dtype=torch.bfloat16))
        if use_bf16
        else nullcontext
    )

    torch.manual_seed(config.seed)
    policy = DenseLM(parent_config.model, parent_config.attention)
    policy.load_state_dict(snapshot.model, strict=True)
    if config.runtime.master_weight_dtype == "bf16_sr" and use_bf16:
        cast_parameters_bf16(policy)
    policy = policy.to(device)

    ref_policy = DenseLM(parent_config.model, parent_config.attention)
    ref_policy.load_state_dict(snapshot.model, strict=True)
    if use_bf16:
        cast_parameters_bf16(ref_policy)
    ref_policy = ref_policy.to(device).eval()
    for param in ref_policy.parameters():
        param.requires_grad_(False)

    optimizer, trainable_params, frozen_memory_params = _build_rlvr_optimizer(
        policy, config
    )

    blocked_ids = [
        tid
        for name in ("<pad>", "<bos>", "<unk>")
        if (tid := tokenizer.token_to_id(name)) is not None
    ]
    im_end_id = tokenizer.token_to_id(IM_END)
    stop_token_ids = (im_end_id,) if im_end_id is not None else ()
    mtp_available = (
        config.grpo.use_mtp_speculation
        and getattr(policy, "mtp", None) is not None
        and getattr(policy.mtp, "cache_backend", None) is not None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    progress_path = output_dir / "progress.json"
    step_logs: list[dict[str, Any]] = []
    zero_var_history: list[float] = []
    total_tokens_seen = 0
    total_mtp_drafted = 0
    total_mtp_accepted = 0
    grpo = config.grpo
    phase_started = time.monotonic()
    reporter = ProgressReporter(
        "rlvr",
        operation_id=config.name,
        run_id=config.name,
        completed_work=0,
        total_work=grpo.max_steps,
        unit="steps",
    )

    def _publish_rlvr_progress(
        state: str, completed_steps: int, latest_metrics: dict[str, Any] | None
    ) -> None:
        elapsed = max(time.monotonic() - phase_started, 1e-9)
        rate = completed_steps / elapsed if completed_steps > 0 else None
        rem = max(grpo.max_steps - completed_steps, 0)
        eta = (
            0.0 if state == "COMPLETE" else (rem / rate if rate and rate > 0 else None)
        )
        post_think = float(
            (latest_metrics or {}).get("rlvr/mean_post_solution_think_tokens", 0.0)
        )
        advisories = evaluate_rlvr_advisories(
            zero_variance_history=zero_var_history,
            mean_post_solution_think_tokens=post_think,
        )
        write_phase_status(
            progress_path,
            {
                "schema_version": 1,
                "phase": "rlvr",
                "run_id": config.name,
                "state": state,
                "status": state.lower(),
                "observed_at_utc": datetime.now(UTC).isoformat(timespec="milliseconds"),
                "elapsed_seconds": round(elapsed, 3),
                "step": completed_steps,
                "max_steps": grpo.max_steps,
                "completed_work": completed_steps,
                "total_work": grpo.max_steps,
                "unit": "steps",
                "tokens_seen": total_tokens_seen,
                "steps_per_second": round(rate, 4) if rate is not None else None,
                "eta_seconds": round(eta, 2) if eta is not None else None,
                "latest_metrics": latest_metrics,
                "advisories": advisories,
            },
        )

    _publish_rlvr_progress("RUNNING", 0, None)
    try:
        for step in range(1, grpo.max_steps + 1):
            # Deterministic prompt selection for this GRPO update.
            batch_prompts = [
                prompts[((step - 1) * grpo.prompts_per_step + i) % len(prompts)]
                for i in range(grpo.prompts_per_step)
            ]

            policy.eval()
            rollout_records: list[
                tuple[list[int], list[int], torch.Tensor, torch.Tensor, float]
            ] = []
            rewards_all: list[float] = []
            pass_count = 0
            overthink_penalties: list[float] = []
            post_think_counts: list[int] = []
            total_think_counts: list[int] = []
            zero_var_groups = 0

            for p_idx, item in enumerate(batch_prompts):
                effort = item.effort or grpo.effort
                prompt_item = RSDPromptItem(
                    identifier=item.identifier,
                    messages=item.messages,
                    verifier=item.verifier,
                    tools=item.tools,
                    effort=effort,
                )
                prompt_text = _render_rsd_prompt(prompt_item)
                prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
                if not prompt_ids:
                    bos = tokenizer.token_to_id("<bos>")
                    prompt_ids = [bos if bos is not None else 0]

                group_completions: list[tuple[str, list[int]]] = []
                group_rewards: list[float] = []

                for g_idx in range(grpo.group_size):
                    rollout_seed = (
                        config.seed * 100_003 + step * 1_009 + p_idx * 97 + g_idx
                    )
                    is_greedy_anchor = (
                        grpo.greedy_anchor and g_idx == 0
                    ) or grpo.temperature == 0.0
                    # Use MTP self-speculation on the greedy anchor when model.mtp_heads >= 1
                    # and no incompatible logits_processor is needed (or unconstrained anchor).
                    use_mtp = (
                        mtp_available
                        and is_greedy_anchor
                        and not (grpo.constrain_tools and item.tools)
                        and grpo.max_think_tokens is None
                        and effort is None
                    )
                    spec = (
                        MTPSpeculation(policy, device, blocked_ids=blocked_ids)
                        if use_mtp
                        else None
                    )
                    processor = (
                        ToolCallLogitsProcessor(
                            tokenizer,
                            item.tools,
                            effort=effort,
                            max_think_tokens=grpo.max_think_tokens,
                        )
                        if (
                            not use_mtp
                            and (
                                grpo.constrain_tools
                                or effort is not None
                                or grpo.max_think_tokens is not None
                            )
                        )
                        else None
                    )
                    full_text, gen_ids = generate_with_token_ids(
                        policy,
                        tokenizer,
                        prompt_text,
                        int(parent_config.model.max_seq_len),
                        grpo.max_new_tokens,
                        device,
                        temperature=0.0 if is_greedy_anchor else grpo.temperature,
                        top_k=0 if is_greedy_anchor else grpo.top_k,
                        seed=rollout_seed,
                        stop_sequences=(IM_END,),
                        stop_token_ids=stop_token_ids,
                        use_cache=True,
                        speculation=spec,
                        logits_processor=processor,
                        skip_special_tokens=False,
                    )
                    if spec is not None:
                        total_mtp_drafted += spec.drafted_tokens
                        total_mtp_accepted += spec.accepted_tokens
                    completion_text = full_text[len(prompt_text) :]
                    total_tokens_seen += len(gen_ids)

                    r = score_rollout_with_overthinking_penalty(
                        completion_text,
                        item.verifier,
                        tools=item.tools,
                        tokenizer=tokenizer,
                        overthinking_penalty_weight=grpo.overthinking_penalty_weight,
                        overthinking_grace_tokens=grpo.overthinking_grace_tokens,
                        overthinking_max_penalty=grpo.overthinking_max_penalty,
                    )
                    group_completions.append((completion_text, gen_ids))
                    group_rewards.append(r.total_reward)
                    rewards_all.append(r.total_reward)
                    if r.passed:
                        pass_count += 1
                    overthink_penalties.append(r.overthinking_penalty)
                    post_think_counts.append(r.post_solution_think_tokens)
                    total_think_counts.append(r.total_think_tokens)

                advantages, is_zero_var = compute_group_advantages(group_rewards)
                if is_zero_var:
                    zero_var_groups += 1
                for (_, gen_ids), adv in zip(
                    group_completions, advantages, strict=True
                ):
                    if not gen_ids:
                        continue
                    with torch.inference_mode():
                        old_lp = _completion_token_logprobs(
                            policy, prompt_ids, gen_ids, device, autocast_ctx
                        ).detach()
                        ref_lp = _completion_token_logprobs(
                            ref_policy, prompt_ids, gen_ids, device, autocast_ctx
                        ).detach()
                    rollout_records.append((prompt_ids, gen_ids, old_lp, ref_lp, adv))

            # Policy update with clipped GRPO surrogate + Schulman k3 KL penalty.
            policy.train()
            optimizer.zero_grad(set_to_none=True)
            step_loss_val = 0.0
            step_kl_val = 0.0
            active_tokens = sum(len(rec[1]) for rec in rollout_records)
            if rollout_records and active_tokens > 0:
                for prompt_ids, gen_ids, old_lp, ref_lp, adv in rollout_records:
                    new_lp = _completion_token_logprobs(
                        policy,
                        prompt_ids,
                        gen_ids,
                        device,
                        autocast_ctx,
                        activation_checkpointing=config.runtime.activation_checkpointing.enabled,
                        activation_checkpointing_strategy=config.runtime.activation_checkpointing.strategy,
                    )
                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                    ratio = log_ratio.exp()
                    clipped = ratio.clamp(1.0 - grpo.clip_eps, 1.0 + grpo.clip_eps)
                    surr = torch.minimum(ratio * adv, clipped * adv)
                    # Schulman k3 unbiased non-negative KL estimator.
                    ref_diff = (ref_lp - new_lp).clamp(-20.0, 20.0)
                    kl_k3 = ref_diff.exp() - ref_diff - 1.0
                    token_loss = -(surr - grpo.kl_beta * kl_k3)
                    micro_loss = token_loss.sum() / active_tokens
                    micro_loss.backward()
                    step_loss_val += float(micro_loss.detach().item())
                    step_kl_val += float(kl_k3.sum().detach().item()) / active_tokens

                trainable = [p for p in policy.parameters() if p.requires_grad]
                torch.nn.utils.clip_grad_norm_(
                    trainable, config.optimizer.grad_clip_norm
                )
                optimizer.step()

            n_rollouts = max(1, len(rewards_all))
            zero_var_rate = zero_var_groups / len(batch_prompts)
            zero_var_history.append(zero_var_rate)
            row_metrics: dict[str, Any] = {
                "step": step,
                "tokens_seen": total_tokens_seen,
                "rlvr/loss": step_loss_val,
                "rlvr/kl": step_kl_val,
                "rlvr/mean_reward": sum(rewards_all) / n_rollouts,
                "rlvr/pass_rate": pass_count / n_rollouts,
                "rlvr/mean_overthinking_penalty": sum(overthink_penalties) / n_rollouts,
                "rlvr/mean_post_solution_think_tokens": sum(post_think_counts)
                / n_rollouts,
                "rlvr/mean_think_tokens": sum(total_think_counts) / n_rollouts,
                "rlvr/zero_variance_group_rate": zero_var_rate,
                "rlvr/mtp_drafted_tokens": total_mtp_drafted,
                "rlvr/mtp_accepted_tokens": total_mtp_accepted,
                "rlvr/trainable_params": trainable_params,
                "rlvr/frozen_memory_params": frozen_memory_params,
            }
            step_logs.append(row_metrics)
            with metrics_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row_metrics, sort_keys=True) + "\n")
            reporter.update(
                completed_work=step,
                total_work=grpo.max_steps,
                raw_counters={"step": step, "tokens_seen": total_tokens_seen},
                emit=False,
            )
            _publish_rlvr_progress("RUNNING", step, row_metrics)
    except BaseException:
        _publish_rlvr_progress(
            "FAILED", len(step_logs), step_logs[-1] if step_logs else None
        )
        reporter.close(failed=True, state="FAILED")
        raise

    final_metrics = step_logs[-1] if step_logs else {}
    _publish_rlvr_progress("COMPLETE", grpo.max_steps, final_metrics or None)
    reporter.close(state="COMPLETE")
    ckpt_dir, ckpt_digest = _save_rlvr_run_checkpoint(
        output_dir,
        parent_config,
        parent_manifest,
        snapshot.checkpoint_sha256,
        tokenizer_source,
        policy,
        grpo.max_steps,
        total_tokens_seen,
        config,
        final_metrics,
    )
    receipt_body: dict[str, Any] = {
        "format": FORMAT,
        "name": config.name,
        "output_dir": str(output_dir),
        "checkpoint": str(ckpt_dir),
        "checkpoint_sha256": ckpt_digest,
        "parent_checkpoint_sha256": snapshot.checkpoint_sha256,
        "steps": grpo.max_steps,
        "tokens_seen": total_tokens_seen,
        "trainable_params": trainable_params,
        "frozen_memory_params": frozen_memory_params,
        "mtp_speculation_used": mtp_available,
        "mtp_drafted_tokens": total_mtp_drafted,
        "mtp_accepted_tokens": total_mtp_accepted,
        "final_metrics": final_metrics,
        "lab_source_sha256": source_identity()["sha256"],
    }
    receipt = {**receipt_body, "receipt_sha256": canonical_digest(receipt_body)}
    write_canonical_json(output_dir / "rlvr_receipt.json", receipt)
    return receipt
