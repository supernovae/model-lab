"""Offline Rho-1 reference scoring and online selective token loss weighting.

Implements ``klab data score-rho1`` (Lin et al., *Rho-1: Not All Tokens Are What
You Need*): streams a verified prepared token cache once offline through a small
trained ``klab`` reference checkpoint, writes per-token reference cross-entropy
losses into ``loss_weights.fp16.npy`` (or quantized ``loss_weights.u8.npy``),
and binds the file by SHA-256 in the prepared ``manifest.json``.

During training with ``training.token_loss_weighting: rho1``, each microbatch
computes per-token excess loss ``L_base(t) - L_ref(t)``, rank-thresholds valid
tokens so the top ``keep_fraction`` (default 0.70) receive weight ``1.0`` and
lower-signal tokens receive ``min_weight`` (default 0.15), and normalizes by
the weight sum so gradient scale stays invariant across updates and ranks.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np

from klab.canonical import canonical_digest, canonical_json
from klab.progress import ProgressReporter
from klab.runtime_advisories import phase_status_path_for_output, write_phase_status
from klab.training.manifest import sha256_file

RHO1_FORMAT_VERSION = 1
RHO1_FP16_FILENAME = "loss_weights.fp16.npy"
RHO1_U8_FILENAME = "loss_weights.u8.npy"
RHO1_U8_MAX_NATS = 16.0
DEFAULT_KEEP_FRACTION = 0.70
DEFAULT_MIN_WEIGHT = 0.15


def rho1_filename(dtype: Literal["fp16", "uint8"]) -> str:
    return RHO1_U8_FILENAME if dtype == "uint8" else RHO1_FP16_FILENAME


def decode_rho1_ref_losses(raw: np.ndarray, metadata: Mapping[str, Any]) -> np.ndarray:
    """Decode stored ``float16`` or quantized ``uint8`` reference losses to float32 nats."""
    if raw.dtype == np.dtype(np.uint8):
        max_nats = float(metadata.get("quantization_max_nats") or RHO1_U8_MAX_NATS)
        return raw.astype(np.float32) * (max_nats / 255.0)
    return raw.astype(np.float32)


def compute_rho1_token_weights(
    token_ce,
    ref_loss,
    targets,
    *,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
    min_weight: float = DEFAULT_MIN_WEIGHT,
):
    """Compute normalized per-token Rho-1 loss weights and detached diagnostics.

    Parameters
    ----------
    token_ce:
        Per-token FP32 cross-entropy tensor of shape ``[B, T]`` (or ``[N]``).
    ref_loss:
        Offline reference model cross-entropy tensor matching ``token_ce.shape``.
    targets:
        Target token IDs matching ``token_ce.shape`` with ``-100`` for masked positions.
    keep_fraction:
        Fraction in ``(0, 1]`` of highest-excess-loss valid tokens assigned raw weight 1.0.
    min_weight:
        Floor raw weight in ``[0, 1]`` assigned to the remaining valid tokens.

    Returns
    -------
    tuple[Tensor, dict[str, Tensor]]
        ``(normalized_weights, diagnostics)`` where ``normalized_weights`` sums to
        ``valid_count`` over valid positions (and is 0 on masked positions), keeping
        update-sum gradient scaling invariant across microbatches and ranks.
    """
    import torch

    flat_ce = token_ce.detach().float().reshape(-1)
    flat_ref = (
        ref_loss.detach().to(device=flat_ce.device, dtype=torch.float32).reshape(-1)
    )
    valid = targets.reshape(-1) != -100
    n_valid = int(valid.sum().item())
    weights = torch.zeros_like(flat_ce)
    if n_valid == 0:
        zero = flat_ce.new_zeros(())
        return weights.view_as(token_ce), {
            "rho1_kept_fraction": zero,
            "rho1_mean_excess_loss": zero,
            "rho1_raw_weight_mean": zero,
        }

    valid_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
    excess = flat_ce[valid_idx] - flat_ref[valid_idx]
    k = max(1, min(n_valid, math.ceil(float(keep_fraction) * n_valid)))

    if k >= n_valid or float(min_weight) >= 1.0:
        raw_valid = torch.ones(n_valid, device=flat_ce.device, dtype=torch.float32)
        kept_frac = flat_ce.new_tensor(1.0)
    else:
        # Stable descending sort guarantees deterministic tie-breaking by token position.
        order = torch.argsort(excess, descending=True, stable=True)
        raw_valid = torch.full(
            (n_valid,),
            float(min_weight),
            device=flat_ce.device,
            dtype=torch.float32,
        )
        raw_valid[order[:k]] = 1.0
        kept_frac = flat_ce.new_tensor(k / float(n_valid))

    raw_sum = raw_valid.sum().clamp_min(1e-12)
    norm_valid = raw_valid * (float(n_valid) / raw_sum)
    weights[valid_idx] = norm_valid

    return weights.view_as(token_ce), {
        "rho1_kept_fraction": kept_frac,
        "rho1_mean_excess_loss": excess.mean(),
        "rho1_raw_weight_mean": raw_valid.mean(),
    }


def _resolve_ref_checkpoint(ref_checkpoint: Path) -> tuple[Path, Path]:
    """Resolve ``--ref-checkpoint`` (run dir, pointer JSON, or generation dir) to ``(run_dir, target)``."""
    path = Path(ref_checkpoint).resolve()
    if path.is_file():
        if path.parent.name != "checkpoints":
            raise ValueError(
                f"checkpoint pointer must live under a run's checkpoints/ directory: {path}"
            )
        return path.parent.parent, path
    if not path.is_dir():
        raise FileNotFoundError(f"reference checkpoint not found: {path}")
    latest = path / "checkpoints" / "latest.json"
    if latest.is_file():
        return path, latest
    if (path / "manifest.json").is_file() and path.parent.name == "checkpoints":
        return path.parent.parent, path
    raise ValueError(
        f"reference checkpoint directory must be a run dir with checkpoints/latest.json "
        f"or a checkpoint generation directory: {path}"
    )


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    raw = canonical_json(payload) + b"\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".manifest.", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def score_rho1(
    prepared_root: Path,
    ref_checkpoint: Path,
    *,
    keep_fraction: float = DEFAULT_KEEP_FRACTION,
    min_weight: float = DEFAULT_MIN_WEIGHT,
    dtype: Literal["fp16", "uint8"] = "fp16",
    batch_size: int = 8,
    seq_len: int | None = None,
    backend: str | None = None,
    device_index: int | None = None,
) -> dict[str, Any]:
    """Stream a prepared token cache through a verified reference model and bind loss weights."""
    import torch
    from torch.nn import functional

    from klab.config.models import RunConfig
    from klab.data.packing import load_prepared_data
    from klab.engines.output_head import chunked_output_head_token_losses
    from klab.model.engram_nvme import engram_runtime_context
    from klab.model.transformer import DenseLM
    from klab.runtime import precision_context, torch_device_for
    from klab.training.checkpoints import CheckpointManager

    if not 0.0 < keep_fraction <= 1.0:
        raise ValueError("keep_fraction must be in (0, 1]")
    if not 0.0 <= min_weight <= 1.0:
        raise ValueError("min_weight must be in [0, 1]")
    if dtype not in {"fp16", "uint8"}:
        raise ValueError("dtype must be 'fp16' or 'uint8'")
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    prepared_dir = Path(prepared_root).resolve()
    manifest_path = prepared_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"prepared manifest not found: {manifest_path}")
    raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    byte_enabled = raw_manifest.get("byte_addressing") is not None
    prepared = load_prepared_data(prepared_dir, byte_enabled=byte_enabled)

    run_dir, ckpt_target = _resolve_ref_checkpoint(ref_checkpoint)
    manager = CheckpointManager(run_dir)
    report = manager.verify(ckpt_target)
    if not report.valid:
        raise ValueError(f"reference checkpoint failed verification: {report.errors}")
    loaded = manager.load(ckpt_target, verified=report)
    ref_config = RunConfig.model_validate(loaded.config)
    if ref_config.runtime.engine != "pytorch":
        raise ValueError("score-rho1 currently requires a PyTorch reference checkpoint")
    if ref_config.model.memory_storage == "tiered_nvme":
        raise ValueError("score-rho1 reference model must use device storage")

    # Resolve reference checkpoint manifest digest for provenance binding.
    ckpt_manifest_path = (
        run_dir
        / "checkpoints"
        / json.loads(ckpt_target.read_text())["relative_path"]
        / "manifest.json"
        if ckpt_target.is_file()
        else ckpt_target / "manifest.json"
    )
    ckpt_manifest = json.loads(ckpt_manifest_path.read_text(encoding="utf-8"))
    ref_checkpoint_sha256 = str(ckpt_manifest["sha256"])

    chosen_backend = backend or ref_config.runtime.backend
    chosen_index = (
        device_index if device_index is not None else ref_config.runtime.device_index
    )
    device = torch_device_for(chosen_backend, chosen_index)
    score_seq_len = int(seq_len or ref_config.training.seq_len)
    if score_seq_len < 1 or score_seq_len > ref_config.model.max_seq_len:
        raise ValueError(
            f"seq_len {score_seq_len} must be in [1, {ref_config.model.max_seq_len}]"
        )

    # Construct and load the reference model.
    with engram_runtime_context(sparse_row_adagrad=ref_config.uses_sparse_engram):
        model = DenseLM(ref_config.model, ref_config.attention)
    if ref_config.runtime.master_weight_dtype == "bf16_sr":
        model = model.to(dtype=torch.bfloat16)
    model.load_state_dict(loaded.model, strict=True)
    model = model.to(device)
    model.eval()

    total_tokens = int(prepared.train_tokens)
    if total_tokens < 2:
        raise ValueError("prepared training stream must contain at least 2 tokens")

    np_dtype = np.uint8 if dtype == "uint8" else np.float16
    target_filename = rho1_filename(dtype)
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=".rho1-", suffix=".npy", dir=prepared_dir
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)

    scored_count = 0
    loss_sum = 0.0
    sample_losses: list[np.ndarray] = []

    try:
        out_mmap = np.lib.format.open_memmap(
            tmp_path, mode="w+", dtype=np_dtype, shape=(total_tokens,)
        )
        out_mmap[0] = 0

        def _store_losses(start_pos: int, losses_fp32: np.ndarray) -> None:
            nonlocal scored_count, loss_sum
            n = len(losses_fp32)
            if n == 0:
                return
            loss_sum += float(losses_fp32.sum(dtype=np.float64))
            scored_count += n
            # Keep a bounded subsample (<= 262,144 scalars) for summary quantiles.
            if sum(len(s) for s in sample_losses) < 262_144:
                step = max(1, n // 4096)
                sample_losses.append(losses_fp32[::step].copy())
            if dtype == "uint8":
                q = np.rint(
                    np.clip(losses_fp32 / RHO1_U8_MAX_NATS, 0.0, 1.0) * 255.0
                ).astype(np.uint8)
                out_mmap[start_pos : start_pos + n] = q
            else:
                out_mmap[start_pos : start_pos + n] = np.clip(
                    losses_fp32, 0.0, 65504.0
                ).astype(np.float16)

        use_chunked = ref_config.runtime.output_head_chunk_tokens is not None
        chunk_tokens = ref_config.runtime.output_head_chunk_tokens or score_seq_len

        @torch.no_grad()
        def _score_batch(
            batch_inputs: np.ndarray, batch_targets: np.ndarray
        ) -> np.ndarray:
            x = torch.from_numpy(batch_inputs).to(device=device, dtype=torch.long)
            y = torch.from_numpy(batch_targets).to(device=device, dtype=torch.long)
            with precision_context(ref_config, device):
                if use_chunked:
                    hidden, _ = model.forward_with_aux(x, return_hidden=True)
                    per_tok = chunked_output_head_token_losses(
                        hidden,
                        y,
                        model.output.weight,
                        chunk_tokens,
                        lambda: precision_context(ref_config, device),
                    )
                else:
                    logits = model.forward_with_aux(x)[0]
                    per_tok = functional.cross_entropy(
                        logits.float().flatten(0, 1),
                        y.flatten(),
                        ignore_index=-100,
                        reduction="none",
                    ).view_as(y)
            return per_tok.detach().float().cpu().numpy()

        # Stream full seq_len windows in batches of batch_size, then score any tail.
        full_blocks = (total_tokens - 1) // score_seq_len
        status_path = phase_status_path_for_output(prepared_dir)
        phase_started = time.monotonic()
        last_status_emit = 0.0
        target_positions = max(total_tokens - 1, 1)
        reporter = ProgressReporter(
            "score_rho1",
            operation_id=prepared_dir.name,
            run_id=str(loaded.run_id),
            completed_work=0,
            total_work=target_positions,
            unit="tokens",
        )

        def _publish_rho1_status(state: str, *, force: bool = False) -> None:
            nonlocal last_status_emit
            now = time.monotonic()
            if not force and state == "RUNNING" and now - last_status_emit < 2.0:
                return
            last_status_emit = now
            elapsed = max(now - phase_started, 1e-9)
            tps = scored_count / elapsed if scored_count > 0 else None
            remaining = max(target_positions - scored_count, 0)
            eta = (
                0.0
                if state == "COMPLETE"
                else (remaining / tps if tps and tps > 0 else None)
            )
            mean_loss = round(loss_sum / scored_count, 6) if scored_count > 0 else None
            write_phase_status(
                status_path,
                {
                    "schema_version": 1,
                    "phase": "score_rho1",
                    "run_id": prepared_dir.name,
                    "ref_run_id": str(loaded.run_id),
                    "state": state,
                    "observed_at_utc": datetime.now(UTC).isoformat(
                        timespec="milliseconds"
                    ),
                    "elapsed_seconds": round(elapsed, 3),
                    "completed_work": scored_count,
                    "total_work": target_positions,
                    "unit": "tokens",
                    "eta_seconds": round(eta, 2) if eta is not None else None,
                    "telemetry_summary": {
                        "tokens_per_second": round(tps, 2) if tps is not None else None,
                        "mean_ref_loss": mean_loss,
                    },
                    "advisories": [],
                },
            )

        _publish_rho1_status("RUNNING", force=True)
        try:
            with prepared.open_train() as train_arr:
                for block_start in range(0, full_blocks, batch_size):
                    block_end = min(full_blocks, block_start + batch_size)
                    b_count = block_end - block_start
                    tok_start = block_start * score_seq_len
                    tok_end = block_end * score_seq_len + 1
                    raw_slice = np.asarray(train_arr[tok_start:tok_end], dtype=np.int64)
                    if (
                        raw_slice.max() >= ref_config.model.vocab_size
                        or raw_slice.min() < 0
                    ):
                        raise ValueError(
                            "prepared token IDs fall outside reference model vocabulary"
                        )
                    inp = np.empty((b_count, score_seq_len), dtype=np.int64)
                    tgt = np.empty((b_count, score_seq_len), dtype=np.int64)
                    for i in range(b_count):
                        s = i * score_seq_len
                        inp[i] = raw_slice[s : s + score_seq_len]
                        tgt[i] = raw_slice[s + 1 : s + score_seq_len + 1]
                    losses = _score_batch(inp, tgt)
                    _store_losses(tok_start + 1, losses.reshape(-1))
                    reporter.update(
                        completed_work=scored_count,
                        total_work=target_positions,
                        raw_counters={"scored_positions": scored_count},
                        emit=False,
                    )
                    _publish_rho1_status("RUNNING")

                tail_start = full_blocks * score_seq_len
                tail_len = (total_tokens - 1) - tail_start
                if tail_len > 0:
                    raw_tail = np.asarray(
                        train_arr[tail_start:total_tokens], dtype=np.int64
                    )
                    if (
                        raw_tail.max() >= ref_config.model.vocab_size
                        or raw_tail.min() < 0
                    ):
                        raise ValueError(
                            "prepared token IDs fall outside reference model vocabulary"
                        )
                    inp_t = raw_tail[:-1].reshape(1, tail_len)
                    tgt_t = raw_tail[1:].reshape(1, tail_len)
                    losses_t = _score_batch(inp_t, tgt_t)
                    _store_losses(tail_start + 1, losses_t.reshape(-1))
                    reporter.update(
                        completed_work=scored_count,
                        total_work=target_positions,
                        raw_counters={"scored_positions": scored_count},
                        emit=False,
                    )
        except BaseException:
            _publish_rho1_status("FAILED", force=True)
            reporter.close(failed=True, state="FAILED")
            raise
        _publish_rho1_status("COMPLETE", force=True)
        reporter.close(state="COMPLETE")

        out_mmap.flush()
        if getattr(out_mmap, "_mmap", None) is not None:
            out_mmap._mmap.close()

        digest = sha256_file(tmp_path)
        size_bytes = tmp_path.stat().st_size
        final_path = prepared_dir / target_filename
        # Remove alternate dtype file if re-scoring with a different dtype.
        other_filename = (
            RHO1_FP16_FILENAME
            if target_filename == RHO1_U8_FILENAME
            else RHO1_U8_FILENAME
        )
        (prepared_dir / other_filename).unlink(missing_ok=True)
        os.replace(tmp_path, final_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise

    sampled = (
        np.concatenate(sample_losses)
        if sample_losses
        else np.zeros(1, dtype=np.float32)
    )
    rho1_entry: dict[str, Any] = {
        "format_version": RHO1_FORMAT_VERSION,
        "filename": target_filename,
        "dtype": np.dtype(np_dtype).name,
        "encoding": "ref_loss_nats",
        "quantization_max_nats": RHO1_U8_MAX_NATS if dtype == "uint8" else None,
        "shape": [total_tokens],
        "tokens": total_tokens,
        "size_bytes": size_bytes,
        "sha256": digest,
        "keep_fraction": float(keep_fraction),
        "min_weight": float(min_weight),
        "ref_checkpoint_sha256": ref_checkpoint_sha256,
        "ref_run_id": str(loaded.run_id),
        "ref_step": int(loaded.step),
        "seq_len": score_seq_len,
        "summary": {
            "scored_positions": scored_count,
            "mean_ref_loss": round(loss_sum / max(1, scored_count), 6),
            "p50_ref_loss": round(float(np.percentile(sampled, 50)), 6),
            "p90_ref_loss": round(float(np.percentile(sampled, 90)), 6),
        },
    }

    updated_manifest = {
        key: value
        for key, value in prepared.manifest.items()
        if key != "manifest_sha256"
    }
    updated_manifest["rho1_loss_weights"] = rho1_entry
    updated_manifest["manifest_sha256"] = canonical_digest(updated_manifest)
    _atomic_write_json(manifest_path, updated_manifest)

    # Cold-verify the re-signed prepared cache so callers get immediate cryptographic proof.
    load_prepared_data(prepared_dir, byte_enabled=byte_enabled)
    return {
        "prepared_root": str(prepared_dir),
        "manifest_sha256": updated_manifest["manifest_sha256"],
        "rho1_loss_weights": rho1_entry,
    }


def _handle_cli(args: argparse.Namespace) -> None:
    try:
        result = score_rho1(
            args.prepared_root,
            args.ref_checkpoint,
            keep_fraction=args.keep_fraction,
            min_weight=args.min_weight,
            dtype=args.dtype,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            backend=args.backend,
            device_index=args.device_index,
        )
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Rho-1 scoring failed: {error}", file=sys.stderr)
        raise SystemExit(1) from error
    if args.json:
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        entry = result["rho1_loss_weights"]
        summary = entry["summary"]
        print(
            f"Scored {summary['scored_positions']:,} positions into "
            f"{Path(result['prepared_root']) / entry['filename']} "
            f"({entry['dtype']}, sha256={entry['sha256'][:16]}, "
            f"mean_ref_loss={summary['mean_ref_loss']:.4f}, "
            f"keep_fraction={entry['keep_fraction']}, min_weight={entry['min_weight']})"
        )


def register_parser(data_commands: argparse._SubParsersAction) -> None:
    command = data_commands.add_parser(
        "score-rho1",
        help="Score a prepared token cache offline with a reference model for Rho-1 token weighting",
    )
    command.add_argument(
        "--prepared-root",
        type=Path,
        required=True,
        help="verified prepared data directory containing manifest.json",
    )
    command.add_argument(
        "--ref-checkpoint",
        type=Path,
        required=True,
        help="reference run directory, checkpoint pointer JSON, or checkpoint generation directory",
    )
    command.add_argument(
        "--keep-fraction",
        type=float,
        default=DEFAULT_KEEP_FRACTION,
        help="fraction of highest-excess-loss tokens receiving weight 1.0 (default: 0.70)",
    )
    command.add_argument(
        "--min-weight",
        type=float,
        default=DEFAULT_MIN_WEIGHT,
        help="floor weight for lower-signal tokens below keep-fraction (default: 0.15)",
    )
    command.add_argument(
        "--dtype",
        choices=("fp16", "uint8"),
        default="fp16",
        help="output storage dtype: fp16 (loss_weights.fp16.npy) or uint8 (loss_weights.u8.npy)",
    )
    command.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="number of seq_len windows per forward pass (default: 8)",
    )
    command.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="scoring window length (defaults to reference checkpoint training.seq_len)",
    )
    command.add_argument(
        "--backend",
        type=str,
        default=None,
        help="override device backend (e.g. cpu, xpu, cuda, rocm)",
    )
    command.add_argument(
        "--device-index",
        type=int,
        default=None,
        help="override device index",
    )
    command.add_argument("--json", action="store_true")
    command.set_defaults(handler=_handle_cli)
