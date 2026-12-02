"""Offline GRMC surprise sidecar builder (``klab data score-routing``) and reader.

Scores a prepared token stream against local causal N-gram continuation entropy
(``n in {2, 3, 4}``) plus an optional verified frozen PyTorch reference model,
emitting a 1-byte ``uint8`` score ``s_t`` per token position:
- ``0``   = predictable structural / syntactic / algorithmic continuation
- ``255`` = high point-wise factual / rare-entity surprise

Stored in a sibling ``<prepared_root>.routing/`` directory (``routing_scores.u8.npy``
+ SHA-256-sealed ``routing_scores.manifest.json``) so the prepared root's file
inventory and ``manifest_sha256`` remain completely untouched across ablation rungs.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from klab.canonical import canonical_digest, canonical_json, reject_duplicate_keys
from klab.training.manifest import sha256_file

ROUTING_SCORES_FILENAME = "routing_scores.u8.npy"
ROUTING_MANIFEST_FILENAME = "routing_scores.manifest.json"
ROUTING_FORMAT_VERSION = 1


def routing_sidecar_dir(prepared_root: Path) -> Path:
    """Canonical sibling directory holding routing sidecar artifacts for ``prepared_root``."""
    resolved = Path(prepared_root).resolve()
    return resolved.parent / f"{resolved.name}.routing"


def resolve_routing_data_root(
    data_root: Path,
    *,
    cache_dir: Path | None = None,
    expected_manifest_sha256: str | None = None,
) -> Path:
    """Resolve the root whose sibling ``.routing`` directory backs ``data_root``.

    Fresh and resumed runs carry ``<data_root>.routing/`` directly; runs launched
    from a ``stage_bundle`` (where ``data_root`` is ``<bundle>/assets/data``) fall
    back to a sibling ``*.routing/`` inside ``cache_dir`` authenticated by
    ``expected_manifest_sha256``.
    """
    resolved = Path(data_root).resolve()
    if (
        routing_sidecar_dir(resolved).is_dir()
        or cache_dir is None
        or expected_manifest_sha256 is None
    ):
        return resolved
    cache_resolved = Path(cache_dir).resolve()
    if cache_resolved.is_dir():
        for cand_sidecar in sorted(cache_resolved.glob("*.routing")):
            mpath = cand_sidecar / ROUTING_MANIFEST_FILENAME
            if not mpath.is_file():
                continue
            try:
                payload = json.loads(mpath.read_text(encoding="utf-8"))
            except OSError, ValueError:
                continue
            if (
                isinstance(payload, dict)
                and payload.get("prepared_manifest_sha256") == expected_manifest_sha256
            ):
                base_name = cand_sidecar.name.removesuffix(".routing")
                return cache_resolved / base_name
    return resolved


def compute_ngram_entropy_scores_u8(
    tokens: np.ndarray,
    *,
    num_buckets: int = 262_144,
) -> np.ndarray:
    """Compute vectorized local 2/3/4-gram conditional entropy/rarity in ``[0, 255]``."""
    arr = np.asarray(tokens, dtype=np.uint64).reshape(-1)
    n = int(arr.shape[0])
    if n == 0:
        return np.zeros((0,), dtype=np.uint8)
    if n == 1:
        return np.array([128], dtype=np.uint8)

    mask = np.uint64(max(256, num_buckets) - 1)
    # Require power-of-two bucket mask for O(N) bincount
    if (mask & (mask + np.uint64(1))) != np.uint64(0):
        pow2 = 1 << (int(num_buckets - 1).bit_length())
        mask = np.uint64(pow2 - 1)
    nb = int(mask) + 1

    prev1 = np.empty_like(arr)
    prev1[0] = np.uint64(0)
    prev1[1:] = arr[:-1]

    prev2 = np.empty_like(arr)
    prev2[:2] = np.uint64(0)
    prev2[2:] = arr[:-2]

    prev3 = np.empty_like(arr)
    prev3[:3] = np.uint64(0)
    prev3[3:] = arr[:-3]

    # Context hashes vs full n-gram hashes for orders 2, 3, 4
    c1 = (prev1 * np.uint64(1_000_003)) & mask
    bi = (c1 ^ (arr * np.uint64(97_231))) & mask

    c2 = ((prev2 * np.uint64(7_340_033)) ^ c1) & mask
    tri = (c2 ^ (arr * np.uint64(196_613))) & mask

    c3 = ((prev3 * np.uint64(12_582_917)) ^ c2) & mask
    quad = (c3 ^ (arr * np.uint64(393_241))) & mask

    cnt_c1 = np.bincount(c1, minlength=nb)[c1].astype(np.float32)
    cnt_bi = np.bincount(bi, minlength=nb)[bi].astype(np.float32)

    cnt_c2 = np.bincount(c2, minlength=nb)[c2].astype(np.float32)
    cnt_tri = np.bincount(tri, minlength=nb)[tri].astype(np.float32)

    cnt_c3 = np.bincount(c3, minlength=nb)[c3].astype(np.float32)
    cnt_quad = np.bincount(quad, minlength=nb)[quad].astype(np.float32)

    # Empirical negative log-conditional probability -log P(x_t | ctx)
    surp2 = -np.log(np.clip(cnt_bi / np.maximum(cnt_c1, 1.0), 1e-6, 1.0))
    surp3 = -np.log(np.clip(cnt_tri / np.maximum(cnt_c2, 1.0), 1e-6, 1.0))
    surp4 = -np.log(np.clip(cnt_quad / np.maximum(cnt_c3, 1.0), 1e-6, 1.0))

    blended = 0.25 * surp2 + 0.40 * surp3 + 0.35 * surp4
    p05 = float(np.percentile(blended, 5.0))
    p95 = float(np.percentile(blended, 95.0))
    span = max(p95 - p05, 1e-5)
    normed = np.clip((blended - p05) / span, 0.0, 1.0)
    return np.rint(normed * 255.0).astype(np.uint8)


def _score_with_reference_model(
    tokens: np.ndarray,
    ref_checkpoint: Path,
    *,
    batch_size: int = 4,
    seq_len: int | None = None,
    max_nats: float = 12.0,
) -> tuple[np.ndarray, str]:
    """Compute per-token ``[0, 1]`` normalized surprisal under a frozen reference model."""
    import torch

    from klab.config.models import RunConfig
    from klab.data.rho1 import _resolve_ref_checkpoint
    from klab.engines.output_head import chunked_output_head_token_losses
    from klab.model.engram_nvme import engram_runtime_context
    from klab.model.transformer import DenseLM
    from klab.runtime import precision_context, torch_device_for
    from klab.training.checkpoints import CheckpointManager

    run_dir, ckpt_target = _resolve_ref_checkpoint(ref_checkpoint)
    manager = CheckpointManager(run_dir)
    report = manager.verify(ckpt_target)
    if not report.valid:
        raise ValueError(f"reference checkpoint failed verification: {report.errors}")
    loaded = manager.load(ckpt_target, verified=report)
    ref_config = RunConfig.model_validate(loaded.config)
    if ref_config.runtime.engine != "pytorch":
        raise ValueError(
            "score-routing currently requires a PyTorch reference checkpoint"
        )

    ckpt_manifest_path = (
        run_dir
        / "checkpoints"
        / json.loads(ckpt_target.read_text(encoding="utf-8"))["relative_path"]
        / "manifest.json"
        if ckpt_target.is_file()
        else ckpt_target / "manifest.json"
    )
    ckpt_sha = str(json.loads(ckpt_manifest_path.read_text(encoding="utf-8"))["sha256"])

    device = torch_device_for(
        ref_config.runtime.backend, ref_config.runtime.device_index
    )
    eff_seq = min(
        int(seq_len or ref_config.training.seq_len),
        int(ref_config.model.max_seq_len),
    )

    with engram_runtime_context(sparse_row_adagrad=ref_config.uses_sparse_engram):
        model = DenseLM(ref_config.model, ref_config.attention)
    if ref_config.runtime.master_weight_dtype == "bf16_sr":
        model = model.to(dtype=torch.bfloat16)
    model.load_state_dict(loaded.model, strict=True)
    model = model.to(device)
    model.eval()

    flat_ids = np.asarray(tokens, dtype=np.int64).reshape(-1)
    total = int(flat_ids.shape[0])
    ref_norm = np.zeros((total,), dtype=np.float32)
    if total < 2:
        return ref_norm, ckpt_sha

    window = min(eff_seq, total - 1)
    starts = list(range(0, total - 1, window))
    with torch.no_grad():
        for b0 in range(0, len(starts), max(1, batch_size)):
            batch_starts = starts[b0 : b0 + max(1, batch_size)]
            in_rows: list[np.ndarray] = []
            tg_rows: list[np.ndarray] = []
            lengths: list[int] = []
            for st in batch_starts:
                ed = min(st + window, total - 1)
                ln = ed - st
                lengths.append(ln)
                inp = np.zeros((window,), dtype=np.int64)
                tgt = np.full((window,), -100, dtype=np.int64)
                inp[:ln] = flat_ids[st : st + ln]
                tgt[:ln] = flat_ids[st + 1 : st + 1 + ln]
                in_rows.append(inp)
                tg_rows.append(tgt)
            x = torch.from_numpy(np.stack(in_rows, axis=0)).to(device)
            y = torch.from_numpy(np.stack(tg_rows, axis=0)).to(device)
            with precision_context(ref_config, device):
                hidden, _ = model.forward_with_aux(x, return_hidden=True)
            losses = chunked_output_head_token_losses(
                hidden,
                y,
                model.output.weight,
                chunk_tokens=min(2048, window * len(batch_starts)),
                precision=lambda: precision_context(ref_config, device),
            )
            losses_np = losses.detach().cpu().numpy().reshape(len(batch_starts), window)
            for row_i, (st, ln) in enumerate(zip(batch_starts, lengths, strict=True)):
                ref_norm[st + 1 : st + 1 + ln] = np.clip(
                    losses_np[row_i, :ln] / max(float(max_nats), 1e-6), 0.0, 1.0
                )
    ref_norm[0] = ref_norm[1]
    return ref_norm, ckpt_sha


def build_routing_sidecar(
    prepared_root: Path,
    *,
    ref_checkpoint: Path | None = None,
    ngram_weight: float = 0.5,
    batch_size: int = 4,
    seq_len: int | None = None,
    max_nats: float = 12.0,
) -> dict[str, Any]:
    """Build and seal ``routing_scores.u8.npy`` in sibling ``<prepared_root>.routing/``."""
    if not 0.0 <= ngram_weight <= 1.0:
        raise ValueError("ngram_weight must be in [0.0, 1.0]")
    root = Path(prepared_root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"prepared root directory not found: {root}")

    prepared_manifest_sha256: str | None = None
    source_tokens_file: str | None = None
    source_tokens_sha256: str | None = None
    if (root / "manifest.json").is_file():
        from klab.data.packing import load_prepared_data

        byte_enabled = (root / "train_byte_addresses.npy").is_file()
        prepared = load_prepared_data(root, byte_enabled=byte_enabled)
        prepared_manifest_sha256 = str(prepared.manifest["manifest_sha256"])
        with prepared.open_train() as train_arr:
            tokens = np.asarray(train_arr[:])
    else:
        for candidate_name in ("train.npy", "train_tokens.npy"):
            candidate_path = root / candidate_name
            if candidate_path.is_file():
                source_tokens_file = candidate_name
                source_tokens_sha256 = sha256_file(candidate_path)
                tokens = np.load(candidate_path, mmap_mode="r")
                break
        else:
            raise FileNotFoundError(
                f"prepared manifest.json or train.npy not found in {root}"
            )

    ngram_u8 = compute_ngram_entropy_scores_u8(tokens)
    ref_sha: str | None = None
    if ref_checkpoint is not None:
        ref_norm, ref_sha = _score_with_reference_model(
            tokens,
            ref_checkpoint,
            batch_size=batch_size,
            seq_len=seq_len,
            max_nats=max_nats,
        )
        combined = (1.0 - float(ngram_weight)) * ref_norm + float(ngram_weight) * (
            ngram_u8.astype(np.float32) / 255.0
        )
        scores_u8 = np.rint(np.clip(combined, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        scores_u8 = ngram_u8

    sidecar_dir = routing_sidecar_dir(root)
    sidecar_dir.mkdir(parents=True, exist_ok=True)
    out_path = sidecar_dir / ROUTING_SCORES_FILENAME
    tmp_fd, tmp_name = tempfile.mkstemp(
        prefix=".routing-", suffix=".npy", dir=sidecar_dir
    )
    os.close(tmp_fd)
    tmp_path = Path(tmp_name)
    try:
        np.save(tmp_path, scores_u8)
        os.replace(tmp_path, out_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()

    scores_sha = sha256_file(out_path)
    manifest_payload: dict[str, Any] = {
        "format_version": ROUTING_FORMAT_VERSION,
        "created_at": datetime.now(UTC).isoformat(),
        "prepared_manifest_sha256": prepared_manifest_sha256,
        "source_tokens_file": source_tokens_file,
        "source_tokens_sha256": source_tokens_sha256,
        "routing_scores_file": ROUTING_SCORES_FILENAME,
        "routing_scores_sha256": scores_sha,
        "num_tokens": int(scores_u8.shape[0]),
        "ngram_weight": float(ngram_weight) if ref_checkpoint is not None else 1.0,
        "reference_checkpoint_sha256": ref_sha,
        "mean_score_u8": round(float(scores_u8.mean()), 4),
    }
    manifest_sha = canonical_digest(manifest_payload)
    sealed = {**manifest_payload, "sha256": manifest_sha}
    manifest_file = sidecar_dir / ROUTING_MANIFEST_FILENAME
    manifest_file.write_bytes(canonical_json(sealed) + b"\n")
    return sealed


class RoutingScoreSidecarReader:
    """Verified read-only mmap reader for sibling ``<prepared_root>.routing/``."""

    def __init__(
        self,
        root_dir: Path,
        *,
        expected_num_tokens: int | None = None,
        expected_manifest_sha256: str | None = None,
        expected_manifest_file_sha256: str | None = None,
        expected_scores_file_sha256: str | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.sidecar_dir = routing_sidecar_dir(self.root_dir)
        self.scores_path = self.sidecar_dir / ROUTING_SCORES_FILENAME
        self.manifest_path = self.sidecar_dir / ROUTING_MANIFEST_FILENAME
        if not self.scores_path.is_file() or not self.manifest_path.is_file():
            raise FileNotFoundError(
                f"routing sidecar not found in {self.sidecar_dir}; run "
                f"`klab data score-routing --prepared-root {self.root_dir}`"
            )
        if expected_manifest_file_sha256 is not None and (
            sha256_file(self.manifest_path) != expected_manifest_file_sha256
        ):
            raise ValueError(
                "routing_scores.manifest.json digest does not match run manifest"
            )
        raw = json.loads(
            self.manifest_path.read_text(encoding="utf-8"),
            object_pairs_hook=reject_duplicate_keys,
        )
        if not isinstance(raw, dict):
            raise TypeError("routing_scores.manifest.json must be a JSON object")
        recorded_sha = raw.pop("sha256", None)
        if not isinstance(recorded_sha, str) or canonical_digest(raw) != recorded_sha:
            raise ValueError("routing_scores.manifest.json failed SHA-256 seal check")
        actual_file_sha = sha256_file(self.scores_path)
        if actual_file_sha != raw.get("routing_scores_sha256"):
            raise ValueError("routing_scores.u8.npy digest does not match manifest")
        if (
            expected_scores_file_sha256 is not None
            and actual_file_sha != expected_scores_file_sha256
        ):
            raise ValueError("routing_scores.u8.npy digest does not match run manifest")
        scores = np.load(self.scores_path, mmap_mode="r")
        manifest_tokens = int(raw.get("num_tokens", -1))
        if int(scores.shape[0]) != manifest_tokens:
            raise ValueError(
                "routing_scores.u8.npy length does not match manifest num_tokens"
            )
        if expected_num_tokens is not None and manifest_tokens != int(
            expected_num_tokens
        ):
            raise ValueError(
                f"routing sidecar token count ({manifest_tokens}) does not match "
                f"prepared training stream ({int(expected_num_tokens)})"
            )
        if expected_manifest_sha256 is not None:
            if raw.get("prepared_manifest_sha256") != expected_manifest_sha256:
                raise ValueError(
                    "routing sidecar prepared_manifest_sha256 does not match prepared data"
                )
        elif raw.get("source_tokens_file") is not None:
            src_file = self.root_dir / str(raw["source_tokens_file"])
            if not src_file.is_file() or sha256_file(src_file) != raw.get(
                "source_tokens_sha256"
            ):
                raise ValueError(
                    "routing sidecar source token file digest does not match"
                )
        self.manifest = raw
        self.manifest_sha256 = recorded_sha
        self._scores = scores

    def block_scores(self, dataset: Any, index: int) -> np.ndarray:
        """Return ``uint8 [seq_len]`` target routing scores aligned with ``dataset`` block ``index``."""
        block = int(dataset.block_indices[index])
        seq_len = int(dataset.seq_len)
        start = block * seq_len
        end = start + seq_len + 1
        if end > int(self._scores.shape[0]):
            raise ValueError(
                f"routing sidecar slice [{start + 1}:{end}] exceeds sidecar length {int(self._scores.shape[0])}"
            )
        return np.asarray(self._scores[start + 1 : end], dtype=np.uint8)


def _handle_score_routing(args: argparse.Namespace) -> None:
    sealed = build_routing_sidecar(
        args.prepared_root,
        ref_checkpoint=args.reference_checkpoint,
        ngram_weight=args.ngram_weight,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        max_nats=args.max_nats,
    )
    if args.json:
        print(json.dumps(sealed, indent=2, sort_keys=True))
    else:
        out_file = routing_sidecar_dir(args.prepared_root) / ROUTING_SCORES_FILENAME
        print(
            f"Wrote {out_file} "
            f"(tokens={sealed['num_tokens']:,}, mean_u8={sealed['mean_score_u8']:.1f}, "
            f"sha256={sealed['routing_scores_sha256'][:16]})"
        )


def register_parser(data_commands: argparse._SubParsersAction) -> None:
    command = data_commands.add_parser(
        "score-routing",
        help="Build 1-byte uint8 token surprise sidecar for DarkMatter GradientValve routing",
    )
    command.add_argument(
        "--prepared-root",
        type=Path,
        required=True,
        help="Prepared data directory (sidecar is written to <prepared-root>.routing/)",
    )
    command.add_argument(
        "--reference-checkpoint",
        type=Path,
        default=None,
        help="Optional verified PyTorch reference run/checkpoint directory",
    )
    command.add_argument(
        "--ngram-weight",
        type=float,
        default=0.5,
        help="Blend weight in [0, 1] between reference model surprisal and 2/3/4-gram entropy (default: 0.5)",
    )
    command.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Reference model scoring batch size (default: 4)",
    )
    command.add_argument(
        "--seq-len",
        type=int,
        default=None,
        help="Optional sequence window override for reference scoring",
    )
    command.add_argument(
        "--max-nats",
        type=float,
        default=12.0,
        help="Surprisal ceiling in nats mapped to 255 (default: 12.0)",
    )
    command.add_argument(
        "--json",
        action="store_true",
        help="Emit sealed sidecar manifest as JSON",
    )
    command.set_defaults(handler=_handle_score_routing)
