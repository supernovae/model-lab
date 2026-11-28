"""Tests for semantic_knn mixture ordering and offline Rho-1 selective token weighting."""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml
from lab_fixtures import write_smoke_inputs

from klab import token_encode_worker
from klab.canonical import canonical_json
from klab.config.loading import load_config
from klab.config.models import RunConfig
from klab.corpus import mixture
from klab.corpus.mixture_schedule import SCHEDULE_RANGE
from klab.corpus.release_verify import verification_settings
from klab.corpus.semantic_knn import (
    _NUM_PERMS,
    simhash_similarity,
    sketch_texts,
)
from klab.data.encoding import EncoderPool
from klab.data.packing import load_prepared_data, prepare_data
from klab.data.rho1 import (
    compute_rho1_token_weights,
    score_rho1,
)
from klab.data.tokenizer import load_tokenizer
from klab.engines.output_head import (
    chunked_output_head_weighted_cross_entropy,
    weighted_cross_entropy_from_logits,
)
from klab.training.checkpoints import CheckpointManager
from klab.training.manifest import sha256_file
from klab.training.trainer import train


def test_semantic_knn_sketch_determinism_and_encoder_pool_parity(
    tmp_path: Path,
) -> None:
    texts = [
        "orbital mechanics keplerian ellipses perihelion aphelion telescope spectrograph starlight",
        "keplerian ellipses orbital mechanics perihelion telescope spectrograph exoplanet transit",
        "sourdough starter fermentation hydration autolyse oven spring crust crumb flour",
        "fermentation sourdough starter hydration autolyse crust crumb bread flour baking",
        "llvm register allocation ssa dominance frontier phi node compiler backend codegen",
        "ssa dominance frontier llvm register allocation phi node compiler optimization pass",
    ]
    mh_a, sh_a = sketch_texts(texts)
    mh_b, sh_b = sketch_texts(texts)
    assert mh_a.shape == (len(texts), _NUM_PERMS)
    assert mh_a.dtype == np.uint32
    assert sh_a.shape == (len(texts), 2)
    assert sh_a.dtype == np.uint64
    assert np.array_equal(mh_a, mh_b)
    assert np.array_equal(sh_a, sh_b)

    # Related pairs must have higher MinHash Jaccard and SimHash similarity than unrelated pairs.
    sim_same = simhash_similarity(
        int(sh_a[0, 0]), int(sh_a[0, 1]), int(sh_a[1, 0]), int(sh_a[1, 1])
    )
    sim_diff = simhash_similarity(
        int(sh_a[0, 0]), int(sh_a[0, 1]), int(sh_a[2, 0]), int(sh_a[2, 1])
    )
    jacc_same = float((mh_a[0] == mh_a[1]).mean())
    jacc_diff = float((mh_a[0] == mh_a[2]).mean())
    assert sim_same > sim_diff
    assert jacc_same > jacc_diff

    # EncoderPool b"S" (file spans) and b"s" (packed texts) must match inline sketches bit-for-bit.
    jsonl = tmp_path / "docs.jsonl"
    locations: list[tuple[int, int]] = []
    with jsonl.open("wb") as handle:
        for text in texts:
            off = handle.tell()
            line = canonical_json({"text": text}) + b"\n"
            handle.write(line)
            locations.append((off, len(line)))

    with EncoderPool(2, "", eos=0) as pool:
        fut_s = pool.submit(b"s" + token_encode_worker.pack_texts(texts))
        fut_f = pool.submit(
            b"S" + token_encode_worker.pack_documents(str(jsonl), locations)
        )
        mh_s_raw, sh_s_raw = fut_s.result()
        mh_f_raw, sh_f_raw = fut_f.result()

    assert np.array_equal(
        np.frombuffer(mh_s_raw, dtype=np.uint32).reshape(len(texts), _NUM_PERMS), mh_a
    )
    assert np.array_equal(
        np.frombuffer(sh_s_raw, dtype=np.uint64).reshape(len(texts), 2), sh_a
    )
    assert np.array_equal(
        np.frombuffer(mh_f_raw, dtype=np.uint32).reshape(len(texts), _NUM_PERMS), mh_a
    )
    assert np.array_equal(
        np.frombuffer(sh_f_raw, dtype=np.uint64).reshape(len(texts), 2), sh_a
    )


def _build_semantic_release_fixture(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> tuple[Path, Path, Path]:
    """Create a sealed uint16 reference mixture with 4 interleaved semantic clusters."""
    work_root = tmp_path / "work"
    work_root.mkdir()
    monkeypatch.setenv("KLAB_WORK_DIR", str(work_root))

    release = work_root / "releases" / ("a" * 64)
    (release / "lm").mkdir(parents=True)

    # 4 distinct semantic topics interleaved across documents so baseline has low adjacency.
    topic_vocab = [
        "astronomy telescope nebula galaxy redshift pulsar supernova orbit starlight cosmos",
        "sourdough flour yeast fermentation oven crumb baguette brioche kneading dough",
        "compiler parser bytecode register allocator ssa graph optimizer llvm codegen",
        "botany photosynthesis chlorophyll xylem phloem stamen petal rootstock germination",
    ]
    docs = []
    for idx in range(48):
        topic = topic_vocab[idx % 4]
        # Slightly vary each document while keeping strong within-topic semantic overlap.
        text = (
            f"article {idx} covering {topic} with detailed notes on "
            f"{topic} and section {idx // 4} analysis"
        )
        doc_id = hashlib.sha256(f"doc-{idx}".encode()).hexdigest()
        docs.append(
            {
                "document_id": doc_id,
                "source_id": "wiki",
                "split": "train",
                "drop_reason": None,
                "content_sha256": hashlib.sha256(text.encode()).hexdigest(),
                "text": text,
                "domains": ["general"],
                "rights": {"training_eligibility": "eligible"},
            }
        )
    # One held-out validation doc (must never enter semantic_knn index).
    val_text = "validation heldout astronomy telescope nebula"
    docs.append(
        {
            "document_id": hashlib.sha256(b"val-0").hexdigest(),
            "source_id": "wiki",
            "split": "validation",
            "drop_reason": None,
            "content_sha256": hashlib.sha256(val_text.encode()).hexdigest(),
            "text": val_text,
            "domains": ["general"],
            "rights": {"training_eligibility": "eligible"},
        }
    )

    (release / "documents.jsonl").write_bytes(
        b"".join(canonical_json(row) + b"\n" for row in docs)
    )
    (release / "lm/train.lineage.jsonl").write_bytes(
        b"".join(
            canonical_json({"record_id": row["document_id"]}) + b"\n"
            for row in docs
            if row["split"] == "train"
        )
    )
    (release / "sources.json").write_text(
        json.dumps(
            [
                {
                    "id": "wiki",
                    "explicit_training_restriction": "none_found",
                    "rights_policy": {"training_eligibility": "eligible"},
                }
            ]
        )
    )
    (release / "report.json").write_text(
        json.dumps(
            {
                "requested_mixture": {"general": 1.0},
                "split_counts": {"train": 48, "validation": 1},
            }
        )
    )
    manifest = {
        "release_id": release.name,
        "files": {
            name: {"sha256": sha256_file(release / name)}
            for name in (
                "documents.jsonl",
                "lm/train.lineage.jsonl",
                "sources.json",
                "report.json",
            )
        },
    }
    (release / "manifest.json").write_text(json.dumps(manifest))

    # Build a real tiny byte-level smoke tokenizer so EncoderPool tokenizes uint16 IDs cleanly.
    tok_setup = tmp_path / "tok_setup"
    tok_setup.mkdir(parents=True, exist_ok=True)
    smoke_yaml = write_smoke_inputs(tok_setup)
    smoke_cfg = load_config(smoke_yaml)
    tok_dir = smoke_cfg.tokenizer.path.parent
    tok_yaml = tmp_path / "tok_setup" / "tokenizer.yaml"

    def _fake_verify_release(path: Path) -> dict:
        return manifest

    def _fake_open_release(path: Path):
        class _Ctx:
            def __enter__(self):
                return SimpleNamespace(
                    root=release,
                    manifest=manifest,
                    member=lambda name: release / name,
                    member_paths=lambda name: [release / name],
                    require_unchanged=lambda: None,
                )

            def __exit__(self, *exc):
                return False

        return _Ctx()

    tok_obj = load_tokenizer(tok_dir / "tokenizer.json")
    tok_sha = sha256_file(tok_dir / "tokenizer.json")
    monkeypatch.setattr(mixture, "verify_release", _fake_verify_release)
    monkeypatch.setattr("klab.corpus.semantic_knn.open_release", _fake_open_release)
    monkeypatch.setattr(mixture, "_tokenizer", lambda *args: (tok_obj, tok_sha))
    monkeypatch.setattr(
        mixture,
        "load_tokenizer_config",
        lambda path: SimpleNamespace(output_dir=tok_dir),
    )

    inventory = work_root / "families.jsonl"
    inventory.write_bytes(
        b"".join(
            canonical_json(
                {
                    "document_id": row["document_id"],
                    "family_id": "fam-" + row["document_id"][:12],
                    "split": row["split"],
                    "stratum": "general",
                    "content_sha256": row["content_sha256"],
                }
            )
            + b"\n"
            for row in docs
        )
    )

    base_decl = work_root / "base.yaml"
    base_decl.write_text(
        yaml.safe_dump(
            {
                "schema_version": 1,
                "release_path": str(release),
                "tokenizer_config": str(tok_yaml),
                "family_inventory": str(inventory),
                "source_strata": {"wiki": "general"},
                "target_quotas": {"general": 900},
                "seed": 17,
                "max_exposures": 1,
                "token_cache": "sealed",
                "segment_dtype": "uint16",
                "token_output": "references",
            },
            sort_keys=False,
        )
    )
    base_out = work_root / "base-mixture"
    return work_root, base_decl, base_out


def test_semantic_knn_mixture_materialization_and_audit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work_root, base_decl, base_out = _build_semantic_release_fixture(
        tmp_path, monkeypatch
    )

    # Validation check: semantic_knn-only options refused on other kinds.
    bad = yaml.safe_load(base_decl.read_text())
    bad["sequence_order"] = {
        "kind": "source",
        "base_declaration": str(base_decl),
        "base_output": str(base_out),
        "lsh_bands": 8,
    }
    with pytest.raises(ValueError, match="semantic_knn"):
        mixture.MixtureDeclaration.model_validate(bad)

    with verification_settings(workers=2):
        base_receipt = mixture.materialize_mixture(base_decl, base_out)
        assert base_receipt["token_schedule"]["segments"]

        sem_decl = work_root / "semantic.yaml"
        sem_payload = yaml.safe_load(base_decl.read_text())
        sem_payload["sequence_order"] = {
            "kind": "semantic_knn",
            "base_declaration": str(base_decl),
            "base_output": str(base_out),
            "lsh_bands": 16,
            "max_bucket_size": 32,
        }
        sem_decl.write_text(yaml.safe_dump(sem_payload, sort_keys=False))
        sem_out = work_root / "semantic-mixture"

        sem_receipt = mixture.materialize_mixture(sem_decl, sem_out)
        so = sem_receipt["sequence_order"]
        assert so["kind"] == "semantic_knn"
        assert so["clustered_records"] == base_receipt["records"]
        assert so["semantic_knn_index"]["indexed_documents"] == 48
        assert (
            so["mean_adjacent_similarity_after"] > so["mean_adjacent_similarity_before"]
        )
        assert so["cluster_transitions_after"] < so["cluster_transitions_before"]

        # Exact inventory preservation: identical multiset of (record_line, schedule_range) pairs!
        base_lines = (
            (base_out / "train.records.jsonl").read_bytes().splitlines(keepends=True)
        )
        sem_lines = (
            (sem_out / "train.records.jsonl").read_bytes().splitlines(keepends=True)
        )
        base_sched = (base_out / "train.schedule.bin").read_bytes()
        sem_sched = (sem_out / "train.schedule.bin").read_bytes()
        assert len(base_lines) == len(sem_lines) == base_receipt["records"]
        assert len(base_sched) == len(sem_sched)
        base_pairs = Counter(
            (
                base_lines[i],
                base_sched[i * SCHEDULE_RANGE.size : (i + 1) * SCHEDULE_RANGE.size],
            )
            for i in range(len(base_lines))
        )
        sem_pairs = Counter(
            (
                sem_lines[i],
                sem_sched[i * SCHEDULE_RANGE.size : (i + 1) * SCHEDULE_RANGE.size],
            )
            for i in range(len(sem_lines))
        )
        assert base_pairs == sem_pairs
        assert (
            sem_receipt["token_schedule"]["segments"]
            == base_receipt["token_schedule"]["segments"]
        )
        assert (
            sem_receipt["actual_target_tokens"] == base_receipt["actual_target_tokens"]
        )

        # Cryptographic audit must pass byte-for-byte!
        audited = mixture.verify_mixture(sem_decl, sem_out, audit=True)
        assert audited == sem_receipt

        # Reseal also succeeds.
        resealed = mixture.verify_mixture(sem_decl, sem_out, reseal=True)
        assert resealed == sem_receipt

        # Tampering with train.schedule.bin is detected by verification.
        sched_path = sem_out / "train.schedule.bin"
        orig = sched_path.read_bytes()
        tampered = bytearray(orig)
        tampered[0] ^= 0xFF
        sched_path.write_bytes(bytes(tampered))
        with pytest.raises(ValueError):
            mixture.verify_mixture(sem_decl, sem_out, audit=True)


def test_rho1_weight_math_and_gradient_scale_invariance() -> None:
    torch.manual_seed(0)
    b, t, d, v = 2, 16, 32, 64
    hidden = torch.randn(b, t, d, requires_grad=True)
    proj = torch.randn(v, d, requires_grad=True)
    targets = torch.randint(0, v, (b, t))
    targets[0, 0] = -100
    targets[1, -1] = -100
    ref_losses = torch.rand(b, t) * 5.0

    # 1. Exact rank-thresholding & update-sum normalization.
    logits = torch.nn.functional.linear(hidden, proj)
    per_tok = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="none"
    ).view_as(targets)
    weights, diag = compute_rho1_token_weights(
        per_tok, ref_losses, targets, keep_fraction=0.70, min_weight=0.15
    )
    valid = targets != -100
    n_valid = int(valid.sum().item())
    assert weights[~valid].abs().max().item() == 0.0
    assert weights[valid].sum().item() == pytest.approx(float(n_valid), rel=1e-6)
    assert diag["rho1_kept_fraction"].item() == pytest.approx(
        math.ceil(0.70 * n_valid) / n_valid, rel=1e-6
    )

    # 2. keep_fraction=1.0 or min_weight=1.0 reduces identically to unweighted CE.
    ce_unweighted = torch.nn.functional.cross_entropy(
        logits.flatten(0, 1), targets.flatten(), ignore_index=-100, reduction="sum"
    )
    ce_full, _ = weighted_cross_entropy_from_logits(
        logits, targets, ref_losses, keep_fraction=1.0, min_weight=0.15
    )
    assert torch.allclose(ce_full, ce_unweighted, atol=1e-5, rtol=1e-5)

    # 3. Chunked output head matches full logits for forward loss AND backward gradients!
    h1 = hidden.detach().clone().requires_grad_(True)
    p1 = proj.detach().clone().requires_grad_(True)
    loss_full, _ = weighted_cross_entropy_from_logits(
        torch.nn.functional.linear(h1, p1),
        targets,
        ref_losses,
        keep_fraction=0.70,
        min_weight=0.15,
    )
    loss_full.backward()

    h2 = hidden.detach().clone().requires_grad_(True)
    p2 = proj.detach().clone().requires_grad_(True)
    loss_chunked, _ = chunked_output_head_weighted_cross_entropy(
        h2,
        targets,
        p2,
        ref_losses,
        chunk_tokens=7,
        precision=torch.no_grad
        if False
        else lambda: torch.autocast("cpu", enabled=False),
        keep_fraction=0.70,
        min_weight=0.15,
    )
    loss_chunked.backward()
    assert torch.allclose(loss_full, loss_chunked, atol=1e-5, rtol=1e-5)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("storage_dtype", ["fp16", "uint8"])
def test_score_rho1_cli_and_training_end_to_end(
    tmp_path: Path, storage_dtype: str
) -> None:
    baseline_yaml = write_smoke_inputs(tmp_path)
    base = load_config(baseline_yaml).model_dump(mode="json")
    base["logging"]["root_dir"] = str(tmp_path / "ref_runs")
    base["checkpoint"]["every_steps"] = 2
    base["evaluation"]["every_steps"] = 2
    base["training"]["max_steps"] = 2
    base["training"]["max_tokens"] = 1_000_000
    base["training"]["micro_batch_size"] = 2
    base["training"]["gradient_accumulation"] = 2
    base["training"]["seq_len"] = 16
    ref_cfg = RunConfig.model_validate(base)

    # 1. Train a tiny reference checkpoint.
    ref_run_id = train(ref_cfg)
    ref_run_dir = tmp_path / "ref_runs" / ref_run_id

    # 2. Prepare token cache for the downstream run.
    prepared = prepare_data(ref_cfg, load_tokenizer(ref_cfg.tokenizer.path))
    prepared_root = prepared.root

    # Refusal check: training with token_loss_weighting=rho1 before scoring fails clearly.
    rho1_base = dict(base)
    rho1_base["logging"] = {**base["logging"], "root_dir": str(tmp_path / "fail_runs")}
    rho1_base["training"] = {
        **base["training"],
        "max_steps": 4,
        "token_loss_weighting": "rho1",
    }
    with pytest.raises(ValueError, match="score-rho1"):
        train(RunConfig.model_validate(rho1_base))

    # 3. Run `klab data score-rho1` via CLI subprocess to exercise argument parsing & JSON output.
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "klab",
            "data",
            "score-rho1",
            "--prepared-root",
            str(prepared_root),
            "--ref-checkpoint",
            str(ref_run_dir),
            "--keep-fraction",
            "0.70",
            "--min-weight",
            "0.15",
            "--dtype",
            storage_dtype,
            "--batch-size",
            "4",
            "--json",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    cli_report = json.loads(proc.stdout)
    entry = cli_report["rho1_loss_weights"]
    expected_name = (
        "loss_weights.u8.npy" if storage_dtype == "uint8" else "loss_weights.fp16.npy"
    )
    assert entry["filename"] == expected_name
    assert (prepared_root / expected_name).is_file()
    assert entry["keep_fraction"] == 0.70
    assert entry["min_weight"] == 0.15
    assert entry["summary"]["scored_positions"] == prepared.train_tokens - 1

    # Verify manifest SHA-256 binding via load_prepared_data.
    reloaded = load_prepared_data(prepared_root, byte_enabled=False)
    assert reloaded.train_loss_weights is not None
    assert reloaded.train_loss_weights.shape == (prepared.train_tokens,)
    assert reloaded.rho1_metadata is not None
    assert reloaded.rho1_metadata["sha256"] == entry["sha256"]

    # 4. Train with token_loss_weighting=rho1 (full 4 steps + chunked head + exact resume from step 2).
    train_base = load_config(baseline_yaml).model_dump(mode="json")
    train_base["logging"]["root_dir"] = str(tmp_path / f"rho1_full_{storage_dtype}")
    train_base["checkpoint"]["every_steps"] = 2
    train_base["evaluation"]["every_steps"] = 2
    train_base["training"].update(
        max_steps=4,
        max_tokens=1_000_000,
        micro_batch_size=2,
        gradient_accumulation=2,
        seq_len=16,
        token_loss_weighting="rho1",
    )
    train_base["runtime"]["output_head_chunk_tokens"] = 16
    full_cfg = RunConfig.model_validate(train_base)
    full_id = train(full_cfg)
    full_dir = tmp_path / f"rho1_full_{storage_dtype}" / full_id
    step2_ckpt = next((full_dir / "checkpoints").glob("step_00000002_*"))

    resume_base = {
        **train_base,
        "logging": {
            **train_base["logging"],
            "root_dir": str(tmp_path / f"rho1_resumed_{storage_dtype}"),
        },
    }
    resumed_id = train(RunConfig.model_validate(resume_base), resume=step2_ckpt)
    resumed_dir = tmp_path / f"rho1_resumed_{storage_dtype}" / resumed_id

    left = CheckpointManager(full_dir).load(full_dir / "checkpoints" / "latest.json")
    right = CheckpointManager(resumed_dir).load(
        resumed_dir / "checkpoints" / "latest.json"
    )
    assert left.validation_loss == pytest.approx(
        right.validation_loss, rel=0.0, abs=0.0
    )
    for name in left.model:
        assert torch.equal(left.model[name], right.model[name])

    # 5. Tampering with loss_weights file must fail prepared cache verification!
    weight_file = prepared_root / expected_name
    raw_bytes = bytearray(weight_file.read_bytes())
    raw_bytes[-1] ^= 0xFF
    weight_file.write_bytes(bytes(raw_bytes))
    with pytest.raises(ValueError):
        load_prepared_data(prepared_root, byte_enabled=False)


def test_rho1_sharded_zero2_training(tmp_path: Path) -> None:
    baseline_yaml = write_smoke_inputs(tmp_path)
    base = load_config(baseline_yaml).model_dump(mode="json")
    base["logging"]["root_dir"] = str(tmp_path / "ref_runs")
    base["checkpoint"]["every_steps"] = 2
    base["evaluation"]["every_steps"] = 2
    base["training"].update(
        max_steps=2,
        max_tokens=1_000_000,
        micro_batch_size=2,
        gradient_accumulation=2,
        seq_len=16,
    )
    ref_cfg = RunConfig.model_validate(base)
    ref_id = train(ref_cfg)
    prepared = prepare_data(ref_cfg, load_tokenizer(ref_cfg.tokenizer.path))
    score_rho1(
        prepared.root,
        tmp_path / "ref_runs" / ref_id,
        keep_fraction=0.70,
        min_weight=0.15,
        dtype="fp16",
        batch_size=4,
    )

    sharded_payload = {
        **base,
        "logging": {**base["logging"], "root_dir": str(tmp_path / "sharded_rho1")},
        "training": {
            **base["training"],
            "token_loss_weighting": "rho1",
            "rho1_keep_fraction": 0.65,
            "rho1_min_weight": 0.20,
        },
        "runtime": {
            **base["runtime"],
            "secondary_device_indices": [0],
            "parallel": {"mode": "zero2"},
        },
    }
    sharded_id = train(RunConfig.model_validate(sharded_payload))
    ckpt = tmp_path / "sharded_rho1" / sharded_id / "checkpoints" / "latest.json"
    assert ckpt.is_file()
