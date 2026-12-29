from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from klab.canonical import canonical_digest
from klab.config.loading import load_config
from klab.config.models import RunConfig, TokenizerTrainConfig
from klab.data.tokenizer import train_tokenizer
from klab.engines.base import EngineCapabilityError, EngineOutOfMemory, EngineState
from klab.engines.mlx_policy import validate as validate_mlx
from klab.engines.pytorch import PyTorchEngine
from klab.evaluation.evidence import experiment_evidence
from klab.evaluation.post_train_triage import PROMPTS, read_triage
from klab.training import optimizer as optimizer_module
from klab.training.checkpoints import CheckpointManager
from klab.training.manifest import read_manifest
from klab.training.metrics import ExperimentStore
from klab.training.trainer import train


def equal(left: object, right: object) -> None:
    if isinstance(left, torch.Tensor):
        assert isinstance(right, torch.Tensor)
        assert torch.equal(left, right)
    elif isinstance(left, dict):
        assert isinstance(right, dict)
        assert left.keys() == right.keys()
        for key in left:
            equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        assert isinstance(right, type(left))
        assert len(left) == len(right)
        for first, second in zip(left, right, strict=True):
            equal(first, second)
    else:
        assert left == right


_CACHED_TOKENIZER: tuple[bytes, bytes] | None = None


def config(root: Path) -> RunConfig:
    global _CACHED_TOKENIZER
    tok_dir = root / "tokenizer"
    if _CACHED_TOKENIZER is not None and not tok_dir.exists():
        tok_dir.mkdir(parents=True, exist_ok=True)
        tokenizer = tok_dir / "tokenizer.json"
        tokenizer.write_bytes(_CACHED_TOKENIZER[0])
        (tok_dir / "tokenizer_manifest.json").write_bytes(_CACHED_TOKENIZER[1])
    else:
        tokenizer = train_tokenizer(
            TokenizerTrainConfig.model_validate(
                {
                    "schema_version": 1,
                    "vocab_size": 512,
                    "min_frequency": 1,
                    "max_documents": 200,
                    "output_dir": tok_dir,
                    "dataset": {
                        "source": "synthetic",
                        "cache_dir": root / "cache",
                        "train_max_documents": 200,
                        "validation_max_documents": 40,
                        "train_max_tokens": 32768,
                        "validation_max_tokens": 2048,
                        "synthetic_seed": 7,
                    },
                }
            )
        )
        if _CACHED_TOKENIZER is None:
            _CACHED_TOKENIZER = (
                tokenizer.read_bytes(),
                (tok_dir / "tokenizer_manifest.json").read_bytes(),
            )
    return RunConfig.model_validate(
        {
            "schema_version": 2,
            "name": "test",
            "seed": 7,
            "model": {
                "vocab_size": 512,
                "hidden_dim": 16,
                "num_layers": 1,
                "num_heads": 2,
                "ffn_dim": 32,
                "max_seq_len": 32,
            },
            "tokenizer": {"path": tokenizer},
            "dataset": {
                "source": "synthetic",
                "cache_dir": root / "cache",
                "train_max_documents": 200,
                "validation_max_documents": 40,
                "train_max_tokens": 8192,
                "validation_max_tokens": 2048,
                "synthetic_seed": 7,
            },
            "training": {
                "micro_batch_size": 2,
                "seq_len": 16,
                "max_steps": 12,
                "max_tokens": 384,
                "deterministic": True,
            },
            "optimizer": {
                "name": "adamw",
                "peak": 0.003,
                "floor": 0.0003,
                "warmup_steps": 2,
            },
            "logging": {"root_dir": root / "runs"},
            "runtime": {"backend": "cpu", "precision": "fp32"},
            "checkpoint": {"every_steps": 6},
        }
    )


@pytest.mark.parametrize(
    ("memory", "optimizer_name", "state_offload", "reduced"),
    [
        ("none", "adamw", False, False),
        ("byte", "adamw", False, False),
        ("none", "adafactor", False, False),
        # The interrupted and resumed runs keep their state in host memory and
        # step in many buckets; they must match the resident-state run exactly.
        ("none", "adamw", True, False),
        # bf16 gradients and moments round stochastically from the run seed and
        # update index, so a resumed run rounds exactly as an uninterrupted one.
        ("none", "adamw", False, True),
        ("none", "adamw", True, True),
    ],
)
def test_interrupted_resume_matches_uninterrupted(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    memory: str,
    optimizer_name: str,
    state_offload: bool,
    reduced: bool,
) -> None:
    memory_settings = (
        {
            "memory": "byte",
            "memory_table_size": 64,
            "memory_dim": 8,
            "memory_ngram_size": 5,
        }
        if memory == "byte"
        else {"memory": "none"}
    )
    full = config(tmp_path / "full")
    full = full.model_copy(
        update={"model": full.model.model_copy(update=memory_settings)}
    )
    if optimizer_name == "adafactor":
        payload = full.model_dump(mode="json")
        payload["optimizer"] = {
            "name": "adafactor",
            "peak": full.optimizer.peak,
            "floor": full.optimizer.floor,
            "warmup_steps": full.optimizer.warmup_steps,
            "weight_decay": full.optimizer.weight_decay,
        }
        full = RunConfig.model_validate(payload)
    if reduced:
        full = full.model_copy(
            update={
                "optimizer": full.optimizer.model_copy(update={"state_dtype": "bf16"}),
                "runtime": full.runtime.model_copy(update={"gradient_dtype": "bf16"}),
            }
        )
    train(full, run_id="full")
    split = config(tmp_path / "split")
    split = split.model_copy(
        update={
            "model": split.model.model_copy(update=memory_settings),
            "optimizer": full.optimizer.model_copy(
                update={"state_offload": state_offload}
            ),
            "runtime": full.runtime,
        }
    )
    if state_offload:
        # Smaller than any parameter, so every tensor is streamed alone.
        monkeypatch.setattr(optimizer_module, "STATE_OFFLOAD_BUCKET_BYTES", 1024)
    train(split, run_id="part", stop_after_step=5)
    train(
        split,
        run_id="resumed",
        resume=split.logging.root_dir / "part/checkpoints/latest.json",
    )
    left = CheckpointManager(full.logging.root_dir / "full").load(
        full.logging.root_dir / "full/checkpoints/latest.json"
    )
    right = CheckpointManager(split.logging.root_dir / "resumed").load(
        split.logging.root_dir / "resumed/checkpoints/latest.json"
    )
    assert left.tokens_seen == right.tokens_seen == 384
    assert left.cursor == right.cursor
    equal(left.optimizer, right.optimizer)
    equal(left.model, right.model)
    equal(left.rng, right.rng)
    parent = CheckpointManager(split.logging.root_dir / "part").load(
        split.logging.root_dir / "part/checkpoints/latest.json"
    )
    manifest = read_manifest(split.logging.root_dir / "resumed/manifest.json")
    assert manifest["checkpoint_sha256"] == parent.checkpoint_sha256
    assert right.parent_checkpoint_sha256 == parent.checkpoint_sha256


def test_training_pairs_validation_with_verified_checkpoints(tmp_path: Path) -> None:
    original = config(tmp_path)
    measured = original.model_copy(
        update={
            "evaluation": original.evaluation.model_copy(
                update={"every_steps": 2, "max_batches": 1}
            )
        }
    )
    run_id = train(measured, run_id="measured")
    run = measured.logging.root_dir / run_id
    prepared_manifest = json.loads((run / "data/manifest.json").read_text())
    assert prepared_manifest["supervision"] == {"kind": "all_tokens"}
    assert not (run / "data/train_supervision.npy").exists()
    assert not (run / "data/validation_supervision.npy").exists()
    run_manifest = read_manifest(run / "manifest.json")
    inventory = {item["relative_path"] for item in run_manifest["artifacts"]}
    assert "data/train_supervision.npy" not in inventory
    assert "data/validation_supervision.npy" not in inventory
    report_payload = json.loads(next((run / "evaluations").glob("*.json")).read_text())
    assert "data/validation_supervision.npy" not in report_payload["identities"]
    assert report_payload["valid_targets"] == (
        report_payload["batches"]
        * measured.training.seq_len
        * measured.training.micro_batch_size
    )

    evidence = experiment_evidence(measured.logging.root_dir / run_id)
    observations = evidence["quality_observations"]
    assert evidence["evidence_level"] == "checkpointed_held_out"
    assert evidence["verified_checkpoints"]
    assert isinstance(observations, list)
    report = read_triage(run_id, measured.logging.root_dir)
    assert report is not None
    assert report["format"] == "klab_post_train_triage_v1"
    assert report["core"]["evidence"]["expected_validation_targets"] == (
        measured.training.micro_batch_size * measured.training.seq_len
    )
    assert (
        len(
            list(
                (measured.logging.root_dir / run_id / "post-train-triage").glob(
                    "*.json"
                )
            )
        )
        == 1
    )
    assert [case["id"] for case in report["tier1"]["greedy"]] == [
        name for name, _ in PROMPTS
    ]
    assert len(report["tier1"]["sampled"]) <= 8
    assert all(
        case["settings"]
        == {
            "temperature": 0,
            "top_k": 0,
            "seed": 42042,
            "max_new_tokens": 32,
        }
        and len(case["token_ids"]) <= 32
        for case in report["tier1"]["greedy"]
        if case["status"] == "OBSERVED"
    )
    assert all(
        case["settings"]["seed"] in (11, 29)
        and case["settings"]["top_k"] in (0, 40)
        and case["settings"]["max_new_tokens"] == 24
        and len(case["token_ids"]) <= 24
        for case in report["tier1"]["sampled"]
        if case["status"] == "OBSERVED"
    )
    assert [item["step"] for item in observations] == [0, 2, 4, 6, 8, 10, 12]


def test_post_train_triage_failure_preserves_completed_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from klab.training import trainer

    def unavailable(*args: object, **kwargs: object) -> None:
        raise RuntimeError("diagnostic unavailable")

    monkeypatch.setattr(trainer, "triage_completed_run", unavailable)
    configured = config(tmp_path)
    run_id = train(configured, run_id="triage-failure")
    progress = json.loads(
        (configured.logging.root_dir / run_id / "progress.json").read_text()
    )
    assert progress["status"] == "completed"
    assert read_triage(run_id, configured.logging.root_dir) is None
    assert "POST-TRAIN TRIAGE UNKNOWN" in caplog.text


def test_interrupted_training_does_not_produce_completed_triage(tmp_path: Path) -> None:
    configured = config(tmp_path)
    run_id = train(configured, run_id="interrupted-triage", stop_after_step=2)
    assert read_triage(run_id, configured.logging.root_dir) is None


def test_trainer_saves_only_explicit_checkpoint_boundaries(tmp_path: Path) -> None:
    original = config(tmp_path)
    configuration = original.model_dump(mode="json")
    configuration["evaluation"].update({"every_steps": 12, "max_batches": 1})
    configuration["checkpoint"].update(
        {
            "every_steps": None,
            "every_tokens": None,
            "every_minutes": None,
            "steps": [0, 2, 6, 12],
            "keep_periodic": True,
        }
    )
    measured = RunConfig.model_validate(configuration)
    run_id = train(measured, run_id="explicit-boundaries")

    manifests = sorted(
        (measured.logging.root_dir / run_id / "checkpoints").glob(
            "step_*_gen_*/manifest.json"
        )
    )
    assert [json.loads(path.read_text())["step"] for path in manifests] == [
        0,
        2,
        6,
        12,
    ]

    invalid = original.model_dump(mode="json")
    invalid["checkpoint"].update(
        {
            "every_steps": None,
            "every_tokens": None,
            "every_minutes": None,
            "steps": [0, 4, 2],
        }
    )
    with pytest.raises(ValueError, match="strictly increasing"):
        RunConfig.model_validate(invalid)


def test_assistant_only_evidence_counts_and_binds_supervised_targets(
    tmp_path: Path,
) -> None:
    raw = config(tmp_path).model_dump(mode="json")
    for split in ("train", "validation"):
        path = tmp_path / f"{split}.jsonl"
        records = [
            {
                "format_version": 2,
                "loss_mode": "assistant_only",
                "messages": [
                    {
                        "role": "user",
                        "content": f"{split} {index}: " + "rain falls gently. " * 40,
                    },
                    {"role": "assistant", "content": "the quiet river flows"},
                ],
            }
            for index in range(2)
        ]
        path.write_text("".join(json.dumps(record) + "\n" for record in records))
        raw["dataset"][f"{split}_path"] = str(path)
        raw["dataset"][f"{split}_max_tokens"] = 4096
    raw["dataset"].update(source="local_chat", license="MIT")
    raw["training"].update(max_steps=2, max_tokens=8)
    raw["optimizer"]["warmup_steps"] = 0
    raw["evaluation"].update(every_steps=1, max_batches=20)
    measured = RunConfig.model_validate(raw)
    run_id = train(measured, run_id="assistant-evidence")
    run = measured.logging.root_dir / run_id
    prepared_manifest = json.loads((run / "data/manifest.json").read_text())
    assert prepared_manifest["supervision"]["kind"] == "token-loss-mask-v1"
    inventory = {
        item["relative_path"]
        for item in read_manifest(run / "manifest.json")["artifacts"]
    }
    assert {
        "data/train_supervision.npy",
        "data/validation_supervision.npy",
    } <= inventory
    supervision = np.load(run / "data/validation_supervision.npy")
    seq_len = measured.training.seq_len
    usable = (len(supervision) - 1) // seq_len * seq_len
    counts = supervision[1 : usable + 1].reshape(-1, seq_len).sum(axis=1)
    selected = counts[counts > 0][
        : measured.training.micro_batch_size * measured.evaluation.max_batches
    ]
    assert (counts == 0).any()
    assert 0 < selected.sum() < len(selected) * seq_len

    evidence = experiment_evidence(run)
    assert evidence["evidence_level"] == "checkpointed_held_out"
    for observation in evidence["quality_observations"]:
        assert observation["valid_targets"] == int(selected.sum())
        assert (
            observation["batches"]
            == (len(selected) + measured.training.micro_batch_size - 1)
            // measured.training.micro_batch_size
        )
    triage = read_triage(run_id, measured.logging.root_dir)
    assert triage is not None
    assert triage["core"]["evidence"]["expected_validation_targets"] == int(
        selected.sum()
    )

    report = next((run / "evaluations").glob("*.json"))
    payload = json.loads(report.read_text())
    payload["identities"]["data/validation_supervision.npy"] = "0" * 64
    payload.pop("sha256")
    payload["sha256"] = canonical_digest(payload)
    report.write_text(json.dumps(payload))
    rejected = experiment_evidence(run)
    assert report.name in {item["path"] for item in rejected["rejected_reports"]}
    assert payload["checkpoint"] in rejected["missing_reports"]


@pytest.mark.mps
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS is unavailable")
def test_mps_interrupted_checkpoint_resumes_locally(tmp_path: Path) -> None:
    original = config(tmp_path)
    mps = original.model_copy(
        update={"runtime": original.runtime.model_copy(update={"backend": "auto"})}
    )
    import sys

    from klab.runtime_profile import RuntimeProfile, authorize_profile

    authorization = authorize_profile(
        RuntimeProfile(
            runtime_profile_version=1,
            id="mps-resume-regression",
            python=Path(sys.executable).absolute(),
            engine="pytorch",
            backend="mps",
            device_index=0,
        ),
        mps,
    )
    train(mps, run_id="part", stop_after_step=2, authorization=authorization)
    train(
        mps,
        run_id="resumed",
        resume=mps.logging.root_dir / "part/checkpoints/latest.json",
        authorization=authorization,
    )

    resumed = CheckpointManager(mps.logging.root_dir / "resumed").load(
        mps.logging.root_dir / "resumed/checkpoints/latest.json"
    )
    assert resumed.step == mps.training.max_steps
    assert resumed.backend == "mps"
    manifest = read_manifest(mps.logging.root_dir / "resumed/manifest.json")
    assert manifest["requested_config"]["runtime"]["backend"] == "auto"
    assert manifest["effective_config"]["runtime"]["backend"] == "mps"


def test_mlx_state_offload_is_rejected(tmp_path: Path) -> None:
    payload = config(tmp_path).model_dump(mode="json")
    payload["optimizer"]["state_offload"] = True
    payload["runtime"].update(engine="mlx", backend="metal")

    with pytest.raises(ValueError, match="state_offload requires the PyTorch engine"):
        RunConfig.model_validate(payload)


@pytest.mark.parametrize("reading", ["device", "host"])
def test_spill_guard_stops_run_with_recorded_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reading: str
) -> None:
    from klab import host_capacity, memory
    from klab.engines import pytorch as pytorch_engine

    target = config(tmp_path)
    gib = 1024**3
    if reading == "device":
        # A device of 4 GiB with 3.9 GiB in use, beyond the 0.9 ceiling.
        validate = pytorch_engine.validate_runtime

        def with_device(*args, **kwargs):
            return replace(validate(*args, **kwargs), device_total_bytes=4 * gib)

        monkeypatch.setattr(pytorch_engine, "validate_runtime", with_device)
        monkeypatch.setattr(memory, "allocated_memory_bytes", lambda _: int(3.9 * gib))
    else:
        # Host memory falls by three quarters after the second update.
        ended = []
        end_update = memory.MemoryMonitor.end_update

        def counted_end(self):
            result = end_update(self)
            ended.append(True)
            return result

        measured = host_capacity.measure_memory

        def falling():
            value = measured()
            return (
                value._replace(available=value.available // 4)
                if len(ended) >= 2
                else value
            )

        monkeypatch.setattr(memory.MemoryMonitor, "end_update", counted_end)
        monkeypatch.setattr(host_capacity, "measure_memory", falling)

    with pytest.raises(memory.DeviceMemorySpill, match="device memory spill"):
        train(target, run_id="spill")
    final = _final_observation(target.logging.root_dir, "spill")
    assert final["run_status"] == "failed"
    assert final["reason"].startswith("device memory spill")
    assert final["completed_steps"] == (0 if reading == "device" else 2)


def test_resume_rejects_model_configuration_mismatch(tmp_path: Path) -> None:
    original = config(tmp_path / "original")
    train(original, run_id="part", stop_after_step=5)
    incompatible = original.model_copy(
        update={"model": original.model.model_copy(update={"ffn_dim": 48})}
    )
    with pytest.raises(ValueError, match="configuration differs"):
        train(
            incompatible,
            run_id="rejected",
            resume=original.logging.root_dir / "part/checkpoints/latest.json",
        )


def test_memory_placement_cannot_resume_or_promote_across_sites(
    tmp_path: Path,
) -> None:
    original = config(tmp_path / "source")
    memory_config = original.model.model_copy(
        update={
            "memory": "ngram",
            "memory_table_size": 31,
            "memory_table_sizes": (31,),
            "memory_ngram_size": 3,
            "memory_dim": 8,
            "memory_injection": "final",
        }
    )
    original = original.model_copy(update={"model": memory_config})
    train(original, run_id="final", stop_after_step=1)
    checkpoint = original.logging.root_dir / "final/checkpoints/latest.json"
    embedding = original.model_copy(
        update={
            "model": original.model.model_copy(update={"memory_injection": "embedding"})
        }
    )

    with pytest.raises(ValueError, match="architecture semantics"):
        train(
            embedding,
            run_id="rejected-resume",
            resume=checkpoint,
            allow_runtime_drift=True,
        )
    with pytest.raises(ValueError, match="architecture semantics"):
        train(
            embedding,
            run_id="rejected-promotion",
            promote=checkpoint,
            allow_runtime_drift=True,
            stop_after_step=1,
        )


def test_a_promoted_child_extends_rope_context_from_its_parent(tmp_path: Path) -> None:
    parent = config(tmp_path)
    train(parent, run_id="parent", stop_after_step=2)
    checkpoint = parent.logging.root_dir / "parent/checkpoints/latest.json"

    def child(max_seq_len: int, **attention: object) -> RunConfig:
        settings = parent.model_dump(mode="python")
        settings["model"]["max_seq_len"] = max_seq_len
        settings["training"]["seq_len"] = min(max_seq_len, 32)
        settings["attention"].update(attention)
        return RunConfig.model_validate(settings)

    # The child also swaps the dense attention kernel, as long recomputed rows need.
    extended = child(
        64,
        rope_base=50000.0,
        rope_scaling={"type": "yarn", "original_max_seq_len": 32},
        implementation="sdpa",
    )
    # --promote takes a run directory as well as a checkpoint pointer.
    train(
        extended,
        run_id="extended",
        promote=parent.logging.root_dir / "parent",
        stop_after_step=1,
    )
    manifest = read_manifest(parent.logging.root_dir / "extended/manifest.json")
    (decision,) = [
        item
        for item in manifest["resource_decisions"]
        if item["kind"] == "rope_extension"
    ]
    assert decision["source"] == {
        "max_seq_len": 32,
        "attention": {"rope_base": 10000.0, "rope_scaling": None},
    }
    assert decision["target"] == {
        "max_seq_len": 64,
        "attention": {
            "rope_base": 50000.0,
            "rope_scaling": {"type": "yarn", "original_max_seq_len": 32},
        },
    }
    assert decision["attention_implementation"] == {
        "source": parent.attention.implementation,
        "target": "sdpa",
    }
    assert parent.attention.implementation != "sdpa"
    # A context cannot shrink, and a full-state resume keeps its architecture.
    with pytest.raises(ValueError, match="cannot lower model.max_seq_len"):
        train(child(16, rope_base=50000.0), run_id="shorter", promote=checkpoint)
    with pytest.raises(ValueError, match="architecture semantics"):
        train(extended, run_id="resumed", resume=checkpoint, allow_runtime_drift=True)


def test_a_factored_output_head_trains_and_exports_its_rank_limited_logits(
    tmp_path: Path,
) -> None:
    from klab.evaluation.inference import load_run
    from klab.model.inspection import inspect_model, inspection_report

    base = config(tmp_path)
    settings = base.model_dump(mode="python")
    settings["model"].update(tie_embeddings=False, output_head_rank=4)
    # The chunked loss reads output.weight against the rank-4 hidden state.
    settings["runtime"]["output_head_chunk_tokens"] = 8
    run = RunConfig.model_validate(settings)
    run_id = train(run, run_id="factored-head")
    loaded = load_run(run_id, run.logging.root_dir)
    assert loaded.model.output.weight.shape == (512, 4)
    report = inspection_report(run)
    actual = inspect_model(loaded.model)
    assert report["output_head"] == actual["output_head"] == 4 * 16 + 512 * 4
    assert report["total"] == actual["total"]
    ids = torch.randint(0, 512, (1, 32))
    with torch.no_grad():
        logits = loaded.model(ids.to(loaded.device))[0].cpu()
    # Rank 4 up to float32 rounding.
    assert torch.linalg.matrix_rank(logits.double(), rtol=1e-5) <= 4
    # Export multiplies the factors into the one head matrix Llama expects.
    pytest.importorskip("transformers")
    from transformers import LlamaConfig, LlamaForCausalLM

    from klab.training.weight_export import llama_config, llama_tensors

    hf = LlamaForCausalLM(LlamaConfig(**llama_config(run, ()))).eval()
    hf.load_state_dict(
        llama_tensors(run, {k: v.cpu() for k, v in loaded.model.state_dict().items()}),
        strict=False,
    )
    with torch.no_grad():
        torch.testing.assert_close(hf(ids).logits[0], logits, rtol=1e-4, atol=1e-5)
    settings["model"]["tie_embeddings"] = True
    with pytest.raises(ValueError, match="output_head_rank needs"):
        RunConfig.model_validate(settings)


def test_repeat_token_documents_repeat_one_tokenizer_word(tmp_path: Path) -> None:
    base = config(tmp_path)
    settings = base.model_dump(mode="python")
    settings["dataset"].update(synthetic_task="repeat_token", synthetic_repeat_length=8)
    run = RunConfig.model_validate(settings)
    run_id = train(run, run_id="repeat-token")
    data = run.logging.root_dir / run_id / "data"
    manifest = json.loads((data / "manifest.json").read_text())
    assert manifest["repeat_token_symbols"] >= 2
    tokens = np.load(data / "validation.npy")
    eos = 3  # <eos>
    documents = np.split(tokens, np.flatnonzero(tokens == eos) + 1)[:-1]
    # Each document is one symbol token, eight times, then <eos>.
    assert {len(document) for document in documents} == {9}
    assert all(len(set(document[:-1].tolist())) == 1 for document in documents)
    assert len({int(document[0]) for document in documents}) > 1
    # The symbols come from a tokenizer; the task cannot train one.
    with pytest.raises(ValueError, match="existing tokenizer"):
        train_tokenizer(
            TokenizerTrainConfig.model_validate(
                {
                    "schema_version": 1,
                    "vocab_size": 512,
                    "max_documents": 10,
                    "output_dir": tmp_path / "unused",
                    "dataset": settings["dataset"],
                }
            )
        )


def test_mlx_validation_rejects_enabled_memory() -> None:
    base = load_config(
        Path(__file__).resolve().parents[1] / "configs" / "runtime_smoke_cpu.yaml"
    )
    model = base.model.model_copy(
        update={
            "memory": "ngram",
            "memory_table_size": 31,
            "memory_ngram_size": 3,
            "memory_dim": 8,
            "memory_injection": "final",
        }
    )
    config_value = base.model_copy(
        update={
            "model": model,
            "runtime": base.runtime.model_copy(
                update={"engine": "mlx", "backend": "metal"}
            ),
        }
    )

    with pytest.raises(EngineCapabilityError, match="does not support memory modules"):
        validate_mlx(config_value)


def test_non_multiple_token_budget_commits_exactly_77_targets(tmp_path: Path) -> None:
    original = config(tmp_path)
    bounded = original.model_copy(
        update={"training": original.training.model_copy(update={"max_tokens": 77})}
    )
    run_id = train(bounded, run_id="bounded")
    snapshot = CheckpointManager(bounded.logging.root_dir / run_id).load(
        bounded.logging.root_dir / run_id / "checkpoints/latest.json"
    )
    assert snapshot.tokens_seen == 77
    assert snapshot.cursor == (0, 5)


def test_whole_update_crosses_epoch_without_losing_targets(tmp_path: Path) -> None:
    raw = config(tmp_path).model_dump(mode="json")
    raw["dataset"]["train_max_tokens"] = 256
    raw["training"].update(max_steps=10, max_tokens=320)
    raw["checkpoint"]["steps"] = [0, 10]
    raw["evaluation"].update(every_steps=10, max_batches=1)
    bounded = RunConfig.model_validate(raw)
    train(bounded, run_id="cross-epoch")
    root = bounded.logging.root_dir / "cross-epoch"
    snapshot = CheckpointManager(root).load(root / "checkpoints/latest.json")
    assert (snapshot.step, snapshot.tokens_seen) == (10, 320)
    assert snapshot.cursor[0] == 1
    assert CheckpointManager(root).verify(root / "checkpoints/latest.json").valid


def test_explicit_runtime_transition_preserves_full_resume_state(
    tmp_path: Path,
) -> None:
    original = config(tmp_path)
    train(original, run_id="runtime-parent", stop_after_step=2)
    parent = original.logging.root_dir / "runtime-parent"
    checkpoint = parent / "checkpoints/latest.json"
    before = CheckpointManager(parent).load(checkpoint)
    assert before.step == 2
    assert "estimate_policy" not in original.runtime.memory.model_dump(mode="json")
    target = original.model_copy(
        update={
            "runtime": original.runtime.model_copy(
                update={
                    "memory": original.runtime.memory.model_copy(
                        update={"estimate_policy": "observe"}
                    )
                }
            ),
            "attention": original.attention.model_copy(
                update={"implementation": "sdpa"}
            ),
            "training": original.training.model_copy(
                update={
                    "micro_batch_size": 1,
                    "gradient_accumulation": 2,
                    "deterministic": False,
                }
            ),
            "evaluation": original.evaluation.model_copy(
                update={"batch_size": original.training.micro_batch_size}
            ),
        }
    )
    engine = PyTorchEngine()
    engine.validate(target)
    engine.initialize(target, initial_weights=before.model)
    try:
        engine.restore_training_state(
            EngineState(
                before.optimizer,
                before.rng or {},
                before.scaler,
                before.optimizer_parameter_names or [],
            )
        )
        restored = engine.export_training_state()
        equal(before.optimizer, restored.optimizer)
        equal(before.rng, restored.rng)
        equal(before.scaler, restored.scaler)
        assert before.optimizer_parameter_names == restored.optimizer_parameter_names
        equal(before.model, engine.model.state_dict())
    finally:
        engine.close()
    with pytest.raises(ValueError, match="architecture semantics"):
        train(target, run_id="runtime-refused", resume=checkpoint, stop_after_step=3)
    bad_batch = target.model_copy(
        update={
            "training": target.training.model_copy(update={"gradient_accumulation": 3})
        }
    )
    with pytest.raises(ValueError, match="preserve effective batch"):
        train(
            bad_batch,
            run_id="runtime-bad-batch",
            resume=checkpoint,
            allow_runtime_optimization=True,
            stop_after_step=3,
        )
    bad_validation = target.model_copy(
        update={"evaluation": target.evaluation.model_copy(update={"batch_size": None})}
    )
    with pytest.raises(ValueError, match="preserve ordinary validation batch size"):
        train(
            bad_validation,
            run_id="runtime-bad-validation",
            resume=checkpoint,
            allow_runtime_optimization=True,
            stop_after_step=3,
        )
    bad = target.model_copy(update={"seed": target.seed + 1})
    with pytest.raises(ValueError, match="scientific or unsupported"):
        train(
            bad,
            run_id="runtime-bad",
            resume=checkpoint,
            allow_runtime_optimization=True,
            stop_after_step=3,
        )
    train(
        target,
        run_id="runtime-child",
        resume=checkpoint,
        allow_runtime_optimization=True,
        stop_after_step=3,
    )
    child = original.logging.root_dir / "runtime-child"
    manifest = read_manifest(child / "manifest.json")
    decision = next(
        item
        for item in manifest["resource_decisions"]
        if item.get("kind") == "runtime_optimization_transition"
    )
    assert decision["parent_checkpoint_sha256"] == before.checkpoint_sha256
    assert {item["field"] for item in decision["changes"]} == {
        "attention.implementation",
        "training.deterministic",
        "training.micro_batch_size",
        "training.gradient_accumulation",
        "evaluation.batch_size",
        "runtime.memory.estimate_policy",
    }
    assert next(
        item
        for item in decision["changes"]
        if item["field"] == "runtime.memory.estimate_policy"
    ) == {
        "field": "runtime.memory.estimate_policy",
        "previous": "enforce",
        "requested": "observe",
    }
    resumed = CheckpointManager(child).load(child / "checkpoints/latest.json")
    assert resumed.step == 3
    assert resumed.tokens_seen == before.tokens_seen + 32
    assert resumed.parent_checkpoint_sha256 == before.checkpoint_sha256
    assert resumed.optimizer and resumed.rng is not None
    child_report = next(
        json.loads(path.read_text())
        for path in (child / "evaluations").glob("*.json")
        if json.loads(path.read_text())["step"] == 3
    )
    parent_report = next(
        json.loads(path.read_text())
        for path in (parent / "evaluations").glob("*.json")
        if json.loads(path.read_text())["step"] == 2
    )
    assert child_report["batch_size"] == parent_report["batch_size"] == 2
    assert child_report["valid_targets"] == parent_report["valid_targets"]
    child_evidence = experiment_evidence(child)
    assert any(point["step"] == 3 for point in child_evidence["quality_observations"])
    assert (
        CheckpointManager(parent).load(checkpoint).checkpoint_sha256
        == before.checkpoint_sha256
    )
    with pytest.raises(ValueError, match="only enforce-to-observe"):
        train(
            target.model_copy(update={"runtime": original.runtime}),
            run_id="runtime-policy-reverse-refused",
            resume=child / "checkpoints/latest.json",
            allow_runtime_optimization=True,
            stop_after_step=4,
        )
    train(
        target,
        run_id="runtime-grandchild",
        resume=child / "checkpoints/latest.json",
        stop_after_step=4,
    )
    grandchild = original.logging.root_dir / "runtime-grandchild"
    loaded = CheckpointManager(grandchild).load(grandchild / "checkpoints/latest.json")
    assert loaded.step == 4 and loaded.tokens_seen == before.tokens_seen + 64


@pytest.mark.parametrize(
    ("policy", "allocation_failure"),
    [("enforce", False), ("observe", False), ("observe", True)],
)
def test_estimate_observation_keeps_warning_and_allocation_failures(
    tmp_path, monkeypatch, caplog, policy, allocation_failure
):
    raw = config(tmp_path).model_dump(mode="json")
    raw["runtime"]["memory"].update(estimate_policy=policy, budget_bytes=1)
    target = RunConfig.model_validate(raw)
    root = target.logging.root_dir / "estimate-policy"
    if policy == "enforce":
        with pytest.raises(MemoryError, match="estimated training memory"):
            train(target, run_id="estimate-policy", stop_after_step=1)
        assert not root.exists()
        return
    if allocation_failure:

        def failed_update(*_args, **_kwargs):
            raise EngineOutOfMemory("injected allocation failure")

        monkeypatch.setattr(PyTorchEngine, "train_update", failed_update)
        with pytest.raises(EngineOutOfMemory, match="injected allocation failure"):
            train(target, run_id="estimate-policy", stop_after_step=1)
        snapshot = CheckpointManager(root).load(root / "checkpoints/latest.json")
        assert snapshot.step == snapshot.tokens_seen == 0
        progress = json.loads((root / "progress.json").read_text())
        assert progress["status"] == "failed" and progress["step"] == 0
    else:
        train(target, run_id="estimate-policy", stop_after_step=1)
        snapshot = CheckpointManager(root).load(root / "checkpoints/latest.json")
        assert snapshot.step == 1 and snapshot.tokens_seen == 32
        observation = ExperimentStore.get_all_calibrations(target.logging.root_dir)[0]
        estimate = observation["observation"]["estimate"]
        assert estimate["result"] == "LIKELY_TO_EXCEED"
        assert estimate["peak_bytes"] > estimate["capacity_ceiling_bytes"] == 1
    assert (
        "estimate_policy=observe continues with the unchanged configuration"
        in caplog.text
    )


@pytest.mark.slow
@pytest.mark.parametrize("recompute", [False, True])
def test_compiled_block_checkpoint_round_trip(tmp_path: Path, recompute: bool) -> None:
    original = config(tmp_path)
    memory = original.runtime.memory
    compiled = original.model_copy(
        update={
            "runtime": original.runtime.model_copy(
                update={
                    "compile_transformer_blocks": True,
                    "memory": memory.model_copy(
                        update={
                            "activation_checkpointing": memory.activation_checkpointing.model_copy(
                                update={"enabled": recompute}
                            )
                        }
                    ),
                }
            )
        }
    )
    train(compiled, run_id="compiled-parent", stop_after_step=1)
    parent = compiled.logging.root_dir / "compiled-parent"
    first = CheckpointManager(parent).load(parent / "checkpoints/latest.json")
    assert first.step == 1 and first.optimizer and first.rng is not None
    train(
        compiled,
        run_id="compiled-child",
        resume=parent / "checkpoints/latest.json",
        stop_after_step=2,
    )
    child = compiled.logging.root_dir / "compiled-child"
    second = CheckpointManager(child).load(child / "checkpoints/latest.json")
    assert second.step == 2 and second.tokens_seen == first.tokens_seen + 32
    assert second.parent_checkpoint_sha256 == first.checkpoint_sha256
    assert second.optimizer and second.rng is not None
    assert (
        read_manifest(child / "manifest.json")["effective_config"]["runtime"][
            "compile_transformer_blocks"
        ]
        is True
    )


def test_allow_runtime_drift_does_not_allow_dataset_change(tmp_path: Path) -> None:
    original = config(tmp_path / "original")
    train(original, run_id="part", stop_after_step=5)
    changed = original.model_copy(
        update={"dataset": original.dataset.model_copy(update={"synthetic_seed": 99})}
    )
    with pytest.raises(ValueError, match="configuration differs"):
        train(
            changed,
            run_id="rejected",
            resume=original.logging.root_dir / "part/checkpoints/latest.json",
            allow_runtime_drift=True,
        )


def test_promotion_prepares_destination_dataset(tmp_path: Path) -> None:
    source = config(tmp_path / "source")
    train(source, run_id="source", stop_after_step=2)
    destination = config(tmp_path / "destination").model_copy(
        update={"dataset": source.dataset.model_copy(update={"synthetic_seed": 91})}
    )
    train(
        destination,
        run_id="promoted",
        promote=source.logging.root_dir / "source/checkpoints/latest.json",
        stop_after_step=1,
    )
    source_manifest = (
        source.logging.root_dir / "source/data/manifest.json"
    ).read_text()
    destination_manifest = (
        destination.logging.root_dir / "promoted/data/manifest.json"
    ).read_text()
    assert source_manifest != destination_manifest


def test_tampered_validation_report_is_not_held_out_evidence(tmp_path: Path) -> None:
    original = config(tmp_path)
    run_id = train(original, run_id="measured")
    report = next((original.logging.root_dir / run_id / "evaluations").glob("*.json"))
    payload = json.loads(report.read_text())
    payload["loss"] = 999
    report.write_text(json.dumps(payload))
    evidence = experiment_evidence(original.logging.root_dir / run_id)
    assert evidence["evidence_level"] != "checkpointed_held_out"
    assert report.name in {item["path"] for item in evidence["rejected_reports"]}
    assert payload["checkpoint"] in evidence["missing_reports"]
    assert all(
        item["checkpoint"] != payload["checkpoint"]
        for item in evidence["quality_observations"]
    )


def test_source_drift_requires_explicit_best_effort_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = config(tmp_path)
    train(original, run_id="part", stop_after_step=1)
    parent = original.logging.root_dir / "part"
    previous_source = read_manifest(parent / "manifest.json")["source_identity"]
    changed_source = {**previous_source, "sha256": "0" * 64}
    monkeypatch.setattr("klab.training.trainer.source_identity", lambda: changed_source)
    with pytest.raises(ValueError, match="allow-runtime-drift"):
        train(original, run_id="rejected", resume=parent / "checkpoints/latest.json")
    assert not (original.logging.root_dir / "rejected").exists()
    train(
        original,
        run_id="allowed",
        resume=parent / "checkpoints/latest.json",
        allow_runtime_drift=True,
        stop_after_step=2,
    )
    manifest = read_manifest(original.logging.root_dir / "allowed/manifest.json")
    decision = next(
        item
        for item in manifest["resource_decisions"]
        if item["kind"] == "runtime_drift"
    )
    assert decision["resume_level"] == "best_effort"
    assert decision["changes"][0]["requested"] == previous_source["sha256"]
    assert decision["changes"][0]["effective"] == changed_source["sha256"]


@pytest.mark.parametrize(
    ("explicit_parent_decay", "retained_child"), [(False, False), (True, True)]
)
def test_budget_extension_preserves_full_state_and_parent(
    tmp_path: Path, explicit_parent_decay: bool, retained_child: bool
) -> None:
    raw = config(tmp_path).model_dump(mode="json")
    raw["training"].update(max_steps=4, max_tokens=128)
    raw["checkpoint"]["steps"] = [0, 4]
    raw["evaluation"].update(every_steps=4, max_batches=1)
    if explicit_parent_decay:
        raw["optimizer"]["decay_steps"] = 4
    parent_config = RunConfig.model_validate(raw)
    train(parent_config, run_id="parent")
    parent_run = parent_config.logging.root_dir / "parent"
    generation = next((parent_run / "checkpoints").glob("step_00000004_gen_*"))
    before = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in generation.iterdir()
    }
    parent = CheckpointManager(parent_run).load(generation)
    raw["name"] = "budget-extension"
    raw["training"].update(max_steps=8, max_tokens=256)
    raw["optimizer"]["decay_steps"] = 4
    raw["checkpoint"]["steps"] = [0, 4, 8]
    if retained_child:
        raw["checkpoint"].update(
            keep_periodic=False,
            retention={
                "milestones": [],
                "terminal_step": 8,
                "terminal_targets": 256,
                "max_generations": 4,
                "max_generation_bytes": 10485760,
                "max_retained_bytes": 41943040,
                "max_peak_bytes": 52428800,
                "reserve_free_bytes": 0,
            },
        )
    if explicit_parent_decay:
        relocated = tmp_path / "relocated-tokenizer.json"
        relocated.write_bytes(parent_config.tokenizer.path.read_bytes())
        raw["tokenizer"]["path"] = str(relocated)
    extended = RunConfig.model_validate(raw)
    with pytest.raises(ValueError, match="configuration differs"):
        train(extended, run_id="strict-rejected", resume=generation)
    assert not (extended.logging.root_dir / "strict-rejected").exists()
    with pytest.raises(ValueError, match="generation directory"):
        train(
            extended,
            run_id="pointer-rejected",
            extend_budget=parent_run / "checkpoints/latest.json",
        )
    assert not (extended.logging.root_dir / "pointer-rejected").exists()
    train(extended, run_id="extended", extend_budget=generation, stop_after_step=5)
    child_run = extended.logging.root_dir / "extended"
    child = CheckpointManager(child_run).load(child_run / "checkpoints/latest.json")
    assert (child.step, child.tokens_seen, child.schedule["kind"]) == (
        5,
        160,
        "warmup_cosine_floor_v1",
    )
    assert child.cursor == (0, 10)
    assert child.parent_checkpoint_sha256 == parent.checkpoint_sha256
    if retained_child:
        assert child.config["checkpoint"]["retention"] == raw["checkpoint"]["retention"]
    assert {int(state["step"]) for state in child.optimizer["state"].values()} == {5}
    assert (
        CheckpointManager(child_run).verify(child_run / "checkpoints/latest.json").valid
    )
    assert {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in generation.iterdir()
    } == before
    decision = next(
        item
        for item in read_manifest(child_run / "manifest.json")["resource_decisions"]
        if item["kind"] == "budget_extension"
    )
    assert (
        decision["old_max_tokens"],
        decision["new_max_tokens"],
        decision["decay_steps"],
    ) == (128, 256, 4)
    train(extended, run_id="resumed", resume=child_run / "checkpoints/latest.json")
    finished = CheckpointManager(extended.logging.root_dir / "resumed").load(
        extended.logging.root_dir / "resumed/checkpoints/latest.json"
    )
    assert (finished.step, finished.tokens_seen) == (8, 256)
    if retained_child:
        assert (
            finished.config["checkpoint"]["retention"] == raw["checkpoint"]["retention"]
        )
    assert {int(state["step"]) for state in finished.optimizer["state"].values()} == {8}
    if explicit_parent_decay:
        from klab.training.continuation import _extension_settings

        # Equal tampered files must not authorize a new tokenizer identity.
        (parent_run / "tokenizer.json").write_bytes(b"tampered tokenizer")
        extended.tokenizer.path.write_bytes(b"tampered tokenizer")
        with pytest.raises(ValueError, match="bound run artifact inventory"):
            _extension_settings(
                parent_config, extended, parent_tokenizer=parent_run / "tokenizer.json"
            )


def test_budget_extension_rejects_other_changes_before_child(tmp_path: Path) -> None:
    raw = config(tmp_path).model_dump(mode="json")
    raw["training"].update(max_steps=4, max_tokens=128)
    raw["checkpoint"]["steps"] = [0, 4]
    raw["evaluation"].update(every_steps=4, max_batches=1)
    original = RunConfig.model_validate(raw)
    train(original, run_id="parent")
    checkpoints = original.logging.root_dir / "parent/checkpoints"
    terminal = next(checkpoints.glob("step_00000004_gen_*"))
    nonterminal = next(checkpoints.glob("step_00000000_gen_*"))
    raw["training"].update(max_steps=8, max_tokens=256)
    raw["optimizer"]["decay_steps"] = 4
    raw["checkpoint"]["steps"] = [0, 4, 8]
    valid = RunConfig.model_validate(raw)
    invalid = [
        (nonterminal, valid),
        (
            terminal,
            valid.model_copy(
                update={
                    "dataset": valid.dataset.model_copy(update={"synthetic_seed": 99})
                }
            ),
        ),
        (
            terminal,
            valid.model_copy(
                update={
                    "training": valid.training.model_copy(update={"max_tokens": 128})
                }
            ),
        ),
        (
            terminal,
            valid.model_copy(
                update={
                    "training": valid.training.model_copy(
                        update={"micro_batch_size": 1}
                    )
                }
            ),
        ),
        (
            terminal,
            valid.model_copy(
                update={"optimizer": valid.optimizer.model_copy(update={"peak": 0.004})}
            ),
        ),
        (
            terminal,
            valid.model_copy(
                update={"runtime": valid.runtime.model_copy(update={"backend": "rocm"})}
            ),
        ),
    ]
    for index, (generation, changed) in enumerate(invalid):
        run_id = f"rejected-{index}"
        with pytest.raises(ValueError):
            train(changed, run_id=run_id, extend_budget=generation)
        assert not (valid.logging.root_dir / run_id).exists()


def test_preexisting_cancel_marker_stops_before_runtime(tmp_path, monkeypatch):
    from klab.training import trainer

    original = config(tmp_path)
    cancel = tmp_path / "cancel"
    cancel.write_text("retain cancellation")

    def forbidden(*args, **kwargs):
        pytest.fail("preexisting cancellation reached runtime, data or model work")

    monkeypatch.setattr(trainer.PyTorchEngine, "validate", forbidden)
    monkeypatch.setattr(trainer, "prepare_data", forbidden)
    monkeypatch.setattr(trainer.PyTorchEngine, "initialize", forbidden)
    with pytest.raises(InterruptedError, match="before run creation"):
        trainer.train(original, run_id="cancelled", cancel_path=cancel)
    assert not (original.logging.root_dir / "cancelled").exists()
    assert cancel.read_text() == "retain cancellation"


def test_late_cancellation_checkpoints_the_last_committed_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from klab.training import trainer

    original = config(tmp_path)
    cancel = tmp_path / "late-cancel"
    checkpoint_due = trainer._checkpoint_due

    def cancel_after_update_check(config, step, *args):
        due = checkpoint_due(config, step, *args)
        if step == 1:
            cancel.touch()
        return due

    with monkeypatch.context() as patch:
        patch.setattr(trainer, "_checkpoint_due", cancel_after_update_check)
        train(original, run_id="cancelled", cancel_path=cancel)
    train(original, run_id="reference", stop_after_step=1)
    observed = CheckpointManager(original.logging.root_dir / "cancelled").load(
        original.logging.root_dir / "cancelled/checkpoints/latest.json"
    )
    expected = CheckpointManager(original.logging.root_dir / "reference").load(
        original.logging.root_dir / "reference/checkpoints/latest.json"
    )
    assert (observed.step, observed.tokens_seen) == (1, 32)
    equal(observed.model, expected.model)
    equal(observed.optimizer, expected.optimizer)
    equal(observed.rng, expected.rng)


def test_completed_training_calibrates_and_reuses_runtime_forecast(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    from klab.training import trainer

    validate_runtime = trainer.PyTorchEngine.validate

    def identified_runtime(engine, config: RunConfig, *, authorization=None):
        return replace(
            validate_runtime(engine, config, authorization=authorization),
            device_name="Fixture CPU",
            physical_device_id="fixture:cpu",
        )

    monkeypatch.setattr(trainer.PyTorchEngine, "validate", identified_runtime)
    original = config(tmp_path)
    short_training = original.training.model_copy(
        update={"max_steps": 3, "max_tokens": 96}
    )
    short = original.model_copy(update={"training": short_training})

    train(short, run_id="calibration")
    train(short, run_id="forecast")
    captured = capsys.readouterr()
    progress_records = []
    for line in captured.err.splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (
            isinstance(record, dict)
            and record.get("run_id") == "forecast"
            and record.get("phase") == "training"
        ):
            progress_records.append(record)
    assert progress_records[0]["event"] == "started"
    assert progress_records[-1]["event"] == "finished"
    assert progress_records[-1]["completed_work"] == 96
    assert progress_records[-1]["total_work"] == 96

    store = ExperimentStore(short.logging.root_dir)
    calibrations = ExperimentStore.get_all_calibrations(short.logging.root_dir)
    runtime_calibration = next(
        row["observation"]
        for row in calibrations
        if row["run_id"] == "calibration"
        and isinstance(row["observation"], dict)
        and row["observation"].get("kind") == "runtime_optimizer_throughput_v1"
    )
    assert isinstance(runtime_calibration, dict)
    assert runtime_calibration["first_update_discarded"] is True
    assert runtime_calibration["calibration_update_count"] == 2

    progress = next(
        record["payload"]
        for record in store.get_runtime_progress_records(
            short.logging.root_dir, "forecast"
        )
        if record["kind"] == "runtime_progress"
    )
    assert isinstance(progress, dict)
    derived = progress["derived"]
    assert isinstance(derived, dict)
    forecast = derived["planning"]
    assert isinstance(forecast, dict)
    assert forecast["availability"] == "available"
    assert "calibration" in forecast["contributing_run_ids"]
    live = derived["live"]
    assert isinstance(live, dict)
    optimizer_eta = live["optimizer_only_eta"]
    assert isinstance(optimizer_eta, dict)
    assert optimizer_eta["status"] == "complete"
    assert optimizer_eta["low_seconds"] == optimizer_eta["high_seconds"] == 0.0

    final = next(
        record["payload"]
        for record in store.get_runtime_progress_records(
            short.logging.root_dir, "forecast"
        )
        if record["kind"] == "runtime_final_observation"
    )
    assert isinstance(final, dict)
    phases = final["phases"]
    assert isinstance(phases, dict)
    assert phases["generation"]["availability"] == "not_observed"
    assert phases["evaluation"]["availability"] == "not_observed"
    assert phases["batch_assembly"]["availability"] == "observed"
    assert phases["batch_assembly"]["observation_count"] == final["completed_steps"]


@pytest.mark.parametrize("layout", ["story", "contiguous"])
def test_matched_story_resume_and_config_identity(tmp_path: Path, layout: str) -> None:
    from klab.config.models import MatchedStoryConfig
    from klab.data.packing import prepare_data
    from klab.data.story_packing import MatchedStoryDataset
    from klab.data.tokenizer import load_tokenizer

    base = config(tmp_path)
    tokenizer = load_tokenizer(base.tokenizer.path)
    prepared = prepare_data(base, tokenizer)
    plan = MatchedStoryDataset(
        prepared.train,
        16,
        tokenizer.token_to_id("<eos>"),
        layout=layout,
        targets_per_update=128,
    )
    measured = base.model_copy(
        update={
            "training": base.training.model_copy(
                update={
                    "matched_stories": MatchedStoryConfig(
                        layout=layout, targets_per_update=128
                    ),
                    "max_steps": plan.horizon(1025),
                    "max_tokens": 1025,
                }
            ),
            "optimizer": base.optimizer.model_copy(update={"warmup_steps": 0}),
        }
    )
    train(measured, run_id="full")
    train(measured, run_id="part", stop_after_step=1)
    source = measured.logging.root_dir / "part/checkpoints/latest.json"
    changed = measured.model_copy(
        update={
            "training": measured.training.model_copy(
                update={
                    "matched_stories": MatchedStoryConfig(
                        layout="contiguous" if layout == "story" else "story",
                        targets_per_update=128,
                    ),
                }
            )
        }
    )
    with pytest.raises(ValueError, match="settings|config"):
        train(changed, run_id="incompatible", resume=source)
    train(measured, run_id="resumed", resume=source)
    snapshots = [
        CheckpointManager(measured.logging.root_dir / name).load(
            measured.logging.root_dir / name / "checkpoints/latest.json"
        )
        for name in ("full", "resumed")
    ]
    left, right = snapshots
    assert left.tokens_seen == right.tokens_seen == 1025
    assert left.cursor == right.cursor
    assert left.step == right.step == plan.horizon(1025)
    equal(left.model, right.model)
    equal(left.optimizer, right.optimizer)
    equal(left.rng, right.rng)


def test_require_prepared_refuses_to_tokenize_then_reuses_published_cache(
    tmp_path: Path,
) -> None:
    from klab.data.packing import PreparedDataMissing, prepare_data
    from klab.data.tokenizer import load_tokenizer

    base = config(tmp_path)
    short = base.model_copy(
        update={
            "training": base.training.model_copy(
                update={"max_steps": 3, "max_tokens": 96}
            )
        }
    )
    with pytest.raises(PreparedDataMissing, match="klab data prepare"):
        train(short, run_id="unprepared", require_prepared=True)
    assert not short.dataset.cache_dir.exists() or not any(
        short.dataset.cache_dir.rglob("*.npy")
    )

    prepare_data(short, load_tokenizer(short.tokenizer.path))
    assert train(short, run_id="prepared", require_prepared=True) == "prepared"


def _checkpoint_steps(run: Path) -> list[int]:
    return [
        json.loads(path.read_text())["step"]
        for path in sorted((run / "checkpoints").glob("step_*_gen_*/manifest.json"))
    ]


def _final_observation(root: Path, run_id: str) -> dict:
    return next(
        record["payload"]
        for record in ExperimentStore(root).get_runtime_progress_records(root, run_id)
        if record["kind"] == "runtime_final_observation"
    )


def test_background_checkpoint_is_written_while_training_continues(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A checkpoint written off the training thread holds the state at its step."""
    import threading

    updates = 0
    two_more_updates = threading.Event()
    waited: list[bool] = []
    original_update = PyTorchEngine.train_update
    original_save = CheckpointManager.save

    def counted_update(self, *args, **kwargs):
        nonlocal updates
        result = original_update(self, *args, **kwargs)
        updates += 1
        if updates >= 2:
            two_more_updates.set()
        return result

    def held_save(self, snapshot, validation_loss=None):
        writer = threading.current_thread().name.startswith("klab-checkpoint")
        if writer and not waited:
            # The step-0 write stays open until training has moved on.
            waited.append(two_more_updates.wait(timeout=60))
        return original_save(self, snapshot, validation_loss)

    background = config(tmp_path / "background")
    monkeypatch.setattr(PyTorchEngine, "train_update", counted_update)
    monkeypatch.setattr(CheckpointManager, "save", held_save)
    train(background, run_id="run")
    monkeypatch.undo()
    assert waited == [True]

    inline = config(tmp_path / "inline")
    inline = inline.model_copy(
        update={
            "checkpoint": inline.checkpoint.model_copy(update={"background": False})
        }
    )
    train(inline, run_id="run")

    runs = [item.logging.root_dir / "run" for item in (background, inline)]
    assert _checkpoint_steps(runs[0]) == _checkpoint_steps(runs[1])
    generations = [sorted((run / "checkpoints").glob("step_*_gen_*")) for run in runs]
    for left_path, right_path in zip(*generations, strict=True):
        left_manager, right_manager = (CheckpointManager(run) for run in runs)
        assert left_manager.verify(left_path).valid
        left, right = left_manager.load(left_path), right_manager.load(right_path)
        assert left.step == right.step
        equal(left.model, right.model)
        equal(left.optimizer, right.optimizer)
        equal(left.rng, right.rng)
    phases = [
        _final_observation(item.logging.root_dir, "run")["phases"]
        for item in (background, inline)
    ]
    assert phases[0]["checkpoint_background"]["observation_count"] > 0
    assert phases[1]["checkpoint_background"]["availability"] == "unavailable"


def test_failed_background_checkpoint_fails_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    original_save = CheckpointManager.save

    def failing_save(self, snapshot, validation_loss=None):
        if threading.current_thread().name.startswith("klab-checkpoint"):
            raise OSError("disk full")
        return original_save(self, snapshot, validation_loss)

    monkeypatch.setattr(CheckpointManager, "save", failing_save)
    run_config = config(tmp_path)
    with pytest.raises(OSError, match="disk full"):
        train(run_config, run_id="run")
    progress = json.loads(
        (run_config.logging.root_dir / "run/progress.json").read_text()
    )
    assert progress["status"] == "failed"
    assert not list(
        (run_config.logging.root_dir / "run/checkpoints").glob("step_*_gen_*")
    )


def test_token_cadences_and_optional_best_saves_bound_dead_time(
    tmp_path: Path,
) -> None:
    payload = config(tmp_path).model_dump(mode="json")
    # 32 targets per update: validate every third update, by tokens.
    payload["evaluation"].update(
        {"every_steps": None, "every_tokens": 96, "max_batches": 1}
    )
    payload["checkpoint"].update(
        {"every_steps": None, "every_tokens": 192, "save_on_new_best": False}
    )
    payload["logging"]["every_steps"] = 5
    measured = RunConfig.model_validate(payload)
    train(measured, run_id="run")
    root = measured.logging.root_dir
    run = root / "run"

    # Improving validation alone no longer writes a checkpoint.
    assert _checkpoint_steps(run) == [0, 6, 12]
    import sqlite3

    with sqlite3.connect(root / "experiments.sqlite3") as database:
        validated = sorted(
            row[0]
            for row in database.execute(
                "SELECT DISTINCT step FROM metrics "
                "WHERE run_id = 'run' AND name = 'validation/loss'"
            )
        )
        logged = sorted(
            row[0]
            for row in database.execute(
                "SELECT DISTINCT step FROM metrics "
                "WHERE run_id = 'run' AND name = 'performance/step_seconds'"
            )
        )
    assert validated == [0, 3, 6, 9, 12]
    # Update metrics follow logging.every_steps, plus the first and last update.
    assert logged == [1, 5, 10, 12]
    progress = json.loads((run / "progress.json").read_text())
    assert (progress["status"], progress["step"]) == ("completed", 12)

    with pytest.raises(ValueError, match="evaluation cadence"):
        RunConfig.model_validate(
            {**payload, "evaluation": {"every_steps": None, "max_batches": 1}}
        )


def test_background_checkpoint_without_host_memory_is_written_inline_and_recorded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sqlite3
    import threading
    from types import SimpleNamespace

    from klab.training import trainer

    monkeypatch.setattr(
        trainer.psutil, "virtual_memory", lambda: SimpleNamespace(available=0)
    )
    writers: set[str] = set()
    original_save = CheckpointManager.save

    def observed_save(self, snapshot, validation_loss=None):
        writers.add(threading.current_thread().name)
        return original_save(self, snapshot, validation_loss)

    monkeypatch.setattr(CheckpointManager, "save", observed_save)
    run_config = config(tmp_path)
    train(run_config, run_id="run")
    root = run_config.logging.root_dir
    assert not any(name.startswith("klab-checkpoint") for name in writers)
    assert _checkpoint_steps(root / "run")[-1] == 12
    with sqlite3.connect(root / "experiments.sqlite3") as database:
        skipped = database.execute(
            "SELECT count(*) FROM events WHERE run_id = 'run' "
            "AND kind = 'checkpoint_background_skipped'"
        ).fetchone()[0]
    assert skipped > 0


def test_pretraining_needs_a_preflight_or_a_recorded_waiver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configured = config(tmp_path)
    monkeypatch.setattr(
        "klab.training.trainer.requires_preflight", lambda *a, **k: True
    )
    with pytest.raises(ValueError, match="needs a preflight"):
        train(configured, run_id="ungated")
    assert not (configured.logging.root_dir / "ungated").exists()
    run_id = train(configured, run_id="waived", preflight="waive:owner accepts")
    manifest = read_manifest(configured.logging.root_dir / run_id / "manifest.json")
    assert manifest["preflight"] == {"waived": "owner accepts"}


def test_named_engram_streams_train_and_reach_dashboard(tmp_path: Path) -> None:
    pytest.importorskip("streamlit")
    from klab.dashboard.engram_view import _series, stream_rows, tables
    from klab.dashboard.queries import snapshot
    from klab.training.metric_registry import metric_spec

    baseline = config(tmp_path)
    model = type(baseline.model).model_validate(
        {
            **baseline.model.model_dump(),
            "memory": "ngram",
            "memory_ngram_size": 3,
            "memory_ngram_orders": [2, 3],
            "memory_table_size": 37,
            "memory_table_sizes": [37, 53],
            "memory_dim": 4,
        }
    )
    experiment = baseline.model_copy(
        update={
            "model": model,
            "training": baseline.training.model_copy(
                update={"max_steps": 2, "max_tokens": 64}
            ),
            "optimizer": baseline.optimizer.model_copy(update={"warmup_steps": 1}),
        }
    )
    opt_in = experiment.model_copy(
        update={
            "logging": experiment.logging.model_copy(
                update={"engram_stream_diagnostics": True}
            )
        }
    )
    assert "engram_stream_diagnostics" not in experiment.logging.model_dump()
    results = [
        train(experiment, run_id="legacy"),
        train(opt_in, run_id="per-stream"),
    ]
    view = snapshot(experiment.logging.root_dir, tuple(results))
    by_id = {r.run_id: r for r in view.runs}
    old, new = [_series(view, run_id) for run_id in results]
    assert old and old.keys() < new.keys()
    assert not any("/stream/" in key for key in old)
    assert {key: new[key] for key in old} == old
    assert not stream_rows(old, tables(by_id["legacy"].config))
    result = stream_rows(new, tables(by_id["per-stream"].config))
    assert [row["Stream"] for row in result] == ["2-gram · head 0", "3-gram · head 0"]
    assert len({row["Utilization"] for row in result}) == 2
    assert all(row["Retrieved row norm (L2)"] != "Unavailable" for row in result)
    assert not any("/stream/" in key and "gate" in key for key in new)
    assert metric_spec("engram/stream/order_2/head_0/retrieved_value_norm").unit == "L2"


@pytest.mark.parametrize("storage", ["direct", "master"])
def test_native_int8_update_resume_and_weights_only_eval(
    tmp_path: Path, storage: str
) -> None:
    from klab.evaluation.inference import load_run
    from klab.training.int8_state import Int8Layout, is_projection

    def experiment(root: Path) -> RunConfig:
        payload = config(root).model_dump(mode="json")
        payload["model"]["ffn_dim"] = 18  # 2-column final group on group size 8
        payload["runtime"].update(
            precision="bf16", int8_training={"storage": storage, "group_size": 8}
        )
        payload["training"].update(max_steps=4, max_tokens=128)
        payload["checkpoint"].update(every_steps=2, background=False)
        payload["evaluation"].update(every_steps=2, max_batches=1)
        return RunConfig.model_validate(payload)

    uninterrupted, interrupted = (
        experiment(tmp_path / "full"),
        experiment(tmp_path / "split"),
    )
    train(uninterrupted, run_id="full")
    train(interrupted, run_id="stopped", stop_after_step=2)
    parent = interrupted.logging.root_dir / "stopped/checkpoints/latest.json"
    train(interrupted, run_id="resumed", resume=parent)
    directory = uninterrupted.logging.root_dir / "full"
    full_path = directory / "checkpoints/latest.json"
    resumed_dir = interrupted.logging.root_dir / "resumed"
    resumed_path = resumed_dir / "checkpoints/latest.json"
    manager = CheckpointManager(directory)
    end = manager.load(full_path)
    resumed = CheckpointManager(resumed_dir).load(resumed_path)
    assert end.step == resumed.step == 4
    assert end.tokens_seen == resumed.tokens_seen == 128
    assert end.cursor == resumed.cursor
    equal(end.model, resumed.model)
    equal(end.optimizer, resumed.optimizer)
    equal(end.rng, resumed.rng)

    layout = Int8Layout(storage, 8)
    packed = layout.packed(end.model)
    assert len(packed) == 7
    assert packed["blocks.0.ffn.down.weight"][1].scales.shape == (16, 3, 1)
    assert all(
        value.dtype == (torch.int8 if storage == "direct" else torch.float32)
        for name, value in end.model.items()
        if is_projection(name)
    )
    with torch.no_grad():
        loaded = load_run("full", uninterrupted.logging.root_dir, backend="cpu")
        promoted = manager.load(full_path, mode="promote").model
        equal(promoted, loaded.model.state_dict())
        result = loaded.evaluate()
        assert result["loss"] == pytest.approx(end.validation_loss, abs=1e-6)
        assert loaded.identity["training_int8_weight_grid"] == layout.record()

    from klab.evaluation.quantization import quantize_run, quantize_weight

    root = uninterrupted.logging.root_dir
    output = tmp_path / "regrouped"
    report = quantize_run("full", root, output, bits=8, group_size=8)
    assert report["source"]["projection_storage_dtype"] == "int8"
    assert report["source"]["quantizer_source_dtype"] == "float32"
    assert report["heldout"]["settings"]["scoring_precision"] == "bf16"
    exported = load_run("full", root, backend="cpu", quantized=output)
    for name in report["modules"]:
        weight = loaded.model.get_submodule(name).weight
        expected = quantize_weight(weight, report["scheme"], source_dtype=torch.float32)
        layer = exported.model.get_submodule(name)
        assert torch.equal(layer.scale, expected["scale"])
        assert torch.equal(layer.qweight, expected["qweight"])


@pytest.mark.parametrize(
    ("section", "change"),
    [
        ("runtime", {"gradient_dtype": "bf16"}),
        ("runtime", {"compile_transformer_blocks": True}),
        ("runtime", {"secondary_device_indices": [1]}),
        ("optimizer", {"state_dtype": "bf16"}),
        ("checkpoint", {"background": True}),
    ],
)
def test_native_int8_fail_closed(
    tmp_path: Path, section: str, change: dict[str, object]
) -> None:
    payload = config(tmp_path).model_dump(mode="json")
    payload["runtime"].update(precision="bf16", int8_training={"storage": "direct"})
    payload["checkpoint"]["background"] = False
    payload[section].update(change)
    with pytest.raises(ValueError, match="runtime.int8_training requires"):
        RunConfig.model_validate(payload)
