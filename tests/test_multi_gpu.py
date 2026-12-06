from __future__ import annotations

import copy
import errno
import json
import logging
import os
import random
import socket
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from pydantic import ValidationError

from klab.config.models import (
    ActivationCheckpointingConfig,
    ActivationOffloadConfig,
    AdamWConfig,
    DatasetConfig,
    LoggingConfig,
    MemoryConfig,
    ModelConfig,
    ParallelConfig,
    RunConfig,
    RuntimeConfig,
    TokenizerConfig,
    TrainingConfig,
)
from klab.engines.base import Microbatch
from klab.engines.pytorch import PyTorchEngine
from klab.training.continuation import runtime_optimization_transition
from klab.workers.execution import _acquire_config_lease
from klab.workers.leases import (
    MultiDeviceLease,
    acquire_lease,
    acquire_multi_device_leases,
)


def _seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _make_run_config(
    tmp_path: Path,
    *,
    secondary_device_indices: tuple[int, ...] = (),
    runtime_options: dict[str, object] | None = None,
    backend: str = "cpu",
) -> RunConfig:
    return RunConfig(
        schema_version=2,
        name="multi-gpu-test",
        seed=42,
        runtime=RuntimeConfig(
            engine="pytorch",
            backend=backend,
            device_index=0,
            secondary_device_indices=secondary_device_indices,
            precision="fp32",
            **(runtime_options or {}),
        ),
        model=ModelConfig(
            vocab_size=260,
            hidden_dim=32,
            num_layers=2,
            num_heads=4,
            ffn_dim=64,
            max_seq_len=16,
            memory="ngram",
            memory_table_size=64,
            memory_ngram_size=3,
            memory_dim=16,
            memory_ngram_orders=(2, 3),
            memory_hash_heads=2,
        ),
        tokenizer=TokenizerConfig(path=tmp_path / "tokenizer.json"),
        dataset=DatasetConfig(
            source="synthetic",
            cache_dir=tmp_path / "cache",
            train_max_documents=32,
            validation_max_documents=8,
            train_max_tokens=1024,
            validation_max_tokens=256,
        ),
        training=TrainingConfig(
            micro_batch_size=2,
            gradient_accumulation=4,
            seq_len=16,
            max_steps=10,
            max_tokens=1280,
            deterministic=True,
        ),
        optimizer=AdamWConfig(
            peak=1e-3,
            floor=1e-4,
            warmup_steps=2,
            weight_decay=0.1,
        ),
        logging=LoggingConfig(
            root_dir=tmp_path / "runs",
            every_steps=1,
            architecture_diagnostics="full",
        ),
    )


def _make_microbatches(
    seed: int,
    *,
    count: int = 4,
    batch_size: int = 2,
    seq_len: int = 16,
    vocab_size: int = 128,
) -> tuple[list[Microbatch], int]:
    rng = np.random.default_rng(seed)
    batches: list[Microbatch] = []
    for idx in range(count):
        inputs = rng.integers(0, vocab_size, size=(batch_size, seq_len), dtype=np.int64)
        targets = rng.integers(
            0, vocab_size, size=(batch_size, seq_len), dtype=np.int64
        )
        if idx % 2 == 1:
            targets[:, -2:] = -100
        batches.append(Microbatch(inputs=inputs, targets=targets))
    valid_targets = sum(
        int(np.count_nonzero(batch.targets != -100)) for batch in batches
    )
    return batches, valid_targets


def _named_optimizer_slots(engine: PyTorchEngine) -> dict[str, dict[str, torch.Tensor]]:
    assert engine.model is not None and engine.optimizer is not None
    names = {id(parameter): name for name, parameter in engine.model.named_parameters()}
    return {
        names[id(parameter)]: {
            key: value.detach().clone()
            for key, value in values.items()
            if isinstance(value, torch.Tensor)
        }
        for parameter, values in engine.optimizer.state.items()
    }


def test_runtime_config_secondary_device_indices_validation(tmp_path: Path) -> None:
    default_cfg = RuntimeConfig()
    assert default_cfg.secondary_device_indices == ()
    assert "secondary_device_indices" not in default_cfg.model_dump(mode="python")
    assert "secondary_device_indices" not in default_cfg.model_dump(mode="json")

    cuda_cfg = RuntimeConfig(
        engine="pytorch",
        backend="cuda",
        device_index=0,
        secondary_device_indices=(1,),
    )
    assert cuda_cfg.secondary_device_indices == (1,)
    assert cuda_cfg.model_dump(mode="python")["secondary_device_indices"] == (1,)
    assert cuda_cfg.model_dump(mode="json")["secondary_device_indices"] == [1]

    xpu_cfg = RuntimeConfig(
        engine="pytorch",
        backend="xpu",
        device_index=0,
        secondary_device_indices=(1,),
    )
    assert xpu_cfg.secondary_device_indices == (1,)

    cpu_cfg = RuntimeConfig(
        engine="pytorch",
        backend="cpu",
        device_index=0,
        secondary_device_indices=(0,),
    )
    assert cpu_cfg.secondary_device_indices == (0,)

    with pytest.raises(ValidationError, match="cannot be combined with fp16"):
        RuntimeConfig(
            engine="pytorch",
            backend="cuda",
            device_index=0,
            secondary_device_indices=(1,),
            precision="fp16",
        )

    with pytest.raises(ValidationError, match="must not contain duplicates"):
        RuntimeConfig(
            engine="pytorch",
            backend="cuda",
            device_index=0,
            secondary_device_indices=(1, 1),
        )

    with pytest.raises(ValidationError, match="must be non-negative"):
        RuntimeConfig(
            engine="pytorch",
            backend="cuda",
            device_index=0,
            secondary_device_indices=(-1,),
        )

    for backend in ("xpu", "cuda"):
        with pytest.raises(
            ValidationError, match="must not include the primary device_index"
        ):
            RuntimeConfig(
                engine="pytorch",
                backend=backend,
                device_index=0,
                secondary_device_indices=(0,),
            )

    for engine, backend in (
        ("pytorch", "mps"),
        ("pytorch", "metal"),
        ("mlx", "metal"),
    ):
        with pytest.raises(
            ValidationError,
            match="requires PyTorch on cpu, cuda, rocm, or xpu",
        ):
            RuntimeConfig(
                engine=engine,
                backend=backend,
                device_index=0,
                secondary_device_indices=(1,),
            )

    with pytest.raises(
        ValidationError, match="cannot be combined with activation offload"
    ):
        RuntimeConfig(
            engine="pytorch",
            backend="cuda",
            device_index=0,
            secondary_device_indices=(1,),
            memory=MemoryConfig(
                activation_offload=ActivationOffloadConfig(enabled=True)
            ),
        )


def test_acquire_multi_device_leases_and_contention_rollback(tmp_path: Path) -> None:
    state_dir = tmp_path / "leases"
    dev_a = "phys-b70-e300"
    dev_b = "phys-b70-2300"

    with acquire_multi_device_leases(
        worker_id="trainer",
        backend="xpu",
        physical_device_ids=(dev_a, dev_b),
        state_dir=state_dir,
    ) as multi:
        assert multi is not None
        assert len(multi.leases) == 2
        assert [lease.key for lease in multi.leases] == [
            f"physical-{dev_a}",
            f"physical-{dev_b}",
        ]
        assert multi.leases[0].metadata["worker_id"] == "trainer"
        assert multi.leases[1].metadata["worker_id"] == "trainer-dev1"
        assert len(multi.inherited_fds) == 6
        for lease in multi.leases:
            assert lease.path.is_file()

        before_heartbeats = [item["heartbeat_at"] for item in multi.metadata]
        time.sleep(0.01)
        multi.heartbeat()
        after_heartbeats = [item["heartbeat_at"] for item in multi.metadata]
        assert after_heartbeats[0] > before_heartbeats[0]
        assert after_heartbeats[1] > before_heartbeats[1]
        for idx, lease in enumerate(multi.leases):
            persisted = json.loads(lease.path.read_text(encoding="utf-8"))
            assert persisted["heartbeat_at"] == pytest.approx(after_heartbeats[idx])

    with acquire_multi_device_leases(
        worker_id="trainer-rev",
        backend="xpu",
        physical_device_ids=(dev_b, dev_a),
        state_dir=state_dir,
    ) as multi_rev:
        assert multi_rev is not None
        assert [lease.key for lease in multi_rev.leases] == [
            f"physical-{dev_b}",
            f"physical-{dev_a}",
        ]
        assert multi_rev.leases[0].metadata["worker_id"] == "trainer-rev"
        assert multi_rev.leases[1].metadata["worker_id"] == "trainer-rev-dev1"

    # In-process contention is valid because leases.py calls os.open() per acquire,
    # and fcntl.flock() locks bind to the kernel open file description, not the PID.
    for held_dev, free_dev in ((dev_b, dev_a), (dev_a, dev_b)):
        held_lease = acquire_lease(
            worker_id="external-holder",
            backend="xpu",
            physical_device_id=held_dev,
            state_dir=state_dir,
        )
        assert held_lease is not None
        try:
            contended = acquire_multi_device_leases(
                worker_id="contended-trainer",
                backend="xpu",
                physical_device_ids=(dev_a, dev_b),
                state_dir=state_dir,
            )
            assert contended is None

            free_lease = acquire_lease(
                worker_id="probe-free",
                backend="xpu",
                physical_device_id=free_dev,
                state_dir=state_dir,
            )
            assert free_lease is not None
            free_lease.close()
        finally:
            held_lease.close()


def test_pytorch_engine_multi_device_microbatch_parallel_equivalence(
    tmp_path: Path,
) -> None:
    cfg_single = _make_run_config(tmp_path / "single", secondary_device_indices=())
    cfg_multi = _make_run_config(tmp_path / "multi", secondary_device_indices=(0,))

    engine_single = PyTorchEngine()
    engine_multi = PyTorchEngine()
    try:
        validated_runtime = engine_single.validate(cfg_single)
        engine_multi.runtime = validated_runtime
        _seed_all(cfg_single.seed)
        engine_single.initialize(cfg_single)

        _seed_all(cfg_multi.seed)
        engine_multi.initialize(cfg_multi)
        assert engine_single.model is not None and engine_multi.model is not None
        for (name_s, param_s), (name_m, param_m) in zip(
            engine_single.model.named_parameters(),
            engine_multi.model.named_parameters(),
            strict=True,
        ):
            assert name_s == name_m
            assert torch.equal(param_s, param_m), f"initial mismatch on {name_s}"

        for step in (1, 2):
            microbatches, valid_targets = _make_microbatches(100 + step)
            res_single = engine_single.train_update(microbatches, step, valid_targets)
            res_multi = engine_multi.train_update(microbatches, step, valid_targets)

            assert res_single.outcome == "APPLIED"
            assert res_multi.outcome == "APPLIED"
            assert res_single.committed_targets == valid_targets
            assert res_multi.committed_targets == valid_targets
            assert res_single.metrics is not None and res_multi.metrics is not None
            assert res_multi.metrics["batch/devices_used"] == 2.0
            assert "batch/devices_used" not in res_single.metrics
            # Per-device timings appear only when replicas ran, and are sane.
            for name in (
                "performance/primary_compute_seconds",
                "performance/replica_compute_seconds",
                "performance/device_wait_seconds",
                "performance/gradient_merge_seconds",
            ):
                assert res_multi.metrics[name] >= 0.0
                assert name not in res_single.metrics
            assert (
                res_multi.metrics["performance/primary_compute_seconds"]
                <= res_multi.metrics["performance/step_seconds"]
            )

            for metric_key in (
                "train/loss",
                "optimizer/grad_norm",
                "engram/lookup_count",
                "engram/unique_addresses",
                "engram/table_utilization",
            ):
                assert res_multi.metrics[metric_key] == pytest.approx(
                    res_single.metrics[metric_key], rel=1e-6, abs=1e-6
                ), f"step {step} metric {metric_key} mismatch"

            for (name_s, param_s), (name_m, param_m) in zip(
                engine_single.model.named_parameters(),
                engine_multi.model.named_parameters(),
                strict=True,
            ):
                assert name_s == name_m
                assert torch.allclose(param_s, param_m, atol=1e-6, rtol=1e-5), (
                    f"step {step} parameter {name_s} mismatch"
                )
                if getattr(param_s, "_klab_sparse_row_adagrad", False):
                    assert param_s.grad is None and param_m.grad is None
                    continue
                assert param_s.grad is not None and param_m.grad is not None
                assert torch.allclose(
                    param_s.grad, param_m.grad, atol=1e-6, rtol=1e-5
                ), f"step {step} grad {name_s} mismatch"

            slots_single = _named_optimizer_slots(engine_single)
            slots_multi = _named_optimizer_slots(engine_multi)
            assert slots_single.keys() == slots_multi.keys()
            for name in slots_single:
                for state_key in ("exp_avg", "exp_avg_sq", "step"):
                    assert torch.allclose(
                        slots_single[name][state_key],
                        slots_multi[name][state_key],
                        atol=1e-6,
                        rtol=1e-5,
                    ), f"step {step} optimizer {name}.{state_key} mismatch"

        state_single = engine_single.export_training_state()
        state_multi = engine_multi.export_training_state()
        assert (
            state_single.optimizer_parameter_names
            == state_multi.optimizer_parameter_names
        )
        assert torch.equal(
            state_single.rng["torch"],  # type: ignore[arg-type]
            state_multi.rng["torch"],  # type: ignore[arg-type]
        )

        restored_multi = PyTorchEngine()
        try:
            restored_multi.runtime = validated_runtime
            _seed_all(999)
            restored_multi.initialize(
                cfg_multi,
                initial_weights={
                    k: v.clone() for k, v in engine_single.model.state_dict().items()
                },
            )
            restored_multi.restore_training_state(copy.deepcopy(state_single))

            microbatches_3, valid_targets_3 = _make_microbatches(103)
            res_single_3 = engine_single.train_update(
                microbatches_3, 3, valid_targets_3
            )
            res_restored_3 = restored_multi.train_update(
                microbatches_3, 3, valid_targets_3
            )
            assert res_single_3.metrics is not None
            assert res_restored_3.metrics is not None
            assert res_restored_3.metrics["train/loss"] == pytest.approx(
                res_single_3.metrics["train/loss"], rel=1e-6, abs=1e-6
            )
            assert res_restored_3.metrics["optimizer/grad_norm"] == pytest.approx(
                res_single_3.metrics["optimizer/grad_norm"], rel=1e-6, abs=1e-6
            )
            assert restored_multi.model is not None
            for (name_s, param_s), (name_r, param_r) in zip(
                engine_single.model.named_parameters(),
                restored_multi.model.named_parameters(),
                strict=True,
            ):
                assert name_s == name_r
                assert torch.allclose(param_s, param_r, atol=1e-6, rtol=1e-5)
        finally:
            restored_multi.close()
    finally:
        engine_single.close()
        engine_multi.close()


def test_worker_config_lease_acquires_primary_and_secondary_devices(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lease_dir = tmp_path / "leases"
    cfg = _make_run_config(tmp_path / "worker", secondary_device_indices=(1,))
    cfg = cfg.model_copy(
        update={
            "runtime": cfg.runtime.model_copy(
                update={
                    "backend": "xpu",
                    "device_index": 0,
                    "secondary_device_indices": (1,),
                }
            )
        }
    )
    definition = {
        "worker_id": "worker-b70-dual",
        "engine": "pytorch",
        "backend": "xpu",
        "device_index": 0,
    }
    passive_gpu0 = SimpleNamespace(
        engine="pytorch",
        backend="xpu",
        device_index=0,
        physical_device_id="phys-b70-e300",
    )
    passive_gpu1 = SimpleNamespace(
        engine="pytorch",
        backend="xpu",
        device_index=1,
        physical_device_id="phys-b70-2300",
    )
    monkeypatch.setattr(
        "klab.workers.execution.discover_all_runtimes",
        lambda: [passive_gpu0, passive_gpu1],
    )

    lease = _acquire_config_lease(definition, passive_gpu0, cfg, state_dir=lease_dir)
    assert isinstance(lease, MultiDeviceLease)
    try:
        assert [item.key for item in lease.leases] == [
            "physical-phys-b70-e300",
            "physical-phys-b70-2300",
        ]
        # While MultiDeviceLease is held, neither GPU 0 nor GPU 1 can be leased by another caller.
        l0 = acquire_lease(
            worker_id="other-0",
            backend="xpu",
            physical_device_id="phys-b70-e300",
            state_dir=lease_dir,
        )
        l1 = acquire_lease(
            worker_id="other-1",
            backend="xpu",
            physical_device_id="phys-b70-2300",
            state_dir=lease_dir,
        )
        assert l0 is None and l1 is None
    finally:
        lease.close()

    # Missing secondary device index in passive discovery raises ValueError.
    monkeypatch.setattr(
        "klab.workers.execution.discover_all_runtimes",
        lambda: [passive_gpu0],
    )
    with pytest.raises(ValueError, match="secondary_device_indices index 1 is absent"):
        _acquire_config_lease(definition, passive_gpu0, cfg, state_dir=lease_dir)

    # Blank physical_device_id on secondary (or primary) raises ValueError instead of dropping physical leases.
    passive_gpu1_blank = SimpleNamespace(
        engine="pytorch",
        backend="xpu",
        device_index=1,
        physical_device_id="",
    )
    monkeypatch.setattr(
        "klab.workers.execution.discover_all_runtimes",
        lambda: [passive_gpu0, passive_gpu1_blank],
    )
    with pytest.raises(
        ValueError,
        match="secondary_device_indices index 1 lacks a reported physical_device_id",
    ):
        _acquire_config_lease(definition, passive_gpu0, cfg, state_dir=lease_dir)

    passive_gpu0_blank = SimpleNamespace(
        engine="pytorch",
        backend="xpu",
        device_index=0,
        physical_device_id=None,
    )
    with pytest.raises(
        ValueError,
        match="secondary_device_indices requires a reported physical_device_id on the primary device",
    ):
        _acquire_config_lease(definition, passive_gpu0_blank, cfg, state_dir=lease_dir)


def test_discover_runtimes_enumerates_multi_xpu_indices_and_physical_uuids(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from klab import runtime

    uuid0_bytes = bytes.fromhex("868023e200000000e300000000000000")
    uuid1_bytes = bytes.fromhex("868023e2000000002300000000000000")
    props_by_index = {
        0: SimpleNamespace(
            name="Intel(R) Arc(TM) Pro B70 Graphics",
            total_memory=32 * 1024**3,
            uuid=uuid0_bytes,
        ),
        1: SimpleNamespace(
            name="Intel(R) Arc(TM) Pro B70 Graphics",
            total_memory=32 * 1024**3,
            uuid=uuid1_bytes,
        ),
    }
    fake_xpu = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 2,
        get_device_name=lambda i=0: props_by_index[i].name,
        get_device_properties=lambda i=0: props_by_index[i],
        mem_get_info=lambda i=0: (30 * 1024**3, 32 * 1024**3),
    )
    monkeypatch.setattr(torch, "xpu", fake_xpu)
    monkeypatch.setattr(runtime, "_backend_available", lambda b: b in {"cpu", "xpu"})

    infos = [info for info in runtime.discover_runtimes() if info.backend == "xpu"]
    assert [
        (i.device_index, i.torch_device, i.device_name, i.physical_device_id)
        for i in infos
    ] == [
        (
            0,
            "xpu:0",
            "Intel(R) Arc(TM) Pro B70 Graphics",
            "868023e2-0000-0000-e300-000000000000",
        ),
        (
            1,
            "xpu:1",
            "Intel(R) Arc(TM) Pro B70 Graphics",
            "868023e2-0000-0000-2300-000000000000",
        ),
    ]
    assert "device memory deferred to isolated validation" in infos[0].limitations

    measured1 = next(
        info
        for info in runtime.discover_runtimes(measurement_device=torch.device("xpu:1"))
        if info.backend == "xpu"
    )
    assert measured1.device_index == 1
    assert measured1.physical_device_id == "868023e2-0000-0000-2300-000000000000"
    assert (
        "physical device identity unavailable through safe PyTorch APIs"
        not in measured1.limitations
    )

    lease_dir = tmp_path / "leases"
    cfg = _make_run_config(tmp_path / "worker", secondary_device_indices=(1,))
    cfg = cfg.model_copy(
        update={
            "runtime": cfg.runtime.model_copy(
                update={
                    "backend": "xpu",
                    "device_index": 0,
                    "secondary_device_indices": (1,),
                }
            )
        }
    )
    definition = {
        "worker_id": "worker-b70-dual-real-discovery",
        "engine": "pytorch",
        "backend": "xpu",
        "device_index": 0,
    }
    lease = _acquire_config_lease(definition, infos[0], cfg, state_dir=lease_dir)
    assert isinstance(lease, MultiDeviceLease)
    try:
        assert [item.key for item in lease.leases] == [
            "physical-868023e2-0000-0000-e300-000000000000",
            "physical-868023e2-0000-0000-2300-000000000000",
        ]
    finally:
        lease.close()

    from klab.staging import inspect_runtime

    cfg_idx1 = cfg.model_copy(
        update={"runtime": cfg.runtime.model_copy(update={"device_index": 1})}
    )
    inspected1 = inspect_runtime(cfg_idx1)
    assert inspected1.device_index == 1
    assert inspected1.torch_device == "xpu:1"
    assert inspected1.physical_device_id == "868023e2-0000-0000-2300-000000000000"
    assert (
        "passive memory readings for this device index are unavailable"
        not in inspected1.limitations
    )


def test_a_process_is_confined_to_its_own_xpu_before_enumeration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from klab import device_visibility as visibility

    monkeypatch.delenv("ZE_AFFINITY_MASK", raising=False)
    monkeypatch.delenv(visibility.MARKER, raising=False)
    monkeypatch.setattr(visibility, "_enumerated", set())
    visibility.confine("xpu", 2)
    assert os.environ["ZE_AFFINITY_MASK"] == "2"
    # The process sees one card, index 0, which is configured device 2.
    assert visibility.visible_index("xpu", 2) == 0
    assert visibility.physical_index("xpu", 0) == 2
    with pytest.raises(ValueError, match="needs its own process"):
        visibility.confine("xpu", 1)
    with pytest.raises(ValueError, match="cannot use device 1"):
        visibility.visible_index("xpu", 1)
    child = visibility.child_environment("xpu", 3)
    assert child["ZE_AFFINITY_MASK"] == "3" and child[visibility.MARKER] == "xpu:3"

    # A mask the user set is theirs: indices count within it, as before.
    monkeypatch.setenv("ZE_AFFINITY_MASK", "0,1")
    monkeypatch.delenv(visibility.MARKER)
    visibility.confine("xpu", 1)
    assert os.environ["ZE_AFFINITY_MASK"] == "0,1"
    assert visibility.visible_index("xpu", 1) == 1

    # Too late once the process has asked the runtime about its devices.
    monkeypatch.delenv("ZE_AFFINITY_MASK")
    visibility.note_enumerated("xpu")
    with pytest.warns(RuntimeWarning, match="enumerated before Lab could confine"):
        visibility.confine("xpu", 0)
    assert "ZE_AFFINITY_MASK" not in os.environ


def test_confined_xpu_checkpoint_records_configured_rng_device(tmp_path, monkeypatch):
    from klab import device_visibility as visibility

    config = _make_run_config(tmp_path)
    engine = PyTorchEngine()
    engine.initialize(config)
    visible = torch.device("xpu:0")
    generator_state = torch.tensor([7], dtype=torch.uint8)

    def get_rng_state(device):
        assert device == visible
        return generator_state

    monkeypatch.setattr(torch.xpu, "get_rng_state", get_rng_state)
    monkeypatch.setenv(visibility.MARKER, "xpu:2")
    monkeypatch.setenv("ZE_AFFINITY_MASK", "2")
    try:
        engine.device = visible
        engine.config = config.model_copy(
            update={
                "runtime": config.runtime.model_copy(
                    update={"backend": "xpu", "device_index": 2}
                )
            }
        )
        exported = engine.export_training_state()
        assert exported.rng["device_index"] == 2
        assert torch.equal(exported.rng["device_rng"], generator_state)
    finally:
        engine.close()


def _weights(engine: PyTorchEngine) -> dict[str, torch.Tensor]:
    source = engine.export_weights()
    weights = {
        tensor.name: (
            tensor.array.clone()
            if isinstance(tensor.array, torch.Tensor)
            else torch.from_numpy(tensor.array.copy())
        )
        for tensor in source.tensors()
    }
    return {
        **weights,
        **{name: weights[target] for name, target in source.aliases.items()},
    }


def _named_state(engine: PyTorchEngine) -> dict[str, dict[str, torch.Tensor]]:
    state = engine.export_training_state()
    return {
        state.optimizer_parameter_names[index]: slots
        for index, slots in state.optimizer["state"].items()  # type: ignore[union-attr]
    }


def _assert_same_training(
    left: PyTorchEngine, right: PyTorchEngine, context: str
) -> None:
    left_weights, right_weights = _weights(left), _weights(right)
    assert left_weights.keys() == right_weights.keys()
    for name, tensor in left_weights.items():
        assert torch.allclose(tensor, right_weights[name], atol=1e-6, rtol=1e-5), (
            f"{context}: weight {name}"
        )
    left_state, right_state = _named_state(left), _named_state(right)
    assert left_state.keys() == right_state.keys()
    for name, slots in left_state.items():
        for key, value in slots.items():
            assert torch.allclose(
                value, right_state[name][key], atol=1e-6, rtol=1e-5
            ), f"{context}: optimizer {name}.{key}"


def _assert_sharded_matches_one_device(
    tmp_path: Path,
    mode: str,
    options: dict[str, object],
    backend: str,
    secondary: tuple[int, ...],
) -> None:
    """Train in ``mode`` and on one device; compare, then resume across layouts.

    Three microbatches over two ranks also run the lockstep padding, and the
    Engram tables and tied output head are sharded with everything else.
    """
    single = _make_run_config(
        tmp_path / "single", runtime_options=options, backend=backend
    )
    sharded = _make_run_config(
        tmp_path / mode,
        secondary_device_indices=secondary,
        runtime_options={**options, "parallel": ParallelConfig(mode=mode)},
        backend=backend,
    )
    reference, engine, resumed = PyTorchEngine(), PyTorchEngine(), PyTorchEngine()
    try:
        for subject, config in ((reference, single), (engine, sharded)):
            _seed_all(config.seed)
            subject.initialize(config)
        for step in (1, 2):
            microbatches, valid_targets = _make_microbatches(100 + step, count=3)
            expected = reference.train_update(microbatches, step, valid_targets)
            actual = engine.train_update(microbatches, step, valid_targets)
            assert actual.outcome == expected.outcome == "APPLIED"
            assert expected.metrics is not None and actual.metrics is not None
            assert actual.metrics["batch/devices_used"] == 2.0
            for key in (
                "train/loss",
                "optimizer/grad_norm",
                "engram/lookup_count",
                "engram/table_utilization",
            ):
                assert actual.metrics[key] == pytest.approx(
                    expected.metrics[key], rel=1e-5, abs=1e-6
                ), f"{mode} step {step} {key}"
            _assert_same_training(reference, engine, f"{mode} step {step}")
        # The trainer snapshots weights with detached() to write a checkpoint
        # while training continues; a sharded engine must support that too.
        expected_weights = _weights(engine)
        for tensor in engine.export_weights().detached().tensors():
            actual_tensor = (
                tensor.array
                if isinstance(tensor.array, torch.Tensor)
                else torch.from_numpy(tensor.array.copy())
            )
            assert torch.equal(actual_tensor, expected_weights[tensor.name]), (
                f"{mode} detached weight {tensor.name}"
            )
        held_out, _ = _make_microbatches(7, count=2)
        assert engine.evaluate(held_out).loss_sum == pytest.approx(
            reference.evaluate(held_out).loss_sum, rel=1e-5
        )

        # The sharded checkpoint resumes on one device, and the next update agrees.
        state = copy.deepcopy(engine.export_training_state())
        _seed_all(single.seed)
        resumed.initialize(single, initial_weights=_weights(engine))
        resumed.restore_training_state(state)
        microbatches, valid_targets = _make_microbatches(103, count=3)
        resumed.train_update(microbatches, 3, valid_targets)
        engine.train_update(microbatches, 3, valid_targets)
        _assert_same_training(resumed, engine, f"{mode} resumed on one device")

        # And a one-device checkpoint resumes sharded.
        state = copy.deepcopy(reference.export_training_state())
        engine.close()
        engine = PyTorchEngine()
        _seed_all(sharded.seed)
        engine.initialize(sharded, initial_weights=_weights(reference))
        engine.restore_training_state(state)
        microbatches, valid_targets = _make_microbatches(104, count=3)
        reference.train_update(microbatches, 3, valid_targets)
        engine.train_update(microbatches, 3, valid_targets)
        _assert_same_training(reference, engine, f"{mode} resumed sharded")
    finally:
        for subject in (reference, engine, resumed):
            subject.close()


@pytest.mark.parametrize(
    ("mode", "options"),
    [
        ("zero1", {"compile_transformer_blocks": True}),
        (
            "zero2",
            {
                "compile_transformer_blocks": True,
                "memory": MemoryConfig(
                    activation_checkpointing=ActivationCheckpointingConfig(enabled=True)
                ),
            },
        ),
        ("fsdp", {"output_head_chunk_tokens": 8}),
    ],
)
def test_sharded_training_matches_one_device_and_crosses_layouts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    options: dict[str, object],
) -> None:
    """Every mode trains like one device, and checkpoints load across layouts."""
    init_group = torch.distributed.init_process_group
    held_ports = []

    def check_listener(*args, store: torch.distributed.TCPStore, **kwargs):
        with (
            socket.socket() as contender,
            pytest.raises(OSError) as busy,
        ):
            contender.bind(("127.0.0.1", store.port))
        assert busy.value.errno == errno.EADDRINUSE
        held_ports.append(store.port)
        return init_group(*args, store=store, **kwargs)

    monkeypatch.setattr(torch.distributed, "init_process_group", check_listener)
    _assert_sharded_matches_one_device(tmp_path, mode, options, "cpu", (0,))
    assert held_ports


@pytest.mark.xpu
@pytest.mark.parametrize("mode", ["zero1", "zero2", "fsdp"])
def test_sharded_training_over_xccl_matches_one_device(
    tmp_path: Path, mode: str
) -> None:
    """The same check with one process per card and xccl collectives."""
    if torch.xpu.device_count() < 2:
        pytest.skip("needs two XPU devices")
    _assert_sharded_matches_one_device(tmp_path, mode, {}, "xpu", (1,))


def test_sharded_modes_refuse_what_they_cannot_shard(tmp_path: Path) -> None:
    with pytest.raises(ValidationError, match="shards across the devices"):
        RuntimeConfig(backend="cpu", parallel=ParallelConfig(mode="fsdp"))
    sharded = {"backend": "cpu", "secondary_device_indices": (0,)}
    config = _make_run_config(tmp_path)
    with pytest.raises(ValidationError, match="require AdamW"):
        RunConfig.model_validate(
            {
                **config.model_dump(mode="python"),
                "runtime": {**sharded, "parallel": {"mode": "zero1"}},
                "optimizer": {"name": "adafactor", "warmup_steps": 1},
            }
        )


def test_a_recovery_that_changes_the_device_layout_says_so(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A sharded run that resumes replicated trains much slower; that must be visible."""
    sharded = _make_run_config(
        tmp_path,
        secondary_device_indices=(0,),
        runtime_options={"parallel": ParallelConfig(mode="zero1")},
    )
    replicated = _make_run_config(tmp_path, secondary_device_indices=(0,))
    with caplog.at_level(logging.WARNING, logger="klab.training.continuation"):
        decision = runtime_optimization_transition(sharded, replicated, "parent")
    assert {
        "field": "runtime.parallel.mode",
        "previous": "zero1",
        "requested": "replicated",
    } in decision["changes"]  # type: ignore[operator]
    assert "runtime.parallel.mode: 'zero1' -> 'replicated'" in caplog.text

    caplog.clear()
    compiled = _make_run_config(
        tmp_path,
        secondary_device_indices=(0,),
        runtime_options={"compile_transformer_blocks": True},
    )
    base = _make_run_config(tmp_path, secondary_device_indices=(0,))
    with caplog.at_level(logging.WARNING, logger="klab.training.continuation"):
        runtime_optimization_transition(base, compiled, "parent")
    assert "device layout" not in caplog.text


def test_sharded_restore_refuses_a_shard_that_did_not_arrive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A restored optimizer shard that differs from the checkpoint stops the resume.

    On real hardware a shard of an unevenly divisible Engram table (the row count has
    a remainder across the ranks) came back as stale memory and trained silently. A
    checkpoint that already holds a NaN is refused for what it is, not as a lost shard.
    Swapped shards and a slice of the wrong shape are refused too.
    """
    from klab.engines import sharded

    def config(directory: Path, **runtime: object) -> RunConfig:
        base = _make_run_config(directory, **runtime)  # type: ignore[arg-type]
        return base.model_copy(
            update={"model": base.model.model_copy(update={"memory_table_size": 67})}
        )

    options: dict[str, object] = {}  # the restore does not need compiled blocks
    reference = PyTorchEngine()
    engines: list[PyTorchEngine] = []

    def fresh_sharded_engine(name: str) -> PyTorchEngine:
        while engines:  # one process group per process: close the previous engine
            engines.pop().close()
        engine = PyTorchEngine()
        engines.append(engine)
        directory = config(
            tmp_path / name,
            secondary_device_indices=(0,),
            runtime_options={**options, "parallel": ParallelConfig(mode="zero1")},
        )
        _seed_all(directory.seed)
        engine.initialize(directory, initial_weights=_weights(reference))
        return engine

    try:
        single = config(tmp_path / "single", runtime_options=options)
        _seed_all(single.seed)
        reference.initialize(single)
        microbatches, valid_targets = _make_microbatches(101, count=3)
        reference.train_update(microbatches, 1, valid_targets)
        state = copy.deepcopy(reference.export_training_state())

        poisoned = copy.deepcopy(state)
        moment = next(
            slots["exp_avg"]
            for slots in poisoned.optimizer["state"].values()  # type: ignore[union-attr]
            if slots["exp_avg"].ndim
        )
        moment.view(-1)[0] = float("nan")
        with pytest.raises(Exception, match="non-finite"):
            fresh_sharded_engine("poisoned").restore_training_state(poisoned)

        real = sharded._shard_slices

        # Two ranks holding each other's shards have the same plain sum; the
        # position-weighted checksum refuses them.
        def swapped(*args: object) -> list[torch.Tensor] | None:
            slices = real(*args)  # type: ignore[arg-type]
            return slices[::-1] if slices is not None else None

        monkeypatch.setattr(sharded, "_shard_slices", swapped)
        with pytest.raises(Exception, match="differs from the checkpoint"):
            fresh_sharded_engine("swapped").restore_training_state(state)

        # A slice that is not the shape of the rank's shard is refused before it is
        # loaded, so a layout the host cut does not match cannot restore wrongly.
        def truncated(*args: object) -> list[torch.Tensor] | None:
            slices = real(*args)  # type: ignore[arg-type]
            if slices is not None:
                slices[0] = slices[0][:-1]
            return slices

        monkeypatch.setattr(sharded, "_shard_slices", truncated)
        with pytest.raises(Exception, match="handed a slice of shape"):
            fresh_sharded_engine("truncated").restore_training_state(state)
    finally:
        reference.close()
        for engine in engines:
            engine.close()


def test_a_worker_rank_does_not_keep_the_unsharded_weights(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Sharding replaces the parameters; nothing may pin the originals afterwards.

    A worker that kept its pre-shard replica held a second full copy of the model on
    its card for the whole run, which left a sharded resume without headroom.
    """
    import gc
    import weakref

    import torch.distributed as dist

    from klab.engines import sharded
    from klab.model.transformer import DenseLM

    config = _make_run_config(
        tmp_path,
        secondary_device_indices=(0,),
        runtime_options={"parallel": ParallelConfig(mode="zero1")},
    )
    originals: list[weakref.ref[torch.nn.Parameter]] = []
    real = sharded.build_replica

    def recording_build(*args: object, **kwargs: object) -> object:
        replica = real(*args, **kwargs)  # type: ignore[arg-type]
        originals.extend(
            weakref.ref(p)
            for p in replica.model.parameters()
            if not getattr(p, "_klab_sparse_row_adagrad", False)
        )
        return replica

    monkeypatch.setattr(sharded, "build_replica", recording_build)
    state = DenseLM(config.model, config.attention).state_dict()
    if dist.is_initialized():
        dist.destroy_process_group()
    rank = sharded.build_worker_rank(
        config,
        "cpu",
        torch.device("cpu"),
        0,
        1,
        dist.HashStore(),
        state,
    )
    try:
        gc.collect()
        assert originals
        alive = sum(reference() is not None for reference in originals)
        assert alive == 0, (
            f"{alive} of {len(originals)} unsharded parameters are pinned"
        )
    finally:
        rank.close()


def test_a_worker_rank_gets_the_primarys_allocator_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every rank's allocator stops at the spill guard's limit, not only rank 0's.

    A worker without it grows its cache until the card is over-committed, which an
    Arc card answers by spilling to host memory and stalling instead of raising.
    """
    from klab.engines import multi_device
    from klab.engines import pytorch as pytorch_engine
    from klab.memory import SpillLimits
    from klab.model.transformer import DenseLM

    config = _make_run_config(tmp_path)
    assert SpillLimits.from_config(config) is not None
    capped: list[tuple[torch.device, SpillLimits | None]] = []
    monkeypatch.setattr(
        pytorch_engine,
        "cap_allocator",
        lambda device, limits: capped.append((device, limits)),
    )
    device = torch.device("cpu")
    multi_device.build_replica(
        config, device, DenseLM(config.model, config.attention).state_dict()
    )
    assert capped == [(device, SpillLimits.from_config(config))]


@pytest.mark.parametrize("sharded_worker", [False, True], ids=["replica", "sharded"])
@pytest.mark.parametrize(
    "scenario", ["capped", "guard-off", "no-allocator-api", "non-allocation"]
)
def test_worker_errors_retain_device_and_report_only_an_applied_memory_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    sharded_worker: bool,
    scenario: str,
) -> None:
    from multiprocessing import Pipe

    from klab.config.models import SpillGuardConfig
    from klab.engines import multi_device, sharded
    from klab.engines import pytorch as pytorch_engine
    from klab.engines.base import EngineOutOfMemory
    from klab.memory import DeviceMemorySpill
    from klab.model.transformer import DenseLM

    config = _make_run_config(
        tmp_path,
        runtime_options={
            "memory": MemoryConfig(
                max_device_memory_fraction=0.73,
                spill_guard=SpillGuardConfig(enabled=scenario != "guard-off"),
            )
        },
    )
    monkeypatch.setattr(
        pytorch_engine,
        "cap_allocator",
        lambda device, limits: limits is not None and scenario != "no-allocator-api",
    )

    def run_slice(*args: object) -> None:
        if scenario == "non-allocation":
            raise RuntimeError("bad worker input")
        raise torch.OutOfMemoryError("test device allocation failure")

    # Exercise both worker entry points with an actual pipe. Only the allocator
    # and the failing accelerator operation/collective are simulated.
    model = DenseLM(config.model, config.attention)
    state = model.state_dict()
    parent, child = Pipe()
    try:
        if sharded_worker:
            monkeypatch.setattr(sharded.dist, "TCPStore", lambda *a, **kw: None)
            monkeypatch.setattr(
                sharded,
                "ShardedRank",
                lambda *a, **kw: SimpleNamespace(
                    update=run_slice, close=lambda: None, **kw
                ),
            )
            parent.send(("update",))
            parent.send(("stop",))
            sharded._shard_worker_main(child, config, "cpu", 0, 1, 2, 0, state)
        else:
            monkeypatch.setattr(multi_device, "execute_replica_microbatches", run_slice)
            weights = list(
                multi_device.build_replica(
                    config, torch.device("cpu"), state
                ).trainable_params
            )
            parent.send(("slice", -1, [], 0))
            parent.send(("stop",))
            multi_device._replica_main(
                child, config, "cpu", 0, state, weights, [], torch.empty(0)
            )

        replica = multi_device.ReplicaProcess(3, SimpleNamespace(), parent)
        if sharded_worker:
            assert replica.receive() is None  # built
        assert replica.receive() is None  # ready
        error_type = {
            "capped": DeviceMemorySpill,
            "non-allocation": RuntimeError,
        }.get(scenario, EngineOutOfMemory)
        with pytest.raises(error_type) as captured:
            replica.receive()
        assert type(captured.value) is error_type
        assert "replica process for device 3" in captured.value.__notes__[0]
        assert "run_slice" in captured.value.__notes__[1]
        hint = "0.73 of device memory (runtime.memory.max_device_memory_fraction)"
        if scenario == "capped":
            assert hint in str(captured.value)
        else:
            assert "runtime.memory.max_device_memory_fraction" not in str(
                captured.value
            )
        if scenario == "non-allocation":
            assert str(captured.value) == "bad worker input"
    finally:
        parent.close()
        child.close()


def test_a_sharded_restore_runs_no_collective(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each rank cuts its own shard from the checkpoint tensor it is handed.

    On Arc cards every buffer a collective exchanges stays resident in host memory, so
    a restore that scattered and gathered the optimizer state cost a resumed run about
    13 GiB of host memory per rank.
    """
    import torch.distributed as dist

    reference, engine = PyTorchEngine(), PyTorchEngine()
    try:
        single = _make_run_config(tmp_path / "single")
        _seed_all(single.seed)
        reference.initialize(single)
        microbatches, valid_targets = _make_microbatches(101, count=3)
        reference.train_update(microbatches, 1, valid_targets)
        state = copy.deepcopy(reference.export_training_state())

        sharded_config = _make_run_config(
            tmp_path / "zero1",
            secondary_device_indices=(0,),
            runtime_options={"parallel": ParallelConfig(mode="zero1")},
        )
        _seed_all(sharded_config.seed)
        engine.initialize(sharded_config, initial_weights=_weights(reference))

        calls: list[str] = []
        for name in (
            "all_gather_into_tensor",
            "all_gather",
            "all_reduce",
            "broadcast",
            "scatter",
            "reduce_scatter_tensor",
        ):
            real = getattr(dist, name)
            monkeypatch.setattr(
                dist,
                name,
                lambda *a, _real=real, _name=name, **k: (
                    calls.append(_name) or _real(*a, **k)
                ),
            )
        engine.restore_training_state(state)
        assert calls == []
        monkeypatch.undo()
        restored, expected = _named_state(engine), _named_state(reference)
        assert restored.keys() == expected.keys()
        for name, slots in expected.items():
            for key, value in slots.items():
                assert torch.equal(value, restored[name][key]), f"{name}.{key}"
    finally:
        reference.close()
        engine.close()
