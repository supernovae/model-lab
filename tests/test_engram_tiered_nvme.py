"""Tests for sparse row-wise Adagrad and tiered NVMe Engram memory."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lab_fixtures import write_smoke_inputs

from klab.address_hash import engram_table_sizes
from klab.canonical import canonical_digest
from klab.config.loading import load_config
from klab.config.models import RunConfig
from klab.dashboard.queries import metric_series
from klab.data.engram_sizing import EngramSetup, analyze, write_result
from klab.evaluation.inference import load_run
from klab.memory import estimate_memory, validate_offload_headroom
from klab.model.engram_nvme import (
    AlignedDirectFile,
    SparseDeviceEngramTable,
    TieredNVMeEngramStore,
    sparse_device_engram_tables,
    tiered_nvme_store_of,
)
from klab.model.inspection import (
    inspection_report,
    named_tensor_inventory,
    parameter_inventory,
)
from klab.runtime import RuntimeInfo
from klab.training.checkpoints import CheckpointManager
from klab.training.trainer import train


def _assert_bit_exact_final_checkpoint(full_dir: Path, resumed_dir: Path) -> None:
    left = CheckpointManager(full_dir).load(full_dir / "checkpoints" / "latest.json")
    right = CheckpointManager(resumed_dir).load(
        resumed_dir / "checkpoints" / "latest.json"
    )
    assert left.step == right.step
    assert left.tokens_seen == right.tokens_seen
    assert left.cursor == right.cursor
    assert left.validation_loss == pytest.approx(
        right.validation_loss, rel=0.0, abs=0.0
    )
    assert set(left.model) == set(right.model)
    for name in left.model:
        assert torch.equal(left.model[name], right.model[name]), (
            f"weight mismatch: {name}"
        )
    if left.engram_nvme_snapshot_dir is not None:
        assert right.engram_nvme_snapshot_dir is not None
        left_m = TieredNVMeEngramStore.verify_checkpoint(left.engram_nvme_snapshot_dir)
        right_m = TieredNVMeEngramStore.verify_checkpoint(
            right.engram_nvme_snapshot_dir
        )
        assert left_m["sha256"] == right_m["sha256"]


def _make_engram_config(
    tmp_path: Path,
    *,
    baseline_yaml: Path,
    max_steps: int = 4,
    checkpoint_every: int = 2,
    memory_storage: str = "device",
    memory_storage_dtype: str = "bf16",
    memory_table_optimizer: str = "sparse_row_adagrad",
    memory_io_mode: str = "o_direct",
    memory_hot_cache_gib: float = 0.01,
    memory_hot_cache_sizing_path: Path | None = None,
    memory_block_indices: tuple[int, ...] = (0, 1),
    memory_conv_kernel_size: int = 4,
    optimizer_name: str = "adamw",
    master_weight_dtype: str = "fp32",
    secondary_devices: tuple[int, ...] = (),
    parallel_mode: str = "replicated",
    run_root: Path | None = None,
    nvme_dir: Path | None = None,
) -> RunConfig:
    base = load_config(baseline_yaml).model_dump(mode="json")
    base["logging"]["root_dir"] = str(run_root or (tmp_path / "runs"))
    base["checkpoint"]["every_steps"] = checkpoint_every
    base["evaluation"]["every_steps"] = 2
    base["training"]["max_steps"] = max_steps
    base["training"]["max_tokens"] = 1_000_000
    base["training"]["micro_batch_size"] = 2
    base["training"]["gradient_accumulation"] = 2
    base["training"]["seq_len"] = 16
    base["model"]["num_layers"] = 2
    base["model"]["memory"] = "ngram"
    base["model"]["memory_injection"] = "after_block"
    base["model"]["memory_block_index"] = None
    base["model"]["memory_block_indices"] = list(memory_block_indices)
    base["model"]["memory_conv_kernel_size"] = memory_conv_kernel_size
    base["model"]["memory_ngram_size"] = 3
    base["model"]["memory_ngram_orders"] = [2, 3]
    base["model"]["memory_hash_heads"] = 2
    base["model"]["memory_dim"] = 16
    streams_total = len(memory_block_indices) * 2 * 2
    sizes = list(engram_table_sizes(31, streams_total))
    base["model"]["memory_table_size"] = sizes[0]
    base["model"]["memory_table_sizes"] = sizes
    base["model"]["memory_storage"] = memory_storage
    if memory_storage == "tiered_nvme":
        base["model"]["memory_storage_dtype"] = memory_storage_dtype
        base["model"]["memory_io_mode"] = memory_io_mode
        base["model"]["memory_hot_cache_gib"] = memory_hot_cache_gib
        base["model"]["memory_nvme_dir"] = str(nvme_dir or (tmp_path / "nvme"))
    if memory_hot_cache_sizing_path is not None:
        base["model"]["memory_hot_cache_sizing_path"] = str(
            memory_hot_cache_sizing_path
        )
    if optimizer_name == "muon_adamw":
        base["optimizer"] = {
            "name": "muon_adamw",
            "peak": 1e-3,
            "floor": 1e-4,
            "warmup_steps": 1,
            "weight_decay": 0.01,
            "memory_table_optimizer": memory_table_optimizer,
        }
    else:
        base["optimizer"]["memory_table_optimizer"] = memory_table_optimizer
    base["runtime"]["master_weight_dtype"] = master_weight_dtype
    base["runtime"]["secondary_device_indices"] = list(secondary_devices)
    base["runtime"]["parallel"] = {"mode": parallel_mode}
    return RunConfig.model_validate(base)


def test_engram_tiered_nvme_config_validation(tmp_path: Path) -> None:
    baseline_yaml = write_smoke_inputs(tmp_path)
    default_cfg = _make_engram_config(tmp_path, baseline_yaml=baseline_yaml)
    assert default_cfg.uses_sparse_engram is True
    assert default_cfg.effective_memory_table_lr_multiplier == 5.0
    assert default_cfg.effective_memory_table_weight_decay == 0.0

    dense_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        memory_table_optimizer="adamw",
    )
    assert dense_cfg.uses_sparse_engram is False
    assert dense_cfg.effective_memory_table_lr_multiplier == 1.0

    # tiered_nvme requires memory_nvme_dir
    raw = default_cfg.model_dump(mode="json")
    raw["model"]["memory_storage"] = "tiered_nvme"
    raw["model"]["memory_nvme_dir"] = None
    with pytest.raises(ValueError, match="memory_nvme_dir"):
        RunConfig.model_validate(raw)

    # tiered_nvme refuses dense adamw
    raw["model"]["memory_nvme_dir"] = str(tmp_path / "nvme")
    raw["optimizer"]["memory_table_optimizer"] = "adamw"
    with pytest.raises(ValueError, match="sparse_row_adagrad"):
        RunConfig.model_validate(raw)

    # tiered_nvme multi-device requires sharded mode
    raw["optimizer"]["memory_table_optimizer"] = "sparse_row_adagrad"
    raw["runtime"]["secondary_device_indices"] = [0]
    raw["runtime"]["parallel"] = {"mode": "replicated"}
    with pytest.raises(ValueError, match="sharded"):
        RunConfig.model_validate(raw)


def test_device_sparse_lookup_updates_only_touched_rows() -> None:
    table = SparseDeviceEngramTable(41, 16, lr_multiplier=5.0, weight_decay=0.0)
    addresses = torch.tensor([2, 3, 3, 7], dtype=torch.long)
    projection = torch.nn.Parameter(torch.ones(16))
    initial_weight = table.weight.detach().clone()
    initial_accumulator = table.row_sum_sq.clone()

    retrieved = table(addresses)
    with torch.no_grad():
        assert torch.equal(retrieved.detach(), table(addresses))
    (retrieved.float() * projection).sum().backward()

    assert projection.grad is not None
    assert table.weight.grad is None
    assert table.step_sparse_adagrad(0.02, update_index=1, seed=42, stream_id=0)
    expected = [2, 3, 7]
    changed = (table.weight != initial_weight).any(dim=-1).nonzero().flatten()
    assert changed.tolist() == expected
    assert (
        table.row_sum_sq != initial_accumulator
    ).nonzero().flatten().tolist() == expected


def test_device_sparse_row_adagrad_training_and_exact_resume(tmp_path: Path) -> None:
    baseline_yaml = write_smoke_inputs(tmp_path)

    # Uninterrupted 4-step run with default sparse_row_adagrad + muon_adamw + bf16_sr,
    # checkpointing at step 2 and step 4.
    full_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        max_steps=4,
        checkpoint_every=2,
        optimizer_name="muon_adamw",
        master_weight_dtype="bf16_sr",
        run_root=tmp_path / "full_runs",
    )
    full_id = train(full_cfg)
    full_dir = tmp_path / "full_runs" / full_id
    step2_ckpt = next((full_dir / "checkpoints").glob("step_00000002_*"))

    # Verify step-2 checkpoint contains sparse_adagrad state and 0 dense Adam/Muon state for tables.
    manager = CheckpointManager(full_dir)
    loaded = manager.load(step2_ckpt)
    initial = manager.load(next((full_dir / "checkpoints").glob("step_00000000_*")))
    sparse_state = loaded.optimizer.get("sparse_adagrad", {})
    assert any(name.endswith("table.weight") for name in sparse_state)
    for name, entry in sparse_state.items():
        if "table" in name:
            assert entry["step"] == 2
            assert entry["row_sum_sq"].dtype == torch.float32
            initial_acc = initial.optimizer["sparse_adagrad"][name]["row_sum_sq"]
            updated = entry["row_sum_sq"] > initial_acc
            assert bool(updated.any())
            assert not torch.equal(
                loaded.model[name][updated], initial.model[name][updated]
            )
            assert torch.equal(
                loaded.model[name][~updated], initial.model[name][~updated]
            )

    # Resume from step-2 checkpoint to step 4 — must be bit-identical to uninterrupted run.
    resumed_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        max_steps=4,
        checkpoint_every=2,
        optimizer_name="muon_adamw",
        master_weight_dtype="bf16_sr",
        run_root=tmp_path / "resume_runs",
    )
    resumed_id = train(resumed_cfg, resume=step2_ckpt)
    resumed_dir = tmp_path / "resume_runs" / resumed_id
    _assert_bit_exact_final_checkpoint(full_dir, resumed_dir)

    # Explicit dense AdamW opt-in still trains and checkpoints cleanly.
    dense_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        max_steps=2,
        checkpoint_every=2,
        memory_table_optimizer="adamw",
        run_root=tmp_path / "dense_runs",
    )
    dense_id = train(dense_cfg)
    assert (
        tmp_path / "dense_runs" / dense_id / "checkpoints" / "latest.json"
    ).is_file()


@pytest.mark.parametrize(
    ("storage_dtype", "io_mode"),
    [
        ("bf16", "o_direct"),
        ("fp8_e4m3_rowscale", "madvise"),
    ],
)
def test_aligned_direct_file_and_tiered_nvme_store(
    tmp_path: Path, storage_dtype: str, io_mode: str
) -> None:
    # 1. Direct/madvise file unaligned row I/O round-trip.
    raw_file = AlignedDirectFile(
        tmp_path / "io_test.bin", size_bytes=32768, io_mode=io_mode
    )
    try:
        offsets = np.array([37, 4090], dtype=np.int64)
        rows = np.stack(
            [
                np.arange(1, 201, dtype=np.uint8),
                np.arange(50, 250, dtype=np.uint8),
            ]
        )
        raw_file.write_rows(offsets, rows)
        read_back = raw_file.read_rows(offsets, rows.shape[1])
        assert np.array_equal(read_back, rows)
        assert raw_file.write_bytes > 0
        assert raw_file.read_bytes > 0
    finally:
        raw_file.close()

    # 2. TieredNVMeEngramStore lazy init, bounded hot cache eviction, sizing seeding,
    #    and incremental NVMe checkpoint snapshot/verify/restore.
    bytes_per_slot = 32 * 2 + 4 + 32
    # Tight hot cache budget allowing at most 16 rows in RAM while table has 128 rows.
    tight_gib = (16 * bytes_per_slot + 16) / (1024**3)
    store = TieredNVMeEngramStore(
        nvme_dir=tmp_path / f"store_{storage_dtype}",
        stream_table_sizes=(61, 67),
        memory_dim=32,
        storage_dtype=storage_dtype,
        hot_cache_gib=tight_gib,
        io_mode=io_mode,
        init_seed=1337,
    )
    try:
        assert store.total_rows == 128
        assert store.max_hot_rows == 16
        assert int(np.unpackbits(store.initialized_bitmap).sum()) == 0

        # Populate Zipfian hot cache from a real sizing.json report.
        rng = np.random.default_rng(7)
        zipf_tokens = np.clip(rng.zipf(1.6, size=4096) - 1, 0, 63).astype(np.int64)
        setup = EngramSetup(
            orders=(2,),
            heads=2,
            seed=0,
            vocab_size=64,
            padding_token_id=0,
            sites=(0,),
            memory_dim=32,
            configured_sizes=(61, 67),
        )
        report = analyze([zipf_tokens], setup, candidates=(61,), hot_rows_limit=8)
        sizing_path = tmp_path / "sizing.json"
        write_result(sizing_path, report)
        pinned = store.populate_hot_cache_from_sizing(sizing_path)
        assert 0 < pinned <= store.max_hot_rows

        # Read more rows than max_hot_rows to exercise eviction and NVMe writeback.
        ids = torch.arange(0, 48, dtype=torch.int64)
        before = store.fetch_unique_rows(ids)
        assert before.shape == (48, 32)
        assert len(store.global_to_slot) <= store.max_hot_rows

        # Apply sparse row-wise Adagrad update.
        grads = torch.ones((48, 32), dtype=torch.float32) * 0.25
        store.record_sparse_grad(ids, grads)
        store.step_sparse_adagrad(lr=0.01, update_index=1, seed=1337)
        after = store.fetch_unique_rows(ids)
        assert not torch.equal(before, after)

        # Incremental checkpoint snapshot -> verify -> mutate -> restore.
        snap_dir = tmp_path / f"snap_{storage_dtype}"
        manifest = store.snapshot_checkpoint(snap_dir)
        assert manifest["touched_rows"] >= 48
        verified = TieredNVMeEngramStore.verify_checkpoint(snap_dir)
        assert verified["sha256"] == manifest["sha256"]

        # Mutate live store with another step, then restore from snapshot.
        store.record_sparse_grad(ids[:10], grads[:10] * 2.0)
        store.step_sparse_adagrad(lr=0.05, update_index=2, seed=1337)
        mutated = store.fetch_unique_rows(ids)
        assert not torch.equal(mutated, after)

        store.restore_checkpoint(snap_dir)
        restored = store.fetch_unique_rows(ids)
        assert torch.equal(restored, after)
        assert store.step_count == 1

        # Tamper detection on NVMe checkpoint shard.
        shard = snap_dir / "touched_rows.bin"
        shard.write_bytes(shard.read_bytes() + b"x")
        with pytest.raises(ValueError, match="mismatch"):
            TieredNVMeEngramStore.verify_checkpoint(snap_dir)
    finally:
        store.close()


@pytest.mark.parametrize("filled", [3, 8])
def test_oversized_fetch_skips_only_equivalent_clock_rotations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, filled: int
) -> None:
    def exercise(name: str, *, reference: bool):
        store = TieredNVMeEngramStore(
            nvme_dir=tmp_path / name,
            stream_table_sizes=(257,),
            memory_dim=8,
            storage_dtype="bf16",
            hot_cache_gib=(8 * 52 + 33) / (1024**3),
            io_mode="madvise",
            init_seed=1337,
        )
        try:
            assert store.max_hot_rows == 8
            store.fetch_unique_rows(np.arange(filled, dtype=np.int64))
            store.slot_pinned[0] = True
            store.pinned_hot_rows = 1
            store.slot_referenced[1:filled:2] = True
            store.slot_dirty[1] = True
            store._evict_cursor = 2 if filled == 8 else 0
            plan = store._admission_indices_locked
            assert list(plan([10] * 100)) == list(range(100))
            assert list(plan(list(range(100)))) == list(range(100))
            calls = []

            def indices(misses):
                chosen = range(len(misses)) if reference else plan(misses)
                for index in chosen:
                    calls.append(index)
                    yield index

            monkeypatch.setattr(store, "_admission_indices_locked", indices)
            result = store.fetch_unique_rows(np.arange(10, 113, dtype=np.int64))
            if reference:
                assert len(calls) == 103
            else:
                assert len(calls) < 40
            stats = store.cache_activity_snapshot()
            assert stats["hot_cache_dirty_evictions"] == stats["writeback_rows"] == 1
            return (
                result.tolist(),
                store.cache_weights.tolist(),
                store.cache_row_sum_sq.tolist(),
                store.slot_to_global.tolist(),
                list(store.global_to_slot.items()),
                store.slot_referenced.tolist(),
                store.slot_pinned.tolist(),
                store.slot_dirty.tolist(),
                store._evict_cursor,
                store._next_free_slot,
                stats,
            )
        finally:
            store.close()

    assert exercise("fast", reference=False) == exercise("clock", reference=True)


def test_tiered_nvme_oversubscribed_admission_writes_only_final_owner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    width, hot = 32, 8
    store = TieredNVMeEngramStore(
        nvme_dir=tmp_path / "oversubscribed",
        stream_table_sizes=(257,),
        memory_dim=width,
        storage_dtype="bf16",
        hot_cache_gib=(hot * (width * 3 + 4) + 40) / (1024**3),
        io_mode="madvise",
        init_seed=1337,
    )
    try:
        assert store.max_hot_rows == hot
        original_setitem = torch.Tensor.__setitem__

        def unique_cache_scatter(tensor, index, value):
            # Make the undefined duplicate-index race a deterministic regression.
            if isinstance(index, list) and (
                tensor is store.cache_weights or tensor is store.cache_row_sum_sq
            ):
                assert len(set(index)) == len(index), "duplicate cache scatter"
            return original_setitem(tensor, index, value)

        monkeypatch.setattr(torch.Tensor, "__setitem__", unique_cache_scatter)
        # Force multiple rotations over the hot slots in a single cold batch.
        ids = np.arange(65, dtype=np.int64)
        before = store.fetch_unique_rows(ids)
        retained = np.asarray(sorted(store.global_to_slot), dtype=np.int64)
        assert len(retained) == hot
        assert torch.equal(store.fetch_unique_rows(retained), before[retained])
        expected, before_sq = store._read_from_nvme_or_init(retained)
        assert torch.equal(store.fetch_unique_rows(retained), expected)

        grads = torch.full((hot, width), 0.25)
        store.record_sparse_grad(torch.from_numpy(retained), grads)
        assert store.step_sparse_adagrad(lr=0.02, update_index=1, seed=1337) == hot
        live = store.fetch_unique_rows(retained)
        assert not torch.equal(live, expected)
        store.flush()
        cold, row_sum_sq = store._read_from_nvme_or_init(retained)
        assert torch.equal(live, cold)
        assert torch.equal(row_sum_sq, before_sq + 0.25**2)
    finally:
        store.close()


def test_tiered_nvme_cache_counts_only_installed_evictions_and_completed_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    width = 8
    options = {
        "stream_table_sizes": (17,),
        "memory_dim": width,
        "hot_cache_gib": (2 * (width * 2 + 4 + 32) + 3) / (1024**3),
        "io_mode": "madvise",
    }
    body = {
        "setup": {"configured_sizes": [17]},
        "sites": [{"orders": [{"configured": {"heads": [{"hot_rows": [0]}]}}]}],
    }
    sizing = tmp_path / "sizing.json"
    sizing.write_text(json.dumps({**body, "sha256": canonical_digest(body)}))
    store = TieredNVMeEngramStore(tmp_path / "counts", sizing_path=sizing, **options)
    unblock_write = threading.Event()
    inside_write = threading.Event()
    try:
        assert store.max_hot_rows == 2
        assert store.cache_activity_snapshot()["pinned_hot_rows"] == 1
        store.fetch_unique_rows(np.arange(1, 7, dtype=np.int64))
        assert set(store.global_to_slot) == {0, 6}
        first = store.cache_activity_snapshot()
        assert first["hot_cache_evictions"] == first["writeback_rows"] == 0
        assert first["hot_cache_misses"] == 6
        store.fetch_unique_rows(np.array([0, 7, 8, 9], dtype=np.int64))
        second = store.cache_activity_snapshot()
        assert second["hot_cache_evictions"] == 1
        assert second["hot_cache_hits"] == 1
        assert second["hot_cache_dirty_evictions"] == second["writeback_rows"] == 0

        # Simulate an unflushed resident to exercise synchronous eviction.
        with store._cache_lock:
            store.slot_dirty[store.global_to_slot[9]] = True
        store.fetch_unique_rows(np.array([10, 11], dtype=np.int64))
        third = store.cache_activity_snapshot()
        assert set(store.global_to_slot) == {0, 11}
        assert third["hot_cache_evictions"] == 2
        assert third["hot_cache_dirty_evictions"] == 1
        assert third["dirty_cache_writeback_rows"] == third["writeback_rows"] == 1

        with store._cache_lock:
            store.slot_dirty[store.global_to_slot[0]] = True
        store.flush()
        store.flush()
        fourth = store.cache_activity_snapshot()
        assert fourth["hot_cache_evictions"] == 2
        assert fourth["hot_cache_dirty_evictions"] == 1
        assert fourth["dirty_cache_writeback_rows"] == fourth["writeback_rows"] == 2

        write_accumulator = store.adagrad_file.write_rows

        def hold_accumulator_write(offsets, values):
            inside_write.set()
            if not unblock_write.wait(timeout=5):
                raise RuntimeError("test did not release accumulator write")
            return write_accumulator(offsets, values)

        monkeypatch.setattr(store.adagrad_file, "write_rows", hold_accumulator_write)
        store.record_sparse_grad(torch.tensor([0, 12, 12]), torch.ones(3, width))
        assert store.step_sparse_adagrad(lr=0.02, update_index=1, seed=3) == 2
        assert inside_write.wait(timeout=5)
        assert store.cache_activity_snapshot()["writeback_rows"] == 2
        unblock_write.set()
        store.flush()
        final = store.cache_activity_snapshot()
        assert final["optimizer_writeback_rows"] == 2
        assert final["dirty_cache_writeback_rows"] == 2
        assert final["writeback_rows"] == 4
        assert store.telemetry()["engram_nvme/writeback_rows"] == 4

        snap = tmp_path / "snapshot"
        store.snapshot_checkpoint(snap)
        assert store.cache_activity_snapshot() == final
        fresh = TieredNVMeEngramStore(
            tmp_path / "read-only", lr_multiplier=0, **options
        )
        try:
            fresh.restore_checkpoint(snap, restore_optimizer=False)
            assert fresh.cache_activity_snapshot()["writeback_rows"] == 0
            fresh.fetch_unique_rows(np.array([0, 9, 12], dtype=np.int64))
            fresh.flush()
            assert fresh.cache_activity_snapshot()["writeback_rows"] == 0
            assert fresh.touched_row_count() == 3
        finally:
            fresh.close()
    finally:
        unblock_write.set()
        store.close()


@pytest.mark.parametrize("memory_lr", [0.0, 5.0])
def test_single_device_tiered_nvme_training_persists_sparse_updates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, memory_lr: float
) -> None:
    config = _make_engram_config(
        tmp_path,
        baseline_yaml=write_smoke_inputs(tmp_path),
        max_steps=2,
        checkpoint_every=2,
        memory_storage="tiered_nvme",
        memory_io_mode="madvise",
    )
    raw = config.model_dump(mode="json")
    raw["optimizer"]["memory_table_lr_multiplier"] = memory_lr
    config = RunConfig.model_validate(raw)
    original = TieredNVMeEngramStore.step_sparse_adagrad
    original_record = TieredNVMeEngramStore.record_sparse_grad
    updates: list[int] = []
    grad_calls: list[int] = []

    def observe(store, lr, update_index, seed):
        rows = original(store, lr, update_index, seed)
        # The production metric is a nonblocking snapshot; drain the worker
        # here to make the exact expected logged values deterministic.
        store.flush()
        updates.append(rows)
        return rows

    def observe_grad(store, global_ids_cpu, grad_cpu):
        grad_calls.append(global_ids_cpu.numel())
        return original_record(store, global_ids_cpu, grad_cpu)

    monkeypatch.setattr(TieredNVMeEngramStore, "step_sparse_adagrad", observe)
    monkeypatch.setattr(TieredNVMeEngramStore, "record_sparse_grad", observe_grad)
    run_id = train(config)
    assert len(updates) == 2
    run = config.logging.root_dir / run_id
    ckpt = next((run / "checkpoints").glob("step_00000002_*"))
    verified = TieredNVMeEngramStore.verify_checkpoint(ckpt / "engram_nvme_snapshot")
    metrics = metric_series(
        config.logging.root_dir, (run_id,), ("engram_nvme/writeback_rows",)
    )
    assert [row["value"] for row in metrics] == [updates[0], sum(updates)]
    if memory_lr:
        assert min(updates) > 0 and sum(grad_calls) > 0
        assert verified["touched_rows"] > 0
    else:
        assert updates == [0, 0] and not grad_calls
        assert verified["touched_rows"] == 0


@pytest.mark.parametrize("storage_dtype", ["bf16", "fp8_e4m3_rowscale"])
def test_tiered_nvme_training_lookahead_and_exact_resume(
    tmp_path: Path, storage_dtype: str
) -> None:
    baseline_yaml = write_smoke_inputs(tmp_path)

    # Generate a real sizing.json to seed the Zipfian hot cache.
    sample_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        memory_storage="tiered_nvme",
        memory_storage_dtype=storage_dtype,
        nvme_dir=tmp_path / "nvme_sizing",
    )
    setup = EngramSetup.from_config(sample_cfg)
    rng = np.random.default_rng(11)
    sample_tokens = np.clip(
        rng.zipf(1.5, size=2048) - 1, 0, sample_cfg.model.vocab_size - 1
    ).astype(np.int64)
    sizing_report = analyze([sample_tokens], setup, candidates=(31,), hot_rows_limit=16)
    sizing_path = tmp_path / f"sizing_{storage_dtype}.json"
    write_result(sizing_path, sizing_report)

    full_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        max_steps=4,
        checkpoint_every=2,
        memory_storage="tiered_nvme",
        memory_storage_dtype=storage_dtype,
        memory_hot_cache_sizing_path=sizing_path,
        run_root=tmp_path / f"full_{storage_dtype}",
        nvme_dir=tmp_path / f"nvme_full_{storage_dtype}",
    )
    full_id = train(full_cfg)
    full_dir = tmp_path / f"full_{storage_dtype}" / full_id
    step2_ckpt = next((full_dir / "checkpoints").glob("step_00000002_*"))
    manifest = json.loads((step2_ckpt / "manifest.json").read_text())

    # Confirm NVMe tables are NOT in safetensors and ARE in engram_nvme_snapshot/.
    assert "engram_nvme" in manifest
    assert (step2_ckpt / "engram_nvme_snapshot" / "engram_nvme_manifest.json").is_file()
    assert not any(
        "table.weight" in name or "extra_tables." in name
        for name in manifest["weights"]["tensors"]
    )

    resumed_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        max_steps=4,
        checkpoint_every=2,
        memory_storage="tiered_nvme",
        memory_storage_dtype=storage_dtype,
        memory_hot_cache_sizing_path=sizing_path,
        run_root=tmp_path / f"resume_{storage_dtype}",
        nvme_dir=tmp_path / f"nvme_resumed_{storage_dtype}",
    )
    resumed_id = train(resumed_cfg, resume=step2_ckpt)
    resumed_dir = tmp_path / f"resume_{storage_dtype}" / resumed_id
    _assert_bit_exact_final_checkpoint(full_dir, resumed_dir)


def test_tiered_engram_inference_and_frozen_promotion_use_the_named_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    update = TieredNVMeEngramStore.step_sparse_adagrad

    def seed_learned_row(store, lr, update_index, seed):
        if store.sparse_trainable:
            store.record_sparse_grad(torch.tensor([0]), torch.ones(1, store.memory_dim))
        return update(store, lr, update_index, seed)

    monkeypatch.setattr(TieredNVMeEngramStore, "step_sparse_adagrad", seed_learned_row)
    baseline = write_smoke_inputs(tmp_path)
    parent = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline,
        max_steps=2,
        checkpoint_every=1,
        memory_storage="tiered_nvme",
        memory_io_mode="madvise",
        nvme_dir=tmp_path / "parent-nvme",
    )
    train(parent, run_id="parent")
    run = parent.logging.root_dir / "parent"
    checkpoint = next((run / "checkpoints").glob("step_00000001_*"))
    original = TieredNVMeEngramStore.verify_checkpoint(
        checkpoint / "engram_nvme_snapshot"
    )
    assert original["touched_rows"] > 0

    loaded = load_run("parent", parent.logging.root_dir, str(checkpoint), "cpu")
    store = tiered_nvme_store_of(loaded.model)
    assert store is not None and store.nvme_dir != parent.model.memory_nvme_dir
    expected = store.snapshot_checkpoint(tmp_path / "inference-snapshot")
    assert expected["touched_rows"] == original["touched_rows"]
    assert expected["step"] == 0

    child = parent.model_copy(
        update={
            "model": parent.model.model_copy(
                update={"memory_nvme_dir": tmp_path / "child-nvme"}
            ),
            "optimizer": parent.optimizer.model_copy(
                update={"memory_table_lr_multiplier": 0.0}
            ),
        }
    )
    train(child, run_id="child", promote=checkpoint)
    child_checkpoint = parent.logging.root_dir / "child" / "checkpoints"
    promoted = CheckpointManager(child_checkpoint.parent).load(
        child_checkpoint / "latest.json", "promote"
    )
    assert promoted.engram_nvme_snapshot_dir is not None
    actual = TieredNVMeEngramStore.verify_checkpoint(promoted.engram_nvme_snapshot_dir)
    assert actual["sha256"] == expected["sha256"]


def test_tiered_nvme_sharded_zero2_single_hot_cache_and_resume(tmp_path: Path) -> None:
    baseline_yaml = write_smoke_inputs(tmp_path)
    full_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        max_steps=4,
        checkpoint_every=2,
        memory_storage="tiered_nvme",
        memory_storage_dtype="bf16",
        optimizer_name="muon_adamw",
        master_weight_dtype="bf16_sr",
        secondary_devices=(0,),
        parallel_mode="zero2",
        run_root=tmp_path / "sharded_full",
        nvme_dir=tmp_path / "nvme_sharded_full",
    )
    full_id = train(full_cfg)
    full_dir = tmp_path / "sharded_full" / full_id
    step2_ckpt = next((full_dir / "checkpoints").glob("step_00000002_*"))

    resumed_cfg = _make_engram_config(
        tmp_path,
        baseline_yaml=baseline_yaml,
        max_steps=4,
        checkpoint_every=2,
        memory_storage="tiered_nvme",
        memory_storage_dtype="bf16",
        optimizer_name="muon_adamw",
        master_weight_dtype="bf16_sr",
        secondary_devices=(0,),
        parallel_mode="zero2",
        run_root=tmp_path / "sharded_resume",
        nvme_dir=tmp_path / "nvme_sharded_resumed",
    )
    resumed_id = train(resumed_cfg, resume=step2_ckpt)
    resumed_dir = tmp_path / "sharded_resume" / resumed_id
    _assert_bit_exact_final_checkpoint(full_dir, resumed_dir)


def test_40b_tiered_nvme_inspect_memory_and_preflight(tmp_path: Path) -> None:
    """40B-parameter Engram config inspects without allocation and stays inside 84 GiB RAM."""
    base = load_config(Path("configs/smoke_memory_cpu.yaml")).model_dump(mode="json")
    # 2 sites x (2 orders x 8 heads = 16 streams) = 32 tables x ~15,625,003 rows x 80 dim
    # = ~40,000,000,000 Engram parameters!
    sizes = list(engram_table_sizes(15_625_003, 32))
    total_rows = sum(sizes)
    engram_params = total_rows * 80
    assert engram_params >= 40_000_000_000

    base["model"].update(
        vocab_size=32768,
        hidden_dim=1024,
        num_layers=12,
        num_heads=16,
        ffn_dim=2816,
        memory="ngram",
        memory_injection="after_block",
        memory_block_index=None,
        memory_block_indices=[2, 8],
        memory_conv_kernel_size=4,
        memory_ngram_orders=[2, 3],
        memory_hash_heads=8,
        memory_dim=80,
        memory_table_size=sizes[0],
        memory_table_sizes=sizes,
        memory_storage="tiered_nvme",
        memory_storage_dtype="fp8_e4m3_rowscale",
        memory_nvme_dir=str(tmp_path / "nvme40b"),
        memory_hot_cache_gib=16.0,
        memory_io_mode="o_direct",
    )
    base["training"].update(
        max_steps=1000,
        max_tokens=10_000_000,
        gradient_accumulation=4,
    )
    base["optimizer"] = {
        "name": "muon_adamw",
        "peak": 3e-4,
        "floor": 3e-5,
        "warmup_steps": 100,
        "weight_decay": 0.01,
        "memory_table_optimizer": "sparse_row_adagrad",
    }
    base["runtime"].update(
        backend="xpu",
        precision="bf16",
        master_weight_dtype="bf16_sr",
        secondary_device_indices=[1, 2, 3],
        parallel={"mode": "zero2"},
    )
    cfg = RunConfig.model_validate(base)
    inv = parameter_inventory(cfg)
    assert inv.memory_table == engram_params
    assert inv.total > 40_000_000_000

    report = inspection_report(cfg)
    assert report["memory_storage"] == "tiered_nvme"
    assert report["memory_storage_dtype"] == "fp8_e4m3_rowscale"
    # FP8 rowscale NVMe footprint: 40B * 1B + 500M * 2B scale + 500M * 4B Adagrad = ~40.05 GiB.
    expected_nvme = engram_params + total_rows * 2 + total_rows * 4
    assert report["engram_nvme_bytes"] == expected_nvme
    assert 38 * 1024**3 <= report["engram_nvme_bytes"] <= 43 * 1024**3

    xpu_runtime = RuntimeInfo(
        engine="pytorch",
        backend="xpu",
        torch_device="xpu",
        device_index=0,
        device_name="Intel Arc Pro B70",
        physical_device_id=None,
        framework_version="2.10.0",
        runtime_version=None,
        driver_version=None,
        os="linux",
        system_total_bytes=84 * 1024**3,
        system_available_bytes=72 * 1024**3,
        device_total_bytes=32 * 1024**3,
        device_free_bytes=30 * 1024**3,
        device_recommended_bytes=None,
        measurement_source="test",
        measured_at="2026-11-28T00:00:00Z",
        precision_capabilities=("bf16", "fp32"),
    )
    est = estimate_memory(cfg, xpu_runtime, inv)
    # 0 GPU table/gradient/moment bytes for the 40B NVMe tables!
    dense_params = inv.total - engram_params
    assert est.resident_weights_bytes == dense_params * 2
    assert est.optimizer_bytes < 4 * 1024**3
    assert est.nvme_engram_bytes == expected_nvme
    # Strictly bounded host RAM: 16 GiB hot cache + ~62.5 MiB bitmap << 84 GiB!
    expected_bitmap = (total_rows + 7) // 8
    assert est.host_engram_cache_bytes == 16 * 1024**3 + expected_bitmap
    assert est.host_engram_cache_bytes < 17 * 1024**3

    # Also verify preflight _tiered_nvme_check runs cleanly and reports exact figures.
    from klab.preflight import _tiered_nvme_check

    check = _tiered_nvme_check(SimpleNamespace(config=cfg))
    assert check is not None
    assert check["evidence"]["nvme_required_bytes"] == expected_nvme
    assert (
        check["evidence"]["host_cache_and_bitmap_bytes"] == est.host_engram_cache_bytes
    )

    # Verify validate_offload_headroom charges <=32 MiB NVMe stream buffer, NOT 2 * 40 GiB.
    headroom = validate_offload_headroom(cfg, xpu_runtime, est)
    assert headroom is not None
    assert headroom["checkpoint_staging_bytes"] < 6 * 1024**3

    # Verify named_tensor_inventory marks tiered_nvme tables with offloaded_storage.
    tensors = named_tensor_inventory(
        cfg.model, cfg.attention, sparse_engram=cfg.uses_sparse_engram
    )
    assert tensors["memory.table.weight"].offloaded_storage == "tiered_nvme"
    assert tensors["memory.table.weight"].dtype == "float8_e4m3fn"
    assert tensors["memory.table.weight"].sparse_row_adagrad is True
    assert not sparse_device_engram_tables(torch.nn.Linear(2, 2))


def test_tiered_answer_observation_counts_checkpoint_scoped_activity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    import sys

    from klab.cli.main import main
    from klab.evaluation.answers import read_answers, score_answers
    from klab.evaluation.inference import write_inference_result

    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    config = _make_engram_config(
        tmp_path,
        baseline_yaml=write_smoke_inputs(tmp_path),
        max_steps=2,
        checkpoint_every=1,
        memory_storage="tiered_nvme",
        memory_io_mode="madvise",
        memory_hot_cache_gib=1e-9,
    )
    config = config.model_copy(
        update={"model": config.model.model_copy(update={"max_seq_len": 128})}
    )
    run_id = train(config)
    run = config.logging.root_dir / run_id
    checkpoint = next((run / "checkpoints").glob("step_00000001_*"))
    loaded = load_run(run_id, config.logging.root_dir, str(checkpoint), "cpu")
    store = tiered_nvme_store_of(loaded.model)
    assert store is not None and store.max_hot_rows == 1
    try:
        panel_path = tmp_path / "panel.json"
        panel_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "name": "tiered telemetry",
                    "capability_panel": True,
                    "max_new_tokens": 2,
                    "items": [
                        {
                            "id": "lookup",
                            "category": "knowledge.recall",
                            "prompt": "Name the eighth day and third month.",
                            "kind": "integer",
                            "accepted": ["8"],
                        }
                    ],
                }
            )
        )
        panel, digest = read_answers(panel_path)
        plain = score_answers(loaded, panel, digest)
        before = store.cache_activity_snapshot()
        assert before["hot_cache_evictions"] > 0
        assert store.weights_file.write_bytes > 0  # checkpoint hydration happened
        instrumented = score_answers(loaded, panel, digest, engram_telemetry=True)
        after = store.cache_activity_snapshot()
        telemetry = instrumented["answers"].pop("engram_telemetry")
        assert instrumented == plain
        assert telemetry["evictions"]["rows"] > 0
        assert (
            telemetry["evictions"]["rows"]
            == after["hot_cache_evictions"] - before["hot_cache_evictions"]
        )
        assert telemetry["evictions"]["dirty_rows"] == 0
        assert telemetry["tiered_cache"]["writeback_rows"] == 0
        assert telemetry["tiered_cache"]["write_bytes"] == 0
        assert telemetry["tiered_cache"]["adagrad_write_bytes"] == 0
        bypass = score_answers(
            loaded, panel, digest, engram_off=True, engram_telemetry=True
        )["answers"]["engram_telemetry"]
        assert bypass["lookup_calls"] == 0
        assert bypass["evictions"] == {"available": True, "rows": 0, "dirty_rows": 0}
        assert bypass["tiered_cache"]["cache_misses"] == 0
        assert not telemetry["lookup_latency"]["available"]
        assert not bypass["lookup_latency"]["available"]

        monkeypatch.setattr(
            sys,
            "argv",
            [
                "klab",
                "eval",
                run_id,
                "--runs-dir",
                str(config.logging.root_dir),
                "--checkpoint",
                checkpoint.name,
                "--answers",
                str(panel_path),
                "--engram-lookup-latency",
            ],
        )
        capsys.readouterr()
        main()
        cli = json.loads(capsys.readouterr().out)
        expected = json.loads(Path(cli["output"]).read_text())
        timing = expected["answers"].pop("engram_telemetry")["lookup_latency"]
        assert timing["available"] and timing["backend"] == "cpu"
        assert timing["scope"] == "tiered host cache/backing-store fetch"
        assert 0 < timing["sample_count"] <= timing["eligible_lookup_calls"]
        assert 0 < timing["p50_ns"] <= timing["p95_ns"]
        assert expected["answers"] == plain["answers"]
        assert (
            expected["identity"]["checkpoint_sha256"]
            == plain["identity"]["checkpoint_sha256"]
        )
        eval_argv = list(sys.argv)
        tool_file = tmp_path / "lookup.json"
        tool_file.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "kind": "local_exact_integer_lookup",
                    "requests": {"lookup": "day"},
                    "records": {"day": 8},
                }
            )
        )
        monkeypatch.setattr(
            sys, "argv", [*eval_argv, "--answer-local-lookup", str(tool_file)]
        )
        main()
        assisted = json.loads(capsys.readouterr().out)
        assert assisted["answers"]["evaluation_mode"] == "tool_assisted_answer"
        assisted_telemetry = assisted["answers"]["engram_telemetry"]
        assert assisted_telemetry["lookup_latency"]["available"]

        bypass_only = score_answers(loaded, panel, digest, engram_off=True)
        bypass_result = write_inference_result(run, "answers", bypass_only)
        receipt_common = {
            "run_id": run_id,
            "seed": config.seed,
            "checkpoint": checkpoint.name,
            "checkpoint_sha256": loaded.identity["checkpoint_sha256"],
        }
        declaration = tmp_path / "comparison.json"
        declaration.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "panel_sha256": digest,
                    "minimum_delta": 0.0,
                    "baseline": {
                        "name": "bypassed",
                        "lexical_engram": "bypassed",
                        "receipts": [
                            {
                                **receipt_common,
                                "result_sha256": bypass_result.stem.removeprefix(
                                    "answers-"
                                ),
                            }
                        ],
                    },
                    "candidate": {
                        "name": "enabled",
                        "lexical_engram": "enabled",
                        "receipts": [
                            {
                                **receipt_common,
                                "result_sha256": Path(cli["output"]).stem.removeprefix(
                                    "answers-"
                                ),
                                "observations": [
                                    {
                                        "kind": "tool_assisted_answer",
                                        "result_sha256": Path(
                                            assisted["output"]
                                        ).stem.removeprefix("answers-"),
                                        "suite_sha256": digest,
                                        "split": "development",
                                        "lookup_path": tool_file.name,
                                        "lookup_sha256": assisted["answers"][
                                            "tool_execution"
                                        ]["source_sha256"],
                                    }
                                ],
                            }
                        ],
                    },
                }
            )
        )
        output = tmp_path / "pairs.json"
        monkeypatch.setattr(
            sys,
            "argv",
            [
                "klab",
                "answer-pairs",
                str(declaration),
                "--panel",
                str(panel_path),
                "--runs-dir",
                str(config.logging.root_dir),
                "--output",
                str(output),
            ],
        )
        main()
        paired = json.loads(capsys.readouterr().out)
        assert paired == json.loads(output.read_text())
        baseline, candidate = paired["rows"]
        assert not baseline["engram_telemetry"]["available"]
        assert baseline["phase_lineage"]["continuation_kind"] == "FRESH"
        assert not baseline["phase_lineage"]["staging"]["available"]
        assert candidate["engram_telemetry"] == cli["answers"]["engram_telemetry"]
        tool = candidate["observations"][0]
        assert tool["evaluation_mode"] == "tool_assisted_answer"
        assert tool["engram_telemetry"] == assisted_telemetry
        assert tool["engram_telemetry"]["evictions"]["rows"] > 0
        assert tool["engram_telemetry"]["tiered_cache"]["writeback_rows"] == 0
        assert paired["summary"]["overall"]["lower_bound_meets_threshold"] is None
    finally:
        store.close()
