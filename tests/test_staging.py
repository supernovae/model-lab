from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from test_training import config as training_config
from test_training import equal

import klab.staging as staging_module
from klab.config.models import RunConfig
from klab.data.packing import prepare_data
from klab.data.tokenizer import load_tokenizer
from klab.experiments.artifacts import Artifact, verify_artifact
from klab.resource_envelope import ResourceEnvelope
from klab.staging import _read_sealed, stage
from klab.training import manifest as manifest_module
from klab.training.checkpoints import CheckpointManager
from klab.training.manifest import read_manifest
from klab.training.stages import ExperimentStage, StageHistory
from klab.training.trainer import train

FIXTURES = Path(__file__).with_name("fixtures")


def _config(root: Path, *, retention: bool = False) -> RunConfig:
    base = training_config(root)
    config = base.model_copy(
        update={
            "training": base.training.model_copy(
                update={
                    "micro_batch_size": 1,
                    "max_steps": 3,
                    "max_tokens": 48,
                }
            ),
            "optimizer": base.optimizer.model_copy(update={"warmup_steps": 1}),
            "checkpoint": base.checkpoint.model_copy(update={"every_steps": 2}),
            # A sparse log cadence must not starve the pilot of per-update rows.
            "logging": base.logging.model_copy(update={"every_steps": 20}),
            "staging": base.staging.model_copy(
                update={"smoke_steps": 2, "warmup_steps": 3}
            ),
        }
    )

    if retention:
        payload = config.model_dump(mode="json")
        payload["checkpoint"].update(
            keep_periodic=False,
            retention={
                "milestones": [
                    {"name": "early", "step": 1, "committed_targets": 16},
                    {"name": "full", "step": 3, "committed_targets": 48},
                ],
                "terminal_step": 3,
                "terminal_targets": 48,
                "max_generations": 6,
                "max_generation_bytes": 10_000_000,
                "max_retained_bytes": 60_000_000,
                "max_peak_bytes": 70_000_000,
                "reserve_free_bytes": 0,
            },
        )
        config = RunConfig.model_validate(payload)
    return config


@pytest.mark.parametrize("matched", [False, True])
@pytest.mark.parametrize("retention", [False, True])
def test_pilot_retention_is_isolated_from_full_run(
    tmp_path: Path, retention: bool, matched: bool
) -> None:
    purpose = "warmup"  # smoke and warmup derive through the same path
    config = _config(tmp_path, retention=retention)
    dataset = None
    if matched:
        import numpy as np

        from klab.data.story_packing import MatchedStoryDataset

        dataset = MatchedStoryDataset(
            np.array([1, 2, 0, 3, 0], dtype=np.int32),
            config.training.seq_len,
            0,
            layout="story",
            targets_per_update=1,
        )
        payload = config.model_dump(mode="json")
        payload["training"]["matched_stories"] = {
            "layout": "story",
            "targets_per_update": 1,
        }
        payload["training"]["max_tokens"] = dataset.targets_for_updates(3)
        if retention:
            keep = payload["checkpoint"]["retention"]
            keep["terminal_targets"] = dataset.targets_for_updates(3)
            for milestone in keep["milestones"]:
                milestone["committed_targets"] = dataset.targets_for_updates(
                    milestone["step"]
                )
        config = RunConfig.model_validate(payload)
    original = config.model_dump(mode="json")
    pilot = staging_module.pilot_config(
        config, purpose, tmp_path / "stage", matched_dataset=dataset
    )
    assert pilot.training.max_steps == getattr(config.staging, f"{purpose}_steps")
    assert pilot.training.max_tokens == (
        dataset.targets_for_updates(pilot.training.max_steps)
        if dataset is not None
        else pilot.training.max_steps
        * pilot.training.micro_batch_size
        * pilot.training.gradient_accumulation
        * pilot.training.seq_len
    )
    if retention:
        expected = dict(original["checkpoint"]["retention"])
        expected.update(
            milestones=[],
            terminal_step=pilot.training.max_steps,
            terminal_targets=pilot.training.max_tokens,
        )
        assert pilot.checkpoint.retention.model_dump(mode="json") == expected
        invalid = pilot.model_dump(mode="json")
        invalid["checkpoint"]["retention"]["terminal_step"] += 1
        with pytest.raises(ValueError, match="retention terminal boundary"):
            RunConfig.model_validate(invalid)
    else:
        assert pilot.checkpoint.retention is None
    assert config.model_dump(mode="json") == original
    assert RunConfig.model_validate(original) == config


@pytest.mark.parametrize("lr_schedule", ["wsd", "cosine"])
def test_pilot_config_clamps_wsd_and_stable_steps(
    tmp_path: Path, lr_schedule: str
) -> None:
    config = _config(tmp_path, retention=False)
    payload = config.model_dump(mode="json")
    payload["training"].update(
        max_steps=100,
        max_tokens=100
        * payload["training"]["micro_batch_size"]
        * payload["training"]["gradient_accumulation"]
        * payload["training"]["seq_len"],
        stable_steps=70,
    )
    payload["optimizer"].update(lr_schedule=lr_schedule, warmup_steps=10)
    if lr_schedule == "wsd":
        payload["optimizer"]["wsd_decay_steps"] = 20
    wsd_cfg = RunConfig.model_validate(payload)
    for purpose in ("smoke", "warmup"):
        pilot = staging_module.pilot_config(wsd_cfg, purpose, tmp_path / "stage")
        assert pilot.training.max_steps == getattr(wsd_cfg.staging, f"{purpose}_steps")


def test_warmup_pilots_are_isolated_and_bundle_is_self_contained(
    tmp_path: Path,
) -> None:
    # Retention exercises the ordinary bundle path plus pilot retention.
    config = _config(tmp_path, retention=True)
    bundle_root = stage(config, tmp_path / "stage", through="warmup")
    bundle = _read_sealed(bundle_root / "bundle.json")

    direct_id = train(config, run_id="direct")
    direct_manifest = read_manifest(
        config.logging.root_dir / direct_id / "manifest.json"
    )
    direct_progress = json.loads(
        (config.logging.root_dir / direct_id / "progress.json").read_text(
            encoding="utf-8"
        )
    )
    assert direct_manifest["stage_bundle_sha256"] is None
    assert direct_manifest["pilot_reports"] == []
    assert "sha256" not in direct_manifest
    assert {record["stage"] for record in direct_progress["stages"]}.isdisjoint(
        {"SMOKE_TEST", "WARMUP"}
    )

    moved_tokenizer = tmp_path / "moved-tokenizer.json"
    shutil.move(config.tokenizer.path, moved_tokenizer)
    moved_cache = tmp_path / "moved-cache"
    shutil.move(config.dataset.cache_dir, moved_cache)
    assert not config.tokenizer.path.exists()
    assert not config.dataset.cache_dir.exists()

    bundled_id = train(config, run_id="bundled", stage_bundle=bundle_root)
    bundled_manifest = read_manifest(
        config.logging.root_dir / bundled_id / "manifest.json"
    )
    assert bundled_manifest["stage_bundle_sha256"] == bundle["sha256"]
    assert [report["purpose"] for report in bundled_manifest["pilot_reports"]] == [
        "smoke",
        "warmup",
    ]
    assert (config.logging.root_dir / bundled_id / "tokenizer.json").is_file()
    assert (config.logging.root_dir / bundled_id / "data" / "train.npy").is_file()

    direct = CheckpointManager(config.logging.root_dir / direct_id).load(
        config.logging.root_dir / direct_id / "checkpoints/latest.json"
    )
    bundled = CheckpointManager(config.logging.root_dir / bundled_id).load(
        config.logging.root_dir / bundled_id / "checkpoints/latest.json"
    )
    assert (direct.step, direct.tokens_seen, direct.cursor) == (
        bundled.step,
        bundled.tokens_seen,
        bundled.cursor,
    )
    equal(direct.model, bundled.model)
    equal(direct.optimizer, bundled.optimizer)
    equal(direct.rng, bundled.rng)


def test_a_child_stage_runs_its_pilots_from_the_parent_its_config_names(
    tmp_path: Path,
) -> None:
    parent = _config(tmp_path)
    train(parent, run_id="parent")
    settings = parent.model_dump(mode="python")
    settings["training"]["parent_checkpoint"] = parent.logging.root_dir / "parent"
    settings["model"]["max_seq_len"] = 64
    settings["attention"]["rope_base"] = 50000.0
    child = RunConfig.model_validate(settings)

    bundle_root = stage(child, tmp_path / "stage", through="warmup")
    bundle = _read_sealed(bundle_root / "bundle.json")
    for report in bundle["pilot_reports"]:
        pilot = read_manifest(
            bundle_root
            / "pilots"
            / report["purpose"]
            / report["run_id"]
            / "manifest.json"
        )
        assert pilot["continuation_kind"] == "PROMOTED"
        assert pilot["parent_run_id"] == "parent"

    run_id = train(child, run_id="child", stage_bundle=bundle_root)
    manifest = read_manifest(child.logging.root_dir / run_id / "manifest.json")
    assert manifest["continuation_kind"] == "PROMOTED"
    assert [report["purpose"] for report in manifest["pilot_reports"]] == [
        "smoke",
        "warmup",
    ]


def test_resource_envelope_rejects_stage_and_train_before_creating_output(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    envelope = ResourceEnvelope(resource_envelope_version=1, min_disk_bytes=1 << 62)
    stage_root = tmp_path / "unused-stage" / "bundle"
    with pytest.raises(ValueError, match="min_disk_bytes"):
        stage(config, stage_root, through="validate", resource_envelope=envelope)
    assert not stage_root.parent.exists()

    run = config.logging.root_dir / "never-started"
    with pytest.raises(ValueError, match="min_disk_bytes"):
        train(config, run_id=run.name, resource_envelope=envelope)
    assert not run.exists()
    assert not config.dataset.cache_dir.exists()


def test_tampered_stage_bundle_rejects_before_run_creation(tmp_path: Path) -> None:
    config = _config(tmp_path)
    bundle_root = stage(config, tmp_path / "stage", through="validate")
    asset = bundle_root / "assets" / "tokenizer.json"
    asset.write_bytes(asset.read_bytes() + b"tampered")

    with pytest.raises(ValueError):
        train(config, run_id="rejected", stage_bundle=bundle_root)

    assert not (config.logging.root_dir / "rejected").exists()


def test_bundle_inventory_hashes_prepared_arrays_once_per_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    bundle = stage(config, tmp_path / "stage", through="validate")
    original = manifest_module.sha256_file
    hashed: list[Path] = []

    def count(path: Path) -> str:
        hashed.append(Path(path))
        return original(path)

    monkeypatch.setattr(manifest_module, "sha256_file", count)
    for attempt in range(2):
        staging_module.verify_stage_bundle(bundle, config)
        arrays = [
            path.name
            for path in hashed
            if path.parent == bundle / "assets" / "data" and path.suffix == ".npy"
        ]
        assert sorted(arrays) == sorted(["train.npy", "validation.npy"] * (attempt + 1))
    train_path = bundle / "assets" / "data" / "train.npy"
    content = bytearray(train_path.read_bytes())
    content[-1] ^= 1
    train_path.write_bytes(content)
    with pytest.raises(ValueError, match="digest mismatch"):
        staging_module.verify_stage_bundle(bundle, config)


def test_matched_pilot_hashes_staged_arrays_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from klab.config.models import MatchedStoryConfig
    from klab.data.story_packing import MatchedStoryDataset

    base = _config(tmp_path)
    tokenizer = load_tokenizer(base.tokenizer.path)
    plan = MatchedStoryDataset(
        prepare_data(base, tokenizer).train,
        base.training.seq_len,
        tokenizer.token_to_id("<eos>"),
        layout="contiguous",
        targets_per_update=1,
    )
    config = base.model_copy(
        update={
            "training": base.training.model_copy(
                update={
                    "matched_stories": MatchedStoryConfig(
                        layout="contiguous", targets_per_update=1
                    ),
                    "micro_batch_size": 16,
                    "max_steps": 3,
                    "max_tokens": plan.targets_for_updates(3),
                }
            )
        }
    )
    bundle = stage(config, tmp_path / "stage", through="validate")
    original = manifest_module.sha256_file
    hashed: list[Path] = []

    def count(path: Path) -> str:
        hashed.append(Path(path))
        return original(path)

    monkeypatch.setattr(manifest_module, "sha256_file", count)
    seals: dict = {}
    pilot = staging_module.pilot_config(config, "smoke", bundle, _proofs=seals)
    staging_module.verify_stage_bundle(bundle, pilot, purpose="smoke", _seals=seals)
    arrays = [
        path.name
        for path in hashed
        if path.parent == bundle / "assets" / "data" and path.suffix == ".npy"
    ]
    assert sorted(arrays) == ["train.npy", "validation.npy"]


def test_prepared_inputs_inventory_hashes_arrays_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    root = staging_module.materialize_prepared_inputs(
        config, tmp_path / "prepared-inputs"
    )
    original = manifest_module.sha256_file
    hashed: list[Path] = []

    def count(path: Path) -> str:
        hashed.append(Path(path))
        return original(path)

    monkeypatch.setattr(manifest_module, "sha256_file", count)
    staging_module.verify_prepared_inputs(root, config)
    assert sorted(
        path.name
        for path in hashed
        if path.parent == root / "assets" / "data" and path.suffix == ".npy"
    ) == ["train.npy", "validation.npy"]


def test_prepared_artifact_memo_is_per_operation_and_fingerprint_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    prepared = prepare_data(config, load_tokenizer(config.tokenizer.path))
    manifest = json.loads((prepared.root / "manifest.json").read_text())
    artifact = Artifact(
        kind="prepared_data",
        version=1,
        producer="klab",
        identifier=manifest["settings_sha256"],
        sha256=manifest["manifest_sha256"],
        path=str(prepared.root),
    )
    original = manifest_module.sha256_file
    hashed: list[Path] = []

    def count(path: Path) -> str:
        hashed.append(Path(path))
        return original(path)

    monkeypatch.setattr(manifest_module, "sha256_file", count)
    source = tmp_path / "plan.yaml"
    memo: dict[tuple[object, ...], dict[str, object]] = {}
    verify_artifact(artifact, source, memo=memo)
    verify_artifact(artifact, source, memo=memo)
    arrays = [
        path
        for path in hashed
        if path.parent == prepared.root and path.suffix == ".npy"
    ]
    assert sorted(path.name for path in arrays) == ["train.npy", "validation.npy"]
    verify_artifact(artifact, source, memo={})
    arrays = [
        path
        for path in hashed
        if path.parent == prepared.root and path.suffix == ".npy"
    ]
    assert sorted(path.name for path in arrays) == [
        "train.npy",
        "train.npy",
        "validation.npy",
        "validation.npy",
    ]
    array = prepared.root / "train.npy"
    content = bytearray(array.read_bytes())
    content[-1] ^= 1
    array.write_bytes(content)
    with pytest.raises(ValueError, match="digest mismatch"):
        verify_artifact(artifact, source, memo=memo)


def test_inspect_needs_no_assets_but_failed_preflight_is_not_resumable(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    missing = config.model_copy(
        update={
            "tokenizer": config.tokenizer.model_copy(
                update={"path": tmp_path / "missing.json"}
            )
        }
    )
    inspected = stage(missing, tmp_path / "inspect-only", through="inspect")
    report = _read_sealed(inspected / "stage.json")
    assert report["status"] == "complete"
    assert not (inspected / "assets").exists()

    failed_root = tmp_path / "failed-validate"
    with pytest.raises(Exception, match="missing.json"):
        stage(missing, failed_root, through="validate")

    failed = _read_sealed(failed_root / "stage.json")
    assert failed["status"] == "failed"
    assert not (failed_root / "bundle.json").exists()
    assert {record["stage"] for record in failed["stages"]} == {
        "CONFIGURED",
        "INSPECTED",
        "VALIDATED",
        "FAILED",
    }
    assert all(record["status"] != "resumable" for record in failed["stages"])


def test_over_budget_staging_writes_proposal_without_mutating_config(
    tmp_path: Path,
) -> None:
    config = _config(tmp_path)
    constrained = config.model_copy(
        update={
            "runtime": config.runtime.model_copy(
                update={
                    "memory": config.runtime.memory.model_copy(
                        update={"budget_bytes": 1}
                    )
                }
            )
        }
    )
    before = constrained.model_dump(mode="json")
    output = tmp_path / "over-budget"

    with pytest.raises(MemoryError, match="exceeds the explicit safe ceiling"):
        stage(constrained, output, through="validate")

    assert constrained.model_dump(mode="json") == before
    assert (output / "proposal.yaml").is_file()
    assert _read_sealed(output / "stage.json")["status"] == "failed"
    assert not (output / "bundle.json").exists()


def test_stage_history_allows_repeated_evaluation_checkpoint_boundaries() -> None:
    history = StageHistory()
    for stage_name, step, tokens in (
        (ExperimentStage.CONFIGURED, 0, 0),
        (ExperimentStage.INSPECTED, 0, 0),
        (ExperimentStage.VALIDATED, 0, 0),
        (ExperimentStage.TRAINING, 0, 0),
        (ExperimentStage.EVALUATING, 1, 16),
        (ExperimentStage.CHECKPOINTED, 1, 16),
        (ExperimentStage.TRAINING, 1, 16),
        (ExperimentStage.CHECKPOINTED, 2, 32),
        (ExperimentStage.TRAINING, 2, 32),
        (ExperimentStage.EVALUATING, 3, 48),
        (ExperimentStage.CHECKPOINTED, 3, 48),
        (ExperimentStage.COMPLETE, 3, 48),
    ):
        history.start(stage_name, step=step, tokens_seen=tokens)
        history.finish(step=step, tokens_seen=tokens)

    assert [record.stage for record in history.records].count(
        ExperimentStage.CHECKPOINTED
    ) == 3
    assert history.records[-1].stage is ExperimentStage.COMPLETE


def test_stage_history_rejects_backward_counters_and_terminal_reentry() -> None:
    history = StageHistory()
    for stage_name, step, tokens in (
        (ExperimentStage.CONFIGURED, 0, 0),
        (ExperimentStage.INSPECTED, 0, 0),
        (ExperimentStage.VALIDATED, 0, 0),
        (ExperimentStage.TRAINING, 2, 32),
    ):
        history.start(stage_name, step=step, tokens_seen=tokens)
        history.finish(step=step, tokens_seen=tokens)

    with pytest.raises(ValueError, match="counters cannot move backward"):
        history.start(ExperimentStage.CHECKPOINTED, step=1, tokens_seen=32)

    history.start(ExperimentStage.FAILED, step=2, tokens_seen=32)
    history.finish("failed", step=2, tokens_seen=32)
    with pytest.raises(ValueError, match="illegal stage transition"):
        history.start(ExperimentStage.TRAINING, step=2, tokens_seen=32)


@pytest.mark.parametrize(
    ("fixture_name", "supported"),
    [
        ("runtime_stage_wire_v1.json", True),
        ("runtime_stage_wire_v2.json", False),
    ],
)
def test_stage_wire_version_compatibility(
    fixture_name: str, supported: bool, tmp_path: Path
) -> None:
    wire = tmp_path / "bundle.json"
    shutil.copy2(FIXTURES / fixture_name, wire)

    if supported:
        sealed = _read_sealed(wire)
        assert sealed["format_version"] == 1
        assert sealed["status"] == "complete"
    else:
        with pytest.raises(ValueError, match="unsupported stage bundle version"):
            _read_sealed(wire)


def test_stage_reuses_its_published_arrays_without_rehashing(tmp_path, monkeypatch):
    from klab.verification_proofs import verification_options

    config = _config(tmp_path)
    options = verification_options(tmp_path)
    original = prepare_data(config, load_tokenizer(config.tokenizer.path))
    source = original.root / "train.npy"
    hash_file = manifest_module.sha256_file
    before = hash_file(source)
    reads = []

    def observe(path, *args, **kwargs):
        if path.suffix == ".npy" and "assets" in path.parts:
            reads.append(path)
        return hash_file(path, *args, **kwargs)

    monkeypatch.setattr(manifest_module, "sha256_file", observe)
    published = stage(config, tmp_path / "stage", through="validate", **options)
    trained = published / "assets/data/train.npy"
    assert trained.stat().st_ino != source.stat().st_ino
    assert trained.stat().st_nlink == 1
    assert not (published / "prepared").exists()
    staging_module.verify_prepared_inputs(published, config, **options)
    staging_module.verify_stage_bundle(published, config, **options)
    assert stage(config, published, through="validate", **options) == published
    assert reads == []

    # A cold reopen hashes both arrays once even though both manifests name them.
    stage(
        config,
        published,
        through="validate",
        **verification_options(tmp_path, cold=True),
    )
    assert sorted(path.name for path in reads) == ["train.npy", "validation.npy"]

    replacement = tmp_path / "altered.npy"
    content = bytearray(trained.read_bytes())
    content[-1] ^= 1
    replacement.write_bytes(content)
    replacement.replace(trained)
    assert hash_file(source) == before
    with pytest.raises(ValueError, match="digest mismatch"):
        staging_module.verify_stage_bundle(published, config, **options)


@pytest.mark.parametrize("operation", ["stage", "materialize"])
def test_owned_directory_publication_never_replaces_a_late_destination(
    tmp_path: Path, monkeypatch, operation: str
) -> None:
    config = _config(tmp_path)
    destination = tmp_path / "contended"
    publish = staging_module._publish_prepared_directory

    def competing_destination(source, target):
        if target == destination:
            target.mkdir()
            (target / "owner.txt").write_bytes(b"competing transaction")
        return publish(source, target)

    monkeypatch.setattr(
        staging_module, "_publish_prepared_directory", competing_destination
    )
    if operation == "stage":
        with pytest.raises(FileExistsError):
            stage(config, destination, through="validate")
    else:
        with pytest.raises(FileExistsError):
            staging_module.materialize_prepared_inputs(config, destination)
    assert (destination / "owner.txt").read_bytes() == b"competing transaction"
    assert sorted(path.name for path in destination.iterdir()) == ["owner.txt"]


@pytest.mark.parametrize(
    ("layout", "verification_mode"),
    [("contiguous", "cold"), ("story", "verified_reuse")],
)
def test_matched_story_pilots_complete_under_native_supervision(
    tmp_path: Path, layout: str, verification_mode: str, monkeypatch
) -> None:
    from klab.config.models import MatchedStoryConfig
    from klab.data.story_packing import MatchedStoryDataset
    from klab.training.pilot_deadline import PilotDeadlineState, PurposeDeadlines
    from klab.verification_proofs import verification_options

    base = _config(tmp_path)
    tokenizer = load_tokenizer(base.tokenizer.path)
    prepared = prepare_data(base, tokenizer)
    plan = MatchedStoryDataset(
        prepared.train,
        base.training.seq_len,
        tokenizer.token_to_id("<eos>"),
        layout=layout,
        targets_per_update=1,
    )
    config = base.model_copy(
        update={
            "training": base.training.model_copy(
                update={
                    "matched_stories": MatchedStoryConfig(
                        layout=layout, targets_per_update=1
                    ),
                    "micro_batch_size": 16,
                    "max_steps": 3,
                    "max_tokens": plan.targets_for_updates(3),
                }
            )
        }
    )
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "verification-config"))
    options = verification_options(tmp_path, cold=verification_mode == "cold")
    assert options["verification_mode"] == verification_mode
    template = staging_module.materialize_prepared_inputs(
        config, tmp_path / "input-template", **options
    )
    # Author a separate tiny-corpus fixture with one sparse auxiliary asset at
    # the real 64 MiB hash-progress threshold. No training array is enlarged,
    # no emitted event is mocked, and the original sealed inputs stay intact.
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    shutil.copytree(template / "assets", inputs / "assets")
    with (inputs / "assets" / "hash-progress-fixture.bin").open("wb") as handle:
        handle.truncate(64 * 1024 * 1024)
    payload = _read_sealed(template / "inputs.json")
    payload.pop("sha256")
    payload["artifacts"] = staging_module._inventory(inputs / "assets")
    staging_module._seal(inputs / "inputs.json", payload)
    # Use only the frozen bundle: neither derivation nor trainer may fall back
    # to mutable caller-owned tokenizer/cache paths.
    config.tokenizer.path.unlink()
    shutil.rmtree(config.dataset.cache_dir)
    root = stage(
        config, tmp_path / "stage", through="warmup", prepared_inputs=inputs, **options
    )
    for purpose in ("smoke", "warmup"):
        steps = getattr(config.staging, f"{purpose}_steps")
        expected_targets = plan.targets_for_updates(steps)
        assert expected_targets != steps * 16 * config.training.seq_len
        directory = root / "pilots" / purpose
        report = _read_sealed(directory / "report.json")
        assert report["step"] == report["timed_updates"] == steps
        assert report["tokens_seen"] == expected_targets
        assert report["derived_config"]["training"]["max_tokens"] == expected_targets
        assert (
            sum(row["targets"] for row in report["update_observations"])
            == expected_targets
        )
        assert report["checkpoint_reload"] == "verified_full_state_and_finite_forward"

        supervision = _read_sealed(directory / "supervisor-completion.json")
        assert supervision["status"] == "COMPLETE"
        assert supervision["returncode"] == 0
        assert supervision["reason"] is None
        assert supervision["completed_steps"] == steps
        assert supervision["completed_targets"] == expected_targets
        state = PilotDeadlineState(
            PurposeDeadlines.model_validate(supervision["effective_deadlines"]),
            expected_steps=steps,
        )
        events = [
            json.loads(line)
            for line in (directory / supervision["events_ref"]).read_text().splitlines()
        ]
        nested_verification = False
        verification_counters = 0
        for record in events:
            if record["kind"] != "progress":
                continue
            event = record["event"]
            if (event["kind"], event["phase"], state.current_phase) == (
                "start",
                "stage_bundle_verification",
                "input_validation",
            ):
                nested_verification = True
            if (
                event["kind"] == "progress"
                and event["phase"] == "stage_bundle_verification"
            ):
                verification_counters += 1
            state.observe(event)
        assert nested_verification
        assert state.finished and not state.phases
        assert state.completed_steps == steps
        assert state.completed_targets == expected_targets
        if verification_mode == "cold":
            assert verification_counters > 0


def test_prepared_inputs_follow_only_the_modules_that_decide_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = _config(tmp_path)
    work = tmp_path / "work"
    first = stage(config, tmp_path / "first", through="validate")
    assert staging_module.find_prepared_inputs(work, config) is None
    staging_module.record_prepared_inputs(work, config, first)
    changed = config.model_copy(
        update={
            "training": config.training.model_copy(
                update={"max_tokens": config.training.max_tokens + 1}
            )
        }
    )
    assert staging_module.find_prepared_inputs(work, changed) is None

    # When a run checkpoints, logs and evaluates, and how it executes an update, do
    # not change the prepared bytes: such an edit reuses the bundle both ways.
    cadence = config.model_copy(
        update={
            "checkpoint": config.checkpoint.model_copy(update={"every_minutes": 7.0}),
            "logging": config.logging.model_copy(update={"every_steps": 3}),
            "evaluation": config.evaluation.model_copy(update={"every_steps": 5}),
            "runtime": config.runtime.model_copy(
                update={"compile_transformer_blocks": True}
            ),
        }
    )
    assert cadence != config
    staging_module.verify_prepared_inputs(first, cadence)
    assert staging_module.find_prepared_inputs(work, cadence) == first
    with pytest.raises(ValueError, match="configuration differs"):
        staging_module.verify_prepared_inputs(first, changed)

    # An unrelated Lab change leaves explicit and automatic reuse alike valid.
    package = Path(staging_module.__file__).parent
    read = Path.read_bytes
    edited: set[Path] = set()
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: read(self) + (b"\n# edited" if self in edited else b""),
    )
    edited.add(package / "memory.py")
    prepared = staging_module.find_prepared_inputs(work, config)
    assert prepared == first
    staging_module.verify_prepared_inputs(prepared, config)

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("prepared data must not be rebuilt")

    monkeypatch.setattr(staging_module, "materialize_prepared_inputs", refuse)
    second = stage(
        config, tmp_path / "second", through="validate", prepared_inputs=prepared
    )
    assert (second / "bundle.json").is_file()
    staging_module.verify_stage_bundle(second, config)

    # A module that decides the prepared arrays or the bundle refuses both.
    edited.add(package / "data" / "packing.py")
    with pytest.raises(ValueError, match="source identity differs"):
        staging_module.verify_prepared_inputs(prepared, config)
    with pytest.raises(ValueError, match="source identity differs"):
        staging_module.verify_stage_bundle(second, config)


def test_stage_status_reports_phase_progress_and_failure(
    tmp_path: Path, capsys
) -> None:
    from types import SimpleNamespace

    from klab.stage_status import StageStatus

    path = tmp_path / "status.json"
    status = StageStatus(path, interval=0.05)
    with status.phase("warmup"):
        status.pilot(
            SimpleNamespace(completed_steps=2, expected_steps=5, phases=["training"])
        )
        status.emit()
        assert json.loads(path.read_text()) | {
            "updated_unix": 0,
            "elapsed_seconds": 0,
        } == {
            "phase": "warmup",
            "state": "running",
            "elapsed_seconds": 0,
            "step": 2,
            "total_steps": 5,
            "detail": "training",
            "updated_unix": 0,
        }
    with pytest.raises(RuntimeError), status.phase("prepare"):
        raise RuntimeError("boom")
    assert json.loads(path.read_text())["state"] == "failed"
    assert "stage warmup running" in capsys.readouterr().err


@pytest.mark.parametrize("storage", ["direct", "master"])
def test_stage_cli_verifies_int8_pilots(
    tmp_path: Path, storage: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    from klab.cli.main import main
    from klab.training.int8_state import Int8Layout

    payload = _config(tmp_path).model_dump(mode="json")
    payload["runtime"].update(
        precision="bf16", int8_training={"storage": storage, "group_size": 8}
    )
    payload["checkpoint"]["background"] = False
    payload["model"]["ffn_dim"] = 18
    declaration = tmp_path / "run.yaml"
    declaration.write_text(json.dumps(payload))
    root = tmp_path / "stage"
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "klab",
            "stage",
            str(declaration),
            "--through",
            "warmup",
            "--output",
            str(root),
        ],
    )
    main()
    bundle = _read_sealed(root / "bundle.json")
    assert [row["purpose"] for row in bundle["pilot_reports"]] == ["smoke", "warmup"]
    for purpose, expected_steps in (("smoke", 2), ("warmup", 3)):
        pilot_dir = root / "pilots" / purpose
        report = _read_sealed(pilot_dir / "report.json")
        assert report["step"] == report["timed_updates"] == expected_steps
        assert report["tokens_seen"] == expected_steps * 16
        assert report["checkpoint_reload"] == "verified_full_state_and_finite_forward"
        run = pilot_dir / report["run_id"]
        manager = CheckpointManager(run)
        snapshot = manager.load(run / "checkpoints/latest.json")
        assert snapshot.checkpoint_sha256 == report["checkpoint_sha256"]
        stored = Int8Layout(storage, 8).packed(snapshot.model)
        assert tuple(stored["blocks.0.ffn.down.weight"][0].shape) == (16, 18)
