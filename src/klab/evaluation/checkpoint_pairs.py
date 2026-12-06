"""A single projection for digest-bound paired capability answer evidence."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field, StringConstraints, model_validator

from klab.canonical import canonical_digest, reject_duplicate_keys
from klab.config.models import StrictModel
from klab.evaluation.answers import (
    _accuracy,
    _normalize,
    read_answers,
    receipt_engram_telemetry,
    summarize_answer_rows,
)
from klab.evaluation.evidence import _validated_artifacts
from klab.evaluation.inference import _verified_checkpoint
from klab.evaluation.observation_modes import ModeReceipt, attached_observations
from klab.lab_records import seal
from klab.safe_io import symlinked
from klab.verification_proofs import ProofStore, VerificationMode, validate_mode

Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Identifier = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
]
_MAX_DOCUMENT_BYTES = 16 * 1024**2


class AnswerReceipt(StrictModel):
    run_id: Identifier
    checkpoint: Annotated[
        str, StringConstraints(pattern=r"^step_[0-9]{1,18}_gen_[0-9]{1,18}$")
    ]
    checkpoint_sha256: Digest
    result_sha256: Digest
    seed: Annotated[int, Field(strict=True)]
    observations: Annotated[list[ModeReceipt], Field(max_length=8)] = Field(
        default_factory=list
    )

    @model_validator(mode="after")
    def unique_observation_sets(self):
        if len({(r.kind, r.suite_sha256) for r in self.observations}) != len(
            self.observations
        ):
            raise ValueError("repeated mode and suite in one receipt")
        return self


class AnswerArm(StrictModel):
    name: Identifier
    lexical_engram: Literal["enabled", "bypassed", "not_configured"]
    receipts: Annotated[list[AnswerReceipt], Field(min_length=1, max_length=16)]

    @model_validator(mode="after")
    def unique_seeds(self):
        if len({x.seed for x in self.receipts}) != len(self.receipts):
            raise ValueError("an arm may contain only one receipt per training seed")
        return self


class AnswerComparison(StrictModel):
    schema_version: Literal[1]
    panel_sha256: Digest
    baseline: AnswerArm
    candidate: AnswerArm
    minimum_delta: Annotated[float, Field(ge=-1, le=1, allow_inf_nan=False)]
    require_matched_dense_baseline: bool = False

    @model_validator(mode="after")
    def matched_arms(self):
        if self.baseline.name == self.candidate.name:
            raise ValueError("arm names must differ")
        if {x.seed for x in self.baseline.receipts} != {
            x.seed for x in self.candidate.receipts
        }:
            raise ValueError("arm seeds must match")
        return self


def _read(path: Path, expected: str | None = None) -> bytes:
    if symlinked(path) or not path.is_file():
        raise ValueError(f"expected a regular, non-symlink evidence file: {path}")
    with path.open("rb") as stream:
        raw = stream.read(_MAX_DOCUMENT_BYTES + 1)
    if len(raw) > _MAX_DOCUMENT_BYTES:
        raise ValueError(f"evidence exceeds 16 MiB: {path}")
    if expected is not None and hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"evidence file digest mismatch: {path.name}")
    return raw


def _json(raw: bytes) -> dict:
    def reject_constant(value):
        raise ValueError(f"nonfinite evidence number: {value}")

    result = json.loads(
        raw, object_pairs_hook=reject_duplicate_keys, parse_constant=reject_constant
    )
    if not isinstance(result, dict):
        raise TypeError("evidence must be a JSON object")
    return result


def _bound_corpus(run, artifacts, config):
    path = "corpus/export.json"
    if path not in artifacts:
        return {"available": False, "reason": "run has no bound Corpus export"}
    export = _json(_read(run / path, artifacts[path]))
    if export.get("release_id") != config.dataset.revision:
        raise ValueError("Corpus export release differs from run configuration")
    for name, field in (
        ("manifest.json", "release_manifest_sha256"),
        ("report.json", "report_sha256"),
        ("license-report.json", "license_report_sha256"),
    ):
        digest = artifacts.get("corpus/" + name)
        if digest is None or digest != export.get(field):
            raise ValueError(f"Corpus export does not bind {name}")
        _read(run / "corpus" / name, digest)
    return {
        "available": True,
        "release_sha256": export["release_id"],
        "artifact_sha256": artifacts[path],
    }


def _bound_stage_lineage(run, artifacts, manifest):
    artifact = artifacts.get("stage_evidence.json")
    bundle = manifest.get("stage_bundle_sha256")
    if artifact is None:
        return {"available": False, "reason": "no stage evidence bound to this run"}
    recorded = _json(_read(run / "stage_evidence.json", artifact))
    reports = recorded.get("pilot_reports")
    stages = recorded.get("stages")
    if (
        not bundle
        or recorded.get("stage_bundle_sha256") != bundle
        or not isinstance(reports, list)
        or reports != manifest.get("pilot_reports")
        or not isinstance(stages, list)
    ):
        raise ValueError("stage evidence disagrees with the verified run manifest")

    stage_ids = ("CONFIGURED", "INSPECTED", "VALIDATED", "SMOKE_TEST", "WARMUP")
    if (
        not 3 <= len(stages) <= len(stage_ids)
        or any(
            not isinstance(stage, dict)
            or stage.get("stage") != expected
            or stage.get("status") != "complete"
            for stage, expected in zip(stages, stage_ids, strict=False)
        )
        or len(reports) != len(stages) - 3
    ):
        raise ValueError("invalid bound stage evidence sequence")
    pilots = []
    for report, stage, purpose in zip(
        reports, stages[3:], ("smoke", "warmup"), strict=False
    ):
        body = report.get("report") if isinstance(report, dict) else None
        if not isinstance(body, dict):
            raise TypeError("invalid bound pilot evidence")
        digest = canonical_digest({k: v for k, v in body.items() if k != "sha256"})
        run_id = body.get("run_id")
        if (
            body.get("sha256") != digest
            or report.get("sha256") != digest
            or body.get("purpose") != purpose
            or report.get("purpose") != purpose
            or body.get("status") != "complete"
            or not isinstance(run_id, str)
            or report.get("run_id") != run_id
            or stage.get("payload") != {"pilot_run_id": run_id, "report_sha256": digest}
        ):
            raise ValueError("bound pilot digest or stage reference disagrees")
        pilots.append({"purpose": purpose, "run_id": run_id, "sha256": digest})

    return {
        "available": True,
        "scope": "stage evidence copied into this run; no external pilot checkpoints reread",
        "artifact_sha256": artifact,
        "stage_bundle_sha256": bundle,
        "stages": [
            {
                key: stage[key]
                for key in ("stage", "status", "started_at", "finished_at")
                if key in stage
            }
            for stage in stages
        ],
        "pilot_reports": pilots,
    }


def _bound_phase_lineage(run, artifacts, manifest, checkpoint):
    kind = manifest.get("continuation_kind")
    parent_run = manifest.get("parent_run_id")
    manifest_parent = manifest.get("checkpoint_sha256")
    checkpoint_parent = checkpoint.get("parent_checkpoint_sha256")
    if manifest_parent and checkpoint_parent and manifest_parent != checkpoint_parent:
        raise ValueError("run and checkpoint disagree about the immediate parent")
    if parent_run and manifest_parent and manifest_parent == checkpoint_parent:
        parent = {
            "available": True,
            "run_id": parent_run,
            "checkpoint_sha256": checkpoint_parent,
            "scope": "recorded immediate parent; parent files were not verified",
        }
    else:
        parent = {"available": False, "reason": "no matching immediate parent binding"}

    exposure = checkpoint.get("exposure")
    scope = exposure.get("scope") if isinstance(exposure, dict) else None
    if isinstance(scope, dict) and scope.get("run_id") and scope.get("continuation"):
        if scope["run_id"] != manifest["run_id"] or (
            kind is not None and scope["continuation"] != kind
        ):
            raise ValueError("checkpoint exposure lineage disagrees with verified run")
        exposure_lineage = {
            "available": True,
            "scope": {
                key: scope[key]
                for key in (
                    "run_id",
                    "continuation",
                    "origin_run_id",
                    "prior_checkpoint_exposure_available",
                    "counter_basis",
                )
                if key in scope
            },
        }
    else:
        exposure_lineage = {
            "available": False,
            "reason": "no checkpoint exposure lineage scope is recorded",
        }
    return {
        "run_manifest_sha256": checkpoint["manifest_sha256"],
        "continuation_kind": kind,
        "run_purpose": manifest.get("purpose"),
        "immediate_parent": parent,
        "exposure": exposure_lineage,
        "staging": _bound_stage_lineage(run, artifacts, manifest),
    }


def _dense_baseline(config) -> bool:
    model = config.model
    return (
        model.memory == "none"
        and model.subspace_bus is None
        and model.trunk_loop is None
        and model.pointer_head is None
        and model.jepa_head is None
        and model.mtp_heads == 0
        and all(l.ffn == "dense" and a.kind == "dense" for l, a in config.layer_specs)
    )


def _costs(checkpoint, config):
    exposed = checkpoint.get("exposure") or {}
    timing = exposed.get("timing") or {}
    trained = {}
    for key in ("optimizer_update_seconds", "training_loop_elapsed_seconds"):
        value = timing.get(key)
        trained[key] = (
            {"value": value, "basis": "checkpoint exposure receipt"}
            if type(value) in (int, float) and math.isfinite(value) and value >= 0
            else {"value": None, "reason": "not measured for this checkpoint"}
        )
    estimated = {"available": False, "reason": "unable to derive native model profile"}
    from klab.grmc.iso_flops import compute_iso_flop_profile

    try:
        profile = compute_iso_flop_profile(config)
    except TypeError, ValueError, NotImplementedError:
        pass
    else:
        estimated = {
            "available": True,
            "basis": "native shape estimate, not measured device FLOPs",
            "active_parameters": profile.active_parameters_per_token,
            "sparse_lookup_parameters": profile.sparse_lookup_parameters,
            "training_active_flops_per_target": profile.training_active_flops_per_token,
            "training_active_petaflops": profile.cumulative_active_petaflops(
                checkpoint["tokens_seen"]
            ),
        }
    return {
        "training_timing": trained,
        "compute_estimate": estimated,
        "energy_joules": {
            "value": None,
            "reason": "no verified energy measurement bound to this checkpoint",
        },
        "teacher_cost": {
            "value": None,
            "reason": "no verified training or Corpus source binding to a measured teacher collection output",
        },
    }


def _matched_exposure(run, config, artifacts, checkpoint):
    """Bind the common input protocol, not architecture-specific packing metadata."""
    exposure = checkpoint.get("exposure") or {}
    protocol = exposure.get("protocol")
    identities = protocol.get("identities") if isinstance(protocol, dict) else None
    prepared_sha = artifacts.get("data/manifest.json")
    validation_sha = artifacts.get("data/validation.npy")
    if (
        not isinstance(identities, dict)
        or prepared_sha is None
        or validation_sha is None
    ):
        raise ValueError("missing verified exposure protocol or validation data")
    prepared = _json(_read(run / "data/manifest.json", prepared_sha))
    train_sha = artifacts.get("data/train.npy")
    reference_schedule = None
    if train_sha is None and "train_reference" in prepared:
        train = prepared.get("train")
        train_sha = train.get("sha256") if isinstance(train, dict) else None
        reference_schedule = {
            name: artifacts.get(f"data/{name}")
            for name in ("train.records.jsonl", "train.schedule.bin")
        }
        if not all(reference_schedule.values()):
            raise ValueError("missing verified exposure reference schedule")
    supervision = artifacts.get("data/train_supervision.npy")
    val_supervision = artifacts.get("data/validation_supervision.npy")
    if (
        not train_sha
        or (supervision is None) != (val_supervision is None)
        or exposure.get("protocol_sha256") != canonical_digest(protocol)
        or identities
        != {
            "prepared_manifest_sha256": prepared_sha,
            "train_tokens_sha256": train_sha,
            "tokenizer_sha256": artifacts.get("tokenizer.json"),
            "supervision_sha256": supervision,
            "supervision": "all_tokens" if supervision is None else "masked",
        }
        or exposure.get("committed_supervised_targets") != checkpoint["tokens_seen"]
        or not isinstance(exposure.get("cursor"), dict)
        or not isinstance(exposure.get("supply"), dict)
    ):
        raise ValueError(
            "checkpoint does not bind the verified exposure protocol and target budget"
        )
    common = {k: v for k, v in identities.items() if k != "prepared_manifest_sha256"}
    return {
        "protocol": {**protocol, "identities": common},
        "update_batch_size": config.training.micro_batch_size
        * config.training.gradient_accumulation,
        "cursor": exposure["cursor"],
        "supply": exposure["supply"],
        "reference_schedule": reference_schedule,
        "validation_sha256": validation_sha,
        "validation_supervision_sha256": val_supervision,
    }


def _require_dense_match(left, right):
    if not left["dense_architecture"]:
        raise ValueError(
            "declared matched dense baseline is not a pure dense architecture"
        )
    if (
        not left["matched_exposure"]
        or left["matched_exposure"] != right["matched_exposure"]
    ):
        raise ValueError(
            "matched dense baseline requires identical verified exposure protocol and validation bytes"
        )


def _verify_summaries(observation, items):
    fields = {"overall", "categories", "kinds", "capabilities"} & observation.keys()
    if not fields:
        return
    groups = {
        "categories": {item["category"] for item in items},
        "kinds": {item["kind"] for item in items},
        "capabilities": {item["category"] for item in items},
    }
    if any(
        type(row.get(key)) is not int or row[key] < 0
        for row in items
        for key in ("completion_tokens", "forward_input_positions")
    ):
        raise ValueError("answer receipt summary lacks supporting item counters")
    for field in fields:
        if field == "overall":
            expected = summarize_answer_rows(items)
        else:
            expected = {}
            group_key = "kind" if field == "kinds" else "category"
            for name in groups[field]:
                rows = [row for row in items if row[group_key] == name]
                summary = summarize_answer_rows(rows)
                if field == "capabilities":
                    summary.update(_accuracy(summary["correct"], summary["items"]))
                expected[name] = summary
        if canonical_digest(observation[field]) != canonical_digest(expected):
            raise ValueError(
                f"answer receipt summary differs from verified items: {field}"
            )


def _project(
    runs_root: Path,
    ref: AnswerReceipt,
    arm: AnswerArm,
    panel,
    panel_digest,
    verified,
    declaration_root: Path,
    input_inventory,
    *,
    proof_store: ProofStore | None,
    verification_mode: VerificationMode,
):
    run = runs_root / ref.run_id
    ck = run / "checkpoints" / ref.checkpoint
    if symlinked(ck) or not ck.is_dir():
        raise ValueError(f"expected a non-symlink checkpoint generation: {ck}")
    cache_key = (ref.run_id, ref.checkpoint)
    if cache_key not in verified:
        verified[cache_key] = _verified_checkpoint(
            run, str(ck), hash_training_state=False
        )
    config, manifest, _, checkpoint, _, _ = verified[cache_key]
    if (
        checkpoint["sha256"] != ref.checkpoint_sha256
        or manifest["run_id"] != ref.run_id
    ):
        raise ValueError(
            "declared run or checkpoint digest differs from verified generation"
        )
    if config.seed != ref.seed:
        raise ValueError("declared seed differs from verified run")
    result = _json(
        _read(
            run / "evaluations" / f"answers-{ref.result_sha256}.json", ref.result_sha256
        )
    )
    obs, identity = result.get("answers", {}), result.get("identity", {})
    if not isinstance(obs, dict) or not isinstance(identity, dict):
        raise TypeError("invalid capability answer result")
    artifacts = {x["relative_path"]: x["sha256"] for x in manifest["artifacts"]}
    tokenizer = artifacts.get("tokenizer.json")
    if (
        tokenizer is None
        or hashlib.sha256(_read(run / "tokenizer.json")).hexdigest() != tokenizer
    ):
        raise ValueError("tokenizer differs from run manifest")
    matched_exposure = None
    if input_inventory is not None:
        if ref.run_id not in input_inventory:
            input_inventory[ref.run_id], _ = _validated_artifacts(
                run,
                manifest,
                proof_store=proof_store,
                verification_mode=verification_mode,
            )
        matched_exposure = _matched_exposure(
            run, config, input_inventory[ref.run_id], checkpoint
        )
    expected_identity = {
        "run_id": ref.run_id,
        "checkpoint_sha256": ref.checkpoint_sha256,
        "checkpoint_relative_path": f"checkpoints/{ref.checkpoint}",
        "step": checkpoint["step"],
        "tokens_seen": checkpoint["tokens_seen"],
        "tokenizer_sha256": tokenizer,
        "source_identity_sha256": manifest["source_identity"]["sha256"],
    }
    if any(identity.get(k) != value for k, value in expected_identity.items()):
        raise ValueError("answer receipt does not bind the selected run and checkpoint")
    expected_obs = {
        "sha256": panel_digest,
        "split": panel.split,
        "protocol": "greedy_first_line_v1",
        "max_new_tokens": panel.max_new_tokens,
        "evaluation_mode": "weights_only_answer",
        "lexical_engram": arm.lexical_engram,
    }
    compatible = (
        {"enabled", "bypassed"}
        if config.model.memory == "ngram"
        else {"not_configured"}
    )
    if (
        result.get("source") != "standalone_answers"
        or any(obs.get(k) != value for k, value in expected_obs.items())
        or arm.lexical_engram not in compatible
    ):
        raise ValueError("answer receipt panel, protocol or Engram condition mismatch")
    items = obs.get("items")
    if not isinstance(items, list) or len(items) != len(panel.items):
        raise ValueError("answer receipt has a different item inventory")
    hits = []
    for item, row in zip(panel.items, items, strict=True):
        if not isinstance(row, dict) or (
            row.get("id"),
            row.get("category"),
            row.get("kind"),
            row.get("accepted"),
        ) != (item.id, item.category, item.kind, item.accepted):
            raise ValueError("answer receipt item identity or answer key mismatch")
        response, finish = row.get("response"), row.get("finish_reason")
        if not isinstance(response, str) or not isinstance(finish, str):
            raise TypeError("invalid answer receipt response")
        normalized = _normalize(item.kind, response) if finish == "stop" else None
        correct = normalized is not None and normalized in {
            _normalize(item.kind, value) for value in item.accepted
        }
        if (
            row.get("normalized_answer") != normalized
            or row.get("correct") is not correct
        ):
            raise ValueError(
                "answer receipt credit differs from response and pinned key"
            )
        hits.append(int(correct))
    _verify_summaries(obs, items)
    runtime = identity.get("evaluation_runtime", identity.get("runtime"))
    if not isinstance(runtime, dict):
        raise TypeError("answer receipt lacks evaluation runtime")
    return {
        "arm": arm.name,
        "architecture_sha256": manifest["architecture_sha256"],
        "seed": ref.seed,
        **expected_identity,
        "result_sha256": ref.result_sha256,
        "evaluation_mode": expected_obs["evaluation_mode"],
        "lexical_engram": arm.lexical_engram,
        "panel_sha256": panel_digest,
        "validation_sha256": artifacts.get("data/validation.npy"),
        "training_sha256": artifacts.get("data/train.npy"),
        "split": panel.split,
        "parent_run_id": manifest.get("parent_run_id"),
        "parent_checkpoint_sha256": checkpoint.get("parent_checkpoint_sha256"),
        "supervised_targets": checkpoint["tokens_seen"],
        "observed_exposure": checkpoint.get("exposure"),
        "phase_lineage": _bound_phase_lineage(run, artifacts, manifest, checkpoint),
        "matched_exposure": matched_exposure,
        "corpus": _bound_corpus(run, artifacts, config),
        "observations": attached_observations(
            run,
            ref.observations,
            expected_identity,
            declaration_root=declaration_root,
            panel=panel,
            panel_digest=panel_digest,
            lexical_engram=arm.lexical_engram,
        ),
        "evaluation_runtime": runtime,
        "engram_telemetry": receipt_engram_telemetry(obs, arm.lexical_engram),
        "dense_architecture": _dense_baseline(config),
        "compute_energy_teacher_cost": _costs(checkpoint, config),
        "correct": sum(hits),
        "items": len(hits),
    }, hits


def _interval(delta: np.ndarray) -> list[float]:
    # Shared panel items, not seed/item rows, are the resampling units.
    # Retains covariance both between arms and across repeated seeds.
    rng = np.random.default_rng(811)
    draws = []
    for _ in range(16):
        ix = rng.integers(0, len(delta), size=(128, len(delta)))
        draws.extend(delta[ix].mean(axis=1).tolist())
    return np.quantile(draws, [0.025, 0.975]).tolist()


def _summarize_paired_delta(delta: np.ndarray, minimum: float) -> dict:
    observed = float(delta.mean())
    if not math.isfinite(observed):
        raise ValueError("nonfinite paired summary")
    interval = _interval(delta) if len(delta) >= 2 else None
    if interval is None:
        unavailable = "fewer than two items"
    elif np.all(delta == delta[0]):
        unavailable = "identical per-item deltas give a degenerate item bootstrap"
    else:
        unavailable = None
    return {
        "items": len(delta),
        "candidate_minus_baseline": observed,
        "item_bootstrap_95": interval,
        "minimum_delta": minimum,
        "lower_bound_meets_threshold": None
        if unavailable is not None
        else interval[0] >= minimum,
        "threshold_unavailable_reason": unavailable,
    }


def compare_answers(
    declaration: Path,
    panel_path: Path,
    runs_root: Path,
    *,
    proof_store: ProofStore | None = None,
    verification_mode: VerificationMode = "cold",
) -> dict:
    """Verify checkpoint bytes and native score receipts; never execute a model."""
    validate_mode(verification_mode)
    runs_root = runs_root.resolve()
    spec = AnswerComparison.model_validate(_json(_read(declaration)))
    if symlinked(panel_path):
        raise ValueError("panel must not be a symlink")
    panel, digest = read_answers(panel_path)
    if (
        panel.split != "development"
        or not panel.capability_panel
        or digest != spec.panel_sha256
    ):
        raise ValueError("expected the pinned development capability panel")
    rows, deltas, by_seed, verified = [], [], [], {}
    input_inventory = {} if spec.require_matched_dense_baseline else None
    architectures = {}
    baseline = {x.seed: x for x in spec.baseline.receipts}
    candidate = {x.seed: x for x in spec.candidate.receipts}
    for seed in sorted(baseline):
        left, a = _project(
            runs_root,
            baseline[seed],
            spec.baseline,
            panel,
            digest,
            verified,
            declaration.parent,
            input_inventory,
            proof_store=proof_store,
            verification_mode=verification_mode,
        )
        right, b = _project(
            runs_root,
            candidate[seed],
            spec.candidate,
            panel,
            digest,
            verified,
            declaration.parent,
            input_inventory,
            proof_store=proof_store,
            verification_mode=verification_mode,
        )
        for row in (left, right):
            digest_for_arm = architectures.setdefault(
                row["arm"], row["architecture_sha256"]
            )
            if digest_for_arm != row["architecture_sha256"]:
                raise ValueError(
                    f"architecture differs across seeds within arm: {row['arm']}"
                )
        for key in (
            "seed",
            "tokenizer_sha256",
            "supervised_targets",
            "evaluation_runtime",
        ):
            if left[key] != right[key]:
                raise ValueError(f"paired receipts differ in {key}")
        if spec.require_matched_dense_baseline:
            _require_dense_match(left, right)
        if left["result_sha256"] == right["result_sha256"]:
            raise ValueError("paired arms cannot repeat the same receipt")
        delta = np.asarray(b) - np.asarray(a)
        deltas.append(delta)
        by_seed.append({"seed": seed, "delta": float(delta.mean())})
        rows.extend((left, right))
    mean = np.stack(deltas).mean(axis=0)
    indices = {"overall": np.arange(len(mean))}
    for category in sorted({x.category for x in panel.items}):
        indices["capability:" + category] = np.asarray(
            [i for i, x in enumerate(panel.items) if x.category == category]
        )
    for attr in ("frequency_stratum", "probe_family"):
        groups = sorted(
            {getattr(x, attr) for x in panel.items if getattr(x, attr) is not None}
        )
        for group in groups:
            indices[attr + ":" + group] = np.asarray(
                [i for i, x in enumerate(panel.items) if getattr(x, attr) == group]
            )
    summaries = {
        name: _summarize_paired_delta(mean[ind], spec.minimum_delta)
        for name, ind in indices.items()
    }
    return seal(
        {
            "format": "klab-checkpoint-answer-pairs-v1",
            "panel_sha256": digest,
            "split": panel.split,
            "verification_scope": "checkpoint weights and pinned receipts, not original evaluation replay",
            "uncertainty_scope": "paired item bootstrap conditional on these checkpoints; not seed uncertainty",
            "rows": rows,
            "comparison_design": (
                "dense baseline matched on verified input exposure, seed and targets; not an iso-FLOP claim"
                if spec.require_matched_dense_baseline
                else "declared paired arms"
            ),
            "pair_deltas_by_seed": by_seed,
            "summary": summaries,
        }
    )
