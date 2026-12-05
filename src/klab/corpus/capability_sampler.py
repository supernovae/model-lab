"""Bounded, sealed interval planning on authenticated Corpus mixtures."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import tempfile
from collections import Counter
from fractions import Fraction
from pathlib import Path
from typing import Annotated, Literal

import yaml
from pydantic import Field

from klab.canonical import canonical_digest, canonical_json, reject_duplicate_keys
from klab.config.models import StrictModel
from klab.corpus.mixture import (
    CapabilityIntervalSource,
    MixtureDeclaration,
    interval_prefixes,
    materialize_mixture,
    verify_mixture,
)
from klab.corpus.mixture_index import rows
from klab.corpus.recorded_mixture import recorded_mixture_lineage
from klab.result_publication import sync_directory
from klab.safe_io import rename_noreplace, symlinked, write_canonical_json
from klab.training.checkpoints import CheckpointManager
from klab.training.manifest import read_manifest, sha256_file

_LIMIT = 16 * 1024**2
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Count = Annotated[int, Field(strict=True, gt=0)]
Mode = Literal["static", "random", "development_gap", "gradient"]


class Evidence(StrictModel):
    path: Path
    sha256: Digest


class Interval(StrictModel):
    schema_version: Literal[1]
    mode: Mode
    mixture_declaration: Path
    mixture_output: Path
    checkpoint: Path
    checkpoint_sha256: Digest
    seed: Annotated[int, Field(strict=True, ge=0, lt=2**63)]
    updates: Count
    sequence_length: Count
    micro_batch_size: Count
    gradient_accumulation: Count
    replay_targets: dict[str, Count]
    exploration_targets: Count
    exploration_chunk: Count
    static_weights: dict[str, Count]
    gradient_panel_for_stratum: dict[str, Digest] = Field(default_factory=dict)
    capability_for_stratum: dict[str, str] = Field(default_factory=dict)
    evidence: dict[str, Evidence] = Field(default_factory=dict)
    prior_consumption: Evidence | None = None

    @property
    def targets(self) -> int:
        return (
            self.updates
            * self.sequence_length
            * self.micro_batch_size
            * self.gradient_accumulation
        )


def _pinned(path: Path, digest: str | None = None) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"not an ordinary controller input: {path}")
    with path.open("rb") as stream:
        data = stream.read(_LIMIT + 1)
    if len(data) > _LIMIT or (
        digest is not None and hashlib.sha256(data).hexdigest() != digest
    ):
        raise ValueError(f"controller input size or digest differs: {path}")
    return data


def _read_json(path: Path, digest: str | None = None) -> dict:
    value = json.loads(_pinned(path, digest), object_pairs_hook=reject_duplicate_keys)
    if not isinstance(value, dict):
        raise TypeError(f"controller receipt must contain an object: {path}")
    return value


def _checkpoint(checkpoint: Path, expected: str | None = None):
    if (
        checkpoint.is_symlink()
        or not checkpoint.is_dir()
        or not checkpoint.name.startswith("step_")
    ):
        raise ValueError("controller needs an immutable checkpoint generation")
    checkpoint = checkpoint.resolve()
    if checkpoint.parent.name != "checkpoints":
        raise ValueError("controller needs an immutable checkpoint generation")
    run = checkpoint.parent.parent
    manifest = read_manifest(run / "manifest.json")
    manager = CheckpointManager(run, manifest_sha256=canonical_digest(manifest))
    verified = manager.verify(checkpoint)
    if not verified.valid:
        raise ValueError(f"controller checkpoint did not verify: {verified.errors}")
    receipt = _read_json(checkpoint / "manifest.json")
    digest = receipt["sha256"]
    if (
        verified.checkpoint_sha256 != digest
        or canonical_digest(
            {key: value for key, value in receipt.items() if key != "sha256"}
        )
        != digest
    ):
        raise ValueError("checkpoint manifest changed after verification")
    if expected is not None and expected != digest:
        raise ValueError("checkpoint SHA differs from the controller pin")
    return manifest, receipt


def _fraction(value, lower, upper, *, label):
    if type(value) not in (float, int):
        raise ValueError(f"{label} must be a finite number")
    try:
        f = Fraction(str(value))
    except ValueError:
        raise ValueError(f"{label} must be a finite number") from None
    if not lower <= f <= upper:
        raise ValueError(f"{label} not in the valid range")
    return f


def _identity(result, spec, tokenizer_sha):
    i = result.get("identity") or {}
    if (
        i.get("checkpoint_sha256") != spec.checkpoint_sha256
        or i.get("tokenizer_sha256") != tokenizer_sha
    ):
        raise ValueError("controller evidence pins another checkpoint or tokenizer")


def _scores(spec: Interval, strata: list[str], tokenizer_sha: str):
    if spec.mode in {"static", "random"}:
        if (
            spec.evidence
            or spec.capability_for_stratum
            or spec.gradient_panel_for_stratum
        ):
            raise ValueError("control modes must not consume capability evidence")
        weights = (
            spec.static_weights if spec.mode == "static" else dict.fromkeys(strata, 1)
        )
        return {s: Fraction(weights[s]) for s in strata}, {}

    if spec.mode == "development_gap":
        if (
            set(spec.evidence) != {"development"}
            or set(spec.capability_for_stratum) != set(strata)
            or spec.gradient_panel_for_stratum
        ):
            raise ValueError(
                "development mode needs one answers receipt and a capability for each stratum"
            )
        binding = spec.evidence["development"]
        report = _read_json(binding.path, binding.sha256)
        _identity(report, spec, tokenizer_sha)
        answers = report.get("answers") or {}
        if (
            report.get("source") != "standalone_answers"
            or answers.get("split") != "development"
            or answers.get("evaluation_mode") != "weights_only_answer"
            or not isinstance(answers.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", answers["sha256"])
        ):
            raise ValueError(
                "only native weights-only development capability answers are admissible"
            )
        capabilities = answers.get("capabilities") or {}
        weights = {}
        for s in strata:
            the_row = capabilities.get(spec.capability_for_stratum[s]) or {}
            if type(the_row.get("items")) is not int or the_row["items"] <= 0:
                raise ValueError(f"no development cases for {s}")
            weights[s] = 1 - _fraction(the_row.get("accuracy"), 0, 1, label=s)
        return weights, {
            "development": {
                "receipt_sha256": binding.sha256,
                "panel_sha256": answers["sha256"],
            }
        }

    if (
        set(spec.evidence) != set(strata)
        or set(spec.gradient_panel_for_stratum) != set(strata)
        or len(set(spec.gradient_panel_for_stratum.values())) != len(strata)
        or spec.capability_for_stratum
    ):
        raise ValueError("gradient mode needs a scoped fixed-panel receipt per stratum")
    weights = {}
    evidence = {}
    common = set()
    for s in strata:
        binding = spec.evidence[s]
        report = _read_json(binding.path, binding.sha256)
        _identity(report, spec, tokenizer_sha)
        if (
            report.get("source") != "heldout_panel_gradient_alignment"
            or report.get("status") != "complete"
            or report.get("evidence_complete") is not True
        ):
            raise ValueError("controller gradient receipt is not complete")
        protocols = {}
        for side in ("left", "right"):
            row = (report.get("panels") or {}).get(side, {})
            protocol = row.get("protocol") or {}
            if (
                protocol.get("purpose") != "development"
                or protocol.get("split") != "validation"
                or type(row.get("valid_targets")) is not int
                or row["valid_targets"] <= 0
                or canonical_digest(protocol) != row.get("protocol_sha256")
            ):
                raise ValueError(
                    "controller accepts only scoped development gradient panels"
                )
            protocols[side] = row["protocol_sha256"]
        if protocols["left"] != spec.gradient_panel_for_stratum[s]:
            raise ValueError(
                f"gradient evidence left panel differs from the stratum pin: {s}"
            )
        common.add(protocols["right"])
        weights[s] = (1 + _fraction(report.get("cosine"), -1, 1, label=s)) / 2
        evidence[s] = {"receipt_sha256": binding.sha256, "panel_sha256": protocols}
    if len(common) != 1:
        raise ValueError(
            "all gradient decisions must use one fixed right-hand development panel"
        )
    return weights, evidence


def _allocate(spec: Interval, available: dict, weights: dict):
    if sum(spec.replay_targets.values()) + spec.exploration_targets != spec.targets:
        raise ValueError(
            "replay plus exploration must match the fixed supervised budget"
        )
    if (
        spec.exploration_targets + spec.exploration_chunk - 1
    ) // spec.exploration_chunk > 4096:
        raise ValueError(
            "controller supports at most 4096 exploration draws per interval"
        )
    strata = sorted(available)
    # The existing contiguous token-mixture loader prepends its own BOS,
    # so every scheduled position is a supervised target.
    remaining = {s: available[s] - spec.replay_targets[s] for s in strata}
    for stratum, capacity in remaining.items():
        if capacity < 0:
            raise ValueError(
                f"fixed quota for {stratum}: {spec.replay_targets[stratum]} required, "
                f"{available[stratum]} fresh targets available"
            )
    needed = spec.exploration_targets
    chunks = []
    exploration = dict.fromkeys(strata, 0)
    rng = random.Random(spec.seed)
    while needed:
        size = min(spec.exploration_chunk, needed)
        eligible = [s for s in strata if remaining[s] >= size]
        if not eligible:
            raise ValueError(
                f"exploration chunk of {size} cannot fit fresh supply "
                f"{remaining} with {needed} exploration targets still required"
            )
        active = {s: weights[s] for s in eligible}
        if not any(active.values()):
            active = dict.fromkeys(eligible, Fraction(1))
        total = sum(active.values())
        probabilities = {s: active[s] / total for s in eligible}
        if spec.mode == "static":
            chosen = max(
                eligible,
                key=lambda s: (
                    probabilities[s] * (sum(exploration.values()) + size)
                    - exploration[s],
                    -strata.index(s),
                ),
            )
        else:
            draw = Fraction(rng.getrandbits(53), 2**53)
            partial = Fraction(0)
            for chosen in eligible:
                partial += probabilities[chosen]
                if draw < partial:
                    break
        chunks.append(
            {
                "stratum": chosen,
                "targets": size,
                "eligibility": {s: remaining[s] for s in eligible},
                "probabilities": {s: str(p) for s, p in probabilities.items()},
            }
        )
        remaining[chosen] -= size
        needed -= size
        exploration[chosen] += size
    return (
        {s: spec.replay_targets[s] + exploration[s] for s in strata},
        chunks,
    )


def _history(spec, run, snapshot, base_receipt):
    # A native controller checkpoint cannot quietly become a fresh chain.
    base_sha = canonical_digest(base_receipt)
    dataset = run["effective_config"]["dataset"]
    parent_declaration = None
    parent_lineage = None
    if dataset["source"] == "local_token_mixture":
        path = Path(dataset["mixture_declaration_path"])
        run_path = spec.checkpoint.resolve().parent.parent
        parent_lineage = recorded_mixture_lineage(run_path.parent, run_path.name)
        parent_declaration = MixtureDeclaration.model_validate(
            yaml.safe_load(_pinned(path, parent_lineage["declaration_sha256"]))
        )
    link = parent_declaration.capability_interval if parent_declaration else None
    if link is None:
        if parent_lineage is not None and (
            parent_lineage["declaration_sha256"] == base_receipt["declaration_sha256"]
            or parent_lineage["base_manifest_sha256"]
            == base_receipt["release_manifest_sha256"]
            or base_receipt["release_id"]
            in {
                parent_lineage["base_release_id"],
                *(
                    entry["release_id"]
                    for entry in parent_lineage["additional_releases"]
                ),
            }
        ):
            raise ValueError(
                "parent already trained on this Corpus release without controller "
                "consumption history; start from a clean parent not trained on the "
                "release, or continue a controller checkpoint with its pinned receipt"
            )
        if spec.prior_consumption is not None:
            raise ValueError("prior consumption requires a controller checkpoint")
        return None, {}, None
    pin = spec.prior_consumption
    if pin is None:
        raise ValueError("controller checkpoint requires pinned prior consumption")
    receipt = _read_json(pin.path, pin.sha256)
    if (
        receipt.get("schema_version") != 2
        or receipt.get("consumption_sha256")
        != canonical_digest(
            {key: val for key, val in receipt.items() if key != "consumption_sha256"}
        )
        or receipt.get("checkpoint_sha256") != spec.checkpoint_sha256
        or receipt.get("run_id") != run["run_id"]
        or receipt.get("actual_updates") != snapshot["step"]
        or receipt.get("actual_supervised_targets") != snapshot["tokens_seen"]
        or receipt.get("actual_targets_by_stratum")
        != parent_lineage["scheduled_target_tokens"]
        or receipt.get("child_declaration_sha256")
        != parent_lineage["declaration_sha256"]
        or receipt.get("base_mixture_sha256") != base_sha
        or link.receipt_sha256 != base_sha
    ):
        raise ValueError(
            "prior consumption does not bind this checkpoint and base mixture"
        )
    prefixes = interval_prefixes(
        link.model_copy(
            update={
                "consumed_prefixes": Evidence(
                    path=pin.path.resolve().parent / "consumed-prefixes.jsonl",
                    sha256=receipt["consumed_prefixes_sha256"],
                )
            }
        )
    )
    counts = Counter()
    for end, stratum in prefixes.values():
        counts[stratum] += end
    if (
        dict(counts) != receipt["cumulative_unique_targets_by_stratum"]
        or sum(counts.values())
        + receipt["cumulative_repeated_targets"]
        + receipt["cumulative_synthetic_boundary_targets"]
        != receipt["cumulative_supervised_targets"]
        or receipt["cumulative_repeated_targets"] != 0
    ):
        raise ValueError(
            "prior consumption totals differ from its pinned document prefixes"
        )
    return receipt, dict(counts), pin.path.resolve().parent / "consumed-prefixes.jsonl"


def _safe_output(output, inputs):
    if output.exists() and not output.is_dir():
        raise ValueError("controller output must be a directory")
    if symlinked(output) or any(
        symlinked(output / member)
        for member in (
            "mixture.json",
            "mixture",
            "decision.json",
            "consumption.json",
            "consumed-prefixes.jsonl",
        )
    ):
        raise ValueError("controller output may not traverse symlinks")
    dest = output.resolve()
    if any(
        dest.is_relative_to(path.resolve()) or path.resolve().is_relative_to(dest)
        for path in inputs
    ):
        raise ValueError("controller output must not overlap immutable inputs")


def plan_interval(declaration: Path, output: Path, *, replay: Path | None = None):
    raw = _pinned(declaration)
    spec = Interval.model_validate(yaml.safe_load(raw))
    base_raw = _pinned(spec.mixture_declaration)
    base = MixtureDeclaration.model_validate(yaml.safe_load(base_raw))
    inputs = [
        declaration,
        spec.mixture_declaration,
        spec.mixture_output,
        spec.checkpoint.parent.parent,
        base.release_path,
        base.tokenizer_config,
        base.family_inventory,
        *(e.path for e in spec.evidence.values()),
    ]
    if spec.prior_consumption:
        inputs.append(spec.prior_consumption.path.parent)
    if replay is not None:
        inputs.append(replay)
    _safe_output(output, inputs)
    base_receipt = verify_mixture(spec.mixture_declaration, spec.mixture_output)
    if (
        hashlib.sha256(base_raw).hexdigest() != base_receipt["declaration_sha256"]
        or base.packing != "contiguous"
        or base.token_output != "contiguous"
        or base.sequence_order is not None
        or base.additional_releases
        or base.strata
        or base.capability_interval is not None
    ):
        raise ValueError(
            "controller needs a verified base selection on one contiguous release"
        )
    run, snapshot = _checkpoint(spec.checkpoint, spec.checkpoint_sha256)
    tokenizer_sha = base_receipt["tokenizer_sha256"]
    pinned = [
        f["sha256"] for f in run["artifacts"] if f["relative_path"] == "tokenizer.json"
    ]
    if pinned != [tokenizer_sha]:
        raise ValueError("controller checkpoint and mixture use different tokenizers")
    base_sha = canonical_digest(base_receipt)
    prior_receipt, used, prefix_path = _history(spec, run, snapshot, base_receipt)
    available = {
        stratum: count - used.get(stratum, 0)
        for stratum, count in base_receipt["available_unique_positions"].items()
    }
    strata = sorted(base.target_quotas)
    if len(strata) > 64:
        raise ValueError("capability controller supports at most 64 strata")
    if (
        set(available) != set(strata)
        or set(spec.replay_targets) != set(strata)
        or set(spec.static_weights) != set(strata)
    ):
        raise ValueError(
            "replay quotas, static weights and eligibility must cover the exact mixture strata"
        )
    weights, evidence = _scores(spec, strata, tokenizer_sha)
    targets, choices = _allocate(spec, available, weights)
    # Both fixed floors and exploration draw from unconsumed source positions.
    # Exact branch reconstruction (--replay) is not intentional data repetition.
    child = base.model_dump(mode="json")
    child["target_quotas"] = targets
    child["max_exposures"] = 1
    child["seed"] = spec.seed
    child["capability_interval"] = {
        "declaration": str(spec.mixture_declaration.resolve()),
        "output": str(spec.mixture_output.resolve()),
        "receipt_sha256": base_sha,
        "consumed_prefixes": None
        if prior_receipt is None
        else {
            "path": str(prefix_path),
            "sha256": prior_receipt["consumed_prefixes_sha256"],
        },
    }
    child = MixtureDeclaration.model_validate(child).model_dump(mode="json")
    record = {
        "schema_version": 1,
        "protocol": "corpus-capability-interval-v1",
        "mode": spec.mode,
        "scope": "local gradient agreement is not evidence of transfer or retention",
        "controller_sha256": hashlib.sha256(raw).hexdigest(),
        "mixture_receipt_sha256": base_sha,
        "prior_consumption_sha256": (
            None if prior_receipt is None else prior_receipt["consumption_sha256"]
        ),
        "prior_synthetic_boundary_targets": (
            0
            if prior_receipt is None
            else prior_receipt["cumulative_synthetic_boundary_targets"]
        ),
        "prior_supervised_targets": (
            0
            if prior_receipt is None
            else prior_receipt["cumulative_supervised_targets"]
        ),
        "checkpoint_sha256": spec.checkpoint_sha256,
        "panel_evidence": evidence,
        "eligible_unique_positions": available,
        "source_targets_in_base_schedule": base_receipt["source_target_tokens"],
        "weights": {s: str(v) for s, v in weights.items()},
        "seed": spec.seed,
        "optimizer_updates": spec.updates,
        "supervised_targets": spec.targets,
        "sequence_length": spec.sequence_length,
        "micro_batch_size": spec.micro_batch_size,
        "gradient_accumulation": spec.gradient_accumulation,
        "replay_targets": spec.replay_targets,
        "choices": choices,
        "planned_supervised_targets_by_stratum": targets,
        "child_declaration_sha256": hashlib.sha256(
            canonical_json(child) + b"\n"
        ).hexdigest(),
    }
    prior = None if replay is None else _read_json(replay)
    if prior is not None and any(prior.get(k) != v for k, v in record.items()):
        raise ValueError("exact controller replay refused: inputs or decisions changed")
    output.mkdir(parents=True, exist_ok=True)
    _write_once(output / "mixture.json", child)
    # Publish the decision last; a crash before it can safely retry.
    interval_receipt = materialize_mixture(output / "mixture.json", output / "mixture")
    if interval_receipt["actual_target_tokens"] != child["target_quotas"]:
        raise ValueError(
            "interval materialization did not fill the exact scheduled targets"
        )
    record["selected_mixture_sha256"] = canonical_digest(interval_receipt)
    record["selected_records_sha256"] = interval_receipt["train_records_sha256"]
    record["decision_sha256"] = canonical_digest(record)
    if prior is not None and prior != record:
        raise ValueError(
            "exact controller replay refused: materialized schedule changed"
        )
    _write_once(output / "decision.json", record)
    return record


def _write_once(path, content):
    with tempfile.TemporaryDirectory(prefix=".capability-", dir=path.parent) as work:
        temporary = Path(work) / path.name
        write_canonical_json(temporary, content, exclusive=True)
        try:
            rename_noreplace(temporary, path)
        except FileExistsError:
            if _pinned(path) != canonical_json(content) + b"\n":
                raise ValueError(
                    f"immutable controller output differs: {path}"
                ) from None
        else:
            sync_directory(path.parent)


def record_consumption(plan: Path, checkpoint: Path):
    _safe_output(plan, [checkpoint.parent.parent])
    decision = _read_json(plan / "decision.json")
    decision_hash = decision.pop("decision_sha256")
    if (
        decision_hash != canonical_digest(decision)
        or decision["protocol"] != "corpus-capability-interval-v1"
    ):
        raise ValueError("controller decision digest mismatch")
    declaration = plan / "mixture.json"
    if sha256_file(declaration) != decision["child_declaration_sha256"]:
        raise ValueError("interval mixture declaration digest mismatch")
    mixture = verify_mixture(declaration, plan / "mixture")
    if (
        canonical_digest(mixture) != decision["selected_mixture_sha256"]
        or mixture["train_records_sha256"] != decision["selected_records_sha256"]
    ):
        raise ValueError("verified interval differs from the selected schedule")
    run, snapshot = _checkpoint(checkpoint)
    resume = run["effective_config"]["training"]
    if (
        any(
            resume[key] != decision[key]
            for key in ("micro_batch_size", "gradient_accumulation")
        )
        or resume["seq_len"] != decision["sequence_length"]
        or resume.get("matched_stories") is not None
    ):
        raise ValueError(
            "training update shape or packing differs from the interval plan"
        )
    if (
        snapshot["step"] != decision["optimizer_updates"]
        or snapshot["tokens_seen"] != decision["supervised_targets"]
    ):
        raise ValueError("interval must reach its declared step and target budget")
    run_path = checkpoint.resolve().parent.parent
    lineage = recorded_mixture_lineage(run_path.parent, run_path.name)
    if (
        lineage["mixture_receipt_sha256"]
        != sha256_file(plan / "mixture" / "receipt.json")
        or lineage["declaration_sha256"] != decision["child_declaration_sha256"]
    ):
        raise ValueError("checkpoint consumed another prepared interval")
    exposure = snapshot.get("exposure") or {}
    scope = exposure.get("scope") or {}
    supply = exposure.get("supply") or {}
    if (
        (exposure.get("protocol") or {}).get("kind")
        != "packed-next-token-supervised-exposure-v1"
        or (exposure.get("cursor") or {}).get("completed_loader_passes") != 1
        or supply.get("usable_supervised_targets_per_pass")
        != decision["supervised_targets"]
        or supply.get("raw_packed_positions") != decision["supervised_targets"] + 1
        or scope.get("counter_basis") not in {"new run", "resumed cumulative"}
    ):
        raise ValueError(
            "checkpoint does not prove consumption of exactly one contiguous pass"
        )
    origin = run
    if run["continuation_kind"] == "RESUMED":
        origin_id = scope.get("origin_run_id")
        if (
            not isinstance(origin_id, str)
            or Path(origin_id).name != origin_id
            or origin_id in {"", ".", ".."}
        ):
            raise ValueError("restart has no safe interval origin")
        origin = read_manifest(run_path.parent / origin_id / "manifest.json")
        initial = recorded_mixture_lineage(run_path.parent, origin_id)
        if initial["mixture_receipt_sha256"] != lineage["mixture_receipt_sha256"]:
            raise ValueError("restart origin consumed another prepared interval")
    if (
        origin["continuation_kind"] != "PROMOTED"
        or origin["checkpoint_sha256"] != decision["checkpoint_sha256"]
    ):
        raise ValueError("training did not promote the declared controller checkpoint")
    record_path = plan / "mixture" / "train.records.jsonl"
    child = MixtureDeclaration.model_validate(yaml.safe_load(_pinned(declaration)))
    link: CapabilityIntervalSource | None = child.capability_interval
    if link is None or link.receipt_sha256 != decision["mixture_receipt_sha256"]:
        raise ValueError("interval does not pin its verified base mixture")
    previous = interval_prefixes(link)
    if (
        sum(end for end, _ in previous.values())
        + decision["prior_synthetic_boundary_targets"]
        != decision["prior_supervised_targets"]
    ):
        raise ValueError("prior consumption does not match verified document prefixes")
    phase_prefixes = previous
    digest = hashlib.sha256()
    scheduled = Counter()
    sources = Counter()
    synthetic_boundaries = 0
    for row in rows(record_path, hash_chunk=digest.update):
        doc = row["content_sha256"]
        stratum = row["stratum"]
        start, past_stratum = phase_prefixes.get(doc, (0, stratum))
        end = row["content_token_end"] + 1
        if (
            row["content_token_start"] != start
            or stratum != past_stratum
            or end - start != row["tokens"]
            or row["exposure"] != 1
        ):
            raise ValueError("interval repeated or skipped a verified document range")
        boundary = row.get("synthetic_boundary_eos", False)
        if type(boundary) is not bool:
            raise ValueError("invalid interval boundary EOS flag")
        synthetic_boundaries += boundary
        if end - boundary > start:
            phase_prefixes[doc] = end - boundary, stratum
        scheduled[row["stratum"]] += row["tokens"]
        sources[row["source_id"]] += row["tokens"]
    if digest.hexdigest() != mixture["train_records_sha256"]:
        raise ValueError("interval scheduled records changed while reading")
    if dict(scheduled) != decision["planned_supervised_targets_by_stratum"]:
        raise ValueError("interval records do not match the exact supervised quota")
    inventory_sha = _write_prefixes(plan / "consumed-prefixes.jsonl", phase_prefixes)
    unique = Counter()
    for end, stratum in phase_prefixes.values():
        unique[stratum] += end
    cumulative = decision["prior_supervised_targets"] + snapshot["tokens_seen"]
    cumulative_boundaries = (
        decision["prior_synthetic_boundary_targets"] + synthetic_boundaries
    )
    if sum(unique.values()) + cumulative_boundaries != cumulative:
        raise ValueError(
            "original target and boundary counts do not match committed targets"
        )
    receipt = {
        "schema_version": 2,
        "decision_sha256": decision_hash,
        "child_declaration_sha256": decision["child_declaration_sha256"],
        "base_mixture_sha256": decision["mixture_receipt_sha256"],
        "prior_consumption_sha256": decision["prior_consumption_sha256"],
        "consumed_prefixes_sha256": inventory_sha,
        "cumulative_unique_targets_by_stratum": dict(unique),
        "cumulative_supervised_targets": cumulative,
        "cumulative_repeated_targets": 0,
        "actual_synthetic_boundary_targets": synthetic_boundaries,
        "cumulative_synthetic_boundary_targets": cumulative_boundaries,
        "actual_repeated_targets": 0,
        "checkpoint_sha256": snapshot["sha256"],
        "run_id": run["run_id"],
        "actual_supervised_targets": snapshot["tokens_seen"],
        "actual_updates": snapshot["step"],
        "actual_targets_by_stratum": dict(scheduled),
        "actual_targets_by_source": dict(sources),
    }
    receipt["consumption_sha256"] = canonical_digest(receipt)
    _write_once(plan / "consumption.json", receipt)
    return receipt


def _write_prefixes(path, prefixes):
    with tempfile.TemporaryDirectory(prefix=".capability-", dir=path.parent) as work:
        temporary = Path(work) / path.name
        digest = hashlib.sha256()
        with temporary.open("xb") as stream:
            for content_sha, (end, stratum) in sorted(prefixes.items()):
                raw = (
                    canonical_json(
                        {"content_sha256": content_sha, "end": end, "stratum": stratum}
                    )
                    + b"\n"
                )
                stream.write(raw)
                digest.update(raw)
            stream.flush()
            os.fsync(stream.fileno())
        sha = digest.hexdigest()
        try:
            rename_noreplace(temporary, path)
        except FileExistsError:
            if path.is_symlink() or not path.is_file() or sha256_file(path) != sha:
                raise ValueError(
                    f"immutable controller output differs: {path}"
                ) from None
        else:
            sync_directory(path.parent)
        return sha
