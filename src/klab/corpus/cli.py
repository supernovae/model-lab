"""Command-line entry points for immutable corpus workspaces."""

from __future__ import annotations

import argparse
import json
import os
import sys
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

from klab.corpus.release_verify import add_workers_flag
from klab.verification_proofs import verification_options
from klab.workdir import resolve_work_dir

_CACHE_HELP = (
    "Operator-local cold storage for raw downloads (flag > KLAB_TRANSPORT_CACHE > none)"
)


def _verification_flags(
    command: argparse.ArgumentParser,
    *,
    scratch_help: str = (
        "Directory for verification state; default is the host temporary directory. "
        "Allow 2-3x the release size on fast storage"
    ),
) -> None:
    command.add_argument(
        "--scratch-dir",
        type=Path,
        help=scratch_help,
    )
    add_workers_flag(command)
    command.add_argument(
        "--cold",
        action="store_true",
        help="Verify every byte instead of reusing a signed receipt, then refresh the receipt",
    )


def _canary_sample(args: argparse.Namespace):
    from klab.corpus.large_build import CanarySample

    sizes = {
        name: value
        for name, value in (
            ("files_per_source", args.canary_files),
            ("rows_per_file", args.canary_rows),
            ("bytes_per_source", args.canary_bytes),
        )
        if value is not None
    }
    if not args.canary:
        if sizes:
            raise ValueError(
                "--canary-files, --canary-rows and --canary-bytes need --canary"
            )
        return None
    return CanarySample(**sizes)


def _print_shared_inventory(inventory: dict) -> None:
    print(
        f"{inventory['shared_payloads']:,} shared payloads, "
        f"{inventory['retained_bytes']:,} retained bytes"
    )
    if inventory["scan_status"] == "complete":
        print(
            f"{inventory['unreferenced_payloads']:,} without an observed release reference, "
            f"{inventory['unreferenced_bytes']:,} bytes"
        )
    else:
        print(f"Retention scan incomplete ({inventory['problem_count']:,} problems)")
        for problem in inventory["problems"]:
            print(f"{problem['path']}  {problem['reason']}")
    for row in inventory["payloads"]:
        print(
            f"{row['artifact_id']}  {row['retained_bytes']:,} bytes  "
            f"{row['published_releases']:,} published, {row['staging_releases']:,} staging"
        )


def _print_freeze_plan(plan: dict) -> None:
    if plan["status"] != "planned":
        print(f"Freeze {plan['status']} ({plan['reason']})")
        return
    print(f"Freeze {plan['state']} → {plan['release_id']}")
    for step in plan["stages"]:
        inputs = ", ".join(step["inputs"])
        print(f"  {step['id']}" + (f" after {inputs}" if inputs else ""))
    for row in plan["shared_members"]:
        receipt = (
            " by receipt" if row.get("retained_authentication") == "receipt" else ""
        )
        print(f"  {row['action']} {row['member']} ({row['bytes']:,} bytes){receipt}")
    print(
        f"{plan['new_shared_bytes']:,} new shared bytes, "
        f"{plan['shared_candidate_bytes']:,} existing candidate bytes, "
        f"{plan['duplicate_staging_bytes']:,} duplicate staging bytes"
    )
    print("Publication moves payloads without copying.")
    inspection = plan.get("verification_inspection")
    if inspection is not None:
        print(
            f"Scratch {inspection['scratch_path']} "
            f"({inspection['scratch_available_bytes']:,} bytes available)"
        )
        for step in inspection["steps"]:
            print(
                f"  {step['id']}: {step['method']} ({step['row_verifier']} row verifier)"
            )
            if observed := step.get("prior_scratch_observation"):
                status = "completed" if observed["completed"] else "partial"
                print(
                    f"    Previous {observed['verification_mode']} attempt ({status}) observed "
                    f"{observed['observed_peak_allocated_bytes']:,} allocated scratch bytes"
                )
            for index in step["row_indexes"]:
                size = index["verification_candidate_bytes"]
                condition = (
                    " if the document index is rebuilt"
                    if index["when"] == "if_document_index_rebuilt"
                    else ""
                )
                print(
                    f"    {index['id']}: {index['action']}{condition}"
                    + (f" ({size:,} candidate bytes)" if size is not None else "")
                )
    if plan["verification_scratch_bytes"] == 0:
        print("Current receipts avoid verification scratch.")
    else:
        print("Peak verification scratch is unestimated.")


def _print_build_storage(storage: dict) -> None:
    for role, filesystem in storage["filesystems"].items():
        print(f"  {role} storage has {filesystem['available_bytes']:,} available bytes")
    for name, size in (storage["normalized_candidate_payload_bytes"] or {}).items():
        print(f"  {name} in published normalized candidates has {size:,} bytes")
    spans = storage["spans"]
    logical = spans["logical_bytes"]
    output = spans["flat_output_bytes"]
    append = spans["append_candidate_bytes"]
    if logical is not None:
        print(f"  Logical span stream {logical:,} bytes")
    print(
        "  Flat span output is unknown"
        if output is None
        else f"  Flat span output {output:,} bytes"
    )
    if append is not None:
        print(f"  Candidate flat span bytes to append {append:,}")
    for stage, estimate in storage["stage_storage_estimates"].items():
        size = estimate["payload_bytes"]
        if size is not None:
            basis = estimate["basis"].replace("_", " ")
            print(f"  {stage} expects {size:,} payload bytes to write ({basis})")
        else:
            print(f"  {stage} fresh payload writes are unestimated")
        if (peak := estimate.get("prior_named_peak_allocated_bytes")) is not None:
            print(f"    Same-key named workspace previously peaked at {peak:,} bytes")
    if observed := storage["prior_stage_observation"]:
        status = "completed" if observed["completed"] else "incomplete"
        for stage, output in observed["stage_outputs"].items():
            print(
                f"  Prior {stage} payload {output['payload_bytes']:,} bytes ({status} build)"
            )
        for stage, workspace in observed["stage_workspaces"].items():
            print(
                f"  Prior {stage} named workspace sampled "
                f"{workspace['observed_peak_allocated_bytes']:,} allocated bytes at peak "
                f"({workspace['incomplete_samples']:,} incomplete samples)"
            )
    if calibration := storage.get("canary_calibration"):
        print(
            f"  Canary {calibration['build_id']} sampled {calibration['sampled_files']:,} files "
            f"and {calibration['sampled_input_bytes']:,} source bytes"
        )
        for source in calibration["coverage"]:
            print(
                f"    {source['source_id']}: {source['covered_files']:,}/{source['pending_files']:,} "
                "pending files covered"
            )
        size = calibration["modeled_normalization_payload_bytes"]
        print(
            "  Canary normalization writes are unestimated"
            if size is None
            else f"  Canary models {size:,} new normalization payload bytes"
        )
        for name, row in calibration["stages"].items():
            if row["modeled_payload_bytes"] is not None:
                print(
                    f"  Canary scenario {name} payload bytes {row['modeled_payload_bytes']:,}"
                )
        peaks = calibration["modeled_named_peak_by_filesystem"]
        if peaks is None:
            print("  Combined canary workspace scenario is unestimated")
        else:
            for scope, count in peaks.items():
                print(f"  Modeled {scope.replace('_', ' ')} named peak {count:,} bytes")


def _handle(args: argparse.Namespace) -> None:
    """Run one command with the operator's verification placement and receipts."""
    from klab.corpus.release_verify import verification_settings

    root = resolve_work_dir(args.work_dir)
    with verification_settings(
        scratch_dir=getattr(args, "scratch_dir", None),
        workers=getattr(args, "workers", None),
        echo=sys.stderr,
        **verification_options(
            root,
            cold=getattr(args, "cold", False),
            read_only=args.corpus_command in {"plan", "artifacts", "release-prune"}
            or getattr(args, "plan", False)
            or getattr(args, "operator_command", None) == "plan",
        ),
    ):
        _run(args)


def _run(args: argparse.Namespace) -> None:
    from klab.corpus import release as publication
    from klab.corpus.acquisition import acquire
    from klab.corpus.export import export_release
    from klab.corpus.pipeline import build
    from klab.corpus.project import load_project

    root = resolve_work_dir(args.work_dir)
    command = args.corpus_command
    if command == "compile-logic":
        from klab.corpus.logic_compiler import compile_logic_corpus

        if args.include_code_diff_waymark and args.waymark_gate_bits != 4:
            raise ValueError(
                "--include-code-diff-waymark requires --waymark-gate-bits 4"
            )
        manifest = compile_logic_corpus(
            args.output,
            skeletons=args.skeletons,
            workers=args.workers,
            seed=args.seed,
            validation_fraction=args.validation_fraction,
            oov_byte_symbol_fraction=args.oov_byte_symbol_fraction,
            waymark_gate_bits=args.waymark_gate_bits,
            lexical_replay_path=args.lexical_replay_path,
            lexical_replay_fraction=args.lexical_replay_fraction,
            corpus_version=args.corpus_version,
        )
        if args.include_code_diff_waymark:
            from klab.corpus.code_diff_waymark import (
                append_code_diff_waymark_to_logic_corpus,
            )

            manifest = append_code_diff_waymark_to_logic_corpus(
                args.output,
                examples=args.code_diff_waymark_examples,
                seed=args.seed,
                include_spec=args.code_diff_include_spec,
                exec_verified_pairs_path=args.code_diff_exec_pairs_jsonl,
                max_repeats_per_spec=args.code_diff_max_repeats_per_spec,
            )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return
    if command == "compile-code-synth":
        from klab.corpus.code_synth_corpus import compile_code_synth_corpus

        manifest = compile_code_synth_corpus(
            args.output,
            examples=args.examples,
            seed=args.seed,
            validation_fraction=args.validation_fraction,
            lexical_replay_path=args.lexical_replay_path,
            lexical_replay_fraction=args.lexical_replay_fraction,
            core_family_weight=args.core_family_weight,
            hunk_fraction=args.hunk_fraction,
            hunk_style=args.hunk_style,
            localize_hunks=args.localize_hunks,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return
    if command == "compile-real-bugfix":
        from klab.corpus.real_bugfix_corpus import compile_real_bugfix_corpus

        manifest = compile_real_bugfix_corpus(
            args.sources,
            args.output,
            seed=args.seed,
            validation_fraction=args.validation_fraction,
            tokenizer_path=args.tokenizer,
            max_tokens=args.max_tokens,
            max_pairs=args.max_pairs,
            blend_code_synth_dir=args.blend_code_synth,
            real_fraction=args.real_fraction,
            lexical_replay_path=args.lexical_replay_path,
            lexical_replay_fraction=args.lexical_replay_fraction,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return
    if command == "compile-exec-bugfix":
        from klab.corpus.exec_verified_bugfix import compile_exec_verified_bugfix_corpus

        manifest = compile_exec_verified_bugfix_corpus(
            args.sources,
            args.output,
            seed=args.seed,
            max_functions=args.max_functions,
            max_mutants_per_fn=args.max_mutants_per_fn,
            timeout_s=args.timeout_s,
            min_lines=args.min_lines,
            max_lines=args.max_lines,
            workers=args.workers,
            include_multi_hunk=args.include_multi_hunk,
            tokenizer_path=args.tokenizer,
            max_tokens=args.max_tokens,
            hunk_fraction=args.hunk_fraction,
            hunk_style=args.hunk_style,
            localize_hunks=args.localize_hunks,
            blend_code_synth_dir=args.blend_code_synth,
            exec_repeat=args.exec_repeat,
            lexical_replay_path=args.lexical_replay_path,
            lexical_replay_fraction=args.lexical_replay_fraction,
            export_pairs_path=args.export_pairs_jsonl,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return
    if command == "filter-zero-identity":
        from klab.corpus.logic_compiler import filter_zero_identity_lexical_corpus

        manifest = filter_zero_identity_lexical_corpus(
            args.sources,
            args.output,
            max_bytes=args.max_bytes,
            validation_fraction=args.validation_fraction,
            validation_max_bytes=args.validation_max_bytes,
            weights=args.weights,
            exclude_jsonl=args.exclude_jsonl,
            workers=args.workers,
            seed=args.seed,
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))
        return
    if command == "study":
        from klab.corpus.study_evidence import study_page
        from klab.lab_mode import lab_root

        result = study_page(
            args.declaration,
            lab_root(root, args.lab_dir),
            args.runs_dir or root / "runs",
            result_id=args.result,
            offset=args.offset,
            limit=args.limit,
            budget=args.budget,
        )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "capability-interval":
        from klab.corpus.capability_sampler import plan_interval, record_consumption

        if args.interval_command == "plan":
            result = plan_interval(args.declaration, args.output, replay=args.replay)
        else:
            result = record_consumption(args.plan_dir, args.checkpoint)
        print(json.dumps(result, sort_keys=True))
        return
    if command == "mixture-lineage":
        from klab.corpus.recorded_mixture import recorded_mixture_lineage

        print(
            json.dumps(
                recorded_mixture_lineage(args.runs_dir or root / "runs", args.run_id),
                sort_keys=True,
            )
        )
        return
    if command == "operator":
        from klab.corpus.command_operators import (
            inspect_command_operator,
            plan_command_operator,
            run_command_operator,
        )

        if args.operator_command == "plan":
            result = plan_command_operator(root, args.declaration, replay=args.replay)
        elif args.operator_command == "run":
            result = run_command_operator(
                root,
                args.declaration,
                authorization=args.allow_command_operators,
                replay=args.replay,
            )
        else:
            result = inspect_command_operator(root, args.key)
        print(json.dumps(result, sort_keys=True))
        return
    if command == "mechanisms":
        from klab.corpus.mechanism_compile import (
            MechanismCompilation,
            compile_mechanisms,
            mechanism_memberships,
        )
        from klab.corpus.mechanisms import audit_mechanisms, simulate_mechanisms

        if args.mechanism_command == "simulate":
            result = simulate_mechanisms(root, args.declaration, plan_only=args.plan)
        elif args.mechanism_command == "compile":
            options = MechanismCompilation.model_validate_json(
                args.options.read_bytes()
            )
            result = compile_mechanisms(root, args.key, options, plan_only=args.plan)
        elif args.mechanism_command == "audit":
            result = audit_mechanisms(
                root, args.key, samples=args.samples, seed=args.seed
            )
        else:
            result = mechanism_memberships(
                root,
                args.key,
                args.release,
                max_inventory_bytes=args.max_inventory_bytes,
                max_scratch_bytes=args.max_scratch_bytes,
                max_output_bytes=args.max_output_bytes,
            )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "relations":
        from klab.corpus.relation_compile import CompileRelations, compile_relations
        from klab.corpus.relations import extract_relations, inspect_relations

        if args.relation_command == "anchor":
            from klab.corpus.relation_anchors import anchor_records

            result = anchor_records(args.declaration, args.source_root, args.output)
        elif args.relation_command == "extract":
            result = extract_relations(root, args.declaration, plan_only=args.plan)
        elif args.relation_command == "compile":
            options = CompileRelations.model_validate_json(args.options.read_bytes())
            result = compile_relations(root, args.key, options, plan_only=args.plan)
        elif args.relation_command == "compare":
            from klab.corpus.relation_comparison import compare_relations

            result = compare_relations(
                root,
                args.keys,
                args.tokenizer,
                max_bytes=args.max_bytes,
                workers=args.workers,
            )
        elif args.relation_command == "comparisons":
            from klab.corpus.relation_comparison import (
                comparison_inventory,
                read_comparison,
            )

            if args.key is None:
                result = comparison_inventory(
                    root,
                    limit=20 if args.limit is None else args.limit,
                    after=args.after,
                )
            else:
                if args.limit is not None or args.after is not None:
                    raise ValueError(
                        "limit and after apply to the comparison inventory"
                    )
                result = read_comparison(root, args.key)
        else:
            result = inspect_relations(
                root,
                args.key,
                entity=args.entity,
                assertion=args.assertion,
                unresolved=args.unresolved,
                limit=args.limit,
                after=args.after,
            )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "annotate-normalized":
        from klab.corpus.annotation_kinds import ANNOTATORS

        options = {}
        for value, name, kind in (
            (args.template_sample_documents, "sample_documents", "template-lines"),
            (args.template_min_support, "min_support", "template-lines"),
            (args.memoize_content, "memoize_content", "detected-language"),
        ):
            if value is not None:
                if args.kind != kind:
                    raise ValueError(f"annotation option {name} requires {kind}")
                options[name] = value
        result = ANNOTATORS[args.kind](
            root, args.partition, offset=args.offset, limit=args.limit, **options
        )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "audit-evidence":
        from klab.corpus.evidence_audit import audit_evidence

        print(json.dumps(audit_evidence(root, args.labels), sort_keys=True))
        return
    if command == "duplicate-groups":
        from klab.corpus.duplicate_review import review_groups, review_release_groups

        options = {
            "method": args.method,
            "group": args.group,
            "after": args.after,
            "limit": args.limit,
        }
        if args.release is not None:
            from klab.corpus.release_catalog import release_profile

            if args.project is not None or args.index_key is not None:
                raise ValueError("choose PROJECT INDEX_KEY or --release RELEASE")
            profile = release_profile(
                root, args.release, section="annotations", limit=1
            )
            result = review_release_groups(root, profile, **options)
        else:
            if args.project is None or args.index_key is None:
                raise ValueError(
                    "duplicate-groups requires PROJECT INDEX_KEY or --release RELEASE"
                )
            result = review_groups(
                root, load_project(args.project), args.index_key, **options
            )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "releases":
        from klab.corpus.release_catalog import release_catalog, release_profile

        if args.reference is None:
            if args.section is not None or args.offset is not None:
                raise ValueError(
                    "release section and offset require a release reference"
                )
            result = release_catalog(
                root, corpus_id=args.corpus_id, after=args.after, limit=args.limit
            )
        else:
            if args.corpus_id is not None or args.after is not None:
                raise ValueError("corpus ID and cursor filter the release list")
            result = release_profile(
                root,
                args.reference,
                section=args.section or "sources",
                offset=args.offset or 0,
                limit=args.limit,
            )
        print(json.dumps(result, sort_keys=True))
        return
    if command in {"artifacts", "release-prune"}:
        from klab.corpus.artifact_inventory import (
            normalized_inventory,
            prune_normalized_partitions,
            prune_shared_release_payloads,
            shared_release_inventory,
        )
        from klab.corpus.release_members import SHARED_STORES

        storage = next(
            (key for key, namespace in SHARED_STORES.items() if namespace == args.kind),
            None,
        )
        if command == "release-prune":
            if args.kind == "typed":
                from klab.corpus.typed_retention import prune_typed_artifacts

                if not args.artifact_id:
                    raise ValueError("typed prune requires --artifact-id KIND/KEY")
                result = prune_typed_artifacts(
                    root, artifacts=args.artifact_id, apply=args.apply
                )
            elif args.kind == "normalized":
                if args.partition is None:
                    raise ValueError("normalized prune requires --partition SOURCE/KEY")
                result = prune_normalized_partitions(
                    root, partitions=args.partition, apply=args.apply
                )
            else:
                if args.digest is None:
                    raise ValueError("shared release prune requires --digest SHA256")
                assert storage is not None
                result = prune_shared_release_payloads(
                    root, storage=storage, digests=args.digest, apply=args.apply
                )
            if args.json:
                print(json.dumps(result, sort_keys=True))
            else:
                print(f"Corpus prune {result['status']} ({result['store']})")
                for row in result["payloads"]:
                    print(
                        f"  {row['action']} {row['artifact_id']} ({row['bytes']:,} bytes)"
                    )
                if args.apply:
                    print(f"{result['pruned_bytes']:,} logical bytes removed")
                if result.get("reason"):
                    print(result["reason"])
                for problem in result.get("problems", ()):
                    print(f"  {problem['path']}  {problem['reason']}")
            if result["status"] in {"blocked", "partial"}:
                raise SystemExit(1)
            return
        if args.kind == "typed":
            from klab.corpus.typed_retention import (
                typed_artifact_detail,
                typed_inventory,
            )

            if (
                args.source_id is not None
                or args.build_references
                or args.release_references
            ):
                raise ValueError(
                    "typed inventory reports its retained dependencies without normalized filters"
                )
            if args.detail is not None:
                if args.after is not None or args.artifact_kind or args.unreferenced:
                    raise ValueError(
                        "artifact detail does not accept inventory filters"
                    )
                detail = typed_artifact_detail(
                    root, args.detail, offset=args.offset or 0, limit=args.limit
                )
                if args.json:
                    print(json.dumps(detail, sort_keys=True))
                else:
                    print(
                        f"{detail['artifact_id']} ({detail['bytes']:,} recorded bytes)"
                    )
                    print(
                        f"{detail['source_count']} sources, {detail['dependency_count']} dependencies"
                    )
                    for entry in (*detail["sources"], *detail["dependencies"]):
                        print(f"  {entry}")
                    if detail["next_offset"] is not None:
                        print(f"Next offset: {detail['next_offset']}")
                return
            if args.offset is not None:
                raise ValueError("artifact offset requires --detail")
            inventory = typed_inventory(
                root,
                limit=args.limit,
                after=args.after,
                unreferenced=args.unreferenced,
                artifact_kind=args.artifact_kind,
            )
            if args.json:
                print(json.dumps(inventory, sort_keys=True))
            else:
                retained = inventory["retained_bytes"]
                retained_text = f"{retained:,}" if retained is not None else "unknown"
                print(
                    f"{inventory['published_manifests']:,} typed artifacts, {retained_text} retained bytes"
                )
                print(f"Reference scan {inventory['scan_status']}")
                for row in inventory["artifacts"]:
                    print(
                        f"  {row['action']} {row['artifact_id']} ({row['bytes']:,} bytes)"
                    )
                for problem in inventory["problems"]:
                    print(f"  {problem['path']}  {problem['reason']}")
                if inventory["next_after"] is not None:
                    print(f"Next page --after {inventory['next_after']}")
            return
        if args.detail or args.artifact_kind or args.offset is not None:
            raise ValueError("typed artifact filters require --kind typed")
        if storage is not None:
            if args.source_id is not None:
                raise ValueError("--source-id applies to normalized partitions")
            if args.build_references:
                raise ValueError("--build-references applies to normalized partitions")
            inventory = shared_release_inventory(
                root,
                storage=storage,
                limit=args.limit,
                after=args.after,
                unreferenced=args.unreferenced,
            )
        else:
            if args.unreferenced:
                raise ValueError("--unreferenced requires a shared release inventory")
            inventory = normalized_inventory(
                root,
                source_id=args.source_id,
                limit=args.limit,
                after=args.after,
                release_references=args.release_references,
                build_references=args.build_references,
            )
        if args.json:
            print(json.dumps(inventory, sort_keys=True))
        else:
            if args.kind != "normalized":
                _print_shared_inventory(inventory)
            else:
                print(
                    f"{inventory['published_partitions']:,} normalized partitions, "
                    f"{inventory['retained_bytes']:,} retained bytes"
                )
                print(
                    f"{inventory['staging_directories']:,} staging directories, "
                    f"{inventory['disappeared_partitions']:,} partitions disappeared during scan"
                )
                if args.release_references or args.build_references:
                    print(f"Reference scan {inventory['scan_status']}")
                    for problem in inventory["problems"]:
                        print(f"  {problem['path']}  {problem['reason']}")
                for row in inventory["partitions"]:
                    counts = (
                        f"  {row['published_releases']:,} published, "
                        f"{row['staging_releases']:,} staged releases"
                        if row.get("published_releases") is not None
                        else ""
                    )
                    if row.get("published_builds") is not None:
                        counts += (
                            f"  {row['published_builds']:,} published, "
                            f"{row['staging_builds']:,} staged builds"
                        )
                    print(
                        f"{row['artifact_id']}  {row['retained_bytes']:,} bytes{counts}"
                    )
            if inventory["next_after"] is not None:
                print(f"Next page --after {inventory['next_after']}")
        return
    if command == "plan":
        from klab.corpus.release_members import ReleasePlacement

        if args.build is not None and args.reference_normalized_documents:
            raise ValueError(
                "normalized document references are selected during build planning"
            )
        placement = ReleasePlacement(
            stages=args.share_stage_artifacts,
            documents=args.share_document_artifacts,
            normalized_spans=args.reference_normalized_spans,
            lm_views=args.share_lm_views,
        )
        inspect_verification = (
            args.inspect_verification or args.cold or args.scratch_dir is not None
        )
        if args.build is not None:
            if args.inspect_storage or args.storage_canary is not None:
                raise ValueError(
                    "--inspect-storage requires a project for build planning"
                )
            from klab.corpus.freeze_planning import plan_freeze

            plan = plan_freeze(
                args.build,
                root,
                placement=placement,
                inspect_verification=inspect_verification,
            )
            if args.json:
                print(json.dumps(plan, sort_keys=True))
            else:
                _print_freeze_plan(plan)
            return
        if placement.stages or placement.documents or placement.lm_views:
            raise ValueError(
                "shared release placement requires --build for freeze planning"
            )
        if inspect_verification:
            raise ValueError("verification inspection requires --build")
        from klab.corpus.planning import plan_build

        plan = plan_build(
            load_project(args.project, verify_inputs=False),
            root,
            reference_normalized_spans=args.reference_normalized_spans,
            inspect_storage=args.inspect_storage,
            storage_canary=args.storage_canary,
            reference_normalized_documents=args.reference_normalized_documents,
        )
        if args.json:
            print(json.dumps(plan, sort_keys=True))
        elif plan["status"] == "planned":
            print(
                f"{plan['project_id']} native build {plan['build_id']} "
                f"({plan['build_state']})"
            )
            for stage in plan["stages"]:
                key = stage.get("computation_key")
                estimate = stage.get("verification_candidate_bytes")
                details = (
                    f" ({estimate:,} candidate verification bytes)"
                    if estimate is not None
                    else ""
                )
                if stage.get("reference_normalized_documents"):
                    details += " (references normalized document text and spans)"
                elif stage.get("reference_normalized_spans"):
                    details += " (references normalized evidence spans)"
                reason = stage.get("reason")
                print(
                    f"  {stage['id']}: {stage['action']}"
                    + (f" {key}" if key else "")
                    + details
                    + (f" ({reason})" if reason else "")
                )
                if stage["id"] == "views" and stage["action"] == "resume_candidate":
                    print(
                        f"    {stage['checkpoint_records']:,} checkpoints, "
                        f"{stage['committed_document_rows']:,} committed documents, "
                        f"{stage['verification_candidate_bytes']:,} prefix bytes to verify, "
                        f"{stage['uncommitted_tail_bytes']:,} uncommitted bytes"
                    )
            if storage := plan.get("storage_inspection"):
                _print_build_storage(storage)
            for source in plan["sources"]:
                print(source["source_id"])
                for partition in source["partitions"]:
                    print(
                        f"  {partition['action']} {partition['path']} ({partition['reason']})"
                    )
            if plan["build_state"] == "new":
                print(
                    f"{plan['normalization_source_bytes']:,} source bytes need normalization"
                )
            if plan.get("release_id") is not None:
                print(f"Existing release {plan['release_id']}")
            print(
                "Build verifies cache candidates before reuse. Scratch is unestimated."
            )
        else:
            print(f"{plan['project_id']} {plan['status']} ({plan['reason']})")
        return
    if command == "plan-wikimedia-ranges":
        from klab.corpus.wikimedia_ranges import plan_wikimedia_ranges

        project = load_project(args.project)
        source = next(
            (source for source in project.sources if source.id == args.source_id), None
        )
        if source is None:
            raise ValueError("exact declared source ID required")
        plan = plan_wikimedia_ranges(
            source,
            args.dump,
            args.index,
            index_sha256=args.index_sha256,
            max_index_bytes=args.max_index_bytes,
            max_index_expanded_bytes=args.max_index_expanded_bytes,
            max_members=args.max_members,
        )
        print(json.dumps(asdict(plan), sort_keys=True))
        return
    if command in {"cache-fill", "cache-list", "cache-prune"}:
        from klab.corpus.transport_cache import TransportCache, resolve_transport_cache

        cache_root = resolve_transport_cache(args.transport_cache)
        if cache_root is None:
            raise ValueError(
                "no transport cache: pass --transport-cache or set KLAB_TRANSPORT_CACHE"
            )
        if command == "cache-fill":
            from klab.corpus.acquisition import fill_transport_cache

            result = fill_transport_cache(
                load_project(Path(args.project)),
                root,
                transport_cache=cache_root,
                source_id=args.source_id,
            )
        elif command == "cache-list":
            result = TransportCache(cache_root).entries(verify=args.verify)
        else:
            result = TransportCache(cache_root).prune()
        print(json.dumps(result, sort_keys=True, default=str))
        return
    if command == "staging-prune":
        from klab.corpus.acquisition import prune_acquisition_staging

        result = prune_acquisition_staging(
            load_project(args.project),
            root,
            args.source_id,
            args.generation,
            apply=args.apply,
        )
        print(json.dumps(result, sort_keys=True))
        return
    verification = (
        verification_options(root, cold=getattr(args, "cold", False))
        if command in {"acquire", "build", "freeze", "export"}
        and not (command == "acquire" and args.source_id is not None)
        else {}
    )
    if command == "preview":
        from klab.corpus.preview import preview

        print(
            json.dumps(
                preview(
                    Path(args.declaration), Path(args.input_root), Path(args.output)
                ),
                sort_keys=True,
            )
        )
        return
    if command == "tokenizer-bakeoff":
        from klab.corpus.tokenizer_bakeoff import bakeoff

        print(
            bakeoff(
                Path(args.declaration),
                Path(args.output),
                work_root=root,
                hidden_dim=args.hidden_dim,
                model_config=Path(args.model_config) if args.model_config else None,
            )
        )
        return
    if command == "budget-init":
        from klab.corpus.transport_budget import TransportBudget

        project = load_project(Path(args.project))
        ledger = TransportBudget.initialize(
            root / "corpora" / project.config.id / "transport-budget.sqlite", project
        )
        print(json.dumps(ledger.receipt(), sort_keys=True))
        return
    if command == "budget-release-gate":
        from klab.corpus.transport_budget import TransportBudget

        project = load_project(Path(args.project))
        ledger = TransportBudget(
            root / "corpora" / project.config.id / "transport-budget.sqlite", project
        )
        print(
            json.dumps(
                ledger.release_gate(Path(args.report), Path(args.review)),
                sort_keys=True,
            )
        )
        return
    if command == "budget-status":
        from klab.corpus.transport_budget import TransportBudget

        project = load_project(Path(args.project))
        ledger = TransportBudget(
            root / "corpora" / project.config.id / "transport-budget.sqlite", project
        )
        print(json.dumps(ledger.receipt(), sort_keys=True))
        return
    if command in (
        "budget-observe-time",
        "budget-observe-storage",
        "budget-observe-network",
    ):
        from klab.corpus.transport_budget import TransportBudget

        project = load_project(Path(args.project))
        ledger = TransportBudget(
            root / "corpora" / project.config.id / "transport-budget.sqlite", project
        )
        if command == "budget-observe-time":
            ledger.observe_time(owner=args.owner, reference=args.approval_reference)
        elif command == "budget-observe-network":
            ledger.observe_network(owner=args.owner, reference=args.approval_reference)
        else:
            ledger.observe_storage(
                owner=args.owner,
                reference=args.approval_reference,
                min_free_bytes=args.min_free_bytes,
            )
        print(json.dumps(ledger.receipt(), sort_keys=True))
        return
    if command == "render-declaration":
        from klab.corpus.declaration_render import render_declaration

        print(
            json.dumps(
                render_declaration(
                    Path(args.template),
                    args.values_json,
                    Path(args.output),
                    root,
                    workspace_baseline=(
                        Path(args.workspace_baseline)
                        if args.workspace_baseline is not None
                        else None
                    ),
                ),
                sort_keys=True,
            )
        )
        return
    if command == "alias-snapshot":
        from klab.corpus.acquisition import alias_verified_snapshot

        project = load_project(Path(args.project))
        print(
            json.dumps(
                alias_verified_snapshot(
                    project,
                    root,
                    source_id=args.source_id,
                    snapshot=Path(args.snapshot),
                ),
                sort_keys=True,
            )
        )
        return
    if command == "admission-draft":
        from klab.corpus.admission_draft import draft_admission_manifest

        project = load_project(Path(args.project))
        result = draft_admission_manifest(
            project,
            root,
            Path(args.template),
            Path(args.policy_document),
            Path(args.output),
        )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "inspect-admission":
        from klab.corpus.admission_inspection import inspect_admission

        project_path = Path(args.project)
        result = inspect_admission(
            load_project(project_path),
            project_path,
            root,
            Path(args.draft),
            Path(args.policy_document),
            Path(args.selection),
            Path(args.output),
            max_input_bytes=args.max_input_bytes,
            max_excerpt_bytes=args.max_excerpt_bytes,
            max_output_bytes=args.max_output_bytes,
        )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "split-inventory":
        from klab.corpus.split_inventory import write_split_inventory

        project = load_project(Path(args.project))
        print(
            json.dumps(
                write_split_inventory(project, root, Path(args.output)), sort_keys=True
            )
        )
        return
    if command == "freeze-splits":
        from klab.corpus.split_freeze import freeze_splits

        project = load_project(Path(args.project))
        result = freeze_splits(
            project,
            root,
            Path(args.inventory),
            Path(args.clusters),
            Path(args.output),
            recover=args.recover,
            reuse_completed_preparation=getattr(
                args, "reuse_completed_preparation", False
            ),
        )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "finalize-family-inventory":
        from klab.corpus.split_freeze import finalize_family_inventory

        result = finalize_family_inventory(
            Path(args.release), Path(args.splits), Path(args.output)
        )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "derive-family-inventory":
        from klab.corpus.declared_family_inventory import derive_family_inventory

        print(json.dumps(derive_family_inventory(Path(args.mixture)), sort_keys=True))
        return
    if command == "audit-protected-lineage":
        from klab.corpus.protected_lineage import audit_protected_lineage

        result = audit_protected_lineage(
            Path(args.prior_release),
            Path(args.candidate_release),
            Path(args.prior_inventory),
            Path(args.candidate_inventory),
            Path(args.profile),
            Path(args.suite),
            Path(args.output),
        )
        print(json.dumps(result, sort_keys=True))
        if result["status"] != "PASS":
            raise ValueError("protected evaluation lineage collision")
        return
    if command in {"inspect-links", "inspect-entities"}:
        from klab.corpus.mixture import inspect_mixture_neighborhood

        result = inspect_mixture_neighborhood(
            Path(args.declaration),
            Path(args.output),
            args.lookup,
            kind=command.removeprefix("inspect-"),
            after=args.after,
            limit=args.limit,
        )
        print(json.dumps(result, sort_keys=True))
        return
    if command in {"materialize-mixture", "verify-mixture"}:
        from klab.corpus.mixture import (
            inspect_mixture_transfer,
            materialize_mixture,
            mixture_train_file,
            verify_mixture,
        )

        declaration, output = Path(args.declaration), Path(args.output)
        transfer = {}
        if command == "materialize-mixture":
            result = materialize_mixture(declaration, output)
        elif args.inspect_transfer:
            result, plan = inspect_mixture_transfer(
                declaration, output, audit=args.audit, reseal=args.reseal
            )
            transfer = {"transfer": plan}
        else:
            result = verify_mixture(
                declaration, output, audit=args.audit, reseal=args.reseal
            )
        print(
            json.dumps(
                {
                    "status": "verified",
                    "complete": True,
                    **(
                        {
                            "reseal": (
                                "output matches its declared ordering of the verified base selection; "
                                "use --audit for independent replay"
                                if "sequence_order" in result
                                else "output byte-identical to its receipt and "
                                "receipt matches this declaration; schedule NOT replayed "
                                "(use --audit for independent replay)"
                            )
                        }
                        if getattr(args, "reseal", False)
                        else {}
                    ),
                    "release_id": result["release_id"],
                    "receipt_path": str(Path(args.output).resolve() / "receipt.json"),
                    (
                        "train_schedule_path"
                        if "token_schedule" in result
                        else "train_tokens_path"
                    ): str(Path(args.output).resolve() / mixture_train_file(result)),
                    "records": result["records"],
                    "actual_target_tokens": result["actual_target_tokens"],
                    **transfer,
                    **{
                        key: result[key]
                        for key in ("stratum_exposures", "row_layout", "sequence_order")
                        if key in result
                    },
                },
                sort_keys=True,
            )
        )
        return
    if command in {"acquire", "build"}:
        reuse = command == "build" and getattr(
            args, "reuse_completed_preparation", False
        )
        project = load_project(Path(args.project), verify_inputs=not reuse)
        if command == "build":
            canary = _canary_sample(args)
            built = build(
                project,
                root,
                offline=args.offline,
                reuse_completed_preparation=reuse,
                keep_stages=args.keep_stages,
                canary=canary,
                reference_normalized_spans=args.reference_normalized_spans,
                reference_normalized_documents=args.reference_normalized_documents,
                **verification,
            )
            if canary is None:
                print(built)
            else:
                report = json.loads((built / "report.json").read_text())
                print(
                    json.dumps(
                        {
                            "canary": "passed",
                            "build": str(built),
                            "sample": asdict(canary),
                            "source_ledger": report["source_ledger"],
                        },
                        sort_keys=True,
                    )
                )
            return
        from klab.corpus.bounded_metadata import metadata_operation

        # Keep disk-backed receipt rows alive through verification and output.
        # Per-source acquisition retains its existing compact-result path.
        operation = (
            metadata_operation(
                root / "corpora" / project.config.id / "metadata-scratch",
                max_database_bytes=None,
            )
            if args.source_id is None
            else nullcontext()
        )
        if args.summary and not args.require_existing:
            raise ValueError("compact acquisition summary requires --require-existing")
        with operation:
            result = acquire(
                project,
                root,
                offline=args.offline,
                source_id=args.source_id,
                max_new_bytes=args.max_new_bytes,
                min_free_bytes=args.min_free_bytes,
                plan_only=args.plan,
                require_existing=args.require_existing,
                transport_cache=args.transport_cache,
                wikimedia_prefetch_bytes=args.wikimedia_prefetch_bytes,
                wikimedia_parse_bytes=args.wikimedia_parse_bytes,
                wikimedia_checkpoint_members=args.wikimedia_checkpoint_members,
                **verification,
            )
            if args.require_existing:
                result = {
                    "status": "existing_snapshots_verified",
                    "complete": True,
                    "project_id": result["project_id"],
                    "source_count": len(result["sources"]),
                    "lock_path": str(
                        root / "corpora" / project.config.id / "acquisition.json"
                    ),
                }
            encoder = json.JSONEncoder(sort_keys=True, default=str)
            for part in encoder.iterencode(result):
                sys.stdout.write(part)
            sys.stdout.write("\n")
        return
    if command == "freeze":
        print(
            publication.freeze(
                Path(args.build),
                root,
                reuse_completed_preparation=args.reuse_completed_preparation,
                share_stage_artifacts=args.share_stage_artifacts,
                share_document_artifacts=args.share_document_artifacts,
                reference_normalized_spans=args.reference_normalized_spans,
                share_lm_views=args.share_lm_views,
                **verification,
            )
        )
        return
    if command == "verify-export":
        from klab.config.loading import load_config
        from klab.corpus.export import verify_release_export

        config = load_config(Path(args.config))
        print(json.dumps(verify_release_export(config.dataset), sort_keys=True))
        return
    release = publication.resolve_release_reference(args.release, root)
    if command == "measure-tokens":
        from klab.corpus.token_denominator import measure_source_tokens

        raw_release = Path(args.release)
        is_reference = "@" in args.release and not (
            raw_release.exists() or raw_release.is_symlink()
        )
        result = measure_source_tokens(
            release if is_reference else raw_release,
            Path(args.tokenizer),
            Path(args.policy),
            Path(args.output),
            tokenizer_origin_release=(
                publication.resolve_release_reference(
                    args.tokenizer_origin_release, root
                )
                if args.tokenizer_origin_release is not None
                else None
            ),
            family_inventory=(
                Path(args.family_inventory)
                if args.family_inventory is not None
                else None
            ),
            batch_documents=args.batch_documents,
            batch_source_bytes=args.batch_source_bytes,
        )
        print(json.dumps(result, sort_keys=True))
        return
    if command == "export":
        print(
            export_release(
                release,
                args.view,
                Path(args.base_run_config),
                args.vocab_size,
                root,
                min_frequency=args.min_frequency,
                **verification,
            )
        )
        return
    if command in {"sample", "review"}:
        result = getattr(publication, command)(
            release,
            domain=args.domain,
            kind=args.kind,
            status=args.status,
            limit=args.limit,
        )
    elif command == "lineage":
        result = publication.lineage(release, args.record_id)
    elif command == "describe":
        result = publication.describe(
            release, tokenizer=args.tokenizer, mixture=args.mixture
        )
    elif command == "publication":
        from klab.corpus.publication import publication_manifest

        result = publication_manifest(release)
    elif command == "sources":
        result = publication.sources(release)
    elif command == "audit":
        result = publication.audit(release)
    elif command == "near-duplicates":
        from klab.corpus.near_duplicates import audit_release

        caps = {
            name: value
            for name, value in (
                ("max_heldout_documents", args.max_heldout_documents),
                ("max_heldout_shingles", args.max_heldout_shingles),
                ("max_candidates", args.max_candidates),
                ("min_jaccard", args.min_jaccard),
                ("boilerplate_heldout_documents", args.boilerplate_heldout_documents),
                ("boilerplate_sample_documents", args.boilerplate_sample_documents),
                ("boilerplate_sample_stride", args.boilerplate_sample_stride),
                ("boilerplate_min_share", args.boilerplate_min_share),
            )
            if value is not None
        }
        result = audit_release(
            release,
            checkpoint_dir=(args.scratch_dir or root / "scratch") / "near-duplicates",
            checkpoint_every=args.checkpoint_every,
            workers=min(args.workers or 8, os.cpu_count() or 1),
            shard_bytes=args.shard_bytes,
            template_aware=args.template_aware,
            retain_evidence=args.retain_evidence,
            passage_words=args.passage_words,
            list_template_pairs=args.list_template_pairs,
            **caps,
        )
    else:
        result = publication.consumers(release, args.runs_dir)
    print(json.dumps(result, sort_keys=True))


def add_commands(commands: argparse._SubParsersAction) -> None:
    from klab.corpus.annotation_kinds import ANNOTATORS
    from klab.corpus.release_catalog import RELEASE_SECTIONS
    from klab.corpus.release_members import SHARED_STORES

    corpus = commands.add_parser(
        "corpus", help="Acquire, derive, freeze and inspect corpus releases"
    )
    sub = corpus.add_subparsers(dest="corpus_command", required=True)
    study = sub.add_parser(
        "study", help="Verify a page of a pinned Corpus study's development results"
    )
    study.add_argument("declaration", type=Path)
    study.add_argument("--lab-dir", type=Path)
    study.add_argument("--runs-dir", type=Path)
    study.add_argument("--result", help="Result ID in the study declaration")
    study.add_argument("--offset", type=int, default=0)
    study.add_argument("--limit", type=int, default=20)
    study.add_argument(
        "--budget",
        type=int,
        help="Restrict generated answers to this completion budget",
    )
    study.set_defaults(handler=_handle)
    interval = sub.add_parser(
        "capability-interval",
        help="Plan and audit exact checkpoint-scoped Corpus intervals",
    )
    commands = interval.add_subparsers(dest="interval_command", required=True)
    plan = commands.add_parser("plan", help="Materialize a bounded sampling decision")
    plan.add_argument("declaration", type=Path)
    plan.add_argument("--output", type=Path, required=True)
    plan.add_argument("--replay", type=Path)
    plan.set_defaults(handler=_handle)
    consumed = commands.add_parser(
        "consumed", help="Prove an interval's committed target counts"
    )
    consumed.add_argument("plan_dir", type=Path)
    consumed.add_argument("--checkpoint", type=Path, required=True)
    consumed.set_defaults(handler=_handle)
    lineage = sub.add_parser(
        "mixture-lineage", help="Read the mixture lineage pinned by a saved run"
    )
    lineage.add_argument("run_id")
    lineage.add_argument(
        "--runs-dir", type=Path, help="Selected run store (default WORK_DIR/runs)"
    )
    lineage.set_defaults(handler=_handle)
    operator = sub.add_parser(
        "operator", help="Plan, run and inspect explicitly authorized Corpus commands"
    )
    operator_sub = operator.add_subparsers(dest="operator_command", required=True)
    operator_plan = operator_sub.add_parser(
        "plan", help="Resolve command pins and approval without running code"
    )
    operator_run = operator_sub.add_parser(
        "run", help="Run or replay an approved command"
    )
    for action in (operator_plan, operator_run):
        action.add_argument("declaration", type=Path)
        action.add_argument("--replay", help="Artifact key of the result to replay")
    operator_run.add_argument(
        "--allow-command-operators",
        metavar="APPROVAL",
        help="Exact authorization printed by the corresponding plan",
    )
    operator_inspect = operator_sub.add_parser(
        "inspect", help="Verify and inspect published output by artifact key"
    )
    operator_inspect.add_argument("key")
    for action in (operator_plan, operator_run, operator_inspect):
        action.add_argument("--work-dir", type=Path)
        action.add_argument(
            "--cold",
            action="store_true",
            help="Verify every byte and refresh the receipt",
        )
        action.set_defaults(handler=_handle)
    mechanisms = sub.add_parser(
        "mechanisms", help="Simulate, compile and audit procedural worlds"
    )
    mechanism_sub = mechanisms.add_subparsers(dest="mechanism_command", required=True)
    simulate = mechanism_sub.add_parser(
        "simulate", help="Publish observations from pinned worlds"
    )
    simulate.add_argument("declaration", type=Path)
    simulate.add_argument("--plan", action="store_true")
    add_workers_flag(simulate)
    curriculum = mechanism_sub.add_parser(
        "compile", help="Compile a split-scoped procedural curriculum"
    )
    curriculum.add_argument("key")
    curriculum.add_argument("options", type=Path)
    curriculum.add_argument("--plan", action="store_true")
    audit = mechanism_sub.add_parser(
        "audit", help="Select and replay a bounded sample of worlds"
    )
    audit.add_argument("key")
    audit.add_argument("--samples", type=int, default=20)
    audit.add_argument("--seed", type=int, default=0)
    memberships = mechanism_sub.add_parser(
        "memberships", help="Bind mechanisms to verified TRAIN release documents"
    )
    memberships.add_argument("key")
    memberships.add_argument("release", type=Path)
    for option in ("max-inventory-bytes", "max-scratch-bytes", "max-output-bytes"):
        memberships.add_argument(f"--{option}", type=int, required=True)
    for action in (simulate, curriculum, audit, memberships):
        action.add_argument("--work-dir", type=Path)
        action.add_argument(
            "--cold",
            action="store_true",
            help="Verify every byte and refresh the receipt",
        )
        action.set_defaults(handler=_handle)
    relations = sub.add_parser(
        "relations", help="Extract, compile and inspect typed assertions"
    )
    relation_sub = relations.add_subparsers(dest="relation_command", required=True)
    anchor = relation_sub.add_parser(
        "anchor", help="Materialize reviewed assertions from pinned source anchors"
    )
    anchor.add_argument("declaration", type=Path)
    anchor.add_argument("--source-root", type=Path, required=True)
    anchor.add_argument("--output", type=Path, required=True)
    anchor.set_defaults(handler=_handle, work_dir=None)
    extract = relation_sub.add_parser(
        "extract", help="Build an index from pinned source shards"
    )
    extract.add_argument("declaration", type=Path)
    extract.add_argument("--plan", action="store_true")
    compile_command = relation_sub.add_parser(
        "compile", help="Compile relational representations into training text"
    )
    compile_command.add_argument("key")
    compile_command.add_argument("options", type=Path)
    compile_command.add_argument("--plan", action="store_true")
    inspect = relation_sub.add_parser(
        "inspect", help="Read coverage and paginated assertions or evidence"
    )
    inspect.add_argument("key")
    query = inspect.add_mutually_exclusive_group()
    query.add_argument("--entity")
    query.add_argument("--assertion")
    query.add_argument("--unresolved", action="store_true")
    inspect.add_argument("--after", type=int, default=0)
    inspect.add_argument("--limit", type=int, default=50)
    comparison = relation_sub.add_parser(
        "compare", help="Compare verified relational artifacts with one tokenizer"
    )
    comparison.add_argument("keys", nargs="+")
    comparison.add_argument("--tokenizer", type=Path, required=True)
    comparison.add_argument("--max-bytes", type=int, required=True)
    add_workers_flag(comparison)
    comparisons = relation_sub.add_parser(
        "comparisons", help="List or read saved representation comparisons"
    )
    comparisons.add_argument("key", nargs="?", metavar="KEY")
    comparisons.add_argument("--limit", type=int)
    comparisons.add_argument("--after")
    for command in (extract, compile_command, inspect, comparison, comparisons):
        command.add_argument("--work-dir", type=Path)
        command.add_argument(
            "--cold",
            action="store_true",
            help="Verify every byte and refresh the receipt",
        )
        command.set_defaults(handler=_handle)
    add_workers_flag(extract)
    command = sub.add_parser(
        "artifacts", help="Inspect shared Corpus storage and release references"
    )
    command.add_argument(
        "--kind",
        choices=("normalized", "typed", *SHARED_STORES.values()),
        default="normalized",
    )
    command.add_argument("--source-id")
    command.add_argument("--limit", type=int, default=100)
    command.add_argument("--after", help="Continue after a key from this inventory")
    command.add_argument("--artifact-kind", help="Page only this typed artifact kind")
    command.add_argument(
        "--detail", metavar="KIND/KEY", help="Inspect one typed artifact's metadata"
    )
    command.add_argument("--offset", type=int, help="Continue a typed detail page")
    command.add_argument(
        "--release-references",
        action="store_true",
        help="Look up published and staged release references for normalized partitions",
    )
    command.add_argument(
        "--build-references",
        action="store_true",
        help="Look up build and release references for normalized partitions",
    )
    command.add_argument(
        "--unreferenced",
        action="store_true",
        help="Preview shared payloads without an observed release reference",
    )
    command.add_argument("--json", action="store_true")
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "annotate-normalized", help="Build and inspect typed normalized annotations"
    )
    command.add_argument("partition", metavar="SOURCE/KEY")
    command.add_argument(
        "--kind",
        choices=tuple(ANNOTATORS),
        default="text-statistics",
    )
    command.add_argument("--offset", type=int, default=0)
    command.add_argument("--template-sample-documents", type=int)
    command.add_argument("--template-min-support", type=int)
    command.add_argument("--memoize-content", action="store_true", default=None)
    command.add_argument(
        "--limit", type=int, default=0, help="Rows to inspect, or zero for a summary"
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "audit-evidence", help="Score a labeled sample against Corpus evidence"
    )
    command.add_argument("labels", type=Path, metavar="LABELS.json")
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "duplicate-groups", help="Page verified native duplicate groups and decisions"
    )
    command.add_argument("project", type=Path, nargs="?", metavar="PROJECT")
    command.add_argument("index_key", nargs="?", metavar="INDEX_KEY")
    command.add_argument(
        "--release",
        metavar="RELEASE",
        help="Use a published release's index and policy",
    )
    command.add_argument(
        "--method", choices=("raw", "normalized"), default="normalized"
    )
    command.add_argument(
        "--group", metavar="SHA256", help="Page the members of a single group"
    )
    command.add_argument(
        "--after", help="Continue from the prior page's next_after value"
    )
    command.add_argument("--limit", type=int, default=100)
    command.add_argument(
        "--cold", action="store_true", help="Verify the retained stage bytes"
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "releases", help="Browse a page of published release metadata"
    )
    command.add_argument("reference", nargs="?", metavar="RELEASE")
    command.add_argument("--corpus-id")
    command.add_argument(
        "--after", help="Continue a release list from its next_after value"
    )
    command.add_argument("--section", choices=RELEASE_SECTIONS)
    command.add_argument("--offset", type=int, help="Continue a release detail page")
    command.add_argument("--limit", type=int, default=20)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "release-prune",
        help="Preview or remove explicitly selected unreferenced Corpus artifacts",
    )
    command.add_argument(
        "--kind",
        choices=("normalized", "typed", *SHARED_STORES.values()),
        required=True,
    )
    selected = command.add_mutually_exclusive_group(required=True)
    selected.add_argument("--digest", action="append", metavar="SHA256")
    selected.add_argument("--partition", action="append", metavar="SOURCE/KEY")
    selected.add_argument("--artifact-id", action="append", metavar="KIND/KEY")
    command.add_argument("--apply", action="store_true")
    command.add_argument("--json", action="store_true")
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "plan", help="Estimate native normalization or freeze work from local metadata"
    )
    planned = command.add_mutually_exclusive_group(required=True)
    planned.add_argument("project", type=Path, nargs="?")
    planned.add_argument(
        "--build", type=Path, help="Plan the freeze of an existing build"
    )
    command.add_argument(
        "--share-stage-artifacts",
        action="store_true",
        help="Plan shared transform output placement",
    )
    command.add_argument(
        "--share-document-artifacts",
        action="store_true",
        help="Plan shared document and span placement",
    )
    command.add_argument(
        "--share-lm-views",
        action="store_true",
        help="Plan shared language-model view placement",
    )
    command.add_argument(
        "--reference-normalized-documents",
        action="store_true",
        help="Retain only release document metadata and reference normalized text and spans",
    )
    command.add_argument(
        "--reference-normalized-spans",
        action="store_true",
        help="Plan a build or freeze that references native normalized evidence spans",
    )
    command.add_argument(
        "--inspect-verification",
        action="store_true",
        help="Inspect signed verification receipts and available scratch for freeze",
    )
    command.add_argument(
        "--inspect-storage",
        action="store_true",
        help="Inspect known build output bytes, prior stage footprints and storage capacity",
    )
    command.add_argument(
        "--storage-canary",
        type=Path,
        metavar="BUILD",
        help="Calibrate storage inspection from a matching published canary build",
    )
    command.add_argument(
        "--scratch-dir",
        type=Path,
        help="Inspect this scratch location and its retained row indexes",
    )
    command.add_argument(
        "--cold",
        action="store_true",
        help="Plan verification from the bytes",
    )
    command.add_argument("--json", action="store_true")
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "plan-wikimedia-ranges",
        help="Verify a pinned local Wikimedia dump and its multistream index",
    )
    command.add_argument("project", type=Path)
    command.add_argument("--source-id", required=True)
    command.add_argument("--dump", type=Path, required=True)
    command.add_argument("--index", type=Path, required=True)
    command.add_argument("--index-sha256", required=True)
    command.add_argument("--max-index-bytes", type=int, required=True)
    command.add_argument("--max-index-expanded-bytes", type=int, required=True)
    command.add_argument("--max-members", type=int, required=True)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "preview", help="Preview pinned JSONL bytes without admission or copies"
    )
    command.add_argument("declaration")
    command.add_argument("--input-root", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(handler=_handle)
    for name in ("acquire", "build"):
        command = sub.add_parser(name)
        command.add_argument("project")
        command.add_argument("--offline", action="store_true")
        command.add_argument("--transport-cache", type=Path, help=_CACHE_HELP)
        command.add_argument(
            "--cold",
            action="store_true",
            help="Hash every snapshot from its bytes instead of reusing a signed receipt",
        )
        if name == "build":
            command.add_argument(
                "--reference-normalized-documents",
                action="store_true",
                help="Write an overlay over verified normalized document text and spans",
            )
            command.add_argument(
                "--reference-normalized-spans",
                action="store_true",
                help="Build with references to normalized spans and skip writing a flat copy",
            )
            command.add_argument(
                "--reuse-completed-preparation",
                action="store_true",
                help="Reuse completed local preparation and record deferred source re-audit",
            )
            command.add_argument(
                "--canary",
                action="store_true",
                help="Run the whole pipeline on a small deterministic sample into "
                "WORK/scratch/canary, never into builds, to surface policy and data failures early",
            )
            for flag, meaning in (
                ("canary-files", "rights-eligible files per source"),
                ("canary-rows", "rows of each JSONL file"),
                ("canary-bytes", "bytes of files per source"),
            ):
                command.add_argument(
                    f"--{flag}",
                    type=int,
                    metavar="N",
                    help=f"With --canary: sample at most N {meaning}",
                )
            command.add_argument(
                "--keep-stages",
                type=int,
                default=0,
                metavar="N",
                help="Keep the newest N index and dedup checkpoints after a successful build (default 0)",
            )
        if name == "acquire":
            add_workers_flag(command)
            command.add_argument(
                "--wikimedia-prefetch-bytes",
                type=int,
                default=0,
                metavar="N",
                help="Additional expanded bytes for indexed Wikimedia decode lookahead (default 0)",
            )
            command.add_argument(
                "--wikimedia-parse-bytes",
                type=int,
                default=0,
                metavar="N",
                help="Candidate JSONL bytes across Wikimedia parse workers (default 0, decode only)",
            )
            command.add_argument(
                "--wikimedia-checkpoint-members",
                type=int,
                default=1,
                metavar="1..64",
                help="Maximum indexed Wikimedia members per extraction commit (default 1)",
            )
            command.add_argument(
                "--summary",
                action="store_true",
                help="Print a compact result for existing-snapshot finalization",
            )
            command.add_argument(
                "--require-existing",
                action="store_true",
                help="Finalize only from already verified snapshots; never fetch or reconstruct missing sources",
            )
            command.add_argument(
                "--source-id",
                help="Acquire one exact pinned-transfer source declaration",
            )
            command.add_argument(
                "--max-new-bytes",
                type=int,
                help="Remaining native path-growth allowance for this step",
            )
            command.add_argument(
                "--min-free-bytes",
                type=int,
                help="Required filesystem free-space floor",
            )
            command.add_argument(
                "--plan",
                action="store_true",
                help="Verify source-step admission without writes or network",
            )
        command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "budget-init", help="Start one durable pinned-transfer transport attempt"
    )
    command.add_argument("project")
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "budget-release-gate",
        help="Record separately authorized review of the initial transfer feasibility gate",
    )
    command.add_argument("project")
    command.add_argument("--report", required=True)
    command.add_argument("--review", required=True)
    command.set_defaults(handler=_handle)
    command = sub.add_parser("budget-status", help="Read the existing transport budget")
    command.add_argument("project")
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "cache-fill",
        help="Download every declared body into the transport cache; make no snapshot",
    )
    command.add_argument("project")
    command.add_argument("--source-id", help="Fill one source only")
    command.add_argument("--transport-cache", type=Path, help=_CACHE_HELP)
    command.set_defaults(handler=_handle)
    command = sub.add_parser("cache-list", help="List transport cache entries")
    command.add_argument(
        "--verify", action="store_true", help="Re-hash every entry and report its state"
    )
    command.add_argument("--transport-cache", type=Path, help=_CACHE_HELP)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "cache-prune",
        help="Remove corrupt entries, unreferenced bodies and stale scratch; never a valid entry",
    )
    command.add_argument("--transport-cache", type=Path, help=_CACHE_HELP)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "staging-prune", help="Preview or remove one superseded acquisition checkpoint"
    )
    command.add_argument("project")
    command.add_argument("--source-id", required=True)
    command.add_argument("--generation", required=True)
    command.add_argument(
        "--apply", action="store_true", help="Remove the selected generation"
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "budget-observe-time",
        help="Record elapsed transport time without an overall expiry for this corpus ledger",
    )
    command.add_argument("project")
    command.add_argument("--owner", required=True)
    command.add_argument("--approval-reference", required=True)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "budget-observe-network",
        help="Observe local network bytes and explicit retries without cumulative quotas",
    )
    command.add_argument("project")
    command.add_argument("--owner", required=True)
    command.add_argument("--approval-reference", required=True)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "budget-observe-storage",
        help="Observe corpus storage usage without a retained or cumulative quota",
    )
    command.add_argument("project")
    command.add_argument("--owner", required=True)
    command.add_argument("--approval-reference", required=True)
    command.add_argument("--min-free-bytes", type=int, required=True)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "render-declaration", help="Render one bounded JSON/YAML declaration"
    )
    command.add_argument("--template", required=True)
    command.add_argument("--values-json", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--workspace-baseline")
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "alias-snapshot", help="Cold-verify and alias one immutable retained snapshot"
    )
    command.add_argument("project")
    command.add_argument("--source-id", required=True)
    command.add_argument("--snapshot", required=True)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "admission-draft",
        help="Draft complete conservative decisions from verified acquired snapshots",
    )
    command.add_argument("project")
    command.add_argument("--template", required=True)
    command.add_argument("--policy-document", required=True)
    command.add_argument("--output", required=True)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "inspect-admission",
        help="Inspect a bounded deterministic sample before admission",
    )
    command.add_argument("project")
    for flag in ("draft", "policy-document", "selection", "output"):
        command.add_argument("--" + flag, required=True)
    command.add_argument("--max-input-bytes", type=int, required=True)
    command.add_argument("--max-excerpt-bytes", type=int, required=True)
    command.add_argument("--max-output-bytes", type=int, required=True)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "split-inventory", help="Record pre-build IDs from verified source snapshots"
    )
    command.add_argument("project")
    command.add_argument("--output", required=True)
    command.add_argument("--json", action="store_true")
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "finalize-family-inventory",
        help="Bind kept release documents to reviewed, frozen family assignments",
    )
    command.add_argument("release")
    command.add_argument("--splits", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--json", action="store_true")
    _verification_flags(command)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "derive-family-inventory",
        help="Write a mixture's family inventory for a release with declared splits",
    )
    command.add_argument("mixture")
    command.add_argument("--json", action="store_true")
    _verification_flags(
        command,
        scratch_help="Keep resumable inventory segments in this directory. "
        "Without it, use temporary space beside the inventory output",
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "audit-protected-lineage",
        help="Verify protected evaluation documents against a candidate release",
    )
    for field in (
        "prior-release",
        "candidate-release",
        "prior-inventory",
        "candidate-inventory",
        "profile",
        "suite",
        "output",
    ):
        command.add_argument(f"--{field}", required=True)
    command.add_argument("--json", action="store_true")
    _verification_flags(
        command,
        scratch_help="Scratch for cold release verification and reordered family inventories",
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "freeze-splits", help="Freeze reviewed admission-aware family assignments"
    )
    command.add_argument("project")
    command.add_argument("--inventory", required=True)
    command.add_argument("--clusters", required=True)
    command.add_argument(
        "--recover",
        action="store_true",
        help="Validate identical evidence and publish missing split bundle members",
    )
    command.add_argument(
        "--reuse-completed-preparation",
        action="store_true",
        help="Stream completed inventory and reviewed admission; record deferred source-body reconstruction",
    )
    command.add_argument("--output", required=True)
    command.add_argument("--json", action="store_true")
    command.set_defaults(handler=_handle)
    command = sub.add_parser("freeze")
    command.add_argument("build")
    _verification_flags(command)
    command.add_argument(
        "--share-stage-artifacts",
        action="store_true",
        help="Publish transform outputs by digest in the Corpus work area",
    )
    command.add_argument(
        "--share-document-artifacts",
        action="store_true",
        help="Publish documents and evidence spans by digest in the Corpus work area",
    )
    command.add_argument(
        "--share-lm-views",
        action="store_true",
        help="Publish language-model text splits by digest in the Corpus work area",
    )
    command.add_argument(
        "--reference-normalized-spans",
        action="store_true",
        help="Reference spans from native normalized source partitions",
    )
    command.add_argument(
        "--reuse-completed-preparation",
        action="store_true",
        help="Freeze authenticated completed local payload in place without a data copy",
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "verify-export", help="Verify one run configuration's shared corpus export"
    )
    command.add_argument("config")
    _verification_flags(command)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "compile-logic",
        help="Compile deterministic paired SSA/SExpr zero-identity logic corpora and Waymark-Seed gate triples",
    )
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--skeletons", type=int, default=4000)
    command.add_argument(
        "--workers", type=int, default=1, help="Parallel skeleton compiler processes"
    )
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--validation-fraction", type=float, default=0.1)
    command.add_argument("--oov-byte-symbol-fraction", type=float, default=0.0)
    command.add_argument(
        "--waymark-gate-bits",
        type=int,
        choices=(3, 4),
        default=3,
        help="Waymark gate state space: 3 (8 states A..H) or 4 (16 states A..P adding op_entailment_ok)",
    )
    command.add_argument(
        "--corpus-version",
        "--format",
        dest="corpus_version",
        choices=("v1", "v2", "v3", "v4"),
        default="v1",
        help="Logic corpus version: v1 (single-hop), v2 (multi-hop + HALT_RESIDUAL), v3 (multi-backend Step-Function Fabric), or v4 (universal multi-table + FTS5 + general keys + scientific units)",
    )
    command.add_argument(
        "--lexical-replay-path",
        type=Path,
        default=None,
        help=(
            "Train-only target_only lexical replay from verified zero-identity JSONL "
            "(unsupervised lead-in, up to 400 UTF-8 bytes per source chunk)"
        ),
    )
    command.add_argument(
        "--lexical-replay-fraction",
        type=float,
        default=0.0,
        help="Fraction of train records drawn from --lexical-replay-path (default 0.0)",
    )
    command.add_argument(
        "--include-code-diff-waymark",
        action="store_true",
        help="Additively append split-disjoint 4-bit diff-visible code-patch Waymark examples to train (preserving waymark_gate.validation.jsonl bit-for-bit)",
    )
    command.add_argument(
        "--code-diff-waymark-examples",
        type=int,
        default=16000,
        help="Number of additive code-diff Waymark train rows when --include-code-diff-waymark is set (default 16000)",
    )
    command.add_argument(
        "--code-diff-include-spec",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include bounded AST symbol signature + docstring (spec:) before diff: in code-diff Waymark prompts (default: enabled; pass --no-code-diff-include-spec for pre-Rung-34 prompt format)",
    )
    command.add_argument(
        "--code-diff-exec-pairs-jsonl",
        type=Path,
        default=None,
        help="Optional exported ExecVerifiedBugfix JSONL to mix real execution-verified Python diffs into code-diff Waymark train/val (0%% canonical-AST overlap)",
    )
    command.add_argument(
        "--code-diff-max-repeats-per-spec",
        type=int,
        default=None,
        help="Optional upper bound on total emitted train rows per unique code-diff spec (e.g. 8) to prevent spec memorization",
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "compile-code-synth",
        help="Compile mechanically verified multi-line code synthesis and 1-step repair corpus for Lobe 4",
    )
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--examples", type=int, default=12000)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--validation-fraction", type=float, default=0.1)
    command.add_argument(
        "--lexical-replay-path",
        type=Path,
        default=None,
        help=(
            "Train-only target_only lexical replay from verified zero-identity JSONL "
            "(unsupervised lead-in, up to 400 UTF-8 bytes per source chunk)"
        ),
    )
    command.add_argument("--lexical-replay-fraction", type=float, default=0.0)
    command.add_argument(
        "--core-family-weight",
        type=float,
        default=1.0,
        help="Sampling weight multiplier for the 26 core families vs algorithmic archetypes (default 1.0)",
    )
    command.add_argument(
        "--hunk-fraction",
        type=float,
        default=0.0,
        help="Fraction of repair/synthesis targets formatted as targeted <|hunk|> edits (default 0.0)",
    )
    command.add_argument(
        "--hunk-style",
        choices=("line", "old"),
        default="line",
        help="Hunk addressing style: 1-indexed 'line' (<<<Lstart-Lend with L1| numbered source) or legacy 'old' (<<<OLD) (default: line)",
    )
    command.add_argument(
        "--localize-hunks",
        action="store_true",
        help="Prepend 2-line structured # locate: / # defect: headers before <<<Lstart-Lend blocks",
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "compile-real-bugfix",
        help="Extract verified real-world single-function Python bug-fix pairs for Lobe 4 (standalone or blended)",
    )
    command.add_argument("--sources", type=Path, nargs="+", required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--validation-fraction", type=float, default=0.1)
    command.add_argument("--tokenizer", type=Path, default=None)
    command.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Optional maximum total token budget per row (requires --tokenizer; default 1000 when --tokenizer is provided)",
    )
    command.add_argument("--max-pairs", type=int, default=None)
    command.add_argument(
        "--blend-code-synth",
        type=Path,
        default=None,
        help=(
            "Optional compiled code_synth directory to blend with extracted real bug-fix pairs "
            "(strips any prior lexical replay rows from the synthetic input; supply "
            "--lexical-replay-path / --lexical-replay-fraction to control the blended replay share)"
        ),
    )
    command.add_argument("--real-fraction", type=float, default=0.5)
    command.add_argument("--lexical-replay-path", type=Path, default=None)
    command.add_argument("--lexical-replay-fraction", type=float, default=0.0)
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "compile-exec-bugfix",
        help="Extract execution-verified real Python AST-mutation bug-fix pairs with pytest assertion deltas for Lobe 4",
    )
    command.add_argument("--sources", type=Path, nargs="+", required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--seed", type=int, default=42)
    command.add_argument("--max-functions", type=int, default=None)
    command.add_argument("--max-mutants-per-fn", type=int, default=3)
    command.add_argument("--timeout-s", type=float, default=2.0)
    command.add_argument("--min-lines", type=int, default=3)
    command.add_argument("--max-lines", type=int, default=65)
    command.add_argument("--workers", type=int, default=1)
    command.add_argument(
        "--include-multi-hunk",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Synthesize verified 2-site/multi-hunk failing mutants on >=15-line functions (default: enabled)",
    )
    command.add_argument("--tokenizer", type=Path, default=None)
    command.add_argument("--max-tokens", type=int, default=1000)
    command.add_argument("--hunk-fraction", type=float, default=0.0)
    command.add_argument(
        "--hunk-style",
        choices=("line", "old"),
        default="line",
        help="Hunk addressing style: 'line' (<<<Lstart-Lend + L1| source) or legacy 'old' (<<<OLD) (default: line)",
    )
    command.add_argument(
        "--localize-hunks",
        action="store_true",
        help="Prepend 2-line structured # locate: / # defect: headers before <<<Lstart-Lend blocks",
    )
    command.add_argument("--blend-code-synth", type=Path, default=None)
    command.add_argument("--exec-repeat", type=int, default=2)
    command.add_argument("--lexical-replay-path", type=Path, default=None)
    command.add_argument("--lexical-replay-fraction", type=float, default=0.0)
    command.add_argument(
        "--export-pairs-jsonl",
        type=Path,
        default=None,
        help="Optional path to save extracted ExecVerifiedBugfix records as JSONL for downstream reuse",
    )
    command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "filter-zero-identity",
        help="Filter local JSONL/text sources through the hard Zero-Identity Lexicon Filter for persona-free lexical pretraining",
    )
    command.add_argument("--sources", type=Path, nargs="+", required=True)
    command.add_argument("--output", type=Path, required=True)
    command.add_argument("--max-bytes", type=int, default=80_000_000)
    command.add_argument("--validation-fraction", type=float, default=0.02)
    command.add_argument("--validation-max-bytes", type=int, default=None)
    command.add_argument("--weights", type=float, nargs="+", default=None)
    command.add_argument(
        "--exclude-jsonl",
        type=Path,
        nargs="+",
        default=None,
        help="Existing pre-chunked JSONL/text splits to exclude via exact UTF-8 chunk hash matching",
    )
    command.add_argument("--workers", type=int, default=1)
    command.add_argument("--seed", type=int, default=42)
    command.set_defaults(handler=_handle)
    command = sub.add_parser("tokenizer-bakeoff")
    command.add_argument("declaration")
    command.add_argument("--output", required=True)
    command.add_argument(
        "--hidden-dim",
        type=int,
        default=None,
        help="Target model hidden dimension for tied-embedding parameter forecasting (default: 768)",
    )
    command.add_argument(
        "--model-config",
        default=None,
        help="Optional RunConfig YAML to derive hidden_dim and active trunk parameters for compute-per-byte forecasting",
    )
    command.set_defaults(handler=_handle)
    for name in ("materialize-mixture", "verify-mixture"):
        command = sub.add_parser(
            name, help="Materialize or authenticate an exact token-ID source mixture"
        )
        command.add_argument("declaration")
        command.add_argument("--output", required=True)
        command.add_argument("--json", action="store_true")
        _verification_flags(command)
        if name == "verify-mixture":
            command.add_argument(
                "--audit",
                action="store_true",
                help="Explicitly reproduce the mixture schedule",
            )
            command.add_argument(
                "--reseal",
                action="store_true",
                help="Re-record completion from the receipt and file digests "
                "without replaying the schedule (weaker than --audit)",
            )
            command.add_argument(
                "--inspect-transfer",
                action="store_true",
                help="Count selected, repeated and unused physical token bytes for offline dispatch",
            )
        command.set_defaults(handler=_handle)
    for name, option, description in (
        (
            "inspect-links",
            "--document",
            "Page through verified outgoing document links",
        ),
        (
            "inspect-entities",
            "--entity",
            "Page through verified TRAIN documents for an entity",
        ),
    ):
        command = sub.add_parser(name, help=description)
        command.add_argument("declaration")
        command.add_argument("--output", required=True)
        command.add_argument(option, dest="lookup", required=True)
        command.add_argument("--after")
        command.add_argument("--limit", type=int, default=20)
        _verification_flags(command)
        command.set_defaults(handler=_handle)
    command = sub.add_parser(
        "measure-tokens", help="Measure authenticated distinct source-domain tokens"
    )
    command.add_argument("release")
    command.add_argument("--tokenizer", required=True)
    command.add_argument("--tokenizer-origin-release")
    command.add_argument("--family-inventory")
    command.add_argument("--policy", required=True)
    command.add_argument("--output", required=True)
    command.add_argument("--batch-documents", type=int, default=256)
    command.add_argument("--batch-source-bytes", type=int, default=1_048_576)
    command.add_argument("--json", action="store_true")
    command.set_defaults(handler=_handle)
    for name in (
        "describe",
        "sources",
        "audit",
        "near-duplicates",
        "sample",
        "review",
        "lineage",
        "consumers",
        "export",
        "publication",
    ):
        command = sub.add_parser(name)
        command.add_argument("release")
        _verification_flags(command)
        if name in {"sample", "review"}:
            command.add_argument("--domain")
            command.add_argument("--kind")
            command.add_argument("--status")
            command.add_argument("--limit", type=int, default=10)
        if name == "lineage":
            command.add_argument("record_id")
        if name == "describe":
            command.add_argument("--tokenizer", type=Path)
            command.add_argument("--mixture", type=Path)
        if name == "consumers":
            command.add_argument("--runs-dir", required=True, type=Path)
        if name == "export":
            command.add_argument("--view", choices=("lm", "chat"), required=True)
            command.add_argument("--base-run-config", required=True)
            command.add_argument("--vocab-size", required=True, type=int)
            command.add_argument("--min-frequency", type=int, default=1)
        if name == "near-duplicates":
            command.add_argument("--min-jaccard", type=float)
            command.add_argument(
                "--passage-words",
                type=int,
                help="Screen bounded overlapping passages of this word width",
            )
            command.add_argument(
                "--list-template-pairs",
                action="store_true",
                help="List bounded template-only pairs for labeled review",
            )
            for flag in (
                "max-heldout-documents",
                "max-heldout-shingles",
                "max-candidates",
                "boilerplate-heldout-documents",
                "boilerplate-sample-documents",
                "boilerplate-sample-stride",
            ):
                command.add_argument("--" + flag, type=int)
            command.add_argument(
                "--boilerplate-min-share",
                type=float,
                help="Share of a pair's shared shingles that must be boilerplate to class it template_only",
            )
            command.add_argument(
                "--template-aware",
                action="store_true",
                help="Set aside boilerplate shingles and report pairs similar only through them as template_only",
            )
            command.add_argument(
                "--retain-evidence",
                action="store_true",
                help="Keep verified first-pass shingles in scratch for later screens",
            )
            command.add_argument(
                "--shard-bytes",
                type=int,
                default=256 << 20,
                help="Approximate size of a shard, the unit of parallel work and of resuming",
            )
            command.add_argument(
                "--checkpoint-every",
                type=int,
                default=200_000,
                metavar="N",
                help="Save progress every N training documents to SCRATCH/near-duplicates so a killed run resumes",
            )
        command.set_defaults(handler=_handle)
