"""Reorder verified mixture records without selecting or encoding documents."""

from __future__ import annotations

import hashlib
import json
import tempfile
from collections import OrderedDict
from itertools import pairwise
from pathlib import Path

from klab.corpus.mixture_index import MAX_ROW_BYTES
from klab.corpus.mixture_schedule import (
    SCHEDULE_RANGE,
    TRAIN_SCHEDULE,
    VerifiedSchedule,
    open_verified_schedule_member,
)
from klab.corpus.release_verify import scratch_root
from klab.data.verification import HashingWriter
from klab.workspace_preflight import check_storage, require_storage

_OPEN_GROUPS = 16


def order_sequences(
    records: Path,
    base: dict,
    schedule: VerifiedSchedule,
    destination: Path,
    source_strata: dict[str, str],
    exposure_limits: dict[str, int],
    *,
    topics=None,
    neighborhoods=None,
    semantic=None,
) -> tuple[dict, dict]:
    """Stably group exact record/range pairs within each selection window."""
    if semantic is not None:
        return _order_semantic_knn(
            records,
            base,
            schedule,
            destination,
            source_strata,
            exposure_limits,
            semantic,
        )
    scratch = scratch_root()
    size = base["train_records_bytes"] + schedule.schedule.size_bytes
    index = topics if topics is not None else neighborhoods
    cap = (
        topics.max_topics
        if topics is not None
        else (neighborhoods.max_neighborhoods if neighborhoods is not None else None)
    )
    inode_bound = min(
        base["records"],
        sum(exposure_limits.values()) * (cap + 1)
        if cap is not None
        else sum(exposure_limits[stratum] for stratum in source_strata.values()),
    )
    if scratch.stat().st_dev == destination.stat().st_dev:
        require_storage(
            [
                check_storage(
                    scratch, projected_bytes=2 * size, projected_inodes=inode_bound + 4
                )
            ]
        )
    else:
        require_storage(
            [
                check_storage(
                    scratch, projected_bytes=size, projected_inodes=inode_bound + 2
                ),
                check_storage(destination, projected_bytes=size, projected_inodes=2),
            ]
        )
    with tempfile.TemporaryDirectory(prefix="source-sequence-", dir=scratch) as temp:
        groups, transitions, assigned = _partition(
            records, base, schedule, Path(temp), source_strata, exposure_limits, index
        )
        windows = {}
        for key, ordinal in groups.items():
            windows.setdefault(key[:2], ordinal)
        ordered = sorted(groups, key=lambda key: (windows[key[:2]], groups[key]))
        after = sum(
            (left if index is not None else left[2])
            != (right if index is not None else right[2])
            for left, right in pairwise(ordered)
        )
        with (
            (destination / records.name).open("xb") as record_output,
            (destination / TRAIN_SCHEDULE).open("xb") as schedule_output,
        ):
            record_writer = HashingWriter(record_output)
            schedule_writer = HashingWriter(schedule_output)
            for key in ordered:
                with (Path(temp) / str(groups[key])).open("rb") as group:
                    while item := group.read(SCHEDULE_RANGE.size):
                        schedule_writer.write(item)
                        record_writer.write(group.readline(MAX_ROW_BYTES + 1))
            record_proof = record_writer.seal(destination / records.name)
            schedule_proof = schedule_writer.seal(destination / TRAIN_SCHEDULE)
    if (
        record_proof.size_bytes != base["train_records_bytes"]
        or schedule_proof.size_bytes != schedule.schedule.size_bytes
    ):
        raise ValueError("sequence ordering changed the mixture inventory size")
    schedule.require_unchanged()
    transition_label = "source"
    if topics is not None:
        transition_label = "topic"
    elif neighborhoods is not None:
        transition_label = (
            "entity" if neighborhoods.kind == "entities" else "neighborhood"
        )
    coverage = {
        "groups": len(groups),
        f"{transition_label}_transitions_before": transitions,
        f"{transition_label}_transitions_after": after,
    }
    if topics is not None:
        coverage.update(lexical_index=topics.receipt, topic_records=assigned)
    if neighborhoods is not None:
        if neighborhoods.kind == "entities":
            coverage.update(entity_index=neighborhoods.receipt, entity_records=assigned)
        else:
            coverage.update(link_index=neighborhoods.receipt, linked_records=assigned)
    return (
        {
            "train_records_sha256": record_proof.sha256,
            "token_schedule": {
                **base["token_schedule"],
                "sha256": schedule_proof.sha256,
            },
        },
        coverage,
    )


def _partition(
    records, base, schedule, directory, source_strata, exposure_limits, index
):
    groups, streams = {}, OrderedDict()
    previous, transitions, count, assigned = None, 0, 0, 0
    digest = hashlib.sha256()
    try:
        with (
            records.open("rb") as source,
            open_verified_schedule_member(schedule.schedule) as ranges,
        ):
            while line := source.readline(MAX_ROW_BYTES + 1):
                item = ranges.read(SCHEDULE_RANGE.size)
                if (
                    len(line) > MAX_ROW_BYTES
                    or not line.endswith(b"\n")
                    or len(item) != SCHEDULE_RANGE.size
                ):
                    raise ValueError(
                        "sequence ordering input records differ from the schedule"
                    )
                digest.update(line)
                row = json.loads(line)
                name, exposure = row["source_id"], row["exposure"]
                if (
                    name not in source_strata
                    or source_strata[name] != row["stratum"]
                    or type(exposure) is not int
                    or not 1 <= exposure <= exposure_limits[row["stratum"]]
                ):
                    raise ValueError(
                        "sequence ordering input has an invalid stratum or exposure"
                    )
                if SCHEDULE_RANGE.unpack(item)[2] != row["tokens"]:
                    raise ValueError(
                        "sequence ordering input token count differs from the schedule"
                    )
                group = name if index is None else index.group(row["document_id"])
                if index is not None and group:
                    assigned += 1
                key = (row["stratum"], exposure, group)
                current = group if index is None else key
                if previous is not None and current != previous:
                    transitions += 1
                previous = current
                count += 1
                ordinal = groups.setdefault(key, len(groups))
                if ordinal not in streams:
                    if len(streams) == _OPEN_GROUPS:
                        streams.popitem(last=False)[1].close()
                    streams[ordinal] = (directory / str(ordinal)).open("ab")
                streams.move_to_end(ordinal)
                streams[ordinal].write(item)
                streams[ordinal].write(line)
            if (
                ranges.read(1)
                or count != base["records"]
                or digest.hexdigest() != base["train_records_sha256"]
            ):
                raise ValueError("sequence ordering input changed during partitioning")
    finally:
        for stream in streams.values():
            stream.close()
    return groups, transitions, assigned


def _order_semantic_knn(
    records: Path,
    base: dict,
    schedule: VerifiedSchedule,
    destination: Path,
    source_strata: dict[str, str],
    exposure_limits: dict[str, int],
    semantic,
) -> tuple[dict, dict]:
    """Reorder records within each (stratum, exposure) window by semantic_knn chain rank."""
    from klab.corpus.semantic_knn import simhash_similarity

    scratch = scratch_root()
    size = base["train_records_bytes"] + schedule.schedule.size_bytes
    window_bound = sum(exposure_limits.values())
    if scratch.stat().st_dev == destination.stat().st_dev:
        require_storage(
            [
                check_storage(
                    scratch, projected_bytes=2 * size, projected_inodes=window_bound + 4
                )
            ]
        )
    else:
        require_storage(
            [
                check_storage(
                    scratch, projected_bytes=size, projected_inodes=window_bound + 2
                ),
                check_storage(destination, projected_bytes=size, projected_inodes=2),
            ]
        )

    with tempfile.TemporaryDirectory(prefix="semantic-knn-", dir=scratch) as temp:
        temp_dir = Path(temp)
        window_order: list[tuple[str, int]] = []
        window_files: dict[tuple[str, int], Path] = {}
        window_handles: dict[tuple[str, int], object] = {}
        # Per window: list of (chain_rank, orig_ordinal, cluster_id, offset, length, sh_lo, sh_hi)
        window_entries: dict[
            tuple[str, int], list[tuple[int, int, int, int, int, int, int]]
        ] = {}
        seen_clusters: set[tuple[str, int, int]] = set()
        prev_cluster_before: tuple[str, int, int] | None = None
        prev_sh_before: tuple[int, int] | None = None
        transitions_before = 0
        sim_sum_before = 0.0
        sim_pairs_before = 0
        count = 0
        digest = hashlib.sha256()

        try:
            with (
                records.open("rb") as source,
                open_verified_schedule_member(schedule.schedule) as ranges,
            ):
                while line := source.readline(MAX_ROW_BYTES + 1):
                    item = ranges.read(SCHEDULE_RANGE.size)
                    if (
                        len(line) > MAX_ROW_BYTES
                        or not line.endswith(b"\n")
                        or len(item) != SCHEDULE_RANGE.size
                    ):
                        raise ValueError(
                            "sequence ordering input records differ from the schedule"
                        )
                    digest.update(line)
                    row = json.loads(line)
                    name, exposure = row["source_id"], row["exposure"]
                    if (
                        name not in source_strata
                        or source_strata[name] != row["stratum"]
                        or type(exposure) is not int
                        or not 1 <= exposure <= exposure_limits[row["stratum"]]
                    ):
                        raise ValueError(
                            "sequence ordering input has an invalid stratum or exposure"
                        )
                    if SCHEDULE_RANGE.unpack(item)[2] != row["tokens"]:
                        raise ValueError(
                            "sequence ordering input token count differs from the schedule"
                        )
                    cluster_id, chain_rank, sh_lo, sh_hi = semantic.lookup(
                        row["document_id"]
                    )
                    window = (row["stratum"], exposure)
                    if window not in window_files:
                        window_order.append(window)
                        path = temp_dir / f"win-{len(window_order) - 1}.bin"
                        window_files[window] = path
                        window_handles[window] = path.open("wb")
                        window_entries[window] = []
                    handle = window_handles[window]
                    offset = handle.tell()
                    payload = item + line
                    handle.write(payload)
                    window_entries[window].append(
                        (
                            chain_rank,
                            count,
                            cluster_id,
                            offset,
                            len(payload),
                            sh_lo,
                            sh_hi,
                        )
                    )
                    cluster_key = (row["stratum"], exposure, cluster_id)
                    seen_clusters.add(cluster_key)
                    if (
                        prev_cluster_before is not None
                        and cluster_key != prev_cluster_before
                    ):
                        transitions_before += 1
                    prev_cluster_before = cluster_key
                    if prev_sh_before is not None:
                        sim_sum_before += simhash_similarity(
                            prev_sh_before[0], prev_sh_before[1], sh_lo, sh_hi
                        )
                        sim_pairs_before += 1
                    prev_sh_before = (sh_lo, sh_hi)
                    count += 1
                if (
                    ranges.read(1)
                    or count != base["records"]
                    or digest.hexdigest() != base["train_records_sha256"]
                ):
                    raise ValueError(
                        "sequence ordering input changed during partitioning"
                    )
        finally:
            for handle in window_handles.values():
                handle.close()

        prev_cluster_after: tuple[str, int, int] | None = None
        prev_sh_after: tuple[int, int] | None = None
        transitions_after = 0
        sim_sum_after = 0.0
        sim_pairs_after = 0

        with (
            (destination / records.name).open("xb") as record_output,
            (destination / TRAIN_SCHEDULE).open("xb") as schedule_output,
        ):
            record_writer = HashingWriter(record_output)
            schedule_writer = HashingWriter(schedule_output)
            for window in window_order:
                entries = window_entries[window]
                entries.sort(key=lambda e: (e[0], e[1]))
                with window_files[window].open("rb") as win_handle:
                    for _, _, cluster_id, offset, length, sh_lo, sh_hi in entries:
                        win_handle.seek(offset)
                        payload = win_handle.read(length)
                        if len(payload) != length:
                            raise ValueError(
                                "semantic_knn scratch read truncated during emission"
                            )
                        schedule_writer.write(payload[: SCHEDULE_RANGE.size])
                        record_writer.write(payload[SCHEDULE_RANGE.size :])
                        cluster_key = (window[0], window[1], cluster_id)
                        if (
                            prev_cluster_after is not None
                            and cluster_key != prev_cluster_after
                        ):
                            transitions_after += 1
                        prev_cluster_after = cluster_key
                        if prev_sh_after is not None:
                            sim_sum_after += simhash_similarity(
                                prev_sh_after[0], prev_sh_after[1], sh_lo, sh_hi
                            )
                            sim_pairs_after += 1
                        prev_sh_after = (sh_lo, sh_hi)
            record_proof = record_writer.seal(destination / records.name)
            schedule_proof = schedule_writer.seal(destination / TRAIN_SCHEDULE)

    if (
        record_proof.size_bytes != base["train_records_bytes"]
        or schedule_proof.size_bytes != schedule.schedule.size_bytes
    ):
        raise ValueError("sequence ordering changed the mixture inventory size")
    schedule.require_unchanged()
    coverage = {
        "groups": len(seen_clusters),
        "cluster_transitions_before": transitions_before,
        "cluster_transitions_after": transitions_after,
        "mean_adjacent_similarity_before": (
            round(sim_sum_before / sim_pairs_before, 6) if sim_pairs_before else 0.0
        ),
        "mean_adjacent_similarity_after": (
            round(sim_sum_after / sim_pairs_after, 6) if sim_pairs_after else 0.0
        ),
        "semantic_knn_index": semantic.receipt,
        "clustered_records": count,
    }
    return (
        {
            "train_records_sha256": record_proof.sha256,
            "token_schedule": {
                **base["token_schedule"],
                "sha256": schedule_proof.sha256,
            },
        },
        coverage,
    )
