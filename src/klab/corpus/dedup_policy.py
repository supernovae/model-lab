"""Duplicate-resolution rules shared by the in-memory and disk-backed builders.

Both builders find duplicate groups their own way (dictionaries versus an
on-disk index) but decide every group here, so a policy option behaves the same
on either path.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from klab.corpus.duplicate_evidence import is_metadata_only, rights_signature
from klab.corpus.project import DuplicatePolicy

CROSS_SPLIT_OVERLAP = "cross-split exact text overlap"
RIGHTS_CONFLICT = "duplicate source text has incompatible rights evidence"
PAGE_OVERLAP = "validation/test page or paper origin overlap"
CLEANING_CONFLICT = "discordant metadata-only cleaning decisions in duplicate component"
STRICT_CHAIN = DuplicatePolicy(
    heldout_overlap="error",
    keys=("raw", "normalized"),
    resolution="chain_smallest_id",
    rights_conflict="error",
)


def is_strict_chain(policy: DuplicatePolicy) -> bool:
    """The only duplicate policy the completed-preparation build implements."""
    return policy == STRICT_CHAIN


@dataclass(frozen=True)
class Member:
    """One document in a duplicate group."""

    id: str
    split: str
    rank: int
    kind: str
    signature: bytes | None = None


@dataclass(frozen=True)
class Group:
    representative: str
    splits: list[str]
    error: str | None
    # Train copies of text that a held-out split also contains.
    contaminated: bool


def ranked_choice(
    split: str, priority: str | None, rank: int, kind: str, identifier: str
) -> tuple[Any, ...]:
    """Sort key for `component_ranked`: lower wins."""
    return (split != priority if priority else False, rank, kind != "paper", identifier)


def drops_train_copy(splits: set[str], policy: DuplicatePolicy) -> bool:
    return (
        len(splits) == 2
        and "train" in splits
        and policy.heldout_overlap == "drop_train_copy"
    )


def group_policy_error(method, splits, incompatible_rights, policy):
    """The per-key rejection rules, shared by resolution and group review."""
    if len(splits) > 1 and not drops_train_copy(splits, policy):
        return CROSS_SPLIT_OVERLAP
    if (
        method == "normalized"
        and incompatible_rights
        and policy.rights_conflict == "error"
    ):
        return RIGHTS_CONFLICT
    return None


def resolve_group(
    method: str,
    members: Iterable[Member],
    policy: DuplicatePolicy,
    *,
    accumulator: GroupAccumulator | None = None,
) -> Group:
    """Decide one duplicate group with one candidate per split."""
    ranked = policy.resolution == "component_ranked"
    check_rights = method == "normalized" and policy.rights_conflict == "error"
    best: dict[str, tuple[tuple[Any, ...], Member]] = {}
    signature = None
    incompatible = False
    if accumulator is not None:
        best = accumulator.best
        signature = accumulator.signature
        incompatible = accumulator.incompatible
    for member in members:
        split = member.split
        candidate = (
            ranked_choice(split, None, member.rank, member.kind, member.id)
            if ranked
            else (member.id,)
        )
        if not best:
            signature = member.signature
        incompatible |= check_rights and member.signature != signature
        prior = best.get(split)
        if prior is None or candidate < prior[0]:
            best[split] = (candidate, member)
    if accumulator is not None:
        accumulator.signature, accumulator.incompatible = signature, incompatible
    splits = set(best)
    heldout = splits - {"train"}
    contaminated = drops_train_copy(splits, policy)
    priority = next(iter(heldout)) if heldout else None
    if ranked and priority:
        representative = best[priority][1].id
    else:
        representative = min(
            (
                row
                for split, row in best.items()
                if not contaminated or split != "train"
            ),
            key=lambda row: row[0],
        )[1].id
    error = group_policy_error(method, splits, incompatible, policy)
    return Group(representative, sorted(splits), error, contaminated)


class GroupAccumulator:
    """Keep the bounded policy state needed to resume a group member scan."""

    def __init__(self, method: str, policy: DuplicatePolicy, state: dict | None = None):
        self.method = method
        self.policy = policy
        self.best: dict[str, tuple[tuple[Any, ...], Member]] = {}
        self.signature = None
        self.incompatible = False
        if state is not None:
            self._result = resolve_group(
                method,
                (Member(*row) for row in state["best"]),
                policy,
                accumulator=self,
            )
            self.signature = (
                bytes.fromhex(state["signature"])
                if state["signature"] is not None
                else None
            )
            self.incompatible = state["incompatible"]

    def consume(self, members: Iterable[Member]) -> None:
        self._result = resolve_group(
            self.method, members, self.policy, accumulator=self
        )

    def result(self) -> Group:
        return self._result

    def checkpoint(self) -> dict:
        return {
            "best": [
                [member.id, member.split, member.rank, member.kind]
                for _, member in self.best.values()
            ],
            "signature": self.signature.hex() if self.signature is not None else None,
            "incompatible": self.incompatible,
        }


def drop_reason(
    *,
    metadata_only: bool,
    split: str,
    is_representative: bool,
    representative_split: str,
) -> str | None:
    """Why a document leaves the language-model view, if it does."""
    if metadata_only:
        return "metadata_only_front_matter"
    if is_representative:
        return None
    if split == "train" and representative_split != "train":
        return "contaminated_heldout"
    return "duplicate"


_OPTIONS = {
    CROSS_SPLIT_OVERLAP: (
        "release.policy.duplicates.heldout_overlap: drop_train_copy drops the train "
        "copy of text shared by train and one held-out split (text shared by two "
        "held-out splits is always an error: fix the split assignments)"
    ),
    RIGHTS_CONFLICT: (
        "release.policy.duplicates.rights_conflict: allow keeps one copy whatever "
        "the copies' rights evidence says (or make the sources' rights agree)"
    ),
    PAGE_OVERLAP: (
        "no option allows validation and test to share a page or paper: fix the "
        "split assignments, or remove canonical_origin from "
        "release.policy.duplicates.keys"
    ),
    CLEANING_CONFLICT: (
        "no option allows it: the same text is metadata-only in one document and "
        "not in another; fix the sources' cleaning or the document kinds"
    ),
}


def describe_failure(
    error: str,
    method: str,
    key: str,
    ids: Sequence[str],
    splits: Iterable[str],
    *,
    member_count: int | None = None,
) -> str:
    """A duplicate-policy failure with its group and the option that changes it."""
    count = len(ids) if member_count is None else member_count
    sample = ids[:5]
    listed = ", ".join(sample) + (
        f" and {count - len(sample)} more" if count > len(sample) else ""
    )
    return (
        f"{error}: {method} duplicate group {key[:16]} has {count} documents "
        f"({listed}) in splits {', '.join(sorted(splits))}; change {_OPTIONS[error]}"
    )


class DuplicateError(ValueError):
    """A duplicate policy violation, with the groups observed before it."""

    def __init__(self, message: str, groups: list[dict[str, Any]]) -> None:
        super().__init__(message)
        self.groups = groups


def find_root(parents, item):
    """Union-find root of `item` in a parent array or mapping, compressing the path."""
    while parents[item] != item:
        parents[item] = parents[parents[item]]
        item = parents[item]
    return item


def deduplicate_documents(
    documents: list[dict[str, Any]],
    ranks: dict[str, int],
    policy: DuplicatePolicy,
    origin_keys: Callable[[dict[str, Any]], Iterable[str]],
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Resolve duplicates for documents held in memory.

    Returns the duplicate groups (in canonical order) and each document's final
    representative. The disk-backed builder applies the same rules through
    `resolve_group`, `ranked_choice` and `drop_reason`.
    """
    by_id = {doc["document_id"]: doc for doc in documents}
    methods = [
        method
        for method in ("raw", "normalized", "canonical_origin")
        if method in policy.keys
    ]
    keyed: dict[str, dict[str, list[str]]] = {
        method: defaultdict(list) for method in methods
    }
    for doc in documents:
        identifier = doc["document_id"]
        if "raw" in keyed:
            keyed["raw"][doc["raw_content_sha256"]].append(identifier)
        if "normalized" in keyed:
            keyed["normalized"][doc["content_sha256"]].append(identifier)
        if "canonical_origin" in keyed:
            for key in origin_keys(doc):
                keyed["canonical_origin"][key].append(identifier)
    groups: list[dict[str, Any]] = []
    representative = {identifier: identifier for identifier in by_id}
    for method in methods:
        needs_rights = method == "normalized" and policy.rights_conflict == "error"
        for content_id, ids in sorted(keyed[method].items()):
            if len(ids) < 2:
                continue
            ids = sorted(ids)
            group = resolve_group(
                method,
                (
                    Member(
                        i,
                        by_id[i]["split"],
                        ranks[by_id[i]["source_id"]],
                        by_id[i]["document_kind"],
                        rights_signature(by_id[i]) if needs_rights else None,
                    )
                    for i in ids
                ),
                policy,
            )
            groups.append(
                {
                    "method": method,
                    "sha256": (
                        hashlib.sha256(content_id.encode()).hexdigest()
                        if method == "canonical_origin"
                        else content_id
                    ),
                    "origins": ids,
                    "splits": group.splits,
                    "representative": group.representative,
                }
            )
            if group.error:
                raise DuplicateError(
                    describe_failure(
                        group.error, method, content_id, ids, group.splits
                    ),
                    groups,
                )
            if policy.resolution == "chain_smallest_id":
                for i in ids:
                    if group.contaminated and by_id[i]["split"] == "train":
                        # Train copies follow the held-out document.
                        representative[i] = group.representative
                    else:
                        representative[i] = min(representative[i], group.representative)

    if policy.resolution == "component_ranked":
        # Raw, normalized, page-URL and paper-ID groups can be connected
        # transitively. Resolve each connected component once: a chain of
        # locally chosen representatives would otherwise introduce cycles.
        parents = {identifier: identifier for identifier in by_id}

        for group in groups:
            first = find_root(parents, group["origins"][0])
            for identifier in group["origins"][1:]:
                parents[find_root(parents, identifier)] = first
        components: dict[str, list[str]] = defaultdict(list)
        for identifier in by_id:
            components[find_root(parents, identifier)].append(identifier)
        for ids in components.values():
            heldout = {by_id[i]["split"] for i in ids} - {"train"}
            if len(heldout) > 1:
                raise DuplicateError(
                    describe_failure(
                        PAGE_OVERLAP,
                        "component",
                        ids[0],
                        sorted(ids),
                        {by_id[i]["split"] for i in ids},
                    ),
                    groups,
                )
            if len({is_metadata_only(by_id[i]) for i in ids}) > 1:
                raise DuplicateError(
                    describe_failure(
                        CLEANING_CONFLICT,
                        "component",
                        ids[0],
                        sorted(ids),
                        {by_id[i]["split"] for i in ids},
                    ),
                    groups,
                )
            priority = next(iter(heldout)) if heldout else None
            selected = min(
                ids,
                key=lambda i: ranked_choice(
                    by_id[i]["split"],
                    priority,
                    ranks[by_id[i]["source_id"]],
                    by_id[i]["document_kind"],
                    i,
                ),
            )
            for identifier in ids:
                representative[identifier] = selected

    def chosen(identifier: str) -> str:
        current = identifier
        while representative[current] != current:
            current = representative[current]
        representative[identifier] = current
        return current

    for identifier in representative:
        chosen(identifier)
    return groups, representative
