"""Read and authenticate an existing frozen split bundle."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml

from klab.corpus.inventory_digest import inventory_digest
from klab.corpus.project import SplitDeclaration
from klab.corpus.split_assignments import assignment_path

FROZEN_SPLIT_MARKER = b"# klab frozen split bundle; requires matching receipt\n"


def load_split_bundle(
    output: Path, *, required: bool = True
) -> tuple[SplitDeclaration, dict[str, Any] | None]:
    """Read the validated declaration and any authenticated freeze receipt."""
    candidate = output.with_name(output.stem + ".family-candidates.jsonl")
    receipt_path = output.with_name(output.stem + ".receipt.json")
    try:
        with output.open("rb") as stream:
            payload = stream.read(4 * 1024**2 + 1)
        if len(payload) > 4 * 1024**2:
            raise ValueError("split declaration header byte cap exceeded")
        bundled = (
            required
            or payload.startswith(FROZEN_SPLIT_MARKER)
            or any(
                path.exists() or path.is_symlink() for path in (candidate, receipt_path)
            )
        )
        receipt = (
            _verify_receipt(output, payload, candidate, receipt_path)
            if bundled
            else None
        )
    except (OSError, ValueError) as exc:
        raise ValueError("incomplete or mismatched frozen split bundle") from exc
    declaration = SplitDeclaration.model_validate(yaml.safe_load(payload))
    if declaration.assignment_file is not None:
        assignment_path(
            output.parent, declaration.assignment_file.model_dump(mode="json")
        )
    return declaration, receipt


def _verify_receipt(output, payload, candidate, receipt_path):
    if any(
        path.is_symlink() or not path.is_file()
        for path in (output, candidate, receipt_path)
    ):
        raise ValueError("missing or nonregular bundle member")
    with receipt_path.open("rb") as stream:
        receipt_bytes = stream.read(4 * 1024**2 + 1)
    if len(receipt_bytes) > 4 * 1024**2:
        raise ValueError("split receipt header byte cap exceeded")
    receipt = json.loads(receipt_bytes)
    if (
        not isinstance(receipt, dict)
        or not {
            "schema_version",
            "split_sha256",
            "family_candidate_sha256",
            "inventory_sha256",
            "admission_sha256",
            "cluster_sha256",
            "family_counts",
        }.issubset(receipt)
        or receipt.get("schema_version") != 1
        or receipt.get("split_sha256") != hashlib.sha256(payload).hexdigest()
        or receipt.get("family_candidate_sha256") != inventory_digest(candidate)
    ):
        raise ValueError("receipt digest mismatch")
    return receipt
