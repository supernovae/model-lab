"""A bounded, data-only local lookup for a distinct tool-assisted answer condition."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Annotated, Literal

from pydantic import Field, StringConstraints, model_validator

from klab.canonical import canonical_digest, canonical_json, reject_duplicate_keys
from klab.config.models import StrictModel
from klab.safe_io import symlinked

SafeID = Annotated[
    str, StringConstraints(pattern=r"^[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}$")
]
MAX_BYTES = 4 * 1024**2


class LocalLookup(StrictModel):
    schema_version: Literal[1]
    kind: Literal["local_exact_integer_lookup"]
    requests: Annotated[dict[SafeID, SafeID], Field(min_length=1, max_length=2000)]
    records: Annotated[
        dict[SafeID, Annotated[int, Field(strict=True)]], Field(max_length=10000)
    ]

    @model_validator(mode="after")
    def bounded_values(self):
        if any(not -(2**53) < v < 2**53 for v in self.records.values()):
            raise ValueError(
                "local lookup values must fit the exact JSON integer range"
            )
        return self

    def execute(self, item_id: str) -> dict:
        key = self.requests[item_id]
        return {
            "item_id": item_id,
            "query_key": key,
            "found": key in self.records,
            "value": self.records.get(key),
        }


def read_local_lookup(path: Path) -> tuple[LocalLookup, str]:
    if symlinked(path) or not path.is_file():
        raise ValueError("local lookup source must be a regular, non-symlink file")
    with path.open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError("local lookup source exceeds 4 MiB")
    return LocalLookup.model_validate(
        json.loads(raw, object_pairs_hook=reject_duplicate_keys)
    ), hashlib.sha256(raw).hexdigest()


def augmented_prompt(prompt: str, report: dict) -> str:
    payload = {k: report[k] for k in ("query_key", "found", "value")}
    return (
        prompt
        + "\nLocal lookup result (data only): "
        + canonical_json(payload).decode()
        + "\nAnswer:"
    )


def lookup_receipt(tool: LocalLookup, digest: str, item_ids: list[str]) -> dict:
    if set(tool.requests) != set(item_ids):
        raise ValueError(
            "local lookup requests must cover exactly the answer panel item IDs"
        )
    body = {
        "protocol": tool.kind,
        "source_sha256": digest,
        "requests": [tool.execute(item_id) for item_id in item_ids],
        "autonomous_tool_selection": False,
    }
    return {**body, "execution_sha256": canonical_digest(body)}
