"""Turn reviewed source anchors into ordinary explicit relation records."""

from __future__ import annotations

from bisect import bisect_right
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Annotated

from pydantic import Field, StringConstraints

from klab.canonical import canonical_json
from klab.config.models import StrictModel
from klab.corpus.relation_sources import Assertion, Digest, PinnedRows

MAX_SOURCE_BYTES = 2 * 1024**2


class AnchoredClaim(StrictModel):
    quote: Annotated[str, StringConstraints(min_length=12, max_length=4096)]
    assertion: Assertion


class AnchoredDocument(StrictModel):
    path: Path
    sha256: Digest
    claims: Annotated[list[AnchoredClaim], Field(min_length=1, max_length=1024)]


class AnchorSpec(StrictModel):
    documents: Annotated[list[AnchoredDocument], Field(min_length=1, max_length=128)]


def anchor_records(declaration: Path, source_root: Path, output: Path) -> dict:
    """Require exact pinned source text; the author supplies the interpretation."""
    with declaration.open("rb") as stream:
        spec_data = stream.read(MAX_SOURCE_BYTES + 1)
    if len(spec_data) > MAX_SOURCE_BYTES:
        raise ValueError("anchor declaration exceeds byte limit")
    spec = AnchorSpec.model_validate_json(spec_data)
    root = source_root.resolve(strict=True)
    output = output.resolve()
    if output.is_relative_to(root):
        raise ValueError("anchor output must be outside the source tree")
    rows = set()
    for doc in spec.documents:
        if doc.path.is_absolute() or ".." in doc.path.parts:
            raise ValueError(f"unsafe anchor path: {doc.path}")
        path = (root / doc.path).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(
                f"anchor path escapes the source tree or is not a file: {doc.path}"
            )
        with path.open("rb") as stream:
            raw = stream.read(MAX_SOURCE_BYTES + 1)
        if len(raw) > MAX_SOURCE_BYTES or sha256(raw).hexdigest() != doc.sha256:
            raise ValueError(f"anchor source digest or size mismatch: {doc.path}")
        try:
            content = raw.decode("utf-8").replace("\r\n", "\n")
        except UnicodeDecodeError as error:
            raise ValueError(f"anchor source is not UTF-8: {doc.path}") from error
        line_starts = [0] + [
            offset + 1 for offset, char in enumerate(content) if char == "\n"
        ]
        for claim in doc.claims:
            quote = claim.quote.replace("\r\n", "\n")
            evidence = quote.strip()
            if not evidence:
                raise ValueError(f"anchor quote must contain text: {doc.path}")
            index = content.find(quote)
            if index < 0 or content.find(quote, index + 1) >= 0:
                raise ValueError(
                    f"anchor must match exactly once: {doc.path}: {claim.quote!r}"
                )
            # Match the full quote, but leave boundary whitespace out of the span.
            evidence_index = index + len(quote) - len(quote.lstrip())
            start = bisect_right(line_starts, evidence_index)
            end = bisect_right(line_starts, evidence_index + len(evidence) - 1)
            rows.add(
                canonical_json(
                    {
                        **claim.assertion.canonical(),
                        "claim_class": "explicit",
                        "source_id": f"{doc.path.as_posix()}#L{start}-L{end}",
                    }
                )
            )
    payload = b"".join(row + b"\n" for row in sorted(rows))
    if output.is_file():
        with output.open("rb") as stream:
            if stream.read(len(payload) + 1) == payload:
                return _pin(output, payload, len(rows))
    if output.exists():
        raise ValueError(f"refusing to replace a different anchor output: {output}")

    output.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(payload)
        output.hardlink_to(temp)
    finally:
        if temp is not None:
            temp.unlink()
    return _pin(output, payload, len(rows))


def _pin(path: Path, payload: bytes, count: int) -> dict:
    return PinnedRows(
        path=path, sha256=sha256(payload).hexdigest(), max_rows=count
    ).model_dump(mode="json")
