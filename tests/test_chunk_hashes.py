"""Exact chunk membership through table growth and lexical filtering."""

import json
import random
from pathlib import Path

from klab.corpus.chunk_hashes import ChunkHashes
from klab.corpus.logic_compiler import filter_zero_identity_lexical_corpus


def test_chunk_hashes_match_set_through_collisions_and_growth() -> None:
    rng = random.Random(27)
    keys = [0, 2**64 - 1, 2**63]
    # Force wraparound and multiple growths in a single table.
    keys.extend((i << 16) | 65535 for i in range(250))
    keys.extend(rng.getrandbits(64) for _ in range(20000))
    seen = ChunkHashes()
    reference = set()
    for key in keys + keys[::-1]:
        assert seen.add(key) == (key not in reference)
        reference.add(key)


def test_lexical_filter_deduplicates_across_sources_and_exclusions(
    tmp_path: Path,
) -> None:
    chunks = [
        f"Record {i} describes thermodynamic equilibrium and conservation laws "
        "for an isolated system operating under stationary boundary conditions."
        for i in range(200)
    ]
    first, second, held = [tmp_path / f"{name}.jsonl" for name in ("a", "b", "held")]
    for path, rows in (
        (first, chunks[:150] * 2),
        (second, chunks[50:]),
        (held, chunks[:10]),
    ):
        path.write_text(
            "".join(json.dumps({"text": text}) + "\n" for text in rows),
            encoding="utf-8",
        )
    out = tmp_path / "out"
    filter_zero_identity_lexical_corpus(
        [first, second], out, max_bytes=100_000, exclude_jsonl=[held]
    )
    emitted = []
    for split in ("train", "validation"):
        path = out / f"lexical_zero_id.{split}.jsonl"
        lines = path.read_text(encoding="utf-8").splitlines()
        emitted.extend(json.loads(line)["text"] for line in lines)
    assert sorted(emitted) == sorted(chunks[10:])
