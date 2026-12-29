"""Single-source lexical parallelism and private shard framing."""

import json
from pathlib import Path

import pytest

from klab.corpus import logic_compiler as compiler


def test_ordered_jsonl_batches_preserve_serial_output(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(compiler, "_JSONL_BATCH_CHARS", 2048)
    path = tmp_path / "input.jsonl"
    records = [
        json.dumps(
            {
                "text": (
                    f"Measurement {i} records the absolute temperature of a sample.\n\n"
                    "The uncertainty in the observed temperature is 0.03 °C. "
                    "The sensor records readings under constant pressure."
                )
            },
            ensure_ascii=False,
        )
        for i in range(1200)
    ]
    # Rejected rows and repeated chunks cross batches. Omit the final newline.
    rows = ["", "invalid", "{}", '{"text": "<|bad|>"}', *records[:60], *records]
    path.write_bytes("\r\n".join(rows).encode())
    excluded = tmp_path / "exclude.jsonl"
    excluded.write_text(records[3], encoding="utf-8")

    def run(workers: int) -> dict[str, bytes]:
        out = tmp_path / str(workers)
        compiler.filter_zero_identity_lexical_corpus(
            [path], out, workers=workers, max_bytes=48_000, exclude_jsonl=[excluded]
        )
        return {p.name: p.read_bytes() for p in out.iterdir()}

    serial = run(1)
    assert run(2) == serial
    report = json.loads(serial["manifest.json"])
    assert 60 < report["sources"][path.name]["docs_scanned"] < len(records)
    assert report["train_chunks"] > 0 and report["validation_chunks"] > 0


@pytest.mark.parametrize("data", [b"\x01", b"\xff" * 4, b"\x04\0\0\0ab"])
def test_damaged_private_lexical_shard_is_refused(tmp_path: Path, data: bytes) -> None:
    shard = tmp_path / "input.chunks"
    shard.write_bytes(data)
    with pytest.raises(ValueError, match="lexical shard"):
        list(compiler._read_filtered_chunks(shard, 100))
