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


def test_small_prefix_avoids_pool_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unexpected_pool(*args, **kwargs):
        raise AssertionError("small output budget started a process pool")

    monkeypatch.setattr("concurrent.futures.ProcessPoolExecutor", unexpected_pool)
    path = tmp_path / "large.jsonl"
    with path.open("wb") as source:
        for i in range(500):
            text = f"Record {i} " + "thermal energy under constant pressure " * 4
            source.write(json.dumps({"text": text}).encode() + b"\n")
        source.truncate(8 * 1024**2)
    # Simulate a platform that forbids removing an open file.
    readers = set()
    read_chunks = compiler._read_filtered_chunks
    unlink = Path.unlink

    def tracked_read(shard, limit):
        readers.add(shard)
        try:
            yield from read_chunks(shard, limit)
        finally:
            readers.remove(shard)

    def checked_unlink(path, *args, **kwargs):
        assert path not in readers
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(compiler, "_read_filtered_chunks", tracked_read)
    monkeypatch.setattr(Path, "unlink", checked_unlink)
    result = compiler.filter_zero_identity_lexical_corpus(
        [path], tmp_path / "out", workers=4, max_bytes=4096
    )
    assert result["total_utf8_bytes"] >= 4096
