"""forward_rows replay behavior: single-pass hash verification and drain checks."""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from klab.corpus.jsonl_records import forward_rows


def _write_source(tmp_path: Path, raw: bytes) -> tuple[Path, str]:
    path = tmp_path / "source.jsonl"
    path.write_bytes(raw)
    return path, hashlib.sha256(raw).hexdigest()


def test_forward_rows_verifies_hash_without_second_file_read(tmp_path, monkeypatch):
    from klab.training import manifest

    def forbidden(*args, **kwargs):
        raise AssertionError("sha256_file must not be called during replay")

    monkeypatch.setattr(manifest, "sha256_file", forbidden)
    path, digest = _write_source(tmp_path, b'{"id": 1}\n{"id": 2}\n')
    with forward_rows(path, max_record_bytes=None, expected_sha256=digest) as rows:
        assert rows.get(1).value == {"id": 1}
        assert rows.get(2).value == {"id": 2}


def test_forward_rows_hash_covers_blank_lines_and_trailing_bytes(tmp_path):
    # A blank physical line and a final unterminated record must both be hashed.
    # Ordinals are non-decreasing: get(3) jumps over record 2, which the drain
    # loop and the in-pass digest must still cover before the clean exit.
    path, digest = _write_source(tmp_path, b'{"id": 1}\n\n{"id": 2}\n{"id": 3}')
    with forward_rows(path, max_record_bytes=None, expected_sha256=digest) as rows:
        assert rows.get(1).value == {"id": 1}
        assert rows.get(3).value == {"id": 3}


def test_forward_rows_rejects_changed_source(tmp_path):
    path, _ = _write_source(tmp_path, b'{"id": 1}\n')
    with (
        pytest.raises(ValueError, match="source replay file changed"),
        forward_rows(path, max_record_bytes=None, expected_sha256="0" * 64) as rows,
    ):
        assert rows.get(1).value == {"id": 1}


def test_forward_rows_still_validates_unrequested_malformed_row(tmp_path):
    path, digest = _write_source(tmp_path, b'{"id": 1}\n{"id": not json\n')
    with (
        pytest.raises(ValueError, match="malformed JSON"),
        forward_rows(path, max_record_bytes=None, expected_sha256=digest) as rows,
    ):
        assert rows.get(1).value == {"id": 1}


def test_forward_rows_enforces_record_byte_cap(tmp_path):
    raw = b'{"id": 1}\n{"pad": "' + b"x" * 64 + b'"}\n'
    path, digest = _write_source(tmp_path, raw)
    with (
        pytest.raises(ValueError, match="JSONL record-byte cap exceeded"),
        forward_rows(path, max_record_bytes=32, expected_sha256=digest) as rows,
    ):
        assert rows.get(1).value == {"id": 1}


def test_forward_rows_detects_replacement_after_read(tmp_path):
    path, digest = _write_source(tmp_path, b'{"id": 1}\n')
    replacement = tmp_path / "replacement.jsonl"
    replacement.write_bytes(b'{"id": 2}\n')

    def replay():
        with forward_rows(path, max_record_bytes=None, expected_sha256=digest) as rows:
            assert rows.get(1).value == {"id": 1}
            replacement.replace(path)

    with pytest.raises(ValueError, match="source replay file changed"):
        replay()


@pytest.mark.parametrize("bad_index", [0, 1, 2])
def test_caught_parse_failure_survives_replay_exit(tmp_path, bad_index):
    lines = [b'{"id": 1}\n', b'{"id": 2}\n', b'{"id": 3}\n']
    lines[bad_index] = b'{"id": oops\n'
    path, digest = _write_source(tmp_path, b"".join(lines))
    caught = []

    def replay():
        with forward_rows(path, max_record_bytes=None, expected_sha256=digest) as rows:
            for _ in range(2):
                with pytest.raises(ValueError, match="malformed JSON") as error:
                    rows.get(3)
                caught.append(error.value)

    with pytest.raises(ValueError, match="malformed JSON") as exit_error:
        replay()
    assert exit_error.value is caught[0] is caught[1]
