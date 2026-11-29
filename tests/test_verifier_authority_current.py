"""Every registered verifier kind must authorize on the current source tree.

Without this, an edit that drifts a pinned exclusion signature or pulls a
dynamic import into a verifier closure silently turns every signed reuse into
a full rehash (reason "unknown"), and only slow end-to-end tests notice.
When this fails, re-audit the reported edge before re-pinning it.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from klab import verifier_authority as authority


@pytest.mark.parametrize("kind", sorted({*authority._CLOSURES, *authority._SCOPES}))
def test_registered_verifier_kind_authorizes_current_source(kind: str) -> None:
    result = authority.verifier_authority(kind, 1)
    assert result


@pytest.mark.parametrize("kind", ["checkpoint", "prepared_array", "prepared_data"])
def test_memory_configuration_validators_remain_in_authority(kind: str) -> None:
    modules = authority.verifier_authority(kind, 1)["modules"]
    # These validators authenticate architecture-bound maps and hash tables.
    # Producer-only packing exclusions must not remove config semantics.
    assert "memory_tokenizer" in modules
    assert "address_hash" in modules


def _edited(monkeypatch: pytest.MonkeyPatch, *relative: str) -> None:
    """Make the named Lab source files read as if their source had changed."""
    package = Path(authority.__file__).parent
    changed = {package / name for name in relative}
    read = Path.read_bytes
    monkeypatch.setattr(
        Path,
        "read_bytes",
        lambda self: read(self) + (b"\n# edited" if self in changed else b""),
    )


@pytest.mark.parametrize(
    ("kind", "relevant"),
    [
        ("source_snapshot", "corpus/retained_subset.py"),
        ("source_snapshot", "corpus/pdf_text.py"),
        ("source_snapshot", "corpus/split_bundle.py"),
        ("native_mixture", "corpus/mixture_index.py"),
        ("tokenizer", "data/tokenizer.py"),
        ("prepared_data", "data/packing.py"),
        ("prepared_array", "data/verification.py"),
        ("selected_mixture", "config/data.py"),
        ("stage_bundle", "staging.py"),
        ("stage_inventory_file", "data/encoding.py"),
    ],
)
def test_receipt_keys_ignore_unrelated_modules_and_follow_relevant_ones(
    kind: str, relevant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = authority.verifier_authority(kind, 1)["sha256"]
    builder_only = (
        (
            "corpus/split_freeze.py",
            "corpus/streaming_split_freeze.py",
            "corpus/completed_preparation.py",
            "corpus/large_build.py",
            "corpus/pipeline.py",
        )
        if kind == "source_snapshot"
        else ()
    )
    _edited(
        monkeypatch,
        "memory.py",
        "engines/base.py",
        "cli/main.py",
        "training/run_reporting.py",
        *builder_only,
    )
    assert authority.verifier_authority(kind, 1)["sha256"] == before
    _edited(monkeypatch, relevant)
    assert authority.verifier_authority(kind, 1)["sha256"] != before


def test_model_only_edits_leave_data_receipts_reusable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = (
        "source_snapshot",
        "tokenizer",
        "native_mixture",
        "prepared_data",
        "prepared_array",
        "selected_mixture",
        "stage_bundle",
    )
    before = {kind: authority.verifier_authority(kind, 1)["sha256"] for kind in keys}
    _edited(monkeypatch, "config/models.py")
    after = {kind: authority.verifier_authority(kind, 1)["sha256"] for kind in keys}
    assert {kind for kind in keys if before[kind] != after[kind]} == {"stage_bundle"}
