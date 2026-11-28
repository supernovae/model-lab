"""Signed checkpoints for disposable, host-local release verification indexes."""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from klab.canonical import canonical_json
from klab.corpus.build_stages import StageStore
from klab.corpus.release_receipt import lookup, record
from klab.corpus.shards import range_file_identity
from klab.result_publication import read_canonical, sync_directory
from klab.safe_io import rename_noreplace, symlinked

if TYPE_CHECKING:
    from klab.verification_proofs import ProofStore


def checked_index(
    store: StageStore, proofs: ProofStore, stage: str, inputs, dependencies
) -> tuple[Path, str, bool]:
    key = store.key(inputs)
    path = store.directory(stage, key)
    if symlinked(path):
        raise ValueError(f"unsafe release index directory: {path}")
    hit = (
        path.is_dir()
        and lookup(
            proofs,
            "release_index",
            path,
            key,
            list(dependencies),
            skip_index_on_missing=True,
        ).hit
    )
    return path, key, hit


def run_index(store, proofs, stage, inputs, dependencies, produce, *, on_reuse):
    """Publish closed SQLite files and reuse their exact signed generations."""
    path, key, hit = checked_index(store, proofs, stage, inputs, dependencies)
    if hit:
        on_reuse()
        return path, read_canonical(path / "result.json")
    if path.exists():
        shutil.rmtree(path)
    store.discard_incomplete(stage)
    generations = {file: range_file_identity(file) for file in dependencies}
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    sync_directory(path.parent.parent)
    with tempfile.TemporaryDirectory(prefix=".incomplete-", dir=path.parent) as work:
        staging = Path(work)
        result = {}
        produce(staging, result)
        (staging / "result.json").write_bytes(canonical_json(result) + b"\n")
        for file in staging.iterdir():
            with file.open("rb") as stream:
                os.fsync(stream.fileno())
        sync_directory(staging)
        if any(
            range_file_identity(file) != stamp for file, stamp in generations.items()
        ):
            raise ValueError("release row index inputs changed")
        rename_noreplace(staging, path)
        sync_directory(path.parent)
    record(
        proofs,
        "release_index",
        path,
        key,
        list(dependencies),
        shared_generations=generations,
    )
    store.prune(stage, keep=1, protect=key)
    return path, result
