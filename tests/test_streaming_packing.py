from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pytest
from test_training import config

from klab.data.conversations import RenderedConversation
from klab.data.encoding import PreparationEncoder, validate_tokenizer_batch_limits
from klab.data.packing import _collect, _collect_streaming, prepare_data
from klab.data.tokenizer import load_tokenizer


def _stories(monkeypatch: pytest.MonkeyPatch, texts: list[str]) -> None:
    monkeypatch.setattr(
        "klab.data.packing._source_documents",
        lambda _config, _split, **_kwargs: (
            RenderedConversation(text, ((0, len(text)),), "all_tokens")
            for text in texts
        ),
    )


def test_streaming_arrays_match_scalar_ids_and_byte_addresses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = config(tmp_path)
    tokenizer = load_tokenizer(run.tokenizer.path)
    texts = [f"The tiny fox found a blue stone number {index}." for index in range(23)]
    _stories(monkeypatch, texts)
    dataset = run.dataset.model_copy(
        update={"train_max_documents": len(texts), "train_max_tokens": 10_000}
    )
    settings = {"byte_table_size": 1024, "byte_ngram_size": 3}
    expected_ids, _, expected_byte, expected_stats = _collect(
        dataset, tokenizer, "train", **settings
    )
    stats = _collect_streaming(
        dataset,
        tokenizer,
        "train",
        tmp_path,
        selected_documents=len(texts),
        **settings,
    )
    for name, values in (
        ("train.npy", expected_ids),
        ("train_byte_addresses.npy", expected_byte),
    ):
        expected = io.BytesIO()
        np.save(expected, values, allow_pickle=False)
        assert (tmp_path / name).read_bytes() == expected.getvalue()
    assert not (tmp_path / "train_supervision.npy").exists()
    assert stats["retained_documents"] == expected_stats["retained_documents"]
    assert stats["truncated_documents"] == 0
    assert not list(tmp_path.glob("*.raw"))


def test_batched_preparation_matches_scalar_across_fresh_rayon_processes(
    tmp_path: Path,
) -> None:
    run = config(tmp_path)
    run = run.model_copy(
        update={
            "model": run.model.model_copy(
                update={
                    "memory": "byte",
                    "memory_table_size": 1024,
                    "memory_dim": 8,
                    "memory_ngram_size": 3,
                }
            )
        }
    )
    paths = {}
    for split, count in (("train", 71), ("validation", 29)):
        path = tmp_path / f"{split}.jsonl"
        records = [
            {"text": f"{split} {n} fox café 🦊\n```python\nx = {n} * 3\n```"}
            for n in range(count)
        ]
        path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in records),
            encoding="utf-8",
        )
        paths[f"{split}_path"] = path
    dataset = run.dataset.model_copy(
        update={
            "source": "local_text",
            "license": "fixture",
            "train_max_documents": 71,
            "validation_max_documents": 29,
            "train_max_tokens": 50_000,
            "validation_max_tokens": 50_000,
            **paths,
        }
    )
    run = run.model_copy(update={"dataset": dataset})
    config_path = tmp_path / "run.json"
    config_path.write_text(run.model_dump_json(), encoding="utf-8")
    script = """
import hashlib, json, sys
from pathlib import Path
from klab.config.models import RunConfig
from klab.data.packing import prepare_data
from klab.data.tokenizer import load_tokenizer
from klab.resource_envelope import ResourceEnvelope
run = RunConfig.model_validate_json(Path(sys.argv[1]).read_text())
run = run.model_copy(update={"dataset": run.dataset.model_copy(
    update={"cache_dir": Path(sys.argv[2])})})
prepared = prepare_data(
    run, load_tokenizer(run.tokenizer.path),
    tokenizer_batch_documents=int(sys.argv[3]),
    tokenizer_batch_source_bytes=int(sys.argv[4]),
    resource_envelope=ResourceEnvelope(
        resource_envelope_version=1, max_workers=int(sys.argv[5]),
        preparation_shard_workers=int(sys.argv[6])
    ),
)
print(json.dumps({
    "manifest": prepared.manifest,
    "arrays": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
               for path in prepared.root.glob("*.npy")},
}))
"""
    reference = None
    coordinates = [
        (workers, documents, 1)
        for workers, documents in [(1, 1), *product((1, 2, 4), (16, 64, 256))]
    ]
    coordinates += [(2, 16, 2), (4, 256, 2), (3, 16, 2), (3, 16, 8), (4, 16, 4)]
    for workers, documents, shards in coordinates:
        cache_dir = tmp_path / f"cache-{workers}-{documents}-{shards}"
        cache_dir.mkdir()
        environment = os.environ.copy()
        environment.update(
            HF_HUB_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
            UV_OFFLINE="1",
            RAYON_NUM_THREADS=str(workers),
            KLAB_WORK_DIR=str(tmp_path),
        )
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                script,
                str(config_path),
                str(cache_dir),
                str(documents),
                "3000",
                str(workers),
                str(shards),
            ],
            capture_output=True,
            text=True,
            env=environment,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        actual = json.loads(result.stdout)
        if reference is None:
            reference = actual
        else:
            assert actual == reference


@pytest.mark.parametrize(
    ("documents", "source_bytes"),
    [(0, 100), (257, 100), (True, 100), (1, 8_388_609)],
)
def test_invalid_batch_limits_rejected(documents: object, source_bytes: object) -> None:
    with pytest.raises(ValueError, match="tokenizer_batch_"):
        validate_tokenizer_batch_limits(documents, source_bytes)


def test_batch_byte_boundary_and_oversized_document(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = config(tmp_path)
    tokenizer = load_tokenizer(run.tokenizer.path)
    texts = ["café", "fox", "𝄞", "tiny"]
    _stories(monkeypatch, texts)
    dataset = run.dataset.model_copy(
        update={"train_max_documents": len(texts), "train_max_tokens": 1000}
    )
    expected, _, byte, _ = _collect(dataset, tokenizer, "train")
    root = tmp_path / "bounded"
    root.mkdir()
    _collect_streaming(
        dataset,
        tokenizer,
        "train",
        root,
        selected_documents=len(texts),
        tokenizer_batch_documents=2,
        tokenizer_batch_source_bytes=5,
    )
    assert np.array_equal(np.load(root / "train.npy"), expected)
    assert not (root / "train_supervision.npy").exists()
    assert byte is None
    oversize = tmp_path / "oversize"
    oversize.mkdir()
    with pytest.raises(ValueError, match="exceeds tokenizer_batch_source_bytes"):
        _collect_streaming(
            dataset,
            tokenizer,
            "train",
            oversize,
            selected_documents=len(texts),
            tokenizer_batch_documents=2,
            tokenizer_batch_source_bytes=4,
        )
    assert not (oversize / "train.npy").exists()


def test_preregistered_large_record_fits_explicit_eight_mib_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    run = config(tmp_path)
    text = "x" * 4_943_884
    # Only the complete record is a known token; truncation or segmentation
    # changes the packed IDs rather than merely changing incidental metadata.
    tokenizer = Tokenizer(
        WordLevel({"<unk>": 0, "<eos>": 1, text: 2}, unk_token="<unk>")
    )
    _stories(monkeypatch, [text])
    dataset = run.dataset.model_copy(
        update={"train_max_documents": 1, "train_max_tokens": len(text) + 1}
    )
    root = tmp_path / "eight-mib"
    root.mkdir()
    stats = _collect_streaming(
        dataset,
        tokenizer,
        "train",
        root,
        selected_documents=1,
        tokenizer_batch_documents=256,
        tokenizer_batch_source_bytes=8_388_608,
    )
    assert np.array_equal(np.load(root / "train.npy"), np.array([2, 1], dtype=np.int32))
    assert stats["retained_documents"] == 1
    assert stats["truncated_documents"] == 0
    assert not (root / "train_supervision.npy").exists()
    _stories(monkeypatch, ["x" * 8_388_609])
    oversized = tmp_path / "over-eight-mib"
    oversized.mkdir()
    with pytest.raises(ValueError, match="exceeds tokenizer_batch_source_bytes"):
        _collect_streaming(
            dataset,
            tokenizer,
            "train",
            oversized,
            selected_documents=1,
            tokenizer_batch_source_bytes=8_388_608,
        )
    assert not (oversized / "train.npy").exists()


def test_batch_boundaries_preserve_output_using_real_child(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = config(tmp_path)
    tokenizer = load_tokenizer(run.tokenizer.path)
    texts = ["café", "fox", "𝄞", "tiny"]
    _stories(monkeypatch, texts)
    dataset = run.dataset.model_copy(
        update={"train_max_documents": len(texts), "train_max_tokens": 1000}
    )
    observed: list[tuple[int, int]] = []
    real_encode = PreparationEncoder.encode

    def observe(self: PreparationEncoder, documents: list[str]):
        observed.append(
            (len(documents), sum(len(s.encode("utf-8")) for s in documents))
        )
        return real_encode(self, documents)

    monkeypatch.setattr(PreparationEncoder, "encode", observe)
    root = tmp_path / "observed"
    root.mkdir()
    _collect_streaming(
        dataset,
        tokenizer,
        "train",
        root,
        selected_documents=len(texts),
        tokenizer_batch_documents=2,
        tokenizer_batch_source_bytes=8,
    )
    assert observed == [(2, 8), (2, 8)]
    expected, _, _, _ = _collect(dataset, tokenizer, "train")
    assert np.array_equal(np.load(root / "train.npy"), expected)
    assert not (root / "train_supervision.npy").exists()


def test_real_worker_uses_scalar_encode_for_single_document(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from klab import token_encode_worker

    run = config(tmp_path)
    tokenizer = load_tokenizer(run.tokenizer.path)
    batches = [["café"], ["fox", "𝄞"]]
    expected = [
        [tokenizer.encode(text, add_special_tokens=False).ids for text in batch]
        for batch in batches
    ]
    # A real worker process: text and IDs cross the pipe as binary frames.
    with PreparationEncoder(tokenizer, max_workers=1) as encoder:
        assert [encoder.encode(batch) for batch in batches] == expected

    calls = []

    class Recording:
        def encode(self, text, *, add_special_tokens):
            calls.append(("scalar", text, add_special_tokens))
            return tokenizer.encode(text, add_special_tokens=add_special_tokens)

        def encode_batch(self, texts, *, add_special_tokens):
            calls.append(("batch", texts, add_special_tokens))
            return tokenizer.encode_batch(texts, add_special_tokens=add_special_tokens)

    monkeypatch.setattr(token_encode_worker, "_tokenizer", Recording())
    for batch in batches:
        token_encode_worker.encode_texts(
            token_encode_worker.unpack_texts(token_encode_worker.pack_texts(batch))
        )
    assert calls == [("scalar", "café", False), ("batch", ["fox", "𝄞"], False)]


def test_streaming_rejects_partial_story_and_short_source(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = config(tmp_path)
    tokenizer = load_tokenizer(run.tokenizer.path)
    texts = ["The fox ran to the river.", "The fox returned home safely."]
    _stories(monkeypatch, texts)
    dataset = run.dataset.model_copy(update={"train_max_tokens": 10_000})
    first_ids = tokenizer.encode(texts[0], add_special_tokens=False).ids
    capped = dataset.model_copy(update={"train_max_tokens": len(first_ids) + 1})
    (tmp_path / "capped").mkdir()
    (tmp_path / "short").mkdir()
    with pytest.raises(ValueError, match="token cap would truncate selected story"):
        _collect_streaming(
            capped, tokenizer, "train", tmp_path / "capped", selected_documents=2
        )
    with pytest.raises(ValueError, match="selected distinct stories; required 3"):
        _collect_streaming(
            dataset, tokenizer, "train", tmp_path / "short", selected_documents=3
        )


def test_token_cap_failure_does_not_acquire_subsequent_source_record(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = config(tmp_path)
    tokenizer = load_tokenizer(run.tokenizer.path)
    texts = ["fox", "fox code " * 40, "must never be acquired"]
    acquired: list[str] = []

    def documents(_cfg, _split, **_kwargs):
        for text in texts:
            acquired.append(text)
            yield RenderedConversation(text, ((0, len(text)),), "all_tokens")

    monkeypatch.setattr("klab.data.packing._source_documents", documents)
    first = len(tokenizer.encode(texts[0], add_special_tokens=False).ids)
    dataset = run.dataset.model_copy(
        update={"train_max_documents": 3, "train_max_tokens": first + 2}
    )
    with pytest.raises(ValueError, match="token cap would truncate selected story 2"):
        _collect_streaming(
            dataset,
            tokenizer,
            "train",
            tmp_path,
            selected_documents=3,
            tokenizer_batch_source_bytes=500,
        )
    assert acquired == texts[:2]
    assert not (tmp_path / "train.npy").exists()


def test_empty_records_resume_in_order_without_encoding_or_overconsuming(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from klab.data.preparation_chunks import PreparationChunks

    run = config(tmp_path)
    tokenizer = load_tokenizer(run.tokenizer.path)
    texts = ["", "café 🦊", "", "", "fox", "", "def f(x): return x + 1", "unused"]
    acquired = []

    def documents(*_args, **_kwargs):
        for text in texts:
            acquired.append(text)
            yield RenderedConversation(text, ((0, len(text)),), "all_tokens")

    monkeypatch.setattr("klab.data.packing._source_documents", documents)
    encoded = []
    encode = PreparationEncoder.encode

    def record(self, batch):
        encoded.extend(batch)
        return encode(self, batch)

    monkeypatch.setattr(PreparationEncoder, "encode", record)
    root = tmp_path / "empty-records.tmp"
    owner = PreparationChunks(
        root,
        cache_identity={"fixture": "generated"},
        binding={"fixture": "empty"},
        arrays={"ids": np.dtype(np.int32), "byte_addresses": np.dtype(np.int32)},
        record_limit=3,
    )
    with owner:
        stats = _collect_streaming(
            run.dataset,
            tokenizer,
            "train",
            root,
            selected_documents=3,
            byte_table_size=1024,
            byte_ngram_size=3,
            chunks=owner.open_split("train"),
            tokenizer_batch_documents=16,
        )
    expected_texts = [texts[index] for index in (1, 4, 6)]
    assert acquired == texts[:7]
    assert encoded == expected_texts
    assert {
        name: stats[name]
        for name in (
            "acquired_documents",
            "retained_documents",
            "skipped_documents",
            "truncated_documents",
        )
    } == {
        "acquired_documents": 7,
        "retained_documents": 3,
        "skipped_documents": 4,
        "truncated_documents": 0,
    }
    expected_ids = [
        token
        for text in expected_texts
        for token in [
            *tokenizer.encode(text, add_special_tokens=False).ids,
            tokenizer.token_to_id("<eos>"),
        ]
    ]
    assert np.load(root / "train.npy").tolist() == expected_ids
    resumed = PreparationChunks(
        root,
        cache_identity={"fixture": "generated"},
        binding={"fixture": "empty"},
        arrays={"ids": np.dtype(np.int32), "byte_addresses": np.dtype(np.int32)},
        record_limit=3,
    )
    with resumed:
        _collect_streaming(
            run.dataset,
            tokenizer,
            "train",
            root,
            selected_documents=3,
            byte_table_size=1024,
            byte_ngram_size=3,
            chunks=resumed.open_split("train"),
            tokenizer_batch_documents=16,
        )
    assert acquired == texts[:7] * 2
    assert encoded == expected_texts
    assert np.load(root / "train.npy").tolist() == expected_ids


def test_parallel_shards_join_on_failure_and_resume_verified_chunks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from dataclasses import replace
    from threading import Barrier

    from klab.data import encoding, local_sources, packing, preparation_chunks
    from klab.resource_envelope import ResourceEnvelope
    from klab.verification_proofs import ProofStore, verification_options

    # This exercises the chunked path's own failure and resume handling.
    monkeypatch.setattr(packing, "TOKEN_STORE_ENABLED", False)
    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    options = verification_options(tmp_path)

    run = config(tmp_path)
    paths = {}
    for split in ("train", "validation"):
        path = tmp_path / f"{split}.jsonl"
        path.write_text(
            "".join(
                json.dumps({"text": f"{split} fox {n} café"}) + "\n" for n in range(8)
            )
        )
        paths[f"{split}_path"] = path
    run = run.model_copy(
        update={
            "dataset": run.dataset.model_copy(
                update={
                    "source": "local_text",
                    "license": "fixture",
                    **paths,
                    "train_max_documents": 8,
                    "validation_max_documents": 8,
                    "train_max_tokens": 1000,
                    "validation_max_tokens": 1000,
                }
            )
        }
    )
    tokenizer = load_tokenizer(run.tokenizer.path)
    # Pin a tiny two-worker capacity so this also tests concurrency on CI hosts.
    plan = encoding.tokenizer_work_plan(1)
    monkeypatch.setattr(
        "klab.data.preparation_workers.tokenizer_work_plan",
        lambda cap: replace(plan, workers=min(2, cap or 2)),
    )
    initialize = preparation_chunks.PreparationChunks.__init__

    def tiny_chunks(self, *args, **kwargs):
        kwargs["record_limit"] = 4
        initialize(self, *args, **kwargs)

    monkeypatch.setattr(preparation_chunks.PreparationChunks, "__init__", tiny_chunks)
    barrier = Barrier(2)
    real_seal = preparation_chunks._after_sealed_chunk

    def interrupt(split, index, receipt):
        if split == "train" and index == 0:
            if receipt.parent.name.startswith("work-"):
                barrier.wait(timeout=10)
            else:
                raise ValueError("fixture interrupt after committed shard")

    monkeypatch.setattr(preparation_chunks, "_after_sealed_chunk", interrupt)
    with pytest.raises(
        (ValueError, RuntimeError), match="fixture interrupt|sibling shard"
    ):
        prepare_data(
            run,
            tokenizer,
            resource_envelope=ResourceEnvelope(
                resource_envelope_version=1, max_workers=2, preparation_shard_workers=2
            ),
            tokenizer_batch_documents=4,
            **options,
        )
    staged = [
        p
        for p in run.dataset.cache_dir.rglob("staging.json")
        if not p.parent.name.startswith("work-")
    ]
    assert len(staged) == 1
    assert not (staged[0].parent / "manifest.json").exists()
    assert len(list(staged[0].parent.glob("*.receipt.json"))) == 1
    monkeypatch.setattr(preparation_chunks, "_after_sealed_chunk", real_seal)

    def unexpected_source_audit(*args, **kwargs):
        pytest.fail("completed source audit ran again")

    monkeypatch.setattr(
        local_sources, "require_isolated_splits", unexpected_source_audit
    )

    encoded = []
    original_encode = PreparationEncoder.encode

    def record_encoding(self, texts):
        encoded.extend(texts)
        return original_encode(self, texts)

    monkeypatch.setattr(PreparationEncoder, "encode", record_encoding)
    monkeypatch.setattr(preparation_chunks, "_ASSEMBLY_WINDOW", 1)
    envelope = ResourceEnvelope(
        resource_envelope_version=1, max_workers=1, preparation_shard_workers=1
    )
    publish = ProofStore.publish

    def stop_after_array_window(self, path, payload, **kwargs):
        saved = publish(self, path, payload, **kwargs)
        if saved and payload.get("state", {}).get("next_chunk") == 1:
            raise RuntimeError("fixture interrupt during array assembly")
        return saved

    monkeypatch.setattr(ProofStore, "publish", stop_after_array_window)
    with pytest.raises(RuntimeError, match="during array assembly"):
        prepare_data(run, tokenizer, resource_envelope=envelope, **options)
    with (staged[0].parent / "train.tmp.npy").open("ab") as stream:
        stream.write(b"uncommitted tail")
    destination = staged[0].parent.with_suffix("")
    assert encoded == [f"train fox {n} café" for n in range(4, 8)]
    monkeypatch.setattr(ProofStore, "publish", publish)
    array_reads = []
    source_reads = []
    original_open = Path.open

    def track_array_reads(self, mode="r", *args, **kwargs):
        if mode == "rb" and self in paths.values():
            source_reads.append(self.name)
        if (
            mode == "rb"
            and self.parent in {staged[0].parent, destination}
            and (self.suffix == ".raw" or self.name in {"train.npy", "validation.npy"})
        ):
            array_reads.append(self.name)
        return original_open(self, mode, *args, **kwargs)

    def stop_at_validation(self, texts):
        if any(text.startswith("validation ") for text in texts):
            raise InterruptedError("fixture interrupt at validation")
        return record_encoding(self, texts)

    monkeypatch.setattr(Path, "open", track_array_reads)
    monkeypatch.setattr(PreparationEncoder, "encode", stop_at_validation)
    with pytest.raises(InterruptedError, match="at validation"):
        prepare_data(run, tokenizer, resource_envelope=envelope, **options)
    assert array_reads == ["train-000001.ids.raw"]
    assert (staged[0].parent / "train.npy").is_file()

    monkeypatch.setattr(PreparationEncoder, "encode", record_encoding)
    publish_prepared = packing._publish_prepared_directory

    def stop_before_publish(*_args):
        raise InterruptedError("fixture interrupt before prepared publication")

    monkeypatch.setattr(packing, "_publish_prepared_directory", stop_before_publish)
    with pytest.raises(InterruptedError, match="before prepared publication"):
        prepare_data(run, tokenizer, resource_envelope=envelope, **options)

    array_reads.clear()
    source_reads.clear()
    monkeypatch.setattr(packing, "_publish_prepared_directory", publish_prepared)

    def unexpected_worker_start(self):
        pytest.fail("completed splits started tokenizer workers")

    monkeypatch.setattr(
        packing.PreparationWorkers, "__enter__", unexpected_worker_start
    )
    unlink = Path.unlink

    def stop_during_cleanup(self, *args, **kwargs):
        unlink(self, *args, **kwargs)
        if self == destination / "train-000000.ids.raw":
            raise InterruptedError("fixture interrupt during published cleanup")

    monkeypatch.setattr(Path, "unlink", stop_during_cleanup)
    with pytest.raises(InterruptedError, match="during published cleanup"):
        prepare_data(run, tokenizer, resource_envelope=envelope, **options)
    assert array_reads == []
    assert source_reads == []
    monkeypatch.setattr(Path, "unlink", unlink)

    survivor = destination / "train-000001.ids.raw"
    original = survivor.read_bytes()
    before = survivor.stat()
    survivor.write_bytes(bytes([original[0] ^ 1]) + original[1:])
    os.utime(survivor, ns=(before.st_atime_ns, before.st_mtime_ns))
    with pytest.raises(ValueError, match="prepared file digest mismatch"):
        prepare_data(run, tokenizer, resource_envelope=envelope, **options)
    assert (destination / "staging.json").exists()
    assert survivor.exists()
    survivor.write_bytes(original)

    array_reads.clear()
    prepared = prepare_data(run, tokenizer, resource_envelope=envelope, **options)
    assert array_reads == [survivor.name]
    for split in ("train", "validation"):
        expected = [
            token
            for n in range(8)
            for token in [
                *tokenizer.encode(
                    f"{split} fox {n} café", add_special_tokens=False
                ).ids,
                tokenizer.token_to_id("<eos>"),
            ]
        ]
        assert np.load(prepared.root / f"{split}.npy").tolist() == expected
    receipt = json.loads(
        prepared.root.with_name(prepared.root.name + ".preparation.json").read_text()
    )
    assert receipt["shard_workers"] == 0
    assert receipt["reused_input_bytes"] > 0
    assert receipt["reused_assembly_bytes"] == sum(
        path.stat().st_size for path in prepared.root.glob("*.npy")
    )
    assert sorted(encoded) == sorted(
        [f"train fox {n} café" for n in range(4, 8)]
        + [f"validation fox {n} café" for n in range(8)]
    )
    assert not list(prepared.root.glob("work-*"))
    assert not (prepared.root / "staging.json").exists()

    array_reads.clear()
    cached = prepare_data(run, tokenizer, resource_envelope=envelope, **options)
    assert cached.manifest["manifest_sha256"] == prepared.manifest["manifest_sha256"]
    assert array_reads == []
    assert source_reads == []
    prepare_data(
        run,
        tokenizer,
        resource_envelope=envelope,
        proof_store=options["proof_store"],
        verification_mode="cold",
    )
    assert sorted(array_reads) == ["train.npy", "validation.npy"]
    assert sorted(source_reads) == ["train.jsonl", "validation.jsonl"]


def test_parallel_token_cap_stops_before_next_record_and_preserves_frontier(
    tmp_path: Path,
):
    from klab.data.preparation_chunks import PreparationChunks
    from klab.data.preparation_telemetry import PreparationTelemetry
    from klab.data.preparation_workers import (
        PreparationWorkers,
        collect_parallel_stream,
    )
    from klab.resource_envelope import ResourceEnvelope

    run = config(tmp_path)
    tokenizer = load_tokenizer(run.tokenizer.path)
    texts = [f"The fox explored a different meadow {n}." for n in range(3)]
    visited = []

    def documents():
        for text in texts:
            visited.append(text)
            yield RenderedConversation(text, ((0, len(text)),), "all_tokens")

    eos = tokenizer.token_to_id("<eos>")
    root = tmp_path / "bounded.tmp"
    owner = PreparationChunks(
        root,
        cache_identity={"fixture": "bounded"},
        binding={"fixture": "bounded"},
        arrays={"ids": np.dtype(np.int32)},
    )
    with (
        owner,
        PreparationWorkers(
            tokenizer,
            root,
            envelope=ResourceEnvelope(
                resource_envelope_version=1, max_workers=2, preparation_shard_workers=2
            ),
            parallel_supported=True,
        ) as workers,
    ):
        split = owner.open_split("train")
        with pytest.raises(ValueError, match="token cap would truncate"):
            collect_parallel_stream(
                documents(),
                split,
                workers,
                selected_documents=3,
                max_tokens=len(tokenizer.encode(texts[0], add_special_tokens=False).ids)
                + 2,
                batch_documents=1,
                batch_source_bytes=1024,
                transform=lambda model, ids, text: {"ids": ids + [eos]},
                telemetry=PreparationTelemetry(root),
            )
    assert visited == texts[:2]
    assert split.state["acquired_documents"] == 1
    assert not (root / "train.npy").exists()
    with PreparationChunks(
        root,
        cache_identity={"fixture": "bounded"},
        binding={"fixture": "bounded"},
        arrays={"ids": np.dtype(np.int32)},
    ) as resumed:
        assert resumed.open_split("train").state == split.state
        assert not list(root.glob("work-*"))


def test_worker_scratch_cleanup_preserves_unexpected_files(tmp_path: Path):
    from klab.data.preparation_chunks import PreparationChunks

    root = tmp_path / "owned.tmp"
    settings = {
        "cache_identity": {"fixture": "scratch"},
        "binding": {"fixture": "scratch"},
        "arrays": {"ids": np.dtype(np.int32)},
    }
    with (
        PreparationChunks(root, **settings) as owner,
        owner.work_chunks("train", 0) as work,
    ):
        unexpected = work.root / "keep-me.txt"
        unexpected.write_text("unrelated")
    with pytest.raises(ValueError, match="unexpected preparation work entry"):
        PreparationChunks(root, **settings)
    assert unexpected.read_text() == "unrelated"
    assert (unexpected.parent / "staging.json").exists()


def test_worker_adoption_refuses_changed_raw_bytes(tmp_path: Path):
    from klab.data.preparation_chunks import PreparationChunks

    with PreparationChunks(
        tmp_path / "changed.tmp",
        cache_identity={"fixture": "changed"},
        binding={"fixture": "changed"},
        arrays={"ids": np.dtype(np.int32)},
    ) as owner:
        destination = owner.open_split("train")
        with owner.work_chunks("train", 0) as scratch:
            work = scratch.open_split("train")
            work.append_record(1, {"ids": [1, 2, 3]})
            work.seal()
        raw = next(work.root.glob("*.ids.raw"))
        before = raw.stat()
        raw.write_bytes(b"\0" * before.st_size)
        os.utime(raw, ns=(before.st_atime_ns, before.st_mtime_ns + 1_000_000_000))
        with pytest.raises(ValueError, match="worker raw chunk changed"):
            destination.adopt(work, first_acquired_index=1)
        assert destination.state["acquired_documents"] == 0
        assert not list(owner.root.glob("*.receipt.json"))


@pytest.mark.parametrize(
    ("model_change", "reason"),
    [
        ({"dropout": 0.1}, "BPE dropout is enabled"),
        ({"byte_fallback": True}, "byte fallback is enabled"),
    ],
)
def test_unsafe_parallel_tokenizer_uses_reported_serial_fallback(
    tmp_path: Path, monkeypatch, capsys, model_change, reason
):
    from tokenizers import Tokenizer

    from klab.resource_envelope import ResourceEnvelope

    monkeypatch.setenv("KLAB_WORK_DIR", str(tmp_path / "work"))
    run = config(tmp_path)
    spec = json.loads(load_tokenizer(run.tokenizer.path).to_str())
    spec["model"].update(model_change)
    tokenizer = Tokenizer.from_str(json.dumps(spec))
    paths = {}
    for split in ("train", "validation"):
        path = tmp_path / f"{split}.jsonl"
        path.write_text(json.dumps({"text": f"{split} fox café " * 32}) + "\n")
        paths[f"{split}_path"] = path
    run = run.model_copy(
        update={
            "dataset": run.dataset.model_copy(
                update={
                    "source": "local_text",
                    "license": "fixture",
                    **paths,
                    "train_max_documents": 1,
                    "validation_max_documents": 1,
                    "train_max_tokens": 1000,
                    "validation_max_tokens": 1000,
                }
            )
        }
    )
    prepared = prepare_data(
        run,
        tokenizer,
        resource_envelope=ResourceEnvelope(
            resource_envelope_version=1, max_workers=2, preparation_shard_workers=2
        ),
    )
    receipt = json.loads(
        prepared.root.with_name(prepared.root.name + ".preparation.json").read_text()
    )
    assert receipt["worker_pool"]["requested_workers"] == 2
    assert receipt["worker_pool"]["effective_workers"] == 1
    assert receipt["worker_pool"]["fallback"] == "tokenizer_not_parallel_eligible"
    assert prepared.manifest["train"]["retained_documents"] == 1
    # The slower route is announced with its cause, not only recorded.
    assert f"one worker and without the reusable token store, because {reason}" in (
        capsys.readouterr().err
    )
