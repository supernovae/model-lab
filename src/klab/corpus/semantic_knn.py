"""Deterministic semantic-cluster coherent ordering (MinHash + SimHash + LSH + NN-TSP).

Computes 128-permutation MinHash and 128-bit TF-weighted SimHash sketches over
eligible TRAIN documents across ``EncoderPool`` workers, partitions documents
into coarse LSH buckets, and runs greedy nearest-neighbor TSP chaining within
each bucket so semantically related documents pack into adjacent context
windows.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import struct
import unicodedata
from collections import Counter
from collections.abc import Iterable, Sequence
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np

from klab.canonical import canonical_digest
from klab.corpus.admission_inspection_cache import capture
from klab.corpus.build_stages import implementation_digests
from klab.corpus.mixture_index import ELIGIBLE
from klab.corpus.mixture_pipeline import mixture_writer
from klab.corpus.release import open_release
from klab.corpus.release_verify import current_settings
from klab.corpus.split_runs import SplitStages, checkpoint_stamp
from klab.data.encoding import EncoderPool, tokenizer_work_plan
from klab.data.verification import HashingWriter
from klab.progress import progress_phase
from klab.workdir import resolve_work_dir
from klab.workspace_preflight import check_storage, require_storage

_WORD_RE = re.compile(r"[^\W_]+")
_PREFIX_CHARS = 8192
_MAX_SHINGLES = 1024
_NUM_PERMS = 128
_SIMHASH_BITS = 128
_DEFAULT_LSH_BANDS = 16
_DEFAULT_MAX_BUCKET_SIZE = 2048
_BATCH_DOCS = 256
_FILE = "semantic_knn.bin"

# Record layout in semantic_knn.bin (sorted by ASCII document_id):
#   id (64B) | cluster_id (u64) | chain_rank (u64) | simhash_lo (u64) | simhash_hi (u64)
_ENTRY = struct.Struct("<64sQQQQ")
_DTYPE = np.dtype(
    [
        ("id", "S64"),
        ("cluster_id", "<u8"),
        ("chain_rank", "<u8"),
        ("simhash_lo", "<u8"),
        ("simhash_hi", "<u8"),
    ]
)

# Deterministic 128 universal-hash parameters (a_i odd, b_i) for 128-perm MinHash
# and 128-bit SimHash projections, generated once from fixed constants.
_MASK64 = (1 << 64) - 1


def _splitmix64_seq(seed: int, count: int) -> np.ndarray:
    out = np.empty(count, dtype=np.uint64)
    z = seed & _MASK64
    for i in range(count):
        z = (z + 0x9E3779B97F4A7C15) & _MASK64
        x = z
        x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
        x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
        x = (x ^ (x >> 31)) & _MASK64
        out[i] = x
    return out


_MH_A = _splitmix64_seq(0x6B6C61625F6D6861, _NUM_PERMS) | np.uint64(1)
_MH_B = _splitmix64_seq(0x6B6C61625F6D6862, _NUM_PERMS)
_SH_A = _splitmix64_seq(0x6B6C61625F736861, _SIMHASH_BITS) | np.uint64(1)
_SH_B = _splitmix64_seq(0x6B6C61625F736862, _SIMHASH_BITS)
_POPCOUNT_LUT = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)
_BIT_POWERS = (np.uint64(1) << np.arange(64, dtype=np.uint64)).astype(np.uint64)


def _shingle_counts(text: str) -> Counter[int]:
    """Extract deterministic 64-bit hashed unigram + 3-gram word shingle counts."""
    words = _WORD_RE.findall(text[:_PREFIX_CHARS].casefold())
    if not words:
        return Counter()
    # Keep informative words (len >= 2) plus 3-word shingles for phrase/code structure.
    counts: Counter[int] = Counter()
    filtered = [w for w in words if 2 <= len(w) <= 48][:_MAX_SHINGLES]
    for w in filtered:
        h = int.from_bytes(
            hashlib.blake2b(
                w.encode("utf-8"), digest_size=8, person=b"klab-sh1"
            ).digest(),
            "little",
        )
        counts[h] += 1
    if len(filtered) >= 3:
        for i in range(len(filtered) - 2):
            tri = f"{filtered[i]}\x1f{filtered[i + 1]}\x1f{filtered[i + 2]}"
            h = int.from_bytes(
                hashlib.blake2b(
                    tri.encode("utf-8"), digest_size=8, person=b"klab-sh3"
                ).digest(),
                "little",
            )
            counts[h] += 1
    return counts


def sketch_text(text: str) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(minhash_u32[128], simhash_u64[2])`` for one document."""
    counts = _shingle_counts(text)
    if not counts:
        return (
            np.full(_NUM_PERMS, np.uint32(0xFFFFFFFF), dtype=np.uint32),
            np.zeros(2, dtype=np.uint64),
        )
    # Cap distinct features to keep worst-case document cost bounded and vectorized.
    if len(counts) > _MAX_SHINGLES:
        items = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:_MAX_SHINGLES]
    else:
        items = list(counts.items())
    hashes = np.fromiter((h for h, _ in items), dtype=np.uint64, count=len(items))
    weights = np.fromiter(
        (1.0 + math.log(float(c)) for _, c in items),
        dtype=np.float32,
        count=len(items),
    )

    # 128-permutation MinHash via multiply-shift universal hashing (vectorized SIMD).
    with np.errstate(over="ignore"):
        mixed = hashes[:, None] * _MH_A[None, :] + _MH_B[None, :]
    minhash = (mixed >> np.uint64(32)).min(axis=0).astype(np.uint32)

    # 128-bit TF-weighted SimHash (sign of random +/-1 projections per feature).
    with np.errstate(over="ignore"):
        proj_bits = (hashes[:, None] * _SH_A[None, :] + _SH_B[None, :]) >> np.uint64(63)
    signs = np.where(proj_bits == 1, np.float32(1.0), np.float32(-1.0))
    accum = weights @ signs  # shape [128], float32
    bits = accum >= 0.0
    lo = np.uint64(
        int(np.bitwise_or.reduce(_BIT_POWERS[bits[:64]])) if bits[:64].any() else 0
    )
    hi = np.uint64(
        int(np.bitwise_or.reduce(_BIT_POWERS[bits[64:]])) if bits[64:].any() else 0
    )
    return minhash, np.array([lo, hi], dtype=np.uint64)


def sketch_texts(texts: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Compute ``(minhash_u32[N, 128], simhash_u64[N, 2])`` for a batch of texts."""
    n = len(texts)
    minhashes = np.empty((n, _NUM_PERMS), dtype=np.uint32)
    simhashes = np.empty((n, 2), dtype=np.uint64)
    for idx, text in enumerate(texts):
        mh, sh = sketch_text(text)
        minhashes[idx] = mh
        simhashes[idx] = sh
    return minhashes, simhashes


def _hamming_u64_pair(a: np.ndarray, b_rows: np.ndarray) -> np.ndarray:
    """Exact 128-bit Hamming distance between ``a`` [2] and ``b_rows`` [M, 2]."""
    xor = np.bitwise_xor(b_rows, a[None, :])
    as_bytes = xor.view(np.uint8).reshape(len(b_rows), 16)
    return _POPCOUNT_LUT[as_bytes].sum(axis=1, dtype=np.int32)


def simhash_similarity(lo_a: int, hi_a: int, lo_b: int, hi_b: int) -> float:
    """Cosine-aligned similarity in [0, 1] from two 128-bit SimHashes."""
    diff = (lo_a ^ lo_b).bit_count() + (hi_a ^ hi_b).bit_count()
    return 1.0 - diff / float(_SIMHASH_BITS)


def _gray_code_u64(x: int) -> int:
    return x ^ (x >> 1)


def _bucket_and_chain_stratum(
    doc_ids: list[bytes],
    minhashes: np.ndarray,
    simhashes: np.ndarray,
    *,
    lsh_bands: int,
    max_bucket_size: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Assign LSH buckets and greedy nearest-neighbor TSP chain ranks for one stratum.

    Returns ``(cluster_ids[N], chain_ranks[N], num_clusters)``.
    """
    n = len(doc_ids)
    if n == 0:
        return np.empty(0, dtype=np.uint64), np.empty(0, dtype=np.uint64), 0
    if n == 1:
        return np.ones(1, dtype=np.uint64), np.zeros(1, dtype=np.uint64), 1

    # Stage 1: Coarse LSH bucketing using MinHash bands.
    # For each band b in [0, lsh_bands), hash the band's rows into a 64-bit key.
    rows_per_band = max(1, _NUM_PERMS // lsh_bands)
    band_keys = np.empty((n, lsh_bands), dtype=np.uint64)
    for b in range(lsh_bands):
        col0 = b * rows_per_band
        col1 = min(_NUM_PERMS, col0 + rows_per_band)
        # Fast deterministic band signature via multiply-xor fold over uint32 rows.
        acc = np.full(n, np.uint64(0x9E3779B97F4A7C15 ^ (b + 1)), dtype=np.uint64)
        with np.errstate(over="ignore"):
            for col in range(col0, col1):
                acc = (acc * np.uint64(0xBF58476D1CE4E5B9)) ^ minhashes[:, col].astype(
                    np.uint64
                )
        band_keys[:, b] = acc

    # Count band-key support so each doc joins its largest shared LSH candidate bucket.
    band_counts: list[dict[int, int]] = []
    for b in range(lsh_bands):
        uniq, cnts = np.unique(band_keys[:, b], return_counts=True)
        band_counts.append(
            {int(k): int(c) for k, c in zip(uniq.tolist(), cnts.tolist(), strict=True)}
        )

    raw_buckets: dict[tuple[int, int], list[int]] = {}
    for i in range(n):
        best_support = 1
        best_band = -1
        best_key = 0
        for b in range(lsh_bands):
            k = int(band_keys[i, b])
            sup = band_counts[b][k]
            if sup > best_support or (
                sup == best_support and sup > 1 and (best_band < 0 or k < best_key)
            ):
                best_support = sup
                best_band = b
                best_key = k
        if best_band >= 0:
            bucket_id = (best_band, best_key)
        else:
            # Fallback to coarse 12-bit SimHash prefix so near-neighbors still group.
            prefix = int(simhashes[i, 0] >> np.uint64(52))
            bucket_id = (-1, prefix)
        raw_buckets.setdefault(bucket_id, []).append(i)

    # Stage 2: Split oversized buckets deterministically along SimHash Gray-code order
    # so every sub-bucket has <= max_bucket_size documents.
    final_buckets: list[list[int]] = []
    for bucket_key in sorted(raw_buckets):
        members = raw_buckets[bucket_key]
        if len(members) <= max_bucket_size:
            final_buckets.append(members)
        else:
            members_sorted = sorted(
                members,
                key=lambda idx: (
                    _gray_code_u64(int(simhashes[idx, 0])),
                    _gray_code_u64(int(simhashes[idx, 1])),
                    doc_ids[idx],
                ),
            )
            for start in range(0, len(members_sorted), max_bucket_size):
                final_buckets.append(members_sorted[start : start + max_bucket_size])

    # Stage 3: Order buckets by greedy nearest-neighbor over bucket SimHash centroids
    # (starting from the largest bucket, tie-break by smallest doc_id).
    num_buckets = len(final_buckets)
    centroids = np.empty((num_buckets, 2), dtype=np.uint64)
    bucket_tie = []
    for bi, members in enumerate(final_buckets):
        # Majority vote per bit of SimHash across bucket members.
        m_arr = simhashes[members]
        lo_bits = (
            (m_arr[:, 0:1] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)
        ).sum(axis=0)
        hi_bits = (
            (m_arr[:, 1:2] >> np.arange(64, dtype=np.uint64)[None, :]) & np.uint64(1)
        ).sum(axis=0)
        half = len(members) / 2.0
        lo_c = np.uint64(
            int(np.bitwise_or.reduce(_BIT_POWERS[lo_bits >= half]))
            if (lo_bits >= half).any()
            else 0
        )
        hi_c = np.uint64(
            int(np.bitwise_or.reduce(_BIT_POWERS[hi_bits >= half]))
            if (hi_bits >= half).any()
            else 0
        )
        centroids[bi, 0] = lo_c
        centroids[bi, 1] = hi_c
        bucket_tie.append(min(doc_ids[m] for m in members))

    bucket_order: list[int] = []
    remaining_buckets = list(range(num_buckets))
    first_b = min(
        remaining_buckets, key=lambda bi: (-len(final_buckets[bi]), bucket_tie[bi])
    )
    remaining_buckets.remove(first_b)
    bucket_order.append(first_b)
    while remaining_buckets:
        cur = centroids[bucket_order[-1]]
        rem_idx = np.asarray(remaining_buckets, dtype=np.int64)
        dists = _hamming_u64_pair(cur, centroids[rem_idx])
        min_d = int(dists.min())
        best_pos = min(
            (pos for pos, d in enumerate(dists.tolist()) if d == min_d),
            key=lambda pos: bucket_tie[remaining_buckets[pos]],
        )
        nxt = remaining_buckets.pop(best_pos)
        bucket_order.append(nxt)

    # Stage 4: Within each bucket, run deterministic greedy nearest-neighbor TSP chaining
    # maximizing 0.5 * MinHash_Jaccard + 0.5 * SimHash_similarity.
    cluster_ids = np.empty(n, dtype=np.uint64)
    chain_ranks = np.empty(n, dtype=np.uint64)
    global_rank = 0

    for cluster_ordinal, bi in enumerate(bucket_order, start=1):
        members = final_buckets[bi]
        m = len(members)
        if m == 1:
            idx = members[0]
            cluster_ids[idx] = np.uint64(cluster_ordinal)
            chain_ranks[idx] = np.uint64(global_rank)
            global_rank += 1
            continue

        # Sort members canonically by doc_id so tie-breaking is 100% independent of input order.
        members_canon = sorted(members, key=lambda idx: doc_ids[idx])
        m_mh = minhashes[members_canon]  # [m, 128] uint32
        m_sh = simhashes[members_canon]  # [m, 2] uint64
        visited = np.zeros(m, dtype=np.bool_)

        # Pick deterministic start: document closest to bucket centroid (tie-break by canon index).
        start_dists = _hamming_u64_pair(centroids[bi], m_sh)
        cur = int(np.argmin(start_dists))
        visited[cur] = True
        chain_local = [cur]

        for _ in range(m - 1):
            unvisited = np.flatnonzero(~visited)
            # Vectorized Jaccard (MinHash matches / 128) + SimHash similarity (1 - Hamming / 128)
            mh_matches = (m_mh[unvisited] == m_mh[cur][None, :]).sum(
                axis=1, dtype=np.int32
            )
            sh_sim_int = _SIMHASH_BITS - _hamming_u64_pair(m_sh[cur], m_sh[unvisited])
            # Combined integer score in [0, 256]; argmax picks lowest unvisited index on ties!
            score = mh_matches + sh_sim_int
            best_rel = int(np.argmax(score))
            nxt = int(unvisited[best_rel])
            visited[nxt] = True
            chain_local.append(nxt)
            cur = nxt

        for pos in chain_local:
            orig_idx = members_canon[pos]
            cluster_ids[orig_idx] = np.uint64(cluster_ordinal)
            chain_ranks[orig_idx] = np.uint64(global_rank)
            global_rank += 1

    return cluster_ids, chain_ranks, num_buckets


def _release_document_spans(
    releases, source_strata: dict[str, str]
) -> Iterable[tuple[Path, list[tuple[str, str, int, int]]]]:
    """Yield batches of ``(documents_jsonl_path, [(doc_id, stratum, offset, size), ...])``."""
    for release in releases:
        for doc_path in release.member_paths("documents.jsonl"):
            batch: list[tuple[str, str, int, int]] = []
            with doc_path.open("rb") as handle:
                while True:
                    offset = handle.tell()
                    line = handle.readline()
                    if not line:
                        break
                    row = json.loads(line)
                    stratum = source_strata.get(row["source_id"])
                    if (
                        row["split"] == "train"
                        and row["drop_reason"] is None
                        and row["rights"]["training_eligibility"] in ELIGIBLE
                        and stratum in row["domains"]
                    ):
                        batch.append((row["document_id"], stratum, offset, len(line)))
                        if len(batch) >= _BATCH_DOCS:
                            yield doc_path, batch
                            batch = []
            if batch:
                yield doc_path, batch


def _sketch_batches_with_pool(
    batches: list[tuple[Path, list[tuple[str, str, int, int]]]],
    *,
    workers: int,
) -> dict[str, tuple[list[bytes], list[np.ndarray], list[np.ndarray]]]:
    """Compute MinHash+SimHash sketches across ``EncoderPool`` workers (or inline if 1 worker)."""
    from klab import token_encode_worker

    by_stratum: dict[str, tuple[list[bytes], list[np.ndarray], list[np.ndarray]]] = {}
    total_docs = sum(len(items) for _, items in batches)
    if total_docs == 0:
        return by_stratum

    def _record(
        items: list[tuple[str, str, int, int]],
        mh: np.ndarray,
        sh: np.ndarray,
    ) -> None:
        for i, (doc_id, stratum, _, _) in enumerate(items):
            if len(doc_id) != 64:
                raise ValueError("semantic_knn document_id must be 64-char hex")
            bucket = by_stratum.setdefault(stratum, ([], [], []))
            bucket[0].append(doc_id.encode("ascii"))
            bucket[1].append(mh[i])
            bucket[2].append(sh[i])

    # Use EncoderPool workers when multiple batches warrant multi-core fan-out.
    use_pool = workers > 1 and len(batches) >= 2 and total_docs >= 128
    with progress_phase(
        "corpus_semantic_knn_sketch", total_work=total_docs, unit="documents"
    ) as progress:
        done = 0
        if use_pool:
            with EncoderPool(min(workers, len(batches)), "", eos=0) as pool:
                inflight = []
                max_inflight = min(workers, len(batches)) * 2
                for doc_path, items in batches:
                    locations = [(off, sz) for _, _, off, sz in items]
                    req = b"S" + token_encode_worker.pack_documents(
                        str(doc_path), locations
                    )
                    inflight.append((items, pool.submit(req)))
                    if len(inflight) >= max_inflight:
                        done_items, fut = inflight.pop(0)
                        mh_raw, sh_raw = fut.result()
                        mh = (
                            np.frombuffer(mh_raw, dtype=np.uint32)
                            .reshape(len(done_items), _NUM_PERMS)
                            .copy()
                        )
                        sh = (
                            np.frombuffer(sh_raw, dtype=np.uint64)
                            .reshape(len(done_items), 2)
                            .copy()
                        )
                        _record(done_items, mh, sh)
                        done += len(done_items)
                        progress.update(completed_work=done, emit=False)
                for done_items, fut in inflight:
                    mh_raw, sh_raw = fut.result()
                    mh = (
                        np.frombuffer(mh_raw, dtype=np.uint32)
                        .reshape(len(done_items), _NUM_PERMS)
                        .copy()
                    )
                    sh = (
                        np.frombuffer(sh_raw, dtype=np.uint64)
                        .reshape(len(done_items), 2)
                        .copy()
                    )
                    _record(done_items, mh, sh)
                    done += len(done_items)
                    progress.update(completed_work=done, emit=False)
        else:
            for doc_path, items in batches:
                locations = [(off, sz) for _, _, off, sz in items]
                texts = token_encode_worker.read_texts(str(doc_path), locations)
                mh, sh = sketch_texts(texts)
                _record(items, mh, sh)
                done += len(items)
                progress.update(completed_work=done, emit=False)
        progress.update(completed_work=done)
    return by_stratum


def build_semantic_knn_index(
    directory: Path,
    releases,
    source_strata: dict[str, str],
    *,
    lsh_bands: int = _DEFAULT_LSH_BANDS,
    max_bucket_size: int = _DEFAULT_MAX_BUCKET_SIZE,
    max_documents: int,
    workers: int | None = None,
) -> dict:
    """Sketch eligible TRAIN documents, LSH-bucket, NN-TSP chain, and seal index."""
    index_bytes = _ENTRY.size * max(1, max_documents)
    require_storage([check_storage(directory, projected_bytes=index_bytes)])
    if workers is None:
        plan = tokenizer_work_plan(None, default_cap=None)
        workers = max(1, int(plan.workers))
        # Respect explicit env cap if set in test/CI environments.
        env_workers = os.environ.get("KLAB_SEMANTIC_KNN_WORKERS")
        if env_workers:
            workers = max(1, int(env_workers))

    batches = list(_release_document_spans(releases, source_strata))
    by_stratum = _sketch_batches_with_pool(batches, workers=workers)

    all_rows: list[tuple[bytes, int, int, int, int]] = []
    clusters_by_stratum: dict[str, int] = {}
    indexed_total = 0

    with progress_phase("corpus_semantic_knn_chain", unit="strata") as progress:
        for stratum in sorted(by_stratum):
            doc_ids, mh_list, sh_list = by_stratum[stratum]
            if not doc_ids:
                clusters_by_stratum[stratum] = 0
                continue
            mh = np.stack(mh_list, axis=0)
            sh = np.stack(sh_list, axis=0)
            c_ids, ranks, n_clusters = _bucket_and_chain_stratum(
                doc_ids,
                mh,
                sh,
                lsh_bands=lsh_bands,
                max_bucket_size=max_bucket_size,
            )
            clusters_by_stratum[stratum] = int(n_clusters)
            for i, doc_id in enumerate(doc_ids):
                all_rows.append(
                    (
                        doc_id,
                        int(c_ids[i]),
                        int(ranks[i]),
                        int(sh[i, 0]),
                        int(sh[i, 1]),
                    )
                )
            indexed_total += len(doc_ids)
            progress.update(completed_work=len(clusters_by_stratum), emit=False)

    if indexed_total > max_documents:
        raise ValueError("semantic_knn index exceeds its verified document scope")

    # Sort canonically by ASCII document_id for O(log N) memmap searchsorted lookup.
    all_rows.sort(key=lambda row: row[0])
    path = directory / _FILE
    previous = None
    with path.open("xb") as output:
        writer = HashingWriter(output)
        for doc_id, cluster_id, chain_rank, sh_lo, sh_hi in all_rows:
            if doc_id == previous:
                raise ValueError("duplicate document in train semantic_knn index")
            previous = doc_id
            writer.write(_ENTRY.pack(doc_id, cluster_id, chain_rank, sh_lo, sh_hi))
        proof = writer.seal(path)

    return {
        "index_sha256": proof.sha256,
        "indexed_documents": indexed_total,
        "clusters_by_stratum": clusters_by_stratum,
        "files": [
            {"path": str(path), "sha256": proof.sha256, "bytes": proof.size_bytes}
        ],
    }


class SemanticKnnIndex:
    """Read-only memmapped lookup of ``(cluster_id, chain_rank, simhash)`` per document."""

    def __init__(
        self,
        result: dict,
        request_id: str,
        *,
        lsh_bands: int,
        max_bucket_size: int,
    ) -> None:
        path = Path(result["files"][0]["path"])
        self.path = path
        self.generation = checkpoint_stamp(path)
        self.lsh_bands = lsh_bands
        self.max_bucket_size = max_bucket_size
        if self.generation[2] != result["indexed_documents"] * _ENTRY.size:
            raise ValueError("semantic_knn index size disagrees with its receipt")
        self.rows = (
            np.memmap(path, dtype=_DTYPE, mode="r")
            if self.generation[2]
            else np.empty(0, dtype=_DTYPE)
        )
        self.ids = self.rows["id"]
        self.receipt = {
            "id": request_id,
            "num_perms": _NUM_PERMS,
            "simhash_bits": _SIMHASH_BITS,
            "lsh_bands": lsh_bands,
            "max_bucket_size": max_bucket_size,
            "eligible_rights": sorted(ELIGIBLE),
            "unicode_version": unicodedata.unidata_version,
            **{key: value for key, value in result.items() if key != "files"},
        }

    def _locate(self, document_id: str) -> int:
        key = document_id.encode("ascii")
        i = int(self.ids.searchsorted(key))
        if i == len(self.ids) or self.ids[i] != key:
            raise ValueError(
                "scheduled document is missing from the train semantic_knn index"
            )
        return i

    def lookup(self, document_id: str) -> tuple[int, int, int, int]:
        """Return ``(cluster_id, chain_rank, simhash_lo, simhash_hi)``."""
        row = self.rows[self._locate(document_id)]
        return (
            int(row["cluster_id"]),
            int(row["chain_rank"]),
            int(row["simhash_lo"]),
            int(row["simhash_hi"]),
        )

    def group(self, document_id: str) -> int:
        return int(self.rows["cluster_id"][self._locate(document_id)])

    def chain_rank(self, document_id: str) -> int:
        return int(self.rows["chain_rank"][self._locate(document_id)])

    def require_unchanged(self) -> None:
        if checkpoint_stamp(self.path) != self.generation:
            raise ValueError("semantic_knn index changed during sequence ordering")


@contextmanager
def open_semantic_knn_index(spec, base, *, audit_directory: Path | None = None):
    """Open a scoped cached semantic_knn index, or rebuild independently during audit."""
    with ExitStack() as stack:
        releases = [
            stack.enter_context(open_release(path))
            for path in (
                spec.release_path,
                *(a.release_path for a in spec.additional_releases),
            )
        ]
        paths = [
            path
            for release in releases
            for path in release.member_paths("documents.jsonl")
        ]
        max_documents = sum(
            json.loads(release.member("report.json").read_bytes())["split_counts"][
                "train"
            ]
            for release in releases
        )
        lsh_bands = spec.sequence_order.lsh_bands or _DEFAULT_LSH_BANDS
        max_bucket_size = (
            spec.sequence_order.max_bucket_size or _DEFAULT_MAX_BUCKET_SIZE
        )
        request = {
            "producer": implementation_digests("semantic_knn.py"),
            "releases": [
                [
                    release.manifest["release_id"],
                    release.manifest["files"]["documents.jsonl"]["sha256"],
                ]
                for release in releases
            ],
            "family_inventory_sha256": base["family_inventory_sha256"],
            "source_strata": spec.source_strata,
            "num_perms": _NUM_PERMS,
            "simhash_bits": _SIMHASH_BITS,
            "lsh_bands": lsh_bands,
            "max_bucket_size": max_bucket_size,
            "eligible_rights": sorted(ELIGIBLE),
            "unicode_version": unicodedata.unidata_version,
        }
        identity = canonical_digest(request)
        work_root = resolve_work_dir()
        stage_root = work_root / "cache" / "semantic-knn"

        def build(directory: Path) -> dict:
            result = build_semantic_knn_index(
                directory,
                releases,
                spec.source_strata,
                lsh_bands=lsh_bands,
                max_bucket_size=max_bucket_size,
                max_documents=max_documents,
            )
            for release in releases:
                release.require_unchanged()
            return result

        with mixture_writer(stage_root / identity):
            if audit_directory is None:
                stages = SplitStages(
                    stage_root,
                    {**request, "inputs": capture(paths)},
                    work_root=work_root,
                    producer_scoped=True,
                )
                result = stages.phase("train-semantic-knn", build)
                echo = current_settings().echo
                if echo is not None:
                    state = "reused" if stages.reused else "built"
                    print(f"Semantic KNN index {identity[:16]} {state}", file=echo)
            else:
                result = build(audit_directory)
            index = SemanticKnnIndex(
                result,
                identity,
                lsh_bands=lsh_bands,
                max_bucket_size=max_bucket_size,
            )
        yield index
        index.require_unchanged()
