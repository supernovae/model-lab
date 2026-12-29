"""Sparse device and tiered-NVMe Engram engines for 40B+ parameter tables.

This module implements:
1. ``SparseDeviceEngramTable``: device-resident ``bf16`` Engram tables with
   zero dense gradients and zero AdamW/Muon moments, updated in-place via
   ``torch.unique`` coalesced sparse row-wise Adagrad (1 FP32 scalar per row,
   deterministic stochastic rounding to ``bf16``).
2. ``AlignedDirectFile``: Linux ``O_DIRECT`` 4KB-aligned block I/O (via
   ``libc`` ``posix_memalign`` / ``pread`` / ``pwrite``) with automatic
   ``posix_fadvise(POSIX_FADV_DONTNEED)`` / ``madvise(MADV_RANDOM |
   MADV_DONTNEED)`` eviction so Linux page cache never grows unboundedly under
   strict ``MemoryMax=84G`` cgroups.
3. ``TieredNVMeEngramStore``: unified multi-port/multi-stream NVMe backing
   store supporting ``bf16`` and ``fp8_e4m3_rowscale`` row quantization, a
   1-bit-per-row ``initialized_bitmap`` (62.5 MiB for 40B params) for instant
   lazy initialization, a strictly bounded Zipfian Hot Cache (pre-populated
   from ``klab data engram-sizing`` ``sizing.json``), async batched NVMe
   writeback, and streaming incremental NVMe checkpointing without copying
   multi-dozen-GiB tables into host RAM.
4. ``EngramLookaheadPrefetcher``: background CPU worker computing XOR-prime
   addresses and gathering compact unique ``[U, memory_dim]`` vectors for
   microbatch ``m + 1`` while devices execute microbatch ``m``.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import json
import mmap
import os
import threading
import weakref
from collections.abc import Iterable, Iterator, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, suppress
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import chain, pairwise
from pathlib import Path
from typing import Any, Literal, Self

import numpy as np
import torch
import torch.distributed as dist
from torch import Tensor, nn
from torch.nn import functional as F

from klab.address_hash import (
    engram_address_finish,
    engram_address_step,
)
from klab.canonical import canonical_digest, canonical_json
from klab.model.ultramem_v2 import (
    _deterministic_init_rows,
    stochastic_round_bf16_indexed,
)

BLOCK_SIZE = 4096
_POSIX_FADV_DONTNEED = 4
_MADV_RANDOM = 1

_DEVICE_TABLE_REGISTRY: dict[int, weakref.ReferenceType[SparseDeviceEngramTable]] = {}
_NEXT_DEVICE_HANDLE = 1

_ENGRAM_RUNTIME_MODE: ContextVar[dict[str, Any] | None] = ContextVar(
    "klab_engram_runtime_mode", default=None
)
_PREFETCHED_PORT_BUNDLES: ContextVar[dict[str, PortPrefetchBundle] | None] = ContextVar(
    "klab_engram_prefetched_bundles", default=None
)


@contextmanager
def engram_runtime_context(
    *,
    sparse_row_adagrad: bool = False,
    lr_multiplier: float = 5.0,
    weight_decay: float = 0.0,
    adagrad_eps: float = 1e-8,
    adagrad_init: float = 1e-6,
    tiered_store: TieredNVMeEngramStore | None = None,
    tiered_worker_only: bool = False,
) -> Iterator[None]:
    """Configure how ``TokenNgramMemory`` builds its tables during model init."""
    token = _ENGRAM_RUNTIME_MODE.set(
        {
            "sparse_row_adagrad": sparse_row_adagrad,
            "lr_multiplier": lr_multiplier,
            "weight_decay": weight_decay,
            "adagrad_eps": adagrad_eps,
            "adagrad_init": adagrad_init,
            "tiered_store": tiered_store,
            "tiered_worker_only": tiered_worker_only,
        }
    )
    try:
        yield
    finally:
        _ENGRAM_RUNTIME_MODE.reset(token)


def current_engram_runtime() -> dict[str, Any] | None:
    return _ENGRAM_RUNTIME_MODE.get()


@contextmanager
def engram_prefetch_context(
    bundles: dict[str, PortPrefetchBundle] | None,
) -> Iterator[None]:
    """Bind prefetched compact unique Engram bundles for the current microbatch."""
    token = _PREFETCHED_PORT_BUNDLES.set(bundles)
    try:
        yield
    finally:
        _PREFETCHED_PORT_BUNDLES.reset(token)


def current_engram_prefetch(port_key: str) -> PortPrefetchBundle | None:
    bundles = _PREFETCHED_PORT_BUNDLES.get()
    if bundles is None:
        return None
    return bundles.get(port_key)


def engram_row_bytes(memory_dim: int, storage_dtype: str) -> int:
    """Serialized byte width of one Engram row on NVMe."""
    if storage_dtype == "bf16":
        return memory_dim * 2
    if storage_dtype == "fp8_e4m3_rowscale":
        return memory_dim + 2
    raise ValueError(f"unsupported Engram storage dtype: {storage_dtype!r}")


def encode_engram_rows(
    rows_fp32: Tensor,
    storage_dtype: str,
    *,
    global_ids: Tensor,
    seed: int,
    step: int,
    stream_id: int,
) -> Tensor:
    """Quantize FP32 ``[U, D]`` rows into packed ``uint8 [U, row_bytes]``."""
    if rows_fp32.numel() == 0:
        return torch.empty(
            (0, engram_row_bytes(rows_fp32.shape[-1], storage_dtype)),
            dtype=torch.uint8,
            device=rows_fp32.device,
        )
    if storage_dtype == "bf16":
        rounded = stochastic_round_bf16_indexed(
            rows_fp32, global_ids, seed, step, stream_id
        )
        return rounded.contiguous().view(torch.uint8).reshape(rows_fp32.shape[0], -1)
    if storage_dtype == "fp8_e4m3_rowscale":
        abs_max = rows_fp32.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
        scale_bf16 = (abs_max / 448.0).to(torch.bfloat16)
        scale_f = scale_bf16.float().clamp_min(1e-12)
        q_fp8 = (rows_fp32 / scale_f).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        return torch.cat(
            [
                q_fp8.contiguous().view(torch.uint8),
                scale_bf16.contiguous().view(torch.uint8),
            ],
            dim=-1,
        )
    raise ValueError(f"unsupported Engram storage dtype: {storage_dtype!r}")


def decode_engram_rows(raw_u8: Tensor, memory_dim: int, storage_dtype: str) -> Tensor:
    """Decode packed ``uint8 [U, row_bytes]`` back into ``bfloat16 [U, D]``."""
    if raw_u8.shape[0] == 0:
        return torch.empty((0, memory_dim), dtype=torch.bfloat16, device=raw_u8.device)
    if storage_dtype == "bf16":
        return raw_u8.contiguous().view(torch.bfloat16).reshape(-1, memory_dim)
    if storage_dtype == "fp8_e4m3_rowscale":
        q_fp8 = raw_u8[:, :memory_dim].contiguous().view(torch.float8_e4m3fn)
        scale_bf16 = raw_u8[:, memory_dim:].contiguous().view(torch.bfloat16)
        return (q_fp8.float() * scale_bf16.float()).to(torch.bfloat16)
    raise ValueError(f"unsupported Engram storage dtype: {storage_dtype!r}")


def _load_libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.posix_memalign.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.c_size_t,
    ]
    libc.posix_memalign.restype = ctypes.c_int
    libc.free.argtypes = [ctypes.c_void_p]
    libc.free.restype = None
    libc.pread.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_longlong,
    ]
    libc.pread.restype = ctypes.c_ssize_t
    libc.pwrite.argtypes = [
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_longlong,
    ]
    libc.pwrite.restype = ctypes.c_ssize_t
    if hasattr(libc, "posix_fadvise"):
        libc.posix_fadvise.argtypes = [
            ctypes.c_int,
            ctypes.c_longlong,
            ctypes.c_longlong,
            ctypes.c_int,
        ]
        libc.posix_fadvise.restype = ctypes.c_int
    if hasattr(libc, "madvise"):
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
    return libc


_LIBC = _load_libc()


class _AlignedBuffer:
    """4KB-aligned native buffer allocated via ``posix_memalign`` for O_DIRECT."""

    def __init__(self, size: int, alignment: int = BLOCK_SIZE) -> None:
        aligned_size = ((size + alignment - 1) // alignment) * alignment
        ptr = ctypes.c_void_p()
        rc = _LIBC.posix_memalign(ctypes.byref(ptr), alignment, aligned_size)
        if rc != 0 or not ptr.value:
            raise OSError(rc, f"posix_memalign({alignment}, {aligned_size}) failed")
        self.ptr = ptr
        self.size = aligned_size
        self.view = (ctypes.c_ubyte * aligned_size).from_address(ptr.value)

    def close(self) -> None:
        if self.ptr.value:
            _LIBC.free(self.ptr)
            self.ptr = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()


class AlignedDirectFile:
    """Block-aligned NVMe file avoiding Linux page-cache bloat.

    Opens with ``O_DIRECT`` when ``io_mode == "o_direct"`` and the underlying
    filesystem supports it; when ``io_mode == "madvise"`` or when the backing
    filesystem rejects ``O_DIRECT`` with ``EINVAL`` (for example ``tmpfs``),
    evicts every touched byte range immediately via ``posix_fadvise(...,
    POSIX_FADV_DONTNEED)``.
    """

    def __init__(
        self,
        path: Path,
        size_bytes: int,
        *,
        io_mode: Literal["o_direct", "madvise"] = "o_direct",
        io_workers: int = 4,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.aligned_size = (
            (max(BLOCK_SIZE, size_bytes) + BLOCK_SIZE - 1) // BLOCK_SIZE
        ) * BLOCK_SIZE
        self.requested_io_mode = io_mode
        self.direct_io_active = False
        flags = os.O_RDWR | os.O_CREAT
        o_direct = getattr(os, "O_DIRECT", 0)
        fd: int | None = None
        if io_mode == "o_direct" and o_direct:
            try:
                fd = os.open(str(self.path), flags | o_direct, 0o600)
                self.direct_io_active = True
            except OSError as error:
                if error.errno != errno.EINVAL:
                    raise
        if fd is None:
            fd = os.open(str(self.path), flags, 0o600)
            self.direct_io_active = False
        self.fd = fd
        current_size = os.fstat(self.fd).st_size
        if current_size < self.aligned_size:
            os.ftruncate(self.fd, self.aligned_size)
        self._mmap_view: mmap.mmap | None = None
        if io_mode == "madvise" and not self.direct_io_active:
            try:
                mm = mmap.mmap(self.fd, self.aligned_size, access=mmap.ACCESS_READ)
                if hasattr(mm, "madvise") and hasattr(mmap, "MADV_RANDOM"):
                    mm.madvise(mmap.MADV_RANDOM)
                elif hasattr(_LIBC, "madvise"):
                    addr = ctypes.addressof(ctypes.c_char.from_buffer(mm))
                    _LIBC.madvise(
                        ctypes.c_void_p(addr), self.aligned_size, _MADV_RANDOM
                    )
                self._mmap_view = mm
            except OSError:
                self._mmap_view = None
        self._lock = threading.Lock()
        self._pool = ThreadPoolExecutor(
            max_workers=max(1, io_workers), thread_name_prefix="engram-nvme-io"
        )
        self._closed = False
        self.read_calls = 0
        self.write_calls = 0
        self.read_bytes = 0
        self.write_bytes = 0

    def _evict_page_cache(self, offset: int, length: int) -> None:
        if self._mmap_view is not None and hasattr(self._mmap_view, "madvise"):
            madv_dontneed = getattr(mmap, "MADV_DONTNEED", 4)
            page = max(1, int(getattr(mmap, "PAGESIZE", BLOCK_SIZE)))
            start = (offset // page) * page
            end = min(
                self.aligned_size,
                ((offset + length + page - 1) // page) * page,
            )
            if end > start:
                with suppress(OSError, ValueError):
                    self._mmap_view.madvise(madv_dontneed, start, end - start)
            return
        if not self.direct_io_active and hasattr(_LIBC, "posix_fadvise"):
            _LIBC.posix_fadvise(self.fd, offset, length, _POSIX_FADV_DONTNEED)

    def _pread_aligned(self, offset: int, length: int) -> bytes:
        assert offset % BLOCK_SIZE == 0 and length % BLOCK_SIZE == 0
        if self._mmap_view is not None:
            data = bytes(memoryview(self._mmap_view)[offset : offset + length])
            self._evict_page_cache(offset, length)
            return data
        buf = _AlignedBuffer(length)
        try:
            done = 0
            while done < length:
                n = _LIBC.pread(
                    self.fd,
                    ctypes.c_void_p(buf.ptr.value + done),
                    length - done,
                    offset + done,
                )
                if n < 0:
                    err = ctypes.get_errno()
                    if err == errno.EINTR:
                        continue
                    raise OSError(err, os.strerror(err))
                if n == 0:
                    break
                done += n
            self._evict_page_cache(offset, length)
            return bytes(memoryview(buf.view)[:length])
        finally:
            buf.close()

    def _pwrite_aligned(self, offset: int, data: bytes) -> None:
        length = len(data)
        assert offset % BLOCK_SIZE == 0 and length % BLOCK_SIZE == 0
        buf = _AlignedBuffer(length)
        try:
            ctypes.memmove(buf.ptr, data, length)
            done = 0
            while done < length:
                n = _LIBC.pwrite(
                    self.fd,
                    ctypes.c_void_p(buf.ptr.value + done),
                    length - done,
                    offset + done,
                )
                if n < 0:
                    err = ctypes.get_errno()
                    if err == errno.EINTR:
                        continue
                    raise OSError(err, os.strerror(err))
                done += n
            self._evict_page_cache(offset, length)
        finally:
            buf.close()

    @staticmethod
    def _coalesce_runs(
        sorted_offsets: np.ndarray, row_size: int, max_run_bytes: int = 256 * 1024
    ) -> list[tuple[int, int, int, int]]:
        """Group sorted byte offsets into 4KB-aligned runs ``(blk_start, blk_len, i0, i1)``."""
        n = len(sorted_offsets)
        if n == 0:
            return []
        runs: list[tuple[int, int, int, int]] = []
        i = 0
        while i < n:
            start_off = int(sorted_offsets[i])
            blk_start = (start_off // BLOCK_SIZE) * BLOCK_SIZE
            end_off = start_off + row_size
            blk_end = ((end_off + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
            j = i + 1
            while j < n:
                nxt = int(sorted_offsets[j])
                nxt_end = ((nxt + row_size + BLOCK_SIZE - 1) // BLOCK_SIZE) * BLOCK_SIZE
                if nxt_end - blk_start <= max_run_bytes and nxt <= blk_end + BLOCK_SIZE:
                    blk_end = max(blk_end, nxt_end)
                    j += 1
                else:
                    break
            runs.append((blk_start, blk_end - blk_start, i, j))
            i = j
        return runs

    def read_rows(self, byte_offsets: np.ndarray, row_size: int) -> np.ndarray:
        """Read ``len(byte_offsets)`` rows of width ``row_size`` into ``uint8 [N, row_size]``."""
        count = len(byte_offsets)
        out = np.empty((count, row_size), dtype=np.uint8)
        if count == 0:
            return out
        order = np.argsort(byte_offsets, kind="mergesort")
        sorted_offsets = byte_offsets[order]
        runs = self._coalesce_runs(sorted_offsets, row_size)

        def _do_run(run: tuple[int, int, int, int]) -> int:
            blk_start, blk_len, i0, i1 = run
            raw = self._pread_aligned(blk_start, blk_len)
            arr = np.frombuffer(raw, dtype=np.uint8)
            for idx in range(i0, i1):
                rel = int(sorted_offsets[idx]) - blk_start
                out[order[idx]] = arr[rel : rel + row_size]
            return blk_len

        if len(runs) == 1:
            total_bytes = _do_run(runs[0])
        else:
            futures = [self._pool.submit(_do_run, run) for run in runs]
            total_bytes = sum(f.result() for f in futures)
        with self._lock:
            self.read_calls += len(runs)
            self.read_bytes += total_bytes
        return out

    def write_rows(self, byte_offsets: np.ndarray, rows_u8: np.ndarray) -> None:
        """Write ``uint8 [N, row_size]`` rows to ``byte_offsets`` via aligned block RMW."""
        count = len(byte_offsets)
        if count == 0:
            return
        row_size = rows_u8.shape[1]
        order = np.argsort(byte_offsets, kind="mergesort")
        sorted_offsets = byte_offsets[order]
        runs = self._coalesce_runs(sorted_offsets, row_size)

        def _do_run(run: tuple[int, int, int, int]) -> int:
            blk_start, blk_len, i0, i1 = run
            existing = bytearray(self._pread_aligned(blk_start, blk_len))
            for idx in range(i0, i1):
                rel = int(sorted_offsets[idx]) - blk_start
                existing[rel : rel + row_size] = rows_u8[order[idx]].tobytes()
            self._pwrite_aligned(blk_start, bytes(existing))
            return blk_len

        # Serialize overlapping-block writes by running disjoint runs in parallel.
        if len(runs) == 1:
            total_bytes = _do_run(runs[0])
        else:
            # Ensure consecutive runs do not share a 4KB block before dispatching concurrently.
            merged: list[tuple[int, int, int, int]] = []
            for blk_start, blk_len, i0, i1 in runs:
                if merged and blk_start < merged[-1][0] + merged[-1][1]:
                    p_start, p_len, p_i0, _ = merged[-1]
                    new_end = max(p_start + p_len, blk_start + blk_len)
                    merged[-1] = (p_start, new_end - p_start, p_i0, i1)
                else:
                    merged.append((blk_start, blk_len, i0, i1))
            futures = [self._pool.submit(_do_run, run) for run in merged]
            total_bytes = sum(f.result() for f in futures)
            runs = merged
        with self._lock:
            self.write_calls += len(runs)
            self.write_bytes += total_bytes

    def fsync(self) -> None:
        if not self._closed:
            os.fsync(self.fd)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._pool.shutdown(wait=True)
            if self._mmap_view is not None:
                self._mmap_view.close()
                self._mmap_view = None
            os.close(self.fd)


# ---------------------------------------------------------------------------
# Device-resident sparse row-wise Adagrad Engram table
# ---------------------------------------------------------------------------


def _register_device_table(table: SparseDeviceEngramTable) -> int:
    global _NEXT_DEVICE_HANDLE
    handle = _NEXT_DEVICE_HANDLE
    _NEXT_DEVICE_HANDLE += 1
    _DEVICE_TABLE_REGISTRY[handle] = weakref.ref(
        table, lambda _ref, key=handle: _DEVICE_TABLE_REGISTRY.pop(key, None)
    )
    return handle


@torch.library.custom_op("klab_engram::device_lookup_backward", mutates_args=())
def _device_engram_backward_op(
    addresses: Tensor, grad_out: Tensor, table_id: int
) -> None:
    ref = _DEVICE_TABLE_REGISTRY.get(table_id)
    table = ref() if ref is not None else None
    if table is None:
        raise RuntimeError("SparseDeviceEngramTable handle expired before backward")
    table.record_sparse_grad(addresses, grad_out)


@_device_engram_backward_op.register_fake
def _device_engram_backward_fake(
    addresses: Tensor, grad_out: Tensor, table_id: int
) -> None:
    del addresses, grad_out, table_id


@torch.library.custom_op("klab_engram::device_lookup", mutates_args=())
def _device_engram_lookup_op(
    addresses: Tensor, weight: Tensor, table_id: int
) -> Tensor:
    del table_id
    return F.embedding(addresses, weight)


@_device_engram_lookup_op.register_fake
def _device_engram_lookup_fake(
    addresses: Tensor, weight: Tensor, table_id: int
) -> Tensor:
    del table_id
    return weight.new_empty((*addresses.shape, weight.shape[-1]))


def _setup_device_lookup(ctx: Any, inputs: tuple[Any, ...], output: Tensor) -> None:
    del output
    addresses, _weight, table_id = inputs
    ctx.save_for_backward(addresses)
    ctx.table_id = table_id


def _device_lookup_autograd(ctx: Any, grad_out: Tensor) -> tuple[None, None, None]:
    (addresses,) = ctx.saved_tensors
    _device_engram_backward_op(addresses, grad_out, ctx.table_id)
    return None, None, None


_device_engram_lookup_op.register_autograd(
    _device_lookup_autograd, setup_context=_setup_device_lookup
)


class SparseDeviceEngramTable(nn.Module):
    """Device-resident BF16 Engram table trained with sparse row-wise Adagrad.

    Exposes ``self.weight`` with canonical shape ``[num_embeddings,
    embedding_dim]``, ``dtype=torch.bfloat16``, ``requires_grad=False``, and
    ``_klab_sparse_row_adagrad=True`` so dense optimizers, gradient buffers,
    and FSDP2 skip it completely (0 dense gradient bytes, 0 AdamW/Muon moment
    bytes). Only touched ``torch.unique`` rows update per step using a 1D FP32
    ``row_sum_sq`` accumulator and deterministic stochastic rounding to BF16.
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        lr_multiplier: float = 5.0,
        weight_decay: float = 0.0,
        adagrad_eps: float = 1e-8,
        adagrad_init: float = 1e-6,
    ) -> None:
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim
        self.lr_multiplier = lr_multiplier
        self.weight_decay = weight_decay
        self.adagrad_eps = adagrad_eps
        self.adagrad_init = adagrad_init
        self.sparse_trainable = float(lr_multiplier) > 0.0
        self.step_count = 0

        self.weight = nn.Parameter(
            torch.empty(num_embeddings, embedding_dim, dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.weight._klab_sparse_row_adagrad = True  # type: ignore[attr-defined]
        self.weight._klab_skip_default_init = True  # type: ignore[attr-defined]
        self.register_buffer(
            "row_sum_sq",
            torch.full((num_embeddings,), adagrad_init, dtype=torch.float32),
            persistent=False,
        )
        self._pending_grads: list[tuple[Tensor, Tensor]] = []
        self._table_id = _register_device_table(self)
        self._klab_init()

    @torch.no_grad()
    def _klab_init(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.row_sum_sq.fill_(self.adagrad_init)
        self.step_count = 0
        self._pending_grads.clear()

    def forward(self, addresses: Tensor) -> Tensor:
        out = _device_engram_lookup_op(addresses, self.weight, self._table_id)
        if torch.is_grad_enabled() and self.sparse_trainable and not out.requires_grad:
            # Schedule the bridge backward through the gathered activation.
            # The table itself stays outside dense autograd and optimizer state.
            return _DeviceSparseGradBridge.apply(
                out.detach().requires_grad_(True), addresses, self
            )
        return out

    def zero_sparse_grad(self) -> None:
        self._pending_grads.clear()

    @torch.no_grad()
    def record_sparse_grad(self, addresses: Tensor, grad_out: Tensor) -> None:
        if not self.sparse_trainable or addresses.numel() == 0:
            return
        flat_ids = addresses.detach().reshape(-1).to(torch.int64)
        flat_g = grad_out.detach().float().reshape(-1, self.embedding_dim)
        unique_ids, inverse = torch.unique(flat_ids, return_inverse=True)
        grad_rows = torch.zeros(
            (unique_ids.numel(), self.embedding_dim),
            dtype=torch.float32,
            device=flat_ids.device,
        )
        grad_rows.index_add_(0, inverse, flat_g)
        nonfinite = ~torch.isfinite(grad_rows).all(dim=-1)
        nonzero = grad_rows.abs().sum(dim=-1) > 0
        keep = nonfinite | nonzero
        if bool(keep.any()):
            self._pending_grads.append((unique_ids[keep], grad_rows[keep]))

    @torch.no_grad()
    def _coalesce_pending(self) -> tuple[Tensor, Tensor] | None:
        if not self._pending_grads:
            return None
        if len(self._pending_grads) == 1:
            return self._pending_grads[0]
        all_ids = torch.cat([ids for ids, _ in self._pending_grads], dim=0)
        all_grads = torch.cat([g for _, g in self._pending_grads], dim=0)
        unique_ids, inverse = torch.unique(all_ids, return_inverse=True)
        coalesced = torch.zeros(
            (unique_ids.numel(), self.embedding_dim),
            dtype=torch.float32,
            device=all_ids.device,
        )
        coalesced.index_add_(0, inverse, all_grads)
        return unique_ids, coalesced

    @torch.no_grad()
    def has_nonfinite_sparse_grad(self) -> bool:
        for _, grad_rows in self._pending_grads:
            if not bool(torch.isfinite(grad_rows).all()):
                return True
        return False

    @torch.no_grad()
    def _sync_distributed_grads(
        self, coalesced: tuple[Tensor, Tensor] | None
    ) -> tuple[Tensor, Tensor] | None:
        if not (
            dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        ):
            return coalesced
        device = self.weight.device
        local_n = 0 if coalesced is None else int(coalesced[0].numel())
        n_tensor = torch.tensor(local_n, dtype=torch.int64, device=device)
        world = dist.get_world_size()
        all_n = torch.empty(world, dtype=torch.int64, device=device)
        dist.all_gather_into_tensor(all_n, n_tensor.view(1))
        counts = all_n.cpu().tolist()
        max_n = max(counts)
        if max_n == 0:
            return None
        pad_ids = torch.full((max_n,), -1, dtype=torch.int64, device=device)
        pad_grads = torch.zeros(
            (max_n, self.embedding_dim), dtype=torch.float32, device=device
        )
        if coalesced is not None and local_n > 0:
            pad_ids[:local_n].copy_(coalesced[0])
            pad_grads[:local_n].copy_(coalesced[1])
        recv_ids = torch.empty(world * max_n, dtype=torch.int64, device=device)
        recv_grads = torch.empty(
            world * max_n * self.embedding_dim, dtype=torch.float32, device=device
        )
        dist.all_gather_into_tensor(recv_ids, pad_ids)
        dist.all_gather_into_tensor(recv_grads, pad_grads.reshape(-1))
        recv_grads_2d = recv_grads.view(world * max_n, self.embedding_dim)
        valid = recv_ids >= 0
        if not bool(valid.any()):
            return None
        unique_ids, inverse = torch.unique(recv_ids[valid], return_inverse=True)
        merged = torch.zeros(
            (unique_ids.numel(), self.embedding_dim),
            dtype=torch.float32,
            device=device,
        )
        merged.index_add_(0, inverse, recv_grads_2d[valid])
        return unique_ids, merged

    @torch.no_grad()
    def step_sparse_adagrad(
        self,
        lr: float,
        update_index: int,
        seed: int,
        stream_id: int,
        *,
        distributed: bool = False,
    ) -> bool:
        if not self.sparse_trainable or float(lr) * self.lr_multiplier == 0.0:
            self._pending_grads.clear()
            return False
        self.step_count += 1
        pending = self._coalesce_pending()
        coalesced = self._sync_distributed_grads(pending) if distributed else pending
        self._pending_grads.clear()
        if coalesced is None:
            return False
        active_ids, grad_rows = coalesced
        nonzero = grad_rows.abs().sum(dim=-1) > 0
        if not bool(nonzero.any()):
            return False
        active_ids = active_ids[nonzero]
        grad_rows = grad_rows[nonzero]
        row_mean_sq = grad_rows.pow(2).mean(dim=-1)
        self.row_sum_sq.index_add_(0, active_ids, row_mean_sq)
        denom = self.row_sum_sq[active_ids].sqrt().add_(self.adagrad_eps).unsqueeze(-1)
        effective_lr = float(lr) * self.lr_multiplier
        updated_fp32 = self.weight.data[active_ids].float()
        if self.weight_decay:
            updated_fp32.mul_(1.0 - effective_lr * self.weight_decay)
        updated_fp32.addcdiv_(grad_rows, denom, value=-effective_lr)
        self.weight.data[active_ids] = stochastic_round_bf16_indexed(
            updated_fp32, active_ids, seed, update_index, stream_id
        )
        return True

    def export_sparse_state(self) -> dict[str, Any]:
        return {
            "step": int(self.step_count),
            "row_sum_sq": self.row_sum_sq.detach().to("cpu", copy=True).contiguous(),
        }

    @torch.no_grad()
    def load_sparse_state(self, state: Mapping[str, Any]) -> None:
        step = state.get("step")
        if type(step) is not int or step < 0:
            raise ValueError("invalid Engram sparse Adagrad step count")
        row_sum_sq = state.get("row_sum_sq")
        if (
            not isinstance(row_sum_sq, Tensor)
            or row_sum_sq.dtype != torch.float32
            or tuple(row_sum_sq.shape) != (self.num_embeddings,)
            or not bool(torch.isfinite(row_sum_sq).all())
            or bool((row_sum_sq < 0).any())
        ):
            raise ValueError("invalid Engram sparse Adagrad row_sum_sq tensor")
        self.row_sum_sq.copy_(row_sum_sq.to(device=self.row_sum_sq.device))
        self.step_count = step
        self._pending_grads.clear()


class _DeviceSparseGradBridge(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        gathered: Tensor,
        addresses: Tensor,
        table: SparseDeviceEngramTable,
    ) -> Tensor:
        ctx.save_for_backward(addresses)
        ctx.table = table
        return gathered.clone()

    @staticmethod
    def backward(ctx: Any, grad_out: Tensor) -> tuple[None, None, None]:
        (addresses,) = ctx.saved_tensors
        ctx.table.record_sparse_grad(addresses, grad_out)
        return None, None, None


# ---------------------------------------------------------------------------
# Tiered NVMe + Zipfian Hot Cache Engram Store & Lookahead Prefetcher
# ---------------------------------------------------------------------------


@dataclass
class PortPrefetchBundle:
    """Compact deduplicated Engram vectors and inverse indices for one port."""

    port_key: str
    # Per-stream global row IDs (in unified NVMe store index space)
    unique_global_ids: Tensor  # int64 [U] on CPU
    inverse_maps: Tensor  # int64 [num_streams, B, T] (CPU -> async H2D)
    unique_vectors: Tensor  # bf16 [U, memory_dim] (pinned CPU -> async H2D)
    addresses: tuple[Tensor, ...]  # per-stream local addresses [B, T] for diagnostics
    ready_event: Any | None = None


class _TieredLookupAutograd(torch.autograd.Function):
    """Reconstruct [B, T, S * D] on device and route compact [U, D] grads to host."""

    @staticmethod
    def forward(
        ctx: Any,
        unique_vectors: Tensor,
        inverse_maps: Tensor,
        unique_global_ids_cpu: Tensor,
        grad_sink: Any,
    ) -> Tensor:
        ctx.save_for_backward(inverse_maps)
        ctx.num_unique = unique_vectors.shape[0]
        ctx.memory_dim = unique_vectors.shape[1]
        ctx.unique_global_ids_cpu = unique_global_ids_cpu
        ctx.grad_sink = grad_sink
        # inverse_maps: [S, B, T] -> gathered: [S, B, T, D] -> [B, T, S * D]
        gathered = F.embedding(inverse_maps, unique_vectors)
        return gathered.permute(1, 2, 0, 3).reshape(
            inverse_maps.shape[1],
            inverse_maps.shape[2],
            inverse_maps.shape[0] * unique_vectors.shape[1],
        )

    @staticmethod
    def backward(ctx: Any, grad_concat: Tensor) -> tuple[None, None, None, None]:
        (inverse_maps,) = ctx.saved_tensors
        num_streams, bsz, seq_len = inverse_maps.shape
        grad_s = (
            grad_concat.detach()
            .float()
            .view(bsz, seq_len, num_streams, ctx.memory_dim)
            .permute(2, 0, 1, 3)
            .reshape(-1, ctx.memory_dim)
        )
        flat_inv = inverse_maps.reshape(-1).to(torch.int64)
        grad_unique = torch.zeros(
            (ctx.num_unique, ctx.memory_dim),
            dtype=torch.float32,
            device=grad_concat.device,
        )
        grad_unique.index_add_(0, flat_inv, grad_s)
        # Async D2H transfer of compact [U, D] gradient back to host!
        grad_cpu = grad_unique.to("cpu", non_blocking=True)
        if ctx.grad_sink is not None:
            ctx.grad_sink(ctx.unique_global_ids_cpu, grad_cpu)
        return None, None, None, None


class TieredNVMeEngramStore:
    """Unified NVMe-backed Engram store with strictly bounded Zipfian Hot Cache.

    All Engram ports and streams map into a single flat row space
    ``[0, total_rows)`` backed by:
    - ``weights.bin``: 4KB-aligned ``O_DIRECT``/``MADV_DONTNEED`` backing file
      storing ``bf16`` or ``fp8_e4m3_rowscale`` rows.
    - ``adagrad.bin``: 4KB-aligned backing file storing 1D FP32 ``row_sum_sq``.
    - ``initialized_bitmap``: 1-bit-per-row bitset (62.5 MiB for 40B params)
      giving instant deterministic lazy initialization without writing 80 GiB
      eagerly at startup.
    - Zipfian Hot Cache: strictly bounded by ``hot_cache_gib`` (shared once by
      Rank 0 across all local XPU processes!), pre-populated from
      ``sizing.json`` top-frequency rows.
    """

    def __init__(
        self,
        nvme_dir: Path,
        stream_table_sizes: Sequence[int],
        memory_dim: int,
        *,
        storage_dtype: Literal["bf16", "fp8_e4m3_rowscale"] = "bf16",
        hot_cache_gib: float = 16.0,
        io_mode: Literal["o_direct", "madvise"] = "o_direct",
        lr_multiplier: float = 5.0,
        weight_decay: float = 0.0,
        adagrad_eps: float = 1e-8,
        adagrad_init: float = 1e-6,
        init_seed: int = 0,
        sizing_path: Path | None = None,
        io_workers: int = 4,
    ) -> None:
        self.nvme_dir = Path(nvme_dir)
        self.nvme_dir.mkdir(parents=True, exist_ok=True)
        self.stream_table_sizes = tuple(int(s) for s in stream_table_sizes)
        self.memory_dim = int(memory_dim)
        self.storage_dtype = storage_dtype
        self.row_bytes = engram_row_bytes(self.memory_dim, storage_dtype)
        self.hot_cache_gib = float(hot_cache_gib)
        self.io_mode = io_mode
        self.lr_multiplier = float(lr_multiplier)
        self.weight_decay = float(weight_decay)
        self.adagrad_eps = float(adagrad_eps)
        self.adagrad_init = float(adagrad_init)
        self.init_seed = int(init_seed)
        self.step_count = 0
        self.sparse_trainable = self.lr_multiplier > 0.0

        self.stream_offsets: list[int] = []
        offset = 0
        for size in self.stream_table_sizes:
            self.stream_offsets.append(offset)
            offset += size
        self.total_rows = offset

        # 1-bit-per-row initialized bitmap (62.5 MiB for 500M rows = 40B params)
        self.bitmap_bytes = (self.total_rows + 7) // 8
        self.initialized_bitmap = np.zeros(self.bitmap_bytes, dtype=np.uint8)

        # Strict memory budget for the Zipfian Hot Cache
        budget_bytes = max(1, int(self.hot_cache_gib * (1024**3)))
        # Per cached row: bf16 weight (memory_dim*2) + fp32 row_sum_sq (4) + index metadata (~32B)
        bytes_per_slot = self.memory_dim * 2 + 4 + 32
        usable_bytes = max(bytes_per_slot, budget_bytes - self.bitmap_bytes)
        self.max_hot_rows = min(self.total_rows, max(1, usable_bytes // bytes_per_slot))

        self.cache_weights = torch.zeros(
            (self.max_hot_rows, self.memory_dim), dtype=torch.bfloat16
        )
        self.cache_row_sum_sq = torch.full(
            (self.max_hot_rows,), self.adagrad_init, dtype=torch.float32
        )
        self.slot_to_global = np.full(self.max_hot_rows, -1, dtype=np.int64)
        self.slot_dirty = np.zeros(self.max_hot_rows, dtype=np.bool_)
        self.slot_pinned = np.zeros(self.max_hot_rows, dtype=np.bool_)
        self.slot_referenced = np.zeros(self.max_hot_rows, dtype=np.bool_)
        self.global_to_slot: dict[int, int] = {}
        self._next_free_slot = 0
        self._evict_cursor = 0
        self._cache_lock = threading.Lock()

        # NVMe direct-I/O backing files
        self.weights_file = AlignedDirectFile(
            self.nvme_dir / "weights.bin",
            self.total_rows * self.row_bytes,
            io_mode=io_mode,
            io_workers=io_workers,
        )
        self.adagrad_file = AlignedDirectFile(
            self.nvme_dir / "adagrad.bin",
            self.total_rows * 4,
            io_mode=io_mode,
            io_workers=io_workers,
        )

        # Async writeback worker (single ordered queue to avoid write races)
        self._writeback_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="engram-nvme-wb"
        )
        self._writeback_lock = threading.Lock()
        self._pending_writebacks: list[Future[None]] = []
        self._pending_grads: list[tuple[Tensor, Tensor]] = []

        # Telemetry
        self.hot_cache_hits = 0
        self.hot_cache_misses = 0
        self.pinned_hot_rows = 0
        self._hot_cache_evictions = 0
        self._hot_cache_dirty_evictions = 0
        self._dirty_cache_writeback_rows = 0
        # Async completion must not acquire either cache or queue lock: a
        # reader may be holding both while awaiting completion.
        self._writeback_counter_lock = threading.Lock()
        self._optimizer_writeback_rows = 0

        if sizing_path is not None:
            self.populate_hot_cache_from_sizing(sizing_path)

    def _is_initialized_mask(self, global_ids: np.ndarray) -> np.ndarray:
        byte_idx = global_ids >> 3
        bit_mask = np.uint8(1) << (global_ids & 7).astype(np.uint8)
        return (self.initialized_bitmap[byte_idx] & bit_mask) != 0

    def _mark_initialized(self, global_ids: np.ndarray) -> None:
        if len(global_ids) == 0:
            return
        byte_idx = global_ids >> 3
        bit_mask = np.uint8(1) << (global_ids & 7).astype(np.uint8)
        np.bitwise_or.at(self.initialized_bitmap, byte_idx, bit_mask)

    def _init_row_values(self, global_ids: np.ndarray) -> Tensor:
        if len(global_ids) == 0:
            return torch.empty((0, self.memory_dim), dtype=torch.bfloat16)
        gid_t = torch.from_numpy(global_ids.astype(np.int64, copy=False))
        return _deterministic_init_rows(
            gid_t, self.memory_dim, torch.device("cpu"), seed=self.init_seed
        )

    def populate_hot_cache_from_sizing(self, sizing_path: Path) -> int:
        """Pin top-frequency Zipfian rows from ``sizing.json`` into the Hot Cache."""
        raw = json.loads(Path(sizing_path).read_text(encoding="utf-8"))
        body = {k: v for k, v in raw.items() if k != "sha256"}
        if raw.get("sha256") != canonical_digest(body):
            raise ValueError("engram sizing file is not sealed or was edited")
        configured = raw.get("setup", {}).get("configured_sizes")
        if configured is not None and tuple(configured) != self.stream_table_sizes:
            raise ValueError(
                "engram sizing configured_sizes differ from tiered NVMe store"
            )
        ranked_global: list[tuple[float, int]] = []
        stream_idx = 0
        for site in raw.get("sites", []):
            for order in site.get("orders", []):
                cfg = order.get("configured")
                if not cfg:
                    continue
                for head in cfg.get("heads", []):
                    if stream_idx >= len(self.stream_offsets):
                        break
                    base = self.stream_offsets[stream_idx]
                    size = self.stream_table_sizes[stream_idx]
                    for entry in head.get("hot_rows", []):
                        if isinstance(entry, dict):
                            row_id = int(entry["row"])
                            weight = float(entry.get("share", 1.0))
                        else:
                            row_id = int(entry)
                            weight = 1.0
                        if 0 <= row_id < size:
                            ranked_global.append((weight, base + row_id))
                    stream_idx += 1
        ranked_global.sort(key=lambda item: item[0], reverse=True)
        # Keep up to 85% of hot cache pinned when total_rows > max_hot_rows
        pin_cap = (
            self.max_hot_rows
            if self.total_rows <= self.max_hot_rows
            else max(1, int(self.max_hot_rows * 0.85))
        )
        pinned = 0
        seen: set[int] = set()
        batch_ids: list[int] = []
        for _, gid in ranked_global:
            if gid in seen:
                continue
            seen.add(gid)
            batch_ids.append(gid)
            if len(batch_ids) >= pin_cap:
                break
        if batch_ids:
            gids_arr = np.asarray(batch_ids, dtype=np.int64)
            weights, sq = self._read_from_nvme_or_init(gids_arr)
            with self._cache_lock:
                pinned_slots: list[int] = []
                for gid in batch_ids:
                    slot = self._allocate_slot_locked(pin=True)
                    self.slot_to_global[slot] = gid
                    self.global_to_slot[gid] = slot
                    pinned_slots.append(slot)
                if pinned_slots:
                    self.slot_dirty[pinned_slots] = False
                    self.slot_pinned[pinned_slots] = True
                    self.slot_referenced[pinned_slots] = True
                    self.cache_weights[pinned_slots] = weights
                    self.cache_row_sum_sq[pinned_slots] = sq
                pinned = len(pinned_slots)
                self.pinned_hot_rows = pinned
        return pinned

    def _wait_writebacks(self) -> None:
        with self._writeback_lock:
            while self._pending_writebacks:
                self._pending_writebacks[0].result()
                self._pending_writebacks.pop(0)

    def _read_from_nvme_or_init(self, global_ids: np.ndarray) -> tuple[Tensor, Tensor]:
        """Load weights [N, D] bf16 and row_sum_sq [N] fp32 for cold rows."""
        n = len(global_ids)
        weights = torch.empty((n, self.memory_dim), dtype=torch.bfloat16)
        row_sq = torch.full((n,), self.adagrad_init, dtype=torch.float32)
        if n == 0:
            return weights, row_sq
        with self._writeback_lock:
            while self._pending_writebacks:
                self._pending_writebacks[0].result()
                self._pending_writebacks.pop(0)
            inited_mask = self._is_initialized_mask(global_ids)
            uninit_idx = np.flatnonzero(~inited_mask)
            init_idx = np.flatnonzero(inited_mask)
            if len(uninit_idx) > 0:
                weights[uninit_idx] = self._init_row_values(global_ids[uninit_idx])
            if len(init_idx) > 0:
                gids = global_ids[init_idx]
                w_offsets = gids * self.row_bytes
                raw_w = self.weights_file.read_rows(w_offsets, self.row_bytes)
                decoded = decode_engram_rows(
                    torch.from_numpy(raw_w), self.memory_dim, self.storage_dtype
                )
                weights[init_idx] = decoded
                a_offsets = gids * 4
                raw_a = self.adagrad_file.read_rows(a_offsets, 4)
                sq_arr = np.frombuffer(raw_a.tobytes(), dtype=np.float32).copy()
                row_sq[init_idx] = torch.from_numpy(sq_arr)
        return weights, row_sq

    def _flush_slots_sync(
        self,
        gids: np.ndarray,
        weights_bf16: Tensor,
        row_sq_fp32: Tensor,
        *,
        seed: int = 0,
        step: int = 0,
    ) -> None:
        if len(gids) == 0:
            return
        gid_t = torch.from_numpy(gids.astype(np.int64, copy=False))
        encoded = encode_engram_rows(
            weights_bf16.float(),
            self.storage_dtype,
            global_ids=gid_t,
            seed=seed,
            step=step,
            stream_id=0,
        ).numpy()
        w_offsets = gids * self.row_bytes
        self.weights_file.write_rows(w_offsets, encoded)
        a_offsets = gids * 4
        sq_bytes = (
            np.ascontiguousarray(row_sq_fp32.numpy(), dtype=np.float32)
            .view(np.uint8)
            .reshape(-1, 4)
        )
        self.adagrad_file.write_rows(a_offsets, sq_bytes)
        self._mark_initialized(gids)
        # Both callers hold the cache lock. Only completed paired row writes
        # count; checkpoint hydration writes directly and is not writeback.
        self._dirty_cache_writeback_rows += len(gids)

    def _allocate_slot_locked(
        self, *, pin: bool = False, pending_admissions: Mapping[int, int] | None = None
    ) -> int:
        if self._next_free_slot < self.max_hot_rows:
            slot = self._next_free_slot
            self._next_free_slot += 1
            return slot
        # Clock (second-chance) eviction over unpinned slots; flush to NVMe if dirty.
        for _ in range(2 * self.max_hot_rows):
            candidate = self._evict_cursor
            self._evict_cursor = (self._evict_cursor + 1) % self.max_hot_rows
            if not pin and self.slot_pinned[candidate]:
                continue
            if not pin and self.slot_referenced[candidate]:
                self.slot_referenced[candidate] = False
                continue
            old_gid = int(self.slot_to_global[candidate])
            if old_gid >= 0:
                dirty = bool(self.slot_dirty[candidate])
                if dirty:
                    self._flush_slots_sync(
                        np.asarray([old_gid], dtype=np.int64),
                        self.cache_weights[candidate : candidate + 1].clone(),
                        self.cache_row_sum_sq[candidate : candidate + 1].clone(),
                        seed=self.init_seed,
                        step=self.step_count,
                    )
                    self.slot_dirty[candidate] = False
                self.global_to_slot.pop(old_gid, None)
                # A streamed miss can temporarily claim a slot without ever
                # being copied into the cache. Only evict prior residents.
                if pending_admissions is None or candidate not in pending_admissions:
                    self._hot_cache_evictions += 1
                    self._hot_cache_dirty_evictions += int(dirty)
            return candidate
        raise RuntimeError("Zipfian Hot Cache has no evictable slots")

    def _admission_indices_locked(self, misses: list[int]) -> Iterable[int]:
        """Skip only complete rotations of provisional, unreferenced owners."""
        n = len(misses)
        slots = self.max_hot_rows - self.pinned_hot_rows
        free = self.max_hot_rows - self._next_free_slot
        prefix = free + 2 * slots
        if slots <= 0 or n < prefix + 2 * slots:
            return range(n)
        # The prefetcher uses np.unique. Fall back for other callers and if
        # a concurrent fetch installed any of our misses during the cold read.
        if any(a >= b for a, b in pairwise(misses)) or any(
            gid in self.global_to_slot for gid in misses
        ):
            return range(n)

        # Run the real clock through free slots, second chances and dirty
        # evictions. In two visits per unpinned slot every prior resident is
        # gone, since only hits set reference bits. From there each group of
        # 'slots' claims returns the hand to the same position. Keep a full
        # final rotation to overwrite every provisional owner plus the remainder.
        tail = slots + (n - prefix) % slots
        return chain(range(prefix), range(n - tail, n))

    def fetch_unique_rows(
        self, global_ids: np.ndarray, *, pin_memory: bool = False
    ) -> Tensor:
        """Fetch ``bf16 [U, memory_dim]`` vectors from Hot Cache + NVMe misses."""
        u = len(global_ids)
        out = torch.empty(
            (u, self.memory_dim), dtype=torch.bfloat16, pin_memory=pin_memory
        )
        if u == 0:
            return out
        miss_positions: list[int] = []
        miss_gids: list[int] = []
        hit_positions: list[int] = []
        hit_slots: list[int] = []
        with self._cache_lock:
            for pos, gid_val in enumerate(global_ids.tolist()):
                slot = self.global_to_slot.get(gid_val)
                if slot is not None:
                    hit_positions.append(pos)
                    hit_slots.append(slot)
                else:
                    miss_positions.append(pos)
                    miss_gids.append(gid_val)
            if hit_slots:
                out[hit_positions] = self.cache_weights[hit_slots]
                self.slot_referenced[hit_slots] = True
            self.hot_cache_hits += len(hit_slots)
            self.hot_cache_misses += len(miss_gids)

        if miss_gids:
            miss_arr = np.asarray(miss_gids, dtype=np.int64)
            cold_w, cold_sq = self._read_from_nvme_or_init(miss_arr)
            out[miss_positions] = cold_w
            # Admit cold rows into unpinned cache slots if any unpinned capacity exists
            unpinned_budget = self.max_hot_rows - self.pinned_hot_rows
            if unpinned_budget > 0:
                with self._cache_lock:
                    # One fetch can wrap the eviction clock and reuse a slot.
                    # Only its final owner may be written by the indexed copy.
                    last_miss_by_slot: dict[int, int] = {}
                    for i in self._admission_indices_locked(miss_gids):
                        gid_val = miss_gids[i]
                        if gid_val in self.global_to_slot:
                            continue
                        slot = self._allocate_slot_locked(
                            pending_admissions=last_miss_by_slot
                        )
                        self.slot_to_global[slot] = gid_val
                        self.global_to_slot[gid_val] = slot
                        last_miss_by_slot[slot] = i
                    if last_miss_by_slot:
                        alloc_slots = list(last_miss_by_slot)
                        keep_idx = list(last_miss_by_slot.values())
                        self.slot_dirty[alloc_slots] = False
                        self.slot_pinned[alloc_slots] = False
                        self.slot_referenced[alloc_slots] = False
                        self.cache_weights[alloc_slots] = cold_w[keep_idx]
                        self.cache_row_sum_sq[alloc_slots] = cold_sq[keep_idx]
        return out

    def zero_sparse_grad(self) -> None:
        self._pending_grads.clear()

    def record_sparse_grad(self, global_ids_cpu: Tensor, grad_cpu: Tensor) -> None:
        if not self.sparse_trainable or global_ids_cpu.numel() == 0:
            return
        self._pending_grads.append(
            (
                global_ids_cpu.detach().to("cpu", dtype=torch.int64),
                grad_cpu.detach().to("cpu", dtype=torch.float32),
            )
        )

    def has_nonfinite_sparse_grad(self) -> bool:
        for _, grad_rows in self._pending_grads:
            if not bool(torch.isfinite(grad_rows).all()):
                return True
        return False

    @torch.no_grad()
    def step_sparse_adagrad(self, lr: float, update_index: int, seed: int) -> int:
        """Coalesce touched rows on CPU, update Hot Cache & queue NVMe writeback."""
        if not self.sparse_trainable or float(lr) * self.lr_multiplier == 0.0:
            self._pending_grads.clear()
            return 0
        self.step_count += 1
        if not self._pending_grads:
            return 0
        if len(self._pending_grads) == 1:
            all_ids, all_grads = self._pending_grads[0]
        else:
            all_ids = torch.cat([ids for ids, _ in self._pending_grads], dim=0)
            all_grads = torch.cat([g for _, g in self._pending_grads], dim=0)
        self._pending_grads.clear()

        unique_ids, inverse = torch.unique(all_ids, return_inverse=True)
        grad_rows = torch.zeros(
            (unique_ids.numel(), self.memory_dim), dtype=torch.float32
        )
        grad_rows.index_add_(0, inverse, all_grads)
        nonzero = grad_rows.abs().sum(dim=-1) > 0
        if not bool(nonzero.any()):
            return 0
        active_ids = unique_ids[nonzero]
        grad_rows = grad_rows[nonzero]
        gids_np = active_ids.numpy()

        # Gather current weights & row_sum_sq (from Hot Cache or NVMe)
        cur_w = torch.empty((len(gids_np), self.memory_dim), dtype=torch.bfloat16)
        cur_sq = torch.empty((len(gids_np),), dtype=torch.float32)
        miss_pos: list[int] = []
        miss_gids: list[int] = []
        hit_pos: list[int] = []
        hit_slots: list[int] = []
        with self._cache_lock:
            for pos, gid_val in enumerate(gids_np.tolist()):
                slot = self.global_to_slot.get(gid_val)
                if slot is not None:
                    hit_pos.append(pos)
                    hit_slots.append(slot)
                else:
                    miss_pos.append(pos)
                    miss_gids.append(gid_val)
            if hit_slots:
                cur_w[hit_pos] = self.cache_weights[hit_slots]
                cur_sq[hit_pos] = self.cache_row_sum_sq[hit_slots]
        if miss_gids:
            cold_w, cold_sq = self._read_from_nvme_or_init(
                np.asarray(miss_gids, dtype=np.int64)
            )
            cur_w[miss_pos] = cold_w
            cur_sq[miss_pos] = cold_sq

        # Vectorized CPU FP32 sparse row-wise Adagrad step
        row_mean_sq = grad_rows.pow(2).mean(dim=-1)
        new_sq = cur_sq + row_mean_sq
        denom = new_sq.sqrt().add_(self.adagrad_eps).unsqueeze(-1)
        effective_lr = float(lr) * self.lr_multiplier
        updated_fp32 = cur_w.float()
        if self.weight_decay:
            updated_fp32.mul_(1.0 - effective_lr * self.weight_decay)
        updated_fp32.addcdiv_(grad_rows, denom, value=-effective_lr)

        # Quantize & write back to Hot Cache and async NVMe queue
        if self.storage_dtype == "bf16":
            new_w_bf16 = stochastic_round_bf16_indexed(
                updated_fp32, active_ids, seed, update_index, 0
            )
            packed_u8 = (
                new_w_bf16.contiguous().view(torch.uint8).reshape(len(gids_np), -1)
            )
        else:
            packed_u8 = encode_engram_rows(
                updated_fp32,
                self.storage_dtype,
                global_ids=active_ids,
                seed=seed,
                step=update_index,
                stream_id=0,
            )
            new_w_bf16 = decode_engram_rows(
                packed_u8, self.memory_dim, self.storage_dtype
            )

        with self._cache_lock:
            if hit_slots:
                self.cache_weights[hit_slots] = new_w_bf16[hit_pos]
                self.cache_row_sum_sq[hit_slots] = new_sq[hit_pos]
                self.slot_dirty[hit_slots] = False  # flushed via async writeback below
                self.slot_referenced[hit_slots] = True

        # Queue async batched O_DIRECT writeback to NVMe
        wb_gids = gids_np.copy()
        wb_w = packed_u8.numpy().copy()
        wb_sq = (
            np.ascontiguousarray(new_sq.numpy(), dtype=np.float32)
            .view(np.uint8)
            .reshape(-1, 4)
            .copy()
        )

        def _writeback() -> None:
            self.weights_file.write_rows(wb_gids * self.row_bytes, wb_w)
            self.adagrad_file.write_rows(wb_gids * 4, wb_sq)
            with self._writeback_counter_lock:
                self._optimizer_writeback_rows += len(wb_gids)

        with self._writeback_lock:
            self._mark_initialized(wb_gids)
            self._pending_writebacks.append(self._writeback_executor.submit(_writeback))
        return len(gids_np)

    def flush(self) -> None:
        """Wait for pending async writebacks and flush any dirty Hot Cache slots."""
        self._wait_writebacks()
        with self._cache_lock:
            dirty_slots = np.flatnonzero(self.slot_dirty)
            if len(dirty_slots) > 0:
                gids = self.slot_to_global[dirty_slots]
                valid = gids >= 0
                dirty_slots = dirty_slots[valid]
                gids = gids[valid]
                if len(gids) > 0:
                    self._flush_slots_sync(
                        gids,
                        self.cache_weights[dirty_slots].clone(),
                        self.cache_row_sum_sq[dirty_slots].clone(),
                        seed=self.init_seed,
                        step=self.step_count,
                    )
                    self.slot_dirty[dirty_slots] = False
        self.weights_file.fsync()
        self.adagrad_file.fsync()

    def touched_row_count(self) -> int:
        """Count initialized rows across all streams via hardware popcount."""
        if hasattr(np, "bitwise_count"):
            return int(np.bitwise_count(self.initialized_bitmap).sum(dtype=np.int64))
        return int(
            np.unpackbits(self.initialized_bitmap, bitorder="little")[
                : self.total_rows
            ].sum(dtype=np.int64)
        )

    def touched_row_fraction(self) -> float:
        """Fraction of total NVMe Engram rows initialized so far."""
        if self.total_rows <= 0:
            return 0.0
        return float(self.touched_row_count()) / float(self.total_rows)

    def snapshot_checkpoint(self, dest_dir: Path) -> dict[str, Any]:
        """Write a bounded-RAM incremental NVMe snapshot without copying tables to RAM.

        Streams only initialized rows in bounded 16 MiB chunks from NVMe to
        ``dest_dir``, producing verifiable SHA-256 checksums so ``CheckpointManager``
        authenticates the snapshot without ever holding 40B tables in host RAM.
        """
        self.flush()
        dest = Path(dest_dir)
        dest.mkdir(parents=True, exist_ok=True)
        bitmap_path = dest / "initialized_bitmap.bin"
        bitmap_bytes = self.initialized_bitmap.tobytes()
        bitmap_path.write_bytes(bitmap_bytes)
        bitmap_sha = hashlib.sha256(bitmap_bytes).hexdigest()

        touched_path = dest / "touched_rows.bin"
        touched_hasher = hashlib.sha256()
        # Stream touched global row indices in bounded chunks (<= 65536 rows at a time)
        chunk_rows = 65_536
        touched_count = 0
        with touched_path.open("wb") as handle:
            for start in range(0, self.total_rows, chunk_rows):
                end = min(self.total_rows, start + chunk_rows)
                b_start = start >> 3
                b_end = (end + 7) >> 3
                if not np.any(self.initialized_bitmap[b_start:b_end]):
                    continue
                gids = np.arange(start, end, dtype=np.int64)
                mask = self._is_initialized_mask(gids)
                active = gids[mask]
                if len(active) == 0:
                    continue
                raw_w = self.weights_file.read_rows(
                    active * self.row_bytes, self.row_bytes
                )
                raw_a = self.adagrad_file.read_rows(active * 4, 4)
                id_bytes = active.tobytes()
                w_bytes = raw_w.tobytes()
                a_bytes = raw_a.tobytes()
                header = np.asarray([len(active)], dtype=np.int64).tobytes()
                for part in (header, id_bytes, w_bytes, a_bytes):
                    handle.write(part)
                    touched_hasher.update(part)
                touched_count += len(active)
            handle.flush()
            os.fsync(handle.fileno())

        manifest_body = {
            "format_version": 1,
            "storage": "tiered_nvme",
            "storage_dtype": self.storage_dtype,
            "memory_dim": self.memory_dim,
            "row_bytes": self.row_bytes,
            "stream_table_sizes": list(self.stream_table_sizes),
            "total_rows": self.total_rows,
            "touched_rows": touched_count,
            "step": int(self.step_count),
            "init_seed": self.init_seed,
            "adagrad_init": self.adagrad_init,
            "files": {
                "initialized_bitmap.bin": {
                    "bytes": len(bitmap_bytes),
                    "sha256": bitmap_sha,
                },
                "touched_rows.bin": {
                    "bytes": touched_path.stat().st_size,
                    "sha256": touched_hasher.hexdigest(),
                },
            },
        }
        manifest = {**manifest_body, "sha256": canonical_digest(manifest_body)}
        (dest / "engram_nvme_manifest.json").write_bytes(
            canonical_json(manifest) + b"\n"
        )
        return manifest

    @staticmethod
    def verify_checkpoint(src_dir: Path) -> dict[str, Any]:
        """Verify SHA-256 digests and structural invariants of an NVMe snapshot."""
        src = Path(src_dir)
        manifest = json.loads(
            (src / "engram_nvme_manifest.json").read_text(encoding="utf-8")
        )
        body = {k: v for k, v in manifest.items() if k != "sha256"}
        if manifest.get("sha256") != canonical_digest(body):
            raise ValueError("tiered NVMe Engram snapshot manifest digest mismatch")
        for filename, meta in manifest["files"].items():
            member = src / filename
            if not member.is_file() or member.stat().st_size != meta["bytes"]:
                raise ValueError(
                    f"tiered NVMe snapshot member size mismatch: {filename}"
                )
            hasher = hashlib.sha256()
            with member.open("rb") as handle:
                while chunk := handle.read(4 * 1024 * 1024):
                    hasher.update(chunk)
            if hasher.hexdigest() != meta["sha256"]:
                raise ValueError(
                    f"tiered NVMe snapshot member hash mismatch: {filename}"
                )
        return manifest

    def restore_checkpoint(
        self, src_dir: Path, *, restore_optimizer: bool = True
    ) -> None:
        """Stream an authenticated incremental NVMe snapshot back into this store."""
        manifest = self.verify_checkpoint(src_dir)
        if (
            tuple(manifest["stream_table_sizes"]) != self.stream_table_sizes
            or int(manifest["memory_dim"]) != self.memory_dim
            or manifest["storage_dtype"] != self.storage_dtype
        ):
            raise ValueError("tiered NVMe snapshot layout differs from live store")
        self.flush()
        src = Path(src_dir)
        bitmap = np.frombuffer(
            (src / "initialized_bitmap.bin").read_bytes(), dtype=np.uint8
        ).copy()
        if len(bitmap) != self.bitmap_bytes:
            raise ValueError("tiered NVMe snapshot bitmap length mismatch")
        self.initialized_bitmap[:] = bitmap
        self.step_count = int(manifest["step"]) if restore_optimizer else 0

        # Stream touched rows directly into NVMe backing files
        touched_path = src / "touched_rows.bin"
        restored_count = 0
        with touched_path.open("rb") as handle:
            while True:
                hdr = handle.read(8)
                if not hdr:
                    break
                n = int(np.frombuffer(hdr, dtype=np.int64)[0])
                gids = np.frombuffer(handle.read(n * 8), dtype=np.int64).copy()
                raw_w = (
                    np.frombuffer(handle.read(n * self.row_bytes), dtype=np.uint8)
                    .reshape(n, self.row_bytes)
                    .copy()
                )
                raw_a = (
                    np.frombuffer(handle.read(n * 4), dtype=np.uint8)
                    .reshape(n, 4)
                    .copy()
                )
                if not restore_optimizer:
                    raw_a[:] = (
                        np.full(n, self.adagrad_init, dtype=np.float32)
                        .view(np.uint8)
                        .reshape(n, 4)
                    )
                self.weights_file.write_rows(gids * self.row_bytes, raw_w)
                self.adagrad_file.write_rows(gids * 4, raw_a)
                restored_count += n
        if restored_count != int(manifest["touched_rows"]):
            raise ValueError("tiered NVMe snapshot touched-row count mismatch")
        self.weights_file.fsync()
        self.adagrad_file.fsync()

        # Refresh any cached slots from the restored NVMe backing files
        with self._cache_lock:
            valid_slots = np.flatnonzero(self.slot_to_global >= 0)
            if len(valid_slots) > 0:
                gids = self.slot_to_global[valid_slots]
                w_fresh, sq_fresh = self._read_from_nvme_or_init(gids)
                self.cache_weights[valid_slots] = w_fresh
                self.cache_row_sum_sq[valid_slots] = sq_fresh
                self.slot_dirty[valid_slots] = False
        self._pending_grads.clear()

    def cache_activity_snapshot(self) -> dict[str, int]:
        """Process-lifetime logical row counts, without waiting for I/O."""
        with self._cache_lock, self._writeback_counter_lock:
            return {
                "hot_cache_hits": self.hot_cache_hits,
                "hot_cache_misses": self.hot_cache_misses,
                "pinned_hot_rows": self.pinned_hot_rows,
                "hot_cache_evictions": self._hot_cache_evictions,
                "hot_cache_dirty_evictions": self._hot_cache_dirty_evictions,
                "dirty_cache_writeback_rows": self._dirty_cache_writeback_rows,
                "optimizer_writeback_rows": self._optimizer_writeback_rows,
                "writeback_rows": self._dirty_cache_writeback_rows
                + self._optimizer_writeback_rows,
            }

    def telemetry(self) -> dict[str, float]:
        activity = self.cache_activity_snapshot()
        hits = activity["hot_cache_hits"]
        total_lookups = hits + activity["hot_cache_misses"]
        return {
            **{f"engram_nvme/{key}": float(value) for key, value in activity.items()},
            "engram_nvme/hot_cache_hit_rate": hits / total_lookups
            if total_lookups
            else 0.0,
            "engram_nvme/direct_io_active": float(self.weights_file.direct_io_active),
            "engram_nvme/read_bytes": float(self.weights_file.read_bytes),
            "engram_nvme/write_bytes": float(self.weights_file.write_bytes),
        }

    def close(self) -> None:
        try:
            self.flush()
        finally:
            self._writeback_executor.shutdown(wait=True)
            self.weights_file.close()
            self.adagrad_file.close()


@dataclass(frozen=True)
class _PortHashSpec:
    port_key: str
    stream_start: int
    table_sizes: tuple[int, ...]
    ngram_orders: tuple[int, ...]
    hash_heads: int
    multipliers: tuple[int, ...]
    padding_id: int
    token_mapping: np.ndarray | None
    boundary_ids: tuple[int, ...] = ()
    skip_address_ids: tuple[int, ...] = ()


def _collect_port_specs(model: nn.Module) -> list[_PortHashSpec]:
    from klab.model.memory import TokenNgramMemory

    specs: list[_PortHashSpec] = []
    stream_cursor = 0
    ports: list[tuple[str, Any]] = []
    if getattr(model, "memory", None) is not None and isinstance(
        model.memory, TokenNgramMemory
    ):
        ports.append(("memory", model.memory))
    extras = getattr(model, "extra_memories", None)
    if extras is not None:
        for site, module in extras.items():
            if isinstance(module, TokenNgramMemory):
                ports.append((f"extra_memories.{site}", module))
    for port_key, mem in ports:
        mapping = (
            None
            if mem.token_mapping is None
            else mem.token_mapping.detach().cpu().numpy().astype(np.int64)
        )
        specs.append(
            _PortHashSpec(
                port_key=port_key,
                stream_start=stream_cursor,
                table_sizes=tuple(mem.table_sizes),
                ngram_orders=tuple(mem.ngram_orders),
                hash_heads=int(mem.hash_heads),
                multipliers=tuple(mem.multipliers),
                padding_id=int(mem.padding_id),
                token_mapping=mapping,
                boundary_ids=tuple(int(x) for x in mem.boundary_ids),
                skip_address_ids=tuple(int(x) for x in mem.skip_address_ids),
            )
        )
        stream_cursor += len(mem.table_sizes)
    return specs


def _hash_port_cpu(spec: _PortHashSpec, input_ids_np: np.ndarray) -> list[np.ndarray]:
    """Compute exact per-stream Engram addresses on CPU NumPy."""
    ids = input_ids_np.astype(np.int64, copy=False)
    if spec.token_mapping is not None:
        ids = spec.token_mapping[ids]
    max_order = max(spec.ngram_orders)
    batch, length = ids.shape
    if length == 0:
        shifts = [ids] * max_order
    elif spec.skip_address_ids:
        is_skip = np.isin(ids, spec.skip_address_ids)
        pos = np.broadcast_to(
            np.arange(length, dtype=np.int64)[None, :], (batch, length)
        )
        non_skip_pos = np.where(~is_skip, pos, -1)
        last_non_skip = np.maximum.accumulate(non_skip_pos, axis=1)
        if spec.boundary_ids:
            is_boundary = np.isin(ids, spec.boundary_ids)
            boundary_pos = np.where(is_boundary, pos, -1)
            last_boundary = np.maximum.accumulate(boundary_pos, axis=1)
            last_boundary_before = np.full((batch, length), -1, dtype=np.int64)
            if length > 1:
                last_boundary_before[:, 1:] = last_boundary[:, :-1]
        else:
            last_boundary_before = np.full((batch, length), -1, dtype=np.int64)
        shifts = [np.where(is_skip, spec.padding_id, ids)]
        if max_order > 1:
            idx_1 = np.full((batch, length), -1, dtype=np.int64)
            if length > 1:
                idx_1[:, 1:] = last_non_skip[:, :-1]
            prev = idx_1
            for offset in range(1, max_order):
                if offset > 1:
                    prev = np.where(
                        prev >= 0,
                        np.take_along_axis(idx_1, np.maximum(prev, 0), axis=1),
                        -1,
                    )
                valid = (~is_skip) & (prev > last_boundary_before)
                gathered = np.take_along_axis(ids, np.maximum(prev, 0), axis=1)
                shifts.append(np.where(valid, gathered, spec.padding_id))
    else:
        shifts = [ids]
        is_boundary = np.isin(ids, spec.boundary_ids) if spec.boundary_ids else None
        crossed = (
            np.zeros((batch, length), dtype=bool) if is_boundary is not None else None
        )
        for offset in range(1, max_order):
            shifted = np.full_like(ids, spec.padding_id)
            if offset < length:
                shifted[:, offset:] = ids[:, :-offset]
                if is_boundary is not None and crossed is not None:
                    step_boundary = np.zeros_like(is_boundary)
                    step_boundary[:, offset:] = is_boundary[:, :-offset]
                    crossed = crossed | step_boundary
                    shifted = np.where(crossed, spec.padding_id, shifted)
            shifts.append(shifted)
    addresses: list[np.ndarray] = []
    for order_idx, order in enumerate(spec.ngram_orders):
        base_addr = np.zeros_like(ids, dtype=np.int64)
        for offset in range(order):
            base_addr = engram_address_step(
                base_addr, shifts[offset], spec.multipliers[offset]
            )
        for head in range(spec.hash_heads):
            stream_local = order_idx * spec.hash_heads + head
            addresses.append(
                engram_address_finish(base_addr, spec.table_sizes[stream_local])
            )
    return addresses


class EngramLookaheadPrefetcher:
    """Asynchronous CPU lookahead prefetcher for ``tiered_nvme`` microbatches.

    Hashes upcoming microbatches across a bounded CPU worker pool while the
    accelerator executes current microbatches, deduplicating touched row IDs and
    gathering compact ``[U, memory_dim]`` host buffers from the Zipfian Hot
    Cache and ``O_DIRECT`` NVMe backing files.
    """

    def __init__(
        self,
        model: nn.Module,
        store: TieredNVMeEngramStore,
        inputs_list: Sequence[np.ndarray],
        *,
        pin_memory: bool = False,
        lookahead: bool = True,
        max_workers: int = 0,
        target_device: torch.device | None = None,
    ) -> None:
        self._store = store
        self._specs = _collect_port_specs(model)
        self._inputs = list(inputs_list)
        self._pin_memory = pin_memory
        self._lookahead = lookahead
        self._target_device = target_device
        self._backend_mod: Any | None = None
        self._h2d_stream: Any | None = None
        self._staged_device_bundles: dict[int, dict[str, PortPrefetchBundle]] = {}
        if target_device is not None and target_device.type in {"cuda", "xpu"}:
            mod = getattr(torch, target_device.type, None)
            if mod is not None and hasattr(mod, "Stream") and hasattr(mod, "Event"):
                try:
                    self._h2d_stream = mod.Stream(device=target_device)
                    self._backend_mod = mod
                except RuntimeError:
                    self._h2d_stream = None
                    self._backend_mod = None
        if not lookahead or not self._inputs:
            self._workers = 0
            self._pool = None
        else:
            if max_workers > 0:
                resolved = min(max_workers, len(self._inputs))
            elif len(self._inputs) <= 4:
                resolved = 1
            else:
                resolved = min(
                    len(self._inputs),
                    min(8, max(2, (os.cpu_count() or 4) // 4)),
                )
            self._workers = max(1, resolved)
            self._pool = ThreadPoolExecutor(
                max_workers=self._workers, thread_name_prefix="engram-prefetch"
            )
        self._futures: dict[int, Future[dict[str, PortPrefetchBundle]]] = {}
        if self._pool is not None:
            for initial in range(min(self._workers, len(self._inputs))):
                self._submit(initial)

    def _prefetch_one(self, input_ids: np.ndarray) -> dict[str, PortPrefetchBundle]:
        bundles: dict[str, PortPrefetchBundle] = {}
        bsz, seq_len = input_ids.shape
        for spec in self._specs:
            local_addrs = _hash_port_cpu(spec, input_ids)
            global_parts: list[np.ndarray] = []
            for local_idx, addr in enumerate(local_addrs):
                stream_global = spec.stream_start + local_idx
                global_parts.append(addr + self._store.stream_offsets[stream_global])
            stacked_global = np.stack(global_parts, axis=0)  # [S, B, T]
            unique_gids, inverse = np.unique(
                stacked_global.reshape(-1), return_inverse=True
            )
            unique_vecs = self._store.fetch_unique_rows(
                unique_gids, pin_memory=self._pin_memory
            )
            inv_tensor = torch.from_numpy(
                inverse.astype(np.int64).reshape(len(local_addrs), bsz, seq_len)
            )
            if self._pin_memory:
                inv_tensor = inv_tensor.pin_memory()
            bundles[spec.port_key] = PortPrefetchBundle(
                port_key=spec.port_key,
                unique_global_ids=torch.from_numpy(unique_gids.astype(np.int64)),
                inverse_maps=inv_tensor,
                unique_vectors=unique_vecs,
                addresses=tuple(
                    torch.from_numpy(a.astype(np.int64, copy=False))
                    for a in local_addrs
                ),
            )
        return bundles

    def _submit(self, index: int) -> None:
        if (
            self._pool is not None
            and 0 <= index < len(self._inputs)
            and index not in self._futures
        ):
            self._futures[index] = self._pool.submit(
                self._prefetch_one, self._inputs[index]
            )

    def _stage_to_device_stream(
        self, host_bundles: dict[str, PortPrefetchBundle]
    ) -> dict[str, PortPrefetchBundle]:
        if (
            self._h2d_stream is None
            or self._backend_mod is None
            or self._target_device is None
        ):
            return host_bundles
        staged: dict[str, PortPrefetchBundle] = {}
        with self._backend_mod.stream(self._h2d_stream):
            for key, b in host_bundles.items():
                dev_vecs = b.unique_vectors.to(self._target_device, non_blocking=True)
                dev_inv = b.inverse_maps.to(self._target_device, non_blocking=True)
                ev = self._backend_mod.Event()
                ev.record(self._h2d_stream)
                staged[key] = PortPrefetchBundle(
                    port_key=b.port_key,
                    unique_global_ids=b.unique_global_ids,
                    inverse_maps=dev_inv,
                    unique_vectors=dev_vecs,
                    addresses=b.addresses,
                    ready_event=ev,
                )
        return staged

    def get(self, index: int) -> dict[str, PortPrefetchBundle]:
        if index in self._staged_device_bundles:
            current = self._staged_device_bundles.pop(index)
        elif self._pool is None:
            current = self._stage_to_device_stream(
                self._prefetch_one(self._inputs[index])
            )
        else:
            if index not in self._futures:
                self._submit(index)
            current = self._stage_to_device_stream(self._futures.pop(index).result())

        if self._pool is not None:
            # Keep the sliding lookahead window full across worker threads
            for nxt in range(index + 1, index + 1 + self._workers):
                self._submit(nxt)
            # Double-buffer next microbatch onto the secondary H2D DMA stream
            nxt_idx = index + 1
            if (
                self._h2d_stream is not None
                and nxt_idx < len(self._inputs)
                and nxt_idx not in self._staged_device_bundles
            ):
                fut = self._futures.get(nxt_idx)
                if fut is not None and fut.done():
                    self._staged_device_bundles[nxt_idx] = self._stage_to_device_stream(
                        self._futures.pop(nxt_idx).result()
                    )
        return current

    def close(self) -> None:
        if self._pool is not None:
            self._pool.shutdown(wait=True)
            self._pool = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def sparse_device_engram_tables(
    model: nn.Module,
) -> list[tuple[str, SparseDeviceEngramTable]]:
    """Return unique canonical ``(param_name, table)`` pairs for device sparse Engram."""
    tables: list[tuple[str, SparseDeviceEngramTable]] = []
    seen: set[int] = set()
    for module_name, module in model.named_modules():
        if isinstance(module, SparseDeviceEngramTable) and id(module) not in seen:
            seen.add(id(module))
            param_name = f"{module_name}.weight" if module_name else "weight"
            tables.append((param_name, module))
    return tables


def tiered_nvme_store_of(model: nn.Module) -> TieredNVMeEngramStore | None:
    """Return the shared ``TieredNVMeEngramStore`` bound to ``model``, if any."""
    return getattr(model, "_tiered_nvme_engram_store", None)
