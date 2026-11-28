"""Recover the ordinary SHA-256 scan of one immutable Corpus member."""

from __future__ import annotations

import ctypes
import hashlib
import logging
from collections.abc import Callable
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, BinaryIO

from klab.canonical import canonical_digest
from klab.training.manifest import sha256_file
from klab.verification_proofs import artifact_fingerprint

if TYPE_CHECKING:
    from klab.verification_proofs import ProofStore

CHECKPOINT_BYTES = 512 * 1024**2
_BLOCK_BYTES = 64
_LOGGER = logging.getLogger(__name__)


@cache
def checkpoint_producer() -> str:
    return sha256_file(Path(__file__))


class _SHA256Context(ctypes.Structure):
    # Public SHA256_CTX layout from OpenSSL's <openssl/sha.h>.
    _fields_ = [
        ("h", ctypes.c_uint32 * 8),
        ("bits_low", ctypes.c_uint32),
        ("bits_high", ctypes.c_uint32),
        ("block", ctypes.c_uint32 * 16),
        ("buffered", ctypes.c_uint),
        ("digest_bytes", ctypes.c_uint),
    ]


class _SHA256:
    def __init__(self, library, *, offset: int = 0, words: list[int] | None = None):
        self.library = library
        self.context = _SHA256Context()
        if library.SHA256_Init(ctypes.byref(self.context)) != 1:
            raise RuntimeError("OpenSSL SHA-256 initialization failed")
        if words is not None:
            self.context.h[:] = words
            self.context.bits_low = (offset * 8) & 0xFFFFFFFF
            self.context.bits_high = (offset * 8) >> 32

    def update(self, block: bytes) -> None:
        if (
            self.library.SHA256_Update(ctypes.byref(self.context), block, len(block))
            != 1
        ):
            raise RuntimeError("OpenSSL SHA-256 update failed")

    def words(self) -> list[int]:
        if self.context.buffered:
            raise ValueError("SHA-256 checkpoint must end on a block boundary")
        return list(self.context.h)

    def checkpoint(self) -> dict[str, Any]:
        bits = (self.context.bits_high << 32) | self.context.bits_low
        return {
            "size": bits // 8,
            "words": list(self.context.h),
            "tail": ctypes.string_at(self.context.block, self.context.buffered).hex(),
        }

    @classmethod
    def restore(cls, library, state: dict[str, Any]):
        size, words, tail = state["size"], state["words"], bytes.fromhex(state["tail"])
        if (
            type(size) is not int
            or not 0 <= size < 2**61
            or len(tail) != size % _BLOCK_BYTES
            or not isinstance(words, list)
            or len(words) != 8
            or any(
                type(word) is not int or not 0 <= word <= 0xFFFFFFFF for word in words
            )
        ):
            raise ValueError("invalid SHA-256 checkpoint state")
        digest = cls(library, offset=size - len(tail), words=words)
        if tail:
            digest.update(tail)
        return digest

    def hexdigest(self) -> str:
        output = (ctypes.c_ubyte * 32)()
        if self.library.SHA256_Final(output, ctypes.byref(self.context)) != 1:
            raise RuntimeError("OpenSSL SHA-256 finalization failed")
        return bytes(output).hex()


@cache
def checkpoint_backend():
    """Use the OpenSSL loaded by hashlib where its published context is available."""
    try:
        import _hashlib

        library = ctypes.CDLL(_hashlib.__file__)
        library.OpenSSL_version_num.argtypes = ()
        library.OpenSSL_version_num.restype = ctypes.c_ulong
        library.OpenSSL_version.argtypes = (ctypes.c_int,)
        library.OpenSSL_version.restype = ctypes.c_char_p
        library.EVP_default_properties_is_fips_enabled.argtypes = (ctypes.c_void_p,)
        library.EVP_default_properties_is_fips_enabled.restype = ctypes.c_int
        if (
            library.OpenSSL_version_num() >> 28 not in {3, 4}
            or not library.OpenSSL_version(0).startswith(b"OpenSSL ")
            or library.EVP_default_properties_is_fips_enabled(None)
        ):
            return None
        context_pointer = ctypes.POINTER(_SHA256Context)
        library.SHA256_Init.argtypes = (context_pointer,)
        library.SHA256_Update.argtypes = (
            context_pointer,
            ctypes.c_char_p,
            ctypes.c_size_t,
        )
        library.SHA256_Final.argtypes = (ctypes.c_void_p, context_pointer)
        for function in (
            library.SHA256_Init,
            library.SHA256_Update,
            library.SHA256_Final,
        ):
            function.restype = ctypes.c_int
        prefix = bytes(range(256))
        state = _SHA256(library)
        state.update(prefix)
        restored = _SHA256(library, offset=len(prefix), words=state.words())
        tail = b"Corpus SHA-256 canary\0"
        restored.update(tail)
        continued = _SHA256.restore(library, restored.checkpoint())
        continued.update(b"end")
        if continued.hexdigest() == hashlib.sha256(prefix + tail + b"end").hexdigest():
            return library
    except AttributeError, ImportError, OSError, RuntimeError, TypeError, ValueError:
        pass
    return None


class SemanticCheckpoint:
    """One signed cursor and its hash states for a verified file prefix."""

    def __init__(
        self, store: ProofStore, path: Path, kind: str, identity: str, *, inputs=()
    ):
        self.store = store
        self.path = path
        self.scope = [kind, str(path), identity]
        self.inputs = list(inputs)

    def open(self, stream: BinaryIO) -> dict[str, Any]:
        from klab.corpus.release_receipt import verifier_digest

        self.stream = stream
        self.generation = artifact_fingerprint(stream.fileno())
        self.receipt = self.store.directory / (
            "semantic-prefix-" + canonical_digest(self.scope) + ".json"
        )
        self.binding = {
            "scope": self.scope,
            "inputs": self.inputs,
            "generation": list(self.generation[0][1:]),
            "verifier": verifier_digest("release"),
        }
        self.backend = checkpoint_backend()
        self.writable = not self.store.read_only
        if not self.unchanged():
            raise ValueError(f"semantic verification input changed: {self.path}")
        proof = self.store.load(self.receipt)
        if proof is None or proof.get("binding") != self.binding:
            return {}
        return proof["state"]

    def unchanged(self) -> bool:
        return (
            artifact_fingerprint(self.path) == self.generation
            and artifact_fingerprint(self.stream.fileno()) == self.generation
        )

    def sha256(self, state: dict[str, Any] | None = None):
        native = (
            _SHA256.restore(self.backend, state)
            if state is not None
            else _SHA256(self.backend)
        )
        return _BufferedSHA256(native)

    def commit(self, state: dict[str, Any]) -> None:
        try:
            self.writable = self.store.publish(
                self.receipt,
                {"binding": self.binding, "state": state},
                before_replace=self.unchanged,
            )
        except OSError as error:
            self.writable = False
            _LOGGER.warning(
                "semantic checkpoint unavailable for %s (%s)", self.path, error
            )
        else:
            if not self.writable:
                _LOGGER.warning(
                    "semantic checkpoint store unavailable for %s", self.path
                )


class _BufferedSHA256:
    """Avoid a native call for every short JSON line or delimiter."""

    _LIMIT = 1024**2

    def __init__(self, digest: _SHA256):
        self.digest = digest
        self.buffer = bytearray()

    def update(self, block: bytes) -> None:
        if len(block) >= self._LIMIT:
            self.flush()
            self.digest.update(block)
        else:
            self.buffer.extend(block)
            if len(self.buffer) >= self._LIMIT:
                self.flush()

    def flush(self) -> None:
        if self.buffer:
            self.digest.update(bytes(self.buffer))
            self.buffer.clear()

    def checkpoint(self) -> dict[str, Any]:
        self.flush()
        return self.digest.checkpoint()

    def hexdigest(self) -> str:
        self.flush()
        return self.digest.hexdigest()


def checkpointed_sha256(
    path: Path,
    *,
    expected: str,
    store: ProofStore,
    backend,
    chunk_size: int,
    on_read: Callable[[bytes], None],
    on_reuse: Callable[[int], None],
    note: Callable[[str], None],
) -> str:
    """Resume a signed block-aligned prefix and finish the exact manifest digest."""
    path = path.absolute()
    scope = ["corpus_sha256_prefix", str(path), expected]
    location = store.directory / f"sha256-prefix-{canonical_digest(scope)}.json"
    with path.open("rb") as stream:
        generation = artifact_fingerprint(stream.fileno())
        size = generation[0][4]
        binding = {
            "scope": scope,
            "format": 1,
            "producer": checkpoint_producer(),
            "generation": list(generation[0][1:]),
        }

        def unchanged() -> bool:
            return (
                artifact_fingerprint(path) == generation
                and artifact_fingerprint(stream.fileno()) == generation
                and store.trusted(path)
            )

        saved = store.load(location)
        offset, words = 0, None
        if saved is not None and saved.get("binding") == binding and unchanged():
            position, state = saved.get("offset"), saved.get("words")
            if (
                type(position) is int
                and 0 < position <= size
                and position % _BLOCK_BYTES == 0
                and isinstance(state, list)
                and len(state) == 8
                and all(type(word) is int and 0 <= word <= 0xFFFFFFFF for word in state)
            ):
                offset, words = position, state
                stream.seek(offset)
                on_reuse(offset)

        digest = _SHA256(backend, offset=offset, words=words)
        boundary = (offset // CHECKPOINT_BYTES + 1) * CHECKPOINT_BYTES
        writable = not store.read_only
        while block := stream.read(
            min(chunk_size, boundary - offset) if writable else chunk_size
        ):
            digest.update(block)
            offset += len(block)
            on_read(block)
            if writable and offset == boundary:
                try:
                    writable = store.publish(
                        location,
                        {"binding": binding, "offset": offset, "words": digest.words()},
                        before_replace=unchanged,
                    )
                except OSError:
                    writable = False
                if not writable:
                    note(f"inventory prefix checkpoint unavailable: {path}")
                boundary += CHECKPOINT_BYTES
        if offset != size or not unchanged():
            raise ValueError(f"inventory file changed during hashing: {path}")
        return digest.hexdigest()
