"""Byte-preserving inventory copies with the ordered writer's recovery."""

from collections.abc import Callable
from pathlib import Path

from klab.corpus.inventory_writer import inventory_writer
from klab.corpus.release_verify import current_settings
from klab.corpus.view_checkpoints import ViewFileDigest
from klab.safe_io import symlinked
from klab.verification_proofs import artifact_fingerprint


def copy_inventory(
    source: Path,
    output: Path,
    identity: str,
    expected_sha256: str,
    *,
    window_bytes: int,
    before_publish: Callable[[], None],
) -> tuple[ViewFileDigest, int]:
    """Resume a pinned copy and return its published generation and reused bytes."""
    if symlinked(source) or not source.is_file():
        raise ValueError(f"unsafe inventory copy input: {source}")
    generation = artifact_fingerprint(source)
    with inventory_writer(output, identity, record_digest=True) as (
        checkpoints,
        view,
        state,
    ):
        reused = offset = state.get("offset", 0)
        echo = current_settings().echo
        if reused and echo is not None:
            print(f"inventory copy: reused {reused} copied bytes", file=echo)
        if not state.get("complete"):
            with source.open("rb") as stream:
                if artifact_fingerprint(stream.fileno()) != generation:
                    raise ValueError(f"inventory copy input changed: {source}")
                stream.seek(offset)
                pending = 0
                while block := stream.read(min(1024**2, window_bytes - pending)):
                    view.write(block)
                    offset += len(block)
                    pending += len(block)
                    if pending == window_bytes:
                        checkpoints.commit({"offset": offset})
                        pending = 0
            checkpoints.commit({"offset": offset, "complete": True})
        written = view.file_digest()
        if written.sha256 != expected_sha256:
            raise ValueError(f"inventory digest differs before publication: {source}")
        if artifact_fingerprint(source) != generation:
            raise ValueError(f"inventory copy input changed: {source}")
        before_publish()
    published = artifact_fingerprint(output)
    if published[0][:-1] != written.generation[0][:-1]:
        raise ValueError(f"inventory copy changed during publication: {output}")
    return ViewFileDigest(written.sha256, written.size, published), reused
