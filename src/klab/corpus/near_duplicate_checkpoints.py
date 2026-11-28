"""Durable comparison progress for exact near-duplicate source ranges."""

from __future__ import annotations

import json
import os
import stat
import tempfile
from pathlib import Path
from typing import Any

from klab.canonical import canonical_digest, canonical_json
from klab.result_publication import sync_directory


class Checkpoint:
    """An exact screen identity and the checkpoint files for its shards."""

    def __init__(
        self,
        path: Path,
        key: str,
        every: int,
        *,
        bounds: tuple[int, int] | None = None,
    ) -> None:
        if every < 1:
            raise ValueError("checkpoint interval must be at least 1 document")
        self.path, self.key, self.every = Path(path), key, every
        self._bounds = bounds

    def shard(self, index: int, start: int, end: int) -> Checkpoint:
        name = f"{self.path.stem}-shard-{index:06d}{self.path.suffix}"
        key = canonical_digest(
            {"screen": self.key, "shard": index, "range": [start, end]}
        )
        return Checkpoint(
            self.path.with_name(name), key, self.every, bounds=(start, end)
        )

    def load(self) -> dict[str, Any] | None:
        """A missing, damaged or misplaced checkpoint replays only its shard."""
        assert self._bounds is not None
        try:
            if not stat.S_ISREG(self.path.lstat().st_mode):
                return None
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            body = saved["state"]
            if (
                saved["key"] != self.key
                or body["key"] != self.key
                or saved["sha256"] != canonical_digest(body)
            ):
                return None
            start, end = self._bounds
            offset, done, trained = body["offset"], body["done"], body["trained"]
            if (
                type(offset) is not int
                or type(done) is not bool
                or type(trained) is not int
                or trained < 0
                or (done and offset != end)
                or (not done and (not start < offset <= end or trained == 0))
            ):
                return None
            return body
        except OSError, ValueError, KeyError, TypeError:
            return None

    def save(self, state: dict[str, Any]) -> None:
        state = {**state, "key": self.key}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                "wb", dir=self.path.parent, prefix=".checkpoint-", delete=False
            ) as handle:
                temporary = Path(handle.name)
                handle.write(
                    canonical_json(
                        {
                            "key": self.key,
                            "sha256": canonical_digest(state),
                            "state": state,
                        }
                    )
                )
                handle.flush()
                os.fsync(handle.fileno())
            temporary.replace(self.path)
            sync_directory(self.path.parent)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)

    def clear(self) -> None:
        self.path.unlink(missing_ok=True)
