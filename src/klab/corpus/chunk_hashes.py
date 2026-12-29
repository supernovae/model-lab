"""Compact exact membership for uniformly distributed 64-bit chunk hashes."""

from array import array


class ChunkHashes:
    """Track first occurrences without retaining a Python int per chunk.

    The high byte selects an independently growing table so resizing never
    copies the entire index. The low bits select a slot with linear probing.
    Zero marks free slots and has its own presence flag. No keys are deleted.
    """

    def __init__(self) -> None:
        self._tables = [array("Q", [0]) * 16 for _ in range(256)]
        self._counts = [0] * 256
        self._zero = False

    def add(self, key: int) -> bool:
        """Return True exactly once for each distinct unsigned 64-bit hash."""
        if key == 0:
            new = not self._zero
            self._zero = True
            return new
        bucket = key >> 56
        table = self._tables[bucket]
        mask = len(table) - 1
        slot = key & mask
        while table[slot]:
            if table[slot] == key:
                return False
            slot = (slot + 1) & mask
        table[slot] = key
        self._counts[bucket] += 1
        if self._counts[bucket] * 3 >= len(table) * 2:
            larger = array("Q", [0]) * (2 * len(table))
            mask = len(larger) - 1
            for value in table:
                if value:
                    slot = value & mask
                    while larger[slot]:
                        slot = (slot + 1) & mask
                    larger[slot] = value
            self._tables[bucket] = larger
        return True
