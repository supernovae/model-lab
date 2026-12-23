"""Opt-in lexical Engram inference counters, scoped to one evaluator."""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from time import perf_counter_ns


class EngramObservation:
    _LOOKUP_SAMPLE_STRIDE = 4
    _LOOKUP_SAMPLE_LIMIT = 256

    def __init__(self, store=None, *, measure_lookup_latency=False, backend="cpu"):
        self.streams = {}
        self.global_keys: dict[tuple[str, int, int, int], set[tuple[int, ...]]] = {}
        self.global_addresses: dict[tuple[str, int, int, int], set[int]] = {}
        self.port_gate_sum: dict[str, float] = {}
        self.port_gate_elements: dict[str, int] = {}
        self.calls = 0
        self.gate_sum = 0.0
        self.gate_elements = 0
        self.store = store
        self.before = self._cache_counters()
        self.measure_lookup_latency = measure_lookup_latency
        self.backend = backend
        self._eligible_lookups = 0
        self._lookup_samples_ns: list[int] = []

    def begin_cpu_lookup(self) -> int | None:
        self._eligible_lookups += 1
        if (
            len(self._lookup_samples_ns) < self._LOOKUP_SAMPLE_LIMIT
            and (self._eligible_lookups - 1) % self._LOOKUP_SAMPLE_STRIDE == 0
        ):
            return perf_counter_ns()
        return None

    def end_cpu_lookup(self, started: int | None) -> None:
        if started is not None:
            self._lookup_samples_ns.append(perf_counter_ns() - started)

    def _lookup_latency(self):
        if not self.measure_lookup_latency:
            return {"available": False, "reason": "lookup timing was not requested"}
        if self.backend != "cpu":
            return {
                "available": False,
                "reason": "lookup latency is supported on CPU only",
            }
        if not self._lookup_samples_ns:
            return {
                "available": False,
                "reason": "no synchronous Engram lookups observed",
            }
        samples = sorted(self._lookup_samples_ns)
        return {
            "available": True,
            "backend": self.backend,
            "scope": "tiered host cache/backing-store fetch"
            if self.store is not None
            else "device-resident CPU table lookup",
            "clock": "host monotonic perf_counter_ns",
            "sample_count": len(samples),
            "eligible_lookup_calls": self._eligible_lookups,
            "sample_stride": self._LOOKUP_SAMPLE_STRIDE,
            "sample_limit": self._LOOKUP_SAMPLE_LIMIT,
            "p50_ns": samples[(len(samples) * 50 + 99) // 100 - 1],
            "p95_ns": samples[(len(samples) * 95 + 99) // 100 - 1],
        }

    def _cache_counters(self):
        if self.store is None:
            return None
        activity = self.store.cache_activity_snapshot()
        return {
            "cache_hits": activity["hot_cache_hits"],
            "cache_misses": activity["hot_cache_misses"],
            "evicted_rows": activity["hot_cache_evictions"],
            "dirty_evicted_rows": activity["hot_cache_dirty_evictions"],
            "writeback_rows": activity["writeback_rows"],
            "dirty_cache_writeback_rows": activity["dirty_cache_writeback_rows"],
            "optimizer_writeback_rows": activity["optimizer_writeback_rows"],
            "read_bytes": self.store.weights_file.read_bytes,
            "write_bytes": self.store.weights_file.write_bytes,
            "adagrad_read_bytes": self.store.adagrad_file.read_bytes,
            "adagrad_write_bytes": self.store.adagrad_file.write_bytes,
        }

    def record(self, memory, shifts, addresses, gate, mask):
        self.calls += 1

        def flatten(x):
            return (x.flatten() if mask is None else x[mask]).detach().cpu().tolist()

        tokens = [flatten(x) for x in shifts]
        for stream, (address, size) in enumerate(
            zip(addresses, memory.table_sizes, strict=True)
        ):
            order = memory.ngram_orders[stream // memory.hash_heads]
            keys = list(zip(*tokens[:order], strict=True))
            buckets = flatten(address)
            if len(keys) != len(buckets):
                raise ValueError("Engram key and address counters are misaligned")
            unique_keys = len(set(keys))
            unique_addresses = len(set(buckets))
            stream_key = (memory.port_key, stream, order, size)
            self.global_keys.setdefault(stream_key, set()).update(keys)
            self.global_addresses.setdefault(stream_key, set()).update(buckets)
            counters = self.streams.setdefault(stream_key, Counter())
            counters.update(
                {
                    "lookup_positions": len(keys),
                    "distinct_keys_per_call_sum": unique_keys,
                    "occupied_rows_per_call_sum": unique_addresses,
                    "repeated_keys_per_call_sum": len(keys) - unique_keys,
                    "address_collision_excess_per_call_sum": unique_keys
                    - unique_addresses,
                }
            )
            counters["peak_occupied_rows_in_call"] = max(
                counters["peak_occupied_rows_in_call"], unique_addresses
            )
        gated = gate if mask is None else gate[mask]
        gate_total = float(gated.detach().float().sum().cpu())
        gate_count = gated.numel()
        self.gate_sum += gate_total
        self.gate_elements += gate_count
        self.port_gate_sum[memory.port_key] = (
            self.port_gate_sum.get(memory.port_key, 0.0) + gate_total
        )
        self.port_gate_elements[memory.port_key] = (
            self.port_gate_elements.get(memory.port_key, 0) + gate_count
        )

    def report(self, condition):
        after = self._cache_counters()
        cache = (
            {
                "available": True,
                **{key: amount - self.before[key] for key, amount in after.items()},
                "configured_hot_rows": self.store.max_hot_rows,
                "resident_rows_at_end": len(self.store.global_to_slot),
                "allocated_cache_tensor_bytes": sum(
                    t.numel() * t.element_size()
                    for t in (self.store.cache_weights, self.store.cache_row_sum_sq)
                ),
                "logical_backing_file_bytes": (
                    self.store.weights_file.aligned_size
                    + self.store.adagrad_file.aligned_size
                ),
            }
            if after is not None
            else {"available": False, "reason": "no tiered NVMe cache"}
        )
        return {
            "available": True,
            "condition": condition,
            "scope": "observed lexical Engram calls; sums are per-call, not global distinct counts",
            "lookup_calls": self.calls,
            "gate_mean": self.gate_sum / self.gate_elements
            if self.gate_elements
            else None,
            "port_gate_mean": {
                port: self.port_gate_sum[port] / self.port_gate_elements[port]
                for port in sorted(self.port_gate_elements)
                if self.port_gate_elements[port] > 0
            },
            "streams": [
                {
                    "port": port,
                    "stream": stream,
                    "ngram_order": order,
                    "configured_rows": size,
                    "peak_address_coverage": counts["peak_occupied_rows_in_call"]
                    / size,
                    "global_distinct_keys": len(
                        self.global_keys.get((port, stream, order, size), ())
                    ),
                    "global_occupied_rows": len(
                        self.global_addresses.get((port, stream, order, size), ())
                    ),
                    "global_address_coverage": len(
                        self.global_addresses.get((port, stream, order, size), ())
                    )
                    / size,
                    "global_collision_excess": (
                        len(self.global_keys.get((port, stream, order, size), ()))
                        - len(
                            self.global_addresses.get((port, stream, order, size), ())
                        )
                    ),
                    "global_collision_rate": (
                        (
                            len(self.global_keys.get((port, stream, order, size), ()))
                            - len(
                                self.global_addresses.get(
                                    (port, stream, order, size), ()
                                )
                            )
                        )
                        / len(self.global_keys[(port, stream, order, size)])
                        if self.global_keys.get((port, stream, order, size))
                        else 0.0
                    ),
                    **counts,
                }
                for (port, stream, order, size), counts in sorted(self.streams.items())
            ],
            "tiered_cache": cache,
            "updates": {
                "available": False,
                "reason": "inference does not train Engram rows",
            },
            "evictions": (
                {
                    "available": True,
                    "rows": cache["evicted_rows"],
                    "dirty_rows": cache["dirty_evicted_rows"],
                }
                if cache["available"]
                else {"available": False, "reason": "no tiered NVMe cache"}
            ),
            "lookup_latency": self._lookup_latency(),
            "physical_footprint": {
                "available": False,
                "reason": "configured rows are not measured resident bytes",
            },
        }


active_engram_observer: ContextVar[EngramObservation | None] = ContextVar(
    "active_engram_observer", default=None
)


@contextmanager
def observe_engram(observer):
    token = active_engram_observer.set(observer)
    try:
        yield
    finally:
        active_engram_observer.reset(token)
