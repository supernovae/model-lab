# DarkMatter Shared-KV sliding-attention benchmark

Issue [#870](https://github.com/supernovae/model-lab/issues/870) measures the
local-attention seam of Shared-KV passes 2 and onward. It compares the current
tiled SDPA function to the same tiles grouped into bounded batched SDPA calls.
Both retain causal distance in [0, window), group-query attention, zero dropout,
and use the same deterministic Q/K/V tensors and linear output objective.
The grouped variant repeats an overlapping halo per tile, and its gather and
backward accumulation can cost more than a Python loop. It is an experiment
and is not selectable by the training runtime.

Use a single pinned Workshop recipe, e.g. A2 at `3ecab8aec31d7925d920af61d144843dff81a492`.
The script hashes the provided recipe and uses its head dimensions and window.
The sequence lengths are seam input shapes; 32K here does **not** resize or
qualify the 4K model. It does not exercise shared global K/V, RoPE, the blend,
distributed ranks, optimizer, or full training-step throughput.

CPU functional smoke (small shape, compile frontend coverage only):

```sh
PYTHONPATH=src OMP_NUM_THREADS=1 python benchmarks/shared_kv_sliding.py \
  --recipe "$A2_YAML" --device cpu --smoke --length 32 257 513 \
  --precision fp32 --compile eager --steps 2 --output "$SCRATCH/cpu-fp32.json"
```

Run the following only after verifying one B70 is free, in the registered
native XPU interpreter with that card selected. Use a new output path for
every invocation. Repeat each measurement with `--reverse` in a fresh process
to expose order effects; use the same worktree/config/precision on both arms.
An optional separate `--compile off` receipt measures eager execution and
has no graph-break claim.

```sh
PYTHONPATH=src "$B70_XPU_PYTHON" benchmarks/shared_kv_sliding.py \
  --recipe "$A2_YAML" --device xpu:0 --precision bf16 --compile inductor \
  --length 4096 32768 --warmup 3 --steps 8 --output "$SCRATCH/b70-bf16-native-first.json"
PYTHONPATH=src "$B70_XPU_PYTHON" benchmarks/shared_kv_sliding.py \
  --recipe "$A2_YAML" --device xpu:0 --precision bf16 --compile inductor \
  --length 4096 32768 --warmup 3 --steps 8 --reverse \
  --output "$SCRATCH/b70-bf16-grouped-first.json"
```

Read the JSON for per-tensor output and Q/K/V gradient parity; each element
must meet the recorded absolute/relative tolerance, and each tensor must also
meet a relative L2 limit (0.1% in FP32, 1% in BF16). Nonfinite values fail. An
untimed CPU negative control replaces a small nonzero gradient with zeros:
the per-element check alone would pass, but the relative L2 check must fail.
These are benchmark thresholds, not established XPU error measurements.
Each measurement includes synchronized median local forward+backward
latency and query positions per second, absolute and incremental allocator
peak (not host RSS or device-wide memory), Dynamo graph-break reasons before
and after measurement, and code, recipe and runtime identifiers. Timing
excludes compile warmup. An unsupported kernel is recorded as unavailable,
not silently run on another device. Compare the absolute timings **and**
peak allocations before recommending any change. If the seam wins on B70,
repeat the comparison in a complete A2-derived training step, especially at
32K, before expecting end-to-end gains.
