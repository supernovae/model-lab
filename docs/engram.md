# Engram memory

An Engram memory, from DeepSeek's [Conditional Memory via Scalable Lookup](https://arxiv.org/abs/2601.07372),
is a learned lookup table added to the decoder. At each position the model
hashes the most recent tokens into the table, reads a vector, and adds it to the
hidden state through a learned gate. A key projected from the retrieved vector is
compared with the hidden state to set the gate, so the memory decides how much
of what it found to use:

$$h'_t = h_t + \sigma\!\left(\frac{\mathrm{RMSNorm}(h_t)\cdot\mathrm{RMSNorm}(W_K e_t)}{\sqrt{d}}\right) W_V e_t,\qquad e_t = M[a(x_{\leq t})]$$

The address $a$ uses inputs up to position $t$ only, so the table never sees the
token being predicted. The table is ordinary model state: it is trained with the
rest of the model and saved in its checkpoints. Adding documents does not fill
it; training does.

| `model.memory` | Address |
| --- | --- |
| `ngram` | The last `memory_ngram_size` token IDs. |
| `byte` | The last `memory_ngram_size` raw UTF-8 bytes, prepared beside the token IDs. |

```sh
klab train configs/smoke_memory_cpu.yaml --run-id token-memory
klab train configs/smoke_byte_memory_cpu.yaml --run-id byte-memory
```

## Token memory

Set `model.memory: ngram` with:

- `memory_table_size`: rows in the table.
- `memory_ngram_size`: how many recent tokens form an address.
- `memory_dim`: width of a table row, independent of the model width.

Optional fields add lookup streams. `memory_ngram_orders` (for example `[2, 3]`)
looks up several n-gram lengths, and `memory_hash_heads` hashes each one several
ways. Every stream has its own table. The streams are concatenated, and one
value projection and one key projection read the result.
`memory_gate_transform: signed_sqrt` applies a signed square root to the
key-hidden similarity before the sigmoid; `identity` (default) does not.

`memory_conv_kernel_size: 4` refines the gated values with a normalized,
depthwise causal convolution whose dilation is the longest n-gram order; `0`
(default) turns it off.

### Where the memory joins the model

`memory_injection` places the memory:

- `final` (default): after the last block and the final norm, just before the
  output head. Memory added here reaches the logits without normalization.
- `embedding`: on the token embeddings.
- `after_block`: after the block named by `memory_block_index`, or after each of
  several blocks with `memory_block_indices` (for example `[1, 14]`). Each site
  has its own tables.

### Addressing

Token n-gram memory uses seeded XOR coefficients over prime-sized tables: set
`memory_hash_seed` (default 0) and `memory_table_sizes`, one distinct prime per
stream and site, in site, order, head order (`memory_table_size` equals the
first entry). Raw-byte memory hashes a base-257 polynomial and refuses a
`memory_table_size` that is a multiple of 257.

A tokenizer can map IDs before hashing, so that tokens differing only in case or
spacing share addresses. `klab tokenizer memory-map` builds the map and writes
it into a config:

```sh
klab tokenizer memory-map "$TOKENIZER" --mode deepseek_safe_v1 \
  --output "$WORK/map.json" --bind-config model.yaml \
  --config-output model-mapped.yaml
```

`identity` keeps every ID distinct. `deepseek_v1` folds case, whitespace and
accents; `deepseek_safe_v1` does the same but keeps special tokens (including
all `agentic_v1` control IDs `4..19`) and partial byte sequences apart. The map
affects addresses only: embeddings, labels and decoding keep the original IDs.
Preparation and loading check the map against the tokenizer's bytes.

Set `memory_boundary_token_ids` (for example `[3, 5, 13]` for `<eos>`,
`<|im_end|>`, and `<|tool_response_end|>`) to reset causal n-gram windows back
to `memory_padding_token_id` across turn and untrusted tool-response boundaries
during both full forward passes and incremental KV-cache decoding.

Set `memory_skip_address_token_ids` (for example `[8, 9, 14, 15, 16, 17]` for
`<|think_start|>`, `<|think_end|>`, and `<|effort_none..high|>`) to skip
structural thinking tags when forming causal n-gram address windows. Skipped
tokens emit padding-only addresses and do not enter subsequent lexical windows,
so n-grams bridge smoothly from `<|think_end|>` into `<|tool_call_start|>` or
assistant replies while `memory_boundary_token_ids` still hard-reset across
turn and tool-response boundaries. Both sets must be disjoint.

`memory_independent_init: true` initializes the memory from its own random
stream, so a model with memory and one without share identical trunk weights at
the same seed.

### Training settings

For token n-gram memory on the PyTorch engine, Lab defaults to **sparse row-wise
Adagrad** (`optimizer.memory_table_optimizer: sparse_row_adagrad`) for both
`adamw` and `muon_adamw`:

- Only `torch.unique()` touched row IDs per step receive gradients and updates
  (zero dense `.grad` tensor and zero dense AdamW/Muon moment tensors for tables).
- Weights are stored in `bf16` (or `fp8_e4m3_rowscale` on NVMe) with one FP32
  scalar `row_sum_sq` per row and deterministic stochastic rounding back to `bf16`.
- `optimizer.memory_table_lr_multiplier` defaults to `5.0` and
  `optimizer.memory_table_weight_decay` defaults to `0.0` (matching paper
  Sec. 4.1, Table 5) unless explicitly overridden. Setting
  `memory_table_lr_multiplier: 0.0` (and `sparse_lr_multiplier: 0.0` on
  `ultramem_v2` layers) freezes sparse value tables cleanly during post-training
  and preference tuning, leaving `tiered_nvme` Engram `O_DIRECT` files read-only.

Set `optimizer.memory_table_optimizer: adamw` to opt into dense gradients and
dense AdamW state on `memory_storage: device` (at `memory_table_lr_multiplier: 1.0`
by default).

### Tiered NVMe offloading (`memory_storage: tiered_nvme`)

For very large Engram tables (up to 40B+ parameters) on workstations with tight
host RAM limits (for example `MemoryMax=84G`, `MemorySwapMax=0`, and 4x
`ZE_AFFINITY_MASK`-isolated XPU ranks), set `model.memory_storage: tiered_nvme`:

- **`memory_nvme_dir`:** scratch directory for the backing `weights.bin` and
  `adagrad.bin` files. Tables start lazily initialized via a 1-bit-per-row bitmap
  (62.5 MiB for 500M rows = 40B params) so startup is instant and zero device
  VRAM is spent on tables, gradients, or optimizer moments.
- **`memory_storage_dtype`:** `bf16` (default, 2 bytes/param on NVMe) or
  `fp8_e4m3_rowscale` (`float8_e4m3fn` bytes plus one `bf16` scale per row,
  halving 40B weights to ~40 GiB on NVMe).
- **`memory_io_mode`:** `o_direct` (default, 4 KiB-aligned `posix_memalign`
  `pread`/`pwrite` bypassing the Linux page cache, with automatic
  `POSIX_FADV_DONTNEED` eviction on filesystems such as `tmpfs` that refuse
  `O_DIRECT`), or `madvise` (reads through a read-only file mapping and
  drops mapped process pages with `MADV_DONTNEED` where supported).
  `madvise` does not evict those pages from the Linux file cache; the kernel
  may retain or reclaim them. Account for this separately from the bounded
  Engram hot-cache allocation when planning host memory headroom.
- **`memory_hot_cache_gib`:** strict host RAM budget (default `16.0` GiB) for the
  single Rank-0 **Zipfian Hot Cache** shared across all ranks (secondary ranks
  allocate zero hot-cache RAM). Point `memory_hot_cache_sizing_path` at a sealed
  `sizing.json` from `klab data engram-sizing --output sizing.json` to pin the
  highest-traffic rows directly in host RAM.
- **`memory_prefetch_lookahead`:** `true` (default) computes XOR-prime hashes and
  deduplicated unique `[U, memory_dim]` rows for upcoming microbatches on CPU
  background threads while devices execute current microbatches, transferring only
  the compact unique rows and inverse index map over async H2D/D2H streams.
- **`memory_prefetch_workers`:** `0` (default) auto-scales the CPU worker pool
  when prefetching multi-microbatch steps (up to 8 threads on multi-core hosts);
  set an explicit positive integer (`1..64`, for example `8` on a 24-core
  Threadripper) to pin exact worker concurrency across all sharded ranks.
- **Incremental NVMe checkpointing:** checkpoints write only touched rows from
  the NVMe backing files directly into `engram_nvme_snapshot/` in <=32 MiB
  chunks with SHA-256 verification and bit-exact `--resume`, without copying the
  full table into host RAM.

`klab inspect` and `klab preflight --engram-sizing` account for zero device table
bytes, the exact NVMe footprint (`engram_nvme_bytes`), and the strictly bounded
host hot-cache + bitmap footprint (`host_engram_cache_bytes`), checking NVMe
disk headroom and host RAM before training starts.

Tiered runs log cumulative, store-lifetime counters under `engram_nvme/`:

- `hot_cache_evictions` counts resident rows actually displaced. A new row
  superseded before its cache copy in an oversized fetch is a miss, not an
  eviction. `hot_cache_dirty_evictions` is the dirty subset.
- The current optimizer writes through asynchronously. Production does not
  mark cache slots dirty, so `hot_cache_dirty_evictions` and
  `dirty_cache_writeback_rows` stay zero today; these counters cover the
  defensive dirty eviction and flush paths.
- `writeback_rows` sums `dirty_cache_writeback_rows` and
  `optimizer_writeback_rows` (including optimizer updates to uncached rows).
  In current runs only the latter contributes. A row counts once per
  completed write of both its weight and Adagrad accumulator. Sampling
  does not wait for queued writes: use a multi-step window rather than
  interpreting a flat per-step sample as no writes. The metric does not
  guarantee power-loss durability.
- Snapshot creation and restore do not count as row writebacks. A read-only
  lookup may evict a clean resident but does not write a row back. Counters
  start at zero when a new store opens; they are not checkpointed. These are
  logical row counts, not physical SSD writes, and do not measure latency.

### Add memory to a trained dense model

```sh
klab train target.yaml --promote "$CHECKPOINT_GENERATION" \
  --add-ngram-memory --run-id with-memory
```

Lab verifies the source checkpoint, requires the same tokenizer, backbone and
attention, copies the trunk weights, initializes the new tables and sets the
memory output projections to zero. The child starts with exactly the source
model's outputs and learns to use the memory from there. It gets a fresh
optimizer, schedule and counters, and records its parent. Resume it later with
`--resume` as usual.

To also lengthen the context, add `--extend-context` and set `model.max_seq_len`
and `training.seq_len` in the target. Only the context may change; RoPE keeps
its base and frequencies, so the longer context still has to be trained.

To train only the memory, list every memory tensor (by full name) in
`training.trainable_parameters`, including each output projection.

### Diagnostics

Logged updates retain the existing site and aggregate Engram metrics. Opt in
with `logging.engram_stream_diagnostics: true` to see the dashboard's
**Engram memory → Per-stream lookup and retrieval** table. It identifies
token n-gram streams by site, order and zero-based hash head. A multi-site key
looks like `engram/port/4/stream/order_2/head_1/lookup_count`; a single site
uses `engram/stream/…`. Export is bounded to the first 8 streams per site and
16 across the model in configured order.

Each stream reports lookups, distinct rows, repeated reads (including
identical keys), reuse, utilization, busiest-row fraction and retrieved row
norm. This norm measures the raw lookup before the shared projection. The
gate and projected residual remain site-level. Byte-addressed memory has no
token stream breakdown. Missing readings, including older runs, are
unavailable rather than zero. Reuse is not evidence that memory helps.

Export reuses detached counters. Additional aggregation and logging occur
only when enabled. Measure throughput on the target accelerator before
enabling this option for a large run.

## Size the tables

A playbook for token n-gram memory. Each recommendation names its basis:
**paper** (the Engram paper, arXiv 2601.07372, and DeepSeek's reference demo),
**measured** (`klab data engram-sizing` on real tokens) or **unmeasured** (a
judgment nothing has tested here).

**When to use it.** Memory pays on text with repeated local patterns and
facts: the paper's gains concentrate on knowledge and reasoning benchmarks, and
suppressing the module at inference collapses factual recall to 29-44% of the
original (paper, Sec. 6.3). It adds parameters, not per-token compute, so the
cost is mainly training memory and optimizer traffic. For a small
model on narrow data, `klab try` the arm with `model.memory: none` first.

**Defaults and why.**

| Setting | Recommended | Basis |
| --- | --- | --- |
| `memory_ngram_orders` | `[2, 3]`; 4-grams are slightly worse at a fixed budget | paper Sec. 6.2 |
| `memory_hash_heads` | paper: 8. At fixed total rows, more heads collide more (proxy text, order 3: one head of 2.1M rows clobbers 26% of occurrences; two of 1M, 32%; four of 0.5M, 41%), so add heads only with their own full-size tables | paper Sec. 2.2 for 8; measured for the trade |
| `memory_variant`, `memory_conv_kernel_size` | `context_key`, `4` (gate on the hidden state, dilated causal convolution) | paper Sec. 2.3-2.4, Table 5 |
| `memory_block_indices` | an early block, then a mid-depth one; one module is within 0.002 validation loss of two at the same memory budget (1.770 against 1.768, split by lowering the dimension) | paper Sec. 6.2 |
| `optimizer.memory_table_lr_multiplier`, `memory_table_weight_decay` | `5`, `0` | paper Sec. 4.1, Table 5 |
| `memory_padding_token_id` | a special token that never occurs in text, such as EOS | paper demo `pad_id`; unmeasured here |
| `memory_dim` | paper: 80 per stream (1280 over 16 streams); 64 is unmeasured | paper Table 5 |
| rows per stream | at least 17.5 per vocabulary entry; size by measurement below | paper Table 5; measured |

**What to measure first.** Table size is the setting that decides whether the
memory can hold anything. The paper trains 2,262,400 rows per stream for a
129,280-token vocabulary (Engram-27B) and 7,239,680 for Engram-40B, and loss
falls as a power law in rows up to 10 million per table (Sec. 3.2). It reports
no collision rates and no table-size ablation beyond that. A third-order
n-gram space over billions of tokens is far larger than any table, so most
rows hold many n-grams; what matters is how much of the traffic a row's
dominant n-grams carry. `klab inspect` prints a note when tables are small for
the vocabulary and says what it cannot know.

```sh
klab data engram-sizing "$PREPARED" --config model.yaml --target-tokens 12000000000
```

Add `--output sizing.json` to keep the sealed result. It names the prepared
data's manifest digest, the configured table sizes, and the top Zipfian row IDs
per configured head (`--hot-rows-limit`, default 4,096), so
[`klab preflight --engram-sizing`](pretraining-preflight.md) can verify the
tables and `model.memory_hot_cache_sizing_path` can pre-populate the
`tiered_nvme` Zipfian Hot Cache.

The command hashes a sample of the tokens (`--max-tokens`, default 33.5
million, about 40 bytes per token of memory) with the exact functions the model
uses. `PREPARED` is a prepared root (`train.npy`), a token store directory, a
`.npy` file or a raw int32 file. For each site and order it reports:

- distinct n-grams, singletons, top-k mass, the Zipf slope and a Heaps' law
  projection to `--target-tokens`;
- per candidate rows per head (`--sizes`, default powers of two from 16,384 to
  16,777,216): occupancy, the share of occurrences that **share** a row with
  another n-gram next to the random-hash expectation, and the share
  **clobbered**, where other n-grams carry over half of the row's traffic,
  on one head and on every head;
- the parameter cost of the smallest size meeting `--max-clobbered` (default
  25% of occurrences clobbered on all heads) and a `memory_table_sizes` list
  to paste into the config.

Reading it: nearly all occurrences share a row at any affordable size, so
"shared" alone is not informative; clobbered is. Measured shared fractions
match the random-hash expectation, so the hash behaves as designed. Heads
decorrelate less than independence predicts, because rare n-grams lose on every
head. Frequent n-grams, which carry the learnable signal, are what a larger
table protects. The default 25% is a starting point, not a measured optimum:
the paper shows larger is monotonically better, so the real limit is the
budget.

**Budget.** Tables are `rows x memory_dim` parameters per stream. Under the
default `sparse_row_adagrad` on `memory_storage: device`, tables take
`2 bytes/param` in `bf16` plus `4 bytes/row` for FP32 `row_sum_sq` and zero
dense gradient or AdamW moment bytes (~0.12 GiB per million rows at
`memory_dim: 64`). Under `memory_storage: tiered_nvme`, device VRAM cost is zero
and NVMe footprint is `2 bytes/param + 4 bytes/row` (`bf16`) or
`1 byte/param + 6 bytes/row` (`fp8_e4m3_rowscale`), with host RAM capped by
`memory_hot_cache_gib`. Opting into dense `optimizer.memory_table_optimizer: adamw`
uses about 16 bytes per parameter in fp32 (~1 GiB per million rows at
`memory_dim: 64`). Use `klab inspect` for the whole config.

**Failure modes.**

- Tables near the vocabulary size: most of every row's traffic belongs to other
  n-grams (on 32k-vocabulary proxy text, 65,537 rows clobber 73% of order-3
  occurrences). Whether that costs quality is unmeasured; compare against
  `model.memory: none` with `klab try`.
- Sizing from one corpus and training on another, or from a prefix of an
  ordered corpus: the command samples blocks across the whole input; pass the
  tokens you will train on.
- A padding ID that is a real token merges sequence starts with that token's
  n-grams; training windows restart at `training.seq_len`, which the command
  honors from `--config`.
- Equal primes within a site are refused; use `memory_table_sizes` as printed.
- Tokenizer folding (`klab tokenizer memory-map`) reduces the effective
  vocabulary by 23% for a 128k tokenizer (paper Sec. 2.2); its effect at 32k is
  unmeasured. The paper reports it among the components whose removal costs most.

The sample is a lower bound on collisions for a larger corpus: rerun on the real
tokens, and with half `--max-tokens` to see whether the clobbered share still
moves.

## Byte memory

`model.memory: byte` addresses the table by raw UTF-8 bytes rather than token
IDs. It has a single stream, no key projection and a plain linear gate on the
hidden state. Data preparation writes one address per token beside the token arrays; each
hashes the bytes up to that token's exact byte boundary. Text is not normalized,
case-folded or escaped. EOS gets address zero. When a character spans several
tokens, each token contributes only the bytes it actually covers, and
generation computes addresses the same way.

The hash is a polynomial over 257, so `memory_table_size` must not be a
multiple of 257. Equal byte spans produce equal addresses regardless of how a
tokenizer splits them.

## Learn the mechanism

`klab learn describe lexical-engram` and `byte-engram` walk through each part
with tensor shapes; see
[architecture](architecture.md#explore-a-mechanism-before-training). To use
n-gram repeats to speed up generation instead, see
[speculative decoding](speculative-decoding.md).
