# Memory

`klab inspect CONFIG` estimates training memory before anything runs, and
training measures it every update. This page covers both and the settings that
trade memory for time.

## The estimate

`inspect` reports disjoint categories, so nothing is counted twice:

- **Resident weights:** every parameter, including inactive experts and frozen
  memory tables. Tied embeddings count once. Four bytes per parameter in FP32,
  or two bytes per parameter with `runtime.master_weight_dtype: bf16_sr`.
  Sharded `ultramem_v2` PKM value tables always count `rows_per_rank * value_dim * 2`
  bytes per device in `bf16`, with zero dense gradient bytes and
  `rows_per_rank * 4` bytes per device for local FP32 sparse row-wise Adagrad
  (`row_sum_sq`). On-device sparse Engram tables (`memory_storage: device` with
  default `sparse_row_adagrad`) count `rows * memory_dim * 2` bytes in `bf16`
  plus `rows * 4` bytes for FP32 `row_sum_sq` and zero dense gradient or
  AdamW/Muon moment bytes. Offloaded `memory_storage: tiered_nvme` Engram tables
  charge zero device weight, gradient, or optimizer bytes and instead report
  `nvme_engram_bytes` on disk and `host_engram_cache_bytes` (capped at
  `memory_hot_cache_gib` plus the 1-bit-per-row init bitmap on Rank 0) in host
  RAM.
- **Runtime buffers:** RoPE caches and token-memory maps.
- **Gradients:** FP32 for trainable parameters, or bf16 with `runtime.gradient_dtype: bf16`.
- **Optimizer state:** AdamW's two moments (FP32, or bf16 with `optimizer.state_dtype: bf16`), Muon+AdamW's single momentum buffer on 2D hidden linear matrices plus AdamW's two moments on the rest, or Adafactor's factors (below).
- **Retained activations:** tensors kept for backward, including logits and
  memory values.
- **Attention working tensors**, sized by how many keys each query scores: two
  windows for `sliding_window`; the local window plus selected blocks for
  `local_selected`; nothing for `sdpa` dense or latent attention on CUDA and XPU
  (confirm with the [attention memory probe](#attention-memory-probe)); a full $T^2$ allowance otherwise.
- **Temporary workspace:** an allowance for allocator, kernels and logits.
- **Headroom:** 15% of the subtotal, for uncertainty.

Weights are counted in FP32 even with BF16 autocast, and so are gradients and optimizer state unless the reduced-precision options below are set. Activation
assumptions are conservative. When a matching run has measured a higher peak,
calibration raises the estimate; it never lowers it.

### Attention memory probe

The estimate charges no $T^2$ scores for `attention.implementation: sdpa` on CUDA
and XPU because a fused kernel does not keep them. Check that on the device:

```sh
klab runtime attention CONFIG --runtime RUNTIME_ID --json
```

`score_memory` runs the causal `scaled_dot_product_attention` call training makes,
with the config's micro-batch, heads, head dimension and compute dtype, forward
and backward at 1,024, 2,048 and 4,096 tokens and at `training.seq_len`. It
records the peak device memory above the inputs and compares it with one
`[T, T]` score matrix. Extra memory that grows with $T^2$ (an exponent above 1.5
between the shortest and longest length) means the kernel keeps scores, and
`estimate_assumption` is `contradicted`; growth with $T$ means `confirmed`. A
score matrix larger than a quarter of the free device memory is skipped, and a
device without a peak counter (CPU, MPS) reports `UNMEASURED`. `klab stage` runs
the same probe on CUDA and XPU and warns when the estimate is contradicted.
`selected_backend` names the SDPA kernel the profiler saw.

On one Arc Pro B70 (torch 2.15.0+xpu, bf16, batch 1, 24 heads of width 64,
causal), SDPA selected `FLASH_ATTENTION`: peak memory above q, k and v was 33 MiB
at 1,024 tokens, 66 MiB at 2,048 and 133 MiB at 4,096 (0.17 of a score matrix at
4,096 and falling), so the assumption holds. Forcing `MATH` kept 6.1 score
matrices at every length and was reported as contradicted. The memory-efficient
and `OVERRIDEABLE` backends are unavailable there.

## The capacity it is compared with

`runtime.memory.max_device_memory_fraction` sets one ceiling. CPU uses the
lesser of that fraction of total RAM and the RAM available now. CUDA, ROCm and
XPU use the lesser of the fraction of device memory and the free amount. MPS and
Metal share memory with the host, so their ceiling comes from the recommended
working set and available system RAM; host and device memory are never added
together. If a reading is unavailable the fit is `UNKNOWN`.

`runtime.memory.budget_bytes` sets an artificial lower ceiling, useful for
planning.

`runtime.memory.estimate_policy` is `enforce` by default: a config whose
estimate exceeds the ceiling is refused. With `observe`, `train` and `stage`
warn and continue unchanged, including above `budget_bytes`; real allocation
failures still stop the run.

## See what each lever buys

```sh
klab inspect CONFIG --explain
```

For this config, `--explain` applies each lever alone and re-estimates it, so the
change in peak and in each category is the difference between two estimates, not
a general rule. The levers are micro-batch size 1 (with gradient accumulation
raised to keep the batch), activation recomputation, the chunked output head,
optimizer state offload and Adafactor. A lever that is already on or does not
apply says why. Adafactor changes results (a new experiment) and is marked so.
After the per-lever lines, the levers that leave results unchanged are stacked in
order, and the running peak shows where a combination lands. `--json` adds the
same data as `memory_levers`. The proposal below is built from the same lever
definitions, so a lever shown here is a lever `--write-proposal` can apply.

For a 1.05B-parameter, 4,096-token, bf16 model at micro-batch 1 the baseline
estimate is 35.1 GiB; recomputation alone is 23.5 GiB, the chunked head 33.9,
optimizer offload 25.7 and Adafactor 25.3. Stacked, recomputation, head chunking
and offload reach 13.0 GiB, with 7.8 GiB of optimizer state in host memory.

## Make it fit

`inspect` can propose a config that fits, written beside the original without
changing it:

```sh
klab inspect configs/runtime_smoke_cpu.yaml --write-proposal "$WORK/runtime-proposal.yaml"
```

The decision report lists each candidate change and its estimated peak. Use the
proposal only by passing it to a later command. Every option below is an
explicit config change.

### Shard the model

With several devices listed in `runtime.device_index` and
`runtime.secondary_device_indices`, `runtime.parallel.mode` splits what each
device holds ([modes and checkpoints](training.md#shard-the-model-across-the-devices)).
The update is the same as on one device up to summation order, so sharding is
the first thing to try when weights, gradients and optimizer state do not fit:
`inspect` prints each mode's per-device figures side by side.

```text
Per device by runtime.parallel.mode (4 devices)
  replicated: weights 3.90, gradients 3.90, optimizer 7.79, gather 0.00, ...
  zero1: weights 4.87, gradients 4.87, optimizer 1.95, gather 0.00, ...
  zero2: weights 4.87, gradients 1.92, optimizer 1.95, gather 0.00, ...
  fsdp: weights 0.97, gradients 1.92, optimizer 1.95, gather 0.94, ...
```

Figures are GiB per device for a 1.05B-parameter model on four devices
(`--json` has the same as `parallel_modes`). `replicated` is the primary
device, which alone holds the optimizer. A mode the config cannot use is listed
with its reason.

- `zero1` shards the optimizer state; the parameters stay whole and gain
  a sharded master copy, so weights are 1.25x.
- `zero2` also shards the gradients; the estimate keeps whole the gradients of
  the embedding group and of the two groups in flight.
- `fsdp` also shards the parameters. The `gather_transient_bytes` is the
  parameters held whole at once: the embedding, norm and output head, plus the
  block or token memory being computed and the next one.

Activations are not sharded: they are per device, per microbatch, so
recomputation and the chunked output head still apply on top. Gathers are in
FP32 like the master weights. With `--write-proposal`, a config that does not
fit and lists several devices is offered `zero1`, then `zero2`, then `fsdp`,
each as a recorded decision, before any change to the batch or to recomputation.

### Gradient accumulation

```yaml
training:
  micro_batch_size: 1
  gradient_accumulation: 4
```

An update runs `gradient_accumulation` microbatches, summing their losses and
dividing by the update's total valid targets, then clips, sets the learning rate
and steps once. The effective batch is `micro_batch_size × gradient_accumulation`
examples; a final window cut short by the budget uses its real target count.
Smaller microbatches reduce activation memory at the cost of more passes per
update. Accumulation does not reduce weights, gradients or optimizer state.

With FP16, an overflow restores the window's state, lowers the loss scale and
retries the same data; three overflows in a row fail the run.

Mixture-of-experts load balancing is computed per microbatch, not over the whole
update.

### Chunked output head

```yaml
runtime:
  output_head_chunk_tokens: 2048
```

The output head turns every position's hidden state into one logit per
vocabulary entry, so a microbatch of `T` tokens holds `T × vocab_size` logits,
their FP32 copy and their gradient: several GiB once `T` reaches tens of
thousands. With this setting the head projects and scores that many positions
at a time, drops each chunk's logits after its loss and rebuilds them during
backward. The loss and gradients are the same up to summation order; the head
is computed twice. Validation uses the same chunks. It applies to the default
next-token objective on the PyTorch engine, on one device or several, and
cannot be combined with `compile_output_head_loss`; a proposal that chunks the head
turns that setting off.

On one Arc Pro B70 (bf16, activation recomputation on), a 730M-parameter model
with a 32,768-entry vocabulary and one 32,768-token row ran out of device memory
while building its logits; with 2,048-token chunks the first update completed at
a 26.9 GiB peak, too close to the card to train on. Adding
`strategy: transformer_block_and_attention` and `optimizer.state_offload` brought
the same row to an 18.7 GiB reserved peak over 20 steady updates (see below).

### Activation recomputation

```yaml
runtime:
  memory:
    activation_checkpointing:
      enabled: true
      strategy: transformer_block
      every_n_layers: 1
```

Each checkpointed decoder block keeps only its input during forward and runs
again during backward. Setting `every_n_layers: 2` (or higher) selectively
checkpoints every $N$-th block—halving recomputation FLOPs when partial
activation savings already fit the device memory ceiling. This cuts retained
activations for extra compute; it does not reduce weights, gradients or
optimizer state. `recompute/block_call_ratio` counts the extra block calls. MLX
supports `enabled: true` too.

`strategy: ffn_only` leaves each block's attention sub-block outside
`torch.utils.checkpoint` and wraps only its feed-forward sub-block (`SwiGLU`,
MoE, or external FFN component) in `checkpoint(..., use_reentrant=False)`. This
allows `attention.implementation: flex` together with
`runtime.compile_transformer_blocks: true` (avoiding `pytorch/pytorch#166926`)
while still discarding per-layer FFN intermediates. The estimate keeps attention
activations and attention working tensors across all layers and charges only one
block's FFN activations.

`strategy: transformer_block_and_attention` also recomputes `local_selected`
attention inside each block one chunk of query blocks at a time. Without it a
block's recomputation holds every chunk's gathered keys, mask and scores at once
for its backward: about 13 GiB for one layer of a 32,768-token row at width
1,536 with 24 heads, against 2.7 GiB with it. The result is the same; attention
runs forward once more, about 30% more attention time. Other attention kinds
recompute per block only. The estimate charges such a layer one chunk of scores
and gathered keys.

Measured on one Arc Pro B70 (31.89 GiB), bf16, a 730M-parameter `local_selected`
model, one row per microbatch, peak reserved device memory and the median
targets/s from the fourth update on:

| Row | Settings | Peak | Targets/s |
| --- | --- | --- | --- |
| 8,192 | `transformer_block` | 15.7 GiB | 1,679 |
| 8,192 | `transformer_block_and_attention` | 14.0 GiB | 1,387 |
| 32,768 | `transformer_block`, `state_offload` | 28.5 GiB, then the spill guard stopped update 2 | |
| 32,768 | `transformer_block_and_attention` | 25.9 GiB | 1,295 |
| 32,768 | `transformer_block_and_attention`, `state_offload` | 18.7 GiB | 1,286 (20 updates) |

Recomputation combines with `runtime.compile_transformer_blocks`: each block is
compiled once and the compiled block is what backward reruns. Lab builds the
RoPE tables to `model.max_seq_len` before compiling, so the forward and its
recomputation use the same graph. The two settings answer different questions
(speed and memory), so neither excludes the other; activation offload is the one
setting block compilation still refuses. A block's diagnostic side effects stay
outside the compiled function.

Measured on one Arc Pro B70, bf16 autocast, SDPA attention, hidden width 1,536
with 24 heads, FFN width 4,096, vocabulary 32,768, one 4,096-token row per
update, AdamW, steady updates after three warm-up updates:

| Layers | Settings | Peak allocated | Tokens/s |
| --- | --- | --- | --- |
| 12 | none | 10.80 GiB | 11,832 |
| 12 | `transformer_block` | 7.53 GiB | 9,942 |
| 12 | `compile_transformer_blocks` | 9.30 GiB | 15,450 |
| 12 | both | 7.53 GiB | 13,127 |
| 6 | none | 6.63 GiB | 21,662 |
| 6 | `transformer_block` | 4.51 GiB | 18,503 |
| 6 | `compile_transformer_blocks` | 5.88 GiB | 27,968 |
| 6 | both | 4.51 GiB | 22,358 |

Compiling the recomputed block recovers about a third of the speed that
recomputation costs and keeps the whole memory saving.

### Activation offload

```yaml
runtime:
  memory:
    activation_offload:
      enabled: true
```

On a PyTorch accelerator, tensors saved for backward are copied to host memory
after forward and back before backward. Parameters and buffers stay on the
device. Copies are synchronous; their time is part of the update time and is
reported as `offload/transfer_seconds` and `offload/transfer_fraction`, with
`offload/bytes_to_cpu`, `bytes_to_device` and `peak_host_bytes`.

Before training, Lab checks that available host RAM covers the offloaded
activations plus checkpoint staging with a 15% margin. On MPS, host and device
share memory, so offload saves no capacity. Activation offload does not move
parameters or optimizer state; optimizer state has its own setting, below.

### Optimizer state offload

```yaml
optimizer:
  state_offload: true
```

On the PyTorch engine, AdamW's two moments (or Adafactor's factors) wait in
host memory between updates, pinned on CUDA and XPU. The optimizer step streams
them to the device one bucket of parameters at a time (128 MiB of parameters, or
one larger tensor alone), runs PyTorch's own single-tensor update on that bucket
and copies the state back. The update is the same arithmetic, so a run with
offload matches one without, and checkpoints save and resume the state the same
way. It costs one round trip of the state per update over the host link. MLX
refuses it. On CPU it changes nothing.

The estimate charges the device one bucket of state instead of all of it and
reports the full state as `host_optimizer_bytes`. Before training, Lab checks
that available host RAM covers that state plus checkpoint staging with a 15%
margin, as for activation offload. On an accelerator, `runtime.memory.policy:
max_fit` proposes it before any change of optimizer.

### Adafactor

`optimizer.name: adafactor` keeps one second-moment factor per row and per
column of each matrix (plus a full second moment for vectors) instead of AdamW's
two full moments. The estimate uses the actual factor shapes. Its learning rate
is a relative step-size cap, not an AdamW learning rate, so switching optimizer
is a new experiment.

### Reduced-precision storage

```yaml
runtime:
  master_weight_dtype: bf16_sr
  gradient_dtype: bf16
optimizer:
  state_dtype: bf16
```

Every optimizer update is computed in FP32 registers. Three options narrow what
waits in memory between operations, saving 2 bytes per parameter each:

- `runtime.master_weight_dtype: bf16_sr` stores resident and master parameters
  in bfloat16 (2 bytes/param instead of 4) under `replicated`, `zero1`, or
  `zero2` with AdamW or Muon+AdamW. Each parameter's update runs in FP32
  registers and writes back with seeded stochastic rounding keyed by
  `(seed, step, param_id)`, keeping interrupted `--resume` runs bit-identical.
  It is recorded in `resource_decisions` and allowed in proposals via
  `runtime.memory.allowed_low_precision: [bf16_master_weights]`.
- `runtime.gradient_dtype: bf16` keeps each parameter's gradient in a persistent
  bf16 buffer. Autograd's FP32 gradient for one parameter is folded into its
  buffer by a hook and freed, so only one parameter's FP32 gradient exists at a
  time. Gradient accumulation adds into the buffer; clipping takes the norm in
  FP32. It needs AdamW or Muon+AdamW, no fp16 loss scaling and no
  `secondary_device_indices`.
- `optimizer.state_dtype: bf16` keeps AdamW's two moments (and Muon's momentum
  buffer under `muon_adamw`) in bf16. It works with `optimizer.state_offload`
  and with `zero1`/`zero2`.

All three narrow by stochastic rounding: a value rounds up with the probability of
the discarded fraction, so the stored value is unbiased and a step smaller than
bf16's spacing still moves it on average, where round-to-nearest drops it every
time. The random bits come from a generator seeded by `seed`, the update
number and parameter stream, so a resumed run rounds exactly as an uninterrupted
one; the tests check that resume reproduces the model and optimizer state bit
for bit. A checkpoint stores weights in bf16 when `bf16_sr` is active and stores
moments in bf16 when `state_dtype: bf16` is active. With FP32 storage the
optimizer reproduces `torch.optim.AdamW`.

These options change results, so they are new experiments; the FP32 default is the
baseline to compare with. A one-layer, 16-wide model on synthetic text (600
updates, 2 x 16 tokens times 4 accumulated microbatches, CPU, three seeds) ended
at a mean training loss over the last 50 updates of 0.610 with FP32 storage,
0.598 with bf16 moments, 0.598 with bf16 gradients and 0.601 with both; the
seeds themselves spread by 0.03.

The estimate charges the narrowed bytes exactly (`resident_weights`, `gradients`
and `optimizer` categories) and keeps `workspace` and `headroom` as percentages
of the smaller totals. A proposal uses an option only when
`runtime.memory.allowed_low_precision` lists it (`bf16_master_weights`,
`bf16_gradients`, `bf16_optimizer_state`), under `policy: max_fit`, and records
it as scientifically significant. `klab inspect --explain` shows all three.

Measured on one Arc Pro B70, bf16 autocast, 12 layers (390M parameters) of width
1,536, a 4,096-token row, 4 accumulated microbatches, activation recomputation,
steady updates:

| Storage | Resident after an update | Peak allocated | Seconds per update |
| --- | --- | --- | --- |
| FP32 gradients and moments | 5.83 GiB | 8.14 GiB | 1.49 |
| bf16 moments | 4.37 GiB | 6.69 GiB | 1.54 |
| bf16 gradients | 5.10 GiB | 7.42 GiB | 1.64 |
| both | 3.65 GiB | 5.97 GiB | 1.69 |

The peak fell by exactly the bytes narrowed (1.45 GiB for moments, 0.73 GiB for
gradients), at 4% to 14% more time per update. 8-bit optimizer state is not
offered because it needs a quantization library Lab does not depend on and that
has no XPU build.

## Measured memory

Each update samples memory at its start, after forward, after backward, after
the optimizer step and at its end:

- `memory/process_rss_bytes`, `memory/process_peak_rss_bytes`
- `memory/device_allocated_bytes`, `memory/device_reserved_bytes`
- `memory/device_peak_allocated_bytes`, `memory/device_peak_reserved_bytes`
  (where the backend's peak counter can be reset each update)
- `memory/driver_allocated_bytes` and `memory/device_sampled_peak_bytes` on MPS;
  the sampled peak is a lower bound

MLX reports active, peak and cache memory. Unavailable readings are omitted,
never written as zero.

## Spill guard

```yaml
runtime:
  memory:
    spill_guard:
      enabled: true
      host_drop_fraction: 0.5
```

A run whose memory outgrows the device may not fail; on some drivers it slows to
a stop. The spill guard stops it instead. Before every decoder block (including
its recomputation during backward) and at each sample above, it reads the same
counters and fails the update when:

- device memory in use (allocated, reserved or their peaks; the driver
  allocation on MPS) exceeds `max_device_memory_fraction` of the device total
  (of the recommended working set on MPS and Metal), or
- host available memory falls by more than `host_drop_fraction` of what was
  available after the first update.

On CUDA, ROCm and XPU the PyTorch caching allocator is also capped at
`max_device_memory_fraction` of the device, so an allocation past it fails at
once instead of waiting on the driver; that failure carries the same reason.
Near a full card the Intel driver can stall inside one kernel for minutes before
the next check runs, which is why the cap matters there.

The run then finishes as `failed` with a reason beginning `device memory spill:`
that names the reading and the setting. No checkpoint is written for the
interrupted update; earlier checkpoints stay resumable. The guard reads counters
only and never synchronizes the device. It watches the primary device only.

On a host with several Intel Arc cards, a process that can see more than one
card holds each device allocation in host memory as well (`drm-resident-gtt` in
the process's DRM `fdinfo`): 8 GiB on one B70 took 8.2 GiB of host RAM with both
cards visible and 0.2 GiB with one. Lab therefore confines every XPU training
process to its own card (see [several GPUs](training.md#several-gpus-on-one-host)).
The host reading is still compared with its value after the first update, not
before training.

A generation key/value cache belongs to inference only; it has no part in
training memory.
