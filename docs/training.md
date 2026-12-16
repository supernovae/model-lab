# Training

`klab train CONFIG --run-id NAME` trains one config on one host. It prepares
data if needed, validates at step zero, at the configured cadence and at the
end, writes verified checkpoints and records metrics and events in the run
store: the config's `logging.root_dir`, or `--runs-dir` when given. Commands that
read runs (`eval`, `chat`, `generate`, `report --kind run`, `dashboard`) default
to `$KLAB_WORK_DIR/runs`.

Data is packed as token IDs with one EOS after each document, cut into blocks of
`training.seq_len` and shuffled. A block can span documents; EOS separates them
but does not mask attention. For whole-document training see
[document batching](document-batching.md). Training budgets count supervised
next-token targets.

## Where it runs

`runtime.backend` is `cpu`, `mps`, `cuda`, `rocm`, `xpu` or `auto` with the
PyTorch engine (`auto` picks an available device and never falls back silently),
or `runtime.engine: mlx` with `backend: metal`. Accelerator commands select a
registered interpreter with `--runtime ID`; see [runtime](runtime.md).

For bitwise repeatable CPU runs, keep `training.deterministic: true` (the
default). Accelerators run the same lifecycle but are not bitwise identical to
CPU.

## Prepare before you hold an accelerator

`klab train` tokenizes a missing data cache itself, which for a large corpus can
take a long time while a GPU waits. Prepare first on CPU, then make training
refuse to prepare:

```sh
klab data prepare RUN.yaml
klab train RUN.yaml --run-id RUN --require-prepared
```

With `--require-prepared`, a missing cache fails immediately and names the
`data prepare` command to run.

A fresh run on a token mixture (a pretraining run) also needs
`--preflight REPORT`, the sealed report from `klab preflight`, or
`--preflight waive:REASON`, which is recorded in the run manifest. See
[pretraining preflight](pretraining-preflight.md).

## Smoke runs

```sh
klab train configs/smoke_cpu.yaml --run-id dense-smoke
klab train configs/smoke_moe_cpu.yaml --run-id moe-smoke
klab train configs/smoke_sparse_cpu.yaml --run-id sparse-smoke
klab train configs/smoke_combined_cpu.yaml --run-id combined-smoke
klab train configs/smoke_muon_bf16sr_cpu.yaml --run-id muon-bf16sr-smoke
```

A smoke run checks the path through training, checkpointing, evaluation and
metrics. It says nothing about quality.

## Numerical INT8 training reference

Declare the weight representation explicitly:

```yaml
runtime:
  engine: pytorch
  backend: cpu  # or one supported accelerator, with its registered runtime
  precision: bf16
  int8_training:
    storage: direct  # or master
    group_size: 64
checkpoint:
  background: false
optimizer:
  name: adamw
```

The reference quantizes the dense decoder attention and feed-forward projection
weights, not embeddings, normalization or output head. Each row has symmetric
signed INT8 groups and one FP32 absmax scale per group, including a shorter
final group. Both storage modes start on the same nearest-rounded view and use
fresh scales and seeded stochastic writeback after each optimizer update.
`direct` only retains codes, scales and ordinary FP32 optimizer moments for
quantized parameters between updates. `master` also retains FP32 weights and
applies the gradients from the INT8 view to those weights.

Both modes materialize temporary FP32 projection inputs to the usual BF16
autocast kernels and use the native AdamW optimizer. This controls the numerical
comparison, not peak-memory optimization or native INT8 compute speed. Keep
eager execution, one device, plain next-token loss, FP32 gradients/moments, and
synchronous checkpointing. Other modes are rejected rather than silently
degrading. Omit `int8_training` for a normal FP32-master BF16 baseline.

Native checkpoints verify the packed projection inventory and retain codes and
scales, not a dequantized duplicate. Weights-only evaluation loads the stored
view in the original model. Normal same-runtime resume restores the original
packed state, update count, and moment values before the next stochastic update.
Intended subgrid updates, clipping, and changes due to codes, scales and both
combined are recorded at the logging cadence; a stable code does not imply
a stable real-valued weight when scales move.

## Keep accelerators busy

An accelerator idles whenever the trainer waits on something other than an
update. [`configs/accelerator_scale.yaml`](../configs/accelerator_scale.yaml)
sets all of the following and is the starting point for a long run.

| Setting | Effect |
| --- | --- |
| `checkpoint.background` (default `true`) | Checkpoints are copied to host memory, then written, hashed and verified off the training thread. Training waits only for the copy. |
| `checkpoint.every_tokens`, `every_minutes` | Checkpoint by trained tokens or wall time. Set `every_steps: null` to use only these. |
| `checkpoint.save_on_new_best: false` | A better validation loss no longer writes a checkpoint by itself. |
| `evaluation.every_tokens` | Validate by trained tokens. Set `every_steps: null` to use only this. |
| `logging.every_steps` | Record update metrics every N updates (first and last always kept). |
| `training.deterministic: false` | Lets the backend pick its fastest kernels and use all host threads. |
| `runtime.precision: bf16`, `attention.implementation: sdpa`, `runtime.compile_transformer_blocks: true` | Faster updates where the backend supports them. Block compilation combines with [activation recomputation](memory.md#activation-recomputation). |
| `optimizer.fused: true` | One fused AdamW kernel instead of one launch per tensor. Same arithmetic; needs FP32 optimizer state and no `state_offload`. |
| `runtime.compile_output_head_loss: true` | Compiles the output projection and FP32 cross-entropy together (PyTorch XPU, BF16). |

Background checkpoints need host memory for one copy of the weights and
optimizer state; with less than 1.5 times that available, a checkpoint is
written inline. The final checkpoint, retention-policy runs and MLX runs always
write inline. One checkpoint is written at a time, and a failed background write
fails the run at the next update. Metrics and `progress.json` are written at most
once a second, so the dashboard can trail training slightly.

`runtime_final_observation` records where the run's wall time went: `checkpoint`
(training waited), `checkpoint_background` (overlapped), `validation`, and the
other phases.

Measured on one Arc Pro B70 with a 155M-parameter dense model (bf16, 200 updates
of 4,096 tokens, about 1.9 GB per checkpoint), one run per row:

| Configuration | End to end | Waiting on checkpoints | Validation | Checkpoints |
| --- | --- | --- | --- | --- |
| Default cadences | 68.8 s | 10.6 s | 9.4 s | 6 |
| Token cadences, no best saves | 60.2 s | 10.5 s | 5.3 s | 3 |
| Plus SDPA, compiled blocks, relaxed determinism | 51.9 s | 11.9 s | 10.6 s | 3 |

About 8 s of each wait is the final checkpoint, written inline. The last row's
validation includes compiling the blocks.

## Several GPUs on one host

`runtime.secondary_device_indices` lists more devices of the same backend. Each
holds a replica in its own process; one update's microbatches are dealt across
the primary and the replicas, their gradients are summed on the primary in a
fixed order, and the primary alone clips, steps and saves. The update and its
checkpoint are the same as on one device, so a run can resume with or without
secondaries.

```yaml
runtime:
  backend: xpu
  device_index: 0
  secondary_device_indices: [1]
training:
  gradient_accumulation: 16   # every device needs a share of each update
```

Before each slice the primary copies its updated weights into shared host
memory, which every replica reads, and each replica writes its gradients into
its own shared buffer, which the primary adds to its own in replica order. That
takes host RAM of about four bytes per trainable parameter for the weights plus
as much again per replica: 11.7 GB for a 730M model on four devices. Updates
that used replicas report `performance/weight_publish_seconds`,
`primary_compute_seconds`, `replica_compute_seconds`, `device_wait_seconds` and
`gradient_merge_seconds`, and `batch/devices_used` shows how many devices took
part. A persistent device wait means the devices or
their shares are uneven. Clipping, the optimizer step and reporting are fixed
costs per update, so with more devices raise `gradient_accumulation` rather than
shrinking updates. `benchmarks/device_busy.py` shows device idle time directly.

An update with a single microbatch runs on the primary alone. FP16, activation
offload and memory-allocation runs are refused with secondaries. Validation runs
on the primary.

### Shard the model across the devices

Replicas hold the whole model: every device keeps weights and gradients, and the
primary alone holds the optimizer state. `runtime.parallel.mode` shards what
each device holds instead, over the devices of `device_index` and
`secondary_device_indices`, with real collectives (`xccl` on XPU, `nccl` on
CUDA and ROCm, `gloo` on CPU) rather than shared host tensors:

```yaml
runtime:
  backend: xpu
  device_index: 0
  secondary_device_indices: [1, 2, 3]
  parallel:
    mode: zero2        # replicated (default) | zero1 | zero2 | fsdp
training:
  gradient_accumulation: 16
```

| Mode | Each device holds | Communication per update |
| --- | --- | --- |
| `replicated` | whole weights, whole gradients; the primary alone the optimizer state | weights and gradients through host memory |
| `zero1` | whole weights and gradients, a shard of the optimizer state | one reduce-scatter of the gradients, one all-gather of the weights |
| `zero2` | whole weights, a shard of the gradients and of the optimizer state | a reduce-scatter per microbatch, one all-gather of the weights |
| `fsdp` | a shard of everything, plus the block being computed | a gather per block in each forward and backward, a reduce-scatter per microbatch |

Every mode sums gradients, so an update equals the one-device update up to
summation order: the loss, `optimizer/grad_norm`, clipping and the finite
checks see the whole gradient. Adam's elementwise update makes the sharded
optimizer step exact. The step with the most memory saved is `fsdp`; the one
with the least communication is `zero1`. [`klab inspect`](memory.md#shard-the-model)
compares the modes' per-device memory before you run.

Every device runs the same number of microbatches, because each forward and
backward is a collective; when `gradient_accumulation` does not divide evenly
the short devices run a masked microbatch that carries no loss. Prefer a
`gradient_accumulation` that is a multiple of the device count. Validation
runs on every device over the same batches. A rank that dies leaves the others
waiting in a collective for up to 20 minutes before the run fails.

Checkpoints hold whole tensors in the layout of a one-device run, gathered to
the primary's host memory when saved, so a run resumes in any mode and on any
number of devices: `replicated` to `fsdp` and back, or four devices to two.

Sharded modes need AdamW or Muon+AdamW without `optimizer.state_offload`
(Adafactor's factored state is not elementwise), bf16 or fp32 without activation
offload, the next-token objective and no `evaluation.gradient_bottleneck`.
`optimizer.name: muon_adamw` routes 2D hidden linear matrices inside transformer
blocks to 5-step BF16 Newton-Schulz Muon (splitting fused QKV or SwiGLU gate/up
projections into independent slices before orthogonalizing) and routes 1D norms,
embeddings, output heads, gates and routers to SR-capable AdamW with separate
`adamw_lr` and `adamw_weight_decay`. Under `zero1` and `zero2`, whole matrices
are deterministically assigned across ranks for the optimizer step and synced
with one `all_gather` per step (`fsdp` is refused for `muon_adamw` and
`runtime.master_weight_dtype: bf16_sr`). Activation recomputation, the chunked
output head, tied embeddings, Engram tables and `ultramem_v2` PKM blocks work as
on one device; on-device sparse Engram tables synchronize only touched-row
gradients in `bf16`, `memory_storage: tiered_nvme` keeps one shared Zipfian Hot
Cache and NVMe backing store on Rank 0 with compact unique-row prefetching for
every rank, dense opt-in Engram tables (`memory_table_optimizer: adamw`) shard
with the rest, and `ultramem_v2` value tables use memory parallelism
(`rows_per_rank` `bf16` rows per device, local sparse row-wise Adagrad, and
canonical full-table checkpoints).

On Intel XPU every training process sees only its own card. A process that can
see several Arc cards also holds its device memory in host RAM, so Lab sets
`ZE_AFFINITY_MASK` to the configured device before the process loads Torch,
and starts each replica the same way; `device_index` keeps naming the physical
card. A `ZE_AFFINITY_MASK` you set yourself is left alone, and indices then
count within the cards it shows.

Measured on two Arc Pro B70s with a 730M dense model, 4,096-token rows and
131,072 targets per update, compiled, on a desktop whose display ran on the
first card:

| Devices | Targets/s | Fall in host available memory |
| --- | --- | --- |
| first card | 6,773 | 12.1 GiB |
| second card | 8,124 | 8.3 GiB |
| both, primary on the first | 12,682 (1.87× the first card) | 20.9 GiB |

Each update waits for the slower device: here the first card, which shared its
time with the display. Publishing weights and merging gradients took about
0.45 s of each 10.3 s update. Host readings include every other program on
the machine. Before Lab confined each process, one card in a process that could
see both took about 37 GiB of host RAM.

## Forecasts and progress

```sh
klab inspect CONFIG --estimate-runtime --json
klab stage CONFIG --through warmup --output "$WORK/stages/warmup"
klab train CONFIG --stage-bundle "$WORK/stages/warmup"
klab runtime status RUN_ID --runs-dir "$RUNS"
klab runtime status RUN_ID --runs-dir "$RUNS" --json
```

`inspect --estimate-runtime` forecasts update time from earlier runs on the
same runtime and device; without one it reports the forecast as unavailable.
`stage --through warmup` runs a disposable pilot that measures real updates
without advancing training. While training, progress counts completed
supervised targets, and `optimizer_only_eta` estimates the remaining optimizer
work, not the whole job. Progress is emitted as JSON lines on stderr;
`runtime status` and the dashboard read the latest snapshot, alongside
`telemetry_summary` and structured `advisories` (`warn` regressions and `pivot`
milestones). Long offline phases (`score-rho1`, `engram-sizing --output`,
`distill-rsd`, `rlvr` and `stage`) also write atomic status files inspectable
with `klab runtime status PATH`. See
[metrics](metrics.md#forecasts-and-progress).

`klab stage` also prints one line a minute to stderr while it prepares data or
runs the smoke or warmup pilot (`stage warmup running elapsed=300s step=2/50
in=training`) and keeps the same facts in `.OUTPUT.status.json` beside the
output, so a watchdog can tell a stuck phase from a slow one. Preparation
checks the mixture completion and tokenizer before packing. Lab saves pointers
under `WORK/stage-prepared/` to published prepared inputs and finished stage
outputs. It reuses compatible inputs when they still verify and otherwise
prepares. `--prepared-inputs` names the bundle explicitly.
A prepared bundle is bound to the settings that decide its bytes, not to the
whole config: changing when a run checkpoints, logs or evaluates
(`checkpoint`, `logging`, `evaluation.every_steps`, `evaluation.every_tokens`)
or how it executes the same update (`runtime.memory`, `runtime.parallel`, the
secondary devices, the compile switches, `runtime.output_head_chunk_tokens`)
reuses it. The update horizon `training.max_steps` and AdamW horizon
`optimizer.decay_steps` also reuse it. The token budget, batching settings,
dataset, tokenizer and seed continue to bind the bundle.
Pointers under `WORK/stage-prepared/` written before this rule are not found
once; pass `--prepared-inputs` to reuse such a bundle.
Prepared inputs and stage bundles each bind the modules in their verifier
scope. Changes to the memory estimator, command line or documentation keep
those scopes stable. If the stage verifier identity changes, restage with
compatible prepared inputs and the requested configuration.

One immutable `assets/` directory in the stage output serves as its prepared
bundle. Use the stage root itself with `--prepared-inputs`. Fresh staging
renames its owned assets into place and carries their existing file checks
forward. A new isolated bundle made from an existing one checks its owned copy.
The stage, pilots and training can reuse host-local signed file checks for the
same files under one work root. `--cold-verify` requests a byte check.

### Prepared workflow handoff measurements

Two processes checked the same eight immutable payload files from a retained
Workshop pretraining stage on NVMe. The prepared-input and stage manifests
named the same 60.10 GB of payload and carried distinct manifest digests.
The trials isolated file verification and used the existing host page cache.

| File verification | Previous | Shared file receipts |
| --- | ---: | ---: |
| First inventory check | 73.31 s | 74.80 s |
| Same payload under the stage manifest | 68.84 s | 0.285 s |
| Logical reads on the second check | 60.13 GB | 0.89 MB |
| Matching file receipts on the second check | 0 of 8 | 8 of 8 |

Both revisions checked the same digests. Each manifest still has its own
identity, inventory membership and semantic checks. The timings exclude
copying owned artifacts, schedule derivation and model execution.

## Stopping

Ctrl-C, SIGTERM or creating the printed `CANCEL` file stops at the next update
boundary with a validated checkpoint. A cancellation before the run exists stops
without creating it. Never kill a process while it writes a checkpoint.

## Evaluation during training

Validation runs at step zero, at `evaluation.every_steps` or `every_tokens`, and
at the end or interruption, scoring `evaluation.max_batches` batches of the
held-out split. Every report is bound to its checkpoint, with the exact number of
targets scored. `evaluation.panels` replaces the ordinary sample with named fixed
panels; see [evaluation](evaluation.md#during-training).

After a run completes, `train` writes a bounded post-training triage (loss
trend, a short generation probe and integrity checks); `klab report RUN_ID --kind
run` shows it beside the run's evidence.

## Context length

Pretrain on short rows and lengthen the context afterwards. A model learns
most of what it knows from 2,048 to 4,096-token rows, and longer rows cost
much more per token. Measured on one Arc Pro B70 with a 730M dense model:

| Rows | Settings | Targets/s | Device peak |
| --- | --- | --- | --- |
| 4,096 | compiled blocks and loss | 8,076 | 23.1 GiB |
| 8,192 | compiled blocks and loss | 5,493 | 28.6 GiB |
| 16,384 | activation recomputation | 2,348 | 21.2 GiB |
| 32,768 | recomputation and optimizer state offload | 1,285 | 22.1 GiB |

To extend a pretrained model, train a short child stage on long documents
(`document_start` packing; see [datasets](datasets.md)), a few percent of the
pretraining tokens, with a longer `training.seq_len`. Name the pretrained run
as `training.parent_checkpoint`, raise `model.max_seq_len`, and change RoPE
for the longer context (see [rotary positions](architecture.md#rotary-positions)):

```yaml
model:
  max_seq_len: 16384
attention:
  rope_base: 500000.0           # ABF, or:
  rope_scaling:
    type: yarn
    original_max_seq_len: 4096
training:
  seq_len: 16384
  parent_checkpoint: /runs/pretrain
```

A promoted child may change `attention.rope_base`, `attention.rope_scaling` and
`model.max_seq_len` (which may not shrink) from its parent's architecture; RoPE
has no weights, so every tensor loads unchanged. With dense attention it may
also change `attention.implementation` (every kernel computes the same function,
and long recomputed rows need `sdpa` where the parent may have pretrained with
`flex`), or transition `dense` attention to weight-identical `local_selected`
attention (`selector: mean_key`, no `latent_dim`), which shares the exact same
`q_proj`, `k_proj`, `v_proj`, and `out_proj` tensors. The run's manifest records
the change as a `rope_extension` decision under `resource_decisions`, with the
previous and requested kernel under `attention_implementation` or kind under
`attention_kind`. A full-state resume still requires the same architecture.

### Warmup-Stable-Decay (WSD) & branchable cooldowns

Set `optimizer.lr_schedule: wsd` (default `cosine`) with PyTorch `adamw` or
`muon_adamw` to hold peak learning rate indefinitely after `warmup_steps`
instead of decaying to a fixed cosine horizon. You can branch a child cooldown
run from any verified checkpoint at any point in pretraining:

```sh
klab train cooldown.yaml --promote CHECKPOINT --wsd-decay-tokens 15000000000
```

`--wsd-decay-tokens` converts the requested cooldown token budget into
`optimizer.wsd_decay_steps`, decays the learning rate with
`1 - sqrt(t / T_decay)` from `peak` to `floor`, and records a `wsd_cooldown`
decision in `manifest.json`. Because cooldown is a `--promote` child, it can
simultaneously extend `max_seq_len` / `training.seq_len` (for example `4096` to
`32768`) with `rope_scaling: {type: yarn}` and `local_selected` attention.

A child stage is staged and measured like any other run:
`klab stage CHILD.yaml --through warmup` runs its smoke and warmup pilots from
the parent the config names, so the pilots measure the speed and memory of the
long rows on the real weights, and `klab train CHILD.yaml --stage-bundle STAGE`
then starts from the same parent. A child stage on a token mixture is not a
pretraining run and needs no [preflight](pretraining-preflight.md#the-training-gate).

#### Compare the two Muon+AdamW rates separately

Without `optimizer.adamw_lr`, AdamW inherits the Muon peak. Setting it
explicitly makes it the AdamW peak, not a constant rate: AdamW follows the
same warmup and decay shape at the configured ratio to the Muon peak.
Changing just `optimizer.peak` without an explicit AdamW rate therefore moves
both groups. To compare only the Muon schedule amplitude, set `adamw_lr` to
the same value in both arms and scale `peak` and `floor` together so the
floor-to-peak ratio stays fixed. Keep the RMS scale, momentum, decay, batch
size and schedule horizon fixed. To test the AdamW amplitude instead, hold
the Muon peak and floor fixed and vary only `adamw_lr`. Compare paired seeds
at the same held-out target count before applying either result to a larger
model.

Which schedule works best for a model is an experiment. Run each as a `klab
try` arm from the same parent, on the same long held-out data, and compare
them on held-out loss at long positions and on retrieval from far back in the
context (see [evaluation](evaluation.md) and [probes](probes.md)). Check the
short-context probes too: extension usually costs a little there.

## Continue, branch and recover

Checkpoints, resume, promotion, budget extension and recovery are described in
[checkpointing](checkpointing.md). Memory planning, gradient accumulation,
recomputation and offload are in [memory](memory.md).
