# Runtime

A run executes in one process on one host. Its manifest records the engine,
backend, precision, device, memory readings and framework versions it actually
used. That record describes the machine that ran it, not what another machine
can do.

- An **engine** is the framework running the model: PyTorch or MLX.
- A **backend** is its execution route: PyTorch CPU, NVIDIA CUDA, AMD ROCm,
  Intel XPU or Apple MPS; MLX uses Metal on Apple Silicon.
- A **device** is the selected processor.

## Choose where a run executes

```yaml
runtime:
  engine: pytorch       # pytorch | mlx
  backend: auto         # auto | cpu | mps | cuda | rocm | xpu | metal
  device_index: 0
  precision: fp32       # auto | fp32 | bf16 | fp16
```

With PyTorch, `auto` picks an available MPS device, then CUDA or ROCm, then XPU,
then CPU. An explicit backend that is unavailable is an error; Lab never retries
on CPU. ROCm uses PyTorch's `cuda` device API but is recorded as `rocm`, and a
CUDA request never selects a HIP build. CPU and MPS have only index 0.

`precision: auto` means FP32. BF16 and FP16 are checked by a disposable
subprocess that runs a tiny forward, backward and optimizer update at that
precision. CPU and MPS reject FP16; BF16 runs through autocast. Parameters,
gradients and the memory estimate stay FP32.

MLX is a separate engine: `engine: mlx` with `backend: metal`. It supports FP32
dense and native block-sparse attention, recomputation, resume, promotion,
evaluation, generation and chat, and decodes without a KV cache. MoE, Engram
memory, MLA, sliding-window attention, mixed precision, offload and Adafactor
are refused. See [MLX on Apple Silicon](macos-mlx.md).

### Host and backend are separate

The host OS and the compute backend are independent. WSL2 is a Linux
environment; it does not select AMD, NVIDIA, Intel or CPU. macOS does not imply
the GPU. Discovery records `host_os`, `host_environment` and `host_architecture`
beside the backend, and never initializes a GPU to do so.

Under WSL2, keep training data, caches and checkpoints in the Linux filesystem;
crossing into Windows-mounted storage is slow (see Microsoft's
[filesystem guidance](https://learn.microsoft.com/en-us/windows/wsl/filesystems)).
Memory readings describe the Linux environment, not the Windows host. Install
drivers per vendor: NVIDIA's [CUDA on WSL guide](https://docs.nvidia.com/cuda/wsl-user-guide/)
uses the Windows driver, PyTorch's [Intel GPU guide](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
lists supported XPU setups, and AMD's
[PyTorch install guide](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html)
covers ROCm. Lab never installs drivers.

### Framework versions

The base package has no PyTorch dependency. `klab runtime env` works without
it; the rest of the CLI needs a provisioned framework. For CPU development,
`uv sync --locked --extra cpu --dev`. Never sync the CPU extra into an
accelerator environment: it replaces the vendor PyTorch.

| Runtime | Package | Notes |
| --- | --- | --- |
| Linux CPU | `torch 2.15.0+cpu` (`uv.lock`) | CPU tests |
| Mac CPU / MPS | `torch 2.15.0` (`uv.lock`) | Validate on the Mac |
| Intel XPU | `torch 2.15.0+xpu` | [Intel Arc](intel-xpu.md) |
| AMD gfx1100 | `torch 2.15.0+rocm10.0`, ROCm SDK `10.0.0` | [ROCm image](containers.md#rocm) |
| NVIDIA container | `torch 2.14.1+cu132` | [CUDA image](containers.md#cuda) |
| Mac MLX | `mlx==0.32.4`, `mlx-metal==0.32.4` | Separate engine |

Matching versions do not mean identical kernels, numerics or speed.

### Supported features matrix

Discovery reports `tested_precisions` and `tested_features` only for what it
exercised. Lab never switches device, precision, engine, tokenizer or model to
make a run work.

| Capability | PyTorch (`cpu` / `cuda` / `rocm` / `xpu`) | PyTorch (`mps`) | MLX (`metal`) | Multi-GPU (`runtime.parallel.mode`) | Guide |
| --- | --- | --- | --- | --- | --- |
| Mixed precision (`bf16` / `fp16`) | `cpu`: `bf16` autocast (no `fp16`); `cuda` / `rocm` / `xpu`: `bf16` probe, `fp16` + `GradScaler` | `bf16` autocast (no `fp16`) | No (`fp32` only) | `replicated`, `zero1`, `zero2`, `fsdp` | [Runtime](#choose-where-a-run-executes) |
| Compiled transformer blocks (`compile_transformer_blocks`) | Opt-in (`cpu` / `cuda` / `rocm` / `xpu`) | Not validated | No | `replicated`, `zero1`, `zero2`, `fsdp` | [Training](training.md) |
| Dense, sliding-window & GQA attention | Yes (`sdpa` / `flex`, GQA) | Yes (`sdpa`) | Dense & `block_sparse` (equal Q/KV) | `replicated`, `zero1`, `zero2`, `fsdp` | [Architecture](architecture.md#attention) |
| Latent (`mla`) & sparse (`block_sparse`, `local_selected`) | Yes (`local_selected` GQA) | Yes | `block_sparse` only | `replicated`, `zero1`, `zero2`, `fsdp` | [Sparse attention](sparse-attention.md) |
| Shared-KV `trunk_loop`, `subspace_bus`, `pointer_head` & `jepa_head` | Yes (`torch.compile` static-shape) | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [Hybrid mechanisms](architecture.md#darkmatter-hybrid-mechanisms) |
| Dense SwiGLU & routed `moe` feed-forward | Yes | Yes | Dense SwiGLU only | `replicated`, `zero1`, `zero2`, `fsdp` | [Architecture](architecture.md#feed-forward) |
| `ultramem_v2` PKM & rank-`r` `fast_weight` operators | Yes (`shared_pool_group`, sparse Adagrad) | Yes | No | Memory-sharded over `zero1`, `zero2`, `fsdp` | [UltraMemV2](architecture.md#ultramemv2-product-key-memory) |
| Engram memory (`ngram`, `byte`, `device` & `tiered_nvme`) | Yes (`bf16` / `fp8_e4m3_rowscale`, `o_direct` / `madvise`, hot cache, stream prefetch) | Yes (`device`) | `ngram` & `byte` (`device`, `adamw`) | `device`: all modes; `tiered_nvme`: `zero1`, `zero2`, `fsdp` | [Engram memory](engram.md) |
| Per-layer schedules (`model.layers`) & external `klab.components` | Yes | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [Components](components.md) |
| `adamw` & `adafactor` optimizers | Yes | Yes | `adamw` only | `adamw`: all modes; `adafactor`: `replicated` | [Memory](memory.md#adafactor) |
| Hybrid Muon+AdamW (`muon_adamw`) | Yes (BF16 Newton-Schulz) | No | No | `replicated`, `zero1`, `zero2` | [Training](training.md#shard-the-model-across-the-devices) |
| Pure BF16 master weights (`bf16_sr`) & BF16 moments (`state_dtype: bf16`) | Yes (resume-exact SR) | Yes | No | `replicated`, `zero1`, `zero2` (`gradient_dtype: bf16` single-device) | [Reduced precision](memory.md#reduced-precision-storage) |
| Activation recomputation (`transformer_block`, `ffn_only`) | Yes (`ffn_only` + compiled `flex`) | Yes | `transformer_block` | `replicated`, `zero1`, `zero2`, `fsdp` | [Recomputation](memory.md#activation-recomputation) |
| Optimizer state & activation offload | Yes | Yes | No | `replicated` (single-device activation offload) | [Offload](memory.md#optimizer-state-offload) |
| Chunked (`output_head_chunk_tokens`) & factored (`output_head_rank`) head | Yes | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [Chunked head](memory.md#chunked-output-head) |
| `semantic_knn` ordering, Rho-1 (`score-rho1`) & `GradientValve` (`score-routing`) | Yes | Yes | `semantic_knn` only | `replicated`, `zero1`, `zero2`, `fsdp` | [Token store](token-store.md#semantic-cluster-ordering-kind-semantic_knn) |
| Warmup-Stable-Decay (`wsd`) & branchable cooldowns (`--wsd-decay-tokens`) | Yes | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [WSD](training.md#warmup-stable-decay-wsd--branchable-cooldowns) |
| Multi-Token Prediction (`mtp_heads: 1`) & `--mtp-draft` speculation | Yes | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [MTP](architecture.md#multi-token-prediction-mtp) |
| Agentic protocol (`agentic_v1`), `role_embeddings`, RSD (`distill-rsd`) & RLVR (`klab rlvr`) | Yes | SFT / chat / probes | `next_token` SFT & chat (`preference`, `role_embeddings`, RSD & RLVR need PyTorch) | Multi-device SFT; single-device RSD / RLVR | [Post-training](post-training.md#verifiable-reward-grpo-rlvr) |
| Behavioral probes, standalone `klab grmc`, and checkpoint explorer | Yes | Yes | No | Single-device evaluation | [Probes](probes.md) |
| Periodic in-training GRMC telemetry (`evaluation.grmc`) | Yes | Yes | No | Sharded runs probe all ranks in lockstep (ZeRO-2 regression-tested); single-device and replicated runs use the primary model | [GRMC reports](paper-reports.md) |

## Register an interpreter

`klab runtime env` manages interpreters on this host. It keeps four things
apart: hardware it observed, Python environments installed, registered
profiles, and authorization to run. A GPU seen by `rocminfo` does not make a
CPU PyTorch interpreter ROCm-ready.

```sh
klab runtime env discover --json
klab runtime env register cpu-py314 \
  --python "$PWD/.venv/bin/python" --backend cpu --json
klab runtime env list --json
klab runtime env show cpu-py314 --json
klab runtime env doctor cpu-py314 --json
klab runtime env profile cpu-py314
klab stage configs/runtime_smoke_cpu.yaml \
  --through inspect --runtime cpu-py314 --output /absolute/disposable/stage
```

Accelerator interpreters register the same way:

```sh
klab runtime env register cuda-local --python /absolute/cuda/bin/python --backend cuda --json
klab runtime env register xpu-local --python /absolute/xpu/bin/python --backend xpu --json
klab runtime env register mps-local --python /absolute/mps/bin/python --backend mps --json
klab runtime env register mlx-local --python /absolute/mlx/bin/python --backend metal --json
```

`register` checks the installed Lab source, backend, device and requirements,
then runs the same optimizer check as `doctor` before saving anything. It does
not touch data, train or create checkpoints. If the source does not match this
checkout it prints the fix:
`uv pip install --python <registered-python> --no-deps --editable <checkout>`,
which keeps the vendor PyTorch. `unregister ID` removes only the registration.

- **Registry:** `$XDG_CONFIG_HOME/klab/runtimes.yaml`, else
  `~/.config/klab/runtimes.yaml`. Unknown fields, duplicates and relative
  paths are refused. Never copy it to another host; register there.
- **Runtime root** (where `provision` installs): `KLAB_RUNTIME_DIR`, else
  `$XDG_DATA_HOME/klab/runtimes`, else `~/.local/share/klab/runtimes`. It must
  be absolute, outside Git and not equal to the work directory. Registered
  interpreters can live anywhere.
- **Discovery** checks the active Python, the project `.venv`, and up to 32
  runtime-root children and 32 registered interpreters, each with a time and
  output bound. Each reports `READY`, `UNAVAILABLE`, `SOURCE_MISMATCH`,
  `ERROR`, `NOT_PROVISIONED` or `UNOBSERVED`. `READY` is not authorization to
  run.

### Provision a vendor environment

`provision` is the only command that installs packages. It builds a new
environment under the runtime root from a pinned recipe, installs Lab with
`--no-deps`, and registers it only after a real device check passes.

| Recipe | Pins | Check |
| --- | --- | --- |
| `rocm-gfx1100-v1` | [`requirements/rocm-gfx1100.txt`](../requirements/rocm-gfx1100.txt): PyTorch 2.15.0, ROCm 10.0.0 | BF16 optimizer update |
| `cuda-cu126-v1` | [`requirements/cuda-cu126.txt`](../requirements/cuda-cu126.txt): CUDA 12.6 PyTorch | FP16 update with GradScaler |
| `xpu-arc-v1` | Upstream PyTorch XPU | FP32 optimizer update; see [Intel Arc](intel-xpu.md) |

```sh
# On a host whose driver stack already supports the device:
export KLAB_RUNTIME_DIR="$HOME/.local/share/klab/runtimes"
klab runtime env provision rocm-7900xtx --recipe rocm-gfx1100-v1 --json
klab runtime env doctor rocm-7900xtx --json
klab stage /absolute/rocm-run.yaml \
  --through warmup --runtime rocm-7900xtx --output /absolute/disposable/rocm-stage
```

Check the driver and GPU against the vendor's support matrix first (for AMD,
the [ROCm compatibility matrix](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html)).
Provisioning needs Linux x86_64, an existing Python 3.14 (`--python` to choose
it), a new ID, local writable storage with 20 GiB and 100,000 inodes free, and
never downloads an interpreter. Network, FUSE and Windows-share filesystems are
refused; overlay mounts are accepted when writable with enough headroom.

The target keeps three evidence files: `provision-registration.json` (the
intent, written before registering), `provision-ready-staged.json` and
`provision-receipt.json` (the READY receipt, two links to one file). A failure
writes `provision-failure.json` with `registration_state`:

| State | Meaning | What to do |
| --- | --- | --- |
| no intent | Failed before registering | Keep the logs; do not reuse the target |
| `refused` | Registration rejected; registry unchanged | Keep any conflicting entry |
| `unknown` | Registry write may have happened | Inspect the registry path in the intent |
| `registered` | Registered; receipt not published | Resolve the storage error before use |

Never rerun provisioning into the same target or fabricate a receipt; choose a
new ID. Lab never repairs the registry for you.

## Runtime profiles

Accelerator execution needs a registered runtime ID, a runtime profile file or
a registered worker. CPU runs without one, and `auto` resolving to a GPU does not
authorize it.

```yaml
runtime_profile_version: 1
id: vendor-runtime
python: /absolute/vendor-environment/bin/python
engine: pytorch
backend: rocm
device_index: 0
requirements:
  torch_hip: true
  bf16: true
  device_name_regex: "Radeon"
```

Profiles refuse unknown fields and need an absolute, executable interpreter.
`torch_hip` is valid only for ROCm; `bf16` needs a disposable optimizer update;
`device_name_regex` searches the device name. `klab runtime probe PROFILE --json`
reports the interpreter, framework, device and source identity it finds.

`train`, `stage`, `eval`, `generate`, `chat`, `serve` and `explore` take
`--runtime ID` or `--runtime-profile FILE`; `try` and `probe` take `--runtime ID`
or `runtime_profile` in their declaration. Single-config `experiment submit`
accepts them too.
A different interpreter replaces the CLI process once, with the same arguments
and environment, after authorization and before any workspace is created.
Profiles and probe results are operational evidence; they never enter a config
or cache identity.

## Inspect and stage before a run

```sh
klab inspect configs/runtime_smoke_cpu.yaml --json
klab stage configs/runtime_smoke_cpu.yaml --through smoke --output "$WORK/stages/smoke"
klab stage configs/runtime_smoke_cpu.yaml --through warmup --output "$WORK/stages/warmup"
```

`inspect` builds a shape-only parameter inventory and memory estimate without
loading the model, tokenizer or data; see [memory](memory.md). A stage bundle is
a verified copy of the effective inputs: `inspect` and `validate` check them,
`smoke` and `warmup` run short disposable pilots that never advance the real
run. A stage output must be new, or an identical complete bundle is verified
and reused. If a pilot exceeds its ceiling, staging writes a proposal and stops
without editing the config. `train --stage-bundle DIR` links the pilot to the
run; it never initializes from pilot weights.

`stage --pilot-deadline-policy POLICY.yaml` bounds pilots. The defaults:

```yaml
pilot_deadline_version: 1
initialization_timeout_seconds: 1800
no_progress_timeout_seconds: 1200
absolute_timeout_seconds: 7200
termination_grace_seconds: 5
smoke:
  initialization_timeout_seconds: 3600
warmup:
  absolute_timeout_seconds: 14400
```

Initialization covers input verification and model, data and runtime setup.
No-progress resets only when real counters advance. The absolute cap applies
even while progress continues. `smoke` and `warmup` override per pilot. A
timeout stops an owned pilot and keeps its bundle; it says the pilot did not
finish in time, not that the model does not fit.

### Readiness smoke

`klab readiness smoke` runs every shipped mechanism through the public CLI on
tiny synthetic data: inspect, preflight, prepare, stage, train, verify,
evaluate, generate and resume a child.

```sh
klab readiness smoke --output "$KLAB_WORK_DIR/experiments/readiness-1"
klab readiness smoke --family dense --output "$KLAB_WORK_DIR/experiments/readiness-2"
```

| Family | Config |
| --- | --- |
| Dense | `smoke_cpu.yaml` |
| MoE | `smoke_moe_cpu.yaml` |
| Block sparse | `smoke_sparse_cpu.yaml` |
| Local + selected blocks | `smoke_local_selected_cpu.yaml` |
| Sliding window | `smoke_sliding_cpu.yaml` |
| MLA | `smoke_mla_cpu.yaml` |
| Token Engram | `smoke_memory_cpu.yaml` |
| Byte Engram | `smoke_byte_memory_cpu.yaml` |
| Combined | `smoke_combined_cpu.yaml` |

All families run on CPU in FP32. The output must be a new directory; every
command, outcome and identity goes into `readiness.json`, and a failure leaves
its runs in place. Passing shows the wiring works, not that a model learns or
fits a GPU. New architecture code needs a focused test and a path here first.

### Scale up on a GPU

`configs/scale_dense_160m_cuda.yaml` (162,554,880 parameters) is the first CUDA
capacity pilot, and `configs/scale_dense_1b_cuda.yaml` (950,621,952) a larger
skeleton. Run these from the provisioned CUDA environment (`uv run --locked
--no-sync`, or the interpreter directly) so the CPU extra never replaces its
PyTorch. Both read FineWeb-Edu sample-10BT with
`configs/tokenizer_fineweb_scale_8k.yaml`. They are capacity checks, not
recipes for a useful model.

```sh
WORK="$KLAB_WORK_DIR/experiments/dense-scale"
klab inspect configs/scale_dense_160m_cuda.yaml --json
klab workspace preflight configs/scale_dense_160m_cuda.yaml
klab tokenizer train configs/tokenizer_fineweb_scale_8k.yaml
klab data prepare configs/scale_dense_160m_cuda.yaml
klab stage configs/scale_dense_160m_cuda.yaml --runtime cuda-local \
  --through warmup --output "$WORK/staging/160m"
klab batch calibrate configs/scale_dense_160m_cuda.yaml \
  --output "$WORK/calibration/160m"
```

`workspace preflight` budgets three checkpoint generations with 25% headroom
plus prepared data, against the real free bytes and inodes of each destination.
`batch calibrate` tries microbatch and accumulation pairs with the same
effective batch, ranks them by measured throughput after two warmup updates,
and writes `proposal.yaml` only for a stable candidate with headroom; the
original config is unchanged.

Before a long allocation, train a short parent and resume a child from it:

```sh
klab train configs/scale_dense_160m_cuda.yaml --runtime cuda-local \
  --run-id dense-160m-parent --runs-dir "$WORK/runs" --stop-after-step 10
klab train configs/scale_dense_160m_cuda.yaml --runtime cuda-local \
  --run-id dense-160m-child --runs-dir "$WORK/runs" \
  --resume "$WORK/runs/dense-160m-parent/checkpoints/latest.json" --stop-after-step 20
klab checkpoint verify "$WORK/runs/dense-160m-child/checkpoints/latest.json" --json
```

For a fresh `train` under `klab attempt run`, a declared `--stop-after-step`
bounds the reservation without shortening the learning-rate schedule.
`--require-prepared` refuses to prepare missing data inside that phase.
The ledger accepts the intentional stop only with its verified native
checkpoint; cancellation and timeouts do not complete the phase.

Run long jobs from a fixed, committed checkout, and develop in a separate
worktree while they train.

### Accept a provisioned host

To check that Lab trains, checkpoints and evaluates on a newly provisioned
host, run the 20-step, 640-target runtime smoke with its registered runtime:

```sh
WORK="$KLAB_WORK_DIR/experiments/runtime-acceptance"
CONFIG=configs/runtime_smoke_cpu.yaml     # or the ROCm or XPU smoke config
RUNTIME=cpu-py314
RUN_ID="runtime-acceptance-$(date -u +%Y%m%dT%H%M%SZ)"
klab tokenizer train configs/tokenizer_smoke.yaml
klab inspect "$CONFIG" --json
klab stage "$CONFIG" --runtime "$RUNTIME" --through warmup --output "$WORK/staging/$RUN_ID"
klab train "$CONFIG" --runs-dir "$WORK/runs" --runtime "$RUNTIME" \
  --stage-bundle "$WORK/staging/$RUN_ID" --run-id "$RUN_ID"
klab eval "$RUN_ID" --runs-dir "$WORK/runs" --runtime "$RUNTIME"
```

The stage, manifest and evaluation must record the requested backend, training
must commit 20 steps and 640 targets, and evaluation must use that checkpoint.
For CUDA, copy the config and change `runtime.backend`.

## Forecasts and progress

```sh
klab inspect CONFIG --estimate-runtime --json
klab stage CONFIG --through warmup --output "$WORK/stages/forecast"
klab train CONFIG --runs-dir "$WORK/runs" --stage-bundle "$WORK/stages/forecast"
klab runtime status RUN_ID --runs-dir "$WORK/runs"
klab runtime status RUN_ID --runs-dir "$WORK/runs" --json
klab runtime status "$WORK/stages/.forecast.status.json" --json
```

`runtime status` accepts an `ExperimentStore` run ID or a direct run/phase path
(`progress.json` or `.OUTPUT.status.json` beside `stage`, `score-rho1`,
`engram-sizing` or `distill-rsd` outputs). Without
`--json` it prints a concise operational summary; with `--json` it emits the
full `schema_version: 1` envelope including `telemetry_summary` and structured
`advisories` (`warn` health alerts and `pivot` checkpoints such as validation
plateaus, WSD branch milestones or sparse-memory co-adaptation checks). When an
active phase stops updating past the stall threshold, `runtime status` marks it
`NO_PROGRESS`, withdraws the ETA and emits a `stale_heartbeat` warning.

Lab keeps four records apart:

- **Planning estimate** (`inspect --estimate-runtime`): from up to 25 earlier
  runs whose runtime signature matches exactly (device, framework and driver
  versions, precision, architecture, optimizer, sequence length, batch shape,
  recomputation and offload). Without one it is unavailable.
- **Warmup estimate**: from the measured updates of a matching warmup pilot,
  excluding the first.
- **Live progress**: completed supervised targets against the budget, with
  `optimizer_only_eta`. When targets stop advancing the state becomes
  `NO_PROGRESS` and the ETA is withdrawn; the run keeps going.
- **Final observation** (`runtime_final_observation`): preparation, updates,
  validation, checkpointing and wall time, kept separate.

Progress is JSON lines on stderr, so stdout results are unchanged. Missing
measurements are `null`, never zero. A compatible history is a guide, not a
promise: contention and thermals change throughput without changing the
signature.

`performance/step_seconds` and `tokens_per_second` cover update work only.
Memory sampling reads process RSS and allocator counters where the backend has
them. MPS and MLX share unified memory with the host, so the two are never
added together.

## Resource envelopes

`data prepare`, `stage`, `train`, `explore`, single-config `experiment submit`
and `experiment prepare` accept `--resource-envelope FILE`; `try` and `probe`
take `resource_envelope` in their declaration.

```yaml
resource_envelope_version: 1
max_rss_bytes: 2147483648
max_host_memory_fraction: 0.5
min_available_ram_bytes: 134217728
min_swap_bytes: 0
min_disk_bytes: 268435456
min_inodes: 128
max_workers: 4
max_queue_depth: 1
spill_to_disk: true
```

Every limit is optional. Unknown fields fail. RAM and swap come from psutil and
storage from the destination's filesystem; a missing measurement fails only if
a limit needs it. `max_host_memory_fraction` is process RSS over host RAM, not
accelerator memory. Limits are checked before writing, at streaming boundaries
and before publishing. An envelope never changes batch size, sequence length,
precision or data.

A try envelope may add a section that applies only to its arms, and is refused
anywhere else:

```yaml
resource_envelope_version: 1
lab_try:
  max_wall_seconds_per_arm: 600
  tokenizer_batch_documents: 32
  tokenizer_batch_source_bytes: 1048576
```

## Prepared data

`data prepare` writes a progress stream and a sibling `<cache>.preparation.json`
with records, bytes, tokens, throughput, sampled memory, free disk and the time
spent iterating the source, encoding, writing, syncing and hashing. These are
operational measurements and never enter the cache identity.

- **Batches.** For `local_text`, `--tokenizer-batch-documents` (1 to 256,
  default 256) and `--tokenizer-batch-source-bytes` (up to 8 MiB, default 1 MiB)
  bound each encode call. An oversized document fails rather than being cut.
  Encoding uses the shared [encoder pool](token-store.md#one-encoder).
- **Supervision.** `contiguous-eos-v6` caches state their supervision:
  `{kind: all_tokens}` stores no mask, `{kind: token-loss-mask-v1}` stores a
  boolean mask for both splits.
- **Hashing.** Known-length arrays are hashed while they are written.
  A sequential writer that only learns the length at the end fills in the
  NumPy header and hashes the staged file before publishing. Receipt-backed
  checks reuse the digest for the same file generation. An authenticated
  Corpus export supplies the train and validation digests for preparation and
  coverage. Local source hashes can be reused for unchanged trusted files.

### Prepared array assembly measurements

After the retained Workshop export had been verified, the preparation
identity check reused its train and validation digests. Both digests
matched a separate full hash of the input files. The full hash read
79.56 GB in 104.51 s. Reusing the digests and checking the export's
filesystem generations took 0.33 s with zero source payload reads.
These single NVMe trials isolate the identity step from export
verification, document checks and packing.

An isolated 1 GiB int32 array on NVMe produced the same NPY bytes and
SHA-256 in all three trials. Writes are logical process bytes and include
the temporary file. The trials exclude encoding and chunk recovery.

| Sequential array writer | Wall time | Logical payload reads | Logical writes |
| --- | ---: | ---: | ---: |
| Prior raw spool and final array | 1.54 s | 1.07 GB | 2.15 GB |
| Direct staged array, length learned at end | 0.85 s | 1.07 GB | 1.07 GB |
| Direct staged array, known length | 1.09 s | 0 GB | 1.07 GB |

The two direct paths hold one array on disk. Completed native mixture
packing knows its padded length and uses the known-length path for IDs
and loss masks. Resumable streaming preparation still assembles its sealed
raw chunks into the final array.

Preparation code changes select a new automatic cache generation.
This change also advances the executable source identity of prepared-input
and stage bundles. Regenerate bundles for the new revision when those checks
require it. The prepared array format and the meaning of its digest are
unchanged.

### Interrupted preparation

Streaming preparation writes sealed chunks of at most 4,096 records and 16 MiB,
ending on whole documents. During encoding, a restart verifies the source,
tokenizer and sealed chunks, discards the uncommitted chunk and resumes without
re-encoding committed records. Preparation holds a lock that excludes another
producer for the same input identity.

When receipt reuse is enabled in trusted storage, final assembly records the
completed source frontier and a durable output position every 2 GiB, at a
whole-chunk boundary. A retry checks the saved prefix and writes the remaining
suffix. An unchanged completed array can be reused from its signed file receipt
without reading its payload. When both source frontiers have been recorded,
assembly can finish without starting tokenizer workers.

The preparation receipt reports `reused_input_bytes` for raw chunk verification
reads avoided and `reused_assembly_bytes` for array bytes kept in place. A saved
partial prefix still costs one read. Explicit cold verification and an untrusted
staging area use independent byte checks. Local source identity and split
audits have separate receipts.

On ext4 over NVMe, a synthetic 3 GiB int32 array used 192 sealed 16 MiB chunks.
The interrupted writer received SIGTERM after committing 2 GiB. These trials
isolate chunk verification and assembly from source scans and tokenization.
Logical I/O numbers include small receipt and interpreter reads.

| Assembly path | Wall time | Logical reads | Logical writes | Peak process RSS |
| --- | ---: | ---: | ---: | ---: |
| Previous uninterrupted assembly, median of three | 3.08 s | 3.22 GB | 3.22 GB | 66.5 MiB |
| Checkpointed uninterrupted assembly, median of three | 2.71 s | 3.23 GB | 3.22 GB | 78.7 MiB |
| Previous retry from sealed chunks | 4.31 s | 6.44 GB | 3.22 GB | 37.5 MiB |
| Retry from a durable 2 GiB prefix | 2.40 s | 3.23 GB | 1.07 GB | 52.9 MiB |
| Retry after array completion | 0.14 s | 2.16 MB | 0 bytes | 46.3 MiB |

All final SHA-256 digests matched. Fresh timings varied across trials. The
completed retry read only metadata and verifier code.

#### Mixture split recovery

With receipt reuse enabled, `data prepare` signs training and validation
output separately for token mixtures in trusted storage. A stop during
validation reuses completed training files. A stop before manifest
publication can reuse both splits.
The receipt binds the full preparation identity, the private staging directory,
split statistics and the exact file digests. Reference storage also records the
digest of the logical training array, so a restart can reuse it without scanning
the schedule to reconstruct the array. Changed file generations are verified
against the expected digests. The preparation receipt counts the staged bytes
kept in place under `reused_assembly_bytes`. Storage planning counts the work
needed for unfinished splits. Publication requires a fully verified bundle.

Two NVMe trials per layout used a retained Workshop sample with 327,494 records
and 334,984,971 target positions, plus 1,024 held-out documents. The schedule
and source bytes were authenticated separately from the timed packing. One
process stopped with a partial validation file and the next stopped after
sealing validation. Both stops used SIGKILL. Separate retry processes used a
warm host cache and skipped the completed split producers.

| Prepared storage | Fresh training packing, logical reads | Retry packs validation only | Retry publishes both completed splits | Staged bytes reused on final retry |
| --- | ---: | ---: | ---: | ---: |
| Contiguous | 1.45 GB | 1.30–1.40 s, 20.13 MB read | 0.17–0.31 s, 16.03 MB read | 1.68 GB |
| References | 1.78 GB | 1.01–1.14 s, 19.71 MB read | 0.18–0.22 s, 14.63 MB read | 450 MB |

The final retries wrote 24.6 kB at the device and produced matching training
and validation digests and loss masks. The digest of 4,096 sampled training
blocks matched the uninterrupted packing in both layouts.

#### Training-mixture packing recovery

Receipt-backed preparation on a host with the supported OpenSSL SHA-256
checkpoint backend commits both training layouts in place. It saves progress
every 512 MiB of logical target IDs at the next packing block boundary, then
seals the completed split. Packing blocks are at most 64 MiB. One worker
syncs the staged bytes while packing continues. At most one additional
window can advance before the pending sync finishes, bounding target replay
to two windows of up to 576 MiB each. A retry starts at the signed target
cursor and continues the ordinary SHA-256 of the arrays. Inline input seeks
to the cursor. A referenced input validates the whole schedule in bounded
pages. It decodes individual ranges and opens token payloads only for the
remaining records.

A file at the exact saved generation needs no prefix read. If a later write
changed the generation, the retry verifies the committed prefix once before
discarding the uncommitted tail. A missing, truncated or corrupt committed
prefix is refused. Reference storage resumes the logical ID digest while
keeping only the mask on disk. Both layouts write their final arrays in
place and need no second training-sized scratch copy.

Before packing starts, large receipt-backed mixtures save a signed record
plan with one 8-byte end offset per record and two more offsets per filler
gap. The plan binds the record generation, digest and row layout. Retry
loads the compact plan when those inputs and the plan file still match.
A changed or missing plan is rebuilt from the verified records. The plan
is private scratch and is removed when training packing finishes.

`data_mixture_packing` progress reports targets and starts at the restored
cursor. The preparation receipt records `reused_mixture_targets` under
`shards.train` when a retry restores a cursor, and
`reused_mixture_records` when it restores the plan. If source generations
change or receipt reuse is unavailable, packing starts from the input.
The changed preparation-code fingerprint selects a new prepared-cache
entry. Previously packed caches need preparation under the new code.
The release and token mixture remain reusable.

##### Retained packing fault trials

The packing comparison used the same 327,494-record Workshop sample and
334,984,971 targets as the split recovery trial. Reference and inline inputs
carried the same exact IDs. Each storage setup used private copies for both
inputs and outputs. Source and schedule authentication ran before timing.
Two warm-cache fresh trials per setup compared `70a6814f` and the new path.
Separate SIGKILL trials stopped just after a receipt was durable or after one
more block was appended. Retry times include normal metadata parsing,
remaining packing, validation and publication.

| Storage and layout | Prior vs new fresh median | Prior full-pass logical read / write | Retry after checkpoint | Retry after appended block |
| --- | ---: | ---: | ---: | ---: |
| NVMe, references | 3.70 vs 4.11 s | 1.69 GB / 450 MB | 3.00 s, 488 MB / 148 MB | 3.12 s, 790 MB / 148 MB |
| NVMe, contiguous | 4.16 vs 4.14 s | 1.47 GB / 1.68 GB | 2.66 s, 397 MB / 337 MB | 3.17 s, 1.74 GB / 337 MB |
| Rotational ZFS, references | 13.19 vs 13.59 s | 1.58 GB / 340 MB | 3.32 s, 377 MB / 38 MB | 3.32 s, 679 MB / 38 MB |
| Rotational ZFS, contiguous | 7.94 vs 7.96 s | 1.47 GB / 1.68 GB | 3.39 s, 397 MB / 337 MB | 4.27 s, 1.74 GB / 337 MB |

The reference trials reused 301,920,466 targets and the inline trials
reused 268,435,456. After an appended block, the contiguous retry reads more
than a fresh build because it verifies a prefix of both output arrays. It
still avoids writing 1.34 GB of that prefix. Verification took 0.59 s on
NVMe and 0.88 s on ZFS. Peak process RSS was 547–562 MiB. The counters
reported at most 12 KiB of device reads per run. Contiguous device writes
fell from 1.68 GB to 337 MB on both filesystems, and ZFS reference device
writes fell from 560 MB to 258 MB. Training and validation array and mask
digests matched across all runs. The four NVMe retries also produced
identical hashes across 4,096 sampled loader blocks. Media-cold retry and
larger reference mixtures remain to be measured.

##### Full retained record-plan recovery

One NVMe ext4 pair used the complete retained Workshop contiguous mixture
with 12 billion targets, 48 GB of raw IDs and 12,305,811 records in
2.936 GB of JSONL. Both runs used 512-target rows and the same 1,024
held-out documents. A SIGKILL followed the durable checkpoint at
11,005,853,696 targets. The timed path uses the retained receipt and
includes byte authentication during packing, validation encoding and
prepared-bundle publication. It excludes upstream release and mixture
verification and training.

| Exact-generation retry | Prior | Signed record plan |
| --- | ---: | ---: |
| Wall time | 30.60 s | 11.00 s |
| Logical reads | 6.94 GB | 4.10 GB |
| Device reads | 6.92 GB | 4.08 GB |
| Logical writes | 4.98 GB | 4.98 GB |
| Peak RSS | 1,002 MiB | 644 MiB |

Both retries reused 55.03 GB of staged arrays and returned identical
training and validation array and mask digests. Token and label hashes
also matched across 4,096 sampled loader blocks. The new retry reused
all 12.31 million record boundaries from its 98.45 MB plan and made no
JSONL record pass. The run up to the stop took 107.13 → 105.20 s, with
one extra 98.45 MB plan write. These are individual observations with
the host cache as observed.

##### Retained recovery after an appended block

A second fault trial on the same 12-billion-target NVMe fixture stopped
after one more packing block was written to both staged arrays, before
another checkpoint. It left 16,777,216 uncommitted targets (83.89 MB of
IDs and supervision). Before retry, the harness flushed those private
files and requested page-cache eviction for them. The other inputs used
the host cache as observed.

| Retry after the same durable cursor | Exact generation | Appended block |
| --- | ---: | ---: |
| Wall time | 11.00 s | 44.48 s |
| Staged-prefix verification | 0 s | 33.37 s |
| Logical reads | 4.10 GB | 59.13 GB |
| Device reads | 4.08 GB | 59.11 GB |
| Logical writes | 4.98 GB | 4.98 GB |
| Peak RSS | 644 MiB | 643 MiB |

The retry verified 55.03 GB of committed prefixes before discarding the
tail. With mutable staged arrays, an append changes the file generation
and the signed prefix digests must be checked against the bytes. Both
retries reused the same 11,005,853,696 targets and all 12,305,811 record
boundaries. The four prepared array and mask digests and the token and
label digest of 4,096 sampled loader blocks matched. The measured
prefix-read cost grows with the committed prefix, while repeated packing
work depends on the uncommitted interval. Reference packing at this
scale is measured below. Media-cold recovery on slower storage still needs
measurements.

##### Retained referenced packing recovery

A stage-level trial mapped all 12,305,811 retained records to the 12B-target
contiguous export using the [benchmark schedule](token-store.md#retained-12b-target-loader-open).
The referenced packer on NVMe wrote a supervision array and computed the
logical training digest. Two SIGKILL trials stopped at the signed cursor of
11,013,938,004 targets and after appending a further 16,777,137 targets.
The harness requested page eviction for the private mask before the tailed
retry. Upstream verification, control-file copies and prepared-bundle
publication are outside the timed packing stage.

| Referenced packing retry | Exact generation | Appended block |
| --- | ---: | ---: |
| Wall time | 7.00 s | 18.38 s |
| Staged-prefix verification | 0 s | 12.10 s |
| Logical reads | 4.24 GB | 15.25 GB |
| Device reads | 1.64 GB | 11.11 GB |
| Logical writes | 986.07 MB | 986.07 MB |
| Peak RSS | 627 MiB | 627 MiB |

Both retries reused all record boundaries and the committed 11.01 GB
mask. The logical training and supervision digests matched each other
and the contiguous trial. The appended block required verifying the mask
prefix. The checkpoint restored the logical ID digest directly. Native
multi-segment packing and cold storage still need full-scale trials.

#### Validation-mixture packing recovery

For token mixtures, the held-out JSONL reader can resume after a complete
document in either prepared storage layout. With receipt reuse and the
native checkpoint backend available, large splits schedule a durability
check after 4,096 documents or 16 MiB of input, whichever comes first.
Checkpoints bind the verified input generation, next byte offset and
document number, split counters, and both staged array payloads. One
durability operation can overlap encoding. A stop can lose that pending
interval and the active interval, with each interval extending through
its last complete record.

A retry seeks to the signed source offset and leaves completed training
files in place. It verifies a changed array's committed payload before
truncating its tail. An unchanged staged generation can supply the
payload verification directly. The reader keeps the source descriptor
open while packing and checks that it still matches the generation from
mixture verification. The final NPY arrays record the resulting length.
Writing the final header still requires hashing the finished array once,
as in ordinary validation packing.

Progress starts at the restored document count. The preparation receipt
reports `reused_validation_documents`, `reused_validation_source_bytes`,
and `reused_validation_positions` under `shards.validation`. Small splits,
preparation with `--cold-verify`, and runs without the native backend use the
whole-split path. The preparation-code fingerprint selects a new cache
entry. Existing releases and materialized mixtures can supply its inputs.

##### Retained validation fault trials

The training arm used the retained Workshop sample with 334,984,971
targets. Validation used all 21,073 documents from a 75.11 MB retained
Workshop holdout and produced 18,537,547 token positions. Each arm stopped with
SIGKILL after 12,288 validation documents, then retried in a new process.
Both arms reused the finished training split. The checkpointed arm also
kept 10,606,678 validation positions and started reading 42.03 MB into
the source. Training input verification ran before timing.

| Storage and training layout | Retry time, baseline / checkpointed | Logical reads | Logical writes |
| --- | ---: | ---: | ---: |
| NVMe ext4, contiguous | 20.64 / 10.58 s | 184.26 / 196.96 MB | 92.73 / 39.69 MB |
| Rotational ZFS, references | 17.81 / 8.91 s | 182.84 / 195.57 MB | 92.80 / 39.69 MB |

The baseline was `153edada`. Appends after the signed checkpoint changed
both array generations. Retry read their 53.03 MB committed payload once
to verify it, which accounts for the higher logical reads despite seeking
past the input prefix. Prefix verification took 0.06–0.07 s. Training
and validation array and mask digests matched across all runs and both
layouts. Each held-out input copy matched the retained release digest.

Fresh preparation took 21.44 / 20.63 s on NVMe and 30.19 / 28.37 s on
ZFS. Logical fresh reads and writes differed by less than 0.02 MB per
pair. Retry peak RSS ranged from 487 to 492 MiB. These are individual
trials with filesystem caches left in place.

#### Recovery after publication

Streaming preparation commits its cleanup ledger and signed array evidence
before renaming the prepared directory. After a stop during cleanup, a trusted
retry checks each surviving generation. It hashes changed members before
removing owned scratch and retains explicit cold verification of all survivors.
The same signed array evidence is available to the first loader after cleanup,
with the usual manifest, inventory and array checks.

An ext4/NVMe fixture produced 2 GiB of arrays and stopped during cleanup after
eight 16 MiB raw chunks had been removed. Each recovery and subsequent load
ran in a new process. Timings exclude source identity checks and tokenization.

| Path | Wall time | Logical reads |
| --- | ---: | ---: |
| Prior cleanup retry | 2.01 s | 4.16 GB |
| Receipt-backed cleanup retry | 0.10 s | 1.33 MB |
| Explicitly cold cleanup retry | 2.10 s | 4.16 GB |
| First load after prior cleanup | 1.01 s | 2.15 GB |
| First load with publication evidence | 0.12 s | 2.33 MB |

Token-mixture preparation also signs its prepared file generations before
publication. A restart can publish a sealed staging directory or reopen the
completed bundle after rename. Both paths reuse exact arrays and, for a
reference bundle, its copied records and schedule. A changed file or an
explicit cold request still goes through the ordinary byte verifier.

An isolated NVMe trial used a retained Workshop sample of 327,494 records
and 334,984,971 target positions. The schedule and source records were checked
before timing. The first process stopped before rename. The retry published
the sealed directory and stopped immediately after the rename. A fresh
process then opened the published bundle. Both retries reused the writer's
evidence and did zero packing. Separate cold loader calls independently
checked the prepared files and, for references, the segment dependencies.

| Prepared storage | Signed file bytes reused | Retry before rename, logical reads | Retry after rename, logical reads | Cold load logical reads |
| --- | ---: | ---: | ---: | ---: |
| Contiguous | 1.68 GB | 6.74 MB | 7.79 MB | 1.68 GB |
| References | 450 MB | 7.12 MB | 7.98 MB | 1.81 GB |

The two layouts produced the same logical token array, supervision mask
and input and target digest over 4,096 shuffled 512-position blocks.
A changed byte in a sealed reference mask was rejected before publication.
Preparation keys include the packing implementation. An existing sealed
bundle can still be opened directly under its recorded identity.

All manifest and array digests matched. Recording publication evidence added
roughly 20 KB of logical writes to the fixture's rename and cleanup path.
The automatic cache key and prepared-input and stage bundle executable
identities advance with this change. Regenerate those bundles when moving
to the new revision.

#### Local source hashes and split audits

`klab data prepare` uses host-local verification receipts by default. Each
trusted file has its own exact byte digest. A changed generation is hashed
independently. A completed split audit can be reused for identical ordered
split contents, rendering and parsing settings. The audit checks every source
record on a miss, retains the validation-side digests, and checks chat
supervision modes in the same render pass.

The `--cold-verify` option hashes the source bytes independently and
reruns the split audit when building or resuming an unpublished bundle. Files
outside the trusted workspace are also hashed independently. If their hashes
match a completed audit, receipt-backed preparation can reuse that audit.
The receipt exposes `source_hash_bytes`, `reused_source_hash_bytes`,
`source_identity_hash_seconds`, `source_audit_seconds` and `source_audit_reused`.

The NVMe fixture contained 1.08 GB of JSONL across 1,048,576 training records
and 8,192 validation records. These measurements isolate source hashing and
the split audit from tokenization and array verification.

| Path | Wall time | Logical reads | Peak process RSS |
| --- | ---: | ---: | ---: |
| Previous first check, median of three | 3.17 s | 2.16 GB | 468 MiB |
| First check with receipts, median of three | 2.78 s | 2.16 GB | 359 MiB |
| Previous retry | 3.16 s | 2.16 GB | 468 MiB |
| Retry after a completed audit | 0.05 s | 357 KB | 359 MiB |
| Retry after touching only validation | 0.30 s | 8.79 MB | 357 MiB |
| Explicitly cold check | 2.67 s | 2.16 GB | 358 MiB |

The touch run independently hashed the 8.41 MB validation file and reused the
audit after its digest matched. Source digests matched across all runs.
Switching to this revision advances the automatic cache key and the executable
identities of prepared-input and stage bundles.

### Parallel preparation

Streaming `local_text` and `snapshot` preparation can encode chunks in parallel
within each split:

```yaml
resource_envelope_version: 1
max_workers: 4
preparation_shard_workers: 4
max_queue_depth: 4
spill_to_disk: true
```

`max_workers` is the total thread budget and `preparation_shard_workers` (1 to
32) the number of chunk workers, both bounded by measured CPU and memory.
Without an envelope, preparation sizes itself: one four-thread worker per 32M
declared tokens, up to capacity. Worker counts never change the prepared arrays:
one coordinator selects records, enforces quotas and commits chunks in source
order. Parallel encoding needs a deterministic ByteLevel BPE tokenizer; others
run serially and the receipt says why. The receipt's `shards` and `worker_pool`
sections report per-split and per-worker measurements.

To measure preparation on a host:

```sh
klab data benchmark-preparation declaration.yaml --json
```

The declaration (`klab-preparation-benchmark-v1`) names a new workspace and
bounds the generated sizes (32 MiB each, 64 MiB total), coordinates, batches,
threads and timeout. Each coordinate runs in a fresh offline CPU process and
reports its arrays and cache identity; a mismatch fails the report. It measures,
it does not choose settings.

## Storage and checkpoint headroom

`experiment inspect` and `workspace preflight` report checkpoint write volume
apart from peak disk growth. Training writes a generation at the start and the
end, plus at each step, token or minute cadence and each new best; coincident
triggers write once. A 100-update run with checkpoint and validation every 40
updates writes four (initial, 40, 80, final).

`checkpoint.keep_periodic: false` keeps latest, previous and best: up to three
generations, plus room for a fourth in flight. `checkpoint.retention` keeps a
declared set within a byte budget; see
[checkpointing](checkpointing.md#keep-milestones). Preflight checks future
checkpoints, the run's copy of prepared arrays and any unverified cache growth
against each destination's free bytes and inodes. A worker's copy needs its own
headroom. When training finds no prepared cache, it checks the new cache,
the run's copy and the checkpoints together before packing anything, so a
run that cannot fit is refused before any tokenization. Standalone previews
budget the full configuration. For `klab train --stop-after-step STEP`, both
storage checks limit projected checkpoint counts to this invocation,
including its initial and terminal saves. Prepared data and any declared
checkpoint retention reserve still require their full headroom. The stop is
an absolute optimizer step when resuming and does not change the learning-rate
schedule or configured training budget.

## Tune for the device

```sh
klab runtime tune CONFIG --runtime RUNTIME_ID [--updates 4] [--warmup 2] [--microbatches 4] [--output PROFILE.yaml]
```

`tune` trains a few real updates on synthetic tokens of the config's shape on its
device, one card, once per variant of a small lever grid: the config as given,
`optimizer.fused`, activation recomputation off, `attention.implementation: flex`
(which needs recomputation off), and the compiled output head. A variant the
config refuses, that runs out of memory or that fails is reported with its reason.
Nothing in your config changes. The profile it writes (default
`WORK_DIR/tune/DEVICE.yaml`) holds the device, software versions, config shape,
protocol and every trial's tokens per second and peak allocated bytes, and names
the fastest variant whose peak fits under `runtime.memory.max_device_memory_fraction`
of the device. Compile time is excluded (the warmup updates); measure a candidate
for a long run on its real data before relying on it.

`klab inspect CONFIG --explain` also lists the shipped performance hints for the
device family it finds, with the measurements behind each hint. They are
suggestions, never applied. Hints live in `src/klab/device_hints/`, one YAML file
per family (Intel Arc Pro B70 first); to add your hardware (CUDA, ROCm, other
Intel cards), run `tune` on it and copy the trials that helped into a new file
there, keeping the trials that did not.

## Memory proposals and optimizers

The memory policy can propose a complete alternative config; it never changes
the one you train. `fast`, `balanced`, `low_memory` and `max_fit` order the
candidates differently. Changing microbatch and accumulation keeps the effective
batch; changing precision or sequence length is a scientific change and is
shown as one. Recomputation and offload are covered in [memory](memory.md).

AdamW is the default. PyTorch Adafactor factors its second moment, and the
learning-rate schedule sets its relative step-size cap rather than an absolute
rate. Changing the optimizer needs a fresh or promoted run, never a resume.
