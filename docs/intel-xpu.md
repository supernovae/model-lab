# Intel Arc acceleration

Model Lab uses upstream PyTorch's `torch.xpu` backend for Intel GPUs. The
`xpu-arc-v1` recipe provisions an isolated Linux x86_64 / Python 3.14 environment
with `torch==2.15.0+xpu` and the Intel runtime pins in
[`requirements/xpu-arc.txt`](../requirements/xpu-arc.txt). It follows the same
native provision/register/doctor path as ROCm. No Intel Extension for PyTorch
(IPEX), alternate trainer, CPU extra in the vendor environment, or full oneAPI
build toolkit is needed for this binary-wheel path.

PyTorch's [Intel GPU guide](https://docs.pytorch.org/docs/2.15/notes/get_start_xpu.html)
lists Arc A-series and B-series on supported Ubuntu and WSL2 environments.
The A380 is an A-series device. Arc Pro B60/B70 use the same XPU execution path,
but support for each SKU, host and precision must be checked against the current
vendor driver matrix and a fresh Model Lab doctor/stage; check each card
with doctor and a stage before relying on it. The recipe selects device index 0
and requires a discrete Intel Arc A-series or B-series SKU in the device name;
integrated `Intel(R) Arc(TM) Graphics` does not match. Check
`torch.xpu.get_device_name(0)` in the XPU interpreter before provisioning. On
multi-GPU machines, register a separate explicit profile with `--device-index`
for the desired GPU. Lab confines each training process to its own card before
it loads Torch; see [several GPUs](training.md#several-gpus-on-one-host).

The XPU container uses the same pins; see [containers](containers.md#intel-xpu).

## Host prerequisites

Start with the [Intel GPU driver installation guide](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpus.html)
linked by PyTorch. Install the appropriate kernel driver, firmware and Intel
Level Zero user-space driver for the actual distro/card. Follow the vendor's
WSL-specific instructions when applicable. Model Lab provisions Python packages;
it does not modify kernel drivers, boot settings, permissions or the OS stack.
Do not replace an existing AMD/NVIDIA stack to install Intel support.

Check the host before downloading framework packages:

```sh
lspci -Dnnk
ls -l /dev/dri
id
klab runtime env discover --json
```

An Intel PCI display device is only a passive observation. Executing on native
Linux also needs an accessible DRM render node (typically
`/dev/dri/renderD128`) and a working Level Zero driver. Use the distro's `render`
(and, where needed, `video`) group policy, then start a new login session after
membership changes. In a container or restricted execution environment, expose
the intended render device and the corresponding group permissions. Do not use
world-writable device permissions. PCI visibility without `/dev/dri` access
cannot establish an executable GPU. Discovery reports hardware separately from
Python capability and never installs a framework or authorizes training.

## Provision and check

Run the manager from the ordinary CPU development environment. It creates a
separate vendor environment, preserves the checkout's CPU Torch, records
package/device/source identity and registers only after an FP32 optimizer pilot
succeeds. Existing ROCm runtimes and Colab/CUDA bootstrap continue to use their
own recipes and runtime IDs.

```sh
export KLAB_WORK_DIR="$HOME/.local/share/klab"
export KLAB_RUNTIME_DIR="$HOME/.local/share/klab/runtimes"
klab runtime env provision intel-arc \
  --recipe xpu-arc-v1 --json
klab runtime env doctor intel-arc \
  --precision fp32 --json
klab runtime env show intel-arc --json
```

Provision uses an existing Python 3.14 executable; supply
`--python /absolute/path/to/python3.14` if necessary. The standard provisioner
requires 20 GiB free and 100,000 free inodes on a writable local filesystem,
outside Git and distinct from the scientific work root. It preserves failures
and logs without registering a failed environment; choose a fresh ID after
fixing a failed installation. See [runtime environments](runtime.md#register-an-interpreter)
for receipts, roots and source repair.

To use an already provisioned XPU interpreter instead:

```sh
klab runtime env register intel-existing \
  --python /absolute/xpu-env/bin/python --backend xpu \
  --device-index 0 --device-name-regex '(?i)Intel.*Arc.*\b(?:A\d{3}|B\d{2,3})\b' --json
```

Use FP32 first on the A380. BF16 is optional and needs its own check:

```sh
klab runtime env doctor intel-arc \
  --precision bf16 --json
```

PyTorch documents that GradScaler training requires FP64 support and flags its
absence on Arc A-series. Model Lab's FP16 training requires an enabled scaler;
it does not silently disable scaling. Prefer FP32 or validated BF16 on the A380.
Neither discovery's precision declarations nor a different Intel card establish
that FP16 works. A failed precision pilot is an error, never CPU fallback.

## Run the native lab loop

Write a baseline config with this runtime section (see [lab mode](lab-mode.md)).
Changing precision is a scientific change, so state it in the delta.

```yaml
runtime:
  engine: pytorch
  backend: xpu
  device_index: 0
  precision: fp32
```

Use the registered interpreter for the baseline and candidate:

```sh
klab try DELTA.yaml \
  --vs /absolute/intel-baseline.yaml --runtime intel-arc
klab report TRY_ID
klab probe TRY_ID \
  --backend xpu --runtime intel-arc --config standard --json
```

The CPU environment here launches the native handoff into `intel-arc`; its CPU
setup does not install into the selected vendor environment. When invoking that
vendor interpreter directly, use its `bin/klab`, or activate that environment
and run `klab`. Never synchronize `--extra cpu` into it.
Explicit `xpu` requests fail if unavailable. CPU evaluation of a saved XPU run
remains explicit via `--backend cpu` and a CPU runtime.

Start with micro-batch 1 and short sequences on the A380. Increase accumulation
explicitly when a larger effective batch is intended. Use the native resource
envelope and full-shape warmup before larger workloads. Free/total memory comes
from PyTorch XPU APIs when available; unknown telemetry stays unknown. Native
attention, training, checkpoint/resume, probes and the explorer share the existing
PyTorch engine; CUDA/HIP-specific sparse kernels remain device-specific and are
not Intel kernels.

## Software and hardware acceptance

[`runtime_smoke_xpu.yaml`](../configs/runtime_smoke_xpu.yaml) and
[`runtime_smoke_xpu_bf16.yaml`](../configs/runtime_smoke_xpu_bf16.yaml) retain the
ROCm smoke workload: 20 steps, 640 supervised targets, block recomputation,
checkpointing and held-out evaluation. Follow the
[host acceptance commands](runtime.md#accept-a-provisioned-host)
with `RUNTIME=intel-arc` and `CONFIG=configs/runtime_smoke_xpu.yaml` (BF16 only
after its doctor passes). These configs retain the existing explicit smoke
input paths; author external paths when persistent inputs are desired.

After CPU tests finish, run Intel hardware tests serially in the provisioned
interpreter with pytest available. `-o addopts=` drops the repository's
parallel default, which needs pytest-xdist, so one process owns the device:

```sh
/absolute/xpu-env/bin/python -m pytest -q -o addopts= -m 'xpu and not network'
```

The opt-in training test exercises native XPU forward/backward, recomputation,
checkpoint/resume state equality and checkpoint-bound held-out evidence. CPU
contract tests cover isolated provisioning, failure retention, PCI filtering,
selected-device memory queries and diagnostic RNG preservation. CPU tests do
not establish GPU throughput, driver compatibility or numerical acceptance.
The equality check needs deterministic XPU kernels for the repeated training
sequence.

## Throughput and host memory

Measured on four Arc Pro B70 cards (28 layers, hidden 1536, sequence 4096,
bf16): compiled flex attention, recomputation off at micro-batch 1 and fused
AdamW lifted one card from 5.9k to 9.8k tokens per second, and
`runtime.parallel.mode: zero1` over xccl kept 93 percent of that on four cards
(36.5k; zero2 at micro-batch 2 gives the same 36.7k), where the host-staged `replicated` merge kept 62 percent. Larger
micro-batches did not help. See `klab runtime tune` and the hints printed by
`klab inspect --explain`.

A process that can see several Arc cards mirrors every GiB of its device memory
in host RAM. Lab confines each rank to its own card (`ZE_AFFINITY_MASK`); in your
own scripts, set it before the first device call, and never set it to an empty
value. `PYTORCH_ALLOC_CONF=expandable_segments:True` avoids the mirror too but
stalls xccl collectives.

Each rank keeps only its shard of the model's weights on its card. On the same
model a `zero1` run holds 26.8 GiB on every 32 GiB card, fresh or resumed (27.7
after a restore), and a resumed run trains at the fresh rate (36.5k tokens per
second).

Every buffer an xccl collective exchanges between Arc cards stays resident in host
memory for the life of the process (`drm-resident-gtt` in a rank's
`/proc/PID/fdinfo`), so host memory, not device memory, is what a sharded run on
several cards runs out of. A resume therefore restores the optimizer state without
a collective: the primary cuts each checkpoint tensor on the host and hands every
rank only its own slice over its pipe. A rank refuses a slice that is not its
shard's shape, and the ranks' checksums must add up to the checkpoint tensor's.
Resumed from a real checkpoint of that model, a run leaves 38 GB of 96 GB
available while it trains (24 GB when the restore scattered and gathered the state)
and 35 GB during a checkpoint write.

The Level Zero GPU driver matters more than any Lab setting. With
`libze-intel-gpu1` 26.40.40196.8 every xccl collective above about 1 MiB hangs in
`zeMemGetIpcHandle` (each rank spins a core, the kernel log stays clean); with
26.27.39122.14 the same collectives pass from 1 to 512 MiB. Check the installed
version before a sharded run, and pin it against unattended upgrades. Stop a
sharded run with SIGTERM or the `CANCEL` file: a rank killed with SIGKILL in the
middle of device work can leave its card's copy engine wedged until the kernel
resets it (a `bcs` job timeout in the kernel log), and the next run then hangs
while loading weights onto that card.

With `runtime.memory.spill_guard.enabled` on (the default) and a PyTorch XPU
allocator that supports the limit, every rank is capped at
`runtime.memory.max_device_memory_fraction` of its card (0.9 by default).
An allocation failure during an update names the setting when that cap is
active. A worker error also identifies its device. If the guard is disabled,
Lab does not install the allocator cap on any rank, so over-commit can spill
into host memory and stall the card again. On the B70 box,
`zero1` at micro-batch 2 (27.6 GiB live against a 28.7 GiB limit) and `zero1` with
4x-sized Engram tables (whole weights and whole gradients of 25M table rows on each
card) do not fit a 32 GiB card and now say so. Micro-batch 2 is no faster than
micro-batch 1 here (36.0k against 36.5k tokens per second), so stay at micro-batch
1 with `zero1`. Larger tables need a mode that shards more than the optimizer
state (`zero2`, `fsdp`); that is not measured here.

For memory-bound or multi-card Arc Pro B70 runs, Lab also ships five XPU-friendly
training capabilities documented in their respective guides:

- **FFN-only recomputation with FlexAttention:** `runtime.memory.activation_checkpointing.strategy: ffn_only` wraps only the feed-forward sub-block so `attention.implementation: flex` and `runtime.compile_transformer_blocks: true` combine without triggering `pytorch/pytorch#166926` ([activation recomputation](memory.md#activation-recomputation)).
- **Pure BF16 master weights with stochastic rounding:** `runtime.master_weight_dtype: bf16_sr` halves resident weight memory (2 bytes/param) under `replicated`, `zero1`, and `zero2` with resume-exact FP32-register updates ([reduced-precision storage](memory.md#reduced-precision-storage)).
- **Hybrid Muon+AdamW:** `optimizer.name: muon_adamw` runs 5-step BF16 Newton-Schulz Muon on 2D hidden block matrices (splitting fused QKV and SwiGLU gate/up slices) with whole-matrix rank ownership under `zero1` and `zero2` over `xccl` ([sharded training](training.md#shard-the-model-across-the-devices)).
- **UltraMemV2 Product-Key Memory (`ffn.ultramem_v2`):** static-shape Tucker-core PKM blocks with `bf16` memory-parallel sharding across XPU ranks (`rows_per_rank` rows per card, compact activation collectives, local FP32 sparse row-wise Adagrad, and zero dense gradient or Adam/Muon moment bytes) ([UltraMemV2](architecture.md#ultramemv2-product-key-memory)).
- **Sparse & Tiered-NVMe Engram (`memory_storage: tiered_nvme`):** sparse row-wise Adagrad by default (`bf16` or `fp8_e4m3_rowscale` on NVMe via `O_DIRECT`/`POSIX_FADV_DONTNEED`, zero page-cache bloat), one Rank-0 Zipfian Hot Cache bounded by `memory_hot_cache_gib` (e.g., 16 GiB inside `MemoryMax=84G`) seeded from `sizing.json`, CPU lookahead prefetch over async H2D/D2H, and incremental NVMe checkpoints scaling cleanly to 40B+ Engram parameters ([Engram memory](engram.md#tiered-nvme-offloading-memory_storage-tiered_nvme)).
- **XPU worker environment defaults & 60B Quad-B70 reference config:** when confining or spawning XPU ranks, Lab exports `device_visibility.XPU_WORKER_ENV_DEFAULTS` (`CCL_SYCL_{ALLREDUCE,REDUCE_SCATTER,ALLGATHERV,BROADCAST,ALLTOALL}_TMP_BUF=1`, `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`, and `TORCHINDUCTOR_COMPILE_THREADS=1`) alongside per-rank `ZE_AFFINITY_MASK` (preserving explicit user overrides). See `configs/quad_b70_60b_hybrid_wsd.yaml` for a validated 4× Arc Pro B70 configuration combining GQA FlexAttention, `ffn_only`, `bf16_sr`, `muon_adamw` (`lr_schedule: wsd`), 1-block MTP (`model.mtp_heads: 1`), 18B `ultramem_v2` PKM, and 40B `tiered_nvme` Engram.
