<p align="center">
  <img src="docs/assets/klab-banner.svg" alt="Kybern Model Lab: any model, real experiments" width="100%">
</p>

<p align="center">
  <a href="https://github.com/supernovae/model-lab/actions/workflows/ci.yml"><img src="https://github.com/supernovae/model-lab/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&amp;logoColor=white" alt="Python 3.14"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-7ceac4" alt="MIT license"></a>
</p>

<p align="center">
  <a href="docs/build.md">Build a model</a> ·
  <a href="docs/lab-mode.md">Test a change</a> ·
  <a href="docs/researching-with-model-lab.md">Research guide</a> ·
  <a href="#supported-features-matrix">Supported features</a> ·
  <a href="docs/README.md">All guides</a>
</p>

Kybern Model Lab (`klab` on the command line) is a workbench for building and
studying language models. You describe a model, its data and its training in
YAML, and Lab prepares the data, trains, evaluates and keeps a verifiable record
of every run. When you want to know whether a change helps, Lab trains it
against a baseline on the same data and shows you what moved: held-out loss,
behavioral probes, generations and the weights themselves.

Lab builds dense, mixture-of-experts, UltraMemV2 product-key memory,
Engram memory-augmented and sparse-attention decoders, from a CPU smoke test to
a long multi-GPU run, and takes them through instruction tuning, distillation,
preference tuning and export to Hugging Face.

## Install

You need Python 3.14 and [uv](https://docs.astral.sh/uv/).

```sh
git clone https://github.com/supernovae/model-lab.git
cd model-lab
uv sync --locked --extra cpu --dev
. .venv/bin/activate
export KLAB_WORK_DIR="$HOME/.local/share/klab"
```

This works on Linux, WSL2 and macOS. Activate `.venv` in each new terminal, or
run `.venv/bin/klab` directly. `KLAB_WORK_DIR` is where Lab keeps corpora,
prepared data, runs and records; it should live outside the checkout.

`--extra cpu` installs PyTorch. It does not decide where a model runs: that is
the config's `runtime.backend`. For a GPU, set up its environment once with the
[runtime guide](docs/runtime.md). To run without a local Python, use the
[container images](docs/containers.md). Add `--extra pdf` to acquire PDF corpus
sources ([source kinds](docs/corpus-preparation.md#source-kinds)).

## Build a model

Five commands turn a text corpus into a model you can sample from. Start from
the example, then swap in your own files:

```sh
cp -r examples/build-local-text "$KLAB_WORK_DIR/my-model"
cd "$KLAB_WORK_DIR/my-model"
klab tokenizer train tokenizer.yaml
klab inspect model.yaml
klab data prepare model.yaml
klab train model.yaml --run-id first
klab generate first --runs-dir work/runs --prompt "The baker counts"
```

The [build guide](docs/build.md) explains each step and the fields to change
for your corpus, model size and hardware.

## Test a change

Write the change as a small file and compare it with a baseline:

```sh
cat > wider-ffn.yaml <<'YAML'
kind: delta
question: Does a wider feed-forward help at the same token budget?
set:
  model.ffn_dim: 384
YAML
klab try wider-ffn.yaml --vs model.yaml
klab report TRY_ID
```

`try` trains both arms on the same data, scores them on the same held-out
split, runs a fast set of behavioral probes and writes one record. `report`
reads it back. The [lab mode guide](docs/lab-mode.md) covers seeds, probe tiers
and resource limits.

| Question | Command |
| --- | --- |
| Does this change help? | `klab try DELTA.yaml --vs BASELINE.yaml` |
| What happened? | `klab report TRY_ID` |
| How does it behave on deeper checks? | `klab probe TRY_ID --config standard` |
| How does it compare with other results and public models? | `klab compare TRY_ID --references` |
| What is going on inside the weights? | `klab explore TRY_ID` |
| Can I look at it all in a browser? | `klab dashboard` |

![The dashboard home page: the latest verdict and suggested next steps](docs/assets/dashboard-home.png)

## Hardware

| Hardware | Engine and backend |
| --- | --- |
| CPU | PyTorch, `cpu` |
| NVIDIA GPU | PyTorch, `cuda` |
| AMD GPU | PyTorch, `rocm` |
| Intel GPU | PyTorch, `xpu` ([setup](docs/intel-xpu.md)) |
| Apple Silicon | PyTorch, `mps`; or the MLX engine, `metal` ([setup](docs/macos-mlx.md)) |

A run uses one host. Several GPUs on that host can share one run, and the
[worker queue](docs/workers.md) runs independent jobs on other machines.

## What Lab covers

| Area | What you get | Guide |
| --- | --- | --- |
| Architecture | Dense (`sdpa`/`flex`), grouped-query, sliding-window, sparse long-context and latent attention; mixture-of-experts; UltraMemV2 Tucker-core product-key memory; n-gram and byte memory tables; per-layer schedules; named presets scaled to a parameter count; parts from your own packages | [Architecture](docs/architecture.md) |
| Data | Local text and chat, pinned Hugging Face datasets, a reusable binary token store, semantic-cluster (`semantic_knn`) coherent ordering, offline Rho-1 selective token weighting, and corpus preparation for 10B+ token mixtures | [Datasets](docs/datasets.md) |
| Training | Checkpoints you can verify, resume and promote; AdamW, hybrid Muon+AdamW, Adafactor and sparse row-wise Adagrad; pure BF16 master weights with stochastic rounding (`bf16_sr`); memory planning; block and FFN-only activation recomputation and offload; multi-GPU ZeRO-1/2, FSDP and memory parallelism | [Training](docs/training.md) |
| Post-training | Instruction tuning, distillation, preference optimization, chat templates and Hugging Face export | [Post-training](docs/post-training.md) |
| Evaluation | Held-out loss, probe tiers with verdicts, standard benchmarks, comparison with public reference models | [Probes](docs/probes.md) |
| Inspection | Per-token loss, attention maps, expert routing, memory lookups, chat, a local HTTP API and a dashboard | [Models](docs/models.md) |
| Scheduling | Independent runs, matrices and worker queues on local machines, Colab or rented GPUs | [Experiments](docs/experiments.md) |

See the [supported features matrix](#supported-features-matrix) below for engine,
backend and multi-GPU compatibility.

## Supported features matrix

| Capability | PyTorch (`cpu` / `cuda` / `rocm` / `xpu`) | PyTorch (`mps`) | MLX (`metal`) | Multi-GPU (`runtime.parallel.mode`) | Guide |
| --- | --- | --- | --- | --- | --- |
| Dense, sliding-window & GQA attention | Yes (`sdpa` / `flex` on dense, including GQA) | Yes (`sdpa` on dense) | Dense & `block_sparse` only (equal Q/KV heads) | `replicated`, `zero1`, `zero2`, `fsdp` | [Architecture](docs/architecture.md#attention) |
| Latent (`mla`) & sparse (`block_sparse`, `local_selected`) attention | Yes (`local_selected` supports GQA) | Yes | `block_sparse` only | `replicated`, `zero1`, `zero2`, `fsdp` | [Sparse attention](docs/sparse-attention.md) |
| Dense SwiGLU & routed `moe` feed-forward | Yes | Yes | Dense SwiGLU only | `replicated`, `zero1`, `zero2`, `fsdp` | [Architecture](docs/architecture.md#feed-forward) |
| UltraMemV2 Tucker-core PKM (`ffn.ultramem_v2`, `shared_pool_group`, sparse row-wise Adagrad) | Yes (`torch.compile` static-shape) | Yes | No | Memory parallelism over `zero1`, `zero2`, `fsdp` (`rows_per_rank` `bf16` shards) | [UltraMemV2](docs/architecture.md#ultramemv2-product-key-memory) |
| Engram lexical memory (`ngram`, `byte`, `sparse_row_adagrad` default / `adamw` opt-in, `tiered_nvme`) | Yes (`device` & `tiered_nvme` `bf16` / `fp8_e4m3_rowscale`, `O_DIRECT`/`MADV_DONTNEED`, Zipfian Hot Cache, lookahead prefetch, incremental NVMe checkpoints) | Yes (`device`) | `ngram` & `byte` (`device`, `adamw`) | `device`: `replicated`, `zero1`, `zero2`, `fsdp`; `tiered_nvme`: `zero1`, `zero2`, `fsdp` (single Rank-0 Hot Cache) | [Engram memory](docs/engram.md) |
| Per-layer schedules (`model.layers`) & external `klab.components` | Yes | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [Components](docs/components.md) |
| `adamw` & `adafactor` optimizers | Yes | Yes | `adamw` only | `adamw`: `replicated`, `zero1`, `zero2`, `fsdp`; `adafactor`: `replicated` | [Memory](docs/memory.md#adafactor) |
| Hybrid Muon+AdamW (`optimizer.name: muon_adamw`) | Yes (5-step BF16 Newton-Schulz, fused QKV/gate-up splitting) | No | No | `replicated`, `zero1`, `zero2` (whole-matrix rank ownership) | [Training](docs/training.md#shard-the-model-across-the-devices) |
| Pure BF16 master weights with SR (`runtime.master_weight_dtype: bf16_sr`) | Yes (resume-exact SR in FP32 registers) | Yes | No | `replicated`, `zero1`, `zero2` | [Reduced-precision storage](docs/memory.md#reduced-precision-storage) |
| BF16 gradients & BF16 optimizer moments (`gradient_dtype: bf16`, `state_dtype: bf16`) | Yes (resume-exact SR) | Yes | No | `state_dtype: bf16`: `replicated`, `zero1`, `zero2`; `gradient_dtype: bf16`: single device | [Reduced-precision storage](docs/memory.md#reduced-precision-storage) |
| Activation recomputation (`transformer_block`, `transformer_block_and_attention`, `ffn_only`) | Yes (`ffn_only` enables `attention.implementation: flex` + `compile_transformer_blocks`) | Yes | `transformer_block` | `replicated`, `zero1`, `zero2`, `fsdp` | [Activation recomputation](docs/memory.md#activation-recomputation) |
| Optimizer state offload & activation offload | Yes | Yes | No | `replicated` (single device for activation offload) | [Memory](docs/memory.md#optimizer-state-offload) |
| Chunked output head (`output_head_chunk_tokens`) & factored head (`output_head_rank`) | Yes | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [Memory](docs/memory.md#chunked-output-head) |
| Semantic-cluster ordering (`sequence_order.kind: semantic_knn`) & offline Rho-1 token weighting (`klab data score-rho1`, `training.token_loss_weighting: rho1`) | Yes (multi-core `EncoderPool` MinHash+SimHash LSH+NN-TSP; `fp16`/`uint8` manifest-bound Rho-1 weights) | Yes | `semantic_knn` only (`rho1` requires PyTorch) | `replicated`, `zero1`, `zero2`, `fsdp` | [Token store](docs/token-store.md#semantic-cluster-ordering-kind-semantic_knn) |
| Warmup-Stable-Decay (`optimizer.lr_schedule: wsd`) & branchable cooldowns (`--wsd-decay-tokens`) | Yes (`1 - sqrt(t / T_decay)`, simultaneous YaRN context & `dense -> local_selected` promotion) | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [Training](docs/training.md#warmup-stable-decay-wsd--branchable-cooldowns) |
| 1-Block Multi-Token Prediction (`model.mtp_heads: 1`) & MTP self-speculative decoding (`--mtp-draft`) | Yes (reuses chunked output head; lossless greedy `MTPSpeculation`) | Yes | No | `replicated`, `zero1`, `zero2`, `fsdp` | [Architecture](docs/architecture.md#multi-token-prediction-mtp) |
| Agentic tool calling (`control_protocol: agentic_v1`, `model.role_embeddings`, STI literal packing, `klab chat --tools`, `klab eval --tool-use`, vLLM `chat_template.jinja`) | Yes (atomic IDs `4..19`, Engram turn/tool boundary resets, FSM `ToolCallLogitsProcessor`, `hf_remote_code` export) | Yes | Tokenizer/data/export (`role_embeddings` & constrained decoding require PyTorch) | `replicated`, `zero1`, `zero2`, `fsdp` | [Post-training](docs/post-training.md#agentic-tool-calling-and-security-hardening-agentic_v1) |
| Discrete thinking budgets (`<\|effort_none\|low\|med\|high\|>`), Interleaved Thinking, Reverse Speculative Decoding (`klab data distill-rsd`), & GRPO/RLVR (`klab rlvr`) | Yes (budget enforcer, active-turn thinking retention, `P_student` RSD resampling, MTP-accelerated GRPO with frozen Engram/PKM tables & post-solution overthinking penalty) | Yes | Data/template only (RSD & RLVR require PyTorch) | Single-device RLVR/RSD; multi-device SFT on RSD outputs | [Post-training](docs/post-training.md#verifiable-reward-grpo-rlvr) |

## Where models live

Lab is the engine. A model's declarations can live in any Git repository: clone
it, `cd` into the project and run `klab`. [Kybern
Workshop](https://github.com/supernovae/kybern-workshop) holds the projects
Kybern runs, ready to copy. See [keeping a model in its own
repository](docs/build.md#4-keep-the-model-in-its-own-repository).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md). Planned work is in the
[roadmap](ROADMAP.md) and in [GitHub issues](https://github.com/supernovae/model-lab/issues).
Agents working in this repository follow [AGENTS.md](AGENTS.md).

Lab is [MIT licensed](LICENSE). Datasets keep their own licenses.
