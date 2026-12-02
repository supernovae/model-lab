<p align="center">
  <img src="docs/assets/klab-banner.svg" alt="Kybern Model Lab: any model, real experiments" width="100%">
</p>

<p align="center">
  <a href="https://github.com/supernovae/model-lab/actions/workflows/ci.yml"><img src="https://github.com/supernovae/model-lab/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&amp;logoColor=white" alt="Python 3.14"></a>
  <a href="docs/runtime.md"><img src="https://img.shields.io/badge/Backends-CUDA%20%C2%B7%20ROCm%20%C2%B7%20XPU%20%C2%B7%20Metal%20%C2%B7%20CPU-0f172a" alt="Backends"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-7ceac4" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#capabilities">Capabilities</a> ·
  <a href="#hardware">Hardware</a> ·
  <a href="#install">Install</a> ·
  <a href="docs/build.md">Build a model</a> ·
  <a href="docs/lab-mode.md">Test a change</a> ·
  <a href="docs/researching-with-model-lab.md">Research guide</a> ·
  <a href="docs/README.md">All guides</a>
</p>

**Kybern Model Lab (`klab`)** is an open-source language model engineering and experimentation platform. Declare your architecture, data mixture, training schedule, and evaluation protocol in YAML—Lab prepares the corpus, trains and shards the model, scores behavioral and mechanistic probes, and seals every run into a reproducible record.

From rapid single-GPU ablations to **60B+ hybrid sparse-memory models** on commodity multi-GPU workstations (`4× Intel Arc Pro B70`, `AMD Instinct ROCm`, `NVIDIA CUDA`, `Apple Silicon`), Lab takes models end-to-end through pretraining, long-context promotion, distillation, RLVR, and Hugging Face / vLLM export.

---

## Capabilities

| Area | Capabilities | Guide |
| --- | --- | --- |
| **Architectures** | Dense, GQA, MLA & 32K–131K sparse attention; Mixture-of-Experts; Shared-KV looped trunks; subspace-partitioned residual streams; custom `klab.components` | [Architecture](docs/architecture.md) |
| **Sparse & Fast-Weight Memory** | `UltraMemV2` Tucker-core Product-Key Memory; rank-`r` fast-weight operators; `40B+` NVMe/RAM-tiered Engram tables (`O_DIRECT`, hot cache, async H2D prefetch) | [Engram](docs/engram.md) |
| **Corpus & Token Pipelines** | 10B–300B+ release builder with rights & template-aware dedup; `agentic_v1` BPE; `semantic_knn` ordering; Rho-1 & token-surprise routing sidecars | [Datasets](docs/datasets.md) |
| **Distributed Training** | ZeRO-1/2, FSDP & sharded PKM pools; Muon+AdamW & sparse row Adagrad; pure `bf16_sr` stochastic-rounded weights; Warmup-Stable-Decay (`WSD`) branching | [Training](docs/training.md) |
| **Post-Training & Reasoning** | STI-hardened tool SFT (`role_embeddings`); Reverse Speculative Decoding (`distill-rsd`); DPO preference tuning (`kind: preference`); GRPO/RLVR (`klab rlvr`); HF & vLLM export | [Post-training](docs/post-training.md) |
| **Research Telemetry & Probes** | Paired `try` & multi-seed `sweep` comparisons; tiered behavioral probes; GRMC compartmentalization (`SSI`, RankMe, `eta_head`, GSNR) & vector paper plots | [Probes](docs/probes.md) |
| **Inspection & Serving** | 1-block MTP self-speculative decoding; weight & activation explorer; constrained tool chat (`<\|effort_*\|>`); local HTTP API; live web dashboard | [Dashboard](docs/dashboard.md) |
| **Orchestration** | Hardware preflight & memory planner; live `klab runtime status` advisories; local, SSH, Colab & rented-GPU worker queues | [Workers](docs/workers.md) |

---

## Hardware

Runs execute natively on a single laptop, a PCIe multi-GPU workstation, or a datacenter node—and scale across independent machines via the [worker queue](docs/workers.md).

| Capability | CUDA / ROCm / XPU | Apple MPS | Apple MLX | CPU |
| --- | :---: | :---: | :---: | :---: |
| Dense, GQA & Sparse Attention | ✓ | ✓ | Dense / Block | ✓ |
| MoE, PKM & Fast-Weight Operators | ✓ | ✓ | — | ✓ |
| Device & Tiered-NVMe Engram (`40B+`) | ✓ | Device | Device | ✓ |
| `bf16_sr`, Muon+AdamW & `torch.compile` | ✓ | `bf16_sr` | — | ✓ |
| Multi-GPU (`replicated` / `zero1` / `zero2` / `fsdp`) | ✓ | — | — | — |
| SFT, RSD Distillation, RLVR & Probes | ✓ | SFT / Probes | `next_token` SFT | ✓ |

Full precision, offload, and sharding compatibility: **[Supported features matrix](docs/runtime.md#supported-features-matrix)** · [Intel Arc XPU](docs/intel-xpu.md) · [MLX on Apple Silicon](docs/macos-mlx.md) · [Container images](docs/containers.md).

---

## Install

Requires Python 3.14 and [uv](https://docs.astral.sh/uv/) on Linux, WSL2, or macOS:

```sh
git clone https://github.com/supernovae/model-lab.git
cd model-lab
uv sync --locked --extra cpu --dev
. .venv/bin/activate
export KLAB_WORK_DIR="$HOME/.local/share/klab"
```

`KLAB_WORK_DIR` stores corpora, prepared token caches, checkpoints, and experiment records outside Git. `--extra cpu` installs a local development PyTorch; register GPU environments (`cuda`, `rocm`, `xpu`, `mps`, `metal`) once with the [runtime guide](docs/runtime.md) or run via [containers](docs/containers.md). Add `--extra pdf` for PDF corpus ingestion or `--extra plots` for vector paper figures.

---

## Build a model

Five commands take a raw text corpus to a trained checkpoint you can sample from:

```sh
cp -r examples/build-local-text "$KLAB_WORK_DIR/my-model"
cd "$KLAB_WORK_DIR/my-model"
klab tokenizer train tokenizer.yaml
klab inspect model.yaml
klab data prepare model.yaml
klab train model.yaml --run-id first
klab generate first --runs-dir work/runs --prompt "The baker counts"
```

See [Build a model](docs/build.md) to customize tokenizer vocabulary, model scale, and target hardware.

---

## Test a change

Express an architectural or hyperparameter hypothesis as a minimal delta and score it head-to-head against a baseline:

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

`try` trains both arms on identical data, evaluates held-out loss and fast probes, and writes one sealed comparison record ([lab mode](docs/lab-mode.md)).

| Workflow | Command |
| --- | --- |
| Test one change against a baseline | `klab try DELTA.yaml --vs BASELINE.yaml` |
| Confirm across values or paired seeds | `klab sweep SWEEP.yaml` |
| Inspect the sealed comparison report | `klab report TRY_ID` |
| Escalate to deeper behavioral probes | `klab probe TRY_ID --config standard` |
| Screen Iso-FLOP ledgers & render paper plots | `klab grmc advise --exp EXP_ID` |
| Compare against pinned reference models | `klab compare TRY_ID --references` |
| Explore checkpoint internals & routing | `klab explore TRY_ID` |
| Browse runs, advisories & verdicts live | `klab dashboard` |

![The dashboard home page: the latest verdict and suggested next steps](docs/assets/dashboard-home.png)

---

## Where models live

Lab is the engine; model definitions, datasets, and research campaigns live cleanly in their own Git repositories. [Kybern Workshop](https://github.com/supernovae/kybern-workshop) hosts Kybern's reference model recipes and ablation suites—clone a recipe, validate it with `klab config validate DIR`, and run. See [keeping a model in its own repository](docs/build.md#4-keep-the-model-in-its-own-repository).

## Contributing

Read [CONTRIBUTING.md](CONTRIBUTING.md) and the [roadmap](ROADMAP.md), or browse open [GitHub issues](https://github.com/supernovae/model-lab/issues). Autonomous and interactive coding agents working in this repository follow [AGENTS.md](AGENTS.md).

Kybern Model Lab is [MIT licensed](LICENSE). Datasets retain their respective licenses.
