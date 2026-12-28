# Working in Kybern Model Lab

Instructions for agents changing `model-lab` (`klab`) or running experiments with it.

## 1. Scope & Fast Orientation

- **Engine vs. projects:** `model-lab` provides the model/component framework, data preparation, training engines, evaluation probes, telemetry ledgers and CLI (`klab`). Named model recipes, datasets and study records belong in [Kybern Workshop](https://github.com/supernovae/kybern-workshop) or the user's own repository.
- **Read before editing:** Check [`README.md`](README.md), [`ROADMAP.md`](ROADMAP.md), and the relevant page in [`docs/README.md`](docs/README.md). Inspect `git status` first; use a separate Git worktree whenever an active run depends on a checkout.
- **Work root & small commits:** All generated outputs live outside Git under `--work-dir`, `KLAB_WORK_DIR`, or `$XDG_DATA_HOME/klab` (`~/.local/share/klab`). Only disposable fixtures belong in `/tmp`. Check in declarations, summaries and code—never weights, token arrays or corpora.
- **Paid compute:** Rented GPUs and hosted providers cost money. Never launch or extend paid compute without explicit authorization for that task; route authorized remote work through [workers](docs/workers.md).

## 2. From Idea to Scale: Gate -1 Through Gate 3

Let sealed `klab` records carry evidence—do not write proposal or approval documents.

### Gate -1 — Check Existing Evidence & Cheap Predictors First
**Spend gradient descent only on unresolved empirical questions capable of changing the next engineering action.** Reuse qualified configs, bases, and checkpoints and advance directly to intended scale when existing receipts support it; reserve Gate 0–2 baby-step screening for genuinely unproven mechanisms or opt-in ablations.

| Question | Cheapest Informative Mechanism (Run Before Training) |
| --- | --- |
| Vocabulary size, compression & tied-embedding cost | `klab corpus tokenizer-bakeoff --model-config CONFIG.yaml` (or `--hidden-dim`) |
| Parameter / VRAM fit, active FLOPs & compiled shapes | `klab inspect CONFIG.yaml --explain` and `klab stage CONFIG.yaml --through warmup` |
| Engram table sizing / hot-cache hit rate | `klab data engram-sizing` / existing packing receipts |
| Generator vs. verifier vs. retrieval blame | Frozen candidate oracle / cross-lobe replay (`klab eval` on locked checkpoints) |
| Graph lookup vs. learned path selection | Deterministic seed-table / BFS traversal baseline (`epistemic_assay`) |
| Missing SFT pattern vs. base language prior | Corpus coverage & error-bucket audit -> targeted additive SFT or WSD continuation |

### Gate 0 — Wire, Shape & Throughput Smoke (`inspect` -> `stage`)
Change **one variable** per ablation. Verify parameter/memory fit, zero `torch.compile` graph breaks inside blocks, finite gradients, host RSS headroom, and steady-state `tokens/s`:

```sh
klab inspect CONFIG.yaml --explain
klab stage CONFIG.yaml --through warmup --runtime RUNTIME_ID --output "$KLAB_WORK_DIR/stage-smoke"
```

Any change regressing `tokens/s` by `> 5%` at matched active FLOPs must state the exact FLOP/bandwidth tradeoff or be dropped.

### Gate 1 — Fast Screening (`try` & Early Phase-Transition Advisories)
Screen unproven single changes in the [activated environment](README.md#install):

```sh
klab try DELTA.yaml --vs BASELINE.yaml
klab report TRY_ID
```

`try` scores both arms on the same held-out split, runs fast [probes](docs/probes.md), and writes one sealed comparison ([lab mode](docs/lab-mode.md)). Follow `probe.verdict.action` (`abandon`, `tweak`, `rerun` on missing evidence/`leakage`, `escalate`/`longer_run`, `compare`/`report`). For hybrid sparse-memory / fast-weight / gradient-routed runs (`evaluation.grmc.enabled: true`, `logging.paper_ledger.enabled: true`), screen 150M–300M token sprints with `klab grmc advise --exp EXPERIMENT_ID` and act on structured `warn`/`EARLY_STOP_CANDIDATE` flags (`erank_collapse` `< 0.20`, `pkm_slot_collapse` `> 0.85` at `step >= 10`, `ssi_non_positive` `<= 0` when required, `throughput_regression` `> 10%`, or non-finite loss).

### Gate 2 — Paired-Seed & Matched-FLOP Confirmation (`sweep` & `probe`)
A single-seed gain is within-run noise. Confirm unproven winners across paired seeds (`seeds: [1, 2, 3]`) at matched active FLOPs/token:

```sh
klab sweep SWEEP.yaml
klab probe CANDIDATE --vs BASE --config standard
```

Verify surgical memory interventions (`full` vs `zero_engram` vs `zero_all_memory`) on hybrid models. Touch the held-back final split (`klab probe CANDIDATE --vs BASE --config final`, `klab compare --final A B`) **at most once**, after choosing a candidate. Use `klab compare RESULT --references` for pinned public models (`ref:NAME` is never a `--vs` baseline) and `klab explore RUN` to inspect internals.

### Gate 3 — Scale Up & Get Out of the Way (`preflight` -> `train`)
Once a base passes confirmation, stop churning hyperparameters:
1. Run [pretraining preflight](docs/pretraining-preflight.md) and size storage before multi-day runs (add wall-time limits only if requested).
2. Train open-ended schedules (`optimizer.lr_schedule: wsd`), branching cooldowns (`--wsd-decay-tokens`) into separate run IDs rather than mutating the main trunk.
3. Monitor passively with `klab runtime status TARGET --json` across `train`, `stage`, `score-rho1`, `engram-sizing`, `distill-rsd`, and `rlvr`. Surface `warn` and `pivot` `advisories` to the owner with options—**never silently mutate or restart a running job**.
4. Stop cleanly via Ctrl-C, SIGTERM, or the printed `CANCEL` file—never `SIGKILL` during a checkpoint write.

## 3. Scientific Hygiene & Honest Records

- **One knob per comparison:** Never bundle data, schedule, and architecture changes into one ablation, or silently alter batch, tokenizer, seed, precision, token budget, or held-out data (`NOT_COMPARABLE` is never promoted).
- **Protocol & path identities:** A changed protocol is a new experiment with a new identity; paths are locations, not identities. Keep preparation, training, evaluation, and generation measurements separate.
- **Protect spent budgets & external data:** Never reset a spent budget, modify an active run, or delete data you did not create.
- **Report three numbers side-by-side** for hybrid/sparse models in tables, reports, and commit messages: **Active Params (FLOP-bearing)**, **Sparse Lookup Params (PKM + Engram)**, and **Active FLOPs / Token**.
- **Reference-model decontamination:** Any checkpoint used for offline token scoring (`klab data score-rho1`, `klab data score-routing`) must be trained strictly on clean pretraining data with matching tokenizer identity—never on evaluation benchmarks.
- **Keep negative, interrupted and failed results:** Refresh ledgers/plots (`klab grmc plots --exp EXPERIMENT_ID --output DIR`) without deleting failed runs; negative ablations are primary evidence.
- **Protect probe & held-out integrity:** Reserve `--config final` for one-shot confirmation. Never edit probe items, prompts, or thresholds to make an idea pass (`guard.overfit_suspected`); legitimate probe-suite edits require a `SUITE_VERSION` bump. Unit fixtures prove wiring, not model quality.

## 4. Hardware, Kernel & Memory Non-Negotiables

1. **Static shapes inside compiled blocks:** Never place Python data-dependent branches (`if tensor.item():`), variable-length boolean indexing (`x[mask]`), or dynamic-shape ops (`torch.bincount`) inside compiled blocks or per-step loss reductions. Use static-shape masked arithmetic and `torch.autograd.Function` ops.
2. **Never materialize `(B, S, D, D)` or full `[B, S, V]` intermediates:** Apply rank-`r` fast-weight operators as `(B, S, D) -> (B, S, r) -> (B, S, D)`, tile windowed pointer/attention heads, and use `output_head_chunk_tokens` for large vocabularies.
3. **Respect host RAM limits (e.g., `MemoryMax=84G`, zero swap):** Never load multi-tens-of-GiB Engram tables into Python heap; use `tiered_nvme` (`o_direct` or `madvise` `MADV_RANDOM` + `MADV_DONTNEED`), bounded hot caches, and pinned H2D prefetching.
4. **Device-clean code:** Support `xpu`, `cuda` (`rocm` via HIP/CUDA APIs), `mps`, and `cpu` (`mlx` via `metal`) with no hardcoded `cuda:0`.
5. **Measure before changing hardware levers:** Benchmark on the actual hardware (`klab runtime tune`, `klab runtime attention`, `klab stage --through warmup`). Never downgrade tuned settings (`attention.implementation`, `runtime.parallel`, `master_weight_dtype: bf16_sr`, `activation_checkpointing`, `checkpoint.background`, `memory_prefetch_workers`, sparse LR scales) toward generic H100/NVLink defaults without a measured win on that target machine.

Register accelerator interpreters via `klab runtime env` and pass `--runtime ID` (never `--sync` `--extra cpu` into a vendor GPU environment):

| Backend | Typical Hardware | Key Execution Levers & Guardrails | Guide |
| --- | --- | --- | --- |
| `xpu` | Intel Arc Pro B-series / A-series (PCIe + GDDR6) | `compile_transformer_blocks: true`, `attention.implementation: flex` (4K) / `local_selected` (32K+), `parallel.mode: zero2`, `master_weight_dtype: bf16_sr`. Avoid `torch.use_deterministic_algorithms(True)` and unnecessary full-block recompute when activations fit VRAM. Preserve Lab's per-rank `ZE_AFFINITY_MASK` and `device_visibility.XPU_WORKER_ENV_DEFAULTS` (`CCL_SYCL_{ALLREDUCE,REDUCE_SCATTER,ALLGATHERV,BROADCAST,ALLTOALL}_TMP_BUF=1`, `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`, `TORCHINDUCTOR_COMPILE_THREADS=1`). | [Intel Arc](docs/intel-xpu.md), [Containers](docs/containers.md#intel-xpu) |
| `rocm` | AMD Instinct (MI300X / MI355X) & Radeon | Provisioned ROCm PyTorch (`runtime.backend: rocm`). Test `memory_storage: device` vs `tiered_nvme` and tune `parallel.mode` + `attention.implementation` via `klab runtime attention CONFIG --json`. | [Runtime](docs/runtime.md), [Containers](docs/containers.md#rocm) |
| `cuda` | NVIDIA Workstation (PCIe) & Datacenter (NVLink) | Match `parallel.mode` (`zero1` / `zero2` / replicas) and `checkpoint.background: true` to PCIe vs NVLink bandwidth; verify FP16/BF16 and compiled attention on target hardware. | [Runtime](docs/runtime.md), [Containers](docs/containers.md#cuda) |
| `mps` / `metal` | Apple Silicon | `engine: pytorch, backend: mps` (dense, GQA, MoE, Engram) or `engine: mlx, backend: metal` (dense & native block-sparse, FP32). | [MLX on Apple Silicon](docs/macos-mlx.md) |
| `cpu` | Dev, CI & small smoke runs | `uv sync --locked --extra cpu --dev`; use tiny budgets for deterministic wiring, identity and refusal tests. | [Test feedback](docs/test-speed.md) |

## 5. Engineering Contracts (No Sprawl)

- **One current path, options not versions:** Each operation has one public command and one schema—no compatibility readers, version adapters, aliases, or second runners. Update the format and every caller in the same PR and state what must be rebuilt. SQLite experiment stores have one schema (no in-place migrations). Add behavior as explicit config fields, never by bumping `schema_version`.
- **Reuse Lab primitives & proven libraries:** Hash JSON with `canonical_digest`, serialize with `canonical_json`, hash files with `sha256_file` (`klab.training.manifest`), check permissions with `verification_proofs.writable_by_others`. Never import private `_helpers` across modules; promote them first. Wrap established libraries (`litgpt`, `lm-evaluation-harness`, `llm-compressor`) where they fit.
- **No silent degradation:** Unverifiable caches, sidecars, or proofs fail loudly. Fix broken checks rather than weakening tests.
- **Tests earn their place:** Add one end-to-end public-path test and one key refusal test per feature (reuse `tests/*_fixtures.py`, e.g., `lab_fixtures.write_smoke_inputs`). Parametrize distinct branches, delete obsolete tests, keep tests laptop-sized, deterministic (no wall-clock sleeps), and isolated via `KLAB_WORK_DIR`.

## 6. Verify, Report & Hand Off

- **Environment & checks:** Run `uv run --locked` (add `--no-sync` inside provisioned vendor GPU environments; never install packages without authorization):

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest tests -q -m 'not slow and not mps and not mlx and not cuda and not rocm and not xpu and not network'
```

- **Targeted gates:** Run touched slow tests; keep `tests/test_corpus_recipe_shape.py` green on corpus changes; update the owning page in [`docs/README.md`](docs/README.md) and pass `tests/test_docs.py` on CLI/config/doc edits.
- **Inspectable training reports:** Give dashboard URL (`/run?store=<URL-encoded-path>&run=<ID>`), run-store path, model name, exact run ID, and fresh `klab runtime status` timestamp. Never report a stale `"running"` file as live, and keep training progress separate from checkpoint benchmark scores.
- **Reviewability & follow-ups:** Keep commits narrow; use parallel helpers only with disjoint file ownership and user-chosen models/concurrency. Publishing, history rewriting, and remote deletion require authorization. Record owner decisions and review dispositions on the PR/issue; open or link a scoped issue for unresolved work (no rolling backlog). Report passed, failed, and unrun checks plus `git diff --check` and `git status`.

## 7. Topic Playbooks

| Topic | Guide | Read when |
| --- | --- | --- |
| Hybrid & DarkMatter mechanisms | [docs/architecture.md](docs/architecture.md#darkmatter-hybrid-mechanisms) | configuring subspace buses, Shared-KV `trunk_loop`, `fast_weight` PKM, `gradient_routing`, `pointer_head` or `jepa_head` |
| Engram memory & NVMe offload | [docs/engram.md](docs/engram.md#size-the-tables) | sizing prime tables, hash heads, `tiered_nvme` (`o_direct`/`madvise`), hot caches or sparse Adagrad multipliers |
| Pretraining preflight | [docs/pretraining-preflight.md](docs/pretraining-preflight.md) | launching multi-day pretraining or diagnosing `klab preflight` / `--preflight` gates |
| Corpus near-duplicate screen | [docs/corpus-preparation.md](docs/corpus-preparation.md#template-aware-screening) | screening pairs that share issue/PR templates or boilerplate |
| Mixture quotas | [docs/corpus-preparation.md](docs/corpus-preparation.md#release-policy) | setting `release.mixture` / `policy.mixture`; run `klab corpus describe --tokenizer T --mixture TEMPLATE` once a tokenizer exists |
| Tokenizer byte sampling | [docs/corpus-preparation.md](docs/corpus-preparation.md#fitting-a-tokenizer-on-a-byte-sample) | setting `sampling` for `klab tokenizer train` (seeded hash, never a release prefix) |
| Probes & final split | [docs/probes.md](docs/probes.md#held-out-guard-and-the-held-back-final-split) | escalating probe tiers, guarding against probe overfitting, or running one-shot `--config final` |
