# Working in Kybern Model Lab

Instructions for agents changing `model-lab` (`klab`) or running experiments with it.

## 1. Scope & Fast Orientation

- **Engine vs. projects:** `model-lab` provides the model/component framework, data preparation, training engines, evaluation probes, telemetry ledgers and CLI (`klab`). Named model recipes, datasets and study records belong in [Kybern Workshop](https://github.com/supernovae/kybern-workshop) or the user's own repository.
- **Read before editing:** Check [`README.md`](README.md), [`ROADMAP.md`](ROADMAP.md), and the relevant page in [`docs/README.md`](docs/README.md). Inspect `git status` first; use a separate Git worktree whenever an active run depends on a checkout.
- **Work root & small commits:** All generated outputs live outside Git under `--work-dir`, `KLAB_WORK_DIR`, or `$XDG_DATA_HOME/klab` (`~/.local/share/klab`). Only disposable fixtures belong in `/tmp`. Check in declarations, summaries and code—never weights, token arrays or corpora.
- **Paid compute:** Rented GPUs and hosted providers cost money. Never launch or extend paid compute without explicit authorization for that task; route authorized remote work through [workers](docs/workers.md).

## 2. From Idea to Scale: The 4-Gate Experiment Loop

Optimize for fast, falsifiable iteration on small budgets, then **get out of the way** once a base configuration earns a larger run. Do not write proposal or approval documents—let sealed `klab` records carry the evidence.

### Gate 0 — Wire, Shape & Throughput Smoke (`inspect` -> `stage`)
Change **one variable** per delta or ablation rung. Before spending tokens, verify parameter/memory fit, zero `torch.compile` graph breaks inside blocks, finite gradients, host RSS headroom, and steady-state `tokens/s`:

```sh
klab inspect CONFIG.yaml --explain
klab stage CONFIG.yaml --through warmup --runtime RUNTIME_ID --output "$KLAB_WORK_DIR/stage-smoke"
```

Any change that regresses `tokens/s` by `> 5%` at matched active FLOPs must state the exact FLOP/bandwidth tradeoff or be dropped.

### Gate 1 — Fast Screening (`try` & Early Phase-Transition Advisories)
Screen single changes on local hardware in the [activated environment](README.md#install):

```sh
klab try DELTA.yaml --vs BASELINE.yaml
klab report TRY_ID
```

`try` derives the candidate, trains both arms, scores them on the same held-out split, runs the fast [probe](docs/probes.md) tier, and writes one sealed comparison record ([lab mode](docs/lab-mode.md)). Act directly on `probe.verdict.action`:
- `abandon`: hard probe failure or NaN/Inf loss—drop or fix the mechanism.
- `tweak`: adjust the single setting implicated by `suggestion` and try again.
- `rerun`: fix missing evidence or `leakage` (`verdict.missing`); never treat missing evidence as a pass.
- `escalate` / `longer_run`: promote to deeper probes or Gate 2.
- `compare` / `report`: add `--vs` or report the finished verdict as-is.

For hybrid sparse-memory / fast-weight / gradient-routed runs (`evaluation.grmc.enabled: true`, `logging.paper_ledger.enabled: true`), screen 150M–300M token sprints with:

```sh
klab grmc advise --exp EXPERIMENT_ID
```

Act on the structured `warn` / `EARLY_STOP_CANDIDATE` flags emitted by `klab grmc advise` and `klab runtime status TARGET --json` rather than hand-coded guesses: `erank_collapse` / `grmc_erank_collapse` (`grmc/erank_working_ratio < 0.20` relative to `min(D, N_tokens)`), `pkm_slot_collapse` (`ultramem_v2/layer_*/top1_slot_share > 0.85` at `step >= 10`), `ssi_non_positive` / `grmc_ssi_non_positive` (`grmc/ssi <= 0` at 150M–300M tokens when `factual_probe_in_corpus=true` or `--require-ssi`), `throughput_regression` (`> 10%` `tokens/s` drop vs matched-FLOP baseline), or non-finite loss.

### Gate 2 — Paired-Seed & Matched-FLOP Confirmation (`sweep` & `probe`)
A single-seed gain is within-run noise. Confirm Gate-1 winners across paired seeds (`seeds: [1, 2, 3]`) and matched active FLOPs/token:

```sh
klab sweep SWEEP.yaml
klab probe CANDIDATE --vs BASE --config standard
```

- For hybrid architectures, verify surgical memory interventions (`full` vs `zero_engram` vs `zero_all_memory`) so facts localize in sparse memory without weakening dense trunk reasoning.
- Touch the held-back final split (`klab probe CANDIDATE --vs BASE --config final`, `klab compare --final A B`) **at most once**, after choosing a candidate—never to rank ideas.
- `klab compare RESULT --references` compares text-level probes within a comparison group against pinned public models (`ref:NAME` is never a `--vs` baseline). `klab explore RUN` inspects internals without judging.

### Gate 3 — Scale Up & Get Out of the Way (`preflight` -> `train`)
Once a base passes confirmation, stop churning hyperparameters:

1. Run [pretraining preflight](docs/pretraining-preflight.md) and size storage before multi-day runs (add wall-time limits only if requested).
2. Train on open-ended schedules such as Warmup-Stable-Decay (`optimizer.lr_schedule: wsd`), branching cooldowns (`--wsd-decay-tokens`) into separate run IDs rather than capping or mutating the main trunk.
3. Monitor passively with `klab runtime status TARGET --json` across `train`, `stage`, `score-rho1`, `engram-sizing`, `distill-rsd` and `rlvr`. Surface `warn` and `pivot` `advisories` (throughput degradation, Engram hot-cache thrash, checkpoint sync stalls, PKM slot collapse, WSD milestones, sparse co-adaptation checks) to the user with options—**never silently mutate or restart a running job**.
4. Stop runs cleanly via Ctrl-C, SIGTERM or the printed `CANCEL` file—never `SIGKILL` during a checkpoint write.

## 3. Scientific Hygiene & Honest Records

- **One knob per comparison:** Never bundle a data-mixture change, optimizer schedule change and architecture change into one ablation step, or alter batch, tokenizer, seed, precision, token budget or held-out data silently (`try` refuses mismatched evaluation as `NOT_COMPARABLE`, which is never promoted).
- **Protocol & path identities:** A changed protocol is a new experiment with a new identity; paths are locations, not identities. Keep preparation, training, evaluation and generation measurements separate.
- **Protect spent budgets & external data:** Never reset a spent budget, modify an active run, or delete data you did not create.
- **Report three numbers side-by-side** for hybrid/sparse models in tables, reports and commit messages: **Active Params (FLOP-bearing)**, **Sparse Lookup Params (PKM + Engram)**, and **Active FLOPs / Token**.
- **Reference-model decontamination:** Any reference checkpoint used for offline token scoring (`klab data score-rho1`, `klab data score-routing`) must be trained strictly on clean pretraining data with matching tokenizer identity—never on evaluation benchmarks.
- **Keep negative, interrupted and failed results:** Refresh experiment ledgers and plots (`klab grmc plots --exp EXPERIMENT_ID --output DIR`) without deleting failed runs; negative ablations are primary evidence.
- **Protect probe & held-out integrity:** Repeated selection on held-out probes turns them into development data—reserve `--config final` for one-shot confirmation after choosing a candidate. Never edit probe items, prompts or thresholds to make an idea pass (`guard.overfit_suspected` flags probe overfitting). Legitimate probe-suite edits require a `SUITE_VERSION` bump. A passing unit fixture proves wiring, not model quality.

## 4. Hardware, Kernel & Memory Non-Negotiables

### PyTorch & Accelerator Discipline
1. **Static shapes inside compiled blocks:** Block-level `torch.compile` is essential for throughput. Never place Python data-dependent branches (`if tensor.item():`), variable-length boolean indexing (`x[mask]`), or dynamic-shape ops (`torch.bincount`) inside compiled transformer/PKM blocks or per-step loss reductions. Use static-shape masked arithmetic and `torch.autograd.Function` ops.
2. **Never materialize `(B, S, D, D)` or full `[B, S, V]` intermediates:** Apply rank-`r` fast-weight operators strictly as associative contractions `(B, S, D) -> (B, S, r) -> (B, S, D)`, tile windowed pointer/attention heads in query blocks, and use `output_head_chunk_tokens` for large vocabularies.
3. **Respect host RAM limits (e.g., `MemoryMax=84G`, zero swap):** Never load multi-tens-of-GiB Engram tables or sidecars into Python heap memory. Use `tiered_nvme` with `memory_io_mode: o_direct` (or `madvise` with `MADV_RANDOM` + `MADV_DONTNEED`), bounded hot caches, and secondary-stream pinned H2D prefetching.
4. **Device-clean code:** Support `xpu`, `cuda` (including `rocm` via PyTorch's HIP/CUDA device interface), `mps` and `cpu` (`mlx` uses `metal`) without hardcoded `cuda:0` calls.
5. **Measure before changing hardware levers:** Benchmark on the real CPU, GPU, interconnect (PCIe, NVLink, Ethernet, ConnectX RDMA) and NVMe (`klab runtime tune`, `klab runtime attention`, `klab stage --through warmup`). Never downgrade tuned execution settings (`attention.implementation`, `runtime.parallel`, `master_weight_dtype: bf16_sr`, `activation_checkpointing`, `checkpoint.background`, `memory_prefetch_workers`, sparse LR scales) toward generic H100/NVLink defaults without a measured win on that target machine.

### Backend Routing Table (Load Options for Your Target)

Register accelerator interpreters via `klab runtime env` and pass `--runtime ID` (never `--sync` `--extra cpu` into a vendor GPU environment):

| Backend | Typical Hardware | Key Execution Levers & Guardrails | Guide |
| --- | --- | --- | --- |
| `xpu` | Intel Arc Pro B-series / A-series (PCIe + GDDR6) | `compile_transformer_blocks: true`, `attention.implementation: flex` (4K) / `local_selected` (32K+), `parallel.mode: zero2`, `master_weight_dtype: bf16_sr`. Avoid `torch.use_deterministic_algorithms(True)` and unnecessary full-block recompute when activations fit VRAM. Preserve Lab's per-rank `ZE_AFFINITY_MASK` and `device_visibility.XPU_WORKER_ENV_DEFAULTS` (`CCL_SYCL_{ALLREDUCE,REDUCE_SCATTER,ALLGATHERV,BROADCAST,ALLTOALL}_TMP_BUF=1`, `UR_L0_ENABLE_RELAXED_ALLOCATION_LIMITS=1`, `TORCHINDUCTOR_COMPILE_THREADS=1`). | [Intel Arc](docs/intel-xpu.md), [Containers](docs/containers.md#intel-xpu) |
| `rocm` | AMD Instinct (MI300X / MI355X) & Radeon | Provisioned ROCm PyTorch (`runtime.backend: rocm`, mapped via `torch.cuda` HIP APIs). With high-HBM nodes, test `memory_storage: device` vs `tiered_nvme` and tune `parallel.mode` + `attention.implementation` via `klab runtime attention CONFIG --json`. | [Runtime](docs/runtime.md), [Containers](docs/containers.md#rocm) |
| `cuda` | NVIDIA Workstation (PCIe) & Datacenter (NVLink) | Match `parallel.mode` (`zero1` / `zero2` / replicas) and `checkpoint.background: true` to PCIe vs NVLink bandwidth; verify FP16/BF16 and compiled attention on the target architecture. | [Runtime](docs/runtime.md), [Containers](docs/containers.md#cuda) |
| `mps` / `metal` | Apple Silicon | `engine: pytorch, backend: mps` (dense, GQA, MoE, Engram) or `engine: mlx, backend: metal` (dense & native block-sparse, FP32). | [MLX on Apple Silicon](docs/macos-mlx.md) |
| `cpu` | Dev, CI & small smoke runs | `uv sync --locked --extra cpu --dev`; use tiny budgets for deterministic wiring, identity and refusal tests. | [Test feedback](docs/test-speed.md) |

## 5. Engineering Contracts (No Sprawl)

- **One current path, options not versions:** Each operation has one public command and one schema. Do not add compatibility readers, version adapters, aliases, or a second runner to keep old artifacts working—update the format and every caller in the same pull request, and state what must be rebuilt. This includes the SQLite experiment store: it has one schema, opening any other version is refused, and there are no in-place migrations. Add new behavior as explicit config fields, never by bumping `schema_version` (which names file format only).
- **Reuse Lab primitives & proven libraries:** Hash JSON with `canonical_digest`, serialize with `canonical_json`, hash files with `sha256_file` (`klab.training.manifest`), and check permissions with `verification_proofs.writable_by_others`. Never import private `_helpers` across modules; promote them first. Wrap established libraries (`litgpt`, `lm-evaluation-harness`, `llm-compressor`) where they fit rather than reinventing machinery.
- **No silent degradation:** Any cache, sidecar or proof that cannot be verified or written fails loudly with why. If a check rejects a valid local setup, fix the check rather than weakening the test.
- **Tests earn their place:**
  - Add one end-to-end public-path test and one key refusal test per feature (prefer extending an existing test and shared builders in `tests/*_fixtures.py`, e.g., `lab_fixtures.write_smoke_inputs`).
  - Parametrize over distinct code branches, not redundant values; delete duplicate or obsolete tests in the same PR.
  - Keep tests laptop-sized, deterministic on identities/counters/refusals rather than wall-clock sleeps, and isolated via `KLAB_WORK_DIR` (never host `HOME`, umask or disk assumptions).

## 6. Verify, Report & Hand Off

- **Environment & checks:** Run `uv run --locked` (add `--no-sync` inside provisioned vendor GPU environments; never install packages without authorization):

```sh
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked pytest tests -q -m 'not slow and not mps and not mlx and not cuda and not rocm and not xpu and not network'
```

- **Targeted gates:** Run touched slow tests as well; for corpus changes, keep `tests/test_corpus_recipe_shape.py` (`tests/recipe_fixtures.py`) green; for CLI/config/doc edits, update the single owning page in [`docs/README.md`](docs/README.md) and pass `tests/test_docs.py`.
- **Inspectable training reports:** Always give the dashboard URL (`/run?store=<URL-encoded-path>&run=<ID>`), run-store path, model name, exact run ID, and observation timestamp from fresh evidence (`klab runtime status`). Never report a stale `"running"` file as live, and keep training progress separate from checkpoint benchmark scores.
- **Reviewability & follow-ups:** Keep commits narrow; use parallel helpers only with disjoint file ownership and user-chosen models/concurrency. Publishing, history rewriting and remote deletion require authorization. Record owner decisions and the disposition of review concerns on the affected PR or issue. For unresolved work with a concrete next step, link an existing scoped issue or open one with the evidence, what remains unverified, and acceptance criteria. Do not use a rolling backlog issue. Report passed, failed and unrun checks plus `git diff --check` and `git status`.

## 7. Topic Playbooks

Read the matching playbook before changing settings in these areas:

| Topic | Guide | Read when |
| --- | --- | --- |
| Hybrid & DarkMatter mechanisms | [docs/architecture.md](docs/architecture.md#darkmatter-hybrid-mechanisms) | configuring subspace buses, Shared-KV `trunk_loop`, `fast_weight` PKM operators, `gradient_routing`, `pointer_head` or `jepa_head` |
| Engram memory & NVMe offload | [docs/engram.md](docs/engram.md#size-the-tables) | sizing prime tables, hash heads, `tiered_nvme` (`o_direct` / `madvise`), hot caches or sparse Adagrad multipliers |
| Pretraining preflight | [docs/pretraining-preflight.md](docs/pretraining-preflight.md) | launching multi-day pretraining or diagnosing `klab preflight` / `--preflight` gates |
| Corpus near-duplicate screen | [docs/corpus-preparation.md](docs/corpus-preparation.md#template-aware-screening) | screening pairs that share issue/PR templates or boilerplate; never drop documents merely for sharing a template |
| Mixture quotas | [docs/corpus-preparation.md](docs/corpus-preparation.md#release-policy) | setting `release.mixture` / `policy.mixture`; run `klab corpus describe --tokenizer T --mixture TEMPLATE` as soon as a tokenizer exists |
| Tokenizer byte sampling | [docs/corpus-preparation.md](docs/corpus-preparation.md#fitting-a-tokenizer-on-a-byte-sample) | setting `sampling` for `klab tokenizer train` (seeded hash, never a release prefix; changing `sampling` requires refitting) |
| Probes & final split | [docs/probes.md](docs/probes.md#held-out-guard-and-the-held-back-final-split) | escalating probe tiers, guarding against probe overfitting, or running a one-shot `--config final` evaluation |
