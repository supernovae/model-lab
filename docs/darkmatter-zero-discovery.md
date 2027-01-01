# DarkMatter-Zero Discovery & Extension Map

This note records the Gate 0 repository discovery across `model-lab` (`klab`) and
`kybern-workshop`, summarizing the exact extension hooks for the **Zero-Identity
Symbolic Transducer + Waymark-Seed Gate** seed fabric.

## 1. Host Environment & Toolchain

- **Python / Package Manager:** Python `3.14.8`, `uv 0.13.6`, `torch 2.15.0+cpu` in
  the local dev environment (`model-lab/.venv`), `torch 2.15.0+xpu` in registered
  Intel Arc Pro B70 runtimes (`4 × Intel(R) Arc(TM) Pro B70 Graphics`).
- **Rust Toolchain:** `rustc 1.99.1`, `cargo 1.99.1`; `uvx` available for `maturin`
  extension builds when crates.io is reachable.
- **CI Packaging Contract:** `model-lab/pyproject.toml` builds with `uv_build`
  (`module-name = "klab"`) and GitHub Actions (`ci.yml`, `kybern-workshop`
  `declarations.yml`) run `uv sync --locked` offline without a Rust compiler.
  Accordingly, `crates/klab-ir` provides the native Rust core + optional PyO3
  extension (`_klab_ir_native`) while `src/klab/ir/` provides a byte-identical,
  zero-fallback, strictly typed Python parity kernel that delegates to
  `_klab_ir_native` when compiled.

### Waypath network requirements

With `fetch: true` and no inline content, the built-in HTTP(S) client opens a
direct connection to a validated IP address and refuses redirects. It ignores
`HTTP_PROXY` and `HTTPS_PROXY`, including their lowercase forms. A proxy
that resolves the origin independently could select a different address.

For multiple live snapshots, set `knowledge.waypath.fetch_workers` to an
integer from 1 to 16. The default of 1 keeps requests serial. Higher values
allow overlapping reads and publish results in declaration order. Any
injected Python fetcher must be thread-safe when concurrency is enabled.
A failure can leave other reads in flight. URL validation, address pinning
and per-response limits still apply to each built-in request.

Where egress must pass through a proxy, leave live fetching disabled. Acquire
the snapshot through the approved process and supply its `url` and `html`
or plain-text `body` in the pack. An injected Python fetcher is responsible
for enforcing its own network policy.

## 2. `model-lab` Extension Seams

| Subsystem | Module Paths | Role in DarkMatter-Zero |
| --- | --- | --- |
| Strict IR Kernel & Multi-Backend Step Fabric | `crates/klab-ir/`, `src/klab/ir/` (`ast.py`, `parser.py`, `provenance.py`, `world.py`, `backends.py`, `waypath.py`, `openapi.py`, `code_airlock.py`, `workflow.py`, `code_synthesizer.py`, `packs.py`, `foraging.py`, `fabric_cli.py`, `web_server.py`, `egress.py`) | Exhaustive `Slot`/`Op` ADTs (`LOOKUP`, `CALC`, `CALL`, `PROPOSE_WRITE`, `HALT_CLARIFY`, `HALT_RESIDUAL`, `OUT_OF_SCOPE`, `EMIT`), lossless `SSA` & `SExpr` parsers/serializers, hard `SyntaxReject`, `verify_static_provenance` (including `backend <name>(OP1, OP2)` capability headers and PK-only `PROPOSE_WRITE`), counterfactual `SqliteMicroWorld`, pluggable `StepFabricRunner` (`sqlite`, `units`, `sympy`, `repo`, `fts`, `waypath`, `code` + `klab.toolchains` / `PythonToolchainAdapter` ephemeral `git worktree` verification airlock with transitive cycle-safe reverse-import test discovery, `PatchPayloadStore` content-addressed `patch:<sha16>` ABI, and ephemeral-only hidden-oracle factory verification, `state`, OpenAPI 3.x HTTP, plus dry-run `PLAN_READY` & approval-gated `apply_plan`), domain-agnostic `NormalizedStepFeedback` / `VerifiedStepRecord` workflow normalization, conditional Lobe 4 `run_code_patch_synthesis` (dormant outside `PROPOSE_PATCH`), declarative 3-Graph `pack.yaml` manifests (`knowledge.code_airlock` inline `seed_files:`), Glass-Box UI (`klab fabric serve`), context-wiped `format_egress_input(trace: VerifiedTrace) -> str`, and Zero-Identity Lexicon Filter. |
| Zero-Identity Structural Templates & Loss Masking | `src/klab/chat_template.py`, `src/klab/data/conversations.py`, `src/klab/data/packing.py`, `src/klab/decisions.py` | Built-in `zero_transducer_v1` and `waymark_gate_v1` structural templates (`<\|schema\|>`, `<\|ingress\|>`, `<\|ir\|>`, `<\|trace\|>`, `<\|egress\|>`, `<\|halt_clarify\|>`, `<\|out_of_scope\|>`, `<\|gate\|>`, `<\|end\|>`), `loss_mode: "target_only"` (strict target-token masking with zero persona/assistant wrappers), and ChatML-free `decision_kl` support for `waymark_gate_v1`. |
| Worldview MapReduce Logic Compiler | `src/klab/corpus/logic_compiler.py`, `src/klab/corpus/logic_v2.py`, `src/klab/corpus/logic_v3.py`, `src/klab/corpus/logic_v4.py`, `src/klab/corpus/code_synth_corpus.py`, `src/klab/corpus/cli.py` | Deterministic synthetic corpus compilers emitting paired `corpus_ssa.jsonl` / `corpus_sexpr.jsonl` (ingress + isolated egress) and 3-bit/4-bit `waymark_gate` corrupted triples via `klab corpus compile-logic` (`v1`–`v4`) plus procedural multi-line code patch synthesis and 1-step Markov repair corpora (`<\|patch\|>...<\|/patch\|>`, mechanically verified against visible + hidden oracles) via `klab corpus compile-code-synth`. |
| Hybrid DarkMatter & GRMC Configs | `src/klab/config/darkmatter.py`, `src/klab/config/models.py`, `src/klab/config/grmc.py`, `src/klab/ultramem_v2.py` | Native support for `subspace_bus`, `ultramem_v2` fast-weight PKM (`shared_pool_group`, `abstain_gate`), RAM-resident `device` n-gram Engram, `RankMe`, and `SSI` (`evaluation.grmc.enabled: true`). |
| Sealed Concordance Probes & Multi-Turn Episodes | `src/klab/probes/concordance.py`, `src/klab/probes/episodes.py`, `src/klab/probes/suite.py`, `src/klab/probes/runner.py`, `src/klab/cli/main.py` | `concordance_ir` probe (`SUITE_VERSION = 12`, `--concordance-suite {v1,v2,v3,v4}`, default `v4` in suite battery) measuring `parse_valid_rate`, `counterfactual_exec_acc`, `abstain_f1`, `zero_identity_pass_rate`, and per-slice capability metrics (`v2`: 6 slices; `v3`: 6 multi-backend slices; `v4`: 8 multi-table/`fts`/scientific-unit/dim-trap slices) on counterfactually re-seeded worlds during `klab try`, `klab probe`, and `klab eval --concordance-ir`, plus live air-gapped multi-turn interactive episode evaluation (`klab eval --multiturn-episodes`) reporting episode pass rate alongside standalone and strictly cascaded turn accuracy across `clarify_bind_exec`, `propose_revise_commit_chain`, and `residual_drop_exec`. |

### Filtering a large JSONL file

`klab corpus filter-zero-identity --workers 4` also works with one large
JSONL input. Small files and small requested prefixes run serially to avoid
process startup. The reader submits bounded batches of complete lines. Workers
parse and filter the batches, then the writer deduplicates in source order
and applies the same byte budget as a serial run. Temporary shards hold
length-prefixed UTF-8 so embedded newlines survive without an extra JSON
round trip. The train and validation outputs are still JSONL.

### Logic corpus splits and replay

The v2 compiler uses ten training domains, three additional validation schemas
and three separate final schemas. Its six regimes cover complete computation,
multi-row comparison, two to four calculation hops, underspecified requests,
residuals and out-of-scope requests. The concordance battery defaults to v4.
Choose `--concordance-suite v2` to evaluate the six v2 capability slices.

The v3 compiler assigns one eighth of its skeletons to each of eight regimes.
Three combine SQLite with units, symbolic arithmetic or repository queries.
The other five cover gated writes, multi-turn state, clarification, residuals
and out-of-scope requests. ByteLevel alignment failures stop compilation,
so a completed manifest records `bytelevel_alignment_warnings` as zero.

For large builds, `klab corpus compile-logic --workers 4` distributes
skeleton compilation across four processes. The default is one. The parent
plans domains and seeds, collects results in order and generates the gate
negatives. Changing the worker count leaves the files and manifest unchanged.
Use one worker for small builds where process startup dominates.

With lexical replay enabled, only the training split receives replay rows.
Each source chunk is capped at 400 UTF-8 bytes by default. Its lead-in is
unsupervised and the rest uses `target_only`. The manifest counts selected
rows and distinct selected chunks (`lexical_replay_unique`). A warning
indicates repeated chunks. The SSA and S-expression totals count the emitted
training and validation rows. The `ssa_unsplit` and `sexpr_unsplit` counts
describe the standalone logic files before replay and validation deduplication.

## 3. Waymark-Seed Gate Design: Zero-Identity Joint/BCE vs ChatML Decisions

Existing `kybern-workshop/experiments/waymark/` declarations train typed System-One
decision models using `chat_template: chatml` (`<|im_start|>assistant\n`),
`chat_packing: isolated`, and `loss_mode: decision_kl` with `decision_brier_weight: 0.25`.

For DarkMatter-Zero, ChatML introduces persona/assistant delimiters that violate
the Zero-Identity contract and can leak conversational priors into discriminative
gating. Three options exist when designing a Waymark gate:

1. **ChatML `decision_kl` (existing Waymark v1):** Appropriate when a model serves
   general ChatML human-facing decision APIs (`experiments/waymark/`). Unsuitable
   for Zero-Identity transducers because `<|im_start|>assistant` embeds assistant
   role framing.
2. **Independent 3-Logit BCE Head:** Adds a separate binary classification head
   for `[provenance_ok, sufficiency_ok, scope_ok]`. Simple per-bit loss, but treats
   the three failure modes as conditionally independent and adds custom non-LM head
   plumbing outside Lab's unified checkpoint/readout stack.
3. **Zero-Identity `waymark_gate_v1` 8-State Joint `decision_kl + Brier` with
   Per-Bit BCE Readout (adopted for Waymark-Seed):** Encodes the 3-bit tuple
   `(provenance_ok, sufficiency_ok, scope_ok) ∈ {0, 1}^3` as 8 mutually exclusive
   single-token gate states (`A=000` through `H=111`) directly after `<|gate|>`
   (no trailing newline) with **zero** ChatML or assistant tokens. One forward pass yields:
   - Exact joint acceptance probability `P(accept) = P(1, 1, 1)` capturing correlations
     (for example, out-of-scope hallucinations that also fabricate literals),
   - Exact calibrated marginal probabilities `[P(provenance_ok), P(sufficiency_ok), P(scope_ok)]`
     by summing the four states where each bit is `1`,
   - Direct per-bit BCE loss, per-bit F1, and corruption rejection accuracy in
     `klab eval --waymark-gate`, while keeping 100% compatibility with Lab's
     native `decision_kl + Brier` training and calibration machinery.

## 4. `kybern-workshop` Recipe & Campaign Paths

- Existing DarkMatter pretraining/ablation recipes: `experiments/darkmatter/`
  (e.g., `ablations/A4_darkmatter_full.yaml`, `AGENTS.md`).
- Existing Waymark v1 decision recipes: `experiments/waymark/` (left untouched).
- New isolated seed campaign: `campaigns/darkmatter-zero/`:
  - `tokenizer.yaml` (`<= 4096` vocab with zero-identity structural tokens)
  - `darkmatter-seed-15m-ssa.yaml` (~15M hybrid: `SubspaceBus` + shared fast-weight PKM + RAM-resident Engram, `ssa` corpus)
  - `darkmatter-seed-15m-sexpr.yaml` (matched FLOPs/hyperparameters, `sexpr` corpus)
  - `waymark-seed-4m.yaml` (~4M zero-identity discriminative gate)
  - `try-sexpr-vs-ssa.yaml` (`kind: run_config` candidate for `klab try`)
  - `xpu-b70.overlay.yaml` (Intel Arc Pro B70 BF16 + FlexAttention execution overlay)
  - `codesynth-rung29-110m-v32k-lobe4.yaml` + `xpu-b70-rung29-cs110m-v32k-lobe4.overlay.yaml`
    (Conditional Lobe 4 `seq_len: 1024` code-patch synthesizer trained on the 78-archetype
    AST-mutation bug factory and bounded 2-round Markov assertion-delta feedback)

## 5. Conditional Lobe 4 Code Airlock Feedback & Bug-Factory Contract (Rung 29)

- **Concrete Assertion-Delta Feedback (`src/klab/ir/workflow.py`, `src/klab/ir/code_airlock.py`):**
  `PythonToolchainAdapter` runs `pytest -q --tb=short`, and `_extract_pytest_reason()`
  extracts untruncated `assert <actual> == <expected>` deltas (capped at 200 chars,
  preserving Python tuple/call parentheses) alongside concrete runtime exceptions.
  When a target repository has no Ruff config (`ruff.toml`, `.ruff.toml`, or a
  `[tool.ruff]` table in `pyproject.toml`), `PythonToolchainAdapter` enforces Ruff's
  core error/pyflakes rule set (`--isolated --select E4,E7,E9,F`) while still honoring
  repo-declared configs when present.
- **Bounded Markov Repair (`src/klab/ir/code_synthesizer.py`):**
  `run_code_patch_synthesis(...)` defaults to `max_repair_rounds=1` (configurable up to `3`)
  and `include_baseline_feedback=False` (opt-in `True` via `CodeAirlockBackend.baseline_check_feedback()`),
  injecting strictly the latest `failed_attempt:` body plus the 1-line `NormalizedStepFeedback`
  delta on repair rounds without accumulating chat history, and discarding rejected
  `PatchPayloadStore` handles between rounds.
- **Mechanical AST-Mutation Bug Factory (`src/klab/corpus/code_synth_algos.py`, `code_synth_corpus.py`):**
  Expands procedural code synthesis to 78 archetypes (`68` train / `10` unseen validation,
  `377` gold variants) with deterministic single- and double-point AST mutations verified
  in-process for failing assertion deltas, neutral truthful prompts on AST mutants,
  and strict `0%` alpha-renamed/param-permutation-invariant canonical-AST overlap across
  all emitted `gold`, `source`, and parseable `failed_attempt` bodies against opposite splits,
  frozen `HELD_OUT_CODE_ORACLE_SUITE`, and `code-airlock.pack.yaml`. Supports
  `--core-family-weight` to balance the 26 core families against the 52 algorithmic archetypes.
- **Real-World Python Bug-Fix Extractor (`src/klab/corpus/real_bugfix_corpus.py`, `klab corpus compile-real-bugfix`):**
  Extracts single-function AST-valid, logic-changing, zero-identity Python bug-fix pairs
  from commit-diff JSONLs into Lobe 4 `zero_transducer_v1` format (`seq_len: 1024`),
  with strict `0%` canonical-AST and identifier refusal against `HELD_OUT_CODE_ORACLE_SUITE`,
  `code-airlock.pack.yaml`, and cross-split leakage, plus optional `--blend-code-synth` mixing.
- **Diff-Visible Waymark, Budget-Preserving Diff Truncation, Sealed `code_final_v1` & Cross-Size Cold-Resume Demo (Rungs 31–33):**
  - `format_waymark_patch_prompt(...)` and `fit_waymark_patch_prompt_to_budget(...)` (`src/klab/ir/code_synthesizer.py`) plus `score_waymark_candidates(...)` (`src/klab/probes/concordance.py`) append a bounded read-only unified diff (`max_diff_chars=1200`, enabled automatically when `WaymarkCalibration.diff_visible=True` or `include_diff_for_waymark=True`) before `<|gate|>` using the same AST-normalized diff representation (`make_normalized_unified_diff`) as training while keeping raw file diffs and `patch_sha256` untouched on `CodePatchCard`. Over-long diff-visible prompts shrink strictly the `diff:` tail to fit `max_seq_len` (preserving 100% of `<|schema|>`, `<|ingress|>`, `<|ir|>`, and `<|gate|>`, failing loudly if the non-diff prefix itself overflows, and recording `diff_truncated` + `waymark_prompt_tokens` on `CodeSynthesisPassingCandidate`). `run_code_patch_synthesis` and `WaymarkCalibration` also support an optional `waymark_min_p_accept` / `min_p_accept` floor (`None` by default).
  - `src/klab/corpus/code_diff_waymark.py` (wired via `klab corpus compile-logic --include-code-diff-waymark`) additively generates split-disjoint 4-bit Waymark examples over train-archetype unified diffs (`P` gold, `K` visible-test shortcuts & dropped guards, `O` wrong-op AST mutants & guard-operator weakenings, `N` scope violations, `L` underspecified prompts), enforcing canonical-AST split-disjointness across every emitted positive and negative body (computing `canonical_ast_overlap_count` directly from emitted rows) and starting every matched positive/negative pair from the identical buggy base source, while preserving `waymark_gate.validation.jsonl` bit-for-bit alongside a 24-case unseen diff-veto evaluation panel (`build_unseen_code_diff_veto_panel()`).
  - `src/klab/corpus/code_final_v1.py` defines the strictly sealed 30-task Python bug-repair qualification suite (`CODE_FINAL_V1_SEALED = True`, 6 balanced categories × 5 tasks, verified syntax + isolated Ruff + visible & hidden oracles, `0%` canonical-AST & identifier overlap against all prior suites).
  - `src/klab/ir/web_server.py` and `src/klab/ir/web_ui/index.html` expose `POST /api/cold_resume_swap` and a generic 10-step Guided Airlock & Cold-Resume Demo (`GET /api/guided_demo`, `POST /api/guided_demo/step`) dynamically derived from any `code_airlock` pack's presets. Under `--demo-replay`, `POST /api/cold_resume_swap` performs a `SIMULATED_REPLAY` profile switch while reloading `FabricSession` receipts from disk (`chat_history_replayed: 0`). In live mode, `POST /api/cold_resume_swap` performs a `LIVE_MODEL_SWAP` only when `brain_models` are passed to `FabricWebState` / `create_fabric_http_server` / `serve_fabric_web`, and refuses swaps to unloaded target brains loudly (`kv_cache_wiped: True` reflects DarkMatter's stateless per-step decode boundary with no persistent cross-turn KV cache).
