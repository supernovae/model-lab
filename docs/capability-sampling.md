# Replay a capability-directed Corpus interval

Run this offline controller **between** completed checkpoint intervals. It
authenticates a native contiguous Corpus mixture and uses its eligible TRAIN
supply, existing rights checks, split and tokenizer. It neither reads final
capability panels nor turns a development result into an answer key. The output
is an ordinary `local_token_mixture` declaration and token export. The
controller currently requires contiguous token files, not reference-backed
token schedules.

An interval has fixed per-stratum floors (`replay_targets`, the historical
field name) and a bounded exploration budget. Both draw **fresh** targets from
the same verified release. After the first interval, the next declaration must
pin the immediately preceding terminal checkpoint's `consumption.json`:

```yaml
prior_consumption:
  path: /corpus/interval-a/consumption.json
  sha256: REPLACE_WITH_SHA256_OF_CONSUMPTION_FILE
```

The receipt pins its sibling `consumed-prefixes.jsonl`; keep both files.
Only positions not in these cumulative prefixes are eligible. A partially
used document can contribute its remaining suffix; a cutoff still
ends in the EOS required by the native packer. That inserted EOS counts
toward the fixed training budget, not as an original corpus position, so
the replaced source token is eligible again in the next interval.
The history is scoped to this contiguous controller chain. The bootstrap
guard checks the immediate parent run's own verified mixture lineage: a
plain native mixture that includes this release is refused even if its
options or seed differ. The guard does not walk earlier weights-only
promotion ancestors or infer training data outside that lineage. To claim
the model had not seen these targets before entering the controller chain,
independently verify that the bootstrap checkpoint's full training ancestry
is clean with respect to this release. Without that evidence, report
freshness only within the controller chain. No deliberate
repetition is supported. If the fixed floor or a requested exploration
chunk cannot fit the fresh supply, planning fails with the shortfall.
The optional `--replay` reconstructs an existing decision and its training
stream for matched branching, not an extra interval of repeated training.

Modes:

- `static`: deterministic weighted allocation from `static_weights`.
- `random`: seeded, equal-weight choice among the same eligible strata.
- `development_gap`: weights by one minus native development capability
  answer accuracy. Declare one `capability_for_stratum` mapping per stratum,
  and one `evidence.development` reference with a path and SHA-256. Only
  weights-only development answer results from the input checkpoint qualify.
- `gradient`: weights by rescaled cosine from native held-out gradient
  alignment receipts, one per stratum in `evidence`. The right-hand
  development panel must have the same immutable protocol identity in each
  receipt. Bind each left-hand development protocol's SHA-256 to its intended
  stratum in `gradient_panel_for_stratum`; this mapping is a study declaration,
  not inferred from a panel name. **Local
  gradient agreement is not transfer, retention, or verified capability.**

Every control records the fixed budget and seed, input and output digests,
eligible source/target evidence, and the probabilities and choices per
exploration chunk. A zero-total priority among remaining eligible strata
falls back to uniform allocation. Declare smaller chunks if capacities
cannot fill a chunk (there is no silent allocation to a different budget).
Controllers accept at most 4,096 exploration choices per interval.

Example planning declaration (substitute local paths and the real checkpoint
manifest SHA-256):

```yaml
schema_version: 1
mode: static
mixture_declaration: /corpus/base-mixture.yaml
mixture_output: /corpus/base-mixture
checkpoint: /runs/base/checkpoints/step_00000010_gen_000002
checkpoint_sha256: REPLACE_WITH_CHECKPOINT_MANIFEST_DIGEST
seed: 43
updates: 8
sequence_length: 512
micro_batch_size: 2
gradient_accumulation: 2
replay_targets: {reference: 4096, code: 4096}
exploration_targets: 8192
exploration_chunk: 512
static_weights: {reference: 1, code: 1}
```

```sh
klab corpus capability-interval plan INTERVAL.yaml --output interval
klab corpus capability-interval plan INTERVAL.yaml --output replay \
  --replay interval/decision.json
```

The replay path also emits data; matching the decision file alone is not a
training receipt. Use `interval/mixture.json` as
`dataset.mixture_declaration_path`, `interval/mixture` as
`dataset.mixture_output_path`, and the verified native mixture's target
file, record count, and release revision. Keep the original tokenizer and
verified validation view. Set sequence/microbatch/accumulation and the exact
token and update budgets to their declared values.

```sh
klab data prepare INTERVAL_RUN.yaml
klab train INTERVAL_RUN.yaml --promote PARENT_GENERATION --run-id interval-a
klab corpus capability-interval consumed interval --checkpoint TERMINAL_GENERATION
```

Use normal preflight rules. The controller processes one whole, contiguous,
single-exposure pass; the native packer supplies the initial BOS. The terminal
checkpoint must prove exact committed targets and updates and bind the
prepared mixture. The consumption receipt distinguishes counts actually
committed from mere scheduled quotas and reports actual and cumulative
repetition (zero for an accepted fresh-only interval). Repeat all four modes with matched
budgets and initial checkpoints; compare on separately sealed evaluation
after decisions freeze.

**Continuation boundary:** each interval is an ordinary weights-only promotion
when it changes the prepared mixture. The optimizer is intentionally fresh
at this boundary in every mode; this does not support full-state reallocation
mid-run. If interrupted inside the same interval, native `--resume` restores
its own full state, original prepared mixture and cursor. Never promote after
an interruption merely to bypass an invalid resume.
