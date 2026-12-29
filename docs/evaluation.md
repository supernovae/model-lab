# Evaluation

Lab scores a checkpoint by its loss on held-out data it never trained on. This
page covers scoring a saved checkpoint, and fixed evaluation panels during and
after training. For behavioral checks and benchmarks see [probes](probes.md).

## Score a checkpoint

```sh
klab eval RUN_ID [--runs-dir RUNS] [--checkpoint GENERATION]
```

`eval` loads the run's verified checkpoint (latest by default) and reports
held-out loss and perplexity on its validation split, using the run's
evaluation settings. Scoring runs at the run's own `runtime.precision`, as its
in-training validation does: a BF16 run is scored under BF16 autocast and the
loss is reduced in FP32. At a long window this decides whether scoring fits at
all, because dense attention over 16,384 tokens holds `heads × 16,384²` scores:
24 GiB in FP32 for 24 heads, 12 GiB in BF16. `eval`, panels, `try` and `probe`
all score this way. Panel results record `scoring_precision`.

### Score typed decisions

Use JSONL with one labeled question per row. A decision has a unique `id`,
a `group` shared by related cases, a `category`, `kind`, `state`,
`question`, ordered `options`, and a probability distribution `target`
in that order. An optional positive integer `complexity` is supplied by
the study, such as the number of unfinished items in a simulator state.

```json
{"id":"order-3","group":"order-3","category":"dispatch","kind":"choice","state":"Bay 1 is free. Bay 2 is reserved.","question":"Where can this delivery go?","options":["Bay 1","Bay 2"],"target":[1,0],"complexity":2}
```

Types are `choice`, `truth` with yes and no options, and `ordinal`
with rubrics in increasing order. Include the level number in each
ordinal option description so the rubric remains readable after reordering.

```sh
klab eval RUN_ID --checkpoint GENERATION --decisions development.jsonl
klab eval RUN_ID --checkpoint GENERATION --decisions development.jsonl \
  --decision-calibration calibration.jsonl
```

The readout encodes the same ChatML prompt used in
[decision post-training](post-training.md#typed-decision-supervision). It
projects the final hidden state onto just the 2–26 answer tokens and normalizes
those scores. It uses a native PyTorch model with the standard output head,
ChatML control tokens, and a context large enough for the complete prompt.
The legal-option projection uses FP32 so nearby logits remain distinct
when the model uses reduced precision for the forward pass.
Each evaluation row is also scored with the option order rotated by one place.
Both probability maps use the original option names.
Context refusals stay in the accuracy denominator and receive zero credit.
Probability and calibration metrics use answered rows, and the report gives
their coverage. `--decision-calibration` fits a global temperature, per-kind
temperatures (`choice`, `truth`, `ordinal` when at least four calibration items
of that kind are present), and an additive `truth_yes_bias` in logit space on
`truth` items; all calibration prompts must fit native context.

The result records soft-reference top-choice accuracy with fractional ties,
chance accuracy, cross-entropy (NLL), multiclass Brier score, ten-bin top-label
calibration error (ECE), accuracy at selected coverage levels, and mean total
variation under rotation. Ordinal absolute error measures the distance of the
expected predicted level from the reference levels, weighted by reference
probability. Results include slices by kind, category and declared complexity.
For hard-labeled truth rows, the report gives yes and no recall and their
mean as `truth_balanced_accuracy`. A context refusal counts as a miss.
Balanced accuracy is null if either hard label is absent.
One fixed-temperature calibration fit minimizes NLL on a separate file;
Lab refuses overlap between those files by group, ID and exact content.
Record which checkpoint, calibration and evaluation files supplied the result.

### Score declared answer choices

Use a JSON ranking declaration with a name and one or more items. Each item
has a unique ID, a category, a prefix, two to sixteen distinct candidates,
and the exact answer from those candidates.

```json
{
  "schema_version": 1,
  "name": "routes-development",
  "items": [
    {
      "id": "two-hop-1",
      "category": "composition",
      "prefix": "The inlet feeds the pool. The pool feeds the drain. Two links after the inlet is the",
      "candidates": ["drain", "pool", "inlet"],
      "answer": "drain"
    }
  ]
}
```

```sh
klab eval RUN_ID --ranking ranking.json
```

Lab uses its PyTorch probe scorer to average continuation log probability
per token, with one space between the prefix and each candidate. Tied top
choices split credit. Items must fit the checkpoint context and preserve
the prefix's token boundary. Results include each choice score, chance
accuracy, overall and category accuracy, the declaration's SHA-256, and
the checkpoint and tokenizer identity. Compare results from the same
declaration and tokenizer. The result is saved alongside the run's
ordinary evaluation results. Use separate development and final
declarations and keep final items outside model selection. The study owns
the answer keys and split assignments.

To test whether changing the context changes the answer, optionally add
`pairs` to the same declaration:

```json
"pairs": [{"id": "route-switch", "left": "left-rule", "right": "right-rule", "question": "Which route is open?"}]
```

`left` and `right` name two unused items. They must share a category, the same
ordered choices, and the exact `question` appended after a newline in each
prefix. The context before that newline must differ, and the correct choices
must differ. The study decides the change to make in the context and supplies
the answer keys.

The `ranking.pairs` result reports joint accuracy and mean answer margin overall
and by category. Joint credit multiplies the two item credits, so a fixed
unique answer earns zero and uniform binary choices earn 0.25. The answer
margin averages how much each context favors its correct choice over the
other context's correct choice, in mean log probability per token. It is zero
when the relative scores are unchanged. Lab computes both measures from the
existing item scores without running the model again.

### Score generated answers

Use a JSON declaration when a simulator, reference dataset, or formal system
supplies an exact answer. Each item supplies its own prompt and a unique ID.

```json
{
  "schema_version": 1,
  "name": "transfer-development",
  "max_new_tokens": 8,
  "items": [
    {
      "id": "remaining-1",
      "category": "mechanism",
      "prompt": "Tank A starts with 8 units and sends 3. How many units remain? Answer with an integer:",
      "kind": "integer",
      "accepted": ["5"]
    }
  ]
}
```

```sh
klab eval RUN_ID --answers answers.json
```

Lab greedily decodes each prompt using the selected checkpoint and stops at
the first line feed or end-of-sequence token. Prompts and the full completion
budget must fit the checkpoint context. The declaration supports up to 2,000
items and 1–32 new tokens per item. For a completed answer line, Lab trims
surrounding whitespace. `integer` accepts ASCII digits with an optional leading
sign and ignores leading zeros. `yes_no` accepts either word in any case with
an optional final period. `text` matches a whole line case-sensitively against
the supplied aliases. A response that reaches the token cap without a stop,
an empty response, or an invalid answer form earns zero credit.

The run's evaluation artifact includes individual responses, counts of valid
and correct answers, token and forward-position counts, and breakdowns by
category and answer kind. It pins the declaration, checkpoint, and tokenizer.
Lab verifies the weights and tokenizer and checks the sizes of the unused
training and validation payloads. Use a fixed prompt and decoding budget when
comparing checkpoints. This score measures the requested answer format on the
declared tasks. Keep separate development and final families.

### Score complete worlds within an answer panel

Declare optional `groups` alongside `items` to ask whether all related responses
were correct. For example, these group entries use the IDs of four items
already in the panel:

```json
[
  {"id":"world-1-effect","category":"effect","members":["before","after"]},
  {"id":"world-1-scope","category":"scope","members":["scope-before","scope-after"]},
  {"id":"world-1-joint","category":"joint","members":["before","after","scope-before","scope-after"]}
]
```

A group passes only if every listed item receives exact credit. Group
metadata never enters the prompts and adds no model calls. The receipt
reports each group's verdict and failed member IDs and counts by category
and overall under `answers.groups`. IDs must be unique, members must name
at least two distinct items, and the same membership cannot occur twice
within a category. Items can belong to different groups, so do not treat
overlapping groups as independent trials or use the overall count as a
substitute for a named category. Panels without groups are unchanged.

For a trajectory, keep the **same** declaration and use
`["groups", "categories", "joint", "accuracy"]` as an `eval-distribution`
metric. Adding or changing groups changes the panel hash; do not mix old
and new receipts. This evaluates full answers within one panel, not
components of the same generated answer or checkpoint-condition pairs
(`klab answer-pairs`). The study supplies the semantic truth, the expected
invariants, and the controls; a group name does not establish any of them.

#### Audit within-world correctness on saved receipts

```sh
klab answer-coherence epoch0.json epoch1.json --category joint \
  --strata difficulty.json --draws 1999 --seed 4351
```

This CPU-only command reads native grouped answer receipts. It does not
re-run prompts or load weights. The selected category must describe
disjoint worlds with a common number of ordered slots. All receipts in
a call must have the same panel hash, member order, and scoring conditions.
Each report retains native run, checkpoint, seed and exposure information.
Compare distinct cue and sham panels in separate calls and verify their
matched worlds in the study, not by rewriting hashes.

A difficulty declaration binds source-defined labels to the original group IDs:

```json
{"schema_version":1,"panel_sha256":"<receipt answers.sha256>","category":"joint",
 "world_strata":{"world-1":"propagates","world-2":"ordinary"}}
```

For observed complete-world rate Q and slot rates p, L is their product
and U their minimum. The report includes the correct-member count
histogram, all p values, Q, Q−L, and normalized excess (Q−L)/(U−L).
Negative values are retained. If U equals L the result is null with
`zero_headroom`, not evidence for or against coherence. A score of one
means the observed hits reach the upper bound, not that the answers
are correct on every world or that a model implemented the rule.

With difficulty declared, the adjusted L and U are the world-count
weighted sums of the within-stratum products and minima. The permutation
null shuffles slot hits only inside the same stratum, preserving the
counts in each slot. Its central interval is a **null interval**, not a
confidence interval for model quality; the Monte Carlo standard error
covers estimation of the null mean, not model uncertainty across seeds.
Tail probabilities assume exchangeability inside the declared strata.
Small strata or residual difficulty can limit interpretation. Without a
stratum file, the null is explicitly unadjusted.

Do not promote higher coherence to intended-effect, invariant or
composition qualification. Compare fixed save grids, and predeclare
accuracy/exposure/qualification matching rather than picking favorable
checkpoints after scoring. Small or saturated panels can make normalized
scores unstable or undefined.

#### Capability answer panels

Set `"capability_panel": true` to use the capability registry in
`klab.evaluation.capabilities.CAPABILITIES`. Each item's category is then a
registered identifier such as `language.coreference` or `context.override`.
The JSON artifact provides per-capability counts, accuracy, a Wilson interval
over items, and the registry IDs that were unmeasured. Treat intervals from
related items as descriptive and measure training uncertainty using paired
seeds. These are weights-only answer scores. For execution, use the tool or
simulator evaluator and retain its separate result artifact.

Evaluate a named generation with `--checkpoint` to compare points over training.
The run's Evaluation view displays development curves grouped by the exact
panel digest. Set `"split": "final"` on the held-back declaration so the dashboard
excludes it. Keep that file separate from development selection and sampling.

For a PyTorch lexical Engram checkpoint, evaluate the same generation and
panel again with `--engram-off`. This bypasses all lexical Engram residual
injections during generation while retaining the verified checkpoint and any
other model components. The dashboard shows each condition as a separate
series. The bypass measures inference dependence under a fixed checkpoint.
Use a separately trained backbone control to test the effect of training
with Engram. Snapshot loading is shared by both conditions, so this comparison
does not measure the resource savings of removing the tables.

### Bits per byte

Loss per token depends on the tokenizer: a larger vocabulary makes tokens
longer and the loss per token higher, without the model being any worse. Bits
per byte does not, so it compares models with different tokenizers. Set
`evaluation.text_documents` to score that many held-out documents this way:

```yaml
evaluation:
  text_documents: 1000
```

`eval` then also reports `text`: the documents, their UTF-8 bytes, the targets
scored, the total loss in nats, `bits_per_byte` (nats ÷ (ln 2 × bytes)) and
`text_sha256`. Two ordered arrays retain the evidence for each document.
`document_nats` gives its total loss and `document_bytes` its UTF-8 byte
count. The aggregate score divides total loss by total bytes and ln 2,
so longer documents contribute proportionally more.

Use `klab.evaluation.text_bits.difference_se(text_a, text_b)` in Python
with the two reports' `text` mappings to compute the paired standard error
of their bits-per-byte difference. Documents are the paired observations.
Both scores must use the supported protocol, the same nonempty
`text_sha256` and matching per-document byte counts. Mismatches and
incomplete evidence pairs raise `ValueError`. The helper returns `None`
when a score lacks both evidence arrays or there are fewer than two pairs.
This uncertainty measures variation across documents within the sample.
It does not measure variation across training seeds.

The documents are the first ones of the run's prepared
validation split, cut at each `<eos>` and decoded; Lab's ByteLevel BPE has no
normalizer, so decoding gives back the source text exactly, and two runs with
different tokenizers that report the same `text_sha256` scored the same text.
Each document is scored on its own after one `<eos>`, every token once, longer
documents in windows of the model's `max_seq_len`; the end of the document is
not a target. Corpus mixtures can use this score when all validation tokens
are supervised. Masked chat and preference validation is refused.
Prepare enough validation documents for every tokenizer you compare: a token
cap that cuts the split at a different document changes the digest.

### Gradient bottleneck

The output head maps a hidden state to the vocabulary, so the gradient the rest
of the network receives keeps only the part of the logit gradient that lies in
the head's column space: at most as many directions as the head's rank, out of
the vocabulary's. Set `evaluation.gradient_bottleneck: true` to measure how
much is lost on the same held-out targets the loss is scored on (Godey and
Artzi, [Lost in Backpropagation](https://arxiv.org/abs/2603.10145), section
3.3). `eval` then also reports `gradient_bottleneck`:

| Field | Meaning |
| --- | --- |
| `kernel_norm_fraction` | Share of the logit gradient's Frobenius norm in the kernel of the head's transpose: lost before it reaches the network |
| `kept_cosine` | Cosine between the logit gradient and the part that is kept |
| `kept_squared_fraction` | `kept_cosine` squared |
| `head_rank`, `vocab_size` | Rank of `output.weight` (the head's last factor with [`output_head_rank`](architecture.md#output-head-rank)) and the vocabulary |
| `random_kept_squared_fraction` | `head_rank / vocab_size`: what a gradient pointing in a random direction would keep |

The logit gradient of each target is `softmax(logits) - onehot(target)`. A
`try` whose baseline sets the field measures both arms, and a sweep reports the
candidates' mean `kernel_norm_fraction` per point.

A training run with the field set also measures it at each evaluation, on the
same held-out targets as the loss, and records `kernel_norm_fraction`,
`kept_cosine` and `kept_squared_fraction` as
`validation/gradient_bottleneck/...` beside `validation/loss`. The dashboard's
Evaluation tab draws them against the step, marks saved checkpoints and shows
each metric's change since the previous evaluation, so a bend in training shows
as a spike. The measurement needs the full logits: it refuses a run that uses
fixed validation panels, `runtime.output_head_chunk_tokens`, a custom objective
or the MLX engine.

It costs a short SVD of the head plus a softmax over the whole vocabulary for
every held-out target. On one Arc Pro B70 (a 42M model, 32,768-token vocabulary,
1,048,576 targets per evaluation) the SVD took 0.35 s and the softmax pass 5.3 s,
against a few seconds for the evaluation itself. Set
`evaluation.gradient_bottleneck_every: N` to measure on every Nth evaluation
(the first included), or leave `gradient_bottleneck` off during training and
`eval` the kept checkpoints afterwards, on any idle device.

## Panels

A panel is a fixed, named slice of prepared held-out data: for example one panel
of English prose and one of code, scored separately. A panel declaration pins
the prepared data, the tokenizer and exactly which blocks are scored:

```json
{
  "schema_version": 1,
  "name": "english",
  "purpose": "development",
  "prepared_path": "../prepared/english",
  "prepared_manifest_sha256": "<manifest_sha256 field of the prepared manifest>",
  "tokenizer_file_sha256": "<tokenizer.json file digest>",
  "tokenizer_canonical_sha256": "<prepared tokenizer identity>",
  "checkpoint_sha256": "<checkpoint manifest identity>",
  "split": "validation",
  "sampling": "first_eligible_blocks",
  "sequence_length": 2048,
  "blocks": 128,
  "supervised_targets": 262144,
  "batch_size": 2,
  "max_forward_positions": 262144
}
```

- **Data.** `prepared_path` (relative to the declaration) must already be
  prepared; Lab verifies it but never prepares it here. Only its validation
  member is scored, and `purpose` must be `development`.
- **Selection.** The first `blocks` full blocks with at least one supervised
  target, in stored order. The scored target count must equal
  `supervised_targets` exactly; a short or empty panel is incomplete, never a
  smaller success.
- **Bounds.** `blocks × sequence_length` must fit `max_forward_positions`.

### After training

Score one checkpoint on each panel:

```sh
klab eval RUN_ID --runs-dir "$RUNS" --checkpoint step_00013042_gen_000001 \
  --panel english.json --output "$WORK/results/english-step13042.json"
```

The declaration's `checkpoint_sha256` must match the checkpoint. The output must
be a new file in an existing directory, outside the panel and run directories.
It records the panel and checkpoint identities, committed training tokens, the
loss and its parts, and timing. The command exits zero only for complete
coverage; an interrupted evaluation keeps what it scored and leaves `loss`
null.

Two results are comparable when both are complete and their `comparison_group`
values match. The group covers the panel protocol and runtime but not the
checkpoint, so one panel can follow a run's trajectory.

### Gradient alignment between panels

Pin both development panels to the same checkpoint, then compare the
gradients of their mean next-token losses:

```sh
klab eval RUN_ID --checkpoint GENERATION --panel software.json \
  --gradient-against astronomy.json --output alignment.json
```

Lab loads the checkpoint once and makes one forward and backward pass per
panel batch on CPU in FP32. Each panel gradient is normalized by the actual
supervised target count. The result records panel coverage, gradient norms,
dot product and cosine. A zero norm leaves the cosine undefined. A negative
dot product means a small step down one raw gradient would raise the other
panel's loss to first order at this checkpoint. Adam updates and changes over
a training trajectory are separate measurements.

The diagnostic supports dense next-token PyTorch checkpoints with no memory
or token n-gram memory. The output is a new file outside the input roots.
The command exits nonzero for incomplete measurements and retains the status
and reason. The default gradient storage cap is 64 MiB for the two gradients.
Set `--gradient-max-bytes` to choose another cap. Model, activation and logits
storage are additional. Each panel retains its own batch size and forward
position bound.

### Loss by position

A complete panel result also reports `position_buckets`: the same scored
targets grouped by their position in the window, each bucket with its `start`
and `end` positions, `targets` and mean `loss`. A target at position `t` is
predicted from `t + 1` tokens of context. Buckets double in width up to the
panel's `sequence_length`. The first covers 0 up to 1,024, or up to the largest
power of two below `sequence_length` for a shorter panel, so a 32,768-token
panel reports `0-1024, 1024-2048, 2048-4096, 4096-8192, 8192-16384,
16384-32768`. Bucket target counts add up to `supervised_targets`, and their
target-weighted mean loss is the panel loss.

This is the standard context-extension curve: with a working extension,
late-position loss stays at or below early-position loss, while a model used
past the context it learned shows loss rising in the late buckets. Buckets are
reporting only. They do not change the panel declaration, its identity or
which targets are scored, so earlier panel results stay comparable. Panels
scored during training report them too, unless the run's training objective
scores whole batches rather than single targets; then `position_buckets` is
null and `position_buckets_unavailable` says why.

### During training

`evaluation.panels` replaces the ordinary validation sample with one or more
panels, scored at every evaluation point:

```yaml
evaluation:
  every_steps: 256
  panels:
    - name: english
      prepared_path: panels/english
      prepared_manifest_sha256: <digest>
      tokenizer_file_sha256: <digest>
      tokenizer_canonical_sha256: <digest>
      split: validation
      sampling: first_eligible_blocks
      sequence_length: 2048
      blocks: 128
      supervised_targets: 262144
      batch_size: 2
      max_forward_positions: 262144
```

Entries use the same fields without `checkpoint_sha256`, and `sequence_length`
must match training. Each panel logs `validation/<name>/loss` and perplexity, and
checkpoints and the best checkpoint use the combined loss: total loss over total
targets. `evaluation.max_batches` applies only to the ordinary sample.

A run copies its panels under `panels/<name>/`, so resuming does not need the
originals. Panels must have distinct data, and one that is the training array
itself is refused; Lab cannot detect partial overlap, so build panels from the
held-out split.

Panels work with dense PyTorch models without memory or with token n-gram
memory.

## Comparing context extensions

A long-document panel scores held-out text at the extended window. Prepare it
like any run's data, with the extension run's tokenizer and
`training.seq_len` set to the panel's `sequence_length` (for example 32768).
Use held-out documents at least that many tokens long as `validation_path` of
a `local_text` dataset, so late positions read context from the same
document. `data prepare` packs documents end to end, so shorter ones would put
document boundaries inside a window:

```sh
PREPARED=$(klab data prepare long-panel.yaml)
klab data coverage --prepared-root "$PREPARED" --config long-panel.yaml --json
```

Coverage reports the complete validation blocks and supervised targets; put
them in the panel declaration as `blocks` and `supervised_targets`, and point
`prepared_path` at the prepared directory.

To choose an extension method, pretrain one parent at short rows, then run two
`klab try` arms from the same `training.parent_checkpoint` that differ only in
their RoPE setting, with the same long-document data and row length (for
example `klab try yarn.yaml --vs abf.yaml`). Score each arm's checkpoint on the
long panel with `klab eval --panel` and compare their `position_buckets`. Then
run `klab probe TRY_ID --vs BASELINE --config full`, which adds the
[`long_needle` and `kv_recall`](probes.md#long-context-needle) retrieval
surfaces, by length and needle depth, to the short-context probes that catch
regressions at the pretraining window.

Choose on retrieval and on loss by position. Aggregate held-out loss is a
guardrail here: require that it stays within a margin you state beforehand,
and do not pick the arm with the lower loss for that reason alone. Loss
averages over every position and is dominated by local prediction, so an arm
can have the lower loss and still fail to use distant context (Gao et al.
2025, "How to Train Long-Context Language Models (Effectively)", report the
same of perplexity). Two arms that differ by a fraction of a percent in loss
and by chance against perfect in a retrieval cell are separated by the cell.

### Pair checkpoint-bound capability answers

Score the same development capability answer panel at each named generation.
For a within-checkpoint Engram comparison, collect both conditions on that
generation:

```sh
klab eval RUN --checkpoint GENERATION --answers panel.json --engram-telemetry
klab eval RUN --checkpoint GENERATION --answers panel.json --engram-off --engram-telemetry
klab answer-pairs declared-pair.json --panel panel.json --runs-dir RUNS --output paired.json
```

For repeated matched-dense comparisons, pass `--reuse-verified-inventory`
with the work root containing the runs. Signed proofs can avoid reading unchanged
run inventory bytes again; changed files and runs outside the trusted work root
are hashed normally. Checkpoint weights and answer receipts are still verified
per invocation. The default is to hash the full matched-dense inventory.

The comparison declaration names each arm and pins its answer result file
digest (the hash in the saved `answers-*.json` name), exact checkpoint digest
and generation, run ID, training seed, panel SHA-256, and a minimum candidate
minus baseline accuracy delta. Example with placeholder digests:

```json
{
  "schema_version": 1,
  "panel_sha256": "<64-character SHA-256>",
  "minimum_delta": 0.02,
  "baseline": {
    "name": "engram_off",
    "lexical_engram": "bypassed",
    "receipts": [{
      "run_id": "run-1", "checkpoint": "step_00000080_gen_000004",
      "checkpoint_sha256": "<64-character SHA-256>",
      "result_sha256": "<64-character SHA-256>", "seed": 42
    }]
  },
  "candidate": {
    "name": "engram_on",
    "lexical_engram": "enabled",
    "receipts": [{
      "run_id": "run-1", "checkpoint": "step_00000080_gen_000004",
      "checkpoint_sha256": "<64-character SHA-256>",
      "result_sha256": "<64-character SHA-256>", "seed": 42
    }]
  }
}
```

Use `not_configured` for an arm without lexical n-gram memory. A pair must
have the same training seed, tokenizer, supervised target count and evaluation
runtime. Every receipt must bind the supplied panel and the verified
checkpoint generation. The reader re-derives each item's credit from its saved
response, finish reason and pinned answer key. It does not load the model,
replay generation, or claim independent evidence of split separation.
Tool-assisted scores are not silently accepted as weights-only answer scores.

The output exposes named rows with checkpoint identities, available Corpus
bindings and lineage, per-seed deltas, and overall and per-capability paired
item bootstrap intervals. Each arm must have the same verified architecture
across seeds. The threshold compares with the interval's lower bound; slices
with fewer than two items show the count and observed delta but have no
interval or threshold decision. If all per-item deltas are identical, the
empirical interval is a point and the automatic threshold decision is
unavailable. This describes the selected panel; it does not imply certainty
about future items. The interval is conditional on the chosen items and
checkpoints; it does not measure pretraining-seed variation.
Saved aggregates, when present, must agree with the re-scored items. This
does not authenticate or replay the original generation. A saved export is a sealed,
machine-readable document; the projection can also be called by other Lab
surfaces. No external services or sampling jobs are run by the comparison.

Opt-in telemetry counts actual lexical Engram calls in each condition. An
address collision is a distinct **effective** n-gram key mapped to an already
occupied address within the same stream and call. A repeated effective key is
not a collision, and neither is a tiered cache hit. Aggregates are sums of
per-call counts, not unique n-grams across the panel. Device observations
synchronize the evaluator and must not be used as a latency benchmark.
Unavailable cache, update, eviction, footprint and latency measurements are
labeled explicitly rather than recorded as zeros.

To display this same projection as a chart, launch the dashboard with
`--answer-comparison declared-pair.json panel.json` and open **Capability
comparison**. Select the pinned declaration, then press **Verify and compare**
to hash the checkpoint artifacts. Use the same verified export for agent
inspection; no second scoring pipeline is involved.

Optional item annotations `frequency_stratum` (`unseen`, `rare`, `common`)
and `probe_family` (`recall`, `novel_association`, `compositional_transfer`,
`override`) add rows and paired intervals for the pinned panel's declared
strata. These labels are the panel author's declarations, not a fresh count of
training occurrences. An omitted annotation does not imply a stratum.

A receipt reference can additionally list `observations`. Each entry pins
`kind` (`policy_synthesis` or `tool_use`), `result_sha256`, `suite_sha256`,
and `split`. Simulator-policy entries also require `collection_sha256`.
These saved results must bind the same verified run and checkpoint. The
export carries their native metrics alongside the weights-only answer row;
it does not average incomparable protocols or report tool syntax as tool
execution. The policy adapter denotes actual offline simulator execution,
while the tool-use adapter denotes AST/schema scoring with no calls executed.
Historical tool-use results without a suite digest cannot be joined; create
a fresh native score receipt. Neither adapter executes tools while reading
a comparison.

Set `require_matched_dense_baseline: true` when the baseline must actually
be dense. It refuses lexical/sparse memory, SubspaceBus, and non-dense block
mixers in the baseline. Lab verifies each run's input artifacts and its own
checkpoint-bound prepared manifest, then matches the shared input identities
across arms: token stream, target mask, tokenizer, batching and ordering,
committed targets, and validation bytes (including any mask). Different
architecture metadata in otherwise matching prepared manifests is allowed.
This is a data-and-budget match, not a claim that dense and sparse measured
FLOPs were equal.

Rows distinguish observed optimizer and training-loop timing from native
shape-based FLOP estimates. Estimates are not treated as hardware
measurements or used to match arms. The tiered observer identifies allocated
cache tensor bytes and logical backing-file bytes where supported, not
process resident or physical disk allocation. Energy and teacher cost stay
unavailable without an attributable measurement.

Scoped tiered-cache counters are differences between the start and end of
each evaluation, after checkpoint hydration. They report resident evictions,
dirty evictions, logical row writebacks, and backing-file bytes counted by
the weights and Adagrad files separately; `read_bytes` and `write_bytes`
remain the weights-file counters. Lookups from a frozen evaluation may
evict clean rows but do not train or write them back. A measured zero is
distinct from an unavailable counter on a backend without a tiered store.

Add `--engram-lookup-latency` to a CPU capability answer evaluation with a
named checkpoint to collect bounded host timings along with the counters.
The report summarizes every fourth eligible lookup, starting at the first,
up to 256 samples. It times synchronous tiered cache/backing-store fetches
or device-resident CPU table lookups, excluding address construction, tensor
copies, projection, and gate diagnostics. Timings include observer overhead
and run conditions: they are diagnostic wall-clock samples, not a
production throughput or physical NVMe latency benchmark. No timers run
unless requested. Accelerator timings and evaluations with no synchronous
lookups report an explicit unavailable reason.

#### Separately score a local tool-assisted answer condition

For a bounded positive control, add `--answer-local-lookup lookup.json` to
the capability answer command at an explicit generation. The input is a local
integer table with `schema_version: 1`,
`kind: "local_exact_integer_lookup"`, a `requests` map from panel item IDs to
record IDs, and a `records` map from record IDs to integer values. Requests
must exactly cover the panel. Missing records produce a typed missing result.
The evaluator executes a deterministic lookup and supplies its result as data
in the prompt without adding a separate answer cue. It does not execute
arbitrary programs, call a network service, or ask the model to choose a tool.

Attach the result under `observations` with
`kind: "tool_assisted_answer"`, its `result_sha256`, the answer panel digest
as `suite_sha256`, the `split`, a declaration-relative `lookup_path`, and
`lookup_sha256` from the saved tool-execution receipt. The comparison
requires the same lexical Engram condition as the arm. It recomputes the local
lookup outputs using the pinned file and verifies answer credit under the
tool-assisted mode. These metrics and any scoped Engram observations are
reported separately and never substitute for either weights-only arm.
Older receipts without an Engram observation stay explicitly unavailable.

Tool-assisted receipts are excluded from weights-only capability curves and
from adaptive Corpus study inputs. Older greedy answer receipts with no mode
or tool-execution field remain eligible.

Each comparison row includes the native training-phase lineage. The immediate
parent is reported only when the selected checkpoint and its run manifest
bind the same parent digest; this does not re-open the parent's files or
infer older generations. Staging reports the ordered stage labels and pilot
report digests from the run's own pinned `stage_evidence.json`. Checkpoint
exposure identifies the recorded counter basis (fresh work versus resumed
cumulative exposure) independently of those staging pilots. Unrecorded
evidence stays unavailable, and a modified pinned artifact is refused.

A teacher-collection digest attached to a simulator evaluation establishes
only that evaluation's context. Collection costs are not attributed to a
training checkpoint without a verified training or Corpus source binding to
the collection output that was consumed.

## Compare distributions across independent runs

`klab eval-distribution MANIFEST.json` reads existing standalone `--answers`,
`--ranking`, or `--decisions` JSON receipts. It neither opens checkpoints nor
starts training. Save the JSON returned by those commands (or use their saved
receipts). Designate a baseline and a candidate and select a numeric aggregate
from the native readout. Receipt paths are relative to the manifest:

```json
{
  "schema_version": 1,
  "evaluation": "decisions",
  "metric": ["overall", "accuracy"],
  "budgets": [32768, 65536, 131072],
  "threshold": 0.85,
  "direction": "at_least",
  "baseline": "repeat",
  "candidate": "varied",
  "paired_by_seed": true,
  "cohorts": {
    "repeat": ["repeat-41-256.json", "repeat-41-512.json", "repeat-41-1024.json"],
    "varied": ["varied-41-256.json", "varied-41-512.json", "varied-41-1024.json"]
  }
}
```

```sh
klab eval-distribution MANIFEST.json > comparison.json
```

Add separately trained seeds to each list for a population. One example
pair is only a wiring check, not an estimate of a treatment effect. The report
includes count, median, range and the empirical cumulative distribution
at each **exact applied target budget**, the
number passing the threshold, input and checkpoint digests, and per-run
acquisition intervals. Optional pairing requires identical seed sets and
reports candidate minus baseline and the four pass/fail transitions only
when both members are observed. Equal arm distributions can still hide some
seeds improving while others worsen. Use
`at_most` for a metric such as loss.

Each run contributes once per budget, and its observations must form a
contiguous prefix of the declared grid. Missing later checkpoints reduce the
observed count; they are not failures, zero scores, or interpolated points.
An acquisition is the first observed pass after the last fail, sustained
through the declared horizon at saved checkpoints. It is interval-censored
between those observations; a pass at the first positive budget is bounded
only above. A truncated trajectory is marked incomplete instead of being
called acquired. This is not a guarantee about behavior between saves.

Cohort labels must remain distinct after trimming whitespace. Use a JSON
number for `threshold` and a JSON boolean for `paired_by_seed`; strings are
not converted. Answer receipts must use weights-only evaluation.

Model Lab rejects incompatible panel digests, protocols, evaluator runtimes,
calibration conditions, and duplicated runs/seeds or checkpoints. The report
is descriptive: matching the evaluation contract does not establish that
training was randomized, independent, or compute-matched. Declare those
controls in the study and
confirm on untouched seeds before inferring a population effect. A native
single-item aggregate does not stand in for a stricter Workshop pair score.

## Counterfactual Symbolic IR Concordance & Waymark Gate

Checkpoints trained with zero-identity structural tokens (`zero_transducer_v1`
or `waymark_gate_v1`) can be scored directly on counterfactually re-seeded
SQLite micro-worlds or discriminative gate triples:

```sh
klab eval RUN_ID --checkpoint latest.json --concordance-ir --concordance-split heldout --ir-format auto
klab eval RUN_ID --checkpoint latest.json --waymark-gate waymark_gate.validation.jsonl
```

`--concordance-ir` reports `parse_valid_rate`, `counterfactual_exec_acc`,
`abstain_f1`, and `zero_identity_pass_rate` without soft regex repair or
prompt leakage into `[EGRESS]`. `--waymark-gate` scores `[provenance_ok,
sufficiency_ok, scope_ok]` marginals (per-bit accuracy, BCE, F1) and
corruption rejection accuracy over the 8-state joint gate output.
