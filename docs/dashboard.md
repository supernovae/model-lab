# Dashboard tour

Commands below use the [activated, provisioned environment](../README.md#install).

`klab dashboard` opens a local, read-only Streamlit app on the **Runs** page:
what is training now and how every earlier run went. The **Lab** and **Corpus** pages follow.
Each page answers one question, opens with the verdict, explains its
numbers in plain words and, when it has nothing to show, names the command that
would fill it. **Run detail** shows one run's telemetry (training curves, runtime,
memory, checkpoints) in tabs, and the Learn page closes the navigation.

```sh
klab dashboard               # WORK_DIR/runs + WORK_DIR/lab
klab dashboard --lab-dir DIR --runs-dir DIR
```

The default bind address is `127.0.0.1`. A container viewer may explicitly use
`--address 0.0.0.0` with a localhost-only host port mapping; see
[container usage](containers.md). Starting the dashboard replaces the CLI process
with Streamlit so stop signals and the server's exit status are preserved.

| Page | Question | What you see |
|---|---|---|
| **Runs** | What is training right now, and how did every earlier run go? | the run verified live by its heartbeat, then every run as a lineage of attempts with progress, loss, throughput and an outcome per attempt |
| **Lab home** | What happened, and what should I do next? | latest verdict, next-step cards with commands, counts, recent tries and probes |
| **Experiments** | Did my change help, and is the evidence good enough to act on? | verdict banner, per-probe table and charts, per-probe trends, history, side-by-side compare |
| **Models** | Where does each checkpoint sit on cost vs quality, next to known models? | checkpoint catalog, Pareto frontier, reference models, runs nobody has scored yet |
| **Behaviors** | What does the model actually do, and where does it fail? | greedy generations side by side, fact-recall hits and misses, needle by length, reliability diagram |
| **Explorer** | What is inside this model, and how does it process a sentence? | architecture diagram, per-token loss and top-k, attention maps, weight stats, residual activation RMS, expert routing, memory lookups, paired checkpoint comparison |
| **Corpus** | What did Corpus publish, and what evidence shaped it? | releases, source and annotation pins, duplicate decisions, typed storage, and indexed assertion evidence |

The Lab pages read records through the same verified reader as
`klab report` (`klab.lab_records`). A record that fails its seal is
listed as rejected, never shown as a result. Numbers are only put next to each
other inside one comparison group (`eval_group` for held-out loss,
`benchmark_group` for lm-eval, `item_group` for fact recall). A value from
another group is labelled **not comparable** and never silently mixed in.

Colors follow one palette (`klab.dashboard.ui`). Status colors pass WCAG
AA contrast against white text, and they always come with an icon (✔ ▲ ✖ ≠ ⊘),
so color is never the only signal. Charts use colorblind-safe series colors and
a perceptually uniform heatmap scale (Viridis). The layout is wide and its
columns stack on narrow screens.

The screenshots below come from a demo lab: a 2-layer, 32-dimension baseline
trained for 60 steps on synthetic text, plus four one-variable tries (wider
FFN, a third layer, 4 experts with 1 active, an n-gram memory table) at the
standard tier, one full-tier probe and three explorations. The models are tiny
on purpose. The point is how the pages read, not the scores.

## Corpus

The **Corpus** page reads releases and typed artifacts from the dashboard's selected work root
(`--work-dir` or `KLAB_WORK_DIR`). Run store and Lab record selectors are
independent of this root.

### Published releases

**List published releases** discovers locations under the work root, including
metadata-only freezes in place. Select a location or enter `CORPUS@RELEASE`.
The page checks the release manifest's identity and the hashes of the control
files it opens. It shows declared bytes, kept and dropped counts, sources and
licensing records, and sidecar pins and exclusion counts from TRAIN selection.
Sidecar pins describe what the build used. A row does not verify the local
sidecar payload. A page contains up to 20 rows, and each control file is capped
at 16 MiB. The badge lists the files checked when the page was read.

**Duplicate decisions** pages the published audit. When the release also names
a retained exact index, **Query duplicate evidence** pages indexed groups and
members using the release's recorded policy. A matching retained decision
stage adds representatives and drop reasons. The app requires current
host-local proofs for these stages and displays the ordinary CLI command to
refresh them. For source, annotation or audit pages, the metadata path reads
no training or document payloads.

**Find recorded training runs** looks up the release ID in configurations in
the currently selected run store. It returns up to 20 direct Corpus exports or
token mixtures with that exact release revision. Matching local locations
also link back to Corpus from Run detail. Additive mixture identities and
run-owned copies in other work roots require their own artifact inspection.
The run links describe recorded inputs. Use `corpus consumers` to verify run
evidence against a release.

On the retained 390.03 GB Workshop release with 20,869,920 documents, ten
in-process warm reads of the same 20-row page took a median 4.13 ms and
1.60 MB of logical reads for sources, or 20.40 ms and 8.44 MB for published
duplicate decisions. The duplicate view verified the 6.88 MB audit containing
13,921 decisions. Measurements exclude rendering and physical media I/O.

### Typed artifacts

**Scan inventory** reads typed store receipts and
file metadata on demand. It shows recorded sizes and observed retention and
returns 20 artifacts at a time. The optional kind filter applies to rows and
the totals cover the typed store. An incomplete scan shows its problems and
withholds reclaimable bytes.

Select an artifact from the inventory or enter its full `KIND/KEY` ID to inspect
one receipt. Follow direct dependencies from a compilation back to its sources.
The detail view shows advisory source pins, recorded coverage, compilation
options, and sequence counts when available. It pages sources and dependencies
without reading sequence payloads. The equivalent CLI is
[typed artifact inspection](corpus-preparation.md#inspect-and-retain-typed-corpus-artifacts).

A relation index supports indexed outgoing assertions by exact entity name,
evidence by full assertion ID, and unresolved source records. A page contains
up to 20 records, with the relation reader's byte limit. The app uses an
unchanged host-local verification receipt for each query. If the receipt is
missing or stale, run the displayed `klab corpus relations inspect KEY` command
and submit again. The CLI verifies the bytes and records a fresh proof where
the filesystem supports it. The dashboard checks the proof and file generations
without writing receipts or starting a cold payload scan. Published typed
artifacts keep their keys and formats. Existing typed stage proofs refresh
once under the new inspector.

On synthetic NVMe indexes with the OS page cache warm, the table compares
forced byte verification with receipt-backed queries of the same 20-assertion
page. Read counts are Linux process logical bytes. Each cell is the median of
ten queries in one process, excluding Streamlit rendering. Rows and cursors
matched in every trial.

| Assertions | Verify bytes before query | Query with receipt |
| ---: | ---: | ---: |
| 25,600 | 2.70 ms · 4.79 MB read | 0.57 ms · 56 KB read |
| 256,000 | 23.75 ms · 49.93 MB read | 0.62 ms · 64 KB read |

### Representation comparisons

Save a measurement with `klab corpus relations compare`, then open
**Representation comparisons** in Corpus. List saved keys or enter one directly.
Choose a split to compare token counts including EOS, deltas from the baseline,
serialized text and lineage bytes, and recorded fidelity and qualifier omissions.
Each report names its canonical relation index and tokenizer. The page verifies
the saved report and reads neither compiled text nor a tokenizer. Counts describe
the serialization before packing and training.

### Studies

Start the dashboard with `--study DECLARATION` for each study to include.
**Studies** in Corpus lets you choose a development result, verify a page of
its recorded evaluations, and open the pinned recipe and published result.
The observation detail shows the exact evaluation, checkpoint, tokenizer and
panel digests and links to the run in its recorded store. Generated answers
show their completion caps alongside their counts. Missing or mismatched
receipts show their verification status. The view opens no training arrays,
checkpoints or final evaluation results. See the
[study declaration contract](corpus-preparation.md#inspect-pinned-corpus-study-results).

## Runs

A long run is rarely one process: every recovery is a new run whose parent is the
run it resumed. The page groups such a chain into one **lineage** and shows it as
one job: tokens trained against the budget, the furthest step, the latest and best
validation loss, throughput, and the time left at the newest attempt's rate.
**Active now** lists a lineage only while one of its attempts has written a
heartbeat in the last 150 seconds; a stored `running` status alone is shown as
**Not verified**, never as training.

Open **Loss curve and attempts** for one loss curve stitched along the path to the
newest attempt (updates that a recovery repeated appear once; diamonds mark where
each attempt ended) and a row per attempt, newest first:

| Outcome | Recorded facts behind it |
|---|---|
| **Training** | status `running` and a fresh heartbeat |
| **Not verified** | status `running`, no fresh heartbeat; `klab workspace settle` marks such runs interrupted |
| **Completed** | the run reached the end of its budget |
| **Paused cleanly** | stopped by a signal or the `CANCEL` file, with a resumable checkpoint at its last step |
| **Interrupted** | stopped any other way, or without a resumable checkpoint |
| **Memory spill**, **Out of memory**, **Non-finite loss**, **Disk full**, **Corrupt restore**, **Failed** | the run failed; the recorded reason is shown in full |
| **No progress** | stopped before completing an update |

A good outcome is lowered to a warning when the attempt trained more than 15
percent slower than the run it resumed, and a recovery that changed
`runtime.parallel.mode` or ran under a different Lab version says so in its row.
**Steps redone** counts the updates after the attempt's last verified checkpoint,
which the next recovery repeats. An attempt off the path to the newest one is
marked a dead end. Each attempt links to its telemetry.

## Lab home

![Home: latest verdict, next steps, recent activity](assets/dashboard-home.png)

The newest probe verdict leads (the same banner as `klab probe`). Next to
it, **Next steps** turns the lab's state into commands, each with a reason:

- the latest verdict, when it names a command (escalate, compare, rerun);
- candidate checkpoints that have held-out loss but no fact-recall or needle
  evidence yet (`klab probe RUN --config standard`);
- no lab checkpoint has lm-eval accuracy yet, so none sits on the reference
  curve (`--config full`);
- plain `klab train` runs that no lab record has scored
  (`klab probe DIR/RUN`);
- runs nobody has looked inside yet (`klab explore RUN`).

At most four steps are shown, in this order.

Recent activity lists tries and probe batteries, newest first, verdict first.
A try that never reached a verdict says so (for example `failed`). An empty lab
shows the two commands that get you started.

## Experiments

![Experiments: verdict, probe table and comparison charts](assets/dashboard-experiments.png)

Pick a result (a try's arms or a `klab probe` record). The page shows:

- the banner (verdict, next action, held-out guard, tiers run);
- four headline metrics;
- the probe table, with a meter centred on the baseline whose full half-bar is
  the fail threshold;
- baseline vs candidate bars;
- needle accuracy by length.

**History & trends** plots any probe across every result, colored by verdict.
A trend only joins results measured the same way: one probe-suite digest and
one comparison group (the eval group for held-out probes, the benchmark group
for lm-eval, the item group for recall and needle). Pick the group in the
selector (default: the newest result's); the other groups are hidden and
counted, and older results that recorded no group are listed as such. It also
lists tries that never ran a probe battery, each with the command to probe it.

![Compare: paired deltas, refused across groups](assets/dashboard-compare.png)

When the verdict suggests a rerun or escalation, the page shows a read-only
follow-up plan built from the sealed request: benchmark selectors, runtime and
resource values, checkpoint digests and baseline provenance. Fields the record
does not hold are listed as missing. The plan is not an executable declaration;
review it and write a new probe config yourself. For a `NOT_COMPARABLE` try the
plan lists the failed comparison checks instead: fix those inputs before a new
`klab try`, since an unchanged rerun cannot fix comparability.

**Compare** runs the same engine as `klab compare`: paired deltas ± SE for
each metric against other results and, optionally, the reference models. Cells
read **better**, **worse** or **within noise** (|Δ| ≤ 2 SE). **Not comparable**
gives the reason (for example, held-out loss against a reference with another
tokenizer). **Not run** means no result carries that measurement, as for the probes
above the fast tier; the cell names the command that measures it.

## Models

![Models: checkpoint catalog](assets/dashboard-models.png)

The **Catalog** has one row per verified checkpoint: resident and active
parameters, training tokens, and the newest held-out loss, fact recall and
lm-eval accuracy, with the records they came from. The caption reminds you
that a column is only comparable inside one group.

![Pareto frontier: lab runs on the reference curve](assets/dashboard-models-pareto.png)

**Pareto frontier** plots quality (held-out loss, lm-eval accuracy or fact
recall) against a cost (resident or active parameters, weight bytes, training
tokens, scoring latency) within one comparison group. Reference models appear
as purple diamonds wherever they share the group (lm-eval and fact recall,
never our held-out loss). Details: [probes](probes.md#dashboard).

**Reference models** lists the pinned public checkpoints and their packaged
scores, and explains what they can and cannot tell you. **Not yet scored**
lists plain `klab train` runs in the run directories that no try or probe
has measured, each with the `klab probe DIR/RUN` command that
places it in the catalog and on the frontier.

## Behaviors

![Behaviors: generations side by side](assets/dashboard-behaviors.png)

![Behaviors: fact recall hits and misses](assets/dashboard-behaviors-recall.png)

- **Generations.** The degeneration probe's greedy continuations, candidate
  next to baseline, with seq-rep-4 and distinct-n. A loop warning appears when
  more than half of the 4-grams repeat.
- **Fact recall.** Every held-out item with what was expected and what each
  arm picked (fractional credit for ties), misses first. In-context recall (the
  fact is stated in the prompt) and closed-book recall (the run's own
  withheld-facts training facts, from its `dataset.synthetic_seed`, asked with
  no context) sit side by side; for a run not trained on `withheld_facts` the
  closed-book block shows why it was not scored instead. The
  closed-book block also shows the never-trained control facts, which should
  stay at chance. The demo above shows what this is for: every lab model picks
  the same candidate for every question of a relation (`red`, `panda`), which
  no aggregate accuracy would tell you. It is the near-uniform prior of an
  untrained model, not candidate order (shuffling the candidates changes
  nothing; see [probes](probes.md#probes)); the page flags it as a constant
  pick.
- **Needle in a haystack.** Retrieval accuracy against context length, one line
  per checkpoint (its newest result) within one item group. Needle lengths are
  fixed character counts, so lab runs and references share a group; results
  with other items or lengths form another group. Pick the group in the
  selector (default: the newest result's; the others are counted as hidden).
  The chance line comes from that group's own results and is omitted when it is
  unknown or they disagree.
- **Calibration.** A reliability diagram (confidence of the top guess against
  how often it was right; marker size = share of tokens), candidate against
  baseline, with ECE.

![Behaviors: reliability diagram](assets/dashboard-behaviors-calibration.png)

## Explorer

The explorer looks inside a small checkpoint: up to
`klab.explorer.MAX_PARAMETERS` (60M) parameters and `MAX_TOKENS` (128) tokens
of sample text. Bigger models show only the architecture diagram, which comes
from the config alone, so nothing is loaded. On the page, pick an immutable
`step_*_gen_*` generation or a pinned try or probe record and enter a sentence.
Generations under `LAB/runs` and the configured run stores are listed with
their step; `latest.json` pointers and reference models are not. The page
always explores on CPU. From the CLI (see [looking inside](models.md#look-inside)):

```sh
klab explore RUN --config explore.yaml
klab explore RUN --json        # the full payload
```

Results are sealed records under `LAB/explorer/<checkpoint sha>/<key>.json`,
keyed by checkpoint digest, sample text, explorer format and the runtime that
produced them (engine, backend, device index, precision). ROCm and CUDA are
distinct even though Torch calls both `cuda`. The checkpoint is loaded and
authorized before every cache lookup, and an edited or mismatched cache file is
recomputed. Output reports the producing runtime and whether the cache was
reused.

Exploration uses the same runtime preparation as `klab probe`: CPU by default,
or `--runtime`/`--runtime-profile` authorized by the run's runtime policy.
`--resource-envelope FILE` is checked before the command and before every
stage. An out-of-memory error becomes a clear message, memory is released and
nothing is cached. Each invocation prints its own
`LAB/explorer/operations/<invocation-id>/CANCEL` path to stderr; touch it to
stop that invocation at the next stage. MLX checkpoints and attached semantic
packs are refused with a reason.

![Explorer: architecture and parameters (MoE run)](assets/dashboard-explorer.png)

- **Architecture.** Embedding → each layer (attention heads, dense FFN or
  experts with the active ones highlighted) → memory table → output, with
  parameter counts per component taken from the shape-only tensor inventory.
- **Tokens.** The sample text with each token shaded by its loss. Hover a token
  for its loss, rank and the model's next guesses. Below it: a per-token loss
  chart and the top-k guesses after any position, from the shared scoring path
  the probes use.

![Explorer: per-token loss and next-token guesses](assets/dashboard-explorer-tokens.png)

![Explorer: attention map of one head](assets/dashboard-explorer-attention.png)

- **Attention.** One heatmap per layer and head, computed by the attention
  module's own softmax (`DenseAttention.attention_probabilities`, which the
  forward pass also uses). Four plain numbers describe the head: how far back
  it looks, its share on the previous token, its share on the first token
  (attention sink) and its spread (entropy). Latent and block-sparse layers
  select or compress keys and expose no per-key weights; the page says so
  rather than showing something made up.
- **Activations.** Token-aligned residual-stream RMS, calculated in
  FP32 before reduction: `residual_pre` is the input to the attention normalization,
  `residual_mid` follows the attention residual, and `residual_post` follows the
  FFN residual (the next block's normalization input, or final normalization input).
  These are descriptive magnitudes, not attribution or a quality verdict. Only
  per-token scalars are retained, not full residual activation tensors.
- **Weights.** RMS per stored tensor (hover for norm, max |w| and shape) and a
  histogram of any tensor (sampled above 200k values, which the title says).

![Explorer: expert routing](assets/dashboard-explorer-routing.png)

- **Expert routing** (MoE runs). A token × expert heatmap of gate weights per
  layer, router entropy and each expert's share of tokens, so you can see
  collapse at a glance.

![Explorer: memory lookups](assets/dashboard-explorer-memory.png)

- **Memory lookups** (memory runs). The rows each token read in each table
  (↺ marks a row an earlier position already read: the same n-gram or a hash
  collision), each table's reuse rate and the per-token memory gate. When every
  address of an n-gram table is just one earlier token's id modulo the table
  size, a warning says the table is acting as a single-token table.

### Compare checkpoints

Choose two pinned selectors and a shared sentence, then press **Compare**. Both
explorations run on CPU. The two records must be sealed and verified, name
distinct checkpoints, and share the tokenizer digest, exact text, token IDs
(including the initial EOS) and runtime. Truncated inputs and missing activation
diagnostics are refused.

The paired RMS heatmaps share a scale; signed deltas are **right minus left**,
centered on zero. Different architectures show their layer overlap and individual
values but hide deltas (`architecture_matches=False`). Expert routing is shown
separately for each checkpoint; dense FFNs have no MoE router. Changing a selector
or sentence hides the previous result until you run again. A failed new comparison
clears the prior comparison, so old charts cannot appear under a new selection.

## Run detail

Under **Overview**, **Recorded mixture lineage** opens the mixture evidence
embedded in the selected run's pinned preparation manifest. It shows the base
release, any ordered additive release and prior split inventory digest, the
tokenizer and recipe digests, and scheduled tokens by stratum. Where the saved
validation path identifies a local base release, the panel links to it. The CLI
returns the same evidence.

```bash
klab corpus mixture-lineage RUN_ID --runs-dir RUNS
```

Both paths read the run's manifests. The scheduled counts precede trainer
shifting and block-edge loss, and the recorded lineage remains available when
the original mixture directory has moved.

One page shows one run (or several, overlaid). It opens from an attempt on the
Runs page, or from a stable link:

```text
/run?store=<URL-encoded run store path>&run=<RUN_ID>&tab=<TAB>
```

The page starts with the run's name, its outcome as on the Runs page, where it got
to, and links to the earlier and later attempt of its lineage (the tab is kept).
A tab bar then selects the question; the choice is kept in `tab`:

| Tab | Question |
|---|---|
| **Overview** (`overview`) | Which run is this, and how is it configured? |
| **Training** (`training`) | Is the loss falling, and how fast is it training? |
| **Evaluation** (`evaluation`) | Is it improving on data it never trained on? |
| **Engram memory** (`engram`) | Is the n-gram memory being read and filled? |
| **Architecture** (`architecture`) | Are the expert and memory parts in use? |
| **Runtime** (`runtime`) | Where does the time of an update go? |
| **Device memory** (`memory`) | How close are the devices and the host to full? |
| **Checkpoints** (`checkpoints`) | What can be resumed or sampled from? |
| **Stages** (`stages`) | Which stage of its life is the run in? |
| **Snapshot** (`snapshots`) | What is every recorded value right now? |
| **Generate** (`generate`) | What does a checkpoint of this run write? |

The run selector, the pilot filter and the refresh interval are in the sidebar of
this page only. The former per-topic pages and their paths (`/training`,
`/engram`, ...) are gone; use `/run` with a `tab`.

**Overview** states what was trained in plain words, each from the saved
configuration: the model's size, its Engram memory, how many tokens one update
reads, the budget, the learning-rate schedule, the hardware and the training data.
A fact the run did not record is left out. **What happened** lists the events that
changed the run's course (recoveries, layout changes, saved checkpoints, the stop or
failure and its reason), newest first; stage changes and validations stay in the
full event table below it.

**Device memory** draws every reading in GiB, one panel each: what the framework's
allocator holds and reserves on the device, and the host's process RSS and available
memory.

**Engram memory** is separate from device and host memory. Training opens with a
compact memory summary and three curves: training loss, validation loss and
throughput, when recorded. Use the metric selector to add other curves.

The **Engram memory** tab explains the memory before it shows numbers. *What an
Engram is* is a short primer (address, value, gate). *How this memory is built*
lists the run's tables from its configuration: site, n-gram length, hash head, rows,
row width and parameters. *What it is doing now* gives each site's latest values as
tiles that say what the number means and what it was at the start of the run:

| Tile | Meaning |
|---|---|
| **Gate** | how much of the row it read the model adds, from 0 (ignore) to 1 (add all) |
| **Push (derived)** | gate × value norm ÷ hidden norm: the approximate size of what the memory adds, relative to the hidden state. Shown only when all three were recorded at the same step |
| **Value norm**, **Hidden norm** | length of the vector read from the tables, and of the hidden state it is added to |
| **Distinct rows read** | different rows read, of all lookups in one forward pass of the site |
| **Reuse** | lookups that hit a row already read in the same document; repeated n-grams and hash collisions are not told apart |
| **Rows read per document** | share of a table's rows one document reads; not how much of the table is trained |
| **Hottest row** | share of lookups on the single most-read row |

*How it changed during this run* draws the same values over the run's steps, one
line per site, and *What to look for* says how to read a falling gate, a rising value
norm and differences between sites. Values are recorded per site, not per table.
They are target-weighted forward diagnostics, so counts can be fractional; a missing
value is shown as unavailable, never as zero. The page does not infer gradients,
parameter updates or quality gains: only a controlled comparison shows whether the
memory helps.

Snapshot inspector filters current recorded metric values and their changes from
the preceding observation, displays the saved configuration, shows recent events,
and inspects an explicitly selected checkpoint generation (newest by default).
It reads projected metadata only; no weights are loaded and no inference runs.
Save-time verification is distinct from a current local file check; the
**Checkpoints** tab verifies files. For a child stage that lengthened its
parent's context, the tab's **Context extension** table lists the parent's and
the run's context length, RoPE base and scaling, and the attention kernel when
that changed.

The **Evaluation** tab draws every `validation/` metric against the step for the
selected runs, so several runs overlay (for example the arms of a sweep). Dotted
lines mark saved checkpoints, and a second chart shows each metric's change since
the run's previous evaluation, which is where a bend in training stands out.
With [`evaluation.gradient_bottleneck`](evaluation.md#gradient-bottleneck) set,
the share of the logit gradient the head loses is drawn here too.

With `evaluation.grmc.enabled: true`, the **Compartmentalization** tab on Run detail
plots Iso-FLOP Pareto frontiers (explicitly separating dense trunk + fast-weight
contractions from `O(1)` lookup bandwidth), `delta_fact` vs `delta_algo` and `SSI`
trajectories, surgical amnesia / shard-swap bars, `working_bus` vs `memory_bus`
effective rank, `eta_head`, and PKM operator health. When `logging.paper_ledger.enabled: true`
writes sealed ledgers under `WORK_DIR/experiments/<id>/`, inspect early-stop advisories
and export publication vector figures (`uv sync --locked --extra plots`) from the CLI:

```sh
klab grmc generate-probes --canary-corpus-out /tmp/factual_canaries.jsonl
klab grmc advise --exp darkmatter-grmc
klab grmc plots --exp darkmatter-grmc --output /tmp/figures
```

Automatic refresh defaults to ten seconds and offers two seconds, thirty seconds,
or paused. **Refresh now** refreshes the telemetry fragment without a full-page
rerun. Only the selected runs are read. A failed read keeps that selection's
last successful snapshot with a visible stale-data warning; it never shows
another selection's data.

### Browse separate run stores

`--runs-dir` is the primary store; add named directories alongside it:

```sh
klab dashboard --runs-dir /data/klab/runs \
  --run-store 'Pilot=/data/pilot/runs' \
  --lab-dir /data/klab/lab
```

`--run-store LABEL=DIRECTORY` is repeatable. The **Run store** sidebar selector
appears only when extra stores are configured. It switches the entire telemetry
view without merging or copying databases. Labels and directories must be
distinct. A missing store is shown as unavailable, never created or replaced by
another store. Run selections are remembered per directory;
checkpoint and metric selectors reset on a store change, and stale snapshots are
also scoped to that directory. Identical run IDs in different stores stay separate.

The `LAB/runs` store, where lab tries train, is added as **Lab tries** when it
holds a database. The dashboard opens on the store with a run recorded as
running and updated in the last 15 minutes (a killed run stays "running", so
the stored status alone does not count), and selects that run, so a try in
progress shows its training without touching the selector. With none, it opens
on the primary store.

`--lab-dir` selects the Lab records for Home, Experiments, Models and
Behaviors. Explorer sees the selected run store plus `LAB/runs`. Changing the
run store does not change the Lab records directory.

### Focus and evidence

The sidebar shows model names, exact run IDs, recorded status and update timestamps.
**Focus recorded running runs** selects running records in the chosen store; stored
status does not verify process liveness. **Open this run** links to Training with the
configured store path and run ID. Missing linked stores stop rendering; missing or
hidden runs select nothing instead of silently substituting another model. Store
links only select configured/discovered stores, never arbitrary filesystem paths.

Training opens with observed training and validation loss, change since the previous
observation, and their evidence limits. Capabilities require verified checkpoint
probes; memory activity alone does not demonstrate an improvement. Explorer's memory
lookup plot maps token positions to recorded table/row addresses. It does not label
hashed rows as concepts or claim neuron connections. It reads existing exploration
payloads and adds no model execution.

## Generate

**Generate** uses native dashboard controls, with prompt and continuation side by
side. It lists complete eligible local snapshots across the selected run store,
newest UTC save time first, independently of telemetry run filters. The **LATEST**
marker identifies the newest published verified checkpoint, including one from
an unfinished training run. It does not mean the latest completed training run.

An unpinned session defaults to that newest save. **Refresh snapshots** reads the
catalog without loading weights. Explicit choices and deep links stay pinned;
**Use latest** clears the pin and refreshes the list. Stable links accept `store`,
`run`, and `checkpoint`. Missing links fail without substitution. A new save never
changes an in-flight request. Missing and incomplete file inventories are excluded; every load is verified again.

### Checkpoint counts

The Overview and Checkpoints summaries distinguish the store-wide available count,
the selected runs' available count, and the newest saved step. The retained-save
table and latest recorded retention event show which files remain and why a new
checkpoint may replace an older one without increasing the count. Save sequence
numbers (Gen 2 or checkpoint_id 2) identify one run's second save, not the total
number of checkpoints. Lab Home's **Scored checkpoints** counts sealed lab scores,
including references, and is separate from training snapshots.

### CPU sampler

The dashboard sends bounded JSON requests to a separate loopback CPU sampler.
`KLAB_SNAPSHOT_SERVICE_CONFIG` points to a JSON file containing the allowed
`store` and `url`, for example:

```json
{"store": "/data/experiment/runs", "url": "http://127.0.0.1:8502"}
```

Set that environment variable for both processes, and run
`python src/klab/dashboard/snapshot_sampler.py` in the provisioned environment
(not through Streamlit).

Keep the sampler's 10 GiB memory cap, two CPU threads and 200% CPU quota,
separate from the dashboard's resource envelope. Checkpoints exceeding 5 GiB of
inventoried files are refused. The service only binds the configured 127.0.0.1
port, rejects browser origins and unexpected Host values, and does not log prompts
or outputs. The dashboard UI never loads a model.

**Generate completion** verifies and loads the exact selected digest through the
native loader. Cold verification checks finalized contents, manifest, model
configuration, tokenizer and Engram state. Recorded save-time verification alone
never replaces it. Partial or staging directories are never loaded. A save is
listed only if its weight files total at most 5 GiB; the optimizer state beside
them in a pretraining checkpoint does not count, because the preview never loads it.
For the same reason a Generate load size-checks the optimizer state but does not
re-hash it, and does not hash the run's own prepared arrays (`data/*.npy`, 48 GB or
more for a pretraining run) either; their sizes are checked against the run manifest.
The loaded identity records `training_state_hashed: false` and `run_data_hashed:
false`, and such a load refuses to be used for evaluation. The weights, tokenizer and
manifests are still hashed, and resume, promotion, evaluation and every other
verifier still hash everything. Each generation is verified once per load, not once to
check it and again to read it. On a 1.2B-parameter run this takes a load from about
90 s to about 8 s.

One shared lock spans verification, eviction, loading and generation. Busy requests
are refused rather than queued; the old model is released before another loads.
Failed loading leaves no fallback model. The UI distinguishes the selected snapshot,
sampler status at observation time and output identity. Cold verification can take
minutes; generation is token-bounded, not forcibly cancelled at a wall-clock limit.

### Prompts and sampling

Prompts start blank; example prompts are added only when you pick one. Sampling defaults are temperature **0.7**,
top-k **40**, seed **42** and **32** new tokens. Temperature 0–2, top-k 0–200
(0 disables), a seed and 8–512 new tokens are supported. The combined prompt/output
limit is 1,024 tokens and is checked before generation. Longer requests take longer;
EOS may end a completion before its cap.

Temperature zero is greedy. A fixed seed helps repeat a sample; changing it explores
variation, not quality. Exact output can vary across runtimes. **Reset sampling
defaults** restores the controls, keeps the prompt and snapshot, and clears the
prior result without inference. Results retain the exact input, controls and
verified identity, and the continuation can be downloaded.

Prompts and outputs are never added to training data. Generate refreshes
manually so it does not interrupt a request.

## For developers

- `klab.dashboard.lab_data`: everything the lab pages show, with no
  Streamlit import (tested in `tests/test_dashboard_lab.py`).
- `klab.dashboard.lab_pages`: the five pages. `probes.py` keeps the
  shared probe components (banner, table, charts, Pareto). `explorer_view.py`
  turns an exploration into figures and HTML. `ui.py` holds the palette, chips,
  page headers and empty states.
- `klab.explorer`: the explorer data layer. It reads architecture from
  the config, and weights and activations from the verified loader. Attention
  comes from the module's own softmax, memory reads from forward hooks on the
  tables (the hash is never re-implemented), and routing from
  `diagnostics="full"`.
- Page renders are tested with `streamlit.testing.v1.AppTest` (empty and
  populated labs, the real `app.py` entry point). CI's `lab-loop` job runs
  them together with the probe and explorer tests.
