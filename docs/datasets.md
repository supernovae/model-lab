# Datasets

A run's `dataset` section says where its text comes from. Lab reads it, prepares
token arrays once and reuses them for every run whose data, tokenizer and
packing match, whatever the model size or optimizer.

## Source kinds

`dataset.source` names how data is read, never which dataset it is, so a new
dataset needs no Lab change.

| `dataset.source` | Reads | Required fields |
| --- | --- | --- |
| `local_text` | JSONL files, one `{"text": ...}` document per line | `train_path`, `validation_path`, `license` |
| `local_chat` | JSONL conversations, rendered by a [chat template](post-training.md#chat-templates) | `train_path`, `validation_path`, `license` |
| `local_preference` | JSONL [chosen and rejected reply pairs](post-training.md#preference-optimization) | `train_path`, `validation_path`, `license` |
| `local_token_mixture` | a [token mixture](token-store.md#mixture-output) | `mixture_declaration_path`, `mixture_output_path` |
| `snapshot` | a pinned, retained [snapshot](#pin-a-dataset) | `revision`, `license`, `train_path`, `validation_path`, `source_manifest_path` |
| `huggingface` | a Hugging Face dataset streamed at a pinned revision | `dataset_id`, `revision`, `license` |
| `synthetic` | a built-in offline generator for smoke tests | none |

Paths are relative to the config file. Train and validation must be different
files, and local sources refuse a conversation or document that appears in both.

Every source also takes budgets: `train_max_documents`,
`validation_max_documents`, `train_max_tokens`, `validation_max_tokens`, and a
`cache_dir` for prepared arrays.

### Hugging Face streams

```yaml
dataset:
  source: huggingface
  dataset_id: HuggingFaceFW/fineweb-edu
  dataset_config: sample-10BT
  revision: 87f09149ef4734204d70ed1d046ddc9ca3f2b8f9
  license: ODC-By-1.0; Common Crawl Terms of Use
  cache_dir: work/data
  train_max_documents: 500000
  validation_max_documents: 5000
  train_max_tokens: 400000000
  validation_max_tokens: 4000000
```

`text_field` (default `text`), `train_split` (default `train`) and
`validation_split` are optional. Without a validation split, validation is the
documents after the first `train_max_documents` of the training split. A stream
can cut its last document at the token budget; use a snapshot when you need
whole documents, deduplication and a local copy.

### Synthetic fixtures

`synthetic_task` picks `stories` (the default), `instruction_reference`,
`chat_recall`, `engram_recall`, `withheld_facts`, `tool_use_and_injection` or
`repeat_token`. `tool_use_and_injection` generates deterministic single-call,
parallel-call, missing-parameter clarification, and indirect-prompt-injection
conversations in the `agentic_v1` format. The offline fixtures exist for smoke
tests, tool-safety checks, and the probe battery, not for training useful
models.

### Repeated symbols

`repeat_token` is SpamLang from [Lost in
Backpropagation](https://arxiv.org/abs/2603.10145) (section 3.2): every document
is one uniformly drawn symbol repeated. Any model can learn it, so a model that
does not is failing to optimize, not failing to represent it.

```yaml
dataset:
  source: synthetic
  synthetic_task: repeat_token
  synthetic_repeat_length: 64    # tokens per document
  synthetic_seed: 42
```

The symbols are the run's tokenizer's whole-word tokens: a space followed by
letters, which the tokenizer encodes back to exactly that one token. The
pre-tokenizer splits repeated words apart, so a document tokenizes to its symbol
token repeated `synthetic_repeat_length` times, then `<eos>`. To vary the
vocabulary, give runs tokenizers of different sizes; the prepared data manifest
records the symbol count as `repeat_token_symbols`. It is below
`model.vocab_size`, because bytes, special tokens and word pieces are not
symbols; report it next to the vocabulary size. The first token of each
document cannot be predicted, so the loss cannot fall below about
`ln(symbols) / (synthetic_repeat_length + 1)` per token. The task needs an
existing tokenizer and cannot train one. A tokenizer fitted on a snapshot names
that snapshot in `tokenizer.origin`, as in [several runs, one tokenizer](#several-runs-one-tokenizer):
the documents are drawn from the tokenizer, so its digests bind their content.

A tokenizer whose vocabulary is exactly the symbols, with no bytes or word
pieces, would make the symbol count equal the vocabulary size as in the paper.
Lab does not build one yet; it would be a new tokenizer kind beside ByteLevel
BPE, worth adding if an experiment needs that exactness.

### Binary experimental designs

`klab data binary-design STUDY.json --output RECEIPT.json` runs a small
CPU-only identifiability check before training a model. It assigns each
configuration a mask from 0 to `2**variables - 1`: bit 0 corresponds to
variable 0, with unset bits mapped to -1 and set bits to +1. The JSON declares
exactly these fields:

| Field | Meaning |
| --- | --- |
| `variables` | 2 through 8 binary variables |
| `test_masks` | Nonempty, unique untouched configurations; no learner or sampler observes their labels |
| `budget` | Meaningful observations per acquisition policy, without replacement; must fit even with bit 0 held at zero |
| `seeds` | 1 through 16 unique 32-bit nonnegative random seeds |
| `terms` | Extra interaction terms of order three or higher; each term is a sorted list of distinct zero-based variable indices. The intercept, main effects, and all pairs are automatic |
| `worlds` | Named `independent` worlds generate independent standard normal labels, or `polynomial` worlds specify `coefficients` with `term` and numeric `value`. Omitted coefficients are zero; the intercept term is `[]` |

The random design draws uniformly from the training pool. The informative
design greedily chooses the largest residual row norm in the declared
interaction basis, breaking ties by mask. The restricted control uses the
same greedy rule but only where bit 0 is zero. The design knows the declared
basis, not the labels. Each policy sees the same number of observations and
is scored on the same untouched masks.

The receipt reports the training masks, observation count, held-out RMSE for
a lookup table with training-mean fallback, additive regression, interaction
regression, and the ground-truth oracle. It records the NumPy least-squares
numerical rank, full-column-rank condition number (null when underidentified),
and polynomial coefficient RMSE only when ground truth exists and the
design identifies every coefficient. The oracle has
access to the true labels for score validation only. Ranking these learners by
this fixture does not establish a neural scaling law. The versioned receipt
binds the input SHA-256 and NumPy version; wall seconds describe that run and
are not expected to reproduce exactly. Output must not already exist.


## Pin a dataset

For a Hugging Face dataset you want to keep, write a source declaration, lock it
and take a snapshot:

```sh
klab data lock source.yaml --output source.lock.json --json
klab data snapshot source.lock.json --output snapshot --json
```

- **The declaration** names the repository, an exact commit revision (moving
  names such as `main` are refused), the configuration, the split mapping and
  the text field. It runs no repository code; unsupported formats are refused.
- **Selection:** `selection.mode: bounded` keeps a number of documents per
  split; `exhaustion` reads splits to the end. Both have resource limits. An
  exact-text deduplication policy can remove repeats within a split and drop
  training documents that also appear in validation.
- **The snapshot** keeps the lock, the selected records, their source positions,
  what was excluded and why, and content digests. Never edit one; a different
  selection is a new lock and snapshot.
- **Interrupted?** Repeat `klab data snapshot` with `--resume`, the same lock
  and the same output. Lab verifies what was already written and continues.
  Publication is atomic, so a partial snapshot never looks complete.

Point a run at the snapshot with `dataset.source: snapshot`, giving its
`train_path`, `validation_path`, `source_manifest_path`, revision and license.
Lab verifies those against the snapshot before fitting a tokenizer or preparing.

For files that need explicit control, a source declaration with
`kind: forge_files` selects verified members of a [corpus release](corpus-preparation.md).

## Convert chat, instruction and multi-field rows

Public chat data with a `messages` column, instruction/response pairs and rows
whose text spans several columns (a commit's old and new file and its message)
become `local_chat` or `local_text` files with one declaration:

```sh
klab data convert convert.yaml --output converted --json
klab data verify-conversion converted --json
```

`convert` writes `train.jsonl`, `validation.jsonl`, `excluded.jsonl` and
`receipt.json`. Point a run at the two split files with `dataset.source:
local_chat` (chat and instruction mappings) or `local_text` (text mappings) and
the declaration's license; `klab data prepare` reads them as they are.

A chat dataset, using its own splits:

```yaml
source:
  kind: huggingface
  repo_id: OWNER/chat-dataset
  revision: 0123456789abcdef0123456789abcdef01234567   # exact commit
  config: default
license: Apache-2.0
attribution: OWNER/chat-dataset contributors
splits: {mode: source, train: train, validation: test}
mapping:
  kind: chat
  messages_field: messages
  role_field: role            # default
  content_field: content      # default
  role_map: {system: system, user: user, assistant: assistant}   # default
  loss_mode: assistant_only   # or all_tokens
limits: {max_rows: 200000, max_record_bytes: 65536}
```

ShareGPT-style rows use `messages_field: conversations`, `role_field: from`,
`content_field: value` and `role_map: {human: user, gpt: assistant}`.
OpenAI / Hermes / SmolTalk2 / MCP multi-turn tool datasets additionally accept
`tools_field`, `reasoning_field`, `tool_calls_field`, `tool_call_id_field`,
`tool_name_field`, `role_map` entries mapping `tool` / `observation` / `ipython`
to `tool`, `strip_pre_tool_filler: true` (which removes chatty prose from
assistant turns that emit tool calls), and `auto_effort_labels: true` (optionally
with `effort_tokenizer_path`) to tag each assistant turn with its matching
`<|effort_*|>` budget tier (`none`, `low`, `med`, `high`) based on thinking
token length. Invisible Unicode tag characters
(`U+E0000..U+E007F`) are stripped from untrusted `user` and `tool` payloads and
verified by `klab data verify-conversion`. Optional `filters` predicates
(`field`, `op: eq|ne|ge|gt|le|lt|in`, `value`) exclude non-matching rows before
mapping (for example `{field: average_test_score, op: eq, value: 1.0}`) and
record them under `filtered` in `excluded.jsonl`. For student-aligned distillation
traces, see [Reverse Speculative Decoding](post-training.md#reverse-speculative-decoding-klab-data-distill-rsd).

Instruction/response pairs, split by a digest of a key column:

```yaml
source:
  kind: huggingface
  repo_id: OWNER/instructions
  revision: 0123456789abcdef0123456789abcdef01234567
license: CC-BY-4.0
attribution: OWNER/instructions
splits: {mode: hash, split: train, key: [instruction, input], validation_fraction: 0.02}
mapping:
  kind: instruction
  system: "You are a careful assistant."   # optional
  prompt: "{instruction}\n\n{input}"
  response: "{output}"
  loss_mode: assistant_only
limits: {max_rows: 100000, max_record_bytes: 32768}
```

Commits rendered as a message and a diff, from local files:

```yaml
source:
  kind: local
  files: {train: commits/train.parquet}   # .parquet or .jsonl, beside this file
license: MIT
attribution: commit authors of the listed repositories
splits: {mode: hash, split: train, key: [commit], validation_fraction: 0.05}
mapping:
  kind: text
  template: "{message}\n\n{unified_diff(old_contents, new_contents, old_file, new_file)}"
limits: {max_rows: 50000, max_record_bytes: 131072}
```

- **Source.** `huggingface` needs an exact commit revision and reads the
  pinned file inventory the same way [`klab data lock`](#pin-a-dataset) does,
  running no repository code. `local` names one JSONL or Parquet file per source
  split; the receipt records their digests and locations.
- **Splits.** `mode: source` maps two source splits to train and validation.
  `mode: hash` splits one source split by a digest of the `key` columns, so the
  same rows always land in the same split.
- **Templates** are text with `{column}` placeholders, `{unified_diff(old,
  new)}` or `{unified_diff(old, new, old_path, new_path)}` (a unified diff with
  three lines of context and `a/`, `b/` path labels), and `{{` or `}}` for a
  literal brace. Nothing else is evaluated. Instruction prompts, responses and
  systems are stripped of surrounding whitespace; a blank system is left out.
- **Reading** stops after `limits.max_rows` rows of each source split; the
  receipt says whether the split was read to its end.
- **Exclusions.** A row is excluded, never repaired, and counted by reason:
  `missing_field`, `null_field`, `malformed` (wrong type or an invalid
  conversation), `unmapped_role`, `empty`, `empty_diff` (old and new are the
  same), `oversized` (an output line above `max_record_bytes`) and `duplicate`
  (the same record earlier in the same split). `excluded.jsonl` lists each one
  with its source split and row number.
- **Both splits.** Records are compared by roles and whitespace-collapsed text.
  A record that would appear in both train and validation stops the conversion
  and nothing is published. With `mode: hash`, key on the content columns to
  keep repeats in one split.

The receipt names the declaration and its digest, the mapping digest, the
source (repository, revision and file inventory with blob and LFS digests, or
local file digests), per-split rows read and exclusions by reason, each output
file's rows, bytes and SHA-256, the duplicate and overlap policy, and Lab's
source digest. `verify-conversion` checks the receipt digest, the directory's
files and their digests, then reads the pinned revision or local files again and
requires the same outputs, counts and exclusions. It refuses on any difference.

## Prepare

```sh
klab tokenizer train tokenizer.yaml
klab tokenizer verify run.yaml --json
PREPARED=$(klab data prepare run.yaml)
klab data coverage --prepared-root "$PREPARED" --config run.yaml --json
klab data budget --prepared-root "$PREPARED" --config run.yaml \
  --passes 1 --no-require-full --output one-pass.yaml --json
```

- **`tokenizer train`** fits on training text only.
- **`tokenizer verify`** checks a run's tokenizer against its manifest and
  origin, and that `<pad>`, `<unk>`, `<bos>` and `<eos>` are IDs 0 to 3. It
  never changes the tokenizer, the run or the release. With `--scratch-dir` it
  keeps range receipts and a progress journal there for reuse (see
  [fitting a tokenizer on a byte sample](corpus-preparation.md#fitting-a-tokenizer-on-a-byte-sample));
  without it, a release verification's progress journal goes to the system
  temporary directory.
- **`data prepare`** packs documents end to end with EOS, writes token arrays
  (plus loss masks for assistant-only chat and byte addresses for byte memory)
  and prints the prepared directory. It refuses budgets that would cut a
  selected document instead of truncating silently.
- **`data coverage`** reports what was used: documents kept and excluded,
  truncation, packed tokens, complete blocks and supervised targets.
- **`data budget`** writes a new config whose step and token limits make the
  given number of passes over the prepared blocks. `--require-full` (the
  default) refuses when the source was not fully covered. Review the schedule
  it implies before training.

Coverage and budgeting share the selected work area's verification receipts
with preparation. They can reuse exact local source, prepared-file, export,
and mixture proofs. A report also records completed supervision-mask or
matched-group counts for the verified manifest and loader settings. Budgeting
can reuse those counts after checking the same input bindings. Use
`--cold-verify` on either command for independent byte checks and counts.

On an NVMe fixture with 1.08 GB of prepared arrays and 0.56 GB of local
sources, preparation receipts were present before the first report. Each CLI
call ran in a separate process. The byte counts cover read syscalls. Memory
mapping the supervision masks is reflected in elapsed time and peak RSS.

| Command | Wall time | Read syscall bytes | Peak process RSS |
| --- | ---: | ---: | ---: |
| Prior coverage | 1.07 s | 1.65 GB | 577 MiB |
| First coverage with preparation receipts | 0.78 s | 13.56 MB | 580 MiB |
| Prior budget after coverage | 1.09 s | 1.65 GB | 576 MiB |
| Budget with verified receipts and completed counts | 0.32 s | 13.54 MB | 379 MiB |
| Explicitly cold coverage | 1.08 s | 1.66 GB | 576 MiB |

Coverage report digests and budget config bytes matched. Existing prepared
data and stage bundles can be used with these commands.

With `training.matched_stories`, coverage reports EOS-delimited groups for the
training split and for whole-document validation. Each group makes one update
in training, including the final group in a pass. Every stored token is a
target, with a virtual EOS supplying the initial context. The budget uses
these counts for whole passes and keeps the declared optimizer settings. See
[document batching](document-batching.md) for layouts and memory bounds.

For a Corpus token mixture, coverage checks the configuration against the
verified mixture and the prepared cache's receipt. Use `--no-require-full`
to derive whole passes over that selected mixture. The full-source
certification applies to an exhausted dataset snapshot.

For large corpora, the [token store](token-store.md) encodes each document once
and builds prepared arrays by copying.

### Offline Rho-1 selective token weighting (`klab data score-rho1`)

To focus training compute on high-signal learnable tokens (Lin et al., *Rho-1:
Not All Tokens Are What You Need*), score a verified prepared token cache once
offline through a small trained `klab` reference checkpoint:

```sh
klab data score-rho1 --prepared-root "$PREPARED" \
  --ref-checkpoint "$REF_RUN_DIR" \
  --keep-fraction 0.70 --min-weight 0.15
```

- Streams the prepared training stream (contiguous `train.npy` or reference-only
  `train_reference`) in BF16/FP32 through the verified reference model and writes
  per-token reference cross-entropy losses to `loss_weights.fp16.npy` (or
  `loss_weights.u8.npy` with `--dtype uint8`, halving disk footprint for large
  corpora).
- Records `rho1_loss_weights` (filename, dtype, SHA-256, `keep_fraction`,
  `min_weight`, and reference checkpoint digest) inside `manifest.json` and
  re-signs `manifest_sha256`, so `load_prepared_data` authenticates the weights
  alongside the token arrays.
- During main training, set `training.token_loss_weighting: rho1` (and optionally
  override `training.rho1_keep_fraction` and `training.rho1_min_weight`). Each
  microbatch ranks valid targets by excess loss $L_{\text{base}}(t) - L_{\text{ref}}(t)$,
  assigns raw weight `1.0` to the top `keep_fraction` (default `0.70`) and
  `min_weight` (default `0.15`) to the remainder, and normalizes weights to sum
  to the update's valid target count so gradient scale stays invariant across
  microbatches, chunked output heads, and multi-GPU ranks. Held-out validation
  always stays unweighted.

### What makes prepared data reusable

A prepared directory is identified by the dataset declaration and the digests of
its inputs, the complete tokenizer, the packing settings and the version of
Lab's preparation code. Model shape, optimizer, batch sizes, worker counts and
file locations are not part of it, so models of different sizes share prepared
data. Changing an input, the tokenizer or Lab's preparation code produces a
new directory. The preparation fingerprint includes the dataset and
tokenizer schemas and their renderer. Architecture and optimizer schema edits
can reuse the same directory when the resolved packing settings agree.
Coverage and loader benchmarks also use the existing cache identity.

To copy prepared data to another disk, copy the whole directory, manifest
included, and point the config's `cache_dir` at the new location. Lab verifies
the copy's contents on load.

### Bounded windows and appended data

From Python, `prepare_data` can reuse an already prepared `local_text` cache
instead of encoding again:

- `prefix_from=PreparedPrefix(root, manifest_sha256)` takes a whole-document
  prefix of the parent, for a smaller run. Set both `train_max_documents` and
  `train_max_tokens` to the boundary.
- `append_from=PreparedAppend(root, manifest_sha256)` encodes only documents
  appended to the end of the parent's training file. The new file must contain
  the old one byte for byte.

Both verify the parent and require it to come from the same preparation code.
To continue a trained run on appended data, see
[appending data](document-batching.md#append-data-to-a-run).

### Several runs, one tokenizer

To compare runs on different snapshots with the same tokenizer, give each run's
`tokenizer` an `origin` that names the tokenizer's digests and the snapshot it
was fitted on:

```yaml
tokenizer:
  path: ../shared-tokenizer/tokenizer.json
  origin:
    sha256: <tokenizer.json digest>
    manifest_sha256: <tokenizer_manifest.json digest>
    dataset:
      # The complete dataset section the tokenizer was fitted with.
      source: snapshot
      revision: <revision>
      license: <license>
      source_manifest_path: ../origin-snapshot/manifest.json
      train_path: ../origin-snapshot/train.jsonl
      validation_path: ../origin-snapshot/validation.jsonl
      cache_dir: ../origin-cache
      train_max_documents: 500000
      validation_max_documents: 10000
      train_max_tokens: 1000000000
      validation_max_tokens: 10000000
```

`klab tokenizer verify ORIGINAL_RUN.yaml --json` prints the two digests. The
origin snapshot must stay available. Sharing a tokenizer does not make the two
datasets' splits disjoint; check that separately.

For a tokenizer fitted on a local text compilation, set the origin dataset's
`source: local_text` and add `train_sha256` beside `manifest_sha256`.
`train_sha256` pins the origin training file. Lab checks that file and
replays the bounded fit selection against the tokenizer manifest before
preparing either run. Keep the original compiled training file and its
receipt available. The consumer can use a different compiled training file.

A tokenizer fitted on a mixture names `mixture_declaration_path` and
`mixture_declaration_sha256` in its `origin` instead of `dataset`. Lab checks the
mixture's release and tokenizer-fitting closure; it does not replay the mixture.
`klab data prepare` runs the same origin check.

## Corpus releases

A [corpus release](corpus-preparation.md) can be exported once per view, base
config and vocabulary and used by many runs. Each run keeps the export's
`dataset` and `tokenizer` sections exactly. `klab corpus verify-export RUN.yaml`
checks a run's release and export without preparing anything.

A release declares `release.normalizer` options (see [normalizer
options](corpus-preparation.md#normalizer-options)). With `structure_cleaning:
true` they record retained line spans, removed spans with reasons and document
structure, and drop metadata-only front matter from language-model views while
keeping it in the release.

Replayable checkpoint-scoped sampling is documented in
[Capability-directed Corpus intervals](capability-sampling.md).

## Hugging Face credentials

Lab uses your Hugging Face login for dataset streams, snapshots, corpus
acquisition and reference models. Create a read token at [Hugging Face token
settings](https://huggingface.co/settings/tokens), and accept a gated
repository's terms with the same account. Then either log in:

```sh
hf auth login
hf auth whoami
```

or set `HF_TOKEN` before starting `klab`, or pass a token file for one command:

```sh
klab --hf-token-file "$HOME/.config/klab/hf-token" corpus acquire corpus.yaml
```

Precedence is `--hf-token-file`, then `HF_TOKEN`, then the saved login. There is
deliberately no option that takes the token itself, since it would show in
process lists and shell history. Tokens never appear in declarations, manifests
or run records, and are sent only to `huggingface.co`. A missing or empty token
file fails rather than falling back to anonymous access. Remote workers and
containers need their own credentials.
