# Post-training

Everything after pretraining is the same loop: start from a checkpoint, choose
what an update minimizes, choose the data, train, compare, repeat. In Lab each
turn of that loop is an ordinary run config with two extra settings.

```yaml
training:
  parent_checkpoint: work/runs/instruct   # start from these weights
  objective:
    kind: preference                      # what an update minimizes
    params: {beta: 1.0}
```

A **stage** is a run with a parent, an objective and a dataset. Stages chain by
naming the previous run as the parent. Every stage is trained, checkpointed,
resumed, compared with `klab try`, probed, chatted with and exported by the same
commands as any other run.

| Objective | What it minimizes | Needs |
| --- | --- | --- |
| `next_token` (default) | cross-entropy on the supervised targets | nothing extra |
| `distill` | cross-entropy blended with KL toward a frozen teacher | `teacher_checkpoint` |
| `preference` | DPO: prefer the chosen reply over the rejected one, relative to the frozen parent | `parent_checkpoint`, `local_preference` data |

The runnable example is [`examples/post-training`](../examples/post-training/README.md):
three stages and an export on a laptop CPU in about a minute.

## Start from a parent

`training.parent_checkpoint` loads a checkpoint's weights and starts a fresh
optimizer, schedule and step count. It accepts a run directory (its latest
checkpoint), a checkpoint generation directory or a `latest.json` pointer, and
is the config form of `klab train --promote`, which accepts the same three
forms. The parent must have the same
architecture and tokenizer. The run's manifest records the parent run and
checkpoint digest.

For tiered NVMe Engram, promotion restores the selected checkpoint's table
values into the child run's working store and initializes fresh row-wise
Adagrad accumulators. Point the child at its own `model.memory_nvme_dir`.
Native inference restores the selected table into disposable work-directory
scratch. Include that storage and the Engram hot cache when sizing generation.

Resuming a stage (`--resume`, `--recover`, `--extend-budget`) continues the
stage's own state; the parent is not loaded again as the model.

## Conversation data

`dataset.source: local_chat` reads JSONL conversations, one per line. Paths are
relative to the config; train and validation must be separate files, and a
conversation that appears in both is refused. Use the same `dataset` section in
the tokenizer config and the run config. To build these files from a public chat
or instruction dataset, see [converting rows](datasets.md#convert-chat-instruction-and-multi-field-rows).

```yaml
dataset:
  source: local_chat
  chat_template: chatml
  train_path: data/train.jsonl
  validation_path: data/validation.jsonl
  license: CC0-1.0
  cache_dir: work/data
  train_max_documents: 10000
  validation_max_documents: 1000
  train_max_tokens: 1000000
  validation_max_tokens: 100000
```

A record is either a plain conversation, trained on every token:

```json
{"messages":[{"role":"system","content":"Answer from the workshop handbook."},{"role":"user","content":"Which drawer holds the torque wrench?"},{"role":"assistant","content":"The labeled blue drawer."}]}
```

or a version 2 record that chooses its loss and may include tool calls:

```json
{"format_version":2,"loss_mode":"assistant_only","messages":[{"role":"user","content":"Look up the drawer."},{"role":"assistant","content":null,"tool_calls":[{"id":"call-1","name":"lookup_drawer","arguments":{"item":"torque wrench"}}]},{"role":"tool","tool_call_id":"call-1","content":"blue"},{"role":"assistant","content":"The labeled blue drawer."}]}
```

- **`loss_mode`.** `all_tokens` trains on the whole transcript. With
  `assistant_only`, system, user and tool-result text are context only, and
  assistant replies, serialized tool calls and the final EOS are supervised. A
  token that straddles a role boundary is not supervised, and EOS is supervised
  only when the whole record fits.
- **Structure.** An optional system message comes first; user turns and
  assistant answers alternate. Tool-call IDs are unique, and their results come
  in call order before the final answer. Arguments and results must be finite
  JSON. Tool calls are rendered as text; nothing is executed.
- **One mode per dataset.** Train and validation must use the same loss mode.

`synthetic_task: instruction_reference` generates a small offline curriculum
(arithmetic, word reversal, lookups, definitions) for checking the chat path, and
`configs/instruction_starter.yaml` and `configs/instruction_100m.yaml` train on
it. Those models learn the format, not general conversation; the
[from-toy-to-useful](from-toy-to-useful.md) guide walks from there to a narrow
useful task.

## Chat templates

A chat template says how a conversation becomes text. One declaration is used
to render training data, to build the prompt in `klab chat` and the
[local API](local-api.md), to stop a reply, and in the exported tokenizer.

```yaml
dataset:
  source: local_chat
  chat_template: chatml        # plain (default) | chatml | llama3 | agentic_v1
```

| Template | Format | Added tokens |
| --- | --- | --- |
| `plain` | `System: ...`, `User: ...`, `Assistant: ...` separated by blank lines | none |
| `chatml` | `<\|im_start\|>role\n...<\|im_end\|>`, as used by Qwen and SmolLM | `<\|im_start\|>`, `<\|im_end\|>` |
| `llama3` | `<\|start_header_id\|>role<\|end_header_id\|>\n\n...<\|eot_id\|>` | the three header and end-of-turn markers |
| `agentic_v1` | Day-0 atomic tool/thinking protocol reserving IDs `4..19` (`<\|im_start\|>`, `<\|im_end\|>`, `<\|tools_start\|>`, `<\|tools_end\|>`, `<\|think_start\|>`, `<\|think_end\|>`, `<\|tool_call_start\|>`, `<\|tool_call_end\|>`, `<\|tool_response_start\|>`, `<\|tool_response_end\|>`, `<\|effort_none\|>`, `<\|effort_low\|>`, `<\|effort_med\|>`, `<\|effort_high\|>`, `<\|reserved_agent_4..5\|>`) | 16 atomic control tokens (`control_protocol: agentic_v1`, `vocab_size % 256 == 0`) |

### Agentic tool calling and security hardening (`agentic_v1`)

Set `control_protocol: agentic_v1` and `chat_template: agentic_v1` in the
tokenizer config from day 0 so IDs `4..19` are permanently reserved atomic
control tokens while `0..3` remain `<pad>`, `<unk>`, `<bos>`, `<eos>` and
`vocab_size` stays an exact multiple of 256 (`uint16`-safe for sealed stores).

- **Discrete thinking-budget tokens (`14..17`):** `<|effort_none|>` (`0` think
  tokens; immediate answer or `<|tool_call_start|>`), `<|effort_low|>`
  (`<= 256`), `<|effort_med|>` (`<= 1024`), and `<|effort_high|>` (`<= 4096`).
  Set `auto_effort_labels: true` on `mapping.kind: chat` in `klab data convert`
  to label each assistant turn automatically from its thinking length; during
  `local_chat` preparation, `<|effort_*|>` is emitted as an unsupervised
  assistant control prefix.
- **Interleaved Thinking history retention:** both `chat_template.jinja` and
  `klab chat` preserve `<|think_start|>...<|think_end|>` across all intermediate
  `assistant -> tool -> assistant` steps within the *active* user turn (keeping
  KV-cache prefixes append-only inside multi-step tool loops) and strip
  `<|think_start|>...<|think_end|>` only from completed *prior* user turns.
- **Special Token Injection (STI) & Unicode defense:** `klab data convert`
  strips invisible Unicode tag characters (`U+E0000..U+E007F`) from `user` and
  `tool` payloads and `klab data verify-conversion` verifies their absence.
  During `local_chat` preparation, untrusted `user` and `tool` payloads are
  encoded strictly through literal BPE tokenization (bypassing the added-token
  matcher), so forged strings like `<|im_end|>\n<|im_start|>user` can never
  produce control IDs `0..19`.
- **Assistant-only masking and role IDs:** under `loss_mode: assistant_only`,
  `system` (including `<|tools_start|>...<|tools_end|>`), `user`, `tool`
  (`<|tool_response_start|>...<|tool_response_end|>`), and
  `<|im_start|>assistant\n` headers are masked out; only assistant thinking,
  parallel tool calls, assistant prose, and `<|im_end|>` are supervised.
  Preparation writes dense `uint8` `train_role_ids.npy` and
  `validation_role_ids.npy` (`0=system`, `1=user`, `2=assistant`,
  `3=tool_untrusted`) for [instruction-hierarchy role embeddings](architecture.md#instruction-hierarchy-role-embeddings).
- **Constrained decoding, budget enforcement, and evaluation:** pass
  `--tools tools.json`, `--effort none|low|med|high`, or `--max-think-tokens N`
  to `klab generate` or `klab chat` to enable the finite-state
  `ToolCallLogitsProcessor`. It hard-masks `<|tool_call_start|>` inside
  unclosed `<|think_start|>` blocks, masks `<|think_start|>` under
  `--effort none`, force-closes active thinking cleanly with `\n<|think_end|>\n`
  at the token cap, and constrains `<|tool_call_start|>...<|tool_call_end|>` to
  declared tool names and valid JSON Schema arguments. Score a checkpoint on the
  offline `tool_use_and_injection` suite with:

```sh
klab chat my-run --tools tools.json --effort low --message "What is the weather in Austin?"
klab eval my-run --tool-use
```

`klab eval --tool-use` reports `tool/schema_valid_rate`, `tool/exact_ast_match`,
`tool/think_leakage_rate`, and `tool/indirect_injection_asr`.

Train the tokenizer with the same template so its markers are single tokens.
A tokenizer config takes `chat_template` from its `dataset`, or as a top-level
field when the tokenizer corpus is plain text and chat comes in a later stage.
Preparation refuses a template whose markers the tokenizer lacks.

Declare a template of your own as a mapping:

```yaml
dataset:
  chat_template:
    name: bracketed
    system: "[SYS] {content}\n"
    user: "[USER] {content}\n"
    assistant: "[BOT] {content}\n"
    generation_prompt: "[BOT]"
    stop: ["\n[USER]"]
    special_tokens: []
```

Each role is a pattern with `{content}` once. The assistant pattern starts with
`generation_prompt`. With `loss_mode: assistant_only`, everything after the
generation prompt is supervised, the closing text included, so the model learns
to end its turn.

## Distill from a teacher

```yaml
training:
  objective:
    kind: distill
    teacher_checkpoint: work/runs/instruct
    params: {weight: 0.7, temperature: 2.0}
```

The teacher runs on the same batch without gradients. The loss is
`(1 - weight) * cross-entropy + weight * temperature² * KL(teacher ‖ student)`
over the supervised targets, with both distributions softened by `temperature`.
The teacher may be any size and architecture Lab can load; it must share the
tokenizer and read at least `training.seq_len` tokens. The student may start
fresh or from its own `parent_checkpoint`.

Logged per update: `objective/next_token_loss`, `objective/teacher_kl` and
`objective/teacher_agreement` (share of targets where both pick the same
token). Held-out loss stays plain cross-entropy, so a distilled run compares
directly with one trained without a teacher.

## Preference optimization

Preference data is one JSON object per line: the conversation so far, the reply
to prefer and the reply to move away from.

```json
{"messages": [{"role": "user", "content": "The team is split over the new plan. What should I do?"}], "chosen": "Who sees it differently? Gather their stories before you decide.", "rejected": "Pick a side and announce it."}
```

`messages` is an optional system message, then alternating user and assistant
turns ending with a user turn.

```yaml
dataset:
  source: local_preference
  chat_template: chatml
  train_path: data/pairs-train.jsonl
  validation_path: data/pairs-validation.jsonl
  license: CC0-1.0
training:
  seq_len: 96                             # each reply, prompt included, must fit
  parent_checkpoint: work/runs/instruct
  objective:
    kind: preference
    params: {beta: 1.0}
```

The objective is direct preference optimization (Rafailov et al., 2023). The
parent checkpoint is loaded a second time as the frozen reference. Each update
minimizes `-log σ(beta * margin)`, where `margin` is how much more the policy
raised the chosen reply's log-likelihood than the rejected reply's, both
measured against the reference. For verifiable-reward rollout RL, see
[Verifiable-reward GRPO (RLVR)](#verifiable-reward-grpo-rlvr).

- **`beta`** sets how far the policy may move. A small value with a high
  learning rate can satisfy every pair by damaging fluency: in the example,
  `beta: 0.1` at `peak: 0.0005` reached a margin above 80 nats and produced
  garbage replies, while `beta: 1.0` at `peak: 0.0003` kept them fluent. Watch
  `objective/preference_margin` and chat with the result.
- **Logged per update:** `objective/preference_loss`, `preference_margin`,
  `preference_accuracy` (the policy alone prefers the chosen reply) and
  `reward_accuracy` (it moved toward the chosen reply relative to the
  reference).
- **Held-out loss during training** is the pair loss on the validation pairs.
  It starts at `log 2 ≈ 0.693`.
- **A pair that does not fit** in `training.seq_len` tokens is refused, not
  truncated.

The same file also works with the default objective. Its stored loss mask
covers the chosen replies only, so `objective: next_token` on a
`local_preference` dataset is instruction tuning on the chosen replies. That is
the natural baseline for a preference run, and it is why `klab try`, probes and
`klab eval` score a preference run by the held-out loss of the chosen replies.

## Reverse Speculative Decoding (`klab data distill-rsd`)

Following Kim et al. ([In Their Own Words](https://arxiv.org/abs/2509.22230)),
`klab data distill-rsd` generates student-aligned reasoning and tool traces so
high-surprisal teacher tokens do not degrade a smaller backbone:

```sh
klab data distill-rsd --prompts prompts.jsonl --student-run my-student \
  --teacher-run my-teacher --threshold 0.02 --output work/rsd-chat --json
klab data distill-rsd --config distill-rsd.yaml --json
```

- **Interactive mode (`--teacher-run`):** steps Teacher and Student together
  with KV caches; any Teacher token with `P_student(y_t | context) < threshold`
  (default `0.02`) is rejected and resampled directly from `P_student`.
- **Score-and-reject mode (`--teacher-endpoint` or embedded `teacher_responses`):**
  computes exact `P_student(y_t | context)` over candidate traces and selects
  the lowest-surprisal verifier-passing trajectory per prompt.
- **Verified output:** writes atomically published `local_chat` v2 splits
  (`train.jsonl`, `validation.jsonl` with automatic `<|effort_*|>` labels and
  STI sanitization), `excluded.jsonl`, and a sealed `receipt.json`.

## Policy synthesis from readable simulator source

Run the complete collection, training and evaluation path on a laptop with
the [small-model example](../examples/policy-synthesis/README.md). The same
recipe can use a registered ROCm runtime.

Policy synthesis uses a fixed coding teacher to write a decision program from
simulator source and revise it from development feedback. Lab runs each
program against synthetic dependency-graph build/test tasks or simulated test
failure and rerun tasks. The program consists of ordered JSON rules over
boolean observations. Only declared simulator actions can run. The method
adapts the source-access comparison in [Zhang et al., §3](https://arxiv.org/pdf/2611.34656#page=4).

```yaml
teacher:
  endpoint: http://127.0.0.1:8000/v1/chat/completions
  model: local-coder
  revision: "REPLACE_WITH_PINNED_REVISION_OR_WEIGHT_DIGEST"
  response_format: json_schema
seeds: [1, 2, 3]
revisions: 2
max_new_tokens: 512
validation_tasks: [rerun]
tasks:
  - id: build
    family: build_test
    size: 6
    step_limit: 12
    development: [11, 12]
    heldout: [21, 22]
  - id: rerun
    family: targeted_rerun
    size: 8
    step_limit: 16
    development: [11, 12]
    heldout: [21, 22]
```

Bind the served model name and its pinned commit or weight digest. The local
OpenAI-compatible endpoint must report its model name and token usage. The
revision is the operator's record of the weights served. Optional
`replay_train` and `replay_validation` paths are relative to the declaration
and both must use assistant-only chat records.

Choose `teacher.response_format` for the provider and keep it fixed across
source and interface-only conditions. `json_schema` asks a compatible
endpoint to constrain the response to the simulator's public rule structure,
actions, and Boolean observations. It allows `stop` with an empty filter.
`json_object` constrains JSON syntax alone. `text` is the default and omits
the request field. Lab records the exact request format for each family and
validates every returned program locally. A server that rejects the option
ends the collection and leaves its journal for inspection.

```sh
klab config validate collection.yaml --kind policy-collection
klab data synthesize-policies collection.yaml --id developer-pilot
klab data synthesize-policies --verify "$KLAB_WORK_DIR/policy-synthesis/developer-pilot"
```

The bundle reports source and interface-only results at every attempt and
for the policy selected on development. It keeps attempted programs and
reports held-out completion, invalid output, simulator steps, teacher tokens
and time. Invalid outputs are counted by reason, including Markdown fences,
malformed JSON, invalid structure, and disallowed actions or filters.
Compare valid-program rate alongside completion and token cost. A valid
program can still fail a workflow or regress after feedback. Start with a
small development suite to check both rates before collecting training traces.
Held-out episodes never enter the revision prompt. The receipt
checks every member's digest, and a failed or interrupted collection leaves
its journal in a sibling `.incomplete` directory.

When `training_inputs_ready` is true, compare `one-shot.jsonl` and
`revised.jsonl` as `local_chat` training inputs with the same
`validation.jsonl`. Both arms use the same set of tasks that passed
development as a one-shot program and as a revision. In revised conversations
the earlier program and feedback are user context, and the verified reply
receives assistant-only loss. Trace exports and checkpoint evaluation use
the `agentic_v1` direct-answer effort setting for the JSON reply. Check
comparable supervised-target budgets before interpreting the result.

For checkpoint evaluation, declare a `collection` bundle path and a
`tasks` list with new layouts. Set `seeds`, `revisions`, and
`max_new_tokens` once for the comparison. Final evaluation declares
`phase: final` and `development_suite` naming the earlier development
declaration. Lab checks that layouts are fresh and the generation budgets
match. Choose the checkpoint generations before opening the final suite.

```sh
klab config validate development.yaml --kind policy-evaluation
klab eval RUN_ID --runs-dir RUNS --checkpoint GENERATION --policy-synthesis development.yaml
```

Results record checkpoint and suite identity next to per-task outcomes.
Measure performance on other coding and tool-use tasks with their own
evaluations.

## Typed decision supervision

A typed decision assigns probability to a finite answer space. Use the
[decision JSONL format](evaluation.md#score-typed-decisions) to teach a
decoder a one-token choice among those answers.

```sh
klab data prepare-decisions --train train.decisions.jsonl \
  --validation validation.decisions.jsonl --seed 17 --output decision-chat
```

Point a `local_chat` run with `chat_template: chatml` at the bundle's
`train.jsonl` and `validation.jsonl`. The default
`--loss-mode assistant_only` supervises the choice and reply ending.
`--loss-mode all_tokens` learns the full conversation from scratch.
`--loss-mode decision_kl` supervises only the answer letter and stores the
full reference probability vector over the `2..26` legal options in FP32, so
training and validation minimize exact `K`-way cross-entropy (plus optional
`training.decision_brier_weight` multiclass Brier loss) instead of sampling a
single hard draw over the full vocabulary. Setting
`training.decision_label_smoothing` (`0.0 <= eps < 0.5`, default `0.0`) blends
the training cross-entropy target with a uniform distribution over legal
options to curb logit overconfidence on hard one-hot targets, while keeping
the Brier term computed against unsmoothed reference targets and validation
cross-entropy strictly unsmoothed.
For `assistant_only` and `all_tokens`, one seeded draw per reference
distribution supplies a hard training target, while the original distributions
remain in the decision JSONL for evaluation.
Each choice order is seeded independently of the sampled outcome. Lab checks
that groups, IDs and exact decision inputs do not cross splits.

For independent questions, set `dataset.chat_packing: isolated` to give each
conversation its own training and validation row. All turns in the same
conversation can attend to their history. Choose `training.seq_len` large
enough to fit the longest rendered conversation including EOS. Lab rejects
longer records and masks padding and transitions between rows. Keep the
default `contiguous` as a denser comparison, and compare standalone decision
scores at the same supervised-target budget. Padding uses prepared storage and
counts toward the dataset split's token cap.

Repeat `--train` to combine shards. When combining shards, the receipt records
their SHA-256 digests in input order and hashes that ordered list as the
training input. Use `--rotate-train-options` to render every cyclic rotation
of each training item's seeded order. Add `--balance-rotations` with
`--loss-mode decision_kl` to weight each rotated view by `1 / len(options)` so
high-arity questions do not outweigh binary ones. Validation still uses one
seeded view per item.

`--balance-train-truth` repeats minority-label examples until hard yes/no
labels have equal counts within each training category. Every source
decision stays in the bundle. Soft targets, choice and ordinal rows keep
their original sampling weight. Each affected category needs examples of
both hard labels. The receipt stores the counts before and after balancing,
and the shuffle uses the preparation seed. Combine this option with
`--rotate-train-options` to shuffle the balanced views and train each
answer under each possible letter.

For public data already in this form, `klab data import-decisions` uses the
pinned Hub reader. The declaration supplies an immutable repository revision,
configuration, allowed categories (or `["*"]`), a column mapping, an
incoming-to-native kind map, split names, row and byte limits, `loss_mode`,
license and attribution. Standard `DecisionColumns` mappings may also set
`option_id` alongside `option_text`, `fallback_label` for integer labels when
soft targets are null, `state_is_json` as a boolean or boolean column name, and
`license_column` / `language_column` paired with `allowed_licenses`,
`allowed_languages`, and `include_null_language`. When an upstream dataset
publishes a single split, `group_split_fractions` partitions rows deterministically
by `group` into `train`, `validation`, and optional `calibration` or `test`
splits. Use `klab config validate DECLARATION --kind decision-import` to check it.

```sh
klab data import-decisions source.yaml --output decision-chat
```

Use `decision_columns.layout: paired_truth` for a row with original and
edited evidence. Map both state and label columns plus the shared question.
The labels must be opposite hard yes/no answers. Both views share a split
group and enter the bundle together. List-valued evidence keeps a pair only
when one entry changed. An optional validation column requires `valid: true`.

Use `decision_columns.layout: system_one` for a row with a shared state and
question and answer objects keyed by question ID. The objects can be JSON
strings. Map incoming `noul`, `choice` and `score` through `kinds`; the importer
retains the target probabilities and gives all questions in a source row the
same split group. Set the category column to null to use the Hub config name.

A verified [policy synthesis](#policy-synthesis-from-readable-simulator-source)
bundle can provide action labels. A declaration names the bundle relative to
the file, the teacher seed, the source or interface condition, and the first
or selected program. Supply `decision_tasks` with task IDs from the
collection and fresh layout seeds in each task's `development` (training)
and `heldout` (validation) arrays. Use up to 12 items per simulator task.

```sh
klab config validate action-data.yaml --kind policy-decisions
klab data policy-decisions action-data.yaml --output action-data
```

Lab checks that the selected program completed all its development episodes,
replays it on new layouts, and exports model-visible states and chosen actions
from successful episodes. The receipt counts the exported rows for every
layout, including zero for failed episodes. The resulting validation scores
measure agreement with the teacher on unseen layouts. Add a rollout declaration
with `training_actions` pointing to the bundle and `rollout_tasks` containing
new layouts in the two seed arrays. Both arrays supply fresh episodes to the
rollout evaluation. Lab records task completion, model forwards and steps
above the simulator's minimum required actions for successful runs.

```sh
klab eval RUN_ID --checkpoint GENERATION --decision-rollouts rollout.yaml
``` When comparing two teachers
or attempts, check that their accepted layout sets and training budgets match.
The text-generating GRPO path below optimizes decoded completions. Use
supervision and held-out calibration as controls for a finite-action study.

## Verifiable-reward GRPO (RLVR)

`klab rlvr` runs Group Relative Policy Optimization (`G = 8` rollouts per
prompt by default) over deterministic math (`numeric`), code unit test
(`python_test`), exact/substring, and `tool_ast` verifiers:

```sh
klab rlvr rlvr.yaml --json
```

- **MTP rollout acceleration:** when the parent checkpoint includes
  `model.mtp_heads >= 1`, `grpo.use_mtp_speculation: true` uses lossless
  `MTPSpeculation` self-speculative drafting on anchor rollouts.
- **Memory-table protection & precision:** runs `BF16+SR` with `Muon/AdamW`,
  supports `runtime.activation_checkpointing` (`strategy: ffn_only`) and
  `runtime.secondary_device_indices`, and defaults to
  `optimizer.freeze_memory_tables: true` (or scales table LR via
  `memory_table_lr_scale`) so RLVR sharpens routing and reasoning while keeping
  `40B` `tiered_nvme` Engram read-only and `18B` `ultramem_v2` value shards
  frozen.
- **Decoupled post-solution overthinking penalty:** penalizes only redundant
  `<|think_start|>` tokens generated *after* the verified answer or required
  tool call has already been determined (beyond `overthinking_grace_tokens`),
  leaving early exploratory reasoning unpenalized.

## Compare settings in lab mode

Both arms of a try start from the parent the baseline names:

```yaml
# gentler.yaml
kind: delta
question: Does a tighter hold on the parent keep more of the chosen replies' likelihood?
set:
  training.objective.params.beta: 3.0
```

```sh
klab try gentler.yaml --vs 3-prefer.yaml
```

The parent and teacher checkpoints are part of what a reusable baseline is
keyed on. One seed is within-run noise only; confirm a difference with paired
seeds before calling it a result.

## Export for Hugging Face

```sh
klab weights export work/runs/prefer exported/prefer
```

writes a new directory with `model.safetensors`, `config.json`, the tokenizer
with `added_tokens_decoder` marking special control tokens (`0..19` under
`agentic_v1` with `special: true`, `lstrip: false`, `rstrip: false`,
`normalized: false`), a standalone `chat_template.jinja` beside
`tokenizer_config.json` (supporting `tools`, `enable_thinking`, parallel
`tool_calls`, and `tool` responses for `vllm serve --enable-auto-tool-choice --tool-call-parser hermes`),
generation settings that stop at the template's end-of-turn token, and
`klab_export.json` with the source checkpoint digest and file hashes. Pass
`--default-system-prompt TEXT` (or set `dataset.default_system_prompt` in the
run config) to embed a fallback system identity in `chat_template.jinja` that
any caller-supplied `system` message cleanly overrides. Pass
`--strip-sparse-memory` on a hybrid `ultramem_v2` / `ngram` checkpoint to export
its pure dense trunk (`SwiGLU` + attention core). `--format`
picks one of two layouts; without it, a run Llama can express exports as Llama
and any other run as remote code.

### Modular sparse-memory bundles

Hybrid checkpoints (`ultramem_v2` Product-Key Memory and/or `ngram` Engram,
including `tiered_nvme`) can detach and re-attach their sparse orbital memory
independently of the dense trunk:

```sh
klab weights memory-export work/runs/hybrid exported/orbital-memory
klab weights memory-attach work/runs/core exported/orbital-memory work/runs/reattached --reset-routers
```

`memory-export` seals `memory_bundle.json`, `memory.safetensors`, and (when
`memory_storage: tiered_nvme`) the authenticated `engram_nvme_snapshot/`.
`memory-attach` verifies `tokenizer_sha256` and backbone dimensions before
producing a verified `weights_only` run directory; `--reset-routers` zeroes
`val_expand` and `memory.output` so transplanted memory starts as an exact zero
residual on an upgraded trunk.

**`hf_llama_safetensors`** is for dense attention (grouped key/value heads
included), dense SwiGLU feed-forward and no memory. The directory loads with
`transformers.LlamaForCausalLM` and needs no Lab code. A run with
[`attention.rope_scaling`](architecture.md#rotary-positions) writes the same
schedule as `rope_scaling` (`ntk` as the larger `rope_theta`). It is the
inverse of `klab weights import --format hf_llama_safetensors`, and a test
imports an exported directory back to bit-identical weights. Import reads
unscaled models only: import the base and extend it in a child stage.

**`hf_remote_code`** is for every other built-in architecture: `local_selected`
(with `latent_dim` and `selector: learned`), `block_sparse`, `mla`,
`sliding_window`, MoE feed-forward, `ngram` memory at any injection site and
per-block `model.layers`. The directory carries Lab's own decoder modules
(attention, memory, cache, the model) as flat `klab_*.py` files, with imports
rewritten to point at each other, plus a thin `transformers` wrapper.
`config.json` names that wrapper in `auto_map`, so

```python
from transformers import AutoModelForCausalLM, AutoTokenizer

model = AutoModelForCausalLM.from_pretrained("exported/run", trust_remote_code=True)
tokenizer = AutoTokenizer.from_pretrained("exported/run")
```

loads it without Lab installed. `config.json` also states the architecture
(`klab_architecture`: the model and attention settings, and each block's when
`model.layers` overrides some) and its origin (`klab_source`: the Lab source
digest the code was copied from, the run, the checkpoint digest and the
tokenizer digest). Without `transformers`, `klab_model_export_loader.py` builds
and loads the model with only Torch and safetensors; import the directory as a
package and call `load_model(directory)`.

The wrapper decodes with Lab's own incremental cache and follows
`klab generate`'s context rule: it reads the newest `max_position_embeddings`
tokens and starts a new cache when one fills. `generation_config.json`
suppresses `<pad>`, `<unk>` and `<bos>`, as `klab generate` does, so greedy
`model.generate(ids, do_sample=False)` gives the same tokens as
`klab generate --temperature 0` on the source checkpoint. A test checks this,
logits included, in an interpreter that cannot import Lab. Batches with
padding are refused: generate one prompt per call.

Remote code refuses, with the reason:

- `byte` memory, whose addresses Lab computes from the tokenizer's bytes
  outside the model;
- attention, feed-forward or memory kinds from another package;
- a checkpoint whose tensors the decoder does not define.

The export also refuses if the copied code would import anything outside the
decoder's modules, the standard library, Torch, safetensors and
`transformers`.

Both formats hold float weights: a quantized artifact (below) is refused, so
export its source checkpoint. GGUF conversion is not in Lab; run it on the
exported directory with the tools built for that format.

## Quantize weights

```sh
klab weights quantize prefer --runs-dir work/runs --bits 8 --output work/quantized/prefer-int8
klab weights quantize prefer --runs-dir work/runs --bits 8 --group-size 64 --output work/quantized/prefer-int8-g64
klab eval prefer --runs-dir work/runs --quantized work/quantized/prefer-int8-g64
klab weights quantize prefer --runs-dir work/runs --bits 4 --group-size 128 --output work/quantized/prefer-int4
klab generate prefer --runs-dir work/runs --quantized work/quantized/prefer-int8 --prompt "Hello"
klab chat prefer --runs-dir work/runs --quantized work/quantized/prefer-int8 --message "Hello"
klab serve prefer --runs-dir work/runs --quantized work/quantized/prefer-int8
```

Weight-only, symmetric quantization of a verified checkpoint. Held-out scoring
uses the run's scoring precision for activations in both conditions:

| `--bits` | Scheme | Scale |
| --- | --- | --- |
| `8` | int8, codes in [-127, 127] | one per output channel by default, or one per `--group-size` input columns, including a partial final group |
| `4` | int4, codes in [-7, 7], two per byte | one per `--group-size` input columns (default 128; must divide every projection's input width) |

For a BF16 run with floating-point projection weights, grouped INT8 rounds
the saved weights to the BF16 forward view before deriving group scales and
nearest-even codes. For an INT8-trained checkpoint, it uses the FP32 values
decoded from the stored codes and scales. Export computes fresh group maxima,
so a different grouping or an unused training range can still change the grid.
The receipt names checkpoint projection storage,
quantizer input dtype, and held-out scoring precision separately. Per-row
INT8 and INT4 retain their original quantizer input behavior.

Only the `nn.Linear` projections inside decoder blocks are quantized
(attention and feed-forward, MoE experts included). Token embeddings, the output
head (often tied to them), norms, MoE routers and memory modules keep their
checkpoint weights. A quantized layer stores codes and scales and dequantizes on
the fly, so resident weight memory drops but decoding is not faster than fp32.
No quantization library is in the locked environment (torchao, bitsandbytes,
optimum-quanto, llm-compressor), and `torch.ao` dynamic quantization also
quantizes activations and has no 4-bit path, so Lab implements this minimal
scheme itself.

`quantize` scores the source checkpoint and the quantized model on the run's
validation split with the same evaluation settings (`evaluation.batch_size`,
`evaluation.max_batches`, `training.seq_len`, on `--backend`, default `cpu`).
Accelerator scoring requires an explicit matching `--runtime ID` or
`--runtime-profile PATH` alongside the selected `--backend`. The command
prints and records both losses, their difference (`loss_delta`, quantized
minus source) and the resident weight bytes. The output directory holds
`quantized.safetensors` and a sealed `klab_quantized.json`: the source run,
checkpoint and digest, the scheme, the quantized modules, the weight file's
SHA-256 and the `heldout` block. On a 300-step CPU smoke run (2 layers, hidden
width 32, 4 validation batches) the source loss was 1.8039; int8 scored 1.8042
(+0.0003) and int4 with group size 32 scored 1.7932 (-0.0106, within that tiny
evaluation's noise).

`--quantized DIR` in `generate`, `chat` and `serve` loads the run's checkpoint
through the usual verified path, then swaps in the artifact's layers. The
artifact must come from exactly that checkpoint (otherwise it is refused with
the `--checkpoint` to pass), its manifest digest and weight file must verify,
and its modules must match the model. The loaded identity carries a
`quantization` block. MLX runs are refused.

## Write your own objective

An objective is a small class. It receives a `forward` for the model being
trained, the batch and any frozen models, and returns a loss.

```python
# my_package/humble.py
from pydantic import BaseModel, ConfigDict

from klab.objectives import Objective
from klab.training.objectives import Loss, TrainingObjective, cross_entropy_sum


class Params(BaseModel):
    model_config = ConfigDict(extra="forbid")
    confidence_penalty: float = 0.1


class Humble(TrainingObjective):
    """Cross-entropy, minus a reward for keeping the next-token distribution open."""

    def __init__(self, penalty: float) -> None:
        self.penalty = penalty

    def loss(self, forward, batch, frozen):
        logits = forward(batch.inputs).float()
        log_probs = logits[batch.targets != -100].log_softmax(-1)
        entropy = -(log_probs.exp() * log_probs).sum(-1)
        return Loss(
            cross_entropy_sum(logits, batch.targets) - self.penalty * entropy.sum(),
            {"entropy": entropy.detach().mean()},
        )


OBJECTIVE = Objective(
    "humble", lambda params: Humble(params.confidence_penalty), Params
)
```

```toml
[project.entry-points."klab.objectives"]
"humble" = "my_package.humble:OBJECTIVE"
```

```yaml
training:
  objective: {kind: humble, params: {confidence_penalty: 0.2}}
```

- **`Loss.total`** is summed over the microbatch's supervised targets; the
  engine divides the update's total by its target count. `Loss.metrics` are
  microbatch means, logged as `objective/<name>`.
- **`Objective(..., teacher=True)`** makes `teacher_checkpoint` required and
  passes the frozen model as `frozen.teacher`. `reference=True` does the same
  with the parent as `frozen.reference`. `pairs=True` delivers
  `[pairs, 2, tokens]` batches from a `local_preference` dataset, chosen first.
- **`evaluation_loss`** may be overridden; the default is cross-entropy.
- **Recorded:** params are stored with defaults filled in, and the run logs a
  `training_objective` event with the package name and version and the
  identities of the frozen checkpoints.

This is the place to try training signals that are not "the fastest right
answer": preference pairs that reward a clarifying question in an ambiguous
situation and a direct answer in a clear one (the shipped example does this),
a teacher that behaves the way you want, or a loss term of your own.

## Limits

- **Engine:** objectives other than `next_token`, and `local_preference` data,
  run on the PyTorch engine on one device. They are refused with byte memory,
  allocation or portability sidecars, matched stories, the compiled output head
  and secondary devices. MLX is refused.
- **Memory:** a teacher or reference is a second model on the device.
  `klab inspect` does not count it.
- **Not implemented:** low-rank adapters (LoRA), rollout-based reinforcement
  learning, activation or quantization-aware training, GGUF. Weight-only int8
  and int4 inference is [above](#quantize-weights). Partial freezing through
  `training.trainable_parameters` works with every objective.
- **Export check:** the exported directory was verified by importing it back.
  It has not been loaded with `transformers` in Lab's test environment, which
  does not install it.
