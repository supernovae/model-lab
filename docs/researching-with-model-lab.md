# Researching with Model Lab

The useful result of an experiment is a decision you can defend: keep a
change, fix a specific failure, spend more on confirmation, or stop. This
guide takes one idea from a question to that decision. For setup and your
first train, start with [Build a model](build.md). Use this guide once you have
a baseline you can run.

## 1. Write the decision before running the experiment

Write down one change, the behavior it should affect, and one capability it
must not break. Choose the smallest checkpoint, model and token budget at
which the comparison could actually answer the question. A fast run where
neither model can attempt the task doesn't save much time.

For example: *At the same token budget, does replacing a small slice of
ordinary Python text with source-checked lessons help the model correctly use
iterators in new code? Ordinary Python completion shouldn't get worse.*
The primary score is executable success on unseen cases, not loss averaged
over all Python text. Decide what gain would justify another run and what
regression would make you stop or change the intervention.

### Check what is already known

Start from the symptom, not a broad search for a better architecture. The
[Workshop research knowledge base](https://github.com/supernovae/kybern-workshop/blob/804b89c9630b4c7153f588ab2abf5255bdb75d99/docs/research/README.md)
connects recurring symptoms to published results, local experiments, and
cheap checks. This link pins the first edition; [Workshop #182](https://github.com/supernovae/kybern-workshop/pull/182)
tracks adding the index to Workshop's README.

For example, better validation loss and moving Engram rows don't establish
that a model can read the value for a specific cue. If you already have a
checkpoint, rank the correct value against a matched foil using
[`klab eval RUN_ID --ranking ranking.json` with paired cues](evaluation.md#score-declared-answer-choices).
Use the same options across both cues and make a different option correct
for each. This is cheap triage on a saved checkpoint. A miss doesn't tell
you whether the model failed to write or to read the value. Before
retraining, audit exposure and qualify the reader with a known payload and a
swap control. Record the note ID, relevant source, and what would change
your next action. A result from a different model or training stage is a
hypothesis for your run, not its verdict.

## 2. Make the comparison fair and cheap to repeat

- **Data change:** Pin the source revision, rights, tokenizer and split
  design. Keep the shared training stream and validation identical wherever
  possible. Record what was added, replaced or replayed and audit what
  actually survived packing. Split by meaningful family, such as repository
  or program structure, before making paraphrases or generated variants.
  See [Corpus preparation](corpus-preparation.md).
- **Architecture or optimizer change:** Keep the data, training targets,
  seed and evaluation fixed; write down any unavoidable differences. Match
  the budget to the question. Equal tokens answer a different question from
  equal device time; report both if efficiency matters.
- **Continuation:** Start both arms from the same verified parent. For
  a from-scratch comparison, start both arms fresh with paired seeds. Check
  the actual resolved config before relying on either comparison.

Start with a [smoke run](training.md#smoke-runs) on the intended runtime and
data path. A disposable pilot with `klab stage CONFIG --through warmup`
measures real updates, throughput and memory. Check for a readable checkpoint
and a successful resume if you plan to continue the run. Use the pilot to find
setup failures, not to pick a winner.

## 3. Test the behavior at checkpoints

Use a small development panel at comparable token counts. Include a control
that the intervention should leave alone. Examples for the Python question:

| Check | Example | What a pass tells you |
| --- | --- | --- |
| Recall | State what happens after an iterator is exhausted, in two wordings. | A known contract is accessible outside the teaching phrasing. |
| Invariance and reversal | Rename local variables and expect the same result; recreate the iterator and expect a changed result. | The answer tracks the behavior that matters. Score both sides of a pair together. |
| Transfer | Complete a function that combines familiar operations in a reserved program family. | The implementation passes hidden cases beyond the taught template. |
| Control | Run unrelated Python completion tasks at the same checkpoints. | The measured gain didn't come with an observed loss on this control. |

Use [fixed evaluation panels](evaluation.md) and [probes and executable
benchmarks](probes.md) for mechanics. Run cheap panels frequently enough to
see a reversal, and executable checks at named milestones. Compare by
capability and include failure counts, not just a mean. If a capability
appears and then disappears, inspect the same items on either side of that
change and check the intervening data exposure. Reserve an independent final
panel for confirmation; don't use it to choose checkpoints or hypotheses.

**A useful future Corpus feature:** Emit development probes from reviewed
source claims, declared dataset changes and a trusted checker. For Python,
the interpreter can verify a mutation's result. Untyped text can suggest
things to inspect, but doesn't provide a verified answer key. This is a
design direction; the workflow here uses declared panels today.

## 4. Compare, then decide what to run next

For a small supported change, use [Lab mode](lab-mode.md). For larger
campaigns see [Experiments](experiments.md).

```sh
klab try DELTA.yaml --vs BASELINE.yaml
klab report TRY_ID --json
```

For follow-up scoring, take the exact paths from `arms.baseline.checkpoint`
and `arms.candidate.checkpoint` in the JSON report. A bare run ID can resolve
to newer weights. See [Results](results.md). Use [paired sweeps](lab-mode.md#sweeps) to see whether
the result repeats across seeds.

| Result | Next move |
| --- | --- |
| Positive on the intended task and controls steady | Repeat on paired seeds, then confirm the selected candidate on untouched tasks. |
| Recall improves but unseen work doesn't | Keep the narrow result. Test an unfamiliar composition or supply the API contract to diagnose what failed. |
| Intended behavior improves and a control regresses, or a gain reverses | Keep both findings. Inspect failing cases; test the smallest next change that could separate the explanations. |
| No model can perform the task, or comparison is invalid | Record it as inconclusive or not comparable. Fix the test or setup before spending more. |

## 5. Leave a record someone else can use

Share the question, configs and code revision, source and split identities,
actual targets and devices, checkpoint and result IDs, and the table that
led to your decision. Separate observations from interpretations and keep
failed and interrupted runs. State exactly what the result supports and what
remains uncertain. Keep study-specific recipes and results in your project
or [Kybern Workshop](https://github.com/supernovae/kybern-workshop), with the
generic workflow here.

## Turn the evidence into a publication draft

Use [`klab paper model` or `klab paper research`](paper-reports.md) to export
the architecture, methods, scoped ledger observations, and vector figures.
Keep your experimental interpretation and any missing evidence visible.
