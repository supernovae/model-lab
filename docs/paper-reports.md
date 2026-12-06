# Export a model technical report or research draft

Use the same declaration you would pass to `klab inspect`:

```sh
klab paper model configs/smoke_cpu.yaml --output /tmp/model-technical-report
klab paper model MODEL.yaml --exp EXPERIMENT_ID --run RUN_ID --output /tmp/model-with-results
klab paper research --exp EXPERIMENT_ID --metric validation/loss --output /tmp/experiment-report
```

The destination must be new or empty. `--exp` also accepts the experiment
directory; `--ledger-root` overrides the normal ledger root for experiment IDs.
Repeat `--run` to select run IDs and `--metric` to choose numerical ledger
series. The default metrics are validation loss, perplexity and training
throughput. Use `--title` to set a publication title.

## Which parts does Lab fill in?

| Input | Draft output |
| --- | --- |
| YAML only | An architecture diagram, per-block attention/FFN/head and repeat schedule, model/context dimensions, training plan, formula and parameter/compute tables. No training, model weights or evaluation is needed. |
| YAML and paper ledger | The above, plus run identity and lineage, backend/device, recorded terminal outcome and throughput, metric tables and one vector plot per metric/run. |
| Paper ledger only | A model-agnostic research draft with scoped evidence and the same generic plots. Add the question, the experimental protocol and your interpretation as author notes. |

Each bundle includes editable `report.md`, `evidence.json` and SVG assets. The
JSON has a schema version, canonical SHA-256 and exact plotted values, letting
authors generate other layouts without re-scraping prose. Convert the Markdown
to PDF with your preferred publishing tool; this command does not create a
camera-ready paper or send anything.

The exporter uses Lab's native shape-only inventory and Iso-FLOP machinery.
Active parameters, sparse lookup parameters and estimated active FLOPs/token
remain separate even for hybrid architectures. It does not allocate the
declared model, launch training, or infer throughput from FLOPs. Device names
come from the run ledger, not the YAML runtime plan. Only finite observed
points appear in charts; a missing series is listed as a gap rather than zero.

## Evidence and specialized figures

Enable `logging.paper_ledger.enabled: true` to collect records during training.
Model reports reject ledgers from a different architecture; a run with the
same architecture but different config is visibly labeled architecture-only.
Use `paper research` to display evidence across architectures. Parent and child
runs remain separate rather than silently combining their data. The config
and architecture digests are Lab's normal identity semantics. The YAML digest
identifies the exact source file bytes; the ledger manifest seal is checked.
The evidence distinguishes completed, interrupted and failed training. An old
sealed ledger without an outcome is unknown, not completed. A ledger that was
never sealed is shown as unfinalized; a failed or interrupted run can still
report partial steps, tokens and metric observations.
Neither a seal nor a plot independently establishes reproducibility or an
untested capability. Review task protocol, split, run IDs and comparable cost
before using curves as a claim.

The raw YAML, local file locations, corpus material and weights are not copied.
Review author-supplied titles, model/run names and evidence before publication.
Add dataset/license context, validation and checkpoint receipts, external
baselines, uncertainty and negative results where available.

For an ablation with GRMC interventions, keep the existing specialized
exporter alongside the generic report:
`klab grmc plots --exp EXPERIMENT_ID --output /tmp/grmc-figures`.
It creates publication-ready vector PDF/SVG and Markdown/LaTeX tables for
compartmentalization, memory surgery and gradient/rank diagnostics. Do not
synthesize those plots for a run that did not collect those metrics.
