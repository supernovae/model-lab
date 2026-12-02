# Metrics

| Metric | Definition | Interpretation |
|---|---|---|
| `train/loss` | Mean next-token negative log-probability over valid supervised targets, in nats. | Lower only under comparable data/tokenizer/objective/budget conditions; excludes auxiliary routing loss. |
| `validation/loss` | Held-out target-weighted mean negative log-probability. | Compare alongside train loss for overfit signals; assistant-only masks also apply to evaluation. |
| `validation/perplexity` | `exp(validation/loss)`. | Not fairly comparable across tokenizers. |
| `optimizer/learning_rate` | Scheduled optimizer learning-rate value. | AdamW uses an update learning rate; Adafactor uses a relative step-size cap, not a numerically equivalent AdamW rate. |
| `optimizer/grad_norm` | Global L2 gradient norm before clipping. | Spikes can signal instability. |
| `performance/tokens_per_second` | Valid targets divided by synchronized optimizer-update duration, including forward/backward and transfers. | Excludes validation/checkpoint/logging; not end-to-end job throughput. |
| `moe/router_auxiliary_loss` | Valid-target-weighted auxiliary loss summed over layers, including its configured coefficient. | Diagnose optimization contribution; it is separate from language-model loss. |
| `moe/layer_*/router_entropy` | Mean entropy of pre-selection softmax probabilities. | A routing diagnostic, not a balance-loss objective. |
| `moe/layer_*/maximum_expert_fraction` | Largest per-expert assignment share for a forward. | High concentration can indicate collapse; no automatic remediation exists. |
| `moe/layer_*/mean_topk_probability` | Mean total routing probability assigned to selected experts. | Shows how much probability mass survives Top-K selection. |
| `engram/*` | Lookups, distinct buckets, collisions, reuse/utilization, and gate mean. | Addressing and mixing diagnostics; not retrieval accuracy. |
| `ultramem_v2/layer_*/active_row_fraction` | Fraction of unique virtual PKM value slots accessed in the batch (`unique_slots / total_slots`). | Measures slot coverage for that layer; not retrieval accuracy. |
| `ultramem_v2/layer_*/top1_slot_share` | Mean highest softmax weight among the selected `top_k` PKM slots per head. | High values near 1 indicate sharp slot concentration. |
| `ultramem_v2/layer_*/key_entropy` | Mean entropy of the `top_k` softmax slot weights per head. | Tracks routing sharpness alongside `top1_slot_share`. |
| `ultramem_v2/layer_*/gate_rms` | Root-mean-square magnitude of the SiLU memory gate `silu(x @ W_gate)`. | Monitors memory-branch gating scale during training. |
| `attention/layer_*/available_tokens` | Causal key positions available across the forward. | Sequence-length dependent baseline for sparse selection. |
| `attention/layer_*/selected_tokens` | Sparse key positions admitted after block selection. | Compare with available positions for the same run. |
| `attention/layer_*/selection_ratio` | `selected_tokens / available_tokens`. | Lower means more aggressive key filtering; it does not establish quality. |
| `attention/layer_*/estimated_flops` | Attention score-product estimate for selected sparse keys. | Relative implementation estimate, not a device benchmark. |
| `attention/layer_*/dense_teacher_mass` | Dense-attention probability mass over the sparse layer's selected keys; requires full diagnostics. | Higher means the selected set retains more of the frozen forward's dense attention distribution. |
| `attention/layer_*/dense_teacher_topk_recall` | Recall of dense score Top-K keys using the sparse selected-key count; requires full diagnostics. | Retrieval-overlap diagnostic, not output equivalence or language-model quality. |
| `grmc/loss_algo_*`, `grmc/loss_fact_*`, `grmc/delta_algo`, `grmc/delta_fact`, `grmc/ssi` | Opt-in compartmentalization losses and Selective Specificity Index (`delta_fact - delta_algo`) across `full`, `zero_engram`, `zero_all_memory`, and `swapped_engram_shard` modes (`evaluation.grmc.enabled: true`). | Positive `grmc/ssi` indicates associative facts localize in sparse memory while algorithmic variable tracking stays in the dense trunk. SSI early-stop advisories require corpus-attested facts (`evaluation.grmc.factual_probe_in_corpus: true`, either by planting `klab grmc generate-probes --canary-corpus-out PATH` into a training mixture stratum or supplying a corpus-sampled `factual_probe_path`). |
| `grmc/erank_working`, `grmc/erank_working_ratio`, `grmc/erank_memory`, `grmc/erank_memory_ratio` | Singular-value Shannon entropy effective rank (`exp(-sum(p_i log p_i))`) on `working_bus` vs `memory_bus` subspaces, and their ratio to the maximum attainable rank `min(D, sampled_tokens)`. | `grmc/erank_working_ratio < 0.20` warns of silent representation collapse without firing false alarms when `sampled_tokens < D`. |
| `grmc/eta_head`, `grmc/eta_bypass` | Frobenius gradient survival ratio `\|\|W_head^T dL_dlogits\|\|_F / \|\|dL_dlogits\|\|_F` across the vocabulary projection (and optional MTP/bypass head). | Measures error-signal survival across the `V -> D` output bottleneck without retaining computation graphs. |
| `grmc/pkm_top1pct_concentration`, `grmc/pkm_dead_slot_fraction`, `grmc/pkm_abstain_rate`, `grmc/fast_weight_norm_ratio`, `grmc/gsnr_trunk`, `grmc/gsnr_pkm` | Rolling PKM Top-1% slot concentration, 5k-step dead-slot fraction, gate abstain share, `\|\|delta_W(h)\|\|_2 / \|\|W_trunk(h)\|\|_2`, and stratified micro-slice GSNR. | Operator health and gradient SNR across dense trunk vs PKM fast-weight parameters. |

## Runtime, memory, and update measurements

| Metric or family | Interpretation |
|---|---|
| `performance/step_seconds` | Synchronized successful-update duration; includes forward/backward, recomputation and transfers, but excludes staging, validation and checkpointing. |
| `performance/primary_compute_seconds`, `performance/replica_compute_seconds`, `performance/device_wait_seconds`, `performance/gradient_merge_seconds` | Reported only for updates that ran on [several devices](training.md#several-gpus-on-one-host): each side's compute time, how long finished devices waited for the slowest, and the time to merge collected gradients. [Sharded](training.md#shard-the-model-across-the-devices) updates report `performance/rank_compute_seconds` (the slowest device's compute) and `performance/update_seconds` instead. |
| `batch/micro_batch_size`, `batch/accumulation_steps`, `batch/effective_batch_size` | Configured microbatch size and actual microbatches/examples in the committed update. Epoch boundaries and final budgets can shorten a window. |
| `batch/tokens_per_micro_batch`, `batch/effective_tokens_per_update` | Valid supervised prediction targets, not raw prompt length or a nominal batch-size product. |
| `memory/device_allocated_bytes`, `memory/device_reserved_bytes` | Native allocation/reservation where exposed; MLX active allocation is distinct from `memory/device_cache_bytes`. |
| `memory/device_peak_allocated_bytes`, `memory/device_peak_reserved_bytes` | Native per-update high-water counters where available. |
| `memory/device_sampled_peak_bytes`, `memory/driver_allocated_bytes` | Sampled allocation maximum and driver reading. MPS sampled peaks are lower bounds, not allocator high-water guarantees. |
| `memory/process_rss_bytes`, `memory/process_peak_rss_bytes`, `memory/system_available_bytes` | Host resident memory, sampled update maximum, and available system RAM. CPU does not invent GPU measurements. |
| `recompute/block_call_ratio` | Recomputed block calls divided by original calls; one means every block was recomputed. It is not a measured time/memory saving. |
| `offload/bytes_to_cpu`, `offload/bytes_to_device`, `offload/peak_host_bytes` | Actual saved-activation transfers and peak live host offload storage. |
| `offload/transfer_seconds`, `offload/transfer_fraction` | Synchronized transfer cost, included in total update time rather than subtracted from throughput. |

Unavailable readings are omitted with explanatory events, not written as zero. Engine, backend, precision and optimizer names are run metadata, not metrics. See [memory](memory.md).

## Forecasts and progress

| Record | Interpretation |
|---|---|
| `runtime_forecast.planning` | Optimizer-only estimate from the most recent earlier runs with a matching runtime; missing matches produce unavailable fields, not a theoretical time. |
| `runtime_forecast.warmup_calibrated` | Separate estimate from measured disposable pilot updates; it is used only when the pilot and run signatures match. |
| `runtime_forecast.live.optimizer_only_eta` | Raw low/high seconds and status for remaining optimizer work, based on completed supervised targets and robust recent/long windows. It excludes future non-optimizer phases. |
| `runtime_final_observation.phases.*` | Actual seconds, availability, and observation count for preparation, planning, batch assembly (host-side selection and stacking of each update's blocks, while the device waits), optimizer updates, validation, checkpointing, and reporting. Attempts are separate; evaluation and generation are `not_observed` unless measured by their own operation. |
| `runtime_final_observation.end_to_end_seconds` | Observed whole-run wall time. `unclassified_overhead` is the residual after measured phase components, not an independently timed phase. |
| `runtime_progress_snapshots` | One replaceable latest operational snapshot per run, outside the controller replication outbox. `runtime status` reads it and the separate final-observation event without modifying the database. |

All durations and rates are raw numeric JSON values. A completed run has zero
remaining optimizer ETA; unavailable or unobserved telemetry remains `null`
with an availability/status reason. The dashboard presents the same runtime
records as the status command.

## Architecture diagnostics

Architecture diagnostics (`engram/*`, `ultramem_v2/*`, and per-layer mixture-of-experts and
attention values) come from the last nonempty training microbatch before each
validation, not an average over the update. They show how routing and addressing
are used, not whether retrieval works. See
[architecture](architecture.md#parameter-accounting) for how parameters are
counted.

Each worker keeps its own run database; the controller imports its records in
order and without duplicates. A disconnected controller can show a stale view
while the worker continues. See [workers](workers.md).

## The experiment store

Each run root keeps one SQLite database, `experiments.sqlite3`, with one current
schema (`PRAGMA user_version` is 4). Lab creates it when the root is empty and
refuses any other version or a store with missing tables or columns; it never
upgrades or rewrites one in place. To keep records from an older store, leave
the file where it is (it remains an ordinary SQLite database you can query with
`sqlite3`) and point the run root at a new directory, or move the file aside so
Lab creates a fresh one. Run directories, checkpoints and sealed records are
separate files and are not affected.
