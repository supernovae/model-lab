### Gradient-Routed Memory Compartmentalization (GRMC) & Fast-Weight Telemetry

These opt-in diagnostics measure whether associative facts route into sparse
memory tables (`UltraMemV2` PKM pools and `Engram` n-gram tables) while
multi-hop reasoning stays inside the dense trunk (`working_bus`):

- **Selective Specificity Index (`grmc/ssi`):** `delta_fact - delta_algo`, where
  `delta_fact = loss_fact_no_mem - loss_fact_full` and
  `delta_algo = loss_algo_no_mem - loss_algo_full`. Positive `SSI` indicates
  removing sparse memory hurts factual recall far more than algorithmic variable
  tracking. Early-stop screening on `SSI <= 0` activates when
  `evaluation.grmc.factual_probe_in_corpus: true` (after planting
  `klab grmc generate-probes --canary-corpus-out` canaries or pointing
  `factual_probe_path` at facts drawn from the training corpus).
- **Effective Rank (`grmc/erank_working`, `grmc/erank_memory`):** Singular-value
  Shannon entropy effective rank (`exp(-sum(p_i log p_i))`) measured separately
  on the dense trunk stream (`working_bus`) and sparse memory stream
  (`memory_bus`). Falling below **20% of `min(D, N_tokens)`** signals
  representation collapse.
- **LM Head Gradient Survival (`grmc/eta_head`):**
  `||W_head^T dL_dlogits||_F / ||dL_dlogits||_F`, measuring the fraction of
  token-prediction error norm transmitted across the `V -> D` vocabulary
  bottleneck.
- **PKM & Operator Health (`grmc/pkm_*`, `grmc/fast_weight_norm_ratio`, `grmc/gsnr_*`):**
  Tracks rolling Top-1% slot concentration, 5k-step dead-slot fraction, memory
  abstain rate, `||delta_W(h)||_2 / ||W_trunk(h)||_2`, and stratified micro-slice
  Gradient Signal-to-Noise Ratio for trunk vs PKM parameters.
