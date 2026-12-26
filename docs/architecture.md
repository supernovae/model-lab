# Architecture

Lab builds causal decoders. The dense baseline uses RMSNorm, rotary position
embeddings (RoPE), causal attention, a SwiGLU feed-forward, residual connections
and a tied or untied output head. Each block's attention and feed-forward can be
swapped independently, and a memory table can be added to the model. This page
describes the mechanisms Lab ships; [model components](components.md) covers
choosing them per layer, scaling a named preset to a parameter count and adding
your own.

```mermaid
flowchart LR
  ids[Token IDs] --> emb[Embedding]
  emb --> attention[RMSNorm, attention, residual]
  attention --> ffn{Feed-forward}
  ffn -->|dense| dense[SwiGLU]
  ffn -->|moe| router[Router, top-k SwiGLU experts]
  dense --> residual[Residual]
  router --> residual
  residual --> norm[Final RMSNorm]
  norm --> logits[Vocabulary logits]
```

RMSNorm rescales a vector by its root mean square. RoPE rotates adjacent query
and key pairs by position, so their dot product depends on relative distance. A
causal mask keeps every position from seeing later ones. SwiGLU computes
`down(silu(gate(x)) * up(x))`. With `model.tie_embeddings`, the output head
reuses the input embedding.

### Output head rank

`model.output_head_rank: D` factors the output head through a narrower width:
the final hidden state is projected to `D` (`output_down`), then to the
vocabulary (`output`), so the head is `W = A·B` with `A` vocabulary × `D` and
`B` `D` × hidden. The logits then have rank at most `D` for any input. This is
the softmax bottleneck, made adjustable while the rest of the model stays
fixed, as in studies of how the head limits what a model can learn and how its
gradient reaches the rest of the network. It needs `model.tie_embeddings:
false`, at most `model.hidden_dim`, and the PyTorch engine. Every loss path,
including chunked and compiled output-head losses, works unchanged. A
Hugging Face export multiplies the two factors into the one head matrix Llama
expects, which gives the same logits.

```yaml
model:
  tie_embeddings: false
  output_head_rank: 64
```

## Attention

`attention.kind` selects the attention for every block. All of them keep causal
masking and RoPE, and none allocates a `[max_seq_len, max_seq_len]` buffer, so a
large configured context costs nothing until a sequence that long runs.

| Kind | What it does |
| --- | --- |
| `dense` | Full causal attention. `attention.implementation: sdpa` uses the backend's fused kernel; `flex` uses compiled FlexAttention for grad-enabled accelerator training with lengths divisible by 128 (eager, forward-only FlexAttention on CPU; use an accelerator for backward). Accelerator evaluation, inference, and unaligned lengths use SDPA; KV-cached decoding under `sdpa`/`flex` uses unmasked SDPA for single-token decode (`length == 1`) and causal SDPA for unwindowed prefill (`offset == 0`), falling back to the masked SDPA path for multi-token cached chunks and windowed prefill. `flex` cannot be recomputed inside a block checkpoint (pytorch/pytorch#166926), so full-block recomputation is refused; leave `runtime.memory.activation_checkpointing.enabled: false` or select `strategy: ffn_only` to recompute only the feed-forward sub-block. |
| `sliding_window` | Each position sees the last `window_size` positions. Work and memory grow with `T × window_size`. |
| `block_sparse` | Keys are grouped into blocks; each query scores block summaries and attends to the selected blocks. |
| `local_selected` | Long-context attention: a local window plus earlier blocks selected per head. See [sparse attention](sparse-attention.md). |
| `mla` | Multi-head latent attention: keys and values pass through a smaller latent width (`attention.latent_dim`). |

### Grouped-query attention

For `dense` and `sliding_window`, `model.num_kv_heads` (a divisor of
`num_heads`) shares each key/value head among a group of query heads. Queries and
the output keep full width; keys, values and the generation cache use
`num_kv_heads × head_dim`. Repeated keys and values are never materialized.
`mla`, `block_sparse`, `local_selected` with `latent_dim`, and the MLX engine
require equal head counts; PyTorch `dense` (`reference`, `sdpa`, and `flex`),
`sliding_window`, and non-latent `local_selected` all support grouped-query
attention (`model.num_kv_heads`).

### Block-sparse attention

`block_sparse` scores compressed block keys, then gathers the original keys and
values from the `selected_blocks` chosen per query, keeping the causal mask. On
ROCm it uses native HIP kernels over the selected keys; MLX has equivalent Metal
kernels; other devices use a reference implementation. Training logs how many
keys were available and selected.

### Latent attention

`mla` compresses each hidden state to `latent_dim`, expands keys from the latent
for RoPE scoring and keeps head-partitioned latent values, then projects back to
hidden width. `latent_dim` must divide evenly across heads. With
`implementation: sdpa` it uses the fused kernel. `local_selected` also accepts
`latent_dim`, combining latent keys and values with sparse selection.

### Rotary positions

Every built-in attention kind encodes positions with RoPE. `attention.rope_base`
sets its base (10,000 by default). `attention.rope_scaling` rescales the
frequencies for a context longer than the one the model was trained on:

```yaml
model:
  max_seq_len: 32768
attention:
  rope_scaling:
    type: yarn                  # linear, ntk, yarn or llama3
    original_max_seq_len: 4096  # the context the parent was trained on
```

The factor is always `model.max_seq_len / original_max_seq_len`.

| `type` | Schedule | Extra settings |
| --- | --- | --- |
| `linear` | Position interpolation: every frequency divided by the factor. | |
| `ntk` | Static NTK-aware: the base raised to `base × factor^(d/(d−2))` for head width `d`. | |
| `yarn` | YaRN: low frequencies interpolated and high ones kept, ramped by wavelength, with attention sharpened by `0.1 ln(factor) + 1`. | `beta_fast` (32), `beta_slow` (1) |
| `llama3` | Llama 3.1's piecewise schedule by wavelength. | `low_freq_factor` (1), `high_freq_factor` (4) |

Raising `rope_base` alone is adjusted base frequency (ABF), as in Code Llama and
Qwen2.5. Each schedule follows Hugging Face `transformers`, so a Llama export
writes the same `rope_scaling` and reproduces Lab's logits. Scaling needs the
PyTorch engine, and is refused for attention kinds from another package. See
[context length](training.md#context-length) for when to use it.

### Generation cache

Generation with dense, grouped-query, sliding-window, latent and
`local_selected` attention uses an incremental key/value cache that lives for one
request; with grouped-query attention it stores only the key/value heads.
`generate(..., use_cache=False)` recomputes the full prefix instead, which is
also what attention kinds without a cache do.

## Feed-forward

`model.ffn` selects the feed-forward for every block: `dense` (SwiGLU), `moe`,
or `ultramem_v2` (and `model.layers` can place `ultramem_v2` on chosen blocks
such as `[4, 8, 12, 16, 20, 24]`).

### UltraMemV2 Product-Key Memory

`ultramem_v2` runs a parallel SwiGLU + gated Tucker-core Product-Key Memory
branch: `SwiGLU(x) + silu(x @ W_gate) * W_val_expand(PKM(x))` with pre-RMSNorm
and zero-initialized `val_expand` so fresh init or `--promote` starts on the
identity residual path. Queries split into two RMSNorm'd sub-queries (`key_dim`
width across `num_heads`), score `num_subkeys` sub-keys per half (`num_subkeys²`
virtual slots), add a learnable `[tucker_rank, tucker_rank]` Tucker core over
the top-`m` outer sum, and select static-shape `top_k` slots for `torch.compile`
compatibility. Multiple layers can share one value pool via
`shared_pool_group`.

Value tables are stored in `bf16` and partitioned evenly across devices
(`rows_per_rank = ceil(total_slots / W)` with a zero sentinel at row `0`) for
memory parallelism under `zero1`, `zero2`, and `fsdp`, communicating only
compact `[B, T, value_dim]` activations and updating active rows locally with
sparse row-wise Adagrad (`row_sum_sq` in FP32 + deterministic `bf16` stochastic
rounding, 0 dense gradient or Adam/Muon moment bytes). When gradients
accumulate in host FP16 on CUDA/ROCm or XPU, two bounded pinned staging buffers
let the CPU gather the next chunk while the device processes the current chunk.
Each transfer carries FP16 gradients and int64 row indices; the device widens
gradients to FP32 for Adagrad. Staging requests up to 64 MiB of pinned
memory per active pool per rank; the allocator may round requests up and
cache released blocks. The update falls back to synchronous copies if
pinning is unavailable. Each block logs
`ultramem_v2/layer_N/{active_row_fraction,top1_slot_share,key_entropy,gate_rms}`.

## Multi-token prediction (MTP)

Set `model.mtp_heads: 1` (default `0`, PyTorch engine) to add a single
lightweight dense decoder block trained alongside next-token prediction
(`model.mtp_loss_weight: 0.15` by default). Following DeepSeek-V3 and
Qwen3.8-Next, the MTP head projects `concat(RMSNorm(h_t), RMSNorm(embed(x_{t+1})))`
back to `hidden_dim`, runs one dense decoder block with the model's attention
configuration, and predicts `x_{t+2}` by reusing the tied or untied output head.
When `runtime.output_head_chunk_tokens` is set, the MTP cross-entropy uses the
same chunked output-head path sequentially so peak VRAM stays small, and
training logs `mtp/loss`. During greedy generation, the MTP head can draft
`x_{t+2}` directly for lossless self-speculative decoding; see
[speculative decoding](speculative-decoding.md).

### Mixture of experts

`moe` replaces the SwiGLU with `model.num_experts` independent SwiGLU experts.
The router computes `softmax(W x)`, keeps the `model.experts_per_token` largest
probabilities, renormalizes them and sums the selected experts' outputs:

$$y = \sum_{e \in \operatorname{TopK}(p)} \frac{p_e}{\sum_{j \in \operatorname{TopK}(p)} p_j} E_e(x)$$

- **Shared expert.** `model.shared_expert: true` adds a dense SwiGLU that every
  token uses.
- **Load balancing.** `model.router_aux_loss_coefficient` adds the auxiliary
  term $E\sum_e \bar p_e \bar l_e$, where $\bar p$ is the mean router
  probability and $\bar l$ the selected-token load.
- **Logged per update:** the auxiliary loss, router entropy, maximum expert
  share and mean selected probability.
- **Not implemented:** capacity limits, dropped tokens and expert parallelism.
  Every token reaches its experts on one device.

## Memory tables

`model.memory` adds a learned lookup table (Engram memory). `ngram` hashes the
last few token IDs at each position into the table, `byte` hashes the last few
UTF-8 bytes. At position `t` the address uses inputs up to `t` only, so it never reads the
target. See [Engram memory](engram.md).

## Combining mechanisms

Attention, feed-forward and memory choices are independent: any attention kind
works with `dense` or `moe`, with or without memory, and `model.layers` varies
attention and feed-forward by block. `configs/smoke_combined_cpu.yaml` combines
latent attention, mixture of experts and byte memory in one small model.

The MLX engine supports a subset: FP32 dense feed-forward models with `dense` or
`block_sparse` attention. See [MLX on Apple Silicon](macos-mlx.md).

## Parameter accounting

`klab inspect CONFIG` reports the parameter inventory and a memory estimate
without allocating the model.

- **`total`** counts every parameter tensor once. **`trainable`** is the subset
  that receives updates.
- **`active_per_token`** counts the weights one token uses. For a tied dense
  model that is everything; untied models count one input-embedding row. For
  mixture of experts it counts the router, the selected experts and any shared
  expert. It is a convention, not a FLOPs count.
- **Categories:** `embedding` holds tied output storage, so `output_head` is zero
  when embeddings are tied. `expert` holds all routed experts. A memory table,
  its projection and gate count as memory.

The dense starting shapes in `configs/`, with the vocabulary each config sets:

| Config | Parameters |
| --- | --- |
| `first_model_20m_cpu.yaml` | 17,308,032 |
| `scale_dense_160m_cuda.yaml` | 162,554,880 |
| `scale_dense_1b_cuda.yaml` | 950,621,952 |

## Instruction-hierarchy role embeddings

Set `model.role_embeddings: true` to add a zero-initialized `nn.Embedding(4, model.hidden_dim)`
to token embeddings at Layer 0, distinguishing `0=system`, `1=user`,
`2=assistant`, and `3=tool_untrusted` tokens (`train_role_ids.npy` /
`validation_role_ids.npy` produced by `local_chat` preparation; defaults to role
`0` during plain `local_text` pretraining). Promoting a base checkpoint trained
with `role_embeddings: false` into a child stage with `role_embeddings: true`
via `klab train --promote` initializes `role_embedding.weight` to zeros so
step-0 outputs remain identical. models with `role_embeddings: true` export via `--format hf_remote_code`.

## DarkMatter hybrid mechanisms

Opt-in PyTorch mechanisms for memory compartmentalization and active-FLOP reuse:

- **Subspace-partitioned residual bus (`model.subspace_bus`):** splits `hidden_dim`
  into `d_work` (default 75%) and `d_mem` (default 25%) with Gate-Zero cross-bus
  mixers (scalar `tanh` gates initialized to zero; `mem_to_work` and `work_to_mem`
  weights use standard initialization so gates receive opening gradients) so sparse
  memory writes do not overwrite procedural attention states early in training.
- **Shared-KV looped trunk (`model.trunk_loop`):** executes each decoder block
  `num_loops` times (`R=1` default, `R=3..4` looped); Pass 1 caches full-context
  K/V states while Passes `2..R` attend over Pass-1's shared KV plus a fresh
  `local_window_size` sliding window using pass-specific query/norm parameters.
- **Rank-`r` PKM fast-weight operators (`ffn: ultramem_v2`, `operator_mode: fast_weight`):**
  synthesizes unit-RMS normalized low-rank operator factors `(U, V)` (`value_dim >= 4 * operator_rank`,
  so `operator_code_dim >= 2`) and scalar abstain gate `g_abstain` from retrieved
  PKM rows, contracting strictly as `(B, S, D) -> (B, S, r) -> (B, S, D)` without
  materializing `(B, S, D, D)`.
- **Gradient-routed memory compartmentalization (`training.gradient_routing`):**
  scales dense MLP vs sparse PKM/Engram backward gradients per token from a 1-byte
  `uint8` surprise sidecar built in `<DIR>.routing/` with
  `klab data score-routing --prepared-root DIR` (or `mode: online_ngram`) and
  regularizes `g_abstain -> 0` on structural tokens.
- **Readout bottleneck bypasses (`model.pointer_head`, `model.jepa_head`):**
  Context Pointer-Copy (`CPLM`) interpolates vocabulary probabilities with causal
  copy attention over context tokens tiled in `query_block_size` query blocks, and
  Latent Multi-Step JEPA predicts detached RMS-normalized hidden states `t+1..t+K`
  prior to `output.weight`.

## Explore a mechanism before training

`klab learn` walks through one mechanism at a time, with no run store:

```sh
klab learn list
klab learn describe moe
klab learn scaffold moe --scale smoke --data offline --backend cpu --output "$KLAB_WORK_DIR/learn-moe"
klab learn probe "$KLAB_WORK_DIR/learn-moe/model.yaml" --prompt "Once upon a time"
```

`describe` shows each step's tensor shapes and the source that implements it.
`scaffold` writes a small runnable tokenizer and model config. `probe` runs a
freshly initialized model on CPU and reports the mechanism's shapes and
diagnostics; it says nothing about a trained model.

## References

| Mechanism | Paper |
| --- | --- |
| RMSNorm, RoPE, SwiGLU in a decoder | [LLaMA](https://arxiv.org/abs/2302.13971), [RoFormer](https://arxiv.org/abs/2104.09864), [RMSNorm](https://arxiv.org/abs/1910.07467), [SwiGLU](https://arxiv.org/abs/2002.05202) |
| Routed experts | [Switch Transformers](https://arxiv.org/abs/2101.03961) |
| Latent attention | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) |
| Compressed, selected and local attention | [Native Sparse Attention](https://arxiv.org/abs/2502.11089) |
| N-gram lookup memory | [Engram](https://arxiv.org/abs/2601.07372) |
| Byte-addressed memory | [Tokenizer-Agnostic Engram](https://arxiv.org/abs/2607.29065) |
| Factored optimizer state | [Adafactor](https://arxiv.org/abs/1804.04235) |
| Rank-limited output head | [Breaking the Softmax Bottleneck](https://arxiv.org/abs/1711.03953), [Lost in Backpropagation](https://arxiv.org/abs/2603.10145) |
