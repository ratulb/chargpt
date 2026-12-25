# CharGPT: architecture and forward flow

A small character-level GPT written in Mojo, running on CPU, on top of the [Tenmo](https://github.com/ratulb/tenmo) tensor library. It is a decoder-only Transformer with pre-norm blocks and learned position embeddings. The code is in [`chargpt.mojo`](https://github.com/ratulb/chargpt/blob/main/chargpt.mojo).

This page starts with the training run, then goes top-down: the whole model, one block, attention, the MLP. Then it maps the model to the original Transformer decoder, walks through generation (uncached and cached), and ends with shapes and parameter counts at the default settings.

## Notation

| Symbol | Meaning | Default |
| --- | --- | --- |
| **B** | Batch size: windows of text per step. Generation uses 1 | 32 |
| **T** | Sequence length in this call, at most `seq_length` | up to 96 |
| **C** | `n_embd`: width of every vector inside the model | 240 |
| **V** | `vocab_size`: one id per byte value | 256 |
| **h** | `n_head`: attention heads | 6 |
| **d** | `head_dim` = C / h | 40 |
| **N** | `n_layer`: number of blocks | 6 |
| **drop** | `drop_ratio`: dropout probability | 0.1 |

The defaults live in `CmdLineArgs` in [`shared.mojo`](https://github.com/ratulb/chargpt/blob/main/shared.mojo). Override them on the command line, for example `mojo chargpt.mojo n_embd=192`.

## The training run at a glance

`main()` runs six stages. The model described in the rest of this page is stage 3. Stage 5 repeats one cycle: draw a random batch, run the forward pass, compute the loss, clear old gradients, backpropagate, and update the weights with AdamW. Every so often it also estimates the loss and prints a sample.

```
┌───────────────────────────────────────────────────────────────────────────┐
│                                  main()                                   │
│                                                                           │
│ [1/6] Load corpus ──► TinyShakespeare.text()                              │
│ [2/6] Train tokenizer ──► BPETokenizer[CharPretokenizer]                  │
│         (300 requested, 256 ids: the byte values)                         │
│ [3/6] Build dataset, model, optimizer ──► Dataset, CharGPT, AdamW         │
│ [4/6] Baseline loss + sample ──► Loss.estimate, generate_text             │
│ [5/6] Training loop ──► random_batch → model → loss → backward → step     │
│ [6/6] Final sample ──► generate_text                                      │
└───────────────────────────────────────────────────────────────────────────┘
```

The tokenizer is mbpe's `BPETokenizer` with a one-character-per-piece pretokenizer. Requesting 300 tokens still gives a vocabulary of 256, because the base vocabulary is the 256 byte values.

## 1. The whole model (forward flow, uncached)

Token ids and position ids are looked up separately, added, run through N blocks, normalized once more, and projected to one score per vocabulary entry.

```
                    ┌─────────────────────────────┐
                    │        input: indices       │
                    │        (B, T) token ids     │
                    └──────────────┬──────────────┘
                                   │
              ┌────────────────────┴────────────────────┐
              │                                         │
              ▼                                         ▼
┌───────────────────────────┐             ┌───────────────────────────┐
│ token_embedding_table     │             │ position_embedding_table  │
│ Embedding(vocab_size, C)  │             │ Embedding(seq_length, C)  │
│                           │             │                           │
│ (B,T) → (B,T,C)           │             │ arange(T) → (T,C)         │
└──────────────┬────────────┘             └──────────────┬────────────┘
               │                                         │
               └────────────────────┬────────────────────┘
                                    │  broadcast add
                                    ▼
                         ┌─────────────────────┐
                         │   x = tok + pos     │
                         │        (B,T,C)      │
                         └──────────┬──────────┘
                                    │
                                    ▼
              ┌─────────────────────────────────────────────┐
              │            blocks[0 .. n_layer-1]           │
              │                 (Block × N)                 │
              │                                             │
              │   expanded ↓ (see Block detail below)       │
              └─────────────────────┬───────────────────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │      final_norm     │
                         │     LayerNorm(C)    │
                         │        (B,T,C)      │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │       lm_head       │
                         │  Linear(C → V)      │
                         │       (B,T,V)       │
                         └──────────┬──────────┘
                                    │
                                    ▼
                         ┌─────────────────────┐
                         │       logits        │
                         │       (B,T,V)       │
                         └─────────────────────┘
```

## 2. One block (pre-norm residual)

Each sub-layer works on a normalized copy of `x` and adds its result back onto `x`. The `+` lines are a straight path from input to output, so each block makes a small correction to the running vector instead of rebuilding it. Gradients use the same path on the way back.

```
                         input x  (B,T,C)
                            │
              ┌─────────────┴─────────────┐
              │                           │
              ▼                           │
     ┌─────────────────┐                  │
     │       ln1       │                  │
     │   LayerNorm(C)  │                  │
     │     (B,T,C)     │                  │
     └────────┬────────┘                  │
              │                           │
              ▼                           │
     ┌─────────────────┐                  │
     │      attn       │                  │
     │  MultiHeadAttn  │                  │
     │     (B,T,C)     │                  │
     └────────┬────────┘                  │
              │                           │
              ▼                           │
     ┌─────────────────┐                  │
     │       ( + ) ◄───┼──── residual ────┘
     │   x + attn(ln1) │
     │     (B,T,C)     │
     └────────┬────────┘
              │  residual 1
              │
              ├─────────────┐
              │             │
              ▼             │
     ┌─────────────────┐    │
     │       ln2       │    │
     │   LayerNorm(C)  │    │
     │     (B,T,C)     │    │
     └────────┬────────┘    │
              │             │
              ▼             │
     ┌─────────────────┐    │
     │       mlp       │    │
     │   MLP(C→4C→C)   │    │
     │     (B,T,C)     │    │
     └────────┬────────┘    │
              │             │
              ▼             │
     ┌─────────────────┐    │
     │       ( + ) ◄───┼────┘
     │  residual + mlp │
     │     (B,T,C)     │
     └────────┬────────┘
              │  residual 2
              ▼
          output x  (B,T,C)
```

## 3. MultiHeadAttention (uncached)

Q, K and V come from one fused projection. The causal mask is applied before softmax, so future positions get exactly zero weight and each row still sums to 1. `k` is permuted straight into its transposed layout, so `q @ k` needs no separate transpose.

```
                          x  (B,T,C)
                              │
                              ▼
                    ┌───────────────────┐
                    │      c_attn       │
                    │ Linear(C → 3C)    │
                    │    (B,T,3C)       │
                    └────────┬──────────┘
                             │
             ┌───────────────┼───────────────┐
             │               │               │
             ▼               ▼               ▼
        ┌────────┐      ┌────────┐      ┌────────┐
        │   q    │      │   k    │      │   v    │
        │ slice  │      │ slice  │      │ slice  │
        │ (B,T,C)│      │ (B,T,C)│      │ (B,T,C)│
        └───┬────┘      └───┬────┘      └───┬────┘
            │               │               │
            ▼               ▼               ▼
   reshape/permute  reshape/permute  reshape/permute
   → (B,h,T,d)      → (B,h,d,T)      → (B,h,T,d)
            │               │               │
            └───────┬───────┘               │
                    │                       │
                    ▼                       │
        ┌─────────────────────────┐         │
        │        matmul           │         │
        │   q @ k   (B,h,T,T)     │         │
        └────────────┬────────────┘         │
                     │                      │
                     ▼                      │
        ┌─────────────────────────┐         │
        │      * inv_scale        │         │
        │   1/sqrt(head_dim)      │         │
        └────────────┬────────────┘         │
                     │                      │
                     ▼                      │
        ┌─────────────────────────┐         │
        │   masked_fill           │         │
        │   tril[:T,:T] == 0      │         │
        │       → -inf            │         │
        │   (causal mask)         │         │
        └────────────┬────────────┘         │
                     │                      │
                     ▼                      │
        ┌─────────────────────────┐         │
        │        softmax          │         │
        │      axes=[-1]          │         │
        │       (B,h,T,T)         │         │
        └────────────┬────────────┘         │
                     │                      │
                     ▼                      │
        ┌─────────────────────────┐         │
        │        dropout          │         │
        │      Dropout(drop)      │         │
        └────────────┬────────────┘         │
                     │                      │
                     ▼                      │
        ┌─────────────────────────┐         │
        │        matmul           │◄────────┘
        │   attn @ v              │
        │     (B,h,T,d)           │
        └────────────┬────────────┘
                     │
                     ▼
        ┌─────────────────────────┐
        │  permute([0,2,1,3])     │
        │  reshape → (B,T,C)      │
        └────────────┬────────────┘
                     │
                     ▼
        ┌─────────────────────────┐
        │        c_proj           │
        │   Linear(C → C)         │
        │       (B,T,C)           │
        └────────────┬────────────┘
                     │
                     ▼
                 output  (B,T,C)
```

## 4. MLP

Attention moves information between positions. The MLP then works on each position separately: widen to 4C, apply GeLU, narrow back to C. Without the nonlinearity, the two linear layers would collapse into one.

```
                    input x  (B,T,C)
                         │
                         ▼
               ┌───────────────────┐
               │      c_fc         │
               │  Linear(C → 4C)   │
               │     (B,T,4C)      │
               └────────┬──────────┘
                        │
                        ▼
               ┌───────────────────┐
               │       GeLU        │
               │     (B,T,4C)      │
               └────────┬──────────┘
                        │
                        ▼
               ┌───────────────────┐
               │      c_proj       │
               │  Linear(4C → C)   │
               │     (B,T,C)       │
               └────────┬──────────┘
                        │
                        ▼
               ┌───────────────────┐
               │     dropout       │
               │   Dropout(drop)   │
               └────────┬──────────┘
                        │
                        ▼
                    output  (B,T,C)
```

## 5. How it maps to the official Transformer decoder

| Official decoder component | CharGPT component |
| --- | --- |
| Output embeddings (token) | `token_embedding_table` |
| Positional encoding | `position_embedding_table` (learned) |
| Decoder layer × N | `blocks: List[Block]` |
| — Masked Multi-Head Self-Attention | `MultiHeadAttention` (causal `tril` mask) |
| — Add & Norm (pre-norm here) | `x + attn(ln1(x))` |
| — Feed Forward Network | `MLP` (`c_fc` → GeLU → `c_proj` → dropout) |
| — Add & Norm (pre-norm) | `residual + mlp(ln2(residual))` |
| Final LayerNorm | `final_norm` |
| Linear + Softmax (logits) | `lm_head` → logits |

Note the main deliberate deviation. The canonical paper uses post-norm, `LayerNorm(x + sublayer(x))`. CharGPT's `Block` uses pre-norm, `x + sublayer(LayerNorm(x))`, which is the modern GPT convention.

The smaller differences:

| Detail | Original paper | CharGPT |
| --- | --- | --- |
| Parts of a decoder layer | Masked self-attention, cross-attention over the encoder output, feed-forward | Masked self-attention and feed-forward. There is no encoder, so no cross-attention |
| Positions | Fixed sine and cosine waves | A learned table with one row per position, up to `seq_length` |
| Feed-forward activation | ReLU | GeLU |
| Final normalization | None. Post-norm already ends each layer normalized | `final_norm` before `lm_head`. Pre-norm leaves the running vector unnormalized, so one last LayerNorm is needed |
| Output layer | The pre-softmax linear layer shares weights with the embeddings | `lm_head` is its own `Linear`. Weights are not tied |
| Softmax | Part of the output stage | Not in the model. The model returns logits. Softmax happens inside the cross-entropy loss (training) and inside `sample` (generation) |
| Embedding scale | Embeddings are multiplied by √d_model | No scaling |
| Dropout | On sub-layer outputs and on the summed embeddings | On attention weights and on the MLP output. None on the embeddings or on the attention output projection |

## 6. Generation

The model writes one token at a time. Each pass produces scores for the next token. One token is drawn, appended to the input, and the loop repeats. Both generation paths switch the model to eval mode (dropout off) and back to train mode at the end.

### 6.1 Uncached: `generate`

```
ids = prompt
repeat up to max_new_tokens:
    window = last seq_length ids          (position table has seq_length rows)
    logits = model(window)                (1, T, V)
    next   = sample(logits[:, -1, :])     last position only
    append next to ids
    stop early if next == end_id
```

Every step runs the full model over the whole window again.

### 6.2 Choosing the next token: `sample`

```
logits at the last position  (V,)
        │
        ├── temperature ≤ 0, or top_k = 1 ────▶ argmax (greedy)
        │
        ▼
keep the top_k highest logits, set the rest to −inf     (when 1 < top_k < V)
        │
        ▼
divide the survivors by temperature
        │
        ▼
softmax ──▶ probabilities  (exactly zero outside the top_k)
        │
        ▼
multinomial draw, one sample ──▶ next token id
```

When `top_k` is at least V, nothing is cut and the whole vector goes through softmax, divided by temperature. Low temperature sharpens the distribution. High temperature flattens it. A seed makes a run reproducible.

### 6.3 Cached: `generate_cached` and `forward_cached`

Keys and values of earlier positions do not change, so each block keeps them in a `KVCache`. New steps compute Q, K and V only for the new token and reuse the rest.

```
generate_cached(prompt)
   │
   ├─ prefill: forward_cached(prompt window, position = 0)
   │             fills every block's cache, causal mask applied
   ├─ sample the next token from the last position
   │
   └─ loop:
        cache full?
          no  ──▶ forward_cached(new token, position = cache.length)
                    one query, no mask
          yes ──▶ reset all caches, then re-prefill the last seq_length ids
                    at positions 0 .. seq_length−1
        sample, append, stop early on end_id
```

The two cases inside cached attention:

| Case | New positions (T_new) | Cache before the call | Mask | Score shape |
| --- | --- | --- | --- | --- |
| Prefill | more than 1 | empty | `tril[:T, :T]` | (B, h, T, T) |
| Decode | 1 | holds the past | none. Every cached position is in the past | (B, h, 1, length) |

Calling with several new tokens on a non-empty cache is not supported, and `generate_cached` never does it.

The cached path keeps K in its natural layout and transposes it at the matmul. The uncached path pre-transposes K when it reshapes.

**Why rebuild when the cache is full?** The model uses absolute position embeddings. A cached key or value carries the position it was computed at. Once the window slides, those positions are stale. Evicting the oldest entry would leave wrong positions in the survivors, so the cache is rebuilt instead. Past the window, each step costs one full `seq_length` forward pass, the same as the uncached path, so the cache gives no speedup there. A relative-position scheme such as RoPE or ALiBi would not need the rebuild.

## 7. Shapes at the default settings

B = 32 in training. T = 96 is the longest window.

| Stage | Tensor | Shape |
| --- | --- | --- |
| Input | token ids | (B, 96) |
| Embeddings | token vectors | (B, 96, 240) |
| | position vectors | (96, 240), broadcast over B |
| | `x = tok + pos` | (B, 96, 240) |
| Attention | `c_attn` output | (B, 96, 720) |
| | q, v after split and permute | (B, 6, 96, 40) |
| | k after split and permute | (B, 6, 40, 96) |
| | scores, weights | (B, 6, 96, 96) |
| | weighted values | (B, 6, 96, 40) |
| | heads merged, after `c_proj` | (B, 96, 240) |
| MLP | after `c_fc` and GeLU | (B, 96, 960) |
| | after `c_proj` | (B, 96, 240) |
| Output | after `final_norm` | (B, 96, 240) |
| | logits | (B, 96, 256) |
| Loss (training, when targets are given) | logits reshaped | (B·96, 256) |
| | targets reshaped | (B·96) |
| | cross-entropy | one scalar |

During cached decoding, T_new is 1 and the key and value tensors have length `cache.length` instead of 96.

## 8. Parameter count at the default settings

| Part | Formula | Parameters |
| --- | --- | --- |
| `ln1` | 2C | 480 |
| `c_attn` (no bias) | 3C² | 172,800 |
| attention `c_proj` | C² + C | 57,840 |
| `ln2` | 2C | 480 |
| MLP `c_fc` | 4C² + 4C | 231,360 |
| MLP `c_proj` | 4C² + C | 230,640 |
| **One block** | **12C² + 10C** | **693,600** |
| **6 blocks** | | **4,161,600** |
| `token_embedding_table` | V·C | 61,440 |
| `position_embedding_table` | seq_length·C | 23,040 |
| `final_norm` | 2C | 480 |
| `lm_head` | V·C + V | 61,696 |
| **Total** | | **4,308,256** |

About 4.3 million parameters, 97% of them in the blocks. The 12C² term is the same one the Transformer page derives: 4C² in attention, 8C² in the MLP. Each LayerNorm holds a scale and a shift (2C numbers). The token table and `lm_head` are separate, so the embedding is counted twice.

**KV cache size.** Each block caches keys and values of shape (1, h, seq_length, d). That is 6 × 96 × 40 = 23,040 numbers each, or 46,080 per block. Across 6 blocks that is 276,480 float32 values, about 1.1 MB.

## 9. Where things live in the source

| Component | Where | Role |
| --- | --- | --- |
| `MultiHeadAttention` | [`chargpt.mojo`](https://github.com/ratulb/chargpt/blob/main/chargpt.mojo) | Causal self-attention, uncached and cached forms |
| `MLP` | `chargpt.mojo` | Widen, GeLU, narrow, dropout |
| `Block` | `chargpt.mojo` | Pre-norm attention and MLP with residuals, plus a per-block KV cache |
| `CharGPT` | `chargpt.mojo` | Embeddings, N blocks, final norm, `lm_head`. Also `generate`, `generate_cached` and `sample` |
| `KVCache` | [`kvcache.mojo`](https://github.com/ratulb/chargpt/blob/main/kvcache.mojo) | Per-block keys and values, `append`, `reset`, `is_full` |
| `main()` | `chargpt.mojo` | The six training stages above |
| `Dataset` | `chargpt.mojo` | Random (input, target) windows from the encoded corpus |
| `Loss.estimate` | `chargpt.mojo` | A steadier loss reading than a single batch gives |
| `CmdLineArgs` | [`shared.mojo`](https://github.com/ratulb/chargpt/blob/main/shared.mojo) | The settings and their defaults |
