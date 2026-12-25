# CharGPT — component flow

Character-level GPT in Mojo (`chargpt.mojo`). This document maps every named
component to the corresponding piece of the official Transformer **decoder**
(Vaswani et al., 2017), and shows the forward flow block by block.

Notation: `B` = batch size, `T` = sequence length, `C` = `n_embd`,
`V` = `vocab_size`, `h` = `n_head`, `d` = `head_dim = C / h`.

> Scope: forward pass only, **uncached**. The cached path
> (`forward_cached`, `generate_cached`, `KVCache`) is intentionally omitted.

---

## 1. Top-level component map

```
┌─────────────────────────────────────────────────────────────────────────┐
│                            main()                                       │
│                                                                         │
│  [1/6] Load corpus ──► TinyShakespeare.text()                           │
│  [2/6] Train tokenizer ──► BPETokenizer[CharPretokenizer]               │
│  [3/6] Build dataset, model, optimizer                                  │
│  [4/6] Baseline loss + sample ──► Loss.estimate, generate_text          │
│  [5/6] Training loop ──► random_batch → model → backward → step         │
│  [6/6] Final sample ──► generate_text                                   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Forward flow (decoder, uncached)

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
              │   expanded ↓ (see Block detail)             │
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

---

## 3. Block detail (pre-norm residual)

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

---

## 4. MultiHeadAttention detail (uncached)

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
                     ▼                      │
        ┌─────────────────────────┐         │
        │      * inv_scale        │         │
        │   1/sqrt(head_dim)      │         │
        └────────────┬────────────┘         │
                     ▼                      │
        ┌─────────────────────────┐         │
        │   masked_fill           │         │
        │   tril[:T,:T] == 0      │         │
        │       → -inf            │         │
        │   (causal mask)         │         │
        └────────────┬────────────┘         │
                     ▼                      │
        ┌─────────────────────────┐         │
        │        softmax          │         │
        │      axes=[-1]          │         │
        │       (B,h,T,T)         │         │
        └────────────┬────────────┘         │
                     ▼                      │
        ┌─────────────────────────┐         │
        │        dropout          │         │
        └────────────┬────────────┘         │
                     ▼                      │
        ┌─────────────────────────┐         │
        │        matmul           │◄────────┘
        │   attn @ v              │
        │     (B,h,T,d)           │
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │  permute([0,2,1,3])     │
        │  reshape → (B,T,C)      │
        └────────────┬────────────┘
                     ▼
        ┌─────────────────────────┐
        │        c_proj           │
        │   Linear(C → C)         │
        │       (B,T,C)           │
        └────────────┬────────────┘
                     ▼
                 output  (B,T,C)
```

---

## 5. MLP detail

```
                    input x  (B,T,C)
                         │
                         ▼
               ┌───────────────────┐
               │      c_fc         │
               │  Linear(C → 4C)   │
               │     (B,T,4C)      │
               └────────┬──────────┘
                        ▼
               ┌───────────────────┐
               │       GeLU        │
               │     (B,T,4C)      │
               └────────┬──────────┘
                        ▼
               ┌───────────────────┐
               │      c_proj       │
               │  Linear(4C → C)   │
               │     (B,T,C)       │
               └────────┬──────────┘
                        ▼
               ┌───────────────────┐
               │     dropout       │
               └────────┬──────────┘
                        ▼
                    output  (B,T,C)
```

---

## 6. Mapping to the official Transformer decoder

| Official decoder component (Vaswani et al., 2017) | CharGPT component |
|---|---|
| Output embeddings (token) | `token_embedding_table` (`Embedding`) |
| Positional encoding | `position_embedding_table` (learned `Embedding`) |
| Decoder layer × N | `blocks: List[Block]` |
| — Masked Multi-Head Self-Attention | `MultiHeadAttention` (causal `tril` mask) |
| — Add & Norm | `x + attn(ln1(x))` — **pre-norm** (see note) |
| — Feed-Forward Network | `MLP` (`c_fc → GeLU → c_proj → dropout`) |
| — Add & Norm | `residual + mlp(ln2(residual))` — **pre-norm** |
| Final LayerNorm | `final_norm` (`LayerNorm`) |
| Linear + Softmax (logits) | `lm_head` (`Linear`) → `logits` |

**Deliberate deviation:** the paper uses *post-norm*
(`LayerNorm(x + sublayer(x))`); this code uses *pre-norm*
(`x + sublayer(LayerNorm(x))`), the modern GPT convention. The diagrams
above reflect the actual code, not the paper.

---

## 7. Shape summary (one training step)

```
xb: (B,T) INT
  └─► embeddings: (B,T,C) + (T,C) → x: (B,T,C)
      └─► Block × n_layer:
            ln1: (B,T,C)
            attn: q,k,v (B,h,T,d) → scores (B,h,T,T) → (B,T,C)
            residual: (B,T,C)
            ln2: (B,T,C)
            mlp: (B,T,4C) → (B,T,C)
            residual: (B,T,C)
      └─► final_norm: (B,T,C)
      └─► lm_head: (B,T,V)
      └─► criterion(reshape(B*T,V), reshape(B*T)) → scalar loss
```
