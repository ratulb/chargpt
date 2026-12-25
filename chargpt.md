# CharGPT flow

## Top-level component map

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
## 2. Tokenizer path

```

text (String)
   │
   ▼
┌─────────────────────────┐
│ CharPretokenizer        │  split() → one StringSpan per UTF-8 codepoint
│  (PreTokenizer)         │  byte_map = SEQUENTIAL
└─────────────────────────┘
   │  pieces: List[StringSpan]
   ▼
┌─────────────────────────┐
│ BPETokenizer            │  train(corpus, 300)
│  [CharPretokenizer]     │  → vocab stays 256 (base byte values)
└─────────────────────────┘
   │
   ├── encode(text) → Tensor[INT]  (one long id stream)
   └── decode(tokens) → String     (used by generate_text)

```
## 3. Dataset

```

Tensor[INT] (full id stream)
   │
   ▼
┌─────────────────────────────────────────────┐
│ Dataset                                     │
│  train_data = data[:split]   (90%)          │
│  val_data   = data[split:]   (10%)          │
│                                             │
│  random_batch(mode, batch_override,         │
│               seq_override)                 │
│    indices = rand(batch_size,               │
│                  high=len(data)-seq_length) │
│    x = stack(data[idx   : idx+seq_length])  │
│    y = stack(data[idx+1 : idx+seq_length+1])│
└─────────────────────────────────────────────┘
   │
   ▼
(x: Tensor[INT] (B,T), y: Tensor[INT] (B,T))

```

## 4. Model: CharGPT (forward, uncached)

```
indices (B,T)
   │
   ├──► token_embedding_table(indices.to_dtype[INT64]())   → (B,T,C)
   └──► position_embedding_table(arange(T))                → (T,C) broadcast
   │
   ▼
   x = token_embeddings + position_embeddings              → (B,T,C)
   │
   ▼
┌────────────────────────────────────────────────────────────── ┐
│ blocks[0..n_layer-1]  — each is a Block                       │
│                                                               │
│  x ──► ln1 ──► attn ──► (+ x) ──► ln2 ──► mlp ──► (+ residual)│
│         │        │                              │             │
│         │        └── MultiHeadAttention         │             │
│         │             c_attn (n_embd→3*n_embd)  │             │
│         │             q,k,v split → reshape/permute           │
│         │             q @ kᵀ * inv_scale                      │
│         │             masked_fill(tril==0, -inf)              │
│         │             softmax → dropout → @ v                 │
│         │             permute → reshape → c_proj              │
│         │                                                     │
│         └── LayerNorm                                         │
│                                                               │
│         mlp: c_fc (n_embd→4*n_embd) → GeLU → c_proj → dropout │
└───────────────────────────────────────────────────────────────
                            │
                            ▼
                    final_norm (LayerNorm)
                            │
                            ▼
            lm_head (Linear: n_embd → vocab_size)   → logits (B,T,V)
                            │
                            ▼
                        if targets:
            criterion(logits.reshape(B*T,V), targets.reshape(B*T))  → loss

```
