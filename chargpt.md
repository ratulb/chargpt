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

### Block detail (pre-norm residual):

```
x ──► ln1 ──► attn(h) ──► a
x + a = residual
residual ──► ln2 ──► mlp(h2) ──► m
residual + m = output

```

## 5. MultiHeadAttention (uncached) internals

```
x (B,T,C)
   │
   ▼ c_attn (Linear C→3C)
qkv (B,T,3C)
   ├── slice(0,C)     → q (B,T,C)
   ├── slice(C,2C)    → k (B,T,C)
   └── slice(2C,3C)   → v (B,T,C)
   │
   ├── q.reshape(B,T,n_head,head_dim).permute([0,2,1,3]) → (B,h,T,d)
   ├── k.reshape(...).permute([0,2,3,1])                 → (B,h,d,T)  [pre-transposed]
   └── v.reshape(...).permute([0,2,1,3])                 → (B,h,T,d)
   │
   ▼
scores = q @ k * inv_scale                                 → (B,h,T,T)
   │
   ▼
masked_scores = scores.masked_fill(tril[:T,:T]==0, -inf)
   │
   ▼
attn_weights = masked_scores.softmax(axes=[-1])            → (B,h,T,T)
   │
   ▼
attenuated = dropout(attn_weights)
   │
   ▼
weighted = attenuated @ v                                  → (B,h,T,d)
   │
   ▼
values = weighted.permute([0,2,1,3]).reshape(B,T,C)
   │
   ▼
c_proj(values)                                             → (B,T,C)

```

## 6. Cached path (generate_cached)

```

prompt ids
   │
   ▼
reset all block.cache (KVCache per block)
   │
   ▼
PRE-FILL: forward_cached(prompt_tensor, position=0)
   │
   ├── token_embedding_table(ids)
   ├── position_embedding_table(arange(position, position+T))
   ├── for each block: block.forward_cached(x)
   │       │
   │       ├── ln1 → attn(h, cache)
   │       │        ├── c_attn → q,k,v for new positions
   │       │        ├── cache.append(k,v)
   │       │        ├── k_all, v_all = cache.get()
   │       │        ├── scores = q @ k_allᵀ * inv_scale
   │       │        ├── if T_new==1: no mask
   │       │        └── else: mask tril[:T_new,:T_new]
   │       │        └── softmax → dropout → @ v_all → permute → c_proj
   │       ├── residual = x + a
   │       ├── ln2 → mlp → residual + m
   │       └── returns x
   ├── final_norm → lm_head → logits
   │
   ▼
sample(logits[..., -1, :], temperature, top_k, seed) → next_id
   │
   ▼
DECODE LOOP while generated < max_new_tokens:
   │
   ├── if cache.is_full():
   │       reset all caches
   │       window = last seq_length ids
   │       logits2 = forward_cached(window, position=0)   [REBUILD]
   │
   └── else:
           new_tensor = last id as (1,1)
           position = cache.length
           logits2 = forward_cached(new_tensor, position)  [O(1) APPEND]
   │
   ▼
sample(...) → append → repeat until end_id or max_new_tokens
   │
   ▼
return Tensor[INT] (prompt + generated)

```

### KVCache (per block) capacity and behavior:

```
KVCache(B=1, n_head, seq_length, head_dim)
   append(k, v)   → grows length
   get()          → (k_all, v_all)
   length         → current cached positions
   is_full()      → length == seq_length
   reset()        → length = 0

```

## 7. generate() (uncached) path

```
prompt ids
   │
   ▼
model.eval()
   │
   ▼
while generated < max_new_tokens:
   T = min(len(ids), seq_length)
   window = last T ids
   logits = model(window_tensor)              → (1,T,V)
   last = logits[:, -1, :].reshape(V)
   next_id = sample(last, temperature, top_k, seed=base+m)
   ids.append(next_id)
   │
   ▼
model.train()
return Tensor[INT]

```

## 8. sample() internals

```
logits (V,)
   │
   ├── if temperature <= 0 or top_k == 1:
   │       return argmax(logits)
   │
   ├── inv_temp = 1/temperature
   │
   ├── if 1 < top_k < V:
   │       work = clone(logits)
   │       kept = []
   │       for _ in range(top_k):
   │           m = argmax(work)
   │           kept.append(m)
   │           kept_values.append(work[m] * inv_temp)
   │           work[m] = -inf
   │       masked = full(V, -inf)
   │       for i in range(top_k): masked[kept[i]] = kept_values[i]
   │       probs = masked.softmax(axes=[0], track_grad=False)
   │
   └── else:
           if temperature != 1.0:
               probs = (logits * inv_temp).softmax(axes=[0], track_grad=False)
           else:
               probs = logits.softmax(axes=[0], track_grad=False)
   │
   ▼
drawn = probs.multinomial(num_samples=1, replacement=False, init_seed)
return Int(drawn.item())

```

## 9. Training loop (main)

```
model.train()
optimizer = AdamW(model.parameters(), lr=...)

for step in range(max_iters):
   │
   ├── if (step+1) % eval_interval == 0:
   │       │
   │       ├── close training segment timer
   │       ├── losses = Loss.estimate(model, dataset, eval_iters)
   │       │       │
   │       │       ├── model.eval()
   │       │       ├── for mode in ["train","val"]:
   │       │       │       for k in range(eval_iters):
   │       │       │           (x,y) = dataset.random_batch(mode)
   │       │       │           (_,loss) = model(x,y)
   │       │       │           losses[k] = loss.item()
   │       │       │       out[mode] = losses.mean().item()
   │       │       └── model.train()
   │       │
   │       ├── print step line (losses, per-step time, eval time, ETA)
   │       ├── generate_text(...) → sample from val prompt
   │       └── restart training segment timer
   │
   ├── (xb, yb) = dataset.random_batch("train")
   ├── output = model(xb, yb)
   ├── loss = output[1].value()
   ├── optimizer.zero_grad()
   ├── loss.backward()
   ├── optimizer.step()
   └── seg_steps += 1

```

## 10. generate_text()

```
model.eval()
rand_batch = dataset.random_batch("val", 1, 5)
rand_context = rand_batch[0]
   │
   ├── if use_cache:
   │       generated = model.generate_cached(rand_context, ...)
   └── else:
           generated = model.generate(rand_context, ...)
   │
   ▼
text = tokenizer.decode(generated.tolist())
print(text)
model.train()


```

## 11. Full dependency graph (who calls what)

```
main
├── TinyShakespeare.text()
├── BPETokenizer[CharPretokenizer]
│   └── CharPretokenizer.split()
├── Dataset
│   └── random_batch()
├── CharGPT
│   ├── Block
│   │   ├── LayerNorm
│   │   ├── MultiHeadAttention
│   │   │   ├── Linear (c_attn)
│   │   │   ├── Linear (c_proj)
│   │   │   ├── Tensor.tril / masked_fill / softmax / matmul
│   │   │   └── Dropout
│   │   ├── LayerNorm
│   │   ├── MLP
│   │   │   ├── Linear (c_fc)
│   │   │   ├── GeLU
│   │   │   ├── Linear (c_proj)
│   │   │   └── Dropout
│   │   └── KVCache
│   ├── Embedding (token)
│   ├── Embedding (position)
│   ├── LayerNorm (final)
│   ├── Linear (lm_head)
│   ├── CrossEntropyLoss
│   ├── generate()
│   ├── generate_cached()
│   └── sample()
├── AdamW
├── Loss.estimate()
└── generate_text()

```

## 12. Shape flow summary (uncached training step)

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

### Short version
```text
main wires TinyShakespeare → CharPretokenizer/BPETokenizer → Dataset → CharGPT (Embeddings → N×Block[LayerNorm, MultiHeadAttention, LayerNorm, MLP] → LayerNorm → Linear head → CrossEntropyLoss) → AdamW, with generate/generate_cached/sample and Loss.estimate as the evaluation/generation side paths and KVCache as per-block state for the cached decode path.
```
