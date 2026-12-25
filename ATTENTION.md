# Attention in chargpt

This note explains one struct: `MultiHeadAttention` in [`chargpt.mojo`](chargpt.mojo). It covers why attention exists, what every line of the forward pass does, a worked example you can check by hand and by machine, and how the cached decoding path differs.

It is a companion to stage 2 of the [learning path](README.md#learning-path). The whole-model diagrams, shapes and parameter counts are in [ARCHITECTURE.md](ARCHITECTURE.md). The key-value cache has its own section in the [README](README.md#the-key-value-cache).

## The problem attention solves

chargpt predicts the next character. After `...she doth teach the torches to bur`, the next character is `n`. The model can only know that by looking back at the `b`, `u` and `r` it has just seen.

So every position needs information from earlier positions. Three questions follow, and each has one answer.

**How do we combine several earlier positions into one vector?** Averaging them treats every position as equally useful, which is wrong. Use a weighted sum instead, so the model can lean on the positions that matter.

**Who decides the weights?** Compare positions with each other. A dot product between two vectors is large when they point the same way, so it works as a match score. Raw vectors are too restrictive for this, because one vector would have to say what the position is looking for, what it offers for matching, and what it hands over. Those are three jobs, so each position gets three vectors: a **query**, a **key** and a **value**.

**How do we turn match scores into weights?** Softmax makes them positive and sum to one.

That gives the five steps in the code: project, score, scale, mask and softmax, blend. For the long version of this argument, see [Deriving an LLM from the Problem](https://ratulb.github.io/techcottage/2026/12/deriving-an-llm-from-the-problem/).

## What the constructor sets up

| Field | Shape or value | Role |
| --- | --- | --- |
| `c_attn` | `Linear(C → 3C)`, no bias | One fused projection that produces Q, K and V together |
| `c_proj` | `Linear(C → C)` | Mixes the heads back together after attention |
| `tril` | `(seq_length, seq_length)` lower-triangular ones | The causal mask. Row `i` has ones in columns `0..i` |
| `dropout` | `Dropout(drop_ratio)` | Applied to the attention weights |
| `inv_scale` | `1 / √head_dim`, computed once | The scaling factor |
| `n_head`, `head_dim` | 6 and 40 at the defaults | `head_dim = n_embd / n_head` |

## The forward pass

This is the plain (training and uncached) `__call__`, copied from the source.

```mojo
    def __call__(mut self, x: Tensor[F32]) raises -> Tensor[F32]:
        # Causal multi-head attention forward. Input and output: (B, T, C).
        ref x_shape = x.shape()
        var B = x_shape[0]
        var T = x_shape[1]
        var C = x_shape[2]

        # Fused QKV projection, then split along feature axis.
        var qkv = self.c_attn(x)  # (B, T, 3*C)
        var q = qkv.slice(0, C, axis=2)  # (B, T, C)
        var k = qkv.slice(C, 2 * C, axis=2)  # (B, T, C)
        var v = qkv.slice(2 * C, 3 * C, axis=2)  # (B, T, C)
        # Split the C numbers of each token into n_head groups of head_dim,
        # and move the head axis forward so each head is a separate batch
        # entry for the matrix multiply:
        # (B, T, C) -> (B, T, n_head, head_dim) -> (B, n_head, T, head_dim)
        q = q.reshape(B, T, self.n_head, self.head_dim).permute([0, 2, 1, 3])
        # For k we also swap T and head_dim in the same permute, giving
        # (B, n_head, head_dim, T). That is k already transposed, ready for
        # q @ k below, so no separate transpose is needed.
        k = k.reshape(B, T, self.n_head, self.head_dim).permute([0, 2, 3, 1])
        v = v.reshape(B, T, self.n_head, self.head_dim).permute([0, 2, 1, 3])
        # No need for transposing k, see comment above
        # scores[i][j] = how much position i's query matches position j's key.
        # (B, n_head, T, head_dim) @ (B, n_head, head_dim, T) -> (B, n_head, T, T)
        var scaled_attn_scores = (
            q.matmul(k) * self.inv_scale
        )  # (B, n_head, T, T)

        # The mask goes in before softmax: every "future" cell (j > i) is set
        # to -infinity, so softmax gives it exactly zero weight. Zeroing the
        # weights afterwards would leave the rows not summing to 1.
        var masked_scores = scaled_attn_scores.masked_fill(
            self.tril[:T, :T] == 0, neg_inf[F32]()
        )
        # Softmax over the last axis: each row becomes weights over the
        # earlier positions that sum to 1.
        var attn_weights = masked_scores.softmax(axes=[-1])
        var attenuated_attn = self.dropout(attn_weights)
        # Weighted average of the values: (B, n_head, T, T) @ (B, n_head, T, head_dim)
        var weighted_values = attenuated_attn.matmul(
            v
        )  # (B, n_head, T, head_dim)
        # Put the heads back side by side: (B, n_head, T, hd) -> (B, T, C),
        # then let c_proj mix information across heads.
        var values = weighted_values.permute([0, 2, 1, 3]).reshape(B, T, C)
        return self.c_proj(values)
```

Each step of the five-step recipe maps to a line:

| Step | Math | Code |
| --- | --- | --- |
| 1. Project | Q, K, V = X·W | `self.c_attn(x)`, then three `slice` calls |
| Split into heads | C numbers become `n_head` groups of `head_dim` | `reshape(B, T, n_head, head_dim).permute(...)` |
| 2. Score | Q·Kᵀ | `q.matmul(k)` |
| 3. Scale | ÷ √head_dim | `* self.inv_scale` |
| 4. Mask | future positions → −∞ | `masked_fill(self.tril[:T, :T] == 0, neg_inf[F32]())` |
| 4. Softmax | each row becomes weights | `masked_scores.softmax(axes=[-1])` |
| Regularize | randomly drop some weights in training | `self.dropout(attn_weights)` |
| 5. Blend | weights·V | `attenuated_attn.matmul(v)` |
| Merge heads | concatenate, then mix | `permute([0, 2, 1, 3]).reshape(B, T, C)`, then `self.c_proj(values)` |

Two details are worth noticing.

`k` is permuted to `(B, n_head, head_dim, T)`, which is already transposed. That is why `q.matmul(k)` needs no separate transpose.

The mask goes in before softmax. Setting a score to −∞ gives that cell exactly zero weight and leaves each row summing to one. Zeroing the weights after softmax would leave rows that no longer add up to one.

## How the heads are laid out

`c_attn` produces `3C` numbers per position: all of Q, then all of K, then all of V. Within each of those, head `h` owns a consecutive run of `head_dim` columns. The reshape to `(n_head, head_dim)` is what splits them.

With a tiny `C = 4`, `n_head = 2`, `head_dim = 2`:

| `c_attn` output columns | Content |
| --- | --- |
| 0–1 | Q, head 0 |
| 2–3 | Q, head 1 |
| 4–5 | K, head 0 |
| 6–7 | K, head 1 |
| 8–9 | V, head 0 |
| 10–11 | V, head 1 |

At the defaults (`C = 240`, 6 heads of 40), the same pattern holds: Q is columns 0–239, K is 240–479, V is 480–719, and head 0 of each takes the first 40 columns of its block.

After the blend, `permute([0, 2, 1, 3]).reshape(B, T, C)` lays the heads side by side again, and `c_proj` mixes them.

## A worked example you can check

Trace head 0 of the tiny model above (`C = 4`, `head_dim = 2`) on the three characters `the`, `cat`, `sat`, treating each as one token. The input `X` (after embeddings and positions) and the head-0 slices of the projections are:

| Token | x₁ | x₂ | x₃ | x₄ |
| --- | --- | --- | --- | --- |
| the | 1 | 0 | 1 | 0 |
| cat | 0 | 1 | 0 | 1 |
| sat | 1 | 1 | 0 | 0 |

```
W_q = [[1, 0],      W_k = [[0, 0],      W_v = [[1, 0],
       [0, 2],             [0, 0],             [0, 1],
       [0, 0],             [1, 0],             [1, 0],
       [0, 0]]             [0, 1]]             [0, 1]]
```

These numbers are chosen only to make the arithmetic easy. In the real model they are learned.

| Token | Q | K | V |
| --- | --- | --- | --- |
| the | [1, 0] | [1, 0] | [2, 0] |
| cat | [0, 2] | [0, 1] | [0, 2] |
| sat | [1, 2] | [0, 0] | [1, 1] |

**Score, `q.matmul(k)`**, rows asking and columns being looked at:

```
         the  cat  sat
the    [  1    0    0 ]
cat    [  0    2    0 ]
sat    [  1    2    0 ]
```

**Scale and mask.** Multiply by `inv_scale = 1/√2` (about 0.707), then `masked_fill` sets every cell above the diagonal to −∞:

```
         the   cat   sat
the    [ 0.71   -∞    -∞ ]
cat    [ 0.00  1.41   -∞ ]
sat    [ 0.71  1.41  0.00 ]
```

**Softmax** over the last axis:

| Token | the | cat | sat |
| --- | --- | --- | --- |
| the | 1.000 | 0 | 0 |
| cat | 0.196 | 0.804 | 0 |
| sat | 0.284 | 0.576 | 0.140 |

**Blend, `matmul(v)`.** For `sat`: 0.284·[2, 0] + 0.576·[0, 2] + 0.140·[1, 1] = [0.71, 1.29]. All three results:

| Token | Output |
| --- | --- |
| the | [2.00, 0.00] |
| cat | [0.39, 1.61] |
| sat | [0.71, 1.29] |

The first token can only see itself. The last sees everything.

To check by machine, this NumPy snippet reproduces every number above:

```python
import numpy as np

X  = np.array([[1,0,1,0], [0,1,0,1], [1,1,0,0]], float)
Wq = np.array([[1,0], [0,2], [0,0], [0,0]], float)
Wk = np.array([[0,0], [0,0], [1,0], [0,1]], float)
Wv = np.array([[1,0], [0,1], [1,0], [0,1]], float)

Q, K, V = X @ Wq, X @ Wk, X @ Wv
scores = Q @ K.T / np.sqrt(2)                                  # q.matmul(k) * inv_scale
scores = np.where(np.tril(np.ones((3, 3))) == 1, scores, -np.inf)  # masked_fill
w = np.exp(scores - scores.max(1, keepdims=True))
w /= w.sum(1, keepdims=True)                                   # softmax(axes=[-1])

print(w.round(3))
print((w @ V).round(2))                                        # attn.matmul(v)
```

## Dropout

`self.dropout(attn_weights)` randomly zeroes some of the weights during training, which discourages the model from leaning too hard on any one position. It is switched off in evaluation. `generate` and `generate_cached` both call `eval()` first and `train()` at the end. The README's [arguments table](README.md#command-line-arguments) lists `drop_ratio`, which also applies to the MLP outputs.

## The cached path

Generation uses the second `__call__`, which takes a `KVCache`. The mechanism is the same. Only the bookkeeping changes.

| Case | New positions | Mask | Score shape |
| --- | --- | --- | --- |
| Prefill (first call, empty cache) | `T_new > 1` | `tril[:T, :T]`, as above | `(B, h, T, T)` |
| Decode (one new character) | 1 | none, because every cached position is in the past | `(B, h, 1, length)` |

Decode computes one row of the score matrix instead of the whole thing. The cached path keeps `K` in its natural layout and transposes it at the matmul, because it reads `K` from the cache. The plain path pre-transposes `K` when it reshapes.

[`tests/test_attn_cache.mojo`](tests/test_attn_cache.mojo) checks that the cached layer gives the same answers as this plain one. [ARCHITECTURE.md](ARCHITECTURE.md#63-cached-generate_cached-and-forward_cached) walks through the generation loop, including why the cache is rebuilt when the window is full.

## What it costs

The score tensor has shape `(B, n_head, T, T)`. At the defaults (`B = 32`, 6 heads, `T = 96`) that is 1,769,472 numbers, about 7 MB in float32, per block. The backward pass needs these tensors, so training keeps them. Doubling `seq_length` quadruples them, because every position scores every other position.

See [What it costs](README.md#what-it-costs) in the README for measured timings.

## Experiments

Settings are command-line arguments (see the README for the full list). Some to try:

- **Heads.** `n_head` must divide `n_embd`. At `n_embd=240`, the values 1, 2, 3 and 6 all work. Hold everything else fixed and compare validation loss.
- **Dropout.** Compare `drop_ratio=0.0` with the default 0.1. The README notes the default run starts to overfit late in training, which is where dropout matters.
- **Context.** Compare shorter and longer `seq_length` values. Attention cost grows with the square of it.

## Where to go next

- [ARCHITECTURE.md](ARCHITECTURE.md): the whole model, the block, the MLP, shapes and parameter counts.
- [Deriving an LLM from the Problem](https://ratulb.github.io/techcottage/2026/12/deriving-an-llm-from-the-problem/): the same ideas, built one difficulty at a time.
- [Attention](https://ratulb.github.io/tokens-to-agents/attention/) and [The Transformer](https://ratulb.github.io/tokens-to-agents/transformer/) in *From Tokens to Agents*.
- Tenmo's reusable [`SelfAttention`](https://github.com/ratulb/tenmo/blob/main/tenmo/attention.mojo): the same math with a `causal` switch for GPT-style or BERT-style use.
