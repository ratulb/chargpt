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

