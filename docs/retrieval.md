# Memory retrieval: BM25 + dense + hybrid

`MemoryStore.search(query, k=5, mode=...)` — default mode is `hybrid`,
settable per store with `MemoryStore(retrieval="bm25"|"dense"|"hybrid")`.

- **bm25** — lexical BM25 over text+tags (tags boosted). Exact terms only:
  "authenticating" does not find "authentication".
- **dense** — cosine over embedding-*like* hash vectors (`HashEmbedder`:
  signed feature hashing of word unigrams/bigrams + character n-grams,
  256-dim, deterministic, stdlib only). Morphology- and typo-tolerant.
  Honest limit: it is **not** a neural embedding — no synonym knowledge
  ("car" ≠ "automobile"). A noise floor keeps unrelated memory out.
- **hybrid** — reciprocal-rank fusion of both rankings. On the benchmark's
  labelled morphological query set: BM25 recall@5 0.30, dense 1.00,
  hybrid 1.00 (`python benchmarks/bench.py`).

Bring a real embedder any time — anything callable `str -> sequence[float]`:

```python
MemoryStore(embedder=my_embedding_model.encode)   # or object with .embed()
```

Dense scoring uses a dimension inverted index and skips corpus-common
dimensions, so hybrid search costs roughly 1.5× BM25 on 1k docs instead of
dotting against every stored vector.
