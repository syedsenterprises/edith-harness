"""Memory: episodic store + hybrid retrieval + TTL + extractive compaction.

Three retrieval modes over tokenised text+tags (tags boosted):
- ``bm25``   — lexical BM25 (Lucene/Elasticsearch default ranking);
  alias ``lexical``. Fully embeddings-free: no model, no vectors.
- ``dense``  — cosine over embedding-like hash vectors (embeddings.py):
  morphology/typo tolerant, no synonym knowledge, honestly labelled
- ``hybrid`` — reciprocal-rank fusion of both (default for search())

Time decay (v3): every score is multiplied by
``importance * (0.25 + 0.75 * 0.5 ** (age_days / half_life))`` with a
30-day half-life by default, so a fresh weak match can outrank a stale
strong one, but an old exact match never decays to zero (the 0.25
floor). ``decay_half_life_days=None`` disables decay; per-item
``importance`` (0 < i <= 5, default 1) pins important memories up.

Any callable ``str -> sequence[float]`` can replace the built-in embedder
(e.g. a real embedding model) via ``MemoryStore(embedder=...)``.
Persists as JSONL when a path is given; in-memory otherwise. Indexes are
built lazily and invalidated on write.
"""
from __future__ import annotations
import json, math, re, threading, time
from collections import Counter, defaultdict
from pathlib import Path
from .embeddings import HashEmbedder, cosine, rrf

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the is are was were be to of in on for and or with at by it this that i you".split())
def _tokens(s: str) -> list[str]:
    return [t for t in _WORD.findall(str(s).lower()) if t not in _STOP]


class MemoryStore:
    def __init__(self, path: str | Path | None = None, *, k1: float = 1.5, b: float = 0.75,
                 embedder=None, retrieval: str = "hybrid",
                 decay_half_life_days: float | None = 30.0):
        if retrieval == "lexical":
            retrieval = "bm25"
        if retrieval not in ("bm25", "dense", "hybrid"):
            raise ValueError("retrieval must be bm25|lexical|dense|hybrid")
        if decay_half_life_days is not None and (
                not isinstance(decay_half_life_days, (int, float))
                or isinstance(decay_half_life_days, bool)
                or not math.isfinite(decay_half_life_days)
                or decay_half_life_days <= 0):
            raise ValueError("decay_half_life_days must be > 0 or None")
        self.decay_half_life_days = decay_half_life_days
        self.path = Path(path) if path else None
        self.k1, self.b = k1, b                 # BM25 saturation / length norm
        self.embedder = embedder or HashEmbedder()
        self.retrieval = retrieval
        self._vectors = None                    # (vectors, dim_postings, norms)
        self.items: list[dict] = []
        self._lock = threading.Lock()
        self._index = None                      # (docs, postings, doc_len, avg_len, df)
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        item = json.loads(line)
                    except (json.JSONDecodeError, RecursionError):
                        continue                # skip a torn final line, keep the rest
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        item.setdefault("tags", []); item.setdefault("source", "user")
                        if not isinstance(item.get("ts"), (int, float)): item["ts"] = 0.0
                        if not isinstance(item["tags"], list): item["tags"] = []
                        if not isinstance(item.get("expires"), (int, float)):
                            item["expires"] = None
                        imp = item.get("importance")
                        item["importance"] = (float(imp) if isinstance(imp, (int, float))
                                              and not isinstance(imp, bool)
                                              and 0 < imp <= 5 else 1.0)
                        self.items.append(item)

    def add(self, text: str, *, tags: list[str] | None = None, source: str = "user",
            ttl_seconds: float | None = None, importance: float = 1.0) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("memory text must be a non-empty string")
        if len(text) > 100_000:
            raise ValueError("memory text too long (100k cap)")
        if tags is not None and not all(isinstance(t, str) for t in tags):
            raise ValueError("tags must be strings")
        if isinstance(importance, bool) or not isinstance(importance, (int, float)) \
                or not math.isfinite(importance) or not 0 < importance <= 5:
            raise ValueError("importance must be in (0, 5]")
        with self._lock:
            for item in self.items:             # exact duplicate: refresh, don't pile up
                if item["text"] == text and item.get("source") == source:
                    item["ts"] = time.time()    # refresh also resets decay
                    item["importance"] = max(float(item.get("importance", 1.0)),
                                             float(importance))
                    if tags:
                        item["tags"] = sorted(set(item.get("tags", [])) | set(tags))
                    self._index = None; self._vectors = None
                    return item
            item = {"text": text, "tags": tags or [], "source": source, "ts": time.time(),
                    "importance": float(importance),
                    "expires": (time.time() + ttl_seconds) if ttl_seconds else None}
            self.items.append(item)
            self._index = None; self._vectors = None
            if self.path:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
            return item

    def _live(self) -> list[dict]:
        now = time.time()
        return [i for i in self.items if not i.get("expires") or i["expires"] > now]

    def _build_index(self):
        docs = self._live()
        postings: dict[str, dict[int, float]] = defaultdict(dict)   # term -> {doc: tf}
        doc_len = []
        for idx, d in enumerate(docs):
            counts = Counter(_tokens(d["text"]))
            for tag in d.get("tags", []):       # tags count double: deliberate labels
                for tok in _tokens(tag):
                    counts[tok] += 2
            doc_len.append(sum(counts.values()) or 1)
            for tok, tf in counts.items():
                postings[tok][idx] = tf
        avg = (sum(doc_len) / len(doc_len)) if doc_len else 1.0
        self._index = (docs, postings, doc_len, avg)
        return self._index

    def _decay_factor(self, item: dict, now: float | None = None) -> float:
        """importance * (0.25 + 0.75 * 0.5**(age_days/half_life))."""
        imp = item.get("importance", 1.0)
        imp = float(imp) if isinstance(imp, (int, float)) and 0 < imp <= 5 else 1.0
        if self.decay_half_life_days is None:
            return imp
        now = time.time() if now is None else now
        age_days = max(0.0, (now - float(item.get("ts") or 0.0)) / 86400)
        return imp * (0.25 + 0.75 * 0.5 ** (age_days / self.decay_half_life_days))

    def _bm25_ranked(self, docs, postings, doc_len, avg, query):
        """[(score, doc_idx)] best-first, BM25 * decay/importance factor."""
        q = _tokens(query)
        if not q:
            return []
        n = len(docs)
        scores: dict[int, float] = defaultdict(float)
        for term in set(q):
            posting = postings.get(term)
            if not posting:
                continue
            df = len(posting)
            idf = math.log(1 + (n - df + 0.5) / (df + 0.5))
            for idx, tf in posting.items():
                norm = 1 - self.b + self.b * doc_len[idx] / avg
                scores[idx] += idf * tf * (self.k1 + 1) / (tf + self.k1 * norm)
        now = time.time()
        ranked = sorted(
            ((sc * self._decay_factor(docs[i], now), docs[i]["ts"], i)
             for i, sc in scores.items() if sc > 0),
            key=lambda x: (x[0], x[1]), reverse=True)
        return [(sc, i) for sc, _, i in ranked]

    def _dense_ranked(self, docs, query, *, floor: float = 0.08):
        """[(cosine, doc_idx)] best-first above a noise floor. The floor
        matters: hash vectors give small positive cosines to unrelated
        text, and returning junk memory is worse than returning none.
        Scoring uses a dimension inverted index: a query vector is sparse
        (few non-zero dims), so only docs sharing a dimension are scored
        instead of dotting against every stored vector."""
        if self._vectors is None or len(self._vectors[0]) != len(docs):
            vectors = [self._embed(d["text"] + " " + " ".join(d.get("tags", [])))
                       for d in docs]
            postings: dict[int, list] = defaultdict(list)
            norms = []
            for idx, vec in enumerate(vectors):
                norms.append(math.sqrt(sum(v * v for v in vec)) or 1.0)
                for dim, val in enumerate(vec):
                    if val:
                        postings[dim].append((idx, val))
            self._vectors = (vectors, postings, norms)
        _, postings, norms = self._vectors
        qv = self._embed(query)
        qnorm = math.sqrt(sum(v * v for v in qv))
        if not qnorm:
            return []
        # Dimensions present in >half the corpus are stop-word-like: they
        # cost the most to score and discriminate the least. Skip them
        # unless that would leave nothing to score.
        active = [(dim, qv[dim]) for dim in range(len(qv)) if qv[dim]]
        selective = [(d, v) for d, v in active
                     if len(postings.get(d, ())) <= max(10, len(docs) // 2)]
        dots: dict[int, float] = defaultdict(float)
        for dim, qval in (selective or active):
            for idx, val in postings.get(dim, ()):
                dots[idx] += qval * val
        scored = [(dot / (qnorm * norms[i]), i) for i, dot in dots.items()]
        return sorted((x for x in scored if x[0] >= floor), reverse=True)

    def _embed(self, text):
        fn = getattr(self.embedder, "embed", self.embedder)
        vec = [float(v) for v in fn(text)]
        if not vec or not all(math.isfinite(v) for v in vec):
            raise ValueError("embedder returned a non-finite/empty vector")
        return vec

    def search_scored(self, query: str, k: int = 5, *, mode: str | None = None
                      ) -> list[tuple[float, dict]]:
        """Ranked (score, item) pairs, best first. mode: bm25|dense|hybrid
        (default: the store's retrieval mode). Hybrid scores are RRF scores,
        dense scores are cosines, bm25 scores are BM25 — not comparable
        across modes."""
        mode = mode or self.retrieval
        if mode == "lexical":
            mode = "bm25"
        if mode not in ("bm25", "dense", "hybrid"):
            raise ValueError("mode must be bm25|lexical|dense|hybrid")
        if k <= 0:
            return []
        with self._lock:
            docs, postings, doc_len, avg = self._index or self._build_index()
            if not docs:
                return []
            if not _tokens(query):
                return [(0.0, d) for d in docs[-k:]][::-1]
            pool = max(k * 4, k)          # fuse over a wider pool than k
            now = time.time()
            if mode == "bm25":
                ranked = self._bm25_ranked(docs, postings, doc_len, avg, query)[:k]
            elif mode == "dense":
                ranked = sorted(
                    ((sc * self._decay_factor(docs[i], now), i)
                     for sc, i in self._dense_ranked(docs, query)),
                    reverse=True)[:k]
            else:
                bm = [i for _, i in self._bm25_ranked(docs, postings, doc_len, avg, query)[:pool]]
                de = [i for _, i in self._dense_ranked(docs, query)[:pool]]
                fused = rrf([bm, de])
                ranked = sorted(
                    ((sc * self._decay_factor(docs[i], now), i)
                     for i, sc in fused.items()), reverse=True)[:k]
            return [(round(sc, 6), docs[i]) for sc, i in ranked]

    def search(self, query: str, k: int = 5, *, mode: str | None = None) -> list[dict]:
        return [d for _, d in self.search_scored(query, k, mode=mode)]

    def recent(self, k: int = 5) -> list[dict]:
        return self._live()[-k:][::-1] if k > 0 else []

    def compact(self, max_chars: int = 2000) -> str:
        """Extractive working-memory summary: newest items that fit the budget."""
        if max_chars <= 0:
            return ""
        out, total = [], 0
        for item in reversed(self._live()):
            line = f"- [{item['source']}] {item['text']}"
            if total + len(line) > max_chars:
                break
            out.append(line); total += len(line)
        return "\n".join(reversed(out))

    def prune_expired(self) -> int:
        with self._lock:
            before = len(self.items)
            self.items = self._live()
            self._index = None; self._vectors = None
            removed = before - len(self.items)
            if removed and self.path:  # else expired items return on reload
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n"
                                       for i in self.items), encoding="utf-8")
                tmp.replace(self.path)
            return removed

    def __len__(self) -> int:
        return len(self._live())
