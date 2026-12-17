"""Memory: episodic store + BM25 retrieval + TTL + extractive compaction.

Embeddings-free by design: BM25 (the ranking function behind Lucene/
Elasticsearch defaults) over tokenised text+tags, with tag matches boosted
and recency as a small tie-breaker. Persists as JSONL when a path is given;
in-memory otherwise. An inverted index is built lazily and invalidated on
write, so repeated searches over a large store stay cheap.
"""
from __future__ import annotations
import json, math, re, threading, time
from collections import Counter, defaultdict
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the is are was were be to of in on for and or with at by it this that i you".split())
def _tokens(s: str) -> list[str]:
    return [t for t in _WORD.findall(str(s).lower()) if t not in _STOP]


class MemoryStore:
    def __init__(self, path: str | Path | None = None, *, k1: float = 1.5, b: float = 0.75):
        self.path = Path(path) if path else None
        self.k1, self.b = k1, b                 # BM25 saturation / length norm
        self.items: list[dict] = []
        self._lock = threading.Lock()
        self._index = None                      # (docs, postings, doc_len, avg_len, df)
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        item = json.loads(line)
                    except json.JSONDecodeError:
                        continue                # skip a torn final line, keep the rest
                    if isinstance(item, dict) and isinstance(item.get("text"), str):
                        item.setdefault("tags", []); item.setdefault("source", "user")
                        if not isinstance(item.get("ts"), (int, float)): item["ts"] = 0.0
                        if not isinstance(item["tags"], list): item["tags"] = []
                        if not isinstance(item.get("expires"), (int, float)):
                            item["expires"] = None
                        self.items.append(item)

    def add(self, text: str, *, tags: list[str] | None = None, source: str = "user",
            ttl_seconds: float | None = None) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("memory text must be a non-empty string")
        if len(text) > 100_000:
            raise ValueError("memory text too long (100k cap)")
        if tags is not None and not all(isinstance(t, str) for t in tags):
            raise ValueError("tags must be strings")
        with self._lock:
            for item in self.items:             # exact duplicate: refresh, don't pile up
                if item["text"] == text and item.get("source") == source:
                    item["ts"] = time.time()
                    if tags:
                        item["tags"] = sorted(set(item.get("tags", [])) | set(tags))
                    self._index = None
                    return item
            item = {"text": text, "tags": tags or [], "source": source, "ts": time.time(),
                    "expires": (time.time() + ttl_seconds) if ttl_seconds else None}
            self.items.append(item)
            self._index = None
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

    def search_scored(self, query: str, k: int = 5) -> list[tuple[float, dict]]:
        """BM25-ranked (score, item) pairs, best first. Score 0 = no overlap."""
        if k <= 0:
            return []
        with self._lock:
            docs, postings, doc_len, avg = self._index or self._build_index()
            q = _tokens(query)
            if not docs:
                return []
            if not q:
                return [(0.0, d) for d in docs[-k:]][::-1]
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
                ((s + 0.01 / (1 + max(0.0, now - docs[i]["ts"]) / 86400), docs[i]["ts"], docs[i])
                 for i, s in scores.items() if s > 0),
                key=lambda x: (x[0], x[1]), reverse=True)
            return [(round(s, 6), d) for s, _, d in ranked[:k]]

    def search(self, query: str, k: int = 5) -> list[dict]:
        return [d for _, d in self.search_scored(query, k)]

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
            self._index = None
            removed = before - len(self.items)
            if removed and self.path:  # else expired items return on reload
                tmp = self.path.with_suffix(self.path.suffix + ".tmp")
                tmp.write_text("".join(json.dumps(i, ensure_ascii=False) + "\n"
                                       for i in self.items), encoding="utf-8")
                tmp.replace(self.path)
            return removed

    def __len__(self) -> int:
        return len(self._live())
