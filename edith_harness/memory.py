"""Memory: episodic store + TF retrieval + TTL + extractive compaction.
Persists as JSONL when a path is given; in-memory otherwise."""
from __future__ import annotations
import json, math, re, time
from collections import Counter
from pathlib import Path

_WORD = re.compile(r"[a-z0-9]+")
def _tokens(s: str) -> list[str]: return _WORD.findall(s.lower())

class MemoryStore:
    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.items: list[dict] = []
        if self.path and self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip(): self.items.append(json.loads(line))

    def add(self, text: str, *, tags: list[str] | None = None, source: str = "user",
            ttl_seconds: float | None = None) -> dict:
        item = {"text": text, "tags": tags or [], "source": source, "ts": time.time(),
                "expires": (time.time() + ttl_seconds) if ttl_seconds else None}
        self.items.append(item)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        return item

    def _live(self) -> list[dict]:
        now = time.time()
        return [i for i in self.items if not i.get("expires") or i["expires"] > now]

    def search(self, query: str, k: int = 5) -> list[dict]:
        """TF-IDF-ish cosine over stored items; recency breaks ties."""
        docs = self._live()
        if not docs: return []
        q = Counter(_tokens(query))
        if not q: return docs[-k:][::-1]
        df: Counter = Counter()
        doc_tokens = []
        for d in docs:
            toks = _tokens(d["text"] + " " + " ".join(d.get("tags", [])))
            doc_tokens.append(Counter(toks))
            df.update(set(toks))
        n = len(docs)
        def vec(c: Counter) -> dict:
            return {t: (1 + math.log(v)) * math.log(1 + n / (1 + df[t])) for t, v in c.items()}
        qv = vec(q); qnorm = math.sqrt(sum(v * v for v in qv.values())) or 1.0
        scored = []
        for d, c in zip(docs, doc_tokens):
            dv = vec(c); dnorm = math.sqrt(sum(v * v for v in dv.values())) or 1.0
            score = sum(qv[t] * dv.get(t, 0.0) for t in qv) / (qnorm * dnorm)
            scored.append((score, d["ts"], d))
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [d for s, _, d in scored[:k] if s > 0]

    def recent(self, k: int = 5) -> list[dict]:
        return self._live()[-k:][::-1]

    def compact(self, max_chars: int = 2000) -> str:
        """Extractive working-memory summary: newest items that fit the budget."""
        out, total = [], 0
        for item in reversed(self._live()):
            line = f"- [{item['source']}] {item['text']}"
            if total + len(line) > max_chars: break
            out.append(line); total += len(line)
        return "\n".join(reversed(out))

    def prune_expired(self) -> int:
        before = len(self.items); self.items = self._live()
        return before - len(self.items)

    def __len__(self) -> int: return len(self._live())
