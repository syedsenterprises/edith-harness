"""Embedding-like dense retrieval, stdlib only, clean-room.

This is *not* a neural embedding model and does not pretend to be one: no
synonym knowledge ("car" will not match "automobile"). What it does give,
offline and deterministically, is a fixed-size dense vector per text built
from signed feature hashing of word unigrams/bigrams + character n-grams.
That buys the properties BM25 lacks:

- morphology / typos: "authenticating" ~ "authentication", "runing" ~ "run"
- sub-word overlap across compounds: "ratelimit" ~ "rate limiting"
- a cosine-similarity space you can threshold, cluster, or fuse with BM25

Swap in a real embedder any time: anything callable ``str -> sequence[float]``
plugs into ``MemoryStore(embedder=...)`` with the same interface.
"""
from __future__ import annotations
import hashlib, math, re

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an the is are was were be to of in on for and or with at by it this that i you".split())


def _features(text: str):
    words = [w for w in _WORD.findall(str(text).lower()) if w not in _STOP]
    for w in words:
        yield f"w:{w}", 1.0
        padded = f"#{w}#"
        for n in (3, 4):                      # char n-grams: morphology/typos
            for i in range(len(padded) - n + 1):
                yield f"c{n}:{padded[i:i + n]}", 0.35
    for a, b in zip(words, words[1:]):        # word bigrams: phrase signal
        yield f"b:{a}_{b}", 0.6


class HashEmbedder:
    """Signed feature-hashing embedder. Deterministic across runs/machines
    (hashlib, not the salted builtin hash), L2-normalised output."""

    def __init__(self, dim: int = 256):
        if not isinstance(dim, int) or isinstance(dim, bool) or not 16 <= dim <= 8192:
            raise ValueError("dim must be an int in [16, 8192]")
        self.dim = dim

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        for feat, weight in _features(text):
            h = hashlib.blake2b(feat.encode(), digest_size=8).digest()
            idx = int.from_bytes(h[:4], "little") % self.dim
            sign = 1.0 if h[4] & 1 else -1.0   # signed hashing: collisions cancel
            vec[idx] += sign * weight
        norm = math.sqrt(sum(v * v for v in vec))
        return [v / norm for v in vec] if norm else vec

    __call__ = embed


def cosine(a, b) -> float:
    """Cosine similarity; 0.0 for zero/mismatched vectors (never raises)."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if not na or not nb or not math.isfinite(dot):
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def rrf(rankings, *, k: int = 60) -> dict:
    """Reciprocal-rank fusion of ranked id lists -> {id: fused_score}.
    Rank-based, so BM25 scores and cosines fuse without calibration."""
    if k <= 0:
        raise ValueError("rrf k must be > 0")
    fused: dict = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + rank + 1)
    return fused
