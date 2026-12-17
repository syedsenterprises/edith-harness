"""Hybrid retrieval finds morphological variants BM25 misses.
Run: python examples/hybrid_memory_example.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import MemoryStore

m = MemoryStore()
m.add("Authentication tokens expire after one hour", tags=["auth"])
m.add("The launch codename is Falcon", tags=["launch"])
q = "authenticating token expiry"
for mode in ("bm25", "dense", "hybrid"):
    print(mode, [d["text"] for d in m.search(q, mode=mode)])
