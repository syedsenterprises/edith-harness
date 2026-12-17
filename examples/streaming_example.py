"""Run: python examples/streaming_example.py  (offline, no keys)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import Agent, Harness, Message, default_router

# Safe path: guarded run first, then chunked final text.
h = Harness()
agent = Agent("edith", capabilities={"chat", "tools"})
for chunk in h.run_stream(agent, "calc: (12+8)*3"):
    print(chunk.text, end="|", flush=True)
print()

# Incremental path: raw provider chunks via the router.
for chunk in default_router().stream([Message("user", "hello harness")]):
    print(chunk.text, end="|", flush=True)
print()
