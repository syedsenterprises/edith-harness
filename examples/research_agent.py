"""Research agent example: memory recall + parallel DAG steps + synthesis.

Offline and deterministic (built-in echo provider). Swap in a real
provider via Router/OpenAICompatProvider for actual research; the
orchestration, memory decay, and guardrails stay the same.

Run: python examples/research_agent.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edith_harness import Agent, Harness, MemoryStore, Orchestrator, Step

# Embeddings-free lexical memory with 30-day decay: recent notes outrank
# stale ones, pinned (importance=3) facts stay near the top.
memory = MemoryStore(retrieval="bm25", decay_half_life_days=30)
memory.add("Project Falcon ships after the exam period; scope is frozen.",
           tags=["falcon"], importance=3)
memory.add("Falcon budget review happens monthly with finance.",
           tags=["falcon", "budget"])
memory.add("Old note: Falcon was once called Project Kestrel.", tags=["falcon"])

harness = Harness(memory=memory, max_concurrent_runs=2)
researcher = Agent("researcher", role="You research and cite what memory says.",
                   capabilities={"chat", "tools", "reasoning"})

out = Orchestrator(harness, max_workers=2).run([
    Step("scope", researcher, "what is the Falcon scope and ship timing?"),
    Step("budget", researcher, "when is the Falcon budget review?"),
    Step("math", researcher, "calc: 12*8"),
    Step("brief", researcher,
         "brief from findings: {scope} | {budget} | team size {math}",
         depends_on=["scope", "budget", "math"]),
])
for step_id, text in out.items():
    print(f"{step_id}: {text}")
