"""Run: python examples/demo.py  (from repo root, no keys needed)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import Agent, Harness, Orchestrator, Step

h = Harness()
h.memory.add("User prefers short, direct answers with verified numbers.", tags=["prefs"])
agent = Agent("edith", capabilities={"chat", "tools", "reasoning"})
out = Orchestrator(h).run([
    Step("calc", agent, "calc: 45+50"),
    Step("final", agent, "report the score target from {calc}", depends_on=["calc"]),
], checkpoint="demo-checkpoint.json")
print(out)
