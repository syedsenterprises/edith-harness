"""CLI: python -m edith_harness.cli demo|ask|route|eval"""
from __future__ import annotations
import json, sys
from .agents import Agent, Harness, Orchestrator, Step
from .eval import Case, run_eval
from .memory import MemoryStore
from .router import default_router

def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "demo"
    agent = Agent("edith", capabilities={"chat", "tools"})
    if cmd == "ask":
        task = " ".join(argv[1:]) or "hello"
        r = Harness(memory=MemoryStore("edith-memory.jsonl")).run(agent, task)
        print(r.text); print(json.dumps(r.trace.summary()))
    elif cmd == "route":
        router = default_router()
        for m in router.rank({"chat", "reasoning"}):
            print(m.name, sorted(m.capabilities), f"${m.cost_per_1k_usd}/1k", f"{m.latency_ms}ms")
    elif cmd == "eval":
        cases = [Case("calc", "calc: 6*7", contains=["42"]),
                 Case("echo", "hello harness", contains=["hello"])]
        print(json.dumps(run_eval(lambda: Harness(), agent, cases), indent=1))
    elif cmd == "demo":
        h = Harness()
        h.memory.add("The launch codename is Falcon and it ships after exams.", tags=["launch"])
        orch = Orchestrator(h)
        out = orch.run([
            Step("math", agent, "calc: (12+8)*3"),
            Step("recall", agent, "what is the launch codename Falcon?"),
            Step("report", agent, "summarise: {math} and {recall}", depends_on=["math", "recall"]),
        ])
        for k, v in out.items(): print(f"{k}: {v}")
        print("audit:", h.tools.audit)
    else:
        print(__doc__); return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
