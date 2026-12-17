"""Offline performance smoke benchmarks. No network, no keys.

    python benchmarks/bench.py

Prints wall-clock per workload; exits non-zero if a sanity check fails.
Numbers are machine-dependent -- compare before/after on the same box.
"""
import sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import (Agent, Harness, MemoryStore, ModelCard, Orchestrator,
                           Router, RuleProvider, Step, builtin_registry)


def bench(name, fn, check):
    t0 = time.perf_counter(); out = fn(); dt = time.perf_counter() - t0
    assert check(out), f"{name}: sanity check failed"
    print(f"{name:<42} {dt*1000:9.1f} ms")
    return dt


def main():
    m = MemoryStore()
    for i in range(5000):
        m.add(f"note {i} falcon launch exam maths agent router topic{i % 50}")
    bench("memory add x5000 (setup, in-memory)", lambda: len(m), lambda n: n == 5000)
    bench("memory search x100 over 5000 docs",
          lambda: [m.search("falcon launch exam", k=5) for _ in range(100)],
          lambda r: all(len(x) == 5 for x in r))

    p = RuleProvider([("hi", "hello")])
    router = Router([ModelCard(f"m{i}", p, {"chat", "tools"},
                               cost_per_1k_usd=i / 1000, latency_ms=i * 10,
                               reliability=0.9 + (i % 10) / 100) for i in range(100)])
    bench("router rank x1000 over 100 models",
          lambda: [router.rank({"chat", "tools"}) for _ in range(1000)],
          lambda r: all(len(x) == 100 for x in r))

    reg = builtin_registry(tempfile.mkdtemp())
    bench("calculator x2000",
          lambda: [reg.call("calculator", {"expression": "(12+8)*3-4/2"})
                   for _ in range(2000)],
          lambda r: all(x == 58.0 for x in r))

    agent = Agent("edith", capabilities={"chat", "tools"})
    steps = [Step(f"s{i}", agent, f"calc: {i}+{i}") for i in range(20)]
    bench("orchestrator 20 parallel steps",
          lambda: Orchestrator(Harness(), max_workers=4).run(steps),
          lambda r: len(r) == 20)
    print("all sanity checks passed")


if __name__ == "__main__":
    main()
