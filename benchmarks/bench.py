"""Offline benchmark suite. No network, no keys.

    python benchmarks/bench.py                # human table
    python benchmarks/bench.py --json         # machine-readable
    python benchmarks/bench.py --quick        # smaller workloads (CI)
    python benchmarks/bench.py --save-baseline base.json
    python benchmarks/bench.py --baseline base.json   # fail if >25% slower

Two kinds of numbers, kept separate and labelled:
- latency (median/p95 over repeats) — machine-dependent, compare same-box
- retrieval quality (recall@5 on a labelled synthetic set) — deterministic;
  queries use morphological variants ("authenticating" vs "authentication")
  where lexical BM25 misses and dense/hybrid should not.
Exits non-zero if a sanity check or the baseline regression gate fails.
"""
import argparse, json, statistics, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import (Agent, Harness, MemoryStore, ModelCard, Orchestrator,
                           Plugin, PluginRegistry, Router, RuleProvider, Step,
                           StreamChunk, builtin_registry, parse_tool_calls)
from edith_harness.streaming import redact_stream

RESULTS = []


def bench(name, fn, check, repeats=5):
    times, out = [], None
    for _ in range(repeats):
        t0 = time.perf_counter(); out = fn(); times.append(time.perf_counter() - t0)
    assert check(out), f"{name}: sanity check failed"
    times.sort()
    row = {"name": name, "median_ms": round(statistics.median(times) * 1000, 2),
           "p95_ms": round(times[min(len(times) - 1, int(len(times) * 0.95))] * 1000, 2)}
    RESULTS.append(row)
    return row


LABELLED = [
    ("Authentication tokens expire after one hour", "authenticating token expiry"),
    ("Rate limiting protects the public API", "ratelimit protection"),
    ("Database migrations run before deployment", "migrating databases deploy"),
    ("The launch codename is Falcon", "falcon launch"),
    ("Calculator evaluates arithmetic expressions", "calculating arithmetic"),
    ("Memory retrieval ranks relevant notes", "retrieving memories relevance"),
    ("Streaming chunks arrive incrementally", "streamed incremental chunks"),
    ("Plugin installation is atomic", "installing plugins atomically"),
    ("Circuit breakers stop cascading failures", "breaker cascade failure"),
    ("Guardrails redact secrets from output", "redacting secret outputs"),
]
FILLER = ["cooking rice needs water", "the train leaves at noon",
          "photosynthesis converts sunlight", "guitar strings need tuning"]


def retrieval_quality():
    m = MemoryStore()
    for doc, _ in LABELLED:
        m.add(doc)
    for i, doc in enumerate(FILLER * 10):
        m.add(f"{doc} variant{i}")
    quality = {}
    for mode in ("bm25", "dense", "hybrid"):
        hits = sum(1 for doc, q in LABELLED
                   if doc in [d["text"] for d in m.search(q, k=5, mode=mode)])
        quality[mode] = {"recall_at_5": round(hits / len(LABELLED), 3),
                         "hits": hits, "queries": len(LABELLED)}
    return quality


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--save-baseline")
    ap.add_argument("--baseline")
    args = ap.parse_args(argv)
    scale = 5 if args.quick else 1
    n_docs, n_search = 5000 // scale, 100 // scale

    m = MemoryStore()
    for i in range(n_docs):
        m.add(f"note {i} falcon launch exam maths agent router topic{i % 50}")
    bench(f"memory search x{n_search} hybrid over {n_docs} docs",
          lambda: [m.search("falcon launch exam", k=5) for _ in range(n_search)],
          lambda r: all(len(x) == 5 for x in r))
    bench(f"memory search x{n_search} bm25 over {n_docs} docs",
          lambda: [m.search("falcon launch exam", k=5, mode="bm25")
                   for _ in range(n_search)],
          lambda r: all(len(x) == 5 for x in r))

    p = RuleProvider([("hi", "hello")])
    router = Router([ModelCard(f"m{i}", p, {"chat", "tools"},
                               cost_per_1k_usd=i / 1000, latency_ms=i * 10,
                               reliability=0.9 + (i % 10) / 100) for i in range(100)])
    bench(f"router rank x{1000//scale} over 100 models",
          lambda: [router.rank({"chat", "tools"}) for _ in range(1000 // scale)],
          lambda r: all(len(x) == 100 for x in r))

    reg = builtin_registry(tempfile.mkdtemp())
    bench(f"calculator x{2000//scale}",
          lambda: [reg.call("calculator", {"expression": "(12+8)*3-4/2"})
                   for _ in range(2000 // scale)],
          lambda r: all(x == 58.0 for x in r))

    native = json.dumps({"tool_calls": [
        {"id": "c1", "function": {"name": "calculator",
         "arguments": json.dumps({"expression": "6*7"})}}]})
    bench(f"native tool-call parse x{5000//scale}",
          lambda: [parse_tool_calls(native, "native") for _ in range(5000 // scale)],
          lambda r: all(len(x) == 1 and x[0].name == "calculator" for x in r))

    secret_text = ("word " * 200) + "sk-" + "a" * 24 + " " + ("tail " * 200)
    chunks = [StreamChunk(secret_text[i:i + 16])
              for i in range(0, len(secret_text), 16)]
    bench(f"redact_stream 2k chars in 16-char chunks x{50//scale}",
          lambda: ["".join(c.text for c in redact_stream(iter(chunks)))
                   for _ in range(50 // scale)],
          lambda r: all("[REDACTED_KEY]" in x and "sk-" not in x for x in r))

    def plugin_install():
        plugins = PluginRegistry()
        for i in range(20):
            plugins.register(Plugin(f"plug-{i}", "1.0.0", register=lambda ctx, i=i:
                                    ctx.tool(f"tool_{i}", "t", {})(lambda: i)))
        return plugins.install_into(builtin_registry(tempfile.mkdtemp()))
    bench("plugin install x20 plugins", plugin_install,
          lambda r: len(r["tools"]) == 20)

    agent = Agent("edith", capabilities={"chat", "tools"})
    steps = [Step(f"s{i}", agent, f"calc: {i}+{i}") for i in range(20)]
    bench("orchestrator 20 parallel steps (native tools)",
          lambda: Orchestrator(Harness(), max_workers=4).run(steps),
          lambda r: len(r) == 20, repeats=3)

    quality = retrieval_quality()
    report = {"latency": RESULTS, "retrieval_quality": quality}
    if args.save_baseline:
        Path(args.save_baseline).write_text(json.dumps(report, indent=1))
    if args.json:
        print(json.dumps(report, indent=1))
    else:
        for row in RESULTS:
            print(f"{row['name']:<52} median {row['median_ms']:9.2f} ms  "
                  f"p95 {row['p95_ms']:9.2f} ms")
        for mode, q in quality.items():
            print(f"retrieval recall@5 {mode:<8} {q['recall_at_5']:.3f} "
                  f"({q['hits']}/{q['queries']})")
    if args.baseline:
        base = {r["name"]: r["median_ms"]
                for r in json.loads(Path(args.baseline).read_text())["latency"]}
        regressions = [f"{r['name']}: {base[r['name']]} -> {r['median_ms']} ms"
                       for r in RESULTS if r["name"] in base
                       and r["median_ms"] > base[r["name"]] * 1.25 + 1.0]
        if regressions:
            print("REGRESSIONS (>25% slower):", *regressions, sep="\n  ")
            return 1
    print("all sanity checks passed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
