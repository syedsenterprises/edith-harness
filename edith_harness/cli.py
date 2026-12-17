"""CLI: python -m edith_harness.cli <cmd>
  demo | route | plugins
  ask [--stream] [--protocol auto|text|json|native] "task"
  eval [--dataset smoke|safety|tools | --file cases.jsonl | --list]
       [--html report.html] [--workers N]
  team [--quick] [--out FILE] "task" """
from __future__ import annotations
import json, sys
from .agents import Agent, Harness, Orchestrator, Step
from .eval import (Case, builtin_datasets, run_dataset, run_eval,
                   write_report_html)
from .memory import MemoryStore
from .router import default_router
from .team import DevTeam

def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "demo"
    agent = Agent("edith", capabilities={"chat", "tools"})
    if cmd == "ask":
        raw = argv[1:]
        if "--protocol" in raw:
            i = raw.index("--protocol")
            if i + 1 >= len(raw):
                print(__doc__); return 2
            try:
                agent = Agent("edith", capabilities={"chat", "tools"},
                              tool_protocol=raw[i + 1])
            except ValueError as e:
                print(f"ask: {e}"); return 2
            raw = raw[:i] + raw[i + 2:]
        args = [a for a in raw if a != "--stream"]
        task = " ".join(args) or "hello"
        h = Harness(memory=MemoryStore("edith-memory.jsonl"))
        if "--stream" in raw:
            for chunk in h.run_stream(agent, task):
                print(chunk.text, end="", flush=True)
            print()
        else:
            r = h.run(agent, task)
            print(r.text); print(json.dumps(r.trace.summary()))
    elif cmd == "route":
        router = default_router()
        for m in router.rank({"chat", "reasoning"}):
            print(m.name, sorted(m.capabilities), f"${m.cost_per_1k_usd}/1k", f"{m.latency_ms}ms")
    elif cmd == "eval":
        args = argv[1:]
        if "--list" in args:
            for name, cases in builtin_datasets().items():
                print(f"{name}: {len(cases)} cases")
            return 0
        html_out = None
        if "--html" in args:
            i = args.index("--html")
            if i + 1 >= len(args): print(__doc__); return 2
            html_out = args[i + 1]; args = args[:i] + args[i + 2:]
        workers = 1
        if "--workers" in args:
            i = args.index("--workers")
            if i + 1 >= len(args): print(__doc__); return 2
            try: workers = int(args[i + 1])
            except ValueError: print(__doc__); return 2
            args = args[:i] + args[i + 2:]
        try:
            if "--dataset" in args:
                report = run_dataset(args[args.index("--dataset") + 1],
                                     lambda: Harness(), agent,
                                     max_workers=workers)
            elif "--file" in args:
                report = run_dataset(args[args.index("--file") + 1],
                                     lambda: Harness(), agent,
                                     max_workers=workers)
            elif args:
                print(__doc__); return 2
            else:
                cases = [Case("calc", "calc: 6*7", contains=["42"]),
                         Case("echo", "hello harness", contains=["hello"])]
                report = run_eval(lambda: Harness(), agent, cases,
                                  max_workers=workers)
            if html_out:
                write_report_html(report, html_out)
                print(f"[dashboard {html_out}]")
        except (ValueError, IndexError, OSError) as e:
            print(f"eval: {e}"); return 2
        print(json.dumps(report, indent=1))
        return 0 if report["pass_rate"] == 1.0 else 1
    elif cmd == "plugins":
        from .plugins import PluginRegistry
        reg = PluginRegistry()
        try:
            found = reg.discover_entry_points()
        except Exception as e:
            print(f"plugins: {e}"); return 1
        print(json.dumps({"discovered": found, "manifest": reg.manifest()}, indent=1))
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
    elif cmd == "team":
        args = argv[1:]; quick = "--quick" in args; out = None
        if "--out" in args:
            i = args.index("--out")
            if i + 1 >= len(args): print(__doc__); return 2
            out = args[i+1]; args = args[:i] + args[i+2:]
        if any(a.startswith("--") and a != "--quick" for a in args):
            print(__doc__); return 2
        task = " ".join(a for a in args if a != "--quick") or "improve this codebase"
        rep = DevTeam().run(task, quick=quick)
        md = rep.to_markdown(); print(md)
        if out:
            from pathlib import Path; Path(out).write_text(md, encoding="utf-8")
            print(f"\n[saved {out}]")
    else:
        print(__doc__); return 2
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
