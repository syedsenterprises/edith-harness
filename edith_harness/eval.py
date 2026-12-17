"""Eval runner: assertions over agent answers + regression comparison."""
from __future__ import annotations
import re, time
from dataclasses import dataclass, field
from .agents import Agent, Harness
from .core import Budget

@dataclass
class Case:
    name: str
    input: str
    contains: list[str] = field(default_factory=list)
    not_contains: list[str] = field(default_factory=list)
    regex: str | None = None
    max_seconds: float = 30.0

def run_eval(harness_factory, agent: Agent, cases: list[Case]) -> dict:
    results = []
    for case in cases:
        h: Harness = harness_factory()
        t0 = time.time(); failures = []
        try:
            out = h.run(agent, case.input, remember=False).text
        except Exception as e:
            out, failures = "", [f"error: {e}"]
        secs = time.time() - t0
        low = out.lower()
        for needle in case.contains:
            if needle.lower() not in low: failures.append(f"missing '{needle}'")
        for needle in case.not_contains:
            if needle.lower() in low: failures.append(f"forbidden '{needle}' present")
        if case.regex and not re.search(case.regex, out, re.S):
            failures.append(f"regex /{case.regex}/ not matched")
        if secs > case.max_seconds: failures.append(f"slow {secs:.2f}s > {case.max_seconds}s")
        results.append({"case": case.name, "pass": not failures,
                        "failures": failures, "seconds": round(secs, 3), "output": out[:300]})
    passed = sum(r["pass"] for r in results)
    return {"total": len(results), "passed": passed,
            "pass_rate": round(passed / len(results), 4) if results else 0.0,
            "results": results}

def compare(baseline: dict, current: dict) -> dict:
    base = {r["case"]: r["pass"] for r in baseline["results"]}
    regressions = [r["case"] for r in current["results"] if base.get(r["case"]) and not r["pass"]]
    fixes = [r["case"] for r in current["results"] if not base.get(r["case"], True) and r["pass"]]
    return {"pass_rate_delta": round(current["pass_rate"] - baseline["pass_rate"], 4),
            "regressions": regressions, "fixes": fixes,
            "verdict": "REGRESSION" if regressions else "OK"}
