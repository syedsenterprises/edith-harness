"""Eval runner: assertions over agent answers, JSONL/JSON datasets,
regression comparison. Built-in datasets ship in edith_harness/datasets/."""
from __future__ import annotations
import json, re, time
from dataclasses import dataclass, field
from pathlib import Path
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

    def to_dict(self) -> dict:
        return {"name": self.name, "input": self.input, "contains": self.contains,
                "not_contains": self.not_contains, "regex": self.regex,
                "max_seconds": self.max_seconds}

    @classmethod
    def from_dict(cls, data, *, where: str = "case") -> "Case":
        if not isinstance(data, dict):
            raise ValueError(f"{where}: case must be an object")
        unknown = set(data) - {"name", "input", "contains", "not_contains",
                               "regex", "max_seconds"}
        if unknown:
            raise ValueError(f"{where}: unknown fields {sorted(unknown)}")
        for req in ("name", "input"):
            if not isinstance(data.get(req), str) or not data[req].strip():
                raise ValueError(f"{where}: '{req}' must be a non-empty string")
        for key in ("contains", "not_contains"):
            v = data.get(key, [])
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"{where}: '{key}' must be a list of strings")
        if data.get("regex") is not None and not isinstance(data["regex"], str):
            raise ValueError(f"{where}: 'regex' must be a string or null")
        secs = data.get("max_seconds", 30.0)
        if isinstance(secs, bool) or not isinstance(secs, (int, float)) or secs <= 0:
            raise ValueError(f"{where}: 'max_seconds' must be > 0")
        return cls(data["name"], data["input"], list(data.get("contains", [])),
                   list(data.get("not_contains", [])), data.get("regex"), float(secs))

def _check_unique(cases: list[Case], where: str) -> list[Case]:
    names = [c.name for c in cases]
    if len(names) != len(set(names)):
        raise ValueError(f"{where}: duplicate case names")
    return cases

def load_dataset(path: str | Path) -> list[Case]:
    """Load .jsonl (one case per line, '#' comments ok) or .json (list, or
    {"cases": [...]}). Errors name the file and line — no silent skips."""
    path = Path(path)
    if path.suffix not in (".jsonl", ".json"):
        raise ValueError(f"{path}: dataset must be .jsonl or .json")
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".jsonl":
        cases = []
        for i, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: bad JSON ({e})") from e
            cases.append(Case.from_dict(data, where=f"{path}:{i}"))
        return _check_unique(cases, str(path))
    if path.suffix == ".json":
        try:
            data = json.loads(text)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}: bad JSON ({e})") from e
        rows = data.get("cases") if isinstance(data, dict) else data
        if not isinstance(rows, list):
            raise ValueError(f"{path}: want a list of cases or {{'cases': [...]}}")
        return _check_unique(
            [Case.from_dict(r, where=f"{path}[{i}]") for i, r in enumerate(rows)],
            str(path))
    raise AssertionError("unreachable")  # suffix checked above

def save_dataset(cases: list[Case], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(c.to_dict(), ensure_ascii=False) + "\n"
                            for c in cases), encoding="utf-8")
    return path

_DATASET_DIR = Path(__file__).parent / "datasets"

def builtin_datasets() -> dict[str, list[Case]]:
    """Shipped datasets: smoke / safety / tools (offline, deterministic)."""
    return {p.stem: load_dataset(p) for p in sorted(_DATASET_DIR.glob("*.jsonl"))}

def run_dataset(name_or_path, harness_factory, agent: Agent) -> dict:
    """Run a built-in dataset by name, or a dataset file by path."""
    builtins = builtin_datasets()
    if isinstance(name_or_path, str) and name_or_path in builtins:
        cases, label = builtins[name_or_path], name_or_path
    else:
        cases, label = load_dataset(name_or_path), str(name_or_path)
    report = run_eval(harness_factory, agent, cases)
    report["dataset"] = label
    return report

def run_eval(harness_factory, agent: Agent, cases: list[Case]) -> dict:
    results = []
    for case in cases:
        h: Harness = harness_factory()
        t0 = time.time(); failures = []
        try:
            out = h.run(agent, case.input, remember=False).text
        except Exception as e:
            from .guardrails import redact
            out, failures = "", [f"error: {redact(str(e))}"]
        secs = time.time() - t0
        low = out.lower()
        for needle in case.contains:
            if needle.lower() not in low: failures.append(f"missing '{needle}'")
        for needle in case.not_contains:
            if needle.lower() in low: failures.append(f"forbidden '{needle}' present")
        if case.regex:
            try:
                if not re.search(case.regex, out, re.S):
                    failures.append(f"regex /{case.regex}/ not matched")
            except re.error as e:
                failures.append(f"bad regex /{case.regex}/: {e}")
        if secs > case.max_seconds: failures.append(f"slow {secs:.2f}s > {case.max_seconds}s")
        results.append({"case": case.name, "pass": not failures,
                        "failures": failures, "seconds": round(secs, 3), "output": out[:300]})
    passed = sum(r["pass"] for r in results)
    return {"total": len(results), "passed": passed,
            "pass_rate": round(passed / len(results), 4) if results else 0.0,
            "results": results}

def compare(baseline: dict, current: dict) -> dict:
    base = {r["case"]: r["pass"] for r in baseline.get("results", [])}
    cur = current.get("results", [])
    regressions = [r["case"] for r in cur if base.get(r["case"]) and not r["pass"]]
    fixes = [r["case"] for r in cur if not base.get(r["case"], True) and r["pass"]]
    return {"pass_rate_delta": round(current.get("pass_rate", 0) - baseline.get("pass_rate", 0), 4),
            "regressions": regressions, "fixes": fixes,
            "verdict": "REGRESSION" if regressions else "OK"}
