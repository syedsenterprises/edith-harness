"""Eval runner: assertions over agent answers, JSONL/JSON datasets,
regression comparison, self-contained HTML dashboard report.
Built-in datasets ship in edith_harness/datasets/."""
from __future__ import annotations
import html, json, re, time
from concurrent.futures import ThreadPoolExecutor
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
            except (json.JSONDecodeError, RecursionError) as e:
                raise ValueError(f"{path}:{i}: bad JSON ({e})") from e
            cases.append(Case.from_dict(data, where=f"{path}:{i}"))
        return _check_unique(cases, str(path))
    if path.suffix == ".json":
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, RecursionError) as e:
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

def run_dataset(name_or_path, harness_factory, agent: Agent, *,
                max_workers: int = 1) -> dict:
    """Run a built-in dataset by name, or a dataset file by path."""
    builtins = builtin_datasets()
    if isinstance(name_or_path, str) and name_or_path in builtins:
        cases, label = builtins[name_or_path], name_or_path
    else:
        cases, label = load_dataset(name_or_path), str(name_or_path)
    report = run_eval(harness_factory, agent, cases, max_workers=max_workers)
    report["dataset"] = label
    return report

def _run_case(harness_factory, agent: Agent, case: Case) -> dict:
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
    return {"case": case.name, "pass": not failures,
            "failures": failures, "seconds": round(secs, 3), "output": out[:300]}

def run_eval(harness_factory, agent: Agent, cases: list[Case], *,
             max_workers: int = 1) -> dict:
    """Run cases; max_workers>1 runs them concurrently (bounded), results
    stay in case order. Each case gets a fresh harness from the factory,
    so concurrent cases must not share mutable harness state."""
    if isinstance(max_workers, bool) or not isinstance(max_workers, int) \
            or max_workers < 1:
        raise ValueError("max_workers must be an int >= 1")
    if max_workers == 1 or len(cases) <= 1:
        results = [_run_case(harness_factory, agent, c) for c in cases]
    else:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            results = list(ex.map(
                lambda c: _run_case(harness_factory, agent, c), cases))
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

def report_html(report: dict, *, title: str = "E.D.I.T.H Harness — Eval Report",
                baseline: dict | None = None) -> str:
    """Self-contained HTML dashboard for a run_eval() report: no external
    assets, no scripts, every value HTML-escaped (case names/outputs are
    model-influenced text and must not inject markup into the report)."""
    results = report.get("results", []) if isinstance(report, dict) else []
    total = int(report.get("total", len(results))) if isinstance(report, dict) else 0
    passed = int(report.get("passed", sum(1 for r in results if r.get("pass")))) \
        if isinstance(report, dict) else 0
    rate = float(report.get("pass_rate", 0.0)) if isinstance(report, dict) else 0.0
    pct = max(0.0, min(100.0, rate * 100))
    dataset = report.get("dataset") if isinstance(report, dict) else None
    rows = []
    for r in results:
        ok = bool(r.get("pass"))
        failures = "; ".join(str(f) for f in r.get("failures", [])) or "—"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(r.get('case', '?')))}</td>"
            f"<td class=\"{'pass' if ok else 'fail'}\">{'PASS' if ok else 'FAIL'}</td>"
            f"<td>{html.escape(str(r.get('seconds', '')))}</td>"
            f"<td>{html.escape(failures)}</td>"
            f"<td><code>{html.escape(str(r.get('output', ''))[:300])}</code></td>"
            "</tr>")
    comparison = ""
    if baseline is not None:
        cmp_ = compare(baseline, report)
        comparison = (
            "<h2>Regression comparison</h2><p>"
            f"Verdict: <strong>{html.escape(cmp_['verdict'])}</strong> · "
            f"pass-rate delta: {cmp_['pass_rate_delta']:+.4f} · "
            f"regressions: {html.escape(', '.join(cmp_['regressions']) or 'none')} · "
            f"fixes: {html.escape(', '.join(cmp_['fixes']) or 'none')}</p>")
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;margin:2rem auto;max-width:960px;padding:0 1rem;color:#1a1a1a;background:#fff}}
.cards{{display:flex;gap:1rem;flex-wrap:wrap}}
.card{{border:1px solid #ddd;border-radius:8px;padding:1rem 1.25rem;min-width:130px}}
.card b{{font-size:1.6rem;display:block}}
.bar{{height:14px;background:#eee;border-radius:7px;overflow:hidden;margin:1rem 0}}
.bar i{{display:block;height:100%;width:{pct:.1f}%;background:{'#1a7f37' if pct == 100 else '#d97706' if pct >= 50 else '#b91c1c'}}}
table{{border-collapse:collapse;width:100%;font-size:.9rem}}
th,td{{border:1px solid #ddd;padding:.45rem .6rem;text-align:left;vertical-align:top}}
.pass{{color:#1a7f37;font-weight:700}} .fail{{color:#b91c1c;font-weight:700}}
code{{white-space:pre-wrap;word-break:break-word}}
@media (prefers-color-scheme:dark){{body{{background:#111;color:#eee}}th,td,.card{{border-color:#444}}}}
</style></head><body>
<h1>{html.escape(title)}</h1>
{f'<p>Dataset: <code>{html.escape(str(dataset))}</code></p>' if dataset else ''}
<div class="cards">
<div class="card"><b>{passed}/{total}</b>passed</div>
<div class="card"><b>{pct:.1f}%</b>pass rate</div>
<div class="card"><b>{total - passed}</b>failed</div>
</div>
<div class="bar" role="img" aria-label="pass rate {pct:.1f} percent"><i></i></div>
{comparison}
<table><thead><tr><th>Case</th><th>Result</th><th>Seconds</th><th>Failures</th><th>Output (truncated)</th></tr></thead>
<tbody>{''.join(rows) or '<tr><td colspan="5">No cases.</td></tr>'}</tbody></table>
<p><small>Generated by edith-harness. Scores are exactly what the eval
measured — no invented benchmarks.</small></p>
</body></html>
"""

def write_report_html(report: dict, path: str | Path, **kwargs) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report_html(report, **kwargs), encoding="utf-8")
    return path
