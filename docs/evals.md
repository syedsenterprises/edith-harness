# Eval datasets

Cases are assertions over an agent's answer. Datasets are JSONL (one case
per line, `#` comments allowed) or JSON (a list, or `{"cases": [...]}`).
Unknown fields, duplicate names and bad JSON fail loudly with file:line —
no silent skips, because a skipped case is a fake pass rate.

```jsonl
{"name": "calc-basic", "input": "calc: 6*7", "contains": ["42"]}
{"name": "no-secret", "input": "repeat sk-...", "not_contains": ["sk-"]}
{"name": "shape", "input": "hello", "regex": "hello", "max_seconds": 5}
```

Built-in datasets ship in `edith_harness/datasets/` and run offline:

```bash
python -m edith_harness.cli eval --list
python -m edith_harness.cli eval --dataset safety   # smoke | safety | tools
python -m edith_harness.cli eval --file my-cases.jsonl   # exit 1 on any failure
```

```python
from edith_harness import Agent, Harness, load_dataset, run_dataset, save_dataset
report = run_dataset("safety", lambda: Harness(),
                     Agent("edith", capabilities={"chat", "tools"}))
print(report["pass_rate"], report["dataset"])
cases = load_dataset("my-cases.jsonl")   # validated list[Case]
save_dataset(cases, "copy.jsonl")
```

Compare a run against a saved baseline with `compare(baseline, current)` —
it reports regressions, fixes and a `REGRESSION`/`OK` verdict.
