"""Run: python examples/eval_dataset_example.py  (offline, no keys)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import Agent, Harness, builtin_datasets, run_dataset

agent = Agent("edith", capabilities={"chat", "tools"})
for name, cases in builtin_datasets().items():
    report = run_dataset(name, lambda: Harness(), agent)
    print(f"{name}: {report['passed']}/{report['total']} passed "
          f"({len(cases)} cases, pass_rate={report['pass_rate']})")
