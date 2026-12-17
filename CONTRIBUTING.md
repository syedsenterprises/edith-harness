# Contributing

Stdlib only — no runtime dependencies, ever. Python 3.10+.

```bash
python -m unittest discover -s tests -v   # all tests, offline
python -m edith_harness.cli demo
python -m edith_harness.cli eval --dataset safety
python benchmarks/bench.py
python examples/research_agent.py   # + code_review.py, support_triage.py
python -m edith_harness.cli eval --dataset smoke --html /tmp/report.html
```

Rules: smallest complete change; new logic ships with a test (edge and
security cases included); never weaken a guardrail to make a test pass;
no invented scores or results — report only what you ran. CI runs the
suite on Python 3.10–3.13 plus CLI/example smoke checks.

Guardrail changes need both a positive test (pattern caught) and a
false-positive test (benign text untouched). Dashboard/report output
must escape model-influenced text. Version bumps update
`pyproject.toml`, `edith_harness/__init__.py`, and `CHANGELOG.md`
together.
