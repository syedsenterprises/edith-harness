# Contributing

Stdlib only — no runtime dependencies, ever. Python 3.10+.

```bash
python -m unittest discover -s tests -v   # all tests, offline
python -m edith_harness.cli demo
python -m edith_harness.cli eval --dataset safety
python benchmarks/bench.py
```

Rules: smallest complete change; new logic ships with a test (edge and
security cases included); never weaken a guardrail to make a test pass;
no invented scores or results — report only what you ran. CI runs the
suite on Python 3.10–3.13 plus CLI/example smoke checks.
