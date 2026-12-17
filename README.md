# E.D.I.T.H Harness

A clean-room, stdlib-only Python multi-agent harness — no dependencies, no API
key needed to run the demo and tests. Built by Syeds Enterprises.

Most toy harnesses are one prompt + one model + a tool list. This one adds the
parts that matter in production:

| Layer | What you get |
|---|---|
| **Router** | Scores models by capability, cost, latency, reliability (`cheap`/`fast`/`quality`/`balanced`); ranked **fallback chain**; **circuit breaker** per model |
| **Agents** | Role, capability requirements, tool allowlist, routing preference per agent |
| **Orchestrator** | **DAG** of steps, parallel where independent, `{step}` templating, retries with backoff, **checkpoint/resume** so crashed runs don't restart |
| **Tools** | Schema validation, permission tiers (`read`/`write`/`dangerous`), per-tool timeout, audit log, sandboxed file access, AST-safe calculator |
| **Memory** | Episodic JSONL store, TF-IDF retrieval, tags, TTL expiry, extractive compaction for working memory |
| **Guardrails** | Secret/card redaction in *and* out, prompt-injection flagging (treated as data, not orders), approval gates: spend/send/post/delete never run without explicit human approval; some actions denied outright |
| **Budget** | Token / cost / step caps per run, enforced mid-loop |
| **Eval** | Assertion cases (contains / not-contains / regex / latency), pass rate, **regression comparison** against a baseline |
| **Trace** | Every model/tool/guardrail event logged per run |

## Quick start

```bash
python -m edith_harness.cli demo     # DAG + tools + memory, offline
python -m edith_harness.cli eval     # eval suite
python -m edith_harness.cli route    # model ranking
python -m edith_harness.cli ask "calc: 6*7"
python -m edith_harness.cli team "add a health-check endpoint"        # full 7-role pipeline
python -m edith_harness.cli team --quick --out report.md "fix the parser"
python -m unittest discover -s tests -v
```

## Dev team

Seven specialist roles — **architect → coder → reviewer / tester / security**
(parallel) **→ devops → docs** — run as a gated DAG pipeline. A deterministic
security gate scans the coder output (eval/exec, shell, unsafe deserialisation,
hardcoded secrets, TLS-off, destructive SQL); verdict is `NEEDS_WORK` on any
finding, else `READY_FOR_HUMAN_REVIEW`. The team never merges or deploys
itself — a human decides.

```python
from edith_harness import DevTeam
report = DevTeam().run("add rate limiting to the API")   # quick=True for 3 roles
print(report.verdict); print(report.to_markdown())
```

## Use it

```python
from edith_harness import Agent, Harness, Orchestrator, Step

h = Harness()
h.memory.add("Launch codename is Falcon.", tags=["launch"])
agent = Agent("edith", capabilities={"chat", "tools", "reasoning"})
out = Orchestrator(h).run([
    Step("math", agent, "calc: (12+8)*3"),
    Step("report", agent, "summarise {math}", depends_on=["math"]),
], checkpoint="run.json")
print(out)
```

## Real models

Plug any OpenAI-compatible endpoint in as a provider; keys come from the
environment only, never from code:

```python
import os
from edith_harness import ModelCard, OpenAICompatProvider, Router, Harness
provider = OpenAICompatProvider("https://api.openai.com/v1", "OPENAI_API_KEY")
router = Router([ModelCard("gpt-4o-mini", provider,
                           {"chat", "tools", "reasoning"}, cost_per_1k_usd=0.0006,
                           latency_ms=1200, reliability=0.99, context_tokens=128000)])
h = Harness(router=router)
```

Add cheaper/faster models to the same router and the fallback chain +
circuit breaker handle outages and cost caps automatically.

## Custom tools

```python
from edith_harness import builtin_registry
reg = builtin_registry(sandbox_root=".")
@reg.tool("word_count", "Count words", {"text": {"type": "string", "required": True}})
def word_count(text): return len(text.split())
```

## Design rules

- **Honest by default** — evals measure, traces show, budgets enforce; no
  invented scores.
- **Human approval for irreversible actions** — spending, sending, posting,
  deleting. The model cannot approve itself.
- **Zero dependencies** — Python 3.10+ standard library only; runs anywhere,
  including a phone-grade machine.

MIT licensed. Clean-room implementation; not affiliated with any model vendor.
