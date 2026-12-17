# Cookbook

Short, runnable recipes. Every snippet here is exercised offline by
[`examples/cookbook.py`](../examples/cookbook.py) — no API key needed:

```bash
python examples/cookbook.py
```

## 1. Pick a tool-call protocol per agent

`Agent(tool_protocol=...)` accepts `auto` (default), `native`, `json`, `text`.
All shapes normalise to the same `ToolCall`, and the same allowlist and
approval gates apply whichever the model used:

```python
from edith_harness import parse_tool_calls
parse_tool_calls('TOOL:calculator {"expression": "6*7"}')                 # text
parse_tool_calls('{"tool": "calculator", "arguments": {"expression": "6*7"}}')  # json
parse_tool_calls('{"tool_calls": [{"function": {"name": "calculator",'
                 ' "arguments": "{\\"expression\\": \\"6*7\\"}"}}]}')      # native-ish
```

Use `native` when the provider supports structured `tool_calls` (schemas are
sent for you), `json`/`text` for small local models that only follow prompts,
`auto` when you don't know. Malformed calls come back with `error` set instead
of raising, so the model gets a chance to fix its own output. See
[protocol.md](protocol.md).

## 2. Stream an answer safely

`Harness.run_stream()` runs the full guarded loop first, then yields the
redacted final text in chunks — a secret can never leak split across chunks:

```python
from edith_harness import Agent, Harness
h = Harness()
agent = Agent("edith", capabilities={"chat", "tools"})
for chunk in h.run_stream(agent, "calc: 6*7"):
    print(chunk.text, end="", flush=True)
```

For truly incremental raw model text use `Router.stream()` /
`provider.complete(..., on_token=callback)`; that path is unredacted by
design, so pipe it through `redact_stream()` before showing it to anyone.
See [streaming.md](streaming.md).

## 3. Embeddings-free memory (BM25)

No embedding model, no vector DB: BM25 ranking over text + tags, with time
decay and TTL. `retrieval="bm25"` is purely lexical; `"hybrid"` (default)
fuses BM25 with hash-vector dense scores:

```python
from edith_harness import MemoryStore
mem = MemoryStore("memory.jsonl", retrieval="bm25")   # omit path = in-memory
mem.add("Falcon launch ships after exams", tags=["launch"])
mem.search("when does Falcon launch ship")            # -> the Falcon item
mem.search_scored("Falcon")                           # -> [(score, item), ...]
```

## 4. Track cost per provider, survive flaky models

The router retries transient failures with exponential backoff + jitter,
falls back down the ranked chain, opens a circuit breaker per model
(half-open probe after cooldown, cooldown doubling on probe failure), and
ledgers every attempt:

```python
summary = router.costs.summary()
summary["total_cost_usd"]     # all providers
summary["by_provider"]        # {provider: calls/failures/tokens/cost_usd}
summary["by_model"]           # per-model rows incl. latency
```

Pair with `Budget(max_cost_usd=...)` on the harness to hard-stop a run
mid-loop when spend crosses your cap.

## 5. Point at a real (or local) model without SSRF risk

```python
import os
from edith_harness import ModelCard, OpenAICompatProvider, Router
provider = OpenAICompatProvider("https://api.openai.com/v1", "OPENAI_API_KEY")
router = Router([ModelCard("gpt-4o-mini", provider,
                           {"chat", "tools", "reasoning"},
                           cost_per_1k_usd=0.0006, latency_ms=1200,
                           reliability=0.99, context_tokens=128000)])
```

Endpoints pass an SSRF guard: https only, no credentials in the URL, no
private/loopback/link-local or cloud-metadata hosts, redirects refused.
A local server (Ollama, LM Studio) is an explicit opt-in:
`OpenAICompatProvider("http://localhost:11434/v1", allow_private=True)`.
Keys come from the environment only, never from code.

## 6. Add your own tool

```python
from edith_harness import builtin_registry
reg = builtin_registry(sandbox_root=".")
@reg.tool("word_count", "Count words", {"text": {"type": "string", "required": True}})
def word_count(text): return len(text.split())
```

Schema validation, permission tiers (`read`/`write`/`dangerous`), timeouts
and an audit log come with the registry. Dangerous tools and
spend/send/post/delete actions always need explicit human approval — the
model cannot approve itself.
