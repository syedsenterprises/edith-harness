"""Cookbook recipes, all offline. Run: python examples/cookbook.py
Companion prose: docs/cookbook.md"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import (Agent, GuardrailBlocked, Harness, MemoryStore,
                           ModelCard, OpenAICompatProvider, Router,
                           RuleProvider, parse_tool_calls, validate_endpoint)

# 1. Tool-call protocols: text, JSON and native shapes normalise the same.
for text in ('TOOL:calculator {"expression": "6*7"}',
             '{"tool": "calculator", "arguments": {"expression": "6*7"}}',
             '{"tool_calls": [{"function": {"name": "calculator",'
             ' "arguments": "{\\"expression\\": \\"6*7\\"}"}}]}'):
    call = parse_tool_calls(text)[0]
    assert (call.name, call.arguments) == ("calculator", {"expression": "6*7"}), call
print("1. protocols ok")

# 2. Per-agent protocol + streaming callback (safe, redacted chunks).
json_model = RuleProvider([("calc", '{"tool": "calculator",'
                            ' "arguments": {"expression": "6*7"}}')])
h = Harness(router=Router([ModelCard("json-1", json_model, {"chat", "tools"})]))
agent = Agent("edith", capabilities={"chat", "tools"}, tool_protocol="json")
chunks = []
for chunk in h.run_stream(agent, "calc: 6*7"):
    chunks.append(chunk.text)
assert "42" in "".join(chunks)
print("2. json protocol + run_stream ok:", "".join(chunks))

# 3. Embeddings-free BM25 memory.
mem = MemoryStore(retrieval="bm25")
mem.add("Falcon launch ships after exams", tags=["launch"])
mem.add("Cats sleep all day")
assert mem.search("when does Falcon launch ship")[0]["text"].startswith("Falcon")
print("3. bm25 memory ok")

# 4. Cost tracking per provider/model + fallback with retries.
flaky_calls = {"n": 0}
class Flaky:
    name = "flaky"
    def complete(self, messages, model="flaky-1", **kw):
        flaky_calls["n"] += 1
        if flaky_calls["n"] < 3:
            raise ConnectionError("transient")
        from edith_harness import Response
        return Response("recovered", model, 100, 0.0, 1.0, self.name)
router = Router([ModelCard("flaky-1", Flaky(), {"chat"}, cost_per_1k_usd=0.002,
                           latency_ms=1, reliability=0.99)],
                retries=3, backoff_s=0.001, sleep=lambda s: None)
from edith_harness import Message
assert router.complete([Message("user", "hi")]).text == "recovered"
summary = router.costs.summary()
assert summary["by_provider"]["flaky"]["failures"] == 2
assert summary["total_cost_usd"] == 0.0002
print("4. retry + cost ledger ok:", summary["by_provider"])

# 5. SSRF guard: public endpoints must be https and non-private;
#    a local model server is an explicit opt-in.
for bad in ("http://169.254.169.254/latest/meta-data", "https://10.0.0.1/v1",
            "file:///etc/passwd", "https://user:pw@api.example.com/v1"):
    try:
        validate_endpoint(bad)
        raise AssertionError(f"should have blocked {bad}")
    except GuardrailBlocked:
        pass
local = OpenAICompatProvider("http://localhost:11434/v1", allow_private=True)
print("5. ssrf guard ok; local endpoint allowed only with allow_private:", local.base_url)
print("cookbook: all recipes passed")
