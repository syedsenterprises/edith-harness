"""Providers + model router: capability/cost/latency/reliability scoring,
fallback chain, circuit breaker. Offline mock works with zero keys."""
from __future__ import annotations
import json, os, time, urllib.request
from dataclasses import dataclass, field
from .core import Message, est_tokens

@dataclass
class Response:
    text: str
    model: str = ""
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0

class EchoProvider:
    """Deterministic offline provider: answers from context, can emit tool calls
    when the task contains 'calc: <expr>' style directives (demo/testing)."""
    name = "echo"
    def complete(self, messages: list[Message], model: str = "echo-1") -> Response:
        t0 = time.time()
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        tool_result = next((m.content for m in reversed(messages) if m.role == "tool"), "")
        if tool_result:
            text = f"Result: {tool_result}"
        elif user.strip().lower().startswith("calc:"):
            expr = user.split(":", 1)[1].strip()
            text = 'TOOL:calculator {"expression": ' + json.dumps(expr) + "}"
        else:
            ctx = next((m.content for m in messages if m.role == "system"), "")
            hint = ""
            for line in ctx.splitlines():
                if line.startswith("- [") and any(w in line.lower() for w in user.lower().split() if len(w) > 3):
                    hint = f" From memory: {line[2:]}"; break
            text = f"[{model}] {user.strip()}{hint}"
        toks = est_tokens(user) + est_tokens(text)
        return Response(text, model, toks, 0.0, (time.time() - t0) * 1000)

class RuleProvider:
    """Scripted provider for tests/evals: first matching substring rule wins."""
    name = "rule"
    def __init__(self, rules: list[tuple[str, str]], default: str = "I don't know."):
        self.rules, self.default = rules, default
    def complete(self, messages, model="rule-1"):
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        tool_result = next((m.content for m in reversed(messages) if m.role == "tool"), "")
        if tool_result: text = f"Result: {tool_result}"
        else:
            text = next((r for needle, r in self.rules if needle.lower() in user.lower()), self.default)
        return Response(text, model, est_tokens(user) + est_tokens(text), 0.0, 1.0)

class OpenAICompatProvider:
    """Any OpenAI-compatible /chat/completions endpoint. Key from env only."""
    name = "openai-compat"
    def __init__(self, base_url: str, api_key_env: str = "OPENAI_API_KEY", timeout_s: float = 60):
        self.base_url = base_url.rstrip("/"); self.api_key_env = api_key_env; self.timeout_s = timeout_s
    def complete(self, messages, model):
        key = os.environ.get(self.api_key_env, "")
        if not key: raise RuntimeError(f"missing env {self.api_key_env}")
        body = json.dumps({"model": model,
                           "messages": [{"role": m.role if m.role != "tool" else "user",
                                         "content": m.content} for m in messages]}).encode()
        req = urllib.request.Request(self.base_url + "/chat/completions", data=body,
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            data = json.loads(resp.read())
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage", {})
        toks = usage.get("total_tokens") or est_tokens(text)
        return Response(text, model, toks, 0.0, (time.time() - t0) * 1000)

@dataclass
class ModelCard:
    name: str
    provider: object
    capabilities: set = field(default_factory=lambda: {"chat"})
    cost_per_1k_usd: float = 0.0
    latency_ms: float = 500.0
    reliability: float = 0.95      # 0..1
    context_tokens: int = 32000

class CircuitBreaker:
    def __init__(self, fail_threshold: int = 3, cooldown_s: float = 30.0):
        self.fail_threshold, self.cooldown_s = fail_threshold, cooldown_s
        self.failures = 0; self.opened_at: float | None = None
    def allow(self) -> bool:
        if self.opened_at is None: return True
        if time.time() - self.opened_at >= self.cooldown_s:
            self.opened_at = None; self.failures = 0; return True
        return False
    def record(self, ok: bool) -> None:
        if ok: self.failures = 0
        else:
            self.failures += 1
            if self.failures >= self.fail_threshold: self.opened_at = time.time()

class Router:
    """Scores models for a task; returns ranked fallback chain."""
    def __init__(self, models: list[ModelCard]):
        self.models = models
        self.breakers = {m.name: CircuitBreaker() for m in models}

    def rank(self, required: set | None = None, *, max_cost_per_1k: float | None = None,
             prefer: str = "balanced") -> list[ModelCard]:
        required = required or {"chat"}
        candidates = []
        for m in self.models:
            if not required.issubset(m.capabilities): continue
            if max_cost_per_1k is not None and m.cost_per_1k_usd > max_cost_per_1k: continue
            if not self.breakers[m.name].allow(): continue
            # lower is better; weights shift by preference
            w_cost, w_lat, w_rel = {"cheap": (10, 0.001, 1), "fast": (1, 0.01, 1),
                                     "quality": (1, 0.001, 20)}.get(prefer, (4, 0.003, 6))
            score = (m.cost_per_1k_usd * w_cost + m.latency_ms * w_lat
                     + (1 - m.reliability) * 100 * w_rel)
            candidates.append((score, m))
        candidates.sort(key=lambda x: x[0])
        return [m for _, m in candidates]

    def complete(self, messages: list[Message], required: set | None = None,
                 *, prefer: str = "balanced") -> Response:
        chain = self.rank(required, prefer=prefer)
        if not chain: raise RuntimeError("no model satisfies requirements / all circuits open")
        errors = []
        for card in chain:
            try:
                resp = card.provider.complete(messages, card.name)
                resp.cost_usd = resp.tokens / 1000 * card.cost_per_1k_usd
                self.breakers[card.name].record(True)
                return resp
            except Exception as e:  # fallback to next model in chain
                self.breakers[card.name].record(False)
                errors.append(f"{card.name}: {e}")
        raise RuntimeError("all models failed: " + "; ".join(errors))

def default_router() -> Router:
    echo = EchoProvider()
    return Router([
        ModelCard("echo-1", echo, {"chat", "tools", "code"}, 0.0, 5, 1.0, 8000),
        ModelCard("echo-pro", echo, {"chat", "tools", "code", "reasoning", "long"}, 0.0, 20, 0.99, 128000),
    ])
