"""Providers + model router: capability/cost/latency/reliability scoring,
fallback chain, retries with backoff, circuit breaker (half-open probe),
per-provider cost tracking, streaming callbacks. Offline mock, zero keys."""
from __future__ import annotations
import json, math, os, random, re, threading, time, urllib.error, urllib.request
from dataclasses import dataclass, field
from .core import Message, StreamChunk, chunk_text, est_tokens
from .guardrails import redact, validate_endpoint
from .protocol import parse_tool_calls


@dataclass
class Response:
    text: str
    model: str = ""
    tokens: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    provider: str = ""
    tool_calls: list = field(default_factory=list)   # native-ish, normalised dicts


def _emit(text: str, on_token) -> None:
    """Chunk text to a streaming callback (offline providers)."""
    if on_token:
        for i in range(0, len(text), 24):
            on_token(text[i:i + 24])


class EchoProvider:
    """Deterministic offline provider: answers from context, can emit tool calls
    when the task contains 'calc: <expr>' style directives (demo/testing)."""
    name = "echo"
    def complete(self, messages, model="echo-1", *, tools=None, on_token=None,
                 tool_choice="auto") -> Response:
        t0 = time.time()
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        tool_result = next((m.content for m in reversed(messages) if m.role == "tool"), "")
        if tool_result:
            text = f"Result: {tool_result}"
        elif user.strip().lower().startswith("calc:"):
            expr = user.split(":", 1)[1].strip()
            if tools and tool_choice != "none":  # native: structured call
                _emit("", on_token)
                call = {"id": "call_echo_1", "type": "function",
                        "function": {"name": "calculator",
                                     "arguments": json.dumps({"expression": expr})}}
                return Response("", model, est_tokens(user) + 8, 0.0,
                                (time.time() - t0) * 1000, self.name, [call])
            text = 'TOOL:calculator {"expression": ' + json.dumps(expr) + "}"
        else:
            ctx = next((m.content for m in messages if m.role == "system"), "")
            hint = ""
            for line in ctx.splitlines():
                if line.startswith("- [") and any(w in line.lower() for w in user.lower().split() if len(w) > 3):
                    hint = f" From memory: {line[2:]}"; break
            text = f"[{model}] {user.strip()}{hint}"
        _emit(text, on_token)
        toks = est_tokens(user) + est_tokens(text)
        return Response(text, model, toks, 0.0, (time.time() - t0) * 1000, self.name)


    def stream(self, messages, model="echo-1"):
        yield from _provider_stream(self, messages, model)


class RuleProvider:
    """Scripted provider for tests/evals: first matching substring rule wins."""
    name = "rule"
    def __init__(self, rules, default="I don't know."):
        self.rules, self.default = rules, default
    def complete(self, messages, model="rule-1", *, tools=None, on_token=None,
                 tool_choice="auto"):
        user = next((m.content for m in reversed(messages) if m.role == "user"), "")
        tool_result = next((m.content for m in reversed(messages) if m.role == "tool"), "")
        if tool_result:
            text = f"Result: {tool_result}"
        else:
            text = next((r for needle, r in self.rules if needle.lower() in user.lower()), self.default)
        _emit(text, on_token)
        return Response(text, model, est_tokens(user) + est_tokens(text), 0.0, 1.0, self.name)


    def stream(self, messages, model="rule-1"):
        yield from _provider_stream(self, messages, model)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    # A redirect could bounce an authenticated request at an internal host
    # (SSRF) or leak the Authorization header to a third party. Refuse.
    def redirect_request(self, *args, **kwargs):
        return None


class OpenAICompatProvider:
    """Any OpenAI-compatible /chat/completions endpoint. Key from env only.

    The endpoint passes an SSRF guard (see guardrails.validate_endpoint);
    pass allow_private=True only for a local server you run yourself.
    Native tool calling: pass tools=tools_to_json_schema(registry) via the
    router/harness and response tool_calls come back normalised. Streaming:
    pass on_token and the reply is consumed as server-sent events.
    """
    name = "openai-compat"
    def __init__(self, base_url, api_key_env="OPENAI_API_KEY", timeout_s=60,
                 *, allow_private=False):
        self.base_url = validate_endpoint(base_url.rstrip("/"), allow_private=allow_private)
        self.api_key_env, self.timeout_s = api_key_env, timeout_s
        self.allow_private = allow_private

    def _payload(self, messages, model, tools, stream, tool_choice="auto"):
        msgs = []
        for m in messages:
            if m.role == "tool" and m.tool_call_id:
                msgs.append({"role": "tool", "tool_call_id": m.tool_call_id,
                             "content": m.content})          # native result
            elif m.role == "assistant" and getattr(m, "tool_calls", None):
                msgs.append({"role": "assistant", "content": m.content or None,
                             "tool_calls": m.tool_calls})    # native call turn
            else:
                msgs.append({"role": m.role if m.role != "tool" else "user",
                             "content": m.content})
        body = {"model": model, "stream": bool(stream), "messages": msgs}
        if tools:
            body["tools"] = tools
            # auto|none|required pass through; a bare tool name becomes
            # the native forced-function shape.
            body["tool_choice"] = tool_choice if tool_choice in (
                "auto", "none", "required") else {
                "type": "function", "function": {"name": tool_choice}}
        return json.dumps(body).encode()

    def complete(self, messages, model, *, tools=None, on_token=None,
                 tool_choice="auto"):
        validate_endpoint(self.base_url, allow_private=self.allow_private, resolve=True)
        key = os.environ.get(self.api_key_env, "")
        if not key and not self.allow_private:
            raise RuntimeError(f"missing env {self.api_key_env}")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=self._payload(messages, model, tools, on_token, tool_choice),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {key}"} if key else {})})
        opener = urllib.request.build_opener(_NoRedirect())
        t0 = time.time()
        with opener.open(req, timeout=self.timeout_s) as resp:
            if on_token:
                text, calls, toks = self._read_stream(resp, on_token)
            else:
                data = json.loads(resp.read())
                msg = data["choices"][0]["message"]
                text = msg.get("content") or ""
                calls = [{"name": c.name, "arguments": c.arguments}
                         for c in parse_tool_calls(json.dumps({"tool_calls": msg.get("tool_calls") or []}))]
                toks = (data.get("usage") or {}).get("total_tokens") or est_tokens(text)
        return Response(text, model, toks, 0.0, (time.time() - t0) * 1000, self.name, calls)

    def stream(self, messages, model, *, tools=None, tool_choice="auto"):
        """Incremental SSE deltas as StreamChunks (raw text, unredacted);
        native tool-call deltas are assembled onto the final chunk."""
        from .streaming import parse_sse_chunks
        validate_endpoint(self.base_url, allow_private=self.allow_private, resolve=True)
        key = os.environ.get(self.api_key_env, "")
        if not key and not self.allow_private:
            raise RuntimeError(f"missing env {self.api_key_env}")
        req = urllib.request.Request(
            self.base_url + "/chat/completions",
            data=self._payload(messages, model, tools, True, tool_choice),
            headers={"Content-Type": "application/json",
                     **({"Authorization": f"Bearer {key}"} if key else {})})
        opener = urllib.request.build_opener(_NoRedirect())
        with opener.open(req, timeout=self.timeout_s) as resp:
            yield from parse_sse_chunks(resp, model)

    @staticmethod
    def _read_stream(resp, on_token):
        text_parts, calls_by_idx, toks = [], {}, 0
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except (json.JSONDecodeError, RecursionError):
                continue
            toks = (chunk.get("usage") or {}).get("total_tokens") or toks
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                piece = delta.get("content") or ""
                if piece:
                    text_parts.append(piece); on_token(piece)
                for tc in delta.get("tool_calls") or []:
                    slot = calls_by_idx.setdefault(tc.get("index", 0),
                                                   {"name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    slot["name"] += fn.get("name") or ""
                    slot["arguments"] += fn.get("arguments") or ""
        text = "".join(text_parts)
        calls = []
        for slot in calls_by_idx.values():
            parsed = parse_tool_calls(json.dumps(
                {"tool_calls": [{"function": slot}]}))
            calls.extend({"name": c.name, "arguments": c.arguments} for c in parsed)
        return text, calls, toks or est_tokens(text)


@dataclass
class ModelCard:
    name: str
    provider: object
    capabilities: set = field(default_factory=lambda: {"chat"})
    cost_per_1k_usd: float = 0.0
    latency_ms: float = 500.0
    reliability: float = 0.95      # 0..1
    context_tokens: int = 32000
    def __post_init__(self):
        if not self.name: raise ValueError("model name required")
        if not (0.0 <= self.reliability <= 1.0):
            raise ValueError("reliability must be 0..1")
        for v in (self.cost_per_1k_usd, self.latency_ms):
            if v < 0 or not math.isfinite(v):
                raise ValueError("cost/latency must be finite >= 0")
        if self.context_tokens <= 0: raise ValueError("context_tokens must be > 0")


class CircuitBreaker:
    """Closed -> open after N consecutive failures -> half-open single probe
    after cooldown -> closed on probe success, re-opened (cooldown doubled,
    capped) on probe failure. Thread-safe."""
    def __init__(self, fail_threshold=3, cooldown_s=30.0, max_cooldown_s=300.0):
        self.fail_threshold, self.cooldown_s = fail_threshold, cooldown_s
        self.max_cooldown_s = max_cooldown_s
        self.failures = 0
        self.opened_at = None
        self._cooldown = cooldown_s
        self._probe_in_flight = False
        self._lock = threading.Lock()

    @property
    def state(self) -> str:
        with self._lock:
            if self.opened_at is None:
                return "closed"
            return "half_open" if time.time() - self.opened_at >= self._cooldown else "open"

    def allow(self) -> bool:
        with self._lock:
            if self.opened_at is None:
                return True
            if time.time() - self.opened_at >= self._cooldown and not self._probe_in_flight:
                self._probe_in_flight = True    # exactly one probe gets through
                return True
            return False

    def record(self, ok: bool) -> None:
        with self._lock:
            was_probe = self._probe_in_flight
            self._probe_in_flight = False
            if ok:
                self.failures = 0; self.opened_at = None; self._cooldown = self.cooldown_s
            else:
                self.failures += 1
                if was_probe:
                    self.opened_at = time.time()
                    self._cooldown = min(self._cooldown * 2, self.max_cooldown_s)
                elif self.failures >= self.fail_threshold:
                    self.opened_at = time.time()


class CostTracker:
    """Per-provider / per-model usage ledger: calls, failures, tokens, USD."""
    def __init__(self):
        self._lock = threading.Lock()
        self._rows: dict[tuple, dict] = {}

    def record(self, provider, model, *, tokens=0, cost_usd=0.0, ok=True, latency_ms=0.0):
        with self._lock:
            row = self._rows.setdefault((provider or "?", model or "?"),
                {"provider": provider or "?", "model": model or "?", "calls": 0,
                 "failures": 0, "tokens": 0, "cost_usd": 0.0, "latency_ms": 0.0})
            row["calls"] += 1
            row["failures"] += 0 if ok else 1
            row["tokens"] += tokens
            row["cost_usd"] = round(row["cost_usd"] + cost_usd, 8)
            row["latency_ms"] = round(row["latency_ms"] + latency_ms, 3)

    def summary(self) -> dict:
        with self._lock:
            rows = [dict(r) for r in self._rows.values()]
        by_provider: dict[str, dict] = {}
        for r in rows:
            agg = by_provider.setdefault(r["provider"],
                {"calls": 0, "failures": 0, "tokens": 0, "cost_usd": 0.0})
            for k in agg:
                agg[k] = round(agg[k] + r[k], 8) if k == "cost_usd" else agg[k] + r[k]
        return {"total_cost_usd": round(sum(r["cost_usd"] for r in rows), 8),
                "total_tokens": sum(r["tokens"] for r in rows),
                "total_calls": sum(r["calls"] for r in rows),
                "by_provider": by_provider,
                "by_model": rows}


_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
_NON_RETRYABLE = re.compile(r"missing env|invalid api key|unauthor|forbidden|"
                            r"bad request|not found|guardrail|ssrf", re.I)

def _retryable(exc: Exception) -> bool:
    status = getattr(exc, "code", None) or getattr(exc, "status", None)
    if isinstance(status, int):
        return status in _RETRYABLE_STATUS
    if isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError)):
        return True
    return not _NON_RETRYABLE.search(str(exc))


class Router:
    """Scores models for a task; ranked fallback chain, per-model retries
    with exponential backoff + jitter for transient errors, circuit breaker
    per model, and a CostTracker ledger of every attempt."""
    def __init__(self, models, *, retries=2, backoff_s=0.05, sleep=time.sleep,
                 breaker=None):
        names = [m.name for m in models]
        if len(names) != len(set(names)): raise ValueError("duplicate model names")
        if retries < 0: raise ValueError("retries must be >= 0")
        self.models = models
        self.retries, self.backoff_s, self.sleep = retries, backoff_s, sleep
        self.breakers = {m.name: (breaker() if callable(breaker) else CircuitBreaker())
                         for m in models}
        self.costs = CostTracker()

    def rank(self, required=None, *, max_cost_per_1k=None, prefer="balanced"):
        if prefer not in ("cheap", "fast", "quality", "balanced"):
            raise ValueError(f"unknown prefer '{prefer}'")
        required = required or {"chat"}
        candidates = []
        for m in self.models:
            if not required.issubset(m.capabilities):
                continue
            if max_cost_per_1k is not None and m.cost_per_1k_usd > max_cost_per_1k:
                continue
            if self.breakers[m.name].state == "open":
                continue
            w_cost, w_lat, w_rel = {"cheap": (10, 0.001, 1), "fast": (1, 0.01, 1),
                                     "quality": (1, 0.001, 20)}.get(prefer, (4, 0.003, 6))
            score = (m.cost_per_1k_usd * w_cost + m.latency_ms * w_lat
                     + (1 - m.reliability) * 100 * w_rel)
            candidates.append((score, m))
        candidates.sort(key=lambda x: x[0])
        return [m for _, m in candidates]

    def complete(self, messages, required=None, *, prefer="balanced",
                 tools=None, on_token=None, tool_choice="auto") -> Response:
        chain = self.rank(required, prefer=prefer)
        if not chain:
            raise RuntimeError("no model satisfies requirements / all circuits open")
        errors = []
        for card in chain:
            if not self.breakers[card.name].allow():
                continue
            provider_name = getattr(card.provider, "name", type(card.provider).__name__)
            for attempt in range(self.retries + 1):
                t0 = time.time()
                try:
                    try:
                        resp = card.provider.complete(
                            messages, card.name, tools=tools,
                            on_token=on_token, tool_choice=tool_choice)
                    except TypeError:
                        try:  # provider without tool_choice support
                            resp = card.provider.complete(
                                messages, card.name, tools=tools,
                                on_token=on_token)
                        except TypeError:  # plain complete(messages, model)
                            resp = card.provider.complete(messages, card.name)
                    if not isinstance(getattr(resp, "text", None), str) \
                            or not isinstance(resp.tokens, (int, float)) or resp.tokens < 0:
                        raise RuntimeError("provider returned invalid response")
                    resp.provider = resp.provider or provider_name
                    resp.cost_usd = resp.tokens / 1000 * card.cost_per_1k_usd
                    self.breakers[card.name].record(True)
                    self.costs.record(resp.provider, card.name, tokens=resp.tokens,
                                      cost_usd=resp.cost_usd, ok=True,
                                      latency_ms=resp.latency_ms)
                    return resp
                except Exception as e:
                    self.costs.record(provider_name, card.name, ok=False,
                                      latency_ms=(time.time() - t0) * 1000)
                    if attempt < self.retries and _retryable(e):
                        self.sleep(self.backoff_s * (2 ** attempt)
                                   + random.uniform(0, self.backoff_s))
                        continue
                    self.breakers[card.name].record(False)
                    errors.append(redact(f"{card.name}: {e}"))  # errors may echo keys
                    break
        raise RuntimeError("all models failed: " + "; ".join(errors))


    def stream(self, messages, required=None, *, prefer="balanced"):
        """Incremental chunks; fallback only before first chunk (streaming.py)."""
        from .streaming import stream_router
        yield from stream_router(self, messages, required, prefer=prefer)


def _provider_stream(provider, messages, model):
    resp = provider.complete(messages, model)
    for piece in chunk_text(resp.text):
        yield StreamChunk(piece, resp.model or model)
    yield StreamChunk("", resp.model or model, done=True, tokens=resp.tokens)


def default_router() -> Router:
    echo = EchoProvider()
    return Router([
        ModelCard("echo-1", echo, {"chat", "tools", "code"}, 0.0, 5, 1.0, 8000),
        ModelCard("echo-pro", echo, {"chat", "tools", "code", "reasoning", "long"}, 0.0, 20, 0.99, 128000),
    ])
