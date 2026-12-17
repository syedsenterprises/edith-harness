"""Streaming: incremental provider output with honest limits.

Two paths:
- stream_router(): truly incremental. Fallback to the next model happens
  only before the first chunk — once text has been emitted, a mid-stream
  failure propagates (silently restarting would duplicate/corrupt output).
  Chunks are raw model text: a secret split across chunks cannot be
  redacted reliably, so treat this as untrusted display data.
- Harness.run_stream() (agents.py): the safe stub. The full guarded run
  completes first (tool loop + output redaction), then the final text is
  yielded in chunks. Use it when redaction matters more than latency.
"""
from __future__ import annotations
import json
from typing import Iterator, Protocol, runtime_checkable
from .core import Message, StreamChunk, chunk_text, est_tokens
from .guardrails import redact

MAX_SSE_LINE = 1_000_000


@runtime_checkable
class Provider(Protocol):
    """The provider interface the router needs. ``complete`` returns a
    Response-like object with ``text``/``tokens``/``model`` attributes;
    ``tools`` carries native function schemas when the agent's
    tool_protocol is auto/native, ``tool_choice`` is
    auto|none|required|<tool name>."""
    name: str
    def complete(self, messages: list[Message], model: str = "", *,
                 tools=None, tool_choice: str = "auto", on_token=None): ...


@runtime_checkable
class StreamingProvider(Provider, Protocol):
    """A Provider that can also stream incrementally. ``stream`` yields
    StreamChunk (or plain str) items; native tool-call deltas, when
    supported, are assembled onto a final ``done`` chunk."""
    def stream(self, messages: list[Message], model: str = "", *,
               tools=None) -> Iterator[StreamChunk]: ...


class ChunkedProvider:
    """Adapter: give a complete()-only provider a stream() method by
    chunking its finished reply. Honest stub — first chunk arrives only
    after the full completion, so it saves no latency; it exists so
    streaming callers need no special case. ``is_streaming`` is False so
    callers can tell the difference."""
    is_streaming = False

    def __init__(self, provider):
        self.provider = provider
        self.name = getattr(provider, "name", type(provider).__name__)

    def complete(self, messages, model="", **kwargs):
        try:
            return self.provider.complete(messages, model, **kwargs)
        except TypeError:
            return self.provider.complete(messages, model)

    def stream(self, messages, model="", *, tools=None):
        resp = self.complete(messages, model, tools=tools)
        for piece in chunk_text(resp.text or ""):
            yield StreamChunk(piece, resp.model or model)
        yield StreamChunk("", resp.model or model, done=True,
                          tokens=getattr(resp, "tokens", 0),
                          tool_calls=list(getattr(resp, "tool_calls", []) or []))


def ensure_streaming(provider):
    """Return provider unchanged if it has stream(), else a ChunkedProvider."""
    return provider if callable(getattr(provider, "stream", None)) \
        else ChunkedProvider(provider)

def parse_sse(lines):
    """Yield text deltas from OpenAI-style server-sent-event lines.
    Pure function (no I/O) so it is unit-testable offline."""
    for i, raw in enumerate(lines):
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        if len(line) > MAX_SSE_LINE:
            raise ValueError(f"SSE line {i} too large")
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if not line.startswith("data:"):
            continue  # event:/id:/retry: fields carry no text
        payload = line[5:].strip()
        if payload == "[DONE]":
            return
        try:
            data = json.loads(payload)
            delta = data["choices"][0].get("delta") or {}
            text = delta.get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError) as e:
            raise ValueError(f"malformed SSE payload on line {i}: {e}") from e
        if text:
            yield text

def stream_provider(provider, messages: list[Message], model: str = ""):
    """Yield StreamChunks from one provider. Providers with .stream() are
    used incrementally; others fall back to complete() + chunking (stub)."""
    stream = getattr(provider, "stream", None)
    if callable(stream):
        for chunk in stream(messages, model):
            if isinstance(chunk, StreamChunk):
                yield chunk
            elif isinstance(chunk, str):
                yield StreamChunk(chunk, model)
            else:
                raise RuntimeError(f"provider yielded non-text chunk {type(chunk).__name__}")
        return
    resp = provider.complete(messages, model)
    for piece in chunk_text(resp.text):
        yield StreamChunk(piece, resp.model or model)
    yield StreamChunk("", resp.model or model, done=True, tokens=resp.tokens)

def stream_router(router, messages: list[Message], required: set | None = None,
                  *, prefer: str = "balanced", redact_output: bool = False,
                  max_chunks: int = 100_000):
    """With redact_output=True chunks pass through redact_stream() (split
    secrets caught, small latency cost). max_chunks caps runaway streams."""
    if redact_output:
        yield from redact_stream(
            stream_router(router, messages, required, prefer=prefer,
                          max_chunks=max_chunks))
        return
    chain = router.rank(required, prefer=prefer)
    if not chain:
        raise RuntimeError("no model satisfies requirements / all circuits open")
    errors = []
    for card in chain:
        emitted = False
        try:
            n = 0
            for chunk in stream_provider(card.provider, messages, card.name):
                n += 1
                if n > max_chunks:
                    raise RuntimeError(f"stream exceeded max_chunks={max_chunks}")
                if chunk.text:
                    emitted = True
                yield chunk
            router.breakers[card.name].record(True)
            return
        except Exception as e:
            router.breakers[card.name].record(False)
            if emitted:
                raise RuntimeError(
                    f"stream failed mid-output from {card.name}: {redact(str(e))}") from e
            errors.append(redact(f"{card.name}: {e}"))
    raise RuntimeError("all models failed: " + "; ".join(errors))

def collect(chunks) -> dict:
    """Drain a chunk iterator into {text, model, chunks, tokens, tool_calls}."""
    parts, model, n, tokens, calls = [], "", 0, 0, []
    for c in chunks:
        if c.text:
            parts.append(c.text); n += 1
        model = c.model or model
        tokens = max(tokens, c.tokens)
        calls.extend(getattr(c, "tool_calls", None) or [])
    text = "".join(parts)
    return {"text": text, "model": model, "chunks": n, "tool_calls": calls,
            "tokens": tokens or est_tokens(text)}

def parse_sse_chunks(lines, model: str = ""):
    """Yield StreamChunks from OpenAI-style SSE lines: text deltas as they
    arrive, native tool-call deltas assembled (by index, argument fragments
    concatenated) onto one final done chunk. Pure function, offline-testable.
    Malformed payloads raise ValueError like parse_sse."""
    import json as _json
    from .protocol import normalize_tool_calls
    calls_by_idx: dict[int, dict] = {}
    for i, raw in enumerate(lines):
        line = raw.decode("utf-8", "replace") if isinstance(raw, bytes) else str(raw)
        if len(line) > MAX_SSE_LINE:
            raise ValueError(f"SSE line {i} too large")
        line = line.strip()
        if not line or line.startswith(":") or not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            data = _json.loads(payload)
            delta = data["choices"][0].get("delta") or {}
            text = delta.get("content") or ""
            deltas = delta.get("tool_calls") or []
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, RecursionError) as e:
            raise ValueError(f"malformed SSE payload on line {i}: {e}") from e
        if text:
            yield StreamChunk(text, model)
        for tc in deltas if isinstance(deltas, list) else []:
            if not isinstance(tc, dict):
                continue
            idx = tc.get("index", 0)
            slot = calls_by_idx.setdefault(
                idx if isinstance(idx, int) else 0,
                {"id": "", "type": "function",
                 "function": {"name": "", "arguments": ""}})
            if isinstance(tc.get("id"), str):
                slot["id"] = tc["id"][:128]
            fn = tc.get("function") or {}
            if isinstance(fn, dict):
                slot["function"]["name"] += str(fn.get("name") or "")[:128]
                slot["function"]["arguments"] += str(fn.get("arguments") or "")[:100_000]
    calls = normalize_tool_calls([calls_by_idx[k] for k in sorted(calls_by_idx)])
    yield StreamChunk("", model, done=True, tool_calls=calls)


def redact_stream(chunks, *, holdback: int = 128):
    """Stream text chunks through secret redaction safely: a secret split
    across chunk boundaries (``sk-abc`` | ``def...``) is caught by holding
    back a tail window and only emitting text that can no longer be part
    of a match. Trade-off is latency, not correctness; the joined output
    equals redact(joined input) for whitespace-delimited secrets (all
    built-in patterns) regardless of chunking."""
    if holdback < 16:
        raise ValueError("holdback must be >= 16")
    buf = ""
    model = ""
    for chunk in chunks:
        text = chunk.text if isinstance(chunk, StreamChunk) else str(chunk)
        model = getattr(chunk, "model", "") or model
        buf += text
        if len(buf) > holdback:
            # Cut at the last whitespace before the holdback window: secret
            # patterns are whitespace-delimited, so no match can cross a
            # whitespace cut, and a partial secret in the tail stays held
            # until it completes. One giant whitespace-free token longer
            # than 8x holdback forces an emit (documented limit).
            cut = buf.rfind(" ", 0, len(buf) - holdback + 1)
            if cut <= 0 and len(buf) > holdback * 8:
                cut = len(buf) - holdback
            if cut > 0:
                prefix, buf = buf[:cut + 1], buf[cut + 1:]
                if redact(prefix):
                    yield StreamChunk(redact(prefix), model)
    tail = redact(buf)
    if tail:
        yield StreamChunk(tail, model)
    yield StreamChunk("", model, done=True)
