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
from .core import Message, StreamChunk, chunk_text, est_tokens
from .guardrails import redact

MAX_SSE_LINE = 1_000_000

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
        except (ValueError, KeyError, IndexError, TypeError, AttributeError) as e:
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
                  *, prefer: str = "balanced"):
    """Stream via the router's ranked chain; fallback only pre-first-chunk."""
    chain = router.rank(required, prefer=prefer)
    if not chain:
        raise RuntimeError("no model satisfies requirements / all circuits open")
    errors = []
    for card in chain:
        emitted = False
        try:
            for chunk in stream_provider(card.provider, messages, card.name):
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
    """Drain a chunk iterator into {text, model, chunks, tokens}."""
    parts, model, n, tokens = [], "", 0, 0
    for c in chunks:
        if c.text:
            parts.append(c.text); n += 1
        model = c.model or model
        tokens = max(tokens, c.tokens)
    text = "".join(parts)
    return {"text": text, "model": model, "chunks": n,
            "tokens": tokens or est_tokens(text)}
