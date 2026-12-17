# Streaming

Two paths, with an honest trade-off:

## Safe path — `Harness.run_stream()` (stub)

The full guarded run (tool loop + output redaction) completes first, then
the final text is yielded in chunks. Use this whenever redaction matters:

```python
from edith_harness import Agent, Harness
h = Harness()
for chunk in h.run_stream(Agent("edith", capabilities={"chat", "tools"}),
                          "calc: 6*7"):
    print(chunk.text, end="", flush=True)
# final chunk has done=True and the run's token count
```

CLI: `python -m edith_harness.cli ask --stream "calc: 6*7"`

## Incremental path — `Router.stream()` / `stream_router()`

Truly incremental provider output (OpenAI-compatible providers consume SSE;
offline providers chunk their reply). Fallback to the next model happens
**only before the first chunk** — once text is emitted, a mid-stream failure
raises instead of silently restarting and duplicating output.

Chunks here are **raw, unredacted model text**: a secret split across chunk
boundaries cannot be redacted reliably. Treat them as untrusted display
data, never as a safe log. `parse_sse(lines)` is the pure, unit-tested SSE
delta parser underneath; `collect(chunks)` drains a stream to a dict.

## v1.4.0 additions

- `parse_sse_chunks(lines)` — text deltas as they arrive; native tool-call
  deltas (argument fragments split across events) assembled onto the final
  chunk's `tool_calls`. `collect()` returns them too.
- `redact_stream(chunks)` — secret redaction that survives chunk splits:
  a secret arriving as `sk-abc` | `def...` is still caught, by holding back
  a tail window and only emitting past a whitespace cut. Joined output
  equals `redact(joined input)` for the built-in (whitespace-delimited)
  patterns at any chunking — property-tested.
- `stream_router(..., redact_output=True)` pipes the incremental stream
  through `redact_stream`; `max_chunks` caps runaway streams.
