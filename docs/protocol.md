# Tool-call protocols

One harness loop, four ways for a model to call tools — set per agent with
`Agent(..., tool_protocol=...)` or `ask --protocol ...`:

| Protocol | Request | Response consumed | Use when |
|---|---|---|---|
| `auto` (default) | native JSON schemas in `tools` | native `tool_calls`, else text/JSON in content | mixed fleets, fallback chains |
| `native` | native JSON schemas in `tools` | `response.tool_calls` only (strict; a text `TOOL:` call does **not** execute) | OpenAI-compatible providers with function calling |
| `json` | prompt only | `{"tool": name, "arguments": {...}}` (or a list = parallel) | providers without native support |
| `text` | prompt only | `TOOL:name {"arg": value}` lines | smallest/local models |

All four normalise to `ToolCall` (`parse_tool_calls` for text,
`normalize_tool_calls` for native values) and share the same safety path:
agent allowlist (native schemas are also *filtered* by it, so the model is
never shown tools it may not call), schema validation, permission tiers,
human approval for dangerous tools, audit log. Parallel calls in one turn
all execute, one result message each, linked by native `tool_call_id`.

Malformed calls never raise: they come back with `error` set and are fed
back to the model so it can recover. Parsing is capped (8 calls, 200k chars
scanned, nesting depth) and fuzz-tested against hostile model output.
