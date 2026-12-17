# Changelog

## 3.1.0 — 2026-12-17
- **Tool-result truncation**: tool output re-entering the loop is capped
  (`Harness(max_tool_result_chars=8000)` default, `None` disables,
  min 64) head+tail via new `truncate_text()` — an unbounded file/API
  dump can no longer blow context+budget in one step. Redaction runs
  before truncation; tool errors capped too; trace records
  `chars`/`truncated`; Orchestrator steps inherit the cap. 10 new tests.

## 3.0.0 — 2026-12-17
Major bump: defaults change (memory decay on; run flags now include
jailbreak patterns). No APIs removed.
- **Guardrails**: PII detection/redaction (`pii_flags`/`redact_pii` —
  email, phone with country code/separators, Aadhaar/PAN/SSN/IBAN-like
  formats; bare 10-digit numbers deliberately untouched),
  `check_output(pii=True)`, `Harness(redact_pii_output=True)`;
  jailbreak-pattern flags (`jailbreak_flags`, normalised matching,
  benign roleplay untouched), strict input blocks jailbreaks too.
- **Memory decay**: scores multiplied by
  `importance * (0.25 + 0.75 * 0.5**(age_days/half_life))`, 30-day
  half-life default (`decay_half_life_days=None` disables), per-item
  `importance` in (0, 5], embeddings-free `lexical` alias for BM25.
- **Native tool choice**: per-agent `tool_choice`
  (`auto|none|required|<tool name>`), plumbed through router to the
  OpenAI-compatible payload; `none` enforced harness-side.
- **Streaming interface**: `Provider`/`StreamingProvider` protocols,
  `ChunkedProvider` adapter + `ensure_streaming()` for complete()-only
  providers (honestly labelled non-incremental).
- **Concurrency limits**: `ConcurrencyLimiter` (timeout + stats),
  `Harness(max_concurrent_runs=...)` shared across Orchestrator steps,
  bounded parallel eval (`run_eval(max_workers=...)`, order preserved).
- **Structured logging**: `StructuredLogger` JSON-lines + stdlib
  `JsonFormatter`; secrets/PII redacted and fields capped before write;
  `Harness(logger=...)` emits run/tool/guardrail events.
- **Eval dashboard**: self-contained, script-free, fully-escaped HTML
  report (`report_html`/`write_report_html`, `eval --html`, optional
  baseline regression section).
- Examples: `research_agent.py`, `code_review.py`, `support_triage.py`
  (offline, fictional data). CI smoke covers them + dashboard.
- 35 new tests (146 total at time of writing; suite count in README/CI
  output is the source of truth).

## 1.4.0 — 2026-12-17
- **Native tool-call protocol in the loop**: per-agent
  `tool_protocol="auto"|"native"|"json"|"text"`. Native/auto send JSON
  schemas (filtered by the agent allowlist) and consume
  `response.tool_calls`; parallel calls execute with id-linked results.
  Strict native does not execute text `TOOL:` calls. Same allowlist /
  schema / approval path for every protocol. `normalize_tool_calls()`,
  `ToolCall.id`/`to_native()`, native message serialisation in the
  OpenAI-compatible provider, `ask --protocol` CLI.
- **Hybrid retrieval**: embedding-like dense vectors (`HashEmbedder`,
  signed feature hashing, word+char n-grams — morphology/typo tolerant,
  honestly not neural, no synonyms) fused with BM25 via reciprocal-rank
  fusion; `search(mode="bm25"|"dense"|"hybrid")`, pluggable embedder,
  dimension inverted index. Benchmark recall@5 on morphological queries:
  BM25 0.30, dense 1.00, hybrid 1.00.
- **Streaming**: `parse_sse_chunks()` assembles native tool-call deltas;
  `redact_stream()` catches secrets split across chunks (joined output
  equals `redact(joined input)`, property-tested); `stream_router`
  gains `redact_output` and `max_chunks`.
- **Plugins**: lifecycle hooks (`before/after_run`, `before/after_tool`;
  veto but never approve; failures loud) and `requires=[...]`
  dependencies validated at install.
- **Benchmark suite**: median/p95 latency, retrieval quality by mode,
  `--json`/`--quick`, baseline save + >25% regression gate.
- **Security/fuzz**: deeply-nested JSON no longer crashes parsers
  (`RecursionError` caught across protocol/SSE/dataset/checkpoint/memory
  loaders — found by new fuzz tests); tool exceptions wrapped as redacted
  `ToolError` so the loop recovers; protocol scan caps (8 calls/200k chars).
- Docs (`docs/protocol.md`, `docs/retrieval.md`), examples, 38 new tests
  (111 total).

## 1.3.0 — 2026-12-17
- **Plugins**: `Plugin`/`PluginRegistry` — validated tool+model bundles,
  atomic install (clash or hook failure installs nothing), enable/disable,
  JSON manifest, explicit entry-point discovery (`edith_harness.plugins`)
  and `load_plugin_module()`. Nothing auto-loads. `Harness(plugins=...)`.
- **Tools registry**: duplicate-name rejection, `unregister`/`get`/`names`,
  atomic `merge()`, JSON-schema-ish `manifest()`, richer schema validation
  (`enum`, ranges, length/pattern, item counts).
- **Streaming**: `Router.stream()`/`stream_router()` incremental chunks with
  fallback only before the first chunk; `parse_sse()`; OpenAI-compatible
  provider SSE streaming; `Harness.run_stream()` safe stub (guarded run +
  redaction first, then chunks); `ask --stream` CLI.
- **Eval datasets**: JSONL/JSON `load_dataset`/`save_dataset` with strict
  validation, built-in `smoke`/`safety`/`tools` datasets, `run_dataset()`,
  `eval --dataset/--file/--list` CLI (non-zero exit on failure).
- Fixes: calculator deep/unbalanced parentheses, security gate no longer
  flags `yaml.load(..., Loader=SafeLoader)`, memory validation/corrupt-line
  handling/prune persistence restored, router validation + error redaction
  restored, loopback http endpoints allowed again.
- Docs (`docs/plugins.md`, `docs/streaming.md`, `docs/evals.md`), examples,
  21 new tests (73 total).

## 1.2.0 — 2026-12-17
- Tool-call protocol normalisation (text / JSON / native-ish), BM25 memory,
  SSRF endpoint guard, router retries + cost tracker, streaming callbacks,
  fuzz tests, benchmarks, CI.

## 1.1.0 — 2026-12-17
- Dev team: 7 specialist roles, gated pipeline, `team` CLI.

## 1.0.0 — 2026-12-17
- Router, DAG orchestrator, tools, memory, guardrails, evals.
