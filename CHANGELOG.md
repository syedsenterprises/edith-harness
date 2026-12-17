# Changelog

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
