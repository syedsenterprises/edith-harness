# Security

- API keys come from the environment only; provider endpoints pass an SSRF
  guard (https, no embedded credentials, no metadata/private hosts unless
  you explicitly opt in with `allow_private=True` for a local server).
- Spend/send/post/delete-style actions need explicit human approval; the
  model cannot approve itself. Plugins cannot weaken these gates.
- Plugin/entry-point loading is explicit operator action — it is code
  execution. Never load plugins from untrusted names or packages.
- PII redaction (`redact_pii`, `Harness(redact_pii_output=True)`) and
  jailbreak/injection flags are pattern-based tripwires, not a proof of
  safety: novel phrasings and obfuscated formats will pass. Bare
  10-digit numbers are deliberately not treated as phone numbers.
- Structured logs redact secrets and PII before writing; raw task text
  is never logged by the harness (lengths and ids only).
- Raw streaming chunks (`Router.stream()`) are unredacted; use
  `Harness.run_stream()` when redaction matters.
- Report issues privately to the maintainer (Syeds Enterprises) rather
  than opening a public issue with exploit details.
