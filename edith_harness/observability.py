"""Structured logging: one JSON object per line, secrets/PII redacted.

Two ways in:

- ``StructuredLogger`` — tiny standalone logger writing JSON lines to a
  stream (stderr by default). ``Harness(logger=...)`` emits run/model/
  tool/guardrail events through it.
- ``JsonFormatter`` — a stdlib ``logging.Formatter`` so an existing
  ``logging`` setup can emit the same shape.

Every string value passes through secret + PII redaction and a length
cap before it is written: a log line must never become the place a key
or a customer's email leaks. Field values that are not JSON scalars,
lists, or dicts are stringified (then redacted/capped).
"""
from __future__ import annotations
import json, logging, sys, time
from .guardrails import redact, redact_pii

_MAX_FIELD_CHARS = 500
_LEVELS = {"debug": 10, "info": 20, "warning": 30, "error": 40}


def _clean(value):
    if isinstance(value, str):
        return redact_pii(redact(value))[:_MAX_FIELD_CHARS]
    if isinstance(value, dict):
        return {str(k)[:64]: _clean(v) for k, v in list(value.items())[:32]}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in list(value)[:32]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return _clean(str(value))


class StructuredLogger:
    """JSON-lines event logger. Thread-safe enough for harness use:
    each event is one ``write`` of one complete line."""

    def __init__(self, name: str = "edith_harness", *, stream=None,
                 level: str = "info"):
        if level not in _LEVELS:
            raise ValueError(f"level must be one of {sorted(_LEVELS)}")
        self.name = name
        self.stream = stream if stream is not None else sys.stderr
        self.level = level

    def event(self, kind: str, *, level: str = "info", **fields) -> dict | None:
        """Emit one event; returns the record dict, or None if below level."""
        if level not in _LEVELS:
            raise ValueError(f"level must be one of {sorted(_LEVELS)}")
        if _LEVELS[level] < _LEVELS[self.level]:
            return None
        record = {"ts": round(time.time(), 3), "level": level,
                  "logger": self.name, "event": str(kind)[:64]}
        for key, value in fields.items():
            if key not in record:      # ts/level/logger/event are reserved
                record[str(key)[:64]] = _clean(value)
        self.stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
        flush = getattr(self.stream, "flush", None)
        if callable(flush):
            flush()
        return record

    # Convenience wrappers mirroring the stdlib names. Reserved field
    # names (level/event/ts/logger) in fields are dropped, never spoofed.
    def _at(self, level, kind, fields):
        for reserved in ("level", "event", "ts", "logger"):
            fields.pop(reserved, None)
        return self.event(kind, level=level, **fields)
    def debug(self, kind, **fields): return self._at("debug", kind, fields)
    def info(self, kind, **fields): return self._at("info", kind, fields)
    def warning(self, kind, **fields): return self._at("warning", kind, fields)
    def error(self, kind, **fields): return self._at("error", kind, fields)


def get_logger(name: str = "edith_harness", **kwargs) -> StructuredLogger:
    return StructuredLogger(name, **kwargs)


class JsonFormatter(logging.Formatter):
    """stdlib logging formatter emitting the same JSON-lines shape.
    ``logger.info("run_done", extra={"fields": {...}})`` merges fields."""

    def format(self, record: logging.LogRecord) -> str:
        out = {"ts": round(record.created, 3),
               "level": record.levelname.lower(),
               "logger": record.name,
               "event": _clean(record.getMessage())}
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            for key, value in fields.items():
                if key not in out:
                    out[str(key)[:64]] = _clean(value)
        if record.exc_info:
            out["error"] = _clean(self.formatException(record.exc_info))
        return json.dumps(out, ensure_ascii=False, default=str)
