"""Tool-call protocols: legacy text, JSON, and native-ish (OpenAI-style).

A model may emit any of these; ``parse_tool_calls`` normalises them all to
``ToolCall`` objects so the harness loop does not care which was used:

- text:  ``TOOL:calculator {"expression": "6*7"}``
- json:  ``{"tool": "calculator", "arguments": {"expression": "6*7"}}``
         (also ``{"name": ..., "arguments": ...}``, a list of those, or a
         fenced ```tool_call block containing either)
- native-ish: ``{"tool_calls": [{"function": {"name": "calculator",
         "arguments": "{\\"expression\\": \\"6*7\\"}"}}]}`` — the shape
         OpenAI-compatible APIs return, accepted as text too so providers
         without native support can still be prompted into it.

Parsing never raises on model output: a malformed call comes back with
``error`` set so the harness can feed the error back to the model.
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field

MAX_CALLS = 8
_LEGACY_RE = re.compile(r"TOOL:([A-Za-z_][\w.-]*)\s*")
_FENCE_RE = re.compile(r"```(?:tool_call|tool|json)?\s*\n(.*?)```", re.S)


@dataclass
class ToolCall:
    name: str
    arguments: dict = field(default_factory=dict)
    error: str = ""          # set when the call could not be parsed
    raw: str = ""


def _coerce_args(value) -> tuple[dict, str]:
    if value is None:
        return {}, ""
    if isinstance(value, str):
        if not value.strip():
            return {}, ""
        try:
            value = json.loads(value)
        except (json.JSONDecodeError, ValueError) as e:
            return {}, f"bad arguments JSON: {e}"
    if isinstance(value, dict):
        return value, ""
    return {}, f"arguments must be an object, got {type(value).__name__}"


def _from_obj(obj) -> list[ToolCall]:
    """Normalise one decoded JSON value into tool calls (possibly none)."""
    if isinstance(obj, list):
        out: list[ToolCall] = []
        for item in obj:
            out.extend(_from_obj(item))
        return out
    if not isinstance(obj, dict):
        return []
    if isinstance(obj.get("tool_calls"), list):       # native-ish envelope
        out = []
        for entry in obj["tool_calls"]:
            if isinstance(entry, dict):
                fn = entry.get("function") if isinstance(entry.get("function"), dict) else entry
                out.extend(_from_obj(fn))
        return out
    name = obj.get("tool") or obj.get("name") or obj.get("function")
    if not isinstance(name, str) or not name:
        return []
    args, err = _coerce_args(obj.get("arguments", obj.get("args", obj.get("parameters"))))
    return [ToolCall(name=name, arguments=args, error=err)]


def _parse_json_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    chunks = _FENCE_RE.findall(text) or [text]
    decoder = json.JSONDecoder()
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            calls.extend(_from_obj(json.loads(chunk)))
            continue
        except (json.JSONDecodeError, ValueError):
            pass
        # Embedded JSON: try decoding at each '{' / '[' and keep objects
        # that actually look like tool calls; skip past consumed spans.
        i = 0
        while i < len(chunk) and len(calls) < MAX_CALLS:
            starts = [p for p in (chunk.find("{", i), chunk.find("[", i)) if p != -1]
            if not starts:
                break
            start = min(starts)
            try:
                obj, end = decoder.raw_decode(chunk[start:])
            except (json.JSONDecodeError, ValueError):
                i = start + 1
                continue
            found = _from_obj(obj)
            if found:
                calls.extend(found)
                i = start + end
            else:
                i = start + 1
    return calls[:MAX_CALLS]


def _parse_text_calls(text: str) -> list[ToolCall]:
    calls: list[ToolCall] = []
    decoder = json.JSONDecoder()
    for m in _LEGACY_RE.finditer(text):
        if len(calls) >= MAX_CALLS:
            break
        rest = text[m.end():]
        if not rest.startswith("{"):
            calls.append(ToolCall(m.group(1), {}, "tool call missing JSON arguments"))
            continue
        try:
            obj, _ = decoder.raw_decode(rest)
            args, err = _coerce_args(obj)
            calls.append(ToolCall(m.group(1), args, err))
        except (json.JSONDecodeError, ValueError) as e:
            calls.append(ToolCall(m.group(1), {}, f"bad tool JSON: {e}"))
    return calls


def parse_tool_calls(text: str, protocol: str = "auto") -> list[ToolCall]:
    """Parse tool calls from model text. protocol: auto | text | json."""
    if not text or protocol not in ("auto", "text", "json"):
        if protocol not in ("auto", "text", "json"):
            raise ValueError(f"unknown protocol '{protocol}' (auto|text|json)")
        return []
    if protocol == "text":
        return _parse_text_calls(text)
    if protocol == "json":
        return _parse_json_calls(text)
    return _parse_text_calls(text) or _parse_json_calls(text)


def tools_to_json_schema(registry) -> list[dict]:
    """OpenAI-style function schemas for a ToolRegistry (native-ish)."""
    out = []
    for t in registry.tools.values():
        props, required = {}, []
        for arg, spec in t.schema.items():
            props[arg] = {"type": spec.get("type", "string")}
            if spec.get("description"):
                props[arg]["description"] = spec["description"]
            if spec.get("required"):
                required.append(arg)
        out.append({"type": "function", "function": {
            "name": t.name, "description": t.description,
            "parameters": {"type": "object", "properties": props,
                           "required": required, "additionalProperties": False}}})
    return out


def tool_prompt(registry, protocol: str = "auto") -> str:
    """System-prompt block describing how to call tools in this protocol."""
    listing = registry.describe()
    if protocol == "text":
        how = 'Call a tool as: TOOL:name {"arg": value}  (one call per line)'
    elif protocol == "json":
        how = ('Call tools by replying with ONLY JSON: '
               '{"tool": "name", "arguments": {"arg": value}} '
               'or a list of such objects for parallel calls.')
    else:
        how = ('Call a tool as TOOL:name {"arg": value} or reply with JSON '
               '{"tool": "name", "arguments": {"arg": value}}.')
    return f"Tools:\n{listing}\n{how}"
