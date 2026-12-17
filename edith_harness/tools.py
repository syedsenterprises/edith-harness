"""Tool registry: schema validation, permission tiers, timeout, audit log."""
from __future__ import annotations
import ast, datetime, json, math, operator, re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable
from .core import ToolError, GuardrailBlocked
from .guardrails import check_action, redact

_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool,
          "object": dict, "array": list}

@dataclass
class Tool:
    name: str
    description: str
    func: Callable
    schema: dict = field(default_factory=dict)   # {"arg": {"type": "string", "required": True}}
    permission: str = "read"                     # read | write | dangerous
    timeout_s: float = 10.0

class ToolRegistry:
    def __init__(self):
        self.tools: dict[str, Tool] = {}
        self.audit: list[dict] = []

    def register(self, tool: Tool, *, replace: bool = False) -> Tool:
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", str(tool.name)):
            raise ToolError(f"bad tool name '{tool.name}'")
        if tool.permission not in ("read", "write", "dangerous"):
            raise ToolError(f"bad permission '{tool.permission}'")
        if not (tool.timeout_s > 0) or not math.isfinite(tool.timeout_s):
            raise ToolError("timeout_s must be positive and finite")
        if tool.name in self.tools and not replace:
            raise ToolError(f"tool '{tool.name}' already registered")
        self.tools[tool.name] = tool; return tool

    def unregister(self, name: str) -> Tool:
        try: return self.tools.pop(name)
        except KeyError: raise ToolError(f"unknown tool '{name}'") from None

    def get(self, name: str) -> Tool:
        try: return self.tools[name]
        except KeyError: raise ToolError(f"unknown tool '{name}'") from None

    def names(self) -> list[str]: return sorted(self.tools)
    def __contains__(self, name): return name in self.tools
    def __len__(self): return len(self.tools)
    def __iter__(self): return iter(self.tools.values())

    def manifest(self) -> list[dict]:
        """JSON-schema-ish export for UIs / other harnesses. No callables."""
        out = []
        for t in self.tools.values():
            props = {k: {kk: vv for kk, vv in v.items() if kk != "required"}
                     for k, v in t.schema.items()}
            out.append({"name": t.name, "description": t.description,
                        "permission": t.permission, "timeout_s": t.timeout_s,
                        "parameters": {"type": "object", "properties": props,
                                       "required": sorted(k for k, v in t.schema.items()
                                                          if v.get("required")),
                                       "additionalProperties": False}})
        return out

    def merge(self, other: "ToolRegistry", *, overwrite: bool = False) -> list[str]:
        """Merge another registry atomically: a clash merges nothing."""
        clash = [n for n in other.tools if n in self.tools]
        if clash and not overwrite:
            raise ToolError(f"tool name collision: {sorted(clash)}")
        for t in other.tools.values():  # validate all before mutating
            ToolRegistry().register(t)
        for t in other.tools.values():
            self.tools[t.name] = t
        return sorted(other.tools)

    def tool(self, name: str, description: str, schema: dict | None = None,
             permission: str = "read", timeout_s: float = 10.0):
        def deco(fn):
            self.register(Tool(name, description, fn, schema or {}, permission, timeout_s)); return fn
        return deco

    def describe(self) -> str:
        lines = []
        for t in self.tools.values():
            args = ", ".join(f"{k}:{v.get('type','string')}{'*' if v.get('required') else ''}"
                             for k, v in t.schema.items())
            lines.append(f"- {t.name}({args}) [{t.permission}] {t.description}")
        return "\n".join(lines)

    def _validate(self, tool: Tool, args: dict) -> None:
        for key, spec in tool.schema.items():
            if spec.get("required") and key not in args:
                raise ToolError(f"{tool.name}: missing required arg '{key}'")
            if key in args and spec.get("type") in _TYPES:
                want = _TYPES[spec["type"]]
                if spec["type"] in ("number", "integer") and isinstance(args[key], bool):
                    raise ToolError(f"{tool.name}: arg '{key}' must be {spec['type']}")
                if not isinstance(args[key], want):
                    raise ToolError(f"{tool.name}: arg '{key}' must be {spec['type']}")
            if key in args:
                self._validate_value(tool, key, spec, args[key])
        extra = set(args) - set(tool.schema)
        if extra and tool.schema:
            raise ToolError(f"{tool.name}: unknown args {sorted(extra)}")

    @staticmethod
    def _validate_value(tool: Tool, key: str, spec: dict, value) -> None:
        def bad(why): raise ToolError(f"{tool.name}: arg '{key}' {why}")
        if "enum" in spec and value not in spec["enum"]:
            bad(f"must be one of {spec['enum']!r}")
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if not math.isfinite(value): bad("must be finite")
            if "minimum" in spec and value < spec["minimum"]: bad(f"< minimum {spec['minimum']}")
            if "maximum" in spec and value > spec["maximum"]: bad(f"> maximum {spec['maximum']}")
        if isinstance(value, str):
            if "minLength" in spec and len(value) < spec["minLength"]: bad("too short")
            if "maxLength" in spec and len(value) > spec["maxLength"]: bad("too long")
            if "pattern" in spec:
                if len(spec["pattern"]) > 200: bad("pattern too long")
                try: ok = re.fullmatch(spec["pattern"], value)
                except re.error as e: bad(f"has bad pattern ({e})")
                if not ok: bad("does not match pattern")
        if isinstance(value, list):
            if "minItems" in spec and len(value) < spec["minItems"]: bad("too few items")
            if "maxItems" in spec and len(value) > spec["maxItems"]: bad("too many items")

    def call(self, name: str, args: dict | None = None, *, approved: bool = False):
        if args is None: args = {}
        if not isinstance(args, dict): raise ToolError("args must be an object")
        tool = self.tools.get(name)
        if not tool: raise ToolError(f"unknown tool '{name}'")
        if tool.permission == "dangerous":
            check_action(name, approved=approved) if name in _approval_names() else None
            if not approved:
                raise GuardrailBlocked(f"tool '{name}' is dangerous; needs approval")
        self._validate(tool, args)
        entry = {"tool": name, "args": redact(json.dumps(args, default=str))[:300], "ok": False}
        ex = ThreadPoolExecutor(max_workers=1)
        try:
            result = ex.submit(tool.func, **args).result(timeout=tool.timeout_s)
            entry["ok"] = True
            return result
        except GuardrailBlocked:
            raise
        except FuturesTimeout:
            # shutdown(wait=True) here would block until the hung tool
            # finishes, making the timeout meaningless.
            raise ToolError(f"{name}: timed out after {tool.timeout_s}s")
        except ToolError:
            raise
        except Exception as e:  # tool bug: feed back, don't kill the run; redact
            raise ToolError(f"{name}: {redact(str(e))[:300]}") from e
        finally:
            ex.shutdown(wait=False, cancel_futures=True)
            self.audit.append(entry)

def _approval_names():
    from .guardrails import APPROVAL_ACTIONS
    return APPROVAL_ACTIONS

# --- safe built-ins -------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
def _eval(node, depth=0):
    if depth > 50: raise ToolError("calculator: expression too deep")
    if isinstance(node, ast.Expression): return _eval(node.body, depth+1)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) \
            and not isinstance(node.value, bool):
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ToolError("calculator: non-finite number")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left, depth+1), _eval(node.right, depth+1)
        if isinstance(node.op, ast.Pow):
            # 9**9**9 would hang/OOM; bound result size before computing.
            if abs(right) > 1000 or (abs(left) > 1 and right > 0
                    and right * math.log10(abs(left)) > 1000):
                raise ToolError("calculator: power result too large")
        try:
            out = _OPS[type(node.op)](left, right)
        except (ZeroDivisionError, OverflowError) as e:
            raise ToolError(f"calculator: {e}") from e
        if isinstance(out, int) and out.bit_length() > 4096:
            raise ToolError("calculator: result too large")
        if isinstance(out, float) and not math.isfinite(out):
            raise ToolError("calculator: non-finite result")
        if isinstance(out, complex):
            raise ToolError("calculator: complex result not supported")
        return out
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand, depth+1))
    raise ToolError("calculator: only arithmetic allowed")

def _calculate(expression: str):
    if len(expression) > 200: raise ToolError("calculator: expression too long")
    depth = peak = 0
    for ch in expression:
        depth += (ch == "(") - (ch == ")")
        peak = max(peak, depth)
        if depth < 0: raise ToolError("calculator: unbalanced parentheses")
    if peak > 50: raise ToolError("calculator: expression too deep")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as e:
        raise ToolError(f"calculator: bad expression ({e})") from e
    if sum(1 for _ in ast.walk(tree)) > 100:
        raise ToolError("calculator: expression too complex")
    return _eval(tree)

def builtin_registry(sandbox_root: str | Path | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    root = Path(sandbox_root).resolve() if sandbox_root else Path.cwd()

    @reg.tool("calculator", "Evaluate an arithmetic expression",
              {"expression": {"type": "string", "required": True}})
    def calculator(expression: str):
        return _calculate(expression)

    @reg.tool("clock", "Current local date/time ISO")
    def clock():
        return datetime.datetime.now().astimezone().isoformat(timespec="seconds")

    @reg.tool("text_stats", "Word/char/sentence counts",
              {"text": {"type": "string", "required": True}})
    def text_stats(text: str):
        return {"chars": len(text), "words": len(text.split()),
                "sentences": sum(text.count(c) for c in ".!?")}

    @reg.tool("read_file", "Read a text file inside the sandbox root",
              {"path": {"type": "string", "required": True}})
    def read_file(path: str):
        target = (root / path).resolve()
        if root not in target.parents:
            raise ToolError("read_file: path escapes sandbox")
        if not target.is_file(): raise ToolError("read_file: not a file")
        try:
            with target.open(encoding="utf-8") as f: return f.read(20000)
        except (OSError, UnicodeDecodeError) as e:
            raise ToolError(f"read_file: {e}") from e

    @reg.tool("delete_file", "Delete a file inside the sandbox (dangerous)",
              {"path": {"type": "string", "required": True}}, permission="dangerous")
    def delete_file(path: str):
        target = (root / path).resolve()
        if root not in target.parents:
            raise ToolError("delete_file: path escapes sandbox")
        if not target.is_file(): raise ToolError("delete_file: not a file")
        target.unlink(); return f"deleted {path}"
    return reg
