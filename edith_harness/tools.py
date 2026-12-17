"""Tool registry: schema validation, permission tiers, timeout, audit log."""
from __future__ import annotations
import ast, datetime, json, operator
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

    def register(self, tool: Tool) -> Tool:
        self.tools[tool.name] = tool; return tool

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
        extra = set(args) - set(tool.schema)
        if extra and tool.schema:
            raise ToolError(f"{tool.name}: unknown args {sorted(extra)}")

    def call(self, name: str, args: dict | None = None, *, approved: bool = False):
        args = args or {}
        tool = self.tools.get(name)
        if not tool: raise ToolError(f"unknown tool '{name}'")
        if tool.permission == "dangerous":
            check_action(name, approved=approved) if name in _approval_names() else None
            if not approved:
                raise GuardrailBlocked(f"tool '{name}' is dangerous; needs approval")
        self._validate(tool, args)
        entry = {"tool": name, "args": redact(json.dumps(args, default=str))[:300], "ok": False}
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                result = ex.submit(tool.func, **args).result(timeout=tool.timeout_s)
            entry["ok"] = True
            return result
        except FuturesTimeout:
            raise ToolError(f"{name}: timed out after {tool.timeout_s}s")
        finally:
            self.audit.append(entry)

def _approval_names():
    from .guardrails import APPROVAL_ACTIONS
    return APPROVAL_ACTIONS

# --- safe built-ins -------------------------------------------------------
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}
def _eval(node):
    if isinstance(node, ast.Expression): return _eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)): return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolError("calculator: only arithmetic allowed")

def builtin_registry(sandbox_root: str | Path | None = None) -> ToolRegistry:
    reg = ToolRegistry()
    root = Path(sandbox_root).resolve() if sandbox_root else Path.cwd()

    @reg.tool("calculator", "Evaluate an arithmetic expression",
              {"expression": {"type": "string", "required": True}})
    def calculator(expression: str):
        return _eval(ast.parse(expression, mode="eval"))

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
        if root not in target.parents and target != root:
            raise ToolError("read_file: path escapes sandbox")
        return target.read_text(encoding="utf-8")[:20000]

    @reg.tool("delete_file", "Delete a file inside the sandbox (dangerous)",
              {"path": {"type": "string", "required": True}}, permission="dangerous")
    def delete_file(path: str):
        target = (root / path).resolve()
        if root not in target.parents:
            raise ToolError("delete_file: path escapes sandbox")
        target.unlink(); return f"deleted {path}"
    return reg
