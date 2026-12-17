"""Core types: messages, budget, tracing. Stdlib only, clean-room."""
from __future__ import annotations
import math, re, time, uuid
from dataclasses import dataclass, field, asdict

def est_tokens(text: str) -> int:
    return max(1, (len(str(text)) + 3) // 4)

@dataclass
class StreamChunk:
    text: str
    model: str = ""
    done: bool = False
    tokens: int = 0
    tool_calls: list = field(default_factory=list)  # assembled native calls (final chunk)

def chunk_text(text: str, max_chars: int = 24) -> list[str]:
    """Word-preserving chunks for streaming stubs; join() restores text."""
    if max_chars < 1: raise ValueError("max_chars must be >= 1")
    text = str(text)
    out, cur = [], ""
    for tok in re.findall(r"[^ ]+ *| +", text):
        while len(tok) > max_chars:            # one huge token: hard-split
            room = max_chars - len(cur)
            cur += tok[:room]; tok = tok[room:]
            out.append(cur); cur = ""
        if len(cur) + len(tok) > max_chars and cur:
            out.append(cur); cur = tok
        else:
            cur += tok
    if cur: out.append(cur)
    return out

def truncate_text(text: str, max_chars: int) -> str:
    """Cap ``text`` at ``max_chars`` keeping head + tail (errors and
    summaries usually live at the ends). Output never exceeds the cap;
    the marker states exactly how many chars were omitted."""
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 32:
        raise ValueError("max_chars must be an int >= 32")
    text = str(text)
    if len(text) <= max_chars:
        return text
    # Marker length depends on the omitted count; iterate once to fix it.
    omitted = len(text)
    for _ in range(3):
        marker = f"\n...[truncated {omitted} chars]...\n"
        keep = max_chars - len(marker)
        if len(text) - keep == omitted:
            break
        omitted = len(text) - keep
    head = keep * 2 // 3
    return text[:head] + marker + text[-(keep - head):]

@dataclass
class Message:
    role: str  # system|user|assistant|tool
    content: str
    name: str = ""
    tool_calls: list = field(default_factory=list)  # native calls (assistant turn)
    tool_call_id: str = ""                          # native result linkage (tool turn)

@dataclass
class Budget:
    max_tokens: int = 100_000
    max_cost_usd: float = 1.0
    max_steps: int = 25
    used_tokens: int = 0
    used_cost_usd: float = 0.0
    used_steps: int = 0
    def __post_init__(self):
        if self.max_tokens <= 0 or self.max_steps <= 0 or self.max_cost_usd < 0:
            raise ValueError("budget caps must be positive")
    def charge(self, tokens: int, cost: float = 0.0) -> None:
        if isinstance(tokens, bool) or not isinstance(tokens, (int, float)) \
                or tokens < 0 or not math.isfinite(tokens):
            raise ValueError("tokens must be a finite number >= 0")
        if not isinstance(cost, (int, float)) or cost < 0 or not math.isfinite(cost):
            raise ValueError("cost must be a finite number >= 0")
        self.used_tokens += tokens; self.used_cost_usd += cost; self.used_steps += 1
        if self.used_tokens > self.max_tokens: raise BudgetExceeded(f"token budget {self.max_tokens}")
        if self.used_cost_usd > self.max_cost_usd: raise BudgetExceeded(f"cost budget ${self.max_cost_usd}")
        if self.used_steps > self.max_steps: raise BudgetExceeded(f"step budget {self.max_steps}")
    def remaining(self) -> dict:
        return {"tokens": self.max_tokens - self.used_tokens,
                "cost_usd": round(self.max_cost_usd - self.used_cost_usd, 6),
                "steps": self.max_steps - self.used_steps}

class BudgetExceeded(RuntimeError): pass
class GuardrailBlocked(RuntimeError, ValueError): pass  # ValueError: bad endpoint/input
class ToolError(RuntimeError): pass

@dataclass
class Trace:
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    events: list = field(default_factory=list)
    def log(self, kind: str, **data) -> None:
        self.events.append({"t": round(time.time(), 3), "kind": kind, **data})
    def summary(self) -> dict:
        kinds: dict = {}
        for e in self.events: kinds[e["kind"]] = kinds.get(e["kind"], 0) + 1
        return {"run_id": self.run_id, "events": len(self.events), "kinds": kinds}
    def to_dict(self) -> dict: return asdict(self)
