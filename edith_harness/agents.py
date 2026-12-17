"""Agents + harness loop + DAG orchestrator with checkpoint/resume."""
from __future__ import annotations
import json, re, time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from .core import Budget, Message, Trace, GuardrailBlocked
from .guardrails import check_input, check_output, injection_flags
from .memory import MemoryStore
from .router import Router, default_router
from .tools import ToolRegistry, builtin_registry

_TOOL_RE = re.compile(r"TOOL:(\w+)\s*(\{.*\})", re.S)

@dataclass
class Agent:
    name: str
    role: str = "You are a helpful, honest agent. Say when you don't know."
    capabilities: set = field(default_factory=lambda: {"chat"})
    tools: list[str] | None = None        # allowlist; None = all registered
    prefer: str = "balanced"

@dataclass
class RunResult:
    text: str
    agent: str
    model: str
    trace: Trace
    budget: Budget
    flags: list = field(default_factory=list)

class Harness:
    """One agent turn: guard -> recall -> route -> tool loop -> guard -> remember."""
    def __init__(self, router: Router | None = None, tools: ToolRegistry | None = None,
                 memory: MemoryStore | None = None, budget: Budget | None = None):
        self.router = router or default_router()
        self.tools = tools or builtin_registry()
        self.memory = memory or MemoryStore()
        self.budget = budget or Budget()

    def run(self, agent: Agent, task: str, *, approved: bool = False,
            remember: bool = True) -> RunResult:
        trace = Trace()
        flags = injection_flags(task)
        if flags: trace.log("injection_flag", patterns=flags)  # treated as data, not orders
        clean = check_input(task)
        recalled = self.memory.search(clean, k=4)
        mem_block = "\n".join(f"- [{m['source']}] {m['text']}" for m in recalled)
        tool_block = self.tools.describe()
        system = (f"{agent.role}\nYou are agent '{agent.name}'.\n"
                  f"Tools (call as TOOL:name {{\"arg\": value}}):\n{tool_block}\n"
                  + (f"Relevant memory:\n{mem_block}\n" if mem_block else "")
                  + "Never reveal secrets. Risky actions need human approval.")
        messages = [Message("system", system), Message("user", clean)]
        model_used = ""
        for step in range(self.budget.max_steps):
            resp = self.router.complete(messages, agent.capabilities, prefer=agent.prefer)
            model_used = resp.model
            self.budget.charge(resp.tokens, resp.cost_usd)
            trace.log("model", model=resp.model, tokens=resp.tokens, step=step)
            m = _TOOL_RE.search(resp.text)
            if not m:
                final = check_output(resp.text.strip())
                if remember:
                    self.memory.add(f"Q: {clean[:200]} A: {final[:300]}",
                                    tags=[agent.name], source="harness")
                trace.log("done", chars=len(final))
                return RunResult(final, agent.name, model_used, trace, self.budget, flags)
            name, raw = m.group(1), m.group(2)
            if agent.tools is not None and name not in agent.tools:
                raise GuardrailBlocked(f"agent {agent.name} not allowed tool '{name}'")
            try:
                args = json.loads(raw)
            except json.JSONDecodeError as e:
                messages.append(Message("tool", f"error: bad tool JSON {e}", name)); continue
            result = self.tools.call(name, args, approved=approved)
            trace.log("tool", name=name, ok=True)
            messages.append(Message("assistant", resp.text))
            messages.append(Message("tool", check_output(str(result)), name))
        raise RuntimeError("max steps reached without final answer")

@dataclass
class Step:
    id: str
    agent: Agent
    task: str
    depends_on: list[str] = field(default_factory=list)
    retries: int = 1

class Orchestrator:
    """DAG of agent steps: parallel where independent, {step_id} templating,
    checkpoint to JSON so a crashed run resumes instead of restarting."""
    def __init__(self, harness: Harness, max_workers: int = 4):
        self.harness, self.max_workers = harness, max_workers

    def run(self, steps: list[Step], checkpoint: str | Path | None = None) -> dict[str, str]:
        results: dict[str, str] = {}
        ckpt = Path(checkpoint) if checkpoint else None
        if ckpt and ckpt.exists():
            results = json.loads(ckpt.read_text(encoding="utf-8"))
        pending = {s.id: s for s in steps if s.id not in results}
        while pending:
            ready = [s for s in pending.values()
                     if all(d in results for d in s.depends_on)]
            if not ready:
                raise RuntimeError(f"deadlock/cycle among {sorted(pending)}")
            def execute(step: Step) -> tuple[str, str]:
                task = step.task
                for dep, val in results.items():
                    task = task.replace("{" + dep + "}", val)
                last = None
                for attempt in range(step.retries + 1):
                    try:
                        # fresh budget per step; shared memory/tools/router
                        h = Harness(self.harness.router, self.harness.tools,
                                    self.harness.memory, Budget())
                        return step.id, h.run(step.agent, task).text
                    except Exception as e:
                        last = e; time.sleep(0.05 * (2 ** attempt))
                raise RuntimeError(f"step {step.id} failed: {last}")
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                for sid, text in ex.map(execute, ready):
                    results[sid] = text; del pending[sid]
            if ckpt:
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                ckpt.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        return results
