"""Agents + harness loop + DAG orchestrator with checkpoint/resume."""
from __future__ import annotations
import json, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from .core import Budget, Message, StreamChunk, Trace, GuardrailBlocked, ToolError, chunk_text
from .guardrails import check_input, check_output, injection_flags
from .memory import MemoryStore
from .router import Router, default_router
from .tools import ToolRegistry, builtin_registry

_TOOL_RE = re.compile(r"TOOL:(\w+)\s*")

def _parse_tool_call(text: str):
    """First TOOL:name {json} in text; raw_decode so trailing prose or a
    second call cannot corrupt the args (greedy regex did)."""
    m = _TOOL_RE.search(text)
    if not m: return None
    brace = text.find("{", m.end())
    if brace == -1: return m.group(1), None, "missing JSON args"
    try:
        args, _ = json.JSONDecoder().raw_decode(text[brace:])
    except json.JSONDecodeError as e:
        return m.group(1), None, f"bad tool JSON {e}"
    return m.group(1), args, None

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
                 memory: MemoryStore | None = None, budget: Budget | None = None,
                 plugins=None):
        self.router = router or default_router()
        self.tools = tools or builtin_registry()
        self.memory = memory or MemoryStore()
        self.budget = budget or Budget()
        self.plugins = plugins
        if plugins is not None:  # PluginRegistry; atomic install, see plugins.py
            plugins.install_into(self.tools, self.router)

    def run(self, agent: Agent, task: str, *, approved: bool = False,
            remember: bool = True) -> RunResult:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        if len(task) > 100_000: raise ValueError("task too long (100k cap)")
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
            parsed = _parse_tool_call(resp.text)
            if not parsed:
                final = check_output(resp.text.strip())
                if remember:
                    self.memory.add(f"Q: {clean[:200]} A: {final[:300]}",
                                    tags=[agent.name], source="harness")
                trace.log("done", chars=len(final))
                return RunResult(final, agent.name, model_used, trace, self.budget, flags)
            name, args, err = parsed
            if agent.tools is not None and name not in agent.tools:
                raise GuardrailBlocked(f"agent {agent.name} not allowed tool '{name}'")
            if err:
                messages.append(Message("assistant", resp.text))
                messages.append(Message("tool", f"error: {err}", name)); continue
            try:
                result = self.tools.call(name, args, approved=approved)
            except ToolError as e:
                # Feed tool failures back so the model can recover instead
                # of killing the run; GuardrailBlocked still propagates.
                trace.log("tool", name=name, ok=False)
                messages.append(Message("assistant", resp.text))
                messages.append(Message("tool", f"error: {e}", name)); continue
            trace.log("tool", name=name, ok=True)
            messages.append(Message("assistant", resp.text))
            messages.append(Message("tool", check_output(str(result)), name))
        raise RuntimeError("max steps reached without final answer")

    def run_stream(self, agent: Agent, task: str, *, approved: bool = False,
                   remember: bool = True, max_chars: int = 24):
        """Safe streaming stub: the full guarded run (tool loop + output
        redaction) completes first, then the final text streams in chunks.
        For truly incremental raw model text use Router.stream() — see
        streaming.py for why that path cannot redact split secrets."""
        result = self.run(agent, task, approved=approved, remember=remember)
        for piece in chunk_text(result.text, max_chars):
            yield StreamChunk(piece, result.model)
        yield StreamChunk("", result.model, done=True,
                          tokens=result.budget.used_tokens)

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
        if max_workers < 1: raise ValueError("max_workers must be >= 1")
        self.harness, self.max_workers = harness, max_workers

    def run(self, steps: list[Step], checkpoint: str | Path | None = None) -> dict[str, str]:
        ids = [s.id for s in steps]
        if len(ids) != len(set(ids)): raise ValueError("duplicate step ids")
        for s in steps:
            if s.retries < 0: raise ValueError(f"step {s.id}: retries must be >= 0")
            unknown = set(s.depends_on) - set(ids)
            if unknown: raise ValueError(f"step {s.id}: unknown deps {sorted(unknown)}")
        results: dict[str, str] = {}
        ckpt = Path(checkpoint) if checkpoint else None
        if ckpt and ckpt.exists():
            try: saved = json.loads(ckpt.read_text(encoding="utf-8"))
            except json.JSONDecodeError as e:
                raise ValueError(f"corrupt checkpoint {ckpt}: {e}") from e
            if isinstance(saved, dict):
                results = {k: v for k, v in saved.items()
                           if k in ids and isinstance(v, str)}
        pending = {s.id: s for s in steps if s.id not in results}
        while pending:
            ready = [s for s in pending.values()
                     if all(d in results for d in s.depends_on)]
            if not ready:
                raise RuntimeError(f"deadlock/cycle among {sorted(pending)}")
            def execute(step: Step) -> tuple[str, str]:
                # single-pass: substituted values are never re-scanned
                task = re.sub(r"\{(\w+)\}",
                              lambda m: results.get(m.group(1), m.group(0)), step.task)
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
            errors = []
            with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
                futs = {ex.submit(execute, s): s for s in ready}
                for fut in as_completed(futs):
                    try:
                        sid, text = fut.result()
                        results[sid] = text; del pending[sid]
                    except Exception as e:
                        errors.append(e)
            if ckpt:  # persist partial progress even when a sibling failed
                ckpt.parent.mkdir(parents=True, exist_ok=True)
                tmp = ckpt.with_suffix(ckpt.suffix + ".tmp")
                tmp.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
                tmp.replace(ckpt)
            if errors: raise errors[0]
        return results
