"""Agents + harness loop + DAG orchestrator with checkpoint/resume."""
from __future__ import annotations
import json, re, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from .core import (Budget, Message, StreamChunk, Trace, GuardrailBlocked,
                   ToolError, chunk_text, truncate_text)
from .concurrency import ConcurrencyLimiter
from .guardrails import check_input, check_output, injection_flags, jailbreak_flags
from .memory import MemoryStore
from .protocol import (PROTOCOLS, normalize_tool_calls, parse_tool_calls,
                       tool_prompt, tools_to_json_schema)
from .router import Router, default_router
from .tools import ToolRegistry, builtin_registry

@dataclass
class Agent:
    name: str
    role: str = "You are a helpful, honest agent. Say when you don't know."
    capabilities: set = field(default_factory=lambda: {"chat"})
    tools: list[str] | None = None        # allowlist; None = all registered
    prefer: str = "balanced"
    # auto: send native schemas AND accept text/JSON/native calls.
    # native: schemas only, consume response.tool_calls (strict).
    # text/json: prompt-only protocols for providers without native support.
    tool_protocol: str = "auto"
    # Native tool_choice: auto | none (model may not call tools; any call
    # it emits anyway is dropped) | required | a specific tool name.
    tool_choice: str = "auto"
    def __post_init__(self):
        if self.tool_protocol not in PROTOCOLS:
            raise ValueError(f"tool_protocol must be one of {PROTOCOLS}")
        if not isinstance(self.tool_choice, str) or not re.fullmatch(
                r"[A-Za-z_][\w.-]*", self.tool_choice or ""):
            raise ValueError("tool_choice must be auto|none|required|<tool name>")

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
                 plugins=None, _plugins_installed=False, *,
                 max_concurrent_runs: int | None = None,
                 limiter: ConcurrencyLimiter | None = None,
                 logger=None, redact_pii_output: bool = False,
                 max_tool_result_chars: int | None = 8000):
        self.router = router or default_router()
        self.tools = tools or builtin_registry()
        self.memory = memory or MemoryStore()
        self.budget = budget or Budget()
        self.plugins = plugins
        self.logger = logger            # StructuredLogger or None
        self.redact_pii_output = redact_pii_output
        # Tool output is untrusted and unbounded (a file read / API dump can
        # blow the context + budget in one step). Cap what re-enters the
        # loop, head+tail; None disables. Redaction runs BEFORE truncation
        # so a cut can never leave half a secret behind.
        if max_tool_result_chars is not None and (
                isinstance(max_tool_result_chars, bool)
                or not isinstance(max_tool_result_chars, int)
                or max_tool_result_chars < 64):
            raise ValueError("max_tool_result_chars must be None or an int >= 64")
        self.max_tool_result_chars = max_tool_result_chars
        if limiter is not None and max_concurrent_runs is not None:
            raise ValueError("pass limiter or max_concurrent_runs, not both")
        self.limiter = limiter or (ConcurrencyLimiter(max_concurrent_runs)
                                   if max_concurrent_runs is not None else None)
        if plugins is not None and not _plugins_installed:
            plugins.install_into(self.tools, self.router)  # atomic, see plugins.py

    def _emit_hook(self, event: str, payload: dict):
        """Plugin lifecycle hooks (observe / veto). A hook returning False
        vetoes before_run/before_tool; hooks can never approve anything —
        approval stays with the human ``approved`` flag. Hook failures are
        surfaced, not swallowed, except after_* observers."""
        if self.plugins is None:
            return None
        return self.plugins.emit(event, payload)

    def run(self, agent: Agent, task: str, *, approved: bool = False,
            remember: bool = True) -> RunResult:
        if self.limiter is not None:
            with self.limiter.slot():
                return self._run(agent, task, approved=approved,
                                 remember=remember)
        return self._run(agent, task, approved=approved, remember=remember)

    def _log(self, kind, **fields):
        if self.logger is not None:
            self.logger.event(kind, **fields)

    def _run(self, agent: Agent, task: str, *, approved: bool = False,
             remember: bool = True) -> RunResult:
        if not isinstance(task, str) or not task.strip():
            raise ValueError("task must be a non-empty string")
        if len(task) > 100_000: raise ValueError("task too long (100k cap)")
        trace = Trace()
        flags = injection_flags(task) + jailbreak_flags(task)
        if flags:
            trace.log("injection_flag", patterns=flags)  # treated as data, not orders
            self._log("guardrail_flag", run_id=trace.run_id, agent=agent.name,
                      patterns=flags)
        self._log("run_start", run_id=trace.run_id, agent=agent.name,
                  task_chars=len(task))
        clean = check_input(task)
        if self._emit_hook("before_run", {"agent": agent.name, "task": clean}) is False:
            raise GuardrailBlocked("run vetoed by plugin hook")
        recalled = self.memory.search(clean, k=4)
        mem_block = "\n".join(f"- [{m['source']}] {m['text']}" for m in recalled)
        proto = agent.tool_protocol
        system = (f"{agent.role}\nYou are agent '{agent.name}'.\n"
                  + tool_prompt(self.tools, proto) + "\n"
                  + (f"Relevant memory:\n{mem_block}\n" if mem_block else "")
                  + "Never reveal secrets. Risky actions need human approval.")
        messages = [Message("system", system), Message("user", clean)]
        # Native/auto: schemas go in the request, filtered by the allowlist
        # so the model is never even shown tools it may not call.
        schemas = (tools_to_json_schema(self.tools, agent.tools)
                   if proto in ("auto", "native")
                   and agent.tool_choice != "none" else None)
        model_used = ""
        for step in range(self.budget.max_steps):
            resp = self.router.complete(messages, agent.capabilities,
                                        prefer=agent.prefer, tools=schemas,
                                        tool_choice=agent.tool_choice)
            model_used = resp.model
            self.budget.charge(resp.tokens, resp.cost_usd)
            trace.log("model", model=resp.model, tokens=resp.tokens, step=step)
            calls = normalize_tool_calls(getattr(resp, "tool_calls", None))
            if agent.tool_choice == "none":
                calls = []      # enforced harness-side, whatever model emitted
            if not calls and proto != "native" and agent.tool_choice != "none":
                calls = parse_tool_calls(resp.text or "", proto)
            elif not calls and proto == "native" and resp.text \
                    and agent.tool_choice != "none":
                calls = parse_tool_calls(resp.text, "native")  # envelope in text
            if not calls:
                final = check_output((resp.text or "").strip(),
                                     pii=self.redact_pii_output)
                if remember:
                    self.memory.add(f"Q: {clean[:200]} A: {final[:300]}",
                                    tags=[agent.name], source="harness")
                trace.log("done", chars=len(final))
                self._log("run_done", run_id=trace.run_id, agent=agent.name,
                          model=model_used, chars=len(final),
                          tokens=self.budget.used_tokens)
                result = RunResult(final, agent.name, model_used, trace,
                                   self.budget, flags)
                self._emit_hook("after_run", {"agent": agent.name,
                                              "text": final, "model": model_used})
                return result
            # Parallel calls: execute every call this turn, one result
            # message each, linked by native call id where present.
            messages.append(Message("assistant", resp.text or "",
                                    tool_calls=[c.to_native() for c in calls]))
            for call in calls:
                if agent.tools is not None and call.name not in agent.tools:
                    raise GuardrailBlocked(
                        f"agent {agent.name} not allowed tool '{call.name}'")
                if call.error or not call.name:
                    trace.log("tool", name=call.name or "?", ok=False)
                    messages.append(Message("tool", f"error: {call.error}",
                                            call.name, tool_call_id=call.id))
                    continue
                if self._emit_hook("before_tool", {"agent": agent.name,
                                                   "tool": call.name,
                                                   "arguments": call.arguments}) is False:
                    raise GuardrailBlocked(f"tool '{call.name}' vetoed by plugin hook")
                try:
                    result = self.tools.call(call.name, call.arguments,
                                             approved=approved)
                except ToolError as e:
                    # Feed tool failures back so the model can recover instead
                    # of killing the run; GuardrailBlocked still propagates.
                    trace.log("tool", name=call.name, ok=False)
                    err = f"error: {e}"
                    if self.max_tool_result_chars is not None:
                        err = truncate_text(err, self.max_tool_result_chars)
                    messages.append(Message("tool", err, call.name,
                                            tool_call_id=call.id))
                    continue
                out = check_output(str(result), pii=self.redact_pii_output)
                truncated = (self.max_tool_result_chars is not None
                             and len(out) > self.max_tool_result_chars)
                if truncated:
                    out = truncate_text(out, self.max_tool_result_chars)
                trace.log("tool", name=call.name, ok=True,
                          chars=len(out), truncated=truncated)
                self._emit_hook("after_tool", {"agent": agent.name,
                                               "tool": call.name, "ok": True})
                self._log("tool_call", run_id=trace.run_id, agent=agent.name,
                          tool=call.name, ok=True)
                messages.append(Message("tool", out, call.name,
                                        tool_call_id=call.id))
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
            except (json.JSONDecodeError, RecursionError) as e:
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
                                    self.harness.memory, Budget(),
                                    plugins=self.harness.plugins,
                                    _plugins_installed=True,
                                    limiter=self.harness.limiter,
                                    logger=self.harness.logger,
                                    redact_pii_output=self.harness.redact_pii_output,
                                    max_tool_result_chars=self.harness.max_tool_result_chars)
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
