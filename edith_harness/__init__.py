"""E.D.I.T.H Harness — clean-room multi-agent harness. Stdlib only."""
from .core import (Budget, BudgetExceeded, GuardrailBlocked, Message, StreamChunk,
                   ToolError, Trace, chunk_text)
from .guardrails import (check_action, check_input, check_output, injection_flags,
                         redact, validate_endpoint)
from .protocol import ToolCall, parse_tool_calls, tool_prompt, tools_to_json_schema
from .memory import MemoryStore
from .tools import Tool, ToolRegistry, builtin_registry
from .router import (CircuitBreaker, CostTracker, EchoProvider, ModelCard,
                     OpenAICompatProvider, Response, Router, RuleProvider, default_router)
from .agents import Agent, Harness, Orchestrator, RunResult, Step
from .eval import (Case, builtin_datasets, compare, load_dataset, run_dataset,
                   run_eval, save_dataset)
from .plugins import Plugin, PluginContext, PluginError, PluginRegistry, load_plugin_module
from .streaming import collect, parse_sse, stream_provider, stream_router
from .team import ROLES, DevTeam, Role, TeamReport, security_gate

__version__ = "1.3.0"
__all__ = [n for n in dir() if not n.startswith("_")]
