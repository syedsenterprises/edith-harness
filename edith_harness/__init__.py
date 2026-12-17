"""E.D.I.T.H Harness — clean-room multi-agent harness. Stdlib only."""
from .core import (Budget, BudgetExceeded, GuardrailBlocked, Message, StreamChunk,
                   ToolError, Trace, chunk_text, truncate_text)
from .guardrails import (check_action, check_input, check_output, injection_flags,
                         jailbreak_flags, pii_flags, redact, redact_pii,
                         validate_endpoint)
from .protocol import (PROTOCOLS, ToolCall, normalize_tool_calls,
                       parse_tool_calls, tool_prompt, tools_to_json_schema)
from .embeddings import HashEmbedder, cosine, rrf
from .memory import MemoryStore
from .tools import Tool, ToolRegistry, builtin_registry
from .router import (CircuitBreaker, CostTracker, EchoProvider, ModelCard,
                     OpenAICompatProvider, Response, Router, RuleProvider, default_router)
from .agents import Agent, Harness, Orchestrator, RunResult, Step
from .eval import (Case, builtin_datasets, compare, load_dataset, report_html,
                   run_dataset, run_eval, save_dataset, write_report_html)
from .plugins import (HOOK_EVENTS, Plugin, PluginContext, PluginError,
                      PluginRegistry, load_plugin_module)
from .streaming import (ChunkedProvider, Provider, StreamingProvider, collect,
                        ensure_streaming, parse_sse, parse_sse_chunks,
                        redact_stream, stream_provider, stream_router)
from .concurrency import ConcurrencyLimiter, ConcurrencyLimitExceeded
from .observability import JsonFormatter, StructuredLogger, get_logger
from .team import ROLES, DevTeam, Role, TeamReport, security_gate

__version__ = "3.1.0"
__all__ = [n for n in dir() if not n.startswith("_")]
