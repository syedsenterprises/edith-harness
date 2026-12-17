"""Plugins: explicit, validated bundles of tools + models.

Lifecycle hooks: a plugin may observe/veto harness events
(``before_run``, ``after_run``, ``before_tool``, ``after_tool``) via
``hooks={event: fn}``. Returning ``False`` from a ``before_*`` hook vetoes
the run/tool. Hooks can never *approve* anything — dangerous-tool approval
stays with the human flag, so a plugin cannot widen its own permissions.
Plugins may also declare ``requires=[other_plugin_names]``; install fails
atomically if a requirement is missing or disabled.

Security model: nothing is auto-loaded. A plugin runs only when code the
operator controls registers it, or when the operator explicitly calls
discover_entry_points() / load_plugin_module(). Installing is atomic: tools
and models are staged and collision-checked first, so a plugin that raises
half-way or clashes with an existing tool changes nothing.
"""
from __future__ import annotations
import importlib, re
from dataclasses import dataclass, field
from typing import Callable
from .core import ToolError
from .tools import Tool, ToolRegistry

_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+([-.+][0-9A-Za-z.-]+)?$")
ENTRY_POINT_GROUP = "edith_harness.plugins"
HOOK_EVENTS = ("before_run", "after_run", "before_tool", "after_tool")

class PluginError(RuntimeError):
    pass

@dataclass
class Plugin:
    name: str
    version: str = "0.1.0"
    description: str = ""
    tools: list[Tool] = field(default_factory=list)
    models: list = field(default_factory=list)          # list[ModelCard]
    register: Callable[["PluginContext"], None] | None = None  # staging hook
    hooks: dict = field(default_factory=dict)      # event -> callable(payload)
    requires: list[str] = field(default_factory=list)  # other plugin names
    def __post_init__(self):
        if not _NAME_RE.match(str(self.name)):
            raise PluginError(f"bad plugin name {self.name!r} (lowercase, 2-64 chars)")
        if not _VERSION_RE.match(str(self.version)):
            raise PluginError(f"bad plugin version {self.version!r} (want X.Y.Z)")
        for event, fn in (self.hooks or {}).items():
            if event not in HOOK_EVENTS:
                raise PluginError(f"unknown hook event {event!r} (want {HOOK_EVENTS})")
            if not callable(fn):
                raise PluginError(f"hook {event!r} is not callable")
        for req in self.requires or []:
            if not _NAME_RE.match(str(req)) or req == self.name:
                raise PluginError(f"bad requires entry {req!r}")
    def manifest(self) -> dict:
        return {"name": self.name, "version": self.version,
                "description": self.description,
                "tools": [t.name for t in self.tools],
                "models": [m.name for m in self.models],
                # hook-provided tools/models are only known at install time
                "register_hook": self.register is not None,
                "hooks": sorted(self.hooks or {}),
                "requires": list(self.requires or [])}

class PluginContext:
    """Staging area handed to Plugin.register; nothing here is live yet."""
    def __init__(self):
        self.tools = ToolRegistry()
        self.models: list = []
    def tool(self, *a, **kw):
        return self.tools.tool(*a, **kw)
    def add_model(self, card) -> None:
        self.models.append(card)

class PluginRegistry:
    def __init__(self):
        self._plugins: dict[str, Plugin] = {}
        self._disabled: set[str] = set()

    def register(self, plugin: Plugin, *, replace: bool = False) -> Plugin:
        if not isinstance(plugin, Plugin):
            raise PluginError("register() wants a Plugin")
        if plugin.name in self._plugins and not replace:
            raise PluginError(f"plugin '{plugin.name}' already registered")
        self._plugins[plugin.name] = plugin
        return plugin

    def get(self, name: str) -> Plugin:
        try:
            return self._plugins[name]
        except KeyError:
            raise PluginError(f"unknown plugin '{name}'") from None

    def names(self) -> list[str]:
        return sorted(self._plugins)

    def enable(self, name: str) -> None:
        self.get(name); self._disabled.discard(name)

    def disable(self, name: str) -> None:
        self.get(name); self._disabled.add(name)

    def is_enabled(self, name: str) -> bool:
        return name in self._plugins and name not in self._disabled

    def manifest(self) -> list[dict]:
        return [{**p.manifest(), "enabled": self.is_enabled(p.name)}
                for p in (self._plugins[n] for n in self.names())]

    def emit(self, event: str, payload: dict):
        """Run enabled plugins' hooks for ``event`` in name order. Returns
        False if any hook vetoes (before_* only has effect), else None.
        A raising hook is a PluginError — never silently ignored, since a
        broken audit/veto hook must not look like approval."""
        if event not in HOOK_EVENTS:
            raise PluginError(f"unknown hook event {event!r}")
        for name in self.names():
            if not self.is_enabled(name):
                continue
            fn = (self._plugins[name].hooks or {}).get(event)
            if fn is None:
                continue
            try:
                if fn(dict(payload)) is False:
                    return False
            except PluginError:
                raise
            except Exception as e:
                raise PluginError(f"plugin '{name}' hook {event} failed: {e}") from e
        return None

    def install_into(self, tools: ToolRegistry, router=None) -> dict:
        """Atomically install every enabled plugin's tools (and models, if a
        router is given). Any clash or hook failure installs nothing."""
        for name in self.names():           # dependency check, before staging
            if not self.is_enabled(name):
                continue
            for req in self._plugins[name].requires or []:
                if not self.is_enabled(req):
                    raise PluginError(
                        f"plugin '{name}' requires '{req}' (missing or disabled)")
        staged_tools: list[Tool] = []
        staged_models: list = []
        for name in self.names():
            if not self.is_enabled(name):
                continue
            plugin = self._plugins[name]
            ctx = PluginContext()
            if plugin.register is not None:
                try:
                    plugin.register(ctx)
                except Exception as e:
                    raise PluginError(f"plugin '{name}' register hook failed: {e}") from e
            staged_tools += list(plugin.tools) + list(ctx.tools.tools.values())
            staged_models += list(plugin.models) + ctx.models
        # --- validate everything before mutating anything ---
        seen: set[str] = set()
        for t in staged_tools:
            if t.name in seen or t.name in tools:
                raise PluginError(f"tool name collision: '{t.name}'")
            seen.add(t.name)
            ToolRegistry().register(t)  # reuse permission/timeout/name validation
        if staged_models and router is None:
            raise PluginError("plugins provide models but no router was given")
        model_names = {m.name for m in router.models} if router else set()
        for m in staged_models:
            if m.name in model_names:
                raise PluginError(f"model name collision: '{m.name}'")
            model_names.add(m.name)
        # --- commit ---
        for t in staged_tools:
            tools.register(t)
        if router is not None and staged_models:
            from .router import CircuitBreaker
            router.models.extend(staged_models)
            for m in staged_models:
                router.breakers[m.name] = CircuitBreaker()
        return {"tools": [t.name for t in staged_tools],
                "models": [m.name for m in staged_models]}

    def discover_entry_points(self, group: str = ENTRY_POINT_GROUP,
                              _entry_points=None) -> list[str]:
        """Load plugins other packages advertised under `group`. Explicit
        operator action only — entry points are code execution. Each must
        resolve to a Plugin or a zero-arg callable returning one. All or
        nothing: one bad entry point registers none."""
        if _entry_points is None:
            from importlib.metadata import entry_points
            eps = entry_points()
            _entry_points = (eps.select(group=group) if hasattr(eps, "select")
                             else eps.get(group, []))
        loaded, errors = [], []
        for ep in _entry_points:
            try:
                obj = ep.load()
                plugin = obj() if callable(obj) and not isinstance(obj, Plugin) else obj
                if not isinstance(plugin, Plugin):
                    raise PluginError(f"{ep.name}: not a Plugin")
                loaded.append(plugin)
            except Exception as e:
                errors.append(f"{getattr(ep, 'name', ep)}: {e}")
        if errors:
            raise PluginError("entry point load failed: " + "; ".join(errors))
        names = [p.name for p in loaded]
        if len(names) != len(set(names)) or any(n in self._plugins for n in names):
            raise PluginError(f"duplicate plugin in entry points: {sorted(names)}")
        for p in loaded:
            self.register(p)
        return names

def load_plugin_module(spec: str) -> Plugin:
    """Explicit 'package.module:attribute' load. Attribute is a Plugin or a
    zero-arg callable returning one. Never call this on untrusted input."""
    if ":" not in spec:
        raise PluginError("want 'package.module:attribute'")
    mod_name, attr = spec.split(":", 1)
    if not mod_name or not attr.isidentifier():
        raise PluginError("want 'package.module:attribute'")
    try:
        obj = getattr(importlib.import_module(mod_name), attr)
    except (ImportError, AttributeError) as e:
        raise PluginError(f"cannot load {spec!r}: {e}") from e
    try:
        plugin = obj() if callable(obj) and not isinstance(obj, Plugin) else obj
    except Exception as e:
        raise PluginError(f"{spec!r} factory failed: {e}") from e
    if not isinstance(plugin, Plugin):
        raise PluginError(f"{spec!r} is not a Plugin")
    return plugin
