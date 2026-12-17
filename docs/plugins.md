# Plugins & the tools registry

A plugin is a validated bundle of tools and/or models. Nothing auto-loads:
a plugin runs only when your code registers it, or when you explicitly call
`discover_entry_points()` / `load_plugin_module()` — both are code execution,
so never feed them untrusted names.

```python
from edith_harness import Agent, Harness, Plugin, PluginRegistry

def register(ctx):                       # staging area, not live yet
    @ctx.tool("shout", "Uppercase text",
              {"text": {"type": "string", "required": True, "maxLength": 100}})
    def shout(text):
        return text.upper()

plugins = PluginRegistry()
plugins.register(Plugin("shout-tools", "1.0.0", "demo", register=register))
h = Harness(plugins=plugins)             # atomic install into tools + router
print(h.tools.call("shout", {"text": "hi"}))   # HI
print(plugins.manifest())                # JSON-safe, no callables
```

Rules that keep this safe:

- **Atomic install.** Tools/models are staged and collision-checked first.
  A name clash or a register hook that raises installs *nothing*.
- **Permission tiers still apply.** A plugin's `dangerous` tool still needs
  `approved=True`; plugins cannot weaken guardrails.
- **Enable/disable** with `plugins.disable("name")` before installing.
- **Models** need a router: `plugins.install_into(tools, router)`.

## Publishing a plugin package

Advertise an entry point in your package's `pyproject.toml`; the target is a
`Plugin` or a zero-arg callable returning one:

```toml
[project.entry-points."edith_harness.plugins"]
shout-tools = "my_package.plugin:make_plugin"
```

The operator opts in explicitly:

```python
plugins = PluginRegistry()
plugins.discover_entry_points()          # all-or-nothing load
# or, without packaging:
from edith_harness import load_plugin_module
plugins.register(load_plugin_module("my_package.plugin:make_plugin"))
```

CLI check: `python -m edith_harness.cli plugins` lists what discovery finds.

## Tools registry extras

`ToolRegistry` rejects duplicate names (pass `replace=True` to override),
validates schema constraints (`enum`, `minimum`/`maximum`,
`minLength`/`maxLength`/`pattern`, `minItems`/`maxItems`), merges other
registries atomically (`reg.merge(other)`), and exports a JSON-schema-ish
`reg.manifest()` for UIs and other harnesses.
