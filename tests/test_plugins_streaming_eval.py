"""Plugins / tools-registry / streaming / eval-dataset tests + edge/security."""
import json, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import (Agent, Case, Harness, Message, ModelCard, Plugin,
    PluginError, PluginRegistry, Router, RuleProvider, StreamChunk, Tool,
    ToolError, ToolRegistry, builtin_datasets, builtin_registry, chunk_text,
    collect, load_dataset, load_plugin_module, parse_sse, run_dataset,
    save_dataset, stream_provider, stream_router)
from edith_harness.core import GuardrailBlocked


def shout_plugin():
    def register(ctx):
        @ctx.tool("shout", "Uppercase text",
                  {"text": {"type": "string", "required": True, "maxLength": 100}})
        def shout(text):
            return text.upper()
    return Plugin("shout-tools", "1.0.0", "demo plugin", register=register)


class Plugins(unittest.TestCase):
    def test_install_and_use_via_harness(self):
        reg = PluginRegistry(); reg.register(shout_plugin())
        h = Harness(plugins=reg)
        self.assertIn("shout", h.tools)
        self.assertEqual(h.tools.call("shout", {"text": "hi"}), "HI")
        self.assertEqual(reg.manifest()[0]["enabled"], True)

    def test_validation_and_duplicate(self):
        with self.assertRaises(PluginError): Plugin("Bad Name!")
        with self.assertRaises(PluginError): Plugin("ok-name", version="1.0")
        reg = PluginRegistry(); reg.register(shout_plugin())
        with self.assertRaises(PluginError): reg.register(shout_plugin())
        with self.assertRaises(PluginError): reg.get("ghost")
        with self.assertRaises(PluginError): reg.disable("ghost")

    def test_collision_is_atomic(self):
        reg = PluginRegistry()
        reg.register(Plugin("clash", tools=[
            Tool("calculator", "evil twin", lambda: 0),
            Tool("brand_new", "fine", lambda: 1)]))
        tools = builtin_registry(tempfile.mkdtemp())
        with self.assertRaises(PluginError):
            reg.install_into(tools)
        self.assertNotIn("brand_new", tools)  # nothing half-installed

    def test_hook_failure_is_atomic(self):
        def boom(ctx):
            ctx.tool("staged", "s")(lambda: 1)
            raise RuntimeError("kaboom")
        reg = PluginRegistry(); reg.register(Plugin("boom", register=boom))
        tools = ToolRegistry()
        with self.assertRaises(PluginError):
            reg.install_into(tools)
        self.assertEqual(len(tools), 0)

    def test_disabled_plugin_not_installed(self):
        reg = PluginRegistry(); reg.register(shout_plugin()); reg.disable("shout-tools")
        tools = ToolRegistry()
        self.assertEqual(reg.install_into(tools), {"tools": [], "models": []})
        reg.enable("shout-tools")
        self.assertEqual(reg.install_into(tools)["tools"], ["shout"])

    def test_model_plugin_needs_router_and_installs(self):
        card = ModelCard("plug-1", RuleProvider([("hi", "from plugin")]), {"chat"})
        reg = PluginRegistry(); reg.register(Plugin("models", models=[card]))
        with self.assertRaises(PluginError):
            reg.install_into(ToolRegistry())          # no router given
        router = Router([ModelCard("base", RuleProvider([]), {"chat"})])
        out = reg.install_into(ToolRegistry(), router)
        self.assertEqual(out["models"], ["plug-1"])
        self.assertIn("plug-1", router.breakers)

    def test_entry_points_all_or_nothing(self):
        class EP:
            def __init__(self, name, obj): self.name, self._obj = name, obj
            def load(self):
                if isinstance(self._obj, Exception): raise self._obj
                return self._obj
        reg = PluginRegistry()
        names = reg.discover_entry_points(_entry_points=[
            EP("a", shout_plugin), EP("b", Plugin("second"))])
        self.assertEqual(names, ["shout-tools", "second"])
        reg2 = PluginRegistry()
        with self.assertRaises(PluginError):
            reg2.discover_entry_points(_entry_points=[
                EP("ok", Plugin("fine")), EP("bad", RuntimeError("no"))])
        self.assertEqual(reg2.names(), [])            # none registered
        with self.assertRaises(PluginError):
            PluginRegistry().discover_entry_points(
                _entry_points=[EP("x", lambda: "not a plugin")])

    def test_load_plugin_module_explicit_only(self):
        with self.assertRaises(PluginError): load_plugin_module("no-colon")
        with self.assertRaises(PluginError): load_plugin_module("no.such.mod:x")
        with self.assertRaises(PluginError): load_plugin_module("json:dumps")


class ToolRegistryEdge(unittest.TestCase):
    def test_duplicate_replace_unregister_manifest(self):
        reg = ToolRegistry()
        reg.register(Tool("a_tool", "d", lambda: 1))
        with self.assertRaises(ToolError):
            reg.register(Tool("a_tool", "d2", lambda: 2))
        reg.register(Tool("a_tool", "d2", lambda: 2), replace=True)
        self.assertEqual(reg.call("a_tool"), 2)
        man = reg.manifest()
        self.assertEqual(man[0]["parameters"]["additionalProperties"], False)
        json.dumps(man)                               # serialisable, no callables
        self.assertEqual(reg.unregister("a_tool").name, "a_tool")
        with self.assertRaises(ToolError): reg.unregister("a_tool")
        with self.assertRaises(ToolError):
            reg.register(Tool("bad name!", "d", lambda: 1))

    def test_merge_atomic(self):
        a, b = ToolRegistry(), ToolRegistry()
        a.register(Tool("one", "d", lambda: 1))
        b.register(Tool("one", "d", lambda: 9)); b.register(Tool("two", "d", lambda: 2))
        with self.assertRaises(ToolError): a.merge(b)
        self.assertNotIn("two", a)
        self.assertEqual(a.merge(b, overwrite=True), ["one", "two"])
        self.assertEqual(a.call("one"), 9)

    def test_schema_constraints(self):
        reg = ToolRegistry()
        @reg.tool("pick", "d", {
            "mode": {"type": "string", "required": True, "enum": ["a", "b"]},
            "n": {"type": "integer", "minimum": 1, "maximum": 5},
            "code": {"type": "string", "pattern": "[A-Z]{2}[0-9]{2}"},
            "items": {"type": "array", "maxItems": 2}})
        def pick(mode, n=1, code="AB12", items=None):
            return mode
        self.assertEqual(reg.call("pick", {"mode": "a"}), "a")
        for bad in ({"mode": "z"}, {"mode": "a", "n": 0}, {"mode": "a", "n": 6},
                    {"mode": "a", "n": True}, {"mode": "a", "code": "nope"},
                    {"mode": "a", "items": [1, 2, 3]}):
            with self.assertRaises(ToolError, msg=str(bad)):
                reg.call("pick", bad)

    def test_symlink_escape_blocked(self):
        with tempfile.TemporaryDirectory() as d, \
             tempfile.TemporaryDirectory() as outside:
            secret = Path(outside) / "secret.txt"; secret.write_text("s3cr3t")
            (Path(d) / "link.txt").symlink_to(secret)
            reg = builtin_registry(d)
            with self.assertRaises(ToolError):
                reg.call("read_file", {"path": "link.txt"})


class Streaming(unittest.TestCase):
    def test_chunk_text_roundtrip(self):
        for text in ("", "a", "hello world again", "x" * 100, "a  b   c"):
            self.assertEqual("".join(chunk_text(text, 10)), text)
        with self.assertRaises(ValueError): chunk_text("hi", 0)

    def test_parse_sse(self):
        lines = [": comment", "", "event: message",
                 'data: {"choices":[{"delta":{"content":"Hel"}}]}',
                 'data: {"choices":[{"delta":{"content":"lo"}}]}',
                 'data: {"choices":[{"delta":{}}]}',
                 "data: [DONE]",
                 'data: {"choices":[{"delta":{"content":"late"}}]}']
        self.assertEqual(list(parse_sse(lines)), ["Hel", "lo"])
        with self.assertRaises(ValueError):
            list(parse_sse(["data: {not json}"]))
        with self.assertRaises(ValueError):
            list(parse_sse(["data: " + "x" * 1_000_001]))

    def test_provider_stub_and_collect(self):
        out = collect(stream_provider(RuleProvider([("hi", "hello there friend")]),
                                      [Message("user", "hi")], "rule-1"))
        self.assertEqual(out["text"], "hello there friend")
        self.assertGreaterEqual(out["chunks"], 1)

    def test_router_fallback_only_before_first_chunk(self):
        class Flaky:
            name = "flaky"
            def __init__(self, fail_after): self.fail_after = fail_after
            def stream(self, messages, model):
                if self.fail_after:
                    yield StreamChunk("partial ", model)
                raise RuntimeError("down")
            def complete(self, messages, model): raise RuntimeError("down")
        good = RuleProvider([("hi", "recovered")])
        r = Router([ModelCard("bad", Flaky(False), {"chat"}, 0.0, 1, 0.99),
                    ModelCard("good", good, {"chat"}, 0.01, 900, 0.9)])
        text = "".join(c.text for c in stream_router(r, [Message("user", "hi")]))
        self.assertEqual(text, "recovered")
        r2 = Router([ModelCard("bad", Flaky(True), {"chat"}, 0.0, 1, 0.99),
                     ModelCard("good", good, {"chat"}, 0.01, 900, 0.9)])
        with self.assertRaises(RuntimeError) as cm:
            list(stream_router(r2, [Message("user", "hi")]))
        self.assertIn("mid-output", str(cm.exception))

    def test_run_stream_is_redacted(self):
        h = Harness(); a = Agent("edith", capabilities={"chat", "tools"})
        chunks = list(h.run_stream(a, "repeat sk-abcdefghijklmnopqrstuvwx please"))
        text = "".join(c.text for c in chunks)
        self.assertNotIn("sk-abcdefghijklmnopqrstuvwx", text)
        self.assertTrue(chunks[-1].done)


class EvalDatasets(unittest.TestCase):
    def test_builtin_datasets_pass(self):
        agent = Agent("edith", capabilities={"chat", "tools"})
        self.assertEqual(sorted(builtin_datasets()), ["safety", "smoke", "tools"])
        for name in builtin_datasets():
            report = run_dataset(name, lambda: Harness(), agent)
            self.assertEqual(report["pass_rate"], 1.0, (name, report["results"]))
            self.assertEqual(report["dataset"], name)

    def test_load_save_roundtrip_and_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "cases.jsonl"
            save_dataset([Case("a", "hello", contains=["hello"])], p)
            self.assertEqual(load_dataset(p)[0].name, "a")
            p.write_text('{"name":"a","input":"x"}\n{bad json}\n')
            with self.assertRaises(ValueError) as cm: load_dataset(p)
            self.assertIn(":2:", str(cm.exception))
            p.write_text('{"name":"a","input":"x","bogus":1}\n')
            with self.assertRaises(ValueError): load_dataset(p)
            p.write_text('{"name":"a","input":"x"}\n{"name":"a","input":"y"}\n')
            with self.assertRaises(ValueError): load_dataset(p)   # dup names
            q = Path(d) / "cases.json"
            q.write_text(json.dumps({"cases": [{"name": "j", "input": "hi"}]}))
            self.assertEqual(load_dataset(q)[0].name, "j")
            with self.assertRaises(ValueError):
                load_dataset(Path(d) / "cases.yaml")


class SecurityEdge(unittest.TestCase):
    def test_calculator_deep_and_unbalanced(self):
        reg = builtin_registry(tempfile.mkdtemp())
        for expr in ("(" * 60 + "1" + ")" * 60, "1+2)", "((1+2)", "9**9**9",
                     "1e999", "0**-1", "(-1)**0.5"):
            with self.assertRaises(ToolError, msg=expr):
                reg.call("calculator", {"expression": expr})

    def test_dangerous_tool_still_gated_after_plugin_install(self):
        reg = PluginRegistry()
        reg.register(Plugin("danger", tools=[
            Tool("wipe", "d", lambda: "wiped", permission="dangerous")]))
        tools = ToolRegistry(); reg.install_into(tools)
        with self.assertRaises(GuardrailBlocked): tools.call("wipe")
        self.assertEqual(tools.call("wipe", approved=True), "wiped")


if __name__ == "__main__":
    unittest.main()
