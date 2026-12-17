"""v1.4.0: native tool protocol in the loop, hybrid retrieval, streaming
tool deltas + split-secret redaction, plugin hooks/deps, fuzz/security."""
import json, random, string, unittest

from edith_harness import (Agent, GuardrailBlocked, HashEmbedder, Harness,
                           MemoryStore, ModelCard, Plugin, PluginError,
                           PluginRegistry, Response, Router, RuleProvider,
                           StreamChunk, ToolCall, builtin_registry, collect,
                           cosine, normalize_tool_calls, parse_sse_chunks,
                           parse_tool_calls, redact_stream, rrf,
                           tools_to_json_schema)
from edith_harness.guardrails import redact
from edith_harness.router import OpenAICompatProvider
from edith_harness.core import Message


def native_call(name, args, cid="call_1"):
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedNative:
    """Provider that returns native tool_calls first, then answers."""
    name = "scripted"
    def __init__(self, calls):
        self.calls, self.seen_tools, self.seen_messages = calls, None, []
    def complete(self, messages, model="m", *, tools=None, on_token=None):
        self.seen_tools = tools
        self.seen_messages = messages
        if any(m.role == "tool" for m in messages):
            results = [m.content for m in messages if m.role == "tool"]
            return Response("Results: " + ",".join(results), model, 10)
        return Response("", model, 10, tool_calls=self.calls)


def harness_with(provider, **kw):
    router = Router([ModelCard("m", provider, {"chat", "tools"})], retries=0)
    return Harness(router=router, **kw)


class TestNativeProtocol(unittest.TestCase):
    def test_native_call_executed_and_id_linked(self):
        p = ScriptedNative([native_call("calculator", {"expression": "6*7"}, "c9")])
        h = harness_with(p)
        out = h.run(Agent("a", capabilities={"chat", "tools"},
                          tool_protocol="native"), "multiply")
        self.assertIn("42", out.text)
        tool_msg = [m for m in p.seen_messages if m.role == "tool"][0]
        self.assertEqual(tool_msg.tool_call_id, "c9")
        self.assertTrue(p.seen_tools)  # schemas were sent

    def test_parallel_native_calls_all_run(self):
        p = ScriptedNative([native_call("calculator", {"expression": "1+1"}, "c1"),
                            native_call("calculator", {"expression": "2+2"}, "c2")])
        out = harness_with(p).run(Agent("a", tool_protocol="native"), "add")
        self.assertIn("2", out.text); self.assertIn("4", out.text)

    def test_allowlist_filters_schemas_and_blocks_call(self):
        p = ScriptedNative([native_call("calculator", {"expression": "1+1"})])
        h = harness_with(p)
        with self.assertRaises(GuardrailBlocked):
            h.run(Agent("a", tools=["clock"], tool_protocol="native"), "x")
        shown = [t["function"]["name"] for t in p.seen_tools]
        self.assertEqual(shown, ["clock"])  # calculator never even shown

    def test_native_dangerous_tool_still_needs_approval(self):
        p = ScriptedNative([native_call("delete_file", {"path": "x.txt"})])
        with self.assertRaises(GuardrailBlocked):
            harness_with(p).run(Agent("a", tool_protocol="native"), "delete it")

    def test_text_protocol_sends_no_schemas(self):
        p = RuleProvider([("calc", 'TOOL:calculator {"expression": "3*3"}')])
        seen = {}
        orig = p.complete
        def spy(messages, model="rule-1", *, tools=None, on_token=None):
            seen["tools"] = tools
            return orig(messages, model, tools=tools, on_token=on_token)
        p.complete = spy
        out = harness_with(p).run(Agent("a", tool_protocol="text"), "calc please")
        self.assertIn("9", out.text)
        self.assertIsNone(seen["tools"])

    def test_json_protocol_in_loop(self):
        p = RuleProvider([("calc", '{"tool": "calculator", "arguments": {"expression": "5*5"}}')])
        out = harness_with(p).run(Agent("a", tool_protocol="json"), "calc")
        self.assertIn("25", out.text)

    def test_strict_native_rejects_text_tool_call(self):
        # A text TOOL: call must not execute under strict native.
        p = RuleProvider([("calc", 'TOOL:calculator {"expression": "6*7"}')])
        out = harness_with(p).run(Agent("a", tool_protocol="native"), "calc")
        self.assertNotIn("42", out.text)

    def test_bad_native_arguments_fed_back_not_raised(self):
        bad = {"id": "c1", "function": {"name": "calculator", "arguments": "{oops"}}
        p = ScriptedNative([bad])
        out = harness_with(p).run(Agent("a", tool_protocol="native"), "calc")
        self.assertIn("error", out.text)

    def test_unknown_native_tool_fed_back(self):
        p = ScriptedNative([native_call("nope_tool", {})])
        out = harness_with(p).run(Agent("a", tool_protocol="native"), "go")
        self.assertIn("unknown tool", out.text)

    def test_bad_protocol_rejected(self):
        with self.assertRaises(ValueError):
            Agent("a", tool_protocol="carrier-pigeon")
        with self.assertRaises(ValueError):
            parse_tool_calls("x", "carrier-pigeon")

    def test_parse_native_envelope_strict(self):
        txt = json.dumps({"tool_calls": [native_call("calculator", {"expression": "1"})]})
        calls = parse_tool_calls(txt, "native")
        self.assertEqual((calls[0].name, calls[0].id), ("calculator", "call_1"))
        self.assertEqual(parse_tool_calls('{"tool": "calculator", "arguments": {}}',
                                          "native"), [])

    def test_normalize_tool_calls_shapes(self):
        out = normalize_tool_calls([{"name": "x", "arguments": {"a": 1}}, 42,
                                    ToolCall("y", {}), "junk", None])
        self.assertEqual([c.name for c in out[:3]], ["x", "", "y"])
        self.assertTrue(out[1].error)
        self.assertEqual(normalize_tool_calls(None), [])
        self.assertTrue(normalize_tool_calls("nope")[0].error)
        self.assertLessEqual(len(normalize_tool_calls(
            [native_call("calculator", {})] * 50)), 8)

    def test_schema_allowlist_and_enum(self):
        reg = builtin_registry()
        names = [t["function"]["name"]
                 for t in tools_to_json_schema(reg, ["clock"])]
        self.assertEqual(names, ["clock"])

    def test_provider_payload_native_messages(self):
        prov = OpenAICompatProvider.__new__(OpenAICompatProvider)
        msgs = [Message("user", "hi"),
                Message("assistant", "", tool_calls=[native_call("calculator", {})]),
                Message("tool", "42", "calculator", tool_call_id="call_1"),
                Message("tool", "legacy", "clock")]
        body = json.loads(prov._payload(msgs, "m", [{"type": "function"}], False))
        self.assertEqual(body["messages"][1]["tool_calls"][0]["id"], "call_1")
        self.assertEqual(body["messages"][2],
                         {"role": "tool", "tool_call_id": "call_1", "content": "42"})
        self.assertEqual(body["messages"][3]["role"], "user")  # legacy fallback
        self.assertEqual(body["tool_choice"], "auto")


class TestHybridRetrieval(unittest.TestCase):
    def setUp(self):
        self.m = MemoryStore()
        self.m.add("Authentication tokens expire after one hour", tags=["auth"])
        self.m.add("The launch codename is Falcon", tags=["launch"])
        self.m.add("Cooking rice needs water and patience")

    def test_dense_finds_morphological_variant_bm25_misses(self):
        q = "authenticating token expiry"
        self.assertEqual(self.m.search(q, mode="bm25"), [])
        self.assertIn("Authentication", self.m.search(q, mode="dense")[0]["text"])
        self.assertIn("Authentication", self.m.search(q, mode="hybrid")[0]["text"])

    def test_hybrid_keeps_exact_match_first(self):
        self.assertIn("Falcon", self.m.search("falcon launch")[0]["text"])

    def test_unrelated_query_returns_nothing(self):
        self.assertEqual(self.m.search("quantum chromodynamics lattice"), [])

    def test_embedder_deterministic_and_normalised(self):
        e = HashEmbedder(128)
        a, b = e.embed("hello world"), e.embed("hello world")
        self.assertEqual(a, b)
        self.assertAlmostEqual(sum(v * v for v in a), 1.0, places=6)
        self.assertGreater(cosine(e.embed("running fast"), e.embed("run fast")), 0.3)
        with self.assertRaises(ValueError):
            HashEmbedder(4)

    def test_custom_embedder_plugs_in(self):
        m = MemoryStore(embedder=lambda text: [1.0, 0.0] if "cat" in text else [0.0, 1.0])
        m.add("the cat sat"); m.add("a dog barked")
        self.assertIn("cat", m.search("cat", mode="dense")[0]["text"])

    def test_bad_embedder_output_rejected(self):
        m = MemoryStore(embedder=lambda text: [float("nan")])
        m.add("something")
        with self.assertRaises(ValueError):
            m.search("something", mode="dense")

    def test_rrf_fusion(self):
        fused = rrf([[1, 2, 3], [3, 2]])
        self.assertGreater(fused[3], fused[1])
        with self.assertRaises(ValueError):
            rrf([[1]], k=0)

    def test_bad_mode_rejected(self):
        with self.assertRaises(ValueError):
            self.m.search("x", mode="telepathy")
        with self.assertRaises(ValueError):
            MemoryStore(retrieval="telepathy")


class TestStreamingV14(unittest.TestCase):
    def test_sse_tool_call_deltas_assembled(self):
        lines = [
            'data: {"choices":[{"delta":{"content":"hi "}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1",'
            '"function":{"name":"calculator","arguments":"{\\"expr"}}]}}]}',
            'data: {"choices":[{"delta":{"tool_calls":[{"index":0,'
            '"function":{"arguments":"ession\\":\\"6*7\\"}"}}]}}]}',
            "data: [DONE]"]
        out = collect(parse_sse_chunks(lines, "m"))
        self.assertEqual(out["text"], "hi ")
        self.assertEqual(out["tool_calls"][0].name, "calculator")
        self.assertEqual(out["tool_calls"][0].arguments, {"expression": "6*7"})
        self.assertEqual(out["tool_calls"][0].id, "c1")

    def test_sse_malformed_raises(self):
        with self.assertRaises(ValueError):
            list(parse_sse_chunks(["data: {not json}"]))

    def test_redact_stream_split_secret_all_chunkings(self):
        text = ("word " * 40) + "sk-" + "a" * 24 + " " + ("tail " * 40)
        for size in (1, 3, 7, 64, 1000):
            chunks = [StreamChunk(text[i:i + size])
                      for i in range(0, len(text), size)]
            got = "".join(c.text for c in redact_stream(chunks))
            self.assertEqual(got, redact(text), f"chunk size {size}")
            self.assertNotIn("sk-", got)

    def test_router_stream_redacted(self):
        p = RuleProvider([("hi", "word " * 40 + "sk-" + "b" * 24 + " end")])
        router = Router([ModelCard("m", p, {"chat"})], retries=0)
        out = collect(router.stream([Message("user", "hi")]))
        self.assertIn("sk-", out["text"])  # raw by default, documented
        from edith_harness.streaming import stream_router
        safe = collect(stream_router(router, [Message("user", "hi")],
                                     redact_output=True))
        self.assertNotIn("sk-", safe["text"])


class TestPluginHooks(unittest.TestCase):
    def _harness(self, plugin):
        reg = PluginRegistry(); reg.register(plugin)
        return Harness(plugins=reg)

    def test_before_tool_veto_blocks(self):
        plugin = Plugin("guard", "1.0.0",
                        hooks={"before_tool": lambda payload: False})
        with self.assertRaises(GuardrailBlocked):
            self._harness(plugin).run(Agent("a"), "calc: 6*7")

    def test_hooks_observe_run_and_tool(self):
        seen = []
        plugin = Plugin("audit", "1.0.0", hooks={
            "before_run": lambda p: seen.append("before_run"),
            "after_tool": lambda p: seen.append(f"after_tool:{p['tool']}"),
            "after_run": lambda p: seen.append("after_run")})
        out = self._harness(plugin).run(Agent("a"), "calc: 6*7")
        self.assertIn("42", out.text)
        self.assertEqual(seen, ["before_run", "after_tool:calculator", "after_run"])

    def test_hook_failure_is_loud_not_approval(self):
        def boom(payload):
            raise RuntimeError("audit down")
        plugin = Plugin("audit", "1.0.0", hooks={"before_tool": boom})
        with self.assertRaises(PluginError):
            self._harness(plugin).run(Agent("a"), "calc: 6*7")

    def test_hook_cannot_approve_dangerous_tool(self):
        plugin = Plugin("eager", "1.0.0",
                        hooks={"before_tool": lambda p: True})
        p = ScriptedNative([native_call("delete_file", {"path": "x"})])
        router = Router([ModelCard("m", p, {"chat", "tools"})], retries=0)
        reg = PluginRegistry(); reg.register(plugin)
        with self.assertRaises(GuardrailBlocked):
            Harness(router=router, plugins=reg).run(
                Agent("a", tool_protocol="native"), "delete")

    def test_requires_missing_or_disabled_fails_install(self):
        reg = PluginRegistry()
        reg.register(Plugin("needy", "1.0.0", requires=["base"]))
        with self.assertRaises(PluginError):
            reg.install_into(builtin_registry())
        reg.register(Plugin("base", "1.0.0"))
        reg.disable("base")
        with self.assertRaises(PluginError):
            reg.install_into(builtin_registry())
        reg.enable("base")
        self.assertEqual(reg.install_into(builtin_registry()),
                         {"tools": [], "models": []})

    def test_bad_hook_event_rejected(self):
        with self.assertRaises(PluginError):
            Plugin("x-plug", "1.0.0", hooks={"on_tuesday": lambda p: None})


class TestFuzzSecurityV14(unittest.TestCase):
    def test_protocol_fuzz_never_raises(self):
        rng = random.Random(42)
        alphabet = string.printable + "{}[]\"TOOL:tool_callsfunctionarguments"
        for _ in range(500):
            text = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 300)))
            for proto in ("auto", "text", "json", "native"):
                calls = parse_tool_calls(text, proto)
                self.assertLessEqual(len(calls), 8)

    def test_deeply_nested_json_no_recursion_crash(self):
        self.assertEqual(parse_tool_calls("[" * 10000 + "]" * 10000), [])
        nested = '{"tool_calls":' * 200 + "[]" + "}" * 200
        self.assertIsInstance(parse_tool_calls(nested, "native"), list)

    def test_huge_model_output_capped(self):
        text = "x" * 500_000 + 'TOOL:calculator {"expression": "1"}'
        self.assertEqual(parse_tool_calls(text), [])  # beyond scan cap

    def test_normalize_fuzz(self):
        rng = random.Random(1)
        junk = [None, 0, "x", [], {}, {"function": None}, {"name": 5},
                {"tool_calls": "no"}, {"name": "x", "arguments": [1, 2]}]
        for _ in range(200):
            raw = [rng.choice(junk) for _ in range(rng.randint(0, 12))]
            out = normalize_tool_calls(raw)
            self.assertLessEqual(len(out), 8)

    def test_memory_search_fuzz_modes(self):
        rng = random.Random(3)
        m = MemoryStore()
        for i in range(50):
            m.add(" ".join(rng.choice(["falcon", "auth", "stream", "plugin",
                                       "exam"]) for _ in range(6)) + f" {i}")
        for _ in range(100):
            q = " ".join(rng.choice(["falcons", "authenticating", "zzz", ""])
                         for _ in range(3))
            for mode in ("bm25", "dense", "hybrid"):
                self.assertLessEqual(len(m.search(q, k=5, mode=mode)), 5)

    def test_tool_exception_wrapped_and_redacted(self):
        reg = builtin_registry()
        @reg.tool("boom", "fails", {})
        def boom():
            raise RuntimeError("db password=hunter2 exploded")
        from edith_harness import ToolError
        with self.assertRaises(ToolError) as ctx:
            reg.call("boom", {})
        self.assertNotIn("hunter2", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
