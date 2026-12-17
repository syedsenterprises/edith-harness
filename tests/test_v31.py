"""v3.1.0: tool-result truncation (head+tail cap before re-entering loop)."""
import re, unittest

from edith_harness import (Agent, Harness, ModelCard, Orchestrator, Router,
                           RuleProvider, Step, Tool, ToolRegistry,
                           truncate_text)


def harness_with_tool(func, **kw):
    reg = ToolRegistry()
    reg.register(Tool("big", "returns a lot", func))
    p = RuleProvider([("go", 'TOOL:big {}')])
    router = Router([ModelCard("m", p, {"chat", "tools"})], retries=0)
    return Harness(router=router, tools=reg, **kw)


class TestTruncateText(unittest.TestCase):
    def test_short_and_boundary_unchanged(self):
        self.assertEqual(truncate_text("abc", 32), "abc")
        self.assertEqual(truncate_text("x" * 100, 100), "x" * 100)

    def test_cap_head_tail_and_omitted_count(self):
        text = "HEAD" + "x" * 5000 + "TAIL"
        out = truncate_text(text, 200)
        self.assertLessEqual(len(out), 200)
        self.assertTrue(out.startswith("HEAD"))
        self.assertTrue(out.endswith("TAIL"))
        omitted = int(re.search(r"truncated (\d+) chars", out).group(1))
        # kept chars + omitted == original length
        marker = re.search(r"\n\.\.\.\[truncated \d+ chars\]\.\.\.\n", out).group(0)
        self.assertEqual(len(out) - len(marker) + omitted, len(text))

    def test_just_over_cap(self):
        out = truncate_text("y" * 101, 100)
        self.assertLessEqual(len(out), 100)
        self.assertIn("truncated", out)

    def test_invalid_caps(self):
        for bad in (0, 31, -5, True, "100", 10.5):
            with self.assertRaises(ValueError):
                truncate_text("abc", bad)


class TestHarnessTruncation(unittest.TestCase):
    def test_big_tool_result_capped_and_traced(self):
        h = harness_with_tool(lambda: "A" * 5000 + "END",
                              max_tool_result_chars=200)
        out = h.run(Agent("a", tool_protocol="text"), "go", remember=False)
        self.assertIn("truncated", out.text)
        self.assertTrue(out.text.endswith("END"))
        self.assertLess(len(out.text), 300)
        tool_events = [e for e in out.trace.events if e["kind"] == "tool"]
        self.assertTrue(tool_events[0]["truncated"])
        self.assertLessEqual(tool_events[0]["chars"], 200)

    def test_small_result_untouched(self):
        h = harness_with_tool(lambda: "small", max_tool_result_chars=200)
        out = h.run(Agent("a", tool_protocol="text"), "go", remember=False)
        self.assertIn("small", out.text)
        self.assertNotIn("truncated", out.text)

    def test_none_disables_cap(self):
        h = harness_with_tool(lambda: "B" * 5000, max_tool_result_chars=None)
        out = h.run(Agent("a", tool_protocol="text"), "go", remember=False)
        self.assertGreater(len(out.text), 5000)

    def test_invalid_harness_caps(self):
        for bad in (0, 63, True, "200"):
            with self.assertRaises(ValueError):
                Harness(max_tool_result_chars=bad)

    def test_secret_redacted_before_truncation(self):
        secret = "sk-" + "a" * 40
        h = harness_with_tool(lambda: secret + " " + "x" * 5000,
                              max_tool_result_chars=200)
        out = h.run(Agent("a", tool_protocol="text"), "go", remember=False)
        self.assertNotIn(secret, out.text)
        self.assertNotIn("sk-", out.text)

    def test_orchestrator_inherits_cap(self):
        h = harness_with_tool(lambda: "C" * 5000 + "END",
                              max_tool_result_chars=200)
        out = Orchestrator(h).run(
            [Step("s", Agent("a", tool_protocol="text"), "go")])
        self.assertIn("truncated", out["s"])
        self.assertLess(len(out["s"]), 300)


if __name__ == "__main__":
    unittest.main()
