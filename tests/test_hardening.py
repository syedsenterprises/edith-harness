"""Edge-case / security regression tests (v1.2 hardening)."""
import sys, tempfile, threading, time, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import (Agent, Budget, GuardrailBlocked, Harness, MemoryStore,
    Message, ModelCard, OpenAICompatProvider, Orchestrator, Router, RuleProvider,
    Step, Tool, ToolError, builtin_registry, check_action, injection_flags, redact)
from edith_harness.cli import main as cli_main
from edith_harness.eval import Case, compare, run_eval
from edith_harness.team import TeamReport, security_gate


class CalculatorSecurity(unittest.TestCase):
    def setUp(self): self.reg = builtin_registry(tempfile.mkdtemp())
    def calc(self, e): return self.reg.call("calculator", {"expression": e})
    def test_pow_dos_blocked_fast(self):
        t0 = time.time()
        with self.assertRaises(ToolError): self.calc("9**9**9")
        with self.assertRaises(ToolError): self.calc("10**100000")
        self.assertLess(time.time() - t0, 2)
    def test_errors_are_tool_errors(self):
        for e in ("1/0", "1%0", "2+", "", "True+1", "(-1)**0.5", "1e999", "x"*201,
                  "-" * 60 + "1", "+".join(["1"] * 80)):
            with self.assertRaises(ToolError, msg=e): self.calc(e)
    def test_normal_math_still_works(self):
        self.assertEqual(self.calc("2**10"), 1024)
        self.assertEqual(self.calc("-3 + 4.5 * 2"), 6.0)
        self.assertAlmostEqual(self.calc("10/4"), 2.5)


class ToolRegistryHardening(unittest.TestCase):
    def test_timeout_actually_returns(self):
        reg = builtin_registry(tempfile.mkdtemp())
        reg.register(Tool("slow", "s", lambda: time.sleep(3), {}, timeout_s=0.1))
        t0 = time.time()
        with self.assertRaises(ToolError): reg.call("slow")
        self.assertLess(time.time() - t0, 1.5)  # was: blocked full 3s
        self.assertFalse(reg.audit[-1]["ok"])
    def test_bad_registration_and_args(self):
        reg = builtin_registry(tempfile.mkdtemp())
        with self.assertRaises(ToolError):
            reg.register(Tool("x", "x", lambda: 1, {}, permission="root"))
        with self.assertRaises(ToolError):
            reg.register(Tool("x", "x", lambda: 1, {}, timeout_s=0))
        with self.assertRaises(ToolError): reg.call("clock", ["not-a-dict"])
        with self.assertRaises(ToolError):
            reg.call("calculator", {"expression": "1+1", "extra": 1})
    def test_sandbox_edges(self):
        with tempfile.TemporaryDirectory() as d:
            reg = builtin_registry(d)
            Path(d, "a.txt").write_text("hello")
            self.assertEqual(reg.call("read_file", {"path": "a.txt"}), "hello")
            for bad in (".", "missing.txt", "../secret"):
                with self.assertRaises(ToolError, msg=bad):
                    reg.call("read_file", {"path": bad})
            with self.assertRaises(ToolError):
                reg.call("delete_file", {"path": "."}, approved=True)
            # symlink escape
            try:
                Path(d, "link").symlink_to("/etc/passwd")
                with self.assertRaises(ToolError):
                    reg.call("read_file", {"path": "link"})
            except OSError:
                pass


class GuardrailHardening(unittest.TestCase):
    def test_action_name_variants(self):
        for a in ("send-email", "Send Email", "send_email_now", " SPEND "):
            with self.assertRaises(GuardrailBlocked, msg=a): check_action(a)
        with self.assertRaises(GuardrailBlocked):
            check_action("exfiltrate-secrets", approved=True)
        check_action("read_file"); check_action("spend", approved=True)
    def test_injection_whitespace_variants(self):
        self.assertTrue(injection_flags("ignore  previous\ninstructions"))
        self.assertTrue(injection_flags("IGNORE-previous-instructions!"))
        self.assertFalse(injection_flags("please ignore the previous email about instructions"))
    def test_more_secret_shapes(self):
        out = redact("jwt eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.dozjgNryP4J3jVmNHl0w5N")
        self.assertIn("[REDACTED_JWT]", out)
        self.assertIn("[REDACTED]", redact("the password is hunter2 ok"))
        self.assertIn("[REDACTED_PRIVATE_KEY]", redact("-----BEGIN RSA PRIVATE KEY-----"))
        self.assertEqual(redact(None), "")


class MemoryHardening(unittest.TestCase):
    def test_corrupt_lines_skipped(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.jsonl"
            p.write_text('{"text":"falcon launch","ts":1}\nCORRUPT\n{"nope":1}\n[1,2]\n')
            m = MemoryStore(p)
            self.assertEqual(len(m), 1)
            self.assertEqual(m.search("falcon")[0]["text"], "falcon launch")
    def test_validation_and_k(self):
        m = MemoryStore(); m.add("alpha beta")
        for bad in ("", "   ", None, "x" * 100_001):
            with self.assertRaises(ValueError): m.add(bad)
        self.assertEqual(m.search("alpha", k=0), [])
        self.assertEqual(m.recent(k=-1), [])
        self.assertEqual(m.compact(0), "")
    def test_prune_persists(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "m.jsonl"; m = MemoryStore(p)
            m.add("keep me"); m.add("gone", ttl_seconds=-1)
            self.assertEqual(m.prune_expired(), 1)
            self.assertEqual(len(MemoryStore(p).items), 1)
    def test_concurrent_adds(self):
        m = MemoryStore()
        threads = [threading.Thread(target=lambda i=i: [m.add(f"note {i}-{j}")
                   for j in range(50)]) for i in range(8)]
        [t.start() for t in threads]; [t.join() for t in threads]
        self.assertEqual(len(m), 400)
        self.assertTrue(m.search("note"))


class RouterHardening(unittest.TestCase):
    def test_validation(self):
        p = RuleProvider([])
        with self.assertRaises(ValueError): ModelCard("m", p, reliability=1.5)
        with self.assertRaises(ValueError): ModelCard("m", p, cost_per_1k_usd=-1)
        with self.assertRaises(ValueError):
            Router([ModelCard("m", p), ModelCard("m", p)])
        r = Router([ModelCard("m", p)])
        with self.assertRaises(ValueError): r.rank(prefer="yolo")
    def test_plaintext_key_refused(self):
        with self.assertRaises(ValueError):
            OpenAICompatProvider("http://api.example.com/v1")
        OpenAICompatProvider("http://localhost:11434/v1")  # local ok
        OpenAICompatProvider("https://api.example.com/v1")
    def test_error_redacted_and_bad_response_falls_back(self):
        bad = RuleProvider([])
        bad.complete = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("auth failed for sk-abcdefghijklmnop1234"))
        good = RuleProvider([("hi", "hello")])
        r = Router([ModelCard("bad", bad, {"chat"}, 0.0, 1, 0.99),
                    ModelCard("good", good, {"chat"}, 0.01, 900, 0.9)])
        self.assertEqual(r.complete([Message("user", "hi")]).text, "hello")
        only_bad = Router([ModelCard("bad", bad, {"chat"})])
        with self.assertRaises(RuntimeError) as cm:
            only_bad.complete([Message("user", "hi")])
        self.assertNotIn("sk-abcdefghijklmnop1234", str(cm.exception))


class OrchestratorHardening(unittest.TestCase):
    def setUp(self): self.a = Agent("edith", capabilities={"chat", "tools"})
    def test_validation(self):
        orch = Orchestrator(Harness())
        with self.assertRaises(ValueError):
            orch.run([Step("a", self.a, "t"), Step("a", self.a, "t")])
        with self.assertRaises(ValueError):
            orch.run([Step("a", self.a, "t", depends_on=["ghost"])])
        with self.assertRaises(ValueError):
            orch.run([Step("a", self.a, "t", retries=-1)])
        with self.assertRaises(ValueError): Orchestrator(Harness(), max_workers=0)
    def test_corrupt_checkpoint_clear_error(self):
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "ck.json"; ck.write_text("{corrupt")
            with self.assertRaises(ValueError):
                Orchestrator(Harness()).run([Step("a", self.a, "hi")], checkpoint=ck)
    def test_partial_progress_checkpointed_on_failure(self):
        with tempfile.TemporaryDirectory() as d:
            ck = Path(d) / "ck.json"
            steps = [Step("ok", self.a, "calc: 2+2"),
                     Step("bad", self.a, "calc: 1/0", retries=0)]
            # bad step: tool error is fed back, echo answers -> use allowlist to force fail
            locked = Agent("locked", capabilities={"chat", "tools"}, tools=["clock"])
            steps[1] = Step("bad", locked, "calc: 1+1", retries=0)
            with self.assertRaises(RuntimeError):
                Orchestrator(Harness()).run(steps, checkpoint=ck)
            import json
            self.assertIn("ok", json.loads(ck.read_text()))
    def test_template_single_pass(self):
        steps = [Step("a", self.a, "calc: 1+1"),
                 Step("b", self.a, "literal {a} and {unknown}", depends_on=["a"])]
        out = Orchestrator(Harness()).run(steps)
        self.assertIn("{unknown}", out["b"])


class HarnessHardening(unittest.TestCase):
    def test_tool_error_recovers(self):
        # calculator div-by-zero -> error fed back -> final answer, no crash
        h = Harness(); a = Agent("edith", capabilities={"chat", "tools"})
        r = h.run(a, "calc: 1/0")
        self.assertIn("error", r.text.lower())
    def test_bad_task(self):
        h = Harness(); a = Agent("edith")
        for bad in ("", "  ", None):
            with self.assertRaises(ValueError): h.run(a, bad)
    def test_budget_validation(self):
        with self.assertRaises(ValueError): Budget(max_tokens=0)
        b = Budget()
        with self.assertRaises(ValueError): b.charge(-5)
        with self.assertRaises(ValueError): b.charge(1, cost=float("nan"))


class EvalCliTeamHardening(unittest.TestCase):
    def test_eval_bad_regex_and_compare_robust(self):
        a = Agent("edith", capabilities={"chat", "tools"})
        rep = run_eval(lambda: Harness(), a, [Case("bad", "hi", regex="([")])
        self.assertFalse(rep["results"][0]["pass"])
        self.assertEqual(compare({}, {})["verdict"], "OK")
    def test_cli_bad_args(self):
        self.assertEqual(cli_main(["team", "--out"]), 2)
        self.assertEqual(cli_main(["team", "--bogus", "x"]), 2)
        self.assertEqual(cli_main(["nope"]), 2)
    def test_security_gate_more(self):
        self.assertIn("shell execution", security_gate("import subprocess; subprocess.run(cmd)"))
        self.assertIn("destructive SQL", security_gate("delete from users;"))
        self.assertEqual(security_gate("delete from users where id=1;"), [])
        self.assertIn("unsafe deserialisation", security_gate("yaml.load(open(f))"))
        self.assertEqual(security_gate("yaml.load(open(f), Loader=yaml.SafeLoader)"), [])
    def test_report_unknown_role(self):
        self.assertIn("## custom", TeamReport("t", {"custom": "x"}).to_markdown())


if __name__ == "__main__":
    unittest.main()
