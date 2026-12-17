"""Deterministic fuzz/property tests. Seeded: failures reproduce exactly."""
import random, string, sys, tempfile, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import (MemoryStore, ToolError, builtin_registry,
                           check_action, GuardrailBlocked, injection_flags, redact)

SEED = 20261217


class CalculatorFuzz(unittest.TestCase):
    def test_random_expressions_match_python_or_tool_error(self):
        rng = random.Random(SEED)
        reg = builtin_registry(tempfile.mkdtemp())
        for _ in range(600):
            expr = self._expr(rng, depth=0)
            try:
                expected = eval(expr, {"__builtins__": {}}, {})  # test-only oracle
            except Exception:
                expected = None
            try:
                got = reg.call("calculator", {"expression": expr})
            except ToolError:
                continue  # rejected is always acceptable; wrong answer is not
            self.assertIsNotNone(expected, expr)
            self.assertAlmostEqual(got, expected, places=9, msg=expr)
    def _expr(self, rng, depth):
        if depth > 3 or rng.random() < 0.35:
            return str(rng.choice([0, 1, 2, 3, 7, 10, 0.5, 2.5, 99]))
        op = rng.choice(["+", "-", "*", "/", "%", "**"])
        right = str(rng.randint(0, 4)) if op == "**" else self._expr(rng, depth + 1)
        return f"({self._expr(rng, depth + 1)} {op} {right})"
    def test_garbage_never_crashes(self):
        rng = random.Random(SEED + 1)
        reg = builtin_registry(tempfile.mkdtemp())
        alphabet = string.printable
        for _ in range(400):
            junk = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 60)))
            try:
                reg.call("calculator", {"expression": junk})
            except ToolError:
                pass  # any other exception type fails the test


class GuardrailFuzz(unittest.TestCase):
    def test_redact_idempotent_and_secret_never_survives(self):
        rng = random.Random(SEED + 2)
        secrets = ["sk-" + "aB3-" * 6, "ghp_" + "x" * 24, "4111 1111 1111 1111",
                   "password=hunter2", "Bearer abcdefghijklmnop"]
        for _ in range(300):
            filler = "".join(rng.choice(string.ascii_letters + " .,")
                             for _ in range(rng.randint(0, 40)))
            secret = rng.choice(secrets)
            text = f"{filler} {secret} {filler}"
            once = redact(text)
            self.assertEqual(redact(once), once)          # idempotent
            self.assertNotIn(secret.split()[-1].split("=")[-1], once)
    def test_random_text_no_crash(self):
        rng = random.Random(SEED + 3)
        for _ in range(300):
            junk = "".join(chr(rng.randint(0, 0x2fff)) for _ in range(rng.randint(0, 80)))
            redact(junk); injection_flags(junk)
            try:
                check_action(junk)
            except GuardrailBlocked:
                pass


class MemoryFuzz(unittest.TestCase):
    def test_random_corpus_search_sane(self):
        rng = random.Random(SEED + 4)
        words = ["falcon", "launch", "exam", "maths", "stats", "agent", "harness",
                 "memory", "router", "budget", "tool", "guard"]
        m = MemoryStore()
        for _ in range(300):
            m.add(" ".join(rng.choice(words) for _ in range(rng.randint(1, 12))))
        for _ in range(100):
            q = " ".join(rng.choice(words + ["zzz"]) for _ in range(rng.randint(0, 4)))
            hits = m.search(q, k=rng.randint(0, 10))
            self.assertLessEqual(len(hits), 10)
            for h in hits:
                self.assertIn("text", h)


if __name__ == "__main__":
    unittest.main()
