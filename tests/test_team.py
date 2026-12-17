import json, unittest
from edith_harness.team import ROLES, DevTeam, security_gate

class TeamTests(unittest.TestCase):
    def test_seven_roles(self):
        self.assertEqual(list(ROLES), ["architect", "coder", "reviewer",
                         "tester", "security", "devops", "docs"])
        for r in ROLES.values():
            self.assertTrue(r.mission and r.deliverable and r.agent().role)
    def test_pipeline_shape(self):
        full = DevTeam().pipeline("build x")
        ids = [s.id for s in full]
        self.assertEqual(ids, list(ROLES))
        deps = {s.id: s.depends_on for s in full}
        self.assertEqual(deps["coder"], ["architect"])
        self.assertEqual(set(deps["devops"]), {"reviewer", "tester", "security"})
        quick = [s.id for s in DevTeam().pipeline("x", quick=True)]
        self.assertEqual(quick, ["architect", "coder", "reviewer"])
    def test_security_gate(self):
        self.assertEqual(security_gate("def f(): return 1"), [])
        self.assertIn("eval()", security_gate("eval(user_input)"))
        self.assertIn("hardcoded secret", security_gate("api_key = 'sk-123456789'"))
        self.assertIn("shell execution", security_gate("os.system(cmd)"))
    def test_run_offline_report(self):
        rep = DevTeam().run("add a health-check endpoint", quick=True)
        self.assertEqual(list(rep.outputs), ["architect", "coder", "reviewer"])
        self.assertIn(rep.verdict, ("NEEDS_WORK", "READY_FOR_HUMAN_REVIEW"))
        self.assertIn("## Architect", rep.to_markdown())
        self.assertEqual(json.loads(rep.to_json())["task"],
                         "add a health-check endpoint")
    def test_full_run(self):
        rep = DevTeam().run("add caching")
        self.assertEqual(len(rep.outputs), 7)

if __name__ == "__main__":
    unittest.main()
