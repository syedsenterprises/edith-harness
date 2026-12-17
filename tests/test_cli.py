import io, json, os, tempfile, unittest
from pathlib import Path
from contextlib import redirect_stdout
from edith_harness.cli import main

class TestCLI(unittest.TestCase):
    def run_cli(self, argv):
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as d:
            cwd = os.getcwd(); os.chdir(d)
            try:
                with redirect_stdout(buf): code = main(argv)
            finally: os.chdir(cwd)
        return code, buf.getvalue()
    def test_demo_route_plugins(self):
        for argv in (["demo"], [], ["route"], ["plugins"]):
            code, out = self.run_cli(argv); self.assertEqual(code, 0); self.assertTrue(out)
    def test_ask_variants(self):
        for argv in (["ask","calc: 6*7"], ["ask","--stream","calc: 6*7"],
                     ["ask","--protocol","native","calc: 6*7"], ["ask"]):
            code, out = self.run_cli(argv); self.assertEqual(code, 0)
        self.assertEqual(self.run_cli(["ask","--protocol"])[0], 2)
        self.assertEqual(self.run_cli(["ask","--protocol","bogus","x"])[0], 2)
    def test_eval_variants(self):
        self.assertEqual(self.run_cli(["eval","--list"])[0], 0)
        self.assertEqual(self.run_cli(["eval"])[0], 0)
        self.assertEqual(self.run_cli(["eval","--dataset","smoke","--workers","2"])[0], 0)
        self.assertEqual(self.run_cli(["eval","--dataset","nope"])[0], 2)
        self.assertEqual(self.run_cli(["eval","--html"])[0], 2)
        self.assertEqual(self.run_cli(["eval","--workers"])[0], 2)
        self.assertEqual(self.run_cli(["eval","--workers","x"])[0], 2)
        self.assertEqual(self.run_cli(["eval","junk"])[0], 2)
    def test_eval_file_and_html(self):
        with tempfile.TemporaryDirectory() as d:
            cases = os.path.join(d,"c.jsonl"); html = os.path.join(d,"r.html")
            Path(cases).write_text(json.dumps({"name":"c","input":"calc: 6*7","contains":["42"]})+"\n")
            code,out=self.run_cli(["eval","--file",cases,"--html",html])
            self.assertEqual(code,0); self.assertTrue(os.path.exists(html))
    def test_team_and_unknown(self):
        self.assertEqual(self.run_cli(["team","--quick","fix parser"])[0],0)
        self.assertEqual(self.run_cli(["team","--out"])[0],2)
        self.assertEqual(self.run_cli(["team","--bogus","x"])[0],2)
        self.assertEqual(self.run_cli(["bogus"])[0],2)
    def test_team_out(self):
        with tempfile.TemporaryDirectory() as d:
            out=os.path.join(d,"r.md")
            self.assertEqual(self.run_cli(["team","--quick","--out",out,"x"])[0],0)
            self.assertTrue(os.path.getsize(out)>0)
if __name__=="__main__": unittest.main()
