"""Code review example: 7-role DevTeam pipeline + deterministic security gate.

The gate scans code text for dangerous patterns (eval/exec, shell,
unsafe deserialisation, hardcoded secrets, TLS-off, destructive SQL).
Verdict is NEEDS_WORK on any finding, else READY_FOR_HUMAN_REVIEW —
the team never merges or deploys itself.

Run: python examples/code_review.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from edith_harness import DevTeam, security_gate

SAMPLE = '''
import subprocess

def run_report(name):
    return subprocess.run("report " + name, shell=True)
'''

print("security gate findings:", security_gate(SAMPLE) or "none")

report = DevTeam().run("add a health-check endpoint to the API", quick=True)
print("verdict:", report.verdict)
print(report.to_markdown()[:600])
