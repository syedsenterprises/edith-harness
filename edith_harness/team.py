"""Dev team: 7 specialist roles + gated pipeline on the DAG orchestrator.

Pipeline (full): architect -> coder -> [reviewer, tester, security] (parallel)
-> devops -> docs. Quick mode: architect -> coder -> reviewer.
A deterministic security gate scans the coder output; the report verdict is
NEEDS_WORK if the gate finds dangerous patterns, else READY_FOR_HUMAN_REVIEW.
Nothing here merges, deploys, or approves itself — a human decides.
"""
from __future__ import annotations
import json, re
from dataclasses import dataclass, field
from pathlib import Path
from .agents import Agent, Harness, Orchestrator, Step

@dataclass(frozen=True)
class Role:
    key: str; title: str; mission: str; deliverable: str
    capabilities: frozenset = frozenset({"chat", "reasoning"})
    prefer: str = "balanced"
    def agent(self) -> Agent:
        return Agent(self.key, role=(f"You are the {self.title} on a dev team. "
            f"Mission: {self.mission} Deliverable: {self.deliverable} "
            "Be concrete, smallest complete change, state risks and what you "
            "did not check. Never invent test results or scores."),
            capabilities=set(self.capabilities), prefer=self.prefer)

ROLES: dict[str, Role] = {r.key: r for r in [
    Role("architect", "Architect", "Design before code: boundaries, data flow, "
         "trade-offs, simplest design that works; name what NOT to build.",
         "Design brief: approach, files/modules, risks, alternatives rejected.", prefer="quality"),
    Role("coder", "Coder", "Implement the design with the smallest complete "
         "change; reuse before writing; no unasked abstraction.",
         "Implementation: code/patch + how to run it.", frozenset({"chat", "reasoning", "tools"})),
    Role("reviewer", "Reviewer", "Review for correctness, edge cases, broken "
         "callers, and scope creep. Approve only what evidence supports.",
         "Review: blockers, nits, verdict (approve / changes requested).", prefer="quality"),
    Role("tester", "Tester", "Prove it works: unit + edge + failure cases; "
         "report only tests actually run, with real output.",
         "Test plan + results; one regression test for the core logic."),
    Role("security", "Security Engineer", "Threat-model the change: secrets, "
         "injection, authz, unsafe deserialisation, dependency risk.",
         "Security findings by severity + required fixes before ship.", prefer="quality"),
    Role("devops", "DevOps", "Ship safely: build, CI, deploy, rollback, "
         "observability. No deploy without human approval.",
         "Release plan: steps, checks, rollback trigger."),
    Role("docs", "Docs Writer", "Document for the next developer and the user: "
         "what, why, how to run, limits. No marketing claims.",
         "README/usage notes + changelog entry."),
]}

_DANGER = [(r"\beval\s*\(", "eval()"), (r"\bexec\s*\(", "exec()"),
           (r"os\.system|os\.popen|shell\s*=\s*True|subprocess\.|__import__\s*\(",
            "shell execution"),
           (r"pickle\.loads|marshal\.loads|yaml\.load\s*\(",
            "unsafe deserialisation"),
           (r"(?i)(api[_-]?key|password|secret|token)\s*=\s*['\"][^'\"]{8,}['\"]",
            "hardcoded secret"),
           (r"verify\s*=\s*False", "TLS verification disabled"),
           (r"(?i)\bDROP\s+TABLE\b|\bDELETE\s+FROM\b(?![^;]*\bWHERE\b)", "destructive SQL"),
           (r"getattr\s*\([^)]*['\"](eval|exec)['\"]", "eval/exec via getattr")]

_SAFE_YAML = re.compile(
    r"yaml\.load\s*\((?:[^()]|\([^()]*\))*SafeLoader(?:[^()]|\([^()]*\))*\)")

def security_gate(text: str) -> list[str]:
    """Deterministic scan; returns findings (empty = clean).
    yaml.load(..., Loader=SafeLoader) is safe and stripped before scanning,
    so a later unsafe yaml.load in the same text is still caught."""
    text = _SAFE_YAML.sub("yaml.safe_load(...)", str(text))
    return [name for pat, name in _DANGER if re.search(pat, text, re.S)]

@dataclass
class TeamReport:
    task: str; outputs: dict[str, str]; gate_findings: list[str] = field(default_factory=list)
    @property
    def verdict(self) -> str:
        return "NEEDS_WORK" if self.gate_findings else "READY_FOR_HUMAN_REVIEW"
    def to_markdown(self) -> str:
        parts = [f"# Dev team report\n\n**Task:** {self.task}\n",
                 f"**Verdict:** {self.verdict}"]
        if self.gate_findings:
            parts.append("**Security gate findings:** " + ", ".join(self.gate_findings))
        for key, text in self.outputs.items():
            title = ROLES[key].title if key in ROLES else key
            parts.append(f"\n## {title}\n\n{text}")
        parts.append("\n---\nHuman decides merge/deploy. No scores invented.")
        return "\n".join(parts)
    def to_json(self) -> str:
        return json.dumps({"task": self.task, "verdict": self.verdict,
                           "gate_findings": self.gate_findings,
                           "outputs": self.outputs}, ensure_ascii=False, indent=1)

class DevTeam:
    def __init__(self, harness: Harness | None = None):
        self.harness = harness or Harness()
    def roles(self) -> list[Role]:
        return list(ROLES.values())
    def pipeline(self, task: str, quick: bool = False) -> list[Step]:
        a = {k: r.agent() for k, r in ROLES.items()}
        steps = [
            Step("architect", a["architect"], f"Design this task:\n{task}"),
            Step("coder", a["coder"],
                 "Implement per this design:\n{architect}\nTask: " + task,
                 depends_on=["architect"]),
            Step("reviewer", a["reviewer"],
                 "Review this implementation:\n{coder}", depends_on=["coder"]),
        ]
        if not quick:
            steps += [
                Step("tester", a["tester"],
                     "Test this implementation:\n{coder}", depends_on=["coder"]),
                Step("security", a["security"],
                     "Security-review this implementation:\n{coder}", depends_on=["coder"]),
                Step("devops", a["devops"],
                     "Release plan. Review: {reviewer}\nTests: {tester}\n"
                     "Security: {security}", depends_on=["reviewer", "tester", "security"]),
                Step("docs", a["docs"],
                     "Document this change:\n{coder}\nRelease: {devops}",
                     depends_on=["coder", "devops"]),
            ]
        return steps
    def run(self, task: str, quick: bool = False,
            checkpoint: str | Path | None = None) -> TeamReport:
        outputs = Orchestrator(self.harness).run(self.pipeline(task, quick), checkpoint)
        order = [s.id for s in self.pipeline(task, quick)]
        outputs = {k: outputs[k] for k in order if k in outputs}
        return TeamReport(task, outputs, security_gate(outputs.get("coder", "")))
