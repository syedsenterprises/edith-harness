"""Native tool protocol + parallel calls, offline (EchoProvider demo).
Run: python examples/native_tools_example.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import Agent, Harness

for proto in ("native", "auto", "text"):
    h = Harness()
    out = h.run(Agent("edith", capabilities={"chat", "tools"},
                      tool_protocol=proto), "calc: (12+8)*3")
    print(proto, "->", out.text)
