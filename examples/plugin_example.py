"""Run: python examples/plugin_example.py  (offline, no keys)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from edith_harness import Harness, Plugin, PluginRegistry

def register(ctx):
    @ctx.tool("word_count", "Count words",
              {"text": {"type": "string", "required": True}})
    def word_count(text):
        return len(text.split())

plugins = PluginRegistry()
plugins.register(Plugin("text-tools", "1.0.0", "word counting", register=register))
h = Harness(plugins=plugins)
print(plugins.manifest())
print("words:", h.tools.call("word_count", {"text": "even dead, I am the hero"}))
