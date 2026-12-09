"""First-run setup: ex6 runs this when no plugin defines a context. Writes a starter plugin + pyrightconfig.json into cwd."""
import json
import os
from pathlib import Path

EX6_DIR = os.path.dirname(os.path.abspath(__file__))

STARTER_PLUGIN = '''\
import ex6
from ex6 import Context
from _ex6.agents import MAIN_SYSTEM_PROMPT, MAIN_TOOLS, OPUS, SOL
from _ex6.tools import ENV_PROMPT, AGENTS_MD


def setup(app: ex6.App):
    messages = [MAIN_SYSTEM_PROMPT.with_tools(MAIN_TOOLS), ENV_PROMPT, AGENTS_MD]
    for preset in [OPUS, SOL]:
        app.tui.add_context(Context(app, **preset, messages=messages))
    app.tui.current = app.tui.favorite = app.tui.contexts[0]
'''


def run():
    """Create _ex6/my_project.py and pyrightconfig.json (existing files left alone)."""
    Path("_ex6").mkdir(exist_ok=True)
    plugin, pyright = Path("_ex6/my_project.py"), Path("pyrightconfig.json")
    if not plugin.exists():
        plugin.write_text(STARTER_PLUGIN)
    if not pyright.exists():
        pyright.write_text(json.dumps({"extraPaths": [EX6_DIR, os.path.join(EX6_DIR, "_ex6")]}, indent=4))
