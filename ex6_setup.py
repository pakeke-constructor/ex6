"""First-run setup: ex6 runs this when no plugin defines a context. Writes a starter plugin, pyrightconfig.json, `.ex6/` and .gitignore entries into cwd."""
import json
import os
from pathlib import Path

import ex6

EX6_DIR = os.path.dirname(os.path.abspath(__file__))

STARTER_PLUGIN = '''\
import ex6
from _ex6.agents import add_default_agents


def setup(app: ex6.App):
    add_default_agents(app)
'''

# pyrightconfig.json holds machine-specific absolute paths.
GITIGNORE_LINES = [".ex6/", "__pycache__/", "pyrightconfig.json"]


def run():
    """Create _ex6/my_project.py, pyrightconfig.json, .ex6/workspace (existing files left alone); add missing .gitignore lines."""
    Path("_ex6").mkdir(exist_ok=True)
    plugin, pyright = Path("_ex6/my_project.py"), Path("pyrightconfig.json")
    if not plugin.exists():
        plugin.write_text(STARTER_PLUGIN)
    if not pyright.exists():
        pyright.write_text(json.dumps({"extraPaths": [EX6_DIR, os.path.join(EX6_DIR, "_ex6")]}, indent=4))
    ex6.project_folder("workspace")
    gitignore = Path(".gitignore")
    text = gitignore.read_text() if gitignore.exists() else ""
    missing = [line for line in GITIGNORE_LINES if line not in text.splitlines()]
    if missing:
        if text and not text.endswith("\n"):
            text += "\n"
        gitignore.write_text(text + "\n".join(missing) + "\n")
