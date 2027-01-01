"""ex6 -> editor window (editor/editor.py) channel. Only active when ex6 runs inside the editor.
Messages are escape sequences that the editor's terminal catches; `ex6Commands` in editor/index.html handles them."""
import json
import os
from typing import Optional
import ex6

OSC = 6006  # same number in editor/index.html
EDIT_TOOLS = ("edit_file", "edit_file_codemode", "edit_file_lines", "patch_file", "write_file")


def in_editor() -> bool:
    return bool(os.environ.get("EX6_EDITOR"))


def send(app: ex6.App, cmd: str, **args):
    """Run `ex6Commands[cmd](args)` in the editor window."""
    app.stdout.write(f"\x1b]{OSC};{json.dumps({'cmd': cmd, **args})}\x07")
    app.stdout.flush()


def open_file(app: ex6.App, path: str, line: Optional[int] = None, diff=False):
    """Show a file in the editor and focus it. path is absolute. diff: show its git diff, if it has changes."""
    send(app, "open", path=path, line=line, diff=diff)


def edited_files(ctx: ex6.Context) -> list[str]:
    """Files ctx edited with file tools, latest last."""
    files = {}
    for msg in ctx.get_messages():
        for call in msg.tool_calls or []:
            if call["name"] not in EDIT_TOOLS or not call["args"].get("file"): continue
            path = ctx.resolve(call["args"]["file"])
            files.pop(path, None)
            files[path] = True
    return list(files)


def _open(tui, path, line=None, diff=False):
    if not os.path.isfile(path): return tui.echo(f"no such file: {path}", error=True)
    open_file(tui.app, path, line, diff)


def key_open_edited(tui, n):
    "Show the agent's Nth-last edited file in the editor."
    files = edited_files(tui.current)
    if n > len(files): return tui.echo("no edited file", error=True)
    _open(tui, files[-n], diff=True)


def open_command(tui, path: str, line: Optional[int]):
    'Open a file in the editor.'
    if path: _open(tui, tui.current.resolve(path), line)

open_command.__name__ = "open"


def setup(app):
    if not in_editor(): return
    app.bind("e", key_open_edited)
    app.command(open_command)
