# /// script
# requires-python = ">=3.12"
# dependencies = ["pywebview==6.2.1", "pywinpty==3.1.2", "send2trash==2.3.0"]
# ///
# AI-first editor: ex6 + git diff + file tree + text editing in one window. Windows only (ConPTY).
# Needs `ex6` on PATH. Setup: `npm ci --ignore-scripts` in this folder. Run: `uv run editor/editor.py [project dir]`
# `--pick` asks for the folder; the start menu/taskbar icon (install.py) does that.

import ctypes
import os
import re
import subprocess
import sys
import tkinter
from pathlib import Path
from tkinter import filedialog, messagebox

import webview
from send2trash import send2trash
from winpty import PtyProcess

HERE = Path(__file__).resolve().parent


def child_env():
    """Our env minus uv's venv, and minus PYTHONHOME (set by pythonnet), so ex6 and its agents get the user's normal python."""
    env = {k: v for k, v in os.environ.items() if k not in ("VIRTUAL_ENV", "PYTHONHOME")}
    paths = env["PATH"].split(os.pathsep)
    env["PATH"] = os.pathsep.join(p for p in paths if not p.lower().startswith(sys.prefix.lower()))
    env["COLORTERM"] = "truecolor"
    env["EX6_EDITOR"] = "1"  # turns on ex6's _ex6/editor.py plugin
    return env


class Api:
    """Public methods are callable from index.html. Each call runs on its own thread, so they may block."""
    def __init__(self, cwd):
        self._cwd = cwd
        self._root = Path(cwd)
        self._root = Path(self._git("rev-parse", "--show-toplevel").decode().strip())
        self._pty = None
        self._dirty = False

    def _git(self, *args):
        cmd = ["git", "--no-optional-locks", *args]
        return subprocess.run(cmd, cwd=self._root, capture_output=True, check=True, creationflags=subprocess.CREATE_NO_WINDOW).stdout

    def _paths(self, *args):
        return [p for p in self._git(*args).decode().split("\0") if p]

    def status(self):
        changes = self._paths("status", "--porcelain", "-z", "--no-renames", "-uall")
        files = set(self._paths("ls-files", "-z", "-co", "--exclude-standard"))
        files -= {c[3:] for c in changes if c[1] == "D"}  # deleted, but still in the index
        return {"changes": [[c[:2].strip(), c[3:]] for c in changes], "files": sorted(files)}

    def relative(self, path):
        """Absolute path -> the repo-relative form the other methods take. Files outside the repo stay absolute."""
        file, root = Path(path).resolve(), self._root.resolve()
        return (file.relative_to(root) if file.is_relative_to(root) else file).as_posix()

    def read(self, path):
        """text is None if the file doesn't exist. Binary files only return {"binary": True}."""
        try:
            head = self._git("show", f"HEAD:{path}")
        except subprocess.CalledProcessError:
            head = b""
        file = self._root / path
        data = file.read_bytes() if file.exists() else None
        try:
            if b"\0" in head + (data or b""): return {"binary": True}
            return {"head": head.decode(), "text": None if data is None else data.decode()}
        except UnicodeDecodeError:
            return {"binary": True}

    def save(self, path, text, base):
        """base: the disk text this edit started from. If the disk has something else, returns that instead of saving."""
        file = self._root / path
        disk = file.read_bytes().decode() if file.exists() else None
        if disk != base: return {"conflict": disk}
        file.write_bytes(text.encode())
        return {}

    def create(self, path):
        file = self._root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.touch(exist_ok=False)

    def rename(self, old, new):
        file = self._root / new
        file.parent.mkdir(parents=True, exist_ok=True)
        (self._root / old).rename(file)  # raises if it exists

    def delete(self, path):
        """To the recycle bin."""
        send2trash(self._root / path)

    def set_dirty(self, dirty):
        self._dirty = dirty

    def insert_remaps(self):
        """Simple `inoremap a b` lines from ~/.vimrc."""
        vimrc = Path.home() / ".vimrc"
        if not vimrc.exists(): return []
        text = re.sub("<esc>", "<Esc>", vimrc.read_text("utf8", "replace"), flags=re.IGNORECASE)  # monaco-vim is case-sensitive
        return re.findall(r"^\s*inoremap\s+(\S+)\s+(\S+)\s*$", text, re.MULTILINE)

    def term_start(self, cols, rows):
        self._pty = PtyProcess.spawn(["ex6"], cwd=self._cwd, env=child_env(), dimensions=(rows, cols))

    def term_read(self):
        try:
            return self._pty.read(65536)
        except (EOFError, ConnectionAbortedError):  # exited, or the window closed
            return None

    def term_write(self, data):
        self._pty.write(data)

    def term_resize(self, cols, rows):
        self._pty.setwinsize(rows, cols)


def is_repo(folder):
    return subprocess.run(["git", "rev-parse"], cwd=folder, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW).returncode == 0


def pick_folder():
    """None if cancelled. The editor needs git, so offers to set it up in other folders."""
    root = tkinter.Tk()
    root.withdraw()
    root.attributes("-topmost", True)  # else the dialogs can open behind other windows
    while folder := filedialog.askdirectory(parent=root, title="Open folder in ex6", mustexist=True):
        if is_repo(folder): break
        if messagebox.askyesno("ex6", f"{folder} is not a git repository.\n\nRun git init there?", default="no", parent=root):
            subprocess.run(["git", "init"], cwd=folder, check=True, capture_output=True, creationflags=subprocess.CREATE_NO_WINDOW)
            break
    root.destroy()
    return folder or None


def main():
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("ex6.editor")  # same in install.py
    ctypes.windll.user32.SetProcessDPIAware()  # else the folder dialog is blurry
    folder = sys.argv[1] if len(sys.argv) > 1 else "."
    if folder == "--pick": folder = pick_folder()
    if not folder: return
    cwd = os.path.abspath(folder)
    api = Api(cwd)
    window = webview.create_window(f"{Path(cwd).name} - ex6", str(HERE / "index.html"), js_api=api, maximized=True, background_color="#1e1e1e")

    def closing():
        if api._dirty: return window.create_confirmation_dialog("Unsaved changes", "Close and lose unsaved changes?")

    window.events.closing += closing
    webview.start(icon=str(HERE / "ex6.ico"))
    if api._pty: api._pty.close(force=True)
    os._exit(0)  # a bridge thread may still be blocked in term_read


if __name__ == "__main__":
    main()
