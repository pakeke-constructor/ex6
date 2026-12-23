# Shell tool rows show a cheap-model summary instead of the raw command: `bash running tests`.
# Orange (text_alt) = changes things / runs programs, gray (muted) = read-only. Kept in module dicts by call id (forks share ids; lost on restart).
# Summaries start when the call starts (pre_tool_call); old history is never summarized.
# Files named in the command (or matched by its globs) are snapshotted before the call and diffed after it;
# if any changed, the row becomes gray `bash edit a.py +N -M` (`edit 3 files` for several).

import glob
import os
import re
import threading
import time
from collections import Counter
import ex6

SUMMARY_MODEL = "openai/gpt-6-luna"
SHELL_TOOLS = ("bash", "powershell")
PROMPT = """
Summarize what the shell command does in 2-5 lowercase words, starting with an -ing verb.
Prefix with `!` if it modifies files/state or runs programs (tests, builds, scripts), `?` if it only reads.
Reply with only that line, e.g. `! running tests` or `? checking for plugin usage`.

<examples>
python -m pytest tests/test_auth.py -q -k "expiry"
! running tests

grep -rn "render_tool_line\\|ToolCall" --include=*.py . | head -20
? searching code

cd /c/proj && git status --short && git diff --stat
? checking git status

sed -i 's/return not p.is_alive(), 1.0/return True, 0/' ex6.py
! editing file

python -c "import json; print(json.load(open('config.json'))['model'])"
? reading config

rm -rf build dist && pip install -e .
! reinstalling package

ls -la "$APPDATA/ex6/provider_util/"
? listing files

git add -A && git commit -m "fix spinner"
! committing files

sed -i 's/self.vel = 0/self.vel = Vec2()/' src/systems/ecs/abc.py
! editing abc.py

sed -i 's/buf\\.add(/buf.push(/g' src/render/*.py
! renaming buf.add to buf.push
</examples>

- Don't output any newlines.
- Keep it short; use a maximum of around 30 characters.
- If unsure, keep your response generic
"""

_t0 = {}  # call id -> start time (includes approval wait)
_summaries = {}  # call id -> "! running tests"
_snapshots = {}  # call id -> {path: bytes}, taken before the call
_diffs = {}  # call id -> (label, plus, minus)
MAX_SNAPSHOT_FILES = 200
MAX_SNAPSHOT_BYTES = 1_000_000


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


def _snapshot(cwd, command):
    paths = set()
    for token in re.findall(r"[^\s\"'`|;&<>()]+", command):
        full = os.path.join(cwd, token)
        paths.update(glob.glob(full) if "*" in token else [full])
    snap = {}
    for p in sorted(paths)[:MAX_SNAPSHOT_FILES]:
        # kernel files (eg /proc/kmsg) look like regular files, but reading them can block forever
        if os.path.realpath(p).startswith(("/proc/", "/sys/", "/dev/")):
            continue
        if os.path.isfile(p) and os.path.getsize(p) <= MAX_SNAPSHOT_BYTES:
            snap[p] = _read(p) or b""
    return snap


def _count(old, new):
    """Multiset line counts: linear and exact for repeated lines; moved lines don't count."""
    a, b = Counter(old.splitlines()), Counter((new or b"").splitlines())
    return sum((b - a).values()), sum((a - b).values())


def _summarize(ctx, call_id, command):
    messages = [ex6.Message(role="system", content=PROMPT), ex6.Message(role="user", content=command)]
    sub = ex6.Context(ctx.app, "__tool_summary__", model=SUMMARY_MODEL, reasoning="none", messages=messages)
    text = ""
    try:
        for item in sub.get_invoker()(sub):
            if isinstance(item, ex6.ResponseChunk) and item.type == "text":
                text += item.content
    except Exception as e:
        ctx.app.debug_print(f"tool_summaries: {e}")
        return
    text = text.strip().strip("`").strip()
    if text[:1] in ("!", "?"):
        _summaries[call_id] = text[0] + " " + text[1:].strip()[:60]


def _command(call):
    if call["name"] in SHELL_TOOLS and isinstance(call["args"], dict):
        return call["args"].get("command")
    return None


@ex6.pre_tool_call
def before_shell(call, ctx):
    command = _command(call)
    if not command or ctx.app.tui is None: # headless: nothing renders the summaries
        return
    _t0[call["id"]] = time.monotonic()
    _snapshots[call["id"]] = _snapshot(ctx.cwd or os.getcwd(), command)
    threading.Thread(target=_summarize, args=(ctx, call["id"], command), daemon=True).start()


@ex6.post_tool_call
def after_shell(call, result, ctx):
    snap = _snapshots.pop(call["id"], None)
    if not snap:
        return
    plus = minus = 0
    changed = []
    for p, old in snap.items():
        new = _read(p)
        if new != old:
            a, b = _count(old, new)
            plus, minus = plus + a, minus + b
            changed.append(p)
    if changed:
        label = os.path.relpath(changed[0], ctx.cwd or os.getcwd()) if len(changed) == 1 else f"{len(changed)} files"
        _diffs[call["id"]] = (label.replace("\\", "/"), plus, minus)


@ex6.handler
def render_tool_call(ctx, call, result):
    if call["name"] not in SHELL_TOOLS:
        return None
    s = _summaries.get(call["id"])
    diff = _diffs.get(call["id"])
    if diff:
        label, plus, minus = diff
        spans = [(call["name"] + " ", "accent"), ("edit " + label, "muted")]
        if plus:
            spans.append((f" +{plus}", "success"))
        if minus:
            spans.append((f" -{minus}", "error"))
    elif s:
        spans = [(call["name"] + " ", "accent"), (s[2:], "text_alt" if s[0] == "!" else "muted")]
    else:
        return None
    if result is None:
        elapsed = time.monotonic() - _t0[call["id"]]
        if elapsed > 10:
            spans.append((f" {int(elapsed)}s/{call['args'].get('timeout', 30)}s", "muted"))
    text = ex6.tool_result_text(result)
    if text.startswith("ERROR:"):
        spans.append((" " + text.split("\n")[0], "error"))
    return spans
