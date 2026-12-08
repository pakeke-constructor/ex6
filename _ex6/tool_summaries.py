# Shell tool rows show a cheap-model summary instead of the raw command: `bash running tests`.
# Orange (warning) = changes things / runs programs, gray (muted) = read-only. Kept in module dicts by call id (forks share ids; lost on restart).
# Summaries start while the call runs (or right after its batch); old history is never summarized.
# `+N -M`: files named in the command (or matched by its globs) are snapshotted at approval and diffed after the batch.

import glob
import os
import re
import threading
import time
from collections import Counter
import ex6
from _ex6.models import M

SUMMARY_MODEL = M.GPT_6_LUNA.id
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

_started = set()
_t0 = {}
_summaries = {}  # call id -> "! running tests"
_snapshots = {}  # (id(ctx), command) -> {path: bytes}, taken at approval
_diffs = {}  # call id -> (plus, minus)
MAX_SNAPSHOT_FILES = 200
MAX_SNAPSHOT_BYTES = 1_000_000


def _read(path):
    try:
        with open(path, "rb") as f:
            return f.read()
    except OSError:
        return None


@ex6.handler(order=-100)
def approve_tool(ctx, tool, args):
    """Abstains; only snapshots files named in shell commands, so the row can show `+N -M` afterwards."""
    if tool not in SHELL_TOOLS:
        return None
    cwd = ctx.cwd or os.getcwd()
    paths = set()
    for token in re.findall(r"[^\s\"'`|;&<>()]+", args["command"]):
        full = os.path.join(cwd, token)
        paths.update(glob.glob(full) if "*" in token else [full])
    snap = {}
    for p in sorted(paths)[:MAX_SNAPSHOT_FILES]:
        if os.path.isfile(p) and os.path.getsize(p) <= MAX_SNAPSHOT_BYTES:
            snap[p] = _read(p) or b""
    _snapshots[(id(ctx), args["command"])] = snap
    return None


def _count(old, new):
    """Multiset line counts: linear and exact for repeated lines; moved lines don't count."""
    a, b = Counter(old.splitlines()), Counter((new or b"").splitlines())
    return sum((b - a).values()), sum((a - b).values())


@ex6.after_tool_calls
def diff_last_batch(ctx):
    for msg in reversed(ctx.get_messages()):
        if msg.role == "assistant" and msg.tool_calls:
            for tc in msg.tool_calls:
                args = tc["args"]
                if tc["name"] not in SHELL_TOOLS or not isinstance(args, dict):
                    continue
                snap = _snapshots.pop((id(ctx), args.get("command")), None)
                if not snap:
                    continue
                plus = minus = 0
                for p, old in snap.items():
                    new = _read(p)
                    if new != old:
                        a, b = _count(old, new)
                        plus, minus = plus + a, minus + b
                _diffs[tc["id"]] = (plus, minus)
            return


def _summarize(ctx, call, command):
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
        _summaries[call["id"]] = text[0] + " " + text[1:].strip()[:60]


def _start(ctx, call):
    args = call["args"]
    if call["name"] not in SHELL_TOOLS or not isinstance(args, dict) or not args.get("command"):
        return
    if call["id"] in _started:
        return
    _started.add(call["id"])
    threading.Thread(target=_summarize, args=(ctx, call, args["command"]), daemon=True).start()


@ex6.after_tool_calls
def summarize_last_batch(ctx):
    for msg in reversed(ctx.get_messages()):
        if msg.role == "assistant" and msg.tool_calls:
            for tc in msg.tool_calls:
                _start(ctx, tc)
            return


@ex6.handler
def render_tool_call(ctx, call, result):
    if call["name"] not in SHELL_TOOLS:
        return None
    if result is None:
        _start(ctx, call)
        _t0.setdefault(call["id"], time.monotonic())  # timed from first render, not the real start
    s = _summaries.get(call["id"])
    if not s:
        return None
    spans = [(call["name"] + " ", "accent"), (s[2:], "warning" if s[0] == "!" else "muted")]
    plus, minus = _diffs.get(call["id"], (0, 0))
    if plus:
        spans.append((f" +{plus}", "success"))
    if minus:
        spans.append((f" -{minus}", "error"))
    if result is None:
        elapsed = time.monotonic() - _t0[call["id"]]
        if elapsed > 10:
            spans.append((f" {int(elapsed)}s/{call['args'].get('timeout', 30)}s", "muted"))
    text = ex6.tool_result_text(result)
    if text.startswith("ERROR:"):
        spans.append((" " + text.split("\n")[0], "error"))
    return spans
