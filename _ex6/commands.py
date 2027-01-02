

from typing import Optional
import subprocess
import threading
import json
import math
import textwrap
import time
import uuid
import ex6
from _ex6 import models


def setup(app):
    app.remap("jk", "<Esc>")
    app.remap("kj", "<Esc>")


@ex6.command
def clr(tui, name: Optional[str]):
    'Clear context messages.'
    ctx = tui.get_context(name) if name else tui.current
    if not ctx: return
    ctx.clear()


@ex6.command
def purge(tui):
    'Purge cached message content from current context.'
    ctx = tui.current
    if ctx: ctx.purge_cache()


@ex6.command
def del_context(tui, name: Optional[str]):
    'Delete a context.'
    ctx = tui.get_context(name) if name else tui.current
    if not ctx: return
    tui.remove_context(ctx)

del_context.__name__ = "del" # coz del is python keyword, and we want /del


@ex6.command
def stop(tui, name: Optional[str]):
    'Stop a running agent.'
    ctx = tui.get_context(name) if name else tui.current
    if ctx and ctx.is_running(): ctx.stop_early = True



BTW_PROMPT = "<query>You have been forked, user is asking a question. Answer the question now and then stop.</query>\n{query}"


@ex6.command
def btw(tui, query: str):
    'Ask a side question in an ephemeral fork of the current agent.'
    ctx = tui.current
    if not ctx or not query: return
    sub = ctx.fork(f"{ctx.name}.btw{uuid.uuid4().hex[:3]}")
    sub.ephemeral = True
    sub.invoke(BTW_PROMPT.format(query=query), origin="Human")
    tui.add_context(sub)
    tui.current = sub


@ex6.command
def crash(tui):
    'Force a crash (debug).'
    raise RuntimeError("Crash!")


@ex6.command
def dmp(tui):
    'Dump current context to context_dump.txt next to debug.log.'
    ctx = tui.current
    if not ctx: return
    path = tui.app.debug_path.with_name("context_dump.txt")
    path.write_text(format_context(ctx), encoding="utf-8")
    tui.echo(f"dumped to {path}")


def format_context(ctx) -> str:
    lines = [f"=== Context: {ctx.name} ({ctx.model}) ===\n"]
    for i, msg in enumerate(ctx.get_messages()):
        label = msg.role
        if msg.tool_call_id: label += f" (tool_call_id={msg.tool_call_id})"
        if msg.attachments: label += f" ({len(msg.attachments)} attachment(s))"
        lines.append(f"--- [{i}] {label} ---")
        lines.append(ex6.tool_result_text(msg.get_msg(ctx)))
        for tc in msg.tool_calls or []:
            name = tc['name']
            args = tc.get("args", {})
            if not args:
                lines.append(f"  <{name} />")
                continue
            lines.append(f"  <{name}>")
            for k, v in args.items():
                v_str = str(v)
                if '\n' in v_str:
                    lines.append(f"    {k} =")
                    for line in v_str.split('\n'):
                        lines.append(f"      {line}")
                else:
                    lines.append(f"    {k} = {v_str}")
            lines.append(f"  </{name}>")
        for nc in msg.native_calls or []:
            lines.append(f"  <native:{nc['name']} args={json.dumps(nc['args'])}>")
            for line in str(nc['result']).split('\n'):
                lines.append(f"    {line}")
            lines.append(f"  </native:{nc['name']}>")
        lines.append("")
    return "\n".join(lines)


@ex6.command
def dbg(tui):
    'Show the debug log in a scrollable panel (Esc closes).'
    app = tui.app
    with app._debug_lock:
        lines = app.debug_path.read_text(encoding="utf-8").splitlines()
    ex6.text_panel(tui, [str(app.debug_path), "Up/Down: scroll | Esc: close | Reopen /dbg to refresh", "", *lines])


@ex6.command
def dbg_keys(tui):
    'Toggle key debug logging.'
    tui.log_keys = not tui.log_keys
    tui.app.debug_print(f"Key logging {'ON' if tui.log_keys else 'OFF'}")


def _llm_one_shot(app, model: str, system: str, user: str) -> str:
    """Synchronously run one LLM call. Returns assistant text."""
    ctx = ex6.Context(app, name="__tmp_cm__", model=model, reasoning="low")
    ctx.append_message(ex6.Message(role="system", content=system))
    ctx.append_message(ex6.Message(role="user", content=user))
    result_text = []
    for item in ctx.get_invoker()(ctx):
        if isinstance(item, ex6.ResponseChunk) and item.type == "text":
            result_text.append(item.content)
    return "".join(result_text).strip()



CM_SYSTEM_PROMPT = """
You write one-line git commit messages.
You MUST use the "Conventional Commits" specification.

<type>[optional scope]: description

Structure examples:
feat(...) ...
fix(...) ...
docs: ...
chore(...) ...
perf: ...
ci: ...
refactor(...) ...

Key strategies:
- If it's a small, tiny change and is unclear what the purpose is: Do NOT guess. Just say `chore(file)` or `fix(file)`, with nothing else. Do NOT guess.
- If many changes to existing systems, but the API / user facing code remains the same, it's likely a refactor
- If there's a CLEAR improvement, i.e. an new API to use, or new feature users will see, it's likely a feature, (feat)

One line only. No quotes. No explanation.
Be extremely concise, grammatical correctness is not important.
"""


_SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _git(*args):
    return subprocess.run(["git", *args], capture_output=True, text=True)


def _status_panel(tui, title, status):
    """Push an animated status card with a fake progress bar. Returns (state, finish); auto-closes on success."""
    s = {"status": status, "lines": [], "ok": None, "t0": time.time(), "done_at": 0.0}

    def draw(buf, inpt, r):
        th = tui.app.theme
        now = time.time()
        color = {True: th.success, False: th.error}.get(s["ok"], th.accent)
        icon = {True: "✓", False: "✗"}.get(s["ok"], _SPINNER[int(now * 12) % len(_SPINNER)])
        frac = 1.0 if s["ok"] is not None else min(0.95, 1 - math.exp(-(now - s["t0"]) / 3))  # fake
        w = min(r[2], 72)
        lines = [l for text in s["lines"] for l in textwrap.wrap(text, w - 6) or [""]]
        h = min(r[3], len(lines) + 7)
        x, y = r[0] + (r[2] - w) // 2, r[1] + (r[3] - h) // 3
        buf.fill((x, y, w, h), ' ')
        buf.rect_line((x, y, w, h), txt_color=color)
        buf.puts(x + 2, y, f" {title} ", txt_color=th.accent_alt)
        buf.puts(x + 3, y + 2, f"{icon} {s['status']}", txt_color=color)
        bar_w = w - 12
        full = int(frac * bar_w)
        buf.puts(x + 3, y + 3, "█" * full, txt_color=color)
        buf.puts(x + 3 + full, y + 3, "─" * (bar_w - full) + f"{int(frac * 100):>4}%", txt_color=th.muted)
        for i, line in enumerate(lines[:h - 7]):
            buf.puts(x + 3, y + 5 + i, line, txt_color=th.text)
        if s["ok"] and now - s["done_at"] > 0.7 and draw in tui.ui_panel_stack:
            tui.ui_panel_stack.remove(draw)

    def finish(ok, status, *lines):
        s["lines"] += lines
        s.update(ok=ok, status=status, done_at=time.time())

    tui.ui_panel_stack.append(draw)
    return s, finish


@ex6.command
def cm(tui, msg: Optional[str]):
    """Generate a commit message from git diff and commit."""
    s, finish = _status_panel(tui, "git commit", "Reading diff")

    def run():
        _git("add", ".")
        diff = _git("diff", "-M", "-D", "HEAD").stdout
        if not diff:
            return finish(True, "Nothing to commit")
        s["status"] = "Writing commit message"
        stat = _git("diff", "--stat", "-M", "HEAD").stdout
        hint = f"\nUser hint: {msg}" if msg else ""
        user = f"Write a commit message for this diff:{hint}\n\n{stat}\n{diff[:8000]}"
        text = _llm_one_shot(tui.app, models.LUNA_LATEST, CM_SYSTEM_PROMPT, user)
        # luna sometimes doesn't stop: `fix: a\n<junk>fix: a` or `fix: afix: a`. Keep only the first message.
        line = text.split("\n")[0]
        repeat = line.find(line[:10], 1)
        commit_msg = line[:repeat].strip() if repeat > 0 else line
        s["lines"].append(commit_msg)
        s["status"] = "Committing"
        result = _git("commit", "-m", commit_msg)
        if result.returncode == 0:
            finish(True, "Committed")
        else:
            finish(False, "git commit failed", *(result.stderr + result.stdout).strip().split("\n"))

    threading.Thread(target=run, daemon=True).start()


@ex6.command
def sync(tui):
    """Fetch origin, then merge origin/<branch>, then origin/main or origin/master."""
    s, finish = _status_panel(tui, "git sync", "Fetching origin")

    def run():
        fetch = _git("fetch", "origin")
        if fetch.returncode != 0:
            return finish(False, "git fetch failed", *fetch.stderr.strip().split("\n"))
        branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
        for target in dict.fromkeys([f"origin/{branch}", "origin/main", "origin/master"]):
            s["status"] = f"Merging {target}"
            merge = _git("merge", target)
            out = (merge.stdout + merge.stderr).strip()
            if merge.returncode == 0:
                s["lines"].append(f"{target}: {out.splitlines()[-1].strip() if out else 'merged'}")
            elif "not something we can merge" not in out:
                return finish(False, f"Merging {target} failed", *out.split("\n"))
        finish(True, "Synced" if s["lines"] else "No remote branches found")

    threading.Thread(target=run, daemon=True).start()

