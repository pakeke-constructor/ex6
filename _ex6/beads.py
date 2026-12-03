'''
beads.py: hyper-minimal beads. One markdown file per issue, `.beads/<id>.md`; agents edit them with file tools.
CLI covers the rest: `python beads.py ready | list [closed] | new "Title" [parent]`. See BD_PROMPT (give it to agents).
Sub-issues (`bd-a1b2.1`) block their parent. `/beads` lists open issues.
'''

import re
import secrets
import sys
import time
from pathlib import Path

ID_RE = re.compile(r"bd-[0-9a-f]{4,}(\.\d+)*")

FORMAT = """# Title
status: open
priority: 2
deps: bd-a1b2 bd-c3d4
created: 2026-12-03 14:02

Description...

## Notes
- 2026-12-03 14:02: progress, findings, close reason"""

BD_PROMPT = f"""<beads>
Beads is our file-based task tracker: one markdown file per issue in `.beads/<id>.md`.
`python {Path(__file__).as_posix()} ready|list [closed]|new "Title" [parent-id]`
- ready: unblocked open issues by priority. Pick work from here.
- new: creates an issue (or sub-issue bd-a1b2.1 of a parent) and prints its path. Always use it; never create issue files by hand.
Edit the file for everything else. Split big work into sub-issues; a parent is blocked until they're closed.
status: open|in_progress|closed. priority: 0 (highest)..4. deps: ids that block this issue.
Output lines starting with `!` are problems: fix them.
{FORMAT}
</beads>"""


def _dir():
    return Path.cwd() / ".beads"


def _load(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    b = {"id": path.stem, "title": lines[0].lstrip("# ").strip() if lines else "", "status": "open", "priority": "2", "deps": "", "created": ""}
    for line in lines[1:]:
        if ":" not in line: break
        k, v = line.split(":", 1)
        b[k.strip()] = v.strip()
    b["deps"] = b["deps"].split()
    return b


def _all():
    d = _dir()
    if not d.is_dir(): return {}
    return {p.stem: _load(p) for p in sorted(d.glob("*.md"))}


def _blockers(b, beads):
    deps = [d for d in b["deps"] if d in beads]
    deps += [k for k in beads if k.startswith(b["id"] + ".")]
    return [d for d in deps if beads[d]["status"] != "closed"]


def _problems(beads):
    out = []
    for k, b in beads.items():
        if not ID_RE.fullmatch(k):
            out.append(f"! .beads/{k}.md: bad name, issues must be made with `new`")
        if "." in k and k.rsplit(".", 1)[0] not in beads:
            out.append(f"! {k}: parent {k.rsplit('.', 1)[0]} does not exist")
        for d in b["deps"]:
            if d not in beads:
                out.append(f"! {k}: dep {d} does not exist")
    return out


def _list(beads, keep):
    shown = sorted((b for b in beads.values() if keep(b)), key=lambda b: (b["priority"], b["created"]))
    lines = []
    for b in shown:
        s = f"{b['id']} [P{b['priority']} {b['status']}] {b['title']}"
        blk = _blockers(b, beads)
        if blk and b["status"] != "closed":
            s += f" (blocked by {' '.join(blk)})"
        lines.append(s)
    return _problems(beads) + (lines or ["(none)"])


def _new(beads, title, parent):
    if parent is None:
        bead_id = "bd-" + secrets.token_hex(2)
        while bead_id in beads:
            bead_id = "bd-" + secrets.token_hex(3)
    else:
        if parent not in beads:
            return [f"! parent {parent} does not exist"]
        n = 1
        while f"{parent}.{n}" in beads:
            n += 1
        bead_id = f"{parent}.{n}"
    path = _dir() / f"{bead_id}.md"
    _dir().mkdir(exist_ok=True)
    path.write_text(f"# {title}\nstatus: open\npriority: 2\ncreated: {time.strftime('%Y-%m-%d %H:%M')}\n", encoding="utf-8")
    return [path.relative_to(Path.cwd()).as_posix()]


def run(args):
    beads = _all()
    cmd = args[0] if args else ""
    if cmd == "ready":
        return _list(beads, lambda b: b["status"] != "closed" and not _blockers(b, beads))
    if cmd == "list":
        closed = args[1:] == ["closed"]
        return _list(beads, lambda b: (b["status"] == "closed") == closed)
    if cmd == "new" and len(args) in (2, 3):
        return _new(beads, args[1], args[2] if len(args) == 3 else None)
    return ['usage: beads.py ready | list [closed] | new "Title" [parent-id]']


def beads(tui):
    import ex6
    ex6.text_panel(tui, ["Up/Down: scroll | Esc: close", "", *run(["list"])])


def setup(app):
    app.command(beads)


if __name__ == "__main__":
    print("\n".join(run(sys.argv[1:])))
