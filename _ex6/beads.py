'''
beads.py: hyper-minimal beads. One markdown file per issue, `.beads/<id>.md`; agents edit them with file tools.
CLI covers the rest: `python beads.py ready | list | new name "Title" | sub parent "Title"`. See BD_PROMPT (give it to agents).
Ids are short typeable names (`buffers1`); sub-issues (`buffers1.1`) block their parent. `/beads` lists issues.
Closing an issue deletes its file (git keeps history), so a missing dep counts as done.
'''

import re
import shutil
import sys
import time
from pathlib import Path

NAME_RE = re.compile(r"[a-z0-9][a-z0-9_-]*")
ID_RE = re.compile(NAME_RE.pattern + r"(\.\d+)*")
USAGE = 'usage: beads.py ready | list | new name "Title" | sub parent-id "Title"'

FORMAT = """# Title
status: open
priority: 2
deps: render2 buffers1.2
created: 2026-12-03 14:02

Description...

## Notes
- 2026-12-03 14:02: progress, findings, close reason"""

# `bd`: optional launcher on PATH that runs this file
CLI = "bd" if shutil.which("bd") else f"python {Path(__file__).as_posix()}"

BD_PROMPT = f"""<beads>
Beads is our file-based task tracker: one markdown file per issue (task or plan) in `.beads/<id>.md`.
`{CLI} ready|list|new name "Title"|sub parent-id "Title"`
- ready: unblocked open (not parked) issues by priority. Pick work from here.
- list: all issues.
- new: creates issue `.beads/<name>.md` and prints its path. Eg: `new buffers1 "..."` (This issue is called "buffers1"; Make sure the name is easy to type.)
- sub: creates sub-issue `<parent-id>.N` (eg `buffers1.1`) and prints its path.
Always use new/sub; never create issue files by hand. Edit the file for everything else.
Output lines starting with `!` are problems: fix them.

If the user asks to plan stuff, or if you want to plan, create an issue.
Split big work into sub-issues; a parent is blocked until they're closed.
status: open|in_progress|parked (also parks sub-issues). priority: 0 (highest)..4. deps: ids that block this issue and its sub-issues.
{FORMAT}

Guidelines for writing a good issue:
- Use the words of the user; this prevents deviation.
- ALWAYS include the overarching motivation / reasoning from the perspective of the product or codebase
- If neccessary, include a bulletpointed list of relevant files. This way, future agents don't need to look for them.

Guidelines for executing an issue:
- The issue motivation and instructions from the user take precedence over issue details.
- Issues are usually not final; if you find a smarter/more robust way to do something, do it.
- When done, close it: delete the file and put the close reason in the commit message. Missing deps count as done.
- If you stop before finishing: close finished sub-issues or delete the finished parts, keep only the remaining work, and add a note. A half-done issue should read like a fresh, smaller issue.
</beads>"""


def _dir(root=None):
    return Path(root or Path.cwd()) / ".beads"


def _load(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    b = {"id": path.stem, "path": path, "title": lines[0].lstrip("# ").strip() if lines else "", "status": "open", "priority": "2", "deps": "", "created": ""}
    for line in lines[1:]:
        if ":" not in line: break
        k, v = line.split(":", 1)
        b[k.strip()] = v.strip()
    b["deps"] = b["deps"].split()
    return b


def _all(root=None):
    d = _dir(root)
    if not d.is_dir(): return {}
    return {p.stem: _load(p) for p in sorted(d.glob("*.md"))}


def _lineage(b, beads):
    """Ids of b's ancestors + b itself. deps and parked apply to everything below them."""
    return [k for k in beads if (b["id"] + ".").startswith(k + ".")]


def _blockers(b, beads):
    # skip k's deps on its own sub-issues: inheriting those would deadlock
    deps = [d for k in _lineage(b, beads) for d in beads[k]["deps"] if d in beads and not d.startswith(k + ".")]
    deps += [k for k in beads if k.startswith(b["id"] + ".")]
    return list(dict.fromkeys(deps))


def problems(root=None):
    """`!` lines for things that need fixing by hand, eg dependency cycles."""
    beads = _all(root)
    out = []
    for k, b in beads.items():
        if not ID_RE.fullmatch(k):
            out.append(f"! .beads/{k}.md: bad name, issues must be made with `new`/`sub`")
        if "." in k and k.rsplit(".", 1)[0] not in beads:
            out.append(f"! {k}: parent {k.rsplit('.', 1)[0]} does not exist")
    left = set(beads)
    while free := {k for k in left if not left & set(_blockers(beads[k], beads))}:
        left -= free
    if left:
        out.append(f"! dependency cycle, these can never be ready: {' '.join(sorted(left))}")
    return out


def _rank(b):
    return (b["priority"], b["created"])


def ready(root=None):
    """Unblocked, non-parked issues, highest priority first. root: repo dir (default cwd)."""
    beads = _all(root)
    parked = {k for k, b in beads.items() if b["status"] == "parked"}
    return sorted((b for b in beads.values() if not parked & set(_lineage(b, beads)) and not _blockers(b, beads)), key=_rank)


def _list(beads, shown):
    lines = []
    for b in shown:
        s = f"{b['id']} [P{b['priority']} {b['status']}] {b['title']}"
        blk = _blockers(b, beads)
        if blk:
            s += f" (blocked by {' '.join(blk)})"
        lines.append(s)
    return problems() + (lines or ["(none)"])


def _new(beads, bead_id, title):
    if not NAME_RE.fullmatch(bead_id):
        return [f"! bad name {bead_id}: use lowercase letters, digits, - or _"]
    if bead_id in beads:
        return [f"! {bead_id} already exists"]
    return _create(bead_id, title)


def _sub(beads, parent, title):
    if parent not in beads:
        return [f"! parent {parent} does not exist"]
    n = 1
    while f"{parent}.{n}" in beads:
        n += 1
    return _create(f"{parent}.{n}", title)


def _create(bead_id, title):
    path = _dir() / f"{bead_id}.md"
    _dir().mkdir(exist_ok=True)
    path.write_text(f"# {title}\nstatus: open\npriority: 2\ncreated: {time.strftime('%Y-%m-%d %H:%M')}\n", encoding="utf-8")
    return [path.relative_to(Path.cwd()).as_posix()]


def run(args):
    beads = _all()
    cmd = args[0] if args else ""
    if cmd == "ready":
        return _list(beads, ready())
    if cmd == "list":
        return _list(beads, sorted(beads.values(), key=_rank))
    if cmd == "new" and len(args) == 3:
        return _new(beads, args[1], args[2])
    if cmd == "sub" and len(args) == 3:
        return _sub(beads, args[1], args[2])
    return [USAGE]


def beads(tui):
    import ex6
    ex6.text_panel(tui, ["Up/Down: scroll | Esc: close", "", *run(["list"])])


def setup(app):
    app.command(beads)


if __name__ == "__main__":
    print("\n".join(run(sys.argv[1:])))
