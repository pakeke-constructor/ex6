# Persistent agent memory: SCRATCH_MEMORY.md in the project root, shown as a system message.
# Agents with the edit_scratch_memory tool can't edit AGENTS.md (file tools, obvious shell writes).

import os

import ex6
from _ex6.tools import _find_unique

SCRATCH_FILE = "SCRATCH_MEMORY.md"
MAX_TOKENS = 10_000


def _path(ctx):
    return os.path.join(ctx.cwd or os.getcwd(), SCRATCH_FILE)


def _read(ctx):
    p = _path(ctx)
    if not os.path.isfile(p):
        return ""
    with open(p, "r", encoding="utf-8") as f:
        return f.read()


def edit_scratch_memory(ctx: ex6.Context, search: str, replace: str, write_clear: bool = False) -> str:
    """Edit your persistent memory (the <scratch_memory> block in your system prompt).
    Record important stuff here: codebase details, gotchas, conventions, past mistakes. Future agents see it.
    Keep it dense and current; delete stale notes. Capped at 10k tokens.

    search="" appends replace to the end. Otherwise search must match exactly one location.
    write_clear=True ignores search and replaces the whole file."""
    content = _read(ctx).replace("\r\n", "\n")
    replace = replace.replace("\r\n", "\n")
    if write_clear:
        new = replace
    elif search:
        original, _ = _find_unique(content, search.replace("\r\n", "\n"))
        new = content.replace(original, replace, 1)
    else:
        new = content.rstrip("\n") + "\n" + replace if content.strip() else replace
    tokens = ex6.get_token_estimate(new, ctx.model)
    if tokens > MAX_TOKENS:
        raise ValueError(f"scratch_memory would be {tokens} tokens (cap {MAX_TOKENS}). Condense or remove notes first.")
    with open(_path(ctx), "w", encoding="utf-8") as f:
        f.write(new)
    return f"Updated scratch_memory ({tokens}/{MAX_TOKENS} tokens)"


def _scratch_content(ctx):
    return f"<scratch_memory>\nYour persistent memory (edit with edit_scratch_memory tool):\n{_read(ctx) or '(empty)'}\n</scratch_memory>"

SCRATCH_MEMORY = ex6.Message(role="system", content=_scratch_content, overview="scratch_memory")


# best effort: catches obvious shell writes, not indirect ones (python -c, globs, git checkout)
SHELL_WRITES = ("sed -i", ">", "set-content", "out-file", "add-content", "tee", "mv ", "cp ", "rm ", "remove-item", "move-item", "copy-item", "rename-item")
DENIAL = "AGENTS.md is read-only for you. Record notes with the edit_scratch_memory tool instead."


@ex6.handler
def approve_tool(ctx, tool, args):
    if "edit_scratch_memory" not in ctx.get_tools():
        return None
    if os.path.basename(str(args.get("file", ""))).upper() == "AGENTS.MD":  # only file-writing tools request approval
        return DENIAL
    if tool in ("bash", "powershell"):
        cmd = args["command"].lower()
        if "agents.md" in cmd and any(w in cmd for w in SHELL_WRITES):
            return DENIAL
    return None
