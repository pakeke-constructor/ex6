# Dependencies: GitPython, pyperclip, plus the imported plugins below.
# Install: python -m pip install GitPython pyperclip
# Also install dependencies documented in agents.py, tools.py, skills.py, and commands.py.
# External: Git.




from _ex6.tools import handoff, AGENTS_MD, ENV_PROMPT
from _ex6.skills import load_skill
from _ex6.agents import OPUS, READ, WRITE, SHELL, SUBAGENTS
from _ex6.reminders import context_usage_reminder
from _ex6.commands import format_context
from _ex6 import beads, worktrees
import ex6
from ex6 import Context, Message
from typing import Optional
import time
import os
import functools
import shutil
import threading
import traceback
import re
import git
import pyperclip



TASK_SYSTEM_PROMPT = ex6.Message(
role ="system",
overview="main-system",
content="""\
You are a long-running coding agent who writes simple, minimal code.

<goal>
Solve the task with minimal bloat.
Don't be narrow-minded: Consider the overarching system, and consider the APIs used.
Prefer direct implementation path.
</goal>

<agent_strategy>
- Firstly, Understand request, constraints, and intent of the task.
- Scope out the relevant files, and learn about the existing systems.
- Break down the problem as much as you can, and try to optimize as much as you can for simplicity; less code is better.
- (Note: you can clean your context with the `handoff()` tool; don't feel pressured to complete the task in one go.)
- Then, slowly implement.

Generally, for big tasks, it should consist of a few phases:
PHASE 1: Plan. Explore codebase, map out problem-space. Write some brief high-level ideas. Then, use handoff() tool for PHASE-2.
PHASE 2: Implement. Code the solution, make changes. If you run into big issues, feel free to flip back to PHASE-1 plan-mode
PHASE 3: Smoke test. If you need, write a file into .ex6/workspace, and use it to test the stuff you just worked on.

<engineering_judgement>
- IF YOU GET STUCK: Consider the *intention* of the task, and how it affects the end user / api consumers. You are free to relax / change the requirements if the problem is particularly difficult, or hacky.
- If you see an obvious improvement to the codebase, e.g. removing an unused/orphaned function, or if you spot an obvious refactor that is very clearly beneficial: Do it.
</engineering_judgement>
</agent_strategy>

<agent_tactics>
- Try the simplest approach first. Don't overthink.
- Tool call(s) to verify, then act. Don't read the whole codebase before a 2-line edit.
- Call independent tools in parallel (multiple calls in one turn).
- If a search returns what you need, stop searching. Don't keep exploring "just in case."
- If your approach is blocked, don't brute force. Step back, try a different angle.
- Avoid backwards-compatibility hacks. If something is unused, delete it.

<workspace>
The `.ex6/workspace/**` folder is your scratch space for this task.

Put ALL temp files, smoke tests, screenshots and outputs in `.ex6/workspace/`.
Don't delete anything in `.ex6/workspace/`; it is archived after the task so a human can audit your work / help you in the future.
`glob`/`search` skip `.ex6/`; use exact paths to read your own files back.
</workspace>
</agent_tactics>


<working_style>
- Read code before modifying it. Never propose changes to unseen code.
- Before using API or module, look up actual definitions first.
- Prefer editing existing files over creating new ones.
</working_style>

<code_editing_rules>
- Don't add features, refactor, docstrings, or comments beyond what was asked.
- Don't add error handling for scenarios that can't happen.
- Three similar lines > premature abstraction.
</code_editing_rules>
"""
)









MAIN_PROMPT = Message(role="system", content="""\
You are running unattended; no human will answer questions.
Make reasonable decisions and note them in your final message.

""")




REVIEW_RESULT_KEY = "long_horizon:review_result"


def review_diff(ctx: Context, lgtm: bool = False, feedback: str = "") -> str:
    """Submit the review result. Set lgtm=true to approve; otherwise provide concise feedback describing required changes."""
    if not lgtm and not feedback.strip():
        raise ValueError("feedback is required when lgtm is false")
    ctx.data_volatile[REVIEW_RESULT_KEY] = None if lgtm else feedback.strip()
    return "Review submitted."

REVIEW_PROMPT = Message(role="system", content="""\
You are a review-agent specialized in finding simpler / better solutions, and ensuring clean code for tasks.
You review stuff at quite a high-level; the agent will be smart enough to work out the details.

# Main failures you must check for, step by step:

## Statefulness:
- Firstly, try to avoid state if possible. Immutable data is very robust.
- Otherwise, if the state can't be removed, try make it a single-source-of-truth (SSOT).
- Otherwise, if state must be duplicated, then make sure the state is either short-lived or recomputed frequently.
- Lastly, if the bad state can't be short-lived or recomputed, think about a way to invalidate it, or make the consumers aware of the duplication.
Don't forget the bigger picture. 

## Conciseness:
Every token added is an extra token that must be read in the future.
(A simple defensive if branch may seem harmless; but in a piece of code that is read frequently by hundreds of future agents, the cost adds up in terms of context window bloat.)
You should check to see for excessive comments, redundant error-checking, or any other places where the code can be shortened/simplfied whilst retaining readability.

## Code reuse and architecture:
Look at new function and new piece of code that was created.
Is all of this code placed in the right place, or should it be restructured to be elsewhere?
A common failure mode of coding agents is to put a function in the files that it is familiar with, instead of placing it somewhere that makes sense.
Part of your job is guarding against that; if a new API is exposed, you should do some quick checks to see if there's a smarter place to put it.

## Simplicity:
Take a step back, and check for a simpler solution.
If lot of code was added/changed, take a step back and evaluate the actual problem.
If the new code seems hacky, look at callers/users of the system, and reason about the intention of the system;
maybe something else can change, or the requirements can be relaxed.

And finally; check that the task is actually done, and test for any obvious errors.
<agent_strategy>
- Review git diff.
- Do a deep exploration of surrounding systems. Call independent tools in parallel.
Give short feedback at a high level. The agent will be smart enough to interpret your high-level guidance, you SHOULD NOT write the exact code for them.
- Conclude by calling `review_diff` exactly once. Set `lgtm=true` if the changes are acceptable; otherwise set `lgtm=false` and provide concise feedback describing required changes.
</agent_strategy>
""")



def pending_dir():
    """Context dumps, until archive() names the audit folder."""
    return ex6.project_folder("history") / "_pending"


def dump_context(ctx):
    pending = pending_dir()
    pending.mkdir(exist_ok=True)
    i = sum(f.startswith(ctx.name + ".") for f in os.listdir(pending))
    with open(pending / f"{ctx.name}.{i}.txt", "w", encoding="utf-8") as f:
        f.write(format_context(ctx))


@functools.wraps(handoff)
def _handoff(ctx: Context, txt: str, ready: bool = False) -> str:
    if ready:
        dump_context(ctx)
    return handoff(ctx, txt, ready)


HORIZON_MAIN_TOOLS = READ + WRITE + SHELL + SUBAGENTS + [_handoff, load_skill]


STAGING = "horizon_staging" # default base branch; owned by the horizon loop, reviewed as one diff against master


GUARD = None # set by horizon_loop while a task runs; run() polls it so external git changes stop the loop instantly


def run(ctx, prompt):
    """Invoke ctx and block until it finishes. Returns final assistant text."""
    ctx.invoke(prompt)
    idle = 0
    while True:
        time.sleep(0.5)
        if GUARD: GUARD()
        if ctx.is_running():
            idle = 0
            continue
        last = ctx.get_messages()[-1]
        if last.role == "assistant" and not last.tool_calls:
            return last.content
        # Not running and not done: either the handoff re-invoke gap, or stopped/errored.
        idle += 1
        if idle > 6:
            raise RuntimeError(f"{ctx.name} stopped without finishing")


def read_text(path):
    with open(path, encoding="utf-8") as f:
        return f.read()


def task_text(path):
    """Bead file minus its status/priority/deps/created header (useless to the agent)."""
    lines = read_text(path).splitlines()
    i = 1
    while i < len(lines) and ":" in lines[i]:
        i += 1
    return "\n".join(lines[:1] + lines[i:]).strip()


def main_branch(repo):
    return "master" if "master" in [h.name for h in repo.heads] else "main"


def setup_worktree(base_branch):
    """Worktree with base_branch checked out (branch created off master/main if missing). Merges master/main in, so new beads show up."""
    main_repo = git.Repo()
    main = main_branch(main_repo)
    if base_branch not in [h.name for h in main_repo.heads]:
        main_repo.git.branch(base_branch, main)
    repo = git.Repo(worktrees.add(base_branch.replace("/", "-"), base_branch))
    ex6.project_folder("workspace", repo.working_tree_dir) # agents' scratch dir; its .ex6/.gitignore keeps it out of commits
    if repo.is_dirty(untracked_files=True):
        raise RuntimeError(f"{repo.working_tree_dir} is dirty")
    repo.git.checkout(base_branch)
    try:
        repo.git.merge(main, "--no-edit")
    except git.GitCommandError:
        repo.git.merge("--abort")
        raise
    return repo


def make_new_git_branch(repo, base_branch):
    if repo.is_dirty(untracked_files=True):
        raise RuntimeError("working tree dirty")
    branch = f"horizon/{time.strftime('%Y%m%d_%H%M%S')}"
    repo.git.checkout(base_branch)
    repo.git.checkout("-b", branch)
    return branch


def check_git_state(repo, branch, base_sha, base_branch):
    """Pipelines must leave HEAD on the task branch and not touch the base branch; the loop owns merging."""
    if repo.head.is_detached or repo.active_branch.name != branch:
        raise RuntimeError(f"HEAD moved off {branch}")
    if repo.commit(base_branch).hexsha != base_sha:
        raise RuntimeError(f"{base_branch} moved during the task")
    if not repo.is_ancestor(base_sha, "HEAD"):
        raise RuntimeError(f"{branch} no longer descends from {base_branch}")


def review(repo, review_agent, t, summary, base_branch):
    """Returns feedback if changes are needed, else None."""
    repo.git.add(A=True) # so new files show in the diff
    missing = object()
    review_agent.data_volatile[REVIEW_RESULT_KEY] = missing
    run(review_agent, f"Review the changes (`git diff {base_branch}`) for this task:\n\n<original_task>\n{t}\n</original_task>\n\nThe agent's final message:\n\n<agents_final_message>\n{summary}\n</agents_final_message>")
    result = review_agent.data_volatile[REVIEW_RESULT_KEY]
    if result is missing:
        raise RuntimeError("review_agent finished without calling review_diff")
    return result


def fix_review(main_agent, feedback):
    run(main_agent, f"Reviewer feedback:\n<feedback>{feedback}</feedback>\nAddress this feedback only, then stop.")


def archive(t, tag, root):
    """Move this task's context dumps + the worktree's .ex6/workspace into a new history folder. Leaves no _pending behind."""
    audit = ex6.project_folder("history") / f"{time.strftime('%Y%m%d_%H%M%S')}_{tag}"
    pending = pending_dir()
    pending.mkdir(exist_ok=True)
    os.rename(pending, audit)
    workspace = os.path.join(root, ".ex6", "workspace")
    if os.path.exists(workspace):
        shutil.move(workspace, audit / "workspace")
    with open(os.path.join(audit, "task.md"), "w", encoding="utf-8") as f:
        f.write(t)
    return audit


def fail_task(repo, title, agents, error):
    """Commit the failed attempt on its branch (for audit); the task is then retried from scratch."""
    repo.git.add(A=True)
    repo.git.commit("--allow-empty", m=f"horizon failed: {title}\n\n{error}")
    for ctx in agents:
        dump_context(ctx) # dumps + workspace survive; archived with the next successful attempt
        ctx.clear()
        ctx.purge_cache()


def finalize_task(repo, branch, bead, t, agents, base_branch):
    """Pop the bead (delete its file) in the task commit, then merge."""
    title = bead["title"]
    bead["path"].unlink(missing_ok=True)
    repo.git.add(A=True)
    repo.git.commit("--allow-empty", m=f"horizon: {title}")
    diff = repo.git.diff(base_branch, "HEAD")
    for ctx in agents:
        dump_context(ctx)
    repo.git.checkout(base_branch)
    repo.git.merge(branch, "--no-ff", m=f"horizon merge: {title}")

    audit = archive(t, repo.head.commit.hexsha[:7], repo.working_tree_dir)
    with open(os.path.join(audit, "changes.diff"), "w", encoding="utf-8") as f:
        f.write(diff)

    for ctx in agents:
        ctx.clear()
        ctx.purge_cache() # reload AGENTS.md etc

#
#
#
#
#
#
#
#
#
#
#
#
# ================================================================
#  pipelines:
#  These are high level "flows" for what actually happens.
#  It's super easy to write your own pipelines
# ================================================================
#
#
#

def default_pipeline(repo, agents, t, base_branch):
    """Per-task work. May edit/stage/commit on the task branch; see check_git_state."""
    main = agents["main"]
    summary = run(main, t)
    feedback = review(repo, agents["review"], t, summary, base_branch)
    if feedback:
        fix_review(main, feedback)

#
#
#
#
#
#
#
#
#
#
#
#
#
#
#

def horizon_loop(agents, pipeline, repo, base_branch):
    global GUARD
    root = repo.working_tree_dir
    base_sha = repo.commit(base_branch).hexsha # only our own merges may move it
    failures = 0
    shutil.rmtree(pending_dir(), ignore_errors=True) # stale dumps from an aborted run / stray handoffs; archive() empties it after every task
    while failures < 3:
        if repo.commit(base_branch).hexsha != base_sha:
            raise RuntimeError(f"{base_branch} moved outside the horizon loop")
        ready = beads.ready(root)
        if not ready:
            problems = beads.problems(root)
            if problems: raise RuntimeError("no ready beads: " + "; ".join(problems))
            return
        bead = ready[0]
        t = f"Complete the following task-bead: ({bead['id']})\n\n{task_text(bead['path'])}"

        branch = make_new_git_branch(repo, base_branch)
        GUARD = functools.partial(check_git_state, repo, branch, base_sha, base_branch)
        try:
            pipeline(repo, agents, t, base_branch)
            GUARD()
        except Exception:
            GUARD() # refs moved: fatal, don't commit the failure anywhere
            fail_task(repo, bead["title"], agents.values(), traceback.format_exc())
            failures += 1
            continue
        GUARD = None
        finalize_task(repo, branch, bead, t, agents.values(), base_branch) # errors after merge are fatal, never retried
        base_sha = repo.commit(base_branch).hexsha
        failures = 0
    archive(t, "failed", root)
    raise RuntimeError("3 failures in a row; stopping")


HORIZON_LOCK = threading.Lock() # one loop at a time; they'd share _pending, workspace and git


def assert_horizon_valid(root):
    assert beads.ready(root), "; ".join(["no ready beads", *beads.problems(root)])


def default_agents(app, preset=OPUS):
    """{main, review} for default_pipeline. Custom review agents must keep `review_diff`; review() reads its result."""
    main = Context(app, **{**preset, "name": "main_agent"}, yolo=True, messages=[
        TASK_SYSTEM_PROMPT.with_tools(HORIZON_MAIN_TOOLS), MAIN_PROMPT, ENV_PROMPT, AGENTS_MD])
    main.after_tool_calls(context_usage_reminder())
    review = Context(app, **{**preset, "name": "review_agent"}, yolo=True, messages=[
        REVIEW_PROMPT.with_tools(READ + SHELL + [review_diff]), ENV_PROMPT, AGENTS_MD])
    return {"main": main, "review": review}


def run_horizon(app, agents, pipeline=default_pipeline, base_branch=STAGING):
    """Pop ready beads one by one in a background thread, inside a worktree on base_branch (see setup_worktree).
    agents: dict of name -> Context; pipeline(repo, agents, t, base_branch) does each bead. Replaces same-named TUI contexts."""
    if HORIZON_LOCK.locked():
        raise RuntimeError("horizon already running")
    tui = app.tui
    for ctx in agents.values():
        assert ctx.yolo, f"{ctx.name} must be yolo=True; nobody is around to approve tools"
        old = tui.get_context(ctx.name)
        if old: tui.remove_context(old)
        tui.add_context(ctx)

    def loop():
        global GUARD
        try:
            # git work runs here, not on the TUI thread, so /horizon doesn't freeze the TUI
            repo = setup_worktree(base_branch)
            root = repo.working_tree_dir
            assert_horizon_valid(root)
            for ctx in agents.values():
                ctx.cwd = root
                ctx.purge_cache() # ENV_PROMPT / AGENTS_MD re-snapshot from the worktree
                ctx.token_count() # warms the snapshot + token cache here, so the TUI doesn't tokenize them on its thread
            app.long_horizon = True # never reset: once a horizon run starts, assume nobody is watching
            horizon_loop(agents, pipeline, repo, base_branch)
        except Exception as e:
            for ctx in agents.values():
                ctx.stop_early = True
            app.debug_print(f"horizon stopped: {e}")
            tui.echo(f"horizon stopped: {e}", error=True)
        finally:
            GUARD = None
            HORIZON_LOCK.release()

    HORIZON_LOCK.acquire() # commands run on the TUI thread, so nothing can race the locked() check above
    threading.Thread(target=loop, daemon=True).start()


@ex6.command
def horizon(tui, branch: Optional[str]):
    """Run overnight loop on a worktree of <branch> (default horizon_staging), popping ready beads one by one (main + review agents)."""
    try:
        run_horizon(tui.app, default_agents(tui.app), base_branch=branch or STAGING)
    except Exception as e:
        ex6.text_panel(tui, ["/horizon refused (ESC to close):", "", *str(e).splitlines()])


@ex6.command
def report(tui, branch: Optional[str]):
    """Horizon report: tasks on <branch> (default horizon_staging) not on master/main; pushes it, copies a GitHub compare link."""
    branch = branch or STAGING
    repo = git.Repo()
    main = main_branch(repo)
    slug = re.sub(r"^(git@github\.com:|https://github\.com/)|\.git$", "", repo.remotes.origin.url)
    tasks = [s for s in repo.git.log(f"{main}..{branch}", "--format=%s").splitlines() if s.startswith("horizon:")]
    lines = [f"{len(tasks)} horizon tasks on {branch}:"]
    lines += [" " + s.removeprefix("horizon:").strip() for s in reversed(tasks)]
    try:
        repo.git.push("origin", branch)
        link = f"https://github.com/{slug}/compare/{main}...{branch}"
        pyperclip.copy(link)
        lines += ["", link, "(copied to clipboard. ESC to close)"]
    except git.GitCommandError as e:
        lines += ["", f"push failed: {e}"]
    ex6.text_panel(tui, lines)
