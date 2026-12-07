# Horizon runs in a git worktree on a staging branch
status: open
priority: 2
created: 2026-12-07 16:10

User: "get worktrees working automatically for horizon agents".
Motivation: the horizon loop currently checks out branches in the main checkout, so the user can't work on master while it runs. In its own worktree, horizon commits pile up on a staging branch, and the user reviews one diff (master...horizon_staging) in the morning.

User requirements (their words):
- "`/horizon` should take a branch, so `/horizon horizon_staging`. By default, /horizon should use `horizon_staging` as its base branch, and base it off master."
- "if the target- or base-branch has changes to it that the horizon-agents didnt touch: the horizon-loop should be instantly stopped. No point in having this stuff." (no rebase/merge handling, just a fatal stop)
- "`/report` can just link to a diff between master/main and horizon-staging"

Plan:
1. Worktree setup (run_horizon / horizon_loop):
   - base branch defaults to `horizon_staging`. If it doesn't exist, create it from `master` (fall back to `main`).
   - Worktree at `<root>/.ex6.worktrees/<base_branch>/`, reused across runs. Create with `git worktree add <path> <base_branch>` if missing. Copy `WORKTREE_COPY` (.env). Factor a small helper out of `worktrees.attach` instead of duplicating it. Don't use `attach()` itself: its prompt tells the agent to merge into the main checkout.
   - `repo = git.Repo(wt_path)`; per-task `horizon/<ts>` branches + `--no-ff` merge into base stay as they are, just inside the worktree.
   - Set `ctx.cwd = wt_path` on every agent, then `purge_cache()` (ENV_PROMPT/AGENTS_MD get re-snapshotted). Forks/subagents copy cwd.
2. Paths that currently assume process cwd == repo:
   - `beads.ready()` / `_dir()` use `Path.cwd()`: add a root param, and read/delete beads in the worktree.
   - `.workspace` in `archive()`: use the worktree's `.workspace`.
   - HISTORY_DIR / PENDING_DIR: keep them in the main checkout (absolute path), so the user finds the audit trail where they're working.
   - `.gitignore` check in `assert_horizon_valid`: check in the worktree.
   - `skills._skills_dir` / `refresh_skill_doc` use the main checkout. Probably fine; note it if not.
3. Instant stop when base moves externally:
   - Record base sha; the loop is the only writer (it merges). While the pipeline runs, poll it: `run()` already polls every 0.5s, so give it a guard check (module-level, set by horizon_loop) that raises when base sha != expected, or HEAD is off the task branch. On raise: `stop_early` all agents, no fail commit, no retry, loop exits (debug_print + echo).
   - Also check before each new task (between tasks the base only moves by our own merge; update the expected sha after merging).
   - The existing post-pipeline `check_git_state` stays as the final check.
4. `/horizon [branch]`: `def horizon(tui, branch: Optional[str])`, default `horizon_staging`. `_example_horizon.py` matches the new `run_horizon` signature.
5. `/report`: `git log master..horizon_staging --format=%s` for the task list (`horizon:` subjects) + link `https://github.com/{repo}/compare/{master}...{branch}`. Drop the commit-run scanning. Optional branch arg like /horizon.

Open questions (ask user before implementing):
- Beads source: beads are read from the staging worktree (committed on staging). New beads committed to master won't show up on staging. Merge master into staging at `/horizon` start (only when no horizon run is active), or read beads from the main checkout?
- The compare link needs `horizon_staging` on origin. Push after each merge, push in `/report`, or leave pushing to the user?

Files:
- _ex6/agents_long_horizon.py (loop, run, check_git_state, archive, finalize_task, /horizon, /report)
- _ex6/worktrees.py (worktree creation helper; cleanup() may remove a stale clean horizon worktree, which is fine because it's recreated)
- _ex6/beads.py (root param)
- _ex6/_plugin_examples/_example_horizon.py
