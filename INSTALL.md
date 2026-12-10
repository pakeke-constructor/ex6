# Installing ex6

This guide is for a human and their coding agent (Claude Code, Codex, pi, ...) working through it together.
Agent: follow the steps in order and check each one before moving on. Do installs and downloads yourself without asking. Only stop for a decision or a login the user has to do.

## What ex6 is

ex6 is a minimal terminal harness for coding agents. Everything in the context window is explicit: you can see every system prompt, tool schema and message, and you decide what goes in.
On its own, ex6 does nothing. Plugins (plain Python files) define the agents, tools, LLM backends and even parts of the UI.

## Architecture (1-minute version)

```
~/.ex6/
  ex6.py          the whole core: App, TUI, Context, Message, plugin loader, rendering
  ex6_setup.py    writes a starter plugin into a project
  AGENTS.md       full reference for writing plugins
  _ex6/           core plugins: providers, tools, agents, themes, commands, ... (your copies)
your-project/
  _ex6/*.py       project plugins: which agents exist in this project
```

- A Context is an agent: a conversation (system prompt + messages), a model, and tools. Each entry in the left-hand list is a Context.
- On startup ex6 loads every `.py` file from three places, in this order: `_ex6/` next to `ex6.py`, then the user folder (`%APPDATA%/ex6/_ex6`, `~/Library/Application Support/ex6/_ex6`, or `~/.local/share/ex6/_ex6`), then `./_ex6/` in the current directory. Then it calls each file's `setup(app)`. Files that start with `_` are skipped.
- Plugins hook in through decorators: `@ex6.command` (`/commands`), `@ex6.key`, `@ex6.handler` (chains: LLM backend selection, tool approval, ...), `@ex6.override` (replace one core function).
- Which backend runs each model:
  - `anthropic/...` -> Claude Code (`claude` CLI, uses your Claude subscription)
  - `openai/...` -> Codex backend (ChatGPT subscription, credentials in `~/.codex/auth.json`)
  - anything else, or any model id with a `:` suffix -> OpenRouter (`OPENROUTER_API_KEY`, pay per token)

## 1. Python

You need Python 3 (ex6 is developed on 3.14). On Windows the launcher is often `py -3`, not `python`. Below, `python` means whichever one works. Commands are bash; translate them for PowerShell if that's the user's shell.

## 2. Install the core into ~/.ex6

```
mkdir -p ~/.ex6 && cd ~/.ex6
RAW=https://raw.githubusercontent.com/pakeke-constructor/ex6/master
curl -fLO $RAW/ex6.py -fLO $RAW/ex6_setup.py -fLO $RAW/requirements.txt
python -m pip install -r requirements.txt
```

## 3. Add the `ex6` command

Add a shell alias so the user can type `ex6` in any project folder. Use the absolute path to the Python you used in step 1.

- bash/zsh: append `alias ex6='python ~/.ex6/ex6.py'` to `~/.bashrc` or `~/.zshrc`. On Windows Git Bash, `~/.bashrc`.
- PowerShell: append `function ex6 { python "$HOME\.ex6\ex6.py" @args }` to `$PROFILE` (create the file if it doesn't exist).

Check in a new shell that `ex6` resolves (`type ex6` / `Get-Command ex6`). Don't launch it yet: it needs plugins.

## 4. Pull in the plugins

The plugins become the user's own copies in `~/.ex6/_ex6/`, free to edit or delete. Download the repo into a fresh temp folder and copy them over:

```
SRC=$(mktemp -d)
curl -fL https://github.com/pakeke-constructor/ex6/archive/refs/heads/master.tar.gz | tar xz -C "$SRC"
cp -r "$SRC/ex6-master/_ex6" "$SRC/ex6-master/AGENTS.md" ~/.ex6/
rm -rf "$SRC"
```

Every plugin loads on startup, so install what they need. Each plugin's first lines include an `# Install:` comment listing its packages. Install all of them:

```
grep -h "^# Install:" ~/.ex6/_ex6/*.py | sed 's/.*pip install //' | xargs python -m pip install
```

To skip a plugin, delete its file (or rename it to start with `_`). Check `AGENTS.md` first, since some plugins import others.

## 5. Pick at least one LLM backend

Ask the user which of these they already have. The logins are theirs to do; never print secrets.

- Claude subscription: Claude Code installed and logged in, so `claude --version` works. Cost: $0 metered (uses subscription quota).
- ChatGPT subscription: Codex CLI logged in (`codex login`), so `~/.codex/auth.json` exists (or set `CODEX_HOME`). Cost: $0 metered.
- OpenRouter: `OPENROUTER_API_KEY` environment variable set. Costs real money.

## 6. Set up a project

From the root of the project the user wants to work in:

```
python -c "import sys, os; sys.path.insert(0, os.path.expanduser('~/.ex6')); import ex6_setup; ex6_setup.run()"
```

This creates:
- `_ex6/my_project.py`: calls `add_default_agents(app)` (`_ex6/agents.py`): OPUS, ASTRA, SOL, SONNET, TERRA, LUNA (anthropic/ via Claude Code, openai/ via Codex) plus `ex6a`.
- `pyrightconfig.json`: lets editors resolve `import ex6`.

Existing files are left alone. (Running `ex6` in a folder with no agents offers the same setup.)

Edit `_ex6/my_project.py` to match the backends from step 5:
- Only one subscription, or OpenRouter only: replace `add_default_agents(app)` with explicit contexts, for example:

```python
from ex6 import Context
from _ex6.agents import MAIN_SYSTEM_PROMPT, MAIN_TOOLS, OPUS
from _ex6.tools import ENV_PROMPT, AGENTS_MD
from _ex6.provider_openrouter import invoke_openrouter

messages = [MAIN_SYSTEM_PROMPT.with_tools(MAIN_TOOLS), ENV_PROMPT, AGENTS_MD]
app.tui.add_context(Context(app, **OPUS, messages=messages))  # Claude Code subscription
app.tui.add_context(Context(app, "main", model="anthropic/claude-sonnet-4.5", reasoning="high",
                            messages=messages, invoke_llm=invoke_openrouter))  # OpenRouter
```

`AGENTS_MD` includes the project's `AGENTS.md` in context, if the project has one.

## 7. Verify (headless)

The TUI needs a real interactive terminal, so a coding agent can't drive it. Check the install headlessly instead. Save this as a temporary file outside the project (e.g. `/tmp/ex6_check.py`) and run it from the project root:

```python
import os, sys, time
sys.path.insert(0, os.path.expanduser("~/.ex6"))
import ex6

app = ex6.App()
app.tui = ex6.TUI(app)
ex6._load_plugins(app)                     # same loader the TUI uses
print([(c.name, c.model) for c in app.tui.contexts])

for ctx in app.tui.contexts:               # one tiny live call per agent
    ctx.invoke("Reply with exactly: ex6 ok")
    time.sleep(0.5)
    while ctx.is_running():
        time.sleep(0.5)
    err = ctx.llm_result and ctx.llm_result.error
    print(ctx.name, "->", err or ctx.get_messages()[-1].content)
```

Expected output: the list of agents, then `ex6 ok` from each. If it fails:
- `ModuleNotFoundError`: a missing package. Install it and rerun.
- An error mentioning `claude`, `auth.json` or a 401: that backend isn't logged in (step 5). Remove that agent or have the user log in.
- Logs: `ex6.App().debug_path` prints the exact log path (`.../logs/<project>-<hash>/debug.log`).

Deeper provider check (caching, tool calls, images); the default backends cost $0:

```
cd ~/.ex6 && python -m _ex6.providers_test anthropic openai
```

Delete the temporary check script afterwards.

## 8. Run it

The user runs `ex6` from the project root in their own terminal.

Basics (vim-like):
- `j`/`k`: switch agent. `i` or Enter: type a prompt. `Esc`: back to NORMAL.
- Tool calls ask for approval: Enter approves, or type a reason to deny. `z` toggles yolo (auto-approve) for the agent.
- `s` or `ctrl-x`: stop. `f`: fork the agent. `n`: new agent. `w`: zoom.
- `/` opens commands. `?` or `/help` lists every key.

## Updating

- Core: re-download `ex6.py` (step 2).
- Plugins: they're the user's copies, so don't overwrite them blindly. Download the repo into a temp folder (step 4), diff its `_ex6/` against `~/.ex6/_ex6/`, and copy over only what the user wants.

## Next steps

- Write your own agents: a system prompt plus a tool list. See `~/.ex6/_ex6/agents.py` for presets and tool groups (READ/WRITE/SHELL/SUBAGENTS/ASK).
- Personal plugins for every project (themes, logging, keybinds) go in the user `_ex6/` folder from the Architecture section.
- Full reference: `~/.ex6/AGENTS.md`.
