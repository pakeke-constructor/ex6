# AI-first editor: ex6, git diff, file tree, text editing
status: open
priority: 2
created: 2027-01-01 17:29

## Motivation
"what if we build our own custom editor? fully AI, like cursor? we can reimagine our dev flow entirely. i dont read the code much anyway.
all i really look at is the git-diff, and occasionally the file-tree. I never use errors or plugins really"
"i still use text-editing occasionally (for writing markdown and some comments), so we would still need some good features of text editor."

VS Code is mostly unused weight in this flow, and its terminal limits ex6 (sixel images cost sharp text).

## Scope
One window replacing VS Code for this flow. Nothing else until it has been used for real:
- ex6, running unmodified in a terminal pane
- git diff (HEAD vs working tree, working side editable), updates live as agents edit
- file tree
- text editor, with vim mode (user has vscodevim + ~/.vimrc remaps)

Not in scope (user: "getting ahead of urself with features"): comment-to-agent, accept/reject hunks, attribution, LSP, plugins.

## Design
- `editor/editor.py`: pywebview window (no Electron). JS calls python through pywebview's bridge. ex6 runs in a ConPTY (pywinpty).
- `editor/index.html`: layout + glue. Monaco (VS Code's editor: text + diff), monaco-vim, xterm.js (VS Code's terminal).
- Layout: changes + files far left, editor in the middle, ex6 on the right.
- File icons: VS Code's Seti font + mapping, copied into `editor/seti/` from its theme-seti extension.
- Start menu/taskbar icon: `editor/install.py` (run again after moving the folder, eg merging to master). It opens `editor.py --pick`, a folder dialog. Right-click -> "New folder..." does the same while a window is open.
- No save feature: edits autosave 300ms after typing stops (failed saves retry).
- Files change under the editor all the time (agents): open files reload. If one changes while you type, the disk version wins and undo brings yours back.
- Keys: same vim grammar everywhere, each pane owns its keys (ex6: its keymap, text/diff: monaco-vim, side bar: `SIDE_KEYS`). Not one shared keymap: `dd` has to mean something else in each pane.
- `GLOBAL_KEYS` work in every pane and mode, so they always have a modifier: alt+h/l move focus, alt+b side bar, ctrl+p open file. Not ctrl+h: that's ctrl+backspace in a terminal.
- ex6 -> editor: `_ex6/editor.py` prints an escape sequence (OSC 6006 + json), xterm.js catches it, `ex6Commands` runs it.
- Git is called with `--no-optional-locks`, so polling never fights an agent for index.lock.

## Notes
- 2027-01-01: first version works (ex6 pane, live diff, tree, vim text editing, autosave). Run: `cd editor && npm ci --ignore-scripts`, then `uv run editor/editor.py [project dir]`.
- pythonnet (pywebview) sets PYTHONHOME process-wide; child_env() drops it, else ex6 gets the wrong stdlib.
- Runs the installed `ex6` from PATH, not the branch copy: ex6 only recognises its own repo from its own checkout, else it scaffolds starter files there.
- Remaining: use it for real work, then decide what's missing. Merge or drop.
