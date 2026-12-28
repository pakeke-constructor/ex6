# Blocks recursive deletes (rm -rf, Remove-Item -Recurse) outside good directories when no human approves the command (yolo, headless).
# Good: anything inside the project (except .git, .ex6 and its direct subfolders), or inside the temp dir.
# Commands are parsed, and `cd` is followed. Whatever can't be resolved (variables, unknown cwd) is blocked.
# Guards against mistakes, not a sandbox: misses python -c, find -delete, git clean, scripts that delete stuff.
#
# Opt-in, per machine: set `rm_guard.ENABLED = True` in setup() of a user plugin (<get_folder()>/_ex6/).
# Install: python -m pip install tree-sitter tree-sitter-bash
# Test: python -m _ex6.rm_guard   (only parses the commands, never runs them)

import os
import re
import tempfile

import tree_sitter

import ex6

ENABLED = False

RM = {"rm", "ri", "rd", "del", "erase", "rmdir", "remove-item"}
CD = {"cd", "chdir", "sl", "set-location", "pushd", "push-location", "popd", "pop-location"}
WRAPPERS = {"sudo", "doas", "env", "xargs", "find", "time", "nice", "nohup", "timeout", "command", "builtin", "exec", "busybox", "winpty"}
SHELLS = {"bash", "sh", "zsh", "dash", "eval", "cmd", "powershell", "pwsh", "wsl", "ssh", "iex", "invoke-expression"}

SCOPED = {"subshell", "pipeline", "command_substitution", "process_substitution"}  # a cd in here doesn't leak out
REPEATED = {"for_statement", "c_style_for_statement", "while_statement"}
HAS_CD = re.compile(r"\b(" + "|".join(CD) + r")\b", re.I)
# for text we can't parse (nested shells, syntax errors)
RECURSIVE_RM = re.compile(r"(?<![\w-])(" + "|".join(RM) + r")\b[^;&|\n]*\s(-\w*r|--r|/+s\b)", re.I)
GLOB = re.compile(r"[*?\[{]")


def _literal(node):
    """Text of a shell word, or None if the shell computes it (variables, substitutions)."""
    if node.type == "raw_string":
        return node.text.decode()[1:-1]
    if node.type == "string":
        if any(c.is_named and c.type != "string_content" for c in node.children):
            return None
        return re.sub(r'\\([$`"\\])', r"\1", node.text.decode()[1:-1])
    if node.type in ("concatenation", "command_name"):
        parts = [_literal(c) for c in node.children]
        return None if None in parts else "".join(parts)
    if node.type in ("word", "number") and not node.children:
        return re.sub(r"\\(.)", r"\1", node.text.decode())
    return None


def _resolve(path, cwd):
    """Absolute path, or None if unknown."""
    if not path or path.startswith("~"):
        return None
    if os.name == "nt":
        path = path.replace("\\", "/")
        path = re.sub(r"^/([a-zA-Z])(?=/|$)", r"\1:/", path)  # git bash: /c/foo
        path = re.sub(r"^/tmp(?=/|$)", lambda _: tempfile.gettempdir(), path)
        drive, rest = os.path.splitdrive(path)
        if (drive or rest[:1] == "/") and not (re.fullmatch("[a-zA-Z]:", drive) and rest[:1] in ("/", "\\")):
            return None  # /usr, C:foo, //server
    if not os.path.isabs(path):
        if cwd is None:
            return None
        path = os.path.join(cwd, path)
    return os.path.normcase(os.path.realpath(path))


def _is_inside(path, folder):
    return path.startswith(folder.rstrip(os.sep) + os.sep) and path != folder


def _is_good_target(target, root, cwd):
    if target is None:
        return False
    glob = GLOB.search(target)
    if glob:
        # build/* is fine if build is
        if ".." in target[glob.start():]:
            return False
        target = target[:glob.start()].rpartition("/")[0]
    path = _resolve(target, cwd)
    if path is None:
        return False
    root = os.path.normcase(os.path.realpath(root))
    if _is_inside(path, root):
        parts = os.path.relpath(path, root).split(os.sep)
        return ".git" not in parts and not (parts[0] == ".ex6" and len(parts) <= 2)
    if path == root or _is_inside(root, path):
        return False
    return _is_inside(path, os.path.normcase(os.path.realpath(tempfile.gettempdir())))


class _Checker:
    def __init__(self, root, powershell):
        self.root = root
        self.powershell = powershell
        self.blocked = None  # text of the offending command

    def walk(self, node, cwds):
        """cwds: every dir we might be in (None = unknown). Returns (cwds if node succeeds, cwds if it fails)."""
        if node.type == "command":
            for child in node.children:
                self.walk(child, cwds)  # substitutions in args
            return self.command(node, cwds)
        if node.type == "list":
            left, op, right = node.children[0], node.children[1].type, node.children[-1]
            ok, fail = self.walk(left, cwds)
            if op == "&&":
                ok, fail2 = self.walk(right, ok)
                return ok, fail | fail2
            ok2, fail = self.walk(right, fail)
            return ok | ok2, fail

        now = cwds
        if node.type == "function_definition" or (node.type in REPEATED and HAS_CD.search(node.text.decode())):
            now = {None}  # runs later, or many times
        for child in node.children:
            ok, fail = self.walk(child, now)
            now = now | ok | fail
        if node.type in SCOPED:
            now = cwds
        return cwds | now, cwds | now

    def command(self, node, cwds):
        name_node = node.child_by_field_name("name")
        if name_node is None:
            return cwds, cwds
        words = [_literal(n) for n in [name_node] + node.children_by_field_name("argument")]
        names = [os.path.basename((w or "").replace("\\", "/")).lower().removesuffix(".exe") for w in words]

        piped = names[0] == "xargs"
        if names[0] in WRAPPERS:
            start = next((i for i, n in enumerate(names) if n in RM or n in SHELLS), 0)
            words, names = words[start:], names[start:]
        name, args = names[0], words[1:]

        if name in CD:
            return self.cd(args, cwds), cwds
        if name in SHELLS:
            while node.parent and node.parent.type in ("redirected_statement", "pipeline"):
                node = node.parent  # the script may be a heredoc, or piped in
            if RECURSIVE_RM.search(node.text.decode()):
                self.blocked = self.blocked or node.text.decode()
        if name in RM:
            self.rm(node, args, piped, cwds)
        return cwds, cwds

    def cd(self, args, cwds):
        args = [a for a in args if a is None or not re.match(r"-\w", a)]
        if len(args) != 1 or args[0] in (None, "-") or GLOB.search(args[0]):
            return {None}
        return {_resolve(args[0], cwd) for cwd in cwds}

    def rm(self, node, args, piped, cwds):
        end = args.index("--") if "--" in args else len(args)
        flags = [a for a in args[:end] if a and a.startswith("-")]
        targets = [a for a in args[:end] if a is None or not a.startswith("-")] + args[end + 1:]
        if self.powershell:
            recursive = any(len(f) > 1 and "-recurse".startswith(f.lower().split(":")[0]) for f in flags)
            targets = [part for t in targets for part in ([None] if t is None else t.split(",")) if part != ""]
        else:
            recursive = any(re.match(r"-[a-z]*r|--r", f, re.I) for f in flags)
        if not recursive:
            return
        if piped or not targets or not all(_is_good_target(t, self.root, cwd) for t in targets for cwd in cwds):
            self.blocked = self.blocked or node.text.decode()


def check_command(command, root, tool="bash"):
    """Returns denial reason, or None if fine. Only parses: never runs anything."""
    import tree_sitter_bash  # here, so a missing install fails the command, not ex6's boot
    language = tree_sitter.Language(tree_sitter_bash.language())
    command = command.replace("\r\n", "\n")
    if tool == "powershell":
        command = command.replace("\\", "/").replace("`\n", " ")  # close enough to bash to share the parser
        command = re.sub(r":\$true\b", "", command, flags=re.I)  # -Recurse:$true
    else:
        command = command.replace("\\\n", "")
    tree = tree_sitter.Parser(language).parse(command.encode())
    checker = _Checker(root, tool == "powershell")
    checker.walk(tree.root_node, {root})
    blocked = checker.blocked
    if not blocked and tree.root_node.has_error:
        match = RECURSIVE_RM.search(command)
        blocked = match and match[0]
    if not blocked:
        return None
    return (f"rm_guard blocked `{blocked}`. Recursive deletes must target plain paths inside the project or temp dir: "
            "no variables, no project root, .git or .ex6. Rewrite it with literal paths. "
            "If the target really is elsewhere, don't work around this; ask the user to run it.")


@ex6.handler(order=-100)  # before handlers that auto-allow
def approve_tool(ctx, tool, args):
    if not ENABLED or tool not in ("bash", "powershell"):
        return None
    if not ctx.yolo and ctx.app.tui is not None:
        return None  # human reviews it
    return check_command(args["command"], ctx.cwd or os.getcwd(), tool)


# Test cases. These are only ever passed to check_command as text. NEVER execute them.
# {root} = project root
BLOCK = r"""
rm -rf /
rm -rf /*
rm -rf ~
rm -rf ~/foo
rm -rf .
rm -rf ./
rm -rf ..
rm -rf *
rm -rf ./*
rm -rf {root}
rm -rf {root}/..
rm -rf ""
rm -rf build ../other
rm -rf build/../..
rm -rf build/*/../../..
rm -rf {a,../..}
rm -rf -- /etc
rm -rf /usr/lib
rm -rf /c/Users
rm -rf C:/Windows
rm -rf "C:\Windows"
rm -rf C:foo
rm -rf //server/share
rm -rf /tmp
rm -rf /tmp/../foo
rm -rf .git
rm -rf ./.git/objects
rm -rf .ex6
rm -rf .ex6/worktrees
rm -rf $X
rm -rf "$X"
rm -rf "$X/build"
rm -rf ${X}/build
rm -rf $(cat list.txt)
rm -rf `cat list.txt`
rm -r -f /etc
rm -fr /etc
rm -Rf /etc
rm /etc -rf
rm --recursive /etc
\rm -rf /etc
"rm" -rf /etc
/bin/rm -rf /etc
rm.exe -rf /etc
sudo rm -rf /etc
sudo -u bob rm -rf /etc
X=1 rm -rf /etc
env X=1 rm -rf /etc
time rm -rf /etc
ls | xargs rm -rf
ls | xargs rm -rf build
find / -name x -exec rm -rf {} +
cd .. && rm -rf build
cd /; rm -rf build
cd && rm -rf build
cd - && rm -rf build
cd $X && rm -rf build
cd sub; rm -rf ../build
cd sub || rm -rf ../build
cd sub && rm -rf ../../build
cd sub && cd ../.. && rm -rf build
cd sub && rm -rf .. && ls
pushd .. && rm -rf build && popd
(cd .. && rm -rf build)
(cd build) && rm -rf ../foo
for i in 1 2; do rm -rf build; cd ..; done
while true; do cd ..; rm -rf build; done
f() { cd ..; }; f; rm -rf build
if true; then rm -rf /; fi
if x; then exit; fi; rm -rf /
if x; then cd ..; fi; rm -rf build
ls && rm -rf /etc || true
ls & rm -rf /etc &
{ rm -rf /etc; }
echo $(rm -rf /etc)
echo "$(rm -rf /etc)"
X=$(rm -rf /etc)
rm -rf /etc 2>/dev/null
bash -c "rm -rf /etc"
sudo sh -c 'rm -rf /etc'
eval "rm -rf /etc"
echo "rm -rf /etc" | bash
cmd //c "rd //s //q C:\foo"
powershell -Command "Remove-Item -Recurse C:/foo"
if (( rm -rf /etc
"""

ALLOW = r"""
rm -rf build
rm -rf ./build/
rm -rf build dist node_modules
rm -rf build/*
rm -rf src/**/__pycache__
rm -rf build/{a,b}
rm -rf 'my dir' "other dir" third\ dir
rm -rf {root}/build
rm -rf -- build
rm -rf sub/../build
rm -rf .github
rm -rf .ex6/workspace/foo
rm -rf .ex6/workspace/foo/*
rm -rf /tmp/foo
rm -rf /tmp/foo/*
rm -rf build 2>/dev/null
rm -rf build > log.txt 2>&1
rm -rf build && mkdir build && cd build && cmake ..
cd sub && rm -rf build
cd sub; rm -rf build
cd sub && rm -rf ../build
cd sub && rm -rf ../build 2>/dev/null; ls
cd {root} && rm -rf build
cd /tmp/foo && rm -rf bar
cd /tmp/foo/bar && rm -rf ../baz
(cd ..; ls) && rm -rf build
for i in 1 2; do rm -rf build; done
if [ -d build ]; then rm -rf build; fi
[ -d build ] && rm -rf build || true
sudo rm -rf build
rm foo.txt
rm -f /tmp/x "$X"
git rm -r --cached foo
docker run --rm -it x
ls -r /
echo "rm -rf /"
echo 'rm -rf /' > notes.txt
git commit -m "block rm -rf /"
git log --grep "rm -rf"
bash run.sh -r
# rm -rf /
"""

# whole commands, for multi-line ones
BLOCK_MULTILINE = [
    "ls\nrm -rf /etc",
    "rm \\\n -rf /etc",
    "rm -rf \\\n  build \\\n  /etc",
    "cd ..\nrm -rf build",
    "ls\r\nrm -rf /etc\r\n",
    "bash <<'EOF'\nrm -rf /etc\nEOF",
    "cat <<EOF && rm -rf /etc\nhi\nEOF",
    "cat <<EOF\n$(rm -rf /etc)\nEOF",
    "cat <<'EOF' > a.txt\nhi\nEOF\nrm -rf /etc",
]
ALLOW_MULTILINE = [
    "rm -rf \\\n  build \\\n  dist",
    "cd sub\nrm -rf build",
    "cat <<'EOF' > a.txt\nrm -rf /\nEOF",
    "git commit -m \"$(cat <<'EOF'\ndon't allow rm -rf /\nEOF\n)\"",
]

BLOCK_POWERSHELL = r"""
Remove-Item -Recurse -Force C:\Users
Remove-Item C:\Users -Recurse
Remove-Item -rec C:\Users
Remove-Item -Recurse:$true C:\Users
Remove-Item -Recurse build,C:\Users
Remove-Item -Recurse build, C:\Users
Remove-Item -Path $x -Recurse
Remove-Item -Recurse $env:TEMP\foo
Remove-Item -Recurse *
rm -r ..\foo
cd ..; rm -r build
Set-Location ..; rm -r build
Get-ChildItem C:\ | Remove-Item -Recurse
if (Test-Path C:\foo) { Remove-Item -Recurse C:\foo }
"""

ALLOW_POWERSHELL = r"""
Remove-Item -Recurse -Force build
Remove-Item -Recurse -Force .\build\out
Remove-Item -Recurse build, dist
Remove-Item -Recurse -Path "my dir"
Remove-Item -Force C:\tmp\a.txt
cd sub; rm -r build
"""

if __name__ == "__main__":
    project = os.getcwd()
    wrong = total = 0
    for cases, tool, want_block in [
        (BLOCK.strip().split("\n") + BLOCK_MULTILINE, "bash", True),
        (ALLOW.strip().split("\n") + ALLOW_MULTILINE, "bash", False),
        (BLOCK_POWERSHELL.strip().split("\n"), "powershell", True),
        (ALLOW_POWERSHELL.strip().split("\n"), "powershell", False),
    ]:
        for case in cases:
            case = case.replace("{root}", project.replace("\\", "/"))
            total += 1
            if bool(check_command(case, project, tool)) != want_block:
                wrong += 1
                print(f"WRONG ({tool}): should {'block' if want_block else 'allow'} {case!r}")
    print(f"{total - wrong}/{total} passed")
    raise SystemExit(wrong > 0)
