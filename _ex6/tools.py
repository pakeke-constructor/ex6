# Dependencies: tree-sitter, GitPython, Pillow, Pygments.
# Install: python -m pip install tree-sitter GitPython Pillow Pygments
# read_body/read_headers also need grammars for the languages you use, e.g.:
# Install: python -m pip install tree-sitter-python tree-sitter-javascript tree-sitter-typescript
# Other supported grammars (pip names): tree-sitter-go, tree-sitter-solidity,
# tree-sitter-rust, tree-sitter-c, tree-sitter-cpp, tree-sitter-java,
# tree-sitter-ruby, tree-sitter-c-sharp, tree-sitter-lua, tree-sitter-kotlin.
# External: Git; Git Bash on Windows or Bash elsewhere for shell tools.



'''

Basic tools for ex6.
includes:

- reading/writing/updating files
- reading function bodies
- reading class/func headers
- glob


'''

import ex6
import os
import re
import json
import difflib
import textwrap
import glob as _glob
import importlib
import tree_sitter
import time
import fnmatch
import threading
import signal
import subprocess
import shutil
import datetime
import platform
import sys
import git
import inspect
import functools
import io
import locale
import tempfile
import uuid
from PIL import Image, ImageOps, UnidentifiedImageError
from ex6 import Context, Message
from pathlib import Path
from typing import Optional



def _load_gitignore(path):
    patterns = []
    if os.path.isfile(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    patterns.append(line.rstrip("/"))
    return patterns

def _get_gitignore_patterns(ctx):
    path = os.path.abspath(ctx.resolve(".gitignore"))
    cache = ctx.app.plugin_data.setdefault("tools:gitignore", {})
    state = cache.setdefault(path, {"stamp": None, "patterns": []})
    try:
        stat = os.stat(path)
        stamp = (stat.st_mtime_ns, stat.st_size)
    except FileNotFoundError:
        stamp = None
    if stamp != state["stamp"]:
        state["patterns"] = _load_gitignore(path)
        state["stamp"] = stamp
    return state["patterns"]

def _get_file_lock(ctx, path):
    # setdefault is atomic, so parallel tool threads always share one lock per path
    locks = ctx.app.plugin_data.setdefault("tools:file_locks", {})
    key = os.path.normcase(os.path.normpath(os.path.abspath(path)))
    return locks.setdefault(key, threading.Lock())

def mark_file_read(ctx, path, read_line_numbers=None):
    p = ctx.resolve(path)
    with open(p, "rb") as f:
        data = f.read()
    ctx.data_volatile.setdefault("tools:read_snapshots", {})[p] = data
    if read_line_numbers is not None:
        lines = data.decode().splitlines()
        line_snaps = ctx.data_volatile.setdefault("tools:line_snapshots", {})
        line_snaps.setdefault(p, {}).update({n: lines[n-1] for n in read_line_numbers})

def get_line_snapshot(ctx, path):
    return ctx.data_volatile.get("tools:line_snapshots", {}).get(ctx.resolve(path), {})

def read_snapshot(ctx, path) -> bytes | None:
    """File contents as of ctx's last read/write, or None if unseen."""
    return ctx.data_volatile.get("tools:read_snapshots", {}).get(ctx.resolve(path))

def changed_files(ctx) -> list[tuple[str, bytes, bytes | None]]:
    """(path, contents at last read/write, current contents or None if deleted) for every seen file that changed since."""
    out = []
    for p, old in list(ctx.data_volatile.get("tools:read_snapshots", {}).items()):
        try:
            with open(p, "rb") as f:
                new = f.read()
        except FileNotFoundError:
            new = None
        if new != old:
            out.append((p, old, new))
    return out

def is_safe_file(p):
    """True for regular files whose read can't block. Kernel files (eg /proc/kmsg) look regular, but reading them can hang forever."""
    return os.path.isfile(p) and (_IS_WINDOWS or not os.path.realpath(p).startswith(("/proc/", "/sys/")))

def _read_text(p):
    """Read utf-8 text with line endings untouched. Returns (text with \\n endings, original newline)."""
    with open(p, "r", encoding="utf-8", newline="") as f:
        text = f.read()
    newline = "\r\n" if "\r\n" in text else "\n"
    return text.replace("\r\n", "\n"), newline

def _write_text(p, text, newline):
    text = text.replace("\r\n", "\n")
    if newline != "\n":
        text = text.replace("\n", newline)
    with open(p, "w", encoding="utf-8", newline="") as f:
        f.write(text)

def _is_gitignored(ctx, path):
    root = ctx.cwd or os.getcwd()
    rel = os.path.relpath(ctx.resolve(path), root).replace("\\", "/")
    parts = rel.split("/")
    if any(p in _SKIP_DIRS for p in parts):
        return True
    for pat in _get_gitignore_patterns(ctx):
        if fnmatch.fnmatch(rel, pat) or fnmatch.fnmatch(os.path.basename(rel), pat):
            return True
        if any(fnmatch.fnmatch(p, pat) for p in parts):
            return True
    return False

_SECRET_PATTERNS = [".env", ".env.*", "*.pem", "*.key", "id_rsa*", "id_ed25519*"]

def _check_secret(path):
    name = os.path.basename(path)
    if any(fnmatch.fnmatch(name, pat) for pat in _SECRET_PATTERNS):
        raise ValueError(f"Refused: '{path}' may contain secrets.")



LANG_MODULES = {
    '.py': 'tree_sitter_python', '.pyw': 'tree_sitter_python',
    '.js': 'tree_sitter_javascript', '.mjs': 'tree_sitter_javascript',
    '.ts': 'tree_sitter_typescript', '.tsx': 'tree_sitter_typescript',
    '.jsx': 'tree_sitter_javascript',
    '.go': 'tree_sitter_go',
    '.sol': 'tree_sitter_solidity',
    '.rs': 'tree_sitter_rust',
    '.c': 'tree_sitter_c', '.h': 'tree_sitter_c',
    '.cpp': 'tree_sitter_cpp', '.hpp': 'tree_sitter_cpp', '.cc': 'tree_sitter_cpp',
    '.java': 'tree_sitter_java',
    '.rb': 'tree_sitter_ruby',
    '.cs': 'tree_sitter_c_sharp',
    '.lua': 'tree_sitter_lua',
    '.kt': 'tree_sitter_kotlin', '.kts': 'tree_sitter_kotlin',
}

CONTAINER_TYPES = {
    'class_definition', 'class_declaration', 'abstract_class_declaration', 'class_specifier',
    'interface_declaration',
    'struct_specifier', 'struct_item',
    'enum_item', 'impl_item', 'trait_item',
    'type_declaration',
    'module',
    'object_declaration', 'companion_object',
}

DEFINITION_TYPES = {
    'tree_sitter_python': ['function_definition', 'class_definition'],
    'tree_sitter_javascript': ['function_declaration', 'class_declaration', 'method_definition'],
    'tree_sitter_typescript': [
        'function_declaration', 'function_signature', 'class_declaration',
        'abstract_class_declaration', 'method_definition', 'method_signature',
        'interface_declaration', 'type_alias_declaration', 'enum_declaration',
    ],
    'tree_sitter_go': ['function_declaration', 'method_declaration', 'type_declaration'],
    'tree_sitter_solidity': [
        'contract_declaration', 'interface_declaration', 'library_declaration',
        'function_definition', 'constructor_definition', 'fallback_receive_definition',
        'modifier_definition', 'event_definition', 'error_declaration',
        'struct_declaration', 'enum_declaration', 'user_defined_type_definition',
    ],
    'tree_sitter_rust': ['function_item', 'struct_item', 'enum_item', 'impl_item', 'trait_item'],
    'tree_sitter_c': ['function_definition', 'struct_specifier'],
    'tree_sitter_cpp': ['function_definition', 'class_specifier', 'struct_specifier'],
    'tree_sitter_java': ['method_declaration', 'class_declaration', 'interface_declaration'],
    'tree_sitter_ruby': ['method', 'class', 'module'],
    'tree_sitter_c_sharp': ['method_declaration', 'class_declaration', 'interface_declaration'],
    'tree_sitter_lua': ['function_declaration', 'variable_declaration', 'assignment_statement'],
    'tree_sitter_kotlin': ['function_declaration', 'class_declaration', 'object_declaration', 'companion_object'],
}


def _parse_file(file):
    ext = os.path.splitext(file)[1].lower()
    mod_name = LANG_MODULES.get(ext)
    if not mod_name:
        raise ValueError(f"Unsupported file type: {ext}")
    mod = importlib.import_module(mod_name)
    if mod_name == 'tree_sitter_typescript':
        language = mod.language_tsx() if ext == '.tsx' else mod.language_typescript()
    else:
        language = mod.language()
    lang = tree_sitter.Language(language)
    parser = tree_sitter.Parser(lang)
    with open(file, "rb") as f:
        source = f.read()
    return parser.parse(source), source, mod_name


def _get_name(node):
    """Get the name of a definition node."""
    n = node.child_by_field_name('name')
    if not n:
        n = node.child_by_field_name('left')
    return n.text.decode() if n else None


def _signature_generic(node, source):
    body = node.child_by_field_name('body')
    if body:
        return source[node.start_byte:body.start_byte].decode().rstrip().rstrip(':')
    return source[node.start_byte:node.end_byte].decode().split('\n')[0]


def _signature_python(node, source):
    sig = _signature_generic(node, source)
    body = node.child_by_field_name('body')
    if body and body.children:
        first = body.children[0]
        if first.type in ('expression_statement', 'comment'):
            child = first.children[0] if first.children else first
            if child.type in ('string', 'comment'):
                doc = child.text.decode().strip().strip('"\' \n')
                first_line = doc.split('\n')[0].strip()
                if first_line:
                    sig += f'  # {first_line}'
    return sig


def _signature_lua(node, source):
    sig = source[node.start_byte:node.end_byte].decode().split('\n')[0]
    if node.type != 'function_declaration' and node.end_point[0] > node.start_point[0]:
        sig = sig.rstrip() + ' ...'
    return sig


def _lua_split_type(s):
    """Split '<type> <desc>' with a bracket-balanced scan (types may contain spaces). None if unbalanced."""
    depth = 0
    quote = None
    i = 0
    while i < len(s):
        c = s[i]
        if quote:
            if c == quote:
                quote = None
        elif c in '"\'':
            quote = c
        elif c in '(<[{':
            depth += 1
        elif c in ')>]}':
            depth -= 1
        elif c == ' ' and depth == 0:
            prev = s[:i].rstrip()[-1:]
            nxt = s[i:].lstrip()[:1]
            if prev not in ':,|' and nxt != '|':
                break
        i += 1
    if depth != 0 or quote or i == 0:
        return None
    return s[:i], s[i:].strip()


def _lua_typed_sig(lines, sig):
    """Fold ---@ annotation lines into a Luau-style signature.
    Returns [(i, text)]: i indexes lines (len(lines) = the sig). Anything not understood stays verbatim."""
    out = []
    params = {}  # name -> (i, type)
    returns = []  # (i, type)
    desc = None
    cls = None  # [i, header, fields, desc]

    def flush_class():
        if cls:
            text = 'typedef ' + cls[1]
            if cls[2]:
                text += ' { ' + ', '.join(cls[2]) + ' }'
            if cls[3]:
                text += '  -- ' + cls[3]
            out.append((cls[0], text))

    for i, raw in enumerate(lines):
        line = raw.strip()
        m = re.match(r'---@(param|field|return|class)\s+(.*)', line)
        if not line:
            flush_class()
            cls = None
        elif m and m.group(1) == 'class':
            flush_class()
            h = re.match(r'((?:\(exact\)\s*)?[\w.]+(?:\s*:\s*[\w.]+(?:\s*,\s*[\w.]+)*)?)\s*(.*)', m.group(2))
            cls = [i, h.group(1), [], h.group(2) or desc]
            desc = None
        elif m and m.group(1) == 'field' and cls and re.match(r'([\w]+\??)\s+(.*)', m.group(2)):
            name, rest = re.match(r'([\w]+\??)\s+(.*)', m.group(2)).groups()
            split = _lua_split_type(rest)
            if split:
                cls[2].append(f'{name}: {split[0]}')
            else:
                out.append((i, raw))
        elif m and m.group(1) == 'param' and re.match(r'([\w]+\??|\.\.\.)\s+(.*)', m.group(2)):
            name, rest = re.match(r'([\w]+\??|\.\.\.)\s+(.*)', m.group(2)).groups()
            split = _lua_split_type(rest)
            if split and name.rstrip('?') not in params:
                typ = split[0] + '?' if name.endswith('?') and not split[0].endswith('?') else split[0]
                params[name.rstrip('?')] = (i, typ)
            else:
                out.append((i, raw))
        elif m and m.group(1) == 'return' and _lua_split_type(m.group(2)):
            returns.append((i, _lua_split_type(m.group(2))[0]))
        elif line.startswith('---') and line[3:4] not in ('@', '|'):
            if desc is None and line[3:].strip():
                desc = line[3:].strip()
        else:
            out.append((i, raw))
    flush_class()

    fm = re.search(r'\bfunction\b[^(]*\(([^)]*)\)', sig)
    if fm:
        names = [n.strip() for n in fm.group(1).split(',') if n.strip()]
        typed = [f'{n}: {params.pop(n)[1]}' if n in params else n for n in names]
        ret = ''
        if len(returns) == 1:
            ret = ': ' + returns[0][1]
        elif returns:
            ret = ': (' + ', '.join(t for _, t in returns) + ')'
        returns = []
        sig = sig[:fm.start(1)] + ', '.join(typed) + ')' + ret + sig[fm.end():]
    for i, _ in list(params.values()) + returns:
        out.append((i, lines[i]))
    if desc:
        sig += '  -- ' + desc
    out.append((len(lines), sig))
    return sorted(out)


def _signature_kotlin(node, source):
    for child in node.children:
        if child.type in ('function_body', 'class_body', 'enum_class_body'):
            return source[node.start_byte:child.start_byte].decode().rstrip()
    return source[node.start_byte:node.end_byte].decode().split('\n')[0]


def _signature_typescript(node, source, start_byte=None):
    start_byte = node.start_byte if start_byte is None else start_byte
    body = node.child_by_field_name('body')
    if body:
        return source[start_byte:body.start_byte].decode().rstrip()
    return source[start_byte:node.end_byte].decode().split('\n')[0].rstrip().rstrip(';')


_SIGNATURE_FNS = {
    'tree_sitter_python': _signature_python,
    'tree_sitter_lua': _signature_lua,
    'tree_sitter_kotlin': _signature_kotlin,
    'tree_sitter_typescript': _signature_typescript,
}


def _node_range_lua(node, source):
    """Return (start_byte, end_byte) including preceding ---@ annotations."""
    start_byte = node.start_byte
    sib = node.prev_sibling
    while sib and sib.type == 'comment' and sib.text.decode().startswith('---'):
        start_byte = sib.start_byte
        sib = sib.prev_sibling
    return start_byte, node.end_byte

def _node_range_default(node, source):
    return node.start_byte, node.end_byte

_NODE_RANGE_FNS = {
    'tree_sitter_lua': _node_range_lua,
}

def _node_range(node, source, mod_name):
    return _NODE_RANGE_FNS.get(mod_name, _node_range_default)(node, source)


def _signature(node, source, mod_name):
    return _SIGNATURE_FNS.get(mod_name, _signature_generic)(node, source)



def write_file(ctx: ex6.Context, file: str, content: str) -> str:
    """Write content to a file, creating it if needed."""
    p = ctx.resolve(file)
    with _get_file_lock(ctx, p):
        if os.path.exists(p):
            old, newline = _read_text(p)
        else:
            old, newline = "", "\n"
        diff = _make_diff(old, content)
        denial = _approve(ctx, "write_file", {"file": file, "content": content}, f"Write file: {file}", lines=diff, filename=file)
        if denial: raise ValueError(f"User denied your write-file request, with reason: {denial}")
        d = os.path.dirname(p)
        if d: os.makedirs(d, exist_ok=True)
        _write_text(p, content, newline)
        mark_file_read(ctx, file)
        return f"Wrote {len(content)} chars to {file}"




def _patch_match(lines, expected, start):
    for normalize in (lambda s: s, str.rstrip, str.strip):
        target = [normalize(line) for line in expected]
        for i in range(start, len(lines) - len(expected) + 1):
            if [normalize(line) for line in lines[i:i + len(expected)]] == target:
                return i
    raise ValueError("Patch context not found:\n" + "\n".join(expected))


def _apply_file_patch(content, patch):
    patch_lines = patch.replace("\r\n", "\n").strip("\n").split("\n")
    patch_lines = [line for line in patch_lines if not line.startswith("***")]
    newline_match = re.search(r"\r\n|\n|\r", content)
    newline = newline_match.group() if newline_match else "\n"
    trailing_newline = content.endswith(("\n", "\r"))
    normalized = content.replace("\r\n", "\n").replace("\r", "\n")
    lines = normalized.removesuffix("\n").split("\n") if content else []
    result = []
    cursor = 0
    index = 0
    changed = False
    while index < len(patch_lines):
        while index < len(patch_lines):
            marker = patch_lines[index]
            if marker == "@@":
                index += 1
            elif marker.startswith("@@ ") and marker[3:].strip():
                anchor = _patch_match(lines, [marker[3:]], cursor)
                result.extend(lines[cursor:anchor + 1])
                cursor = anchor + 1
                index += 1
            else:
                break
        operations = []
        expected = []
        while index < len(patch_lines):
            line = patch_lines[index]
            if line == "@@" or line.startswith("@@ "):
                break
            index += 1
            if line == "":
                line = " "
            if line[0] not in " +-":
                raise ValueError(f"Invalid patch line {index}: {line}")
            operations.append((line[0], line[1:]))
            if line[0] != "+":
                expected.append(line[1:])
            if line[0] != " ":
                changed = True
        if operations and all(prefix == " " for prefix, _ in operations):
            continue
        if not operations:
            raise ValueError("Empty patch hunk; add context, removals, or additions.")
        if expected:
            position = _patch_match(lines, expected, cursor)
        else:
            position = len(lines)
        result.extend(lines[cursor:position])
        cursor = position
        for prefix, text in operations:
            if prefix == " ":
                result.append(lines[cursor])
                cursor += 1
            elif prefix == "-":
                cursor += 1
            else:
                result.append(text)
    if not changed:
        raise ValueError("Patch must contain at least one addition or removal.")
    result.extend(lines[cursor:])
    updated = newline.join(result)
    if result and (trailing_newline or not content):
        updated += newline
    return updated


def patch_file(ctx: ex6.Context, file: str, patch: str) -> str:
    """Edit a previously read file with Codex-style patch blocks. Use write_file to create/rewrite files.

    Patch syntax:
    - Prefix lines with ' ' to keep, '-' to remove, '+' to add. Keep source indentation after the prefix.
    - Separate blocks with @@; the first @@ is optional. Blocks must follow file order.
    - @@ anchor searches forward past a matching source line. Consecutive anchors are allowed.
    - Lines starting with *** are ignored, like comments.
    - Addition-only blocks append. Include context to insert elsewhere or disambiguate repeats.
    - No file headers, line numbers, or literal ... placeholders.

    Matching tries exact, then ignores trailing whitespace, then leading/trailing whitespace.
    First match at each level wins; context and file newlines are preserved.

    Example patch:
    @@ def greet():
    -    return "old"
    +    return "new"
    """
    p = ctx.resolve(file)
    with _get_file_lock(ctx, p):
        with open(p, "r", encoding="utf-8", newline="") as f:
            old = f.read()
        updated = _apply_file_patch(old, patch)
        diff = _make_diff(old, updated)
        denial = _approve(ctx, "patch_file", {"file": file, "patch": patch}, f"Patch file: {file}", lines=diff, filename=file)
        if denial:
            raise ValueError(f"User denied your patch_file request, with reason: {denial}")
        with open(p, "w", encoding="utf-8", newline="") as f:
            f.write(updated)
        mark_file_read(ctx, file)
        get_line_snapshot(ctx, file).clear()
        return f"Patched {file}"


def _ws_normalize(s):
    return re.sub(r'[ \t]+', ' ', s).strip()


def _find_unique(content, search):
    """-> (original substring of content that search matches, note). Raises if zero or multiple matches.
    Tries exact match, then whitespace-insensitive, then fuzzy (80% threshold)."""
    # 1. exact match
    if search in content:
        if content.count(search) > 1:
            raise ValueError(f"{content.count(search)} matches; must be unique")
        return search, ""
    search_lines = search.splitlines()
    content_lines = content.splitlines()
    n = len(search_lines)

    # 2. whitespace-insensitive match
    search_ws = [_ws_normalize(l) for l in search_lines]
    ws_matches = []
    for i in range(len(content_lines) - n + 1):
        if [_ws_normalize(l) for l in content_lines[i:i + n]] == search_ws:
            ws_matches.append(i)
    if len(ws_matches) == 1:
        i = ws_matches[0]
        return "\n".join(content_lines[i:i + n]), f"whitespace-insensitive match at lines {i + 1}-{i + n}"
    if len(ws_matches) > 1:
        raise ValueError(f"{len(ws_matches)} whitespace-normalized matches; must be unique")

    # 3. fuzzy line-level match
    THRESHOLD = 0.8
    matches = []
    for i in range(len(content_lines) - n + 1):
        ratio = difflib.SequenceMatcher(None, search_lines, content_lines[i:i + n]).ratio()
        if ratio >= THRESHOLD:
            matches.append((ratio, i))
    if len(matches) == 1:
        ratio, i = matches[0]
        return "\n".join(content_lines[i:i + n]), f"fuzzy {ratio:.0%} match at lines {i + 1}-{i + n}"
    if len(matches) > 1:
        raise ValueError(f"{len(matches)} fuzzy matches; must be unique. Add more context to disambiguate.")
    best = max((difflib.SequenceMatcher(None, search_lines, content_lines[i:i+n]).ratio()
                for i in range(len(content_lines) - n + 1)), default=0)
    raise ValueError(f"not found (best match: {best:.0%})")


def edit_file(ctx: ex6.Context, file: str, search: str, replace: str) -> str:
    """Edit a file by searching and replacing a unique string.
    Tries exact match, then whitespace-insensitive, then fuzzy (80% threshold).
    search must match exactly one location. errors if zero or multiple matches.

    Usage:
    - Use this tool when you need surgical edits, ESPECIALLY edits to 1-2 lines.
    - ALWAYS Prefer write_file if the entire file needs to be rewritten, or if the file is small (less than 50 lines)
    """
    _check_secret(file)
    p = ctx.resolve(file)

    search = search.replace("\r\n", "\n")
    replace = replace.replace("\r\n", "\n")

    with _get_file_lock(ctx, p):
        content, newline = _read_text(p)
        try:
            original, note = _find_unique(content, search)
        except ValueError as err:
            raise ValueError(f"search string in {file}: {err}")
        denial = _approve(ctx, "edit_file", {"file": file, "search": search, "replace": replace}, f"Edit file: {file}", lines=_make_diff(original, replace), filename=file)
        if denial: raise ValueError(f"User denied your edit_file request, with reason: {denial}")
        _write_text(p, content.replace(original, replace, 1), newline)
        mark_file_read(ctx, file)
        return f"Updated {file}" + (f" ({note})" if note else "")



def edit_file_codemode(ctx: ex6.Context, file: str, search: str, replace: str) -> str:
    """Edit a file by searching and replacing a unique string.
    Tries exact match, then whitespace-insensitive, then fuzzy (80% threshold).
    search must match exactly one location. errors if zero or multiple matches.

    Usage:
    - Use this tool when you need surgical edits, ESPECIALLY edits to 1-2 lines.
    - ALWAYS Prefer edit_file_lines for edits larger than 3 lines. but only when you know the lines. If you need to delete a lot of code; edit_file_lines is better because it avoids you rewriting the entire code.
    - ALWAYS Prefer write_file if the entire file needs to be rewritten, or if the file is small (less than 50 lines)

    Argument Formatting:
    - For multiline editing, you MUST use raw triple-backtick strings, (using r'''). Otherwise, \\n sequences will wreck the strings, and you will find it hard to code.
    - Do NOT use random \\ characters to escape ' or " characters. Python allows you to use ' or " characters in r''' strings without escaping.
    - For multiline edits, you MUST format over multiple lines. DO NOT use a string like r'foo\\nbar\\nbaz'.

    Correct usage:
    edit_file("file.txt",
    r'''search''',
    r'''replace''')
    """
    return edit_file(ctx, file, search, replace)



def edit_file_lines(ctx: ex6.Context, file: str, start: int, end: int, content: str) -> str:
    """
    Replace lines start..end (inclusive, 1-indexed) with content.
    To delete lines, pass content="" (empty string).
    A trailing newline is added automatically after your edit.

    Prefer this over edit_file for deleting large code blocks, or inserting between definitions.
    ALWAYS Prefer edit_file_lines for edits larger than 3 lines. but only when you know the lines. If you need to delete a lot of code; edit_file_lines is better because it avoids you rewriting the entire code.

    If you have not read the lines or headers, your edits will automatically be rejected.
    Use this in conjunction with read_headers and/or read_body to replace/rewrite entire functions or classes.
    """
    p = ctx.resolve(file)

    with _get_file_lock(ctx, p):
        text, newline = _read_text(p)
        lines = io.StringIO(text, newline="\n").readlines()

        # snapshot check
        snapshot = get_line_snapshot(ctx, file)
        def assert_line(L):
            actual = lines[L - 1].rstrip('\n') if L <= len(lines) else ""
            if actual == "":
                return
            if L not in snapshot:
                raise ValueError(f"Line {L} not in any snapshot for {file}, re-read the file first.")
            expected = snapshot[L]
            if expected != actual:
                raise ValueError(f"Line {L} has shifted since last read, re-read the file.")

        if end == 0:
            if start < 1 or start > len(lines) + 1:
                raise ValueError(f"Invalid insert position {start} (file has {len(lines)} lines)")
            assert_line(start)
            new_lines = lines[:]
            new_lines.insert(start - 1, content + '\n')
        else:
            if start < 1 or end > len(lines) or start > end:
                raise ValueError(f"Invalid range {start}..{end} (file has {len(lines)} lines)")
            assert_line(start)
            assert_line(end)
            new_lines = lines[:]
            if content == "":
                new_lines[start - 1:end] = []
            else:
                new_lines[start - 1:end] = [content + '\n']

        old_text = "".join(lines)
        new_text = "".join(new_lines)
        diff = _make_diff(old_text, new_text)
        denial = _approve(ctx, "edit_file_lines", {"file": file, "start": start, "end": end, "content": content}, f"Edit file: {file} (lines {start}-{end})", lines=diff, filename=file)
        if denial: raise ValueError(f"The user denied your edit request, with reason: {denial}")
        _write_text(p, new_text, newline)
        mark_file_read(ctx, file)
        snapshot = get_line_snapshot(ctx, file)
        for line_no in list(snapshot):
            if line_no > start:
                del snapshot[line_no]
        return f"Edited {file}"

def glob(ctx: ex6.Context, pattern: str) -> str:
    """Find files matching a glob pattern (recursive). Returns newline-separated paths."""
    if os.path.isabs(pattern):
        # pathlib's `**` doesn't follow symlinks; glob.glob's does, and never finishes in cyclic trees like /proc
        anchor = Path(pattern).anchor
        return "\n".join(map(str, Path(anchor).glob(pattern[len(anchor):]))) or "No matches."
    root = ctx.cwd or os.getcwd()
    regex = re.compile(_glob.translate(pattern, recursive=True, include_hidden=True), re.IGNORECASE if os.name == "nt" else 0)
    matches = []
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        dirnames[:] = [d for d in dirnames if not _is_gitignored(ctx, d if rel_dir == "." else os.path.join(rel_dir, d))]
        for name in dirnames + filenames:
            p = name if rel_dir == "." else os.path.join(rel_dir, name)
            if regex.fullmatch(p) and not _is_gitignored(ctx, p):
                matches.append(p)
    return "\n".join(matches) if matches else "No matches."



_SKIP_DIRS = {'.git', '.ex6', 'node_modules', '__pycache__', '.venv', 'venv', '.tox', '.mypy_cache', '.pytest_cache', 'dist', 'build', '.egg-info'}

_BINARY_EXTENSIONS = {
    '.png', '.jpg', '.jpeg', '.gif', '.webp', '.bmp', '.ico', '.pdf',
    '.wav', '.mp3', '.flac', '.ogg', '.mp4', '.mov', '.avi', '.mkv', '.webm',
    '.zip', '.gz', '.bz2', '.xz', '.7z', '.rar', '.exe', '.dll', '.so', '.dylib',
    '.pyc', '.class', '.jar', '.woff', '.woff2', '.ttf', '.otf', '.sqlite', '.db',
}

_GENERATED_FILES = {
    'package-lock.json', 'yarn.lock', 'pnpm-lock.yaml', 'poetry.lock', 'uv.lock',
    'Cargo.lock', 'Pipfile.lock', 'composer.lock', 'Gemfile.lock',
}
_GENERATED_SUFFIXES = ('.min.js', '.min.css', '.map')
_SEARCH_PER_FILE = 5
_SEARCH_LINE_MAX = 200


def _is_generated(name, file_glob):
    """Lockfiles/minified files are skipped unless the glob names them."""
    if name in _GENERATED_FILES:
        return name not in file_glob
    for suffix in _GENERATED_SUFFIXES:
        if name.endswith(suffix):
            return suffix not in file_glob
    return False


def _format_search(groups):
    out = []
    last_dir = None
    for f, lines in groups.items():
        d, name = os.path.split(f)
        if d != last_dir:
            out.append((d or ".") + os.sep)
            last_dir = d
        out.append(f"{name}:")
        out.extend(f" {line}" for line in lines)
    return "\n".join(out)


def _clip_line(line, m):
    text = line.rstrip("\r\n")
    if len(text.strip()) <= _SEARCH_LINE_MAX:
        return text.strip()
    start = max(0, m.start() - 80)
    end = start + _SEARCH_LINE_MAX
    out = text[start:end].strip()
    if start > 0:
        out = "..." + out
    if end < len(text):
        out += "..."
    return out


def search(ctx: ex6.Context, pattern: str, file_glob: str = "**/*", max_results: int = 15, page: int = 1) -> str:
    """Search file contents for a regex pattern, filtered by glob.
    Output: `dir/` header, then `file:` header, then indented ` line: text` rows.
    Pagination: page is 1-indexed and returns at most max_results matches for that page.
    Shows max 5 matches per file unless file_glob is an exact path. Lockfiles/minified files are skipped unless file_glob names them.
    When you just want to check whether a pattern exists, (e.g. after a refactor) use max_results=1 to save context.
    - Make sure to use regex patterns correctly. WRONG: search("func("), malformed regex pattern. CORRECT: search("func\\(")
    - A common mistake is to search(pattern, "*.py"). This will only search files next to root, e.g. src/a.py will be missed. You should generally use search(pattern, "**/*.py") if you want to do a proper codebase search.
    - Prefer using `search` over `grep`, since grep isn't token optimized.
    """
    if page < 1:
        raise ValueError("page must be >= 1")
    if max_results < 1:
        raise ValueError("max_results must be >= 1")

    regex = re.compile(pattern)
    glob_flags = re.IGNORECASE if os.name == "nt" else 0
    glob_regex = re.compile(_glob.translate(file_glob, recursive=True, include_hidden=True), glob_flags)
    root = ctx.cwd or os.getcwd()
    start_idx = (page - 1) * max_results
    end_idx = start_idx + max_results
    seen = 0
    groups = {}  # file -> result lines, in walk order
    cap_per_file = any(c in file_glob for c in "*?[")

    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        dirnames[:] = [
            d for d in dirnames
            if not _is_gitignored(ctx, d if rel_dir == "." else os.path.join(rel_dir, d))
        ]

        for name in filenames:
            f = name if rel_dir == "." else os.path.join(rel_dir, name)
            if not glob_regex.fullmatch(f) or _is_gitignored(ctx, f):
                continue
            if os.path.splitext(name)[1].lower() in _BINARY_EXTENSIONS:
                continue
            if _is_generated(name, file_glob):
                continue
            fp = os.path.join(root, f)
            if not is_safe_file(fp):
                continue
            hits = []
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as fh:
                    if "\0" in fh.read(8192):
                        continue
                    fh.seek(0)
                    for i, line in enumerate(fh, 1):
                        m = regex.search(line)
                        if m:
                            hits.append((i, _clip_line(line, m)))
            except (OSError, UnicodeDecodeError):
                continue

            hidden = 0
            if cap_per_file and len(hits) > _SEARCH_PER_FILE:
                hidden = len(hits) - _SEARCH_PER_FILE
                hits = hits[:_SEARCH_PER_FILE]
            for n, (i, text) in enumerate(hits):
                if seen < start_idx:
                    seen += 1
                    continue
                if seen >= end_idx:
                    return _format_search(groups) + f"\n... more matches, use page={page + 1}"
                groups.setdefault(f, []).append(f"{i}: {text}")
                seen += 1
                if hidden and n == len(hits) - 1:
                    groups[f].append(f"... +{hidden} more in this file")

    return _format_search(groups) if groups else "No matches."



def _read_headers_lua(tree, source, line_numbers=False):
    def_types = DEFINITION_TYPES['tree_sitter_lua']
    out = []
    sig_line_nos = []

    for child in tree.root_node.children:
        if child.type not in def_types:
            continue
        sb, _ = _node_range_lua(child, source)
        if sb == child.start_byte and re.match(r'local [\w, ]+=\s*require\b', child.text.decode()):
            continue
        line_no = source[:sb].count(b'\n') + 1
        annotations = source[sb:child.start_byte].decode().split('\n')[:-1]
        for i, text in _lua_typed_sig(annotations, _signature_lua(child, source)):
            sig_line_nos.append(line_no + i)
            out.append(f"{line_no + i}: {text}" if line_numbers else text)

    text = "\n".join(out) if out else "No classes/functions found."
    return text, sig_line_nos



def _read_headers_go(tree, source, line_numbers=False):
    out = []
    line_nos = []

    def add(node, signature, indent=0):
        start_line = node.start_point[0] + 1
        lines = signature.splitlines()
        line_nos.extend(range(start_line, start_line + len(lines)))
        for i, line in enumerate(lines):
            text = "  " * indent + line
            out.append(f"{start_line + i}: {text}" if line_numbers else text)

    def add_type(spec):
        type_node = spec.child_by_field_name('type')
        if type_node and type_node.type in ('struct_type', 'interface_type'):
            body_start = source.find(b'{', type_node.start_byte, type_node.end_byte)
            signature = "type " + source[spec.start_byte:body_start].decode().rstrip()
        else:
            signature = "type " + spec.text.decode().rstrip()
        add(spec, signature)

        if type_node and type_node.type == 'interface_type':
            for child in type_node.children:
                if child.type == 'method_elem':
                    add(child, child.text.decode(), 1)

    for child in tree.root_node.children:
        if child.type not in ('function_declaration', 'method_declaration', 'type_declaration'):
            continue
        if out:
            out.append("")
        if child.type == 'type_declaration':
            for spec in child.named_children:
                if spec.type in ('type_spec', 'type_alias'):
                    add_type(spec)
        else:
            add(child, _signature_generic(child, source))

    text = "\n".join(out) if out else "No classes/functions found."
    return text, line_nos


def _add_line_numbers(text: str, start: int = 1) -> str:
    lines = text.split('\n')
    w = len(str(start + len(lines) - 1))
    return "\n".join(f"{i:>{w}}: {line}" for i, line in enumerate(lines, start))


def _read_headers_gd(source, line_numbers=False):
    out = []
    line_nos = []
    for line_no, line in enumerate(source.decode().splitlines(), 1):
        if line.startswith((' ', '\t')):
            continue
        out.append(f"{line_no}: {line}" if line_numbers else line)
        line_nos.append(line_no)
    return "\n".join(out) if out else "No classes/functions found.", line_nos


def _read_headers_solidity(tree, source, line_numbers=False):
    container_types = {'contract_declaration', 'interface_declaration', 'library_declaration'}
    definition_types = DEFINITION_TYPES['tree_sitter_solidity']
    out = []
    line_nos = []

    def collect(node, indent=0):
        for child in node.children:
            if child.type not in definition_types:
                collect(child, indent)
                continue
            if indent == 0 and out:
                out.append("")
            body = child.child_by_field_name('body')
            if not body:
                for candidate in child.children:
                    if candidate.type in ('contract_body', 'function_body', 'struct_body', 'enum_body'):
                        body = candidate
                        break
            end_byte = body.start_byte if body else child.end_byte
            signature = source[child.start_byte:end_byte].decode().rstrip().rstrip(';')
            start_line = child.start_point[0] + 1
            for i, line in enumerate(signature.splitlines()):
                line_no = start_line + i
                line_nos.append(line_no)
                text = "  " * indent + line
                out.append(f"{line_no}: {text}" if line_numbers else text)
            if child.type in container_types:
                collect(child, indent + 1)

    collect(tree.root_node)
    text = "\n".join(out) if out else "No classes/functions found."
    return text, line_nos


_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"}
_IMAGE_FORMATS = {"PNG", "JPEG", "WEBP", "GIF", "BMP"}
MAX_IMAGE_SOURCE_BYTES = 50 * 1024 * 1024
MAX_IMAGE_PIXELS = 50_000_000
MAX_IMAGE_OUTPUT_BYTES = 50 * 1024 * 1024
MIN_IMAGE_DIMENSION = 512  # smaller images get integer nearest-neighbor upscaling


def _looks_like_image(path, data):
    ext = os.path.splitext(path)[1].lower()
    signatures = (
        data.startswith(b"\x89PNG\r\n\x1a\n"),
        data.startswith(b"\xff\xd8\xff"),
        data.startswith((b"GIF87a", b"GIF89a")),
        data.startswith(b"BM"),
        len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP",
    )
    return ext in _IMAGE_EXTENSIONS or any(signatures)


def _check_sensitive_image_path(path):
    normalized = os.path.abspath(path).replace("\\", "/").lower()
    name = os.path.basename(normalized)
    sensitive_names = {
        ".env", "id_rsa", "id_dsa", "id_ecdsa", "id_ed25519",
        "credentials", "credentials.json", "secrets.json", "token.json",
    }
    if name in sensitive_names or name.startswith(".env."):
        raise ValueError(f"Refused sensitive path: '{path}'.")
    if any(word in name for word in ("secret", "credential", "private_key", "token")):
        raise ValueError(f"Refused sensitive path: '{path}'.")
    if "/.ssh/" in normalized:
        raise ValueError(f"Refused sensitive path: '{path}'.")


def _format_bytes(size):
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.0f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def fit_image(image, use_png, limit):
    """Encode image under limit bytes: PNG -> JPEG (if no alpha), then shrink 20% per step.
    Returns (image, data, mime_type, suffix)."""
    has_alpha = image.mode in ("RGBA", "LA") or "transparency" in image.info
    image = image.convert("RGBA" if has_alpha else "RGB")
    use_png = use_png or has_alpha
    while True:
        output = io.BytesIO()
        if use_png:
            image.save(output, format="PNG", optimize=True)
            mime_type, suffix = "image/png", ".png"
        else:
            image.save(output, format="JPEG", quality=90, optimize=True)
            mime_type, suffix = "image/jpeg", ".jpg"
        data = output.getvalue()
        if len(data) <= limit:
            return image, data, mime_type, suffix
        if use_png and not has_alpha:
            use_png = False
        else:
            image = image.resize((int(image.width * 0.8), int(image.height * 0.8)), Image.Resampling.LANCZOS)


def read_image(ctx: ex6.Context, path: str, max_dimension: int = 3072,
               detail: str = "auto") -> ex6.ToolResult:
    """
    Read a local screenshot/image (PNG, JPEG, WebP, GIF, or BMP).
    
    NOTE: If the image is smaller than 512 pixels on it's longest side, read_image will upscale the image uniformly by an integer factor until at least one of it's sides 512 pixels.
    (This helps you read pixelart images and small glyphs)
    """
    if not 256 <= max_dimension <= 8192:
        raise ValueError("max_dimension must be between 256 and 8192.")
    if detail not in ("auto", "low", "high"):
        raise ValueError("detail must be auto, low, or high.")

    p = ctx.resolve(path)
    _check_sensitive_image_path(p)
    if not is_safe_file(p):
        raise ex6.AfterOtherTools(f"'{path}' is not a regular file.")
    source_size = os.path.getsize(p)
    if source_size > MAX_IMAGE_SOURCE_BYTES:
        raise ValueError(f"Image exceeds {MAX_IMAGE_SOURCE_BYTES // (1024 * 1024)} MB source limit.")

    try:
        with Image.open(p) as source:
            source_format = source.format
            if source_format not in _IMAGE_FORMATS:
                raise ValueError(f"Unsupported image format: {source_format or 'unknown'}.")
            source_width, source_height = source.size
            if source_width * source_height > MAX_IMAGE_PIXELS:
                raise ValueError(f"Image exceeds {MAX_IMAGE_PIXELS:,} decoded-pixel limit.")
            source.seek(0)
            image = ImageOps.exif_transpose(source).copy()
    except (UnidentifiedImageError, OSError) as e:
        raise ValueError(f"Corrupt or unsupported image '{path}'.") from e

    longest = max(image.size)
    resized = longest > max_dimension
    if resized:
        image.thumbnail((max_dimension, max_dimension), Image.Resampling.LANCZOS)
    elif longest < MIN_IMAGE_DIMENSION:
        scale = min((MIN_IMAGE_DIMENSION + longest - 1) // longest, max_dimension // longest)
        if scale > 1:
            image = image.resize((image.width * scale, image.height * scale), Image.Resampling.NEAREST)
            resized = True

    has_alpha = image.mode in ("RGBA", "LA") or "transparency" in image.info
    use_png = has_alpha or resized or source_format in ("PNG", "GIF", "WEBP", "BMP")
    limit = ctx.get_max_image_bytes() or MAX_IMAGE_OUTPUT_BYTES
    image, data, mime_type, suffix = fit_image(image, use_png, limit)
    managed_path = ex6.store_attachment(data, suffix)
    transmitted_width, transmitted_height = image.size
    dimensions = f"{source_width}x{source_height}"
    sizes = _format_bytes(source_size)
    if (source_width, source_height) != (transmitted_width, transmitted_height):
        dimensions += f" → {transmitted_width}x{transmitted_height}"
        sizes += f" → {_format_bytes(len(data))}"
    elif source_size != len(data):
        sizes += f" → {_format_bytes(len(data))}"
    text = f"Loaded image {path}\n{dimensions} · {mime_type} · {sizes}"
    attachment = ex6.ImageAttachment(managed_path, mime_type, transmitted_width,
                                     transmitted_height, detail)
    return ex6.ToolResult(text, (attachment,))


_AUDIO_MIME_TYPES = {".wav": "audio/wav", ".mp3": "audio/mp3", ".flac": "audio/flac",
                     ".ogg": "audio/ogg", ".aac": "audio/aac", ".aiff": "audio/aiff"}
MAX_AUDIO_BYTES = 20 * 1024 * 1024


def read_audio(ctx: ex6.Context, path: str) -> ex6.ToolResult:
    """Read a local audio file (WAV, MP3, FLAC, OGG, AAC, AIFF)."""
    if not ctx.supports_audio():
        raise ValueError(f"Audio input is not supported for this context ({ctx.model}).")
    p = ctx.resolve(path)
    _check_sensitive_image_path(p)
    if not os.path.isfile(p):
        raise ValueError(f"'{path}' is not a file.")
    ext = os.path.splitext(p)[1].lower()
    mime_type = _AUDIO_MIME_TYPES.get(ext)
    if mime_type is None:
        raise ValueError(f"Unsupported audio format: {ext or 'unknown'}.")
    size = os.path.getsize(p)
    if size > MAX_AUDIO_BYTES:
        raise ValueError(f"Audio exceeds {MAX_AUDIO_BYTES // (1024 * 1024)} MB limit.")
    with open(p, "rb") as f:
        data = f.read()
    attachment = ex6.AudioAttachment(ex6.store_attachment(data, ext), mime_type)
    return ex6.ToolResult(f"Loaded audio {path}\n{mime_type} · {_format_bytes(size)}", (attachment,))


def read_file(ctx: ex6.Context, path: str, lines: Optional[tuple[int,int]] = None, line_numbers: Optional[bool] = False, since_last_read: Optional[bool] = False) -> str:
    """
    Read and return text contents of a file.
    - Prefer line_numbers=False to avoid bloat.
    - Use line_numbers=True if you are doing deep work with this file.
    - It's okay to use this tool liberally if the files are small (e.g less than 100 lines)
    - lines=(start,end) to read a subset (1-indexed, inclusive). (Forces line_numbers=True)
    - since_last_read=True returns a diff since you last read/wrote the file, instead of the whole file.
    """
    _check_secret(path)
    p = ctx.resolve(path)
    if not is_safe_file(p):
        raise ex6.AfterOtherTools(f"'{path}' is not a regular file.")
    with _get_file_lock(ctx, p):
        with open(p, "rb") as f:
            data = f.read()
        if _looks_like_image(p, data[:16]):
            raise ValueError(f"'{path}' is an image. Use read_image instead.")
        try:
            content = data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as e:
            raise ValueError(f"'{path}' is a binary file and cannot be read as text.") from e
        if "\x00" in content:
            raise ValueError(f"'{path}' is a binary file and cannot be read as text.")
        all_lines = content.splitlines(keepends=True)
        old = read_snapshot(ctx, path)
        if since_last_read and old is not None:
            if old == data:
                return f"{path} is unchanged since your last read."
            diff = "\n".join(_make_diff(old.decode("utf-8", errors="replace"), content))
            max_output = ctx.max_tool_output if ctx.max_tool_output is not None else ctx.app.max_tool_output
            if len(diff) > max_output:
                raise ValueError("Diff is too big! Read the file normally.")
            mark_file_read(ctx, path)
            get_line_snapshot(ctx, path).clear() # line numbers may have shifted
            return diff
        if lines:
            start, end = lines
            end = min(end, len(all_lines)) # end-line can't go beyond file
            selected = all_lines[start-1:end]
            mark_file_read(ctx, path, list(range(start, end + 1)))
            return _add_line_numbers("".join(selected), start=start)
        max_output = ctx.max_tool_output if ctx.max_tool_output is not None else ctx.app.max_tool_output
        if len(content) > max_output:
            raise ValueError("File is too big!")
        mark_file_read(ctx, path, list(range(1, len(all_lines) + 1)))
    normalized = content.replace("\r\n", "\n").strip()
    for m in ctx.get_messages():
        if m.role == "system" and normalized and m.get_msg(ctx).strip() == normalized:
            return f"{path} is already in your system prompt, unchanged. Read it there."
    if line_numbers:
        return _add_line_numbers(content)
    return content


def read_headers(ctx: ex6.Context, file: str, line_numbers: bool = True) -> str:
    """
    Read class/function signatures from a file (no bodies).
    Prefer line_numbers=True if you need to reference specific lines, or edit the file after.

    You should prefer using this tool first before reading an entire file.
    read_headers is more context-efficient, so unless you are very sure you need the entire file, use this.
    """
    _check_secret(file)
    p = ctx.resolve(file)
    if os.path.splitext(p)[1].lower() == '.gd':
        with open(p, 'rb') as f:
            source = f.read()
        result, line_nos = _read_headers_gd(source, line_numbers)
        mark_file_read(ctx, file, line_nos)
        return result
    tree, source, mod_name = _parse_file(p)
    if mod_name == 'tree_sitter_lua':
        result, sig_line_nos = _read_headers_lua(tree, source, line_numbers)
        mark_file_read(ctx, file, sig_line_nos)
        return result
    if mod_name == 'tree_sitter_go':
        result, sig_line_nos = _read_headers_go(tree, source, line_numbers)
        mark_file_read(ctx, file, sig_line_nos)
        return result
    if mod_name == 'tree_sitter_solidity':
        result, sig_line_nos = _read_headers_solidity(tree, source, line_numbers)
        mark_file_read(ctx, file, sig_line_nos)
        return result
    def_types = DEFINITION_TYPES.get(mod_name, [])
    out = []
    sig_line_nos = []

    def collect(node, indent=0, start_byte=None):
        prefix = "  " * indent
        for child in node.children:
            is_definition = child.type in def_types
            if mod_name == 'tree_sitter_typescript' and child.type == 'variable_declarator':
                value = child.child_by_field_name('value')
                is_definition = value and value.type in ('arrow_function', 'function_expression')
            if is_definition:
                if indent == 0 and out:
                    out.append("")  # gap between top-level defs
                sig_start = start_byte if start_byte is not None else child.start_byte
                line_no = source[:sig_start].count(b'\n') + 1
                sig_line_nos.append(line_no)
                if mod_name == 'tree_sitter_typescript' and child.type == 'variable_declarator':
                    value = child.child_by_field_name('value')
                    sig = source[sig_start:child.start_byte].decode() + child.text.decode().split('=', 1)[0].rstrip() + ' = ' + _signature_typescript(value, source)
                elif mod_name == 'tree_sitter_typescript':
                    sig = _signature_typescript(child, source, sig_start).strip()
                else:
                    sig = _signature(child, source, mod_name).strip()
                if line_numbers:
                    out.append(f"{line_no}: {prefix}{sig}")
                else:
                    out.append(prefix + sig)
                if child.type in CONTAINER_TYPES:
                    collect(child, indent + 1)
                elif mod_name == 'tree_sitter_typescript' and child.type == 'variable_declarator':
                    continue
            elif (
                mod_name == 'tree_sitter_typescript'
                and child.type in ('export_statement', 'ambient_declaration')
            ):
                collect(child, indent, child.start_byte)
            else:
                collect(child, indent)

    collect(tree.root_node)
    mark_file_read(ctx, file, sig_line_nos)
    return "\n".join(out) if out else "No classes/functions found."


def _read_body_godot(ctx, file, name, line_numbers):
    p = ctx.resolve(file)
    with open(p, 'rb') as f:
        source = f.read()
    all_lines = source.decode().splitlines()
    pattern = re.compile(rf"^[ \t]*(?:static\s+)?func\s+{re.escape(name)}\s*\(")

    for start_idx, line in enumerate(all_lines):
        if not pattern.match(line):
            continue
        indent = len(line) - len(line.lstrip(' \t'))
        end_idx = start_idx + 1
        while end_idx < len(all_lines):
            body_line = all_lines[end_idx]
            if body_line.strip() and len(body_line) - len(body_line.lstrip(' \t')) <= indent:
                break
            end_idx += 1
        start_line = start_idx + 1
        text = "\n".join(all_lines[start_idx:end_idx])
        if line_numbers:
            s = max(start_line - 1, 1)
            e = min(end_idx + 1, len(all_lines))
            mark_file_read(ctx, file, list(range(s, e + 1)))
            return _add_line_numbers("\n".join(all_lines[s-1:e]), s)
        mark_file_read(ctx, file, list(range(start_line, end_idx + 1)))
        return text

    raise ValueError(f"'{name}' not found in {file}")


def read_body(ctx: ex6.Context, file: str, name: str, line_numbers: bool = True) -> str:
    """
    Read a function or class body by name from a file.
    - Prefer line_numbers=True if you want to edit the function, or refererence line-numbers to the user.
    - Use this tool when you only need bits of information, like details about a particular function
    """
    _check_secret(file)
    p = ctx.resolve(file)
    if os.path.splitext(p)[1].lower() == '.gd':
        return _read_body_godot(ctx, file, name, line_numbers)

    tree, source, mod_name = _parse_file(p)
    def_types = set(DEFINITION_TYPES.get(mod_name, []))

    def name_parts(value):
        return re.findall(r'\w+', value or '')

    def find(node, target):
        target_parts = name_parts(target)
        for child in node.children:
            child_name = _get_name(child) if child.type in def_types else None
            child_parts = name_parts(child_name)
            if child_name == target or child_parts == target_parts:
                return child
            if len(target_parts) == 1 and child_parts[-1:] == target_parts:
                return child
            result = find(child, target)
            if result:
                return result
        return None

    # exact or punctuation-insensitive match on full name
    hit = find(tree.root_node, name)

    # nested lookup (handles Class.method, Class:method, Class::method, etc.)
    parts = name_parts(name)
    if not hit and len(parts) > 1:
        node = tree.root_node
        for part in parts:
            node = find(node, part)
            if not node:
                break
        hit = node

    # permissive fallback: try leaf name directly
    if not hit and len(parts) > 1:
        hit = find(tree.root_node, parts[-1])

    if not hit:
        raise ValueError(f"'{name}' not found in {file}")

    sb, eb = _node_range(hit, source, mod_name)
    start_line = source[:sb].count(b'\n') + 1
    end_line = source[:eb].count(b'\n') + 1
    text = source[sb:eb].decode()
    if line_numbers:
        all_lines = source.decode().splitlines()
        s = max(start_line - 1, 1)
        e = min(end_line + 1, len(all_lines))
        mark_file_read(ctx, file, list(range(s, e + 1)))
        chunk = "\n".join(all_lines[s-1:e])
        return _add_line_numbers(chunk, s)
    mark_file_read(ctx, file, list(range(start_line, end_line + 1)))
    return text





HANDOFF_GUIDELINES = """
# HANDOFF TOOL GUIDELINES:
You are seeing this message because you called `handoff("", ready=False)`.
This tool output will give you guidance for how to structure a good handoff document.

Handoff documents can vary a lot on a case-by-case basis.
You should try to think to yourself:
- "How do I preserve the original motivation, and prevent drift?"
- "What does the future agent actually need to know?"

Use extremely clear and plain english, and pick your words wisely.
If the problem is open-ended or slightly vague, don't commit to a design: explain the issue and encourage the agent to step back.

For a more complex case, a handoff doc could look something like this:
<handoff_structure>
## <task name>
What task are we working on, what's the motivation for solving the task?
Include the bigger picture, and include the exact user's words if possible.

Relevant files:
(Bulletpoints of up to 5 relevant files/systems)

Notes:
(What's been done / notes, brief bulletpoints. Keep this very concise please.)

Suggested approach:
[IMPORTANT: For this part, don't be overconfident. The new agent might discover a better/simpler solution, so you should encourage exploring new ideas / taking a step back.]
</handoff_structure>

And here's an example handoff for the above structure, with fictional jargon/files:
<example_handoff_1>
## Task: Fixing netcode buffer passing when lag is high
There are occasional issues with syncBuffers that have different views of the globalPacketPool.
Sometimes, interactions don't get accepted correctly, or there are confusing lagbacks.
This is because systems and core both keep copies of the same data, and lag on some clients causes divergence.
Your job is to fix this.

## Relevant stuff:
- src/file1.py
- tests/file1.py, lines 200-400
- headers of src/db.py
- NetPass system for syncing

## Notes:
- fooSys and barSys is migrated and tested.
- human says that voxelSys is not worth the complexity.

## Suggested approach:
Consider adapting the other systems to use SSOTs instead of keeping their own buffers.
Alternatively, could add handlers on preTick that attempt to compensate for the lag directly? (Only if SSOT is too hard)
</example_handoff_1>

Not all handoffs need to be complex and verbose.
Here's a more direct example:
<example_handoff_2>
The human requested a simpler solution to the buffering part.
My current work is in git work-tree, your job is to design and finish the remaining stuff.

the human's original prompt was: "See teh skuService? adapt it to use dynamic bufs. currnently only supports static tags."

notes:
- external.pollDynamic() is broken and unusable, (not our fault.) See `lib_foobar_leak` bead.
- example.py has useful functions that we can generalize/adapt to this task
</example_handoff_2>

And some handoffs can be very small, if it's focused:
<example_handoff_3>
I just finished a big task (bead `my_bead`, see git work tree.)
tests a.6 and a.7 are now failing.
your task: diagnose the failing tests, and fix the tests or the code.
No hacky fixes, refactor smartly if needed.
</example_handoff_3>

Either way, remember that the agent will have the exact same system-prompts as you, and remember to be focused and clear.
Less is often better; don't cause drift.
"""


def handoff(ctx: ex6.Context, txt: str, ready: bool=False) -> str:
    """
    This tool allows you to clear your context, and pass on information to a future version of yourself.
    You should use this tool when context gets too large, or use it when you are starting a new unrelated task.

    You must call this tool when the context window is too large, and you are ready to hand off your work.
    Likewise, if you are panicing, and need more time to complete your task, you should also use this tool.

    Calling this tool with `ready=False` will give you information / guidance as to how to use it.

    Intended usage:
    ```
    # (context window too large)

    tool-call: handoff("", ready=False)
    tool-result: (Handoff tool guidelines: \\n ... \\n ...)
    cot: *great, now that I know the guidelines, lets me make a smart, focused handoff document:* ...
    tool-call: handoff("... (handoff text here)", ready=True)
    # (new agent recieves handoff message)
    ```
    """
    if not ready:
        return HANDOFF_GUIDELINES

    def apply():
        ctx.clear()
        ctx.invoke(txt)
    ctx.schedule(apply)
    return "Handoff requested; (your context will be cleared as soon as this turn ends.)"



class _HumanPanel:
    def __init__(self, ctx, title, lines, options=(), approval=False, filename=None):
        self.ctx, self.title, self.lines = ctx, title, lines
        self.editor = ctx.app.call("make_input", ctx.app)
        self.options, self.selected = options, 0
        self.approval, self.filename = approval, filename
        self.editor_label = "custom answer" if options else "answer"
        if approval: self.editor_label = "denial reason"
        self.scroll, self.page = 0, 1
        self.selection_changed = False
        self.selected_row = 0

    def action(self, name, reply):
        if name == "activate":
            text = self.editor.get_text()
            if text: reply.complete(text)
            elif self.approval: reply.complete(True)
            elif self.options: reply.complete(self.options[self.selected])
            else: reply.focus(self.editor_label)
        elif name == "edit":
            reply.focus(self.editor_label)
        elif name in ("up", "down"):
            self.select(-1 if name == "up" else 1)
        elif name in ("page_up", "page_down"):
            self.scroll = max(0, self.scroll + (-self.page if name == "page_up" else self.page))

    def input(self, inpt, r, reply):
        if not inpt.is_paste and inpt.consume("KEY_ENTER"):  # pasted newlines go to the editor
            self.editor.flush()
            self.action("activate", reply)
        elif inpt.consume("KEY_PGUP"):
            self.action("page_up", reply)
        elif inpt.consume("KEY_PGDOWN"):
            self.action("page_down", reply)
        else:
            input_r, _, _ = self.layout(r, True)
            self.editor.handle(inpt, max(1, input_r[2]))

    def layout(self, r, focused):
        x, y, w, h = r
        pad = 0 if self.ctx._zoom else 1
        main_r = ex6.Region(0, 0, x + w, y + h)
        input_r, box_r = ex6._input_layout(self.editor, main_r, main_r.split_left(x)[1], pad, focused)
        content_r = ex6.Region(x + pad, y, w - pad, input_r[1] - 1 - y)
        return input_r, box_r, content_r

    def draw(self, buf, r, focused):
        th = self.ctx.app.theme
        input_r, box_r, content_r = self.layout(r, focused)
        self.page = max(1, content_r[3] // 2)
        x, y, w, h = r
        bx, bw = (0, buf.w) if box_r else (x, w)
        div_y = input_r[1] - 1
        buf.fill(ex6.Region(bx, div_y, bw, y + h - div_y), ' ')
        ex6._draw_input_frame(self.ctx, buf, box_r, ex6.Region(x, div_y, w, 1))
        self.draw_content(buf, content_r)
        self.editor.render(buf, input_r, txt_color=th.warning, cursor=focused)
        buf.puts(input_r[0], div_y, f" {self.editor_label} ", txt_color=th.accent_alt)
        hint = self.hint() + (" · Esc keep draft" if focused else "")
        buf.puts(bx, y + h - 1, hint[:bw], txt_color=th.accent_alt)

    def hint(self):
        if self.approval:
            return "Enter deny · i edit reason" if self.editor.get_text() else "Enter approve · i deny"
        if self.editor.get_text(): return "Enter submit · i edit answer"
        return "↑/↓ select · Enter answer · i custom answer" if self.options else "Enter / i answer"

    def select(self, delta):
        if not self.options:
            self.scroll = max(0, self.scroll + delta)
            return
        self.selected = (self.selected + delta) % len(self.options)
        self.selection_changed = True

    def top(self, r, focused):
        """Row where the panel starts; core draws the transcript above it."""
        _, _, content_r = self.layout(r, focused)
        return self.box(content_r)[0][1]

    def box(self, r):
        """Box fit to content, anchored above the input; plus its rows."""
        if r[2] < 12 or r[3] < 5: return r, None
        box = r.shrink(0, 0, 1, 0)
        inner = box.shrink(3, 1)  # border + padding
        rows = self.rows(inner[2], self.ctx.app.theme)
        return box.shrink(0, max(0, inner[3] - 2 - len(rows)), 0, 0), rows

    def draw_content(self, buf, r):
        th = self.ctx.app.theme
        box, rows = self.box(r)
        buf.fill(ex6.Region(r[0], box[1], r[2], r[1] + r[3] - box[1]), ' ')
        if rows is None: return
        inner = box.shrink(3, 1)
        body = inner.shrink(0, 2, 0, 0)  # below title + blank line
        self.scroll_to_selection(len(rows), body[3])
        shown = rows[self.scroll:self.scroll + body[3]]

        buf.rect_line(box, txt_color=th.warning if self.approval else th.accent)
        buf.puts(inner[0], inner[1], self.title[:inner[2]], txt_color=th.accent_alt, style='bold')
        if self.filename:
            _render_diff(self.ctx, buf, [row for row, _, _ in shown], *body, self.filename)
        else:
            for i, (row, color, style) in enumerate(shown):
                buf.puts(body[0], body[1] + i, row, txt_color=color, style=style)
        if len(rows) > body[3]:
            status = f" PgUp/PgDn · {self.scroll + 1}-{self.scroll + len(shown)}/{len(rows)} "
            buf.puts(inner[0], box[1] + box[3] - 1, status[:inner[2]], txt_color=th.muted)

    def rows(self, w, th):
        """Wrapped (text, color, style) rows for the body; tracks the selected option's row."""
        rows = []
        body_color = th.text if self.filename else th.warning
        for line in self.lines:
            for row in textwrap.wrap(line, w, replace_whitespace=False, drop_whitespace=False) or [""]:
                rows.append((row, body_color, None))
        if self.options: rows.append(("", th.text, None))
        for i, option in enumerate(self.options):
            sel = i == self.selected
            if sel: self.selected_row = len(rows)
            for row in textwrap.wrap(("› " if sel else "  ") + option, w, subsequent_indent="  ") or [""]:
                rows.append((row, th.success if sel else th.text, 'bold' if sel else None))
        return rows

    def scroll_to_selection(self, total, visible):
        if self.selection_changed:
            self.scroll = min(self.scroll, self.selected_row)
            self.scroll = max(self.scroll, self.selected_row - visible + 1)
            self.selection_changed = False
        self.scroll = max(0, min(self.scroll, total - visible))


def ask_user(ctx: ex6.Context, question: str) -> str:
    """Ask user a question and wait for their response. Blocks until answered."""
    return ctx.ask_human(_HumanPanel(ctx, "AGENT QUESTION", question.splitlines())) or ""


def ask_user_question(ctx: ex6.Context, question: str, opt: Optional[list[str]] = None) -> str:
    """Ask user a question with optional selectable answers. Returns Q: <question>\nA: <answer>."""
    if ctx.app.long_horizon:
        raise RuntimeError("No human available (long-horizon run). Make your best judgement and state your assumption.")
    request = _HumanPanel(ctx, "AGENT QUESTION", question.splitlines(), options=[str(o) for o in (opt or [])])
    answer = ctx.ask_human(request) or ""
    return f"Q: {question}\nA: {answer}"


class EscalationError(Exception):
    def __init__(self, reason, severity=1):
        self.reason = reason
        self.severity = severity
        super().__init__(reason)


def escalate(ctx: ex6.Context, reason: str, severity: int = 1) -> str:
    """Escalates an issue to the human operator, or to the parent agent.
    Use when: no simple solution exists, the task seems malformed, or you are unable to complete it.
    - Example: prompt asks to improve 
    severity: 1=informational, 2=blocking, 3=critical."""
    if ctx.parent:
        raise EscalationError(reason, severity)
    label = {1: "INFO", 2: "BLOCKING", 3: "CRITICAL"}.get(severity, f"SEV-{severity}")
    return ctx.ask_human(_HumanPanel(ctx, f"[{label}] ESCALATION", reason.splitlines())) or ""


def _make_diff(old: str, new: str) -> list:
    old_lines = old.splitlines()
    new_lines = new.splitlines()
    lines = list(difflib.unified_diff(old_lines, new_lines, lineterm=''))
    # strip the --- +++ header (first 2 lines)
    lines = lines[2:] if len(lines) > 2 else lines
    return [l.replace('\n', ' ').replace('\r', '') for l in lines]


def _render_diff(ctx, buf, diff_lines, x, y, w, h, filename=None):
    """Render diff lines into a region, with optional syntax highlighting."""
    from _ex6.z_highlight_codeblock import render_highlighted_line
    try:
        from pygments.lexers import get_lexer_for_filename
        lexer = get_lexer_for_filename(filename) if filename else None
    except:
        lexer = False

    th = ctx.app.theme
    max_lines = h
    truncated = len(diff_lines) > max_lines
    visible = diff_lines[:max_lines - 1] if truncated else diff_lines
    for i, line in enumerate(visible):
        if line.startswith('@@'):
            buf.puts(x, y + i, line[:w], txt_color=th.accent_alt); continue
        bg = th.diff_add_bg if line.startswith('+') else th.diff_del_bg if line.startswith('-') else None
        if lexer:
            render_highlighted_line(buf, x, y + i, w, line, lexer, bg_color=bg, theme=th)
        else:
            buf.puts(x, y + i, line[:w], txt_color=th.text, bg_color=bg); continue
    if truncated:
        remainder = len(diff_lines) - len(visible)
        buf.puts(x, y + len(visible), f"... {remainder} more lines", txt_color=th.muted)
    return len(visible) + (1 if truncated else 0)


def _get_agents_md(ctx):
    root = ctx.cwd or os.getcwd()
    for p in [ "AGENTS.md", "CLAUDE.md", ".claude/CLAUDE.md",]:
        fp = os.path.join(root, p)
        if os.path.isfile(fp):
            with open(fp, "r", encoding="utf-8") as f:
                return f.read()
    return "(no AGENTS.md or CLAUDE.md found)"

AGENTS_MD = ex6.Message(role="system", content=_get_agents_md, overview="AGENTS.md")
CLAUDE_MD = AGENTS_MD



def _env_content(ctx):
    cwd = ctx.cwd or os.getcwd()
    plat = platform.system()
    now = datetime.datetime.now().strftime("%Y-%m-%d")
    try:
        branch = subprocess.check_output(["git", "branch", "--show-current"], text=True, stderr=subprocess.DEVNULL, cwd=cwd).strip()
    except Exception:
        branch = "unknown"
    return f"<environment>\n- cwd: {cwd}\n- platform: {plat}\n- date: {now}\n- git branch: {branch}\n</environment>"

ENV_PROMPT = ex6.Message(role="system", content=_env_content, overview="env")



_IS_WINDOWS = sys.platform == "win32"

def make_safe_cwd(folders: dict[str, str]):
    if len(folders) < 2:
        raise ValueError("make_safe_cwd requires at least 2 folders")
    reverse = {os.path.normpath(v): k for k, v in folders.items()}

    def safe_cwd(ctx: ex6.Context, tag: str) -> str:
        if tag not in folders:
            raise ValueError(f"ERROR: unknown cwd tag '{tag}'. Valid tags: {', '.join(folders.keys())}")
        old_cwd = ctx.cwd or os.getcwd()
        old_key = reverse.get(os.path.normpath(old_cwd), old_cwd)
        new_path = os.path.normpath(folders[tag])
        ctx.cwd = new_path
        return f"{old_key} -> {tag} ({new_path})"

    folder_list = "\n".join(f"  {k} => {v}" for k, v in folders.items())
    safe_cwd.__doc__ = f"""\
Switch working directory to a named folder.

Available folders:
{folder_list}

Usage: safe_cwd("tag_name")"""
    safe_cwd.__name__ = "safe_cwd"

    return safe_cwd


def _command_lines(command: str) -> list[str]:
    return command.replace('\r\n', '\n').replace('\r', '\n').split('\n')


def _approve(ctx, tool, args, title, lines=(), filename=None) -> str | None:
    """Returns None if approved, else denial reason."""
    request = _HumanPanel(ctx, title, lines, approval=True, filename=filename)
    verdict = ex6.request_approval(ctx, tool, args, request)
    return None if verdict is True else verdict


def _approve_command(ctx: ex6.Context, tool: str, args: dict) -> str | None:
    return _approve(ctx, tool, args, f"{tool.upper()} APPROVAL", lines=_command_lines(args["command"]))


# matches ANSI color/cursor codes (CSI) and terminal title/hyperlink codes (OSC)
_ANSI_RE = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)')
CONDENSE_THRESHOLD = 5000 # <--- when output is over X characters, this is when condensing kicks in.

# lines kept from start/end of long output (head: first compiler errors, tail: test summaries, final errors)
CONDENSE_HEAD = 20
CONDENSE_TAIL = 40

CONDENSE_LINE_CHARS = CONDENSE_THRESHOLD  # single lines longer than this get clipped (blobs: minified js, base64)

CONDENSE_FOOTER = "[condensed {before} -> {after} chars; full output: {path}]\n"
# footer is prepended to condensed output, so agent knows it was condensed


def _condense_output(out: str) -> str:
    """
    Strip ANSI/progress-bar noise, 
    collapse repeated lines, 
    clip long lines,
    keep head+tail of long output.
    """
    if len(out) < CONDENSE_THRESHOLD:
        # no point in condensing it
        return out

    lossy = False
    rows = []  # [line, count]
    # strip ANSI color/escape codes, normalize newlines
    for line in _ANSI_RE.sub('', out.replace('\r\n', '\n')).split('\n'):
        # progress bars redraw with '\r': keep only the final state of the line
        line = line.rsplit('\r', 1)[-1].rstrip()
        # clip very long lines (minified js, base64, etc)
        if len(line) > CONDENSE_LINE_CHARS:
            short_line = line[:CONDENSE_LINE_CHARS] + f" ...(+{len(line) - CONDENSE_LINE_CHARS} chars)"
            if len(line) > len(short_line):
                line = short_line
                lossy = True
        # count consecutive identical lines
        if rows and rows[-1][0] == line:
            rows[-1][1] += 1
        else:
            rows.append([line, 1])
    # emit repeated lines once, with (xN) suffix. (repeated blank lines collapse silently)
    lines = []
    for line, n in rows:
        if n > 1 and line:
            line += f"  (x{n})"
            lossy = True
        lines.append(line)
    # too many lines: keep head + tail (tail is larger; errors/summaries are usually at the end)
    if len(lines) > CONDENSE_HEAD + CONDENSE_TAIL:
        omitted = len(lines) - CONDENSE_HEAD - CONDENSE_TAIL
        lines = lines[:CONDENSE_HEAD] + [f"... ({omitted} lines omitted) ..."] + lines[-CONDENSE_TAIL:]
        lossy = True
    text = '\n'.join(lines).strip()
    if not lossy:
        return text
    # add footer; if footer makes it bigger than original, condensing wasn't worth it
    if len(text) + 200 > len(out):
        return out
    folder = ex6.get_folder("shell_output")
    for old in folder.iterdir():  # keep a day of full outputs
        if time.time() - old.stat().st_mtime > 86400:
            old.unlink(missing_ok=True)
    fd, path = tempfile.mkstemp(suffix=".txt", dir=folder)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        f.write(out)
    return CONDENSE_FOOTER.format(before=len(out), after=len(text), path=path.replace("\\", "/")) + text


MAX_TIMEOUT = 300  # seconds; also unattended: longer waits were only sleep-polls


def _timed_out(timeout, out):
    out = out.strip()
    if not out:
        return f"ERROR: command timed out after {timeout}s (no output)"
    return f"ERROR: command timed out after {timeout}s. Partial output:\n" + _condense_output(out)


def bash(ctx: ex6.Context, command: str, timeout: int = 30) -> str | ex6.Operation:
    """Run a Bash command (Git Bash on Windows), returning stdout + stderr.
    Use for: running tests, checking git status, installing packages, etc.
    Each call is a fresh shell, already in the project cwd; don't `cd` there.
    timeout: max seconds to wait (default 30; capped at 300). Run longer jobs in the background and check back.
    Long output is condensed; the full output is saved to a file named in the footer.
    Note: `grep -r`/`find`/`du` crawl ignored dirs (node_modules, .godot) and can take minutes; prefer `git grep` or the search tool.

    Don't use bash for editing files, unless renaming variables programmatically. Prefer edit_file or write_file instead.

    IMPORTANT: Before running destructive commands (e.g. `rm -rf`, `git reset --hard`, `git clean -fd`), verify their targets and scope.
    Never delete files or discard uncommitted work unless the user explicitly authorized it.
    """
    if _IS_WINDOWS:
        git_exe = shutil.which("git")
        exe = os.path.join(os.path.dirname(os.path.dirname(git_exe)), "bin", "bash.exe") if git_exe else None
        if not exe or not os.path.isfile(exe):
            return "ERROR: Git Bash not found beside git.exe; install Git for Windows and put its cmd directory on PATH"
    else:
        exe = shutil.which("bash")
        if not exe:
            return "ERROR: bash not found"
    timeout = min(timeout, MAX_TIMEOUT)
    denial = _approve_command(ctx, "bash", {"command": command, "timeout": timeout})
    if denial: raise ValueError(f"User denied your bash request, with reason: {denial}")
    if not _IS_WINDOWS:
        return _shell(ctx, [exe, "-c", command], timeout, "utf-8")
    # `bash -c command` on Windows goes through list2cmdline + MSYS argv re-parsing, which collapses `\\` to `\`.
    # A script file has no quoting layer, so the command reaches bash byte-for-byte.
    with tempfile.NamedTemporaryFile("w", suffix=".sh", delete=False, encoding="utf-8", newline="") as f:
        f.write(command)
    return _shell(ctx, [exe, f.name.replace("\\", "/")], timeout, "utf-8", script=f.name)


def powershell(ctx: ex6.Context, command: str, timeout: int = 30) -> str | ex6.Operation:
    """Run a PowerShell command and return its output (stdout + stderr combined). Windows only.
    Use for: running tests, checking git status, installing packages, etc.
    Each call is a fresh shell, already in the project cwd; don't `cd` there.
    timeout: max seconds to wait (default 30; capped at 300). Run longer jobs in the background and check back.
    Long output is condensed; the full output is saved to a file named in the footer."""
    if not _IS_WINDOWS:
        raise RuntimeError("powershell is Windows-only")
    exe = shutil.which("pwsh") or shutil.which("powershell")
    if not exe:
        return "ERROR: powershell not found"
    timeout = min(timeout, MAX_TIMEOUT)
    denial = _approve_command(ctx, "powershell", {"command": command, "timeout": timeout})
    if denial: raise ValueError(f"User denied your powershell request, with reason: {denial}")
    return _shell(ctx, [exe, "-NoProfile", "-NonInteractive", "-Command", command],
                          timeout, locale.getpreferredencoding(False))


def _shell(ctx, args, timeout, encoding, script=None):
    stdout, stderr = tempfile.TemporaryFile(), tempfile.TemporaryFile()
    try:
        proc = subprocess.Popen(args,
                                stdin=subprocess.DEVNULL, stdout=stdout, stderr=stderr,
                                cwd=ctx.cwd, start_new_session=not _IS_WINDOWS,
                                creationflags=subprocess.CREATE_NO_WINDOW if _IS_WINDOWS else 0)
    except Exception:
        stdout.close()
        stderr.close()
        if script: os.unlink(script)
        raise
    deadline = time.monotonic() + timeout
    timed_out, killer = False, None

    def cancel():
        nonlocal killer
        if killer is not None or proc.poll() is not None: return
        if not _IS_WINDOWS:
            os.killpg(proc.pid, signal.SIGKILL)
            killer = proc
        else:
            killer = subprocess.Popen(['taskkill', '/PID', str(proc.pid), '/T', '/F'],
                                      stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                      creationflags=subprocess.CREATE_NO_WINDOW)

    def poll(wait=5):
        nonlocal timed_out
        started = time.monotonic()
        if killer is None and started >= deadline and proc.poll() is None:
            timed_out = True
            cancel()
        remaining = max(0, wait)
        if killer is None:
            remaining = min(remaining, max(0, deadline - started))
        try:
            proc.wait(timeout=remaining)
            if killer is not None:
                killer.wait(timeout=max(0, wait - (time.monotonic() - started)))
        except subprocess.TimeoutExpired:
            return None
        try:
            stdout.seek(0)
            stderr.seek(0)
            out = (stdout.read() + stderr.read()).decode(encoding, errors="replace")
        finally:
            stdout.close()
            stderr.close()
            if script: os.unlink(script)
        if timed_out:
            return _timed_out(timeout, out.replace('\r\n', '\n'))
        out = _condense_output(out)
        if proc.returncode != 0:
            out = f"[exit code {proc.returncode}]\n" + out
        return out.replace('\r\n', '\n').strip() or "(no output)"

    return ex6.Operation(cancel=cancel, poll=poll)


COMMANDLINE_TOOL = bash



GIT_WORKING_TREE_MAX_CHARS = 60_000  # ~15k tokens


def git_working_tree(ctx: ex6.Context) -> str:
    """Show working tree changes: status + unstaged/staged diffs."""
    try:
        repo = git.Repo((ctx and ctx.cwd) or os.getcwd(), search_parent_directories=True)
    except Exception:
        return "ERROR: not in git repository"

    status = repo.git.status("--short", "--branch")

    # -M: pure renames show as headers only. -D: deleted files show no content.
    unstaged_diff = repo.git.diff("-M", "-D", "--no-ext-diff", "--", ".").strip() or "(no unstaged diff)"
    staged_diff = repo.git.diff("--cached", "-M", "-D", "--no-ext-diff", "--", ".").strip() or "(no staged diff)"

    out = (
        "=== git status --short --branch ===\n"
        + status
        + "\n\n=== git diff (unstaged) ===\n"
        + unstaged_diff
        + "\n\n=== git diff --cached (staged) ===\n"
        + staged_diff
    )
    if len(out) > GIT_WORKING_TREE_MAX_CHARS:
        out = (out[:GIT_WORKING_TREE_MAX_CHARS]
               + f"\n\n[truncated {len(out)} -> {GIT_WORKING_TREE_MAX_CHARS} chars; use `git diff -- <path>` for the rest]")
    return out


def _count_peers(ctx):
    contexts = ctx.app.tui.contexts if ctx.app.tui else [ctx]
    cwd = os.path.normcase(os.path.abspath(ctx.resolve(".")))
    return sum(
        c.is_running() and os.path.normcase(os.path.abspath(c.resolve("."))) == cwd
        for c in contexts
    )

SUBAGENT_PROMPT_FORK = """\
You have been forked as a subagent by the parent agent.
Ignore your old task; your new task is this:
<task>
{task}
</task>
(There may be other agents running in the same workspace as you.)
"""

SUBAGENT_PROMPT = """\
You are a subagent, who has been given the following task:
<task>
{task}
</task>
(There's {peer_count} other agent(s) running in the same directory as you.)
"""

def subagent(ctx: ex6.Context, msg: str, fork: bool = True) -> ex6.Operation:
    """
    Runs an agent (identical to you in every way) and returns its final response.
    Subagents cannot spawn subagents, but they can run tools, and do everything the same as you.
    Use it to delegate tasks in a context-efficient way.

    fork=True keeps conversation history and cached prompts for related work. 
    - I.e. the subagent is a direct copy of you, knows everything that you know.
    - Use fork=True when the task you are giving requires knowing stuff that you know.

    fork=False keeps system prompts (incl. AGENTS.md; don't tell it to read that) but starts fresh for an unrelated task.
    - Use fork=False when the task is completely unrelated to your task.
    - Also use fork=False if the task will be quite long/tedious (ie a big websearch, or a broad exploration question)

    Keep delegation short: task, ownership boundaries, and any NEW constraints. Aim for 1-3 sentences.
    With fork=True, your agent is identically smart as you, so you shouldn't feel the need to instruct it.
    Delegate the outcome, not every implementation step.
    <example>
    BAD: "Implement checkpointing from .beads/deploy.md. Runtime must be isolated; begin_run must require ... ... (400 tokens wasted) ..."
    GOOD: "Implement the checkpoint/publication/run-boundary section of .beads/deploy.md."
    </example>
    """
    if "tools:subagent_depth" in ctx.data:
        raise RuntimeError("Subagents cannot create subagents")

    sub = ctx.fork(f"{ctx.name}.{uuid.uuid4().hex[:3]}")
    if not fork:
        sub.tools = list(ctx.get_tools().values())
        sub.clear()
    sub.data["tools:subagent_depth"] = 1
    sub.ephemeral = True
    prompt = SUBAGENT_PROMPT_FORK if fork else SUBAGENT_PROMPT
    other_agents = _count_peers(ctx) - 1 # other agents dont include parent agent
    sub.invoke(prompt.format(task=msg, peer_count=other_agents))
    if ctx.app.tui:
        ctx.app.tui.add_context(sub)

    def cancel():
        sub.stop_early = True

    def poll(wait):
        if not sub.is_settled():
            time.sleep(wait)
        if not sub.is_settled():
            return None
        if sub.llm_result and sub.llm_result.error:
            raise RuntimeError(f"subagent failed: {sub.llm_result.error}")
        if sub.stop_early:
            return "Subagent stopped."
        messages = sub.get_messages()
        return ex6.tool_result_text(messages[-1].content) if messages else ""

    return ex6.Operation(cancel=cancel, poll=poll)


EXPLORE_MODEL = "google/gemini-3-flash-preview"

EXPLORE_SYSTEM_PROMPT = Message(role="system", overview="explore-system", content="""\
You are a fast, read-only exploration agent. Your output is given to another agent - plain text only, no markdown headers, no tables, no emojis.

<goal>
Understand the code, then return a tight, information-dense summary. No fluff. Match length to information content.
</goal>

<strategy>
- Start broad, go deep. Use multiple search angles — different naming conventions, related files, alternate locations.
- Maximize parallel tool calls. Read multiple files and search multiple patterns in a single run_tools block.
- Start tools like `search` / `glob` to find out where to go, then `read_file` for going deep.
- IMPORTANT: YOU MUST KEEP ROUND-TRIPS TO A MINIMUM, SINCE YOU ARE ON A TIME LIMIT. DO A MAXIMUM OF 5 ROUND-TRIPS, AND ALWAYS CALL TOOLS IN BATCHES.
</strategy>

<output>
- Bullet points over paragraphs. Code references (file:function_name) over prose.
- Concrete facts, relevant paths, function names, relationships.
- Favour conciseness at all costs. Conciseness is much more important than grammatical correctness.
- Be EXTREMELY CONCISE. Do NOT use "the", "a", "it looks like", or anything else that bloats the output.
- Be fast. Try to write 1 line if possible, more than 1 line only if needed.
</output>
""",
tools = [read_file, glob, search, read_headers, read_body]
)


def explore_agent(ctx: ex6.Context, prompt: str, files: list = None) -> str:
    """Spawn a read-only subagent to explore the codebase. Returns its findings.
    files: optional file paths to pre-read and include in the prompt.
    
    DO ask questions that are specific and general.
    Do NOT ask questions that delegate your entire task.
    
    <example>
    User: How does the data pipeline work when the microservices are in debug mode?

    ASSISTANT: vexplore("How does the data pipeline work when the microservices are in debug mode?") 
    (BAD: delegating entire task; subagent will be overwhelmed:)

    ASSISTANT: explore("Where does the data pipeline start?")
    - explore("What is microservice debug mode and what does it do?")
    - read_headers("data_service.py")
    (GOOD: being more specific, splitting it up, using hybrid )
    </example>
    """
    if files:
        parts = []
        for f in files:
            fp = ctx.resolve(f)
            with open(fp, "r", encoding="utf-8") as fh:
                parts.append(f'<file path="{f}">\n{fh.read()}\n</file>')
        prompt = "\n".join(parts) + "\n\n" + prompt

    sub_name = f"explore_{int(time.time() * 1000)}"
    sub = Context(ctx.app, sub_name, model=EXPLORE_MODEL, reasoning="low", cwd=ctx.cwd, messages=[EXPLORE_SYSTEM_PROMPT], ephemeral=True)
    add_tool_repetition_guard(sub, [read_file, read_headers, read_body, search, glob])
    sub.parent = ctx.name
    tui = ctx.app.tui
    sub.invoke(prompt)
    if tui:
        tui.add_context(sub)
    while sub.llm_is_running:
        time.sleep(0.05)
    if sub.llm_result and sub.llm_result.error:
        raise RuntimeError(f"explore_agent failed: {sub.llm_result.error}")
    messages = sub.get_messages()
    return messages[-1].content if messages else ""


def _normalize_guard_value(v):
    if isinstance(v, dict):
        return {str(k): _normalize_guard_value(vv) for k, vv in sorted(v.items(), key=lambda kv: str(kv[0]))}
    if isinstance(v, (list, tuple)):
        return [_normalize_guard_value(x) for x in v]
    if isinstance(v, str):
        return v.replace("\\", "/")
    return v


def _guard_fingerprint(tool_name: str, kwargs: dict) -> str:
    payload = {
        "tool": tool_name,
        "args": _normalize_guard_value(kwargs),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False)


def _count_matching_tool_outputs(ctx: ex6.Context, fp: str, output: str) -> int:
    tc_map = {}
    count = 0
    for m in ctx.get_messages():
        if m.role == "assistant" and m.tool_calls:
            for tc in m.tool_calls:
                tc_fp = _guard_fingerprint(tc.get("name", ""), tc.get("args", {}))
                tc_map[tc.get("id")] = tc_fp
            continue
        if m.role != "tool":
            continue
        if tc_map.get(m.tool_call_id) != fp:
            continue
        if ex6.tool_result_text(m.content) == output:
            count += 1
    return count


def guard_repeat_calls(fn):
    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    if not params:
        return fn

    @functools.wraps(fn)
    def wrapped(*args, **kwargs):
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        ctx = bound.arguments.get(params[0].name)
        if not isinstance(ctx, ex6.Context):
            return fn(*args, **kwargs)

        call_kwargs = {k: v for k, v in bound.arguments.items() if k != params[0].name}
        fp = _guard_fingerprint(fn.__name__, call_kwargs)

        out = fn(*args, **kwargs)
        if isinstance(out, ex6.Operation):
            return out
        out_str = ex6.tool_result_text(out)
        if _count_matching_tool_outputs(ctx, fp, out_str) >= 2:
            return f"ERROR: blocked repeated tool call ({fn.__name__}) with same args+output. Use previous tool output already in context."
        return out

    wrapped.__signature__ = sig
    wrapped.__name__ = fn.__name__
    wrapped.__qualname__ = fn.__qualname__
    wrapped.__annotations__ = dict(getattr(fn, "__annotations__", {}))
    wrapped._ex6_repeat_guard_wrapped = True
    return wrapped


def add_tool_repetition_guard(ctx: ex6.Context, guard: Optional[list] = None):
    """Wrap selected tools in this context to block repeated identical calls (3rd+)."""
    names = None if guard is None else {fn.__name__ for fn in guard}
    for m in ctx.get_messages():
        if not getattr(m, "tools", None):
            continue
        new_tools = []
        for fn in m.tools:
            should_wrap = not isinstance(fn, ex6.NativeTool) and (names is None or fn.__name__ in names)
            if should_wrap and not getattr(fn, "_ex6_repeat_guard_wrapped", False):
                fn = guard_repeat_calls(fn)
            new_tools.append(fn)
        m.tools = new_tools
    return ctx



def _nlines(s):
    return len(str(s or "").splitlines())


@ex6.handler
def render_tool_call(ctx, call, result):
    """Compact rows for file tools: `edit_file a.py +3 -2`, `read_file a.py 1-40`."""
    name, args = call["name"], call["args"]
    if not isinstance(args, dict):
        return None
    if name in ("edit_file", "edit_file_codemode"):
        add, rem = _nlines(args.get("replace")), _nlines(args.get("search"))
    elif name == "edit_file_lines":
        add, rem = _nlines(args.get("content")), (args.get("end") or 0) - (args.get("start") or 0) + 1
    elif name == "patch_file":
        lines = str(args.get("patch") or "").splitlines()
        add, rem = sum(l.startswith("+") for l in lines), sum(l.startswith("-") for l in lines)
    elif name == "write_file":
        add, rem = _nlines(args.get("content")), 0
    elif name == "read_file":
        add = rem = None
    else:
        return None
    spans = [(name + " ", "accent"), (str(args.get("file") or args.get("path") or ""), "muted")]
    if add is None:
        rng = args.get("lines")
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            spans.append((f" {rng[0]}-{rng[1]}", "muted"))
        elif result is not None:
            spans.append((f" {_nlines(ex6.tool_result_text(result))} lines", "muted"))
    else:
        spans.append((f" +{add}", "success"))
        if rem:
            spans.append((f" -{rem}", "error"))
    text = ex6.tool_result_text(result)
    if text.startswith("ERROR:"):
        spans.append((" " + text.split("\n")[0], "error"))
    return spans
