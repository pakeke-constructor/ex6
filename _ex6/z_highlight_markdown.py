import ex6
import re
import zlib
import itertools
from urllib.parse import quote

# URL chars: no whitespace, no control chars, no parens (one balanced level allowed in md links).
_U = r'[^\s()<>\x00-\x1f\x7f]'
MD_LINK = re.compile(r'\[([^\]\n]+)\]\((https?://(?:' + _U + r'|\(' + _U + r'*\))+)\)')
OTHER_LINK = re.compile(r'\[[^\]]+\]\([^)]+\)')  # non-http md links: colored, kept raw (http ones become OSC 8)
BARE_URL = re.compile(r'https?://[^\s<>"`\[\]\x00-\x1f\x7f]+')
CODE_SPAN = re.compile(r'`[^`]+`')
URL_SAFE = ''.join(chr(i) for i in range(33, 127))
HEADING = re.compile(r'#{1,6}\s')
BULLET = re.compile(r'\s*(?:[-*]|\d+\.)\s')


def delim(d):
    """Emphasis delimited by d: must hug non-space text and not sit inside a word."""
    q, c = re.escape(d), re.escape(d[0])
    return re.compile(rf'(?<![\w{c}]){q}(?=[^\s{c}])(.+?)(?<=[^\s{c}]){q}(?![\w{c}])')


# (pattern, marker len, flags): b bold, i italic, s strikethrough. Longest delimiters first.
EMPHASIS = [(delim('***'), 3, 'bi'), (delim('___'), 3, 'bi'), (delim('**'), 2, 'b'), (delim('__'), 2, 'b'),
            (delim('*'), 1, 'i'), (delim('_'), 1, 'i'), (delim('~~'), 2, 's')]


def trim_bare_url(url):
    while url:
        if url[-1] in '.,;:!?"\'*_~':
            url = url[:-1]
        elif url[-1] == ')' and url.count('(') < url.count(')'):
            url = url[:-1]
        else:
            break
    return url


def find_links(line):
    """{start: (end, label, url)}: non-overlapping, outside code spans, url is printable ASCII."""
    taken = [m.span() for m in CODE_SPAN.finditer(line)]
    links = {}

    def add(s, e, label, url):
        if all(e <= a or s >= b for a, b in taken):
            taken.append((s, e))
            links[s] = (e, label, quote(url, safe=URL_SAFE))

    for m in MD_LINK.finditer(line):
        add(m.start(), m.end(), m[1], m[2])
    for m in BARE_URL.finditer(line):
        url = trim_bare_url(m[0])
        if url.split('://', 1)[1]:
            add(m.start(), m.start() + len(url), url, url)
    return links


def link_cell(ch, url):
    lid = zlib.crc32(url.encode())
    return f"\x1b]8;id={lid};{url}\x1b\\{ch}\x1b]8;;\x1b\\"


def inline_cells(text, th, color=None, style=None):
    """text -> [(cell, color, style)], one screen column per cell. Markers/backticks hidden, http links as OSC 8."""
    n = len(text)
    flags = {f: [False] * n for f in 'bisc'}
    hidden = set()
    code = []
    for m in CODE_SPAN.finditer(text):
        s, e = m.span()
        code.append((s, e))
        hidden.update((s, e - 1))
        flags['c'][s:e] = [True] * (e - s)
    for pat, k, fl in EMPHASIS:
        for m in pat.finditer(text):
            s, e = m.span()
            if s in hidden or any(s < b and e > a for a, b in code):
                continue
            hidden.update(range(s, s + k))
            hidden.update(range(e - k, e))
            for f in fl:
                flags[f][s:e] = [True] * (e - s)
    other = [m.span() for m in OTHER_LINK.finditer(text)]
    links = find_links(text)

    out, i = [], 0
    while i < n:
        if i in links:
            end, label, url = links[i]
            out.extend((link_cell(ch, url), th.md_link, 'underline') for ch in label)
            i = end
            continue
        if i in hidden:
            i += 1
            continue
        ch, c, st = text[i], color or th.text, style
        b, it = flags['b'][i], flags['i'][i]
        if flags['c'][i]: c = th.md_code
        elif any(s <= i < e for s, e in other): c = th.md_link
        elif b: c = th.md_bold
        elif it: c = th.md_italic
        if b or it:
            parts = (st or '').split('_')
            st = '_'.join(p for p in ('bold', 'italic', 'underline')
                          if p in parts or (p == 'bold' and b) or (p == 'italic' and it))
        if flags['s'][i]:
            ch = f"\x1b[9m{ch}\x1b[29m"
        out.append((ch, c, st))
        i += 1
    return out


def make_md_renderer(line: str, th):
    """RenderFn for a line, or None if it has no markup."""
    if HEADING.match(line):
        cells = inline_cells(line, th, th.warning, 'bold')
    else:
        m = BULLET.match(line)
        k = m.end() if m else 0
        cells = [(ch, th.md_bullet, None) for ch in line[:k]] + inline_cells(line[k:], th)
    if all(c == th.text and st is None for _, c, st in cells) and len(cells) == len(line):
        return None

    # runs of cells sharing (color, style), written in one call each
    runs = [([c[0] for c in grp], color, style)
            for (color, style), grp in itertools.groupby(cells, key=lambda c: (c[1], c[2]))]

    def render(buf: ex6.ScreenBuffer, x: int, y: int, w: int) -> int:
        wr = buf.writer(x, y, w)
        for run, color, style in runs:
            wr.puts(run, txt_color=color, style=style)
        return wr.lines
    return render


_renderers = {}  # line -> (theme, renderer or None): a streaming message re-runs output_renderers every chunk


@ex6.output_renderer
def markdown_highlight(output: list[ex6.OutputLine], msg: ex6.Message, ctx: ex6.Context) -> None:
    th = ctx.app.theme
    for i, line in enumerate(output):
        if not isinstance(line, str):
            continue
        hit = _renderers.get(line)
        if not hit or hit[0] is not th:
            if len(_renderers) > 5000: _renderers.clear()
            hit = _renderers[line] = (th, make_md_renderer(line, th))
        if hit[1]:
            output[i] = hit[1]
