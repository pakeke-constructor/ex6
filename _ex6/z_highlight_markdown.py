import ex6
import re
import zlib
import itertools
import string
from dataclasses import dataclass, field
from urllib.parse import quote

# URL chars: no whitespace, no control chars, no parens (one balanced level allowed in md links).
_U = r'[^\s()<>\x00-\x1f\x7f]'
MD_LINK = re.compile(r'\[([^\]\n]+)\]\((https?://(?:' + _U + r'|\(' + _U + r'*\))+)\)')
OTHER_LINK = re.compile(r'\[[^\]]+\]\([^)]+\)')  # non-http md links: colored, kept raw (http ones become OSC 8)
BARE_URL = re.compile(r'https?://[^\s<>"`\[\]\x00-\x1f\x7f]+')
CODE_SPAN = re.compile(r'(`+)(?!`)(.+?)(?<!`)\1(?!`)')
TOKEN = re.compile(r'\\[' + re.escape(string.punctuation) + r']|`+|\*+|_+|~{2,}|\[|https?://')
URL_SAFE = ''.join(chr(i) for i in range(33, 127))
HEADING = re.compile(r'#{1,6}\s')
BULLET = re.compile(r'\s*(?:[-*]|\d+\.)\s')


@dataclass
class Span:
    text: str
    styles: set[str] = field(default_factory=set)
    url: str = ''


def trim_bare_url(url):
    while url:
        if url[-1] in '.,;:!?"\'*_~':
            url = url[:-1]
        elif url[-1] == ')' and url.count('(') < url.count(')'):
            url = url[:-1]
        else:
            break
    return url


EMPHASIS = {
    '*': {'italic'}, '**': {'bold'}, '***': {'bold', 'italic'},
    '_': {'italic'}, '__': {'bold'}, '___': {'bold', 'italic'},
    '~~': {'strike'},
}


def emphasis(spans, stack, marker, before, after):
    # Openers stay literal until paired. A triple run can close * and ** separately.
    if not before.isspace() and not after.isalnum():
        for i in reversed(range(len(stack))):
            start = stack[i]
            opener = spans[start].text
            if opener[0] != marker[0]:
                continue
            if opener != marker and 3 not in (len(opener), len(marker)):
                continue
            size = min(len(opener), len(marker))
            styles = EMPHASIS[marker[:size]]
            for span in spans[start + 1:]:
                span.styles.update(styles)
            spans[start].text = opener[:-size]
            marker = marker[size:]
            del stack[i + 1:]
            if not spans[start].text:
                stack.pop()
            if not marker:
                return
    if not after.isspace() and not before.isalnum():
        stack.append(len(spans))
    spans.append(Span(marker))


def inline_spans(text, links=True):
    spans, stack = [], []
    pos = 0
    while m := TOKEN.search(text, pos):
        start = m.start()
        if start > pos:
            spans.append(Span(text[pos:start]))
        token, pos = m[0], m.end()
        if token.startswith('\\'):
            spans.append(Span(token[1:]))
        elif token.startswith('`') and (code := CODE_SPAN.match(text, start)):
            value = code[2]
            if value.startswith(' ') and value.endswith(' ') and value.strip():
                value = value[1:-1]
            spans.append(Span(value, {'code'}))
            pos = code.end()
        elif links and token == '[' and (link := MD_LINK.match(text, start)):
            label = inline_spans(link[1], links=False)
            url = quote(link[2], safe=URL_SAFE)
            for span in label:
                span.url = url
            spans.extend(label)
            pos = link.end()
        elif links and token == '[' and (link := OTHER_LINK.match(text, start)):
            spans.append(Span(link[0], {'link'}))
            pos = link.end()
        elif links and token.startswith('http') and (bare := BARE_URL.match(text, start)):
            url = trim_bare_url(bare[0])
            if len(url) > len(token):
                spans.append(Span(url, url=quote(url, safe=URL_SAFE)))
                pos = start + len(url)
            else:
                spans.append(Span(token))
        elif token in EMPHASIS:
            before = text[start - 1] if start else ' '
            after = text[pos] if pos < len(text) else ' '
            emphasis(spans, stack, token, before, after)
        else:
            spans.append(Span(token))
    if pos < len(text):
        spans.append(Span(text[pos:]))
    return spans


def link_cell(ch, url):
    lid = zlib.crc32(url.encode())
    return f"\x1b]8;id={lid};{url}\x1b\\{ch}\x1b]8;;\x1b\\"


def inline_cells(text, th, color=None, style=None):
    """text -> [(cell, color, style)], one screen column per cell. Markers/backticks hidden, http links as OSC 8."""
    out = []
    base = set(style.split('_')) if style else set()
    for span in inline_spans(text):
        if not span.text:
            continue
        c = color or th.text
        if 'code' in span.styles: c = th.md_code
        elif span.url or 'link' in span.styles: c = th.md_link
        elif 'bold' in span.styles: c = th.md_bold
        elif 'italic' in span.styles: c = th.md_italic

        styles = base | span.styles
        if span.url:
            styles.add('underline')
        st = '_'.join(s for s in ('bold', 'italic', 'underline') if s in styles) or None
        for ch in span.text:
            if 'strike' in styles:
                ch = f"\x1b[9m{ch}\x1b[29m"
            if span.url:
                ch = link_cell(ch, span.url)
            out.append((ch, c, st))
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
