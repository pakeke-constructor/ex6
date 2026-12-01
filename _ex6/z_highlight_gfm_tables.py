import ex6
import re
from _ex6.z_highlight_markdown import inline_cells

# Loads after z_highlight_codeblock (``` blocks are already render fns) and before z_highlight_markdown.
CELL_SPLIT = re.compile(r'(?<!\\)\|')
SEP_CELL = re.compile(r'^:?-+:?$')


def is_row(line):
    s = line.strip()
    return len(s) >= 2 and s[0] == '|' and s[-1] == '|'


def split_row(line):
    return [c.strip().replace('\\|', '|') for c in CELL_SPLIT.split(line.strip()[1:-1])]


def wrap(cells, w):
    """Word-wrap a cell list into chunks of at most w."""
    lines = []
    while len(cells) > w:
        cut = next((k for k in range(w, 0, -1) if cells[k][0] == ' '), w)
        lines.append(cells[:cut])
        cells = cells[cut:]
        while cells and cells[0][0] == ' ': cells = cells[1:]
    return lines + [cells]


def fit_widths(nat, avail):
    widths = list(nat)
    while sum(widths) > avail and max(widths) > 1:
        widths[widths.index(max(widths))] -= 1
    return widths


def make_table_renderer(lines, th):
    rows = [split_row(l) for l in lines]
    aligns, header_n = None, 0
    for k, r in enumerate(rows):
        if r and all(SEP_CELL.match(c) for c in r):
            aligns = ['c' if c[0] == ':' == c[-1] else 'r' if c[-1] == ':' else 'l' for c in r]
            header_n = k
            del rows[k]
            break
    ncol = max(len(r) for r in rows)
    aligns = (aligns or []) + ['l'] * ncol
    cells = [[inline_cells(r[c] if c < len(r) else '', th, th.md_bold if k < header_n else th.text,
                           'bold' if k < header_n else None)
              for c in range(ncol)] for k, r in enumerate(rows)]
    nat = [max(1, max(len(row[c]) for row in cells)) for c in range(ncol)]
    border = th.muted
    cache = {}

    def layout(w):
        widths = fit_widths(nat, max(ncol, w - 3 * ncol - 1))

        def rule(l, m, r):
            return [(l + m.join('─' * (cw + 2) for cw in widths) + r, border, None)]

        out = [rule('┌', '┬', '┐')]
        for k, row in enumerate(cells):
            if k and k == header_n:
                out.append(rule('├', '┼', '┤'))
            wrapped = [wrap(cell, cw) for cell, cw in zip(row, widths)]
            for i in range(max(len(wc) for wc in wrapped)):
                line = [('│', border, None)]
                for c, wc in enumerate(wrapped):
                    part = wc[i] if i < len(wc) else []
                    pad = widths[c] - len(part)
                    left = pad // 2 if aligns[c] == 'c' else pad if aligns[c] == 'r' else 0
                    line += [(' ' * (left + 1), None, None)] + [([ch], col, st) for ch, col, st in part]  # cell may hold escapes: keep it one column
                    line += [(' ' * (pad - left + 1), None, None), ('│', border, None)]
                out.append(line)
        out.append(rule('└', '┴', '┘'))
        return out

    def render(buf: ex6.ScreenBuffer, x: int, y: int, w: int) -> int:
        if w < 6 * ncol + 1:  # too narrow for a grid: raw lines
            wr = buf.writer(x, y, w)
            for k, l in enumerate(lines):
                if k: wr.newline()
                wr.puts(l, txt_color=th.text)
            return wr.lines
        if w not in cache:
            cache.clear()
            cache[w] = layout(w)
        out = cache[w]
        for r, line in enumerate(out):
            col = 0
            for text, color, style in line:
                n = max(0, min(len(text), w - col))
                buf.put_cells(x + col, y + r, text[:n], style=style, txt_color=color)
                col += len(text)
        return len(out)
    return render


@ex6.output_renderer
def table_render(output: list[ex6.OutputLine], msg: ex6.Message, ctx: ex6.Context) -> None:
    i = 0
    while i < len(output):
        j = i
        while j < len(output) and isinstance(output[j], str) and is_row(output[j]):
            j += 1
        if j - i >= 2:
            output[i:j] = [make_table_renderer(output[i:j], ctx.app.theme)]
            j = i + 1
        i = max(i + 1, j)
