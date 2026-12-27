import ex6
from _ex6.z_highlight_markdown import inline_cells, link_cell, make_md_renderer


th = ex6.Theme()


def cells(text, color=th.text, style=None):
    return [(ch, color, style) for ch in text]


def test_bold_bullet_with_code():
    line = '- **`syncComponent` instead of `syncEntsWithComponent`:** more'
    buf = ex6.ScreenBuffer(80, 1)
    make_md_renderer(line, th)(buf, 0, 0, 80)
    expected = (cells('- ', th.md_bullet) + cells('syncComponent', th.md_code, 'bold')
                + cells(' instead of ', th.md_bold, 'bold') + cells('syncEntsWithComponent', th.md_code, 'bold')
                + cells(':', th.md_bold, 'bold') + cells(' more'))
    assert list(zip(buf.chars[0], buf.txt_colors[0], buf.styles[0]))[:len(expected)] == expected


def test_nested_emphasis():
    both = cells('inner', th.md_bold, 'bold_italic')
    assert inline_cells('_**inner**_', th) == both
    assert inline_cells('**outer *inner***', th) == cells('outer ', th.md_bold, 'bold') + both
    assert inline_cells('___inner__ outer_', th) == both + cells(' outer', th.md_italic, 'italic')
    assert inline_cells('~~**x**~~', th) == [('\x1b[9mx\x1b[29m', th.md_bold, 'bold')]


def test_literals():
    assert inline_cells(r'\*literal\* snake_case_name', th) == cells('*literal* snake_case_name')
    assert inline_cells('**``a ` ** https://x``**', th) == cells('a ` ** https://x', th.md_code, 'bold')
    assert inline_cells('`` ` ``', th) == cells('`', th.md_code)


def test_incomplete_markup():
    assert inline_cells('**unfinished **done**', th) == cells('**unfinished ') + cells('done', th.md_bold, 'bold')
    assert inline_cells('**not yet* and `open', th) == cells('**not yet* and `open')


def test_links_compose_styles():
    url = 'https://example.org/a_(b)'
    assert inline_cells(f'**[a`b`]({url})**', th) == [
        (link_cell('a', url), th.md_link, 'bold_underline'),
        (link_cell('b', url), th.md_code, 'bold_underline'),
    ]
    assert inline_cells(f'({url}).', th) == cells('(') + [
        (link_cell(ch, url), th.md_link, 'underline') for ch in url
    ] + cells(').')
    assert inline_cells('[file](src/a.py)', th) == cells('[file](src/a.py)', th.md_link)
