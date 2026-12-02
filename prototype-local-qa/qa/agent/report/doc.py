"""보고서용 작은 문서 모형. 한 번 쌓아 두고 Markdown과 HTML 두 형식으로 내보낸다.

표준 라이브러리만 쓴다. 본문은 모두 이스케이프하고, svg()의 글자만 HTML에 그대로 넣는다.
"""
from __future__ import annotations

import html
import json
import math
from dataclasses import dataclass

_NO_VALUE = '판정 불가'
_NO_FRAME = '프레임 없음'


@dataclass(frozen=True)
class Link:
    """표 칸 값으로 쓰는 링크. fmt()에서는 글자만, 표에서는 링크로 그려진다."""
    text: str
    href: str


def fmt(value: object, digits: int = 3) -> str:
    """값을 보고서 글자로 바꾼다. None은 '판정 불가', bool은 '예'/'아니오'."""
    if value is None:
        return _NO_VALUE
    if isinstance(value, Link):
        return value.text
    if isinstance(value, bool):
        return '예' if value else '아니오'
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _fmt_float(value, digits)
    if isinstance(value, str):
        return value
    if isinstance(value, (list, tuple, dict)):
        return json.dumps(value, ensure_ascii=False, separators=(',', ':'), default=str)
    return str(value)


def _fmt_float(x: float, digits: int) -> str:
    if not math.isfinite(x):
        return str(x)
    if x != 0 and abs(x) < 10 ** -digits:
        # 반올림하면 0이 되는 아주 작은 값은 유효숫자 3자리로 보인다(1e-05, 6.77e-05).
        return f'{x:.3g}'
    text = f'{round(x, digits):.{max(digits, 0)}f}'
    if '.' in text:
        text = text.rstrip('0').rstrip('.')
    return '0' if text == '-0' else text


def _md_text(s: str) -> str:
    """Markdown 본문에서 원시 HTML이 되지 않도록 '<'만 이스케이프한다."""
    return s.replace('<', '\\<')


def _md_inline(s: str) -> str:
    """한 줄 글자(제목, 캡션, 칸): 줄바꿈은 공백으로."""
    return _md_text(s.replace('\r\n', '\n').replace('\r', '\n').replace('\n', ' '))


def _md_href(href: str) -> str:
    return href.replace(' ', '%20').replace('(', '%28').replace(')', '%29')


def _md_label(s: str) -> str:
    return _md_inline(s).replace('[', '\\[').replace(']', '\\]')


def _md_cell(v: object) -> str:
    if isinstance(v, Link):
        return f'[{_md_label(v.text)}]({_md_href(v.href)})'
    return _md_inline(fmt(v)).replace('|', '\\|')


def _esc(s: str) -> str:
    return html.escape(s, quote=True)


def _html_cell(v: object) -> str:
    if isinstance(v, Link):
        return f'<a href="{_esc(v.href)}">{_esc(v.text)}</a>'
    return _esc(fmt(v))


_ALIGN_MD = {'l': ':---', 'r': '---:', 'c': ':---:'}
_ALIGN_HTML = {'l': 'left', 'r': 'right', 'c': 'center'}

_CSS = """\
body { font-family: "Malgun Gothic", "Apple SD Gothic Neo", sans-serif; max-width: 1100px; margin: 24px auto; padding: 0 16px; color: #222; line-height: 1.5; }
h1, h2, h3 { line-height: 1.25; }
h2 { border-bottom: 1px solid #ccc; padding-bottom: 4px; margin-top: 32px; }
table { border-collapse: collapse; margin: 8px 0 16px; }
th, td { border: 1px solid #bbb; padding: 4px 10px; vertical-align: top; }
th { background: #f0f0f0; text-align: left; }
.note { border: 2px solid #d9822b; background: #fff4e5; padding: 8px 12px; margin: 12px 0; }
.images { display: flex; flex-wrap: wrap; gap: 12px; margin: 8px 0 16px; }
.images figure, figure.single { margin: 0; flex: 1 1 0; min-width: 240px; }
figure.single { flex: none; }
.images img, figure.single img { max-width: 100%; height: auto; border: 1px solid #bbb; }
figcaption { font-size: 0.9em; color: #555; }
.noframe { border: 1px dashed #999; background: #f7f7f7; color: #777; padding: 40px 8px; text-align: center; }
.svg { overflow-x: auto; margin: 8px 0 16px; }
"""


class Doc:
    """제목과 블록 목록. h/p/ul/kv/table/... 으로 쌓고 to_markdown/to_html로 내보낸다.

    제목(title)은 두 형식 모두 맨 위 1단계 제목(`#`, `<h1>`)으로 자동 출력된다.
    따라서 h(1, title)을 다시 부를 필요가 없다.
    """

    def __init__(self, title: str) -> None:
        self.title = title
        self._blocks: list[tuple] = []

    def h(self, level: int, text: str) -> 'Doc':
        self._blocks.append(('h', min(max(int(level), 1), 3), text))
        return self

    def p(self, text: str) -> 'Doc':
        self._blocks.append(('p', text))
        return self

    def ul(self, items: list[str]) -> 'Doc':
        self._blocks.append(('ul', [str(i) for i in items]))
        return self

    def kv(self, rows: list[tuple[str, object]]) -> 'Doc':
        self._blocks.append(('table', ['항목', '값'], [[k, v] for k, v in rows], None))
        return self

    def table(self, headers: list[str], rows: list[list[object]],
              align: list[str] | None = None) -> 'Doc':
        self._blocks.append(('table', list(headers), [list(r) for r in rows],
                             list(align) if align else None))
        return self

    def link(self, text: str, href: str) -> 'Doc':
        self._blocks.append(('link', text, href))
        return self

    def image(self, src: str, alt: str, caption: str = '') -> 'Doc':
        self._blocks.append(('image', src, alt, caption))
        return self

    def images(self, items: list[tuple[str | None, str]]) -> 'Doc':
        self._blocks.append(('images', [(s, c) for s, c in items]))
        return self

    def svg(self, svg_text: str, md_src: str, alt: str) -> 'Doc':
        self._blocks.append(('svg', svg_text, md_src, alt))
        return self

    def note(self, text: str) -> 'Doc':
        self._blocks.append(('note', text))
        return self

    # ---- Markdown ----

    def to_markdown(self) -> str:
        parts = [f'# {_md_inline(self.title)}']
        for b in self._blocks:
            parts.append(self._md_block(b))
        return '\n\n'.join(parts) + '\n'

    @staticmethod
    def _md_block(b: tuple) -> str:
        kind = b[0]
        if kind == 'h':
            return f'{"#" * b[1]} {_md_inline(b[2])}'
        if kind == 'p':
            return _md_text(b[1])
        if kind == 'ul':
            return '\n'.join(f'- {_md_inline(i)}' for i in b[1])
        if kind == 'table':
            _, headers, rows, align = b
            aligns = [_ALIGN_MD.get((align or [])[i] if align and i < len(align) else '', '---')
                      for i in range(len(headers))]
            lines = ['| ' + ' | '.join(_md_cell(h) for h in headers) + ' |',
                     '| ' + ' | '.join(aligns) + ' |']
            for r in rows:
                cells = [_md_cell(r[i]) if i < len(r) else '' for i in range(len(headers))]
                lines.append('| ' + ' | '.join(cells) + ' |')
            return '\n'.join(lines)
        if kind == 'link':
            return _md_cell(Link(b[1], b[2]))
        if kind == 'image':
            _, src, alt, caption = b
            line = f'![{_md_label(alt)}]({_md_href(src)})'
            return f'{line}\n\n{_md_text(caption)}' if caption else line
        if kind == 'images':
            lines = []
            for src, caption in b[1]:
                if src is None:
                    lines.append(f'- {_md_inline(caption)}: {_NO_FRAME}')
                else:
                    lines.append(f'![{_md_label(caption)}]({_md_href(src)}) {_md_inline(caption)}')
            return '\n\n'.join(lines)
        if kind == 'svg':
            return f'![{_md_label(b[3])}]({_md_href(b[2])})'
        if kind == 'note':
            return f'> **주의:** {_md_inline(b[1])}'
        return ''

    # ---- HTML ----

    def to_html(self) -> str:
        body = [f'<h1>{_esc(self.title)}</h1>']
        for b in self._blocks:
            body.append(self._html_block(b))
        return ('<!doctype html>\n<html lang="ko">\n<head>\n<meta charset="utf-8">\n'
                f'<title>{_esc(self.title)}</title>\n<style>\n{_CSS}</style>\n</head>\n<body>\n'
                + '\n'.join(body) + '\n</body>\n</html>\n')

    @staticmethod
    def _html_block(b: tuple) -> str:
        kind = b[0]
        if kind == 'h':
            return f'<h{b[1]}>{_esc(b[2])}</h{b[1]}>'
        if kind == 'p':
            return f'<p>{_esc(b[1])}</p>'
        if kind == 'ul':
            return '<ul>\n' + '\n'.join(f'<li>{_esc(i)}</li>' for i in b[1]) + '\n</ul>'
        if kind == 'table':
            _, headers, rows, align = b

            def style(i: int) -> str:
                a = _ALIGN_HTML.get(align[i]) if align and i < len(align) else None
                return f' style="text-align: {a}"' if a else ''

            out = ['<table>', '<thead><tr>'
                   + ''.join(f'<th{style(i)}>{_html_cell(h)}</th>' for i, h in enumerate(headers))
                   + '</tr></thead>', '<tbody>']
            for r in rows:
                out.append('<tr>' + ''.join(
                    f'<td{style(i)}>{_html_cell(r[i]) if i < len(r) else ""}</td>'
                    for i in range(len(headers))) + '</tr>')
            out += ['</tbody>', '</table>']
            return '\n'.join(out)
        if kind == 'link':
            return f'<p>{_html_cell(Link(b[1], b[2]))}</p>'
        if kind == 'image':
            _, src, alt, caption = b
            cap = f'<figcaption>{_esc(caption)}</figcaption>' if caption else ''
            return (f'<figure class="single"><img src="{_esc(src)}" alt="{_esc(alt)}">'
                    f'{cap}</figure>')
        if kind == 'images':
            figs = []
            for src, caption in b[1]:
                if src is None:
                    inner = f'<div class="noframe">{_NO_FRAME}</div>'
                else:
                    inner = f'<img src="{_esc(src)}" alt="{_esc(caption)}">'
                figs.append(f'<figure>{inner}<figcaption>{_esc(caption)}</figcaption></figure>')
            return '<div class="images">\n' + '\n'.join(figs) + '\n</div>'
        if kind == 'svg':
            return f'<div class="svg">\n{b[1]}\n</div>'
        if kind == 'note':
            return f'<div class="note"><strong>주의:</strong> {_esc(b[1])}</div>'
        return ''
