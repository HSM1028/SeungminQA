"""시계열 선 그래프를 SVG 글자로 그린다(띠, 표시선 포함). 표준 라이브러리만 쓴다.

같은 입력이면 항상 같은 문자열을 낸다. 좌표는 소수 1자리.
"""
from __future__ import annotations

import html
import math

_PALETTE = ('#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b')
_BAND_PALETTE = ('#4c78a8', '#f58518', '#54a24b', '#b279a2', '#e45756', '#9d755d')
_MAX_POINTS = 2000
_BUCKETS = _MAX_POINTS // 2
_EMPTY_TEXT = '자료 없음'
_FONT = 'sans-serif'


def _esc(s: object) -> str:
    return html.escape(str(s), quote=True)


def _c(v: float) -> str:
    """좌표 글자: 소수 1자리. -0.0은 0.0으로."""
    text = f'{v:.1f}'
    return '0.0' if text == '-0.0' else text


def _num(v: object) -> float | None:
    """유한한 숫자면 float, 아니면 None."""
    if v is None or isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _text_width(s: str, size: int) -> float:
    """글자 너비 어림: 한글 등은 size, 영문·숫자는 size*0.6."""
    return sum(size if ord(ch) > 127 else size * 0.6 for ch in s)


def _nice_step(lo: float, hi: float, max_ticks: int = 8) -> float:
    """lo~hi 안의 눈금이 max_ticks개 이하가 되는 가장 작은 1·2·5 계열 간격."""
    span = hi - lo
    exp = math.floor(math.log10(span / max_ticks)) - 1
    while True:
        for m in (1, 2, 5):
            step = m * 10.0 ** exp
            count = math.floor(hi / step + 1e-9) - math.ceil(lo / step - 1e-9) + 1
            if count <= max_ticks:
                return step
        exp += 1


def _ticks(lo: float, hi: float, step: float) -> list[float]:
    first = math.ceil(lo / step - 1e-9)
    last = math.floor(hi / step + 1e-9)
    return [k * step for k in range(first, last + 1)]


def _tick_label(v: float) -> str:
    text = f'{v:.6f}'.rstrip('0').rstrip('.')
    return '0' if text in ('-0', '') else text


def _runs(points: list) -> list[list[tuple[float, float]]]:
    """y가 None(또는 숫자 아님)인 점을 경계로 이어진 구간으로 나눈다."""
    runs: list[list[tuple[float, float]]] = []
    cur: list[tuple[float, float]] = []
    for pt in points:
        try:
            x, y = _num(pt[0]), _num(pt[1])
        except (TypeError, IndexError):
            x = y = None
        if x is None or y is None:
            if cur:
                runs.append(cur)
                cur = []
        else:
            cur.append((x, y))
    if cur:
        runs.append(cur)
    return runs


def _downsample(runs: list[list[tuple[float, float]]]) -> list[list[tuple[float, float]]]:
    """점이 _MAX_POINTS보다 많으면 구간(묶음)마다 최소·최대 y 점만 순서대로 남긴다."""
    total = sum(len(r) for r in runs)
    if total <= _MAX_POINTS:
        return runs
    size = math.ceil(total / _BUCKETS)
    out = []
    for run in runs:
        kept = []
        for i in range(0, len(run), size):
            chunk = run[i:i + size]
            lo = min(range(len(chunk)), key=lambda j: chunk[j][1])
            hi = max(range(len(chunk)), key=lambda j: chunk[j][1])
            for j in sorted({lo, hi}):
                kept.append(chunk[j])
        out.append(kept)
    return out


def _blank(width: int, height: int) -> str:
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
            f'viewBox="0 0 {width} {height}">'
            f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>'
            f'<text x="{_c(width / 2)}" y="{_c(height / 2)}" text-anchor="middle" '
            f'font-family="{_FONT}" font-size="14" fill="#666666">{_EMPTY_TEXT}</text></svg>')


def line_chart(series: list[dict], *, width: int = 900, height: int = 260, title: str = '',
               x_label: str = '초', y_label: str = '', bands: list[dict] | None = None,
               marks: list[dict] | None = None, y_min: float | None = 0.0) -> str:
    """시계열 선 그래프 SVG를 글자로 돌려준다.

    series: {'name', 'points': [(x, y)...], 'color'(선택), 'dash'(선택)}. y가 None이면 선을 끊는다.
    bands: {'x0', 'x1', 'label', 'color'(선택)} 반투명 세로 띠.
    marks: {'x', 'label'} 세로 점선.
    점이 하나도 없으면 '자료 없음'만 있는 같은 크기 SVG.
    """
    series = series or []
    all_runs = [_runs(list(s.get('points') or [])) for s in series]
    if not any(all_runs):
        return _blank(width, height)

    band_list = []
    for b in bands or []:
        x0, x1 = _num(b.get('x0')), _num(b.get('x1'))
        if x0 is not None and x1 is not None:
            band_list.append((min(x0, x1), max(x0, x1), str(b.get('label', '')), b.get('color')))
    mark_list = []
    for m in marks or []:
        x = _num(m.get('x'))
        if x is not None:
            mark_list.append((x, str(m.get('label', ''))))

    xs = [x for runs in all_runs for run in runs for x, _ in run]
    ys = [y for runs in all_runs for run in runs for _, y in run]
    xs += [v for b in band_list for v in b[:2]] + [m[0] for m in mark_list]
    x_lo, x_hi = min(xs), max(xs)
    if x_hi == x_lo:
        x_lo, x_hi = x_lo - 0.5, x_hi + 0.5
    y_lo, y_hi = min(ys), max(ys)
    fixed_min = _num(y_min)
    if fixed_min is not None:
        y_lo = min(y_lo, fixed_min)
    if y_hi == y_lo:
        y_hi = y_lo + 1.0
    y_step = _nice_step(y_lo, y_hi)
    y_hi = math.ceil(y_hi / y_step - 1e-9) * y_step
    if fixed_min is None:
        y_lo = math.floor(y_lo / y_step + 1e-9) * y_step
    x_step = _nice_step(x_lo, x_hi)

    # 범례 배치: 한 줄에 다 안 들어가면 다음 줄로.
    legend_size = 11
    legend = []
    row, cx = 0, 60.0
    for i, s in enumerate(series):
        name = str(s.get('name', ''))
        w = 24 + _text_width(name, legend_size) + 16
        if cx + w > width - 10 and cx > 60.0:
            row, cx = row + 1, 60.0
        legend.append((cx, row, name, s.get('color') or _PALETTE[i % len(_PALETTE)],
                       bool(s.get('dash'))))
        cx += w
    rows = (legend[-1][1] + 1) if legend else 0

    left, right, bottom = 60.0, 20.0, 40.0
    top = 30.0 + 15.0 * rows
    pw = max(width - left - right, 1.0)
    ph = max(height - top - bottom, 1.0)

    def px(x: float) -> float:
        return left + (x - x_lo) / (x_hi - x_lo) * pw

    def py(y: float) -> float:
        return top + ph - (y - y_lo) / (y_hi - y_lo) * ph

    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}" role="img" aria-label="{_esc(title)}">',
           f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>']
    if title:
        out.append(f'<text x="{_c(left)}" y="18" font-family="{_FONT}" font-size="14" '
                   f'font-weight="bold" fill="#222222">{_esc(title)}</text>')
    for lx, lrow, name, color, dash in legend:
        ly = 36.0 + 15.0 * lrow
        out.append(f'<line x1="{_c(lx)}" y1="{_c(ly - 4)}" x2="{_c(lx + 18)}" y2="{_c(ly - 4)}" '
                   f'stroke="{_esc(color)}" stroke-width="2"'
                   + (' stroke-dasharray="6 3"' if dash else '') + '/>')
        out.append(f'<text x="{_c(lx + 24)}" y="{_c(ly)}" font-family="{_FONT}" '
                   f'font-size="{legend_size}" fill="#333333">{_esc(name)}</text>')

    # 눈금선과 눈금 글자
    for v in _ticks(y_lo, y_hi, y_step):
        y = py(v)
        out.append(f'<line x1="{_c(left)}" y1="{_c(y)}" x2="{_c(left + pw)}" y2="{_c(y)}" '
                   f'stroke="#e0e0e0" stroke-width="1"/>')
        out.append(f'<text x="{_c(left - 6)}" y="{_c(y + 3.5)}" text-anchor="end" '
                   f'font-family="{_FONT}" font-size="10" fill="#444444">{_esc(_tick_label(v))}</text>')
    for v in _ticks(x_lo, x_hi, x_step):
        x = px(v)
        out.append(f'<line x1="{_c(x)}" y1="{_c(top)}" x2="{_c(x)}" y2="{_c(top + ph)}" '
                   f'stroke="#eeeeee" stroke-width="1"/>')
        out.append(f'<text x="{_c(x)}" y="{_c(top + ph + 14)}" text-anchor="middle" '
                   f'font-family="{_FONT}" font-size="10" fill="#444444">{_esc(_tick_label(v))}</text>')

    # 띠(선 뒤)
    for i, (x0, x1, label, color) in enumerate(band_list):
        bx0, bx1 = px(max(x0, x_lo)), px(min(x1, x_hi))
        if bx1 < bx0:
            continue
        col = color or _BAND_PALETTE[i % len(_BAND_PALETTE)]
        out.append(f'<rect x="{_c(bx0)}" y="{_c(top)}" width="{_c(max(bx1 - bx0, 0.5))}" '
                   f'height="{_c(ph)}" fill="{_esc(col)}" fill-opacity="0.2"/>')
        if label:
            out.append(f'<text x="{_c(bx0 + 2)}" y="{_c(top + 11)}" font-family="{_FONT}" '
                       f'font-size="10" fill="{_esc(col)}">{_esc(label)}</text>')

    out.append(f'<rect x="{_c(left)}" y="{_c(top)}" width="{_c(pw)}" height="{_c(ph)}" '
               f'fill="none" stroke="#888888" stroke-width="1"/>')

    # 선
    for i, (s, runs) in enumerate(zip(series, all_runs)):
        color = _esc(s.get('color') or _PALETTE[i % len(_PALETTE)])
        dash = ' stroke-dasharray="6 3"' if s.get('dash') else ''
        for run in _downsample(runs):
            if len(run) == 1:
                x, y = run[0]
                out.append(f'<circle cx="{_c(px(x))}" cy="{_c(py(y))}" r="2" fill="{color}"/>')
            elif run:
                pts = ' '.join(f'{_c(px(x))},{_c(py(y))}' for x, y in run)
                out.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                           f'stroke-width="1.5"{dash}/>')

    # 표시선(선 위)
    for i, (x, label) in enumerate(mark_list):
        mx = px(x)
        out.append(f'<line x1="{_c(mx)}" y1="{_c(top)}" x2="{_c(mx)}" y2="{_c(top + ph)}" '
                   f'stroke="#c0392b" stroke-width="1" stroke-dasharray="4 3"/>')
        if label:
            out.append(f'<text x="{_c(mx + 3)}" y="{_c(top + 23 + 11 * (i % 3))}" '
                       f'font-family="{_FONT}" font-size="10" fill="#c0392b">{_esc(label)}</text>')

    if x_label:
        out.append(f'<text x="{_c(left + pw / 2)}" y="{_c(height - 6)}" text-anchor="middle" '
                   f'font-family="{_FONT}" font-size="11" fill="#333333">{_esc(x_label)}</text>')
    if y_label:
        yc = top + ph / 2
        out.append(f'<text x="14" y="{_c(yc)}" text-anchor="middle" font-family="{_FONT}" '
                   f'font-size="11" fill="#333333" transform="rotate(-90 14 {_c(yc)})">'
                   f'{_esc(y_label)}</text>')
    out.append('</svg>')
    return '\n'.join(out)
