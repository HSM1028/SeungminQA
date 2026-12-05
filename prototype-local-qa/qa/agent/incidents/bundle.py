"""증거 묶음: 후보 발생 전후의 사건, 입력, 프레임을 한 폴더에 모은다."""
from __future__ import annotations

import bisect
import json
import re
import shutil
from pathlib import Path

from agent.contracts import Emit, null_emit
from agent.harness.recorder import list_frames

_INPUT_KINDS = ('intent', 'input_sent', 'input_released')
_MAX_TABLE_ROWS = 200
_MARK_LOOKBACK_NS = 2_000_000_000   # 표시 시각마다 그 시각이나 그 앞 2초 안의 마지막 프레임


def _unique_dir(base: Path) -> Path:
    """이미 있는 폴더는 덮어쓰지 않고 _2, _3을 붙여 새로 만든다."""
    n = 1
    while True:
        path = base if n == 1 else base.with_name(f'{base.name}_{n}')
        try:
            path.mkdir(parents=True)
            return path
        except FileExistsError:
            n += 1


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, default=str) + '\n')


def _describe_input(ev: dict) -> tuple[str, str]:
    """입력 사건 하나를 (종류, 내용) 글자로 줄인다."""
    kind, d = ev.get('kind'), ev.get('data') or {}
    if kind == 'input_sent':
        if d.get('key') is None:
            return '마우스 이동', f"dx={d.get('dx')}, dy={d.get('dy')}"
        return ('누름' if d.get('down') else '뗌'), str(d['key'])
    if kind == 'input_released':
        return '일괄 해제', f"{d.get('keys')} ({d.get('reason')})"
    ik = d.get('kind')
    if ik in ('tap', 'hold', 'release'):
        ms = d.get('ms')
        return f'의도 {ik}', f"{d.get('key')}" + (f' {ms}ms' if ms else '')
    if ik == 'move':
        return '의도 move', f"dx={d.get('dx')}, dy={d.get('dy')}"
    if ik == 'point':
        return '의도 point', f"x={d.get('x')}, y={d.get('y')}"
    return f'의도 {ik}', ''


def _repro_md(cand: dict, w0: int, w1: int, events: list[dict], inputs: list[dict]) -> str:
    t0 = cand['t0_ns']
    lines = [
        f"# 재현 안내: {cand.get('id', '')} {cand['kind']}", '',
        f"- 사건 종류: {cand['kind']} (심각도 {cand.get('severity', '?')})",
        f"- 시각: t0={t0} ns, t1={cand['t1_ns']} ns (지속 {(cand['t1_ns'] - t0) / 1e9:.2f}초)",
        f"- 기록 창: {w0} ~ {w1} ns",
        f"- 탐침 중이었는가: {'예' if cand.get('during_probe') else '아니오'}",
    ]
    detail = cand.get('detail') or {}
    if detail.get('during_slm'):
        lines.append('- SLM 추론 구간과 겹침: 게임 버그가 아니라 GPU 경합일 수 있음')
    probe = [e for e in events if e.get('kind') in('probe_start', 'probe_action', 'probe_end')]
    if probe:
        lines += ['', '## 탐침 기록', '']
        for e in probe:
            lines.append(f"- {(e['t_ns'] - w0) / 1e9:.2f}초 {e['kind']} "
                         f"{json.dumps(e.get('data') or {}, ensure_ascii=False, default=str)}")
    lines += ['', '## 상세', '', '```json',
              json.dumps(detail, ensure_ascii=False, indent=2, default=str), '```',
              '', '## 입력 순서', '']
    if not inputs:
        lines.append('창 안에 입력 기록이 없다.')
    else:
        lines += ['같은 세이브에서 아래 입력을 같은 간격으로 다시 넣어 재현되는지 본다.', '',
                  '| 창 시작 기준(초) | 후보 t0 기준(초) | 종류 | 키/내용 |', '|---:|---:|---|---|']
        for e in inputs[:_MAX_TABLE_ROWS]:
            what, value = _describe_input(e)
            lines.append(f"| {(e['t_ns'] - w0) / 1e9:.2f} | {(e['t_ns'] - t0) / 1e9:+.2f} | {what} | {value} |")
        if len(inputs) > _MAX_TABLE_ROWS:
            lines.append(f'\n(앞 {_MAX_TABLE_ROWS}건만 표시. 전체는 inputs.jsonl)')
    lines += ['', '원본: incident.json, events.jsonl, inputs.jsonl, frames/', '']
    return '\n'.join(lines)


def _mark_frames(candidate: dict, frames_dir) -> list[tuple[int, Path | None]]:
    """detail.frame_marks_ns(창 밖일 수 있는 시각 목록, 예: 사망 반복의 사망마다 직전 관측)의 프레임."""
    marks = (candidate.get('detail') or {}).get('frame_marks_ns')
    marks = [m for m in marks if isinstance(m, int) and not isinstance(m, bool)] if isinstance(marks, list) else []
    if not marks:
        return []
    found = list_frames(frames_dir, min(marks) - _MARK_LOOKBACK_NS, max(marks))   # 폴더는 한 번만 읽는다
    times = [int(p.name.split('_')[0]) for p in found]
    out = []
    for mark in marks:
        i = bisect.bisect_right(times, mark) - 1
        out.append((mark, found[i] if i >= 0 and times[i] >= mark - _MARK_LOOKBACK_NS else None))
    return out


def write_bundle(candidate: dict, events: list[dict], frames_dir, out_dir,
                 before_s: float = 15.0, after_s: float = 5.0, emit: Emit = null_emit) -> Path:
    """`out_dir/<id>_<kind>/`에 증거 묶음을 쓰고 그 경로를 준다.

    후보 detail에 frame_marks_ns가 있으면 그 시각마다 그 시각이나 그 앞 2초 안의 마지막 프레임도 frames/에 복사하고,
    incident.json의 frame_marks에 [{'t_ns', 'frame': 'frames/<이름>' 또는 None}]으로 적는다.
    """
    w0 = candidate['t0_ns'] - int(before_s * 1e9)
    w1 = candidate['t1_ns'] + int(after_s * 1e9)
    inc_id = str(candidate.get('id') or 'inc-0000')
    name = re.sub(r'[^\w.-]', '_', f"{inc_id}_{candidate['kind']}")
    root = _unique_dir(Path(out_dir) / name)

    window = sorted((e for e in events if w0 <= e.get('t_ns', w0 - 1) <= w1),
                    key=lambda e: e['t_ns'])
    inputs = [e for e in window if e.get('kind') in _INPUT_KINDS]
    marks = _mark_frames(candidate, frames_dir)
    extra = {'frame_marks': [{'t_ns': t, 'frame': f'frames/{p.name}' if p else None} for t, p in marks]} if marks else {}

    with open(root / 'incident.json', 'w', encoding='utf-8', newline='\n') as f:
        json.dump({**candidate, 'window_t0_ns': w0, 'window_t1_ns': w1, **extra}, f,
                  ensure_ascii=False, indent=2, default=str)
    _write_jsonl(root / 'events.jsonl', window)
    _write_jsonl(root / 'inputs.jsonl', inputs)
    out_frames = root / 'frames'
    out_frames.mkdir()
    for src in list_frames(frames_dir, w0, w1) + [p for _, p in marks if p is not None]:
        try:
            shutil.copy2(src, out_frames / src.name)
        except FileNotFoundError:  # 기록기가 그 사이 지웠다
            pass
    (root / 'repro.md').write_text(_repro_md(candidate, w0, w1, window, inputs),
                                   encoding='utf-8', newline='\n')
    emit('qa', 'bundle_written', {'id': candidate.get('id'), 'path': str(root)})
    return root
