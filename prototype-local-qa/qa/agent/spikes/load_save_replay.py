"""저장 프레임에 세이브 불러오기 지각(perception.save_list)을 실제 Tesseract로 돌려 보고서(JSON + 표)를 만든다. 입력은 보내지 않는다.
게임·GPU를 쓰지 않는다. Tesseract 하위 프로세스를 쓰므로 CPU를 쓴다(PC 자원 창 규칙은 부르는 쪽이 지킨다). 전체 시험에는 넣지 않는다.

사용(qa 폴더, .venv python):
  python -m agent.spikes.load_save_replay --frames <세션 폴더 또는 frames 폴더> --range 26979 27306 \\
      --name AutoSave-7 --when "2026-12-04 12:16" --out <보고서.json> [--spec <카드 또는 save_load 절 JSON>]

--frames    세션 폴더(안에 frames/) 또는 frames 폴더. 파일 이름 <t_ns>_<frame_id>.jpg의 frame_id로 고른다.
--range     frame_id 시작 끝(둘 다 포함).
--name/--when  있으면 find_save·highlighted_row 대조를 한다(둘 다 있거나 둘 다 없어야 한다).
              --when은 'YYYY-MM-DD HH:MM'(24시간) 또는 화면 표기 '12/4/26, 12:16 AM'.
--spec      카드 save_load 절(또는 그 절을 가진 카드 전체) JSON. 있는 키만 아래 초기값을 덮어쓴다(제자리 키는 얕게 합침).
            초기값은 12-06 오프라인 프레임(세션 20261204-000857)에서 눈으로 잡은 값으로 실게임 확인 전이다.
--name-pattern  행 이름 정규식. 기본값은 오프라인 프레임의 AutoSave/QuickSave/ManualSave 행을 모두 받는다.
--min-conf  find_save의 conf 하한(Tesseract 0~100, 기본 80). 이 값으로 재생 결과를 보고 카드 min_conf를 정한다.
--all-rows  제목이 load game이 아니어도 행을 읽는다(기본은 제목이 참일 때만, 런타임과 같다).

출력 JSON: {'args', 'spec', 'frames': [프레임별 결과], 'summary'}. 표는 표준 출력.
재생 통과 기준(계획 5장): load_list 프레임 제목 양성 100%, 비-load_list 프레임 제목 양성 0·메뉴 칸 오판 0, 가짜 대상 행이
3장 연속 확정되고 거짓 일치 0. 일치한 프레임은 눈으로 20장 확인한다(OCR 주장은 프레임으로 확인).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from agent.perception import save_list as SL
from agent.perception.ocr import TesseractOcr

DEFAULT_NAME_PATTERN = r'^(AutoSave|QuickSave|ManualSave)-\d+$'

# 초기값. 카드 save_load 절과 같은 이름·모양이다(U3). 실게임 프레임으로 확인 전.
DEFAULT_SPEC: dict[str, Any] = {
    'time_regex': SL.DEFAULT_TIME_REGEX,
    'entries': {
        'pause_menu': {'point': [0.13, 0.515], 'band': [0.18, 0.05], 'text': 'load game', 'neighbors': ['save game']},
        'main_menu': {'point': [0.13, 0.506], 'band': [0.18, 0.05], 'text': 'load game', 'neighbors': ['new game']},
    },
    'highlight': {'hsv_lo': [80, 80, 90], 'hsv_hi': [105, 255, 255], 'min_frac': 0.04},
    'title': {'rect': [0.417, 0.0, 0.583, 0.09], 'text': 'load game', 'forbid': ['save']},
    'list': {'rect': [0.19, 0.2, 0.81, 0.87], 'row_h': 0.102, 'y_offset': -0.023},
    'min_conf': 80,
    'y_tol': 0.006,
}


def merge_spec(base: dict, extra: dict) -> dict:
    """extra의 키로 base를 덮어쓴다. 둘 다 dict인 키는 한 단계 더 합친다(entries는 상태별로 합침)."""
    out = copy.deepcopy(base)
    for key, val in extra.items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            for k2, v2 in val.items():
                if isinstance(v2, dict) and isinstance(out[key].get(k2), dict):
                    out[key][k2].update(v2)
                else:
                    out[key][k2] = v2
        else:
            out[key] = val
    return out


def load_spec(path: Optional[str]) -> dict:
    spec = copy.deepcopy(DEFAULT_SPEC)
    if path is None:   # 기본은 저장소 카드의 save_load 절(U3 초기값)
        path = str(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
    if path:
        doc = json.loads(Path(path).read_text(encoding='utf-8'))
        spec = merge_spec(spec, doc.get('save_load', doc))
    return spec


def list_frames(folder: str, start: int, end: int) -> list[tuple[int, Path]]:
    """(frame_id, 경로)를 frame_id 순으로. 파일 이름은 <t_ns>_<frame_id>.jpg. 읽기만 한다."""
    base = Path(folder)
    fdir = base / 'frames' if (base / 'frames').is_dir() else base
    found = []
    for p in fdir.glob('*.jpg'):
        try:
            fid = int(p.stem.rsplit('_', 1)[1])
        except (IndexError, ValueError):
            continue
        if start <= fid <= end:
            found.append((fid, p))
    return sorted(found)


def row_dict(r: Optional[SL.Row]) -> Optional[dict]:
    if r is None:
        return None
    return {'name': r.name, 'name_conf': r.name_conf, 'when': list(r.when) if r.when else None,
            'time_conf': r.time_conf, 'y': round(r.y, 4)}


def analyze(img: np.ndarray, spec: dict, ocr: TesseractOcr, *, name_pattern: str, psm: int,
            all_rows: bool, target: Optional[tuple]) -> dict:
    """한 프레임의 읽기 결과. target = (name, when) 또는 None."""
    h, w = img.shape[:2]
    out: dict[str, Any] = {'size': [w, h]}
    t = spec['title']
    text = SL.title_text(img, t['rect'], ocr)
    is_title = SL.is_load_title(text, t.get('forbid', []))
    out['title'] = {'text': text, 'is_load': is_title}

    entries = {}
    hl = spec['highlight']
    for state, e in spec['entries'].items():
        band = e.get('band') or [e['rect'][2] - e['rect'][0], e['rect'][3] - e['rect'][1]]   # 카드는 rect, 옛 초기값은 band
        etext = SL.item_text(img, e['point'], band, ocr)
        px, py = e['point']
        bw, bh = band
        entries[state] = {
            'text': etext,
            'is_entry': SL.is_menu_entry(etext, e['text']),
            'is_neighbor': any(SL.is_menu_entry(etext, n) for n in e.get('neighbors', [])),
            'hl_frac': round(SL.hsv_frac(img, [px - bw / 2, py - bh / 2, px + bw / 2, py + bh / 2],
                                         hl['hsv_lo'], hl['hsv_hi']), 4),
        }
    out['entries'] = entries

    out['rows'] = []
    out['find'] = None
    out['highlight'] = None
    if is_title or all_rows:
        lst = spec['list']
        words = ocr.read_words(SL.crop(img, lst['rect']), psm=psm)
        rows = SL.parse_rows(words, lst['rect'], img.shape, name_pattern, spec['time_regex'])
        out['rows'] = [row_dict(r) for r in rows]
        hrow = SL.highlighted_row(img, rows, {'rect': lst['rect'], 'row_h': lst['row_h'], 'hsv_lo': hl['hsv_lo'],
                                              'hsv_hi': hl['hsv_hi'], 'min_frac': hl['min_frac'],
                                              'y_offset': hl.get('y_offset', lst.get('y_offset', 0.0))})
        out['highlight'] = row_dict(hrow)
        if target is not None:
            status, row = SL.find_save(rows, target[0], target[1], spec['min_conf'])
            out['find'] = {'status': status, 'row': row_dict(row),
                           'highlighted_is_target': bool(row is not None and hrow is not None and hrow == row)}
    return out


def summarize(results: list[dict], y_tol: float) -> dict:
    """프레임별 결과를 모아 재생 통과 기준에 쓰는 수치로."""
    n = len(results)
    status = Counter(r['find']['status'] for r in results if r.get('find'))
    best = run = 0
    prev_y = None
    for r in results:
        f = r.get('find')
        row = f['row'] if f and f['status'] == 'unique' else None
        if row is not None and (prev_y is None or abs(row['y'] - prev_y) <= y_tol):
            run += 1
        elif row is not None:
            run = 1
        else:
            run = 0
        prev_y = row['y'] if row is not None else None
        best = max(best, run)
    return {
        'frames': n,
        'title_positive': sum(r['title']['is_load'] for r in results),
        'entry_positive': {s: sum(r['entries'][s]['is_entry'] for r in results) for s in
                           (results[0]['entries'] if results else {})},
        'neighbor_positive': {s: sum(r['entries'][s]['is_neighbor'] for r in results) for s in
                              (results[0]['entries'] if results else {})},
        'find_status': dict(status),
        'highlight_is_target': sum(1 for r in results if r.get('find') and r['find']['highlighted_is_target']),
        'longest_unique_run_same_y': best,
    }


def print_table(results: list[dict]) -> None:
    print(f"{'frame':>7} {'title':<18} {'T':1} {'pause':<12} {'main':<12} {'rows':>4} {'find':<10} highlighted")
    for r in results:
        ent = r['entries']

        def cell(state):
            e = ent.get(state)
            return '' if e is None else f"{e['text'][:9]}{'*' if e['is_entry'] else ''}"

        find = r['find']['status'] if r.get('find') else '-'
        hl = r['highlight']
        print(f"{r['frame_id']:>7} {r['title']['text'][:18]:<18} {'Y' if r['title']['is_load'] else '.':1} "
              f"{cell('pause_menu'):<12} {cell('main_menu'):<12} {len(r['rows']):>4} {find:<10} "
              f"{(hl['name'] + ' ' + str(hl['when'])) if hl else '-'}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--frames', required=True)
    ap.add_argument('--range', nargs=2, type=int, required=True, metavar=('START', 'END'))
    ap.add_argument('--name')
    ap.add_argument('--when')
    ap.add_argument('--out', required=True)
    ap.add_argument('--spec')
    ap.add_argument('--name-pattern', default=DEFAULT_NAME_PATTERN)
    ap.add_argument('--min-conf', type=float)
    ap.add_argument('--step', type=int, default=1)
    ap.add_argument('--psm', type=int, default=6)
    ap.add_argument('--exe')
    ap.add_argument('--timeout', type=float, default=10.0)
    ap.add_argument('--no-preprocess', action='store_true')
    ap.add_argument('--all-rows', action='store_true')
    args = ap.parse_args(argv)

    if (args.name is None) != (args.when is None):
        ap.error('--name과 --when은 함께 주거나 함께 생략한다')
    target = None
    if args.name is not None:
        try:
            target = (args.name, SL.parse_cli_when(args.when))
        except ValueError as ex:
            ap.error(str(ex))
    spec = load_spec(args.spec)
    if args.min_conf is not None:
        spec['min_conf'] = args.min_conf

    start, end = args.range
    frames = list_frames(args.frames, start, end)[::max(1, args.step)]
    if not frames:
        ap.error(f'프레임이 없다: {args.frames} range {start}..{end}')
    # psm 7: 제목·메뉴 칸은 한 줄. 목록은 read_words(psm=args.psm). 게임 글자는 어두운 바탕이라 기본은 prepare()를 거친다.
    ocr = TesseractOcr(exe=args.exe, psm=7, timeout_s=args.timeout, preprocess=not args.no_preprocess)

    results = []
    for fid, path in frames:
        img = np.array(Image.open(path).convert('RGB'))
        res = analyze(img, spec, ocr, name_pattern=args.name_pattern, psm=args.psm, all_rows=args.all_rows,
                      target=target)
        res.update({'frame_id': fid, 'file': path.name})
        results.append(res)
    print_table(results)

    summary = summarize(results, spec['y_tol'])
    summary['ocr_errors'] = ocr.errors
    doc = {'args': {'frames': args.frames, 'range': [start, end], 'step': args.step, 'name': args.name,
                    'when': list(target[1]) if target else None, 'name_pattern': args.name_pattern,
                    'psm': args.psm, 'preprocess': not args.no_preprocess},
           'spec': spec, 'frames': results, 'summary': summary}
    dest = Path(args.out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False), flush=True)
    print(dest, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
