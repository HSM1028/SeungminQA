"""SeungminQA arena oracle. Unity 시험장이 쓴 정답 JSONL 로그를 읽어 에피소드 지표를 계산한다.
에이전트는 이 로그를 읽지 않는다. 이 모듈만 읽는다. 표준 라이브러리만 사용."""
import argparse
import json
import math
import sys
from pathlib import Path

HEADER_KEYS = ('seed', 'bugs', 'map_hash', 'rooms', 'optimal_length', 'qpc_freq')
TAIL_KEY = '_truncated_tail'  # load()가 header에 심는 표식: 잘린 마지막 줄을 무시했음

def load(path):
    """(header, poses, events) 반환. 마지막 줄이 잘렸으면(크래시) 무시하고 header[TAIL_KEY]=True."""
    try: lines = Path(path).read_text(encoding='utf-8').splitlines()
    except (OSError, UnicodeDecodeError) as ex: raise ValueError(f'{path}: 파일을 읽을 수 없습니다 ({ex})')
    rows = [(n, s) for n, s in enumerate(lines, 1) if s.strip()]
    if not rows: raise ValueError(f'{path}: 파일이 비어 있습니다')
    last_n = rows[-1][0]
    header, poses, events, tail_cut, last_qpc = None, [], [], False, None
    for n, s in rows:
        try: obj = json.loads(s)
        except ValueError as ex:
            if n == last_n and n != rows[0][0]: tail_cut = True; continue  # 마지막 줄 잘림은 크래시로 본다
            raise ValueError(f'{n}번째 줄이 올바른 JSON이 아닙니다: {ex}')
        if not isinstance(obj, dict): raise ValueError(f'{n}번째 줄이 JSON 객체가 아닙니다')
        if header is None:
            if obj.get('type') != 'header': raise ValueError('첫 줄이 header가 아닙니다')
            missing = [k for k in HEADER_KEYS if k not in obj]
            if missing: raise ValueError(f'header에 필수 키가 없습니다: {", ".join(missing)}')
            header = obj
            continue
        kind = obj.get('type')
        if kind == 'pose':
            for k in ('qpc', 't', 'pos'):
                if k not in obj: raise ValueError(f'{n}번째 줄 pose에 {k} 키가 없습니다')
            if last_qpc is not None and obj['qpc'] < last_qpc: raise ValueError(f'{n}번째 줄 pose의 qpc가 거꾸로 갑니다 ({last_qpc} -> {obj["qpc"]})')
            last_qpc = obj['qpc']
            poses.append(obj)
        elif kind == 'event':
            if 'name' not in obj: raise ValueError(f'{n}번째 줄 event에 name 키가 없습니다')
            events.append(obj)
    if tail_cut: header[TAIL_KEY] = True
    return header, poses, events

def _xz(a, b): return math.hypot(a[0] - b[0], a[2] - b[2])

def _first_t(events, name):
    ts = [e['t'] for e in events if e.get('name') == name and 't' in e]
    return min(ts) if ts else None

def _first_pose_t(poses, key):
    for p in poses:
        if (p.get('task') or {}).get(key): return p['t']
    return None

def _stuck_spans(poses, window_s, dist_m, complete_t):
    """각 pose에서 window_s 이전(그 이하 중 가장 늦은) pose와의 XZ 변위가 dist_m 미만이면 창 [기준 t, 현재 t]를 표시하고 겹치면 병합."""
    windows, j = [], 0
    for i, p in enumerate(poses):
        if (p.get('task') or {}).get('complete') or (complete_t is not None and p['t'] >= complete_t): break
        while j + 1 < i and poses[j + 1]['t'] <= p['t'] - window_s: j += 1
        if poses[j]['t'] > p['t'] - window_s: continue  # 기준이 될 과거 pose가 아직 없음
        if _xz(poses[j]['pos'], p['pos']) < dist_m: windows.append((j, i))
    spans = []
    for j, i in windows:
        s, e = poses[j]['t'], poses[i]['t']
        if spans and s <= spans[-1]['end_t']:
            spans[-1]['end_t'] = max(spans[-1]['end_t'], e)
            continue
        spans.append({'start_t': s, 'end_t': e, 'room': poses[j].get('room'), 'pos': poses[j]['pos']})
    return [s for s in spans if s['end_t'] - s['start_t'] >= window_s]

def header_clock(header):
    """로그 시계 종류. 'qpc_raw'는 에이전트의 time.perf_counter_ns()와 같은 눈금, 'stopwatch'는 프로세스 시작 기준(옛 로그는 clock이 없어 이쪽)."""
    return header.get('clock') or 'stopwatch'

def qpc_to_ns(qpc, header):
    """로그의 qpc 값을 나노초로 바꾼다(qpc × 1e9 ÷ qpc_freq). clock이 qpc_raw일 때만 에이전트 perf_counter_ns와 직접 비교할 수 있다."""
    freq = header['qpc_freq']
    if not isinstance(freq, (int, float)) or freq <= 0: raise ValueError(f'qpc_freq가 올바르지 않습니다: {freq!r}')
    if isinstance(qpc, int) and isinstance(freq, int): return qpc * 1_000_000_000 // freq
    return int(round(qpc * 1e9 / freq))

def _input_events(events):
    """input 사건을 {'t','qpc','key','down'} 또는 {'t','qpc','mouse'} 목록으로. detail에 없는 필드는 뺀다."""
    out = []
    for e in events:
        if e.get('name') != 'input': continue
        d = e.get('detail') or {}
        item = {k: e[k] for k in ('t', 'qpc') if k in e}
        item.update({k: d[k] for k in ('key', 'down', 'mouse') if k in d})
        out.append(item)
    return out

def score(header, poses, events, stuck_window_s=2.0, stuck_dist_m=0.2, include_inputs=False):
    """에피소드 지표 dict. poses는 qpc 순서(=시간 순서)로 들어온다고 본다. include_inputs면 input_events 목록도 넣는다."""
    t_on = _first_t(events, 'terminal_on')
    if t_on is None: t_on = _first_pose_t(poses, 'terminal_on')
    t_done = _first_t(events, 'task_complete')
    if t_done is None: t_done = _first_pose_t(poses, 'complete')
    completed = t_done is not None
    # 경로 길이는 완료 시각까지만 잰다. 완료 뒤 이동(예: 자동 주행의 B01 확인)은 SPL에 넣지 않는다.
    walked = [p for p in poses if t_done is None or p['t'] <= t_done]
    path = sum(_xz(a['pos'], b['pos']) for a, b in zip(walked, walked[1:]))
    optimal = float(header['optimal_length'])
    if not completed: spl = 0.0
    elif optimal <= 0: spl = 1.0
    else: spl = optimal / max(optimal, path)
    visited = sorted({p['room'] for p in poses if p.get('room') is not None})
    rooms = header['rooms']
    triggers = {}
    for e in events:
        if e.get('name') != 'bug_trigger': continue
        bug = (e.get('detail') or {}).get('bug')
        if bug is None: continue
        c = triggers.setdefault(bug, {'bug': bug, 'count': 0, 'first_t': None})
        c['count'] += 1
        t = e.get('t')  # t가 없는 사건은 횟수만 센다
        if t is not None and (c['first_t'] is None or t < c['first_t']): c['first_t'] = t
    enabled = list(header['bugs'])
    unplaced = {(e.get('detail') or {}).get('bug') for e in events if e.get('name') == 'bug_unplaced'}
    input_events = _input_events(events)
    event_qpcs = [e['qpc'] for e in events if isinstance(e.get('qpc'), (int, float))]
    result = {
        'seed': header['seed'], 'bugs': enabled, 'map_hash': header['map_hash'],
        'clock': header_clock(header), 'qpc_freq': header['qpc_freq'],
        'first_event_qpc': min(event_qpcs) if event_qpcs else None,
        'last_event_qpc': max(event_qpcs) if event_qpcs else None,
        'duration_s': poses[-1]['t'] - poses[0]['t'] if len(poses) >= 2 else 0,
        'terminal_on': t_on is not None, 'time_to_terminal_s': t_on,
        'completed': completed, 'time_to_complete_s': t_done,
        'path_length_m': path, 'optimal_length_m': optimal, 'spl': spl,
        'rooms_visited': visited, 'coverage': len(visited) / len(rooms) if rooms else 0.0,
        'bug_triggers': [triggers[b] for b in sorted(triggers)],
        'bugs_enabled': enabled, 'bugs_triggered': sorted(triggers),
        'bugs_unplaced': [b for b in enabled if b in unplaced],  # 시드에 자리가 없어 배치되지 않은 버그
        'bugs_not_encountered': [b for b in enabled if b not in triggers and b not in unplaced],
        'inputs': len(input_events),
        'stuck_spans': _stuck_spans(poses, stuck_window_s, stuck_dist_m, t_done),
        'truncated': bool(header.get(TAIL_KEY)) or not any(e.get('name') == 'session_end' for e in events),
    }
    if include_inputs: result['input_events'] = input_events
    return result

def main(argv=None):
    ap = argparse.ArgumentParser(prog='oracle_arena', description='arena 정답 로그 채점')
    ap.add_argument('truth', help='truth.jsonl 경로')
    ap.add_argument('--out', help='결과 JSON을 저장할 경로')
    ap.add_argument('--inputs', action='store_true', help='받은 입력 목록(input_events)도 출력')
    args = ap.parse_args(argv)
    try: result = score(*load(args.truth), include_inputs=args.inputs)
    except ValueError as ex:
        print(f'오류: {ex}', file=sys.stderr)
        return 2
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.out: Path(args.out).write_text(text + '\n', encoding='utf-8')
    return 0

if __name__ == '__main__':
    sys.exit(main())
