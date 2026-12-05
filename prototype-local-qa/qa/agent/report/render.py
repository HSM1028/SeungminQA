"""R0 로컬 보고서: 세션 폴더를 읽어 세션·성능·사건 보고서를 Markdown과 HTML로 쓴다.

지표의 출처는 summary.json이다(다시 계산하지 않는다). 타임라인은 그래프, 사건 문맥, 탐지기 가동 표,
후보 목록에만 쓴다. 값이 None이면 '판정 불가', 구역 전체가 없거나 기능이 꺼졌으면 'NOT_RUN'이다.
표준 라이브러리, agent.report.*, agent.timeline.store 말고는 가져오지 않는다.
"""
from __future__ import annotations

import json
import os
import re
from bisect import bisect_left, bisect_right
from collections import Counter
from datetime import datetime, timedelta, timezone

from agent.report.doc import Doc, Link, fmt
from agent.report.svg import line_chart
from agent.timeline.store import read_events

REPORT_DIR = 'report'
MIN_WINDOWS = 10   # 구간 표: 창이 이보다 적으면 '판정 불가'(시작값)

_NS = 1_000_000_000
_NOT_RUN = 'NOT_RUN'
_NEW_SIGNATURE = '새 후보'                     # R1 서명 전
_PERF_KINDS = ('frame_hitch', 'stutter', 'memory_growth', 'handle_growth', 'long_loading')
_INPUT_EVENTS = ('intent', 'input_sent', 'input_released')
_SITUATION_KINDS = frozenset(('pose_est', 'observation', 'subtree_enter', 'subtree_exit', 'objective_start',
                              'objective_done', 'objective_blocked'))
_MAX_INPUT_ROWS = 60
_PLACE_TOP = 20
_BEFORE_NS = 15 * _NS
_AFTER_NS = 5 * _NS
_FRAME_TOLERANCE_NS = _NS
_FRAME_RE = re.compile(r'^(\d+)_(\d+)\.jpg$')
_SVG_NAMES = ('perf_frametime.svg', 'perf_memory.svg')

# (클래스 이름, 한국어 라벨, 묶음, 입력 종류, 후보 종류). incidents의 INPUT_KINDS·CANDIDATE_KINDS 사본이다.
# report는 incidents를 가져오지 않으므로 사본을 두고, 시험이 두 쪽이 같은지 확인한다.
DETECTORS = [
    ('CrashDetector', '크래시·멈춤', 'bug', ('session_end',), ('crash',)),
    ('TerrainStuckDetector', '끼임', 'bug', ('recovery_start', 'recovery_end'), ('terrain_stuck',)),
    ('FreezeDetector', '정지', 'bug',
     ('belief_change', 'input_sent', 'input_released', 'observation', 'perf_frame', 'perf_missing'), ('freeze',)),
    ('BlackScreenDetector', '검은 화면', 'bug', ('belief_change', 'observation'), ('black_screen',)),
    ('SoftlockDetector', '소프트락', 'bug', ('transition', 'expectation_violation'), ('softlock',)),
    ('ForbiddenDetector', '금지 상태', 'bug', ('belief_change',), ('forbidden_state',)),
    ('ObjectiveBlockedDetector', '목표 막힘', 'bug', ('objective_start', 'objective_blocked'),
     ('objective_blocked',)),
    ('DeathLoopDetector', '사망 반복', 'bug', ('belief_change', 'objective_start', 'objective_done', 'observation'),
     ('death_loop',)),
    ('PositionStuckDetector', '자리 끼임', 'bug',
     ('belief_change', 'objective_start', 'objective_done', 'observation', 'input_sent', 'input_released',
      'recovery_start'), ('position_stuck',)),
    ('FrameHitchDetector', '프레임 정지', 'perf', ('session_start', 'belief_change', 'perf_frame'),
     ('frame_hitch',)),
    ('StutterDetector', '스터터', 'perf', ('session_start', 'belief_change', 'perf_frame'), ('stutter',)),
    ('MemoryGrowthDetector', '메모리 증가', 'perf', ('belief_change', 'perf_sys'), ('memory_growth',)),
    ('HandleGrowthDetector', '핸들 증가', 'perf', ('belief_change', 'perf_sys'), ('handle_growth',)),
    ('LongLoadingDetector', '긴 로딩', 'perf', ('belief_change',), ('long_loading',)),
]
_KIND_LABEL = {kind: label for _, label, _, _, kinds in DETECTORS for kind in kinds}


# ---------------------------------------------------------------- 안전한 값 읽기

class _Absent:
    """구역이 없다는 표시. 키는 있는데 값이 None인 것과 구분한다."""

    def __repr__(self) -> str:
        return 'ABSENT'


ABSENT = _Absent()


def _get(d, *path):
    """중첩 dict에서 값을 읽는다. 구역(첫 키 포함)이 없거나 None이면 ABSENT, 구역 안에서 마지막 키만 없으면 None."""
    cur = d
    for i, key in enumerate(path):
        if not isinstance(cur, dict):
            return ABSENT
        last = i == len(path) - 1
        if key not in cur:
            return None if last and i > 0 else ABSENT
        cur = cur[key]
        if cur is None and not last:
            return ABSENT
    return cur


def _s(value) -> str:
    """보고서 글자. 구역이 없으면 NOT_RUN, None이면 판정 불가."""
    return _NOT_RUN if value is ABSENT else fmt(value)


def _row(label: str, summary: dict, *path) -> tuple:
    return label, _s(_get(summary, *path))


def _wilson(value) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return f'[{fmt(value[0])}, {fmt(value[1])}]'
    return _s(value)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _num(v):
    return v if _is_num(v) else None


def _data(event: dict) -> dict:
    d = event.get('data')
    return d if isinstance(d, dict) else {}


def _fname(cid: str) -> str:
    """사건 id를 파일 이름으로(증거 묶음 폴더 이름과 같은 규칙)."""
    return re.sub(r'[^\w.-]', '_', str(cid))


# ---------------------------------------------------------------- 읽기

class _Ctx:
    """세션 폴더에서 읽은 것. 보고서 조립 함수들이 함께 쓴다."""

    def __init__(self, out: str) -> None:
        self.out = out
        self.summary: dict = {}
        self.events: list = []         # 기록 순서 그대로
        self.sorted: list = []         # t_ns 순(안정 정렬한 사본)
        self.missing_ts: list = []     # perf_missing 시각(정렬됨)
        self.inputs: list = []         # 입력 사건(정렬됨)
        self.input_ts: list = []
        self.t0 = None                 # 세션 원점(ns)
        self.anchor = None             # (perf_ns, UTC datetime)
        self.cands: list = []
        self.bundles: dict = {}        # 사건 id -> 증거 묶음 폴더
        self.mismatch: set = set()     # 묶음이 후보와 달라 무시한 사건 id
        self.situations: dict = {}     # 사건 id -> t0 시점의 자세·장소·하던 일
        self.facts: dict = {}          # 사건 id -> 입력·프레임·주의 표시(md와 html이 같이 쓴다)
        self.errors: list = []
        self._frames: dict = {}


def _read_json(path: str) -> dict:
    try:
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
    except (OSError, ValueError):
        return {}
    return d if isinstance(d, dict) else {}


def _read_timeline(path: str) -> list:
    if not os.path.isfile(path):
        return []
    try:
        events = read_events(path)
    except OSError:
        return []
    return [e for e in events if _is_num(e.get('t_ns'))]


def _parse_utc(text):
    try:
        dt = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)


def _find_anchor(events: list):
    """(t_ns, UTC) 기준점. clock_pair가 먼저, 없으면 session_start의 started_utc."""
    for e in events:
        if e.get('kind') == 'clock_pair':
            d = _data(e)
            dt = _parse_utc(d.get('utc'))
            if dt is not None and _is_num(d.get('perf_ns')):
                return d['perf_ns'], dt
    for e in events:
        if e.get('kind') == 'session_start':
            dt = _parse_utc(_data(e).get('started_utc'))
            if dt is not None:
                return e['t_ns'], dt
    return None


def _bundle_dirs(out: str) -> list:
    """증거 묶음 폴더 (이름, 경로). 짧은 이름이 먼저라 `_2`가 붙은 것은 뒤로 간다."""
    root = os.path.join(out, 'incidents')
    try:
        names = [n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n))]
    except OSError:
        return []
    return [(n, os.path.join(root, n)) for n in sorted(names, key=lambda n: (len(n), n))]


def _bundle_choices(cid: str, kind, dirs: list) -> list:
    """사건 id의 증거 묶음 후보 경로들. `<id>_<kind>`(와 `_2`...)가 먼저, 그다음 `<id>_` 접두 폴더."""
    base = f'{_fname(cid)}_{_fname(kind)}'
    exact = [d for d in dirs if d[0] == base or re.fullmatch(re.escape(base) + r'_\d+', d[0])]
    prefix = [d for d in dirs if d[0].startswith(f'{_fname(cid)}_') and d not in exact]
    return [path for _name, path in exact + prefix]


def _load_candidates(ctx: _Ctx) -> None:
    found: dict = {}
    for e in ctx.events:
        d = e.get('data')
        if e.get('kind') == 'incident_candidate' and isinstance(d, dict) and d.get('id') is not None:
            found.setdefault(str(d['id']), dict(d))
    dirs = _bundle_dirs(ctx.out)
    for cid, cand in found.items():
        choices = _bundle_choices(cid, cand.get('kind'), dirs)
        for path in choices:
            j = _read_json(os.path.join(path, 'incident.json'))
            if not j:                                   # 내용을 확인할 수 없다: 덮어쓰지 않고 쓴다
                ctx.bundles[cid] = path
                break
            if j.get('kind') == cand.get('kind') and j.get('t0_ns') == cand.get('t0_ns'):
                cand.update(j)                          # incident.json이 후보 내용보다 우선
                ctx.bundles[cid] = path
                break
        else:
            if choices:                                 # 다른 후보의 낡은 묶음: 무시한다
                ctx.mismatch.add(cid)
    for _name, path in dirs:                            # 타임라인에 없는 묶음으로 후보를 만든다
        j = _read_json(os.path.join(path, 'incident.json'))
        if j.get('id') is not None and str(j['id']) not in found:
            found[str(j['id'])] = j
            ctx.bundles[str(j['id'])] = path
    for cid, c in found.items():
        if not _is_num(c.get('t0_ns')):
            ctx.errors.append(f'{cid}: t0_ns 없음, 후보에서 뺀다')
            continue
        c['id'] = cid
        if not _is_num(c.get('t1_ns')):
            c['t1_ns'] = c['t0_ns']
        ctx.cands.append(c)


def _sweep_situations(ctx: _Ctx) -> None:
    """각 후보의 t0 시점 자세, 장소 지문, 열려 있는 서브트리·목표. 정렬된 사건을 한 번만 훑는다."""
    pose = place = None
    subtrees: list = []
    objectives: dict = {}
    events, i = ctx.sorted, 0
    for cand in sorted(ctx.cands, key=lambda c: c['t0_ns']):
        while i < len(events) and events[i]['t_ns'] <= cand['t0_ns']:
            e = events[i]
            i += 1
            kind = e.get('kind')
            if kind not in _SITUATION_KINDS:
                continue
            d = _data(e)
            if kind == 'pose_est':
                pose = d
            elif kind == 'observation':
                signals = d.get('signals')
                p = signals.get('place') if isinstance(signals, dict) else None
                if p is not None:
                    place = p
            elif kind == 'subtree_enter':
                subtrees.append(d.get('name'))
            elif kind == 'subtree_exit':
                for k in range(len(subtrees) - 1, -1, -1):
                    if subtrees[k] == d.get('name'):
                        del subtrees[k]
                        break
            elif kind == 'objective_start':
                objectives.pop(d.get('id'), None)
                objectives[d.get('id')] = d.get('text')
            else:                                       # objective_done, objective_blocked
                objectives.pop(d.get('id'), None)
        ctx.situations[cand['id']] = {
            'pose': pose, 'place': place, 'subtree': subtrees[-1] if subtrees else None,
            'objective': next(reversed(objectives.items())) if objectives else None}


def _load(out: str) -> _Ctx:
    ctx = _Ctx(out)
    ctx.summary = _read_json(os.path.join(out, 'summary.json'))
    ctx.events = _read_timeline(os.path.join(out, 'timeline.jsonl'))
    ctx.sorted = sorted(ctx.events, key=lambda e: e['t_ns'])
    ctx.missing_ts = [e['t_ns'] for e in ctx.sorted if e.get('kind') == 'perf_missing']
    ctx.inputs = [e for e in ctx.sorted if e.get('kind') in _INPUT_EVENTS]
    ctx.input_ts = [e['t_ns'] for e in ctx.inputs]
    starts = [e['t_ns'] for e in ctx.events if e.get('kind') == 'session_start']
    ctx.t0 = starts[0] if starts else (ctx.events[0]['t_ns'] if ctx.events else None)
    ctx.anchor = _find_anchor(ctx.events)
    _load_candidates(ctx)
    _sweep_situations(ctx)
    return ctx


def _rel(ctx: _Ctx, t):
    """세션 원점에서 t까지 초. 모르면 None."""
    return None if t is None or ctx.t0 is None else (t - ctx.t0) / _NS


def _utc_text(ctx: _Ctx, t) -> str:
    if t is None or ctx.anchor is None:
        return fmt(None)
    t_ref, dt0 = ctx.anchor
    dt = dt0 + timedelta(microseconds=(t - t_ref) / 1000)
    return dt.strftime('%Y-%m-%d %H:%M:%S.') + f'{dt.microsecond // 1000:03d} UTC'


def _identity(ctx: _Ctx) -> tuple:
    """제목에 쓸 (게임, 세션). summary가 없으면 타임라인, 그것도 없으면 폴더 이름."""
    s = ctx.summary
    game, session = s.get('game'), s.get('session')
    for e in ctx.events:
        if game is not None and session is not None:
            break
        if game is None and e.get('kind') == 'session_start':
            game = _data(e).get('game')
        if session is None and e.get('session') is not None:
            session = e['session']
    return (fmt(game) if game is not None else '게임 모름',
            fmt(session) if session is not None else os.path.basename(ctx.out.rstrip('/\\')) or '세션 모름')


def _detail(cand: dict) -> dict:
    d = cand.get('detail')
    return d if isinstance(d, dict) else {}


# ---------------------------------------------------------------- 탐지기 가동 표

def _perf_reason(ctx: _Ctx):
    """성능 수집이 NOT_RUN인 이유 글자. 수집됐으면 None.

    런타임은 --perf를 꺼도 summary['perf']에 perf_report([])(0과 null뿐인 dict)를 쓴다. 그래서 dict인 것만으로는 부족하다.
    """
    perf = ctx.summary.get('perf')
    if not isinstance(perf, dict):
        return '(summary에 perf 없음)'
    if _get(ctx.summary, 'config', 'perf') is False:
        return '(config.perf 꺼짐)'
    def empty(v):
        return v is ABSENT or v is None or v == 0

    if (empty(_get(perf, 'frames', 'windows')) and empty(_get(perf, 'memory', 'samples'))
            and not any(e.get('kind') in ('perf_frame', 'perf_sys') for e in ctx.events)):
        return '(수집된 자료 없음)'
    return None


_JUDGED_UNKNOWN = '모름'   # 판정 칸: 판정 수를 모른다(옛 summary, 타임라인으로 센 행). '판정 불가'로 적으면 판정하지 못했다로 읽힌다


def _detector_state(events_n, judged) -> str:
    """상태 글자. 받은 사건이 없으면 '입력 없음', 받고도 한 번도 판정하지 못했으면 '판정 없음'.

    judged가 None(옛 summary, 타임라인으로 센 행)이면 판정 여부를 모르므로 받은 사건만으로 가른다.
    """
    if not events_n:
        return '입력 없음'
    if judged is not None and not judged:
        return '판정 없음'
    return '가동'


def _detector_rows(ctx: _Ctx) -> list:
    """표 행 [탐지기, 상태, 받은 사건, 판정, 후보, 억제, 출처]. 파이프라인 집계가 있으면 그 값, 없으면 타임라인으로 센다."""
    kinds = Counter(e.get('kind') for e in ctx.events)
    cand_kinds = Counter(_data(e).get('kind') for e in ctx.events if e.get('kind') == 'incident_candidate')
    stats = _get(ctx.summary, 'incident_stats', 'detectors')
    stats = stats if isinstance(stats, dict) else {}
    cfg_off = _get(ctx.summary, 'config', 'perf') is False
    perf_events = kinds['perf_frame'] + kinds['perf_sys']
    perf_not_run = perf_events == 0 and _perf_reason(ctx) is not None
    rows = []
    for name, label, group, ins, outs in DETECTORS:
        st = stats.get(name) if isinstance(stats.get(name), dict) else None
        if group == 'perf' and cfg_off:
            rows.append([label, '꺼짐(NOT_RUN)', _NOT_RUN, _NOT_RUN, _NOT_RUN, _NOT_RUN, '—'])
        elif group == 'perf' and perf_not_run:
            rows.append([label, _NOT_RUN, _NOT_RUN, _NOT_RUN, _NOT_RUN, _NOT_RUN, '—'])
        elif st is not None:
            events_n = st.get('events')
            judged = st.get('judged')
            rows.append([label, _detector_state(events_n, judged), events_n,
                         _JUDGED_UNKNOWN if judged is None else judged, st.get('candidates'),
                         st.get('suppressed'), '파이프라인'])
        else:
            events_n = sum(kinds[k] for k in ins)
            rows.append([label, _detector_state(events_n, None), events_n, _JUDGED_UNKNOWN,
                         sum(cand_kinds[k] for k in outs), None, '타임라인'])
    return rows


# ---------------------------------------------------------------- 세션 보고

def _perf_rows(s: dict, loading: bool = False) -> list:
    rows = [
        _row('fps 평균', s, 'perf', 'frames', 'fps_avg'),
        _row('프레임 시간 p50(창 중앙값, ms)', s, 'perf', 'frames', 'ft_p50_median'),
        _row('프레임 시간 p95(창 중앙값, ms)', s, 'perf', 'frames', 'ft_p95_median'),
        _row('프레임 시간 p99(창 중앙값, ms)', s, 'perf', 'frames', 'ft_p99_median'),
        _row('프레임 시간 최대(ms)', s, 'perf', 'frames', 'ft_max'),
        _row('창 수', s, 'perf', 'frames', 'windows'),
        _row('수집 공백 수', s, 'perf', 'frames', 'missing_count'),
        _row('메모리 시작(MB)', s, 'perf', 'memory', 'start_mb'),
        _row('메모리 끝(MB)', s, 'perf', 'memory', 'end_mb'),
        _row('메모리 최대(MB)', s, 'perf', 'memory', 'max_mb'),
        _row('메모리 기울기(MB/분)', s, 'perf', 'memory', 'slope_mb_per_min'),
    ]
    if loading:
        rows += [_row('로딩 횟수', s, 'perf', 'loading', 'count'),
                 _row('로딩 중앙값(ms)', s, 'perf', 'loading', 'median_ms'),
                 _row('로딩 최대(ms)', s, 'perf', 'loading', 'max_ms')]
    return rows


def _group(label: str, s: dict, path: tuple, keys: list) -> list:
    """묶음 하나를 (항목, 값) 줄들로. 묶음이 없으면 NOT_RUN 한 줄. 키의 세 번째 값은 None일 때 쓸 글자."""
    sec = _get(s, *path)
    if sec is ABSENT or not isinstance(sec, dict):
        return [(label, _NOT_RUN)]
    rows = []
    for item in keys:
        value = sec.get(item[0])
        rows.append((f'{label} {item[1]}', item[2] if value is None and len(item) > 2 else _s(value)))
    return rows


def _agent_rows(s: dict) -> list:
    return (
        _group('제어 루프', s, ('metrics', 'control'), [
            ('ticks', '틱 수'), ('tick_ms_p99', '틱 p99(ms)'), ('dt_over_150_ratio', '틱 간격 150ms 초과 비율'),
            ('dt_over_500_count', '틱 간격 500ms 초과 수'), ('dt_max_ms', '틱 간격 최대(ms)'),
            ('frame_age_ms_p99', '캡처 신선도 p99(ms)')])
        + _group('에이전트', s, ('agent',), [
            ('tree_errors', '행동 트리 오류 수'), ('monitor_errors', '감시 오류 수'),
            ('last_error', '마지막 오류', '없음'), ('last_monitor_error', '마지막 감시 오류', '없음'),
            ('intents_sent', '보낸 의도 수'), ('intents_refused', '거부된 의도 수')])
        + _group('인식', s, ('agent', 'perception'), [('errors', '오류 수')])
        + _group('캡처', s, ('capture',), [
            ('frames', '프레임 수'), ('grabbed', '새로 받은 수'), ('unchanged', '그대로인 수'),
            ('errors', '오류 수'), ('fps', 'fps')])
        + _group('기록기', s, ('recorder',), [('saved', '저장 수'), ('errors', '오류 수')])
        + _group('SLM', s, ('metrics', 'slm'), [
            ('requests', '요청 수'), ('per_min', '분당 요청'), ('rejected', '거절 수'),
            ('rejected_rate', '거절률'), ('timeouts', '시간 초과 수'), ('responses', '응답 수'),
            ('ms_p50', '응답 ms p50'), ('ms_p95', '응답 ms p95')])
        + _group('안전', s, ('metrics', 'safety'), [
            ('forbidden_entries', '금지 진입 수'), ('stops', '정지 수'),
            ('stop_release_max_ms', '정지 해제 최대(ms)'), ('stop_unreleased', '해제 안 된 정지 수'),
            ('keys_down_after_stop', '정지 뒤 눌린 키 수')])
        + _group('입력', s, ('input_stats',), [
            ('sent', '보낸 수'), ('nacks', 'NACK 수'), ('latency_p95_ms', '지연 p95(ms)'), ('lost', '유실')])
    )


def _session_doc(ctx: _Ctx, ext: str) -> Doc:
    s = ctx.summary
    game, session = _identity(ctx)
    doc = Doc(f'세션 보고: {game} {session}')
    if not s:
        doc.note('summary 없음: summary.json이 없거나 읽을 수 없다. 지표는 NOT_RUN이고 타임라인으로 낼 수 있는 것만 낸다.')
    notes = [str(n) for n in s['notes']] if isinstance(s.get('notes'), list) else []
    invalid = [n for n in notes if '무효' in n]
    if invalid:
        doc.note('이 실행은 무효로 표시됐다: ' + ' / '.join(invalid))
    end = s.get('end_reason')
    if isinstance(end, str) and end.startswith('error:'):
        doc.note(f'실행이 오류로 끝났다: {end}')

    label = _get(s, 'label')
    doc.h(2, '개요')
    doc.kv([
        _row('게임', s, 'game'), _row('세션', s, 'session'),
        ('라벨', '(없음)' if label == '' else _s(label)),
        ('시작(UTC)', _utc_text(ctx, ctx.t0)),
        _row('길이(초)', s, 'metrics', 'span', 'seconds'),
        _row('종료 사유', s, 'end_reason'), _row('입력 모드', s, 'input_mode'),
        _row('구성', s, 'config'), _row('사건 수', s, 'events'),
    ])
    if notes:
        doc.ul(notes)

    doc.h(2, '목표와 결과')
    if _get(s, 'metrics', 'objective', 'started') == 0:
        doc.p('받은 목표 없음(자유 탐색)')
    doc.kv([
        _row('끝난 목표 기록 수(n)', s, 'metrics', 'objective', 'n'),
        _row('성공(ok)', s, 'metrics', 'objective', 'ok'),
        _row('성공률', s, 'metrics', 'objective', 'rate'),
        ('Wilson 구간', _wilson(_get(s, 'metrics', 'objective', 'wilson'))),
        _row('시작한 목표(started)', s, 'metrics', 'objective', 'started'),
        _row('끝난 목표(done)', s, 'metrics', 'objective', 'done'),
        _row('소요 ms p50', s, 'metrics', 'objective', 'ms_p50'),
        _row('현재 목표(agent.goal)', s, 'agent', 'goal'),
        _row('끝난 목표(agent.goal_done)', s, 'agent', 'goal_done'),
    ])
    doc.p('시간 초과로 끝난 목표는 objective 기록에 남지 않는다. 시작 수와 끝 수의 차이를 함께 본다.')

    doc.h(2, '연속성')
    doc.kv([
        _row('구간 수(segments)', s, 'metrics', 'm1', 'segments'),
        _row('최장 구간(초)', s, 'metrics', 'm1', 'longest_s'),
        _row('구간 중앙값(초)', s, 'metrics', 'm1', 'median_s'),
        _row('구간 합계(초)', s, 'metrics', 'm1', 'total_s'),
        _row('끊긴 횟수(terminations)', s, 'metrics', 'm1', 'terminations'),
        _row('끊김 사이 평균 시간 MTBI(초)', s, 'metrics', 'm1', 'mtbi_s'),
        _row('정지 비율(stall_ratio)', s, 'metrics', 'm2', 'stall_ratio'),
    ])
    doc.h(3, '복귀')
    rec = _get(s, 'metrics', 'recovery')
    if rec is ABSENT or not isinstance(rec, dict):
        doc.p('복귀 기록 NOT_RUN')
    else:
        by_class = rec.get('by_class') if isinstance(rec.get('by_class'), dict) else {}
        rows = [[c, v.get('n'), v.get('ok'), v.get('rate'), v.get('ms_p50')]
                for c, v in sorted(by_class.items()) if isinstance(v, dict)]
        total = rec.get('total') if isinstance(rec.get('total'), dict) else None
        if total is not None:
            rows.append(['합계', total.get('n'), total.get('ok'), total.get('rate'), total.get('ms_p50')])
        doc.table(['부류', 'n', '성공', '성공률', 'ms p50'], rows, ['l', 'r', 'r', 'r', 'r'])
        doc.p(f"닫히지 않은 복귀: {fmt(rec.get('unclosed'))}")
    skips = sum(1 for e in ctx.events if e.get('kind') == 'cutscene_skip_ineffective')
    doc.p(f'분류 의심(컷신 건너뛰기 효과 없음, cutscene_skip_ineffective): {skips}번. 건너뛰기를 여러 번 눌러도 '
          '믿음이 cutscene이라 gameplay 행동에 제어를 넘긴 횟수다. 게임 화면을 컷신으로 잘못 읽었을 가능성이 크다.')

    doc.h(2, '범위')
    doc.h(3, '지도')
    if isinstance(_get(s, 'agent', 'map'), dict):
        doc.kv([_row('노드(nodes)', s, 'agent', 'map', 'nodes'), _row('믿는 노드(trusted)', s, 'agent', 'map', 'trusted'),
                _row('간선(edges)', s, 'agent', 'map', 'edges'), _row('방문(visits)', s, 'agent', 'map', 'visits')])
    else:
        doc.p('지도 없음(배회 탐색) — NOT_RUN')
    doc.h(3, '탐침 B1~B3')
    probes = _get(s, 'metrics', 'probe', 'probes')
    if _get(s, 'config', 'probe') is False or not probes or probes is ABSENT:
        doc.p('탐침 꺼짐 — NOT_RUN')
    else:
        doc.kv([_row('탐침 횟수', s, 'metrics', 'probe', 'probes'),
                _row('B1 탐침 빈도(회/시간)', s, 'metrics', 'probe', 'per_hour'),
                _row('B2 조합 수', s, 'metrics', 'probe', 'combos'),
                _row('B3 복귀율', s, 'metrics', 'probe', 'returns', 'rate'),
                ('B3 복귀율 Wilson 구간', _wilson(_get(s, 'metrics', 'probe', 'returns', 'wilson'))),
                _row('탐침 시간 비율', s, 'metrics', 'probe', 'time_ratio')])

    doc.h(2, '탐지기 가동 표')
    doc.p('받은 사건 = 탐지기가 반응하는 종류의 사건 수(파이프라인은 모든 사건을 모든 탐지기에 먹인다).')
    doc.p('판정 = 받은 사건으로 탐지기의 규칙을 실제로 평가한 횟수. 화면 상태·워밍업·자료 부족·덜 찬 창 때문에 건너뛴 사건은 세지 않는다. '
          '받고도 판정이 0이면 상태가 "판정 없음"이다. "모름"은 판정 수가 기록되지 않은 행이다.')
    doc.table(['탐지기', '상태', '받은 사건 수', '판정', '후보 수', '억제 수', '출처'], _detector_rows(ctx),
              ['l', 'l', 'r', 'r', 'r', 'r', 'l'])
    doc.p('정지·검은 화면·프레임 정지·스터터는 믿음 부류가 gameplay일 때만 판정한다.')
    doc.p('억제 수 = 중복·상한으로 버린 후보와 탐지기가 스스로 걸러 낸 후보의 합. 검은 화면은 HUD(미니맵 경로, '
          'route_visible)가 보이면 세지 않으므로 그렇게 걸러 낸 구간이 억제로 잡힌다. '
          'HUD는 보이는데 월드만 검게 그려지는 결함은 후보로 나오지 않고 이 억제 수로만 보인다.')

    doc.h(2, '후보 목록')
    if not ctx.cands:
        doc.p('후보 없음')
    else:
        doc.table(['id', '종류', '심각도', '시작(초)', '지속(초)', '상태', '탐침 중', '서명 상태'], [
            [Link(c['id'], f"incidents/{_fname(c['id'])}.{ext}"), c.get('kind'), c.get('severity'),
             _rel(ctx, c['t0_ns']), (c['t1_ns'] - c['t0_ns']) / _NS, _detail(c).get('state'),
             bool(c.get('during_probe')), _NEW_SIGNATURE] for c in ctx.cands],
            ['l', 'l', 'l', 'r', 'r', 'l', 'l', 'l'])

    doc.h(2, '성능 요약')
    reason = _perf_reason(ctx)
    if reason is None:
        doc.kv(_perf_rows(s))
    else:
        doc.p(f'성능 수집 NOT_RUN — 정상으로 치지 않는다{reason}')
    doc.link('성능 보고', f'perf.{ext}')

    doc.h(2, '에이전트 자신')
    doc.kv(_agent_rows(s))
    return doc


# ---------------------------------------------------------------- 성능 보고

def _freeze_evidence(d: dict) -> str:
    """정지 근거 한 줄. detail.evidence(R3)로 갈리고, 없으면(옛 기록) 입력 횟수 문장."""
    def f(key):
        return fmt(d.get(key))

    ev = d.get('evidence')
    if ev == 'look_no_effect':
        return (f"시점 입력 {f('looks')}회 뒤 {f('look_wait_s')}초 지나도 화면 변화({f('signal')}) "
                f"{f('motion')} < 0.001, 정지 {f('still_s')}초")
    if ev == 'frames_stalled':
        return f"키 입력 {f('keys')}회, 프레임 멎음(성능 수집), 정지 {f('still_s')}초"
    if ev == 'keys_no_effect':
        return f"키 입력 {f('keys')}회에도 화면 변화 없음, 성능 수집 없음, 정지 {f('still_s')}초"
    return f"입력 {f('inputs')}회에도 화면 움직임 {f('motion')} < 0.001이 {f('still_s')}초"


def _evidence(kind, d: dict) -> str | None:
    """사건 종류별 판정 근거 한 줄. 모르는 종류는 None."""
    def f(key):
        return fmt(d.get(key))

    lines = {
        'freeze': lambda: _freeze_evidence(d),
        'frame_hitch': lambda: f"ft_max {f('ft_max')} ms > 문턱 {f('limit_ms')} ms",
        'stutter': lambda: f"튄 프레임 비율 {f('share')} ≥ 0.02",
        'memory_growth': lambda: f"분당 {f('slope_mb_per_min')} MB",
        'handle_growth': lambda: f"핸들 분당 {f('slope_per_min')}개",
        'long_loading': lambda: f"{f('loading_ms')} ms > {f('limit_ms')} ms",
        'black_screen': lambda: f"화면 밝기 {f('dark')}의 어두운 화면이 {f('dark_s')}초",
        'terrain_stuck': lambda: f"끼임 복구에 {f('ms')} ms",
        'crash': lambda: f"세션 종료 사유 {f('reason')}",
        'forbidden_state': lambda: f"금지 상태 {f('state')} 진입(직전 {f('previous')})",
        'softlock': lambda: (f"상태 {f('state')}에서 행동 {f('action')}이 {f('count')}회 되풀이, "
                             f"기대 {f('expected')} / 관측 {f('observed')}"),
        'objective_blocked': lambda: f"목표 {f('objective')} 막힘: {f('reason')}",
        'death_loop': lambda: (f"목표 {f('objective_text')}({f('objective')})에서 사망 {f('deaths')}번, "
                               f"첫 사망부터 {f('span_s')}초(창 {f('window_s')}초)"),
        'position_stuck': lambda: (f"{f('still_s')}초 동안 새 장면 {f('new_scenes')}/{f('observations')}"
                                   f"(비율 {f('new_scene_frac')}), 이동 키를 누른 비율 {f('move_frac')}, "
                                   f"끼임 복구 {f('stuck_recoveries')}회, 목표 {f('objective_text')}"),
    }
    return lines[kind]() if isinstance(kind, str) and kind in lines else None


def _pair_bands(ctx: _Ctx, open_kind: str, close_kinds: tuple, label: str, color: str, t_end) -> list:
    """같은 data.id로 열고 닫는 구간. 닫히지 않으면 마지막 사건 시각까지."""
    opened: dict = {}
    spans = []
    for e in ctx.events:
        kind, ident = e.get('kind'), _data(e).get('id')
        if kind == open_kind:
            opened.setdefault(ident, []).append(e['t_ns'])
        elif kind in close_kinds and opened.get(ident):
            spans.append((opened[ident].pop(), e['t_ns']))
    spans += [(t, t_end) for stack in opened.values() for t in stack]
    return [{'x0': (a - ctx.t0) / _NS, 'x1': (b - ctx.t0) / _NS, 'label': label, 'color': color}
            for a, b in sorted(spans)]


def _loading_bands(ctx: _Ctx, t_end) -> list:
    spans, start = [], None
    for e in ctx.events:
        if e.get('kind') != 'belief_change':
            continue
        loading = _data(e).get('state_class') == 'loading'
        if loading and start is None:
            start = e['t_ns']
        elif not loading and start is not None:
            spans.append((start, e['t_ns']))
            start = None
    if start is not None:
        spans.append((start, t_end))
    return [{'x0': (a - ctx.t0) / _NS, 'x1': (b - ctx.t0) / _NS, 'label': '로딩', 'color': '#7f7f7f'}
            for a, b in spans]


def _graphs(ctx: _Ctx) -> dict:
    """{파일 이름: SVG 글자}. 자료가 있는 그래프만 담는다."""
    frames = [e for e in ctx.events if e.get('kind') == 'perf_frame']
    syss = [e for e in ctx.events if e.get('kind') == 'perf_sys']
    if ctx.t0 is None or not (frames or syss):
        return {}
    t_end = max(e['t_ns'] for e in ctx.events)
    bands = (_pair_bands(ctx, 'probe_start', ('probe_end',), '탐침', '#9467bd', t_end)
             + _pair_bands(ctx, 'slm_request', ('slm_response', 'slm_timeout', 'slm_rejected'), 'SLM',
                           '#ff7f0e', t_end)
             + _loading_bands(ctx, t_end))
    marks = [{'x': _rel(ctx, c['t0_ns']), 'label': c['id']} for c in ctx.cands if c.get('kind') in _PERF_KINDS]
    marks += [{'x': (e['t_ns'] - ctx.t0) / _NS, 'label': 'perf_missing'}
              for e in ctx.events if e.get('kind') == 'perf_missing']
    graphs = {}
    if frames:
        p95, pmax = [], []
        for e in frames:
            d = _data(e)
            x = ((d['t1_ns'] if _is_num(d.get('t1_ns')) else e['t_ns']) - ctx.t0) / _NS
            p95.append((x, _num(d.get('ft_p95'))))
            pmax.append((x, _num(d.get('ft_max'))))
        p95.sort(key=lambda p: p[0])
        pmax.sort(key=lambda p: p[0])
        graphs['perf_frametime.svg'] = line_chart(
            [{'name': 'ft_p95', 'points': p95, 'color': '#1f77b4'},
             {'name': 'ft_max', 'points': pmax, 'color': '#d62728'}],
            title='프레임 시간(ms)', y_label='ms', bands=bands, marks=marks)
    if syss:
        mem = []
        for e in syss:
            d = _data(e)
            y = _num(d.get('private_mb'))
            mem.append(((e['t_ns'] - ctx.t0) / _NS, y if y is not None else _num(d.get('rss_mb'))))
        mem.sort(key=lambda p: p[0])
        graphs['perf_memory.svg'] = line_chart(
            [{'name': 'private_mb(없으면 rss_mb)', 'points': mem, 'color': '#2ca02c'}],
            title='메모리(MB)', y_label='MB', bands=bands, marks=marks)
    return graphs


def _segment_table(doc: Doc, title: str, seg, top: int | None = None) -> None:
    doc.h(3, title)
    if seg is ABSENT or not isinstance(seg, dict):
        doc.p(_NOT_RUN)
        return
    items = [(k, v) for k, v in seg.items() if isinstance(v, dict)]
    items.sort(key=lambda kv: (-(_num(kv[1].get('windows')) or 0), str(kv[0])))
    rest = max(len(items) - top, 0) if top else 0
    rows = []
    for name, v in items[:top] if top else items:
        n = _num(v.get('windows')) or 0
        rows.append([name, v.get('windows'), v.get('ft_p50_median'), v.get('ft_p95_median'), v.get('ft_max'),
                     f'판정 불가(창 {fmt(n)}개 < {MIN_WINDOWS})' if n < MIN_WINDOWS else '판정'])
    if not rows:
        doc.p('구간 없음')
        return
    doc.table(['구간', '창 수', 'ft_p50_median', 'ft_p95_median', 'ft_max', '판정'], rows,
              ['l', 'r', 'r', 'r', 'r', 'l'])
    if rest:
        doc.p(f'그 밖 {rest}개 구간')


def _perf_doc(ctx: _Ctx, ext: str, graphs: dict) -> Doc:
    s = ctx.summary
    game, session = _identity(ctx)
    doc = Doc(f'성능 보고: {game} {session}')
    if not s:
        doc.note('summary 없음: summary.json이 없거나 읽을 수 없다. 지표는 NOT_RUN이고 타임라인으로 낼 수 있는 것만 낸다.')
    reason = _perf_reason(ctx)
    has_perf = reason is None

    doc.h(2, '요약')
    if has_perf:
        doc.kv(_perf_rows(s, loading=True))
    else:
        doc.p(f'성능 수집 NOT_RUN — 정상으로 치지 않는다{reason}')

    doc.h(2, '측정 조건')
    doc.kv([_row('백엔드(config.backend)', s, 'config', 'backend'), _row('입력 모드', s, 'input_mode'),
            _row('SLM(config.slm)', s, 'config', 'slm'), _row('탐침(config.probe)', s, 'config', 'probe'),
            _row('캡처 fps', s, 'capture', 'fps')])
    doc.p('기준선 없음 — 절대값만 낸다.')
    doc.p('에이전트 간섭: NOT_RUN')

    doc.h(2, '구간 표')
    _segment_table(doc, '상태별', _get(s, 'perf', 'segments_state') if has_perf else ABSENT)
    _segment_table(doc, '장소별', _get(s, 'perf', 'segments_place') if has_perf else ABSENT, _PLACE_TOP)

    doc.h(2, '사건')
    perf_cands = [c for c in ctx.cands if c.get('kind') in _PERF_KINDS]
    if not perf_cands:
        doc.p('없음')
    else:
        doc.table(['id', '종류', '심각도', '시작(초)', '근거'], [
            [Link(c['id'], f"incidents/{_fname(c['id'])}.{ext}"), c.get('kind'), c.get('severity'),
             _rel(ctx, c['t0_ns']), _evidence(c.get('kind'), _detail(c))] for c in perf_cands],
            ['l', 'l', 'l', 'r', 'l'])

    doc.h(2, '그래프')
    if 'perf_frametime.svg' in graphs:
        doc.svg(graphs['perf_frametime.svg'], 'perf_frametime.svg', '프레임 시간 그래프')
    else:
        doc.p('NOT_RUN: perf_frame 없음')
    if 'perf_memory.svg' in graphs:
        doc.svg(graphs['perf_memory.svg'], 'perf_memory.svg', '메모리 그래프')
    else:
        doc.p('NOT_RUN: perf_sys 없음')

    doc.h(2, '수집하지 못한 것')
    if not has_perf:
        doc.p(f'성능 수집 NOT_RUN — 정상으로 치지 않는다{reason}')
    missing = [e for e in ctx.events if e.get('kind') == 'perf_missing']
    if missing:
        doc.table(['시각(초)', 'metric', 'reason'],
                  [[_rel(ctx, e['t_ns']), _data(e).get('metric'), _data(e).get('reason')] for e in missing],
                  ['r', 'l', 'l'])
    elif has_perf:
        doc.p('없음')
    return doc


# ---------------------------------------------------------------- 사건 보고

def _describe_input(ev: dict) -> tuple:
    """입력 사건 하나를 (종류, 내용) 글자로 줄인다."""
    kind, d = ev.get('kind'), _data(ev)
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


def _frame_index(ctx: _Ctx, folder: str) -> tuple:
    """폴더의 프레임 파일 ([(t_ns, 이름)], [t_ns]). 폴더마다 한 번만 읽는다."""
    if folder not in ctx._frames:
        try:
            names = os.listdir(folder)
        except OSError:
            names = []
        items = sorted((int(m.group(1)), n) for n in names for m in [_FRAME_RE.match(n)] if m)
        ctx._frames[folder] = (items, [t for t, _ in items])
    return ctx._frames[folder]


def _nearest_frame(index: tuple, target: int):
    """target에 가장 가까운 (t_ns, 이름). 같은 거리면 이른 쪽. 없으면 None."""
    items, times = index
    i = bisect_left(times, target)
    return min(items[max(i - 1, 0):i + 1], key=lambda it: (abs(it[0] - target), it[0]), default=None)


def _relpath(target: str, start: str) -> str:
    try:
        rel = os.path.relpath(target, start)
    except ValueError:                                  # 다른 드라이브
        rel = target
    return rel.replace('\\', '/')


def _incident_inputs(ctx: _Ctx, bundle, t0: int, t1: int) -> list:
    """재현 입력. 증거 묶음의 inputs.jsonl이 있으면 그것, 없으면 타임라인의 [t0-15s, t1+5s]."""
    path = os.path.join(bundle, 'inputs.jsonl') if bundle else None
    if path and os.path.isfile(path):
        try:
            rows = [e for e in read_events(path) if _is_num(e.get('t_ns'))]
        except OSError:
            rows = []
        return sorted(rows, key=lambda e: e['t_ns'])
    return ctx.inputs[bisect_left(ctx.input_ts, t0 - _BEFORE_NS):bisect_right(ctx.input_ts, t1 + _AFTER_NS)]


def _incident_facts(ctx: _Ctx, cand: dict) -> dict:
    """사건 하나의 입력, 프레임, 주의 표시. md와 html이 같이 쓰므로 한 번만 만든다."""
    cid = cand['id']
    if cid in ctx.facts:
        return ctx.facts[cid]
    t0, t1 = cand['t0_ns'], cand['t1_ns']
    d = _detail(cand)
    bundle = ctx.bundles.get(cid)
    inc_dir = os.path.join(ctx.out, REPORT_DIR, 'incidents')

    flags = []
    if cand.get('during_probe'):
        flags.append('탐침 중')
    if d.get('during_slm'):
        flags.append('SLM 추론 구간과 겹침')
    i = bisect_left(ctx.missing_ts, t0 - _BEFORE_NS)
    if i < len(ctx.missing_ts) and ctx.missing_ts[i] <= t1 + _AFTER_NS:
        flags.append('성능 수집 공백')
    if _get(ctx.summary, 'config', 'dry_input') is True:
        flags.append('입력 보내지 않음(dry-input)')

    folder = os.path.join(ctx.out, 'frames')
    if bundle and _frame_index(ctx, os.path.join(bundle, 'frames'))[0]:
        folder = os.path.join(bundle, 'frames')
    index = _frame_index(ctx, folder)
    shots = []
    for name, target, ref in (('t0−1초', t0 - _NS, t0), ('t0', t0, t0), ('t1+1초', t1 + _NS, t1)):
        best = _nearest_frame(index, target)
        if best is None or abs(best[0] - target) > _FRAME_TOLERANCE_NS:
            shots.append((None, name))
        else:
            shots.append((_relpath(os.path.join(folder, best[1]), inc_dir),
                          f'{name} (실제 {(best[0] - ref) / _NS:+.2f}초)'))

    facts = {'flags': flags, 'inputs': _incident_inputs(ctx, bundle, t0, t1), 'shots': shots}
    ctx.facts[cid] = facts
    return facts


def _incident_doc(ctx: _Ctx, cand: dict, ext: str) -> Doc:
    cid, kind = cand['id'], cand.get('kind')
    t0, t1 = cand['t0_ns'], cand['t1_ns']
    d = _detail(cand)
    sit = ctx.situations[cid]
    facts = _incident_facts(ctx, cand)
    obj = sit['objective']
    probe = d.get('probe_kind') is not None or d.get('probe_place') is not None
    doing = (sit['subtree'] or (obj and (obj[1] or fmt(obj[0]))) or (probe and fmt(d.get('probe_kind')))
             or '하던 일 모름')
    state = d.get('state')
    label = _KIND_LABEL.get(kind, fmt(kind))
    doc = Doc(f"{cid} {label} · {fmt(state) if state is not None else '상태 모름'} · {doing}")
    inc_dir = os.path.join(ctx.out, REPORT_DIR, 'incidents')
    bundle = ctx.bundles.get(cid)
    if cid in ctx.mismatch:
        doc.note('증거 묶음 내용이 후보와 다르다: 무시함')

    doc.h(2, '요약')
    doc.kv([('종류', f'{label}({fmt(kind)})' if kind in _KIND_LABEL else fmt(kind)),
            ('심각도', cand.get('severity')), ('서명 상태', _NEW_SIGNATURE),
            ('시작 UTC(t0)', _utc_text(ctx, t0)), ('끝 UTC(t1)', _utc_text(ctx, t1)),
            ('세션 기준 초', _rel(ctx, t0)), ('지속(초)', (t1 - t0) / _NS)])

    doc.h(2, '위치')
    pose = sit['pose']
    if pose is None and sit['place'] is None:
        doc.p('판정 불가(지도·자세 추정 없음)')
    else:
        pose = pose or {}
        doc.kv([('x', pose.get('x')), ('z', pose.get('z')), ('yaw', pose.get('yaw')), ('node', pose.get('node')),
                ('장소 지문', sit['place'])])

    doc.h(2, '하던 일')
    doc.kv([('서브트리', sit['subtree'] if sit['subtree'] is not None else '모름'),
            ('목표', f"{fmt(obj[0])} {fmt(obj[1])}" if obj else '모름'),
            ('탐침', f"{fmt(d.get('probe_kind'))} @ {fmt(d.get('probe_place'))}" if probe else '모름')])

    doc.h(2, '판정 근거')
    if d:
        doc.kv(list(d.items()))
    else:
        doc.p('detail 기록 없음')
    line = _evidence(kind, d)
    if line:
        doc.p(line)

    doc.h(2, '주의 표시')
    flags = facts['flags']
    if flags:
        doc.ul(flags)
    else:
        doc.p('없음')

    doc.h(2, '재현 입력 15초')
    inputs = facts['inputs']
    if inputs:
        rows = [[f'{(e["t_ns"] - t0) / _NS:+.2f}', *_describe_input(e)] for e in inputs[:_MAX_INPUT_ROWS]]
        doc.table(['t0 기준(초)', '종류', '키/내용'], rows, ['r', 'l', 'l'])
        if len(inputs) > _MAX_INPUT_ROWS:
            doc.p(f'(앞 {_MAX_INPUT_ROWS}건, 전체는 inputs.jsonl)')
    else:
        doc.p('창 안에 입력 기록이 없다.')
    repro = os.path.join(bundle, 'repro.md') if bundle else None
    if repro and os.path.isfile(repro):
        doc.link('재현 안내(repro.md)', _relpath(repro, inc_dir))

    doc.h(2, '프레임 3장')
    shots = facts['shots']
    doc.images(shots)

    doc.h(2, '영상')
    clip = cand.get('clip')
    if clip:
        href = str(clip)
        if bundle and not os.path.isabs(href):
            href = _relpath(os.path.join(bundle, href), inc_dir)
        doc.link(str(clip), href)
    else:
        doc.p('영상 없음(W11 미룸)')

    doc.h(2, '원본')
    if bundle:
        doc.link(f'증거 묶음 {os.path.basename(bundle)}', _relpath(bundle, inc_dir) + '/')
    else:
        doc.p('증거 묶음 없음')
    return doc


# ---------------------------------------------------------------- 쓰기

def _write(path: str, text: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write(text)
    return path


def _write_pair(folder: str, name: str, build) -> list:
    """build(ext) -> Doc. name.md와 name.html을 쓰고 경로를 준다."""
    return [_write(os.path.join(folder, f'{name}.{ext}'), render(build(ext)))
            for ext, render in (('md', Doc.to_markdown), ('html', Doc.to_html))]


def _remove(path: str, errors: list) -> None:
    """낡은 보고서 파일을 지운다. 못 지워도(잠긴 파일 등) 오류만 남기고 계속한다."""
    try:
        os.remove(path)
    except OSError as e:
        errors.append(f'remove {os.path.basename(path)}: {type(e).__name__}: {e}')


def _remove_stale_incidents(folder: str, keep: set, errors: list) -> None:
    """report/incidents 안에서 이번 실행에 없는 사건 보고(.md, .html)만 지운다."""
    try:
        names = os.listdir(folder)
    except OSError:
        return
    for name in names:
        if name.endswith(('.md', '.html')) and name not in keep and os.path.isfile(os.path.join(folder, name)):
            _remove(os.path.join(folder, name), errors)


def render_session(out_dir) -> dict:
    """`out_dir/report/`에 세션·성능·사건 보고서를 쓴다. 세션 폴더의 나머지는 읽기만 한다.

    반환: {'session': [md, html], 'perf': [md, html, svg...], 'incidents': {id: [md, html]}, 'errors': [str]}.
    보고서 하나가 실패해도 나머지는 쓰고, 실패는 errors에 남긴다. 예외를 밖으로 내지 않는다(세션을 깨지 않는다).
    """
    result = {'session': [], 'perf': [], 'incidents': {}, 'errors': []}
    errors = result['errors']
    try:
        out = os.path.abspath(os.fspath(out_dir))
        folder = os.path.join(out, REPORT_DIR)
        ctx = _load(out)
    except Exception as e:                              # noqa: BLE001
        errors.append(f'load: {type(e).__name__}: {e}')
        return result
    errors.extend(ctx.errors)

    try:
        result['session'] = _write_pair(folder, 'session', lambda ext: _session_doc(ctx, ext))
    except Exception as e:                              # noqa: BLE001
        errors.append(f'session: {type(e).__name__}: {e}')

    try:
        graphs = _graphs(ctx)
    except Exception as e:                              # noqa: BLE001
        graphs = {}
        errors.append(f'perf graphs: {type(e).__name__}: {e}')
    try:
        result['perf'] = _write_pair(folder, 'perf', lambda ext: _perf_doc(ctx, ext, graphs))
    except Exception as e:                              # noqa: BLE001
        errors.append(f'perf: {type(e).__name__}: {e}')
    for name in _SVG_NAMES:
        path = os.path.join(folder, name)
        try:
            if name in graphs:
                result['perf'].append(_write(path, graphs[name]))
            elif os.path.isfile(path):                  # 이전 실행의 낡은 그래프
                _remove(path, errors)
        except Exception as e:                          # noqa: BLE001
            errors.append(f'{name}: {type(e).__name__}: {e}')

    inc_folder = os.path.join(folder, 'incidents')
    _remove_stale_incidents(inc_folder, {f'{_fname(c["id"])}.{ext}' for c in ctx.cands for ext in ('md', 'html')},
                            errors)
    for cand in ctx.cands:
        try:
            result['incidents'][cand['id']] = _write_pair(
                inc_folder, _fname(cand['id']), lambda ext, c=cand: _incident_doc(ctx, c, ext))
        except Exception as e:                          # noqa: BLE001
            errors.append(f"{cand['id']}: {type(e).__name__}: {e}")
    return result
