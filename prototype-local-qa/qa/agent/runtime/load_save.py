"""세이브 불러오기 사전 단계: 메뉴의 LOAD GAME 칸 → 목록의 대상 행 → loading.

BT 밖에서 한 번 돈다(계획 B안). 화면은 positive whitelist(기대한 화면만 통과)이고, 확인이 안 되면 아무것도 누르지 않고 끝낸다.

LoadSaveSteps   순수 단계 기계. 시계·IO 없음. step(Obs) -> (의도 목록, 결과|None). save_list에 의존하지 않는다(Row는 속성만 읽는다).
GuardedActuator 입력 통로 화이트리스트. 허용 밖 의도·키·횟수 초과는 보내지 않고 ProgramError.
run_load_save   루프. 프레임·분류·글자 읽기·입력·시계를 주입받는다.

단계 기계가 내는 의도는 dict다.
  {'kind': 'point', 'x', 'y'}          커서를 비율 좌표로 옮긴다            -> Intent('point')
  {'kind': 'move', 'dx', 'dy'}         1픽셀 왕복에 쓰는 상대 이동          -> Intent('move')
  {'kind': 'mouse_left', 'ms'}         왼쪽 버튼 탭                         -> Intent('tap', key='mouse_left')
  {'kind': 'key', 'key', 'ms'}         down·escape 탭                       -> Intent('tap', key=...)
  {'kind': 'wait', 'ms'}               입력이 아니다. run_load_save가 sleep으로 처리한다(GuardedActuator는 거절한다)
메뉴 클릭 관례는 카드 transitions의 macro와 같다: point → 1픽셀 왕복 move → 400ms 대기 → mouse_left(80ms 탭).
모든 의도에는 태그 `load_save`가 붙는다.

클릭 안전(U3b): 표본 나이(읽기가 끝난 시각 - 캡처 시각)가 limits_ms.sample_age를 넘으면 그 표본은 버린다. 클릭(mouse_left)은 보내기 직전에
새 프레임 한 장으로 화면 상태와 강조(무거운 OCR 없이)를 다시 확인하고 그 프레임의 나이도 sample_age 이내일 때만 나간다.
단계 기계가 클릭 의도를 내면서 `click_check`(무엇을 다시 볼지)를 남기고, run_load_save가 그것을 소비한다.
행 클릭은 목록이 한 줄 밀려도 강조(호버 y)가 그대로라 강조·띠 비교만으로는 막지 못하므로(이웃 줄 띠 차이 실측 0.026~0.095) 직전 새 프레임에서
그 줄만 OCR로 다시 읽어 이름·시각을 확인해야 나간다(U3c).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Optional

from agent.contracts import Frame, Intent
from agent.perception.ocr import fuzzy, normalize

TAG = 'load_save'

ALLOWED_KEYS = frozenset({'mouse_left', 'down', 'escape'})
"""사전 단계가 누를 수 있는 키 전부. point·move는 별도 허용 종류다."""

ABORT_EVENTS = frozenset({'operator_input', 'input_rejected', 'stop_latched', 'heartbeat_lost', 'stop', 'f8'})
"""하나라도 보이면 어느 단계에서든 재시도 없이 중단하는 사건 이름."""

DEFAULT_LIMITS_MS = {'p0': 2000, 'p1': 1500, 'p2': 5000, 'p3': 40000, 'p4': 3000, 'p5': 8000, 'total': 90000,
                     'list_dwell': 45000, 'frame_age': 1000, 'verify_escape': 3000, 'sample_age': 500}
"""sample_age: 읽기(OCR)가 끝난 시각 - 프레임 캡처 시각. 넘는 표본은 버리고, 클릭 직전 새 프레임의 나이도 이 안이어야 한다."""

_TAP_MS_MIN, _TAP_MS_MAX = 20, 200
_MAX_POINT_DEFAULT = 6
_MAX_MOVE_DEFAULT = 16
_SCROLL_STUCK_LIMIT = 3
_READ_ROWS_KEEP = 12
# down 한 번(입력·정착 대기·안정 표본 3개 읽기)에 실제로 드는 시간 몫. total·p3·list_dwell 한도 모두에 down 수만큼 얹는다
# (U3e: total만 늘리면 먼저 걸리는 p3 40초·list_dwell 45초가 30회 내려가기 전에 끝내거나, 찾은 뒤 로딩을 기다리다 거짓 실패를 낸다)
_PER_DOWN_TOTAL_MS = 2000

LIST_STATE = 'load_list'


class ProgramError(Exception):
    """허용 밖 입력 의도를 보내려 했다(프로그램 오류). reason이 end 사유가 된다."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


# ---------------------------------------------------------------- 자료형

@dataclass(frozen=True)
class LoadSaveRequest:
    name: str
    when: tuple                    # (year4, month, day, hour24, minute)
    verify_only: bool = False


@dataclass
class LoadSaveResult:
    result: str                    # 'loaded' | 'verified' | 'failed' | 'stopped'
    reason: str
    phase: str
    start_state: Optional[str] = None
    matched: Optional[dict] = None           # {'name', 'when', 'conf', 'y'}
    counts: dict = field(default_factory=dict)   # {'mouse_left', 'down', 'point', 'move', 'escape'}
    read: dict = field(default_factory=dict)     # 마지막으로 읽은 것(summary용)
    elapsed_ms: int = 0
    blocked_click: Optional[str] = None      # 클릭 직전 재확인이 막은 클릭: 'menu' | 'row' | None(막지 않았다)


@dataclass
class Obs:
    """한 번의 관측. frame_age_ms는 프레임을 찍은 뒤 지난 시간이라 t_ms - frame_age_ms가 찍은 시각이다."""
    t_ms: int
    state: str
    state_conf: float
    frame_age_ms: float
    frame: Any = None                        # np.ndarray | None (단계 기계는 쓰지 않는다)
    menu_text: Optional[str] = None          # P1: 메뉴 칸 글자
    menu_hl: Optional[float] = None          # P1: 메뉴 칸 강조 비율
    title: Optional[str] = None              # P2~P5: 목록 제목 글자
    rows: Optional[list] = None              # P3~P4: 읽은 행(속성 name·name_conf·when·time_conf·y)
    row_hl: Any = None                       # P4: 강조된 행
    events: list = field(default_factory=list)   # 중단 사건. 이름(str) 또는 {'kind': 이름}
    menu_hl_y: Optional[float] = None        # P1: 칸 사각형 안 노란 화소의 세로 중심(프레임 대비 비율)
    menu_nb_hl: Optional[float] = None       # P1: 이웃 칸 사각형들의 노란 비율 최댓값(None이면 못 쟀다)
    frame_wh: Optional[tuple] = None         # (가로 px, 세로 px). 모르면 None
    read_age_ms: Optional[float] = None      # 읽기가 끝난 시각 - 프레임 캡처 시각. None이면 나이 검사를 하지 않는다
    row_strip: Any = None                    # P4: 대상 줄 띠의 회색조 축소본(클릭 직전 새 프레임의 띠와 비교한다). 없으면 None
    row_nb_min: Optional[float] = None       # P4: 대상 띠와 위·아래 이웃 띠의 차이 최솟값(자기 보정). 못 쟀으면 None
    title_strip: Any = None                  # P3~P4: 제목 영역 회색조 축소본(load_list 확정 프레임의 것을 P5 비교 기준으로 보관한다)
    title_diff: Optional[float] = None       # P5: 보관한 제목 영역과 지금 제목 영역의 차이(0~1). None이면 못 쟀다(모름)


def frame_size_ok(wh: Any, fs: Any) -> bool:
    """실행 프레임 크기 wh=(w, h)가 카드 frame_size {'w','h','tol'}와 가로·세로 비율 모두 tol 안인가. 모르거나 카드가 틀리면 False."""
    try:
        w, h, tol = float(fs['w']), float(fs['h']), float(fs['tol'])
        return w > 0 and h > 0 and abs(wh[0] / w - 1.0) <= tol and abs(wh[1] / h - 1.0) <= tol
    except (KeyError, TypeError, ValueError, IndexError, ZeroDivisionError):
        return False


# ---------------------------------------------------------------- 입력 통로

def _norm_intent(intent: Any) -> dict:
    """GuardedActuator가 받는 두 꼴(dict, contracts.Intent)을 dict {'kind','key','ms','x','y','dx','dy'}로 맞춘다."""
    if isinstance(intent, Intent):
        if intent.kind == 'tap':
            kind = 'mouse_left' if intent.key == 'mouse_left' else 'key'
            return {'kind': kind, 'key': intent.key, 'ms': intent.ms}
        if intent.kind in ('point', 'move'):
            return {'kind': intent.kind, 'x': intent.x, 'y': intent.y, 'dx': intent.dx, 'dy': intent.dy}
        raise ProgramError(f'forbidden_intent: {intent.kind}')
    if isinstance(intent, dict):
        kind = intent.get('kind')
        if kind == 'mouse_left':
            return {'kind': kind, 'key': 'mouse_left', 'ms': intent.get('ms', 80)}
        if kind == 'key':
            return {'kind': kind, 'key': intent.get('key'), 'ms': intent.get('ms', 80)}
        if kind in ('point', 'move'):
            return {'kind': kind, 'x': intent.get('x'), 'y': intent.get('y'),
                    'dx': intent.get('dx'), 'dy': intent.get('dy')}
        raise ProgramError(f'forbidden_intent: {kind}')
    raise ProgramError(f'forbidden_intent: {type(intent).__name__}')


class GuardedActuator:
    """입력 통로 화이트리스트. 허용 밖 의도·키·횟수 초과는 inner에 보내지 않고 ProgramError.

    허용: point(0..1), move(|dx|,|dy| <= 1), 키 mouse_left·down·escape의 탭(20..200 ms).
    횟수 상한은 spec의 max_mouse_left(기본 2), max_down(기본 0)과 max_point(기본 6), max_move(기본 16)다.
    escape는 verify_only일 때만 spec의 max_escape(기본 1, 1 초과는 1)이고 verify_only가 아니면 0이다(escape 의도는 ProgramError).
    spec['keys']가 있으면 ALLOWED_KEYS와의 교집합만 허용한다. inner가 거절하면 False를 돌려주고 세지 않는다.
    """

    def __init__(self, inner: Any, spec: dict, tag: str = TAG, verify_only: bool = False) -> None:
        self._inner = inner
        self._tag = tag
        keys = spec.get('keys')
        self._keys = ALLOWED_KEYS if keys is None else ALLOWED_KEYS & frozenset(keys)
        max_escape = min(int(spec.get('max_escape', 1)), 1) if verify_only else 0
        self._max = {'mouse_left': int(spec.get('max_mouse_left', 2)), 'escape': max_escape,
                     'down': int(spec.get('max_down', 0)), 'point': int(spec.get('max_point', _MAX_POINT_DEFAULT)),
                     'move': int(spec.get('max_move', _MAX_MOVE_DEFAULT))}
        self.counts = {'mouse_left': 0, 'down': 0, 'point': 0, 'move': 0, 'escape': 0}

    @property
    def sent(self) -> int:
        return sum(self.counts.values())

    def send(self, intent: Any) -> bool:
        spec = _norm_intent(intent)
        kind = spec['kind']
        if kind == 'point':
            x, y = spec['x'], spec['y']
            if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and 0.0 <= v <= 1.0 for v in (x, y)):
                raise ProgramError('forbidden_intent: bad_point')
            out, bucket = Intent('point', x=float(x), y=float(y), tag=self._tag), 'point'
        elif kind == 'move':
            dx, dy = spec['dx'], spec['dy']
            if type(dx) is not int or type(dy) is not int or abs(dx) > 1 or abs(dy) > 1:
                raise ProgramError('forbidden_intent: bad_move')
            out, bucket = Intent('move', dx=dx, dy=dy, tag=self._tag), 'move'
        else:
            key, ms = spec['key'], spec['ms']
            if not isinstance(key, str) or key not in self._keys:
                raise ProgramError(f'forbidden_intent: key {key}')
            if type(ms) is not int or not _TAP_MS_MIN <= ms <= _TAP_MS_MAX:
                raise ProgramError('forbidden_intent: bad_ms')
            out, bucket = Intent('tap', key=key, ms=ms, tag=self._tag), key
        if self.counts[bucket] >= self._max[bucket]:
            raise ProgramError(f'forbidden_intent: count_exceeded {bucket}')
        ok = bool(self._inner.send(out))
        if ok:
            self.counts[bucket] += 1
        return ok

    def release_all(self) -> None:
        self._inner.release_all()

    def stopped(self) -> bool:
        return bool(self._inner.stopped())


# ---------------------------------------------------------------- 순수 단계 기계

def _nn(text: Any) -> str:
    return ''.join(normalize(str(text)).split())


def _find_row(rows, name: str, when: tuple, min_conf: float):
    """perception.save_list.find_save와 같은 판정: ('unique'|'none'|'ambiguous'|'low_conf', row|None)."""
    want, want_when = _nn(name), tuple(when)
    hits = [r for r in rows if r.when is not None and tuple(r.when) == want_when and _nn(r.name) == want]
    if not hits:
        return 'none', None
    if len(hits) > 1:
        return 'ambiguous', None
    row = hits[0]
    if min(row.name_conf, row.time_conf) < min_conf:
        return 'low_conf', row
    return 'unique', row


def _event_name(e: Any) -> str:
    return str(e.get('kind')) if isinstance(e, dict) else str(e)


def _row_brief(r: Any) -> dict:
    return {'name': r.name, 'when': list(r.when) if r.when is not None else None,
            'conf': min(r.name_conf, r.time_conf), 'y': r.y}


def _signature(obs: Obs) -> tuple:
    """화면이 변했는지 보는 서명: 읽은 행(이름·시각·y)과 강조된 행."""
    rows = tuple((_nn(r.name), tuple(r.when) if r.when is not None else None, round(float(r.y), 2))
                 for r in (obs.rows or ()))
    hl = obs.row_hl
    hl_key = None if hl is None else (_nn(hl.name), tuple(hl.when) if hl.when is not None else None)
    return rows, hl_key


class LoadSaveSteps:
    """단계 P0~P5와 verify_escape. 시계·IO 없이 관측(Obs)을 받아 의도와 결과를 돌려준다.

    P0 시작 확인(입력 0) → P1 메뉴 칸 올리기·확인 → P2 칸 클릭·load_list 확인 → P3 행 찾기 → P4 행 올리기·확인
    → P5 행 클릭·loading 확인. verify_only면 P4 뒤 escape 한 번(verify_escape)으로 끝낸다.
    프레임은 찍은 시각(t_ms - frame_age_ms)이 마지막 입력 효과가 끝난 뒤이고 지난 표본과 stable_gap_ms 이상 떨어진 것만
    표본으로 센다(wants). 아닌 관측은 상태·글자를 보지 않고 시간·사건·프레임 나이만 본다.
    """

    def __init__(self, spec: dict, req: LoadSaveRequest, now_ms: int) -> None:
        self.spec = spec
        self.req = req
        self.t0 = int(now_ms)
        self.limits = {**DEFAULT_LIMITS_MS, **(spec.get('limits_ms') or {})}
        self._start_states = list(spec.get('start_states') or [])
        self._start_min_conf = float(spec.get('start_min_conf', 0.9))
        self._start_reads = int(spec.get('start_stable_reads', 3))
        self._stable_reads = int(spec.get('stable_reads', 3))
        self._gap = max(float(spec.get('stable_gap_ms', 100)), 1.0)
        self._y_tol = float(spec.get('y_tol', 0.006))
        self._min_conf = float(spec.get('min_conf', 80))
        self._menu_reads = int(spec.get('menu_reads', 2))
        self._hl_reads = int(spec.get('hl_reads', 2))
        self._after_reads = int(spec.get('after_click_reads', 3))
        self._settle = int(spec.get('settle_ms', 100))
        self._hover_wait = int(spec.get('hover_wait_ms', 400))
        self._tap = int(spec.get('tap_ms', 80))
        self._down_wait = int(spec.get('down_wait_ms', 200))
        self._max_down = int(spec.get('max_down', 0))
        mh = spec.get('menu_highlight')         # 메뉴 칸 강조(P1)의 임계. 행 강조(P4)는 reader가 정한 row_hl 객체로 본다
        self._hl_min: Optional[float] = None if not mh or 'min_frac' not in mh else float(mh['min_frac'])
        eyt = spec.get('entry_y_tol')           # 노란 중심 y가 칸 point·칸 사각형 중심과 이 안으로 맞아야 한다. 없으면 입력 전에 끝낸다
        self._entry_y_tol: Optional[float] = None if eyt is None else float(eyt)
        self._frame_size = spec.get('frame_size')
        rdm = spec.get('row_diff_max')          # 행 클릭 직전 줄 띠 차이 상한(0~1). 없으면 입력 전에 끝낸다
        self.row_diff_max: Optional[float] = None if rdm is None else float(rdm)
        tdm = spec.get('title_diff_min')        # P5 '제목 안 보임'의 화면 근거: 제목 영역 차이가 이 이상이어야 센다. 없으면 입력 전에 끝낸다
        self._title_diff_min: Optional[float] = None if tdm is None else float(tdm)
        title = spec.get('title') or {}
        self._title_text = title.get('text', 'load game')
        self._title_forbid = list(title.get('forbid') or [])
        lst = spec.get('list') or {}
        self._click_x = float(lst.get('click_x', 0.5))
        self._neutral = lst.get('neutral_point')
        self._after_states = set(spec.get('after_click_states') or ['loading', 'press_continue'])

        self.phase = 'p0'
        self.start_state: Optional[str] = None
        self.matched: Optional[dict] = None
        self.counts = {'mouse_left': 0, 'down': 0, 'point': 0, 'move': 0, 'escape': 0}
        self.read: dict = {}
        self.log: list[dict] = []
        self.fresh_after_ms = -math.inf         # 이 시각 이후에 찍은 프레임만 표본이 된다
        self._last_cap: Optional[float] = None
        self._phase_start = self.t0
        self._list_since: Optional[int] = None
        self._result: Optional[LoadSaveResult] = None
        self._p0_state: Optional[str] = None
        self._p0_n = 0
        self._entry: Optional[dict] = None
        self._attempt = 0
        self._ok_n = 0
        self._left_list = False
        self._kind: Optional[str] = None
        self._n = 0
        self._y: Optional[float] = None
        self._neutral_done = False
        self._pending_sig: Optional[tuple] = None
        self._unchanged = 0
        self._hover_y = 0.0
        self._stale_n = 0
        self._dialog_suspect = False
        self._after_log: list = []
        self.title_ref: Any = None                  # 마지막으로 load_list로 확정한 프레임의 제목 영역 축소본(P5가 비교한다)
        self.click_check: Optional[dict] = None     # 방금 낸 클릭 의도를 보내기 직전에 새 프레임으로 다시 볼 것({'what': 'menu'|'row', ...})

    # ------------------------------------------------------------ 공개

    @property
    def needs(self) -> frozenset:
        """지금 단계가 관측에서 읽어야 하는 것: 'menu'(P1), 'title', 'rows'(행·강조 행)."""
        return {'p1': frozenset({'menu'}), 'p2': frozenset({'title'}), 'p3': frozenset({'title', 'rows'}),
                'p4': frozenset({'title', 'rows'}), 'p5': frozenset({'title'})}.get(self.phase, frozenset())

    @property
    def hover_y(self) -> float:
        """행 줄로 올린 커서의 y. P4 확정 프레임의 줄 띠·이웃 띠 차이도 이 y로 잰다(클릭 직전 재확인과 같은 기준)."""
        return self._hover_y

    @property
    def done(self) -> bool:
        return self._result is not None

    def wants(self, cap_ms: float) -> bool:
        """찍은 시각이 cap_ms인 프레임이 표본이 될 수 있는가(글자 읽기 전에 불러 헛수고를 줄인다)."""
        if cap_ms < self.fresh_after_ms:
            return False
        return self._last_cap is None or cap_ms - self._last_cap >= self._gap

    def sent(self, now_ms: int) -> None:
        """루프가 직전 의도들을 실제로 다 보낸 시각. 표본 기준 시각을 now_ms + settle 뒤로 미룬다(앞당기지는 않는다)."""
        self.fresh_after_ms = max(self.fresh_after_ms, now_ms + self._settle)

    def drain(self) -> list[dict]:
        """쌓인 load_save_step 사건({'phase','action','detail'})을 꺼낸다."""
        out, self.log = self.log, []
        return out

    def halt(self, reason: str, result: str = 'stopped', t_ms: Optional[int] = None,
             detail: Optional[dict] = None) -> LoadSaveResult:
        """바깥(루프)이 중단·실패를 알릴 때. 이미 끝났으면 그 결과를 그대로 돌려준다."""
        if self._result is not None:
            return self._result
        return self._end(result, reason, self.t0 if t_ms is None else t_ms, detail)[1]

    def step(self, obs: Obs) -> tuple[list[dict], Optional[LoadSaveResult]]:
        if self._result is not None:
            return [], self._result
        t = obs.t_ms
        for e in obs.events or ():
            if _event_name(e) in ABORT_EVENTS:
                return self._end('stopped', _event_name(e), t)
        if self.phase == 'verify_escape':
            return self._verify_escape(obs)
        extra = _PER_DOWN_TOTAL_MS * self.counts['down']
        if t - self.t0 > self.limits['total'] + extra:
            return self._end('failed', 'total_timeout', t)
        if obs.frame_age_ms > self.limits['frame_age']:
            return self._end('failed', 'frame_stale', t, {'frame_age_ms': obs.frame_age_ms})
        if self._list_since is not None and t - self._list_since > self.limits['list_dwell'] + extra:
            return self._end('failed', 'list_dwell_timeout', t)
        if t - self._phase_start > self.limits[self.phase] + (extra if self.phase == 'p3' else 0):
            return self._end('failed', self._timeout_reason(), t)
        if not self._accept(obs):
            return [], None
        return getattr(self, '_' + self.phase)(obs)

    # ------------------------------------------------------------ 공통

    def _timeout_reason(self) -> str:
        if self.phase == 'p5' and self._dialog_suspect:
            return 'confirm_dialog_suspected'
        return {'p0': 'start_state_unstable', 'p3': 'row_unstable', 'p5': 'load_not_started'}.get(
            self.phase, 'phase_timeout')

    def find_target(self, rows):
        """요청한 행 찾기: ('unique'|'none'|'ambiguous'|'low_conf', row|None)."""
        return _find_row(rows, self.req.name, self.req.when, self._min_conf)

    def frame_ok(self, wh: Any) -> bool:
        """프레임 크기가 카드 frame_size 안인가(클릭 직전 새 프레임 확인도 쓴다)."""
        return frame_size_ok(wh, self._frame_size)

    def menu_cell_ok(self, hl: Optional[float], hl_y: Optional[float], nb_hl: Optional[float]) -> bool:
        """메뉴 칸 강조가 '커서가 올라간 그 칸'인가: 칸 안 노란 비율이 min_frac 이상, 노란 중심 y가 point.y와 칸 사각형 중심에
        entry_y_tol 안으로 함께 맞고, 이웃 칸 사각형의 노란 비율은 min_frac 미만. 하나라도 못 쟀으면(None) 거짓이다."""
        e = self._entry
        if e is None or self._hl_min is None or self._entry_y_tol is None:
            return False
        if hl is None or hl < self._hl_min or hl_y is None or nb_hl is None or nb_hl >= self._hl_min:
            return False
        rect, point = e['rect'], e['point']
        mid = (float(rect[1]) + float(rect[3])) / 2
        return abs(hl_y - float(point[1])) <= self._entry_y_tol and abs(hl_y - mid) <= self._entry_y_tol

    def _accept(self, obs: Obs) -> bool:
        cap = obs.t_ms - obs.frame_age_ms
        if not self.wants(cap):
            return False
        if obs.read_age_ms is not None and obs.read_age_ms > self.limits['sample_age']:
            self._stale_n += 1                      # 읽는 사이 화면이 바뀌었을 수 있다: 안정 표본으로 세지 않고 연속도 끊는다
            self.read['stale_samples'] = self._stale_n
            self._ok_n = 0                          # P1·P4·P5 연속 확인
            self._p0_n, self._p0_state = 0, None    # P0 시작 상태 연속
            self._kind, self._n = None, 0           # P3 행 안정 구간
            return False
        self._last_cap = cap
        self.read['state'] = obs.state
        if obs.menu_text is not None:
            self.read['menu_text'] = obs.menu_text
            self.read['menu_hl'] = obs.menu_hl
            self.read['menu_hl_y'] = obs.menu_hl_y
            self.read['menu_nb_hl'] = obs.menu_nb_hl
        if obs.title is not None:
            self.read['title'] = obs.title
        if obs.rows is not None:
            self.read['rows'] = [_row_brief(r) for r in obs.rows[:_READ_ROWS_KEEP]]
            self.read['row_hl'] = None if obs.row_hl is None else _row_brief(obs.row_hl)
        return True

    def _log(self, action: str, detail: Optional[dict] = None) -> None:
        self.log.append({'phase': self.phase, 'action': action, 'detail': detail or {}})

    def _enter(self, phase: str, t: int) -> None:
        self.phase = phase
        self._phase_start = t
        self._ok_n = 0
        self._log('enter')

    def _end(self, result: str, reason: str, t: int, detail: Optional[dict] = None):
        self._result = LoadSaveResult(result=result, reason=reason, phase=self.phase, start_state=self.start_state,
                                      matched=self.matched, counts=dict(self.counts), read=dict(self.read),
                                      elapsed_ms=int(t - self.t0))
        self._log('end', {'result': result, 'reason': reason, **(detail or {})})
        return [], self._result

    def _out(self, intents: list[dict], t: int):
        """의도를 내보낸다: 횟수를 세고, 마지막 입력 효과가 끝나기 전 프레임은 표본에서 뺀다."""
        total = 0
        for i in intents:
            k = i['kind']
            if k == 'wait':
                total += i['ms']
            elif k == 'mouse_left':
                self.counts['mouse_left'] += 1
                total += i['ms']
            elif k == 'key':
                self.counts[i['key']] += 1
                total += i['ms']
            else:
                self.counts[k] += 1
        self.fresh_after_ms = t + total + self._settle
        return intents, None

    def _hover(self, point, t: int, action: str):
        self._log(action, {'point': [float(point[0]), float(point[1])]})
        return self._out([{'kind': 'point', 'x': float(point[0]), 'y': float(point[1])},
                          {'kind': 'move', 'dx': 1, 'dy': 0}, {'kind': 'move', 'dx': -1, 'dy': 0},
                          {'kind': 'wait', 'ms': self._hover_wait}], t)

    def _click(self, t: int, action: str = 'click'):
        self._log(action)
        return self._out([{'kind': 'mouse_left', 'ms': self._tap}], t)

    def _title_ok(self, title: Optional[str]) -> bool:
        if title is None or not fuzzy(title, self._title_text, 1):
            return False
        n = normalize(title)
        return not any(normalize(f) and normalize(f) in n for f in self._title_forbid)

    def _unexpected(self, obs: Obs, t: int):
        return self._end('failed', 'unexpected_state', t, {'state': obs.state})

    def _list_guard(self, obs: Obs, t: int):
        """P3·P4: load_list가 아니거나 제목이 load game이 아니면 끝낸다. 문제 없으면 None."""
        if obs.state != LIST_STATE:
            return self._unexpected(obs, t)
        if not self._title_ok(obs.title):
            return self._end('failed', 'title_mismatch', t, {'title': obs.title})
        if obs.title_strip is not None:
            self.title_ref = obs.title_strip        # 제목이 load game으로 확정된 마지막 프레임의 제목 영역
        return None

    # ------------------------------------------------------------ 단계

    def _p0(self, obs: Obs):
        t = obs.t_ms
        self.start_state = obs.state
        if self._frame_size is None:                # 카드 기준 해상도를 모르면 좌표가 맞는지 알 수 없다
            return self._end('failed', 'no_frame_size_spec', t)
        if not self.frame_ok(obs.frame_wh):
            return self._end('failed', 'frame_size_mismatch', t, {'size': list(obs.frame_wh) if obs.frame_wh else None})
        if obs.state not in self._start_states:
            return self._end('failed', 'start_state_not_allowed', t, {'state': obs.state})
        if obs.state_conf < self._start_min_conf:
            self._p0_n = 0
            self._p0_state = None
            return [], None
        if obs.state != self._p0_state:
            self._p0_state, self._p0_n = obs.state, 0
        self._p0_n += 1
        if self._p0_n < self._start_reads:
            return [], None
        entry = (self.spec.get('entries') or {}).get(obs.state)
        if not entry:
            return self._end('failed', 'no_entry_spec', t, {'state': obs.state})
        if self._hl_min is None:                    # 메뉴 칸 강조 기준이 없으면 입력을 보내기 전에 끝낸다
            return self._end('failed', 'no_menu_highlight_spec', t)
        if self._entry_y_tol is None:
            return self._end('failed', 'no_entry_y_tol_spec', t)
        if self.row_diff_max is None:
            return self._end('failed', 'no_row_diff_spec', t)
        if self._title_diff_min is None:
            return self._end('failed', 'no_title_diff_spec', t)
        self._entry = entry
        self._enter('p1', t)
        self._attempt = 1
        return self._hover(entry['point'], t, 'hover')

    def _menu_ok(self, obs: Obs) -> bool:
        e = self._entry
        text = obs.menu_text
        if text is None or not fuzzy(text, e.get('text', 'load game'), 1):
            return False
        if any(fuzzy(text, n, 1) for n in e.get('neighbors') or ()):
            return False
        # 강조를 못 쟀으면(None) 칸에 커서가 올라갔는지 확인하지 못한 것이다. 노란 중심 y·이웃 칸도 함께 본다
        return self.menu_cell_ok(obs.menu_hl, obs.menu_hl_y, obs.menu_nb_hl)

    def _p1(self, obs: Obs):
        t = obs.t_ms
        if obs.state != self.start_state:
            return self._unexpected(obs, t)
        if self._menu_ok(obs):
            self._ok_n += 1
            if self._ok_n >= self._menu_reads:
                self._enter('p2', t)
                self._list_since = t                # list_dwell은 LOAD GAME 클릭 시점부터 잰다
                self.click_check = {'what': 'menu', 'state': self.start_state}
                return self._click(t)
            return [], None
        self._ok_n = 0
        if self._attempt >= 2:
            return self._end('failed', 'menu_entry_not_confirmed', t,
                             {'text': obs.menu_text, 'hl': obs.menu_hl})
        self._attempt += 1
        self._phase_start = t                       # 상한은 시도마다 센다
        return self._hover(self._entry['point'], t, 'retry')

    def _p2(self, obs: Obs):
        t = obs.t_ms
        if obs.state == LIST_STATE:
            if not self._title_ok(obs.title):
                return self._end('failed', 'title_mismatch', t, {'title': obs.title})
            self._enter('p3', t)
            return [], None
        if obs.state == self.start_state:
            return [], None                         # 아직 화면이 안 바뀌었다
        return self._unexpected(obs, t)

    def _p3(self, obs: Obs):
        t = obs.t_ms
        guard = self._list_guard(obs, t)
        if guard:
            return guard
        if self._pending_sig is not None:
            if obs.rows is None:
                return [], None
            if _signature(obs) == self._pending_sig:
                self._unchanged += 1
                if self._unchanged >= _SCROLL_STUCK_LIMIT:
                    return self._end('failed', 'scroll_stuck', t)
            else:
                self._unchanged = 0
            self._pending_sig = None
            self._kind, self._n = None, 0
        if obs.rows is None:
            self._kind, self._n = None, 0
            return [], None
        kind, row = _find_row(obs.rows, self.req.name, self.req.when, self._min_conf)
        if kind == self._kind and (kind != 'unique' or abs(row.y - self._y) <= self._y_tol):
            self._n += 1
        else:
            self._kind, self._n = kind, 1
            self._y = row.y if row is not None else None     # 기준은 안정 구간 첫 표본의 y(직전 표본과 비교하면 조금씩 밀려도 통과한다)
        if self._n < self._stable_reads:
            return [], None
        if kind == 'unique':
            self.matched = _row_brief(row)
            self._hover_y = row.y
            self._enter('p4', t)
            self._attempt = 1
            return self._hover([self._click_x, row.y], t, 'hover')
        if kind == 'ambiguous':
            return self._end('failed', 'row_ambiguous', t)
        if kind == 'low_conf':
            self.matched = _row_brief(row)
            return self._end('failed', 'row_low_conf', t)
        return self._scroll(obs, t)                 # 'none'

    def _scroll(self, obs: Obs, t: int):
        if self._max_down <= 0 or self.counts['down'] >= self._max_down or not self._neutral:
            return self._end('failed', 'row_not_found', t, {'downs': self.counts['down']})
        self._kind, self._n = None, 0
        if not self._neutral_done:
            self._neutral_done = True
            return self._hover(self._neutral, t, 'neutral')
        self._pending_sig = _signature(obs)
        self._log('down', {'n': self.counts['down'] + 1})
        return self._out([{'kind': 'key', 'key': 'down', 'ms': self._tap},
                          {'kind': 'wait', 'ms': self._down_wait}], t)

    def _same_row(self, r: Any) -> bool:
        return (r is not None and r.when is not None and tuple(r.when) == tuple(self.req.when)
                and _nn(r.name) == _nn(self.req.name))

    def _p4(self, obs: Obs):
        t = obs.t_ms
        guard = self._list_guard(obs, t)
        if guard:
            return guard
        kind, row = ('unreadable', None) if obs.rows is None else _find_row(
            obs.rows, self.req.name, self.req.when, self._min_conf)
        hl = obs.row_hl
        ok = (kind == 'unique' and abs(row.y - self._hover_y) <= self._y_tol and self._same_row(hl)
              and abs(hl.y - row.y) <= self._y_tol)
        if ok:
            self._ok_n += 1
            if self._ok_n < self._hl_reads:
                return [], None
            self.matched = _row_brief(row)
            # 자기 보정: 대상 띠와 이웃 띠의 차이 최솟값이 row_diff_max 이하면 띠 비교로는 이웃과 구분이 안 된다(실측: 이웃 줄끼리
            # 0.026~0.095, 같은 줄 잡음 0.0005~0.0006). 그러면 띠 비교를 클릭 근거로 쓰지 않고 클릭 직전 OCR 재확인만으로 판정한다
            nb = obs.row_nb_min
            discriminates = nb is not None and nb > self.row_diff_max
            self.read['strip_discriminates'] = discriminates
            self.read['strip_neighbor_min'] = nb
            if self.req.verify_only:
                self._enter('verify_escape', t)
                self._log('escape')
                return self._out([{'kind': 'key', 'key': 'escape', 'ms': self._tap}], t)
            self._enter('p5', t)
            # 재확인의 기준 y는 실제 커서 y(_hover_y)다: 클릭은 커서가 있는 곳으로 가고, row.y(글자 줄)를 기준으로 삼으면
            # 커서-글자 줄 허용 차이(y_tol)에 재확인 허용 차이(2*y_tol)가 더해져 3*y_tol까지 벌어진다
            self.click_check = {'what': 'row', 'y': self._hover_y, 'use_strip': discriminates,
                                'strip': obs.row_strip if discriminates else None}
            return self._click(t)
        self._ok_n = 0
        if kind == 'unique':
            self._hover_y = row.y
        if self._attempt >= 2:
            return self._end('failed', 'row_not_highlighted', t, {'kind': kind})
        self._attempt += 1
        self._phase_start = t
        return self._hover([self._click_x, self._hover_y], t, 'retry')

    def _p5(self, obs: Obs):
        t = obs.t_ms
        visible = None if obs.title is None else self._title_ok(obs.title)
        self._after_log = (self._after_log + [[obs.state, visible]])[-_READ_ROWS_KEEP:]
        self.read['after_states'] = [list(x) for x in self._after_log]
        if obs.state in self._after_states:
            # loading·press_continue로 보여도 어두운 확인 창일 수 있다: load_list 제목이 사라졌다는 화면 근거가 있는 표본만 센다.
            # 근거 = OCR이 load game을 읽지 못함 + 제목 영역이 마지막 load_list 프레임에서 title_diff_min 이상 변함.
            # OCR이 빈 문자열인 것만으로는 사라진 것으로 세지 않는다. 읽기 자체가 안 됐거나(None) 영역 차이를 못 쟀으면 '모름'이라
            # 세지 않고 연속도 끊는다(확정·모름·확정이 이어진 것으로 치지 않는다. 모름이 계속되면 시간이 다 되어 실패한다).
            # 아직 보이거나 영역이 그대로면 확인 창 의심이라 연속을 끊고 의심을 남긴다
            if visible is None:
                self._ok_n = 0
                return [], None
            if visible:
                self._ok_n = 0
                self._dialog_suspect = True
                return [], None
            self.read['title_diff'] = obs.title_diff
            if obs.title_diff is None:
                self._ok_n = 0
                return [], None
            if obs.title_diff < self._title_diff_min:
                self._ok_n = 0
                self._dialog_suspect = True
                return [], None
            self._left_list = True
            self._ok_n += 1
            if self._ok_n >= self._after_reads:
                return self._end('loaded', 'loading_seen', t)
            return [], None
        if obs.state == LIST_STATE:
            if self._left_list:
                return self._end('failed', 'load_list_reentry', t)
            if not self._title_ok(obs.title):
                return self._end('failed', 'title_mismatch', t, {'title': obs.title})
            self._ok_n = 0
            return [], None
        return self._unexpected(obs, t)

    def _verify_escape(self, obs: Obs):
        t = obs.t_ms
        if self._accept(obs) and obs.state != LIST_STATE:
            return self._end('verified', 'ok', t, {'state': obs.state})
        if t - self._phase_start > self.limits['verify_escape']:
            return self._end('verified', 'escape_unconfirmed', t)
        return [], None


# ---------------------------------------------------------------- 루프

def image_wh(image: Any) -> Optional[tuple]:
    shape = getattr(image, 'shape', None)
    if shape is None or len(shape) < 2:
        return None
    return int(shape[1]), int(shape[0])


def run_load_save(spec, req, *, source, classify, reader, actuator, input_events, emit, clock, sleep, stop) -> LoadSaveResult:
    """사전 단계를 끝까지 돌린다.

    source.latest()  Frame|None(contracts.Frame)
    classify(image)  (상태 이름, 신뢰도)
    reader           menu(image, state) -> (글자, 강조 비율, 노란 중심 y) / menu_neighbors(image, state) -> 이웃 칸 노란 비율 최댓값|None /
                     title(image) -> 글자 / rows(image) -> (행 목록, 강조된 행|None)
                     클릭 직전 가벼운 재확인(OCR 없음): menu_light(image, state) -> (강조 비율, 노란 중심 y, 이웃 노란 비율) /
                     row_light(image, y) -> 그 y의 행만 강조됐는가(bool)
                     행 줄 내용 확인: row_strip(image, y) -> 줄 띠 축소본|None(P4 확정 프레임에서 보관) /
                     row_diff(strip, image, y) -> 보관한 띠와 지금 프레임 띠의 평균 절대 차이(0~1). 카드 row_diff_max를 넘으면
                     행 클릭을 막는다(pre_click 이유 'row_changed'). 메뉴 칸 클릭에는 쓰지 않는다 /
                     row_neighbor_min(image, y) -> 대상 띠와 이웃 띠 차이의 최솟값|None. P4에서 재서 row_diff_max 이하(또는 None)이면
                     띠 비교로는 이웃과 구분이 안 되니 띠 비교를 클릭 근거로 쓰지 않는다(read.strip_discriminates·strip_neighbor_min)
                     (행 확인의 y는 모두 실제 커서 y(steps.hover_y)다: 줄 띠·이웃 띠·강조·재읽기 띠와 y 허용 필터·클릭이 같은 기준)
                     행 클릭 직전 글자 재확인(OCR): row_recheck(image, y, name, when) -> (ok, 정보). 새 프레임에서 그 줄만 다시 읽어
                     이름 정확 일치·시각 일치·신뢰도를 통과해야 클릭한다. 거짓의 정보에는 'why'('row_text_mismatch'|'row_recheck_failed')가 있고
                     예외도 'row_recheck_failed'다. OCR이 끝난 뒤 새 프레임 나이가 sample_age를 넘으면 'row_recheck_stale'이다. 메뉴 칸 클릭에는 쓰지 않는다
                     P5 제목 소멸의 화면 근거: title_strip(image) -> 제목 영역 축소본|None(load_list 확정 프레임에서 보관) /
                     title_diff(ref, image) -> 차이(0~1)|None(모름). 카드 title_diff_min 이상이고 OCR이 load game을 못 읽을 때만 '안 보임'으로 센다
    actuator        contracts.Actuator. GuardedActuator가 아니면 spec으로 감싼다(escape는 verify_only일 때만 허용)
    input_events()   새 operator_input·input_rejected·stop_latched·heartbeat_lost 사건 목록(이름 str 또는 {'kind'})
    emit(kind, data) load_save_step·load_save_end
    clock()          단조 나노초. sleep(초). stop() 외부 중단 여부(F8·창 소실)
    읽기·분류가 예외를 던지면 입력 없이 failed('read_error')다. 그 밖의 예외는 failed('error: <예외 이름>')이다.
    클릭 직전 재확인이 어긋나면 클릭 없이 failed('pre_click_mismatch')이고 어긋난 까닭은 result.read['pre_click']와
    load_save_step(action 'pre_click_blocked')에 남고 result.blocked_click이 막힌 클릭('menu'|'row')이다. 어떤 끝이든 입력을 보낸 뒤 failed·stopped면 release_all을 한 번 부른다
    (emit·flush보다 먼저라 emit이 계속 실패해도 실행된다).
    확인 단계에서 stale 표본(sample_age 초과)이 오면 그 단계의 연속 카운트를 0으로 되돌린다.
    """
    guard = actuator if isinstance(actuator, GuardedActuator) else GuardedActuator(actuator, spec, verify_only=req.verify_only)

    def now_ms() -> int:
        return int(clock() // 1_000_000)

    steps = LoadSaveSteps(spec, req, now_ms())
    poll_s = float(spec.get('poll_ms', 50)) / 1000.0
    seen: dict = {'id': None, 't_ns': -math.inf}      # 마지막으로 읽은 프레임(클릭 직전 새 프레임은 이보다 나중이어야 한다)

    def drain_events() -> list:
        ev = list(input_events() or [])
        if stop():
            ev.append({'kind': 'stop'})
        if guard.stopped():
            ev.append({'kind': 'stop_latched'})
        return ev

    def abort_in(ev: list) -> Optional[str]:
        for e in ev:
            if _event_name(e) in ABORT_EVENTS:
                return _event_name(e)
        return None

    def observe(ev: list) -> Obs:
        ns = clock()
        t = int(ns // 1_000_000)
        frame = source.latest()
        if frame is None:
            return Obs(t, 'unknown', 0.0, math.inf, None, events=ev)
        age = frame.age_ms(ns)
        if not steps.wants(frame.t_ns / 1e6):
            return Obs(t, 'unknown', 0.0, age, None, events=ev)
        seen['id'], seen['t_ns'] = frame.frame_id, frame.t_ns
        state, conf = classify(frame.image)
        o = Obs(t, state, float(conf), age, frame.image, events=ev, frame_wh=image_wh(frame.image))
        need = steps.needs
        if 'menu' in need and state == steps.start_state:
            o.menu_text, o.menu_hl, o.menu_hl_y = reader.menu(frame.image, state)
            o.menu_nb_hl = reader.menu_neighbors(frame.image, state)
        if 'title' in need and (state == LIST_STATE or steps.phase == 'p5'):      # P5는 loading이어도 제목이 아직 있는지 본다
            if steps.phase == 'p5':
                try:                                     # P5의 제목 읽기 실패는 '모름'(None)이다: 연속 카운트를 0으로 되돌린다(U3d)
                    o.title = reader.title(frame.image)
                    if o.title is not None:
                        o.title_diff = reader.title_diff(steps.title_ref, frame.image) if steps.title_ref is not None else None
                except Exception:
                    o.title, o.title_diff = None, None
            else:
                o.title = reader.title(frame.image)
                if state == LIST_STATE and steps.phase in ('p3', 'p4'):
                    o.title_strip = reader.title_strip(frame.image)      # load_list 확정 프레임의 제목 영역(P5 비교 기준)
        if state == LIST_STATE and 'rows' in need:
            o.rows, o.row_hl = reader.rows(frame.image)
            if steps.phase == 'p4' and o.rows:           # 확정 프레임의 대상 줄 띠를 보관한다(클릭 직전 프레임과 비교)
                _kind, target = steps.find_target(o.rows)
                if target is not None:
                    o.row_strip = reader.row_strip(frame.image, steps.hover_y)      # 커서 y 기준: 클릭 직전 재확인의 y와 같다
                    o.row_nb_min = reader.row_neighbor_min(frame.image, steps.hover_y)
        o.read_age_ms = frame.age_ms(clock())               # 읽기(OCR)가 끝난 시각 기준 나이
        return o

    def fresh_frame() -> Optional[Frame]:
        """마지막으로 읽은 프레임보다 나중에 찍힌 새 프레임. sample_age 안에 못 받으면 None."""
        limit_ms = float(steps.limits['sample_age'])
        started = clock()
        while True:
            frame = source.latest()
            if frame is not None and frame.frame_id != seen['id'] and frame.t_ns > seen['t_ns']:
                return frame
            if (clock() - started) / 1e6 >= limit_ms:
                return None
            sleep(poll_s)

    def pre_click(chk: dict) -> Optional[dict]:
        """클릭 직전 재확인. 새 프레임의 화면 상태·크기·강조(OCR 없음)가 맞고 나이가 sample_age 이내면 None, 아니면 어긋난 까닭."""
        frame = fresh_frame()
        if frame is None:
            return {'why': 'no_new_frame'}
        image = frame.image
        state, _conf = classify(image)
        menu = chk.get('what') == 'menu'
        if state != (chk.get('state') if menu else LIST_STATE):
            return {'why': 'state', 'state': state}
        wh = image_wh(image)
        if not steps.frame_ok(wh):
            return {'why': 'frame_size', 'size': list(wh) if wh else None}
        if menu:
            hl, hl_y, nb_hl = reader.menu_light(image, state)
            ok, info = steps.menu_cell_ok(hl, hl_y, nb_hl), {'hl': hl, 'hl_y': hl_y, 'nb_hl': nb_hl}
        else:
            ok, info = bool(reader.row_light(image, chk['y'])), {'y': chk.get('y')}
        if not ok:
            return {'why': 'highlight', 'what': chk.get('what'), **info}
        if not menu:
            # 강조는 호버를 따라 같은 y에 남으니 목록이 한 줄 밀려도 줄 y의 강조는 그대로다. 그 줄의 내용을 두 가지로 본다.
            # (1) 띠 비교: P4 자기 보정이 '이웃과 구분된다'고 했을 때만(use_strip). 아니면 근거로 쓰지 않는다
            if chk.get('use_strip'):
                strip = chk.get('strip')
                diff = None if strip is None else reader.row_diff(strip, image, chk['y'])
                if diff is None or diff > steps.row_diff_max:
                    return {'why': 'row_changed', 'diff': diff, 'y': chk.get('y')}
            # (2) 새 프레임에서 그 줄만 OCR로 다시 읽어 이름 정확 일치·시각 일치·신뢰도를 통과해야 한다. 읽기 실패·예외는 막는다
            try:
                ok, info = reader.row_recheck(image, chk['y'], req.name, req.when)
            except Exception as e:
                return {'why': 'row_recheck_failed', 'detail': f'error: {type(e).__name__}', 'y': chk.get('y')}
            if not ok:
                return {**(info or {}), 'why': (info or {}).get('why', 'row_text_mismatch'), 'y': chk.get('y')}
        age = frame.age_ms(clock())                     # 나이는 OCR이 끝난 뒤에 잰다: 느리면 클릭하지 않는다
        if age > float(steps.limits['sample_age']):
            return {'why': 'stale' if menu else 'row_recheck_stale', 'age_ms': age}
        return None

    def run_intents(intents: list[dict]) -> Optional[LoadSaveResult]:
        for it in intents:
            ev = drain_events()
            reason = abort_in(ev)
            if reason:
                return steps.halt(reason, 'stopped', now_ms())
            if it['kind'] == 'wait':
                left = float(it['ms'])
                while left > 0:
                    chunk = min(left, 100.0)
                    sleep(chunk / 1000.0)
                    left -= chunk
                    reason = abort_in(drain_events())
                    if reason:
                        return steps.halt(reason, 'stopped', now_ms())
                continue
            if it['kind'] == 'mouse_left':
                chk, steps.click_check = steps.click_check, None
                try:
                    bad = pre_click(chk) if chk else {'why': 'no_check'}
                except Exception as e:
                    res = steps.halt(f'read_error: {type(e).__name__}', 'failed', now_ms())
                    res.blocked_click = chk.get('what')
                    return res
                if bad is not None:
                    steps.read['pre_click'] = bad
                    emit('load_save_step', {'phase': steps.phase, 'action': 'pre_click_blocked', 'detail': bad})
                    res = steps.halt('pre_click_mismatch', 'failed', now_ms(), bad)
                    res.blocked_click = chk.get('what') if chk else None
                    return res
                reason = abort_in(drain_events())          # 재확인에 걸린 시간 동안 일어난 중단도 본다
                if reason:
                    return steps.halt(reason, 'stopped', now_ms())
            try:
                ok = guard.send(it)
            except ProgramError as e:
                return steps.halt(e.reason, 'failed', now_ms())
            if not ok:
                return steps.halt('input_refused', 'failed', now_ms(), {'intent': it['kind']})
        return None

    def flush() -> None:
        for e in steps.drain():
            if e['action'] != 'end':                 # 끝은 load_save_end가 맡는다
                emit('load_save_step', e)

    result: Optional[LoadSaveResult] = None
    try:
        emit('load_save_step', {'phase': 'p0', 'action': 'begin',
                                'detail': {'name': req.name, 'when': list(req.when), 'verify_only': req.verify_only,
                                           'max_down': int(spec.get('max_down', 0))}})
        while result is None:
            ev = drain_events()
            try:
                obs = observe(ev)
            except Exception as e:                       # 읽기 실패는 입력 없이 끝낸다
                result = steps.halt(f'read_error: {type(e).__name__}', 'failed', now_ms())
                break
            intents, result = steps.step(obs)
            flush()
            if result is None and intents:
                result = run_intents(intents)
                if result is None:
                    steps.sent(now_ms())                 # 의도를 실제로 다 보낸 시각이 표본 기준이다(보내는 데 걸린 시간 포함)
                flush()
            if result is None:
                sleep(poll_s)
    except Exception as e:                               # 어떤 예외든 release_all·load_save_end를 거쳐 실패로 끝낸다(감시 창이 안 남게)
        result = steps.halt(f'error: {type(e).__name__}', 'failed', now_ms())
    result.counts = dict(guard.counts)
    if result.result in ('failed', 'stopped') and guard.sent:        # 입력을 풀어 주는 것이 먼저다: emit이 계속 실패해도 실행된다
        try:
            guard.release_all()
        except Exception:
            pass
    try:
        flush()
    except Exception:
        pass
    emit('load_save_end', {'result': result.result, 'reason': result.reason, 'phase': result.phase,
                           'matched': result.matched, 'counts': result.counts, 'elapsed_ms': result.elapsed_ms})
    return result
