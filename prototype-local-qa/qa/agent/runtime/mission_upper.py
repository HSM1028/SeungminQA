"""위층 목표 맴돌이 벗어나기(Head D60 12-06, 사용자 관찰: 미니맵은 위로 가라는데 아랫공간만 맴돈다).

  UpperEscape (틱 스레드 생산자), 조건 upper_escape_active, 행동 upper_turn

위층 증거는 가까울 때만 뜨는 목표 아이콘(objective_close)이 화면 위 끝에 붙은 것이다(marker_edge 'none'이고 marker_y < top_y).
카드 require_close가 false면 objective_close 없이 목표 마커(marker_seen)의 그 자리만 본다. 12-06 d60unstick30(20261206-073716):
1140초 무렵부터 같은 자리의 마커가 속 빈 고리에서 꽉 찬 "!"로 바뀌어 objective_close가 계속 거짓이었고 1228초 뒤 벗어나기가 없었다.
고리가 아닌 마커는 가깝다는 뜻이 없으므로, 확정 거리가 읽혔고 plain_max_m보다 멀면 근거로 치지 않는다(거리를 못 읽으면 친다:
그 자료에서 거리는 30분에 한 번 읽혔다. 먼 높은 목표를 거리 없이 위 끝에 보면 헛켜질 수 있다).
d60run30_2(20261206-060029) 사람 입력 전 307초: 화면 안 마커 관측 272개 가운데 266개가 y < 0.1이었고 마커 걷기가 그 아래를 맴돌았다.

판정: 전투도 대화 유지(bb.talk_hold.active)도 아닌 gameplay 시간만 센다. 위층 증거를 본 지 hold_ms 안인 동안 정체 시간을 쌓고, 확정 거리(stable_m, fresh_ms 안)가
최저보다 progress_m 이상 줄면 0으로 돌린다. 증거가 hold_ms 넘게 없어도 0이다. stall_ms에 닿으면 escape_ms 동안 벗어나기를 켠다.
빠져나오기(카드 unstick true): 구간이 새로 설 때마다 BT 가지 mission_upper_unstick이 뒤로·옆·점프·돌아 뒤로·점프 걸음을 한 번 끝까지
간다(경로가 보여도 돈다). 12-06 d60upper30: 30분 내내 좁은 틈에 끼었는데 장면 해시로 선 막힘(by_place)은 막힘 사다리의 첫 시점 회전에
해시가 바뀌어 바로 풀려(0.4~0.9초) 사다리가 끊겼고, 화면 변화 막힘은 잦은 시점 회전의 움직임에 시계가 풀렸다(30분 동안
막힘 회복 4번은 모두 장면 해시 쪽).
죽음·로딩을 보면 모두 버린다. 목표 문구 바뀜은 보지 않는다(문구가 깨져 읽혀 가짜 바뀜이 많다).

벗어나기: segment_ms마다 새 방향 하나를 고른다. offsets_deg(지금 시점 기준)의 후보 가운데 이미 가 본 방향(시점 이동 누적값으로 잰
몸 방위, 최근 MEMORY개)과 min_sep_deg 넘게 떨어진 첫 것, 없으면 가장 멀리 떨어진 것. BT 가지(mission_upper)는 벗어나기가 켜져 있고
미니맵 경로가 안 보일 때만 그 방향으로 한 번 돌고 explore_roam으로 걷는다. 경로가 보이면 route 가지가 맡는다(경로선 우선).
마커 걷기 가지보다 앞이라 벗어나는 동안에는 위층 아이콘을 따라가지 않는다. 계단·경사 지각은 없다(방향을 바꿔 가며 찾을 뿐이다).

bb['upper_escape'] {'active': bool, 'seg': 늘기만 하는 구간 번호, 'target': 몸 방위 목표(시점 이동 누적 단위, 한 바퀴로 접음), 'hand': 탐색 손 +1·-1, 'n': 벗어나기 번호}
사건(src mission): upper_escape_start, upper_escape_seg, upper_escape_end, upper_unstick. 키는 contracts.EVENT_DATA 참고.
카드 mission.upper_escape(있으면 켠다, 값은 모두 선택). require_close(기본 true)가 참이면 perception.quest_marker의
ring.near(objective_close 신호)가 있어야 뜻이 있다.
시험: python -m unittest agent.tests.test_mission_upper
"""
from __future__ import annotations

import os
from collections import deque
from typing import Any, Mapping, Optional

from agent.bt.registry import Registry
from agent.contracts import Emit, Status, resolve
from agent.runtime.leaves import _send_look, look_units
from agent.runtime.mission_dist import _card_section, _finite, _in_gameplay, _is_int

SRC = 'mission'
UPPER_DEFAULTS = {'top_y': 0.15, 'hold_ms': 10000, 'stall_ms': 60000, 'progress_m': 10, 'fresh_ms': 5000,
                  'escape_ms': 90000, 'segment_ms': 30000, 'min_sep_deg': 60, 'plain_max_m': 50, 'offsets_deg': [180, 90, -90, 135, -135]}
RESET_CLASSES = ('death', 'dead', 'loading')
"""이 상태 부류를 보면 벗어나기·정체 시계·방향 기억을 버린다."""
MEMORY = 8
"""기억하는 지난 방향 수."""
MAX_STEP_MS = 1000
"""한 틱에 더하는 시간 상한(끊긴 동안은 세지 않는다)."""
ENV_FLOOR_EXPLORE = 'QA_FLOOR_EXPLORE'
FLOOR_ESCAPE_MS = 240_000
FLOOR_UP_HOLD_MS = 30_000
FLOOR_GONE_MS = 10_000
FLOOR_UNKNOWN_MS = 120_000
"""objective_floor가 same·down(^ 사라짐)이면 FLOOR_GONE_MS, unknown·없음이 이어지면 이만큼 지나야 해제한다(판독 흔들림에 일찍 풀리지 않게)."""
LOOP_ENDS = 6
LOOP_WINDOW_MS = 30000
LOOP_MAX_M = 100
"""등 뒤 경로 고리(QA_FLOOR_EXPLORE=1일 때만, 기본 꺼짐): route 잎의 경로 끝(bb route_end n)이 LOOP_WINDOW_MS 안에 LOOP_ENDS번 늘면 벗어나기를 켠다.
12-06 d60unstick30(20261206-073716) 1200초 뒤 10분: 경로가 등 뒤(-163/-135/-112)인데 3초 주기로 route_end→전환→좌우 돌기(합 0)가
되풀이돼 걷는 키가 한 번도 안 눌렸다(route_end 10분에 약 200번, 다른 실행은 30분에 10~16번). 목표가 100 m 안이라 LoopHeading의 가까움 가드가 꺼져 있었다.
신선한 확정 거리가 LOOP_MAX_M보다 멀면 LoopHeading 몫이라 켜지 않는다(거리를 못 읽으면 켠다). QA_FLOOR_EXPLORE=1이면 모든 벗어나기가 경로가 보여도 걷는다(BT 가지 mission_upper에서 route_hidden 조건이 빠진다: 경로선은
위층 목표의 수직 투영점까지의 짧은 갈고리일 수 있다). 센 경로 끝은 전투·대화·메뉴·벗어나기 중·죽음 동안에는 기준을 옮겨 세지 않는다."""


def floor_explore_enabled() -> bool:
    return os.environ.get(ENV_FLOOR_EXPLORE) == '1'


def upper_escape_enabled(card) -> bool:
    mission = _card_section(card, 'mission')
    return (isinstance(mission, dict) and mission.get('upper_escape') is not None
            and _card_section(card, 'quest_marker') is not None)


def _circle(a: int, b: int, full: int) -> int:
    d = abs(a - b) % full
    return min(d, full - d)


class UpperEscape:
    """위층 목표 아래 맴돌이를 재고 벗어나기 구간을 낸다. 틱 스레드에서만 부른다."""

    def __init__(self, card, emit: Emit) -> None:
        self._card = card
        self._emit = emit
        section = _card_section(card, 'mission')
        section = section.get('upper_escape') if isinstance(section, dict) else None
        section = section if isinstance(section, dict) else {}
        self._p = {k: float(section[k]) if _finite(section.get(k)) and section[k] > 0 else float(d)
                   for k, d in UPPER_DEFAULTS.items() if k != 'offsets_deg'}
        if floor_explore_enabled():
            self._p['escape_ms'] = max(self._p['escape_ms'], FLOOR_ESCAPE_MS)   # 층 탐색은 90초로는 방 몇 개를 못 본다
        offsets = section.get('offsets_deg')
        if not (isinstance(offsets, list) and offsets and all(_finite(o) for o in offsets)):
            offsets = UPPER_DEFAULTS['offsets_deg']
        self._offsets = [float(o) for o in offsets]
        self._require_close = section.get('require_close') is not False
        self._full = look_units(card, 360)
        self._last_ns: Optional[int] = None
        self._over_ns: Optional[int] = None            # 위층 증거를 마지막으로 본 시각
        self._stall_ms = 0.0
        self._close = False                            # 이번 정체에 고리 아이콘(objective_close) 근거가 있었다
        self._min_m: Optional[int] = None
        self._left_ms = 0.0                            # 벗어나기 남은 시간(0 이하면 꺼짐)
        self._seg_left_ms = 0.0
        self._seg = 0
        self._tried: list[int] = []
        self._n = 0
        self._loop_on = floor_explore_enabled()
        self._snap: Mapping = {}
        self._end_n: Optional[int] = None              # 마지막으로 센 bb route_end n
        self._ends: deque = deque()                    # 경로 끝이 늘어난 시각(ns)
        self._up_ms = 0.0                              # 지각 신호 objective_floor가 'up'이었던 시간(같음·아래면 0)
        self._gone_ms = 0.0                            # 벗어나기 중 same·down이었던 시간
        self._unk_ms = 0.0                             # 벗어나기 중 unknown·신호 없음이 이어진 시간
        self._hold_up = False                          # 이번 벗어나기는 'up'을 근거로 켜졌다(^가 있는 동안은 route로 돌아가지 않는다)
        self._hand = 1                                 # 탐색 손(+1 오른쪽·-1 왼쪽 방향 선호, 상한에서 바꾼다)
        self._obj_id = None                            # 벗어나기를 켤 때의 목표 id

    def update(self, snap: Mapping[str, Any], now_ns: int, bb, look_total: Optional[int] = None) -> None:
        self._snap = snap
        obs = snap.get('obs')
        signals = getattr(obs, 'signals', None)
        if resolve(snap, 'belief.state_class') in RESET_CLASSES:      # 죽음·로딩 뒤에는 자리도 시점 기준도 달라진다
            if self._left_ms > 0:
                self._end(bb, 'reset')
            self._stall_ms, self._min_m, self._over_ns, self._tried, self._close = 0.0, None, None, [], False
            self._sync_ends(bb, True)
        if (not isinstance(signals, Mapping) or not _in_gameplay(snap, bb, self._card, obs)
                or signals.get('combat') is True or resolve(snap, 'talk_hold.active') is True or not _is_int(look_total)):
            self._last_ns = None                       # 이 시간은 어느 시계에도 넣지 않는다
            self._sync_ends(bb)                        # 이 동안 늘어난 경로 끝도 세지 않는다
            return
        dt = 0.0 if self._last_ns is None else min(max((now_ns - self._last_ns) / 1e6, 0.0), MAX_STEP_MS)
        self._last_ns = now_ns
        m = self._stable_m(snap, now_ns)
        over = self._overhead(signals, m)
        if over:
            self._over_ns = now_ns
        floor = signals.get('objective_floor') if self._loop_on else None
        if floor == 'up':
            self._up_ms, self._gone_ms, self._unk_ms = self._up_ms + dt, 0.0, 0.0
        elif floor in ('same', 'down'):
            self._up_ms, self._gone_ms, self._unk_ms = 0.0, self._gone_ms + dt, 0.0
        else:
            self._unk_ms += dt
        if self._left_ms > 0:
            self._sync_ends(bb)
            self._left_ms -= dt
            self._seg_left_ms -= dt
            if self._obj_id is None:
                self._obj_id = self._objective_id(snap)       # 시작 때 못 읽었으면 처음 읽힌 id를 기준으로
            if self._hold_up and (self._gone_ms >= FLOOR_GONE_MS or self._unk_ms >= FLOOR_UNKNOWN_MS):
                self._end(bb, 'floor_changed')                 # ^가 사라졌다(층이 바뀌었거나 목표가 같은 층이 됐다 / 판독이 오래 안 된다)
            elif self._hold_up and self._obj_id is not None and self._objective_id(snap) not in (None, self._obj_id):
                self._end(bb, 'objective_changed')
            elif self._left_ms <= 0 and self._hold_up:
                self._switch(bb, look_total)                   # 상한이지만 ^가 떠 있다: route로 돌아가지 않고 반대 손으로 이어 간다
            elif self._left_ms <= 0:
                self._end(bb, 'timeout')
            elif self._seg_left_ms <= 0:
                self._segment(bb, look_total)
            return
        if self._loop_on and self._route_loop(bb, now_ns, m, look_total):
            return
        if self._loop_on and self._up_ms >= FLOOR_UP_HOLD_MS:
            self._up_ms = 0.0
            self._n += 1
            self._begin_floor(snap, bb, 'floor_up', m, look_total)
            return
        if self._over_ns is None or (now_ns - self._over_ns) / 1e6 > self._p['hold_ms']:
            self._stall_ms, self._min_m, self._close = 0.0, None, False
            return
        self._stall_ms += dt
        self._close = self._close or (over and signals.get('objective_close') is True)
        if m is not None:
            if self._min_m is None:
                self._min_m = m
            elif m <= self._min_m - self._p['progress_m']:
                self._min_m, self._stall_ms, self._close = m, 0.0, False
        if self._stall_ms >= self._p['stall_ms']:
            self._n += 1
            self._left_ms = self._p['escape_ms']
            self._emit(SRC, 'upper_escape_start', {'n': self._n, 'stalled_ms': int(self._stall_ms),
                                                    'm': self._min_m, 'close': self._close})
            self._segment(bb, look_total)

    def _sync_ends(self, bb, clear: bool = False) -> None:
        """세지 않은 동안(전투·대화·메뉴·벗어나기 중·죽음)에 늘어난 경로 끝은 세지 않게 기준을 지금 n으로 옮긴다. clear면 센 시각도 버린다."""
        state = bb.get('route_end') if self._loop_on else None
        n = state.get('n') if isinstance(state, Mapping) else None
        self._end_n = n if _is_int(n) else None
        if clear:
            self._ends.clear()

    def _route_loop(self, bb, now_ns: int, m: Optional[int], look_total: int) -> bool:
        """route 잎의 경로 끝 횟수가 짧은 시간에 되풀이되면 벗어나기를 켠다(모듈 위 설명). 켰으면 True."""
        state = bb.get('route_end')
        n = state.get('n') if isinstance(state, Mapping) else None
        if not _is_int(n):
            return False
        if self._end_n is None or n < self._end_n:
            self._end_n = n                            # 처음 보거나 되돌아갔다(새 잎): 지금부터 센다
            self._ends.clear()
            return False
        for _ in range(min(n - self._end_n, LOOP_ENDS)):
            self._ends.append(now_ns)
        self._end_n = n
        while self._ends and (now_ns - self._ends[0]) / 1e6 > LOOP_WINDOW_MS:
            self._ends.popleft()
        if len(self._ends) < LOOP_ENDS or (m is not None and m > LOOP_MAX_M):
            return False
        ends = len(self._ends)
        self._ends.clear()
        self._n += 1
        self._left_ms = self._p['escape_ms']
        self._emit(SRC, 'route_loop_start', {'ends': ends, 'window_ms': LOOP_WINDOW_MS, 'm': m})
        self._hold_up = self._up_ms > 0
        self._obj_id = self._objective_id(self._snap)
        self._segment(bb, look_total)
        return True

    @staticmethod
    def _objective_id(snap):
        obj = snap.get('objective') if isinstance(snap, Mapping) else None
        return obj.get('id') if isinstance(obj, Mapping) else None

    def _begin_floor(self, snap, bb, why: str, m: Optional[int], look_total: int) -> None:
        """objective_floor가 오래 'up'이라 벗어나기를 켠다(^가 있는 동안 route로 돌아가지 않는다)."""
        self._left_ms = self._p['escape_ms']
        self._hold_up, self._gone_ms, self._unk_ms, self._hand = True, 0.0, 0.0, 1
        self._obj_id = self._objective_id(snap)
        self._emit(SRC, 'floor_explore_start', {'why': why, 'm': m})
        self._segment(bb, look_total)

    def _switch(self, bb, look_total: int) -> None:
        """상한에 닿았지만 ^가 떠 있다: 탐색 손을 바꾸고 가 본 방위 기억을 비운 채 다시 시작한다."""
        old = self._hand
        self._hand = -old
        self._tried = []
        self._left_ms = self._p['escape_ms']
        self._emit(SRC, 'floor_explore_switch', {'reason': 'cap_up', 'from': old, 'to': self._hand})
        self._segment(bb, look_total)

    def _overhead(self, signals: Mapping[str, Any], m: Optional[int]) -> bool:
        y = signals.get('marker_y')
        near = signals.get('objective_close') is True or (
            not self._require_close and (m is None or m <= self._p['plain_max_m']))
        return (near and signals.get('marker_seen') is True and signals.get('marker_edge') == 'none'
                and _finite(y) and 0 <= y < self._p['top_y'])

    def _stable_m(self, snap: Mapping[str, Any], now_ns: int) -> Optional[int]:
        dist = snap.get('objective_dist')
        if not isinstance(dist, dict):
            return None
        m, t = dist.get('stable_m'), dist.get('stable_t_ns')
        if not _is_int(m) or not _is_int(t) or (now_ns - t) / 1e6 > self._p['fresh_ms']:
            return None
        return m

    def _segment(self, bb, look_total: int) -> None:
        full = self._full
        sep = look_units(self._card, self._p['min_sep_deg'])
        options = [(o, (look_total + look_units(self._card, o)) % full) for o in self._offsets]

        def room(item) -> int:
            return min((_circle(item[1], t, full) for t in self._tried), default=full)

        offset, target = next((c for c in options if room(c) >= sep), None) or max(options, key=room)
        # 지금 서 있던 방향(맴돌던 쪽)도 가 본 것으로 친다(이미 기억한 방향 가까이면 칸을 쓰지 않는다)
        here = look_total % full
        if all(_circle(here, t, full) >= sep for t in self._tried):
            self._tried.append(here)
        self._tried = (self._tried + [target])[-MEMORY:]
        self._seg += 1
        self._seg_left_ms = self._p['segment_ms']
        bb.set('upper_escape', {'active': True, 'seg': self._seg, 'target': target, 'hand': self._hand, 'n': self._n})
        self._emit(SRC, 'upper_escape_seg', {'n': self._n, 'seg': self._seg, 'offset': offset})

    def _end(self, bb, reason: str) -> None:
        self._left_ms = 0.0
        self._ends.clear()
        self._hold_up, self._gone_ms, self._unk_ms, self._up_ms, self._hand, self._obj_id = False, 0.0, 0.0, 0.0, 1, None
        self._stall_ms, self._min_m, self._over_ns, self._close = 0.0, None, None, False
        bb.set('upper_escape', {'active': False, 'seg': self._seg, 'target': None, 'hand': 1})
        self._emit(SRC, 'upper_escape_end', {'n': self._n, 'reason': reason})

    def stats(self) -> dict:
        return {'escapes': self._n, 'segments': self._seg, 'active': self._left_ms > 0}


def upper_escape_active(ctx) -> bool:
    """벗어나기가 켜져 있고 지금 전투 신호가 켜져 있지 않다(전투 중에 아래로 넘어온 틱은 예전 가지 그대로)."""
    state = ctx.snap.get('upper_escape')
    signals = getattr(ctx.snap.get('obs'), 'signals', None)
    if isinstance(signals, Mapping) and signals.get('combat') is True:
        return False
    return isinstance(state, dict) and state.get('active') is True


def upper_unstick_pending(ctx) -> bool:
    """벗어나기 구간의 빠져나오기 걸음을 아직 끝내지 않았다(전투 중이면 거짓)."""
    return upper_escape_active(ctx) and ctx.snap.get('upper_unstick_done') != ctx.snap.get('upper_escape')['seg']


def upper_unstick_done(ctx) -> Status:
    """지금 구간의 빠져나오기를 끝냈다고 적는다."""
    state = ctx.snap.get('upper_escape')
    if not isinstance(state, dict):
        return Status.FAILURE
    ctx.bb.set('upper_unstick_done', state.get('seg'))
    ctx.emit(SRC, 'upper_unstick', {'seg': state.get('seg')})
    return Status.SUCCESS


class UpperTurn:
    """벗어나기 구간마다 한 번 목표 몸 방위로 돈다. 돌았으면(또는 이미 돈 구간이면) SUCCESS."""

    def __init__(self) -> None:
        self._done = 0

    def start(self, ctx) -> None:
        pass

    def tick(self, ctx) -> Status:
        state = ctx.snap.get('upper_escape')
        if not isinstance(state, dict) or state.get('active') is not True:
            return Status.FAILURE
        seg, target = state.get('seg'), state.get('target')
        if seg == self._done:
            return Status.SUCCESS
        total = getattr(ctx.actuator, 'look_dx_total', None)
        full = look_units(ctx.services.get('card'), 360)
        if not _is_int(total) or not _is_int(target) or full <= 0:
            return Status.FAILURE
        delta = (target - total) % full
        if delta > full // 2:
            delta -= full
        if not _send_look(ctx, delta):
            return Status.FAILURE
        self._done = seg
        return Status.SUCCESS

    def halt(self, ctx) -> None:
        pass


def register_upper_leaves(registry: Registry) -> None:
    from agent.runtime.mission_floor import register_floor_leaves
    register_floor_leaves(registry)
    registry.register_condition('upper_escape_active', upper_escape_active)
    registry.register_action('upper_turn', UpperTurn)
    registry.register_condition('upper_unstick_pending', upper_unstick_pending)
    registry.register_action('upper_unstick_done', upper_unstick_done, instant=True)
