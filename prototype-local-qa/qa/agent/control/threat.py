"""위협 대응 제어기의 순수 코어(정책 fight): 세계 방위 표적 트랙, 시점·옆걸음·발사의 단일 중재기, 발사 규칙.

표준 라이브러리만 쓴다. 블랙보드·Intent·카드 객체를 모른다: 어댑터가 틱마다 Inputs를 만들고 Command를 입력으로 바꾼다.
각도는 도(yaw +오른쪽, pitch +아래), 시각은 ns다. Seen의 yaw·pitch는 그 프레임의 조준선에서 잰 각이고, box는 화면 비율 (x0, y0, x1, y1)이다.
yaw_at_frame·pitch_at_frame은 그 프레임에 반영된 몸 시점(어댑터가 lag_ms를 넣어 잰다), yaw_now·pitch_now는 보낸 이동까지 센 지금 시점이다.
pitch는 수평이 0이다.

트랙: 세계 방위(yaw_at_frame + Seen.yaw)가 gate_deg 안인 가장 가까운 트랙에 붙인다(둘 다 박스가 있으면 IoU도). 해골이 먼저 붙는다.
  마지막으로 본 뒤 memory_ms까지 기억한다. 적대 근거는 src 'marker'(게임 적 표시)의 hostile과, 이번 관측에 보인 지금 표적이 정렬된 채
  조준선 빨강이 이어지는 것이다(뒤의 것은 tap 근거가 아니다). 기존 갈매기표 발사 문(U3)을 채운 'weak'(hostile True)도 적대 근거다. 마름모(occluded)는 트랙이 아니고 찾아 돌기만 한다.
시점: 새 관측(frame_id)마다 많아야 한 번 돈다. 우선순위는 보이는 새 적대 표적 > 약속한 찾기 > 피격 찾기 > 기억한 적대 표적 >
  마름모 찾기 > 적대가 아닌 표적. 찾기(피격·기억·마름모)를 시작하면 한 번에 크게 돌고 seek_hold_ms 동안 다른 찾기를 받지 않는다.
  조준선 빨강인 관측과 그 뒤 RED_KEEP_MS 동안은 FIRE_TURN_DEG보다 큰 회전을 하지 않고 새 찾기도 시작하지 않는다. 빨강이 red_streak
  이어지면 하던 찾기를 버린다.
발사: 근거는 조준선 빨강 연속(hold)과, 이번 프레임의 해골이 붙은 정렬된 트랙(tap), U3 문을 채운 갈매기표가 붙고 CHEVRON_ALIGN_DEG 안인
  트랙(tap, chevron_ok)뿐이다. 탐지기·마름모·문을 못 채운 갈매기표만으로는 쏘지 않는다.
  hold_ok·tap_ok(화면·생존·탄약·안전 문·청록 잠금·간격·누름 중)는 어댑터가 계산해 넘긴다. 둘 다 새 관측에서 회전이 FIRE_TURN_DEG 이하일 때만 낸다.

Command.events는 (사건 이름, 자료) 쌍이다: ctrl_track{id, kind new|switch|drop|reacquire, src, hostile, world_yaw}(지금 표적의 변화만),
ctrl_seek{to memory|hit|occluded, deg}. ctrl_start·ctrl_end·ctrl_fire는 어댑터가 낸다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Any, Optional

POLICY = 'fight'
SOURCES = ('det', 'marker', 'weak', 'occluded')

FIRE_TURN_DEG = 2.0                    # 이번 회전(가로·세로 합친 크기)이 이보다 크면 hold도 tap도 없다
REVERSE_MARGIN_DEG = 0.5               # 반대 회전을 막을 때 허용하는 미세 조준은 reverse.min_deg - 이 값(5 → 4.5)
SCREEN_EDGE_DEG = 5.0                  # |방위 - 몸|이 hfov/2 - 이 값보다 작으면 화면 안
UNSEEN_MS = 400                        # 지금 표적을 이보다 오래 못 보면 바꿀 수 있고, 다시 보면 reacquire
RECENT_HOSTILE_MS = 500                # 지금 표적이 이 안에 적대였으면 더 가깝다는 이유로 바꾸지 않는다
STRAFE_SEEN_MS = 1000                  # 적대 표적을 이 안에 본 때만 옆걸음
STRAFE_RESUME_MS = 1000                # 멈춘 뒤 이 안에 다시 걸으면 같은 쪽(a↔d 되돌림을 만들지 않는다)
BLOCKED_FLIP_MS = 300                  # 누른 지 이만큼 지나 막혔으면 반대쪽(막힘 한 번에 한 번)
SIDE_MARGIN = 0.2                      # 좌우 트임 차이가 이 이상일 때만 깊이로 고른다
HOLD_LIVE_MS = 500                     # hold를 낸 뒤 이 안이면 누르고 있을 수 있다고 보고 release를 낸다(감시기 누름 상한)
ASPECT = 9.0 / 16.0                    # 박스 세로 각 환산에 쓰는 화면 비
RED_KEEP_MS = 250                  # 조준선 빨강이 한두 관측 깜박여도 이 시간 동안은 빨강으로 보고 다른 곳으로 돌지 않는다
SEEK_STEP_DEG = 180.0                  # 찾기(피격·기억·마름모) 회전의 한 번 상한(조준의 max_step_deg와 따로)
CHEVRON_ALIGN_DEG = 2.0               # 갈매기표 탭은 표시가 이 안(align_deg가 더 좁으면 그쪽)일 때만
CHEVRON_KEEP_MS = 1000                # 갈매기표만의 적대 근거는 마지막으로 문을 채운 관측 뒤 이만큼(카드 lost_ms 언저리)
MS = 1_000_000

# 카드 mission.threat의 하위 절: 이름 -> (하한, 상한, Params 필드)
_FIELDS = {
    'aim': {'deadzone_deg': (0.2, 5, 'deadzone_deg'), 'gain': (0.2, 1.0, 'gain'),
            'max_step_deg': (5, 60, 'max_step_deg'), 'lag_ms': (0, 200, 'lag_ms')},
    'reverse': {'window_ms': (200, 3000, 'window_ms'), 'min_deg': (1, 20, 'min_deg'),
                'confirm_deg': (2, 30, 'confirm_deg'), 'confirm_obs': (1, 4, 'confirm_obs')},
    'track': {'memory_ms': (300, 6000, 'memory_ms'), 'gate_deg': (2, 30, 'gate_deg'), 'iou': (0, 1, 'iou'),
              'dwell_ms': (0, 3000, 'dwell_ms'), 'switch_deg': (0, 45, 'switch_deg'),
              'unconfirmed_ms': (500, 10000, 'unconfirmed_ms'), 'ignore_ms': (0, 60000, 'ignore_ms'),
              'max_age_ms': (50, 1000, 'max_age_ms')},
    'strafe': {'min_ms': (300, 5000, 'strafe_min_ms'), 'max_ms': (300, 8000, 'strafe_max_ms'),
               'lease_ms': (100, 500, 'lease_ms')},
}


@dataclass(frozen=True)
class Params:
    # mission.threat.aim
    deadzone_deg: float = 1.5
    gain: float = 0.7
    max_step_deg: float = 25.0
    lag_ms: float = 60.0               # 어댑터가 yaw_at_frame을 잴 때 쓴다
    # mission.threat.reverse
    window_ms: float = 1000.0
    min_deg: float = 5.0
    confirm_deg: float = 8.0
    confirm_obs: int = 2
    # mission.threat.track
    memory_ms: float = 2500.0
    gate_deg: float = 8.0
    iou: float = 0.3
    dwell_ms: float = 700.0
    switch_deg: float = 10.0
    unconfirmed_ms: float = 3000.0
    ignore_ms: float = 10000.0
    max_age_ms: float = 250.0          # 어댑터가 탐지기 목록의 나이를 거를 때 쓴다
    # mission.threat.strafe(절이 없으면 옆걸음 없음)
    strafe: bool = False
    strafe_min_ms: float = 1100.0
    strafe_max_ms: float = 1600.0
    lease_ms: float = 300.0            # 어댑터의 hold 임대 시간
    # 카드의 다른 절에서 오는 값(어댑터가 채운다)
    hfov_deg: float = 80.0
    align_deg: float = 5.0
    max_pitch_deg: float = 20.0
    red_streak: int = 2
    hit_min_deg: float = 60.0
    hit_gain: float = 0.5
    hit_behind_gain: float = 1.0
    hit_gap_ms: float = 4000.0
    seek_hold_ms: float = 1500.0       # hit_turn.hold_ms
    target_ms: float = 1000.0          # hit_turn.target_ms: 적대 근거가 이 안이면 '새 적대 표적'

    @classmethod
    def from_spec(cls, spec: Any, **card: Any) -> 'Params':
        """mission.threat 절에서 만든다. 없거나 범위 밖인 값은 기본값. card는 절 밖의 카드 값(hfov_deg, align_deg 등)이다.
        enabled·policy는 보지 않는다(켤지는 어댑터가 정한다)."""
        values = dict(card)
        spec = spec if isinstance(spec, dict) else {}
        for section, fields in _FIELDS.items():
            clause = spec.get(section)
            if not isinstance(clause, dict):
                continue
            if section == 'strafe':
                values['strafe'] = True
            for name, (lo, hi, field) in fields.items():
                v = clause.get(name)
                if _within(v, lo, hi) and (name != 'confirm_obs' or v == int(v)):
                    values[field] = int(v) if name == 'confirm_obs' else float(v)
        params = cls(**values)
        if params.strafe_max_ms < params.strafe_min_ms:
            values['strafe_max_ms'] = params.strafe_min_ms
            params = cls(**values)
        return params


@dataclass(frozen=True)
class Seen:
    yaw: float
    pitch: Optional[float]
    src: str                           # 'det'|'marker'|'weak'|'occluded'
    hostile: bool                      # 'marker'(enemy_seen)와, 기존 갈매기표 발사 문(U3)을 채운 'weak'만 True
    score: float = 1.0
    box: Optional[tuple] = None


@dataclass(frozen=True)
class Inputs:
    now_ns: int
    frame_t_ns: Optional[int]
    frame_id: Optional[int]
    new_frame: bool
    yaw_now: float
    yaw_at_frame: float
    pitch_now: float
    pitch_at_frame: float
    seen: tuple
    reticle: Optional[str]
    red_streak: int
    hit_deg: Optional[float]           # 연속 관측 문(hit_turn.streak 등)을 통과한 피격 호 각. 아니면 None
    hit_behind: bool
    target_recent: bool
    hold_ok: bool
    tap_ok: bool
    side_open: tuple                   # (왼쪽, 오른쪽) 트임, 모르면 None
    blocked: bool
    rest: bool                         # 입력 쉼·거부 백오프
    chevron_ok: bool = False           # 갈매기표 탭의 문(몸·청록·간격·정렬·U3)이 모두 열렸다


@dataclass(frozen=True)
class Command:
    dyaw_deg: float = 0.0
    dpitch_deg: float = 0.0
    strafe: Optional[str] = None       # 'left'|'right'|None
    trigger: str = 'none'              # 'none'|'hold'|'tap'|'release'
    mode: str = 'idle'                 # 'track'|'seek'|'idle'
    track_id: Optional[int] = None
    why: str = ''                      # hold는 'red', tap은 'marker', 그 밖은 'track'|'memory'|'hit'|'occluded'|'rest'|''
    events: tuple = ()
    aim_err: Optional[tuple] = None    # mode 'track'일 때 보상한 (yaw, pitch|None) 오차(회전 전). 어댑터의 청록 잠금·ctrl_fire용


@dataclass
class _Track:
    id: int
    yaw: float                         # 세계 방위
    pitch: Optional[float]             # 세계 pitch
    first_ns: int
    last_seen_ns: int
    frame_id: Optional[int] = None     # 마지막으로 본 관측
    hostile_ns: Optional[int] = None
    src: str = 'det'
    box: Optional[tuple] = None        # 마지막 관측의 박스(세계 각)
    marker_frame: Optional[int] = None # 해골이 마지막으로 붙은 관측
    chevron_frame: Optional[int] = None  # 발사 문을 채운 갈매기표가 마지막으로 붙은 관측
    by_chevron: bool = False           # 적대 근거가 갈매기표뿐이다: 곧 풀리고, 화면 밖 찾기·옆걸음의 근거가 아니다
    aimed_ns: int = 0                  # 적대 확인 없이 겨눈 누적 시간
    ignore_until_ns: Optional[int] = None


# ---------------------------------------------------------------- 도우미

def _finite(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _within(v: Any, lo: float, hi: float) -> bool:
    return _finite(v) and lo <= v <= hi


def _since_ms(now_ns: int, t_ns: int) -> float:
    return (now_ns - t_ns) / MS


def _wrap(deg: float) -> float:
    """-180 이상 180 미만으로 감는다."""
    return (deg + 180.0) % 360.0 - 180.0


def _screen_deg(v: float, half_tan: float) -> float:
    """화면 비율 좌표(0..1)의 중심에서 잰 각."""
    return math.degrees(math.atan((2.0 * v - 1.0) * half_tan))


def _iou(a: tuple, b: tuple) -> float:
    """각도 박스 (yaw0, pitch0, yaw1, pitch1) 둘의 IoU. yaw는 360도를 감아 맞춘다."""
    shift = 360.0 * round((a[0] + a[2] - b[0] - b[2]) / 720.0)
    w = min(a[2], b[2] + shift) - max(a[0], b[0] + shift)
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def _pitch_err(track: _Track, inp: Inputs) -> Optional[float]:
    return None if track.pitch is None else track.pitch - inp.pitch_now


def _open_side(side_open: tuple) -> Optional[str]:
    """트인 쪽. 신호가 없거나 차이가 SIDE_MARGIN보다 작으면 None."""
    left, right = side_open
    if not _finite(left) or not _finite(right):
        return None
    diff = round(right - left, 3)
    if diff >= SIDE_MARGIN:
        return 'right'
    return 'left' if -diff >= SIDE_MARGIN else None


def check(spec: Any) -> list[str]:
    """카드 mission.threat 절의 문제 목록. 비었으면 통과. enabled false는 문제가 아니다."""
    if not isinstance(spec, dict):
        return ['mission.threat: 객체가 아니다']
    out = []
    if 'enabled' in spec and not isinstance(spec['enabled'], bool):
        out.append('mission.threat.enabled: true 또는 false여야 한다')
    policy = spec.get('policy')
    if policy == 'evade':
        out.append('mission.threat.policy: "evade"는 이번 범위 밖이다')
    elif policy != POLICY:
        out.append(f'mission.threat.policy: "{POLICY}"여야 한다')
    for section, fields in _FIELDS.items():
        if section not in spec:
            continue
        clause = spec[section]
        if not isinstance(clause, dict):
            out.append(f'mission.threat.{section}: 객체가 아니다')
            continue
        for name, (lo, hi, _) in fields.items():
            if name not in clause:
                continue
            v = clause[name]
            if not _within(v, lo, hi):
                out.append(f'mission.threat.{section}.{name}: {lo}~{hi}의 수여야 한다')
            elif name == 'confirm_obs' and v != int(v):
                out.append(f'mission.threat.{section}.{name}: 정수여야 한다')
        if section == 'strafe':
            low, high = clause.get('min_ms', Params.strafe_min_ms), clause.get('max_ms', Params.strafe_max_ms)
            if _finite(low) and _finite(high) and high < low:
                out.append('mission.threat.strafe.max_ms: min_ms 이상이어야 한다')
    return out


# ---------------------------------------------------------------- 코어

class ThreatCore:
    def __init__(self, params: Params) -> None:
        self.params = params
        self.reset()

    def reset(self) -> None:
        self._tracks: dict[int, _Track] = {}
        self._next_id = 1
        self._cur: Optional[int] = None            # 지금 표적
        self._cur_ns = 0                           # 그 표적을 잡은 시각
        self._aimed: Optional[int] = None          # 앞 틱에 겨눈 트랙
        self._last_ns = 0
        self._frame: Optional[int] = None          # 마지막으로 처리한 관측
        self._seek: Optional[dict] = None          # {'to', 'yaw'(세계 방위), 'until_ns'}
        self._hit_ns: Optional[int] = None         # 마지막 피격 찾기 시작
        self._big: Optional[tuple] = None          # 마지막 큰 가로 회전 (시각, 부호)
        self._opposed = 0                          # 그 반대쪽 큰 오차를 본 연속 새 관측 수
        self._side: Optional[str] = None
        self._side_ns = 0
        self._last_side: Optional[str] = None
        self._stop_ns = 0
        self._flipped = False                      # 지금 막힘에서 이미 한 번 바꿨다
        self._red_ns: Optional[int] = None         # 조준선 빨강을 마지막으로 본 새 관측
        self._hold_ns: Optional[int] = None        # 마지막으로 낸 hold(release를 내면 지운다)
        self._stats = {'tracks': 0, 'drops': 0, 'switches': 0, 'reacquires': 0, 'seeks': 0}

    def stats(self) -> dict:
        return dict(self._stats)

    def step(self, inp: Inputs) -> Command:
        events: list = []
        now = inp.now_ns
        new = bool(inp.new_frame) and inp.frame_id is not None and inp.frame_id != self._frame
        self._expire(now, events)
        if new:
            self._frame = inp.frame_id
            if inp.reticle == 'red':
                self._red_ns = now
                if inp.red_streak >= self.params.red_streak:
                    self._seek = None                  # 연속 빨강: 적 위에 있다. 하던 찾기도 그만둔다(한 관측 깜박임은 남긴다)
            self._observe(inp, events)
            self._confirm_by_red(inp)
        self._limit_unconfirmed(inp, events)
        self._end_seek(now, events)
        self._select(inp, events)
        mode, why, yaw, pitch = 'idle', 'rest', None, None
        dyaw = dpitch = 0.0
        if inp.rest:
            self._opposed = 0
        else:
            mode, why, yaw, pitch = self._intent(inp, new, events)
            if new:
                big, opposed = self._big, self._opposed
                dyaw, dpitch = self._turn(inp, mode, why, yaw, pitch)
                if self._on_red(inp) and math.hypot(dyaw, dpitch) > FIRE_TURN_DEG:
                    dyaw = dpitch = 0.0                # 조준선이 적 위(빨강)면 다른 표적으로 돌지 않는다
                    self._big, self._opposed = big, opposed
        strafe = self._strafe(inp)
        trigger, evidence = self._trigger(inp, new, math.hypot(dyaw, dpitch))
        track_id = self._cur if mode == 'track' or why == 'memory' else None
        self._aimed, self._last_ns = track_id, now
        return Command(dyaw, dpitch, strafe, trigger, mode, track_id, evidence or why, tuple(events),
                       (yaw, pitch) if mode == 'track' else None)

    # ------------------------------------------------------------ 트랙

    def _visible(self, t: _Track) -> bool:
        return t.frame_id == self._frame

    def _fresh(self, t: _Track, now: int) -> bool:
        return t.hostile_ns is not None and _since_ms(now, t.hostile_ns) <= self.params.target_ms

    @staticmethod
    def _ignored(t: _Track, now: int) -> bool:
        return t.ignore_until_ns is not None and now < t.ignore_until_ns

    def _event(self, t: _Track, kind: str) -> tuple:
        return ('ctrl_track', {'id': t.id, 'kind': kind, 'src': t.src, 'hostile': t.hostile_ns is not None,
                               'world_yaw': t.yaw})

    def _drop(self, t: _Track, events: list) -> None:
        self._stats['drops'] += 1
        events.append(self._event(t, 'drop'))
        self._cur = None

    def _expire(self, now: int, events: list) -> None:
        """memory_ms 넘게 못 본 트랙을 지운다. 무시 중인 트랙은 무시가 끝날 때까지 둔다."""
        for t in list(self._tracks.values()):
            if t.by_chevron and _since_ms(now, t.hostile_ns) > CHEVRON_KEEP_MS:
                t.hostile_ns, t.by_chevron = None, False
            if _since_ms(now, t.last_seen_ns) <= self.params.memory_ms or self._ignored(t, now):
                continue
            if t.id == self._cur:
                self._drop(t, events)
            del self._tracks[t.id]

    def _world_box(self, box: Any, inp: Inputs) -> Optional[tuple]:
        if not (isinstance(box, (tuple, list)) and len(box) == 4 and all(_finite(v) for v in box)):
            return None
        x0, y0, x1, y1 = box
        if x1 <= x0 or y1 <= y0:
            return None
        half = math.tan(math.radians(self.params.hfov_deg) / 2.0)
        return (inp.yaw_at_frame + _screen_deg(x0, half), inp.pitch_at_frame + _screen_deg(y0, half * ASPECT),
                inp.yaw_at_frame + _screen_deg(x1, half), inp.pitch_at_frame + _screen_deg(y1, half * ASPECT))

    def _observe(self, inp: Inputs, events: list) -> None:
        """새 관측의 표적을 트랙에 잇거나 새로 만든다. 트랙 하나는 한 관측에서 표적 하나만 받는다."""
        p, now = self.params, inp.now_ns
        items = [(s, inp.yaw_at_frame + s.yaw, inp.pitch_at_frame + s.pitch if _finite(s.pitch) else None,
                  self._world_box(s.box, inp))
                 for s in inp.seen if s.src in SOURCES and s.src != 'occluded' and _finite(s.yaw)]
        pairs = []
        for i, (s, yaw, _, box) in enumerate(items):
            for t in self._tracks.values():
                off = abs(_wrap(yaw - t.yaw))
                if off <= p.gate_deg and (box is None or t.box is None or _iou(box, t.box) >= p.iou):
                    pairs.append((s.src != 'marker', off, i, t.id))
        matched: dict[int, int] = {}
        for _, _, i, tid in sorted(pairs):
            if i not in matched and tid not in matched.values():
                matched[i] = tid
        for i, (s, yaw, pitch, box) in enumerate(items):
            t = self._tracks.get(matched.get(i))
            if t is None:
                t = _Track(self._next_id, yaw, pitch, now, now)
                self._tracks[t.id] = t
                self._next_id += 1
                self._stats['tracks'] += 1
            gap = _since_ms(now, t.last_seen_ns)
            t.yaw, t.box, t.src, t.last_seen_ns, t.frame_id = yaw, box, s.src, now, inp.frame_id
            if pitch is not None:
                t.pitch = pitch
            if s.src == 'marker' and s.hostile is True:
                self._mark_hostile(t, now)
                if pitch is not None:
                    t.marker_frame = inp.frame_id
            elif s.src == 'weak' and s.hostile is True:
                if t.hostile_ns is None or t.by_chevron:     # 해골·빨강의 적대는 갈매기표가 늘리지 않는다
                    self._mark_hostile(t, now)
                    t.by_chevron = True
                if pitch is not None:
                    t.chevron_frame = inp.frame_id
            if t.id == self._cur and gap > UNSEEN_MS:
                self._stats['reacquires'] += 1
                events.append(self._event(t, 'reacquire'))

    @staticmethod
    def _mark_hostile(t: _Track, now: int) -> None:
        t.hostile_ns, t.aimed_ns, t.ignore_until_ns, t.by_chevron = now, 0, None, False

    def _on_red(self, inp: Inputs) -> bool:
        return inp.reticle == 'red' or (self._red_ns is not None and _since_ms(inp.now_ns, self._red_ns) <= RED_KEEP_MS)

    def _aligned(self, t: _Track, inp: Inputs) -> bool:
        """보상한 오차가 가로·세로 align_deg 안이다. pitch를 모르면 거짓."""
        limit = self.params.align_deg
        return (t.pitch is not None and abs(_wrap(t.yaw - inp.yaw_now)) <= limit
                and abs(t.pitch - inp.pitch_now) <= limit)

    def _confirm_by_red(self, inp: Inputs) -> None:
        """지금 표적이 이번 관측에 보이고 정렬돼 있고 조준선 빨강이 red_streak 이상 이어지면 적대 확인으로 친다.
        해골이 붙은 것은 아니므로 tap 근거는 되지 않는다."""
        t = self._tracks.get(self._cur)
        if (t is not None and self._visible(t) and inp.reticle == 'red' and inp.red_streak >= self.params.red_streak
                and self._aligned(t, inp)):
            self._mark_hostile(t, inp.now_ns)

    def _limit_unconfirmed(self, inp: Inputs, events: list) -> None:
        """적대가 확인되지 않은 트랙은 unconfirmed_ms까지만 겨누고 그 뒤 ignore_ms 동안 무시한다(민간인 고착 방지)."""
        t = self._tracks.get(self._cur)
        if t is None or t.hostile_ns is not None or inp.rest or self._aimed != t.id:
            return
        t.aimed_ns += inp.now_ns - self._last_ns
        if t.aimed_ns >= self.params.unconfirmed_ms * MS:
            t.aimed_ns = 0
            t.ignore_until_ns = inp.now_ns + int(self.params.ignore_ms * MS)
            self._drop(t, events)

    def _off(self, t: _Track, inp: Inputs) -> float:
        """조준선에서 떨어진 각."""
        return math.hypot(_wrap(t.yaw - inp.yaw_now), _pitch_err(t, inp) or 0.0)

    def _better(self, t: _Track, cur: _Track, inp: Inputs) -> bool:
        """머무는 시간이 지난 지금 표적을 t로 바꿀 이유가 있다."""
        now = inp.now_ns
        if _since_ms(now, cur.last_seen_ns) > UNSEEN_MS:
            return True
        if cur.hostile_ns is None:
            return t.hostile_ns is not None or self._off(cur, inp) - self._off(t, inp) >= self.params.switch_deg
        if t.hostile_ns is None or _since_ms(now, cur.hostile_ns) <= RECENT_HOSTILE_MS:
            return False                               # 적대였던 표적을 적대가 아닌 것으로 바꾸지 않는다
        return self._off(cur, inp) - self._off(t, inp) >= self.params.switch_deg

    def _select(self, inp: Inputs, events: list) -> None:
        """지금 표적을 고른다. 새로 고르는 것은 이번 관측에 보이고 무시 중이 아닌 트랙이다."""
        now = inp.now_ns
        seen = [t for t in self._tracks.values()
                if t.id != self._cur and self._visible(t) and not self._ignored(t, now)]
        if not seen:
            return
        cur = self._tracks.get(self._cur)
        if cur is None:
            picks = seen
        elif self._seek is not None and not (self._visible(cur) and self._fresh(cur, now)):
            picks = [t for t in seen if self._fresh(t, now)]      # 찾는 중에는 보이는 적대 표적으로만(머무는 시간과 상관없이)
        elif _since_ms(now, self._cur_ns) < self.params.dwell_ms:
            picks = [t for t in seen if cur.hostile_ns is None and self._fresh(t, now)]   # 적대 아닌 표적은 바로 놓는다
        else:
            picks = [t for t in seen if self._better(t, cur, inp)]
        if not picks:
            return
        t = min(picks, key=lambda c: (c.hostile_ns is None, self._off(c, inp), c.id))
        kind = 'new' if cur is None else 'switch'
        if cur is not None:
            self._stats['switches'] += 1
        self._cur, self._cur_ns = t.id, now
        events.append(self._event(t, kind))

    # ------------------------------------------------------------ 시점

    def _start_seek(self, to: str, yaw: float, inp: Inputs, events: list) -> None:
        self._seek = {'to': to, 'yaw': yaw, 'until_ns': inp.now_ns + int(self.params.seek_hold_ms * MS)}
        self._stats['seeks'] += 1
        events.append(('ctrl_seek', {'to': to, 'deg': _wrap(yaw - inp.yaw_now)}))

    def _end_seek(self, now: int, events: list) -> None:
        """약속 시간이 끝난 찾기를 지운다. 피격 찾기 뒤에 안 보이는 옛 표적은 버린다(도로 돌아가지 않게)."""
        if self._seek is None or now < self._seek['until_ns']:
            return
        t = self._tracks.get(self._cur)
        if self._seek['to'] == 'hit' and t is not None and not self._visible(t):
            self._drop(t, events)
        self._seek = None

    def _start_hit_seek(self, inp: Inputs, events: list) -> None:
        p, deg = self.params, inp.hit_deg
        if self._on_red(inp) or not _finite(deg) or abs(deg) <= p.hit_min_deg or inp.target_recent:
            return
        if self._hit_ns is not None and _since_ms(inp.now_ns, self._hit_ns) < p.hit_gap_ms:
            return
        self._hit_ns = inp.now_ns
        gain = p.hit_behind_gain if inp.hit_behind else p.hit_gain
        self._start_seek('hit', inp.yaw_at_frame + deg * gain, inp, events)

    def _start_occluded_seek(self, inp: Inputs, events: list) -> None:
        """조준선에서 align_deg 넘게 벗어난 가장 가까운 마름모 쪽으로 찾기를 시작한다."""
        if self._on_red(inp):
            return
        yaws = [inp.yaw_at_frame + s.yaw for s in inp.seen if s.src == 'occluded' and _finite(s.yaw)]
        yaws = [y for y in yaws if abs(_wrap(y - inp.yaw_now)) > self.params.align_deg]
        if yaws:
            self._start_seek('occluded', min(yaws, key=lambda y: abs(_wrap(y - inp.yaw_now))), inp, events)

    def _seeking(self, inp: Inputs) -> tuple:
        return 'seek', self._seek['to'], _wrap(self._seek['yaw'] - inp.yaw_now), None

    def _follow(self, t: _Track, inp: Inputs, events: list) -> tuple:
        """보이거나 방위가 화면 안이면 겨눈다. 화면 밖의 안 보이는 표적은 적대였을 때만 찾아 돈다."""
        yaw = _wrap(t.yaw - inp.yaw_now)
        visible = self._visible(t)
        if visible or abs(yaw) < self.params.hfov_deg / 2.0 - SCREEN_EDGE_DEG:
            return 'track', 'track' if visible else 'memory', yaw, _pitch_err(t, inp)
        if t.hostile_ns is None or t.by_chevron or self._on_red(inp):
            return 'idle', '', None, None
        self._start_seek('memory', t.yaw, inp, events)
        return self._seeking(inp)

    def _intent(self, inp: Inputs, new: bool, events: list) -> tuple:
        """이번 틱의 시점 목적 (mode, why, yaw 오차, pitch 오차). 겨눌 것이 없으면 ('idle', '', None, None)."""
        now = inp.now_ns
        cur = self._tracks.get(self._cur)
        if cur is not None and self._visible(cur) and (
                self._fresh(cur, now)
                or (self._seek is not None and self._seek['to'] == 'memory' and cur.hostile_ns is not None)):
            self._seek = None                          # 보이는 적대 표적: 찾기를 끊고 겨눈다
            return self._follow(cur, inp, events)
        if self._seek is None and new:
            self._start_hit_seek(inp, events)
        if self._seek is not None:
            return self._seeking(inp)
        if cur is not None and cur.hostile_ns is not None:
            return self._follow(cur, inp, events)
        if new:
            self._start_occluded_seek(inp, events)
            if self._seek is not None:
                return self._seeking(inp)
        if cur is not None:
            return self._follow(cur, inp, events)
        return 'idle', '', None, None

    def _step(self, err: float, gain: float, cap: Optional[float] = None) -> float:
        p = self.params
        if abs(err) <= p.deadzone_deg:
            return 0.0
        cap = p.max_step_deg if cap is None else cap
        return max(-cap, min(cap, err * gain))

    def _reverse(self, now: int, turn: float, err: float, observed: bool) -> float:
        """반전 히스테리시스: window_ms 안에는 마지막 큰 회전의 반대쪽으로 크게 돌지 않는다. 예외는 confirm_deg 이상의
        반대 오차를 표적을 본 새 관측에서 confirm_obs번 이어 본 때다. 찾기는 확인이 되지 않는다(window_ms가 지나야 크게 돈다)."""
        p = self.params
        opposite = self._big is not None and err * self._big[1] < 0
        self._opposed = self._opposed + 1 if opposite and observed and abs(err) >= p.confirm_deg else 0
        fine = max(0.0, p.min_deg - REVERSE_MARGIN_DEG)
        if (opposite and _since_ms(now, self._big[0]) <= p.window_ms and abs(turn) > fine
                and self._opposed < p.confirm_obs):
            turn = math.copysign(fine, turn)
        if abs(turn) >= p.min_deg:
            self._big = (now, math.copysign(1.0, turn))
            self._opposed = 0
        return turn

    def _turn(self, inp: Inputs, mode: str, why: str, yaw: Optional[float], pitch: Optional[float]) -> tuple:
        """새 관측 하나의 회전 (dyaw, dpitch). 찾기의 목표 각에는 gain을 곱하지 않는다."""
        if yaw is None:
            self._opposed = 0
            return 0.0, 0.0
        gain = 1.0 if mode == 'seek' else self.params.gain
        cap = SEEK_STEP_DEG if mode == 'seek' else None      # 찾기는 한 번에 크게 돈다(약속 동안 다시 돌지 않게)
        dyaw = self._reverse(inp.now_ns, self._step(yaw, gain, cap), yaw, why == 'track')
        if pitch is None:
            return dyaw, 0.0
        dpitch, top = self._step(pitch, self.params.gain), self.params.max_pitch_deg
        if dpitch > 0:                                 # 수평에서 ±max_pitch_deg 밖으로 더 나가지 않는다
            return dyaw, min(dpitch, max(0.0, top - inp.pitch_now))
        return dyaw, max(dpitch, min(0.0, -top - inp.pitch_now))

    # ------------------------------------------------------------ 옆걸음과 발사

    def _go(self, side: str, now: int) -> None:
        self._side = self._last_side = side
        self._side_ns = now

    def _strafe(self, inp: Inputs) -> Optional[str]:
        """적대 표적을 STRAFE_SEEN_MS 안에 본 동안 한 방향을 strafe_min_ms~strafe_max_ms 유지한다."""
        p, now = self.params, inp.now_ns
        wanted = p.strafe and not inp.rest and any(
            t.hostile_ns is not None and not t.by_chevron and _since_ms(now, t.hostile_ns) <= STRAFE_SEEN_MS
            for t in self._tracks.values())
        if not inp.blocked:
            self._flipped = False
        if not wanted:
            if self._side is not None:
                self._side, self._stop_ns = None, now
            return None
        opened = _open_side(inp.side_open)
        other = {'left': 'right', 'right': 'left'}
        if self._side is None:
            if self._last_side is None:
                self._go(opened or 'left', now)
            elif _since_ms(now, self._stop_ns) <= STRAFE_RESUME_MS:
                self._go(self._last_side, now)
            else:
                self._go(opened or other[self._last_side], now)
            return self._side
        held = _since_ms(now, self._side_ns)
        if inp.blocked and not self._flipped and held >= BLOCKED_FLIP_MS:
            self._flipped = True
            self._go(other[self._side], now)
        elif held >= p.strafe_max_ms or (held >= p.strafe_min_ms and opened not in (None, self._side)):
            self._go(other[self._side], now)
        return self._side

    def _marker_aligned(self, inp: Inputs) -> bool:
        """지금 표적에 이번 관측의 해골이 붙어 있고 보상한 오차가 가로·세로 align_deg 안이다."""
        t = self._tracks.get(self._cur)
        return t is not None and t.marker_frame == self._frame and self._aligned(t, inp)

    def _chevron_aligned(self, inp: Inputs) -> bool:
        """지금 표적에 이번 관측의 갈매기표(U3 문을 채운 것)가 붙어 있고 보상한 오차가 CHEVRON_ALIGN_DEG 안이다."""
        t = self._tracks.get(self._cur)
        if t is None or t.chevron_frame != self._frame or t.pitch is None:
            return False
        limit = min(self.params.align_deg, CHEVRON_ALIGN_DEG)
        return abs(_wrap(t.yaw - inp.yaw_now)) <= limit and abs(t.pitch - inp.pitch_now) <= limit

    def _trigger(self, inp: Inputs, new: bool, turn: float) -> tuple:
        """(trigger, 발사 근거). 근거는 hold 'red', tap 'marker'|'chevron', 그 밖은 ''."""
        now = inp.now_ns
        calm = turn <= FIRE_TURN_DEG
        cyan = inp.reticle == 'cyan'
        if new and calm and not cyan and not inp.rest:
            if inp.hold_ok and inp.reticle == 'red' and inp.red_streak >= self.params.red_streak:
                self._hold_ns = now
                return 'hold', 'red'
            if inp.tap_ok and self._marker_aligned(inp):
                return 'tap', 'marker'
            if inp.chevron_ok and self._chevron_aligned(inp):
                return 'tap', 'chevron'
        if self._hold_ns is not None and (inp.rest or cyan or not calm):
            live = _since_ms(now, self._hold_ns) <= HOLD_LIVE_MS
            self._hold_ns = None
            if live:
                return 'release', ''
        return 'none', ''
