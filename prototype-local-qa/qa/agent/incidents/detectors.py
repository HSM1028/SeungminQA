"""버그 후보 탐지기. 사건 흐름을 받기만 하고 행동을 바꾸지 않는다.

각 탐지기는 feed(event) -> 후보 목록. 후보는
{'kind', 'severity', 't0_ns', 't1_ns', 'detail'} 이다.
같은 상황에서는 한 번만 내고, 상황이 풀리면 다시 낼 수 있다.
"""
from __future__ import annotations

from typing import Any, Optional

Candidate = dict

_MOTION_STILL = 0.001
_DARK_LIMIT = 0.97
_BEARING_MOVED = 20.0  # 도. 정지 탐지에서 시점 입력 직후 미니맵 경로 방향이 이만큼 바뀌면 화면이 움직였다


def _cand(kind: str, severity: str, t0_ns: int, t1_ns: int, **detail: Any) -> Candidate:
    return {'kind': kind, 'severity': severity, 't0_ns': t0_ns, 't1_ns': t1_ns, 'detail': detail}


def _num(x: Any) -> float:
    """숫자면 그 값, 아니면 0."""
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else 0.0


class Detector:
    INPUT_KINDS: tuple[str, ...] = ()
    CANDIDATE_KINDS: tuple[str, ...] = ()
    # 사건으로 규칙을 실제로 평가한 횟수. 사건 종류가 맞아도 게이트(화면 상태, 자료 부족, 창 안 참)에서
    # 건너뛴 것은 세지 않는다. 후보를 냈는지와는 상관없다. 하위 클래스는 평가하는 지점에서 += 1 한다.
    judged: int = 0
    # 탐지기가 스스로 걸러 내 내지 않은 후보 수(예: 검은 화면을 HUD가 보여 세지 않음). 파이프라인이
    # 탐지기별 suppressed(중복·상한으로 버린 후보)에 더한다. 거르는 규칙이 있는 탐지기만 += 1 한다.
    suppressed: int = 0

    def feed(self, event: dict) -> list[Candidate]:
        raise NotImplementedError


class TerrainStuckDetector(Detector):
    """복귀 사다리를 다 쓰고도 못 빠져나온 막힘."""

    INPUT_KINDS: tuple[str, ...] = ('recovery_start', 'recovery_end')
    CANDIDATE_KINDS: tuple[str, ...] = ('terrain_stuck',)

    def __init__(self) -> None:
        self._start_ns: Optional[int] = None

    def feed(self, event: dict) -> list[Candidate]:
        data = event.get('data') or {}
        if data.get('class') != 'stuck':
            return []
        kind = event.get('kind')
        if kind == 'recovery_start':
            self._start_ns = event['t_ns']
            return []
        if kind != 'recovery_end':
            return []
        self.judged += 1
        t0 = self._start_ns if self._start_ns is not None else event['t_ns']
        self._start_ns = None
        if data.get('ok') is not False:
            return []
        return [_cand('terrain_stuck', 'S2', t0, event['t_ns'], ms=data.get('ms'))]


class SoftlockDetector(Detector):
    """같은 (상태, 행동)의 기대 위반이 연속으로 이어지는 소프트락."""

    INPUT_KINDS: tuple[str, ...] = ('transition', 'expectation_violation')
    CANDIDATE_KINDS: tuple[str, ...] = ('softlock',)

    def __init__(self, threshold: int = 3) -> None:
        self._threshold = threshold
        self._runs: dict[tuple, dict] = {}  # key -> {'n', 't0', 'fired'}

    def feed(self, event: dict) -> list[Candidate]:
        kind = event.get('kind')
        data = event.get('data') or {}
        if kind == 'transition':
            if data.get('expected'):
                self._runs.pop((data.get('from'), data.get('action')), None)
            return []
        if kind != 'expectation_violation':
            return []
        self.judged += 1
        key = (data.get('state'), data.get('action'))
        run = self._runs.setdefault(key, {'n': 0, 't0': event['t_ns'], 'fired': False})
        run['n'] += 1
        if run['fired'] or run['n'] < self._threshold:
            return []
        run['fired'] = True
        return [_cand('softlock', 'S2', run['t0'], event['t_ns'],
                      state=key[0], action=key[1], count=run['n'],
                      expected=data.get('expected'), observed=data.get('observed'))]


class _BeliefClass:
    """belief_change로 현재 믿음의 부류를 따라간다."""

    def __init__(self) -> None:
        self.state_class: Optional[str] = None

    def update(self, event: dict) -> bool:
        if event.get('kind') != 'belief_change':
            return False
        self.state_class = (event.get('data') or {}).get('state_class')
        return True


class FreezeDetector(Detector):
    """게임플레이 중 화면이 seconds 넘게 멈춰 있고, 그동안의 입력이 효과가 없었던 정지.

    움직임 값은 signals.self_motion이 있으면 그것, 없으면 signals.motion이다(HUD·NPC 움직임에 안 속는다).
    믿음 부류가 gameplay일 때만 세고 그 밖(menu·dialog·dead·unknown·loading·cutscene·믿음 없음)은 초기화한다.
    정지 구간의 입력 증거는 키 누름(정지 전에 눌러 둔 키 포함)과 마우스 이동(looks)이다.
    프레임 상태는 구간 안의 perf_frame·perf_missing으로 stalled / normal / unknown이다.
    낸다: 구간의 첫 시점 입력 뒤 look_settle_s 넘게 화면이 그대로면(look_no_effect, 돌린 직후는 화면이 반응할
    시간이 없어 세지 않는다), 또는 keys > 0이면서 프레임이 stalled(frames_stalled)나
    unknown(keys_no_effect, 성능 수집 없음). keys만 있고 프레임이 normal이면 벽·고정 시점이므로 내지 않고
    정지가 이어지는 동안 계속 본다. 한 정지 구간에서 한 번만 낸다.
    경로가 보이는(route_visible) 두 관측 사이에 route_bearing이 _BEARING_MOVED도 넘게 바뀌었고 그 관측이 시점
    입력 뒤 look_settle_s 안이면 화면이 움직인 것으로 보고 구간을 끝낸다. 어두운 벽 앞에서는 움직임 값이 문턱
    아래여도 시점 이동마다 미니맵이 돈다(실측: 13차 20261205-044402 452~458초, −55 → −136 → 47도).
    시점 입력을 요구하는 까닭: 판독은 갈래 모호성으로 혼자 튄다. 기록 24개에서 입력 없이 서 있는 연속 관측 쌍의
    7.2%가 5도 넘게, 1.3%가 20도(45도도 같다) 넘게 바뀌었다. 입력 없이 튄 판독은 이 규칙으로 구간을 끝내지 않는다.
    정지한 화면에서 미니맵만 따로 움직이는 게임이면 이 규칙 때문에 정지를 놓친다.
    """

    INPUT_KINDS: tuple[str, ...] = ('belief_change', 'input_sent', 'input_released', 'observation',
                                    'perf_frame', 'perf_missing')
    CANDIDATE_KINDS: tuple[str, ...] = ('freeze',)

    def __init__(self, seconds: float = 5.0, stall_ms: float = 1000.0, look_settle_s: float = 1.0) -> None:
        self._limit_ns = int(seconds * 1e9)
        self._look_settle_ns = int(look_settle_s * 1e9)
        self._stall_ms = stall_ms
        self._belief = _BeliefClass()
        self._held: set = set()   # 지금 눌려 있는 키. 물리 상태이므로 정지 구간 초기화와 상관없이 이어진다
        self._bearing: Optional[float] = None   # 직전 관측의 route_bearing(경로가 보일 때만)
        self._last_look_ns: Optional[int] = None   # 마지막 시점 입력 시각(정지 구간과 상관없이)
        self._reset()

    def _reset(self) -> None:
        self._still_ns: Optional[int] = None
        self._keys = 0
        self._looks = 0
        self._first_look_ns: Optional[int] = None   # 구간의 첫 시점 입력 시각
        self._windows = 0         # 구간 안에서 본 perf_frame 창 수
        self._stalled = False     # 구간 안에서 프레임 멎음을 봤는가
        self._fired = False

    def _frames(self) -> str:
        if self._stalled:
            return 'stalled'
        return 'normal' if self._windows else 'unknown'

    def _feed_input(self, event: dict, kind: str, data: dict) -> None:
        if kind == 'input_released':
            keys = data.get('keys') or ()
            self._held.difference_update((keys,) if isinstance(keys, str) else keys)   # 문자열은 키 하나
            return
        key = data.get('key')
        if key is None:
            if abs(_num(data.get('dx'))) + abs(_num(data.get('dy'))) < 1:
                return
            self._last_look_ns = event['t_ns']
            if self._still_ns is not None:
                self._looks += 1
                if self._first_look_ns is None:
                    self._first_look_ns = event['t_ns']
            return
        down = data.get('down')
        if down is True:
            if key not in self._held:   # 이미 눌린 키의 반복 누름은 새 누름이 아니다
                self._held.add(key)
                if self._still_ns is not None:
                    self._keys += 1
        elif down is False:
            self._held.discard(key)

    def _feed_perf(self, event: dict, kind: str, data: dict) -> None:
        if self._still_ns is None:
            return
        if kind == 'perf_missing':
            if data.get('metric') in (None, 'frame_time') and event['t_ns'] >= self._still_ns:
                self._stalled = True
            return
        t1 = data.get('t1_ns')
        t1 = t1 if isinstance(t1, (int, float)) and not isinstance(t1, bool) else event['t_ns']
        if t1 < self._still_ns:
            return   # 정지 시작 전에 끝난 창(늦게 도착한 수집)
        self._windows += 1
        n, ft_max = data.get('n'), data.get('ft_max')
        if n == 0 or (isinstance(ft_max, (int, float)) and ft_max >= self._stall_ms):
            self._stalled = True

    def feed(self, event: dict) -> list[Candidate]:
        kind = event.get('kind')
        data = event.get('data') or {}
        if self._belief.update(event):
            if self._belief.state_class != 'gameplay':
                self._reset()
            return []
        if kind in ('input_sent', 'input_released'):
            self._feed_input(event, kind, data)
            return []
        if kind in ('perf_frame', 'perf_missing'):
            self._feed_perf(event, kind, data)
            return []
        if kind != 'observation':
            return []
        signals = data.get('signals') or {}
        # self_motion은 contracts.SELF_MOTION(L1 K0)의 이름이다. 없으면 motion을 쓴다.
        signal = 'self_motion' if signals.get('self_motion') is not None else 'motion'
        motion = signals.get(signal)
        if motion is None:
            return []
        if self._belief.state_class == 'gameplay':
            self.judged += 1   # 게이트(gameplay)를 통과한 움직임 관측만 평가로 센다
        bearing = signals.get('route_bearing') if signals.get('route_visible') is True else None
        bearing = float(bearing) if isinstance(bearing, (int, float)) and not isinstance(bearing, bool) else None
        turned = (bearing is not None and self._bearing is not None
                  and self._last_look_ns is not None and event['t_ns'] - self._last_look_ns <= self._look_settle_ns
                  and abs((bearing - self._bearing + 180.0) % 360.0 - 180.0) >= _BEARING_MOVED)
        self._bearing = bearing
        if motion >= _MOTION_STILL or turned or self._belief.state_class != 'gameplay':
            self._reset()
            return []
        t = event['t_ns']
        if self._still_ns is None:
            self._still_ns = t
            self._keys = len(self._held)
        if self._fired or t - self._still_ns <= self._limit_ns:
            return []
        frames = self._frames()
        look_wait = None
        if self._first_look_ns is not None and t - self._first_look_ns >= self._look_settle_ns:
            evidence = 'look_no_effect'
            look_wait = round((t - self._first_look_ns) / 1e9, 3)
        elif self._keys > 0 and frames != 'normal':
            evidence = 'frames_stalled' if frames == 'stalled' else 'keys_no_effect'
        else:
            return []
        self._fired = True
        extra = {'look_wait_s': look_wait} if look_wait is not None else {}
        return [_cand('freeze', 'S2', self._still_ns, t, motion=motion, signal=signal,
                      still_s=round((t - self._still_ns) / 1e9, 3), inputs=self._keys + self._looks,
                      keys=self._keys, looks=self._looks, frames=frames, evidence=evidence,
                      state=data.get('state'), **extra)]


class BlackScreenDetector(Detector):
    """게임플레이 중 화면이 seconds 넘게 검은 상태.

    관측의 signals.route_visible이 True면(미니맵에서 경로를 찾았다 = HUD가 그려지고 있다) 어두워도 검은 화면이
    아니다. HUD가 보이는 채 어두운 벽을 보는 게임 화면이 그렇다(실측: dark 값만으로는 못 가른다).
    분류기 쪽 카드의 loading 규칙이 "미니맵 자리도 어둡다"를 요구하는 것과 같은 뜻이며,
    지각이 미니맵 자리 어두움을 신호로 내지 않아 route_visible을 쓴다. 없거나 False면 어두움만 본다.
    route_arrow가 True여도(미니맵에서 플레이어 화살표를 찾았다) 같다. 경로가 없는 미니맵(목표 경로가 안 그려진
    밤거리)에서도 HUD가 보이는 게임 화면을 거른다(실측: 24차 20261205-080558 518초, dark 0.98이 3초, route_visible
    False, 화살표는 보임).
    이렇게 걸러 낸 것이 조용히 사라지지 않게, 두 신호를 보지 않았다면 냈을 후보를 suppressed로 센다
    (HUD는 보이는데 월드만 검게 그려지는 결함은 이 수로만 보인다).
    """

    INPUT_KINDS: tuple[str, ...] = ('belief_change', 'observation')
    CANDIDATE_KINDS: tuple[str, ...] = ('black_screen',)

    def __init__(self, seconds: float = 3.0) -> None:
        self._limit_ns = int(seconds * 1e9)
        self._belief = _BeliefClass()
        self._dark_ns: Optional[int] = None
        self._fired = False
        self._raw_ns: Optional[int] = None   # route_visible·route_arrow를 보지 않은 어두움 구간
        self._raw_fired = False

    def feed(self, event: dict) -> list[Candidate]:
        if self._belief.update(event):
            if self._belief.state_class != 'gameplay':
                self._dark_ns, self._fired = None, False
                self._raw_ns, self._raw_fired = None, False
            return []
        if event.get('kind') != 'observation':
            return []
        signals = (event.get('data') or {}).get('signals') or {}
        dark = signals.get('dark')
        if dark is None:
            return []
        if self._belief.state_class == 'gameplay':
            self.judged += 1   # 게이트(gameplay)를 통과한 어두움 관측만 평가로 센다
        if dark <= _DARK_LIMIT or self._belief.state_class != 'gameplay':
            self._dark_ns, self._fired = None, False
            self._raw_ns, self._raw_fired = None, False
            return []
        t = event['t_ns']
        if self._raw_ns is None:
            self._raw_ns = t
        if signals.get('route_visible') is True or signals.get('route_arrow') is True:
            self._dark_ns, self._fired = None, False
        elif self._dark_ns is None:
            self._dark_ns = t
        fire = self._dark_ns is not None and not self._fired and t - self._dark_ns > self._limit_ns
        if not self._raw_fired and t - self._raw_ns > self._limit_ns:
            self._raw_fired = True
            if not fire:
                self.suppressed += 1   # route_visible·route_arrow가 구간을 끊어 내지 않았다
        if not fire:
            return []
        self._fired = True
        return [_cand('black_screen', 'S3', self._dark_ns, t, dark=dark,
                      dark_s=round((t - self._dark_ns) / 1e9, 3))]


class CrashDetector(Detector):
    """세션이 크래시나 멈춤으로 끝났다."""

    INPUT_KINDS: tuple[str, ...] = ('session_end',)
    CANDIDATE_KINDS: tuple[str, ...] = ('crash',)

    def feed(self, event: dict) -> list[Candidate]:
        if event.get('kind') != 'session_end':
            return []
        self.judged += 1
        reason = (event.get('data') or {}).get('reason')
        if reason not in ('crash', 'hang'):
            return []
        return [_cand('crash', 'S1', event['t_ns'], event['t_ns'], reason=reason)]


class ForbiddenDetector(Detector):
    """금지 상태에 들어갔다. 금지 상태에 머무는 동안은 다시 내지 않는다."""

    INPUT_KINDS: tuple[str, ...] = ('belief_change',)
    CANDIDATE_KINDS: tuple[str, ...] = ('forbidden_state',)

    def __init__(self) -> None:
        self._inside = False

    def feed(self, event: dict) -> list[Candidate]:
        if event.get('kind') != 'belief_change':
            return []
        self.judged += 1
        data = event.get('data') or {}
        if data.get('state_class') != 'forbidden':
            self._inside = False
            return []
        if self._inside:
            return []
        self._inside = True
        return [_cand('forbidden_state', 'S1', event['t_ns'], event['t_ns'],
                      state=data.get('to'), previous=data.get('from'))]


class ObjectiveBlockedDetector(Detector):
    """목표 진행 불가. 같은 목표는 다시 시작하기 전까지 한 번만 낸다."""

    INPUT_KINDS: tuple[str, ...] = ('objective_start', 'objective_blocked')
    CANDIDATE_KINDS: tuple[str, ...] = ('objective_blocked',)

    def __init__(self) -> None:
        self._blocked: set = set()

    def feed(self, event: dict) -> list[Candidate]:
        kind = event.get('kind')
        data = event.get('data') or {}
        if kind == 'objective_start':
            self._blocked.discard(data.get('id'))
            return []
        if kind != 'objective_blocked':
            return []
        self.judged += 1
        oid = data.get('id')
        if oid in self._blocked:
            return []
        self._blocked.add(oid)
        return [_cand('objective_blocked', 'S3', event['t_ns'], event['t_ns'],
                      objective=oid, reason=data.get('reason'))]


def default_detectors() -> list:
    return [TerrainStuckDetector(), SoftlockDetector(), FreezeDetector(),
            BlackScreenDetector(), CrashDetector(), ForbiddenDetector(),
            ObjectiveBlockedDetector()]
