"""버그 후보 탐지기. 사건 흐름을 받기만 하고 행동을 바꾸지 않는다.

각 탐지기는 feed(event) -> 후보 목록. 후보는
{'kind', 'severity', 't0_ns', 't1_ns', 'detail'} 이다.
같은 상황에서는 한 번만 내고, 상황이 풀리면 다시 낼 수 있다.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Optional

Candidate = dict

_MOTION_STILL = 0.001
_DARK_LIMIT = 0.97
_BEARING_MOVED = 20.0  # 도. 정지 탐지에서 시점 입력 직후 미니맵 경로 방향이 이만큼 바뀌면 화면이 움직였다
_SURE = 0.6            # 관측 확신 문턱(분류기 ChainClassifier의 min_confidence 기본값과 같다)
_PRE_DEATH_NS = 10_000_000_000   # 사망 반복: 직전 게임 화면은 사망 앞 10초 안이어야 한다(실측 2.4~3.1초)
_MOVE_KEYS = frozenset('wasd')
_SCENES_MAX = 20000      # 자리 끼임: 기억하는 장면 해시 수의 상한(30분 기록은 2천 개 아래다)
_STUCK_TAIL_NS = 30_000_000_000   # 자리 끼임: 후보 t0은 t1의 30초 앞(증거 묶음이 창 전체의 프레임을 복사하지 않는다)
_STUCK_MARKS = 6         # 자리 끼임: 창 전체에서 고르게 고르는 프레임 시각 수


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


class DeathLoopDetector(Detector):
    """같은 목표에서 사망이 되풀이되는 사망 반복(death loop). QA 발견으로는 "같은 체크포인트에서 n번 죽었다"이다.

    사망은 믿음 부류가 dead로 바뀐 것이다. 죽은 뒤 gameplay로 돌아오기 전에 (loading 등을 거쳐) 다시 dead가 돼도
    한 번만 센다. 목표는 마지막 objective_start의 id다(잘린 읽기를 온전한 글로 고친 같은 목표는 id가 같다).
    목표를 모르는 동안의 사망(세션이 사망 화면에서 시작한 경우 등)은 세지 않는다. 전투 여부는 보지 않는다
    (불·낙사로 되풀이해 죽는 것도 같은 발견이다). 같은 목표의 사망이 window_s 안에 deaths번이면 후보를 한 번 낸다.
    같은 목표에서 window_s 넘게 죽지 않으면 반복이 풀린 것으로 보고 다시 셀 수 있다. 목표가 바뀌면 처음부터 센다.
    objective_done(같은 id)이면 목표를 모르는 것으로 돌린다(끝난 목표에 사망을 세지 않는다).
    후보 t0은 마지막 사망의 직전 게임 화면 시각(없으면 사망 시각), t1은 그 사망 시각이다. 보고서의 t0 그림이
    사망 직전 게임 화면이 되고, 증거 묶음이 몇 분짜리 반복 전체의 프레임을 복사하지 않는다. 반복은 detail에 있다:
    death_t_ns(창 안 사망 시각), alive_s(gameplay로 돌아온 뒤, 첫 사망은 목표 시작 뒤 죽기까지 초),
    pre_t_ns(사망마다 직전 게임 화면 시각, 모르면 None), span_s, loop_deaths(풀리지 않은 이 반복의 사망 수).
    직전 게임 화면은 gameplay로 돌아온 뒤, 사망 앞 10초(_PRE_DEATH_NS) 안에 관측이 state gameplay를 확신 _SURE 이상으로
    읽은 마지막 시각이다(더 오래된 것은 None: 후보 창과 증거 묶음이 길어지지 않게). 믿음이
    gameplay인 마지막 관측은 이미 사망 화면이다: 32~35차 사망 42번 모두 사망 화면이 2.4~3.1초 동안 서서히 떠오르며
    그동안 관측은 기본 규칙 gameplay 0.5였고 믿음은 그 뒤에야 dead가 됐다(그림으로 확인).
    frame_marks_ns(pre_t_ns 가운데 아는 것)는 증거 묶음이 사망마다 직전 프레임을 복사하는 데 쓴다.
    문턱(12-05 실측, 24~35차 타임라인): 32~35차는 'Enter the mall.' 하역장 교전에서 사망 간격 49~113초로 25·4·5·8번
    죽었고 처음 3번이 108~138초 안이었다. 24~31차는 목표마다 사망 0~1번이다. deaths 3·window_s 300은 32~35차에서
    각 1건(세션 323·165·130·166초) 내고 24~31차에서 0건이다.
    """

    INPUT_KINDS: tuple[str, ...] = ('belief_change', 'objective_start', 'objective_done', 'observation')
    CANDIDATE_KINDS: tuple[str, ...] = ('death_loop',)

    def __init__(self, deaths: int = 3, window_s: float = 300.0) -> None:
        self._need = deaths
        self._window_s = window_s
        self._window_ns = int(window_s * 1e9)
        self._belief = _BeliefClass()
        self._objective: Optional[tuple] = None    # (id, text, t_ns)
        self._dead = False                          # 죽은 뒤 아직 gameplay로 돌아오지 않았다
        self._alive_ns: Optional[int] = None        # 마지막 사망 뒤(사망이 없었으면 처음) gameplay에 들어온 시각
        self._play_ns: Optional[int] = None         # 관측이 gameplay를 확신 있게 읽은 마지막 시각
        self._deaths: list[dict] = []               # 이 목표에서 window 안의 사망
        self._loop_n = 0
        self._fired = False

    def feed(self, event: dict) -> list[Candidate]:
        kind = event.get('kind')
        data = event.get('data') or {}
        if kind == 'objective_start':
            oid = data.get('id')
            if self._objective is None or oid != self._objective[0]:
                self._objective = (oid, data.get('text'), event['t_ns'])
                self._deaths, self._loop_n, self._fired = [], 0, False
            return []
        if kind == 'objective_done':
            if self._objective is not None and data.get('id') == self._objective[0]:
                self._objective = None
                self._deaths, self._loop_n, self._fired = [], 0, False
            return []
        if kind == 'observation':
            sure = data.get('confidence')
            if (data.get('state') == 'gameplay' and isinstance(sure, (int, float)) and not isinstance(sure, bool)
                    and sure >= _SURE):
                self._play_ns = event['t_ns']
            return []
        if not self._belief.update(event):
            return []
        t = event['t_ns']
        cls = self._belief.state_class
        if cls == 'gameplay':
            if self._dead or self._alive_ns is None:
                self._alive_ns = t
            self._dead = False
            return []
        if cls != 'dead' or self._dead:
            return []
        self._dead = True
        if self._objective is None:
            return []
        self.judged += 1
        if self._deaths and t - self._deaths[-1]['t_ns'] > self._window_ns:
            self._loop_n, self._fired = 0, False   # window_s 넘게 죽지 않았다: 반복이 풀렸다
        since = max(x for x in (self._alive_ns, self._objective[2]) if x is not None)
        pre = (self._play_ns if self._play_ns is not None and self._play_ns >= since
               and t - self._play_ns <= _PRE_DEATH_NS else None)
        self._loop_n += 1
        self._deaths = [x for x in self._deaths if t - x['t_ns'] <= self._window_ns]
        self._deaths.append({'t_ns': t, 'alive_s': round((t - since) / 1e9, 1), 'pre_t_ns': pre})
        if self._fired or len(self._deaths) < self._need:
            return []
        self._fired = True
        recent = self._deaths
        return [_cand('death_loop', 'S3', pre if pre is not None else t, t,
                      objective=self._objective[0], objective_text=self._objective[1],
                      deaths=len(recent), window_s=self._window_s, loop_deaths=self._loop_n,
                      span_s=round((t - recent[0]['t_ns']) / 1e9, 1),
                      death_t_ns=[x['t_ns'] for x in recent], alive_s=[x['alive_s'] for x in recent],
                      pre_t_ns=[x['pre_t_ns'] for x in recent],
                      frame_marks_ns=[x['pre_t_ns'] for x in recent if x['pre_t_ns'] is not None])]


class PositionStuckDetector(Detector):
    """이동 입력은 나가는데 오래 새 장면이 거의 나오지 않는 자리 끼임. 위치 읽기가 없어 장면 해시(signals.place)를
    위치 대리값으로 쓴다.

    장면이 새것이란 이 세션에서 앞서 본 모든 장면 해시와 scene_bits 비트보다 많이 다른 것이다. 믿음 부류가
    gameplay인 관측만 센다. 최근 window_s초 창에서 새 장면 비율이 new_scene_frac 이하이고 이동 키(w·a·s·d)를
    누른 채인 관측의 비율이 move_frac 이상이면 후보를 한 번 낸다. 창은 gameplay가 아닌 믿음(사망·로딩·메뉴 등)과
    GAP_S 넘는 관측 공백에서 처음부터 다시 채운다(장면 기억은 남는다). 목표 바뀜은 창을 끊지 않는다: 목표 글 OCR이
    흔들려 같은 목표가 1~2초 사이에 새 id로 바뀐다(실측: 20261205-054241은 15분에 12번). 진행했다면 새 장면이
    나온다. 낸 뒤에는 창의 새 장면 비율이 rearm_frac을 넘어야(그 자리를 벗어나야) 다시 낼 수 있다.
    후보 t0은 t1의 30초 앞이고, 창 전체는 detail(since_ns, 키 누름 수, 시점 이동량, 끼임 복구 수,
    frame_marks_ns)에 있다.
    문턱(12-06 실측, 12-03~06 사이버펑크 기록 95개): window_s 300·scene_bits 10·new_scene_frac 0.04에서 11개
    기록이 한 번씩 걸리고, 창 안 프레임 6장씩을 보면 모두 같은 자리 맴돎이다: 20261206-063535(323초, 어두운 모서리
    틈 30분), 20261206-034730(780초, 로비 구석), 20261205-031031·032320·033729(426·404·542초, 어두운 방과 계단 앞),
    041231(1739초, 세탁실), 054241(896초, 주차장 같은 자리), 065130·070830·072549·074714(481·299·304·538초, 벽 앞).
    이 기록들에 맞춘 사후 문턱이고, 발화 대부분이 문턱 바로 아래(23/596 = 0.0386)다. 걸리지 않은 기록이 정상인지는
    확인하지 않았다. 새 실행으로 확인해야 한다.
    알려진 한계: 같은 곳에서 정당하게 5분 넘게 움직이며 머무는 상황(긴 방어전 등)도 끼임으로 낸다. 어두운 장면은
    해시가 담는 것이 적어 새 장면이 덜 나온다. 장면이 계속 바뀌는 곳(군중·날씨) 안의 끼임은 놓친다. 300초 넘게
    이어지지 않는 gameplay(사망이 잦은 교전)는 판정하지 않는다. 증거 묶음의 입력 표는 t1 앞 45초만 담는다
    (창 전체는 detail의 개수, 원본은 타임라인).
    """

    INPUT_KINDS: tuple[str, ...] = ('belief_change', 'objective_start', 'objective_done', 'observation',
                                    'input_sent', 'input_released', 'recovery_start')
    CANDIDATE_KINDS: tuple[str, ...] = ('position_stuck',)
    GAP_S = 10.0

    def __init__(self, window_s: float = 300.0, new_scene_frac: float = 0.04, scene_bits: int = 10,
                 move_frac: float = 0.2, rearm_frac: float = 0.12, min_hz: float = 1.0) -> None:
        self._window_s = window_s
        self._window_ns = int(window_s * 1e9)
        self._new_frac = new_scene_frac
        self._bits = scene_bits
        self._move_frac = move_frac
        self._rearm_frac = rearm_frac
        self._min_n = max(2, int(window_s * min_hz))
        self._belief = _BeliefClass()
        self._scenes: deque = deque(maxlen=_SCENES_MAX)
        self._held: set = set()
        self._objective: Optional[tuple] = None   # (id, text)
        self._fired = False
        self._reset()

    def _reset(self) -> None:
        self._obs: deque = deque()      # (t_ns, 새 장면, 이동 중)
        self._new = 0
        self._moving = 0
        self._acts: deque = deque()     # (t_ns, 이름, 값): 창 안의 이동 키 누름, 시점 이동량, 끼임 복구

    def _feed_input(self, event: dict, kind: str, data: dict) -> None:
        if kind == 'input_released':
            keys = data.get('keys') or ()
            self._held.difference_update((keys,) if isinstance(keys, str) else keys)
            return
        key = data.get('key')
        if key is None:
            dx = abs(_num(data.get('dx')))
            if dx:
                self._acts.append((event['t_ns'], 'look_dx', dx))
        elif key in _MOVE_KEYS:
            if data.get('down') is True:
                if key not in self._held:
                    self._held.add(key)
                    self._acts.append((event['t_ns'], key, 1))
            elif data.get('down') is False:
                self._held.discard(key)

    def feed(self, event: dict) -> list[Candidate]:
        kind = event.get('kind')
        data = event.get('data') or {}
        if self._belief.update(event):
            if self._belief.state_class != 'gameplay':
                self._reset()
                self._fired = False
            return []
        if kind in ('input_sent', 'input_released'):
            self._feed_input(event, kind, data)
            return []
        if kind == 'objective_start':
            self._objective = (data.get('id'), data.get('text'))
            return []
        if kind == 'objective_done':
            if self._objective is not None and data.get('id') == self._objective[0]:
                self._objective = None
            return []
        if kind == 'recovery_start':
            if data.get('class') == 'stuck':
                self._acts.append((event['t_ns'], 'recovery', 1))
            return []
        if kind != 'observation' or self._belief.state_class != 'gameplay':
            return []
        try:
            scene = int((data.get('signals') or {}).get('place'), 16)
        except (TypeError, ValueError):
            return []
        t = event['t_ns']
        if self._obs and t - self._obs[-1][0] > self.GAP_S * 1e9:
            self._reset()
        new = all(bin(scene ^ old).count('1') > self._bits for old in self._scenes)
        if new:
            self._scenes.append(scene)
        moving = bool(self._held)
        self._obs.append((t, new, moving))
        self._new += new
        self._moving += moving
        full = False
        while t - self._obs[0][0] > self._window_ns:
            _, was_new, was_moving = self._obs.popleft()
            self._new -= was_new
            self._moving -= was_moving
            full = True
        since = self._obs[0][0]
        while self._acts and self._acts[0][0] < since:
            self._acts.popleft()
        n = len(self._obs)
        # 창이 다 찼다: 방금 밀려난 관측이 있거나 창 길이에서 2초 안쪽까지 찼다
        if n < self._min_n or not (full or t - since >= self._window_ns - 2_000_000_000):
            return []
        self.judged += 1
        new_frac = self._new / n
        if self._fired:
            if new_frac > self._rearm_frac:
                self._fired = False
            return []
        if new_frac > self._new_frac or self._moving / n < self._move_frac:
            return []
        self._fired = True
        counts: dict = {}
        for _, name, value in self._acts:
            counts[name] = counts.get(name, 0) + value
        marks = [self._obs[round(i * (n - 1) / (_STUCK_MARKS - 1))][0] for i in range(_STUCK_MARKS)]
        objective = self._objective or (None, None)
        return [_cand('position_stuck', 'S2', max(since, t - _STUCK_TAIL_NS), t,
                      since_ns=since, still_s=round((t - since) / 1e9, 1), window_s=self._window_s,
                      observations=n, new_scenes=self._new, new_scene_frac=round(new_frac, 4),
                      scene_bits=self._bits, move_frac=round(self._moving / n, 3),
                      key_presses={k: int(counts[k]) for k in sorted(_MOVE_KEYS) if k in counts},
                      look_dx_abs=int(counts.get('look_dx', 0)), stuck_recoveries=int(counts.get('recovery', 0)),
                      objective=objective[0], objective_text=objective[1], frame_marks_ns=marks)]


def default_detectors(position_stuck: Any = None) -> list:
    """position_stuck은 게임 카드의 rules.position_stuck: None이면 기본 문턱, 객체면 그 문턱, False면 뺀다."""
    out = [TerrainStuckDetector(), SoftlockDetector(), FreezeDetector(),
           BlackScreenDetector(), CrashDetector(), ForbiddenDetector(),
           ObjectiveBlockedDetector(), DeathLoopDetector()]
    if position_stuck is not False:
        out.append(PositionStuckDetector(**(position_stuck or {})))
    return out
