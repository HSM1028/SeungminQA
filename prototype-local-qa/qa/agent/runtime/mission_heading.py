"""경로 끝(닫힌 고리)에서 같은 거리로 되돌아오는 일이 되풀이되면 마커 방위 기준의 한 방향(heading)을 차례로 내는 틱 스레드 생산자.

  LoopHeading

왜 있나: 사이버펑크에서 계단을 올라 길에 서면 미니맵 경로가 플레이어 옆의 닫힌 고리로 끝나 앞 갈래가 사라지고, route 잎이
뒷 갈래(계단 아래)로 돌아서 내려간다. 이것이 거리 변화 없이 되풀이된다. 사람은 뒤돌아 길에 선 뒤 마커가 오른쪽 20도쯤 보이는 쪽으로
걸었다(사람 기록). 그래서 같은 거리에서 경로가 두 번 끝나면 마커 방위 + 오프셋 방향을 차례로 시도하고, 거리가 줄면 성공으로 본다.

읽는 블랙보드 키:
  bb['route_end'] {'t_ns': int, 'n': int}  route 잎이 "앞 갈래가 사라져 뒷 갈래로 바꾼다"고 정할 때마다 쓴다. n은 단조 증가 횟수.
                                           n이 늘 때마다 "끝" 하나다(한 번에 둘 넘게 늘어도 끝 하나로 센다).
  bb['objective_dist'] (mission_dist 참고)  stable_m이 fresh_ms 안일 때만 쓴다.
  bb['route_bias_ack'] {'id', 'applied': bool, 'reason': str, 't_ns'}  route 잎이 편향을 다룰 때마다 쓴다(갈래·heading 모두).
                                           잎이 멈춰 있으면 다루지 않으니 ack가 오지 않는다(다시 켜지면 다루고, until이 지났으면 expired).
쓰는 키:
  bb['route_bias'] {'mode': 'heading', 'deg': 마커 방위+오프셋(-180 초과 180 이하), 't_ns': 그 방위를 잰 관측 시각,
                    'until_ns': now+heading_ms, 'src': 'loop_heading', 'id': 'heading:<n>'}
  route 잎이 이 편향을 받으면 until_ns·새 id·halt까지 미니맵 선을 무시하고 deg 쪽으로 걷는다. 잎은 t_ns 뒤에 시점 회전이 없을 때만
  받으므로(last_look_ns < t_ns) 낼 때 obs.t_ns > last_look_ns + settle_ms를 요구한다. 유효한 다른 편향(dist 포함)을 덮어쓴다.

상태(state): idle(끝을 센다) -> want(후보를 낼 차례) -> sent(낸 heading의 ack를 기다림) -> trying(받아들여져 판정 중)
  -> done(성공) | want(실패, 다음 후보) | exhausted(후보가 다 떨어짐. 목표가 바뀔 때까지 더 내지 않는다).
ack(sent): 내 id의 ack가 applied True면 그 오프셋을 쓴 것으로 기록하고 그 시점의 신선한 확정 거리(없으면 낼 때 값)를 base_m으로 삼아
  trying으로 간다(until_ns는 낼 때 그대로). 남은 시간이 heading_ms의 절반 미만일 때 온 applied True는 판정할 시간이 없어
  받아들여지지 않은 것으로 친다. applied False(이유 무관)이면 같은 오프셋으로 want로 돌아가 resend_ms(1초) 뒤 새 id로 다시 낸다.
  ack가 없이 now >= until_ns여도 같은 오프셋으로 want로 돌아간다(역시 resend_ms 뒤). 한 오프셋을 max_resend번 보냈는데도 받아들여지지 않았으면
  그 오프셋을 쓴 것으로 치고 loop_heading_result{ok False, reason 'unacked'}를 내고 다음 후보로 간다.
고리 판정: 끝마다 확정 거리(stable_m, 낡았으면 None)를 붙인다. 첫 끝의 값이 start_m이다. 끝은 stable_m이 start_m - step_m
  아래가 아닐 때만(거리를 모르면 포함) 센다. 더 가까워진 끝(진전)은 그 값을 새 start_m으로 삼아 세기를 처음부터 다시 시작한다.
  loop_window_ms 안에 loops개가 모이면 고리다(loops_seen). 성공(done)한 뒤 고리는 처음부터 다시 센다.
낼 때(want): 게임 화면이고 마커가 보이고(marker_seen) obs.t_ns > last_look_ns + settle_ms이고 확정 거리가 신선해야 한다.
  오프셋은 offsets_deg에서 아직 안 쓴 첫 값이다. 다 썼으면 exhausted 사건을 한 번만 낸다.
판정은 trying에서만 한다(sent에서는 하지 않는다), 앞선 것이 이긴다: 성공 stable_m <= base_m - step_m(closer) / 실패 새 끝(end) / 실패 stable_m >= base_m + step_m이
  fail_hold_ms 넘게 이어짐(farther) / 실패 now >= until_ns(timeout). 실패한 오프셋은 기억하고 다음 후보로 간다. 성공하면 기억을 비운다.
목표(bb.objective.id)가 바뀌면 센 끝, 쓴 오프셋, 상태를 모두 새로 잡는다(누적 통계 issued·ok·failed·loops_seen은 남는다).
사건(src mission): loop_heading_set, loop_heading_result, loop_heading_exhausted. 키는 contracts.EVENT_DATA 참고.
카드 mission.loop_heading(모두 선택): offsets_deg [-20, 20, -60, 60, -100, 100], loops 2, loop_window_ms 180000, heading_ms 25000,
step_m 25, fail_hold_ms 3000, fresh_ms 5000, settle_ms 100, max_resend 5. perception.marker_dist와 perception.quest_marker가 있어야 켜진다
(loop_heading_enabled). 실게임에서 재지 않았다.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from agent.contracts import Emit
from agent.runtime.mission_dist import _card_section, _finite, _in_gameplay, _is_int

SRC = 'mission'
HEADING_DEFAULTS = {'offsets_deg': [-20, 20, -60, 60, -100, 100], 'loops': 2, 'loop_window_ms': 180000,
                    'heading_ms': 25000, 'step_m': 25, 'fail_hold_ms': 3000, 'fresh_ms': 5000, 'settle_ms': 100,
                    'max_resend': 5, 'resend_ms': 1000}
"""mission.loop_heading에서 적지 않은(또는 쓸 수 없는) 값."""
_POSITIVE = ('loop_window_ms', 'heading_ms', 'step_m', 'fail_hold_ms', 'fresh_ms', 'settle_ms', 'resend_ms')


def loop_heading_enabled(card) -> bool:
    """카드에 mission.loop_heading이 있고 perception.marker_dist와 perception.quest_marker도 있다(거리와 마커 방위가 있어야 한다)."""
    mission = _card_section(card, 'mission')
    return (isinstance(mission, dict) and mission.get('loop_heading') is not None
            and _card_section(card, 'marker_dist') is not None and _card_section(card, 'quest_marker') is not None)


def _normalize(deg: float) -> float:
    """각도를 (-180, 180]로 접는다."""
    d = (deg + 180.0) % 360.0 - 180.0
    return 180.0 if d <= -180.0 else d


class LoopHeading:
    """경로 끝이 같은 거리에서 되풀이되면 heading 편향을 낸다. 틱 스레드에서만 부른다. 모듈 docstring 참고."""

    def __init__(self, card, emit: Emit) -> None:
        self._emit = emit
        self._card = card
        section = _card_section(card, 'mission')
        section = section.get('loop_heading') if isinstance(section, dict) else None
        section = section if isinstance(section, dict) else {}
        p: dict[str, Any] = {k: float(section[k]) if _finite(section.get(k)) and section[k] > 0
                             else float(HEADING_DEFAULTS[k]) for k in _POSITIVE}
        for k in ('loops', 'max_resend'):
            v = section.get(k)
            p[k] = v if _is_int(v) and v >= 1 else HEADING_DEFAULTS[k]
        offsets = section.get('offsets_deg')
        if not (isinstance(offsets, list) and offsets and all(_finite(o) and -180 <= o <= 180 for o in offsets)):
            offsets = HEADING_DEFAULTS['offsets_deg']
        self._offsets = [float(o) for o in offsets]
        self._p = p
        self._objective: Any = None
        self._last_n = 0                                # 마지막으로 본 route_end.n
        self._issued = 0
        self._ok = 0
        self._failed = 0
        self._loops_seen = 0
        self._reset()

    def _reset(self) -> None:
        self._state = 'idle'
        self._tried: list[float] = []
        self._sends: dict[float, int] = {}              # 오프셋마다 보낸 횟수(받아들여지지 않은 것 포함)
        self._offset: Optional[float] = None            # 지금 보냈거나 판정 중인 오프셋
        self._issue_m: Optional[int] = None
        self._ends: list[int] = []                      # 센 끝들의 시각(ns)
        self._start_m: Optional[int] = None
        self._base_m: Optional[int] = None
        self._until_ns = 0
        self._resend_after_ns = 0                       # 받아들여지지 않은 뒤 이 시각 전에는 다시 내지 않는다
        self._bias_id: Optional[str] = None
        self._worse_since: Optional[int] = None

    def update(self, snap: Mapping[str, Any], now_ns: int, bb, last_look_ns: Optional[int] = None) -> None:
        obs = self._gate(snap, now_ns, bb)
        if obs is None:
            self._worse_since = None
            return
        oid = self._objective_id(snap, bb)
        end = self._read_end(snap, bb)
        if oid != self._objective:
            self._objective = oid
            self._reset()
            self._last_n = end[0] if end is not None else 0       # 이전 목표의 끝은 세지 않는다
            end = None
        m = self._stable_m(snap, now_ns)
        new_end_t = None
        if end is not None:
            n, t = end
            if n > self._last_n:
                new_end_t = t if t is not None else now_ns
            self._last_n = n
        if new_end_t is not None and self._state in ('idle', 'done'):
            self._count_end(new_end_t, m)
        if self._state == 'sent':
            self._await_ack(bb, now_ns, m)                  # 받아들여진 틱에는 판정하지 않고, 거절은 다음 틱에 다시 낸다
            return
        if self._state == 'trying':
            self._judge(now_ns, m, new_end_t is not None)
        if self._state == 'want':
            self._issue(bb, obs, now_ns, m, last_look_ns)

    # ---------------------------------------------------------- 읽기

    def _gate(self, snap: Mapping[str, Any], now_ns: int, bb):
        """볼 만한 상황이면 관측을 돌려주고, 아니면 None. 경로가 보일 것은 요구하지 않는다(경로가 끝난 자리가 대상이다)."""
        if not isinstance(snap, Mapping) or not _finite(now_ns):
            return None
        obs = snap.get('obs')
        signals = getattr(obs, 'signals', None)
        if obs is None or not isinstance(signals, Mapping) or not _finite(getattr(obs, 't_ns', None)):
            return None
        if not _in_gameplay(snap, bb, self._card, obs):
            return None
        if signals.get('combat') is True:
            return None
        return obs

    @staticmethod
    def _objective_id(snap: Mapping[str, Any], bb) -> Any:
        objective = bb.get('objective') if bb is not None else snap.get('objective')
        return objective.get('id') if isinstance(objective, dict) else None

    @staticmethod
    def _read_end(snap: Mapping[str, Any], bb) -> Optional[tuple]:
        """route_end를 (n, t_ns|None)로 읽는다. 모양이 틀리면 None."""
        end = bb.get('route_end') if bb is not None else snap.get('route_end')
        if not isinstance(end, dict) or not _is_int(end.get('n')):
            return None
        t = end.get('t_ns')
        return end['n'], (int(t) if _finite(t) else None)

    def _stable_m(self, snap: Mapping[str, Any], now_ns: int) -> Optional[int]:
        """fresh_ms 안에 확정된 거리. 없거나 낡았으면 None."""
        dist = snap.get('objective_dist')
        if not isinstance(dist, dict):
            return None
        stable_m, stable_t = dist.get('stable_m'), dist.get('stable_t_ns')
        if not _is_int(stable_m) or not _is_int(stable_t):
            return None
        if (now_ns - stable_t) / 1e6 > self._p['fresh_ms']:
            return None
        return stable_m

    # ---------------------------------------------------------- 고리 판정

    def _count_end(self, t_ns: int, m: Optional[int]) -> None:
        """끝 하나를 센다. 거리가 start_m - step_m 아래로 내려갔으면 진전이라 그 값에서 처음부터 센다."""
        if m is not None:
            if self._start_m is None:
                self._start_m = m
            elif m < self._start_m - self._p['step_m']:
                self._start_m = m
                self._ends = []
        window_ns = int(self._p['loop_window_ms'] * 1e6)
        self._ends = [e for e in self._ends if t_ns - e <= window_ns] + [t_ns]
        if len(self._ends) >= self._p['loops']:
            self._loops_seen += 1
            self._ends = []
            self._state = 'want'

    # ---------------------------------------------------------- 내기

    def _issue(self, bb, obs, now_ns: int, m: Optional[int], last_look_ns: Optional[int]) -> None:
        if now_ns < self._resend_after_ns:
            return                                      # 잎이 잠깐 못 받는 동안 몇 틱 만에 모든 후보를 써 버리지 않게
        offset = self._next_offset()
        if offset is None:
            self._state = 'exhausted'
            self._emit(SRC, 'loop_heading_exhausted', {'tried': list(self._tried), 'loops': self._loops_seen,
                                                       'start_m': self._start_m})
            return
        signals = obs.signals
        bearing = signals.get('marker_bearing')
        if signals.get('marker_seen') is not True or not _finite(bearing) or m is None:
            return
        if _finite(last_look_ns) and not obs.t_ns > last_look_ns + int(self._p['settle_ms'] * 1e6):
            return
        self._issued += 1
        self._sends[offset] = self._sends.get(offset, 0) + 1
        deg = _normalize(float(bearing) + offset)
        self._bias_id = f'heading:{self._issued}'
        self._until_ns = now_ns + int(self._p['heading_ms'] * 1e6)
        bb.set('route_bias', {'mode': 'heading', 'deg': deg, 't_ns': obs.t_ns, 'until_ns': self._until_ns,
                              'src': 'loop_heading', 'id': self._bias_id})
        self._emit(SRC, 'loop_heading_set', {'id': self._bias_id, 'deg': deg, 'offset': offset,
                                             'marker_bearing': float(bearing), 'm': m, 'start_m': self._start_m})
        self._offset = offset
        self._issue_m = m
        self._worse_since = None
        self._state = 'sent'

    def _next_offset(self) -> Optional[float]:
        """아직 안 쓴 첫 오프셋. max_resend번 보내고도 받아들여지지 않은 오프셋은 unacked 실패로 쓴 것으로 치고 건너뛴다."""
        for o in self._offsets:
            if o in self._tried:
                continue
            if self._sends.get(o, 0) >= self._p['max_resend']:
                self._tried.append(o)
                self._failed += 1
                self._emit(SRC, 'loop_heading_result', {'id': self._bias_id, 'ok': False, 'reason': 'unacked', 'm': None})
                continue
            return o
        return None

    def _await_ack(self, bb, now_ns: int, m: Optional[int]) -> None:
        """낸 편향의 ack를 본다. 받아들여지면 trying, 아니면(거절·무응답 until 지남) 같은 오프셋으로 want."""
        ack = bb.get('route_bias_ack') if bb is not None else None
        if isinstance(ack, dict) and ack.get('id') == self._bias_id:
            # 늦게(남은 시간이 heading_ms의 절반 미만) 받아들여지면 판정할 시간이 없다. 받아들여지지 않은 것으로 친다
            late = (self._until_ns - now_ns) < self._p['heading_ms'] * 0.5 * 1e6
            if ack.get('applied') is True and not late:
                self._tried.append(self._offset)
                self._base_m = m if m is not None else self._issue_m
                self._worse_since = None
                self._state = 'trying'
            else:
                self._state = 'want'
                self._resend_after_ns = now_ns + int(self._p['resend_ms'] * 1e6)
        elif now_ns >= self._until_ns:
            self._state = 'want'
            self._resend_after_ns = now_ns + int(self._p['resend_ms'] * 1e6)

    # ---------------------------------------------------------- 판정

    def _judge(self, now_ns: int, m: Optional[int], new_end: bool) -> None:
        step = self._p['step_m']
        if m is not None and m <= self._base_m - step:
            self._ok += 1
            self._emit(SRC, 'loop_heading_result', {'id': self._bias_id, 'ok': True, 'reason': 'closer', 'm': m})
            self._state = 'done'
            self._tried = []
            self._sends = {}
            self._ends = []
            self._start_m = None
            self._worse_since = None
            return
        if new_end:
            return self._fail('end', m)
        if m is not None and m >= self._base_m + step:
            if self._worse_since is None:
                self._worse_since = now_ns
            if (now_ns - self._worse_since) / 1e6 >= self._p['fail_hold_ms']:
                return self._fail('farther', m)
        else:
            self._worse_since = None
        if now_ns >= self._until_ns:
            self._fail('timeout', m)

    def _fail(self, reason: str, m: Optional[int]) -> None:
        self._failed += 1
        self._emit(SRC, 'loop_heading_result', {'id': self._bias_id, 'ok': False, 'reason': reason, 'm': m})
        self._state = 'want'
        self._worse_since = None

    def stats(self) -> dict:
        return {'issued': self._issued, 'ok': self._ok, 'failed': self._failed, 'state': self._state,
                'tried': list(self._tried), 'loops_seen': self._loops_seen}
