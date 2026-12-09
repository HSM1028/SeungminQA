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
  bb['route_heading_end'] {'id', 'reason', 'ms', 't_ns'}  route 잎이 heading을 끝낼 때마다 쓴다(사건 bt/route_heading_end와 같은 값).
                                           reason until|released는 정상 종료, halted|lost|new_bias는 중단이다. 없으면 아직 안 끝난 것으로 본다.
쓰는 키:
  bb['route_bias'] {'mode': 'heading', 'deg': 마커 방위+오프셋(-180 초과 180 이하), 't_ns': 그 방위를 잰 관측 시각,
                    'until_ns': now+heading_ms, 'src': 'loop_heading', 'id': 'heading:<n>'}
  route 잎이 이 편향을 받으면 until_ns·새 id·halt까지 미니맵 선을 무시하고 deg 쪽으로 걷는다. 잎은 t_ns 뒤에 시점 회전이 없을 때만
  받으므로(last_look_ns < t_ns) 낼 때 obs.t_ns > last_look_ns + settle_ms를 요구한다. 유효한 다른 편향(dist 포함)을 덮어쓴다.

상태(state): idle(끝을 센다) -> want(후보를 낼 차례) -> sent(낸 heading의 ack를 기다림) -> trying(받아들여져 판정 중)
  -> done(성공) | want(실패, 다음 후보) | exhausted(후보가 다 떨어짐. 아래 '다시 무장'까지 더 내지 않는다).
  want에서 마커가 가장자리에 붙어 있으면 seek_sent(찾기 heading의 ack를 기다림) -> seeking(돌고 있음) -> want.
ack(sent): 내 id의 ack가 applied True면 그 오프셋을 쓴 것으로 기록하고 trying으로 간다(until_ns는 낼 때 그대로). 남은 시간이 heading_ms의 절반 미만일 때 온 applied True는 판정할 시간이 없어
  받아들여지지 않은 것으로 친다. applied False(이유 무관)이면 같은 오프셋으로 want로 돌아가 resend_ms(1초) 뒤 새 id로 다시 낸다.
  ack가 없이 now >= until_ns여도 같은 오프셋으로 want로 돌아간다(역시 resend_ms 뒤). 한 오프셋을 max_resend번 보냈는데도 받아들여지지 않았으면
  그 오프셋을 쓴 것으로 치고 loop_heading_result{ok False, reason 'unacked'}를 내고 다음 후보로 간다.
고리 판정: 끝마다 확정 거리(stable_m, 낡았으면 None)를 붙인다. 첫 끝의 값이 start_m이다. 끝은 stable_m이 start_m - step_m
  아래가 아닐 때만(거리를 모르면 포함) 센다. 더 가까워진 끝(진전)은 그 값을 새 start_m으로 삼아 세기를 처음부터 다시 시작한다.
  loop_window_ms 안에 loops개가 모이면 고리다(loops_seen). 성공(done)한 뒤 고리는 처음부터 다시 센다.
  마지막으로 본 신선한 확정 거리가 stall_near_m(100) 이하면 끝을 세지 않는다(아래 거리 정체의 가까움 가드와 같다): 목표 근처에서는
  경로가 끝나는 게 정상이라 같은 거리로 두 번 끝나기 쉽고, 그때 heading이 NPC에게서 떼어 놓는다(24차 20261205-080558 10~45 M).
거리 정체: idle·done에서 신선한 확정 거리의 최저(stall_min)가 stall_ms(75초) 넘게 내려가지 않으면 route_end 수와 상관없이
  에피소드를 시작한다(want, loop_heading_stall. 고리 조건과 둘 중 먼저 오는 쪽). 사람은 선 끝 고리를 세지 않는다: 1분쯤 돌아다녔는데
  숫자가 안 줄면 마커를 보고 그쪽으로 걷는다(23차 20261205-074714: route_end가 229초 간격으로 2번뿐이라 15분 내내 500 M인데 heading 0번).
  정체 시간은 이 생산자가 보는 시간(게임 화면·비전투)만 센다. 최저가 내려가면(성공 포함) 시계를 0으로 돌리고, 에피소드가
  끝날 때(성공·포기·다시 무장)도 0으로 돌린다. 확정 거리를 한 번도 못 봤으면 발동하지 않는다. 시작할 때 start_m은 지금 거리(낡았으면
  stall_min), ep_min은 stall_min이다(성공은 그보다 step_m 작아질 때). 소진·다시 무장 규칙은 고리 에피소드와 같다.
  가까움 가드: 마지막으로 본 신선한 확정 거리가 stall_near_m(100) 이하인 동안은 정체 시계를 0에 묶고 발동하지 않는다.
  24차(20261205-080558): 315초에 목표가 'Talk to Placide's people.'로 바뀐 뒤 NPC 앞 70·60·50 M에서 서 있거나 대화를 기다린다.
  여기서 75초가 차 heading을 내면 NPC에게서 떼어 놓는다. 대화 겹침 화면이 gameplay로 읽혀도, 마커가 가려져 거리가 낡아도
  마지막 값이 가까우면 같은 가드에 든다. 멀어지면(마지막 값 > stall_near_m) 그때부터 stall_ms를 새로 잰다.
낼 때(want): 게임 화면이고 마커가 보이고(marker_seen) obs.t_ns > last_look_ns + settle_ms이고 확정 거리가 신선해야 한다.
  오프셋은 offsets_deg에서 아직 안 쓴 첫 값이다. 다 썼으면 exhausted 사건을 한 번만 낸다.
  오프셋 heading은 marker_edge가 'none'(화면 안 방위)일 때만 낸다. 가장자리에 붙은 마커의 방위(left -90, right +90, behind ±180)는
  방향이 아니다(18차: behind -180에 -20을 더한 160도로 돌아 벽에 붙었다). 붙어 있으면 찾기: 그쪽으로 seek_deg(60, behind는 마커 쪽으로
  seek_behind_deg 150)만큼 seek_ms(2초) 동안 도는 heading을 같은 모양(mode heading, src loop_heading)으로 내고 loop_heading_seek을 낸다.
  도는 동안 가라앉은 프레임(받아들여진 뒤와 마지막 시점 회전 뒤 settle_ms)마다 마커를 다시 보고, 화면 안이면 그 프레임에서 오프셋을,
  아직 가장자리면 다음 찾기를 바로 낸다(until이 지나면 route 잎이 선 쪽으로 시점을 되돌려 찾기가 쌓이지 않는다). 잎이 끝냈거나
  until이 지나면 want로 돌아가 다시 본다. 찾기는 오프셋 시도로 세지 않고 거리도 쓰지 않는다. 모르는 marker_edge 값에는 아무것도 내지 않는다.
  받아들여진 찾기 각도의 합이 seek_turn_max_deg(360, 한 바퀴)에 닿거나 찾기를 seek_max_sends(12)번 보냈는데도 화면 안에 없으면
  loop_heading_unseen을 내고 이 고리 에피소드를 포기한다(idle로 돌아가 끝을 처음부터 센다. 오프셋 기억은 남는다).
  화면 안에서 찾으면 찾기 합계를 비운다.
에피소드 최저(ep_min): 고리 에피소드(첫 끝부터 성공·진전·목표 바뀜까지)에서 본 가장 작은 신선한 확정 거리. 거리가 띠 경계에서
  500 <-> 550처럼 깜빡여도(18차 20261205-061625: 550 -> 500 돌아옴이 성공으로, 500 -> 550이 farther 실패로 잡혔다) 판정이 흔들리지 않게
  직전 값이 아니라 이 값에 댄다. 시도마다 받아들여질 때의 ep_min을 기준 ref_m으로 고정한다(시도 중 500 -> 490 -> 480 -> 475처럼
  천천히 줄어도 475에서 성공한다). ep_min은 시도 중에도 계속 갱신돼 다음 시도의 기준이 된다.
판정은 trying에서만 한다(sent에서는 하지 않는다), 앞선 것이 이긴다:
  중단 bb.route_heading_end가 내 id를 until_ns 전에 halted|lost|new_bias로 끝냈다 / 성공 stable_m <= ref_m - step_m(closer, 새 최저) /
  실패 새 끝(end) / 실패 stable_m >= ref_m + far_m이 fail_hold_ms 넘게 이어짐(farther. far_m 75: 깜빡임 값 550은 500 + 50이라 안 걸린다) /
  실패 now >= until_ns(timeout). end·timeout인데 걸은 시간(heading이 살아 있고 게임 화면이던 시간, walk_ms)이 min_walk_ms 아래면 중단으로 본다.
  중단은 그 오프셋을 쓴 것으로 치지 않고 loop_heading_retry를 낸 뒤 resend_ms 뒤에 같은 오프셋을 새 id로 다시 낸다. 한 오프셋이
  max_interrupts번 넘게 중단되면 retry 없이 loop_heading_result{ok False, reason 'interrupted'}로 쓴 것으로 친다. 성공은 중단보다 먼저
  본다. min_walk_ms는 heading_ms의 절반을 넘지 않게 쓴다(늦은 ack도 절반은 남기고 받는다). halted 등은 걸은 시간과 상관없이 중단이다
  (오래 걷다 끊겨도 다시 낸다: 지시 그대로. 나쁜 방향이면 max_interrupts까지 되풀이할 수 있다)(18차: 13번 가운데 9번이 halted였다.
  대부분 gameplay를 cutscene으로 잘못 읽은 구간과 막힘 복구였는데 timeout으로 세어 -20도가 네 번 '실패'했다).
  실패한 오프셋은 기억하고 다음 후보로 간다. 성공하면 기억을 비운다.
다시 무장(exhausted 뒤): 소진된 지 exhausted_reset_ms(120초, 게임 화면이 아니던 시간 포함)가 지났거나 그 뒤 route_end가
  exhausted_reset_ends(4)번 늘면 실패 기억(쓴 오프셋·보낸 수·중단 수)을 비우고 idle에서 새 에피소드로 끝을 센다(loop_heading_rearm).
  시작 자리나 시점이 달라지면 같은 오프셋도 다른 길이다(20차 20261205-065130: 157초에 여섯 오프셋이 모두 timeout으로 소진된 뒤
  남은 740초 동안 heading이 한 번도 안 나왔다). 다시 무장하게 한 끝은 새 에피소드의 첫 끝으로 센다. 소진 횟수는 stats exhausted로 남는다.
목표 바뀜: bb.objective.id가 바뀌고 확정 거리도 크게 뛰었을 때만(연달은 두 확정값의 차이가 objective_reset_m(100) 이상인 일이
  문구 바뀜 전후 OBJ_JUMP_WINDOW_MS(60초) 안에 있었다) 센 끝, 쓴 오프셋, 에피소드 최저, 상태를 모두 새로 잡는다(누적 통계
  issued·ok·failed·loops_seen은 남는다). 지금까지 확정 거리를 한 번도 못 봤으면 문구 바뀜만으로 새로 잡는다(판단할 근거가 없다).
  문구만 바뀐 것은 무시한다: 21차(20261205-070830) 베이지 벽 위에서 추적 문구가 통째로 깨져 읽힌 가짜 바뀜 14건('Mast with
  Placidas dseglae' -> 곧바로 원문)이 239·390초 route_end 바로 뒤마다 고리 세기를 지워 LoopHeading이 한 번도 안 나왔다.
  같은 자리의 진짜 새 목표는 놓치지만 실패 기억은 exhausted_reset_ms로 풀린다.
사건(src mission): loop_heading_set, loop_heading_result, loop_heading_retry, loop_heading_seek, loop_heading_unseen,
loop_heading_exhausted, loop_heading_rearm, loop_heading_stall. 키는 contracts.EVENT_DATA 참고.
카드 mission.loop_heading(모두 선택): offsets_deg [-20, 20, -60, 60, -100, 100], loops 2, loop_window_ms 180000, heading_ms 25000,
step_m 25, far_m 75, fail_hold_ms 3000, fresh_ms 5000, settle_ms 100, max_resend 5, min_walk_ms 10000, max_interrupts 5,
seek_deg 60, seek_behind_deg 150, seek_ms 2000, seek_turn_max_deg 360, seek_max_sends 12,
exhausted_reset_ms 120000, exhausted_reset_ends 4, objective_reset_m 100, stall_ms 75000, stall_near_m 100.
perception.marker_dist와 perception.quest_marker가 있어야 켜진다(loop_heading_enabled).
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from agent.contracts import Emit
from agent.runtime.mission_dist import _card_section, _finite, _in_gameplay, _is_int

SRC = 'mission'
HEADING_DEFAULTS = {'offsets_deg': [-20, 20, -60, 60, -100, 100], 'loops': 2, 'loop_window_ms': 180000,
                    'heading_ms': 25000, 'step_m': 25, 'far_m': 75, 'fail_hold_ms': 3000, 'fresh_ms': 5000,
                    'settle_ms': 100, 'max_resend': 5, 'resend_ms': 1000, 'min_walk_ms': 10000, 'max_interrupts': 5,
                    'seek_deg': 60, 'seek_behind_deg': 150, 'seek_ms': 2000, 'seek_turn_max_deg': 360, 'seek_max_sends': 12,
                    'exhausted_reset_ms': 120000, 'exhausted_reset_ends': 4, 'objective_reset_m': 100,
                    'stall_ms': 75000, 'stall_near_m': 100}
"""mission.loop_heading에서 적지 않은(또는 쓸 수 없는) 값."""
_POSITIVE = ('loop_window_ms', 'heading_ms', 'step_m', 'far_m', 'fail_hold_ms', 'fresh_ms', 'settle_ms', 'resend_ms',
             'min_walk_ms', 'seek_deg', 'seek_behind_deg', 'seek_ms', 'seek_turn_max_deg', 'exhausted_reset_ms',
             'objective_reset_m', 'stall_ms', 'stall_near_m')
OBJ_JUMP_WINDOW_MS = 60000
"""목표 문구 바뀜과 확정 거리의 큰 변화를 같은 바뀜으로 보는 앞뒤 시간. 새 목표의 거리는 문구보다 늦거나 이르게 확정된다(사람 녹화 801초 바뀜: 큰 거리 변화는 10번 이어져야 해 824초에 확정)."""
_EDGES = ('left', 'right', 'behind')
"""찾기를 낼 marker_edge 값. 'none'은 화면 안이고, 그 밖의 값은 무시한다."""
_NORMAL_ENDS = ('until', 'released')
"""route 잎의 heading 종료 사유 가운데 시도를 끊지 않은 것. 나머지(halted, lost, new_bias)는 중단이다."""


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
        for k in ('loops', 'max_resend', 'max_interrupts', 'seek_max_sends', 'exhausted_reset_ends'):
            v = section.get(k)
            p[k] = v if _is_int(v) and v >= 1 else HEADING_DEFAULTS[k]
        offsets = section.get('offsets_deg')
        if not (isinstance(offsets, list) and offsets and all(_finite(o) and -180 <= o <= 180 for o in offsets)):
            offsets = HEADING_DEFAULTS['offsets_deg']
        self._offsets = [float(o) for o in offsets]
        self._p = p
        p['seek_deg'] = min(p['seek_deg'], 180.0)        # (-180, 180]을 넘으면 잎이 반대쪽으로 접는다
        p['seek_behind_deg'] = min(p['seek_behind_deg'], 180.0)
        # 늦은 ack도 heading_ms의 절반은 남기고 받는다. 걸은 시간 문턱이 그보다 크면 모든 timeout이 '짧은 걸음'이 된다
        self._min_walk_ms = min(p['min_walk_ms'], p['heading_ms'] * 0.5)
        self._objective: Any = None                     # 지금 판정 상태가 속한 목표 id
        self._seen_oid: Any = None                      # 마지막으로 본 목표 id
        self._oid_change_ns: Optional[int] = None       # _objective와 다른 id를 처음 본 시각
        self._prev_m: Optional[int] = None              # 마지막 신선한 확정 거리
        self._jump_ns: Optional[int] = None             # 확정 거리가 objective_reset_m 넘게 뛴 마지막 시각
        self._obj_changes = 0                           # 본 목표 id 바뀜 수
        self._obj_resets = 0                            # 그 가운데 판정 상태를 새로 잡은 수
        self._last_n = 0                                # 마지막으로 본 route_end.n
        self._issued = 0
        self._ok = 0
        self._failed = 0
        self._loops_seen = 0
        self._retries = 0
        self._unseen = 0
        self._exhausted = 0                             # 후보가 다 떨어진 횟수(다시 무장해도 남는다)
        self._stalls = 0                                # 거리 정체로 시작한 에피소드 수
        self._reset()

    def _reset(self) -> None:
        self._state = 'idle'
        self._tried: list[float] = []
        self._sends: dict[float, int] = {}              # 오프셋마다 잇달아 받아들여지지 않고 보낸 횟수
        self._interrupts: dict[float, int] = {}         # 오프셋마다 중단된 시도 수
        self._offset: Optional[float] = None            # 지금 보냈거나 판정 중인 오프셋
        self._issue_m: Optional[int] = None
        self._ends: list[int] = []                      # 센 끝들의 시각(ns)
        self._start_m: Optional[int] = None
        self._ep_min: Optional[int] = None              # 이 고리 에피소드에서 본 가장 작은 확정 거리
        self._ref_m: Optional[int] = None               # 판정 중인 시도의 기준(받아들여질 때의 ep_min)
        self._until_ns = 0
        self._resend_after_ns = 0                       # 받아들여지지 않은 뒤 이 시각 전에는 다시 내지 않는다
        self._bias_id: Optional[str] = None
        self._worse_since: Optional[int] = None
        self._walk_ms = 0.0                             # 이번 시도에서 heading이 살아 있고 게임 화면이던 시간
        self._walk_last_ns: Optional[int] = None
        self._seek_turned = 0.0                         # 이번 찾기 단계에서 받아들여진 찾기 heading 각도의 합
        self._seek_sends = 0                            # 이번 찾기 단계에서 보낸 찾기 heading 수
        self._seek_deg_now = 0.0
        self._seek_t0 = 0                               # 지금 찾기가 받아들여진 시각
        self._exhausted_at_ns = 0                       # exhausted에 들어간 시각
        self._exhausted_ends = 0                        # 그 뒤 늘어난 route_end 수
        self._stall_min: Optional[int] = None           # 이 목표에서 본 가장 작은 신선한 확정 거리
        self._stall_ms = 0.0                            # 그 최저가 내려가지 않고(게임 화면·비전투로) 지난 시간
        self._stall_last_ns: Optional[int] = None
        self._stall_last_m: Optional[int] = None        # 마지막으로 본 신선한 확정 거리(가까움 가드)

    def _see_min(self, m: Optional[int]) -> None:
        if m is not None and (self._ep_min is None or m < self._ep_min):
            self._ep_min = m

    def update(self, snap: Mapping[str, Any], now_ns: int, bb, last_look_ns: Optional[int] = None) -> None:
        obs = self._gate(snap, now_ns, bb)
        if obs is None:
            self._worse_since = None
            self._walk_last_ns = None                   # 게임 화면이 아닌 동안은 걸은 시간에 넣지 않는다
            self._stall_last_ns = None                  # 정체 시간에도 넣지 않는다
            return
        oid = self._objective_id(snap, bb)
        end = self._read_end(snap, bb)
        m = self._stable_m(snap, now_ns)
        if self._objective_changed(oid, m, now_ns):
            self._objective = oid
            self._obj_resets += 1
            self._reset()
            self._last_n = end[0] if end is not None else 0       # 이전 목표의 끝은 세지 않는다
            end = None
        new_end_t = None
        if end is not None:
            n, t = end
            if n > self._last_n:
                new_end_t = t if t is not None else now_ns
            self._last_n = n
        if self._state == 'exhausted':
            self._rearm_check(now_ns, new_end_t is not None)
        near = self._near(m)
        if new_end_t is not None and self._state in ('idle', 'done') and not near:
            self._count_end(new_end_t, m)
        self._stall_tick(now_ns, m)
        if self._state in ('want', 'sent', 'seek_sent', 'seeking') or (self._state in ('idle', 'done')
                                                                        and self._start_m is not None):
            self._see_min(m)
        if self._state == 'seek_sent':
            self._await_seek(bb, now_ns)
            return
        if self._state == 'seeking':
            self._seeking(bb, obs, now_ns, last_look_ns)    # 돈 뒤 가라앉은 프레임이면 want로 바꿔 같은 틱에 낸다
        if self._state == 'sent':
            self._await_ack(bb, now_ns, m)                  # 받아들여진 틱에는 판정하지 않고, 거절은 다음 틱에 다시 낸다
            return
        if self._state == 'trying':
            self._judge(bb, now_ns, m, new_end_t is not None)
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

    def _objective_changed(self, oid: Any, m: Optional[int], now_ns: int) -> bool:
        """판정 상태를 새로 잡을 목표 바뀜인가. id가 다르고, 확정 거리를 본 적이 없거나 문구 바뀜 앞뒤 OBJ_JUMP_WINDOW_MS 안에
        확정 거리가 objective_reset_m 넘게 뛰었을 때만 True. 문구만 바뀐 것(깨진 읽기의 가짜 바뀜)은 False."""
        if oid != self._seen_oid:
            self._seen_oid = oid
            self._obj_changes += 1
        seen_m = self._prev_m is not None               # 이 틱 전에 확정 거리를 본 적이 있다
        if m is not None:
            if seen_m and abs(m - self._prev_m) >= self._p['objective_reset_m']:
                self._jump_ns = now_ns
            self._prev_m = m
        if oid == self._objective:
            self._oid_change_ns = None
            return False
        if self._oid_change_ns is None:
            self._oid_change_ns = now_ns
        if not seen_m:
            return True                                # 거리를 본 적이 없다: 문구 바뀜만으로 판단한다
        window_ns = int(OBJ_JUMP_WINDOW_MS * 1e6)
        return self._jump_ns is not None and self._jump_ns >= self._oid_change_ns - window_ns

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
                self._ep_min = None                     # 진전했으니 새 에피소드다
            self._see_min(m)
        window_ns = int(self._p['loop_window_ms'] * 1e6)
        self._ends = [e for e in self._ends if t_ns - e <= window_ns] + [t_ns]
        if len(self._ends) >= self._p['loops']:
            self._loops_seen += 1
            self._ends = []
            self._state = 'want'

    def _near(self, m: Optional[int]) -> bool:
        """지금(낡았으면 마지막으로 본) 확정 거리가 stall_near_m 이하다. 목표 근처라 고리·정체로 heading을 시작하지 않는다."""
        last = m if m is not None else self._stall_last_m
        return last is not None and last <= self._p['stall_near_m']

    def _stall_tick(self, now_ns: int, m: Optional[int]) -> None:
        """정체 시계를 올리고, idle·done에서 stall_ms가 지나면 에피소드를 시작한다(고리 조건과 별개)."""
        if m is not None:
            self._stall_last_m = m
        if m is not None and (self._stall_min is None or m < self._stall_min):
            self._stall_min = m
            self._stall_ms = 0.0
        elif self._stall_last_m is not None and self._stall_last_m <= self._p['stall_near_m']:
            self._stall_ms = 0.0                        # 목표 가까이(NPC 앞, 대화 기다림)에서는 재지 않는다
        elif self._stall_min is not None and self._stall_last_ns is not None:
            self._stall_ms += (now_ns - self._stall_last_ns) / 1e6
        self._stall_last_ns = now_ns
        if self._state not in ('idle', 'done') or self._stall_min is None or self._stall_ms < self._p['stall_ms']:
            return
        self._stalls += 1
        self._emit(SRC, 'loop_heading_stall', {'stall_ms': round(self._stall_ms), 'min_m': self._stall_min, 'm': m})
        self._ends = []
        self._start_m = m if m is not None else self._stall_min
        self._ep_min = self._stall_min
        self._state = 'want'

    def _rearm_check(self, now_ns: int, new_end: bool) -> None:
        """exhausted에서 exhausted_reset_ms가 지났거나 route_end가 exhausted_reset_ends번 늘면 실패 기억을 비우고 idle로 간다."""
        if new_end:
            self._exhausted_ends += 1
        after_ms = (now_ns - self._exhausted_at_ns) / 1e6
        if after_ms >= self._p['exhausted_reset_ms']:
            cause = 'time'
        elif self._exhausted_ends >= self._p['exhausted_reset_ends']:
            cause = 'ends'
        else:
            return
        self._emit(SRC, 'loop_heading_rearm', {'cause': cause, 'after_ms': round(after_ms), 'ends': self._exhausted_ends,
                                               'tried': list(self._tried), 'exhausted': self._exhausted})
        self._tried = []
        self._sends = {}
        self._interrupts = {}
        self._end_episode('idle')

    # ---------------------------------------------------------- 내기

    def _issue(self, bb, obs, now_ns: int, m: Optional[int], last_look_ns: Optional[int]) -> None:
        if now_ns < self._resend_after_ns:
            return                                      # 잎이 잠깐 못 받는 동안 몇 틱 만에 모든 후보를 써 버리지 않게
        if bb is not None:
            if bb.get('stuck') is True:
                return
            sg = bb.get('subgoal')
            if isinstance(sg, Mapping) and sg.get('active') is True:
                return
        offset = self._next_offset()
        if offset is None:
            self._state = 'exhausted'
            self._exhausted += 1
            self._exhausted_at_ns = now_ns
            self._exhausted_ends = 0
            self._emit(SRC, 'loop_heading_exhausted', {'tried': list(self._tried), 'loops': self._loops_seen,
                                                       'start_m': self._start_m})
            return
        signals = obs.signals
        bearing = signals.get('marker_bearing')
        if signals.get('marker_seen') is not True or not _finite(bearing):
            return
        if _finite(last_look_ns) and not obs.t_ns > last_look_ns + int(self._p['settle_ms'] * 1e6):
            return
        edge = signals.get('marker_edge', 'none')
        if edge in _EDGES:
            return self._seek(bb, obs, now_ns, float(bearing), edge)   # 찾기는 거리를 쓰지 않는다
        if edge != 'none' or m is None:
            return                                      # 모르는 edge 값은 방향이 아니다
        self._seek_turned = 0.0                         # 화면 안에서 찾았다. 다음 찾기는 다시 한 바퀴까지
        self._seek_sends = 0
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

    def _seek(self, bb, obs, now_ns: int, bearing: float, edge: str) -> None:
        """마커가 화면 가장자리(left|right|behind)에 붙어 있다: 그쪽으로 짧게 도는 heading을 낸다(오프셋 시도로 세지 않는다).
        돈 각도의 합이 seek_turn_max_deg에 닿았거나 찾기를 seek_max_sends번 보냈는데도 화면 안에 없으면 이 고리 에피소드를 포기한다."""
        if self._seek_turned >= self._p['seek_turn_max_deg'] or self._seek_sends >= self._p['seek_max_sends']:
            self._emit(SRC, 'loop_heading_unseen', {'edge': edge, 'turned_deg': self._seek_turned,
                                                    'sends': self._seek_sends, 'start_m': self._start_m})
            self._unseen += 1
            self._end_episode('idle')
            return
        if edge == 'left':
            deg = -self._p['seek_deg']
        elif edge == 'right':
            deg = self._p['seek_deg']
        else:                                           # behind: 마커가 있는 쪽(bearing 부호)으로 크게
            deg = self._p['seek_behind_deg'] * (-1.0 if bearing < 0 else 1.0)
        self._issued += 1
        self._seek_sends += 1
        self._bias_id = f'heading:{self._issued}'
        self._until_ns = now_ns + int(self._p['seek_ms'] * 1e6)
        bb.set('route_bias', {'mode': 'heading', 'deg': deg, 't_ns': obs.t_ns, 'until_ns': self._until_ns,
                              'src': 'loop_heading', 'id': self._bias_id})
        self._emit(SRC, 'loop_heading_seek', {'id': self._bias_id, 'deg': deg, 'edge': edge,
                                              'marker_bearing': bearing, 'turned_deg': self._seek_turned})
        self._seek_deg_now = abs(deg)
        self._state = 'seek_sent'

    def _await_seek(self, bb, now_ns: int) -> None:
        """찾기 heading: 받아들여지면 seeking, 거절·무응답이면 resend_ms 뒤 want(다시 본다)."""
        ack = bb.get('route_bias_ack') if bb is not None else None
        if isinstance(ack, dict) and ack.get('id') == self._bias_id:
            if ack.get('applied') is True:
                self._seek_turned += self._seek_deg_now
                self._seek_t0 = now_ns
                self._state = 'seeking'
            else:
                self._state = 'want'
                self._resend_after_ns = now_ns + int(self._p['resend_ms'] * 1e6)
        elif now_ns >= self._until_ns:
            self._state = 'want'
            self._resend_after_ns = now_ns + int(self._p['resend_ms'] * 1e6)

    def _seeking(self, bb, obs, now_ns: int, last_look_ns: Optional[int]) -> None:
        """도는 동안 가라앉은 프레임(찾기가 받아들여진 뒤와 마지막 시점 회전 뒤 settle_ms가 지났다)에서 마커를 다시 본다.
        보이면(화면 안이든 가장자리든) want로 돌아가 같은 틱에 오프셋이나 다음 찾기를 낸다. until이 지나 route 잎이 선 쪽으로
        시점을 되돌리기 전에 내야 찾기 각도가 실제로 쌓인다. 잎이 끝냈거나 until이 지나도 want로 돌아간다."""
        reason, _ = self._ended(bb, now_ns)
        if reason is not None or now_ns >= self._until_ns:
            self._state = 'want'
            return
        since = max(self._seek_t0, int(last_look_ns) if _finite(last_look_ns) else 0)
        if obs.t_ns <= since + int(self._p['settle_ms'] * 1e6):
            return
        signals = obs.signals
        if signals.get('marker_seen') is True and signals.get('marker_edge', 'none') in _EDGES + ('none',):
            self._state = 'want'

    def _end_episode(self, state: str) -> None:
        """고리 에피소드를 닫는다(성공·포기). 오프셋 기억(_tried)은 성공일 때만 호출한 쪽이 비운다."""
        self._state = state
        self._ends = []
        self._start_m = None
        self._ep_min = None
        self._worse_since = None
        self._seek_turned = 0.0
        self._seek_sends = 0
        self._stall_ms = 0.0                            # 에피소드가 끝나면 정체 시계를 다시 잰다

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
                self._sends[self._offset] = 0               # 받아들여졌으니 '잇달아 안 받아들여짐'을 새로 센다
                self._see_min(m if m is not None else self._issue_m)
                self._ref_m = self._ep_min                  # 이 시도의 기준: 시작 때의 에피소드 최저(시도 중에는 고정)
                self._worse_since = None
                self._walk_ms = 0.0
                self._walk_last_ns = now_ns
                self._state = 'trying'
            else:
                self._state = 'want'
                self._resend_after_ns = now_ns + int(self._p['resend_ms'] * 1e6)
        elif now_ns >= self._until_ns:
            self._state = 'want'
            self._resend_after_ns = now_ns + int(self._p['resend_ms'] * 1e6)

    # ---------------------------------------------------------- 판정

    def _ended(self, bb, now_ns: int) -> tuple[Optional[str], int]:
        """route 잎이 내 heading을 끝낸 (사유, 시각)(bb.route_heading_end의 id가 내 것일 때. 시각이 없으면 now). 안 끝났으면 (None, now)."""
        end = bb.get('route_heading_end') if bb is not None else None
        if isinstance(end, dict) and end.get('id') == self._bias_id and isinstance(end.get('reason'), str):
            t = end.get('t_ns')
            return end['reason'], (int(t) if _finite(t) else now_ns)
        return None, now_ns

    def _judge(self, bb, now_ns: int, m: Optional[int], new_end: bool) -> None:
        step, ref = self._p['step_m'], self._ref_m
        if m is not None and ref is not None and m <= ref - step:   # 성공이 중단보다 먼저다(멈춘 동안 새 최저에 닿았을 수 있다)
            self._ok += 1
            self._emit(SRC, 'loop_heading_result', {'id': self._bias_id, 'ok': True, 'reason': 'closer', 'm': m})
            self._end_episode('done')
            self._tried = []
            self._sends = {}
            self._interrupts = {}
            return
        reason, end_t = self._ended(bb, now_ns)
        # 게임 화면이 아닌 동안(이 생산자가 멈춘 동안) 끝났어도 끝난 시각으로 판단한다
        if reason is not None and reason not in _NORMAL_ENDS and end_t < self._until_ns:
            return self._interrupt(reason, now_ns, m)
        alive = reason is None and now_ns < self._until_ns
        if alive and self._walk_last_ns is not None:
            self._walk_ms += (now_ns - self._walk_last_ns) / 1e6
        self._walk_last_ns = now_ns if alive else None
        self._see_min(m)
        short = self._walk_ms < self._min_walk_ms
        if new_end:
            return self._interrupt('end', now_ns, m) if short else self._fail('end', m)
        if m is not None and ref is not None and m >= ref + self._p['far_m']:
            if self._worse_since is None:
                self._worse_since = now_ns
            if (now_ns - self._worse_since) / 1e6 >= self._p['fail_hold_ms']:
                return self._fail('farther', m)
        else:
            self._worse_since = None
        if now_ns >= self._until_ns:
            if short:
                self._interrupt('timeout', now_ns, m)
            else:
                self._fail('timeout', m)

    def _interrupt(self, cause: str, now_ns: int, m: Optional[int]) -> None:
        """중단된(또는 거의 걷지 못한) 시도: 그 오프셋을 쓴 것으로 치지 않고 resend_ms 뒤 다시 낸다. max_interrupts번 넘게 중단되면 실패로 센다."""
        n = self._interrupts.get(self._offset, 0) + 1
        self._interrupts[self._offset] = n
        if n > self._p['max_interrupts']:
            return self._fail('interrupted', m)
        self._retries += 1
        self._emit(SRC, 'loop_heading_retry', {'id': self._bias_id, 'offset': self._offset, 'cause': cause,
                                               'walk_ms': round(self._walk_ms), 'n': n})
        if self._offset in self._tried:
            self._tried.remove(self._offset)
        self._state = 'want'
        self._resend_after_ns = now_ns + int(self._p['resend_ms'] * 1e6)
        self._worse_since = None
        self._walk_last_ns = None

    def _fail(self, reason: str, m: Optional[int]) -> None:
        self._failed += 1
        self._emit(SRC, 'loop_heading_result', {'id': self._bias_id, 'ok': False, 'reason': reason, 'm': m})
        self._state = 'want'
        self._worse_since = None
        self._walk_last_ns = None

    def stats(self) -> dict:
        return {'issued': self._issued, 'ok': self._ok, 'failed': self._failed, 'retries': self._retries,
                'unseen': self._unseen, 'exhausted': self._exhausted, 'stalls': self._stalls,
                'stall_ms': round(self._stall_ms), 'objective_changes': self._obj_changes,
                'objective_resets': self._obj_resets, 'state': self._state, 'tried': list(self._tried), 'loops_seen': self._loops_seen, 'ep_min_m': self._ep_min}
