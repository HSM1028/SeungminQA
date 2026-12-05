"""전투 중 자리 옮기기 BT 잎(카드 mission.retreat.relocate, 12-05 Head U5).

  조건  relocate_ready
  행동  combat_relocate(지속형)

왜 있나: 42차 20261205-184418 86~266초 약 3분을 같은 승용차 앞에 서 있었다. 고립 갈매기표는 관측 285/285 보였고(차 창 너머 적 2)
34발이 모두 조준선 청록(차체)이었다. U4a로 전투 중 경로 걷기가 막혔고 갈매기표 발사는 '최근 피격' 문으로 막혀, 남은 가지가 제자리
서기(combat_on → noop)뿐이었다. U5의 청록 문(mission_combat._cyan_blocked)이 엄폐물 발사를 막으면 더 오래 서게 된다. 그래서
- 전투 유지 중(combat_on) 진척이 stall_ms 동안 없으면 자리를 옮긴다. 진척 시각은 이 전투 시작(bb.combat_since_ns), 조준선 빨강·명중
  표시(bb.aim_good_ns, MissionMonitor), 발사(bb.combat_fire_ns, 교전 잎), 앞 자리 옮기기가 끝난 시각 중 늦은 것이다.
  발사가 진척인 까닭: 발사는 조준선이 청록이 아닐 때만 나온다(청록이면 교전이 쏘지 않고 끝낸다) - 곧 정당한 교전이다.
  탄약이 없으면(bb.ammo_empty가 True, U5 탄약: 43차는 탄약이 빈 뒤에도 163발을 눌렀다) 빨강·발사는 진척이 아니다(맞힐 수도 쏠 수도 없다).
- 옮기기는 옆걸음과 전진을 번갈아 한다(한 전투 안에서 n번째가 짝수면 옆걸음, 홀수면 전진). 옆걸음은 카드 controls의 left·right를
  strafe_ms 누르고 방향을 옆걸음마다 바꾼다(번갈아). 누르는 중 막히면(bb.blocked, BLOCKED_FLIP_MS 뒤) 한 번 반대쪽으로 바꾸고 반대쪽을
  다시 strafe_ms 누른다(BumpMonitor는 이동 키를 약 0.7초 누른 뒤에야 막힘을 낸다). 전진은
  화면에 퀘스트 마커가 보이면(marker_seen, |marker_bearing| > MARKER_ALIGN_DEG) 먼저 그쪽으로 한 번 돌고(bearing x 전투 turn_gain)
  forward를 advance_ms 누른다. 마커가 없으면 경로(minimap_route의 신호 route_visible·route_bearing)가 보일 때 |route_bearing| >
MARKER_ALIGN_DEG이면 그쪽으로 먼저 돈다(리뷰 P2: 마커도 경로도 없을 때만 지금 보는 쪽, 곧 엄폐물 쪽으로 걷는다). 아무것도 없으면
지금 보는 쪽(겨누던 표시 쪽)으로 누른다. 옆걸음 뒤 stall_ms가 다시 지나도 진척이 없으면
  전진이 온다(옆걸음 시작부터 strafe_ms + stall_ms, 카드 값으로 약 4초).
- 트리에서 교전·갈매기표·마름모 돌기·물러나기 뒤, 제자리 서기 앞이다: 겨눌 표적이 있고 엄폐물이 아니면 교전이 이기고(조준선이
  빨강이 되면 옮기는 중에도 교전이 끊고 쏜다), 표시가 안 보이면 물러나기가 먼저다. 옮기는 중 조준선이 청록이면 교전·마름모 돌기가
  끊지 않는다(mission_combat._relocating). 다른 가지가 끊으면(halted) 끝난 시각을 진척으로 치지 않는다(끊긴 옮기기는 바로 다시 온다).
끊긴 옮기기는 수·옆걸음 수도 올리지 않는다: 다음 시작이 같은 종류·같은 방향으로 다시 한다(독립 리뷰 P2. 올리면 다른 가지가 끊을 때마다
종류·방향이 바뀌었다). 수는 끝날 때(halted가 아닌 끝) 올리고, relocate_start의 n은 시작할 때 '몇 번째'(지금 수 + 1)로 낸다.
새 키는 없다(controls의 left·right·forward, 마우스 시점). 발사하지 않는다. 안전: 전투 신호 combat이 True 그 자체이고 게임 화면이고
(카드 dying·death는 게임 화면이 아니다) 체력으로 죽지 않았을 때(_hp_dead)만 누르고, 아니면 끝내며 누른 키를 뗀다.
블랙보드(이 잎만 쓴다): bb['combat_relocate'] {'episode': int, 'n': int(끝난 옮기기 수), 'strafes': int, 'running': bool, 'last_end_ns': int|None}.
episode가 지금 전투와 다르면 0부터 센다. running인 동안 relocate_ready는 진척·프레임 신선도를 다시 보지 않는다.
U8c(12-06 Head): 우리가 웅크린 지 mission.crouch.hold_move_ms 안이면 새로 시작하지 않는다(mission_crouch.holds_move: 63차에 웅크리고 2초 뒤
옮기기가 일으켜 세우기를 되풀이했다). 돌파(bb['breakthrough'], mission_combat.breaking_through, R17) 중에는 시작하지도 잇지도 않는다.
R9(12-05 Head, 54차): route 벽 훑기 중(bb.route_scan_active True, bb.route_scan_until_ns가 정수면 now 이하)이고 마지막 hit_turn 돌기(bb.combat_hit_turn.t_ns) 뒤 카드 hit_turn.hold_ms 안이면
relocate_ready는 시작하지 않는다(거짓, mission_hitturn.scan_hold. 훑기 중 판정은 until도 본다(_route_scanning). 절이 없으면 이 문은 없다). 이미 running이면 그대로다.
U7(12-05 Head, 깊이 신호: perception.depth.depth_cues. 낡았거나 없으면 값이 None이고 아래는 하나도 일어나지 않아 동작이 그대로다):
(1) 옆걸음 방향: side_open_right - side_open_left(둘 다 있을 때, round 3)가 SIDE_MARGIN(0.2) 이상이면 오른쪽, -SIDE_MARGIN 이하면 왼쪽(트인 쪽)을 먼저 누른다
(반대쪽은 막혀 바꿀 때 쓴다). 차이가 작거나 신호가 없으면 지금처럼 번갈아(strafes 짝홀). 옆걸음 수(strafes)는 방향과 상관없이 센다.
(2) 앞이 막혔으면(front_blocked가 True 그 자체) 전진 차례를 옆걸음으로 대신한다(막힌 벽에 w를 advance_ms 누르지 않는다). 그 차례도 한 번으로 세어 n이 올라가므로
다음은 옆걸음 차례(짝수)다: 옆걸음이 연달아 두 번 나오고 그 다음 차례가 전진이다(가장 작은 변경: 차례 구조·카드 키를 건드리지 않는다).
사건: relocate_start{n, kind, key, bearing, src, side_l, side_r, front_blocked}(kind strafe|advance, bearing은 돈 각, 안 돌았으면 0.0,
src는 깊이가 결정(옆걸음 방향 또는 전진 대신 옆걸음)을 바꿨으면 'depth', 아니면 'alt'. side_l·side_r·front_blocked는 그때 읽은 깊이 신호(없으면 None)),
relocate_end{reason, ms, flipped}(reason done|combat_off|refused|halted). last_end_ns는 halted가 아닐 때만 쓴다.
(3) 정면에 쏠 대상이 있으면 시작을 미룬다(_target_ahead: bb.combat_target_ns가 hit_turn.target_ms 안이고 지금 조준선이 청록이 아니고 탄약이 있고,
진척 없이 stall_ms + TARGET_DEFER_MAX_MS(2초) 안). 청록·탄약 없음이면 쏠 수 없어 U5대로 옮기고, 상한 뒤에도 옮긴다(쏘지 못하는 대상에 영영 서지 않게).
이미 running이면 끊지 않는다. hit_turn 절이 없으면 문이 없다. 깊이와 상관없는 문이라 depth가 꺼진 실행에서도 돈다(동치는 (1)(2)에만 해당).
앞이 계속 막혀 있으면 모든 차례가 옆걸음이 된다. 끊긴(halted) 옮기기를 다시 시작할 때 종류(전진 대신 옆걸음)·방향은 그때 깊이를 다시 읽어 정한다
(의도: 막힘은 몸이 움직이면 바뀐다. 깊이 신호가 없으면 기존처럼 같은 종류·방향으로 다시 한다).
"""
from __future__ import annotations

from typing import Any, Optional

from agent.contracts import Intent, Status
from agent.perception.depth import depth_cues
from agent.runtime.leaves import _key, _send_look, look_units
from agent.runtime.mission_combat import (_ammo_empty, _can_fire, _config, _finite, _frame_fresh, _hp_dead, _signals,
                                          breaking_through)
from agent.runtime.mission_crouch import holds_move, stand_before_move
from agent.runtime.mission_hitturn import _spec as _hit_spec, scan_hold
from agent.runtime.mission_retreat import LEASE_MS, _episode, _spec, combat_on

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

MARKER_ALIGN_DEG = 10.0                               # 마커가 이 안이면 돌지 않고 바로 전진
BLOCKED_FLIP_MS = 300                                 # 옆걸음을 누른 뒤 이만큼 지나서도 막혔으면 반대쪽으로
TARGET_DEFER_MAX_MS = 2000                            # 대상 문이 stall_ms 뒤로 relocate를 미룰 수 있는 최대 시간(U7 3, 리뷰 P1: 쏘지 못하는 대상에 영영 서지 않게)
SIDE_MARGIN = 0.2                                     # 좌우 트임 차이가 이 이상일 때만 깊이로 방향을 고른다(route_leaves.SIDE_MARGIN과 같다)


def _relocate_spec(ctx) -> Optional[dict]:
    """mission.retreat.relocate 절. mission.retreat·mission_combat 설정도 다 있을 때만."""
    spec = _spec(ctx)
    relocate = spec.get('relocate') if spec is not None else None
    return relocate if isinstance(relocate, dict) else None


def _state(ctx, episode: int) -> dict:
    """지금 전투의 기록. 다른 전투의 기록이면 새로 시작한다."""
    state = ctx.bb.get('combat_relocate')
    if not isinstance(state, dict) or state.get('episode') != episode:
        state = {'episode': episode, 'n': 0, 'strafes': 0, 'running': False, 'last_end_ns': None}
    return dict(state)


def _progress_ns(ctx, episode: int, state: dict) -> float:
    """진척 시각: 전투 시작, 조준선 빨강·명중, 발사, 앞 자리 옮기기 끝 가운데 늦은 것(이 전투 안의 것만).
    탄약이 없으면(_ammo_empty) 빨강·명중·발사는 진척이 아니다."""
    times = [episode]
    shooting = () if _ammo_empty(ctx) else (ctx.bb.get('aim_good_ns'), ctx.bb.get('combat_fire_ns'))
    for t in (*shooting, state.get('last_end_ns')):
        if _finite(t) and t >= episode:
            times.append(t)
    return max(times)


def _depth_signals(ctx) -> tuple:
    """(front_blocked, side_open_left, side_open_right). 깊이 신호가 없거나 낡았으면 (None, None, None)."""
    cues = depth_cues(ctx.snap, ctx.now_ns)
    return cues['front_blocked'], cues['side_open_left'], cues['side_open_right']


def _open_side(left, right) -> Optional[str]:
    """트인 쪽 'left'|'right'. 오른쪽 - 왼쪽이 SIDE_MARGIN 이상이면 오른쪽, 반대면 왼쪽, 그 밖(신호 없음·차이 작음)은 None."""
    if left is None or right is None:
        return None
    diff = round(right - left, 3)                         # 0.7 - 0.5 같은 부동소수점 오차가 경계를 넘지 않게
    if diff >= SIDE_MARGIN:
        return 'right'
    return 'left' if -diff >= SIDE_MARGIN else None


def _target_ahead(ctx, idle_ms: float, stall_ms: float) -> bool:
    """정면에 쏠 대상이 있다(U7 3): bb.combat_target_ns(MissionMonitor, 조준선 빨강·갈매기표·enemy_seen)가 카드 hit_turn.target_ms 안이고
    지금 조준선이 청록이 아니고 탄약이 있고, 진척 없는 시간(idle_ms)이 stall_ms + TARGET_DEFER_MAX_MS 안이다.
    - 청록이면 대상이 엄폐물 뒤라 쏠 수 없다: U5대로 옮긴다(42차, 시험 test_cyan_crosshair_blocks_fire_and_relocates_instead_of_standing).
    - 탄약이 없으면(_ammo_empty) 쏠 수 없다: U5대로 옮긴다(리뷰 P1-2, 43차).
    - 상한(리뷰 P1-1): 갈매기표가 계속 보이는데 무장되지 않았고 조준선이 unknown이면 대상 시각이 늘 새롭다. 미룸은 대상이 한두 관측 깜빡일
      때 교전이 다시 서게 하려는 것이라, 진척 없이 stall_ms를 TARGET_DEFER_MAX_MS 넘기면 미루지 않는다.
    hit_turn 절이 없으면(대상 시각을 안 쓴다) 늘 거짓이다. 깊이와 상관없는 문이라 depth가 꺼진 실행에서도 돈다."""
    spec = _hit_spec(ctx)
    target = ctx.bb.get('combat_target_ns')
    if spec is None or not _finite(target) or _signals(ctx).get('reticle_state') == 'cyan' or _ammo_empty(ctx):
        return False
    if idle_ms >= stall_ms + TARGET_DEFER_MAX_MS:
        return False
    return ctx.now_ns - target < spec['target_ms'] * 1_000_000


def relocate_ready(ctx) -> bool:
    """전투 유지 중이고(combat_on) 체력으로 죽지 않았고 돌파 중이 아니고, 옮기는 중이거나 프레임이 신선하고 진척이 stall_ms 동안 없었고
    방금 웅크린 것(holds_move)이 아니다."""
    relocate, episode = _relocate_spec(ctx), _episode(ctx)
    if relocate is None or episode is None or not combat_on(ctx) or _hp_dead(ctx) or breaking_through(ctx):
        return False
    state = _state(ctx, episode)
    if state.get('running'):
        return True
    if scan_hold(ctx) or holds_move(ctx):                 # route 훑기 중 마지막 hit_turn 돌기 뒤 hold_ms 안(R9), 방금 웅크림(U8c)
        return False
    if not _frame_fresh(ctx):
        return False
    idle_ms = (ctx.now_ns - _progress_ns(ctx, episode, state)) / 1e6
    if _target_ahead(ctx, idle_ms, relocate['stall_ms']):  # 정면에 쏠 대상이 있으면 사격이 먼저(U7 3, U4c와 같은 원칙)
        return False
    return idle_ms >= relocate['stall_ms']


class CombatRelocate:
    """옆걸음(strafe_ms) 또는 전진(advance_ms, 마커가 보이면 먼저 그쪽으로 돈다). 지속형이다.

    시작할 때 relocate_start를 낸다(n은 이 전투의 몇 번째인지). 옮기기 수는 halted가 아니게 끝날 때 올린다. 전투 신호가 꺼지거나 게임 화면이 아니거나 체력으로 죽으면
    끝(combat_off, FAILURE), 다 하면 끝(done, SUCCESS), 입력이 거절되면 끝(refused, FAILURE). halt돼도 relocate_end{halted}를 낸다.
    끝·halt 때 누른 이동 키를 떼고 끝난 시각을 last_end_ns에 쓴다.
    """

    def __init__(self) -> None:
        self._active = False
        self._result = FAILURE
        self._key: Optional[str] = None

    def start(self, ctx) -> None:
        self._active = False
        self._result = FAILURE
        self._key = None
        relocate, episode = _relocate_spec(ctx), _episode(ctx)
        if relocate is None or episode is None:
            return
        state = _state(ctx, episode)
        kind = 'strafe' if state['n'] % 2 == 0 else 'advance'
        blocked, side_l, side_r = _depth_signals(ctx)
        src = 'alt'
        if kind == 'advance' and blocked is True:         # 앞이 막혔으면 벽에 w를 누르지 않고 옆걸음으로 대신한다(U7)
            kind, src = 'strafe', 'depth'
        if kind == 'strafe':
            self._names = ('left', 'right') if state['strafes'] % 2 == 0 else ('right', 'left')
            side = _open_side(side_l, side_r)
            if side is not None:                          # 트인 쪽 먼저(U7), 반대쪽은 막혀 바꿀 때
                self._names = (side, 'left' if side == 'right' else 'right')
                src = 'depth'
            key = _key(ctx, self._names[0])
            self._ms = relocate['strafe_ms']
        else:
            key = _key(ctx, 'forward')
            self._ms = relocate['advance_ms']
        if key is None:
            return
        self._bearing = 0.0
        if kind == 'advance':
            signals = _signals(ctx)
            bearing = signals.get('marker_bearing')
            if not (signals.get('marker_seen') is True and _finite(bearing)):   # 마커가 없으면 경로 방향을 본다
                bearing = signals.get('route_bearing') if signals.get('route_visible') is True else None
            if _finite(bearing) and abs(bearing) > MARKER_ALIGN_DEG:
                self._bearing = float(bearing)
        state['running'] = True
        ctx.bb.set('combat_relocate', state)
        self._episode = episode
        self._kind = kind
        self._n = state['n'] + 1
        self._key = key
        self._flipped = False
        self._t0 = ctx.now_ns
        self._phase = 'turn' if self._bearing else 'move'
        self._move_t0 = ctx.now_ns
        self._active = True
        ctx.emit('bt', 'relocate_start', {'n': self._n, 'kind': kind, 'key': key, 'bearing': self._bearing, 'src': src,
                                          'side_l': side_l, 'side_r': side_r, 'front_blocked': blocked})
        stand_before_move(ctx)                             # 웅크렸으면 첫 이동 키보다 먼저 일어선다(U8a)

    def tick(self, ctx) -> Status:
        if not self._active:
            return self._result
        if not _can_fire(ctx) or _hp_dead(ctx):
            return self._finish(ctx, 'combat_off', FAILURE)
        if self._phase == 'turn':
            if not _send_look(ctx, look_units(ctx.services.get('card'), self._bearing * _config(ctx)['turn_gain'])):
                return self._finish(ctx, 'refused', FAILURE)
            self._phase = 'move'
            self._move_t0 = ctx.now_ns
            return RUNNING
        elapsed = (ctx.now_ns - self._move_t0) / 1e6
        if elapsed >= self._ms:
            return self._finish(ctx, 'done', SUCCESS)
        if (self._kind == 'strafe' and not self._flipped and elapsed >= BLOCKED_FLIP_MS
                and ctx.bb.get('blocked') is True):
            other = _key(ctx, self._names[1])
            if other is not None:
                ctx.actuator.send(Intent('release', key=self._key, tag='relocate'))
                self._key = other
                self._flipped = True
                self._move_t0 = ctx.now_ns                # 반대쪽도 strafe_ms
                elapsed = 0.0
        lease = max(1, min(LEASE_MS, int(self._ms - elapsed)))
        if not ctx.actuator.send(Intent('hold', key=self._key, ms=lease, tag='relocate')):
            return self._finish(ctx, 'refused', FAILURE)
        return RUNNING

    def halt(self, ctx) -> None:
        if self._active:
            self._finish(ctx, 'halted', FAILURE)

    def _finish(self, ctx, reason: str, status: Status) -> Status:
        self._active = False
        self._result = status
        if self._key is not None:
            ctx.actuator.send(Intent('release', key=self._key, tag='relocate'))
        state = _state(ctx, self._episode)
        state['running'] = False
        if reason != 'halted':                        # 다른 가지가 끊은 옮기기는 진척이 아니고, 수도 올리지 않는다(다시 같은 것을 한다)
            state['last_end_ns'] = ctx.now_ns
            state['n'] += 1
            state['strafes'] += self._kind == 'strafe'
        ctx.bb.set('combat_relocate', state)
        ctx.emit('bt', 'relocate_end', {'reason': reason, 'ms': int((ctx.now_ns - self._t0) / 1e6),
                                        'flipped': self._flipped})
        return status


def relocate_ms(relocate: dict) -> float:
    """옮기기 한 번을 감싸는 Timeout. 옆걸음은 막혀 바꾸면 두 번 누르고, 돌기 한 틱과 단계 넘김이 있어 1초를 둔다."""
    return max(2 * relocate['strafe_ms'], relocate['advance_ms']) + 1000


def register_relocate_leaves(registry: Any) -> None:
    registry.register_condition('relocate_ready', relocate_ready)
    registry.register_action('combat_relocate', CombatRelocate)
