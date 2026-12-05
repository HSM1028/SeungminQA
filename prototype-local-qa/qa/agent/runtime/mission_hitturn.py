"""맞은 쪽으로 돌기 BT 잎(카드 mission.combat.hit_turn, 12-05 Head U4b).

  조건  hit_turn_ready, hit_turn_holding
  행동  turn_to_hit(즉시형)

왜 있나: 45차 20261205-201459는 발사가 0이었다. HP 14~36으로 벽에 붙어 벽만 보고 있었고 피격 방향 호는 등 뒤에 계속 떴다. 전투
관측 318개 가운데 hit_direction_deg가 읽힌 것이 220개, 교전 5번은 모두 halted에 발사 0이었고 자리 옮기기(relocate) 28번이 벽 앞에서
맴돌았다. 해골·갈매기표·마름모는 화면 안의 표적이라 등 뒤에서 맞으면 하나도 보이지 않는다. 그래서
- 전투 신호 combat이 True 그 자체인 게임 화면에서 |hit_direction_deg| > min_deg(60)가 같은 부호로 연속 streak(2)관측(서로 다른
  frame_id)이면 그 방향으로 마우스로 가로만 돈다(deg x gain, look_units, _send_look이 MAX_MOVE 넘는 각을 나눠 보낸다). 세로 없음, 발사 없음.
  이 연속 수는 MissionMonitor가 센다(bb.hit_dir_streak). 돌고 나면 앞이 적 쪽이라 교전·갈매기표·조준선 빨강 발사 가지가 쏠 수 있다.
- 돈 뒤 hold_ms(1200) 동안은 자리 옮기기·물러나기·제자리 서기·route로 돌아가지 않고 제자리에 선다(hit_turn_holding → noop). 그 사이
  교전·갈매기표·빨강 발사 가지는 이 가지보다 앞이라 여전히 이긴다.
- 돌기는 gap_ms(2000)에 한 번까지(부호와 상관없이: 빙빙 돌기 방지). 연속을 이루는 관측은 모두 마지막 돌기 + LOOK_SETTLE_MS 뒤의
  것이어야 한다(돌기 전 낡은 호로 또 돌지 않게. 잎은 bb.hit_dir_streak.recent_ns의 최근 streak번째 시각으로 본다). MissionMonitor가 돌기 + 안정 시간 이전에 찍은 관측은 건너뛰고
  돌기 전에 시작한 연속은 돌기 뒤 첫 유효 관측에서 새로 시작한다. 그래서 호가 같은 부호로 끊기지 않고 이어져도(첫 돌기가 덜 돌았거나 공격자가
  계속 등 뒤일 때) 돌기 뒤 streak관측이 다시 모이고 gap_ms가 지나면 다시 돈다. 공격자가 바로 뒤라 각의 부호가 ±180 근처에서 뒤집혀도
  MissionMonitor가 |각| >= 150인 연속은 이어 센다(sign은 마지막 값이고 돌기는 마지막 각으로 한다).
  다시 돌기(마지막 돌기 뒤 두 번째부터)는 돌기 뒤 새 피격(bb.hit_ns > 마지막 돌기 + LOOK_SETTLE_MS, MissionMonitor가 체력 감소로 쓴다)이 있거나 지금 각이
  마지막 돌기 각과 원형 차이로 RETURN_DEG(30도) 이상 다를 때만 한다(호가 화면에 고정돼 돌아도 같은 각으로 남는 경우나 낡은 호로 2초마다
  또 도는 것을 막는다). 연속 시작 시각은 마지막 돌기만이 아니라 마지막 시점 이동(ctx.actuator.last_look_ns: 교전 조준·엄폐물 돌기·옮기기 돌기
  포함) + LOOK_SETTLE_MS보다도 뒤여야 한다(MissionMonitor는 이 시점 이동을 몰라도 된다: 잎이 연속의 최근 streak번째 관측 시각이 경계 뒤인지 보니, 다른 잎의 돌기가 끼어도 그 뒤 streak관측이 쌓이면 돈다).
- 안전: dying 믿음·게임 화면 밖·전투 꺼짐·체력 0(_hp_dead)이면 돌지도 서지도 않는다. 돌려면 프레임이 신선해야 한다(_frame_fresh).
  물러나기(bb.combat_retreat.running)나 빠져나가기(bb.combat_breakaway.running)가 도는 중이면 끊지 않는다(돌지 않는다).
  자리 옮기기는 끊어도 된다(halted 뒤 같은 종류로 다시 시작한다, mission_relocate).
새 키는 없다(마우스 시점만).

카드 mission.combat.hit_turn {min_deg 기본 60, streak 기본 2, gap_ms 기본 2000, hold_ms 기본 1200, gain 기본 1.0}. 절이 없으면 조건은
거짓이고 행동은 FAILURE다(트리에도 가지가 없다). 피격 방향 지각(perception.hit_direction)이 있어야 신호가 온다(카드 검증).

블랙보드: MissionMonitor가 bb.hit_dir_streak {'n', 'sign', 'deg'(마지막 값), 'frame_id', 't0_ns'(연속을 시작한 관측 시각), 'recent_ns'(현재 연속의 최근 유효 관측 시각 최대 8개, 오래된 것부터), 't_ns'}를 쓴다.
이 잎이 bb.combat_hit_turn {'t_ns'(돈 시각), 'deg', 'frame_id'}를 쓴다(돈 뒤에만).
사건: hit_turn{deg, units}(src bt, units는 보낸 가로 단위 합).
"""
from __future__ import annotations

from typing import Any, Optional

from agent.contracts import Status
from agent.runtime.leaves import _send_look, look_units
from agent.runtime.mission_combat import LOOK_SETTLE_MS, _finite, _frame_fresh, _hp_dead, _in_gameplay, _pos, _signals

SUCCESS, FAILURE = Status.SUCCESS, Status.FAILURE

DEFAULT_MIN_DEG = 60.0
DEFAULT_STREAK = 2
DEFAULT_GAP_MS = 2000.0
DEFAULT_HOLD_MS = 1200.0
DEFAULT_GAIN = 1.0
RETURN_DEG = 30.0                                     # 새 피격 없이 다시 돌려면 마지막 돌기 각과 이만큼(원형 차이) 달라야 한다


def _spec(ctx) -> Optional[dict]:
    """mission.combat.hit_turn 절(빠진 값은 기본값). 절이 없으면 None."""
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    combat = mission.get('combat') if isinstance(mission, dict) else None
    clause = combat.get('hit_turn') if isinstance(combat, dict) else None
    if not isinstance(clause, dict):
        return None
    streak = clause.get('streak', DEFAULT_STREAK)
    return {
        'min_deg': _pos(clause, 'min_deg', DEFAULT_MIN_DEG),
        'streak': int(streak) if _finite(streak) and streak >= 1 and streak == int(streak) else DEFAULT_STREAK,
        'gap_ms': _pos(clause, 'gap_ms', DEFAULT_GAP_MS),
        'hold_ms': _pos(clause, 'hold_ms', DEFAULT_HOLD_MS),
        'gain': _pos(clause, 'gain', DEFAULT_GAIN),
    }


def _alive_in_combat(ctx) -> bool:
    """전투 신호가 True 그 자체이고 게임 화면이고(dying은 게임 화면이 아니다) 체력으로 죽지 않았다."""
    return _signals(ctx).get('combat') is True and _in_gameplay(ctx) and not _hp_dead(ctx)


def _last_turn(ctx) -> Optional[dict]:
    last = ctx.bb.get('combat_hit_turn') if getattr(ctx, 'bb', None) is not None else None
    return last if isinstance(last, dict) and _finite(last.get('t_ns')) else None


def _angle_diff(a: float, b: Any) -> float:
    """두 각(도)의 원형 차이 0..180. b가 숫자가 아니면 180(비교할 수 없으면 다르다고 본다)."""
    if not _finite(b):
        return 180.0
    return abs((a - b + 180.0) % 360.0 - 180.0)


def _running(ctx, name: str) -> bool:
    state = ctx.bb.get(name)
    return isinstance(state, dict) and state.get('running') is True


def _turn_deg(ctx, spec: Optional[dict]) -> Optional[float]:
    """지금 돌 각(도, 부호 있음). 문 하나라도 어긋나면 None."""
    if spec is None or not _alive_in_combat(ctx) or not _frame_fresh(ctx):
        return None
    if _running(ctx, 'combat_retreat') or _running(ctx, 'combat_breakaway'):
        return None
    obs = ctx.snap.get('obs')
    streak = ctx.bb.get('hit_dir_streak')
    if obs is None or not isinstance(streak, dict) or streak.get('frame_id') != obs.frame_id:
        return None
    n, deg, recent = streak.get('n'), streak.get('deg'), streak.get('recent_ns')
    if not (_finite(n) and n >= spec['streak'] and _finite(deg) and abs(deg) > spec['min_deg']
            and isinstance(recent, list) and recent and all(_finite(t) for t in recent)):
        return None
    oldest = recent[-min(spec['streak'], len(recent))]                # 연속의 최근 streak관측 가운데 가장 오래된 것
    last = _last_turn(ctx)
    looked = getattr(ctx.actuator, 'last_look_ns', None)             # 교전 조준 등 다른 시점 이동도 호의 기준 화면을 바꾼다
    edges = [t for t in (last['t_ns'] if last is not None else None, looked) if _finite(t)]
    if edges and oldest <= max(edges) + LOOK_SETTLE_MS * 1_000_000:   # 최근 streak관측에 시점 이동 전(또는 직후 안정 전) 관측이 낀다
        return None
    if last is not None:
        if (ctx.now_ns - last['t_ns']) / 1e6 < spec['gap_ms']:
            return None
        hit = ctx.bb.get('hit_ns')
        if not (_finite(hit) and hit > last['t_ns'] + LOOK_SETTLE_MS * 1_000_000) and _angle_diff(deg, last.get('deg')) < RETURN_DEG:
            return None                                              # 새 피격도 없고 각도 그대로: 같은 호로 또 돌지 않는다
    return float(deg)


def hit_turn_ready(ctx) -> bool:
    """맞은 쪽으로 돌 때다(_turn_deg, 모듈 설명의 문 전부)."""
    return _turn_deg(ctx, _spec(ctx)) is not None


def turn_to_hit(ctx) -> Status:
    """호 쪽으로 deg x gain만큼 가로로 돈다(move만, 발사 없음). 문을 다시 확인해 어긋나면 FAILURE, 입력이 거절되면 FAILURE.
    돈 뒤 bb.combat_hit_turn을 쓰고 사건 hit_turn{deg, units}을 낸다."""
    spec = _spec(ctx)
    deg = _turn_deg(ctx, spec)
    if deg is None:
        return FAILURE
    units = look_units(ctx.services.get('card'), deg * spec['gain'])
    if not _send_look(ctx, units):
        return FAILURE
    ctx.bb.set('combat_hit_turn', {'t_ns': ctx.now_ns, 'deg': deg, 'frame_id': ctx.snap.get('obs').frame_id})
    ctx.emit('bt', 'hit_turn', {'deg': deg, 'units': units})
    return SUCCESS


def hit_turn_holding(ctx) -> bool:
    """마지막 돌기 뒤 hold_ms 안이고 전투 신호가 True인 게임 화면이고 체력 0이 아니다(제자리에 서서 앞쪽 교전을 기다린다)."""
    spec = _spec(ctx)
    last = _last_turn(ctx)
    if spec is None or last is None or not _alive_in_combat(ctx):
        return False
    return 0 <= (ctx.now_ns - last['t_ns']) / 1e6 < spec['hold_ms']


def register_hit_turn_leaves(registry: Any) -> None:
    registry.register_condition('hit_turn_ready', hit_turn_ready)
    registry.register_condition('hit_turn_holding', hit_turn_holding)
    registry.register_action('turn_to_hit', turn_to_hit, instant=True)
