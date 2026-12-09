"""전투 중 물러나기·무기 꺼내기·제자리 서기 BT 잎(카드 mission.retreat).

  조건  weapon_draw_pending, heal_ready, retreat_ready, combat_on, combat_hold_ready
  행동  draw_weapon(즉시형), tap_heal(즉시형), combat_retreat(지속형)

왜 있나: 27차(20261205-091606) 253.2초 전투가 시작된 뒤 3초 동안 해골이 안 보여(enemy_engageable 거짓) 전투 가지가 돌지
않았고, 이미 돌던 경로 우회·달리기가 무기를 넣은 채 적 쪽으로 달렸다(체력 200→107). 256.2초 첫 교전의 첫 탭은 무기를 꺼내는
데 쓰였고, 교전 뒤 양보(yield_ms) 동안 경로 달리기가 되살아나 적에게 돌진했다(257.9~260.3초, 체력 11→0). 그래서
- 전투가 시작되면 그 전투에서 한 번 fire_key를 탭해 무기를 꺼낸다(draw_weapon, 사건 weapon_draw).
- 전투 신호가 켜졌고 해골이 안 보이면(enemy_seen 거짓, enemy_engageable 거짓) 180도 돌아 온 쪽으로 run_ms 달린 뒤 다시 180도 돌아 적 쪽을
  보고 settle_ms 선다(combat_retreat, 사건 retreat_start·retreat_end). 그때 해골이 보이면 앞선 전투 가지가 교전한다.
  한 전투에서 max_retreats번까지만 한다(끝없이 도망만 가지 않게).
  해골이 보이는데 교전 뒤 양보(yield_ms) 중이면 물러나지 않고 적을 본 채 선다(Head 12-05: 원거리 적에게 등을 보이면 피해는
  그대로이고 쏘는 시간만 준다, 상한은 27차처럼 안 보이는 적에게 맞을 때 쓴다).
  이 전투에서 해골을 봤으면 마지막으로 본 뒤 RETREAT_SEEN_MS 안에는 물러나지 않고 선다(Head 12-05 U1). 38차 20261205-163408:
  교전 8번이 모두 해골을 lost_ms 넘게 놓쳐(엄폐물 뒤) halted로 끝났고 0.0~0.1초 뒤 물러나기가 180도 돌아 달렸다. 적은 2~10 m
  앞 엄폐물 뒤였고 등을 돌린 채 방벽에 막혀 회복하는 사이 근접해 왔다(목숨 2·3, HP 200→0 2.6초). 처음부터 해골을 못 본
  전투(등 뒤·안 보이는 적)는 지금처럼 물러난다. 본 시각은 bb.combat_seen_ns(전투 시작 시각보다 뒤일 때만: 시작 때 그 값은
  시작 시각이다)와 교전 잎의 combat_engage.last_seen_ns(전투 시작 이후), 갈매기표 없는 마름모(엄폐물 뒤 적, U2)를 본
  bb.combat_cover_ns(전투 시작 이후) 중 늦은 것이다. 지금 마름모가 보이면(enemy_cover) 물러나지 않는다(mission_combat의 turn_to_cover가
  그쪽으로 돈다). 고립 갈매기표(enemy_chevron, U3)도 같다: 보이면 물러나지 않고, engage_chevron이 쓴 combat_engage.chevron_seen_ns도
  본 시각으로 친다. U4a부터 bb.combat_seen_ns는 마름모와 같은 자리에서 이어진 고립 갈매기표로도 늘어나므로, 쏘지 않은(피격 없는)
  갈매기표도 사라진 뒤 RETREAT_SEEN_MS 동안 물러나지 않게 한다(본 적에게 등을 돌리지 않는다는 U1과 같은 뜻). 한계: 전투 첫 틱의 관측에만 해골이 있고
  (그 틱은 무기 꺼내기 가지가 이겨 교전이 시작되지 않는다) 다음 틱에 새 프레임에서 사라지면 본 것으로 치지 않는다.
- 전투 신호가 켜져 있는 동안 위 둘이 아니면 제자리에 선다(combat_on → noop). task_mission이 이기니 route의 follow_route·우회·
  달리기가 돌지 않는다. 적 표시(해골·마름모·이어진 고립 갈매기표, U4a)를 못 본 채 hold_max_ms가 지나면(bb.combat_seen_ns,
  MissionMonitor가 쓴다) 서기를 풀어 경로·대화·마커 가지가 다시 돈다(전투 신호가 붙어 버리면 영영 서 있지 않게). 적 표시가 다시
  보이면 서기로 돌아간다.
- 카드 mission.retreat.heal {key, max_taps 기본 2, at_ms 기본 [1500, 3000], tap_ms 기본 150, hp_frac 기본 0.6, min_gap_ms 기본 2000}이
  있으면 전투 중 heal.key를 tap_ms 탭한다(heal_ready → tap_heal, 사건 heal_tap{n, ms, by, hp}). 물러나기와 상관없다.
  체력 숫자(신호 hp, perception.hp_number)를 읽으면(by 'hp'): HP가 max_hp x hp_frac 이하일 때 한 번 누르고, 두 번째는 앞 탭에서
  min_gap_ms가 지났고 HP가 다시 문턱 이하로 떨어졌을 때 누른다. '다시 떨어짐'은 앞 탭 뒤 HP가 문턱 위로 올라갔다가(회복이 먹음)
  다시 문턱 이하가 된 것, 또는 문턱 위로 못 올라갔어도 앞 탭 때 HP보다 낮아진 것이다(회복 +66이 문턱을 못 넘긴 채 또 맞았다).
  체력을 못 읽으면(by 'time', hp None) 전투 신호가 켜진 뒤 at_ms 각 시각에 누른다(E의 방식). 두 방식 모두 지난 at_ms 칸은 쓴 것으로 치고,
  탭 하나가 칸 하나 이상을 쓴다(체력으로 누른 직후 못 읽게 되어도 바로 다음 칸 시각에 또 누르지 않는다). 체력을 읽는 동안 지난 칸도
  쓴 것으로 친다(가득 찬 HP를 읽다가 못 읽게 돼도 가득 찬 채 누르지 않는다). 체력 탭 뒤 시각 탭도 min_gap_ms를 띄운다. HP 0은 누르지 않는다.
  12-05 Head(F): 33차 20261205-110337 시각 기준 탭이 HP 200에서 1번 낭비됐고 두 탭이 3초 안에 다 쓰였다. 한 번에 약 +66.
  heal.confirm_reads(정수 >= 1)가 있으면(12-06 U15) 위 두 문단의 누를 때 판단을 바꾼다: 시각 기준 탭은 없고(못 읽으면 누르지 않는다),
  새 관측(frame_id)의 원시 읽기 신호 hp_read(perception.hp_number)를 센다. 0 < hp_read <= hp_frac x max_hp면 낮은 읽기 +1(앞 낮은
  읽기에서 read_gap_ms 기본 5000을 넘었으면 1부터), 문턱 위면 0으로 되돌리고 앞 탭이 있으면 다음 탭을 무장, 0이면 0으로 되돌리고,
  못 읽으면(None) 그대로 둔다. 낮은 읽기가 confirm_reads 이상이고 마지막 낮은 읽기가 read_gap_ms 안이며 그 값이 위의 min_gap_ms·
  무장(또는 앞 탭 때보다 낮음) 조건을 지나면 누른다(by 'read', hp는 그 읽기 값). 누른 뒤 낮은 읽기 수는 0이다. 확정 hp가 0 이하면
  누르지 않는다. 20261206-025539 77.6·79.2초(앞 읽기 0 뒤 못 읽음)와 20261206-023956 25.59초(전투 1.6초)처럼 시각 기준 탭이
  전투를 시작하자마자 두 충전을 썼고, 확정 전 읽기 한 번(143, 앞뒤 못 읽음)으로도 눌렸다.
  한 전투에서 max_taps번까지(사이버펑크 X 칸 회복 주사기는 충전 2개). 늦게 돌아 여러 시각이 한꺼번에 지났으면 한 번만 누르고
  지난 칸은 건너뛴다(연달아 두 번 눌러 충전을 버리지 않게). 안전 조건은 무기 꺼내기와 같다(전투 신호 + 게임 화면).
  12-05 Head: 물러나기 시작 때 누르던 32차 4번은 HP 200(가득)과 HP 0·6(이미 죽는 중)에서만 눌려 중간 HP 회복이 한 번도
  시험되지 않았다. 32차 수치로 +1.5초는 HP 100~150, +3.0초는 50~100 구간이다. 누름 길이 80 ms는 충전이 2→2였다.
  회복량은 재지 않았다: 27차 체력 막대의 빨간 비율은 HP 0에서도 0.22~0.34라 HP를 못 따른다. 키는 controls에 두지 않는다
  (slm_only.action_list가 controls의 키 있는 조작을 모두 SLM 행동으로 내놓아 기준선 행동 목록이 바뀐다, fire_key와 같은 까닭).
  tap_heal은 탭을 보낸 뒤에도 늘 FAILURE를 돌려준다: 이 가지는 전투 가지 앞이지만 같은 틱에 뒤 가지(교전·물러나기·서기)가
  이어서 돌아 도는 중인 물러나기·교전을 halt하지 않는다(SUCCESS면 ReactiveFallback이 뒤 가지를 끊는다).
한계(12-05 32차 20261205-103036): '180도 돌면 적을 등진다'는 가정이 1차 전투에서 틀렸다(적이 등 뒤에 있어 돌자마자 해골이 보여
교전이 물러나기를 끊었다). HP 200→0이 2.5~5.7초라 물러나기·회복 모두 시간이 짧다.
180도는 지금 바라보는 쪽 기준이다. 전투가 시작될 때 대개 경로 방향(적 쪽)을 보고 달리던 중이라 그 반대가 온 쪽이다.
U7(12-05 Head, 깊이 신호 perception.depth.cover_cues): 물러나기 40번 중 37번이 halted였다(route-2 R8). 깊이로 뒤쪽 반원에서 가장 트인 방향
retreat_open_deg(지금 시점 기준 시계 방향 +, 몸 yaw를 넘겨 프레임 뒤에 돈 만큼 고친다. yaw는 actuator.look_dx_total / 카드 units_per_degree)가 있고
retreat_open이 RETREAT_OPEN_MIN(0.4)보다 크면 고정 180도 대신 그 각으로 돌고 달린다(돌아와 적 쪽을 볼 때는 반대로 -각). 값이 없거나 0.4 이하(눈 확인에서 벽·차)면
지금과 같다(180도, 돌아올 때도 180도). 사건 retreat_start{n, deg, src}: deg는 처음 돈 각, src는 'depth'(깊이 방향)|'fixed'(고정 180도).

전투 한 번은 MissionMonitor가 쓰는 bb['combat_since_ns'](전투 신호가 켜진 시각, 꺼지면 None)로 가른다.
블랙보드(이 잎들만 쓴다): bb['combat_retreat'] {'episode': int, 'retreats': int, 'drawn': bool, 'running': bool, 'heals': int}. episode가
지금 전투와 다르면 새 전투로 보고 0부터 센다. heal.confirm_reads가 있으면 tap_heal이 heal_frame(마지막으로 센 frame_id)·heal_low_n·
heal_low_ns·heal_low_hp(낮은 읽기 수, 마지막 낮은 읽기의 시각·값)도 쓴다. running은 물러나기가 도는 중이라는 표시다: 그동안 retreat_ready는 상한·프레임
신선도를 다시 보지 않는다(세 번째 물러나기가 시작 틱에 수를 3으로 올리자 다음 틱 가드가 끊어 180도 돈 채로 서는 일을 막는다).
안전 규칙: 무기 꺼내기 탭은 mission_combat과 같은 조건(신호 combat이 True 그 자체이고 게임 화면)일 때만 보낸다.
차량 확정(mission_gate.trigger_block 'in_vehicle', 12-06 Head U12) 중에는 보내지 않고 꺼낸 것으로 치지도 않는다(내린 뒤 꺼낸다).
카드에 mission.retreat이나 mission_combat의 설정(mission.combat·perception.enemy_marker·perception.combat)이 없으면 조건은
거짓이고 행동은 FAILURE이다.
돌파(12-06 R17, bb['breakthrough'] {'active', 'until_ns'}를 mission_breakaway가 쓴다, mission_combat.breaking_through) 중에는 retreat_ready와
제자리 서기(combat_hold_ready: combat_on이고 돌파 중이 아님)가 거짓이다(도는 물러나기도 끊는다). 키가 없거나 모양이 틀리면 이전 동작.
"""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Optional

from agent.contracts import Intent, Status
from agent.perception.depth import cover_cues
from agent.runtime.leaves import _key, _send_look, look_units
from agent.runtime.mission_combat import (_can_fire, _config, _finite, _frame_fresh, _hp_dead, _signals,
                                          breaking_through, enemy_engageable, recent_hit_arc_deg)
from agent.runtime.mission_crouch import stand_before_move
from agent.runtime.mission_firehold import fire_hold_enabled, note_tap, pressing
from agent.runtime.mission_gate import fire_block, trigger_block
from agent.runtime.mission_goal import turn_allowed

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

LEASE_MS = 300
TURN_DEG = 180.0
RETREAT_OPEN_MIN = 0.4                             # 깊이 물러날 방향의 트임이 이 값보다 커야 쓴다(0.4 이하는 눈 확인에서 모두 벽이나 차였다)
HEAL_TAP_MS = 150
HEAL_MAX_TAPS = 2
HEAL_AT_MS = (1500, 3000)
HEAL_HP_FRAC = 0.6
HEAL_GAP_MS = 2000
HEAL_READ_GAP_MS = 5000
HEAL_RECHARGE_RETRY_MS = 12_000.0                          # v5.33 (subgoal): 충전식 회복기 0충전 탭 뒤 하향 래칫 해소 재시도 간격
HEAL_RECHARGE_HP_FRAC = 0.45                               # v5.33 (subgoal): 이 비율 이하 저체력이 오래 이어지면 자연 회복 소폭 상승에도 재시도
MISREAD_RATIO = 5                                          # 앞 읽기의 1/5 아래이면서 자릿수가 적으면 자리 빠짐 오독
RETREAT_SEEN_MS = 4000
SUBGOAL_HOLD_MAX_MS = 22_000.0                             # v5.58 (subgoal): 적 표시·최근 피격 없는 빈 골목 전투 대기 상한(45s→22s)
SUBGOAL_HOLD_HIT_GRACE_MS = 10_000.0                       # v5.58 (subgoal): 최근 10초 내 피격 시 카드 hold_max_ms 유지


def _spec(ctx) -> Optional[dict]:
    """mission.retreat 절. mission_combat 설정도 다 있을 때만."""
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    spec = mission.get('retreat') if isinstance(mission, dict) else None
    if not isinstance(spec, dict) or _config(ctx) is None:
        return None
    return spec


REDRAW_MS = 2000                                       # 넣은 무기를 다시 꺼내기까지 앞 탭 뒤 기다림(확정에 두 관측이 든다)
DRAW_MAX = 3                                           # 한 전투의 꺼내기 탭 상한
SUBGOAL_DRAW_MAX = 18                                  # v5.45 (subgoal): 그랩·경직 중 꺼내기 누락 시 슬롯 순환 재시도 상한
SUBGOAL_REDRAW_MS = 2500                               # v5.45 (subgoal): DRAW_MAX 이후 holstered 확정 재시도 간격
SUBGOAL_UNCONFIRMED_REDRAW_MS = 3500                   # v5.45 (subgoal): 전투 시작 뒤 무기 HUD 미확정 + reticle_unknown 재시도 간격
SUBGOAL_FIRE_DRAW_COOLDOWN_MS = 6000.0                 # v5.48 (subgoal): 최근 빨강·발사 직후 실외 HUD 깜박임·재장전 중 무기 교체 방지 창
_DRAW_SLOT_KEYS = ('1', '2', '3')


def _is_subgoal_mode(ctx) -> bool:
    svcs = getattr(ctx, 'services', None)
    return isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None


def _input_resting(ctx) -> bool:
    bb = getattr(ctx, 'bb', None)
    snap = getattr(ctx, 'snap', None)
    return bool((isinstance(snap, Mapping) and snap.get('input_rest') is True)
                or (bb is not None and bb.get('input_rest') is True))


def _has_drawn_hud(ctx) -> bool:
    sigs = _signals(ctx)
    if not isinstance(sigs, Mapping):
        return False
    if sigs.get('weapon_drawn') is True:
        return True
    mag = sigs.get('ammo_mag')
    return isinstance(mag, int) and not isinstance(mag, bool)


def _draw_switch_spec(ctx) -> tuple[tuple[str, ...], int]:
    card = ctx.services.get('card') if isinstance(getattr(ctx, 'services', None), Mapping) else None
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    weapon = mission.get('weapon') if isinstance(mission, dict) else None
    sw = weapon.get('switch') if isinstance(weapon, dict) else None
    if not isinstance(sw, dict):
        return (), 80
    raw_keys = sw.get('keys')
    keys = tuple(k for k in raw_keys if k in _DRAW_SLOT_KEYS) if isinstance(raw_keys, list) else ()
    raw_ms = sw.get('tap_ms', 80)
    tap_ms = int(raw_ms) if (_finite(raw_ms) and raw_ms > 0) else 80
    return keys, tap_ms


def _has_episode_weapon_use(ctx, episode: Optional[int]) -> bool:
    bb = getattr(ctx, 'bb', None)
    if bb is None or episode is None:
        return False
    for key in ('combat_fire_ns', 'aim_good_ns'):
        ts = bb.get(key)
        if _finite(ts) and float(ts) >= float(episode):
            return True
    return False


def _recent_weapon_use(ctx, episode: Optional[int], window_ms: float = SUBGOAL_FIRE_DRAW_COOLDOWN_MS) -> bool:
    bb = getattr(ctx, 'bb', None)
    if bb is None or episode is None:
        return False
    for key in ('combat_fire_ns', 'aim_good_ns'):
        ts = bb.get(key)
        if _finite(ts) and float(ts) >= float(episode) and 0.0 <= (ctx.now_ns - float(ts)) / 1e6 < window_ms:
            return True
    return False


def _draw_combat_ok(ctx, use_sg: bool) -> bool:
    if not use_sg:
        return combat_on(ctx)
    if _input_resting(ctx) or _spec(ctx) is None or not _can_fire(ctx) or _hp_dead(ctx):
        return False
    return combat_on(ctx) or trigger_block(ctx) == 'holstered'


def _episode(ctx) -> Optional[int]:
    since = ctx.bb.get('combat_since_ns') if getattr(ctx, 'bb', None) is not None else None
    return int(since) if _finite(since) else None


def _state(ctx, episode: int) -> dict:
    """지금 전투의 기록. 다른 전투의 기록이면 새로 시작한다."""
    state = ctx.bb.get('combat_retreat')
    if not isinstance(state, dict) or state.get('episode') != episode:
        state = {'episode': episode, 'retreats': 0, 'drawn': False, 'running': False, 'heals': 0, 'heal_slot': 0,
                 'heal_last_ns': None, 'heal_last_hp': None, 'heal_armed': False}
    return dict(state)


def _body_yaw_deg(ctx) -> Optional[float]:
    """지금 몸 yaw(도): actuator.look_dx_total / 카드 controls.look.units_per_degree. 어느 쪽이든 없거나 정수·양수가 아니면 None(보정 없음)."""
    total = getattr(ctx.actuator, 'look_dx_total', None)
    card = ctx.services.get('card')
    upd = ((card.control('look') if card is not None else None) or {}).get('units_per_degree')
    if not isinstance(total, int) or isinstance(total, bool) or not _finite(upd) or upd <= 0:
        return None
    return total / upd


def _recent_rear_hit_deg(ctx) -> Optional[float]:
    """Return signed rear hit angle (|deg| >= 100, +right) from live signal or yaw-compensated 1.5s cache."""
    d = recent_hit_arc_deg(ctx, max_age_ms=1_500.0)
    return d if (d is not None and abs(d) >= 100.0) else None


def _retreat_deg(ctx) -> tuple[float, str]:
    """(처음 돌 각, src). 깊이가 뒤쪽 트인 방향을 주고 트임이 RETREAT_OPEN_MIN보다 크면 (그 방위, 'depth'), 아니면 (TURN_DEG, 'fixed').
    yaw 보정 뒤 방위가 |각| < 90(앞쪽 반원, 적 쪽)이 되면 믿지 않고 고정 각을 쓴다(리뷰 P2-1: 프레임 뒤 몸이 돈 만큼 옮기면 뒤쪽 칸이 앞으로 넘어올 수 있다).
    subgoal 모드에서 고른 후퇴 각이 최근 후방 피격 방향(|deg| >= 100)과 45도 이내면 반대 후측방으로 비켜 후퇴한다(v5.56/v5.57)."""
    cues = cover_cues(ctx.snap, ctx.now_ns, _body_yaw_deg(ctx))
    deg, open_ = cues['retreat_open_deg'], cues['retreat_open']
    if deg is not None and open_ is not None and open_ > RETREAT_OPEN_MIN and abs(deg) >= 90.0:
        out_deg, src = float(deg), 'depth'
    else:
        out_deg, src = TURN_DEG, 'fixed'
    if _is_subgoal_mode(ctx):
        rear_hit = _recent_rear_hit_deg(ctx)
        if rear_hit is not None:
            cdiff = abs(((out_deg - rear_hit + 180.0) % 360.0) - 180.0)
            if cdiff < 45.0:
                mirrored = -out_deg
                mirror_diff = abs(((mirrored - rear_hit + 180.0) % 360.0) - 180.0)
                if src == 'depth' and abs(out_deg) <= 155.0 and mirror_diff >= 45.0:
                    out_deg = mirrored
                else:
                    out_deg = -125.0 if rear_hit > 0.0 else 125.0
    return out_deg, src


def combat_on(ctx) -> bool:
    """카드에 mission.retreat이 있고 전투 중이고(combat is True, 게임 화면), 적 표시를 못 본 시간이 hold_max_ms 안이다."""
    spec = _spec(ctx)
    if spec is None or not _can_fire(ctx):
        return False
    seen = ctx.bb.get('combat_seen_ns') if getattr(ctx, 'bb', None) is not None else None
    hold_ms = float(spec['hold_max_ms'])
    if _is_subgoal_mode(ctx):
        hit_ns = ctx.bb.get('hit_ns') if getattr(ctx, 'bb', None) is not None else None
        recent_hit = _finite(hit_ns) and 0.0 <= (ctx.now_ns - float(hit_ns)) / 1e6 < SUBGOAL_HOLD_HIT_GRACE_MS
        if not recent_hit:
            hold_ms = min(hold_ms, SUBGOAL_HOLD_MAX_MS)
    return not _finite(seen) or (ctx.now_ns - seen) / 1e6 < hold_ms


def combat_hold_ready(ctx) -> bool:
    """전투 중 제자리에 선다: combat_on이고 돌파 중이 아니다(R17)."""
    return combat_on(ctx) and not breaking_through(ctx)


def weapon_draw_pending(ctx) -> bool:
    """전투 중이고 무기 꺼내기 탭을 보낼 때다(_draw_due)."""
    episode = _episode(ctx)
    use_sg = _is_subgoal_mode(ctx)
    if episode is None or not _draw_combat_ok(ctx, use_sg):
        return False
    state = _state(ctx, episode)
    if use_sg:
        changed = False
        if not state.get('ever_drawn') and (_has_drawn_hud(ctx) or _has_episode_weapon_use(ctx, episode)):
            state['ever_drawn'] = True
            changed = True
        if _has_drawn_hud(ctx) and not state.get('drawn') and trigger_block(ctx) != 'holstered':
            state['drawn'] = True
            changed = True
        if changed:
            ctx.bb.set('combat_retreat', state)
    return _draw_due(ctx, state, use_sg=use_sg, episode=episode)


def _draw_due(ctx, state: dict, *, use_sg: bool = False, episode: Optional[int] = None) -> bool:
    """아직 안 꺼냈거나, 무기를 넣은 것이 확정(holstered)이고 앞 탭 뒤 대기 시간이 지났고 상한 미만이다."""
    if not state['drawn']:
        return True
    draws = int(state.get('draws', 0))
    last = state.get('draw_ns')
    elapsed_ms = 1e9 if not _finite(last) else (ctx.now_ns - float(last)) / 1e6
    if not use_sg:
        return trigger_block(ctx) == 'holstered' and draws < DRAW_MAX and elapsed_ms >= REDRAW_MS
    if draws >= SUBGOAL_DRAW_MAX:
        return False
    if _recent_weapon_use(ctx, episode):
        return False
    if trigger_block(ctx) == 'holstered':
        gap_ms = REDRAW_MS if draws < DRAW_MAX else SUBGOAL_REDRAW_MS
        return elapsed_ms >= gap_ms
    if not state.get('ever_drawn') and not _has_drawn_hud(ctx) and fire_block(ctx) == 'reticle_unknown':
        sigs = _signals(ctx)
        wcls = sigs.get('weapon_class') if isinstance(sigs, Mapping) else None
        if (
            isinstance(sigs, Mapping)
            and sigs.get('weapon_drawn') is None
            and sigs.get('ammo_mag') is None
            and wcls in (None, '', 'unknown')
            and elapsed_ms >= SUBGOAL_UNCONFIRMED_REDRAW_MS
        ):
            return True
    return False


def draw_weapon(ctx) -> Status:
    """무기 꺼내기 탭을 보낸다. subgoal 모드에서는 첫 fire_key 탭 뒤에도 holstered가 이어지면 슬롯 키(1·2·3)를 순환한다."""
    episode = _episode(ctx)
    use_sg = _is_subgoal_mode(ctx)
    if episode is None or not _draw_combat_ok(ctx, use_sg):
        return FAILURE
    if trigger_block(ctx) == 'in_vehicle':             # 차 위에서는 누르지 않는다. 넣은 무기(holstered)는 이 탭으로 꺼낸다(U12)
        return FAILURE
    state = _state(ctx, episode)
    prior_draws = int(state.get('draws', 0))
    if use_sg:
        if _has_drawn_hud(ctx) or _has_episode_weapon_use(ctx, episode):
            state['ever_drawn'] = True
        if _has_drawn_hud(ctx) and not state.get('drawn') and trigger_block(ctx) != 'holstered':
            state['drawn'] = True
            ctx.bb.set('combat_retreat', state)
            return FAILURE
        if not _draw_due(ctx, state, use_sg=True, episode=episode):
            return FAILURE
    state.update(drawn=True, draws=prior_draws + 1, draw_ns=ctx.now_ns)
    ctx.bb.set('combat_retreat', state)                # 보내기가 거절돼도 바로 되풀이하지 않는다
    cfg = _config(ctx)
    if pressing(ctx):                                  # 연사 누름 중이면 무기는 나와 있다: 탭은 누름의 기한만 늘린다
        return FAILURE
    send_key = cfg['fire_key']
    send_ms = cfg['fire_ms']
    send_tag = 'draw'
    if use_sg and prior_draws >= 1:
        sw_keys, sw_ms = _draw_switch_spec(ctx)
        bel = ctx.bb.get('belief') if getattr(ctx, 'bb', None) is not None else None
        bel_ok = bel is None or getattr(bel, 'state_class', None) == 'gameplay'
        if sw_keys and bel_ok:
            cycle = (*sw_keys, cfg['fire_key'])
            cand = cycle[(prior_draws - 1) % len(cycle)]
            if cand in _DRAW_SLOT_KEYS:
                send_key, send_ms, send_tag = cand, sw_ms, 'weapon'
    if not ctx.actuator.send(Intent('tap', key=send_key, ms=send_ms, tag=send_tag)):
        return FAILURE
    if send_tag == 'draw' and fire_hold_enabled(ctx):
        note_tap(ctx, cfg['fire_ms'])                  # 바로 뒤의 누름이 이 탭에 이어 붙지 않게 gap_ms를 센다
    ctx.emit('bt', 'weapon_draw', {'ms': int((ctx.now_ns - episode) / 1e6)})
    return SUCCESS


def _heal_spec(ctx) -> Optional[dict]:
    spec = _spec(ctx)
    heal = spec.get('heal') if spec is not None else None
    if not (isinstance(heal, dict) and heal.get('key')):
        return None
    svcs = getattr(ctx, 'services', None)
    if isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None:
        card = svcs.get('card')
        mission_fn = getattr(card, 'mission', None)
        mission = mission_fn() if callable(mission_fn) else None
        combat = mission.get('combat') if isinstance(mission, dict) else None
        rfx = combat.get('reflex') if isinstance(combat, dict) and isinstance(combat.get('reflex'), dict) else None
        if rfx is not None:
            out = dict(heal)
            mt = rfx.get('heal_max_taps')
            if isinstance(mt, int) and not isinstance(mt, bool) and mt >= 1:
                out['max_taps'] = mt
            hf = rfx.get('heal_hp_frac')
            if _finite(hf) and 0.0 < float(hf) < 1.0:
                out['hp_frac'] = float(hf)
            mg = rfx.get('heal_min_gap_ms')
            if _finite(mg) and float(mg) > 0.0:
                out['min_gap_ms'] = float(mg)
            return out
    return heal


def _heal_slot(ctx, heal: dict, episode: int) -> int:
    """전투 신호가 켜진 뒤 지금까지 시각이 된 at_ms 칸 수."""
    elapsed = (ctx.now_ns - episode) / 1e6
    return sum(1 for t in heal.get('at_ms', HEAL_AT_MS) if elapsed >= t)


def _max_hp(ctx) -> Optional[int]:
    """카드 perception.hp_number.max_hp. 카드에 그 절이 없으면 None."""
    card = ctx.services.get('card')
    fn = getattr(card, 'hp_number', None)
    spec = fn() if callable(fn) else None
    return int(spec['max_hp']) if isinstance(spec, dict) else None


def _hp(ctx) -> tuple[Optional[int], Optional[int]]:
    """(확정 체력 신호 hp, 카드 perception.hp_number.max_hp). 카드에 그 절이 없거나 못 읽었으면 (None, None)."""
    max_hp = _max_hp(ctx)
    v = _signals(ctx).get('hp')
    if max_hp is None or not isinstance(v, (int, float)) or isinstance(v, bool):
        return None, None
    return int(v), max_hp


def heal_ready(ctx) -> bool:
    """전투 중이고(combat is True, 게임 화면) 이 전투의 회복 탭이 max_taps번 남았다. 누를지는 tap_heal이 정한다."""
    heal, episode = _heal_spec(ctx), _episode(ctx)
    if heal is None or episode is None or not _can_fire(ctx):
        return False
    bb = getattr(ctx, 'bb', None)
    bel = bb.get('belief') if bb is not None else None
    if bel is not None and getattr(bel, 'state_class', None) != 'gameplay':
        return False
    return _state(ctx, episode).get('heals', 0) < heal.get('max_taps', HEAL_MAX_TAPS)


def _hp_due(ctx, heal: dict, state: dict, hp: int, max_hp: int) -> bool:
    """체력 숫자 기준으로 지금 누를 때다. 문턱 위면 다음 탭을 무장(heal_armed)한다(state를 고친다). HP 0(죽는 중)은 누르지 않는다."""
    if hp <= 0:
        return False
    if hp > heal.get('hp_frac', HEAL_HP_FRAC) * max_hp:
        if state.get('heal_last_ns') is not None:
            state['heal_armed'] = True
        return False
    last = state.get('heal_last_ns')
    if last is None:
        return True
    last_hp = state.get('heal_last_hp')
    gap_ms = float(heal.get('min_gap_ms', HEAL_GAP_MS))
    svcs = getattr(ctx, 'services', None)
    use_sg = isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
    # v5.17: Emergency 2nd inhaler charge when HP keeps dropping to critical (<= 38%) under heavy burst fire
    hp_ratio = (hp / float(max_hp)) if max_hp > 0 else 1.0
    if use_sg and hp_ratio <= 0.38 and last_hp is not None and hp < last_hp:
        gap_ms = min(gap_ms, 5000.0)
    elapsed_ms = (ctx.now_ns - last) / 1e6
    if elapsed_ms < gap_ms:
        return False
    # v5.33: Break downward last_hp ratchet when an earlier tap fired on 0 charges and passive low-HP regen
    # raised hp >= last_hp while the rechargeable inhaler finished refilling (Round S 341.7..374.0s).
    if use_sg and hp_ratio <= HEAL_RECHARGE_HP_FRAC and elapsed_ms >= max(gap_ms, HEAL_RECHARGE_RETRY_MS):
        return True
    return bool(state.get('heal_armed')) or last_hp is None or hp < last_hp


def _gap_passed(ctx, heal: dict, state: dict) -> bool:
    """앞 탭이 체력 숫자 기준(heal_last_hp가 있다)이었으면 min_gap_ms가 지났다. 시각 탭끼리는 at_ms 간격을 그대로 쓴다."""
    last = state.get('heal_last_ns')
    if last is None or state.get('heal_last_hp') is None:
        return True
    return (ctx.now_ns - last) / 1e6 >= heal.get('min_gap_ms', HEAL_GAP_MS)


def _count_read(ctx, heal: dict, state: dict, max_hp: int) -> None:
    """새 관측(frame_id)의 원시 읽기 hp_read를 한 번 센다(state를 고친다). 낮은 읽기는 수를 올리고(앞 낮은 읽기에서 read_gap_ms를
    넘었으면 1부터), 문턱 위는 0으로 되돌리고 앞 탭이 있으면 무장, 0 읽기는 0으로 되돌리고, 못 읽으면 그대로다. 자리 빠짐 오독
    (_digit_drop)은 못 읽음과 같다."""
    frame = getattr(ctx.snap.get('obs'), 'frame_id', None)
    if frame is None or frame == state.get('heal_frame'):
        return
    state['heal_frame'] = frame
    read = _signals(ctx).get('hp_read')
    if not isinstance(read, int) or isinstance(read, bool) or _digit_drop(ctx, heal, state, read):
        return
    state['heal_good'] = (read, ctx.now_ns) if read > 0 else None
    if read > heal.get('hp_frac', HEAL_HP_FRAC) * max_hp:
        state['heal_low_n'] = 0
        if state.get('heal_last_ns') is not None:
            state['heal_armed'] = True
    elif read <= 0:
        state['heal_low_n'] = 0
    else:
        state['heal_low_n'] = state.get('heal_low_n', 0) + 1 if _low_fresh(ctx, heal, state) else 1
        state['heal_low_ns'] = ctx.now_ns
        state['heal_low_hp'] = read


def _digit_drop(ctx, heal: dict, state: dict, read: int) -> bool:
    """read_gap_ms 안의 앞 읽기보다 자릿수가 적고 1/MISREAD_RATIO 아래인 양수 읽기(20261206-003127: 165 뒤 16이 2.5초 이어지고 170).
    버린 읽기는 앞 읽기를 갱신하지 않아, read_gap_ms 넘게 이어지면 진짜 값으로 센다."""
    good = state.get('heal_good')
    if good is None or read <= 0 or (ctx.now_ns - good[1]) / 1e6 > heal.get('read_gap_ms', HEAL_READ_GAP_MS):
        return False
    return len(str(read)) < len(str(good[0])) and read * MISREAD_RATIO < good[0]


def _low_fresh(ctx, heal: dict, state: dict) -> bool:
    """마지막 낮은 읽기가 read_gap_ms 안이다."""
    last = state.get('heal_low_ns')
    return last is not None and (ctx.now_ns - last) / 1e6 <= heal.get('read_gap_ms', HEAL_READ_GAP_MS)


def _read_due(ctx, heal: dict, state: dict) -> Optional[int]:
    """confirm_reads 방식에서 지금 누를 때면 마지막 낮은 읽기 값, 아니면 None(state를 고친다)."""
    max_hp = _max_hp(ctx)
    if max_hp is None:
        return None
    _count_read(ctx, heal, state, max_hp)
    hp, _ = _hp(ctx)
    if hp is not None and hp <= 0:                          # 확정 0은 죽는 중이다
        return None
    if state.get('heal_low_n', 0) < heal['confirm_reads'] or not _low_fresh(ctx, heal, state):
        return None
    low = state['heal_low_hp']
    return low if _hp_due(ctx, heal, state, low, max_hp) else None


def tap_heal(ctx) -> Status:
    """누를 때면 heal.key를 tap_ms 한 번 탭한다. confirm_reads가 있으면 원시 읽기만 본다(_read_due). 없으면
    누를 때는 _hp_due, 체력을 못 읽으면 새 at_ms 칸이다. 지난 at_ms 칸은 모두 쓴 것으로 친다.
    체력을 읽는 동안 지난 칸도 쓴 것으로 친다(못 읽게 되면 그 뒤 칸만 쓴다). 체력 탭 뒤의 시각 탭도 min_gap_ms를 띄운다.
    거절돼도 되풀이하지 않는다. 늘 FAILURE다(곁가지: task_mission이 같은 틱에 뒤 가지로 넘어가 도는 중인 물러나기·교전을 끊지 않는다)."""
    if not heal_ready(ctx):
        return FAILURE
    heal, episode = _heal_spec(ctx), _episode(ctx)
    state = _state(ctx, episode)
    if heal.get('confirm_reads') is not None:
        hp = _read_due(ctx, heal, state)
        by = 'read' if hp is not None else None
    else:
        hp, max_hp = _hp(ctx)
        if hp is not None:
            state['heal_slot'] = max(state.get('heal_slot', 0), _heal_slot(ctx, heal, episode))   # 읽는 동안 지난 칸은 쓴 것으로 친다
            by = 'hp' if _hp_due(ctx, heal, state, hp, max_hp) else None
        else:
            due = state.get('heal_slot', 0) < _heal_slot(ctx, heal, episode) and _gap_passed(ctx, heal, state)
            by = 'time' if due else None
    if by is None:
        ctx.bb.set('combat_retreat', state)             # 무장 표시·읽기 수를 남긴다
        return FAILURE
    if by == 'read':
        state['heal_low_n'] = 0
    state['heals'] = state.get('heals', 0) + 1
    state['heal_slot'] = max(_heal_slot(ctx, heal, episode), state.get('heal_slot', 0) + 1)   # 탭마다 칸 하나 이상을 쓴다
    state['heal_last_ns'] = ctx.now_ns
    state['heal_last_hp'] = hp
    state['heal_armed'] = False
    ctx.bb.set('combat_retreat', state)
    if not ctx.actuator.send(Intent('tap', key=heal['key'], ms=heal.get('tap_ms', HEAL_TAP_MS), tag='heal')):
        return FAILURE
    ctx.emit('bt', 'heal_tap', {'n': state['heals'], 'ms': int((ctx.now_ns - episode) / 1e6), 'by': by, 'hp': hp})
    return FAILURE


def _last_seen_ns(ctx, episode: int) -> Optional[float]:
    """이 전투에서 적 표시(해골, 갈매기표 없는 마름모, 고립 갈매기표)를 마지막으로 본 시각. 본 적이 없으면 None."""
    seen = ctx.bb.get('combat_seen_ns')
    engage = ctx.bb.get('combat_engage')
    times = [seen] if _finite(seen) and seen > episode else []
    last = engage.get('last_seen_ns') if isinstance(engage, dict) else None
    cover = ctx.bb.get('combat_cover_ns')
    chevron = engage.get('chevron_seen_ns') if isinstance(engage, dict) else None
    times += [t for t in (last, cover, chevron) if _finite(t) and t >= episode]
    return max(times) if times else None


def retreat_ready(ctx) -> bool:
    """전투 유지 중이고(combat_on) 해골이 안 보이고(enemy_seen 거짓, enemy_engageable 거짓), 엄폐물 뒤 마름모(enemy_cover)도 안 보이고,
    이 전투에서 본 적 표시(해골·마름모·고립 갈매기표)를 RETREAT_SEEN_MS 이상 못 봤거나 본 적이 없고, 이 전투에서 빠져나가기(mission_breakaway)를
    하지 않았고, 물러나기가 도는 중이거나 프레임이 신선하고 이 전투의 물러나기가 max_retreats번 남았다. 돌파 중(R17)이면 거짓.
    새로 시작은 처음 돌 각이 목표 문(mission_goal.turn_allowed, U14)을 지나야 한다. 도는 중인 것은 끊지 않는다."""
    spec = _spec(ctx)
    episode = _episode(ctx)
    if spec is None or episode is None or not combat_on(ctx) or enemy_engageable(ctx) or breaking_through(ctx):
        return False
    if any(_signals(ctx).get(k) is True for k in ('enemy_seen', 'enemy_cover', 'enemy_chevron')):   # 보이는 적에게는 등을 돌리지 않는다
        return False
    last = _last_seen_ns(ctx, episode)                          # 방금 본 적은 엄폐물 뒤에 있다: 등을 돌리지 않고 선다(U1)
    if last is not None and (ctx.now_ns - last) / 1e6 < RETREAT_SEEN_MS:
        return False
    ba = ctx.bb.get('combat_breakaway')                         # 빠져나간 전투에서는 돌아서 적 쪽으로 달리지 않는다(G)
    if isinstance(ba, dict) and ba.get('episode') == episode and ba.get('done'):
        return False
    state = _state(ctx, episode)
    if state.get('running'):
        return True
    cfg = _config(ctx)
    delay = cfg.get('retreat_delay_ms', 0.0) if isinstance(cfg, dict) else 0.0
    if delay > 0.0 and 0 <= (ctx.now_ns - episode) / 1e6 < delay:
        return False
    from agent.runtime.mission_weapon import weapon_switch_settling
    if weapon_switch_settling(ctx):
        return False
    return bool(_frame_fresh(ctx) and state['retreats'] < spec['max_retreats']
                and turn_allowed(ctx, _retreat_deg(ctx)[0]))


class CombatRetreat:
    """180도(깊이가 트인 뒤쪽 방향을 주면 그 각, U7) 돌기 → run_ms 동안 앞으로 달리기(forward + sprint) → 돌아오기(180도, 깊이 각이면 -각) → settle_ms 서기. 지속형이다.

    시작할 때 이 전투의 물러나기 수를 하나 올리고 retreat_start{n}을 낸다. 전투 신호가 꺼지거나 게임 화면이 아니면 끝
    (combat_off, FAILURE), 다 하면 끝(done, SUCCESS), 입력이 거절되면 끝(refused, FAILURE). halt돼도(앞 가지에 해골이
    보였을 때 등) retreat_end{reason halted}를 낸다. 끝·halt 때 누른 이동 키를 뗀다.
    """

    def __init__(self) -> None:
        self._active = False
        self._result = FAILURE
        self._keys: list = []

    def start(self, ctx) -> None:
        self._active = False
        self._result = FAILURE
        spec, episode = _spec(ctx), _episode(ctx)
        keys = [_key(ctx, 'forward'), _key(ctx, 'sprint')]
        if spec is None or episode is None or keys[0] is None:
            return
        state = _state(ctx, episode)
        state['retreats'] += 1
        state['running'] = True
        ctx.bb.set('combat_retreat', state)
        self._episode = episode
        self._spec = spec
        self._keys = [k for k in keys if k]
        self._deg, src = _retreat_deg(ctx)
        self._back_deg = TURN_DEG if abs(self._deg) == TURN_DEG else -self._deg  # 돌아와 적 쪽을 볼 때 비스듬한 후퇴각은 정확히 역회전
        self._t0 = ctx.now_ns
        self._phase = 'turn'
        self._phase_t0 = ctx.now_ns
        self._active = True
        ctx.emit('bt', 'retreat_start', {'n': state['retreats'], 'deg': self._deg, 'src': src})
        stand_before_move(ctx)                             # 웅크렸으면 첫 이동 키보다 먼저 일어선다(U8a)

    def tick(self, ctx) -> Status:
        if not self._active:
            return self._result
        if not _can_fire(ctx):
            return self._finish(ctx, 'combat_off', FAILURE)
        elapsed = (ctx.now_ns - self._phase_t0) / 1e6
        card = ctx.services.get('card')
        if self._phase == 'turn':
            if not _send_look(ctx, look_units(card, self._deg)):
                return self._finish(ctx, 'refused', FAILURE)
            self._next(ctx, 'run')
        elif self._phase == 'run':
            if elapsed >= self._spec['run_ms']:
                self._release(ctx)
                self._next(ctx, 'face')
            else:
                lease = max(1, min(LEASE_MS, int(self._spec['run_ms'] - elapsed)))
                for key in self._keys:
                    if not ctx.actuator.send(Intent('hold', key=key, ms=lease, tag='retreat')):
                        return self._finish(ctx, 'refused', FAILURE)
        elif self._phase == 'face':
            if not _send_look(ctx, look_units(card, self._back_deg)):
                return self._finish(ctx, 'refused', FAILURE)
            self._next(ctx, 'settle')
        elif elapsed >= self._spec['settle_ms']:
            return self._finish(ctx, 'done', SUCCESS)
        return RUNNING

    def halt(self, ctx) -> None:
        if self._active:
            self._finish(ctx, 'halted', FAILURE)

    def _next(self, ctx, phase: str) -> None:
        self._phase = phase
        self._phase_t0 = ctx.now_ns

    def _release(self, ctx) -> None:
        for key in self._keys:
            ctx.actuator.send(Intent('release', key=key, tag='retreat'))

    def _finish(self, ctx, reason: str, status: Status) -> Status:
        self._active = False
        self._result = status
        self._release(ctx)
        state = _state(ctx, self._episode)
        state['running'] = False
        ctx.bb.set('combat_retreat', state)
        ctx.emit('bt', 'retreat_end', {'reason': reason, 'ms': int((ctx.now_ns - self._t0) / 1e6)})
        return status


def retreat_ms(spec: dict) -> float:
    """물러나기 한 번을 감싸는 Timeout. 돌기 두 번과 단계 넘김이 한 틱씩이라 틱이 200 ms로 늘어도 서기가 잘리지 않게 1초를 둔다."""
    return spec['run_ms'] + spec['settle_ms'] + 1000


def register_retreat_leaves(registry: Any) -> None:
    registry.register_condition('combat_on', combat_on)
    registry.register_condition('combat_hold_ready', combat_hold_ready)
    registry.register_condition('weapon_draw_pending', weapon_draw_pending)
    registry.register_action('draw_weapon', draw_weapon, instant=True)
    registry.register_condition('heal_ready', heal_ready)
    registry.register_action('tap_heal', tap_heal, instant=True)
    registry.register_condition('retreat_ready', retreat_ready)
    registry.register_action('combat_retreat', CombatRetreat)
    from agent.runtime.mission_breakaway import register_breakaway_leaves   # mission_breakaway가 이 모듈을 가져오므로 늦게 가져온다
    register_breakaway_leaves(registry)
    from agent.runtime.mission_stealth import register_stealth_leaves       # 같은 까닭(mission_combat을 가져온다)
    register_stealth_leaves(registry)
    from agent.runtime.mission_relocate import register_relocate_leaves     # mission_relocate가 이 모듈을 가져온다
    register_relocate_leaves(registry)
    from agent.runtime.mission_hitturn import register_hit_turn_leaves      # mission_hitturn이 mission_combat을 가져온다
    register_hit_turn_leaves(registry)
    from agent.runtime.mission_weapon import register_weapon_leaves         # mission_weapon이 mission_combat을 가져온다
    register_weapon_leaves(registry)
    from agent.runtime.mission_crouch import register_crouch_leaves         # 위 잎들과 같은 사슬
    register_crouch_leaves(registry)
