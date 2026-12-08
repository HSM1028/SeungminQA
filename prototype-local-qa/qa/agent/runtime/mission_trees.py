"""미션 서브트리. 카드의 mission 절로 만든다(core_library와 같은 방식).

task_mission: 과제 가지(bb.goal.type == 'mission')의 본문. 할 일이 없으면 FAILURE라 루트가 route·기본 진행으로 넘어간다.
  - 카드 mission.combat.fire_hold가 있으면 맨 앞에 발사 누름 감시(fire_hold_enabled → fire_hold_guard, mission_firehold, 12-06 Head U10: 누르는 중이면
    놓을 이유를 매 틱 보고 놓는다)를 넣는다. 늘 FAILURE다.
  - 교전이 못 되돌린 세로 회전이 남았고 지금 되돌려도 되면(pitch_restore_pending) 되돌린다(restore_pitch). 전투 가지보다 앞이다.
  - 전투 신호가 켜져 있고 적 해골 표시가 보이면(enemy_engageable) 잠깐 서서 겨누고 쏜다(engage_enemy, 최대 engage_ms).
    끝나면 yield_ms 동안 조건이 거짓이라 이동(prompt·마커·route)이 돈다. 발사는 이 가지에서만 나온다.
  - 카드 mission.weapon이 있으면 무기 꺼내기(mission.retreat이 없으면 세로 회전 되돌리기, mission.combat이 없으면 웅크리기) 바로 뒤·교전 앞에
    무기 바꾸기(switch 절: weapon_switch_ready → switch_weapon: 탄약 없음 확정이고 전투 신호가 True인 gameplay에서 1·2·3 다음 슬롯 키)와 재장전(reload 절:
    reload_ready → tap_reload: 탄창 0·예비 > 0이고 게임 자동 재장전 대기가 지난 gameplay에서 r)을 넣는다(mission_weapon, Head 12-05 U6: 43차 탄약 000|000에서
    163발을 눌렀고 U5가 빈총 발사를 막았지만 쏠 수단이 없었다). 둘 다 즉시형이고 늘 FAILURE라 뒤 가지를 끊지 않는다(tap_heal 꼴). 재장전은 전투 신호가 필요 없어
    mission.combat이 없어도 돈다(그때는 맨 앞 웅크리기 뒤). 하위 절을 지우면 그 가지만 없고 weapon을 지우면 둘 다 없다.
  - 카드 mission.crouch가 있으면(mission.combat과 함께) 무기 가지 뒤·회복 앞(retreat이 없으면 세로 회전 되돌리기·무기 가지 뒤, 교전 앞)에 전투 중 웅크리기
    (combat_posture_enabled → combat_posture, mission_crouch: 막혔고 재장전·낮은 체력·피격이면 c, 전투 끝·경로 걷기 전·엄폐물을 벗어나면 일어선다)를 넣는다. 늘 FAILURE다.
  - 카드 mission.skill이 있으면(mission.combat과 함께) 웅크리기 가지 뒤·회복 앞(retreat이 없으면 교전 앞)에 전투 스킬(combat_skill_enabled →
    combat_skill, mission_skill: 깊이 거리가 두 번 읽히면 mouse_middle·ctrl·q 가운데 하나)을 넣는다. 늘 FAILURE다.
  - 카드 mission.retreat이 있으면(mission.combat과 함께) 전투 가지 앞에 무기 꺼내기(weapon_draw_pending → draw_weapon: 전투마다
    fire_key 한 번)와 회복(heal이 있으면 heal_ready → tap_heal: 체력 숫자가 문턱 아래일 때, confirm_reads가 없고 못 읽으면 전투 시작 뒤 at_ms 시각에), 뒤에 물러나기(retreat_ready → combat_retreat: 겨눌 적이 없으면 180도 돌아 run_ms 달리고 다시 돌아 선다, 이 전투에서 본 해골을 놓친 지
    RETREAT_SEEN_MS 안이면 물러나지 않고 선다, 전투마다 max_retreats번)와 전투 중 제자리 서기(combat_on → noop)를 넣는다. retreat.breakaway가 있으면 회복 뒤·교전 앞에
    경로 쪽 돌파(breakaway_ready → combat_breakaway: 목표가 가깝고 미니맵 경로가 보일 때 피격·이어진 사망·긴 갈매기표면 경로 쪽으로 run_ms 달린다,
    mission_breakaway)를 넣는다. 전투 신호가 켜진 동안 task_mission이 이겨
    route의 경로 달리기·우회가 돌지 않는다(27차 20261205-091606 253~256·258~260초에 무기를 넣은 채 적에게 달려가 죽었다).
  - 카드 perception.enemy_marker.lone_chevron이 있으면 교전 바로 뒤에 고립 갈매기표 교전(chevron_engageable → engage_chevron: 해골이
    없을 때 최근 3초 안 피격·체력 > 0·연속 2관측 등이 모두 참이면 겨누고 쏜다, fire_chevron)을 넣는다.
  - 카드 mission.combat.reticle_red가 있으면 고립 갈매기표 교전(없으면 해골 교전) 뒤·엄폐물 돌기 앞에 조준선 빨강 발사(reticle_red_ready →
    fire_reticle_red: 전투 신호가 True인 gameplay에서 조준선 빨강이 연속 streak(기본 2)관측이고 체력 > 0·탄약 있음·재장전 대기 아님이면 해골·갈매기표 없이도
    발사 간격마다 fire_key를 탭한다, 간격 전이면 탭 없이 SUCCESS로 가지를 쥔다, 사건 fire_reticle_red, Head 12-05 U5c)를 넣는다. 절을 지우면 가지가 없다.
  - 카드 mission.combat.hit_turn이 있으면 조준선 빨강 발사(없으면 갈매기표·해골 교전) 바로 뒤에 맞은 쪽으로 돌기(hit_turn_ready → turn_to_hit: 전투 신호가 True인
    gameplay에서 피격 방향 호가 |각| > min_deg로 같은 부호 연속 streak관측이면 그쪽으로 가로만 돈다, gap_ms에 한 번까지, 발사 없음)와 돈 뒤 hold_ms 동안 제자리 서기
    (hit_turn_holding → noop)를 넣는다(mission_hitturn, Head 12-05 U4b: 45차 20261205-201459 호가 등 뒤에 계속 떴는데 돌지 않아 발사 0). 엄폐물 돌기·물러나기·자리 옮기기·
    제자리 서기보다 앞이라 서 있는 동안에도 앞의 교전·갈매기표·빨강 발사 가지는 이긴다. 서기는 엄폐물 돌기(mission_cover)도 hold_ms 동안 막는다(의도: 돈 직후 시점을 다시
    뺏기지 않게). 절을 지우면 두 가지 모두 없다.
  - 카드 perception.enemy_marker.cover가 있으면 교전과 물러나기 사이에 엄폐물 뒤 적(갈매기표 없는 마름모) 쪽으로 돌기(cover_turn_ready →
    turn_to_cover, 쏘지 않는다)를 넣는다. mission.retreat도 있으면 combat_on과 같이 건다(전투 유지 상한 뒤에는 돌지 않는다).
  - 카드 mission.retreat.relocate가 있으면 물러나기와 제자리 서기 사이에 자리 옮기기(relocate_ready → combat_relocate: 전투 유지 중
    조준선 빨강·명중·발사 없이 stall_ms가 지나면 옆걸음 strafe_ms(번갈아)와 전진 advance_ms(마커가 보이면 그쪽으로 돌고)를 번갈아 한다,
    mission_relocate, 12-05 Head U5)를 넣는다. 조준선이 청록(엄폐물)이면 교전 가지가 서지 않고 이 가지로 넘어간다.
  - 카드 mission.stealth가 있으면 맨 앞에 웅크리기(crouch_due → tap_crouch: 같은 목표에서 진 전투가 deaths번 이어진 뒤(0이면 첫 목숨부터)
    목숨마다 gameplay가 settle_ms 이어지면 전투 밖에서 key를 탭하고(이미 웅크렸으면 건너뜀), 선 자세가 이어지면 다시 탭한다, mission_stealth)를 넣는다. 늘 FAILURE다.
  - 카드 mission.damage가 있으면 피해 반사(bb.damage_reflex.active, mission_damage.DamageReflex) 동안 뒤로 물러나(back_ms)
    150~180도 돌아서고 잠깐 선 뒤 걷는다(forward_ms). 반사는 전투 신호가 꺼졌을 때만 켜지니 전투 가지와 겹치지 않는다.
    안내·대화 유지 가지보다 앞이라 대화 유지 중에 불이 붙어도 반사가 이긴다.
  - 게임 중 상호작용 안내가 쓸 만하면(prompt_usable) 멈춰서 누른다(press_prompt).
  - 카드 mission.prompt.cue_m이 있으면 안내 키 상자가 보이고 목표가 cue_m 안일 때(prompt_cue_near) 글자 없이 누른다(press_prompt_cue).
    이 가지가 이기면 이동·시점 회전이 멎어 마주 볼 때만 뜨는 안내가 화면에 남는다.
  - 카드 mission.talk_hold가 있으면 대화 유지(bb.talk_hold.active, mission_talk.TalkHold) 동안 제자리에 선다(noop: 이동·시점 회전 없음).
    안내 가지보다 뒤라 유지 중에 뜬 안내는 누르고, 마커·route·탐색보다 앞이라 걸어 나가 대화를 끊지 않는다.
  - 미니맵 경로가 ROUTE_HIDDEN_MS(1초) 넘게 안 보이고 목표 마커가 보이면 마커 쪽으로 걷는다(steer_to_marker, 조건 route_hidden).
    경로가 보이면 route 가지가 맡는다(한 관측 깜빡임으로 경로 잎을 끊지 않는다: 12-05 Head B).
    카드 mission.marker.near_m이 있으면 목표가 가까울 때(marker_near)만 걷는다(멀면 마커 방향이 건물을 뚫고 가리킨다).
  - 카드 mission.upper_escape가 있으면 마커 걷기 앞에 위층 맴돌이 벗어나기(upper_escape_active, 경로 안 보임 → upper_turn 뒤 explore_roam, mission_upper)를
    넣는다. unstick이 참이면 그 앞에 구간마다 한 번의 빠져나오기 걸음(upper_unstick_pending)을 넣는다. 전투 가지보다 뒤다.
mission_dialog: dialog 부류의 기본 행동(카드 default_actions.dialog). 강조된 선택지를 고르고, 막힌 안내면 비켜선다.

돌파(bb['breakthrough'], R17) 중에는 물러나기·자리 옮기기·제자리 서기(combat_hold_ready, hit_turn_holding) 가지의 조건이 거짓이다.
카드에 mission 절이 없으면 빈 사전을 돌려준다. 그 절의 하위 절이 없으면 그 가지를 넣지 않는다.
"""
from __future__ import annotations

from typing import Optional

from agent.runtime.mission_breakaway import breakaway_ms
from agent.runtime.mission_damage import TURN_MS, window_ms
from agent.runtime.mission_relocate import relocate_ms
from agent.runtime.mission_retreat import retreat_ms
from agent.runtime.trees import ROUTE_DETOUR_MS, act, cond, cooldown, fallback, guard, seq, subtree, timeout

PROMPT_MS = 5000
MARKER_MS = 20_000
UNSTICK_MS = 25_000
"""빠져나오기 걸음(약 12.5초)의 상한."""
UPPER_MS = 600_000
"""위층 벗어나기 가지의 Repeat를 감싸는 안전 상한. 카드 escape_ms(생산자가 끄는 시간)보다 훨씬 길다: 먼저 터지면 그 틱에 마커 가지가 끼어든다."""
DENIED_BACKOFF_MS = 3000
COMBAT_ENGAGE_MS = 1500


def _never() -> dict:
    """늘 거짓인 조건. 가지가 하나도 없을 때 task_mission이 FAILURE로 route에 넘기게 한다."""
    return cond('bb_true', path='mission_never')


def _weapon_branches(spec: dict) -> list[dict]:
    """카드 mission.weapon의 하위 절마다 한 가지(U6). 둘 다 즉시형이고 늘 FAILURE라 뒤 가지를 끊지 않는다."""
    weapon = spec.get('weapon')
    out = []
    if isinstance(weapon, dict):
        if isinstance(weapon.get('switch'), dict):
            out.append(guard('mission_weapon_switch', cond('weapon_switch_ready'), act('switch_weapon')))
        if isinstance(weapon.get('reload'), dict):
            out.append(guard('mission_reload', cond('reload_ready'), act('tap_reload')))
    return out


def mission_library(card, subgoal: Optional[bool] = None) -> dict[str, dict]:
    spec = card.mission() if hasattr(card, 'mission') else None
    if not spec:
        return {}
    branches = []
    weapon = _weapon_branches(spec)
    combat = spec.get('combat')
    if isinstance(combat, dict) and isinstance(combat.get('fire_hold'), dict):   # 발사 누름 감시(U10) + ADS 해제 가드 동시 실행
        branches.append(guard('mission_fire_hold', cond('fire_hold_enabled'), act('fire_hold_guard')))
    elif subgoal is True and isinstance(combat, dict) and isinstance(combat.get('ads'), dict) and combat['ads'].get('enabled') is not False:
        branches.append(guard('mission_ads_guard', cond('ads_enabled'), act('ads_guard')))
    if 'stealth' in spec:                                     # tap_crouch는 늘 FAILURE라 뒤 가지(경로 따라가기)를 끊지 않는다
        branches.append(guard('mission_crouch', cond('crouch_due'), act('tap_crouch')))
    if 'combat' not in spec:                                  # 재장전은 전투 신호가 필요 없다: 전투 가지가 없어도 웅크리기 뒤에서 돈다
        branches += weapon
    if 'combat' in spec:
        branches.append(guard('mission_pitch', cond('pitch_restore_pending'), act('restore_pitch')))
        engage_ms = spec['combat'].get('engage_ms', COMBAT_ENGAGE_MS)
        posture = ([guard('mission_combat_posture', cond('combat_posture_enabled'), act('combat_posture'))]
                   if 'crouch' in spec else [])                # combat_posture는 늘 FAILURE라 뒤 가지를 끊지 않는다(U8a)
        skill = ([guard('mission_skill', cond('combat_skill_enabled'), act('combat_skill'))]
                 if 'skill' in spec else [])                   # combat_skill도 늘 FAILURE다(A3)
        if 'retreat' not in spec:
            branches += weapon + posture + skill
        if 'retreat' in spec:
            branches.append(guard('mission_draw', cond('weapon_draw_pending'), act('draw_weapon')))
            branches += weapon + posture + skill              # 무기 꺼내기 뒤, 회복·교전 앞(U6, U8a, A3)
            if 'heal' in spec['retreat']:                     # tap_heal은 늘 FAILURE라 뒤 가지를 끊지 않는다
                branches.append(guard('mission_heal', cond('heal_ready'), act('tap_heal')))
            if 'breakaway' in spec['retreat']:                # 교전보다 앞: 달리는 동안 해골이 보여도 서지 않는다
                branches.append(guard('mission_breakaway', cond('breakaway_ready'),
                                      timeout(breakaway_ms(spec['retreat']), act('combat_breakaway'))))
        branches.append(guard('mission_combat', cond('enemy_engageable'),
                              timeout(engage_ms + 500, act('engage_enemy'))))
        marker = card.enemy_marker() if hasattr(card, 'enemy_marker') else None
        if isinstance(marker, dict) and marker.get('lone_chevron') is not None:   # 해골 없는 고립 갈매기표(최근 피격 등 더 좁은 문)
            branches.append(guard('mission_chevron', cond('chevron_engageable'),
                                  timeout(engage_ms + 500, act('engage_chevron'))))
        if spec['combat'].get('reticle_red') is not None:        # 해골·갈매기표 없이 조준선 빨강만으로 쏜다(U5c, 청록이면 조건이 거짓)
            branches.append(guard('mission_reticle_red', cond('reticle_red_ready'), act('fire_reticle_red')))
        if subgoal is True and isinstance(spec.get('prompt'), dict) and spec['prompt'].get('semantic') is True:
            # v5.19: Non-blocking explicit mission_interact [F] tap (never loot/vehicle/cue) during lingering combat
            branches.append(guard('mission_combat_prompt', cond('combat_prompt_usable'), act('tap_combat_prompt')))
        if subgoal is True and isinstance(spec['combat'].get('visual_aim'), dict) and spec['combat']['visual_aim'].get('enabled') is not False:
            # v5.4 Tier-3 보조 시각 추적(aim-only, 발사 금지): QA_SUBGOAL 모드에서 HUD 마커 소실 직후 조준 연속성 유지
            branches.append(guard('mission_visual_aim', cond('visual_aim_ready'), act('track_visual_aim')))
        if spec['combat'].get('hit_turn') is not None:           # 맞은 쪽으로 돌고(U4b) 돈 뒤 잠깐 선다: 교전·빨강 발사 뒤, 나머지 전투 가지 앞
            branches.append(guard('mission_hit_turn', cond('hit_turn_ready'), act('turn_to_hit')))
            branches.append(guard('mission_hit_hold', cond('hit_turn_holding'), act('noop')))
        if subgoal is True and isinstance(spec['combat'].get('reflex'), dict) and spec['combat']['reflex'].get('radar_turn') is True:
            # v5.10/v5.15 근접 미니맵 위협 아이콘 선제 회전(aim-only, 발사 금지): combat_on 가드로 hold_max_ms 만료 뒤 route 탈출 보호
            r_ready = cond('radar_turn_ready')
            if 'retreat' in spec:
                r_ready = seq('radar_turn_guard', cond('combat_on'), r_ready)
            branches.append(guard('mission_radar_turn', r_ready, act('turn_to_radar')))
        if isinstance(marker, dict) and marker.get('cover') is not None:   # 엄폐물 뒤 적 쪽으로 돌기만 한다(쏘지 않는다)
            ready = cond('cover_turn_ready')
            if 'retreat' in spec:                                  # 전투 유지 상한 뒤에는 경로 가지와 시점을 다투지 않는다
                ready = seq('cover_turn_guard', cond('combat_on'), ready)
            branches.append(guard('mission_cover', ready, act('turn_to_cover')))
        if 'retreat' in spec:
            branches.append(guard('mission_retreat', cond('retreat_ready'),
                                  timeout(retreat_ms(spec['retreat']), act('combat_retreat'))))
            if 'relocate' in spec['retreat']:                  # 서기 앞: 진척 없이 서 있지 않고 옆걸음·전진으로 자리를 옮긴다(U5)
                branches.append(guard('mission_relocate', cond('relocate_ready'),
                                      timeout(relocate_ms(spec['retreat']['relocate']), act('combat_relocate'))))
            branches.append(guard('mission_combat_hold', cond('combat_hold_ready'), act('noop')))   # 돌파 중(R17)이면 서지 않는다
    if 'damage' in spec:
        # 뒤로 → 돌아서기 → TURN_MS 서기 → 걷기. 합이 DamageReflex 창과 같아 창이 끝나기 전에 순서가 다시 돌지 않는다
        dmg = spec['damage']
        branches.append(guard('mission_damage', cond('bb_true', path='damage_reflex.active'), timeout(window_ms(dmg) + 500, seq(
            'damage_reflex', act('hold_control', name='back', ms=dmg['back_ms']), act('turn_away', min_deg=150, max_deg=180),
            act('wait', ms=TURN_MS), act('hold_control', name='forward', ms=dmg['forward_ms'])))))
    if 'prompt' in spec:
        branches.append(guard('mission_prompt', cond('prompt_usable'), timeout(PROMPT_MS, act('press_prompt'))))
        if spec['prompt'].get('cue_m') is not None:
            branches.append(guard('mission_prompt_cue', cond('prompt_cue_near'),
                                  timeout(PROMPT_MS, act('press_prompt_cue'))))
    if 'talk_hold' in spec:
        branches.append(guard('mission_talk_hold', cond('bb_true', path='talk_hold.active'), act('noop')))
    from agent.runtime.subgoal_leaves import subgoal_enabled
    use_subgoal = subgoal_enabled() if subgoal is None else bool(subgoal)
    if use_subgoal:
        branches.append(guard('mission_subgoal', cond('subgoal_active'), subtree('subgoal_commit')))
    if 'upper_escape' in spec and spec['upper_escape'].get('unstick'):
        # 구간마다 좁은 틈에서 빠져나오는 걸음을 한 번 끝까지 간다(mission_upper). 끝나야 done을 적어 이 가지가 닫힌다
        # 잎이 실패하거나 Timeout이 터져도 done을 적는다(같은 구간에서 처음부터 되풀이하지 않는다)
        branches.append(guard('mission_upper_unstick', cond('upper_unstick_pending'), fallback(
            'upper_unstick_once', timeout(UNSTICK_MS, seq(
                'upper_unstick_steps', act('hold_control', name='back', ms=2500), act('hold_control', name='left', ms=1500),
                act('hold_control', name='back', ms=1500), act('hold_control', name='right', ms=2500), act('control', name='jump'),
                act('hold_control', name='forward', ms=800), act('turn_away', min_deg=80, max_deg=110),
                act('hold_control', name='back', ms=1500), act('control', name='jump'),
                act('hold_control', name='forward', ms=2000), act('upper_unstick_done'))),
            act('upper_unstick_done'))))
    if 'upper_escape' in spec:
        # 위층 아이콘 아래 맴돌이를 벗어나는 동안(mission_upper): 경로가 안 보이면 새 방향으로 돌고 탐색한다. QA_FLOOR_EXPLORE=1이면 경로 조건 없음. 마커 걷기보다 앞이다
        from agent.runtime.mission_upper import floor_explore_enabled   # QA_FLOOR_EXPLORE=1이면 벗어나기는 경로가 보여도 걷는다(경로선은 위층 목표의 수직 투영점까지의 갈고리일 수 있다)
        gate = [] if floor_explore_enabled() else [cond('route_hidden')]
        branches.append(guard('mission_upper', seq('upper_escaping', cond('upper_escape_active'), *gate), timeout(
            UPPER_MS, {'type': 'ReactiveSequence', 'name': 'upper_walk',
                       'children': [act('upper_turn'), {'type': 'Repeat', 'child': subtree('explore_roam')}]})))
    if 'marker' in spec:
        guards = [cond('route_hidden'), cond('bb_true', path='obs.signals.marker_seen')]
        if 'near_m' in spec['marker']:
            guards.append(cond('marker_near'))
        no_route_marker = seq('no_route_marker', *guards)
        # 앞이 막히면(bb.blocked) follow_route처럼 ROUTE_DETOUR_MS 동안 explore_roam으로 돌아가고 다시 마커를 본다.
        # 마커는 직선 방향이라 벽을 모른다. 막힌 채 마커만 보면 같은 벽으로 되돌아간다
        steer = {'type': 'ReactiveFallback', 'name': 'steer_marker', 'children': [
            seq('marker_detour', cond('bb_true', path='blocked'),
                timeout(ROUTE_DETOUR_MS, {'type': 'Repeat', 'child': subtree('explore_roam')})),
            act('steer_to_marker'),
        ]}
        branches.append(guard('mission_marker', no_route_marker, timeout(MARKER_MS, steer)))
    from agent.runtime.threat_leaves import threat_branches   # 늦게 가져온다(mission_combat 가져오기 사슬)
    branches = threat_branches(card, branches)                # 카드 mission.threat이 꺼져 있으면(기본) 같은 목록 그대로
    library = {
        'task_mission': {'type': 'ReactiveFallback', 'name': 'task_mission', 'children': branches or [_never()]},
    }
    if 'choice' in spec:
        children = []
        if 'prompt' in spec:
            children.append(guard('dialog_denied', cond('dialog_text_denied'), timeout(DENIED_BACKOFF_MS, seq(
                'dialog_step_away', act('hold_control', name='back', ms=800), act('turn_away', min_deg=60, max_deg=120)))))
        children += [
            guard('choice_repeated', cond('choice_repeated'), act('noop')),
            cooldown(spec['choice']['cooldown_ms'], act('press_choice')),
            act('noop'),
        ]
        library['mission_dialog'] = {'type': 'ReactiveFallback', 'name': 'mission_dialog', 'children': children}
    return library

