"""구성요소 사이의 공용 계약.

모든 패키지가 이 파일만 공유한다. 표준 라이브러리만 쓴다.
구조와 불변식은 plans/2026-11-21_QA머신_계획/10_아키텍처.md 를 따른다.
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Mapping, Optional, Protocol, runtime_checkable

# ---------------------------------------------------------------- 시계와 사건

Clock = Callable[[], int]
"""호출하면 단조 증가하는 나노초 정수를 준다. 기본은 time.perf_counter_ns."""

default_clock: Clock = time.perf_counter_ns

Emit = Callable[[str, str, Mapping[str, Any]], None]
"""emit(src, kind, data): 타임라인에 사건을 낸다. 막히지 않고 예외를 던지지 않는다."""


def null_emit(src: str, kind: str, data: Mapping[str, Any]) -> None:
    """사건을 버린다. 타임라인이 없는 시험에서 쓴다."""


EVENT_FIELDS = ('t_ns', 'src', 'kind', 'session', 'data')
"""타임라인 사건 한 줄: {t_ns:int, src:str, kind:str, session:str, data:dict}."""

EVENT_KINDS = frozenset({
    # 세션
    'session_start', 'session_end', 'clock_pair',
    # 캡처
    'frame', 'capture_stale', 'capture_error',
    # 입력
    'intent', 'input_sent', 'input_released', 'input_rejected', 'input_ack',
    'stop_latched', 'heartbeat_lost', 'operator_input', 'intervention_mark',
    # 지각과 월드모델
    'observation', 'belief_change', 'transition', 'expectation_violation',
    # BT
    'tick_stats', 'subtree_enter', 'subtree_exit', 'plan_adopted', 'plan_rejected',
    'recovery_start', 'recovery_end', 'objective_start', 'objective_done',
    'objective_blocked', 'progress',
    # SLM
    'slm_request', 'slm_response', 'slm_timeout', 'slm_rejected', 'target_located', 'target_doubt',
    # 비정상 플레이
    'probe_start', 'probe_action', 'probe_end',
    # 교란 주입과 QA
    'disruption_injected', 'incident_candidate', 'bundle_written',
    # 성능
    'perf_frame', 'perf_sys', 'perf_missing',
    # 느린 지각(글자 읽기)
    'text_read', 'objective_dist',
    # 지도
    'pose_est', 'map_node', 'explore_target', 'loop_closed',
    # 표지 기억
    'landmark_seen', 'landmark_refuted', 'goto_start', 'goto_end',
    # 시각 탐색(깊이 지각, 둘러보기, 문)
    'view', 'scan', 'explore_stop', 'door_seen',
    # 미니맵 경로 구동기(route_slm)
    'route', 'route_stuck', 'route_action', 'action_blocked',
    # 미니맵 경로 잎(follow_minimap_route)
    'route_detour', 'route_detour_end', 'route_bias', 'route_reanchor', 'route_end', 'route_end_switch',
    'route_heading', 'route_heading_end', 'route_stall', 'route_stall_veto', 'route_detour_marker',
    'route_threat_hold', 'route_threat_hold_end', 'route_watch_start', 'route_watch_end', 'route_watch_sidestep',
    'route_scan_start', 'route_scan_try', 'route_scan_walk', 'route_scan_end',
    # 미션 행동(안내 누르기, 전투 감시, 전투 대응)
    'prompt_pressed', 'prompt_blocked', 'combat_start', 'combat_end', 'engage_start', 'engage_end',
    'talk_hold_start', 'talk_hold_end', 'damage_reflex_start', 'damage_reflex_end', 'weapon_draw', 'retreat_start', 'retreat_end', 'combat_hold_timeout', 'heal_tap',
    'combat_death', 'breakaway_on', 'breakaway_off', 'breakaway_start', 'breakaway_end',
    'stealth_on', 'stealth_off', 'crouch_tap', 'crouch_skip', 'cover_turn', 'fire_chevron', 'relocate_start', 'relocate_end',
    'fire_reticle_red', 'hit_turn', 'weapon_switch', 'reload', 'crouch_on', 'crouch_off', 'fire_hold', 'safety_gate',
    'gadget_throw', 'dodge', 'special_q',
    # 거리 변화로 낸 route 편향(DistBias), 경로 끝 고리에서 낸 heading 편향(LoopHeading)
    'route_bias_set', 'loop_heading_set', 'loop_heading_result', 'loop_heading_retry', 'loop_heading_seek', 'loop_heading_unseen',
    'loop_heading_exhausted', 'loop_heading_rearm', 'loop_heading_stall',
    # 위층 목표 맴돌이 벗어나기(UpperEscape)
    'upper_escape_start', 'upper_escape_seg', 'upper_escape_end', 'upper_unstick', 'route_loop_start', 'floor_explore_start', 'floor_explore_switch',
    # 사망 뒤 전략 전환(agent.runtime.mission_strategy)
    'strategy_choice', 'strategy_reset',
    # 위협 대응 제어기(agent.runtime.threat_leaves, 코어 agent.control.threat)
    'ctrl_start', 'ctrl_end', 'ctrl_fire', 'ctrl_track', 'ctrl_seek',
    # 길 찾기 선택기(agent.runtime.navigator)
    'nav_start', 'nav_end',
    # 길 찾기 자가 학습: 수직 이동 시도(QA_VERTICAL=1)와 실행 사이 탐색 기억
    'vault_try', 'vertical_result', 'explore_memory_save', 'explore_memory_load',
    # 세이브 불러오기 사전 단계(agent.runtime.load_save)
    'load_save_step', 'load_save_end',
    # 컷신 건너뛰기 효과 없음: 분류 의심(gameplay 행동 트리에 제어를 넘긴다)
    'cutscene_skip_ineffective',
    # 타임라인 자체
    'drop',
})

EVENT_DATA = {
    # kind: data에 들어가는 키. 내는 쪽과 읽는 쪽(지표, 탐지기)이 이 표를 함께 따른다.
    'session_start': 'game, input, started_utc',           # input: os | virtual
    'session_end': 'reason',
    'clock_pair': 'perf_ns, qpc, qpc_freq, utc',
    'frame': 'frame_id, backend, grab_ms',                 # 10 Hz로 표본만 낸다
    'capture_stale': 'age_ms',
    'capture_error': 'error',
    'intent': 'kind, key, ms, dx, dy, x, y, tag',
    'input_sent': 'key, down, dx, dy, tag, proc_ns',       # 실제 SendInput 한 번. key가 None이면 마우스 이동. proc_ns: 입력 프로세스 시계(perf_counter_ns)
    'input_released': 'keys, reason, proc_ns',              # proc_ns·hook_ns는 입력 코어가 낸 사건에만 있다. 부모가 대신 낸 사건(연결 끊김 등)에는 없으니 .get으로 읽는다
    'input_rejected': 'reason, kind, key',
    'input_ack': 'seq, frame, latency_ms',                 # 가상 입력: 게임이 그 입력을 적용했다
    'stop_latched': 'source, hook_ns, proc_ns',            # f8 | file | api. hook_ns: 훅이 F8 키다운을 본 시각(훅이 아니면 None)
    'heartbeat_lost': 'gap_ms',
    'operator_input': 'device',                            # keyboard | mouse (사람의 물리 입력)
    'intervention_mark': '',
    'observation': 'frame_id, state, confidence, signals',
    'belief_change': 'from, to, state_class, version, confidence',
    'transition': 'from, to, action, ms, expected',
    'expectation_violation': 'state, action, expected, observed, waited_ms',
    'tick_stats': 'dt_ms, tick_ms, frame_age_ms',          # 틱마다
    'subtree_enter': 'name',
    'subtree_exit': 'name, status',
    'plan_adopted': 'version, belief_version, subtrees',
    'plan_rejected': 'reason',
    'recovery_start': 'class, cause, by_place',                      # class는 STATE_CLASSES 또는 'stuck'
    'recovery_end': 'class, ok, ms',
    'objective_start': 'id, type, text',
    'objective_done': 'id, ok, ms',
    'objective_blocked': 'id, reason, drought_ms',
    'progress': 'signal, value',                           # 진행 사건
    'route': 'visible, angle, dist_px',                     # 미니맵 경로 관측(1초에 한 번)
    'route_stuck': 'count, still_ms, angle',
    'route_action': 'action, ms',                          # route_slm이 실행한 SLM 행동
    'action_blocked': 'action, ms, repeats',
    'route_detour': 'kind, bout, step, side, turn_deg, flip, side_src, why',  # 경로 잎의 막힘 돌아가기 걸음(src bt). kind jump|turn. side·turn_deg·flip·side_src는 turn일 때만(side_src depth|track: 도는 쪽을 깊이로 골랐는가). why는 묶음 안에서 더 한 점프에만(retry: 직전 점프가 끊겼다, flip: 쪽을 바꿀 차례라 돌기 전에 점프)
    'route_detour_end': 'reason, ms',                      # reason: walked|blocked|aborted|halted|still_blocked(돈 뒤 깊이가 아직 앞이 막혔다고 해 다음 걸음으로 간다)
    'route_detour_marker': 'marker, route',               # 돌아가는 걸음을 마커 쪽으로 더 걷기 시작했다(마커 정면, 경로가 마커와 크게 갈린다)
    'route_bias': 'id, src, applied, reason, deg, pick',   # bb route_bias를 다뤘다. reason: ok|no_frame|far|lost|expired
    'route_reanchor': 'rot_deg, expected, pick, ok, age_ms',   # 재개 때 보낸 look 누적값으로 따르던 갈래를 다시 잡았다(pick None이면 못 잡음)
    'route_end': 'track, angle, branches, hold_ms, blocked_by_bias',   # 앞 갈래가 사라지고 뒤 판독만 남아 전환을 보류하기 시작했다
    'route_end_switch': 'angle, held_ms',                  # 보류 뒤 뒤쪽으로 전환했다
    'route_heading': 'id, src, deg, applied, reason',      # bb route_bias(mode heading)를 다뤘다. reason: ok|no_frame|expired|no_counter
    'route_heading_end': 'id, reason, ms',                 # heading이 끝났다. reason: until|new_bias|halted|released|lost
    'route_stall': 'ms, diff, src',                        # 전진 중 막혔다(src bt). src thumb: 미니맵 축소 그림이 ms 동안 안 변했다(diff: 칸당 평균 자릿수 차). src depth: 깊이 front_blocked가 ms 동안 이어졌다(diff None). 돌아가기를 시작한다(지켜보는 중 R7c에서는 1~2번째 thumb 막힘이 돌아가기 대신 옆걸음 route_watch_sidestep을 한다)
    'route_threat_hold': 'bearing, dist',                  # 경로 잎이 위협 아이콘(경계 전 NPC의 흐린 베이지 미니맵 아이콘. 빨간 경보 원은 뺀다) 앞에서 전진을 떼고 멈췄다(src bt). 방위(도, 오른쪽 +)·거리(미니맵 ROI px)
    'route_threat_hold_end': 'reason, ms',                 # 멈춤이 끝났다(src bt). reason: timeout(hold_ms 경과, 다시 걷는다. 카드에 threat.watch가 있으면 route_watch_start로 들어간다)|halted(잎이 멈췄다: halt·경로 잃음·gameplay 아님·입력 거절)|combat(잎이 스스로 combat True를 봤다)
    'route_watch_start': 'bearing, dist, alert',           # 멈춤이 timeout으로 끝나 지켜보기(R7b, 카드 threat.watch)를 시작했다(src bt). 대상(베이지 아이콘과 빨간 경보 중 가까운 것)의 방위(도)·거리(ROI px)·경보인가(bool). 대상이 없으면 bearing·dist None
    'route_watch_end': 'reason, ms, turns, stalls',        # 지켜보기가 끝났다(src bt). reason: combat|gone(대상이 1500 ms 넘게 안 보임)|far(거리 > exit_px)|max(max_ms 초과)|stall(썸네일 막힘이 3번째)|halted(halt·경로 잃음·gameplay 아님·입력 거절). ms는 지켜본 시간, turns는 마우스를 돌린 횟수, stalls는 지켜보는 동안 센 썸네일 막힘 횟수
    'route_watch_sidestep': 'n, side, src',                # 지켜보다 막혀(3번째 전) 끝내지 않고 옆걸음(R7c)을 시작했다(src bt). n은 이번 지켜보기의 막힘 횟수, side는 +1 오른쪽·-1 왼쪽, src는 depth(깊이 side_open)|flip(눌려 있던 옆키·직전 옆걸음의 반대)|default(오른쪽)
    'route_scan_start': 'dist, marker, side',              # 벽 훑기(R9, 카드 minimap_route.scan) 세션을 열었다(src bt). 확정 거리 m·마커 방위(도)·먼저 볼 쪽(+1 오른쪽, -1 왼쪽)
    'route_scan_try': 'off, yaw, result',                  # 후보 방향을 돌아 앞을 봤다(src bt). off는 마커 월드 yaw 기준 각(도), yaw는 목표 월드 yaw(도). result: blocked|open|nodepth
    'route_scan_walk': 'off, ms, reason',                  # 후보 방향 걸음이 끝났다(src bt). reason: walked|blocked
    'route_scan_end': 'reason, ms, steps, tries',          # 세션이 끝났다(src bt). reason: max|far|exhausted|off. steps는 걸은 걸음 수, tries는 앞이 막혔다고 본 후보 수
    'route_stall_veto': 'ms, diff, front',                 # 썸네일 막힘이 났지만 깊이 front(가운데 grid 최댓값)가 트였다고 해 돌아가기를 하지 않았다(src bt)
    'prompt_pressed': 'text, tries',                       # press_prompt가 안내를 눌렀다(src bt). tries는 같은 글자를 누른 횟수. press_prompt_cue는 text '(cue)'
    'prompt_blocked': 'text, tries, block_ms',             # 눌러도 안내가 남아(src bt) 또는 누름 뒤 대화가 확인되지 않아(src mission, TalkHold no_talk) block_ms 동안 그 글자를 누르지 않는다
    'combat_start': 'frac',                                # MissionMonitor(src mission). frac는 첫 check의 비율
    'combat_end': 'ms',                                    # 전투가 이어진 시간
    'engage_start': 'yaw, pitch, count',                   # engage_enemy가 교전을 시작했다(src bt). yaw·pitch는 도, count는 보인 적 수
    'engage_end': 'ms, shots, reason, by',                 # reason: budget|lost|combat_off|refused|halted|cyan (src bt). by는 halted일 때만: 닫힌 가드 절 이름 또는 preempted(mission_combat)
    'route_bias_set': 'id, src, deg, reason, m, ref_m',    # DistBias(src mission)가 bb.route_bias를 냈다. reason: closer(deg 0, 계속)|farther(deg 180, 돌아서기). m은 확정 거리, ref_m은 직전 기준
    'strategy_choice': 'objective, candidates, chosen, by, why, ms',  # src strategy. by model|fallback, why ok|rejected|deadline|not_ready|no_model, ms는 답이 있으면 모델 시간, 없으면 물은 뒤 지난 시간
    'strategy_reset': 'objective, from',                   # 새 목표의 사망으로 원래 카드로 되돌렸다. from은 버린 전략 이름
    'ctrl_start': 'policy',                                # 위협 대응 제어기(src bt)가 전투를 맡았다. policy는 카드 mission.threat의 정책 이름
    'ctrl_end': 'ms, reason, shots, tracks, drops',        # 제어기가 전투를 놓았다. reason은 닫힌 가드 절 이름 또는 preempted, shots는 낸 발사 의도 수
    'ctrl_fire': 'mode, why, streak, yaw, pitch',          # 제어기의 발사 의도. mode hold|tap, why는 발사 근거, streak은 조준선 빨강 연속 관측 수. yaw·pitch는 조준 오차, 없으면 null
    'ctrl_track': 'id, kind, src, hostile, world_yaw',     # 지금 표적의 변화. kind new|switch|drop|reacquire, src는 표적을 낸 신호, hostile은 게임 적대 신호를 받았는지, world_yaw는 감지 않은 누적 방위
    'ctrl_seek': 'to, deg',                                # 화면 밖 찾기 회전을 시작했다. to memory|hit|occluded, deg는 돌 각도
    'nav_start': 'seq, choice, key, why, score, n, mean, since_fail_ms',  # Navigator가 길 찾기 선택지 약속을 시작했다. choice는 follow_route|go_to_marker|find_way_up|explore_unvisited|turn_back|wait, key는 상황 키, why untried(안 해 본 것을 사전값 평균 순으로)|score(평균 + 탐색 보너스)|forced(모두 금지 중이라 금지 무시), score는 untried면 None, n·mean은 고를 때 유효 시도 수·평균(n이 0이면 mean None), since_fail_ms는 이 키에서 이 선택지가 마지막으로 실패한 뒤 시간(없으면 None)
    'nav_end': 'seq, choice, key, reason, ms, own_ms, preempt_ms, reward, goal_delta, floor_delta, stuck, recorded',  # 약속이 끝났다. reason은 timeout|done|stuck|inapplicable|leaf_failed|objective_done(기록 사유), combat|not_gameplay|halt(외부 사유), preempted:*(선점). ms는 전체 시간, own_ms는 선점 구간을 뺀 이 선택지 시간, preempt_ms는 선점 시간, reward·goal_delta·floor_delta·stuck은 결과 값(모르면 None), recorded는 저장소에 실제로 남겼는가
    'vault_try': 'why, jumps, moved',                      # 막혀서 앞으로 점프를 시도했다(QA_VERTICAL=1일 때만). why는 시도 이유, jumps는 점프 수, moved는 시도 뒤 움직임
    'vertical_result': 'action, moved, floor',             # 수직 이동 시도의 결과. action은 시도한 동작, moved는 움직였는지, floor는 층 판단
    'explore_memory_save': 'cells, frontiers, path',       # 실행 사이 탐색 기억을 저장했다. cells·frontiers는 칸·경계 수, path는 파일 경로
    'explore_memory_load': 'cells, frontiers, path',       # 이전 실행의 탐색 기억을 불러왔다(키는 save와 같다)
    'load_save_step': 'phase, action, detail',             # 세이브 불러오기 사전 단계의 한 걸음. action begin이 입력 감시기의 허용 창을 연다
    'load_save_end': 'result, reason, phase, matched, counts, elapsed_ms',  # 사전 단계가 끝났다. result loaded|verified|failed|stopped. 입력 감시기의 허용 창을 닫는다
    'upper_escape_start': 'n, stalled_ms, m, close',  # UpperEscape(src mission)가 벗어나기를 켰다. m은 정체 동안의 최저 확정 거리(못 읽었으면 null), close는 고리 아이콘 근거가 있었는지
    'upper_escape_seg': 'n, seg, offset',  # 벗어나기의 새 방향 구간. offset은 그때 시점 기준 각도(오른쪽 +)
    'upper_escape_end': 'n, reason',  # 벗어나기 끝(reason timeout|reset: 죽음·로딩|floor_changed: ^가 사라짐|objective_changed: 목표 id 바뀜)
    'route_loop_start': 'ends, window_ms, m',  # 등 뒤 경로 고리(경로 끝이 짧은 시간에 되풀이)로 벗어나기를 켰다(QA_FLOOR_EXPLORE=1일 때만). m은 신선한 확정 거리(없으면 null)
    'floor_explore_start': 'why, m',  # objective_floor 'up'이 오래 이어져(why floor_up) 층 탐색 벗어나기를 켰다(QA_FLOOR_EXPLORE=1일 때만). m은 확정 거리(없으면 null)
    'floor_explore_switch': 'reason, from, to',  # 상한(240초)이지만 ^가 떠 있어 route로 돌아가지 않고 탐색 손을 바꿨다(reason cap_up, from·to는 +1 오른쪽·-1 왼쪽)
    'upper_unstick': 'seg',  # 벗어나기 구간의 빠져나오기 걸음을 끝냈다
    'loop_heading_set': 'id, deg, offset, marker_bearing, m, start_m',  # LoopHeading(src mission)이 heading 편향을 보냈다(ack 전). deg는 마커 방위+offset, m은 확정 거리, start_m은 고리의 첫 끝 거리
    'loop_heading_result': 'id, ok, reason, m',            # ok True면 reason closer(에피소드 최저보다 step_m 작아짐). False면 end|farther|timeout|unacked(max_resend번 보내도 route 잎이 받아들이지 않음)|interrupted(max_interrupts번 넘게 중단)
    'loop_heading_retry': 'id, offset, cause, walk_ms, n',  # 시도가 중단돼(cause halted|lost|new_bias, 또는 걸은 시간이 짧은 end|timeout) 같은 오프셋을 다시 낸다. n은 그 오프셋의 중단 수
    'loop_heading_seek': 'id, deg, edge, marker_bearing, turned_deg',  # 마커가 가장자리(edge left|right|behind)라 그쪽으로 짧게 도는 찾기 heading을 냈다. turned_deg는 이번 찾기 단계에서 받아들여진 각도의 합(이번 것 전)
    'loop_heading_unseen': 'edge, turned_deg, sends, start_m',  # 한 바퀴 돌아도(또는 찾기를 seek_max_sends번 보내도) 마커가 화면 안에 안 들어와 이 고리 에피소드를 포기했다
    'loop_heading_exhausted': 'tried, loops, start_m',     # 쓸 오프셋이 다 떨어졌다(loop_heading_rearm까지 더 내지 않는다)
    'loop_heading_rearm': 'cause, after_ms, ends, tried, exhausted',  # 소진 뒤 exhausted_reset_ms가 지났거나(cause time) route_end가 exhausted_reset_ends번 늘어(ends) 실패 기억을 비우고 새 에피소드로 끝을 센다. exhausted는 누적 소진 수
    'talk_hold_start': 'cause, objective',                 # TalkHold(src mission)가 대화 유지를 시작했다. cause press(안내·선택 F)|dialog(선택지 화면), objective는 그때 bb.objective.id
    'talk_hold_end': 'reason, ms',                         # 대화 유지를 풀었다. reason objective(목표 바뀜)|combat|idle(대화 표시 없이 idle_ms)|max(max_ms 상한)|no_talk(누름 뒤 confirm_ms 안에 대화 확인 없음, 그 안내를 막는다)
    'damage_reflex_start': 'cause',                        # DamageReflex(src mission)가 피해 반사를 시작했다. cause burn(화상 아이콘)|hp_bar(체력 막대가 새로 떴다)
    'damage_reflex_end': 'reason, ms',                     # 피해 반사를 풀었다. reason done(창 끝)|combat(전투 신호)|left(gameplay가 아님)
    'weapon_draw': 'ms',                                   # draw_weapon(src bt)이 이 전투에서 무기 꺼내기 탭을 보냈다. ms는 전투 시작부터
    'retreat_start': 'n, deg, src',                        # combat_retreat(src bt)이 물러나기를 시작했다. n은 이 전투에서 몇 번째인지, deg는 처음 돈 각(시계 방향 +), src depth(깊이 방향)|fixed(고정 180도)
    'combat_death': 'n, objective',                        # DeathStreak(src mission): 전투 중이나 끝난 지 death_ms 안에 죽었다. n은 같은 목표에서 잇따른 진 전투 수
    'breakaway_on': 'deaths, objective',                   # 진 전투가 deaths번 이어져 bb.breakaway.active를 켰다(카드 절에 deaths가 있을 때만. 돌파 조건은 active가 아니라 bb.breakaway.deaths를 읽는다)
    'breakaway_off': 'reason, deaths',                     # 빠져나가기를 풀었다. reason objective(목표 문구 바뀜)|quiet(전투 없이 reset_ms)
    'breakaway_start': 'n, why, bearing, dist_m',          # combat_breakaway(src bt)가 미니맵 경로 쪽 돌파를 시작했다. n은 몇 번째 돌파, why close|hp|death|chevron(close는 close_max·close_gap_ms, 나머지는 max_per_combat·gap_ms를 쓴 돌파), bearing은 그때 경로 각, dist_m은 목표 확정 거리
    'breakaway_end': 'reason, ms, strafes, jumps',         # 돌파가 끝났다. reason done|combat_off|dead|objective|route_lost|stalled(막힘 대응 stall_max번 뒤 또 막힘)|refused|halted, strafes는 막혀서 한 옆걸음 수, jumps는 막혀서 한 점프 수
    'stealth_on': 'deaths, objective',                     # StealthMode(src mission): 같은 목표에서 진 전투가 deaths번 이어져 다음 목숨부터 bb.stealth를 켰다(deaths 0이면 첫 틱)
    'stealth_off': 'reason, lives',                        # 은신을 풀었다. reason objective(목표 바뀜, objective_done과 함께, deaths 0이면 없음). lives는 은신 중 목숨 수
    'crouch_tap': 'life, ms, objective, reason, stance',   # tap_crouch(src bt)가 mission.stealth.key를 탭했다. reason first(목숨의 첫 탭)|restore(서기가 이어져 복구)|stand(은신이 꺼진 채 웅크림으로 시작해 서기, 이어진 gameplay에 한 번), stance는 그때 확정 자세. life는 은신 중 몇 번째 목숨, ms는 그 목숨 gameplay 시작부터
    'fire_chevron': 'x, y, w, h, ring, yaw, pitch, reticle',       # engage_chevron(src bt)이 고립 갈매기표를 보고 쐈다. x·y 0..1, w·h px, ring 고리 빨강 비율, reticle 발사 틱의 조준선 색(없으면 'none')
    'fire_reticle_red': 'streak',                          # fire_reticle_red(src bt)가 조준선 빨강 연속 streak관측으로 쐈다(해골·갈매기표 없이도, 청록이면 쏘지 않는다). streak은 그때 빨강 연속 관측 수
    'fire_hold': 'ms, reason',                             # 발사 키 누르고 있기(mission.combat.fire_hold)를 놓았다(src bt). ms는 실제 누른 시간, reason combat_off|not_gameplay|dead|ammo_empty|in_vehicle|holstered|cyan|unknown|lost|max|engage_end|breakaway(경로 쪽 돌파 시작)
    'safety_gate': 'prompt, fire, cue, in_vehicle, weapon_drawn',   # MissionMonitor(src mission): 입력 안전 문(mission.safety_gate)의 막는 이유가 바뀌었다. prompt는 F를 막는 이유 in_vehicle|combat|after_combat|threat, fire는 발사를 막는 이유 in_vehicle|holstered|reticle_unknown(안 막으면 ''). cue는 글자 없는 F 안내를 막는 이유(prompt의 이유 또는 area_hostile). in_vehicle·weapon_drawn은 그때 확정값(bool|None)
    'weapon_switch': 'from, to, mag, reserve',             # switch_weapon(src bt)가 탄약 없음(0, 0) 확정 + 전투 중에 다음 슬롯 키를 탭했다(mission.weapon.switch). from·to는 키 이름("1"·"2"·"3"), mag·reserve는 그때 확정 탄약
    'reload': 'mag, reserve',                              # tap_reload(src bt)가 탄창 0·예비 > 0이고 게임 자동 재장전 대기가 지난 gameplay에서 mission.weapon.reload.key(r)를 탭했다. mag·reserve는 그때 확정 탄약
    'hit_turn': 'deg, units, behind, gain',                # turn_to_hit(src bt)가 피격 방향 호 쪽으로 가로로 돌았다(쏘지 않는다). deg는 호 각(정면 0, 시계 방향 +), units는 보낸 가로 마우스 단위 합, behind는 바로 뒤(최근 streak관측이 모두 |각| > behind_deg, 곧 behind_n >= streak) 큰 돌기였는지(bool), gain은 쓴 배율(behind면 behind_gain)
    'cover_turn': 'yaw',                                   # turn_to_cover(src bt)가 갈매기표 없는 마름모(엄폐물 뒤 적) 쪽으로 돌았다. 쏘지 않는다
    'relocate_start': 'n, kind, key, bearing, src, side_l, side_r, front_blocked',  # combat_relocate(src bt)가 전투 중 진척 없이 stall_ms가 지나 자리를 옮기기 시작했다. kind strafe|advance, bearing은 마커 쪽으로 돈 각(안 돌았으면 0.0), src depth|alt(깊이가 방향·전진을 바꿨나), side_l·side_r·front_blocked는 그때 읽은 깊이 신호(없으면 None)
    'relocate_end': 'reason, ms, flipped',                 # 자리 옮기기가 끝났다. reason done|combat_off|refused|halted, flipped는 옆걸음이 막혀 반대쪽으로 바꿨다
    'crouch_on': 'reason, hp',                             # combat_posture(src bt)가 전투 중 앞이 가까이 막힌 곳에서 mission.crouch.key(c)를 탭해 웅크렸다(U8a). reason reload|low_hp|hit
    'crouch_off': 'reason',                                # 웅크림을 풀었다. reason move(자리 옮기기·물러나기 직전)|combat_end(교전 끝 창 안)|route(전투 유지 상한 뒤 경로 걷기)|uncovered(엄폐 아님이 이어짐)는 c를 탭했고, dead(죽음, 키 없음)
    'crouch_skip': 'life, stance',                         # tap_crouch가 목숨의 첫 탭을 건너뛰었다(확정 자세가 이미 crouch, 누르면 일어선다)
    'gadget_throw': 'dist_m, yaw, pitch',                  # combat_skill(src bt)이 mouse_middle(전투 장비)을 탭했다(mission.skill.gadget). dist_m은 그때 깊이 표적 거리, yaw·pitch는 겨눈 표적의 각
    'dodge':'dir, hit_ms, side_l, side_r, dist_m',        # combat_skill(src bt)이 방향 키를 누른 채 ctrl(회피)을 탭했다. dir left|right|back, hit_ms는 마지막 피격 뒤 시간, side_l·side_r은 그때 깊이 측면 열림(없으면 None)
    'special_q': 'band, dist_m, yaw, pitch',               # combat_skill(src bt)이 q(특수 동작)를 탭했다. band near|mid, dist_m은 깊이 표적 거리(없으면 None), yaw·pitch는 겨눈 표적의 각
    'retreat_end': 'reason, ms',                           # 물러나기가 끝났다. reason done|combat_off|refused|halted(앞 가지가 이김)
    'heal_tap': 'n',                                       # tap_heal: mission.retreat.heal.key를 탭했다(n: 이 전투에서 몇 번째, 최대 max_taps, ms: 전투 시작 뒤 ms, by: 'hp'(확정 체력 문턱)|'time'(at_ms)|'read'(heal.confirm_reads: 원시 읽기 hp_read 문턱), hp: 그때 확정 체력|None, by 'read'면 마지막 낮은 읽기 값)
    'combat_hold_timeout': 'ms',                           # MissionMonitor: 전투 신호가 켜진 채 적 표시(해골·마름모·고립 갈매기표)를 ms 동안 못 봐(hold_max_ms) 전투 중 서기를 푼다
    'loop_heading_stall': 'stall_ms, min_m, m',            # 확정 거리 최저(min_m)가 stall_ms 넘게 안 내려가 route_end 수와 상관없이 에피소드를 시작했다. m은 지금 확정 거리(낡았으면 None)
    'cutscene_skip_ineffective': 'skips, handover_ms',     # 건너뛰기를 skips번 눌러도 믿음이 cutscene이다(src bt). 분류 의심. handover_ms 동안 gameplay 가지를 돈다
    'slm_request': 'id, kind, belief_version',
    'slm_response': 'id, kind, ms, ok',
    'slm_timeout': 'id, kind, ms',
    'slm_rejected': 'id, kind, reason',
    'target_located': 'target, where',                 # SLM이 답한 대상의 방향(left|center|right|none)
    'target_doubt': 'objective, fails, block_ms',       # 접근했는데 기대한 결과가 없어 SLM의 방향 답을 block_ms 동안 믿지 않는다
    'probe_start': 'id, kind, place, budget_ms',
    'probe_action': 'id, step, kind, key',
    'probe_end': 'id, kind, ms, returned, reason',         # returned: 예산 안에 진행으로 돌아갔는가
    'disruption_injected': 'id, class',
    'incident_candidate': 'id, kind, severity, t0_ns, t1_ns, during_probe, detail',
    'bundle_written': 'id, path',
    'perf_frame': 'n, ft_p50, ft_p95, ft_p99, ft_max, spikes, cpu_busy_ms, gpu_busy_ms, window_ms, t0_ns, t1_ns',  # 0.5초 창. t0·t1은 프레임 자신의 시각
    'perf_sys': 'cpu_percent, rss_mb, private_mb, handles, gpu_percent, vram_mb',     # 1 Hz. 못 얻은 값은 None
    'perf_missing': 'metric, reason',
    'pose_est': 'x, z, yaw, node, lag_ms, ox, oz',     # 추정 자세(2 Hz). x·z는 lag_ms만큼 앞선 프레임 시각의 값이고 보정된 값이다.
                                                       # ox·oz는 그때의 보정량(보정 전 = x − ox). 보정을 쓰지 않으면 0
    'loop_closed': 'frame_ns, key_ns, keyframe, dist, dx, dz, radius_m',   # 돌아온 곳 확인이 위치를 고쳤다. 맞은 기억(keyframe, 그 시각 key_ns)과 서술자 거리(dist), 더한 보정량(dx, dz, m), 그때의 좁히기 반경(radius_m)
    'map_node': 'id, prev, x, z, visits, dirs, cause',  # cause: new|enter|dir. dirs는 8글자(? 모름, o 열림, x 막힘)
    'explore_target': 'mode, node, dir, goal',          # 탐색이 고른 다음 목표. mode: here|path
    'landmark_seen': 'kind, cause, x, z, dist, heading, frames, episodes, src',   # cause: new|moved|seen(new와 새 에피소드의 첫 관측은 늘, 그 밖의 moved·seen은 종류마다 1초에 한 번까지). x·z는 보정된 좌표의 표지 위치, dist·heading은 본 순간의 거리(m)와 방위(도), src는 출처(color)
    'landmark_refuted': 'kind, refutes, retry_ms',     # 도착해 둘러봐도 단서가 없었다. retry_ms 동안 그 표지로 가지 않는다
    'goto_start': 'kind, x, z, dist, heading',
    'goto_end': 'kind, result, ms, dist',              # result: arrived|no_cue|timeout|failed|halted
    'view': 'frame_id, strips, ms, front_blocked, side_open_left, side_open_right, cover_bearing_deg, cover_dist_rel, retreat_open_deg, retreat_open, depth_yaw_deg, at_cover, motion_stalled, stalled_ms, came_from_bearing_deg, threat_dist_m, threat_dist_band',  # 깊이 지각(B2)이 2 Hz로 줄여 낸다. strips는 왼쪽부터 띠별 먼 정도(0..1). 뒤 열네 개는 같은 순간의 깊이·이동·표적 거리 신호(R3·R8·R10·R12·R13, 없으면 None)라 실행 중 타임라인에서 본다
    'scan': 'node, step, steps, yaw',                  # 탐색(D1)이 제자리에서 둘러본다. step번째/steps, yaw는 도
    'explore_stop': 'node, reason',                    # 탐색(D1)이 걷기를 멈춘 까닭. reason: near_wall|blocked|prompt|door
    'door_seen': 'node, bearing, width',               # 탐색(D1)이 문을 봤다. bearing은 정면 기준 도, width는 화면 폭 비율(0..1)
    'text_read': 'roi, text, ms',                          # OCR이 읽은 글자. 바뀔 때만 낸다
    'objective_dist': 'm, raw, t_ns',                      # 목표 마커 아래 거리 글자가 같은 값으로 두 번 읽혀 확정값이 바뀌었다(src perception). m은 미터, t_ns는 확정한 프레임 시각. 바뀔 때만 낸다
    'drop': 'subscriber, count',
}


# ---------------------------------------------------------------- 프레임

@dataclass(frozen=True)
class Frame:
    """캡처한 게임 창 한 장. image는 numpy 배열(H, W, 3) uint8 RGB."""
    frame_id: int
    t_ns: int
    image: Any

    def age_ms(self, now_ns: int) -> float:
        return (now_ns - self.t_ns) / 1e6


@runtime_checkable
class FrameSource(Protocol):
    def latest(self) -> Optional[Frame]:
        """가장 최근 프레임. 아직 없으면 None. 막히지 않는다."""


# ---------------------------------------------------------------- 입력 의도

INTENT_KINDS = ('tap', 'hold', 'release', 'move', 'point', 'release_all')

MOUSE_KEYS = ('mouse_left', 'mouse_right', 'mouse_middle')
"""마우스 버튼도 키 이름으로 다룬다."""

MAX_HOLD_MS = 6000
"""hold가 release 없이 유지되는 최대 시간. 넘으면 입력 프로세스가 스스로 뗀다."""

MAX_MOVE = 2000
"""상대 이동 한 번의 최대 크기(마우스 단위)."""


@dataclass(frozen=True)
class Intent:
    """BT가 입력 프로세스에 보내는 의도.

    tap         key를 ms 동안 눌렀다 뗀다(ms 20..MAX_HOLD_MS).
    hold        key를 누른다. ms 뒤 자동으로 뗀다(기본 MAX_HOLD_MS). 같은 키의 hold는 기한만 늘린다.
    release     key를 뗀다.
    move        마우스를 (dx, dy)만큼 상대 이동한다.
    point       커서를 게임 창 클라이언트 영역의 비율 좌표 (x, y) (0..1)로 옮긴다.
    release_all 눌린 것을 전부 뗀다.
    """
    kind: str
    key: Optional[str] = None
    ms: int = 0
    dx: int = 0
    dy: int = 0
    x: Optional[float] = None
    y: Optional[float] = None
    tag: str = ''

    def problem(self) -> Optional[str]:
        """형식이 잘못됐으면 이유를, 맞으면 None을 준다. 키 이름이 실제로 있는지는 입력 프로세스가 본다."""
        if self.kind not in INTENT_KINDS:
            return f'unknown intent kind: {self.kind}'
        if self.kind in ('tap', 'hold', 'release'):
            if not self.key:
                return f'{self.kind} needs key'
        if self.kind == 'tap' and not 20 <= self.ms <= MAX_HOLD_MS:
            return f'tap ms must be 20..{MAX_HOLD_MS}'
        if self.kind == 'hold' and not 0 <= self.ms <= MAX_HOLD_MS:
            return f'hold ms must be 0..{MAX_HOLD_MS}'
        if self.kind == 'move':
            if type(self.dx) is not int or type(self.dy) is not int:
                return 'move needs integer dx, dy'
            if abs(self.dx) > MAX_MOVE or abs(self.dy) > MAX_MOVE:
                return f'move delta must be within {MAX_MOVE}'
        if self.kind == 'point':
            if self.x is None or self.y is None or not (0.0 <= self.x <= 1.0 and 0.0 <= self.y <= 1.0):
                return 'point needs x, y in 0..1'
        return None


@runtime_checkable
class Actuator(Protocol):
    def send(self, intent: Intent) -> bool:
        """의도를 보낸다. 막히지 않는다. 받아들였으면 True, 정지 상태거나 형식이 틀리면 False."""

    def release_all(self) -> None:
        """눌린 것을 전부 뗀다."""

    def stopped(self) -> bool:
        """비상 정지가 걸려 있으면 True."""


# ---------------------------------------------------------------- 관측과 믿음

STATE_CLASSES = ('gameplay', 'loading', 'cutscene', 'menu', 'dialog', 'dead', 'forbidden', 'unknown')
"""화면 상태의 부류. 게임 카드의 모든 상태는 이 중 하나에 속한다."""

UNKNOWN_STATE = 'unknown'

SELF_MOTION = 'self_motion'
"""가림 영역을 뺀 화면 변화 신호의 이름(Observation.signals 참조)."""

CARD_KEYS = {
    # 게임 카드의 선택 키(12-11 세 게임 적용, K0). 키 경로: 형식과 기본값. 사각형은 비율 좌표 [x0, y0, x1, y1](0..1).
    # HSV는 OpenCV 단위(H 0..179, S·V 0..255). 상대 경로는 카드 파일이 있는 폴더 기준이다.
    # 조회는 world/gamecard.py의 GameCard 메서드(괄호 안)가 한다. 검증기는 아래 키의 형식만 보고 모르는 키는 무시한다.
    'states.<s>.detect[].template':
        '{"path": 템플릿 그림, "rect"?: 찾을 영역(기본 화면 전체), "gt"?: 문턱 0..1(기본 0.8), '
        '"ref_width"?: 템플릿을 자른 프레임 전체의 너비(px). 주면 지금 프레임 너비에 맞춰 템플릿 크기를 바꾼다. 없으면 그대로} '
        '회색조로 바꿔 cv2.TM_CCOEFF_NORMED로 찾고, 영역 안 최댓값이 gt보다 크면 참. 템플릿이 영역보다 크면 거짓. '
        '전체 화면 탐색은 규칙 하나에 1280x720 약 15 ms, 1920x1080 약 36 ms라 rect를 늘 준다(10 Hz 예산 100 ms)',
    'states.<s>.detect[].hsv_frac':
        '{"rect"?: 영역(기본 화면 전체), "hsv_lo": [h, s, v], "hsv_hi": [h, s, v], "gt"?: 0..1, "lt"?: 0..1} '
        '영역에서 색 범위 안(양 끝 포함)에 드는 픽셀 비율이 gt보다 크고 lt보다 작다. gt·lt 중 하나 이상, 둘 다면 gt < lt. '
        '채널마다 lo <= hi이고 색상은 돌아 넘지 않는다(빨강은 규칙 둘로)',
    'perception.motion_roi':
        '{"exclude": [사각형, ...] 미니맵·HUD처럼 움직임에서 뺄 영역, "include"?: 사각형(기본 화면 전체), '
        '"stat"?: "mean" | "median"(남은 칸별 변화의 평균 또는 중앙값, 기본 mean), '
        '"low"?: 0..1(기본 0.01), "ok"?: 0..1(기본 0.03, low <= ok)} → 신호 self_motion (motion_roi()). '
        'low·ok는 막힘·부딪힘·진행 판정이 self_motion을 쓸 때의 문턱이다(low 미만이면 안 움직임, ok 초과면 움직임). '
        'motion을 쓸 때는 지금 값 그대로. 값은 spikes/motion_dist.py로 기록에서 고른다. '
        '칸은 64x36 회색조 썸네일의 칸이고(1280x720에서 20px), include·exclude 모두 사각형과 조금이라도 겹치는 칸을 '
        '포함·제외한다. 앞 프레임이 없으면 0(motion과 같다), 남는 칸이 없으면 self_motion을 내지 않는다',
    'perception.depth':
        '{"model"?: Hugging Face 깊이 모델 이름, "short_side"?: 정수(기본 308), "hz"?: 양수(기본 5), "strips"?: 정수(기본 16), '
        '"grid"?: [열, 행] 1 이상 정수 둘(기본 [16, 9]), "fp16"?: bool(기본 true), "hfov_deg"?: 0..180(기본 map.camera.hfov_deg), '
        '"open_min"·"near_stop"·"near_frames"·"near_strips"?: 화면 탐색 문턱} 있으면(월드모델이 켜졌을 때) 지도·explorer 없이도 '
        '깊이 지각 스레드가 돌아 bb.view(strips·grid)를 쓴다. grid·fp16·hfov_deg가 틀리면 조립 때 ValueError (depth())',
    'perception.place_stuck':
        '{"max_bits": 0..64 정수, "after_ms": 1000..120000 정수} 이동 키를 누르는 동안 신호 place(장면 해시)가 창 시작 해시에서 '
        'max_bits 이하로 after_ms 이어지면 화면 변화와 상관없이 StuckMonitor가 막힘으로 본다(그림자·빛이 움직여 self_motion이 '
        '문턱을 넘는 벽 앞). 그렇게 선 막힘은 place가 max_bits보다 멀어져야 풀린다. 없으면 뒷받침 없음 (place_stuck())',
    'perception.knn':
        '{"path": 라벨 프레임 폴더(<path>/<상태 이름>/*.png|jpg) 또는 ThumbnailKnn.save가 쓴 .npz, '
        '"k"?: 이웃 수(기본 3), "min_confidence"?: 체인에서 규칙 답을 그대로 쓸 문턱(기본 0.6), '
        '"rules_only"?: [상태 이름] 규칙으로만 판정하는 상태(kNN이 그 상태를 답하면 버린다, 기본 없음)} '
        '있으면 분류기가 규칙 → kNN 체인이 된다 (knn())',
    'perception.minimap_route':
        '{"arrow": {"hsv_lo": [h, s, v], "hsv_hi": [h, s, v], "area_px": [최소, 최대]} 미니맵 속 플레이어 화살표의 색과 넓이, '
        '"route": {"hsv_lo", "hsv_hi", "min_extent_px": 정수, "min_area_px": 정수, "close_px"?: 0..31 정수(아이콘에 가려 '
        '끊긴 경로를 잇는 닫기 연산의 지름, 없거나 0이면 잇지 않는다)} 경로선의 색과 최소 길이·넓이, '
        '"look_px": 정수 >= 1, "seed_slack_px": 숫자 >= 0, "bottom_band"?: 0 이상 1 미만(기본 0.0, 미니맵 아래에서 뺄 비율), '
        '"branch_ring_px"?: 정수 0..200(화살표 둘레 이 반지름의 원과 만나는 갈래를 신호 route_branches로 낸다, 없거나 0이면 내지 않는다), '
        '"turn_deadzone_deg"?: 숫자 0..45(경로 잎이 이보다 작은 각도는 돌지 않는다, 기본 4), '
        '"detour"?: {"bout_ms": 0..60000 정수, "step_deg": 1..180, "max_deg": step_deg..180, "flip_deg": 30..1080, '
        '"walk_ms": 100..10000 정수, "jump_max"?: 1 이상 정수, "jump_cut_ms"?: 0..10000 숫자}(있으면 앞의 다섯 키 모두 필수. 경로 잎이 막히면 제자리에서 한쪽으로 돌고 걷는다. 이어 막히면 같은 쪽으로 '
        'step_deg씩 늘려 돌고 누적이 flip_deg를 넘으면 반대쪽으로 바꾼다. controls에 jump가 있으면 새 묶음의 첫 걸음은 점프다. '
        'jump_max가 있으면 점프가 jump_cut_ms(없으면 1000) 안에 halted·aborted로 끊긴 때와 쪽을 바꿀 차례에 점프를 더 하고, '
        '한 묶음에서 센 점프와 끊긴 점프의 다시 하기를 각각 jump_max번으로 막는다. 없으면 BT의 explore_roam 돌아가기), '
        '"stall"?: {"top_band": 0 이상 1 미만(미니맵 위에서 뺄 비율, 시계), "arrow_r_px": 0..100 정수(화살표 둘레에서 뺄 반지름), '
        '"lag_ms": 200..5000 정수(비교할 이전 그림과의 간격), "still_max": 0..15(이 이하면 같은 그림, 칸당 평균 자릿수 차), '
        '"stall_ms": 500..60000 정수}(있으면 다섯 키 모두 필수. 지각이 미니맵 16x16 4비트 축소 그림을 신호 route_thumb으로 내고, '
        '경로 잎이 전진하는 중 그림이 stall_ms 동안 안 변하면 벽에 걸린 것으로 보아 detour를 시작한다. detour가 없으면 쓰지 않는다. '
        '없으면 route_thumb을 내지 않는다), '
        '"threat"?: {"hsv_lo": [h 0..180, s 0..255, v 0..255] 정수, "hsv_hi": 같은 꼴(채널마다 lo <= hi), "area_px": [최소, 최대] 0 < 최소 <= 최대 정수, '
        '"min_dist_px": 숫자 >= 0(화살표 중심에서 이보다 가까운 것은 뺀다), "top_band": 0..1 숫자(미니맵 위에서 뺄 비율), '
        '"hold_px": 숫자 > 0, "front_deg": 0 초과 180 이하, "hold_ms": 숫자 > 0, "face_deadzone_deg": 숫자 >= 0, '
        '"cooldown_ms": 숫자 >= hold_ms}(있으면 열 키 모두 필수. 지각은 hsv_lo·hsv_hi·area_px·min_dist_px·top_band로 경계 전 NPC의 '
        '흐린 베이지 미니맵 아이콘(빨간 경보 원은 뺀다)을 찾아 신호 threat_icon_bearing_deg·threat_icon_dist를 내고, 경로 잎은 '
        'hold_px·front_deg·hold_ms·face_deadzone_deg·cooldown_ms를 읽는다. 아이콘이 앞쪽 front_deg 안, 거리 hold_px 안이면 경로 잎이 '
        '전진을 떼고 서서 최대 hold_ms 동안 아이콘 쪽으로 마우스만 돌리고(|방위| <= face_deadzone_deg면 돌지 않는다), 끝난 뒤 cooldown_ms '
        '동안은 다시 멈추지 않는다. 이 절이 없으면 두 신호를 내지 않고(키가 없다) 멈춰 서기도 하지 않는다. '
        '선택 하위 절 "alert"?: {"hsv_ranges": [[lo, hi], ...] 비어 있지 않은 목록, 각 lo·hi는 [H 0..180, S 0..255, V 0..255] 정수 세 개이고 채널마다 lo <= hi(빨강은 H가 양 끝이라 두 범위), '
        '"area_px": [최소, 최대] 정수 최소 <= 최대, "max_side_px": 양의 정수(연결 성분의 가로·세로 중 긴 쪽 상한. 전투 중 미니맵 테두리의 빨간 띠를 거른다)}(있으면 세 키 모두 필수. '
        '지각이 빨간 경보 표시 중 가까운 것을 신호 threat_alert_bearing_deg·threat_alert_dist로 낸다. 없으면 두 신호가 없다). '
        '선택 하위 절 "watch"?: {"face_deg": 0 초과 180 이하 숫자, "exit_px": 0보다 큰 숫자, "max_ms": 1000 이상 숫자}(있으면 세 키 모두 필수. 경로 잎(R7b)이 읽는다: '
        '멈춤이 시간이 다 차서 끝나면 가까운 대상(베이지 아이콘·빨간 경보)을 |방위| > face_deg일 때 정면으로 돌려 보며 w·a·s·d로 경로를 따라 걷고(달리지 않는다), '
        '대상 거리가 exit_px를 넘거나 max_ms가 지나거나 대상이 1.5초 넘게 안 보이거나 전투·막힘이 나면 끝낸다. 없으면 멈춤 뒤 평소처럼 걷는다)), '
        '"scan"?: {"near_m": 0보다 큰 숫자, "marker_deg": 0 초과 90 이하 숫자, "offsets_deg": 비어 있지 않은 목록(원소 0 초과 180 미만 숫자), '
        '"walk_ms": 200 이상 숫자, "max_ms": 1000 이상 숫자}(있으면 다섯 키 모두 필수이고 detour도 있어야 한다. 경로 잎(R9 벽 훑기)이 읽는다: '
        '목표 확정 거리(bb objective_dist.stable_m)가 near_m 이하이고 마커가 정면 marker_deg 안인데 막혀 돌아가기를 시작할 자리에서, 돌아가기 걸음 대신 '
        '마커 월드 yaw에서 offsets_deg(좌우 번갈아)만큼 벗어난 방향을 돌아 앞을 보고(막혔으면 기억하고 다음 후보) 트였으면 달리지 않고 walk_ms 걷고 마커를 다시 향해 본다. '
        '시도한 방향은 월드 yaw로 기억해 남이 시점을 돌려도 이어지며 max_ms가 지나거나 목표가 멀어지면(near_m + 5 초과) 끝낸다. 없으면 평소 돌아가기), '
        '"roi"?: 사각형(기본 screen.hud_rois.minimap, 둘 다 없으면 오류)} '
        '있으면 지각이 신호 route_visible·route_bearing·route_arrow를 내고 BT 가지 follow_route가 켜진다 (minimap_route()). '
        '픽셀 값은 모두 ROI 안의 픽셀이다. 코어에 기본값이 없어(기본값이 곧 한 게임의 상수가 된다) '
        'arrow·route·look_px·seed_slack_px는 필수다. 채널마다 lo <= hi, 색상은 돌아 넘지 않는다',
    'build.launch':
        '게임을 띄우는 문자열. "steam://rungameid/<id>" 같은 URI나 실행 파일 경로. 실행을 요청했을 때만 쓴다 (launch())',
    'build.window_wait_s':
        '게임 창이 뜰 때까지 기다리는 초(양수, 기본 60). 런처가 오래 걸리는 게임에 쓴다 (window_wait_s())',
    'screen.ocr_lang':
        'Tesseract 언어("eng", "kor", "eng+kor" 등, 기본 "eng") (ocr_lang())',
    'screen.text_rois':
        '{"<이름>": 사각형, ...} OCR이 읽는 글자 영역. 사각형은 비율 좌표 [x0, y0, x1, y1](0..1, x0 < x1, y0 < y1). '
        '느린 지각이 이름마다 읽어 bb.text[이름] = {"text", "raw", "t_ns"}에 둔다. mission.prompt·quest의 roi가 이 이름을 가리킨다',
    'mission':
        '{"prompt"?: {"roi": text_rois 이름, "control": controls의 null 아닌 조작, "deny"?: 소문자 부분 문자열 목록(맞으면 누르지 않는다), '
        '"allow"?: 목록(있으면 이 중 하나와 맞아야 누른다), "min_chars"?: 기본 3, "fresh_ms"?: 기본 1500, "retry_ms"?: 기본 1500, '
        '"tries"?: 기본 2, "block_ms"?: 기본 60000, "cue_m"?: 양수(있으면 perception.prompt_cue가 필요하다. 신호 prompt_cue가 참이고 '
        '확정 목표 거리 objective_dist.stable_m이 cue_m 이하면 글자 없이도 control을 누른다: press_prompt_cue), '
        '"cue_x"?: {"origin": 0..1, "step": 양수}(있으면 키 상자 차단 키에 신호 prompt_cue_x의 구간을 붙여 (cue@50)처럼 안내를 가른다)} 게임 중 상호작용 안내를 누른다, '
        '"quest"?: {"roi": text_rois 이름, "stable_reads"?: 기본 2, "min_change"?: 0..1 기본 0.25, "min_chars"?: 기본 6} '
        '퀘스트 추적 문구가 바뀌면 목표 사건을 낸다, '
        '"choice"?: {"control": 조작 이름, "cooldown_ms"?: 기본 1200, "repeat_max"?: 기본 4} 대화 선택지의 강조 칸을 고른다, '
        '"marker"?: {"align_deg"?: 기본 30, "turn_gain"?: 기본 0.8, "forward_ms"?: 기본 700, "near_m"?: 양수, 없으면 끔(마커까지 이 거리(m) 안이거나 신호 objective_close가 참이면 가깝다고 본다. '
        'perception.marker_dist가 있어야 한다)} 경로가 안 보이면 목표 마커 쪽으로 걷는다, '
        '"combat"?: {"fire_key": MOUSE_KEYS 중 하나(controls에 넣지 않는다), "fire_ms"?: 20..6000 기본 80, "fire_interval_ms"?: 기본 250, '
        '"align_deg"?: 기본 2.0, "turn_gain"?: 기본 0.7, "pitch_scale"?: 0이 아닌 수 기본 1.0, "max_pitch_deg"?: 기본 20, '
        '"engage_ms"?: 기본 1500, "yield_ms"?: 기본 2500, "lost_ms"?: 기본 500, "cyan_grace_ms"?: 기본 2500(조준선 청록이면 늘 쏘지 않는다. 청록으로 교전이 끝난 뒤 이 안이면 조준선 밖 표적도 다시 겨누지 않는다, '
        'perception.enemy_marker.crosshair가 있을 때), "cyan_unlock_streak"?: 양의 정수 기본 2(교전 잎의 청록 잠금은 조준선 빨강이 연속 이 관측 수여야 풀린다, '
        '1이면 빨강 한 관측에 풀린다)} 전투 신호가 켜진 동안 적 표시 쪽으로 돌아 쏜다, '
        '"dist_bias"?: {"step_m"?: 기본 25, "worse_hold_ms"?: 기본 3000, "turn_until_ms"?: 기본 8000, "keep_until_ms"?: 기본 20000, '
        '"turn_cooldown_ms"?: 기본 15000, "fresh_ms"?: 기본 5000} 확정 거리(objective_dist.stable_m)가 step_m 줄면 지금 방향을 유지하라는, '
        'worse_hold_ms 넘게 step_m 늘면 뒤돌라는 bb.route_bias를 낸다(DistBias), '
        '"loop_heading"?: {"offsets_deg"?: -180..180 숫자의 비어 있지 않은 목록 기본 [-20, 20, -60, 60, -100, 100], "loops"?: 정수 기본 2, '
        '"loop_window_ms"?: 기본 180000, "heading_ms"?: 기본 25000, "step_m"?: 기본 25, "fail_hold_ms"?: 기본 3000, "fresh_ms"?: 기본 5000, '
        '"settle_ms"?: 기본 100, "max_resend"?: 정수 기본 5, "far_m"?: 기본 75, "min_walk_ms"?: 기본 10000, "max_interrupts"?: 정수 기본 5, "seek_deg"?: 기본 60, '
        '"seek_behind_deg"?: 기본 150, "seek_ms"?: 기본 2000, "seek_turn_max_deg"?: 기본 360, "seek_max_sends"?: 정수 기본 12, '
        '"exhausted_reset_ms"?: 기본 120000, "exhausted_reset_ends"?: 정수 기본 4, "objective_reset_m"?: 기본 100, "stall_ms"?: 기본 75000, "stall_near_m"?: 기본 100} route 잎이 남기는 bb.route_end가 거리 진전 없이 loop_window_ms 안에 loops번 늘거나 '
        '확정 거리 최저가 stall_ms 넘게 안 내려가면(둘 다 마지막 확정 거리가 stall_near_m 이하면 시작하지 않는다) 마커 방위 + offsets_deg 방향의 heading 편향(bb.route_bias mode heading)을 차례로 낸다(LoopHeading), '
        '"talk_hold"?: {"idle_ms"?: 기본 20000, "max_ms"?: 기본 180000, "confirm_ms"?: 기본 10000, "block_ms"?: 양수 목록 기본 [60000, 120000, 300000]} 안내·선택 키를 누르거나 선택지 화면이 보이면 대화 유지(bb.talk_hold)를 켜고 '
        '목표가 바뀌거나, 전투 신호가 켜지거나, 대화 표시(선택지 화면·누름·신호 talk_cue·talk_sub) 없이 gameplay로 idle_ms가 지나거나, max_ms가 지나면 푼다. '
        '누름으로 시작한 유지는 dialog·cutscene·talk_cue·talk_sub로 대화가 확인되지 않은 채 gameplay로 confirm_ms가 지나면 풀고(no_talk) 그 안내를 막는다(같은 목표에서 n번째면 block_ms[n-1], 끝 값에서 멈춤). '
        '유지 동안 task_mission이 제자리에 선다(TalkHold), '
        '"damage"?: {"back_ms"?: 기본 1500, "forward_ms"?: 기본 2500, "refractory_ms"?: 기본 6000} 전투 신호가 꺼진 gameplay에서 신호 burn_cue가 참이거나 '
        'hp_bar가 거짓에서 참으로 바뀌면 피해 반사(bb.damage_reflex)를 back_ms + 1000 + forward_ms 동안 켜고, 그동안 task_mission이 뒤로 물러나 '
        '150~180도 돌아서 걷는다. 전투 신호가 켜지면 풀고, 끝나면 refractory_ms 동안 다시 켜지 않는다(DamageReflex), '
        '"retreat"?: {"run_ms"?: 기본 3500, "settle_ms"?: 기본 1000, "max_retreats"?: 정수 기본 3, "hold_max_ms"?: 기본 45000, "heal"?: {"key": 회복 키(마우스·enter 아님), "max_taps"?: 정수 기본 2, "at_ms"?: 양수 목록 기본 [1500, 3000], "tap_ms"?: 기본 150, "hp_frac"?: 0..1 기본 0.6, "min_gap_ms"?: 기본 2000, "confirm_reads"?: 정수 >= 1(있으면 시각 탭 없이 원시 읽기 hp_read의 낮은 읽기 수로 누른다), "read_gap_ms"?: 기본 5000(낮은 읽기를 이어 세는 간격)}, "breakaway"?: {"near_m"?: 기본 80, "dist_fresh_ms"?: 기본 30000, "hp_hits"?: 정수 기본 2, "hp_window_ms"?: 기본 8000, "min_deaths"?: 정수 기본 1, "chevron_ms"?: 기본 20000, "chevron_gap_ms"?: 기본 5000, "run_ms"?: 기본 15000, "max_per_combat"?: 정수 기본 2, "gap_ms"?: 기본 20000(돌파가 끝난 뒤 다시 켜지 않는 시간, 전투가 새로 잡혀도 이어진다),"lost_ms"?: 기본 3000, "stall_ms"?: 기본 1000, "strafe_ms"?: 기본 800, "stall_rearm_ms"?: 기본 1500, "stall_max"?: 정수 기본 4(돌파 한 번의 점프+옆걸음 상한), "close_m"?: 있을 때만(목표 확정 거리 close_m 이하이고 경로가 close_deg 안이면 다른 조건 없이 돌파), "close_deg"?: 기본 60, "close_max"?: 정수 기본 3(전투마다 close 돌파 상한, max_per_combat에 들지 않는다), "close_gap_ms"?: 기본 3000(앞 돌파 끝 뒤 close 돌파를 다시 켜지 않는 시간), "close_strafes_ms"?: 양수 목록 기본 [800, 1600, 2400](목표 확정 거리 close_m 이하에서 시작하는 옆걸음의 순번별 길이, 넘으면 마지막 값, 좌우 번갈아, 같은 전투의 돌파 사이에 이어진다. close 돌파 수와 이 순번·쪽은 앞 돌파 끝에서 gap_ms 안에 새로 잡힌 전투도 이어받는다),"deaths"?: 정수(있을 때만 DeathStreak가 bb.breakaway.active를 켠다), "reset_ms"?: 기본 120000, "death_ms"?: 기본 15000}, "relocate"?: {"stall_ms", "strafe_ms", "advance_ms": 양수(필수)}} 전투마다 처음 한 번 fire_key를 탭해 무기를 꺼내고, '
        '전투 신호가 켜졌는데 해골이 안 보이면 180도 돌아 run_ms 달린 뒤 다시 돌아 settle_ms 선다(전투마다 max_retreats번). '
        '그 밖의 전투 중에는 제자리에 서서 경로 달리기를 막되 해골을 못 본 채 hold_max_ms가 지나면 푼다. heal이 있으면 확정 체력(신호 hp)이 max_hp x hp_frac 이하일 때 회복 키를 tap_ms 탭하고(두 번째는 min_gap_ms 뒤 다시 문턱 아래로 떨어졌을 때), 체력을 못 읽으면 전투 신호가 켜진 뒤 at_ms 시각마다 탭한다(전투마다 max_taps번까지, mission_retreat). heal.confirm_reads가 있으면 시각 탭과 확정 hp 문턱 대신, 새 관측의 hp_read가 0 초과 max_hp x hp_frac 이하인 읽기가 confirm_reads번(read_gap_ms 이내로 이어, 못 읽음은 건너뛰고 문턱 위·0 읽기는 다시 셈, read_gap_ms 안의 앞 읽기보다 자릿수가 적고 1/5 아래인 읽기는 자리 빠짐 오독이라 못 읽음) 모이면 min_gap_ms·무장(또는 더 낮아짐) 조건 아래 탭한다(확정 hp 0 이하는 누르지 않는다). breakaway가 있으면 전투 중 목표 확정 거리가 near_m 이하이고 미니맵 경로가 보일 때, 피격 hp_hits번(hp_window_ms 안)·같은 목표에서 진 전투 min_deaths번 이상·해골 없이 갈매기표 chevron_ms 가운데 하나(close_m이 있으면 그 거리 안·경로가 앞이어도)면 경로 쪽으로 돌아 run_ms 동안 forward + sprint로 돌파한다(막히면 점프 먼저, 그다음 left·right 옆걸음, 돌파 동안 루트 stuck 가지는 서지 않는다, 사격 없음, 전투마다 max_per_combat번, 끝난 뒤 gap_ms 동안은 전투가 새로 잡혀도 다시 켜지 않는다. close_m 까닭은 이 상한·간격 대신 close_max번·close_gap_ms를 따르고 close_m 안의 옆걸음은 close_strafes_ms로 점점 길게 좌우를 번갈아 한다, mission_breakaway). deaths가 있으면 DeathStreak가 같은 목표의 이어진 사망 뒤 bb.breakaway.active를 켜고, 목표 문구가 바뀌거나 전투 없이 reset_ms가 지나면 푼다. relocate가 있으면 전투 유지 중 진척(조준선 빨강·명중, 발사)이 stall_ms 동안 없을 때 controls의 left·right를 strafe_ms(번갈아)와 forward를 advance_ms(마커가 보이면 먼저 그쪽으로 돈다) 번갈아 눌러 자리를 옮긴다(mission_relocate)}, '
        '"stealth"?: {"key": 웅크리기 키(마우스·enter 아님, controls에 넣지 않아 SLM 행동 목록에 안 나온다), "deaths"?: 0 이상 정수 기본 2, "tap_ms"?: 기본 150, "settle_ms"?: 기본 1000, '
        '"block"?: controls 조작 이름 목록 기본 ["sprint"], "restore_ms"?: 기본 3000, "cooldown_ms"?: 기본 10000, "max_taps"?: 정수 기본 5} 같은 목표에서 진 전투(combat_death)가 deaths번 이어지면 다음 목숨부터 '
        '은신(bb.stealth)을 켜고(deaths 0이면 첫 목숨부터 실행 내내), 목숨마다 gameplay가 settle_ms 이어지면 전투 밖에서 key를 tap_ms 탭한다(확정 자세 신호 stance가 이미 crouch면 건너뛴다). '
        '그 뒤 전투 밖에서 stance stand가 restore_ms 이어지면 다시 탭한다(앞 탭에서 cooldown_ms 뒤, 목숨당 max_taps번까지, stance를 못 읽으면 하지 않는다). '
        '은신 중 전투 밖에서는 block 조작의 누름을 보내지 않는다(전투가 켜지면 막지 않는다). deaths가 1 이상이면 목표가 바뀔 때 푼다(mission_stealth) '
        '열두 절 가운데 하나 이상 있어야 하고, 절이 없으면 그 기능은 꺼진다. 숫자는 모두 양수다(pitch_scale은 0만 아니면 되고, stealth.deaths는 0이어도 된다). '
        'marker는 perception.quest_marker가, combat은 perception.enemy_marker와 perception.combat이, dist_bias는 perception.marker_dist가, '
        'loop_heading은 perception.marker_dist와 perception.quest_marker가, damage는 perception.combat과 perception.hp_bar·burn_cue 중 하나 이상이, '
        'retreat은 mission.combat이, stealth는 perception.combat과 mission.quest가 있어야 한다 (mission())',
    'mission.combat.reticle_red':
        '{"streak"?: 양의 정수 기본 2, "note"?: 근거 글} mission.combat의 하위 절(있으면 켠다, 없으면 꺼짐). 전투 신호가 True인 gameplay에서 조준선 빨강'
        '(신호 reticle_state, perception.enemy_marker.crosshair가 없으면 검증 오류)이 연속 streak관측이면 해골·갈매기표·마름모가 없어도 fire_key를 발사 간격마다 탭한다'
        '(fire_reticle_red, 사건 fire_reticle_red). 청록이면 쏘지 않고, 확정 체력이 0이거나 탄약이 비었거나 재장전을 기다리는 중이어도 쏘지 않는다 (mission())',
    'mission.combat.fire_hold':
        '{"ms"?: 100..280 기본 270, "gap_ms"?: 양수 기본 150, "note"?: 근거 글} mission.combat의 하위 절(있으면 켠다, 없으면 단발 탭만). 전투 신호가 True인 '
        'gameplay에서 체력·탄약 문이 열리고 조준선 빨강(신호 reticle_state)이 연속 2관측이면 교전 잎과 조준선 빨강 발사가 단발 탭 대신 fire_key를 ms 동안 '
        '누르고(다시 보내 늘리지 않는다), 마지막 누름 뒤 gap_ms가 지나야 다시 누른다. 빨강이 모자라면 교전 잎은 단발 탭을 그대로 한다. 전투 꺼짐·게임 화면 밖·'
        '죽음·탄약 없음·청록·모름·(교전 잎 누름의) 표적 없음·ms 경과·교전 끝이면 놓는다(fire_hold_guard, 사건 fire_hold) (mission())',
    'mission.safety_gate':
        '{"after_combat_ms"?: 양수 기본 10000, "threat_ms"?: 양수 기본 2000, "confirm"?: 양의 정수 기본 2, "stale_ms"?: 양수 기본 5000, '
        '"unknown_rest_ms"?: 양수 기본 3000, "note"?: 근거 글} 입력 안전 문(12-06 Head U12, 있으면 켠다. perception.combat이 필요함). '
        '상호작용 안내 F(prompt_usable·prompt_cue_near와 두 누름 잎의 모든 누름)는 전투 신호가 켜졌거나, 꺼진 뒤 after_combat_ms 안이거나, '
        '적 표시(enemy_seen·enemy_chevron·enemy_cover)를 threat_ms 안에 봤거나, 신호 in_vehicle이 확정 True면 보내지 않는다. 발사(교전 잎, '
        '조준선 빨강, 누르고 있기)는 in_vehicle 확정 True나 weapon_drawn 확정 False, 또는 전투 중 조준선 reticle_state가 unknown_rest_ms 넘게 '
        '\'unknown\'이면(red·cyan을 다시 읽을 때까지) 보내지 않는다. 무기 꺼내기 탭은 in_vehicle만 막는다. in_vehicle·weapon_drawn은 새 관측 '
        'confirm번 같은 bool이면 확정하고 같은 읽기가 stale_ms 동안 없으면 버린다. 확정값이 없으면 F는 전투·위협만 보고 발사는 막지 않는다. '
        '막는 이유가 바뀔 때 사건 safety_gate (mission())',
    'mission.combat.hit_turn':
        '{"min_deg"?: 0 초과 180 미만 기본 60, "streak"?: 양의 정수 기본 2, "gap_ms"?: 양수 기본 2000, "hold_ms"?: 양수 기본 1200, "gain"?: 양수 기본 1.0, '
        '"target_ms"?: 양수 기본 1000, "behind_deg"?: min_deg 초과 180 미만 기본 145, "behind_gain"?: 양수 기본 1.0, "scan_gap_ms"?: 양수 기본 6000, "note"?: 근거 글} '
        'mission.combat의 하위 절(있으면 켠다, 없으면 꺼짐). perception.hit_direction이 없으면 검증 오류. 전투 신호가 True인 gameplay에서 피격 방향 호(신호 hit_direction_deg, '
        '정면 0·시계 방향 +)가 |각| > min_deg로 같은 부호 연속 streak관측이면 그쪽으로 마우스로 가로만 돈다(각 x gain, 세로·발사 없음, turn_to_hit, 사건 hit_turn). '
        '돌기는 gap_ms에 한 번까지이고, 돈 뒤 hold_ms 동안은 자리 옮기기·물러나기·제자리 서기·경로로 돌아가지 않고 제자리에 선다(교전·갈매기표·조준선 빨강 발사는 그 사이에도 먼저). '
        '연속을 이루는 관측은 마지막 돌기 뒤의 것이어야 한다. 체력 0·dying·게임 화면 밖·전투 꺼짐·물러나기·빠져나가기 중에는 돌지 않는다. '
        '최근 target_ms 안에 조준선 빨강·갈매기표·enemy_seen이 보였으면(정면에 쏠 대상이 있으면) 돌지 않는다. 최근 streak관측이 모두 |각| > behind_deg(바로 뒤)이면 gain 대신 '
        'behind_gain으로 돈다. bb.route_scan_active가 True(route 벽 훑기 중)이면 돌기 간격을 scan_gap_ms로 하고 돈 뒤 서지 않으며(돌기를 마치면 훑기로 돌아간다) '
        '마지막 돌기 뒤 hold_ms 안에는 자리 옮기기가 시작하지 않는다 (mission())',
    'mission.combat.goal_guard':
        '{"max_deg"?: 양수 기본 60, "dist_fresh_ms"?: 양수 기본 20000, "note"?: 근거 글} mission.combat의 하위 절(있으면 켠다, 없으면 꺼짐). 돌파 중이거나 목표 바로 앞(확정 거리 <= mission.retreat.breakaway.close_m, dist_fresh_ms 안, 경로가 close_deg 안)이면 맞은 쪽 돌기와 새 물러나기는 돌 각이 경로 방위(돌파 중 경로가 안 보이면 0)와 max_deg 안일 때만 한다 (mission())',
    'mission.weapon':
        '{"switch"?: {"keys"?: "1"·"2"·"3" 가운데서만 고른 비어 있지 않은 중복 없는 목록 기본 ["1", "2", "3"], "wait_ms"?: 양수 기본 1500, "tap_ms"?: 양수 기본 80}, '
        '"reload"?: {"key"?: "r"만, "gap_ms"?: 양수 기본 3000, "tap_ms"?: 양수 기본 80, "mag_max"?: 0 이상 정수 기본 0}, "note"?: 근거 글} '
        '탄약 기반 무기 조작(12-05 Head U6: 43차 탄약 000|000에서 발사 163발, U5가 빈총 발사를 막았지만 쏠 수단이 없었다). perception.ammo가 있어야 하고 switch는 perception.combat도 있어야 한다. '
        'switch가 있으면 확정 탄약이 (0, 0)이고 전투 신호가 True인 gameplay에서 체력이 0이 아닐 때 keys 순서로 다음 슬롯 키를 tap_ms 탭한다(지금 슬롯을 모르니 첫 키를 들고 있다고 본다). '
        '탭 뒤 wait_ms 동안 다시 바꾸지 않고, 그 뒤 새 읽기가 여전히 (0, 0)이면 다음 슬롯이며, 한 전투에서 keys 수만큼 해 보고도 비면 멈춘다(switch_weapon, 사건 weapon_switch). '
        'reload가 있으면 gameplay(전투 신호 필요 없음)에서 확정 탄창이 mag_max 이하이고 예비 > 0이고 게임 자동 재장전 대기가 지나고 지금 신호가 확정과 같을 때 key를 tap_ms 탭하고 '
        '마지막 탭 뒤 gap_ms 안에는 다시 누르지 않는다(tap_reload, 사건 reload). switch·reload 하위 절을 지우면 그 기능만, weapon을 지우면 둘 다 꺼진다. '
        '키는 controls에 두지 않는다. 4~9·0·마우스 오른쪽·교전 중 c·연사 hold·F는 쓰지 않는다 (mission())',
    'mission.skill':
        '{"gadget"?: {"key": "mouse_middle"만, "tap_ms"?: 20..6000 기본 80, "cooldown_ms"?: 31000 이상 기본 31000, "align_deg"?: 양수 기본 10, '
        '"dist_m"?: 양수 [최소, 최대] 기본 [8, 25]}, "dodge"?: {"key": "ctrl"만, "tap_ms"?: 기본 80, "move_ms"?: 20..6000 기본 250, '
        '"cooldown_ms"?: 3500 이상 기본 3500, "hit_ms"?: 양수 기본 2000}, "special"?: {"key": "q"만, "tap_ms"?: 기본 80, '
        '"cooldown_ms"?: 21000 이상 기본 21000, "align_deg"?: 양수 기본 10, "near_m"?: 양수 기본 10}, "note"?: 근거 글} 전투 스킬(A3). '
        'mission.combat이 있어야 하고, gadget은 perception.skill, dodge는 controls의 left·right·back이 있어야 한다. 전투 신호가 True인 신선한 gameplay에서 '
        '체력이 0이 아니고 신호 in_vehicle이 True가 아니고 weapon_drawn이 False가 아닐 때, 서로 다른 깊이 읽기 두 번(depth.threat_cues)이 거리 조건을 '
        '채우면 한 틱에 하나만(dodge > special > gadget) 쓴다. dodge는 hit_ms 안의 피격과 near이고 자리 옮기기·물러나기·돌파가 돌지도 지금 시작할 수도 '
        '없고 웅크리지 않았을 때(bb.crouched True나 신호 stance crouch면 안 한다), 방향 키(좌우 트임이 둘 다 있고 차가 mission_relocate.SIDE_MARGIN 이상이면 트인 쪽, 그 밖에는 back)를 move_ms 누르고 ctrl, '
        'special은 near나 near_m 이하이고 표적이 align_deg 안(조준선 청록 아님)일 때 q, gadget은 신호 gadget_ready이고 대역 mid이고 거리(m)를 알고 '
        'dist_m 안이고 표적 조건이 같을 때 mouse_middle. 대기 시간은 스킬마다 실행 전체이고 거절돼도 건다(combat_skill, 사건 gadget_throw·dodge·special_q). '
        '하위 절을 지우면 그 스킬만, skill을 지우면 모두 꺼진다. 키는 controls에 두지 않는다 (mission())',
    'mission.nav':
        '{"commit_ms"?: {"<선택지>": 100..600000}, "commit_min_ms"?: 0..600000, "preempt_max_ms"?: 0..60000, "tabu_ms"?: 0..600000, "ucb_c"?: 0..5, '
        '"fail_reward"?: -1..0, "motion_ok"?: 0..1, "move_min_frac"?: 0..1, "move_min_samples"?: 1..100 정수, "cross"?: {"weight"?: 0..10, "cap"?: 0..10}, '
        '"reward"?: {"goal"?: 0..5, "floor"?: 0..5, "new_place"?: 0..5, "stuck"?: 0..5}, '
        '"priors"?: {"<선택지>": {"n": 0..5 가짜 시도 수, "mean": -1..1 평균}}, "key"?: {"top_y"?, "low_y"?, "dist_bins_m"?, "stale_ms"?, "fields"?}(상황 키, agent.world.situation_key.KeyParams), "note"?: 근거 글} '
        '길 찾기 선택기(Navigator, agent.runtime.navigator). 선택지 이름은 follow_route·go_to_marker·find_way_up·explore_unvisited·turn_back·wait만이다. '
        '적지 않은 값은 NavParams 기본값이고 값 검사는 NavParams.check가 한다(commit_ms·priors 안의 선택지가 아닌 이름, 범위 밖 값, 틀린 key는 검증 오류. 모르는 최상위 키는 걸러지지 않는다). 절이 있고 환경 변수 QA_NAV=1이면 켠다(둘 중 하나라도 없으면 꺼짐). '
        '앞으로 가는 선택지가 있으니 controls에 forward가 있어야 한다. 몸통이 쓰는 지각(미니맵 경로·마커)이 없으면 그 선택지는 noop으로 떨어진다. '
        '사건 nav_start·nav_end (mission())',
    'perception.skill':
        '{"rect": 비율 사각형, "cyan"?: [G 하한, B 하한, G-R 하한] 기본 [110, 110, 40], "ready_gt"?: 0 이상 1 미만 기본 0.06} 전투 장비 칸(사이버펑크 '
        '왼쪽 아래 마우스 휠 가젯)의 청록 화소 비율이 ready_gt보다 크면 신호 gadget_ready True, 아니면 None(없음과 대기 중을 못 가르므로 False는 '
        '내지 않는다) (skill_hud())',
    'perception.quest_marker':
        '{"hsv_lo": [h, s, v], "hsv_hi": [h, s, v], "size_px": [최소, 최대] 연결 성분의 너비·높이 범위(ref_width 폭 기준 px), '
        '"hfov_deg": 화면 안 마커의 방위 = (x-0.5)*hfov_deg, "ref_width"?: 기본 1280, "aspect"?: [최소, 최대] w/h 기본 [0.75, 1.33], '
        '"min_fill"?: 0..1 기본 0.6, "min_hole"?: 0..1 기본 0(끔, "!" 구멍 비율 하한), "exclude"?: 사각형 목록 기본 [](HUD), '
        '"edge_margin"?: 0..0.5 기본 0.035, "behind_y"?: 0..1 기본 0.9, '
        '"ring"?: {"template": 카드 폴더 기준 경로, "hsv_lo", "hsv_hi", "gt": 0..1, "near"?: 기본 false, 참이면 고리로 찾은 관측에 신호 objective_close(mission.marker.near_m의 가까움으로 침)} 채운 마커가 없을 때만 찾는 고리 아이콘 템플릿} '
        '있으면 지각이 신호 marker_seen·marker_x·marker_y·marker_bearing·marker_edge를 낸다 (quest_marker()). '
        '채널마다 lo <= hi, 색상은 돌아 넘지 않는다',
    'perception.marker_dist':
        '{"box_px"?: [x0, y0, x1, y1] 마커 원 중심 기준 글자 상자 오프셋(ref_width 폭 기준 px) 기본 [-24, 10, 24, 27](x0 < x1, y0 < y1), '
        '"ref_width"?: 기본 1280, "scale"?: 1..10 정수 기본 5(이진화 전 확대 배율), "level"?: 0 초과 1 미만 기본 0.75(밝기 문턱 위치), '
        '"chars"?: OCR 화이트리스트 기본 "0123456789M", "pattern"?: 묶음 정확히 하나인 정규식 기본 "^(\d{1,4})M$"(글자 전체가 맞아야 하고 묶음이 미터 수), '
        '"hz"?: 양수 기본 2.0, "grid_m"?: 1 이상 정수 기본 없음(검사 안 함), "grid_from_m"?: 0 이상 정수 기본 100} '
        'grid_m이 있으면 grid_from_m 이상인 값이 grid_m의 배수가 아닐 때 형식에 맞지 않은 읽기로 본다. '
        '마커 아래 거리 글자(500M)를 느린 지각이 읽어 블랙보드 objective_dist {m, raw, valid, t_ns, stable_m, stable_t_ns, reads}에 둔다. '
        'stable_m은 같은 값이 연달아 두 번 읽힐 때 생기고 낡았는지는 stable_t_ns로 본다. 확정값이 바뀔 때 사건 objective_dist를 낸다. '
        'perception.quest_marker가 있어야 한다 (marker_dist())',
    'perception.combat':
        '{"checks": [{"rect": 사각형, "ranges": [[[h, s, v], [h, s, v]], ...] 색 범위 목록(합집합), "gt": 0..1}, ...] 1개 이상, 모두 참이어야 원신호 참, '
        '"on_frames"?: 기본 3, "off_frames"?: 기본 10, '
        '"banner"?: {"ref_size": [폭, 높이], "search_px": ref_size 안의 [x0, y0, x1, y1], "hostile_template": 그림 경로, "combat_template": 그림 경로, '
        '"match_min": 0 초과 1 이하, "margin": 0..1, "hostile_max_frac": 0 초과 1 이하}(절이 있으면 모두 필수, perception.combat에만 둔다)} '
        '있으면 지각이 신호 combat(히스테리시스)·combat_frac(첫 check의 비율)를 낸다 (combat_hud()). '
        'banner가 있으면 ref_size 회색조의 search_px 영역에서 두 템플릿의 TM_CCOEFF_NORMED 최댓값을 구해, 높은 쪽이 match_min 이상이고 '
        '다른 쪽과 차가 margin 이상일 때만 띠 글자를 읽은 것으로 친다. hostile은 첫 check 비율이 hostile_max_frac 미만일 때만 인정하고, '
        '그 프레임은 off_frames를 기다리지 않고 combat=False(on 카운트 0)이며 이어지는 흐린 띠의 못 읽은 프레임도 False로 둔다(combat 읽음·진한 띠·띠 없음에서 풀림). '
        '신호 area_hostile(hostile 인정·붙잡음 True, combat 읽음 False, 그 밖 None)도 낸다. 템플릿 상대 경로는 카드 폴더 기준이고 읽지 못하면 조립이 ValueError로 실패한다',
    'perception.prompt_cue':
        '{"template": 상호작용 안내 키 상자 그림, "rect": 찾을 영역, "gt"?: 0..1 기본 0.7, "ref_width"?: 기본 1280, '
        '"deny_ranges"?: HSV 범위 목록, "deny_gt"?: 0..1 기본 0.1} '
        '회색조 TM_CCOEFF_NORMED 최댓값이 gt보다 크면 신호 prompt_cue가 참, prompt_cue_score는 그 값이다 (prompt_cue()). '
        '맞춘 자리 상자 화소 가운데 deny_ranges 색 비율(prompt_cue_deny)이 deny_gt보다 크면 prompt_cue는 거짓이다. '
        '글자를 읽지 않으니 어떤 안내인지는 모른다. 누를지는 mission.prompt.cue_m이 정한다',
    'perception.talk_cue':
        'perception.prompt_cue와 같은 꼴. 대사가 이어지는 동안의 HUD 안내(사이버펑크 Skip Ahead [Y])를 찾아 신호 talk_cue·talk_cue_score·'
        'talk_cue_deny를 낸다 (talk_cue()). mission.talk_hold가 유지를 이어 가는 근거로 쓴다(시작하지는 않는다)',
    'perception.talk_sub':
        'perception.combat과 같은 꼴(checks·on_frames·off_frames). 대사 자막 띠의 색(사이버펑크: 빨간 화자 이름과 청록 글자)으로 신호 talk_sub·'
        'talk_sub_frac을 낸다 (talk_sub()). mission.talk_hold가 유지를 이어 가는 근거로 쓴다(시작하지는 않는다)',
    'perception.hp_bar':
        'perception.combat과 같은 꼴. 체력이 닳았을 때만 뜨는 체력 막대의 색(사이버펑크: 왼쪽 위 빨강)으로 신호 hp_bar·hp_bar_frac을 낸다 '
        '(hp_bar()). mission.damage가 막대가 새로 뜬 것(거짓에서 참)을 피해 근거로 쓴다',
    'perception.hp_number':
        '{"rect": 비율 사각형, "template": 숫자 템플릿 띠(0..9, 9 px씩, \'1\'은 왼쪽 5 px), "max_hp": 정수, "ref_width"?: 기본 1280, '
        '"level"?: 0..1 기본 0.6, "match_min"?: 0..1 기본 0.75, "tol"?: 기본 3, "stale_reads"?: 기본 20} 체력 숫자(사이버펑크: 체력 막대 오른쪽 빨간 숫자)를 '
        '숫자 템플릿으로 읽어 신호 hp_read(이번 읽기)·hp(연달아 두 번 tol 안이면 확정, stale_reads번 확정 못 하면 None)·hp_frac(hp/max_hp)을 낸다 '
        '(hp_number()). mission.retreat.heal이 회복 문턱으로 쓴다',
    'perception.stance':
        '{"rect": 비율 사각형, "stand_h": [최소, 최대], "crouch_h": [최소, 최대](crouch_h 최대 < stand_h 최소), "ref_width"?: 기본 1280, "red_min"?: 0..255 기본 140, '
        '"max_w"?: 기본 20, "confirm"?: 정수 기본 2, "stale_reads"?: 정수 기본 10} 자세 아이콘(사이버펑크: 오른쪽 아래 빨간 사람)의 가장 큰 빨간 성분 높이로 '
        '신호 stance_read(stand|crouch|None)·stance(같은 읽기 confirm번이면 확정, stale_reads번 어긋나면 None)를 낸다(stance()). mission.stealth가 웅크리기 탭을 가른다',
    'perception.hit_direction':
        '{"edge_r": [안, 밖], "ring_r": [안, 밖](edge_r을 품는다), "window_r": [안, 밖](ring_r을 품는다), "center"?: 비율 [x, y](0 초과 1 미만) 기본 [0.5, 0.5], '
        '"ref_width"?: 기본 1280, "red_min"?: 0..255 기본 150, "red_over"?: 0..255 기본 80, "bin_deg"?: 360을 나누는 정수 기본 5, "edge_min"?: 기본 8, '
        '"conc"?: 0..1 기본 0.8, "min_bins"?: 정수 기본 4, "min_px"?: 기본 60} 조준선 둘레 피격 방향 호(사이버펑크: 화면 중심 둘레 빨간 호)를 bin_deg도 칸마다 세어 '
        '안쪽 가장자리(edge_r)가 밝고 빨강이 ring_r에 몰린 칸이 min_bins 이상 이어진 가장 큰 덩어리의 방향으로 신호 hit_direction_deg(정면 0, 시계 방향 +, -180..180, '
        '없으면 None)를 낸다(hit_direction()). 반지름·개수는 ref_width 폭 기준',
    'perception.ammo':
        '{"template": 숫자 템플릿 띠(0..9, 12x19 px씩), "rect"?: 비율 사각형 기본 screen.hud_rois.ammo, "ref_width"?: 기본 1280, "cyan"?: [G 하한, B 하한, G-R 하한] 기본 [110, 110, 40], '
        '"glyph_h"?: [최소, 최대] 기본 [14, 26], "glyph_w"?: [최소, 최대] 기본 [3, 18], "match_min"?: 0..1 기본 0.7, "margin"?: 0..1 기본 0.02, "low_total"?: 정수 기본 10, '
        '"red_template": 빨간 숫자 템플릿 띠(같은 꼴, 필수), "red"?:[R 하한, R-G 하한, R-B 하한](초과) 기본 [170, 100, 90], '
        '"red_glyph_h"?: [최소, 최대] 기본 [11, 24], "red_glyph_w"?: [최소, 최대] 기본 [3, 16], "red_margin"?: 0..1 기본 0.04, '
        '"red_gap"?: 청록 끝과 첫 빨간 숫자 사이 상한 px 정수 기본 20, "red_inner"?: 빨간 숫자 사이 상한 px 정수 기본 8} '
        '탄약 HUD(사이버펑크 오른쪽 아래: 청록 세 자리 탄창, 두 자루면 왼 | 오른 두 묶음, 그 오른쪽 빨간 네 자리 예비)를 숫자 템플릿으로 읽어 신호 ammo_mag(두 자루면 합)·ammo_reserve(빨간 예비)·'
        'ammo_empty(둘 다 0)·ammo_low(합 <= low_total)·ammo_mag_left·ammo_mag_right(두 자루 꼴만)를 낸다 '
        '(ammo()). 못 읽으면(빨간 예비만 못 읽어도) 여섯 다 None. 한 자루 꼴의 탄창 0·예비 0도 여섯 다 None(숨은 다른 자루의 탄을 알 수 없어 빈 총으로 확정하지 않는다). '
        'mission.combat이 빈 총이면 쏘지 않는 근거로 쓴다',
    'perception.prompts':
        '{"rect": 비율 사각형, "templates": {안내 이름: 빨강 마스크 그림(0/255, ref_width 폭 기준 크기) 또는 그 목록(모두 맞아야 일치)}, '
        '"signals": {"in_vehicle": {"true": [안내 이름], "false": [안내 이름]}, "weapon_drawn": {같은 꼴}}(목록은 templates의 이름, 비어 있지 않고 겹치지 않는다), '
        '"ref_width"?: 기본 1280, "red"?: [R 하한, R-G 하한, R-B 하한](셋 다 초과) 기본 [130, 60, 50], "min_pixels"?: 1 이상 정수 기본 80, "match_min"?: 0 초과 1 미만 기본 0.9} '
        '키 안내 목록(사이버펑크 오른쪽 아래 빨간 글자 줄)을 템플릿으로 읽어 신호 in_vehicle·weapon_drawn을 낸다(prompt_hud()). 일치한 안내가 true 쪽에만 '
        '있으면 True, false 쪽에만 있으면 False, 양쪽 다거나 없으면 None. 지각만 하며 입력을 내지 않는다',
    'perception.weapon':
        '{"rect": 비율 사각형, "templates": [{"name": 신호에 낼 이름, "class": pistol|smg|rifle|shotgun|sniper|melee, "template": 빨강 마스크 그림(0/255, 영역보다 크지 않다)}] 1개 이상, '
        '"ref_width"?: 기본 1280, "red"?: [R 하한, R-G 하한, R-B 하한](셋 다 초과) 기본 [130, 60, 50], "min_pixels"?: 정수 기본 150, "match_min"?: 0..1 기본 0.65, "margin"?: 0..1 기본 0.15} '
        '무기 HUD(사이버펑크 오른쪽 아래 빨간 무기 윤곽 아이콘+이름)를 템플릿으로 읽어 신호 weapon_name·weapon_class·weapon_slot(늘 None, HUD에 슬롯 번호가 없다)을 낸다 '
        '(weapon_hud()). 일치가 없으면 weapon_name은 None이고 weapon_class는 perception.ammo가 있고 탄약 HUD가 읽히면 \'unknown\', 아니면 None. 지각만 하며 입력을 내지 않는다',
    'perception.burn_cue':
        'perception.prompt_cue와 같은 꼴. 화상 상태 아이콘(사이버펑크: 체력 막대 오른쪽 청록 불꽃)을 찾아 신호 burn_cue·burn_cue_score·'
        'burn_cue_deny를 낸다 (burn_cue()). mission.damage가 피해 근거로 쓴다',
    'perception.enemy_marker':
        '{"ranges": [[[h, s, v], [h, s, v]], ...] 색 범위 목록(합집합, 1개 이상), "w_px": [최소, 최대] 해골 성분 너비, "h_px": [최소, 최대] 높이'
        '(ref_width 폭 기준 px), "hfov_deg": 0 초과 180 미만(핀홀 가로 시야각), "ref_width"?: 기본 1280, "aspect"?: [최소, 최대] w/h 기본 [0.5, 1.5], '
        '"fill"?: [최소, 최대] 0..1 기본 [0.6, 1.0](넓이/외접사각형), "aim_dy"?: -0.5..0.5 기본 0(조준점 = 해골 중심 y + aim_dy*H), '
        '"exclude"?: 사각형 목록 기본 [](HUD), "chevron"?: {"w_px": [최소, 최대], "h_px": [최소, 최대], "dx_px": 해골 중심과의 x 차 상한, '
        '"dy_px": [최소, 최대] 성분 중심 y 차(아래쪽)} 있으면 해골 아래에 이 갈매기표 성분이 있어야 해골로 센다, '
        '"cover"?: {"w_px": [최소, 최대], "h_px": [최소, 최대], "fill": [최소, 최대], "aspect": [최소, 최대]} 있으면 해골로 받지 않은 성분 중 '
        '이 크기·채움·가로세로비인 것(갈매기표 없는 마름모, 엄폐물 뒤 적)을 신호 enemy_cover·enemy_cover_yaw로 낸다(발사 근거가 아니다), '
        '"lone_chevron"?: {"w_px", "h_px", "fill", "aspect": [최소, 최대], "region": 비율 사각형(중심), "ring_px": 고리 폭, "ring_max": 0 초과 1 이하, '
        '"loose_ranges": 고리 검사용 HSV 범위 목록, "aim_dy_px": 조준점 아래 px} 있으면 해골에 딸리지 않은 고립 갈매기표를 신호 enemy_chevron·'
        'enemy_chevron_x·_y·_w·_h·_ring·_yaw·_pitch로 낸다(engage_chevron만 쓴다), '
        '"crosshair"?: {"tick_half_px": 가로 눈금 줄 |dy| 상한, "tick_dx_px": [최소, 최대] 눈금 칸 |dx|, "min_px": 색으로 볼 한 줄 화소 수, '
        '"mark_d_px": [최소, 최대] 명중 X 대각선 거리, "mark_min": 대각선 하나의 빨강 화소 하한(정수), "mark_quads": 1..4 정수, '
        '"red": [R 하한, R-G 하한, R-B 하한], "cyan": [G 하한, B 하한, G-R 하한, |G-B| 상한]}(거리는 ref_width 폭 기준 px) 있으면 조준선 색과 '
        '명중 X 표시를 신호 reticle_state·hit_confirm으로 낸다(mission_combat의 청록 문과 MissionMonitor의 aim_good_ns만 쓴다)} '
        '있으면 지각이 신호 enemy_seen·enemy_count·enemy_x·enemy_y·enemy_yaw·enemy_pitch를 낸다 (enemy_marker()). '
        '채널마다 lo <= hi, 색상은 돌아 넘지 않는다',
}


@dataclass(frozen=True)
class Observation:
    """빠른 지각이 프레임 한 장에서 읽은 것.

    state      게임 카드의 상태 이름 또는 'unknown'.
    confidence 0..1.
    signals    숫자·불리언·문자열 신호. 약속된 이름:
               motion(0..1 화면 변화), dark(0..1), letterbox(bool),
               objective_close(bool, 카드 perception.quest_marker.ring.near가 참일 때만. 가까울 때만 뜨는 목표 아이콘),
               route_visible(bool, 카드에 perception.minimap_route가 있을 때만. 미니맵에서 경로를 찾았다),
               route_bearing(도, 왼쪽 음수. 경로가 안 보이면 0.0), route_remaining(0..1), prompt(str),
               route_arrow(bool, route_visible과 같은 조건. 미니맵에서 플레이어 화살표를 찾았다 = 미니맵 HUD가 보인다),
               route_branches(list[도], 카드에 branch_ring_px가 있을 때만. 첫 원소가 route_bearing, 안 보이면 []),
               objective_floor('up'|'down'|'same'|'unknown', 카드에 minimap_route.floor가 있을 때만. 미니맵 목표 아이콘 위(아래)의 갈매기표로 읽은 목표 층. 최근 window개 읽기 다수결)·objective_floor_raw(같은 값의 한 프레임 읽기). 신호만 낸다(행동 연결 없음),
               route_thumb(str, 카드에 minimap_route.stall이 있을 때만. 미니맵 16x16 4비트 축소 그림, 16진 256자. 경로가 안 보여도 낸다),
               threat_icon_bearing_deg(도, 정면 0·오른쪽 +, 아이콘이 없으면 None)·threat_icon_dist(미니맵 ROI px, 없으면 None)  카드에
               perception.minimap_route.threat가 있을 때만. 미니맵의 위협 아이콘 중 가까운 것. follow_minimap_route가 앞쪽 front_deg 안 hold_px 안이면 멈춰 서서 아이콘을 향한다,
               threat_alert_bearing_deg·threat_alert_dist(같은 꼴. 빨간 경보 표시 중 가까운 것, 없으면 None)  카드에 minimap_route.threat.alert가 있을 때만. follow_minimap_route가 threat.watch가 있을 때 지켜보기의 대상으로 읽는다,
               near_wall(0..1, 1이 바로 앞), prompt_on(bool, 안내 상자가 떠 있다),
               door_seen(bool), door_bearing(도, 정면 0·왼쪽 음수), door_width(0..1 화면 폭 비율),
               marker_seen(bool, 카드에 perception.quest_marker가 있을 때만. 목표 마커가 보인다),
               marker_x·marker_y(0..1, 마커가 없으면 -1.0), marker_bearing(도, 오른쪽 양수, 없으면 0.0),
               marker_edge('none'|'left'|'right'|'behind'),
               combat(bool, 카드에 perception.combat이 있을 때만. 연달아 on_frames장 참이면 True, off_frames장 거짓이면 False.
               banner 절이 있으면 띠 글자가 hostile로 읽힌 프레임은 바로 False),
               combat_frac(0..1, 첫 check의 색 비율),
               area_hostile(bool|None, 카드에 perception.combat.banner가 있을 때만. 띠 글자 hostile을 인정한 프레임과 이어서 같은 흐린 띠의
               글자를 놓친 프레임은 True, combat을 읽으면 False, 그 밖은 None),
               enemy_seen(bool)·enemy_count(int)·enemy_x·enemy_y(0..1 해골 중심, 없으면 -1.0)·enemy_yaw·enemy_pitch(도, 오른쪽·아래 양수,
               없으면 0.0)  카드에 perception.enemy_marker가 있을 때만. 조준점이 화면 중심에 가장 가까운 해골이 대상이다,
               enemy_cover(bool)·enemy_cover_yaw(도, 오른쪽 양수, 없으면 0.0)  카드에 perception.enemy_marker.cover가 있을 때만.
               갈매기표 없는 마름모(엄폐물 뒤 적)가 보인다. 돌기에만 쓰고 발사 근거로 쓰지 않는다,
               enemy_chevron(bool)·enemy_chevron_x·_y(0..1, 없으면 -1.0)·_w·_h(int px)·_ring(0..1)·_yaw·_pitch(조준점 도)
               카드에 perception.enemy_marker.lone_chevron이 있을 때만. 해골에 딸리지 않은 고립 갈매기표(engage_chevron만 쓴다),
               reticle_state('red'|'cyan'|'unknown', 조준선 색: 적대 대상 위 빨강)·hit_confirm(bool, 명중 X 표시)  카드에
               perception.enemy_marker.crosshair가 있을 때만. 청록이면 쏘지 않는 문(mission_combat)에만 쓰고 발사 근거로 쓰지 않는다,
               prompt_cue(bool)·prompt_cue_score(0..1)·prompt_cue_deny(0..1, 키 상자의 거를 색 비율)·prompt_cue_x(맞춘 자리 왼쪽 끝 x 비율, 없으면 -1.0)  카드에 perception.prompt_cue가
               있을 때만. 거를 색이 아닌 상호작용 안내 키 상자가 보인다,
               talk_cue(bool)·talk_cue_score·talk_cue_deny·talk_cue_x  카드에 perception.talk_cue가 있을 때만. 대사 중 HUD 안내가 보인다,
               talk_sub(bool, 히스테리시스)·talk_sub_frac  카드에 perception.talk_sub가 있을 때만. 대사 자막이 떠 있다,
               hp_bar(bool, 히스테리시스)·hp_bar_frac  카드에 perception.hp_bar가 있을 때만. 체력 막대가 떠 있다(체력이 닳았다),
               burn_cue(bool)·burn_cue_score·burn_cue_deny  카드에 perception.burn_cue가 있을 때만. 화상 아이콘이 보인다,
               hp_read(int|None, 이번 프레임 읽기)·hp(int|None, 확정 체력)·hp_frac(hp/max_hp|None)  카드에 perception.hp_number가 있을 때만,
               stance_read·stance('stand'|'crouch'|None, 자세 아이콘)  카드에 perception.stance가 있을 때만,
               hit_direction_deg(float|None, 피격 방향 호. 정면 0, 시계 방향 +, -180..180)  카드에 perception.hit_direction이 있을 때만,
               ammo_mag(int|None, 탄창. 두 자루면 합)·ammo_reserve(int|None, 빨간 예비)·ammo_empty(bool|None, 둘 다 0)·ammo_low(bool|None, 합 <= low_total)·
               ammo_mag_left·ammo_mag_right(int|None, 두 자루 꼴의 각 탄창. 한 자루면 None. 못 읽으면 여섯 다 None)  카드에 perception.ammo가 있을 때만,
               in_vehicle·weapon_drawn(bool|None, 오른쪽 아래 키 안내 목록으로 본 탈것 탑승·무기 꺼냄. 안내가 없거나 서로 어긋나면 None)
               카드에 perception.prompts가 있을 때만,
               gadget_ready(True|None, 전투 장비 칸이 청록)  카드에 perception.skill이 있을 때만,
               weapon_name(str|None, 일치한 무기 템플릿 이름)·weapon_class('pistol'|'smg'|'rifle'|'shotgun'|'sniper'|'melee'|'unknown'|None,
               'unknown'은 일치 없이 탄약 HUD만 읽힐 때)·weapon_slot(늘 None)  카드에 perception.weapon이 있을 때만,
               self_motion(0..1, 카드에 perception.motion_roi가 있을 때만. 미니맵·HUD 같은 가림 영역을 뺀
               화면 변화다. 막힘·부딪힘·진행 판정은 이 값이 있으면 motion보다 먼저 쓴다).
    landmarks  {kind: {'u','v','area','width'}}. 화면에서 찾은 색 단서. u는 오른쪽이 +, v는 아래가 +(-1..1),
               area·width는 화면 대비 비율. 카드에 perception.landmarks가 있을 때만 있다.
    """
    t_ns: int
    frame_id: int
    state: str
    confidence: float
    signals: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Belief:
    """월드모델이 지금 어떤 상태라고 믿는가. version은 상태가 바뀔 때마다 1씩 오른다."""
    state: str
    state_class: str
    since_ns: int
    version: int
    confidence: float

    def held_ms(self, now_ns: int) -> float:
        return (now_ns - self.since_ns) / 1e6


INITIAL_BELIEF = Belief(UNKNOWN_STATE, 'unknown', 0, 0, 0.0)


@dataclass(frozen=True)
class Pose:
    """추정한 자세. 게임의 좌표가 아니라 에이전트가 자기 입력과 화면으로 추정한 값이다.

    좌표 규약: 원점은 추정을 시작한 곳, +z는 그때 바라본 쪽, +x는 그 오른쪽. 단위는 미터(걷는 속도로 환산).
    yaw는 도, 처음 바라본 쪽이 0이고 오른쪽으로 돌면 커진다(감지 않는다). 앞 방향은 (sin yaw, cos yaw).
    move_yaw는 마지막으로 실제로 움직인 방향(도), 움직인 적이 없으면 None.
    fix_ns는 위치를 마지막으로 바깥 근거(돌아온 곳 확인 등)로 고친 시각. 고친 적이 없으면 0.
    """
    t_ns: int
    x: float
    z: float
    yaw: float
    move_yaw: Optional[float] = None
    fix_ns: int = 0


# ---------------------------------------------------------------- BT

class Status(Enum):
    SUCCESS = 'success'
    FAILURE = 'failure'
    RUNNING = 'running'


# ---------------------------------------------------------------- 블랙보드

class Blackboard:
    """구성요소가 최신 값을 주고받는 칸. 스레드 안전하다. 값은 통째로 바꿔 넣는다.

    약속된 키:
      obs            Observation   빠른 지각이 쓴다
      belief         Belief        월드모델이 쓴다
      frame_age_ms   float         런타임이 틱마다 쓴다
      plan           dict | None   검증을 통과한 SLM 계획 {'version', 'belief_version', 'subtrees': [...]}
      objective      dict | None   현재 목표 {'type', 'params', 'text'}
      probe          dict | None   탐침 감독이 고른 탐침 {'kind', 'place', 'budget_ms'}
      mode           str           'progress' | 'probe'
      blocked        bool          이동 키를 누르는데 화면이 안 변한다(앞이 막힘). 탐색이 방향을 바꾼다
      pose           Pose | None   추정한 자세. 게임 카드에 map이 있을 때 런타임이 틱마다 쓴다
      goal           dict | None   세션의 목표 {'type': ...}. 루트가 이것으로 과제 가지를 고른다
      goal_done      dict | None   끝낸 목표 {'type', 'ok', 't_ns'}
      pitch_units    int           set_pitch가 지금까지 보낸 세로 시점 이동의 합(마우스 단위, 아래가 양수)
      text           dict          느린 지각이 읽은 글자 {영역: {'text', 'raw', 't_ns'}}
      objective_dist dict          목표 마커 아래 거리 글자 {'m': int|None 이번 읽기, 'raw', 'valid', 't_ns', 'stable_m': int|None 같은 값이
                                   연달아 두 번 읽힌 확정값, 'stable_t_ns': 확정한 프레임 시각, 'reads'}. 카드에 perception.marker_dist가 있을 때
                                   느린 지각이 쓴다(읽는 쪽이 stable_t_ns로 나이를 본다)
      route_bias     dict | None   미니맵 갈래 고르기 편향 {'deg': 유한한 수(bool 아님, 관측 t_ns 프레임 기준 화면 각도, +오른쪽, 0 앞,
                                   180 뒤), 't_ns': 그 결정이 가리키는 프레임의 observation.t_ns(같은 시계), 'until_ns': 수, 'src': str,
                                   'id': None 아닌 해시 가능한 값}. id마다 한 번만 소비된다(다시 쓰려면 새 id). 생산자: mission DistBias(src 'dist',
                                   id 'dist:<n>', 다른 src의 유효한 편향은 덮어쓰지 않는다). 소비자: route 잎(40도 안의 갈래를 고른다)
                                   'mode': 'heading'이 더해진 변형: 생산자 mission LoopHeading(src 'loop_heading', id 'heading:<n>', 유효한 다른
                                   편향도 덮어쓴다). deg는 관측 t_ns 프레임 기준 화면 각도(+오른쪽, 180 뒤). route 잎은 until_ns·새 id·halt까지
                                   미니맵 선을 무시하고 그 쪽으로 걷고, t_ns 뒤에 시점 회전이 있었으면(last_look_ns >= t_ns) 받지 않는다
      route_end      dict | None   route 잎이 "앞 갈래가 사라져 뒷 갈래로 바꾼다"고 정할 때마다 쓴다 {'t_ns': int, 'n': 단조 증가 횟수}.
                                   LoopHeading이 읽어 같은 거리에서 되풀이되는 끝(고리)을 센다
      route_bias_ack dict | None   route 잎이 편향(갈래·heading 모두)을 다룰 때마다 쓴다 {'id', 'applied': bool, 'reason': str, 't_ns': 잎의 now_ns}.
                                   잎이 멈춰 있으면 다루지 않아 ack가 없다(다시 켜지면 다루고 until이 지났으면 expired). LoopHeading이 읽는다
      route_heading_end dict | None route 잎이 heading을 끝낼 때마다(halt 포함) 쓴다 {'id', 'reason': until|new_bias|halted|released|lost,
                                   'ms': 시작부터 걸린 시간, 't_ns': 잎의 now_ns}. bt/route_heading_end와 같은 값. LoopHeading이 읽는다
      route_scan_active bool | None route 잎(follow_minimap_route)이 벽 훑기(R9) 세션을 열 때 True, 끝낼 때 False로 쓴다(bt/route_scan_start부터 bt/route_scan_end까지)
      route_scan_until_ns int | None 세션 시작 관측 t_ns + scan.max_ms. 끝나면 None. 잎이 멈춰 있어 True가 낡게 남아도 읽는 쪽이 이 시각으로 무시할 수 있다
      target         dict | None   SLM이 답한 대상의 방향 {'target', 'where', 't_ns'}
      target_doubt   dict | None   그 답을 믿지 않는 기간 {'objective', 'fails', 'until_ns'}. doubt_target이 쓴다
      view           dict | None   깊이 지각이 쓰는 최신 깊이 {'t_ns', 'frame_id', 'strips': [float × 16], 'grid': [[float × 16] × 9], 'hfov_deg'}.
                                   strips[k]는 왼쪽부터 k번째 세로 띠에서 가장 먼 곳의 점수(0..1, 클수록 멀다).
                                   grid[r][c]는 위에서 r행·왼쪽에서 c열 칸의 상대 역깊이(약 1이면 발밑 앞 바닥, 클수록 가깝다, 0에 가까우면 멀다)
      front_blocked  bool | None   앞이 막혔다. grid 가운데 행(9행 중 4행)의 가운데 열(16열 중 6~9열) 최댓값 >= 0.6이면 True.
                                   깊이 지각(DepthPerception)이 view와 함께 한 번에 쓴다. 읽는 쪽은 depth.depth_cues(snap, now_ns)로 view.t_ns 나이를 본다(낡으면 None)
      side_open_left float | None  왼쪽이 트인 정도 0..1(같은 행 바깥 4열 중앙값 m의 1 - m, 클수록 트였다). 생산자·읽는 법은 front_blocked와 같다
      side_open_right float | None 오른쪽(12~15열)이 트인 정도 0..1. 정의는 side_open_left와 같다
      cover_bearing_deg float | None 가장 가까운 낮은 엄폐 덩어리의 중심 방향(도). 프레임 때 정면 기준 0 = 앞, 시계 방향 +, -180..180.
                                   덩어리(depth.cover_blobs, 9행 grid 기준)는 5행 값 d가 0.6..1.8이고 2행이 0.6 * d 이하(위가 훨씬 멀다)이며 6행이 1.25 * d 이하이거나 1.8 초과인 열이 4열(16열 기준) 이상 이어진 것이다.
                                   생산자는 DepthPerception(view와 같은 bb.update). 읽는 쪽은 depth.cover_cues(snap, now_ns, yaw_deg)로 나이를 보고(깊이가 없거나 낡으면 None),
                                   yaw_deg를 주면 depth_yaw_deg 뒤에 돈 만큼 고친다. 마우스 회전으로 센 world yaw 칸에 5초 기억하므로(yaw 어긋남 실측: 8초 창 p75 20도·p90 38도, 4초 창 p75 10도·p90 19도) 뒤쪽 반원은 최근에 돌아본 적이 있어야 채워진다.
                                   칸의 나이는 읽는 쪽 now가 아니라 깊이 프레임 시각부터 재므로, view 신선도 1초와 겹쳐 읽는 쪽이 보는 칸은 최대 약 6초(5초 + 1초) 묵은 것일 수 있다.
                                   기억한 칸은 그걸 본 뒤 이동 키를 합쳐 2초 넘게 누르면 낡은 것으로 본다. 카드에 controls.look.units_per_degree가 없으면 기억 없이 지금 프레임만 본다
      cover_dist_rel float | None  그 덩어리까지의 상대 거리 1 / d(d는 덩어리 열들의 5행 값 중앙값). 1.0쯤이 발밑 앞 바닥 기준이고 작을수록(0 쪽) 가깝다. 생산자·읽는 법은 cover_bearing_deg와 같다
      at_cover       bool | None   지금 낮은 엄폐 뒤에서 위협 쪽을 보는가. 0.75 <= d <= 1.15(더 크면 바짝 붙은 사람·손)인 덩어리가 가운데 열(16열 중 6~9열)에 한 열이라도 걸치지 않으면 위협을 몰라도 False,
                                   걸치는데 위협 방위를 모르면 None, |위협 방위| <= 45도면 True, 아니면 False. True는 앞선 세 걸음(1.5초 안) 중 두 걸음에도 그런 덩어리가 있어야 하고 아니면 None. 계산이 틀려도 None이다.
                                   위협 방위는 depth.threat_bearing(obs 신호: 해골, 갈매기표, 엄폐 마름모, 피격 호 순)이고 yaw가 있으면 world yaw로 3초 기억한다.
                                   생산자는 DepthPerception(view와 같은 bb.update). 읽는 쪽은 depth.cover_cues(snap, now_ns, yaw_deg)로 view 나이를 본다(낡으면 None, yaw 보정으로 다시 계산하지 않는다)
      retreat_open_deg float | None 뒤쪽 반원(|방향| >= 90도)에서 가장 트인 방향(도, 기준·부호는 cover_bearing_deg와 같다). 기억이 없으면 None(yaw가 없으면 늘 None). 생산자·읽는 법은 cover_bearing_deg와 같다
      retreat_open   float | None  그 후퇴 방향 칸의 트임 0..1(소수 셋째 자리, retreat_open_deg와 함께 None). 뒤쪽이 다 막혀도 방향은 가장 트인 쪽으로 나오지만 이 값이 낮다.
                                   눈으로 본 결과 0.4 이하는 모두 벽이나 차였다. 방향이 아니라 yaw 보정으로 옮기지 않는다
      depth_yaw_deg float | None  view 프레임 때 몸 yaw(마우스 회전 합 / 도당 단위, 시계 방향 +, 한계 없음). yaw를 못 얻으면 None. cover_cues가 방향 보정에 쓴다
      motion_stalled bool | None   True면 이동 키를 약 1초(0.8~1.4초 앞 표본부터) 누르고 시점 회전이 없는데 미니맵이 안 흐른다, False면 흐른다, None이면 모름
                                   (키·표본 부족, 회전, 암전). 생산자는 DepthPerception(motion.MotionTracker, view와 같은 bb.update). 카드에 perception.minimap_route와
                                   controls.look.units_per_degree가 없거나 obs.state가 'gameplay'가 아니면 None. 읽는 쪽은 depth.motion_cues(snap, now_ns, yaw_deg)로 view 나이를 본다
      stalled_ms     int | None    motion_stalled가 True로 이어진 ms(첫 기준 표본부터). False면 0, None이면 None. 생산자·읽는 법은 motion_stalled와 같다
      came_from_bearing_deg float | None 최근 8초 안에 이동 키로 걸어온 쪽의 지금 방위(도, 정면 0, 시계 방향 +, -180..180). 정체한 구간은 세지 않는다.
                                   걸은 양이 모자라거나 오락가락했으면 None. 생산자는 motion_stalled와 같고, motion_cues에 yaw_deg를 주면 depth_yaw_deg 뒤에 돈 만큼 고친다
      threat_dist_m  float | None  지금 표적 표시(obs의 enemy_seen이면 해골 점, 아니면 enemy_chevron이면 갈매기표 점. enemy_cover는 y가 없어 안 쓴다)가
                                   가리키는 표적까지의 대략 거리(m, 40에서 자른다). 표시 한 칸 아래 grid 값 g로 2.0 / g다. g < 0.03, obs.state가 'gameplay'가 아님,
                                   obs와 깊이 프레임 시각 차 500 ms 초과, 그 사이 yaw 15도 초과 회전, 회전 보정 뒤 화면 밖,
                                   obs가 yaw 기록의 맨 앞보다 150 ms 넘게 앞섬(yaw가 있을 때), obs가 프레임보다 새것인데 지금 yaw를 못 읽음이면 None.
                                   생산자는 DepthPerception(view와 같은 bb.update). 읽는 쪽은 depth.threat_cues(snap, now_ns)로 view 나이를 본다(낡으면 None)
      threat_dist_band str | None  그 거리의 구간 'near'(5 m 안)|'mid'(5~25 m)|'far'(25 m 넘음). threat_dist_m과 함께 None. 생산자·읽는 법은 threat_dist_m과 같다.
                                   눈 라벨(R13)에서 far 표본은 1장뿐이라 far는 믿기 어렵다
      place_vec      dict | None   장면 서술자 {'t_ns', 'frame_id', 'vec': float32 (D,)}. 지각 스레드가 쓰고 MapMonitor가 읽는다
      cues           dict          {kind: {'t_ns','x','z','dist','heading','u','v','area'}} 마지막으로 확정된 표지 관측.
                                   표지 감시자가 쓰고 접근 잎이 읽는다(읽는 쪽이 t_ns로 나이를 본다)
    """

    def __init__(self, initial: Optional[Mapping[str, Any]] = None) -> None:
        self._lock = threading.Lock()
        self._data: dict[str, Any] = dict(initial or {})
        self._data.setdefault('belief', INITIAL_BELIEF)

    def get(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        with self._lock:
            self._data[key] = value

    def update(self, values: Mapping[str, Any]) -> None:
        with self._lock:
            self._data.update(values)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._data)


def resolve(snapshot: Mapping[str, Any], path: str, default: Any = None) -> Any:
    """'belief.state_class'나 'obs.signals.motion' 같은 점 경로로 값을 꺼낸다."""
    cur: Any = snapshot
    for part in path.split('.'):
        if isinstance(cur, Mapping):
            if part not in cur:
                return default
            cur = cur[part]
        elif hasattr(cur, part):
            cur = getattr(cur, part)
        else:
            return default
    return cur
