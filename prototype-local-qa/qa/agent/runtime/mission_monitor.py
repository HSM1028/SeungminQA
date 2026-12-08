"""미션 감시자. 퀘스트 추적 문구의 변화를 목표 사건으로, 전투 표시의 가장자리를 전투 사건으로 낸다.

카드에 mission.quest도 perception.combat도 없으면 update는 아무것도 하지 않는다. 틱 스레드에서만 부른다.
입력 형식이 이상하면(snap·글자 기록·신호 값) 그 부분을 무시하고 예외를 던지지 않는다.

퀘스트: snap['text'][roi] = {'text', 'raw', 't_ns'}(느린 지각이 쓴다). t_ns가 바뀐 기록만 '새 읽기'로 센다.
- 믿음 부류(snap['belief'].state_class)가 gameplay가 아니거나, 읽은 프레임이 지금 gameplay 믿음이 시작되기 전
  것이면(belief.since_ns > 읽기 t_ns) 그 읽기는 버리고(not_gameplay_reads) 연속 수를 끊는다. 메뉴·스플래시로 믿는
  동안의 글자 영역은 퀘스트 문구로 쓰지 않는다(main-live 16차 20261205-054241 258~487초에 분류기가 intro_splash로
  믿는 동안 'BL Withiblocide's pEOpIE ay' 같은 읽기가 목표 바뀜 여러 번으로 잡혔다). dialog·cutscene 동안의 바뀜은
  gameplay로 돌아온 뒤 잡힌다(늦어질 뿐 놓치지 않는다).
- 정규화: 소문자, 글자·숫자·공백만 남기고 공백은 하나로(str.isalnum이라 한글도 남는다). 정규화한 글자 수 < min_chars면
  무시한다(ignored_reads). 후보와 확정 상태는 건드리지 않는다.
- 편집거리 비율 = 레벤슈타인 거리 / 두 글자 중 긴 쪽 길이 (0이면 같음, 1이면 완전히 다름).
- 직전 후보와 비율 <= STABLE_JITTER(와 min_change 중 작은 값)면 연속 수 +1, 아니면 1로 새 후보. 연속 수가 stable_reads에
  닿고, 확정 글자가 없거나 확정 글자와 글자 묶음 어느 것과도 가깝지 않으면(_close: 공백을 센 비율과 공백을 뺀 비율 중 작은 쪽
  > min_change) 목표가 바뀐 것이다(한 번 튄 오독은 연속 수가 닿기 전에 끊긴다). 글자 묶음은 확정 뒤 연속 수가 닿았는데 같은
  목표로 본 글자 가운데 확정 글자와도 2 * min_change 안인 것(최근 FAMILY_KEEP개)이다. 확정 글자가 기준이라 묶음이 연쇄로
  멀리 번지지 않는다. 묶음을 두는 이유: 확정 글자 자체가 오독일 수 있다(39차 20261205-165235: 'griter the mall.'이 네 번 읽혀
  확정된 뒤 'enterthe mall.'은 확정 글자와 공백을 센 비율 0.27이라 7.5초에 목표가 바뀐 것으로 잡혔다. 공백을 빼면 0.23이다.
  'enterithe mall.'은 확정 글자와 0.27(공백을 빼면 0.31)이지만 먼저 묶음에 든 'enter the mall.'(0.20)과 0.07이다). 공백을 뺀 비율도 보는 이유:
  OCR이 'enterthe'·'enter the'처럼 띄어쓰기를 흔든다. 공백을 센 비율도 남기는 이유: 띄어쓰기는 맞고 글자만 틀린 오독은 공백을
  빼면 짧아져 비율이 커진다('mcet wlth plaeibe’s pcopie' 0.23 -> 0.27).
  연속 판정을 min_change보다 좁히는 이유: 밝은 배경에서 깨진 읽기들('meet wit i', 'meet wi a')은 서로 0.2쯤 달라
  0.25 문턱이면 같은 새 문구로 이어져 목표가 바뀐 것으로 잡혔다(main-live 11차 20261205-040056 382.8초).
- 잘린 문구: 연속 수가 닿은 글자가 확정 글자보다 짧고 확정 글자 안에 들어 있으면(부분 비율 <= STABLE_JITTER) 같은
  목표다(partial_reads). 퀘스트 칸의 앞이나 뒤가 빠진 읽기다(16차 528·675·700초 'placide’s people.'·'with placide’s
  people.'이, 12차 20261205-041231 474초 'meet with plac'이 'meet with placide’s people.'을 두 번씩 바꿨다).
  대가: 새 목표가 이전 목표의 부분 문자열이면('talk to jackie' <- 'talk to jackie optional') 바뀜을 놓친다.
  거꾸로 확정 글자가 새 글자 안에 들어 있고 확정 뒤 받아들인 읽기가 GROW_READS 안이면(확정 때
  잘려 읽혔다) 사건 없이 확정 글자만 긴 쪽으로 바꾼다(id·t_ns는 그대로). 이 검사는 같은 글자 판정(min_change)보다
  먼저 한다: 조금 잘린 확정('with placide’s people.')도 고쳐 두어야 반대쪽이 잘린 읽기('meet with plac')가 걸린다.
  GROW_READS가 지난 뒤면 바뀜으로 센다: 잘린 확정 뒤 그 글자를 품은 다음 목표('placide’s people.' -> 'follow
  placide’s people.', 'get in the car' -> 'get in the car with jackie')를 놓치지 않게.
- 깨진 읽기: 연속 수가 닿았고 읽기가 확정 글자보다 짧지 않은데(공백 뺀 길이로 비교) 앞 고정 비율(prefix_ratio: 공백을 센
  값과 뺀 값 중 작은 쪽)이 STABLE_JITTER보다 크고 min_change 이하면, 확정 글자가 읽기의 앞에서부터 깨진 채 들어 있는
  읽기로 보고 같은 목표로 둔다(garbled_reads). 사건을 내지 않고 글자 묶음에도 넣지 않는다. 44차 20261205-193144
  45.8~52.3초 확정 'enter the mall'의 퀘스트 칸이 약 5초 'enterthelmaglinny'·'enter thélmaliany'처럼 11번 깨져 읽혔다.
  읽기끼리는 0.1 안이라 연속 수를 채웠고 확정 글자와의 편집 비율은 0.31~0.50이라 51.4초에 목표가 바뀐 것으로(quest:2
  'Enterthelmalinny') 잡혔다가 다시 'enter the mall.'을 읽어 quest:3이 됐다(둘 다 오탐). 그 읽기들의 앞 고정 비율은
  0.17~0.25다(공백 센 값 0.21~0.36, 뺀 값 0.17~0.25). 앞 고정인 이유: 깨진 읽기는 확정 글자의 앞('enterthe')을 지키고
  뒤가 깨진다. 'talk to placide’s people.' -> 'meet with placide’s people.'처럼 뒤가 같은 진짜 바뀜은 앞이 달라(0.29, 공백을 뺀 값은 0.35)
  걸리지 않는다. 진짜 늘어난 다음 목표('placide’s people.' -> 'follow placide’s people.' 0.43, 'enter the mall' -> 'enter
  the mall and find' 0.0, 'get in the car' -> 'get in the car with jackie' 0.0)와 진짜 다른 목표('enter the mall' <->
  'talk to placide’s people' 0.71)도 걸리지 않는다. 봐 주는 것은 잠깐뿐이다: 규칙이 이어서 걸린 읽기 수(_garble_run)가
  GARBLE_READS(10, 2 Hz에서 5초쯤)를 넘는 읽기가 오면 규칙을 건너뛰어 바뀜으로 센다. 같은 목표로 판정되는 읽기(늘리기,
  같은 글자·묶음, 잘린 읽기)가 오거나 목표가 확정되면 이 수는 0으로 돌아간다. 대가: 앞이 같고 끝만 조금 다른 새 목표
  ('leave the bar' -> 'leave the building' 0.15, 'find dex' -> 'find delamain' 0.13처럼 앞 고정 비율이 0.1 초과 min_change
  이하)는 GARBLE_READS번 더 읽힐 때까지(약 5초) 늦게 잡힌다. 이전 목표를 품은 다음 목표가 확정 부분까지 OCR로 깨져 읽혀도
  덜 깨진 읽기가 연속 수를 채울 때까지 늦어진다. 깨진 읽기가 GARBLE_READS보다 오래 이어지면 다시 오탐이 날 수 있다. 상한이
  min_change를 따라가므로 카드의 min_change를 바꾸면 이 규칙의 폭도 바뀐다.
- 부분 비율 = 짧은 글자와 긴 글자의 어느 연속 부분 사이 편집거리의 최솟값 / 짧은 글자 길이.
- 바뀌면 이전 목표가 있을 때 objective_done(id, ok=True, ms) -> objective_start(id='quest:<n>', type='quest', text)
  -> progress(signal='objective', value=n) 순으로 src 'mission' 사건을 내고 bb.objective를 쓴다.
  사건 data 키는 agent.contracts.EVENT_DATA를 따른다(progress는 signal, value라 id는 value 자리의 n으로 대신한다).

전투: 카드에 perception.combat가 있으면 obs.signals['combat']의 상승에서 combat_start(frac=combat_frac), 하강에서
combat_end(ms=지속 ms)를 낸다. 전투 중에는 bb.combat_since_ns에 시작 시각을, 끝나면 None을 쓴다(전투 한 번을 가르는 값:
mission_retreat가 전투마다 무기 꺼내기·물러나기 수를 센다). 전투 중 bb.combat_seen_ns에는 적 표시를 마지막으로 본 시각(전투
시작 때는 시작 시각)을 쓴다. 적 표시는 해골(enemy_seen), 갈매기표 없는 마름모(enemy_cover, U2), 같은 자리에서 HOLD_CHEVRON_STREAK
관측 이어진 고립 갈매기표(enemy_chevron, bb.chevron_track.n, U3)다(12-05 Head U4a: 40차 20261205-181721 213~230초 갈매기표 교전
31발이 해골만 세는 유지 시각을 늘리지 못해 232.6초에 유지가 풀렸고, 234~255초 전투 중 경로 이동 41번 끝에 등 뒤에서 맞아 죽었다).
카드에 mission.retreat이 있고 적 표시를 못 본 채 hold_max_ms가 지나면 combat_hold_timeout(ms)을 한 번 낸다(다시 보면 다시 셀 수
있다). mission_retreat의 combat_on이 같은 값으로 전투 유지를 푼다. 전투 신호가 꺼지면 값을 비우므로 유지는 전투 밖으로 늘지 않는다.
전투 중 bb.combat_cover_ns에는 마름모를 마지막으로 본 시각을 따로 쓴다(본 적 없으면 None, 전투가 끝나면 None).
mission_retreat가 그 뒤 RETREAT_SEEN_MS 안에는 물러나지 않는다.
조준 확인(12-05 Head U5, 카드에 perception.enemy_marker.crosshair가 있을 때만 신호가 온다): 전투 중 조준선이 빨강(reticle_state 'red',
적대 대상 위)이거나 명중 X 표시(hit_confirm)가 보이면 bb.aim_good_ns에 그 시각을 쓴다(전투 시작·끝에 None, 믿음 부류가 gameplay가
아니면 쓰지 않는다). 이 값은 이제 자리 옮기기의 진척 시각으로만 쓰인다: mission_relocate가 이 시각 뒤 stall_ms가 지나면 자리를 옮기고,
mission_combat의 발사 문은 보지 않는다(청록이면 이 값과 상관없이 쏘지 않는다. 48차 불꽃 오인으로 유예가 늘어 청록에서 쐈다).
피격·갈매기표(12-05 Head U3, mission_combat의 engage_chevron이 쓴다. 카드에 combat_hud가 있을 때만): 유한한 확정 체력 신호 hp가
앞 값보다 카드 perception.hp_number.tol(읽기 흔들림, 없으면 3)을 넘게 낮아지면(둘 다 0 초과) bb.hit_ns에 그 시각을 쓴다(전투 신호가
True·False·없음 어느 때든 같다). 새 관측(frame_id가 바뀜)마다 고립 갈매기표(enemy_chevron)가 앞 관측의 자리에서 CHEVRON_TRACK_PX
(1280 기준) 안이면 bb.chevron_track {'frame_id', 'n', 'x', 'y'}의 n을 하나 올리고, 새 자리면 1, 없거나 전투 신호가 bool이 아니거나
enemy_chevron 신호가 없으면 0으로 쓴다(끊긴 관측을 건너 이어 세지 않는다).
체력 죽음(bb.hp_dead, mission_combat의 _hp_dead가 쓴다. 12-05 Head: 1차 죽음 가드는 카드 상태 dying·death): 확정 체력이 아니라 이
프레임 읽기 hp_read로 센다. 0 읽기는 HP_FALL_MS 안에 tol보다 큰 체력(확정이든 읽기든)이 있었을 때만(떨어지는 흐름) 0 구간을
시작하고, 0 읽기마다 구간 끝을 늘린다. 못 읽은 프레임(None, 안정기가 붙든 0 포함)은 늘리지도 끊지도 않고, 0보다 큰 읽기는 구간을
끊는다. 0 읽기 사이가 HP_GAP_MS보다 벌어지면 구간을 새로 시작한다. 같은 프레임(frame_id)은 한 번만 세고 시각은 프레임 시각
(obs.t_ns)이다. 구간의 첫 0 읽기와 마지막 0 읽기가 HP_DEAD_MS 넘게 벌어지면 죽음으로 보고, tol보다 큰 읽기(리스폰 등)가 올 때까지 유지한다
(죽는 화면의 작은 오독 하나로 풀리지 않게). 39차 291~300초 살아서 0·1·3·5·8 오독은 0 읽기가 이어지지 않아 죽음이 아니다.
탄약(12-05 Head U5 탄약, 카드에 perception.ammo가 있을 때만 신호 ammo_mag·ammo_reserve가 온다. 43차는 탄약이 빈 뒤에도 발사를 163발 눌렀다):
믿음 부류가 gameplay이고 두 값이 모두 int인 관측만 센다(못 읽은 None, gameplay 밖 읽기는 세지도 지우지도 않는다). 같은 (mag, reserve)가
AMMO_CONFIRM_READS 관측 잇따르면(같은 frame_id는 한 번만) bb.ammo_confirmed {'mag','reserve','t_ns'}로 확정한다(t_ns는 그 값으로 확정된 시각).
확정이 (0, 0)이면 bb.ammo_empty=True, 아니면 False. 확정이 mag 0·reserve > 0으로 새로 바뀌면 bb.ammo_reload_until_ns = 지금 +
AMMO_RELOAD_WAIT_MS(게임 자동 재장전을 기다린다), 확정 mag > 0이면 None. mission_combat이 ammo_empty·재장전 대기 동안 발사를 막고,
mission_relocate가 ammo_empty이면 조준선 빨강·발사를 진척으로 치지 않는다.
죽으면(믿음 부류가 dead[카드 상태 dying·death]이거나 체력 죽음 bb.hp_dead) 확정과 센 읽기를 모두 비우고(ammo_confirmed·ammo_empty·
ammo_reload_until_ns는 None) 죽어 있는 동안 읽기를 받지 않는다: 리스폰 뒤 앞 생의 빈 탄약이 남지 않는다(리뷰 P2).
조준선 빨강 연속 관측(12-05 Head U5c, 카드에 perception.enemy_marker.crosshair가 있을 때만 신호 reticle_state가 온다):
관측마다(같은 frame_id는 한 번만) 믿음 부류가 gameplay이고 그 관측의 전투 신호 combat이 True 그 자체이고(전투 밖 빨강이 전투 첫 관측 발사로 이어지지
않게, 리뷰 P3) reticle_state가 'red'이면 bb.reticle_red_streak {'n', 'frame_id', 't_ns'}의 n을 하나
올리고, 빨강이 아니거나(청록·모름·없음) gameplay 밖이거나 combat이 True가 아니거나 frame_id가 정수가 아니면 n을 0으로 쓴다(끊긴 관측을 건너 이어 세지 않는다).
mission_combat의 reticle_red_ready가 n이 카드 streak 이상이고 frame_id가 지금 관측일 때만 쏘게 한다. 전투 신호·체력·탄약 문은 그쪽이 본다.
reticle_state 신호가 한 번도 없는 카드는 bb 키를 쓰지 않는다.
마지막 청록·빨강 판독(12-05 Head U5d, 같은 신호·같은 가드): 새로 센 프레임이 gameplay이고 frame_id가 정수이고 reticle_state가 'cyan' 또는 'red'이면
bb.reticle_last {'state', 'frame_id', 't_ns'(obs.t_ns가 유한한 숫자면 그것, 아니면 지금 시각), 'n'(그 관측의 reticle_red_streak 연속 수, 빨강이 아니거나 전투 밖이면 0, U5e)}을 쓴다. 'unknown'이거나 신호가 없으면 앞 값을 그대로 두고,
gameplay가 아니거나 frame_id가 정수가 아니면 None을 쓴다(죽음·메뉴에서 지워진다). combat 신호와 상관없다. 57차 20261205-224529는 청록이 프레임마다
깜박여(243.10 청록, 243.20~243.53 모름, 243.63 청록) 모름 틱에 쏘았으므로, mission_combat이 마지막 판독이 청록이면 잠깐 붙들어 쏘지 않는 데 쓴다.
피격 방향 연속 관측(12-05 Head U4b, 카드에 mission.combat.hit_turn이 있을 때만. 45차 20261205-201459: 호가 등 뒤에 계속 떴는데 돌지 않아 발사 0):
관측마다(같은 frame_id는 한 번만) 믿음 부류가 gameplay이고 전투 신호 combat이 True 그 자체이고 hit_direction_deg가 유한하고 절대값이 min_deg(카드 hit_turn.min_deg,
기본 60)를 넘으면 앞 값과 부호가 같을 때 bb.hit_dir_streak {'n', 'sign', 'deg'(마지막 값), 'frame_id', 't0_ns'(연속을 시작한 관측 시각), 't_ns'(이 관측 시각), 'recent_ns'(현재 연속의 최근 유효 관측 시각 최대 HIT_RECENT_KEEP개, 오래된 것부터, 연속이 새로 시작되면 비운다)}의 n을 하나
올리고(부호가 다르면 1부터. 단 앞 값과 이번 값의 절대값이 모두 HIT_BEHIND_DEG(150) 이상이면 부호가 달라도 이어 센다: 공격자가 바로 뒤면 178.5 -> -179.0처럼 ±180 근처에서
부호가 뒤집힌다. sign과 deg는 마지막 값이다), 아니면(호 없음·작은 각·gameplay 밖·combat이 True가 아님·frame_id가 정수가 아님) n을 0으로 쓴다(t0_ns는 None). 관측 시각은
obs.t_ns(프레임을 찍은 시각, 숫자가 아니면 지금 시각)다. 마지막 돌기(bb.combat_hit_turn.t_ns, mission_hitturn이 쓴다) + HIT_TURN_SETTLE_MS 이전에 찍은 관측은 세지도 끊지도
않고 건너뛴다(돌기 전 낡은 호). 돌기 전에 시작한 연속은 돌기 뒤 첫 유효 관측에서 버리고 n=1·t0_ns를 새로 시작한다(호가 같은 부호로 이어져도 돌기 뒤 streak관측이 다시
모이면 gap_ms 뒤 다시 돈다). mission_hitturn의 hit_turn_ready가 n이 카드 streak 이상이고 frame_id가 지금 관측이고 t0_ns가 마지막 돌기 뒤일 때만 돌게 한다.
절이 없는 카드는 bb 키를 쓰지 않는다.
U4c(12-05 Head, 53차 20261205-214350): bb.hit_dir_streak에 'behind_n'을 더한다: 같은 연속 안에서 |각|이 behind_deg(카드 hit_turn.behind_deg, 기본 145)를 넘은
관측이 끊기지 않고 이어진 수(연속이 새로 시작하면 그 관측이 넘으면 1 아니면 0, 연속이 이어지는데 넘지 않으면 0, 연속이 끊기면 0).
정면 대상 관측(같은 frame_id는 한 번만, hit_turn 절이 있을 때만): 믿음 부류가 gameplay이고 그 관측의 전투 신호 combat이 True 그 자체인 유효 프레임에서
조준선 빨강(reticle_state 'red')·갈매기표(enemy_chevron True)·enemy_seen True 중 하나가 보이면 bb.combat_target_ns = 관측 시각(obs.t_ns, 숫자가 아니면 지금 시각).
죽으면(믿음 부류 dead·상태 dying/death·체력 죽음) None으로 지운다. mission_hitturn의 hit_turn_ready가 target_ms(카드, 기본 1000) 안이면 돌지 않게 한다.
자세 믿음(12-05 Head U8a): 카드에 mission.crouch가 있으면 update마다 mission_crouch.watch_crouch를 불러 bb.crouched·bb.combat_crouch를 갱신한다.
입력 안전 문(12-06 Head U12): 카드에 mission.safety_gate가 있으면 update마다 mission_gate.MissionGate.update를 불러 bb.safety_gate를 갱신한다.
입력 거절 되먹임(12-06 U8c): update마다 맨 먼저 mission_input.InputLedger.update를 불러 bb.input_events를 맞추고 bb.input_rest 따위를 쓴다.
agent.py가 되먹임을 주지 않으면 아무 일도 없다.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, Optional

from agent.contracts import Emit
from agent.runtime.mission_crouch import crouch_clause, watch_crouch
from agent.runtime.mission_gate import MissionGate, gate_clause
from agent.runtime.mission_input import InputLedger

SRC = 'mission'

_DEFAULT_STABLE_READS = 2
_DEFAULT_MIN_CHANGE = 0.25
_DEFAULT_MIN_CHARS = 6
CHEVRON_TRACK_PX = 20                               # 연속 관측의 고립 갈매기표가 같은 것으로 보는 거리(1280x720 기준 px)
HOLD_CHEVRON_STREAK = 2                             # 전투 유지 시각을 늘리는 고립 갈매기표 연속 관측 수(mission_combat.CHEVRON_STREAK와 같다)
HP_DEAD_MS = 1000                                   # 0 읽기가 이보다 길게 이어지면(첫·마지막 0 읽기 사이) 체력으로 죽은 것으로 본다
HP_FALL_MS = 3000                                   # 0 구간은 이 안에 tol보다 큰 체력이 있었을 때만 시작한다(떨어지는 흐름)
AMMO_CONFIRM_READS = 2                              # 같은 (탄창, 예비) 읽기가 이만큼 잇따라야 탄약으로 확정한다(U5 탄약)
AMMO_RELOAD_WAIT_MS = 1500                          # 탄창 0·예비 > 0이 확정되면 게임이 자동 재장전할 이만큼은 쏘지 않는다
HP_GAP_MS = 300                                     # 0 읽기 사이가 이보다 벌어지면(못 읽은 프레임만 있어도) 구간을 새로 시작한다
HIT_TURN_MIN_DEG = 60.0                             # 피격 방향 연속으로 세는 최소 각(mission_hitturn.DEFAULT_MIN_DEG와 같다)
HIT_RECENT_KEEP = 8                                 # bb.hit_dir_streak.recent_ns에 남기는 최근 관측 시각 수(피격 방향 연속)
HIT_BEHIND_DEG = 150.0                              # 앞 값·이번 값이 모두 이 이상이면 부호가 뒤집혀도 같은 등 뒤 호로 이어 센다(피격 방향 연속)
HIT_BEHIND_CARD_DEG = 145.0                         # 카드 hit_turn.behind_deg 기본(mission_hitturn 설명 U4c: 바로 뒤 큰 돌기)
HIT_TURN_SETTLE_MS = 100                           # 돌기 뒤 이만큼 안 찍힌 관측은 낡은 호다(mission_steer.LOOK_SETTLE_MS와 같다)
STABLE_JITTER = 0.1
"""연달은 두 읽기를 같은 글자로 보는 편집거리 비율 상한. 같은 문구를 다시 읽은 OCR 흔들림은 이 안이다."""
FAMILY_KEEP = 8
"""지금 목표의 글자 묶음에 남기는 글자 수(최근 것부터, 확정 글자는 따로 늘 본다). 새 목표가 확정되면 비운다."""
GROW_READS = 10
"""잘려 확정된 글자를 사건 없이 긴 글자로 바꿀 수 있는, 확정 뒤 받아들인 읽기 수(2 Hz에서 5초쯤). 시간이 아니라 읽기로 재야
gameplay가 아니어서 버린 동안 창이 닳지 않는다. 16차에서 잘린 읽기는 1~2초 안에 온전한 읽기로 돌아왔다."""
GARBLE_READS = 10
"""깨진 읽기 규칙이 같은 목표로 봐 주는 연속 읽기 수(2 Hz에서 5초쯤). 이 수를 넘으면 규칙을 건너뛰어 바뀜으로 센다.
44차 20261205-193144의 깨진 읽기는 연속 수를 채운 것이 한 번뿐이었다."""


def _normalize(text: Any) -> str:
    """소문자, 글자·숫자·공백만, 연속 공백은 하나로."""
    s = ''.join(c if c.isalnum() else ' ' for c in str(text).lower())
    return ' '.join(s.split())


def _squash(norm: str) -> str:
    """정규화한 글자에서 공백을 뺀다(목표가 같은지 볼 때 띄어쓰기 흔들림을 무시한다)."""
    return norm.replace(' ', '')


def _close(a: str, b: str, limit: float) -> bool:
    """정규화한 두 글자가 limit 안인가: 공백을 센 편집거리 비율과 공백을 뺀 비율 중 작은 쪽으로 본다."""
    return min(edit_ratio(a, b), edit_ratio(_squash(a), _squash(b))) <= limit


def edit_ratio(a: str, b: str) -> float:
    """레벤슈타인 편집거리 / 긴 쪽 길이. 둘 다 비면 0.0."""
    n = max(len(a), len(b))
    if n == 0:
        return 0.0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / n


def partial_ratio(short: str, long: str) -> float:
    """short와 long의 어느 연속 부분 사이 편집거리의 최솟값 / short 길이. short가 비면 0.0."""
    if not short:
        return 0.0
    prev = [0] * (len(long) + 1)                 # long의 어디서 시작해도 비용 0
    for i, cs in enumerate(short, 1):
        cur = [i]
        for j, cl in enumerate(long, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cs != cl)))
        prev = cur
    return min(prev) / len(short)                # long의 어디서 끝나도 된다


def prefix_ratio(short: str, long: str) -> float:
    """short와 long의 맨 앞에서 시작하는(끝은 어디든) 부분 사이 편집거리의 최솟값 / short 길이. short가 비면 0.0."""
    if not short:
        return 0.0
    prev = list(range(len(long) + 1))            # long의 맨 앞에서만 시작한다
    for i, cs in enumerate(short, 1):
        cur = [i]
        for j, cl in enumerate(long, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (cs != cl)))
        prev = cur
    return min(prev) / len(short)                # long의 어디서 끝나도 된다


def _num(value: Any, default: float, low: float) -> float:
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= low
    return float(value) if ok else default


class MissionMonitor:
    """퀘스트 문구 변화와 전투 가장자리를 사건으로 낸다."""

    def __init__(self, card, emit: Emit, *, subgoal: bool = False) -> None:
        self._emit = emit
        self._subgoal = bool(subgoal)
        mission = self._section(card, 'mission')
        quest = mission.get('quest') if isinstance(mission, Mapping) else None
        self._quest: Optional[dict] = None
        if isinstance(quest, Mapping) and quest.get('roi'):
            self._quest = {
                'roi': quest['roi'],
                'stable': max(1, int(_num(quest.get('stable_reads'), _DEFAULT_STABLE_READS, 1))),
                'change': _num(quest.get('min_change'), _DEFAULT_MIN_CHANGE, 0.0),
                'min_chars': int(_num(quest.get('min_chars'), _DEFAULT_MIN_CHARS, 0)),
            }
        self._combat = self._section(card, 'combat_hud') is not None
        self._crouch = crouch_clause(mission)       # 자세 믿음(U8a): mission.crouch가 있을 때만
        gate = gate_clause(mission)                 # 입력 안전 문(U12): mission.safety_gate가 있을 때만
        self._gate = MissionGate(gate) if gate is not None else None
        self._input = InputLedger()                 # 입력 거절 되먹임(U8c)
        retreat = mission.get('retreat') if isinstance(mission, Mapping) else None
        self._hold_max_ms = _num(retreat.get('hold_max_ms'), 0.0, 0.0) if isinstance(retreat, Mapping) else 0.0
        self._seen_ns = 0
        self._hold_out = False
        self._hp: Optional[float] = None            # 앞 확정 체력(피격 판정)
        self._zero: Optional[list] = None           # 0 읽기 구간 [첫 시각, 마지막 시각]
        self._above_ns: Optional[int] = None        # tol보다 큰 체력을 마지막으로 본 시각
        self._dead = False                          # 체력으로 죽었다(tol보다 큰 읽기가 올 때까지)
        self._dead_frame: Any = None                # 체력 죽음을 마지막으로 센 frame_id
        self._ammo_frame: Any = None                # 탄약을 마지막으로 센 frame_id
        self._ammo_cand: Optional[tuple] = None     # 후보 (탄창, 예비)와 잇따른 관측 수
        self._ammo_run = 0
        self._ammo_conf: Optional[tuple] = None     # 확정 (탄창, 예비)
        self._red_n = 0                             # 조준선 빨강 연속 관측 수(U5c)
        self._red_frame: Any = None                 # 조준선 빨강을 마지막으로 센 frame_id
        self._red_seen = False                      # reticle_state 신호를 한 번이라도 받았다
        combat_spec = mission.get('combat') if isinstance(mission, Mapping) else None
        hit_turn = combat_spec.get('hit_turn') if isinstance(combat_spec, Mapping) else None
        rfx = combat_spec.get('reflex') if (subgoal and isinstance(combat_spec, Mapping) and isinstance(combat_spec.get('reflex'), Mapping)) else None
        base_min = _num(hit_turn.get('min_deg'), HIT_TURN_MIN_DEG, 0.0) or HIT_TURN_MIN_DEG if isinstance(hit_turn, Mapping) else None
        if base_min is not None and rfx is not None:
            r_min = _num(rfx.get('hit_min_deg'), base_min, 0.0)
            if r_min is not None and 0.0 < r_min < 180.0:
                base_min = r_min
        self._hit_min: Optional[float] = base_min
        self._behind_deg = (                        # 바로 뒤 연속(U4c): 연속 관측이 모두 이 각을 넘으면 behind_n이 센다
            _num(hit_turn.get('behind_deg'), HIT_BEHIND_CARD_DEG, 0.0) or HIT_BEHIND_CARD_DEG if isinstance(hit_turn, Mapping) else None)
        self._hit_behind_n = 0                      # 같은 연속 안에서 |각| > behind_deg로 이어진 관측 수
        self._target_set = False                    # bb.combat_target_ns에 값을 쓴 적 있다(죽으면 지운다)
        self._hit_n = 0                             # 같은 부호 피격 방향 연속 관측 수
        self._hit_sign = 0
        self._hit_deg: Optional[float] = None       # 앞 관측의 피격 방향 각(연속일 때)
        self._hit_t0: Optional[int] = None          # 연속을 시작한 관측 시각
        self._hit_recent: list[int] = []            # 현재 연속의 최근 유효 관측 시각(최대 HIT_RECENT_KEEP개, 오래된 것부터)
        self._hit_frame: Any = None                 # 피격 방향을 마지막으로 센 frame_id
        hp_spec = self._section(card, 'hp_number')
        self._hit_tol = _num(hp_spec.get('tol'), 3.0, 0.0) if isinstance(hp_spec, Mapping) else 3.0
        self._track: Optional[dict] = None          # 고립 갈매기표 연속 관측
        # v5.31 C7: camera scale parameters for ego-motion-compensated chevron tracking
        look_ctrl = None
        ctrl_fn = getattr(card, 'control', None)
        if callable(ctrl_fn):
            try:
                look_ctrl = ctrl_fn('look')
            except Exception:
                look_ctrl = None
        upd_raw = look_ctrl.get('units_per_degree') if isinstance(look_ctrl, Mapping) else None
        self._look_upd: Optional[float] = (
            float(upd_raw) if isinstance(upd_raw, (int, float)) and not isinstance(upd_raw, bool) and math.isfinite(upd_raw) and upd_raw > 0 else None
        )
        em_spec = self._section(card, 'enemy_marker')
        cam_spec = self._section(card, 'camera')
        hfov_raw = (em_spec.get('hfov_deg') if isinstance(em_spec, Mapping) else None) or (
            cam_spec.get('hfov_deg') if isinstance(cam_spec, Mapping) else None
        )
        self._hfov_deg: float = _num(hfov_raw, 80.0, 20.0)
        ps_raw = combat_spec.get('pitch_scale') if isinstance(combat_spec, Mapping) else None
        self._pitch_scale: float = (
            float(ps_raw) if isinstance(ps_raw, (int, float)) and not isinstance(ps_raw, bool) and math.isfinite(ps_raw) and abs(ps_raw) > 1e-6 else 1.0
        )
        self._last_t: Optional[int] = None          # 마지막으로 센 글자 기록의 t_ns
        self._cand = ''                             # 후보 글자(정규화)
        self._run = 0
        self._confirmed: Optional[str] = None       # 확정 글자(정규화)
        self._family: list[str] = []               # 확정 뒤 같은 목표로 본 글자들(정규화, 최근 FAMILY_KEEP개)
        self._n = 0                                 # 확정한 목표 수(id 번호)
        self._cur: Optional[dict] = None            # 현재 목표 {'id', 't_ns'}
        self._last_text = ''
        self._quest_reads = 0
        self._ignored = 0
        self._not_gameplay = 0
        self._partial = 0
        self._garbled = 0
        self._garble_run = 0                       # 깨진 읽기 규칙이 이어서 건너뛴 읽기 수(같은 목표로 판정되거나 확정되면 0)
        self._reads_since_confirm = 0             # 확정 뒤 받아들인(gameplay, min_chars 넘는) 읽기 수
        self._in_combat = False
        self._combat_t_ns = 0
        self._combat_episodes = 0
        self._combat_ms = 0.0

    @staticmethod
    def _section(card, name: str):
        fn = getattr(card, name, None)
        try:
            return fn() if callable(fn) else None
        except Exception:
            return None

    @property
    def enabled(self) -> bool:
        return self._quest is not None or self._combat

    def update(self, snap: Mapping[str, Any], now_ns: int, bb, *, look_xy: Optional[tuple[int, int]] = None) -> None:
        if not self.enabled or not isinstance(snap, Mapping):
            return
        if bb is not None:
            self._input.update(bb, now_ns)          # 웅크리기 감시와 이 틱의 BT보다 먼저
        if self._quest is not None:
            self._update_quest(snap, now_ns, bb)
        if self._combat:
            self._update_combat(snap, now_ns, bb, look_xy=look_xy)
        if self._crouch is not None:
            watch_crouch(self._crouch, snap, now_ns, bb, self._emit)
        if self._gate is not None:
            self._gate.update(snap, now_ns, bb, self._emit)

    # ------------------------------------------------------------ 퀘스트

    def _update_quest(self, snap: Mapping[str, Any], now_ns: int, bb) -> None:
        q = self._quest
        texts = snap.get('text')
        entry = texts.get(q['roi']) if isinstance(texts, Mapping) else None
        if not isinstance(entry, Mapping):
            return
        t_ns = entry.get('t_ns')
        if not isinstance(t_ns, int) or isinstance(t_ns, bool) or t_ns == self._last_t:
            return
        raw = entry.get('raw')
        raw = entry.get('text') if not isinstance(raw, str) else raw
        if not isinstance(raw, str):
            return
        self._last_t = t_ns
        self._quest_reads += 1
        belief = snap.get('belief')
        since = getattr(belief, 'since_ns', None)
        if getattr(belief, 'state_class', None) != 'gameplay' or (isinstance(since, int) and since > t_ns):
            self._not_gameplay += 1
            self._run = 0
            return
        # v5.21 (subgoal mode): ignore death-ragdoll objective flickers emitted while HP == 0 / hp_dead
        obs_sig = getattr(snap.get('obs'), 'signals', None)
        cur_hp_q = obs_sig.get('hp') if isinstance(obs_sig, Mapping) else None
        if self._subgoal and (self._dead or (self._hp is not None and self._hp <= 0)
                              or (isinstance(cur_hp_q, (int, float)) and not isinstance(cur_hp_q, bool) and cur_hp_q <= 0)):
            self._run = 0
            return
        norm = _normalize(raw)
        if len(norm) < q['min_chars'] or not norm:
            self._ignored += 1
            return
        self._reads_since_confirm += 1
        if self._run > 0 and edit_ratio(norm, self._cand) <= min(q['change'], STABLE_JITTER):
            self._run += 1
        else:
            self._run = 1
        self._cand = norm
        if self._run < q['stable']:
            return
        text = ' '.join(raw.split())
        confirmed = self._confirmed
        if confirmed is not None:
            # 늘리기를 같은 글자 판정보다 먼저 본다: 조금 잘린 확정 글자(비율 <= min_change)도 온전한 글자로 고쳐야
            # 반대쪽이 잘린 다음 읽기가 부분 문자열로 걸린다
            if len(confirmed) < len(norm) and self._reads_since_confirm <= GROW_READS \
                    and partial_ratio(confirmed, norm) <= STABLE_JITTER:
                self._partial += 1
                self._garble_run = 0
                self._confirmed, self._last_text = norm, text
                bb.set('objective', {'id': self._cur['id'], 'type': 'quest', 'text': text, 't_ns': self._cur['t_ns']})
                return
            if any(_close(norm, f, q['change']) for f in (confirmed, *self._family)):
                self._garble_run = 0
                if _close(norm, confirmed, 2 * q['change']):
                    self._remember(norm)
                return
            if len(norm) < len(confirmed) and partial_ratio(norm, confirmed) <= STABLE_JITTER:
                self._partial += 1
                self._garble_run = 0
                return
            if self._garble_run < GARBLE_READS and len(_squash(norm)) >= len(_squash(confirmed)) \
                    and STABLE_JITTER < min(prefix_ratio(confirmed, norm),
                                            prefix_ratio(_squash(confirmed), _squash(norm))) <= q['change']:
                self._garble_run += 1
                self._garbled += 1
                return
        self._confirm(norm, text, now_ns, bb)

    def _remember(self, norm: str) -> None:
        """같은 목표로 본 글자를 묶음에 더한다(이미 있으면 맨 뒤로 옮긴다)."""
        if norm in self._family:
            self._family.remove(norm)
        self._family.append(norm)
        del self._family[:-FAMILY_KEEP]

    def _confirm(self, norm: str, text: str, now_ns: int, bb) -> None:
        if self._cur is not None:
            self._emit(SRC, 'objective_done', {'id': self._cur['id'], 'ok': True,
                                               'ms': (now_ns - self._cur['t_ns']) / 1e6})
        self._n += 1
        oid = f'quest:{self._n}'
        self._reads_since_confirm = 0
        self._garble_run = 0
        self._confirmed = norm
        self._family = []
        self._cur = {'id': oid, 't_ns': now_ns}
        self._last_text = text
        self._emit(SRC, 'objective_start', {'id': oid, 'type': 'quest', 'text': text})
        self._emit(SRC, 'progress', {'signal': 'objective', 'value': self._n})
        bb.set('objective', {'id': oid, 'type': 'quest', 'text': text, 't_ns': now_ns})

    # ------------------------------------------------------------ 전투

    def _update_combat(self, snap: Mapping[str, Any], now_ns: int, bb=None, *, look_xy: Optional[tuple[int, int]] = None) -> None:
        obs = snap.get('obs')
        signals = getattr(obs, 'signals', None)
        if not isinstance(signals, Mapping):
            return
        self._update_hit_and_chevron(obs, signals, now_ns, bb, look_xy=look_xy)
        self._update_ammo(snap, obs, signals, now_ns, bb)
        self._update_reticle(snap, obs, signals, now_ns, bb)
        self._update_hit_dir(snap, obs, signals, now_ns, bb)
        if not isinstance(signals.get('combat'), bool):
            return
        on = signals['combat']
        if on and not self._in_combat:
            self._in_combat = True
            self._combat_t_ns = now_ns
            self._combat_episodes += 1
            self._emit(SRC, 'combat_start', {'frac': _num(signals.get('combat_frac'), 0.0, 0.0)})
            self._seen_ns = now_ns
            self._hold_out = False
            if bb is not None:
                bb.set('combat_since_ns', now_ns)
                bb.set('combat_cover_ns', None)
                bb.set('aim_good_ns', None)
        elif not on and self._in_combat:
            self._in_combat = False
            ms = (now_ns - self._combat_t_ns) / 1e6
            self._combat_ms += ms
            self._emit(SRC, 'combat_end', {'ms': ms})
            if bb is not None:
                bb.set('_combat_end_ns', now_ns)
                bb.set('_combat_end_ep', self._combat_t_ns)
                bb.set('combat_since_ns', None)
                bb.set('combat_seen_ns', None)
                bb.set('combat_cover_ns', None)
                bb.set('aim_good_ns', None)
            return
        if not self._in_combat:
            return
        if self._enemy_marked(signals):
            self._seen_ns = now_ns
            self._hold_out = False
        elif self._hold_max_ms > 0 and not self._hold_out and (now_ns - self._seen_ns) / 1e6 >= self._hold_max_ms:
            self._hold_out = True
            self._emit(SRC, 'combat_hold_timeout', {'ms': round((now_ns - self._seen_ns) / 1e6)})
        if bb is not None:
            bb.set('combat_seen_ns', self._seen_ns)
            if signals.get('enemy_cover') is True:
                bb.set('combat_cover_ns', now_ns)
            belief = snap.get('belief')                # 죽는 화면 SYSTEM CRITICAL 빨간 글자는 세지 않는다
            if ((signals.get('reticle_state') == 'red' or signals.get('hit_confirm') is True)
                    and (belief is None or getattr(belief, 'state_class', None) == 'gameplay')):
                bb.set('aim_good_ns', now_ns)

    def _enemy_marked(self, signals: Mapping) -> bool:
        """지금 관측에 적 표시가 있다: 해골, 마름모, 또는 이어진 고립 갈매기표(이 관측의 chevron_track, 한 장짜리 깜빡임은 세지 않는다)."""
        if signals.get('enemy_seen') is True or signals.get('enemy_cover') is True:
            return True
        track = self._track
        return (signals.get('enemy_chevron') is True and track is not None
                and track['n'] >= HOLD_CHEVRON_STREAK)

    def _update_hit_and_chevron(self, obs, signals: Mapping, now_ns: int, bb, *, look_xy: Optional[tuple[int, int]] = None) -> None:
        hp = signals.get('hp')
        if isinstance(hp, (int, float)) and not isinstance(hp, bool) and math.isfinite(hp):
            if self._hp is not None and 0 < hp < self._hp - self._hit_tol and bb is not None:
                bb.set('hit_ns', now_ns)
            self._hp = float(hp)
        t_ns = getattr(obs, 't_ns', None)
        frame_id = getattr(obs, 'frame_id', None)
        if frame_id is None or frame_id != self._dead_frame:      # 같은 프레임을 틱마다 다시 세지 않는다
            self._dead_frame = frame_id
            self._update_dead(hp, signals.get('hp_read'),
                              t_ns if isinstance(t_ns, int) and not isinstance(t_ns, bool) else now_ns, bb)
        elif bb is not None:
            bb.set('hp_dead', self._dead)
        if self._track is not None and self._track['frame_id'] == frame_id:
            return
        if self._track is None and 'enemy_chevron' not in signals:
            return                                    # 갈매기표 지각이 없는 카드: 쓰지 않는다
        x, y = signals.get('enemy_chevron_x'), signals.get('enemy_chevron_y')
        if (signals.get('enemy_chevron') is True and isinstance(signals.get('combat'), bool)
                and _num(x, -1.0, -1.0) >= 0 and _num(y, -1.0, -1.0) >= 0):
            prev = self._track
            near = False
            if prev is not None and prev['n'] > 0:
                px, py = prev['x'] * 1280.0, prev['y'] * 720.0
                cx, cy = float(x) * 1280.0, float(y) * 720.0
                tol_x = float(CHEVRON_TRACK_PX)
                tol_y = float(CHEVRON_TRACK_PX)
                prev_lxy = prev.get('look_xy')
                if (self._subgoal and self._look_upd is not None and look_xy is not None and prev_lxy is not None
                        and (look_xy[0] != prev_lxy[0] or look_xy[1] != prev_lxy[1])):
                    d_yaw = (look_xy[0] - prev_lxy[0]) / self._look_upd
                    d_pitch = (look_xy[1] - prev_lxy[1]) / (self._look_upd * self._pitch_scale)
                    if abs(d_yaw) <= 40.0 and abs(d_pitch) <= 30.0:
                        f = 640.0 / math.tan(math.radians(self._hfov_deg) / 2.0)
                        pred_yaw = math.atan((px - 640.0) / f) - math.radians(d_yaw)
                        pred_pitch = math.atan((py - 360.0) / f) - math.radians(d_pitch)
                        if abs(pred_yaw) < 1.35 and abs(pred_pitch) < 1.2:
                            px = 640.0 + f * math.tan(pred_yaw)
                            py = 360.0 + f * math.tan(pred_pitch)
                            # Allow bounded slack for WGC frame-capture phase skew during active camera turns
                            tol_x = CHEVRON_TRACK_PX + min(30.0, abs(d_yaw) * 2.5)
                            tol_y = CHEVRON_TRACK_PX + min(30.0, abs(d_pitch) * 2.5)
                            near = (abs(cx - px) <= tol_x and abs(cy - py) <= tol_y) or (
                                abs(cx - prev['x'] * 1280.0) <= CHEVRON_TRACK_PX
                                and abs(cy - prev['y'] * 720.0) <= CHEVRON_TRACK_PX
                            )
                if not near:
                    near = abs(cx - prev['x'] * 1280.0) <= CHEVRON_TRACK_PX and abs(cy - prev['y'] * 720.0) <= CHEVRON_TRACK_PX
            self._track = {'frame_id': frame_id, 'n': prev['n'] + 1 if near else 1, 'x': float(x), 'y': float(y), 'look_xy': look_xy}
        else:
            self._track = {'frame_id': frame_id, 'n': 0, 'x': -1.0, 'y': -1.0, 'look_xy': look_xy}
        if bb is not None:
            bb.set('chevron_track', {k: self._track[k] for k in ('frame_id', 'n', 'x', 'y')})

    def _update_reticle(self, snap: Mapping[str, Any], obs, signals: Mapping, now_ns: int, bb) -> None:
        """조준선 빨강 연속 관측 수(모듈 설명 U5c). 카드에 crosshair 지각이 없으면(reticle_state 신호가 없으면) bb 키를 건드리지 않는다."""
        if bb is None or (not self._red_seen and 'reticle_state' not in signals):
            return
        self._red_seen = True
        frame_id = getattr(obs, 'frame_id', None)
        valid = isinstance(frame_id, int) and not isinstance(frame_id, bool)
        if valid and frame_id == self._red_frame:     # 같은 프레임을 틱마다 다시 세지 않는다
            return
        self._red_frame = frame_id if valid else None
        gameplay = getattr(snap.get('belief'), 'state_class', None) == 'gameplay'
        red = valid and gameplay and signals.get('combat') is True and signals.get('reticle_state') == 'red'
        self._red_n = self._red_n + 1 if red else 0
        bb.set('reticle_red_streak', {'n': self._red_n, 'frame_id': frame_id, 't_ns': now_ns})
        state = signals.get('reticle_state')
        if not (valid and gameplay):                  # 죽음·메뉴·나쁜 frame_id: 앞 판독을 지운다
            bb.set('reticle_last', None)
        elif state in ('cyan', 'red'):                # 'unknown'·없음은 앞 값을 그대로 둔다(청록이 프레임마다 깜박인다, 모듈 설명 U5d)
            obs_ns = getattr(obs, 't_ns', None)
            t_ns = obs_ns if isinstance(obs_ns, (int, float)) and not isinstance(obs_ns, bool) and math.isfinite(obs_ns) else now_ns
            bb.set('reticle_last', {'state': state, 'frame_id': frame_id, 't_ns': t_ns, 'n': self._red_n})

    def _update_hit_dir(self, snap: Mapping[str, Any], obs, signals: Mapping, now_ns: int, bb) -> None:
        """피격 방향 호 연속 관측(모듈 설명 U4b). 카드에 mission.combat.hit_turn이 없으면 bb 키를 건드리지 않는다."""
        if bb is None or self._hit_min is None:
            return
        frame_id = getattr(obs, 'frame_id', None)
        valid = isinstance(frame_id, int) and not isinstance(frame_id, bool)
        if valid and frame_id == self._hit_frame:     # 같은 프레임을 틱마다 다시 세지 않는다
            return
        self._hit_frame = frame_id if valid else None
        obs_ns = getattr(obs, 't_ns', None)
        t_ns = int(obs_ns) if isinstance(obs_ns, (int, float)) and not isinstance(obs_ns, bool) and math.isfinite(obs_ns) else now_ns
        self._update_target(snap, signals, valid, t_ns, bb)
        turn = bb.get('combat_hit_turn')
        turned = turn.get('t_ns') if isinstance(turn, Mapping) else None
        if isinstance(turned, (int, float)) and not isinstance(turned, bool) and math.isfinite(turned):
            boundary = turned + HIT_TURN_SETTLE_MS * 1_000_000
            if t_ns <= boundary:                          # 돌기 전(또는 직후 안정 전)에 찍은 관측: 세지도 끊지도 않는다
                return
            if self._hit_t0 is not None and self._hit_t0 <= boundary:   # 돌기 전에 시작한 연속은 버리고 새로 센다
                self._hit_n, self._hit_sign, self._hit_t0, self._hit_deg = 0, 0, None, None
                self._hit_recent = []
                self._hit_behind_n = 0
        deg = signals.get('hit_direction_deg')
        finite = isinstance(deg, (int, float)) and not isinstance(deg, bool) and math.isfinite(deg)
        gameplay = getattr(snap.get('belief'), 'state_class', None) == 'gameplay'
        if valid and gameplay and signals.get('combat') is True and finite and abs(deg) > self._hit_min:
            sign = 1 if deg > 0 else -1
            behind = self._hit_deg is not None and abs(deg) >= HIT_BEHIND_DEG and abs(self._hit_deg) >= HIT_BEHIND_DEG
            far = abs(deg) > self._behind_deg                 # 바로 뒤 큰 각(U4c): 이어진 관측이 모두 이 각을 넘어야 센다
            if self._hit_n > 0 and (sign == self._hit_sign or behind):
                self._hit_n += 1
                self._hit_sign = sign
                self._hit_recent = [*self._hit_recent, t_ns][-HIT_RECENT_KEEP:]
                self._hit_behind_n = self._hit_behind_n + 1 if far else 0
            else:
                self._hit_n, self._hit_sign, self._hit_t0 = 1, sign, t_ns
                self._hit_recent = [t_ns]
                self._hit_behind_n = 1 if far else 0
            self._hit_deg = float(deg)
        else:
            self._hit_n, self._hit_sign, self._hit_t0, self._hit_deg = 0, 0, None, None
            self._hit_recent = []
            self._hit_behind_n = 0
        bb.set('hit_dir_streak', {'n': self._hit_n, 'sign': self._hit_sign, 'deg': float(deg) if finite else None,
                                  'frame_id': frame_id, 't0_ns': self._hit_t0, 't_ns': t_ns,
                                  'recent_ns': list(self._hit_recent), 'behind_n': self._hit_behind_n})

    def _update_target(self, snap: Mapping[str, Any], signals: Mapping, valid: bool, t_ns: int, bb) -> None:
        """정면에 쏠 대상을 마지막으로 본 관측 시각 bb.combat_target_ns(모듈 설명 U4c). 전투 신호가 True인 gameplay의 유효 프레임에서
        조준선 빨강·갈매기표·enemy_seen 중 하나가 보이면 그 관측 시각을 쓴다. 죽으면(믿음 부류 dead·상태 dying/death·체력 죽음) 지운다."""
        belief = snap.get('belief')
        if (self._dead or getattr(belief, 'state_class', None) == 'dead'
                or getattr(belief, 'state', None) in ('dying', 'death')):
            if self._target_set:
                self._target_set = False
                bb.set('combat_target_ns', None)
            return
        gameplay = getattr(belief, 'state_class', None) == 'gameplay'
        if (valid and gameplay and signals.get('combat') is True
                and (signals.get('reticle_state') == 'red' or signals.get('enemy_chevron') is True
                     or signals.get('enemy_seen') is True)):
            self._target_set = True
            bb.set('combat_target_ns', t_ns)

    def _update_ammo(self, snap: Mapping[str, Any], obs, signals: Mapping, now_ns: int, bb) -> None:
        """탄약 읽기 확정(모듈 설명). 카드에 perception.ammo가 없으면 신호가 없어 bb 키를 건드리지 않는다."""
        def num(v):
            return isinstance(v, int) and not isinstance(v, bool)
        belief = snap.get('belief')
        if (self._dead or getattr(belief, 'state_class', None) == 'dead'
                or getattr(belief, 'state', None) in ('dying', 'death')):   # 죽음: 앞 생의 탄약을 비운다
            if bb is not None:
                bb.set('death_seen_ns', now_ns)                 # 죽기 전에 읽은 목표 거리를 버리는 기준(mission_goal)
            had = self._ammo_conf is not None
            self._ammo_cand, self._ammo_run, self._ammo_conf = None, 0, None
            if had and bb is not None:
                for name in ('ammo_confirmed', 'ammo_empty', 'ammo_reload_until_ns'):
                    bb.set(name, None)
            return
        mag, reserve = signals.get('ammo_mag'), signals.get('ammo_reserve')
        if bb is None or not num(mag) or not num(reserve):
            return
        if getattr(belief, 'state_class', None) != 'gameplay':
            return
        frame_id = getattr(obs, 'frame_id', None)
        if frame_id is not None and frame_id == self._ammo_frame:     # 같은 프레임을 틱마다 다시 세지 않는다
            return
        self._ammo_frame = frame_id
        read = (mag, reserve)
        self._ammo_run = self._ammo_run + 1 if read == self._ammo_cand else 1
        self._ammo_cand = read
        if self._ammo_run < AMMO_CONFIRM_READS or read == self._ammo_conf:
            return
        prior, self._ammo_conf = self._ammo_conf, read
        bb.set('ammo_confirmed', {'mag': mag, 'reserve': reserve, 't_ns': now_ns})
        bb.set('ammo_empty', mag == 0 and reserve == 0)
        if mag > 0:
            bb.set('ammo_reload_until_ns', None)
        elif reserve > 0 and not (prior is not None and prior[0] == 0 and prior[1] > 0):
            bb.set('ammo_reload_until_ns', now_ns + AMMO_RELOAD_WAIT_MS * 1_000_000)

    def _update_dead(self, hp, read, now_ns: int, bb) -> None:
        def fin(v):
            return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
        if (fin(hp) and hp > self._hit_tol) or (fin(read) and read > self._hit_tol):
            self._above_ns = now_ns
        if fin(read):
            if read > 0:
                self._zero = None
                if read > self._hit_tol:
                    self._dead = False
            elif self._zero is not None and (now_ns - self._zero[1]) / 1e6 <= HP_GAP_MS:
                self._zero[1] = now_ns
            elif self._dead or (self._above_ns is not None and (now_ns - self._above_ns) / 1e6 <= HP_FALL_MS):
                self._zero = [now_ns, now_ns]
            if self._zero is not None and (self._zero[1] - self._zero[0]) / 1e6 > HP_DEAD_MS:
                self._dead = True
        if bb is not None:
            bb.set('hp_dead', self._dead)

    def stats(self) -> dict:
        return {'objectives': self._n, 'last_objective': self._last_text,
                'combat_episodes': self._combat_episodes, 'combat_ms': self._combat_ms,
                'quest_reads': self._quest_reads, 'ignored_reads': self._ignored,
                'not_gameplay_reads': self._not_gameplay, 'partial_reads': self._partial,
                'garbled_reads': self._garbled}
