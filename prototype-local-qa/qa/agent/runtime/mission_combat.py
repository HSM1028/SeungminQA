"""전투 중 화면의 적(해골 표시)을 겨눠 쏘는 BT 잎.

  조건  enemy_engageable, pitch_restore_pending, cover_turn_ready, chevron_engageable, reticle_red_ready
  행동  engage_enemy(지속형), restore_pitch(즉시형), turn_to_cover(즉시형), engage_chevron(지속형), fire_reticle_red(즉시형)

지각이 내는 신호(snap['obs'].signals의 combat, enemy_seen, enemy_yaw, enemy_pitch, enemy_count)를 읽는다.
설정은 카드의 mission.combat 절에서만 읽고, 카드에 mission.combat·perception.enemy_marker·perception.combat 가운데 하나라도
없으면(또는 fire_key가 마우스 버튼이 아니면) 조건은 거짓, 행동은 FAILURE이며 아무 입력도 보내지 않는다.

안전 규칙: 발사(fire_key)는 obs.signals.combat이 **True 그 자체**이고 게임 화면(믿음 부류와 관측 부류가 gameplay,
bb.forbidden 아님)일 때만 보낸다. 그 밖에는 어떤 경우에도 쏘지 않는다. 이동 키는 누르지 않는다(걷기는 다른 잎이 한다).
같은 관측에서 돌기와 발사를 함께 하지 않는다.

블랙보드(engage_enemy와 restore_pitch만 쓴다):
  bb['combat_engage'] {'last_seen_ns': int|None, 'yield_until_ns': int|None, 'shots': int, 'reason': str,
                       'pitch_pending_units': int}
pitch_pending_units: 교전이 끝날 때 되돌리지 못한 세로 회전(게임 화면이 아니거나 프레임이 낡았거나 보내기가 거절됐을 때)의
  남은 단위. 부호는 교전이 보낸 세로 이동(dy)과 같고(되돌리려면 반대로 보낸다), 0이면 없다. 이 값을 되돌리는 건 restore_pitch(게임 화면, forbidden 아님, 프레임이 신선할 때)이거나,
  그 전에 새 교전이 시작되면 그 교전이 자기 누적에 합쳐 가져간다.
사건: engage_start{yaw, pitch, count}, engage_end{ms, shots, reason, by}(reason: budget|lost|combat_off|refused|halted|cyan). by는 reason halted일
때만 있고 닫힌 가드의 절 이름(_skull_block·_chevron_block: config|combat_off|dead|ammo_empty|not_gameplay|hp_unread|skull_seen|hit_old|yield|
at_cover|lost) 또는 'preempted'(가드는 열려 있거나 다른 교전 잎이 넘겨받았다)다.

도는 교전 붙들기(12-06 U8c, 카드 mission.combat.survive {"lost_ms": 1200, "glitch_ms": 400, "cyan_streak": 2}): 64~66차(20261206-004207·005108·
011102) 교전 74번이 모두 halted였다. 66차 저장 프레임 재생(깊이 없음)에서 halted 29번의 닫힌 절은 lost 17, FINE 안 청록 9, hit_old 1,
hit_old+lost 1, skull_seen 1이었고, 64·65차 재생 34번은 lost 24, FINE 안 청록 7, 관측 한 장의 loading 2(1번은 lost와 겹침), 사망 1, hit_old 1이었다.
절이 있으면 도는 교전(bb.combat_engage.running이 자기 SEEN_KEY)에 한해
- lost는 max(lost_ms, survive.lost_ms)다. 갈매기표 교전은 같은 자리 연속이 끊겨 다시 1이 된 고립 갈매기표(enemy_chevron)도 본 것으로 친다
  (쏘고 도는 것은 지금처럼 연속 관측만).
- 믿음은 gameplay인데 관측 부류가 loading·unknown인 프레임은 마지막 gameplay 틱(bb.combat_engage.ok_ns) 뒤 glitch_ms 안이면 가드를 열어 둔다.
  잎은 그 틱에 아무것도 보내지 않는다(연사 감시는 지금처럼 놓는다).
- FINE 안 청록 한 관측으로는 가드가 닫히지 않는다. 잎은 쏘지 않고 기다리고 빨강 없이 cyan_streak번째 FINE 청록에서 cyan으로 끝난다.
- 표적이 없는 틱에 조준선 빨강 발사 조건(_reticle_red_n)이 서면 잎이 fire_reticle_red를 한다(붙들기가 뒤의 빨강 발사 가지를 가리므로).
시작 문, 전투 신호 꺼짐·사망·탄약 없음의 즉시 닫기, 청록 발사 금지(U5·U5d·U5e)는 그대로다. 절을 지우면 이전 동작 그대로다.
입력 거절(12-06 U8c, mission_input): 입력 프로세스가 거절한 전투 세로 이동은 refund_pitch로 누적·남은 단위에서 뺀다(보낸 세로 이동은
bb.combat_pitch_sent에 적어 알아본다. 도는 교전이면 bb.combat_pitch_owner·combat_pitch_refund를 거쳐 그 잎이 가져간다). bb.input_rest인 동안은
세로 조준·세로 되돌리기를 쉰다(가로는 돈다). 누적 세로 상한은 교전마다의 max_pitch_deg(이어받은 남은 단위 포함, 받아들여진 이동의 셈)다.
돌파(12-06 R17): bb['breakthrough'] {'active': True, 'until_ns'}(breaking_through)인 동안 물러나기·자리 옮기기·제자리 서기는 서지 않는다.

죽음 가드: 1차는 카드 상태다(죽는 화면 dying·사망 화면 death는 게임 화면 부류가 아니라 _can_fire가 거짓). 2차로 체력으로 죽었다고
보면(_hp_dead) 어느 교전도 하지 않는다: 확정 체력 hp가 0 이하이거나, MissionMonitor의 bb.hp_dead(tol보다 큰 체력에서 3초 안에
떨어진 0 읽기 hp_read가 1초 넘게 이어짐, 0.3초 넘는 틈·0보다 큰 읽기는 다시 셈, tol보다 큰 읽기까지 유지)가 참이다.
38차 20261205-163408 145.2~145.8초: HP 0 확정 뒤 죽는 화면의 빨간 글리치를 해골로 읽고 2발 쐈다. 39차 20261205-165235 291~300초의
살아서 0 확정(앞자리를 잃은 읽기)은 hp_number 180b741이 없앴다: main-detect가 32~39차 저장 프레임을 새 HpStabilizer로 다시 센
확정 hp == 0 구간 51개는 모두 사망 믿음 앞에서 끝났고 살아 있는데 0인 구간은 0개였다(12-05 Head가 "hp == 0이면 닫기" 허용).

엄폐물 뒤 적(Head 12-05 U2): 카드 perception.enemy_marker.cover가 있으면 지각이 갈매기표 없는 마름모를 신호 enemy_cover·
enemy_cover_yaw로 낸다. 38차 전투 프레임 45장에서 근거리 적이 이 마름모로만 보였고 해골(갈매기표)이 없어 교전이 끝나자 물러나기가
180도 돌아 등을 보였다. cover_turn_ready → turn_to_cover는 교전할 수 없을 때(enemy_engageable 거짓: 해골이 없거나 양보 중) 그 마름모 쪽으로
가로로만 돈다(yaw x turn_gain, 새 관측마다 한 번, 시점 이동 뒤 LOOK_SETTLE_MS가 지난 관측만, 체력 0이면 돌지 않는다). 카드에 mission.retreat이
있으면 트리가 combat_on(전투 유지, hold_max_ms)과 같이 걸어 서기가 풀린 뒤에는 돌지 않는다(경로 가지와 시점을 다투지 않게). 절대 쏘지 않는다: 이 잎은 move만 보내고, 발사는 enemy_engageable(enemy_seen·
last_seen_ns)이 참일 때 engage_enemy에서만 나온다. enemy_cover는 그 어느 것도 바꾸지 않는다.
블랙보드: bb['combat_cover_turn'] {'frame_id': int} (turn_to_cover만 쓴다, 같은 관측에서 두 번 돌지 않게).
사건: cover_turn{yaw}.

고립 갈매기표(Head 12-05 U3): 39차 20261205-165235(쉬움) 근접 갱 머리 위에는 해골·마름모 없이 갈매기표만 있어 전투 35초 동안 사격 0이었다.
카드 perception.enemy_marker.lone_chevron이 있으면 지각이 해골에 딸리지 않은 고립 갈매기표를 enemy_chevron·_yaw·_pitch 등으로 낸다.
chevron_engageable → engage_chevron은 engage_enemy와 같이 겨누고 쏘되 문이 더 좁다(모두 참이어야 한다): 설정이 다 있고, 발사 조건
(combat is True, 게임 화면: 카드의 dying·death 상태는 게임 화면이 아니다), 확정 체력 hp가 있고 체력으로 죽지 않았고(_hp_dead:
hp 0 이하·bb.hp_dead), 해골이 안 보이고(해골은 engage_enemy),
양보 시간이 지났고, 최근 CHEVRON_HIT_MS 안에 체력이 깎였고(bb.hit_ns, MissionMonitor), 지금 관측의 고립 갈매기표가 같은 자리에서
CHEVRON_STREAK 관측 이어졌다(bb.chevron_track). 교전 중에는 갈매기표를 lost_ms 안에 보았으면 이어 간다. 쏠 때는 그 관측의 갈매기표가
위 조건을 다시 채워야 하고(연속 관측), 쏠 때마다 사건 fire_chevron{x, y, w, h, ring, yaw, pitch, reticle}을 낸다. 본 시각은
bb.combat_engage.chevron_seen_ns(해골의 last_seen_ns와 따로)에 쓴다.
조준선 청록 문(Head 12-05 U5): 카드에 perception.enemy_marker.crosshair가 있으면 지각이 조준선 색 reticle_state('red'|'cyan'|'unknown')와
명중 X hit_confirm을 내고, MissionMonitor가 전투 중 빨강·명중을 본 시각을 bb.aim_good_ns에 쓴다(자리 옮기기의 진척 시각. 발사 문은 이 값을 보지
않는다). 40~42차 갈매기표 발사 303발 중 222발이 조준선 청록(밴 문·방벽·차체, 엄폐물)이었고, 42차는 86~266초 같은 차 앞에서 34발을 모두 차체에
쐈다. 조준선이 청록이면(reticle_state 'cyan') _cyan_blocked다: 그때 표적이 조준선 안이면 enemy_engageable·chevron_engageable이 거짓이고,
교전 중 겨눈 관측이 그러면 쏘지 않고 끝낸다(engage_end reason cyan). 그래서 같은 엄폐물에 서서 쏘지 않고 뒤 가지(마름모 돌기·물러나기·자리
옮기기 mission_relocate)로 넘어간다. 'unknown'은 지금처럼 쏜다(청록 확정일 때만 막는다). 표적이 조준선
밖이거나 표적이 안 보이는 프레임이어도(게임은 조준선이 적 위가 아니면 늘 청록이고 해골 검출률은 30~37%라 한 프레임
빠지는 일이 흔하다. 안 보이는 것만으로 막으면 lost_ms 이어 가기가 죽는다) 청록에 막혔으면 거짓인 때가 둘 있다: 이 전투에서 cyan으로 끝난 뒤 cyan_grace_ms 안(bb.combat_cyan_end_ns. 세로로 어긋난 표적은
돌아 겨누고 cyan으로 끝나며 세로 회전을 되돌려 다시 어긋나므로, 막지 않으면 교전 시작·cyan 끝이 몇 프레임마다 되풀이되고 자리 옮기기가
굶는다), 자리 옮기기가 도는 중(bb.combat_relocate.running, 옆걸음이 표적을 조준선 밖으로 밀어도 끊지 않는다. 마름모 돌기도 같다).
cyan_grace_ms(카드 mission.combat, 기본 CYAN_GRACE_MS)는 이제 앞의 cyan 끝 재진입 억제 창(_cyan_ended_recently)에만 쓴다.
빨강·명중 뒤 청록 유예는 없앴다(Head 12-05 "청록 확정이면 어떤 발사 잎도 쏘지 않는다"): 이전에는 aim_good_ns 뒤 cyan_grace_ms 안이면 청록이라도
쐈다(41차 178.3·179.4초 근접 적 HEADSHOT이 176.05초 빨강 뒤 청록에서 맞은 사례). 48차 20261205-204831 230~237초: 231.45초 빨강 뒤 밴 차체에
맞은 불꽃이 233.63·234.17초 명중 X로 오인되어(조준선은 청록) aim_good_ns가 갱신되고 유예가 236초대까지 늘어, 갈매기표 잎이 청록에서 밴에 16발을
쐈다. 명중 X 오검출이 발사 문을 열지 못하게 청록은 시간 조건 없이 막고, 빨강은 U5c(fire_reticle_red)가 쏜다. 이 41차 사례 같은 청록 명중은 포기한다.
쏠 때마다 bb.combat_fire_ns에 시각을 쓴다(자리 옮기기의 진척 시각).
가드가 먼저 닫히는 길(독립 리뷰 P1): 트리의 guard('mission_combat', enemy_engageable)는 ReactiveSequence라 매 틱 조건을 다시 본다. 겨눈 표적이
조준선 안에서 청록이면 enemy_engageable(_at_cover)이 잎의 _judge보다 먼저 거짓이 되어 잎은 cyan이 아니라 halt(halted)로 끝났고
bb.combat_cyan_end_ns가 안 쓰였다. 그러면 _undo_pitch가 세로를 되돌려 표적이 다시 조준선 밖으로 나가 교전 시작·halt가 3틱마다 되풀이됐다.
그래서 halted로 끝날 때(다른 교전 잎이 넘겨받은 경우는 뺀다) 청록에 막혔고(_cyan_blocked) 이 관측의 표적이 조준선 안이면, 또는
표적이 안 보이고 이 잎이 마지막으로 판단한(_judge) 관측의 표적이 조준선 안이었으면(self._last_aligned) combat_cyan_end_ns도 쓴다
(세로를 되돌리기 전에 판정). 표적이 안 보이는 것만으로는 쓰지 않는다(리뷰 P1: 노출된 적이 한 프레임 빠졌다고 2.5초 막지 않는다).
EngageChevron도 같은 길이다.
붙든 청록과 미세 조준(Head 12-05 U5d): 57차 20261205-224529는 조준선이 청록(엄폐물·배경 위)인데 갈매기표 발사가 6발 나갔다. 청록은 프레임마다
깜박여(243.10 청록, 243.20~243.53 모름, 243.63 청록, 243.73 모름) 모름 틱에 _judge가 쏘았고, 표적은 조준선에서 yaw -2.2, pitch +2.2~3.1도 비켜
있었다(align_deg 5 안이라 바로 쏨, 실제로는 작은 먼 적에서 2~3도 비껴 배경을 쏨). 그래서 _cyan_blocked는 지금 관측이 'cyan'이면 참, 'red'이면 거짓이고,
그 밖('unknown'·없음)이면 붙든 청록일 때 참이다(위의 "'unknown'은 쏜다"는 붙든 청록이 아닐 때만이다). 붙든 청록은 bb.reticle_last(MissionMonitor)가
'cyan'이고 CYAN_HOLD_MS 안이고 그 청록 프레임 뒤에 시점을 돌리지 않은 것이다(actuator.last_look_ns가 그 청록의 t_ns보다 크면 돌린 뒤의 조준선은 다른
곳이라 풀린다). 청록일 때 표적이 FINE_ALIGN_DEG(min(그 값, align_deg)) 밖이면 엄폐물이라고 보지 않고 쏘지 않은 채 미세 조준한다(_at_cover가 열리고
_judge가 _turn을 부른다. 진짜 적이 2~3도 비껴 있으면 조준을 마저 맞춰 빨강이 된 뒤 쏜다). FINE 안이면 지금처럼 cyan으로 끝난다(_finish의 cyan_halt도 같은
기준). 엄폐물 판정(_at_cover의 FINE 안 닫기, _judge의 cyan 끝, _finish의 cyan_halt)은 지금 관측이 청록일 때만 한다(_cyan_now): 붙든 청록만으로 끝내면
combat_cyan_end_ns가 찍혀 시점 회전 없이 걸어 들어온 정당한 표적까지 cyan_grace_ms 동안 막힌다(리뷰 P2). 교전 잎은 _cyan_lock을 둔다: _judge가 표적이 align_deg 안인 관측에서
청록(지금 또는 붙든)을 한 번이라도 보면 켜지고(먼 표적으로 돌기 전 배경 청록은 표적과 무관해 잠그지 않는다) 이어진 빨강(아래 U5e)일 때만 풀린다. 잎이 낸 회전(미세 조준·세로 되돌리기)은 last_look_ns를 청록 프레임보다 늦게 만들어 붙든
청록을 풀므로(실제 런타임은 캡처 -> 판단 -> 송신이라 늘 그렇다, 리뷰 P1) 이 잠금이 그 뒤를 잇는다. 잠금은 bb.combat_cyan_lock{'episode', 't_ns'}에도 써서
(_set_cyan_lock) 같은 전투 안에서 CYAN_HOLD_MS 동안 다음 교전에도 잇는다(_cyan_locked): 앞 교전이 cyan으로 끝나며 세로를 되돌리면 붙든 청록이 풀려 다음 교전
첫 모름 틱에 쏘았다(리뷰 P1 교전 경계). 이어진 빨강이면 둘 다 풀린다. 지금 'cyan'이면 FINE 안은 cyan 끝, FINE 밖은 미세 조준하고
보낼 move가 없으면(세로 상한 등) cyan 끝이다(리뷰 P2-1). 지금 모름·없음이고 잠금이나 붙든 청록이면 쏘지 않는다: FINE 밖은 미세 조준(보낼 move가 없으면 기다림),
FINE 안은 기다린다(쏘지도 끝내지도 않고 budget·lost·가드가 끝을 정한다). fire_chevron 사건은 끝에 발사 틱의 reticle_state('none'이면 신호 없음)를 낸다. fire_reticle_red는 지금 관측이 빨강일 때만 쏘므로 그대로다.
이어진 빨강으로만 잠금 풀기(Head 12-05 U5e): 59차는 조준선이 100 ms 안에 빨강과 청록으로 깜박여 청록 잠금이 빨강 한 관측에 풀리고 갈매기표·교전 발사가
청록 위로 나갔다. 잠금(_cyan_lock 또는 _cyan_locked)이 켜져 있으면 지금 관측이 'red'이고 bb.reticle_red_streak의 frame_id가 지금 obs.frame_id이며
n이 카드 mission.combat.cyan_unlock_streak(기본 CYAN_UNLOCK_STREAK=2) 이상일 때(_red_unlocks)만 풀고 쏜다. 그에 못 미치는 빨강은 잠긴 모름과 같다
(FINE 안은 기다리고 밖은 미세 조준). 교전 사이에는 bb.reticle_last가 잠근 뒤에 찍힌 'red'이고 그 판독의 연속 수 n이 같은 수 이상이어야 _cyan_locked가
거짓이다(모름이 끼면 모니터의 연속 수가 다시 1부터다). 가드가 먼저 닫힌 cyan 끝(halt의 cyan_halt)도 잠금을 켠다: 트리에서는 FINE 안 청록이 잎의
_judge에 닿지 않아, 켜지 않으면 다음 교전이 빨강 한 관측에 쏜다. 잠금이 없으면 지금처럼 빨강 한 관측에 쏜다. cyan_unlock_streak 1이면 U5d 동작
그대로다(빨강 한 관측에 풀리고 cyan_halt는 잠그지 않는다).
탄약 문(Head 12-05 U5 탄약): 43차 탄약이 빈 뒤에도 발사를 163발 눌렀고, 44차는 73발 중 64발이 청록이었다. 카드에 perception.ammo가
있으면 지각이 ammo_mag·ammo_reserve·ammo_empty·ammo_low를 내고, MissionMonitor가 gameplay에서 같은 (mag, reserve) 읽기가 AMMO_CONFIRM_READS 관측
이어지면 bb.ammo_confirmed {'mag','reserve','t_ns'}로 확정해 (0,0)이면 bb.ammo_empty=True(아니면 False)를, 확정이 mag 0·reserve > 0으로 새로
바뀌면 bb.ammo_reload_until_ns(게임 자동 재장전 AMMO_RELOAD_WAIT_MS 대기)를 쓴다. bb.ammo_empty가 True 그 자체면 enemy_engageable·
chevron_engageable은 거짓이고, _fire는 ammo_empty이거나 재장전 대기 중이면 탭하지 않고 True를 돌려준다(교전은 이어진다). 자리 옮기기는
ammo_empty이면 조준선 빨강·발사를 진척으로 치지 않는다(mission_relocate). 카드에 perception.ammo가 없으면 신호도 bb 키도 없어 아무것도 달라지지 않는다.
조준선 빨강 발사(Head 12-05 U5c): 카드 mission.combat.reticle_red가 있으면 해골·갈매기표·마름모가 없어도 조준선이 빨강이면 쏜다. main-detect D2
측정(32~43차 48649장): 쏜 순간 조준선이 빨강이면 0.35초 안 명중 65%(33/51), 청록이면 3%(22/649)였고, 전투 밖 빨강은 막 적대로 바뀐 경비원 2사례,
시민 위 빨강은 0이었다. MissionMonitor가 관측마다 gameplay에서 reticle_state가 'red'이면 bb.reticle_red_streak {'n','frame_id','t_ns'}의 n을 하나
올리고 아니면 0으로 쓴다. reticle_red_ready는 모두 참일 때만 참이다: 설정이 다 있고 카드에 reticle_red 절이 있고, 발사 조건(combat is True, 게임 화면:
카드의 dying·death 상태는 게임 화면이 아니다), 체력으로 죽지 않았고(_hp_dead), 탄약이 비지 않았고(bb.ammo_empty가 True 그 자체가 아님) 재장전 대기
중이 아니고, 지금 관측의 reticle_state가 'red'이고 streak의 frame_id가 지금 obs.frame_id이고 n이 절의 streak(기본 RETICLE_STREAK=2) 이상이다.
fire_reticle_red(즉시형)는 발사 간격(fire_interval_ms)이 지났으면 fire_key를 fire_ms 탭하고(hold 연사 없음) bb.combat_fire_ns에 시각을 쓰고 사건
fire_reticle_red{streak}를 낸다. 마지막 발사 시각 bb.combat_fire_ns는 교전 잎과 공유한다: 교전 잎(해골·갈매기표)의 _fire도 자기 마지막 발사와 이 값 중 늦은 시각으로 간격을
본다(리뷰 P2: 빨강 탭 직후 해골이 정렬돼도, 해골에서 갈매기표로 넘겨받아도 간격 안에서는 쏘지 않는다). 그래서 교전 잎이 방금 쏜 뒤 간격 안이면 탭하지 않는다. 간격 전이면
탭하지 않고 SUCCESS를 돌려 가지를 쥔다(뒤 가지의 자리 옮기기·물러나기가 끼어들지 않게). 조건이 거절되거나 보내기가 거절되면 FAILURE. 시점은 돌리지
않고 이동 키도 누르지 않는다. 청록 발사 금지(U5)는 그대로다(청록이면 조건이 거짓이다).
해골·갈매기표 잎이 서로 넘겨받을 때(ReactiveFallback은 앞 가지를 시작한 뒤에 돌던 가지를 멈춘다) bb.combat_engage.owner가 다른
잎이면 멈춘 잎은 발사 키 release·양보·상태 쓰기를 하지 않고 못 되돌린 세로 회전만 pitch_pending_units에 더한다.
전투 연사(12-06 Head U10, mission_firehold): 카드 mission.combat.fire_hold {"ms", "gap_ms"}가 있으면 누름 시작 문이 열릴 때 단발 탭 대신
fire_key를 ms 동안 누른다(hold 한 번, 다시 보내지 않는다). 문(모두): 발사 조건, 프레임 신선, 체력으로 죽지 않음, 탄약 없음·재장전 대기 아님,
지금 관측의 조준선이 'red'이고 bb.reticle_red_streak의 frame_id가 지금 obs.frame_id이며 n >= HOLD_RED_STREAK, 누르고 있지 않음(발사 키가
눌려 있지 않음), 마지막 누름(누름·단발 탭)이 끝난 뒤 gap_ms. 입력 안전 문(12-06 Head U12, mission_gate.fire_block: 차량·넣은 무기·
조준선 'unknown'이 오래 이어짐)이 닫히면 교전 잎의 _fire는 탭·누름 없이 겨누기만 잇고 조준선 빨강 발사 조건은 거짓이다. _can_fire에는
넣지 않는다(물러나기·서기 같은 비발사 행동은 그대로). 교전 잎은 청록 잠금(U5d·U5e)을 지금처럼 따른 뒤에만 _fire에 온다. 교전 잎은
빨강 연속이 모자라면 단발 탭을 그대로 하고, 연속이 있는데 다른 문이 닫혔으면 기다린다. fire_reticle_red는 누르는 동안·gap 중에는 SUCCESS로
가지를 쥔다. 누르는 동안에는 탭도 새 hold도 보내지 않고 시점 회전은 한다. 놓기는 fire_hold_guard와 교전 잎의 끝·halt(engage_end)다.
"""
from __future__ import annotations

from collections.abc import Mapping
import math
from numbers import Real
from typing import Any, Optional

from agent.bt.registry import Registry
from agent.contracts import MAX_MOVE, MOUSE_KEYS, Intent, Status, resolve
from agent.runtime.leaves import _key, _send_look, look_units
from agent.runtime.mission_firehold import (fire_hold_clause, note_tap, pressing, recoil_deg_per_s,
                                             register_firehold_leaves, release_hold,
                                            since_end_ms, start_hold)
from agent.runtime.mission_gate import fire_block, trigger_block
from agent.runtime.mission_steer import LOOK_SETTLE_MS

SUCCESS, FAILURE, RUNNING = Status.SUCCESS, Status.FAILURE, Status.RUNNING

DEFAULT_FIRE_MS = 80
DEFAULT_FIRE_INTERVAL_MS = 250
DEFAULT_ALIGN_DEG = 2.0
DEFAULT_TURN_GAIN = 0.7
DEFAULT_PITCH_SCALE = 1.0
DEFAULT_MAX_PITCH_DEG = 20.0
DEFAULT_ENGAGE_MS = 1500
DEFAULT_YIELD_MS = 2500
DEFAULT_LOST_MS = 500
COVER_ALIGN_DEG = 5.0                                 # 마름모가 이 안이면 돌지 않고 선다(물러나기는 막힌다)
COVER_STUCK_MIN_YAW = 10.0                            # 이 이상 돌았는데도 cyaw가 그대로면 고정 HUD 오검출 후보
COVER_STUCK_DELTA_DEG = 1.2
COVER_STUCK_MIN_RB_DELTA = 5.0                        # 미니맵 방위가 실제로 이 이상 회전했음이 확인될 때만 고정 HUD로 판정
COVER_STUCK_WINDOW_MS = 1500.0
COVER_STUCK_STREAK = 2
COVER_STUCK_COOLDOWN_MS = 2500.0
RECOIL_KICK_MIN_DEG = 0.5                             # 발사 직후 같은 표적의 최소 상향 반동 인식 각도
RECOIL_KICK_MAX_DEG = 12.0                            # 급격한 표적 전환 오인 방지 상한
RECOIL_CREDIT_CAP_DEG = 8.0                           # 단일 발사당 수평선 보정 최대 각도
RECOIL_SAME_YAW_DEG = 10.0
RECOIL_OBS_MAX_MS = 1500.0
CHEVRON_HIT_MS = 3000                                 # 고립 갈매기표로 쏘려면 이 안에 피격(체력 감소)이 있어야 한다
CHEVRON_STREAK = 2                                    # 고립 갈매기표가 같은 자리에서 이어져야 하는 관측 수
CHEVRON_STANDOFF_MS = 5000.0                          # v5.46 (subgoal): 무피격 장기 교전 대치 시 추적된 갈매기표 조준 허용(U5 청록 발사 금지는 유지)
CYAN_GRACE_MS = 2500                                  # cyan으로 끝난 뒤 이 안이면 조준선 밖 표적도 다시 겨누지 않는다(U5, _cyan_ended_recently)
CYAN_HOLD_MS = 2000                                   # 마지막 청록 판독을 이 안에서는 모름 틱에도 청록으로 붙든다(57차 20261205-224529 243.3·243.6·244.3·150.1초 청록-모름 깜박임)
FINE_ALIGN_DEG = 1.0                                  # 청록에서 표적이 이 안이면 엄폐물로 보고 끝낸다, 밖이면 미세 조준한다(57차 2~3도 비킨 작은 적)
RETICLE_STREAK = 2                                    # 조준선 빨강이 이어져야 쏘는 관측 수의 기본값(U5c, 카드 mission.combat.reticle_red.streak)
CYAN_UNLOCK_STREAK = 2                                # 청록 잠금을 푸는 데 필요한 빨강 연속 관측 수의 기본값(U5e, 카드 mission.combat.cyan_unlock_streak)
HOLD_RED_STREAK = 2                                   # 발사 키를 누르고 있기 시작하려면 필요한 조준선 빨강 연속 관측 수(U10)
MIN_TAP_MS, MAX_TAP_MS = 20, 6000
FRAME_FRESH_MS = 200                                  # 루트 blind 가지(trees.py frame_stale ms=200)와 같은 기준
SURVIVE_DEFAULTS = {'lost_ms': 1200, 'glitch_ms': 400, 'cyan_streak': 2}   # 도는 교전 붙들기(U8c, 카드 mission.combat.survive)
GLITCH_CLASSES = ('loading', 'unknown')               # 믿음이 gameplay일 때 한두 장 튀는 관측 부류. dead·menu 따위는 바로 닫는다
PITCH_SENT_MAX = 32                                   # bb.combat_pitch_sent에 남기는 전투 세로 이동 수


# ---------------------------------------------------------------- 도우미

def _finite(v: Any) -> bool:
    return isinstance(v, Real) and not isinstance(v, bool) and math.isfinite(v)


def _pos(section: dict, name: str, default: float) -> float:
    """양수만 받는다. 없거나 양수가 아니면 기본값."""
    v = section.get(name, default)
    return float(v) if _finite(v) and v > 0 else float(default)


def _signals(ctx) -> dict:
    sig = getattr(ctx.snap.get('obs'), 'signals', None)
    return sig if isinstance(sig, dict) else {}


def survive_clause(section: Any) -> Optional[dict]:
    """mission.combat 절의 survive {'lost_ms', 'glitch_ms', 'cyan_streak'}(빠지거나 틀린 수치는 SURVIVE_DEFAULTS). 절이 없거나 객체가 아니면 None."""
    clause = section.get('survive') if isinstance(section, dict) else None
    if not isinstance(clause, dict):
        return None
    out = {name: _pos(clause, name, default) for name, default in SURVIVE_DEFAULTS.items()}
    n = out['cyan_streak']
    out['cyan_streak'] = int(n) if n >= 1 and n == int(n) else SURVIVE_DEFAULTS['cyan_streak']
    return out


def _config(ctx) -> Optional[dict]:
    """전투 설정. 카드의 mission.combat·perception.enemy_marker·perception.combat이 모두 있고 fire_key가 마우스 버튼일 때만."""
    card = ctx.services.get('card')
    mission_fn = getattr(card, 'mission', None)
    mission = mission_fn() if callable(mission_fn) else None
    section = mission.get('combat') if isinstance(mission, dict) else None
    if not isinstance(section, dict):
        return None
    for getter in ('enemy_marker', 'combat_hud'):
        fn = getattr(card, getter, None)
        if not callable(fn) or fn() is None:
            return None
    fire_key = section.get('fire_key')
    if not isinstance(fire_key, str) or fire_key not in MOUSE_KEYS:
        return None
    fire_ms = section.get('fire_ms', DEFAULT_FIRE_MS)
    if not _finite(fire_ms) or not MIN_TAP_MS <= fire_ms <= MAX_TAP_MS:
        fire_ms = DEFAULT_FIRE_MS
    reticle = section.get('reticle_red')
    reticle_streak = None                                 # 카드에 reticle_red 절이 없으면 조준선 빨강 발사는 꺼진다(U5c)
    if isinstance(reticle, dict):
        streak = reticle.get('streak', RETICLE_STREAK)
        reticle_streak = int(streak) if _finite(streak) and streak >= 1 and streak == int(streak) else RETICLE_STREAK
    unlock = section.get('cyan_unlock_streak', CYAN_UNLOCK_STREAK)
    if not _finite(unlock) or unlock < 1 or unlock != int(unlock):
        unlock = CYAN_UNLOCK_STREAK
    pitch_scale = section.get('pitch_scale', DEFAULT_PITCH_SCALE)
    if not _finite(pitch_scale) or pitch_scale == 0:
        pitch_scale = DEFAULT_PITCH_SCALE
    return {
        'fire_key': fire_key,
        'fire_ms': int(fire_ms),
        'fire_interval_ms': _pos(section, 'fire_interval_ms', DEFAULT_FIRE_INTERVAL_MS),
        'align_deg': _pos(section, 'align_deg', DEFAULT_ALIGN_DEG),
        'turn_gain': _pos(section, 'turn_gain', DEFAULT_TURN_GAIN),
        'pitch_scale': float(pitch_scale),
        'max_pitch_deg': _pos(section, 'max_pitch_deg', DEFAULT_MAX_PITCH_DEG),
        'engage_ms': _pos(section, 'engage_ms', DEFAULT_ENGAGE_MS),
        'yield_ms': _pos(section, 'yield_ms', DEFAULT_YIELD_MS),
        'lost_ms': _pos(section, 'lost_ms', DEFAULT_LOST_MS),
        'cyan_grace_ms': _pos(section, 'cyan_grace_ms', CYAN_GRACE_MS),
        'chevron_hit_ms': _pos(section, 'chevron_hit_ms', CHEVRON_HIT_MS),
        'retreat_delay_ms': _pos(section, 'retreat_delay_ms', 0.0) if _finite(section.get('retreat_delay_ms')) and section.get('retreat_delay_ms') > 0 else 0.0,
        'keep_pitch_in_combat': section.get('keep_pitch_in_combat') is True,
        'reticle_streak': reticle_streak,
        'cyan_unlock_streak': int(unlock),
        'fire_hold': fire_hold_clause(section),           # 절이 없으면 None: 단발 탭만(U10)
        'survive': survive_clause(section),               # 절이 없으면 None: 도는 교전도 시작 문 그대로 본다(U8c)
    }


def _in_gameplay(ctx) -> bool:
    """게임 화면이다: 믿음 부류와 관측 부류가 gameplay이고 bb.forbidden이 아니다. 하나라도 모르면 거짓."""
    if resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    bb = getattr(ctx, 'bb', None)
    if (bb is not None and bb.get('forbidden')) or ctx.snap.get('forbidden'):
        return False
    obs = ctx.snap.get('obs')
    if obs is None:
        return False
    card = ctx.services.get('card')
    state_class = getattr(card, 'state_class', None)
    observed = state_class(obs.state) if callable(state_class) else obs.state
    return observed == 'gameplay'


def _frame_fresh(ctx) -> bool:
    """프레임이 신선하다. 루트의 blind 가지(frame_stale)와 같다: 나이를 모르면(None) 낡은 것, FRAME_FRESH_MS 넘어도 낡은 것."""
    age = ctx.snap.get('frame_age_ms')
    return _finite(age) and age <= FRAME_FRESH_MS


def _can_steer(ctx) -> bool:
    """시점을 돌려도 되는 상황: 게임 화면이고 프레임이 신선하다."""
    return _in_gameplay(ctx) and _frame_fresh(ctx)


def _can_fire(ctx) -> bool:
    """발사해도 되는 상황: 신호 combat이 True 그 자체이고 게임 화면이다."""
    return _signals(ctx).get('combat') is True and _in_gameplay(ctx)


def _state(ctx) -> dict:
    state = getattr(ctx, 'bb', None) and ctx.bb.get('combat_engage')
    return state if isinstance(state, dict) else {}


def _deg(v: Any) -> float:
    return float(v) if _finite(v) else 0.0


def _pending(ctx) -> int:
    """되돌리지 못한 세로 회전의 남은 단위(부호 있음). 없으면 0."""
    v = _state(ctx).get('pitch_pending_units')
    return int(v) if _finite(v) else 0


def _combat_pitch(ctx) -> int:
    """전투 중 교전 사이에 유지 중인 세로 회전 단위(keep_pitch_in_combat 전용). 없으면 0."""
    v = _state(ctx).get('combat_pitch_units')
    return int(v) if _finite(v) else 0


def _set_pending(ctx, units: int, *, clear_combat: bool = False) -> None:
    bb = getattr(ctx, 'bb', None)
    if bb is not None:
        nxt = dict(_state(ctx), pitch_pending_units=int(units))
        if clear_combat and 'combat_pitch_units' in nxt:
            nxt['combat_pitch_units'] = 0
        bb.set('combat_engage', nxt)


def _input_rest(ctx) -> bool:
    """입력 거절이 이어져 웅크리기와 세로 조준을 쉰다(bb.input_rest, mission_input)."""
    bb = getattr(ctx, 'bb', None)
    return bb is not None and bb.get('input_rest') is True


def _note_pitch(ctx, dy: int) -> None:
    """받아들여진(큐에 들어간) 전투 세로 이동을 적는다. 뒤에 입력 프로세스가 거절하면 mission_input이 이 목록으로 알아본다."""
    bb = getattr(ctx, 'bb', None)
    if bb is not None and dy:
        bb.set('combat_pitch_sent', [*(bb.get('combat_pitch_sent') or []), int(dy)][-PITCH_SENT_MAX:])


def refund_pitch(bb, units: int) -> None:
    """거절된 전투 세로 이동만큼 셈을 고친다(units는 -dy). 교전 잎이 도는 중(bb.combat_pitch_owner)이면 그 잎이 가져가게
    bb.combat_pitch_refund에 모으고, 아니면 pitch_pending_units에 바로 더한다(도는 중에 pending에 넣으면 앞의 restore_pitch 가지가 교전을 끊는다)."""
    if bb.get('combat_pitch_owner') is not None:
        bb.set('combat_pitch_refund', int(bb.get('combat_pitch_refund') or 0) + int(units))
        return
    state = bb.get('combat_engage')
    state = state if isinstance(state, dict) else {}
    pending = state.get('pitch_pending_units')
    bb.set('combat_engage', dict(state, pitch_pending_units=(int(pending) if _finite(pending) else 0) + int(units)))


def breaking_through(ctx) -> bool:
    """돌파 중이다(R17, bb['breakthrough'] {'active', 'until_ns'}를 mission_breakaway가 쓴다): active가 True 그 자체이고 until_ns가 유한하고
    지금보다 뒤다. 키가 없거나 모양이 틀리면 거짓."""
    bb = getattr(ctx, 'bb', None)
    state = bb.get('breakthrough') if bb is not None else None
    if not isinstance(state, dict) or state.get('active') is not True:
        return False
    until = state.get('until_ns')
    return _finite(until) and ctx.now_ns < until


def _cyan_blocked(ctx, cfg: dict) -> bool:
    """조준선이 청록이다. 지금 관측 reticle_state가 'cyan'이면 참, 'red'이면 거짓이고, 그 밖('unknown'·없음)이면 붙든 청록(_cyan_held)일 때 참이다.
    빨강·명중 시각(bb.aim_good_ns)이나 유예와 상관없다. 48차 20261205-204831 233.63·234.17초 밴 차체의 불꽃이 명중 X로 오인되어 aim_good_ns가
    갱신되고 유예가 236초대까지 늘어 청록에서 16발을 쐈으므로 유예를 두지 않는다. 57차 20261205-224529는 청록이 프레임마다 깜박여 모름 틱에 쏘았으므로
    마지막 청록 판독을 붙든다. bb가 없으면 지금 관측만 본다. cfg는 호출부와 같은 모양을 지키려고 받는다."""
    state = _signals(ctx).get('reticle_state')
    if state == 'cyan':
        return True
    if state == 'red':
        return False
    return _cyan_held(ctx)


def _cyan_now(ctx) -> bool:
    """지금 관측 reticle_state가 'cyan'이다. 엄폐물 판정(_at_cover의 FINE 안 닫기, _judge의 cyan 끝, _finish의 cyan_halt)은 붙든 청록이 아니라 이것만 본다:
    붙든 청록만으로 닫거나 끝내면 combat_cyan_end_ns가 찍혀 시점 회전 없이 걸어 들어온 정당한 표적까지 cyan_grace_ms 동안 막힌다(U5d 리뷰 P2)."""
    return _signals(ctx).get('reticle_state') == 'cyan'


def _cyan_held(ctx) -> bool:
    """붙든 청록: bb.reticle_last가 'cyan'이고, t_ns가 유한하고 지금까지 0 이상 CYAN_HOLD_MS 이하이고, 그 청록 프레임 뒤에 시점을 돌리지 않았다
    (actuator.last_look_ns가 유한하고 t_ns보다 크면 돌린 뒤의 조준선은 다른 곳이라 붙들지 않는다)."""
    bb = getattr(ctx, 'bb', None)
    last = bb.get('reticle_last') if bb is not None else None
    if not isinstance(last, dict) or last.get('state') != 'cyan':
        return False
    t_ns = last.get('t_ns')
    if not _finite(t_ns) or not 0 <= (ctx.now_ns - t_ns) / 1e6 <= CYAN_HOLD_MS:
        return False
    looked = getattr(getattr(ctx, 'actuator', None), 'last_look_ns', None)
    return not (_finite(looked) and looked > t_ns)


def _cyan_locked(ctx, cfg: dict) -> bool:
    """전투 단위 청록 잠금(bb.combat_cyan_lock {'episode', 't_ns'}, 리뷰 P1 교전 경계): 같은 전투(bb.combat_since_ns)이고 마지막으로 잠근 뒤
    CYAN_HOLD_MS가 안 지났고, 마지막 판독(bb.reticle_last)이 그 뒤에 찍힌 이어진 빨강(연속 수 n이 cyan_unlock_streak 이상, 그 값이 1이면 빨강이면 된다, U5e)이
    아니다. 교전 잎의 _cyan_lock은 교전마다 지워지고 앞 교전의 세로 되돌리기가 붙든 청록을 풀므로, 다음 교전의 첫 모름 틱을 이것이 막는다."""
    bb = getattr(ctx, 'bb', None)
    lock = bb.get('combat_cyan_lock') if bb is not None else None
    if not isinstance(lock, dict) or not _finite(lock.get('t_ns')):
        return False
    since = bb.get('combat_since_ns')
    episode = int(since) if _finite(since) else None
    if lock.get('episode') != episode or not 0 <= (ctx.now_ns - lock['t_ns']) / 1e6 <= CYAN_HOLD_MS:
        return False
    last = bb.get('reticle_last')                     # 교전 사이에 모니터만 본 이어진 빨강도 잠금을 푼다(리뷰 P3, U5e)
    need = cfg['cyan_unlock_streak']                  # 잠금은 빨강이 아닌 관측에서 켜지므로 그 뒤 빨강의 연속은 모두 잠근 뒤에 생겼다
    return not (isinstance(last, dict) and last.get('state') == 'red' and _finite(last.get('t_ns')) and last['t_ns'] > lock['t_ns']
                and (need <= 1 or (_finite(last.get('n')) and last['n'] >= need)))


def _red_unlocks(ctx, cfg: dict) -> bool:
    """지금 관측의 조준선 빨강이 청록 잠금을 풀 만하다(U5e): 지금 'red'이고, cyan_unlock_streak이 1보다 크면 bb.reticle_red_streak의 frame_id가
    지금 obs.frame_id이고 n이 그 이상이다."""
    if _signals(ctx).get('reticle_state') != 'red':
        return False
    need = cfg['cyan_unlock_streak']
    if need <= 1:
        return True
    bb = getattr(ctx, 'bb', None)
    streak = bb.get('reticle_red_streak') if bb is not None else None
    obs = ctx.snap.get('obs')
    return (obs is not None and isinstance(streak, dict) and streak.get('frame_id') == obs.frame_id
            and _finite(streak.get('n')) and streak['n'] >= need)


def _set_cyan_lock(ctx, on: bool) -> None:
    """전투 단위 청록 잠금을 지금 시각으로 켜거나(on) 지운다."""
    bb = getattr(ctx, 'bb', None)
    if bb is None:
        return
    since = bb.get('combat_since_ns')
    bb.set('combat_cyan_lock', {'episode': int(since) if _finite(since) else None, 't_ns': ctx.now_ns} if on else None)


def _fine_deg(cfg: dict) -> float:
    """청록에서 표적이 조준선 위라고 볼 각도: min(FINE_ALIGN_DEG, align_deg)."""
    return min(FINE_ALIGN_DEG, cfg['align_deg'])


_MELEE_FALLBACK_CLASSES = frozenset({'melee', 'knife', 'blade', 'blunt', 'fists', 'unarmed'})
MELEE_REACH_M = 4.6
MELEE_CLOSE_M = 3.8
MELEE_STANDOFF_M = 2.2
MELEE_CYAN_APPROACH_N = 24
MELEE_CYAN_APPROACH_MIN_MS = 2400.0
MELEE_CYAN_SWING_MAX = 4
CYAN_ALIGN_BAIL_N = 4
CYAN_PEEK_MIN_MS = 550.0
HEAD_PEEK_HOLD_MAX_DEG = 5.0
CYAN_BAIL_MIN_MS = 700.0
COVER_PROBE_PITCH_DEG = -5.0
COVER_PROBE_COOLDOWN_MS = 2500.0
COVER_PROBE_HOLD_MS = 750.0
HPBAR_STREAK = 2
HPBAR_TRACK_TTL_MS = 1000.0
CHEVRON_PROACTIVE_MS = 18000.0
SUBGOAL_LOOK_SETTLE_MS = 60.0
RESTORE_UP_MAX_UNITS = 60
RESTORE_DOWN_MAX_UNITS = 260


def _is_subgoal_mode(ctx) -> bool:
    svcs = getattr(ctx, 'services', None)
    return isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None


def _ammo_empty(ctx) -> bool:
    """MissionMonitor가 확정한 탄약 없음(bb.ammo_empty가 True 그 자체, U5 탄약)."""
    bb = getattr(ctx, 'bb', None)
    return bb is not None and bb.get('ammo_empty') is True


def _melee_fallback_active(ctx) -> bool:
    """True in subgoal mode when all ranged ammo is empty and a confirmed melee weapon is drawn.

    v5.31 C2: Bridges 1-frame HUD skin-bleed/dodge/swing dropouts using confirmed ``bb['_weapon_empty_melee']``
    for the current combat episode, unless explicit ammo digits, a confirmed ranged class, vehicle, or
    confirmed holster contradicts it.
    """
    if not _is_subgoal_mode(ctx) or not _ammo_empty(ctx):
        return False
    sigs = _signals(ctx)
    if sigs.get('in_vehicle') is True:
        return False
    if sigs.get('ammo_mag') is not None or sigs.get('ammo_reserve') is not None:
        return False
    wc = sigs.get('weapon_class')
    wc_low = wc.strip().lower() if isinstance(wc, str) else ''
    if wc_low and wc_low != 'unknown' and wc_low not in _MELEE_FALLBACK_CLASSES:
        return False
    if sigs.get('weapon_drawn') is True and wc_low in _MELEE_FALLBACK_CLASSES:
        return True
    bb = getattr(ctx, 'bb', None)
    if bb is None:
        return False
    since = bb.get('combat_since_ns')
    mem = bb.get('_weapon_empty_melee')
    if not (isinstance(mem, Mapping) and mem.get('confirmed') is True and _finite(since) and mem.get('episode') == int(since)):
        return False
    cw = bb.get('combat_weapon')
    if isinstance(cw, Mapping) and cw.get('episode') == int(since) and cw.get('slot') is not None:
        if cw.get('slot') != mem.get('slot'):
            return False
    if isinstance(bb.get('safety_gate'), Mapping):
        return trigger_block(ctx) is None
    return sigs.get('weapon_drawn') is not False


def _melee_in_reach(ctx, max_m: float = MELEE_REACH_M, *, allow_unknown: bool = False) -> bool:
    """Check whether the tracked enemy is within melee swing distance using fresh DepthPerception cues."""
    from agent.perception.depth import threat_cues
    tc = threat_cues(ctx.snap, ctx.now_ns)
    dm = tc.get('threat_dist_m')
    band = tc.get('threat_dist_band')
    if _finite(dm):
        return float(dm) <= max_m
    if band == 'near':
        return True
    if band in ('mid', 'far'):
        return False
    return allow_unknown


def _ammo_reloading(ctx) -> bool:
    """게임 자동 재장전을 기다리는 중이다(now < bb.ammo_reload_until_ns)."""
    bb = getattr(ctx, 'bb', None)
    until = bb.get('ammo_reload_until_ns') if bb is not None else None
    return _finite(until) and ctx.now_ns < until


def _at_cover(ctx, cfg: dict, target: Optional[tuple[float, float]], running: bool = False) -> bool:
    """청록에 막혔고(_cyan_blocked) 표적이 조준선 위(|yaw|·|pitch| <= _fine_deg이고 지금 관측이 청록, _cyan_now, U5d)이거나, 방금 cyan으로
    끝났거나(_cyan_ended_recently) 자리 옮기기가 도는 중이다(_relocating): 겨눈 곳이 엄폐물이다. 앞의 둘은 붙든 청록으로도 막는다(_cyan_blocked 기준).
    표적이 안 보이는 프레임은 청록만으로는 막지 않는다(조준선 밖 표적과 같다). FINE 밖이거나 지금 모름이면 가드가 열려 잎이 미세 조준을 하거나 기다린다.
    running(도는 교전 붙들기, U8c)이고 survive.cyan_streak가 1보다 크면 FINE 안 청록 한 관측으로는 닫지 않는다(잎의 _judge가 세어 끝낸다)."""
    if _melee_fallback_active(ctx):
        return _relocating(ctx) or (not running and _cyan_ended_recently(ctx, cfg))
    use_sg = _is_subgoal_mode(ctx)
    distinct_alt = False
    if use_sg:
        # v5.31 C3: While relocating, never preempt on cyan/unknown flicker — require verified red unlock.
        if _relocating(ctx):
            return not _red_unlocks(ctx, cfg)
        # Prevent cyan<->unknown start-halt churn right after a cyan end until grace expires or red unlocks,
        # except when acquiring a distinct alternate target lane far from every recently cyan-blocked world yaw
        # (still flows through the U5d fine-aligned live-cyan check below).
        if not running and _cyan_ended_recently(ctx, cfg) and not _red_unlocks(ctx, cfg):
            if target is not None and _distinct_from_cyan_yaws(ctx, target[0]):
                distinct_alt = True
            else:
                return True
    if not _cyan_blocked(ctx, cfg):
        return False
    fine = _fine_deg(cfg)
    counted = running and cfg['survive']['cyan_streak'] > 1
    if not counted and target is not None and abs(target[0]) <= fine and abs(target[1]) <= fine and _cyan_now(ctx):
        return True
    if use_sg and running:
        return False  # v5.31 C3: never abort an already-running engage via stale combat_cyan_end_ns
    return (not distinct_alt and _cyan_ended_recently(ctx, cfg)) or _relocating(ctx)


def _relocating(ctx) -> bool:
    """이 전투의 자리 옮기기(mission_relocate)가 도는 중이다."""
    bb = getattr(ctx, 'bb', None)
    state = bb.get('combat_relocate') if bb is not None else None
    return (isinstance(state, dict) and state.get('running') is True
            and _finite(bb.get('combat_since_ns')) and state.get('episode') == int(bb.get('combat_since_ns')))


def _cyan_ended_recently(ctx, cfg: dict) -> bool:
    """이 전투에서 교전이 cyan으로 끝난 뒤(bb.combat_cyan_end_ns) cyan_grace_ms가 안 지났다."""
    bb = getattr(ctx, 'bb', None)
    if bb is None:
        return False
    end, since = bb.get('combat_cyan_end_ns'), bb.get('combat_since_ns')
    return (_finite(end) and _finite(since) and end >= since
            and 0 <= (ctx.now_ns - end) / 1e6 <= cfg['cyan_grace_ms'])


def _skull_target(ctx) -> Optional[tuple[float, float]]:
    signals = _signals(ctx)
    yaw, pitch = signals.get('enemy_yaw'), signals.get('enemy_pitch')
    if signals.get('enemy_seen') is not True or not _finite(yaw) or not _finite(pitch):
        return None
    return float(yaw), float(pitch)


# ---------------------------------------------------------------- 교전 가드의 절

def _running_engage(ctx, cfg: dict, key: str) -> bool:
    """붙들기 절이 있고 본 시각 자리가 key인 교전 잎이 도는 중이다(bb.combat_engage.running, U8c)."""
    return cfg['survive'] is not None and _state(ctx).get('running') == key


def _held_lost_ms(cfg: dict) -> float:
    """도는 교전의 lost 상한."""
    return cfg['lost_ms'] if cfg['survive'] is None else max(cfg['lost_ms'], cfg['survive']['lost_ms'])


def _glitch(ctx, cfg: dict) -> bool:
    """믿음 부류는 gameplay인데 관측 부류만 loading·unknown이고(forbidden 아님) 마지막 gameplay 교전 틱(ok_ns) 뒤 survive.glitch_ms 안이다."""
    if cfg['survive'] is None or resolve(ctx.snap, 'belief.state_class') != 'gameplay':
        return False
    bb = getattr(ctx, 'bb', None)
    obs = ctx.snap.get('obs')
    if obs is None or (bb is not None and bb.get('forbidden')) or ctx.snap.get('forbidden'):
        return False
    state_class = getattr(ctx.services.get('card'), 'state_class', None)
    observed = state_class(obs.state) if callable(state_class) else obs.state
    ok = _state(ctx).get('ok_ns')
    return observed in GLITCH_CLASSES and _finite(ok) and 0 <= (ctx.now_ns - ok) / 1e6 <= cfg['survive']['glitch_ms']


def _body_block(ctx, cfg: Optional[dict]) -> Optional[str]:
    """두 교전 가드의 앞 절. 붙들기와 상관없이 바로 닫는다."""
    if cfg is None:
        return 'config'
    if _signals(ctx).get('combat') is not True:
        return 'combat_off'
    if _hp_dead(ctx):                                     # 죽는 화면(38차 145초): 쏘지 않는다
        return 'dead'
    return 'ammo_empty' if (_ammo_empty(ctx) and not _melee_fallback_active(ctx)) else None


def _yielding(ctx) -> bool:
    until = _state(ctx).get('yield_until_ns')
    return _finite(until) and ctx.now_ns < until


def _seen_within(ctx, cfg: dict, key: str) -> bool:
    """bb.combat_engage[key]에 본 시각이 lost 상한(도는 교전이면 _held_lost_ms) 안이다."""
    seen = _state(ctx).get(key)
    limit = _held_lost_ms(cfg) if _running_engage(ctx, cfg, key) else cfg['lost_ms']
    return _finite(seen) and (ctx.now_ns - seen) / 1e6 <= limit


def _held_within(ctx, cfg: dict) -> bool:
    """도는 갈매기표 교전이 연속 없는 표시를 붙든 시각(bb.combat_engage.chevron_held_ns)이 붙들기 lost 상한 안이다."""
    held = _state(ctx).get('chevron_held_ns')
    return _finite(held) and (ctx.now_ns - held) / 1e6 <= _held_lost_ms(cfg)


def _skull_block(ctx) -> Optional[str]:
    """enemy_engageable이 거짓인 절 이름(위에서부터 처음 걸리는 것). 참이면 None. engage_end의 by도 이 값이다."""
    cfg = _config(ctx)
    block = _body_block(ctx, cfg)
    if block is not None:
        return block
    running = _running_engage(ctx, cfg, 'last_seen_ns')
    if not _in_gameplay(ctx):
        return None if running and _glitch(ctx, cfg) else 'not_gameplay'
    if _yielding(ctx):
        return 'yield'
    if _at_cover(ctx, cfg, _skull_target(ctx), running):
        return 'at_cover'
    if _signals(ctx).get('enemy_seen') is True or _seen_within(ctx, cfg, 'last_seen_ns'):
        return None
    return 'lost'


def _chevron_block(ctx) -> Optional[str]:
    """chevron_engageable이 거짓인 절 이름. 참이면 None."""
    cfg = _config(ctx)
    block = _body_block(ctx, cfg)
    if block is not None:
        return block
    running = _running_engage(ctx, cfg, 'chevron_seen_ns')
    if not _in_gameplay(ctx):
        return None if running and _glitch(ctx, cfg) else 'not_gameplay'
    signals = _signals(ctx)
    if not _finite(signals.get('hp')):
        if running and cfg['survive'] is not None:
            hp_ok = _state(ctx).get('hp_ok_ns')
            if _finite(hp_ok) and 0 <= (ctx.now_ns - hp_ok) / 1e6 <= cfg['survive']['glitch_ms']:
                return None  # bridge 1-frame HP OCR flicker without dropping an active kill streak (firing still checks live hp)
        return 'hp_unread'
    if signals.get('enemy_seen') is True:
        return 'skull_seen'
    if not _chevron_hit_ok(ctx, cfg, running):
        return 'hit_old'
    if _yielding(ctx):
        return 'yield'
    target = _chevron_target(ctx)
    if _at_cover(ctx, cfg, target, running):
        return 'at_cover'
    if (target is not None or (running and (signals.get('enemy_chevron') is True or _held_within(ctx, cfg)))
            or _seen_within(ctx, cfg, 'chevron_seen_ns')):
        return None
    return 'lost'


# ---------------------------------------------------------------- 조건

def enemy_engageable(ctx) -> bool:
    """지금 적을 겨누고 쏠 만하다: 설정이 다 있고, 전투 중이고(combat is True), 게임 화면이고, 양보 시간이 지났고,
    적이 보이거나 lost_ms 안에 보았다. 체력으로 죽었다고 보면(_hp_dead) 거짓. 겨눈 곳이 엄폐물이면(_at_cover, U5) 거짓. 탄약이 없으면(_ammo_empty) 거짓.
    도는 교전은 붙들기(U8c, 모듈 설명)를 따른다. 절은 _skull_block 하나에 있다."""
    return _skull_block(ctx) is None


def pitch_restore_pending(ctx) -> bool:
    """교전이 못 되돌린 세로 회전이 남았고, 지금 되돌려도 된다(설정이 다 있고, 게임 화면, forbidden 아님, 프레임 신선, 입력 거절 쉼 아님,
    이동 잎이 도는 중이 아님: 늦게 온 거절로 생긴 몫이 돌파·물러나기·자리 옮기기를 끊지 않게 이동 뒤에 되돌린다).
    keep_pitch_in_combat이 켜진 경우 combat_pitch_units는 전투가 끝난 뒤(combat is not True)에만 되돌린다."""
    cfg = _config(ctx)
    if cfg is None or not _can_steer(ctx) or _input_rest(ctx) or _move_running(ctx):
        return False
    need = _pending(ctx) != 0 or (_signals(ctx).get('combat') is not True and _combat_pitch(ctx) != 0)
    return need


def _move_running(ctx) -> bool:
    """이 전투의 자리 옮기기·물러나기·빠져나가기 잎이 도는 중이다."""
    bb = getattr(ctx, 'bb', None)
    since = bb.get('combat_since_ns') if bb is not None else None
    if not _finite(since):
        return False
    states = (bb.get(name) for name in ('combat_relocate', 'combat_retreat', 'combat_breakaway'))
    return any(isinstance(state, dict) and state.get('running') is True and state.get('episode') == int(since)
               for state in states)


def restore_pitch(ctx) -> Status:
    """남은 세로 회전의 반대 방향을 MAX_MOVE 크기씩 보내 되돌린다. 발사는 하지 않는다.
    다 보내면 SUCCESS, 보내기가 거절되면 남은 만큼을 두고 FAILURE. 되돌릴 게 없거나 되돌려도 되는 상황이 아니어도 FAILURE."""
    if _config(ctx) is None or not _can_steer(ctx) or _input_rest(ctx):
        return FAILURE
    out_of_combat = _signals(ctx).get('combat') is not True
    raw_cp = _combat_pitch(ctx) if out_of_combat else 0
    svcs = getattr(ctx, 'services', None)
    use_sg = isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
    raw_total = _pending(ctx) + raw_cp
    left = max(-RESTORE_DOWN_MAX_UNITS, min(RESTORE_UP_MAX_UNITS, raw_total)) if (use_sg and out_of_combat and raw_total != 0) else raw_total
    if left == 0:
        if use_sg and out_of_combat and raw_total != 0:
            _set_pending(ctx, 0, clear_combat=True)
            return SUCCESS
        return FAILURE
    while left != 0:
        step = max(-MAX_MOVE, min(MAX_MOVE, -left))
        if not _send_look(ctx, 0, step):
            _set_pending(ctx, left, clear_combat=out_of_combat)
            return FAILURE
        _note_pitch(ctx, step)
        left += step
    _set_pending(ctx, 0, clear_combat=out_of_combat)
    return SUCCESS


def _turn_to_cover_rb(signals: dict) -> Optional[float]:
    if signals.get('route_visible') is not True:
        return None
    rb = signals.get('route_bearing')
    return float(rb) if _finite(rb) else None


def _rb_diff_deg(a: float, b: float) -> float:
    return abs(((a - b) + 180.0) % 360.0 - 180.0)


def _cover_stuck_blocked(ctx, bb, last: Any, yaw_f: float, signals: Mapping[str, Any], src: str) -> bool:
    """True when ``yaw_f`` matches an active stuck-HUD cooldown or trips a new one after verified rotation."""
    if not isinstance(last, dict):
        return False
    cool = last.get('cool_until_ns')
    cool_yaw = last.get('cool_yaw') if _finite(last.get('cool_yaw')) else last.get('yaw')
    if _finite(cool) and ctx.now_ns < cool and _finite(cool_yaw) and abs(yaw_f - float(cool_yaw)) <= COVER_STUCK_DELTA_DEG:
        return True  # v5.32 P1-2 / v5.33 P2: compare against preserved cool_yaw (never clobbered by other turns)
    same_n = last.get('same_n', 0)
    prev_yaw = last.get('yaw')
    prev_t = last.get('t_ns')
    prev_rb = last.get('rb')
    prev_src = last.get('src', 'diamond')
    cur_rb = _turn_to_cover_rb(signals)
    rotated = cur_rb is not None and _finite(prev_rb) and _rb_diff_deg(cur_rb, float(prev_rb)) >= COVER_STUCK_MIN_RB_DELTA
    if (
        prev_src == src
        and rotated
        and _finite(same_n) and same_n >= COVER_STUCK_STREAK
        and _finite(prev_yaw) and abs(float(prev_yaw)) >= COVER_STUCK_MIN_YAW
        and _finite(prev_t) and 0 <= (ctx.now_ns - prev_t) / 1e6 <= COVER_STUCK_WINDOW_MS
        and abs(yaw_f - float(prev_yaw)) <= COVER_STUCK_DELTA_DEG
    ):
        if bb is not None:
            bb.set('combat_cover_turn', dict(
                last,
                cool_until_ns=ctx.now_ns + int(COVER_STUCK_COOLDOWN_MS * 1e6),
                cool_yaw=float(prev_yaw),
            ))
        return True
    return False


def _cover_target(ctx) -> Optional[tuple[float, float, str]]:
    """Return ``(yaw_deg, pitch_deg, src)`` for aim-only cover/turret orientation, or None.

    Legacy mode stays yaw-only (``enemy_cover`` with ``|yaw| > COVER_ALIGN_DEG``, ``pitch=0``).
    Subgoal mode (v5.31 C8) adds elevated ``enemy_cover_pitch``, one bounded upward probe (``-5 deg``)
    when aligned on a non-red pedestal diamond (e.g. turret), and streak-2 ``enemy_hpbar`` fallback.
    """
    cfg = _config(ctx)
    if cfg is None or not _can_fire(ctx) or not _can_steer(ctx) or enemy_engageable(ctx) or _hp_dead(ctx):
        return None
    if _relocating(ctx) and _cyan_blocked(ctx, cfg):  # 옮기는 중에는 청록 엄폐물 쪽으로 다시 돌지 않는다(U5)
        return None
    obs = ctx.snap.get('obs')
    bb = getattr(ctx, 'bb', None)
    last = bb.get('combat_cover_turn') if bb is not None else None
    if obs is None or (isinstance(last, dict) and last.get('frame_id') == obs.frame_id):
        return None
    if EngageEnemy._before_last_look(ctx, obs):
        return None
    signals = _signals(ctx)
    use_sg = _is_subgoal_mode(ctx)
    if use_sg and signals.get('reticle_state') == 'red':
        return None  # v5.32 P1-3: never pull aim off a live red reticle (let RETICLE_STREAK reach 2)
    yaw = signals.get('enemy_cover_yaw')
    if signals.get('enemy_cover') is True and _finite(yaw):
        if use_sg and bb is not None:
            tr_c = bb.get('_hpbar_track')
            if isinstance(tr_c, dict) and tr_c.get('n', 0) != 0:
                bb.set('_hpbar_track', {'fid': obs.frame_id, 'n': 0, 't_ns': ctx.now_ns, 'ep': bb.get('combat_since_ns')})
        yaw_f = float(yaw)
        raw_pitch = signals.get('enemy_cover_pitch')
        pitch_f = float(raw_pitch) if (use_sg and _finite(raw_pitch)) else 0.0
        probe_ns = last.get('probe_ns') if isinstance(last, dict) else None
        probe_holding = (
            use_sg and _finite(probe_ns) and 0 <= (ctx.now_ns - float(probe_ns)) / 1e6 < COVER_PROBE_HOLD_MS
        )
        need_yaw = abs(yaw_f) > COVER_ALIGN_DEG
        need_pitch = use_sg and abs(pitch_f) > COVER_ALIGN_DEG and not _input_rest(ctx)
        # v5.32 P1-3: hold upward probe pitch during COVER_PROBE_HOLD_MS instead of pulling right back down to pedestal
        if probe_holding and 0.0 < pitch_f <= COVER_ALIGN_DEG + abs(COVER_PROBE_PITCH_DEG) + 1.0:
            need_pitch = False
            pitch_f = 0.0
        if not need_yaw and not need_pitch:
            if use_sg and not _move_running(ctx) and not _input_rest(ctx):
                if not (_finite(probe_ns) and 0 <= (ctx.now_ns - float(probe_ns)) / 1e6 < COVER_PROBE_COOLDOWN_MS):
                    return 0.0, COVER_PROBE_PITCH_DEG, 'diamond_probe'
            return None
        if need_yaw and _cover_stuck_blocked(ctx, bb, last, yaw_f, signals, 'diamond'):
            return None
        return yaw_f, (pitch_f if use_sg else 0.0), 'diamond'
    if use_sg and bb is not None and not _move_running(ctx) and signals.get('enemy_hpbar') is True:
        hy, hp = signals.get('enemy_hpbar_yaw'), signals.get('enemy_hpbar_pitch')
        if _finite(hy) and _finite(hp):
            hy_f, hp_f = float(hy), float(hp)
            need_hy = abs(hy_f) > COVER_ALIGN_DEG
            need_hp = abs(hp_f) > COVER_ALIGN_DEG and not _input_rest(ctx)
            tr = bb.get('_hpbar_track')
            fid = obs.frame_id
            ep_cur = bb.get('combat_since_ns')
            fresh_tr = (
                isinstance(tr, dict)
                and tr.get('ep') == ep_cur
                and _finite(tr.get('t_ns'))
                and 0 <= (ctx.now_ns - float(tr['t_ns'])) / 1e6 <= HPBAR_TRACK_TTL_MS
            )
            if fresh_tr and tr.get('fid') == fid:
                hn = int(tr.get('n', 1))
            else:
                hn = (int(tr.get('n', 0)) + 1) if fresh_tr else 1
                bb.set('_hpbar_track', {'fid': fid, 'n': hn, 't_ns': ctx.now_ns, 'ep': ep_cur})
            if hn >= HPBAR_STREAK and (need_hy or need_hp):
                if need_hy and _cover_stuck_blocked(ctx, bb, last, hy_f, signals, 'hpbar'):
                    return None
                return hy_f, hp_f, 'hpbar'
    elif use_sg and bb is not None and 'enemy_hpbar' in signals:
        tr = bb.get('_hpbar_track')
        if isinstance(tr, dict) and tr.get('n', 0) != 0:
            bb.set('_hpbar_track', {'fid': obs.frame_id, 'n': 0, 't_ns': ctx.now_ns, 'ep': bb.get('combat_since_ns')})
    return None


def _cover_yaw(ctx) -> Optional[float]:
    """돌 마름모의 yaw(호환 래퍼)."""
    got = _cover_target(ctx)
    return None if got is None else got[0]


def cover_turn_ready(ctx) -> bool:
    """엄폐물 뒤 적 표시(enemy_cover) 쪽으로 돌 때다(_cover_target)."""
    return _cover_target(ctx) is not None


def turn_to_cover(ctx) -> Status:
    """마름모/HP바 쪽으로 시점을 돌린다(move만, 발사 없음). 이 관측에서는 다시 돌지 않는다. 거절되면 FAILURE."""
    got = _cover_target(ctx)
    if got is None:
        return FAILURE
    yaw, pitch, src = got
    cfg = _config(ctx)
    card = ctx.services.get('card')
    use_sg = _is_subgoal_mode(ctx)
    cur_rb = _turn_to_cover_rb(_signals(ctx))
    bb = getattr(ctx, 'bb', None)
    prev = bb.get('combat_cover_turn') if bb is not None else None
    same_n = 1
    if (
        src in ('diamond', 'hpbar')
        and isinstance(prev, dict)
        and prev.get('src', 'diamond') == src
        and cur_rb is not None and _finite(prev.get('rb'))
        and _rb_diff_deg(cur_rb, float(prev['rb'])) >= COVER_STUCK_MIN_RB_DELTA
        and _finite(prev.get('yaw')) and abs(float(prev['yaw'])) >= COVER_STUCK_MIN_YAW
        and _finite(prev.get('t_ns')) and 0 <= (ctx.now_ns - prev['t_ns']) / 1e6 <= COVER_STUCK_WINDOW_MS
        and abs(yaw - float(prev['yaw'])) <= COVER_STUCK_DELTA_DEG
    ):
        same_n = (int(prev['same_n']) if _finite(prev.get('same_n')) else 1) + 1
    dx = look_units(card, yaw * cfg['turn_gain']) if yaw != 0.0 else 0
    dy = 0
    if use_sg and pitch != 0.0 and not _input_rest(ctx):
        per_unit = look_units(card, 1.0) * cfg['pitch_scale']
        cur_units = _combat_pitch(ctx) if cfg['keep_pitch_in_combat'] else _pending(ctx)
        cur_deg = (cur_units / per_unit) if abs(per_unit) > 1e-6 else 0.0
        gain = 1.0 if src == 'diamond_probe' else cfg['turn_gain']
        limit = cfg['max_pitch_deg']
        target_deg = max(-limit, min(limit, cur_deg + pitch * gain))
        dy = int(round(look_units(card, target_deg - cur_deg) * cfg['pitch_scale']))
        dy = max(-MAX_MOVE, min(MAX_MOVE, dy))
    obs_cur = ctx.snap.get('obs')
    rec = {
        'frame_id': obs_cur.frame_id, 'yaw': yaw, 'src': src, 't_ns': ctx.now_ns, 'same_n': same_n, 'rb': cur_rb,
        'probe_ns': ctx.now_ns if src == 'diamond_probe' else (prev.get('probe_ns') if isinstance(prev, dict) else None),
    }
    if isinstance(prev, dict) and _finite(prev.get('cool_until_ns')) and ctx.now_ns < prev['cool_until_ns']:
        rec['cool_until_ns'] = prev['cool_until_ns']
        prev_cy = prev.get('cool_yaw') if _finite(prev.get('cool_yaw')) else prev.get('yaw')
        if _finite(prev_cy):
            rec['cool_yaw'] = float(prev_cy)
    if bb is not None:
        bb.set('combat_cover_turn', rec)
    if use_sg and dx == 0 and dy == 0:
        return FAILURE
    ok = _send_look(ctx, dx, dy) if dy != 0 else _send_look(ctx, dx)
    if not ok:
        return FAILURE
    if src == 'hpbar' and bb is not None:
        # v5.33: Require HPBAR_STREAK fresh post-turn settled frames before another hpbar snap.
        bb.set('_hpbar_track', {'fid': obs_cur.frame_id, 'n': 0, 't_ns': ctx.now_ns, 'ep': bb.get('combat_since_ns')})
    if dy != 0 and bb is not None:
        _note_pitch(ctx, dy)
        st = dict(_state(ctx))
        if cfg['keep_pitch_in_combat']:
            st['combat_pitch_units'] = _combat_pitch(ctx) + dy
        else:
            st['pitch_pending_units'] = _pending(ctx) + dy
        bb.set('combat_engage', st)
    ev: dict[str, Any] = {'yaw': yaw}
    if use_sg and (dy != 0 or src != 'diamond'):
        ev['pitch'] = round(pitch, 2)
        ev['src'] = src
    ctx.emit('bt', 'cover_turn', ev)
    return SUCCESS


CYAN_WORLD_YAW_MS = 2500.0
CYAN_ALT_MIN_SEP_DEG = 14.0
ALT_CHEV_MATCH_DEG = 6.0
ALT_CHEV_STREAK = 2


def _current_body_yaw(ctx) -> Optional[float]:
    act = getattr(ctx, 'actuator', None)
    total = getattr(act, 'look_dx_total', None)
    svcs = getattr(ctx, 'services', None)
    card = svcs.get('card') if isinstance(svcs, Mapping) else None
    upd = ((card.control('look') if card is not None and callable(getattr(card, 'control', None)) else None) or {}).get('units_per_degree')
    if isinstance(total, int) and not isinstance(total, bool) and _finite(upd) and float(upd) > 0.0:
        return total / float(upd)
    return None


def _fresh_cyan_world_yaws(ctx) -> list[dict]:
    bb = getattr(ctx, 'bb', None)
    raw = bb.get('combat_cyan_world_yaw') if bb is not None else None
    if not isinstance(raw, list):
        return []
    since = bb.get('combat_since_ns')
    min_t = float(since) if _finite(since) else 0.0
    out: list[dict] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        ts, yw = item.get('t_ns'), item.get('yaw')
        if _finite(ts) and _finite(yw) and float(ts) >= min_t and 0.0 <= (ctx.now_ns - float(ts)) / 1e6 <= CYAN_WORLD_YAW_MS:
            out.append({'t_ns': int(ts), 'yaw': float(yw)})
    return out[-3:]


def _record_cyan_world_yaw(ctx) -> None:
    bb = getattr(ctx, 'bb', None)
    byaw = _current_body_yaw(ctx)
    if bb is None or byaw is None:
        return
    entries = [e for e in _fresh_cyan_world_yaws(ctx) if _rb_diff_deg(byaw, e['yaw']) >= CYAN_ALT_MIN_SEP_DEG * 0.6]
    entries.append({'t_ns': int(ctx.now_ns), 'yaw': float(byaw)})
    bb.set('combat_cyan_world_yaw', entries[-3:])


def _yaw_recently_cyan(ctx, rel_yaw: float) -> bool:
    entries = _fresh_cyan_world_yaws(ctx)
    byaw = _current_body_yaw(ctx)
    if entries and byaw is not None:
        wy = byaw + float(rel_yaw)
        return any(_rb_diff_deg(wy, e['yaw']) < CYAN_ALT_MIN_SEP_DEG for e in entries)
    return _cyan_now(ctx) and abs(float(rel_yaw)) <= 10.0


def _distinct_from_cyan_yaws(ctx, rel_yaw: float) -> bool:
    entries = _fresh_cyan_world_yaws(ctx)
    byaw = _current_body_yaw(ctx)
    if not entries or byaw is None:
        return False
    wy = byaw + float(rel_yaw)
    return all(_rb_diff_deg(wy, e['yaw']) >= CYAN_ALT_MIN_SEP_DEG for e in entries)


def _alt_chevron_target(ctx, signals: Mapping[str, Any], primary_yaw: float) -> Optional[tuple[float, float]]:
    """Pick a consecutive-frame alternate lone chevron distinct from the occluded primary lane (subgoal, aim-only)."""
    bb = getattr(ctx, 'bb', None)
    obs = ctx.snap.get('obs')
    alts = signals.get('enemy_chevron_alts')
    if bb is None or obs is None or not isinstance(alts, (list, tuple)) or not alts:
        if bb is not None and bb.get('_alt_chev_track') is not None:
            bb.set('_alt_chev_track', None)
        return None
    cands: list[tuple[float, float]] = []
    for item in alts:
        if isinstance(item, (list, tuple)) and len(item) >= 2 and _finite(item[0]) and _finite(item[1]):
            ay, ap = float(item[0]), float(item[1])
            if abs(ay - primary_yaw) >= 10.0 and not _yaw_recently_cyan(ctx, ay):
                cands.append((ay, ap))
    if not cands:
        bb.set('_alt_chev_track', None)
        return None
    hit_arc = recent_hit_arc_deg(ctx, signals)
    byaw = _current_body_yaw(ctx)
    since = bb.get('combat_since_ns')
    episode = int(since) if _finite(since) else None
    raw_prev = bb.get('_alt_chev_track')
    prev: Optional[Mapping[str, Any]] = None
    if (isinstance(raw_prev, Mapping) and raw_prev.get('episode') == episode
            and _finite(raw_prev.get('t_ns'))
            and 0.0 <= (ctx.now_ns - float(raw_prev['t_ns'])) / 1e6 <= 500.0):
        prev = raw_prev
    prev_exp_y: Optional[float] = None
    if prev is not None and _finite(prev.get('yaw')):
        pdy = (byaw - float(prev['body_yaw'])) if (byaw is not None and _finite(prev.get('body_yaw'))) else 0.0
        prev_exp_y = float(prev['yaw']) - pdy

    def _rank(pt: tuple[float, float]) -> tuple[int, float]:
        ay, ap = pt
        on_hit = 0 if (hit_arc is not None and _rb_diff_deg(ay, hit_arc) <= 35.0) else 1
        hyst = -25.0 if (prev_exp_y is not None and abs(ay - prev_exp_y) <= ALT_CHEV_MATCH_DEG) else 0.0
        return on_hit, ay * ay + ap * ap + hyst

    best_ay, best_ap = min(cands, key=_rank)
    fid = obs.frame_id
    matched = (prev is not None and prev_exp_y is not None and _finite(prev.get('pitch'))
               and abs(best_ay - prev_exp_y) <= ALT_CHEV_MATCH_DEG
               and abs(best_ap - float(prev['pitch'])) <= ALT_CHEV_MATCH_DEG)
    if prev is not None and prev.get('frame_id') == fid and matched:
        n = int(prev.get('n', 0))
    else:
        n = (int(prev.get('n', 0)) + 1) if (matched and prev is not None and prev.get('frame_id') != fid) else 1
        bb.set('_alt_chev_track', {'frame_id': fid, 't_ns': int(ctx.now_ns), 'episode': episode,
                                   'n': n, 'yaw': best_ay, 'pitch': best_ap, 'body_yaw': byaw})
    return (best_ay, best_ap) if n >= ALT_CHEV_STREAK else None


def _in_recorded_cyan_yaws(ctx, rel_yaw: float) -> bool:
    entries = _fresh_cyan_world_yaws(ctx)
    byaw = _current_body_yaw(ctx)
    if not entries or byaw is None:
        return False
    wy = byaw + float(rel_yaw)
    return any(_rb_diff_deg(wy, e['yaw']) < CYAN_ALT_MIN_SEP_DEG for e in entries)


def _chevron_target(ctx) -> Optional[tuple[float, float]]:
    """지금 관측의 고립 갈매기표 조준 (yaw, pitch). 같은 자리에서 CHEVRON_STREAK 관측 이어졌을 때만, 아니면 None."""
    signals = _signals(ctx)
    bb = getattr(ctx, 'bb', None)
    yaw, pitch = signals.get('enemy_chevron_yaw'), signals.get('enemy_chevron_pitch')
    if signals.get('enemy_chevron') is not True or not _finite(yaw) or not _finite(pitch):
        if bb is not None and bb.get('_alt_chev_track') is not None:
            bb.set('_alt_chev_track', None)
        return None
    pyaw = float(yaw)
    if _is_subgoal_mode(ctx):
        recorded_cyan = _in_recorded_cyan_yaws(ctx, pyaw)
        center_cyan = _cyan_now(ctx) and abs(pyaw) <= 10.0
        svcs = getattr(ctx, 'services', None)
        tracker = svcs.get('threat_tracker') if isinstance(svcs, Mapping) else None
        byaw = _current_body_yaw(ctx)
        has_alts = isinstance(signals.get('enemy_chevron_alts'), (list, tuple)) and bool(signals.get('enemy_chevron_alts'))
        if (tracker is not None and byaw is not None and signals.get('reticle_state') != 'red'
                and (has_alts or recorded_cyan or center_cyan)):
            picked = tracker.best_visual_chevron(byaw, ctx.now_ns, exclude_occluded=True)
            if (picked is not None and not _yaw_recently_cyan(ctx, picked[0])
                    and not (_cyan_now(ctx) and abs(picked[0]) <= 10.0)
                    and (not (center_cyan or recorded_cyan) or abs(picked[0] - pyaw) >= 10.0)):
                return picked
        if center_cyan or recorded_cyan:
            alt = _alt_chevron_target(ctx, signals, pyaw)
            if alt is not None:
                return alt
            if recorded_cyan:
                return None
        elif bb is not None and bb.get('_alt_chev_track') is not None:
            bb.set('_alt_chev_track', None)
    track = bb.get('chevron_track') if bb is not None else None
    obs = ctx.snap.get('obs')
    if (not isinstance(track, dict) or obs is None or track.get('frame_id') != obs.frame_id
            or not _finite(track.get('n')) or track['n'] < CHEVRON_STREAK):
        return None
    return pyaw, float(pitch)


def _hp_dead(ctx) -> bool:
    """체력으로 죽었다고 본다: 확정 체력 hp가 유한하고 0 이하이거나, MissionMonitor의 bb.hp_dead가 True 그 자체."""
    hp = _signals(ctx).get('hp')
    if _finite(hp) and hp <= 0:
        return True
    bb = getattr(ctx, 'bb', None)
    return bb is not None and bb.get('hp_dead') is True


def _recent_hit(ctx, window_ms: float = CHEVRON_HIT_MS) -> bool:
    """window_ms 안에 피격(bb.hit_ns)."""
    hit = ctx.bb.get('hit_ns') if getattr(ctx, 'bb', None) is not None else None
    return _finite(hit) and 0 <= (ctx.now_ns - hit) / 1e6 <= window_ms


def _chevron_hit_ok(ctx, cfg: Optional[dict], running: bool = False) -> bool:
    """고립 갈매기표의 피격 문: 시작은 chevron_hit_ms 안 피격, 도는 중(survive)은 최근 사격(CHEVRON_HIT_MS)으로도 유지.
    subgoal 모드 활성 전투(combat is True)에서는 18초 피격·사격 창, 피격 방향 호, 또는 미니맵 경보가 있으면 선제 교전을 허용한다."""
    win = cfg['chevron_hit_ms'] if isinstance(cfg, dict) else CHEVRON_HIT_MS
    if _recent_hit(ctx, win):
        return True
    bb = getattr(ctx, 'bb', None)
    fire_ns = bb.get('combat_fire_ns') if bb is not None else None
    if running and isinstance(cfg, dict) and cfg.get('survive') is not None:
        if _finite(fire_ns) and 0 <= (ctx.now_ns - fire_ns) / 1e6 <= CHEVRON_HIT_MS:
            return True
    svcs = getattr(ctx, 'services', None)
    sigs = _signals(ctx)
    if isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None and sigs.get('combat') is True:
        if _recent_hit(ctx, CHEVRON_PROACTIVE_MS):
            return True
        if _finite(fire_ns) and 0 <= (ctx.now_ns - fire_ns) / 1e6 <= CHEVRON_PROACTIVE_MS:
            return True
        if _finite(sigs.get('hit_direction_deg')) or _finite(sigs.get('threat_alert_dist')):
            return True
        since = bb.get('combat_since_ns') if bb is not None else None
        if _finite(since) and (ctx.now_ns - float(since)) / 1e6 >= CHEVRON_STANDOFF_MS:
            return True
    return False


def recent_hit_arc_deg(ctx, signals: Optional[Mapping[str, Any]] = None, max_age_ms: float = 1_500.0) -> Optional[float]:
    """Return signed hit direction (deg, +right) using live hit_direction_deg or a yaw-compensated subgoal bb cache.

    Invalidates cached arcs once combat_hit_turn rotates past the recorded timestamp so stale pre-turn arcs are not reused.
    """
    def _wrap(v: float) -> float:
        return ((v + 180.0) % 360.0) - 180.0

    sigs = _signals(ctx) if signals is None else signals
    bb = getattr(ctx, 'bb', None)
    act = getattr(ctx, 'actuator', None)
    total = getattr(act, 'look_dx_total', None)
    svcs = getattr(ctx, 'services', None)
    card = svcs.get('card') if isinstance(svcs, Mapping) else None
    upd = ((card.control('look') if card is not None and callable(getattr(card, 'control', None)) else None) or {}).get('units_per_degree')
    cur_yaw = (total / float(upd)) if (isinstance(total, int) and not isinstance(total, bool) and _finite(upd) and float(upd) > 0.0) else None
    raw = sigs.get('hit_direction_deg') if isinstance(sigs, Mapping) else None
    if _finite(raw):
        d = _wrap(float(raw))
        if bb is not None:
            bb.set('_last_hit_arc', {'t_ns': int(ctx.now_ns), 'deg': d, 'yaw': cur_yaw})
        return d
    arc = bb.get('_last_hit_arc') if bb is not None else None
    if not isinstance(arc, Mapping):
        return None
    at, ad, ay = arc.get('t_ns'), arc.get('deg'), arc.get('yaw')
    if not (_finite(at) and _finite(ad)) or not (0.0 <= (ctx.now_ns - float(at)) / 1e6 <= max_age_ms):
        return None
    ht = bb.get('combat_hit_turn')
    ht_ns = ht.get('t_ns') if isinstance(ht, Mapping) else None
    if _finite(ht_ns) and float(ht_ns) >= float(at):
        return None
    d = float(ad)
    if _finite(ay) and cur_yaw is not None:
        d = _wrap(d + (float(ay) - cur_yaw))
    return _wrap(d)


def _chevron_armed(ctx, cfg: Optional[dict] = None, running: bool = False) -> bool:
    """갈매기표 발사의 몸 쪽 문: 확정 체력 hp가 유한하고 체력으로 죽지 않았고(_hp_dead: hp 0 이하·bb.hp_dead), 해골이 보이지 않음,
    chevron_hit_ms 안에 피격(또는 도는 survive 교전 중 최근 사격)."""
    signals = _signals(ctx)
    if not _finite(signals.get('hp')) or _hp_dead(ctx) or signals.get('enemy_seen') is True:
        return False
    return _chevron_hit_ok(ctx, cfg if cfg is not None else _config(ctx), running)


def chevron_engageable(ctx) -> bool:
    """고립 갈매기표로 겨누고 쏠 만하다(모듈 설명의 문 전부). 겨눈 곳이 엄폐물이면(_at_cover, U5) 거짓. 탄약이 없으면(_ammo_empty) 거짓.
    도는 교전은 붙들기(U8c, 모듈 설명)를 따른다. 절은 _chevron_block 하나에 있다."""
    return _chevron_block(ctx) is None


def _reticle_red_n(ctx, cfg: Optional[dict]) -> int:
    """지금 조준선 빨강으로 쏠 수 있으면 빨강 연속 관측 수, 문 하나라도 어긋나면 0(모듈 설명 U5c)."""
    if cfg is None or cfg['reticle_streak'] is None:
        return 0
    melee_fb = _melee_fallback_active(ctx)
    if not _can_fire(ctx) or _hp_dead(ctx) or (_ammo_empty(ctx) and not (melee_fb and _melee_in_reach(ctx, MELEE_REACH_M, allow_unknown=True))) or _ammo_reloading(ctx) or fire_block(ctx) is not None:
        return 0
    if _signals(ctx).get('reticle_state') != 'red':
        return 0
    bb = getattr(ctx, 'bb', None)
    streak = bb.get('reticle_red_streak') if bb is not None else None
    obs = ctx.snap.get('obs')
    if (obs is None or not isinstance(streak, dict) or streak.get('frame_id') != obs.frame_id
            or not _finite(streak.get('n')) or streak['n'] < cfg['reticle_streak']):
        return 0
    return int(streak['n'])


def reticle_red_ready(ctx) -> bool:
    """조준선 빨강으로 쏠 만하다: 카드에 reticle_red 절이 있고 조준선 빨강이 연속 관측이고 발사 조건·생존·탄약 문이 모두 열렸다(_reticle_red_n)."""
    return _reticle_red_n(ctx, _config(ctx)) > 0


def _hold_red(ctx) -> bool:
    """누르고 있기를 할 만한 빨강이다(U10): 지금 'red'이고 bb.reticle_red_streak의 frame_id가 지금 obs.frame_id이며 n >= HOLD_RED_STREAK."""
    if _signals(ctx).get('reticle_state') != 'red':
        return False
    bb = getattr(ctx, 'bb', None)
    streak = bb.get('reticle_red_streak') if bb is not None else None
    obs = ctx.snap.get('obs')
    return (obs is not None and isinstance(streak, dict) and streak.get('frame_id') == obs.frame_id
            and _finite(streak.get('n')) and streak['n'] >= HOLD_RED_STREAK)


def _hold_open(ctx, cfg: dict) -> bool:
    """_hold_red 말고 나머지 누름 시작 문(모듈 설명 U10): 발사 조건, 프레임 신선, 생존, 탄약, 누르고 있지 않음, 마지막 누름 뒤 gap_ms."""
    if not _can_fire(ctx) or not _frame_fresh(ctx) or _hp_dead(ctx) or _ammo_empty(ctx) or _ammo_reloading(ctx):
        return False
    held = getattr(ctx.actuator, 'held', None)             # 아직 눌린 발사 키의 hold는 그 누름의 기한만 늘린다
    if pressing(ctx) or (callable(held) and cfg['fire_key'] in held(ctx.now_ns)):
        return False
    ago = since_end_ms(ctx)
    return ago is None or ago >= cfg['fire_hold']['gap_ms']


def fire_reticle_red(ctx) -> Status:
    """조준선 빨강이면 발사 간격이 지났을 때 fire_key를 fire_ms 탭한다(시점·이동 없음, 사건 fire_reticle_red{streak}).
    간격 전이면 탭하지 않고 SUCCESS(가지를 쥔다). 문이 닫혔거나 보내기가 거절되면 FAILURE.
    카드에 fire_hold 절이 있고 빨강 연속이 HOLD_RED_STREAK 이상이면 탭 대신 누르고 있기를 시작한다(발사 간격 대신 gap_ms,
    누르는 동안과 다른 문이 닫힌 동안은 SUCCESS, U10)."""
    cfg = _config(ctx)
    n = _reticle_red_n(ctx, cfg)
    if n == 0:
        return FAILURE
    hold = cfg['fire_hold']
    if hold is not None and pressing(ctx):
        return SUCCESS
    melee_fb = _melee_fallback_active(ctx)
    if not melee_fb and hold is not None and _hold_red(ctx):
        if not _hold_open(ctx, cfg):
            return SUCCESS
        if not start_hold(ctx, cfg['fire_key'], hold['ms'], None):
            return FAILURE
    else:
        last = ctx.bb.get('combat_fire_ns')                # 교전 잎과 공유하는 마지막 발사 시각
        if _finite(last) and (ctx.now_ns - last) / 1e6 < cfg['fire_interval_ms']:
            return SUCCESS
        if not ctx.actuator.send(Intent('tap', key=cfg['fire_key'], ms=cfg['fire_ms'], tag='fire')):
            return FAILURE
        if hold is not None:
            note_tap(ctx, cfg['fire_ms'])
    ctx.bb.set('combat_fire_ns', ctx.now_ns)
    ctx.bb.set('combat_cyan_end_ns', None)
    ctx.bb.set('combat_cyan_world_yaw', None)
    ctx.emit('bt', 'fire_reticle_red', {'streak': n})
    return SUCCESS


# ---------------------------------------------------------------- 지속형 행동

class EngageEnemy:
    """전투 중 적을 겨눠 쏜다. 지속형이다.

    tick마다 1. 발사 조건(combat is True, 게임 화면)이 아니면 끝(combat_off, FAILURE).
    2. 시작한 지 engage_ms 이상이면 끝(budget, SUCCESS).
    3. 새 관측(frame_id가 바뀜)이고 t_ns > last_look_ns + LOOK_SETTLE_MS(모르면 지난 것으로 본다)일 때만 판단한다.
       적이 보이면 last_seen을 갱신하고, |yaw|·|pitch|가 모두 align_deg 이내면 간격이 지났을 때 fire_key를 fire_ms 탭한다
       (간격 전이면 기다린다). 아니면 시점을 한 번 돌린다(세로 누적은 ±max_pitch_deg로 자른다). 한 관측에 하나만 한다.
       조준선 안인데 지금 청록이면(U5) 쏘지 않고, 표적이 FINE_ALIGN_DEG 안이면 끝(cyan, SUCCESS), 밖이면 미세 조준한다(보낼 move가 없으면 끝). 지금 모름인데
       잠금(_cyan_lock)이나 붙든 청록이면 쏘지 않고 미세 조준하거나 기다린다(U5d, 모듈 설명). 잠금은 이어진 빨강(_red_unlocks, U5e)만 풀고,
       그에 못 미치는 빨강은 잠긴 모름과 같다. 탄약이 없거나(bb.ammo_empty) 재장전을 기다리는
       중이면(bb.ammo_reload_until_ns) 탭하지 않고 이어 간다(U5 탄약).
       카드에 fire_hold 절이 있고 빨강 연속이 있으면 탭 대신 fire_key를 누르고 있는다(U10, 모듈 설명). 끝·halt 때 누르는 중이면 놓는다.
    4. 적이 lost_ms 넘게 안 보이면 끝(lost, SUCCESS). 입력 보내기가 거절되면 끝(refused, FAILURE).
    카드에 survive 절이 있으면 lost 상한·관측 부류 튐(그 틱은 보내지 않고 RUNNING)·청록 연속·표적 없는 틱의 조준선 빨강 발사는 모듈 설명의
    '도는 교전 붙들기'(U8c)를 따른다.
    끝·halt 때 쏜 적이 있으면 fire_key를 떼고, 게임 화면이고 프레임이 신선하면 누적 세로 회전을 되돌리고(못 되돌린 남은 단위는
    bb pitch_pending_units에 두어 restore_pitch가 나중에 되돌린다), now + yield_ms까지 양보 시간을 두고, engage_end를 낸다.
    halt인데 지금 청록이고 표적이 FINE 안이면(표적이 안 보이면 마지막 판단 관측이 그랬을 때만) bb.combat_cyan_end_ns도 쓴다(가드가 먼저
    닫힌 cyan 끝, P1). cyan_unlock_streak이 1보다 크면 이때 청록 잠금도 켠다(U5e).
    한 번 끝난 인스턴스는 더 보내지 않는다. 시작할 때 남은 pitch_pending_units가 있으면 자기 누적에 합치고 0으로 지운다.
    """

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._cfg: Optional[dict] = None
        self._active = False                          # 시작했고 아직 끝나지 않았다
        self._result = FAILURE
        self._t0 = 0
        self._last_frame_id: Optional[int] = None
        self._last_seen: Optional[int] = None
        self._held_ns: Optional[int] = None           # 겨눌 수 없는 표시를 마지막으로 붙든 시각(U8c). 다음 교전의 시작 문에는 쓰지 않는다
        self._last_fire_ns: Optional[int] = None
        self._shots = 0
        self._pressed = False                         # 발사 키를 보냈다(release할 때만 지운다)
        self._pitch_deg = 0.0                         # 이 교전이 누적한 세로 회전(각도, 자르기용)
        self._pitch_units = 0                         # 이 교전이 보낸 세로 이동의 합(단위, 되돌리기용)
        self._cyan = False                            # 겨눈 곳이 엄폐물이라 쏘지 않았다(U5)
        self._last_aligned = False                    # 마지막으로 판단한 관측의 표적이 조준선 안이었다(표적이 없었으면 거짓)
        self._last_fine = False                       # 마지막으로 판단한 관측의 표적이 FINE 안이었다(U5d, cyan_halt용)
        self._cyan_lock = False                       # 이 교전이 조준선 근처 표적에서 청록(지금 또는 붙든)을 본 뒤 아직 이어진 빨강을 못 봤다(U5d, U5e)
        self._cyan_seen_ns: Optional[int] = None      # 이 교전이 조준선 근처에서 청록(지금 또는 붙든)을 마지막으로 본 시각(U5e)
        self._turn_sent = False                       # 마지막 _turn이 move를 실제로 보냈다(U5d)
        self._cyan_n = 0                              # 빨강 없이 센 FINE 안 청록 관측 수(U8c)
        self._cyan_align_n = 0                        # v5.23: align_deg 안 연속 청록 관측 수(무발사 6s 예산 낭비 방지)
        self._cyan_align_since_ns: Optional[int] = None  # v5.31 C10: 18Hz 프레임 수 압축 방지용 경과 시각 기준
        self._melee_cyan_swings = 0                   # v5.24: 유리·벽 너머 근접 헛스윙 연속 상한(P2-3)
        self._head_peek_tried = False                 # v5.21: 엄폐물 뒤 머리 노림 1회 상향 미세 보정 시도 여부
        self._head_peek_active = False                # v5.34: 실제 상향 보정이 나간 현재 표적에만 피치 유지 활성
        self._prev_target_obs: Optional[tuple[int, float, float, int, Optional[int], int]] = None
        self._kite_key: Optional[str] = None
        self._kite_side: str = 'left'
        self._kite_side_ns: Optional[int] = None
        self._kite_back_ms: float = 0.0
        self._kite_back_last_ns: Optional[int] = None
        self._kite_back_cd_until_ns: int = 0

    @staticmethod
    def _kite_restricted_ok(ctx) -> bool:
        """Strictly require live gameplay on both snap and bb.belief for watchdog-restricted keys ('s', 'r')."""
        if not _in_gameplay(ctx):
            return False
        bb = getattr(ctx, 'bb', None)
        bel = bb.get('belief') if bb is not None else None
        if bel is not None and getattr(bel, 'state_class', None) != 'gameplay':
            return False
        return True

    def _release_kite(self, ctx) -> None:
        if self._kite_key is None:
            return
        k = self._kite_key
        self._kite_key = None
        self._kite_back_last_ns = None
        bb = getattr(ctx, 'bb', None)
        if bb is not None and bb.get('_combat_kite_owner') == id(self):
            bb.set('_combat_kite_owner', None)
            bb.set('_combat_kite_key', None)
        # Release 'a'/'d' unconditionally so leaving gameplay never leaves a stuck strafe;
        # watchdog forbids even release('s'/'r') outside verified gameplay.
        if k.lower() not in ('s', 'r') or self._kite_restricted_ok(ctx):
            ctx.actuator.send(Intent('release', key=k, tag='combat_kite'))

    def _step_kite(self, ctx, signals: Mapping[str, Any]) -> None:
        """v5.14–v5.16 active combat footwork (subgoal mode only):
        - Backpedal-kite ('s') against point-blank melee rushers (<= 3.0 m), capped at 900 ms
          before mixing in a 700 ms lateral strafe when a side is open (prevents endlessly backing down stairs).
        - Gentle circle-strafe ('a'/'d') during un-scoped close/mid gunfights (<= 16 m), biased toward
          open depth, offline RL combat_tactics, or walkable minimap route_bearing.
        - Stand steady while ADS-sniping far targets or crouched behind cover.
        - Yield 250 ms after a fresh dodge tap so kiting never cancels dodge's dash key.
        """
        svcs = getattr(ctx, 'services', None)
        if not (isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None):
            return
        bb = getattr(ctx, 'bb', None)
        if bb is None or not _can_fire(ctx) or _hp_dead(ctx) or signals.get('in_vehicle') is True:
            self._release_kite(ctx)
            return
        melee_fb_kite = _melee_fallback_active(ctx)
        if bb.get('crouched') is True or signals.get('stance') == 'crouch':
            if melee_fb_kite and bb.get('crouched') is True:
                # v5.31 C4: stand up before closing in during melee fallback instead of freezing behind cover
                from agent.runtime.mission_crouch import stand_before_move
                stand_before_move(ctx)
                if bb.get('crouched') is True:
                    self._release_kite(ctx)
                    return
            elif not melee_fb_kite:
                self._release_kite(ctx)
                return
        sk = bb.get('combat_skill')
        dodge_ns = sk.get('last', {}).get('dodge') if isinstance(sk, Mapping) and isinstance(sk.get('last'), Mapping) else None
        if _finite(dodge_ns) and 0 <= (ctx.now_ns - int(dodge_ns)) < 250_000_000:
            return
        from agent.perception.depth import depth_cues, threat_cues
        from agent.runtime.mission_ads import ads_active
        tc = threat_cues(ctx.snap, ctx.now_ns)
        dc = depth_cues(ctx.snap, ctx.now_ns)
        sl, sr = dc.get('side_open_left'), dc.get('side_open_right')
        band = tc.get('threat_dist_band')
        dist_m = tc.get('threat_dist_m')
        has_dist = _finite(dist_m)
        hp_f = signals.get('hp_frac')
        if not _finite(hp_f):
            hp_raw = signals.get('hp')
            hfn = getattr(ctx.services.get('card'), 'hp_number', None)
            hspec = hfn() if callable(hfn) else None
            mhp = hspec.get('max_hp') if isinstance(hspec, Mapping) else None
            hp_f = (float(hp_raw) / float(mhp)) if (_finite(hp_raw) and _finite(mhp) and float(mhp) > 0) else None
        reloading_now = _ammo_reloading(ctx) or (isinstance(signals.get('ammo_mag'), int) and not isinstance(signals.get('ammo_mag'), bool) and signals.get('ammo_mag') == 0)
        low_hp_now = _finite(hp_f) and float(hp_f) <= 0.35
        ec = signals.get('enemy_count')
        multi_enemy = isinstance(ec, int) and not isinstance(ec, bool) and ec >= 2
        flank_deg = self._flank_threat_deg(ctx, signals, multi_enemy)
        if multi_enemy or (flank_deg is not None and 60.0 <= abs(flank_deg) <= 115.0):
            back_range_m = 7.5 if (reloading_now or low_hp_now) else 5.5
        else:
            back_range_m = 5.5 if (reloading_now or low_hp_now) else 3.0
        back_cap_ms = 1300.0 if (reloading_now or low_hp_now) else 900.0
        point_blank = (float(dist_m) <= back_range_m) if has_dist else (band == 'near')
        side_escape_ok = (_finite(sl) and float(sl) >= 0.55) or (_finite(sr) and float(sr) >= 0.55)
        use_back = (not melee_fb_kite) and point_blank and (ctx.now_ns >= self._kite_back_cd_until_ns or not side_escape_ok)
        if use_back:
            if self._kite_back_last_ns is not None and ctx.now_ns >= self._kite_back_last_ns:
                self._kite_back_ms += min((ctx.now_ns - self._kite_back_last_ns) / 1e6, 250.0)
            self._kite_back_last_ns = ctx.now_ns
            if self._kite_back_ms >= back_cap_ms and side_escape_ok:
                self._kite_back_ms = 0.0
                self._kite_back_last_ns = None
                self._kite_back_cd_until_ns = ctx.now_ns + 700_000_000
                use_back = False
        else:
            self._kite_back_ms = 0.0
            self._kite_back_last_ns = None
        desired_name: Optional[str] = None
        if melee_fb_kite:
            # v5.23/v5.24: When fighting with a fallback melee weapon (empty ranged ammo), close distance instead of backpedaling
            front_blk = dc.get('front_blocked') is True
            need_close = (has_dist and float(dist_m) > MELEE_STANDOFF_M) or (not has_dist and band != 'near')
            if need_close and not front_blk:
                desired_name = 'forward'
        if desired_name is None and use_back:
            desired_name = 'back'
        elif desired_name is None and not ads_active(ctx) and ((has_dist and float(dist_m) <= 16.0) or band == 'near'):
            side: Optional[str] = None
            if flank_deg is not None:
                away = 'left' if flank_deg > 0.0 else 'right'
                away_open = sl if away == 'left' else sr
                flank_open = sr if away == 'left' else sl
                away_clear = (not _finite(away_open)) or float(away_open) >= 0.32
                flank_far_wider = _finite(away_open) and _finite(flank_open) and (float(flank_open) - float(away_open) >= 0.40)
                if away_clear and not flank_far_wider:
                    side = away
            if side is None and _finite(sl) and _finite(sr):
                diff = round(float(sr) - float(sl), 3)
                if diff >= 0.22:
                    side = 'right'
                elif -diff >= 0.22:
                    side = 'left'
            if side is None:
                from agent.perception.combat_policy_v5 import select_strafe_side
                rl = select_strafe_side(bb.get('combat_tactics'), ctx.now_ns, min_margin=0.12)
                if rl in ('left', 'right'):
                    side = rl
            if side is None and bb.get('blocked') is not True and signals.get('route_visible') is True:
                rb = signals.get('route_bearing')
                if _finite(rb) and 20.0 <= abs(float(rb)) <= 110.0:
                    cand = 'right' if float(rb) > 0.0 else 'left'
                    open_v = sr if cand == 'right' else sl
                    if not _finite(open_v) or float(open_v) >= 0.30:
                        side = cand
            if side is None:
                age_ns = None if self._kite_side_ns is None else (ctx.now_ns - self._kite_side_ns)
                if age_ns is None:
                    self._kite_side_ns = ctx.now_ns
                elif age_ns >= 1_100_000_000 or (bb.get('blocked') is True and age_ns >= 350_000_000):
                    self._kite_side = 'right' if self._kite_side == 'left' else 'left'
                    self._kite_side_ns = ctx.now_ns
                side = self._kite_side
            else:
                self._kite_side = side
                self._kite_side_ns = ctx.now_ns
            desired_name = side
        if desired_name is None:
            self._release_kite(ctx)
            return
        dkey = _key(ctx, desired_name)
        if dkey is None or (dkey.lower() in ('s', 'r') and not self._kite_restricted_ok(ctx)):
            self._release_kite(ctx)
            return
        if self._kite_key is not None and self._kite_key != dkey:
            self._release_kite(ctx)
        if ctx.actuator.send(Intent('hold', key=dkey, ms=240, tag='combat_kite')):
            self._kite_key = dkey
            bb.set('_combat_kite_owner', id(self))
            bb.set('_combat_kite_key', dkey)

    @staticmethod
    def _flank_threat_deg(ctx, signals: Mapping[str, Any], multi_enemy: bool) -> Optional[float]:
        """Return signed relative angle (30..150 deg, +right) of a live/recent lateral threat during subgoal combat."""
        d_hit = recent_hit_arc_deg(ctx, signals, max_age_ms=1_500.0)
        if d_hit is not None and 30.0 <= abs(d_hit) <= 150.0:
            return d_hit
        ey = signals.get('enemy_yaw')
        if multi_enemy or (signals.get('enemy_seen') is True and _finite(ey) and abs(float(ey)) <= 22.0):
            rdeg = signals.get('threat_alert_bearing_deg')
            rdist = signals.get('threat_alert_dist')
            if _finite(rdeg) and (not _finite(rdist) or float(rdist) <= 48.0):
                d = ((float(rdeg) + 180.0) % 360.0) - 180.0
                if 45.0 <= abs(d) <= 145.0:
                    return d
        return None

    def _sync_live_pitch(self, ctx) -> None:
        bb = getattr(ctx, 'bb', None)
        if bb is not None and self._cfg is not None and self._cfg['keep_pitch_in_combat']:
            bb.set('combat_pitch_live', {'owner': id(self), 'units': int(self._pitch_units)})

    def start(self, ctx) -> None:
        self._reset()
        cfg = _config(ctx)
        if cfg is None:
            return
        self._cfg = cfg
        self._active = True
        self._t0 = ctx.now_ns
        bb = getattr(ctx, 'bb', None)
        live_claim = 0
        if bb is not None:
            stale_cl = bb.get('combat_pitch_claimed')
            if isinstance(stale_cl, Mapping) and stale_cl.get('owner') == id(self):
                bb.set('combat_pitch_claimed', None)
        if bb is not None and cfg['keep_pitch_in_combat'] and _signals(ctx).get('combat') is True:
            st_prev = _state(ctx)
            live = bb.get('combat_pitch_live')
            if (isinstance(live, Mapping) and live.get('owner') is not None and live.get('owner') != id(self)
                    and st_prev.get('owner') == live.get('owner') and st_prev.get('reason') == ''
                    and _finite(live.get('units')) and int(live['units']) != 0):
                live_claim = int(live['units'])
                bb.set('combat_pitch_claimed', {'owner': live['owner'], 'units': live_claim})
        carried = _pending(ctx) + ((_combat_pitch(ctx) + live_claim) if cfg['keep_pitch_in_combat'] else 0)
        if carried:
            self._pitch_units = carried
            per_unit = look_units(ctx.services.get('card'), 1.0) * cfg['pitch_scale']
            if per_unit:
                self._pitch_deg = carried / per_unit
        signals = _signals(ctx)
        prior = _state(ctx).get(self.SEEN_KEY)
        target = self._target(ctx, signals)
        self._last_seen = ctx.now_ns if target is not None else (prior if _finite(prior) else ctx.now_ns)
        self._publish(ctx, '', pending=0, combat_pitch=0 if cfg['keep_pitch_in_combat'] else None)
        if bb is not None:
            bb.set('combat_pitch_owner', id(self))
            self._sync_live_pitch(ctx)
        if _can_fire(ctx):
            self._mark_ok(ctx)
        count = signals.get('enemy_count') if self.SEEN_KEY == 'last_seen_ns' else (1 if target is not None else 0)
        yaw, pitch = target if target is not None else (signals.get('enemy_yaw'), signals.get('enemy_pitch'))
        ctx.emit('bt', 'engage_start', {'yaw': _deg(yaw), 'pitch': _deg(pitch), 'count': int(count) if _finite(count) else 0})

    def tick(self, ctx) -> Status:
        if not self._active:
            return self._result
        cfg = self._cfg
        self._absorb_refund(ctx)
        glitch = False
        if not _can_fire(ctx):
            glitch = _signals(ctx).get('combat') is True and not _hp_dead(ctx) and _glitch(ctx, cfg)
            if not glitch:
                return self._finish(ctx, 'combat_off', FAILURE)
        if (ctx.now_ns - self._t0) / 1e6 >= cfg['engage_ms']:
            return self._finish(ctx, 'budget', SUCCESS)
        if glitch:                                        # 튄 관측: 아무것도 보내지 않고 기다린다(U8c)
            return RUNNING
        self._mark_ok(ctx)
        obs = ctx.snap.get('obs')
        if obs is not None and obs.frame_id != self._last_frame_id:
            self._last_frame_id = obs.frame_id
            if not self._before_last_look(ctx, obs):
                if not self._judge(ctx, _signals(ctx)):
                    return self._finish(ctx, 'refused', FAILURE)
                if self._cyan:
                    return self._finish(ctx, 'cyan', SUCCESS)
        seen = self._last_seen if self._held_ns is None else max(self._last_seen, self._held_ns)
        if (ctx.now_ns - seen) / 1e6 > _held_lost_ms(cfg):
            return self._finish(ctx, 'lost', SUCCESS)
        if (cfg['survive'] is not None and self._target(ctx, _signals(ctx)) is None and _reticle_red_n(ctx, cfg) > 0
                and not self._before_last_look(ctx, ctx.snap.get('obs'))):
            bb_f = getattr(ctx, 'bb', None)
            prev_fire = bb_f.get('combat_fire_ns') if bb_f is not None else None
            if fire_reticle_red(ctx) is not SUCCESS:  # 붙들고 있는 동안 뒤의 빨강 발사 가지를 대신한다(U8c)
                return self._finish(ctx, 'refused', FAILURE)
            new_fire = bb_f.get('combat_fire_ns') if bb_f is not None else None
            if _finite(new_fire) and new_fire != prev_fire:
                # v5.31 C6: count survive fire_reticle_red shots so zero_shot/CYAN_ALIGN_BAIL stay accurate
                self._shots += 1
                self._last_fire_ns = int(new_fire)
                self._cyan_align_n = 0
                self._cyan_align_since_ns = None
                self._publish(ctx, '')
        self._step_kite(ctx, _signals(ctx))
        return RUNNING

    def halt(self, ctx) -> None:
        if self._active:
            self._finish(ctx, 'halted', FAILURE)

    @staticmethod
    def _before_last_look(ctx, obs) -> bool:
        """관측 프레임이 마지막 시점 이동 + LOOK_SETTLE_MS(subgoal: 60ms)보다 앞이다. 마지막 시점 이동 시각을 모르면 거짓."""
        looked = getattr(ctx.actuator, 'last_look_ns', None)
        t_ns = getattr(obs, 't_ns', None)
        if not isinstance(looked, (int, float)) or not isinstance(t_ns, (int, float)):
            return False
        svcs = getattr(ctx, 'services', None)
        settle = SUBGOAL_LOOK_SETTLE_MS if (isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None) else LOOK_SETTLE_MS
        return t_ns <= looked + settle * 1_000_000

    SEEN_KEY = 'last_seen_ns'                         # bb.combat_engage에 본 시각을 쓰는 자리

    def _target(self, ctx, signals) -> Optional[tuple[float, float]]:
        """이 관측의 조준 (yaw, pitch). 해골이 보일 때만."""
        return _skull_target(ctx)

    def _on_fire(self, ctx, signals) -> None:
        """발사 탭을 보낸 뒤 부른다."""

    def _block(self, ctx) -> Optional[str]:
        """이 잎의 가드가 지금 닫힌 절. 열려 있으면 None."""
        return _skull_block(ctx)

    def _sustain(self, ctx, signals) -> None:
        """조준할 표적이 없는 관측에서 부른다. 해골 잎은 아무것도 하지 않는다."""

    def _mark_ok(self, ctx) -> None:
        """마지막으로 게임 화면에서 돈 시각(관측 부류·HP OCR 튐을 재는 기준, U8c). 붙들기 절이 없으면 쓰지 않는다."""
        if self._cfg['survive'] is not None and getattr(ctx, 'bb', None) is not None:
            upd = dict(_state(ctx), ok_ns=ctx.now_ns)
            if _finite(_signals(ctx).get('hp')):
                upd['hp_ok_ns'] = ctx.now_ns
            ctx.bb.set('combat_engage', upd)

    def _absorb_refund(self, ctx) -> None:
        """도는 중에 거절이 알려진 세로 이동(bb.combat_pitch_refund)과 넘겨받은 combat_pitch_units를 자기 누적에 반영한다."""
        bb = getattr(ctx, 'bb', None)
        if bb is None:
            return
        per_unit = look_units(ctx.services.get('card'), 1.0) * self._cfg['pitch_scale']
        if self._cfg['keep_pitch_in_combat'] and bb.get('combat_pitch_owner') == id(self):
            handed = _combat_pitch(ctx)
            if handed:
                self._pitch_units += handed
                if per_unit:
                    self._pitch_deg += handed / per_unit
                bb.set('combat_engage', dict(_state(ctx), combat_pitch_units=0))
        units = bb.get('combat_pitch_refund')
        if not _finite(units) or not units:
            self._sync_live_pitch(ctx)
            return
        bb.set('combat_pitch_refund', 0)
        self._pitch_units += int(units)
        if per_unit:
            self._pitch_deg += units / per_unit
        self._sync_live_pitch(ctx)

    def _credit_recoil(self, ctx, yaw: float, pitch: float) -> None:
        """Measure residual upward gun kick on the same target after firing and shift pitch baseline.

        Keeps self._pitch_deg / self._pitch_units aligned with true world horizon so _turn does not
        hit max_pitch_deg and post-combat restore_pitch does not fling the camera into the sky.
        """
        cfg = self._cfg
        if not cfg or not cfg['keep_pitch_in_combat']:
            return
        if _melee_fallback_active(ctx):
            # v5.31 C9: melee swings have no gun kick; skip recoil baseline shift (fixes downward pitch drift)
            self._prev_target_obs = None
            return
        bb = getattr(ctx, 'bb', None)
        raw_fire = bb.get('combat_fire_ns') if bb is not None else None
        cur_fire = int(raw_fire) if _finite(raw_fire) else None
        raw_dx = getattr(ctx.actuator, 'look_dx_total', 0)
        cur_dx = int(raw_dx) if _finite(raw_dx) else 0
        prev = self._prev_target_obs
        if prev is not None and cur_fire is not None and (prev[4] is None or cur_fire > prev[4]):
            p_ns, p_yaw, p_pitch, p_units, _, p_dx = prev
            dt_ms = (ctx.now_ns - p_ns) / 1e6
            card = ctx.services.get('card')
            max_dx = abs(look_units(card, 12.0))
            per_unit = look_units(card, 1.0) * cfg['pitch_scale']
            if (
                0 <= dt_ms <= RECOIL_OBS_MAX_MS
                and abs(yaw - p_yaw) <= RECOIL_SAME_YAW_DEG
                and (max_dx == 0 or abs(cur_dx - p_dx) <= max_dx)
                and abs(per_unit) > 1e-6
            ):
                moved_deg = (self._pitch_units - p_units) / per_unit
                kick_deg = (pitch - p_pitch) + moved_deg
                if RECOIL_KICK_MIN_DEG <= kick_deg <= RECOIL_KICK_MAX_DEG:
                    credit = min(kick_deg, RECOIL_CREDIT_CAP_DEG)
                    new_deg = max(-cfg['max_pitch_deg'], self._pitch_deg - credit)
                    applied = self._pitch_deg - new_deg
                    if applied > 0.0:
                        self._pitch_deg = new_deg
                        self._pitch_units -= int(round(applied * per_unit))
                        self._sync_live_pitch(ctx)
                # v5.5: Bidirectional online per-slot recoil EMA (only after fire_hold bursts, bounded [0.5x, 1.5x] base)
                if bb is not None and dt_ms >= 80.0 and -8.0 <= kick_deg <= RECOIL_KICK_MAX_DEG and abs(kick_deg) >= RECOIL_KICK_MIN_DEG:
                    fh_st = bb.get('fire_hold')
                    fh_end = fh_st.get('end_ns') if isinstance(fh_st, dict) else None
                    from_burst = isinstance(fh_st, dict) and (
                        fh_st.get('active') is True
                        or (_finite(fh_end) and 0.0 <= (ctx.now_ns - float(fh_end)) / 1e6 <= RECOIL_OBS_MAX_MS and fh_st.get('ms', 0) >= 100)
                    )
                    base_rate = recoil_deg_per_s(
                        (ctx.services.get('card').mission() or {}).get('combat')
                        if ctx.services.get('card') is not None else None
                    )
                    if from_burst and base_rate > 0.0:
                        wstate = bb.get('combat_weapon')
                        mstate = bb.get('combat_weapon_melee')
                        slot_src = wstate if isinstance(wstate, dict) else (mstate if isinstance(mstate, dict) else {})
                        if isinstance(wstate, dict) and isinstance(mstate, dict):
                            slot_src = mstate if (mstate.get('last_ns') or -1) > (wstate.get('last_ns') or -1) else wstate
                        slot = str(slot_src.get('slot', '1'))
                        lo_r = max(2.5, base_rate * 0.5)
                        hi_r = min(18.0, base_rate * 1.5)
                        ema_map = dict(bb.get('combat_recoil_ema') or {})
                        prev_rate = float(ema_map.get(slot, base_rate))
                        obs_rate = max(lo_r, min(hi_r, prev_rate + kick_deg * 0.35))
                        ema_map[slot] = round(0.75 * prev_rate + 0.25 * obs_rate, 2)
                        bb.set('combat_recoil_ema', ema_map)
        self._prev_target_obs = (ctx.now_ns, yaw, pitch, self._pitch_units, cur_fire, cur_dx)

    def _judge(self, ctx, signals) -> bool:
        """새로 가라앉은 관측 하나로 쏘거나 돈다(둘 중 하나만). 입력이 거절되면 False."""
        state = signals.get('reticle_state')
        unlocks = _red_unlocks(ctx, self._cfg) or (       # 잎 잠금도 청록을 CYAN_HOLD_MS 넘게 못 봤으면 빨강 한 관측에 푼다(리뷰 P2: 빨강-모름 깜박임 굶주림)
            state == 'red' and self._cyan_lock and self._cyan_seen_ns is not None
            and (ctx.now_ns - self._cyan_seen_ns) / 1e6 > CYAN_HOLD_MS)
        if unlocks:                                       # 이어진 빨강일 때만 청록 잠금이 풀린다(U5d, U5e)
            self._cyan_lock = False
            _set_cyan_lock(ctx, False)
            if getattr(ctx, 'bb', None) is not None:
                ctx.bb.set('combat_cyan_end_ns', None)
                ctx.bb.set('combat_cyan_world_yaw', None)
        if unlocks:                                       # 튄 빨강 한 관측은 청록 수를 지우지 않는다
            self._cyan_n = 0
            self._cyan_align_n = 0
            self._cyan_align_since_ns = None
            self._melee_cyan_swings = 0
            self._head_peek_active = False
        elif state == 'red':
            self._cyan_align_n = 0
            self._cyan_align_since_ns = None
            self._melee_cyan_swings = 0
        target = self._target(ctx, signals)
        if target is None:
            self._last_aligned = False
            self._last_fine = False
            self._sustain(ctx, signals)
            return True
        yaw, pitch = target
        cfg = self._cfg
        self._credit_recoil(ctx, yaw, pitch)
        self._last_seen = ctx.now_ns
        self._publish(ctx, '')
        svcs_j = getattr(ctx, 'services', None)
        use_sg_j = isinstance(svcs_j, Mapping) and svcs_j.get('subgoal_monitor') is not None
        if self._head_peek_active and (
            abs(yaw) > cfg['align_deg'] + 3.0 or pitch < -0.5 or pitch > HEAD_PEEK_HOLD_MAX_DEG
        ):
            self._head_peek_active = False
        peek_pitch_ok = use_sg_j and self._head_peek_active and 0.0 <= pitch <= HEAD_PEEK_HOLD_MAX_DEG
        cyan_locked_j = not unlocks and (self._cyan_lock or _cyan_locked(ctx, cfg))
        peek_align_pitch = peek_pitch_ok and (state == 'cyan' or (cyan_locked_j and state in ('unknown', 'red')))
        self._last_aligned = abs(yaw) <= cfg['align_deg'] and (abs(pitch) <= cfg['align_deg'] or peek_align_pitch)
        self._last_fine = abs(yaw) <= _fine_deg(cfg) and abs(pitch) <= _fine_deg(cfg)
        # v5.5: Opt-in ADS (mouse_right) engage for steady mid/far ranged locks (auto-released by ads_guard)
        from agent.runtime.mission_ads import ads_engage
        ads_engage(ctx, yaw_deg=yaw, aligned_ok=(abs(yaw) <= max(cfg['align_deg'] * 3.0, 16.0)))
        if not self._last_aligned:
            peek_hold_outer = (
                peek_pitch_ok
                and (state == 'cyan' or (cyan_locked_j and state == 'unknown'))
                and abs(yaw) <= cfg['align_deg'] + 3.0
            )
            return self._turn(ctx, yaw, 0.0 if peek_hold_outer else pitch)
        if state == 'cyan' or (state != 'red' and _cyan_held(ctx)):   # 표적이 조준선 근처일 때 본 청록만 잠근다(먼 표적으로 돌기 전 배경 청록은 표적과 무관): 잎이 낸 회전으로는 안 풀린다
            self._cyan_lock = True
            self._cyan_seen_ns = ctx.now_ns
            _set_cyan_lock(ctx, True)                     # 다음 교전까지 CYAN_HOLD_MS 잇는다(리뷰 P1 교전 경계)
        melee_fb = _melee_fallback_active(ctx) if use_sg_j else False
        if melee_fb and _melee_in_reach(ctx, MELEE_CLOSE_M, allow_unknown=(state == 'red')):
            if state == 'cyan' and self._melee_cyan_swings >= MELEE_CYAN_SWING_MAX:
                self._cyan = True
                return True  # v5.24 P2-3: avoid endlessly slashing thin glass/railing at <=3.8 m
            prev_shots = self._shots
            ok = self._fire(ctx, signals)
            if ok and state == 'cyan' and self._shots > prev_shots:
                self._melee_cyan_swings += 1
            return ok
        if state == 'cyan':
            cyan_elapsed_ms = 0.0
            if use_sg_j:
                self._cyan_align_n += 1
                if self._cyan_align_since_ns is None:
                    self._cyan_align_since_ns = ctx.now_ns
                cyan_elapsed_ms = max(0.0, (ctx.now_ns - self._cyan_align_since_ns) / 1e6)
            if melee_fb:
                if self._cyan_align_n >= MELEE_CYAN_APPROACH_N and cyan_elapsed_ms >= MELEE_CYAN_APPROACH_MIN_MS:
                    self._cyan = True
                    return True
                return True if self._last_fine else self._turn(ctx, yaw, pitch)
            head_peek_cover = peek_pitch_ok and abs(yaw) <= _fine_deg(cfg)
            if self._last_fine or head_peek_cover:        # 겨눈 곳이 엄폐물: 쏘지 않고 끝낸다(U5). 붙들기면 연속을 채워서(U8c)
                # v5.21 (subgoal mode): waist-high cover (planters/counters) hides chest at aim_dy_px=33
                # while enemy head peeks ~15 px higher. Try ONE upward micro-nudge (-2.2 deg) before ending cyan;
                # NEVER fires on cyan (keeps _cyan_lock=True until reticle actually turns red!).
                if (use_sg_j and self._last_fine and not self._head_peek_tried and not _input_rest(ctx)):
                    self._head_peek_tried = True
                    if not self._turn(ctx, 0.0, -2.2):
                        return False
                    if self._turn_sent:
                        self._head_peek_active = True
                        return True
                self._cyan_n += 1
                self._cyan = cfg['survive'] is None or self._cyan_n >= cfg['survive']['cyan_streak']
                return True
            # v5.23/v5.27/v5.31 C10: Hybrid frame + elapsed-ms gates so 18 Hz loop never compresses bail windows.
            if use_sg_j and self._shots == 0 and self._cyan_align_n >= CYAN_ALIGN_BAIL_N - 1:
                peek_ok = abs(yaw) <= 2.5 or cyan_elapsed_ms >= CYAN_PEEK_MIN_MS
                if peek_ok and not self._head_peek_tried and not _input_rest(ctx):
                    self._head_peek_tried = True
                    if not self._turn(ctx, 0.0, -2.2):
                        return False
                    if self._turn_sent:
                        self._head_peek_active = True
                        return True
                if self._cyan_align_n >= CYAN_ALIGN_BAIL_N and cyan_elapsed_ms >= CYAN_BAIL_MIN_MS:
                    self._cyan = True
                    return True
            # v5.33/v5.34/v5.36: Preserve upward head-peek elevation while refining horizontal yaw on the same target.
            if not self._turn(ctx, yaw, 0.0 if peek_pitch_ok else pitch):  # 조준선에서 2~3도 비킨 표적: 쏘지 않고 미세 조준한다(U5d)
                return False
            if not self._turn_sent and not _input_rest(ctx):  # 보낼 move가 없다(세로 상한 등): 더 맞출 수 없으니 cyan으로 끝낸다
                self._cyan = True
            return True
        if not unlocks and (self._cyan_lock or _cyan_locked(ctx, cfg)):   # 모름·없음·아직 안 이어진 빨강: 잠긴 청록이면 쏘지 않는다. FINE 밖이면 미세 조준, 안이면 기다린다(끝내지 않는다)
            if peek_pitch_ok and state == 'red' and abs(yaw) <= cfg['align_deg']:
                return True                               # Hold steady on the peeking red head while streak reaches 2!
            if self._last_fine or (peek_pitch_ok and abs(yaw) <= _fine_deg(cfg)):
                return True
            return self._turn(ctx, yaw, 0.0 if peek_pitch_ok else pitch)
        return self._fire(ctx, signals)

    def _fire(self, ctx, signals) -> bool:
        cfg = self._cfg
        melee_fb = _melee_fallback_active(ctx)
        if (_ammo_empty(ctx) and not melee_fb) or _ammo_reloading(ctx):  # 탄약 없음·재장전 대기: 누르지 않고 교전은 잇는다(U5 탄약)
            return True
        if melee_fb and not _melee_in_reach(ctx, MELEE_REACH_M, allow_unknown=(signals.get('reticle_state') == 'red')):
            return True
        if fire_block(ctx) is not None:                    # 입력 안전 문(U12): 누르지 않고 교전은 잇는다
            return True
        hold = cfg['fire_hold']
        if hold is not None and pressing(ctx):             # 누르는 동안에는 탭도 새 hold도 보내지 않는다(U10)
            return True
        if not melee_fb and hold is not None and _hold_red(ctx):
            if not _hold_open(ctx, cfg):
                return True
            self._pressed = True
            if not start_hold(ctx, cfg['fire_key'], hold['ms'], id(self)):
                return False
            self._shot(ctx, signals, melee_fb=melee_fb)
            return True
        last = self._last_fire_ns                          # 자기 마지막 발사와 bb.combat_fire_ns(다른 교전 잎·fire_reticle_red) 중 늦은 시각
        shared = ctx.bb.get('combat_fire_ns') if getattr(ctx, 'bb', None) is not None else None
        if _finite(shared) and (last is None or shared > last):
            last = shared
        if last is not None and (ctx.now_ns - last) / 1e6 < cfg['fire_interval_ms']:
            return True
        self._pressed = True
        if not ctx.actuator.send(Intent('tap', key=cfg['fire_key'], ms=cfg['fire_ms'], tag='fire')):
            return False
        if hold is not None:
            note_tap(ctx, cfg['fire_ms'])
        self._shot(ctx, signals, melee_fb=melee_fb)
        return True

    def _shot(self, ctx, signals, *, melee_fb: bool = False) -> None:
        """발사(탭 또는 누름 시작)를 하나 센다."""
        self._last_fire_ns = ctx.now_ns
        self._shots += 1
        self._cyan_align_n = 0
        self._cyan_align_since_ns = None
        self._publish(ctx, '')
        # v5.27 P2-B: melee fallback cyan whiff swings preserve cadence via _last_fire_ns but do not
        # reset bb.combat_fire_ns, allowing relocate to take over cleanly after MELEE_CYAN_SWING_MAX.
        cyan_whiff = melee_fb and signals.get('reticle_state') == 'cyan' and signals.get('hit_confirm') is not True
        if getattr(ctx, 'bb', None) is not None and not cyan_whiff:
            ctx.bb.set('combat_fire_ns', ctx.now_ns)
            ctx.bb.set('combat_cyan_end_ns', None)
            ctx.bb.set('combat_cyan_world_yaw', None)
        self._on_fire(ctx, signals)

    def _turn(self, ctx, yaw: float, pitch: float) -> bool:
        """시점을 한 번 돌린다. 입력이 거절되면 False. 실제로 move를 보냈는지는 self._turn_sent에 둔다."""
        self._turn_sent = False
        cfg, card = self._cfg, ctx.services['card']
        from agent.runtime.mission_ads import ads_look_scale
        t_scale, p_scale = ads_look_scale(ctx)
        limit = cfg['max_pitch_deg']
        target = max(-limit, min(limit, self._pitch_deg + pitch * cfg['turn_gain'] * p_scale))
        dx = look_units(card, yaw * cfg['turn_gain'] * t_scale)
        dy = int(round(look_units(card, target - self._pitch_deg) * cfg['pitch_scale']))
        dy = max(-MAX_MOVE, min(MAX_MOVE, dy))
        if _input_rest(ctx):                               # 입력 거절이 이어지면 세로 조준은 쉰다(U8c)
            dy, target = 0, self._pitch_deg
        if dx == 0 and dy == 0:
            return True
        if not _send_look(ctx, dx, dy):
            return False
        _note_pitch(ctx, dy)
        self._pitch_deg = target
        self._pitch_units += dy
        self._sync_live_pitch(ctx)
        self._turn_sent = True
        return True

    def _undo_pitch(self, ctx) -> int:
        """누적한 세로 회전을 되돌리고 못 되돌린 남은 단위를 돌려준다. 게임 화면이 아니거나 프레임이 낡았거나 입력 거절 쉼이면 보내지 않는다."""
        left = self._pitch_units
        svcs = getattr(ctx, 'services', None)
        use_sg = isinstance(svcs, Mapping) and svcs.get('subgoal_monitor') is not None
        if use_sg and self._cfg and self._cfg.get('keep_pitch_in_combat') and _signals(ctx).get('combat') is not True and left != 0:
            left = max(-RESTORE_DOWN_MAX_UNITS, min(RESTORE_UP_MAX_UNITS, left))
        if left == 0 or not _can_steer(ctx) or _input_rest(ctx):
            return left
        while left != 0:
            step = max(-MAX_MOVE, min(MAX_MOVE, -left))
            if not ctx.actuator.send(Intent('move', dx=0, dy=step, tag='look')):
                return left
            _note_pitch(ctx, step)
            left += step
        return 0

    def _finish(self, ctx, reason: str, status: Status) -> Status:
        cfg = self._cfg
        owner = _state(ctx).get('owner')
        superseded = owner is not None and owner != id(self)  # 다른 교전 잎이 이미 시작했다(그 잎의 탭·상태를 건드리지 않는다)
        by = None
        if reason == 'halted':                            # 상태를 바꾸기 전에 어느 절이 닫혔는지 본다(U8c)
            by = 'preempted' if superseded else self._block(ctx) or 'preempted'
        self._active = False
        self._result = status
        if not superseded:
            self._absorb_refund(ctx)
        bb_fin = getattr(ctx, 'bb', None)
        if bb_fin is not None and bb_fin.get('combat_pitch_owner') == id(self):
            bb_fin.set('combat_pitch_owner', None)
        if bb_fin is not None:
            live_f = bb_fin.get('combat_pitch_live')
            if isinstance(live_f, Mapping) and live_f.get('owner') == id(self):
                bb_fin.set('combat_pitch_live', None)
        claimed_units = 0
        if superseded and bb_fin is not None:
            cl = bb_fin.get('combat_pitch_claimed')
            if isinstance(cl, Mapping) and cl.get('owner') == id(self) and _finite(cl.get('units')):
                claimed_units = int(cl['units'])
                bb_fin.set('combat_pitch_claimed', None)
        rem_pitch_units = self._pitch_units - claimed_units
        if not superseded and release_hold(ctx, 'engage_end'):  # 누르는 중이면 여기서 놓는다(U10)
            self._pressed = False
        if not superseded:
            self._release_kite(ctx)
            from agent.runtime.mission_ads import ads_release
            ads_release(ctx, reason)
        elif (getattr(ctx, 'bb', None) is not None and self._kite_key is not None
              and (ctx.bb.get('_combat_kite_owner') == id(self) or self._kite_key != ctx.bb.get('_combat_kite_key'))):
            self._release_kite(ctx)
        if self._pressed and not superseded:
            ctx.actuator.send(Intent('release', key=cfg['fire_key'], tag='fire'))
        self._pressed = False
        cyan_halt = False
        if reason == 'halted' and not superseded and getattr(ctx, 'bb', None) is not None and _cyan_now(ctx):
            target = self._target(ctx, _signals(ctx))     # 가드가 먼저 거짓이 된 cyan 끝: 세로를 되돌리기 전에 겨눈 곳을 본다(P1)
            fine = _fine_deg(cfg)
            cyan_halt = (self._last_fine if target is None
                         else abs(target[0]) <= fine and abs(target[1]) <= fine)
        hold_pitch = (
            cfg['keep_pitch_in_combat']
            and reason != 'combat_off'
            and _signals(ctx).get('combat') is True
            and not _hp_dead(ctx)
        )
        if hold_pitch:
            if superseded:
                if bb_fin is not None and rem_pitch_units:
                    bb_fin.set('combat_engage', dict(_state(ctx), combat_pitch_units=_combat_pitch(ctx) + rem_pitch_units))
            else:
                self._publish(
                    ctx, reason,
                    yield_until_ns=ctx.now_ns + int(cfg['yield_ms'] * 1_000_000),
                    pending=_pending(ctx),
                    combat_pitch=_combat_pitch(ctx) + self._pitch_units,
                )
        else:
            svcs_f = getattr(ctx, 'services', None)
            use_sg_f = isinstance(svcs_f, Mapping) and svcs_f.get('subgoal_monitor') is not None
            # v5.27 P2-A: single-path post-combat pitch clamp in restore_pitch (avoid _undo_pitch + restore_pitch double-clamp).
            defer_post_combat = (
                use_sg_f
                and cfg['keep_pitch_in_combat']
                and _signals(ctx).get('combat') is not True
            )
            if superseded:
                if claimed_units:
                    self._pitch_units = rem_pitch_units
                left = self._pitch_units if defer_post_combat else self._undo_pitch(ctx)
                if bb_fin is not None and left:
                    bb_fin.set('combat_engage', dict(_state(ctx), pitch_pending_units=_pending(ctx) + left))
            else:                                         # 시작 때 0으로 썼으니 남은 값은 넘겨준 잎의 몫이다
                left = self._pitch_units if defer_post_combat else self._undo_pitch(ctx)
                carried_combat = _combat_pitch(ctx) if cfg['keep_pitch_in_combat'] else 0
                self._publish(
                    ctx, reason,
                    yield_until_ns=ctx.now_ns + int(cfg['yield_ms'] * 1_000_000),
                    pending=left + _pending(ctx) + carried_combat,
                    combat_pitch=0 if cfg['keep_pitch_in_combat'] else None,
                )
        if (reason == 'cyan' or cyan_halt) and getattr(ctx, 'bb', None) is not None:
            ctx.bb.set('combat_cyan_end_ns', ctx.now_ns)  # _cyan_ended_recently(U5)
            _record_cyan_world_yaw(ctx)
        if cyan_halt and cfg['cyan_unlock_streak'] > 1:
            _set_cyan_lock(ctx, True)                     # 가드가 먼저 닫힌 cyan 끝 뒤의 빨강 한 관측도 쏘지 않는다(U5e)
        data = {'ms': int((ctx.now_ns - self._t0) / 1e6), 'shots': self._shots, 'reason': reason}
        if by is not None:
            data['by'] = by
        ctx.emit('bt', 'engage_end', data)
        return status

    def _publish(
        self,
        ctx,
        reason: str,
        yield_until_ns: Optional[int] = None,
        pending: Optional[int] = None,
        combat_pitch: Optional[int] = None,
    ) -> None:
        bb = getattr(ctx, 'bb', None)
        if bb is None:
            return
        if yield_until_ns is None:
            prior = _state(ctx).get('yield_until_ns')
            yield_until_ns = prior if _finite(prior) else None
        state = {'last_seen_ns': self._last_seen, 'yield_until_ns': yield_until_ns,
                 'shots': self._shots, 'reason': reason, 'owner': id(self),
                 'pitch_pending_units': _pending(ctx) if pending is None else int(pending)}
        if combat_pitch is not None:
            state['combat_pitch_units'] = int(combat_pitch)
        elif 'combat_pitch_units' in _state(ctx):
            state['combat_pitch_units'] = _combat_pitch(ctx)
        if self.SEEN_KEY != 'last_seen_ns':               # 해골의 본 시각은 그대로 두고 자기 자리에 쓴다
            prior = _state(ctx).get('last_seen_ns')
            state['last_seen_ns'] = prior if _finite(prior) else None
            state[self.SEEN_KEY] = self._last_seen
            if self._active and self._held_ns is not None:
                state['chevron_held_ns'] = self._held_ns
        elif _finite(_state(ctx).get('chevron_seen_ns')):
            state['chevron_seen_ns'] = _state(ctx)['chevron_seen_ns']
        if self._cfg['survive'] is not None:              # 도는 교전 붙들기(U8c)
            state['running'] = self.SEEN_KEY if self._active else None
            state['ok_ns'] = _state(ctx).get('ok_ns')
            if _finite(_state(ctx).get('hp_ok_ns')):
                state['hp_ok_ns'] = _state(ctx)['hp_ok_ns']
        bb.set('combat_engage', state)


class EngageChevron(EngageEnemy):
    """고립 갈매기표를 겨눠 쏜다(U3). EngageEnemy와 같고 조준은 _chevron_target(연속 관측), 본 시각은 chevron_seen_ns,
    쏠 때마다 fire_chevron을 낸다. 가드 chevron_engageable(최근 피격·체력 > 0 등)이 매 틱 다시 확인된다."""

    SEEN_KEY = 'chevron_seen_ns'

    def _target(self, ctx, signals) -> Optional[tuple[float, float]]:
        return _chevron_target(ctx) if _chevron_armed(ctx, self._cfg, running=self._active) else None

    def _block(self, ctx) -> Optional[str]:
        return _chevron_block(ctx)

    def _sustain(self, ctx, signals) -> None:
        """붙들기(U8c): 연속이 끊겨 겨눌 수 없는 고립 갈매기표는 이 교전만 붙든다(몸 쪽 문은 그대로, 쏘지도 돌지도 않는다).
        본 시각(chevron_seen_ns)은 늘리지 않는다: 예산으로 끝난 교전이 붙든 표시만으로 다시 시작하지 않게."""
        if self._cfg['survive'] is not None and signals.get('enemy_chevron') is True and _chevron_armed(ctx, self._cfg, running=self._active):
            self._held_ns = ctx.now_ns
            self._publish(ctx, '')

    def _on_fire(self, ctx, signals) -> None:
        ctx.emit('bt', 'fire_chevron', {
            'x': _deg(signals.get('enemy_chevron_x')), 'y': _deg(signals.get('enemy_chevron_y')),
            'w': int(_deg(signals.get('enemy_chevron_w'))), 'h': int(_deg(signals.get('enemy_chevron_h'))),
            'ring': _deg(signals.get('enemy_chevron_ring')),
            'yaw': _deg(signals.get('enemy_chevron_yaw')), 'pitch': _deg(signals.get('enemy_chevron_pitch')),
            'reticle': signals.get('reticle_state') if isinstance(signals.get('reticle_state'), str) else 'none'})


def _visual_aim_spec(ctx) -> Optional[dict]:
    card = ctx.services.get('card') if isinstance(getattr(ctx, 'services', None), dict) else None
    mission = card.mission() if (card is not None and callable(getattr(card, 'mission', None))) else None
    combat = mission.get('combat') if isinstance(mission, dict) else None
    raw = combat.get('visual_aim') if isinstance(combat, dict) else None
    if not isinstance(raw, dict) or raw.get('enabled') is False:
        return None
    return {
        'min_prob': float(_pos(raw, 'min_prob', 0.72)),
        'streak': max(1, int(_pos(raw, 'streak', 2))),
        'max_age_ms': float(_pos(raw, 'max_age_ms', 500.0)),
        'bridge_ms': float(_pos(raw, 'bridge_ms', 1500.0)),
        'max_yaw_deg': float(_pos(raw, 'max_yaw_deg', 48.0)),
        'gain': max(0.1, min(1.0, float(_pos(raw, 'gain', 0.55)))),
    }


def visual_aim_ready(ctx) -> bool:
    """v5.4 Tier-3 aim-only bridge: track visual_enemy_aim_v38 when HUD markers briefly drop in combat.

    NEVER fires a shot; firing stays gated on live red reticle (fire_reticle_red / fire_hold).
    """
    spec = _visual_aim_spec(ctx)
    cfg = _config(ctx)
    if spec is None or cfg is None or not _can_steer(ctx) or _hp_dead(ctx) or (_ammo_empty(ctx) and not _melee_fallback_active(ctx)):
        return False
    signals = _signals(ctx)
    if signals.get('combat') is not True or signals.get('in_vehicle') is True:
        return False
    if signals.get('enemy_seen') is True or signals.get('enemy_chevron') is True:
        return False
    from agent.runtime.mission_weapon import weapon_switch_settling
    if weapon_switch_settling(ctx):
        return False
    bb = getattr(ctx, 'bb', None)
    if bb is None:
        return False
    # v5.11: Never preempt an active combat movement leaf (relocate/retreat/breakaway) with an
    # aim-only visual tracking tick (prevents 100 ms strafe micro-halts seen in Round A).
    for mv_key in ('combat_relocate', 'combat_retreat', 'combat_breakaway'):
        mv_st = bb.get(mv_key)
        if isinstance(mv_st, dict) and mv_st.get('running') is True:
            return False
    # Only bridge right after verified enemy/fire/hit evidence (check real bb keys!)
    recent_ok = False
    eng = _state(ctx)
    ts_cands = [
        bb.get('combat_seen_ns'), bb.get('combat_target_ns'),
        bb.get('combat_fire_ns'), bb.get('hit_ns'), bb.get('aim_good_ns'),
        eng.get('last_seen_ns'), eng.get('chevron_seen_ns'),
    ]
    for ts in ts_cands:
        if _finite(ts) and 0.0 <= (ctx.now_ns - float(ts)) / 1e6 <= spec['bridge_ms']:
            recent_ok = True
            break
    if not recent_ok:
        bb.set('_vis_aim_track', {'fid': None, 'n': 0})
        return False
    va = ctx.snap.get('visual_aim') if isinstance(ctx.snap, dict) else None
    if not isinstance(va, dict):
        va = bb.get('visual_aim')
    if not isinstance(va, dict):
        return False
    vt = va.get('t_ns')
    if not _finite(vt) or (ctx.now_ns - float(vt)) / 1e6 > spec['max_age_ms']:
        return False
    fid = va.get('frame_id')
    # Prevent multi-tick spinning on the exact same 12 Hz visual_aim frame or before look settles
    if fid is not None and bb.get('_vis_aim_last_fid') == fid:
        return False
    last_ns = bb.get('_vis_aim_last_ns')
    if _finite(last_ns) and 0.0 <= (ctx.now_ns - float(last_ns)) / 1e6 < 90.0:
        return False
    prob = va.get('prob')
    yaw = va.get('yaw_deg')
    if not (_finite(prob) and _finite(yaw)) or float(prob) < spec['min_prob']:
        bb.set('_vis_aim_track', {'fid': fid, 'n': 0})
        return False
    tr = bb.get('_vis_aim_track')
    if isinstance(tr, dict) and tr.get('fid') == fid:
        n = int(tr.get('n', 1))
    else:
        n = (int(tr.get('n', 0)) + 1) if isinstance(tr, dict) else 1
        bb.set('_vis_aim_track', {'fid': fid, 'n': n})
    if n < spec['streak']:
        return False
    return cfg['align_deg'] * 0.8 <= abs(float(yaw)) <= spec['max_yaw_deg']


def track_visual_aim(ctx) -> Status:
    """Instant aim-only tracking step toward Tier-3 visual enemy prediction (zero firing).

    Deduplicated per ``frame_id`` with a 90 ms settle guard, clamped to ``max_pitch_deg``,
    and recorded via ``_note_pitch`` so rejected vertical moves are refunded accurately.
    """
    spec = _visual_aim_spec(ctx)
    cfg = _config(ctx)
    if spec is None or cfg is None or not visual_aim_ready(ctx):
        return FAILURE
    bb = ctx.bb
    va = (ctx.snap.get('visual_aim') if isinstance(ctx.snap, dict) else None) or bb.get('visual_aim')
    if not isinstance(va, dict):
        return FAILURE
    yaw = float(va.get('yaw_deg', 0.0))
    pitch = float(va.get('pitch_deg', 0.0)) if _finite(va.get('pitch_deg')) else 0.0
    card = ctx.services['card']
    dx = look_units(card, yaw * spec['gain'])
    st = dict(_state(ctx))
    per_unit = look_units(card, 1.0) * cfg['pitch_scale']
    cur_units = int(st.get('combat_pitch_units') or 0) if cfg['keep_pitch_in_combat'] else int(st.get('pitch_pending_units') or 0)
    max_units = int(round(abs(per_unit) * cfg['max_pitch_deg'])) if abs(per_unit) > 1e-6 else 0
    dp_deg = max(-4.0, min(4.0, pitch * 0.35))
    raw_dy = 0 if _input_rest(ctx) else int(round(look_units(card, dp_deg) * cfg['pitch_scale']))
    if max_units > 0:
        clamped_total = max(-max_units, min(max_units, cur_units + raw_dy))
        dy = clamped_total - cur_units
    else:
        dy = 0
    dy = max(-MAX_MOVE, min(MAX_MOVE, dy))
    if dx == 0 and dy == 0:
        return FAILURE
    if not _send_look(ctx, dx, dy):
        return FAILURE
    bb.set('_vis_aim_last_fid', va.get('frame_id'))
    bb.set('_vis_aim_last_ns', ctx.now_ns)
    if dy != 0:
        _note_pitch(ctx, dy)
        if cfg['keep_pitch_in_combat']:
            st['combat_pitch_units'] = cur_units + dy
        else:
            st['pitch_pending_units'] = cur_units + dy
        bb.set('combat_engage', st)
    ctx.emit('bt', 'visual_aim_track', {
        'prob': round(float(va.get('prob', 0.0)), 3),
        'yaw': round(yaw, 1),
        'pitch': round(pitch, 1),
        'dx': dx,
        'dy': dy,
    })
    return SUCCESS


def register_combat_leaves(registry: Registry) -> None:
    registry.register_condition('enemy_engageable', enemy_engageable)
    registry.register_action('engage_enemy', EngageEnemy)
    registry.register_condition('pitch_restore_pending', pitch_restore_pending)
    registry.register_action('restore_pitch', restore_pitch, instant=True)
    registry.register_condition('cover_turn_ready', cover_turn_ready)
    registry.register_condition('chevron_engageable', chevron_engageable)
    registry.register_action('engage_chevron', EngageChevron)
    registry.register_action('turn_to_cover', turn_to_cover, instant=True)
    registry.register_condition('reticle_red_ready', reticle_red_ready)
    registry.register_action('fire_reticle_red', fire_reticle_red, instant=True)
    registry.register_condition('visual_aim_ready', visual_aim_ready)
    registry.register_action('track_visual_aim', track_visual_aim, instant=True)
    from agent.runtime.mission_ads import ads_enabled, ads_guard
    registry.register_condition('ads_enabled', ads_enabled)
    registry.register_action('ads_guard', ads_guard, instant=True)
    register_firehold_leaves(registry)
    from agent.runtime.mission_retreat import register_retreat_leaves     # mission_retreat이 이 모듈을 가져오므로 늦게 가져온다
    register_retreat_leaves(registry)
