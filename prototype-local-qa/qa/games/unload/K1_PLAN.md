# 언로드: K1 이후 카드 반영 계획

공통 구조·자료 위치·순서는 `qa/games/gta5/K1_PLAN.md` §1~§3. 도구는 `agent/spikes/l3_labels.py`. 사용자 답(NOTES.md §3)에 따라 상태·전이가 바뀔 수 있다.

| 상태 | 부류 | 규칙(detect) | kNN | 근거·주의 |
|---|---|---|---|---|
| quit_confirm, leave_confirm, bug_report | forbidden | 템플릿: 확인 창·버그 리포트 창의 제목 | 예 | 금지라 규칙과 kNN 둘 다, states 맨 앞. 런북대로 열고 Esc로 닫아 프레임을 모은다 |
| join_flow, steam_invite | forbidden | 템플릿(프레임이 있으면) | 프레임이 있으면 | Steam을 끄면 나오지 않는다. 프레임이 없으면 템플릿도 못 만드니 감지 없이 남고 평가에서 빠졌다고 카드 notes에 적는다 |
| main_menu | menu | 템플릿: 왼쪽 위 UNLOAD 로고 | 예 | 로고는 메인 메뉴에만 있다(추정) |
| host_popup, nickname_prompt | menu | 템플릿: 팝업 제목 / `[ NICKNAME ]` | 예 | LAN·입장 단추 좌표를 이 프레임으로 맞춘다 |
| lobby | menu | 템플릿: 'CAM-01 LOBBY' 글자 | 예 | 근무 시작 단추 좌표를 맞춘다 |
| pause_menu, settings | menu | 없음 | 예 | |
| spectate | dead | 템플릿: 'Spectating / 관전 중' 글자 | 예 | 언어에 따라 템플릿이 다르다(`ocr_lang`과 함께 정한다) |
| game_over | dead | hsv_frac 또는 템플릿: "YOU'RE FIRED" 화면 | 예 | |
| settlement_report | cutscene | 없음 | 예 | |
| loading | loading | `dark_gt 0.96` 유지 | 예 | 실내 어두운 구역을 loading으로 보는지 평가에서 본다 |
| cutscene | cutscene | `letterbox` 유지 | 프레임이 있으면 | |
| gameplay | gameplay | default | 예 | 베이스캠프 여러 구역 |

- 메뉴 클릭 좌표 여섯 개(NOTES.md §2)를 프레임으로 맞추기 전에는 에이전트가 메뉴를 누르는 입력 실행을 하지 않는다.
