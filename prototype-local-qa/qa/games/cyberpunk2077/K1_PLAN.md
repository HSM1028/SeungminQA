# 사이버펑크 2077: K1 이후 카드 반영 계획

공통 구조·자료 위치·순서는 `qa/games/gta5/K1_PLAN.md` §1~§3. 도구는 `agent/spikes/l3_labels.py`.

| 상태 | 부류 | 규칙(detect) | kNN | 근거·주의 |
|---|---|---|---|---|
| new_game, load_list, quit_confirm | forbidden | 템플릿: 각 화면의 제목 글자(NEW GAME 생성 화면, LOAD GAME 목록, 종료 확인 창) | 예 | 금지라 규칙과 kNN 둘 다, states 맨 앞. new_game은 수집하지 않기로 했으니(런북) 템플릿을 만들 수 없다. 사용자와 H가 생성 화면 프레임을 따로 찍을지 정하기 전까지 감지 없이 남고 평가에서 빠졌다고 카드 notes에 적는다 |
| main_menu | menu | 템플릿: 왼쪽 메뉴 목록의 CONTINUE 글자 | 예 | **Continue 좌표(0.13, 0.31)를 이 프레임으로 맞춘다.** 템플릿 위치가 곧 클릭 좌표의 근거다 |
| intro_splash | menu | 없음 | 예 | 로고 영상은 어두워 loading의 dark_gt에 먼저 걸릴 수 있다. 평가에서 본다 |
| death | dead | 템플릿: 사망 메뉴의 LOAD LAST SAVE 글자 | 예 | Load Last Save 좌표도 이 프레임으로 맞춘다 |
| dialogue | dialog | 템플릿 또는 hsv_frac: 오른쪽 아래 노란 선택지 상자 | 예 | 선택지 상자의 색(노랑)이 뚜렷하면 hsv_frac |
| holocall | gameplay | 없음 | 예 | gameplay 부류라 틀려도 행동이 같다. 라벨은 둔다(보고용) |
| pause_menu, hub_menu | menu | 없음 | 예 | 전체 화면이 바뀐다. kNN |
| loading | loading | `dark_gt 0.96` 유지 | 예 | |
| cutscene | cutscene | `letterbox` 유지 | 예 | 브레인댄스 화면은 따로 라벨이 필요하면 상태를 늘린다 |
| gameplay | gameplay | default | 예 | 낮·밤, 실내·거리 |

- 클릭 좌표 두 개(Continue, Load Last Save)를 프레임으로 맞추기 전에는 입력 실행을 하지 않는다.
- `screen.hud_rois`와 `perception.motion_roi.exclude`를 프레임으로 맞춘다.
