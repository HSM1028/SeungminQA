# CGW 화면 캡처 목록

시나리오의 상태 정의, 버튼 글자, 클릭 위치를 실제 화면에 맞추는 데 씁니다. 대상 빌드는 `CGW_Release_20261027_200032_202`입니다.

## 찍는 방법
- 게임을 **창 모드 1280×720**으로 띄우고 게임 창만 캡처합니다. 실행기가 같은 크기로 화면을 봅니다.
- HUD와 UI를 그대로 둡니다. 마우스 커서가 버튼 위에 있으면 강조색이 바뀌므로 커서를 버튼 밖에 둡니다.
- 아래 파일 이름 그대로 `qa/captures/cgw/`에 넣습니다. 같은 화면이 밝기나 각도에 따라 많이 달라지면 `_2`, `_3`를 붙여 더 넣습니다.
- 넣은 뒤 Studio **시나리오 → 스크린샷으로 상태 시험**으로 한 장씩 분류 결과를 확인할 수 있습니다.

## 메뉴 · 로비 (Host와 Client)
| 파일 | 화면 | 쓰임 |
|---|---|---|
| `01_main_menu.png` | 메인 메뉴. '게임 시작', '게임 참여' 버튼이 모두 보이게 | `main_menu` 상태, 버튼 글자 |
| `02_mode_select.png` | 게임 시작 뒤 LAN / Steam 선택 화면 | `mode_select` 상태, LAN 버튼 글자 |
| `03_lobby_host_waiting.png` | Host 로비, 클라이언트를 기다리는 중 (인원 표시 보이게) | `lobby` 상태, 인원 확인 |
| `04_lobby_full.png` | 4명이 모두 들어와 게임 시작 버튼이 활성화된 로비 | 시작 조건 |
| `05_join_list.png` | Client: 게임 참여 → LAN 방 목록 | Client 방 선택 |
| `06_lobby_client.png` | Client 쪽 로비 화면 | Client `lobby` 상태 |
| `07_loading_lobby.png` | 로비로 넘어가는 로딩 (Client) | `loading` 상태 |
| `08_loading_basecamp.png` | 베이스캠프 로딩 | `loading` 상태 |
| `09_loading_travel.png` | 트래블씬 로딩 | `loading` 상태 |

## 베이스캠프
| 파일 | 화면 | 쓰임 |
|---|---|---|
| `10_basecamp_spawn.png` | 베이스캠프 시작 위치, 스폰 직후 정면 | `basecamp` 상태, 고정 경로의 출발점 |
| `11_basecamp_shop.png` | 장비 · 아이템 구매 UI | 구매 단계 상태 |
| `12_basecamp_equip.png` | 장착 화면 또는 인벤토리(TAB) | `inventory` 상태 |
| `13_truck_outside.png` | 트럭 외부, 탑승 입구가 보이는 위치 | 트럭 접근 확인 |
| `14_truck_inside.png` | 트럭 내부, 콘솔이 보이게 | `truck` 상태 |
| `15_console_prompt.png` | 콘솔을 조준했을 때 상호작용(E) 안내 | 콘솔 조준 확인 |
| `16_console_ui.png` | 콘솔에서 E를 누른 뒤 화면 (목적지 · 출발) | 출발 명령 확인 |

## 트래블씬 · 백룸
| 파일 | 화면 | 쓰임 |
|---|---|---|
| `17_travel_arrival.png` | 트래블씬 도착 직후 | `travel` 상태 |
| `18_item_prompt.png` | 파밍 아이템을 조준했을 때 안내 | 줍기 확인 |
| `19_inventory_items.png` | 아이템이 들어 있는 인벤토리 | 파밍 결과 확인 |
| `20_portal.png` | 백룸 포탈 앞 | 포탈 찾기 목표 |
| `21_backrooms.png` | 백룸 맵 내부 | `backrooms` 상태 |
| `22_cargo_aim.png` | 대형 화물을 조준했을 때 (잡기 안내가 있다면 보이게) | 화물 찾기 확인 |
| `23_cargo_dragging.png` | 대형 화물을 끄는 중 | 끌기 확인 |
| `24_truck_loading.png` | 트럭 적재 구역 또는 적재 확인 UI | 적재 확인 |
| `25_return_console.png` | 귀환 명령 화면 | 귀환 확인 |

## 크리처 · 실패 · 결과
| 파일 | 화면 | 쓰임 |
|---|---|---|
| `26_creature.png` | 크리처가 보이는 화면 | 회피 시작 조건 |
| `27_cabinet_prompt.png` | 캐비닛을 조준했을 때 상호작용 안내 | 숨기 확인 |
| `28_hiding.png` | 캐비닛 안에 숨은 화면 | 숨기 성공 |
| `29_dead_spectate.png` | 사망 후 관전 화면 | `spectating` 상태 |
| `30_day_failed.png` | 팀 전멸로 그 날이 실패한 화면 | `day_failed` 상태 |
| `31_day_result.png` | 하루 종료 · 정산 화면 (있다면) | 귀환 성공 |
| `32_game_over.png` | 게임 오버 이벤트 | `game_over` 상태 |
| `33_pause_menu.png` | ESC 메뉴 | 의도치 않은 메뉴 감지 |

## 로그로 대신 판정하면 좋은 지점
화면만으로 구분하기 어려운 순간입니다. 게임이 `Player.log`에 한 줄씩 남겨 주면 시나리오가 `"until": { "log": "..." }`로 정확히 판정합니다.

- 씬 로드 완료 (MainScene · LobbyScene · Basecamp · TravelScene · 백룸)
- 로비 인원 수 변화, Host의 게임 시작
- 트럭 탑승 · 콘솔 출발 · 귀환 명령
- 아이템 줍기 · 버리기 (버리다 증발하는 버그 확인용), 대형 화물 잡기 · 놓기 · 적재
- 크리처 추적 시작 · 해제, 캐비닛 숨기, 플레이어 사망, 일차 실패, 게임 오버
