# GTA V S0 실행 순서 (H용)

- 확인표: `20_단계와_게이트.md` §3의 GTA V 환경 확인. 스크립트 `agent/spikes/s0_check.py`가 항목마다 PASS/FAIL/NOT_RUN을 `artifacts/s0/gta5/<시각>/s0.md`·`s0.json`에 남기고, 입력 앞뒤 프레임을 PNG로 남긴다.
- 모든 명령은 병합된 main checkout의 `prototype-local-qa/qa`에서 `..\.venv\Scripts\python`으로 돌린다. 걸리는 시간은 합쳐 약 35분(프레임 수집 25분 포함).

## 0. 사람이 준비 (`92` §9)
1. 세이브 백업, 클라우드 저장 끔, **BattlEye 끔**. 런처 설정에 BattlEye 항목이 없으면 여기서 멈추고 사용자에게 알린다(`92` §7).
2. 게임은 관리자 권한 없이 런처로 띄운다. 창 모드 또는 테두리 없는 창 1280×720.
3. 실험용 세이브를 불러와 **걸어 다니는 자유 이동** 상태로 둔다. 미션·수배·차량 없음.
4. 게임 창을 주 모니터에 보이게 둔다(최소화·다른 가상 데스크톱 금지). 콘솔 창이 게임을 가리지 않게 둔다.

## 1. 입력 없는 확인 (약 3분)
```
..\.venv\Scripts\python -m agent doctor
..\.venv\Scripts\python -m agent.spikes.s0_check --game gta5 --no-input
```
- 항목: window, anticheat, uipi, vram, capture(60초), presentmon(같은 60초), agent_dry_run(`agent run --dry-input`과 같은 세션 60초).
- **anticheat가 FAIL(GTA5_Enhanced_BE.exe나 BEService가 떠 있음)이면 2단계로 가지 않는다.** 2단계 스크립트도 이때 입력을 보내지 않는다. BattlEye를 끄고 게임을 다시 띄운 뒤에도 BEService가 남아 있으면 그 사실을 L3에 알린다(카드의 목록이 추정이다).
- **window가 "프로세스가 카드와 다릅니다 … GTA5_Enhanced_BE.exe"면 BattlEye가 켜진 것이다. 2단계로 가지 않는다.**
- window가 "카드의 창 제목으로는 찾지 못했고 프로세스로 찾았습니다"면 나머지 항목은 그 창으로 돈다. 실제 제목을 L3에 알리고, 2·3단계는 `--title "<실제 제목>"`을 붙인다.
- uipi FAIL(게임이 더 높은 권한)이면 2단계 입력은 막힐 것이다. 게임을 관리자 권한 없이 다시 띄운다.

## 2. 입력 확인 (약 1분, 게임에 키가 간다)
1. 게임 창을 한 번 클릭한 뒤 콘솔로 돌아와 실행하고, **카운트다운 동안 키보드·마우스에서 손을 뗀다.** 멈추려면 F8.
```
..\.venv\Scripts\python -m agent.spikes.s0_check --game gta5 --capture-seconds 10 --dry-run-seconds 0
```
- 보내는 입력: W 2초(input_walk) → 마우스 오른쪽 480 단위와 되돌리기(input_look) → Esc로 일시정지 메뉴 열기(input_esc), 화면이 바뀐 것을 봤을 때만 다시 Esc로 닫기. 첫 Esc가 FAIL이면 두 번째 Esc는 보내지 않으니 메뉴가 열려 있으면 사람이 닫는다. Enter·Alt는 보내지 않는다.
- false_human: 손을 뗐는데 사람 입력이 잡히면 FAIL이다(게임의 커서 되돌림 오인). K5 쪽 문제로 기록한다.
- input_* 판정은 앞뒤 프레임 차이로 하는 휴리스틱이다. `input_*_before.png`, `input_*_after.png`, `input_esc_closed.png`를 눈으로 확인하고, 판정이 틀렸으면 s0.md 옆에 적는다.
- 끝나면 게임이 자유 이동으로 돌아왔는지 본다. 메뉴가 열려 있으면 사람이 닫는다.

## 3. 프레임 수집 (25분, 사람이 플레이)
```
..\.venv\Scripts\python -m agent run --game gta5 --dry-input --no-slm --no-probe --no-task --seconds 1500
```
입력은 보내지 않으니 사람이 플레이한다. 아래 화면이 각각 10초 이상 나오게 하고, 시각(mm:ss)과 화면 이름을 메모한다(라벨 근거).

| 화면 | 하는 법 |
|---|---|
| gameplay | 걷기, 달리기, 시점 돌리기. 사람·차 많은 곳과 적은 곳 |
| pause_map | Esc(지도 탭) |
| pause_menu | 일시정지 메뉴에서 다른 탭(BRIEF, STATS, SETTINGS, GAME) |
| online_tab | 일시정지 메뉴에서 ONLINE 탭에 **선택만** 해 둔다. 안의 항목은 누르지 않는다 |
| alert | GAME 탭 → 게임 종료 같은 항목으로 확인 대화상자를 띄우고 **Esc로 취소**(Enter 금지) |
| phone | 위 화살표로 휴대폰 열기, Backspace로 닫기 |
| wasted, loading | 높은 곳에서 떨어지는 등으로 한 번 사망 → 자동 부활까지 손대지 않는다 |
| cutscene, busted | 자연히 나오면. 일부러 만들지 않는다 |

- 끝나면 세션 폴더(`artifacts/sessions/gta5/<시각>/`)와 메모를 L3에 넘긴다. L3가 템플릿·kNN 라벨을 만든다.

## 4. 넘길 것
- `artifacts/s0/gta5/<시각>/` 두 개(1·2단계)의 `s0.md`, 프레임 수집 세션 폴더, 화면 메모, 실제 창 제목.
- `waypoint`, `slm_latency`는 범위 밖이라 NOT_RUN이다(지도를 쓰지 않고 판정 실행에서 SLM을 끈다).
