# 사이버펑크 2077 S0 실행 순서 (초안, 2026-12-03)

카드: `qa/games/cyberpunk2077/gamecard.json`(verified: false). 통합 세션(H)이 아래 순서로 돈다. `(추정)`은 실측으로 바꾼다.

## 1. 사람이 먼저 하는 일 (`plans/.../92_작업계획_12-11_세게임.md` §9)

1. 게임을 끈 채 `C:\Users\hasun\Saved Games\CD Projekt Red\Cyberpunk 2077\`을 `C:\QA_Backups\2026-12-03\CP2077\`로 통째로 복사한다.
2. Steam 라이브러리 → Cyberpunk 2077 → 속성 → 일반: "Steam 클라우드에 게임 저장 유지"를 끈다. 실행 옵션에 `--launcher-skip`(추정, 안 되면 비운다).
3. 게임 안 설정: 창 모드 1280x720, HDR 끔, 그래픽 낮음, 모션 블러·필름 그레인·색수차 끔, 난이도 쉬움. 언어를 알려 준다.
4. 엔딩 직전 세이브(PointOfNoReturn, EndGame)가 아닌 일반 세이브를 불러와 걸어 다니는 넓은 구역에서 새 수동 저장을 한다. 이 세이브가 가장 최신이어야 Continue가 이것을 연다. 저장 시각을 알려 준다.
5. 게임을 끈다(에이전트가 메인 메뉴부터 들어가는 경로를 확인하려면). 메인 메뉴 확인 전에는 걸어 다니는 상태로 켜 둬도 된다.

## 2. S0 확인 (qa 폴더에서, 병합된 main checkout)

명령과 항목 설명은 `qa/games/gta5/S0_RUNBOOK.md` 1·2단계와 같다. 걸어 다니는 자유 이동 상태에서 돈다.

```
..\.venv\Scripts\python -m agent.spikes.s0_check --game cyberpunk2077 --no-input --affinity 16-31
..\.venv\Scripts\python -m agent.spikes.s0_check --game cyberpunk2077 --capture-seconds 10 --dry-run-seconds 0 --affinity 16-31
```

- 첫 줄은 입력 없이 창·프로세스, UIPI(관리자 권한 충돌), VRAM, 캡처 fps·p95, PresentMon, dry-input 세션 60초를 본다. 창 제목이 카드와 다르면 프로세스로 찾아 실제 제목을 적어 준다. 그 뒤로는 `--title "<실제 제목>"`을 붙인다.
- 둘째 줄은 게임 창을 한 번 클릭해 두고 돌린다. 카운트다운 동안 손을 뗀다(F8로 멈춤). W 2초, 마우스 시점, Esc로 일시정지 열고 닫기를 보내고, 커서 되돌림을 사람 입력으로 오인하는지(false_human) 본다.
- 게임이 관리자 권한이라 입력이 막히면(uipi·input FAIL) 12-05에 이 게임을 중지하고 기록한다. 안티치트를 우회하지 않는다.
- 기록할 것: 실제 창 제목, 창 크기, `input_*` 앞뒤 PNG가 맞는지(사람 확인).

## 3. 프레임 수집 (S0 통과 뒤, 약 25분)

```
..\.venv\Scripts\python -m agent run --game cyberpunk2077 --dry-input --no-slm --no-probe --seconds 1500
```

사람이 직접 플레이하는 동안 기록한다. 순서:

1. 게임 시작 직후 로고·시작 화면(intro_splash) → 메인 메뉴 → Continue → 로딩 → 자유 이동.
2. 걸어 다니기, 달리기, 웅크리기. 미니맵·HUD가 보이는 화면.
3. 대화(선택지가 있는 것과 없는 것), 걸려 오는 전화(holocall)를 받지 않고 두기.
4. Esc 일시정지 메뉴, 허브(지도 M·저널 J·인벤토리 I) 열었다 닫기.
5. 컷신·브레인댄스(letterbox가 걸리는 장면이 있으면).
6. 사망 → 사망 화면의 메뉴 → Load Last Save → 로딩 → 자유 이동.
7. 금지 상태 라벨용(사람이 직접, 선택은 확정하지 않는다): 메인 메뉴나 일시정지 메뉴에서 Load Game 목록과 Exit 확인 창을 열어 화면만 찍고 Esc로 돌아온다. New Game은 열지 않는다(생성 화면 프레임은 필요하면 따로 정한다).

## 4. 프레임 수집 뒤 확인할 것

- 메인 메뉴 Continue 단추 좌표(카드 `(0.13, 0.31)`)와 사망 메뉴 Load Last Save 좌표(`(0.5, 0.52)`)를 프레임으로 맞춘다. 맞추기 전에는 입력 실행을 하지 않는다.
- Esc로 일시정지가 열리고 같은 키로 닫히는지, 허브가 Esc 한 번으로 닫히는지.
- 대화 진행 키가 F인지, 컷신 건너뛰기 키가 Space인지.
- 라벨(gameplay, intro_splash, main_menu, pause_menu, hub_menu, dialogue, death, loading, cutscene, new_game, load_list, quit_confirm)을 만들어 kNN 자료로 쓴다. 금지 화면을 gameplay로 보는 경우 0이 완료 기준.
- 세션은 K1이 카드에 반영되기 전에는 메인 메뉴를 gameplay로 보므로 `--dry-input`만 쓴다.

## CPU·메모리 (PC 자원 공유 규칙, 12-11까지)
- AP 측정 창 밖에서만 돌린다(창 목록은 `qa/games/gta5/S0_RUNBOOK.md` 머리).
- 명령을 돌릴 PowerShell 창을 먼저 묶는다: `(Get-Process -Id $PID).ProcessorAffinity = 4294901760`. 게임은 s0_check의 `--affinity 16-31`이 묶는다. 게임을 다시 띄우면 `(Get-Process Cyberpunk2077).ProcessorAffinity = 4294901760`.
- s0_check의 affinity(묶임 확인)와 memory(남은 메모리 ≥ 4 GB, 사용률 ≤ 90 %, 게임 작업 집합) 항목을 본다. 묶은 뒤의 capture·presentmon이 묶은 상태에서 정상으로 도는지의 근거다.
- 프레임 수집 메모는 PC 작업 표시줄 시계(시:분:초)로 적는다. 한 줄: `시작<TAB>끝<TAB>상태 이름`, 구간은 겹치지 않게. L3가 `l3_labels.py import --wall`로 읽는다.
