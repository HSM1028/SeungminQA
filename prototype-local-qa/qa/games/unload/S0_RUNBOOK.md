# 언로드 S0 실행 순서 (초안, 2026-12-03)

- 카드: `qa/games/unload/gamecard.json`(verified: false). 소스에서 읽은 근거와 열린 질문은 같은 폴더의 `NOTES.md`.
- **사용자 답(NOTES.md §3)이 오기 전에는 1번 준비가 확정되지 않는다.** 특히 혼자 시작 경로, Steam을 켤지, 창 1280×720 고정 방법.
- 명령은 병합된 main checkout의 `prototype-local-qa/qa`에서 `..\.venv\Scripts\python`으로 돌린다. 항목 설명은 `qa/games/gta5/S0_RUNBOOK.md`와 같다.

## 1. 사람이 준비
1. `UnloadFinal4V\UNLOAD.exe`를 직접 띄운다(`CKGameLauncher.exe`로 띄우지 않는다: 강제 종료 때 신고 창이 남는다).
2. 창 모드 1280×720(방법은 사용자 답에 따른다). 창 제목은 `My project`로 추정한다.
3. 혼자 시작 경로로 플레이 화면(베이스캠프 추정)까지 들어가 걸어 다니는 상태로 둔다. 처음 LAN 방을 열 때 Windows 방화벽 창이 뜨면 사람이 처리한다.

## 2. S0 확인
```
..\.venv\Scripts\python -m agent.spikes.s0_check --game unload --no-input --affinity 16-31
..\.venv\Scripts\python -m agent.spikes.s0_check --game unload --capture-seconds 10 --dry-run-seconds 0 --affinity 16-31
```
- 둘째 줄 전에 게임 창을 한 번 클릭하고, 카운트다운 동안 손을 뗀다(F8로 멈춤). 이 게임은 창 포커스가 없으면 입력을 무시하고, 게임플레이 중 커서를 잠근다(소스). false_human이 커서 잠금 때문에 FAIL인지 본다.
- input_esc: Esc가 ESC 메뉴를 열고 다시 Esc가 닫는다(소스: `EscapeMenuInputController`). ESC 메뉴는 게임을 멈추지 않는다(추정).
- 창 제목이 `My project`가 아니면 실제 제목을 적고 이후 `--title`을 붙인다.

## 3. 프레임 수집 (20분, 사람이 플레이)
```
..\.venv\Scripts\python -m agent run --game unload --dry-input --no-slm --no-probe --seconds 1200
```
메인 메뉴부터 기록하려면 게임을 메인 메뉴에 둔 채 시작한다. 각 화면을 10초 이상, 시각과 함께 메모한다.

| 화면 | 하는 법 |
|---|---|
| main_menu, host_popup, nickname_prompt, lobby, loading | 메인 → 게임 시작 → LAN → 닉네임 → 로비 → 근무 시작 → 로딩 |
| gameplay | 베이스캠프에서 걷기·달리기·시점 돌리기 |
| pause_menu, settings | Esc, 설정 창 열고 Esc로 닫기 |
| quit_confirm, leave_confirm, bug_report | ESC 메뉴에서 연 뒤 **Esc로 취소**(확인 단추를 누르지 않는다) |
| spectate, game_over, settlement_report | 자연히 나오면. 만드는 법은 사용자 답(질문 5)에 따른다 |

- 클릭 좌표(`point`, 전부 추정)를 이 프레임으로 맞추기 전에는 에이전트가 메뉴를 누르는 입력 실행을 하지 않는다.

## CPU·메모리 (PC 자원 공유 규칙, 12-11까지)
- AP 측정 창 밖에서만 돌린다(창 목록은 `qa/games/gta5/S0_RUNBOOK.md` 머리).
- 명령을 돌릴 PowerShell 창을 먼저 묶는다: `(Get-Process -Id $PID).ProcessorAffinity = 4294901760`. 게임은 s0_check의 `--affinity 16-31`이 묶는다. 게임을 다시 띄우면 `(Get-Process UNLOAD).ProcessorAffinity = 4294901760`.
- s0_check의 affinity(묶임 확인)와 memory(남은 메모리 ≥ 4 GB, 사용률 ≤ 90 %, 게임 작업 집합) 항목을 본다. 묶은 뒤의 capture·presentmon이 묶은 상태에서 정상으로 도는지의 근거다.
- 프레임 수집 메모는 PC 작업 표시줄 시계(시:분:초)로 적는다. 한 줄: `시작<TAB>끝<TAB>상태 이름`, 구간은 겹치지 않게. L3가 `l3_labels.py import --wall`로 읽는다.
