# SeungminQA 시나리오 실행기

`runner.py`는 시나리오 JSON의 단계를 실제 Windows 게임에서 실행합니다. Studio의 **게임 실행** 화면이 이 실행기를 별도 프로세스로 띄우고, Studio는 실행 폴더의 `status.json` · `events.jsonl`만 읽습니다.

- **입력:** 조작 프로필에 적힌 키 · 마우스만 `windows_actor.py`로 보냅니다. 행동마다 입력을 뗍니다. 최대 6초까지 누른 채 마우스 이동(`moves`)을 할 수 있어 대형 화물 끌기에 씁니다. 게임 창이 전경에 있을 때만 입력하며, F8 · 중단 파일 · 포커스 상실 시 해제 후 멈춥니다.
- **판정:** 로컬 Qwen(127.0.0.1)은 화면을 시나리오의 `states` 중 하나로 분류만 합니다(장당 약 0.4초). `explore` 단계에서만 허용된 행동 목록 중 하나를 고릅니다. 키 이름이나 명령을 모델 출력에서 받지 않습니다.
- **글자 클릭:** `clickText`는 Tesseract(영어 + 한국어)로 찾은 글자의 중심을 클릭합니다. 글자를 못 찾으면 건너뛰고 `retryEverySeconds`마다 다시 시도합니다.

## 명령

```powershell
# 문서와 도구 · 모델 준비 점검 (Studio '시작 전 점검'과 같음)
python -X utf8 qa/qwen-player/runner.py check --target qa/targets/cgw.json --profile qa/profiles/cgw.json --scenario qa/scenarios/cgw-controls-smoke.json
# 스크린샷 한 장을 시나리오 상태로 분류 + OCR
python -X utf8 qa/qwen-player/runner.py classify --scenario qa/scenarios/cgw-one-play-host.json --frame qa/captures/cgw/01_main_menu.png --ocr
# 실행 (게임을 직접 띄움 / --attach는 이미 켜 둔 창 하나에 연결)
python -X utf8 qa/qwen-player/runner.py run --run artifacts/runs/my-run --target qa/targets/cgw.json --profile qa/profiles/cgw.json --scenario qa/scenarios/cgw-controls-smoke.json [--attach]
```

## 문서 형식

**대상 게임** (`qa/targets/*.json`): `executable`, `workingDirectory`, `arguments`, `environment`(`{run}`은 실행 폴더로 바뀜), `logPath`(연결 모드에서 복사할 Player.log), `saveBackup.path`(실행 전 백업할 저장 폴더).

**조작 프로필** (`qa/profiles/*.json`): `actions`의 이름 → `keys`, `buttons`, `ms`, 선택 `moves`([[dx,dy],…]). `look.stepX/stepY`는 `look_left/right/up/down` 한 칸의 크기입니다.

**시나리오** (`qa/scenarios/*.json`):
```json
{ "name": "…", "maxSeconds": 900,
  "states": { "main_menu": "화면 설명(영어 권장, UI 글자는 따옴표로)", "…": "…" },
  "steps": [
    { "id": "host", "title": "게임 시작", "timeoutSeconds": 40, "retryEverySeconds": 8,
      "do": [ { "clickText": ["게임 시작"] } ],
      "until": { "state": ["mode_select", "lobby"] },
      "failIf": { "state": "game_over" }, "onTimeout": "stop" } ] }
```
행동: `press` · `look` · `clickText` · `clickAt` · `wait` · `drag` · `explore`. 조건: `state`(기본 2회 연속), `text`, `log`(정규식), `afterSeconds`, `all` / `any`, `confirm`.

## 멀티 플레이 (파티)

한 PC에서 게임 창을 최대 4개 띄워 LAN으로 함께 플레이합니다. Windows 입력은 전경 창 하나에만 들어가므로 **순서대로** 조작합니다.

```powershell
python -X utf8 qa/qwen-player/runner.py check --party qa/parties/cgw-4p-lobby.json
python -X utf8 qa/qwen-player/runner.py party --run artifacts/runs/my-party --party qa/parties/cgw-4p-lobby.json
python -X utf8 qa/qwen-player/runner.py restore-display   # 실행이 강제 종료됐을 때 화면 모드 수동 복구
```

- **배치:** 1280×720 테두리 없는 창을 주 모니터에 2×2로 놓습니다(2560×1440 필요). 이 게임은 저장된 그래픽 설정이 실행 인자를 덮어쓰므로, 대상 문서의 `windowedLaunch` 값으로 실행 동안만 창 모드로 바꾸고 창이 모두 뜨면 바로 원래 값으로 되돌립니다. 원래 값은 `.display-restore.json`에 남아 있어서, 비정상 종료 뒤에도 다음 실행이나 `restore-display`가 복구합니다.
- **차례:** 플레이어마다 시나리오 엔진이 있고, 입력 한 번 또는 화면 판정 한 번마다 다음 플레이어에게 차례를 넘깁니다. 화면 판정은 포커스 없이 타일 창을 캡처하고, 입력할 때만 그 창으로 포커스를 옮깁니다(전환 약 0.6초).
- **기다리기:** 단계의 `"after": ["host:lan"]`은 다른 플레이어의 단계가 끝날 때까지 기다립니다. 상대가 먼저 멈추면 더 기다리지 않고, 대기도 그 단계의 `timeoutSeconds`를 넘으면 TIMEOUT입니다.
- **결과:** `report.html`(플레이어별 단계표), 2×2 화면 전체를 녹화한 `gameplay.mp4`(10fps), `<역할>/Player.log`, `<역할>/frames/`. 한 플레이어의 오류는 그 플레이어만 멈추고 나머지는 계속합니다.

**파티 문서** (`qa/parties/*.json`): `target`, `profile`, `maxSeconds`, `closeAtEnd`, `players`([{`role`, `scenario`}]). 경로는 프로토타입 폴더 기준입니다. `cgw-4p-lobby.json`은 메뉴 → LAN 로비 → 베이스캠프 확인, `cgw-4p-one-play.json`은 1회 플레이 전체(client3는 비정상 플레이)입니다.

## 결과
실행 폴더에 `report.html`, `result.json`(단계별 PASSED · TIMEOUT · FAILED), `events.jsonl`, `gameplay.mp4`(약 10fps 녹화), `Player.log`, `frames/`(행동 · 판정 화면), 입력 영수증이 남습니다. 단계 판정은 화면 분류 · OCR · 로그 조건의 결과이며 게임 버그 확정이 아닙니다.

## 검증
```powershell
python -X utf8 -m unittest discover -s qa/qwen-player -p "test_*.py" -v
```
`test_runner.py`는 가짜 게임 상태 머신으로 메뉴 → 로비 → 게임플레이 전이, 시간 초과 · 실패 조건, 탐색 조기 종료, 끌기 입력, 로그 조건을 확인합니다. 실제 게임 플레이 성공을 뜻하지 않습니다.

## 이전 자유 탐색 플레이어
`player.py play`는 9/17 빌드용 자유 탐색 실험입니다(시나리오 없음). 결과는 [1차 보고서](../../docs/QWEN_FIRST_REPORT.html). 실행기는 `player.py`의 녹화(`record`) · 입력 보조 함수를 함께 씁니다.
