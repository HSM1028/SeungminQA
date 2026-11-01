# SeungminQA Studio — Local Pilot 0.2

실제 Windows 게임에서 시나리오를 실행하는 데스크톱 QA 도구입니다. 시나리오가 단계별 입력과 완료 조건을 정하고, 로컬 Qwen은 화면을 시나리오의 상태 하나로 **분류**하거나 탐색 단계에서 허용된 행동 하나만 고릅니다. 입력은 조작 프로필에 적힌 키 · 마우스만 보내며, 실행마다 영상 · 로그 · 화면 증거 · HTML 보고서가 남습니다.

## 실행

루트의 `Start-Prototype.ps1`을 실행하거나 `artifacts/seungminqa-studio/SeungminQA.exe`를 엽니다. 처음 실행하면 이전 사용자 데이터를 새 경로로 한 번 복사합니다(아래 저장과 제한 참조).

1. **설정 · 모델**에서 `LM Studio 켜기 · 모델 로드` → `API 연결 확인`.
2. **게임 실행**에서 대상 게임, 조작 프로필, 시나리오를 고르고 `시작 전 점검`.
3. `▶ 실행`. 게임을 이미 켜 두었다면 `이미 실행 중인 게임 창에 연결`을 체크합니다. 실행 중에는 키보드 · 마우스를 만지지 말고, F8 또는 `■ 중단`으로 멈춥니다.
4. 진행 화면에서 단계 결과와 최신 화면을 보고, 끝나면 **실행 기록**에서 보고서 · 영상 · 게임 로그를 엽니다.

**멀티 플레이:** 게임 실행 화면의 `멀티 플레이 (파티)`에서 파티 문서를 고르면 게임 창 4개(Host 1 + Client 3)를 주 모니터에 2×2로 띄우고 순서대로 조작합니다. 결과 영상은 4분할 한 편입니다. 실행 중에는 주 모니터가 게임으로 덮이므로 Studio는 보조 모니터에서 보세요.

**게임 내 자동 QA 봇:** 파티 문서에 `"driver": "inGameBot"`을 쓰면 SeungminQA는 창 배치 · 녹화 · 로그 수집만 하고, 플레이는 게임 안의 봇(CGW 브랜치 `agent/claude/qa-bot`, 실행 인자 `-ckg-qa-bot host|client`)이 직접 합니다. 봇은 가상 키보드 · 마우스로 입력하고 위치 · 대상은 게임 좌표와 NavMesh로 찾으므로 LM Studio가 필요 없고, 실행 중 키보드 · 마우스를 써도 됩니다. 플레이어마다 `gameArgs`(실행 인자 목록)를 적고, `untilPhase`(예: `Return`)에 모든 봇이 도달하면 `extraSeconds`만큼 더 녹화하고 끝냅니다. 단계 전환은 Player.log의 `[QA-BOT]` 기록으로 보고서에 남고, 죽은 봇은 `사망(관전)`으로 PARTIAL 처리됩니다. 예: `qa/parties/cgw-2p-bot.json`, `cgw-3p-bot.json`, `cgw-4p-bot.json`.

봇 실행 인자: `-ckg-qa-bot host|client`, `-ckg-qa-players N`(Host가 로비에서 기다릴 인원), `-ckg-qa-explore-seconds S`(탐색 후 트럭 복귀까지), `-ckg-qa-seed N`, `-ckg-qa-overlay 0`(좌상단 상태 표시 끄기), `-ckg-qa-task loot|cargo|chaos`, `-ckg-qa-coop 1`(협동 운반에서 뒤따르는 쪽).
- `loot`: 매장 소형 아이템을 NavMesh로 갈 수 있는 것만 골라 E로 줍고, 복귀 때 트럭 적재함에 E로 싣습니다.
- `cargo`: 포털 부스로 걸어 들어가 백룸에서 대형 화물을 찾아 포장(E 홀드)하고, 좌클릭으로 붙잡아 뒷걸음질로 포털을 건너 트럭 적재함까지 끕니다. 걸리면 당기기(Space)·옆걸음, 계속 끼이면 반대편에서 발차기(우클릭)로 밀고 다시 잡습니다. 3인 이상 파티는 두 봇이 같은 화물을 협동으로 끕니다.
- `chaos`: 버그 유발용 비정상 플레이. 벽에 몸 비비기, 벽 앞에서 퀵슬롯 아이템(1→G)·가방(Tab)을 버렸다 E로 다시 줍기, 점프·발차기·손전등 연타. 모든 행동을 좌표와 함께 `[QA-BOT] chaos ...`로 기록합니다.
- 공통: 크리처가 9 m 안에 오면 하던 일을 놓고 반대쪽으로 달아나며, 같은 화물을 지키다 또 쫓기면 화물을 포기하고 백룸을 빠져나옵니다.

문서는 모두 JSON 파일입니다. 대상 게임 `qa/targets/`, 조작 프로필 `qa/profiles/`, 시나리오 `qa/scenarios/`, 멀티 구성 `qa/parties/`이며, 실행 기록은 `artifacts/runs/`에 쌓입니다. 형식과 예시는 [실행기 안내](qa/qwen-player/README.md), CGW 화면 캡처 요청은 [캡처 목록](docs/CGW_SCREEN_CAPTURES.md)을 보세요.

### 시나리오 작성
- **시나리오** 화면에서 JSON을 편집하고 `검증 · 저장`합니다. 저장 전에 실행기와 같은 규칙으로 검사하고 이전 내용은 `.bak`으로 남깁니다.
- `스크린샷으로 상태 시험`은 게임 캡처 한 장을 현재 상태 정의로 분류하고 OCR 글자를 보여 줍니다. 상태 설명을 다듬을 때 씁니다.
- 단계 행동: `press`(프로필 행동), `look`, `clickText`(화면 글자 클릭, 한/영 OCR), `clickAt`(0~1 좌표), `wait`, `drag`, `explore`(Qwen이 허용 목록에서 행동 선택).
- 완료 조건: `state`(Qwen 분류, 기본 2회 연속 일치), `text`, `log`(Player.log 정규식), `afterSeconds`, `all`/`any`. `failIf`, `onTimeout`(stop · continue · 단계 id), `retryEverySeconds`.

## 내장 시험 데모

**내장 시험 데모**는 실제 게임 없이 합성 화면에서 DSL 캠페인 흐름을 보여 주는 이전 기능입니다.

1. **캠페인**에서 `SeungminQA Test Arena`, 기본 조작, `메뉴와 이동 확인`을 선택합니다.
2. 반복 횟수 3, 전체 기한 60초, 실패 상한 1을 유지합니다. 로컬 VLM 옵션은 먼저 끕니다.
3. `시작 전 검증` → `캠페인 시작`을 누릅니다.
4. 실행 현황에서 화면과 시간선을 확인합니다. 일시정지는 현재 bounded 행동 후 단계 경계에서 적용되며 사용자 개입으로 기록됩니다. 상단이 아니라 하단의 `전체 중단`은 앱 안에서 동작하는 버튼입니다. OS 전역 비상 단축키가 아닙니다.
5. **실행 결과**에서 HTML 보고서, PNG와 JSON, 프레임 슬라이드 영상을 엽니다.
6. 캠페인의 `시험 결함 주입`을 켜고 다시 실행하면 ErrorDialog 관측과 실패 보고를 확인할 수 있습니다.

## 데모 화면 작업

- 빌드: exe 선택 → 이름/인자/로그 경로 입력 → 폴더 전체 SHA-256 등록. 인자는 한 줄에 하나입니다. 등록 과정에서 exe를 실행하지 않습니다. 데모 캠페인은 내장 시험 환경만 실행합니다. 실제 게임은 **게임 실행** 화면을 씁니다.
- 프로필: 기본 프로필 복제 → 행동 이름·키·tap/hold·20~500ms 수정 → 저장. PNG/JPEG 기준점과 정규화 ROI도 보관합니다. ROI 자동 탐지와 마우스 클릭은 아직 연결하지 않았습니다.
- 시나리오: 새로 만들기 또는 복제 → 단계 선택 → 세부 설정 → **단계 적용** → **검증·시나리오 저장**. 단계 목록 순서를 바꿔도 연결은 자동 변경되지 않습니다. 성공·실패 목적지 ID가 실행 순서를 정합니다.
- 성공 조건: 간단한 화면 상태는 드롭다운과 `조건 생성`으로 설정합니다. 고급 조건은 JSON으로 편집할 수 있습니다. `{"screenState":"Gameplay"}`, `{"artifactStored":"screenshot"}`, `{"checkpointRecorded":"bookmark"}`, `{"elapsedMsAtLeast":200}`와 `all`/`any` 조합을 지원합니다.
- DSL v1: `WaitForState`, `PressAction`, `HoldAction`, `Wait`, `Branch`, `Screenshot`, `Checkpoint`, `End` 8종. 미지원 노드·필드·깨진 연결·빈 조건은 거절합니다. Checkpoint는 책갈피이며 게임 복원 기능이 아닙니다. Branch는 `args.state`로 분기합니다.
- 설정 변경은 다음 실행에만 적용됩니다. 진행 중 Run의 빌드 지문, 프로필/경로 버전, 모델 설정은 복사·고정합니다.

## 로컬 이미지 모델

설치된 Qwen3.5 4B 모델을 사용할 수 있습니다. LM Studio GUI에서 서버와 모델을 켜거나 다음 PowerShell 명령을 사용합니다.

```powershell
& "$env:USERPROFILE/.lmstudio/bin/lms.exe" server start --port 1234 --bind 127.0.0.1
& "$env:USERPROFILE/.lmstudio/bin/lms.exe" load qwen3.5-4b --gpu max --context-length 8192 --parallel 1 --ttl 600 --identifier seungminqa-player --yes
```

Studio **설정 · 모델**의 `LM Studio 켜기 · 모델 로드` 버튼이 위 두 명령을 대신 실행합니다(TTL 1시간). API 주소 `http://127.0.0.1:1234`, 모델 `seungminqa-player`를 게임 실행과 데모가 함께 씁니다. `API 연결 확인`은 서버 응답만 검사합니다. `시험 이미지로 모델 확인`까지 완료한 뒤 캠페인의 VLM 옵션을 켭니다. 첫 예열이 느리면 모델 요청 기한을 최대 120초로 올릴 수 있습니다. 실행 중에는 전체/경로/단계/모델 기한 중 가장 짧은 기한이 적용됩니다. 기본 시나리오 단계 기한은 2초이므로 느린 모델은 명시적으로 기한을 늘린 경로에서 시험해야 합니다.

모델 출력은 `screenState`, `visibleText` 두 필드의 JSON으로 제한합니다. 상태 후보를 시험 환경의 알려진 상태와 대조하며 기권·오류·불일치는 Inconclusive로 남깁니다. 원격 서비스, 도구 호출, 프론티어 모델 대체 경로는 없습니다. 합성 화면 인식 성공을 실제 게임 인식 정확도나 플레이 성능으로 해석하면 안 됩니다.

## 구조

```mermaid
flowchart LR
  UI[Avalonia Studio] --> App[Application: PilotService / CampaignRunner]
  App --> Core[Core: DSL / 검증 / 불변 Run]
  UI --> Compose[Adapters 조립]
  Compose --> DB[SQLite 버전 문서]
  Compose --> Arena[TestArena 의미 행동과 합성 PNG]
  Compose --> VLM[127.0.0.1 LM Studio]
  Compose --> Evidence[JSONL / PNG / HTML / FFmpeg]
```

Core에는 UI·SQLite·모델·Windows 입력 의존성이 없습니다. Application은 포트만 참조합니다. Adapters가 저장소·시험 대상·이미지 관측·증거 파일을 구현하고 Studio가 조립합니다. 기존 W00 구현을 복사하거나 변경하지 않은 별도 개발 슬라이스입니다. 제품 통합 때에는 기존 포트와 계약에 맞추는 검토가 필요합니다.

## 저장과 제한

사용자 데이터: `%LOCALAPPDATA%/SeungminQA/Pilot`. 이 폴더가 없고 이전 경로 `%LOCALAPPDATA%/SentinelQA/Pilot`이 있으면 첫 실행 때 이전 폴더 전체를 한 번 복사하고(잠금 파일 제외) 하단 상태 줄에 알립니다. 이전 폴더는 수정·삭제하지 않습니다. 이전 버전이 그 폴더를 사용 중이면 복사하지 않고 시작을 거절하며 오류는 `%LOCALAPPDATA%/SeungminQA/startup-error.txt`에 남습니다. 복사된 실행 기록의 보고서·증거 경로는 이전 폴더를 가리킵니다. 실행 옵션 `--data <절대경로>`로 분리할 수 있으며 이때는 복사하지 않습니다. 저장된 기본 설정의 모델이 `sentinelqa-vision`이면 시작 시 `seungminqa-player`로 바꾼 새 버전을 추가합니다. 같은 데이터 폴더의 중복 실행은 잠금으로 거절합니다. SQLite 문서는 버전별 추가 저장이며 Run 폴더에는 `specification.json`, `timeline.jsonl`, `result.json`, `report.html`, PNG가 남습니다. 자동 삭제는 없습니다.

`프레임 수집 중단 기준`은 각 프레임 생성 직전 검사합니다. 최대 한 프레임 및 이후 메타데이터/영상 때문에 해당 수치를 초과할 수 있는 **수집 중단 기준**이며 파일시스템 강제 할당량이 아닙니다. 실패 결과도 증거를 보존합니다. 강제 종료/정전 후 미완료 Run은 폴더에 남지만 카탈로그 자동 복구는 아직 없습니다.

기존 캠페인은 단일 프로세스 Test Arena이며 해당 영상은 합성 프레임 슬라이드입니다. 별도 Qwen 모드는 실제 화면 수집, OCR 메뉴 탐지, SendInput, MP4 녹화를 사용합니다. WGC, 부하/게임 FPS 검증, 두 PC Worker·입력 Lease·연결 해제 Gate와 임의 빌드/시나리오 통합은 후속 작업입니다. 실제 게임 버그를 발견했다고 표시하지 않습니다. W00 BLOCKED와 W01 미시작 상태는 변경하지 않습니다.

## 검증 재현

```powershell
./eng/verify.ps1
# 모델을 로드한 상태에서 선택적으로 실제 로컬 모델 검증까지:
./eng/verify.ps1 -WithLocalVision
```

잠금 복원 → Release 빌드 → 실행기/저장소 검사 → Avalonia Headless UI 흐름/PNG → 패키지 취약점 목록을 저장합니다. UI 검사는 실제 Avalonia 컨트롤과 렌더러를 사용하지만 OS 데스크톱 입력 시험은 아닙니다. 콘솔 기반 검사 실행기이므로 `dotnet test`의 NUnit/xUnit 테스트 개수와 혼동하지 마세요. 최신 결과는 `docs/VERIFICATION.md`를 확인하세요.
