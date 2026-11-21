# CGW 단일 Host QA 준비 — Rule 6851c2e0f + build fixes

2026-09-17 KST. **패키지 검사·전용 카탈로그 등록·시나리오 준비 완료. 자동 게임 실행은 BLOCKED. 실제 플레이는 NOT_RUN.**

이번 요청은 프로세스 세팅입니다. Player를 시작하거나 게임 입력을 보내지 않았습니다. 기존 사용자의 Studio 데이터와 실행 중인 창, CGW 소스/씬/세이브/빌드 payload는 수정하지 않았습니다. 단일 PC Host만 대상으로 하며 추가 Client나 두 PC를 요구하지 않습니다.

## 준비 결과

검증 출력: `../../artifacts/cgw-rule-20260917/20260916-195259-a9760b85/`

| 항목 | 결과 및 의미 |
|---|---|
| ZIP | SHA-256 일치, 252102852 bytes, CRC PASS |
| 전체 패키지 | ZIP 491개 파일과 풀린 빌드 491개 파일의 집합·크기·SHA-256 일치 |
| provenance | `sourceBase + source-used + build-fix.patch` 기준. source-used 수정 파일 3개 해시 일치 |
| 원본 checkout | 패키지 생성 후 변경됨. 현 checkout을 정확한 빌드 입력이라고 가정하지 않음 |
| Steam | 같은 session 1의 steam 프로세스와 ActiveUser 비영(非零) 힌트 관측. 인증/로비 생성 성공은 미확인 |
| App ID | 패키지 steam_appid.txt = 480 |
| 세션 | UserInteractive=true, session 1. 잠금 해제·게임 창·포커스·입력 수신·입력 owner는 미확인 |
| 모델 | localhost:1234/v1/models 응답, qwen3.5-4b 등 목록 확인. 적재/이미지 추론/CGW 관측 성공을 의미하지 않음 |
| 카탈로그 | 전용 DB에 ExternalBuild와 키보드 일부 프로필 등록. 사용자의 기본 DB와 분리 |
| 전체 프로필/경로 | 현재 생산 검증기로 거부됨. 미지원 문서를 실행 가능으로 꾸며 등록하지 않음 |
| 외부 실행 gate | 실제 PilotService.Resolve 호출이 NotSupportedException으로 거부됨. 게임은 실행하지 않음 |
| 저장 격리 | run별 절대 저장 경로·로그·자식 환경변수 계획 작성. 실제 쓰기 격리 및 PlayerPrefs/Steam 보호 미확인 |

ZIP SHA-256:
`5802862c51f8dff16fb92b9ba653a794372e0ed8f39f7a07812d277a4eac1e55`

Manifest SHA-256:
`071339277d3e9ca79431185e4198b45347fb226debe10048d47af59b0eecb15b`

Studio의 `ArtifactHash`는 정렬된 BuildFile 배열을 **현재 C# 직렬화기로 직렬화한 값**의 SHA-256입니다. ZIP hash나 인계 manifest 파일 hash와 다른 값이며 `prepared/build.pilot.json`과 `capability-check.json`에 함께 보관합니다.

빌드 성공/경고 7건은 제공된 BuildReport 기록입니다. `build-warnings.json`의 Editor 로그 스냅샷 8건과 집계 범위가 다릅니다. 과거 전체 테스트 실패나 실제 플레이 수용까지 PASS로 바꾸지 않습니다.

## 사용 방법

프로토타입 루트 `C:/Users/hasun/MyWorkSpace/SeungminQA/prototype-local-qa`에서 PowerShell 7과 Python 3.11 이상을 사용합니다.

```powershell
# 패키지/환경 검사 + 새 전용 카탈로그 + 미실행 launch 계획 생성
./qa/cgw-rule-20260917/Prepare.ps1

# 이번에 준비한 카탈로그를 GUI로 확인 (Studio만 열림)
./qa/cgw-rule-20260917/Open-Catalog.ps1 -Catalog 'C:/Users/hasun/MyWorkSpace/SeungminQA/prototype-local-qa/artifacts/cgw-rule-20260917/20260916-195259-a9760b85/prepared/catalog'
```

다시 준비하면 새로운 출력 경로가 표시됩니다. 해당 경로의 `prepared/catalog`를 Open-Catalog에 넘깁니다. GUI의 빌드 라이브러리에서 `CGW Rule 6851c2e0f + build fixes (등록 전용)`을 확인할 수 있습니다. 기본 내장 시험 시나리오는 Test Arena용이며 CGW 시나리오로 실행하지 마세요. CGW 캠페인은 등록하지 않았습니다.

`Prepare.ps1`의 종료 코드 0은 **검사 및 등록 성공**입니다. `overallGameplayReadiness=BLOCKED`가 실제 실행 준비 판정입니다. 현재 CGW 자동 플레이를 시작하는 명령은 제공하지 않습니다. 외부 실행 gate를 지우거나 빌드 종류를 BuiltinHarness로 바꾸는 우회는 금지합니다.

## 설정 파일 구분

| 파일 | 역할 / 현재 적용 여부 |
|---|---|
| target.json | 고정 빌드 식별, 단일 Host, Steam 480, 창 1280×720, 자식 저장 경로 계획, 입력 owner 계약 |
| profile.keyboard-only.json | 생산 GameProfile 형식으로 저장 가능한 WASD/Space 부분집합. 실행 가능한 게임 프로필은 아님 |
| profile.intent.json | 생산 GameProfile 구조로 표현한 전체 입력 요구. MouseLeft/RelativeMouse/Shift/Ctrl/T/방향키는 현재 validator가 거부 |
| scenario.intent.json | 실제 준비 시나리오의 관측·행동·성공·실패·중단·재시도 기준. 현재 Pilot의 import 형식이 아닌 준비 명세 |
| route.intent.json | 생산 RouteDocument 구조에 게임별 상태를 대입한 **진단용 투영**. 입력 행동과 60초 초과 대기는 구현하지 않았고 실행/등록 금지. 실제 단계 기한은 scenario.intent.json 기준 |
| doctor.py | 패키지와 ZIP 구성원 hash/CRC, 인계 수정 소스, 프로세스/세션, loopback 모델 목록을 읽기 전용 검사 |
| ../../eng/CgwPreparation | 실제 BuildInspector/Validation/PilotService를 호출하는 준비 도구. 게임 시작·입력·추론 호출 없음 |
| launch-plan.NOT_EXECUTED.json | 새 run의 argv/working directory/자식 환경변수/증거 경로 계획. 실행 스크립트나 실행 증거가 아님 |

## 단계별 판정

모든 입력은 새 화면 관측 및 단일 owner가 확인된 **후속 지원 실행기**를 전제로 합니다. 현재는 각 단계 NOT_RUN입니다. 좌표·고정 등장 시간·mapId를 만들지 않습니다.

| 단계 / 기한 | 관측과 성공 기준 | 실패·중단 기준 |
|---|---|---|
| 메인 메뉴 / 120초 | 실제 대상 창의 메인 메뉴, Host 버튼 표시 | Steam 초기화/창 미확인: 환경 실패 |
| Host 로비 / 120초 | Host 클릭 후 로비 표시 + 자신이 Host임을 확인 | 입력 전달 불명은 QA_ACTION_FAILURE. 세션 실패는 환경 실패 |
| 게임 시작→Basecamp / 180초 | 참가자 준비, StartGame 활성화, 로딩 종료, 시점·이동 반응 | 비활성 버튼 연타/내부 시작 호출 금지. 장면명만으로 PASS 불가 |
| 이동 콘솔 / 180초 | 접근·조준 후 왼쪽 클릭, 출발 UI 표시 | 장착 아이템이 클릭을 소비했는지 확인. E 대체 금지 |
| 목적지·출발 / 120초 | 실제 카드 선택 + 준비/트럭 인원 gate + 출발 수락 | 임의 mapId/인원/준비 flag 주입 금지 |
| TravelScene 준비 / 180초 | 맵 표시 + 생성/NavMesh/게임플레이 준비 근거 + 입력 해제 | 장면 진입 로그만으로 PASS 불가. 로그/영상 불충분은 INCONCLUSIVE |
| 탐색 / 300초 | 시작 지점 밖 방·복도·출입구, 이동/충돌 관측 | 사망/크래시/입력 실패 시 시도 종료. 귀환/판매 확장 금지 |
| 크리처 조우 / 180초 | 실제 크리처 발견 프레임/영상과 시각 | 미등장: 탐색과 분리하여 CREATURE_NOT_OBSERVED / INCONCLUSIVE |
| 회피 / 60초 | 실제 조우 이후 거리 확보/경로 변경/추적 이탈 근거, 피해·생사 기록 | 단순 생존만으로 회피 PASS 불가. 사망 자체는 버그 확정 아님 |

전체 1800초, 1회 시도, 자동 재시작 0회, 자동 입력 재전송 0회. 관측만 해당 단계 기한 내 반복 가능합니다. 단계 기한 합은 1440초이며 나머지는 준비/증거 처리 여유입니다. 새 시도는 실패 원인을 확인한 후 새 run/save/log 경로로 준비합니다.

입력은 최대 500ms 단위이며 입력 뒤 해제하고 최신 화면을 다시 확인해야 합니다. 시점과 Shift+이동 등 복합 입력은 현재 인터페이스에 없는 후속 구현입니다. 포커스 상실, owner 충돌, stale capture, PID/창 변경, 사용자 중단 시 입력 해제 후 중단을 유지합니다. 모델 판단을 기다리는 동안 키를 유지하지 않습니다.

WASD/방향키 이동, 마우스 시점, Shift 달리기, Space 점프, Ctrl 앉기, 조준 후 왼쪽 클릭 일반 상호작용, UI 왼쪽 클릭을 사용합니다. E는 일반 상호작용이 아닙니다. T 유지+춤 1~6 UI 선택과 행동 입력에 의한 춤 취소는 인계 지식으로 보존하되 춤방 모든 분기를 필수 완료 조건으로 확대하지 않습니다. 중앙 마이클 표현 객체를 공격 크리처로 자동 분류하지 않습니다.

## 저장·로그·증거 준비

`launch-plan.NOT_EXECUTED.json`은 `UseShellExecute=false`, 고정 exe와 working directory, run별 `-logFile`, **자식 프로세스에만** 전달할 `CKG_VERIFICATION_SAVE_ROOT`를 명시합니다. 부모/사용자/시스템 환경변수는 변경하지 않았고 해당 게임 run 폴더도 아직 생성하지 않았습니다.

현재 checkout의 `JsonFileSnapshotStoreBase.cs`에서 Development 빌드의 절대 경로 override를 읽는 코드를 확인했습니다. 이것만으로 전달된 Player의 실제 저장 경로나 모든 PlayerPrefs/Steam 상태가 격리된다고 확정하지 않습니다. 후속 실행 전 보호 대상을 확인하고, 실제 실행 후에는 격리 폴더의 생성 파일·로그와 기존 저장 불변 근거를 확인해야 합니다.

증거는 package identity, process/window/input owner, 입력 요청·해제, 게임 상태, 로컬 모델 후보, 결과 판정을 따로 기록해야 합니다. 실제 영상 수집 경로가 구현되기 전 합성 PNG 슬라이드 영상을 게임 녹화로 사용하지 않습니다. 결과는 GAME_FAILURE / QA_ACTION_FAILURE / ENVIRONMENT_FAILURE / INCONCLUSIVE를 구분하며, 현 RunResult의 단순 success/failed로 손실 없이 표현하는 연결도 필요합니다.

## 다음 구현 및 실증 순서

1. Adapters에 외부 Player 수명·입력 소유권·안전한 중단/해제·실제 창 캡처를 연결하고 Application의 실행 가능 판정을 capability별로 확장합니다. 단순 guard 삭제로 진행하지 않습니다.
2. 마우스 상대 이동/클릭/복합 키 표현과 게임별 관측 조건을 계약에 추가합니다. generic Gameplay는 Host/Travel 준비/회피의 성공 조건이 될 수 없습니다.
3. Steam 인증, 저장/PlayerPrefs/Steam 보호, 실제 창과 owner를 확인한 뒤 비게임플레이 창 바인딩·캡처·해제 시험을 먼저 수행합니다.
4. 실제 게임 화면에서의 로컬 모델 기권/오류/지연과 모델 없이 수행 가능한 관측을 구분합니다. GPT/Astra Computer Use 의존성이나 fallback은 없습니다.
5. 위 조건 충족 후 사용자가 시작한 단일 Host 시나리오를 실행합니다. W00 승인·두 PC Gate·전체 제품 완료를 이번 준비 결과로 대신하지 않습니다.

준비 도구와 설정은 기존 제품 코드와 분리돼 있습니다. 기존 `PilotHost`는 TestArena만 생성하고, `PilotService.Resolve`와 `CampaignRunner.ExecuteAsync` 모두 외부 실행을 차단합니다. `Validation`과 `Samples`는 제한된 키/화면 상태만 허용합니다. 이것이 현재 실제 자동 실행의 기술적 차단 원인입니다.
