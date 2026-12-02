# UNLOAD 게임 카드 초안 메모 (2026-12-03)

카드: `qa/games/unload/gamecard.json` (verified false). 소스는 읽기만 했다(`C:\Users\hasun\MyWorkSpace\CK_Graduation_Work`, 이하 `CKGW`). 게임 실행·입력·쓰기는 하지 않았다.

소스와 빌드의 관계: `CKGW`의 git HEAD는 `5c71aa3b9`(2026-11-27 00:45 +0900)이고 출시 빌드의 `UNLOAD.exe`는 같은 날 01:00, `build-summary.json`의 빌드 시각은 2026-11-26 16:03Z다. 그래서 소스와 빌드가 같다고 추정한다. 빌드 뒤 작업 트리 변경은 보지 못했다(git 상태 명령을 쓰지 않았다).

## 1. 소스에서 확인한 것

### 빌드·창·실행

| 항목 | 내용 | 근거 |
|---|---|---|
| 창 제목 | `My project` (Unity 기본: 제품 이름) | `CKGW/ProjectSettings/ProjectSettings.asset` `productName: My project`, `companyName: DefaultCompany`. 같은 값이 빌드 폴더 `BugReportLaunch.json`에도 있다 |
| 프로세스 | `UNLOAD.exe` | `UnloadFinal4V/UnloadFinal4V/build-summary.json`(executable), `BugReportLaunch.json`(gameExecutable) |
| 엔진·빌드 | Unity 6000.3.9f1, IL2CPP, 장면 5개: MainScene, LobbyScene, Basecamp, TravelScene, TutorialScene. 오류 1, 경고 27(빌드는 Succeeded) | `build-summary.json` |
| 창 모드 기본값 | `fullscreenMode: 1`(FullScreenWindow), 기본 1024x768 + 기본 해상도 사용, `resizableWindow: 0`, `runInBackground: 1` | `ProjectSettings.asset` |
| 저장된 창 설정 | 이 PC 레지스트리 `HKCU\Software\DefaultCompany\My project`: `ckg.graphics.settings.v1_h766865907` 안의 값이 창 모드 id1 = 1.0(FullScreenWindow), 가로 id2 = 1920, 세로 id3 = 1080. Unity 자체 값(`Screenmanager Fullscreen mode`)은 3(창), 1280x720으로 남아 있다. 언어 `ckg.language` = `en` | `reg query`(읽기만). 값 이름과 저장 방식은 `CKGW/Assets/Scripts/Infrastructure/Settings/PlayerPrefsGraphicsSettingsStore.cs` |
| 설정이 시작 때 다시 적용됨 | 2026-10-27 CGW 타깃이 "게임 그래픽 설정이 시작 때 화면 모드를 다시 적용한다"고 적고 레지스트리 값을 바꿔 창 모드를 만들었다. 이 소스에도 같은 저장·적용 구조가 있다(`UnityGraphicsSettingsApplier.Capture`가 WindowMode·Resolution을 다룬다) | `qa/targets/cgw.json`(windowedLaunch), `UnityGraphicsSettingsApplier.cs` |
| 인게임 설정 | 설정 창에 그래픽·오디오 탭, 화면 모드·해상도 설정이 있고 바꾸면 "이 화면 설정을 유지할까요? N초 후 복원됩니다" 확인이 뜬다. 마우스 감도 설정이 있다(커밋 `e21f05a8b` 11-26) | `CKGW/Assets/Localization/UiTranslations.tsv`(ui.settings.*), git log |
| 명령줄 인자 | 출시 빌드에는 `-qa-*`/`-ckg-qa-*` 인자가 없다. QaBot 어셈블리가 `UNITY_EDITOR || CKG_QA_BOT` 정의에서만 컴파일되고(`CKG.Infrastructure.QaBot.asmdef`), 빌드 요약의 `extraScriptingDefines`가 비어 있다. 인자는 Unity 기본(-screen-fullscreen/-screen-width/-screen-height/-logFile)뿐이고 `-netopt-manifest`(NetTraffic 기록용)가 있다. 가상 입력은 없다 | `CKG.Infrastructure.QaBot.asmdef`, `build-summary.json`, `Debug/NetTraffic/NetTrafficRunOptions.cs` |
| `CKGameLauncher.exe` | 같은 폴더의 실제 게임(`BugReportLaunch.json`의 gameExecutable)을 띄우고 종료를 기다리는 10KB짜리 감시 런처다. 비정상 종료면 `CKCrashReporter.exe`(사용자가 질문에 답해야 제출)를 띄운다. 입력 훅·주입·관리자 권한은 없다. 그래서 QA 실행은 `UNLOAD.exe`를 직접 띄우고, 런처 경유 + 강제 종료는 신고 창을 남기므로 피한다 | `CKGW/.codex/tools/BugReportWatchdog/README.md`, `Assets/Editor/Settings/BugReportBuildPackaging.cs` |
| 주의 | 빌드 폴더의 `BugReportClient.json`에 업로드 주소와 토큰이 들어 있다. 카드·메모에 옮기지 않았다 | 빌드 폴더 |

### 메뉴 흐름: 실행 → 플레이

1. 실행하면 `MainScene`. 왼쪽 목록의 순서(씬 파일 y 순서): 게임 시작(0.633), 게임 찾기(0.707), 헬멧 보관함(0.781), 설정(0.856), 게임 종료(0.930). 왼쪽 위에 큰 'UNLOAD' 로고. 근거: `CKGW/Assets/Scenes/MainScene.unity`(Host_Btn, GameJoin, SkinLocker_Btn, Setting, TurnOff의 RectTransform을 1920x1080 기준으로 계산), 라벨 `UiTranslations.tsv` ui.main.*. 좌표 값은 직접 계산이라 추정이다.
2. '게임 시작'을 누르면 연결 방식 팝업(`HostModeSelectPopupUI.Open`)이 뜬다. 버튼은 LAN, STEAM(둘 다 한 줄), 그 아래 TUTORIAL, 상태 줄, 취소/닫기. 근거: `Presentation/SteamUI/HostModeSelectPopupUI.cs`, `MainScene.unity`(ConnectionRow의 HorizontalLayoutGroup 자식 순서 LAN → STEAM, TutorialRow의 Training 버튼, 라벨 'TUTORIAL').
3. LAN: `OnClickLan` → 닉네임 창 `[ NICKNAME ] 닉네임을 입력하시오`(입력칸 자동 활성화, 최대 8자, 입장/취소, `|` 불가) → 입장하면 `CreateLobby(Lan)`. 닉네임 창은 2026-10-27 빌드에 없던 것이다(2026-10-27 CGW 시나리오에는 이 단계가 없다). 근거: `LanNicknamePromptView.cs`, `SessionNetworkModeContracts.cs`(LanNicknameRules.MaxLength = 8), `Bootstrap/SessionLifetimeScope.cs:1399`.
4. TUTORIAL(혼자 연습): `OnClickTraining` → `CreateLobby(Lan, trainingProfile)`. 프로필은 `startSceneName: TutorialScene`, `closeAdmission: 1`(다른 사람 못 들어옴), 시작 버튼 라벨 '훈련 시작', 종료 라벨 '훈련 종료'. 로비를 거치고 로비에서 '훈련 시작'을 눌러 `TutorialScene`으로 간다. 닉네임 창이 없다. 근거: `HostModeSelectPopupUI.cs:127-140`, `Assets/ScriptableObjects/Tutorial/TrainingEntryProfile.asset`, `Domain/Session/SessionDirector.cs:172`, `MainScene.unity:8713`(trainingButton 연결).
5. 로비(`LobbyScene`): 위에서 내려다보는 보안 카메라 화면 'CAM-01 LOBBY'. 오른쪽 아래 세션 패널에 시작 버튼(근무 시작 / 훈련 시작), 친구 초대, 코드로 초대, 로비 나가기. 호스트 혼자면 준비 대기 없이 시작할 수 있을 것으로 보이나(소스는 `AllClientsGameReady != true`일 때만 막는다) 실제로 눌러 보지 않았다. 근거: `LobbyUIController.cs:309-369`, `LobbyScene.unity`(StartGame_Btn y 약 0.731, Invite 0.769, InviteCode 0.806, LeaveLobby 0.843, x 약 0.906 - 계산 값, 추정).
6. 시작 → 암전·진행 문구('입장 준비 중' 등) → `Basecamp`(LAN 경로) 또는 `TutorialScene`(훈련 경로). 근거: `SessionDirector.HostStartGameCoreAsync`.

### Steam 의존

- 시작할 때 `AppBootstrap.InitSteam`이 `SteamClient.Init`을 시도하고 실패하면 예외를 기록만 하고 계속 진행한다(`Bootstrap/AppBootstrap.cs:63-81`). 종료하지 않는다.
- STEAM 버튼은 `SteamClient.IsValid`가 거짓이면 비활성이고, 상태 줄이 'Steam 연결 안됨 · LAN을 선택하세요'로 바뀐다(`HostModeSelectPopupUI.Refresh`, `ui.main.steam_offline`). 그래서 Steam 없이 LAN 혼자 시작이 된다(실제 실행으로 확인하지는 않았다).
- Steam이 켜져 있어도 LAN은 Steam과 무관하다. 다만 Steam이 켜져 있으면 STEAM 버튼과 로비의 '친구 초대'가 Steam 로비·오버레이를 열 수 있어 금지로 뒀다.
- LAN 설정: 게임 폴더의 `lan.json`(없으면 기본 게임 포트 7777, 탐색 포트 7778)을 읽는다(`Infrastructure/Lan/LanSettings.cs`). 처음 LAN 방을 열 때 Windows 방화벽 허용 창이 뜰 수 있다(추정: 게임 밖 창이라 소스에서 확인할 수 없다).

### 죽음·관전·실패·결과

- 사망: 유령(관전) 상태가 된다. 화면 문구 'Spectating / 관전 중'(`ui.hud.ghost_mode`), 전환 중 'Entering Spectator Mode / 유령 전환 중'. 근거: `Domain/Player/Runtime/PlayerGhostLifecyclePolicy.cs`, `UiTranslations.tsv`.
- 실패: 정산/복귀 화면 뒤 경고, 두 번째 실패는 게임 오버. 게임 오버 화면 'YOU'RE FIRED. / 해고 통보.'와 카운트다운 'Returning to Lobby in N seconds…'로 자동으로 로비로 돌아간다. 근거: `Presentation/GameplayUI/GameOverUI.cs`, `GameOverSequencePresenter.cs`, `UiTranslations.tsv` ui.gameover.*, `.codex/Design_Summaries/INDEX.md:166`(실패 순서: 정산/복귀 화면 → 교체 경고 → 게임 오버 → 처형 연출 → 암전 → 로비 복귀).
- 혼자일 때 사망이 곧 게임 오버로 이어지는지, 유령으로 얼마나 오래 도는지는 소스 조각만으로 확정하지 못했다.
- 데모 종료 화면(`DemoEndView`)은 있으나 `DemoEndPresenter`가 빈 본문이라 이 소스에서는 동작하지 않는 것으로 보인다(`Presenters/DemoEndPresenter.cs`).

### 조작·커서

| 조작 | 키 | 근거 |
|---|---|---|
| 이동 | W A S D (방향키도) | `Assets/InputSystem_Actions.inputactions` Player/Move |
| 시점 | 마우스 이동(포인터 delta). 게임플레이 중 커서 잠김, ESC 메뉴에서 해제 | 같은 파일 Player/Look, `PlayerNetworkController.cs:496,757,1644-1649`, `EscapeMenuInputController.SetOpen` |
| 달리기 | 왼쪽 Shift | Player/Sprint |
| 점프 | Space | Player/Jump |
| 웅크리기 | C | Player/Crouch |
| 상호작용 | E | `Infrastructure/Networking/PlayerInteractionInputKeys.cs` InteractKey |
| 공격(장착 아이템 사용·끌기) | 마우스 왼쪽, 그리고 **Enter** | Player/Attack 바인딩에 Enter가 있다 |
| 밀기·차기 | 마우스 오른쪽 | `PlayerNetworkController.Kick.cs:504`, `CargoDragHudPresenter.cs` |
| 가방 | Tab | `ui.tutorial.key.tab_right_click`, `PlayerInteractionInputKeys.cs` |
| 퀵슬롯 이전/다음 | 1 / 2 | Player/Previous, Next |
| ESC 메뉴 | Esc(열기·닫기) | `EscapeMenuInputController.Update` |
| 춤 선택 | 마우스 휠 버튼 유지 | `ui.tutorial.key.wheel_dance` |

- 창 포커스가 없으면 게임이 입력을 무시한다(`PlayerInteractionInputKeys.IsGameplayInputFocused`: `Application.isFocused` 또는 입력 설정이 포커스 무시일 때만). `runInBackground`가 1이어도 입력은 포커스가 필요하다고 본다.
- ESC 메뉴: 계속하기, 설정, 타이틀 화면으로(튜토리얼이면 훈련 종료), 게임 종료, 버그 리포트. 타이틀·종료는 확인 창이 뜨고 취소 버튼에 선택이 가 있으며 Esc로 취소된다. 호스트면 방이 닫힌다. ESC 메뉴는 메인·로비·베이스캠프·트래블·튜토리얼에서 지원된다. 근거: `EscapeMenuView.cs`, `EscapeMenuInputController.cs`.
- 메인 메뉴의 '게임 종료'는 확인 창 없이 `Application.Quit`(`MainMenuUI.OnClickLeaveGame`). 앱 종료 훅이 세션을 정리한 뒤 닫는다(`AppBootstrap.HandleWantsToQuit`).
- 2026-10-27 CGW 프로파일의 F(손전등) 키는 이 소스의 입력 맵과 게임플레이 코드에서 찾지 못했다(QaBot 혼돈 입력에만 보인다). 쓰지 않는다.

### 어디서 30분 배회하는가

- 후보 A: 베이스캠프(LAN 혼자 시작 경로). 복도·차고·트럭 베이 같은 실내(2026-10-27 설명). 제한 시간이 있는지는 소스를 깊게 보지 않았다.
- 후보 B: 튜토리얼 방 5개(소형 화물, 장비 착용, 사용 아이템, 트럭 적재, 상점). 방마다 목표가 있고 다 끝나면 '교육 종료. 현장에 투입한다.'로 다음 구간으로 넘어간다. 배회 대상으로는 목표 흐름이 끼어든다.
- 카드는 후보 A를 기본 경로로 적었다(전이가 LAN 경로 하나뿐이어서 경로 탐색이 모호하지 않다). TUTORIAL을 쓰려면 `host_popup → lobby` 전이를 따로 추가해야 한다.

## 2. 카드에 넣은 것과 추정값

- 값을 실측으로 확인한 것은 없다. 아래는 전부 추정이다.
  - 모든 클릭 좌표(`point`): 메인 '게임 시작' (0.12, 0.633), LAN (0.443, 0.531), 팝업 닫기 (0.667, 0.421), 닉네임 '입장' (0.448, 0.572)과 '취소' (0.552, 0.572), 로비 시작 (0.906, 0.731). 씬 파일의 RectTransform을 1920x1080 기준 비율로 계산했고, 레이아웃 그룹이 정하는 값(LAN·STEAM 위치)은 추정이 더 크다. 2026-10-27 빌드의 실측 좌표(게임 시작 (0.1016, 0.6319), LAN (0.5641, 0.4792), 로비 시작 (0.8641, 0.7569))와 비교하면 메인 메뉴 y는 맞고, 팝업과 로비는 레이아웃이 바뀌었다(LAN이 왼쪽으로 옮겨 감, 닉네임 창 추가, 시작 버튼 라벨 '게임 시작' → '근무 시작').
  - `hud_rois`, 닉네임 창·팝업의 `roi` 상자, 모든 `detect_plan` 문구의 위치.
  - 예산: loading 180000(2026-10-27 시나리오의 베이스캠프 도착 대기), dead 120000(게임 오버 연출과 카운트다운 길이를 몰라 넉넉히), cutscene 90000.
  - `capabilities.pausable: false`(ESC 메뉴가 시간을 멈추는지는 소스에서 보지 않았다).
- `detect`는 gameplay(default), loading(`dark_gt 0.96`), cutscene(`letterbox`)만 쓴다(GTA 카드와 같은 관례). 메인 메뉴·팝업·로비·ESC 메뉴는 K1 전에는 구분되지 않아 모두 gameplay로 보인다.
- 금지 상태(forbidden): quit_confirm, leave_confirm, bug_report, join_flow, steam_invite. 금지 상태에서 나가는 전이는 두지 않았다(12-03 Main 수정). 금지 상태에 들어가면 세션이 멈추므로 사람이 Esc로 닫고 다시 시작한다.
- `explore_roam`은 `hold_control forward`와 `turn_away`만 쓰고 `unstuck`은 점프(Space)를 쓴다. 이 게임에서 Space는 점프다. 메뉴에서 Space·Enter는 선택된 버튼을 누를 수 있으므로 메뉴 상태에서는 기본 행동(`recover_menu`)이 Esc만 쓰는지 확인한다.

## 3. H에게 보낼 질문

소스로 정할 수 없고 사용자가 답해야 하는 것만 적는다.

1. **혼자 시작하는 버튼 순서.** 카드는 `게임 시작 → LAN → 닉네임 입력 → 입장 → 로비 → 근무 시작`(LAN 혼자 방)으로 적었다. 이 경로가 맞는가, 아니면 `게임 시작 → TUTORIAL → 로비 → 훈련 시작`을 쓰는가? 혼자 방에서 '근무 시작'을 누르면 준비 대기 없이 베이스캠프로 들어가는가?
2. **Steam 의존.** QA 실행 때 Steam 클라이언트를 켜 둘 것인가, 끌 것인가? 소스는 꺼져 있어도 LAN이 되게 짜여 있다. Steam이 켜져 있으면 STEAM 버튼이 활성이라 잘못 누를 위험이 있다.
3. **쓸 빌드와 실행 인자.** `UnloadFinal4V\UNLOAD.exe`(11-27)를 쓰는가? 직접 실행해도 되는가(`CKGameLauncher.exe`는 쓰지 않는 방침)? 시작 인자는 없어도 되는가(`lan.json`을 쓰는가)? 세이브 위치는 어디이고 백업이 필요한가(레지스트리 `HKCU\Software\DefaultCompany\My project`와 `AppData\LocalLow\DefaultCompany\My project`를 쓴다고 본다)?
4. **30분을 어디서 돌 것인가.** 베이스캠프(LAN 경로)인가, 튜토리얼 방인가, 출발 뒤 매장(TravelScene)인가? 베이스캠프에 제한 시간이나 날짜 진행이 있는가? 출발은 트럭 콘솔 E이고 카드 범위 밖으로 뒀다.
5. **죽음·관전·실패 화면에서 어떻게 빠져나오는가.** 혼자 죽으면 유령으로 계속 움직일 수 있는가, 곧 '해고 통보' 화면과 로비 자동 복귀로 가는가? 정산·복귀 화면은 스스로 끝나는가, 클릭이 필요한가? 게임 오버 뒤 로비에서 다시 '근무 시작'을 눌러도 되는가?
6. **키 배치·감도·언어.** 기본 배치(WASD, Shift, Space, E, Tab, 마우스)에서 바꾼 것이 있는가? 마우스 감도(설정 창)는 몇인가? 언어는 이 PC 레지스트리가 영어(`en`)인데 한국어로 맞출 것인가? 글자 단서는 두 언어를 다 적어 뒀다.
7. **창 1280x720을 어떻게 고정하는가.** 저장된 그래픽 설정이 FullScreenWindow 1920x1080(레지스트리)이다. 인게임 설정에서 창 모드 1280x720으로 바꾸고 유지를 눌러 저장해 두면 되는가? 아니면 2026-10-27 CGW처럼 레지스트리 값을 실행 전에 바꾸는가(이 에이전트는 레지스트리를 쓰지 않았다)? 시작 인자 `-screen-fullscreen 0 -screen-width 1280 -screen-height 720`이 저장된 설정을 이기는지도 모른다.
8. **그 밖에 확인이 필요한 것.** 닉네임 창에서 쓸 이름('qa'로 적었다, 8자·영문 가능)에 제한이 있는가? 처음 LAN을 열 때 Windows 방화벽 허용 창을 미리 눌러 둘 수 있는가?

## 4. 확인하지 못한 것과 남은 위험

- 실제 화면과 좌표(S0 필요). 팝업·로비 좌표는 2026-10-27 빌드와 레이아웃이 달라져 첫 실행에서 어긋날 가능성이 높다. 닉네임 입력이 SendInput 스캔코드로 들어가는지, 한글 입력기가 켜져 있을 때 어떻게 보이는지.
- 메뉴 상태는 K1 전에는 분류되지 않는다. 매크로 입력 실행은 K1 카드 반영 뒤에 한다.
- 소스가 빌드와 다를 가능성(작업 트리 변경, 11-27 01:00 이후).
- 버그 리포트·종료 확인 창의 실제 위치와 Esc 동작(소스 읽기만).
- 레지스트리 설정 값(언어, 창 모드)은 마지막 실행의 상태일 뿐 사용자가 쓸 값이 아닐 수 있다.
