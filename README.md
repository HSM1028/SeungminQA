# SeungminQA

화면 캡처와 OS 입력만으로 상용 3D Windows 게임을 자율 플레이하고, 실행 타임라인·이상 징후(Incident)·자연스러움 지표를 기록하는 **블랙박스 게임 QA 에이전트 및 데스크톱 프로토타입**입니다.  
게임 메모리 읽기나 내부 SDK 훅 없이 동작하며, 행동 트리(BT)·로컬 비전-언어 모델(VLM)·고주파 위협 서보를 결합했습니다.

- **상세 기술 문서 (Notion):** [SeungminQA — 기술 아키텍처 & 연구 포트폴리오](https://app.notion.com/p/SeungminQA-4328ccce350981b294c8e58fcca4d580) *(아키텍처·모듈 계약, R6~R13 시행착오·트러블슈팅, `EXP-001~010` · `ADR 0001~0007`, UNLOAD 4P LAN 분석 노트)*
- **시연 영상 (YouTube):** [Cyberpunk 2077 3분 자율 플레이](https://youtu.be/fVKYUq4A8vg) · [UNLOAD 4인 LAN 3분 버그 탐색](https://youtu.be/mY2Ev6O4CLU)

> **개발 기간 및 커밋 일자 안내**
> - **실제 개발 기간:** `2026.09 ~ 2026.12` (1인 개인 프로젝트, 2026-10-27 이전 프로젝트명 `SentinelQA`에서 개명)
> - **커밋 일자 관련:** 개인 프로젝트 특성상 초기 `SentinelQA` 저장소에서의 분리·개명 과정 중 기준선 재구성(`f5a39da`, `2026-11-02`), 로컬 실험 후 일괄 커밋, 병렬 `git worktree` 실험 및 병합으로 인해 **GitHub에 표시되는 커밋/업로드 일자는 실제 일별 개발 시점과 정확히 일치하지 않습니다.** (현재 저장소 히스토리는 `2026-11` 39건, `2026-12` 709건으로 집중 기록되어 있습니다.)
> - `2026.09` 초기 기획·발표 산출물은 [Presentation_2026-09-10/](Presentation_2026-09-10/)와 [Presentation_2026-09-11/](Presentation_2026-09-11/)에 남아 있습니다.

---

## 1. 데모 영상

> 대용량 미디어(`*.mp4`, `**/artifacts/`)는 `.gitignore`로 Git 추적에서 제외되어 있습니다.

### 1-1. Cyberpunk 2077 — 블랙박스 자율 플레이 (3분 하이라이트)

[![SeungminQA Cyberpunk 2077 테스트 영상](https://img.youtube.com/vi/fVKYUq4A8vg/hqdefault.jpg)](https://youtu.be/fVKYUq4A8vg)

- **YouTube:** https://youtu.be/fVKYUq4A8vg (`하승민_SeungminQA_CyberPunk2077_테스트영상`)
- 로컬 보관 경로: `prototype-local-qa/artifacts/archive/videos/cyberpunk_highlight_180s.mp4` (`00:02:59.97`, `52.74 MB`, `1280×720`, `30 fps`, `H.264 High`, `yuv420p bt709`, 무음)

`I WALK THE LINE` 메인 퀘스트 구간, 전 구간 수동 입력 `0` · 사망 `0` · 실속 `1.0×` 기준:

| 구간 | 챕터 | 주요 동작 |
| --- | --- | --- |
| `00:00 – 00:20` | `01` 몰 외부 진입 교전 | 돌진 적 제압, 이동 중 재장전, 피격 방향 회전 후 연속 헤드샷 |
| `00:19 – 00:40` | `02` 정문 돌파 · 로비 진입 | 외부 교전 후 정문 정렬 및 이중 유리문 통과, 아트리움 진입 |
| `00:40 – 01:01` | `03` 로비 실내 교전 및 회복 | 엄폐물 사이 근·중거리 교전, 저체력 회복 아이템 사용 후 제압 |
| `01:00 – 01:20` | `04` 주변 제압 · 목표 차량 확보 | 목표 차량 접근, 차량 도달·적 처치 동시 완료 후 다음 단계 전환 |
| `01:19 – 01:40` | `05` 차량 접근 · 단말 접속 | 차량 측면 우회, `[F] Jack In` OCR 인식 및 1회 시도 성공 |
| `01:40 – 02:01` | `06` 접속 후 로비 교전 | 근접 돌진 적 후퇴 사격 대응, 원거리 표적 전환 및 이동 재장전 |
| `02:00 – 02:21` | `07` 시네마 요원 대면 · 목표 완료 | 대화 분기 처리, 샤드 전달 후 몰 탈출 목표 전환 |
| `02:21 – 02:41` | `08` 접선 지점 도달 · 몰 이탈 | 광장 이동, 대기 차량 접선 완료 후 대로 방향 이탈 |
| `02:40 – 03:00` | `09` 야간 도로 경로 주행 | 야간 오픈월드 미니맵 경로선 추종 (급회전·충돌·우회·정지 `0`건) |

### 1-2. UNLOAD — 4인 LAN 멀티플레이 동시 QA 및 버그 탐색 (구 SentinelQA 시기)

이전 프로젝트명 **SentinelQA** 시절(개명 전후 초기 단계), 4인 협동 배송 게임 **UNLOAD**에서 2×2 LAN 4개 창을 한 PC에서 동시에 실행·배치·녹화하며 정상 플레이와 비정상 플레이(`chaos`)를 병행해 결함을 탐색한 영상입니다.

> **참고:** 여기서 사용된 `inGameBot` (`-ckg-qa-bot`, [cgw-4p-bot.json](prototype-local-qa/qa/parties/cgw-4p-bot.json))은 단일 PC의 Windows 전경 포커스 제약을 넘어 **동시 4개 클라이언트 오케스트레이션만을 위해 추가한 전용 컨트롤 옵션**입니다. 프로젝트의 핵심 QA 에이전트 아키텍처는 아니며, 외부 상용 게임 범용 적용을 위한 본체는 화면 캡처와 OS 입력만으로 동작하는 블랙박스 `agent/`입니다.

[![SeungminQA UNLOAD 4인 LAN 테스트 영상](https://img.youtube.com/vi/mY2Ev6O4CLU/hqdefault.jpg)](https://youtu.be/mY2Ev6O4CLU)

- **YouTube:** https://youtu.be/mY2Ev6O4CLU (`하승민_SeungminQA_2_Unload 테스트 영상`)
- 로컬 보관 경로 (3분 편집본 · 권장): `prototype-local-qa/artifacts/archive/videos/unload_4p_lan_highlight_180s.mp4` (`00:03:00.00`, `88.79 MB`, `1920×1080`, `30 fps`, `H.264 High`, `yuv420p bt709`, 원본 무음 트랙 유지)
- 로컬 보관 경로 (7분 풀 자막본): `prototype-local-qa/artifacts/archive/videos/unload_4p_lan_bug_discovery_sub.mp4` (`00:07:13.23`, `394.94 MB`, `1920×1080`, `30 fps`)

| 사분면 | 역할 (`inGameBot`) | 수행 동작 |
| --- | --- | --- |
| **P1** (좌상단 · Host) | 정상 · 소형 수거 (`loot`) | 매장 소형 아이템 수거 및 복귀 적재 (3종 합계 `2,500` 적재 완료 후 동료 대기) |
| **P2** (우상단 · Client) | 정상 · 협동 운반 (`cargo`) | 포털 너머 백룸 진입, 크리처 회피, 대형 화물 포장 및 2인 협동 운반 |
| **P3** (좌하단 · Client) | 정상 · 협동 운반 (`cargo`, `coop`) | 대형 화물 발차기 각도 보정, P2와 포털·트럭 구역까지 2인 협동 운반 |
| **P4** (우하단 · Client) | 비정상 · 버그 유발 (`chaos`) | 벽 비비기(`rub wall`), 벽 앞 드롭·픽업 반복(`drop/pick at wall`), 입력 연타(`input spam`) |

**영상에서 자동 포착된 실제 이상 징후 2건:**

- **대형 화물 투입구 끼임** (3분본 `01:48 – 02:02` / 원본 `03:34 – 03:46`): P2·P3가 협동 운반한 대형 흰색 화물이 트럭 `ITEM INTAKE` 투입구에 비스듬히 끼여 수납되지 않고 세션 후반까지 잔존.
- **가방 UI 고정 및 복귀 소프트락** (3분본 `02:08 – 02:31`, 경고 `02:47 – 03:00` / 원본 `03:57 → 07:13`): P4(`chaos`, `PLAYER-0175`)가 벽 앞에서 `drop/pick at wall`을 수행한 직후 `[BAG]` UI가 닫히지 않고 3분 이상 고정. 가방 창에는 `현재 : 01 (가방 내 금액 : 1,200)`이 표시되나 하단 HUD는 `BAG 현재 00`으로 수량 상태가 불일치하며, `06:20` 복귀 단계에서도 미탑승 상태에 머물러 출발 단말에 `"전 인원이 도착하지 않았습니다."` 경고가 발생.

### 1-3. SeungminQA Studio GUI (빌드 · 조작 · 시나리오 설정)

`prototype-local-qa/src/`의 데스크톱 프로토타입(C# / `.NET 10` / `Avalonia 11.3.7`)에서 빌드 등록(폴더 SHA-256 지문), 조작 프로필 매핑, JSON 시나리오 편집, 로컬 LM Studio 모델 연결, 실행 이력 조회를 GUI로 수행할 수 있습니다.

| 빌드 라이브러리 (SHA-256 지문 등록) | 조작 프로필 (키·유지시간 매핑) |
| :---: | :---: |
| ![빌드 라이브러리](prototype-local-qa/docs/images/studio/05-demo-builds.png) | ![조작 프로필](prototype-local-qa/docs/images/studio/03-controls.png) |

| 시나리오 편집기 (단계 + 상태 분류 JSON) | 게임 실행 (대상 빌드·시나리오·파티 선택) |
| :---: | :---: |
| ![시나리오 편집기](prototype-local-qa/docs/images/studio/02-scenarios.png) | ![게임 실행](prototype-local-qa/docs/images/studio/01-run.png) |

<details>
<summary>추가 화면 보기: 실행 기록 / 로컬 모델 설정</summary>

| 실행 기록 (단계 결과·증거 폴더) | 설정 · 모델 (로컬 LM Studio) |
| :---: | :---: |
| ![실행 기록](prototype-local-qa/docs/images/studio/04-history.png) | ![설정 및 모델](prototype-local-qa/docs/images/studio/08-settings.png) |

</details>

---

## 2. 검증된 핵심 결과

모든 수치는 로컬 실행 로그 및 병합된 `main`(`c17a82c`, `arch-v6.12` `d87d96e` 트리 기준) 실측 값입니다.

| 항목 | 결과 | 비고 / 산출 기준 |
| --- | --- | --- |
| 상용 3D 게임 목표 진행 | 메인 퀘스트 **연속 7개 목표 완료** | Cyberpunk 2077 `mission_v4` (`arch-v6.5~v6.9`, 600초 연속 세션 R6~R10). OCR 플리커 및 보조 행 삽입은 완료 수에서 제외 |
| 장시간 주행 안전성 | 워치독 위반 `0` · 런타임 에러 `0` · 세션 중 사망 `0` | R6~R12 600초 세션 기준. `dt_ms > 500 ms` `0`건 |
| 자연스러움 정량 점수 | 완주 대표 세션 **`88.0 / 100`** | [naturalness_score.py](prototype-local-qa/qa/agent/metrics/naturalness_score.py) 기준(`20261208-121923`, 600.8초 수록, `active_decision_flow 24.9/25`, `combat_quality 13.3/15`, `deaths=0`, `operator_input=0`) |
| 범용 코어 누출 감사 | **`CLEAN (0 hits)`** | `python -m agent.eval.c5_audit --fail-on-leak` (v2 범용 코어 9개 모듈, `6,938 SLOC`) |
| 에이전트 코드 규모 | 프로덕션 `191`파일 (`56,845 SLOC`) | 테스트 `153`파일 (`64,549 SLOC`) 별도 (`c5_audit` 집계) |
| 자동화 단위 테스트 | **`5,677 / 5,679` 통과** (`162.4 s`, 에러 `0`) | `python -m unittest discover -s agent/tests -t .` (실패 2건 상세는 하단 [현재 한계](#6-현재-한계-및-알려진-이슈) 참조) |

**R6~R12 연속 진행 타임라인 (Cyberpunk 2077, `I WALK THE LINE`, 600초 세션):**

- **R6 (`arch-v6.5`):** `Connect to the van.` 완료(`275.98 s` 1회 접속 → `322.00 s` 완료) + `75.9 s` 실교전
- **R7 (`arch-v6.6`):** `Confront the agent.` 진입, 적대 배너 네온 오탐 제거 (`cbt_start 27→4`)
- **R8 (`arch-v6.7`):** `Find the agent in the cinema.` → `Confront the agent.` → `Talk to the agent.` 연속 3목표 완료 (필수 대화 9턴)
- **R9 (`arch-v6.8a`):** 반복 선택 대화 이탈(`away_route`) 후 `Leave the Grand Imperial Mall.` → `Talk to Placide.` 연속 2목표 완료 (`stall 0.0`)
- **R10 (`arch-v6.9`):** 잠긴 문 우회 도입(`prompt_locked_skip 75→8`), `Meet with Placide’s people.` 완료 후 퍼시피카 오픈월드 `350M → 100M` 진입
- **R11~R12 (`arch-v6.10~v6.11`):** `Head to Batty’s Hotel.` `25M` 계단 직전 도달 (`route_restored 0→4`, `prompt_locked_skip 0`)

---

## 3. 아키텍처

```mermaid
flowchart LR
  Cap["Screen Capture (DXcam / WGC / GDI)"] --> Perc["Perception (Classifier, Depth, OCR, Minimap, HUD)"]
  Perc --> World["World & Memory (gamecard, Costmap, TopoNav, SubgoalMemory, ThreatTracker)"]
  World --> BT["Behavior Tree (bt/)"]
  World --> VLM["Async Local VLM Advisor (slm/subgoal_v4.py)"]
  World --> Servo["Threat Servo (control/servo.py)"]
  VLM --> BT
  BT --> Ctrl["Control (channel_controller.py, smooth_motor.py)"]
  Servo --> Ctrl
  Ctrl --> Guard["Safety Watchdog (F8 / Foreground / Operator Yield)"]
  Guard --> Input["Input Harness (OS SendInput / Virtual IPC)"]
  Cap --> Ev["Timeline, Incident Detectors & Naturalness Scorer"]
  Ctrl --> Ev
  Ev --> Report["HTML / SVG / MP4 Evidence Report"]
```

### 아키텍처 진화 요약

| 단계 | 핵심 전환 | 의도 |
| --- | --- | --- |
| **Studio Pilot (`0.2`)** | C# / Avalonia 데스크톱 도구 + JSON 시나리오 + 합성 Test Arena | 시나리오 검증, 다중 창 파티 실행, 증거 보고 골격 구축 |
| **4P LAN 오케스트레이션 (`inGameBot`)** | 동시 4창 LAN 제어 전용 옵션 ([cgw-4p-bot.json](prototype-local-qa/qa/parties/cgw-4p-bot.json)) | 단일 PC 4클라이언트 동시 오케스트레이션만을 위해 추가한 컨트롤 옵션으로, 투입구 끼임·가방 UI 고정 결함을 자동 포착 |
| **arch-v2 ~ v3** ([ADR 0007](research/decisions/0007-gemini-arch-v2-pivot.md)) | `plugins.py`, `c5_audit.py`, `topo_nav.py`, `servo.py` 도입 | 게임 특화 코드와 범용 코어 분리, 위상 프론티어 탐색 및 고주파 추적 서보 |
| **arch-v4 ~ v5** | `subgoal_v4.py`, `subgoal_memory.py`, `subgoal_leaves.py`, `naturalness_score.py` | 저주파 비동기 VLM의 시각 서브목표를 고주파 BT 실행과 분리해 반응성 확보 |
| **arch-v6.0 ~ v6.12** | `channel_controller.py`, `local_costmap.py`, `threat_tracker.py` + 실게임 결함 패치 12회 | 입력 채널 단일 소유권·키 짝(down/up) 정합, HUD 오인식·잠긴 문·반복 대화 루프 해소 |

---

## 4. 주요 구현 및 실게임 문제 해결

- **입력 소유권과 안전장치:** `control/channel_controller.py`로 이동·전투 입력 소유권을 분리해 방향키 down/up 누수를 차단했습니다. `F8` 비상 정지, 전경 창 이탈 시 자동 정지, 사용자 키보드·마우스 개입(`operator_input`) 즉시 양보, 조준선 확인 기반 사격 게이트를 유지합니다.
- **메모리 접근 없는 노이즈 HUD 인식:** 어두운/발광 배경에 묻히는 상호작용 프롬프트는 화이트 탑햇 기반 밝은 획 전처리 폴백 OCR(`arch-v6.4`)로 보완했습니다. 붉은 네온 번짐에 따른 적대 배너 오탐을 이미 잠긴 상태 유지 조건과 마진 기준으로 줄였고(`arch-v6.6`), 5줄 이상 쌓이는 대화 선택지는 하단 기준 템플릿 상단 여백 보정(`arch-v6.7`)으로 인식했습니다.
- **탐색 교착 및 대화 루프 탈출:** 잠긴 문(`Force Open` 등) 프롬프트 반복 시 방위 섹터를 차단하고 28초 우회 래치를 걸어 경로 복귀 진동을 줄였습니다(`arch-v6.9~v6.10`). 연속 서브목표 체인이 시작 거리보다 크게 멀어지면 경로 추종으로 반환하고(`arch-v6.11`), 천장이 낮은 계단의 `parkour_climb` 오지시를 도보 상승으로 하향했습니다(`arch-v6.12`). 미니맵 경로가 뒤쪽으로 이어지는 반복 선택 대화는 자동 이탈합니다(`arch-v6.8/v6.8a`).
- **게임 비의존성 관리:** `agent/eval/c5_audit.py`로 신규 범용 모듈 9개의 게임 특화 문자열 누출을 자동 검사하며, 게임별 좌표·템플릿·규칙은 `prototype-local-qa/qa/games/<game>/gamecard.json`에 분리합니다.

---

## 5. 기술 스택 및 저장소 구조

- **QA Agent (`prototype-local-qa/qa/agent/`):** Python `3.11.9`, PyTorch `2.14.1+cu130`, Transformers `5.24.1`, OpenCV `5.1.0.95`, NumPy `2.4.6`, Pillow `13.0.0`, DXcam `0.3.0`, imageio-ffmpeg `0.8.2`, Tesseract OCR, LM Studio 로컬 VLM (`qwen/qwen3.5-9b` 등 OpenAI 호환 API)
- **Desktop Studio (`prototype-local-qa/src/`):** C#, `.NET 10` (`net10.0-windows10.0.19041.0`), Avalonia UI `11.3.7` (`Core` / `Application` / `Adapters` / `Studio` 계층 분리)
- **자체 시험 환경 (`arena/`):** Unity 기반 자체 아레나 프로젝트

```text
SeungminQA/
├── prototype-local-qa/
│   ├── qa/
│   │   ├── agent/                 # 자율 QA 에이전트 (bt, control, eval, harness, incidents, metrics, perception, probe, report, runtime, slm, spikes, timeline, world, tests)
│   │   └── games/                 # 게임 카드 (arena, cyberpunk2077, gta5, l4d2, stardew, unload)
│   ├── src/                       # SeungminQA Studio (.NET 10 / Avalonia 11)
│   ├── eng/                       # 검증 스크립트 (verify.ps1 등)
│   └── docs/                      # 아키텍처·프로토콜·검증 문서
├── plans/                         # 설계 계획서, 게이트 정의, 진행 상태 (STATUS.md)
├── research/                      # 실험 사전등록·결과 (EXP-001~010), 연구 일지, 결정 기록 (ADR 0001~0007)
├── arena/                         # 자체 시험용 Unity 아레나
├── Presentation_2026-09-10/       # 초기 포트폴리오 기획·발표 자료 (2026.09)
└── Presentation_2026-09-11/       # 초기 아키텍처 다이어그램·메모 (2026.09)
```

---

## 6. 현재 한계 및 알려진 이슈

- **다중 게임 실측 범위:** 블랙박스 `agent/`의 6개 `gamecard.json`은 모두 `verified: false` 상태이며, 장시간 블랙박스 자율 플레이 검증은 Cyberpunk 2077에 집중되어 있습니다. UNLOAD 4인 LAN 버그 탐색의 `inGameBot`은 동시 4개 오케스트레이션만을 위해 추가한 컨트롤 옵션이며, 블랙박스 `agent/`용 나머지 카드(`arena`, `gta5`, `l4d2`, `stardew`, `unload`)는 설계·초기 실험 수준입니다.
- **레거시 미션 코드 잔존:** `c5_audit` 기준 프로덕션 SLOC의 `21.6%`(`30`파일, `12,271 SLOC`)가 `legacy_mission_bloat`로 분류되어 있으며, 점진적 이관 대상입니다.
- **단위 테스트 기존 단언 불일치 2건:** `5,679`건 중 2건이 실패합니다.
  - `agent.tests.test_game_cards.L3CardTest.test_scope_promises` (`game='unload'`): 구 규칙(`probe.allowed == []`) 단언과 ADR `0007`에서 추가한 탐침 6종 간의 불일치
  - `agent.tests.test_visual_wiring.DepthWithoutMapTest.test_cyberpunk_card_turns_depth_on`: `depth.hz` 구 기대값 `3`과 현재 카드 설정 `6` 간의 불일치
- **OS 입력 및 세이브 리로드 제약:** `--input os` 모드는 Windows 전경 포커스를 독점합니다. 세이브 보호 및 실행 환경 격리 제약으로 사이버펑크 R6~R13은 특정 수동 세이브 자동 리로드 대신 연속 진행 세션으로 수행했습니다.
- **관측된 저심각도 이상 징후:** 장시간 실행 시 게임 프로세스의 S3 `handle_growth`(R13 실측 `7213 → 7266`, `11.99 handles/min`)가 기록되었습니다.
- **병렬 실험 브랜치 보존:** `c17a82c` 병합에서 `main` 작업 트리는 실게임 검증본인 `gemini/arch-v4-subgoal`(`arch-v6.12`, `d87d96e`)으로 채택했습니다. 이전 `main`의 `nav-wire U1~U3e` 트랙(`Navigator`, `PlaceStore`, `--load-save`)은 첫 번째 병합 부모(`91ac8a8`)와 태그 `archive/main-nav-wire-u3e`에 그대로 남아 있습니다.

---

## 7. 실행 및 검증 방법

```powershell
# 1) 환경 점검 (패키지, 캡처 백엔드, LM Studio, GPU)
Set-Location prototype-local-qa\qa
..\.venv\Scripts\python -m agent doctor

# 2) 입력 없이 관측·인식만 확인 (dry-input)
..\.venv\Scripts\python -m agent run --game cyberpunk2077 --seconds 60 --dry-input --no-probe

# 3) 자율 에이전트 실행 (실행 중 F8로 즉시 중단)
$env:QA_SUBGOAL = "1"
$env:QA_SERVO = "1"
..\.venv\Scripts\python -m agent run --game cyberpunk2077 --seconds 600 --no-probe

# 4) 범용 코어 누출 감사 및 단위 테스트
..\.venv\Scripts\python -m agent.eval.c5_audit --fail-on-leak
..\.venv\Scripts\python -m unittest discover -s agent/tests -t .
```

세부 실행 옵션과 Desktop Studio 프로토타입 안내는 [prototype-local-qa/qa/agent/README.md](prototype-local-qa/qa/agent/README.md) 및 [prototype-local-qa/README.md](prototype-local-qa/README.md)에서 확인할 수 있습니다.
