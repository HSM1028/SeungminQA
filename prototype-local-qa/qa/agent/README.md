# agent

화면 캡처와 OS 입력만으로 게임을 플레이하는 QA 에이전트다. 구조는 `plans/2026-11-21_QA머신_계획/10_아키텍처.md`에 있다.

## 실행

`prototype-local-qa/qa` 폴더에서 가상환경의 파이썬으로 실행한다.

| 명령 | 하는 일 |
|---|---|
| `..\.venv\Scripts\python -m agent doctor` | 환경 점검(패키지, 캡처 백엔드, LM Studio, GPU, 디스크) |
| `..\.venv\Scripts\python -m agent run --game arena --seconds 60 --exe <Arena.exe 경로>` | 게임을 띄워 에이전트를 돌린다 |
| `..\.venv\Scripts\python -m agent run --game arena --dry-input` | 이미 떠 있는 창에 붙되 입력은 보내지 않는다 |
| `..\.venv\Scripts\python -m agent run --game cyberpunk2077 --load-save ManualSave-3 --load-save-time "2026-12-06 14:05"` | 에이전트 앞에서 메뉴로 그 수동 세이브를 불러온다(시작 화면은 일시정지·메인 메뉴. `--load-save-verify-only`는 행을 클릭하지 않고 확인만, `--dry-input`은 입력 없이 시작 화면·칸 글자만 확인. 실패하면 에이전트를 돌리지 않고 종료 코드 1) |
| `..\.venv\Scripts\python -m agent summarize <세션 폴더>` | 타임라인으로 지표를 다시 계산한다 |
| `..\.venv\Scripts\python -m unittest discover -s agent/tests -t .` | 시험 |

- `run`의 선택 인자: `--backend wgc|dxcam|gdi`, `--no-slm`, `--no-probe`, `--exe-args "..."`, `--out <폴더>`.
- 산출물은 `prototype-local-qa/artifacts/sessions/<game>/<시각>/`에 쌓인다: `timeline.jsonl`, `frames/`, `incidents/`, `summary.json`.

## 입력 모드

| 모드 | 명령 | 쓰는 곳 |
|---|---|---|
| OS 입력 | `--input os` (기본) | 모든 게임. 창이 전경이어야 하고 한 번에 게임 하나 |
| 가상 입력 | `--input virtual` | 수신기를 넣은 직접 만든 게임. 전경이 필요 없고 여러 개를 동시에 돌린다 |

- 게임 카드의 `input.modes`에 있는 모드만 쓸 수 있다.
- 여러 개 동시 실행: `..\.venv\Scripts\python -m agent multi --game arena --count 2 --exe <Arena.exe>`

## 실제 입력을 보낼 때

- 세션 동안 게임 창이 전경이어야 한다. 그동안 PC를 쓸 수 없다.
- **F8을 누르면 즉시 멈춘다.** 눌린 키를 전부 떼고, 다시 시작하기 전에는 아무 입력도 보내지 않는다.
- 키보드나 마우스를 만지면 에이전트가 손을 떼고 잠시 멈춘다. 타임라인에는 개입으로 기록된다.
- 다른 창을 전경으로 가져오면 입력이 멈춘다. 에이전트는 포커스를 되찾아 오지 않는다.

## 패키지

| 패키지 | 내용 |
|---|---|
| `contracts.py` | 구성요소 사이의 공용 계약(의도, 프레임, 관측, 믿음, 블랙보드, 사건 형식) |
| `timeline/` | 공통 시계, 사건 버스, 기록 |
| `harness/` | 캡처, 입력 프로세스, 프레임 기록기 |
| `perception/` | 화면 신호와 상태 분류 |
| `world/` | 게임 카드, 믿음, 기대 전이 |
| `bt/` | 행동 트리 엔진 |
| `slm/` | 로컬 SLM 조언자 |
| `probe/` | 비정상 플레이(탐침) |
| `incidents/` | 사건 탐지와 증거 묶음 |
| `metrics/` | 연속성 지표 |
| `runtime/` | 조립: 루트 트리, 감시자, 세션 |
| `eval/` | 아레나 채점기 |

게임별 데이터는 `prototype-local-qa/qa/games/<game>/`에 둔다.
