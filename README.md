# SeungminQA

이 프로젝트의 현재 이름은 **SeungminQA**입니다. 이전 이름은 SentinelQA입니다.

빌드·조작법·시나리오만 받아 화면과 입력으로 게임을 플레이하고, 시행착오로 익히며, 사람 없이 이상을 찾아 보고하는 QA 에이전트를 연구하는 독립 프로젝트입니다.

| 위치 | 내용 |
|---|---|
| `plans/2026-11-02_연구계획/` | 연구 계획: 연구 질문, 환경, 단계, 상태(`STATUS.md`) |
| `research/` | 실험 기록, 연구 일지, 결정 기록 |
| `prototype-local-qa/docs/BLACKBOX_AGENT_PLAN.md` | 설계 기준(v2) |
| `SentinelQA/` | 옛 저장소(원격 `HSM1028/SentinelQA`). 이 저장소에서 제외 |

현재 실행 가능한 프로토타입은 `prototype-local-qa`에 있습니다.

- 실행 파일: `prototype-local-qa/artifacts/seungminqa-pixel/SeungminQA.exe`
- 실행 스크립트: `prototype-local-qa/Start-Prototype.ps1`
- 사용 가이드: `prototype-local-qa/README.md`

프로토타입은 내장 시험 환경에서 등록·시나리오 편집·반복 실행·취소·증거 보고를 지원합니다. 실제 게임 빌드의 OS 입력·캡처 Worker는 아직 연결하지 않았습니다.

2026-10-27에 소스 프로젝트·namespace·사용자 데이터 경로(`%LOCALAPPDATA%/SeungminQA/Pilot`)·모델 식별자(`seungminqa-player`)를 SeungminQA로 바꿨습니다. 기존 데이터는 첫 실행 때 `%LOCALAPPDATA%/SentinelQA/Pilot`에서 한 번 복사하며, 과거 실행 증거는 당시 이름을 유지합니다.
