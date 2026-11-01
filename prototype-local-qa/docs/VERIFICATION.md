# Local Pilot 0.1 검증 기록

실게임 Qwen 프로토타입의 최신 범위와 결과는 [1차 보고서](QWEN_FIRST_REPORT.html)를 참조하세요. 아래 게임 미실행 기록은 이전 단계입니다.

현재 UI 수정본과 검증은 [흰색 픽셀 UI](PIXEL_UI.md)를 참조하세요. 아래 기록은 이전 버전의 증거입니다.

기록일: 2026-09-17 KST. 범위: 게임 빌드 없는 단일 PC 프로토타입. 정식 W00 승인 기록이 아닙니다.

## 최종 결과

| 검증 | 결과 | 증거 |
|---|---|---|
| 잠금 의존성 복원 | PASS | `../artifacts/verify-20260917-012840/restore.log` |
| Release 빌드 | PASS, 경고 0 / 오류 0 | `../artifacts/verify-20260917-012840/build.log` |
| Core/Application/Adapters + 실제 로컬 모델 | 20/20 PASS | `../artifacts/verify-20260917-012840/core.log` |
| Avalonia Headless GUI 흐름 | 12/12 PASS | `../artifacts/verify-20260917-012840/ui.log` |
| 프로덕션 프로젝트 참조 방향 | 4개, 위반 0 | `../artifacts/verify-20260917-012840/architecture.json` |
| 등록된 NuGet 취약점 조회 | 보고된 취약점 0 | `../artifacts/verify-20260917-012840/package-audit.json` |
| 기존 W00 DSL v1 스키마에 실행 경로 대조 | 12개 경로 PASS | 아래 기준 스키마 및 저장된 specification.json |
| 배포 폴더 생성 | PASS, 67개 파일 / 약 146.8MiB | `../artifacts/app/` |
| 실제 Windows Studio 시작 | PASS, 창 제목/핸들 존재, Responding=true | `../artifacts/verify-20260917-012840/native-startup.json` |
| 실제 게임/OS 키 입력/WGC/두 PC 시험 | NOT_RUN | 대상 빌드 없는 단계 |
| 독립 Reviewer의 Wave 판정 | NOT_RUN | 이번 결과는 로컬 자체 검증이며 정식 Wave 판정이 아님 |

명령: `./eng/verify.ps1 -WithLocalVision`. 사용자 데이터를 쓰지 않는 별도 검증 폴더에서 수행했습니다. 콘솔 기반 검사 20개이며 기존 W00의 NUnit/xUnit 14개와 다른 검사 집합입니다. GUI 12개는 실제 Avalonia 컨트롤 이벤트·렌더러를 구동하지만 OS 마우스/키 입력으로 UI를 조작한 시험은 아닙니다. 네이티브 앱 시작 확인은 별도 실제 프로세스에서 수행했습니다.

## 검사한 동작

문서 버전 저장과 다시 열기, 실행 스냅샷 분리, JSON 미지원 필드 거절, 미지원 노드/끊어진 연결 거절, 잘못된 입력 방식/유지 시간 거절, 원격 추론 주소/잘못된 ROI 거절, 정상 3회 반복과 PNG SHA-256, 실패 주입 및 실패 상한, 잘못된 키 매핑에서 성공 전이 거절, 순환 방문 상한, hold 취소 시 해제, Run 취소 및 결과 보존, 일시정지/재개/사람 개입 기록, 동시 실행 거절, 외부 파일 지문 및 외부 실행 차단, 모델 기권, 변조된 실행 지문 거절, JSON 왕복 안정성, null/End 조건 거절을 확인했습니다.

GUI에서는 프로필 복제/저장, 새 경로 작성/저장, 노드 이름 변경 시 시작 참조 갱신, 원격 주소 저장 거절, 캠페인 시작, 3회 성공, 일시정지 기록, FFmpeg 영상 생성, 결과 저장, 실패 주입, 전체 중단을 검사했습니다.

## 로컬 모델 실측

LM Studio에 설치된 `qwen3.5-4b`, API 식별자 `sentinelqa-vision`, GPU 적재, 컨텍스트 8192, 병렬 요청 1. 모델 로드가 완료된 상태에서 내장 시험 PNG를 전달했습니다.

| 합성 화면 | 기대 / 반환 | 요청 경과 |
|---|---|---|
| MainMenu | 일치 | 0.7811초 |
| Gameplay | 일치 | 0.7682초 |
| PauseMenu | 일치 | 0.7574초 |

이는 예열된 환경에서 화면당 1회 측정한 3개 표본입니다. 백분위 지연, 실제 게임 정확도, 게임과 GPU 공유 부하, 고속 플레이 성능을 증명하지 않습니다. 모델을 켠 전체 경로 1회도 성공했고 Perception 결과 5개가 시간선에 저장됐습니다. 해당 통합 경로는 단계 기한 15초, 경로 100초, 캠페인 120초를 명시했습니다. 기본 GUI 시나리오의 단계 기한 2초와 구분해야 합니다.

증거: `../artifacts/verify-20260917-012840/core/real-vision/observations.json`. 검증 후 이번 작업이 로드한 모델을 해제하여 GPU 메모리를 반환했습니다. 모델을 끈 GUI 실행은 계속 사용할 수 있습니다.

## 발견 후 수정한 문제

종료 노드의 `timeoutMs=null`을 JSON에서 생략한 뒤 다시 읽으면 DTO 기본값 2000으로 바뀌어 계획 지문이 달라졌습니다. 기본값을 null로 바꾸고 비종료 노드의 기한을 명시했습니다. 최종 검사에서 직렬화 왕복과 실행 지문 검사를 통과했습니다. 모델 관측 결과가 UI에만 남던 부분도 시간선에 기록하도록 수정했습니다. 저장소의 알 수 없는 스키마 버전은 덮어쓰지 않고 거절합니다.

초기 개발 중 실패한 `core-02`/`ui-01` 및 첫 빌드 로그는 이력을 위해 남아 있습니다. 최종 판정은 `verify-20260917-012840`에만 연결됩니다.

## 계약과 보존 경계

기준 스키마는 기존 저장소의 `schemas/v1/route.schema.json`, SHA-256 `a07f541a9615e319696ec99e83a937d66783e491a042f94d587c53eab2f67f80`입니다. PowerShell `Test-Json -SchemaFile`로 최종 검사 Run의 경로 12개를 대조했습니다. Pilot은 해당 envelope의 제한된 8개 노드만 구현하므로 모든 DSL 기능을 지원한다고 해석하면 안 됩니다.

기존 저장소 HEAD는 `eef2f56dfdfa1e7e7f75b3c099a21a6fd3ac7c3d`, 기존 dirty/staged 항목 목록은 시작 시와 같습니다. 구현 파일은 형제 폴더 `prototype-local-qa`에만 작성했습니다. 기존 파일 전체의 내용 불변을 재해시한 검사는 수행하지 않았습니다. 커밋·푸시는 하지 않았고 W00/W01 상태를 바꾸지 않았습니다.

`artifacts/source-manifest.json`은 이 인도본의 소스·설정·문서 SHA-256 목록이고, `artifacts/app-manifest.json`은 배포 파일 목록입니다. 아직 정식 배포/릴리스 인증이 아닙니다.

## 바로 볼 수 있는 증거

- [실행 화면 PNG](../artifacts/verify-20260917-012840/ui/07-live-paused.png)
- [정상 3회 반복 HTML 보고서](../artifacts/verify-20260917-012840/ui/runs/7115fb6ce6914fa3b755302b32001509/report.html)
- [실패 주입 HTML 보고서](../artifacts/verify-20260917-012840/ui/runs/9696715d725b40308869af329e28dddb/report.html)

