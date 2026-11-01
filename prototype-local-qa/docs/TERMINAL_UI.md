# 터미널 / 도트 UI

현재 UI 수정본과 검증은 [흰색 픽셀 UI](PIXEL_UI.md)를 참조하세요. 아래 기록은 이전 버전의 증거입니다.

## CRT 수정본 — 사용자 제공 예시 반영

녹색 단색 CRT/TUI 구성으로 변경했습니다. 큰 통계 카드를 NAME/CATALOG/SYNOPSIS/DESCRIPTION 텍스트 목록으로 교체하고, 녹색 반전 메뉴 막대·대괄호 버튼·이중 선 패널·픽셀 컴퓨터 그림을 적용했습니다. 글꼴은 Consolas와 DotumChe/Malgun Gothic입니다. 옅은 정적 주사선은 오른쪽 위 CRT 버튼으로 전환합니다. 깜빡임이나 문자 왜곡은 없습니다. 샘플 화면 PNG와 모델 입력은 변경하지 않았습니다.

최종 검증: Release 빌드 경고 0/오류 0, 기존 GUI 12개 흐름 PASS. 1360×900 화면, 1080×720 화면, 주사선 OFF 화면을 렌더링해 확인했습니다. 작은 창에서 본문은 스크롤되며 메뉴와 중단 버튼은 유지됩니다. 증거 폴더는 `artifacts/ui-crt-02`입니다. UI 검사는 Avalonia Headless이며 이번 수정본의 실제 Windows 창 재시작 검증은 NOT_RUN입니다.

이전 앱이 실행 중이므로 강제 종료하지 않았습니다. 새 배포는 `artifacts/app-crt`에 보관했고 `Start-Prototype.ps1`을 새 경로로 연결했습니다. 편집 내용을 저장한 후 이전 창을 닫고 실행하면 기존 사용자 데이터 폴더를 사용합니다. 현재 CRT ON/OFF 선택은 창을 열어둔 동안만 유지됩니다.

[CRT 화면](../artifacts/ui-crt-02/01-home.png) · [주사선 OFF](../artifacts/ui-crt-02/01-home-crt-off.png) · [작은 창](../artifacts/ui-crt-02/01-home-compact.png)

## 초기 터미널 테마 기록

2026-09-17: Studio의 표시 계층에 터미널 테마를 적용했습니다.

- 검정·짙은 녹색 배경, 라임색 선택 표시, 황색 주의/중단 표시.
- 5×7 셀 기반 SENTINEL 픽셀 로고와 16px 간격의 옅은 도트 격자. 장식은 입력을 가로채지 않습니다.
- Cascadia Mono → Consolas → Malgun Gothic 글꼴 구성. 추가 글꼴 설치나 다운로드가 필요하지 않습니다.
- 각진 패널·버튼·입력창·목록, 번호가 붙은 메뉴, 명령 프롬프트 형태의 상태 표시.
- 입력 포커스와 버튼 hover/pressed 상태도 동일한 색상 체계로 구성했습니다. 깜빡임·화면 노이즈 애니메이션은 사용하지 않습니다.

변경 파일은 Studio의 테마/장식 및 화면 코드입니다. 이전 소스 manifest와 대조하여 Core/Application/Adapters가 동일함을 확인했습니다. 시험 환경 PNG와 모델 입력, 실행 규칙, 저장 데이터 형식은 변경하지 않았습니다.

검증: Release 빌드 경고 0·오류 0, 기존 Avalonia Headless GUI 흐름 **12/12 PASS**. 개요·캠페인·시나리오 렌더링을 시각 확인했습니다. 배포 후 실제 Windows 창 `SentinelQA Studio — Terminal Pilot`의 생성과 응답 상태를 확인했습니다. OS 입력을 통한 GUI 자동 조작 검증과 실제 게임 시험은 이번 스타일 변경 범위에 포함하지 않았습니다.

증거: `artifacts/ui-terminal-01/`. 해당 폴더의 `ui-checks.txt`, 화면 PNG, `native-startup.json`, `source-manifest.json`, `app-manifest.json`을 참조합니다. 기존 `artifacts/source-manifest.json`과 `artifacts/app-manifest.json`은 이전 인도본의 기록으로 유지했습니다.

[개요 화면](../artifacts/ui-terminal-01/01-home.png) · [캠페인 화면](../artifacts/ui-terminal-01/06-campaign.png)
