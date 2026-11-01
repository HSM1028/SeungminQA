# SeungminQA — 흰색 픽셀 UI

2026-09-17. 사용자 제공 mainBox.png의 흰 글자, 차콜 배경, 픽셀 서체와 여백을 적용했습니다.

## 적용

- GalmuriMono9를 앱 리소스로 포함했습니다. 한글/영문 모두 같은 픽셀 서체를 사용하며 별도 OS 설치가 필요하지 않습니다.
- 기본 본문 20px, 제목 40px, 작은 라벨 10px. Alias 렌더링으로 색 번짐을 제거했습니다.
- 배경 #191919, 흰색 본문과 회색 보조문. 녹색 발광, CRT 주사선, 겹친 테두리, 컴퓨터 장식과 대괄호 버튼을 제거했습니다.
- 번호 메뉴, 각진 컨트롤, 점선 구분선. 좁은 폭의 버튼 줄은 줄바꿈됩니다.
- 글꼴 확대에 맞춰 키 선택 폭과 체크 표시 대비를 조정했습니다.

## 검증

- Release build와 publish: 경고 0, 오류 0.
- Avalonia Headless: 13/13 PASS (기존 GUI 흐름 12개 + 내장 글꼴 로드 검증).
- 1360×900 개요/프로필/시나리오/캠페인과 1080×720 개요 렌더링을 확인했습니다.
- [검사 결과](../artifacts/ui-pixel-white-02/ui-checks.txt), [개요](../artifacts/ui-pixel-white-02/01-home.png), [작은 창](../artifacts/ui-pixel-white-02/01-home-compact.png), [글꼴 로드](../artifacts/ui-pixel-white-02/font.txt).
- 실제 새 Windows 창 시작과 OS 입력 조작은 이번 수정본에서 NOT_RUN입니다. 기존 CRT 버전이 실행 중이어서 종료하지 않았습니다.
- 기존 창의 편집 내용을 저장하고 닫은 뒤 `Start-Prototype.ps1` 또는 `artifacts/seungminqa-pixel/SeungminQA.exe`를 실행합니다. 기존 데이터 폴더를 그대로 사용합니다.
- 수정은 Studio 표시 계층과 UI 검사/안내 문서입니다. 실제 게임 입력과 로컬 모델 실행 성능 검증을 의미하지 않습니다.

## 서체와 라이선스

서체: GalmuriMono9 Regular v2.403, Copyright (c) 2019–2025 Lee Minseo.
사용자가 제시한 이미지와 같은 CK worktree의 `Assets/TextMesh Pro/Fonts/GalmuriMono9.ttf`를 변경 없이 복사했습니다. 원본 CK 자산은 편집하지 않았습니다.

공식 프로젝트: https://github.com/quiple/galmuri
공식 라이선스 원문: https://raw.githubusercontent.com/quiple/galmuri/main/ofl.md
SIL OFL 1.1 원문은 `src/SeungminQA.Pilot.Studio/Assets/Fonts/OFL.md`와 배포본 `Assets/Fonts/OFL.md`에 포함합니다.

Font SHA-256: `a5bf7db09074ec9ad8074eaa53b6d16420d4bd2705687ab4bba7985a8d911e94`

구현 참조: [Avalonia 11.3.7 CheckBox 테마](https://github.com/AvaloniaUI/Avalonia/blob/11.3.7/src/Avalonia.Themes.Fluent/Controls/CheckBox.xaml), [문자 렌더링 모드](https://github.com/AvaloniaUI/Avalonia/blob/11.3.7/src/Avalonia.Base/Media/TextRenderingMode.cs).
