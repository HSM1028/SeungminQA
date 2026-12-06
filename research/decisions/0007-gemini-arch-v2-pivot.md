# 0007 gemini/arch-v2 아키텍처 전환: 범용 코어·시각 위상 탐색·고주파 서보·다중 게임 QA

- **날짜:** 2026-12-06
- **브랜치:** `gemini/arch-v2` (기준 `main` `1585c65`, Claude 진행 중인 `main`과 독립된 worktree)
- **상태:** 구현 및 오프라인 단위·통합 시험 완료 (실게임 S0/판정 실행은 AP 측정 창 종료 및 `heavy.lock` 해제 뒤 수행)

## 맥락

2026-12-06 감사에서 확인한 세 가지 방법론적 이탈을 바로잡기 위해 별도 브랜치로 전환을 구현했다.

1. **코어-게임 경계 붕괴:** `10_아키텍처.md`의 "새 게임당 코어 변경 0줄" 원칙과 달리 `runtime/` 비공백 줄의 70.8%(`mission*`/`route*`/`threat*`)와 `world/gamecard.py`(2,190줄)가 사이버펑크 2077 전용 UI 휴리스틱으로 비대화됐다.
2. **공간·전투 문제의 휴리스틱 땜질:** 3D 위층/로비 맴돌이를 `upper_escape`·`QA_FLOOR_EXPLORE`로, 전투를 10 Hz 17개 `ReactiveFallback` 가지로 덧대면서 C1 FAIL 0/3, 전투 승리 0회에 정체됐다.
3. **다중 게임·QA 지표(C3·C4·C5) 공백:** 언로드 실게임 0회, L4D2 카드 부재, 세이브포인트 스위트와 C3 검토 비용 자동 집계가 빠져 있었다.

## 구현한 4개 축

| 축 | 추가·수정 모듈 | 핵심 설계 |
|---|---|---|
| 1. 플러그인 경계·C5 감사 | `agent/plugins.py`, `agent/eval/c5_audit.py` | `GamePlugin` + `PluginRegistry`로 게임 확장을 코어에서 분리. `c5_audit` CLI로 코어 vs 레거시 미션 비대화 vs v2 범용 SLOC 및 게임별 문자열 누출(`--fail-on-leak`)을 정량 감사. |
| 2. 시각 위상 프론티어 탐색 | `agent/world/topo_nav.py`, `agent/runtime/topo_leaves.py` | 16×9 역깊이 격자(`depth.py` 규약 일치)의 수직 어포던스(계단·경사 vs 막다른 벽) + 시각 장소 벡터(DINOv2 또는 CPU 폴백) 기반 위상 그래프, 신기함 저하 맴돌이 감지, BFS 프론티어 탐색. |
| 3. 30~60 Hz 고주파 위협 서보 | `agent/control/servo.py`, `agent/runtime/servo_leaves.py` | BT 밖 비동기 PD 추적 서보(단일 입력 소유권, `fight`/`evade` 이중 정책, 동시 조준+스트레이프+발사, 피치 비초기화). 안전 불변식 3종(`policy == 'fight'`, `hostile_gate`, `ally_in_line` 억제) 강제. |
| 4. 다중 세이브 스위트·다중 게임 | `agent/runtime/suite.py`, `agent/probe/library.py`, `qa/games/l4d2/gamecard.json`, `qa/games/unload/gamecard.json` | 세이브포인트 격리 실행 및 C1~C4·C3(검토 시간/정밀도) 집계기. 탐침 6종 확장(`drop_pickup_spam`, `door_wedge`). 코어 변경 없이 L4D2(`fight`+`ally_exclusion`+`topo`)·UNLOAD(`evade`+6종 탐침+`topo`) 카드 구성. |

## 최소 코어 배선

기존 코어 변경은 `contracts.py`(사건 5종 등록), `world/gamecard.py`(`control.servo`·`navigation.topo`·`plugins` 검증 및 조회), `runtime/trees.py`(`threat_servo`·`topo_loop_escape`·`explore_frontier`), `runtime/agent.py`(플러그인·`TopoMonitor`·서보 잎 등록) 4개 파일의 범용 훅으로 한정했다. 신규 v2 범용 모듈의 게임 특화 누출은 `c5_audit --fail-on-leak` 기준 **0건**이다.

## 남은 검증 (실게임 창)

- `l4d2/gamecard.json`과 `unload/gamecard.json`은 `verified: false` 상태이며, 실게임 창(19:30 이후, `heavy.lock` 해제 시)에서 S0 확인 및 프레임 수집·탐침·서보 실측이 필요하다.
- 전체 기존 단위 시험 회귀 확인은 AP 측정 창 종료 후 수행한다.
