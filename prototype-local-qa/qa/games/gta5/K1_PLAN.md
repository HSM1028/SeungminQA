# K1 이후 카드 반영 계획 (세 게임 공통 + GTA V)

K1(템플릿·HSV 규칙, 규칙 → kNN 체인)은 main 0f544a2에 병합됐다(12-03). 템플릿 그림과 라벨 프레임이 생기면(GTA는 12-03 저녁 수집 뒤) 아래대로 한다. 사이버펑크·언로드의 상태별 표는 각 폴더의 `K1_PLAN.md`.

## 1. 분류 구조 (K1 런타임, `perception/classifier.py` build_classifier)
- 체인: 카드 규칙(맞으면 신뢰 0.9) → kNN. gameplay의 `{"default": true}`는 0.5라 `min_confidence` 0.6에 못 미치고 kNN에 넘어간다.
- 그래서 **규칙은 "확실히 이 화면"인 단서만** 쓴다(작은 UI의 템플릿, 색 비율). 화면 전체가 바뀌는 메뉴·지도는 kNN이 맡는다.
- kNN 신뢰도가 0.5 이하이면 체인은 규칙의 기본 상태(gameplay, 0.5)를 돌려준다. kNN이 확신하지 못한 금지 화면은 gameplay가 된다. 그래서 금지 화면에는 규칙(템플릿)을 함께 둔다. `eval`이 같은 체인이라 이 경우를 센다.
- 규칙 하나는 dict라 `template`·`hsv_frac`을 각각 한 번만 쓸 수 있고 조건끼리는 AND다. 색 범위 둘(예: 빨강 0..10과 170..179)은 규칙 둘로 나눈다(OR).
- 규칙은 카드 상태 순서대로 첫 일치가 이긴다. **금지 상태를 states 맨 앞**으로 옮겨 다른 규칙보다 먼저 보게 한다.
- 조건은 적은 순서대로 따지니 값싼 조건(dark_lt 등)을 template 앞에 둔다.
- **템플릿 규칙에는 반드시 작은 `rect`를 준다.** 전체 화면 템플릿 하나가 약 15 ms(720p)라 틱 예산(100 ms)을 먹는다(L1, 12-03). `l3_labels.py crop`이 자른 영역보다 조금 넓은 rect를 붙여 준다. 카드 시험(`test_game_cards`)이 rect 없는 템플릿을 막는다.
- K2의 막힘·진행 문턱(`runtime/monitors.py`의 `stuck_after_ms` 3000, `motion_low` 0.01)은 아레나 값이고 **아직 카드 키가 아니다**(생성자 기본값, 0f544a2 기준). 상용 게임에서 보정하려면 L1에 카드 키를 요청한다. 수집 프레임의 self_motion 분포(걷는 구간과 선 구간)를 재 근거로 붙인다.

## 2. 자료 구조
| 무엇 | 위치 | 커밋 |
|---|---|---|
| 라벨 프레임(학습·보류) | `prototype-local-qa/artifacts/labels/<game>/{train,holdout}/<상태>/*.jpg` | 안 함(artifacts는 무시됨) |
| 사람 메모(구간 → 상태) | `qa/games/<game>/labels/<세션>.tsv` | 함(라벨을 다시 만드는 근거) |
| kNN 자료 | `qa/games/<game>/knn.npz` → 카드 `perception.knn: {"path": "knn.npz", "k": 3, "min_confidence": 0.6}` | 함(장당 약 2 KB) |
| 템플릿 | `qa/games/<game>/templates/<이름>.png` → detect `template.path` | 함 |
| 평가 결과 | `artifacts/labels/<game>/eval-<시각>.json` | 안 함. 숫자는 H에게 보낸다 |

## 3. 순서 (도구: `agent/spikes/l3_labels.py`)
- `import`·`build`·`eval`은 이미지 일괄 처리다. **AP 측정 창 밖에서, 16–31에 묶은 PowerShell 창(`(Get-Process -Id $PID).ProcessorAffinity = 4294901760`)에서 한 번에 하나만** 돌린다(PC 자원 공유 규칙, 12-11까지).
1. H가 준 수집 세션과 화면 메모로 `import --wall`(메모는 PC 시계 HH:MM:SS. 2 Hz, 구간 앞쪽 학습·뒤 30 % 보류, 그 사이 3초와 양 끝 1초는 버림). 두 번째 수집 세션이 생기면 그 세션은 `--split holdout`으로 통째로 보류에 넣는다.
2. 템플릿 단서는 `crop`으로 자르고, 출력된 규칙 조각을 해당 상태의 `detect`에 넣는다(`ref_width` 1280). **학습 프레임에서만 자른다**(보류 프레임에서 자르면 그 프레임에 자기 자신과 맞아 정확도가 부풀려진다. 도구가 거부한다).
3. `build`로 `knn.npz`를 만들고 카드에 `perception.knn`을 넣는다.
4. `eval`: **보류 정확도 ≥ 0.95, 금지 상태 → gameplay 부류 0건**이면 통과. 틀린 프레임 목록으로 규칙·메모를 고쳐 되풀이한다.
5. 통과하면 `detect_plan`에서 옮긴 항목을 지우고 카드 `notes`에 평가 수치와 세션을 적는다. 커밋하고 H에게 병합 요청.
- 주의: 보류는 같은 세션의 뒤쪽 프레임이라 낙관적이다. 두 번째 수집 세션이 생기면 그 세션 전체를 보류로 다시 잰다.

## 4. GTA V 상태별
| 상태 | 부류 | 규칙(detect) | kNN | 근거·주의 |
|---|---|---|---|---|
| online_tab | forbidden | 템플릿: 위 탭 줄에서 선택된 ONLINE 탭 | 예 | 금지라 규칙과 kNN 둘 다. 맨 앞 |
| online_loading | forbidden | 템플릿: 'GTA Online' 로고·문구(프레임이 있으면) | 프레임이 있으면 | BattlEye를 끄면 못 들어가 프레임이 없을 수 있다. 없으면 템플릿도 못 만드니 감지 없이 남고, 평가에서 빠졌다고 카드 notes에 적는다 |
| launcher_landing | forbidden | 템플릿: 시작 화면의 Story/Online 선택 | 프레임이 있으면 | 수집이 자유 이동에서 시작하면 없다. 게임 시작 때 한 번 찍어 둔다 |
| wasted | dead | 템플릿: 가운데 'WASTED' 글자(작은 rect). 보조로 hsv_frac 규칙 둘(가운데 띠의 붉은 픽셀 비율, 색상 0..10 / 170..179) | 예 | 채도가 낮은 배경 조건은 같은 규칙에 hsv_frac을 하나 더 걸 수 없어 넣지 않는다. 붉은 띠가 자유 이동 화면(빨간 차·간판)에도 맞는지 eval로 본다 |
| busted | dead | 템플릿 또는 kNN만 | 예 | 드물다. 프레임이 없으면 kNN만 |
| phone | menu | 템플릿: 오른쪽 아래 휴대폰 테두리 | 예 | 휴대폰은 작아서 kNN만으로는 gameplay와 헷갈린다 |
| pause_map, pause_menu, alert | menu | 넣지 않는다 | 예 | 위 탭 줄은 두 상태에 다 있다. 탭 줄 규칙이 0.9로 이기면 kNN이 지도와 메뉴를 가르지 못하므로 셋 다 kNN이 맡는다. 셋 다 menu 부류라 서로 헷갈려도 복귀 행동(Esc)은 같다 |
| loading | loading | 지금 `dark_gt 0.96` 유지 + 오른쪽 아래 회전 표시 템플릿 | 예 | 밤 장면을 loading으로 보는지 평가에서 본다 |
| cutscene | cutscene | 지금 `letterbox` 유지 | 프레임이 있으면 | |
| gameplay | gameplay | default | 예 | 낮·밤·비, 사람 많은 곳·적은 곳을 고루 |

- 미니맵·HUD 영역(`screen.hud_rois`)과 `perception.motion_roi.exclude`를 수집 프레임으로 맞춘다(지금은 추정).
- 실측으로 바꿀 값: 창 제목, `controls.look.units_per_degree`(S0 input_look의 앞뒤 프레임으로 어림), `ocr_lang`(게임 언어).
