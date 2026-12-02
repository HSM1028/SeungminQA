"""기록된 프레임에 정답을 붙여 놓고 군별로 분류 정확도를 잰다. 게임을 띄우지 않는다."""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np
from PIL import Image

from agent.contracts import UNKNOWN_STATE, Observation, null_emit
from agent.perception import signals as sg
from agent.perception.classifier import build_classifier
from agent.slm.client import SlmError
from agent.slm.requests import OTHER, classify_screen
from agent.world.gamecard import GameCard
from agent.world.model import BeliefUpdater

RULE_MIN_CONFIDENCE = 0.5
"""규칙 분류기의 신뢰도가 이 값 미만이면 SLM에 묻는다(E, C2)."""

BELIEF_CONFIRM_FRAMES = 3
BELIEF_MIN_CONFIDENCE = 0.5


# ---------------------------------------------------------------- 정답 파일

def load_labels(path: Any) -> dict:
    """정답 파일을 읽는다. 읽기·해석 실패는 ValueError."""
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (OSError, ValueError) as e:
        raise ValueError(f'정답 파일을 읽을 수 없음: {e}') from e


def validate_labels(data: Any) -> list[str]:
    """정답 파일의 문제 목록. 어떤 입력에도 예외를 던지지 않는다."""
    if not isinstance(data, dict):
        return ['정답 파일이 객체(dict)가 아님']
    out: list[str] = []
    if not isinstance(data.get('game'), str) or not data['game']:
        out.append('game: 비어 있지 않은 문자열이어야 함')
    if 'sequence' in data and not isinstance(data['sequence'], bool):
        out.append('sequence: 불리언이어야 함')
    frames = data.get('frames')
    if not isinstance(frames, list) or not frames:
        out.append('frames: 비어 있지 않은 목록이어야 함')
        return out
    for i, f in enumerate(frames):
        if not isinstance(f, dict):
            out.append(f'frames[{i}]: 객체가 아님')
            continue
        for k in ('path', 'state'):
            if not isinstance(f.get(k), str) or not f[k]:
                out.append(f'frames[{i}].{k}: 비어 있지 않은 문자열이어야 함')
    return out


# ---------------------------------------------------------------- 분류기

def make_classifier(group: dict, card: GameCard, slm_client: Any = None) -> Callable[[np.ndarray], tuple[str, float]]:
    """군에 맞는 프레임 분류 함수 fn(image) -> (state, confidence)를 만든다.

    slm_only(C3)는 매 프레임 SLM, bt+slm 없음(C1)은 규칙만, bt+slm(E, C2)은 규칙이
    모르거나 신뢰도가 0.5 미만일 때만 SLM에 묻는다. 함수는 직전 프레임을 기억한다(motion 신호).
    """
    driver = group.get('driver')
    if driver not in ('bt', 'slm_only'):
        raise ValueError(f'알 수 없는 driver: {driver!r}')
    use_slm = driver == 'slm_only' or bool(group.get('slm'))
    if use_slm and slm_client is None:
        raise ValueError('이 군은 SLM이 필요한데 slm_client가 없음')

    ask = None
    if use_slm:
        system, text, schema, validate = classify_screen(list(card.states()))

        def ask(image: np.ndarray) -> tuple[str, float]:
            try:
                data = slm_client.ask(system, text, schema, image=image)
            except SlmError:
                return UNKNOWN_STATE, 0.0
            if validate(data) is not None or data['state'] == OTHER:
                return UNKNOWN_STATE, 0.0
            return data['state'], float(data['confidence'])

    if driver == 'slm_only':
        return ask

    rules = build_classifier(card)          # 카드 폴더 기준 템플릿 경로, 카드가 지정한 kNN 체인까지 실행과 같게
    prev: list[Optional[np.ndarray]] = [None]

    def classify(image: np.ndarray) -> tuple[str, float]:
        thumb = sg.thumbnail(image)
        signals = {'motion': sg.motion(prev[0], thumb), 'dark': sg.darkness(thumb),
                   'letterbox': sg.letterbox(image)}
        prev[0] = thumb
        state, conf = rules.predict(image, signals)
        if ask is not None and (state == UNKNOWN_STATE or conf < RULE_MIN_CONFIDENCE):
            return ask(image)
        return state, conf

    return classify


# ---------------------------------------------------------------- 평가

def _load_image(path: Path) -> Optional[np.ndarray]:
    try:
        with Image.open(path) as im:
            return np.asarray(im.convert('RGB'))
    except Exception:  # noqa: BLE001  깨진 파일·없는 파일은 건너뛴다
        return None


def _percentile(values: list[float], q: float) -> Optional[float]:
    return float(np.percentile(values, q)) if values else None


def evaluate(labels_path: Any, group_name: str, groups: dict, card: GameCard, slm_client: Any = None,
             clock: Callable[[], int] = time.perf_counter_ns) -> dict:
    """정답이 붙은 프레임을 군의 방식으로 분류해 정확도와 시간을 낸다.

    sequence가 true이고 군의 world_model이 true면 BeliefUpdater(3프레임 확인, 최소 신뢰도 0.5)를
    거친 믿음 상태를 예측으로 쓴다. 프레임당 시간은 분류에 든 시간(믿음 갱신 제외)이다.
    정답 파일이 틀렸거나 군이 없으면 ValueError.
    """
    group = groups.get(group_name)
    if not isinstance(group, dict):
        raise ValueError(f'군 {group_name!r}이 정의돼 있지 않음')
    labels = load_labels(labels_path)
    problems = validate_labels(labels)
    if problems:
        raise ValueError('정답 파일 오류: ' + '; '.join(problems))
    classify = make_classifier(group, card, slm_client)
    base = Path(labels_path).parent
    belief = None
    if labels.get('sequence', False) and group.get('world_model'):
        belief = BeliefUpdater(card, time.perf_counter_ns, null_emit,
                               confirm_frames=BELIEF_CONFIRM_FRAMES, min_confidence=BELIEF_MIN_CONFIDENCE)

    confusion: dict[str, dict[str, int]] = {}
    per_state: dict[str, dict[str, int]] = {}
    times_ms: list[float] = []
    correct = unknown = skipped = 0
    for i, f in enumerate(labels['frames']):
        image = _load_image(base / f['path'])
        if image is None:
            skipped += 1
            continue
        t0 = clock()
        state, conf = classify(image)
        times_ms.append((clock() - t0) / 1e6)
        if belief is not None:
            state = belief.update(Observation(i, i, state, conf)).state
        truth = f['state']
        confusion.setdefault(truth, {}).setdefault(state, 0)
        confusion[truth][state] += 1
        stat = per_state.setdefault(truth, {'n': 0, 'correct': 0})
        stat['n'] += 1
        if state == truth:
            stat['correct'] += 1
            correct += 1
        if state == UNKNOWN_STATE:
            unknown += 1

    n = sum(s['n'] for s in per_state.values())
    return {
        'group': group_name,
        'n': n,
        'skipped': skipped,
        'state_accuracy': correct / n if n else None,
        'unknown_rate': unknown / n if n else None,
        'per_frame_ms_p50': _percentile(times_ms, 50),
        'per_frame_ms_p95': _percentile(times_ms, 95),
        'confusion': confusion,
        'per_state': per_state,
        'world_model_applied': belief is not None,
    }
