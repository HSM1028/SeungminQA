"""화면 상태 분류기. 느린 모델 없이 썸네일 kNN과 게임 카드 규칙으로 판정한다."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional, Protocol, Sequence

import numpy as np
from PIL import Image

from agent.contracts import UNKNOWN_STATE
from agent.perception.signals import mean_luma, roi, thumbnail

_IMAGE_SUFFIXES = ('.png', '.jpg', '.jpeg')


class Classifier(Protocol):
    def predict(self, image: np.ndarray, signals: Mapping[str, Any]) -> tuple[str, float]:
        """(상태 이름, 신뢰도 0..1)."""


# ---------------------------------------------------------------- 썸네일 kNN

class ThumbnailKnn:
    """썸네일을 평균 0·단위 길이로 정규화한 코사인 유사도 kNN.

    신뢰도 = (이긴 라벨의 표 비율) x (이긴 라벨에 표를 던진 이웃들의 평균 유사도), 0..1로 자른다.
    평균을 빼므로 단색 화면은 영벡터가 되어 유사도가 0이다(밝기만 다른 화면은 못 가른다).
    """

    def __init__(self, k: int = 3, size: tuple[int, int] = (32, 18)) -> None:
        self.k = int(k)
        self.size = (int(size[0]), int(size[1]))
        self._vecs: list[np.ndarray] = []
        self._labels: list[str] = []
        self._mat: Optional[np.ndarray] = None

    def _feature(self, image: np.ndarray) -> np.ndarray:
        v = thumbnail(image, self.size).ravel().astype(np.float64)
        v = v - v.mean()
        n = float(np.linalg.norm(v))
        # 8비트 영상의 실제 변화는 norm이 1e-3 이상이다. 그보다 작으면 단색으로 보고 영벡터로 둔다
        return (v / n).astype(np.float32) if n > 1e-4 else np.zeros(v.shape, dtype=np.float32)

    def add(self, label: str, image: np.ndarray) -> None:
        self._vecs.append(self._feature(image))
        self._labels.append(str(label))
        self._mat = None

    def fit_dir(self, path: str | Path) -> int:
        """path/<라벨>/*.png|jpg 를 읽어 예시로 넣는다. 넣은 장수를 돌려준다."""
        count = 0
        for sub in sorted(p for p in Path(path).iterdir() if p.is_dir()):
            for f in sorted(sub.iterdir()):
                if f.suffix.lower() in _IMAGE_SUFFIXES:
                    with Image.open(f) as im:
                        self.add(sub.name, np.asarray(im.convert('RGB')))
                    count += 1
        return count

    def labels(self) -> list[str]:
        return sorted(set(self._labels))

    def predict(self, image: np.ndarray, signals: Optional[Mapping[str, Any]] = None) -> tuple[str, float]:
        if not self._labels:
            return UNKNOWN_STATE, 0.0
        if self._mat is None:
            self._mat = np.stack(self._vecs)
        sims = self._mat @ self._feature(image)
        k = max(1, min(self.k, len(sims)))
        top = np.argsort(-sims, kind='stable')[:k]
        votes: dict[str, tuple[int, float]] = {}
        for i in top:
            n, s = votes.get(self._labels[i], (0, 0.0))
            votes[self._labels[i]] = (n + 1, s + float(sims[i]))
        label, (n, total) = max(votes.items(), key=lambda kv: (kv[1][0], kv[1][1]))
        conf = (n / k) * (total / n)
        return label, float(min(1.0, max(0.0, conf)))

    def save(self, path: str | Path) -> None:
        d = self.size[0] * self.size[1]
        vecs = np.stack(self._vecs) if self._vecs else np.zeros((0, d), dtype=np.float32)
        with open(path, 'wb') as f:
            np.savez_compressed(f, vecs=vecs, labels=np.array(self._labels, dtype=str),
                                k=np.array(self.k), size=np.array(self.size))

    @classmethod
    def load(cls, path: str | Path) -> 'ThumbnailKnn':
        with np.load(path, allow_pickle=False) as z:
            knn = cls(k=int(z['k']), size=(int(z['size'][0]), int(z['size'][1])))
            knn._vecs = [row.astype(np.float32) for row in z['vecs']]
            knn._labels = [str(s) for s in z['labels']]
        return knn


# ---------------------------------------------------------------- 규칙

_THRESHOLDS = {
    'dark_gt': ('dark', lambda s, v: s > v),
    'dark_lt': ('dark', lambda s, v: s < v),
    'motion_lt': ('motion', lambda s, v: s < v),
    'motion_gt': ('motion', lambda s, v: s > v),
}
_ROI_KEYS = ('roi_dark_gt', 'roi_bright_gt')
_DEFAULT_CONF = 0.5
_RULE_CONF = 0.9


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _check_rule(state: str, rule: Any) -> None:
    if not isinstance(rule, Mapping):
        raise ValueError(f'{state}: 규칙은 dict여야 한다')
    for key, value in rule.items():
        if key in _THRESHOLDS:
            if not _is_number(value):
                raise ValueError(f'{state}.{key}: 숫자여야 한다')
        elif key in ('default', 'letterbox'):
            if not isinstance(value, bool):
                raise ValueError(f'{state}.{key}: 불리언이어야 한다')
        elif key in _ROI_KEYS:
            rect = value.get('rect') if isinstance(value, Mapping) else None
            if (rect is None or len(rect) != 4 or not all(_is_number(x) for x in rect)
                    or not _is_number(value.get('value'))):
                raise ValueError(f'{state}.{key}: {{"rect": [x0,y0,x1,y1], "value": 숫자}} 여야 한다')
        else:
            raise ValueError(f'{state}: 모르는 조건 키 {key!r}')


class RuleClassifier:
    """게임 카드의 states를 읽어 규칙으로 상태를 고른다.

    규칙 하나는 조건 dict이고 조건이 모두 참이어야 맞는다. 상태는 규칙이 하나라도 맞으면 선택된다.
    default만 있는 규칙({"default": true})은 다른 규칙이 모두 틀렸을 때만 쓰인다.
    신호(dark, motion, letterbox)가 signals에 없으면 그 조건은 거짓이다.
    신뢰도: default가 아닌 규칙이 맞으면 0.9, default로 고르면 0.5, 아무것도 안 맞으면 (unknown, 0).
    """

    def __init__(self, states: Mapping[str, Mapping[str, Any]]) -> None:
        self._states: list[tuple[str, list[dict]]] = []
        for name, spec in states.items():
            detect = spec.get('detect') or []
            if not isinstance(detect, (list, tuple)):
                raise ValueError(f'{name}: detect는 리스트여야 한다')
            for rule in detect:
                _check_rule(name, rule)
            self._states.append((name, [dict(r) for r in detect]))

    @staticmethod
    def _is_default_only(rule: Mapping[str, Any]) -> bool:
        return set(rule) == {'default'}

    def _holds(self, key: str, value: Any, image: np.ndarray, signals: Mapping[str, Any],
               luma_cache: dict) -> bool:
        if key in _THRESHOLDS:
            name, cmp = _THRESHOLDS[key]
            s = signals.get(name)
            return s is not None and bool(cmp(float(s), float(value)))
        if key == 'letterbox':
            s = signals.get('letterbox')
            return s is not None and bool(s) == value
        if key == 'default':
            return value
        rect = tuple(float(x) for x in value['rect'])
        if rect not in luma_cache:
            luma_cache[rect] = mean_luma(roi(image, rect))
        luma = luma_cache[rect]
        if key == 'roi_dark_gt':
            return 1.0 - luma > float(value['value'])
        return luma > float(value['value'])

    def _matches(self, rule: Mapping[str, Any], image: np.ndarray, signals: Mapping[str, Any],
                 luma_cache: dict) -> bool:
        return all(self._holds(k, v, image, signals, luma_cache) for k, v in rule.items())

    def predict(self, image: np.ndarray, signals: Optional[Mapping[str, Any]] = None) -> tuple[str, float]:
        signals = signals or {}
        cache: dict = {}
        for name, rules in self._states:
            for rule in rules:
                if not self._is_default_only(rule) and self._matches(rule, image, signals, cache):
                    return name, _RULE_CONF
        for name, rules in self._states:
            if any(self._is_default_only(r) and r['default'] for r in rules):
                return name, _DEFAULT_CONF
        return UNKNOWN_STATE, 0.0


# ---------------------------------------------------------------- 체인

class ChainClassifier:
    """앞에서부터 물어 min_confidence 이상인 첫 답을 쓴다. 없으면 신뢰도가 가장 높은 답(동률은 앞쪽)."""

    def __init__(self, classifiers: Sequence[Classifier], min_confidence: float = 0.6) -> None:
        self._classifiers = list(classifiers)
        self.min_confidence = float(min_confidence)

    def predict(self, image: np.ndarray, signals: Optional[Mapping[str, Any]] = None) -> tuple[str, float]:
        best: Optional[tuple[str, float]] = None
        for c in self._classifiers:
            state, conf = c.predict(image, signals if signals is not None else {})
            if conf >= self.min_confidence:
                return state, conf
            if best is None or conf > best[1]:
                best = (state, conf)
        return best if best is not None else (UNKNOWN_STATE, 0.0)
