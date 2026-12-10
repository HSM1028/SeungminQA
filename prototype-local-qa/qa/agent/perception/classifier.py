"""화면 상태 분류기. 느린 모델 없이 썸네일 kNN과 게임 카드 규칙으로 판정한다."""
from __future__ import annotations

import math
import zipfile
from pathlib import Path
from typing import Any, Collection, Mapping, Optional, Protocol, Sequence

import cv2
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

    def describe(self) -> str:
        return f'knn({len(self._labels)} frames, labels={self.labels()})'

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
_BOOL_SIGNALS = ('letterbox', 'route_visible', 'route_arrow')    # 같은 이름의 신호가 그 불리언과 같으면 참
_DEFAULT_CONF = 0.5
_RULE_CONF = 0.9
_FULL = (0.0, 0.0, 1.0, 1.0)
_HSV_MAX = (179, 255, 255)
DEFAULT_TEMPLATE_GT = 0.8


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _finite(v: Any) -> bool:
    return _is_number(v) and math.isfinite(v)


def _is_rect(v: Any) -> bool:
    """비율 사각형 [x0, y0, x1, y1]: 0..1이고 x0 < x1, y0 < y1 (world.gamecard와 같은 기준)."""
    return (isinstance(v, (list, tuple)) and len(v) == 4 and all(_finite(c) and 0 <= c <= 1 for c in v)
            and v[0] < v[2] and v[1] < v[3])


def _check_template(state: str, t: Any) -> None:
    where = f'{state}.template'
    if not isinstance(t, Mapping):
        raise ValueError(f'{where}: {{"path": 그림 경로, ...}} 여야 한다')
    if not isinstance(t.get('path'), str) or not t['path']:
        raise ValueError(f'{where}.path: 비어 있지 않은 문자열이어야 한다')
    if 'rect' in t and not _is_rect(t['rect']):
        raise ValueError(f'{where}.rect: 비율 사각형 [x0,y0,x1,y1]이어야 한다')
    if 'gt' in t and (not _finite(t['gt']) or not 0 <= t['gt'] <= 1):
        raise ValueError(f'{where}.gt: 0..1이어야 한다')
    if 'ref_width' in t and (isinstance(t['ref_width'], bool) or not isinstance(t['ref_width'], int)
                             or t['ref_width'] < 1):
        raise ValueError(f'{where}.ref_width: 1 이상 정수여야 한다')


def _check_hsv_frac(state: str, h: Any) -> None:
    where = f'{state}.hsv_frac'
    if not isinstance(h, Mapping):
        raise ValueError(f'{where}: {{"hsv_lo", "hsv_hi", "gt"/"lt"}} 여야 한다')
    if 'rect' in h and not _is_rect(h['rect']):
        raise ValueError(f'{where}.rect: 비율 사각형 [x0,y0,x1,y1]이어야 한다')
    for k in ('hsv_lo', 'hsv_hi'):
        v = h.get(k)
        if (not isinstance(v, (list, tuple)) or len(v) != 3
                or not all(_finite(c) and 0 <= c <= m for c, m in zip(v, _HSV_MAX))):
            raise ValueError(f'{where}.{k}: [H 0..179, S 0..255, V 0..255] 숫자 세 개여야 한다')
    if any(lo > hi for lo, hi in zip(h['hsv_lo'], h['hsv_hi'])):
        raise ValueError(f'{where}: hsv_lo가 hsv_hi보다 큰 채널이 있다(빨강은 규칙 둘로 나눈다)')
    if 'gt' not in h and 'lt' not in h:
        raise ValueError(f'{where}: gt나 lt 중 하나는 있어야 한다')
    for k in ('gt', 'lt'):
        if k in h and (not _finite(h[k]) or not 0 <= h[k] <= 1):
            raise ValueError(f'{where}.{k}: 0..1이어야 한다')
    if 'gt' in h and 'lt' in h and h['gt'] >= h['lt']:
        raise ValueError(f'{where}: gt가 lt보다 작아야 한다(아니면 늘 거짓)')


def _check_rule(state: str, rule: Any) -> None:
    if not isinstance(rule, Mapping):
        raise ValueError(f'{state}: 규칙은 dict여야 한다')
    for key, value in rule.items():
        if key in _THRESHOLDS:
            if not _is_number(value):
                raise ValueError(f'{state}.{key}: 숫자여야 한다')
        elif key == 'default' or key in _BOOL_SIGNALS:
            if not isinstance(value, bool):
                raise ValueError(f'{state}.{key}: 불리언이어야 한다')
        elif key == 'template':
            _check_template(state, value)
        elif key == 'hsv_frac':
            _check_hsv_frac(state, value)
        elif key in _ROI_KEYS:
            rect = value.get('rect') if isinstance(value, Mapping) else None
            if (rect is None or len(rect) != 4 or not all(_is_number(x) for x in rect)
                    or not _is_number(value.get('value'))):
                raise ValueError(f'{state}.{key}: {{"rect": [x0,y0,x1,y1], "value": 숫자}} 여야 한다')
        else:
            raise ValueError(f'{state}: 모르는 조건 키 {key!r}')


def _area(image: np.ndarray, rect: tuple, kind: str, cache: dict) -> np.ndarray:
    """rect 영역을 kind('gray'|'hsv')로 바꾼 것. predict 한 번 안에서 rect·kind마다 한 번만 바꾼다."""
    key = (kind, rect)
    if key not in cache:
        crop = np.ascontiguousarray(roi(image, rect), dtype=np.uint8)
        if kind == 'gray':
            cache[key] = crop if crop.ndim == 2 else cv2.cvtColor(crop[..., :3], cv2.COLOR_RGB2GRAY)
        else:
            cache[key] = cv2.cvtColor(crop[..., :3], cv2.COLOR_RGB2HSV)
    return cache[key]


DIALOG_STACK_MIN_Y0 = 0.45    # 하단 기준 다중 선택지 대화창(5줄 이상)이 rect 위쪽으로 밀려 올라갈 때만 확장
DIALOG_STACK_PAD_Y = 0.14
DIALOG_STACK_MIN_GT = 0.72


class _Template:
    """template 조건. 그림은 만들 때 한 번 읽어 회색조로 둔다(읽지 못하면 ValueError)."""

    def __init__(self, state: str, spec: Mapping[str, Any], base_dir: Optional[Path],
                 *, dialog_stack: bool = False) -> None:
        path = Path(spec['path'])
        if not path.is_absolute() and base_dir is not None:
            path = Path(base_dir) / path
        try:
            with Image.open(path) as im:
                rgb = np.asarray(im.convert('RGB'))
        except (OSError, ValueError) as e:
            raise ValueError(f'{state}.template: 템플릿 그림을 읽을 수 없다 ({path}): {e}') from e
        self._gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if int(self._gray.min()) == int(self._gray.max()):
            raise ValueError(f'{state}.template: 단색 그림은 템플릿이 될 수 없다 ({path})')
        self.rect = tuple(float(v) for v in spec.get('rect', _FULL))
        self.gt = float(spec.get('gt', DEFAULT_TEMPLATE_GT))
        self.ref_width: Optional[int] = spec.get('ref_width')
        self._dialog_stack = bool(dialog_stack) and self.rect[1] >= DIALOG_STACK_MIN_Y0
        self._scaled: dict[int, np.ndarray] = {}

    def _for_width(self, frame_w: int) -> np.ndarray:
        """ref_width가 있으면 프레임 너비 비율만큼 크기를 바꾼 템플릿(너비별로 한 번만 만든다)."""
        if self.ref_width is None or frame_w == self.ref_width:
            return self._gray
        if frame_w not in self._scaled:
            s = frame_w / self.ref_width
            h, w = self._gray.shape
            size = (max(1, round(w * s)), max(1, round(h * s)))
            self._scaled[frame_w] = cv2.resize(self._gray, size,
                                               interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        return self._scaled[frame_w]

    def holds(self, image: np.ndarray, cache: dict, *, signals: Optional[Mapping[str, Any]] = None) -> bool:
        area = _area(image, self.rect, 'gray', cache)
        tmpl = self._for_width(image.shape[1])
        if tmpl.shape[0] <= area.shape[0] and tmpl.shape[1] <= area.shape[1]:
            if float(cv2.matchTemplate(area, tmpl, cv2.TM_CCOEFF_NORMED).max()) > self.gt:
                return True
        if self._dialog_stack and not (signals and signals.get('combat') is True):
            x0, y0, x1, y1 = self.rect
            overlap = max(0.05, tmpl.shape[0] / max(1, image.shape[0]) + 0.01)
            upper = _area(image, (x0, max(0.0, y0 - DIALOG_STACK_PAD_Y), x1, min(y1, y0 + overlap)), 'gray', cache)
            if tmpl.shape[0] <= upper.shape[0] and tmpl.shape[1] <= upper.shape[1]:
                return float(cv2.matchTemplate(upper, tmpl, cv2.TM_CCOEFF_NORMED).max()) > max(self.gt, DIALOG_STACK_MIN_GT)
        return False


class _HsvFrac:
    """hsv_frac 조건. 정수 픽셀값이 [lo, hi] 안(양 끝 포함)이면 센다."""

    def __init__(self, spec: Mapping[str, Any]) -> None:
        self.rect = tuple(float(v) for v in spec.get('rect', _FULL))
        self.lo = tuple(math.ceil(c) for c in spec['hsv_lo'])
        self.hi = tuple(math.floor(c) for c in spec['hsv_hi'])
        self.gt: Optional[float] = float(spec['gt']) if 'gt' in spec else None
        self.lt: Optional[float] = float(spec['lt']) if 'lt' in spec else None

    def holds(self, image: np.ndarray, cache: dict) -> bool:
        hsv = _area(image, self.rect, 'hsv', cache)
        frac = cv2.countNonZero(cv2.inRange(hsv, self.lo, self.hi)) / (hsv.shape[0] * hsv.shape[1])
        return (self.gt is None or frac > self.gt) and (self.lt is None or frac < self.lt)


class RuleClassifier:
    """게임 카드의 states를 읽어 규칙으로 상태를 고른다.

    규칙 하나는 조건 dict이고 조건이 모두 참이어야 맞는다. 상태는 규칙이 하나라도 맞으면 선택된다.
    default만 있는 규칙({"default": true})은 다른 규칙이 모두 틀렸을 때만 쓰인다.
    신호(dark, motion, letterbox, route_visible, route_arrow)가 signals에 없으면 그 조건은 거짓이다. route_visible·
    route_arrow는 카드에 perception.minimap_route가 있을 때 지각이 낸다(미니맵에 경로가 보이면, 플레이어 화살표가 보이면 참).
    신뢰도: default가 아닌 규칙이 맞으면 0.9, default로 고르면 0.5, 아무것도 안 맞으면 (unknown, 0).

    화면을 직접 보는 조건(RGB 입력 기준, 영역은 비율 사각형 rect, 없으면 화면 전체):
      template  {"path", "rect"?, "gt"?=0.8, "ref_width"?}: 템플릿을 회색조로 바꿔 cv2.TM_CCOEFF_NORMED로 찾고
                영역 안 최댓값 > gt면 참. 템플릿이 영역보다 크면 거짓. ref_width가 있으면 템플릿 크기를
                (프레임 너비 / ref_width)배로 바꾼다. 정확한 전체 탐색이다(축소하지 않는다).
                path는 절대 경로면 그대로, 상대 경로면 base_dir 기준이다. 그림은 만들 때 한 번 읽고,
                읽지 못하거나 단색이면 ValueError다.
      hsv_frac  {"rect"?, "hsv_lo", "hsv_hi", "gt"?, "lt"?}: 영역에서 OpenCV HSV가 [hsv_lo, hsv_hi] 안(양 끝 포함)인
                픽셀 비율이 gt보다 크고 lt보다 작으면 참.
    조건은 규칙에 적은 순서대로 따지고 거짓이 나오면 멈춘다. 값싼 신호 조건을 앞에 적으면 템플릿 비용을 아낀다.
    predict 한 번 안에서는 같은 rect의 회색조·HSV 변환을 한 번만 한다.
    """

    def __init__(self, states: Mapping[str, Mapping[str, Any]], base_dir: Any = None) -> None:
        base = Path(base_dir) if base_dir is not None else None
        self._states: list[tuple[str, list[dict]]] = []
        for name, spec in states.items():
            detect = spec.get('detect') or []
            if not isinstance(detect, (list, tuple)):
                raise ValueError(f'{name}: detect는 리스트여야 한다')
            for rule in detect:
                _check_rule(name, rule)
            rules = [dict(r) for r in detect]
            is_dialog = spec.get('class') == 'dialog'
            for r in rules:
                if 'template' in r:
                    r['template'] = _Template(name, r['template'], base, dialog_stack=is_dialog)
                if 'hsv_frac' in r:
                    r['hsv_frac'] = _HsvFrac(r['hsv_frac'])
            self._states.append((name, rules))

    def describe(self) -> str:
        return 'rules'

    @staticmethod
    def _is_default_only(rule: Mapping[str, Any]) -> bool:
        return set(rule) == {'default'}

    def _holds(self, key: str, value: Any, image: np.ndarray, signals: Mapping[str, Any],
               luma_cache: dict) -> bool:
        if key in _THRESHOLDS:
            name, cmp = _THRESHOLDS[key]
            s = signals.get(name)
            return s is not None and bool(cmp(float(s), float(value)))
        if key in _BOOL_SIGNALS:
            s = signals.get(key)
            return s is not None and bool(s) == value
        if key == 'default':
            return value
        if key == 'template':
            return value.holds(image, luma_cache, signals=signals)
        if key == 'hsv_frac':
            return value.holds(image, luma_cache)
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
    """앞에서부터 물어 min_confidence 이상인 첫 답을 쓴다. 없으면 신뢰도가 가장 높은 답(동률은 앞쪽).

    rules_only: 첫 번째(규칙) 분류기만 답할 수 있는 상태들. 첫 번째가 아닌 분류기(kNN)가 이 상태를 답하면
    신뢰도와 상관없이 그 답은 없는 것으로 친다(채택에도, 가장 높은 답 후보에도 넣지 않는다). 첫 번째 분류기의 답은 그대로다.
    """

    def __init__(self, classifiers: Sequence[Classifier], min_confidence: float = 0.6,
                 *, rules_only: Collection[str] = ()) -> None:
        self._classifiers = list(classifiers)
        self.min_confidence = float(min_confidence)
        self._rules_only = frozenset(rules_only)

    def describe(self) -> str:
        return '+'.join(c.describe() if hasattr(c, 'describe') else type(c).__name__ for c in self._classifiers)

    def predict(self, image: np.ndarray, signals: Optional[Mapping[str, Any]] = None) -> tuple[str, float]:
        best: Optional[tuple[str, float]] = None
        for i, c in enumerate(self._classifiers):
            state, conf = c.predict(image, signals if signals is not None else {})
            if i > 0 and state in self._rules_only:
                continue
            if conf >= self.min_confidence:
                return state, conf
            if best is None or conf > best[1]:
                best = (state, conf)
        return best if best is not None else (UNKNOWN_STATE, 0.0)


# ---------------------------------------------------------------- 카드로 만들기

def _load_knn(card: Any, spec: Mapping[str, Any]) -> ThumbnailKnn:
    path: Path = spec['path']
    explicit_k = 'k' in ((card.data.get('perception') or {}).get('knn') or {})
    try:
        if path.is_dir():
            knn = ThumbnailKnn(k=spec['k'])
            knn.fit_dir(path)
        elif path.is_file():
            knn = ThumbnailKnn.load(path)
            if explicit_k:
                knn.k = int(spec['k'])
        else:
            raise ValueError('경로가 없다')
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:   # 빈 파일, 잘린 npz
        raise ValueError(f'perception.knn.path를 읽을 수 없다 ({path}): {e}') from e
    if not knn.labels():
        raise ValueError(f'perception.knn: 라벨 프레임이 하나도 없다 ({path})')
    bad = [lab for lab in knn.labels() if lab not in card.data['states']]
    if bad:
        raise ValueError(f'perception.knn: 카드에 없는 상태 라벨 {bad} ({path}). 카드의 상태: {list(card.data["states"])}')
    return knn


def build_classifier(card: Any) -> Classifier:
    """게임 카드(world.gamecard.GameCard)로 분류기를 만든다.

    perception.knn이 없으면 RuleClassifier(states, base_dir=card.base_dir) 하나다.
    있으면 ChainClassifier([규칙, kNN], min_confidence=카드 값)이다: 규칙이 min_confidence 이상으로 답하면(default만
    맞은 0.5는 못 미친다) 규칙의 답을, 아니면 kNN의 답을 쓴다. 카드의 perception.knn.rules_only에 적은 상태는 규칙으로만
    판정한다: kNN이 그 상태를 답하면 그 답을 버리고(신뢰도가 높아도) 규칙의 답이 남는다.
    kNN 자료: 폴더면 <path>/<상태 이름>/*.png|jpg를 읽고 카드의 k를 쓴다. .npz면 ThumbnailKnn.save가 쓴
    k를 쓰되, 카드에 k를 적었으면 그 값으로 바꾼다. 라벨이 카드의 상태 이름이 아니거나 자료가 비면 ValueError다.
    classifier.describe()가 "rules+knn(120 frames, labels=[...])" 같은 한 줄을 준다.
    """
    rules = RuleClassifier(card.data['states'], base_dir=card.base_dir)
    spec = card.knn()
    if spec is None:
        return rules
    return ChainClassifier([rules, _load_knn(card, spec)], min_confidence=spec['min_confidence'],
                           rules_only=spec['rules_only'])
