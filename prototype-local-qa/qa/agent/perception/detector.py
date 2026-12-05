"""사람(위협 후보) 탐지 지각. 객체 탐지 모델(RT-DETR 계열)을 hz로 돌려 블랙보드 `targets`에 표적 목록을 쓴다.

**조준 전용이다.** 사람 클래스라 민간인도 잡힌다. 발사 근거는 게임의 적대 신호(조준선 색·적 표시)뿐이고 이 출력으로 정하지 않는다.
BT 틱은 이 스레드를 기다리지 않는다. 소비자는 다음 틱에 블랙보드에서 읽고 t_ns 나이를 본다.

bb['targets'] = {'t_ns': 프레임 시각, 'frame_id': int, 'hfov_deg': float, 'frame_w': int, 'frame_h': int, 'ms': 추론 ms,
                 'items': [{'box': [x1, y1, x2, y2] 화면 비율 0..1, 'score': 0..1, 'aim': [x, y] 조준점 비율,
                            'yaw_deg': 박스 가로 중심의 방위(+ 오른쪽), 'pitch_deg': 조준점의 방위(+ 아래),
                            'label': 클래스 이름}]}   (통째로 바꿔 쓴다. items는 점수 내림차순, 없으면 [])
조준점 높이는 박스 위에서 aim_y(비율)만큼 내려온 곳이다.

카드에 붙이는 길은 둘이다. 탐지기 등록표(perception.registry)는 make_signals/check를 쓰고, 결과는 관측 신호
target_seen·target_count·target_x·target_y·target_yaw·target_pitch(표준 대상 묶음)와 targets(아래 값)로 나온다.
블랙보드에 바로 쓰려면 DetectorPerception을 쓴다.

설정(spec) 키: max_age_ms(make_signals만), model_dir(필수, 환경 변수를 펼친다), hfov_deg(필수), threshold, classes, hz, input [높이, 너비], max_targets,
aim_y, exclude [[x0, y0, x1, y1] 비율: 박스 중심이 안에 들면 버린다], viewmodel {top, bottom: 아래 변이 bottom 이상이고 위 변이
top 이상인 박스는 플레이어 자신의 손으로 보고 버린다}, fp16, cuda_graph, link. 어느 게임의 어느 절에서 읽는지는 호출자가 정한다.

link가 True이면 조준 후보를 게임 신호와 연관된 박스로 좁힌다. 같은 프레임에서 읽어 items에 'link': ['marker'|'reticle'|'hit', ...]를 붙이고
target_* 묶음은 link가 빈 목록이 아닌 것만 센다(빈 것은 '미확인'으로 targets에 남는다). marker = 적 표시(해골·마름모·갈매기표)가 박스
머리 위나 안, reticle = 조준선이 빨강이고 화면 중심이 박스 안, hit = 마지막으로 본 피격 방향 호(HIT_MS 안) 쪽. 호는 화면 기준 각이고 그 뒤의 시점
회전은 보정하지 않는다. 게임 카드의 enemy_marker·hit_direction을 쓴다.

torch와 transformers는 DetectorModel 안에서만 늦게 가져온다. 이 모듈을 가져오는 것만으로는 올라오지 않는다.
시험: python -m unittest agent.tests.test_detector
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Optional

import numpy as np

from agent.contracts import Blackboard, Clock, Emit, Frame, FrameSource, default_clock, null_emit

THRESHOLD = 0.5
HZ = 10.0
INPUT = (640, 640)
MAX_TARGETS = 8
AIM_Y = 0.25
EVENT_KIND = 'detect'
_WINDOW = 600
# link(조준 후보) 규칙. px는 1280x720 기준
LINK_PAD_PX = 20        # 표시(좌우)·조준선(상하좌우)과 박스 사이의 여유
LINK_ABOVE_PX = 100     # 표시는 박스 위 이 거리부터 박스 아래 변 사이
HIT_MS = 2000
HIT_FRONT_DEG = 90      # 이보다 뒤쪽 호는 화면 안 박스와 잇지 않는다
HIT_TOL_DEG = 30        # 방위(호 각의 절반: 카드 hit_turn 메모, 호는 실제 방위의 약 2배)와 박스 방위의 차


class DetectorUnavailable(RuntimeError):
    """GPU·패키지·가중치가 없어 탐지를 할 수 없다."""


def _number(v: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise ValueError(f'{name}은 {lo}..{hi} 사이 수여야 한다: {v!r}')
    return float(v)


def _rect(v: Any, name: str) -> tuple[float, float, float, float]:
    if not isinstance(v, (list, tuple)) or len(v) != 4:
        raise ValueError(f'{name}은 비율 사각형 [x0, y0, x1, y1]이어야 한다: {v!r}')
    x0, y0, x1, y1 = (_number(n, name, 0.0, 1.0) for n in v)
    if x0 >= x1 or y0 >= y1:
        raise ValueError(f'{name}의 넓이가 없다: {v!r}')
    return x0, y0, x1, y1


@dataclass(frozen=True)
class DetectorParams:
    model_dir: str
    hfov_deg: float
    threshold: float = THRESHOLD
    classes: tuple[str, ...] = ('person',)
    hz: float = HZ
    input: tuple[int, int] = INPUT              # (높이, 너비)
    max_targets: int = MAX_TARGETS
    aim_y: float = AIM_Y
    exclude: tuple[tuple[float, float, float, float], ...] = ()
    viewmodel: Optional[tuple[float, float]] = None     # (top, bottom)
    fp16: bool = True
    cuda_graph: bool = True
    link: bool = False

    @classmethod
    def from_spec(cls, spec: Mapping) -> 'DetectorParams':
        """설정 dict를 검증해 만든다. 모르는 키나 틀린 값은 ValueError."""
        unknown = set(spec) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f'모르는 탐지기 설정 키: {sorted(unknown)}')
        model_dir = spec.get('model_dir')
        if not isinstance(model_dir, str) or not model_dir:
            raise ValueError('model_dir는 비지 않은 문자열이어야 한다')
        if 'hfov_deg' not in spec:
            raise ValueError('hfov_deg가 필요하다')
        hfov = _number(spec['hfov_deg'], 'hfov_deg', 1.0, 179.0)
        classes = spec.get('classes', ('person',))
        if (not isinstance(classes, (list, tuple)) or not classes
                or any(not isinstance(c, str) or not c for c in classes)):
            raise ValueError('classes는 비지 않은 이름 목록이어야 한다')
        size = spec.get('input', INPUT)
        if (not isinstance(size, (list, tuple)) or len(size) != 2
                or any(not isinstance(n, int) or isinstance(n, bool) or n < 32 or n % 32 for n in size)):
            raise ValueError('input은 32의 배수 두 개 [높이, 너비]여야 한다')
        max_targets = spec.get('max_targets', MAX_TARGETS)
        if not isinstance(max_targets, int) or isinstance(max_targets, bool) or max_targets < 1:
            raise ValueError('max_targets는 1 이상 정수여야 한다')
        exclude = spec.get('exclude', ())
        if not isinstance(exclude, (list, tuple)):
            raise ValueError('exclude는 사각형 목록이어야 한다')
        vm = spec.get('viewmodel')
        if vm is not None:
            if not isinstance(vm, Mapping) or set(vm) != {'top', 'bottom'}:
                raise ValueError('viewmodel은 {top, bottom}이어야 한다')
            vm = (_number(vm['top'], 'viewmodel.top', 0.0, 1.0), _number(vm['bottom'], 'viewmodel.bottom', 0.0, 1.0))
        flags = {}
        for key, default in (('fp16', True), ('cuda_graph', True), ('link', False)):
            flags[key] = spec.get(key, default)
            if not isinstance(flags[key], bool):
                raise ValueError(f'{key}는 bool이어야 한다')
        return cls(model_dir=os.path.expandvars(model_dir), hfov_deg=hfov,
                   threshold=_number(spec.get('threshold', THRESHOLD), 'threshold', 0.01, 0.99),
                   classes=tuple(classes), hz=_number(spec.get('hz', HZ), 'hz', 0.1, 60.0),
                   input=(size[0], size[1]), max_targets=max_targets,
                   aim_y=_number(spec.get('aim_y', AIM_Y), 'aim_y', 0.0, 1.0),
                   exclude=tuple(_rect(r, 'exclude') for r in exclude), viewmodel=vm, **flags)


def targets_from(dets: list, width: int, height: int, params: DetectorParams) -> list[dict]:
    """모델 출력 [(score, x1, y1, x2, y2 프레임 px, label)]을 거르고 방위각을 붙여 표적 목록(점수 내림차순)으로 만든다."""
    if width <= 0 or height <= 0:
        return []
    f = (width / 2.0) / math.tan(math.radians(params.hfov_deg) / 2.0)
    out = []
    for score, x1, y1, x2, y2, label in sorted(dets, key=lambda d: -d[0]):
        if not score >= params.threshold:
            continue
        x1, x2 = (min(max(float(v) / width, 0.0), 1.0) for v in (x1, x2))
        y1, y2 = (min(max(float(v) / height, 0.0), 1.0) for v in (y1, y2))
        if not (x2 > x1 and y2 > y1):
            continue
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        if any(rx0 <= cx <= rx1 and ry0 <= cy <= ry1 for rx0, ry0, rx1, ry1 in params.exclude):
            continue
        if params.viewmodel is not None and y1 >= params.viewmodel[0] and y2 >= params.viewmodel[1]:
            continue
        ay = y1 + params.aim_y * (y2 - y1)
        out.append({'box': [x1, y1, x2, y2], 'score': float(score), 'aim': [cx, ay],
                    'yaw_deg': math.degrees(math.atan((cx - 0.5) * width / f)),
                    'pitch_deg': math.degrees(math.atan((ay - 0.5) * height / f)),
                    'label': label})
        if len(out) >= params.max_targets:
            break
    return out


def link_targets(items: list, width: int, height: int, markers: list, reticle: Optional[str], hits: list) -> list[dict]:
    """items에 'link'(게임 신호와의 연관 이유 목록, 없으면 [])를 붙인 새 목록. markers는 적 표시 중심 [(x, y) 프레임 px],
    reticle은 조준선 색, hits는 최근 피격 방향 호 각[도]."""
    sx, sy = width / 1280.0, height / 720.0
    out = []
    for item in items:
        x1, y1, x2, y2 = item['box']
        x1, x2, y1, y2 = x1 * width - LINK_PAD_PX * sx, x2 * width + LINK_PAD_PX * sx, y1 * height, y2 * height
        why = []
        if any(x1 <= mx <= x2 and y1 - LINK_ABOVE_PX * sy <= my <= y2 for mx, my in markers):
            why.append('marker')
        if reticle == 'red' and x1 <= width / 2.0 <= x2 and y1 - LINK_PAD_PX * sy <= height / 2.0 <= y2 + LINK_PAD_PX * sy:
            why.append('reticle')
        if any(abs(h) <= HIT_FRONT_DEG and abs(item['yaw_deg'] - h / 2.0) <= HIT_TOL_DEG for h in hits):
            why.append('hit')
        out.append({**item, 'link': why})
    return out


def card_evidence(card: Any) -> Callable[[np.ndarray], tuple]:
    """게임 카드의 적 표시·피격 방향 설정으로 image -> (표시 중심 목록, 조준선 색 또는 None, 호 각 또는 None) 함수를 만든다.
    카드에 enemy_marker가 없으면 ValueError(연관 지을 신호가 없다)."""
    from agent.perception import enemy_marker as em
    spec = card.enemy_marker()
    if spec is None:
        raise ValueError('link에는 카드의 enemy_marker가 필요하다')
    params = em.EnemyParams.from_spec(spec)
    hit_spec = card.hit_direction()
    hit_fn = None
    if hit_spec is not None:
        from agent.perception import hit_direction
        hit_fn = hit_direction.make_signals(hit_spec)

    def evidence(image: np.ndarray) -> tuple:
        comps = em._components(image, params)          # 마스크·성분은 한 번만(enemy_marker.make_signals와 같은 길)
        scale = image.shape[1] / params.ref_width
        skulls = em._skulls(comps, scale, params)
        found = list(skulls)
        if params.cover is not None:
            found += em._cover(comps, skulls, scale, params)
        if params.lone_chevron is not None:
            found += em._lone(np.asarray(image), comps, skulls, scale, params)
        xh = em.find_crosshair(image, params) if params.crosshair is not None else None
        hit = hit_fn(image).get('hit_direction_deg') if hit_fn is not None else None
        return [(c.cx, c.cy) for c in found], xh[0] if xh else None, hit

    return evidence


class _HostShapes:
    """모델 파일의 torch를 감싼다: empty(..., dtype=long)만 CPU에 만든다. RT-DETR 순전파는 특징 맵 크기 텐서를 GPU에 만든 뒤 파이썬
    정수를 원소에 넣는데, 이 CPU->GPU 복사 때문에 CUDA 그래프를 잡지 못한다. 값은 모양 계산에만 쓰여 결과가 같다(200장 불일치 0)."""

    def __init__(self, torch: Any) -> None:
        self._torch = torch

    def __getattr__(self, name: str) -> Any:
        return getattr(self._torch, name)

    def empty(self, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get('dtype') is self._torch.long:
            kwargs.pop('device', None)
        return self._torch.empty(*args, **kwargs)


class DetectorModel:
    """로컬 폴더의 RT-DETR 계열 모델. 처음 infer()(또는 load())를 부를 때 적재한다. 내려받지 않는다(local_files_only).

    infer(image)는 RGB uint8 배열(H, W, 3)을 받아 [(score, x1, y1, x2, y2 프레임 px, label)]을 낸다(params.threshold 이상).
    전처리(줄이기)는 GPU 텐서로 한다. cuda_graph가 True이면 순전파를 CUDA 그래프로 한 번 잡아 되풀이하고,
    잡기가 실패하면 즉시 실행으로 물러나며 graph_fallback_reason에 이유가 남는다.
    """

    def __init__(self, params: DetectorParams) -> None:
        self.params = params
        self.graph_fallback_reason: Optional[str] = None
        self._graph: Any = None
        self._static_in: Any = None
        self._static_out: Any = None
        self._torch: Any = None
        self._model: Any = None
        self._ids: Any = None
        self._labels: list[str] = []
        self._norm: Any = None
        self.load_ms = 0.0
        self._device = 'cuda'                      # 시험은 'cpu'(fp16·cuda_graph 끔)로 후처리를 본다

    @property
    def graph_active(self) -> Optional[bool]:
        if self._graph is not None:
            return True
        if not self.params.cuda_graph or self.graph_fallback_reason is not None:
            return False
        return None

    def load(self) -> None:
        if self._model is not None:
            return
        began = time.perf_counter()
        p = self.params
        try:
            import torch
            from transformers import AutoImageProcessor, AutoModelForObjectDetection
            if not torch.cuda.is_available():
                raise DetectorUnavailable('CUDA GPU가 없다')
            if not os.path.isdir(p.model_dir):
                raise DetectorUnavailable(f'모델 폴더가 없다: {p.model_dir}')
            processor = AutoImageProcessor.from_pretrained(p.model_dir, local_files_only=True)
            model = AutoModelForObjectDetection.from_pretrained(p.model_dir, local_files_only=True,
                                                                use_safetensors=True).eval().cuda()
            by_name = {name: int(i) for i, name in model.config.id2label.items()}
            missing = [c for c in p.classes if c not in by_name]
            if missing:
                raise DetectorUnavailable(f'모델에 없는 클래스: {missing}')
            ids = torch.tensor([by_name[c] for c in p.classes], device='cuda')
            norm = None
            if getattr(processor, 'do_normalize', False):
                norm = tuple(torch.tensor(list(v), dtype=torch.float32, device='cuda').view(1, 3, 1, 1)
                             for v in (processor.image_mean, processor.image_std))
            if p.fp16:
                model = model.half()
        except DetectorUnavailable:
            raise
        except Exception as ex:
            raise DetectorUnavailable(f'{type(ex).__name__}: {ex}') from ex
        self._torch, self._ids, self._labels, self._norm, self._model = torch, ids, list(p.classes), norm, model
        self.load_ms = (time.perf_counter() - began) * 1000

    def _preprocess(self, image: np.ndarray):
        torch = self._torch
        img = np.asarray(image)
        if img.dtype != np.uint8 or img.ndim != 3 or img.shape[2] < 3:
            raise ValueError(f'uint8 RGB 프레임이어야 한다: {img.dtype} {img.shape}')
        img = np.array(img[:, :, :3], dtype=np.uint8, order='C')
        x = torch.from_numpy(img).to(self._device).permute(2, 0, 1).unsqueeze(0).float()
        x = torch.nn.functional.interpolate(x, size=self.params.input, mode='bilinear', align_corners=False) / 255.0
        if self._norm is not None:
            x = (x - self._norm[0]) / self._norm[1]
        return x.half() if self.params.fp16 else x

    def _run(self, x):
        out = self._model(pixel_values=x)
        return out.logits, out.pred_boxes

    def _forward(self, x):
        if self.params.cuda_graph and self.graph_fallback_reason is None:
            try:
                if self._graph is None:
                    self._capture(x)
                self._static_in.copy_(x)
                self._graph.replay()
                return self._static_out
            except Exception as ex:
                self._graph = self._static_in = self._static_out = None
                self.graph_fallback_reason = f'{type(ex).__name__}: {ex}'
        return self._run(x)

    def _capture(self, x) -> None:
        """입력 모양은 params.input으로 늘 같다. 곁 스트림에서 몇 번 돌려 데운 뒤 순전파를 CUDA 그래프로 잡는다."""
        torch = self._torch
        static_in = x.clone()
        module = sys.modules.get(type(self._model).__module__)
        patched = getattr(module, 'torch', None) is torch
        if patched:                                    # 데우기와 잡기 동안만 바꾼다. 재생은 파이썬 코드를 다시 돌리지 않는다
            module.torch = _HostShapes(torch)
        try:
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(3):
                    self._run(static_in)
            torch.cuda.current_stream().wait_stream(side)
            graph = torch.cuda.CUDAGraph()
            # thread_local: 잡는 동안 다른 스레드(깊이 지각 등)의 CUDA 호출이 잡기를 깨뜨리지 않게 한다
            with torch.cuda.graph(graph, capture_error_mode='thread_local'):
                out = self._run(static_in)
        finally:
            if patched:
                module.torch = torch
        self._graph, self._static_in, self._static_out = graph, static_in, out

    def infer(self, image: np.ndarray) -> list[tuple]:
        self.load()
        h, w = np.asarray(image).shape[:2]
        torch = self._torch
        with torch.inference_mode():
            logits, boxes = self._forward(self._preprocess(image))
            scores = logits[0].float().sigmoid()[:, self._ids]        # (질의, 고른 클래스)
            best, which = scores.max(dim=1)
            keep = best >= self.params.threshold
            best, which, boxes = best[keep].cpu().tolist(), which[keep].cpu().tolist(), boxes[0][keep].float().cpu().tolist()
        return [(s, (cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h, self._labels[k])
                for s, k, (cx, cy, bw, bh) in zip(best, which, boxes)]


class DetectorPerception:
    """최신 프레임에 탐지 모델을 돌려 블랙보드 `targets`를 쓴다. start/stop/step/stats 모양은 DepthPerception과 같다.

    model은 infer(image) -> [(score, x1, y1, x2, y2, label)]을 가진 것이다. None이면 DetectorModel(params).
    모델이 DetectorUnavailable을 던지면 available이 False가 되고 그 뒤로 step()은 None, start()는 스레드를 시작하지 않는다.
    그 밖의 예외는 밖으로 던지지 않고 오류로 센다. 추론이 실패한 걸음은 targets를 새로 쓰지 않는다(소비자가 나이로 버린다).
    """

    def __init__(self, source: FrameSource, bb: Blackboard, spec: Mapping, model: Any = None,
                 clock: Clock = default_clock, emit: Emit = null_emit, event_hz: float = 2.0,
                 evidence: Optional[Callable[[np.ndarray], tuple]] = None) -> None:
        if event_hz <= 0:
            raise ValueError('event_hz는 0보다 커야 한다')
        self.params = DetectorParams.from_spec(spec)
        if self.params.link and evidence is None:
            raise ValueError('link에는 evidence(card_evidence)가 필요하다')
        self._evidence = evidence
        self._hit: Optional[tuple] = None              # 마지막으로 본 호 (t_ns, 각)
        self._source = source
        self._bb = bb
        self._model = model if model is not None else DetectorModel(self.params)
        self._clock = clock
        self._emit = emit
        self._period_ns = int(1e9 / self.params.hz)
        self._event_period_ns = int(1e9 / event_hz)
        self._lock = threading.RLock()
        self._last_frame_id: Optional[int] = None
        self._last_event_ns: Optional[int] = None
        self._processed = 0
        self._errors = 0
        self._last_error: Optional[str] = None
        self._available = True
        self._times: deque = deque(maxlen=_WINDOW)
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None

    @property
    def available(self) -> bool:
        return self._available

    def _fail(self, ex: BaseException) -> None:
        self._errors += 1
        self._last_error = f'{type(ex).__name__}: {ex}'

    def step(self) -> Optional[dict]:
        """새 프레임이 있으면 탐지해 블랙보드에 쓰고, 쓴 값을 돌려준다. 건너뛰면 None."""
        with self._lock:
            if not self._available:
                return None
            try:
                frame = self._source.latest()
                if frame is None or frame.frame_id == self._last_frame_id:
                    return None
                self._last_frame_id = frame.frame_id
                image = np.asarray(frame.image)
                began = self._clock()
                dets = self._model.infer(image)
                items = targets_from(dets, image.shape[1], image.shape[0], self.params)
                if self.params.link:
                    items = self._link(items, image, int(frame.t_ns))
                now = self._clock()                    # ms는 link 증거 읽기까지다
            except DetectorUnavailable as ex:
                self._available = False
                self._last_error = f'{type(ex).__name__}: {ex}'
                return None
            except Exception as ex:
                self._fail(ex)
                return None
            ms = (now - began) / 1e6
            self._times.append(ms)
            value = {'t_ns': int(frame.t_ns), 'frame_id': int(frame.frame_id), 'hfov_deg': self.params.hfov_deg,
                     'frame_w': int(image.shape[1]), 'frame_h': int(image.shape[0]), 'ms': ms, 'items': items}
            self._bb.update({'targets': value})
            self._processed += 1
            if self._last_event_ns is None or now - self._last_event_ns >= self._event_period_ns:
                self._last_event_ns = now
                try:
                    self._emit('perception', EVENT_KIND, {'frame_id': value['frame_id'], 'ms': ms, 'items': items})
                except Exception as ex:
                    self._fail(ex)
            return value

    def _link(self, items: list, image: np.ndarray, t_ns: int) -> list[dict]:
        markers, reticle, hit = self._evidence(image)  # 호는 박스가 없는 프레임에서도 기억한다
        if hit is not None:                            # 새 호가 옛 호를 대신한다(그 사이 시점이 돌았을 수 있다)
            self._hit = (t_ns, float(hit))
        hits = [self._hit[1]] if self._hit is not None and t_ns - self._hit[0] <= HIT_MS * 1e6 else []
        return link_targets(items, image.shape[1], image.shape[0], markers, reticle, hits)

    def start(self) -> None:
        if not self._available:
            return
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='detector-perception', daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        t = self._thread
        if t is not None and t is not threading.current_thread():
            t.join(timeout)

    def _run(self) -> None:
        while not self._stop.is_set() and self._available:
            began = self._clock()
            try:
                self.step()
            except Exception as ex:  # step이 스스로 못 잡은 예외에도 스레드는 산다
                with self._lock:
                    self._fail(ex)
            elapsed = self._clock() - began
            self._stop.wait(max(0.0, (self._period_ns - elapsed) / 1e9))

    def stats(self) -> dict[str, Any]:
        with self._lock:
            times = list(self._times)
            p50, p95 = (np.percentile(times, [50, 95]) if times else (0.0, 0.0))
            return {'processed': self._processed, 'errors': self._errors,
                    'last_error': self._last_error, 'available': self._available,
                    'ms_p50': float(p50), 'ms_p95': float(p95),
                    'graph': getattr(self._model, 'graph_active', None),
                    'graph_fallback_reason': getattr(self._model, 'graph_fallback_reason', None)}


# ------------------------------------------------------------ 탐지기 등록표(perception.concepts.enemy.detectors)용

MAX_AGE_MS = 500
"""make_signals: 결과의 t_ns가 이보다 낡으면 신호를 내지 않는다(소비자는 옛 enemy_* 신호로 물러난다)."""


def check(spec: Mapping) -> list[str]:
    """카드의 탐지기 항목 검사. 문제 문자열 목록(없으면 []). hfov_deg는 비우면 카드의 적 표시(enemy_marker) 값, 그것도 없으면 카메라 값을 쓴다."""
    rest = dict(spec)
    age = rest.pop('max_age_ms', MAX_AGE_MS)
    problems = []
    if isinstance(age, bool) or not isinstance(age, (int, float)) or age <= 0:
        problems.append(f'max_age_ms: 0보다 큰 수여야 함: {age!r}')
    try:
        params = DetectorParams.from_spec({'hfov_deg': 80, **rest})
    except ValueError as ex:
        problems.append(str(ex))
    else:
        if '$' in params.model_dir or '%' in params.model_dir:
            problems.append(f'model_dir: 풀리지 않은 환경 변수가 있음: {params.model_dir!r}')
    return problems


def target_signals(value: Mapping) -> dict:
    """targets 값을 표준 대상 묶음(agent.perception.vocab의 target_*, 통째로)과 'targets'로 만든다.
    대상은 조준 후보 가운데 조준점이 화면 중심에 가장 가까운 것(yaw^2 + pitch^2 최소)이다. 후보는 전부이고, items에 'link'가 있으면
    link가 비지 않은 것뿐이다(미확인도 'targets'에는 남는다). target_x·y는 박스 중심, target_yaw·pitch는 조준점 방위다. 발사 근거가 아니다(조준 전용, 민간인 포함)."""
    items = [t for t in value['items'] if t.get('link', True)]
    best = min(items, key=lambda t: t['yaw_deg'] ** 2 + t['pitch_deg'] ** 2) if items else None
    return {'target_seen': best is not None, 'target_count': len(items),
            'target_x': (best['box'][0] + best['box'][2]) / 2.0 if best else -1.0,
            'target_y': (best['box'][1] + best['box'][3]) / 2.0 if best else -1.0,
            'target_yaw': best['yaw_deg'] if best else 0.0, 'target_pitch': best['pitch_deg'] if best else 0.0,
            'targets': dict(value)}


class _Latest:
    """빠른 지각이 건네는 영상 가운데 가장 새것만 든 FrameSource."""

    def __init__(self) -> None:
        self._frame: Optional[Frame] = None
        self._seq = 0

    def put(self, image: Any, t_ns: int) -> None:
        self._seq += 1
        self._frame = Frame(self._seq, t_ns, image)

    def latest(self) -> Optional[Frame]:
        return self._frame


def make_signals(spec: Mapping, card: Any = None, model: Any = None, clock: Clock = default_clock,
                 start: bool = True, evidence: Optional[Callable[[np.ndarray], tuple]] = None) -> Callable[[np.ndarray], dict]:
    """image -> 신호 dict. 추론은 따로 도는 DetectorPerception 스레드가 하고, 함수는 영상을 건넨 뒤 마지막 결과를 낸다(막히지 않는다).

    결과가 아직 없거나 max_age_ms보다 낡았으면 {}. 탐지기를 쓸 수 없으면(GPU·가중치) {'detector_error': 이유}.
    신호의 t_ns·frame_id는 이 함수가 영상을 받은 시각과 차례다. 함수의 perception 속성이 DetectorPerception이고
    close()는 스레드를 멈춘다(부르는 쪽이 끝낼 때 부른다. 부르지 않으면 데몬 스레드는 프로세스와 함께 끝난다).
    """
    rest = dict(spec)
    max_age_ns = float(rest.pop('max_age_ms', MAX_AGE_MS)) * 1e6
    if 'hfov_deg' not in rest:
        if card is None:
            raise ValueError('hfov_deg가 필요하다')
        marker = card.enemy_marker()                  # 화면 조준각에 쓰는 값. 카메라(map.camera)는 안 적으면 다른 기본값이다
        rest['hfov_deg'] = marker['hfov_deg'] if marker is not None else card.camera()['hfov_deg']
    if rest.get('link') and evidence is None:
        if card is None:
            raise ValueError('link에는 카드가 필요하다')
        evidence = card_evidence(card)
    source, bb = _Latest(), Blackboard()
    perception = DetectorPerception(source, bb, rest, model=model, clock=clock, evidence=evidence)

    def signals(image: np.ndarray) -> dict:
        source.put(image, clock())
        if not perception.available:
            return {'detector_error': perception.stats()['last_error']}
        if start:
            perception.start()
        value = bb.get('targets')
        if value is None or clock() - value['t_ns'] > max_age_ns:
            return {}
        return target_signals(value)

    signals.perception = perception
    signals.close = perception.stop
    return signals
