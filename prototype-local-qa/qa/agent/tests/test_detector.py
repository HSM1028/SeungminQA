"""perception.detector 단위 시험. torch·GPU 없이 돈다. 가짜 모델·가짜 소스·가짜 시계로 step()을 직접 부른다."""
import contextlib
import json
import math
import subprocess
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from agent.contracts import Blackboard, Frame
from agent.world.gamecard import GameCard
try:
    import torch
except ImportError:
    torch = None

from agent.perception.detector import (DetectorModel, DetectorParams, DetectorPerception, DetectorUnavailable, _HostShapes, card_evidence,
                                       check, link_targets, make_signals, targets_from)

H, W = 720, 1280
SPEC = {'model_dir': 'm', 'hfov_deg': 80}
CARD = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'


def det(score, x1, y1, x2, y2, label='person'):
    return (score, x1, y1, x2, y2, label)


class FakeClock:
    def __init__(self):
        self.now_ms = 0

    def __call__(self):
        return int(self.now_ms * 1_000_000)


class FakeSource:
    def __init__(self):
        self.frame = None

    def put(self, frame_id, t_ns=0):
        self.frame = Frame(frame_id, t_ns, np.zeros((H, W, 3), dtype=np.uint8))

    def latest(self):
        return self.frame


class FakeModel:
    def __init__(self, result=(), error=None):
        self.result = list(result)
        self.error = error
        self.calls = 0

    def infer(self, image):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.result


class ParamsTest(unittest.TestCase):
    def test_defaults(self):
        p = DetectorParams.from_spec(SPEC)
        self.assertEqual((p.classes, p.input, p.hz), (('person',), (640, 640), 10.0))
        self.assertIsNone(p.viewmodel)

    def test_rejects_bad_specs(self):
        bad = [{'hfov_deg': 80}, {'model_dir': 'm'}, {**SPEC, 'nope': 1}, {**SPEC, 'threshold': 1.5},
               {**SPEC, 'classes': []}, {**SPEC, 'input': [640, 650]}, {**SPEC, 'max_targets': 0},
               {**SPEC, 'exclude': [[0.5, 0, 0.4, 1]]}, {**SPEC, 'viewmodel': {'top': 0.5}},
               {**SPEC, 'fp16': 'yes'}, {**SPEC, 'hz': True}]
        for spec in bad:
            with self.subTest(spec=spec), self.assertRaises(ValueError):
                DetectorParams.from_spec(spec)


class TargetsTest(unittest.TestCase):
    def test_angles_and_normalized_box(self):
        p = DetectorParams.from_spec({**SPEC, 'aim_y': 0.25})
        (t,) = targets_from([det(0.9, 960, 360, 1280, 720)], W, H, p)
        self.assertEqual(t['box'], [0.75, 0.5, 1.0, 1.0])
        f = (W / 2) / math.tan(math.radians(40))
        self.assertAlmostEqual(t['yaw_deg'], math.degrees(math.atan((1120 - 640) / f)))
        self.assertAlmostEqual(t['pitch_deg'], math.degrees(math.atan((450 - 360) / f)))
        self.assertEqual(t['label'], 'person')

    def test_left_is_negative_yaw(self):
        p = DetectorParams.from_spec(SPEC)
        (t,) = targets_from([det(0.9, 0, 100, 100, 300)], W, H, p)
        self.assertLess(t['yaw_deg'], 0)

    def test_threshold_sort_limit_and_clip(self):
        p = DetectorParams.from_spec({**SPEC, 'threshold': 0.5, 'max_targets': 2})
        out = targets_from([det(0.4, 0, 0, 10, 100), det(0.6, -50, 0, 100, 100), det(0.9, 200, 0, 300, 100),
                            det(0.7, 400, 0, 500, 100)], W, H, p)
        self.assertEqual([t['score'] for t in out], [0.9, 0.7])
        (clipped,) = targets_from([det(0.6, -50, 0, 100, 100)], W, H, p)
        self.assertEqual(clipped['box'][0], 0.0)

    def test_drops_empty_box_exclude_and_viewmodel(self):
        p = DetectorParams.from_spec({**SPEC, 'exclude': [[0.8, 0.0, 1.0, 0.4]],
                                      'viewmodel': {'top': 0.5, 'bottom': 0.95}})
        self.assertEqual(targets_from([det(0.9, 100, 100, 100, 300)], W, H, p), [])
        self.assertEqual(targets_from([det(0.9, 1100, 50, 1200, 200)], W, H, p), [])      # 중심이 exclude 안
        self.assertEqual(targets_from([det(0.9, 200, 450, 500, 720)], W, H, p), [])       # 아래에서 올라온 손
        self.assertEqual(len(targets_from([det(0.9, 200, 100, 500, 720)], W, H, p)), 1)   # 가까운 적은 위가 높다

    def test_nan_score_is_dropped(self):
        p = DetectorParams.from_spec(SPEC)
        self.assertEqual(targets_from([det(float('nan'), 0, 0, 100, 100)], W, H, p), [])


class PerceptionTest(unittest.TestCase):
    def make(self, model, **spec):
        self.clock, self.source, self.bb, self.events = FakeClock(), FakeSource(), Blackboard(), []
        return DetectorPerception(self.source, self.bb, {**SPEC, **spec}, model=model, clock=self.clock,
                                  emit=lambda *a: self.events.append(a))

    def test_step_writes_targets(self):
        d = self.make(FakeModel([det(0.9, 100, 100, 200, 400)]))
        self.assertIsNone(d.step())
        self.source.put(7, t_ns=123)
        value = d.step()
        self.assertEqual(self.bb.get('targets'), value)
        self.assertEqual((value['frame_id'], value['t_ns'], value['hfov_deg']), (7, 123, 80.0))
        self.assertEqual(len(value['items']), 1)
        self.assertEqual(self.events[0][:2], ('perception', 'detect'))

    def test_same_frame_is_skipped_and_empty_result_is_written(self):
        model = FakeModel([])
        d = self.make(model)
        self.source.put(1)
        self.assertEqual(d.step()['items'], [])
        self.assertIsNone(d.step())
        self.assertEqual(model.calls, 1)

    def test_events_are_rate_limited(self):
        d = self.make(FakeModel([]))
        for i, ms in enumerate((0, 100, 600)):
            self.clock.now_ms = ms
            self.source.put(i)
            d.step()
        self.assertEqual(len(self.events), 2)

    def test_error_keeps_previous_value_and_thread_survives(self):
        model = FakeModel([det(0.9, 100, 100, 200, 400)])
        d = self.make(model)
        self.source.put(1)
        first = d.step()
        model.error = RuntimeError('boom')
        self.source.put(2)
        self.assertIsNone(d.step())
        self.assertEqual(self.bb.get('targets'), first)
        self.assertEqual((d.stats()['errors'], d.available), (1, True))

    def test_unavailable_stops(self):
        d = self.make(FakeModel(error=DetectorUnavailable('no gpu')))
        self.source.put(1)
        self.assertIsNone(d.step())
        self.assertFalse(d.available)
        d.start()
        self.assertIsNone(d._thread)

    def test_start_stop_thread(self):
        source, bb = FakeSource(), Blackboard()
        source.put(1)
        d = DetectorPerception(source, bb, {**SPEC, 'hz': 50}, model=FakeModel([]))
        d.start()
        until = time.time() + 5
        while bb.get('targets') is None and time.time() < until:
            time.sleep(0.01)
        d.stop()
        self.assertEqual(bb.get('targets')['frame_id'], 1)
        self.assertFalse(d._thread.is_alive())


class SignalsTest(unittest.TestCase):
    def make(self, model, **spec):
        self.clock = FakeClock()
        fn = make_signals({**SPEC, **spec}, model=model, clock=self.clock, start=False)
        return fn, np.zeros((H, W, 3), dtype=np.uint8)

    def test_bundle_picks_target_nearest_to_center(self):
        fn, image = self.make(FakeModel([det(0.95, 0, 200, 100, 500), det(0.6, 600, 300, 680, 500)]))
        self.assertEqual(fn(image), {})                          # 아직 결과 없음
        fn.perception.step()
        s = fn(image)
        self.assertEqual((s['target_seen'], s['target_count']), (True, 2))
        self.assertAlmostEqual(s['target_x'], 0.5)
        self.assertEqual(s['target_yaw'], 0.0)
        self.assertEqual(len(s['targets']['items']), 2)
        self.assertEqual(set(s), {'target_seen', 'target_count', 'target_x', 'target_y', 'target_yaw', 'target_pitch',
                                  'targets'})                      # 옛 발사 근거 이름(enemy_*)으로 새지 않는다
        self.assertAlmostEqual(s['target_y'], 400 / H)           # 박스 중심

    def test_empty_result_is_whole_bundle(self):
        fn, image = self.make(FakeModel([]))
        fn(image)
        fn.perception.step()
        s = fn(image)
        self.assertEqual((s['target_seen'], s['target_count'], s['target_x']), (False, 0, -1.0))

    def test_stale_result_gives_nothing(self):
        fn, image = self.make(FakeModel([]), max_age_ms=200)
        fn(image)
        fn.perception.step()
        self.clock.now_ms = 201
        self.assertEqual(fn(image), {})

    def test_unavailable_reports_reason(self):
        fn, image = self.make(FakeModel(error=DetectorUnavailable('no gpu')))
        fn(image)
        fn.perception.step()
        self.assertEqual(fn(image), {'detector_error': 'DetectorUnavailable: no gpu'})

    def test_check_and_hfov_from_card(self):
        self.assertEqual(check({'model_dir': 'm', 'max_age_ms': 300}), [])
        self.assertTrue(check({'max_age_ms': 0}))
        self.assertIn('model_dir', check({'model_dir': '${SQA_NO_SUCH_VAR}/m'})[0])
        for marker, expected in ((None, 70), ({'hfov_deg': 80}, 80)):          # 적 표시 값이 카메라 값보다 먼저다
            card = type('C', (), {'camera': lambda self: {'hfov_deg': 70}, 'enemy_marker': lambda self, m=marker: m})()
            fn = make_signals({'model_dir': 'm'}, card, model=FakeModel(), start=False)
            self.assertEqual(fn.perception.params.hfov_deg, expected)


class LinkTest(unittest.TestCase):
    def items(self, *boxes):
        return targets_from([det(0.9 - 0.1 * i, *b) for i, b in enumerate(boxes)], W, H, DetectorParams.from_spec(SPEC))

    def why(self, items, markers=(), reticle=None, hits=()):
        return [t['link'] for t in link_targets(items, W, H, list(markers), reticle, list(hits))]

    def test_marker_above_or_inside_box(self):
        items = self.items((100, 300, 200, 500), (800, 300, 900, 500))
        self.assertEqual(self.why(items, markers=[(210, 220)]), [['marker'], []])      # 좌우 20, 위 100 안
        self.assertEqual(self.why(items, markers=[(150, 190)]), [[], []])              # 위 110
        self.assertEqual(self.why(items, markers=[(850, 400)]), [[], ['marker']])

    def test_red_reticle_needs_center_in_box(self):
        items = self.items((600, 300, 700, 500), (100, 300, 200, 500))
        self.assertEqual(self.why(items, reticle='red'), [['reticle'], []])
        self.assertEqual(self.why(items, reticle='cyan'), [[], []])

    def test_hit_arc_side(self):
        items = self.items((960, 300, 1040, 500), (200, 300, 280, 500))             # 방위 약 +23, -26도
        self.assertEqual(self.why(items, hits=[60.0]), [['hit'], []])
        self.assertEqual(self.why(items, hits=[150.0]), [[], []])                    # 뒤쪽 호

    def test_unlinked_targets_are_unconfirmed(self):
        clock = FakeClock()
        seen = {'markers': [], 'hit': 40.0}
        model = FakeModel([det(0.95, 600, 300, 680, 500), det(0.6, 100, 200, 180, 500)])
        fn = make_signals({**SPEC, 'link': True}, model=model, clock=clock, start=False,
                          evidence=lambda image: (seen['markers'], 'cyan', seen['hit']))
        image = np.zeros((H, W, 3), dtype=np.uint8)
        fn(image)
        fn.perception.step()
        s = fn(image)
        self.assertEqual((s['target_count'], len(s['targets']['items'])), (1, 2))    # 호 쪽(가운데) 박스만 후보
        self.assertEqual([t['link'] for t in s['targets']['items']], [['hit'], []])
        seen.update(markers=[(140, 180)], hit=None)
        clock.now_ms = 3000                                                          # 호 기억 2초가 지났다
        fn(image)
        fn.perception.step()
        s = fn(image)
        self.assertEqual([t['link'] for t in s['targets']['items']], [[], ['marker']])
        self.assertLess(s['target_x'], 0.2)

    def test_left_arc_and_front_limit(self):
        items = self.items((200, 300, 280, 500), (960, 300, 1040, 500))
        self.assertEqual(self.why(items, hits=[-60.0]), [['hit'], []])
        self.assertEqual(self.why(items, hits=[-90.0]), [['hit'], []])               # 방위 -45와 -26: 30 안
        self.assertEqual(self.why(items, hits=[-91.0]), [[], []])                    # 앞쪽 호가 아니다

    def test_pixel_margins_scale_with_frame(self):
        items = targets_from([det(0.9, 1200, 900, 1360, 1300)], 2560, 1440, DetectorParams.from_spec(SPEC))
        for center, expected in (((1170.0, 800.0), ['marker']), ((1150.0, 800.0), []), ((1250.0, 710.0), ['marker']),
                                 ((1250.0, 690.0), [])):
            with self.subTest(center=center):
                self.assertEqual(link_targets(items, 2560, 1440, [center], None, [])[0]['link'], expected)
        near = targets_from([det(0.9, 1310, 750, 1400, 1200)], 2560, 1440, DetectorParams.from_spec(SPEC))   # 중심에서 30 px (여유 40)
        self.assertEqual(link_targets(near, 2560, 1440, [], 'red', [])[0]['link'], ['reticle'])

    def test_newer_arc_replaces_older(self):
        hit = {'deg': 60.0}
        clock = FakeClock()
        fn = make_signals({**SPEC, 'link': True}, model=FakeModel([det(0.9, 960, 300, 1040, 500)]), clock=clock, start=False,
                          evidence=lambda image: ([], None, hit['deg']))
        image = np.zeros((H, W, 3), dtype=np.uint8)
        for deg, expected in ((60.0, ['hit']), (None, ['hit']), (-60.0, [])):
            hit['deg'] = deg
            clock.now_ms += 100
            fn(image)
            fn.perception.step()
            self.assertEqual(fn(image)['targets']['items'][0]['link'], expected)

    def test_evidence_error_is_counted_and_nothing_is_written(self):
        def broken(image):
            raise RuntimeError('boom')
        fn = make_signals({**SPEC, 'link': True}, model=FakeModel([]), clock=FakeClock(), start=False, evidence=broken)
        image = np.zeros((H, W, 3), dtype=np.uint8)
        fn(image)
        self.assertIsNone(fn.perception.step())
        self.assertEqual((fn.perception.stats()['errors'], fn(image)), (1, {}))

    def test_no_candidate_means_not_seen(self):
        fn = make_signals({**SPEC, 'link': True}, model=FakeModel([det(0.9, 600, 300, 680, 500)]), clock=FakeClock(),
                          start=False, evidence=lambda image: ([], None, None))
        image = np.zeros((H, W, 3), dtype=np.uint8)
        fn(image)
        fn.perception.step()
        s = fn(image)
        self.assertEqual((s['target_seen'], s['target_count'], len(s['targets']['items'])), (False, 0, 1))

    def test_link_needs_card(self):
        with self.assertRaises(ValueError):
            make_signals({**SPEC, 'link': True}, model=FakeModel(), start=False)
        with self.assertRaises(ValueError):
            DetectorParams.from_spec({**SPEC, 'link': 1})

    def test_card_evidence_runs_on_cyberpunk_card(self):
        card = GameCard.from_dict(json.loads((CARD / 'gamecard.json').read_text(encoding='utf-8')), CARD)
        markers, _, hit = card_evidence(card)(np.zeros((H, W, 3), dtype=np.uint8))
        self.assertEqual((markers, hit), ([], None))


@unittest.skipIf(torch is None, 'torch 없음')
class ModelPostTest(unittest.TestCase):
    """가짜 순전파를 CPU에서 돌려 클래스 고르기와 (중심, 크기) -> 프레임 px 변환을 본다."""

    def test_infer_selects_class_and_converts_boxes(self):
        model = DetectorModel(DetectorParams.from_spec({**SPEC, 'fp16': False, 'cuda_graph': False}))
        logits = torch.full((1, 3, 4), -10.0)
        logits[0, 0, 2] = 3.0        # 고른 클래스(2)
        logits[0, 1, 1] = 3.0        # 다른 클래스
        boxes = torch.tensor([[[0.5, 0.5, 0.25, 0.5], [0.1, 0.1, 0.1, 0.1], [0.2, 0.2, 0.1, 0.1]]])
        seen = {}

        def forward(pixel_values):
            seen['shape'] = tuple(pixel_values.shape)
            return types.SimpleNamespace(logits=logits, pred_boxes=boxes)

        model._torch, model._device, model._model = torch, 'cpu', forward
        model._ids, model._labels = torch.tensor([2]), ['person']
        ((score, x1, y1, x2, y2, label),) = model.infer(np.zeros((H, W, 3), dtype=np.uint8))
        self.assertEqual(seen['shape'], (1, 3, 640, 640))
        self.assertAlmostEqual(score, 1 / (1 + math.exp(-3)), places=5)
        self.assertEqual([round(v, 3) for v in (x1, y1, x2, y2)], [480.0, 180.0, 800.0, 540.0])
        self.assertEqual(label, 'person')


@unittest.skipIf(torch is None, 'torch 없음')
class HostShapesTest(unittest.TestCase):
    def test_only_long_empty_stays_on_host(self):
        proxy = _HostShapes(torch)
        self.assertEqual(proxy.empty((2, 2), device='meta', dtype=torch.long).device.type, 'cpu')
        self.assertEqual(proxy.empty((2, 2), device='meta', dtype=torch.float32).device.type, 'meta')
        self.assertIs(proxy.long, torch.long)


class GraphPatchTest(unittest.TestCase):
    """CUDA 없이: 잡기가 실패해도 모델 파일의 torch가 돌아오고 즉시 실행으로 물러난다."""

    def run_forward(self, module_torch):
        seen = []

        class Boom:
            def __enter__(self):
                raise RuntimeError('capture failed')

            def __exit__(self, *a):
                return False

        cuda = types.SimpleNamespace(Stream=lambda: types.SimpleNamespace(wait_stream=lambda s: None),
                                     current_stream=lambda: types.SimpleNamespace(wait_stream=lambda s: None),
                                     stream=lambda s: contextlib.nullcontext(), CUDAGraph=object, graph=lambda g, **kw: Boom())
        fake = types.SimpleNamespace(cuda=cuda, long='long')
        module = types.ModuleType('sqa_fake_model_file')
        module.torch = fake if module_torch is None else module_torch

        class Model:
            def __call__(self, pixel_values):
                seen.append(module.torch)
                return types.SimpleNamespace(logits='l', pred_boxes='b')

        Model.__module__ = module.__name__
        model = DetectorModel(DetectorParams.from_spec(SPEC))
        model._torch, model._model = fake, Model()
        with mock.patch.dict(sys.modules, {module.__name__: module}):
            out = model._forward(types.SimpleNamespace(clone=lambda: 'x'))
        return fake, module, model, seen, out

    def test_failed_capture_restores_torch_and_falls_back(self):
        fake, module, model, seen, out = self.run_forward(None)
        self.assertIs(module.torch, fake)
        self.assertEqual(out, ('l', 'b'))
        self.assertEqual((model.graph_active, 'capture failed' in model.graph_fallback_reason), (False, True))
        self.assertIsInstance(seen[0], _HostShapes)                  # 데우는 동안은 감싼 것
        self.assertIs(seen[-1], fake)                                # 물러난 즉시 실행은 원래 것

    def test_other_torch_is_left_alone(self):
        other = object()
        _, module, _, seen, _ = self.run_forward(other)
        self.assertIs(module.torch, other)
        self.assertTrue(all(t is other for t in seen))


class ImportTest(unittest.TestCase):
    def test_import_does_not_load_torch(self):
        code = 'import sys; import agent.perception.detector; print("torch" in sys.modules, "transformers" in sys.modules)'
        out = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, timeout=60,
                             cwd=Path(__file__).resolve().parents[2], creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.assertEqual(out.stdout.strip(), 'False False', out.stderr)


if __name__ == '__main__':
    unittest.main()
