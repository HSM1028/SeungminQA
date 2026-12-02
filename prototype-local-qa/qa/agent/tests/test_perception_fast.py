"""perception.fast 단위 시험. 가짜 시계와 가짜 프레임 소스로 스레드 없이 step()을 부른다."""
import json
import unittest

import numpy as np

from agent.contracts import Frame, Observation, UNKNOWN_STATE
from agent.perception.fast import FastPerception

H, W = 180, 320


def solid(v):
    return np.full((H, W, 3), v, dtype=np.uint8)


class FakeClock:
    def __init__(self):
        self.now_ms = 0

    def __call__(self):
        return int(self.now_ms * 1_000_000)


class FakeSource:
    def __init__(self):
        self.frame = None

    def put(self, frame_id, image, t_ns=0):
        self.frame = Frame(frame_id, t_ns, image)

    def latest(self):
        return self.frame


class FixedClassifier:
    def __init__(self, state='gameplay', conf=0.9):
        self.answer = (state, conf)
        self.calls = []

    def predict(self, image, signals):
        self.calls.append(dict(signals))
        return self.answer


class FlakyClassifier:
    """처음 n번은 예외를 던진다."""
    def __init__(self, failures):
        self.failures = failures

    def predict(self, image, signals):
        if self.failures > 0:
            self.failures -= 1
            raise RuntimeError('분류기 고장')
        return 'gameplay', 0.8


class Rig:
    def __init__(self, classifier=None, **kw):
        self.clock = FakeClock()
        self.source = FakeSource()
        self.observations = []
        self.events = []
        self.fp = FastPerception(
            self.source, classifier or FixedClassifier(), self.observations.append,
            clock=self.clock, emit=lambda src, kind, data: self.events.append((src, kind, data)), **kw)

    def feed(self, frame_id, value=100, t_ms=None):
        if t_ms is not None:
            self.clock.now_ms = t_ms
        self.source.put(frame_id, solid(value), t_ns=self.clock())
        return self.fp.step()


class NewFrameTest(unittest.TestCase):
    def test_no_frame_returns_none(self):
        rig = Rig()
        self.assertIsNone(rig.fp.step())
        self.assertEqual(rig.observations, [])
        self.assertEqual(rig.fp.stats()['processed'], 0)

    def test_observes_only_new_frames(self):
        rig = Rig()
        obs = rig.feed(1)
        self.assertIsInstance(obs, Observation)
        self.assertEqual(obs.frame_id, 1)
        self.assertIsNone(rig.fp.step())       # 같은 frame_id
        self.assertIsNone(rig.fp.step())
        self.assertEqual(len(rig.observations), 1)
        self.assertIsNotNone(rig.feed(2))
        self.assertEqual([o.frame_id for o in rig.observations], [1, 2])
        self.assertEqual(rig.fp.stats()['processed'], 2)

    def test_callback_receives_returned_observation(self):
        rig = Rig(FixedClassifier('menu', 0.7))
        obs = rig.feed(5)
        self.assertIs(rig.observations[0], obs)
        self.assertEqual((obs.state, obs.confidence), ('menu', 0.7))

    def test_observation_uses_frame_time(self):
        rig = Rig()
        rig.clock.now_ms = 50
        rig.source.put(1, solid(10), t_ns=12345)
        self.assertEqual(rig.fp.step().t_ns, 12345)

    def test_signals_content(self):
        rig = Rig()
        first = rig.feed(1, value=0)
        self.assertEqual(set(first.signals), {'motion', 'dark', 'letterbox', 'place', 'flow_x', 'flow_y'})
        self.assertEqual(first.signals['motion'], 0.0)       # 이전 프레임이 없다
        self.assertAlmostEqual(first.signals['dark'], 1.0, places=5)
        second = rig.feed(2, value=255)
        self.assertAlmostEqual(second.signals['motion'], 1.0, places=5)
        self.assertAlmostEqual(second.signals['dark'], 0.0, places=5)
        self.assertEqual(len(second.signals['place']), 16)

    def test_classifier_gets_signals(self):
        clf = FixedClassifier()
        rig = Rig(clf)
        rig.feed(1)
        self.assertIn('motion', clf.calls[0])

    def test_confidence_is_clamped(self):
        self.assertEqual(Rig(FixedClassifier('a', 1.7)).feed(1).confidence, 1.0)
        self.assertEqual(Rig(FixedClassifier('a', -0.2)).feed(1).confidence, 0.0)


class EventSamplingTest(unittest.TestCase):
    def test_observation_events_are_sampled(self):
        rig = Rig(event_hz=2)
        for i in range(11):                      # 0..1000 ms, 100 ms 간격
            rig.feed(i, t_ms=i * 100)
        self.assertEqual(len(rig.observations), 11)
        self.assertEqual(len(rig.events), 3)     # 0, 500, 1000 ms
        src, kind, data = rig.events[0]
        self.assertEqual((src, kind), ('perception', 'observation'))
        self.assertEqual(set(data), {'frame_id', 'state', 'confidence', 'signals'})
        self.assertEqual([e[2]['frame_id'] for e in rig.events], [0, 5, 10])

    def test_event_hz_zero_emits_nothing(self):
        rig = Rig(event_hz=0)
        rig.feed(1)
        self.assertEqual(rig.events, [])
        self.assertEqual(len(rig.observations), 1)

    def test_event_data_is_json(self):
        rig = Rig()
        rig.feed(1)
        json.dumps(rig.events[0][2])


class RobustnessTest(unittest.TestCase):
    def test_classifier_exception_does_not_stop_perception(self):
        rig = Rig(FlakyClassifier(1))
        self.assertIsNone(rig.feed(1))           # 실패한 프레임은 관측이 없다
        self.assertEqual(rig.fp.stats()['errors'], 1)
        self.assertIn('분류기 고장', rig.fp.stats()['last_error'])
        self.assertIsNotNone(rig.feed(2))
        self.assertEqual(len(rig.observations), 1)
        self.assertEqual(rig.fp.stats()['processed'], 1)
        self.assertEqual(rig.fp.stats()['errors'], 1)

    def test_failed_frame_is_not_retried(self):
        rig = Rig(FlakyClassifier(1))
        rig.feed(1)
        self.assertIsNone(rig.fp.step())
        self.assertEqual(rig.fp.stats()['errors'], 1)

    def test_callback_exception_is_counted(self):
        calls = []

        def bad(obs):
            calls.append(obs)
            raise RuntimeError('콜백 고장')

        clock, source = FakeClock(), FakeSource()
        fp = FastPerception(source, FixedClassifier(), bad, clock=clock)
        source.put(1, solid(10))
        self.assertIsNotNone(fp.step())
        source.put(2, solid(10))
        self.assertIsNotNone(fp.step())
        self.assertEqual(len(calls), 2)
        self.assertEqual(fp.stats()['errors'], 2)

    def test_source_exception_is_counted(self):
        class Broken:
            def latest(self):
                raise OSError('캡처 고장')

        fp = FastPerception(Broken(), FixedClassifier(), lambda o: None, clock=FakeClock())
        self.assertIsNone(fp.step())
        self.assertEqual(fp.stats()['errors'], 1)

    def test_bad_image_is_counted(self):
        rig = Rig()
        rig.source.put(1, None)
        self.assertIsNone(rig.fp.step())
        self.assertEqual(rig.fp.stats()['errors'], 1)
        self.assertIsNotNone(rig.feed(2))

    def test_emit_exception_does_not_lose_observation(self):
        clock, source, got = FakeClock(), FakeSource(), []

        def bad_emit(src, kind, data):
            raise RuntimeError('타임라인 고장')

        fp = FastPerception(source, FixedClassifier(), got.append, clock=clock, emit=bad_emit)
        source.put(1, solid(10))
        self.assertIsNotNone(fp.step())
        self.assertEqual(len(got), 1)
        self.assertEqual(fp.stats()['errors'], 1)


class ExtraSignalsTest(unittest.TestCase):
    def test_extra_signals_are_merged_and_json_safe(self):
        def hud(image):
            return {'route_bearing': np.float32(12.5), 'route_remaining': np.float64(0.25),
                    'arrow': np.bool_(True), 'count': np.int64(3), 'vec': np.array([1, 2]),
                    'prompt': 'E'}

        rig = Rig(extra_signals=[hud])
        obs = rig.feed(1)
        self.assertEqual(obs.signals['route_bearing'], 12.5)
        self.assertEqual(obs.signals['prompt'], 'E')
        for v in obs.signals.values():
            self.assertNotIsInstance(v, (np.generic, np.ndarray))
        self.assertIs(type(obs.signals['arrow']), bool)
        json.dumps(obs.signals)
        json.dumps(rig.events[0][2])

    def test_core_signals_are_plain_python(self):
        obs = Rig().feed(1)
        for key in ('motion', 'dark', 'flow_x', 'flow_y'):
            self.assertIs(type(obs.signals[key]), float)
        self.assertIs(type(obs.signals['letterbox']), bool)
        self.assertIs(type(obs.signals['place']), str)
        json.dumps(obs.signals)

    def test_extra_exception_is_counted_and_skipped(self):
        def broken(image):
            raise ValueError('HUD 판독 실패')

        rig = Rig(extra_signals=[broken, lambda image: {'ok': 1}])
        obs = rig.feed(1)
        self.assertIsNotNone(obs)
        self.assertEqual(obs.signals['ok'], 1)
        self.assertEqual(rig.fp.stats()['errors'], 1)


class StatsTest(unittest.TestCase):
    def test_stats_shape(self):
        rig = Rig()
        for i in range(5):
            rig.feed(i)
        st = rig.fp.stats()
        self.assertEqual(st['processed'], 5)
        self.assertEqual(st['errors'], 0)
        for stage in ('grab', 'signals', 'classify', 'publish', 'total'):
            self.assertEqual(st['stages'][stage]['n'], 5)
            self.assertLessEqual(st['stages'][stage]['p50_ms'], st['stages'][stage]['p95_ms'])

    def test_stage_times_use_injected_clock(self):
        ticks = iter(range(0, 10_000_000_000, 2_000_000))  # 호출마다 2 ms
        source = FakeSource()
        fp = FastPerception(source, FixedClassifier(), lambda o: None, clock=lambda: next(ticks))
        for i in range(3):
            source.put(i, solid(10))
            fp.step()
        st = fp.stats()['stages']
        self.assertAlmostEqual(st['signals']['p50_ms'], 2.0)
        self.assertAlmostEqual(st['classify']['p50_ms'], 2.0)
        self.assertAlmostEqual(st['total']['p50_ms'], 8.0)  # step마다 시계를 5번 읽는다

    def test_empty_stats(self):
        st = Rig().fp.stats()
        self.assertEqual(st['processed'], 0)
        self.assertEqual(st['stages']['total'], {'n': 0, 'p50_ms': 0.0, 'p95_ms': 0.0})


class SetupTest(unittest.TestCase):
    def test_hz_must_be_positive(self):
        with self.assertRaises(ValueError):
            FastPerception(FakeSource(), FixedClassifier(), lambda o: None, hz=0)

    def test_unknown_state_passes_through(self):
        rig = Rig(FixedClassifier(UNKNOWN_STATE, 0.0))
        self.assertEqual(rig.feed(1).state, UNKNOWN_STATE)


class SelfMotionTest(unittest.TestCase):
    """motion_roi가 있을 때만 self_motion을 낸다. 없으면 신호 집합이 예전과 같다."""
    OLD_KEYS = {'motion', 'dark', 'letterbox', 'place', 'flow_x', 'flow_y'}
    ROI = {'exclude': [[0.8, 0.0, 1.0, 0.3]], 'include': [0.0, 0.0, 1.0, 1.0], 'stat': 'mean'}

    def feed_img(self, rig, frame_id, image):
        rig.source.put(frame_id, image, t_ns=rig.clock())
        return rig.fp.step()

    def scene(self, seed):
        base = np.random.default_rng(7).integers(0, 255, (18, 32, 3), dtype=np.uint8)
        img = np.repeat(np.repeat(base, 10, axis=0), 10, axis=1).copy()      # 180x320
        img[0:54, 256:320] = 40 if seed == 1 else 220                        # HUD 구석
        return img

    def test_without_motion_roi_signal_keys_are_the_old_ones(self):
        rig = Rig()
        for i, v in enumerate((0, 255, 10)):
            self.assertEqual(set(rig.feed(i + 1, value=v).signals), self.OLD_KEYS)
        rig = Rig(motion_roi=None)
        self.assertEqual(set(rig.feed(1).signals), self.OLD_KEYS)

    def test_signals_are_unchanged_by_motion_roi_except_the_new_key(self):
        a, b = Rig(), Rig(motion_roi=self.ROI)
        for i, v in enumerate((0, 255, 40)):
            old, new = a.feed(i + 1, value=v).signals, b.feed(i + 1, value=v).signals
            self.assertIn('self_motion', new)
            self.assertEqual({k: x for k, x in new.items() if k != 'self_motion'}, old)

    def test_first_frame_is_zero_then_follows_scene(self):
        rig = Rig(motion_roi=self.ROI)
        self.assertEqual(rig.feed(1, value=0).signals['self_motion'], 0.0)
        self.assertAlmostEqual(rig.feed(2, value=255).signals['self_motion'], 1.0, places=5)
        self.assertEqual(rig.feed(3, value=255).signals['self_motion'], 0.0)

    def test_hud_change_moves_motion_but_not_self_motion(self):
        rig = Rig(motion_roi=self.ROI)
        first = self.feed_img(rig, 1, self.scene(1))
        second = self.feed_img(rig, 2, self.scene(2))
        self.assertEqual(second.signals['self_motion'], 0.0)
        self.assertGreater(second.signals['motion'], 0.02)
        self.assertEqual(first.signals['self_motion'], 0.0)

    def test_stat_median_is_used(self):
        roi = dict(self.ROI, stat='median')
        rig = Rig(motion_roi=roi)
        small = np.full((H, W, 3), 100, dtype=np.uint8)
        moved = small.copy()
        moved[:20, :40] = 255                     # 화면의 아주 작은 조각만 바뀐다
        self.feed_img(rig, 1, small)
        self.assertEqual(self.feed_img(rig, 2, moved).signals['self_motion'], 0.0)
        rig2 = Rig(motion_roi=self.ROI)
        self.feed_img(rig2, 1, small)
        self.assertGreater(self.feed_img(rig2, 2, moved).signals['self_motion'], 0.0)

    def test_no_cell_left_omits_the_signal(self):
        roi = {'exclude': [[0.0, 0.0, 1.0, 1.0]], 'include': [0.0, 0.0, 1.0, 1.0], 'stat': 'mean'}
        rig = Rig(motion_roi=roi)
        self.assertEqual(set(rig.feed(1).signals), self.OLD_KEYS)
        self.assertEqual(set(rig.feed(2, value=255).signals), self.OLD_KEYS)

    def test_classifier_and_json_see_self_motion(self):
        clf = FixedClassifier()
        rig = Rig(clf, motion_roi=self.ROI)
        rig.feed(1)
        self.assertIn('self_motion', clf.calls[0])
        json.dumps(dict(rig.observations[0].signals))

    def test_extra_signals_may_override_self_motion(self):
        rig = Rig(motion_roi=self.ROI, extra_signals=[lambda image: {'self_motion': 0.5}])
        self.assertEqual(rig.feed(1).signals['self_motion'], 0.5)

    def test_motion_roi_with_defaults_only_exclude(self):
        rig = Rig(motion_roi={'exclude': [[0.8, 0.0, 1.0, 0.3]]})
        self.assertEqual(rig.feed(1).signals['self_motion'], 0.0)


if __name__ == '__main__':
    unittest.main()
