"""실행 사이 일시정지 Esc 조건(agent.spikes.esc_once) 시험. 실게임·카드 분류기 없이 가짜 표본·합성 프레임으로 본다."""
import unittest
from pathlib import Path

import numpy as np

from agent.spikes import esc_once as E

HWND = 77
FIXTURE = Path(__file__).resolve().parent / 'fixtures' / 'esc_banner_hostile_faint.png'


def sample(t=0.0, **kw):
    out = {'t': t, 'state': 'gameplay', 'state_class': 'gameplay', 'banner': 'hostile', 'red': 0.12, 'cyan': 0.009,
           'signals': {'hit_direction_deg': None, 'enemy_seen': False, 'enemy_chevron': False, 'enemy_cover': False,
                       'reticle_state': 'cyan'}}
    signals = kw.pop('signals', {})
    out.update(kw)
    out['signals'] = {**out['signals'], **signals}
    return out


class FakeClock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


class FakeBackend:
    def __init__(self, foreground=HWND):
        self.foreground = foreground
        self.keys = []

    def foreground_hwnd(self):
        return self.foreground

    def key(self, scan, down, extended):
        self.keys.append((scan, down))


class FakeReader:
    """n번째 표본(0부터)에 overrides[n]을 덮어쓴다."""

    def __init__(self, overrides=None, delay=0.0, clock=None, **base):
        self.overrides, self.base, self.n = overrides or {}, base, 0
        self.delay, self.clock = delay, clock

    def read(self, img, t):
        kw = {**self.base, **self.overrides.get(self.n, {})}
        self.n += 1
        if self.clock:
            self.clock.sleep(self.delay)
        return sample(t, **kw)


def press(reader=None, backend=None, clock=None, grab=lambda: object()):
    clock = clock or FakeClock()
    backend = backend or FakeBackend()
    reader = reader or FakeReader()
    sent = E.run(grab, reader, backend, HWND, clock=clock, sleep=clock.sleep, out=lambda *_: None)
    return sent, backend.keys, reader, clock


PRESSED = [(0x01, True), (0x01, False)]
PLAIN = {'banner': None, 'red': 0.0, 'cyan': 0.03}


class PlainGameplayTest(unittest.TestCase):
    def test_cyan_minimap_presses_at_once(self):
        sent, keys, reader, _ = press(FakeReader(**PLAIN))
        self.assertTrue(sent)
        self.assertEqual(keys, PRESSED)
        self.assertEqual(reader.n, 1)

    def test_combat_banner_never_presses(self):
        sent, keys, reader, _ = press(FakeReader(banner='combat', red=0.16))
        self.assertFalse(sent)
        self.assertEqual(keys, [])
        self.assertEqual(reader.n, 1)

    def test_unread_red_minimap_never_presses(self):
        self.assertEqual(press(FakeReader(banner=None))[1], [])

    def test_death_or_pause_screen_without_colours_never_presses(self):
        self.assertEqual(press(FakeReader(banner=None, red=0.0, cyan=0.0))[1], [])

    def test_stale_frame_never_presses(self):
        clock = FakeClock()
        self.assertEqual(press(FakeReader(delay=1.5, clock=clock, **PLAIN), clock=clock)[1], [])

    def test_lost_foreground_never_presses(self):
        self.assertEqual(press(FakeReader(**PLAIN), backend=FakeBackend(foreground=1))[1], [])

    def test_no_capture_never_presses(self):
        self.assertEqual(press(grab=lambda: None)[1], [])


class HostileExceptionTest(unittest.TestCase):
    def test_quiet_hostile_area_presses_after_three_seconds(self):
        sent, keys, reader, clock = press()
        self.assertTrue(sent)
        self.assertEqual(keys, PRESSED)
        self.assertGreaterEqual(reader.n, E.MIN_SAMPLES)
        self.assertGreaterEqual(clock.t, E.WINDOW_S)

    def test_each_threat_in_the_window_blocks(self):
        for signals in ({'hit_direction_deg': -30.0}, {'enemy_seen': True}, {'enemy_cover': True},
                        {'enemy_chevron': True}, {'reticle_state': 'red'}):
            for n in (0, 5, 14):
                with self.subTest(signals=signals, n=n):
                    self.assertEqual(press(FakeReader({n: {'signals': signals}}))[1], [])

    def test_banner_change_or_unread_blocks(self):
        for banner in ('combat', None):
            with self.subTest(banner=banner):
                self.assertEqual(press(FakeReader({6: {'banner': banner}}))[1], [])

    def test_non_gameplay_frame_blocks(self):
        for state_class in ('pause_menu', 'death', None):
            with self.subTest(state_class=state_class):
                self.assertEqual(press(FakeReader({4: {'state_class': state_class}}))[1], [])

    def test_slow_last_frame_blocks(self):
        clock = FakeClock()
        self.assertEqual(press(FakeReader(delay=1.5, clock=clock), clock=clock)[1], [])

    def test_short_window_is_not_enough(self):
        samples = [sample(t * 0.1) for t in range(20)]
        self.assertFalse(E.hostile_exception(samples)[0])
        self.assertFalse(E.hostile_exception([sample(0.0), sample(4.0)])[0])
        self.assertTrue(E.hostile_exception([sample(t * 0.4) for t in range(9)])[0])


# 못 읽은 HOSTILE 띠: 원뿔 없는 템플릿으로도 COMBAT 점수와의 차가 BANNER_MARGIN에 못 미치는 프레임이 이어진다.
DIM = {'banner': None, 'scores': {'hostile': 0.76, 'combat': 0.59}, 'signals': {'combat': False, 'combat_frac': 0.43}}


def dim_at(*ns, **kw):
    signals = {**DIM['signals'], **kw.pop('signals', {})}
    return {n: {**DIM, **kw, 'signals': signals} for n in ns}


class FaintHostileBannerTest(unittest.TestCase):
    def test_faint_phase_in_a_quiet_hostile_area_still_presses(self):
        sent, keys, _, _ = press(FakeReader(dim_at(*range(0, 8))))
        self.assertTrue(sent)
        self.assertEqual(keys, PRESSED)

    def test_faint_window_end_waits_for_a_clear_read(self):
        sent, keys, reader, clock = press(FakeReader(dim_at(*range(9, 24))))
        self.assertEqual(keys, PRESSED)
        self.assertEqual(reader.n, 25)
        self.assertGreater(clock.t, E.WINDOW_S)

    def test_banner_that_stays_faint_after_clear_reads_never_presses(self):
        self.assertEqual(press(FakeReader(dim_at(*range(9, 200))))[1], [])
        self.assertFalse(E.hostile_exception([sample(t * 0.4) for t in range(9)] + [sample(3.6, **DIM)])[0])

    def test_faint_only_window_never_presses(self):
        self.assertEqual(press(FakeReader(dim_at(*range(200))))[1], [])

    def test_too_few_clear_hostile_reads_never_presses(self):
        self.assertEqual(press(FakeReader(dim_at(*[n for n in range(200) if n not in (8, 20)])))[1], [])

    def test_three_clear_hostile_reads_are_enough(self):
        self.assertEqual(press(FakeReader(dim_at(*[n for n in range(200) if n not in (7, 8, 20)])))[1], PRESSED)

    def test_doubtful_faint_frame_blocks(self):
        for kw in ({'signals': {'combat': True}}, {'signals': {'combat': None}}, {'signals': {'combat_frac': 0.74}},
                   {'signals': {'combat_frac': 0.62}}, {'signals': {'combat_frac': 0.2}},
                   {'scores': {'hostile': 0.50, 'combat': 0.30}}, {'scores': {'hostile': 0.60, 'combat': 0.61}},
                   {'scores': {'hostile': 0.70, 'combat': 0.61}}, {'signals': {'combat_frac': 0.3}},
                   {'signals': {'hit_direction_deg': 40.0}}, {'signals': {'enemy_seen': True}},
                   {'state_class': 'death'}, {'banner': 'combat'}):
            for n in (0, 5):
                with self.subTest(kw=kw, n=n):
                    self.assertEqual(press(FakeReader(dim_at(n, **dict(kw))))[1], [])

    def test_combat_signal_blocks_even_with_a_clear_hostile_read(self):
        for n in (0, 5):
            self.assertEqual(press(FakeReader({n: {'signals': {'combat': True}}}))[1], [])

    def test_limits_match_the_card_banner(self):
        from agent.world.gamecard import GameCard
        spec = GameCard.load(E.TEMPLATE_DIR.parent / 'gamecard.json').combat_hud()
        self.assertEqual(E.DIM_MIN, spec['banner']['match_min'])
        self.assertEqual(E.DIM_MARGIN, spec['banner']['margin'])
        self.assertEqual(E.BAND_MAX, spec['banner']['hostile_max_frac'])
        self.assertEqual(E.BAND_MIN, spec['checks'][0]['gt'])


class BannerTemplateTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.templates = E.load_templates()

    def frame(self, kind=None, dx=0, dy=0):
        img = np.full((720, 1280, 3), 20, np.uint8)
        img[168:196, 1090:1234] = (200, 60, 60)
        if kind:
            t = self.templates[kind]
            img[175 + dy:175 + dy + t.shape[0], 1130 + dx:1130 + dx + t.shape[1]] = t[:, :, None]
        return img

    def test_each_banner_is_told_apart_even_when_shifted(self):
        for kind in ('hostile', 'combat'):
            for dx, dy in ((0, 0), (-6, -3), (5, 3)):
                with self.subTest(kind=kind, dx=dx, dy=dy):
                    self.assertEqual(E.banner_kind(E.banner_scores(self.frame(kind, dx, dy), self.templates), 0.5, 0.62), kind)

    def test_blank_banner_is_unread(self):
        self.assertIsNone(E.banner_kind(E.banner_scores(self.frame(), self.templates), 0.5, 0.62))
        self.assertIsNone(E.banner_kind(E.banner_scores(np.zeros((720, 1280, 3), np.uint8), self.templates), 0.5, 0.62))

    def test_clean_hostile_template_alone_reads_hostile(self):
        t = E.cv2.imdecode(np.fromfile(str(E.TEMPLATE_DIR / E.EXTRA_HOSTILE), np.uint8), E.cv2.IMREAD_GRAYSCALE)
        img = self.frame()
        img[175:175 + t.shape[0], 1130:1130 + t.shape[1]] = t[:, :, None]
        self.assertEqual(E.banner_kind(E.banner_scores(img, self.templates), 0.5, 0.62), 'hostile')

    def test_combat_strong_banner_colour_is_never_hostile(self):
        self.assertEqual(E.banner_kind({'hostile': 0.9, 'combat': 0.3}, 0.50, 0.62), 'hostile')
        self.assertIsNone(E.banner_kind({'hostile': 0.9, 'combat': 0.3}, 0.62, 0.62))
        self.assertEqual(E.banner_kind({'hostile': 0.3, 'combat': 0.9}, 0.74, 0.62), 'combat')

    def test_close_scores_are_unread(self):
        self.assertIsNone(E.banner_kind({'hostile': 0.75, 'combat': 0.65}, 0.5, 0.62))
        self.assertIsNone(E.banner_kind({'hostile': 0.65, 'combat': 0.2}, 0.5, 0.62))


class ReaderTest(unittest.TestCase):
    def test_real_faint_hostile_band_is_unread_but_allowed(self):
        # 세션 20261206-055359 frame 8920의 띠 영역(1280x720 기준 BANNER_SEARCH).
        crop = E.cv2.imdecode(np.fromfile(str(FIXTURE), np.uint8), E.cv2.IMREAD_COLOR)[:, :, ::-1]
        img = np.zeros((720, 1280, 3), np.uint8)
        x0, y0, x1, y1 = E.BANNER_SEARCH
        img[y0:y1, x0:x1] = crop
        out = E.Reader().read(img, 0.0)
        self.assertIsNone(out['banner'])
        self.assertEqual(E.hostile_banner(out), 'dim')

    def test_combat_strong_red_band_is_not_read_as_hostile(self):
        t = E.load_templates()['hostile'].astype(float)
        img = np.zeros((720, 1280, 3), np.uint8)
        img[160:204, 1080:1250] = (180, 20, 20)
        red = np.stack([150 + t * 105 / 255, t * 0.2, t * 0.2], axis=-1).astype(np.uint8)
        img[175:175 + t.shape[0], 1130:1130 + t.shape[1]] = red
        out = E.Reader().read(img, 0.0)
        self.assertGreaterEqual(out['scores']['hostile'], E.BANNER_MIN)
        self.assertGreaterEqual(out['banner_frac'], E.BAND_MAX)
        self.assertIsNone(out['banner'])
        self.assertIsNone(E.hostile_banner(out))

    def test_card_reader_builds_a_sample_from_a_black_frame(self):
        out = E.Reader().read(np.zeros((720, 1280, 3), np.uint8), 1.0)
        self.assertEqual(out['t'], 1.0)
        self.assertIsNone(out['banner'])
        self.assertEqual(out['banner_frac'], 0.0)
        self.assertIn('hit_direction_deg', out['signals'])
        for name in E.THREAT_FLAGS + ('reticle_state', 'combat', 'combat_frac'):
            self.assertIn(name, out['signals'])


if __name__ == '__main__':
    unittest.main()
