"""route_replay(미니맵 경로 따라가기 열린 고리 재생) 시험. 재생·지표는 합성 검출 열로, 프레임 읽기는 JPEG 몇 장으로 본다."""
import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.spikes import route_replay as rr
from agent.spikes.route_replay import Det, invariant_ok, load_detections, make_ticks, play_leaf, replay, route_spec, summarize
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard

T0 = 44_326_647_661_200
FRAME_MS = 100


def card_dict(route=True) -> dict:
    card = sim_card()
    card['controls']['look'] = {'units_per_degree': 20}
    card['controls']['sprint'] = {'key': 'shift'}
    card['screen'] = {'hud_rois': {'minimap': [0.85, 0.035, 0.969, 0.27]}}
    if route:
        card['perception'] = {'minimap_route': {
            'arrow': {'hsv_lo': [50, 100, 100], 'hsv_hi': [70, 255, 255], 'area_px': [10, 200]},
            'route': {'hsv_lo': [5, 100, 100], 'hsv_hi': [25, 255, 255], 'min_extent_px': 10, 'min_area_px': 20},
            'look_px': 5, 'seed_slack_px': 12}}
    return card


def make_card(route=True) -> GameCard:
    return GameCard.from_dict(card_dict(route))


def dets_from(angles, frame_ms=FRAME_MS) -> list:
    """angles의 None은 경로가 안 보이는 프레임이다."""
    return [Det(T0 + i * frame_ms * rr.MS, i + 1, a is not None, 0.0 if a is None else float(a))
            for i, a in enumerate(angles)]


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.card = make_card()

    def go(self, angles, tick_hz=10, **kw):
        return replay(dets_from(angles), self.card, tick_hz=tick_hz, **kw)

    def test_constant_angle_never_flips(self):
        got = self.go([30] * 20)
        for arm in ('leaf', 'route_slm'):
            self.assertEqual(got[arm]['flips'], 0, arm)
        self.assertEqual(got['leaf']['moves'], 20)
        self.assertEqual(got['ticks'], 20)

    def test_alternating_branches_do_not_flip_the_leaf_and_jumps_are_counted(self):
        got = self.go([(134, -73)[k % 2] for k in range(12)])
        self.assertEqual(got['leaf']['flips'], 0)
        self.assertGreater(got['leaf']['moves'], 0)
        self.assertEqual(got['leaf']['jumps'], 6)
        self.assertEqual(got['leaf']['switches'], 0)
        self.assertGreater(got['route_slm']['jumps'], 0)
        self.assertIsNone(got['route_slm']['switches'])

    def test_branch_sets_keep_the_leaf_on_one_branch_while_the_map_turns(self):
        # 12-04 실행 153728의 무늬: 지도가 5장마다 20°씩 오가고, 주 판독은 지도 회전에 따라 ㄴ자 팔(-22)과
        # 직선 위쪽(21+20)을 번갈아 고른다. 갈래 묶음을 넘기면 잎은 처음 갈래(ㄴ자 팔)를 계속 따른다.
        def wrap(a):
            return (a + 180.0) % 360.0 - 180.0
        rots = ([0] * 5 + [20] * 5) * 3
        dets_br, dets_main = [], []
        for i, r in enumerate(rots):
            arm, up, down = wrap(-22 + r), wrap(21 + r), wrap(159 + r)
            main = arm if r == 0 else up
            br = (main,) + tuple(a for a in (arm, up, down) if a != main)
            t = T0 + i * FRAME_MS * rr.MS
            dets_br.append(Det(t, i + 1, True, main, branches=br))
            dets_main.append(Det(t, i + 1, True, main))
        with_br = replay(dets_br, self.card, tick_hz=10)['leaf']
        without = replay(dets_main, self.card, tick_hz=10)['leaf']
        self.assertEqual(with_br['flips'], 0)
        self.assertEqual(with_br['switches'], 0)
        self.assertGreater(with_br['alt'], 0)
        self.assertGreater(without['switches'], 0)            # 지금 규칙만으로는 4장 연달아 나온 다른 가지로 바꾼다
        self.assertGreater(without['flips'], 0)

    def test_steering_that_changes_direction_is_counted_as_flips(self):
        got = self.go([20, 20, -20, -20, 20])                  # 따르는 가지 안의 판독이라 모두 따른다
        self.assertEqual(got['leaf']['moves'], 5)
        self.assertEqual(got['leaf']['flips'], 2)

    def test_leaf_moves_once_per_frame_even_at_twice_the_frame_rate(self):
        got = self.go([30] * 20, tick_hz=20)
        self.assertEqual(got['ticks'], 39)
        self.assertEqual(got['leaf']['max_moves_per_frame'], 1)
        self.assertEqual(got['leaf']['moves'], 20)
        self.assertEqual(got['route_slm']['max_moves_per_frame'], 2)     # 틱마다 다시 조향한다

    def test_leaf_is_halted_while_hidden_and_resumes(self):
        dets = dets_from([30] * 10 + [None] * 5 + [30] * 10)
        ticks = make_ticks(dets, 10)
        log, _ = play_leaf(ticks, self.card)
        by_tick = {}
        for t, _, intent in log:
            by_tick.setdefault(t, []).append((intent.kind, intent.key))
        self.assertEqual(sorted(by_tick[ticks[10][0]]), [('release', 'shift'), ('release', 'w')])
        for k in range(11, 15):
            self.assertNotIn(ticks[k][0], by_tick)               # 숨은 동안 아무것도 보내지 않는다
        resumed = by_tick[ticks[15][0]]
        self.assertIn(('hold', 'w'), resumed)
        self.assertIn(('move', None), resumed)
        self.assertEqual(sum(1 for _, _, i in log if i.kind == 'move'), 20)

    def test_flicker_counts_only_short_gaps_between_visible_frames(self):
        angles = [None] * 2 + [30] * 3 + [None] * 3 + [30] * 3 + [None] * 15 + [30] * 2 + [None] * 2
        got = summarize(dets_from(angles), [1.0, 2.0, 3.0])
        self.assertEqual(got['flicker'], 1)                      # 0.3초는 깜박임, 1.5초와 처음·끝의 숨음은 아니다
        self.assertEqual(got['frames'], len(angles))
        self.assertAlmostEqual(got['visible_ratio'], 8 / len(angles), places=3)
        self.assertEqual(got['detect_ms'], {'p50': 2.0, 'p95': 2.9, 'max': 3.0})

    def test_angle_zero_is_judgeable_after_walking_starts(self):
        got = self.go([0] * 20)
        for arm in ('leaf', 'route_slm'):
            self.assertEqual(got[arm]['moves'], 0, arm)
            self.assertEqual(got[arm]['judgeable_ratio'], 1.0, arm)
            self.assertEqual(got[arm]['longest_unjudgeable_s'], 0.0, arm)

    def test_steering_every_frame_is_never_judgeable(self):
        got = self.go([30] * 20)
        for arm in ('leaf', 'route_slm'):
            self.assertEqual(got[arm]['judgeable_ratio'], 0.0, arm)
            self.assertAlmostEqual(got[arm]['longest_unjudgeable_s'], 2.0, places=3)

    def test_judgeable_returns_400_ms_after_the_last_move(self):
        got = self.go([30] + [0] * 10)                           # 움직임은 첫 틱에만 있다. 400 ms 뒤 틱부터 판정 가능
        for arm in ('leaf', 'route_slm'):
            self.assertAlmostEqual(got[arm]['judgeable_ratio'], 7 / 11, places=3)
            self.assertAlmostEqual(got[arm]['longest_unjudgeable_s'], 0.4, places=3)

    def test_hidden_route_is_unjudgeable_after_the_lease_ends(self):
        got = self.go([0] * 5 + [None] * 10)
        self.assertAlmostEqual(got['leaf']['judgeable_ratio'], 5 / 15, places=3)
        self.assertAlmostEqual(got['leaf']['longest_unjudgeable_s'], 1.0, places=3)

    def test_obs_lag_uses_an_older_frame_and_drops_ticks_before_the_first_one(self):
        dets = dets_from([0] * 10)
        ticks = make_ticks(dets, 10, obs_lag_ms=250)
        self.assertEqual(len(ticks), 7)                          # 0, 100, 200 ms 틱은 250 ms 전 프레임이 없어 뺀다
        self.assertEqual(ticks[0][1].frame_id, 1)                # 300 ms 틱이 0 ms 프레임을 본다
        self.assertEqual(ticks[-1][1].frame_id, 7)

    def test_output_keys(self):
        got = self.go([30] * 5)
        self.assertEqual(set(got), {'tick_hz', 'ticks', 'leaf', 'route_slm'})
        keys = {'moves', 'flips', 'max_moves_per_frame', 'jumps', 'switches', 'judgeable_ratio', 'longest_unjudgeable_s'}
        self.assertTrue(keys <= set(got['leaf']), keys - set(got['leaf']))
        self.assertTrue(keys <= set(got['route_slm']), keys - set(got['route_slm']))
        self.assertIn('alt', got['leaf'])
        self.assertEqual(set(summarize(dets_from([30]), [1.0])), {'frames', 'visible_ratio', 'flicker', 'detect_ms'})
        json.dumps(got)                                          # JSON으로 쓸 수 있다

    def test_invariant(self):
        self.assertTrue(invariant_ok([{'leaf': {'max_moves_per_frame': 1}}, {'leaf': {'max_moves_per_frame': 0}}]))
        self.assertFalse(invariant_ok([{'leaf': {'max_moves_per_frame': 1}}, {'leaf': {'max_moves_per_frame': 2}}]))


class SessionTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.session = self.root / 'session'
        (self.session / 'frames').mkdir(parents=True)
        (self.session / 'timeline.jsonl').write_text(
            json.dumps({'kind': 'session_start', 't_ns': T0, 'data': {}}) + '\n', encoding='utf-8')
        for i in range(3):
            img = np.zeros((200, 400, 3), np.uint8)
            img[30:35, 360:365] = (0, 255, 0)                    # 화살표
            img[8:28, 361:364] = (255, 128, 0)                   # 경로
            Image.fromarray(img).save(self.session / 'frames' / f'{T0 + i * FRAME_MS * rr.MS:019d}_{i + 1}.jpg')
        self.card_path = self.root / 'gamecard.json'
        self.card_path.write_text(json.dumps(card_dict()), encoding='utf-8')

    def test_reads_jpeg_frames_in_time_order(self):
        spec = route_spec(GameCard.load(self.card_path))
        dets, detect_ms = load_detections(self.session, spec)
        self.assertEqual([d.frame_id for d in dets], [1, 2, 3])
        self.assertEqual([d.t_ns for d in dets], [T0 + i * FRAME_MS * rr.MS for i in range(3)])
        self.assertEqual(len(detect_ms), 3)
        self.assertEqual(dets[0].thumb.shape, (18, 32))
        self.assertEqual(len(load_detections(self.session, spec, limit=2)[0]), 2)
        self.assertEqual(dets[0].branches, ())                   # 카드에 branch_ring_px가 없으면 갈래를 내지 않는다

    def test_branch_ring_stores_the_branch_angles(self):
        data = card_dict()
        data['perception']['minimap_route']['branch_ring_px'] = 12
        dets, _ = load_detections(self.session, route_spec(GameCard.from_dict(data)))
        self.assertTrue(dets[0].visible)
        self.assertGreaterEqual(len(dets[0].branches), 1)
        self.assertEqual(dets[0].branches[0], dets[0].angle)

    def test_run_goes_through_with_several_tick_rates(self):
        got = rr.run(self.session, self.card_path, [7, 10, 20], 0.0, None)
        self.assertEqual(got['frames'], 3)
        self.assertEqual([r['tick_hz'] for r in got['runs']], [7, 10, 20])
        self.assertTrue(got['invariant_ok'])
        self.assertEqual(rr.run(self.session, self.card_path, [10], 0.0, 1)['frames'], 1)

    def test_main_writes_the_result_file(self):
        out = self.root / 'result.json'
        with contextlib.redirect_stdout(io.StringIO()) as stdout:
            code = rr.main(['--session', str(self.session), '--card', str(self.card_path),
                            '--tick-hz', '7', '--tick-hz', '20', '--out', str(out)])
        self.assertEqual(code, 0)
        data = json.loads(out.read_text(encoding='utf-8'))
        self.assertEqual([r['tick_hz'] for r in data['runs']], [7, 20])
        self.assertIn('invariant_ok', stdout.getvalue())

    def test_without_out_no_file_is_written(self):
        before = sorted(p.name for p in self.root.iterdir())
        with contextlib.redirect_stdout(io.StringIO()):
            rr.main(['--session', str(self.session), '--card', str(self.card_path)])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), before)


class CardWithoutRouteTest(unittest.TestCase):
    def test_route_spec_requires_the_section(self):
        with self.assertRaisesRegex(ValueError, 'minimap_route'):
            route_spec(make_card(route=False))

    def test_replay_requires_the_section(self):
        with self.assertRaisesRegex(ValueError, 'minimap_route'):
            replay(dets_from([30]), make_card(route=False), tick_hz=10)

    def test_main_ends_with_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            card_path = Path(tmp) / 'gamecard.json'
            card_path.write_text(json.dumps(card_dict(route=False)), encoding='utf-8')
            with contextlib.redirect_stderr(io.StringIO()) as stderr:
                code = rr.main(['--session', str(Path(tmp) / 'none'), '--card', str(card_path)])
        self.assertEqual(code, 2)
        self.assertIn('minimap_route', stderr.getvalue())


if __name__ == '__main__':
    unittest.main()
