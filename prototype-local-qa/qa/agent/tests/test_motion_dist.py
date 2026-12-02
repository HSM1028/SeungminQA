"""spikes/motion_dist의 순수 함수와 합성 세션 시험."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.spikes import motion_dist as md
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard

MS = 1_000_000


def sent(t_ms, key=None, down=None, dx=0, proc_ms=None):
    data = {'key': key, 'down': down, 'dx': dx, 'dy': 0, 'tag': ''}
    if proc_ms is not None:
        data['proc_ns'] = int(proc_ms * MS)
    return {'t_ns': int(t_ms * MS), 'src': 'input', 'kind': 'input_sent', 'session': 's', 'data': data}


def belief(t_ms, cls):
    return {'t_ns': int(t_ms * MS), 'src': 'world', 'kind': 'belief_change', 'session': 's',
            'data': {'from': 'a', 'to': 'b', 'state_class': cls, 'version': 1, 'confidence': 1.0}}


class IntervalsTest(unittest.TestCase):
    def test_down_up_pairs_and_open_key(self):
        evs = [sent(100, 'w', True), sent(300, 'w', False), sent(400, 'a', True), sent(900, 'x', True),
               belief(1000, 'gameplay')]
        held = md.key_intervals(evs, ['w', 'a'])
        self.assertEqual(held['w'], [(100 * MS, 300 * MS)])
        self.assertEqual(held['a'], [(400 * MS, 1000 * MS)])        # 안 떼어짐 → 마지막 사건에서 닫음
        self.assertNotIn('x', held)

    def test_proc_ns_is_preferred(self):
        held = md.key_intervals([sent(100, 'w', True, proc_ms=95), sent(300, 'w', False, proc_ms=290)], ['w'])
        self.assertEqual(held['w'], [(95 * MS, 290 * MS)])

    def test_parent_release_closes_the_key(self):
        released = {'t_ns': 500 * MS, 'src': 'input', 'kind': 'input_released', 'session': 's',
                    'data': {'keys': ['w'], 'reason': 'parent'}}
        evs = [sent(100, 'w', True), released, belief(9000, 'gameplay')]
        self.assertEqual(md.key_intervals(evs, ['w'])['w'], [(100 * MS, 500 * MS)])

    def test_merge_spans(self):
        held = {'w': [(1, 5), (10, 12)], 'a': [(4, 8)], 'd': []}
        self.assertEqual(md.merge_spans(held), [(1, 8), (10, 12)])

    def test_look_times(self):
        evs = [sent(100, None, None, dx=5), sent(200, 'w', True), sent(50, None, None, dx=0), sent(30, None, None, dx=-3)]
        self.assertEqual(md.look_times(evs), [30 * MS, 100 * MS])


class LabelTest(unittest.TestCase):
    def setUp(self):
        self.held = {'w': [(1000 * MS, 3000 * MS)]}
        self.looks = [2000 * MS]
        self.classes = [(0, 'gameplay'), (5000 * MS, 'menu')]

    def label(self, t_ms, have_input=True):
        return md.label_at(int(t_ms * MS), self.held, self.looks, self.classes, have_input)

    def test_groups(self):
        self.assertEqual(self.label(1500), 'walking')
        self.assertEqual(self.label(2200), 'turning')               # 시점 이동 400 ms 안
        self.assertEqual(self.label(2500), 'walking')
        self.assertEqual(self.label(3300), 'other')                 # 뗀 지 600 ms 안
        self.assertEqual(self.label(4000), 'still')
        self.assertEqual(self.label(500), 'still')
        self.assertEqual(self.label(6000), 'other')                 # 메뉴
        self.assertEqual(self.label(1500, have_input=False), 'unlabelled')

    def test_before_first_belief_is_other(self):
        self.assertEqual(md.label_at(5, {}, [], [(10, 'gameplay')], True), 'other')


class MemoTest(unittest.TestCase):
    """사람이 플레이한 기록의 걷기·멈춤 메모(S0 메모 형식)."""

    def setUp(self):
        from datetime import datetime
        self.start_local = datetime(2026, 12, 3, 20, 0, 0).astimezone()
        self.start_ns = 5_000 * MS

    def test_parse_maps_wall_clock_to_session_time(self):
        text = '20:01:00\t20:01:30\twalk\n20:02:00\t20:02:10\tstand\n20:03:00\t20:03:05\tpause_map\nbad line\n'
        memo = md.parse_labels(text, self.start_ns, self.start_local)
        self.assertEqual(memo, [(self.start_ns + 60_000 * MS, self.start_ns + 90_000 * MS, 'walking'),
                                (self.start_ns + 120_000 * MS, self.start_ns + 130_000 * MS, 'still')])

    def test_after_midnight(self):
        from datetime import datetime
        late = datetime(2026, 12, 3, 23, 59, 0).astimezone()
        memo = md.parse_labels('00:00:30\t00:00:40\tstand', 0, late)
        self.assertEqual(memo, [(90_000 * MS, 100_000 * MS, 'still')])

    def test_label_from_memo(self):
        memo = [(10, 20, 'walking'), (30, 40, 'still')]
        self.assertEqual(md.label_from_memo(15, memo), 'walking')
        self.assertEqual(md.label_from_memo(40, memo), 'still')
        self.assertIsNone(md.label_from_memo(25, memo))
        self.assertIsNone(md.label_from_memo(5, memo))


class StatsTest(unittest.TestCase):
    def test_summarize(self):
        s = md.summarize([0.0, 0.005, 0.02, 0.04], low=0.01, ok=0.03)
        self.assertEqual(s['n'], 4)
        self.assertEqual(s['below_low'], 0.5)
        self.assertEqual(s['above_ok'], 0.25)
        self.assertLessEqual(s['p5'], s['p50'])
        self.assertEqual(md.summarize([], 0.01, 0.03), {'n': 0})

    def test_best_split_separates(self):
        sp = md.best_split([0.02, 0.03, 0.05], [0.0, 0.001, 0.004])
        self.assertEqual(sp['balanced_accuracy'], 1.0)
        self.assertGreater(sp['threshold'], 0.004)
        self.assertLessEqual(sp['threshold'], 0.02)
        self.assertIsNone(md.best_split([0.1], []))

    def test_report_shape(self):
        samples = [{'group': 'walking', 'motion': 0.05, 'self_motion_mean': 0.04, 'self_motion_median': 0.03,
                    'self_motion_logged': None},
                   {'group': 'still', 'motion': 0.04, 'self_motion_mean': 0.001, 'self_motion_median': 0.0,
                    'self_motion_logged': None}]
        rep = md.report(samples, 0.01, 0.03)
        self.assertEqual(set(rep['groups']), {'walking', 'still'})
        self.assertEqual(rep['groups']['walking']['self_motion_logged'], {'n': 0})
        self.assertEqual(rep['split']['self_motion_median']['balanced_accuracy'], 1.0)
        self.assertIsNone(rep['split']['self_motion_logged'])


class CollectTest(unittest.TestCase):
    """합성 세션: 걷는 동안은 화면 전체가 흐르고, 서 있는 동안은 가림 영역(왼쪽 아래)만 깜빡인다."""

    def test_synthetic_session(self):
        rng = np.random.default_rng(0)
        base = rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            (session / 'frames').mkdir()
            for i in range(30):
                t_ms = 1000 + i * 100
                if t_ms < 2000:                                     # 걷기: 화면이 옆으로 흐른다
                    img = np.roll(base, i * 6, axis=1)
                else:                                               # 서 있기: HUD 자리만 바뀐다
                    img = np.roll(base, 10 * 6, axis=1).copy()
                    img[58:, :20] = 255 if i % 2 else 0
                Image.fromarray(img).save(session / 'frames' / f'{int(t_ms * MS):019d}_{i}.jpg', quality=95)
            events = [belief(0, 'gameplay'), sent(900, 'w', True), sent(2000, 'w', False)]
            with open(session / 'timeline.jsonl', 'w', encoding='utf-8') as f:
                for ev in events:
                    f.write(json.dumps(ev) + '\n')
            data = sim_card()
            data['perception'] = {'motion_roi': {'exclude': [[0.0, 0.75, 0.2, 1.0]], 'stat': 'median'}}
            card = GameCard.from_dict(data)
            samples, meta = md.collect(session, card)
        self.assertEqual(meta['pairs'], 29)
        self.assertTrue(meta['input_events'])
        groups = {g for g in (s['group'] for s in samples)}
        self.assertLessEqual({'walking', 'still'}, groups)
        rep = md.report(samples, 0.01, 0.03)
        walk = rep['groups']['walking']['self_motion_median']['p50']
        still = rep['groups']['still']['self_motion_median']['p50']
        self.assertGreater(walk, 0.05)
        self.assertLess(still, 0.01)                                # HUD 깜빡임은 가려진다
        self.assertGreater(rep['groups']['still']['motion']['p50'], still)   # 화면 전체 motion은 HUD에 속는다
        self.assertEqual(rep['split']['self_motion_median']['balanced_accuracy'], 1.0)

    def test_stride_keeps_adjacent_pairs(self):
        """stride를 줘도 이웃한 두 장을 비교한다(값이 stride 1의 같은 쌍과 같다)."""
        rng = np.random.default_rng(1)
        base = rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            (session / 'frames').mkdir()
            for i in range(10):
                Image.fromarray(np.roll(base, i * i, axis=1)).save(
                    session / 'frames' / f'{int((1000 + i * 100) * MS):019d}_{i}.jpg', quality=95)
            card = GameCard.from_dict(sim_card())
            full, _ = md.collect(session, card, stride=1)
            every3, meta = md.collect(session, card, stride=3)
        self.assertEqual(meta['pairs'], 3)                          # 쌍 1, 4, 7
        by_t = {s['t_ns']: s['motion'] for s in full}
        for s in every3:
            self.assertAlmostEqual(s['motion'], by_t[s['t_ns']])

    def test_human_session_split_from_memo(self):
        """입력 사건이 없는(--dry-input) 기록도 메모로 걷기·멈춤을 가른다. 깨진 JPEG와 빠진 프레임은 건너뛴다."""
        from datetime import datetime, timezone
        rng = np.random.default_rng(2)
        base = rng.integers(0, 255, (72, 128, 3), dtype=np.uint8)
        start = datetime(2026, 12, 3, 11, 0, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as tmp:
            session = Path(tmp)
            (session / 'frames').mkdir()
            for i in range(40):
                if i == 25:
                    continue                                        # 빠진 프레임(간격 200 ms는 남는다)
                t_ms = 1000 + i * 100
                img = np.roll(base, i * 6, axis=1) if i < 20 else np.roll(base, 120, axis=1)
                Image.fromarray(img).save(session / 'frames' / f'{int(t_ms * MS):019d}_{i}.jpg', quality=95)
            (session / 'frames' / f'{int(5500 * MS):019d}_99.jpg').write_bytes(b'broken')
            ev = {'t_ns': 1000 * MS, 'src': 'session', 'kind': 'session_start', 'session': 's',
                  'data': {'game': 'x', 'input': 'os', 'started_utc': start.isoformat()}}
            (session / 'timeline.jsonl').write_text(json.dumps(ev) + '\n' + json.dumps(belief(0, 'gameplay')) + '\n',
                                                    encoding='utf-8')
            local = start.astimezone()
            hhmmss = lambda s: (local + __import__('datetime').timedelta(seconds=s)).strftime('%H:%M:%S')
            memo = f'{hhmmss(0)}\t{hhmmss(2)}\twalk\n{hhmmss(2)}\t{hhmmss(4)}\tstand\n'
            card = GameCard.from_dict(sim_card())
            samples, meta = md.collect(session, card, labels_text=memo)
            no_memo, _ = md.collect(session, card)
        self.assertFalse(meta['input_events'])
        self.assertEqual(meta['memo_spans'], 2)
        self.assertEqual({s['group'] for s in no_memo}, {'unlabelled'})
        rep = md.report(samples, 0.01, 0.03)
        self.assertGreater(rep['groups']['walking']['motion']['n'], 5)
        self.assertGreater(rep['groups']['still']['motion']['n'], 5)
        # 경계의 한 쌍(멈춤 첫 표본이 마지막 걸음 프레임과 비교됨)만 틀린다
        self.assertGreaterEqual(rep['split']['motion']['balanced_accuracy'], 0.95)

    def test_memo_needs_session_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'frames').mkdir()
            with self.assertRaises(ValueError):
                md.collect(Path(tmp), GameCard.from_dict(sim_card()), labels_text='10:00:00\t10:00:01\twalk')

    def test_main_writes_only_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'r.json'
            (Path(tmp) / 'frames').mkdir()
            code = md.main([tmp, '--game', 'arena', '--out', str(out)])
            self.assertEqual(code, 1)                               # 표본 없음
            self.assertTrue(out.exists())
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ['frames', 'r.json'])


if __name__ == '__main__':
    unittest.main()
