"""spikes/l3_labels.py 시험(L3). 임시 폴더의 가짜 세션으로 메모 → 라벨 → kNN → 정확도를 돈다."""
import json
import shutil
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from agent.spikes import l3_labels as L

CARD = {
    'game': 'fake',
    'build': {'process': 'f.exe', 'window_title': 'F'},
    'controls': {},
    'states': {
        'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
        'pause': {'class': 'menu', 'detect': []},
        'online': {'class': 'forbidden', 'detect': []},
    },
    'transitions': [],
    'default_actions': {'gameplay': 'explore_roam', 'menu': 'recover_menu', 'forbidden': 'recover_forbidden'},
    'rules': {'budgets_ms': {}},
}


def _pattern(kind: int, seed: int) -> np.ndarray:
    """상태마다 다른 무늬(평균을 빼도 남는 구조) + 약한 잡음."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:72, 0:128]
    if kind == 0:
        base = (x * 2) % 256                       # 가로 그라데이션
    elif kind == 1:
        base = (y * 3) % 256                       # 세로 그라데이션
    else:
        base = ((x // 16 + y // 9) % 2) * 255      # 체크무늬
    img = np.clip(base + rng.normal(0, 6, base.shape), 0, 255).astype(np.uint8)
    return np.stack([img] * 3, axis=-1)


class PureTest(unittest.TestCase):
    def test_parse_time(self):
        self.assertEqual(L.parse_time('01:30'), 90)
        self.assertEqual(L.parse_time('1:00:05'), 3605)
        self.assertEqual(L.parse_time('12.5'), 12.5)
        for bad in ('', 'a:b', '1::2', '1:2:3:4'):
            with self.assertRaises(ValueError):
                L.parse_time(bad)

    def test_parse_memo(self):
        text = '# 주석\n00:00\t00:30\tgameplay\t걷기\n\n00:30\t00:40\tpause\n'
        segs = L.parse_memo(text, {'gameplay', 'pause'})
        self.assertEqual([(s.start_s, s.end_s, s.state) for s in segs], [(0, 30, 'gameplay'), (30, 40, 'pause')])
        self.assertEqual(segs[0].note, '걷기')

    def test_parse_memo_errors_name_lines(self):
        with self.assertRaises(ValueError) as cm:
            L.parse_memo('0\t10\tnope\n5\t3\tgameplay\nbad line\n', {'gameplay'})
        msg = str(cm.exception)
        self.assertIn('1행', msg)
        self.assertIn('2행', msg)
        self.assertIn('3행', msg)

    def test_pick_frames_split_trim_and_rate(self):
        t0 = 1_000_000_000_000
        frames = [(t0 + int(i * 0.1e9), Path(f'{i}.jpg')) for i in range(200)]      # 10 Hz, 20초
        seg = L.Segment(2.0, 12.0, 'x')
        train, hold = L.pick_frames(frames, t0, seg, hz=2, holdout=0.3, trim_s=1.0)
        # 3..11초(끝 제외)를 2 Hz로: 학습 3.0..8.5초 12장, 보류 9.0..10.5초 4장
        self.assertEqual(len(train), 12)
        self.assertEqual(len(hold), 4)
        self.assertEqual(train[0].name, '30.jpg')
        self.assertTrue(all(int(p.stem) < 86 for p in train) and all(int(p.stem) >= 86 for p in hold))

    def test_pick_frames_too_short(self):
        self.assertEqual(L.pick_frames([], 0, L.Segment(0, 1.5, 'x'), 2, 0.3, 1.0), ([], []))

    def test_parse_memo_rejects_overlap(self):
        with self.assertRaises(ValueError) as cm:
            L.parse_memo('0\t20\tgameplay\n19\t40\tpause\n', {'gameplay', 'pause'})
        self.assertIn('겹침', str(cm.exception))

    def test_wall_clock_memo(self):
        start = L.wall_offset(L.datetime(2026, 12, 3, 20, 13, 0))
        segs = L.parse_memo('20:13:05\t20:14:00\tgameplay\n', {'gameplay'}, start)
        self.assertEqual((segs[0].start_s, segs[0].end_s), (5, 60))
        self.assertEqual(L.to_session_seconds(10, 86390), 20)        # 자정을 넘긴 메모

    def test_pick_frames_gap_and_whole_session_splits(self):
        t0 = 1_000_000_000_000
        frames = [(t0 + int(i * 0.1e9), Path(f'{i}.jpg')) for i in range(200)]
        seg = L.Segment(2.0, 12.0, 'x')
        train, hold = L.pick_frames(frames, t0, seg, hz=2, holdout=0.3, trim_s=1.0, gap_s=2.0)
        self.assertTrue(all(int(p.stem) < 66 for p in train))       # 학습은 8.6 - 2 = 6.6초 전
        self.assertTrue(all(int(p.stem) >= 86 for p in hold))
        only_hold = L.pick_frames(frames, t0, seg, 2, 0.3, 1.0, 2.0, split='holdout')
        self.assertEqual(only_hold[0], [])
        self.assertEqual(len(only_hold[1]), 16)

    def test_motion_rule_states(self):
        states = {'a': {'detect': [{'motion_lt': 0.01}]}, 'b': {'detect': [{'default': True}]}}
        self.assertEqual(L.motion_rule_states(states), ['a'])

    def test_score(self):
        classes = {'gameplay': 'gameplay', 'pause': 'menu', 'online': 'forbidden'}
        pairs = [('gameplay', 'gameplay')] * 18 + [('pause', 'pause')] + [('online', 'gameplay')]
        r = L.score(pairs, classes)
        self.assertEqual(r['accuracy'], 0.95)
        self.assertEqual(r['forbidden_as_gameplay'], 1)
        self.assertFalse(r['pass'])
        self.assertTrue(L.score(pairs[:-1] + [('online', 'online')], classes)['pass'])
        self.assertFalse(L.score([], classes)['pass'])

    def test_template_rule(self):
        rule = L.template_rule('phone', [0.7, 0.4, 0.9, 0.9], 1280)
        self.assertEqual(rule['template']['path'], 'templates/phone.png')
        self.assertEqual(rule['template']['rect'], [0.67, 0.37, 0.93, 0.93])
        self.assertEqual(rule['template']['ref_width'], 1280)


class FlowTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)
        card_dir = self.tmp / 'games' / 'fake'
        card_dir.mkdir(parents=True)
        (card_dir / 'gamecard.json').write_text(json.dumps(CARD), encoding='utf-8')
        root = self.tmp / 'artifacts' / 'labels' / 'fake'
        self.paths = {'root': root, 'train': root / 'train', 'holdout': root / 'holdout', 'card_dir': card_dir,
                      'card': card_dir / 'gamecard.json', 'npz': card_dir / 'knn.npz', 'memos': card_dir / 'labels',
                      'templates': card_dir / 'templates'}
        patcher = mock.patch.object(L, 'paths', lambda game: self.paths)
        patcher.start()
        self.addCleanup(patcher.stop)
        # 가짜 세션: 60초, 5 Hz. 0-20 gameplay, 20-40 pause, 40-60 online
        self.session = self.tmp / 'sessions' / '20261203-200000'
        frames = self.session / 'frames'
        frames.mkdir(parents=True)
        t0 = 5_000_000_000_000
        with open(self.session / 'timeline.jsonl', 'w', encoding='utf-8') as f:
            f.write(json.dumps({'t_ns': t0, 'src': 'session', 'kind': 'session_start', 'session': 's', 'data': {}}) + '\n')
        for i in range(300):
            t = t0 + int(i * 0.2e9)
            kind = 0 if i < 100 else (1 if i < 200 else 2)
            Image.fromarray(_pattern(kind, i)).save(frames / f'{t:019d}_{i}.jpg')
        self.memo = self.tmp / 'memo.tsv'
        self.memo.write_text('00:00\t00:20\tgameplay\n00:20\t00:40\tpause\n00:40\t01:00\tonline\n', encoding='utf-8')

    def test_import_build_eval_crop(self):
        args = Namespace(game='fake', session=str(self.session), memo=str(self.memo), hz=2.0, holdout=0.3, trim=1.0, gap=3.0, wall=False, split='both')
        self.assertEqual(L.cmd_import(args), 0)
        for split in ('train', 'holdout'):
            for state in ('gameplay', 'pause', 'online'):
                self.assertTrue(list((self.paths[split] / state).glob('*.jpg')), (split, state))
        self.assertTrue((self.paths['memos'] / '20261203-200000.tsv').exists())

        self.assertEqual(L.cmd_build(Namespace(game='fake')), 0)
        self.assertTrue(self.paths['npz'].exists())

        with mock.patch('builtins.print'):
            self.assertEqual(L.cmd_eval(Namespace(game='fake', knn=None)), 0)
        report = json.loads(sorted(self.paths['root'].glob('eval-*.json'))[-1].read_text(encoding='utf-8'))
        self.assertGreaterEqual(report['accuracy'], 0.95)
        self.assertEqual(report['forbidden_as_gameplay'], 0)

        frame = next((self.session / 'frames').glob('*.jpg'))
        with mock.patch('builtins.print'):
            self.assertEqual(L.cmd_crop(Namespace(game='fake', frame=str(frame), rect=['0.1', '0.1', '0.4', '0.5'],
                                                  name='hud', gt=0.8)), 0)
        with Image.open(self.paths['templates'] / 'hud.png') as im:
            self.assertEqual(im.size, (38, 29))

    def _import(self, **kw):
        a = dict(game='fake', session=str(self.session), memo=str(self.memo), hz=2.0, holdout=0.3, trim=1.0,
                 gap=3.0, wall=False, split='both')
        a.update(kw)
        with mock.patch('builtins.print'):
            return L.cmd_import(Namespace(**a))

    def test_reimport_clears_old_copies(self):
        self._import(holdout=0.3)
        self.memo.write_text('00:00\t00:20\tgameplay\n00:20\t00:40\tpause\n', encoding='utf-8')
        self._import(holdout=0.5)
        self.assertFalse(list((self.paths['train'] / 'online').glob('*')), '메모에서 빠진 구간의 옛 사본이 남음')
        train = {f.name for f in self.paths['train'].glob('*/*')}
        hold = {f.name for f in self.paths['holdout'].glob('*/*')}
        self.assertFalse(train & hold, '같은 프레임이 학습과 보류에 동시에 있음')

    def test_import_rejects_out_of_range_segment(self):
        self.memo.write_text('20:13:05\t20:14:00\tgameplay\n', encoding='utf-8')   # --wall 없이 벽시계 시각
        with self.assertRaises(ValueError) as cm:
            self._import()
        self.assertIn('범위', str(cm.exception))

    def test_crop_refuses_holdout_frame(self):
        self._import()
        frame = next(self.paths['holdout'].glob('*/*.jpg'))
        with mock.patch('builtins.print'):
            rc = L.cmd_crop(Namespace(game='fake', frame=str(frame), rect=['0.1', '0.1', '0.4', '0.5'],
                                      name='x', gt=0.8))
        self.assertEqual(rc, 2)
        self.assertFalse((self.paths['templates'] / 'x.png').exists())

    def test_eval_uses_card_knn_path(self):
        card = json.loads(self.paths['card'].read_text(encoding='utf-8'))
        card['perception'] = {'knn': {'path': 'other.npz'}}
        self.assertEqual(L.resolve_knn(Namespace(knn=None), self.paths, card), self.paths['card_dir'] / 'other.npz')
        self.assertEqual(L.resolve_knn(Namespace(knn=None), self.paths, CARD), self.paths['npz'])

    def test_import_rejects_unknown_state(self):
        self.memo.write_text('00:00\t00:20\tnot_a_state\n', encoding='utf-8')
        args = Namespace(game='fake', session=str(self.session), memo=str(self.memo), hz=2.0, holdout=0.3, trim=1.0, gap=3.0, wall=False, split='both')
        with self.assertRaises(ValueError):
            L.cmd_import(args)

    def test_build_refuses_label_not_in_card(self):
        (self.paths['train'] / 'stray').mkdir(parents=True)
        Image.fromarray(_pattern(0, 1)).save(self.paths['train'] / 'stray' / 'a.jpg')
        with mock.patch('builtins.print'):
            self.assertEqual(L.cmd_build(Namespace(game='fake')), 1)
        self.assertFalse(self.paths['npz'].exists())


if __name__ == '__main__':
    unittest.main()
