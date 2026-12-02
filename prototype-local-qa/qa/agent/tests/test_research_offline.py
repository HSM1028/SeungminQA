"""research.offline 단위 시험과 `research eval` CLI 시험. 합성 프레임과 가짜 SLM 클라이언트를 쓴다."""
import argparse
import contextlib
import copy
import io
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from agent.research import cli, offline
from agent.slm.client import SlmError
from agent.world.gamecard import GameCard

BRIGHT, DARK, GRAY = 240, 10, 128
"""밝은 화면은 gameplay, 어두운 화면은 loading, 회색은 규칙이 모르는 menu다."""

GROUPS = {
    'E': {'driver': 'bt', 'slm': True, 'world_model': True},
    'C1': {'driver': 'bt', 'slm': False, 'world_model': True},
    'C2': {'driver': 'bt', 'slm': True, 'world_model': False},
    'C3': {'driver': 'slm_only', 'slm': True, 'world_model': False},
    'NOWM': {'driver': 'bt', 'slm': False, 'world_model': False},
}

TRUTH_BY_LEVEL = {BRIGHT: 'gameplay', DARK: 'loading', GRAY: 'menu'}


def make_card_dict():
    return {
        'game': 'vg',
        'build': {'process': 'vg.exe', 'window_title': 'VG'},
        'controls': {},
        'states': {
            'gameplay': {'class': 'gameplay', 'detect': [{'dark_lt': 0.3}]},
            'loading': {'class': 'loading', 'detect': [{'dark_gt': 0.7}]},
            'menu': {'class': 'menu', 'detect': []},
        },
        'transitions': [],
        'default_actions': {'gameplay': 'wait', 'loading': 'wait', 'menu': 'wait'},
        'rules': {'budgets_ms': {}},
    }


def solid(level):
    return np.full((36, 64, 3), level, dtype=np.uint8)


def write_frames(folder, levels, truths=None, sequence=False):
    """levels마다 PNG를 쓰고 정답 파일 경로를 돌려준다. truths가 없으면 밝기로 정한 정답을 붙인다."""
    folder = Path(folder)
    (folder / 'frames').mkdir(parents=True, exist_ok=True)
    frames = []
    for i, level in enumerate(levels):
        rel = f'frames/{i:04d}.png'
        Image.fromarray(solid(level)).save(folder / rel)
        frames.append({'path': rel, 'state': (truths[i] if truths else TRUTH_BY_LEVEL[level])})
    path = folder / 'labels.json'
    path.write_text(json.dumps({'game': 'vg', 'sequence': sequence, 'frames': frames}), encoding='utf-8')
    return path


class FakeSlm:
    """밝기로 답하는 가짜 SLM. 호출 수를 센다."""

    def __init__(self, reply=None, error=None):
        self.calls = 0
        self.reply = reply
        self.error = error

    def ask(self, system, text, schema, image=None, max_tokens=256):
        self.calls += 1
        if self.error:
            raise self.error
        if self.reply is not None:
            return self.reply
        level = int(np.asarray(image).mean())
        state = TRUTH_BY_LEVEL[min(TRUTH_BY_LEVEL, key=lambda k: abs(k - level))]
        return {'state': state, 'confidence': 0.9}


class OfflineTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)
        self.card = GameCard.from_dict(make_card_dict())


class LabelsTest(OfflineTestBase):
    def test_valid(self):
        path = write_frames(self.dir, [BRIGHT])
        self.assertEqual(offline.validate_labels(offline.load_labels(path)), [])

    def test_invalid(self):
        for bad in (None, [], {}, {'game': 'x', 'frames': []},
                    {'game': 'x', 'frames': [{'path': 'a'}]},
                    {'game': 'x', 'sequence': 'yes', 'frames': [1]}):
            self.assertTrue(offline.validate_labels(bad), bad)

    def test_load_errors(self):
        with self.assertRaises(ValueError):
            offline.load_labels(self.dir / 'none.json')
        (self.dir / 'bad.json').write_text('{', encoding='utf-8')
        with self.assertRaises(ValueError):
            offline.load_labels(self.dir / 'bad.json')


class EvaluateTest(OfflineTestBase):
    LEVELS = [BRIGHT, BRIGHT, DARK, DARK, GRAY, GRAY]

    def test_rules_only_accuracy_and_confusion(self):
        path = write_frames(self.dir, self.LEVELS)
        r = offline.evaluate(path, 'C1', GROUPS, self.card)
        self.assertEqual((r['n'], r['skipped'], r['group']), (6, 0, 'C1'))
        self.assertAlmostEqual(r['state_accuracy'], 4 / 6)
        self.assertAlmostEqual(r['unknown_rate'], 2 / 6)
        self.assertEqual(r['confusion'], {'gameplay': {'gameplay': 2}, 'loading': {'loading': 2},
                                          'menu': {'unknown': 2}})
        self.assertEqual(r['per_state']['menu'], {'n': 2, 'correct': 0})
        self.assertEqual(r['per_state']['gameplay'], {'n': 2, 'correct': 2})
        self.assertFalse(r['world_model_applied'])
        self.assertIsNotNone(r['per_frame_ms_p50'])
        self.assertGreaterEqual(r['per_frame_ms_p95'], r['per_frame_ms_p50'])
        json.dumps(r)

    def test_card_template_path_resolves_from_the_card_folder(self):
        """오프라인 채점도 실행과 같은 분류기(build_classifier)를 쓴다. 템플릿 상대 경로는 카드 폴더 기준이다."""
        rng = np.random.default_rng(1)
        patch = rng.integers(0, 255, (10, 12, 3), dtype=np.uint8)
        card_dir = self.dir / 'card'
        card_dir.mkdir()
        Image.fromarray(patch).save(card_dir / 'tpl.png')
        data = make_card_dict()
        data['states']['menu']['detect'] = [{'template': {'path': 'tpl.png', 'gt': 0.9}}]
        (card_dir / 'gamecard.json').write_text(json.dumps(data), encoding='utf-8')
        card = GameCard.load(card_dir / 'gamecard.json')
        path = write_frames(self.dir, [GRAY, GRAY], truths=['menu', 'menu'])
        marked = solid(GRAY)
        marked[5:15, 20:32] = patch
        Image.fromarray(marked).save(self.dir / 'frames' / '0000.png')
        r = offline.evaluate(path, 'C1', GROUPS, card)
        self.assertEqual(r['confusion'], {'menu': {'menu': 1, 'unknown': 1}})

    def test_wrong_truth_shows_in_confusion(self):
        path = write_frames(self.dir, [BRIGHT, DARK], truths=['loading', 'loading'])
        r = offline.evaluate(path, 'C1', GROUPS, self.card)
        self.assertEqual(r['confusion'], {'loading': {'gameplay': 1, 'loading': 1}})
        self.assertAlmostEqual(r['state_accuracy'], 0.5)

    def test_unreadable_frames_skipped(self):
        path = write_frames(self.dir, [BRIGHT, DARK])
        data = json.loads(path.read_text(encoding='utf-8'))
        (self.dir / 'frames' / 'broken.png').write_bytes(b'not an image')
        data['frames'] += [{'path': 'frames/broken.png', 'state': 'menu'},
                           {'path': 'frames/missing.png', 'state': 'menu'}]
        path.write_text(json.dumps(data), encoding='utf-8')
        r = offline.evaluate(path, 'C1', GROUPS, self.card)
        self.assertEqual((r['n'], r['skipped']), (2, 2))
        self.assertEqual(r['state_accuracy'], 1.0)
        self.assertNotIn('menu', r['confusion'])

    def test_all_skipped(self):
        path = write_frames(self.dir, [BRIGHT])
        (self.dir / 'frames' / '0000.png').unlink()
        r = offline.evaluate(path, 'C1', GROUPS, self.card)
        self.assertEqual((r['n'], r['skipped']), (0, 1))
        self.assertIsNone(r['state_accuracy'])

    def test_fake_clock_gives_frame_ms(self):
        path = write_frames(self.dir, self.LEVELS)
        ticks = iter(range(0, 10 ** 9, 3_000_000))
        r = offline.evaluate(path, 'C1', GROUPS, self.card, clock=lambda: next(ticks))
        self.assertAlmostEqual(r['per_frame_ms_p50'], 3.0)
        self.assertAlmostEqual(r['per_frame_ms_p95'], 3.0)

    def test_c3_uses_slm_for_every_frame(self):
        path = write_frames(self.dir, self.LEVELS)
        slm = FakeSlm()
        r = offline.evaluate(path, 'C3', GROUPS, self.card, slm)
        self.assertEqual(slm.calls, 6)
        self.assertEqual(r['state_accuracy'], 1.0)
        self.assertEqual(r['unknown_rate'], 0.0)

    def test_c3_rejected_answers_are_unknown(self):
        path = write_frames(self.dir, [BRIGHT, DARK])
        for slm in (FakeSlm(reply={'state': 'bogus', 'confidence': 0.9}),
                    FakeSlm(reply={'state': 'other', 'confidence': 0.9}),
                    FakeSlm(reply={'state': 'menu'}),
                    FakeSlm(error=SlmError('down'))):
            r = offline.evaluate(path, 'C3', GROUPS, self.card, slm)
            self.assertEqual(r['unknown_rate'], 1.0)
            self.assertEqual(r['state_accuracy'], 0.0)

    def test_experimental_asks_slm_only_when_rules_do_not_know(self):
        path = write_frames(self.dir, self.LEVELS)
        slm = FakeSlm()
        r = offline.evaluate(path, 'E', GROUPS, self.card, slm)
        self.assertEqual(slm.calls, 2)                  # 회색 두 장만
        self.assertEqual(r['state_accuracy'], 1.0)
        slm2 = FakeSlm()
        offline.evaluate(path, 'C2', GROUPS, self.card, slm2)
        self.assertEqual(slm2.calls, 2)

    def test_default_rule_confidence_is_not_below_threshold(self):
        card = make_card_dict()
        card['states']['loading']['detect'] = [{'default': True}]       # 신뢰도 0.5
        card['states']['gameplay']['detect'] = [{'dark_lt': 0.3}]
        card = GameCard.from_dict(card)
        fn = offline.make_classifier(GROUPS['E'], card, FakeSlm(reply={'state': 'menu', 'confidence': 0.8}))
        self.assertEqual(fn(solid(BRIGHT)), ('gameplay', 0.9))          # 0.9는 묻지 않는다
        self.assertEqual(fn(solid(GRAY)), ('loading', 0.5))             # default 0.5는 임계값 이상

    def test_slm_required_but_missing(self):
        for g in ('E', 'C2', 'C3'):
            with self.assertRaises(ValueError):
                offline.make_classifier(GROUPS[g], self.card)
        offline.make_classifier(GROUPS['C1'], self.card)               # 규칙만이면 필요 없음
        with self.assertRaises(ValueError):
            offline.make_classifier({'driver': 'x', 'slm': False}, self.card)

    def test_unknown_group_and_bad_labels(self):
        path = write_frames(self.dir, [BRIGHT])
        with self.assertRaises(ValueError):
            offline.evaluate(path, 'Z', GROUPS, self.card)
        (self.dir / 'bad.json').write_text('{"game": "vg", "frames": []}', encoding='utf-8')
        with self.assertRaises(ValueError):
            offline.evaluate(self.dir / 'bad.json', 'C1', GROUPS, self.card)

    def test_motion_signal_uses_previous_frame(self):
        card = make_card_dict()
        card['states']['gameplay']['detect'] = [{'motion_gt': 0.2}]
        card['states']['loading']['detect'] = [{'default': True}]
        fn = offline.make_classifier(GROUPS['C1'], GameCard.from_dict(card))
        self.assertEqual(fn(solid(DARK))[0], 'loading')                 # 첫 프레임은 motion 0
        self.assertEqual(fn(solid(BRIGHT))[0], 'gameplay')              # 밝기가 확 바뀜
        self.assertEqual(fn(solid(BRIGHT))[0], 'loading')               # 변화 없음


class SequenceTest(OfflineTestBase):
    """깜빡이는 한 프레임(index 4)을 믿음이 무시하는지."""

    def labels(self, sequence):
        levels = [BRIGHT] * 4 + [DARK] + [BRIGHT] * 3
        return write_frames(self.dir, levels, truths=['gameplay'] * 8, sequence=sequence)

    def test_belief_ignores_flicker(self):
        r = offline.evaluate(self.labels(True), 'C1', GROUPS, self.card)
        self.assertTrue(r['world_model_applied'])
        # 믿음은 3프레임 뒤에야 생긴다: 앞 두 장은 unknown, 이후 깜빡임은 무시
        self.assertEqual(r['confusion'], {'gameplay': {'unknown': 2, 'gameplay': 6}})

    def test_no_world_model_keeps_flicker(self):
        r = offline.evaluate(self.labels(True), 'NOWM', GROUPS, self.card)
        self.assertFalse(r['world_model_applied'])
        self.assertEqual(r['confusion'], {'gameplay': {'gameplay': 7, 'loading': 1}})

    def test_world_model_without_sequence_is_per_frame(self):
        r = offline.evaluate(self.labels(False), 'C1', GROUPS, self.card)
        self.assertFalse(r['world_model_applied'])
        self.assertEqual(r['confusion'], {'gameplay': {'gameplay': 7, 'loading': 1}})


class EvalCliTest(OfflineTestBase):
    def make_research_dir(self):
        """qa/research 모양의 임시 폴더: groups.json, cases/vg.json, ../games/vg/gamecard.json."""
        from agent.research import cases as rc
        root = self.dir / 'qa'
        research = root / 'research'
        (research / 'cases').mkdir(parents=True)
        (root / 'games' / 'vg').mkdir(parents=True)
        (root / 'games' / 'vg' / 'gamecard.json').write_text(json.dumps(make_card_dict()), encoding='utf-8')
        (research / 'groups.json').write_text(
            (rc.RESEARCH_DIR / 'groups.json').read_text(encoding='utf-8'), encoding='utf-8')
        case = copy.deepcopy(rc.load_case('3d'))
        case['case'] = 'vg'
        case['subject'] = {'game': 'vg', 'title': 'VG', 'status': 'connected'}
        case['testcases'][0]['task'] = {'frames': 'labels/vg/tc1.json'}
        for i, tc in enumerate(case['testcases']):
            tc['id'] = f'VG-TC{i + 1}'
        (research / 'cases' / 'vg.json').write_text(json.dumps(case), encoding='utf-8')
        write_frames(research / 'labels' / 'vg', [BRIGHT, DARK, GRAY, GRAY])
        (research / 'labels' / 'vg' / 'labels.json').rename(research / 'labels' / 'vg' / 'tc1.json')
        return research

    def run_cli(self, *argv, **kwargs):
        parser = argparse.ArgumentParser()
        sub = parser.add_subparsers(dest='command', required=True)
        cli.add_parser(sub)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            code = cli.handle(parser.parse_args(['research', 'eval', *argv]), **kwargs)
        return code, buf.getvalue()

    def test_eval_rules_only_saves_result(self):
        research = self.make_research_dir()
        out = self.dir / 'out'
        code, text = self.run_cli('--case', 'vg', '--tc', 'VG-TC1', '--group', 'C1',
                                  research_dir=research, out_root=out)
        self.assertEqual(code, 0, text)
        files = list((out / 'vg' / 'VG-TC1' / 'C1').glob('eval-*.json'))
        self.assertEqual(len(files), 1)
        saved = json.loads(files[0].read_text(encoding='utf-8'))
        self.assertEqual((saved['n'], saved['group'], saved['case'], saved['tc']), (4, 'C1', 'vg', 'VG-TC1'))
        self.assertAlmostEqual(saved['state_accuracy'], 0.5)

    def test_eval_uses_injected_slm_client(self):
        research = self.make_research_dir()
        slm = FakeSlm()
        code, _ = self.run_cli('--case', 'vg', '--tc', 'VG-TC1', '--group', 'E',
                               research_dir=research, out_root=self.dir / 'out', client_factory=lambda: slm)
        self.assertEqual(code, 0)
        self.assertEqual(slm.calls, 2)

    def test_eval_rejects_bad_requests(self):
        research = self.make_research_dir()
        out = self.dir / 'out'
        for argv in (('--case', 'vg', '--tc', 'VG-TC2', '--group', 'C1'),                   # live
                     ('--case', 'vg', '--tc', 'VG-TC1', '--group', 'C1',
                      '--labels', str(self.dir / 'none.json')),
                     ('--case', 'vg', '--tc', 'nope', '--group', 'C1'),
                     ('--case', 'nope', '--tc', 'VG-TC1', '--group', 'C1')):
            with self.subTest(argv=argv):
                code, _ = self.run_cli(*argv, research_dir=research, out_root=out)
                self.assertEqual(code, 2)

    def test_eval_real_blocked_cases(self):
        for argv in (('--case', 'action', '--tc', 'ACT-TC1', '--group', 'C1'),              # 대상 미정
                     ('--case', '2d', '--tc', '2D-TC1', '--group', 'C1')):                  # 정답 파일 없음
            code, text = self.run_cli(*argv, out_root=self.dir / 'out')
            self.assertEqual(code, 2)
            self.assertTrue(text.strip())                # 막힌 이유를 알려 준다


if __name__ == '__main__':
    unittest.main()
