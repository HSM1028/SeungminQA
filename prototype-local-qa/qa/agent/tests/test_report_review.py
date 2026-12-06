"""사람 검토 페이지(C3) 생성기 시험. 시험: python -m unittest agent.tests.test_report_review"""
import json
import tempfile
import unittest
from pathlib import Path

from PIL import Image

from agent.report import review

S = 1_000_000_000


def make_incident(root: Path, session: str, name: str, kind: str, t0: int, game: str = 'fake') -> Path:
    base = root / session
    folder = base / 'incidents' / name
    (folder / 'frames').mkdir(parents=True)
    (base / 'summary.json').write_text(json.dumps({'game': game}), encoding='utf-8')
    (base / 'timeline.jsonl').write_text(json.dumps(
        {'t_ns': S, 'data': {'started_utc': '2026-12-05T10:00:00+00:00'}}) + '\n', encoding='utf-8')
    (folder / 'incident.json').write_text(json.dumps(
        {'kind': kind, 'severity': 'S2', 't0_ns': t0, 't1_ns': t0 + 2 * S, 'detail': {'x': '</script><b>'}}), encoding='utf-8')
    for i, dt in enumerate((-4, -2, 0, 2, 3)):
        Image.new('RGB', (1280, 720), (i * 40, 0, 0)).save(folder / 'frames' / f'{t0 + dt * S:019d}_{i}.jpg')
    (folder / 'repro.md').write_text('# r\n\n## 입력 순서\n\n| 창 | 후보 | 종류 | 키 |\n|---:|---:|---|---|\n'
                                     '| 1.00 | -2.00 | 의도 tap | f |\n', encoding='utf-8')
    return folder


class ReviewTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for i in range(10):
            make_incident(self.root, f's{i % 2}', f'inc-{i:02d}', 'frame_hitch', (70 + i) * S)
        make_incident(self.root, 's0', 'inc-99', 'crash', 100 * S)

    def test_sample_keeps_rare_kinds_and_per_session_cap(self):
        items = review.find_incidents([self.root, self.root])
        self.assertEqual(len(items), 11)                                   # 같은 폴더는 한 번
        picked = review.sample(items, 5, per_session=3)
        self.assertIn('crash', [p['data']['kind'] for p in picked])
        self.assertEqual(len(picked), 5)
        self.assertEqual(len(review.sample(items, 40, per_session=3)), 6)  # 세션 2개 x 3
        self.assertEqual([p['folder'] for p in picked], [p['folder'] for p in review.sample(items, 5, per_session=3)])

    def test_copied_session_is_counted_once_and_page_keeps_population(self):
        make_incident(self.root / 'copy', 's0', 'inc-99_2', 'crash', 100 * S)
        self.assertEqual(len(review.find_incidents([self.root])), 11)
        page, _ = review.build([self.root], self.root / 'out', count=4)
        doc = json.loads(page.read_text(encoding='utf-8').split('id="data">', 1)[1].split('</script>', 1)[0])
        self.assertEqual(doc['meta']['population'], {'fake/crash': 1, 'fake/frame_hitch': 10})
        self.assertEqual(doc['meta']['sampled'], {'fake/crash': 1, 'fake/frame_hitch': 3})
        again, _ = review.build([self.root], self.root / 'out2', count=4)
        self.assertNotIn(doc['meta']['build'], again.read_text(encoding='utf-8'))   # 새로 만든 페이지는 저장소가 다르다

    def test_entry_has_time_frames_and_inputs(self):
        item = next(i for i in review.find_incidents([self.root]) if i['data']['kind'] == 'crash')
        e = review.entry(item)
        self.assertEqual(e['id'], 'fake/s0/inc-99')
        self.assertEqual(e['when'], '세션 시작 후 1분 39.0초 (12-05 19:01:39 KST)')
        self.assertEqual([f['label'] for f in e['frames']],
                         ['발생 2초 전 (-2.0초)', '발생 시점 (+0.0초)', '끝 (+2.0초)'])
        self.assertTrue(e['frames'][0]['src'].startswith('data:image/jpeg;base64,'))
        self.assertEqual(e['inputs'], ['-2.00초 · 의도 tap · f'])

    def test_missing_moment_frame_is_labelled_as_nearest(self):
        folder = make_incident(self.root, 's9', 'inc-77', 'crash', 100 * S)
        for path in (folder / 'frames').glob('*.jpg'):
            if int(path.name.split('_')[0]) < 100 * S:        # 발생 전 프레임이 없는 기록
                path.unlink()
        item = next(i for i in review.find_incidents([self.root]) if i['folder'].name == 'inc-77')
        labels = [f['label'] for f in review.entry(item)['frames']]
        self.assertEqual(labels, ['발생 시점 (+0.0초)', '끝 (+2.0초)'])      # +0초 프레임은 발생 시점이 정확히 맞으니 그 라벨

        folder = make_incident(self.root, 's8', 'inc-78', 'crash', 100 * S)
        for path in (folder / 'frames').glob('*.jpg'):
            if int(path.name.split('_')[0]) <= 100 * S:       # 발생 2초 전·발생 시점 둘 다 없음, +2초가 가장 가까움
                path.unlink()
        item = next(i for i in review.find_incidents([self.root]) if i['folder'].name == 'inc-78')
        labels = [f['label'] for f in review.entry(item)['frames']]
        self.assertEqual(labels, ['끝 (+2.0초)'])        # 같은 프레임을 가리키는 세 시점 중 정확히 맞는 '끝'의 라벨만 남는다

    def test_page_is_self_contained_and_escapes_data(self):
        page, entries = review.build([self.root], self.root / 'out', count=4)
        text = page.read_text(encoding='utf-8')
        self.assertEqual(len(entries), 4)
        self.assertNotIn('</script><b>', text)
        self.assertNotIn('http://', text)
        self.assertNotIn('https://', text)
        blob = text.split('<script type="application/json" id="data">', 1)[1].split('</script>', 1)[0]
        self.assertEqual([i['id'] for i in json.loads(blob)['items']], [e['id'] for e in entries])


if __name__ == '__main__':
    unittest.main()
