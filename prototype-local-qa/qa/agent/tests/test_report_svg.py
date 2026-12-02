"""report.svg 시험. 유효한 XML인지, 결정적 출력, 빈 자료, 선 끊김, 축소, 띠·표시선, 이스케이프를 본다."""
import unittest
import xml.etree.ElementTree as ET

from agent.report.svg import line_chart

NS = '{http://www.w3.org/2000/svg}'


def parse(text):
    return ET.fromstring(text)


def count(root, tag):
    return len(root.findall(f'.//{NS}{tag}'))


def texts(root):
    return [t.text or '' for t in root.iter(f'{NS}text')]


def ramp(n, name='a', **extra):
    return {'name': name, 'points': [(i, float(i % 50)) for i in range(n)], **extra}


class EmptyTest(unittest.TestCase):
    def test_no_series(self):
        svg = line_chart([], width=500, height=200, title='t')
        root = parse(svg)
        self.assertEqual(root.get('width'), '500')
        self.assertEqual(root.get('height'), '200')
        self.assertEqual(texts(root), ['자료 없음'])
        self.assertEqual(count(root, 'polyline'), 0)

    def test_series_without_points(self):
        self.assertEqual(texts(parse(line_chart([{'name': 'a', 'points': []}]))), ['자료 없음'])

    def test_only_none_values(self):
        svg = line_chart([{'name': 'a', 'points': [(0, None), (1, None)]}])
        self.assertEqual(texts(parse(svg)), ['자료 없음'])

    def test_empty_has_same_size_as_default(self):
        root = parse(line_chart([]))
        self.assertEqual((root.get('width'), root.get('height')), ('900', '260'))
        self.assertTrue(root.tag.startswith(NS))


class StructureTest(unittest.TestCase):
    def test_valid_xml_with_xmlns(self):
        svg = line_chart([ramp(20)], title='제목', y_label='ms')
        self.assertIn('xmlns="http://www.w3.org/2000/svg"', svg)
        root = parse(svg)
        self.assertEqual(root.tag, f'{NS}svg')
        self.assertEqual(root.get('width'), '900')
        self.assertEqual(root.get('height'), '260')

    def test_title_labels_and_legend_present(self):
        root = parse(line_chart([ramp(10, 'ft_p95'), ramp(10, 'ft_max')],
                                title='프레임 시간', x_label='초', y_label='ms'))
        ts = texts(root)
        for want in ('프레임 시간', '초', 'ms', 'ft_p95', 'ft_max'):
            self.assertIn(want, ts)

    def test_tick_count_is_reasonable(self):
        for pts in ([(0, 0.0), (10, 100.0)], [(0, 0.0), (7, 3.3)], [(0, 1e-3), (3600, 1e5)]):
            root = parse(line_chart([{'name': 'a', 'points': pts}]))
            grid_h = [ln for ln in root.iter(f'{NS}line') if ln.get('stroke') == '#e0e0e0']
            grid_v = [ln for ln in root.iter(f'{NS}line') if ln.get('stroke') == '#eeeeee']
            self.assertTrue(3 <= len(grid_h) <= 9, (pts, len(grid_h)))
            self.assertTrue(3 <= len(grid_v) <= 9, (pts, len(grid_v)))

    def test_coordinates_have_one_decimal(self):
        svg = line_chart([{'name': 'a', 'points': [(0, 0.123456), (1, 7.654321), (2.5, 3.3333)]}])
        poly = parse(svg).find(f'.//{NS}polyline')
        for pair in poly.get('points').split():
            for v in pair.split(','):
                self.assertRegex(v, r'^-?\d+\.\d$')

    def test_default_colors_differ_per_series(self):
        root = parse(line_chart([ramp(5, f's{i}') for i in range(6)]))
        colors = [p.get('stroke') for p in root.iter(f'{NS}polyline')]
        self.assertEqual(len(set(colors)), 6)

    def test_explicit_color_and_dash(self):
        root = parse(line_chart([ramp(5, color='#123456', dash=True)]))
        poly = root.find(f'.//{NS}polyline')
        self.assertEqual(poly.get('stroke'), '#123456')
        self.assertIsNotNone(poly.get('stroke-dasharray'))


class DeterminismTest(unittest.TestCase):
    def test_same_input_same_string(self):
        def build():
            return line_chart([ramp(300, 'a'), ramp(300, 'b')], title='t',
                              bands=[{'x0': 10, 'x1': 40, 'label': '탐침'}],
                              marks=[{'x': 100, 'label': 't0'}])
        self.assertEqual(build(), build())


class GapsTest(unittest.TestCase):
    def test_none_breaks_line(self):
        pts = [(0, 1.0), (1, 2.0), (2, None), (3, 3.0), (4, 4.0), (5, None), (6, 5.0), (7, 6.0)]
        root = parse(line_chart([{'name': 'a', 'points': pts}]))
        self.assertEqual(count(root, 'polyline'), 3)

    def test_lone_point_is_drawn_as_circle(self):
        pts = [(0, 1.0), (1, None), (2, 2.0), (3, 3.0)]
        root = parse(line_chart([{'name': 'a', 'points': pts}]))
        self.assertEqual(count(root, 'polyline'), 1)
        self.assertEqual(count(root, 'circle'), 1)

    def test_no_break_means_one_polyline(self):
        self.assertEqual(count(parse(line_chart([ramp(10)])), 'polyline'), 1)


class DownsampleTest(unittest.TestCase):
    def test_many_points_are_capped(self):
        root = parse(line_chart([ramp(50_000)]))
        poly = root.find(f'.//{NS}polyline')
        self.assertLessEqual(len(poly.get('points').split()), 2000)
        self.assertGreater(len(poly.get('points').split()), 100)

    def test_keeps_peak_and_order(self):
        pts = [(i, 0.0) for i in range(10_000)]
        pts[5_003] = (5_003, 99.0)
        root = parse(line_chart([{'name': 'a', 'points': pts}], y_min=0.0))
        coords = [tuple(float(v) for v in p.split(',')) for p in
                  root.find(f'.//{NS}polyline').get('points').split()]
        xs = [c[0] for c in coords]
        self.assertEqual(xs, sorted(xs))
        # 최대값 점이 남아 있으면 가장 위(y가 가장 작은) 좌표가 하나만 있다.
        top = min(c[1] for c in coords)
        self.assertEqual(sum(1 for c in coords if c[1] == top), 1)

    def test_small_series_not_reduced(self):
        root = parse(line_chart([ramp(2000)]))
        self.assertEqual(len(root.find(f'.//{NS}polyline').get('points').split()), 2000)

    def test_gaps_survive_downsampling(self):
        pts = [(i, float(i % 7) if i != 3000 else None) for i in range(6000)]
        root = parse(line_chart([{'name': 'a', 'points': pts}]))
        self.assertEqual(count(root, 'polyline'), 2)


class BandsAndMarksTest(unittest.TestCase):
    def test_bands_and_marks_appear(self):
        svg = line_chart([ramp(100)], bands=[{'x0': 10, 'x1': 30, 'label': '탐침', 'color': '#00ff00'},
                                             {'x0': 50, 'x1': 60, 'label': 'SLM'}],
                         marks=[{'x': 70, 'label': 'inc-0001'}])
        root = parse(svg)
        ts = texts(root)
        for want in ('탐침', 'SLM', 'inc-0001'):
            self.assertIn(want, ts)
        bands = [r for r in root.iter(f'{NS}rect') if r.get('fill-opacity')]
        self.assertEqual(len(bands), 2)
        self.assertEqual(bands[0].get('fill'), '#00ff00')
        dashed = [ln for ln in root.iter(f'{NS}line') if ln.get('stroke-dasharray') == '4 3']
        self.assertEqual(len(dashed), 1)

    def test_band_spans_plot_height(self):
        root = parse(line_chart([ramp(100)], bands=[{'x0': 10, 'x1': 30, 'label': 'b'}],
                                height=300))
        plot = [r for r in root.iter(f'{NS}rect') if r.get('stroke') == '#888888'][0]
        band = [r for r in root.iter(f'{NS}rect') if r.get('fill-opacity')][0]
        self.assertEqual(band.get('y'), plot.get('y'))
        self.assertEqual(band.get('height'), plot.get('height'))

    def test_band_outside_data_extends_range(self):
        root = parse(line_chart([ramp(10)], marks=[{'x': 500, 'label': 'late'}]))
        self.assertIn('late', texts(root))

    def test_reversed_band_is_swapped(self):
        root = parse(line_chart([ramp(100)], bands=[{'x0': 30, 'x1': 10, 'label': 'b'}]))
        band = [r for r in root.iter(f'{NS}rect') if r.get('fill-opacity')][0]
        self.assertGreater(float(band.get('width')), 0)


class EdgeCaseTest(unittest.TestCase):
    def test_single_point(self):
        root = parse(line_chart([{'name': 'a', 'points': [(5, 3.0)]}]))
        self.assertEqual(count(root, 'circle'), 1)

    def test_zero_width_x_range(self):
        root = parse(line_chart([{'name': 'a', 'points': [(5, 1.0), (5, 2.0)]}]))
        self.assertEqual(count(root, 'polyline'), 1)

    def test_all_equal_y(self):
        for y_min in (0.0, None):
            root = parse(line_chart([{'name': 'a', 'points': [(0, 4.0), (1, 4.0), (2, 4.0)]}],
                                    y_min=y_min))
            self.assertEqual(count(root, 'polyline'), 1)

    def test_all_zero_y(self):
        root = parse(line_chart([{'name': 'a', 'points': [(0, 0.0), (1, 0.0)]}]))
        self.assertEqual(count(root, 'polyline'), 1)

    def test_negative_values_with_default_y_min(self):
        root = parse(line_chart([{'name': 'a', 'points': [(0, -5.0), (1, 5.0)]}]))
        self.assertEqual(count(root, 'polyline'), 1)

    def test_y_min_none_uses_data_minimum(self):
        root = parse(line_chart([{'name': 'a', 'points': [(0, 100.0), (1, 110.0)]}], y_min=None))
        labels = [float(t.text) for t in root.iter(f'{NS}text') if t.get('text-anchor') == 'end']
        self.assertTrue(min(labels) >= 90.0)

    def test_non_finite_and_bad_points_ignored(self):
        pts = [(0, 1.0), (1, float('nan')), (2, float('inf')), ('x', 1.0), (3, 2.0)]
        root = parse(line_chart([{'name': 'a', 'points': pts}]))
        self.assertGreaterEqual(count(root, 'polyline') + count(root, 'circle'), 1)

    def test_tiny_size(self):
        parse(line_chart([ramp(5)], width=40, height=30))

    def test_many_series_legend_wraps_and_cycles_colors(self):
        parse(line_chart([ramp(5, f'계열 번호 {i}' * 3) for i in range(12)]))


class EscapeTest(unittest.TestCase):
    def test_title_and_labels_escaped(self):
        evil = '<script>alert(1)</script>&"'
        svg = line_chart([ramp(5, evil)], title=evil, x_label=evil, y_label=evil,
                         bands=[{'x0': 0, 'x1': 2, 'label': evil, 'color': '"><x/>'}],
                         marks=[{'x': 1, 'label': evil}])
        self.assertNotIn('<script>', svg)
        root = parse(svg)  # 이스케이프가 틀리면 XML 파싱이 깨진다
        self.assertIn(evil, texts(root))
        self.assertEqual(root.get('aria-label'), evil)


if __name__ == '__main__':
    unittest.main()
