"""report.doc 시험. fmt 규칙, 이스케이프, 표·링크·이미지가 Markdown과 HTML에서 같은 내용으로 나오는지 본다."""
import unittest

from agent.report.doc import Doc, Link, fmt


class FmtTest(unittest.TestCase):
    def test_none_is_not_judgeable(self):
        self.assertEqual(fmt(None), '판정 불가')

    def test_bool_before_int(self):
        self.assertEqual(fmt(True), '예')
        self.assertEqual(fmt(False), '아니오')

    def test_int_has_no_thousands_separator(self):
        self.assertEqual(fmt(1234567), '1234567')
        self.assertEqual(fmt(0), '0')
        self.assertEqual(fmt(-5), '-5')

    def test_float_rounds_and_strips_zeros(self):
        self.assertEqual(fmt(16.66345), '16.663')
        self.assertEqual(fmt(2.0), '2')
        self.assertEqual(fmt(0.5), '0.5')
        self.assertEqual(fmt(1.23456, digits=2), '1.23')
        self.assertEqual(fmt(0.0), '0')
        self.assertEqual(fmt(-0.0001), '-0.0001')

    def test_small_negative_float_keeps_sign(self):
        self.assertEqual(fmt(-0.0004, digits=2), '-0.0004')

    def test_tiny_float_uses_three_significant_digits(self):
        self.assertEqual(fmt(1e-05), '1e-05')
        self.assertEqual(fmt(6.774e-05), '6.77e-05')

    def test_non_finite_float(self):
        self.assertEqual(fmt(float('inf')), 'inf')
        self.assertEqual(fmt(float('nan')), 'nan')

    def test_list_and_dict_are_compact_json_without_ascii_escape(self):
        self.assertEqual(fmt([1, 2, '가']), '[1,2,"가"]')
        self.assertEqual(fmt({'a': None, '키': 1.5}), '{"a":null,"키":1.5}')

    def test_str_unchanged_and_link_text(self):
        self.assertEqual(fmt('NOT_RUN'), 'NOT_RUN')
        self.assertEqual(fmt(Link('보기', 'a.md')), '보기')


class MarkdownTest(unittest.TestCase):
    def test_title_headings_and_paragraph(self):
        md = Doc('제목').h(2, '절').h(3, '소절').p('본문').to_markdown()
        self.assertTrue(md.startswith('# 제목\n'))
        self.assertIn('\n## 절\n', md)
        self.assertIn('\n### 소절\n', md)
        self.assertIn('\n본문\n', md)

    def test_heading_level_is_clamped(self):
        md = Doc('t').h(7, 'x').h(0, 'y').to_markdown()
        self.assertIn('\n### x\n', md)
        self.assertIn('\n# y\n', md)

    def test_ul(self):
        md = Doc('t').ul(['가', '나']).to_markdown()
        self.assertIn('- 가\n- 나', md)

    def test_table_separator_and_alignment(self):
        md = Doc('t').table(['a', 'b', 'c', 'd'], [[1, 2.0, 'x', None]],
                           align=['l', 'r', 'c']).to_markdown()
        self.assertIn('| a | b | c | d |', md)
        self.assertIn('| :--- | ---: | :---: | --- |', md)
        self.assertIn('| 1 | 2 | x | 판정 불가 |', md)

    def test_table_without_align_uses_plain_separator(self):
        md = Doc('t').table(['a', 'b'], []).to_markdown()
        self.assertIn('| --- | --- |', md)

    def test_pipe_and_newline_in_cell_are_escaped(self):
        md = Doc('t').table(['h'], [['a|b\nc']]).to_markdown()
        self.assertIn('| a\\|b c |', md)

    def test_script_text_is_not_raw_html(self):
        md = Doc('t').p('<script>alert(1)</script>').table(['h'], [['<script>']]).to_markdown()
        self.assertNotRegex(md, r'(?<!\\)<')

    def test_kv(self):
        md = Doc('t').kv([('길이', 12.5), ('무효', False), ('x', None)]).to_markdown()
        self.assertIn('| 항목 | 값 |', md)
        self.assertIn('| 길이 | 12.5 |', md)
        self.assertIn('| 무효 | 아니오 |', md)
        self.assertIn('| x | 판정 불가 |', md)

    def test_link_cell_and_link_block(self):
        md = Doc('t').table(['id'], [[Link('inc-1', 'incidents/inc-1.md')]]).link('성능', 'perf.md').to_markdown()
        self.assertIn('| [inc-1](incidents/inc-1.md) |', md)
        self.assertIn('\n[성능](perf.md)\n', md)

    def test_image_and_images_with_none(self):
        md = (Doc('t').image('a.jpg', '대체', '설명')
              .images([('f/1.jpg', 't0'), (None, 't1')]).to_markdown())
        self.assertIn('![대체](a.jpg)\n\n설명', md)
        self.assertIn('![t0](f/1.jpg) t0', md)
        self.assertIn('- t1: 프레임 없음', md)

    def test_svg_note(self):
        md = Doc('t').svg('<svg/>', 'perf.svg', '그래프').note('값이 없다').to_markdown()
        self.assertIn('![그래프](perf.svg)', md)
        self.assertNotIn('<svg/>', md)
        self.assertIn('> **주의:** 값이 없다', md)

    def test_ends_with_single_newline_and_no_crlf(self):
        md = Doc('t').p('x').to_markdown()
        self.assertTrue(md.endswith('x\n'))
        self.assertNotIn('\r', md)

    def test_chaining_returns_doc(self):
        d = Doc('t')
        self.assertIs(d.h(2, 'a'), d)
        self.assertIs(d.p('a'), d)


class HtmlTest(unittest.TestCase):
    def test_page_skeleton(self):
        page = Doc('세션 <보고>').p('x').to_html()
        self.assertTrue(page.startswith('<!doctype html>'))
        self.assertIn('<meta charset="utf-8">', page)
        self.assertIn('<title>세션 &lt;보고&gt;</title>', page)
        self.assertIn('<style>', page)
        self.assertIn('max-width: 1100px', page)
        self.assertTrue(page.rstrip().endswith('</html>'))
        self.assertNotIn('<link', page)

    def test_text_is_escaped(self):
        page = (Doc('t').h(2, '<b>').p('<script>alert(1)</script>').ul(['<i>'])
                .table(['<h>'], [['a|b', '<x>']]).note('<n>').to_html())
        self.assertNotIn('<script>', page)
        self.assertIn('&lt;script&gt;alert(1)&lt;/script&gt;', page)
        self.assertIn('<h2>&lt;b&gt;</h2>', page)
        self.assertIn('<li>&lt;i&gt;</li>', page)
        self.assertIn('<th>&lt;h&gt;</th>', page)
        self.assertIn('<td>a|b</td>', page)
        self.assertIn('&lt;n&gt;', page)

    def test_table_alignment_and_none(self):
        page = Doc('t').table(['a', 'b'], [[None, 3]], align=['r']).to_html()
        self.assertIn('<th style="text-align: right">a</th>', page)
        self.assertIn('<td style="text-align: right">판정 불가</td>', page)
        self.assertIn('<td>3</td>', page)

    def test_kv_and_link_cell(self):
        page = (Doc('t').kv([('k', True)])
                .table(['id'], [[Link('<a>', 'incidents/a b".html')]]).link('성능', 'perf.html').to_html())
        self.assertIn('<td>k</td>', page)
        self.assertIn('<td>예</td>', page)
        self.assertIn('<a href="incidents/a b&quot;.html">&lt;a&gt;</a>', page)
        self.assertIn('<p><a href="perf.html">성능</a></p>', page)

    def test_images_with_none_and_side_by_side(self):
        page = Doc('t').images([('a.jpg', '앞'), (None, '뒤')]).to_html()
        self.assertIn('<div class="images">', page)
        self.assertIn('<img src="a.jpg" alt="앞">', page)
        self.assertIn('프레임 없음', page)
        self.assertIn('<figcaption>뒤</figcaption>', page)
        self.assertEqual(page.count('<img src='), 1)

    def test_single_image(self):
        page = Doc('t').image('a.jpg', '대체', '설명').to_html()
        self.assertIn('<img src="a.jpg" alt="대체">', page)
        self.assertIn('<figcaption>설명</figcaption>', page)

    def test_svg_inserted_raw(self):
        svg = '<svg xmlns="http://www.w3.org/2000/svg"><text>a</text></svg>'
        page = Doc('t').svg(svg, 'perf.svg', '그래프').to_html()
        self.assertIn(svg, page)
        self.assertNotIn('perf.svg', page)

    def test_note_box(self):
        page = Doc('t').note('주의 내용').to_html()
        self.assertIn('<div class="note"><strong>주의:</strong> 주의 내용</div>', page)
        self.assertIn('.note', page)

    def test_same_content_in_both_formats(self):
        d = Doc('t').h(2, '절').kv([('a', 1.5)]).ul(['항목'])
        md, page = d.to_markdown(), d.to_html()
        for needle in ('절', '항목', '1.5'):
            self.assertIn(needle, md)
            self.assertIn(needle, page)


if __name__ == '__main__':
    unittest.main()
