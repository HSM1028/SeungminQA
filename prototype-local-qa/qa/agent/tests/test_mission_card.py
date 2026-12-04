"""미션 행동 카드 키(U0) 시험: screen.text_rois, mission, perception.quest_marker, perception.combat의
검증·조회 기본값, 새 사건 등록, 기존 카드가 그대로 통과하는지."""
import copy
import unittest
from pathlib import Path

from agent.contracts import CARD_KEYS, EVENT_DATA, EVENT_KINDS
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.timeline.schema import validate_event
from agent.world.gamecard import CardError, GameCard, validate_card

GAMES = Path(__file__).resolve().parents[2] / 'games'

MARKER = {'hsv_lo': [15, 120, 170], 'hsv_hi': [35, 255, 255], 'size_px': [10, 20], 'hfov_deg': 80}
COMBAT = {'checks': [{'rect': [0.4, 0.9, 0.6, 0.95], 'ranges': [[[0, 120, 100], [10, 255, 255]],
                                                                [[170, 120, 100], [179, 255, 255]]], 'gt': 0.3}]}


def card(mission=None, text_rois=None, **perception):
    d = copy.deepcopy(VIRTUAL_CARD)
    d['screen'] = {'text_rois': copy.deepcopy(text_rois if text_rois is not None
                                              else {'prompt': [0.4, 0.5, 0.6, 0.6], 'quest': [0.0, 0.1, 0.2, 0.2]})}
    if perception:
        d['perception'] = copy.deepcopy(perception)
    if mission is not None:
        d['mission'] = copy.deepcopy(mission)
    return d


FULL_MISSION = {
    'prompt': {'roi': 'prompt', 'control': 'interact', 'deny': ['disabled'], 'allow': ['talk']},
    'quest': {'roi': 'quest'},
    'choice': {'control': 'interact'},
    'marker': {},
}


class MissionCardTest(unittest.TestCase):
    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    # ---------------------------------------------------------- 등록

    def test_new_events_registered(self):
        for kind, keys in (('prompt_pressed', 'text, tries'), ('prompt_blocked', 'text, tries, block_ms'),
                           ('combat_start', 'frac'), ('combat_end', 'ms')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual(EVENT_DATA[kind], keys)
                self.assertIsNone(validate_event({'t_ns': 1, 'src': 'bt', 'kind': kind, 'session': 's', 'data': {}}))

    def test_event_data_covers_every_kind(self):
        self.assertEqual(set(EVENT_DATA), set(EVENT_KINDS))

    def test_card_keys_documented(self):
        for key in ('screen.text_rois', 'mission', 'perception.quest_marker', 'perception.combat'):
            with self.subTest(key=key):
                self.assertIn(key, CARD_KEYS)

    # ---------------------------------------------------------- 통과

    def test_full_card_passes(self):
        d = card(FULL_MISSION, quest_marker=MARKER, combat=COMBAT)
        self.assertEqual(validate_card(d), [])
        GameCard.from_dict(d)

    def test_each_section_alone_passes(self):
        for name in ('prompt', 'quest', 'choice'):
            with self.subTest(section=name):
                self.assertEqual(validate_card(card({name: FULL_MISSION[name]})), [])
        self.assertEqual(validate_card(card({'marker': {}}, quest_marker=MARKER)), [])

    def test_null_sections_mean_absent(self):
        d = card(None)
        d['mission'] = None
        d['perception'] = {'quest_marker': None, 'combat': None}
        self.assertEqual(validate_card(d), [])
        c = GameCard.from_dict(d)
        self.assertIsNone(c.mission())
        self.assertIsNone(c.quest_marker())
        self.assertIsNone(c.combat_hud())

    # ---------------------------------------------------------- text_rois

    def test_text_rois_rejects_bad_values(self):
        for label, rois in (('not dict', [[0, 0, 1, 1]]),
                            ('not rect', {'a': [0, 0, 1]}),
                            ('out of range', {'a': [0, 0, 1.2, 1]}),
                            ('x0 >= x1', {'a': [0.5, 0, 0.5, 1]}),
                            ('y0 >= y1', {'a': [0, 0.6, 1, 0.5]}),
                            ('not numbers', {'a': ['a', 0, 1, 1]})):
            with self.subTest(label=label):
                d = card(None)
                d['screen']['text_rois'] = rois
                self.assertProblem(d, 'screen.text_rois')

    def test_empty_text_rois_allowed(self):
        self.assertEqual(validate_card(card(None, text_rois={})), [])

    # ---------------------------------------------------------- mission 거부

    def test_mission_needs_a_section(self):
        for m in ({}, {'unknown': {}}, {'prompt': None}):
            with self.subTest(mission=m):
                self.assertProblem(card(m), '하나 이상')
        self.assertProblem(card([]), 'mission: 객체가 아님')

    def test_prompt_rejections(self):
        base = {'roi': 'prompt', 'control': 'interact'}
        cases = [
            ('roi', {'roi': 'nope'}, 'prompt.roi'),
            ('roi missing', {'roi': None}, 'prompt.roi'),
            ('control not in controls', {'control': 'fly'}, 'prompt.control'),
            ('control null', {'control': 'crouch'}, 'prompt.control'),
            ('control missing', {'control': None}, 'prompt.control'),
            ('deny not list', {'deny': 'disabled'}, 'prompt.deny'),
            ('deny not strings', {'deny': [1]}, 'prompt.deny'),
            ('allow not list', {'allow': 'talk'}, 'prompt.allow'),
            ('allow empty string', {'allow': ['']}, 'prompt.allow'),
            ('min_chars zero', {'min_chars': 0}, 'prompt.min_chars'),
            ('min_chars float', {'min_chars': 2.5}, 'prompt.min_chars'),
            ('tries negative', {'tries': -1}, 'prompt.tries'),
            ('tries bool', {'tries': True}, 'prompt.tries'),
            ('fresh_ms zero', {'fresh_ms': 0}, 'prompt.fresh_ms'),
            ('retry_ms str', {'retry_ms': '1'}, 'prompt.retry_ms'),
            ('block_ms negative', {'block_ms': -5}, 'prompt.block_ms'),
        ]
        for label, change, text in cases:
            with self.subTest(label=label):
                sec = dict(base)
                sec.update(change)
                sec = {k: v for k, v in sec.items() if v is not None}
                self.assertProblem(card({'prompt': sec}), text)

    def test_prompt_roi_needs_text_rois_section(self):
        d = card({'prompt': {'roi': 'prompt', 'control': 'interact'}})
        del d['screen']
        self.assertProblem(d, 'prompt.roi')

    def test_quest_rejections(self):
        cases = [
            ('roi', {'roi': 'nope'}, 'quest.roi'),
            ('stable_reads zero', {'stable_reads': 0}, 'quest.stable_reads'),
            ('stable_reads float', {'stable_reads': 1.5}, 'quest.stable_reads'),
            ('min_change zero', {'min_change': 0}, 'quest.min_change'),
            ('min_change over 1', {'min_change': 1.5}, 'quest.min_change'),
            ('min_chars zero', {'min_chars': 0}, 'quest.min_chars'),
        ]
        for label, change, text in cases:
            with self.subTest(label=label):
                sec = {'roi': 'quest'}
                sec.update(change)
                self.assertProblem(card({'quest': sec}), text)

    def test_choice_rejections(self):
        cases = [
            ('control missing', {}, 'choice.control'),
            ('control null', {'control': 'crouch'}, 'choice.control'),
            ('control unknown', {'control': 'fly'}, 'choice.control'),
            ('cooldown zero', {'control': 'interact', 'cooldown_ms': 0}, 'choice.cooldown_ms'),
            ('repeat_max zero', {'control': 'interact', 'repeat_max': 0}, 'choice.repeat_max'),
        ]
        for label, sec, text in cases:
            with self.subTest(label=label):
                self.assertProblem(card({'choice': sec}), text)

    def test_marker_rejections(self):
        for k in ('align_deg', 'turn_gain', 'forward_ms'):
            for bad in (0, -1, 'x'):
                with self.subTest(key=k, value=bad):
                    self.assertProblem(card({'marker': {k: bad}}, quest_marker=MARKER), f'marker.{k}')

    def test_marker_needs_quest_marker_perception(self):
        self.assertProblem(card({'marker': {}}), 'perception.quest_marker가 필요')
        d = card({'marker': {}})
        d['perception'] = {'quest_marker': None}
        self.assertProblem(d, 'perception.quest_marker가 필요')

    def test_section_must_be_object(self):
        self.assertProblem(card({'quest': 'quest'}), 'mission.quest: 객체가 아님')

    # ---------------------------------------------------------- quest_marker 거부

    def with_marker(self, **change):
        spec = copy.deepcopy(MARKER)
        spec.update(change)
        return card(None, quest_marker=spec)

    def test_quest_marker_rejections(self):
        cases = [
            ('hsv_lo bad', {'hsv_lo': [15, 120]}, 'hsv_lo'),
            ('hsv_hi out of range', {'hsv_hi': [200, 255, 255]}, 'hsv_hi'),
            ('lo > hi', {'hsv_lo': [40, 120, 170]}, 'hsv_lo가 hsv_hi보다'),
            ('size_px one', {'size_px': [10]}, 'size_px'),
            ('size_px reversed', {'size_px': [20, 10]}, 'size_px'),
            ('size_px zero', {'size_px': [0, 10]}, 'size_px'),
            ('hfov zero', {'hfov_deg': 0}, 'hfov_deg'),
            ('hfov str', {'hfov_deg': '80'}, 'hfov_deg'),
            ('ref_width zero', {'ref_width': 0}, 'ref_width'),
            ('aspect reversed', {'aspect': [1.3, 0.7]}, 'aspect'),
            ('min_fill over 1', {'min_fill': 1.5}, 'min_fill'),
            ('min_hole negative', {'min_hole': -0.1}, 'min_hole'),
            ('exclude bad rect', {'exclude': [[0, 0, 1]]}, 'exclude'),
            ('exclude not list', {'exclude': [0, 0, 1, 1]}, 'exclude'),
            ('edge_margin 0.5', {'edge_margin': 0.5}, 'edge_margin'),
            ('behind_y zero', {'behind_y': 0}, 'behind_y'),
        ]
        for label, change, text in cases:
            with self.subTest(label=label):
                self.assertProblem(self.with_marker(**change), text)

    def test_quest_marker_required_keys(self):
        for k in MARKER:
            with self.subTest(missing=k):
                spec = copy.deepcopy(MARKER)
                del spec[k]
                self.assertProblem(card(None, quest_marker=spec), f'quest_marker.{k}' if k != 'hsv_lo' else 'hsv_lo')

    def test_quest_marker_not_object(self):
        self.assertProblem(card(None, quest_marker=[1]), 'perception.quest_marker: 객체가 아님')

    # ---------------------------------------------------------- combat 거부

    def with_combat(self, check=None, **top):
        spec = copy.deepcopy(COMBAT)
        if check is not None:
            spec['checks'][0].update(check)
        spec.update(top)
        return card(None, combat=spec)

    def test_combat_rejections(self):
        cases = [
            ('checks empty', {'checks': []}, None, 'checks'),
            ('checks not list', {'checks': {}}, None, 'checks'),
            ('check not object', {'checks': [1]}, None, 'checks[0]'),
            ('rect bad', {}, {'rect': [0.6, 0.9, 0.4, 0.95]}, 'rect'),
            ('gt over 1', {}, {'gt': 1.5}, 'gt'),
            ('ranges empty', {}, {'ranges': []}, 'ranges'),
            ('range not pair', {}, {'ranges': [[[0, 0, 0]]]}, 'ranges[0]'),
            ('range hue over', {}, {'ranges': [[[0, 0, 0], [200, 255, 255]]]}, 'ranges[0]'),
            ('range lo > hi', {}, {'ranges': [[[10, 0, 0], [5, 255, 255]]]}, 'ranges[0]'),
            ('on_frames zero', {'on_frames': 0}, None, 'on_frames'),
            ('off_frames float', {'off_frames': 2.5}, None, 'off_frames'),
        ]
        for label, top, check, text in cases:
            with self.subTest(label=label):
                self.assertProblem(self.with_combat(check, **top), text)

    def test_combat_gt_is_required(self):
        spec = copy.deepcopy(COMBAT)
        del spec['checks'][0]['gt']
        self.assertProblem(card(None, combat=spec), 'gt')

    def test_combat_not_object(self):
        self.assertProblem(card(None, combat=[1]), 'perception.combat: 객체가 아님')

    # ---------------------------------------------------------- 조회

    def test_absent_sections_give_none(self):
        c = GameCard.from_dict(copy.deepcopy(VIRTUAL_CARD))
        self.assertIsNone(c.mission())
        self.assertIsNone(c.quest_marker())
        self.assertIsNone(c.combat_hud())

    def test_mission_fills_defaults_and_keeps_only_present_sections(self):
        c = GameCard.from_dict(card({'prompt': {'roi': 'prompt', 'control': 'interact'},
                                     'marker': {'align_deg': 45}}, quest_marker=MARKER))
        m = c.mission()
        self.assertEqual(set(m), {'prompt', 'marker'})
        self.assertEqual(m['prompt'], {'roi': 'prompt', 'control': 'interact', 'min_chars': 3, 'fresh_ms': 1500,
                                       'retry_ms': 1500, 'tries': 2, 'block_ms': 60000})
        self.assertEqual(m['marker'], {'align_deg': 45, 'turn_gain': 0.8, 'forward_ms': 700})

    def test_mission_defaults_for_quest_and_choice(self):
        m = GameCard.from_dict(card({'quest': {'roi': 'quest'}, 'choice': {'control': 'interact'}})).mission()
        self.assertEqual(m['quest'], {'roi': 'quest', 'stable_reads': 2, 'min_change': 0.25, 'min_chars': 6})
        self.assertEqual(m['choice'], {'control': 'interact', 'cooldown_ms': 1200, 'repeat_max': 4})

    def test_mission_explicit_values_win_and_lists_survive(self):
        m = GameCard.from_dict(card(FULL_MISSION, quest_marker=MARKER)).mission()
        self.assertEqual(m['prompt']['deny'], ['disabled'])
        self.assertEqual(m['prompt']['allow'], ['talk'])
        self.assertEqual(m['marker'], {'align_deg': 30, 'turn_gain': 0.8, 'forward_ms': 700})

    def test_quest_marker_fills_defaults(self):
        q = GameCard.from_dict(card(None, quest_marker=MARKER)).quest_marker()
        self.assertEqual(q, {**MARKER, 'ref_width': 1280, 'aspect': [0.75, 1.33], 'min_fill': 0.6, 'min_hole': 0.0,
                             'exclude': [], 'edge_margin': 0.035, 'behind_y': 0.9})

    def test_combat_hud_fills_defaults(self):
        h = GameCard.from_dict(card(None, combat=COMBAT)).combat_hud()
        self.assertEqual(h['on_frames'], 3)
        self.assertEqual(h['off_frames'], 10)
        self.assertEqual(h['checks'], COMBAT['checks'])

    def test_lookups_return_deep_copies(self):
        c = GameCard.from_dict(card(FULL_MISSION, quest_marker=MARKER, combat=COMBAT))
        c.mission()['prompt']['deny'].append('x')
        c.quest_marker()['aspect'].append(9)
        c.quest_marker()['exclude'].append([0, 0, 1, 1])
        c.combat_hud()['checks'][0]['ranges'].clear()
        self.assertEqual(c.mission()['prompt']['deny'], ['disabled'])
        self.assertEqual(c.quest_marker()['aspect'], [0.75, 1.33])
        self.assertEqual(c.quest_marker()['exclude'], [])
        self.assertEqual(len(c.combat_hud()['checks'][0]['ranges']), 2)

    def test_card_error_on_bad_mission(self):
        with self.assertRaises(CardError):
            GameCard.from_dict(card({'prompt': {'roi': 'nope', 'control': 'interact'}}))

    # ---------------------------------------------------------- 기존 카드

    def test_existing_cards_still_pass_and_have_no_mission(self):
        paths = sorted(GAMES.glob('*/gamecard.json'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(game=path.parent.name):
                c = GameCard.load(path)
                if path.parent.name != 'cyberpunk2077':        # 사이버펑크 카드는 U1이 mission 절을 더한다
                    self.assertIsNone(c.mission())
                    self.assertIsNone(c.quest_marker())
                    self.assertIsNone(c.combat_hud())


if __name__ == '__main__':
    unittest.main()
