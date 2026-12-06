"""미션 행동 카드 키(U0) 시험: screen.text_rois, mission, perception.quest_marker, perception.combat의
검증·조회 기본값, 새 사건 등록, 기존 카드가 그대로 통과하는지."""
import copy
import json
import unittest
from pathlib import Path

from agent.contracts import CARD_KEYS, EVENT_DATA, EVENT_KINDS
from agent.tests.test_combat_card import ENEMY as ENEMY_MARKER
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
            ('blocked_ms zero', {'blocked_ms': 0}, 'quest.blocked_ms'),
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
                    self.assertIsNone(c.marker_dist())


DIST = {'box_px': [-24, 10, 24, 27], 'scale': 5, 'level': 0.75}


class MarkerDistCardTest(unittest.TestCase):
    """perception.marker_dist와 mission.marker.near_m 카드 키, objective_dist 등록."""

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def dist_card(self, mission=None, **change):
        spec = copy.deepcopy(DIST)
        spec.update(change)
        return card(mission, quest_marker=MARKER, marker_dist=spec)

    def test_registered(self):
        self.assertIn('objective_dist', EVENT_KINDS)
        self.assertEqual(EVENT_DATA['objective_dist'], 'm, raw, t_ns')
        self.assertIsNone(validate_event({'t_ns': 1, 'src': 'perception', 'kind': 'objective_dist',
                                          'session': 's', 'data': {}}))
        self.assertIn('perception.marker_dist', CARD_KEYS)

    def test_valid_card_and_defaults(self):
        c = GameCard.from_dict(self.dist_card({'marker': {'near_m': 50}}))
        self.assertEqual(c.marker_dist(), {'box_px': [-24, 10, 24, 27], 'ref_width': 1280, 'scale': 5, 'level': 0.75,
                                           'chars': '0123456789M', 'pattern': r'^(\d{1,4})M$', 'hz': 2.0})
        self.assertEqual(c.mission()['marker']['near_m'], 50)

    def test_empty_section_takes_all_defaults(self):
        c = GameCard.from_dict(card(None, quest_marker=MARKER, marker_dist={}))
        self.assertEqual(c.marker_dist()['box_px'], [-24, 10, 24, 27])
        self.assertEqual(c.marker_dist()['scale'], 5)

    def test_absent_or_null_gives_none(self):
        self.assertIsNone(GameCard.from_dict(card(None, quest_marker=MARKER)).marker_dist())
        self.assertIsNone(GameCard.from_dict(card(None, quest_marker=MARKER, marker_dist=None)).marker_dist())

    def test_lookup_is_a_deep_copy(self):
        c = GameCard.from_dict(self.dist_card())
        c.marker_dist()['box_px'].append(9)
        self.assertEqual(c.marker_dist()['box_px'], [-24, 10, 24, 27])

    def test_rejections(self):
        cases = [
            ('box short', {'box_px': [-24, 10, 24]}, 'box_px'),
            ('box x reversed', {'box_px': [24, 10, -24, 27]}, 'box_px'),
            ('box y equal', {'box_px': [-24, 10, 24, 10]}, 'box_px'),
            ('box str', {'box_px': ['a', 10, 24, 27]}, 'box_px'),
            ('scale zero', {'scale': 0}, 'scale'),
            ('scale 11', {'scale': 11}, 'scale'),
            ('scale float', {'scale': 2.5}, 'scale'),
            ('level zero', {'level': 0}, 'level'),
            ('level one', {'level': 1}, 'level'),
            ('level str', {'level': 'x'}, 'level'),
            ('chars empty', {'chars': ''}, 'chars'),
            ('chars list', {'chars': ['M']}, 'chars'),
            ('pattern no group', {'pattern': r'^\d+M$'}, 'pattern'),
            ('pattern two groups', {'pattern': r'^(\d+)(M)$'}, 'pattern'),
            ('pattern broken', {'pattern': '^(\d+M$'}, 'pattern'),
            ('pattern not str', {'pattern': 5}, 'pattern'),
            ('hz zero', {'hz': 0}, 'hz'),
            ('ref_width zero', {'ref_width': 0}, 'ref_width'),
            ('grid zero', {'grid_m': 0}, 'grid_m'),
            ('grid float', {'grid_m': 2.5}, 'grid_m'),
            ('grid_from negative', {'grid_from_m': -1}, 'grid_from_m'),
            ('grid_from str', {'grid_from_m': 'x'}, 'grid_from_m'),
        ]
        for label, change, text in cases:
            with self.subTest(label=label):
                self.assertProblem(self.dist_card(**change), f'marker_dist.{text}')

    def test_grid_accepted(self):
        self.assertEqual(validate_card(self.dist_card(grid_m=25, grid_from_m=100)), [])
        self.assertEqual(validate_card(self.dist_card(grid_m=None)), [])

    def test_not_object(self):
        self.assertProblem(card(None, quest_marker=MARKER, marker_dist=[1]), 'perception.marker_dist: 객체가 아님')

    def test_needs_quest_marker(self):
        self.assertProblem(card(None, marker_dist=copy.deepcopy(DIST)), 'perception.marker_dist: perception.quest_marker가 필요')
        d = card(None, quest_marker=None, marker_dist=copy.deepcopy(DIST))
        self.assertProblem(d, 'perception.quest_marker가 필요')

    def test_near_m_needs_marker_dist(self):
        d = card({'marker': {'near_m': 50}}, quest_marker=MARKER)
        self.assertProblem(d, 'mission.marker.near_m: perception.marker_dist가 필요')
        d['perception']['marker_dist'] = None
        self.assertProblem(d, 'mission.marker.near_m: perception.marker_dist가 필요')

    def test_marker_without_near_m_needs_no_dist(self):
        self.assertEqual(validate_card(card({'marker': {}}, quest_marker=MARKER)), [])

    def test_near_m_rejections(self):
        for bad in (0, -5, 'x'):
            with self.subTest(value=bad):
                self.assertProblem(self.dist_card({'marker': {'near_m': bad}}), 'marker.near_m')
        self.assertEqual(validate_card(self.dist_card({'marker': {'near_m': 12.5}})), [])

    def test_cyberpunk_card_validates_with_filled_defaults(self):
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        d = c.marker_dist()
        self.assertEqual((d['box_px'], d['scale'], d['level']), ([-24, 10, 24, 27], 5, 0.75))
        self.assertEqual((d['ref_width'], d['chars'], d['hz']), (1280, '0123456789M', 2.0))
        self.assertEqual(c.mission()['marker']['near_m'], 50)

    def test_cyberpunk_card_presses_only_conversation_prompts(self):
        # 24차(20261205-080558): NPC 앞 '[F] Continue conversation'을 누르는 가지가 없어 M4에서 맴돌았다
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        p = c.mission()['prompt']
        self.assertEqual((p['roi'], p['control'], p['allow']), ('prompt', 'advance', ['continue', 'conversation', 'talk']))
        self.assertEqual(c.control('advance')['key'], 'f')
        self.assertEqual(validate_card(json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8'))), [])

    def test_cyberpunk_card_presses_the_key_box_within_50_m(self):
        # 25차(20261205-082910): 2 Hz OCR이 0.3~0.5초 안내를 놓쳤다. 키 상자 템플릿은 빠른 지각이 매 프레임 본다
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        self.assertEqual(c.mission()['prompt']['cue_m'], 50)
        cue_x = c.mission()['prompt']['cue_x']                     # 30차: Talk(0.497)과 Continue conversation(0.431)을 가른다
        self.assertEqual((cue_x['origin'], cue_x['step']), (0.431, 0.066))
        cue = c.prompt_cue()
        self.assertEqual((cue['template'], cue['gt']), ('templates/dialogue_f_key.png', 0.7))
        self.assertTrue((c.base_dir / cue['template']).is_file())

    # ---------------------------------------------------------- prompt_cue

    CUE = {'template': 'key.png', 'rect': [0.4, 0.77, 0.5, 0.87]}

    def test_prompt_cue_passes_and_fills_defaults(self):
        d = card({'prompt': {'roi': 'prompt', 'control': 'interact', 'cue_m': 50}}, prompt_cue=self.CUE)
        self.assertEqual(validate_card(d), [])
        self.assertEqual(GameCard.from_dict(d).prompt_cue(), dict(self.CUE, gt=0.7, ref_width=1280, deny_gt=0.1))
        red = dict(self.CUE, deny_ranges=[[[0, 90, 90], [10, 255, 255]]], deny_gt=0.2)
        self.assertEqual(validate_card(card(None, prompt_cue=red)), [])
        self.assertIsNone(GameCard.from_dict(card(None)).prompt_cue())
        self.assertIn('perception.prompt_cue', CARD_KEYS)

    def test_prompt_cue_rejections(self):
        for text, spec in (
            ('perception.prompt_cue: 객체가 아님', [1]),
            ('perception.prompt_cue.template', {'rect': self.CUE['rect']}),
            ('perception.prompt_cue.template', dict(self.CUE, template='')),
            ('perception.prompt_cue.rect', {'template': 'key.png'}),
            ('perception.prompt_cue.rect', dict(self.CUE, rect=[0.5, 0, 0.4, 1])),
            ('perception.prompt_cue.gt', dict(self.CUE, gt=1.5)),
            ('perception.prompt_cue.gt', dict(self.CUE, gt='x')),
            ('perception.prompt_cue.ref_width', dict(self.CUE, ref_width=0)),
            ('perception.prompt_cue.ref_width', dict(self.CUE, ref_width=1280.5)),
            ('perception.prompt_cue.deny_ranges', dict(self.CUE, deny_ranges=[])),
            ('perception.prompt_cue.deny_ranges[0]', dict(self.CUE, deny_ranges=[[[0, 90, 90]]])),
            ('perception.prompt_cue.deny_ranges[0]', dict(self.CUE, deny_ranges=[[[0, 90, 90], [180, 255, 255]]])),
            ('perception.prompt_cue.deny_ranges[0]: lo가 hi보다', dict(self.CUE, deny_ranges=[[[170, 90, 90], [10, 255, 255]]])),
            ('perception.prompt_cue.deny_gt', dict(self.CUE, deny_gt=-0.1)),
        ):
            with self.subTest(text=text, spec=spec):
                self.assertProblem(card(None, prompt_cue=spec), text)

    # ---------------------------------------------------------- talk_hold, talk_cue

    def test_talk_hold_events_registered(self):
        for kind, keys in (('talk_hold_start', 'cause, objective'), ('talk_hold_end', 'reason, ms')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual(EVENT_DATA[kind], keys)
        self.assertIn('perception.talk_cue', CARD_KEYS)
        self.assertIn('talk_hold', CARD_KEYS['mission'])

    def test_talk_hold_alone_passes_and_takes_defaults(self):
        d = card({'talk_hold': {}})
        self.assertEqual(validate_card(d), [])
        self.assertEqual(GameCard.from_dict(d).mission(), {'talk_hold': {'idle_ms': 20000, 'max_ms': 180000, 'confirm_ms': 10000,
                                                                         'block_ms': [60000, 120000, 300000]}})

    def test_talk_hold_rejections(self):
        for key, bad in (('idle_ms', 0), ('idle_ms', 'x'), ('max_ms', -1), ('max_ms', True), ('confirm_ms', 0), ('block_ms', 'x'),
                         ('block_ms', []), ('block_ms', [60000, 0]), ('block_ms', 60000)):
            with self.subTest(key=key, bad=bad):
                self.assertProblem(card({'talk_hold': {key: bad}}), f'mission.talk_hold.{key}')

    def test_talk_cue_uses_the_prompt_cue_checks(self):
        self.assertEqual(validate_card(card(None, talk_cue=self.CUE)), [])
        self.assertEqual(GameCard.from_dict(card(None, talk_cue=self.CUE)).talk_cue(),
                         dict(self.CUE, gt=0.7, ref_width=1280, deny_gt=0.1))
        self.assertIsNone(GameCard.from_dict(card(None)).talk_cue())
        self.assertProblem(card(None, talk_cue={'rect': self.CUE['rect']}), 'perception.talk_cue.template')
        self.assertProblem(card(None, talk_cue=dict(self.CUE, gt=2)), 'perception.talk_cue.gt')

    def test_talk_sub_uses_the_combat_checks(self):
        sub = {'checks': [{'rect': [0.25, 0.9, 0.75, 0.95], 'ranges': [[[80, 80, 150], [100, 255, 255]]], 'gt': 0.01}]}
        self.assertEqual(validate_card(card(None, talk_sub=sub)), [])
        self.assertEqual(GameCard.from_dict(card(None, talk_sub=sub)).talk_sub(), dict(sub, on_frames=3, off_frames=10))
        self.assertIsNone(GameCard.from_dict(card(None)).talk_sub())
        self.assertProblem(card(None, talk_sub={}), 'perception.talk_sub.checks')
        self.assertProblem(card(None, talk_sub=dict(sub, on_frames=0)), 'perception.talk_sub.on_frames')
        self.assertIn('perception.talk_sub', CARD_KEYS)

    def test_cyberpunk_card_holds_talks(self):
        # 26차(20261205-085507): 선택지 F 뒤 걸어 나가 대사가 끊겼다
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        self.assertEqual(c.mission()['talk_hold'], {'idle_ms': 20000, 'max_ms': 180000, 'confirm_ms': 10000,
                                                    'block_ms': [60000, 120000, 300000]})
        self.assertTrue((c.base_dir / c.talk_cue()['template']).is_file())
        self.assertEqual([chk['gt'] for chk in c.talk_sub()['checks']], [0.01, 0.002])

    # ---------------------------------------------------------- damage, hp_bar, burn_cue

    HP = {'checks': [{'rect': [0.05, 0.045, 0.195, 0.068], 'ranges': [[[0, 120, 150], [10, 255, 255]]], 'gt': 0.2}]}

    def test_damage_events_and_keys_registered(self):
        for kind, keys in (('damage_reflex_start', 'cause'), ('damage_reflex_end', 'reason, ms')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual(EVENT_DATA[kind], keys)
        for key in ('perception.hp_bar', 'perception.burn_cue'):
            self.assertIn(key, CARD_KEYS)
        self.assertIn('damage', CARD_KEYS['mission'])

    def test_damage_passes_with_combat_and_one_damage_sign_and_takes_defaults(self):
        for sign in ({'hp_bar': self.HP}, {'burn_cue': self.CUE}, {'hp_bar': self.HP, 'burn_cue': self.CUE}):
            with self.subTest(sign=list(sign)):
                d = card({'damage': {}}, combat=COMBAT, **sign)
                self.assertEqual(validate_card(d), [])
                self.assertEqual(GameCard.from_dict(d).mission(),
                                 {'damage': {'back_ms': 1500, 'forward_ms': 2500, 'refractory_ms': 6000}})

    def test_damage_needs_the_combat_signal_and_a_damage_sign(self):
        # 전투 신호가 없으면 전투 중 피해에도 반사가 돌아 전투 가지와 겹친다
        self.assertProblem(card({'damage': {}}, hp_bar=self.HP), 'mission.damage: perception.combat이 필요함')
        self.assertProblem(card({'damage': {}}, combat=COMBAT), 'mission.damage: perception.hp_bar·burn_cue 중 하나 이상이 필요함')

    def test_damage_rejections(self):
        for key, bad in (('back_ms', 0), ('forward_ms', 'x'), ('refractory_ms', -1), ('back_ms', True)):
            with self.subTest(key=key, bad=bad):
                self.assertProblem(card({'damage': {key: bad}}, combat=COMBAT, hp_bar=self.HP), f'mission.damage.{key}')

    def test_hp_number_section(self):
        spec = {'rect': [0.192, 0.045, 0.24, 0.085], 'template': 'templates/hp_digits.png', 'max_hp': 200}
        self.assertIn('perception.hp_number', CARD_KEYS)
        self.assertEqual(validate_card(card(None, hp_number=spec)), [])
        self.assertEqual(GameCard.from_dict(card(None, hp_number=spec)).hp_number(),
                         dict(spec, ref_width=1280, level=0.6, match_min=0.75, tol=3, stale_reads=20))
        self.assertIsNone(GameCard.from_dict(card(None)).hp_number())
        for key, bad in (('rect', [0, 0, 2, 1]), ('template', ''), ('max_hp', 0), ('max_hp', 1.5), ('level', 1),
                         ('match_min', 0), ('tol', -1), ('stale_reads', 0), ('ref_width', 0)):
            with self.subTest(key=key, bad=bad):
                self.assertProblem(card(None, hp_number=dict(spec, **{key: bad})), f'perception.hp_number.{key}')

    def test_hp_bar_and_burn_cue_use_the_combat_and_prompt_cue_checks(self):
        self.assertEqual(GameCard.from_dict(card(None, hp_bar=self.HP)).hp_bar(), dict(self.HP, on_frames=3, off_frames=10))
        self.assertEqual(GameCard.from_dict(card(None, burn_cue=self.CUE)).burn_cue(),
                         dict(self.CUE, gt=0.7, ref_width=1280, deny_gt=0.1))
        self.assertIsNone(GameCard.from_dict(card(None)).hp_bar())
        self.assertIsNone(GameCard.from_dict(card(None)).burn_cue())
        self.assertProblem(card(None, hp_bar={}), 'perception.hp_bar.checks')
        self.assertProblem(card(None, burn_cue={'rect': self.CUE['rect']}), 'perception.burn_cue.template')

    def test_cyberpunk_card_backs_off_from_fire(self):
        # 24차(20261205-080558) 577~676초: 불타는 밴 문틀에 붙어 서서 체력 198→79
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        self.assertEqual(c.mission()['damage'], {'back_ms': 1500, 'forward_ms': 2500, 'refractory_ms': 6000})
        self.assertTrue((c.base_dir / c.burn_cue()['template']).is_file())
        self.assertEqual((c.burn_cue()['gt'], c.hp_bar()['checks'][0]['gt']), (0.8, 0.2))
        self.assertIsNotNone(c.combat_hud())

    # ---------------------------------------------------------- retreat

    def test_retreat_events_and_keys_registered(self):
        for kind, keys in (('weapon_draw', 'ms'), ('retreat_start', 'n, deg, src'), ('retreat_end', 'reason, ms'), ('combat_hold_timeout', 'ms'),
                           ('heal_tap', 'n')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual(EVENT_DATA[kind], keys)
        self.assertIn('retreat', CARD_KEYS['mission'])

    def test_retreat_passes_with_combat_and_takes_defaults(self):
        d = card({'combat': {'fire_key': 'mouse_left'}, 'retreat': {}}, combat=COMBAT, enemy_marker=ENEMY_MARKER)
        self.assertEqual(validate_card(d), [])
        self.assertEqual(GameCard.from_dict(d).mission()['retreat'], {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3,
                                                                      'hold_max_ms': 45000})

    def test_retreat_needs_combat_and_positive_values(self):
        self.assertProblem(card({'retreat': {}}), 'mission.retreat: mission.combat이 필요함')
        for key, bad in (('run_ms', 0), ('settle_ms', 'x'), ('max_retreats', 1.5), ('max_retreats', 0), ('hold_max_ms', 0)):
            with self.subTest(key=key, bad=bad):
                self.assertProblem(card({'retreat': {key: bad}}), f'mission.retreat.{key}')

    def test_retreat_heal_key_and_max_taps(self):
        base = {'combat': {'fire_key': 'mouse_left'}}
        ok = card({**base, 'retreat': {'heal': {'key': 'x'}}}, combat=COMBAT, enemy_marker=ENEMY_MARKER)
        self.assertEqual(validate_card(ok), [])
        for heal in ({'key': 'mouse_left'}, {'key': ''}, {'key': 'enter'}, {}, 'x'):
            with self.subTest(heal=heal):
                self.assertProblem(card({**base, 'retreat': {'heal': heal}}, combat=COMBAT, enemy_marker=ENEMY_MARKER),
                                   'mission.retreat.heal.key')
        for bad in (0, 1.5, 'x'):
            with self.subTest(max_taps=bad):
                self.assertProblem(card({**base, 'retreat': {'heal': {'key': 'x', 'max_taps': bad}}}, combat=COMBAT,
                                        enemy_marker=ENEMY_MARKER), 'mission.retreat.heal.max_taps')
        ok = card({**base, 'retreat': {'heal': {'key': 'x', 'at_ms': [1500, 3000], 'tap_ms': 150}}}, combat=COMBAT,
                  enemy_marker=ENEMY_MARKER)
        self.assertEqual(validate_card(ok), [])
        for bad in ([], [0], [1500, -1], [True], 'x', 1500):
            with self.subTest(at_ms=bad):
                self.assertProblem(card({**base, 'retreat': {'heal': {'key': 'x', 'at_ms': bad}}}, combat=COMBAT,
                                        enemy_marker=ENEMY_MARKER), 'mission.retreat.heal.at_ms')
        ok = card({**base, 'retreat': {'heal': {'key': 'x', 'hp_frac': 0.6, 'min_gap_ms': 2000}}}, combat=COMBAT,
                  enemy_marker=ENEMY_MARKER)
        self.assertEqual(validate_card(ok), [])
        for bad in (0, 1, 1.5, 'x', True):
            with self.subTest(hp_frac=bad):
                self.assertProblem(card({**base, 'retreat': {'heal': {'key': 'x', 'hp_frac': bad}}}, combat=COMBAT,
                                        enemy_marker=ENEMY_MARKER), 'mission.retreat.heal.hp_frac')
        for bad in (0, -1, 'x'):
            with self.subTest(min_gap_ms=bad):
                self.assertProblem(card({**base, 'retreat': {'heal': {'key': 'x', 'min_gap_ms': bad}}}, combat=COMBAT,
                                        enemy_marker=ENEMY_MARKER), 'mission.retreat.heal.min_gap_ms')
        for bad in (0, -5, 'x'):
            with self.subTest(tap_ms=bad):
                self.assertProblem(card({**base, 'retreat': {'heal': {'key': 'x', 'tap_ms': bad}}}, combat=COMBAT,
                                        enemy_marker=ENEMY_MARKER), 'mission.retreat.heal.tap_ms')
        ok = card({**base, 'retreat': {'heal': {'key': 'x', 'confirm_reads': 1, 'read_gap_ms': 5000}}}, combat=COMBAT,
                  enemy_marker=ENEMY_MARKER)
        self.assertEqual(validate_card(ok), [])
        for k, bad in (('confirm_reads', 0), ('confirm_reads', 1.5), ('confirm_reads', True), ('confirm_reads', 'x'),
                       ('confirm_reads', None), ('read_gap_ms', 0), ('read_gap_ms', -1), ('read_gap_ms', 'x')):
            with self.subTest(k=k, bad=bad):
                self.assertProblem(card({**base, 'retreat': {'heal': {'key': 'x', k: bad}}}, combat=COMBAT,
                                        enemy_marker=ENEMY_MARKER), f'mission.retreat.heal.{k}')

    def test_breakaway_values_are_checked(self):
        base = {'combat': {'fire_key': 'mouse_left'}}
        ok = card({**base, 'retreat': {'breakaway': {'deaths': 2, 'run_ms': 10000, 'reset_ms': 120000, 'death_ms': 15000}}},
                  combat=COMBAT, enemy_marker=ENEMY_MARKER)
        self.assertEqual([p for p in validate_card(ok) if "breakaway" in p], [])
        for k, bad in (('deaths', 0), ('deaths', 1.5), ('run_ms', 0), ('reset_ms', -1), ('death_ms', 'x')):
            with self.subTest(k=k, bad=bad):
                self.assertProblem(card({**base, 'retreat': {'breakaway': {k: bad}}}, combat=COMBAT,
                                        enemy_marker=ENEMY_MARKER), f'mission.retreat.breakaway.{k}')
        self.assertProblem(card({**base, 'retreat': {'breakaway': 3}}, combat=COMBAT, enemy_marker=ENEMY_MARKER),
                           'mission.retreat.breakaway')

    def test_stealth_values_are_checked(self):
        # 12-05 Head(H): 웅크리기 키는 mission.stealth에 둔다(controls가 아니다). 전투 신호로 진 전투를 센다
        ok = {'key': 'c', 'deaths': 2, 'tap_ms': 150, 'settle_ms': 1000, 'block': ['jump']}
        q = {'roi': 'quest'}
        self.assertEqual(validate_card(card({'stealth': ok, 'quest': q}, combat=COMBAT)), [])
        self.assertProblem(card({'stealth': ok, 'quest': q}), 'mission.stealth: perception.combat이 필요함')
        self.assertProblem(card({'stealth': ok}, combat=COMBAT), 'mission.stealth: mission.quest가 필요함')
        self.assertProblem(card({'stealth': dict(ok, key='space'), 'quest': q}, combat=COMBAT),
                           'mission.stealth.key: block 조작의 키와 같으면')
        self.assertEqual(validate_card(card({'stealth': dict(ok, deaths=0, restore_ms=3000, cooldown_ms=10000, max_taps=5),
                                             'quest': q}, combat=COMBAT)), [])     # 12-05 Head: deaths 0은 첫 목숨부터
        for k, bad in (('key', None), ('key', ''), ('key', 'mouse_left'), ('key', 'enter'), ('deaths', -1), ('deaths', 1.5),
                       ('tap_ms', 0), ('settle_ms', 'x'), ('block', 'jump'), ('block', ['fly']), ('block', ['crouch']),
                       ('restore_ms', 0), ('cooldown_ms', 'x'), ('max_taps', 0), ('max_taps', 2.5)):
            with self.subTest(k=k, bad=bad):
                sec = dict(ok)
                if bad is None:
                    sec.pop(k)
                else:
                    sec[k] = bad
                self.assertProblem(card({'stealth': sec, 'quest': q}, combat=COMBAT), f'mission.stealth.{k}')
        self.assertEqual(GameCard.from_dict(card({'stealth': {'key': 'c'}, 'quest': q}, combat=COMBAT)).mission()['stealth'],
                         {'key': 'c', 'deaths': 2, 'tap_ms': 150, 'settle_ms': 1000, 'block': ['sprint'], 'restore_ms': 3000,
                          'cooldown_ms': 10000, 'max_taps': 5})

    def test_stance_section(self):
        spec = {'rect': [0.944, 0.915, 0.968, 0.995], 'stand_h': [36, 48], 'crouch_h': [18, 28]}
        self.assertIn('perception.stance', CARD_KEYS)
        self.assertEqual(validate_card(card(None, stance=spec)), [])
        self.assertEqual(GameCard.from_dict(card(None, stance=spec)).stance(),
                         dict(spec, ref_width=1280, red_min=140, max_w=20, confirm=2, stale_reads=10))
        self.assertIsNone(GameCard.from_dict(card(None)).stance())
        for key, bad in (('rect', None), ('rect', [0, 0, 2, 1]), ('stand_h', None), ('stand_h', [0, 40]), ('crouch_h', 5),
                         ('crouch_h', [18, 36]), ('ref_width', 0), ('confirm', 1.5), ('stale_reads', 0), ('red_min', 256),
                         ('max_w', 0)):
            with self.subTest(key=key, bad=bad):
                sec = dict(spec)
                if bad is None:
                    sec.pop(key)
                else:
                    sec[key] = bad
                self.assertProblem(card(None, stance=sec), f'perception.stance.{key}')

    def test_cyberpunk_card_crouches_after_two_lost_fights_and_reads_the_stance_icon(self):
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        st = dict(c.mission()['stealth'])
        st.pop('note')
        self.assertEqual(st, {'key': 'c', 'deaths': 2, 'tap_ms': 150, 'settle_ms': 1000, 'block': ['sprint'],
                              'restore_ms': 3000, 'cooldown_ms': 10000, 'max_taps': 5})   # 12-06: 연속 2번 진 뒤 다음 목숨부터(0이면 첫 틱부터 실행 내내 은신)
        self.assertEqual(c.control('crouch')['key'], 'c')                       # HUD 'Crouch [C]'와 같은 키
        stance = dict(c.stance())
        stance.pop('note')
        self.assertEqual(stance, {'rect': [0.944, 0.915, 0.968, 0.995], 'stand_h': [36, 48], 'crouch_h': [18, 28],
                                  'ref_width': 1280, 'red_min': 140, 'max_w': 20, 'confirm': 2, 'stale_reads': 10})

    def test_cyberpunk_card_retreats_in_combat(self):
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        retreat = dict(c.mission()['retreat'])
        heal = retreat.pop('heal')
        retreat.pop('note')
        relocate = retreat.pop('relocate')
        relocate.pop('note')
        self.assertEqual(relocate, {'stall_ms': 3000, 'strafe_ms': 1000, 'advance_ms': 2000})   # 12-05 Head U5
        breakaway = retreat.pop('breakaway')
        breakaway.pop('note')
        self.assertEqual(breakaway, {'near_m': 80, 'run_ms': 15000, 'max_per_combat': 2,
                                     'close_m': 15, 'close_deg': 60, 'stall_max': 4,   # R15 경로 쪽 돌파, deaths 없음. R17
                                     'close_max': 3, 'close_gap_ms': 3000, 'close_strafes_ms': [800, 1600, 2400]})   # R19
        self.assertEqual(retreat, {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000})
        self.assertEqual((heal['key'], heal['max_taps'], heal['at_ms'], heal['tap_ms']), ('x', 2, [1500, 3000], 150))
        self.assertEqual((heal['hp_frac'], heal['min_gap_ms']), (0.75, 8000))        # 12-05 Head WU-1 0.6→0.75: 확정이 늦다
        self.assertEqual((heal['confirm_reads'], heal['read_gap_ms']), (2, 5000))    # 12-06 U15: 못 읽으면 누르지 않는다
        hpn = c.hp_number()
        self.assertEqual((hpn['max_hp'], hpn['rect'], hpn['template']), (200, [0.192, 0.045, 0.24, 0.085], 'templates/hp_digits.png'))
        self.assertTrue((GAMES / 'cyberpunk2077' / hpn['template']).is_file())
        self.assertEqual(c.mission()['combat']['align_deg'], 5)                 # 12-05 2→5: 32차 교전 4번 사격 0발
        self.assertIsNone(c.control('heal'))                                    # SLM 기준선 행동 목록에 끼지 않는다
        self.assertEqual((c.mission()['combat']['engage_ms'], c.mission()['combat']['yield_ms']), (6000, 50))   # 12-05 Head WU-1
        self.assertEqual(c.control('sprint')['key'], 'shift')

    def test_cue_m_needs_prompt_cue_and_a_positive_number(self):
        self.assertProblem(card({'prompt': {'roi': 'prompt', 'control': 'interact', 'cue_m': 50}}),
                           'mission.prompt.cue_m: perception.prompt_cue가 필요함')
        self.assertProblem(card({'prompt': {'roi': 'prompt', 'control': 'interact', 'cue_m': 0}}, prompt_cue=self.CUE),
                           'mission.prompt.cue_m')

    def test_cue_x_needs_origin_in_0_1_and_a_positive_step(self):
        ok = {'roi': 'prompt', 'control': 'interact', 'cue_m': 50, 'cue_x': {'origin': 0.431, 'step': 0.066}}
        self.assertEqual(validate_card(card({'prompt': ok}, prompt_cue=self.CUE)), [])
        for bad in ({'origin': 1.5, 'step': 0.066}, {'origin': 0.4, 'step': 0}, {'step': 0.066}, 0.066):
            with self.subTest(bad=bad):
                self.assertProblem(card({'prompt': dict(ok, cue_x=bad)}, prompt_cue=self.CUE), 'mission.prompt.cue_x')


class DistBiasCardTest(unittest.TestCase):
    """mission.dist_bias 카드 키와 route_bias_set 사건 등록."""

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def bias_card(self, section):
        return card({'dist_bias': section}, quest_marker=MARKER, marker_dist=copy.deepcopy(DIST))

    def test_registered(self):
        self.assertIn('route_bias_set', EVENT_KINDS)
        self.assertEqual(EVENT_DATA['route_bias_set'].split('#')[0].strip(), 'id, src, deg, reason, m, ref_m')
        self.assertIsNone(validate_event({'t_ns': 1, 'src': 'mission', 'kind': 'route_bias_set',
                                          'session': 's', 'data': {}}))
        self.assertIn('dist_bias', CARD_KEYS['mission'])

    def test_empty_section_passes_and_takes_defaults(self):
        d = self.bias_card({})
        self.assertEqual(validate_card(d), [])
        self.assertEqual(GameCard.from_dict(d).mission()['dist_bias'],
                         {'step_m': 25, 'worse_hold_ms': 3000, 'turn_until_ms': 8000, 'keep_until_ms': 20000,
                          'turn_cooldown_ms': 15000, 'fresh_ms': 5000})

    def test_explicit_values_win(self):
        m = GameCard.from_dict(self.bias_card({'step_m': 10.5, 'fresh_ms': 100})).mission()['dist_bias']
        self.assertEqual((m['step_m'], m['fresh_ms'], m['worse_hold_ms']), (10.5, 100, 3000))

    def test_null_section_means_absent(self):
        d = self.bias_card(None)
        d['mission'] = {'marker': {}, 'dist_bias': None}
        self.assertNotIn('dist_bias', GameCard.from_dict(d).mission())

    def test_rejections(self):
        for key in ('step_m', 'worse_hold_ms', 'turn_until_ms', 'keep_until_ms', 'turn_cooldown_ms', 'fresh_ms'):
            for bad in (0, -5, 'x', True, None):
                with self.subTest(key=key, value=bad):
                    self.assertProblem(self.bias_card({key: bad}), f'dist_bias.{key}')

    def test_not_object(self):
        self.assertProblem(self.bias_card([1]), 'mission.dist_bias: 객체가 아님')

    def test_needs_marker_dist(self):
        d = card({'dist_bias': {}}, quest_marker=MARKER)
        self.assertProblem(d, 'mission.dist_bias: perception.marker_dist가 필요')
        d['perception']['marker_dist'] = None
        self.assertProblem(d, 'mission.dist_bias: perception.marker_dist가 필요')

    def test_cyberpunk_card_has_dist_bias(self):
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        self.assertEqual(c.mission()['dist_bias']['step_m'], 25)
        self.assertEqual(c.mission()['dist_bias']['worse_hold_ms'], 3000)


class LoopHeadingCardTest(unittest.TestCase):
    """mission.loop_heading 카드 키와 loop_heading_* 사건 등록."""

    DEFAULTS = {'offsets_deg': [-20, 20, -60, 60, -100, 100], 'loops': 2, 'loop_window_ms': 180000,
                'heading_ms': 25000, 'step_m': 25, 'far_m': 75, 'fail_hold_ms': 3000, 'fresh_ms': 5000,
                'settle_ms': 100, 'max_resend': 5, 'min_walk_ms': 10000, 'max_interrupts': 5, 'seek_deg': 60,
                'seek_behind_deg': 150, 'seek_ms': 2000, 'seek_turn_max_deg': 360, 'seek_max_sends': 12,
                'exhausted_reset_ms': 120000, 'exhausted_reset_ends': 4, 'objective_reset_m': 100, 'stall_ms': 75000,
                'stall_near_m': 100}

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def head_card(self, section):
        return card({'loop_heading': section}, quest_marker=MARKER, marker_dist=copy.deepcopy(DIST))

    def test_registered(self):
        for kind, keys in (('loop_heading_set', 'id, deg, offset, marker_bearing, m, start_m'),
                           ('loop_heading_result', 'id, ok, reason, m'),
                           ('loop_heading_retry', 'id, offset, cause, walk_ms, n'),
                           ('loop_heading_seek', 'id, deg, edge, marker_bearing, turned_deg'),
                           ('loop_heading_unseen', 'edge, turned_deg, sends, start_m'),
                           ('loop_heading_exhausted', 'tried, loops, start_m'),
                           ('loop_heading_rearm', 'cause, after_ms, ends, tried, exhausted'),
                           ('loop_heading_stall', 'stall_ms, min_m, m')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual(EVENT_DATA[kind].split('#')[0].strip(), keys)
                self.assertIsNone(validate_event({'t_ns': 1, 'src': 'mission', 'kind': kind, 'session': 's', 'data': {}}))
        self.assertIn('loop_heading', CARD_KEYS['mission'])

    def test_empty_section_passes_and_takes_defaults(self):
        d = self.head_card({})
        self.assertEqual(validate_card(d), [])
        self.assertEqual(GameCard.from_dict(d).mission()['loop_heading'], self.DEFAULTS)

    def test_explicit_values_win(self):
        m = GameCard.from_dict(self.head_card({'offsets_deg': [10, -10.5], 'loops': 3, 'step_m': 10.5})).mission()['loop_heading']
        self.assertEqual((m['offsets_deg'], m['loops'], m['step_m'], m['heading_ms']), ([10, -10.5], 3, 10.5, 25000))

    def test_null_section_means_absent(self):
        d = self.head_card(None)
        d['mission'] = {'marker': {}, 'loop_heading': None}
        self.assertNotIn('loop_heading', GameCard.from_dict(d).mission())

    def test_offsets_rejections(self):
        for bad in ([], 'x', None, [True], ['a'], [181], [-180.5], [float('nan')], [20, None]):
            with self.subTest(value=bad):
                self.assertProblem(self.head_card({'offsets_deg': bad}), 'loop_heading.offsets_deg')
        for ok in ([180], [-180, 0, 180.0]):
            self.assertEqual(validate_card(self.head_card({'offsets_deg': ok})), [])

    def test_number_rejections(self):
        for key in ('loop_window_ms', 'heading_ms', 'step_m', 'far_m', 'fail_hold_ms', 'fresh_ms', 'settle_ms', 'min_walk_ms',
                    'seek_deg', 'seek_behind_deg', 'seek_ms', 'seek_turn_max_deg', 'exhausted_reset_ms', 'objective_reset_m',
                    'stall_ms', 'stall_near_m', 'loops', 'max_resend', 'max_interrupts', 'seek_max_sends', 'exhausted_reset_ends'):
            for bad in (0, -5, 'x', True, None):
                with self.subTest(key=key, value=bad):
                    self.assertProblem(self.head_card({key: bad}), f'loop_heading.{key}')
        for key in ('loops', 'max_resend', 'max_interrupts', 'seek_max_sends', 'exhausted_reset_ends'):
            self.assertProblem(self.head_card({key: 1.5}), f'loop_heading.{key}')

    def test_not_object(self):
        self.assertProblem(self.head_card([1]), 'mission.loop_heading: 객체가 아님')

    def test_min_walk_must_be_under_half_the_heading(self):
        self.assertProblem(self.head_card({'heading_ms': 8000}), 'loop_heading.min_walk_ms')
        self.assertProblem(self.head_card({'min_walk_ms': 12500}), 'loop_heading.min_walk_ms')
        self.assertEqual(validate_card(self.head_card({'min_walk_ms': 12000})), [])

    def test_seek_angles_must_be_at_most_180(self):
        for key in ('seek_deg', 'seek_behind_deg'):
            self.assertProblem(self.head_card({key: 181}), f'loop_heading.{key}: 180 이하')
            self.assertEqual(validate_card(self.head_card({key: 180})), [])

    def test_needs_marker_dist_and_quest_marker(self):
        d = card({'loop_heading': {}}, quest_marker=MARKER)
        self.assertProblem(d, 'mission.loop_heading: perception.marker_dist가 필요')
        d = card({'loop_heading': {}}, marker_dist=copy.deepcopy(DIST))
        self.assertProblem(d, 'mission.loop_heading: perception.quest_marker가 필요')

    def test_cyberpunk_card_has_loop_heading(self):
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        self.assertEqual(c.mission()['loop_heading'], self.DEFAULTS)


class ReticleRedCardTest(unittest.TestCase):
    """12-05 Head U5c: 사이버펑크 카드의 mission.combat.reticle_red가 조회(mission())에서 그대로 나오고 발사 설정이 기본값으로 채워진다."""

    def test_cyberpunk_card_lookup_keeps_the_clause_next_to_the_filled_combat_defaults(self):
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        combat = c.mission()['combat']
        self.assertEqual(combat['reticle_red']['streak'], 2)
        self.assertIsInstance(combat['reticle_red']['note'], str)
        self.assertEqual((combat['fire_key'], combat['fire_ms'], combat['fire_interval_ms']), ('mouse_left', 80, 250))
        combat['reticle_red']['streak'] = 9                                   # 조회는 깊은 사본이다
        self.assertEqual(c.mission()['combat']['reticle_red']['streak'], 2)
        self.assertIsNotNone(c.enemy_marker().get('crosshair'))               # reticle_state 신호는 이 지각이 낸다

    def test_other_cards_have_no_reticle_red(self):
        for game in ('arena', 'unload'):
            c = GameCard.load(GAMES / game / 'gamecard.json')
            m = c.mission()
            self.assertTrue(m is None or 'reticle_red' not in m.get('combat', {}))


class HitTurnCardTest(unittest.TestCase):
    """12-05 Head U4b: 사이버펑크 카드의 mission.combat.hit_turn이 조회(mission())에서 그대로 나온다."""

    def test_cyberpunk_card_lookup_keeps_the_clause(self):
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        combat = c.mission()['combat']
        clause = combat['hit_turn']
        self.assertEqual({k: clause[k] for k in ('min_deg', 'streak', 'gap_ms', 'hold_ms', 'gain', 'target_ms', 'behind_deg', 'behind_gain', 'scan_gap_ms')},
                         {'min_deg': 60, 'streak': 2, 'gap_ms': 4000, 'hold_ms': 1500, 'gain': 0.5, 'target_ms': 1000,
                          'behind_deg': 145, 'behind_gain': 1.0, 'scan_gap_ms': 6000})   # 12-05 Head U4c, R9
        self.assertIsInstance(clause['note'], str)
        self.assertIn('reticle_red', combat)                                  # 옆 절을 건드리지 않는다
        clause['min_deg'] = 99                                                # 조회는 깊은 사본이다
        self.assertEqual(c.mission()['combat']['hit_turn']['min_deg'], 60)
        self.assertIsNotNone(c.hit_direction())                               # hit_direction_deg 신호는 이 지각이 낸다

    def test_other_cards_have_no_hit_turn(self):
        for game in ('arena', 'unload'):
            c = GameCard.load(GAMES / game / 'gamecard.json')
            m = c.mission()
            self.assertTrue(m is None or 'hit_turn' not in m.get('combat', {}))


class WeaponCardLookupTest(unittest.TestCase):
    """12-05 Head U6: 사이버펑크 카드의 mission.weapon이 조회(mission())에서 그대로 나온다."""

    def test_cyberpunk_card_lookup_keeps_the_clause(self):
        c = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        weapon = c.mission()['weapon']
        self.assertEqual(weapon['switch'], {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80})
        self.assertEqual(weapon['reload'], {'key': 'r', 'gap_ms': 3000, 'tap_ms': 80, 'mag_max': 0})
        self.assertIsInstance(weapon['note'], str)
        weapon['switch']['wait_ms'] = 1                                       # 조회는 깊은 사본이다
        self.assertEqual(c.mission()['weapon']['switch']['wait_ms'], 1500)
        self.assertIsNotNone(c.ammo())                                        # ammo_mag·ammo_reserve 신호는 이 지각이 낸다

    def test_other_cards_have_no_weapon_clause(self):
        for game in ('arena', 'unload'):
            c = GameCard.load(GAMES / game / 'gamecard.json')
            m = c.mission()
            self.assertTrue(m is None or 'weapon' not in m)


if __name__ == '__main__':
    unittest.main()
