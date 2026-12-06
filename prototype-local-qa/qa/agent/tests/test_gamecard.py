"""게임 카드 검증과 적재 시험."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

from agent.contracts import STATE_CLASSES
from agent.world.gamecard import CardError, GameCard, validate_card

ARENA_CARD = Path(__file__).resolve().parents[2] / 'games' / 'arena' / 'gamecard.json'

# 메뉴·일시정지·사망·금지 상태가 있는 가상의 카드
VIRTUAL_CARD = {
    'game': 'virtual',
    'title': 'Virtual',
    'build': {'executable': None, 'process': 'V.exe', 'window_title': 'Virtual', 'build_id': None},
    'capabilities': {'pausable': True, 'jump': True},
    'controls': {
        'forward': {'key': 'w'},
        'interact': {'key': 'e', 'ms': 300},
        'look': {'units_per_degree': 12.5},
        'jump': {'key': 'space'},
        'crouch': None,
    },
    'states': {
        'gameplay': {'class': 'gameplay', 'detect': [{'default': True}]},
        'paused': {'class': 'menu', 'detect': [{'text': 'PAUSED'}]},
        'menu': {'class': 'menu', 'detect': [{'text': 'MENU'}]},
        'dead': {'class': 'dead', 'detect': [{'text': 'YOU DIED'}]},
        'loading': {'class': 'loading', 'detect': []},
        'cutscene': {'class': 'cutscene', 'detect': []},
        'online': {'class': 'forbidden', 'detect': [{'text': 'ONLINE'}]},
    },
    'transitions': [
        {'from': 'gameplay', 'to': 'paused', 'action': 'pause',
         'macro': [{'tap': 'escape', 'ms': 80}], 'expect_ms': 1500},
        {'from': 'paused', 'to': 'gameplay', 'action': 'resume',
         'macro': [{'tap': 'escape', 'ms': 80}, {'wait': 200}], 'expect_ms': 1500},
        {'from': 'paused', 'to': 'menu', 'action': 'open_menu',
         'macro': [{'point': [0.5, 0.4]}, {'tap': 'mouse_left', 'ms': 60}], 'expect_ms': 2000},
        {'from': 'menu', 'to': 'paused', 'action': 'back',
         'macro': [{'tap': 'escape', 'ms': 80}], 'expect_ms': 1500},
        {'from': 'menu', 'to': 'loading', 'action': 'start',
         'macro': [{'hold': 'enter', 'ms': 100}], 'expect_ms': 5000},
        {'from': 'loading', 'to': 'gameplay', 'action': 'wait',
         'macro': [{'wait': 1000}], 'expect_ms': 120000},
        {'from': 'dead', 'to': 'gameplay', 'action': 'respawn',
         'macro': [{'tap': 'enter', 'ms': 80}], 'expect_ms': 8000},
        {'from': 'dead', 'to': 'loading', 'action': 'respawn',
         'macro': [{'tap': 'enter', 'ms': 80}], 'expect_ms': 20000},
    ],
    'objective_types': {'reach_exit': {'progress': ['motion']}},
    'default_actions': {
        'gameplay': 'explore_forward', 'menu': 'back_to_gameplay', 'dead': 'respawn',
        'loading': 'wait', 'cutscene': 'skip_or_wait', 'forbidden': 'escape_back',
    },
    'rules': {
        'budgets_ms': {'loading': 120000, 'menu': 10000, 'dead': 60000, 'stuck': 60000},
        'forbidden_states': ['online'],
        'not_bugs': ['death_by_fall'],
        'probe': {'allowed': ['wall_rub'], 'session_ratio': 0.2, 'max_ms': 20000, 'cooldown_ms': 120000},
    },
}


def card_with(**changes):
    d = copy.deepcopy(VIRTUAL_CARD)
    d.update(changes)
    return d


class ValidateCardTest(unittest.TestCase):
    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_virtual_card_is_valid(self):
        self.assertEqual(validate_card(VIRTUAL_CARD), [])

    def test_non_dict_input_gives_problems_without_exception(self):
        for bad in (None, 5, 'x', [], [1, 2], 3.5, True):
            self.assertTrue(validate_card(bad), bad)

    def test_garbage_nested_values_do_not_raise(self):
        garbage = [None, 1, 'x', [], {}, [[]], {'a': []}]
        for field in VIRTUAL_CARD:
            for g in garbage:
                d = copy.deepcopy(VIRTUAL_CARD)
                d[field] = g
                validate_card(d)
        d = copy.deepcopy(VIRTUAL_CARD)
        d['states']['gameplay']['class'] = ['x']
        d['transitions'][0]['from'] = ['x']
        d['rules']['forbidden_states'] = [['x'], {}]
        d['rules']['budgets_ms'] = {'loading': [], 'x': None}
        self.assertTrue(validate_card(d))

    def test_missing_required_fields(self):
        for f in ('game', 'build', 'controls', 'states', 'transitions', 'default_actions', 'rules'):
            d = copy.deepcopy(VIRTUAL_CARD)
            del d[f]
            self.assertProblem(d, f'필수 필드 없음: {f}')

    def test_optional_fields_may_be_missing(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        for f in ('title', 'capabilities', 'objective_types'):
            del d[f]
        self.assertEqual(validate_card(d), [])

    def test_build_needs_process_and_window_title(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['build']['process'] = ''
        self.assertProblem(d, 'build.process')
        d = copy.deepcopy(VIRTUAL_CARD)
        del d['build']['window_title']
        self.assertProblem(d, 'build.window_title')

    def test_state_class_must_be_known(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['states']['gameplay']['class'] = 'lobby'
        self.assertProblem(d, 'STATE_CLASSES')

    def test_state_detect_must_be_list(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['states']['paused']['detect'] = {'text': 'PAUSED'}
        self.assertProblem(d, 'states.paused.detect')

    def test_states_must_not_be_empty(self):
        self.assertProblem(card_with(states={}), 'states')

    def test_transition_endpoints_must_be_states(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['transitions'][0]['to'] = 'nowhere'
        self.assertProblem(d, 'transitions[0].to')
        d = copy.deepcopy(VIRTUAL_CARD)
        d['transitions'][1]['from'] = 'nowhere'
        self.assertProblem(d, 'transitions[1].from')

    def test_transition_self_loop_rejected(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['transitions'][0]['to'] = 'gameplay'
        self.assertProblem(d, 'from과 to가 같음')

    def test_transition_action_and_expect_ms(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['transitions'][0]['action'] = ''
        self.assertProblem(d, 'transitions[0].action')
        d = copy.deepcopy(VIRTUAL_CARD)
        d['transitions'][0]['expect_ms'] = 0
        self.assertProblem(d, 'transitions[0].expect_ms')
        d = copy.deepcopy(VIRTUAL_CARD)
        del d['transitions'][0]['expect_ms']
        self.assertProblem(d, 'transitions[0].expect_ms')

    def test_macro_step_formats(self):
        bad_steps = [
            {'tap': 'e'},                       # ms 없음
            {'tap': 'e', 'ms': 5},              # 너무 짧음
            {'tap': '', 'ms': 80},              # 키 없음
            {'hold': 'w', 'ms': -1},
            {'hold': 'w', 'ms': 'x'},
            {'wait': -5},
            {'wait': 'x'},
            {'point': [0.5]},
            {'point': [0.5, 1.5]},
            {'point': 'ab'},
            {'move': [1]},
            {'move': [1.5, 0]},                 # 정수가 아님
            {'move': [0, 2001]},                # 한 번에 보낼 수 있는 크기를 넘음
            {'move': 'ab'},
            {'tap': 'e', 'ms': 80, 'wait': 5},  # 둘 이상
            {'jump': 1},                        # 알 수 없는 단계
            'tap',
        ]
        for step in bad_steps:
            d = copy.deepcopy(VIRTUAL_CARD)
            d['transitions'][0]['macro'] = [step]
            self.assertProblem(d, 'macro[0]')
        d = copy.deepcopy(VIRTUAL_CARD)
        d['transitions'][0]['macro'] = 'escape'
        self.assertProblem(d, 'transitions[0].macro')

    def test_macro_move_step_is_accepted(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['transitions'][0]['macro'] = [{'point': [0.5, 0.4]}, {'move': [1, 0]}, {'move': [-1, 0]},
                                        {'tap': 'mouse_left', 'ms': 60}]
        self.assertEqual(validate_card(d), [])

    def test_macro_may_be_omitted_or_empty(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        del d['transitions'][0]['macro']
        d['transitions'][1]['macro'] = []
        self.assertEqual(validate_card(d), [])

    def test_every_used_class_needs_default_action(self):
        for cls in ('gameplay', 'menu', 'dead', 'loading', 'cutscene', 'forbidden'):
            d = copy.deepcopy(VIRTUAL_CARD)
            del d['default_actions'][cls]
            self.assertProblem(d, f'default_actions.{cls}')

    def test_unused_class_does_not_need_default_action(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        self.assertNotIn('dialog', d['default_actions'])
        self.assertEqual(validate_card(d), [])

    def test_default_actions_keys_and_values(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['default_actions']['lobby'] = 'x'
        self.assertProblem(d, 'default_actions.lobby')
        d = copy.deepcopy(VIRTUAL_CARD)
        d['default_actions']['menu'] = ''
        self.assertProblem(d, 'default_actions.menu')

    def test_budgets_must_be_positive(self):
        for bad in (0, -1, 'x', None, True, float('inf')):
            d = copy.deepcopy(VIRTUAL_CARD)
            d['rules']['budgets_ms']['menu'] = bad
            self.assertProblem(d, 'rules.budgets_ms.menu')

    def test_budget_name_must_be_known(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['rules']['budgets_ms']['lobby'] = 1000
        self.assertProblem(d, 'rules.budgets_ms.lobby')

    def test_forbidden_states_must_be_states(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['rules']['forbidden_states'] = ['online', 'ghost']
        self.assertProblem(d, "'ghost'")

    def test_probe_ranges(self):
        for key, bad in (('session_ratio', 1.5), ('session_ratio', -0.1), ('session_ratio', 'x'),
                         ('max_ms', 0), ('cooldown_ms', -1), ('allowed', 'wall_rub'),
                         ('allowed', [1])):
            d = copy.deepcopy(VIRTUAL_CARD)
            d['rules']['probe'][key] = bad
            self.assertProblem(d, f'rules.probe.{key}')

    def test_controls_shape(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['controls']['forward'] = 'w'
        self.assertProblem(d, 'controls.forward')
        d = copy.deepcopy(VIRTUAL_CARD)
        d['controls']['interact']['key'] = ''
        self.assertProblem(d, 'controls.interact.key')
        d = copy.deepcopy(VIRTUAL_CARD)
        d['controls']['interact']['ms'] = 0
        self.assertProblem(d, 'controls.interact.ms')
        d = copy.deepcopy(VIRTUAL_CARD)
        d['controls']['look']['units_per_degree'] = -1
        self.assertProblem(d, 'units_per_degree')


class GameCardTest(unittest.TestCase):
    def setUp(self):
        self.card = GameCard.from_dict(VIRTUAL_CARD)

    def test_from_dict_rejects_invalid_with_problems(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['states']['gameplay']['class'] = 'lobby'
        with self.assertRaises(CardError) as cm:
            GameCard.from_dict(d)
        self.assertTrue(cm.exception.problems)
        with self.assertRaises(CardError):
            GameCard.from_dict(None)

    def test_from_dict_copies_input(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        card = GameCard.from_dict(d)
        d['states']['gameplay']['class'] = 'dead'
        self.assertEqual(card.state_class('gameplay'), 'gameplay')

    def test_load_valid_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / 'card.json'
            p.write_text(json.dumps(VIRTUAL_CARD, ensure_ascii=False), encoding='utf-8')
            self.assertEqual(GameCard.load(p).game, 'virtual')

    def test_load_bad_files_raise_card_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / 'nope.json'
            with self.assertRaises(CardError):
                GameCard.load(missing)
            broken = Path(tmp) / 'broken.json'
            broken.write_text('{not json', encoding='utf-8')
            with self.assertRaises(CardError):
                GameCard.load(broken)
            wrong = Path(tmp) / 'wrong.json'
            wrong.write_text('[1, 2]', encoding='utf-8')
            with self.assertRaises(CardError):
                GameCard.load(wrong)

    def test_state_class(self):
        self.assertEqual(self.card.state_class('paused'), 'menu')
        self.assertEqual(self.card.state_class('dead'), 'dead')
        self.assertEqual(self.card.state_class('unknown'), 'unknown')
        self.assertEqual(self.card.state_class('not_in_card'), 'unknown')

    def test_control(self):
        self.assertEqual(self.card.control('forward'), {'key': 'w'})
        self.assertEqual(self.card.control('interact'), {'key': 'e', 'ms': 300})
        self.assertIsNone(self.card.control('crouch'))      # null: 없는 조작
        self.assertIsNone(self.card.control('swim'))        # 적지 않음
        c = self.card.control('forward')
        c['key'] = 'x'
        self.assertEqual(self.card.control('forward'), {'key': 'w'})

    def test_budget_ms(self):
        self.assertEqual(self.card.budget_ms('menu'), 10000)
        self.assertEqual(self.card.budget_ms('cutscene'), 180000)   # 카드에 없으면 복귀 표 값
        self.assertEqual(self.card.budget_ms('gameplay'), 0)
        self.assertIsInstance(self.card.budget_ms('loading'), int)

    def test_default_action(self):
        self.assertEqual(self.card.default_action('menu'), 'back_to_gameplay')
        self.assertIsNone(self.card.default_action('dialog'))

    def test_is_forbidden(self):
        self.assertTrue(self.card.is_forbidden('online'))
        self.assertFalse(self.card.is_forbidden('paused'))
        self.assertFalse(self.card.is_forbidden('unknown'))

    def test_is_forbidden_by_class(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['rules']['forbidden_states'] = []
        self.assertTrue(GameCard.from_dict(d).is_forbidden('online'))

    def test_probe_rules(self):
        p = self.card.probe_rules()
        self.assertEqual(p['allowed'], ['wall_rub'])
        self.assertEqual(p['session_ratio'], 0.2)
        d = copy.deepcopy(VIRTUAL_CARD)
        del d['rules']['probe']
        p = GameCard.from_dict(d).probe_rules()
        self.assertEqual(p['allowed'], [])
        p['allowed'].append('x')
        self.assertEqual(GameCard.from_dict(d).probe_rules()['allowed'], [])


class ArenaCardTest(unittest.TestCase):
    def test_arena_card_passes_validation(self):
        data = json.loads(ARENA_CARD.read_text(encoding='utf-8'))
        self.assertEqual(validate_card(data), [])

    def test_arena_card_facts(self):
        card = GameCard.load(ARENA_CARD)
        self.assertEqual(card.game, 'arena')
        self.assertEqual(card.control('forward'), {'key': 'w'})
        self.assertEqual(card.control('interact')['key'], 'e')
        self.assertGreaterEqual(card.control('interact')['ms'], 1000)   # E를 1초 이상 누른다
        self.assertIsNone(card.control('jump'))
        self.assertEqual(card.default_action('gameplay'), 'explore_map')
        self.assertFalse(card.data['capabilities']['pausable'])
        self.assertFalse(card.data['capabilities']['jump'])
        self.assertEqual(card.state_class('gameplay'), 'gameplay')
        for cls in card.data['rules']['budgets_ms']:
            self.assertIn(cls, STATE_CLASSES + ('stuck',))


class MapSectionTest(unittest.TestCase):
    """선택 섹션 map: 있으면 에이전트가 지도를 만든다. 없으면 지도를 끈다(기본값 없음)."""

    GOOD = {'pose_source': 'odometry', 'walk_mps': 4.0}

    def card(self, spec=None, look=10):
        """map 섹션과 오도메트리에 필요한 조작(forward 키, look 회전량)을 갖춘 카드. look이 None이면 회전량이 null."""
        d = copy.deepcopy(VIRTUAL_CARD)
        if spec is not None:
            d['map'] = copy.deepcopy(spec)
        d['controls']['look'] = {'units_per_degree': look}
        return d

    def test_card_without_map_section_is_valid_and_map_is_off(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        self.assertNotIn('map', d)
        self.assertEqual(validate_card(d), [])
        self.assertIsNone(GameCard.from_dict(d).map_config())

    def test_valid_section(self):
        d = self.card(self.GOOD)
        self.assertEqual(validate_card(d), [])
        card = GameCard.from_dict(d)
        self.assertEqual(card.map_config(), {'pose_source': 'odometry', 'walk_mps': 4.0})

    def test_map_config_is_a_copy(self):
        card = GameCard.from_dict(self.card(self.GOOD))
        cfg = card.map_config()
        cfg['walk_mps'] = 99
        cfg['extra'] = 1
        self.assertEqual(card.map_config(), {'pose_source': 'odometry', 'walk_mps': 4.0})
        self.assertEqual(card.data['map'], {'pose_source': 'odometry', 'walk_mps': 4.0})

    def test_integer_walk_speed_and_unknown_keys_are_accepted(self):
        # 다른 섹션처럼 모르는 키는 무시한다
        self.assertEqual(validate_card(self.card({'pose_source': 'odometry', 'walk_mps': 4})), [])
        self.assertEqual(validate_card(self.card(dict(self.GOOD, note='x'))), [])

    def test_map_must_be_an_object(self):
        for spec in ('odometry', [], 4, True):
            with self.subTest(spec=spec):
                d = self.card()
                d['map'] = spec
                self.assertTrue(any(p.startswith('map:') for p in validate_card(d)))

    def test_pose_source_must_be_known(self):
        for spec in ({'walk_mps': 4.0}, {'pose_source': 'gps', 'walk_mps': 4.0},
                     {'pose_source': None, 'walk_mps': 4.0}, {'pose_source': 1, 'walk_mps': 4.0},
                     {}):
            with self.subTest(spec=spec):
                problems = validate_card(self.card(spec))
                self.assertTrue(any(p.startswith('map.pose_source') for p in problems), problems)

    def test_walk_mps_must_be_a_positive_number(self):
        for bad in (None, 0, -1, -0.5, '4', True, False, float('nan'), float('inf') * -1):
            with self.subTest(walk_mps=bad):
                problems = validate_card(self.card({'pose_source': 'odometry', 'walk_mps': bad}))
                self.assertTrue(any(p.startswith('map.walk_mps') for p in problems), problems)
        problems = validate_card(self.card({'pose_source': 'odometry'}))     # 키 자체가 없음
        self.assertTrue(any(p.startswith('map.walk_mps') for p in problems), problems)

    def test_odometry_needs_units_per_degree(self):
        for look in (None, 0, -3, '10', True):
            with self.subTest(units_per_degree=look):
                problems = validate_card(self.card(self.GOOD, look=look))
                self.assertTrue(any('units_per_degree' in p for p in problems), problems)
        d = self.card(self.GOOD)
        d['controls']['look'] = {}                                          # look는 있으나 값이 없음
        self.assertTrue(any('units_per_degree' in p for p in validate_card(d)))
        del d['controls']['look']                                           # look 조작 자체가 없음
        self.assertTrue(any('units_per_degree' in p for p in validate_card(d)))

    def test_odometry_needs_forward_key(self):
        d = self.card(self.GOOD)
        d['controls']['forward'] = None                                     # 그 게임에 없는 조작
        self.assertTrue(any('controls.forward.key' in p for p in validate_card(d)))
        d['controls']['forward'] = {}                                       # key 없음
        self.assertTrue(any('controls.forward.key' in p for p in validate_card(d)))
        del d['controls']['forward']                                        # forward 항목 자체가 없음
        self.assertTrue(any('controls.forward.key' in p for p in validate_card(d)))

    def test_missing_look_and_forward_are_not_required_without_map(self):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['controls']['look'] = None
        del d['controls']['forward']
        self.assertEqual(validate_card(d), [])

    def test_invalid_map_card_is_rejected_by_from_dict(self):
        for spec in ('odometry', {'pose_source': 'gps', 'walk_mps': 4.0},
                     {'pose_source': 'odometry', 'walk_mps': 0}):
            with self.subTest(spec=spec):
                d = self.card()
                d['map'] = spec
                with self.assertRaises(CardError) as cm:
                    GameCard.from_dict(d)
                self.assertTrue(any('map' in p for p in cm.exception.problems))
        with self.assertRaises(CardError):
            GameCard.from_dict(self.card(self.GOOD, look=0))

    def test_validate_card_never_raises_on_odd_controls(self):
        for controls in (None, [], 'x', {'look': 'x', 'forward': 'x'}):
            with self.subTest(controls=controls):
                d = self.card(self.GOOD)
                d['controls'] = controls
                self.assertTrue(validate_card(d))


class MapLoopSectionTest(unittest.TestCase):
    """map.loop(돌아온 곳 확인): 있으면 켜짐, 없으면 꺼짐. 카드는 형태만 검증한다."""

    LOOP = {'encoder': 'dinov2_vitb14', 'hz': 2.76, 'accept_dist': 0.08}

    def card(self, loop=None, with_map=True):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['controls']['look'] = {'units_per_degree': 10}
        if with_map:
            d['map'] = {'pose_source': 'odometry', 'walk_mps': 4.0}
            if loop is not None:
                d['map']['loop'] = copy.deepcopy(loop)
        return d

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_arena_card_loop_values(self):
        lp = GameCard.load(ARENA_CARD).loop()
        self.assertEqual(lp['encoder'], 'dinov2_vitb14')
        self.assertEqual(lp['hz'], 2.76)
        self.assertEqual(lp['accept_dist'], 0.08)
        self.assertEqual(lp['gate_max_m'], 10)
        self.assertEqual(lp['confirm'], 2)
        self.assertEqual(lp['fix_noise_m'], 2.0)
        self.assertIs(lp['refit'], False)

    def test_loop_is_off_without_section(self):
        self.assertIsNone(GameCard.from_dict(self.card()).loop())                     # map은 있고 loop가 없음
        self.assertIsNone(GameCard.from_dict(self.card(with_map=False)).loop())       # map이 없음

    def test_valid_loop_passes_and_other_keys_are_not_checked(self):
        self.assertEqual(validate_card(self.card(self.LOOP)), [])
        self.assertEqual(validate_card(self.card(dict(self.LOOP, confirm='x', note='n', gate_max_m=None))), [])

    def test_loop_is_a_copy(self):
        card = GameCard.from_dict(self.card(self.LOOP))
        lp = card.loop()
        lp['hz'] = 99
        lp['extra'] = 1
        self.assertEqual(card.loop(), self.LOOP)
        self.assertEqual(card.data['map']['loop'], self.LOOP)

    def test_loop_must_be_an_object(self):
        for bad in ('x', [], 4, True, None):
            with self.subTest(loop=bad):
                d = self.card()
                d['map']['loop'] = bad
                self.assertProblem(d, 'map.loop')

    def test_encoder_must_be_a_non_empty_string(self):
        for bad in (3, '', None, ['dinov2_vitb14'], True):
            with self.subTest(encoder=bad):
                self.assertProblem(self.card(dict(self.LOOP, encoder=bad)), 'map.loop.encoder')
        lp = dict(self.LOOP)
        del lp['encoder']
        self.assertProblem(self.card(lp), 'map.loop.encoder')

    def test_hz_must_be_a_positive_number(self):
        for bad in (0, -1, '2', None, True, float('nan')):
            with self.subTest(hz=bad):
                self.assertProblem(self.card(dict(self.LOOP, hz=bad)), 'map.loop.hz')

    def test_accept_dist_must_be_a_number(self):
        for bad in ('0.08', None, True, float('nan')):
            with self.subTest(accept_dist=bad):
                self.assertProblem(self.card(dict(self.LOOP, accept_dist=bad)), 'map.loop.accept_dist')

    def test_invalid_loop_is_rejected_by_from_dict(self):
        with self.assertRaises(CardError):
            GameCard.from_dict(self.card(dict(self.LOOP, hz=0)))


class DepthStopConfigTest(unittest.TestCase):
    """깊이 근접 멈춤과 문 높이의 카드 값 검사(11-29 독립 리뷰: near_frames 0이면 hop마다 바로 멈춘다)."""

    def card_with(self, section, key, value):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['perception'] = {section: {key: value}}
        return d

    def test_bad_values_are_rejected(self):
        for section, key, bad in (('depth', 'near_frames', 0), ('depth', 'near_frames', 1.5),
                                  ('depth', 'near_strips', 0), ('depth', 'near_stop', 1.2),
                                  ('depth', 'near_stop', -0.1), ('depth', 'open_min', 2),
                                  ('door', 'min_height', 1.5), ('door', 'min_height', 'x')):
            with self.subTest(section=section, key=key, bad=bad):
                errors = validate_card(self.card_with(section, key, bad))
                self.assertTrue(any(f'perception.{section}.{key}' in e for e in errors), errors)

    def test_good_values_pass(self):
        for section, key, good in (('depth', 'near_frames', 1), ('depth', 'near_strips', 2),
                                   ('depth', 'near_stop', 0.8), ('depth', 'open_min', 0.4),
                                   ('door', 'min_height', 0.25)):
            with self.subTest(section=section, key=key):
                self.assertEqual(validate_card(self.card_with(section, key, good)), [])


if __name__ == '__main__':
    unittest.main()


class InputModeTest(unittest.TestCase):
    """입력 모드: OS 입력과 가상 입력. 게임 카드가 그 게임에서 쓸 수 있는 모드를 정한다."""

    def card(self, spec=None):
        d = copy.deepcopy(VIRTUAL_CARD)
        if spec is not None:
            d['input'] = spec
        return d

    def test_card_without_input_section_supports_os_only(self):
        card = GameCard.from_dict(self.card())
        self.assertEqual(card.input_modes(), ('os',))
        self.assertEqual(card.default_input(), 'os')
        self.assertEqual(card.resolve_input(None), 'os')
        with self.assertRaises(ValueError):
            card.resolve_input('virtual')              # 수신기가 없는 게임에는 가상 입력을 쓸 수 없다

    def test_card_with_both_modes(self):
        card = GameCard.from_dict(self.card({'modes': ['os', 'virtual'], 'default': 'virtual'}))
        self.assertEqual(card.resolve_input(None), 'virtual')
        self.assertEqual(card.resolve_input('os'), 'os')
        self.assertEqual(card.virtual_args(40123, 'abcd1234'),
                         ['-qa-input-port', '40123', '-qa-input-token', 'abcd1234'])

    def test_custom_virtual_args_template(self):
        card = GameCard.from_dict(self.card({'modes': ['virtual'], 'virtual_args': ['--qa={port}:{token}']}))
        self.assertEqual(card.virtual_args(5000, 'tok12345'), ['--qa=5000:tok12345'])
        self.assertEqual(card.default_input(), 'virtual')

    def test_invalid_input_sections(self):
        for spec in ('os', {}, {'modes': []}, {'modes': ['gamepad']}, {'modes': ['os', 'os']},
                     {'modes': ['os'], 'default': 'virtual'},
                     {'modes': ['os'], 'virtual_args': ['-p', '{port}', '{token}']},
                     {'modes': ['virtual'], 'virtual_args': ['-p', '{port}']},
                     {'modes': ['virtual'], 'virtual_args': 'x'}):
            with self.subTest(spec=spec):
                self.assertTrue(validate_card(self.card(spec)))

    def test_real_cards(self):
        games = Path(__file__).resolve().parents[2] / 'games'
        self.assertEqual(GameCard.load(games / 'arena' / 'gamecard.json').input_modes(), ('os', 'virtual'))
        self.assertEqual(GameCard.load(games / 'stardew' / 'gamecard.json').input_modes(), ('os',))


class VisualExplorationConfigTest(unittest.TestCase):
    """시각 탐색 설정: map.explorer, map.camera, perception. 모두 선택 항목이다."""

    def card(self, map_changes=None, perception=None):
        """오도메트리가 가능한 카드에 map·perception 항목을 더한다."""
        d = copy.deepcopy(VIRTUAL_CARD)
        d['map'] = {'pose_source': 'odometry', 'walk_mps': 4.0}
        d['map'].update(copy.deepcopy(map_changes or {}))
        if perception is not None:
            d['perception'] = copy.deepcopy(perception)
        return d

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_real_cards_pass_validation(self):
        games = Path(__file__).resolve().parents[2] / 'games'
        for name in ('arena', 'stardew'):
            with self.subTest(game=name):
                data = json.loads((games / name / 'gamecard.json').read_text(encoding='utf-8'))
                self.assertEqual(validate_card(data), [])

    def test_arena_card_values(self):
        card = GameCard.load(ARENA_CARD)
        self.assertEqual(card.explorer(), 'visual')
        self.assertEqual(card.camera(), {'hfov_deg': 107.5, 'vfov_deg': 75, 'eye_m': 1.6})
        self.assertEqual(card.near_wall(), {'stop': 0.7, 'frames': 2})
        self.assertEqual(card.depth()['strips'], 16)
        door = card.door()
        self.assertEqual(door['hsv_lo'], [5, 45, 30])
        self.assertEqual(door['hsv_hi'], [16, 90, 125])
        self.assertEqual(door['min_width'], 0.04)

    def test_defaults_when_items_are_absent(self):
        for d in (copy.deepcopy(VIRTUAL_CARD), self.card()):
            with self.subTest(has_map='map' in d):
                self.assertEqual(validate_card(d), [])
                card = GameCard.from_dict(d)
                self.assertEqual(card.explorer(), 'sectors')
                self.assertEqual(card.camera(), {'hfov_deg': 107.5, 'vfov_deg': 75, 'eye_m': 1.6})
                self.assertEqual(card.near_wall(), {'stop': 0.7, 'frames': 2})
                self.assertEqual(card.depth(), {'model': 'depth-anything/Depth-Anything-V2-Small-hf',
                                                'short_side': 308, 'hz': 5, 'strips': 16})
                self.assertIsNone(card.door())

    def test_partial_items_fill_in_defaults(self):
        card = GameCard.from_dict(self.card({'explorer': 'visual', 'camera': {'hfov_deg': 90}},
                                            {'near_wall': {'stop': 0.5}, 'depth': {'hz': 10}}))
        self.assertEqual(card.explorer(), 'visual')
        self.assertEqual(card.camera(), {'hfov_deg': 90, 'vfov_deg': 75, 'eye_m': 1.6})
        self.assertEqual(card.near_wall(), {'stop': 0.5, 'frames': 2})
        self.assertEqual(card.depth()['hz'], 10)
        self.assertEqual(card.depth()['short_side'], 308)

    def test_accessors_return_copies(self):
        card = GameCard.from_dict(self.card({}, {'door': {'hsv_lo': [1, 2, 3], 'hsv_hi': [4, 5, 6]}}))
        card.camera()['eye_m'] = 99
        card.near_wall()['stop'] = 99
        card.depth()['hz'] = 99
        card.door()['hsv_lo'][0] = 99
        self.assertEqual(card.camera()['eye_m'], 1.6)
        self.assertEqual(card.near_wall()['stop'], 0.7)
        self.assertEqual(card.depth()['hz'], 5)
        self.assertEqual(card.door()['hsv_lo'], [1, 2, 3])

    def test_unknown_keys_are_ignored(self):
        d = self.card({'camera': {'note': 'x'}}, {'extra': 1, 'near_wall': {'note': 'x'}})
        self.assertEqual(validate_card(d), [])

    def test_bad_explorer(self):
        for bad in ('grid', '', None, 1, ['visual']):
            with self.subTest(explorer=bad):
                self.assertProblem(self.card({'explorer': bad}), 'map.explorer')

    def test_bad_camera(self):
        for key in ('hfov_deg', 'vfov_deg', 'eye_m'):
            for bad in (0, -1, '90', None, True, float('nan')):
                with self.subTest(key=key, value=bad):
                    self.assertProblem(self.card({'camera': {key: bad}}), f'map.camera.{key}')
        self.assertProblem(self.card({'camera': 'wide'}), 'map.camera')

    def test_bad_near_wall(self):
        for key, bad in (('stop', 1.5), ('stop', -0.1), ('stop', 'x'), ('stop', True),
                         ('frames', 0), ('frames', 1.5), ('frames', '2'), ('frames', True)):
            with self.subTest(key=key, value=bad):
                self.assertProblem(self.card({}, {'near_wall': {key: bad}}), f'perception.near_wall.{key}')
        self.assertEqual(validate_card(self.card({}, {'near_wall': {'stop': 1, 'frames': 1}})), [])

    def test_bad_depth(self):
        for key, bad in (('model', ''), ('model', 3), ('short_side', 0), ('hz', 0), ('hz', -5),
                         ('strips', 0), ('strips', 'x'), ('hz', None)):
            with self.subTest(key=key, value=bad):
                self.assertProblem(self.card({}, {'depth': {key: bad}}), f'perception.depth.{key}')

    def test_bad_door(self):
        for key, bad in (('hsv_lo', [5, 60]), ('hsv_hi', [1, 2, 3, 4]), ('hsv_lo', 'abc'),
                         ('hsv_hi', [1, 2, 'x']), ('hsv_lo', None), ('hsv_hi', [1, 2, True]),
                         ('min_width', 1.5), ('min_width', -0.1), ('min_width', 'x')):
            with self.subTest(key=key, value=bad):
                self.assertProblem(self.card({}, {'door': {key: bad}}), f'perception.door.{key}')

    def test_bad_section_shapes(self):
        for spec in ('x', [], 4, True):
            with self.subTest(perception=spec):
                self.assertProblem(self.card({}, spec), 'perception:')
        for name in ('near_wall', 'depth', 'door'):
            for bad in ('x', [], 4):
                with self.subTest(section=name, value=bad):
                    self.assertProblem(self.card({}, {name: bad}), f'perception.{name}')

    def test_invalid_visual_config_is_rejected_by_from_dict(self):
        with self.assertRaises(CardError):
            GameCard.from_dict(self.card({'explorer': 'grid'}))
        with self.assertRaises(CardError):
            GameCard.from_dict(self.card({}, {'depth': {'hz': 0}}))

    def test_garbage_does_not_raise(self):
        for g in (None, 1, 'x', [], {}, [[]], {'a': []}):
            for spec in ({'camera': g}, {'explorer': g}):
                validate_card(self.card(spec))
            validate_card(self.card({}, g))
            for name in ('near_wall', 'depth', 'door'):
                validate_card(self.card({}, {name: g}))

    def test_event_kinds_and_data(self):
        from agent.contracts import EVENT_DATA, EVENT_KINDS
        want = {
            'view': ['frame_id', 'strips', 'ms', 'front_blocked', 'side_open_left', 'side_open_right', 'cover_bearing_deg',
                     'cover_dist_rel', 'retreat_open_deg', 'retreat_open', 'depth_yaw_deg', 'at_cover', 'motion_stalled',
                     'stalled_ms', 'came_from_bearing_deg', 'threat_dist_m', 'threat_dist_band'],
            'scan': ['node', 'step', 'steps', 'yaw'],
            'explore_stop': ['node', 'reason'],
            'door_seen': ['node', 'bearing', 'width'],
        }
        for kind, keys in want.items():
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual([k.strip() for k in EVENT_DATA[kind].split(',')], keys)


class LandmarksConfigTest(unittest.TestCase):
    """표지 기억 설정: perception.landmarks. 선택 항목이다."""

    GOOD = {
        'exit': {'hsv_lo': [60, 80, 80], 'hsv_hi': [85, 255, 255], 'min_area': 0.002, 'height_m': 0.1},
        'terminal': {'hsv_lo': [85, 80, 80], 'hsv_hi': [100, 255, 255], 'min_area': 0.01},
    }

    def card(self, landmarks):
        d = copy.deepcopy(VIRTUAL_CARD)
        d['perception'] = {'landmarks': copy.deepcopy(landmarks)}
        return d

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_good_section_passes_and_is_returned(self):
        d = self.card(self.GOOD)
        self.assertEqual(validate_card(d), [])
        self.assertEqual(GameCard.from_dict(d).landmarks(), self.GOOD)

    def test_accessor_returns_a_deep_copy(self):
        card = GameCard.from_dict(self.card(self.GOOD))
        card.landmarks()['exit']['hsv_lo'][0] = 99
        card.landmarks()['terminal'] = None
        self.assertEqual(card.landmarks(), self.GOOD)

    def test_absent_section_gives_empty_dict(self):
        self.assertEqual(GameCard.from_dict(copy.deepcopy(VIRTUAL_CARD)).landmarks(), {})
        d = copy.deepcopy(VIRTUAL_CARD)
        d['perception'] = {'door': {'hsv_lo': [1, 2, 3], 'hsv_hi': [4, 5, 6]}}
        self.assertEqual(GameCard.from_dict(d).landmarks(), {})

    def test_height_m_is_optional(self):
        d = self.card({'exit': {'hsv_lo': [1, 2, 3], 'hsv_hi': [4, 5, 6], 'min_area': 0}})
        self.assertEqual(validate_card(d), [])

    def test_bad_section_is_reported(self):
        good = self.GOOD['exit']
        cases = (
            ('perception.landmarks: 객체가 아님', 'x'),
            ('perception.landmarks: 객체가 아님', []),
            ('perception.landmarks.exit: 객체가 아님', {'exit': 'x'}),
            ('perception.landmarks: 종류 이름', {'': good}),
            ('perception.landmarks.exit.hsv_lo', {'exit': dict(good, hsv_lo=[1, 2])}),
            ('perception.landmarks.exit.hsv_hi', {'exit': dict(good, hsv_hi=[1, 2, 'x'])}),
            ('perception.landmarks.exit.min_area', {'exit': dict(good, min_area=1.5)}),
            ('perception.landmarks.exit.min_area', {'exit': dict(good, min_area=True)}),
            ('perception.landmarks.exit.height_m', {'exit': dict(good, height_m=-0.1)}),
        )
        for text, landmarks in cases:
            with self.subTest(text=text, landmarks=landmarks):
                self.assertProblem(self.card(landmarks), text)

    def test_garbage_does_not_raise(self):
        for g in (None, 1, 'x', [], {}, [[]], {'a': []}, {'a': {'hsv_lo': None}}, {1: {}}):
            validate_card(self.card(g))

    def test_arena_card_still_passes(self):
        games = Path(__file__).resolve().parents[2] / 'games'
        data = json.loads((games / 'arena' / 'gamecard.json').read_text(encoding='utf-8'))
        self.assertEqual(validate_card(data), [])

    def test_event_kinds_and_data(self):
        from agent.contracts import EVENT_DATA, EVENT_KINDS
        want = {
            'landmark_seen': ['kind', 'cause', 'x', 'z', 'dist', 'heading', 'frames', 'episodes', 'src'],
            'landmark_refuted': ['kind', 'refutes', 'retry_ms'],
            'goto_start': ['kind', 'x', 'z', 'dist', 'heading'],
            'goto_end': ['kind', 'result', 'ms', 'dist'],
        }
        for kind, keys in want.items():
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual([k.strip() for k in EVENT_DATA[kind].split(',')], keys)


CYBERPUNK_CARD = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json'


class SaveLoadSectionTest(unittest.TestCase):
    """save_load 절(세이브 불러오기 사전 단계, 계약 save_load_contract.md U3). 절이 없는 카드는 None이고 동작이 그대로다."""

    REQUIRED = ('name_pattern', 'time_regex', 'start_states', 'start_min_conf', 'start_stable_reads', 'entries',
                'highlight', 'menu_highlight', 'title', 'list', 'stable_reads', 'stable_gap_ms', 'y_tol', 'min_conf', 'max_down',
                'keys', 'max_mouse_left', 'max_escape', 'limits_ms', 'after_click_states',
                'entry_y_tol', 'row_diff_max', 'title_diff_min', 'neighbor_rects', 'frame_size', 'after_click_reads')

    @staticmethod
    def base():
        return json.loads(CYBERPUNK_CARD.read_text(encoding='utf-8'))

    def variant(self, mutate):
        d = self.base()
        mutate(d['save_load'])
        return d

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_cyberpunk_card_passes_and_returns_section(self):
        d = self.base()
        self.assertEqual(validate_card(d), [])
        spec = GameCard.from_dict(d).save_load()
        self.assertEqual(spec['start_states'], ['pause_menu', 'main_menu'])
        self.assertEqual(spec['keys'], ['mouse_left', 'down', 'escape'])
        self.assertEqual(spec['max_down'], 30)                 # 12-07 사용자 허용(load_list 안의 down만)
        self.assertEqual((spec['max_mouse_left'], spec['max_escape']), (2, 1))
        self.assertEqual(spec['after_click_states'], ['loading', 'press_continue'])
        self.assertIn('초기값', spec['note'])
        self.assertEqual(spec['menu_highlight']['hsv_lo'], [15, 120, 150])      # 메뉴 칸 강조(노란색), 오프라인 프레임에서 잰 초기값
        self.assertEqual(spec['menu_highlight']['hsv_hi'], [40, 255, 255])
        self.assertEqual(spec['menu_highlight']['min_frac'], 0.08)
        for state in spec['start_states']:
            self.assertEqual(spec['entries'][state]['text'], 'load game')

    def test_accessor_returns_a_deep_copy(self):
        card = GameCard.from_dict(self.base())
        want = card.save_load()
        card.save_load()['keys'].append('enter')
        card.save_load()['entries']['pause_menu']['point'][0] = 9
        card.save_load()['limits_ms']['total'] = 1
        self.assertEqual(card.save_load(), want)

    def test_absent_section_gives_none(self):
        self.assertIsNone(GameCard.load(ARENA_CARD).save_load())
        self.assertIsNone(GameCard.from_dict(copy.deepcopy(VIRTUAL_CARD)).save_load())
        d = self.base()
        del d['save_load']
        self.assertEqual(validate_card(d), [])                 # 절이 없어도 카드는 그대로 올바르다
        self.assertIsNone(GameCard.from_dict(d).save_load())
        d['save_load'] = None                                  # null은 없는 것과 같다
        self.assertEqual(validate_card(d), [])
        self.assertIsNone(GameCard.from_dict(d).save_load())

    def test_forbidden_keys_are_rejected(self):
        for key in ('enter', 'x', '3', '9', '0', 'f5', 'mouse_right', 'g', 'p', 'up', 'ctrl'):
            with self.subTest(key=key):
                self.assertProblem(self.variant(lambda s: s['keys'].append(key)), 'save_load.keys')
        self.assertProblem(self.variant(lambda s: s.update(keys=['mouse_left', 'enter'])), 'save_load.keys')
        self.assertProblem(self.variant(lambda s: s.update(keys=[])), 'save_load.keys')
        self.assertProblem(self.variant(lambda s: s.update(keys='mouse_left')), 'save_load.keys')
        self.assertProblem(self.variant(lambda s: s.update(keys=[['down']])), 'save_load.keys')
        d = self.variant(lambda s: s.update(keys=['escape', 'mouse_left']))       # 부분집합이면 된다
        self.assertEqual(validate_card(d), [])

    def test_start_states_are_pause_and_main_menu_only(self):
        for state in ('death', 'gameplay', 'load_list', 'dying', 'quit_confirm', 'loading', 'hub_menu'):
            with self.subTest(state=state):
                self.assertProblem(self.variant(lambda s: s['start_states'].append(state)), 'save_load.start_states')
        self.assertProblem(self.variant(lambda s: s.update(start_states=['death'])), 'save_load.start_states')
        self.assertProblem(self.variant(lambda s: s.update(start_states=[])), 'save_load.start_states')
        self.assertProblem(self.variant(lambda s: s.update(start_states='pause_menu')), 'save_load.start_states')
        for only in (['pause_menu'], ['main_menu']):
            d = self.variant(lambda s: s.update(start_states=only))
            self.assertEqual(validate_card(d), [], only)

    def test_start_state_must_be_a_card_state(self):
        d = self.base()
        del d['states']['pause_menu']
        self.assertProblem(d, "save_load.start_states: 'pause_menu'은 states에 없음")

    def test_entry_rules(self):
        self.assertProblem(self.variant(lambda s: s['entries'].pop('main_menu')), 'save_load.entries: 시작 상태')
        self.assertProblem(self.variant(lambda s: s['entries'].update(death=dict(s['entries']['pause_menu']))),
                           'save_load.entries.death')
        for field in ('point', 'rect', 'text', 'neighbors'):
            with self.subTest(field=field):
                self.assertProblem(self.variant(lambda s: s['entries']['pause_menu'].pop(field)),
                                   f'save_load.entries.pause_menu.{field}')

    def test_max_down_range(self):
        for bad in (31, 100, -1, 1.5, True, '0', None, [0]):
            with self.subTest(max_down=bad):
                self.assertProblem(self.variant(lambda s: s.update(max_down=bad)), 'save_load.max_down')
        for ok in (0, 1, 30):
            with self.subTest(max_down=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s.update(max_down=ok))), [])

    def test_click_and_escape_caps(self):
        for key, bad in (('max_mouse_left', 3), ('max_mouse_left', -1), ('max_mouse_left', 1.0),
                         ('max_escape', 2), ('max_escape', -1), ('max_escape', True)):
            with self.subTest(key=key, value=bad):
                self.assertProblem(self.variant(lambda s: s.update({key: bad})), f'save_load.{key}')
        for key, ok in (('max_mouse_left', 1), ('max_mouse_left', 0), ('max_escape', 0)):
            with self.subTest(key=key, value=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s.update({key: ok}))), [])

    def test_bad_regex_is_rejected(self):
        for key in ('name_pattern', 'time_regex'):
            for bad in ('(', '[a-', '*x', '(?P<n>x)(?P<n>y)'):
                with self.subTest(key=key, pattern=bad):
                    self.assertProblem(self.variant(lambda s: s.update({key: bad})), f'save_load.{key}: 정규식')
            for bad in ('', None, 5, ['x']):
                with self.subTest(key=key, value=bad):
                    self.assertProblem(self.variant(lambda s: s.update({key: bad})), f'save_load.{key}')

    def test_coordinates_must_be_ratios(self):
        cases = (
            ('save_load.entries.pause_menu.point', lambda s: s['entries']['pause_menu'].update(point=[1.2, 0.5])),
            ('save_load.entries.main_menu.point', lambda s: s['entries']['main_menu'].update(point=[0.1, -0.01])),
            ('save_load.entries.pause_menu.point', lambda s: s['entries']['pause_menu'].update(point=[0.1])),
            ('save_load.entries.pause_menu.rect', lambda s: s['entries']['pause_menu'].update(rect=[0.1, 0.5, 0.17, 1.2])),
            ('save_load.entries.main_menu.rect', lambda s: s['entries']['main_menu'].update(rect=[0.2, 0.5, 0.1, 0.6])),
            ('save_load.title.rect', lambda s: s['title'].update(rect=[-0.1, 0.02, 0.5, 0.07])),
            ('save_load.list.rect', lambda s: s['list'].update(rect=[0.2, 0.2, 1.01, 0.8])),
            ('save_load.list.neutral_point', lambda s: s['list'].update(neutral_point=[0.06, 2])),
            ('save_load.list.click_x', lambda s: s['list'].update(click_x=1.5)),
            ('save_load.list.row_h', lambda s: s['list'].update(row_h=0)),
            ('save_load.highlight.hsv_hi', lambda s: s['highlight'].update(hsv_hi=[200, 255, 255])),
            ('save_load.highlight', lambda s: s['highlight'].update(hsv_lo=[100, 80, 30], hsv_hi=[90, 255, 140])),
            ('save_load.highlight.min_frac', lambda s: s['highlight'].update(min_frac=1.5)),
            ('save_load.menu_highlight.hsv_hi', lambda s: s['menu_highlight'].update(hsv_hi=[200, 255, 255])),
            ('save_load.menu_highlight.hsv_lo', lambda s: s['menu_highlight'].update(hsv_lo=[15, 120])),
            ('save_load.menu_highlight.hsv_lo', lambda s: s['menu_highlight'].update(hsv_lo=[15, 120, 300])),
            ('save_load.menu_highlight', lambda s: s['menu_highlight'].update(hsv_lo=[50, 120, 150], hsv_hi=[40, 255, 255])),
            ('save_load.menu_highlight.min_frac', lambda s: s['menu_highlight'].update(min_frac=1.5)),
            ('save_load.menu_highlight.min_frac', lambda s: s['menu_highlight'].update(min_frac=0)),
            ('save_load.menu_highlight.min_frac', lambda s: s['menu_highlight'].update(min_frac='0.08')),
            ('save_load.menu_highlight: 객체', lambda s: s.update(menu_highlight=[15, 40])),
        )
        for text, mutate in cases:
            with self.subTest(text=text):
                self.assertProblem(self.variant(mutate), text)

    def test_missing_required_keys_are_rejected(self):
        for key in self.REQUIRED:
            with self.subTest(key=key):
                self.assertProblem(self.variant(lambda s: s.pop(key)), f'save_load.{key}')
        d = self.variant(lambda s: s.pop('note'))              # note만 선택
        self.assertEqual(validate_card(d), [])

    def test_nested_required_keys_are_rejected(self):
        cases = (
            ('save_load.highlight.hsv_lo', lambda s: s['highlight'].pop('hsv_lo')),
            ('save_load.highlight.min_frac', lambda s: s['highlight'].pop('min_frac')),
            ('save_load.highlight.margin', lambda s: s['highlight'].pop('margin')),
            ('save_load.limits_ms.sample_age', lambda s: s['limits_ms'].pop('sample_age')),
            ('save_load.limits_ms.sample_age', lambda s: s['limits_ms'].update(sample_age=0)),
            ('save_load.frame_size.w', lambda s: s['frame_size'].pop('w')),
            ('save_load.frame_size.h', lambda s: s['frame_size'].pop('h')),
            ('save_load.frame_size.tol', lambda s: s['frame_size'].pop('tol')),
            ('save_load.neighbor_rects.pause_menu', lambda s: s['neighbor_rects'].pop('pause_menu')),
            ('save_load.neighbor_rects.main_menu', lambda s: s['neighbor_rects'].pop('main_menu')),
            ('save_load.menu_highlight.hsv_lo', lambda s: s['menu_highlight'].pop('hsv_lo')),
            ('save_load.menu_highlight.hsv_hi', lambda s: s['menu_highlight'].pop('hsv_hi')),
            ('save_load.menu_highlight.min_frac', lambda s: s['menu_highlight'].pop('min_frac')),
            ('save_load.title.rect', lambda s: s['title'].pop('rect')),
            ('save_load.title.forbid', lambda s: s['title'].pop('forbid')),
            ('save_load.list.row_h', lambda s: s['list'].pop('row_h')),
            ('save_load.list.neutral_point', lambda s: s['list'].pop('neutral_point')),
            ('save_load.limits_ms.frame_age', lambda s: s['limits_ms'].pop('frame_age')),
            ('save_load.limits_ms.total', lambda s: s['limits_ms'].update(total=0)),
            ('save_load.limits_ms.p3', lambda s: s['limits_ms'].update(p3=-5)),
            ('save_load.limits_ms.p0', lambda s: s['limits_ms'].update(p0='2000')),
        )
        for text, mutate in cases:
            with self.subTest(text=text):
                self.assertProblem(self.variant(mutate), text)

    def test_after_click_states_must_be_card_states(self):
        self.assertProblem(self.variant(lambda s: s.update(after_click_states=['loading', 'nope'])),
                           "save_load.after_click_states: 'nope'은 states에 없음")
        self.assertProblem(self.variant(lambda s: s.update(after_click_states=[])), 'save_load.after_click_states')

    # ---- U3b 안전 강화 키: 모두 필수이고 값 범위를 검사한다

    def test_cyberpunk_card_has_the_u3b_safety_keys_with_their_initial_values(self):
        spec = GameCard.from_dict(self.base()).save_load()
        self.assertEqual(spec['limits_ms']['sample_age'], 500)
        self.assertEqual(spec['entry_y_tol'], 0.006)
        self.assertEqual(spec['row_diff_max'], 0.01)           # 오프라인 실측: 이웃 줄 띠 차이 최소 0.026, 같은 줄 잡음 0.0006
        self.assertEqual(spec['title_diff_min'], 0.05)
        self.assertEqual(spec['frame_size'], {'w': 1280, 'h': 720, 'tol': 0.03})
        self.assertEqual(spec['highlight']['margin'], 0.5)
        self.assertEqual(spec['after_click_reads'], 3)
        self.assertEqual(set(spec['neighbor_rects']), set(spec['entries']))
        for state, rects in spec['neighbor_rects'].items():
            self.assertEqual(len(rects), 2, state)             # 위·아래 이웃 칸
            own = spec['entries'][state]['rect']
            self.assertLess(rects[0][3], own[1], state)        # 위 이웃은 칸 위쪽
            self.assertGreater(rects[1][1], own[3], state)     # 아래 이웃은 칸 아래쪽
        self.assertIn('초기값', spec['note'])
        self.assertIn('실게임 확인 전', spec['note'])

    def test_entry_y_tol_range(self):
        for bad in (0, -0.01, 0.031, 1, '0.012', None, True, [0.01]):
            with self.subTest(value=bad):
                self.assertProblem(self.variant(lambda s: s.update(entry_y_tol=bad)), 'save_load.entry_y_tol')
        for ok in (0.005, 0.006, 0.012, 1e-4):
            with self.subTest(value=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s.update(entry_y_tol=ok))), [])

    def test_entry_y_tol_must_be_under_a_quarter_of_the_cell_pitch_of_every_start_state(self):
        # 칸 간격 = point.y와 neighbor_rects 중심 사이 최소 거리: 일시정지 0.0565(1/4 = 0.0141), 메인 0.0495(1/4 = 0.0124)
        # 한 칸 간격의 반 이상 밀린 강조가 통과하는 값(반 칸 0.025~0.03)은 카드가 쓸 수 없다
        for bad in (0.0125, 0.0141, 0.02, 0.025, 0.03):
            with self.subTest(value=bad):
                self.assertProblem(self.variant(lambda s: s.update(entry_y_tol=bad)), 'save_load.entry_y_tol: main_menu의 칸 간격')
        for ok in (0.012, 0.0123):
            with self.subTest(value=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s.update(entry_y_tol=ok))), [])

    def test_the_quarter_pitch_check_uses_each_states_own_neighbor_rects(self):
        # 일시정지만 이웃을 멀리(간격 0.2) 두면 그 상태의 1/4(0.05)은 넉넉하지만 메인 상태가 여전히 막는다
        def wide_pause(s):
            s['neighbor_rects']['pause_menu'] = [[0.097, 0.2, 0.166, 0.23], [0.097, 0.8, 0.166, 0.83]]
            s['entry_y_tol'] = 0.02
        problems = validate_card(self.variant(wide_pause))
        self.assertTrue(any('main_menu의 칸 간격' in p for p in problems), problems)
        self.assertFalse(any('pause_menu의 칸 간격' in p for p in problems), problems)

        def tight_pause(s):
            s['neighbor_rects']['pause_menu'] = [[0.097, 0.47, 0.166, 0.499], [0.097, 0.531, 0.166, 0.56]]   # 간격 약 0.03(1/4 = 0.0076)
            s['entry_y_tol'] = 0.006
        self.assertEqual(validate_card(self.variant(tight_pause)), [])
        problems = validate_card(self.variant(lambda s: (tight_pause(s), s.update(entry_y_tol=0.0077))))
        self.assertTrue(any('pause_menu의 칸 간격' in p for p in problems), problems)

    def test_the_quarter_pitch_check_is_skipped_when_the_rects_or_point_are_unusable(self):
        # neighbor_rects·point가 잘못되면 그 오류만 보고하고 간격 검사에서 예외를 던지지 않는다
        for mutate in (lambda s: s['neighbor_rects'].update(pause_menu=[]),
                       lambda s: s['entries']['pause_menu'].update(point=[0.13]),
                       lambda s: s['entries']['pause_menu'].update(point='x'),
                       lambda s: s.update(neighbor_rects=None)):
            problems = validate_card(self.variant(mutate))
            self.assertTrue(problems)
            self.assertFalse(any('칸 간격' in p for p in problems), problems)

    def test_row_diff_max_range(self):
        for bad in (0, -0.01, 0.31, 1, '0.06', None, True, [0.06]):
            with self.subTest(value=bad):
                self.assertProblem(self.variant(lambda s: s.update(row_diff_max=bad)), 'save_load.row_diff_max')
        for ok in (0.01, 0.06, 0.3, 1e-4):
            with self.subTest(value=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s.update(row_diff_max=ok))), [])

    def test_y_tol_must_be_under_a_twelfth_of_the_row_height(self):
        # 행 클릭 직전 글자 재확인은 커서에서 2*y_tol까지 받는다: row_h(0.102)/12 = 0.0085 이상(0.0086 등)이면 이웃 줄에 가까운 어긋남도 통과한다
        for bad in (0.0086, 0.009, 0.0153, 0.03, 0.051):
            with self.subTest(value=bad):
                self.assertProblem(self.variant(lambda s: s.update(y_tol=bad)), 'save_load.y_tol: list.row_h')
        for ok in (0.006, 0.0084, 1e-4):
            with self.subTest(value=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s.update(y_tol=ok))), [])
        self.assertLess(self.base()['save_load']['y_tol'], self.base()['save_load']['list']['row_h'] / 12)

    def test_the_y_tol_cross_check_follows_row_h_and_is_skipped_for_unusable_values(self):
        d = self.variant(lambda s: (s['list'].update(row_h=0.2), s.update(y_tol=0.0165)))      # 0.2/12 = 0.01667
        self.assertEqual(validate_card(d), [])
        self.assertProblem(self.variant(lambda s: (s['list'].update(row_h=0.2), s.update(y_tol=0.017))), 'save_load.y_tol: list.row_h')
        for mutate in (lambda s: s['list'].update(row_h=0), lambda s: s['list'].pop('row_h'), lambda s: s.update(list=None),
                       lambda s: s.update(y_tol=0), lambda s: s.update(y_tol='0.006')):
            problems = validate_card(self.variant(mutate))
            self.assertTrue(problems)
            self.assertFalse(any('1/12' in p for p in problems), problems)             # 다른 오류만 보고하고 예외는 없다

    def test_title_diff_min_range(self):
        for bad in (0, -0.01, 0.51, 1, '0.05', None, True, [0.05]):
            with self.subTest(value=bad):
                self.assertProblem(self.variant(lambda s: s.update(title_diff_min=bad)), 'save_load.title_diff_min')
        for ok in (0.01, 0.05, 0.2, 0.5):
            with self.subTest(value=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s.update(title_diff_min=ok))), [])

    def test_neighbor_rects_rules(self):
        self.assertProblem(self.variant(lambda s: s['neighbor_rects'].update(pause_menu=[])),
                           'save_load.neighbor_rects.pause_menu')
        self.assertProblem(self.variant(lambda s: s['neighbor_rects'].update(pause_menu=None)),
                           'save_load.neighbor_rects.pause_menu')
        self.assertProblem(self.variant(lambda s: s['neighbor_rects'].update(pause_menu=[[0.1, 0.5, 0.17, 1.2]])),
                           'save_load.neighbor_rects.pause_menu')
        self.assertProblem(self.variant(lambda s: s['neighbor_rects'].update(main_menu=[[0.2, 0.5, 0.1, 0.6]])),
                           'save_load.neighbor_rects.main_menu')
        self.assertProblem(self.variant(lambda s: s['neighbor_rects'].update(main_menu=[[0.1, 0.4, 0.17]])),
                           'save_load.neighbor_rects.main_menu')
        self.assertProblem(self.variant(lambda s: s.update(neighbor_rects=[[0.1, 0.4, 0.17, 0.45]])),
                           'save_load.neighbor_rects: 객체')
        self.assertProblem(self.variant(lambda s: s['neighbor_rects'].update(death=[[0.1, 0.4, 0.17, 0.45]])),
                           'save_load.neighbor_rects.death: entries에 없는 상태')
        d = self.variant(lambda s: s['neighbor_rects'].update(pause_menu=[[0.097, 0.49, 0.166, 0.52]]))   # 칸 자신(0.5~0.531)과 겹침
        self.assertProblem(d, '칸 자신의 rect와 겹치면')
        d = self.variant(lambda s: s['neighbor_rects'].update(pause_menu=[[0.097, 0.443, 0.166, 0.474]]))  # 위 이웃 하나만도 허용
        self.assertEqual(validate_card(d), [])

    def test_frame_size_rules(self):
        for bad in ('1280x720', [1280, 720], None, 5):
            with self.subTest(frame_size=bad):
                self.assertProblem(self.variant(lambda s: s.update(frame_size=bad)), 'save_load.frame_size')
        for key, bad in (('w', 0), ('w', -1), ('w', 1280.5), ('w', True), ('w', '1280'), ('h', 0), ('h', None),
                         ('tol', 0), ('tol', -0.1), ('tol', 0.2), ('tol', '0.03'), ('tol', None)):
            with self.subTest(key=key, value=bad):
                self.assertProblem(self.variant(lambda s: s['frame_size'].update({key: bad})), f'save_load.frame_size.{key}')
        d = self.variant(lambda s: s.update(frame_size={'w': 1920, 'h': 1080, 'tol': 0.05}))
        self.assertEqual(validate_card(d), [])

    def test_after_click_reads_range(self):
        for bad in (1, 0, -3, 21, 2.5, True, '3', None, [3]):
            with self.subTest(value=bad):
                self.assertProblem(self.variant(lambda s: s.update(after_click_reads=bad)), 'save_load.after_click_reads')
        for ok in (2, 3, 20):
            with self.subTest(value=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s.update(after_click_reads=ok))), [])

    def test_highlight_margin_range(self):
        for bad in (0, -0.1, 1.5, '0.5', None, True, [0.5]):
            with self.subTest(value=bad):
                self.assertProblem(self.variant(lambda s: s['highlight'].update(margin=bad)), 'save_load.highlight.margin')
        for ok in (0.1, 0.5, 1):
            with self.subTest(value=ok):
                self.assertEqual(validate_card(self.variant(lambda s: s['highlight'].update(margin=ok))), [])

    def test_y_offset_is_optional_but_checked(self):
        d = self.variant(lambda s: s['highlight'].pop('y_offset'))
        self.assertEqual(validate_card(d), [])
        self.assertProblem(self.variant(lambda s: s['highlight'].update(y_offset=0.9)), 'save_load.highlight.y_offset')

    def test_garbage_does_not_raise(self):
        for g in (1, 'x', [], {}, [[]], {'a': []}, True, 3.5):
            with self.subTest(section=g):
                d = self.base()
                d['save_load'] = g
                self.assertTrue(validate_card(d))
        for key in self.REQUIRED + ('note',):
            for g in (None, 1, 'x', [], {}, [[]], {'a': []}, [None], {1: {}}):
                d = self.base()
                d['save_load'][key] = g
                validate_card(d)
        d = self.base()
        d['save_load']['entries'] = {'pause_menu': None, 'main_menu': 5, 'death': []}
        d['save_load']['limits_ms'] = {1: None, 'p0': [], 'x': {}}
        self.assertTrue(validate_card(d))

    def test_section_does_not_touch_other_sections(self):
        d = self.base()
        with_section = validate_card(d)
        without = copy.deepcopy(d)
        del without['save_load']
        self.assertEqual(with_section, validate_card(without))
        self.assertEqual(GameCard.from_dict(d).transitions(), GameCard.from_dict(without).transitions())
        self.assertEqual(GameCard.from_dict(d).data['rules'], GameCard.from_dict(without).data['rules'])
