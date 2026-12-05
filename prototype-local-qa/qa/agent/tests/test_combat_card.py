"""전투 대응 카드 키(U1) 시험: perception.enemy_marker, mission.combat의 검증·조회 기본값,
새 사건 등록(engage_start·engage_end), 기존 카드가 그대로 통과하는지."""
import copy
import unittest
from pathlib import Path

from agent.contracts import CARD_KEYS, EVENT_DATA, EVENT_KINDS, MOUSE_KEYS
from agent.perception.registry import flatten
from agent.tests.test_gamecard import VIRTUAL_CARD
from agent.timeline.schema import validate_event
from agent.world.gamecard import CardError, DEFAULT_MISSION, GameCard, validate_card

GAMES = Path(__file__).resolve().parents[2] / 'games'

ENEMY = {'ranges': [[[0, 150, 150], [8, 255, 255]], [[172, 150, 150], [179, 255, 255]]],
         'w_px': [8, 12], 'h_px': [9, 14], 'hfov_deg': 80}
CHEVRON = {'w_px': [3, 12], 'h_px': [2, 10], 'dx_px': 5, 'dy_px': [12, 30]}
COMBAT = {'checks': [{'rect': [0.4, 0.9, 0.6, 0.95], 'ranges': [[[0, 120, 100], [10, 255, 255]],
                                                                [[170, 120, 100], [179, 255, 255]]], 'gt': 0.3}]}
FIRE = {'fire_key': 'mouse_left'}
CROSSHAIR = {'tick_half_px': 5, 'tick_dx_px': [6, 44], 'min_px': 5, 'mark_d_px': [6, 17], 'mark_min': 3, 'mark_quads': 3,
             'red': [60, 45, 40], 'cyan': [90, 90, 40, 70]}
ENEMY_XH = dict(ENEMY, crosshair=CROSSHAIR)
HIT_DIRECTION = {'edge_r': [128, 132], 'ring_r': [128, 140], 'window_r': [112, 156]}
AMMO = {'template': 'ammo_digits.png', 'red_template': 'ammo_digits_red.png', 'rect': [0.8, 0.9, 0.95, 0.97]}


def card(mission=None, **perception):
    d = copy.deepcopy(VIRTUAL_CARD)
    if perception:
        d['perception'] = copy.deepcopy(perception)
    if mission is not None:
        d['mission'] = copy.deepcopy(mission)
    return d


def combat_card(sec=None, enemy=None):
    """mission.combat와 그에 필요한 perception 두 절을 갖춘 카드."""
    s = copy.deepcopy(FIRE)
    s.update(sec or {})
    return card({'combat': s}, enemy_marker=enemy if enemy is not None else ENEMY, combat=COMBAT)


class CombatCardTest(unittest.TestCase):
    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    # ---------------------------------------------------------- 등록

    def test_new_events_registered(self):
        for kind, keys in (('engage_start', 'yaw, pitch, count'), ('engage_end', 'ms, shots, reason, by')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual(EVENT_DATA[kind], keys)
                self.assertIsNone(validate_event({'t_ns': 1, 'src': 'bt', 'kind': kind, 'session': 's', 'data': {}}))

    def test_event_data_covers_every_kind(self):
        self.assertEqual(set(EVENT_DATA), set(EVENT_KINDS))

    def test_card_keys_documented(self):
        self.assertIn('perception.enemy_marker', CARD_KEYS)
        self.assertIn('combat', CARD_KEYS['mission'])

    # ---------------------------------------------------------- 통과

    def test_valid_combat_card_passes(self):
        d = combat_card({'fire_ms': 100, 'pitch_scale': -1.0}, dict(ENEMY, chevron=CHEVRON, aim_dy=0.06,
                                                                    exclude=[[0, 0, 0.25, 0.12]]))
        self.assertEqual(validate_card(d), [])
        GameCard.from_dict(d)

    def test_minimal_combat_card_passes(self):
        self.assertEqual(validate_card(combat_card()), [])

    def test_mission_with_only_combat_passes(self):
        self.assertEqual(validate_card(combat_card()), [])
        m = GameCard.from_dict(combat_card()).mission()
        self.assertEqual(set(m), {'combat'})

    def test_every_mouse_key_accepted(self):
        for key in MOUSE_KEYS:
            with self.subTest(key=key):
                self.assertEqual(validate_card(combat_card({'fire_key': key})), [])

    def test_null_sections_mean_absent(self):
        d = card(None)
        d['perception'] = {'enemy_marker': None, 'combat': None}
        self.assertEqual(validate_card(d), [])
        c = GameCard.from_dict(d)
        self.assertIsNone(c.enemy_marker())
        self.assertIsNone(c.combat_hud())
        self.assertIsNone(c.mission())

    def test_null_combat_section_is_absent(self):
        d = card({'prompt': None, 'combat': None})
        self.assertProblem(d, '하나 이상')

    # ---------------------------------------------------------- enemy_marker 거부

    def with_enemy(self, **change):
        spec = copy.deepcopy(ENEMY)
        spec.update(change)
        return card(None, enemy_marker=spec)

    def test_enemy_marker_rejections(self):
        cases = [
            ('ranges empty', {'ranges': []}, 'ranges'),
            ('ranges not list', {'ranges': 'red'}, 'ranges'),
            ('range one point', {'ranges': [[[0, 150, 150]]]}, 'ranges[0]'),
            ('range hue over', {'ranges': [[[0, 0, 0], [200, 255, 255]]]}, 'ranges[0]'),
            ('range lo > hi', {'ranges': [[[10, 0, 0], [5, 255, 255]]]}, 'ranges[0]'),
            ('w_px one', {'w_px': [8]}, 'w_px'),
            ('w_px reversed', {'w_px': [12, 8]}, 'w_px'),
            ('w_px zero', {'w_px': [0, 12]}, 'w_px'),
            ('h_px not numbers', {'h_px': ['a', 'b']}, 'h_px'),
            ('hfov zero', {'hfov_deg': 0}, 'hfov_deg'),
            ('hfov 180', {'hfov_deg': 180}, 'hfov_deg'),
            ('hfov str', {'hfov_deg': '80'}, 'hfov_deg'),
            ('ref_width zero', {'ref_width': 0}, 'ref_width'),
            ('ref_width float', {'ref_width': 1280.5}, 'ref_width'),
            ('aspect reversed', {'aspect': [1.5, 0.5]}, 'aspect'),
            ('aspect zero', {'aspect': [0, 1.5]}, 'aspect'),
            ('fill over 1', {'fill': [0.6, 1.2]}, 'fill'),
            ('fill negative', {'fill': [-0.1, 1.0]}, 'fill'),
            ('fill reversed', {'fill': [0.9, 0.6]}, 'fill'),
            ('fill one', {'fill': [0.6]}, 'fill'),
            ('aim_dy over', {'aim_dy': 0.6}, 'aim_dy'),
            ('aim_dy under', {'aim_dy': -0.6}, 'aim_dy'),
            ('aim_dy str', {'aim_dy': 'x'}, 'aim_dy'),
            ('exclude bad rect', {'exclude': [[0, 0, 1]]}, 'exclude'),
            ('exclude not list', {'exclude': [0, 0, 1, 1]}, 'exclude'),
        ]
        for label, change, text in cases:
            with self.subTest(label=label):
                self.assertProblem(self.with_enemy(**change), text)

    def test_enemy_marker_required_keys(self):
        for k in ENEMY:
            with self.subTest(missing=k):
                spec = copy.deepcopy(ENEMY)
                del spec[k]
                self.assertProblem(card(None, enemy_marker=spec), f'enemy_marker.{k}')

    def test_enemy_marker_not_object(self):
        self.assertProblem(card(None, enemy_marker=[1]), 'perception.enemy_marker: 객체가 아님')

    def test_chevron_rejections(self):
        cases = [
            ('not object', [1], 'chevron: 객체가 아님'),
            ('w_px reversed', dict(CHEVRON, w_px=[12, 3]), 'chevron.w_px'),
            ('w_px zero', dict(CHEVRON, w_px=[0, 12]), 'chevron.w_px'),
            ('h_px one', dict(CHEVRON, h_px=[2]), 'chevron.h_px'),
            ('dx_px negative', dict(CHEVRON, dx_px=-1), 'chevron.dx_px'),
            ('dx_px str', dict(CHEVRON, dx_px='5'), 'chevron.dx_px'),
            ('dy_px reversed', dict(CHEVRON, dy_px=[30, 12]), 'chevron.dy_px'),
            ('dy_px number', dict(CHEVRON, dy_px=12), 'chevron.dy_px'),
        ]
        for label, chev, text in cases:
            with self.subTest(label=label):
                self.assertProblem(self.with_enemy(chevron=chev), text)

    def test_chevron_required_sub_keys(self):
        for k in CHEVRON:
            with self.subTest(missing=k):
                chev = copy.deepcopy(CHEVRON)
                del chev[k]
                self.assertProblem(self.with_enemy(chevron=chev), f'chevron.{k}')

    def test_chevron_null_is_absent(self):
        self.assertEqual(validate_card(self.with_enemy(chevron=None)), [])

    def test_cover_accepted_and_rejections(self):
        # 12-05 Head U2: 갈매기표 없는 마름모(엄폐물 뒤 적) 조건
        cover = {'w_px': [16, 18], 'h_px': [16, 19], 'fill': [0.54, 0.67], 'aspect': [0.75, 1.15]}
        self.assertEqual(validate_card(self.with_enemy(cover=cover)), [])
        self.assertEqual(validate_card(self.with_enemy(cover=None)), [])
        cases = [('not object', [1], 'cover: 객체가 아님'), ('w_px reversed', dict(cover, w_px=[18, 16]), 'cover.w_px'),
                 ('h_px zero', dict(cover, h_px=[0, 19]), 'cover.h_px'), ('fill over 1', dict(cover, fill=[0.5, 1.2]), 'cover.fill'),
                 ('aspect one', dict(cover, aspect=[1.0]), 'cover.aspect')]
        for k in cover:
            cases.append((f'missing {k}', {kk: v for kk, v in cover.items() if kk != k}, f'cover.{k}'))
        for label, cov, text in cases:
            with self.subTest(label=label):
                self.assertProblem(self.with_enemy(cover=cov), text)

    def test_lone_chevron_accepted_and_rejections(self):
        # 12-05 Head U3: 해골에 딸리지 않은 고립 갈매기표 조건
        lone = {'w_px': [5, 10], 'h_px': [3, 6], 'fill': [0.3, 0.75], 'aspect': [1.3, 2.6], 'region': [0.34, 0.2, 0.66, 0.63],
                'ring_px': 4, 'ring_max': 0.2, 'loose_ranges': [[[0, 80, 100], [12, 255, 255]]], 'aim_dy_px': 20}
        self.assertEqual(validate_card(self.with_enemy(lone_chevron=lone)), [])
        self.assertEqual(validate_card(self.with_enemy(lone_chevron=None)), [])
        cases = [('not object', [1], 'lone_chevron: 객체가 아님'), ('w_px reversed', dict(lone, w_px=[10, 5]), 'lone_chevron.w_px'),
                 ('fill over 1', dict(lone, fill=[0.3, 1.5]), 'lone_chevron.fill'),
                 ('region outside', dict(lone, region=[0.3, 0.2, 1.4, 0.6]), 'lone_chevron.region'),
                 ('ring_px zero', dict(lone, ring_px=0), 'lone_chevron.ring_px'),
                 ('ring_max zero', dict(lone, ring_max=0), 'lone_chevron.ring_max'),
                 ('ring_max over 1', dict(lone, ring_max=1.5), 'lone_chevron.ring_max'),
                 ('aim_dy_px text', dict(lone, aim_dy_px='20'), 'lone_chevron.aim_dy_px'),
                 ('loose empty', dict(lone, loose_ranges=[]), 'lone_chevron.loose_ranges'),
                 ('loose reversed', dict(lone, loose_ranges=[[[12, 80, 100], [0, 255, 255]]]), 'lone_chevron.loose_ranges')]
        for k in lone:
            cases.append((f'missing {k}', {kk: v for kk, v in lone.items() if kk != k}, f'lone_chevron.{k}'))
        for label, value, text in cases:
            with self.subTest(label=label):
                self.assertProblem(self.with_enemy(lone_chevron=value), text)

    def test_crosshair_accepted_and_rejections(self):
        # 12-05 Head U5: 조준선 색·명중 X(카드 값은 40~42차 저장 프레임 실측)
        xh = {'tick_half_px': 5, 'tick_dx_px': [6, 44], 'min_px': 5, 'mark_d_px': [6, 17], 'mark_min': 3, 'mark_quads': 3,
              'red': [60, 45, 40], 'cyan': [90, 90, 40, 70]}
        self.assertEqual(validate_card(self.with_enemy(crosshair=xh)), [])
        cases = [('not object', [1], 'crosshair: 객체가 아님'), ('tick_half_px zero', dict(xh, tick_half_px=0), 'crosshair.tick_half_px'),
                 ('min_px text', dict(xh, min_px='5'), 'crosshair.min_px'),
                 ('tick_dx reversed', dict(xh, tick_dx_px=[44, 6]), 'crosshair.tick_dx_px'),
                 ('mark_d zero', dict(xh, mark_d_px=[0, 17]), 'crosshair.mark_d_px'),
                 ('mark_min float', dict(xh, mark_min=2.5), 'crosshair.mark_min'),
                 ('mark_quads 5', dict(xh, mark_quads=5), 'crosshair.mark_quads'),
                 ('mark_quads 0', dict(xh, mark_quads=0), 'crosshair.mark_quads'),
                 ('red two values', dict(xh, red=[60, 45]), 'crosshair.red'),
                 ('cyan over 255', dict(xh, cyan=[90, 90, 40, 300]), 'crosshair.cyan'),
                 ('cyan three values', dict(xh, cyan=[90, 90, 40]), 'crosshair.cyan')]
        for k in xh:
            cases.append((f'missing {k}', {kk: v for kk, v in xh.items() if kk != k}, f'crosshair.{k}'))
        for label, value, text in cases:
            with self.subTest(label=label):
                self.assertProblem(self.with_enemy(crosshair=value), text)

    def test_cyan_grace_and_relocate_accepted_and_rejections(self):
        import json
        base = flatten(json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8')))[0]
        self.assertEqual(validate_card(base), [])
        self.assertEqual(base['mission']['combat']['cyan_grace_ms'], 2500)
        rl = base['mission']['retreat']['relocate']
        self.assertEqual({k: rl[k] for k in ('stall_ms', 'strafe_ms', 'advance_ms')},
                         {'stall_ms': 3000, 'strafe_ms': 1000, 'advance_ms': 2000})
        for label, path, value, text in (
                ('grace zero', ('combat', 'cyan_grace_ms'), 0, 'combat.cyan_grace_ms'),
                ('grace text', ('combat', 'cyan_grace_ms'), '2500', 'combat.cyan_grace_ms'),
                ('relocate not object', ('retreat', 'relocate'), [1], 'retreat.relocate: 객체여야 함'),
                ('stall zero', ('retreat', 'relocate', 'stall_ms'), 0, 'retreat.relocate.stall_ms'),
                ('strafe negative', ('retreat', 'relocate', 'strafe_ms'), -1, 'retreat.relocate.strafe_ms'),
                ('advance text', ('retreat', 'relocate', 'advance_ms'), '2000', 'retreat.relocate.advance_ms')):
            with self.subTest(label=label):
                d = copy.deepcopy(base)
                node = d['mission']
                for k in path[:-1]:
                    node = node[k]
                node[path[-1]] = value
                self.assertProblem(d, text)
        for k in ('stall_ms', 'strafe_ms', 'advance_ms'):
            with self.subTest(missing=k):
                d = copy.deepcopy(base)
                del d['mission']['retreat']['relocate'][k]
                self.assertProblem(d, f'retreat.relocate.{k}')
        for c in ('left', 'right', 'forward'):                                 # 리뷰 P3: 옆걸음·전진 키
            with self.subTest(control=c):
                d = copy.deepcopy(base)
                d['controls'][c] = None
                self.assertProblem(d, f'retreat.relocate: controls.{c}.key')

    def test_relocate_events_registered(self):
        for kind, keys in (('relocate_start', 'n, kind, key, bearing, src, side_l, side_r, front_blocked'),
                           ('relocate_end', 'reason, ms, flipped')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual(EVENT_DATA[kind], keys)

    def test_fire_chevron_event_registered(self):
        self.assertIn('fire_chevron', EVENT_KINDS)
        self.assertEqual(EVENT_DATA['fire_chevron'], 'x, y, w, h, ring, yaw, pitch, reticle')

    def test_fire_reticle_red_event_and_card_key_registered(self):
        # 12-05 Head U5c: 조준선 빨강 발사
        self.assertIn('fire_reticle_red', EVENT_KINDS)
        self.assertEqual(EVENT_DATA['fire_reticle_red'], 'streak')
        self.assertIsNone(validate_event({'t_ns': 1, 'src': 'bt', 'kind': 'fire_reticle_red', 'session': 's',
                                          'data': {'streak': 2}}))
        self.assertIn('mission.combat.reticle_red', CARD_KEYS)
        self.assertIn('streak', CARD_KEYS['mission.combat.reticle_red'])

    def test_reticle_red_accepted_and_rejections(self):
        for clause in ({}, {'streak': 1}, {'streak': 2, 'note': '근거'}, {'streak': 5}, None):    # null은 절이 없는 것
            with self.subTest(clause=clause):
                d = combat_card({'reticle_red': clause}, ENEMY_XH)
                self.assertEqual(validate_card(d), [])
                GameCard.from_dict(d)
        c = GameCard.from_dict(combat_card({'reticle_red': {'streak': 3, 'note': 'x'}}, ENEMY_XH))
        self.assertEqual(c.mission()['combat']['reticle_red'], {'streak': 3, 'note': 'x'})
        self.assertNotIn('reticle_red', GameCard.from_dict(combat_card()).mission()['combat'])
        for bad in (0, -1, 1.5, '2', True, None):
            with self.subTest(streak=bad):
                self.assertProblem(combat_card({'reticle_red': {'streak': bad}}, ENEMY_XH), 'combat.reticle_red.streak')
        for bad in (2, [2], 'streak', True):
            with self.subTest(clause=bad):
                self.assertProblem(combat_card({'reticle_red': bad}, ENEMY_XH), 'combat.reticle_red: 객체여야 함')
        with self.assertRaises(CardError):
            GameCard.from_dict(combat_card({'reticle_red': {'streak': 0}}, ENEMY_XH))

    def test_reticle_red_needs_the_crosshair_perception(self):
        # 리뷰 P3: reticle_state 신호는 perception.enemy_marker.crosshair가 낸다. 없으면 절이 조용히 죽으니 검증이 거부한다
        text = 'combat.reticle_red: perception.enemy_marker.crosshair가 필요함'
        self.assertProblem(combat_card({'reticle_red': {}}), text)                              # 마커는 있고 crosshair가 없다
        self.assertProblem(combat_card({'reticle_red': {'streak': 2}}, dict(ENEMY, crosshair=None)), text)
        self.assertEqual(validate_card(combat_card({'reticle_red': {}}, ENEMY_XH)), [])
        for absent in (combat_card(), combat_card({'reticle_red': None})):                      # 절이 없으면 crosshair 없이도 통과
            self.assertFalse(any('reticle_red' in p for p in validate_card(absent)))
        with self.assertRaises(CardError):
            GameCard.from_dict(combat_card({'reticle_red': {}}))

    def test_cyberpunk_card_has_the_reticle_red_clause_and_its_note(self):
        import json
        base = flatten(json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8')))[0]
        clause = base['mission']['combat']['reticle_red']
        self.assertEqual(clause['streak'], 2)
        self.assertIn('65%', clause['note'])
        self.assertTrue(any('fire_reticle_red' in n and '연속 2관측' in n and '청록' in n and '탄약' in n for n in base['notes']))
        self.assertEqual(validate_card(base), [])
        del base['mission']['combat']['reticle_red']                          # 절을 지워도 카드는 통과한다(꺼질 뿐)
        self.assertEqual(validate_card(base), [])

    # ---------------------------------------------------------- 맞은 쪽으로 돌기(U4b)

    @staticmethod
    def hit_card(clause, hit_direction=HIT_DIRECTION):
        """mission.combat.hit_turn 절과 그에 필요한 perception(enemy_marker·combat, hit_direction은 None이면 뺀다)을 갖춘 카드."""
        sec = dict(FIRE, hit_turn=clause)
        extra = {} if hit_direction is None else {'hit_direction': hit_direction}
        return card({'combat': sec}, enemy_marker=ENEMY, combat=COMBAT, **extra)

    def test_hit_turn_event_and_card_key_registered(self):
        # 12-05 Head U4b: 맞은 쪽으로 돌기
        self.assertIn('hit_turn', EVENT_KINDS)
        self.assertEqual(EVENT_DATA['hit_turn'], 'deg, units, behind, gain')      # 12-05 Head U4c: behind(bool)와 쓴 gain
        self.assertIsNone(validate_event({'t_ns': 1, 'src': 'bt', 'kind': 'hit_turn', 'session': 's',
                                          'data': {'deg': -118.0, 'units': -1180, 'behind': False, 'gain': 0.5}}))
        self.assertIn('mission.combat.hit_turn', CARD_KEYS)
        for key in ('min_deg', 'streak', 'gap_ms', 'hold_ms', 'gain', 'target_ms', 'behind_deg', 'behind_gain',
                    'scan_gap_ms', 'route_scan_active', 'perception.hit_direction'):
            self.assertIn(key, CARD_KEYS['mission.combat.hit_turn'])

    def test_hit_turn_accepted_and_rejections(self):
        full = {'min_deg': 60, 'streak': 2, 'gap_ms': 2000, 'hold_ms': 1200, 'gain': 1.0, 'target_ms': 1000, 'behind_deg': 145,
                'behind_gain': 1.0, 'scan_gap_ms': 6000, 'note': '근거'}
        for clause in ({}, full, {'min_deg': 179.5}, {'min_deg': 0.5}, {'gain': 0.5}, {'streak': 3}, None,   # null은 절이 없는 것
                       {'behind_deg': 179.5}, {'behind_deg': 60.5}, {'min_deg': 100, 'behind_deg': 100.5}, {'scan_gap_ms': 0.5}):
            with self.subTest(clause=clause):
                d = self.hit_card(clause)
                self.assertEqual(validate_card(d), [])
                GameCard.from_dict(d)
        self.assertEqual(GameCard.from_dict(self.hit_card(full)).mission()['combat']['hit_turn'], full)
        self.assertNotIn('hit_turn', GameCard.from_dict(combat_card()).mission()['combat'])
        for key, bads in (('min_deg', (0, -1, 180, 200, 180.5, '60', True, None)), ('streak', (0, -1, 1.5, '2', True, None)),
                          ('gap_ms', (0, -1, '2000', True, None)), ('hold_ms', (0, -1, '1200', True, None)),
                          ('gain', (0, -1, 0.0, '1', True, None)), ('target_ms', (0, -1, '1000', True, None)),
                          ('behind_gain', (0, -1, 0.0, '1', True, None)), ('scan_gap_ms', (0, -1, 0.0, '6000', True, None)),
                          ('behind_deg', (60, 50, 180, 180.5, 200, '145', True, None))):   # behind_deg는 min_deg(기본 60) 초과 180 미만(180이면 큰 돌기가 꺼진다)
            for bad in bads:
                with self.subTest(key=key, bad=bad):
                    self.assertProblem(self.hit_card({key: bad}), f'combat.hit_turn.{key}')
        for clause in ({'min_deg': 100, 'behind_deg': 100}, {'min_deg': 100, 'behind_deg': 90}):   # behind_deg <= min_deg는 거절
            with self.subTest(clause=clause):
                self.assertProblem(self.hit_card(clause), 'combat.hit_turn.behind_deg')
        for bad in (2, [2], 'min_deg', True):
            with self.subTest(clause=bad):
                self.assertProblem(self.hit_card(bad), 'combat.hit_turn: 객체여야 함')
        with self.assertRaises(CardError):
            GameCard.from_dict(self.hit_card({'streak': 0}))

    def test_hit_turn_needs_the_hit_direction_perception(self):
        # 신호 hit_direction_deg는 perception.hit_direction이 낸다. 없으면 절이 조용히 죽으니 검증이 거부한다
        text = 'combat.hit_turn: perception.hit_direction이 필요함'
        self.assertProblem(self.hit_card({}, None), text)
        self.assertProblem(self.hit_card({'min_deg': 60}, None), text)
        self.assertEqual(validate_card(self.hit_card({})), [])
        self.assertFalse(any('hit_turn' in p for p in validate_card(self.hit_card(None, None))))   # 절이 없으면 지각 없이도 통과
        self.assertFalse(any('hit_turn' in p for p in validate_card(combat_card())))
        with self.assertRaises(CardError):
            GameCard.from_dict(self.hit_card({}, None))

    def test_cyberpunk_card_has_the_hit_turn_clause_and_its_note(self):
        import json
        base = flatten(json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8')))[0]
        clause = base['mission']['combat']['hit_turn']
        self.assertEqual({k: clause[k] for k in ('min_deg', 'streak', 'gap_ms', 'hold_ms', 'gain', 'target_ms', 'behind_deg', 'behind_gain', 'scan_gap_ms')},
                         {'min_deg': 60, 'streak': 2, 'gap_ms': 4000, 'hold_ms': 1500, 'gain': 0.5, 'target_ms': 1000,
                          'behind_deg': 145, 'behind_gain': 1.0, 'scan_gap_ms': 6000})   # 12-05 Head U4c, R9
        self.assertIn('U4c', clause['note'])
        self.assertIn('R9', clause['note'])
        self.assertIn('45차', clause['note'])
        self.assertIn('220', clause['note'])
        self.assertEqual(validate_card(base), [])
        del base['perception']['hit_direction']                               # 지각이 없으면 카드가 거부한다
        self.assertTrue(any('combat.hit_turn: perception.hit_direction이 필요함' in p for p in validate_card(base)))
        base = flatten(json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8')))[0]
        del base['mission']['combat']['hit_turn']                             # 절을 지워도 카드는 통과한다(꺼질 뿐)
        self.assertEqual(validate_card(base), [])

    # ---------------------------------------------------------- combat 거부

    def test_fire_key_rejections(self):
        for label, change in (('wrong key', {'fire_key': 'enter'}), ('letter', {'fire_key': 'w'}),
                              ('not text', {'fire_key': 1}), ('null', {'fire_key': None})):
            with self.subTest(label=label):
                self.assertProblem(combat_card(change), 'combat.fire_key')
        d = combat_card()
        del d['mission']['combat']['fire_key']
        self.assertProblem(d, 'combat.fire_key')

    def test_fire_key_must_not_be_a_control(self):
        d = combat_card()
        d['controls']['fire'] = {'key': 'mouse_left'}
        self.assertProblem(d, 'controls.fire')
        d['controls']['fire'] = {'key': 'mouse_right'}          # 발사 키가 아닌 마우스 키는 이 규칙이 막지 않는다
        self.assertEqual(validate_card(d), [])

    def test_fire_ms_rejections(self):
        for bad in (10, 19, 6001, 0, -5, 'x', True):
            with self.subTest(value=bad):
                self.assertProblem(combat_card({'fire_ms': bad}), 'combat.fire_ms')
        for ok in (20, 80, 6000):
            with self.subTest(ok=ok):
                self.assertEqual(validate_card(combat_card({'fire_ms': ok})), [])

    def test_non_positive_numbers_rejected(self):
        for k in ('fire_interval_ms', 'align_deg', 'turn_gain', 'max_pitch_deg', 'engage_ms', 'yield_ms', 'lost_ms'):
            for bad in (0, -1, 'x'):
                with self.subTest(key=k, value=bad):
                    self.assertProblem(combat_card({k: bad}), f'combat.{k}')

    def test_pitch_scale_rejections(self):
        for bad in (0, 0.0, 'x', None):
            with self.subTest(value=bad):
                self.assertProblem(combat_card({'pitch_scale': bad}), 'combat.pitch_scale')
        for ok in (1.0, -1.0, 0.5):
            with self.subTest(ok=ok):
                self.assertEqual(validate_card(combat_card({'pitch_scale': ok})), [])

    def test_combat_section_must_be_object(self):
        self.assertProblem(card({'combat': 'fire'}, enemy_marker=ENEMY, combat=COMBAT), 'mission.combat: 객체가 아님')

    def test_combat_needs_enemy_marker(self):
        self.assertProblem(card({'combat': FIRE}, combat=COMBAT), 'perception.enemy_marker가 필요')
        d = card({'combat': FIRE}, enemy_marker=None, combat=COMBAT)
        self.assertProblem(d, 'perception.enemy_marker가 필요')

    def test_combat_needs_perception_combat(self):
        self.assertProblem(card({'combat': FIRE}, enemy_marker=ENEMY), 'perception.combat가 필요')
        d = card({'combat': FIRE}, enemy_marker=ENEMY, combat=None)
        self.assertProblem(d, 'perception.combat가 필요')

    def test_combat_without_any_perception(self):
        d = card({'combat': FIRE})
        problems = validate_card(d)
        self.assertTrue(any('perception.enemy_marker' in p for p in problems), problems)
        self.assertTrue(any('perception.combat' in p for p in problems), problems)

    def test_other_sections_unaffected_by_combat_rule(self):
        d = card({'marker': {}})
        self.assertProblem(d, 'perception.quest_marker가 필요')
        self.assertFalse(any('combat' in p for p in validate_card(d)))

    # ---------------------------------------------------------- 조회

    def test_absent_sections_give_none(self):
        c = GameCard.from_dict(copy.deepcopy(VIRTUAL_CARD))
        self.assertIsNone(c.enemy_marker())
        self.assertIsNone(c.mission())

    def test_enemy_marker_fills_defaults(self):
        e = GameCard.from_dict(combat_card()).enemy_marker()
        self.assertEqual(e, {**ENEMY, 'ref_width': 1280, 'aspect': [0.5, 1.5], 'fill': [0.6, 1.0], 'aim_dy': 0.0,
                             'exclude': []})
        self.assertNotIn('chevron', e)

    def test_enemy_marker_explicit_values_win(self):
        spec = dict(ENEMY, chevron=CHEVRON, aim_dy=0.06, aspect=[0.6, 1.05], fill=[0.7, 0.92], ref_width=1920,
                    exclude=[[0, 0, 0.25, 0.12]])
        e = GameCard.from_dict(combat_card(enemy=spec)).enemy_marker()
        self.assertEqual(e, spec)

    def test_mission_combat_fills_defaults(self):
        m = GameCard.from_dict(combat_card({'fire_ms': 120, 'pitch_scale': -1.0})).mission()
        self.assertEqual(m['combat'], {'fire_key': 'mouse_left', 'fire_ms': 120, 'fire_interval_ms': 250,
                                       'align_deg': 2.0, 'turn_gain': 0.7, 'pitch_scale': -1.0, 'max_pitch_deg': 20,
                                       'engage_ms': 1500, 'yield_ms': 2500, 'lost_ms': 500})

    def test_default_mission_has_combat_defaults_without_fire_key(self):
        self.assertNotIn('fire_key', DEFAULT_MISSION['combat'])
        self.assertEqual(DEFAULT_MISSION['combat']['fire_ms'], 80)

    def test_lookups_return_deep_copies(self):
        c = GameCard.from_dict(combat_card(enemy=dict(ENEMY, chevron=CHEVRON)))
        c.enemy_marker()['aspect'].append(9)
        c.enemy_marker()['ranges'].clear()
        c.enemy_marker()['chevron']['dy_px'].append(1)
        c.enemy_marker()['exclude'].append([0, 0, 1, 1])
        e = c.enemy_marker()
        self.assertEqual(e['aspect'], [0.5, 1.5])
        self.assertEqual(len(e['ranges']), 2)
        self.assertEqual(e['chevron']['dy_px'], [12, 30])
        self.assertEqual(e['exclude'], [])

    def test_card_error_on_bad_combat(self):
        with self.assertRaises(CardError):
            GameCard.from_dict(combat_card({'fire_key': 'enter'}))
        with self.assertRaises(CardError):
            GameCard.from_dict(combat_card(enemy={'ranges': []}))

    # ---------------------------------------------------------- 기존 카드

    def test_existing_cards_still_validate(self):
        for game in ('cyberpunk2077', 'arena', 'unload'):
            path = GAMES / game / 'gamecard.json'
            with self.subTest(game=game):
                self.assertTrue(path.exists(), path)
                c = GameCard.load(path)
                if game != 'cyberpunk2077':        # 사이버펑크 카드는 전투 절을 더할 수 있다
                    self.assertIsNone(c.enemy_marker())
                    m = c.mission()
                    self.assertTrue(m is None or 'combat' not in m)

    def test_all_shipped_cards_validate(self):
        paths = sorted(GAMES.glob('*/gamecard.json'))
        self.assertTrue(paths)
        for path in paths:
            with self.subTest(game=path.parent.name):
                GameCard.load(path)


class WeaponCardTest(unittest.TestCase):
    """12-05 Head U6: 카드 mission.weapon(switch·reload)의 검증, 새 사건·카드 키 등록, 사이버펑크 카드 값."""

    @staticmethod
    def weapon_card(clause, ammo=AMMO, combat=COMBAT):
        perception = {}
        if ammo is not None:
            perception['ammo'] = ammo
        if combat is not None:
            perception['combat'] = combat
        return card({'weapon': clause}, **perception)

    def assertProblem(self, data, text):
        problems = validate_card(data)
        self.assertTrue(any(text in p for p in problems), f'{text!r} not in {problems}')

    def test_events_and_card_key_registered(self):
        for kind, keys in (('weapon_switch', 'from, to, mag, reserve'), ('reload', 'mag, reserve')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)
                self.assertEqual(EVENT_DATA[kind], keys)
                self.assertIsNone(validate_event({'t_ns': 1, 'src': 'bt', 'kind': kind, 'session': 's', 'data': {}}))
        self.assertIn('mission.weapon', CARD_KEYS)
        for key in ('switch', 'reload', 'wait_ms', 'gap_ms', 'mag_max', 'perception.ammo'):
            self.assertIn(key, CARD_KEYS['mission.weapon'])

    def test_accepted_clauses(self):
        full = {'switch': {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80},
                'reload': {'key': 'r', 'gap_ms': 3000, 'tap_ms': 80, 'mag_max': 0}, 'note': '근거'}
        for clause in (full, {}, {'switch': {}}, {'reload': {}}, {'switch': {'keys': ['2']}}, {'switch': {'keys': ['3', '1']}},
                       {'switch': None, 'reload': {'mag_max': 2}}, {'reload': {'gap_ms': 0.5, 'tap_ms': 1}}):
            with self.subTest(clause=clause):
                d = self.weapon_card(clause)
                self.assertEqual(validate_card(d), [])
                GameCard.from_dict(d)
        self.assertEqual(GameCard.from_dict(self.weapon_card(full)).mission()['weapon'], full)
        self.assertNotIn('weapon', GameCard.from_dict(combat_card()).mission())

    def test_switch_keys_only_1_2_3(self):
        for bad in (['4'], ['0'], ['1', '4'], ['1', '1'], [], '1', [1], ['r'], ['mouse_right'], ['f'], [None], ['10']):
            with self.subTest(keys=bad):
                self.assertProblem(self.weapon_card({'switch': {'keys': bad}}), 'weapon.switch.keys')
        with self.assertRaises(CardError):
            GameCard.from_dict(self.weapon_card({'switch': {'keys': ['4']}}))

    def test_reload_key_only_r(self):
        for bad in ('e', 'f', 'R', '1', '', None, 1, ['r'], 'mouse_right'):
            with self.subTest(key=bad):
                self.assertProblem(self.weapon_card({'reload': {'key': bad}}), 'weapon.reload.key')
        with self.assertRaises(CardError):
            GameCard.from_dict(self.weapon_card({'reload': {'key': 'e'}}))

    def test_numbers_must_be_positive(self):
        for sub, keys in (('switch', ('wait_ms', 'tap_ms')), ('reload', ('gap_ms', 'tap_ms'))):
            for key in keys:
                for bad in (0, -1, '1500', True, None):
                    with self.subTest(sub=sub, key=key, bad=bad):
                        self.assertProblem(self.weapon_card({sub: {key: bad}}), f'weapon.{sub}.{key}')
        for bad in (-1, 1.5, '0', True, None):
            with self.subTest(mag_max=bad):
                self.assertProblem(self.weapon_card({'reload': {'mag_max': bad}}), 'weapon.reload.mag_max')

    def test_subclauses_must_be_objects(self):
        for sub in ('switch', 'reload'):
            for bad in (2, [2], 'x', True):
                with self.subTest(sub=sub, bad=bad):
                    self.assertProblem(self.weapon_card({sub: bad}), f'weapon.{sub}: 객체여야 함')
        self.assertProblem(card({'weapon': 'x'}, ammo=AMMO, combat=COMBAT), 'mission.weapon: 객체가 아님')

    def test_needs_the_ammo_perception_and_for_switch_the_combat_one(self):
        self.assertProblem(self.weapon_card({}, ammo=None), 'weapon: perception.ammo가 필요함')
        self.assertProblem(self.weapon_card({'reload': {}}, ammo=None), 'weapon: perception.ammo가 필요함')
        self.assertProblem(self.weapon_card({'switch': {}}, combat=None), 'weapon.switch: perception.combat이 필요함')
        self.assertEqual(validate_card(self.weapon_card({'reload': {}}, combat=None)), [])     # 재장전은 전투 신호가 필요 없다
        with self.assertRaises(CardError):
            GameCard.from_dict(self.weapon_card({}, ammo=None))

    def test_default_mission_has_an_empty_weapon_section(self):
        self.assertEqual(DEFAULT_MISSION['weapon'], {})
        self.assertEqual(GameCard.from_dict(self.weapon_card({})).mission()['weapon'], {})

    def test_cyberpunk_card_has_the_weapon_clause_and_its_note(self):
        import json
        base = flatten(json.loads((GAMES / 'cyberpunk2077' / 'gamecard.json').read_text(encoding='utf-8')))[0]
        weapon = base['mission']['weapon']
        self.assertEqual(weapon['switch'], {'keys': ['1', '2', '3'], 'wait_ms': 1500, 'tap_ms': 80})
        self.assertEqual(weapon['reload'], {'key': 'r', 'gap_ms': 3000, 'tap_ms': 80, 'mag_max': 0})
        self.assertIn('43차', weapon['note'])
        self.assertIn('163', weapon['note'])
        self.assertEqual(validate_card(base), [])
        for k in ('switch', 'reload'):                                         # 절을 지워도 카드는 통과한다(그 기능만 꺼진다)
            d = json.loads(json.dumps(base))
            del d['mission']['weapon'][k]
            self.assertEqual(validate_card(d), [])
        for c in (v['key'] for v in base['controls'].values() if isinstance(v, dict) and 'key' in v):
            self.assertNotIn(c, ('1', '2', '3', 'r'))                           # 키는 controls에 두지 않는다(SLM 행동 목록에 새지 않게)
        del base['perception']['ammo']
        self.assertTrue(any('weapon: perception.ammo가 필요함' in p for p in validate_card(base)))


if __name__ == '__main__':
    unittest.main()
