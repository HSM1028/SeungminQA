"""mission_goal 시험(12-06 Head U14): 목표 바로 앞·돌파 중에는 맞은 쪽 돌기와 새 물러나기가 몸을 경로 반대로 돌려세우지 않는다.
71차 85.07초 hit_turn(-178.5도)과 80.97초(-98.4도 x 0.5), 65차 107.45초 물러나기(고정 180도)의 재현.
시험: python -m unittest agent.tests.test_mission_goal"""
import unittest
from pathlib import Path

from agent.contracts import CARD_KEYS
from agent.runtime.mission_goal import turn_allowed
from agent.runtime.mission_retreat import CombatRetreat, retreat_ready
from agent.tests.test_combat_card import combat_card
from agent.tests.test_mission_combat import MS, F, R, S
from agent.tests.test_mission_hitturn import HIT, HitRig, dx_sum, hcard
from agent.tests.test_mission_retreat import RetreatRig
from agent.world.gamecard import GameCard, validate_card

GAMES = Path(__file__).resolve().parents[2] / 'games'
GUARD = {'max_deg': 60, 'dist_fresh_ms': 20_000}
BREAK = {'close_m': 15, 'close_deg': 60}


def gcard(guard=GUARD, breakaway=BREAK, gain=1.0):
    """hit_turn(gain)·goal_guard·retreat.breakaway가 있는 카드. guard·breakaway가 None이면 그 절이 없다."""
    over = {} if guard is None else {'goal_guard': dict(guard) if isinstance(guard, dict) else guard}
    card = hcard(dict(HIT, gain=gain), **over)
    if breakaway is not None:
        card._mission['retreat']['breakaway'] = dict(breakaway)
    return card


def set_dist(rig, m=10, t_ms=None, age_ms=2000) -> None:
    t = rig.t_ms - age_ms if t_ms is None else t_ms
    rig.bb.set('objective_dist', {'stable_m': m, 'stable_t_ns': int(t * MS)})


def hit_rig(card=None, deg=-178.5, t_ms=30_000, m=10, age_ms=15_000, bearing=39.4, visible=True, **sig) -> HitRig:
    """t_ms에 호 deg의 연속 2관측과 경로 신호를 올리고 age_ms 전의 목표 확정 거리 m을 둔다(m이 None이면 거리 없음)."""
    rig = HitRig(card or gcard())
    rig.arc(deg=deg, n=2, dt_ms=t_ms, route_visible=visible, route_bearing=bearing, **sig)
    if m is not None:
        set_dist(rig, m, age_ms=age_ms)
    return rig


def retreat_rig(card=None, t_ms=30_000, m=10, age_ms=2000, bearing=5.1, visible=True, **sig) -> RetreatRig:
    rig = RetreatRig(card or gcard())
    rig.observe(dt_ms=t_ms, **{'enemy_seen': False, 'route_visible': visible, 'route_bearing': bearing, **sig})
    if m is not None:
        set_dist(rig, m, age_ms=age_ms)
    return rig


def breakthrough(rig, ahead_ms=5000) -> None:
    rig.bb.set('breakthrough', {'active': True, 'until_ns': int((rig.t_ms + ahead_ms) * MS)})


# 문이 꺼지는 조건 하나씩: (카드 인자, 관측·거리 인자)
OFF = {
    'no clause': ({'guard': None}, {}),
    'clause not an object': ({'guard': 'on'}, {}),
    'farther than close_m': ({}, {'m': 16}),
    'stale distance': ({}, {'age_ms': 20_001}),
    'no distance': ({}, {'m': None}),
    'no close_m': ({'breakaway': {'close_deg': 60}}, {}),
    'no breakaway section': ({'breakaway': None}, {}),
    'route behind': ({}, {'bearing': 120.0}),
    'route hidden': ({}, {'visible': False, 'bearing': 0.0}),
    'route_visible not True itself': ({}, {'visible': 1}),
}


class HitTurnGuardTest(unittest.TestCase):
    def assertBlocked(self, rig):
        self.assertFalse(rig.ready())
        status, sent = rig.turn()
        self.assertIs(status, F)
        self.assertEqual(sent, [])
        self.assertEqual(rig.kinds('hit_turn'), [])
        self.assertIsNone(rig.bb.get('combat_hit_turn'))

    def test_run71_at_85s_does_not_turn_back_from_the_goal(self):
        rig = hit_rig(t_ms=85_070, age_ms=85_070 - 70_340, marker_bearing=14.7)
        self.assertBlocked(rig)

    def test_run71_at_81s_the_scaled_angle_is_judged(self):
        rig = hit_rig(gcard(gain=0.5), deg=-98.4, t_ms=80_970, age_ms=80_970 - 70_340, bearing=26.0)
        self.assertBlocked(rig)
        rig = hit_rig(gcard(None, gain=0.5), deg=-98.4, t_ms=80_970, age_ms=80_970 - 70_340, bearing=26.0)
        self.assertTrue(rig.ready())                                      # 대조군: 절이 없으면 돈다

    def test_a_turn_close_to_the_route_still_turns(self):
        rig = hit_rig(gcard(gain=0.5), deg=118.0, bearing=0.0)            # 실제 돌 각 59도
        self.assertTrue(rig.ready())
        status, sent = rig.turn()
        self.assertIs(status, S)
        self.assertEqual(dx_sum(sent), 590)

    def test_the_behind_gain_is_part_of_the_judged_angle(self):
        card = gcard(gain=0.5)
        rig = hit_rig(card, deg=100.0, bearing=0.0)                       # 50도
        self.assertTrue(rig.ready())
        rig.bb.set('hit_dir_streak', dict(rig.bb.get('hit_dir_streak'), behind_n=2))   # behind_gain 1.0: 100도
        self.assertBlocked(rig)

    def test_each_condition_off_keeps_the_old_turn(self):
        for name, (card_kw, kw) in OFF.items():
            with self.subTest(name):
                rig = hit_rig(gcard(**card_kw), **kw)
                self.assertTrue(rig.ready())
                self.assertIs(rig.turn()[0], S)

    def test_the_edges_of_distance_freshness_and_route_angle_block(self):
        for name, kw in (('m at close_m', {'m': 15}), ('age at dist_fresh_ms', {'age_ms': 20_000}),
                         ('bearing at close_deg', {'bearing': 60.0})):
            with self.subTest(name):
                self.assertBlocked(hit_rig(**kw))

    def test_bad_numbers_take_the_defaults(self):
        card = gcard({'max_deg': 'x', 'dist_fresh_ms': -1}, {'close_m': 15, 'close_deg': 0})
        self.assertBlocked(hit_rig(card))
        self.assertTrue(hit_rig(card, age_ms=20_001).ready())
        self.assertTrue(hit_rig(card, bearing=61.0).ready())
        self.assertTrue(hit_rig(gcard({}), deg=90.0, bearing=39.4).ready())    # 90 - 39.4 = 50.6

    def test_breaking_through_without_a_route_keeps_the_front(self):
        for deg, ok in ((-178.5, False), (130.0, False), (110.0, True), (-110.0, True)):   # gain 0.5: 65도 / 55도
            with self.subTest(deg=deg):
                rig = hit_rig(gcard(gain=0.5), deg=deg, m=None, visible=False, bearing=0.0)
                breakthrough(rig)
                if ok:
                    self.assertTrue(rig.ready())
                else:
                    self.assertBlocked(rig)

    def test_breaking_through_follows_a_visible_route_without_a_distance(self):
        for deg, ok in ((100.0, True), (-100.0, False)):
            with self.subTest(deg=deg):
                rig = hit_rig(deg=deg, m=None, bearing=90.0)
                breakthrough(rig)
                self.assertEqual(rig.ready(), ok)

    def test_an_expired_breakthrough_does_not_guard(self):
        rig = hit_rig(m=None, visible=False, bearing=0.0)
        breakthrough(rig, ahead_ms=0)
        self.assertTrue(rig.ready())

    def test_no_input_outside_combat(self):
        for combat in (False, None, 1):
            with self.subTest(combat=combat):
                self.assertBlocked(hit_rig(m=None, combat=combat))


class DeathTest(unittest.TestCase):
    def test_a_distance_read_before_the_last_death_does_not_guard(self):
        for death_ago_ms, allowed in ((5_000, True), (20_000, False)):          # 거리는 15초 전에 읽었다
            with self.subTest(death_ago_ms=death_ago_ms):
                rig = hit_rig()
                rig.bb.set('death_seen_ns', int((rig.t_ms - death_ago_ms) * MS))
                self.assertIs(rig.ready(), allowed)


class TurnAllowedTest(unittest.TestCase):
    def test_max_deg_is_a_circular_difference_from_the_reference(self):
        rig = hit_rig(m=None, visible=False, bearing=0.0)
        breakthrough(rig)
        for turn, ok in ((60.0, True), (-60.0, True), (60.1, False), (-60.1, False), (180.0, False)):
            with self.subTest(turn=turn):
                self.assertIs(turn_allowed(rig.make_ctx(), turn), ok)
        rig = hit_rig(m=None, bearing=170.0)
        breakthrough(rig)
        self.assertTrue(turn_allowed(rig.make_ctx(), -170.0))             # 원형 차이 20도
        self.assertFalse(turn_allowed(rig.make_ctx(), 0.0))
        self.assertEqual(rig.sent, [])


class RetreatGuardTest(unittest.TestCase):
    def test_run65_does_not_start_a_retreat_away_from_the_goal(self):
        rig = RetreatRig(gcard())
        rig.bb.set('combat_since_ns', 105_380 * MS)
        rig.observe(dt_ms=107_450, enemy_seen=False, route_visible=True, route_bearing=5.1)
        set_dist(rig, 10, t_ms=105_380)
        self.assertFalse(retreat_ready(rig.make_ctx()))
        self.assertEqual(rig.sent, [])
        rig.bb.set('objective_dist', None)                                # 대조군: 거리가 없으면 물러난다
        self.assertTrue(retreat_ready(rig.make_ctx()))
        CombatRetreat().start(rig.make_ctx())
        self.assertEqual(rig.kinds('retreat_start'), [{'n': 1, 'deg': 180.0, 'src': 'fixed'}])

    def test_each_condition_off_keeps_the_old_retreat(self):
        for name, (card_kw, kw) in OFF.items():
            with self.subTest(name):
                self.assertTrue(retreat_ready(retreat_rig(gcard(**card_kw), **kw).make_ctx()))
        self.assertFalse(retreat_ready(retreat_rig().make_ctx()))         # 대조군: 조건이 다 맞으면 막는다

    def test_the_first_angle_from_depth_is_judged(self):
        for deg, ok in ((-100.0, True), (100.0, False)):
            with self.subTest(deg=deg):
                rig = retreat_rig(bearing=-50.0)
                rig.bb.set('view', {'t_ns': int(rig.t_ms * MS)})
                rig.bb.set('retreat_open_deg', deg)
                rig.bb.set('retreat_open', 0.9)
                self.assertEqual(retreat_ready(rig.make_ctx()), ok)

    def test_a_running_retreat_is_not_cut(self):
        rig = retreat_rig(m=None)
        self.assertTrue(retreat_ready(rig.make_ctx()))
        rig.begin()
        self.assertIs(rig.tick()[0], R)                                   # 돌았다
        for _ in range(5):
            rig.observe(enemy_seen=False, route_visible=True, route_bearing=5.1)
            set_dist(rig, 10)
            self.assertTrue(retreat_ready(rig.make_ctx()))
            self.assertIs(rig.tick()[0], R)
        rig.halt()
        self.assertFalse(retreat_ready(rig.make_ctx()))                   # 새로 시작은 막힌다

    def test_not_in_combat_stays_not_ready(self):
        self.assertFalse(retreat_ready(retreat_rig(m=None, combat=False).make_ctx()))


class GoalGuardCardTest(unittest.TestCase):
    def test_card_key_documented(self):
        self.assertIn('mission.combat.goal_guard', CARD_KEYS)
        for key in ('max_deg', 'dist_fresh_ms', 'close_m', 'close_deg'):
            self.assertIn(key, CARD_KEYS['mission.combat.goal_guard'])

    def test_accepted_and_rejections(self):
        for clause in ({}, {'max_deg': 60, 'dist_fresh_ms': 20_000, 'note': '근거'}, None):
            with self.subTest(clause=clause):
                self.assertEqual(validate_card(combat_card({'goal_guard': clause})), [])
        for key in ('max_deg', 'dist_fresh_ms'):
            for bad in (0, -1, '60', True, None):
                with self.subTest(key=key, bad=bad):
                    problems = validate_card(combat_card({'goal_guard': {key: bad}}))
                    self.assertTrue(any(f'combat.goal_guard.{key}' in p for p in problems), problems)
        for bad in (2, [2], 'max_deg', True):
            with self.subTest(clause=bad):
                problems = validate_card(combat_card({'goal_guard': bad}))
                self.assertTrue(any('combat.goal_guard: 객체여야 함' in p for p in problems), problems)

    def test_cyberpunk_card_has_the_clause_and_blocks_run71(self):
        card = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        mission = card.mission()
        clause = mission['combat']['goal_guard']
        self.assertEqual((clause['max_deg'], clause['dist_fresh_ms']), (60, 20_000))
        self.assertIn('71차', clause['note'])
        self.assertEqual(mission['retreat']['breakaway']['close_m'], 15)
        rig = hit_rig(card, t_ms=85_070, age_ms=85_070 - 70_340, state='gameplay')
        self.assertFalse(rig.ready())
        rig.bb.set('objective_dist', None)                                # 대조군: 거리가 없으면 돈다
        self.assertTrue(rig.ready())


if __name__ == '__main__':
    unittest.main()
