"""mission_hitturn 잎 시험(12-05 Head U4b): 피격 방향 호가 등 뒤에 같은 부호로 연속 2관측 이어지면 그쪽으로 가로만 돌고,
돈 뒤 1.2초는 제자리에 서고, 2초에 한 번까지만 돈다. 45차 20261205-201459: 호가 등 뒤에 계속 떴는데 돌지 않아 발사 0.
시험: python -m unittest agent.tests.test_mission_hitturn"""
import unittest

from agent.bt import default_registry, load_tree
from agent.bt.registry import Registry
from agent.contracts import MAX_MOVE, MOUSE_KEYS
from agent.runtime.leaves import look_units, register_runtime_leaves
from agent.runtime.mission_combat import register_combat_leaves
from agent.runtime.mission_monitor import MissionMonitor
from agent.runtime.mission_hitturn import (DEFAULT_BEHIND_GAIN, DEFAULT_GAP_MS, DEFAULT_HOLD_MS, DEFAULT_MIN_DEG,
                                           DEFAULT_SCAN_GAP_MS, DEFAULT_TARGET_MS, hit_turn_holding, hit_turn_ready,
                                           scan_hold, turn_to_hit)
from agent.runtime.mission_trees import mission_library
from agent.tests.test_mission_combat import CHEV, F, MS, S
from agent.tests.test_mission_relocate import LCard
from agent.tests.test_mission_retreat import RetreatRig

HIT = {'min_deg': 60, 'streak': 2, 'gap_ms': 2000, 'hold_ms': 1200, 'gain': 1.0}
NO_SKULL = {'enemy_seen': False, 'enemy_count': 0}


def hcard(hit=True, **kw) -> LCard:
    """mission.combat.hit_turn(과 조준선 빨강 발사)이 있는 카드. hit가 dict면 그 값을 쓰고 False면 절이 없다."""
    over = {} if hit is False else {'hit_turn': dict(HIT) if hit is True else hit, 'reticle_red': {}}
    return LCard(**over, **kw)


class HitRig(RetreatRig):
    def __init__(self, card=None) -> None:
        super().__init__(card or hcard())

    def arc(self, deg=-118.0, n=2, t0_ms=None, dt_ms=100, behind_n=None, **sig) -> None:
        """관측 하나를 올리고 MissionMonitor가 썼을 bb.hit_dir_streak를 흉내 낸다(연속 n, 시작 시각 t0_ms 기본은 n-1 관측 전,
        recent_ns는 t0부터 지금까지 고르게 나눈 n개, behind_n 기본은 |deg| > 145이면 n 아니면 0). 실제 monitor로 bb를 만드는 시험은 MonitorLeafTest."""
        self.observe(dt_ms, **{**NO_SKULL, 'hit_direction_deg': deg, **sig})
        t0 = self.t_ms - 100 * (n - 1) if t0_ms is None else t0_ms
        times = [t0] if n == 1 else [t0 + (self.t_ms - t0) * i / (n - 1) for i in range(n)]   # 연속의 관측 시각(첫 것이 t0, 마지막이 지금)
        self.bb.set('hit_dir_streak', {'n': n, 'sign': 1 if deg > 0 else -1, 'deg': deg, 'frame_id': self.frame,
                                       't0_ns': int(t0 * MS), 't_ns': int(self.t_ms * MS),
                                       'recent_ns': [int(round(t * MS)) for t in times][-8:],
                                       'behind_n': (n if abs(deg) > 145 else 0) if behind_n is None else behind_n})

    def ready(self) -> bool:
        return hit_turn_ready(self.make_ctx())

    def holding(self) -> bool:
        return hit_turn_holding(self.make_ctx())

    def turn(self):
        self.sent.clear()
        status = turn_to_hit(self.make_ctx())
        return status, list(self.sent)


def dx_sum(sent) -> int:
    return sum(i.dx for i in sent if i.kind == 'move')


class ReadyAndTurnTest(unittest.TestCase):
    def test_one_observation_does_not_turn_two_same_sign_do_once(self):
        rig = HitRig()
        rig.arc(n=1)
        self.assertFalse(rig.ready())
        status, sent = rig.turn()
        self.assertIs(status, F)
        self.assertEqual(sent, [])
        rig.arc(n=2)
        self.assertTrue(rig.ready())
        status, sent = rig.turn()
        self.assertIs(status, S)
        units = look_units(rig.card, -118.0 * HIT['gain'])
        self.assertEqual(dx_sum(sent), units)                          # 한 번, 가로만(세로·발사 없음)
        self.assertEqual({i.kind for i in sent}, {'move'})
        self.assertTrue(all(i.dy == 0 and abs(i.dx) <= MAX_MOVE for i in sent))
        self.assertEqual(rig.kinds('hit_turn'), [{'deg': -118.0, 'units': units, 'behind': False, 'gain': HIT['gain']}])
        self.assertEqual(rig.bb.get('combat_hit_turn'), {'t_ns': int(rig.t_ms * MS), 'deg': -118.0, 'frame_id': rig.frame})
        self.assertFalse(any(i.key in MOUSE_KEYS for i in sent))

    def test_a_big_angle_is_split_by_send_look(self):
        rig = HitRig(hcard(units_per_degree=40))                         # -118도 x 40 = -4720 > MAX_MOVE
        rig.arc(n=2)
        status, sent = rig.turn()
        self.assertIs(status, S)
        self.assertGreater(len(sent), 1)
        self.assertEqual(dx_sum(sent), look_units(rig.card, -118.0))
        self.assertEqual(rig.kinds('hit_turn')[0]['units'], look_units(rig.card, -118.0))

    def test_gain_scales_the_angle_and_units_are_the_sum_sent(self):
        rig = HitRig(hcard(dict(HIT, gain=0.5)))
        rig.arc(deg=118.0, n=2)
        status, sent = rig.turn()
        self.assertIs(status, S)
        self.assertEqual(dx_sum(sent), look_units(rig.card, 59.0))
        self.assertEqual(rig.kinds('hit_turn')[0], {'deg': 118.0, 'units': look_units(rig.card, 59.0), 'behind': False, 'gain': 0.5})

    def test_streak_needs_the_card_value(self):
        rig = HitRig(hcard(dict(HIT, streak=3)))
        rig.arc(n=2)
        self.assertFalse(rig.ready())
        rig.arc(n=3)
        self.assertTrue(rig.ready())

    def test_small_or_missing_angle_does_not_turn(self):
        for deg in (60.0, -60.0, 59.9, 0.0, 10.0):
            with self.subTest(deg=deg):
                rig = HitRig()
                rig.arc(deg=deg, n=2)
                self.assertFalse(rig.ready())
        rig = HitRig()
        rig.arc(n=2)
        rig.bb.set('hit_dir_streak', {'n': 0, 'sign': 0, 'deg': None, 'frame_id': rig.frame, 't0_ns': None,
                                      't_ns': int(rig.t_ms * MS), 'recent_ns': []})       # 호가 없다(None)
        self.assertFalse(rig.ready())
        rig.arc(deg=60.1, n=2)
        self.assertTrue(rig.ready())
        rig = HitRig(hcard(dict(HIT, min_deg=100)))                      # 카드 값을 따른다
        rig.arc(deg=-99.0, n=2)
        self.assertFalse(rig.ready())

    def test_a_streak_from_an_old_frame_or_without_a_key_does_not_turn(self):
        rig = HitRig()
        self.assertFalse(rig.ready())                                    # bb 키 없음
        rig.arc(n=2)
        rig.observe(100, **NO_SKULL)                                     # 호 신호는 이 새 관측에 없다(frame_id가 다르다)
        self.assertFalse(rig.ready())
        rig.bb.set('hit_dir_streak', 'x')
        self.assertFalse(rig.ready())

    def test_at_most_one_turn_per_gap_whatever_the_sign(self):
        rig = HitRig()
        rig.arc(t0_ms=100, dt_ms=1000)                                    # 1000 ms에 돈다
        self.assertIs(rig.turn()[0], S)
        rig.arc(deg=-118.0, n=2, t0_ms=1500, dt_ms=1400)                  # 2400 ms: 돈 지 1400 ms, 연속은 돌기 뒤 관측
        self.assertFalse(rig.ready())
        self.assertIs(rig.turn()[0], F)
        rig.arc(deg=118.0, n=2, t0_ms=2500, dt_ms=500)                    # 2900 ms: 1900 ms 뒤, 부호가 바뀌어도(빙빙 돌기 방지) 안 돈다
        self.assertFalse(rig.ready())
        self.assertIs(rig.turn()[0], F)
        rig.arc(deg=118.0, n=2, t0_ms=2600, dt_ms=100)                    # 3000 ms: 2000 ms 뒤
        self.assertTrue(rig.ready())
        self.assertIs(rig.turn()[0], S)
        self.assertEqual(len(rig.kinds('hit_turn')), 2)

    def test_a_streak_made_with_observations_before_the_last_turn_does_not_turn_again(self):
        rig = HitRig()
        rig.arc(t0_ms=100, dt_ms=1000)                                    # 1000 ms에 돈다
        self.assertIs(rig.turn()[0], S)
        settle = 100                                                      # LOOK_SETTLE_MS
        rig.arc(n=2, t0_ms=900, dt_ms=2500)                               # 3500 ms: gap은 지났지만 연속이 돌기 전 관측에서 시작
        self.assertFalse(rig.ready())
        rig.arc(n=2, t0_ms=1000 + settle, dt_ms=0)                        # 돌기 + 안정 시각 정각: 아직 낡은 관측이다
        self.assertFalse(rig.ready())
        rig.bb.set('hit_ns', 1500 * MS)                                   # 돌기 뒤 새 피격(같은 각이라 이것이 있어야 다시 돈다)
        rig.arc(n=2, t0_ms=1000 + settle + 1, dt_ms=0)
        self.assertTrue(rig.ready())

    def test_never_when_unsafe(self):
        cases = {
            'combat off': ({'combat': False}, None), 'combat not True itself': ({'combat': 1}, None),
            'combat missing': ({'combat': None}, None),
            'dying state': ({'state': 'dying'}, None), 'hp 0': ({'hp': 0}, None),
            'bb.hp_dead': ({}, lambda r: r.bb.set('hp_dead', True)),
            'belief dead': ({}, lambda r: r.set_class('dead')), 'belief menu': ({}, lambda r: r.set_class('menu')),
            'forbidden': ({}, lambda r: r.bb.set('forbidden', True)),
            'stale frame': ({}, lambda r: r.bb.set('frame_age_ms', 500)),
            'unknown frame age': ({}, lambda r: r.bb.set('frame_age_ms', None)),
            'retreat running': ({}, lambda r: r.bb.set('combat_retreat', {'episode': 0, 'running': True})),
            'breakaway running': ({}, lambda r: r.bb.set('combat_breakaway', {'episode': 0, 'running': True})),
        }
        for name, (sig, fix) in cases.items():
            with self.subTest(name):
                rig = HitRig()
                rig.arc(n=2, **sig)
                if fix:
                    fix(rig)
                self.assertFalse(rig.ready())
                status, sent = rig.turn()
                self.assertIs(status, F)
                self.assertEqual(sent, [])
                self.assertEqual(rig.kinds('hit_turn'), [])
                self.assertIsNone(rig.bb.get('combat_hit_turn'))
        rig = HitRig()                                                   # 대조군: 안전한 틱에는 돈다
        rig.arc(n=2)
        rig.bb.set('combat_retreat', {'episode': 0, 'running': False})
        self.assertTrue(rig.ready())

    def test_a_refused_move_fails_and_leaves_no_record(self):
        rig = HitRig()
        rig.arc(n=2)
        rig.refuse = {'move'}
        status, sent = rig.turn()
        self.assertIs(status, F)
        self.assertEqual(rig.kinds('hit_turn'), [])
        self.assertIsNone(rig.bb.get('combat_hit_turn'))

    def test_no_clause_means_never(self):
        rig = HitRig(hcard(hit=False))
        rig.arc(n=2)
        self.assertFalse(rig.ready())
        self.assertIs(rig.turn()[0], F)
        rig.bb.set('combat_hit_turn', {'t_ns': int(rig.t_ms * MS), 'deg': -118.0, 'frame_id': rig.frame})
        self.assertFalse(rig.holding())

    def test_defaults_fill_missing_clause_values(self):
        self.assertEqual((DEFAULT_MIN_DEG, DEFAULT_GAP_MS, DEFAULT_HOLD_MS), (60.0, 2000.0, 1200.0))
        self.assertEqual((DEFAULT_TARGET_MS, DEFAULT_BEHIND_GAIN), (1000.0, 1.0))                  # 12-05 Head U4c
        rig = HitRig(hcard({}))                                           # 빈 절도 켠다(기본값)
        rig.arc(n=2)
        self.assertTrue(rig.ready())
        rig = HitRig(hcard({'min_deg': -5, 'streak': 0, 'gap_ms': 'x', 'gain': True}))   # 잘못된 값은 기본값으로
        rig.arc(deg=-50.0, n=2)
        self.assertFalse(rig.ready())
        rig.arc(deg=-118.0, n=2)
        self.assertTrue(rig.ready())


class TargetAheadTest(unittest.TestCase):
    """12-05 Head U4c: 정면에 쏠 대상(조준선 빨강·갈매기표·enemy_seen)이 최근 target_ms(기본 1000) 안에 보였으면 돌지 않는다."""

    def test_a_recent_target_blocks_the_turn_until_target_ms_has_passed(self):
        for ago_ms, want in ((0, False), (500, False), (999, False), (1000, True), (2500, True)):
            with self.subTest(ago_ms=ago_ms):
                rig = HitRig()
                rig.arc(n=2)
                rig.bb.set('combat_target_ns', int((rig.t_ms - ago_ms) * MS))
                self.assertEqual(rig.ready(), want)
                status, sent = rig.turn()
                self.assertIs(status, S if want else F)
                self.assertEqual(bool(sent), want)
                self.assertEqual(len(rig.kinds('hit_turn')), 1 if want else 0)

    def test_the_card_target_ms_is_used(self):
        rig = HitRig(hcard(dict(HIT, target_ms=300)))
        rig.arc(n=2)
        rig.bb.set('combat_target_ns', int((rig.t_ms - 299) * MS))
        self.assertFalse(rig.ready())
        rig.bb.set('combat_target_ns', int((rig.t_ms - 300) * MS))
        self.assertTrue(rig.ready())

    def test_no_or_bad_target_record_does_not_block(self):
        for bad in (None, float('nan'), 'x', True):
            with self.subTest(bad=bad):
                rig = HitRig()
                rig.arc(n=2)
                rig.bb.set('combat_target_ns', bad)
                self.assertTrue(rig.ready())
        rig = HitRig()
        rig.arc(n=2)
        self.assertTrue(rig.ready())                                 # 키가 없다

    def test_the_target_does_not_stop_the_hold(self):
        rig = HitRig()
        rig.arc(n=2, dt_ms=1000)
        self.assertIs(rig.turn()[0], S)
        rig.bb.set('combat_target_ns', int(rig.t_ms * MS))
        self.assertTrue(rig.holding())


class BehindTurnTest(unittest.TestCase):
    """12-05 Head U4c: 연속 관측이 모두 |각| > behind_deg(바로 뒤)이면 gain 대신 behind_gain으로 한 번 크게 돈다. 4초 간격."""

    CARD = dict(HIT, gain=0.5, gap_ms=4000, hold_ms=1500)

    def test_behind_turns_with_behind_gain_and_others_with_gain(self):
        for deg, behind, gain in ((-170.0, True, 1.0), (170.0, True, 1.0), (179.0, True, 1.0), (-146.0, True, 1.0),
                                  (-145.0, False, 0.5), (-140.0, False, 0.5), (118.0, False, 0.5), (-70.0, False, 0.5)):
            with self.subTest(deg=deg):
                rig = HitRig(hcard(dict(self.CARD)))
                rig.arc(deg=deg, n=2)
                status, sent = rig.turn()
                self.assertIs(status, S)
                units = look_units(rig.card, deg * gain)
                self.assertEqual(dx_sum(sent), units)
                self.assertEqual(rig.kinds('hit_turn'), [{'deg': deg, 'units': units, 'behind': behind, 'gain': gain}])

    def test_behind_needs_streak_consecutive_far_observations(self):
        rig = HitRig(hcard(dict(self.CARD)))
        rig.arc(deg=-170.0, n=2, behind_n=1)                       # 연속은 2관측이지만 바로 뒤로 센 것은 하나뿐
        status, sent = rig.turn()
        self.assertIs(status, S)
        self.assertEqual(rig.kinds('hit_turn')[0]['behind'], False)
        self.assertEqual(dx_sum(sent), look_units(rig.card, -85.0))
        rig = HitRig(hcard(dict(self.CARD, streak=3)))
        rig.arc(deg=-170.0, n=3, behind_n=2)
        self.assertIs(rig.turn()[0], S)                            # streak 3은 연속 3으로 돈다(바로 뒤 수는 모자라 gain 0.5)
        self.assertFalse(rig.kinds('hit_turn')[0]['behind'])
        rig = HitRig(hcard(dict(self.CARD, streak=3)))
        rig.arc(deg=-170.0, n=3, behind_n=3)
        rig.turn()
        self.assertTrue(rig.kinds('hit_turn')[0]['behind'])

    def test_behind_gain_comes_from_the_card_and_a_missing_key_means_not_behind(self):
        rig = HitRig(hcard(dict(self.CARD, behind_gain=0.8)))
        rig.arc(deg=-170.0, n=2)
        rig.turn()
        self.assertEqual(rig.kinds('hit_turn')[0], {'deg': -170.0, 'units': look_units(rig.card, -136.0), 'behind': True, 'gain': 0.8})
        rig = HitRig(hcard(dict(self.CARD)))
        rig.arc(deg=-170.0, n=2)
        streak = dict(rig.bb.get('hit_dir_streak'))
        del streak['behind_n']                                     # 옛 모양의 연속 기록: 바로 뒤로 보지 않는다
        rig.bb.set('hit_dir_streak', streak)
        self.assertIs(rig.turn()[0], S)
        self.assertEqual(rig.kinds('hit_turn')[0]['behind'], False)

    def test_no_second_turn_inside_gap_ms_after_a_big_turn(self):
        rig = HitRig(hcard(dict(self.CARD)))
        rig.arc(deg=-170.0, n=2, dt_ms=1000)                       # 1000 ms에 크게 돈다
        self.assertIs(rig.turn()[0], S)
        rig.bb.set('hit_ns', 1500 * MS)                            # 돌기 뒤 새 피격(각이 같아도 다시 돌 수 있는 조건)
        rig.arc(deg=-170.0, n=2, t0_ms=4800, dt_ms=3800)           # 4800 ms: 돈 지 3800 ms
        self.assertFalse(rig.ready())
        rig.arc(deg=-170.0, n=2, t0_ms=4900, dt_ms=199)            # 4999 ms: 3999 ms
        self.assertFalse(rig.ready())
        rig.arc(deg=-170.0, n=2, t0_ms=4950, dt_ms=1)              # 5000 ms: 4000 ms 정각
        self.assertTrue(rig.ready())

    def test_gap_ms_4000_in_a_normal_turn_too(self):
        rig = HitRig(hcard(dict(self.CARD)))
        rig.arc(deg=-118.0, n=2, dt_ms=1000)
        self.assertIs(rig.turn()[0], S)
        rig.arc(deg=118.0, n=2, t0_ms=3800, dt_ms=2900)            # 3900 ms: 2900 ms 뒤, 각이 180도 달라도 아직
        self.assertFalse(rig.ready())
        rig.arc(deg=118.0, n=2, t0_ms=4900, dt_ms=1100)            # 5000 ms
        self.assertTrue(rig.ready())

    def test_hold_ms_1500_stands_exactly_that_long(self):
        rig = HitRig(hcard(dict(self.CARD)))
        rig.arc(n=2, dt_ms=1000)
        self.assertIs(rig.turn()[0], S)
        rig.observe(1499, **NO_SKULL)
        self.assertTrue(rig.holding())
        rig.observe(1, **NO_SKULL)
        self.assertFalse(rig.holding())


class ReturnTurnTest(unittest.TestCase):
    """다시 돌기(마지막 돌기 뒤 두 번째부터): 새 피격이 있거나 각이 30도 넘게 달라야 한다. 시점 이동 시각도 연속의 경계다."""

    def turned(self, deg=-118.0) -> HitRig:
        rig = HitRig()
        rig.arc(deg=deg, n=2, dt_ms=1000)                                 # 1000 ms에 돈다
        self.assertIs(rig.turn()[0], S)
        return rig

    def test_same_angle_without_a_new_hit_does_not_turn_again(self):
        rig = self.turned()
        rig.arc(deg=-118.0, n=2, t0_ms=2900, dt_ms=2100)                  # 3100 ms: gap은 지났고 연속도 돌기 뒤 관측
        self.assertFalse(rig.ready())
        self.assertIs(rig.turn()[0], F)

    def test_a_new_hit_after_the_turn_allows_it(self):
        for hit_ms, want in ((900, False), (1100, False), (1101, True), (3000, True)):    # 돌기 + 안정(100 ms) 뒤여야 한다
            with self.subTest(hit_ms=hit_ms):
                rig = self.turned()
                rig.bb.set('hit_ns', int(hit_ms * MS))
                rig.arc(deg=-118.0, n=2, t0_ms=2900, dt_ms=2100)
                self.assertEqual(rig.ready(), want)
        for bad in (None, float('nan'), True, 'x'):
            with self.subTest(bad=bad):
                rig = self.turned()
                rig.bb.set('hit_ns', bad)
                rig.arc(deg=-118.0, n=2, t0_ms=2900, dt_ms=2100)
                self.assertFalse(rig.ready())

    def test_an_angle_change_of_30_degrees_allows_it_without_a_hit(self):
        for last, now, want in ((-118.0, -89.0, False), (-118.0, -88.0, True), (-118.0, 118.0, True),
                                (170.0, -170.0, False), (170.0, -130.0, True), (-118.0, -147.0, False)):
            with self.subTest(last=last, now=now):
                rig = self.turned(last)
                rig.arc(deg=now, n=2, t0_ms=2900, dt_ms=2100)
                self.assertEqual(rig.ready(), want)

    def test_another_look_move_makes_older_observations_stale(self):
        rig = HitRig()
        rig.last_look_ns = 1000 * MS                                      # 교전 조준·엄폐물 돌기 등 돌기 잎이 아닌 시점 이동
        rig.arc(n=2, t0_ms=1100, dt_ms=1500)
        self.assertFalse(rig.ready())                                     # 시점 이동 + 100 ms 정각: 아직 낡은 관측
        rig.arc(n=2, t0_ms=1101, dt_ms=0)
        self.assertTrue(rig.ready())
        for bad in (None, 'x', float('nan')):
            with self.subTest(bad=bad):
                rig.last_look_ns = bad
                self.assertTrue(rig.ready())
        rig = self.turned()                                               # 돌기와 시점 이동 중 늦은 쪽이 경계다
        rig.bb.set('hit_ns', 1500 * MS)
        rig.last_look_ns = 2900 * MS
        rig.arc(n=2, t0_ms=3000, dt_ms=2100)
        self.assertFalse(rig.ready())
        rig.arc(n=2, t0_ms=3001, dt_ms=0)
        self.assertTrue(rig.ready())


class MonitorLeafTest(unittest.TestCase):
    """실제 MissionMonitor가 bb.hit_dir_streak를 만들고 잎이 읽는다(손으로 t0를 넣지 않는다)."""

    def setUp(self):
        self.rig = HitRig()
        self.mon = MissionMonitor(self.rig.card, lambda src, kind, data: None)

    def feed(self, deg=-118.0, dt_ms=100, **sig) -> None:
        self.rig.observe(dt_ms, **{**NO_SKULL, 'hit_direction_deg': deg, **sig})
        snap = {'obs': self.rig.bb.get('obs'), 'belief': self.rig.bb.get('belief')}
        self.mon.update(snap, int(self.rig.t_ms * MS), self.rig.bb)

    def test_another_look_move_in_the_middle_of_an_unbroken_arc_delays_the_turn_by_two_observations(self):
        for _ in range(3):                                                # 100~300 ms: 호가 이어지는 중
            self.feed()
        self.rig.last_look_ns = 350 * MS                                  # 다른 잎(relocate 돌기·restore_pitch·엄폐물 돌기)이 시점을 움직였다
        self.feed()                                                       # 400 ms: 안정(450 ms) 전 관측
        self.assertEqual(self.rig.bb.get('hit_dir_streak')['n'], 4)       # 연속은 이어지지만
        self.assertFalse(self.rig.ready())
        self.feed()                                                       # 500 ms: 유효 관측 하나뿐이다
        self.assertFalse(self.rig.ready())
        self.feed()                                                       # 600 ms: 유효 관측 둘이 쌓였다
        self.assertTrue(self.rig.ready())
        status, sent = self.rig.turn()
        self.assertIs(status, S)

    def test_a_turn_then_an_unbroken_arc_with_a_new_hit_turns_again_after_gap_ms(self):
        self.feed(hp=200)
        self.feed(hp=200)                                                 # 200 ms: 연속 2관측
        self.assertTrue(self.rig.ready())
        self.assertIs(self.rig.turn()[0], S)
        for ms in range(300, 2300, 100):
            hp = 200 if ms < 1000 else 150                                # 1000 ms에 새 피격(체력 감소)
            self.feed(hp=hp)
            self.assertEqual(self.rig.ready(), ms >= 2200, ms)            # 돌기 뒤 2000 ms 정각부터
        self.assertIs(self.rig.turn()[0], S)
        self.assertEqual(len(self.rig.kinds('hit_turn')), 2)

    def test_an_unbroken_arc_without_a_new_hit_never_turns_again(self):
        self.feed()
        self.feed()
        self.assertIs(self.rig.turn()[0], S)
        for ms in range(300, 4300, 100):
            self.feed()
            self.assertFalse(self.rig.ready(), ms)


    def test_each_target_signal_blocks_the_turn_for_one_second_then_it_turns(self):
        # 12-05 Head U4c: 조준선 빨강·갈매기표·enemy_seen 각각, 실제 monitor가 쓴 bb.combat_target_ns로
        for sig in ({'reticle_state': 'red'}, {'enemy_chevron': True}, {'enemy_seen': True, 'enemy_count': 1}):
            with self.subTest(sig=sig):
                self.setUp()
                self.feed(**sig)                                          # 100 ms: 대상이 보인다
                self.feed()                                               # 200 ms: 연속 2관측
                self.assertEqual(self.rig.bb.get('combat_target_ns'), 100 * MS)
                self.assertEqual(self.rig.bb.get('hit_dir_streak')['n'], 2)
                for ms in range(300, 1100, 100):                          # 900 ms 뒤까지 막힌다
                    self.feed()
                    self.assertFalse(self.rig.ready(), ms)
                self.assertIs(self.rig.turn()[0], F)
                self.feed()                                               # 1100 ms: 정확히 1000 ms 뒤
                self.assertTrue(self.rig.ready())
                self.assertIs(self.rig.turn()[0], S)

    def test_a_target_seen_again_postpones_the_turn(self):
        self.feed()
        self.feed()
        self.feed(enemy_seen=True, enemy_count=1)                         # 300 ms
        for _ in range(9):
            self.feed()
            self.assertFalse(self.rig.ready())
        self.feed()                                                       # 1300 ms
        self.assertTrue(self.rig.ready())

    def test_no_target_signal_outside_combat_does_not_block(self):
        self.feed(combat=False, enemy_seen=True, enemy_count=1, reticle_state='red', enemy_chevron=True)
        self.assertIsNone(self.rig.bb.get('combat_target_ns'))
        self.feed()
        self.feed()
        self.assertTrue(self.rig.ready())

    def test_behind_arc_turns_big_once_through_the_real_monitor(self):
        self.setUp()
        for _ in range(2):
            self.feed(deg=-170.0)
        self.assertEqual(self.rig.bb.get('hit_dir_streak')['behind_n'], 2)
        self.assertTrue(self.rig.ready())
        self.rig.turn()
        self.assertEqual(self.rig.kinds('hit_turn')[0]['behind'], True)


class HoldingTest(unittest.TestCase):
    def turned(self, **kw) -> HitRig:
        rig = HitRig(**kw)
        rig.arc(n=2, dt_ms=1000)
        self.assertIs(rig.turn()[0], S)
        return rig

    def test_holds_for_hold_ms_after_the_turn_only(self):
        rig = HitRig()
        self.assertFalse(rig.holding())                                   # 돈 적 없다
        rig = self.turned()
        self.assertTrue(rig.holding())
        rig.observe(1199, **NO_SKULL)
        self.assertTrue(rig.holding())
        rig.observe(1, **NO_SKULL)
        self.assertFalse(rig.holding())                                   # 1200 ms 정각에 풀린다

    def test_hold_does_not_need_a_fresh_frame_but_needs_combat_gameplay_and_hp(self):
        cases = {
            'combat off': {'combat': False}, 'combat not True itself': {'combat': 1}, 'dying state': {'state': 'dying'},
            'hp 0': {'hp': 0},
        }
        for name, sig in cases.items():
            with self.subTest(name):
                rig = self.turned()
                rig.observe(100, **{**NO_SKULL, **sig})
                self.assertFalse(rig.holding())
        for name, fix in (('bb.hp_dead', lambda r: r.bb.set('hp_dead', True)), ('belief dead', lambda r: r.set_class('dead')),
                          ('belief menu', lambda r: r.set_class('menu')), ('forbidden', lambda r: r.bb.set('forbidden', True))):
            with self.subTest(name):
                rig = self.turned()
                rig.observe(100, **NO_SKULL)
                fix(rig)
                self.assertFalse(rig.holding())
        rig = self.turned()
        rig.observe(100, **NO_SKULL)
        rig.bb.set('frame_age_ms', 500)
        self.assertTrue(rig.holding())


class ScanTest(unittest.TestCase):
    """12-05 Head R9(54차 20261205-215246): route 벽 훑기 중(bb.route_scan_active True)에는 돌기 간격이 scan_gap_ms(6000)이고 돈 뒤 서지 않는다.
    bb.route_scan_until_ns가 정수이면 now_ns <= until일 때만 훑기 중이다."""

    CARD = dict(HIT, gap_ms=4000, hold_ms=1500)

    def turned(self, scan=True, **kw) -> HitRig:
        rig = HitRig(hcard(dict(self.CARD, **kw)))
        rig.arc(deg=-118.0, n=2, dt_ms=1000)                       # 1000 ms에 돈다
        self.assertIs(rig.turn()[0], S)
        rig.bb.set('hit_ns', 1500 * MS)                            # 돌기 뒤 새 피격(각이 같아도 다시 돌 수 있는 조건)
        if scan:
            rig.bb.set('route_scan_active', True)
        return rig

    def test_default_scan_gap_is_6000(self):
        self.assertEqual(DEFAULT_SCAN_GAP_MS, 6000.0)

    def test_scan_gap_6000_instead_of_4000(self):
        rig = self.turned()
        rig.arc(deg=-118.0, n=2, t0_ms=5000, dt_ms=4000)           # 5000 ms: 돈 지 4000 ms - 훑기 중에는 아직
        self.assertFalse(rig.ready())
        self.assertIs(rig.turn()[0], F)
        rig.arc(deg=-118.0, n=2, t0_ms=6999, dt_ms=1999)           # 6999 ms: 5999 ms
        self.assertFalse(rig.ready())
        rig.arc(deg=-118.0, n=2, t0_ms=7000, dt_ms=1)              # 7000 ms: 6000 ms 정각
        self.assertTrue(rig.ready())
        self.assertIs(rig.turn()[0], S)
        self.assertEqual(len(rig.kinds('hit_turn')), 2)

    def test_not_scanning_keeps_gap_ms_4000(self):
        for value in (False, None, 1, 'yes'):                      # True 그 자체만 훑기다
            with self.subTest(value=value):
                rig = self.turned(scan=False)
                rig.bb.set('route_scan_active', value)
                rig.arc(deg=-118.0, n=2, t0_ms=5000, dt_ms=4000)   # 5000 ms: 4000 ms 정각
                self.assertTrue(rig.ready())
        rig = self.turned(scan=False)                              # 키가 없다
        rig.arc(deg=-118.0, n=2, t0_ms=5000, dt_ms=4000)
        self.assertTrue(rig.ready())

    def test_scan_gap_ms_comes_from_the_card(self):
        rig = self.turned(scan_gap_ms=5000)
        rig.arc(deg=-118.0, n=2, t0_ms=5999, dt_ms=4999)
        self.assertFalse(rig.ready())
        rig.arc(deg=-118.0, n=2, t0_ms=6000, dt_ms=1)
        self.assertTrue(rig.ready())

    def test_no_hold_while_scanning_and_hold_when_not(self):
        rig = self.turned(scan=False)
        self.assertTrue(rig.holding())                             # 대조군: 훑기가 아니면 선다
        rig.bb.set('route_scan_active', True)
        self.assertFalse(rig.holding())
        rig.bb.set('route_scan_active', False)
        self.assertTrue(rig.holding())
        rig.observe(1500, **NO_SKULL)
        rig.bb.set('route_scan_active', True)
        self.assertFalse(rig.holding())

    def test_scan_hold_is_true_only_while_scanning_inside_hold_ms(self):
        rig = self.turned(scan=False)
        self.assertFalse(scan_hold(rig.make_ctx()))                # 훑기가 아니다
        rig.bb.set('route_scan_active', True)
        self.assertTrue(scan_hold(rig.make_ctx()))
        rig.observe(1499, **NO_SKULL)
        self.assertTrue(scan_hold(rig.make_ctx()))
        rig.observe(1, **NO_SKULL)
        self.assertFalse(scan_hold(rig.make_ctx()))                # hold_ms 1500 정각에 끝
        self.assertFalse(scan_hold(HitRig(hcard(hit=False)).make_ctx()))   # 절이 없다
        self.assertFalse(scan_hold(HitRig().make_ctx()))           # 돈 적 없다

    def test_scan_until_ns_in_the_past_means_not_scanning(self):
        # 훑기 기한(bb.route_scan_until_ns, 정수)이 지났으면 active여도 훑기가 아니다: 간격 4초, 서기 있음, relocate 문 없음
        rig = self.turned()
        rig.arc(deg=-118.0, n=2, t0_ms=5000, dt_ms=4000)           # 5000 ms
        rig.bb.set('route_scan_until_ns', int(5000 * MS) - 1)      # 1 ns 지남
        self.assertTrue(rig.ready())                               # gap_ms 4000
        rig.bb.set('route_scan_until_ns', int(5000 * MS))          # 정각은 아직 훑기 중
        self.assertFalse(rig.ready())
        rig.bb.set('route_scan_until_ns', int(9000 * MS))
        self.assertFalse(rig.ready())
        rig = self.turned()
        rig.bb.set('route_scan_until_ns', int(rig.t_ms * MS) - 1)
        self.assertTrue(rig.holding())
        self.assertFalse(scan_hold(rig.make_ctx()))
        rig.bb.set('route_scan_until_ns', int(rig.t_ms * MS))
        self.assertFalse(rig.holding())
        self.assertTrue(scan_hold(rig.make_ctx()))
        for until in (None, 'x', True, 1.5e18):                    # 정수가 아니면 active만 본다
            with self.subTest(until=until):
                rig.bb.set('route_scan_until_ns', until)
                self.assertFalse(rig.holding())
                self.assertTrue(scan_hold(rig.make_ctx()))


class RegistrationTest(unittest.TestCase):
    def test_registered_through_the_combat_leaves(self):
        registry = Registry()
        register_combat_leaves(registry)
        self.assertIsNotNone(registry.get_condition('hit_turn_ready'))
        self.assertIsNotNone(registry.get_condition('hit_turn_holding'))
        spec = registry.get_action('turn_to_hit')
        self.assertTrue(spec.instant)
        self.assertIs(spec.impl, turn_to_hit)


class TreeOrderTest(unittest.TestCase):
    """task_mission 가지를 실제로 돌린다: 서 있는 동안 자리 옮기기·물러나기·제자리 서기 대신 noop이 이기고 교전·빨강 발사가 앞선다."""

    def make(self, retreats_used=False, card=None) -> HitRig:
        rig = HitRig(card)
        registry = default_registry()
        register_runtime_leaves(registry)
        register_combat_leaves(registry)
        library = mission_library(rig.card)
        rig.node = load_tree(library['task_mission'], registry, library)
        if retreats_used:                                                  # 물러나기를 다 썼다: 남는 것은 자리 옮기기와 제자리 서기
            rig.bb.set('combat_retreat', {'episode': 0, 'retreats': 3, 'drawn': True, 'running': False, 'heals': 0,
                                          'heal_slot': 0, 'heal_last_ns': None, 'heal_last_hp': None, 'heal_armed': False})
        return rig

    @staticmethod
    def go(rig, dt_ms, deg=None, **sig):
        """관측 하나(해골 없음)를 올리고 task_mission을 한 번 돌린다. deg가 있으면 연속 2관측의 호."""
        if deg is None:
            rig.observe(dt_ms, **{**NO_SKULL, **sig})
        else:
            rig.arc(deg=deg, n=2, t0_ms=rig.t_ms + dt_ms - 100, dt_ms=dt_ms, **sig)
        rig.sent.clear()
        status = rig.node.tick(rig.make_ctx())
        return status, list(rig.sent)

    def turn_at_3500(self, rig):
        status, sent = self.go(rig, 3500, deg=-118.0)
        self.assertIs(status, S)
        self.assertEqual(dx_sum(sent), look_units(rig.card, -118.0))
        self.assertEqual(len(rig.kinds('hit_turn')), 1)

    def test_hold_stands_instead_of_relocating_then_relocation_resumes(self):
        rig = self.make(retreats_used=True)
        self.go(rig, 0)                                                    # 이 전투 첫 틱: 물러나기를 다 썼고 무기도 꺼냈다
        self.turn_at_3500(rig)
        for k in range(11):                                                # +100 ... +1100 ms
            status, sent = self.go(rig, 100, deg=-118.0)
            self.assertEqual(sent, [], k)
            self.assertIs(status, S, k)                                    # noop이 가지를 쥔다
        self.assertEqual(rig.kinds('relocate_start'), [])
        self.assertEqual(len(rig.kinds('hit_turn')), 1)
        status, sent = self.go(rig, 100)                                   # +1200 ms: 서기가 풀리고 3초 넘게 진척이 없어 자리를 옮긴다
        self.assertEqual(len(rig.kinds('relocate_start')), 1)
        self.assertTrue(sent)

    def test_hold_stands_instead_of_retreating(self):
        rig = self.make()
        self.go(rig, 0)                                                    # 무기 꺼내기
        self.turn_at_3500(rig)
        for k in range(11):
            status, sent = self.go(rig, 100, deg=-118.0)
            self.assertEqual(sent, [], k)
        self.assertEqual(rig.kinds('retreat_start'), [])
        self.go(rig, 100)
        self.assertEqual(len(rig.kinds('retreat_start')), 1)               # 대조군: 서기가 풀리면 해골이 없는 전투라 물러난다

    def test_an_engageable_skull_still_wins_during_the_hold(self):
        rig = self.make(retreats_used=True)
        self.go(rig, 0)
        self.turn_at_3500(rig)
        rig.observe(100, enemy_seen=True, enemy_count=1, enemy_yaw=0.0, enemy_pitch=0.0)
        rig.sent.clear()
        rig.node.tick(rig.make_ctx())
        self.assertEqual(len(rig.kinds('engage_start')), 1)                # 교전 가지는 hit_turn 가지보다 앞이다

    def test_red_reticle_still_fires_during_the_hold(self):
        rig = self.make(retreats_used=True)
        self.go(rig, 0)
        self.turn_at_3500(rig)
        rig.observe(100, reticle_state='red', **NO_SKULL)
        rig.bb.set('reticle_red_streak', {'n': 2, 'frame_id': rig.frame, 't_ns': int(rig.t_ms * MS)})
        rig.sent.clear()
        status = rig.node.tick(rig.make_ctx())
        self.assertIs(status, S)
        self.assertEqual([(i.kind, i.key, i.tag) for i in rig.sent], [('tap', 'mouse_left', 'fire')])
        self.assertEqual(len(rig.kinds('fire_reticle_red')), 1)

    def test_no_turn_and_no_stand_when_combat_is_off(self):
        rig = self.make(retreats_used=True)
        self.go(rig, 0)
        self.turn_at_3500(rig)
        status, sent = self.go(rig, 100, combat=False)                     # 전투가 꺼지면 서지 않는다(가지가 FAILURE라 route로 돌아간다)
        self.assertIs(status, F)
        self.assertEqual(sent, [])

    def test_a_running_retreat_is_not_cut(self):
        rig = self.make()
        self.go(rig, 0)                                                    # 무기 꺼내기
        status, sent = self.go(rig, 3500)                                  # 해골 없는 전투: 물러나기가 시작한다
        self.assertEqual(len(rig.kinds('retreat_start')), 1)
        self.assertTrue(rig.bb.get('combat_retreat')['running'])
        for _ in range(5):                                                 # 호가 등 뒤에 떠 있어도 돌던 물러나기를 끊지 않는다
            self.go(rig, 100, deg=-118.0)
            self.assertTrue(rig.bb.get('combat_retreat')['running'])
        self.assertEqual(rig.kinds('hit_turn'), [])
        self.assertEqual(len(rig.kinds('retreat_start')), 1)

    def test_a_running_breakaway_is_not_cut(self):
        card = hcard()
        card._mission['retreat']['breakaway'] = {'run_ms': 3000}
        rig = self.make(retreats_used=True, card=card)
        rig.bb.set('breakaway', {'active': False, 'deaths': 2, 'objective': None, 'objective_deaths': 2})
        rig.bb.set('objective_dist', {'stable_m': 10, 'stable_t_ns': 0})
        route = {'route_visible': True, 'route_bearing': 0.0}
        self.go(rig, 0, **route)                                           # 경로 쪽 돌파(R15)가 시작한다
        self.assertEqual(len(rig.kinds('breakaway_start')), 1)
        for _ in range(5):                                                 # 호가 등 뒤에 떠 있어도 끊지 않는다
            self.go(rig, 100, deg=-118.0, **route)
        self.assertEqual(rig.kinds('hit_turn'), [])
        self.assertEqual([d for d in rig.kinds('breakaway_end') if d.get('reason') == 'halted'], [])
        self.assertTrue(rig.bb.get('combat_breakaway')['running'])

    def test_a_lone_chevron_engagement_still_wins_during_the_hold(self):
        card = hcard()
        card.enemy_marker = lambda: {'hfov_deg': 80, 'lone_chevron': {'w_px': [5, 10]}}
        rig = self.make(retreats_used=True, card=card)
        self.go(rig, 0)
        self.turn_at_3500(rig)
        rig.observe(100, **CHEV)                                           # 해골 없이 같은 자리의 갈매기표와 최근 피격
        rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
        rig.bb.set('hit_ns', int((rig.t_ms - 500) * MS))
        rig.node.tick(rig.make_ctx())
        self.assertEqual(len(rig.kinds('engage_start')), 1)                # 갈매기표 교전 가지는 hit_turn 가지보다 앞이다

    def test_no_clause_has_no_hit_branches(self):
        rig = self.make(card=hcard(hit=False))
        children = [c.get('name') for c in mission_library(rig.card)['task_mission']['children']]
        self.assertNotIn('mission_hit_turn', children)
        self.assertNotIn('mission_hit_hold', children)


if __name__ == '__main__':
    unittest.main()
