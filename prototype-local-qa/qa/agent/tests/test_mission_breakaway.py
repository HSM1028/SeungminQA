"""mission_breakaway 시험: 같은 목표의 전투 뒤 사망을 세는 감시자(DeathStreak)와 전투 중 경로 쪽 돌파 잎
(breakaway_ready, CombatBreakaway), 루트 stuck 가지(stuck_outside_breakaway). 카드·블랙보드·입력은 가짜다.
12-05 Head(G): 32차 20261205-103036은 목표 'Enter the mall.' 하나에서 25번 죽었다(combat_end가 사망보다 1.3~1.7초 앞섰고,
사망 뒤 다음 전투까지 45~90초). R15: 54·62차 진전은 전투에서 풀린 뒤 경로를 따라갈 때 났다.
R17: 65차 20261206-005108은 15 -> 10 m까지 간 직후 전투가 시작되자 물러나기가 돌아 나와 죽었다(close). 실게임 012037은
breakaway_start 12.5초 뒤 bb.stuck이 서자 루트 unstuck이 돌파를 halt했다.
R19: 71차 20261206-020737은 돌파 2번을 다 써 83.8초에 목표 10 m 틈 안(경로 +27도)에서 못 켜졌고 85.1초 피격 돌기(-178도)로 죽었다
(close 전용 상한·간격). 70~79초에는 목표 10 m 앞에서 0.8초 옆걸음이 서로 상쇄됐다(근거리 옆걸음은 점점 길게).
시험: python -m unittest agent.tests.test_mission_breakaway"""
import unittest

from agent.bt import default_registry, load_tree, validate_tree
from agent.contracts import Belief, Blackboard, EVENT_DATA, EVENT_KINDS
from agent.runtime import trees
from agent.runtime.landmark_leaves import register_landmark_leaves
from agent.runtime.leaves import look_units, register_runtime_leaves
from agent.runtime.mission_breakaway import (CombatBreakaway, DeathStreak, breakaway_enabled, breakaway_ms,
                                             breakaway_ready, stuck_outside_breakaway)
from agent.runtime.mission_combat import enemy_engageable, register_combat_leaves
from agent.runtime.mission_retreat import LEASE_MS, combat_on, retreat_ready
from agent.runtime.mission_trees import mission_library
from agent.runtime.route_leaves import register_route_leaves
from agent.runtime.skills import register_skill_leaves
from agent.runtime.trees import act, cond, guard, subtree, timeout
from agent.tests.test_combat_card import combat_card
from agent.tests.test_mission_hitturn import HIT
from agent.tests.test_mission_relocate import RELOCATE
from agent.tests.test_mission_retreat import RCard, RetreatRig
from agent.tests.test_mission_combat import GAMES, MS, F, R, S, fire_intents
from agent.world.gamecard import GameCard, validate_card

MALL = 'Enter the mall.'
BA = {'deaths': 2, 'run_ms': 10000, 'reset_ms': 120000, 'death_ms': 15000}
RUN = {('hold', 'w'), ('hold', 'shift')}
RELEASE = {('release', 'w'), ('release', 'shift')}
JUMP = [('hold', 'w'), ('hold', 'shift'), ('tap', 'space')]          # 달리기 키를 누른 채 점프


class TCard:
    def __init__(self, mission) -> None:
        self._mission = mission

    def mission(self):
        return self._mission


class StreakRig:
    def __init__(self, **over) -> None:
        self.events = []
        self.bb = Blackboard()
        self.d = DeathStreak(TCard({'retreat': {'breakaway': {**BA, **over}}}),
                             lambda src, kind, data: self.events.append((src, kind, data)))
        self.t = 0                                      # ms
        self.since = None
        self.objective = MALL
        self.oid = 'quest:1'

    def tick(self, cls='gameplay') -> None:
        self.t += 100
        now = self.t * MS
        self.bb.set('belief', Belief(cls, cls, 0, 1, 1.0))
        self.bb.set('combat_since_ns', self.since)
        self.bb.set('objective', {'id': self.oid, 'type': 'quest', 'text': self.objective, 't_ns': 0}
                    if self.objective is not None else None)
        self.d.update(self.bb.snapshot(), now, self.bb)

    def wait(self, ms, cls='gameplay') -> None:
        for _ in range(ms // 100):
            self.tick(cls)

    def lose(self, fight_ms=9000, gap_ms=1500, dead_ms=2000) -> None:
        """32차 꼴: 전투 fight_ms → 꺼지고 gap_ms 뒤 사망(dead_ms) → gameplay."""
        self.since = (self.t + 100) * MS
        self.wait(fight_ms)
        self.since = None
        self.wait(gap_ms)
        self.wait(dead_ms, cls='dead')
        self.tick()

    def active(self) -> bool:
        return self.bb.get('breakaway')['active']

    def kinds(self, kind):
        return [d for s, k, d in self.events if k == kind]


class DeathStreakTest(unittest.TestCase):
    def test_events_registered_and_enabled_only_with_the_section(self):
        for k in ('combat_death', 'breakaway_on', 'breakaway_off', 'breakaway_start', 'breakaway_end'):
            self.assertIn(k, EVENT_KINDS)
            self.assertIn(k, EVENT_DATA)
        self.assertTrue(breakaway_enabled(TCard({'retreat': {'breakaway': {}}})))
        self.assertFalse(breakaway_enabled(TCard({'retreat': {}})))
        self.assertFalse(breakaway_enabled(TCard(None)))

    def test_timeout_wraps_run_ms_and_wrong_types_take_the_default(self):
        self.assertEqual(breakaway_ms({'breakaway': BA}), 11000)
        for section in ({}, {'run_ms': 'x'}, {'run_ms': True}, {'run_ms': -1}):
            with self.subTest(section=section):
                self.assertEqual(breakaway_ms({'breakaway': section}), 16000)

    def test_two_lost_combats_on_the_same_objective_turn_it_on(self):
        rig = StreakRig()
        rig.wait(30_000)
        rig.lose()
        self.assertFalse(rig.active())
        self.assertEqual(rig.kinds('combat_death'), [{'n': 1, 'objective': MALL}])
        rig.wait(45_000)
        rig.lose()
        self.assertTrue(rig.active())
        self.assertEqual(rig.kinds('breakaway_on'), [{'deaths': 2, 'objective': MALL}])
        rig.wait(45_000)
        rig.lose()                                       # 켜진 채 세 번째: 다시 켜지 않는다
        self.assertEqual(len(rig.kinds('breakaway_on')), 1)
        self.assertEqual(rig.bb.get('breakaway')['deaths'], 3)

    def test_death_long_after_combat_or_without_combat_is_not_counted(self):
        rig = StreakRig()
        rig.wait(5000, cls='dead')                       # 전투 없이 죽음(불 등)
        rig.tick()
        rig.since = 100 * MS
        rig.wait(5000)
        rig.since = None
        rig.wait(16_000)                                 # death_ms(15초) 넘게 살았다
        rig.wait(2000, cls='dead')
        self.assertEqual(rig.kinds('combat_death'), [])

    def test_a_won_combat_breaks_the_streak(self):
        rig = StreakRig()
        rig.lose()
        rig.wait(30_000)
        rig.since = (rig.t + 100) * MS
        rig.wait(8000)
        rig.since = None
        rig.wait(16_000)                                 # 끝나고 death_ms 동안 살았다: 이긴 전투
        self.assertEqual(rig.bb.get('breakaway')['deaths'], 0)
        rig.wait(20_000)
        rig.lose()
        self.assertFalse(rig.active())
        self.assertEqual(rig.kinds('combat_death')[-1]['n'], 1)

    def test_objective_change_turns_it_off(self):
        rig = StreakRig()
        rig.lose()
        rig.wait(40_000)
        rig.lose()
        self.assertTrue(rig.active())
        rig.objective = None                             # 못 읽는 동안은 바뀐 것이 아니다
        rig.wait(3000)
        self.assertTrue(rig.active())
        rig.objective, rig.oid = 'Find a way into the mall.', 'quest:2'
        rig.tick()
        self.assertFalse(rig.active())
        self.assertEqual(rig.kinds('breakaway_off'), [{'reason': 'objective', 'deaths': 2}])
        self.assertEqual(rig.bb.get('breakaway'), {'active': False, 'deaths': 0, 'objective': 'Find a way into the mall.',
                                                   'objective_deaths': 0})

    def test_objective_deaths_survive_won_combats_and_quiet_until_the_objective_changes(self):
        rig = StreakRig()

        def counts():
            flag = rig.bb.get('breakaway')
            return flag['deaths'], flag['objective_deaths']

        rig.lose()
        rig.wait(40_000)
        rig.lose()
        self.assertEqual(counts(), (2, 2))
        rig.wait(130_000)                                # quiet
        self.assertEqual(counts(), (0, 2))
        rig.since = (rig.t + 100) * MS
        rig.wait(8000)
        rig.since = None
        rig.wait(16_000)                                 # 이긴 전투
        self.assertEqual(counts(), (0, 2))
        rig.objective = None
        rig.wait(1000)
        self.assertEqual(counts(), (0, 2))
        rig.objective, rig.oid = 'Find a way into the mall.', 'quest:2'
        rig.tick()
        self.assertEqual(counts(), (0, 0))

    def test_two_deaths_on_different_objectives_do_not_turn_it_on(self):
        rig = StreakRig()
        rig.lose()
        rig.objective, rig.oid = 'Find a way into the mall.', 'quest:2'
        rig.wait(30_000)
        rig.lose()
        self.assertFalse(rig.active())
        self.assertEqual([d['n'] for d in rig.kinds('combat_death')], [1, 1])

    def test_completed_reading_of_the_same_objective_is_not_a_change(self):
        # 12-05 reviewer: MissionMonitor가 잘린 읽기('Enter the mall')를 온전한 글로 고쳐도 id는 같다
        rig = StreakRig()
        rig.objective = 'Enter the mall'
        rig.lose()
        rig.wait(40_000)
        rig.lose()
        rig.objective = MALL
        rig.tick()
        self.assertTrue(rig.active())
        self.assertEqual(rig.kinds('breakaway_off'), [])

    def test_death_while_the_combat_signal_is_still_on_counts(self):
        rig = StreakRig()
        rig.since = 100 * MS
        rig.wait(5000)
        rig.wait(2000, cls='dead')
        self.assertEqual(rig.kinds('combat_death'), [{'n': 1, 'objective': MALL}])

    def test_without_the_section_or_its_deaths_key_deaths_are_reported_but_never_switch_on(self):
        # 12-05 Head: 절이 없어도 combat_death는 나와야 한다(main-detect가 쓴다). R15: deaths 키 없는 절도 켜지 않는다
        from agent.runtime.mission_breakaway import death_streak_enabled
        self.assertTrue(death_streak_enabled(TCard({'retreat': {}})))
        self.assertFalse(death_streak_enabled(TCard({'combat': {}})))
        self.assertFalse(death_streak_enabled(TCard(None)))
        for retreat in ({}, {'breakaway': {'near_m': 80, 'run_ms': 15000}}):
            with self.subTest(retreat=retreat):
                rig = StreakRig()
                rig.d = DeathStreak(TCard({'retreat': retreat}),
                                    lambda src, kind, data: rig.events.append((src, kind, data)))
                for _ in range(3):
                    rig.lose()
                    rig.wait(40_000)
                self.assertEqual([d['n'] for d in rig.kinds('combat_death')], [1, 2, 3])
                self.assertEqual(rig.kinds('breakaway_on'), [])
                self.assertFalse(rig.active())
                self.assertEqual(rig.bb.get('breakaway')['deaths'], 3)
                self.assertEqual(rig.bb.get('breakaway')['objective_deaths'], 3)

    def test_quiet_reset_ms_without_combat_turns_it_off(self):
        rig = StreakRig()
        rig.lose()
        rig.wait(40_000)
        rig.lose()
        self.assertTrue(rig.active())
        rig.wait(100_000)                                # 마지막 전투 신호 뒤 약 103.5초
        self.assertTrue(rig.active())
        rig.wait(17_000)
        self.assertFalse(rig.active())
        self.assertEqual(rig.kinds('breakaway_off'), [{'reason': 'quiet', 'deaths': 2}])
        self.assertEqual(rig.d.stats(), {'deaths': 2, 'ons': 1, 'offs': {'quiet': 1}, 'active': False})


class BaRig(RetreatRig):
    """전투 시작 0 ms. see가 해골 없이 앞쪽 경로가 보이는 관측과 목표 거리를 올린다."""

    def __init__(self, deaths=1, jump=True, **over) -> None:
        card = RCard()
        card._mission['retreat']['breakaway'] = dict(over)
        card._controls['left'] = {'key': 'a'}
        card._controls['right'] = {'key': 'd'}
        if jump:
            card._controls['jump'] = {'key': 'space'}
        super().__init__(card)
        self.leaf = CombatBreakaway()
        self.bb.set('breakaway', {'active': False, 'deaths': 0, 'objective': MALL, 'objective_deaths': deaths})
        self.bb.set('objective', {'id': 'quest:1', 'type': 'quest', 'text': MALL, 't_ns': 0})

    def now(self) -> int:
        return int(self.t_ms * MS)

    def see(self, dt_ms=100, dist=40, **sig) -> None:
        sig.setdefault('enemy_seen', False)
        sig.setdefault('route_visible', True)
        sig.setdefault('route_bearing', 0.0)
        self.observe(dt_ms, **sig)
        if dist is not None:
            self.bb.set('objective_dist', {'stable_m': dist, 'stable_t_ns': self.now()})

    def can(self) -> bool:
        return breakaway_ready(self.make_ctx())

    def run_tick(self):
        """잎을 한 번 돌려 (상태, 이번에 보낸 의도의 (kind, key) 목록)."""
        self.sent.clear()
        status = self.leaf.tick(self.make_ctx())
        return status, [(i.kind, i.key) for i in self.sent]

    def go(self, dt_ms=100, **sig):
        self.see(dt_ms, **sig)
        return self.run_tick()

    def started(self, **sig):
        """관측 하나를 올리고 시작해 첫 틱을 돌린다."""
        self.see(**sig)
        assert self.can()
        self.begin()
        return self.run_tick()

    def stalled(self, dt_ms=100, ms=1200, flag=True, left=None, right=None, **sig):
        """막힘 신호가 있는 깊이 view와 함께 한 틱."""
        self.see(dt_ms, **sig)
        self.bb.set('view', {'t_ns': self.now()})
        self.bb.set('motion_stalled', flag)
        self.bb.set('stalled_ms', ms)
        self.bb.set('side_open_left', left)
        self.bb.set('side_open_right', right)
        return self.run_tick()

    def assert_no_fire(self, case) -> None:
        case.assertEqual([i for i in self.all_sent if (i.kind == 'tap' and i.key != 'space') or i.key == 'mouse_left'], [])


class ReadyTest(unittest.TestCase):
    def test_hp_needs_two_distinct_hits_within_the_window(self):
        rig = BaRig(deaths=0)
        rig.see(1000)
        rig.bb.set('hit_ns', rig.now())
        self.assertFalse(rig.can())
        self.assertFalse(rig.can())                      # 같은 틱에 다시 불러도 같다
        rig.see(1000)
        self.assertFalse(rig.can())                      # 같은 hit_ns는 한 번이다
        rig.see(3000)
        rig.bb.set('hit_ns', rig.now())
        self.assertTrue(rig.can())
        first = rig.bb.get('combat_breakaway')
        self.assertTrue(rig.can())
        self.assertEqual(rig.bb.get('combat_breakaway'), first)
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start'), [{'n': 1, 'why': 'hp', 'bearing': 0.0, 'dist_m': 40}])

    def test_hits_too_far_apart_or_before_this_combat_do_not_count(self):
        rig = BaRig(deaths=0)
        rig.see(1000)
        rig.bb.set('hit_ns', rig.now())
        rig.can()
        rig.see(9000)
        rig.bb.set('hit_ns', rig.now())
        self.assertFalse(rig.can())
        rig = BaRig(deaths=0)
        rig.see(1000)
        rig.bb.set('hit_ns', rig.now())
        rig.bb.set('combat_since_ns', 1500 * MS)
        rig.see(1000)
        self.assertFalse(rig.can())
        rig.bb.set('hit_ns', rig.now())
        self.assertFalse(rig.can())

    def test_hits_are_tracked_while_the_objective_is_far(self):
        rig = BaRig(deaths=0)
        for _ in range(2):
            rig.see(1000, dist=200)
            rig.bb.set('hit_ns', rig.now())
            self.assertFalse(rig.can())
        rig.see()
        self.assertTrue(rig.can())

    def test_death_needs_min_deaths(self):
        for deaths, over, want in ((0, {}, False), (1, {}, True), (True, {}, False), (None, {}, False),
                                   (1, {'min_deaths': 2}, False), (2, {'min_deaths': 2}, True),
                                   (1, {'min_deaths': 'x'}, True)):
            with self.subTest(deaths=deaths, over=over):
                rig = BaRig(deaths=deaths, **over)
                rig.see()
                self.assertIs(rig.can(), want)
        rig = BaRig()
        rig.bb.set('breakaway', {'deaths': 3, 'objective_deaths': 0})    # 연속 수는 보지 않는다
        rig.see()
        self.assertFalse(rig.can())
        rig.bb.set('breakaway', {'deaths': 0, 'objective_deaths': 1})    # 이긴 전투 뒤에도 남은 누적 수
        self.assertTrue(rig.can())
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start')[0]['why'], 'death')

    def chevron(self, rig, ticks, **sig) -> list:
        out = []
        for _ in range(ticks):
            rig.see(1000, enemy_chevron=True, **sig)
            out.append(rig.can())
        return out

    def test_chevron_without_the_skull_for_chevron_ms(self):
        rig = BaRig(deaths=0)
        self.assertEqual(self.chevron(rig, 21), [False] * 20 + [True])
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start')[0]['why'], 'chevron')

    def test_chevron_count_restarts_on_the_skull_good_aim_or_a_hit(self):
        for name, key in (('skull', None), ('aim', 'aim_good_ns'), ('hit', 'hit_ns')):
            with self.subTest(name):
                rig = BaRig(deaths=0)
                self.chevron(rig, 10)
                if key is None:
                    rig.see(1000, enemy_chevron=True, enemy_seen=True)
                    self.assertFalse(rig.can())
                    self.assertEqual(self.chevron(rig, 21), [False] * 20 + [True])
                else:
                    rig.see(1000, enemy_chevron=True)
                    rig.bb.set(key, rig.now())
                    self.assertFalse(rig.can())               # 이 틱부터 다시 센다
                    self.assertEqual(self.chevron(rig, 20), [False] * 19 + [True])

    def test_chevron_gap_longer_than_chevron_gap_ms_restarts(self):
        for gap_ticks, want in ((4, True), (6, False)):
            with self.subTest(gap_ticks=gap_ticks):
                rig = BaRig(deaths=0)
                self.chevron(rig, 15)
                for _ in range(gap_ticks):
                    rig.see(1000, enemy_chevron=False)
                    rig.can()
                got = self.chevron(rig, 7)
                self.assertIs(any(got), want)

    def test_distance_must_be_near_and_fresh(self):
        for dist, want in ((80, True), (81, False), (None, False), (True, False), (40.0, False)):
            with self.subTest(dist=dist):
                rig = BaRig()
                rig.see(dist=None)
                rig.bb.set('objective_dist', {'stable_m': dist, 'stable_t_ns': rig.now()})
                self.assertIs(rig.can(), want)
        for age, want in ((30_000, True), (30_100, False)):
            with self.subTest(age=age):
                rig = BaRig()
                rig.see()
                rig.see(age, dist=None)
                self.assertIs(rig.can(), want)
        rig = BaRig()
        rig.see(dist=None)
        self.assertFalse(rig.can())

    def test_needs_a_visible_route(self):
        for sig in ({'route_visible': False}, {'route_bearing': None}, {'route_bearing': True},
                    {'route_bearing': float('nan')}):
            with self.subTest(sig=sig):
                rig = BaRig()
                rig.see(**sig)
                self.assertFalse(rig.can())

    def test_needs_the_section_combat_gameplay_a_fresh_frame_and_life(self):
        rig = RetreatRig()
        rig.bb.set('breakaway', {'active': True, 'deaths': 3})
        rig.bb.set('objective_dist', {'stable_m': 10, 'stable_t_ns': 100 * MS})
        rig.observe(route_visible=True, route_bearing=0.0)
        self.assertFalse(breakaway_ready(rig.make_ctx()))
        cases = {'combat_off': lambda r: r.see(combat=False), 'menu': lambda r: r.set_class('menu'),
                 'stale': lambda r: r.bb.set('frame_age_ms', 500), 'hp0': lambda r: r.see(hp=0),
                 'hp_dead': lambda r: r.bb.set('hp_dead', True),
                 'hold_over': lambda r: r.bb.set('combat_seen_ns', r.now() - 45_000 * MS)}
        for name, setup in cases.items():
            with self.subTest(name):
                rig = BaRig()
                rig.see()
                setup(rig)
                self.assertFalse(rig.can())

    def test_running_stays_ready_while_the_combat_signal_is_on(self):
        rig = BaRig()
        rig.started()
        rig.bb.set('frame_age_ms', 500)
        rig.bb.set('breakaway', {'objective_deaths': 0})
        rig.see(dist=500, route_visible=False)
        self.assertTrue(rig.can())
        rig.see(combat=False)
        self.assertFalse(rig.can())

    def test_twice_per_combat_with_a_gap(self):
        rig = BaRig()
        rig.started()
        rig.leaf.halt(rig.make_ctx())
        self.assertFalse(rig.can())
        rig.see(19_900)
        self.assertFalse(rig.can())
        rig.see(100)
        self.assertTrue(rig.can())
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start')[-1]['n'], 2)
        rig.leaf.halt(rig.make_ctx())
        rig.see(60_000)
        self.assertFalse(rig.can())
        rig.bb.set('combat_since_ns', rig.now())         # 다음 전투
        self.assertTrue(rig.can())
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start')[-1]['n'], 3)

    def test_hits_and_chevron_count_again_after_the_previous_breakaway(self):
        rig = BaRig(deaths=0)
        for _ in range(2):
            rig.see(1000)
            rig.bb.set('hit_ns', rig.now())
            rig.can()
        rig.begin()
        rig.leaf.halt(rig.make_ctx())
        rig.see(20_000)                                  # 앞 돌파 전의 hit_ns가 남아 있다
        self.assertFalse(rig.can())
        rig.bb.set('hit_ns', rig.now())
        self.assertFalse(rig.can())
        rig.see(1000)
        rig.bb.set('hit_ns', rig.now())
        self.assertTrue(rig.can())

    def test_the_gap_holds_across_a_flickering_combat_signal(self):
        rig = BaRig()
        rig.started()
        rig.see(combat=False)                            # 전투 신호가 꺼진다: 도는 돌파가 끝난다
        rig.bb.set('combat_since_ns', None)
        self.assertFalse(rig.can())
        rig.leaf.halt(rig.make_ctx())
        rig.see(1000)
        rig.bb.set('combat_since_ns', rig.now())         # 새 전투
        self.assertFalse(rig.can())
        rig.see(18_900)                                  # 끝난 뒤 19.9초
        self.assertFalse(rig.can())
        rig.see(100)
        self.assertTrue(rig.can())

    def test_close_needs_only_the_distance_and_a_route_ahead(self):
        for dist, bearing, want in ((15, 10.0, True), (15, 60.0, True), (15, -60.0, True), (16, 10.0, False),
                                    (15, 61.0, False), (15, -61.0, False)):
            with self.subTest(dist=dist, bearing=bearing):
                rig = BaRig(deaths=0, close_m=15)                # 피격·사망·갈매기표 없음
                rig.see(dist=dist, route_bearing=bearing)
                self.assertIs(rig.can(), want)
        rig = BaRig(deaths=0, close_m=15)
        rig.see(dist=15, route_bearing=10.0)
        self.assertTrue(rig.can())
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start'), [{'n': 1, 'why': 'close', 'bearing': 10.0, 'dist_m': 15}])

    def test_close_is_off_without_close_m_and_the_card_can_narrow_it(self):
        for over in ({}, {'close_m': 'x'}, {'close_m': True}, {'close_m': 0}):
            with self.subTest(over=over):
                rig = BaRig(deaths=0, **over)
                rig.see(dist=1, route_bearing=0.0)
                self.assertFalse(rig.can())
        for over, dist, bearing, want in (({'close_deg': 30}, 15, 30.0, True), ({'close_deg': 30}, 15, 31.0, False),
                                          ({'near_m': 10}, 12, 0.0, False)):    # near_m은 close에도 걸린다
            with self.subTest(over=over, bearing=bearing):
                rig = BaRig(deaths=0, close_m=15, **over)
                rig.see(dist=dist, route_bearing=bearing)
                self.assertIs(rig.can(), want)

    def test_close_is_the_first_reason(self):
        rig = BaRig(deaths=1, close_m=15)
        rig.see(dist=15)
        self.assertTrue(rig.can())
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start')[0]['why'], 'close')

    def broke_away(self, rig, why, dt_ms=100, **sig) -> None:
        """dt_ms 뒤 관측에서 돌파 하나를 까닭 why로 시작하고 바로 끝낸다."""
        rig.see(dt_ms, **sig)
        self.assertTrue(rig.can())
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start')[-1]['why'], why)
        rig.leaf.halt(rig.make_ctx())

    @staticmethod
    def counts(rig) -> tuple:
        state = rig.bb.get('combat_breakaway')
        return state['count'], state['close_count'], state['n']

    def test_close_starts_after_close_gap_ms_when_the_general_cap_is_spent(self):
        # 71차: 돌파 2번을 다 쓴 뒤 목표 10 m, 경로 +27도
        rig = BaRig(deaths=1, close_m=15)
        self.broke_away(rig, 'death')
        self.broke_away(rig, 'death', 20_000)
        rig.see(2900, dist=10, route_bearing=27.0)
        self.assertFalse(rig.can())
        rig.see(100, dist=10, route_bearing=27.0)
        self.assertTrue(rig.can())
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start')[-1], {'n': 3, 'why': 'close', 'bearing': 27.0, 'dist_m': 10})
        self.assertEqual(self.counts(rig), (2, 1, 3))

    def test_close_stops_at_close_max_until_the_next_combat(self):
        rig = BaRig(deaths=0, close_m=15)
        for dt in (100, 3000, 3000):
            self.broke_away(rig, 'close', dt, dist=10)
        rig.see(60_000, dist=10)
        self.assertFalse(rig.can())
        rig.bb.set('combat_since_ns', rig.now())         # 다음 전투
        self.assertTrue(rig.can())
        rig.begin()
        self.assertEqual(self.counts(rig), (0, 1, 4))

    def test_close_max_carries_over_a_flickering_combat_signal(self):
        rig = BaRig(deaths=0, close_m=15)
        for dt in (100, 3000, 3000):
            self.broke_away(rig, 'close', dt, dist=10)
        rig.see(1000, dist=10)
        rig.bb.set('combat_since_ns', rig.now())         # 마지막 끝에서 gap_ms 안에 새로 잡힌 전투
        rig.see(3000, dist=10)
        self.assertFalse(rig.can())
        self.assertEqual(self.counts(rig), (0, 3, 3))

    def test_close_gap_holds_across_a_new_combat(self):
        rig = BaRig(deaths=0, close_m=15)
        self.broke_away(rig, 'close', dist=10)
        rig.see(1000, dist=10)
        rig.bb.set('combat_since_ns', rig.now())
        self.assertFalse(rig.can())
        rig.see(1900, dist=10)
        self.assertFalse(rig.can())
        rig.see(100, dist=10)
        self.assertTrue(rig.can())

    def test_close_does_not_use_the_general_cap_and_the_general_gap_stays(self):
        rig = BaRig(deaths=1, close_m=15)
        self.broke_away(rig, 'close', dist=10)
        for _ in range(2):                               # 일반 까닭은 close 돌파의 끝에서도 gap_ms 20초를 잰다
            rig.see(19_900)
            self.assertFalse(rig.can())
            self.broke_away(rig, 'death')
        rig.see(60_000)
        self.assertFalse(rig.can())                      # 일반 까닭은 전투마다 2번
        self.assertEqual(self.counts(rig), (2, 1, 3))

    def test_a_general_reason_starts_in_close_range_once_close_max_is_spent(self):
        rig = BaRig(deaths=1, close_m=15, close_max=1)
        self.broke_away(rig, 'close', dist=10)
        rig.see(3000, dist=10)
        self.assertFalse(rig.can())                      # close 상한은 다했고 일반 까닭은 20초 안이다
        self.broke_away(rig, 'death', 17_000, dist=10)
        self.assertEqual(self.counts(rig), (1, 1, 2))

    def test_the_card_sets_close_gap_ms(self):
        rig = BaRig(deaths=0, close_m=15, close_gap_ms=500)
        self.broke_away(rig, 'close', dist=10)
        rig.see(400, dist=10)
        self.assertFalse(rig.can())
        rig.see(100, dist=10)
        self.assertTrue(rig.can())

    def test_wrong_close_max_and_close_gap_ms_take_the_defaults(self):
        for max_, gap in ((0, 0), (-1, -1), ('x', 'x'), (True, True), (1.5, None)):
            with self.subTest(max=max_, gap=gap):
                rig = BaRig(deaths=0, close_m=15, close_max=max_, close_gap_ms=gap)
                self.broke_away(rig, 'close', dist=10)
                rig.see(2900, dist=10)
                self.assertFalse(rig.can())
                self.broke_away(rig, 'close', dist=10)
                self.broke_away(rig, 'close', 3000, dist=10)
                rig.see(3000, dist=10)
                self.assertFalse(rig.can())

    def test_no_retreat_in_a_combat_that_broke_away(self):
        rig = BaRig()
        rig.see()
        self.assertTrue(retreat_ready(rig.make_ctx()))   # 돌파 전에는 물러나기 조건이 참이다(분기 순서가 앞선다)
        rig.can()
        rig.begin()
        rig.leaf.halt(rig.make_ctx())
        self.assertFalse(retreat_ready(rig.make_ctx()))
        self.assertTrue(combat_on(rig.make_ctx()))       # 제자리 서기
        rig.bb.set('combat_since_ns', rig.now())
        self.assertTrue(retreat_ready(rig.make_ctx()))


class BreakawayLeafTest(unittest.TestCase):
    def test_runs_forward_for_run_ms_without_firing(self):
        rig = BaRig(run_ms=3000)
        status, sent = rig.started(enemy_seen=True)      # 해골이 보여도 달린다
        self.assertIs(status, R)
        self.assertEqual(set(sent), RUN)
        for _ in range(29):
            status, sent = rig.go(enemy_seen=True)
            self.assertIs(status, R)
            self.assertEqual(set(sent), RUN)
        self.assertEqual({i.ms for i in rig.sent}, {100})        # 남은 시간으로 자른 임대
        self.assertEqual(rig.all_sent[0].ms, LEASE_MS)
        status, sent = rig.go(enemy_seen=True)
        self.assertIs(status, S)
        self.assertEqual(set(sent), RELEASE)
        self.assertEqual(rig.kinds('breakaway_end'), [{'reason': 'done', 'ms': 3000, 'strafes': 0, 'jumps': 0}])
        self.assertEqual({i.tag for i in rig.all_sent}, {'breakaway'})
        rig.assert_no_fire(self)

    def test_breakthrough_on_the_blackboard_from_the_start_to_the_end(self):
        rig = BaRig(run_ms=3000)
        rig.see()
        self.assertTrue(rig.can())
        self.assertIsNone(rig.bb.get('breakthrough'))    # 조건만으로는 쓰지 않는다
        t0 = rig.now()
        rig.begin()
        started = {'active': True, 'until_ns': t0 + 4000 * MS}       # 시작 + (run_ms + 1000) ms
        self.assertEqual(rig.bb.get('breakthrough'), started)
        self.assertIsInstance(rig.bb.get('breakthrough')['until_ns'], int)
        status = rig.run_tick()[0]
        while status is R:
            self.assertEqual(rig.bb.get('breakthrough'), started)
            status = rig.go()[0]
        self.assertIs(status, S)
        self.assertEqual(rig.bb.get('breakthrough'), {'active': False, 'until_ns': rig.now()})
        rig = BaRig()
        rig.started()
        rig.see(500)
        rig.leaf.halt(rig.make_ctx())
        self.assertEqual(rig.bb.get('breakthrough'), {'active': False, 'until_ns': rig.now()})

    def test_a_route_behind_turns_first_and_runs_once_it_is_ahead(self):
        rig = BaRig()
        bearing, log = 180.0, []
        status, sent = rig.started(route_bearing=bearing)
        for _ in range(10):
            turned = sum(i.dx for i in rig.sent if i.kind == 'move') / 10     # units_per_degree 10
            log.append((bearing, turned, {x for x in sent if x[0] == 'hold'}))
            bearing -= turned
            status, sent = rig.go(route_bearing=bearing)
        self.assertEqual(log[0], (180.0, 30.0, set()))
        for angle, turned, held in log:
            self.assertEqual(held, RUN if angle < 60 else set(), angle)
        self.assertTrue(log[-1][2])
        self.assertLess(abs(bearing), 4.1)

    def test_one_look_per_observation(self):
        rig = BaRig()
        _, sent = rig.started(route_bearing=40.0)
        self.assertEqual([i.dx for i in rig.sent if i.kind == 'move'], [look_units(rig.card, 20.0)])
        status, sent = rig.run_tick()                    # 같은 관측
        self.assertIs(status, R)
        self.assertEqual(set(sent), RUN)

    def test_a_hidden_route_keeps_walking_then_ends_route_lost(self):
        rig = BaRig()
        rig.started()
        for _ in range(30):
            status, sent = rig.go(route_visible=False, route_bearing=90.0)
            self.assertIs(status, R)
            self.assertEqual(set(sent), RUN)             # 돌지 않고 마지막 걷기를 이어간다
        status, sent = rig.go(route_visible=False)
        self.assertIs(status, F)
        self.assertEqual(set(sent), RELEASE)
        self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], 'route_lost')
        self.assertEqual(rig.bb.get('breakthrough'), {'active': False, 'until_ns': rig.now()})

    def strafe_log(self, rig, ticks=40, **kw) -> list:
        """(시작 뒤 ms, 보낸 의도) 목록. 시작 틱이 0이다."""
        rig.started()
        t0 = rig.now()
        log = []
        for _ in range(ticks):
            status, sent = rig.stalled(**kw)
            self.assertIs(status, R)
            log.append((int((rig.now() - t0) / MS), sent))
        return log

    def test_a_stall_jumps_first_then_strafes_toward_the_open_side_and_jumps_again(self):
        for left, right, key in ((0.8, 0.2, 'a'), (0.2, 0.8, 'd'), (0.5, 0.7, 'd')):   # 차가 SIDE_MARGIN 0.2면 트인 쪽
            with self.subTest(key=key):
                rig = BaRig()
                log = dict(self.strafe_log(rig, 70, left=left, right=right))
                self.assertEqual(set(log[1400]), RUN)
                self.assertEqual(log[1500], JUMP)        # 전진·달리기 유지, 옆걸음 없음
                self.assertEqual(set(log[1600]), RUN)
                self.assertEqual(set(log[2900]), RUN)    # 점프에서 stall_rearm_ms 안
                self.assertEqual(log[3000], [('release', 'w'), ('release', 'shift'), ('hold', key)])
                self.assertEqual(log[3700], [('hold', key)])
                self.assertEqual(log[3800], [('release', key), ('hold', 'w'), ('hold', 'shift')])
                self.assertEqual(set(log[5200]), RUN)    # 옆걸음 끝에서 stall_rearm_ms 안
                self.assertEqual(log[5300], JUMP)
                self.assertEqual(set(log[6700]), RUN)
                self.assertIn(('hold', key), log[6800])
                rig.leaf.halt(rig.make_ctx())
                end = rig.kinds('breakaway_end')[-1]
                self.assertEqual((end['jumps'], end['strafes']), (2, 2))
                self.assertEqual([(i.key, i.ms, i.tag) for i in rig.all_sent if i.kind == 'tap'],
                                 [('space', 80, 'breakaway')] * 2)
                rig.assert_no_fire(self)

    def test_a_stall_at_a_low_obstacle_rail_or_drum_jumps_then_strafes_and_ends_stalled_after_stall_max(self):
        # 67차 20261206-012037: 주황 난간 앞에서 돌파 두 번이 옆걸음 5번씩 하고도 목표 거리 60 m가 줄지 않았다
        # 68차 20261206-012951: 첫 돌파가 50 -> 20 m까지 간 뒤 드럼통에 막혔다. 낮은 장애물을 점프로 넘는지는 실게임에서만 잰다
        rig = BaRig()
        log = dict(self.strafe_log(rig, 90))             # 계속 막힘
        self.assertEqual(log[1500], JUMP)                                                # 막힘 -> 점프
        self.assertEqual(log[3000], [('release', 'w'), ('release', 'shift'), ('hold', 'a')])    # 그래도 막힘 -> 옆걸음
        self.assertEqual(log[5300], JUMP)
        self.assertEqual(log[6800], [('release', 'w'), ('release', 'shift'), ('hold', 'd')])
        status, sent = rig.stalled()                     # 9100: 상한 4번 뒤 또 막힘
        self.assertIs(status, F)
        self.assertEqual(set(sent), RELEASE)
        self.assertEqual(rig.kinds('breakaway_end'), [{'reason': 'stalled', 'ms': 9100, 'strafes': 2, 'jumps': 2}])
        self.assertEqual(rig.bb.get('breakthrough'), {'active': False, 'until_ns': rig.now()})
        self.assertFalse(rig.bb.get('combat_breakaway')['running'])
        self.assertIs(rig.run_tick()[0], F)
        rig.assert_no_fire(self)

    def test_a_seen_release_does_not_clear_the_stall_count(self):
        rig = BaRig(stall_max=2)
        rig.started()
        for t in range(100, 5600, 100):                  # 1500 점프, 3000~4000 풀림, 4100 다시 점프부터
            status, sent = rig.stalled(flag=not 3000 <= t <= 4000)
            self.assertIs(status, R)
            if t == 4100:
                self.assertEqual(sent, JUMP)
        self.assertIs(rig.stalled()[0], F)               # 5600
        self.assertEqual(rig.kinds('breakaway_end'), [{'reason': 'stalled', 'ms': 5600, 'strafes': 0, 'jumps': 2}])

    def test_a_wrong_stall_max_takes_the_default(self):
        for bad in (0, 'x', True, 1.5):
            with self.subTest(bad=bad):
                log = dict(self.strafe_log(BaRig(stall_max=bad), 31))        # 두 번째 대응도 돈다
                self.assertIn(('hold', 'a'), log[3000])

    def test_the_jump_takes_the_card_ms(self):
        rig = BaRig()
        rig.card._controls['jump'] = {'key': 'space', 'ms': 120}
        self.strafe_log(rig, 15)
        self.assertEqual([i.ms for i in rig.all_sent if i.kind == 'tap'], [120])

    def test_a_seen_release_after_the_rearm_starts_with_a_jump_again(self):
        strafe = [('release', 'w'), ('release', 'shift'), ('hold', 'a')]
        def free(first, last):
            return {t: {'flag': False} for t in range(first, last + 100, 100)}

        # 점프는 1500 ms, 재무장은 3000 ms에 끝난다. (그 시각의 신호(없으면 막힘), 다음 막힘의 시각, 그때 보내는 것)
        cases = (('released', free(3000, 4000), 4100, JUMP),                 # stall_ms(1000) 이어진 False
                 ('one_tick', free(3000, 3000), 3100, strafe),               # 흔들림의 순간 False
                 ('too_short', free(3000, 3900), 4000, strafe),
                 ('unknown_between', {**free(3000, 4600), 3600: {'flag': None}}, 4700, strafe),
                 ('stalled_between', {**free(3000, 4600), 3600: {'ms': 100}}, 4700, strafe),   # True(짧은 막힘)
                 ('within_rearm', free(1600, 2900), 3000, strafe))
        for name, over, when, want in cases:
            with self.subTest(name):
                rig = BaRig()
                rig.started()
                log = {t: rig.stalled(**over.get(t, {}))[1] for t in range(100, when + 100, 100)}
                self.assertEqual(log[1500], JUMP)
                self.assertEqual(log[when], want)

    def test_without_a_jump_key_it_strafes_at_once(self):
        rig = BaRig(jump=False)
        log = dict(self.strafe_log(rig))
        self.assertEqual(log[1500], [('release', 'w'), ('release', 'shift'), ('hold', 'a')])
        self.assertIn(('hold', 'd'), log[3800])
        rig.leaf.halt(rig.make_ctx())
        end = rig.kinds('breakaway_end')[-1]
        self.assertEqual((end['jumps'], end['strafes']), (0, 2))

    def test_without_strafe_keys_it_keeps_jumping(self):
        rig = BaRig()
        del rig.card._controls['left'], rig.card._controls['right']
        log = dict(self.strafe_log(rig, 31))
        self.assertEqual(log[1500], JUMP)
        self.assertEqual(set(log[3000]), RUN)            # 옆걸음 차례: 키가 없어 달린다
        self.assertEqual(log[3100], JUMP)

    def test_a_refused_jump_ends_refused(self):
        rig = BaRig()
        self.strafe_log(rig, 14)
        rig.refuse = {'tap'}
        status, sent = rig.stalled()
        self.assertIs(status, F)
        self.assertEqual(sent[:3], JUMP)
        self.assertEqual(set(sent[3:]), RELEASE)
        self.assertEqual(rig.kinds('breakaway_end')[-1], {'reason': 'refused', 'ms': 1500, 'strafes': 0, 'jumps': 1})

    def test_unknown_or_close_sides_alternate_from_the_left(self):
        for left, right in ((None, None), (0.5, 0.5), (0.5, 0.65), (None, 0.9)):
            with self.subTest(left=left):
                log = dict(self.strafe_log(BaRig(), 70, left=left, right=right))
                self.assertIn(('hold', 'a'), log[3000])
                self.assertIn(('hold', 'd'), log[6800])

    def strafes(self, rig, dist=10, **kw) -> list:
        """돌파 하나를 시작해 계속 막힌 채 stalled까지 돌리고 옆걸음 (키, 누른 ms) 목록을 준다."""
        rig.started(dist=dist)
        out, held, status = [], None, R
        while status is R:
            status, sent = rig.stalled(dist=dist, **kw)
            for kind, key in sent:
                if key in ('a', 'd'):
                    if kind == 'hold' and held is None:
                        held = (key, rig.now())
                    elif kind == 'release':
                        out.append((held[0], int((rig.now() - held[1]) / MS)))
                        held = None
        self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], 'stalled')
        return out

    def test_near_strafes_grow_and_alternate_across_the_breakaways_of_a_combat(self):
        rig = BaRig(deaths=0, close_m=15, stall_max=2)       # 돌파마다 점프 한 번, 옆걸음 한 번
        for want in (('a', 800), ('d', 1600)):
            self.assertEqual(self.strafes(rig), [want])
            rig.see(3000, dist=10)
        rig.bb.set('combat_since_ns', rig.now())             # 깜박임(마지막 끝에서 gap_ms 안): 이어진다
        self.assertEqual(self.strafes(rig), [('a', 2400)])
        rig.see(20_000, dist=10)
        rig.bb.set('combat_since_ns', rig.now())             # gap_ms가 지난 새 전투: 처음부터
        self.assertEqual(self.strafes(rig), [('a', 800)])

    def test_a_new_combat_after_gap_ms_starts_the_close_record_anew(self):
        for gap, want in ((19_900, (1, 2, 'right')), (20_000, (0, 0, None))):
            with self.subTest(gap=gap):
                rig = BaRig(deaths=0, close_m=15)
                self.assertEqual(self.strafes(rig), [('a', 800), ('d', 1600)])
                rig.see(gap, dist=10)
                rig.bb.set('combat_since_ns', rig.now())
                rig.can()
                state = rig.bb.get('combat_breakaway')
                self.assertEqual((state['close_count'], state['close_strafes'], state['close_side']), want)
                self.assertEqual((state['episode'], state['count']), (rig.now(), 0))

    def test_a_strafe_after_the_combat_changed_midrun_does_not_overwrite_the_new_record(self):
        rig = BaRig(deaths=0, close_m=15)
        rig.started(dist=10)
        rig.bb.set('combat_since_ns', rig.now())             # 도는 중에 전투가 바뀐다
        self.assertTrue(rig.can())
        record = rig.bb.get('combat_breakaway')
        sent = [rig.stalled(dist=10)[1] for _ in range(30)]  # 1500 점프, 3000 옆걸음
        self.assertIn(('hold', 'a'), sent[-1])
        self.assertEqual(rig.bb.get('combat_breakaway'), record)

    def test_near_strafes_past_the_list_keep_the_last_length(self):
        rig = BaRig(deaths=0, close_m=15)
        self.assertEqual(self.strafes(rig), [('a', 800), ('d', 1600)])
        rig.see(3000, dist=10)
        self.assertEqual(self.strafes(rig), [('a', 2400), ('d', 2400)])

    def test_the_first_near_strafe_takes_the_open_side_then_strictly_alternates(self):
        rig = BaRig(deaths=0, close_m=15)
        self.assertEqual(self.strafes(rig, left=0.2, right=0.8), [('d', 800), ('a', 1600)])
        rig.see(3000, dist=10)
        self.assertEqual(self.strafes(rig, left=0.2, right=0.8), [('d', 2400), ('a', 2400)])

    def test_beyond_close_m_or_without_it_the_strafes_stay_as_before(self):
        for over, dist in (({'close_m': 15}, 16), ({}, 10)):
            with self.subTest(over=over, dist=dist):
                self.assertEqual(self.strafes(BaRig(**over), dist=dist, left=0.2, right=0.8), [('d', 800), ('d', 800)])
                self.assertEqual(self.strafes(BaRig(**over), dist=dist), [('a', 800), ('d', 800)])

    def test_far_strafes_do_not_advance_the_near_sequence(self):
        rig = BaRig(close_m=15)
        self.assertEqual(self.strafes(rig, dist=40), [('a', 800), ('d', 800)])
        rig.see(3000, dist=10)
        self.assertEqual(self.strafes(rig), [('a', 800), ('d', 1600)])

    def test_the_distance_at_the_strafe_decides_not_the_one_at_the_start(self):
        rig = BaRig(close_m=15)
        rig.started(dist=40)
        t0 = rig.now()
        log = {}
        for _ in range(84):
            sent = rig.stalled(dist=10)[1]
            log[int((rig.now() - t0) / MS)] = sent
        self.assertIn(('hold', 'd'), log[6800])
        self.assertEqual(log[8300], [('hold', 'd')])         # 두 번째 근거리 옆걸음은 1600 ms
        self.assertIn(('release', 'd'), log[8400])

    def test_the_card_sets_close_strafes_ms_and_a_wrong_list_takes_the_default(self):
        self.assertEqual(self.strafes(BaRig(deaths=0, close_m=15, close_strafes_ms=[500])), [('a', 500), ('d', 500)])
        for bad in (None, 800, 'x', [], [0], [500, -1], [500, True], ['500']):
            with self.subTest(bad=bad):
                rig = BaRig(deaths=0, close_m=15, close_strafes_ms=bad)
                self.assertEqual(self.strafes(rig), [('a', 800), ('d', 1600)])

    def test_no_jump_or_strafe_without_a_long_enough_stall_or_the_keys(self):
        cases = {'short': ((), {'ms': 900}), 'moving': ((), {'flag': False}), 'unknown': ((), {'ms': None}),
                 'no_keys': (('left', 'right', 'jump'), {})}
        for name, (drop, kw) in cases.items():
            with self.subTest(name):
                rig = BaRig()
                for control in drop:
                    del rig.card._controls[control]
                for _, sent in self.strafe_log(rig, 40, **kw):
                    self.assertEqual(set(sent), RUN)

    def test_end_conditions_apply_during_a_strafe(self):
        rig = BaRig()
        self.strafe_log(rig, 31)
        status, sent = rig.go(combat=False)
        self.assertIs(status, F)
        self.assertEqual(sent, [('release', 'a')])
        self.assertEqual(rig.kinds('breakaway_end')[-1], {'reason': 'combat_off', 'ms': 3200, 'strafes': 1, 'jumps': 1})

    def test_each_end_reason_releases(self):
        def objective(r):
            r.bb.set('objective', {'id': 'quest:2', 'type': 'quest', 'text': 'Find a way.', 't_ns': 0})
            r.see()

        def refused(r):
            r.refuse = {'hold'}
            r.see()

        def refused_look(r):
            r.refuse = {'move'}
            r.see(route_bearing=20.0)

        cases = (('combat_off', lambda r: r.see(combat=False)), ('dead', lambda r: r.see(hp=0)),
                 ('dead', lambda r: (r.see(), r.bb.set('hp_dead', True))), ('objective', objective),
                 ('refused', refused), ('refused', refused_look))
        for reason, setup in cases:
            with self.subTest(reason):
                rig = BaRig()
                rig.started()
                setup(rig)
                status, sent = rig.run_tick()
                self.assertIs(status, F)
                self.assertTrue(RELEASE <= set(sent))
                self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], reason)
                self.assertFalse(rig.bb.get('combat_breakaway')['running'])
                self.assertEqual(rig.bb.get('breakthrough'), {'active': False, 'until_ns': rig.now()})
                self.assertIs(rig.run_tick()[0], F)
                rig.assert_no_fire(self)
        rig = BaRig()
        rig.started()
        rig.sent.clear()
        rig.leaf.halt(rig.make_ctx())
        self.assertEqual({(i.kind, i.key) for i in rig.sent}, RELEASE)
        self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], 'halted')

    def test_an_unread_or_same_objective_is_not_a_change(self):
        rig = BaRig()
        rig.started()
        for obj in (None, {'id': 'quest:2', 'text': ''}, {'id': 'quest:1', 'text': 'Enter the mall'}):
            rig.bb.set('objective', obj)
            self.assertIs(rig.go()[0], R)

    def test_an_objective_first_read_during_the_run_becomes_the_reference(self):
        rig = BaRig()
        rig.bb.set('objective', None)                    # 시작 때 못 읽었다
        rig.started()
        rig.bb.set('objective', {'id': 'quest:1', 'type': 'quest', 'text': MALL, 't_ns': 0})
        self.assertIs(rig.go()[0], R)
        self.assertIs(rig.go()[0], R)
        rig.bb.set('objective', {'id': 'quest:2', 'type': 'quest', 'text': 'Find a way.', 't_ns': 0})
        self.assertIs(rig.go()[0], F)
        self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], 'objective')


class FireHoldTest(unittest.TestCase):
    def test_start_releases_a_running_fire_hold(self):
        rig = BaRig(deaths=0, run_ms=2000)
        rig.bb.set('breakaway', {'active': False, 'deaths': 1, 'objective': MALL, 'objective_deaths': 1})
        rig.see(100)
        rig.bb.set('fire_hold', {'active': True, 'key': 'mouse_left', 't0_ns': 0, 'ms': 270, 'owner': None, 'end_ns': None})
        rig.sent.clear()
        CombatBreakaway().start(rig.make_ctx())
        self.assertIn(('release', 'mouse_left', 'fire'), [(i.kind, i.key, i.tag) for i in rig.sent])
        self.assertEqual(rig.kinds('fire_hold')[-1]['reason'], 'breakaway')
        self.assertFalse(rig.bb.get('fire_hold')['active'])


class TaskMissionTreeTest(unittest.TestCase):
    """실제 task_mission 트리: 돌파는 교전·물러나기·자리 옮기기보다 앞이다. 전투 시작 0 ms, 무기는 이미 꺼냈다."""

    def make(self, retreats_used=False, hit=False, **over) -> BaRig:
        rig = BaRig(deaths=0, run_ms=2000, **over)
        rig.card._mission['retreat']['relocate'] = dict(RELOCATE)
        if hit:
            rig.card._mission['combat']['hit_turn'] = dict(HIT)
        registry = default_registry()
        register_runtime_leaves(registry)
        register_combat_leaves(registry)
        library = mission_library(rig.card)
        rig.node = load_tree(library['task_mission'], registry, library)
        rig.bb.set('combat_retreat', {'episode': 0, 'retreats': 3 if retreats_used else 0, 'drawn': True, 'running': False,
                                      'heals': 0, 'heal_slot': 0, 'heal_last_ns': None, 'heal_last_hp': None,
                                      'heal_armed': False})
        return rig

    @staticmethod
    def go(rig, dt_ms=100, **sig):
        rig.see(dt_ms, **sig)
        rig.sent.clear()
        status = rig.node.tick(rig.make_ctx())
        return status, [(i.kind, i.key, i.tag) for i in rig.sent]

    @staticmethod
    def lose_once(rig) -> None:
        rig.bb.set('breakaway', {'active': False, 'deaths': 1, 'objective': MALL, 'objective_deaths': 1})

    HOLDS = [('hold', 'w', 'breakaway'), ('hold', 'shift', 'breakaway')]

    def test_no_fire_while_breaking_away_even_with_an_engageable_enemy(self):
        rig = self.make()
        self.lose_once(rig)
        skull = {'enemy_seen': True, 'enemy_count': 1, 'enemy_yaw': 0.0, 'enemy_pitch': 0.0}
        for _ in range(20):
            status, sent = self.go(rig, **skull)
            self.assertTrue(enemy_engageable(rig.make_ctx()))
            self.assertIs(status, R)
            self.assertEqual(sent, self.HOLDS)
        self.assertEqual(fire_intents(rig.all_sent), [])
        self.assertEqual(rig.kinds('engage_start'), [])
        for _ in range(5):                               # 대조군: 돌파가 끝나면(gap 안) 교전이 쏜다
            self.go(rig, **skull)
        self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], 'done')
        self.assertEqual(len(rig.kinds('engage_start')), 1)
        self.assertTrue(fire_intents(rig.all_sent))

    def test_a_running_relocate_or_retreat_is_halted_and_released_when_the_breakaway_starts(self):
        cases = (('relocate', True, 3500, [('release', 'a', 'relocate')]),
                 ('retreat', False, 100, [('release', 'w', 'retreat'), ('release', 'shift', 'retreat')]))
        for name, retreats_used, first_ms, releases in cases:
            with self.subTest(name):
                rig = self.make(retreats_used)
                self.go(rig, first_ms)
                _, sent = self.go(rig)
                self.assertTrue([i for i in sent if i[0] == 'hold' and i[2] == name])
                self.assertEqual(rig.kinds('breakaway_start'), [])
                self.lose_once(rig)
                _, sent = self.go(rig)
                self.assertEqual(len(rig.kinds('breakaway_start')), 1)
                self.assertEqual(rig.kinds(f'{name}_end')[-1]['reason'], 'halted')
                self.assertFalse(rig.bb.get(f'combat_{name}')['running'])
                for intent in releases:
                    self.assertIn(intent, sent)
                for _ in range(3):                       # 다음 틱부터는 돌파의 달리기만 나간다
                    self.assertEqual(self.go(rig)[1], self.HOLDS)

    def test_a_running_close_breakaway_is_not_replaced_by_the_retreat(self):
        near = {'dist': 15, 'route_bearing': 10.0}
        rig = self.make(close_m=15)
        rig.see(**near)
        self.assertTrue(retreat_ready(rig.make_ctx()))   # 해골·갈매기표·마름모가 없다: 돌파가 없으면 물러날 상황이다
        for _ in range(15):
            status, sent = self.go(rig, **near)
            self.assertIs(status, R)
            self.assertEqual([i for i in sent if i[0] == 'hold'], self.HOLDS)
            self.assertFalse(retreat_ready(rig.make_ctx()))
        self.assertEqual([d['why'] for d in rig.kinds('breakaway_start')], ['close'])
        self.assertEqual(rig.kinds('breakaway_end'), [])
        self.assertEqual(rig.kinds('retreat_start'), [])
        rig = self.make()                                # 대조군: close_m이 없으면 물러나기가 잡는다
        self.go(rig, **near)
        self.assertEqual(rig.kinds('breakaway_start'), [])
        self.assertEqual(len(rig.kinds('retreat_start')), 1)

    def spent(self) -> BaRig:
        """71차: 같은 전투에서 일반 돌파 2번(death)을 다 쓰고 마지막이 지금 끝났다. 트리에는 맞은 쪽 돌기 가지가 있다."""
        rig = self.make(hit=True, close_m=15)
        self.lose_once(rig)
        rig.started()
        rig.leaf.halt(rig.make_ctx())
        rig.see(20_000)
        assert rig.can()
        rig.begin()
        rig.leaf.halt(rig.make_ctx())
        return rig

    @staticmethod
    def hit_from_behind(rig, dt_ms=100):
        """목표 10 m, 경로 +27도 관측 하나와 새 피격, 등 뒤 호(-178도) 연속 2관측을 올리고 트리를 한 번 돌린다."""
        rig.see(dt_ms, dist=10, route_bearing=27.0, enemy_count=0, hit_direction_deg=-178.0)
        now = rig.now()
        rig.bb.set('hit_ns', now)
        rig.bb.set('hit_dir_streak', {'n': 2, 'sign': -1, 'deg': -178.0, 'frame_id': rig.frame, 't0_ns': now - 100 * MS,
                                      't_ns': now, 'recent_ns': [now - 100 * MS, now], 'behind_n': 2})
        rig.sent.clear()
        status = rig.node.tick(rig.make_ctx())
        return status, [(i.kind, i.key, i.tag) for i in rig.sent]

    def test_run71_the_close_breakaway_starts_after_the_cap_and_a_hit_from_behind_does_not_turn(self):
        rig = self.spent()
        self.assertIs(self.hit_from_behind(rig, 4000)[0], R)
        self.assertEqual([d['why'] for d in rig.kinds('breakaway_start')], ['death', 'death', 'close'])
        t0 = rig.now()
        for _ in range(13):                              # 71차: 83.8초 뒤 1.3초(85.1초)의 피격
            status, sent = self.hit_from_behind(rig)
            self.assertIs(status, R)
            self.assertEqual([i for i in sent if i[0] == 'hold'], self.HOLDS)
        self.assertEqual(rig.now() - t0, 1300 * MS)
        through = rig.bb.get('breakthrough')
        self.assertIs(through['active'], True)
        self.assertLess(rig.now(), through['until_ns'])
        self.assertEqual(rig.kinds('hit_turn'), [])
        rig = self.spent()                               # 대조군: close_gap_ms 안이면 돌파가 없고 같은 호에 돌아선다
        self.hit_from_behind(rig, 2900)
        self.assertEqual(len(rig.kinds('breakaway_start')), 2)
        self.assertEqual(len(rig.kinds('hit_turn')), 1)

    def test_the_first_ticks_of_a_combat_go_to_the_close_breakaway_not_the_retreat(self):
        # 65차: combat_start 직후. 첫 틱은 앞선 무기 꺼내기 가지이고 그다음 틱부터 돌파다
        rig = self.make(close_m=15)
        rig.bb.set('combat_retreat', None)
        _, sent = self.go(rig, dist=10)
        self.assertEqual(sent, [('tap', 'mouse_left', 'draw')])
        for _ in range(5):
            status, sent = self.go(rig, dist=10)
            self.assertIs(status, R)
            self.assertEqual(sent, self.HOLDS)
        self.assertEqual([d['why'] for d in rig.kinds('breakaway_start')], ['close'])
        self.assertEqual(rig.kinds('retreat_start'), [])


class RootStuckTest(unittest.TestCase):
    """실제 루트 트리(build_root): 돌파가 켜져 있는 동안 bb.stuck이 서도 unstuck이 돌파를 끊지 않는다(012037)."""

    BACK = ('hold', 's', 'back')                         # unstuck 사다리의 첫 칸

    def make(self):
        rig = BaRig(deaths=0, run_ms=2000, close_m=15)
        rig.card._controls['back'] = {'key': 's'}
        rig.card.budget_ms = rig.card.default_action = lambda cls: None
        rig.card.minimap_route = rig.card.explorer = lambda: None
        rig.stopped = lambda: False
        rig.bb.set('goal', {'type': 'mission'})
        rig.bb.set('combat_retreat', {'episode': 0, 'retreats': 0, 'drawn': True, 'running': False, 'heals': 0,
                                      'heal_slot': 0, 'heal_last_ns': None, 'heal_last_hp': None, 'heal_armed': False})
        registry = default_registry()
        for register in (register_runtime_leaves, register_skill_leaves, register_landmark_leaves,
                         register_route_leaves, register_combat_leaves):
            register(registry)
        library = dict(trees.core_library(rig.card))
        library.update(mission_library(rig.card))
        spec = trees.build_root(rig.card, library, task_subtrees={'mission': 'task_mission'})
        self.assertEqual(validate_tree(spec, registry, library), [])
        rig.node = load_tree(spec, registry, library)
        return rig

    @staticmethod
    def go(rig):
        return TaskMissionTreeTest.go(rig, dist=15)

    def test_a_running_breakaway_is_not_cut_and_unstuck_runs_after_it(self):
        rig = self.make()
        self.go(rig)
        self.assertEqual(len(rig.kinds('breakaway_start')), 1)
        rig.bb.set('stuck', True)
        for _ in range(19):
            status, sent = self.go(rig)
            self.assertIs(status, R)
            self.assertEqual(sent, TaskMissionTreeTest.HOLDS)
        self.assertEqual(rig.kinds('breakaway_end'), [])
        self.go(rig)
        self.assertEqual([d['reason'] for d in rig.kinds('breakaway_end')], ['done'])
        _, sent = self.go(rig)
        self.assertIn(self.BACK, sent)

    def test_unstuck_runs_once_until_ns_has_passed(self):
        rig = self.make()
        self.go(rig)
        rig.bb.set('stuck', True)
        rig.bb.set('breakthrough', {'active': True, 'until_ns': rig.now()})      # 다음 틱에는 지난 시각이다
        _, sent = self.go(rig)
        self.assertIn(self.BACK, sent)
        self.assertEqual([d['reason'] for d in rig.kinds('breakaway_end')], ['halted'])

    def test_the_condition_reads_stuck_and_breakthrough(self):
        rig = BaRig()
        rig.see()
        now = rig.now()
        for stuck, through, want in (
                (False, None, False), (None, None, False), (True, None, True),
                (True, {'active': False, 'until_ns': now + MS}, True), (True, {'active': True, 'until_ns': now + 1}, False),
                (True, {'active': True, 'until_ns': now}, True), (False, {'active': True, 'until_ns': now + 1}, False)):
            with self.subTest(stuck=stuck, through=through):
                rig.bb.set('stuck', stuck)
                rig.bb.set('breakthrough', through)
                self.assertIs(stuck_outside_breakaway(rig.make_ctx()), want)

    def test_only_a_card_with_the_section_changes_the_stuck_branch(self):
        def stuck_branch(card):
            children = trees.build_root(card, trees.core_library(card))['children']
            return next(c for c in children if c.get('name') == 'stuck')

        card = self.make().card
        self.assertEqual(stuck_branch(card), guard('stuck', cond('stuck_outside_breakaway'), subtree('unstuck')))
        del card._mission['retreat']['breakaway']
        self.assertEqual(stuck_branch(card), guard('stuck', cond('bb_true', path='stuck'), subtree('unstuck')))


class CardCheckTest(unittest.TestCase):
    def test_close_keys_are_checked(self):
        def problems(breakaway):
            data = combat_card()
            data['mission']['retreat'] = {'breakaway': breakaway}
            return [p for p in validate_card(data) if 'breakaway' in p]

        self.assertEqual(problems({'close_max': 3, 'close_gap_ms': 3000, 'close_strafes_ms': [800, 1600, 2400]}), [])
        for key, bad in (('close_max', 0), ('close_max', 1.5), ('close_gap_ms', 0), ('close_gap_ms', 'x'),
                         ('close_strafes_ms', []), ('close_strafes_ms', 800), ('close_strafes_ms', [800, 0]),
                         ('close_strafes_ms', [True])):
            with self.subTest(key=key, bad=bad):
                got = problems({key: bad})
                self.assertTrue(any(f'mission.retreat.breakaway.{key}' in p for p in got), got)


class WiringTest(unittest.TestCase):
    def test_cyberpunk_card_has_the_route_breakaway_branch_before_combat(self):
        card = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        section = dict(card.mission()['retreat']['breakaway'])
        section.pop('note')
        self.assertEqual(section, {'near_m': 80, 'run_ms': 15000, 'max_per_combat': 2,
                                   'close_m': 15, 'close_deg': 60, 'stall_max': 4,   # deaths 없음: combat_death만. R17
                                   'close_max': 3, 'close_gap_ms': 3000, 'close_strafes_ms': [800, 1600, 2400]})   # R19
        children = mission_library(card)['task_mission']['children']
        by_name = {c['name']: c for c in children}
        self.assertEqual(by_name['mission_breakaway'],
                         guard('mission_breakaway', cond('breakaway_ready'), timeout(16000, act('combat_breakaway'))))
        order = [c['name'] for c in children]
        self.assertLess(order.index('mission_heal'), order.index('mission_breakaway'))
        self.assertLess(order.index('mission_breakaway'), order.index('mission_combat'))


if __name__ == '__main__':
    unittest.main()
