"""mission_breakaway 시험: 같은 목표의 전투 뒤 사망을 세는 감시자(DeathStreak)와 전투 중 경로 쪽 돌파 잎
(breakaway_ready, CombatBreakaway). 카드·블랙보드·입력은 가짜다.
12-05 Head(G): 32차 20261205-103036은 목표 'Enter the mall.' 하나에서 25번 죽었다(combat_end가 사망보다 1.3~1.7초 앞섰고,
사망 뒤 다음 전투까지 45~90초). R15: 54·62차 진전은 전투에서 풀린 뒤 경로를 따라갈 때 났다.
시험: python -m unittest agent.tests.test_mission_breakaway"""
import unittest

from agent.bt import default_registry, load_tree
from agent.contracts import Belief, Blackboard, EVENT_DATA, EVENT_KINDS
from agent.runtime.leaves import look_units, register_runtime_leaves
from agent.runtime.mission_breakaway import (CombatBreakaway, DeathStreak, breakaway_enabled, breakaway_ms,
                                             breakaway_ready)
from agent.runtime.mission_combat import enemy_engageable, register_combat_leaves
from agent.runtime.mission_retreat import LEASE_MS, combat_on, retreat_ready
from agent.runtime.mission_trees import mission_library
from agent.runtime.trees import act, cond, guard, timeout
from agent.tests.test_mission_relocate import RELOCATE
from agent.tests.test_mission_retreat import RCard, RetreatRig
from agent.tests.test_mission_combat import GAMES, MS, F, R, S, fire_intents
from agent.world.gamecard import GameCard

MALL = 'Enter the mall.'
BA = {'deaths': 2, 'run_ms': 10000, 'reset_ms': 120000, 'death_ms': 15000}
RUN = {('hold', 'w'), ('hold', 'shift')}
RELEASE = {('release', 'w'), ('release', 'shift')}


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

    def __init__(self, deaths=1, **over) -> None:
        card = RCard()
        card._mission['retreat']['breakaway'] = dict(over)
        card._controls['left'] = {'key': 'a'}
        card._controls['right'] = {'key': 'd'}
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
        case.assertEqual([i for i in self.all_sent if i.kind == 'tap' or i.key == 'mouse_left'], [])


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
        self.assertEqual(rig.kinds('breakaway_end'), [{'reason': 'done', 'ms': 3000, 'strafes': 0}])
        self.assertEqual({i.tag for i in rig.all_sent}, {'breakaway'})
        rig.assert_no_fire(self)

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

    def test_a_stall_strafes_toward_the_open_side_and_runs_again(self):
        for left, right, key in ((0.8, 0.2, 'a'), (0.2, 0.8, 'd'), (0.5, 0.7, 'd')):   # 차가 SIDE_MARGIN 0.2면 트인 쪽
            with self.subTest(key=key):
                rig = BaRig()
                log = dict(self.strafe_log(rig, left=left, right=right))
                self.assertEqual(set(log[1400]), RUN)
                self.assertEqual(log[1500], [('release', 'w'), ('release', 'shift'), ('hold', key)])
                self.assertEqual(log[2200], [('hold', key)])
                self.assertEqual(log[2300], [('release', key), ('hold', 'w'), ('hold', 'shift')])
                self.assertEqual(set(log[3700]), RUN)    # 옆걸음 끝에서 stall_rearm_ms 안
                self.assertIn(('hold', key), log[3800])
                rig.leaf.halt(rig.make_ctx())
                self.assertEqual(rig.kinds('breakaway_end')[-1]['strafes'], 2)
                rig.assert_no_fire(self)

    def test_unknown_or_close_sides_alternate_from_the_left(self):
        for left, right in ((None, None), (0.5, 0.5), (0.5, 0.65), (None, 0.9)):
            with self.subTest(left=left):
                log = dict(self.strafe_log(BaRig(), left=left, right=right))
                self.assertIn(('hold', 'a'), log[1500])
                self.assertIn(('hold', 'd'), log[3800])

    def test_no_strafe_without_a_long_enough_stall_or_the_keys(self):
        cases = {'short': ({}, {'ms': 900}), 'moving': ({}, {'flag': False}), 'unknown': ({}, {'ms': None}),
                 'no_keys': ({'drop': True}, {})}
        for name, (setup, kw) in cases.items():
            with self.subTest(name):
                rig = BaRig()
                if setup:
                    del rig.card._controls['left'], rig.card._controls['right']
                for _, sent in self.strafe_log(rig, 25, **kw):
                    self.assertEqual(set(sent), RUN)

    def test_end_conditions_apply_during_a_strafe(self):
        rig = BaRig()
        self.strafe_log(rig, 16)
        status, sent = rig.go(combat=False)
        self.assertIs(status, F)
        self.assertEqual(sent, [('release', 'a')])
        self.assertEqual(rig.kinds('breakaway_end')[-1], {'reason': 'combat_off', 'ms': 1700, 'strafes': 1})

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

    def make(self, retreats_used=False) -> BaRig:
        rig = BaRig(deaths=0, run_ms=2000)
        rig.card._mission['retreat']['relocate'] = dict(RELOCATE)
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


class WiringTest(unittest.TestCase):
    def test_cyberpunk_card_has_the_route_breakaway_branch_before_combat(self):
        card = GameCard.load(GAMES / 'cyberpunk2077' / 'gamecard.json')
        section = dict(card.mission()['retreat']['breakaway'])
        section.pop('note')
        self.assertEqual(section, {'near_m': 80, 'run_ms': 15000, 'max_per_combat': 2})   # deaths 없음: combat_death만
        children = mission_library(card)['task_mission']['children']
        by_name = {c['name']: c for c in children}
        self.assertEqual(by_name['mission_breakaway'],
                         guard('mission_breakaway', cond('breakaway_ready'), timeout(16000, act('combat_breakaway'))))
        order = [c['name'] for c in children]
        self.assertLess(order.index('mission_heal'), order.index('mission_breakaway'))
        self.assertLess(order.index('mission_breakaway'), order.index('mission_combat'))


if __name__ == '__main__':
    unittest.main()
