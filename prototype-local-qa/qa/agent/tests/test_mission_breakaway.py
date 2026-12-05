"""mission_breakaway 시험: 같은 목표에서 전투 뒤 사망이 이어지면 빠져나가기를 켜는 감시자(DeathStreak)와
빠져나가기 잎(breakaway_ready, CombatBreakaway). 카드·블랙보드·입력은 가짜다.
12-05 Head(G): 32차 20261205-103036은 목표 'Enter the mall.' 하나에서 25번 죽었다(combat_end가 사망보다 1.3~1.7초 앞섰고,
사망 뒤 다음 전투까지 45~90초). 시험: python -m unittest agent.tests.test_mission_breakaway"""
import unittest

from agent.contracts import Belief, Blackboard, EVENT_DATA, EVENT_KINDS
from agent.runtime.leaves import look_units
from agent.runtime.mission_breakaway import (CombatBreakaway, DeathStreak, breakaway_enabled, breakaway_ms,
                                             breakaway_ready)
from agent.tests.test_mission_retreat import RCard, RetreatRig
from agent.tests.test_mission_combat import MS, F, R, S

MALL = 'Enter the mall.'
BA = {'deaths': 2, 'run_ms': 10000, 'reset_ms': 120000, 'death_ms': 15000}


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
        self.assertEqual(breakaway_ms({'breakaway': BA}), 11000)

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
        self.assertEqual(rig.bb.get('breakaway'), {'active': False, 'deaths': 0, 'objective': 'Find a way into the mall.'})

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

    def test_without_the_breakaway_section_deaths_are_reported_but_never_switch_on(self):
        # 12-05 Head: 사이버펑크 카드에서 절을 뺐어도 combat_death는 나와야 한다(main-detect가 쓴다)
        from agent.runtime.mission_breakaway import death_streak_enabled
        self.assertTrue(death_streak_enabled(TCard({'retreat': {}})))
        self.assertFalse(death_streak_enabled(TCard({'combat': {}})))
        self.assertFalse(death_streak_enabled(TCard(None)))
        rig = StreakRig()
        rig.d = DeathStreak(TCard({'retreat': {}}), lambda src, kind, data: rig.events.append((src, kind, data)))
        for _ in range(3):
            rig.lose()
            rig.wait(40_000)
        self.assertEqual([d['n'] for d in rig.kinds('combat_death')], [1, 2, 3])
        self.assertEqual(rig.kinds('breakaway_on'), [])
        self.assertFalse(rig.active())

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


def ba_rig(active=True, **over) -> RetreatRig:
    card = RCard()
    card._mission['retreat']['breakaway'] = {**BA, **over}
    rig = RetreatRig(card)
    rig.leaf = CombatBreakaway()
    rig.bb.set('breakaway', {'active': active, 'deaths': 2, 'objective': MALL})
    return rig


class BreakawayLeafTest(unittest.TestCase):
    def test_ready_only_when_active_in_combat_once_per_combat(self):
        rig = ba_rig(active=False)
        rig.observe(enemy_seen=True)
        self.assertFalse(breakaway_ready(rig.make_ctx()))
        rig = ba_rig()
        rig.observe(enemy_seen=True)                     # 해골이 보여도 빠져나간다
        self.assertTrue(breakaway_ready(rig.make_ctx()))
        rig.observe(combat=False)
        self.assertFalse(breakaway_ready(rig.make_ctx()))
        rig.set_class('menu')
        rig.observe()
        self.assertFalse(breakaway_ready(rig.make_ctx()))
        rig = ba_rig()
        rig.observe()
        rig.begin()
        self.assertTrue(breakaway_ready(rig.make_ctx()))  # 도는 중
        rig.leaf.halt(rig.make_ctx())
        self.assertFalse(breakaway_ready(rig.make_ctx()))  # 이 전투에서는 다시 하지 않는다
        rig.bb.set('combat_since_ns', 99 * MS)           # 다음 전투
        self.assertTrue(breakaway_ready(rig.make_ctx()))

    def test_needs_the_section(self):
        rig = RetreatRig()
        rig.bb.set('breakaway', {'active': True})
        rig.observe()
        self.assertFalse(breakaway_ready(rig.make_ctx()))

    def test_turn_once_then_run_ten_seconds_without_turning_back(self):
        rig = ba_rig()
        rig.observe(enemy_seen=True)
        rig.begin()
        self.assertEqual(rig.kinds('breakaway_start'), [{'n': 1}])
        ticks = []
        for _ in range(200):
            rig.sent = []
            status = rig.leaf.tick(rig.make_ctx())
            ticks.append((status, list(rig.sent)))
            if status is not R:
                break
            rig.observe(enemy_seen=True)
        self.assertIs(ticks[-1][0], S)
        moves = [i for _, sent in ticks for i in sent if i.kind == 'move']
        self.assertEqual(sum(i.dx for i in moves), look_units(rig.card, 180))   # 한 번만 돈다
        held = [{i.key for i in sent if i.kind == 'hold'} for _, sent in ticks]
        self.assertEqual(sum(1 for h in held if h == {'w', 'shift'}), 99)       # 10초 forward + sprint(돈 틱 다음부터, 임대가 10초까지 덮는다)
        self.assertEqual({(i.kind, i.key) for i in ticks[-1][1]}, {('release', 'w'), ('release', 'shift')})
        self.assertEqual(rig.kinds('breakaway_end'), [{'reason': 'done', 'ms': 10000}])
        self.assertNotIn('tap', [i.kind for i in rig.all_sent])                 # 쏘지 않는다

    def test_no_retreat_toward_the_enemies_after_the_breakaway_in_that_combat(self):
        # 12-05 reviewer: 끝난 뒤 적이 등 뒤라 해골이 안 보여 물러나기가 180도 돌아 적 쪽으로 달리던 것을 막는다
        from agent.runtime.mission_retreat import combat_on, retreat_ready
        rig = ba_rig()
        rig.observe(enemy_seen=False)
        self.assertTrue(retreat_ready(rig.make_ctx()))   # 빠져나가기 전에는 물러나기 조건이 참이다(분기 순서가 앞선다)
        rig.begin()
        rig.leaf.halt(rig.make_ctx())
        ctx = rig.make_ctx()
        self.assertFalse(retreat_ready(ctx))
        self.assertTrue(combat_on(ctx))                  # 제자리 서기
        rig.bb.set('combat_since_ns', 99 * MS)           # 다음 전투는 다시 빠져나간다
        self.assertTrue(breakaway_ready(rig.make_ctx()))

    def test_refused_input_ends_and_releases(self):
        rig = ba_rig()
        rig.observe()
        rig.begin()
        rig.leaf.tick(rig.make_ctx())                    # 돌기
        rig.refuse = {'hold'}
        self.assertIs(rig.leaf.tick(rig.make_ctx()), F)
        self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], 'refused')
        self.assertFalse(breakaway_ready(rig.make_ctx()))

    def test_combat_off_and_halt_end_and_release(self):
        rig = ba_rig()
        rig.observe()
        rig.begin()
        rig.leaf.tick(rig.make_ctx())
        rig.observe(combat=False)
        rig.sent = []
        self.assertIs(rig.leaf.tick(rig.make_ctx()), F)
        self.assertEqual({(i.kind, i.key) for i in rig.sent}, {('release', 'w'), ('release', 'shift')})
        self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], 'combat_off')
        rig = ba_rig()
        rig.observe()
        rig.begin()
        rig.leaf.halt(rig.make_ctx())
        self.assertEqual(rig.kinds('breakaway_end')[-1]['reason'], 'halted')


if __name__ == '__main__':
    unittest.main()
