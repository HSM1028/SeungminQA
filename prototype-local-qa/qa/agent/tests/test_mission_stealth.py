"""mission_stealth 시험: 같은 목표에서 진 전투가 이어지면 다음 목숨부터 은신(StealthMode), 목숨마다 웅크리기 한 번
(crouch_due, tap_crouch), 은신 중 전투 밖 달리기 막기(StealthFilter). 카드·블랙보드·입력은 가짜다.
12-05 Head(H): 'Enter the mall.' 하역장 전투(32~35차 목숨 40개)를 웅크려 지나가 보는 시도. 키 근거는 HUD 'Crouch [C]'.
시험: python -m unittest agent.tests.test_mission_stealth"""
import unittest

from agent.contracts import Belief, Blackboard, EVENT_DATA, EVENT_KINDS, Intent
from agent.runtime.mission_breakaway import DeathStreak, death_streak_enabled
from agent.runtime.mission_stealth import (StealthFilter, StealthMode, blocked_keys, crouch_due, stealth_enabled,
                                           tap_crouch)
from agent.tests.test_mission_combat import MS, F, FakeCard, Rig

MALL = 'Enter the mall.'
ST = {'key': 'c', 'deaths': 2, 'tap_ms': 150, 'settle_ms': 1000, 'block': ['sprint']}


class TCard:
    def __init__(self, mission, controls=None) -> None:
        self._mission = mission
        self._controls = controls if controls is not None else {'sprint': {'key': 'shift'}}

    def mission(self):
        return self._mission

    def control(self, name):
        return self._controls.get(name)


class StealthRig:
    """DeathStreak(breakaway 절 없음) → StealthMode 순서로 돈다(agent._monitors와 같다)."""

    def __init__(self, **over) -> None:
        self.events = []
        self.bb = Blackboard()
        emit = lambda src, kind, data: self.events.append((src, kind, data))     # noqa: E731
        card = TCard({'retreat': {}, 'stealth': {**ST, **over}})
        self.d = DeathStreak(card, emit)
        self.s = StealthMode(card, emit)
        self.t = 0                                      # ms
        self.since = None
        self.objective = MALL
        self.oid = 'quest:1'

    def tick(self, cls='gameplay') -> None:
        self.t += 100
        now = self.t * MS
        self.bb.set('belief', Belief(cls, cls, 0, 1, 1.0))
        self.bb.set('combat_since_ns', self.since)
        self.bb.set('objective', {'id': self.oid, 'type': 'quest', 'text': self.objective, 't_ns': 0})
        snap = self.bb.snapshot()
        self.d.update(snap, now, self.bb)
        self.s.update(self.bb.snapshot(), now, self.bb)

    def wait(self, ms, cls='gameplay') -> None:
        for _ in range(ms // 100):
            self.tick(cls)

    def lose(self, fight_ms=9000, gap_ms=1500, dead_ms=2000) -> None:
        """32차 꼴: 전투 fight_ms → 꺼지고 gap_ms 뒤 사망(dead_ms) → gameplay 한 틱."""
        self.since = (self.t + 100) * MS
        self.wait(fight_ms)
        self.since = None
        self.wait(gap_ms)
        self.wait(dead_ms, cls='dead')
        self.tick()

    def flag(self) -> dict:
        return self.bb.get('stealth')

    def kinds(self, kind):
        return [d for s, k, d in self.events if k == kind]


class StealthModeTest(unittest.TestCase):
    def test_events_registered_and_enabled_only_with_a_key(self):
        for k in ('stealth_on', 'stealth_off', 'crouch_tap'):
            self.assertIn(k, EVENT_KINDS)
            self.assertIn(k, EVENT_DATA)
        self.assertTrue(stealth_enabled(TCard({'stealth': ST})))
        self.assertFalse(stealth_enabled(TCard({'stealth': {'deaths': 2}})))
        self.assertFalse(stealth_enabled(TCard({'retreat': {}})))
        self.assertFalse(stealth_enabled(TCard(None)))
        self.assertTrue(death_streak_enabled(TCard({'stealth': ST})))           # retreat 없이도 진 전투를 센다
        self.assertEqual(blocked_keys(TCard({'stealth': ST})), ['shift'])
        self.assertEqual(blocked_keys(TCard({'stealth': {'key': 'c'}})), ['shift'])     # 기본 ['sprint']
        self.assertEqual(blocked_keys(TCard({'stealth': ST}, controls={})), [])         # 카드에 없는 조작은 건너뛴다

    def test_second_lost_combat_turns_it_on_for_the_next_life(self):
        rig = StealthRig()
        rig.wait(30_000)
        rig.lose()
        self.assertFalse(rig.flag()['active'])
        rig.wait(40_000)
        rig.since = (rig.t + 100) * MS
        rig.wait(9000)
        rig.since = None
        rig.wait(1500)
        rig.tick('dead')                                # 두 번째 사망 틱
        self.assertEqual(rig.kinds('stealth_on'), [{'deaths': 2, 'objective': MALL}])
        self.assertEqual((rig.flag()['active'], rig.flag()['life'], rig.flag()['ready']), (True, 0, False))
        rig.wait(2000, cls='dead')
        rig.tick()                                      # 다음 목숨의 첫 gameplay
        self.assertEqual((rig.flag()['life'], rig.flag()['ready']), (1, False))
        rig.wait(800)
        self.assertFalse(rig.flag()['ready'])           # settle_ms(1000) 전
        rig.wait(200)
        self.assertTrue(rig.flag()['ready'])

    def test_one_death_or_a_won_combat_between_deaths_keeps_it_off(self):
        rig = StealthRig()
        rig.lose()
        rig.since = (rig.t + 100) * MS                  # 이긴 전투: 끝나고 15초 넘게 산다
        rig.wait(5000)
        rig.since = None
        rig.wait(20_000)
        rig.lose()
        self.assertFalse(rig.flag()['active'])
        self.assertEqual(rig.kinds('stealth_on'), [])

    def test_stays_on_after_a_won_combat_and_quiet_time(self):
        rig = StealthRig()
        rig.lose()
        rig.lose()
        self.assertTrue(rig.flag()['active'])
        rig.since = (rig.t + 100) * MS
        rig.wait(5000)
        rig.since = None
        rig.wait(130_000)                               # DeathStreak 연속 수는 이긴 전투·quiet로 0이 된다
        self.assertEqual(rig.bb.get('breakaway')['deaths'], 0)
        self.assertTrue(rig.flag()['active'])
        self.assertEqual(rig.kinds('stealth_off'), [])

    def test_objective_change_turns_it_off_same_id_text_fix_does_not(self):
        rig = StealthRig()
        rig.lose()
        rig.lose()
        rig.objective = 'Enter the mall'                # 잘린 읽기를 고친 같은 목표(id 같음)
        rig.wait(1000)
        self.assertTrue(rig.flag()['active'])
        rig.oid, rig.objective = 'quest:2', 'Find Jotaro.'
        rig.tick()
        self.assertFalse(rig.flag()['active'])
        self.assertEqual(rig.kinds('stealth_off'), [{'reason': 'objective', 'lives': 1}])
        self.assertEqual(rig.flag()['life'], 0)

    def test_second_episode_starts_at_life_one_with_a_new_episode_number(self):
        rig = StealthRig()
        rig.lose()
        rig.lose()
        self.assertEqual((rig.flag()['episode'], rig.flag()['life']), (1, 1))
        rig.oid, rig.objective = 'quest:2', 'Find Jotaro.'
        rig.lose()
        rig.lose()
        self.assertEqual((rig.flag()['episode'], rig.flag()['life']), (2, 1))

    def test_each_death_opens_a_new_life_and_menus_do_not(self):
        rig = StealthRig()
        rig.lose()
        rig.lose()                                      # 끝에 gameplay 한 틱: 목숨 1
        self.assertEqual(rig.flag()['life'], 1)
        rig.wait(3000)
        rig.wait(2000, cls='menu')                      # 일시정지: 같은 목숨, ready는 다시 settle_ms를 기다린다
        rig.tick()
        self.assertEqual((rig.flag()['life'], rig.flag()['ready']), (1, False))
        rig.wait(1000)
        self.assertTrue(rig.flag()['ready'])
        rig.lose()                                      # 은신 중에 또 죽었다
        self.assertEqual(rig.flag()['life'], 2)
        self.assertEqual(len(rig.kinds('stealth_on')), 1)
        self.assertEqual(rig.s.stats(), {'ons': 1, 'offs': {}, 'active': True, 'lives': 2})


class SCard(FakeCard):
    def __init__(self, stealth=True, **kw) -> None:
        super().__init__(**kw)
        if stealth:
            self._mission['stealth'] = dict(ST)
        self._controls['sprint'] = {'key': 'shift'}


def crouch_rig(active=True, ready=True, life=1, card=None) -> Rig:
    rig = Rig(card or SCard())
    rig.bb.set('stealth', {'active': active, 'episode': 1, 'life': life, 'ready': ready, 'objective': MALL,
                           'life_since_ns': 0})
    rig.bb.set('combat_since_ns', None)
    rig.observe(dt_ms=1500, combat=False, enemy_seen=False)
    return rig


class CrouchLeafTest(unittest.TestCase):
    def test_due_only_when_active_ready_untapped_out_of_combat_in_fresh_gameplay(self):
        self.assertTrue(crouch_due(crouch_rig().make_ctx()))
        for name, rig in (('inactive', crouch_rig(active=False)), ('not ready', crouch_rig(ready=False)),
                          ('no section', crouch_rig(card=SCard(stealth=False)))):
            with self.subTest(name):
                self.assertFalse(crouch_due(rig.make_ctx()))
        rig = crouch_rig()
        rig.observe(combat=True)
        self.assertFalse(crouch_due(rig.make_ctx()))
        rig = crouch_rig()
        rig.bb.set('combat_since_ns', 5 * MS)
        self.assertFalse(crouch_due(rig.make_ctx()))
        rig = crouch_rig()
        rig.set_class('menu')
        self.assertFalse(crouch_due(rig.make_ctx()))
        rig = crouch_rig()
        rig.bb.set('frame_age_ms', 500)
        self.assertFalse(crouch_due(rig.make_ctx()))

    def test_releases_sprint_then_taps_once_per_life(self):
        rig = crouch_rig()
        self.assertIs(tap_crouch(rig.make_ctx()), F)    # 곁가지: 늘 FAILURE
        self.assertEqual([(i.kind, i.key, i.ms, i.tag) for i in rig.sent],
                         [('release', 'shift', 0, 'stealth'), ('tap', 'c', 150, 'crouch')])
        self.assertEqual([d for s, k, d in rig.events if k == 'crouch_tap'],
                         [{'life': 1, 'ms': 1500, 'objective': MALL}])
        rig.sent.clear()
        rig.observe(combat=False, enemy_seen=False)
        self.assertFalse(crouch_due(rig.make_ctx()))
        self.assertIs(tap_crouch(rig.make_ctx()), F)
        self.assertEqual(rig.sent, [])                  # 같은 목숨에서 두 번 누르지 않는다
        rig.bb.set('stealth', dict(rig.bb.get('stealth'), life=2))
        tap_crouch(rig.make_ctx())
        self.assertEqual([i.key for i in rig.sent if i.kind == 'tap'], ['c'])
        rig.sent.clear()
        rig.bb.set('stealth', dict(rig.bb.get('stealth'), episode=2, life=1))   # 다시 켜진 은신의 첫 목숨(12-05 reviewer P1)
        tap_crouch(rig.make_ctx())
        self.assertEqual([i.key for i in rig.sent if i.kind == 'tap'], ['c'])

    def test_refused_tap_is_not_retried_in_that_life(self):
        rig = crouch_rig()
        rig.refuse = {'tap'}
        self.assertIs(tap_crouch(rig.make_ctx()), F)
        self.assertEqual([d for s, k, d in rig.events if k == 'crouch_tap'], [])
        rig.sent.clear()
        tap_crouch(rig.make_ctx())
        self.assertEqual(rig.sent, [])


class Inner:
    def __init__(self) -> None:
        self.sent = []
        self.last_look_ns = 7

    def send(self, intent) -> bool:
        self.sent.append(intent)
        return True


class StealthFilterTest(unittest.TestCase):
    def rig(self, active=True, combat=None):
        bb = Blackboard()
        bb.set('stealth', {'active': active})
        bb.set('combat_since_ns', combat)
        inner = Inner()
        return StealthFilter(inner, bb, ['shift']), inner, bb

    def test_drops_sprint_presses_out_of_combat_while_stealthy(self):
        f, inner, _ = self.rig()
        self.assertTrue(f.send(Intent('hold', key='shift', ms=300, tag='sprint')))   # 받아들인 것으로 돌려준다
        self.assertTrue(f.send(Intent('tap', key='shift', ms=100)))
        self.assertTrue(f.send(Intent('hold', key='w', ms=300, tag='route')))
        self.assertTrue(f.send(Intent('release', key='shift', tag='sprint')))
        self.assertEqual([(i.kind, i.key) for i in inner.sent], [('hold', 'w'), ('release', 'shift')])
        self.assertEqual(f.dropped, 2)
        self.assertEqual(f.last_look_ns, 7)             # 나머지 속성은 안쪽 것

    def test_passes_in_combat_or_when_not_stealthy(self):
        for active, combat in ((True, 5 * MS), (False, None)):
            with self.subTest(active=active, combat=combat):
                f, inner, _ = self.rig(active, combat)
                f.send(Intent('hold', key='shift', ms=300, tag='retreat'))
                self.assertEqual([i.key for i in inner.sent], ['shift'])
                self.assertEqual(f.dropped, 0)


if __name__ == '__main__':
    unittest.main()
