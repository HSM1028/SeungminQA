"""mission_stealth 시험: 같은 목표에서 진 전투가 이어지면 다음 목숨부터 은신(StealthMode), 목숨마다 웅크리기 한 번
(crouch_due, tap_crouch), 은신 중 전투 밖 달리기 막기(StealthFilter). 카드·블랙보드·입력은 가짜다.
12-05 Head(H): 'Enter the mall.' 하역장 전투(32~35차 목숨 40개)를 웅크려 지나가 보는 시도. 키 근거는 HUD 'Crouch [C]'.
12-05 Head(H 뒤): deaths 0(첫 목숨부터), 확정 자세(신호 stance)로 첫 탭 건너뛰기와 서기 3초 뒤 복구 탭(쿨다운 10초, 목숨당 5번).
시험: python -m unittest agent.tests.test_mission_stealth"""
import unittest

from agent.bt import TickContext
from agent.contracts import Belief, Blackboard, EVENT_DATA, EVENT_KINDS, Intent, Observation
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
        self.card = card
        self.sent = []
        self.d = DeathStreak(card, emit)
        self.s = StealthMode(card, emit)
        self.t = 0                                      # ms
        self.since = None
        self.objective = MALL
        self.oid = 'quest:1'
        self.stance = None                              # 확정 자세 신호
        self.combat_sig = False

    def tick(self, cls='gameplay') -> None:
        self.t += 100
        now = self.t * MS
        self.bb.set('belief', Belief(cls, cls, 0, 1, 1.0))
        self.bb.set('obs', Observation(now, self.t // 100, cls, 1.0, {'combat': self.combat_sig, 'stance': self.stance}))
        self.bb.set('combat_since_ns', self.since)
        self.bb.set('objective', {'id': self.oid, 'type': 'quest', 'text': self.objective, 't_ns': 0})
        snap = self.bb.snapshot()
        self.d.update(snap, now, self.bb)
        self.s.update(self.bb.snapshot(), now, self.bb)

    def wait(self, ms, cls='gameplay') -> None:
        for _ in range(ms // 100):
            self.tick(cls)

    def send(self, intent) -> bool:
        self.sent.append(intent)
        return True

    def leaf(self) -> None:
        """감시 뒤 같은 틱에 웅크리기 곁가지를 돌린다(mission_crouch)."""
        self.bb.set('frame_age_ms', 0)
        ctx = TickContext(bb=self.bb, snap=self.bb.snapshot(), now_ns=self.t * MS, actuator=self,
                          emit=lambda src, kind, data: self.events.append((src, kind, dict(data))), services={'card': self.card})
        if crouch_due(ctx):
            tap_crouch(ctx)

    def run(self, ms, cls='gameplay') -> None:
        for _ in range(ms // 100):
            self.tick(cls)
            self.leaf()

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
        for k in ('stealth_on', 'stealth_off', 'crouch_tap', 'crouch_skip'):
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

    def test_deaths_zero_is_on_from_the_first_life_and_objective_changes_keep_it(self):
        rig = StealthRig(deaths=0)
        rig.wait(1000, cls='loading')                   # 실행 시작의 로딩: 아직 목숨이 아니다
        self.assertEqual(rig.kinds('stealth_on'), [{'deaths': 0, 'objective': MALL}])
        self.assertEqual((rig.flag()['active'], rig.flag()['life']), (True, 0))
        rig.wait(1100)                                  # 첫 gameplay 틱부터 settle_ms
        self.assertEqual((rig.flag()['life'], rig.flag()['ready']), (1, True))
        rig.oid, rig.objective = 'quest:2', 'Find Jotaro.'
        rig.wait(1000)
        self.assertEqual((rig.flag()['active'], rig.flag()['episode'], rig.flag()['life']), (True, 1, 1))
        self.assertEqual(rig.kinds('stealth_off'), [])
        rig.lose()
        self.assertEqual(rig.flag()['life'], 2)
        self.assertEqual(len(rig.kinds('stealth_on')), 1)

    def test_monitor_and_leaf_together_first_tap_cooldown_then_restore(self):
        rig = StealthRig(deaths=0)
        rig.stance = 'stand'
        rig.run(1100)                                   # settle_ms 뒤 첫 탭
        self.assertEqual([d['reason'] for d in rig.kinds('crouch_tap')], ['first'])
        rig.run(9900)                                   # 1.1초 첫 탭이 안 먹어 계속 서 있다: 3초는 넘었지만 쿨다운 10초 안
        self.assertEqual(len(rig.kinds('crouch_tap')), 1)
        rig.run(100)                                    # 11.1초: 첫 탭에서 10초
        self.assertEqual([d['reason'] for d in rig.kinds('crouch_tap')], ['first', 'restore'])
        rig.stance = 'crouch'                           # 이번엔 먹었다
        rig.run(20_000)
        rig.stance = 'stand'                            # 점프 깜빡임 0.6초
        rig.run(600)
        rig.stance = 'crouch'
        rig.run(20_000)
        self.assertEqual(len(rig.kinds('crouch_tap')), 2)
        self.assertEqual([i.key for i in rig.sent if i.kind == 'tap'], ['c', 'c'])

    def test_stand_since_tracks_confirmed_stand_out_of_combat_in_gameplay(self):
        rig = StealthRig(deaths=0)
        rig.wait(2000)
        self.assertIsNone(rig.flag()['stand_since_ns'])
        rig.stance = 'stand'
        rig.tick()
        start = rig.t * MS
        rig.wait(2000)
        self.assertEqual((rig.flag()['stance'], rig.flag()['stand_since_ns']), ('stand', start))
        for name, change in (('crouch', lambda r: setattr(r, 'stance', 'crouch')), ('unread', lambda r: setattr(r, 'stance', None)),
                             ('combat signal', lambda r: setattr(r, 'combat_sig', True)),
                             ('combat since', lambda r: setattr(r, 'since', r.t * MS)), ('menu', None)):
            with self.subTest(name):
                rig.stance, rig.combat_sig, rig.since = 'stand', False, None
                rig.tick()
                self.assertIsNotNone(rig.flag()['stand_since_ns'])
                if change is None:
                    rig.tick('menu')
                else:
                    change(rig)
                    rig.tick()
                self.assertIsNone(rig.flag()['stand_since_ns'])


class SCard(FakeCard):
    def __init__(self, stealth=True, **kw) -> None:
        super().__init__(**kw)
        if stealth:
            self._mission['stealth'] = dict(ST)
        self._controls['sprint'] = {'key': 'shift'}


def crouch_rig(active=True, ready=True, life=1, card=None, stance=None) -> Rig:
    rig = Rig(card or SCard())
    rig.bb.set('stealth', {'active': active, 'episode': 1, 'life': life, 'ready': ready, 'objective': MALL,
                           'life_since_ns': 0, 'stance': stance, 'stand_since_ns': None})
    rig.bb.set('combat_since_ns', None)
    rig.observe(dt_ms=1500, combat=False, enemy_seen=False)
    return rig


def restore_rig(stance='stand', stand_ms=3000, taps=1, last_ago_ms=20_000) -> Rig:
    """첫 탭을 마친 목숨, 지금 30초. 확정 자세 stance가 stand_ms 이어졌고 앞 탭은 last_ago_ms 전이다."""
    rig = crouch_rig()
    rig.observe(dt_ms=28_500, combat=False, enemy_seen=False)
    now = int(rig.t_ms * MS)
    rig.bb.set('stealth', dict(rig.bb.get('stealth'), stance=stance,
                               stand_since_ns=now - stand_ms * MS if stance == 'stand' else None))
    rig.bb.set('stealth_crouch', {'episode': 1, 'life': 1, 'taps': taps, 'last_ns': now - last_ago_ms * MS})
    return rig


def taps(rig) -> list:
    return [i.key for i in rig.sent if i.kind == 'tap']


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
                         [{'life': 1, 'ms': 1500, 'objective': MALL, 'reason': 'first', 'stance': None}])
        rig.sent.clear()
        rig.observe(combat=False, enemy_seen=False)
        self.assertFalse(crouch_due(rig.make_ctx()))
        self.assertIs(tap_crouch(rig.make_ctx()), F)
        self.assertEqual(rig.sent, [])                  # 자세를 못 읽으면 같은 목숨에서 두 번 누르지 않는다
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
        self.assertEqual(rig.bb.get('stealth_crouch')['taps'], 1)               # 거절돼도 그 차례는 쓴다
        self.assertNotIn('sent_ns', rig.bb.get('stealth_crouch'))               # 받아들여진 탭만 남긴다(mission_crouch가 읽는다)

    def test_first_tap_is_skipped_when_already_crouched_and_made_when_standing(self):
        rig = crouch_rig(stance='crouch')
        self.assertIs(tap_crouch(rig.make_ctx()), F)
        self.assertEqual(rig.sent, [])                  # 누르면 일어선다
        self.assertEqual([d for s, k, d in rig.events if k == 'crouch_skip'], [{'life': 1, 'stance': 'crouch'}])
        self.assertEqual(rig.bb.get('stealth_crouch'), {'episode': 1, 'life': 1, 'taps': 0, 'last_ns': None})
        self.assertFalse(crouch_due(rig.make_ctx()))
        rig = crouch_rig(stance='stand')
        tap_crouch(rig.make_ctx())
        self.assertEqual(taps(rig), ['c'])
        self.assertEqual([d['reason'] for s, k, d in rig.events if k == 'crouch_tap'], ['first'])

    def test_stand_for_restore_ms_taps_again(self):
        rig = restore_rig()
        self.assertTrue(crouch_due(rig.make_ctx()))
        self.assertIs(tap_crouch(rig.make_ctx()), F)
        self.assertEqual([(i.kind, i.key) for i in rig.sent], [('release', 'shift'), ('tap', 'c')])
        self.assertEqual([d for s, k, d in rig.events if k == 'crouch_tap'],
                         [{'life': 1, 'ms': 30_000, 'objective': MALL, 'reason': 'restore', 'stance': 'stand'}])
        self.assertEqual(rig.bb.get('stealth_crouch'),
                         {'episode': 1, 'life': 1, 'taps': 2, 'last_ns': 30_000 * MS, 'sent_ns': 30_000 * MS})
        self.assertFalse(crouch_due(rig.make_ctx()))     # 바로 다음 틱은 쿨다운

    def test_no_restore_tap_when_crouched_unread_short_stand_cooldown_cap_or_combat(self):
        cases = {'crouch': restore_rig(stance='crouch'), 'unread': restore_rig(stance=None),
                 'stand 2.9 s': restore_rig(stand_ms=2900), 'cooldown': restore_rig(last_ago_ms=9000),
                 'cap 5': restore_rig(taps=5)}
        rig = restore_rig()
        rig.observe(dt_ms=0, combat=True)
        cases['combat signal'] = rig
        rig = restore_rig()
        rig.bb.set('combat_since_ns', 29_000 * MS)
        cases['combat since'] = rig
        for name, rig in cases.items():
            with self.subTest(name):
                self.assertFalse(crouch_due(rig.make_ctx()))
                tap_crouch(rig.make_ctx())
                self.assertEqual(rig.sent, [])
        rig = restore_rig(taps=4)
        tap_crouch(rig.make_ctx())
        self.assertEqual(taps(rig), ['c'])              # 다섯 번째까지는 누른다

    def test_combat_blocks_the_first_tap_too(self):
        rig = crouch_rig(stance='stand')
        rig.observe(dt_ms=0, combat=True)
        tap_crouch(rig.make_ctx())
        self.assertEqual(rig.sent, [])
        self.assertIsNone(rig.bb.get('stealth_crouch'))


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
