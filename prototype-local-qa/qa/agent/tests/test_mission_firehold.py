"""mission_firehold 시험(12-06 Head U10): 전투 연사(발사 키를 짧게 누르고 있기)의 시작 문, 놓기, gap, 교전 잎·조준선 빨강 발사, 카드·트리와
입력 감시기(input_watchdog.Watch). 카드·입력·사건 전달은 가짜고 MissionMonitor는 진짜다.
시험: python -m unittest agent.tests.test_mission_firehold"""
import json
import unittest

from agent.bt import TickContext
from agent.bt.registry import Registry
from agent.contracts import CARD_KEYS, EVENT_DATA, EVENT_KINDS, Intent
from agent.runtime import trees
from agent.runtime.mission_combat import EngageChevron, fire_reticle_red, register_combat_leaves
from agent.runtime.mission_firehold import fire_hold_clause, fire_hold_enabled, fire_hold_guard, pressing
from agent.runtime.mission_monitor import MissionMonitor
from agent.runtime.mission_retreat import draw_weapon
from agent.runtime.mission_trees import mission_library
from agent.spikes.input_watchdog import Watch
from agent.tests.test_combat_card import ENEMY_XH, combat_card
from agent.tests.test_mission_combat import CHEV, FIRE, GAMES, MISSING, MS, F, R, S, FakeCard, Rig
from agent.world.gamecard import GameCard, validate_card

HOLD = {'ms': 270, 'gap_ms': 150}
HOLD_I = ('hold', FIRE, 270, 'fire')
REL = ('release', FIRE, 0, 'fire')
TAP = ('tap', FIRE, 80, 'fire')
CARD = GAMES / 'cyberpunk2077' / 'gamecard.json'


def hold_card(fire_hold=HOLD, **over) -> FakeCard:
    extra = {} if fire_hold is None else {'fire_hold': dict(fire_hold)}
    return FakeCard(reticle_red={}, **{'engage_ms': 6000, **extra, **over})


def retreat_card() -> FakeCard:
    card = hold_card()
    card._mission['retreat'] = {'hold_max_ms': 45000}
    return card


def desc(sent) -> list:
    return [(i.kind, i.key, i.ms, i.tag) for i in sent if i.kind != 'move']


class HoldRig(Rig):
    """받아들여진 의도, 기한에 놓이는 input_sent, MissionMonitor·잎의 사건, belief_change를 입력 감시기에 넣는다."""

    def __init__(self, card=None) -> None:
        super().__init__(card or hold_card())
        self.dog, self.violations, self.state_name = Watch(), [], 'unknown'
        self.until: dict = {}                              # key -> 구동기가 스스로 놓는 시각(ns)
        self.holds: list = []                              # (보낸 ms 시각, hold ms)
        self.mon = MissionMonitor(self.card, self._event)
        self.believe('gameplay')

    def _feed(self, kind, data, t_ns=None) -> None:
        why = self.dog.feed({'t_ns': int(self.t_ms * MS) if t_ns is None else t_ns, 'kind': kind, 'data': dict(data)})
        if why:
            self.violations.append(why)

    def _event(self, src, kind, data) -> None:
        self.events.append((src, kind, dict(data)))
        self._feed(kind, data)

    def _input(self, key, down, t_ns) -> None:
        self._feed('input_sent', {'key': key, 'down': down, 'tag': 'fire'}, t_ns)

    def make_ctx(self) -> TickContext:
        return TickContext(bb=self.bb, snap=self.bb.snapshot(), now_ns=int(self.t_ms * MS), actuator=self,
                           emit=self._event, services={'card': self.card})

    def believe(self, name) -> None:
        self.set_class({'death': 'dead'}.get(name, name))
        self._feed('belief_change', {'from': self.state_name, 'to': name})
        self.state_name = name

    def held(self, now_ns) -> set:
        return {k for k, until in self.until.items() if until > now_ns}

    def advance(self, dt_ms) -> None:
        super().advance(dt_ms)
        for key, until in list(self.until.items()):
            if until <= int(self.t_ms * MS):
                del self.until[key]
                self._input(key, False, until)

    def send(self, intent) -> bool:
        if not super().send(intent):
            return False
        now = int(self.t_ms * MS)
        data = {'kind': intent.kind, 'key': intent.key, 'ms': intent.ms, 'tag': intent.tag}
        if intent.kind in ('tap', 'hold'):
            fresh = intent.key not in self.held(now)
            self.until[intent.key] = now + intent.ms * MS
            if intent.kind == 'hold':
                self.holds.append((self.t_ms, intent.ms))
            if fresh:
                self._feed('intent', data)
                self._input(intent.key, True, now)
        elif intent.kind == 'release' and intent.key in self.until:
            del self.until[intent.key]
            self._feed('intent', data)
            self._input(intent.key, False, now)
        return True

    def see(self, dt_ms=100, reticle='red', **sig) -> None:
        self.observe(dt_ms, reticle_state=reticle, **sig)
        self.mon.update(self.bb.snapshot(), int(self.t_ms * MS), self.bb)

    def guard(self) -> list:
        self.sent.clear()
        assert fire_hold_guard(self.make_ctx()) is F        # 늘 FAILURE(곁가지)
        return desc(self.sent)

    def red(self):
        self.sent.clear()
        status = fire_reticle_red(self.make_ctx())
        return status, desc(self.sent)

    def act(self):
        status, sent = self.tick()
        return status, desc(sent)

    def start_reticle(self) -> 'HoldRig':
        """빨강 두 관측 뒤 100 ms에 조준선 빨강 발사가 누름을 시작한다(해골 없음)."""
        self.see(0, enemy_seen=False)
        self.see(enemy_seen=False)
        assert self.red() == (S, [HOLD_I])
        return self

    def start_engage(self) -> 'HoldRig':
        """정면 해골과 빨강 두 관측 뒤 100 ms에 교전 잎이 누름을 시작한다."""
        self.see(0)
        self.see()
        self.begin()
        assert self.act() == (R, [HOLD_I])
        return self

    def reasons(self) -> list:
        return [d for s, k, d in self.events if k == 'fire_hold']


class ClauseTest(unittest.TestCase):
    def test_values_and_fallbacks(self):
        for section in (None, {}, {'fire_hold': None}, {'fire_hold': 300}, {'fire_hold': True}):
            with self.subTest(section=section):
                self.assertIsNone(fire_hold_clause(section))
        self.assertEqual(fire_hold_clause({'fire_hold': {}}), HOLD)
        for ms, want in ((100, 100), (280, 280), (99, 270), (281, 270), (6000, 270), ('200', 270), (True, 270), (None, 270)):
            with self.subTest(ms=ms):
                self.assertEqual(fire_hold_clause({'fire_hold': {'ms': ms}})['ms'], want)
        for gap, want in ((1, 1), (400, 400), (0, 150), (-5, 150), ('9', 150), (True, 150)):
            with self.subTest(gap=gap):
                self.assertEqual(fire_hold_clause({'fire_hold': {'gap_ms': gap}})['gap_ms'], want)

    def test_card_validation(self):
        for clause in ({}, {'ms': 100}, {'ms': 280, 'gap_ms': 1, 'note': '근거'}, None):
            with self.subTest(clause=clause):
                self.assertEqual(validate_card(combat_card({'fire_hold': clause}, ENEMY_XH)), [])
        for clause, text in ((3, 'combat.fire_hold: 객체여야 함'), ({'ms': 99}, 'combat.fire_hold.ms'), ({'ms': 281}, 'combat.fire_hold.ms'),
                             ({'ms': '300'}, 'combat.fire_hold.ms'), ({'gap_ms': 0}, 'combat.fire_hold.gap_ms')):
            with self.subTest(clause=clause):
                problems = validate_card(combat_card({'fire_hold': clause}, ENEMY_XH))
                self.assertTrue(any(text in p for p in problems), problems)

    def test_event_and_card_key_registered(self):
        self.assertIn('fire_hold', EVENT_KINDS)             # 등록되지 않은 사건은 타임라인이 버린다
        self.assertEqual(EVENT_DATA['fire_hold'], 'ms, reason')
        self.assertIn('mission.combat.fire_hold', CARD_KEYS)


class TreeTest(unittest.TestCase):
    def test_registered_through_the_combat_chain(self):
        registry = Registry()
        register_combat_leaves(registry)
        self.assertIsNotNone(registry.get_condition('fire_hold_enabled'))
        self.assertTrue(registry.get_action('fire_hold_guard').instant)

    def test_the_cyberpunk_card_puts_the_guard_first_and_only_with_the_clause(self):
        data = json.loads(CARD.read_text(encoding='utf-8'))
        clause = data['mission']['combat']['fire_hold']
        self.assertEqual((clause['ms'], clause['gap_ms']), (270, 150))
        self.assertIn('U10', clause['note'])
        self.assertEqual(validate_card(data), [])
        children = mission_library(GameCard.from_dict(data))['task_mission']['children']
        self.assertEqual(children[0], trees.guard('mission_fire_hold', trees.cond('fire_hold_enabled'), trees.act('fire_hold_guard')))
        del data['mission']['combat']['fire_hold']
        self.assertEqual(mission_library(GameCard.from_dict(data))['task_mission']['children'], children[1:])

    def test_without_the_clause_the_old_taps_stay(self):
        rig = HoldRig(hold_card(None))
        self.assertFalse(fire_hold_enabled(rig.make_ctx()))
        rig.see(0, enemy_seen=False)
        rig.see(enemy_seen=False)
        self.assertEqual(rig.red(), (S, [TAP]))
        rig = HoldRig(hold_card(None))
        rig.see(0)
        rig.see()
        rig.begin()
        self.assertEqual(rig.act(), (R, [TAP]))
        rig.see(300)
        self.assertEqual(rig.act(), (R, [TAP]))
        self.assertIsNone(rig.bb.get('fire_hold'))
        self.assertEqual(rig.violations, [])


class StartGateTest(unittest.TestCase):
    CLOSED = {'combat_off': {'sig': {'combat': False}}, 'combat_truthy': {'sig': {'combat': 1}}, 'menu': {'cls': 'menu'},
              'dying': {'sig': {'state': 'dying'}}, 'hp_zero': {'sig': {'hp': 0}}, 'hp_dead': {'bb': {'hp_dead': True}},
              'ammo_empty': {'bb': {'ammo_empty': True}}, 'reloading': {'bb': {'ammo_reload_until_ns': 10 ** 15}},
              'stale': {'bb': {'frame_age_ms': 500}}, 'cyan': {'reticle': 'cyan'}, 'unknown': {'reticle': 'unknown'}}

    def closed(self, case, **sig) -> HoldRig:
        rig = HoldRig()
        rig.see(0, **sig)
        rig.see(**sig)
        if 'cls' in case:
            rig.believe(case['cls'])
        rig.see(reticle=case.get('reticle', 'red'), **sig, **case.get('sig', {}))
        for key, value in case.get('bb', {}).items():
            rig.bb.set(key, value)
        return rig

    def test_reticle_fire_never_holds_behind_a_closed_gate(self):
        for name, case in self.CLOSED.items():
            with self.subTest(name):
                rig = self.closed(case, enemy_seen=False)
                self.assertEqual(rig.red()[1], [])
                self.assertEqual(rig.holds, [])
                self.assertEqual(rig.violations, [])

    def test_engage_never_holds_behind_a_closed_gate(self):
        for name, case in self.CLOSED.items():
            with self.subTest(name):
                rig = self.closed(case)
                rig.begin()
                rig.act()
                self.assertEqual(rig.holds, [])
                self.assertEqual(rig.violations, [])

    def test_one_red_observation_does_not_hold(self):
        rig = HoldRig()
        rig.see(0, enemy_seen=False)
        self.assertEqual(rig.red(), (F, []))

    def test_a_pressed_fire_key_is_not_extended(self):
        rig = HoldRig()
        rig.see(0, enemy_seen=False)
        rig.see(enemy_seen=False)
        rig.until[FIRE] = int(rig.t_ms * MS) + 50 * MS
        self.assertEqual(rig.red(), (S, []))

    def test_the_draw_tap_and_a_press_never_join(self):
        rig = HoldRig(retreat_card())
        rig.see(0, enemy_seen=False)
        rig.see(enemy_seen=False)
        rig.bb.set('combat_since_ns', int(rig.t_ms * MS))
        rig.sent.clear()
        self.assertEqual(draw_weapon(rig.make_ctx()), S)
        self.assertEqual(desc(rig.sent), [('tap', FIRE, 80, 'draw')])
        for _ in range(2):
            rig.see(enemy_seen=False)                        # 탭(80 ms)이 끝난 뒤 gap 150 ms 전
            self.assertEqual(rig.red()[1], [])
        rig.see(enemy_seen=False)
        self.assertEqual(rig.red()[1], [HOLD_I])

    def test_the_draw_tap_is_not_sent_during_a_press(self):
        rig = HoldRig(retreat_card()).start_reticle()
        rig.bb.set('combat_since_ns', int(rig.t_ms * MS))
        rig.sent.clear()
        self.assertEqual(draw_weapon(rig.make_ctx()), F)
        self.assertEqual(desc(rig.sent), [])

    def test_a_refused_hold_leaves_no_trace(self):
        rig = HoldRig()
        rig.refuse = {'hold'}
        rig.see(0, enemy_seen=False)
        rig.see(enemy_seen=False)
        self.assertEqual(rig.red(), (F, [HOLD_I]))
        self.assertFalse(pressing(rig.make_ctx()))
        self.assertEqual([k for s, k, d in rig.events if k == 'fire_reticle_red'], [])

    def test_card_ms_is_used(self):
        rig = HoldRig(hold_card({'ms': 200}))
        rig.see(0, enemy_seen=False)
        rig.see(enemy_seen=False)
        self.assertEqual(rig.red(), (S, [('hold', FIRE, 200, 'fire')]))


class ReleaseTest(unittest.TestCase):
    CASES = {'combat_off': ('combat_off', {'sig': {'combat': False}}), 'menu': ('not_gameplay', {'cls': 'menu'}),
             'dying_frame': ('not_gameplay', {'sig': {'state': 'dying'}}), 'hp_zero': ('dead', {'sig': {'hp': 0}}),
             'hp_dead': ('dead', {'bb': {'hp_dead': True}}), 'ammo_empty': ('ammo_empty', {'bb': {'ammo_empty': True}}),
             'reloading': ('ammo_empty', {'bb': {'ammo_reload_until_ns': 10 ** 15}}), 'cyan': ('cyan', {'reticle': 'cyan'}),
             'unknown': ('unknown', {'reticle': 'unknown'}), 'no_reticle': ('unknown', {'reticle': MISSING})}

    def test_each_reason_releases_at_once(self):
        for start in ('start_reticle', 'start_engage'):
            for name, (reason, case) in self.CASES.items():
                with self.subTest(start=start, case=name):
                    rig = getattr(HoldRig(), start)()
                    if 'cls' in case:
                        rig.believe(case['cls'])
                    sig = dict(case.get('sig', {}))
                    if start == 'start_reticle':
                        sig['enemy_seen'] = False
                    rig.see(reticle=case.get('reticle', 'red'), **sig)
                    for key, value in case.get('bb', {}).items():
                        rig.bb.set(key, value)
                    self.assertEqual(rig.guard(), [REL])
                    self.assertEqual(rig.reasons(), [{'ms': 100, 'reason': reason}])
                    self.assertFalse(pressing(rig.make_ctx()))
                    self.assertEqual(rig.guard(), [])
                    self.assertEqual(rig.violations, [])

    def test_lost_only_for_a_hold_the_engage_leaf_started(self):
        rig = HoldRig().start_engage()
        rig.see(enemy_seen=False, enemy_chevron=True)
        self.assertEqual(rig.guard(), [])
        rig.see(enemy_seen=False)
        self.assertEqual(rig.guard(), [REL])
        self.assertEqual(rig.reasons(), [{'ms': 200, 'reason': 'lost'}])
        rig = HoldRig().start_reticle()
        rig.see(enemy_seen=False)
        self.assertEqual(rig.guard(), [])

    def test_max_after_ms_and_the_progress_time_follows_the_press(self):
        rig = HoldRig().start_reticle()
        for _ in range(2):
            rig.see(enemy_seen=False)
            self.assertEqual(rig.guard(), [])
            self.assertEqual(rig.bb.get('combat_fire_ns'), int(rig.t_ms * MS))
            self.assertEqual(rig.red(), (S, []))             # 누르는 동안 가지를 쥐고 아무것도 보내지 않는다
        rig.see(enemy_seen=False)
        self.assertEqual(rig.guard(), [REL])
        self.assertEqual(rig.reasons(), [{'ms': 270, 'reason': 'max'}])
        self.assertEqual(rig.red(), (S, []))                 # gap
        rig.see(enemy_seen=False)
        self.assertEqual(rig.red(), (S, []))
        rig.see(enemy_seen=False)
        self.assertEqual(rig.red(), (S, [HOLD_I]))
        self.assertEqual(len([k for s, k, d in rig.events if k == 'fire_reticle_red']), 2)
        self.assertEqual(rig.violations, [])

    def test_a_late_guard_reports_no_more_than_the_hold_ms(self):
        rig = HoldRig().start_reticle()
        rig.see(5000, enemy_seen=False)
        self.assertEqual(rig.guard(), [REL])
        self.assertEqual(rig.reasons(), [{'ms': 270, 'reason': 'max'}])


class LoopTest(unittest.TestCase):
    def run_loop(self, rig, step, ticks=60) -> None:
        for _ in range(ticks):
            rig.see(50, **({'enemy_seen': False} if step == rig.red else {}))
            rig.guard()
            self.assertNotIn('tap', [kind for kind, *_ in step()[1]])

    def assert_paced(self, rig) -> None:
        times = [t for t, ms in rig.holds]
        self.assertGreaterEqual(len(times), 6)
        self.assertEqual({b - a for a, b in zip(times, times[1:])}, {450})     # 누름 270 + gap 150(50 ms 틱), 다시 보내지 않는다
        self.assertEqual({ms for t, ms in rig.holds}, {270})
        self.assertEqual(rig.dog.holds['mouse_left'].longest_ns, 270 * MS)
        self.assertEqual(rig.violations, [])

    def test_reticle_fire(self):
        rig = HoldRig().start_reticle()
        self.run_loop(rig, rig.red)
        self.assert_paced(rig)

    def test_engage(self):
        rig = HoldRig().start_engage()
        self.run_loop(rig, rig.act)
        self.assert_paced(rig)
        self.assertEqual(rig.state()['shots'], len(rig.holds))

    def test_chevron_engage_reports_fire_chevron_per_press(self):
        rig = HoldRig()
        rig.leaf = EngageChevron()

        def look(dt_ms):
            rig.see(dt_ms, **CHEV)
            rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': 2, 'x': 0.52, 'y': 0.4})
            rig.bb.set('hit_ns', int(rig.t_ms * MS))

        look(0)
        look(100)
        rig.begin()
        self.assertEqual(rig.act(), (R, [HOLD_I]))
        for _ in range(30):
            look(50)
            rig.guard()
            rig.act()
        self.assertEqual(len([k for s, k, d in rig.events if k == 'fire_chevron']), len(rig.holds))
        self.assertGreaterEqual(len(rig.holds), 3)
        self.assertEqual(rig.violations, [])


class EngageTest(unittest.TestCase):
    def test_turns_while_pressing(self):
        rig = HoldRig().start_engage()
        rig.see(enemy_yaw=10.0)
        self.assertEqual(rig.guard(), [])
        status, sent = rig.tick()
        self.assertEqual([i.kind for i in sent], ['move'])
        self.assertTrue(pressing(rig.make_ctx()))

    def test_halt_releases_once_with_engage_end(self):
        rig = HoldRig().start_engage()
        rig.see()
        self.assertEqual(desc(rig.halt()), [REL])
        self.assertEqual(rig.reasons(), [{'ms': 100, 'reason': 'engage_end'}])
        self.assertEqual(rig.violations, [])

    def test_budget_end_releases(self):
        rig = HoldRig(hold_card(engage_ms=150)).start_engage()
        rig.see()
        rig.act()
        rig.see()
        self.assertEqual(rig.act(), (S, [REL]))
        self.assertEqual(rig.reasons(), [{'ms': 200, 'reason': 'engage_end'}])

    def test_a_superseded_leaf_leaves_the_press_alone(self):
        rig = HoldRig().start_engage()
        rig.bb.set('combat_engage', dict(rig.state(), owner=12345))
        self.assertEqual(desc(rig.halt()), [])
        self.assertTrue(pressing(rig.make_ctx()))
        self.assertEqual(rig.reasons(), [])

    def test_without_two_reds_the_single_tap_stays(self):
        rig = HoldRig()
        rig.see(0, 'unknown')
        rig.begin()
        self.assertEqual(rig.act(), (R, [TAP]))
        rig.see(100, 'unknown')
        self.assertEqual(rig.act(), (R, []))
        rig.see(200, 'unknown')
        self.assertEqual(rig.act(), (R, [TAP]))

    def test_the_gap_also_follows_a_single_tap(self):
        rig = HoldRig()
        rig.see(0)
        rig.begin()
        self.assertEqual(rig.act(), (R, [TAP]))              # 빨강 한 관측은 단발 탭
        for _ in range(2):
            rig.see()
            self.assertEqual(rig.act(), (R, []))             # 탭(80 ms)이 끝난 뒤 gap 150 ms 전
        rig.see()
        self.assertEqual(rig.act(), (R, [HOLD_I]))
        self.assertEqual(rig.violations, [])

    def test_the_cyan_lock_is_kept(self):
        rig = HoldRig()
        rig.see(0, 'cyan', enemy_yaw=1.5)                    # FINE 밖 청록: 잠그고 미세 조준
        rig.begin()
        self.assertEqual(rig.act()[1], [])
        rig.see()                                            # 빨강 한 관측은 잠긴 모름과 같다
        self.assertEqual(rig.act()[1], [])
        rig.see()
        self.assertEqual(rig.act()[1], [HOLD_I])


class WatchdogTest(unittest.TestCase):
    def test_combat_end_during_a_press(self):
        for start in ('start_reticle', 'start_engage'):
            with self.subTest(start):
                rig = getattr(HoldRig(), start)()
                rig.see(combat=False)
                rig.guard()
                rig.see(500, combat=False)
                rig._feed('session_end', {})
                self.assertEqual(rig.violations, [])

    def test_leaving_gameplay_without_a_guard_tick_ends_at_the_deadline(self):
        # 루트의 복귀 가지가 task_mission을 앞서면 감시 잎이 돌지 않는다: 구동기의 기한이 놓는다. 카드가 허용하는 가장 긴 ms도 지킨다
        for after_ms in (0, 1, 50):
            with self.subTest(after_ms=after_ms):
                rig = HoldRig(hold_card({'ms': 280}))
                rig.see(0, enemy_seen=False)
                rig.see(enemy_seen=False)
                self.assertEqual(rig.red()[1], [('hold', FIRE, 280, 'fire')])
                rig.advance(after_ms)
                rig.believe('death')
                rig.advance(600)
                rig._feed('session_end', {})
                self.assertEqual(rig.violations, [])

    def test_the_rig_does_catch_a_long_press(self):
        rig = HoldRig()
        rig.see(0)
        rig.send(Intent('hold', key=FIRE, ms=900, tag='fire'))
        rig.advance(1000)
        self.assertTrue(rig.violations)


if __name__ == '__main__':
    unittest.main()
