"""mission_crouch 시험(12-05 Head U8a): 전투 중 웅크리기(c, 토글)의 자세 믿음(MissionMonitor), 웅크리기·일어서기 잎, 이동 전 일어서기,
트리 가지와 실제 카드. 카드·입력·사건 전달은 가짜고 R10의 cover_cues 'at_cover'는 patch로 흉내 낸다.
시험: python -m unittest agent.tests.test_mission_crouch"""
import json
import unittest
from unittest import mock

from agent.bt.registry import Registry
from agent.contracts import EVENT_DATA, EVENT_KINDS
from agent.runtime.mission_breakaway import CombatBreakaway
from agent.runtime.mission_combat import register_combat_leaves
from agent.runtime.mission_crouch import (DEFAULTS, combat_posture, combat_posture_enabled, crouch_clause,
                                          stand_before_move)
from agent.runtime.mission_monitor import MissionMonitor
from agent.runtime.mission_relocate import CombatRelocate
from agent.runtime.mission_retreat import CombatRetreat
from agent.runtime.mission_stealth import tap_crouch
from agent.runtime.mission_trees import mission_library
from agent.spikes.input_watchdog import Watch
from agent.tests.test_mission_combat import GAMES, MISSING, MS, F
from agent.tests.test_mission_relocate import LCard
from agent.tests.test_mission_retreat import RetreatRig
from agent.world.gamecard import GameCard

CROUCH = {'key': 'c', **DEFAULTS}
C_TAP = ('tap', 'c', 'combat_crouch')
HIT = {'hit_direction_deg': -118.0}
CARD = GAMES / 'cyberpunk2077' / 'gamecard.json'


class CCard(LCard):
    """mission.crouch가 있는 카드. 자리 옮기기(relocate)는 기본으로 없다(시간이 지나면 relocate_ready가 웅크리기를 막는다)."""

    def __init__(self, crouch=True, relocate=False, breakaway=False, **kw) -> None:
        super().__init__(relocate=relocate, **kw)
        if crouch and self._mission is not None:
            self._mission['crouch'] = dict(CROUCH) if crouch is True else crouch
        if breakaway:
            self._mission['retreat']['breakaway'] = {'run_ms': 3000}


class CrouchRig(RetreatRig):
    def __init__(self, card=None) -> None:
        super().__init__(card or CCard())
        self.down: set = set()                              # actuator.held가 주는 눌린 키
        self.mon = MissionMonitor(self.card, lambda src, kind, data: self.events.append((src, kind, dict(data))))

    def held(self, now_ns):
        return set(self.down)

    def look(self, dt_ms=100, blocked=True, **sig) -> None:
        """관측 하나와 신선한 깊이 view(front_blocked=blocked)를 올린다. 해골은 보이되 align_deg 밖(yaw 10도)이 기본이다."""
        sig.setdefault('enemy_yaw', 10.0)
        self.observe(dt_ms, **sig)
        self.bb.set('view', {'t_ns': int(self.t_ms * MS)})
        self.bb.set('front_blocked', blocked)

    def watch(self, dt_ms=100, **kw) -> None:
        """look 뒤 MissionMonitor를 한 번 돌린다."""
        self.look(dt_ms, **kw)
        self.mon.update(self.bb.snapshot(), int(self.t_ms * MS), self.bb)

    def posture(self) -> list:
        self.sent.clear()
        assert combat_posture(self.make_ctx()) is F          # 늘 FAILURE(뒤 가지를 끊지 않는다)
        return [(i.kind, i.key, i.tag) for i in self.sent]

    def crouch(self, by_us=True, **record) -> None:
        self.bb.set('crouched', True)
        self.bb.set('combat_crouch', {'by_us': by_us, 'parity': True, **record})

    def crouched(self):
        return self.bb.get('crouched')

    def record(self) -> dict:
        return self.bb.get('combat_crouch')

    def now(self) -> int:
        return int(self.t_ms * MS)


def near(value):
    """R10의 cover_cues를 흉내 낸다: 'at_cover'가 value다."""
    return mock.patch('agent.runtime.mission_crouch.cover_cues', return_value={'at_cover': value})


class ClauseTest(unittest.TestCase):
    def test_off_without_the_clause_or_the_c_key(self):
        for mission in (None, {}, {'crouch': None}, {'crouch': 'c'}, {'crouch': {}}, {'crouch': {'key': 'x'}},
                        {'crouch': {'key': 'C'}}):
            with self.subTest(mission=mission):
                self.assertIsNone(crouch_clause(mission))

    def test_missing_or_wrong_values_take_the_defaults(self):
        self.assertEqual(crouch_clause({'crouch': {'key': 'c'}}), CROUCH)
        bad = {name: 'x' for name in DEFAULTS}
        self.assertEqual(crouch_clause({'crouch': {'key': 'c', **bad}}), CROUCH)
        self.assertEqual(crouch_clause({'crouch': {'key': 'c', 'tap_ms': 99_999, 'gap_ms': -1, 'hp_below': True}}), CROUCH)
        got = crouch_clause({'crouch': {'key': 'c', 'end_min_ms': 3000, 'end_max_ms': 100}})
        self.assertEqual((got['end_min_ms'], got['end_max_ms']), (500, 2500))
        self.assertEqual(crouch_clause({'crouch': {'key': 'c', 'hp_below': 60}})['hp_below'], 60)

    def test_events_are_registered(self):
        for kind, keys in (('crouch_on', 'reason, hp'), ('crouch_off', 'reason')):
            with self.subTest(kind=kind):
                self.assertIn(kind, EVENT_KINDS)             # 등록되지 않은 사건은 타임라인이 버린다
                self.assertEqual(EVENT_DATA[kind], keys)

    def test_without_the_clause_nothing_happens(self):
        rig = CrouchRig(CCard(crouch=False))
        rig.watch(stance='crouch', **HIT)
        self.assertFalse(combat_posture_enabled(rig.make_ctx()))
        self.assertEqual(rig.posture(), [])
        self.assertIsNone(rig.crouched())
        self.assertIsNone(rig.record())
        rig.crouch()
        rig.sent.clear()
        stand_before_move(rig.make_ctx())
        self.assertEqual(rig.sent, [])


class CrouchTest(unittest.TestCase):
    def assert_crouches(self, rig, reason, hp=None):
        self.assertEqual(rig.posture(), [C_TAP])
        self.assertEqual(rig.sent[0].ms, 120)
        self.assertEqual(rig.kinds('crouch_on'), [{'reason': reason, 'hp': hp}])
        self.assertIs(rig.crouched(), True)
        self.assertIs(rig.record()['by_us'], True)
        self.assertEqual(rig.record()['tap_ns'], rig.now())

    def test_hit_direction(self):
        rig = CrouchRig()
        rig.look(**HIT)
        self.assert_crouches(rig, 'hit')
        for bad in (None, True, float('nan'), 'x'):
            with self.subTest(deg=bad):
                rig = CrouchRig()
                rig.look(hit_direction_deg=bad)
                self.assertEqual(rig.posture(), [])

    def test_low_hp(self):
        rig = CrouchRig()
        rig.watch(hp=100)
        self.assertEqual(rig.posture(), [])                  # 한 번 읽기로는 앉지 않는다(U8c)
        rig.watch(hp=100)
        self.assert_crouches(rig, 'low_hp', 100)
        for hp in (101, 200, 0, -1, None, True):
            with self.subTest(hp=hp):
                rig = CrouchRig()
                rig.watch(hp=hp)
                rig.watch(hp=hp)
                self.assertEqual(rig.posture(), [])

    def test_reload_wait_or_a_recent_r(self):
        rig = CrouchRig()
        rig.look()
        rig.bb.set('ammo_reload_until_ns', rig.now() + MS)
        self.assert_crouches(rig, 'reload')
        for age, expected in ((0, [C_TAP]), (1999, [C_TAP]), (2000, [])):
            with self.subTest(age=age):
                rig = CrouchRig()
                rig.look()
                rig.bb.set('ammo_reload', {'last_ns': rig.now() - age * MS})
                self.assertEqual(rig.posture(), expected)

    def test_no_reason_no_tap(self):
        rig = CrouchRig()
        rig.look(hp=200)
        self.assertEqual(rig.posture(), [])
        self.assertEqual(rig.kinds('crouch_on'), [])

    def test_every_gate_closes(self):
        cases = {
            'front_open': lambda r: r.look(blocked=False, **HIT),
            'front_unknown': lambda r: r.look(blocked=None, **HIT),
            'no_view': lambda r: (r.look(**HIT), r.bb.set('view', None)),
            'stale_view': lambda r: (r.look(**HIT), r.bb.set('view', {'t_ns': r.now() - 1100 * MS})),
            'combat_off': lambda r: r.look(combat=False, **HIT),
            'combat_truthy': lambda r: r.look(combat=1, **HIT),
            'menu': lambda r: (r.set_class('menu'), r.look(**HIT)),
            'dialog': lambda r: (r.set_class('dialog'), r.look(state='dialog', **HIT)),
            'dying': lambda r: (r.set_class('dead'), r.look(state='dying', **HIT)),
            'hp_zero': lambda r: r.look(hp=0, **HIT),
            'hp_dead': lambda r: (r.look(**HIT), r.bb.set('hp_dead', True)),
            'stale_frame': lambda r: (r.look(**HIT), r.bb.set('frame_age_ms', 500)),
            'unknown_age': lambda r: (r.look(**HIT), r.bb.set('frame_age_ms', None)),
            'combat_hold_over': lambda r: (r.look(**HIT), r.bb.set('combat_seen_ns', r.now() - 45_000 * MS)),
            'relocating': lambda r: (r.look(**HIT), r.bb.set('combat_relocate', {'episode': 0, 'running': True})),
            'retreating': lambda r: (r.look(**HIT), r.bb.set('combat_retreat', {'episode': 0, 'running': True})),
            'breaking_away': lambda r: (r.look(**HIT), r.bb.set('combat_breakaway', {'episode': 0, 'running': True})),
            'retreat_ready': lambda r: r.look(enemy_seen=False, **HIT),
            'breakthrough': lambda r: (r.look(**HIT), r.bb.set('breakthrough', {'active': True, 'until_ns': r.now() + MS})),
        }
        for name, setup in cases.items():
            with self.subTest(name):
                rig = CrouchRig()
                setup(rig)
                self.assertEqual(rig.posture(), [])
                self.assertIsNot(rig.crouched(), True)

    def test_not_when_a_move_is_about_to_start(self):
        rig = CrouchRig(CCard(relocate=True))
        rig.look(3000, **HIT)                               # 진척 없이 stall_ms: relocate_ready
        self.assertEqual(rig.posture(), [])
        rig = CrouchRig(CCard(breakaway=True))
        rig.look(route_visible=True, route_bearing=0.0, **HIT)   # R15 돌파 조건: 경로·가까운 목표·진 전투
        rig.bb.set('objective_dist', {'stable_m': 10, 'stable_t_ns': rig.now()})
        rig.bb.set('breakaway', {'objective_deaths': 1})
        self.assertEqual(rig.posture(), [])

    def test_already_crouched_is_not_tapped_again(self):
        for by_us in (True, False):
            with self.subTest(by_us=by_us):
                rig = CrouchRig()
                rig.look(**HIT)
                rig.crouch(by_us=by_us)
                self.assertEqual(rig.posture(), [])
                self.assertIs(rig.crouched(), True)

    def test_gap_between_taps(self):
        rig = CrouchRig()
        rig.look(**HIT)
        rig.posture()
        rig.bb.set('crouched', False)
        rig.look(1900, **HIT)
        self.assertEqual(rig.posture(), [])
        rig.look(100, **HIT)
        self.assertEqual(rig.posture(), [C_TAP])

    def test_a_refused_tap_keeps_the_state_and_waits_the_gap(self):
        rig = CrouchRig()
        rig.refuse = {'tap'}
        rig.look(**HIT)
        self.assertEqual(rig.posture(), [C_TAP])
        self.assertIsNot(rig.crouched(), True)
        self.assertEqual(rig.record()['tap_ns'], rig.now())
        self.assertEqual(rig.kinds('crouch_on'), [])
        rig.look(**HIT)
        self.assertEqual(rig.posture(), [])

    def test_not_while_the_c_key_is_still_down(self):
        rig = CrouchRig()
        rig.look(**HIT)
        rig.down = {'c'}                                    # 눌린 키는 다시 눌리지 않아 토글이 안 된다
        self.assertEqual(rig.posture(), [])
        self.assertIsNot(rig.crouched(), True)

    def test_sprint_stands_us_up_without_a_tap(self):
        rig = CrouchRig()
        rig.look(**HIT)
        rig.crouch()
        rig.down = {'shift'}
        self.assertEqual(rig.posture(), [])
        self.assertIs(rig.crouched(), False)
        self.assertIs(rig.record()['by_us'], False)
        self.assertEqual(rig.posture(), [])                 # 달리는 동안은 웅크리지 않는다

    def test_without_a_retreat_section(self):
        rig = CrouchRig(CCard(retreat=False))
        rig.look(**HIT)
        self.assertEqual(rig.posture(), [C_TAP])


class NearCoverTest(unittest.TestCase):
    """R10: cover_cues의 'at_cover' True이거나 front_blocked면 막힘. at_cover False는 막지 않는다."""

    def test_either_signal_blocks(self):
        for value, blocked, expected in ((True, False, [C_TAP]), (True, None, [C_TAP]), (False, True, [C_TAP]), (False, False, []),
                                         (None, True, [C_TAP]), (None, False, []), (1, False, []), (0, True, [C_TAP])):
            with self.subTest(at_cover=value, front=blocked), near(value):
                rig = CrouchRig()
                rig.look(blocked=blocked, **HIT)
                self.assertEqual(rig.posture(), expected)

    def test_the_snap_key_is_not_read_directly(self):
        rig = CrouchRig()
        rig.look(blocked=False, **HIT)
        rig.bb.set('at_cover', True)
        with mock.patch('agent.runtime.mission_crouch.cover_cues', return_value={}):
            self.assertEqual(rig.posture(), [])

    def test_cover_cues_gets_the_body_yaw(self):
        rig = CrouchRig()
        rig.look_dx_total = 900                             # units_per_degree 10
        rig.look(**HIT)
        with near(True) as cues:
            rig.posture()
        self.assertEqual(cues.call_args.args[1:], (rig.now(), 90.0))


class TargetInFrontTest(unittest.TestCase):
    """12-05 Head: 정면 align_deg(2도) 안의 표적은 엄폐물로 보지 않는다. 앞이 막혔다는 신호가 어느 쪽이든 같다."""

    SKULL = {'enemy_seen': True, 'enemy_yaw': 1.5, 'enemy_pitch': -2.0}
    CHEVRON = {'enemy_chevron': True, 'enemy_chevron_yaw': -2.0, 'enemy_chevron_pitch': 1.0}

    def posture(self, at_cover, signals) -> list:
        rig = CrouchRig()
        with near(at_cover):                                 # None이면 front_blocked(True)로 대신한다
            rig.look(**HIT, **signals)
            return rig.posture()

    def test_a_target_in_front_is_not_cover(self):
        for at_cover in (True, None):
            for name, signals in (('skull', self.SKULL), ('chevron', self.CHEVRON)):
                with self.subTest(at_cover=at_cover, target=name):
                    self.assertEqual(self.posture(at_cover, signals), [])

    def test_a_target_outside_align_deg_still_crouches(self):
        cases = {'skull_yaw': dict(self.SKULL, enemy_yaw=2.1), 'skull_pitch': dict(self.SKULL, enemy_pitch=-2.1),
                 'chevron_yaw': dict(self.CHEVRON, enemy_chevron_yaw=-2.1),
                 'chevron_pitch': dict(self.CHEVRON, enemy_chevron_pitch=2.1),
                 'chevron_off': dict(self.CHEVRON, enemy_chevron=False)}
        for at_cover in (True, None):
            for name, signals in cases.items():
                with self.subTest(at_cover=at_cover, target=name):
                    self.assertEqual(self.posture(at_cover, signals), [C_TAP])


class UncoveredTest(unittest.TestCase):
    def hold(self, rig, ms, value=False) -> list:
        """100 ms마다 at_cover=value로 ms 동안 돌려 보낸 의도를 모두 준다."""
        sent = []
        with near(value):
            for _ in range(ms // 100):
                rig.look()
                sent += rig.posture()
        return sent

    def setUp(self):
        self.rig = CrouchRig()
        self.rig.look()
        self.rig.crouch()

    def test_a_short_false_does_nothing_and_a_long_one_stands_once(self):
        self.assertEqual(self.hold(self.rig, 5000), [])      # 첫 False부터 4.9초
        self.assertIs(self.rig.crouched(), True)
        self.assertEqual(self.hold(self.rig, 100), [C_TAP])  # 5.0초
        self.assertIs(self.rig.crouched(), False)
        self.assertEqual(self.rig.kinds('crouch_off'), [{'reason': 'uncovered'}])
        self.assertEqual(self.hold(self.rig, 8000), [])

    def test_true_or_none_restarts_the_count(self):
        for value in (True, None):
            with self.subTest(value=value):
                self.setUp()
                self.assertEqual(self.hold(self.rig, 4000), [])
                self.assertEqual(self.hold(self.rig, 100, value), [])
                self.assertEqual(self.hold(self.rig, 5000), [])
                self.assertEqual(self.hold(self.rig, 100), [C_TAP])

    def test_a_running_move_or_a_pause_in_ticking_restarts_the_count(self):
        self.hold(self.rig, 4000)
        self.rig.bb.set('combat_relocate', {'episode': 0, 'running': True})
        self.assertEqual(self.hold(self.rig, 2000), [])
        self.rig.bb.set('combat_relocate', {'episode': 0, 'running': False})
        self.assertEqual(self.hold(self.rig, 4000), [])
        self.rig.look(3000)                                 # 이 잎이 3초 동안 돌지 않았다
        self.assertEqual(self.hold(self.rig, 5000), [])
        self.assertEqual(self.hold(self.rig, 100), [C_TAP])

    def test_only_our_own_crouch(self):
        self.rig.crouch(by_us=False)
        self.assertEqual(self.hold(self.rig, 8000), [])

    def test_crouching_again_waits_the_gap(self):
        self.hold(self.rig, 5100)
        with near(True):
            self.rig.look(1900, **HIT)
            self.assertEqual(self.rig.posture(), [])
            self.rig.look(100, **HIT)
            self.assertEqual(self.rig.posture(), [C_TAP])


class CombatEndTest(unittest.TestCase):
    def ended(self, after_ms, by_us=True, **sig) -> CrouchRig:
        """1000 ms에 마지막으로 전투를 봤고 after_ms 뒤 전투 신호가 꺼진 관측."""
        rig = CrouchRig()
        rig.look(1000)
        rig.crouch(by_us=by_us, combat_ns=rig.now())
        rig.look(after_ms, **{'combat': False, **sig})
        return rig

    def test_before_500ms_nothing(self):
        self.assertEqual(self.ended(400).posture(), [])

    def test_inside_the_window_exactly_once(self):
        for after in (500, 1500, 2500):
            with self.subTest(after=after):
                rig = self.ended(after)
                self.assertEqual(rig.posture(), [C_TAP])
                self.assertIs(rig.crouched(), False)
                self.assertIsNone(rig.record()['combat_ns'])
                self.assertEqual(rig.kinds('crouch_off'), [{'reason': 'combat_end'}])
                rig.look(100, combat=False)
                self.assertEqual(rig.posture(), [])

    def test_after_2500ms_nothing(self):
        rig = self.ended(2600)
        self.assertEqual(rig.posture(), [])
        self.assertIs(rig.crouched(), True)

    def test_a_missing_combat_signal_counts_as_over(self):
        self.assertEqual(self.ended(600, combat=MISSING).posture(), [C_TAP])

    def test_not_while_stealth_is_active(self):
        rig = self.ended(600)
        rig.bb.set('stealth', {'active': True})
        self.assertEqual(rig.posture(), [])
        rig.bb.set('stealth', {'active': False})
        self.assertEqual(rig.posture(), [C_TAP])

    def test_not_a_crouch_we_did_not_make(self):
        self.assertEqual(self.ended(600, by_us=False).posture(), [])

    def test_not_when_the_watchdog_would_count_us_standing(self):
        rig = self.ended(600)
        rig.bb.set('combat_crouch', dict(rig.record(), parity=False))
        self.assertEqual(rig.posture(), [])

    def test_not_after_stealth_has_ever_tapped(self):
        for name, setup in (('record', lambda r: r.bb.set('stealth_crouch', {'last_ns': 1, 'sent_ns': 1})),
                            ('refused', lambda r: r.bb.set('stealth_crouch', {'last_ns': 1})),
                            ('earlier_life', lambda r: r.bb.set('combat_crouch', dict(r.record(), stealth_ns=1)))):
            with self.subTest(name):
                rig = self.ended(600)
                setup(rig)
                self.assertEqual(rig.posture(), [])
        rig = self.ended(600)
        rig.bb.set('stealth_crouch', {'episode': 1, 'life': 1, 'taps': 0, 'last_ns': None})    # 건너뜀만 한 기록
        self.assertEqual(rig.posture(), [C_TAP])

    def test_not_outside_a_live_fresh_gameplay(self):
        cases = {'menu': lambda r: r.set_class('menu'), 'dialog': lambda r: r.set_class('dialog'),
                 'dead': lambda r: r.set_class('dead'), 'dying_obs': lambda r: r.look(0, state='dying', combat=False),
                 'hp_dead': lambda r: r.bb.set('hp_dead', True), 'stale': lambda r: r.bb.set('frame_age_ms', 500)}
        for name, setup in cases.items():
            with self.subTest(name):
                rig = self.ended(600)
                setup(rig)
                self.assertEqual(rig.posture(), [])

    def test_a_refused_tap_is_not_repeated(self):
        rig = self.ended(600)
        rig.refuse = {'tap'}
        self.assertEqual(rig.posture(), [C_TAP])
        self.assertIs(rig.crouched(), True)
        self.assertIsNone(rig.record()['combat_ns'])
        rig.look(100, combat=False)
        self.assertEqual(rig.posture(), [])


class RouteStandTest(unittest.TestCase):
    def held_over(self, card=None, by_us=True) -> CrouchRig:
        rig = CrouchRig(card)
        rig.look()
        rig.crouch(by_us=by_us)
        rig.bb.set('combat_seen_ns', rig.now() - 45_000 * MS)
        return rig

    def test_stands_before_the_route_walks(self):
        rig = self.held_over()
        self.assertEqual(rig.posture(), [C_TAP])
        self.assertIs(rig.crouched(), False)
        self.assertEqual(rig.kinds('crouch_off'), [{'reason': 'route'}])

    def test_needs_our_crouch_and_a_retreat_section(self):
        self.assertEqual(self.held_over(by_us=False).posture(), [])
        self.assertEqual(self.held_over(CCard(retreat=False)).posture(), [])

    def test_a_refused_tap_waits_the_gap(self):
        rig = self.held_over()
        rig.refuse = {'tap'}
        self.assertEqual(rig.posture(), [C_TAP])
        rig.look(1900)
        self.assertEqual(rig.posture(), [])
        rig.look(100)
        self.assertEqual(rig.posture(), [C_TAP])


class WatchTest(unittest.TestCase):
    def test_starts_standing(self):
        rig = CrouchRig()
        rig.watch(combat=False)
        self.assertIs(rig.crouched(), False)

    def test_death_forgets_without_any_key(self):
        for cls, state in (('dead', 'dying'), ('dead', 'play'), ('loading', 'play')):
            with self.subTest(cls=cls, state=state):
                rig = CrouchRig()
                rig.watch()
                rig.crouch(combat_ns=rig.now())
                rig.set_class(cls)
                rig.sent.clear()
                rig.watch(state=state, combat=False)
                self.assertIs(rig.crouched(), False)
                self.assertIs(rig.record()['by_us'], False)
                self.assertIsNone(rig.record()['combat_ns'])
                self.assertIs(rig.record()['parity'], False)
                self.assertEqual(rig.kinds('crouch_off'), [{'reason': 'dead'}])
                self.assertEqual(rig.sent, [])
                self.assertEqual(rig.posture(), [])
                rig.set_class('gameplay')
                rig.watch(600, combat=False)                 # 리스폰 뒤 전투 끝 일어서기는 없다
                self.assertEqual(rig.posture(), [])

    def test_one_dying_frame_keeps_the_state_and_gets_no_key(self):
        for state in ('dying', 'death'):
            for combat in (True, False):
                with self.subTest(state=state, combat=combat):
                    rig = CrouchRig()
                    rig.watch()
                    rig.crouch(combat_ns=rig.now())
                    rig.watch(600, state=state, combat=combat, **HIT)    # 믿음은 아직 gameplay
                    self.assertIs(rig.crouched(), True)
                    self.assertIs(rig.record()['parity'], True)
                    self.assertEqual(rig.kinds('crouch_off'), [])
                    self.assertEqual(rig.posture(), [])
                    stand_before_move(rig.make_ctx())
                    self.assertEqual(rig.sent, [])
                    rig.bb.set('crouched', False)
                    self.assertEqual(rig.posture(), [])

    def test_parity_counts_accepted_taps_only(self):
        rig = CrouchRig()
        rig.watch(**HIT)
        self.assertIs(rig.record()['parity'], False)
        rig.refuse = {'tap'}
        rig.posture()
        self.assertIs(rig.record()['parity'], False)
        rig.refuse = set()
        rig.watch(2000, **HIT)
        rig.posture()
        self.assertIs(rig.record()['parity'], True)
        rig.watch(2500, stance='stand')                      # 자세 아이콘·sprint로는 바꾸지 않는다
        rig.down = {'shift'}
        rig.posture()
        self.assertIs(rig.crouched(), False)
        self.assertIs(rig.record()['parity'], True)
        rig.set_class('menu')
        rig.bb.set('stealth_crouch', {'last_ns': rig.now(), 'sent_ns': rig.now()})   # 보낸 은신 탭은 어느 화면에서든 센다
        rig.watch(state='menu')
        self.assertIs(rig.record()['parity'], False)

    def test_other_screens_keep_the_state(self):
        rig = CrouchRig()
        rig.watch()
        rig.crouch(combat_ns=rig.now())
        before = dict(rig.record())
        rig.set_class('menu')
        rig.watch(state='menu', stance='stand', combat=True)
        self.assertIs(rig.crouched(), True)
        self.assertEqual(rig.record()['combat_ns'], before['combat_ns'])

    def test_stance_is_believed_only_after_settle(self):
        rig = CrouchRig()
        rig.watch(**HIT)
        rig.posture()
        rig.watch(2400, stance='stand')
        self.assertIs(rig.crouched(), True)
        rig.watch(100, stance=None)                          # 못 읽으면 그대로
        self.assertIs(rig.crouched(), True)
        rig.watch(100, stance='stand')
        self.assertIs(rig.crouched(), False)
        self.assertIs(rig.record()['by_us'], False)

    def test_stance_without_a_tap_is_believed_at_once(self):
        rig = CrouchRig()
        rig.watch(stance='crouch')
        self.assertIs(rig.crouched(), True)
        rig.watch(stance='stand')
        self.assertIs(rig.crouched(), False)

    def test_combat_ns_is_the_last_gameplay_combat(self):
        rig = CrouchRig()
        rig.watch()
        seen = rig.now()
        rig.watch(combat=False)
        self.assertEqual(rig.record()['combat_ns'], seen)

    def test_stealth_crouch_by_stance_is_not_tapped_again(self):
        rig = CrouchRig()
        rig.watch(combat=False, stance='crouch')
        rig.watch(stance=None, **HIT)                        # 교전 시작, 아이콘을 못 읽는다
        self.assertIs(rig.crouched(), True)
        self.assertEqual(rig.posture(), [])

    def test_a_stealth_tap_is_counted_once(self):
        rig = CrouchRig()
        rig.watch(combat=False)
        rig.bb.set('stealth_crouch', {'episode': 1, 'life': 1, 'taps': 1, 'last_ns': rig.now(), 'sent_ns': rig.now()})
        rig.watch(combat=False, stance='stand')              # settle 전의 낡은 '서기'는 믿지 않는다
        self.assertIs(rig.crouched(), True)
        rig.watch(**HIT)
        self.assertIs(rig.crouched(), True)
        self.assertIs(rig.record()['by_us'], False)
        self.assertEqual(rig.posture(), [])
        rig.set_class('dead')
        rig.watch(state='dying', combat=False)
        rig.set_class('gameplay')
        rig.watch(combat=False)                              # 죽기 전 은신 탭은 다시 반영하지 않는다
        self.assertIs(rig.crouched(), False)

    def test_the_real_stealth_leaf_counts_only_when_accepted(self):
        for refused in (False, True):
            with self.subTest(refused=refused):
                card = CCard()
                card._mission['stealth'] = {'key': 'c'}
                rig = CrouchRig(card)
                rig.watch(combat=False)
                rig.bb.set('combat_since_ns', None)
                rig.bb.set('stealth', {'active': True, 'episode': 1, 'life': 1, 'ready': True})
                if refused:
                    rig.refuse = {'tap'}
                tap_crouch(rig.make_ctx())
                rig.watch(combat=False)
                self.assertIs(rig.crouched(), not refused)
                self.assertIs(rig.record()['parity'], not refused)

    def test_no_stand_tap_when_the_icon_already_stands(self):
        rig = CrouchRig()
        rig.watch(**HIT)
        rig.posture()
        rig.watch(2500, stance='stand')
        rig.sent.clear()
        stand_before_move(rig.make_ctx())
        self.assertEqual(rig.sent, [])
        rig.watch(600, combat=False, stance='stand')
        self.assertEqual(rig.posture(), [])


class StandBeforeMoveTest(unittest.TestCase):
    LEAVES = (('relocate', CombatRelocate, {'relocate': True}), ('retreat', CombatRetreat, {}),
              ('breakaway', CombatBreakaway, {'breakaway': True}))

    def start(self, leaf_cls, card_kw, setup=None, crouched=True):
        rig = CrouchRig(CCard(**card_kw))
        route = {'route_visible': True, 'route_bearing': 0.0}   # 돌파(R15)는 앞쪽 경로가 보여야 걷는다
        rig.look(enemy_seen=False, **route)
        if crouched:
            rig.crouch(by_us=False)                          # 은신이 만든 웅크림도 일어선다
        if setup is not None:
            setup(rig)
        leaf = leaf_cls()
        rig.sent.clear()
        leaf.start(rig.make_ctx())
        for _ in range(4):
            leaf.tick(rig.make_ctx())
            rig.look(enemy_seen=False, **route)
        return rig

    def test_c_comes_before_the_first_move_key(self):
        for name, leaf_cls, card_kw in self.LEAVES:
            with self.subTest(name):
                rig = self.start(leaf_cls, card_kw)
                self.assertEqual((rig.sent[0].kind, rig.sent[0].key, rig.sent[0].tag), C_TAP)
                self.assertTrue(any(i.kind == 'hold' for i in rig.sent[1:]))
                self.assertEqual(len([i for i in rig.sent if i.key == 'c']), 1)
                self.assertIs(rig.crouched(), False)
                self.assertEqual(rig.kinds('crouch_off'), [{'reason': 'move'}])

    def test_no_c_when_standing_or_unsafe(self):
        cases = {'standing': (None, False),
                 'combat_off': (lambda r: r.look(combat=False), True),
                 'menu': (lambda r: r.set_class('menu'), True),
                 'dialog': (lambda r: r.set_class('dialog'), True),
                 'dead': (lambda r: r.set_class('dead'), True),
                 'dying_obs': (lambda r: r.look(state='dying'), True),
                 'hp_dead': (lambda r: r.bb.set('hp_dead', True), True),
                 'stale': (lambda r: r.bb.set('frame_age_ms', 500), True)}
        for name, leaf_cls, card_kw in self.LEAVES:
            for case, (setup, crouched) in cases.items():
                with self.subTest(leaf=name, case=case):
                    rig = CrouchRig(CCard(**card_kw))
                    rig.look(enemy_seen=False)
                    if crouched:
                        rig.crouch()
                    if setup is not None:
                        setup(rig)
                    rig.sent.clear()
                    leaf_cls().start(rig.make_ctx())
                    self.assertEqual([i for i in rig.sent if i.key == 'c'], [])

    def test_a_refused_tap_keeps_the_state(self):
        rig = self.start(CombatRetreat, {}, setup=lambda r: r.refuse.add('tap'))
        self.assertIs(rig.crouched(), True)
        self.assertEqual(rig.kinds('crouch_off'), [])


class DogRig(CrouchRig):
    """실제 잎이 낸 받아들여진 의도, MissionMonitor의 combat_start·combat_end, belief_change를 입력 감시기(input_watchdog.Watch)에 넣는다."""

    def __init__(self, card=None) -> None:
        super().__init__(card)
        self.dog, self.violations, self.state_name = Watch(), [], 'unknown'
        self.mon = MissionMonitor(self.card, self._monitor_event)
        self.believe('gameplay')

    def _feed(self, kind, data) -> None:
        why = self.dog.feed({'t_ns': int(self.t_ms * MS), 'kind': kind, 'data': dict(data)})
        if why:
            self.violations.append(why)

    def _monitor_event(self, src, kind, data) -> None:
        self.events.append((src, kind, dict(data)))
        self._feed(kind, data)

    def believe(self, name) -> None:
        self.set_class({'death': 'dead'}.get(name, name))
        self._feed('belief_change', {'from': self.state_name, 'to': name})
        self.state_name = name

    def send(self, intent) -> bool:
        ok = super().send(intent)
        if ok:
            self._feed('intent', {'kind': intent.kind, 'key': intent.key, 'tag': intent.tag})
        return ok


class WatchdogTest(unittest.TestCase):
    def end_combat(self, rig) -> list:
        rig.watch(600, combat=False)
        return rig.posture()

    def test_a_normal_crouch_stands_up_once_after_combat(self):
        rig = DogRig()
        rig.watch(**HIT)
        self.assertEqual(rig.posture(), [C_TAP])
        self.assertEqual(self.end_combat(rig), [C_TAP])
        self.assertEqual(rig.violations, [])
        self.assertEqual((rig.dog.counts['c'], rig.dog.counts['c_stand'], rig.dog.crouched), (2, 1, False))

    def test_a_stale_crouch_icon_after_respawn(self):
        # 리뷰 재현: 리스폰 직후 낡은 stance crouch -> 이동 전 일어서기(실제로는 웅크린다) -> 웅크리기(실제로는 선다) -> 교전 끝
        rig = DogRig(CCard(relocate=True))
        rig.believe('death')
        rig.watch(state='dying', combat=False)
        rig.believe('gameplay')
        rig.watch(stance='crouch')
        leaf = CombatRelocate()
        rig.sent.clear()
        leaf.start(rig.make_ctx())
        leaf.halt(rig.make_ctx())
        self.assertEqual([i.tag for i in rig.sent if i.key == 'c'], ['combat_crouch'])
        rig.watch(2000, **HIT)
        self.assertEqual(rig.posture(), [])                  # U8c: 이동이 일으켜 세운 뒤 5초는 다시 앉지 않는다
        rig.watch(3000, **HIT)
        rig.bb.set('combat_fire_ns', rig.now())              # 진척이 있어 자리 옮기기는 아직 차례가 아니다
        self.assertEqual(rig.posture(), [C_TAP])
        self.assertEqual(self.end_combat(rig), [])
        self.assertEqual(rig.violations, [])
        self.assertEqual(rig.record()['parity'], rig.dog.crouched)

    def test_a_tap_the_game_ignored_then_crouching_again(self):
        rig = DogRig()
        rig.watch(**HIT)
        self.assertEqual(rig.posture(), [C_TAP])
        rig.watch(2500, stance='stand', **HIT)               # 탭이 게임에 먹히지 않아 아이콘이 서 있다
        self.assertEqual(rig.posture(), [C_TAP])
        self.assertEqual(self.end_combat(rig), [])
        self.assertEqual(rig.violations, [])
        self.assertEqual(rig.record()['parity'], rig.dog.crouched)


class TreeTest(unittest.TestCase):
    def names(self, card) -> list:
        return [c.get('name') for c in mission_library(card)['task_mission']['children']]

    def test_registered_through_the_combat_chain(self):
        registry = Registry()
        register_combat_leaves(registry)
        self.assertIsNotNone(registry.get_condition('combat_posture_enabled'))
        self.assertTrue(registry.get_action('combat_posture').instant)

    def test_branch_position(self):
        names = self.names(CCard())
        i = names.index('mission_combat_posture')
        self.assertEqual((names[i - 1], names[i + 1]), ('mission_draw', 'mission_combat'))
        names = self.names(CCard(retreat=False))
        self.assertEqual(names[:3], ['mission_pitch', 'mission_combat_posture', 'mission_combat'])
        self.assertNotIn('mission_combat_posture', self.names(CCard(crouch=False)))

    def test_the_cyberpunk_card(self):
        card = GameCard.load(CARD)
        clause = crouch_clause(card.mission())
        self.assertEqual(clause, CROUCH)
        data = json.loads(CARD.read_text(encoding='utf-8'))
        self.assertIn('U8a', data['mission']['crouch']['note'])
        self.assertEqual(clause['key'], card.control('crouch')['key'])   # HUD 'Crouch [C]'와 같은 키
        names = self.names(card)
        i = names.index('mission_combat_posture')
        self.assertEqual((names[i - 1], names[i + 1]), ('mission_reload', 'mission_skill'))
        del data['mission']['crouch']
        self.assertEqual(self.names(GameCard.from_dict(data)), [n for n in names if n != 'mission_combat_posture'])


if __name__ == '__main__':
    unittest.main()
