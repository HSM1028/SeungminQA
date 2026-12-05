"""도는 교전 붙들기·engage_end by·돌파 문 시험(12-06 U8c, R17). 64~66차(20261206-004207·005108·011102) 교전이 모두 halted였다.
카드·입력·사건 전달은 가짜다.
시험: python -m unittest agent.tests.test_mission_survive"""
import unittest

from agent.runtime.mission_combat import EngageChevron, chevron_engageable, enemy_engageable, pitch_restore_pending
from agent.runtime.mission_relocate import relocate_ready
from agent.runtime.mission_retreat import combat_hold_ready, combat_on, retreat_ready
from agent.tests.test_combat_card import combat_card
from agent.tests.test_mission_combat import CHEV, MISSING, MS, F, FakeCard, R, Rig, S, fire_intents
from agent.tests.test_mission_hitturn import HitRig
from agent.tests.test_mission_relocate import RelocateRig
from agent.tests.test_mission_retreat import RetreatRig
from agent.world.gamecard import validate_card

SURVIVE = {'lost_ms': 1200, 'glitch_ms': 400, 'cyan_streak': 2}


def skull_rig(survive=True, **over) -> Rig:
    """해골 교전을 시작해 100 ms에 한 번 쏜 상태."""
    rig = Rig(FakeCard(**({'survive': dict(SURVIVE)} if survive else {}), **over))
    rig.ready()
    rig.step()
    return rig


def chevron(rig, dt_ms=100, n=2, **sig) -> None:
    """갈매기표 관측 하나를 올리고 MissionMonitor가 쓰는 bb.chevron_track을 흉내 낸다."""
    rig.observe(dt_ms, **{**CHEV, **sig})
    rig.bb.set('chevron_track', {'frame_id': rig.frame, 'n': n, 'x': 0.52, 'y': 0.4})


def chevron_rig(survive=True) -> Rig:
    """갈매기표 교전을 시작해 100 ms에 한 번 쏜 상태(피격은 0 ms)."""
    rig = Rig(FakeCard(**({'survive': dict(SURVIVE)} if survive else {})))
    rig.leaf = EngageChevron()
    chevron(rig, 0)
    rig.bb.set('hit_ns', 0)
    rig.begin()
    chevron(rig)
    rig.tick()
    return rig


def halted_by(rig):
    rig.halt()
    data = rig.kinds('engage_end')[-1][2]
    assert data['reason'] == 'halted', data
    return data['by']


class SkullSurviveTest(unittest.TestCase):
    def test_a_missing_skull_holds_until_survive_lost_ms_without_firing(self):
        rig = skull_rig()
        for _ in range(12):                                   # 200..1300 ms: 마지막으로 본 100 ms에서 1200 ms까지
            rig.observe(enemy_seen=False)
            self.assertTrue(rig.cond())
            self.assertEqual(rig.tick(), (R, []))
        rig.observe(enemy_seen=False)
        self.assertFalse(rig.cond())
        self.assertIs(rig.tick()[0], S)
        self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'lost')
        self.assertNotIn('by', rig.kinds('engage_end')[-1][2])

    def test_without_the_clause_the_old_lost_ms_stays(self):
        rig = skull_rig(survive=False)
        rig.observe(500, enemy_seen=False)
        self.assertTrue(rig.cond())
        rig.observe(enemy_seen=False)
        self.assertFalse(rig.cond())

    def test_the_start_gate_is_not_widened(self):
        rig = Rig(FakeCard(survive=dict(SURVIVE)))
        rig.bb.set('combat_engage', {'last_seen_ns': 0})      # 도는 교전이 없다
        rig.observe(700, enemy_seen=False)
        self.assertFalse(rig.cond())
        rig.observe(reticle_state='cyan')
        self.assertFalse(rig.cond())
        rig.observe(state='x')
        self.assertFalse(rig.cond())

    def test_a_loading_or_unknown_frame_waits_glitch_ms_and_sends_nothing(self):
        rig = skull_rig()
        for _ in range(4):                                    # 200..500 ms
            rig.observe(state='x')
            self.assertTrue(rig.cond())
            self.assertEqual(rig.tick(), (R, []))
        rig.observe(state='x')
        self.assertFalse(rig.cond())
        self.assertIs(rig.tick()[0], F)
        self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'combat_off')
        self.assertEqual(len(fire_intents(rig.all_sent)), 1)

    def test_other_screens_and_combat_off_close_at_once(self):
        def menu(r): r.observe(state='menu')
        def dying(r): r.observe(state='dying')
        def unknown_belief(r): (r.set_class('unknown'), r.observe(state='x'))
        def forbidden(r): (r.bb.set('forbidden', True), r.observe(state='x'))
        def combat_off(r): r.observe(combat=False)
        def glitch_without_combat(r): r.observe(state='x', combat=False)
        def dead(r): r.observe(hp=0)
        def no_ammo(r): (r.bb.set('ammo_empty', True), r.observe())
        for change in (menu, dying, unknown_belief, forbidden, combat_off, glitch_without_combat, dead, no_ammo):
            with self.subTest(change.__name__):
                rig = skull_rig()
                change(rig)
                self.assertFalse(rig.cond())

    def test_one_fine_cyan_frame_does_not_close_but_two_end_with_cyan_without_firing(self):
        rig = skull_rig()
        rig.observe(reticle_state='cyan')
        self.assertTrue(rig.cond())
        self.assertEqual(rig.tick(), (R, []))
        rig.observe(reticle_state='unknown')                  # 청록 뒤 모름: 잠겨 쏘지 않고 기다린다
        self.assertTrue(rig.cond())
        self.assertEqual(rig.tick(), (R, []))
        status, _ = rig.step(reticle_state='cyan')
        self.assertIs(status, S)
        self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'cyan')
        self.assertEqual(len(fire_intents(rig.all_sent)), 1)
        rig.observe(reticle_state='cyan')
        self.assertFalse(rig.cond())

    def test_only_an_unlocking_red_restarts_the_cyan_count(self):
        for streak, after_cyan in ((1, S), (2, R)):
            with self.subTest(streak=streak):
                rig = skull_rig()
                rig.step(reticle_state='cyan')
                rig.observe(reticle_state='red')
                rig.bb.set('reticle_red_streak', {'frame_id': rig.frame, 'n': streak})
                rig.tick()
                self.assertIs(rig.step(reticle_state='cyan')[0], after_cyan)

    def test_without_the_clause_one_fine_cyan_frame_closes(self):
        rig = skull_rig(survive=False)
        rig.observe(reticle_state='cyan')
        self.assertFalse(rig.cond())
        self.assertIs(rig.tick()[0], S)

    def test_reticle_red_without_a_target_fires_from_the_held_leaf_and_cyan_does_not(self):
        for survive, state, expected in ((True, 'red', 1), (True, 'cyan', 0), (False, 'red', 0)):
            with self.subTest(survive=survive, state=state):
                rig = skull_rig(survive=survive, reticle_red={'streak': 2})
                rig.observe(300, enemy_seen=False, reticle_state=state)
                rig.bb.set('reticle_red_streak', {'frame_id': rig.frame, 'n': 2 if state == 'red' else 0})
                status, sent = rig.tick()
                self.assertIs(status, R)
                self.assertEqual(len(fire_intents(sent)), expected)
                self.assertEqual(len(rig.kinds('fire_reticle_red')), expected)


class ChevronSurviveTest(unittest.TestCase):
    def test_a_chevron_whose_streak_restarts_keeps_the_engagement_without_firing(self):
        rig = chevron_rig()
        for _ in range(13):                                   # 200..1400 ms: 연속이 늘 1이다
            chevron(rig, n=1)
            self.assertTrue(chevron_engageable(rig.make_ctx()))
            self.assertEqual(rig.tick(), (R, []))
        self.assertEqual(len(fire_intents(rig.all_sent)), 1)

    def test_a_held_only_engagement_does_not_restart_after_the_budget(self):
        rig = chevron_rig()
        status = R
        for _ in range(40):
            chevron(rig, n=1)
            rig.bb.set('hit_ns', rig.make_ctx().now_ns)       # 피격 문은 열린 채다
            status = rig.tick()[0]
            if status is not R:
                break
        self.assertEqual(rig.kinds('engage_end')[-1][2]['reason'], 'budget')
        chevron(rig, 3000, n=1)                               # 양보 시간 뒤
        rig.bb.set('hit_ns', rig.make_ctx().now_ns)
        self.assertFalse(chevron_engageable(rig.make_ctx()))

    def test_a_vanished_chevron_closes_after_survive_lost_ms(self):
        rig = chevron_rig()
        chevron(rig, 1200, enemy_chevron=False)
        self.assertTrue(chevron_engageable(rig.make_ctx()))
        chevron(rig, enemy_chevron=False)
        self.assertFalse(chevron_engageable(rig.make_ctx()))

    def test_without_the_clause_a_restarted_streak_is_lost(self):
        rig = chevron_rig(survive=False)
        chevron(rig, 600, n=1)
        self.assertFalse(chevron_engageable(rig.make_ctx()))


class EndByTest(unittest.TestCase):
    def test_skull_guard_clauses(self):
        def combat_off(r): r.observe(combat=False)
        def dead(r): r.observe(hp=0)
        def ammo_empty(r): (r.observe(), r.bb.set('ammo_empty', True))
        def not_gameplay(r): (r.set_class('menu'), r.observe(state='menu'))
        def yield_(r): (r.observe(), r.bb.set('combat_engage', dict(r.state(), yield_until_ns=10_000 * MS)))
        def at_cover(r): r.observe(reticle_state='cyan')
        def lost(r): r.observe(600, enemy_seen=False)
        def preempted(r): r.observe()
        for change in (combat_off, dead, ammo_empty, not_gameplay, yield_, at_cover, lost, preempted):
            with self.subTest(change.__name__):
                rig = skull_rig(survive=False)
                change(rig)
                self.assertEqual(halted_by(rig), change.__name__.rstrip('_'))

    def test_chevron_guard_clauses(self):
        def hp_unread(r): chevron(r, hp=MISSING)
        def skull_seen(r): chevron(r, enemy_seen=True)
        def hit_old(r): (chevron(r), r.bb.set('hit_ns', None))
        def lost(r): chevron(r, 600, enemy_chevron=False)
        def preempted(r): chevron(r)
        for change in (hp_unread, skull_seen, hit_old, lost, preempted):
            with self.subTest(change.__name__):
                rig = chevron_rig(survive=False)
                change(rig)
                self.assertEqual(halted_by(rig), change.__name__)

    def test_a_superseded_leaf_reports_preempted(self):
        rig = skull_rig()
        rig.observe(combat=False)
        rig.bb.set('combat_engage', dict(rig.state(), owner=1))
        self.assertEqual(halted_by(rig), 'preempted')


def breakthrough(rig, ahead_ms=1000, **over) -> None:
    rig.bb.set('breakthrough', {'active': True, 'until_ns': int((rig.t_ms + ahead_ms) * MS), **over})


class BreakthroughTest(unittest.TestCase):
    BROKEN = (None, 'x', {}, {'active': True}, {'active': 1, 'until_ns': 10 ** 15}, {'active': True, 'until_ns': 'x'},
              {'active': True, 'until_ns': float('inf')}, {'active': False, 'until_ns': 10 ** 15})

    def test_relocate_does_not_start_or_continue(self):
        rig = RelocateRig()
        rig.at(3000)
        for running in (False, True):
            with self.subTest(running=running):
                rig.bb.set('combat_relocate', {'episode': 0, 'n': 0, 'strafes': 0, 'running': running, 'last_end_ns': None})
                rig.bb.set('breakthrough', None)
                self.assertTrue(relocate_ready(rig.make_ctx()))
                breakthrough(rig)
                self.assertFalse(relocate_ready(rig.make_ctx()))

    def test_retreat_and_standing_hold_wait(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        self.assertTrue(retreat_ready(rig.make_ctx()))
        self.assertTrue(combat_hold_ready(rig.make_ctx()))
        breakthrough(rig)
        self.assertFalse(retreat_ready(rig.make_ctx()))
        self.assertFalse(combat_hold_ready(rig.make_ctx()))
        self.assertTrue(combat_on(rig.make_ctx()))

    def test_hit_turn_does_not_hold(self):
        rig = HitRig()
        rig.arc()
        rig.turn()
        rig.observe(enemy_seen=False)
        self.assertTrue(rig.holding())
        breakthrough(rig)
        self.assertFalse(rig.holding())

    def test_expired_or_malformed_state_changes_nothing(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        breakthrough(rig, ahead_ms=0)
        self.assertTrue(retreat_ready(rig.make_ctx()))
        for state in self.BROKEN:
            with self.subTest(state=state):
                rig.bb.set('breakthrough', state)
                self.assertTrue(retreat_ready(rig.make_ctx()))
                self.assertTrue(combat_hold_ready(rig.make_ctx()))

    def test_engagements_are_not_gated(self):
        rig = Rig()
        rig.observe()
        breakthrough(rig)
        self.assertTrue(enemy_engageable(rig.make_ctx()))


class PitchRestoreTest(unittest.TestCase):
    def test_restore_waits_while_a_move_leaf_of_this_combat_runs(self):
        for name in ('combat_relocate', 'combat_retreat', 'combat_breakaway'):
            for state, ready in (({'episode': 0, 'running': True}, False), ({'episode': 0, 'running': False}, True),
                                 ({'episode': 1, 'running': True}, True)):
                with self.subTest(name=name, state=state):
                    rig = Rig(FakeCard())
                    rig.observe()
                    rig.bb.set('combat_since_ns', 0)
                    rig.bb.set('combat_engage', {'pitch_pending_units': 40})
                    rig.bb.set(name, state)
                    self.assertIs(pitch_restore_pending(rig.make_ctx()), ready)


class CardTest(unittest.TestCase):
    def test_survive_and_crouch_values_are_validated(self):
        self.assertEqual(validate_card(combat_card({'survive': dict(SURVIVE, note='x')})), [])
        for bad in (5, {'lost_ms': 0}, {'glitch_ms': 'x'}, {'cyan_streak': 1.5}):
            with self.subTest(survive=bad):
                self.assertTrue(any('combat.survive' in p for p in validate_card(combat_card({'survive': bad}))))
        for key, bad in (('move_rest_ms', 0), ('hold_move_ms', 'x'), ('low_reads', 1.5)):
            with self.subTest(crouch=key):
                data = combat_card()
                data['mission']['crouch'] = {'key': 'c', key: bad}
                self.assertTrue(any(f'crouch.{key}' in p for p in validate_card(data)))


if __name__ == '__main__':
    unittest.main()
