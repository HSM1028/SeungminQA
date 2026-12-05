"""mission_retreat 잎 시험: 전투마다 한 번 무기 꺼내기, 겨눌 적이 없을 때 물러나기(돌기·달리기·돌기·서기, 전투마다 상한),
전투 중 제자리 서기 조건. 카드·입력·사건 전달은 가짜다(test_mission_combat의 FakeCard·Rig를 쓴다).
27차(20261205-091606): 전투 시작 뒤 3초 동안 해골이 안 보여 무기를 넣은 채 경로를 달렸고, 첫 탭은 무기를 꺼내는 데 쓰였다.
시험: python -m unittest agent.tests.test_mission_retreat"""
import copy
import unittest

from agent.runtime.leaves import look_units
from agent.runtime.mission_retreat import (CombatRetreat, combat_on, draw_weapon, heal_ready, retreat_ready, tap_heal,
                                           weapon_draw_pending)
from agent.tests.test_mission_combat import MS, FakeCard, Rig, S, F, R

RETREAT = {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3, 'hold_max_ms': 45000}


class RCard(FakeCard):
    def __init__(self, retreat=True, heal=None, hp_number=None, **kw) -> None:
        super().__init__(**kw)
        self._hp_number = hp_number
        if retreat and self._mission is not None:
            self._mission['retreat'] = copy.deepcopy(RETREAT)
            if heal is not None:
                self._mission['retreat']['heal'] = heal
        self._controls['sprint'] = {'key': 'shift'}

    def hp_number(self):
        return self._hp_number


class RetreatRig(Rig):
    def __init__(self, card=None) -> None:
        super().__init__(card or RCard())
        self.leaf = CombatRetreat()
        self.bb.set('combat_since_ns', 0)

    def kinds(self, kind):
        return [d for s, k, d in self.events if k == kind]


class DrawTest(unittest.TestCase):
    def test_one_tap_per_combat(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        self.assertTrue(weapon_draw_pending(rig.make_ctx()))
        self.assertIs(draw_weapon(rig.make_ctx()), S)
        self.assertEqual([(i.kind, i.key, i.tag) for i in rig.sent], [('tap', 'mouse_left', 'draw')])
        self.assertEqual(rig.kinds('weapon_draw'), [{'ms': 100}])
        self.assertFalse(weapon_draw_pending(rig.make_ctx()))
        rig.bb.set('combat_since_ns', 50 * MS)                # 다음 전투
        self.assertTrue(weapon_draw_pending(rig.make_ctx()))

    def test_never_outside_combat_or_gameplay(self):
        for kw, cls in (({'combat': False}, 'gameplay'), ({'combat': 1}, 'gameplay'), ({}, 'menu')):
            with self.subTest(kw=kw, cls=cls):
                rig = RetreatRig()
                rig.set_class(cls)
                rig.observe(**kw)
                self.assertFalse(weapon_draw_pending(rig.make_ctx()))
                self.assertIs(draw_weapon(rig.make_ctx()), F)
                self.assertEqual(rig.sent, [])

    def test_needs_the_retreat_section_and_an_episode(self):
        rig = RetreatRig(RCard(retreat=False))
        rig.observe()
        self.assertFalse(weapon_draw_pending(rig.make_ctx()))
        self.assertFalse(combat_on(rig.make_ctx()))
        rig = RetreatRig()
        rig.bb.set('combat_since_ns', None)
        rig.observe()
        self.assertFalse(weapon_draw_pending(rig.make_ctx()))
        self.assertTrue(combat_on(rig.make_ctx()))


class RetreatTest(unittest.TestCase):
    def test_ready_only_in_combat_without_an_engageable_enemy(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        self.assertTrue(retreat_ready(rig.make_ctx()))
        rig.observe(enemy_seen=True)                          # 해골이 보이면 전투 가지가 맡는다
        self.assertFalse(retreat_ready(rig.make_ctx()))
        rig.observe(combat=False, enemy_seen=False)
        self.assertFalse(retreat_ready(rig.make_ctx()))
        rig.observe(enemy_seen=False)
        rig.bb.set('frame_age_ms', 500)
        self.assertFalse(retreat_ready(rig.make_ctx()))

    def test_a_visible_skull_during_the_yield_is_faced_not_fled(self):
        # Head 12-05: 교전 뒤 양보 중에도 해골이 보이면 등을 돌리지 않고 선다(combat_on)
        rig = RetreatRig()
        rig.observe(enemy_seen=True)
        rig.bb.set('combat_engage', {'last_seen_ns': None, 'yield_until_ns': (rig.t_ms + 800) * MS, 'shots': 0,
                                     'reason': 'budget'})
        ctx = rig.make_ctx()
        self.assertFalse(retreat_ready(ctx))
        self.assertTrue(combat_on(ctx))
        rig.observe(enemy_seen=False)                         # 양보 중 해골이 사라지면 물러난다
        self.assertTrue(retreat_ready(rig.make_ctx()))

    def test_hold_ends_after_hold_max_ms_without_the_skull(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        now = int(rig.t_ms * MS)
        rig.bb.set('combat_seen_ns', now - 44_900 * MS)
        self.assertTrue(combat_on(rig.make_ctx()))
        self.assertTrue(retreat_ready(rig.make_ctx()))
        rig.bb.set('combat_seen_ns', now - 45_000 * MS)                          # 경로·대화·마커 가지가 다시 돈다
        self.assertFalse(combat_on(rig.make_ctx()))
        self.assertFalse(retreat_ready(rig.make_ctx()))
        self.assertFalse(weapon_draw_pending(rig.make_ctx()))
        rig.bb.set('combat_seen_ns', now)                                        # 해골을 다시 보면 서기로 돌아간다
        self.assertTrue(combat_on(rig.make_ctx()))

    def test_a_skull_seen_in_this_combat_holds_instead_of_retreating(self):
        # Head 12-05 U1, 38차 20261205-163408: 엄폐물 뒤로 숨은 적을 0.6초 놓치자 180도 돌아 달렸다
        rig = RetreatRig()
        rig.observe(dt_ms=1000, enemy_seen=False)
        rig.bb.set('combat_seen_ns', int(rig.t_ms * MS))                        # MissionMonitor: 지금 해골을 봤다
        rig.observe(dt_ms=600, enemy_seen=False)
        ctx = rig.make_ctx()
        self.assertFalse(retreat_ready(ctx))
        self.assertTrue(combat_on(ctx))                                          # 제자리 서기 가지가 맡는다
        rig.observe(dt_ms=3300, enemy_seen=False)                                # 본 뒤 3.9초
        self.assertFalse(retreat_ready(rig.make_ctx()))
        rig.observe(dt_ms=100, enemy_seen=False)                                 # 본 뒤 4초: 물러난다
        self.assertTrue(retreat_ready(rig.make_ctx()))

    def test_never_seen_in_this_combat_still_retreats(self):
        rig = RetreatRig()
        rig.bb.set('combat_since_ns', 1000 * MS)
        rig.observe(dt_ms=1000, enemy_seen=False)
        rig.bb.set('combat_seen_ns', 1000 * MS)                                  # 전투 시작 때 MissionMonitor가 쓰는 값(시작 시각)
        rig.observe(dt_ms=100, enemy_seen=False)
        self.assertTrue(retreat_ready(rig.make_ctx()))
        rig.bb.set('combat_engage', {'last_seen_ns': 300 * MS, 'yield_until_ns': None, 'shots': 0, 'reason': 'lost'})
        self.assertTrue(retreat_ready(rig.make_ctx()))                           # 앞 전투에서 본 해골은 치지 않는다

    def test_the_engage_leafs_sighting_counts_too(self):
        # 전투 첫 틱에 해골이 보이면 combat_seen_ns가 시작 시각과 같다: 교전 잎의 last_seen_ns로 본 것을 안다
        rig = RetreatRig()
        rig.bb.set('combat_since_ns', 1000 * MS)
        rig.observe(dt_ms=1000, enemy_seen=False)
        rig.bb.set('combat_seen_ns', 1000 * MS)
        rig.bb.set('combat_engage', {'last_seen_ns': 1000 * MS, 'yield_until_ns': None, 'shots': 1, 'reason': 'lost'})
        rig.observe(dt_ms=1000, enemy_seen=False)                                # lost_ms(500)를 넉넉히 넘겨 이 조건만 본다
        self.assertFalse(retreat_ready(rig.make_ctx()))
        rig.observe(dt_ms=3000, enemy_seen=False)
        self.assertTrue(retreat_ready(rig.make_ctx()))

    def test_a_visible_or_recent_cover_marker_blocks_the_retreat(self):
        # 12-05 Head U2: 갈매기표 없는 마름모(엄폐물 뒤 적)가 보이면 등을 돌리지 않는다. 마지막으로 본 뒤 4초 동안도
        rig = RetreatRig()
        rig.observe(dt_ms=1000, enemy_seen=False, enemy_cover=True)
        self.assertFalse(retreat_ready(rig.make_ctx()))
        self.assertTrue(combat_on(rig.make_ctx()))
        rig.bb.set('combat_cover_ns', int(rig.t_ms * MS))                       # MissionMonitor가 쓴다
        rig.observe(dt_ms=3900, enemy_seen=False, enemy_cover=False)
        self.assertFalse(retreat_ready(rig.make_ctx()))
        rig.observe(dt_ms=100, enemy_seen=False, enemy_cover=False)
        self.assertTrue(retreat_ready(rig.make_ctx()))
        rig.bb.set('combat_since_ns', int(rig.t_ms * MS) - 1 * MS)               # 앞 전투의 마름모는 치지 않는다
        rig.bb.set('combat_cover_ns', int(rig.t_ms * MS) - 2 * MS)
        self.assertTrue(retreat_ready(rig.make_ctx()))

    def test_a_visible_or_recently_engaged_lone_chevron_blocks_the_retreat(self):
        # 12-05 Head U3: 고립 갈매기표(enemy_chevron)도 보이면 등을 돌리지 않는다. engage_chevron이 쓴 chevron_seen_ns 뒤 4초 동안도
        rig = RetreatRig()
        rig.observe(dt_ms=1000, enemy_seen=False, enemy_chevron=True)
        self.assertFalse(retreat_ready(rig.make_ctx()))
        rig.bb.set('combat_engage', {'chevron_seen_ns': int(rig.t_ms * MS)})
        rig.observe(dt_ms=3900, enemy_seen=False, enemy_chevron=False)
        self.assertFalse(retreat_ready(rig.make_ctx()))
        rig.observe(dt_ms=100, enemy_seen=False, enemy_chevron=False)
        self.assertTrue(retreat_ready(rig.make_ctx()))
        rig.observe(dt_ms=100, enemy_seen=False, enemy_chevron=1)                 # True 그 자체만
        self.assertTrue(retreat_ready(rig.make_ctx()))

    def test_turn_run_turn_settle(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        rig.begin()
        self.assertEqual(rig.kinds('retreat_start'), [{'n': 1, 'deg': 180.0, 'src': 'fixed'}])
        half = look_units(rig.card, 180)
        ticks = []
        for _ in range(60):
            rig.sent = []
            status = rig.leaf.tick(rig.make_ctx())
            ticks.append((status, list(rig.sent)))
            if status is not R:
                break
            rig.observe(enemy_seen=False)
        self.assertIs(ticks[-1][0], S)
        moves = [i for _, sent in ticks for i in sent if i.kind == 'move']
        self.assertEqual(sum(i.dx for i in moves[:len(moves) // 2]), half)      # 처음 180도
        self.assertEqual(sum(i.dx for i in moves), 2 * half)                    # 다시 180도
        held = [{i.key for i in sent if i.kind == 'hold'} for _, sent in ticks]
        self.assertEqual(sum(1 for h in held if h == {'w', 'shift'}), 34)       # 3.5초 달리기(돈 틱 다음부터, 임대가 3.5초까지 덮는다)
        self.assertIn(('release', 'w'), [(i.kind, i.key) for _, sent in ticks for i in sent])
        self.assertEqual(rig.kinds('retreat_end'), [{'reason': 'done', 'ms': 4600}])
        self.assertNotIn('tap', [i.kind for i in rig.all_sent])                 # 쏘지 않는다

    def test_combat_off_ends_and_releases(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        rig.begin()
        for _ in range(5):
            rig.leaf.tick(rig.make_ctx())
            rig.observe(enemy_seen=False)
        rig.observe(combat=False)
        rig.sent = []
        self.assertIs(rig.leaf.tick(rig.make_ctx()), F)
        self.assertEqual({(i.kind, i.key) for i in rig.sent}, {('release', 'w'), ('release', 'shift')})
        self.assertEqual(rig.kinds('retreat_end')[-1]['reason'], 'combat_off')

    def test_halt_reports_and_releases(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        rig.begin()
        rig.leaf.tick(rig.make_ctx())
        rig.leaf.halt(rig.make_ctx())
        self.assertEqual(rig.kinds('retreat_end')[-1]['reason'], 'halted')
        self.assertIn(('release', 'w'), [(i.kind, i.key) for i in rig.sent])

    def test_at_most_max_retreats_per_combat(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        for n in range(1, 4):
            self.assertTrue(retreat_ready(rig.make_ctx()))
            leaf = CombatRetreat()
            leaf.start(rig.make_ctx())
            self.assertEqual(rig.kinds('retreat_start')[-1], {'n': n, 'deg': 180.0, 'src': 'fixed'})
            self.assertTrue(retreat_ready(rig.make_ctx()))     # 도는 중에는 상한(3번째에 3/3)을 다시 보지 않는다
            rig.bb.set('frame_age_ms', 500)
            self.assertTrue(retreat_ready(rig.make_ctx()))     # 프레임 하나가 늦어도 끊지 않는다
            rig.bb.set('frame_age_ms', 0)
            leaf.halt(rig.make_ctx())
        self.assertFalse(retreat_ready(rig.make_ctx()))                         # 상한 뒤에는 제자리 서기(combat_on)
        self.assertTrue(combat_on(rig.make_ctx()))
        rig.bb.set('combat_since_ns', 99 * MS)                                  # 새 전투는 다시 센다
        self.assertTrue(retreat_ready(rig.make_ctx()))


class HealTest(unittest.TestCase):
    """12-05 Head: 회복은 물러나기와 떼어 전투 신호가 켜진 뒤 at_ms(+1.5초, +3.0초)에 tap_ms(150) 한 번씩 누른다."""
    HEAL = {'key': 'x', 'max_taps': 2, 'at_ms': [1500, 3000], 'tap_ms': 150}

    def taps(self, rig):
        return [(i.key, i.ms, i.tag) for i in rig.all_sent if i.kind == 'tap']

    def step(self, rig, t_ms):
        rig.t_ms = t_ms
        n = len(rig.kinds('heal_tap'))
        ctx = rig.make_ctx()
        if not heal_ready(ctx):
            return None
        status = tap_heal(ctx)
        return status if len(rig.kinds('heal_tap')) > n or rig.refuse else None

    def test_taps_at_each_time_after_combat_start(self):
        rig = RetreatRig(RCard(heal=self.HEAL))
        rig.observe(enemy_seen=True)
        for t in range(0, 6000, 100):
            self.step(rig, t)
        self.assertEqual(self.taps(rig), [('x', 150, 'heal')] * 2)
        self.assertEqual(rig.kinds('heal_tap'), [{'n': 1, 'ms': 1500, 'by': 'time', 'hp': None},
                                                 {'n': 2, 'ms': 3000, 'by': 'time', 'hp': None}])
        rig.bb.set('combat_since_ns', 10_000 * MS)                              # 새 전투는 다시 센다
        self.assertIsNone(self.step(rig, 11_000))
        self.assertIs(self.step(rig, 11_500), F)                                 # 보내도 FAILURE(뒤 가지를 끊지 않는다)
        self.assertEqual(rig.kinds('heal_tap')[-1], {'n': 1, 'ms': 1500, 'by': 'time', 'hp': None})

    def test_late_tick_taps_once_and_skips_the_passed_time(self):
        rig = RetreatRig(RCard(heal=self.HEAL))
        rig.observe(enemy_seen=False)
        self.assertIs(self.step(rig, 3200), F)                                   # 두 시각이 한꺼번에 지났다
        self.assertIsNone(self.step(rig, 3300))                                  # 연달아 두 번 누르지 않는다
        self.assertEqual(rig.kinds('heal_tap'), [{'n': 1, 'ms': 3200, 'by': 'time', 'hp': None}])

    def test_max_taps_caps_and_defaults(self):
        rig = RetreatRig(RCard(heal={'key': 'x', 'max_taps': 1, 'at_ms': [100, 200, 300]}))
        rig.observe()
        for t in (100, 200, 300, 400):
            self.step(rig, t)
        self.assertEqual(len(rig.kinds('heal_tap')), 1)
        rig = RetreatRig(RCard(heal={'key': 'x'}))                               # 기본 at_ms [1500, 3000], tap_ms 150, max_taps 2
        rig.observe()
        for t in range(0, 5000, 100):
            self.step(rig, t)
        self.assertEqual(self.taps(rig), [('x', 150, 'heal')] * 2)
        self.assertEqual([d['ms'] for d in rig.kinds('heal_tap')], [1500, 3000])

    def test_retreat_start_no_longer_taps(self):
        rig = RetreatRig(RCard(heal=self.HEAL))
        rig.observe(enemy_seen=False)
        CombatRetreat().start(rig.make_ctx())
        self.assertEqual(self.taps(rig), [])

    def test_no_heal_without_the_section_or_outside_combat(self):
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        self.assertIsNone(self.step(rig, 2000))
        self.assertIs(tap_heal(rig.make_ctx()), F)
        for kw, cls in (({'combat': False}, 'gameplay'), ({'combat': 1}, 'gameplay'), ({}, 'menu')):
            with self.subTest(kw=kw, cls=cls):
                rig = RetreatRig(RCard(heal=self.HEAL))
                rig.set_class(cls)
                rig.observe(**kw)
                self.assertIsNone(self.step(rig, 2000))
                self.assertIs(tap_heal(rig.make_ctx()), F)
                self.assertEqual(self.taps(rig), [])
        rig = RetreatRig(RCard(heal=self.HEAL))
        rig.bb.set('combat_since_ns', None)
        rig.observe()
        self.assertIsNone(self.step(rig, 2000))

    def test_refused_tap_is_not_retried_or_reported(self):
        rig = RetreatRig(RCard(heal=self.HEAL))
        rig.refuse = {'tap'}
        rig.observe(enemy_seen=False)
        self.assertIs(self.step(rig, 1500), F)
        rig.refuse = set()
        self.assertIsNone(self.step(rig, 1600))
        self.assertEqual(rig.kinds('heal_tap'), [])
        self.assertEqual(rig.bb.get('combat_retreat')['heals'], 1)


class HpHealTest(unittest.TestCase):
    """12-05 Head(F): 체력 숫자를 읽으면 HP 120(200의 60%) 이하일 때 한 번, 다시 120 이하로 떨어지면 한 번 더(탭 사이 2초 이상)."""
    HEAL = {'key': 'x', 'max_taps': 2, 'at_ms': [1500, 3000], 'tap_ms': 150, 'hp_frac': 0.6, 'min_gap_ms': 2000}
    HPN = {'max_hp': 200}

    def run_hp(self, seq, heal=None):
        """seq: [(t_ms, hp|None)]. 각 시각에 관측을 올리고 회복 가지를 한 번 돈다."""
        rig = RetreatRig(RCard(heal=heal or self.HEAL, hp_number=self.HPN))
        for t, hp in seq:
            rig.t_ms = t
            rig.observe(dt_ms=0, enemy_seen=True, hp=hp)
            ctx = rig.make_ctx()
            if heal_ready(ctx):
                self.assertIs(tap_heal(ctx), F)              # 늘 FAILURE(뒤 가지를 끊지 않는다)
        return rig

    def taps(self, rig):
        return [(d['ms'], d['by'], d['hp']) for d in rig.kinds('heal_tap')]

    def test_no_tap_at_full_hp_then_tap_at_the_threshold(self):
        # 33차 20261205-110337 전투1: 200 -> 163 -> 125 -> 89(탭) -> 156(+66) -> 103(다시 탭)
        rig = self.run_hp([(100, 200), (600, 163), (1200, 125), (1800, 89), (2400, 89), (2800, 156), (3400, 156),
                           (4000, 103), (4400, 103)])
        self.assertEqual(self.taps(rig), [(1800, 'hp', 89), (4000, 'hp', 103)])
        self.assertEqual([i.ms for i in rig.all_sent if i.tag == 'heal'], [150, 150])

    def test_second_tap_waits_min_gap(self):
        rig = self.run_hp([(1000, 100), (1500, 150), (2000, 90), (2900, 80), (3100, 70)])
        self.assertEqual(self.taps(rig), [(1000, 'hp', 100), (3100, 'hp', 70)])

    def test_second_tap_when_the_heal_did_not_lift_over_the_threshold_but_hp_fell_again(self):
        # 40 + 66 = 106: 문턱 위로 못 올라갔지만 다시 맞아 앞 탭 때 HP(40)보다 낮아졌다
        rig = self.run_hp([(1000, 40), (2000, 106), (3200, 106), (3600, 30)])
        self.assertEqual(self.taps(rig), [(1000, 'hp', 40), (3600, 'hp', 30)])

    def test_no_second_tap_while_hp_stays_at_the_healed_level_under_the_threshold(self):
        rig = self.run_hp([(1000, 40), (2000, 106), (3200, 106), (5000, 100)])
        self.assertEqual(self.taps(rig), [(1000, 'hp', 40)])

    def test_unreadable_hp_falls_back_to_the_time_schedule(self):
        rig = self.run_hp([(t, None) for t in range(0, 4000, 100)])
        self.assertEqual(self.taps(rig), [(1500, 'time', None), (3000, 'time', None)])

    def test_hp_rule_then_unreadable_uses_only_the_time_slots_not_yet_passed(self):
        rig = self.run_hp([(1000, 100), (1600, None), (2000, None), (3000, None)])
        self.assertEqual(self.taps(rig), [(1000, 'hp', 100), (3000, 'time', None)])

    def test_time_fallback_also_waits_min_gap_after_an_hp_tap(self):
        # 12-05 reviewer: HP 탭 바로 뒤 못 읽게 되면 시각 칸이 곧바로 두 번째 충전을 쓰던 틈
        rig = self.run_hp([(1400, 100), (3000, None), (3200, None), (3400, None)])
        self.assertEqual(self.taps(rig), [(1400, 'hp', 100), (3400, 'time', None)])

    def test_hp_zero_does_not_tap(self):
        rig = self.run_hp([(1000, 0), (1600, 0), (3200, 0)])
        self.assertEqual(self.taps(rig), [])

    def test_slots_passed_while_hp_was_readable_are_not_used_by_the_fallback(self):
        # 가득 찬 HP를 읽는 동안 +1.5·+3.0초가 지났으면 못 읽게 돼도 가득 찬 HP에서 시각 탭을 내지 않는다
        rig = self.run_hp([(100, 200), (1600, 200), (3100, 200), (3200, None), (3300, None), (6000, None)])
        self.assertEqual(self.taps(rig), [])

    def test_max_taps_and_safety_still_hold(self):
        rig = self.run_hp([(1000, 50), (3500, 40), (6000, 20), (9000, 10)])
        self.assertEqual(len(rig.kinds('heal_tap')), 2)
        rig = RetreatRig(RCard(heal=self.HEAL, hp_number=self.HPN))
        rig.set_class('menu')
        rig.observe(hp=50)
        self.assertFalse(heal_ready(rig.make_ctx()))
        rig = RetreatRig(RCard(heal=self.HEAL, hp_number=self.HPN))
        rig.observe(combat=False, hp=50)
        self.assertFalse(heal_ready(rig.make_ctx()))

    def test_without_the_hp_number_section_the_signal_is_ignored(self):
        rig = RetreatRig(RCard(heal=self.HEAL))
        for t in range(0, 2000, 100):
            rig.t_ms = t
            rig.observe(dt_ms=0, hp=50)
            ctx = rig.make_ctx()
            if heal_ready(ctx):
                tap_heal(ctx)
        self.assertEqual([d['by'] for d in rig.kinds('heal_tap')], ['time'])


class ConfirmHealTest(unittest.TestCase):
    """12-06 U15: heal.confirm_reads가 있으면 시각 탭 없이 새 관측의 원시 읽기 hp_read가 150(200의 75%) 이하인 읽기 2번에 누른다."""
    HEAL = {'key': 'x', 'max_taps': 2, 'at_ms': [1500, 3000], 'tap_ms': 150, 'hp_frac': 0.75, 'min_gap_ms': 8000,
            'confirm_reads': 2, 'read_gap_ms': 5000}
    HPN = {'max_hp': 200}

    def make(self, hp_number=HPN, **over) -> RetreatRig:
        return RetreatRig(RCard(heal={**self.HEAL, **over}, hp_number=hp_number))

    @staticmethod
    def step(rig, t_ms) -> None:
        """관측을 올리지 않고 t_ms에 회복 가지를 한 번 돈다."""
        rig.t_ms = t_ms
        ctx = rig.make_ctx()
        if heal_ready(ctx):
            tap_heal(ctx)

    def feed(self, rig, t_ms, read, hp=None, **sig) -> None:
        rig.t_ms = t_ms
        rig.observe(dt_ms=0, hp=hp, hp_read=read, **sig)
        self.step(rig, t_ms)

    def run_reads(self, seq, **over) -> list:
        """seq: [(t_ms, hp_read) 또는 (t_ms, hp_read, 확정 hp)]. 낸 탭의 (ms, by, hp)."""
        rig = self.make(**over)
        for row in seq:
            self.feed(rig, *row)
        self.assertEqual(len([i for i in rig.all_sent if i.tag == 'heal']), len(rig.kinds('heal_tap')))
        return [(d['ms'], d['by'], d['hp']) for d in rig.kinds('heal_tap')]

    def test_no_time_tap_after_a_death_screen_zero_and_unreadable_frames(self):
        # 20261206-025539 77.6·79.2초: 앞 읽기 0(죽음 화면) 뒤 못 읽는 채 전투 +1.5·+3.0초
        self.assertEqual(self.run_reads([(100, 0), (1500, None), (1600, None), (3000, None), (6000, None)]), [])

    def test_a_single_low_read_does_not_tap(self):
        self.assertEqual(self.run_reads([(1000, None), (1500, 143), (1600, None), (3000, None)]), [])

    def test_a_dropped_digit_held_over_several_frames_does_not_tap(self):
        # 20261206-003127 77999초부터: 170·171·165 뒤 16이 2.5초, 15, 다시 170
        seq = [(1000, 170), (1500, 171), (2000, 165)] + [(2500 + 500 * i, 16) for i in range(6)]
        self.assertEqual(self.run_reads(seq + [(5500, 15), (6000, 170)]), [])
        # 같은 판 78006초: 16, 못 읽음, 15
        self.assertEqual(self.run_reads([(1000, 170), (1500, 16), (2000, None), (2500, 15)]), [])

    def test_a_drop_with_the_same_digits_or_within_the_ratio_still_taps(self):
        for low in (100, 40):
            with self.subTest(low=low):
                self.assertEqual(self.run_reads([(1000, 170), (1500, low), (2000, low)]), [(2000, 'read', low)])

    def test_a_short_read_counts_after_the_gap_or_a_zero(self):
        self.assertEqual(self.run_reads([(1000, 170), (6100, 16), (6600, 16)]), [(6600, 'read', 16)])
        self.assertEqual(self.run_reads([(1000, 170), (1500, 0), (2000, 16), (2500, 16)]), [(2500, 'read', 16)])

    def test_two_low_reads_tap_once_even_with_unreadable_frames_between(self):
        self.assertEqual(self.run_reads([(1000, 150), (1500, None), (2000, 120), (2100, 120), (2200, 120)]),
                         [(2000, 'read', 120)])

    def test_a_high_or_zero_read_between_restarts_the_count(self):
        for between in (151, 200, 0):
            with self.subTest(between=between):
                self.assertEqual(self.run_reads([(1000, 100), (1500, between), (2000, 100)]), [])

    def test_reads_further_apart_than_read_gap_do_not_add_up(self):
        self.assertEqual(self.run_reads([(1000, 100), (6001, 100)]), [])
        self.assertEqual(self.run_reads([(1000, 100), (6000, 100)]), [(6000, 'read', 100)])
        self.assertEqual(self.run_reads([(1000, 100), (6001, 100), (7000, 100)]), [(7000, 'read', 100)])

    def test_the_second_tap_waits_min_gap(self):
        seq = [(1000, 100), (2000, 100), (3000, 60), (4000, 50), (9000, 50), (9900, 50)]
        self.assertEqual(self.run_reads(seq), [(2000, 'read', 100)])
        self.assertEqual(self.run_reads(seq + [(10000, 50)]), [(2000, 'read', 100), (10000, 'read', 50)])

    def test_the_second_tap_needs_a_high_read_since_or_a_lower_read(self):
        same = [(1000, 100), (2000, 100), (10000, 100), (11000, 100)]
        self.assertEqual(self.run_reads(same), [(2000, 'read', 100)])
        self.assertEqual(self.run_reads(same + [(12000, 90)]), [(2000, 'read', 100), (12000, 'read', 90)])
        armed = [(1000, 100), (2000, 100), (3000, 200), (10000, 140), (11000, 140)]
        self.assertEqual(self.run_reads(armed), [(2000, 'read', 100), (11000, 'read', 140)])

    def test_old_low_reads_do_not_tap_after_read_gap(self):
        seq = [(1000, 100), (2000, 100), (8000, 50), (9000, 50), (14001, None)]
        self.assertEqual(self.run_reads(seq), [(2000, 'read', 100)])

    def test_the_same_frame_counts_once(self):
        rig = self.make()
        self.feed(rig, 1000, 100)
        for t in (1100, 1200, 1500, 3000):
            self.step(rig, t)
        self.assertEqual(rig.kinds('heal_tap'), [])
        self.feed(rig, 3100, 100)
        self.assertEqual([d['ms'] for d in rig.kinds('heal_tap')], [3100])

    def test_a_confirmed_zero_hp_does_not_tap(self):
        self.assertEqual(self.run_reads([(1000, 100, 0), (1500, 100, 0), (2000, 100, 0)]), [])

    def test_confirm_reads_one_taps_on_the_first_low_read(self):
        self.assertEqual(self.run_reads([(1000, 100)], confirm_reads=1), [(1000, 'read', 100)])

    def test_nothing_outside_combat_and_a_new_combat_counts_from_zero(self):
        rig = self.make()
        for t in (1000, 1500):
            self.feed(rig, t, 100, combat=False)
        self.assertEqual(rig.kinds('heal_tap'), [])
        self.feed(rig, 2000, 100)
        rig.bb.set('combat_since_ns', 2500 * MS)
        self.feed(rig, 3000, 100)
        self.assertEqual(rig.kinds('heal_tap'), [])
        self.feed(rig, 3500, 100)
        self.assertEqual([d['ms'] for d in rig.kinds('heal_tap')], [1000])

    def test_without_the_hp_number_section_nothing_is_tapped(self):
        rig = self.make(hp_number=None)
        for t in (1000, 1500, 3000, 3500):
            self.feed(rig, t, 100)
        self.assertEqual(rig.kinds('heal_tap'), [])


class DepthRetreatTest(unittest.TestCase):
    """12-05 Head U7: cover_cues의 retreat_open_deg(retreat_open이 0.4보다 클 때)로 돌고, 없거나 0.4 이하면 고정 180도다."""

    @staticmethod
    def rig(deg=None, open_=None, yaw=None, depth_yaw=None, age_ms=0, view=True) -> RetreatRig:
        rig = RetreatRig()
        rig.observe(enemy_seen=False)
        if view:
            rig.bb.set('view', {'t_ns': int(rig.t_ms * MS) - int(age_ms * MS)})
            rig.bb.set('retreat_open_deg', deg)
            rig.bb.set('retreat_open', open_)
            rig.bb.set('depth_yaw_deg', depth_yaw)
        if yaw is not None:
            rig.look_dx_total = yaw                                               # actuator.look_dx_total(마우스 단위)
        return rig

    @staticmethod
    def turns(rig) -> list:
        """돌기 의도의 가로 합을 처음 돌기, 돌아오기로 가른다(틱마다 한 번씩 보낸다)."""
        out = []
        for _ in range(60):
            rig.sent = []
            status = rig.leaf.tick(rig.make_ctx())
            moves = [i.dx for i in rig.sent if i.kind == 'move']
            if moves:
                out.append(sum(moves))
            if status is not R:
                break
            rig.observe(enemy_seen=False)
        return out

    def test_a_clear_back_direction_replaces_the_fixed_180(self):
        rig = self.rig(-120.0, 0.7)
        rig.begin()
        self.assertEqual(rig.kinds('retreat_start'), [{'n': 1, 'deg': -120.0, 'src': 'depth'}])
        self.assertEqual(self.turns(rig), [look_units(rig.card, -120.0), look_units(rig.card, 120.0)])   # 처음 -120, 돌아올 때 +120
        self.assertEqual(rig.kinds('retreat_end')[-1]['reason'], 'done')

    def test_the_openness_must_be_above_0_4(self):
        for name, kw, depth in (('0.4', dict(deg=-120.0, open_=0.4), False), ('0.39', dict(deg=-120.0, open_=0.39), False),
                                ('0.41', dict(deg=-120.0, open_=0.41), True), ('open None', dict(deg=-120.0, open_=None), False),
                                ('deg None', dict(deg=None, open_=0.9), False), ('no view', dict(view=False), False),
                                ('stale view', dict(deg=-120.0, open_=0.9, age_ms=1001), False)):
            with self.subTest(name):
                rig = self.rig(**kw)
                rig.begin()
                start = rig.kinds('retreat_start')[0]
                self.assertEqual((start['deg'], start['src']), (-120.0, 'depth') if depth else (180.0, 'fixed'))
                if not depth:
                    self.assertEqual(self.turns(rig), [look_units(rig.card, 180)] * 2)           # 기존 동작: 두 번 모두 +180

    def test_the_body_yaw_is_passed_to_correct_the_bearing(self):
        # 프레임 때 yaw 0, 지금 yaw 90도(마우스 900 / 도당 10): 방위 -170 -> wrap180(-170 + (0 - 90)) = 100
        rig = self.rig(-170.0, 0.8, yaw=900, depth_yaw=0.0)
        rig.begin()
        self.assertEqual((rig.kinds('retreat_start')[0]['deg'], rig.kinds('retreat_start')[0]['src']), (100.0, 'depth'))
        self.assertEqual(self.turns(rig), [look_units(rig.card, 100.0), look_units(rig.card, -100.0)])
        for name, kw in (('no look_dx_total', dict(yaw=None, depth_yaw=0.0)), ('no depth_yaw_deg', dict(yaw=900, depth_yaw=None))):
            with self.subTest(name):
                rig = self.rig(-170.0, 0.8, **kw)
                rig.begin()
                self.assertEqual(rig.kinds('retreat_start')[0]['deg'], -170.0)                 # 보정 없음

    def test_a_corrected_bearing_inside_90_falls_back_to_the_fixed_180(self):
        # 리뷰 P2-1: 프레임 뒤 몸이 돌아 보정한 방위가 앞쪽 반원(|각| < 90)이 되면 적 쪽으로 달릴 수 있어 고정 각을 쓴다
        # 프레임 때 yaw 0, 지금 yaw +15도(마우스 150 / 도당 10): -95 -> wrap180(-95 - 15) = -110(그대로 씀), +95 -> 80(고정 180)
        rig = self.rig(-95.0, 0.8, yaw=150, depth_yaw=0.0)
        rig.begin()
        self.assertEqual((rig.kinds('retreat_start')[0]['deg'], rig.kinds('retreat_start')[0]['src']), (-110.0, 'depth'))
        rig = self.rig(95.0, 0.8, yaw=150, depth_yaw=0.0)
        rig.begin()
        self.assertEqual((rig.kinds('retreat_start')[0]['deg'], rig.kinds('retreat_start')[0]['src']), (180.0, 'fixed'))
        rig = self.rig(90.0, 0.8)                                                  # 정확히 90은 뒤쪽 반원 경계: 쓴다
        rig.begin()
        self.assertEqual(rig.kinds('retreat_start')[0]['src'], 'depth')
        rig = self.rig(-170.0, 0.8, yaw=True, depth_yaw=0.0)                                   # bool은 정수로 치지 않는다
        rig.begin()
        self.assertEqual(rig.kinds('retreat_start')[0]['deg'], -170.0)

    def test_the_yaw_uses_the_card_units_per_degree(self):
        rig = RetreatRig(RCard(units_per_degree=20))
        rig.observe(enemy_seen=False)
        rig.bb.set('view', {'t_ns': int(rig.t_ms * MS)})
        for k, v in (('retreat_open_deg', -170.0), ('retreat_open', 0.8), ('depth_yaw_deg', 0.0)):
            rig.bb.set(k, v)
        rig.look_dx_total = 900                                                              # 900 / 20 = 45도
        rig.begin()
        self.assertEqual(rig.kinds('retreat_start')[0]['deg'], -215.0 + 360.0)               # wrap180(-170 - 45) = 145


if __name__ == '__main__':
    unittest.main()
