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
        self.assertEqual(rig.kinds('retreat_start'), [{'n': 1}])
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
            self.assertEqual(rig.kinds('retreat_start')[-1], {'n': n})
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


if __name__ == '__main__':
    unittest.main()
