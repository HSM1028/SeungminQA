"""mission_retreat 잎 시험: 전투마다 한 번 무기 꺼내기, 겨눌 적이 없을 때 물러나기(돌기·달리기·돌기·서기, 전투마다 상한),
전투 중 제자리 서기 조건. 카드·입력·사건 전달은 가짜다(test_mission_combat의 FakeCard·Rig를 쓴다).
27차(20261205-091606): 전투 시작 뒤 3초 동안 해골이 안 보여 무기를 넣은 채 경로를 달렸고, 첫 탭은 무기를 꺼내는 데 쓰였다.
시험: python -m unittest agent.tests.test_mission_retreat"""
import copy
import unittest

from agent.runtime.leaves import look_units
from agent.runtime.mission_retreat import CombatRetreat, combat_on, draw_weapon, retreat_ready, weapon_draw_pending
from agent.tests.test_mission_combat import MS, FakeCard, Rig, S, F, R

RETREAT = {'run_ms': 3500, 'settle_ms': 1000, 'max_retreats': 3}


class RCard(FakeCard):
    def __init__(self, retreat=True, **kw) -> None:
        super().__init__(**kw)
        if retreat and self._mission is not None:
            self._mission['retreat'] = copy.deepcopy(RETREAT)
        self._controls['sprint'] = {'key': 'shift'}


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


if __name__ == '__main__':
    unittest.main()
