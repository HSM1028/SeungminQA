"""DamageReflex(mission_damage) 시험: 피해 근거(화상 아이콘, 체력 막대가 새로 뜸), 전투 신호와의 경계, 창·쉼, 풀림.
카드·블랙보드는 가짜이고 시계는 직접 올린다. 시험: python -m unittest agent.tests.test_mission_damage"""
import unittest

from agent.contracts import Belief, Blackboard, Observation
from agent.runtime.mission_damage import TURN_MS, DamageReflex, damage_reflex_enabled, window_ms

MS = 1_000_000
NOW = 100_000 * MS
WINDOW = 1500 + TURN_MS + 2500


class TCard:
    def __init__(self, mission) -> None:
        self._mission = mission

    def mission(self):
        return self._mission


def card(**over) -> TCard:
    return TCard({'damage': {'back_ms': 1500, 'forward_ms': 2500, 'refractory_ms': 6000, **over}})


class DamageReflexTest(unittest.TestCase):
    def setUp(self) -> None:
        self.make()

    def make(self, **over) -> None:
        self.events = []
        self.bb = Blackboard()
        self.d = DamageReflex(card(**over), lambda src, kind, data: self.events.append((src, kind, data)))
        self.t = 0                                    # ms

    def tick(self, dt_ms=100, cls='gameplay', burn=False, bar=False, combat=False) -> None:
        self.t += dt_ms
        now = NOW + self.t * MS
        self.bb.set('belief', Belief(cls, cls, 0, 1, 1.0))
        self.bb.set('obs', Observation(now, self.t, cls, 1.0, {'combat': combat, 'burn_cue': burn, 'hp_bar': bar}))
        self.d.update(self.bb.snapshot(), now, self.bb)

    def wait(self, ms, **kw) -> None:
        for _ in range(ms // 100):
            self.tick(**kw)

    def active(self) -> bool:
        return self.bb.get('damage_reflex')['active']

    def kinds(self, kind):
        return [d for s, k, d in self.events if k == kind]

    # ------------------------------------------------------------ 시작

    def test_enabled_only_with_the_section(self):
        self.assertTrue(damage_reflex_enabled(card()))
        self.assertFalse(damage_reflex_enabled(TCard({'talk_hold': {}})))
        self.assertFalse(damage_reflex_enabled(TCard(None)))
        self.assertFalse(damage_reflex_enabled(object()))
        self.assertEqual(window_ms(card().mission()['damage']), WINDOW)

    def test_burn_icon_starts(self):
        self.wait(1000)
        self.assertFalse(self.active())
        self.tick(burn=True)
        self.assertTrue(self.active())
        self.assertEqual(self.kinds('damage_reflex_start'), [{'cause': 'burn'}])
        self.assertEqual(self.bb.get('damage_reflex'), {'active': True, 'cause': 'burn', 'since_ns': NOW + 1100 * MS})

    def test_health_bar_appearing_starts_but_a_bar_already_up_does_not(self):
        # 막대는 체력이 차오르는 동안 떠 있다(26차 298초에도). 떠 있는 것만으로는 피해가 아니다
        self.wait(3000, bar=True)
        self.assertFalse(self.active())
        self.make()
        self.wait(1000, bar=False)
        self.tick(bar=True)
        self.assertEqual(self.kinds('damage_reflex_start'), [{'cause': 'hp_bar'}])

    def test_bar_appearing_inside_refractory_is_not_remembered(self):
        self.tick(bar=False)
        self.tick(burn=True)
        self.wait(WINDOW)
        self.assertFalse(self.active())
        self.tick(bar=True)                            # 쉼 안에 뜬 막대
        self.wait(7000, bar=True)                      # 쉼이 끝나도 막대는 이미 떠 있었다
        self.assertEqual(len(self.kinds('damage_reflex_start')), 1)

    def test_no_start_outside_gameplay_or_in_combat(self):
        # 전투 중 피해는 기존 전투 가지가 맡는다
        self.tick(cls='dialog', burn=True)
        self.tick(cls='cutscene', burn=True)
        self.tick(burn=True, combat=True)
        self.assertFalse(self.active())
        self.assertEqual(self.events, [])

    # ------------------------------------------------------------ 창·쉼

    def test_window_then_refractory_then_again(self):
        self.tick(burn=True)
        self.wait(WINDOW - 100, burn=True)             # 반사 중의 근거는 창을 늘리지 않는다
        self.assertTrue(self.active())
        self.tick(burn=True)
        self.assertFalse(self.active())
        self.assertEqual(self.kinds('damage_reflex_end'), [{'reason': 'done', 'ms': WINDOW}])
        self.wait(5900, burn=True)                     # 불을 벗어난 뒤에도 남은 화상 아이콘에 다시 물러나지 않는다
        self.assertFalse(self.active())
        self.tick(burn=True)
        self.assertTrue(self.active())
        self.assertEqual(self.d.stats(), {'starts': {'burn': 2}, 'ends': {'done': 1}, 'active': True})

    def test_combat_releases(self):
        self.tick(burn=True)
        self.wait(1000)
        self.tick(combat=True)
        self.assertFalse(self.active())
        self.assertEqual(self.kinds('damage_reflex_end'), [{'reason': 'combat', 'ms': 1100}])

    def test_leaving_gameplay_releases(self):
        self.tick(burn=True)
        self.tick(cls='death')
        self.assertFalse(self.active())
        self.assertEqual(self.kinds('damage_reflex_end')[-1]['reason'], 'left')

    def test_bad_inputs_are_ignored(self):
        self.bb.set('obs', None)
        self.d.update(self.bb.snapshot(), NOW, self.bb)
        self.assertEqual(self.bb.get('damage_reflex'), {'active': False, 'cause': None, 'since_ns': None})
        self.bb.set('obs', Observation(NOW, 0, 'gameplay', 1.0, {'burn_cue': 1, 'hp_bar': 'x'}))
        self.bb.set('belief', Belief('gameplay', 'gameplay', 0, 1, 1.0))
        self.d.update(self.bb.snapshot(), NOW, self.bb)
        self.assertFalse(self.active())


if __name__ == '__main__':
    unittest.main()
