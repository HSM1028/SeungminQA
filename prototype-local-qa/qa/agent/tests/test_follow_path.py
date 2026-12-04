"""follow_path 잎과 메뉴 복귀 가지: 매크로는 전이를 잡은 상태에서만 이어 가고, menu_back 뒤에는 기다린다."""
import unittest
from types import SimpleNamespace

from agent.contracts import Status
from agent.runtime.leaves import FollowPath
from agent.runtime.trees import MENU_BACK_MIN_CONFIDENCE, MENU_BACK_SETTLE_MS, core_library
from agent.tests.simgame import sim_card
from agent.world.gamecard import GameCard

MS = 1_000_000
CLICK = [{'point': [0.125, 0.401]}, {'wait': 400}, {'tap': 'mouse_left', 'ms': 80}]


class World:
    """paused에서 gameplay로 가는 전이 하나(매크로: 가리키기 → 기다리기 → 클릭)."""

    def __init__(self, macro) -> None:
        self.asked = []
        self._macro = macro

    def path_to_class(self, src, cls):
        self.asked.append(src)
        if src == 'paused':
            return [{'from': 'paused', 'to': 'gameplay', 'action': 'resume', 'macro': list(self._macro),
                     'expect_ms': 5000}]
        return None


class Ctx:
    def __init__(self, world) -> None:
        self.now_ns = 0
        self.sent = []
        self.snap = {'belief': SimpleNamespace(state='paused')}
        self.services = {'card': GameCard.from_dict(sim_card()), 'world': world}
        self.actuator = self

    def send(self, intent) -> bool:
        self.sent.append(intent)
        return True

    def at(self, ms, state):
        self.now_ns = ms * MS
        self.snap['belief'] = SimpleNamespace(state=state)


class FollowPathStateTest(unittest.TestCase):
    def run_until(self, ctx, node, steps):
        out = []
        for ms, state in steps:
            ctx.at(ms, state)
            out.append(node.tick(ctx))
        return out

    def test_macro_runs_to_the_end_while_the_state_stays(self):
        ctx, node = Ctx(World(CLICK)), FollowPath('gameplay')
        node.start(ctx)
        self.run_until(ctx, node, [(0, 'paused'), (100, 'paused'), (500, 'paused'), (600, 'paused')])
        self.assertEqual([i.kind for i in ctx.sent], ['point', 'tap'])

    def test_remaining_steps_are_dropped_when_the_state_becomes_a_third_one(self):
        ctx, node = Ctx(World(CLICK)), FollowPath('gameplay')
        node.start(ctx)
        got = self.run_until(ctx, node, [(0, 'paused'), (100, 'dead'), (500, 'dead'), (600, 'dead')])
        self.assertEqual([i.kind for i in ctx.sent], ['point'], '다른 화면에는 클릭을 보내지 않는다')
        self.assertEqual(got[1], Status.RUNNING)
        self.assertEqual(got[2], Status.FAILURE, '다음 틱에 지금 상태(dead)에서 경로를 다시 찾는다. 여기서는 없다')
        self.assertEqual(ctx.services['world'].asked, ['paused', 'dead', 'dead'])

    def test_held_keys_are_released_when_the_macro_is_dropped(self):
        ctx, node = Ctx(World([{'hold': 'w', 'ms': 3000}, {'tap': 'e', 'ms': 80}])), FollowPath('gameplay')
        node.start(ctx)
        self.run_until(ctx, node, [(0, 'paused'), (100, 'dead')])
        self.assertEqual([(i.kind, i.key) for i in ctx.sent], [('hold', 'w'), ('release', 'w')])

    def test_arrival_at_the_expected_state_is_not_treated_as_a_third_state(self):
        ctx, node = Ctx(World(CLICK)), FollowPath('gameplay')
        node.start(ctx)
        got = self.run_until(ctx, node, [(0, 'paused'), (100, 'gameplay')])
        self.assertEqual(got[1], Status.SUCCESS)


class MenuBackSettleTest(unittest.TestCase):
    def test_menu_back_is_followed_by_a_wait_inside_the_cooldown(self):
        """menu_back(Esc) 직후 follow_path가 같은 키를 다시 누르면 닫은 메뉴가 다시 열린다."""
        menu = core_library(GameCard.from_dict(sim_card()))['recover_menu']
        gate = menu['children'][1]
        self.assertEqual(gate['type'], 'Sequence')
        inv = gate['children'][0]
        self.assertEqual((inv['type'], inv['child']['condition'], inv['child']['args']),
                         ('Inverter', 'bb_lt', {'path': 'belief.confidence', 'value': MENU_BACK_MIN_CONFIDENCE}))
        self.assertEqual(MENU_BACK_MIN_CONFIDENCE, 0.6)
        back = gate['children'][1]
        self.assertEqual(back['type'], 'Cooldown')
        self.assertEqual(back['child']['type'], 'Timeout')
        steps = back['child']['child']['children']
        self.assertEqual(back['child']['child']['type'], 'Sequence')
        self.assertEqual(steps[0]['args'], {'name': 'menu_back'})
        self.assertEqual((steps[1]['action'], steps[1]['args']), ('wait', {'ms': MENU_BACK_SETTLE_MS}))
        self.assertGreaterEqual(MENU_BACK_SETTLE_MS, 1000)


if __name__ == '__main__':
    unittest.main()
