"""미니맵 경로 따라가기 잎의 조립 시험. 가상 게임 위에서 Agent의 루트 트리·신호·통계가 이어지는지 본다.
경로 신호는 extra_signals의 가짜로 넣는다(카드 신호를 덮어쓴다). 시험: python -m unittest agent.tests.test_route_wiring"""
import copy
import functools
import json
import unittest
from pathlib import Path

from agent.bt import default_registry, validate_tree
from agent.contracts import Frame
from agent.perception.minimap_route import RouteParams, detect_route
from agent.perception.registry import flatten
from agent.runtime import trees
from agent.runtime.agent import Agent
from agent.runtime.landmark_leaves import register_landmark_leaves
from agent.runtime.leaves import register_runtime_leaves
from agent.runtime.mission_combat import register_combat_leaves
from agent.runtime.route_leaves import register_route_leaves
from agent.runtime.route_slm import RouteSlmAgent
from agent.runtime.skills import register_skill_leaves
from agent.tests import test_minimap_route as mr
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.tests.test_route_slm import route_card as slm_route_card
from agent.tests.test_runtime_agent import Rig
from agent.world.gamecard import GameCard

MINIMAP = [0.85, 0.035, 0.969, 0.27]
CYBERPUNK = Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077'


def route_spec() -> dict:
    return copy.deepcopy(mr.SPEC)


def card_with_route() -> dict:
    card = sim_card()
    card['screen'] = {'hud_rois': {'minimap': list(MINIMAP)}}
    card['perception'] = {'minimap_route': route_spec()}
    return card


class FakeRoute:
    """경로 신호 대역. visible·bearing을 시험이 바꾼다."""

    def __init__(self, visible: bool = True, bearing: float = 30.0) -> None:
        self.visible = visible
        self.bearing = bearing

    def __call__(self, image) -> dict:
        return {'route_visible': self.visible, 'route_bearing': self.bearing}


def route_rig(visible: bool = True, bearing: float = 30.0, **kw) -> tuple:
    fake = FakeRoute(visible, bearing)
    return Rig(card_with_route(), extra_signals=[fake], **kw), fake


def route_moves(intents) -> list:
    return [i for i in intents if i.kind == 'move' and i.tag == 'route']


def root_names(agent) -> list:
    return [c.get('name') for c in trees.build_root(agent.card, agent.library)['children']]


class CardWithoutRouteTest(unittest.TestCase):
    def test_no_route_branch_no_signal_no_stats(self):
        rig = Rig()
        rig.run(10)
        self.assertNotIn('route', root_names(rig.agent))
        signals = rig.agent.bb.get('obs').signals
        self.assertNotIn('route_visible', signals)
        self.assertNotIn('route_bearing', signals)
        self.assertIsNone(rig.agent.report()['route'])
        self.assertIsNone(rig.agent.route_stats)
        self.assertEqual(route_moves(rig.game.intents), [])
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_follow_route_subtree_is_registered_and_valid_anyway(self):
        rig = Rig()
        self.assertIn('follow_route', rig.agent.library)
        spec = trees.build_root(rig.agent.card, rig.agent.library)
        self.assertEqual(validate_tree(spec, rig.agent.registry, rig.agent.library), [])


class CardWithRouteTest(unittest.TestCase):
    def test_card_signal_comes_first_and_tree_has_the_guard(self):
        rig = Rig(card_with_route())                      # 가짜를 넣지 않았다: 카드의 신호가 가상 화면에서 경로를 못 찾는다
        rig.run(5)
        self.assertIn('route', root_names(rig.agent))
        signals = rig.agent.bb.get('obs').signals
        self.assertIs(signals['route_visible'], False)
        self.assertEqual(signals['route_bearing'], 0.0)
        self.assertEqual(rig.agent.report()['perception']['errors'], 0)
        self.assertEqual(rig.agent.report()['route'], {})
        self.assertEqual(route_moves(rig.game.intents), [])

    def test_caller_signal_overrides_the_card_signal(self):
        rig, _ = route_rig(True, 30.0)
        rig.run(3)
        signals = rig.agent.bb.get('obs').signals
        self.assertIs(signals['route_visible'], True)
        self.assertEqual(signals['route_bearing'], 30.0)

    def test_visible_route_sends_route_moves_and_forward(self):
        rig, _ = route_rig(True, 30.0, x=50.0)
        rig.run(10)
        moves = route_moves(rig.game.intents)
        self.assertTrue(moves)
        self.assertTrue(all(i.dx > 0 for i in moves))
        self.assertTrue([i for i in rig.game.intents if i.kind == 'hold' and i.key == 'w' and i.tag == 'forward'])
        report = rig.agent.report()
        self.assertGreater(report['route']['moves'], 0)
        self.assertGreater(report['route']['accepted'], 0)
        self.assertEqual(report['route']['moves'], len(moves))
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))
        json.dumps(report['route'])

    def test_branch_signal_reaches_the_leaf(self):
        branches = {'route_branches': [30.0, -40.0, 150.0]}
        rig = Rig(card_with_route(), extra_signals=[FakeRoute(True, 30.0), lambda image: dict(branches)], x=50.0)
        rig.run(10)
        self.assertEqual(rig.agent.bb.get('obs').signals['route_branches'], [30.0, -40.0, 150.0])
        report = rig.agent.report()
        self.assertIn('alt', report['route'])
        self.assertGreater(report['route']['accepted'], 0)
        self.assertTrue(route_moves(rig.game.intents))
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))

    def test_report_route_is_a_copy(self):
        rig, _ = route_rig(True, 30.0, x=50.0)
        rig.run(5)
        got = rig.agent.report()['route']
        got['moves'] = -1
        self.assertNotEqual(rig.agent.report()['route']['moves'], -1)

    def test_hidden_route_falls_to_the_default_gameplay_subtree_and_comes_back(self):
        rig, fake = route_rig(True, 30.0, x=50.0)
        rig.run(10)
        n_moves = len(route_moves(rig.game.intents))
        self.assertGreater(n_moves, 0)
        fake.visible = False
        rig.run(1)
        n = len(rig.game.intents)
        rig.run(40)                                       # 기본 gameplay(explore_forward)가 돈다
        later = rig.game.intents[n:]
        self.assertEqual(route_moves(later), [])
        self.assertTrue([i for i in later if i.kind == 'move' and i.tag == 'look'])
        fake.visible = True
        n = len(rig.game.intents)
        rig.run(5)
        self.assertTrue(route_moves(rig.game.intents[n:]))

    def test_menu_beats_the_route_branch(self):
        rig, _ = route_rig(True, 30.0, x=50.0)
        rig.run(10)
        self.assertTrue(route_moves(rig.game.intents))
        rig.game.state = 'paused'
        rig.game.accept_escape = False                    # 메뉴가 닫히지 않는다: 복귀 가지가 계속 앞선다
        in_menu = 0
        for _ in range(15):
            n = len(rig.game.intents)
            rig.run(1)
            if rig.agent.bb.get('belief').state_class == 'menu':
                in_menu += 1
                self.assertEqual(route_moves(rig.game.intents[n:]), [])
        self.assertGreater(in_menu, 5)

    def test_one_route_move_per_frame(self):
        rig, _ = route_rig(True, 30.0, x=50.0)
        for _ in range(8):
            n = len(rig.game.intents)
            rig.run(1)
            self.assertLessEqual(len(route_moves(rig.game.intents[n:])), 1)
        rig.game.freeze_capture()
        rig.run(1)                                        # 멈춘 프레임이 처음 관측되는 틱
        n = len(rig.game.intents)
        rig.run(1)                                        # 같은 frame_id가 이어진다(프레임 나이 200 ms, 눈먼 문턱 안)
        self.assertEqual(route_moves(rig.game.intents[n:]), [])           # 시점은 한 번만 돌린다(걷기 hold는 틱마다 갱신한다)
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_blocked_route_turns_away_and_walks_before_steering_again(self):
        """경로 쪽이 벽이다: 막힘 신호가 서면 방향을 틀고 ROUTE_DETOUR_MS 동안 경로 조향 없이 돌아다닌다."""
        rig, _ = route_rig(True, 2.0, x=96.0)             # 데드존 안의 각도: 벽으로 곧장 걷는다
        for _ in range(40):
            n = len(rig.game.intents)
            rig.run(1)
            turned = [i for i in rig.game.intents[n:] if i.kind == 'move' and i.tag == 'look']
            if turned:
                break
        self.assertTrue(turned, '막힘 신호 뒤에 turn_away가 나와야 한다')
        self.assertGreater(rig.agent.bump.count, 0)
        n = len(rig.game.intents)
        rig.run(int(trees.ROUTE_DETOUR_MS / 100) - 2)     # 돌아가는 동안
        detour = rig.game.intents[n:]
        self.assertEqual(route_moves(detour), [])
        self.assertTrue([i for i in detour if i.kind == 'hold' and i.key == 'w'])
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def detour_rig(self, jump: bool, bearing: float = 2.0) -> Rig:
        card = card_with_route()
        card['perception']['minimap_route']['detour'] = {
            'bout_ms': 5000, 'step_deg': 40, 'max_deg': 120, 'flip_deg': 500, 'walk_ms': 1000}
        if not jump:
            del card['controls']['jump']
        return Rig(card, extra_signals=[FakeRoute(True, bearing)], x=96.0)

    def test_blocked_route_with_detour_card_turns_in_place_with_detour_moves_and_walks(self):
        """카드에 detour가 있으면 막혔을 때 잎이 제자리에서 돌고(tag detour) 걷는다. BT의 turn_away(look)는 나오지 않는다."""
        rig = self.detour_rig(jump=False)
        for _ in range(40):
            n = len(rig.game.intents)
            rig.run(1)
            turned = [i for i in rig.game.intents[n:] if i.kind == 'move' and i.tag == 'detour']
            if turned:
                break
        self.assertTrue(turned, '막힘 신호 뒤에 detour 이동이 나와야 한다')
        self.assertGreater(rig.agent.bump.count, 0)
        n = len(rig.game.intents)
        rig.run(8)
        after = rig.game.intents[n:]
        self.assertEqual(route_moves(after), [])
        self.assertEqual([i for i in rig.game.intents if i.kind == 'move' and i.tag == 'look'], [])
        self.assertTrue([i for i in after if i.kind == 'hold' and i.key == 'w'])
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_blocked_route_with_detour_and_jump_card_jumps_first_then_turns(self):
        rig = self.detour_rig(jump=True)
        for _ in range(80):
            rig.run(1)
            if [i for i in rig.game.intents if i.kind == 'move' and i.tag == 'detour']:
                break
        seq = [i.tag for i in rig.game.intents if i.tag in ('jump', 'detour')]
        self.assertEqual(seq[0], 'jump')
        self.assertIn('detour', seq)
        self.assertEqual([i for i in rig.game.intents if i.kind == 'move' and i.tag == 'look'], [])
        self.assertEqual(rig.agent.report()['tree_errors'], 0)

    def test_follow_route_tree_has_no_detour_branch_when_the_card_has_a_detour(self):
        rig = self.detour_rig(jump=False)
        spec = trees.build_root(rig.agent.card, rig.agent.library)
        self.assertEqual(validate_tree(spec, rig.agent.registry, rig.agent.library), [])
        follow = rig.agent.library['follow_route']
        self.assertEqual([c['type'] for c in follow['child']['children']], ['Action'])

    def test_stuck_branch_preempts_the_route_branch(self):
        rig, fake = route_rig(True, 2.0, x=96.0, trap=True)   # 데드존 안의 각도: 돌지 않고 앞으로만 간다
        for _ in range(80):
            rig.run(1)
            if rig.agent.bb.get('stuck'):
                break
        self.assertTrue(rig.agent.bb.get('stuck'))
        fake.bearing = 30.0                                # 막힌 채 경로가 돌라고 해도
        n = len(rig.game.intents)
        rig.run(3)
        self.assertTrue(rig.agent.bb.get('stuck'))
        self.assertEqual(route_moves(rig.game.intents[n:]), [])
        self.assertIn('s', [i.key for i in rig.game.intents if i.kind in ('tap', 'hold')])   # 사다리의 첫 칸: 뒤로


class FakeSource:
    def __init__(self, clock, image) -> None:
        self.clock = clock
        self.image = image
        self.n = 0

    def latest(self):
        self.n += 1
        return Frame(self.n, self.clock(), self.image)


class RouteSlmDetectorTest(unittest.TestCase):
    def test_partial_detector_runs_one_tick_without_error(self):
        card = slm_route_card()
        card['perception'] = {'minimap_route': route_spec()}
        card = GameCard.from_dict(card)
        spec = card.minimap_route()
        img = mr.blank()
        mr.draw_arrow(img)
        mr.draw_line(img, [(80, 88), (130, 38)])
        clock = FakeClock()
        game = SimGame(clock)
        agent = RouteSlmAgent(card, FakeSource(clock, img), game, clock=clock,
                              detector=functools.partial(detect_route, params=RouteParams.from_spec(spec)))
        clock.advance(100)
        agent.tick()
        moves = [i for i in game.intents if i.kind == 'move']
        self.assertTrue(moves)
        self.assertGreater(moves[0].dx, 0)
        self.assertEqual(agent.ticks, 1)


class CyberpunkCardTest(unittest.TestCase):
    def test_route_guard_sits_right_before_the_default_gameplay_subtree(self):
        data = flatten(json.loads((CYBERPUNK / 'gamecard.json').read_text(encoding='utf-8')))[0]
        card = GameCard.from_dict(data, CYBERPUNK)
        self.assertIsNotNone(card.minimap_route())
        library = trees.core_library(card)
        spec = trees.build_root(card, library)
        children = spec['children']
        names = [c.get('name') for c in children]
        self.assertEqual(names.count('route'), 1)
        i = names.index('route')
        self.assertEqual(i, len(children) - 2)
        self.assertEqual(children[i + 1], trees.subtree(trees.default_subtree(card, 'gameplay', library)))
        self.assertEqual(children[i], trees.guard('route', trees.cond('bb_true', path='obs.signals.route_visible'),
                                                   trees.subtree('follow_route')))
        registry = default_registry()
        register_runtime_leaves(registry)
        register_skill_leaves(registry)
        register_landmark_leaves(registry)
        register_route_leaves(registry)
        register_combat_leaves(registry)              # 카드의 돌파 절이 루트 stuck 가지 조건을 바꾼다(R17)
        self.assertEqual(validate_tree(spec, registry, library), [])


class FollowRouteTimeoutTest(unittest.TestCase):
    """follow_route의 Timeout: 잎이 위협 멈춤·지켜보기 동안 RUNNING이라(51차: R7 멈춤이 서브트리 진입 25.0초에 잘렸다) 카드에 threat가 있으면 그만큼 늘린다."""

    def ms(self, mutate=None) -> float:
        data = flatten(json.loads((CYBERPUNK / 'gamecard.json').read_text(encoding='utf-8')))[0]
        if mutate is not None:
            mutate(data['perception']['minimap_route'])
        follow = trees._follow_route(GameCard.from_dict(data, CYBERPUNK))
        self.assertEqual(follow['type'], 'Timeout')
        return follow['ms']

    def test_threat_with_watch_adds_hold_ms_and_watch_max_ms(self):
        spec = flatten(json.loads((CYBERPUNK / 'gamecard.json').read_text(encoding='utf-8')))[0]['perception']['minimap_route']
        self.assertIn('watch', spec['threat'])
        self.assertEqual(self.ms(), 25_000 + spec['threat']['hold_ms'] + spec['threat']['watch']['max_ms'])

    def test_threat_without_watch_adds_only_hold_ms(self):
        self.assertEqual(self.ms(lambda s: s['threat'].pop('watch')), 25_000 + 8000)

    def test_no_threat_keeps_25_seconds(self):
        self.assertEqual(self.ms(lambda s: s.pop('threat')), 25_000)

    def test_both_follow_route_shapes_get_the_same_value(self):
        with_detour = self.ms()
        without_detour = self.ms(lambda s: (s.pop('detour'), s.pop('scan', None)))   # scan은 detour가 있어야 한다(R9)
        self.assertEqual(with_detour, without_detour)
        self.assertEqual(self.ms(lambda s: (s.pop('detour'), s.pop('scan', None), s.pop('threat'))), 25_000)


if __name__ == '__main__':
    unittest.main()
