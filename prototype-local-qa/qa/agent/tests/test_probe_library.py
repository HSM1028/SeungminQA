"""탐침 라이브러리 시험: 스펙 생성과 검증, 가지를 적재해 끝까지 틱."""
import copy
import json
import unittest
from pathlib import Path

from agent.bt import (
    BehaviorTree, TickContext, default_registry, load_tree, validate_tree,
)
from agent.contracts import Belief, Blackboard, Intent, Observation
from agent.probe.director import ProbeDirector
from agent.probe.leaves import register_probe_leaves
from agent.probe.library import PROBE_KINDS, build_probe, probe_branch, probe_library
from agent.world.gamecard import GameCard

ARENA = Path(__file__).resolve().parents[2] / 'games' / 'arena' / 'gamecard.json'
PLACE = '0123456789abcdef'


def arena_data():
    with open(ARENA, encoding='utf-8') as f:
        return json.load(f)


def make_card(allowed=None, max_ms=None, jump=False):
    d = copy.deepcopy(arena_data())
    if jump:
        d['controls']['jump'] = {'key': 'space'}
        d['capabilities']['jump'] = True
    if allowed is not None:
        d['rules']['probe']['allowed'] = list(allowed)
    if max_ms is not None:
        d['rules']['probe']['max_ms'] = max_ms
    return GameCard.from_dict(d)


def registry():
    reg = default_registry()
    register_probe_leaves(reg)
    return reg


def collect(spec, key, out):
    """스펙 안의 모든 노드를 돌며 Action 인자를 모은다."""
    if isinstance(spec, dict):
        if spec.get('type') == 'Action' and spec.get('action') == key:
            out.append(spec['args'])
        for v in spec.values():
            collect(v, key, out)
    elif isinstance(spec, list):
        for v in spec:
            collect(v, key, out)
    return out


class FakeActuator:
    def __init__(self):
        self.intents = []

    def send(self, intent):
        self.intents.append(intent)
        return True

    def release_all(self):
        self.intents.append(Intent('release_all'))

    def stopped(self):
        return False


class TestBuild(unittest.TestCase):
    def test_arena_library(self):
        card = GameCard.load(ARENA)
        lib = probe_library(card)
        self.assertEqual(set(lib), {'probe_wall_rub', 'probe_corner_wedge', 'probe_interact_spam'})
        self.assertNotIn('probe_jump_spam', lib)
        reg = registry()
        for name, spec in lib.items():
            self.assertEqual(validate_tree(spec, reg, lib), [], name)
        self.assertEqual(validate_tree(probe_branch(card), reg, lib), [])

    def test_jump_card_builds_jump_spam(self):
        card = make_card(allowed=PROBE_KINDS, jump=True)
        lib = probe_library(card)
        self.assertEqual(set(lib), {f'probe_{k}' for k in PROBE_KINDS})
        reg = registry()
        for name, spec in lib.items():
            self.assertEqual(validate_tree(spec, reg, lib), [], name)
        jumps = collect(lib['probe_jump_spam'], 'tap', [])
        self.assertTrue(len([a for a in jumps if a['key'] == 'space']) >= 2)

    def test_none_when_control_missing(self):
        card = GameCard.load(ARENA)  # 점프 없음
        self.assertIsNone(build_probe('jump_spam', card, 6000))
        self.assertIsNone(build_probe('nope', card, 6000))
        d = arena_data()
        d['controls']['left'] = None
        card2 = GameCard.from_dict(d)
        self.assertIsNone(build_probe('corner_wedge', card2, 6000))
        self.assertIsNotNone(build_probe('wall_rub', card2, 6000))
        d['controls']['forward'] = None
        d.pop('map', None)                       # 지도(자기 입력으로 위치 추정)는 전진 키가 있어야 한다
        card3 = GameCard.from_dict(d)
        self.assertIsNone(build_probe('wall_rub', card3, 6000))
        self.assertIsNotNone(build_probe('interact_spam', card3, 6000))

    def test_library_only_allowed(self):
        card = make_card(allowed=['wall_rub'], jump=True)
        self.assertEqual(set(probe_library(card)), {'probe_wall_rub'})
        self.assertEqual(probe_library(make_card(allowed=[])), {})

    def test_root_timeout_and_length_fit(self):
        card = make_card(allowed=PROBE_KINDS, jump=True)
        for kind in PROBE_KINDS:
            for max_ms in (1000, 6000, 20000):
                spec = build_probe(kind, card, max_ms)
                self.assertEqual(spec['type'], 'Timeout')
                self.assertEqual(spec['ms'], max_ms)
                waits = sum(a['ms'] for a in collect(spec, 'wait', []))
                self.assertLessEqual(waits, max_ms, (kind, max_ms))
                self.assertTrue(collect(spec, 'probe_mark', []))

    def test_wall_rub_turns_both_ways(self):
        spec = build_probe('wall_rub', GameCard.load(ARENA), 6000)
        dxs = [a['dx'] for a in collect(spec, 'move', [])]
        self.assertTrue(any(x > 0 for x in dxs) and any(x < 0 for x in dxs))
        self.assertEqual(sum(dxs), 0)
        holds = collect(spec, 'hold', [])
        self.assertEqual([h['key'] for h in holds], ['w'])

    def test_branch_shape(self):
        card = GameCard.load(ARENA)
        b = probe_branch(card)
        self.assertEqual(b['type'], 'ReactiveSequence')
        self.assertEqual(b['children'][0]['condition'], 'probe_due')
        inner = b['children'][1]
        self.assertEqual(inner['type'], 'Sequence')
        self.assertEqual(inner['children'][0]['action'], 'probe_begin')
        self.assertEqual(inner['children'][-1]['action'], 'probe_finish')

    def test_branch_without_kinds_is_valid(self):
        card = make_card(allowed=[])
        b = probe_branch(card)
        self.assertEqual(validate_tree(b, registry(), probe_library(card)), [])


class Rig:
    """감독과 가지를 틱하는 시험 틀. 매 틱 update 다음 BT."""

    def __init__(self, card, root, library, **director_kw):
        self.events = []
        self.act = FakeActuator()
        self.director = ProbeDirector(card, lambda s, k, d: self.events.append((s, k, dict(d))),
                                      **director_kw)
        self.bb = Blackboard({'mode': 'progress'})
        self.set_world('gameplay', 0.5)
        self.tree = BehaviorTree(load_tree(root, registry(), library))

    def set_world(self, state_class, motion, place=PLACE):
        self.bb.set('belief', Belief(state_class, state_class, 0, 1, 1.0))
        self.bb.set('obs', Observation(0, 1, state_class, 1.0, {'motion': motion, 'place': place}))

    def tick(self, now_ns):
        snap = self.bb.snapshot()
        self.director.update(snap, now_ns)
        ctx = TickContext(self.bb, snap, now_ns, self.act, lambda s, k, d: None,
                          {'probe': self.director})
        return self.tree.tick(ctx)

    def kinds(self, kind):
        return [d for _, k, d in self.events if k == kind]

    def keys(self, down_kind, key):
        return [i for i in self.act.intents if i.kind == down_kind and i.key == key]


class TestBranchRun(unittest.TestCase):
    def run_branch(self, kind, jump=False):
        card = make_card(allowed=[kind], max_ms=6000, jump=jump)
        lib = probe_library(card)
        rig = Rig(card, probe_branch(card), lib)
        t = 0
        for _ in range(400):
            rig.tick(t)
            t += 50_000_000
            if rig.kinds('probe_start') and rig.bb.get('mode') == 'progress':
                break
        rig.tick(t)  # 복귀 확인
        return rig

    def test_each_kind_runs_to_the_end(self):
        for kind in PROBE_KINDS:
            with self.subTest(kind=kind):
                rig = self.run_branch(kind, jump=True)
                starts = rig.kinds('probe_start')
                self.assertEqual(len(starts), 1)
                self.assertEqual(starts[0]['kind'], kind)
                self.assertGreaterEqual(len(rig.kinds('probe_action')), 4)
                self.assertEqual(rig.bb.get('mode'), 'progress')
                self.assertIsNone(rig.bb.get('probe'))
                ends = rig.kinds('probe_end')
                self.assertEqual(len(ends), 1)
                self.assertTrue(ends[0]['returned'])
                self.assertEqual(ends[0]['reason'], 'done')
                self.assertLessEqual(ends[0]['ms'], 6000)
                if kind != 'interact_spam':
                    self.assertTrue(rig.keys('hold', 'w'))
                    self.assertTrue(rig.keys('release', 'w'))
                    last_w = [x for x in rig.act.intents if x.key == 'w'][-1]
                    self.assertEqual(last_w.kind, 'release')  # 끝나면 앞으로 걷기를 뗀다
                else:
                    self.assertTrue(rig.keys('tap', 'e'))

    def test_corner_wedge_alternates_strafe_keys(self):
        rig = self.run_branch('corner_wedge')
        taps = [i.key for i in rig.act.intents if i.kind == 'tap']
        self.assertEqual(taps[:4], ['a', 'd', 'a', 'd'])

    def test_wall_rub_sends_both_look_directions(self):
        rig = self.run_branch('wall_rub')
        moves = [i.dx for i in rig.act.intents if i.kind == 'move']
        self.assertTrue(any(x > 0 for x in moves) and any(x < 0 for x in moves))

    def test_action_events_carry_kind_and_ids(self):
        rig = self.run_branch('jump_spam', jump=True)
        start = rig.kinds('probe_start')[0]
        for a in rig.kinds('probe_action'):
            self.assertEqual(a['id'], start['id'])
            self.assertEqual(a['kind'], 'jump_spam')
        self.assertIn('space', [a['key'] for a in rig.kinds('probe_action')])
        self.assertTrue(all(s == 'probe' for s, _, _ in rig.events))

    def test_timeout_still_finishes(self):
        # 서브트리가 시간 초과로 실패해도 probe_finish가 불려 진행 모드로 돌아온다
        card = make_card(allowed=['wall_rub'], max_ms=6000)
        lib = probe_library(card)
        lib['probe_wall_rub']['ms'] = 300  # 일부러 짧게
        rig = Rig(card, probe_branch(card), lib)
        t = 0
        for _ in range(60):
            rig.tick(t)
            t += 50_000_000
        self.assertEqual(rig.bb.get('mode'), 'progress')
        self.assertTrue(rig.keys('release', 'w'))
        self.assertEqual(len(rig.kinds('probe_start')), 1)

    def test_preempt_by_recovery_branch_releases_forward_same_tick(self):
        card = make_card(allowed=['wall_rub'], max_ms=6000)
        lib = probe_library(card)
        recovery = {'type': 'Sequence', 'children': [
            {'type': 'Condition', 'condition': 'state_class_is', 'args': {'cls': 'menu'}},
            {'type': 'Action', 'action': 'tap', 'args': {'key': 'escape', 'ms': 80}}]}
        root = {'type': 'ReactiveFallback', 'children': [recovery, probe_branch(card)]}
        self.assertEqual(validate_tree(root, registry(), lib), [])
        rig = Rig(card, root, lib)
        t = 0
        for _ in range(8):
            rig.tick(t)
            t += 50_000_000
        self.assertEqual(rig.bb.get('mode'), 'probe')
        self.assertTrue(rig.keys('hold', 'w'))
        self.assertFalse(rig.keys('release', 'w'))
        before = len(rig.act.intents)
        rig.set_world('menu', 0.0)
        rig.tick(t)  # 믿음이 메뉴로 바뀐 틱
        same_tick = rig.act.intents[before:]
        self.assertTrue([i for i in same_tick if i.kind == 'release' and i.key == 'w'])
        self.assertTrue([i for i in same_tick if i.kind == 'tap' and i.key == 'escape'])
        # 다음 틱 update가 선점으로 끝낸 것으로 처리한다
        t += 50_000_000
        rig.tick(t)
        self.assertEqual(rig.bb.get('mode'), 'progress')
        self.assertIsNone(rig.bb.get('probe'))
        t += 11_000_000_000
        rig.tick(t)
        ends = rig.kinds('probe_end')
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]['reason'], 'preempted')
        self.assertFalse(ends[0]['returned'])


if __name__ == '__main__':
    unittest.main()
