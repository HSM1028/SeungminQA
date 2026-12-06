"""상황 서명(agent.world.situation_key) 시험: 필드 값 표, 신호 없는 snap, 전역 상수 키, 결정성, from_spec 검사, import 순수성.
시험: python -m unittest agent.tests.test_situation_key"""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace

from agent.world import situation_key as sk
from agent.world.situation_key import KeyParams, situation_key

NOW = 100_000_000_000          # 100 s
ALL_SIX = ('r', 'v', 'd', 't', 's', 'p')


def make_snap(signals=None, **bb):
    snap = {'obs': {'signals': dict(signals or {})}}
    snap.update(bb)
    return snap


def key_of(field, snap, params=None, now_ns=NOW):
    base = params or KeyParams()
    return situation_key(snap, now_ns, KeyParams(base.top_y, base.low_y, base.dist_bins_m, base.stale_ms, (field,)))


class FieldTableTest(unittest.TestCase):
    def test_route(self):
        self.assertEqual(key_of('r', make_snap({'route_visible': True})), 'r1')
        self.assertEqual(key_of('r', make_snap({'route_visible': False})), 'r0')
        self.assertEqual(key_of('r', make_snap({'route_visible': None})), 'rna')
        self.assertEqual(key_of('r', make_snap()), 'rna')

    def test_height_from_floor(self):
        for floor in ('up', 'down', 'same'):
            snap = make_snap({'objective_floor': floor, 'marker_seen': False})
            self.assertEqual(key_of('v', snap), 'v' + floor)

    def test_height_from_marker_when_floor_unknown(self):
        def v(**sig):
            return key_of('v', make_snap(dict({'objective_floor': 'unknown'}, **sig)))
        self.assertEqual(v(marker_seen=False, marker_y=0.5), 'vnone')
        self.assertEqual(v(marker_seen=True, marker_edge='left', marker_y=0.5), 'voff')
        self.assertEqual(v(marker_seen=True, marker_edge='behind', marker_y=0.1), 'voff')
        self.assertEqual(v(marker_seen=True, marker_edge='none', marker_y=0.10), 'vhi')
        self.assertEqual(v(marker_seen=True, marker_edge='none', marker_y=0.40), 'vmid')
        self.assertEqual(v(marker_seen=True, marker_edge='none', marker_y=0.80), 'vlo')
        self.assertEqual(v(marker_seen=True, marker_edge='none', marker_y=0.15), 'vmid')   # 경계는 안쪽
        self.assertEqual(v(marker_seen=True, marker_edge='none', marker_y=0.65), 'vmid')
        self.assertEqual(v(marker_seen=True, marker_edge='none'), 'vnone')                 # marker_y 없음
        self.assertEqual(key_of('v', make_snap({'marker_seen': True, 'marker_y': 0.1})), 'vhi')   # floor 키 없음

    def test_height_uses_params(self):
        params = KeyParams(top_y=0.3, low_y=0.5)
        snap = make_snap({'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.2})
        self.assertEqual(key_of('v', snap, params), 'vhi')
        snap = make_snap({'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.55})
        self.assertEqual(key_of('v', snap, params), 'vlo')

    def test_distance_bins(self):
        def d(m, t_ns=NOW - 1_000_000_000):
            return key_of('d', make_snap(objective_dist={'stable_m': m, 'stable_t_ns': t_ns}))
        self.assertEqual(d(0), 'd0')
        self.assertEqual(d(24), 'd0')
        self.assertEqual(d(25), 'd1')
        self.assertEqual(d(99), 'd1')
        self.assertEqual(d(100), 'd2')
        self.assertEqual(d(299), 'd2')
        self.assertEqual(d(300), 'd3')
        self.assertEqual(d(5000), 'd3')

    def test_distance_na_and_stale(self):
        self.assertEqual(key_of('d', make_snap()), 'dna')
        self.assertEqual(key_of('d', make_snap(objective_dist={'stable_m': None, 'stable_t_ns': NOW})), 'dna')
        self.assertEqual(key_of('d', make_snap(objective_dist={'stable_m': 50, 'stable_t_ns': None})), 'dna')
        self.assertEqual(key_of('d', make_snap(objective_dist='x')), 'dna')
        fresh = make_snap(objective_dist={'stable_m': 50, 'stable_t_ns': NOW - 5_000_000_000})
        self.assertEqual(key_of('d', fresh), 'd1')                                          # 정확히 5초는 아직 신선
        stale = make_snap(objective_dist={'stable_m': 50, 'stable_t_ns': NOW - 5_000_000_001})
        self.assertEqual(key_of('d', stale), 'dna')
        self.assertEqual(key_of('d', stale, KeyParams(stale_ms=6000)), 'd1')

    def test_distance_custom_bins(self):
        params = KeyParams(dist_bins_m=(50,))
        snap = make_snap(objective_dist={'stable_m': 49, 'stable_t_ns': NOW})
        self.assertEqual(key_of('d', snap, params), 'd0')
        snap = make_snap(objective_dist={'stable_m': 50, 'stable_t_ns': NOW})
        self.assertEqual(key_of('d', snap, params), 'd1')

    def test_trend(self):
        def t(delta):
            return key_of('t', make_snap(nav={'last_goal_delta': delta}))
        self.assertEqual(t(-0.3), 't-')
        self.assertEqual(t(0.3), 't+')
        self.assertEqual(t(0), 't0')
        self.assertEqual(t(None), 't0')
        self.assertEqual(key_of('t', make_snap()), 't0')
        self.assertEqual(key_of('t', make_snap(nav={})), 't0')

    def test_stuck(self):
        self.assertEqual(key_of('s', make_snap(stuck=True, blocked=True)), 'sS')
        self.assertEqual(key_of('s', make_snap(stuck=False, blocked=True)), 'sB')
        self.assertEqual(key_of('s', make_snap(stuck=False, blocked=False)), 's0')
        self.assertEqual(key_of('s', make_snap()), 's0')

    def test_previous_choice(self):
        def p(last, ok):
            return key_of('p', make_snap(nav={'last': last, 'last_ok': ok}))
        self.assertEqual(p('follow_route', True), 'pfollow_route+')
        self.assertEqual(p('turn_back', False), 'pturn_back-')
        self.assertEqual(p('wait', None), 'pwait?')
        self.assertEqual(p(None, True), 'pnone')
        self.assertEqual(key_of('p', make_snap()), 'pnone')


class WholeKeyTest(unittest.TestCase):
    def test_example_key(self):
        snap = make_snap({'route_visible': True, 'objective_floor': 'unknown', 'marker_seen': True,
                          'marker_edge': 'none', 'marker_y': 0.05},
                         objective_dist={'stable_m': 400, 'stable_t_ns': NOW - 10_000_000_000},
                         nav={'last_goal_delta': -0.2, 'last': 'follow_route', 'last_ok': False})
        self.assertEqual(situation_key(snap, NOW), 'r1|vhi|dna|s0')                      # 기본 필드는 r v d s
        self.assertEqual(situation_key(snap, NOW, KeyParams(fields=ALL_SIX)), 'r1|vhi|dna|t-|s0|pfollow_route-')

    def test_default_fields_exclude_trend_and_previous_choice(self):
        """P1-1: t·p는 직전 약속 결과로 정해져 실패 직후 키가 바뀐다. 기본 키는 직전 선택·추세가 달라도 같고, 필드 목록으로 켜면 달라진다."""
        self.assertEqual(KeyParams().fields, ('r', 'v', 'd', 's'))
        a = make_snap({'route_visible': True}, nav={'last': 'follow_route', 'last_ok': False, 'last_goal_delta': -1.0})
        b = make_snap({'route_visible': True}, nav={'last': 'wait', 'last_ok': True, 'last_goal_delta': 1.0})
        self.assertEqual(situation_key(a, NOW), situation_key(b, NOW))
        on = KeyParams.from_spec({'fields': ['r', 't', 'p']})
        self.assertNotEqual(situation_key(a, NOW, on), situation_key(b, NOW, on))
        self.assertEqual(situation_key(a, NOW, on), 'r1|t-|pfollow_route-')

    def test_obs_as_object(self):
        snap = {'obs': SimpleNamespace(signals={'route_visible': True})}
        self.assertEqual(situation_key(snap, NOW).split('|')[0], 'r1')

    def test_empty_snap_does_not_raise(self):
        six = KeyParams(fields=ALL_SIX)
        self.assertEqual(situation_key({}, NOW), 'rna|vnone|dna|s0')
        self.assertEqual(situation_key({}, NOW, six), 'rna|vnone|dna|t0|s0|pnone')
        self.assertEqual(situation_key({'obs': None, 'nav': None, 'objective_dist': None}, NOW),
                         'rna|vnone|dna|s0')
        self.assertEqual(situation_key({'obs': None, 'nav': None, 'objective_dist': None}, NOW, six),
                         'rna|vnone|dna|t0|s0|pnone')
        self.assertEqual(situation_key({'obs': SimpleNamespace(), 'nav': 3}, NOW, six), 'rna|vnone|dna|t0|s0|pnone')

    def test_no_fields_is_constant(self):
        params = KeyParams(fields=())
        self.assertEqual(situation_key({}, NOW, params), 'g')
        self.assertEqual(situation_key(make_snap({'route_visible': True}, stuck=True), NOW, params), 'g')

    def test_field_order_and_subset(self):
        snap = make_snap({'route_visible': True}, stuck=True)
        self.assertEqual(situation_key(snap, NOW, KeyParams(fields=('s', 'r'))), 'sS|r1')

    def test_deterministic(self):
        snap = make_snap({'route_visible': False, 'marker_seen': True, 'marker_edge': 'none', 'marker_y': 0.3},
                         blocked=True, nav={'last': 'wait', 'last_ok': True, 'last_goal_delta': 1})
        keys = {situation_key(snap, NOW) for _ in range(5)}
        self.assertEqual(len(keys), 1)

    def test_does_not_mutate_snap(self):
        snap = make_snap({'route_visible': True}, nav={'last': 'wait'}, objective_dist={'stable_m': 5, 'stable_t_ns': NOW})
        before = repr(snap)
        situation_key(snap, NOW)
        self.assertEqual(repr(snap), before)


class FromSpecTest(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(KeyParams.from_spec(None), KeyParams())
        self.assertEqual(KeyParams.from_spec({}), KeyParams())

    def test_values(self):
        p = KeyParams.from_spec({'top_y': 0.2, 'low_y': 0.7, 'dist_bins_m': [10, 50], 'stale_ms': 3000,
                                 'fields': ['p', 'r']})
        self.assertEqual((p.top_y, p.low_y, p.dist_bins_m, p.stale_ms, p.fields), (0.2, 0.7, (10, 50), 3000, ('p', 'r')))
        self.assertEqual(KeyParams.from_spec({'fields': []}).fields, ())

    def test_invalid_raises(self):
        bad = [
            3, 'x', [],
            {'unknown': 1},
            {'top_y': 'a'}, {'top_y': True}, {'top_y': -0.1}, {'low_y': 1.5}, {'top_y': 0.7, 'low_y': 0.3},
            {'top_y': 0.5, 'low_y': 0.5}, {'top_y': float('nan')},
            {'dist_bins_m': []}, {'dist_bins_m': 5}, {'dist_bins_m': [10, 10]}, {'dist_bins_m': [50, 10]},
            {'dist_bins_m': [0, 10]}, {'dist_bins_m': [-5]}, {'dist_bins_m': ['a']},
            {'stale_ms': 0}, {'stale_ms': -1}, {'stale_ms': 'x'}, {'stale_ms': True},
            {'fields': 'rv'}, {'fields': ['r', 'x']}, {'fields': ['r', 'r']}, {'fields': 7},
        ]
        for spec in bad:
            with self.subTest(spec=spec):
                with self.assertRaises(ValueError):
                    KeyParams.from_spec(spec)


class ImportTest(unittest.TestCase):
    def test_only_allowed_imports_and_no_io_calls(self):
        tree = ast.parse(Path(sk.__file__).read_text(encoding='utf-8'))
        names = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        self.assertLessEqual(names, {'__future__', 'dataclasses', 'math', 'typing'})
        called = {node.func.id for node in ast.walk(tree) if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)}
        self.assertFalse(called & {'open', 'print', 'input', 'exec', 'eval', '__import__'})
        attrs = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        self.assertFalse(attrs & {'time', 'monotonic', 'perf_counter', 'sleep', 'Thread', 'read_text', 'write_text'})


if __name__ == '__main__':
    unittest.main()
