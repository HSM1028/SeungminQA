"""Navigator(nav-core) 시험. 가짜 시계는 now_ns를 직접 늘리고, 메모리는 PlaceStore 실물을 감싼 호출 횟수 세기와 통계만 주는 가짜 둘 다 쓴다."""
import ast
import math
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

from agent.runtime import navigator
from agent.runtime.navigator import (CHOICES, DEFAULT_COMMIT_MS, MOVE_CHOICES, MS, NavInputs, NavParams, Navigator,
                                     read_inputs)
from agent.world.place_memory import ChoiceStats, PlaceStore, RewardWeights

W = RewardWeights(goal=1.0, floor=1.0, new_place=0.0, stuck=1.0)
S = 1_000_000_000


def params(**kw):
    """모든 약속 1초, 최소 유지 0.5초, 사전값 없음."""
    base = dict(priors={}, commit_ms={c: 1000.0 for c in CHOICES}, commit_min_ms=500.0)
    base.update(kw)
    return NavParams(**base)


def const_key(snap, now_ns):
    return 'k'


class CountingMemory:
    """PlaceStore 실물을 감싸 호출 횟수와 기록을 센다."""

    def __init__(self, store=None):
        self.store = store if store is not None else PlaceStore('game', 'map', None, W)
        self.calls = {'locate_key': 0, 'visit': 0, 'record': 0, 'choice_stats': 0}
        self.records = []

    def locate_key(self, key):
        self.calls['locate_key'] += 1
        return self.store.locate_key(key)

    def visit(self, pid):
        self.calls['visit'] += 1
        self.store.visit(pid)

    def record(self, pid, choice, outcome):
        self.calls['record'] += 1
        self.records.append((pid, choice, outcome))
        self.store.record(pid, choice, outcome)

    def choice_stats(self, pid):
        self.calls['choice_stats'] += 1
        return self.store.choice_stats(pid)


class StubMemory:
    """통계만 주는 가짜(저장소 없음)."""

    def __init__(self, stats):
        self.stats = stats
        self.calls = {'locate_key': 0, 'visit': 0, 'record': 0, 'choice_stats': 0}

    def locate_key(self, key):
        self.calls['locate_key'] += 1
        return 'k:' + key

    def visit(self, pid):
        self.calls['visit'] += 1

    def record(self, pid, choice, outcome):
        self.calls['record'] += 1

    def choice_stats(self, pid):
        self.calls['choice_stats'] += 1
        return self.stats


class CountingKeyer:
    def __init__(self, key='k'):
        self.key = key
        self.n = 0

    def __call__(self, snap, now_ns):
        self.n += 1
        return self.key


class H:
    """가짜 시계 하니스: step마다 now를 dt ms 늘리고 update를 부른다."""

    def __init__(self, nav):
        self.nav = nav
        self.t = 0
        self.events = []
        self._dist = None

    def step(self, dt=100, owner=None, body_failed=False, **kw):
        self.t += int(dt * MS)
        m = kw.get('objective_dist_m')
        if m is not None and 'objective_dist_t_ns' not in kw:
            # 확정값이 바뀌면 새로 확정된 것(새 stable_t_ns), 같은 값이면 같은 확정값의 재읽기
            if self._dist is None or self._dist[0] != m:
                self._dist = (m, self.t)
            kw['objective_dist_t_ns'] = self._dist[1]
        cmd = self.nav.update(NavInputs(now_ns=self.t, **kw), owner, body_failed)
        self.events.extend(cmd.events)
        return cmd

    def repeat(self, n, **kw):
        cmd = None
        for _ in range(n):
            cmd = self.step(**kw)
        return cmd

    def starts(self):
        return [e['data'] for e in self.events if e['kind'] == 'nav_start']

    def ends(self, choice=None):
        return [e['data'] for e in self.events if e['kind'] == 'nav_end' and (choice is None or e['data']['choice'] == choice)]


def new(p=None, memory=None, keyer=const_key):
    return H(Navigator(p if p is not None else params(), memory, keyer))


# ------------------------------------------------------------------ 집합·매개변수

class ChoicesTest(unittest.TestCase):
    def test_closed_set_of_six(self):
        self.assertEqual(CHOICES, ('follow_route', 'go_to_marker', 'find_way_up', 'explore_unvisited', 'turn_back', 'wait'))
        self.assertNotIn('press_interact', CHOICES)
        self.assertTrue(set(MOVE_CHOICES) <= set(CHOICES))
        self.assertEqual(set(DEFAULT_COMMIT_MS), set(CHOICES))
        self.assertEqual(set(NavParams().priors), set(CHOICES))


class ParamsTest(unittest.TestCase):
    def test_defaults(self):
        p = NavParams()
        self.assertEqual([p.commit(c) for c in CHOICES], [20000.0, 20000.0, 30000.0, 15000.0, 5000.0, 3000.0])
        self.assertEqual((p.commit_min_ms, p.preempt_max_ms, p.tabu_ms, p.ucb_c), (6000.0, 3000.0, 20000.0, 0.5))
        self.assertEqual((p.motion_ok, p.move_min_frac, p.move_min_samples), (0.03, 0.2, 5))
        self.assertEqual(p.weights, RewardWeights(goal=1.0, floor=1.0, new_place=0.0, stuck=1.0))
        self.assertEqual(p.min_ms('wait'), 3000.0)
        self.assertEqual(p.min_ms('follow_route'), 6000.0)
        self.assertEqual((p.cross_weight, p.cross_cap), (1.0, 1.0))
        self.assertEqual(p.prior('wait')[1] < p.prior('follow_route')[1], True)

    def test_default_dicts_not_shared(self):
        a, b = NavParams(), NavParams()
        self.assertIsNot(a.commit_ms, b.commit_ms)
        a.commit_ms['wait'] = 1.0
        self.assertEqual(DEFAULT_COMMIT_MS['wait'], 3000.0)

    def test_from_spec(self):
        p = NavParams.from_spec({'tabu_ms': 5000, 'commit_ms': {'wait': 2000, 'bogus': 5}, 'cross': {'weight': 2, 'cap': 3},
                                 'priors': {'wait': {'n': 2, 'mean': -0.5}}, 'motion_ok': 0.05, 'reward': {'goal': 2},
                                 'move_min_samples': 7, 'key': {'fields': 'rs'}})
        self.assertEqual(p.tabu_ms, 5000.0)
        self.assertEqual(p.commit('wait'), 2000.0)
        self.assertEqual(p.commit('turn_back'), 5000.0)
        self.assertEqual((p.cross_weight, p.cross_cap), (2.0, 3.0))
        self.assertEqual(p.prior('wait'), (2.0, -0.5))
        self.assertEqual(p.motion_ok, 0.05)
        self.assertEqual(p.weights, RewardWeights(goal=2.0, floor=1.0, new_place=0.0, stuck=1.0))
        self.assertEqual(p.move_min_samples, 7)
        self.assertEqual(p.key, {'fields': 'rs'})

    def test_from_spec_ignores_bad_values(self):
        p = NavParams.from_spec({'tabu_ms': -1, 'ucb_c': 'x', 'commit_ms': {'wait': 5}, 'priors': {'wait': {'n': 99, 'mean': 0}}})
        self.assertEqual(p, NavParams())
        self.assertEqual(NavParams.from_spec(None), NavParams())

    def test_check(self):
        self.assertEqual(NavParams.check({}), [])
        self.assertEqual(len(NavParams.check([])), 1)
        out = '\n'.join(NavParams.check({'tabu_ms': -1, 'commit_ms': {'bogus': 1}, 'priors': {'wait': {'n': 9}}, 'key': 3,
                                         'cross': {'x': 1}, 'move_min_samples': 2.5}))
        for part in ('mission.nav.tabu_ms', 'commit_ms.bogus', 'priors.wait.n', 'priors.wait.mean', 'mission.nav.key',
                     'cross.x', 'move_min_samples'):
            self.assertIn(part, out)
        self.assertEqual(NavParams.check({'tabu_ms': 100, 'commit_ms': {'wait': 3000}, 'cross': {'weight': 1, 'cap': 1},
                                          'priors': {'wait': {'n': 1, 'mean': 0}}, 'reward': {'goal': 1}, 'key': {}}), [])


# ------------------------------------------------------------------ 입력 읽기

def snap_of(now, **over):
    sig = {'combat': False, 'route_visible': True, 'marker_seen': False, 'objective_floor': 'up', 'self_motion': 0.1}
    sig.update(over.pop('signals', {}))
    snap = {'belief': NS(state_class='gameplay'), 'obs': NS(signals=sig), 'stuck': False, 'blocked': True, 'forbidden': False,
            'objective': {'id': 'q1', 'text': 't'}, 'objective_dist': {'stable_m': 120, 'stable_t_ns': now - S},
            'upper_escape': {'active': True}}
    snap.update(over)
    return snap


class ReadInputsTest(unittest.TestCase):
    def test_reads_fields(self):
        now = 10 * S
        inp = read_inputs(snap_of(now), now)
        self.assertEqual((inp.now_ns, inp.gameplay, inp.forbidden, inp.combat, inp.stuck, inp.blocked),
                         (now, True, False, False, False, True))
        self.assertEqual((inp.route_visible, inp.marker_seen, inp.objective_floor, inp.objective_dist_m, inp.objective_id,
                          inp.upper_active), (True, False, 'up', 120.0, 'q1', True))
        self.assertTrue(inp.moving)
        self.assertFalse(inp.look_recent)
        self.assertFalse(inp.prompt_ready)

    def test_dist_confirmation_time(self):
        now = 10 * S
        inp = read_inputs(snap_of(now), now)
        self.assertEqual((inp.objective_dist_m, inp.objective_dist_t_ns), (120.0, now - S))
        self.assertIs(type(inp.objective_dist_t_ns), int)
        stale = read_inputs(snap_of(now, objective_dist={'stable_m': 50, 'stable_t_ns': now - 6 * S}), now)
        self.assertEqual((stale.objective_dist_m, stale.objective_dist_t_ns), (None, None))
        nan = read_inputs(snap_of(now, objective_dist={'stable_m': float('nan'), 'stable_t_ns': now - S}), now)
        self.assertEqual((nan.objective_dist_m, nan.objective_dist_t_ns), (None, None))

    def test_mapping_belief_and_obs(self):
        now = 10 * S
        snap = snap_of(now, belief={'state_class': 'gameplay'}, obs={'signals': {'combat': True}})
        inp = read_inputs(snap, now, prompt_ready=True)
        self.assertTrue(inp.gameplay)
        self.assertTrue(inp.combat)
        self.assertTrue(inp.prompt_ready)
        self.assertIsNone(inp.route_visible)
        self.assertIsNone(inp.moving)

    def test_missing_values_are_none(self):
        inp = read_inputs({}, S)
        self.assertEqual((inp.gameplay, inp.route_visible, inp.marker_seen, inp.objective_floor, inp.objective_dist_m,
                          inp.objective_id, inp.upper_active, inp.moving), (False, None, None, None, None, None, None, None))

    def test_objective_id_falls_back_to_text_and_stale_dist_is_none(self):
        now = 10 * S
        snap = snap_of(now, objective={'text': 'x'}, objective_dist={'stable_m': 50, 'stable_t_ns': now - 6 * S})
        inp = read_inputs(snap, now)
        self.assertEqual(inp.objective_id, 'x')
        self.assertIsNone(inp.objective_dist_m)

    def test_moving_rules(self):
        now = 10 * S
        self.assertTrue(read_inputs(snap_of(now), now).moving)
        self.assertFalse(read_inputs(snap_of(now), now, look_recent=True).moving)       # 시점 회전은 이동이 아니다
        self.assertTrue(read_inputs(snap_of(now), now, look_recent=True).look_recent)
        self.assertIsNone(read_inputs(snap_of(now), now, moving_keys_active=False).moving)
        self.assertTrue(read_inputs(snap_of(now), now, moving_keys_active=True).moving)
        self.assertFalse(read_inputs(snap_of(now, signals={'self_motion': 0.02}), now).moving)
        self.assertFalse(read_inputs(snap_of(now, signals={'self_motion': 0.03}), now).moving)    # 문턱 이하
        self.assertTrue(read_inputs(snap_of(now, signals={'self_motion': 0.05}), now, motion_ok=0.04).moving)
        self.assertFalse(read_inputs(snap_of(now, signals={'self_motion': 0.05}), now, motion_ok=0.06).moving)
        # self_motion이 없으면 motion
        snap = snap_of(now)
        del snap['obs'].signals['self_motion']
        snap['obs'].signals['motion'] = 0.5
        self.assertTrue(read_inputs(snap, now).moving)
        del snap['obs'].signals['motion']
        self.assertIsNone(read_inputs(snap, now).moving)

    def test_marker_near_ok(self):
        now = 10 * S
        self.assertTrue(read_inputs(snap_of(now), now).marker_near_ok)
        self.assertFalse(read_inputs(snap_of(now), now, near_m=100).marker_near_ok)         # 120m > 100
        self.assertTrue(read_inputs(snap_of(now), now, near_m=200).marker_near_ok)
        self.assertTrue(read_inputs(snap_of(now, signals={'objective_close': True}), now, near_m=100).marker_near_ok)


# ------------------------------------------------------------------ 약속

class CommitTest(unittest.TestCase):
    def test_untried_first_in_choices_order(self):
        h = new()
        kw = dict(route_visible=True, marker_seen=True, objective_floor='up')
        h.repeat(60, **kw)
        self.assertEqual([s['choice'] for s in h.starts()][:5],
                         ['follow_route', 'go_to_marker', 'find_way_up', 'explore_unvisited', 'wait'])
        self.assertEqual(h.starts()[0]['why'], 'untried')

    def test_only_applicable_candidates(self):
        h = new()
        h.repeat(60)                                # 신호 없음: explore와 wait만
        self.assertEqual({s['choice'] for s in h.starts()}, {'explore_unvisited', 'wait'})

    def test_commit_kept_until_timeout(self):
        h = new()
        c = h.step(route_visible=True)
        self.assertEqual((c.choice, c.seq, c.release), ('follow_route', 1, False))
        self.assertEqual(c.bb['choice'], 'follow_route')
        for _ in range(5):                          # 더 나은 후보(마커·위층)가 와도 유지
            c = h.step(route_visible=True, marker_seen=True, objective_floor='up')
            self.assertEqual(c.choice, 'follow_route')
        for _ in range(4):
            c = h.step(route_visible=True)
            self.assertEqual((c.choice, c.events), ('follow_route', ()))
        c = h.step(route_visible=True)              # t=1100: 약속 끝
        self.assertEqual([e['kind'] for e in c.events], ['nav_end', 'nav_start'])
        self.assertEqual(c.events[0]['data']['reason'], 'timeout')
        self.assertTrue(c.events[0]['data']['recorded'])
        self.assertEqual(c.seq, 2)

    def test_timeout_records_once_with_memory(self):
        mem = CountingMemory()
        h = new(memory=mem)
        kw = dict(route_visible=True, objective_id='o')
        h.step(objective_dist_m=100.0, **kw)
        h.repeat(10, objective_dist_m=50.0, **kw)               # 알려진 결과(거리 +1)여야 저장소에 기록된다('모름'은 기록하지 않는다)
        self.assertEqual(mem.calls, {'locate_key': 1, 'visit': 2, 'record': 1, 'choice_stats': 1})
        pid, choice, outcome = mem.records[0]
        self.assertEqual((pid, choice), ('k:k', 'follow_route'))
        self.assertFalse(outcome.stuck)

    def test_no_decision_no_calls(self):
        keyer, mem = CountingKeyer(), CountingMemory()
        h = new(keyer=keyer, memory=mem)
        h.step(route_visible=True)
        self.assertEqual((keyer.n, mem.calls['locate_key'], mem.calls['choice_stats'], mem.calls['visit']), (1, 1, 1, 1))
        h.repeat(9, route_visible=True)             # 결정 없는 틱
        self.assertEqual((keyer.n, mem.calls['locate_key'], mem.calls['choice_stats'], mem.calls['visit']), (1, 1, 1, 1))
        h.step(route_visible=True)                  # 약속 끝, 새 결정
        self.assertEqual(keyer.n, 2)
        self.assertEqual((mem.calls['locate_key'], mem.calls['choice_stats'], mem.calls['visit']), (1, 1, 2))   # 같은 키는 한 번만 읽는다

    def test_choice_stats_once_per_key(self):
        keys = ['a']
        mem = CountingMemory()
        h = new(keyer=lambda s, n: keys[0], memory=mem)
        h.repeat(11, route_visible=True)
        keys[0] = 'b'
        h.repeat(11, route_visible=True)
        self.assertEqual((mem.calls['locate_key'], mem.calls['choice_stats']), (2, 2))

    def test_default_keyer_with_snap(self):
        nav = Navigator(params())
        now = 10 * S
        cmd = nav.update(read_inputs(snap_of(now), now), None)
        key = cmd.events[-1]['data']['key']
        self.assertTrue(isinstance(key, str) and key)

    def test_memory_none(self):
        h = new()
        h.repeat(11, route_visible=True)
        self.assertEqual(h.nav.summary()['per_choice']['follow_route']['tried'], 1)

    def test_stats_from_memory_shape_choice(self):
        stats = {'follow_route': ChoiceStats(4, -1.0, 0, 0, 4), 'explore_unvisited': ChoiceStats(4, 1.0, 0, 0, 0),
                 'wait': ChoiceStats(4, 0.0, 0, 0, 0)}
        mem = StubMemory(stats)
        h = new(memory=mem)
        c = h.step(route_visible=True)
        self.assertEqual(c.choice, 'explore_unvisited')
        s = h.starts()[0]
        self.assertEqual((s['why'], s['n']), ('score', 2.0))        # n_x = 0.5 * min(4, 5)
        self.assertAlmostEqual(s['mean'], 1.0)
        self.assertEqual(mem.calls['choice_stats'], 1)


class PreemptTest(unittest.TestCase):
    def long_params(self):
        return params(commit_ms={c: 5000.0 for c in CHOICES})

    def test_short_preempt_extends_deadline(self):
        h = new(self.long_params())
        h.step(route_visible=True, moving=True)                 # t=100, 마감 5100. moving 표본이 있어 결과가 알려진 0이다(모름이면 recorded False)
        h.step(1000, route_visible=True, moving=True)           # t=1100(자기 틱)
        for _ in range(19):                                     # t=1200..3000 남의 가지
            c = h.step(owner='mission_prompt', route_visible=True, moving=True)
            self.assertEqual((c.choice, c.events), ('follow_route', ()))
        h.step(route_visible=True, moving=True)                 # t=3100 돌려줌: 1900ms를 마감에 더한다 -> 7000
        while not h.ends():
            h.step(route_visible=True, moving=True)
        end = h.ends()[0]
        self.assertEqual(end['reason'], 'timeout')
        self.assertEqual(h.t, 7000 * MS)
        self.assertEqual((end['preempt_ms'], end['ms'], end['own_ms']), (1900.0, 6900.0, 5000.0))
        self.assertTrue(end['recorded'])

    def test_long_preempt_ends_without_record(self):
        mem = CountingMemory()
        h = new(self.long_params(), memory=mem)
        h.step(route_visible=True)
        h.step(1000, route_visible=True)
        while not h.ends():
            h.step(owner='mission_prompt', route_visible=True)
        end = h.ends()[0]
        self.assertEqual(end['reason'], 'preempted:mission_prompt')
        self.assertEqual(h.t, 4200 * MS)                        # 시작 1100 뒤 3100ms째
        self.assertFalse(end['recorded'])
        self.assertEqual(mem.calls['record'], 0)
        self.assertEqual(h.nav.summary()['breaks'], {'preempted:mission_prompt': 1})
        self.assertEqual(h.nav.summary()['evaluated_commits'], 0)
        self.assertEqual(len(h.starts()), 1)                    # 남의 가지가 쥐고 있는 동안 새 약속을 시작하지 않는다
        self.assertEqual(mem.calls['visit'], 1)

    def test_foreign_owner_defers_start_without_calls(self):
        """약속이 없을 때 남의 가지가 30초 쥐고 있으면 nav_start 0회, keyer·memory·visit 호출 0회. None으로 돌아오면 시작."""
        keyer, mem = CountingKeyer(), CountingMemory()
        h = new(keyer=keyer, memory=mem)
        for _ in range(300):
            c = h.step(owner='mission_talk_hold', route_visible=True)
            self.assertEqual((c.choice, c.events), (None, ()))
        self.assertEqual((h.starts(), keyer.n, mem.calls), ([], 0, {'locate_key': 0, 'visit': 0, 'record': 0, 'choice_stats': 0}))
        c = h.step(owner=None, route_visible=True)
        self.assertEqual(c.choice, 'follow_route')
        self.assertEqual((keyer.n, mem.calls['visit']), (1, 1))

    def test_foreign_owner_after_preempted_end_does_not_churn(self):
        keyer, mem = CountingKeyer(), CountingMemory()
        h = new(self.long_params(), keyer=keyer, memory=mem)
        h.step(route_visible=True)
        for _ in range(300):
            h.step(owner='mission_talk_hold', route_visible=True)
        self.assertEqual([e['reason'] for e in h.ends()], ['preempted:mission_talk_hold'])
        self.assertEqual((len(h.starts()), keyer.n, mem.calls['visit']), (1, 1, 1))
        c = h.step(owner='nav', route_visible=True)
        self.assertIsNotNone(c.choice)
        self.assertEqual(len(h.starts()), 2)

    def test_inapplicable_timer_reset_after_preempt(self):
        h = new(params(commit_ms={c: 10000.0 for c in CHOICES}))
        h.step(route_visible=True)
        h.repeat(5, route_visible=False)                        # 거짓 구간 시작
        h.repeat(20, owner='mission_prompt', route_visible=False)   # 선점 2초(3초 이하)
        c = h.step(route_visible=False)                         # 돌려받은 틱: 곧바로 끝나면 안 된다
        self.assertEqual(h.ends(), [])
        for _ in range(10):
            h.step(route_visible=False)
        self.assertEqual(h.ends(), [])
        h.step(route_visible=False)                             # 돌려받은 뒤 1100ms째
        self.assertEqual(h.ends()[0]['reason'], 'inapplicable')

    def test_other_branch_name_same_rule(self):
        h = new(self.long_params())
        h.step(route_visible=True)
        while not h.ends():
            h.step(owner='combat_fire', route_visible=True)
        self.assertEqual(h.ends()[0]['reason'], 'preempted:combat_fire')

    def test_nav_owner_is_own_tick(self):
        h = new(self.long_params())
        h.step(route_visible=True)
        h.repeat(10, owner='nav', route_visible=True)
        self.assertEqual(h.ends(), [])

    def test_owner_stuck_is_own_failure(self):
        mem = CountingMemory()
        h = new(self.long_params(), memory=mem)
        h.step(route_visible=True)
        c = h.step(owner='stuck', route_visible=True)
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['recorded'], end['stuck'], end['reward']), ('stuck', True, True, -1.0))
        self.assertTrue(mem.records[0][2].stuck)
        self.assertIsNone(c.choice)                             # stuck 가지가 쥐고 있는 동안은 새 약속을 미룬다
        self.assertIsNotNone(h.step(owner=None, route_visible=True).choice)


class EarlyStopTest(unittest.TestCase):
    def p10(self):
        return params(commit_ms={c: 10000.0 for c in CHOICES})

    def test_combat(self):
        mem = CountingMemory()
        h = new(self.p10(), memory=mem)
        h.step(route_visible=True)
        c = h.step(route_visible=True, combat=True)
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['recorded']), ('combat', False))
        self.assertIsNone(c.choice)
        self.assertIsNone(c.bb['choice'])
        self.assertEqual(h.step(route_visible=True, combat=True).events, ())
        self.assertIsNotNone(h.step(route_visible=True).choice)
        self.assertEqual(mem.calls['record'], 0)
        self.assertEqual(h.nav.summary()['breaks'], {'combat': 1})

    def test_not_gameplay_and_forbidden(self):
        for kw in ({'gameplay': False}, {'forbidden': True}):
            h = new(self.p10())
            h.step(route_visible=True)
            c = h.step(route_visible=True, **kw)
            self.assertEqual(h.ends()[0]['reason'], 'not_gameplay')
            self.assertIsNone(c.choice)
            self.assertEqual(h.step(route_visible=True, **kw).events, ())

    def test_stuck_input_ends_and_blocks_start(self):
        mem = CountingMemory()
        h = new(self.p10(), memory=mem)
        h.step(route_visible=True)
        c = h.step(route_visible=True, stuck=True)
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['recorded'], end['stuck']), ('stuck', True, True))
        self.assertIsNone(c.choice)
        self.assertEqual(mem.records[0][2].stuck, True)

    def test_inapplicable_needs_over_one_second(self):
        h = new(self.p10(), memory=CountingMemory())
        h.step(route_visible=True, moving=True)                 # moving 표본으로 결과를 알려진 0으로 만든다(모름이면 recorded False)
        for _ in range(11):                                     # 거짓 0~1000ms
            self.assertEqual(h.step(route_visible=False, moving=True).events, ())
        c = h.step(route_visible=False, moving=True)            # 1100ms
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['recorded']), ('inapplicable', True))
        self.assertEqual(end['reward'], 0.0)
        self.assertIsNotNone(c.choice)

    def test_inapplicable_unknown_is_not_recorded(self):
        """신호 없는 inapplicable 끝은 '모름'(실패 아님)이라 저장소에 남기지 않는다: recorded False, record 0."""
        mem = CountingMemory()
        h = new(self.p10(), memory=mem)
        h.step(route_visible=True)
        h.repeat(12, route_visible=False)
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['recorded'], end['reward']), ('inapplicable', False, None))
        self.assertEqual(mem.calls['record'], 0)

    def test_inapplicable_flicker_resets(self):
        h = new(self.p10())
        h.step(route_visible=True)
        h.repeat(5, route_visible=False)
        h.step(route_visible=True)
        h.repeat(8, route_visible=False)
        self.assertEqual(h.ends(), [])

    def test_leaf_failed(self):
        mem = CountingMemory()
        h = new(self.p10(), memory=mem)
        h.step(route_visible=True)
        h.step(body_failed=True, route_visible=True)
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['recorded'], end['reward']), ('leaf_failed', True, -1.0))
        self.assertEqual(mem.records[0][2].extra, -1.0)
        self.assertFalse(mem.records[0][2].stuck)

    def test_objective_changed(self):
        mem = CountingMemory()
        h = new(self.p10(), memory=mem)
        h.step(route_visible=True, objective_id='a')
        h.step(route_visible=True, objective_id='b')
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['recorded']), ('objective_changed', False))
        self.assertEqual(mem.calls['record'], 0)
        h2 = new(self.p10())
        h2.step(route_visible=True)
        h2.step(route_visible=True, objective_id='x')           # None -> 값은 바뀐 것이 아니다
        self.assertEqual(h2.ends(), [])

    def test_done_on_floor_up_to_same(self):
        mem = CountingMemory()
        h = new(self.p10(), memory=mem)
        c = h.step(objective_floor='up')
        self.assertEqual(c.choice, 'find_way_up')
        h.step(objective_floor='up')
        h.step(objective_floor='same')
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['recorded'], end['floor_delta'], end['reward']), ('done', True, 1, 1.0))
        self.assertEqual(mem.records[0][2].floor_delta, 1)

    def test_halt(self):
        mem = CountingMemory()
        h = new(self.p10(), memory=mem)
        h.step(route_visible=True)
        c = h.nav.halt(h.t + 100 * MS)
        self.assertEqual((c.release, c.choice), (True, None))
        self.assertEqual([e['data']['reason'] for e in c.events], ['halt'])
        self.assertFalse(c.events[0]['data']['recorded'])
        self.assertEqual(mem.calls['record'], 0)
        self.assertEqual(h.nav.summary()['breaks'], {'halt': 1})
        idle = h.nav.halt(h.t + 200 * MS, 'x')
        self.assertEqual((idle.release, idle.events), (True, ()))

    def test_kept_ratio_and_breaks(self):
        h = new()
        h.repeat(11, route_visible=True)                        # 첫 약속 timeout(자기 1000ms >= 최소 500ms)
        h.repeat(2, route_visible=True)
        h.step(route_visible=True, combat=True)                 # 둘째는 300ms에 combat
        s = h.nav.summary()
        self.assertAlmostEqual(s['commit_kept_ratio'], 0.5)
        self.assertEqual(s['breaks'], {'combat': 1})


# ------------------------------------------------------------------ 보상

class RewardTest(unittest.TestCase):
    def dist_commit(self, m0, m1):
        h = new()
        h.step(route_visible=True, objective_id='o', objective_dist_m=m0)
        while not h.ends():
            h.step(route_visible=True, objective_id='o', objective_dist_m=m1)
        return h.ends()[0]

    def test_distance_scale(self):
        for m0, m1, g in ((100.0, 80.0, 1.0), (100.0, 90.0, 0.5), (20.0, 15.0, 0.5), (300.0, 270.0, 0.5),
                          (30.0, 15.0, 1.0), (100.0, 120.0, -1.0)):
            end = self.dist_commit(m0, m1)
            self.assertAlmostEqual(end['goal_delta'], -g, msg=(m0, m1))
            self.assertAlmostEqual(end['reward'], g, msg=(m0, m1))

    def test_same_confirmation_reread_is_unknown(self):
        """같은 stable_t_ns의 같은 확정값을 틱마다 다시 읽은 것은 두 값이 아니다: g=None(모름)."""
        h = new()
        h.step(route_visible=True, objective_id='o', objective_dist_m=100.0, objective_dist_t_ns=7)
        while not h.ends():
            h.step(route_visible=True, objective_id='o', objective_dist_m=100.0, objective_dist_t_ns=7)
        end = h.ends()[0]
        self.assertEqual((end['goal_delta'], end['reward']), (None, None))
        self.assertEqual(h.nav.summary()['unknown_ratio'], 1.0)

    def test_new_confirmation_with_same_value_is_known_zero(self):
        h = new()
        h.step(route_visible=True, objective_id='o', objective_dist_m=100.0, objective_dist_t_ns=7)
        while not h.ends():
            h.step(route_visible=True, objective_id='o', objective_dist_m=100.0, objective_dist_t_ns=9)
        end = h.ends()[0]
        self.assertEqual(end['goal_delta'], 0.0)
        self.assertEqual(end['reward'], 0.0)
        self.assertEqual(h.nav.summary()['unknown_ratio'], 0.0)

    def test_distance_without_confirmation_time_is_ignored(self):
        nav = Navigator(params())
        nav.update(NavInputs(now_ns=100 * MS, route_visible=True, objective_id='o', objective_dist_m=100.0), None)
        cmd = nav.update(NavInputs(now_ns=1200 * MS, route_visible=True, objective_id='o', objective_dist_m=50.0), None)
        self.assertIsNone(cmd.events[0]['data']['goal_delta'])

    def test_nan_distance_is_ignored(self):
        h = new()
        h.step(route_visible=True, objective_id='o', objective_dist_m=100.0)
        while not h.ends():
            h.step(route_visible=True, objective_id='o', objective_dist_m=float('nan'))
        end = h.ends()[0]
        self.assertIsNone(end['goal_delta'])
        self.assertIsNone(end['reward'])
        h = new()
        h.step(route_visible=True, objective_id='o', objective_dist_m=float('nan'))
        while not h.ends():
            h.step(route_visible=True, objective_id='o', objective_dist_m=50.0)
        self.assertIsNone(h.ends()[0]['goal_delta'])               # NaN은 m0가 되지 못한다

    def test_distance_needs_two_ticks_and_same_objective(self):
        h = new()
        h.step(route_visible=True, objective_id='o', objective_dist_m=100.0)
        while not h.ends():
            h.step(route_visible=True, objective_id='o')       # 거리 없음
        self.assertIsNone(h.ends()[0]['goal_delta'])
        h = new()
        h.step(route_visible=True, objective_dist_m=100.0)     # id가 None에서 시작
        h.step(route_visible=True, objective_id='o', objective_dist_m=10.0)   # id가 생김: 이전 읽기는 버린다
        while not h.ends():
            h.step(route_visible=True, objective_id='o')
        self.assertIsNone(h.ends()[0]['goal_delta'])

    def test_floor_up_to_same_is_plus_one(self):
        h = new()
        h.step(route_visible=True, objective_floor='up')
        while not h.ends():
            h.step(route_visible=True, objective_floor='same')
        end = h.ends()[0]
        self.assertEqual((end['floor_delta'], end['reward']), (1, 1.0))

    def test_floor_same_to_up_is_minus_one(self):
        h = new()
        h.step(route_visible=True, objective_floor='same')
        while not h.ends():
            h.step(route_visible=True, objective_floor='up')
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['floor_delta'], end['reward']), ('timeout', -1, -1.0))
        self.assertEqual(h.nav.summary()['per_choice']['follow_route']['fails'], 1)

    def test_no_key_is_unknown_not_failure(self):
        for floor in (None, 'unknown'):
            h = new(memory=CountingMemory())
            h.step(route_visible=True, objective_floor=floor)
            while not h.ends():
                h.step(route_visible=True, objective_floor=floor)
            end = h.ends()[0]
            self.assertEqual((end['reward'], end['goal_delta'], end['floor_delta'], end['stuck']), (None, None, None, False))
            s = h.nav.summary()
            self.assertEqual((s['evaluated_commits'], s['unknown_ratio'], s['nonzero_reward_commits']), (1, 1.0, 0))
            self.assertEqual(s['per_choice']['follow_route']['fails'], 0)
            self.assertEqual(s['per_choice']['follow_route']['unknown'], 1)
            self.assertEqual(h.nav.summary()['per_choice']['follow_route']['mean_reward'], None)   # 모름만 낸 선택지는 평균이 없다

    def test_outcome_values_are_plain_python(self):
        mem = CountingMemory()
        h = new(memory=mem)
        h.step(route_visible=True, objective_id='o', objective_dist_m=100.0)
        while not h.ends():
            h.step(route_visible=True, objective_id='o', objective_dist_m=50.0, objective_floor='up')
        o = mem.records[0][2]
        self.assertIs(type(o.goal_delta), float)
        self.assertIs(type(o.extra), float)
        self.assertIs(type(o.floor_delta), int)
        self.assertFalse(o.new_place)

    def test_run_reward_equals_store_mean(self):
        """실행 안 보상(같은 RewardWeights.reward 식, 클립 없음)이 저장소 choice_stats 평균과 같다."""
        mem = CountingMemory()
        h = new(memory=mem)
        kw = dict(route_visible=True, objective_id='o')
        h.step(objective_dist_m=100.0, **kw)                    # follow_route 시작
        h.step(body_failed=True, objective_dist_m=100.0, **kw)  # follow_route 몸통 실패 -> explore 시작(m0=100)
        while not h.ends('explore_unvisited'):
            h.step(objective_dist_m=50.0, **kw)                 # explore: g=+1 -> 보상 +1
        h.step(body_failed=True, objective_dist_m=50.0, **kw)   # wait: 변화 없음 -1 + 몸통 실패 -1
        stats = mem.store.choice_stats('k:k')
        per = h.nav.summary()['per_choice']
        for c in ('follow_route', 'explore_unvisited', 'wait'):
            self.assertAlmostEqual(per[c]['mean_reward'], stats[c].mean_reward, msg=c)
        self.assertAlmostEqual(per['explore_unvisited']['mean_reward'], 1.0)
        self.assertAlmostEqual(per['follow_route']['mean_reward'], -1.0)
        self.assertAlmostEqual(per['wait']['mean_reward'], -2.0)


class UnknownCommitTest(unittest.TestCase):
    """'모름' 약속(거리·층 항 None, 끼임 아님, extra 없음): 실행 사이 저장소에는 안 남기고, 실행 안에서는 시도 수 n에만 센다."""

    def test_unknown_only_choice_stays_untried_in_store(self):
        mem = CountingMemory()
        h = new(memory=mem)
        h.repeat(11, route_visible=True)                        # follow_route: 신호 없음 -> 모름, 이어서 explore 시작
        end = h.ends()[0]
        self.assertEqual((end['choice'], end['reason'], end['reward'], end['recorded']), ('follow_route', 'timeout', None, False))
        self.assertEqual(mem.calls['record'], 0)
        st = mem.store.choice_stats('k:k').get('follow_route')
        self.assertTrue(st is None or st.tried == 0)
        d = h.nav.summary()['per_choice']['follow_route']
        self.assertEqual((d['tried'], d['unknown'], d['fails']), (1, 1, 0))
        h2 = new(memory=CountingMemory(mem.store))              # 다음 실행: 저장소에 시도가 없으니 안 해 본 것이다
        h2.step(route_visible=True)
        s = h2.starts()[0]
        self.assertEqual((s['choice'], s['why'], s['n']), ('follow_route', 'untried', 0.0))

    def test_unknown_commit_counts_in_run_n_but_not_mean(self):
        p = params(priors={'follow_route': (1.0, 0.5), 'explore_unvisited': (1.0, 0.0), 'wait': (1.0, 0.0)})
        h = new(p)
        h.step(route_visible=True)                              # t=100, 사전값만: n=1, m=0.5
        self.assertEqual(h.nav._eff(h.nav._keys['k'], 'follow_route'), (1.0, 0.5))
        h.repeat(10, route_visible=True)                        # t=1100 timeout(모름) 뒤 같은 선택지를 다시 고른다
        self.assertEqual(h.nav._eff(h.nav._keys['k'], 'follow_route'), (2.0, 0.5))   # n은 늘고 평균은 그대로
        s0, s1 = h.starts()[0], h.starts()[1]
        self.assertEqual((s0['choice'], s1['choice']), ('follow_route', 'follow_route'))
        self.assertEqual((s1['n'], s1['mean']), (2.0, 0.5))
        self.assertAlmostEqual(s1['score'], 0.5 + 0.5 * math.sqrt(math.log1p(4.0) / 2.0))
        self.assertLess(s1['score'], s0['score'])               # 탐색 보너스가 줄었다
        self.assertEqual(h.nav.summary()['per_choice']['follow_route']['unknown'], 1)

    def test_unknown_choice_is_not_untried_again(self):
        h = new()                                               # 사전값 없음
        h.repeat(11, route_visible=True)
        s0, s1 = h.starts()[0], h.starts()[1]
        self.assertEqual((s0['choice'], s0['why']), ('follow_route', 'untried'))
        self.assertEqual((s1['choice'], s1['why']), ('explore_unvisited', 'untried'))   # follow_route는 미시도로 안 본다

    def test_unknown_not_in_global_feedback(self):
        holder = ['k1']
        h = new(keyer=lambda s, n: holder[0])
        h.step(route_visible=True)
        holder[0] = 'k2'
        h.repeat(10, route_visible=True)                        # k1의 follow_route가 모름으로 끝나고 k2에서 새로 고른다
        s = h.starts()[1]
        self.assertEqual((s['key'], s['choice'], s['why'], s['n']), ('k2', 'follow_route', 'untried', 0.0))

    def test_known_commit_still_recorded_and_mean_matches_store(self):
        mem = CountingMemory()
        p = params(tabu_ms=0.0, cross_weight=0.0,
                   priors={'follow_route': (2.0, 0.9), 'explore_unvisited': (1.0, -0.9), 'wait': (1.0, -0.9)})
        h = new(p, memory=mem)
        h.repeat(11, route_visible=True)                        # follow_route: 모름(기록 없음), 같은 선택지를 다시 고른다
        h.step(body_failed=True, route_visible=True)            # follow_route: 몸통 실패 -1(알려진 결과, 기록)
        e0, e1 = h.ends()[0], h.ends()[1]
        self.assertEqual((e0['recorded'], e0['reward']), (False, None))
        self.assertEqual((e1['choice'], e1['recorded'], e1['reward']), ('follow_route', True, -1.0))
        self.assertEqual(mem.calls['record'], 1)
        stats = mem.store.choice_stats('k:k')
        self.assertEqual(stats['follow_route'].tried, 1)
        rs = h.nav._keys['k'].run['follow_route']
        self.assertEqual((rs.n, rs.nk), (2, 1))
        self.assertAlmostEqual(rs.total / rs.nk, stats['follow_route'].mean_reward)    # 실행 안 평균 == 저장소 평균
        s2 = h.starts()[2]
        self.assertEqual((s2['choice'], s2['n']), ('follow_route', 4.0))
        self.assertAlmostEqual(s2['mean'], (-1.0 + 2 * 0.9) / 3)    # 분모는 알려진 결과(1) + 사전값(2): 모름은 안 넣는다
        d = h.nav.summary()['per_choice']['follow_route']
        self.assertEqual((d['tried'], d['unknown'], d['fails']), (2, 1, 1))
        s = h.nav.summary()
        self.assertEqual((s['evaluated_commits'], s['unknown_ratio']), (2, 0.5))


class MovingTest(unittest.TestCase):
    def follow(self, moving_seq, commit_ms=1000.0):
        p = params(commit_ms={c: commit_ms for c in CHOICES})
        mem = CountingMemory()
        h = new(p, memory=mem)
        h.step(route_visible=True, moving=None)
        for m in moving_seq:
            h.step(route_visible=True, moving=m)
            if h.ends():
                break
        return h.ends()[0], mem

    def test_not_moving_is_failure_even_on_timeout(self):
        end, mem = self.follow([False] * 10)
        self.assertEqual((end['reason'], end['reward'], end['recorded']), ('timeout', -1.0, True))
        o = mem.records[0][2]
        self.assertEqual((o.extra, o.stuck), (-1.0, False))
        self.assertEqual(mem.store.choice_stats('k:k')['follow_route'].mean_reward, -1.0)

    def test_moving_is_neutral_known(self):
        end, mem = self.follow([True] * 10)
        self.assertEqual(end['reward'], 0.0)
        self.assertEqual(mem.records[0][2].extra, 0.0)

    def test_fraction_threshold(self):
        end, _ = self.follow([True, True] + [False] * 8)        # 0.2 = move_min_frac: 미만 아님
        self.assertEqual(end['reward'], 0.0)
        end, _ = self.follow([True] + [False] * 9)              # 0.1 미만
        self.assertEqual(end['reward'], -1.0)

    def test_too_few_samples_is_unknown(self):
        end, _ = self.follow([False] * 10, commit_ms=400.0)     # 표본 4개
        self.assertIsNone(end['reward'])

    def test_zero_min_samples_does_not_divide_by_zero(self):
        h = new(params(move_min_samples=0), memory=CountingMemory())
        h.step(route_visible=True, moving=None)
        while not h.ends():
            h.step(route_visible=True, moving=None)
        self.assertIsNone(h.ends()[0]['reward'])

    def test_none_samples_not_counted(self):
        end, _ = self.follow([None] * 10)
        self.assertIsNone(end['reward'])

    def test_look_only_is_not_moving(self):
        """화면 변화가 커도 시점 회전(look_recent)만이면 이동이 아니다(read_inputs를 거친다)."""
        def run(look):
            h = new(memory=CountingMemory())
            now = 0
            for _ in range(11):
                now += 100 * MS
                snap = snap_of(now, signals={'self_motion': 0.5}, blocked=False)
                h.t = now
                cmd = h.nav.update(read_inputs(snap, now, look_recent=look), None)
                h.events.extend(cmd.events)
            return h.ends()[0]
        self.assertEqual(run(True)['reward'], -1.0)
        self.assertEqual(run(False)['reward'], 0.0)

    def test_stuck_reason_not_double_counted_as_mv(self):
        h = new(params(commit_ms={c: 10000.0 for c in CHOICES}), memory=CountingMemory())
        h.step(route_visible=True, moving=None)
        h.repeat(6, route_visible=True, moving=False)
        h.step(route_visible=True, stuck=True)
        end = h.ends()[0]
        self.assertEqual((end['reason'], end['stuck']), ('stuck', True))
        self.assertEqual(end['reward'], -2.0)                    # 끼임 -1 + 움직이지 못함 -1


class WaitTest(unittest.TestCase):
    def wait_end(self, change_from=None, **change):
        h = new()
        h.repeat(10)                                            # explore: t=100..1000
        c = h.step()                                            # t=1100: wait 시작
        self.assertEqual(c.choice, 'wait')
        for k in range(1, 11):
            c = h.step(**(change if change_from is not None and k >= change_from else {}))
        return h.ends('wait')[0], h

    def test_no_change_is_failure(self):
        end, h = self.wait_end()
        self.assertEqual((end['reward'], end['reason']), (-1.0, 'timeout'))
        self.assertEqual(h.nav.summary()['per_choice']['wait']['fails'], 1)

    def test_change_is_neutral(self):
        for change in ({'route_visible': True}, {'marker_seen': True}, {'objective_floor': 'up'},
                       {'objective_dist_m': 5.0}, {'prompt_ready': True}):
            end, _ = self.wait_end(change_from=4, **change)
            self.assertEqual(end['reward'], 0.0, msg=change)

    def test_wait_outcome_extra_recorded(self):
        mem = CountingMemory()
        h = new(memory=mem)
        h.repeat(21)
        waits = [r for r in mem.records if r[1] == 'wait']
        self.assertEqual((waits[0][2].extra, waits[0][2].stuck), (-1.0, False))


class TurnBackTest(unittest.TestCase):
    def run_turn(self, blocked_at=None, moving=True, stuck_at=None):
        p = params(commit_ms={**{c: 1000.0 for c in CHOICES}, 'turn_back': 5000.0})
        h = new(p, memory=CountingMemory())
        for k in range(1, 62):                                  # t=100..6100
            h.step(blocked=(k == 1 or k * 100 == blocked_at), moving=moving, stuck=(k * 100 == stuck_at),
                   body_failed=False)
            if h.ends('turn_back'):
                break
        self.assertEqual([s['choice'] for s in h.starts()][:2], ['explore_unvisited', 'turn_back'])
        return h.ends('turn_back')[0]

    def test_not_applicable_without_recent_hit(self):
        h = new()
        h.repeat(40)
        self.assertNotIn('turn_back', {s['choice'] for s in h.starts()})

    def test_applicable_after_blocked_within_five_seconds(self):
        h = new()
        h.step(blocked=True)
        h.repeat(10)
        self.assertEqual([s['choice'] for s in h.starts()][:2], ['explore_unvisited', 'turn_back'])
        h = new(params(commit_ms={**{c: 1000.0 for c in CHOICES}, 'explore_unvisited': 10000.0}))
        h.step(blocked=True)
        h.repeat(100)                                           # t=10100: 5초가 지났다
        self.assertEqual([s['choice'] for s in h.starts()][:2], ['explore_unvisited', 'wait'])

    def test_new_block_refreshes_window(self):
        h = new(params(commit_ms={**{c: 1000.0 for c in CHOICES}, 'explore_unvisited': 10000.0}))
        h.step(blocked=True)
        h.repeat(79)
        h.step(stuck=False, blocked=True)                       # t=8000에 다시 막힘
        h.repeat(21)
        self.assertEqual([s['choice'] for s in h.starts()][:2], ['explore_unvisited', 'turn_back'])

    def test_success_when_moving_and_clear(self):
        end = self.run_turn()
        self.assertEqual((end['reason'], end['reward']), ('timeout', 0.5))

    def test_old_block_outside_tail_does_not_count(self):
        self.assertEqual(self.run_turn(blocked_at=2000)['reward'], 0.5)

    def test_block_in_tail_is_failure(self):
        end = self.run_turn(blocked_at=5000)
        self.assertEqual(end['reward'], -1.0)

    def test_not_moving_is_failure(self):
        self.assertEqual(self.run_turn(moving=False)['reward'], -1.0)

    def test_no_moving_signal_is_unknown(self):
        end = self.run_turn(moving=None)
        self.assertIsNone(end['reward'])

    def test_outcome_extra_carries_bonus(self):
        p = params(commit_ms={**{c: 1000.0 for c in CHOICES}, 'turn_back': 5000.0})
        mem = CountingMemory()
        h = new(p, memory=mem)
        for k in range(1, 62):
            h.step(blocked=(k == 1), moving=True)
        recs = [r for r in mem.records if r[1] == 'turn_back']
        self.assertEqual((recs[0][2].extra, recs[0][2].stuck), (0.5, False))


# ------------------------------------------------------------------ 고르기

class SelectionTest(unittest.TestCase):
    def test_tabu_avoids_same_failure_and_forces_when_alone(self):
        mem = CountingMemory()
        h = new(memory=mem)
        kw = dict(route_visible=True)
        h.step(**kw)                                            # follow_route
        c = h.step(body_failed=True, **kw)
        self.assertEqual(c.choice, 'explore_unvisited')
        c = h.step(body_failed=True, **kw)
        self.assertEqual(c.choice, 'wait')
        s = h.nav.summary()
        self.assertEqual((s['refail_picks'], s['refail_forced'], s['same_fail_repeats']), (0, 0, 0))
        c = h.step(body_failed=True, **kw)                      # 셋 다 금기: 강제
        self.assertEqual(h.starts()[-1]['why'], 'forced')
        s = h.nav.summary()
        self.assertEqual((s['refail_picks'], s['refail_forced'], s['same_fail_repeats']), (1, 1, 0))
        self.assertIsNotNone(h.starts()[-1]['since_fail_ms'])
        h.step(body_failed=True, **kw)                          # 강제로 고른 것이 또 실패
        self.assertEqual(h.nav.summary()['same_fail_repeats'], 1)

    def test_refail_without_tabu_counts_but_not_forced(self):
        h = new(params(tabu_ms=0.0, priors={'explore_unvisited': (2.0, 0.5), 'wait': (2.0, 0.0)}))
        h.step()
        for _ in range(8):
            h.step(body_failed=True)
        s = h.nav.summary()
        self.assertGreaterEqual(s['refail_picks'], 1)
        self.assertEqual(s['refail_forced'], 0)

    def test_prior_is_pushed_out_by_real_results(self):
        """사전값 +0.5, n=2인 선택지가 실제 -1을 세 번 받기 전에 밀린다."""
        h = new(params(tabu_ms=0.0, priors={'explore_unvisited': (2.0, 0.5), 'wait': (2.0, 0.0)}))
        picks = [h.step().choice]
        self.assertEqual(picks[0], 'explore_unvisited')         # 사전값이 높은 쪽이 먼저
        for _ in range(5):
            picks.append(h.step(body_failed=True).choice)
            if picks[-1] != 'explore_unvisited':
                break
        self.assertEqual(picks[-1], 'wait')
        self.assertLessEqual(picks.count('explore_unvisited'), 3)

    def test_default_priors_prefer_route_and_keep_wait_last(self):
        h = new(NavParams(commit_ms={c: 1000.0 for c in CHOICES}))
        c = h.step(route_visible=True, marker_seen=True)
        self.assertIn(c.choice, ('follow_route', 'go_to_marker'))
        h = new(NavParams())
        self.assertNotEqual(h.step().choice, 'wait')

    def test_cross_run_learning_with_real_store(self):
        store = PlaceStore('game', 'map', None, W)
        mem1 = CountingMemory(store)
        h = new(memory=mem1)
        kw = dict(route_visible=True, objective_id='o')
        h.step(objective_dist_m=100.0, **kw)
        h.step(body_failed=True, objective_dist_m=100.0, **kw)
        while not h.ends('explore_unvisited'):
            h.step(objective_dist_m=50.0, **kw)
        h.step(body_failed=True, objective_dist_m=50.0, **kw)
        h.nav.halt(h.t)
        mem2 = CountingMemory(store)
        h2 = new(memory=mem2)
        c = h2.step(route_visible=True)
        self.assertEqual(c.choice, 'explore_unvisited')
        s = h2.starts()[0]
        self.assertEqual(s['why'], 'score')
        self.assertEqual(s['n'], 0.5)
        self.assertAlmostEqual(s['mean'], 1.0)

    def test_cross_key_global_feedback(self):
        """다른 키에서 실패한 선택지는 새 키에서 '안 해 본 것'이 아니다(전역 되물림)."""
        holder = ['k1']
        h = new(keyer=lambda s, n: holder[0])
        c = h.step(route_visible=True)
        self.assertEqual(c.choice, 'follow_route')
        holder[0] = 'k2'
        c = h.step(body_failed=True, route_visible=True)
        self.assertEqual(c.choice, 'explore_unvisited')
        self.assertEqual(h.starts()[-1]['key'], 'k2')
        self.assertEqual(h.nav.summary()['keys_seen'], 2)
        holder = ['k1']
        h = new(params(cross_weight=0.0), keyer=lambda s, n: holder[0])
        h.step(route_visible=True)
        holder[0] = 'k2'
        c = h.step(body_failed=True, route_visible=True)
        self.assertEqual(c.choice, 'follow_route')              # 되물림 없으면 새 키에서 다시 처음

    def test_constant_keyer_learns(self):
        h = new(params(tabu_ms=0.0))
        kw = dict(route_visible=True, objective_id='o')
        h.step(objective_dist_m=100.0, **kw)
        h.step(body_failed=True, objective_dist_m=100.0, **kw)          # follow_route 실패(-1)
        while not h.ends('explore_unvisited'):
            h.step(objective_dist_m=50.0, **kw)                         # explore 성공(+1)
        c = h.step(body_failed=True, objective_dist_m=50.0, **kw)       # wait 실패
        self.assertEqual(c.choice, 'explore_unvisited')
        self.assertEqual(h.nav.summary()['keys_seen'], 1)

    def test_nav_last_is_supplied_to_keyer(self):
        seen = []

        def keyer(snap, now):
            seen.append(dict(snap['nav']))
            return 'k'
        h = new(keyer=keyer)
        h.step(route_visible=True, objective_id='o', objective_dist_m=100.0)
        h.repeat(11, route_visible=True, objective_id='o', objective_dist_m=50.0)
        self.assertEqual(seen[0]['last'], None)
        self.assertEqual(seen[1]['last'], 'follow_route')
        self.assertEqual(seen[1]['last_goal_delta'], -1.0)
        self.assertIs(seen[1]['last_ok'], True)


class SwitchLatencyTest(unittest.TestCase):
    def test_latency_from_failure_to_other_choice(self):
        h = new()
        h.step(route_visible=True)
        c = h.step(route_visible=True, stuck=True)              # follow_route 끼임 실패, 끼임 중이라 새 선택 없음
        self.assertIsNone(c.choice)
        h.repeat(3, route_visible=True, stuck=True)
        s = h.nav.summary()
        self.assertEqual(s['switch_latency_ms']['pending'], 1)
        self.assertEqual(s['switch_latency_ms']['n'], 0)
        c = h.step(route_visible=True)                          # 400ms 뒤 끼임 풀림: 다른 선택
        self.assertNotEqual(c.choice, 'follow_route')
        s = h.nav.summary()
        self.assertEqual(s['switch_latency_ms'], {'n': 1, 'p50': 400.0, 'max': 400.0, 'recent': [400.0], 'pending': 0})
        self.assertEqual((s['refail_picks'], s['same_fail_repeats']), (0, 0))

    def test_same_tick_switch_is_zero(self):
        h = new()
        h.step(route_visible=True)
        h.step(body_failed=True, route_visible=True)
        self.assertEqual(h.nav.summary()['switch_latency_ms']['recent'], [0.0])


# ------------------------------------------------------------------ 지표·사건

class MetricsTest(unittest.TestCase):
    def test_validity_metrics(self):
        h = new()
        h.repeat(11, route_visible=True, moving=None)           # follow_route: 신호 없음 -> 모름
        h.repeat(10, route_visible=True, moving=True)           # explore: 움직임 확인 -> 0(알려진 중립)
        h.repeat(10, route_visible=True, moving=True)           # wait: 변화 없음 -> -1
        s = h.nav.summary()
        self.assertEqual([e['choice'] for e in h.ends()], ['follow_route', 'explore_unvisited', 'wait'])
        self.assertEqual(s['evaluated_commits'], 3)
        self.assertAlmostEqual(s['unknown_ratio'], 1 / 3)
        self.assertEqual(s['nonzero_reward_commits'], 1)

    def test_empty_summary(self):
        s = Navigator(params()).summary()
        self.assertEqual((s['refail_picks'], s['refail_forced'], s['same_fail_repeats'], s['breaks'], s['keys_seen']),
                         (0, 0, 0, {}, 0))
        self.assertEqual(s['switch_latency_ms'], {'n': 0, 'p50': None, 'max': None, 'recent': [], 'pending': 0})
        self.assertEqual((s['evaluated_commits'], s['unknown_ratio'], s['nonzero_reward_commits']), (0, 0.0, 0))
        self.assertEqual(set(s['per_choice']), set(CHOICES))
        self.assertIsNone(s['commit_kept_ratio'])

    def test_per_choice(self):
        h = new()
        h.repeat(11, route_visible=True)
        d = h.nav.summary()['per_choice']['follow_route']
        self.assertEqual((d['tried'], d['fails'], d['unknown'], d['own_ms']), (1, 0, 1, 1000.0))

    def test_event_shapes(self):
        h = new()
        h.repeat(11, route_visible=True)
        start0, end0, start1 = h.starts()[0], h.ends()[0], h.starts()[1]
        keys = {'seq', 'choice', 'key', 'why', 'score', 'n', 'mean', 'since_fail_ms'}
        self.assertEqual(set(start0), keys)
        self.assertEqual((start0['why'], start0['score'], start0['n'], start0['mean'], start0['since_fail_ms']),
                         ('untried', None, 0.0, None, None))
        self.assertEqual(set(end0), {'seq', 'choice', 'key', 'reason', 'ms', 'own_ms', 'preempt_ms', 'reward', 'goal_delta',
                                     'floor_delta', 'stuck', 'recorded'})
        self.assertEqual((end0['seq'], end0['key'], end0['reason'], end0['ms']), (1, 'k', 'timeout', 1000.0))
        self.assertEqual(start1['seq'], 2)

    def test_events_are_tuple_of_dicts(self):
        c = new().step(route_visible=True)
        self.assertIsInstance(c.events, tuple)
        self.assertTrue(all(isinstance(e, dict) and set(e) == {'kind', 'data'} for e in c.events))


# ------------------------------------------------------------------ 순수성·부작용

class PurityTest(unittest.TestCase):
    def test_imports(self):
        tree = ast.parse(Path(navigator.__file__).read_text(encoding='utf-8'))
        names = {node.module for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        names |= {alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names}
        self.assertEqual(names, {'__future__', 'dataclasses', 'math', 'typing', 'collections', 'agent.world.place_memory',
                                 'agent.world.situation_key'})
        calls = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
        self.assertNotIn('open', calls)

    def test_no_global_state_without_object(self):
        """QA_NAV가 꺼져 객체를 안 만들면 부작용이 없다: 모듈 import만으로 Navigator·메모리 인스턴스가 생기지 않는다."""
        values = vars(navigator).values()
        self.assertEqual([v for v in values if isinstance(v, Navigator)], [])
        self.assertEqual([v for v in values if isinstance(v, (PlaceStore, CountingMemory))], [])

    def test_instances_independent(self):
        a, b = Navigator(params()), Navigator(params())
        H(a).repeat(3, route_visible=True)   # 첫 약속 하나만(약속이 끝나면 직전 선택 필드 p 때문에 키가 바뀔 수 있다)
        self.assertEqual(b.summary()['keys_seen'], 0)
        self.assertEqual(a.summary()['keys_seen'], 1)


if __name__ == '__main__':
    unittest.main()
