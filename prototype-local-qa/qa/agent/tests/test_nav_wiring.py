"""NavStep(runtime/nav_wiring) 시험. 가짜 노드는 실제 노드 클래스에 status를 직접 적은 것이고, 가짜 actuator·bb·카드를 쓴다.
Navigator는 기록용 가짜(RecNav)로 바꿔 끼워 배선이 넘기는 값만 보고, 몇 개는 실제 Navigator로 처음부터 끝까지 돌린다."""
import ast
import json
import os
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

from agent.bt import BehaviorTree, nodes
from agent.contracts import Status
from agent.runtime import nav_wiring
from agent.runtime.nav_wiring import NavStep, nav_enabled
from agent.runtime.navigator import NavCommand

MS = 1_000_000
SUCCESS, RUNNING, FAILURE = Status.SUCCESS, Status.RUNNING, Status.FAILURE


# ------------------------------------------------------------------ 가짜들

def leaf(name, status=None):
    n = nodes.Action('noop', lambda ctx: True, instant=True, name=name)
    n.status = status
    return n


def comp(name, status, *children):
    n = nodes.ReactiveFallback(children, name=name)
    n.status = status
    return n


def cnd(status=SUCCESS):
    c = nodes.Condition('c', lambda ctx: True)
    c.status = status
    return c


def task(name, status, inner):
    """실제 구조: 루트 가지(ReactiveSequence)[조건, 서브트리 노드[안쪽 ReactiveFallback[가지들]]]."""
    body = comp(name, status, *inner)
    sub = nodes.Subtree(name, body, name)
    sub.status = status
    g = nodes.ReactiveSequence([cnd(), sub], name=name)
    g.status = status
    return g


ORDER = ('safety_stop', 'stuck', 'plan', 'task_mission', 'nav', 'route', 'gameplay')


def std_root(winner, status=RUNNING, task_inner=()):
    """winner 앞 자식은 FAILURE, winner는 status, 뒤는 쉬는 중(None). winner None이면 전부 FAILURE."""
    kids, seen = [], False
    for name in ORDER:
        if name == winner:
            st, seen = status, True
        else:
            st = None if seen else FAILURE
        kids.append(task(name, st, task_inner if name == winner else ()) if name == 'task_mission' else leaf(name, st))
    return nodes.ReactiveFallback(kids, name='root')


def untouched_root():
    return nodes.ReactiveFallback([leaf(n) for n in ORDER], name='root')


class FakeBB:
    def __init__(self, **kw):
        self.d = dict(kw)

    def get(self, key, default=None):
        return self.d.get(key, default)

    def set(self, key, value):
        self.d[key] = value


class FakeAct:
    def __init__(self):
        self.last_look_ns = -10 ** 18
        self.releases = 0
        self.pressing = False
        self.queries = []

    def active_recently(self, keys, now_ns, grace_ms=600):
        self.queries.append((tuple(keys), now_ns))
        return self.pressing

    def release_all(self):
        self.releases += 1


class BareAct:
    """last_look_ns·active_recently가 없는 actuator."""

    def __init__(self):
        self.releases = 0

    def release_all(self):
        self.releases += 1


class FakeCard:
    def __init__(self, mission=None, controls=None, roi=None):
        self._mission, self._controls, self._roi = mission, controls or {}, roi

    def mission(self):
        return None if self._mission is None else json.loads(json.dumps(self._mission))

    def control(self, name):
        return self._controls.get(name)

    def motion_roi(self):
        return self._roi


def cmd(choice, seq=1, events=()):
    return NavCommand(choice, seq, False, {'choice': choice, 'seq': seq, 'since_ns': None, 'until_ns': None, 'key': None,
                                           'last': None, 'last_ok': None, 'last_goal_delta': None}, tuple(events))


class RecNav:
    """update 인자를 적고 미리 정한 NavCommand를 차례로 돌려주는 가짜 Navigator."""

    def __init__(self, cmds=()):
        self.updates, self.halts, self.cmds, self.boom = [], [], list(cmds), None

    def update(self, inp, owner, body_failed=False):
        self.updates.append((inp, owner, body_failed))
        if self.boom is not None:
            raise RuntimeError(self.boom)
        return self.cmds.pop(0) if self.cmds else cmd(None)

    def halt(self, now_ns, reason='halt'):
        self.halts.append((now_ns, reason))
        return NavCommand(None, 0, True, {'choice': None}, ())

    def summary(self):
        return {}


def gp_snap(**signals):
    return {'belief': NS(state_class='gameplay'), 'obs': {'signals': signals}}


class Rig:
    def __init__(self, card=None, navigator=None, **kw):
        self.events, self.bb, self.act = [], FakeBB(), FakeAct()
        self.card = card if card is not None else FakeCard()
        self.ns = NavStep(self.card, lambda src, kind, data: self.events.append((src, kind, dict(data))), **kw)
        if navigator is not None:
            self.ns.navigator = navigator
        self.nav = navigator
        self.root = std_root('gameplay')
        self.t = 10_000 * MS

    def step(self, root=None, snap=None, dt_ms=100, look_ago_ms=None, **kw):
        self.t += int(dt_ms * MS)
        if look_ago_ms is not None:
            self.act.last_look_ns = self.t - int(look_ago_ms * MS)
        self.ns.step(snap if snap is not None else gp_snap(), self.bb, self.act, root if root is not None else self.root,
                     self.t, **kw)

    def owner(self):
        return self.nav.updates[-1][1]

    def inputs(self):
        return self.nav.updates[-1][0]


def rec_rig(**kw):
    return Rig(navigator=RecNav(), **kw)


# ------------------------------------------------------------------ owner 분류

class ClassifyTest(unittest.TestCase):
    def check(self, root, owner, label, **kw):
        rig = rec_rig(**kw)
        rig.step(root)
        self.assertEqual(rig.owner(), owner)
        self.assertEqual(list(rig.ns.summary()['owner_ms']), [label])

    def test_nav_running(self):
        self.check(std_root('nav'), 'nav', 'nav')

    def test_nav_success_counts_too(self):
        self.check(std_root('nav', SUCCESS), 'nav', 'nav')

    def test_stuck(self):
        self.check(std_root('stuck'), 'stuck', 'stuck')

    def test_task_inner_branch(self):
        inner = [leaf('mission_fire_hold', FAILURE), leaf('mission_prompt', RUNNING), leaf('mission_marker')]
        self.check(std_root('task_mission', task_inner=inner), 'mission_prompt', 'mission_prompt')

    def test_task_inner_instant_success(self):
        inner = [leaf('mission_pitch', FAILURE), leaf('mission_talk_hold', SUCCESS)]
        self.check(std_root('task_mission', task_inner=inner), 'mission_talk_hold', 'mission_talk_hold')

    def test_task_without_inner_winner_is_task_name(self):
        self.check(std_root('task_mission', task_inner=[leaf('mission_fire_hold', FAILURE)]), 'task_mission', 'task_mission')
        self.check(std_root('task_mission'), 'task_mission', 'task_mission')

    def test_task_inner_subtree_goes_one_level_only(self):
        deep = nodes.Subtree('explore_roam', comp('explore_roam', RUNNING, leaf('deeper', RUNNING)), 'explore_roam')
        deep.status = RUNNING
        self.check(std_root('task_mission', task_inner=[deep]), 'explore_roam', 'explore_roam')

    def test_instant_success_winner_at_root(self):
        self.check(std_root('plan', SUCCESS), 'plan', 'plan')

    def test_other_branch_name(self):
        self.check(std_root('safety_stop'), 'safety_stop', 'safety_stop')

    def test_filler_route(self):
        self.check(std_root('route'), None, 'safety_net')

    def test_last_child_is_filler(self):
        self.check(std_root('gameplay'), None, 'safety_net')
        self.check(std_root('gameplay', SUCCESS), None, 'safety_net')

    def test_custom_filler_names(self):
        self.check(std_root('plan'), None, 'safety_net', filler_names=('plan', 'route'))

    def test_no_winner_and_before_first_tick(self):
        self.check(std_root(None), None, 'none')
        self.check(untouched_root(), None, 'none')

    def test_custom_branch_name(self):
        root = nodes.ReactiveFallback([leaf('stuck', FAILURE), leaf('nv', RUNNING), leaf('fill', None)], name='root')
        self.check(root, 'nav', 'nav', branch_name='nv')

    def test_behavior_tree_object_uses_its_root(self):
        self.check(BehaviorTree(std_root('stuck')), 'stuck', 'stuck')

    def test_no_owner_reaches_navigator_when_nobody_holds(self):
        rig = rec_rig()
        rig.step(std_root('gameplay'))
        rig.step(std_root(None))
        rig.step(untouched_root())
        self.assertEqual([u[1] for u in rig.nav.updates], [None, None, None])


# ------------------------------------------------------------------ 실제 Navigator와 이어 돌리기

class RealNavTest(unittest.TestCase):
    def rig(self, mission=None, **kw):
        return Rig(card=FakeCard(mission if mission is not None else {'nav': {}}), **kw)

    def test_nobody_holds_starts_commitment_and_writes_bb(self):
        rig = self.rig({'nav': {'commit_ms': {'follow_route': 7000}}})
        rig.step(snap=gp_snap(route_visible=True))
        nav = rig.bb.get('nav')
        self.assertEqual(nav['choice'], 'follow_route')
        self.assertEqual(nav['until_ns'] - nav['since_ns'], 7000 * MS)
        self.assertEqual([(s, k) for s, k, _ in rig.events], [('nav', 'nav_start')])
        self.assertEqual(rig.events[0][2]['choice'], 'follow_route')

    def test_other_branch_holds_defers_start(self):
        rig = self.rig()
        inner = [leaf('mission_prompt', RUNNING)]
        rig.step(std_root('task_mission', task_inner=inner), snap=gp_snap(route_visible=True))
        self.assertIsNone(rig.bb.get('nav')['choice'])
        self.assertEqual(rig.events, [])

    def test_halt_emits_nav_end_and_releases(self):
        rig = self.rig()
        rig.step(snap=gp_snap(route_visible=True))
        self.assertIsNotNone(rig.bb.get('nav')['choice'])
        rig.events.clear()
        rig.ns.halt(rig.t + 50 * MS, rig.act)
        self.assertEqual([(s, k, d['reason']) for s, k, d in rig.events], [('nav', 'nav_end', 'halt')])
        self.assertEqual(rig.act.releases, 1)
        self.assertIsNone(rig.bb.get('nav'))

    def test_halt_without_commitment_still_releases(self):
        rig = self.rig()
        rig.ns.halt(rig.t, rig.act, 'stop')
        self.assertEqual(rig.events, [])
        self.assertEqual(rig.act.releases, 1)

    def test_halt_reason_passes_through(self):
        rig = self.rig()
        rig.step(snap=gp_snap(route_visible=True))
        rig.events.clear()
        rig.ns.halt(rig.t + MS, rig.act, 'shutdown')
        self.assertEqual(rig.events[0][2]['reason'], 'shutdown')

    def test_summary_is_json_serializable_with_wiring_keys(self):
        rig = self.rig()
        rig.step(snap=gp_snap(route_visible=True))
        rig.step(snap=gp_snap(route_visible=True), dt_ms=300)
        s = rig.ns.summary()
        json.dumps(s)
        for key in ('owner_ms', 'nav_own_ratio', 'safety_net_ratio', 'wiring_errors', 'last_error', 'per_choice', 'breaks'):
            self.assertIn(key, s)
        self.assertEqual(s['wiring_errors'], 0)
        self.assertIsNone(s['last_error'])


# ------------------------------------------------------------------ body_failed

class BodyFailedTest(unittest.TestCase):
    def test_true_only_on_that_tick(self):
        rig = rec_rig()
        rig.nav.cmds = [cmd('follow_route')] * 4
        rig.step()
        self.assertFalse(rig.nav.updates[-1][2])
        rig.bb.set('nav_body_failed', 'follow_route')
        rig.step()
        self.assertTrue(rig.nav.updates[-1][2])
        self.assertIsNone(rig.bb.get('nav_body_failed'))
        rig.step()
        self.assertFalse(rig.nav.updates[-1][2])

    def test_other_choice_is_not_our_failure_but_is_cleared(self):
        rig = rec_rig()
        rig.nav.cmds = [cmd('follow_route')] * 3
        rig.step()
        rig.bb.set('nav_body_failed', 'wait')
        rig.step()
        self.assertFalse(rig.nav.updates[-1][2])
        self.assertIsNone(rig.bb.get('nav_body_failed'))

    def test_without_current_choice_is_false(self):
        rig = rec_rig()
        rig.bb.set('nav_body_failed', 'follow_route')
        rig.step()
        self.assertFalse(rig.nav.updates[-1][2])
        self.assertIsNone(rig.bb.get('nav_body_failed'))

    def test_custom_failed_key(self):
        rig = rec_rig(failed_key='leaf_fail')
        rig.nav.cmds = [cmd('wait')] * 2
        rig.step()
        rig.bb.set('leaf_fail', 'wait')
        rig.step()
        self.assertTrue(rig.nav.updates[-1][2])
        self.assertIsNone(rig.bb.get('leaf_fail'))


# ------------------------------------------------------------------ 입력 계산

class InputsTest(unittest.TestCase):
    def test_look_recent_boundary_is_400ms(self):
        for ago, want in ((399.0, True), (400.0, False), (1000.0, False)):
            with self.subTest(ago=ago):
                rig = rec_rig()
                rig.step(look_ago_ms=ago)
                self.assertEqual(rig.inputs().look_recent, want)

    def test_never_looked_is_not_recent(self):
        rig = rec_rig()
        rig.step()
        self.assertFalse(rig.inputs().look_recent)

    def test_actuator_without_look_or_keys_is_not_filtered(self):
        rig = rec_rig()
        rig.act = BareAct()
        rig.step(snap=gp_snap(self_motion=0.5))
        self.assertFalse(rig.inputs().look_recent)
        self.assertTrue(rig.inputs().moving)            # moving_keys_active None: 거르지 않는다

    def test_move_keys_pressed_is_forwarded(self):
        rig = rec_rig()
        snap = gp_snap(self_motion=0.5)
        rig.act.pressing = True
        rig.step(snap=snap)
        self.assertTrue(rig.inputs().moving)
        self.assertEqual(rig.act.queries[-1][1], rig.t)
        rig.act.pressing = False
        rig.step(snap=snap)
        self.assertIsNone(rig.inputs().moving)          # 이동 키를 안 누르면 모름
        rig.act.pressing = True
        rig.step(snap=snap, look_ago_ms=100)
        self.assertFalse(rig.inputs().moving)           # 회전 중은 이동이 아니다

    def test_move_keys_from_card_controls(self):
        controls = {'forward': {'key': 'up'}, 'back': {'key': 'down'}, 'left': {'key': 'lt'}, 'right': {'key': 'rt'},
                    'jump': {'key': 'space'}}
        rig = rec_rig(card=FakeCard(controls=controls))
        rig.step()
        self.assertEqual(rig.act.queries[-1][0], ('up', 'down', 'lt', 'rt'))

    def test_move_keys_default_wasd_without_controls(self):
        rig = rec_rig()
        rig.step()
        self.assertEqual(rig.act.queries[-1][0], ('w', 'a', 's', 'd'))

    def test_prompt_ready_is_forwarded(self):
        rig = rec_rig()
        rig.step()
        self.assertFalse(rig.inputs().prompt_ready)
        rig.step(prompt_ready=True)
        self.assertTrue(rig.inputs().prompt_ready)

    def test_motion_ok_order(self):
        snap = gp_snap(self_motion=0.05)
        cases = (
            ('spec wins over roi', {'nav': {'motion_ok': 0.1}}, {'ok': 0.01}, False),
            ('roi when spec lacks it', {'nav': {}}, {'ok': 0.06}, False),
            ('roi lower than motion', {'nav': {}}, {'ok': 0.04}, True),
            ('default 0.03', {'nav': {}}, None, True),
            ('spec out of range falls to roi', {'nav': {'motion_ok': 5}}, {'ok': 0.06}, False),
        )
        for label, mission, roi, want in cases:
            with self.subTest(label):
                rig = rec_rig(card=FakeCard(mission, roi=roi))
                rig.act.pressing = True
                rig.step(snap=snap)
                self.assertEqual(rig.inputs().moving, want)
        rig = rec_rig(card=FakeCard({'nav': {}}))
        rig.act.pressing = True
        rig.step(snap=gp_snap(self_motion=0.02))
        self.assertFalse(rig.inputs().moving)

    def test_near_m_from_card_marker(self):
        rig = rec_rig(card=FakeCard({'nav': {}, 'marker': {'near_m': 10}}))
        rig.step(snap=gp_snap(marker_seen=True))
        self.assertFalse(rig.inputs().marker_near_ok)    # 가깝다는 증거가 없다
        rig.step(snap=gp_snap(marker_seen=True, objective_close=True))
        self.assertTrue(rig.inputs().marker_near_ok)
        rig = rec_rig(card=FakeCard({'nav': {}}))
        rig.step(snap=gp_snap(marker_seen=True))
        self.assertTrue(rig.inputs().marker_near_ok)     # near_m이 없으면 거르지 않는다

    def test_now_ns_is_plain_int(self):
        rig = rec_rig()
        rig.step()
        self.assertIs(type(rig.inputs().now_ns), int)
        rig.ns.step(gp_snap(), rig.bb, rig.act, rig.root, float(rig.t + 100 * MS))     # float 시각도 int로 정규화
        self.assertIs(type(rig.inputs().now_ns), int)


# ------------------------------------------------------------------ 키 떼기·사건·오류

class ReleaseEmitErrorTest(unittest.TestCase):
    def test_release_once_when_choice_goes_away(self):
        rig = rec_rig()
        rig.nav.cmds = [cmd('wait'), cmd('wait'), cmd('explore_unvisited', 2), cmd(None), cmd(None), cmd(None)]
        seen = []
        for _ in range(6):
            rig.step()
            seen.append(rig.act.releases)
        self.assertEqual(seen, [0, 0, 0, 1, 1, 1])      # 바꾸는 틱(wait -> explore)에는 떼지 않고 없어질 때 한 번

    def test_no_release_when_another_branch_holds_the_keys(self):
        rig = rec_rig()
        rig.nav.cmds = [cmd('wait'), cmd(None)]
        rig.step()
        rig.step(std_root('plan'))                        # 다른 가지가 쥐었다: 약속이 끝나도 그쪽 키를 떼지 않는다(리뷰 P2-1)
        self.assertEqual(rig.act.releases, 0)

    def test_bb_nav_is_the_command_bb(self):
        rig = rec_rig()
        rig.nav.cmds = [cmd('wait', 3), cmd(None, 3)]
        rig.step()
        self.assertEqual(rig.bb.get('nav')['choice'], 'wait')
        rig.step()
        self.assertIsNone(rig.bb.get('nav')['choice'])   # nav 가드가 거짓이 되는 값
        self.assertEqual(rig.bb.get('nav')['seq'], 3)

    def test_events_are_emitted_with_nav_source(self):
        ev = ({'kind': 'nav_start', 'data': {'seq': 1}}, {'kind': 'nav_end', 'data': {'seq': 1, 'reason': 'timeout'}})
        rig = rec_rig()
        rig.nav.cmds = [cmd('wait', 1, ev)]
        rig.step()
        self.assertEqual(rig.events, [('nav', 'nav_start', {'seq': 1}), ('nav', 'nav_end', {'seq': 1, 'reason': 'timeout'})])

    def test_exception_clears_bb_and_counts(self):
        rig = rec_rig()
        rig.nav.cmds = [cmd('wait')]
        rig.step()
        self.assertEqual(rig.bb.get('nav')['choice'], 'wait')
        rig.nav.boom = 'first boom'
        rig.step()
        self.assertIsNone(rig.bb.get('nav'))
        self.assertEqual(rig.ns.errors, 1)
        self.assertIn('first boom', rig.ns.last_error)
        rig.nav.boom = 'second boom'
        rig.step()
        s = rig.ns.summary()
        self.assertEqual(s['wiring_errors'], 2)
        self.assertIn('first boom', s['last_error'])     # 첫 예외를 보관한다
        self.assertNotIn('second boom', s['last_error'])
        json.dumps(s)

    def test_recovers_after_exception(self):
        rig = rec_rig()
        rig.nav.boom = 'x'
        rig.step()
        rig.nav.boom = None
        rig.nav.cmds = [cmd('wait')]
        rig.step()
        self.assertEqual(rig.bb.get('nav')['choice'], 'wait')
        self.assertEqual(rig.ns.errors, 1)

    def test_bad_snap_is_counted_not_raised(self):
        rig = Rig(card=FakeCard({'nav': {}}))
        rig.step()
        self.assertIsNotNone(rig.bb.get('nav'))
        rig.ns.step(None, rig.bb, rig.act, rig.root, rig.t + MS)     # 입력을 못 읽어도 틱을 깨지 않는다
        self.assertIsNone(rig.bb.get('nav'))
        self.assertEqual(rig.ns.errors, 1)

    def test_halt_exception_is_counted(self):
        rig = rec_rig()
        rig.nav.halt = mock.Mock(side_effect=RuntimeError('halt boom'))
        rig.ns.halt(rig.t, rig.act)
        self.assertEqual(rig.ns.errors, 1)
        self.assertIn('halt boom', rig.ns.last_error)

    def test_halt_clears_last_bb_and_releases_with_fake_navigator(self):
        rig = rec_rig()
        rig.nav.cmds = [cmd('wait')]
        rig.step()
        rig.ns.halt(rig.t + 1, rig.act, 'why')
        self.assertEqual(rig.nav.halts, [(rig.t + 1, 'why')])
        self.assertIsNone(rig.bb.get('nav'))
        self.assertEqual(rig.act.releases, 1)


# ------------------------------------------------------------------ 시간 소유 집계

class OwnerLedgerTest(unittest.TestCase):
    def test_owner_ms_and_ratios(self):
        rig = rec_rig()
        rig.step(std_root('nav'), dt_ms=0)               # 첫 step은 더할 시간이 없다
        rig.step(std_root('nav'), dt_ms=500)
        rig.step(std_root('gameplay'), dt_ms=5000)       # 상한 1000ms
        s = rig.ns.summary()
        self.assertEqual(s['owner_ms'], {'nav': 500.0, 'safety_net': 1000.0})
        self.assertAlmostEqual(s['nav_own_ratio'], 1 / 3)
        self.assertAlmostEqual(s['safety_net_ratio'], 2 / 3)

    def test_other_labels_are_kept(self):
        rig = rec_rig()
        rig.step(std_root('stuck'), dt_ms=0)
        rig.step(std_root(None), dt_ms=200)
        rig.step(std_root('safety_stop'), dt_ms=300)
        self.assertEqual(rig.ns.summary()['owner_ms'], {'stuck': 0.0, 'none': 200.0, 'safety_stop': 300.0})

    def test_empty_summary_ratios_are_none(self):
        s = rec_rig().ns.summary()
        self.assertEqual(s['owner_ms'], {})
        self.assertIsNone(s['nav_own_ratio'])
        self.assertIsNone(s['safety_net_ratio'])

    def test_zero_total_ratios_are_none(self):
        rig = rec_rig()
        rig.step(std_root('nav'), dt_ms=0)
        s = rig.ns.summary()
        self.assertIsNone(s['nav_own_ratio'])
        self.assertIsNone(s['safety_net_ratio'])

    def test_backwards_clock_adds_nothing(self):
        rig = rec_rig()
        rig.step(std_root('nav'), dt_ms=0)
        rig.step(std_root('nav'), dt_ms=-50)
        self.assertEqual(rig.ns.summary()['owner_ms']['nav'], 0.0)


# ------------------------------------------------------------------ nav_enabled

class EnabledTest(unittest.TestCase):
    def test_four_combinations(self):
        with_clause, without = FakeCard({'nav': {}, 'marker': {}}), FakeCard({'marker': {}})
        self.assertTrue(nav_enabled(with_clause, {'QA_NAV': '1'}))
        self.assertFalse(nav_enabled(with_clause, {'QA_NAV': '0'}))
        self.assertFalse(nav_enabled(with_clause, {}))
        self.assertFalse(nav_enabled(without, {'QA_NAV': '1'}))
        self.assertFalse(nav_enabled(without, {}))

    def test_clause_must_be_a_mapping(self):
        env = {'QA_NAV': '1'}
        self.assertFalse(nav_enabled(FakeCard({'nav': []}), env))
        self.assertFalse(nav_enabled(FakeCard({'nav': None}), env))
        self.assertFalse(nav_enabled(FakeCard(None), env))          # card.mission()이 None
        self.assertFalse(nav_enabled(object(), env))                # mission이 없는 카드

    def test_default_env_is_os_environ(self):
        card = FakeCard({'nav': {}})
        with mock.patch.dict(os.environ, {'QA_NAV': '1'}):
            self.assertTrue(nav_enabled(card))
        with mock.patch.dict(os.environ, {'QA_NAV': '0'}):
            self.assertFalse(nav_enabled(card))
        with mock.patch.dict(os.environ):
            os.environ.pop('QA_NAV', None)
            self.assertFalse(nav_enabled(card))

    def test_constants(self):
        self.assertEqual(nav_wiring.BRANCH, 'nav')


# ------------------------------------------------------------------ 불변식

class InvariantTest(unittest.TestCase):
    def setUp(self):
        self.tree = ast.parse(Path(nav_wiring.__file__).read_text(encoding='utf-8'))

    def test_imports(self):
        names = {n.module for n in ast.walk(self.tree) if isinstance(n, ast.ImportFrom)}
        names |= {a.name for n in ast.walk(self.tree) if isinstance(n, ast.Import) for a in n.names}
        self.assertEqual(names, {'__future__', 'math', 'os', 'typing', 'agent.bt.nodes', 'agent.contracts',
                                 'agent.runtime.navigator'})

    def test_no_file_io_or_clock(self):
        called = set()
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call):
                called.add(n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, 'attr', None))
        banned = {'open', 'read_text', 'write_text', 'read_bytes', 'write_bytes', 'dump', 'load', 'dumps', 'loads', 'time',
                  'time_ns', 'monotonic', 'monotonic_ns', 'perf_counter', 'perf_counter_ns', 'sleep', 'system', 'popen'}
        self.assertEqual(called & banned, set())

    def test_os_is_only_used_for_environ(self):
        attrs = {n.attr for n in ast.walk(self.tree)
                 if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name) and n.value.id == 'os'}
        self.assertEqual(attrs, {'environ'})

    def test_no_instance_at_import(self):
        values = vars(nav_wiring).values()
        self.assertEqual([v for v in values if isinstance(v, NavStep)], [])


if __name__ == '__main__':
    unittest.main()
