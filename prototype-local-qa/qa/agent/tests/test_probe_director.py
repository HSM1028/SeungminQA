"""탐침 감독 시험: 시작 조건, 장소·종류 선택, 선점, 복귀 확인, 사건."""
import json
import unittest
from pathlib import Path

from agent.bt import TickContext, default_registry
from agent.contracts import Belief, Blackboard, Observation
from agent.probe.director import ProbeDirector, hamming
from agent.probe.leaves import register_probe_leaves
from agent.world.gamecard import GameCard

ARENA = Path(__file__).resolve().parents[2] / 'games' / 'arena' / 'gamecard.json'
A = '0000000000000000'
A_NEAR = '000000000000000f'      # A와 거리 4
B = 'ffffffffffffffff'           # A와 거리 64
C = 'ffff000000000000'           # A와 거리 16
MS = 1_000_000


def card(allowed=('wall_rub', 'corner_wedge', 'interact_spam'), ratio=None, cooldown=None):
    with open(ARENA, encoding='utf-8') as f:
        d = json.load(f)
    p = d['rules']['probe']
    p['allowed'] = list(allowed)
    if ratio is not None:
        p['session_ratio'] = ratio
    if cooldown is not None:
        p['cooldown_ms'] = cooldown
    return GameCard.from_dict(d)


def snap(state_class='gameplay', motion=0.5, place=A):
    signals = {}
    if motion is not None:
        signals['motion'] = motion
    if place is not None:
        signals['place'] = place
    return {'belief': Belief(state_class, state_class, 0, 1, 1.0),
            'obs': Observation(0, 1, state_class, 1.0, signals)}


class Rig:
    def __init__(self, c=None, **kw):
        self.events = []
        self.d = ProbeDirector(c or card(), lambda s, k, data: self.events.append((s, k, dict(data))),
                               **kw)
        self.bb = Blackboard({'mode': 'progress'})

    def of(self, kind):
        return [data for _, k, data in self.events if k == kind]

    def tick_due(self, s, t_ms):
        """한 틱: update 다음 due."""
        self.d.update(s, t_ms * MS)
        return self.d.due(s, t_ms * MS)

    def run_probe(self, s, t_ms, dur_ms, back_s=None):
        """t에 시작해 dur 뒤 끝내고 복귀 틱까지. 끝난 시각(ms)을 준다."""
        self.assert_started(s, t_ms)
        self.d.mark('step', self.d.selected()['kind'], 'w', (t_ms + 1) * MS)
        self.d.update(s, (t_ms + dur_ms) * MS)
        self.d.due(s, (t_ms + dur_ms) * MS)
        self.d.finish(self.bb, (t_ms + dur_ms) * MS)
        end = t_ms + dur_ms + 50
        self.d.update(back_s or snap(), end * MS)
        return end

    def assert_started(self, s, t_ms):
        if not self.tick_due(s, t_ms):
            raise AssertionError(f'due가 False (t={t_ms}ms)')
        self.d.begin(self.bb, t_ms * MS)


class TestStart(unittest.TestCase):
    def test_hamming(self):
        self.assertEqual(hamming(A, B), 64)
        self.assertEqual(hamming(A, A_NEAR), 4)
        self.assertIsNone(hamming('zz', A))
        self.assertIsNone(hamming(None, A))

    def test_not_gameplay_never_starts(self):
        r = Rig()
        for cls in ('menu', 'loading', 'dead', 'unknown', 'dialog', 'forbidden', 'cutscene'):
            self.assertFalse(r.tick_due(snap(cls), 0), cls)
        self.assertTrue(r.tick_due(snap('gameplay'), 100))

    def test_no_allowed_probe(self):
        r = Rig(card(allowed=[]))
        self.assertFalse(r.tick_due(snap(), 0))
        # 카드에는 있지만 만들 수 없는 것(아레나는 점프 없음)도 허용된 것으로 치지 않는다
        r = Rig(card(allowed=['jump_spam']))
        self.assertFalse(r.tick_due(snap(), 0))

    def test_new_place_opportunity(self):
        r = Rig(min_interval_ms=0, c=card(cooldown=0), place_distance=10)
        end = r.run_probe(snap(place=A), 0, 100)
        self.assertFalse(r.tick_due(snap(place=A), end + 1000))        # 같은 장소, 움직이는 중
        self.assertFalse(r.tick_due(snap(place=A_NEAR), end + 1100))   # 거리 4 <= 10
        self.assertTrue(r.tick_due(snap(place=C), end + 1200))         # 거리 16 > 10
        self.assertEqual(r.d.selected()['place'], C)

    def test_place_distance_boundary(self):
        r = Rig(min_interval_ms=0, c=card(cooldown=0), place_distance=16)
        end = r.run_probe(snap(place=A), 0, 100)
        self.assertFalse(r.tick_due(snap(place=C), end + 1000))        # 16 <= 16

    def test_still_screen_opportunity(self):
        r = Rig(min_interval_ms=0)
        end = r.run_probe(snap(place=A), 0, 100)
        t = end + 1000
        s = snap(motion=0.0, place=A)
        self.assertFalse(r.tick_due(s, t))
        self.assertFalse(r.tick_due(s, t + 500))
        self.assertFalse(r.tick_due(s, t + 1000))          # 정확히 1초는 아직
        self.assertTrue(r.tick_due(s, t + 1050))           # 1초 넘음
        self.assertEqual(r.d.selected()['place'], A)

    def test_motion_resets_still_timer(self):
        r = Rig(min_interval_ms=0)
        end = r.run_probe(snap(place=A), 0, 100)
        t = end + 1000
        self.assertFalse(r.tick_due(snap(motion=0.0), t))
        self.assertFalse(r.tick_due(snap(motion=0.0), t + 900))
        self.assertFalse(r.tick_due(snap(motion=0.3), t + 950))   # 움직임
        self.assertFalse(r.tick_due(snap(motion=0.0), t + 1000))
        self.assertFalse(r.tick_due(snap(motion=0.0), t + 1900))
        self.assertTrue(r.tick_due(snap(motion=0.0), t + 2100))

    def test_no_fingerprint_only_still(self):
        r = Rig()
        self.assertFalse(r.tick_due(snap(motion=0.5, place=None), 0))
        self.assertFalse(r.tick_due(snap(motion=0.5, place=None), 5000))
        self.assertFalse(r.tick_due(snap(motion=0.0, place=None), 6000))
        self.assertTrue(r.tick_due(snap(motion=0.0, place=None), 7100))
        self.assertIsNone(r.d.selected()['place'])

    def test_unreadable_fingerprint_is_ignored(self):
        r = Rig()
        self.assertFalse(r.tick_due(snap(place='not-hex'), 0))

    def test_min_interval(self):
        r = Rig(min_interval_ms=30000)
        end = r.run_probe(snap(place=A), 0, 100)
        self.assertFalse(r.tick_due(snap(place=B), end + 100))
        self.assertFalse(r.tick_due(snap(place=B), 100 + 29_000))
        self.assertTrue(r.tick_due(snap(place=B), 100 + 30_000))

    def test_budget_ratio(self):
        r = Rig(min_interval_ms=0, c=card(ratio=0.2))
        end = r.run_probe(snap(place=A), 0, 10_000)        # 10초 씀
        self.assertFalse(r.tick_due(snap(place=B), 20_000))    # 10/20 = 0.5 > 0.2
        self.assertFalse(r.tick_due(snap(place=B), 49_000))    # 10/49 > 0.2
        self.assertTrue(r.tick_due(snap(place=B), 50_000))     # 10/50 = 0.2 이하

    def test_zero_ratio_disables(self):
        r = Rig(c=card(ratio=0.0))
        self.assertFalse(r.tick_due(snap(), 0))
        self.assertFalse(r.tick_due(snap(), 100_000))

    def test_session_starts_at_first_update(self):
        r = Rig(min_interval_ms=0, c=card(ratio=0.2))
        r.d.update(snap(), 1_000_000 * MS)         # 세션 시작은 이 시각
        self.assertTrue(r.d.due(snap(), 1_000_000 * MS))

    def test_no_new_probe_while_returning(self):
        r = Rig(min_interval_ms=0, c=card(ratio=1.0))
        r.assert_started(snap(place=A), 0)
        r.d.finish(r.bb, 100 * MS)
        # 복귀 확인 중(움직임이 작아 아직 못 돌아옴)
        s = snap(place=B, motion=0.0)
        r.d.update(s, 200 * MS)
        self.assertFalse(r.d.due(s, 200 * MS))


class TestSelection(unittest.TestCase):
    def test_due_stays_true_while_in_progress(self):
        r = Rig()
        r.assert_started(snap(), 0)
        for t in (50, 100, 150):
            self.assertTrue(r.tick_due(snap('menu', 0.0), t))      # 진행 중이면 조건과 무관
        r.d.finish(r.bb, 200 * MS)
        self.assertFalse(r.tick_due(snap(), 250))                  # finish 뒤엔 False

    def test_selected_fields_and_blackboard(self):
        r = Rig()
        self.assertIsNone(r.d.selected())
        r.assert_started(snap(place=A), 0)
        sel = r.d.selected()
        self.assertEqual(set(sel), {'id', 'kind', 'place', 'budget_ms'})
        self.assertEqual(sel['place'], A)
        self.assertEqual(sel['budget_ms'], 20000)
        self.assertIn(sel['kind'], ('wall_rub', 'corner_wedge', 'interact_spam'))
        self.assertEqual(r.bb.get('probe'), sel)
        self.assertEqual(r.bb.get('mode'), 'probe')
        r.d.finish(r.bb, 100 * MS)
        self.assertEqual(r.bb.get('mode'), 'progress')
        self.assertIsNone(r.bb.get('probe'))
        self.assertIsNone(r.d.selected())

    def test_fresh_combos_first_then_cooldown(self):
        r = Rig(min_interval_ms=0, c=card(ratio=1.0, cooldown=120_000))
        r.run_probe(snap(place=A), 0, 100)
        kinds = [r.of('probe_start')[-1]['kind']]
        for t in (10_000, 20_000):
            self.still_probe(r, t)
            kinds.append(r.of('probe_start')[-1]['kind'])
        self.assertEqual(sorted(kinds), ['corner_wedge', 'interact_spam', 'wall_rub'])
        self.assertEqual(len(r.of('probe_start')), 3)
        # 세 조합 모두 쿨다운 중
        s = snap(motion=0.0, place=A)
        r.d.update(snap(motion=0.5), 30_000 * MS)
        self.assertFalse(r.tick_due(s, 40_000))
        self.assertFalse(r.tick_due(s, 41_200))
        # 가장 먼저 한 조합의 쿨다운이 끝난 때, 그것만 다시 고른다
        self.assertFalse(r.tick_due(snap(motion=0.5), 124_000))
        self.assertFalse(r.tick_due(s, 124_100))
        self.assertTrue(r.tick_due(s, 125_200))
        self.assertEqual(r.d.selected()['kind'], kinds[0])
        self.assertEqual(r.d.stats()['combos'], 3)

    def still_probe(self, r, t):
        """같은 장소에서 화면 정지 기회로 탐침을 시작해 끝낸다."""
        s = snap(motion=0.0, place=A)
        self.assertFalse(r.tick_due(s, t))
        self.assertTrue(r.tick_due(s, t + 1100))
        r.d.begin(r.bb, (t + 1100) * MS)
        r.d.finish(r.bb, (t + 1200) * MS)
        r.d.update(snap(), (t + 1300) * MS)

    def test_new_place_gets_fresh_kinds_again(self):
        r = Rig(min_interval_ms=0, c=card(ratio=1.0, cooldown=120_000))
        end = r.run_probe(snap(place=A), 0, 100)
        r.run_probe(snap(place=B), end + 1000, 100)
        self.assertEqual(r.d.stats()['combos'], 2)
        self.assertEqual([e['place'] for e in r.of('probe_start')], [A, B])

    def test_same_seed_same_choices(self):
        def sequence(seed):
            r = Rig(min_interval_ms=0, c=card(ratio=1.0, cooldown=0), seed=seed)
            out = []
            t = 0
            places = ['00' * 8, 'ff' * 8, 'f0' * 8, '0f' * 8, 'aa' * 8, '55' * 8, 'ff00' * 4, '00ff' * 4]
            for p in places:
                t = r.run_probe(snap(place=p), t + 1000, 100)
                out.append(r.of('probe_start')[-1]['kind'])
            return out
        self.assertEqual(sequence(7), sequence(7))
        self.assertEqual(sequence(123), sequence(123))


class TestPreemptAndReturn(unittest.TestCase):
    def test_preempted_when_due_not_called(self):
        r = Rig()
        r.assert_started(snap(), 0)
        r.tick_due(snap(), 50)                       # 틱 2: due 불림
        r.d.update(snap(motion=0.0), 100 * MS)       # 틱 3: 복귀 가지가 선점해 due 안 불림
        self.assertEqual(r.bb.get('mode'), 'probe')  # 아직 모름
        self.assertFalse(r.of('probe_end'))
        r.d.update(snap(motion=0.0), 150 * MS)       # 틱 4: 선점으로 끝냄
        self.assertEqual(r.bb.get('mode'), 'progress')
        self.assertIsNone(r.bb.get('probe'))
        self.assertFalse(r.of('probe_end'))          # 복귀 확인 중
        r.d.update(snap(motion=0.5), 200 * MS)
        ends = r.of('probe_end')
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]['reason'], 'preempted')
        self.assertTrue(ends[0]['returned'])
        self.assertEqual(ends[0]['ms'], 50.0)         # 시작부터 마지막으로 due가 불린 틱까지

    def test_preempted_ends_only_once(self):
        r = Rig()
        r.assert_started(snap(), 0)
        for t in range(100, 40_000, 100):
            r.d.update(snap('menu', 0.0), t * MS)
        self.assertEqual(len(r.of('probe_end')), 1)
        self.assertFalse(r.of('probe_end')[0]['returned'])

    def test_selected_but_never_begun_is_dropped(self):
        r = Rig()
        self.assertTrue(r.tick_due(snap(), 0))       # 골랐지만 begin이 안 불림
        r.d.update(snap(), 50 * MS)                  # due가 불렸으니 한 틱은 둠
        r.d.update(snap(), 100 * MS)                 # 이번에는 due가 안 불림
        self.assertIsNone(r.d.selected())
        self.assertFalse(r.of('probe_start'))
        self.assertFalse(r.of('probe_end'))

    def test_return_true_within_budget(self):
        r = Rig(return_budget_ms=10_000)
        r.assert_started(snap(), 0)
        r.d.update(snap(), 1000 * MS)
        r.d.due(snap(), 1000 * MS)
        r.d.finish(r.bb, 1000 * MS)
        r.d.update(snap(motion=0.02), 2000 * MS)             # 0.02는 넘지 않음
        r.d.update(snap('menu', 0.9), 3000 * MS)             # 게임플레이 아님
        self.assertFalse(r.of('probe_end'))
        r.d.update(snap(motion=0.9), 5000 * MS)
        ends = r.of('probe_end')
        self.assertEqual(len(ends), 1)
        self.assertTrue(ends[0]['returned'])
        self.assertEqual(ends[0]['reason'], 'done')
        self.assertEqual(ends[0]['ms'], 1000.0)
        self.assertEqual(set(ends[0]), {'id', 'kind', 'ms', 'returned', 'reason'})
        r.d.update(snap(motion=0.9), 6000 * MS)               # 다시 안 남
        self.assertEqual(len(r.of('probe_end')), 1)

    def test_return_false_after_budget(self):
        r = Rig(return_budget_ms=10_000)
        r.assert_started(snap(), 0)
        r.d.update(snap(), 1000 * MS)
        r.d.due(snap(), 1000 * MS)
        r.d.finish(r.bb, 1000 * MS)
        r.d.update(snap(motion=0.0), 5000 * MS)
        r.d.update(snap(motion=0.0), 10_999 * MS)
        self.assertFalse(r.of('probe_end'))
        r.d.update(snap(motion=0.0), 11_000 * MS)             # 예산 끝
        ends = r.of('probe_end')
        self.assertEqual(len(ends), 1)
        self.assertFalse(ends[0]['returned'])
        r.d.update(snap(motion=0.9), 12_000 * MS)
        self.assertEqual(len(r.of('probe_end')), 1)
        self.assertEqual(r.d.stats()['returned'], 0)
        self.assertEqual(r.d.stats()['ended'], 1)

    def test_late_motion_after_budget_is_false(self):
        r = Rig(return_budget_ms=10_000)
        r.assert_started(snap(), 0)
        r.d.update(snap(), 1000 * MS)
        r.d.due(snap(), 1000 * MS)
        r.d.finish(r.bb, 1000 * MS)
        r.d.update(snap(motion=0.9), 11_001 * MS)
        self.assertFalse(r.of('probe_end')[0]['returned'])


class TestEvents(unittest.TestCase):
    def test_start_once_and_fields(self):
        r = Rig()
        r.assert_started(snap(), 0)
        r.d.begin(r.bb, 10 * MS)
        r.d.begin(r.bb, 20 * MS)
        starts = r.of('probe_start')
        self.assertEqual(len(starts), 1)
        self.assertEqual(set(starts[0]), {'id', 'kind', 'place', 'budget_ms'})
        self.assertTrue(all(s == 'probe' for s, _, _ in r.events))

    def test_mark_event_and_ignored_when_idle(self):
        r = Rig()
        r.d.mark('x', 'wall_rub', 'w', 0)
        self.assertFalse(r.of('probe_action'))
        r.assert_started(snap(), 0)
        kind = r.d.selected()['kind']
        r.d.mark('turn_left', kind, None, 5 * MS)
        acts = r.of('probe_action')
        self.assertEqual(acts, [{'id': r.d.selected()['id'], 'step': 'turn_left',
                                 'kind': kind, 'key': None}])

    def test_begin_without_selection_is_false(self):
        r = Rig()
        self.assertFalse(r.d.begin(r.bb, 0))
        self.assertIsNone(r.bb.get('probe'))

    def test_stats(self):
        r = Rig(min_interval_ms=0, c=card(ratio=1.0))
        self.assertEqual(r.d.stats(), {'probes': 0, 'ended': 0, 'spent_ms': 0.0,
                                       'combos': 0, 'returned': 0})
        end = r.run_probe(snap(place=A), 0, 500)
        r.run_probe(snap(place=B), end + 1000, 300)
        st = r.d.stats()
        self.assertEqual(st['probes'], 2)
        self.assertEqual(st['spent_ms'], 800.0)
        self.assertEqual(st['combos'], 2)
        self.assertEqual(st['returned'], 2)
        self.assertEqual(st['ended'], 2)


class TestLeaves(unittest.TestCase):
    def ctx(self, services, now=0):
        bb = Blackboard()
        return TickContext(bb, snap(), now, None, lambda s, k, d: None, services)

    def test_registered_with_params(self):
        reg = default_registry()
        register_probe_leaves(reg)
        self.assertEqual(reg.get_condition('probe_selected').params, ('kind',))
        mark = reg.get_action('probe_mark')
        self.assertTrue(mark.instant)
        self.assertEqual(mark.required, frozenset({'step', 'kind'}))
        self.assertEqual(mark.params, ('step', 'kind', 'key'))
        for name in ('probe_begin', 'probe_finish'):
            self.assertTrue(reg.get_action(name).instant)
        self.assertEqual(reg.get_condition('probe_due').params, ())

    def test_without_director(self):
        reg = default_registry()
        register_probe_leaves(reg)
        ctx = self.ctx({})
        self.assertFalse(reg.get_condition('probe_due').impl(ctx))
        self.assertFalse(reg.get_condition('probe_selected').impl(ctx, kind='wall_rub'))
        for name, args in (('probe_begin', {}), ('probe_finish', {}),
                           ('probe_mark', {'step': 's', 'kind': 'wall_rub'})):
            self.assertEqual(reg.get_action(name).impl(ctx, **args).value, 'failure')

    def test_with_director(self):
        reg = default_registry()
        register_probe_leaves(reg)
        r = Rig()
        ctx = self.ctx({'probe': r.d})
        ctx.bb = r.bb
        r.d.update(ctx.snap, 0)
        self.assertTrue(reg.get_condition('probe_due').impl(ctx))
        kind = r.d.selected()['kind']
        self.assertTrue(reg.get_condition('probe_selected').impl(ctx, kind=kind))
        self.assertFalse(reg.get_condition('probe_selected').impl(ctx, kind='zzz'))
        self.assertEqual(reg.get_action('probe_begin').impl(ctx).value, 'success')
        self.assertEqual(reg.get_action('probe_mark').impl(ctx, step='s', kind=kind).value, 'success')
        self.assertEqual(reg.get_action('probe_finish').impl(ctx).value, 'success')
        self.assertEqual(r.bb.get('mode'), 'progress')
        self.assertEqual(len(r.of('probe_action')), 1)


if __name__ == '__main__':
    unittest.main()
