"""incidents.detectors 시험. 합성 사건 목록으로 각 탐지기의 참·거짓과 "한 번만, 풀리면 다시"를 본다."""
import unittest

from agent.incidents import detectors as d

NS = 1_000_000_000


def E(t, kind, data=None):
    return {'t_ns': round(t * NS), 'src': 'test', 'kind': kind, 'session': 's', 'data': data or {}}


def belief(t, state_class, to='x'):
    return E(t, 'belief_change', {'from': 'y', 'to': to, 'state_class': state_class})


def obs(t, motion=None, dark=None):
    sig = {}
    if motion is not None:
        sig['motion'] = motion
    if dark is not None:
        sig['dark'] = dark
    return E(t, 'observation', {'frame_id': 1, 'state': 's', 'confidence': 1.0, 'signals': sig})


def key_down(t, key='w'):
    return E(t, 'input_sent', {'key': key, 'down': True, 'dx': 0, 'dy': 0, 'tag': ''})


def violation(t, state='s', action='a'):
    return E(t, 'expectation_violation', {'state': state, 'action': action, 'expected': 'e', 'observed': 'o',
                                          'waited_ms': 100})


def feed_all(det, events):
    out = []
    for e in events:
        out += det.feed(e)
    return out


class TerrainStuckTest(unittest.TestCase):
    def test_failed_stuck_recovery_is_candidate(self):
        out = feed_all(d.TerrainStuckDetector(), [
            E(1, 'recovery_start', {'class': 'stuck', 'cause': 'x'}),
            E(61, 'recovery_end', {'class': 'stuck', 'ok': False, 'ms': 60000})])
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual((c['kind'], c['severity']), ('terrain_stuck', 'S2'))
        self.assertEqual((c['t0_ns'], c['t1_ns']), (1 * NS, 61 * NS))

    def test_successful_or_other_class_is_not(self):
        det = d.TerrainStuckDetector()
        self.assertEqual(feed_all(det, [
            E(1, 'recovery_start', {'class': 'stuck'}),
            E(5, 'recovery_end', {'class': 'stuck', 'ok': True, 'ms': 4000}),
            E(6, 'recovery_start', {'class': 'loading'}),
            E(9, 'recovery_end', {'class': 'loading', 'ok': False, 'ms': 3000})]), [])

    def test_start_time_not_reused_for_next_recovery(self):
        det = d.TerrainStuckDetector()
        feed_all(det, [E(1, 'recovery_start', {'class': 'stuck'}),
                       E(5, 'recovery_end', {'class': 'stuck', 'ok': True})])
        out = det.feed(E(70, 'recovery_end', {'class': 'stuck', 'ok': False}))
        self.assertEqual(out[0]['t0_ns'], 70 * NS)  # 짝이 없으면 끝 시각


class SoftlockTest(unittest.TestCase):
    def test_three_in_a_row(self):
        det = d.SoftlockDetector()
        out = feed_all(det, [violation(1), violation(2)])
        self.assertEqual(out, [])
        out = det.feed(violation(3))
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['kind'], out[0]['severity']), ('softlock', 'S2'))
        self.assertEqual((out[0]['t0_ns'], out[0]['t1_ns']), (1 * NS, 3 * NS))
        self.assertEqual((out[0]['detail']['state'], out[0]['detail']['action']), ('s', 'a'))

    def test_fires_once_until_cleared(self):
        det = d.SoftlockDetector()
        self.assertEqual(len(feed_all(det, [violation(i) for i in range(1, 8)])), 1)
        det.feed(E(8, 'transition', {'from': 's', 'to': 't', 'action': 'a', 'ms': 10, 'expected': True}))
        self.assertEqual(len(feed_all(det, [violation(9), violation(10), violation(11)])), 1)

    def test_expected_transition_resets_count(self):
        det = d.SoftlockDetector()
        out = feed_all(det, [violation(1), violation(2),
                             E(3, 'transition', {'from': 's', 'to': 't', 'action': 'a', 'ms': 1, 'expected': True}),
                             violation(4), violation(5)])
        self.assertEqual(out, [])

    def test_other_combination_or_unexpected_transition_does_not_reset(self):
        det = d.SoftlockDetector()
        out = feed_all(det, [violation(1), violation(2),
                             E(3, 'transition', {'from': 's', 'to': 't', 'action': 'other', 'expected': True}),
                             E(4, 'transition', {'from': 's', 'to': 't', 'action': 'a', 'expected': False}),
                             violation(5)])
        self.assertEqual(len(out), 1)

    def test_different_combinations_counted_separately(self):
        det = d.SoftlockDetector()
        out = feed_all(det, [violation(1, action='a'), violation(2, action='b'), violation(3, action='a'),
                             violation(4, action='b')])
        self.assertEqual(out, [])

    def test_threshold_parameter(self):
        self.assertEqual(len(feed_all(d.SoftlockDetector(threshold=2), [violation(1), violation(2)])), 1)


class FreezeTest(unittest.TestCase):
    def still_with_input(self, det, start=0.0, end=6.0):
        out = det.feed(obs(start, motion=0.0))
        out += det.feed(key_down(start + 0.5))
        t = start + 1
        while t <= end:
            out += det.feed(obs(t, motion=0.0))
            t += 1
        return out

    def test_still_with_input_is_freeze(self):
        det = d.FreezeDetector()
        out = self.still_with_input(det)
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['kind'], out[0]['severity']), ('freeze', 'S2'))
        self.assertEqual(out[0]['t0_ns'], 0)
        self.assertEqual(out[0]['t1_ns'], 6 * NS)

    def test_exactly_threshold_is_not_yet(self):
        self.assertEqual(self.still_with_input(d.FreezeDetector(), end=5.0), [])

    def test_still_without_input_is_not_freeze(self):
        det = d.FreezeDetector()
        out = feed_all(det, [obs(t, motion=0.0) for t in range(0, 20)])
        self.assertEqual(out, [])

    def test_key_up_and_mouse_move_are_not_input(self):
        det = d.FreezeDetector()
        out = feed_all(det, [obs(0, motion=0.0),
                             E(1, 'input_sent', {'key': 'w', 'down': False, 'dx': 0, 'dy': 0, 'tag': ''}),
                             E(2, 'input_sent', {'key': None, 'down': None, 'dx': 5, 'dy': 0, 'tag': ''})]
                       + [obs(t, motion=0.0) for t in range(3, 12)])
        self.assertEqual(out, [])

    def test_loading_still_screen_is_not_freeze(self):
        det = d.FreezeDetector()
        det.feed(belief(0, 'loading'))
        out = feed_all(det, [obs(0.5, motion=0.0), key_down(1)] + [obs(t, motion=0.0) for t in range(2, 20)])
        self.assertEqual(out, [])

    def test_cutscene_and_menu_not_counted(self):
        for cls in ('cutscene', 'menu'):
            det = d.FreezeDetector()
            det.feed(belief(0, cls))
            out = feed_all(det, [obs(0.5, motion=0.0), key_down(1)] + [obs(t, motion=0.0) for t in range(2, 20)])
            self.assertEqual(out, [], cls)

    def test_loading_in_the_middle_resets_the_run(self):
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(1), obs(4, motion=0.0)])
        det.feed(belief(4.5, 'loading'))
        det.feed(obs(5, motion=0.0))
        det.feed(belief(8, 'gameplay'))
        out = feed_all(det, [obs(8.5, motion=0.0), key_down(9), obs(12, motion=0.0)])
        self.assertEqual(out, [])  # 새로 센 구간은 3.5초

    def test_once_then_again_after_motion_returns(self):
        det = d.FreezeDetector()
        self.assertEqual(len(self.still_with_input(det, 0, 8)), 1)
        det.feed(obs(9, motion=0.5))
        out = self.still_with_input(det, 10, 17)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['t0_ns'], 10 * NS)

    def test_motion_threshold_boundary(self):
        det = d.FreezeDetector()
        out = feed_all(det, [obs(0, motion=0.001), key_down(0.5)] + [obs(t, motion=0.001) for t in range(1, 10)])
        self.assertEqual(out, [])

    def test_observation_without_motion_is_ignored(self):
        det = d.FreezeDetector()
        out = feed_all(det, [obs(0, motion=0.0), key_down(0.5), obs(3), obs(7, motion=0.0)])
        self.assertEqual(len(out), 1)


class BlackScreenTest(unittest.TestCase):
    def test_dark_in_gameplay(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        out = feed_all(det, [obs(t, dark=0.99) for t in range(1, 6)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['kind'], out[0]['severity']), ('black_screen', 'S3'))
        self.assertEqual((out[0]['t0_ns'], out[0]['t1_ns']), (1 * NS, 5 * NS))

    def test_not_in_gameplay(self):
        for cls in ('loading', 'cutscene', None):
            det = d.BlackScreenDetector()
            if cls:
                det.feed(belief(0, cls))
            out = feed_all(det, [obs(t, dark=0.99) for t in range(1, 10)])
            self.assertEqual(out, [], cls)

    def test_short_dark_or_not_dark_enough(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(feed_all(det, [obs(t, dark=0.99) for t in (1, 2, 3, 4)]), [])  # 3초 뒤까지만
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(feed_all(det, [obs(t, dark=0.97) for t in range(1, 10)]), [])

    def test_once_then_again_after_light_returns(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        out = feed_all(det, [obs(t, dark=0.99) for t in range(1, 10)])
        self.assertEqual(len(out), 1)
        det.feed(obs(10, dark=0.1))
        out = feed_all(det, [obs(t, dark=0.99) for t in range(11, 16)])
        self.assertEqual(len(out), 1)

    def test_leaving_gameplay_resets(self):
        det = d.BlackScreenDetector()
        feed_all(det, [belief(0, 'gameplay'), obs(1, dark=0.99), obs(3, dark=0.99), belief(3.5, 'loading'),
                       belief(4, 'gameplay')])
        self.assertEqual(feed_all(det, [obs(4.5, dark=0.99), obs(6, dark=0.99)]), [])


class SimpleDetectorsTest(unittest.TestCase):
    def test_crash_and_hang(self):
        det = d.CrashDetector()
        for reason in ('crash', 'hang'):
            out = det.feed(E(5, 'session_end', {'reason': reason}))
            self.assertEqual((out[0]['kind'], out[0]['severity']), ('crash', 'S1'))
            self.assertEqual(out[0]['detail']['reason'], reason)

    def test_normal_end_is_not_crash(self):
        det = d.CrashDetector()
        for reason in ('done', 'stopped', None):
            self.assertEqual(det.feed(E(5, 'session_end', {'reason': reason})), [])

    def test_forbidden_once_until_leaving(self):
        det = d.ForbiddenDetector()
        out = det.feed(belief(1, 'forbidden', to='online'))
        self.assertEqual((out[0]['kind'], out[0]['severity']), ('forbidden_state', 'S1'))
        self.assertEqual(out[0]['detail']['state'], 'online')
        self.assertEqual(det.feed(belief(2, 'forbidden', to='online_lobby')), [])
        self.assertEqual(det.feed(belief(3, 'gameplay')), [])
        self.assertEqual(len(det.feed(belief(4, 'forbidden', to='online'))), 1)

    def test_other_class_is_not_forbidden(self):
        self.assertEqual(d.ForbiddenDetector().feed(belief(1, 'menu')), [])

    def test_objective_blocked(self):
        det = d.ObjectiveBlockedDetector()
        out = det.feed(E(1, 'objective_blocked', {'id': 'o1', 'reason': 'x'}))
        self.assertEqual((out[0]['kind'], out[0]['severity']), ('objective_blocked', 'S3'))
        self.assertEqual(det.feed(E(2, 'objective_blocked', {'id': 'o1', 'reason': 'x'})), [])
        self.assertEqual(len(det.feed(E(3, 'objective_blocked', {'id': 'o2', 'reason': 'x'}))), 1)
        det.feed(E(4, 'objective_start', {'id': 'o1', 'type': 't', 'text': ''}))
        self.assertEqual(len(det.feed(E(5, 'objective_blocked', {'id': 'o1', 'reason': 'x'}))), 1)

    def test_ignores_unrelated_events(self):
        for det in d.default_detectors():
            self.assertEqual(det.feed(E(1, 'tick_stats', {'dt_ms': 1})), [])

    def test_default_detectors(self):
        names = {type(x).__name__ for x in d.default_detectors()}
        self.assertEqual(names, {'TerrainStuckDetector', 'SoftlockDetector', 'FreezeDetector',
                                 'BlackScreenDetector', 'CrashDetector', 'ForbiddenDetector',
                                 'ObjectiveBlockedDetector'})
        self.assertIsNot(d.default_detectors()[0], d.default_detectors()[0])


if __name__ == '__main__':
    unittest.main()
