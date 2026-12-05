"""incidents.detectors 시험. 합성 사건 목록으로 각 탐지기의 참·거짓과 "한 번만, 풀리면 다시"를 본다."""
import hashlib
import unittest
from pathlib import Path

from agent.incidents import detectors as d
from agent.world import gamecard

NS = 1_000_000_000


def E(t, kind, data=None):
    return {'t_ns': round(t * NS), 'src': 'test', 'kind': kind, 'session': 's', 'data': data or {}}


def belief(t, state_class, to='x'):
    return E(t, 'belief_change', {'from': 'y', 'to': to, 'state_class': state_class})


def obs(t, motion=None, dark=None, self_motion=None):
    sig = {}
    if motion is not None:
        sig['motion'] = motion
    if self_motion is not None:
        sig['self_motion'] = self_motion
    if dark is not None:
        sig['dark'] = dark
    return E(t, 'observation', {'frame_id': 1, 'state': 's', 'confidence': 1.0, 'signals': sig})


def key_down(t, key='w'):
    return E(t, 'input_sent', {'key': key, 'down': True, 'dx': 0, 'dy': 0, 'tag': ''})


def key_up(t, key='w'):
    return E(t, 'input_sent', {'key': key, 'down': False, 'dx': 0, 'dy': 0, 'tag': ''})


def look(t, dx=5, dy=0):
    return E(t, 'input_sent', {'key': None, 'down': None, 'dx': dx, 'dy': dy, 'tag': ''})


def released(t, keys=('w',)):
    return E(t, 'input_released', {'keys': keys if isinstance(keys, str) else list(keys), 'reason': 'release'})


def pframe(t, n=60, ft_max=20.0, window_s=1.0):
    """t초에 끝나는 perf_frame 창. t0_ns·t1_ns는 프레임 시계(여기서는 사건 시각과 같게 둔다)."""
    return E(t, 'perf_frame', {'n': n, 'ft_max': ft_max, 't0_ns': round((t - window_s) * NS), 't1_ns': round(t * NS)})


def pmissing(t, metric='frame_time'):
    return E(t, 'perf_missing', {'metric': metric, 'reason': 'no frames for 5016 ms'})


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
    """R3 규칙: gameplay일 때만, 입력 효과 없음(시점 입력 / 프레임 멎음 / 성능 수집 없음)이 확인될 때만 낸다."""

    def still_with_input(self, det, start=0.0, end=6.0):
        # 게임플레이 믿음을 먼저 준다(이전 규칙은 믿음이 없어도 셌지만 지금은 gameplay만 센다)
        out = det.feed(belief(start - 0.1, 'gameplay'))
        out += det.feed(obs(start, motion=0.0))
        out += det.feed(key_down(start + 0.5))
        t = start + 1
        while t <= end:
            out += det.feed(obs(t, motion=0.0))
            t += 1
        return out

    def wall_run(self, det, extra=(), end=8):
        """벽 앞: gameplay, 화면 정지, 키만 누르고 프레임은 정상."""
        evs = [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(0.5)]
        evs += list(extra)
        for t in range(1, end + 1):
            evs += [pframe(t), obs(t, motion=0.0)]
        return feed_all(det, evs)

    def test_still_with_input_is_freeze(self):
        det = d.FreezeDetector()
        out = self.still_with_input(det)
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['kind'], out[0]['severity']), ('freeze', 'S2'))
        self.assertEqual(out[0]['t0_ns'], 0)
        self.assertEqual(out[0]['t1_ns'], 6 * NS)

    def test_detail_keys(self):
        out = self.still_with_input(d.FreezeDetector())
        self.assertEqual(out[0]['detail'], {
            'motion': 0.0, 'signal': 'motion', 'still_s': 6.0, 'inputs': 1, 'keys': 1, 'looks': 0,
            'frames': 'unknown', 'evidence': 'keys_no_effect', 'state': 's'})

    def test_exactly_threshold_is_not_yet(self):
        self.assertEqual(self.still_with_input(d.FreezeDetector(), end=5.0), [])

    def test_still_without_input_is_not_freeze(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay')] + [obs(t, motion=0.0) for t in range(0, 20)])
        self.assertEqual(out, [])

    def test_key_up_alone_is_not_input(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_up(1)]
                       + [obs(t, motion=0.0) for t in range(3, 12)])
        self.assertEqual(out, [])

    # 이전 규칙은 마우스 이동을 입력으로 세지 않았다. 지금은 시점 입력이 화면에 효과가 없으면 freeze의 근거다.
    def test_mouse_move_is_look_evidence(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), look(2)]
                       + [obs(t, motion=0.0) for t in range(3, 12)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['detail']['evidence'], out[0]['detail']['looks'], out[0]['detail']['keys']),
                         ('look_no_effect', 1, 0))

    # 어두운 벽 앞: 움직임 값은 문턱 아래인데 시점 이동마다 미니맵 경로 방향이 바뀐다(13차 20261205-044402의 오탐).
    def test_route_bearing_change_counts_as_screen_motion(self):
        def robs(t, bearing, visible=True):
            e = obs(t, motion=0.0002)
            e['data']['signals'].update(route_visible=visible, route_bearing=bearing)
            return e
        evs = [belief(0, 'gameplay'), robs(0, -55), look(0.5, dx=1331)] + [robs(t, -136) for t in (1, 2, 3)]
        evs += [look(3.5, dx=1137)] + [robs(t, 47) for t in (4, 5, 6, 7)]
        self.assertEqual(feed_all(d.FreezeDetector(), evs), [])
        # 같은 판독이 이어지면(멈춘 게임은 같은 프레임) 그대로 정지로 낸다
        evs = [belief(0, 'gameplay'), robs(0, -55), look(0.5, dx=1331)] + [robs(t, -55.5) for t in range(1, 8)]
        self.assertEqual(len(feed_all(d.FreezeDetector(), evs)), 1)
        # 경로가 안 보이는 관측의 방향은 보지 않는다(경로 없음일 때 방향은 0.0)
        evs = [belief(0, 'gameplay'), robs(0, -55), look(0.5, dx=1331)] + [robs(t, 0.0, False) for t in range(1, 8)]
        self.assertEqual(len(feed_all(d.FreezeDetector(), evs)), 1)
        # 시점 입력 없이 혼자 튄 판독(갈래 모호성)은 움직임으로 보지 않는다: 첫 시점 입력 1초 뒤부터 튀어도 낸다
        evs = [belief(0, 'gameplay'), robs(0, -55), look(0.5, dx=1331)] + [robs(t, -55 if t % 2 else 120)
                                                                              for t in range(2, 9)]
        self.assertEqual(len(feed_all(d.FreezeDetector(), evs)), 1)
        # 시점 입력 직후라도 20도 미만의 변화는 움직임으로 보지 않는다
        evs = [belief(0, 'gameplay'), robs(0, -55)]
        for t in range(1, 8):
            evs += [look(t - 0.5, dx=5), robs(t, -55 + 10 * (t % 2))]
        self.assertEqual(len(feed_all(d.FreezeDetector(), evs)), 1)
        # 각도는 ±180도에서 이어진다: 179 → −179는 2도 바뀐 것이다
        evs = [belief(0, 'gameplay'), robs(0, 179), look(0.5, dx=5)] + [robs(t, -179 if t % 2 else 179) for t in range(1, 8)]
        self.assertEqual(len(feed_all(d.FreezeDetector(), evs)), 1)

    # 시점을 돌린 직후는 화면이 반응할 시간이 없다(exp009/s0의 오탐). 첫 시점 입력 뒤 look_settle_s가 지나야 센다.
    def test_look_is_not_counted_before_settle_time(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0)] + [obs(t, motion=0.0) for t in range(1, 17)]
                       + [look(16.5), look(16.7), obs(16.9, motion=0.0), obs(17.4, motion=0.5)])
        self.assertEqual(out, [])

    def test_look_counts_once_settle_time_has_passed(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0)] + [obs(t, motion=0.0) for t in range(1, 17)]
                       + [look(16.5), look(16.7), obs(16.9, motion=0.0)])
        self.assertEqual(out, [])
        out = det.feed(obs(17.5, motion=0.0))
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['detail']['evidence'], out[0]['detail']['look_wait_s'], out[0]['detail']['looks']),
                         ('look_no_effect', 1.0, 2))

    def test_look_settle_is_measured_from_the_first_look_of_the_period(self):
        det = d.FreezeDetector(look_settle_s=2.0)
        evs = [belief(0, 'gameplay'), obs(0, motion=0.0)] + [obs(t, motion=0.0) for t in range(1, 9)]
        self.assertEqual(feed_all(det, evs + [look(8.5), obs(9, motion=0.0), look(10), obs(10.4, motion=0.0)]), [])
        out = det.feed(obs(10.5, motion=0.0))   # 첫 시점 입력(8.5)에서 2초
        self.assertEqual((len(out), out[0]['detail']['look_wait_s']), (1, 2.0))

    def test_look_before_settle_still_uses_key_rules(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(0.5)]
                       + [obs(t, motion=0.0) for t in range(1, 6)] + [look(5.8), obs(6, motion=0.0)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['detail']['evidence'], 'look_wait_s' in out[0]['detail']), ('keys_no_effect', False))

    def test_zero_mouse_move_is_not_a_look(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), look(2, dx=0, dy=0)]
                       + [obs(t, motion=0.0) for t in range(3, 12)])
        self.assertEqual(out, [])

    # 이전 규칙은 loading·cutscene·menu만 뺐다. 지금은 gameplay가 아닌 모든 부류(와 믿음 없음)를 세지 않는다.
    def test_non_gameplay_classes_are_not_counted(self):
        for cls in ('loading', 'cutscene', 'menu', 'dialog', 'dead', 'unknown', 'forbidden', None):
            det = d.FreezeDetector()
            if cls:
                det.feed(belief(0, cls))
            out = feed_all(det, [obs(0.5, motion=0.0), key_down(1), look(1.5)]
                           + [obs(t, motion=0.0) for t in range(2, 20)])
            self.assertEqual(out, [], cls)

    def test_loading_in_the_middle_resets_the_run(self):
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(1), obs(4, motion=0.0)])
        det.feed(belief(4.5, 'loading'))
        det.feed(obs(5, motion=0.0))
        det.feed(belief(8, 'gameplay'))
        out = feed_all(det, [obs(8.5, motion=0.0), key_down(9), obs(12, motion=0.0)])
        self.assertEqual(out, [])  # 새로 센 구간은 3.5초

    def test_pause_menu_in_the_middle_resets_the_run(self):
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(1), obs(4, motion=0.0),
                       belief(4.5, 'menu'), belief(8, 'gameplay')])
        out = feed_all(det, [obs(8.5, motion=0.0), key_down(9), obs(12, motion=0.0)])
        self.assertEqual(out, [])

    def test_once_then_again_after_motion_returns(self):
        det = d.FreezeDetector()
        self.assertEqual(len(self.still_with_input(det, 0, 8)), 1)
        det.feed(obs(9, motion=0.5))
        out = self.still_with_input(det, 10, 17)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['t0_ns'], 10 * NS)

    def test_motion_threshold_boundary(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.001), key_down(0.5)]
                       + [obs(t, motion=0.001) for t in range(1, 10)])
        self.assertEqual(out, [])

    def test_observation_without_motion_is_ignored(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(0.5), obs(3), obs(7, motion=0.0)])
        self.assertEqual(len(out), 1)

    # ---- 벽 앞(R3의 핵심): 프레임이 정상이면 키만으로는 freeze가 아니다
    def test_wall_with_keys_and_normal_frames_is_not_freeze(self):
        self.assertEqual(self.wall_run(d.FreezeDetector()), [])

    def test_wall_then_look_without_effect_is_freeze(self):
        det = d.FreezeDetector()
        out = self.wall_run(det, extra=[look(2)])
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual(c['detail']['evidence'], 'look_no_effect')
        self.assertEqual(c['detail']['frames'], 'normal')
        self.assertEqual(c['t0_ns'], 0)

    def test_wall_keeps_watching_and_fires_on_later_look(self):
        det = d.FreezeDetector()
        self.assertEqual(self.wall_run(det, end=8), [])
        out = feed_all(det, [look(8.5), pframe(9.5), obs(9.5, motion=0.0)])   # 시점 입력 1초 뒤
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['t0_ns'], out[0]['t1_ns']), (0, round(9.5 * NS)))

    def test_wall_keeps_watching_and_fires_when_frames_stall_later(self):
        det = d.FreezeDetector()
        self.assertEqual(self.wall_run(det, end=8), [])
        out = feed_all(det, [pmissing(8.5), obs(9, motion=0.0)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['detail']['evidence'], out[0]['detail']['frames']), ('frames_stalled', 'stalled'))

    def test_no_perf_data_with_keys_is_freeze_like_before(self):
        out = self.still_with_input(d.FreezeDetector())
        self.assertEqual((len(out), out[0]['detail']['evidence'], out[0]['detail']['frames']),
                         (1, 'keys_no_effect', 'unknown'))

    def test_perf_missing_means_frames_stalled(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(0.5), pframe(2), pmissing(4)]
                       + [obs(t, motion=0.0) for t in range(1, 8)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['detail']['evidence'], out[0]['detail']['frames']), ('frames_stalled', 'stalled'))

    def test_perf_missing_of_other_metric_is_ignored(self):
        det = d.FreezeDetector()
        out = self.wall_run(det, extra=[pmissing(2, metric='cpu')])
        self.assertEqual(out, [])

    def test_long_frame_window_means_frames_stalled(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(0.5), pframe(3, ft_max=1500.0)]
                       + [obs(t, motion=0.0) for t in range(1, 8)])
        self.assertEqual((len(out), out[0]['detail']['frames']), (1, 'stalled'))

    def test_empty_frame_window_means_frames_stalled(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(0.5), pframe(3, n=0, ft_max=0.0)]
                       + [obs(t, motion=0.0) for t in range(1, 8)])
        self.assertEqual((len(out), out[0]['detail']['frames']), (1, 'stalled'))

    def test_stall_ms_parameter(self):
        evs = [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(0.5), pframe(3, ft_max=600.0)] + \
              [obs(t, motion=0.0) for t in range(1, 8)]
        self.assertEqual(feed_all(d.FreezeDetector(), evs), [])
        self.assertEqual(len(feed_all(d.FreezeDetector(stall_ms=500.0), evs)), 1)

    def test_stalled_window_before_still_start_is_not_counted(self):
        # 정지 시작(t=10) 전에 끝난 창(늦게 도착)은 이 구간의 것이 아니다. 시작 이후에 끝난 창은 센다.
        det = d.FreezeDetector()
        late = E(10.5, 'perf_frame', {'n': 5, 'ft_max': 3000.0, 't0_ns': 7 * NS, 't1_ns': 9 * NS})
        out = feed_all(det, [belief(0, 'gameplay'), obs(10, motion=0.0), key_down(10.5), late]
                       + [pframe(t) for t in range(11, 17)] + [obs(t, motion=0.0) for t in range(11, 17)])
        self.assertEqual(out, [])
        straddle = E(11.5, 'perf_frame', {'n': 5, 'ft_max': 3000.0, 't0_ns': 9 * NS, 't1_ns': 11 * NS})
        out = feed_all(det, [straddle, obs(17, motion=0.0)])
        self.assertEqual(len(out), 1)

    def test_perf_window_without_t1_uses_event_time(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0), key_down(0.5),
                             E(3, 'perf_frame', {'n': 0, 'ft_max': 0.0})] + [obs(t, motion=0.0) for t in range(1, 8)])
        self.assertEqual(len(out), 1)

    # ---- 움직임 신호
    def test_self_motion_zero_with_hud_motion_is_freeze(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.2, self_motion=0.0), key_down(0.5)]
                       + [obs(t, motion=0.2, self_motion=0.0) for t in range(1, 8)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['detail']['signal'], out[0]['detail']['motion']), ('self_motion', 0.0))

    def test_self_motion_moving_with_still_hud_is_not_freeze(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), obs(0, motion=0.0, self_motion=0.2), key_down(0.5)]
                       + [obs(t, motion=0.0, self_motion=0.2) for t in range(1, 10)])
        self.assertEqual(out, [])

    # ---- 눌러 둔 키
    def test_key_held_from_before_still_counts(self):
        det = d.FreezeDetector()
        out = feed_all(det, [belief(0, 'gameplay'), key_down(1), obs(2, motion=0.0)]
                       + [obs(t, motion=0.0) for t in range(3, 10)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['detail']['keys'], out[0]['detail']['evidence']), (1, 'keys_no_effect'))

    def test_key_released_before_still_does_not_count(self):
        for rel in (key_up(1.5), released(1.5)):
            det = d.FreezeDetector()
            out = feed_all(det, [belief(0, 'gameplay'), key_down(1), rel, obs(2, motion=0.0)]
                           + [obs(t, motion=0.0) for t in range(3, 10)])
            self.assertEqual(out, [])

    def test_held_key_survives_still_period_reset(self):
        # 키 누름은 물리 상태라 정지 구간이 초기화돼도 이어진다
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), key_down(0.5), obs(1, motion=0.5), obs(2, motion=0.0)])
        out = feed_all(det, [obs(t, motion=0.0) for t in range(3, 9)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['detail']['keys'], 1)

    def test_repeated_down_of_a_held_key_is_not_a_new_press(self):
        # 이미 눌려 있는 키의 down(키 반복)은 새 누름이 아니다. 새 키만 +1
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), key_down(0.5, 'w'), obs(1, motion=0.0),
                       key_down(1.2, 'w'), key_down(1.4, 'w'), key_down(1.6, 'a')])
        out = feed_all(det, [obs(t, motion=0.0) for t in range(2, 8)])
        self.assertEqual(len(out), 1)
        self.assertEqual((out[0]['detail']['keys'], out[0]['detail']['inputs']), (2, 2))

    def test_released_keys_as_string_is_one_key(self):
        # input_released의 keys가 문자열이면 글자별이 아니라 키 하나로 본다
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), key_down(0.5, 'w'), key_down(0.6, 'a'), released(0.7, 'w'),
                       obs(1, motion=0.0)])
        out = feed_all(det, [obs(t, motion=0.0) for t in range(2, 8)])
        self.assertEqual((len(out), out[0]['detail']['keys']), (1, 1))   # a만 남는다
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), key_down(0.5, 'w'), released(0.7, 'wa'), obs(1, motion=0.0)])
        out = feed_all(det, [obs(t, motion=0.0) for t in range(2, 8)])
        self.assertEqual(len(out), 1)   # 'wa'라는 키 하나를 뗀 것이므로 w는 그대로 눌려 있다
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), key_down(0.5, 'w'), released(0.7, 'w'), obs(1, motion=0.0)])
        self.assertEqual(feed_all(det, [obs(t, motion=0.0) for t in range(2, 8)]), [])

    def test_released_keys_event_removes_held(self):
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), key_down(0.5, 'w'), key_down(0.6, 'a'), released(0.7, ['w', 'a']),
                       obs(1, motion=0.0)])
        self.assertEqual(feed_all(det, [obs(t, motion=0.0) for t in range(2, 10)]), [])


def dark_obs(t, dark, route_visible=None, route_arrow=None):
    e = obs(t, dark=dark)
    if route_visible is not None:
        e['data']['signals']['route_visible'] = route_visible
    if route_arrow is not None:
        e['data']['signals']['route_arrow'] = route_arrow
    return e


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


    def test_dark_with_route_visible_is_not_black_screen(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(feed_all(det, [dark_obs(t, 0.975, True) for t in range(1, 6)]), [])
        self.assertEqual(det.judged, 5)                                     # 평가는 센다

    def test_dark_with_route_not_visible_is_black_screen(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(len(feed_all(det, [dark_obs(t, 0.975, False) for t in range(1, 6)])), 1)

    def test_route_visible_in_the_middle_resets_the_dark_run(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        evs = [dark_obs(1, 0.99), dark_obs(2, 0.99), dark_obs(3, 0.99), dark_obs(4, 0.99, True),
               dark_obs(5, 0.99), dark_obs(6, 0.99), dark_obs(7, 0.99)]
        self.assertEqual(feed_all(det, evs), [])                            # 5초부터 다시 세어 7초에는 2초뿐
        self.assertEqual(len(feed_all(det, [dark_obs(8.5, 0.99)])), 1)       # 5초에서 3.5초 지나 낸다

    def test_route_visible_filtered_run_is_counted_as_suppressed(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(feed_all(det, [dark_obs(t, 0.975, True) for t in range(1, 11)]), [])
        self.assertEqual(det.suppressed, 1)                                 # 한 어두움 구간은 한 번만 센다
        feed_all(det, [dark_obs(11, 0.5), dark_obs(12, 0.5)])               # 밝아지면 구간이 끝난다
        feed_all(det, [dark_obs(t, 0.975, True) for t in range(13, 18)])
        self.assertEqual(det.suppressed, 2)
        feed_all(det, [dark_obs(t, 0.975, True) for t in range(18, 20)])
        feed_all(det, [belief(20, 'menu'), belief(21, 'gameplay')])
        feed_all(det, [dark_obs(t, 0.975, True) for t in range(22, 25)])    # 3초가 안 되면 세지 않는다
        self.assertEqual(det.suppressed, 2)

    def test_emitted_or_short_runs_are_not_suppressed(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(len(feed_all(det, [dark_obs(t, 0.975, False) for t in range(1, 6)])), 1)
        self.assertEqual(det.suppressed, 0)                                 # 후보로 나간 구간은 억제가 아니다
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        feed_all(det, [obs(t, dark=0.99) for t in range(1, 6)])
        self.assertEqual(det.suppressed, 0)                                 # route_visible이 없는 게임

    def test_dark_with_minimap_arrow_but_no_route_is_not_black_screen(self):
        # 24차 20261205-080558 518초: 밤거리 어두운 구석, 미니맵에 경로 선은 없고(route_visible False) 화살표는 보였다
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(feed_all(det, [dark_obs(t, 0.98, False, True) for t in range(1, 11)]), [])
        self.assertEqual(det.suppressed, 1)                                 # 거른 구간은 억제로 센다
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(len(feed_all(det, [dark_obs(t, 0.98, False, False) for t in range(1, 6)])), 1)

    def test_minimap_arrow_in_the_middle_resets_the_dark_run(self):
        det = d.BlackScreenDetector()
        det.feed(belief(0, 'gameplay'))
        evs = [dark_obs(1, 0.99, False, False), dark_obs(2, 0.99, False, False), dark_obs(3, 0.99, False, False),
               dark_obs(4, 0.99, False, True), dark_obs(5, 0.99, False, False), dark_obs(6, 0.99, False, False),
               dark_obs(7, 0.99, False, False)]
        self.assertEqual(feed_all(det, evs), [])                            # 5초부터 다시 세어 7초에는 2초뿐
        self.assertEqual(len(feed_all(det, [dark_obs(8.5, 0.99, False, False)])), 1)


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


def objective(t, oid='quest:1', text='Enter the mall.'):
    return E(t, 'objective_start', {'id': oid, 'type': 'quest', 'text': text})


def seen(t, state='gameplay', confidence=0.9):
    return E(t, 'observation', {'frame_id': 1, 'state': state, 'confidence': confidence, 'signals': {}})


def life(t_play, t_dead):
    """t_play에 gameplay로 돌아와 t_dead - 3초에 확신 있는 게임 화면, 사망 화면이 떠오르는 동안은 기본 규칙
    gameplay 0.5(32~35차 모양), t_dead에 믿음이 dead가 된다."""
    return [belief(t_play, 'gameplay'), seen(t_dead - 3), seen(t_dead - 1, confidence=0.5),
            belief(t_dead, 'dead', to='death')]


class DeathLoopTest(unittest.TestCase):
    def test_three_deaths_on_one_objective_within_window(self):
        # 32차 모양: 목표 하나에서 약 60초마다 죽는다
        det = d.DeathLoopDetector()
        ev = [belief(0, 'gameplay'), objective(10)]
        for k in range(3):
            ev += life(2 + 60 * k, 60 + 60 * k)
        out = feed_all(det, ev)
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual((c['kind'], c['severity']), ('death_loop', 'S3'))
        self.assertEqual((c['t0_ns'], c['t1_ns']), (177 * NS, 180 * NS))   # 직전 게임 화면 → 사망
        dt = c['detail']
        self.assertEqual((dt['objective'], dt['objective_text']), ('quest:1', 'Enter the mall.'))
        self.assertEqual((dt['deaths'], dt['loop_deaths'], dt['span_s'], dt['window_s']), (3, 3, 120.0, 300.0))
        self.assertEqual(dt['death_t_ns'], [60 * NS, 120 * NS, 180 * NS])
        self.assertEqual(dt['alive_s'], [50.0, 58.0, 58.0])        # 첫 사망은 목표 시작(10초)부터
        self.assertEqual(dt['pre_t_ns'], [57 * NS, 117 * NS, 177 * NS])   # 0.5짜리 사망 화면 관측은 아니다
        self.assertEqual(dt['frame_marks_ns'], dt['pre_t_ns'])

    def test_once_per_loop_and_again_after_quiet_window(self):
        det = d.DeathLoopDetector()
        ev = [objective(0)]
        for k in range(6):
            ev += life(1 + 60 * k, 60 + 60 * k)                     # 60..360초, 3번째(180초)에 낸다
        self.assertEqual([c['t1_ns'] for c in feed_all(det, ev)], [180 * NS])
        ev = []
        for k in range(3):
            ev += life(361 + 400 + 60 * k, 360 + 400 + 60 * (k + 1))   # 300초 넘게 안 죽은 뒤 다시 3번
        out = feed_all(det, ev)
        self.assertEqual([c['t1_ns'] for c in out], [940 * NS])
        self.assertEqual(out[0]['detail']['loop_deaths'], 3)

    def test_deaths_spread_wider_than_window_do_not_fire(self):
        det = d.DeathLoopDetector()
        ev = [objective(0)]
        for k in range(6):
            ev += life(1 + 160 * k, 160 + 160 * k)                  # 3번이 320초에 걸친다
        self.assertEqual(feed_all(det, ev), [])
        self.assertEqual(det.judged, 6)

    def test_new_objective_starts_over(self):
        det = d.DeathLoopDetector()
        ev = [objective(0)] + life(1, 60) + life(61, 120) + [objective(130, 'quest:2', 'Talk.')] + life(131, 180)
        self.assertEqual(feed_all(det, ev), [])
        out = feed_all(det, life(181, 240) + life(241, 300))
        self.assertEqual([c['detail']['objective'] for c in out], ['quest:2'])
        self.assertEqual(out[0]['detail']['death_t_ns'], [180 * NS, 240 * NS, 300 * NS])

    def test_same_objective_restarted_keeps_counting(self):
        det = d.DeathLoopDetector()
        ev = [objective(0)] + life(1, 60) + life(61, 120) + [objective(125)] + life(126, 180)
        self.assertEqual(len(feed_all(det, ev)), 1)

    def test_dead_again_before_gameplay_counts_once(self):
        det = d.DeathLoopDetector()
        ev = [objective(0)] + life(1, 60) + [belief(61, 'loading'), belief(62, 'dead')] + life(70, 120)
        self.assertEqual(feed_all(det, ev), [])
        self.assertEqual(det.judged, 2)
        self.assertEqual(len(feed_all(det, life(121, 180))), 1)

    def test_deaths_without_objective_are_not_counted(self):
        det = d.DeathLoopDetector()
        ev = [belief(0, 'dead')]                                    # 세션이 사망 화면에서 시작
        for k in range(3):
            ev += life(1 + 60 * k, 60 + 60 * k)
        self.assertEqual(feed_all(det, ev), [])
        self.assertEqual(det.judged, 0)

    def test_missing_pre_death_observation(self):
        det = d.DeathLoopDetector()
        ev = [objective(0)]
        for k in range(3):
            ev += [belief(1 + 60 * k, 'gameplay'), belief(60 + 60 * k, 'dead')]   # 관측 없음
        c = feed_all(det, ev)[0]
        self.assertEqual((c['t0_ns'], c['t1_ns']), (180 * NS, 180 * NS))
        self.assertEqual(c['detail']['pre_t_ns'], [None, None, None])
        self.assertEqual(c['detail']['frame_marks_ns'], [])

    def test_stale_observation_before_respawn_is_not_pre_death(self):
        det = d.DeathLoopDetector()
        ev = [objective(0)] + life(1, 60) + life(61, 120) + [belief(121, 'gameplay'), belief(180, 'dead')]
        c = feed_all(det, ev)[0]
        self.assertEqual(c['detail']['pre_t_ns'][-1], None)         # 117초 관측은 앞 삶의 것이다

    def test_pre_death_needs_confident_gameplay_observation(self):
        det = d.DeathLoopDetector()
        ev = [objective(0)] + life(1, 60) + life(61, 120)
        ev += [belief(121, 'gameplay'), seen(150, 'menu'), seen(170, confidence='0.9'), seen(175, confidence=0.59),
               seen(176, confidence=True), belief(180, 'dead')]
        c = feed_all(det, ev)[0]
        self.assertEqual(c['detail']['pre_t_ns'][-1], None)
        self.assertEqual(c['t0_ns'], 180 * NS)

    def test_pre_death_older_than_ten_seconds_is_dropped(self):
        # 확신 있는 관측 뒤 0.6 아래 관측만 오래 이어지면 t0이 사망 앞 몇 분으로 늘지 않는다(12-05 reviewer)
        det = d.DeathLoopDetector()
        ev = [objective(0)] + life(1, 60) + life(61, 120)
        ev += [belief(121, 'gameplay'), seen(169.9), seen(175, confidence=0.5), belief(180, 'dead')]
        c = feed_all(det, ev)[0]
        self.assertEqual(c['detail']['pre_t_ns'], [57 * NS, 117 * NS, None])
        self.assertEqual((c['t0_ns'], c['t1_ns']), (180 * NS, 180 * NS))
        self.assertEqual(c['detail']['frame_marks_ns'], [57 * NS, 117 * NS])

    def test_objective_done_stops_counting_on_that_objective(self):
        det = d.DeathLoopDetector()
        done = E(125, 'objective_done', {'id': 'quest:1', 'ok': True, 'ms': 1})
        ev = [objective(0)] + life(1, 60) + life(61, 120) + [done] + life(126, 180)
        self.assertEqual(feed_all(det, ev), [])
        self.assertEqual(det.judged, 2)                              # 목표를 모르는 사망은 세지 않는다
        other = E(185, 'objective_done', {'id': 'quest:9', 'ok': True, 'ms': 1})
        ev = [objective(181, 'quest:2', 'Talk.'), other] + life(186, 240) + life(241, 300) + life(301, 360)
        self.assertEqual([c['detail']['objective'] for c in feed_all(det, ev)], ['quest:2'])   # 다른 id의 done은 무시


class JudgedTest(unittest.TestCase):
    """judged: 사건으로 규칙을 실제로 평가한 횟수. 게이트에서 건너뛴 것은 세지 않고, 후보 유무와 상관없다."""

    def test_starts_at_zero(self):
        for det in d.default_detectors():
            self.assertEqual(det.judged, 0, type(det).__name__)

    def test_freeze_counts_only_in_gameplay(self):
        for cls in ('loading', 'menu', None):
            det = d.FreezeDetector()
            if cls:
                det.feed(belief(0, cls))
            feed_all(det, [obs(t, motion=0.0) for t in range(1, 10)])
            self.assertEqual(det.judged, 0, cls)
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay')] + [obs(t, motion=0.0) for t in range(1, 4)])
        self.assertEqual(det.judged, 3)                                   # 후보는 없어도 평가했다
        det.feed(obs(4))                                                  # motion 값이 없는 관측은 평가하지 못한다
        self.assertEqual(det.judged, 3)

    def test_freeze_input_events_are_not_judged(self):
        det = d.FreezeDetector()
        feed_all(det, [belief(0, 'gameplay'), key_down(1), look(2), pframe(3)])
        self.assertEqual(det.judged, 0)

    def test_black_screen_counts_only_in_gameplay(self):
        det = d.BlackScreenDetector()
        feed_all(det, [belief(0, 'loading')] + [obs(t, dark=0.99) for t in range(1, 5)])
        self.assertEqual(det.judged, 0)
        feed_all(det, [belief(5, 'gameplay')] + [obs(t, dark=0.1) for t in range(6, 9)])
        self.assertEqual(det.judged, 3)

    def test_softlock_counts_violations_not_transitions(self):
        det = d.SoftlockDetector()
        det.feed(E(1, 'transition', {'from': 's', 'action': 'a', 'expected': True}))
        self.assertEqual(det.judged, 0)
        feed_all(det, [violation(2), violation(3)])
        self.assertEqual(det.judged, 2)

    def test_terrain_stuck_counts_recovery_end_of_stuck_class(self):
        det = d.TerrainStuckDetector()
        feed_all(det, [E(1, 'recovery_start', {'class': 'stuck'}), E(2, 'recovery_end', {'class': 'other', 'ok': False})])
        self.assertEqual(det.judged, 0)
        det.feed(E(3, 'recovery_end', {'class': 'stuck', 'ok': True}))
        self.assertEqual(det.judged, 1)

    def test_simple_detectors_count_their_trigger_event(self):
        crash = d.CrashDetector()
        crash.feed(E(1, 'session_end', {'reason': 'done'}))
        self.assertEqual(crash.judged, 1)
        forbidden = d.ForbiddenDetector()
        feed_all(forbidden, [belief(1, 'menu'), belief(2, 'forbidden')])
        self.assertEqual(forbidden.judged, 2)
        blocked = d.ObjectiveBlockedDetector()
        feed_all(blocked, [E(1, 'objective_start', {'id': 'o1'}), E(2, 'objective_blocked', {'id': 'o1'})])
        self.assertEqual(blocked.judged, 1)

    def test_ignores_unrelated_events(self):
        for det in d.default_detectors():
            self.assertEqual(det.feed(E(1, 'tick_stats', {'dt_ms': 1})), [])

    def test_default_detectors(self):
        names = {type(x).__name__ for x in d.default_detectors()}
        self.assertEqual(names, {'TerrainStuckDetector', 'SoftlockDetector', 'FreezeDetector',
                                 'BlackScreenDetector', 'CrashDetector', 'ForbiddenDetector',
                                 'ObjectiveBlockedDetector', 'DeathLoopDetector', 'PositionStuckDetector'})
        self.assertIsNot(d.default_detectors()[0], d.default_detectors()[0])


def scene(i):
    """서로 10비트보다 많이 다른 장면 해시(색인마다 다른 SHA 앞 16자)."""
    return hashlib.sha256(str(i).encode()).hexdigest()[:16]


def walk(t0, t1, hashes, hz=2):
    """t0..t1초에 hz로 관측. hashes(k)가 k번째 관측의 장면 번호."""
    return [E(t0 + k / hz, 'observation', {'state': 'gameplay', 'signals': {'place': scene(hashes(k))}})
            for k in range(int((t1 - t0) * hz))]


def w_down(t, key='w', down=True):
    return E(t, 'input_sent', {'key': key, 'down': down, 'dx': 0, 'dy': 0})


class PositionStuckTest(unittest.TestCase):
    def det(self):
        return d.PositionStuckDetector(window_s=60.0)

    def start(self):
        return [belief(0, 'gameplay'), E(0, 'objective_start', {'id': 'q1', 'text': 'Find the van.'}), w_down(0)]

    def test_same_scenes_while_moving_fires_once(self):
        det = self.det()
        ev = self.start() + [E(30, 'recovery_start', {'class': 'stuck'}),
                             E(31, 'input_sent', {'key': None, 'dx': -500, 'dy': 0})]
        ev += walk(1, 200, lambda k: k % 3)
        ev.sort(key=lambda e: e['t_ns'])
        out = feed_all(det, ev)
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual((c['kind'], c['severity']), ('position_stuck', 'S2'))
        dt = c['detail']
        self.assertEqual(c['t0_ns'], c['t1_ns'] - 30 * NS)
        self.assertLessEqual(dt['since_ns'], c['t1_ns'] - 58 * NS)
        self.assertEqual((dt['objective'], dt['stuck_recoveries'], dt['look_dx_abs']), ('q1', 1, 500))
        self.assertEqual((dt['move_frac'], len(dt['frame_marks_ns'])), (1.0, 6))
        self.assertEqual((dt['frame_marks_ns'][0], dt['frame_marks_ns'][-1]), (dt['since_ns'], c['t1_ns']))
        self.assertGreater(det.judged, 0)

    def test_new_scenes_or_no_movement_do_not_fire(self):
        det = self.det()
        self.assertEqual(feed_all(det, self.start() + walk(1, 200, lambda k: k // 4)), [])   # 2초마다 새 장면
        self.assertGreater(det.judged, 0)
        self.assertEqual(feed_all(self.det(), [belief(0, 'gameplay')] + walk(1, 200, lambda k: 0)), [])
        self.assertEqual(feed_all(self.det(), [belief(0, 'gameplay'), w_down(0), w_down(0.5, down=False)]
                                  + walk(1, 200, lambda k: 0)), [])

    def test_window_restarts_on_death_and_gap(self):
        for cut, t0 in (([belief(50, 'dead'), belief(51, 'gameplay')], 51), ([], 75)):
            ev = self.start() + walk(1, 50, lambda k: 0) + cut + walk(t0, t0 + 54, lambda k: 0)
            self.assertEqual(feed_all(self.det(), ev), [], cut)
        ev = self.start() + walk(1, 50, lambda k: 0) + walk(50, 104, lambda k: 0)   # 끊지 않은 대조군
        self.assertEqual(len(feed_all(self.det(), ev)), 1)

    def test_input_released_stops_movement(self):
        for keys in (['w'], 'w'):
            ev = self.start() + [E(0.5, 'input_released', {'keys': keys, 'reason': 'release'})]
            self.assertEqual(feed_all(self.det(), ev + walk(1, 200, lambda k: 0)), [], keys)

    def test_objective_reread_keeps_window(self):
        # 목표 글 OCR이 흔들려 같은 목표가 새 id로 바뀌어도 창은 이어지고, 후보는 마지막 목표를 적는다
        ev = self.start() + walk(1, 40, lambda k: 0)
        ev += [E(40, 'objective_done', {'id': 'q1'}), E(40, 'objective_start', {'id': 'q2', 'text': 'Fnd the van.'})]
        out = feed_all(self.det(), ev + walk(40, 80, lambda k: 0))
        self.assertEqual([c['detail']['objective'] for c in out], ['q2'])

    def test_fires_again_only_after_leaving(self):
        det = self.det()
        out = feed_all(det, self.start() + walk(1, 100, lambda k: 0))
        out += feed_all(det, walk(100, 200, lambda k: 100 + k // 2))    # 벗어남: 새 장면이 이어진다
        out += feed_all(det, walk(200, 330, lambda k: 0))                # 아는 자리로 돌아와 다시 맴돈다
        self.assertEqual(len(out), 2)

    def test_default_detectors_take_card_thresholds(self):
        self.assertNotIn(d.PositionStuckDetector, [type(x) for x in d.default_detectors(False)])
        det = d.default_detectors({'window_s': 60, 'new_scene_frac': 0.1})[-1]
        self.assertEqual((det._window_s, det._new_frac), (60, 0.1))

    def test_card_check(self):
        def errors(spec):
            out = []
            gamecard._check_position_stuck(spec, out)
            return out
        for ok in (None, False, {}, {'window_s': 300, 'new_scene_frac': 0.04, 'scene_bits': 10, 'move_frac': 0.2}):
            self.assertEqual(errors(ok), [], ok)
        for bad in (True, [], {'window': 1}, {'window_s': 0}, {'scene_bits': 1.5}, {'move_frac': 2},
                    {'rearm_frac': 0.02}, {'new_scene_frac': 0.2}):
            self.assertEqual(len(errors(bad)), 1, bad)
        card = gamecard.GameCard.load(Path(__file__).resolve().parents[2] / 'games' / 'cyberpunk2077' / 'gamecard.json')
        self.assertEqual(card.position_stuck()['window_s'], 300)


if __name__ == '__main__':
    unittest.main()
