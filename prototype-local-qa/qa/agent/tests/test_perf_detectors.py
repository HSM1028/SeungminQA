"""incidents.perf_detectors 시험. 합성 사건 목록으로 각 탐지기의 참·거짓과 "한 번만, 풀리면 다시"를 본다."""
import json
import unittest

from agent.incidents import perf_detectors as pd

NS = 1_000_000_000


def E(t, kind, data=None):
    return {'t_ns': round(t * NS), 'src': 'test', 'kind': kind, 'session': 's', 'data': data or {}}


def belief(t, state_class, to='x'):
    return E(t, 'belief_change', {'from': 'y', 'to': to, 'state_class': state_class})


def pf(t, p50=16.0, mx=20.0, p99=None, p95=None, n=30):
    return E(t, 'perf_frame', {'n': n, 'ft_p50': p50, 'ft_p95': p95 if p95 is not None else p50 + 2,
                               'ft_p99': p99 if p99 is not None else mx, 'ft_max': mx,
                               'cpu_busy_ms': None, 'gpu_busy_ms': None, 'window_ms': 500})


def ps(t, private=None, rss=None):
    return E(t, 'perf_sys', {'cpu_percent': 10.0, 'rss_mb': rss, 'private_mb': private, 'handles': 100,
                             'gpu_percent': None, 'vram_mb': None})


def pf_at(event_t, t0, t1, mx=20.0, p50=16.0, p99=None):
    """프레임 시계의 창 [t0, t1]을 가진 perf_frame. 사건은 event_t(도착 시각)에 도착한다."""
    e = pf(event_t, p50=p50, mx=mx, p99=p99)
    e['data'].update({'t0_ns': round(t0 * NS), 't1_ns': round(t1 * NS)})
    return e


def session_start(t):
    return E(t, 'session_start', {'game': 'g', 'input': 'os', 'started_utc': 'x'})


def feed_all(det, events):
    out = []
    for e in events:
        out += det.feed(e)
    return out


class FrameHitchTest(unittest.TestCase):
    def test_hitch_without_baseline_uses_min_ms(self):
        out = feed_all(pd.FrameHitchDetector(warmup_ms=0), [belief(0, 'gameplay'), pf(1, mx=90), pf(2, mx=120)])
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual((c['kind'], c['severity']), ('frame_hitch', 'S3'))
        self.assertEqual(c['detail']['ft_max'], 120)
        self.assertIsNone(c['detail']['baseline_p50'])
        self.assertEqual((c['t0_ns'], c['t1_ns']), (round(1.5 * NS), 2 * NS))

    def test_s2_at_250(self):
        out = feed_all(pd.FrameHitchDetector(warmup_ms=0), [belief(0, 'gameplay'), pf(1, mx=250)])
        self.assertEqual(out[0]['severity'], 'S2')
        out = feed_all(pd.FrameHitchDetector(warmup_ms=0), [belief(0, 'gameplay'), pf(1, mx=249)])
        self.assertEqual(out[0]['severity'], 'S3')

    def test_threshold_follows_recent_median(self):
        warm = [pf(i, p50=40.0, mx=45.0) for i in range(1, 13)]
        det = pd.FrameHitchDetector(warmup_ms=0)
        self.assertEqual(feed_all(det, [belief(0, 'gameplay')] + warm + [pf(13, p50=40.0, mx=150.0)]), [])
        out = det.feed(pf(14, p50=40.0, mx=170.0))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['detail']['baseline_p50'], 40.0)

    def test_fewer_than_10_samples_ignores_ratio(self):
        warm = [pf(i, p50=40.0, mx=45.0) for i in range(1, 10)]    # 9개
        out = feed_all(pd.FrameHitchDetector(warmup_ms=0), [belief(0, 'gameplay')] + warm + [pf(10, mx=101)])
        self.assertEqual(len(out), 1)

    def test_consecutive_windows_merge_and_fire_again_after_release(self):
        det = pd.FrameHitchDetector(warmup_ms=0)
        out = feed_all(det, [belief(0, 'gameplay'), pf(1, mx=300), pf(2, mx=280), pf(3, mx=260)])
        self.assertEqual(len(out), 1)
        out = feed_all(det, [pf(4, mx=20), pf(5, mx=300)])
        self.assertEqual(len(out), 1)

    def test_not_judged_classes_and_unknown(self):
        det = pd.FrameHitchDetector(warmup_ms=0)
        self.assertEqual(det.feed(pf(1, mx=900)), [])                   # 부류를 아직 모른다
        for cls in ('loading', 'menu', 'cutscene', 'unknown'):
            self.assertEqual(feed_all(det, [belief(2, cls), pf(3, mx=900)]), [], cls)
        self.assertEqual(len(feed_all(det, [belief(4, 'gameplay'), pf(5, mx=900)])), 1)

    def test_leaving_excluded_class_resets_merge(self):
        det = pd.FrameHitchDetector(warmup_ms=0)
        feed_all(det, [belief(0, 'gameplay'), pf(1, mx=300)])
        feed_all(det, [belief(2, 'loading'), pf(3, mx=300), belief(4, 'gameplay')])
        self.assertEqual(len(det.feed(pf(5, mx=300))), 1)

    def test_window_starting_before_the_return_to_gameplay_is_not_judged(self):
        # 32차(20261205-103036): 리스폰 로딩 끝 창(로딩 -> gameplay 0.48초 앞에서 시작, ft_max 125)이 1.6초 늦게 도착해
        # 믿음이 이미 gameplay일 때 판정됐다. 32~37차 frame_hitch 48건이 모두 이 꼴이었다
        det = pd.FrameHitchDetector(warmup_ms=0)
        feed_all(det, [belief(0, 'gameplay'), pf(1), belief(2, 'loading'), pf(3, mx=20), belief(10, 'gameplay')])
        self.assertEqual(det.feed(pf_at(11.6, 9.52, 10.02, mx=125)), [])
        self.assertEqual(det.feed(pf_at(12.1, 10.02, 10.52, mx=25)), [])
        out = det.feed(pf_at(13.0, 12.0, 12.5, mx=125))          # 바뀜 뒤에 시작한 창은 그대로 판정한다
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['t0_ns'], 12 * NS)

    def test_judged_to_judged_change_keeps_the_entry_time(self):
        det = pd.FrameHitchDetector(warmup_ms=0)
        feed_all(det, [belief(0, 'gameplay'), belief(5, 'dead', to='death')])   # 판정 부류 사이 바뀜은 들어온 시각을 다시 잡지 않는다
        self.assertEqual(len(det.feed(pf_at(5.2, 4.7, 5.2, mx=150))), 1)

    def test_ignores_other_events_and_missing_values(self):
        det = pd.FrameHitchDetector(warmup_ms=0)
        det.feed(belief(0, 'gameplay'))
        self.assertEqual(det.feed(E(1, 'perf_sys', {'private_mb': 1})), [])
        self.assertEqual(det.feed(E(2, 'perf_frame', {'n': 0, 'ft_max': None})), [])


def stutter_windows(start, count, spiky_idx=()):
    """0.5초 간격 창. spiky_idx의 창은 p99가 중앙값의 3배다."""
    out = []
    for i in range(count):
        spiky = i in spiky_idx
        out.append(pf(start + i * 0.5, p50=16.0, p99=48.0 if spiky else 20.0, mx=60.0 if spiky else 22.0))
    return out


class StutterTest(unittest.TestCase):
    def test_spiky_share_fires(self):
        out = feed_all(pd.StutterDetector(warmup_ms=0), [belief(-0.5, 'gameplay')] + stutter_windows(0, 61, spiky_idx={5, 40}))
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual((c['kind'], c['severity']), ('stutter', 'S3'))
        self.assertEqual(c['detail']['spiky_windows'], 2)
        self.assertEqual((c['t0_ns'], c['t1_ns']), (0, 30 * NS))

    def test_below_share_does_not_fire(self):
        self.assertEqual(feed_all(pd.StutterDetector(warmup_ms=0), [belief(-0.5, 'gameplay')] + stutter_windows(0, 61)), [])
        out = feed_all(pd.StutterDetector(warmup_ms=0), [belief(-0.5, 'gameplay')] + stutter_windows(0, 61, spiky_idx={7}))
        self.assertEqual(out, [])                                       # 1/61 < 2 %

    def test_once_then_again_after_clean_interval(self):
        det = pd.StutterDetector(warmup_ms=0)
        evs = [belief(-0.5, 'gameplay')]
        evs += stutter_windows(0, 61, spiky_idx={1, 2, 3})
        evs += stutter_windows(30.5, 61, spiky_idx={1, 2, 3})           # 계속 걸림: 다시 내지 않는다
        self.assertEqual(len(feed_all(det, evs)), 1)
        evs2 = stutter_windows(61, 61) + stutter_windows(91.5, 61, spiky_idx={1, 2, 3})
        self.assertEqual(len(feed_all(det, evs2)), 1)

    def test_frame_share_is_used_when_windows_carry_spike_counts(self):
        def win(i, spikes):
            e = pf(i * 0.5, mx=48.0 if spikes else 18.0, p99=42.0 if spikes else 18.0)
            e['data']['spikes'] = spikes
            return e
        # 실측(아레나 B04 재실행): 30초 1800프레임에 45 ms 프레임 두 장. 0.1 %라 끊김이 아니다
        evs = [belief(-0.5, 'gameplay')] + [win(i, 1 if i in (5, 40) else 0) for i in range(61)]
        self.assertEqual(feed_all(pd.StutterDetector(warmup_ms=0), evs), [])
        # 창마다 30장 중 1장이 튄다: 3.3 %
        out = feed_all(pd.StutterDetector(warmup_ms=0), [belief(-0.5, 'gameplay')] + [win(i, 1) for i in range(61)])
        self.assertEqual(len(out), 1)
        d = out[0]['detail']
        self.assertEqual((d['spiky_frames'], d['frames']), (61, 61 * 30))
        self.assertAlmostEqual(d['share'], 1 / 30, places=3)

    def test_a_window_that_is_slow_throughout_counts_all_its_frames(self):
        # 60 ms 프레임이 창의 절반을 넘으면 그 창의 중앙값이 60이 되어 창 기준 spikes는 0이다.
        # 30초 기준으로는 모두 튄 프레임이므로, 그런 창은 프레임 전부를 센다
        def win(i):
            slow = 10 <= i < 20
            e = pf(i * 0.5, p50=60.0 if slow else 16.0, mx=65.0 if slow else 18.0, n=8 if slow else 30)
            e['data']['spikes'] = 0
            return e
        out = feed_all(pd.StutterDetector(warmup_ms=0), [belief(-0.5, 'gameplay')] + [win(i) for i in range(61)])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['detail']['spiky_frames'], 80)        # 10창 x 8장, 전체 1610장의 5 %

    def test_long_freeze_windows_are_not_stutter(self):
        # 800 ms 정지 두 번(실측: 아레나 B04)은 frame_hitch 두 건이지 끊김이 아니다
        evs = [belief(-0.5, 'gameplay')] + [pf(i * 0.5, mx=817.0 if i in (5, 40) else 18.0) for i in range(61)]
        self.assertEqual(feed_all(pd.StutterDetector(warmup_ms=0), evs), [])
        out = feed_all(pd.StutterDetector(warmup_ms=0, hitch_ms=1000), evs)      # 한계를 올리면 다시 센다
        self.assertEqual(len(out), 1)

    def test_loading_and_menu_excluded(self):
        for cls in ('loading', 'menu', 'cutscene'):
            out = feed_all(pd.StutterDetector(warmup_ms=0), [belief(0, cls)] + stutter_windows(0, 61, spiky_idx={1, 2, 3}))
            self.assertEqual(out, [], cls)

    def test_windows_starting_before_the_return_to_gameplay_are_not_counted(self):
        # 로딩 끝 창 두 개가 gameplay 믿음 뒤에 늦게 도착한다. 세면 2/63 = 3.2 %로 끊김이 된다
        late = [pf_at(10.4, 9.0, 9.5, mx=70.0, p99=60.0), pf_at(10.9, 9.5, 10.0, mx=70.0, p99=60.0)]
        evs = [belief(0, 'loading'), belief(10, 'gameplay')] + late + stutter_windows(10.5, 61)
        self.assertEqual(feed_all(pd.StutterDetector(warmup_ms=0), evs), [])
        after = [pf_at(11.4, 10.5, 11.0, mx=70.0, p99=60.0), pf_at(11.9, 11.0, 11.5, mx=70.0, p99=60.0)]
        evs = [belief(0, 'loading'), belief(10, 'gameplay')] + after + stutter_windows(11.5, 61)
        self.assertEqual(len(feed_all(pd.StutterDetector(warmup_ms=0), evs)), 1)   # 들어온 뒤 시작한 창은 센다

    def test_judged_to_judged_change_keeps_the_entry_time(self):
        # gameplay → dead → gameplay는 판정 부류 사이 바뀜이라 들어온 시각(0초)이 그대로다: 6초 뒤 창도 센다
        evs = [belief(0, 'gameplay'), belief(5, 'dead', to='death'), belief(6, 'gameplay')]
        evs += [pf_at(6.4, 5.5, 6.0, mx=70.0, p99=60.0), pf_at(6.9, 6.0, 6.5, mx=70.0, p99=60.0)]
        self.assertEqual(len(feed_all(pd.StutterDetector(warmup_ms=0), evs + stutter_windows(7.0, 61))), 1)

    def test_too_few_windows(self):
        out = feed_all(pd.StutterDetector(warmup_ms=0), [belief(-0.5, 'gameplay')] +
                       [pf(0, p99=60.0), pf(15, p99=60.0), pf(30, p99=60.0)])
        self.assertEqual(out, [])


def mem_series(start, seconds, mb0, mb_per_s, key='private_mb'):
    out = []
    for i in range(seconds + 1):
        v = mb0 + mb_per_s * i
        out.append(ps(start + i, **({'private': v} if key == 'private_mb' else {'rss': v})))
    return out


def _noise(i, amp):
    """주기 7의 결정적 잡음(합 0, 진폭 amp)."""
    return ((i * 5) % 7 - 3) * amp / 3


def mg(**kw):
    """준비 시간 없는 메모리 증가 탐지기. 기울기·절반·히스테리시스 규칙만 볼 때 쓴다."""
    return pd.MemoryGrowthDetector(warmup_s=0, **kw)


class MemoryGrowthTest(unittest.TestCase):
    def test_growth_fires_once(self):
        out = feed_all(mg(), mem_series(0, 600, 1000.0, 0.5))
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual((c['kind'], c['severity']), ('memory_growth', 'S2'))
        self.assertAlmostEqual(c['detail']['slope_mb_per_min'], 30.0, places=1)
        self.assertEqual(c['detail']['start_mb'], 1000.0)
        self.assertGreater(c['detail']['end_mb'], c['detail']['start_mb'])

    def test_flat_does_not_fire(self):
        self.assertEqual(feed_all(mg(), mem_series(0, 700, 1000.0, 0.0)), [])
        slow = mem_series(0, 700, 1000.0, 0.1)                           # 분당 6 MB
        self.assertEqual(feed_all(mg(), slow), [])

    def test_falls_back_to_rss(self):
        out = feed_all(mg(), mem_series(0, 600, 1000.0, 0.5, key='rss_mb'))
        self.assertEqual(len(out), 1)

    def test_too_few_samples(self):
        sparse = [ps(i * 10, private=1000.0 + i * 20) for i in range(61)]   # 60개, 분당 120 MB
        self.assertEqual(feed_all(mg(), sparse), [])
        self.assertEqual(len(feed_all(mg(min_samples=50), sparse)), 1)

    def test_none_values_are_skipped(self):
        det = mg()
        self.assertEqual(det.feed(ps(1)), [])
        self.assertEqual(det.feed(E(2, 'perf_frame', {'ft_max': 1})), [])

    def test_fires_again_after_release(self):
        evs = mem_series(0, 600, 1000.0, 0.5)
        evs += mem_series(601, 650, 1300.0, 0.0)
        evs += [ps(1252 + i, private=1300.0 + 0.5 * (i + 1)) for i in range(600)]
        self.assertEqual(len(feed_all(mg(), evs)), 2)

    def test_steady_leak_with_noise_fires_once_when_window_fills(self):
        evs = [ps(i, private=1000.0 + 0.2 * i + _noise(i, 20)) for i in range(1801)]     # 분당 12 MB
        out = feed_all(mg(), evs)
        self.assertEqual(len(out), 1)
        self.assertGreaterEqual(out[0]['t1_ns'], 540 * NS)                           # 창 폭 0.9배에서 처음 판정한다
        self.assertLess(out[0]['t1_ns'], 600 * NS)
        self.assertGreater(out[0]['detail']['slope_first_half'], 10)
        self.assertGreater(out[0]['detail']['slope_second_half'], 10)

    def test_leak_after_loading_step_fires(self):
        evs = [ps(i, private=1000.0 if i < 30 else 1300.0 + 0.25 * (i - 30)) for i in range(1201)]   # 계단 뒤 분당 15 MB
        self.assertEqual(len(feed_all(mg(), evs)), 1)

    def test_one_step_then_flat_does_not_fire(self):
        evs = [ps(i, private=1000.0 + min(i, 30) * 3.0 + _noise(i, 10)) for i in range(631)]     # 30초에 90 MB 뒤 평탄
        det = mg()
        self.assertEqual(feed_all(det, evs), [])
        self.assertGreater(det.judged, 0)

    def test_steps_then_slow_decline_does_not_fire(self):
        def mb(i):
            if i <= 150:
                return 1000.0 + 160.0 * (i // 50) / 3                               # 50초마다 계단, 150초에 160 MB
            return 1160.0 - 60.0 * (i - 150) / 450
        evs = [ps(i, private=mb(i) + _noise(i, 10)) for i in range(601)]
        self.assertEqual(feed_all(mg(), evs), [])

    def test_noisy_leak_near_threshold_fires_only_once(self):
        evs = [ps(i, private=1000.0 + (11.0 / 60.0) * i + _noise(i, 40)) for i in range(1801)]   # 분당 11 MB
        self.assertEqual(len(feed_all(mg(), evs)), 1)

    def test_step_with_window_slope_over_threshold_is_blocked_by_halves(self):
        evs = [ps(i, private=1000.0 + (200.0 if i >= 270 else 0.0)) for i in range(701)]   # 270초에 200 MB 뒤 평탄
        window = [(i * NS, 1000.0 + (200.0 if i >= 270 else 0.0)) for i in range(541)]
        self.assertGreater(pd._theil_sen_per_min(window), 10)                  # 창 전체 기울기만으로는 낸다(전제)
        det = mg()
        self.assertEqual(feed_all(det, evs), [])
        self.assertGreater(det.judged, 0)

    def test_halves_failing_after_fire_does_not_rearm(self):
        # 누수(분당 30 MB) → 300초 평탄 → 다시 누수. 평탄 동안 창 전체 기울기는 문턱 아래로 내려가도 문턱의 절반
        # 위에 머물고, 뒤 절반은 문턱 아래로 내려간다. 문턱에서 바로 풀면 같은 누수를 다시 낸다.
        def mb(i):
            return 1000.0 + 0.5 * i if i <= 600 else 1300.0 if i <= 900 else 1300.0 + 0.5 * (i - 900)
        self.assertEqual(len(feed_all(mg(), [ps(i, private=mb(i)) for i in range(1801)])), 1)

    def test_samples_in_warmup_after_first_gameplay_are_not_used(self):
        # 게임 진입 로딩(0~60초에 2500 MB) 뒤 평탄. 시작부터 보면 계단이 창을 끌지만 처음 gameplay 뒤 120초는 쓰지 않는다
        evs = [belief(20, 'gameplay')] + [ps(i, private=5000.0 + 2500.0 * min(i, 60) / 60 + _noise(i, 20))
                                          for i in range(1201)]
        det = pd.MemoryGrowthDetector()
        self.assertEqual(feed_all(det, evs), [])
        self.assertGreater(det.judged, 0)

    def test_first_judgement_waits_for_warmup_and_span(self):
        evs = [belief(20, 'gameplay')] + mem_series(0, 1200, 1000.0, 0.5)
        out = feed_all(pd.MemoryGrowthDetector(), evs)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['t0_ns'], 140 * NS)                        # gameplay 20초 + 준비 120초
        self.assertEqual(out[0]['t1_ns'], 680 * NS)                        # 그로부터 540초

    def test_samples_before_any_belief_are_reanchored_on_gameplay(self):
        evs = mem_series(0, 99, 1000.0, 0.0) + [belief(100, 'menu'), belief(150, 'gameplay')]
        evs += mem_series(100, 1100, 1000.0, 0.5)
        out = feed_all(pd.MemoryGrowthDetector(), evs)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['t0_ns'], 270 * NS)                        # 첫 표본(0초)이 아니라 gameplay(150초) 기준

    def test_reanchor_drops_samples_collected_under_the_provisional_anchor(self):
        # 믿음 없이 300초(120~300초 표본이 창에 쌓인다) → gameplay. 앞 표본이 남으면 창 시작이 120초가 된다
        evs = mem_series(0, 300, 1000.0, 0.0) + [belief(301, 'gameplay')] + mem_series(301, 1100, 1000.0, 0.5)
        out = feed_all(pd.MemoryGrowthDetector(), evs)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['t0_ns'], 421 * NS)

    def test_reanchor_rearms_after_a_provisional_candidate(self):
        # 믿음 없이 누수 → 임시 기준으로 1건 → gameplay가 와서 다시 잡으면 이어지는 누수를 새 창에서 또 낸다
        evs = mem_series(0, 700, 1000.0, 0.5) + [belief(701, 'gameplay')] + mem_series(701, 1500, 1350.0, 0.5)
        out = feed_all(pd.MemoryGrowthDetector(), evs)
        self.assertEqual([c['t0_ns'] for c in out], [120 * NS, 821 * NS])

    def test_only_the_first_gameplay_sets_the_anchor(self):
        evs = [belief(0, 'gameplay'), belief(200, 'loading'), belief(230, 'gameplay')] + mem_series(0, 900, 1000.0, 0.5)
        out = feed_all(pd.MemoryGrowthDetector(), evs)
        self.assertEqual(out[0]['t0_ns'], 120 * NS)                        # 230초가 아니라 0초 기준

    def test_without_beliefs_first_sample_is_the_anchor(self):
        out = feed_all(pd.MemoryGrowthDetector(), mem_series(0, 700, 1000.0, 0.5))
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['t0_ns'], 120 * NS)

    def test_theil_sen_ignores_a_short_step_and_thins(self):
        pts = [(i * NS, 1000.0 + (2000.0 if i >= 570 else 0.0)) for i in range(600)]   # 끝 30초에 큰 계단
        self.assertLess(pd._theil_sen_per_min(pts), 1.0)
        line = [(i * NS, 1000.0 + 0.2 * i) for i in range(600)]                       # 분당 12 MB, 100점으로 솎음
        self.assertAlmostEqual(pd._theil_sen_per_min(line), 12.0, places=6)
        self.assertEqual(pd._theil_sen_per_min([(0, 1.0)]), 0.0)


def hs(t, handles):
    return E(t, 'perf_sys', {'cpu_percent': 10.0, 'rss_mb': 4000.0, 'private_mb': 8000.0, 'handles': handles,
                             'gpu_percent': None, 'vram_mb': None})


class HandleGrowthTest(unittest.TestCase):
    def test_steady_growth_fires_once_when_the_first_window_fills(self):
        # 실측 꼴: 분당 12개, 잡음 ±20개(사이버펑크 12차 30분 1645 → 2010)
        evs = [belief(0, 'gameplay')] + [hs(i, round(1500 + i / 5 + _noise(i, 20))) for i in range(1801)]
        out = feed_all(pd.HandleGrowthDetector(), evs)
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual((c['kind'], c['severity']), ('handle_growth', 'S3'))
        self.assertEqual(c['t0_ns'], 120 * NS)                                  # 처음 gameplay 뒤 120초 유예
        self.assertEqual(c['t1_ns'], 390 * NS)                                  # 300초 창의 0.9배가 찼을 때
        self.assertAlmostEqual(c['detail']['slope_per_min'], 12.0, delta=0.5)
        self.assertEqual(c['detail']['samples'], 271)
        self.assertIsInstance(c['detail']['start_handles'], int)
        self.assertEqual(set(c['detail']), {'slope_per_min', 'start_handles', 'end_handles', 'samples',
                                            'slope_first_half', 'slope_second_half'})
        json.dumps(out)

    def test_flat_handles_do_not_fire_while_memory_grows(self):
        evs = [belief(0, 'gameplay')] + [E(i, 'perf_sys', {'private_mb': 1000.0 + i, 'handles': 1500 + (i % 3)})
                                         for i in range(901)]
        self.assertEqual(feed_all(pd.HandleGrowthDetector(), evs), [])
        self.assertEqual(len(feed_all(pd.MemoryGrowthDetector(), evs)), 1)     # 같은 표본에서 메모리는 낸다

    def test_one_step_then_flat_does_not_fire(self):
        evs = [belief(0, 'gameplay')] + [hs(i, 1500 + (200 if i >= 300 else 0)) for i in range(901)]
        det = pd.HandleGrowthDetector()
        self.assertEqual(feed_all(det, evs), [])
        self.assertGreater(det.judged, 0)

    def test_missing_handles_are_skipped(self):
        det = pd.HandleGrowthDetector()
        feed_all(det, [belief(0, 'gameplay')] + [hs(i, None) for i in range(901)])
        self.assertEqual(det.judged, 0)


class LongLoadingTest(unittest.TestCase):
    def test_default_budget_60s(self):
        out = feed_all(pd.LongLoadingDetector(), [belief(10, 'loading'), belief(80, 'gameplay')])
        self.assertEqual(len(out), 1)
        c = out[0]
        self.assertEqual((c['kind'], c['severity']), ('long_loading', 'S3'))
        self.assertEqual((c['t0_ns'], c['t1_ns']), (10 * NS, 80 * NS))
        self.assertEqual(c['detail']['loading_ms'], 70000.0)
        self.assertEqual(feed_all(pd.LongLoadingDetector(), [belief(10, 'loading'), belief(40, 'gameplay')]), [])

    def test_budget_and_baseline(self):
        short = [belief(0, 'loading'), belief(25, 'gameplay')]
        long = [belief(0, 'loading'), belief(35, 'gameplay')]
        self.assertEqual(feed_all(pd.LongLoadingDetector(baseline_ms=20000), short), [])
        out = feed_all(pd.LongLoadingDetector(baseline_ms=20000), long)
        self.assertEqual(out[0]['detail']['limit_ms'], 30000.0)
        self.assertEqual(len(feed_all(pd.LongLoadingDetector(budget_ms=20000), short)), 1)
        # baseline이 budget보다 우선한다
        self.assertEqual(feed_all(pd.LongLoadingDetector(budget_ms=1000, baseline_ms=20000), short), [])

    def test_state_change_inside_loading_continues_interval(self):
        out = feed_all(pd.LongLoadingDetector(budget_ms=10000),
                       [belief(0, 'loading', 'a'), belief(6, 'loading', 'b'), belief(12, 'gameplay')])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]['t0_ns'], 0)

    def test_judged_when_it_ends_and_again_next_time(self):
        det = pd.LongLoadingDetector(budget_ms=10000)
        self.assertEqual(det.feed(belief(0, 'loading')), [])
        self.assertEqual(det.feed(E(50, 'perf_frame', {})), [])         # 끝나기 전에는 판정하지 않는다
        self.assertEqual(len(det.feed(belief(51, 'gameplay'))), 1)
        out = feed_all(det, [belief(60, 'loading'), belief(75, 'menu')])
        self.assertEqual(len(out), 1)

    def test_non_loading_changes_are_ignored(self):
        self.assertEqual(feed_all(pd.LongLoadingDetector(), [belief(0, 'gameplay'), belief(100, 'menu')]), [])


class WindowTimeAndWarmupTest(unittest.TestCase):
    def test_candidate_follows_window_time_not_arrival(self):
        det = pd.FrameHitchDetector(warmup_ms=0)
        det.feed(belief(0, 'gameplay'))
        (c,) = det.feed(pf_at(50, 10.0, 10.5, mx=300))                  # 40초 늦게 도착
        self.assertEqual((c['t0_ns'], c['t1_ns']), (10 * NS, round(10.5 * NS)))

    def test_without_window_range_uses_event_time(self):
        det = pd.FrameHitchDetector(warmup_ms=0)
        det.feed(belief(0, 'gameplay'))
        (c,) = det.feed(pf(10, mx=300))
        self.assertEqual((c['t0_ns'], c['t1_ns']), (round(9.5 * NS), 10 * NS))

    def test_hitch_skipped_during_warmup_after_session_start(self):
        det = pd.FrameHitchDetector()
        feed_all(det, [session_start(100), belief(100, 'gameplay')])
        self.assertEqual(det.feed(pf_at(110, 101.0, 101.5, mx=300)), [])    # 시작 1초: 늦게 도착해도 창 시각으로 건너뜀
        self.assertEqual(det.feed(pf_at(110, 104.5, 105.0 - 0.001, mx=300)), [])
        self.assertEqual(len(det.feed(pf_at(110, 105.0, 105.5, mx=300))), 1)

    def test_warmup_starts_at_first_perf_frame_without_session_start(self):
        det = pd.FrameHitchDetector()
        feed_all(det, [belief(0, 'gameplay'), pf(1000, mx=20)])
        self.assertEqual(det.feed(pf(1002, mx=300)), [])
        self.assertEqual(len(det.feed(pf(1006, mx=300))), 1)

    def test_warmup_windows_do_not_feed_baseline(self):
        det = pd.FrameHitchDetector(warmup_ms=1000)
        feed_all(det, [belief(0, 'gameplay')] + [pf(i * 0.5, p50=80.0, mx=90.0) for i in range(2)])
        self.assertEqual(len(det._p50s), 0)

    def test_stutter_warmup(self):
        evs = [session_start(0), belief(-0.5, 'gameplay')] + stutter_windows(0, 71, spiky_idx=set(range(9)))
        self.assertEqual(feed_all(pd.StutterDetector(), evs), [])
        self.assertEqual(len(feed_all(pd.StutterDetector(warmup_ms=0), evs)), 1)

    def test_stutter_uses_window_time(self):
        evs = [belief(0, 'gameplay')]
        for i in range(61):                                             # 도착은 한꺼번에(t=100), 창 시각은 0..30초
            e = pf_at(100, i * 0.5, i * 0.5 + 0.5, p99=48.0 if i in (5, 40) else 20.0)
            evs.append(e)
        (c,) = feed_all(pd.StutterDetector(warmup_ms=0), evs)
        self.assertEqual((c['t0_ns'], c['t1_ns']), (round(0.5 * NS), round(30.5 * NS)))


class JudgedTest(unittest.TestCase):
    """judged: 사건으로 규칙을 실제로 평가한 횟수. 게이트·워밍업·창이 안 찬 사건은 세지 않는다."""

    def test_starts_at_zero(self):
        for det in pd.default_perf_detectors():
            self.assertEqual(det.judged, 0, type(det).__name__)

    def test_frame_hitch_counts_only_in_gameplay(self):
        for cls in ('loading', 'menu', 'cutscene', 'unknown', None):
            det = pd.FrameHitchDetector(warmup_ms=0)
            if cls:
                det.feed(belief(0, cls))
            feed_all(det, [pf(i, mx=300) for i in range(1, 5)])
            self.assertEqual(det.judged, 0, cls)
        det = pd.FrameHitchDetector(warmup_ms=0)
        feed_all(det, [belief(0, 'gameplay'), pf(1, mx=20), pf(2, mx=20)])
        self.assertEqual(det.judged, 2)                                  # 후보는 없어도 평가했다

    def test_frame_hitch_warmup_and_missing_values_are_not_judged(self):
        det = pd.FrameHitchDetector()                                    # warmup 5초
        feed_all(det, [session_start(100), belief(100, 'gameplay'), pf(101, mx=300)])
        self.assertEqual(det.judged, 0)
        det.feed(pf(110, mx=300))
        self.assertEqual(det.judged, 1)
        det.feed(E(111, 'perf_frame', {'n': 0, 'ft_max': None}))
        self.assertEqual(det.judged, 1)

    def test_stutter_counts_only_when_the_window_fills(self):
        det = pd.StutterDetector(warmup_ms=0)
        feed_all(det, [belief(-0.5, 'gameplay')] + stutter_windows(0, 40))      # 19.5초: 창이 안 찼다
        self.assertEqual(det.judged, 0)
        feed_all(det, stutter_windows(20, 21))                               # 30초를 넘겨 창이 찼다
        self.assertEqual(det.judged, 1)

    def test_stutter_too_few_windows_and_non_gameplay_are_not_judged(self):
        det = pd.StutterDetector(warmup_ms=0)
        feed_all(det, [belief(-0.5, 'gameplay'), pf(0, p99=60.0), pf(15, p99=60.0), pf(30, p99=60.0)])
        self.assertEqual(det.judged, 0)
        det = pd.StutterDetector(warmup_ms=0)
        feed_all(det, [belief(0, 'loading')] + stutter_windows(0, 61))
        self.assertEqual(det.judged, 0)

    def test_memory_growth_counts_only_with_enough_samples_and_span(self):
        det = pd.MemoryGrowthDetector()
        feed_all(det, mem_series(0, 100, 1000.0, 0.0))                       # 101개, 폭 100초: 표본 부족
        self.assertEqual(det.judged, 0)
        det = pd.MemoryGrowthDetector()
        feed_all(det, mem_series(0, 500, 1000.0, 0.0))                       # 표본은 충분하나 폭 500초 < 540초: 평가 안 함
        self.assertEqual(det.judged, 0)
        det = pd.MemoryGrowthDetector()
        feed_all(det, mem_series(0, 700, 1000.0, 0.0))                       # 평평해 후보는 없어도 평가했다
        self.assertGreater(det.judged, 0)
        det = pd.MemoryGrowthDetector()
        feed_all(det, [ps(i) for i in range(700)])                           # 값이 없는 표본은 평가하지 못한다
        self.assertEqual(det.judged, 0)

    def test_long_loading_counts_when_the_interval_ends(self):
        det = pd.LongLoadingDetector(budget_ms=10000)
        feed_all(det, [belief(0, 'loading'), E(1, 'perf_frame', {})])
        self.assertEqual(det.judged, 0)
        det.feed(belief(2, 'gameplay'))                                      # 짧아서 후보는 없어도 평가했다
        self.assertEqual(det.judged, 1)
        det.feed(belief(3, 'menu'))                                          # 로딩이 아니었던 변화
        self.assertEqual(det.judged, 1)


class DefaultsTest(unittest.TestCase):
    def test_default_perf_detectors(self):
        dets = pd.default_perf_detectors()
        self.assertEqual({type(d).__name__ for d in dets},
                         {'FrameHitchDetector', 'StutterDetector', 'MemoryGrowthDetector', 'HandleGrowthDetector',
                          'LongLoadingDetector'})

    def test_candidates_are_json_serializable(self):
        out = feed_all(pd.FrameHitchDetector(warmup_ms=0), [belief(0, 'gameplay'), pf(1, mx=300)])
        json.dumps(out)


if __name__ == '__main__':
    unittest.main()
