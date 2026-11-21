"""timeline.sources.presentmon·sysmon 시험. 가짜 프로세스와 가짜 줄 공급자로 스레드 없이 돈다."""
import io
import os
import subprocess
import unittest

from agent.timeline.sources import presentmon as pm
from agent.timeline.sources import sysmon as sm

MS = 1_000_000

HEADER = ('Application,ProcessID,SwapChainAddress,PresentRuntime,SyncInterval,PresentFlags,AllowsTearing,'
          'PresentMode,TimeInMs,MsBetweenSimulationStart,MsBetweenPresents,MsBetweenDisplayChange,'
          'MsInPresentAPI,MsRenderPresentLatency,MsUntilDisplayed,CPUStartTimeInMs,MsBetweenAppStart,'
          'MsCPUBusy,MsCPUWait,MsGPULatency,MsGPUTime,MsGPUBusy,MsGPUWait,MsAnimationError,AnimationTime,'
          'MsFlipDelay,MsAllInputToPhotonLatency,MsClickToPhotonLatency')
ROW = ('claude.exe,28816,0x1ACC41F4150,DXGI,0,0,0,Composed: Flip,530.1220,NA,129.47980000000001,'
       '127.72900000000000,0.11600000000000,0.46140000000000,8.1536,400.8012,129.4368,129.3208,0.1160,'
       '129.5091,0.2731,0.2299,0.0432,NA,400.8012,NA,NA,NA')


def with_frame(value):
    """ROW에서 프레임 시간 칸(MsBetweenPresents)만 바꾼 줄."""
    cells = ROW.split(',')
    cells[10] = value
    return ','.join(cells)


class Clock:
    def __init__(self, t=0):
        self.t = t

    def __call__(self):
        return self.t


class Rec:
    def __init__(self):
        self.events = []

    def __call__(self, src, kind, data):
        self.events.append((src, kind, dict(data)))

    def kinds(self, kind):
        return [d for _, k, d in self.events if k == kind]


class FakeProc:
    def __init__(self, text='', returncode=None):
        self.stdout = io.StringIO(text)
        self.returncode = returncode
        self.terminated = False
        self.killed = False
        self.ignore_terminate = False

    def poll(self):
        return self.returncode

    def terminate(self):
        self.terminated = True
        if not self.ignore_terminate:
            self.returncode = 1

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        if self.returncode is None:
            raise subprocess.TimeoutExpired('x', timeout)
        return self.returncode


class FakePopen:
    def __init__(self, proc=None, error=None):
        self.proc = proc or FakeProc()
        self.error = error
        self.calls = []

    def __call__(self, args, **kwargs):
        self.calls.append((args, kwargs))
        if self.error:
            raise self.error
        return self.proc


class ParseTest(unittest.TestCase):
    def test_header_and_measured_row(self):
        cols = pm.parse_header(HEADER)
        self.assertEqual(cols['MsBetweenPresents'], 10)
        row = pm.parse_row(ROW, cols)
        self.assertAlmostEqual(row['frame_ms'], 129.4798)
        self.assertAlmostEqual(row['cpu_busy_ms'], 129.3208)
        self.assertAlmostEqual(row['gpu_busy_ms'], 0.2299)

    def test_na_is_none(self):
        cols = pm.parse_header('Application,MsBetweenPresents,MsCPUBusy,MsGPUBusy')
        row = pm.parse_row('a.exe,16.6,NA,NA', cols)
        self.assertEqual(row, {'frame_ms': 16.6, 'cpu_busy_ms': None, 'gpu_busy_ms': None, 't_ns': None})
        self.assertIsNone(pm.parse_row('a.exe,NA,1,2', cols)['frame_ms'])

    def test_old_column_names(self):
        cols = pm.parse_header('Application,FrameTime,CPUBusy,GPUBusy')
        row = pm.parse_row('a.exe,20,5,6', cols)
        self.assertEqual((row['frame_ms'], row['cpu_busy_ms'], row['gpu_busy_ms']), (20.0, 5.0, 6.0))

    def test_header_without_known_columns(self):
        cols = pm.parse_header('Application,ProcessID')
        self.assertEqual(pm.parse_row('a.exe,1', cols), {'frame_ms': None, 'cpu_busy_ms': None,
                                                         'gpu_busy_ms': None, 't_ns': None})
        self.assertIsNone(pm.frame_column(cols))
        self.assertEqual(pm.parse_header(''), {})

    def test_broken_rows_are_none(self):
        cols = pm.parse_header(HEADER)
        for bad in ('', 'warning: process <unknown>', ROW[:60], ROW + ',extra', with_frame('abc'),
                    with_frame('-1'), '\x00\x01'):
            self.assertIsNone(pm.parse_row(bad, cols), bad)
        self.assertIsNone(pm.parse_row(ROW, {}))


QPC_HEADER = HEADER.replace('CPUStartTimeInMs', 'CPUStartQPC').replace('TimeInMs', 'TimeInQPC')
QPC_ROW = ROW.replace(',530.1220,', ',1785205165514,').replace(',400.8012,129.4368,', ',4008012,129.4368,')


class QpcParseTest(unittest.TestCase):
    def test_header_columns_renamed(self):
        cols = pm.parse_header(QPC_HEADER)
        self.assertIn('TimeInQPC', cols)
        self.assertIn('CPUStartQPC', cols)
        self.assertNotIn('TimeInMs', cols)

    def test_t_ns_from_qpc_ticks(self):
        cols = pm.parse_header(QPC_HEADER)
        row = pm.parse_row(QPC_ROW, cols, qpc_freq=10_000_000)
        self.assertEqual(row['t_ns'], 1785205165514 * 100)
        self.assertAlmostEqual(row['frame_ms'], 129.4798)
        self.assertAlmostEqual(row['cpu_busy_ms'], 129.3208)
        self.assertEqual(pm.parse_row(QPC_ROW, cols, qpc_freq=1_000_000_000)['t_ns'], 1785205165514)

    def test_system_frequency_is_default(self):
        cols = pm.parse_header(QPC_HEADER)
        freq = pm.qpc_frequency()
        self.assertGreater(freq, 0)
        self.assertEqual(pm.parse_row(QPC_ROW, cols)['t_ns'], 1785205165514 * 1_000_000_000 // freq)

    def test_header_without_qpc_has_no_t_ns(self):
        self.assertIsNone(pm.parse_row(ROW, pm.parse_header(HEADER))['t_ns'])

    def test_bad_or_na_qpc(self):
        cols = pm.parse_header(QPC_HEADER)
        self.assertIsNone(pm.parse_row(QPC_ROW.replace('1785205165514', 'abc'), cols, qpc_freq=10_000_000))
        self.assertIsNone(pm.parse_row(QPC_ROW.replace('1785205165514', '-5'), cols, qpc_freq=10_000_000))
        self.assertIsNone(pm.parse_row(QPC_ROW.replace('1785205165514', 'NA'), cols, qpc_freq=10_000_000)['t_ns'])


class AggregatorTest(unittest.TestCase):
    def make(self, **kw):
        self.rec, self.clock = Rec(), Clock()
        return pm.FrameAggregator(self.rec, self.clock, **kw)

    def test_window_boundary_and_quantiles(self):
        agg = self.make()
        for i, ft in enumerate([10, 20, 30, 40, 100]):
            self.clock.t = (i * 50) * MS
            agg.add(ft, cpu_busy_ms=ft / 2, gpu_busy_ms=None)
        self.assertEqual(self.rec.kinds('perf_frame'), [])       # 아직 창 안
        self.clock.t = 500 * MS
        agg.add(16)                                               # 창 끝을 넘으며 이전 창이 닫힌다
        (d,) = self.rec.kinds('perf_frame')
        self.assertEqual(d['n'], 5)
        self.assertEqual((d['ft_p50'], d['ft_max']), (30, 100))
        self.assertAlmostEqual(d['ft_p95'], 88.0)
        self.assertAlmostEqual(d['ft_p99'], 97.6)
        self.assertAlmostEqual(d['cpu_busy_ms'], 20.0)
        self.assertIsNone(d['gpu_busy_ms'])
        self.assertEqual(d['window_ms'], 500)
        self.assertEqual(self.rec.events[0][0], 'perf')

    def test_empty_window_is_skipped(self):
        agg = self.make()
        self.clock.t = 100 * MS
        agg.add(10)
        agg.flush(2000 * MS)                                      # 창 하나 닫힘, 빈 창들은 안 냄
        agg.flush(3000 * MS)
        frames = self.rec.kinds('perf_frame')
        self.assertEqual([d['n'] for d in frames], [1])

    def test_missing_once_and_again_after_recovery(self):
        agg = self.make(missing_after_ms=5000)
        agg.flush(4999 * MS)
        self.assertEqual(self.rec.kinds('perf_missing'), [])
        agg.flush(5000 * MS)
        agg.flush(9000 * MS)
        self.assertEqual(len(self.rec.kinds('perf_missing')), 1)
        self.assertEqual(self.rec.kinds('perf_missing')[0]['metric'], 'frame_time')
        self.clock.t = 9500 * MS
        agg.add(16)                                               # 회복
        agg.flush(14000 * MS)
        self.assertEqual(len(self.rec.kinds('perf_missing')), 1)
        agg.flush(14500 * MS)
        self.assertEqual(len(self.rec.kinds('perf_missing')), 2)

    def test_flush_closes_window_without_new_frames(self):
        agg = self.make()
        self.clock.t = 10 * MS
        agg.add(16)
        agg.flush(600 * MS)
        self.assertEqual(len(self.rec.kinds('perf_frame')), 1)


class FrameTimeWindowTest(unittest.TestCase):
    def test_batched_arrival_is_split_by_frame_time(self):
        rec, clock = Rec(), Clock(5000 * MS)                      # 줄이 한꺼번에 도착한 시각
        agg = pm.FrameAggregator(rec, clock)
        base = 1_000_000 * MS
        for i in range(201):                                      # 10 ms 간격 2초
            agg.add(10.0, 4.0, 6.0, t_ns=base + i * 10 * MS)
        frames = rec.kinds('perf_frame')
        self.assertEqual([d['n'] for d in frames], [50, 50, 50, 50])
        self.assertEqual(frames[0]['t0_ns'], base)
        self.assertEqual(frames[0]['t1_ns'], base + 500 * MS)
        self.assertEqual(frames[3]['t0_ns'], base + 1500 * MS)
        self.assertAlmostEqual(frames[0]['cpu_busy_ms'], 4.0)

    def test_flush_does_not_close_frame_time_window_but_reports_missing(self):
        rec, clock = Rec(), Clock(0)
        agg = pm.FrameAggregator(rec, clock)
        agg.add(10.0, t_ns=1_000_000 * MS)
        agg.flush(10_000 * MS)
        self.assertEqual(rec.kinds('perf_frame'), [])
        self.assertEqual(len(rec.kinds('perf_missing')), 1)

    def test_gap_in_frame_time_skips_empty_windows(self):
        rec, clock = Rec(), Clock(0)
        agg = pm.FrameAggregator(rec, clock)
        agg.add(10.0, t_ns=0)
        agg.add(10.0, t_ns=3_100 * MS)
        agg.add(10.0, t_ns=3_600 * MS)
        frames = rec.kinds('perf_frame')
        self.assertEqual([(d['n'], d['t0_ns']) for d in frames], [(1, 0), (1, 3000 * MS)])

    def test_arrival_mode_has_window_range(self):
        rec, clock = Rec(), Clock(0)
        agg = pm.FrameAggregator(rec, clock)
        agg.add(10.0)
        clock.t = 600 * MS
        agg.add(10.0)
        (d,) = rec.kinds('perf_frame')
        self.assertEqual((d['t0_ns'], d['t1_ns']), (0, 500 * MS))


class PresentMonSourceTest(unittest.TestCase):
    def make(self, popen=None, **kw):
        self.rec, self.clock = Rec(), Clock()
        self.popen = popen or FakePopen()
        self.runs = []
        kw.setdefault('run', lambda args, **k: self.runs.append(args))
        return pm.PresentMonSource(4242, self.rec, self.clock, 'qa-sess', popen=self.popen, threaded=False, **kw)

    def test_command_line(self):
        src = self.make()
        self.assertTrue(src.start())
        args, kwargs = self.popen.calls[0]
        self.assertEqual(args[0], 'presentmon')
        self.assertEqual(args[args.index('--process_id') + 1], '4242')
        self.assertEqual(args[args.index('--session_name') + 1], 'qa-sess')
        for opt in ('--output_stdout', '--no_console_stats', '--stop_existing_session', '--terminate_on_proc_exit', '--qpc_time'):
            self.assertIn(opt, args)
        self.assertEqual(kwargs['creationflags'], getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        self.assertTrue(src.ok)

    def test_missing_executable(self):
        src = self.make(FakePopen(error=FileNotFoundError('presentmon')))
        self.assertFalse(src.start())
        self.assertFalse(src.ok)
        (d,) = self.rec.kinds('perf_missing')
        self.assertEqual(d['metric'], 'frame_time')
        self.assertIn('presentmon', d['reason'])

    def test_dies_immediately(self):
        src = self.make(FakePopen(FakeProc(returncode=3)))
        self.assertFalse(src.start())
        self.assertFalse(src.ok)
        self.assertEqual(len(self.rec.kinds('perf_missing')), 1)

    def test_dies_without_frames_reports_stderr_tail(self):
        src = self.make(FakePopen(FakeProc('error: access denied\n')))
        src.start()
        self.popen.proc.returncode = 5
        src.pump()
        self.assertFalse(src.ok)
        (d,) = self.rec.kinds('perf_missing')
        self.assertIn('access denied', d['reason'])

    def test_exit_after_frames_is_not_failure(self):
        src = self.make(FakePopen(FakeProc(HEADER + '\n' + ROW + '\n')))
        src.start()
        self.popen.proc.returncode = 0
        src.pump()
        self.assertTrue(src.ok)
        self.assertEqual(self.rec.kinds('perf_missing'), [])

    def test_feed_line_mixed_input(self):
        src = self.make()
        src.start()
        src.feed_line(ROW + '\n')                                 # 머리 줄 전의 데이터 줄
        src.feed_line('warning: process <unknown>\n')
        src.feed_line(HEADER + '\n')
        for line in (ROW + '\r\n', 'garbage,1,2\n', '\n', with_frame('NA') + '\n'):
            src.feed_line(line)
        self.assertEqual(src.stats(), {'lines': 7, 'frames': 1, 'dropped': 4})
        self.clock.t = 600 * MS
        src.tick()
        (d,) = self.rec.kinds('perf_frame')
        self.assertEqual(d['n'], 1)

    def test_100_lines_at_once_are_windowed_by_qpc_time(self):
        src = self.make(qpc_freq=10_000_000)
        self.clock.t = 7000 * MS
        src.feed_line('Application,TimeInQPC,MsBetweenPresents,MsCPUBusy,MsGPUBusy\n')
        base = 17_852_051_655_140_000
        for i in range(101):                                      # 10 ms 간격 = 100000 눈금
            src.feed_line(f'a.exe,{base + i * 100_000},10.0,5.0,6.0\n')
        src.tick()
        frames = self.rec.kinds('perf_frame')
        self.assertEqual([d['n'] for d in frames], [50, 50])      # 101번째 프레임의 창은 아직 안 닫힘
        self.assertEqual(frames[0]['t0_ns'], base * 100)
        self.assertEqual(frames[0]['t1_ns'], base * 100 + 500 * MS)
        self.assertEqual(src.stats()['frames'], 101)

    def test_header_without_frame_column(self):
        src = self.make()
        src.feed_line('Application,ProcessID\n')
        src.feed_line('Application,ProcessID\n')
        self.assertEqual(len(self.rec.kinds('perf_missing')), 1)

    def test_stop_terminates_then_kills(self):
        src = self.make()
        src.start()
        src.stop()
        self.assertTrue(self.popen.proc.terminated)
        self.assertFalse(self.popen.proc.killed)
        src2 = self.make()
        src2.start()
        self.popen.proc.ignore_terminate = True
        src2.stop()
        self.assertTrue(self.popen.proc.killed)

    def test_stop_without_start_is_safe(self):
        self.make().stop()

    def test_stop_ends_the_trace_session_before_terminating(self):
        src = self.make()
        src.start()
        src.stop()
        self.assertEqual(self.runs, [['presentmon', '--terminate_existing_session', '--session_name', 'qa-sess']])

    def test_stop_does_not_terminate_when_session_end_makes_it_exit(self):
        proc = FakeProc()

        def run(args, **k):
            proc.returncode = 0             # 세션이 끝나자 PresentMon이 스스로 끝났다
        src = self.make(FakePopen(proc), run=run)
        src.start()
        src.stop()
        self.assertFalse(proc.terminated)

    def test_stop_survives_a_failing_session_end(self):
        def run(args, **k):
            raise OSError('no such file')
        src = self.make(run=run)
        src.start()
        src.stop()
        self.assertTrue(self.popen.proc.terminated)

    def test_window_counts_frames_over_twice_its_median(self):
        rec, clock = Rec(), Clock()
        agg = pm.FrameAggregator(rec, clock)
        for i in range(30):
            agg.add(45.0 if i in (3, 17) else 16.6, t_ns=i * 16_600_000)
        agg.add(16.6, t_ns=600_000_000)                 # 다음 창의 프레임이 앞 창을 닫는다
        self.assertEqual(rec.kinds('perf_frame')[0]['spikes'], 2)

    def test_lost_etw_events_are_reported_once(self):
        src = self.make()
        src.feed_line('warning: 20413 ETW events were lost.' + chr(10))
        src.feed_line('warning: 5 ETW events were lost.' + chr(10))
        missing = self.rec.kinds('perf_missing')
        self.assertEqual(len(missing), 1)
        self.assertIn('ETW events were lost', missing[0]['reason'])


class GpuTest(unittest.TestCase):
    def test_parse_line(self):
        self.assertEqual(sm.parse_gpu_line('37, 4265'), {'gpu_percent': 37.0, 'vram_mb': 4265.0})
        self.assertEqual(sm.parse_gpu_line('0, [N/A]\n'), {'gpu_percent': 0.0, 'vram_mb': None})
        for bad in ('', 'abc', '1,2,3', '[N/A], [N/A]', 'x, 5', '-1, 5'):
            self.assertIsNone(sm.parse_gpu_line(bad), bad)

    def test_fake_popen(self):
        rec = Rec()
        popen = FakePopen(FakeProc('10, 100\n37, 4265\nbroken\n'))
        gpu = sm.GpuSampler(popen=popen, emit=rec, threaded=False)
        self.assertIsNone(gpu.latest())
        self.assertTrue(gpu.start())
        args = popen.calls[0][0]
        self.assertEqual(args[0], 'nvidia-smi')
        self.assertIn('--query-gpu=utilization.gpu,memory.used', args)
        self.assertIn('-l', args)
        gpu.pump()                                            # EOF: 우리가 끈 게 아니므로 값을 버리고 알린다
        self.assertIsNone(gpu.latest())
        self.assertEqual(len(rec.kinds('perf_missing')), 1)

    def test_latest_kept_while_running(self):
        gpu = sm.GpuSampler(popen=FakePopen(), emit=Rec(), threaded=False)
        gpu.feed_line('10, 100')
        gpu.feed_line('37, 4265')
        self.assertEqual(gpu.latest(), {'gpu_percent': 37.0, 'vram_mb': 4265.0})

    def test_cannot_run(self):
        rec = Rec()
        gpu = sm.GpuSampler(popen=FakePopen(error=FileNotFoundError('nvidia-smi')), emit=rec, threaded=False)
        self.assertFalse(gpu.start())
        self.assertFalse(gpu.start())
        self.assertIsNone(gpu.latest())
        (d,) = rec.kinds('perf_missing')
        self.assertEqual(d['metric'], 'gpu')

    def test_stop_terminates(self):
        popen = FakePopen()
        gpu = sm.GpuSampler(popen=popen, emit=Rec(), threaded=False)
        gpu.start()
        gpu.stop()
        self.assertTrue(popen.proc.terminated)


@unittest.skipUnless(os.name == 'nt', 'Windows API')
class ProcessSamplerTest(unittest.TestCase):
    def test_own_process(self):
        s = sm.ProcessSampler(os.getpid())
        try:
            first = s.sample(1_000_000_000)
            self.assertIsNotNone(first)
            self.assertIsNone(first['cpu_percent'])               # 직전 표본이 없다
            self.assertGreater(first['rss_mb'], 0)
            self.assertGreater(first['private_mb'], 0)
            self.assertGreater(first['handles'], 0)
            sum(i * i for i in range(300000))                     # CPU를 조금 쓴다
            second = s.sample(2_000_000_000)
            self.assertGreaterEqual(second['cpu_percent'], 0)
        finally:
            s.close()

    def test_missing_pid(self):
        s = sm.ProcessSampler(0x7FFFFFF0)
        self.assertIsNone(s.sample(1))
        self.assertIsNotNone(s.error)


class FakeProcSampler:
    def __init__(self, values):
        self.values = list(values)
        self.error = 'gone'
        self.closed = False

    def sample(self, now_ns):
        return self.values.pop(0)

    def close(self):
        self.closed = True


class FakeGpu:
    def __init__(self, value):
        self.value = value
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def stop(self):
        self.stopped = True

    def latest(self):
        return self.value


class SysmonSourceTest(unittest.TestCase):
    def test_step_emits_perf_sys(self):
        rec = Rec()
        proc = {'cpu_percent': 150.0, 'rss_mb': 500.0, 'private_mb': 400.0, 'handles': 321}
        src = sm.SysmonSource(1, rec, Clock(), process_sampler=FakeProcSampler([proc]),
                              gpu_sampler=FakeGpu({'gpu_percent': 37.0, 'vram_mb': 4265.0}))
        src.step()
        self.assertEqual(rec.events, [('perf', 'perf_sys', {**proc, 'gpu_percent': 37.0, 'vram_mb': 4265.0})])

    def test_missing_process_once_then_again_after_recovery(self):
        rec = Rec()
        ok = {'cpu_percent': 1.0, 'rss_mb': 1.0, 'private_mb': 1.0, 'handles': 1}
        src = sm.SysmonSource(1, rec, Clock(), process_sampler=FakeProcSampler([None, None, ok, None]),
                              gpu_sampler=FakeGpu(None))
        for _ in range(4):
            src.step()
        missing = rec.kinds('perf_missing')
        self.assertEqual(len(missing), 2)
        self.assertEqual(missing[0]['metric'], 'process')
        sys_events = rec.kinds('perf_sys')
        self.assertEqual(len(sys_events), 4)
        self.assertIsNone(sys_events[0]['private_mb'])
        self.assertIsNone(sys_events[0]['gpu_percent'])

    def test_start_stop_run_thread_and_close(self):
        rec = Rec()
        proc = FakeProcSampler([{'cpu_percent': None, 'rss_mb': 1.0, 'private_mb': 1.0, 'handles': 1}] * 1000)
        gpu = FakeGpu(None)
        src = sm.SysmonSource(1, rec, Clock(), hz=1000.0, process_sampler=proc, gpu_sampler=gpu)
        src.start()
        src.stop()
        self.assertTrue(gpu.started and gpu.stopped and proc.closed)
        self.assertGreaterEqual(len(rec.kinds('perf_sys')), 1)


if __name__ == '__main__':
    unittest.main()
