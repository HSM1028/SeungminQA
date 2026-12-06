"""세이브 불러오기 사전 단계의 세션·CLI 배선 시험(U5). 게임 창·입력 프로세스·캡처·에이전트는 가짜고 run_session은 진짜로 돈다.
시험: python -m unittest agent.tests.test_load_save_session

가짜 reader의 menu는 (글자, 노란 비율 1.0, 노란 중심 y)를 돌려준다: 진짜 reader(load_save_reader.SaveListReader)는 카드 menu_highlight 색의
칸 화소 비율·중심 y를 주고, runtime/load_save.py의 menu_cell_ok는 비율이 None이거나 min_frac 미만, 중심 y가 칸 point·사각형 중심과 entry_y_tol 안이
아님, 이웃 칸이 노란색이면 확인 실패로 본다. 클릭 직전 재확인(menu_light·row_light)도 같은 값을 준다. 가짜 프레임은 카드 frame_size(1280x720)이고
latest()마다 지금 시각으로 찍혀 표본 나이가 sample_age를 넘지 않는다. 이 시험은 배선을 확인하는 것이라 그 값을 맞춰 준다."""
import contextlib
import copy
import io
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np

from agent.__main__ import main
from agent.contracts import Frame
from agent.perception.save_list import Row
from agent.runtime import session as sess
from agent.runtime.session import SessionOptions, run_session
from agent.spikes.input_watchdog import Watch
from agent.timeline.bus import TimelineBus
from agent.timeline.store import read_events
from agent.world.gamecard import GameCard

NAME, TIME = 'ManualSave-3', '2026-12-06 14:05'
ROW = Row(NAME, 95.0, (2026, 12, 6, 14, 5), 95.0, 0.52)
IMAGE = np.zeros((720, 1280, 3), dtype=np.uint8)      # 카드 save_load.frame_size(1280x720)와 같아야 사전 단계가 입력을 보낸다
ALLOWED_KEYS = {'mouse_left', 'down', 'escape'}


def fast_spec():
    """실제 카드의 save_load 절에서 대기만 줄인 값(시험이 실제 시간을 거의 안 쓰게)."""
    spec = GameCard.load(sess.QA_DIR / 'games' / 'cyberpunk2077' / 'gamecard.json').save_load()
    spec.update(stable_gap_ms=1, hover_wait_ms=1, settle_ms=0, poll_ms=1)
    return spec


class FakeGame:
    """가짜 게임: 입력 프로세스(가짜)가 받은 의도로 화면 상태가 정해진다.
    escape 뒤 또는 클릭 0회는 시작 상태, 클릭 1회는 load_list, 2회 이상은 loading."""

    def __init__(self, start, f8_after_clicks=None):
        self.start = start
        self.f8_after_clicks = f8_after_clicks
        self.intents = []
        self.stopped = False
        self.released = 0
        self.agent_runs = 0

    def count(self, key):
        return sum(1 for i in list(self.intents) if i.kind == 'tap' and i.key == key)

    @property
    def state(self):
        if self.count('escape'):
            return self.start
        clicks = self.count('mouse_left')
        return self.start if clicks == 0 else ('load_list' if clicks == 1 else 'loading')


class FakeInputClient:
    """InputClient 대역. 받은 의도를 game에 쌓는다. f8_after_clicks번째 클릭을 받으면 F8 래치(stop_latched 사건)를 건다."""
    game = None

    def __init__(self, target, emit=None, clock=None, stop_file=None):
        self._emit = emit
        self.hook_status = 'ok'

    def start(self):
        pass

    def wait_ready(self, timeout=10.0):
        return True

    def focus(self):
        return True

    def send(self, intent):
        g = self.game
        g.intents.append(intent)
        if g.f8_after_clicks is not None and g.count('mouse_left') >= g.f8_after_clicks and not g.stopped:
            g.stopped = True
            self._emit('input', 'stop_latched', {'source': 'f8'})
        return True

    def release_all(self):
        self.game.released += 1

    def stopped(self):
        return self.game.stopped

    def stats(self):
        return {'sent': len(self.game.intents)}

    def close(self):
        pass


class FakeCapture:
    """CaptureThread 대역. latest()를 부를 때마다 새 프레임을 준다(frames가 False면 영원히 None)."""
    frames = True

    def __init__(self, backend, clock=None, emit=None):
        self._clock = clock
        self._n = 0
        self.reissue = True

    def start(self):
        pass

    def stop(self):
        pass

    def stats(self):
        return {'frames': self._n, 'grabbed': self._n}

    def latest(self):
        if not self.frames:
            return None
        self._n += 1
        return Frame(self._n, self._clock(), IMAGE)


class FakeRecorder:
    def __init__(self, capture, out, clock=None, emit=None):
        pass

    def start(self):
        pass

    def stop(self):
        pass

    def stats(self):
        return {}


class FakeClassifier:
    def __init__(self, game):
        self.game = game

    def predict(self, image, signals):
        return self.game.state, 0.95

    def describe(self):
        return 'fake'


class FakeReader:
    """reader 대역(runtime/load_save_reader.SaveListReader와 같은 메서드). 메뉴 칸은 커서가 올라간 그 칸처럼 읽힌다:
    노란 비율 1.0, 노란 중심 y는 카드 entries[state].point의 y, 이웃 칸 노란 비율 0.0."""

    def __init__(self, found=True, spec=None, game=None):
        self.found = found
        self.spec = spec or {}
        self.game = game

    def _cell_y(self, state):
        entry = (self.spec.get('entries') or {}).get(state)
        return entry['point'][1] if entry else 0.5

    def menu(self, image, state):
        return 'LOAD GAME', 1.0, self._cell_y(state)

    def menu_neighbors(self, image, state):
        return 0.0

    def menu_light(self, image, state):
        return 1.0, self._cell_y(state), 0.0

    def title(self, image):      # 화면 제목은 load_list일 때만 보인다(loading 등에서는 안 보임: 성공 판정이 제목 사라짐을 요구한다)
        return 'LOAD GAME' if self.game is None or self.game.state == 'load_list' else ''

    def rows(self, image):
        return ([ROW], ROW) if self.found else ([], None)

    def row_light(self, image, y):
        return True

    def row_strip(self, image, y):          # 클릭 직전 줄 띠 비교 대역: 목록은 안 움직인다
        return 'strip'

    def row_diff(self, strip, image, y):
        return 0.0

    def row_neighbor_min(self, image, y):    # 띠 비교가 이웃 줄을 구분한다고 본다
        return 1.0

    def row_recheck(self, image, y, name, when):      # 클릭 직전 한 줄 OCR 재확인: 대상 그대로
        return True, {'name': name}

    def title_strip(self, image):
        return 'T'

    def title_diff(self, ref, image):         # 제목 영역은 load_list일 때만 그려져 있다
        if ref is None:
            return None
        return 0.0 if self.game is None or self.game.state == 'load_list' else 1.0


class FakeAgent:
    """Agent 대역. run이 불린 횟수를 세고 믿음 하나를 낸다: 기본은 gameplay, reaches_gameplay가 False면 loading에 머문다."""
    game = None
    reaches_gameplay = True

    def __init__(self, card, source, actuator, **kw):
        self._emit = kw['emit']
        self.forbidden_entered = False
        self.prior = None

    def run(self, stop, seconds):
        self.game.agent_runs += 1
        to = 'gameplay' if self.reaches_gameplay else 'loading'
        self._emit('agent', 'belief_change', {'from': 'unknown', 'to': to, 'state_class': to,
                                              'version': 1, 'confidence': 0.9})

    def report(self):
        return {'ticks': 0}


class SessionCase(unittest.TestCase):
    def run_fake(self, start='pause_menu', found=True, f8_after_clicks=None, frames=True, argv=None,
                 agent_reaches_gameplay=True, reader_cls=FakeReader, **opt):
        """run_session(argv가 있으면 CLI main)을 가짜로 돌린다. SimpleNamespace(summary, events, kinds, game, ...)를 돌려준다."""
        game = FakeGame(start, f8_after_clicks)
        spec = fast_spec()                                    # 패치 전에 진짜 카드에서 읽는다
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        make = lambda base, **attrs: type(base.__name__, (base,), attrs)       # noqa: E731
        with contextlib.ExitStack() as stack:
            enter = stack.enter_context
            enter(mock.patch.object(sess.cap, 'enable_dpi_awareness'))
            enter(mock.patch.object(sess.cap, 'CaptureThread', make(FakeCapture, frames=frames)))
            enter(mock.patch.object(sess, '_wait_window', return_value=1))
            enter(mock.patch.object(sess, '_open_game_process', return_value=None))
            enter(mock.patch.object(sess, '_make_backend', return_value=mock.MagicMock()))
            enter(mock.patch.object(sess, '_window_state', return_value='ok'))
            enter(mock.patch.object(sess, '_nudge_window'))
            enter(mock.patch.object(sess, '_strategy_runner', return_value=None))
            enter(mock.patch.object(sess, 'FrameRecorder', FakeRecorder))
            enter(mock.patch.object(sess, 'Agent', make(FakeAgent, game=game, reaches_gameplay=agent_reaches_gameplay)))
            enter(mock.patch.object(sess, 'LOAD_SAVE_FIRST_FRAME_S', 0.1))
            stage = enter(mock.patch.object(sess, '_load_save_stage', wraps=sess._load_save_stage))
            enter(mock.patch('agent.harness.input_client.InputClient', make(FakeInputClient, game=game)))
            bind = enter(mock.patch('agent.harness.winapi.bind'))
            win = enter(mock.patch('agent.harness.winapi.RealWinBackend'))
            enter(mock.patch('agent.perception.classifier.build_classifier', return_value=FakeClassifier(game)))
            build_reader = enter(mock.patch('agent.runtime.load_save_reader.build_reader',
                                            return_value=reader_cls(found, spec, game)))
            enter(mock.patch.object(GameCard, 'save_load', lambda self: copy.deepcopy(spec)))
            enter(mock.patch.dict(sys.modules, {'agent.report': None}))
            code = None
            if argv is None:
                summary = run_session(SessionOptions(game='cyberpunk2077', out=tmp.name, slm=False, perf=False,
                                                     input='os', **opt))
            else:
                with contextlib.redirect_stdout(io.StringIO()):
                    code = main(['run', '--game', 'cyberpunk2077', '--out', tmp.name, '--no-slm', '--no-perf',
                                 '--input', 'os', *argv])
                summary = json.loads((Path(tmp.name) / 'summary.json').read_text(encoding='utf-8'))
        events = read_events(str(Path(tmp.name) / 'timeline.jsonl'))
        return SimpleNamespace(summary=summary, events=events, kinds=[e['kind'] for e in events], game=game, code=code,
                               stage=stage, build_reader=build_reader, bind=bind, win=win)

    @staticmethod
    def load_save_intents(r):
        return [e for e in r.events if e['kind'] == 'intent' and e['data'].get('tag') == 'load_save']


class OffTest(SessionCase):
    def test_without_load_save_nothing_changes(self):
        r = self.run_fake()
        self.assertEqual(r.game.agent_runs, 1)
        self.assertEqual(r.summary['end_reason'], 'done')
        self.assertNotIn('load_save', r.summary)
        self.assertFalse({'load_save_step', 'load_save_end'} & set(r.kinds))
        self.assertEqual(self.load_save_intents(r), [])
        self.assertEqual(r.game.intents, [])
        r.stage.assert_not_called()                           # 사전 단계 코드 경로를 안 탄다
        r.build_reader.assert_not_called()
        self.assertEqual(r.summary['agent'], {'ticks': 0})

    def test_off_through_the_cli_exits_zero(self):
        r = self.run_fake(argv=[])
        self.assertEqual(r.code, 0)
        self.assertNotIn('load_save', r.summary)
        r.stage.assert_not_called()


class LoadedTest(SessionCase):
    def test_loaded_runs_the_agent_after_the_pre_stage_events(self):
        r = self.run_fake(load_save=NAME, load_save_time=TIME)
        self.assertEqual(r.game.agent_runs, 1)
        self.assertEqual(r.summary['end_reason'], 'done')
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('loaded', 'loading_seen'))
        self.assertEqual(block['counts'], {'mouse_left': 2, 'down': 0, 'point': 2, 'move': 4, 'escape': 0})
        self.assertEqual((block['name'], block['time'], block['when'], block['verify_only']),
                         (NAME, TIME, [2026, 12, 6, 14, 5], False))
        self.assertEqual(block['start_state'], 'pause_menu')
        self.assertEqual(block['matched']['name'], NAME)
        self.assertIsInstance(block['after'], int)            # load_save_end 뒤 첫 gameplay 확정까지 ms
        self.assertGreaterEqual(block['after'], 0)
        self.assertIs(block['reached_gameplay'], True)
        idx ={k: [i for i, e in enumerate(r.events) if e['kind'] == k]
               for k in ('load_save_step', 'load_save_end', 'belief_change', 'intent')}
        self.assertEqual(len(idx['load_save_end']), 1)
        steps = [r.events[i]['data'] for i in idx['load_save_step']]
        self.assertEqual(steps[0]['action'], 'begin')
        self.assertLess(idx['load_save_step'][0], idx['intent'][0])
        self.assertLess(idx['load_save_step'][-1], idx['load_save_end'][0])
        self.assertLess(idx['intent'][-1], idx['load_save_end'][0])
        self.assertLess(idx['load_save_end'][0], idx['belief_change'][0])     # 에이전트 사건은 사전 단계가 끝난 뒤
        end = r.events[idx['load_save_end'][0]]['data']
        self.assertEqual((end['result'], end['reason']), ('loaded', 'loading_seen'))

    def test_loaded_but_the_agent_never_confirms_gameplay_is_reached_gameplay_false(self):
        r = self.run_fake(load_save=NAME, load_save_time=TIME, agent_reaches_gameplay=False)
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('loaded', 'loading_seen'))
        self.assertEqual([e['data']['state_class'] for e in r.events if e['kind'] == 'belief_change'], ['loading'])
        self.assertIs(block['reached_gameplay'], False)
        self.assertIsNone(block['after'])
        self.assertEqual(r.summary['end_reason'], 'done')

    def test_reached_gameplay_exists_only_on_loaded(self):
        for r in (self.run_fake(start='gameplay', load_save=NAME, load_save_time=TIME),
                  self.run_fake(argv=['--load-save', NAME, '--load-save-time', TIME, '--load-save-verify-only'])):
            self.assertNotIn('reached_gameplay', r.summary['load_save'])

    def test_begin_event_detail_carries_the_watchdog_limits(self):
        """run_load_save(다른 worker가 고치는 runtime/load_save.py)가 낸 begin 사건 data.detail에 max_down(int)·verify_only(bool)가 있다.
        input_watchdog은 이 값만 믿고 한도를 정한다."""
        for opt, verify_only in (({}, False), ({'load_save_verify_only': True}, True)):
            with self.subTest(verify_only=verify_only):
                r = self.run_fake(load_save=NAME, load_save_time=TIME, **opt)
                begin = [e['data'] for e in r.events if e['kind'] == 'load_save_step' and e['data']['action'] == 'begin']
                self.assertEqual(len(begin), 1)
                detail = begin[0]['detail']
                self.assertIs(type(detail['max_down']), int)
                self.assertIs(detail['verify_only'], verify_only)

    def test_watchdog_accepts_the_real_pre_stage_timeline(self):
        """실제 사전 단계가 낸 사건 전부를 감시기에 먹여도 위반이 없다(한도는 begin detail에서 온다)."""
        for opt in ({}, {'load_save_verify_only': True}):
            with self.subTest(opt=opt):
                r = self.run_fake(load_save=NAME, load_save_time=TIME, **opt)
                watch = Watch()
                for event in r.events:
                    self.assertIsNone(watch.feed(event), event)
                self.assertTrue(watch.load_save_done)

    def test_pre_stage_emits_no_belief_change(self):
        r = self.run_fake(load_save=NAME, load_save_time=TIME)
        end = [i for i, e in enumerate(r.events) if e['kind'] == 'load_save_end'][0]
        self.assertEqual([e for e in r.events[:end] if e['kind'] == 'belief_change'], [])

    def test_every_intent_goes_through_the_input_client_and_stays_in_the_allowed_keys(self):
        r = self.run_fake(load_save=NAME, load_save_time=TIME)
        sent = r.game.intents                                  # 입력 프로세스(가짜)가 받은 것
        self.assertGreater(len(sent), 0)
        for i in sent:
            with self.subTest(intent=i):
                self.assertEqual(i.tag, 'load_save')
                self.assertTrue(i.kind in ('point', 'move') or (i.kind == 'tap' and i.key in ALLOWED_KEYS))
        self.assertEqual(len(self.load_save_intents(r)), len(sent))     # TrackingActuator가 모두 timeline에 남겼다
        self.assertEqual(r.win.return_value.mock_calls, [])    # 입력 backend를 직접 부르지 않았다
        r.bind.assert_called_once()

    def test_dry_input_is_off_for_the_real_run(self):
        r = self.run_fake(load_save=NAME, load_save_time=TIME)
        self.assertFalse(r.summary['load_save']['dry_input'])


class FailedTest(SessionCase):
    def test_start_state_not_allowed_fails_without_input_and_skips_the_agent(self):
        r = self.run_fake(start='gameplay', load_save=NAME, load_save_time=TIME)
        self.assertEqual(r.game.agent_runs, 0)
        self.assertEqual(r.game.intents, [])
        self.assertEqual(r.summary['end_reason'], 'load_save_failed')
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('failed', 'start_state_not_allowed'))
        self.assertEqual(sum(block['counts'].values()), 0)
        self.assertEqual(block['start_state'], 'gameplay')
        self.assertNotIn('after', block)
        self.assertIsNone(r.summary['agent'])
        self.assertIn('load_save_end', r.kinds)
        ends = [e for e in r.events if e['kind'] == 'session_end']
        self.assertEqual(ends[-1]['data']['reason'], 'load_save_failed')

    def test_row_not_found_stops_after_the_menu_click_with_no_escape(self):
        r = self.run_fake(found=False, load_save=NAME, load_save_time=TIME)
        self.assertEqual(r.game.agent_runs, 0)
        block = r.summary['load_save']
        # 카드 max_down 30(12-07): 가짜 게임 목록은 안 움직이므로 down 3번 뒤 scroll_stuck으로 멈춘다(대상 클릭·Esc 없음)
        self.assertEqual((block['result'], block['reason']), ('failed', 'scroll_stuck'))
        self.assertEqual(block['counts']['mouse_left'], 1)     # 메뉴 칸 클릭만
        self.assertEqual((block['counts']['escape'], block['counts']['down']), (0, 3))
        self.assertEqual(r.summary['end_reason'], 'load_save_failed')
        self.assertEqual(r.game.released, 1)                  # 입력을 보냈으니 실패 끝에서 release_all

    def test_failed_exits_one_through_the_cli(self):
        r = self.run_fake(start='gameplay', argv=['--load-save', NAME, '--load-save-time', TIME])
        self.assertEqual(r.code, 1)
        self.assertEqual(r.summary['end_reason'], 'load_save_failed')

    def test_no_frames_is_frame_stale(self):
        r = self.run_fake(frames=False, load_save=NAME, load_save_time=TIME)
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('failed', 'frame_stale'))
        self.assertEqual(r.game.intents, [])
        self.assertEqual(r.game.agent_runs, 0)


class MenuBlockedReader(FakeReader):
    """읽기(menu)는 칸을 확인하지만 클릭 직전 가벼운 재확인(menu_light)에서는 강조가 사라진 화면."""

    def menu_light(self, image, state):
        return 0.0, self._cell_y(state), 0.0


class RowBlockedReader(FakeReader):
    """행 읽기는 확인되지만 클릭 직전 재확인에서는 그 줄만 강조된 것이 아니고(row_light) 줄 띠도 보관한 것과 아주 다른(row_diff 1.0) 화면."""

    def row_light(self, image, y):
        return False

    def row_diff(self, strip, image, y):
        return 1.0


class BlockedBeforeClickTest(SessionCase):
    """클릭 직전 재확인(pre_click_mismatch)이 막은 실행은 summary.load_save에 blocked_before_click·blocked_click이 남는다.
    LoadSaveResult.blocked_click은 runtime/load_save.py(다른 worker)가 채우는 필드라 이 시험은 그 구현에 기댄다."""

    def test_menu_click_blocked(self):
        r = self.run_fake(reader_cls=MenuBlockedReader, load_save=NAME, load_save_time=TIME)
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('failed', 'pre_click_mismatch'))
        self.assertIs(block['blocked_before_click'], True)
        self.assertEqual(block['blocked_click'], 'menu')
        self.assertEqual(block['counts']['mouse_left'], 0)         # 클릭은 나가지 않았다
        self.assertEqual(r.game.count('mouse_left'), 0)
        self.assertEqual(r.summary['end_reason'], 'load_save_failed')
        self.assertEqual(r.game.agent_runs, 0)

    def test_row_click_blocked(self):
        r = self.run_fake(reader_cls=RowBlockedReader, load_save=NAME, load_save_time=TIME)
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('failed', 'pre_click_mismatch'))
        self.assertIs(block['blocked_before_click'], True)
        self.assertEqual(block['blocked_click'], 'row')
        self.assertEqual(block['counts']['mouse_left'], 1)         # 메뉴 칸 클릭만 나갔고 행 클릭은 막혔다
        self.assertEqual(r.game.count('mouse_left'), 1)

    def test_other_failures_and_success_have_neither_key(self):
        for r in (self.run_fake(load_save=NAME, load_save_time=TIME),                       # loaded
                  self.run_fake(start='gameplay', load_save=NAME, load_save_time=TIME),     # start_state_not_allowed
                  self.run_fake(found=False, load_save=NAME, load_save_time=TIME),          # row_not_found
                  self.run_fake(load_save=NAME, load_save_time=TIME, load_save_verify_only=True)):   # verified
            block = r.summary['load_save']
            self.assertNotIn('blocked_before_click', block, block['reason'])
            self.assertNotIn('blocked_click', block, block['reason'])

    def test_block_keys_follow_result_blocked_click(self):
        opt = SimpleNamespace(load_save_time=TIME, dry_input=False)
        req = SimpleNamespace(name=NAME, when=(2026, 12, 6, 14, 5), verify_only=False)

        def result(**extra):
            fields = dict(result='failed', reason='pre_click_mismatch', phase='p1', start_state='pause_menu', matched=None,
                          counts={}, read={}, elapsed_ms=1)
            fields.update(extra)
            return SimpleNamespace(**fields)

        for what in ('menu', 'row'):
            block = sess._load_save_block(opt, req, result(blocked_click=what), [], None)
            self.assertIs(block['blocked_before_click'], True)
            self.assertEqual(block['blocked_click'], what)
        for res in (result(blocked_click=None), result(),                                  # 필드가 없는 결과도 키 없음
                    result(result='loaded', reason='loading_seen', blocked_click=None),
                    result(result='stopped', reason='stop', blocked_click=None)):
            block = sess._load_save_block(opt, req, res, [], None)
            self.assertNotIn('blocked_before_click', block)
            self.assertNotIn('blocked_click', block)
        block = sess._load_save_block(opt, req, None, [], None)                           # 결과 없음(중단·예외)
        self.assertEqual(block['reason'], 'no_result')
        self.assertNotIn('blocked_click', block)


class StoppedTest(SessionCase):
    def test_f8_during_the_pre_stage_is_stopped(self):
        r = self.run_fake(f8_after_clicks=1, load_save=NAME, load_save_time=TIME)
        self.assertEqual(r.game.agent_runs, 0)
        block = r.summary['load_save']
        self.assertEqual(block['result'], 'stopped')
        self.assertIn(block['reason'], ('stop_latched', 'stop'))
        self.assertEqual(block['counts']['mouse_left'], 1)     # 래치 뒤로는 더 안 누른다
        self.assertEqual(r.summary['end_reason'], 'stopped')       # 사람 정지는 불러오기 실패와 섞지 않는다
        self.assertIn(block.get('watch_reason'), (None, 'stopped'))
        self.assertGreaterEqual(r.game.released, 1)
        self.assertIn('stop_latched', r.kinds)

    def test_stopped_exits_zero_through_the_cli(self):      # 기존 사람 정지(F8)와 같은 종료 코드
        r = self.run_fake(f8_after_clicks=1, argv=['--load-save', NAME, '--load-save-time', TIME])
        self.assertEqual(r.code, 0)


class VerifyOnlyTest(SessionCase):
    def test_verify_only_success_ends_without_the_agent_and_exits_zero(self):
        r = self.run_fake(argv=['--load-save', NAME, '--load-save-time', TIME, '--load-save-verify-only'])
        self.assertEqual(r.code, 0)
        self.assertEqual(r.game.agent_runs, 0)
        self.assertEqual(r.summary['end_reason'], 'load_save_verified')
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('verified', 'ok'))
        self.assertTrue(block['verify_only'])
        self.assertEqual(block['counts']['mouse_left'], 1)     # 메뉴 칸 클릭만, 행 클릭 없음
        self.assertEqual(block['counts']['escape'], 1)         # 성공 끝에서만 Esc 한 번
        self.assertEqual(block['matched']['name'], NAME)
        self.assertNotIn('after', block)
        self.assertIsNone(r.summary['agent'])

    def test_verify_only_failure_sends_no_escape_and_exits_one(self):
        r = self.run_fake(found=False, argv=['--load-save', NAME, '--load-save-time', TIME,
                                             '--load-save-verify-only'])
        self.assertEqual(r.code, 1)
        self.assertEqual(r.summary['end_reason'], 'load_save_failed')
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('failed', 'scroll_stuck'))    # 카드 max_down 30, 목록이 안 움직인다
        self.assertEqual(block['counts']['escape'], 0)
        self.assertEqual(r.game.agent_runs, 0)


class DryInputTest(SessionCase):
    def test_dry_input_checks_the_start_screen_and_entry_text_with_zero_intents(self):
        r = self.run_fake(dry_input=True, load_save=NAME, load_save_time=TIME)
        block = r.summary['load_save']
        self.assertEqual((block['result'], block['reason']), ('verified', 'dry_input'))
        self.assertTrue(block['dry_input'])
        self.assertEqual(sum(block['counts'].values()), 0)
        self.assertEqual(block['start_state'], 'pause_menu')
        self.assertEqual(block['read']['menu_text'], 'LOAD GAME')
        self.assertNotIn('intent', r.kinds)                   # 입력 의도 0
        self.assertEqual(r.game.intents, [])
        self.assertEqual(r.game.agent_runs, 0)
        self.assertEqual(r.summary['end_reason'], 'load_save_verified')

    def test_dry_input_with_a_bad_start_screen_fails(self):
        r = self.run_fake(start='gameplay', dry_input=True, load_save=NAME, load_save_time=TIME)
        self.assertEqual(r.summary['load_save']['reason'], 'start_state_not_allowed')
        self.assertEqual(r.summary['end_reason'], 'load_save_failed')
        self.assertNotIn('intent', r.kinds)


class SessionOptionsTest(SessionCase):
    def test_bad_request_ends_before_the_game_is_touched(self):
        for opt in ({'load_save': NAME}, {'load_save_time': TIME}, {'load_save_verify_only': True},
                    {'load_save': 'AutoSave-7', 'load_save_time': TIME},
                    {'load_save': NAME, 'load_save_time': 'tomorrow'}):
            with self.subTest(opt=opt):
                r = self.run_fake(**opt)
                self.assertTrue(r.summary['end_reason'].startswith('error: ValueError'), r.summary['end_reason'])
                self.assertEqual(r.game.agent_runs, 0)
                self.assertEqual(r.game.intents, [])
                self.assertNotIn('load_save', r.summary)
                r.stage.assert_not_called()


class SubscriptionClosedTest(unittest.TestCase):
    """사전 단계가 어떻게 끝나든(결과·예외·dry) 'load_save' 버스 구독은 닫힌다(버스에 구독 하나만 닫는 공개 경로가 없어 구독의 _close를 쓴다)."""

    def stage(self, side_effect, dry=False):
        bus = TimelineBus('t')
        subs, during = [], []
        real = bus.subscribe

        def spy(*a, **k):
            subs.append(real(*a, **k))
            return subs[-1]
        bus.subscribe = spy

        def inside(*a, **k):
            during.append(subs[0].closed if subs else None)          # 사전 단계가 도는 동안은 열려 있다
            if isinstance(side_effect, Exception):
                raise side_effect
            return side_effect
        capture = mock.MagicMock()
        capture.latest.return_value = Frame(1, 0, IMAGE)
        with mock.patch('agent.runtime.load_save.run_load_save', side_effect=inside), \
                mock.patch('agent.runtime.load_save_reader.dry_check', side_effect=inside):
            args = ({}, None, None)
            kw = dict(capture=capture, classifier=mock.MagicMock(), actuator=mock.MagicMock(), bus=bus,
                      emit=lambda *a: None, clock=lambda: 0, stop=threading.Event(), dry=dry, sleep=lambda s: None)
            if isinstance(side_effect, Exception):
                with self.assertRaises(type(side_effect)):
                    sess._load_save_stage(*args, **kw)
                out = None
            else:
                out = sess._load_save_stage(*args, **kw)
        return bus, subs, during, out

    def assert_closed(self, bus, subs, during):
        self.assertEqual([s.name for s in subs], ['load_save'])
        self.assertEqual(during, [False])
        self.assertTrue(subs[0].closed)
        bus.emit('input', 'stop_latched', {'source': 'f8'})          # 닫힌 뒤의 사건은 받지 않는다
        self.assertEqual(len(subs[0]), 0)

    def test_closed_after_a_result(self):
        for result in ('loaded', 'failed', 'stopped'):
            with self.subTest(result=result):
                bus, subs, during, out = self.stage(result)
                self.assertEqual(out, result)
                self.assert_closed(bus, subs, during)

    def test_closed_when_the_pre_stage_raises(self):
        bus, subs, during, _ = self.stage(RuntimeError('boom'))
        self.assert_closed(bus, subs, during)

    def test_dry_never_subscribes(self):
        bus, subs, during, out = self.stage('verified', dry=True)
        self.assertEqual((subs, out), ([], 'verified'))

    def test_open_subscription_would_collect_events(self):
        bus = TimelineBus('t')                                       # 대조: 안 닫으면 같은 사건을 쌓는다
        sub = bus.subscribe('load_save', maxsize=256, kinds=sess._LOAD_SAVE_INPUT_EVENTS)
        bus.emit('input', 'stop_latched', {'source': 'f8'})
        self.assertEqual(len(sub), 1)


class CliArgsTest(unittest.TestCase):
    def rejected(self, *argv, game='cyberpunk2077'):
        """parser.error(종료 코드 2)로 끝나고 세션은 시작하지 않는다. stderr 글을 돌려준다."""
        err = io.StringIO()
        with mock.patch('agent.runtime.session.run_session', side_effect=AssertionError('돌면 안 된다')) as session, \
                contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as caught:
                main(['run', '--game', game, *argv])
        session.assert_not_called()
        self.assertEqual(caught.exception.code, 2)
        return err.getvalue()

    def test_name_without_time_is_an_error(self):
        self.assertIn('--load-save', self.rejected('--load-save', NAME))

    def test_time_without_name_is_an_error(self):
        self.assertIn('--load-save', self.rejected('--load-save-time', TIME))

    def test_name_not_matching_the_card_pattern_is_an_error(self):
        for bad in ('AutoSave-7', 'ManualSave-', 'manualsave-3', 'ManualSave-3x'):
            with self.subTest(name=bad):
                self.assertIn('name_pattern', self.rejected('--load-save', bad, '--load-save-time', TIME))

    def test_card_without_a_save_load_clause_is_an_error(self):
        self.assertIn('save_load', self.rejected('--load-save', NAME, '--load-save-time', TIME, game='arena'))

    def test_verify_only_alone_is_an_error(self):
        self.assertIn('--load-save', self.rejected('--load-save-verify-only'))

    def test_unreadable_time_is_an_error(self):
        self.assertIn('시각', self.rejected('--load-save', NAME, '--load-save-time', 'tomorrow'))

    def accepted(self, end_reason, *argv):
        seen = {}

        def fake(opt):
            seen['opt'] = opt
            return {'session': 's', 'out': 'o', 'end_reason': end_reason, 'notes': [], 'events': 0, 'incidents': []}

        with mock.patch('agent.runtime.session.run_session', side_effect=fake), contextlib.redirect_stdout(io.StringIO()):
            code = main(['run', '--game', 'cyberpunk2077', *argv])
        return code, seen['opt']

    def test_valid_arguments_reach_the_options(self):
        code, opt = self.accepted('load_save_verified', '--load-save', NAME, '--load-save-time', TIME,
                                  '--load-save-verify-only')
        self.assertEqual((opt.load_save, opt.load_save_time, opt.load_save_verify_only), (NAME, TIME, True))
        self.assertEqual(code, 0)
        code, opt = self.accepted('load_save_failed', '--load-save', NAME, '--load-save-time', '12/6/26, 2:05 PM')
        self.assertEqual((opt.load_save_time, opt.load_save_verify_only), ('12/6/26, 2:05 PM', False))
        self.assertEqual(code, 1)

    def test_without_the_arguments_options_stay_off_and_old_exit_codes_hold(self):
        code, opt = self.accepted('done')
        self.assertEqual((opt.load_save, opt.load_save_time, opt.load_save_verify_only), (None, None, False))
        self.assertEqual(code, 0)
        for reason, want in (('stopped', 0), ('game_exit', 0), ('interrupted', 0), ('forbidden', 1), ('crash', 1)):
            with self.subTest(end_reason=reason):
                self.assertEqual(self.accepted(reason)[0], want)

    def test_existing_nav_arguments_still_work_alongside(self):
        code, opt = self.accepted('done', '--map-key', 'k', '--nav-out', 'out.json')
        self.assertEqual((opt.map_key, opt.nav_out, opt.load_save), ('k', 'out.json', None))


if __name__ == '__main__':
    unittest.main()
