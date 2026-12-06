"""세이브 불러오기 사전 단계(agent.runtime.load_save) 시험. 실게임·OCR·save_list 없이 가짜 관측·시계·actuator로 본다.

LoadSaveSteps는 Obs를 직접 만들어 넣고(Row 대신 같은 속성의 FakeRow), run_load_save는 입력에 반응하는 가짜 게임(FakeGame)으로 돈다.
"""
import copy
import random
import unittest
from dataclasses import dataclass
from typing import Optional

import numpy as np

from agent.contracts import Frame, Intent
from agent.perception.ocr import Word
from agent.runtime.load_save import (ABORT_EVENTS, ALLOWED_KEYS, DEFAULT_LIMITS_MS, GuardedActuator,
                                     LoadSaveRequest, LoadSaveResult, LoadSaveSteps, Obs, ProgramError,
                                     frame_size_ok, run_load_save)
from agent.runtime.load_save_reader import SaveListReader

WHEN = (2026, 12, 4, 12, 22)
NAME = 'ManualSave-3'
REQ = LoadSaveRequest(NAME, WHEN)
VERIFY = LoadSaveRequest(NAME, WHEN, verify_only=True)
FORBIDDEN_KEYS = ('x', '3', '9', '0', 'enter', 'f5', 'g', 'p', 's', 'c', 'q', 'ctrl', 'space', 'w', 'up')
EVENT_NAMES = sorted(ABORT_EVENTS)


@dataclass(frozen=True)
class FakeRow:
    name: str
    name_conf: float
    when: Optional[tuple]
    time_conf: float
    y: float


def row(name=NAME, when=WHEN, y=0.40, nc=95.0, tc=95.0):
    return FakeRow(name, nc, when, tc, y)


TARGET = row()
OTHERS = [row('AutoSave-7', (2026, 12, 4, 12, 16), 0.25), row('AutoSave-6', (2026, 12, 4, 12, 11), 0.55),
          row('QuickSave-1', (2026, 12, 4, 11, 50), 0.65)]


def screen_with():
    return OTHERS + [TARGET]


def screen_without():
    return list(OTHERS)


BASE_SPEC = {
    'start_states': ['pause_menu', 'main_menu'],
    'start_min_conf': 0.9, 'start_stable_reads': 3,
    'entries': {
        'pause_menu': {'point': [0.13, 0.515], 'rect': [0.1, 0.49, 0.3, 0.54], 'text': 'load game',
                       'neighbors': ['save game']},
        'main_menu': {'point': [0.13, 0.506], 'rect': [0.1, 0.48, 0.3, 0.53], 'text': 'load game',
                      'neighbors': ['new game']},
    },
    'neighbor_rects': {'pause_menu': [[0.1, 0.43, 0.3, 0.48], [0.1, 0.55, 0.3, 0.6]],
                       'main_menu': [[0.1, 0.42, 0.3, 0.47], [0.1, 0.54, 0.3, 0.59]]},
    'entry_y_tol': 0.006,
    'row_diff_max': 0.01,
    'title_diff_min': 0.05,
    'frame_size': {'w': 1280, 'h': 720, 'tol': 0.03},
    'highlight': {'hsv_lo': [80, 80, 80], 'hsv_hi': [100, 255, 255], 'min_frac': 0.04, 'margin': 0.5},
    'menu_highlight': {'hsv_lo': [15, 120, 150], 'hsv_hi': [40, 255, 255], 'min_frac': 0.08},
    'title': {'rect': [0.1, 0.05, 0.4, 0.12], 'text': 'load game', 'forbid': ['save']},
    'list': {'rect': [0.05, 0.2, 0.95, 0.9], 'row_h': 0.102, 'click_x': 0.5, 'neutral_point': [0.06, 0.5]},
    'stable_reads': 3, 'stable_gap_ms': 100, 'y_tol': 0.006, 'min_conf': 80,
    'max_down': 0,
    'keys': ['mouse_left', 'down', 'escape'],
    'max_mouse_left': 2, 'max_escape': 1,
    'limits_ms': dict(DEFAULT_LIMITS_MS),
    'after_click_states': ['loading', 'press_continue'],
    'after_click_reads': 3,
}


def make_spec(**over):
    spec = copy.deepcopy(BASE_SPEC)
    spec.update(over)
    return spec


# ---------------------------------------------------------------- 단계 기계 구동기

def coop(steps, run):
    """지금 단계가 바라는 대로 협조하는 관측 인자."""
    ph = steps.phase
    if ph == 'p0':
        return {'state': run.start}
    if ph == 'p1':
        return {'state': steps.start_state, 'menu_text': 'LOAD GAME', 'menu_hl': 0.2,
                'menu_hl_y': BASE_SPEC['entries'][steps.start_state]['point'][1], 'menu_nb_hl': 0.0}
    if ph == 'p2':
        return {'state': 'load_list', 'title': 'LOAD GAME'}
    if ph in ('p3', 'p4'):
        return {'state': 'load_list', 'title': 'LOAD GAME', 'rows': screen_with(),
                'row_hl': TARGET if ph == 'p4' else None}
    if ph == 'p5':
        return {'state': 'loading', 'title': '', 'title_diff': 1.0}        # 불러오기 목록 제목이 더는 안 보이고 제목 영역도 크게 변했다
    return {'state': steps.start_state}          # verify_escape


def script_with(**per_phase):
    """협조 관측에 단계별 덮어쓰기(dict 또는 callable(steps, run, kw)->kw)를 얹는다."""
    def script(steps, run):
        kw = coop(steps, run)
        o = per_phase.get(steps.phase)
        if callable(o):
            return o(steps, run, kw)
        return {**kw, **o} if o else kw
    return script


class Run:
    def __init__(self, spec=None, req=REQ, script=coop, step_ms=150, start='pause_menu'):
        self.spec = spec or make_spec()
        self.req = req
        self.t0 = 10_000
        self.t = self.t0
        self.steps = LoadSaveSteps(self.spec, req, self.t0)
        self.script = script
        self.step_ms = step_ms
        self.start = start
        self.intents = []
        self.result: Optional[LoadSaveResult] = None
        self.n = 0

    def tick(self, dt=None, **override):
        self.t += self.step_ms if dt is None else dt
        self.n += 1
        kw = {'state_conf': 0.97, 'frame_age_ms': 0.0, 'events': [], 'frame_wh': (1280, 720), 'read_age_ms': 0.0,
              **self.script(self.steps, self), **override}
        intents, res = self.steps.step(Obs(t_ms=self.t, **kw))
        self.intents.extend(intents)
        self.result = res
        return intents, res

    def run(self, n=600):
        while self.result is None and self.n < n:
            self.tick()
        return self.result

    def until_phase(self, phase, n=600):
        while self.steps.phase != phase and self.result is None and n > 0:
            self.tick()
            n -= 1

    def kinds(self):
        return [i['kind'] for i in self.intents]

    def keys(self):
        return [i['key'] for i in self.intents if i['kind'] == 'key']

    def n_kind(self, kind):
        return self.kinds().count(kind)


def pressed(run):
    """입력(wait 제외)이 하나라도 나갔는가."""
    return any(k != 'wait' for k in run.kinds())


class NormalPathTest(unittest.TestCase):
    def test_pause_menu_path_order_counts_and_result(self):
        r = Run()
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('loaded', 'loading_seen', 'p5'))
        self.assertEqual(r.intents, [
            {'kind': 'point', 'x': 0.13, 'y': 0.515}, {'kind': 'move', 'dx': 1, 'dy': 0},
            {'kind': 'move', 'dx': -1, 'dy': 0}, {'kind': 'wait', 'ms': 400}, {'kind': 'mouse_left', 'ms': 80},
            {'kind': 'point', 'x': 0.5, 'y': 0.40}, {'kind': 'move', 'dx': 1, 'dy': 0},
            {'kind': 'move', 'dx': -1, 'dy': 0}, {'kind': 'wait', 'ms': 400}, {'kind': 'mouse_left', 'ms': 80}])
        self.assertEqual(res.counts, {'mouse_left': 2, 'down': 0, 'point': 2, 'move': 4, 'escape': 0})
        self.assertEqual(res.start_state, 'pause_menu')
        self.assertEqual(res.matched, {'name': NAME, 'when': list(WHEN), 'conf': 95.0, 'y': 0.40})
        self.assertEqual(res.read['title'], '')                 # P5에서 마지막으로 읽은 제목: 목록 제목이 안 보인다
        self.assertEqual(res.read['after_states'][-3:], [['loading', False]] * 3)
        self.assertGreater(res.elapsed_ms, 0)

    def test_main_menu_uses_its_own_entry_point(self):
        r = Run(start='main_menu')
        res = r.run()
        self.assertEqual(res.result, 'loaded')
        self.assertEqual(res.start_state, 'main_menu')
        self.assertEqual((r.intents[0]['x'], r.intents[0]['y']), (0.13, 0.506))

    def test_press_continue_also_counts_as_loaded(self):
        def after(steps, run, kw):
            run.p5 = getattr(run, 'p5', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'state': 'loading' if run.p5 <= 1 else 'press_continue'}
        res = Run(script=script_with(p5=after)).run()
        self.assertEqual(res.result, 'loaded')

    def test_no_input_before_third_start_read_and_none_before_fresh_frames(self):
        r = Run()
        r.tick()
        r.tick()
        self.assertFalse(r.intents)
        r.tick()
        self.assertEqual(r.kinds()[0], 'point')

    def test_start_state_must_be_stable_across_changes(self):
        states = iter(['pause_menu', 'pause_menu', 'main_menu', 'main_menu', 'main_menu'])

        def p0(steps, run, kw):
            return {**kw, 'state': next(states)}
        r = Run(script=script_with(p0=p0))
        for _ in range(5):
            r.tick()
        self.assertEqual((r.intents[0]['x'], r.intents[0]['y']), (0.13, 0.506))
        self.assertEqual(r.steps.start_state, 'main_menu')

    def test_every_intent_is_tagless_dict_in_closed_set(self):
        r = Run()
        r.run()
        for i in r.intents:
            self.assertIn(i['kind'], ('point', 'move', 'wait', 'mouse_left', 'key'))
            if i['kind'] == 'key':
                self.assertIn(i['key'], ('down', 'escape'))


class StartStateTest(unittest.TestCase):
    def test_disallowed_start_state_sends_nothing(self):
        for st in ('gameplay', 'unknown', 'load_list', 'quit_confirm', 'death', 'hub_menu', 'dialogue', 'loading'):
            with self.subTest(state=st):
                r = Run(start=st)
                res = r.run()
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'start_state_not_allowed', 'p0'))
                self.assertEqual(r.intents, [])
                self.assertEqual(res.counts, {'mouse_left': 0, 'down': 0, 'point': 0, 'move': 0, 'escape': 0})
                self.assertEqual(res.start_state, st)

    def test_low_confidence_start_never_sends_and_times_out(self):
        r = Run(script=script_with(p0={'state_conf': 0.5}))
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'start_state_unstable', 'p0'))
        self.assertEqual(r.intents, [])


class MenuEntryTest(unittest.TestCase):
    def _failed(self, **p1):
        r = Run(script=script_with(p1=p1))
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'menu_entry_not_confirmed', 'p1'))
        self.assertEqual(r.n_kind('mouse_left'), 0)            # 클릭 0
        self.assertEqual(r.n_kind('point'), 2)                 # 재시도는 한 번
        self.assertEqual(r.n_kind('move'), 4)
        self.assertEqual(res.counts['escape'], 0)
        return res

    def test_wrong_text_retries_once_then_fails(self):
        res = self._failed(menu_text='SAVE GAME')
        self.assertEqual(res.read['menu_text'], 'SAVE GAME')

    def test_no_highlight_fails(self):
        self._failed(menu_hl=None)                             # 강조를 못 쟀으면 칸을 확인하지 못한 것이다
        self._failed(menu_hl=0.0)

    def test_highlight_threshold_is_the_menu_highlight_min_frac(self):
        # 경계: menu_highlight.min_frac(0.08) 이상이면 통과, 바로 아래면 실패. 행 강조 highlight.min_frac(0.04)와는 별개다
        self._failed(menu_hl=0.0799)
        res = Run(script=script_with(p1={'menu_hl': 0.08})).run()
        self.assertEqual(res.result, 'loaded')
        spec = make_spec(menu_highlight={**BASE_SPEC['menu_highlight'], 'min_frac': 0.5})
        res = Run(spec=spec, script=script_with(p1={'menu_hl': 0.3})).run()
        self.assertEqual((res.result, res.reason), ('failed', 'menu_entry_not_confirmed'))
        spec = make_spec(highlight={**BASE_SPEC['highlight'], 'min_frac': 0.5})     # 행 강조 기준은 메뉴 칸에 영향이 없다
        self.assertEqual(Run(spec=spec, script=script_with(p1={'menu_hl': 0.1})).run().result, 'loaded')

    def test_spec_without_menu_highlight_fails_before_any_input(self):
        for spec in ({k: v for k, v in make_spec().items() if k != 'menu_highlight'},
                     make_spec(menu_highlight=None), make_spec(menu_highlight={})):
            with self.subTest(menu_highlight=spec.get('menu_highlight', 'absent')):
                r = Run(spec=spec)
                res = r.run()
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'no_menu_highlight_spec', 'p0'))
                self.assertEqual(r.intents, [])
                self.assertEqual(sum(res.counts.values()), 0)

    def test_missing_text_fails(self):
        self._failed(menu_text=None)

    def test_text_that_also_contains_the_neighbor_fails(self):
        self._failed(menu_text='LOAD GAME SAVE GAME')

    def test_first_attempt_failure_then_second_passes_clicks(self):
        seen = []

        def p1(steps, run, kw):
            if steps.wants(run.t):
                seen.append(run.t)
            return {**kw, 'menu_text': 'SAVE GAME'} if len(seen) <= 1 else kw
        r = Run(script=script_with(p1=p1))
        res = r.run()
        self.assertEqual(res.result, 'loaded')
        self.assertEqual(r.n_kind('point'), 3)                 # 칸 2회(재시도 1) + 행 1회
        self.assertEqual(res.counts['mouse_left'], 2)

    def test_state_change_during_hover_aborts(self):
        r = Run(script=script_with(p1={'state': 'quit_confirm'}))
        res = r.run()
        self.assertEqual((res.result, res.reason), ('failed', 'unexpected_state'))
        self.assertEqual(r.n_kind('mouse_left'), 0)


class TitleTest(unittest.TestCase):
    def _case(self, phase, title):
        r = Run(script=script_with(**{phase: {'title': title}}))
        res = r.run()
        self.assertEqual((res.result, res.reason), ('failed', 'title_mismatch'), (phase, title))
        return r, res

    def test_title_not_load_game_aborts_after_menu_click(self):
        for title in ('SAVE GAME', None, 'LOAD GAME SAVE', 'SETTINGS', ''):
            with self.subTest(title=title):
                r, res = self._case('p2', title)
                self.assertEqual(res.counts['mouse_left'], 1)   # 칸 클릭만, 행 클릭 없음
                self.assertEqual(res.counts['escape'], 0)

    def test_title_mismatch_later_aborts_too(self):
        for phase in ('p3', 'p4'):
            r, res = self._case(phase, 'SAVE GAME')
            self.assertEqual(res.counts['mouse_left'], 1)

    def test_ocr_noise_in_title_is_tolerated_once_it_is_still_load_game(self):
        res = Run(script=script_with(p2={'title': 'L0AD GAME'}, p3={'title': 'L0AD GAME'},
                                     p4={'title': 'L0AD GAME'})).run()
        self.assertEqual(res.result, 'loaded')


class RowFindTest(unittest.TestCase):
    def test_row_missing_sends_no_click_and_no_escape(self):
        for rows in (screen_without(), [], [row(when=(2026, 12, 4, 12, 23))], [row(name='ManualSave-31')]):
            with self.subTest(rows=len(rows)):
                r = Run(script=script_with(p3={'rows': rows}))
                res = r.run()
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_not_found', 'p3'))
                self.assertEqual(res.counts, {'mouse_left': 1, 'down': 0, 'point': 1, 'move': 2, 'escape': 0})
                self.assertEqual(r.n_kind('key'), 0)

    def test_unreadable_alternating_rows_time_out_without_click(self):
        def flip(steps, run, kw):
            run.flip = getattr(run, 'flip', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'rows': screen_with() if run.flip % 2 else screen_without()}
        r = Run(script=script_with(p3=flip))
        res = r.run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_unstable', 'p3'))
        self.assertEqual(res.counts['mouse_left'], 1)
        self.assertEqual(r.n_kind('key'), 0)

    def test_y_jitter_never_stabilises(self):
        def jitter(steps, run, kw):
            run.j = getattr(run, 'j', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'rows': [row(y=0.40 if run.j % 2 else 0.45)]}
        res = Run(script=script_with(p3=jitter)).run(n=1000)
        self.assertEqual((res.reason, res.phase), ('row_unstable', 'p3'))
        self.assertEqual(res.counts['mouse_left'], 1)

    def test_slowly_drifting_y_is_not_stable(self):
        # 표본마다 0.004씩 밀린다: 직전 표본과는 y_tol(0.006) 안이지만 안정 구간 첫 표본과는 세 번째에서 벗어난다
        def drift(steps, run, kw):
            run.d = getattr(run, 'd', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'rows': [row(y=0.40 + 0.004 * run.d)]}
        r = Run(script=script_with(p3=drift))
        res = r.run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_unstable', 'p3'))
        self.assertEqual(res.counts['mouse_left'], 1)
        self.assertEqual(r.n_kind('key'), 0)

    def test_rows_none_times_out(self):
        res = Run(script=script_with(p3={'rows': None})).run(n=1000)
        self.assertEqual((res.result, res.reason), ('failed', 'row_unstable'))
        self.assertEqual(res.counts['mouse_left'], 1)

    def test_ambiguous_fails_without_click(self):
        r = Run(script=script_with(p3={'rows': [TARGET, row(y=0.55)]}))
        res = r.run()
        self.assertEqual((res.result, res.reason), ('failed', 'row_ambiguous'))
        self.assertEqual(res.counts['mouse_left'], 1)

    def test_low_confidence_fails_without_click(self):
        for kw in ({'nc': 50.0}, {'tc': 79.0}):
            with self.subTest(kw=kw):
                r = Run(script=script_with(p3={'rows': [row(**kw)]}))
                res = r.run()
                self.assertEqual((res.result, res.reason), ('failed', 'row_low_conf'))
                self.assertEqual(res.counts['mouse_left'], 1)

    def test_name_match_is_exact_not_fuzzy(self):
        rows = [row(name='ManualSave-8')]           # 편집 거리 1이어도 다른 이름
        res = Run(script=script_with(p3={'rows': rows})).run()
        self.assertEqual(res.reason, 'row_not_found')

    def test_name_compare_ignores_case_and_spaces(self):
        res = Run(script=script_with(p3={'rows': [row(name='manual save-3')], 'row_hl': None},
                                     p4={'rows': [row(name='manual save-3')],
                                         'row_hl': row(name='MANUALSAVE-3')})).run()
        self.assertEqual(res.result, 'loaded')

    def test_row_not_highlighted_retries_once_then_fails_without_click(self):
        r = Run(script=script_with(p4={'row_hl': OTHERS[0]}))
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_not_highlighted', 'p4'))
        self.assertEqual(res.counts['mouse_left'], 1)
        self.assertEqual(res.counts['point'], 3)       # 칸 1 + 행 2(재시도 1)
        self.assertEqual(res.counts['escape'], 0)

    def test_no_highlight_at_all_fails_without_click(self):
        res = Run(script=script_with(p4={'row_hl': None})).run()
        self.assertEqual(res.reason, 'row_not_highlighted')
        self.assertEqual(res.counts['mouse_left'], 1)

    def test_row_moved_under_the_cursor_is_not_clicked(self):
        res = Run(script=script_with(p4={'rows': [row(y=0.55)]})).run()
        self.assertEqual(res.reason, 'row_not_highlighted')
        self.assertEqual(res.counts['mouse_left'], 1)

    def test_state_leaving_list_before_row_click_aborts(self):
        for st in ('quit_confirm', 'unknown', 'gameplay', 'loading'):
            with self.subTest(state=st):
                res = Run(script=script_with(p3={'state': st})).run()
                self.assertEqual((res.result, res.reason), ('failed', 'unexpected_state'))
                self.assertEqual(res.counts['mouse_left'], 1)


class AfterClickTest(unittest.TestCase):
    def test_still_load_list_fails_without_second_click(self):
        r = Run(script=script_with(p5={'state': 'load_list', 'title': 'LOAD GAME'}))
        res = r.run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'load_not_started', 'p5'))
        self.assertEqual(r.n_kind('mouse_left'), 2)            # 칸 1 + 행 1, 더 없음
        self.assertEqual(res.counts['mouse_left'], 2)

    def test_other_screen_after_click_aborts(self):
        for st in ('quit_confirm', 'pause_menu', 'unknown', 'gameplay', 'death'):
            with self.subTest(state=st):
                res = Run(script=script_with(p5={'state': st})).run()
                self.assertEqual((res.result, res.reason), ('failed', 'unexpected_state'))
                self.assertEqual(res.counts['mouse_left'], 2)

    def test_load_list_reentry_after_loading_aborts(self):
        def seq(steps, run, kw):
            run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
            if run.q == 1:
                return {**kw, 'state': 'loading'}
            return {**kw, 'state': 'load_list', 'title': 'LOAD GAME'}
        res = Run(script=script_with(p5=seq)).run()
        self.assertEqual((res.result, res.reason), ('failed', 'load_list_reentry'))

    def test_one_loading_read_is_not_enough(self):
        def seq(steps, run, kw):
            run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'state': 'loading' if run.q == 1 else 'unknown'}
        res = Run(script=script_with(p5=seq)).run()
        self.assertEqual((res.result, res.reason), ('failed', 'unexpected_state'))

    # ---- 성공 판정 강화: loading으로 보여도 불러오기 목록 제목이 보이면(어두운 확인 창) 성공이 아니다

    def test_loading_with_the_load_list_title_still_visible_is_never_success_and_sends_nothing(self):
        r = Run(script=script_with(p5={'state': 'loading', 'title': 'LOAD GAME'}))
        res = r.run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'confirm_dialog_suspected', 'p5'))
        self.assertEqual(r.n_kind('mouse_left'), 2)            # 칸 1 + 행 1, 확인 창에 아무것도 안 누른다
        self.assertEqual(r.n_kind('key'), 0)
        self.assertEqual(res.counts['escape'], 0)
        self.assertEqual(res.read['after_states'][-1], ['loading', True])

    def test_after_state_with_unread_title_is_not_counted(self):
        res = Run(script=script_with(p5={'state': 'loading', 'title': None})).run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'load_not_started', 'p5'))

    # ---- U3c: '제목 안 보임'은 OCR 빈 문자열이 아니라 화면 근거(제목 영역이 마지막 load_list 프레임에서 title_diff_min 이상 변함)로 센다

    def test_empty_ocr_with_an_unchanged_title_region_is_never_success(self):
        r = Run(script=script_with(p5={'state': 'loading', 'title': '', 'title_diff': 0.0}))
        res = r.run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'confirm_dialog_suspected', 'p5'))
        self.assertEqual(r.n_kind('mouse_left'), 2)            # 아무것도 더 누르지 않는다
        self.assertEqual(r.n_kind('key'), 0)
        self.assertEqual(res.read['title_diff'], 0.0)

    def test_ocr_not_reading_load_game_with_a_greatly_changed_title_region_counts(self):
        for title in ('', 'LOADING', 'xq'):
            with self.subTest(title=title):
                res = Run(script=script_with(p5={'state': 'loading', 'title': title, 'title_diff': 0.4})).run()
                self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))

    def test_ocr_reading_load_game_means_visible_even_if_the_region_changed(self):
        r = Run(script=script_with(p5={'state': 'loading', 'title': 'LOAD GAME', 'title_diff': 0.9}))
        res = r.run(n=1000)
        self.assertEqual((res.result, res.reason), ('failed', 'confirm_dialog_suspected'))
        self.assertEqual(r.n_kind('mouse_left'), 2)

    def test_unmeasured_title_region_is_unknown_so_it_never_counts(self):
        res = Run(script=script_with(p5={'state': 'loading', 'title': '', 'title_diff': None})).run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'load_not_started', 'p5'))   # 확인 창 의심이 아니라 모름

    def test_title_diff_threshold_is_inclusive_and_comes_from_the_spec(self):
        for diff, want in ((0.05, 'loaded'), (0.0499, 'failed')):
            with self.subTest(diff=diff):
                res = Run(script=script_with(p5={'title_diff': diff})).run(n=1000)
                self.assertEqual(res.result, want)
        spec = make_spec(title_diff_min=0.2)
        self.assertEqual(Run(spec=spec, script=script_with(p5={'title_diff': 0.1})).run(n=1000).result, 'failed')
        self.assertEqual(Run(spec=spec, script=script_with(p5={'title_diff': 0.2})).run().result, 'loaded')

    def test_an_unknown_sample_restarts_the_consecutive_count(self):
        # 읽기 실패(제목 None)와 영역 차이를 못 잰 표본은 세지 않고 연속도 끊는다: 확정·모름·확정·모름·확정은 3연속이 아니다
        def seq(steps, run, kw):
            run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
            if run.q == 2:
                return {**kw, 'title': None}
            if run.q == 4:
                return {**kw, 'title_diff': None}
            return kw
        r = Run(script=script_with(p5=seq))
        res = r.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertEqual(r.q, 7)                               # 1(ok) 2(모름: 처음부터) 3(ok) 4(모름: 처음부터) 5 6 7(연속 3)
        self.assertEqual(res.read['after_states'][-1], ['loading', False])

    def test_confirmed_and_unknown_samples_alternating_never_succeed(self):
        for unknown in ({'title': None}, {'title_diff': None}):
            with self.subTest(unknown=unknown):
                def seq(steps, run, kw, unknown=unknown):
                    run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
                    return {**kw, **unknown} if run.q % 2 == 0 else kw
                r = Run(script=script_with(p5=seq))
                res = r.run(n=1000)
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'load_not_started', 'p5'))
                self.assertEqual(r.n_kind('mouse_left'), 2)     # 모름이 이어져도 아무것도 더 누르지 않는다

    def test_unknown_samples_never_turn_into_success_and_end_with_load_not_started(self):
        res = Run(script=script_with(p5={'title': None})).run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'load_not_started', 'p5'))
        res = Run(script=script_with(p5={'title_diff': None})).run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'load_not_started', 'p5'))

    def test_an_unchanged_region_sample_restarts_the_count(self):
        def seq(steps, run, kw):
            run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'title_diff': 0.0 if run.q == 2 else 1.0}
        r = Run(script=script_with(p5=seq))
        self.assertEqual(r.run().result, 'loaded')
        self.assertEqual(r.q, 5)                               # 1(ok) 2(영역 그대로: 처음부터) 3 4 5

    def test_the_last_confirmed_load_list_frames_title_strip_is_kept_as_the_reference(self):
        def strips(steps, run, kw):
            return {**kw, 'title_strip': f'ref{run.n}'}
        r = Run(script=script_with(p3=strips, p4=strips))
        r.until_phase('p5')
        self.assertEqual(r.steps.title_ref, f'ref{r.n}')       # P4 확정 프레임(마지막 load_list 확정)의 것
        self.assertIsNone(Run().steps.title_ref)

    def test_spec_without_title_diff_min_fails_before_any_input(self):
        spec = {k: v for k, v in make_spec().items() if k != 'title_diff_min'}
        r = Run(spec=spec)
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'no_title_diff_spec', 'p0'))
        self.assertEqual(r.intents, [])

    def test_a_visible_title_in_between_restarts_the_consecutive_count(self):
        def seq(steps, run, kw):
            run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'state': 'loading', 'title': 'LOAD GAME' if run.q == 2 else ''}
        r = Run(script=script_with(p5=seq))
        res = r.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertEqual(r.q, 5)                               # 1(ok) 2(제목 보임: 처음부터) 3 4 5(연속 3)

    def test_after_click_reads_come_from_the_spec_and_default_to_three(self):
        def count(steps, run, kw):
            run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
            return kw
        for spec, want in ((make_spec(after_click_reads=5), 5), (make_spec(after_click_reads=2), 2),
                           ({k: v for k, v in make_spec().items() if k != 'after_click_reads'}, 3)):
            with self.subTest(want=want):
                r = Run(spec=spec, script=script_with(p5=count))
                res = r.run()
                self.assertEqual(res.result, 'loaded')
                self.assertEqual(r.q, want)

    def test_press_continue_with_hidden_title_counts_like_loading(self):
        res = Run(script=script_with(p5={'state': 'press_continue', 'title': ''})).run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))

    def test_reentry_after_a_counted_loading_sample_still_fails(self):
        def seq(steps, run, kw):
            run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
            if run.q <= 2:
                return {**kw, 'state': 'loading', 'title': ''}
            return {**kw, 'state': 'load_list', 'title': 'LOAD GAME'}
        res = Run(script=script_with(p5=seq)).run()
        self.assertEqual((res.result, res.reason), ('failed', 'load_list_reentry'))


class SampleAgeTest(unittest.TestCase):
    """읽기(OCR)가 끝난 시각 기준 표본 나이가 limits_ms.sample_age를 넘으면 그 표본은 안정 표본으로 세지 않는다."""

    def test_default_limit_is_500_ms(self):
        self.assertEqual(DEFAULT_LIMITS_MS['sample_age'], 500)

    def test_stale_samples_in_p1_never_confirm_the_entry_and_no_click_goes_out(self):
        r = Run(script=script_with(p1={'read_age_ms': 600.0}))
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'phase_timeout', 'p1'))
        self.assertEqual(r.n_kind('mouse_left'), 0)
        self.assertGreaterEqual(res.read['stale_samples'], 1)

    def test_age_at_the_limit_counts_and_just_above_does_not(self):
        self.assertEqual(Run(script=script_with(p1={'read_age_ms': 500.0})).run().result, 'loaded')
        res = Run(script=script_with(p1={'read_age_ms': 500.1})).run()
        self.assertEqual((res.result, res.reason), ('failed', 'phase_timeout'))

    def test_limit_comes_from_the_spec(self):
        spec = make_spec(limits_ms={**DEFAULT_LIMITS_MS, 'sample_age': 1000})
        self.assertEqual(Run(spec=spec, script=script_with(p1={'read_age_ms': 900.0})).run().result, 'loaded')
        spec = make_spec(limits_ms={**DEFAULT_LIMITS_MS, 'sample_age': 100})
        res = Run(spec=spec, script=script_with(p1={'read_age_ms': 150.0})).run()
        self.assertEqual(res.reason, 'phase_timeout')

    def test_alternating_stale_and_good_samples_never_reach_two_in_a_row(self):
        # stale 표본은 연속 카운트를 0으로 되돌린다: 빠른 표본이 사이사이 있어도 '연속 2장'이 안 된다
        def mixed(steps, run, kw):
            return {**kw, 'read_age_ms': 900.0 if run.n % 2 else 0.0}
        r = Run(script=script_with(p1=mixed))
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'phase_timeout', 'p1'))
        self.assertEqual(r.n_kind('mouse_left'), 0)

    @staticmethod
    def _stale_second_sample(phase):
        """그 단계의 두 번째 표본만 stale인 스크립트. 표본 수는 run.q로 센다(stale도 표본 후보라 센다)."""
        def script(steps, run, kw):
            run.q = getattr(run, 'q', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'read_age_ms': 900.0 if run.q == 2 else 0.0}
        return script_with(**{phase: script})

    def test_a_stale_sample_restarts_the_menu_confirmation_count_p1(self):
        r = Run(script=self._stale_second_sample('p1'))
        res = r.run()
        self.assertEqual(res.result, 'loaded')
        self.assertEqual(r.q, 4)                               # 1(ok) 2(stale: 처음부터) 3 4(연속 2) -> 클릭. 카운트가 이어졌다면 3에서 클릭

    def test_a_stale_sample_restarts_the_highlight_confirmation_count_p4(self):
        r = Run(script=self._stale_second_sample('p4'))
        res = r.run()
        self.assertEqual(res.result, 'loaded')
        self.assertEqual(r.q, 4)

    def test_a_stale_sample_restarts_the_loading_count_p5(self):
        r = Run(script=self._stale_second_sample('p5'))
        res = r.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertEqual(r.q, 5)                               # loading, stale, loading, loading, loading(연속 3). 이어졌다면 4에서 loaded

    def test_a_stale_sample_restarts_the_row_stable_count_p3(self):
        r = Run(script=self._stale_second_sample('p3'))
        res = r.run()
        self.assertEqual(res.result, 'loaded')
        self.assertEqual(r.q, 5)                               # stable_reads 3: 1, (stale), 3, 4, 5

    def test_a_stale_sample_restarts_the_start_state_count_p0(self):
        r = Run(script=self._stale_second_sample('p0'))
        r.run()
        self.assertEqual(r.steps.start_state, 'pause_menu')
        self.assertEqual(r.intents[0]['kind'], 'point')
        self.assertEqual(r.q, 5)                               # start_stable_reads 3: 1, (stale), 3, 4, 5 -> 5번째에서 입력

    def test_stale_row_samples_in_p4_do_not_confirm_the_highlight(self):
        r = Run(script=script_with(p4={'read_age_ms': 700.0}))
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'phase_timeout', 'p4'))
        self.assertEqual(res.counts['mouse_left'], 1)          # 칸 클릭만, 행 클릭 없음

    def test_stale_samples_in_p3_never_find_the_row(self):
        res = Run(script=script_with(p3={'read_age_ms': 700.0})).run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_unstable', 'p3'))
        self.assertEqual(res.counts['mouse_left'], 1)

    def test_stale_samples_in_p5_never_count_as_loaded(self):
        res = Run(script=script_with(p5={'read_age_ms': 700.0})).run(n=1000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'load_not_started', 'p5'))
        self.assertEqual(res.counts['mouse_left'], 2)

    def test_unknown_read_age_is_not_checked(self):
        self.assertEqual(Run(script=script_with(p1={'read_age_ms': None})).run().result, 'loaded')


# 실제 카드(cyberpunk2077)의 칸 좌표와 이웃 칸 사각형. 합성 그림(1280x720)과 진짜 SaveListReader에 쓴다
CARD_ENTRIES = {
    'pause_menu': {'point': [0.13, 0.515], 'rect': [0.097, 0.5, 0.166, 0.531], 'text': 'load game', 'neighbors': ['save game']},
    'main_menu': {'point': [0.13, 0.506], 'rect': [0.097, 0.49, 0.166, 0.521], 'text': 'load game', 'neighbors': ['new game']},
}
CARD_NEIGHBORS = {'pause_menu': [[0.097, 0.443, 0.166, 0.474], [0.097, 0.557, 0.166, 0.588]],
                  'main_menu': [[0.097, 0.437, 0.166, 0.468], [0.097, 0.54, 0.166, 0.571]]}
YELLOW = (255, 220, 0)


def card_spec(**over):
    return make_spec(entries=copy.deepcopy(CARD_ENTRIES), neighbor_rects=copy.deepcopy(CARD_NEIGHBORS), **over)


class TextOcr:
    """칸 글자는 늘 LOAD GAME으로 읽는 OCR 대역(이 시험은 강조의 위치만 본다)."""

    def read(self, image):
        return 'LOAD GAME'

    def read_words(self, image, psm=6):
        return []


def menu_image(shift_px=0, extra=()):
    """pause_menu 칸 rect(y 360~381, x 124~211)와 같은 크기의 노란 상자. shift_px만큼 위로(음수면 아래로) 민다.
    extra는 이웃 칸 쪽에 덧칠할 (y0, y1) 줄들이다."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    top = 360 - shift_px
    img[top:top + 22, 124:212] = YELLOW
    for y0, y1 in extra:
        img[y0:y1, 124:212] = YELLOW
    return img


LINE_A = (300, 700, 305, 335)      # (x0, x1, y0, y1): 대상 줄 띠(가짜 게임의 y 0.45 -> y 287~360) 안의 글자 모양
LINE_B = (700, 1100, 305, 335)     # 다른 줄의 글자 모양(겹치지 않는 위치)


def list_image(blocks):
    """BASE_SPEC 목록(x 64~1216)에서 대상 줄 띠(y 287~360)가 청록으로 강조된 1280x720 그림. blocks는 흰 글자 덩어리들이다."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[287:361, 64:1216] = (0, 90, 90)
    for x0, x1, y0, y1 in blocks:
        img[y0:y1, x0:x1] = 255
    return img


# ---- 현실 수준 합성 목록(U3c): 같은 배경·같은 강조·같은 모양의 줄들이 이름 숫자·시각 분 몇 자만 다르다.
# 호버 강조(청록 띠)는 커서가 있는 y(0.45)에 붙어 목록이 움직여도 그 자리에 그대로 있다.

NAME_PATTERN = r'^ManualSave-\d+$'
TIME_REGEX = r'(\d{1,2})/(\d{1,2})/(\d{2}),?\s+(\d{1,2}):(\d{2})\s*([AaPp][Mm])'
MARK0 = 100                                    # 줄 번호 표식 (255, 255, MARK0 + 번호): 가짜 OCR이 그림에서 어느 줄인지 알아보는 데 쓴다
TEXT = (150, 150, 150)                         # 글자 덩어리 색(회색조 0.59). 마커(255, 255, MARK0+번호)와 겹치지 않는다
ROW_PX = 0.102 * 720                           # 줄 간격(px)
TARGET_INDEX = 2
WORLD = [('ManualSave-1', (2026, 12, 4, 12, 10)), ('ManualSave-2', (2026, 12, 4, 12, 16)), (NAME, WHEN),
         ('ManualSave-4', (2026, 12, 4, 12, 30)), ('ManualSave-5', (2026, 12, 4, 12, 41)),
         ('ManualSave-6', (2026, 12, 4, 12, 55)), ('ManualSave-7', (2026, 12, 4, 13, 2))]


def when_text(when):
    year, month, day, hour, minute = when
    return f'{month}/{day}/{year % 100}, {hour % 12 or 12}:{minute:02d} {"PM" if hour >= 12 else "AM"}'


def world_image(table, shift=0.0, big=False, dy=0):
    """BASE_SPEC 목록(x 64~1216) 그림. 대상 y(0.45 = 324 px) 자리에 table[TARGET_INDEX + shift]의 줄이 온다(shift 1이면 목록이 한 줄 올라간 것).
    줄마다 이름 숫자·시각 분 글자 덩어리가 조금 다르다(이웃 줄 띠 차이 약 0.004~0.007, row_diff_max 0.01 아래).
    big이면 줄마다 길이가 크게 다른 설명 줄도 있다(이웃 줄 띠 차이 약 0.02~0.03, 0.01 위. 실측 이웃 줄 차이 0.026~0.095 수준).
    dy는 모든 글자 줄을 아래로(음수면 위로) 미는 픽셀 수다. 커서에 붙은 강조 띠는 그대로라 글자 줄만 커서에서 벗어난다."""
    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    img[144:648, 64:1216] = (40, 20, 20)
    img[287:361, 64:1216] = (0, 90, 90)
    for i, (name, when) in enumerate(table):
        cy = int(round(324 + (i - TARGET_INDEX - shift) * ROW_PX)) + dy
        if not 156 <= cy <= 636:
            continue
        n, m = int(name.rsplit('-', 1)[1]), when[4] % 10
        img[cy - 6:cy + 6, 300:400] = TEXT
        img[cy - 6:cy + 6, 400 + 2 * n:406 + 2 * n] = TEXT
        img[cy - 6:cy + 6, 950:1080] = TEXT
        img[cy - 6:cy + 6, 1080 + 2 * m:1086 + 2 * m] = TEXT
        if big:
            img[cy - 12:cy + 12, 450:450 + 150 * (1 + i % 3)] = TEXT
        img[cy - 6:cy + 6, 290:296] = (255, 255, MARK0 + i)
    return img


class WorldOcr:
    """read_words가 그림 속 줄 표식을 보고 그 줄의 이름·시각 낱말을 돌려주는 OCR 대역(줄 y를 보고 이름을 돌려주는 대역)."""

    def __init__(self, table, conf=95.0, title='LOAD GAME'):
        self.table, self.conf, self.title = table, conf, title
        self.word_calls = 0

    def read(self, image):
        return self.title

    def read_words(self, image, psm=6):
        self.word_calls += 1
        mark = (image[..., 0] == 255) & (image[..., 1] == 255) & (image[..., 2] >= MARK0) & (image[..., 2] < MARK0 + 100)
        ys = np.flatnonzero(mark.any(axis=1))
        if ys.size == 0:
            return []
        words = []
        for g in np.split(ys, np.flatnonzero(np.diff(ys) > 1) + 1):
            y0, y1 = int(g[0]), int(g[-1]) + 1
            x = int(np.flatnonzero(mark[g[0]])[0])
            name, when = self.table[int(image[g[0], x, 2]) - MARK0]
            words.append(Word(name, self.conf, 300, y0, 400, y1))
            for k, part in enumerate(when_text(when).split()):
                words.append(Word(part, 90.0, 950 + 70 * k, y0, 1010 + 70 * k, y1))
        return words


def world_spec(**over):
    return make_spec(name_pattern=NAME_PATTERN, time_regex=TIME_REGEX, **over)


class MenuCellTest(unittest.TestCase):
    """메뉴 칸 강조는 '커서가 올라간 그 칸'이어야 한다: 노란 중심 y가 point.y·칸 사각형 중심과 함께 맞고 이웃 칸은 노랗지 않다."""

    def _failed(self, spec=None, **p1):
        r = Run(spec=spec, script=script_with(p1=p1))
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'menu_entry_not_confirmed', 'p1'))
        self.assertEqual(r.n_kind('mouse_left'), 0)
        self.assertEqual(res.counts['escape'], 0)
        return res

    # ---- 진짜 SaveListReader가 합성 그림에서 잰 값을 단계 기계(menu_cell_ok)에 넣는다
    # 칸 간격(point와 neighbor_rects 중심 사이) ≈ 0.0575 = 41 px. 노란 상자는 칸 rect와 같은 크기(22 px 높이)다

    @staticmethod
    def _image_run(img, spec=None):
        spec = spec or card_spec()
        reader = SaveListReader(spec, TextOcr())
        text, hl, hl_y = reader.menu(img, 'pause_menu')
        obs = {'menu_text': text, 'menu_hl': hl, 'menu_hl_y': hl_y, 'menu_nb_hl': reader.menu_neighbors(img, 'pause_menu')}
        r = Run(spec=spec, script=script_with(p1=obs))
        return r, r.run(), obs

    def test_yellow_box_in_place_passes_and_shifted_boxes_never_click(self):
        # 정위치, 0.25칸(10 px), 0.4칸(16 px), 0.5칸(20 px) 위로 밀린 그림: 정위치만 통과한다
        for shift, ok in ((0, True), (10, False), (16, False), (20, False)):
            with self.subTest(shift_px=shift):
                r, res, obs = self._image_run(menu_image(shift))
                if ok:
                    self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
                else:
                    self.assertEqual((res.result, res.reason, res.phase), ('failed', 'menu_entry_not_confirmed', 'p1'))
                    self.assertEqual(r.n_kind('mouse_left'), 0)
                    self.assertEqual(res.counts['escape'], 0)
                    self.assertGreater(obs['menu_hl'], 0.0)        # 칸 안에는 아직 노란 화소가 걸쳐 있다: 비율만 보면 통과할 그림이다
                    self.assertGreater(abs(obs['menu_hl_y'] - 0.515), 0.006)

    def test_shifted_down_boxes_never_click_either(self):
        for shift in (10, 16, 20):
            with self.subTest(shift_px=shift):
                r, res, _obs = self._image_run(menu_image(-shift))
                self.assertEqual((res.result, res.reason), ('failed', 'menu_entry_not_confirmed'))
                self.assertEqual(r.n_kind('mouse_left'), 0)

    def test_the_center_is_measured_beyond_the_cell_rect(self):
        # 칸 rect 안 화소만 쟀다면 중심이 rect(0.5~0.531) 안에 갇힌다. 0.5칸 밀린 상자의 중심은 rect 위에서 나와야 한다
        _r, _res, obs = self._image_run(menu_image(20))
        self.assertLess(obs['menu_hl_y'], 0.5)

    def test_yellow_in_the_neighbor_cell_blocks_even_when_the_center_is_fine(self):
        # 정위치 상자 + 위/아래 이웃 칸 rect 안에 노란 두 줄: 중심은 허용 오차 안이지만 이웃도 노랗다
        for extra in ([(330, 332)], [(410, 412)]):
            with self.subTest(extra=extra):
                r, res, obs = self._image_run(menu_image(0, extra))
                self.assertLessEqual(abs(obs['menu_hl_y'] - 0.515), 0.006)
                self.assertGreaterEqual(obs['menu_nb_hl'], 0.08)
                self.assertEqual((res.result, res.reason), ('failed', 'menu_entry_not_confirmed'))
                self.assertEqual(r.n_kind('mouse_left'), 0)

    def test_center_boundary_with_given_values(self):
        for y, ok in ((0.515, True), (0.515 + 0.005, True), (0.515 - 0.005, True), (0.515 + 0.007, False),
                      (0.515 - 0.007, False)):
            with self.subTest(y=y):
                res = Run(script=script_with(p1={'menu_hl_y': y})).run()
                self.assertEqual(res.result == 'loaded', ok)

    def test_missing_center_fails(self):
        self._failed(menu_hl_y=None)

    def test_center_must_match_both_the_point_and_the_rect_center(self):
        # 칸 사각형 중심을 0.524로 옮긴다(point.y는 0.515): 둘 다 entry_y_tol(0.006) 안인 곳만 통과
        entries = copy.deepcopy(BASE_SPEC['entries'])
        entries['pause_menu']['rect'] = [0.1, 0.51, 0.3, 0.538]
        spec = make_spec(entries=entries)
        self._failed(spec=spec, menu_hl_y=0.515)               # point와는 맞지만 사각형 중심(0.524)과 0.009 차이
        self._failed(spec=spec, menu_hl_y=0.529)               # 사각형 중심과는 0.005이지만 point와 0.014 차이
        res = Run(spec=spec, script=script_with(p1={'menu_hl_y': 0.52})).run()      # 둘 다 0.005 이내
        self.assertEqual(res.result, 'loaded')

    def test_tolerance_comes_from_the_spec(self):
        self._failed(spec=make_spec(entry_y_tol=0.003), menu_hl_y=0.515 + 0.005)
        res = Run(spec=make_spec(entry_y_tol=0.02), script=script_with(p1={'menu_hl_y': 0.515 + 0.018})).run()
        self.assertEqual(res.result, 'loaded')

    def test_yellow_in_a_neighbor_cell_fails_without_click(self):
        self._failed(menu_nb_hl=0.08)                          # min_frac(0.08) 이상이면 강조가 둘이거나 경계에 걸친 것
        self._failed(menu_nb_hl=0.5)
        self._failed(menu_nb_hl=None)                          # 이웃을 못 쟀으면 확인하지 못한 것
        self.assertEqual(Run(script=script_with(p1={'menu_nb_hl': 0.0799})).run().result, 'loaded')

    def test_spec_without_entry_y_tol_fails_before_any_input(self):
        spec = {k: v for k, v in make_spec().items() if k != 'entry_y_tol'}
        r = Run(spec=spec)
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'no_entry_y_tol_spec', 'p0'))
        self.assertEqual(r.intents, [])

    def test_spec_without_row_diff_max_fails_before_any_input(self):
        spec = {k: v for k, v in make_spec().items() if k != 'row_diff_max'}
        r = Run(spec=spec)
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'no_row_diff_spec', 'p0'))
        self.assertEqual(r.intents, [])

    def test_menu_click_leaves_a_pre_click_check_for_the_loop(self):
        r = Run()
        r.until_phase('p2')
        self.assertEqual(r.steps.click_check, {'what': 'menu', 'state': 'pause_menu'})
        self.assertEqual(r.kinds()[-1], 'mouse_left')


class RowClickCheckTest(unittest.TestCase):
    def test_row_click_leaves_a_pre_click_check_with_the_target_y(self):
        r = Run()
        r.until_phase('p5')
        # 확정 프레임에 이웃 띠 차이(row_nb_min)가 없으면 띠 비교는 근거로 쓰지 않는다(use_strip False, 띠도 안 넘긴다)
        self.assertEqual(r.steps.click_check, {'what': 'row', 'y': 0.40, 'use_strip': False, 'strip': None})
        self.assertEqual(r.n_kind('mouse_left'), 2)

    def test_the_confirming_frames_row_strip_is_kept_when_the_strip_tells_neighbors_apart(self):
        def p4(steps, run, kw):
            return {**kw, 'row_strip': f'strip{run.n}', 'row_nb_min': 0.5}
        r = Run(script=script_with(p4=p4))
        r.until_phase('p5')
        self.assertEqual(r.steps.click_check, {'what': 'row', 'y': 0.40, 'use_strip': True, 'strip': f'strip{r.n}'})   # 마지막(확정) 표본의 것
        self.assertIs(r.steps.read['strip_discriminates'], True)
        self.assertEqual(r.steps.read['strip_neighbor_min'], 0.5)

    def test_the_recheck_y_is_the_cursor_y_not_the_confirming_rows_y(self):
        # P4가 읽은 행 y(0.405)는 커서(0.40)에서 y_tol(0.006) 안에서 벗어나 있다. 클릭·재확인은 커서가 있는 곳(0.40) 기준이다
        r = Run(script=script_with(p4={'rows': [row(y=0.405)], 'row_hl': row(y=0.405)}))
        r.until_phase('p5')
        self.assertEqual(r.steps.hover_y, 0.40)
        self.assertEqual(r.steps.click_check['y'], 0.40)
        self.assertEqual(r.steps.matched['y'], 0.405)          # 확정 행 자체의 y는 읽은 그대로 남긴다

    def test_after_a_p4_retry_the_cursor_y_is_the_new_hover_position(self):
        # 행이 커서에서 y_tol 넘게 벗어나면 P4는 그 행 y로 커서를 다시 올린다(재시도). 이후 재확인 y는 새 커서 위치다
        r = Run(script=script_with(p4={'rows': [row(y=0.43)], 'row_hl': row(y=0.43)}))
        r.until_phase('p5')
        self.assertEqual(r.steps.hover_y, 0.43)
        self.assertEqual(r.steps.click_check['y'], 0.43)
        self.assertEqual([i['kind'] for i in r.intents[-5:]], ['point', 'move', 'move', 'wait', 'mouse_left'])
        self.assertEqual(r.intents[-5]['y'], 0.43)             # 재시도 호버(point)가 새 y로 나갔고 곧바로 클릭 확인으로 이어졌다

    def test_a_strip_that_cannot_tell_neighbors_apart_is_not_used_and_is_recorded(self):
        # 자기 보정: 이웃 띠 차이 최솟값이 row_diff_max(0.01) 이하이면 구분 불가. 실측 이웃 줄 차이는 0.026~0.095, 잡음은 0.0006
        for nb, want in ((0.0, False), (0.0006, False), (0.01, False), (0.0101, True), (0.026, True), (0.5, True)):
            with self.subTest(nb_min=nb):
                r = Run(script=script_with(p4=lambda steps, run, kw, nb=nb: {**kw, 'row_strip': 'S', 'row_nb_min': nb}))
                r.until_phase('p5')
                self.assertIs(r.steps.read['strip_discriminates'], want)
                self.assertEqual(r.steps.read['strip_neighbor_min'], nb)
                self.assertEqual(r.steps.click_check['use_strip'], want)
                self.assertEqual(r.steps.click_check['strip'], 'S' if want else None)

    def test_unmeasured_neighbor_difference_means_not_discriminating(self):
        r = Run(script=script_with(p4={'row_strip': 'S', 'row_nb_min': None}))
        res = r.run()
        self.assertIs(res.read['strip_discriminates'], False)
        self.assertIsNone(res.read['strip_neighbor_min'])

    def test_the_row_diff_max_of_the_spec_is_the_calibration_threshold(self):
        spec = make_spec(row_diff_max=0.1)
        r = Run(spec=spec, script=script_with(p4={'row_strip': 'S', 'row_nb_min': 0.08}))
        r.until_phase('p5')
        self.assertIs(r.steps.read['strip_discriminates'], False)

    def test_verify_only_never_leaves_a_row_check(self):
        r = Run(req=VERIFY, script=script_with(p4={'row_nb_min': 0.5}))
        res = r.run()
        self.assertEqual(r.steps.click_check, {'what': 'menu', 'state': 'pause_menu'})     # 칸 클릭 것 그대로(소비는 루프 몫)
        self.assertIs(res.read['strip_discriminates'], True)   # 보정 값은 확인만 하는 실행에도 남는다


class FrameSizeTest(unittest.TestCase):
    def test_frame_size_ok_is_a_ratio_within_tol_on_both_axes(self):
        fs = {'w': 1280, 'h': 720, 'tol': 0.03}
        for wh in ((1280, 720), (1280, 709), (1280, 700), (1300, 720), (1242, 720)):
            with self.subTest(wh=wh):
                self.assertTrue(frame_size_ok(wh, fs))
        for wh in ((1280, 690), (1280, 750), (640, 360), (1920, 1080), (1380, 720), (1200, 720), None, (1280,)):
            with self.subTest(wh=wh):
                self.assertFalse(frame_size_ok(wh, fs))

    def test_bad_card_values_are_false_not_exceptions(self):
        for fs in (None, {}, {'w': 1280, 'h': 720}, {'w': 0, 'h': 720, 'tol': 0.03}, {'w': 'a', 'h': 720, 'tol': 0.03}, 5):
            with self.subTest(fs=fs):
                self.assertFalse(frame_size_ok((1280, 720), fs))

    def test_mismatch_starts_nothing_and_sends_no_input(self):
        for wh in ((640, 360), (1920, 1080), (1280, 690), None):
            with self.subTest(wh=wh):
                r = Run(script=script_with(p0={'frame_wh': wh}))
                res = r.run()
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'frame_size_mismatch', 'p0'))
                self.assertEqual(r.intents, [])
                self.assertEqual(sum(res.counts.values()), 0)

    def test_offline_frame_size_709_is_allowed(self):
        self.assertEqual(Run(script=script_with(p0={'frame_wh': (1280, 709)})).run().result, 'loaded')

    def test_spec_without_frame_size_never_starts(self):
        spec = {k: v for k, v in make_spec().items() if k != 'frame_size'}
        r = Run(spec=spec)
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'no_frame_size_spec', 'p0'))
        self.assertEqual(r.intents, [])


class ListDwellFromClickTest(unittest.TestCase):
    def test_dwell_is_measured_from_the_load_game_click_not_from_the_first_list_frame(self):
        # 목록이 한 번도 안 뜨는 채(클릭 뒤 p2에 머묾) list_dwell(1000)이 p2 상한(5000)보다 먼저 닿는다
        spec = make_spec(limits_ms={**DEFAULT_LIMITS_MS, 'list_dwell': 1000})
        r = Run(spec=spec, script=script_with(p2={'state': 'pause_menu'}))
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'list_dwell_timeout', 'p2'))
        self.assertEqual(res.counts['mouse_left'], 1)


class AbortEventsTest(unittest.TestCase):
    def test_contract_event_names_are_covered(self):
        self.assertTrue({'operator_input', 'input_rejected', 'stop_latched', 'heartbeat_lost', 'stop'} <= ABORT_EVENTS)

    def test_event_stops_at_once_in_every_phase(self):
        for phase in ('p0', 'p1', 'p2', 'p3', 'p4', 'p5', 'verify_escape'):
            for name in EVENT_NAMES:
                for form in (name, {'kind': name}):
                    with self.subTest(phase=phase, event=name):
                        r = Run(req=VERIFY if phase == 'verify_escape' else REQ)
                        r.until_phase(phase)
                        self.assertEqual(r.steps.phase, phase)
                        self.assertIsNone(r.result)
                        before = dict(r.steps.counts)
                        intents, res = r.tick(events=[form])
                        self.assertEqual(intents, [])
                        self.assertEqual((res.result, res.reason, res.phase), ('stopped', name, phase))
                        self.assertEqual(res.counts, before)
                        _, again = r.tick()
                        self.assertIs(again, res)               # 끝난 뒤에는 입력이 더 나오지 않는다

    def test_unrelated_events_do_not_stop(self):
        r = Run()
        res = None
        while res is None and r.n < 600:
            _, res = r.tick(events=[{'kind': 'frame'}, 'belief_change'])
        self.assertEqual(res.result, 'loaded')

    def test_event_beats_everything_even_with_stale_frame(self):
        r = Run()
        _, res = r.tick(events=['operator_input'], frame_age_ms=99999.0)
        self.assertEqual((res.result, res.reason), ('stopped', 'operator_input'))


class StaleFrameTest(unittest.TestCase):
    def test_stale_frame_aborts_in_every_phase(self):
        for phase in ('p0', 'p1', 'p2', 'p3', 'p4', 'p5'):
            with self.subTest(phase=phase):
                r = Run()
                r.until_phase(phase)
                intents, res = r.tick(frame_age_ms=2000.0)
                self.assertEqual(intents, [])
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'frame_stale', phase))

    def test_age_at_the_limit_is_fine(self):
        r = Run()
        r.tick(frame_age_ms=1000.0)
        self.assertIsNone(r.result)

    def test_old_frames_before_the_last_input_are_not_samples(self):
        # 호버 직후 효과가 끝나기 전(찍은 시각이 fresh_after 앞)의 프레임은 협조적이어도 센 것이 아니다
        r = Run()
        r.until_phase('p1')
        fresh = r.steps.fresh_after_ms
        while r.t + r.step_ms < fresh:
            r.tick(menu_text='LOAD GAME', menu_hl=0.2)
        self.assertEqual(r.steps._ok_n, 0)
        self.assertEqual(r.n_kind('mouse_left'), 0)

    def test_sent_moves_the_fresh_threshold_to_the_real_send_time_and_never_earlier(self):
        r = Run()
        r.until_phase('p1')
        planned = r.steps.fresh_after_ms                       # 의도를 낸 시각 + 400 + settle(100)
        r.steps.sent(int(planned) - 600)                       # 일찍 끝났다고 알려도 앞당기지 않는다
        self.assertEqual(r.steps.fresh_after_ms, planned)
        r.steps.sent(int(planned) + 700)                       # 보내는 데 오래 걸렸다: 그 시각 + settle(100)
        self.assertEqual(r.steps.fresh_after_ms, planned + 800)
        self.assertFalse(r.steps.wants(planned + 799))
        self.assertTrue(r.steps.wants(planned + 800))


class ScrollTest(unittest.TestCase):
    @staticmethod
    def _screens(found_at):
        def p3(steps, run, kw):
            d = steps.counts['down']
            rows = [row(name=f'AutoSave-{d}-{i}', when=(2026, 12, 4, 10, i), y=0.25 + 0.1 * i) for i in range(5)]
            if d >= found_at:
                rows.append(TARGET)
            return {**kw, 'rows': rows}

        def p4(steps, run, kw):
            return {**kw, 'rows': [TARGET], 'row_hl': TARGET}
        return script_with(p3=p3, p4=p4)

    def test_finds_after_k_downs_with_neutral_point_first_then_clicks(self):
        r = Run(spec=make_spec(max_down=5), script=self._screens(2))
        res = r.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertEqual(r.keys(), ['down', 'down'])
        self.assertEqual(res.counts['down'], 2)
        self.assertEqual(res.counts['mouse_left'], 2)
        points = [(i['x'], i['y']) for i in r.intents if i['kind'] == 'point']
        self.assertEqual(points[0], (0.13, 0.515))
        self.assertEqual(points[1], (0.06, 0.5))                # down 전에 중립 자리
        self.assertEqual(points[2], (0.5, 0.40))
        first_down = next(n for n, i in enumerate(r.intents) if i['kind'] == 'key')
        neutral = next(n for n, i in enumerate(r.intents) if i['kind'] == 'point' and i['x'] == 0.06)
        self.assertLess(neutral, first_down)
        self.assertEqual(res.counts['point'], 3)

    def test_found_on_first_screen_never_sends_down_even_with_budget(self):
        r = Run(spec=make_spec(max_down=5))
        res = r.run()
        self.assertEqual(res.result, 'loaded')
        self.assertEqual(r.n_kind('key'), 0)
        self.assertEqual(res.counts['point'], 2)                # 중립 자리 이동도 없다

    def test_budget_exhausted_fails_with_exactly_max_down_presses(self):
        r = Run(spec=make_spec(max_down=4), script=self._screens(99))
        res = r.run(n=2000)
        self.assertEqual((res.result, res.reason), ('failed', 'row_not_found'))
        self.assertEqual(r.keys(), ['down'] * 4)
        self.assertEqual(res.counts['mouse_left'], 1)
        self.assertEqual(res.counts['escape'], 0)

    def test_three_unchanged_screens_after_down_is_scroll_stuck(self):
        def p3(steps, run, kw):
            return {**kw, 'rows': screen_without()}
        r = Run(spec=make_spec(max_down=30), script=script_with(p3=p3))
        res = r.run(n=2000)
        self.assertEqual((res.result, res.reason), ('failed', 'scroll_stuck'))
        self.assertEqual(r.keys(), ['down'] * 3)
        self.assertEqual(res.counts['escape'], 0)

    def test_a_change_resets_the_stuck_count(self):
        def p3(steps, run, kw):
            d = steps.counts['down']
            rows = screen_without() if d not in (2, 4) else screen_without() + [row(name='AutoSave-x', y=0.9)]
            return {**kw, 'rows': rows}
        r = Run(spec=make_spec(max_down=6), script=script_with(p3=p3))
        res = r.run(n=3000)
        self.assertEqual(res.reason, 'row_not_found')
        self.assertEqual(r.keys(), ['down'] * 6)                # 변화가 있어 scroll_stuck이 되지 않고 상한까지

    def test_highlight_move_counts_as_a_change(self):
        def p3(steps, run, kw):
            d = steps.counts['down']
            return {**kw, 'rows': screen_without(), 'row_hl': OTHERS[d % 3]}
        res = Run(spec=make_spec(max_down=5), script=script_with(p3=p3)).run(n=3000)
        self.assertEqual(res.reason, 'row_not_found')
        self.assertEqual(res.counts['down'], 5)

    def test_zero_max_down_never_sends_down_on_missing_row(self):
        # 카드 기본값 경로: max_down이 0이거나 키가 없으면 첫 화면에 행이 없을 때 입력 없이 실패
        for spec in (make_spec(max_down=0), {k: v for k, v in make_spec().items() if k != 'max_down'}):
            with self.subTest(has_key='max_down' in spec):
                r = Run(spec=spec, script=script_with(p3={'rows': screen_without()}))
                res = r.run()
                self.assertEqual((res.result, res.reason), ('failed', 'row_not_found'))
                self.assertEqual(res.counts['down'], 0)
                self.assertEqual(r.n_kind('key'), 0)
                self.assertEqual(res.counts['point'], 1)         # 중립 자리 이동도 없다
                self.assertEqual(res.counts['escape'], 0)

    def test_down_never_exceeds_max_across_budgets(self):
        for budget in (1, 2, 7):
            with self.subTest(budget=budget):
                r = Run(spec=make_spec(max_down=budget), script=self._screens(99))
                res = r.run(n=4000)
                self.assertEqual(res.counts['down'], budget)


class VerifyOnlyTest(unittest.TestCase):
    def test_verify_success_clicks_menu_only_and_escapes_once_at_the_end(self):
        r = Run(req=VERIFY)
        res = r.run()
        self.assertEqual((res.result, res.reason, res.phase), ('verified', 'ok', 'verify_escape'))
        self.assertEqual(res.counts, {'mouse_left': 1, 'down': 0, 'point': 2, 'move': 4, 'escape': 1})
        self.assertEqual(r.keys(), ['escape'])
        self.assertEqual(r.intents[-1], {'kind': 'key', 'key': 'escape', 'ms': 80})
        self.assertEqual(res.matched['name'], NAME)

    def test_verify_failure_never_escapes(self):
        cases = {'p3': {'rows': screen_without()}, 'p4': {'row_hl': None}, 'p2': {'title': 'SAVE GAME'},
                 'p1': {'menu_text': 'SAVE GAME'}}
        for phase, kw in cases.items():
            with self.subTest(phase=phase):
                r = Run(req=VERIFY, script=script_with(**{phase: kw}))
                res = r.run()
                self.assertEqual(res.result, 'failed')
                self.assertEqual(res.counts['escape'], 0)
                self.assertEqual(r.n_kind('key'), 0)
                self.assertLessEqual(res.counts['mouse_left'], 1)

    def test_verify_never_clicks_a_row(self):
        r = Run(req=VERIFY)
        r.run()
        self.assertEqual(r.n_kind('mouse_left'), 1)
        # 행 위로 올렸지만(point 두 번째) 그 뒤 클릭 없이 escape다
        tail = [i['kind'] for i in r.intents[5:]]
        self.assertEqual(tail, ['point', 'move', 'move', 'wait', 'key'])

    def test_escape_not_confirmed_still_verified_with_one_escape(self):
        r = Run(req=VERIFY, script=script_with(verify_escape={'state': 'load_list', 'title': 'LOAD GAME'}))
        res = r.run(n=1000)
        self.assertEqual((res.result, res.reason), ('verified', 'escape_unconfirmed'))
        self.assertEqual(res.counts['escape'], 1)
        self.assertEqual(r.n_kind('key'), 1)

    def test_verify_escape_phase_is_bounded(self):
        r = Run(req=VERIFY, script=script_with(verify_escape={'state': 'load_list', 'title': 'LOAD GAME'}))
        r.until_phase('verify_escape')
        start = r.t
        r.run(n=1000)
        self.assertGreater(r.result.elapsed_ms + r.t0 - start, DEFAULT_LIMITS_MS['verify_escape'])
        self.assertLessEqual(r.result.elapsed_ms + r.t0 - start, DEFAULT_LIMITS_MS['verify_escape'] + 150)

    def test_normal_run_never_escapes(self):
        r = Run()
        r.run()
        self.assertEqual(r.n_kind('key'), 0)


class LimitsTest(unittest.TestCase):
    def _case(self, phase, block, reason):
        spec = make_spec(limits_ms={**DEFAULT_LIMITS_MS, 'frame_age': 10 ** 9})
        enter = {}

        def script(steps, run):
            kw = coop(steps, run)
            return {**kw, **block} if steps.phase == phase else kw
        r = Run(spec=spec, script=script)
        enter['p0'] = r.t0
        while r.result is None and r.n < 3000:
            r.tick()
            enter.setdefault(r.steps.phase, r.t)
        res = r.result
        self.assertEqual((res.result, res.reason, res.phase), ('failed', reason, phase))
        spent = res.elapsed_ms + r.t0 - enter[phase]
        limit = DEFAULT_LIMITS_MS[phase]
        self.assertGreater(spent, limit)
        self.assertLessEqual(spent, limit + 150)
        return r

    def test_p0_limit(self):
        self._case('p0', {'state_conf': 0.5}, 'start_state_unstable')

    # frame_age_ms를 아주 크게 주면 그 프레임은 마지막 입력 효과 앞에 찍힌 것이라 표본이 되지 않는다(시간만 흐른다)
    def test_p1_limit(self):
        r = self._case('p1', {'frame_age_ms': 1e5}, 'phase_timeout')
        self.assertEqual(r.n_kind('mouse_left'), 0)

    def test_p2_limit(self):
        r = self._case('p2', {'state': 'pause_menu'}, 'phase_timeout')
        self.assertEqual(r.n_kind('mouse_left'), 1)

    def test_p3_limit(self):
        r = self._case('p3', {'frame_age_ms': 1e5}, 'row_unstable')
        self.assertEqual(r.n_kind('mouse_left'), 1)

    def test_p4_limit(self):
        r = self._case('p4', {'frame_age_ms': 1e5}, 'phase_timeout')
        self.assertEqual(r.n_kind('mouse_left'), 1)

    def test_p5_limit(self):
        r = self._case('p5', {'state': 'load_list', 'title': 'LOAD GAME'}, 'load_not_started')
        self.assertEqual(r.n_kind('mouse_left'), 2)

    def test_list_dwell_limit(self):
        spec = make_spec(limits_ms={**DEFAULT_LIMITS_MS, 'frame_age': 10 ** 9, 'list_dwell': 1000})
        r = Run(spec=spec, script=script_with(p3={'frame_age_ms': 1e5}))
        res = r.run()
        self.assertEqual((res.result, res.reason), ('failed', 'list_dwell_timeout'))
        self.assertEqual(res.counts['mouse_left'], 1)

    def test_total_limit(self):
        spec = make_spec(limits_ms={**DEFAULT_LIMITS_MS, 'total': 3000})
        res = Run(spec=spec).run()
        self.assertEqual((res.result, res.reason), ('failed', 'total_timeout'))

    def test_limits_come_from_spec(self):
        spec = make_spec(limits_ms={**DEFAULT_LIMITS_MS, 'p0': 500})
        res = Run(spec=spec, script=script_with(p0={'state_conf': 0.5})).run()
        self.assertEqual(res.reason, 'start_state_unstable')
        self.assertLessEqual(res.elapsed_ms, 700)


# ---------------------------------------------------------------- 입력 통로

class RecordingInner:
    def __init__(self, accept=True):
        self.sent = []
        self.accept = accept
        self.released = 0
        self.is_stopped = False

    def send(self, intent):
        self.sent.append(intent)
        return self.accept

    def release_all(self):
        self.released += 1

    def stopped(self):
        return self.is_stopped


class GuardedActuatorTest(unittest.TestCase):
    def test_allowed_intents_become_tagged_intents(self):
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec(max_down=2), verify_only=True)
        for d in ({'kind': 'point', 'x': 0.13, 'y': 0.5}, {'kind': 'move', 'dx': 1, 'dy': 0},
                  {'kind': 'move', 'dx': -1, 'dy': 0}, {'kind': 'mouse_left', 'ms': 80},
                  {'kind': 'key', 'key': 'down', 'ms': 80}, {'kind': 'key', 'key': 'escape', 'ms': 80}):
            self.assertTrue(g.send(d))
        self.assertEqual(inner.sent, [
            Intent('point', x=0.13, y=0.5, tag='load_save'), Intent('move', dx=1, dy=0, tag='load_save'),
            Intent('move', dx=-1, dy=0, tag='load_save'), Intent('tap', key='mouse_left', ms=80, tag='load_save'),
            Intent('tap', key='down', ms=80, tag='load_save'), Intent('tap', key='escape', ms=80, tag='load_save')])
        self.assertEqual(g.counts, {'mouse_left': 1, 'down': 1, 'point': 1, 'move': 2, 'escape': 1})
        for i in inner.sent:
            self.assertEqual(i.problem(), None)                 # 실제 Intent 형식 검사를 통과한다

    def test_intent_objects_are_accepted_in_the_same_form(self):
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec())
        self.assertTrue(g.send(Intent('tap', key='mouse_left', ms=80, tag='macro')))
        self.assertTrue(g.send(Intent('point', x=0.1, y=0.2)))
        self.assertEqual(inner.sent[0].tag, 'load_save')
        with self.assertRaises(ProgramError):
            g.send(Intent('tap', key='x', ms=80))

    def test_forbidden_keys_are_blocked_and_never_reach_inner(self):
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec(max_down=30))
        for key in FORBIDDEN_KEYS:
            for d in ({'kind': 'key', 'key': key, 'ms': 80}, Intent('tap', key=key, ms=80)):
                with self.subTest(key=key):
                    with self.assertRaises(ProgramError) as cm:
                        g.send(d)
                    self.assertTrue(cm.exception.reason.startswith('forbidden_intent'))
        self.assertEqual(inner.sent, [])
        self.assertEqual(sum(g.counts.values()), 0)

    def test_forbidden_kinds_are_blocked(self):
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec(max_down=30))
        bad = [{'kind': 'hold', 'key': 'down', 'ms': 80}, {'kind': 'release', 'key': 'down'},
               {'kind': 'release_all'}, {'kind': 'wait', 'ms': 400}, {'kind': 'scroll', 'dy': 1}, {'kind': None},
               Intent('hold', key='down', ms=100), Intent('release', key='down'), Intent('release_all'), 'down', None]
        for d in bad:
            with self.subTest(d=str(d)):
                with self.assertRaises(ProgramError):
                    g.send(d)
        self.assertEqual(inner.sent, [])

    def test_bad_arguments_are_blocked(self):
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec(max_down=30))
        for d in ({'kind': 'point', 'x': 1.5, 'y': 0.5}, {'kind': 'point', 'x': None, 'y': 0.5},
                  {'kind': 'move', 'dx': 5, 'dy': 0}, {'kind': 'move', 'dx': 1.0, 'dy': 0},
                  {'kind': 'mouse_left', 'ms': 5000}, {'kind': 'mouse_left', 'ms': 1},
                  {'kind': 'key', 'key': ['down'], 'ms': 80}):
            with self.subTest(d=str(d)):
                with self.assertRaises(ProgramError):
                    g.send(d)
        self.assertEqual(inner.sent, [])

    def test_counts_are_enforced_from_spec(self):
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec(max_down=2), verify_only=True)
        click, esc, down = {'kind': 'mouse_left', 'ms': 80}, {'kind': 'key', 'key': 'escape', 'ms': 80}, \
            {'kind': 'key', 'key': 'down', 'ms': 80}
        g.send(click)
        g.send(click)
        with self.assertRaises(ProgramError):
            g.send(click)
        g.send(esc)
        with self.assertRaises(ProgramError):
            g.send(esc)
        g.send(down)
        g.send(down)
        with self.assertRaises(ProgramError):
            g.send(down)
        self.assertEqual(g.counts['mouse_left'], 2)
        self.assertEqual(g.counts['escape'], 1)
        self.assertEqual(g.counts['down'], 2)
        self.assertEqual(len(inner.sent), 5)

    def test_escape_is_closed_unless_the_request_is_verify_only(self):
        for spec in (make_spec(), make_spec(max_escape=1), {k: v for k, v in make_spec().items() if k != 'max_escape'}):
            inner = RecordingInner()
            g = GuardedActuator(inner, spec)                      # verify_only 기본값은 False
            with self.assertRaises(ProgramError) as cm:
                g.send({'kind': 'key', 'key': 'escape', 'ms': 80})
            self.assertTrue(cm.exception.reason.startswith('forbidden_intent'))
            with self.assertRaises(ProgramError):
                g.send(Intent('tap', key='escape', ms=80))
            self.assertEqual(inner.sent, [])
            self.assertEqual(g.counts['escape'], 0)

    def test_verify_only_allows_one_escape_at_most_the_card_max_escape(self):
        esc = {'kind': 'key', 'key': 'escape', 'ms': 80}
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec(max_escape=1), verify_only=True)
        self.assertTrue(g.send(esc))
        with self.assertRaises(ProgramError):
            g.send(esc)
        g = GuardedActuator(RecordingInner(), make_spec(max_escape=5), verify_only=True)      # 카드가 더 줘도 1회
        g.send(esc)
        with self.assertRaises(ProgramError):
            g.send(esc)
        g = GuardedActuator(RecordingInner(), make_spec(max_escape=0), verify_only=True)      # 카드가 0이면 verify여도 닫힘
        with self.assertRaises(ProgramError):
            g.send(esc)

    def test_down_is_closed_when_max_down_is_zero_or_missing(self):
        for spec in (make_spec(max_down=0), {k: v for k, v in make_spec().items() if k != 'max_down'}):
            inner = RecordingInner()
            g = GuardedActuator(inner, spec)
            with self.assertRaises(ProgramError):
                g.send({'kind': 'key', 'key': 'down', 'ms': 80})
            self.assertEqual(inner.sent, [])

    def test_spec_keys_can_only_narrow(self):
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec(max_down=5, keys=['mouse_left', 'enter', 'x']))
        g.send({'kind': 'mouse_left', 'ms': 80})
        for key in ('down', 'escape', 'enter', 'x'):
            with self.assertRaises(ProgramError):
                g.send({'kind': 'key', 'key': key, 'ms': 80})
        self.assertTrue(ALLOWED_KEYS >= {'mouse_left', 'down', 'escape'})
        self.assertEqual(ALLOWED_KEYS, frozenset({'mouse_left', 'down', 'escape'}))

    def test_point_and_move_have_caps_too(self):
        g = GuardedActuator(RecordingInner(), make_spec(max_point=2, max_move=3))
        g.send({'kind': 'point', 'x': 0.1, 'y': 0.1})
        g.send({'kind': 'point', 'x': 0.1, 'y': 0.1})
        with self.assertRaises(ProgramError):
            g.send({'kind': 'point', 'x': 0.1, 'y': 0.1})
        for _ in range(3):
            g.send({'kind': 'move', 'dx': 1, 'dy': 0})
        with self.assertRaises(ProgramError):
            g.send({'kind': 'move', 'dx': 1, 'dy': 0})

    def test_refused_by_inner_is_false_and_not_counted(self):
        inner = RecordingInner(accept=False)
        g = GuardedActuator(inner, make_spec())
        self.assertFalse(g.send({'kind': 'mouse_left', 'ms': 80}))
        self.assertEqual(g.counts['mouse_left'], 0)
        self.assertEqual(g.sent, 0)

    def test_release_and_stopped_pass_through(self):
        inner = RecordingInner()
        g = GuardedActuator(inner, make_spec())
        g.release_all()
        self.assertEqual(inner.released, 1)
        self.assertFalse(g.stopped())
        inner.is_stopped = True
        self.assertTrue(g.stopped())


# ---------------------------------------------------------------- 속성 시험

STATES = ('pause_menu', 'main_menu', 'load_list', 'loading', 'press_continue', 'unknown', 'gameplay',
          'quit_confirm', 'death', 'hub_menu', 'dialogue')


def random_kw(rng, steps, run, p):
    kw = coop(steps, run)
    if rng.random() < 0.4 * p:
        kw['state'] = rng.choice(STATES)
    if rng.random() < 0.2 * p:
        kw['state_conf'] = rng.choice((0.2, 0.95))
    if rng.random() < 0.3 * p:
        kw['menu_text'] = rng.choice(('LOAD GAME', 'SAVE GAME', 'NEW GAME', 'LOAD GAME SAVE GAME', None, ''))
    if rng.random() < 0.3 * p:
        kw['menu_hl'] = rng.choice((None, 0.0, 0.2))
    if rng.random() < 0.3 * p:
        kw['title'] = rng.choice(('LOAD GAME', 'SAVE GAME', None, 'LOAD GAME SAVE'))
    if rng.random() < 0.4 * p:
        kw['rows'] = rng.choice((None, [], screen_with(), screen_without(), [TARGET, TARGET], [row(nc=10.0)],
                                 [row(y=0.45)]))
    if rng.random() < 0.3 * p:
        kw['row_hl'] = rng.choice((None, TARGET, OTHERS[0], row(y=0.45)))
    if rng.random() < 0.1 * p:
        kw['frame_age_ms'] = rng.choice((0.0, 1500.0))
    if rng.random() < 0.02 * p:
        kw['events'] = [rng.choice(EVENT_NAMES)]
    return kw


class PropertyTest(unittest.TestCase):
    def test_random_observations_never_leave_the_whitelist(self):
        outcomes = set()
        for seed in range(400):
            rng = random.Random(seed)
            p = 0.0 if seed % 50 == 7 else rng.choice((0.0, 0.05, 0.15, 0.4))
            max_down = rng.choice((0, 0, 5))
            req = LoadSaveRequest(NAME, WHEN, verify_only=rng.random() < 0.3)
            spec = make_spec(max_down=max_down)
            run = Run(spec=spec, req=req, script=lambda steps, r: random_kw(rng, steps, r, p))
            inner = RecordingInner()
            guard = GuardedActuator(inner, spec, verify_only=req.verify_only)
            for _ in range(200):
                if run.result is not None:
                    break
                forced = {'events': ['operator_input']} if (seed % 50 == 7 and run.n == 5) else {}
                intents, _ = run.tick(dt=rng.choice((100, 150, 300)), **forced)
                for it in intents:
                    self.assertIn(it['kind'], ('point', 'move', 'wait', 'mouse_left', 'key'), (seed, it))
                    if it['kind'] == 'key':
                        self.assertIn(it['key'], ('down', 'escape'), (seed, it))
                        self.assertNotIn(it['key'], FORBIDDEN_KEYS)
                    if it['kind'] != 'wait':
                        guard.send(it)                          # 단계 기계가 낸 것은 통로를 늘 통과한다
            c = run.steps.counts
            self.assertLessEqual(c['mouse_left'], 2, seed)
            self.assertLessEqual(c['escape'], 1, seed)
            self.assertLessEqual(c['down'], max_down, seed)
            self.assertEqual(guard.counts, c)
            if req.verify_only:
                self.assertEqual(run.n_kind('mouse_left'), min(1, c['mouse_left']), seed)
                self.assertLessEqual(c['mouse_left'], 1, seed)
            if run.result is not None and run.result.result == 'failed' and c['escape']:
                self.fail(f'escape on failure seed={seed} {run.result}')
            if run.result is not None and run.result.result == 'loaded':
                self.assertEqual(c['mouse_left'], 2)
            if run.result is not None:
                outcomes.add(run.result.result)
        self.assertIn('loaded', outcomes)
        self.assertIn('verified', outcomes)
        self.assertIn('failed', outcomes)
        self.assertIn('stopped', outcomes)


# ---------------------------------------------------------------- 루프

class FakeClock:
    def __init__(self):
        self.ns = 5_000_000_000
        self.slept = []

    def __call__(self):
        return self.ns

    def sleep(self, s):
        self.slept.append(s)
        self.ns += int(round(s * 1e9))


IMAGE = np.zeros((720, 1280, 3), dtype=np.uint8)       # 카드 기준 크기. 가짜 게임은 그림 내용을 안 보고 크기만 검사받는다


class FakeSource:
    def __init__(self, clock, none=False, image=None):
        self.clock = clock
        self.none = none
        self.image = IMAGE if image is None else image
        self.n = 0
        self.frozen = False            # True면 새 프레임 없이 마지막 프레임만 준다(캡처가 멈춘 경우)
        self.last = None

    def latest(self):
        if self.none:
            return None
        if self.frozen and self.last is not None:
            return self.last
        self.n += 1
        self.last = Frame(self.n, self.clock(), self.image)
        return self.last


class LaggingSource(FakeSource):
    """찍은 시각이 지금보다 lag_ms 늦은 프레임을 주는 원본(캡처 스레드의 최신 프레임이 낡은 경우)."""

    def __init__(self, clock, lag_ms=250, none=False):
        super().__init__(clock, none=none)
        self.lag_ns = int(lag_ms * 1_000_000)
        self.last_cap_ns = None

    def latest(self):
        if self.none:
            return None
        self.n += 1
        self.last_cap_ns = self.clock() - self.lag_ns
        return Frame(self.n, self.last_cap_ns, self.image)


def make_rows(target_index=2, n=10):
    rows = []
    for i in range(n):
        if i == target_index:
            rows.append(row())
        else:
            rows.append(row(name=f'AutoSave-{i}', when=(2026, 12, 4, 10, i)))
    return rows


class FakeGame:
    """actuator·분류기·글자 읽기를 겸하는 가짜 게임. 입력에 반응해 화면이 바뀐다."""

    def __init__(self, trace, state='pause_menu', rows=None, scroll=False, entry=(0.13, 0.515)):
        self.trace = trace
        self.state = state
        self.menu = state
        self.all = rows if rows is not None else make_rows()
        self.scroll = scroll
        self.entry = entry
        self.cursor = None
        self.reg = False
        self.offset = 0
        self.sent = []
        self.released = 0

    # Actuator
    def send(self, intent):
        self.trace.append('intent')
        self.sent.append(intent)
        if intent.kind == 'point':
            self.cursor, self.reg = (intent.x, intent.y), False
        elif intent.kind == 'move':
            self.reg = True
        elif intent.kind == 'tap' and intent.key == 'mouse_left':
            self._click()
        elif intent.kind == 'tap' and intent.key == 'escape' and self.state == 'load_list':
            self.state = self.menu
        elif intent.kind == 'tap' and intent.key == 'down' and self.scroll:
            self.offset += 1
        return True

    def release_all(self):
        self.released += 1

    def stopped(self):
        return False

    # 가짜 화면
    def visible(self):
        part = self.all[self.offset:self.offset + 6]
        return [FakeRow(r.name, r.name_conf, r.when, r.time_conf, 0.25 + 0.1 * i) for i, r in enumerate(part)]

    def _hover_entry(self):
        return (self.cursor is not None and self.reg and self.state == self.menu
                and abs(self.cursor[0] - self.entry[0]) < 0.03 and abs(self.cursor[1] - self.entry[1]) < 0.03)

    def _hl(self):
        if self.cursor is None or not self.reg:
            return None
        for r in self.visible():
            if abs(r.y - self.cursor[1]) < 0.04:
                return r
        return None

    def _click(self):
        if self.state == self.menu and self._hover_entry():
            self.state = 'load_list'
        elif self.state == 'load_list':
            hl = self._hl()
            if hl is not None and hl.name == NAME:
                self.state = 'loading'

    def classify(self, image):
        return self.state, 0.97

    def menu_read(self, image, state):
        return ('LOAD GAME', 0.2, self.entry[1]) if self._hover_entry() else ('', 0.0, None)

    def menu_light(self, image, state):
        return (0.2, self.entry[1], 0.0) if self._hover_entry() else (0.0, None, 0.0)

    def row_light(self, image, y):
        hl = self._hl()
        return hl is not None and abs(hl.y - y) < 0.01

    def row_strip(self, image, y):
        return ('strip', round(y, 3))

    def row_diff(self, strip, image, y):
        return 0.0                                             # 가짜 게임의 목록은 움직이지 않는다

    def row_neighbor_min(self, image, y):
        return 0.5                                             # 가짜 게임의 줄 띠는 이웃과 뚜렷이 달라 띠 비교가 구분한다

    def row_recheck(self, image, y, name, when):
        # 지금 화면에서 y 자리의 줄을 다시 읽은 것: 화면에 보이는 줄 중 y에 가장 가까운 줄(0.012 안)의 이름·시각
        for r in self.visible():
            if abs(r.y - y) <= 0.012:
                got = {'name': r.name, 'when': list(r.when), 'conf': min(r.name_conf, r.time_conf), 'y': r.y}
                if r.name == name and tuple(r.when) == tuple(when):
                    return True, got
                return False, {'why': 'row_text_mismatch', 'detail': 'none', 'read': [got]}
        return False, {'why': 'row_recheck_failed', 'detail': 'no_words'}

    def title_strip(self, image):
        return f'T:{self.state}'                               # 제목 영역 모양은 화면 상태가 정한다

    def title_diff(self, ref, image):
        return None if ref is None else (0.0 if ref == self.title_strip(image) else 1.0)

    def title(self, image):
        # 화면이 loading으로 바뀌면 불러오기 목록 제목은 더는 안 보인다
        return 'LOAD GAME' if self.state == 'load_list' else ''

    def rows(self, image):
        return self.visible(), self._hl()


class ReaderAdapter:
    def __init__(self, game):
        self.game = game

    def menu(self, image, state):
        return self.game.menu_read(image, state)

    def menu_neighbors(self, image, state):
        return 0.0

    def menu_light(self, image, state):
        return self.game.menu_light(image, state)

    def row_light(self, image, y):
        return self.game.row_light(image, y)

    def row_strip(self, image, y):
        return self.game.row_strip(image, y)

    def row_diff(self, strip, image, y):
        return self.game.row_diff(strip, image, y)

    def row_neighbor_min(self, image, y):
        return self.game.row_neighbor_min(image, y)

    def row_recheck(self, image, y, name, when):
        return self.game.row_recheck(image, y, name, when)

    def title_strip(self, image):
        return self.game.title_strip(image)

    def title_diff(self, ref, image):
        return self.game.title_diff(ref, image)

    def title(self, image):
        return self.game.title(image)

    def rows(self, image):
        return self.game.rows(image)


class Harness:
    def __init__(self, spec=None, req=REQ, game=None, source_none=False, stop=None, events=None, reader=None):
        self.trace = []
        self.clock = FakeClock()
        self.game = game or FakeGame(self.trace)
        self.game.trace = self.trace
        self.emitted = []
        self.spec = spec or make_spec()
        self.req = req
        self.source = FakeSource(self.clock, none=source_none)
        self.stop = stop or (lambda: False)
        self.events = events or (lambda: [])
        self.reader = reader or ReaderAdapter(self.game)

    def emit(self, kind, data):
        self.emitted.append((kind, data))
        self.trace.append(f'{kind}:{data.get("action", "")}')

    def run(self):
        return run_load_save(self.spec, self.req, source=self.source, classify=self.game.classify, reader=self.reader,
                             actuator=self.game, input_events=self.events, emit=self.emit, clock=self.clock,
                             sleep=self.clock.sleep, stop=self.stop)

    def intents(self):
        return [(i.kind, i.key) for i in self.game.sent]


class RunLoopTest(unittest.TestCase):
    def test_normal_run_sends_the_expected_tagged_intents(self):
        h = Harness()
        res = h.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertEqual(h.game.state, 'loading')
        self.assertEqual(h.intents(), [('point', None), ('move', None), ('move', None), ('tap', 'mouse_left'),
                                       ('point', None), ('move', None), ('move', None), ('tap', 'mouse_left')])
        self.assertEqual({i.tag for i in h.game.sent}, {'load_save'})
        self.assertEqual((h.game.sent[0].x, h.game.sent[0].y), (0.13, 0.515))
        self.assertEqual(res.counts, {'mouse_left': 2, 'down': 0, 'point': 2, 'move': 4, 'escape': 0})
        self.assertEqual(h.game.released, 0)
        self.assertGreaterEqual(sum(h.clock.slept), 0.8)          # 호버 대기 400ms가 두 번

    def test_hover_wait_is_400ms_in_total_between_move_and_click(self):
        h = Harness()
        orig = h.game.send
        marks = {}

        def tracking(intent):
            if intent.kind == 'move' and intent.dx == -1 and 'move' not in marks:
                marks['move'] = sum(h.clock.slept)
            if intent.kind == 'tap' and 'click' not in marks:
                marks['click'] = sum(h.clock.slept)
            return orig(intent)
        h.game.send = tracking
        h.run()
        self.assertGreaterEqual(marks['click'] - marks['move'], 0.4 - 1e-9)

    def test_samples_are_taken_after_the_intents_were_really_sent(self):
        # 입력 하나를 보내는 데 300ms가 걸리고 캡처가 250ms 늦다: 호버 대기 중에 찍은 프레임은 표본이 아니다
        limits = {**DEFAULT_LIMITS_MS, 'p1': 10_000, 'p4': 10_000}
        h = Harness(spec=make_spec(limits_ms=limits))
        h.source = LaggingSource(h.clock, lag_ms=250)
        sends, menu_caps = [], []
        orig_send, orig_menu = h.game.send, h.game.menu_read

        def slow_send(intent):
            sends.append(h.clock())
            out = orig_send(intent)
            h.clock.ns += 300_000_000
            return out

        def spy_menu(image, state):
            menu_caps.append(h.source.last_cap_ns)
            return orig_menu(image, state)
        h.game.send, h.game.menu_read = slow_send, spy_menu
        res = h.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        # sends[2]는 첫 호버의 마지막 move다. 그 뒤 호버 대기 400ms와 settle 100ms가 지난 뒤에 찍은 프레임만 읽는다
        self.assertGreaterEqual(menu_caps[0], sends[2] + 500_000_000)

    def test_emit_content_and_order(self):
        h = Harness()
        res = h.run()
        kinds = [k for k, _ in h.emitted]
        self.assertEqual(kinds[0], 'load_save_step')
        self.assertEqual(h.emitted[0][1]['action'], 'begin')
        self.assertEqual(kinds[-1], 'load_save_end')
        self.assertEqual(kinds.count('load_save_end'), 1)
        self.assertEqual(h.trace[0], 'load_save_step:begin')
        self.assertEqual(h.trace[-1], 'load_save_end:')
        for k, d in h.emitted:
            if k == 'load_save_step':
                self.assertEqual(set(d), {'phase', 'action', 'detail'})
        end = h.emitted[-1][1]
        self.assertEqual(set(end), {'result', 'reason', 'phase', 'matched', 'counts', 'elapsed_ms'})
        self.assertEqual(end['result'], 'loaded')
        self.assertEqual(end['phase'], 'p5')
        self.assertEqual(end['counts'], res.counts)
        self.assertEqual({k: v for k, v in end['matched'].items() if k != 'y'},
                         {'name': NAME, 'when': list(WHEN), 'conf': 95.0})
        self.assertAlmostEqual(end['matched']['y'], 0.45)
        self.assertEqual(end['elapsed_ms'], res.elapsed_ms)
        phases = [d['phase'] for k, d in h.emitted if k == 'load_save_step' and d['action'] == 'enter']
        self.assertEqual(phases, ['p1', 'p2', 'p3', 'p4', 'p5'])
        actions = [d['action'] for k, d in h.emitted if k == 'load_save_step']
        self.assertEqual(actions.count('click'), 2)
        self.assertEqual(actions.count('hover'), 2)
        self.assertNotIn('end', actions)
        begin = h.emitted[0][1]['detail']
        self.assertEqual((begin['name'], begin['when'], begin['verify_only']), (NAME, list(WHEN), False))
        self.assertEqual(set(begin), {'name', 'when', 'verify_only', 'max_down'})      # session.py와의 계약: max_down은 카드 값
        self.assertEqual(begin['max_down'], 0)
        # 모든 입력은 begin과 end 사이에 있다
        first, last = h.trace.index('load_save_step:begin'), h.trace.index('load_save_end:')
        for n, item in enumerate(h.trace):
            if item == 'intent':
                self.assertTrue(first < n < last)

    def test_emit_for_a_failure_names_reason_and_matched_none(self):
        h = Harness(game=FakeGame([], rows=make_rows(target_index=99)))
        res = h.run()
        end = h.emitted[-1][1]
        self.assertEqual((end['result'], end['reason'], end['phase']), ('failed', 'row_not_found', 'p3'))
        self.assertIsNone(end['matched'])
        self.assertEqual(end['counts']['escape'], 0)
        self.assertEqual(res.counts['mouse_left'], 1)
        self.assertEqual(h.game.state, 'load_list')               # 눌러서 빠져나오지 않는다
        self.assertEqual(h.game.released, 1)                       # 입력을 보냈으므로 release_all은 한 번

    def test_start_state_not_allowed_sends_nothing_and_no_release(self):
        h = Harness(game=FakeGame([], state='gameplay'))
        res = h.run()
        self.assertEqual((res.result, res.reason), ('failed', 'start_state_not_allowed'))
        self.assertEqual(h.game.sent, [])
        self.assertEqual(h.game.released, 0)
        self.assertEqual([k for k, _ in h.emitted], ['load_save_step', 'load_save_end'])

    def test_verify_only_loop(self):
        h = Harness(req=VERIFY)
        res = h.run()
        self.assertEqual((res.result, res.reason), ('verified', 'ok'))
        self.assertEqual(h.intents()[-1], ('tap', 'escape'))
        self.assertEqual([i for i in h.intents() if i == ('tap', 'mouse_left')], [('tap', 'mouse_left')])
        self.assertEqual(h.game.state, 'pause_menu')
        self.assertEqual(res.counts['escape'], 1)
        self.assertEqual(h.game.released, 0)

    def test_scroll_through_loop(self):
        game = FakeGame([], rows=make_rows(target_index=8), scroll=True)
        h = Harness(spec=make_spec(max_down=10), game=game)
        res = h.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertEqual(res.counts['down'], 3)
        keys = [i.key for i in game.sent if i.kind == 'tap']
        self.assertEqual(keys, ['mouse_left', 'down', 'down', 'down', 'mouse_left'])
        pts = [(i.x, i.y) for i in game.sent if i.kind == 'point']
        self.assertEqual(pts[1], (0.06, 0.5))
        steps_down = [d for k, d in h.emitted if k == 'load_save_step' and d['action'] == 'down']
        self.assertEqual(len(steps_down), 3)

    def test_default_spec_never_presses_down_even_when_row_is_far(self):
        game = FakeGame([], rows=make_rows(target_index=8), scroll=True)
        h = Harness(game=game)
        res = h.run()
        self.assertEqual((res.result, res.reason), ('failed', 'row_not_found'))
        self.assertNotIn('down', [i.key for i in game.sent])

    def test_external_stop_halts_immediately_and_releases(self):
        game = FakeGame([])
        h = Harness(game=game, stop=lambda: len(game.sent) >= 3)
        res = h.run()
        self.assertEqual((res.result, res.reason), ('stopped', 'stop'))
        self.assertNotIn(('tap', 'mouse_left'), h.intents())
        self.assertEqual(game.released, 1)
        self.assertEqual(h.emitted[-1][1]['result'], 'stopped')

    def test_input_events_halt_at_any_point(self):
        for name in ('operator_input', 'input_rejected', 'stop_latched', 'heartbeat_lost'):
            for after in (0, 2, 4, 5, 7):
                with self.subTest(event=name, after=after):
                    game = FakeGame([])
                    fired = []

                    def events(game=game, fired=fired, name=name, after=after):
                        if len(game.sent) >= after and not fired:
                            fired.append(1)
                            return [{'kind': name}]
                        return []
                    h = Harness(game=game, events=events)
                    res = h.run()
                    self.assertEqual((res.result, res.reason), ('stopped', name))
                    self.assertLessEqual(len([i for i in game.sent if i.kind == 'tap']), 2)
                    if after == 0:
                        self.assertEqual(game.sent, [])
                        self.assertEqual(game.released, 0)

    def test_event_after_the_menu_click_prevents_the_row_click(self):
        game = FakeGame([])
        fired = []

        def events():
            if game.state == 'load_list' and not fired and len(game.sent) >= 5:
                fired.append(1)
                return ['operator_input']
            return []
        h = Harness(game=game, events=events)
        res = h.run()
        self.assertEqual(res.reason, 'operator_input')
        self.assertEqual(len([i for i in game.sent if i.kind == 'tap']), 1)
        self.assertEqual(game.state, 'load_list')

    def test_guard_blocks_third_click_and_fails(self):
        game = FakeGame([])
        h = Harness(spec=make_spec(max_mouse_left=1), game=game)
        res = h.run()
        self.assertEqual(res.result, 'failed')
        self.assertTrue(res.reason.startswith('forbidden_intent'))
        self.assertEqual(len([i for i in game.sent if i.kind == 'tap']), 1)
        self.assertEqual(game.state, 'load_list')
        self.assertEqual(game.released, 1)

    def test_no_frame_fails_without_input(self):
        h = Harness(source_none=True)
        res = h.run()
        self.assertEqual((res.result, res.reason), ('failed', 'frame_stale'))
        self.assertEqual(h.game.sent, [])

    def test_reader_exception_fails_without_more_input(self):
        game = FakeGame([])

        class Broken(ReaderAdapter):
            def title(self, image):
                raise RuntimeError('ocr died')
        h = Harness(game=game, reader=Broken(game))
        res = h.run()
        self.assertEqual(res.result, 'failed')
        self.assertTrue(res.reason.startswith('read_error'))
        self.assertEqual(len([i for i in game.sent if i.kind == 'tap']), 1)

    def test_loop_total_time_is_bounded_by_the_fake_clock(self):
        game = FakeGame([], rows=make_rows(target_index=99))

        class Unstable(ReaderAdapter):
            def rows(self, image):
                return None, None
        h = Harness(game=game, reader=Unstable(game))
        res = h.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_unstable', 'p3'))
        self.assertEqual(res.counts['mouse_left'], 1)
        self.assertGreaterEqual(res.elapsed_ms, DEFAULT_LIMITS_MS['p3'])
        self.assertLess(res.elapsed_ms, DEFAULT_LIMITS_MS['p3'] + 1000 + 6000)

    def test_begin_event_carries_max_down_from_the_card_and_verify_only(self):
        for spec, req, want in ((make_spec(max_down=5), REQ, (5, False)), (make_spec(max_down=0), VERIFY, (0, True))):
            with self.subTest(max_down=spec['max_down'], verify=req.verify_only):
                h = Harness(spec=spec, req=req)
                h.run()
                begin = h.emitted[0][1]['detail']
                self.assertEqual((begin['max_down'], begin['verify_only']), want)

    def test_frame_size_mismatch_in_the_loop_sends_nothing_and_does_not_release(self):
        for shape in ((360, 640, 3), (1080, 1920, 3), (690, 1280, 3)):
            with self.subTest(shape=shape):
                h = Harness()
                h.source = FakeSource(h.clock, image=np.zeros(shape, dtype=np.uint8))
                res = h.run()
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'frame_size_mismatch', 'p0'))
                self.assertEqual(h.game.sent, [])
                self.assertEqual(h.game.released, 0)
                self.assertEqual(sum(res.counts.values()), 0)
                self.assertEqual([k for k, _ in h.emitted], ['load_save_step', 'load_save_end'])

    def test_offline_frame_size_709_runs_normally(self):
        h = Harness()
        h.source = FakeSource(h.clock, image=np.zeros((709, 1280, 3), dtype=np.uint8))
        self.assertEqual(h.run().result, 'loaded')


# ---------------------------------------------------------------- 클릭 직전 재확인(P2-1)

class SlowReader(ReaderAdapter):
    """읽기가 느린 reader: 읽을 때마다 가짜 시계를 slow_ms만큼 진행한다. slow_after번째 호출부터 느리다."""

    def __init__(self, game, clock, slow_ms=600, rows_slow_after=0, menu_slow_after=0):
        super().__init__(game)
        self.clock = clock
        self.slow_ns = int(slow_ms * 1_000_000)
        self.rows_slow_after, self.menu_slow_after = rows_slow_after, menu_slow_after
        self.rows_calls = self.menu_calls = 0

    def menu(self, image, state):
        self.menu_calls += 1
        out = super().menu(image, state)
        if self.menu_calls > self.menu_slow_after:
            self.clock.ns += self.slow_ns
        return out

    def rows(self, image):
        self.rows_calls += 1
        out = super().rows(image)
        if self.rows_calls > self.rows_slow_after:
            self.clock.ns += self.slow_ns
        return out


class WorldReader(ReaderAdapter):
    """행 확인(띠·이웃 띠 차이·글자 재읽기)은 진짜 SaveListReader가 합성 목록 그림에서 한다(OCR만 WorldOcr 대역).
    확정(P4) 프레임의 그림은 confirm_img, 클릭 직전 새 프레임의 그림은 click_img다. 나머지(칸·강조·제목)는 가짜 게임이 낸다."""

    def __init__(self, game, spec, table, confirm_img, click_img, conf=95.0):
        super().__init__(game)
        self.ocr = WorldOcr(table, conf)
        self.real = SaveListReader(spec, self.ocr)
        self.confirm_img, self.click_img = confirm_img, click_img

    def row_strip(self, image, y):
        return self.real.row_strip(self.confirm_img, y)

    def row_neighbor_min(self, image, y):
        return self.real.row_neighbor_min(self.confirm_img, y)

    def row_diff(self, strip, image, y):
        return self.real.row_diff(strip, self.click_img, y)

    def row_recheck(self, image, y, name, when):
        return self.real.row_recheck(self.click_img, y, name, when)


class PreClickTest(unittest.TestCase):
    """클릭(mouse_left)은 보내기 직전의 새 프레임으로 화면 상태·강조를 다시 확인한 뒤에만 나간다."""

    def taps(self, h):
        return [i for i in h.game.sent if i.kind == 'tap']

    def assert_blocked(self, h, res, phase, why, clicks):
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'pre_click_mismatch', phase))
        self.assertEqual(res.read['pre_click']['why'], why)
        self.assertEqual(res.blocked_click, 'menu' if phase == 'p2' else 'row')        # 막힌 클릭: p2는 칸 클릭, p5는 행 클릭
        self.assertEqual(len(self.taps(h)), clicks)
        self.assertEqual(res.counts['mouse_left'], clicks)
        self.assertEqual(h.game.released, 1)                   # 입력(호버·메뉴 클릭)은 보냈으니 release_all은 한 번
        ends = [d for k, d in h.emitted if k == 'load_save_end']
        self.assertEqual(len(ends), 1)
        self.assertEqual(ends[0]['reason'], 'pre_click_mismatch')
        self.assertNotIn('blocked_click', ends[0])             # load_save_end 사건 데이터는 계약 그대로(matched 등에 안 섞는다)
        blocked =[d for k, d in h.emitted if k == 'load_save_step' and d['action'] == 'pre_click_blocked']
        self.assertEqual(len(blocked), 1)
        self.assertEqual(blocked[0]['detail']['why'], why)

    def test_a_slow_reader_makes_every_menu_sample_stale_so_no_click_goes_out(self):
        h = Harness()
        h.reader = SlowReader(h.game, h.clock, slow_ms=600)    # 읽기 600ms > sample_age 500
        res = h.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'phase_timeout', 'p1'))
        self.assertEqual(self.taps(h), [])
        self.assertGreaterEqual(res.read['stale_samples'], 1)

    def test_a_slow_reader_makes_every_row_sample_stale_so_the_row_click_never_goes_out(self):
        h = Harness()
        # 메뉴 읽기는 빠르게 두고(menu_slow_after 크게), 행 읽기는 P3의 안정 표본 3장까지 빠르다가 P4부터 느리다
        h.reader = SlowReader(h.game, h.clock, slow_ms=600, rows_slow_after=3, menu_slow_after=10 ** 9)
        res = h.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'phase_timeout', 'p4'))
        self.assertEqual(len(self.taps(h)), 1)                 # 칸 클릭만
        self.assertEqual(h.game.state, 'load_list')

    def test_a_reader_just_under_the_limit_still_works(self):
        h = Harness()
        h.reader = SlowReader(h.game, h.clock, slow_ms=400)
        self.assertEqual(h.run().result, 'loaded')

    def test_menu_highlight_gone_in_the_fresh_frame_blocks_the_menu_click(self):
        class Gone(ReaderAdapter):
            def menu_light(self, image, state):
                return 0.0, None, 0.0                          # 새 프레임에는 노란 강조가 없다
        h = Harness()
        h.reader = Gone(h.game)
        res = h.run()
        self.assert_blocked(h, res, 'p2', 'highlight', 0)
        self.assertEqual(h.game.state, 'pause_menu')

    def test_menu_highlight_shifted_in_the_fresh_frame_blocks_the_click_with_the_real_reader(self):
        # 클릭 직전 새 프레임의 menu_light를 진짜 SaveListReader가 합성 그림에서 잰다: 정위치만 통과, 0.25·0.4·0.5칸 밀리면 클릭 0
        class RealLight(ReaderAdapter):
            def __init__(self, game, spec, img):
                super().__init__(game)
                self.real, self.img = SaveListReader(spec, TextOcr()), img

            def menu_light(self, image, state):
                return self.real.menu_light(self.img, state)
        for shift in (10, 16, 20, -10, -20):
            with self.subTest(shift_px=shift):
                h = Harness(spec=card_spec())
                h.reader = RealLight(h.game, h.spec, menu_image(shift))
                self.assert_blocked(h, h.run(), 'p2', 'highlight', 0)
                self.assertEqual(h.game.state, 'pause_menu')
        h = Harness(spec=card_spec())
        h.reader = RealLight(h.game, h.spec, menu_image(0))
        self.assertEqual(h.run().result, 'loaded')
        h = Harness(spec=card_spec())                          # 정위치 + 이웃 칸에도 노란 줄: 클릭 0
        h.reader = RealLight(h.game, h.spec, menu_image(0, [(330, 332)]))
        self.assert_blocked(h, h.run(), 'p2', 'highlight', 0)

    def test_neighbor_cell_yellow_in_the_fresh_frame_blocks_the_click(self):
        class Both(ReaderAdapter):
            def menu_light(self, image, state):
                return 0.2, 0.515, 0.2                         # 이웃 칸도 노랗다
        h = Harness()
        h.reader = Both(h.game)
        self.assert_blocked(h, h.run(), 'p2', 'highlight', 0)

    def test_row_highlight_gone_in_the_fresh_frame_blocks_the_row_click(self):
        class Gone(ReaderAdapter):
            def row_light(self, image, y):
                return False                                   # 새 프레임에는 대상 줄만 강조된 상태가 아니다
        h = Harness()
        h.reader = Gone(h.game)
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'highlight', 1)      # 칸 클릭 1회, 행 클릭은 0회
        self.assertEqual(res.read['pre_click']['what'], 'row')
        self.assertAlmostEqual(res.read['pre_click']['y'], 0.45)
        self.assertEqual(h.game.state, 'load_list')

    def test_the_row_click_is_checked_on_the_target_y(self):
        seen = []

        class Spy(ReaderAdapter):
            def row_light(self, image, y):
                seen.append(y)
                return super().row_light(image, y)
        h = Harness()
        h.reader = Spy(h.game)
        self.assertEqual(h.run().result, 'loaded')
        self.assertEqual(len(seen), 1)
        self.assertAlmostEqual(seen[0], 0.45)

    # ---- 행 클릭 직전: 강조는 호버를 따라 같은 y에 남으니 그 줄의 내용(띠)이 확정 프레임과 같은지도 본다

    @staticmethod
    def _strip_reader(game, spec, confirm_img, click_img):
        class StripReader(ReaderAdapter):
            """띠는 진짜 SaveListReader가 합성 그림에서 만든다: 확정 프레임에는 confirm_img, 클릭 직전 프레임에는 click_img."""

            def __init__(self):
                super().__init__(game)
                self.real = SaveListReader(spec, TextOcr())

            def row_strip(self, image, y):
                return self.real.row_strip(confirm_img, y)

            def row_diff(self, strip, image, y):
                return self.real.row_diff(strip, click_img, y)
        return StripReader()

    def test_same_row_picture_passes_the_row_click(self):
        h = Harness()
        h.reader = self._strip_reader(h.game, h.spec, list_image([LINE_A]), list_image([LINE_A]))
        self.assertEqual(h.run().result, 'loaded')

    def test_a_tiny_change_in_the_row_picture_is_tolerated(self):
        h = Harness()
        h.reader = self._strip_reader(h.game, h.spec, list_image([LINE_A]), list_image([LINE_A, (900, 905, 310, 315)]))
        self.assertEqual(h.run().result, 'loaded')

    def test_a_big_content_change_when_the_list_moves_is_caught_by_the_strip_when_it_discriminates(self):
        # 확정 프레임: 대상 줄(LINE_A)과 그 아래 줄(LINE_B). 클릭 직전 프레임: 목록이 한 칸(row_h) 올라가 대상 y 자리에 LINE_B가 있다.
        # 강조(청록 띠)는 호버를 따라 같은 y에 그대로다. 줄 내용이 크게 다른 합성 그림이라 띠 비교가 구분한다(실게임 이웃 줄은 이보다 비슷하다:
        # 아래 test_list_moved_by_one_row_*가 현실 수준 그림으로 본다)
        h = Harness()
        confirm = list_image([LINE_A, (700, 1100, 378, 408)])
        click = list_image([(300, 700, 232, 262), LINE_B])
        h.reader = self._strip_reader(h.game, h.spec, confirm, click)
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_changed', 1)    # 칸 클릭 1회, 행 클릭은 0회
        self.assertGreater(res.read['pre_click']['diff'], 0.06)
        self.assertIs(res.read['strip_discriminates'], True)
        self.assertEqual(h.game.state, 'load_list')

    def test_same_highlight_color_but_changed_row_text_blocks_the_row_click(self):
        h = Harness()
        h.reader = self._strip_reader(h.game, h.spec, list_image([LINE_A]), list_image([LINE_B]))
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_changed', 1)
        self.assertGreater(res.read['pre_click']['diff'], 0.06)
        self.assertAlmostEqual(res.read['pre_click']['y'], 0.45)

    def test_missing_strip_blocks_the_row_click(self):
        class NoStrip(ReaderAdapter):
            def row_strip(self, image, y):
                return None                                    # 확정 프레임의 띠를 못 만들었다
        h = Harness()
        h.reader = NoStrip(h.game)
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_changed', 1)
        self.assertIsNone(res.read['pre_click']['diff'])

    def test_row_diff_limit_comes_from_the_spec(self):
        class Diff(ReaderAdapter):
            def row_diff(self, strip, image, y):
                return 0.07
        h = Harness()
        h.reader = Diff(h.game)
        self.assert_blocked(h, h.run(), 'p5', 'row_changed', 1)          # 0.07 > 0.01 (이웃 띠 차이는 가짜 게임이 0.5로 잰다)
        h = Harness(spec=make_spec(row_diff_max=0.1))
        h.reader = Diff(h.game)
        self.assertEqual(h.run().result, 'loaded')
        h = Harness(spec=make_spec(row_diff_max=0.07))                    # 상한과 같으면 통과
        h.reader = Diff(h.game)
        self.assertEqual(h.run().result, 'loaded')

    def test_the_strip_check_is_skipped_when_the_strip_cannot_tell_neighbors_apart(self):
        calls = []

        class Calibrated(ReaderAdapter):
            def row_neighbor_min(self, image, y):
                return 0.004                                   # 이웃과 띠가 거의 같다(0.01 이하)

            def row_diff(self, strip, image, y):
                calls.append(y)
                return 0.9                                     # 불러졌다면 막았을 값
        h = Harness()
        h.reader = Calibrated(h.game)
        res = h.run()
        self.assertEqual(res.result, 'loaded')                 # 띠 비교는 근거로 쓰지 않고 (가) 글자 재확인만으로 판정했다
        self.assertEqual(calls, [])
        self.assertIs(res.read['strip_discriminates'], False)
        self.assertEqual(res.read['strip_neighbor_min'], 0.004)

    def test_row_diff_is_asked_once_for_the_row_click_and_never_for_the_menu_click_or_verify(self):
        calls = []

        class Spy(ReaderAdapter):
            def row_diff(self, strip, image, y):
                calls.append((strip, y))
                return 0.0
        h = Harness()
        h.reader = Spy(h.game)
        self.assertEqual(h.run().result, 'loaded')
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][0], ('strip', 0.45))         # 확정 프레임에서 보관한 띠가 그대로 넘어온다
        calls.clear()
        h = Harness(req=VERIFY)
        h.reader = Spy(h.game)
        self.assertEqual(h.run().result, 'verified')
        self.assertEqual(calls, [])

    # ---- U3c P1: 목록이 한 줄 밀려도 강조(호버 y)는 그대로라 강조·띠 비교로는 못 막는다. 클릭 직전 그 줄만 다시 OCR로 읽어 이름·시각을 확인한다.
    # 아래는 진짜 SaveListReader가 현실 수준 합성 목록 그림(world_image)에서 띠·이웃 차이·글자 재읽기를 한다(OCR만 WorldOcr 대역)

    @staticmethod
    def _world(table=WORLD, shift=0.0, big=False, conf=95.0, spec=None, click=None, dy=0):
        spec = spec or world_spec()
        h = Harness(spec=spec)
        confirm = world_image(table, big=big)
        h.reader = WorldReader(h.game, spec, table, confirm,
                               world_image(table, shift, big, dy) if click is None else click, conf)
        return h

    def test_list_moved_by_one_row_blocks_the_row_click_with_the_real_reader(self):
        # 이웃 줄과 띠가 거의 같은 목록(이웃 차이 < row_diff_max): 띠 비교는 한 줄 밀림을 못 잡는다. 글자 재읽기만이 막는다
        for shift, other in ((1, 'ManualSave-4'), (-1, 'ManualSave-2'), (2, 'ManualSave-5'), (-2, 'ManualSave-1')):
            with self.subTest(shift=shift):
                h = self._world(shift=shift)
                res = h.run()
                self.assert_blocked(h, res, 'p5', 'row_text_mismatch', 1)       # 칸 클릭 1회, 행 클릭 0회
                self.assertEqual(res.read['pre_click']['detail'], 'none')
                self.assertEqual(res.read['pre_click']['read'][0]['name'], other)   # 대상 y 자리에서 다른 저장을 읽었다
                self.assertEqual(h.game.state, 'load_list')
                # (나) 자기 보정이 이 그림에서는 띠 비교가 이웃과 구분되지 않음을 알렸고, 띠 차이로는 실제로 못 막는 값이다
                self.assertIs(res.read['strip_discriminates'], False)
                self.assertLess(res.read['strip_neighbor_min'], 0.01)
                real = h.reader.real
                diff = real.row_diff(real.row_strip(world_image(WORLD), 0.45), world_image(WORLD, shift), 0.45)
                self.assertLess(diff, 0.01)

    def test_list_moved_by_half_a_row_blocks_the_row_click(self):
        res_h = self._world(shift=0.5)
        res = res_h.run()
        self.assert_blocked(res_h, res, 'p5', 'row_text_mismatch', 1)

    def test_a_text_line_pushed_away_from_the_cursor_blocks_the_click(self):
        # 글자 줄이 커서(0.45 = 324 px)에서 2*y_tol(0.012 = 8.6 px)과 반 줄(0.051 = 37 px) 사이로 밀렸다: 0.15줄(11 px)·0.3줄(22 px)
        # 강조는 커서에 붙어 그대로이고 이름·시각은 대상과 같아도(밀린 줄이 대상 줄 자신이다) 클릭하지 않는다
        for dy in (11, -11, 22, -22):
            with self.subTest(dy=dy):
                h = self._world(dy=dy)
                res = h.run()
                self.assert_blocked(h, res, 'p5', 'row_text_mismatch', 1)
                self.assertEqual((res.read['pre_click']['detail'], res.read['pre_click']['read']), ('none', []))
                self.assertEqual(h.game.state, 'load_list')

    def test_the_recheck_tolerance_around_the_cursor_is_two_y_tol(self):
        for dy, ok in ((0, True), (8, True), (-8, True), (9, False), (-9, False)):          # 8 px = 0.0111 <= 0.012 < 9 px = 0.0125
            with self.subTest(dy=dy):
                h = self._world(dy=dy)
                res = h.run()
                if ok:
                    self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
                else:
                    self.assert_blocked(h, res, 'p5', 'row_text_mismatch', 1)

    @staticmethod
    def _p4_rows_read_below_the_cursor(dy, spy):
        """P4의 행 읽기는 줄 중심을 커서 y보다 0.0055(y_tol 0.006 안) 아래로 읽는다. 글자 줄은 그림에서 dy px 아래에 있다."""
        class Shifted(WorldReader):
            def rows(self, image):
                rows, hl = super().rows(image)
                if self.game.cursor and abs(self.game.cursor[0] - 0.5) < 1e-9:       # 커서가 행 줄로 올라간 뒤(P4)
                    moved = [FakeRow(r.name, r.name_conf, r.when, r.time_conf, r.y + 0.0055) for r in rows]
                    return moved, next((m for r, m in zip(rows, moved) if r == hl), None)
                return rows, hl

            def row_strip(self, image, y):
                spy.append(('strip', y))
                return super().row_strip(image, y)

            def row_neighbor_min(self, image, y):
                spy.append(('nb', y))
                return super().row_neighbor_min(image, y)
        h = Harness(spec=world_spec())
        h.reader = Shifted(h.game, h.spec, WORLD, world_image(WORLD), world_image(WORLD, dy=dy))
        return h

    def test_the_recheck_is_based_on_the_cursor_y_so_the_allowed_gap_does_not_add_up_to_three_y_tol(self):
        # P4 확정 행이 커서에서 0.0055(y_tol 안) 벗어났다. 재확인 기준이 그 행 y(0.4555)였다면 글자 줄이 커서에서 0.0167(12 px) 벗어나도
        # 기준에서는 0.0111이라 통과해 누적 허용이 약 3*y_tol(0.0175)이 된다. 커서 y(0.45) 기준이면 2*y_tol(0.012)에서 끊긴다
        spy = []
        h = self._p4_rows_read_below_the_cursor(12, spy)
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_text_mismatch', 1)
        self.assertAlmostEqual(res.read['pre_click']['y'], 0.45)             # 재확인 y는 P4 행(0.4555)이 아니라 커서
        self.assertAlmostEqual(res.matched['y'], 0.4555)                      # 확정 행 자체는 읽은 y 그대로 기록한다
        # 같은 어긋남이 한 쪽으로만 있는 경우도 마찬가지로 허용 안에서는 통과한다(8 px = 0.0111)
        h = self._p4_rows_read_below_the_cursor(8, [])
        self.assertEqual(h.run().result, 'loaded')
        # 확정 프레임의 줄 띠·이웃 띠도 커서 y 기준으로 쟀다(클릭 직전 재확인과 같은 기준)
        self.assertTrue(spy)
        for _kind, y in spy:
            self.assertAlmostEqual(y, 0.45)

    def test_an_unmoved_list_passes_the_text_recheck_and_clicks(self):
        h = self._world()
        res = h.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertEqual(h.game.state, 'loading')
        self.assertIs(res.read['strip_discriminates'], False)  # 띠 비교 없이 글자 재읽기만으로 판정해도 정상 경로는 통과한다
        self.assertEqual(h.reader.ocr.word_calls, 1)           # 행 클릭 직전에 한 번만 읽는다(칸 클릭에는 읽지 않는다)
        self.assertIsNone(res.blocked_click)

    def test_same_name_with_another_time_or_another_name_with_the_same_time_is_not_the_target(self):
        for label, moved in (('시각이 다름', (NAME, (2026, 12, 4, 12, 23))), ('이름이 편집 거리 1', ('ManualSave-30', WHEN)),
                             ('이름이 다름', ('ManualSave-4', WHEN))):
            with self.subTest(label):
                table = list(WORLD)
                table[3] = moved
                h = self._world(table=table, shift=1)
                res = h.run()
                self.assert_blocked(h, res, 'p5', 'row_text_mismatch', 1)
                self.assertEqual(res.read['pre_click']['read'][0]['name'], moved[0])

    def test_low_confidence_in_the_recheck_blocks_the_row_click(self):
        h = self._world(conf=70.0)                             # 카드 min_conf 80 미만
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_text_mismatch', 1)
        self.assertEqual(res.read['pre_click']['detail'], 'low_conf')

    def test_an_unreadable_row_in_the_recheck_blocks_the_row_click(self):
        h = self._world(click=np.zeros((720, 1280, 3), dtype=np.uint8))      # 그 줄에서 글자를 하나도 못 읽는다(빈 결과)
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_recheck_failed', 1)
        self.assertEqual(res.read['pre_click']['detail'], 'no_words')

    def test_an_exception_in_the_recheck_blocks_the_row_click(self):
        class Boom(WorldReader):
            def row_recheck(self, image, y, name, when):
                raise RuntimeError('ocr died')
        h = self._world()
        h.reader = Boom(h.game, h.spec, WORLD, world_image(WORLD), world_image(WORLD))
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_recheck_failed', 1)
        self.assertEqual(res.read['pre_click']['detail'], 'error: RuntimeError')

    def test_a_slow_recheck_makes_the_fresh_frame_stale_and_blocks_the_row_click(self):
        class SlowRecheck(WorldReader):
            delay_ms = 700

            def row_recheck(self, image, y, name, when):
                h.clock.ns += self.delay_ms * 1_000_000        # 글자 재읽기가 오래 걸린다(OCR 끝 시각 - 캡처 시각)
                return super().row_recheck(image, y, name, when)
        h = self._world()
        h.reader = SlowRecheck(h.game, h.spec, WORLD, world_image(WORLD), world_image(WORLD))
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_recheck_stale', 1)
        self.assertGreater(res.read['pre_click']['age_ms'], 500)
        SlowRecheck.delay_ms = 400                              # 한도 안이면 통과한다
        h = self._world()
        h.reader = SlowRecheck(h.game, h.spec, WORLD, world_image(WORLD), world_image(WORLD))
        self.assertEqual(h.run().result, 'loaded')

    def test_when_the_strip_discriminates_a_moved_list_is_caught_by_the_strip_first(self):
        # 이웃 줄 차이가 큰 목록(약 0.02~0.03, 실측 0.026~0.095 수준): row_diff_max 0.01로 띠 비교가 한 줄 밀림을 잡는다
        h = self._world(shift=1, big=True)
        res = h.run()
        self.assert_blocked(h, res, 'p5', 'row_changed', 1)
        self.assertIs(res.read['strip_discriminates'], True)
        self.assertGreater(res.read['strip_neighbor_min'], 0.01)
        self.assertGreater(res.read['pre_click']['diff'], 0.01)
        self.assertEqual(h.reader.ocr.word_calls, 0)           # 띠에서 막혔으니 글자는 읽지 않았다
        h = self._world(big=True)                               # 밀리지 않으면 띠도 글자도 통과한다
        self.assertEqual(h.run().result, 'loaded')

    def test_the_old_limit_0_06_would_not_have_stopped_a_neighbor_row(self):
        # 실측 이웃 줄 차이(0.026·0.035·0.036·0.037·0.044·0.054)는 0.06 아래다. 0.01이면 모두 구분 가능으로 보정되고 띠가 막는다
        for diff in (0.026, 0.035, 0.036, 0.037, 0.044, 0.054, 0.087, 0.094, 0.095):
            with self.subTest(diff=diff):
                self.assertGreater(diff, BASE_SPEC['row_diff_max'])
        for spec_max, blocked in ((0.06, False), (0.01, True)):
            class Neighbor(ReaderAdapter):
                def row_neighbor_min(self, image, y):
                    return 0.026
                def row_diff(self, strip, image, y):
                    return 0.026                                # 한 줄 밀려 이웃 줄이 그 자리에 온 띠 차이(실측 최소)
            h = Harness(spec=make_spec(row_diff_max=spec_max))
            h.reader = Neighbor(h.game)
            res = h.run()
            self.assertEqual(res.result == 'failed', blocked, spec_max)

    def test_the_text_recheck_is_asked_once_for_the_row_click_only(self):
        calls = []

        class Spy(ReaderAdapter):
            def row_recheck(self, image, y, name, when):
                calls.append((y, name, tuple(when)))
                return super().row_recheck(image, y, name, when)
        h = Harness()
        h.reader = Spy(h.game)
        self.assertEqual(h.run().result, 'loaded')
        self.assertEqual(len(calls), 1)
        self.assertAlmostEqual(calls[0][0], 0.45)
        self.assertEqual(calls[0][1:], (NAME, WHEN))           # 요청한 이름·시각으로 다시 읽는다
        calls.clear()
        h = Harness(req=VERIFY)
        h.reader = Spy(h.game)
        self.assertEqual(h.run().result, 'verified')
        self.assertEqual(calls, [])                            # 칸 클릭·확인만 하는 실행에는 글자 재확인이 없다

    def test_a_row_recheck_mismatch_from_the_fake_game_blocks_the_click(self):
        class Wrong(ReaderAdapter):
            def row_recheck(self, image, y, name, when):
                return False, {'why': 'row_text_mismatch', 'detail': 'none', 'read': []}
        h = Harness()
        h.reader = Wrong(h.game)
        self.assert_blocked(h, h.run(), 'p5', 'row_text_mismatch', 1)

    def test_a_recheck_without_why_is_still_a_text_mismatch(self):
        class Bare(ReaderAdapter):
            def row_recheck(self, image, y, name, when):
                return False, None
        h = Harness()
        h.reader = Bare(h.game)
        self.assert_blocked(h, h.run(), 'p5', 'row_text_mismatch', 1)

    def test_screen_changed_in_the_fresh_frame_blocks_the_click(self):
        h = Harness()
        orig = h.game.classify
        flip = {'on': False}

        class Flip(ReaderAdapter):
            n = 0

            def menu(self, image, state):
                out = super().menu(image, state)
                Flip.n += 1
                if Flip.n >= 2:                                # P1 확인 표본 둘을 읽은 뒤의 프레임부터 화면이 바뀐다
                    flip['on'] = True
                return out
        h.reader = Flip(h.game)
        h.game.classify = lambda image: ('quit_confirm', 0.97) if flip['on'] else orig(image)
        res = h.run()
        self.assert_blocked(h, res, 'p2', 'state', 0)
        self.assertEqual(res.read['pre_click']['state'], 'quit_confirm')

    def test_no_new_frame_blocks_the_click(self):
        h = Harness()

        class Freeze(ReaderAdapter):
            n = 0

            def menu(self, image, state):
                out = super().menu(image, state)
                Freeze.n += 1
                if Freeze.n >= 2:
                    h.source.frozen = True                     # 캡처가 멈췄다: 확인 프레임 뒤로 새 프레임이 없다
                return out
        h.reader = Freeze(h.game)
        res = h.run()
        self.assert_blocked(h, res, 'p2', 'no_new_frame', 0)

    def test_fresh_frame_too_old_blocks_the_click(self):
        class Slow(ReaderAdapter):
            def menu_light(self, image, state):
                h.clock.ns += 700_000_000                      # 가벼운 확인이 700ms 걸려 프레임이 낡았다
                return super().menu_light(image, state)
        h = Harness()
        h.reader = Slow(h.game)
        res = h.run()
        self.assert_blocked(h, res, 'p2', 'stale', 0)
        self.assertGreater(res.read['pre_click']['age_ms'], 500)

    def test_fresh_frame_size_off_blocks_the_click(self):
        h = Harness()

        class Shrink(ReaderAdapter):
            n = 0

            def menu(self, image, state):
                out = super().menu(image, state)
                Shrink.n += 1
                if Shrink.n >= 2:
                    h.source.image = np.zeros((360, 640, 3), dtype=np.uint8)   # 확인 뒤 창 크기가 바뀌었다
                return out
        h.reader = Shrink(h.game)
        self.assert_blocked(h, h.run(), 'p2', 'frame_size', 0)

    def test_pre_click_reader_error_is_a_read_error_without_click(self):
        class Boom(ReaderAdapter):
            def menu_light(self, image, state):
                raise RuntimeError('light failed')
        h = Harness()
        h.reader = Boom(h.game)
        res = h.run()
        self.assertEqual((res.result, res.reason), ('failed', 'read_error: RuntimeError'))
        self.assertEqual(self.taps(h), [])
        self.assertEqual(h.game.released, 1)
        self.assertEqual(res.blocked_click, 'menu')            # 재확인 읽기가 실패해 칸 클릭이 나가지 못했다

    def test_blocked_click_is_none_unless_the_pre_click_check_blocked_a_click(self):
        self.assertIsNone(LoadSaveResult('failed', 'x', 'p1').blocked_click)          # 필드 기본값
        res = Harness().run()
        self.assertEqual((res.result, res.blocked_click), ('loaded', None))
        h = Harness(game=FakeGame([], rows=make_rows(target_index=99)))              # 행이 없어 실패(클릭 재확인과 무관)
        res = h.run()
        self.assertEqual((res.result, res.blocked_click), ('failed', None))
        h = Harness(req=VERIFY)
        self.assertEqual(h.run().blocked_click, None)

    def test_blocked_click_names_the_menu_click_or_the_row_click(self):
        class Gone(ReaderAdapter):
            def menu_light(self, image, state):
                return 0.0, None, 0.0
        h = Harness()
        h.reader = Gone(h.game)
        self.assertEqual(h.run().blocked_click, 'menu')
        class NoRow(ReaderAdapter):
            def row_light(self, image, y):
                return False
        h = Harness()
        h.reader = NoRow(h.game)
        self.assertEqual(h.run().blocked_click, 'row')

    def test_event_during_the_pre_click_wait_stops_before_the_click(self):
        game = FakeGame([])
        h = Harness(game=game)
        calls = {'n': 0}

        class Evt(ReaderAdapter):
            def menu_light(self, image, state):
                calls['n'] += 1
                return super().menu_light(image, state)
        h.reader = Evt(game)
        h.events = lambda: ['operator_input'] if calls['n'] else []      # 재확인이 끝난 직후 사용자 입력이 보인다
        res = h.run()
        self.assertEqual((res.result, res.reason), ('stopped', 'operator_input'))
        self.assertEqual([i for i in game.sent if i.kind == 'tap'], [])

    def test_normal_run_has_no_blocked_event(self):
        h = Harness()
        h.run()
        self.assertEqual([d for k, d in h.emitted if k == 'load_save_step' and d['action'] == 'pre_click_blocked'], [])

    def test_verify_only_checks_the_menu_click_only(self):
        seen = []

        class Spy(ReaderAdapter):
            def row_light(self, image, y):
                seen.append(y)
                return super().row_light(image, y)
        h = Harness(req=VERIFY)
        h.reader = Spy(h.game)
        self.assertEqual(h.run().result, 'verified')
        self.assertEqual(seen, [])                             # 행 클릭이 없으니 행 재확인도 없다


class TitleWorldReader(ReaderAdapter):
    """제목 영역 비교는 진짜 SaveListReader가 합성 그림에서 한다: 가짜 게임이 load_list면 list_img, 아니면 after_img를 본 것으로 친다.
    loading_title가 있으면 loading 화면에서 OCR이 그 글자를 읽고, boom이면 loading 화면에서 제목 읽기가 예외를 던진다."""

    def __init__(self, game, spec, list_img, after_img, loading_title=None, boom=False):
        super().__init__(game)
        self.real = SaveListReader(spec, TextOcr())
        self.list_img, self.after_img = list_img, after_img
        self.loading_title, self.boom = loading_title, boom

    def _img(self):
        return self.list_img if self.game.state == 'load_list' else self.after_img

    def title_strip(self, image):
        return self.real.title_strip(self._img())

    def title_diff(self, ref, image):
        return self.real.title_diff(ref, self._img())

    def title(self, image):
        if self.game.state != 'load_list':
            if self.boom:
                raise RuntimeError('ocr died')
            if self.loading_title is not None:
                return self.loading_title
        return super().title(image)


class TitleEvidenceLoopTest(unittest.TestCase):
    """성공 판정의 '제목 안 보임'은 OCR 빈 문자열이 아니라 제목 영역의 화면 근거(마지막 load_list 프레임과의 차이 >= title_diff_min)로 센다."""

    @staticmethod
    def _list_img():
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        img[45:75, 200:400] = 255                              # 제목 rect(x 128~512, y 36~86) 안 글자 덩어리: 영역의 약 31%
        return img

    def _run(self, after_img, **kw):
        h = Harness()
        h.reader = TitleWorldReader(h.game, h.spec, self._list_img(), after_img, **kw)
        return h, h.run()

    def test_empty_ocr_with_an_unchanged_title_region_is_not_success(self):
        h, res = self._run(self._list_img())
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'confirm_dialog_suspected', 'p5'))
        self.assertEqual(res.counts['mouse_left'], 2)          # 칸 1 + 행 1, 더 누르지 않는다
        self.assertEqual(res.read['title_diff'], 0.0)
        self.assertEqual(h.game.state, 'loading')

    def test_a_greatly_changed_title_region_with_ocr_not_reading_it_is_success(self):
        h, res = self._run(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertGreater(res.read['title_diff'], 0.3)
        self.assertEqual(res.read['after_states'][-3:], [['loading', False]] * 3)

    def test_ocr_reading_load_game_is_visible_even_if_the_region_changed(self):
        h, res = self._run(np.zeros((720, 1280, 3), dtype=np.uint8), loading_title='LOAD GAME')
        self.assertEqual((res.result, res.reason), ('failed', 'confirm_dialog_suspected'))
        self.assertEqual(res.counts['mouse_left'], 2)

    def test_a_small_change_in_the_title_region_is_below_the_threshold(self):
        after = self._list_img()
        after[45:55, 200:210] = 0                              # 100 화소(영역의 0.5%)만 변했다: title_diff_min 0.05 미만
        h, res = self._run(after)
        self.assertEqual((res.result, res.reason), ('failed', 'confirm_dialog_suspected'))
        self.assertLess(res.read['title_diff'], 0.05)

    def test_a_title_read_exception_after_the_click_is_unknown_not_a_read_error(self):
        h, res = self._run(np.zeros((720, 1280, 3), dtype=np.uint8), boom=True)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'load_not_started', 'p5'))
        self.assertEqual(res.counts['mouse_left'], 2)


class ErrorHandlingTest(unittest.TestCase):
    def test_unexpected_exception_from_the_actuator_releases_and_ends_failed(self):
        game = FakeGame([])
        orig = game.send

        def flaky(intent):
            if len(game.sent) >= 3:
                raise RuntimeError('boom')
            return orig(intent)
        game.send = flaky
        h = Harness(game=game)
        res = h.run()
        self.assertEqual((res.result, res.reason), ('failed', 'error: RuntimeError'))
        self.assertEqual(game.released, 1)                     # 입력을 보냈으니 release_all
        ends = [d for k, d in h.emitted if k == 'load_save_end']
        self.assertEqual(len(ends), 1)
        self.assertEqual((ends[0]['result'], ends[0]['reason']), ('failed', 'error: RuntimeError'))
        self.assertEqual(h.emitted[-1][0], 'load_save_end')

    def test_exception_before_any_input_does_not_release_but_still_emits_the_end(self):
        class BeginFails(Harness):
            def emit(self, kind, data):
                if data.get('action') == 'begin':
                    raise ValueError('bus down')
                super().emit(kind, data)
        h = BeginFails()
        res = h.run()
        self.assertEqual((res.result, res.reason), ('failed', 'error: ValueError'))
        self.assertEqual(h.game.sent, [])
        self.assertEqual(h.game.released, 0)
        self.assertEqual([k for k, _ in h.emitted], ['load_save_end'])

    def test_exception_name_is_the_class_name(self):
        game = FakeGame([])

        def bad(intent):
            raise KeyError('x')
        game.send = bad
        h = Harness(game=game)
        self.assertEqual(h.run().reason, 'error: KeyError')

    def test_program_error_keeps_its_own_reason(self):
        h = Harness(spec=make_spec(max_mouse_left=1))
        res = h.run()
        self.assertTrue(res.reason.startswith('forbidden_intent'))

    def test_emit_failing_after_input_still_releases_before_ending(self):
        # 호버(입력)를 보낸 뒤 단계 사건 emit이 예외를 던진다(버스 장애): release_all이 먼저 실행되고 load_save_end는 나간다
        class StepEmitFails(Harness):
            def emit(self, kind, data):
                if kind == 'load_save_step' and data.get('action') == 'enter' and data.get('phase') == 'p2':
                    raise ValueError('bus down')
                super().emit(kind, data)
        h = StepEmitFails()
        res = h.run()
        self.assertEqual((res.result, res.reason), ('failed', 'error: ValueError'))
        self.assertGreater(len(h.game.sent), 0)
        self.assertEqual(h.game.released, 1)
        self.assertEqual([i for i in h.game.sent if i.kind == 'tap'], [])
        self.assertEqual(h.emitted[-1][0], 'load_save_end')

    def test_emit_failing_forever_still_releases_even_though_the_end_event_raises(self):
        class AllEmitFails(Harness):
            def emit(self, kind, data):
                if self.game.sent:                              # 입력이 나간 뒤로는 모든 emit이 실패한다(load_save_end 포함)
                    raise ValueError('bus down')
                super().emit(kind, data)
        h = AllEmitFails()
        with self.assertRaises(ValueError):
            h.run()
        self.assertEqual(h.game.released, 1)                    # 마지막 emit이 예외를 던져도 release_all은 이미 실행됐다

    def test_release_comes_before_the_final_events(self):
        order = []

        class Tracking(Harness):
            def emit(self, kind, data):
                order.append(kind if kind == 'load_save_end' else None)
                super().emit(kind, data)
        game = FakeGame([], rows=make_rows(target_index=99))   # 행이 없어 실패로 끝난다(입력은 보냈다)
        h = Tracking(game=game)
        orig = game.release_all
        game.release_all = lambda: (order.append('release'), orig())[1]
        h.run()
        self.assertEqual(order[-2:], ['release', 'load_save_end'])

    def test_normal_run_sends_no_escape(self):
        h = Harness()
        h.run()
        self.assertNotIn(('tap', 'escape'), h.intents())


# ---------------------------------------------------------------- 카드 max_down=30(사용자 12-07 허용): 이동 경로 안전 시험

DOWN_TAP = {'kind': 'key', 'key': 'down', 'ms': 80}
DOWN_WAIT = {'kind': 'wait', 'ms': 200}


def scroll_script(found_at, p3_over=None, **p4_over):
    """ScrollTest._screens와 같은 화면(down마다 다른 줄 5개 -> 서명이 바뀐다, found_at번째 down부터 대상 줄이 y=0.40)에 덮어쓰기를 얹는다.
    p3_over(steps, run, kw, d)는 있으면 P3 관측을 고친다(d는 지금까지 누른 down 수). p4_over는 P4 관측 덮어쓰기(기본은 대상 줄이 강조)."""
    def p3(steps, run, kw):
        d = steps.counts['down']
        rows = [row(name=f'AutoSave-{d}-{i}', when=(2026, 12, 4, 10, i), y=0.25 + 0.1 * i) for i in range(5)]
        if d >= found_at:
            rows.append(TARGET)
        kw = {**kw, 'rows': rows}
        return p3_over(steps, run, kw, d) if p3_over else kw
    return script_with(p3=p3, p4={'rows': [TARGET], 'row_hl': TARGET, **p4_over})


class ScrollSafetyStepsTest(unittest.TestCase):
    """단계 기계 수준: down으로 대상 줄이 나타난 뒤에도 기존 확인 절차를 처음부터 거치고, 어긋나면 입력 없이 끝난다."""

    def assert_idle_after_the_end(self, r, res):
        n = len(r.intents)
        for _ in range(10):
            r.tick()
        self.assertEqual(len(r.intents), n)                    # 끝난 뒤에는 어떤 입력도 더 나가지 않는다
        self.assertIs(r.result, res)

    # ---- (가) down 뒤 화면이 목록이 아니거나 제목이 load game이 아니면 즉시 끝난다

    def test_screen_leaving_the_list_after_a_down_ends_at_once_with_no_more_input(self):
        for state in ('gameplay', 'pause_menu', 'main_menu', 'unknown', 'quit_confirm', 'loading'):
            with self.subTest(state=state):
                r = Run(spec=make_spec(max_down=30),
                        script=scroll_script(99, lambda steps, run, kw, d: {**kw, 'state': state} if d >= 1 else kw))
                res = r.run(n=2000)
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'unexpected_state', 'p3'))
                self.assertEqual(r.keys(), ['down'])           # 키 목록이 그 down까지만
                self.assertEqual(res.counts, {'mouse_left': 1, 'down': 1, 'point': 2, 'move': 4, 'escape': 0})   # 클릭은 메뉴 칸 하나
                self.assertEqual(r.intents[-2:], [DOWN_TAP, DOWN_WAIT])
                self.assert_idle_after_the_end(r, res)

    def test_title_not_load_game_after_a_down_ends_at_once_with_no_more_input(self):
        for title in ('SAVE GAME', 'LOAD GAME SAVE', 'SETTINGS', '', None):
            with self.subTest(title=title):
                r = Run(spec=make_spec(max_down=30),
                        script=scroll_script(99, lambda steps, run, kw, d: {**kw, 'title': title} if d >= 1 else kw))
                res = r.run(n=2000)
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'title_mismatch', 'p3'))
                self.assertEqual(r.keys(), ['down'])
                self.assertEqual(res.counts, {'mouse_left': 1, 'down': 1, 'point': 2, 'move': 4, 'escape': 0})
                self.assertEqual(r.intents[-2:], [DOWN_TAP, DOWN_WAIT])
                self.assert_idle_after_the_end(r, res)

    def test_screen_leaving_the_list_after_the_second_down_stops_at_the_second_down(self):
        r = Run(spec=make_spec(max_down=30),
                script=scroll_script(99, lambda steps, run, kw, d: {**kw, 'state': 'gameplay'} if d >= 2 else kw))
        res = r.run(n=2000)
        self.assertEqual((res.reason, res.phase), ('unexpected_state', 'p3'))
        self.assertEqual(r.keys(), ['down', 'down'])
        self.assertEqual(res.counts['mouse_left'], 1)
        self.assert_idle_after_the_end(r, res)

    # ---- (나) 대상 줄이 down으로 나타난 뒤에도 안정 표본·강조·클릭 직전 재확인을 처음부터 거친다

    def test_a_target_that_just_appeared_is_not_hovered_until_stable_reads_samples(self):
        for reads in (2, 3, 4):
            with self.subTest(stable_reads=reads):
                def count_seen(steps, run, kw, d):
                    if d >= 2 and steps.wants(run.t):          # 대상 줄이 보이는 표본(두 번째 down 뒤)
                        run.seen = getattr(run, 'seen', 0) + 1
                    return kw
                r = Run(spec=make_spec(max_down=5, stable_reads=reads), script=scroll_script(2, count_seen))
                log = []                                       # (대상 줄이 보인 표본 수, 지금까지 나간 point 수)
                while r.result is None and r.n < 2000 and r.steps.phase != 'p4':
                    r.tick()
                    log.append((getattr(r, 'seen', 0), r.n_kind('point')))
                self.assertEqual(r.steps.phase, 'p4')
                self.assertEqual(r.steps.counts['down'], 2)
                hover_at = next(n for n, (_seen, points) in enumerate(log) if points == 3)     # 칸 1 + 중립 1 + 행 1
                self.assertEqual(log[hover_at][0], reads)      # 호버는 stable_reads번째 표본에서만 나간다
                shown = [(seen_n, points) for seen_n, points in log[:hover_at] if seen_n >= 1]
                self.assertEqual({seen_n for seen_n, _points in shown}, set(range(1, reads)))   # 1..reads-1번째 표본을 실제로 거쳤고
                self.assertTrue(all(points == 2 for _seen_n, points in shown))                  # 그동안 행 호버(3번째 point)는 없었다
                self.assertEqual((r.intents[-4]['x'], r.intents[-4]['y']), (0.5, 0.40))

    def test_a_target_seen_for_fewer_than_stable_reads_samples_is_never_hovered(self):
        def flicker(steps, run, kw, d):
            if d == 2 and steps.wants(run.t):
                run.s2 = getattr(run, 's2', 0) + 1
            if d >= 2 and (d >= 3 or getattr(run, 's2', 0) > 2):       # 두 번째 down 뒤 표본 둘만 보이고 사라진다
                return {**kw, 'rows': kw['rows'][:-1]}
            return kw
        r = Run(spec=make_spec(max_down=4), script=scroll_script(2, flicker))
        res = r.run(n=2000)
        self.assertGreaterEqual(r.s2, 3)                       # 보였다 사라진 표본까지 실제로 거쳤다
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_not_found', 'p3'))
        self.assertEqual([i for i in r.intents if i['kind'] == 'point' and i['x'] == 0.5], [])     # 행 호버 0
        self.assertEqual(r.keys(), ['down'] * 4)               # 못 찾은 줄로 보고 계속 내려갔다
        self.assertEqual(res.counts['mouse_left'], 1)

    def test_another_row_highlighted_after_a_scroll_retries_once_then_fails_without_row_click(self):
        for label, hl in (('첫 줄', OTHERS[0]), ('이웃 줄', OTHERS[1]), ('강조 없음', None)):
            with self.subTest(highlight=label):
                r = Run(spec=make_spec(max_down=5), script=scroll_script(2, row_hl=hl))
                res = r.run(n=2000)
                self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_not_highlighted', 'p4'))
                self.assertEqual(r.keys(), ['down', 'down'])
                self.assertEqual(res.counts, {'mouse_left': 1, 'down': 2, 'point': 4, 'move': 8, 'escape': 0})   # 칸 1 + 중립 1 + 행 2(재시도 1)
                self.assert_idle_after_the_end(r, res)

    def test_after_a_scroll_the_row_click_still_needs_two_highlight_reads(self):
        seen = []
        base = scroll_script(2)

        def script(steps, run):
            if steps.phase == 'p4' and steps.wants(run.t):
                seen.append(run.n_kind('mouse_left'))          # 이 P4 표본을 읽기 전까지 나간 클릭 수
            return base(steps, run)
        r = Run(spec=make_spec(max_down=5), script=script)
        res = r.run(n=2000)
        self.assertEqual(res.result, 'loaded')
        self.assertEqual(seen, [1, 1])                         # P4 표본 둘을 읽는 동안 행 클릭은 아직 없다(칸 클릭 1만)
        self.assertEqual(res.counts['mouse_left'], 2)

    # ---- (다) 30회 안에 못 찾으면 down 30회 뒤 입력 없이 실패한다

    def test_thirty_downs_without_the_row_fail_with_row_not_found_and_no_more_input(self):
        r = Run(spec=make_spec(max_down=30), script=scroll_script(99))
        res = r.run(n=3000)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_not_found', 'p3'))
        self.assertEqual(r.keys(), ['down'] * 30)              # 정확히 30회
        self.assertEqual(res.counts, {'mouse_left': 1, 'down': 30, 'point': 2, 'move': 4, 'escape': 0})   # 클릭은 메뉴 칸 하나, escape 0
        self.assertEqual(r.intents[-2:], [DOWN_TAP, DOWN_WAIT])    # 마지막 입력은 30번째 down과 그 대기
        self.assertEqual(r.n_kind('mouse_left'), 1)
        self.assertEqual([i for i in r.intents if i['kind'] == 'point' and i['x'] == 0.5], [])     # 행 호버 0
        self.assert_idle_after_the_end(r, res)

    # ---- (라) 키보드 선택 강조와 마우스 호버 강조가 어긋나면 행 클릭은 나가지 않는다

    def test_highlight_not_on_the_hovered_target_row_blocks_the_row_click(self):
        cases = (('키보드 선택 줄(첫 줄)', OTHERS[0]), ('키보드 선택 줄(이웃 줄)', OTHERS[1]),
                 ('이름은 같지만 호버 위치와 다른 y', row(y=0.50)), ('이름은 같지만 y_tol 밖', row(y=0.41)),
                 ('강조가 없다', None))
        for label, hl in cases:
            with self.subTest(highlight=label):
                r = Run(spec=make_spec(max_down=5), script=scroll_script(2, row_hl=hl))
                res = r.run(n=2000)
                self.assertEqual((res.result, res.reason), ('failed', 'row_not_highlighted'))
                self.assertEqual(r.n_kind('mouse_left'), 1)    # 메뉴 칸 클릭만, 행 클릭 0

    def test_highlight_on_the_target_row_clicks_it(self):
        for label, hl in (('정확히 대상 줄', TARGET), ('y_tol 안으로 같은 줄', row(y=0.404))):
            with self.subTest(highlight=label):
                r = Run(spec=make_spec(max_down=5), script=scroll_script(2, row_hl=hl))
                res = r.run(n=2000)
                self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
                self.assertEqual(r.n_kind('mouse_left'), 2)    # 메뉴 칸 + 행


class ScrollSlowLimitsTest(unittest.TestCase):
    """느린 OCR(표본 간격 550ms): down 한 번에 표본 3개 = 1650ms가 걸린다. p3 40초·list_dwell 45초 한도에 down 수 x 2000ms를 얹는 것(U3e)을
    잰다. down 30번이면 50초 넘게 걸려 옛 한도(p3 40초·list_dwell 45초)로는 끝까지 못 간다. 시계는 가짜(틱 간격)라 결정적이다."""

    SLOW_MS = 550

    def drive(self, r, n=3000):
        """끝날 때까지 틱을 돌리며 단계 진입 시각(p3)과 LOAD GAME 클릭 시각을 적는다."""
        self.p3_at = self.click_at = None
        while r.result is None and r.n < n:
            r.tick()
            if self.p3_at is None and r.steps.phase == 'p3':
                self.p3_at = r.t
            if self.click_at is None and r.n_kind('mouse_left') >= 1:
                self.click_at = r.t
        return r.result

    def test_thirty_downs_at_slow_reads_take_over_50_seconds_and_still_end_with_row_not_found(self):
        r = Run(spec=make_spec(max_down=30), script=scroll_script(99), step_ms=self.SLOW_MS)
        res = self.drive(r)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_not_found', 'p3'))
        self.assertEqual(r.keys(), ['down'] * 30)              # 정확히 30회, 시간 한도에 걸려 중간에 끝나지 않았다
        self.assertEqual(res.counts, {'mouse_left': 1, 'down': 30, 'point': 2, 'move': 4, 'escape': 0})
        self.assertGreater(r.t - self.p3_at, 50000)            # 옛 p3 한도(40초)를 한참 넘겼고
        self.assertGreater(r.t - self.click_at, 50000)         # 옛 list_dwell 한도(45초)도 넘겼다
        self.assertLess(r.t - self.p3_at, DEFAULT_LIMITS_MS['p3'] + 2000 * 30)

    def test_target_appearing_after_the_25th_down_at_slow_reads_still_loads(self):
        r = Run(spec=make_spec(max_down=30), script=scroll_script(25), step_ms=self.SLOW_MS)
        res = self.drive(r)
        self.assertEqual((res.result, res.reason, res.phase), ('loaded', 'loading_seen', 'p5'))
        self.assertEqual(r.keys(), ['down'] * 25)              # 25번째 down 뒤 대상이 나타나 멈췄다
        self.assertEqual(res.counts['mouse_left'], 2)          # 메뉴 칸 + 행
        self.assertGreater(r.t - self.p3_at, DEFAULT_LIMITS_MS['p3'])           # P3를 40초 넘게 지나 P4로 갔고
        self.assertGreater(r.t - self.click_at, DEFAULT_LIMITS_MS['list_dwell'])    # LOAD GAME 클릭 뒤 45초도 넘겨 로딩을 봤다

    def test_without_any_down_the_old_p3_limit_still_applies(self):
        # 대상 줄 y가 계속 흔들려 안정이 안 되면 down은 한 번도 나가지 않는다 -> 얹히는 시간이 0이라 40초 근처에서 끝나야 한다
        def jitter(steps, run, kw):
            run.j = getattr(run, 'j', 0) + (1 if steps.wants(run.t) else 0)
            return {**kw, 'rows': [row(y=0.40 if run.j % 2 else 0.45)]}
        r = Run(spec=make_spec(max_down=30), script=script_with(p3=jitter), step_ms=self.SLOW_MS)
        res = self.drive(r)
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_unstable', 'p3'))
        self.assertEqual(r.keys(), [])
        self.assertEqual(res.counts['down'], 0)
        spent = r.t - self.p3_at
        self.assertGreater(spent, DEFAULT_LIMITS_MS['p3'])
        self.assertLessEqual(spent, DEFAULT_LIMITS_MS['p3'] + self.SLOW_MS)


class ScrollSafetyLoopTest(unittest.TestCase):
    """루프(run_load_save + FakeGame) 수준: 실제 입력 통로·클릭 직전 재확인과 함께 같은 안전을 본다."""

    @staticmethod
    def taps(h):
        return [i.key for i in h.game.sent if i.kind == 'tap']

    # ---- (가)

    def test_game_leaving_the_list_on_a_down_ends_with_no_more_input(self):
        for after in ({'after_state': 'gameplay'}, {'after_state': 'pause_menu'}, {'after_title': 'SAVE GAME'}):
            with self.subTest(after=after):
                game = DriftingGame([], rows=make_rows(target_index=8), **after)
                h = Harness(spec=make_spec(max_down=30), game=game)
                res = h.run()
                reason = 'title_mismatch' if 'after_title' in after else 'unexpected_state'
                self.assertEqual((res.result, res.reason, res.phase), ('failed', reason, 'p3'))
                self.assertEqual(self.taps(h), ['mouse_left', 'down'])     # 메뉴 칸 클릭 하나와 down 하나, 그 뒤는 없다
                self.assertEqual(game.sent[-1].key, 'down')
                self.assertEqual(res.counts, {'mouse_left': 1, 'down': 1, 'point': 2, 'move': 4, 'escape': 0})
                self.assertEqual(game.released, 1)

    # ---- (나) 클릭 직전 재읽기 불일치

    def test_text_recheck_mismatch_after_a_scroll_blocks_the_row_click(self):
        class ShiftsAtRecheck(ReaderAdapter):
            def row_recheck(self, image, y, name, when):
                self.game.offset += 1                          # 강조 확인 뒤 클릭 직전 사이 목록이 한 줄 더 밀렸다
                return super().row_recheck(image, y, name, when)
        game = FakeGame([], rows=make_rows(target_index=8), scroll=True)
        h = Harness(spec=make_spec(max_down=10), game=game)
        h.reader = ShiftsAtRecheck(game)
        res = h.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'pre_click_mismatch', 'p5'))
        self.assertEqual(res.blocked_click, 'row')
        self.assertEqual(res.read['pre_click']['why'], 'row_text_mismatch')
        self.assertEqual(res.read['pre_click']['read'][0]['name'], 'AutoSave-9')   # 그 자리에는 다른 줄이 와 있다
        self.assertEqual(self.taps(h), ['mouse_left', 'down', 'down', 'down'])     # 행 클릭 0
        self.assertEqual(res.counts['mouse_left'], 1)
        self.assertEqual(res.counts['down'], 3)
        self.assertEqual(res.counts['escape'], 0)
        self.assertEqual(game.state, 'load_list')
        self.assertEqual(game.released, 1)
        blocked = [d for k, d in h.emitted if k == 'load_save_step' and d['action'] == 'pre_click_blocked']
        self.assertEqual(len(blocked), 1)

    def test_highlight_gone_in_the_fresh_frame_after_a_scroll_blocks_the_row_click(self):
        class Gone(ReaderAdapter):
            def row_light(self, image, y):
                return False                                   # 클릭 직전 새 프레임에서는 그 줄이 강조가 아니다
        game = FakeGame([], rows=make_rows(target_index=8), scroll=True)
        h = Harness(spec=make_spec(max_down=10), game=game)
        h.reader = Gone(game)
        res = h.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'pre_click_mismatch', 'p5'))
        self.assertEqual((res.blocked_click, res.read['pre_click']['why']), ('row', 'highlight'))
        self.assertEqual(self.taps(h), ['mouse_left', 'down', 'down', 'down'])
        self.assertEqual(res.counts['mouse_left'], 1)

    # ---- (다)

    def test_thirty_downs_through_the_loop_then_row_not_found(self):
        game = FakeGame([], rows=make_rows(target_index=99, n=45), scroll=True)
        h = Harness(spec=make_spec(max_down=30), game=game)
        res = h.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_not_found', 'p3'))
        self.assertEqual(self.taps(h), ['mouse_left'] + ['down'] * 30)       # 클릭은 메뉴 칸 하나, down 정확히 30회, escape 0
        self.assertEqual(res.counts, {'mouse_left': 1, 'down': 30, 'point': 2, 'move': 4, 'escape': 0})
        self.assertEqual((game.sent[-1].kind, game.sent[-1].key), ('tap', 'down'))   # 마지막 down 뒤 point·클릭·esc 없음
        self.assertEqual(game.offset, 30)
        self.assertEqual(game.state, 'load_list')              # 눌러서 빠져나오지 않는다
        self.assertEqual(game.released, 1)
        downs = [d for k, d in h.emitted if k == 'load_save_step' and d['action'] == 'down']
        self.assertEqual([d['detail']['n'] for d in downs], list(range(1, 31)))
        self.assertEqual(h.emitted[-1][1]['reason'], 'row_not_found')

    # ---- (라)

    def test_keyboard_selection_highlight_stays_on_another_row_so_no_row_click_goes_out(self):
        game = KeyboardSelectGame([], hover_takes_over=False, rows=make_rows(target_index=8))
        h = Harness(spec=make_spec(max_down=10), game=game)
        res = h.run()
        self.assertEqual((res.result, res.reason, res.phase), ('failed', 'row_not_highlighted', 'p4'))
        self.assertEqual(self.taps(h), ['mouse_left', 'down', 'down', 'down'])     # 행 클릭 0
        self.assertEqual(res.counts, {'mouse_left': 1, 'down': 3, 'point': 4, 'move': 8, 'escape': 0})
        self.assertEqual(game.state, 'load_list')
        self.assertEqual(game.released, 1)

    def test_hover_taking_over_the_highlight_from_the_keyboard_selection_clicks_the_target_row(self):
        game = KeyboardSelectGame([], hover_takes_over=True, rows=make_rows(target_index=8))
        h = Harness(spec=make_spec(max_down=10), game=game)
        res = h.run()
        self.assertEqual((res.result, res.reason), ('loaded', 'loading_seen'))
        self.assertEqual(self.taps(h), ['mouse_left', 'down', 'down', 'down', 'mouse_left'])
        self.assertEqual(game.state, 'loading')


class DriftingGame(FakeGame):
    """down을 누르면 화면이 바뀌는 가짜 게임: after_state면 그 상태로 나가고, after_title이면 목록 제목이 그 글자로 읽힌다."""

    def __init__(self, trace, after_state=None, after_title=None, **kw):
        super().__init__(trace, scroll=True, **kw)
        self.after_state, self.after_title = after_state, after_title

    def send(self, intent):
        out = super().send(intent)
        if intent.kind == 'tap' and intent.key == 'down' and self.after_state is not None:
            self.state = self.after_state
        return out

    def title(self, image):
        if self.after_title is not None and self.offset >= 1:
            return self.after_title
        return super().title(image)


class KeyboardSelectGame(FakeGame):
    """down을 누르면 보이는 첫 줄이 키보드 선택(강조)이 된다. hover_takes_over면 마우스 호버(point·move)가 그 강조를 넘겨받고,
    아니면 키보드 선택 강조가 호버와 무관하게 첫 줄에 남는다."""

    def __init__(self, trace, hover_takes_over, **kw):
        super().__init__(trace, scroll=True, **kw)
        self.takes_over = hover_takes_over
        self.kb = None

    def send(self, intent):
        out = super().send(intent)
        if intent.kind == 'tap' and intent.key == 'down':
            self.kb = 0
        elif intent.kind in ('point', 'move') and self.takes_over:
            self.kb = None
        return out

    def _hl(self):
        if self.kb is not None:
            vis = self.visible()
            return vis[self.kb] if vis else None
        return super()._hl()


if __name__ == '__main__':
    unittest.main()
