"""threat_replay 시험. W3a: 합성 타임라인으로 M1·M2·M3 정의(artifacts/scratch-20261205/input_conflicts.py:76-96과 같음),
전투 창·빼는 구간, M4·M5·M7, 명령줄을 고정한다. W3b: 실제 사이버펑크 카드와 합성 타임라인·빈 프레임 파일에 가짜 신호 함수를 넣어
제어기 재생(발사 문, 돌파 선점, 탐지 융합)과 M6·M8·V1을 본다.
시험: python -m unittest agent.tests.test_threat_replay"""
import contextlib
import io
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from agent.bt import TickContext
from agent.contracts import MAX_MOVE, Belief, Blackboard, Intent, Observation, null_emit
from agent.harness.recorder import frame_name
from agent.runtime.mission_combat import CHEVRON_HIT_MS, CHEVRON_STREAK, _config
from agent.spikes import threat_replay
from agent.spikes.threat_replay import (CARD_PATH, ControllerReplay, Ev, acts_from, apply_cuts, branch_namer, card_reader,
                                        combat_windows, controller_markdown, controller_session, crouch_double_taps,
                                        engage_baseline, fire_latency, fire_violations, hostile_evidence, intent_metrics,
                                        invariant_metrics, load_timeline, look_commands, main, move_key_reversals, owners_per_second,
                                        read_timeline, replay_segments, run_metrics, signal_agreement, yaw_reversals)
from agent.world.gamecard import GameCard

T0 = 84_000_000_000_000


def intent(kind, key=None, dx=0, tag='look', ms=0) -> dict:
    return {'kind': kind, 'key': key, 'ms': ms, 'dx': dx, 'dy': 0, 'tag': tag}


def move(t, dx, tag='look'):
    return (t, intent('move', dx=dx, tag=tag))


def hold(t, key, tag='ctrl'):
    return (t, intent('hold', key=key, tag=tag, ms=300))


def tap(t, key, tag='x'):
    return (t, intent('tap', key=key, tag=tag, ms=80))


def times(pairs) -> list:
    return [(p.t, q.t) for p, q in pairs]


def ev(t, kind, **data) -> Ev:
    return Ev(t, kind, data)


class YawReversalTest(unittest.TestCase):
    def test_threshold_is_95_and_small_moves_do_not_break_neighbors(self):
        acts = acts_from([move(0.0, 95), move(0.25, -94), move(0.5, -95)])
        self.assertEqual(times(yaw_reversals(acts)), [(0.0, 0.5)])
        self.assertEqual(yaw_reversals(acts_from([move(0.0, 95), move(0.5, -94)])), [])

    def test_one_second_is_inclusive(self):
        self.assertEqual(len(yaw_reversals(acts_from([move(1.0, 200), move(2.0, -200)]))), 1)
        self.assertEqual(yaw_reversals(acts_from([move(1.0, 200), move(2.25, -200)])), [])

    def test_only_neighbors_with_opposite_sign(self):
        acts = acts_from([move(0.0, 200), move(0.25, 200), move(0.5, -200), move(0.75, 200)])
        self.assertEqual(times(yaw_reversals(acts)), [(0.25, 0.5), (0.5, 0.75)])

    def test_macro_other_kinds_and_missing_dx_are_ignored(self):
        acts = acts_from([move(0.0, 200),
                          move(0.1, -900, tag='macro'),
                          (0.2, intent('hold', key='a', dx=-900)),
                          (0.3, {'kind': 'move', 'dx': None, 'tag': 'look'}),
                          (0.4, intent('release', key='w')),
                          (0.5, intent('point', dx=-900)),
                          move(0.75, 200)])
        self.assertEqual([a.t for a in acts], [0.0, 0.2, 0.3, 0.75])
        self.assertEqual(yaw_reversals(acts), [])

    def test_branch_or_tag_does_not_matter(self):
        acts = acts_from([move(0.0, 200, tag='route'), move(0.5, -200, tag='look')])
        self.assertEqual(len(yaw_reversals(acts)), 1)


class KeyPairTest(unittest.TestCase):
    def test_move_keys_look_back_within_one_second_and_count_once_per_hold(self):
        acts = acts_from([hold(0.0, 'a'), hold(0.25, 'a'), hold(0.75, 'd'), hold(1.0, 'a')])
        self.assertEqual(times(move_key_reversals(acts)), [(0.25, 0.75), (0.75, 1.0)])

    def test_other_axis_in_between_taps_and_old_holds(self):
        self.assertEqual(times(move_key_reversals(acts_from([hold(0.0, 'w'), hold(0.25, 'd'), hold(1.0, 's')]))),
                         [(0.0, 1.0)])
        self.assertEqual(move_key_reversals(acts_from([hold(0.0, 'w'), hold(1.25, 's')])), [])
        self.assertEqual(move_key_reversals(acts_from([hold(0.0, 'w'), tap(0.5, 's')])), [])

    def test_crouch_pairs_are_neighbors_within_two_seconds(self):
        acts = acts_from([tap(0.0, 'c'), (1.0, intent('release', key='c')), tap(2.0, 'c'), tap(4.25, 'c'),
                          tap(4.5, 'c', tag='macro'), tap(5.0, 'c')])
        self.assertEqual(times(crouch_double_taps(acts)), [(0.0, 2.0), (4.25, 5.0)])


class WindowTest(unittest.TestCase):
    def test_combat_and_all_counts(self):
        # 창 안의 쌍 하나, 창 끝을 걸친 쌍 하나, 창 밖의 쌍 하나
        records = [move(2.0, 200), move(2.5, -200), move(9.75, 200), move(10.25, -200), move(20.0, 200),
                   move(20.5, -200)]
        m = intent_metrics(acts_from(records), [(1.0, 10.0)])
        self.assertEqual(m['m1_yaw_reversals'], {'combat': 1, 'all': 3})
        self.assertEqual(m['acts'], {'combat': 3, 'all': 6})
        self.assertNotIn('branches', m['m4_owners'])

    def test_pairs_do_not_cross_windows(self):
        m = intent_metrics(acts_from([move(1.0, 200), move(1.5, -200)]), [(0.0, 1.25), (1.375, 3.0)])
        self.assertEqual(m['m1_yaw_reversals'], {'combat': 0, 'all': 1})

    def test_open_window_closes_at_last_event_and_cut_removes_its_share(self):
        events = [ev(0.0, 'session_start'), ev(10.0, 'combat_start'), ev(20.0, 'combat_end'),
                  ev(30.0, 'combat_start'), ev(50.0, 'combat_start_other'), ev(100.0, 'x')]
        self.assertEqual(combat_windows(events), [(10.0, 20.0), (30.0, 100.0)])
        windows = combat_windows(events, [(40.0, 1e9)])
        self.assertEqual(engage_baseline(events, windows, [(40.0, 1e9)])['combat_s'], 20.0)
        self.assertEqual(combat_windows(events, [(25.0, 1e9)]), [(10.0, 20.0)])

    def test_cuts_are_inclusive(self):
        events = [ev(0.0, 'a'), ev(5.0, 'b'), ev(6.0, 'c'), ev(7.0, 'd')]
        self.assertEqual([e.kind for e in apply_cuts(events, [(5.0, 6.0)])], ['a', 'd'])


class OwnerTest(unittest.TestCase):
    def test_tags_and_branches(self):
        events = [ev(5.0, 'hit_turn'), ev(8.0, 'engage_start'), ev(9.0, 'engage_end')]
        acts = acts_from([move(5.0, 300), hold(5.5, 'w', tag='forward'),
                          move(8.25, 50), tap(8.5, 'mouse_left', tag='fire')])
        tags = owners_per_second(acts)
        self.assertEqual((tags['seconds'], tags['multi'], tags['max']), (2, 2, 2))
        branches = owners_per_second(acts, branch_namer(events))
        self.assertEqual((branches['seconds'], branches['multi']), (2, 1))   # look과 fire는 둘 다 engage
        self.assertEqual(branches['dist'], {'1': 1, '2': 1, '3': 0, '4+': 0})
        self.assertEqual([branch_namer(events)(a) for a in acts], ['hit_turn', 'route', 'engage', 'engage'])


class EngageTest(unittest.TestCase):
    def test_duration_is_clipped_to_combat_and_reasons_are_counted(self):
        events = [ev(0.0, 'session_start'), ev(10.0, 'combat_start'),
                  ev(12.0, 'engage_start'), ev(14.0, 'engage_end', reason='halted', by='lost'),
                  ev(20.0, 'engage_start'), ev(21.0, 'engage_end', reason='lost'),
                  ev(28.0, 'engage_start'), ev(30.0, 'combat_end'),
                  ev(31.0, 'engage_end', reason='halted', by='preempted'),
                  ev(40.0, 'engage_start'), ev(41.0, 'engage_end', reason='halted', by='lost')]
        cuts = [(39.0, 45.0)]
        m = engage_baseline(events, combat_windows(events, cuts), cuts)
        self.assertEqual((m['combat_s'], m['engage_s'], m['engage_ratio']), (20.0, 5.0, 0.25))
        self.assertEqual((m['engages'], m['lost'], m['halted_lost']), (3, 1, 1))
        self.assertEqual(m['reasons'], {'halted/lost': 1, 'halted/preempted': 1, 'lost': 1})
        self.assertEqual(m['lost_per_min'], 6.0)


def red(t):
    return (t, {'reticle_state': 'red'})


class LatencyTest(unittest.TestCase):
    def test_red_needs_two_close_samples(self):
        obs = [red(0.0), (0.5, {'reticle_state': 'none'}), red(1.0), red(3.0), red(3.5)]
        self.assertEqual(hostile_evidence(obs), [(3.5, 'red')])

    def test_aligned_marks_only_and_not_under_cyan(self):
        skull = {'enemy_seen': True, 'enemy_yaw': 5.0, 'enemy_pitch': -5.0}
        obs = [(0.0, {**skull, 'enemy_yaw': 5.5}), (0.5, {**skull, 'reticle_state': 'cyan'}),
               (1.0, {'enemy_chevron': True, 'enemy_chevron_yaw': 1.0, 'enemy_chevron_pitch': 1.0}), (1.5, skull)]
        self.assertEqual(hostile_evidence(obs), [(1.0, 'chevron_raw'), (1.5, 'skull')])

    def test_first_fire_per_window_and_early_fire(self):
        obs = [red(1.0), red(1.5), red(11.0), red(11.5)]
        acts = acts_from([tap(0.5, 'mouse_left', tag='draw'), tap(2.0, 'mouse_left', tag='fire'),
                          hold(10.5, 'mouse_left', tag='fire')])
        m = fire_latency(obs, acts, [(0.0, 5.0), (10.0, 15.0), (20.0, 25.0)])
        self.assertEqual([r['delay_ms'] for r in m['windows']], [500, -1000, None])
        self.assertEqual((m['measured'], m['median_ms'], m['fire_first'], m['no_evidence'], m['no_fire']),
                         (1, 500, 1, 1, 1))


def write_session(root: Path, name: str, rows) -> Path:
    session = root / name
    session.mkdir()
    lines = [json.dumps({'t_ns': T0 + int(t * 1e9), 'src': 'bt', 'kind': kind, 'session': name, 'data': data})
             for t, kind, data in rows]
    (session / 'timeline.jsonl').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return session


ROWS = [(0.0, 'session_start', {}), (1.0, 'combat_start', {}),
        (2.0, 'observation', {'signals': {'reticle_state': 'red'}}),
        (2.5, 'observation', {'signals': {'reticle_state': 'red'}}),
        (3.0, 'intent', intent('move', dx=300)), (3.5, 'intent', intent('move', dx=-300)),
        (3.75, 'intent', intent('tap', key='mouse_left', tag='fire')),
        (4.0, 'combat_end', {}),
        (188.0, 'intent', intent('move', dx=300)), (188.5, 'intent', intent('move', dx=-300)),
        (200.0, 'session_end', {})]


class SessionTest(unittest.TestCase):
    def test_load_is_relative_to_first_event(self):
        with tempfile.TemporaryDirectory() as tmp:
            events = load_timeline(write_session(Path(tmp), 's', ROWS))
        self.assertEqual((events[0].t, events[-1].t), (0.0, 200.0))
        m = run_metrics(events)
        self.assertEqual(m['m1_yaw_reversals'], {'combat': 1, 'all': 2})
        self.assertEqual(m['m7_fire_latency']['red_or_skull']['median_ms'], 1250)

    def test_command_line_applies_known_session_cut(self):
        with tempfile.TemporaryDirectory() as tmp:
            session = write_session(Path(tmp), '20261206-023956', ROWS)
            out, md = Path(tmp) / 'r.json', Path(tmp) / 'r.md'
            with contextlib.redirect_stdout(io.StringIO()) as printed:
                code = main([str(session), '--out', str(out), '--md', str(md)])
            run = json.loads(out.read_text(encoding='utf-8'))['runs'][0]
            table = md.read_text(encoding='utf-8')
        self.assertEqual(code, 0)
        self.assertEqual((run['label'], run['m1_yaw_reversals']), ('73차', {'combat': 1, 'all': 1}))
        self.assertIn('| 73차 |', table)
        self.assertEqual(printed.getvalue(), table)

    def test_missing_timeline_is_exit_2(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(main([tmp]), 2)


# ---------------------------------------------------------------- W3b: 제어기 재생

STEP_NS = 100_000_000                                  # 프레임·틱 간격
SKULL_RED = {'reticle_state': 'red', 'enemy_seen': True, 'enemy_yaw': 0.0, 'enemy_pitch': 0.0}


def frame_signals(k: int, fight: dict) -> dict:
    """k번째 프레임(k/10초)의 가짜 신호. 전투는 1.0~3.0초이고 그동안 fight를 덮어쓴다."""
    on = 10 <= k <= 30
    out = {'combat': on, 'combat_frac': 0.7 if on else 0.0, 'reticle_state': 'unknown', 'hit_confirm': False,
           'enemy_seen': False, 'enemy_count': 0, 'enemy_x': 0.5, 'enemy_y': 0.5, 'enemy_yaw': None, 'enemy_pitch': None,
           'enemy_cover': False, 'enemy_cover_yaw': None, 'enemy_chevron': False, 'enemy_chevron_x': -1.0,
           'enemy_chevron_y': -1.0, 'hit_direction_deg': None, 'hp': 150, 'hp_read': 150, 'ammo_mag': 30,
           'ammo_reserve': 90, 'in_vehicle': False, 'weapon_drawn': True, 'area_hostile': False}
    if on:
        out.update(fight)
    return out


def reader_for(fight: dict):
    """controller_session의 reader_factory: 파일 이름의 frame_id로 가짜 신호를 준다(그림은 읽지 않는다)."""
    return lambda: lambda path: frame_signals(int(path.stem.split('_')[1]), fight)


def write_fight(root: Path, extra=()) -> Path:
    """5초, 10 Hz 틱·빈 프레임 파일, 전투 1.0~3.0초인 세션."""
    rows = [(0.0, 'session_start', {}),
            (0.0, 'belief_change', {'from': 'unknown', 'to': 'gameplay', 'state_class': 'gameplay', 'version': 1,
                                    'confidence': 0.9}),
            (1.0, 'combat_start', {}), (3.0, 'combat_end', {})]
    rows += [(k / 10, 'tick_stats', {}) for k in range(51)]
    rows += list(extra)
    session = write_session(root, 's', sorted(rows, key=lambda r: r[0]))
    (session / 'frames').mkdir()
    for k in range(51):
        (session / 'frames' / frame_name(T0 + k * STEP_NS, k)).write_bytes(b'')
    return session


def write_targets(folder: Path) -> None:
    item = {'box': [0.45, 0.5, 0.55, 0.8], 'score': 0.9, 'aim': [0.5, 0.6], 'yaw_deg': 0.0, 'pitch_deg': 0.0,
            'label': 'person'}
    frames = [{'file': frame_name(T0 + k * STEP_NS, k), 'frame_id': k, 't_ns': T0 + k * STEP_NS, 'frame_w': 1280,
               'frame_h': 720, 'items': [item]} for k in range(51)]
    (folder / 'replay_s.json').write_text(json.dumps({'session': 's', 'hfov_deg': 80, 'frames': frames}), encoding='utf-8')


class ReplayBase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.card = GameCard.load(CARD_PATH)

    def setUp(self):
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('QA_THREAT', None)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def run_session(self, fight, extra=(), targets=False) -> dict:
        session = write_fight(self.root, extra)
        if targets:
            write_targets(self.root)
        return controller_session(session, self.card, self.root if targets else None, reader_factory=reader_for(fight))

    def replay(self, fight, extra=()) -> ControllerReplay:
        session = write_fight(self.root, extra)
        t0, events = read_timeline(session)
        replay = ControllerReplay(self.card, t0, events, session / 'frames', None)
        os.environ['QA_THREAT'] = '1'
        replay.segment(0.0, 5.0, [e.t for e in events if e.kind == 'tick_stats'], reader_for(fight)())
        return replay


class ControllerSessionTest(ReplayBase):
    def test_red_and_skull_fire_without_gate_or_invariant_violations(self):
        recorded = [(1.5, 'intent', intent('tap', key='mouse_left', tag='fire')),
                    (1.4, 'observation', {'frame_id': 14, 'signals': {'combat': True, 'reticle_state': 'cyan',
                                                                      'enemy_seen': True}})]
        run = self.run_session(SKULL_RED, recorded)
        control = run['controller']
        self.assertEqual((control['bt_errors'], control['last_error']), (0, None))
        gate = control['m6_gate']
        self.assertEqual((gate['violations'], gate['outside_evidence'], gate['bad']), (0, 0, []))
        self.assertGreaterEqual(gate['modes'].get('tap', 0), 1)             # 첫 관측은 빨강 연속 1: 해골 탭
        self.assertGreaterEqual(gate['modes'].get('hold', 0), 1)
        self.assertGreaterEqual(control['fires'].get('hold', 0), 1)
        eight = control['m8_invariants']
        self.assertEqual(eight['violations'], 0)
        self.assertLessEqual(eight['max_press_ms'], 280)
        self.assertGreater(control['m5_track']['track_ratio'], 0.9)
        self.assertEqual(control['ctrl_end_reasons'], {'combat_off': 1})
        self.assertEqual(control['m7_fire_latency']['red_or_skull']['median_ms'], 100)
        self.assertEqual(run['baseline']['m7_same_observations']['red_or_skull']['median_ms'], 500)
        v1 = run['v1_signal_agreement']
        self.assertEqual((v1['exact'], v1['signals']['combat']['agree'], v1['signals']['reticle_state']['agree']), (1, 1, 0))
        self.assertEqual((run['targets'], run['v2_fusion']['fused'], run['v2_fusion']['rate']), (None, None, None))
        self.assertIn('| 항목 | s 기준선 | s 제어기 |', controller_markdown([run]))
        self.assertNotIn('QA_THREAT', os.environ)

    def test_off_center_target_turns_once_per_frame_and_never_fires(self):
        run = self.run_session({'enemy_seen': True, 'enemy_yaw': 20.0, 'enemy_pitch': 0.0, 'enemy_x': 0.7})
        control = run['controller']
        self.assertEqual(control['m6_gate']['commands'], 0)
        self.assertEqual(control['m8_invariants']['max_looks_per_frame'], 1)
        self.assertEqual(control['m8_invariants']['violations'], 0)
        self.assertEqual(control['m1_yaw_reversals']['combat'], 0)

    def test_hit_from_behind_is_one_look_command_even_when_split(self):
        run = self.run_session({'hit_direction_deg': 170.0})
        eight = run['controller']['m8_invariants']
        self.assertEqual((eight['max_looks_per_frame'], eight['violations']), (1, 0))

    def test_a_shot_behind_the_safety_gate_is_reported(self):
        with mock.patch.object(threat_replay, 'fire_block', lambda ctx: 'closed'):
            run = self.run_session(SKULL_RED)
        gate = run['controller']['m6_gate']
        self.assertGreater(gate['violations'], 0)
        self.assertEqual(gate['reasons']['safety_gate'], gate['commands'])

    def test_skull_on_detector_box_counts_as_fused(self):
        run = self.run_session(SKULL_RED, targets=True)
        self.assertEqual(run['v2_fusion']['rate'], 1.0)
        self.assertGreater(run['v2_fusion']['skull'], 0)
        self.assertEqual(run['controller']['m6_gate']['violations'], 0)

    def test_detector_box_alone_is_tracked_but_never_fired_at(self):
        run = self.run_session({}, targets=True)
        control = run['controller']
        self.assertEqual((control['m6_gate']['commands'], control['fires']), (0, {}))
        self.assertGreater(control['m5_track']['track_ratio'], 0)

    def test_recorded_breakaway_preempts_the_controller(self):
        replay = self.replay(SKULL_RED, [(1.95, 'breakaway_start', {}), (2.55, 'breakaway_end', {})])
        times = [f['t'] for f in replay.fires]
        self.assertTrue(any(t < 1.95 for t in times))
        self.assertFalse(any(1.95 <= t <= 2.55 for t in times))
        self.assertTrue(any(t > 2.55 for t in times))
        self.assertEqual([e.data['reason'] for e in replay.events if e.kind == 'ctrl_end'], ['preempted', 'combat_off'])
        self.assertEqual(replay.bt_errors, 0)

    def test_body_yaw_is_the_sum_of_recorded_mouse_moves(self):
        session = write_fight(self.root, [(1.2, 'input_sent', {'key': None, 'dx': 379}),
                                          (1.3, 'input_sent', {'key': 'w', 'dx': 0}),
                                          (1.4, 'input_sent', {'key': None, 'dx': -79})])
        t0, events = read_timeline(session)
        replay = ControllerReplay(self.card, t0, events, session / 'frames', None)
        self.assertEqual(replay.look_total, [379, 300])


class CardReaderTest(unittest.TestCase):
    def test_real_card_functions_run_on_a_black_frame(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / frame_name(T0, 1)
            Image.new('RGB', (1280, 720)).save(path)
            signals = card_reader(GameCard.load(CARD_PATH))(path)
        for key in ('combat', 'enemy_seen', 'reticle_state', 'hit_direction_deg'):
            self.assertIn(key, signals)
        self.assertIsNot(signals['combat'], True)
        self.assertIsNot(signals['enemy_seen'], True)


class FireViolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.card = GameCard.load(CARD_PATH)

    def ctx(self, age_ms=0.0, **signals):
        sig = {'combat': True, 'reticle_state': 'red', 'enemy_seen': True, 'enemy_yaw': 0.0, 'enemy_pitch': 0.0,
               'enemy_x': 0.5, 'enemy_y': 0.5, **signals}
        bb = Blackboard({'belief': Belief('gameplay', 'gameplay', 0, 1, 1.0), 'obs': Observation(10**9, 1, 'gameplay', 1.0, sig),
                         'frame_age_ms': age_ms, 'reticle_red_streak': {'n': 2, 'frame_id': 1}})
        return TickContext(bb, bb.snapshot(), 10**9, None, null_emit, {'card': self.card})

    def check(self, ctx, kind, **kw):
        return fire_violations(ctx, _config(ctx), kind, **kw)

    def test_clean_inputs_have_no_violation(self):
        self.assertEqual(self.check(self.ctx(), 'hold'), [])
        self.assertEqual(self.check(self.ctx(), 'tap'), [])

    def test_cyan_and_missing_evidence(self):
        ctx = self.ctx(reticle_state='cyan', enemy_seen=False)
        self.assertEqual(self.check(ctx, 'hold'), ['cyan', 'no_red'])
        self.assertEqual(self.check(ctx, 'tap'), ['cyan', 'no_marker'])

    def test_screen_and_frame_age(self):
        self.assertIn('not_gameplay', self.check(self.ctx(combat=False), 'hold'))
        self.assertEqual(self.check(self.ctx(age_ms=500.0), 'hold'), ['stale_frame'])

    def test_turn_press_and_intervals(self):
        self.assertEqual(self.check(self.ctx(), 'hold', turn_deg=2.5, pressed=True, since_end_ms=20.0),
                         ['turn', 'pressing', 'hold_gap'])
        self.assertEqual(self.check(self.ctx(), 'tap', since_fire_ms=0.0), ['tap_interval'])

    def test_chevron_tap_needs_streak_hp_recent_hit_and_two_degrees(self):
        base = {'reticle_state': 'unknown', 'enemy_seen': False, 'enemy_chevron': True, 'enemy_chevron_yaw': 0.0,
                'enemy_chevron_pitch': 0.0, 'enemy_chevron_x': 0.5, 'enemy_chevron_y': 0.45, 'hp': 100}

        def run(n=2, hit=True, **sig):
            ctx = self.ctx(**{**base, **sig})
            ctx.bb.set('chevron_track', {'frame_id': 1, 'n': n})
            if hit:
                ctx.bb.set('hit_ns', 10**9)
            ctx = TickContext(ctx.bb, ctx.bb.snapshot(), ctx.now_ns, None, null_emit, ctx.services)
            return self.check(ctx, 'tap')

        self.assertEqual(run(), [])
        self.assertEqual(run(n=1), ['no_marker'])
        self.assertEqual(run(hit=False), ['hit_old'])
        self.assertEqual(run(hp=None), ['no_hp'])
        self.assertEqual(run(enemy_chevron_yaw=3.0), ['marker_off'])
        on_box = ((0.0, 0.0, 0.9, (0.45, 0.4, 0.55, 0.8)),)             # 붙은 박스의 점만 2도 안이면 근거가 아니다
        ctx = self.ctx(**{**base, 'enemy_chevron_yaw': 3.0})
        ctx.bb.set('chevron_track', {'frame_id': 1, 'n': 2})
        ctx.bb.set('hit_ns', 10**9)
        ctx = TickContext(ctx.bb, ctx.bb.snapshot(), ctx.now_ns, None, null_emit, ctx.services)
        self.assertEqual(self.check(ctx, 'tap', dets=on_box), ['marker_off'])
        self.assertEqual((threat_replay.CHEVRON_STREAK, threat_replay.CHEVRON_HIT_MS), (CHEVRON_STREAK, CHEVRON_HIT_MS))

    def test_tap_needs_aligned_marker_after_own_turn_or_on_its_box(self):
        ctx = self.ctx(reticle_state='unknown', enemy_yaw=8.0)
        self.assertEqual(self.check(ctx, 'tap'), ['marker_off'])
        self.assertEqual(self.check(ctx, 'tap', moved=(4.0, 0.0)), [])
        self.assertEqual(self.check(ctx, 'tap', dets=((0.0, 0.0, 0.9, (0.45, 0.5, 0.55, 0.8)),)), [])


class ReplayHelperTest(unittest.TestCase):
    def test_segments_pad_merge_and_carve_cuts(self):
        self.assertEqual(replay_segments([(10.0, 20.0), (23.0, 30.0), (76.0, 255.0)], [(85.0, 1e9)]),
                         [(8.0, 32.0), (74.0, 85.0)])

    def test_invariants_count_double_looks_both_sides_and_long_presses(self):
        m = invariant_metrics(Counter({1: 1, 2: 2}), 1, [270.0, 281.0])
        self.assertEqual((m['violations'], m['frames_with_two_looks'], m['long_presses'], m['max_press_ms']), (3, 1, 1, 281.0))

    def test_chunks_of_one_wide_turn_are_one_look_command(self):
        def move(dx, dy=0):
            return Intent('move', dx=dx, dy=dy, tag='look')
        self.assertEqual(look_commands([move(MAX_MOVE), move(1411, 5)]), 1)
        self.assertEqual(look_commands([move(-MAX_MOVE), move(-MAX_MOVE), move(-10)]), 1)
        self.assertEqual(look_commands([move(100), move(100)]), 2)
        self.assertEqual(look_commands([]), 0)

    def test_agreement_matches_by_id_then_by_nearby_time(self):
        ms = 1_000_000
        processed = {10: (1000 * ms, {'combat': True}), 40: (1300 * ms, {'combat': False})}
        recorded = [(10, {'combat': True}), (11, {'combat': False}), (25, {'combat': True})]
        m = signal_agreement(recorded, processed, [(10, 1000 * ms), (40, 1300 * ms)])
        self.assertEqual((m['exact'], m['near'], m['unmatched']), (1, 1, 1))
        self.assertEqual((m['signals']['combat']['n'], m['signals']['combat']['agree']), (2, 1))


if __name__ == '__main__':
    unittest.main()
