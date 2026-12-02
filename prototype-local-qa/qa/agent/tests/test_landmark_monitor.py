"""LandmarkMonitor 시험. 실제 GameCard(아레나 카드에 출구 표지 규칙을 더한 것)와 LandmarkMemory를 쓰고,
사건은 가짜 emit으로 모은다. 마지막에 같은 프레임 열을 eval.landmark_eval.run_memory(녹화 채점이 쓰는 규칙)에 넣은 결과와 맞춘다."""
import ast
import copy
import inspect
import json
import math
import unittest
from pathlib import Path

from agent.contracts import EVENT_DATA, EVENT_KINDS, Belief, Observation, Pose
from agent.eval import landmark_eval
from agent.runtime import monitors
from agent.runtime.monitors import LandmarkMonitor
from agent.world.gamecard import GameCard
from agent.world.landmarks import LandmarkConfig, LandmarkMemory, project_to_plane

MS = 1_000_000
T0 = 5_000_000_000
NO_LOOK = -10**18
CARD_PATH = Path(__file__).resolve().parents[2] / 'games' / 'arena' / 'gamecard.json'
EXIT_SPEC = {'hsv_lo': [40, 100, 100], 'hsv_hi': [80, 255, 255], 'min_area': 0.005, 'height_m': 0.1}
TERMINAL_SPEC = {'hsv_lo': [85, 150, 80], 'hsv_hi': [100, 255, 255], 'min_area': 0.0003, 'height_m': 1.0}
CUE = {'u': 0.0, 'v': 0.25, 'area': 0.1, 'width': 0.1}
POSE = Pose(T0, 1.5, -2.0, 40.0)


def card_data(landmarks=True):
    d = json.loads(CARD_PATH.read_text(encoding='utf-8'))
    d['perception'].pop('landmarks', None)
    if landmarks:
        d['perception']['landmarks'] = {'exit': copy.deepcopy(EXIT_SPEC)}
    return d


def make_card(landmarks=True):
    return GameCard.from_dict(card_data(landmarks))


def make_two_kind_card():
    d = card_data()
    d['perception']['landmarks']['terminal'] = copy.deepcopy(TERMINAL_SPEC)
    return GameCard.from_dict(d)


def make_obs(i, blob=CUE, t_ns=None):
    """프레임 i(100 ms 간격). blob이 None이면 단서가 없는 프레임."""
    t = T0 + i * 100 * MS if t_ns is None else t_ns
    return Observation(t, i, 'gameplay', 1.0, {'landmarks': {'exit': blob} if blob is not None else {}})


def make_snap(obs, pitch_units=0, state_class='gameplay'):
    return {'obs': obs, 'belief': Belief('s', state_class, 0, 1, 1.0), 'pitch_units': pitch_units}


class Rig:
    def __init__(self, card=None, memory=None, **kw):
        self.events = []
        self.memory = memory or LandmarkMemory()
        self.mon = LandmarkMonitor(card or make_card(), self.memory, lambda *e: self.events.append(e), **kw)

    def step(self, i, blob=CUE, pose=POSE, last_look=NO_LOOK, pitch_units=0, state_class='gameplay', t_ns=None,
             now_ns=None):
        obs = make_obs(i, blob, t_ns)
        return self.mon.update(make_snap(obs, pitch_units, state_class), pose, last_look,
                               obs.t_ns if now_ns is None else now_ns)


class RecordingTest(unittest.TestCase):
    def test_single_cue_frame_is_not_recorded_the_second_consecutive_one_is(self):
        r = Rig()
        self.assertEqual(r.step(0), {})
        self.assertIsNone(r.memory.get('exit'))
        cues = r.step(1)
        self.assertIsNotNone(r.memory.get('exit'))
        self.assertIn('exit', cues)

    def test_a_frame_without_cue_breaks_the_run(self):
        r = Rig()
        r.step(0)
        r.step(1, None)
        r.step(2)
        self.assertIsNone(r.memory.get('exit'))
        r.step(3)
        self.assertIsNotNone(r.memory.get('exit'))

    def test_same_frame_id_is_counted_once(self):
        r = Rig()
        r.step(0)
        r.step(0)
        self.assertIsNone(r.memory.get('exit'))
        self.assertEqual(r.mon.stats()['frames'], 1)
        r.step(1)
        r.step(1)
        self.assertEqual(r.memory.get('exit').frames, 1)
        self.assertEqual(r.mon.stats()['observed'], {'exit': 1})

    def test_not_gameplay_records_nothing_and_resets_the_run(self):
        r = Rig()
        r.step(0)
        r.step(1, state_class='menu')
        r.step(2, state_class='menu')
        self.assertIsNone(r.memory.get('exit'))
        self.assertEqual(r.mon.stats()['frames'], 1)
        r.step(3)                                              # 연속 횟수가 0으로 돌아갔으니 1장째
        self.assertIsNone(r.memory.get('exit'))
        r.step(4)
        self.assertIsNotNone(r.memory.get('exit'))

    def test_missing_belief_is_not_gameplay(self):
        r = Rig()
        obs = make_obs(0)
        r.mon.update({'obs': obs}, POSE, NO_LOOK, obs.t_ns)
        self.assertEqual(r.mon.stats()['frames'], 0)

    def test_no_obs_returns_the_cues_so_far(self):
        r = Rig()
        r.step(0)
        r.step(1)
        got = r.mon.update({'belief': Belief('s', 'gameplay', 0, 1, 1.0)}, POSE, NO_LOOK, T0)
        self.assertEqual(set(got), {'exit'})


class SettleTest(unittest.TestCase):
    LOOK = T0 + 50 * MS

    def test_frame_right_after_a_look_is_skipped_and_keeps_the_run(self):
        r = Rig()
        r.step(0, last_look=self.LOOK - 1000 * MS)             # 쓴다: 단서 1장째
        r.step(1, None, last_look=self.LOOK)                   # t = T0 + 100 ms <= look + 150 ms: 건너뜀, 지우지 않는다
        self.assertEqual(r.mon.stats()['unsettled'], 1)
        r.step(3, last_look=self.LOOK)                         # t = T0 + 300 ms > T0 + 200 ms: 쓴다, 연속 2장째
        self.assertIsNotNone(r.memory.get('exit'))

    def test_frame_right_after_a_look_does_not_raise_the_run(self):
        r = Rig()
        r.step(0, last_look=self.LOOK - 1000 * MS)             # 쓴다: 1장째
        r.step(1, last_look=self.LOOK)                         # 건너뜀(단서가 있어도 올리지 않는다)
        self.assertIsNone(r.memory.get('exit'))
        r.step(3, last_look=self.LOOK)                         # 쓴다: 2장째에 적는다
        self.assertIsNotNone(r.memory.get('exit'))
        self.assertEqual(r.mon.stats()['frames'], 2)

    def test_exactly_settle_ms_after_the_look_is_still_unsettled(self):
        r = Rig()
        look = T0 + 1000 * MS
        r.step(0, t_ns=look + 150 * MS, last_look=look)
        self.assertEqual((r.mon.stats()['frames'], r.mon.stats()['unsettled']), (0, 1))
        r.step(1, t_ns=look + 150 * MS + 1, last_look=look)
        self.assertEqual((r.mon.stats()['frames'], r.mon.stats()['unsettled']), (1, 1))


class PositionTest(unittest.TestCase):
    def direct(self, pose, u, v, pitch_deg, height=0.1):
        cam = make_card().camera()
        return project_to_plane(pose.x, pose.z, pose.yaw, u, v, pitch_deg, cam['hfov_deg'], cam['vfov_deg'],
                                cam['eye_m'], height)

    def test_recorded_position_is_project_to_plane_with_pitch_from_units(self):
        blob = {'u': 0.3, 'v': 0.2, 'area': 0.05, 'width': 0.1}
        r = Rig()
        r.step(0, blob, pitch_units=250)
        cues = r.step(1, blob, pitch_units=250)
        lx, lz, dist, heading = self.direct(POSE, 0.3, 0.2, 25.0)       # 1도당 10 단위: 250 -> 25도
        lm = r.memory.get('exit')
        self.assertAlmostEqual(lm.x, lx, places=9)
        self.assertAlmostEqual(lm.z, lz, places=9)
        self.assertAlmostEqual(lm.dist, dist, places=9)
        c = cues['exit']
        self.assertEqual((c['x'], c['z'], c['dist'], c['heading']), (lx, lz, dist, heading))
        # pitch 0과는 다른 자리다(pitch_units가 실제로 쓰였다)
        self.assertNotAlmostEqual(lx, self.direct(POSE, 0.3, 0.2, 0.0)[0], places=3)

    def test_pose_argument_is_used(self):
        other = Pose(T0, -4.0, 3.0, 130.0)
        a, b = Rig(), Rig()
        for i in (0, 1):
            a.step(i, pose=POSE)
            b.step(i, pose=other)
        pa, pb = a.memory.get('exit'), b.memory.get('exit')
        self.assertNotAlmostEqual(pa.x, pb.x, places=3)
        want = self.direct(other, 0.0, 0.25, 0.0)
        self.assertAlmostEqual(pb.x, want[0], places=9)
        self.assertAlmostEqual(pb.z, want[1], places=9)
        self.assertAlmostEqual(pa.dist, pb.dist, places=9)      # 같은 거리. 좌표가 달라 끝자리는 다를 수 있다

    def test_cue_above_the_horizon_is_unprojectable(self):
        r = Rig()
        up = {'u': 0.0, 'v': -0.3, 'area': 0.1, 'width': 0.1}
        r.step(0, up)
        r.step(1, up)
        r.step(2, up)
        self.assertIsNone(r.memory.get('exit'))
        self.assertEqual(r.mon.stats()['unprojectable'], 2)
        self.assertEqual(r.mon.stats()['observed'], {'exit': 0})
        self.assertEqual(r.events, [])
        self.assertEqual(r.step(3, up), {})


class TerminalPositionTest(unittest.TestCase):
    def test_terminal_at_the_screen_center_with_the_view_tilted_25_degrees(self):
        card = make_two_kind_card()
        upd = card.control('look')['units_per_degree']
        eye = card.camera()['eye_m']
        r = Rig(card=card)
        blob = {'u': 0.0, 'v': 0.0, 'area': 0.05, 'width': 0.1}

        def frame(i):
            obs = Observation(T0 + i * 100 * MS, i, 'gameplay', 1.0, {'landmarks': {'terminal': blob}})
            return r.mon.update(make_snap(obs, pitch_units=25 * upd), POSE, NO_LOOK, obs.t_ns)
        frame(0)
        cue = frame(1)['terminal']
        # 화면 가운데 시선은 pitch 25도 아래로 향해 눈높이 eye에서 단말기 높이 1.0 m의 면을 수평 (eye - 1.0) / tan(25도)에서 만난다
        want = (eye - TERMINAL_SPEC['height_m']) / math.tan(math.radians(25.0))
        self.assertAlmostEqual(want, 1.287, places=3)
        self.assertAlmostEqual(cue['dist'], want, places=9)
        self.assertAlmostEqual(cue['heading'], POSE.yaw, places=9)        # u가 0이면 방위는 자세의 yaw다
        lm = r.memory.get('terminal')
        self.assertAlmostEqual(lm.dist, want, places=9)
        self.assertAlmostEqual(lm.x, POSE.x + want * math.sin(math.radians(POSE.yaw)), places=9)
        self.assertAlmostEqual(lm.z, POSE.z + want * math.cos(math.radians(POSE.yaw)), places=9)


class MultiKindRunTest(unittest.TestCase):
    """연속 횟수는 종류마다 따로 센다(exit와 terminal이 카드에 함께 있을 때)."""

    def setUp(self):
        self.r = Rig(card=make_two_kind_card())
        self.found = lambda *kinds: {k: dict(CUE) for k in kinds}
        self.i = 0

    def step(self, *kinds):
        obs = Observation(T0 + self.i * 100 * MS, self.i, 'gameplay', 1.0, {'landmarks': self.found(*kinds)})
        self.i += 1
        return self.r.mon.update(make_snap(obs), POSE, NO_LOOK, obs.t_ns)

    def test_only_the_kind_seen_twice_in_a_row_stands_in_the_cues(self):
        self.assertEqual(self.step('exit', 'terminal'), {})
        self.assertEqual(set(self.step('exit')), {'exit'})                # exit만 2장째, terminal은 연속이 끊겼다
        self.assertIsNone(self.r.memory.get('terminal'))
        self.assertEqual(set(self.step('terminal')), {'exit'})            # terminal은 1장째, exit은 끊겼다
        self.assertEqual(set(self.step('terminal')), {'exit', 'terminal'})   # terminal이 2장째
        self.assertIsNotNone(self.r.memory.get('terminal'))

    def test_different_kinds_on_alternate_frames_never_make_a_run(self):
        for k in ('exit', 'terminal', 'exit', 'terminal', 'exit'):
            self.assertEqual(self.step(k), {})
        self.assertEqual(self.r.mon.stats()['observed'], {'exit': 0, 'terminal': 0})


class EventTest(unittest.TestCase):
    def run_frames(self, rig, n):
        """프레임 n장. 2번 프레임만 더 가까이(v가 큼)서 본다."""
        for i in range(n):
            blob = dict(CUE, v=0.5) if i == 2 else CUE
            rig.step(i, blob)

    def test_event_keys_equal_the_contract_fields(self):
        r = Rig()
        self.run_frames(r, 2)
        self.assertEqual(len(r.events), 1)
        src, kind, data = r.events[0]
        self.assertEqual((src, kind), ('world', 'landmark_seen'))
        self.assertIn('landmark_seen', EVENT_KINDS)
        self.assertEqual(set(data), set(EVENT_DATA['landmark_seen'].split(', ')))

    def test_first_sighting_of_a_seeded_landmark_emits_landmark_seen(self):
        seeded = (9.0, 9.0)
        memory = LandmarkMemory()
        memory.seed('exit', *seeded, 5)
        r = Rig(memory=memory)
        r.step(0)
        self.assertEqual(r.events, [])                         # 연속 2장이 돼야 적는다
        r.step(1)
        self.assertEqual(len(r.events), 1)
        src, kind, data = r.events[0]
        self.assertEqual((src, kind), ('world', 'landmark_seen'))
        self.assertEqual((data['cause'], data['episodes'], data['frames'], data['src']), ('moved', 1, 6, 'color'))
        cam = make_card().camera()
        lx, lz, _, _ = project_to_plane(POSE.x, POSE.z, POSE.yaw, CUE['u'], CUE['v'], 0.0, cam['hfov_deg'],
                                        cam['vfov_deg'], cam['eye_m'], EXIT_SPEC['height_m'])
        self.assertNotEqual((lx, lz), seeded)
        self.assertEqual((data['x'], data['z']), (round(lx, 2), round(lz, 2)))   # 미리 채운 값이 아니라 관측 값
        self.assertEqual(memory.get('exit').src, 'color')

    def test_first_is_new_closer_in_the_same_episode_is_moved(self):
        r = Rig()
        self.run_frames(r, 12)
        causes = [e[2]['cause'] for e in r.events]
        self.assertEqual(causes, ['new', 'moved'])             # 2번 프레임의 moved는 1초 안이라 11번 프레임(1초 뒤)에 낸다
        first, second = r.events[0][2], r.events[1][2]
        self.assertNotEqual((first['x'], first['z']), (second['x'], second['z']))   # 사건의 x·z는 표지 위치(가까이서 본 자리)다

    def test_event_position_is_the_remembered_one_rounded(self):
        r = Rig()
        r.step(0)
        r.step(1)
        r.step(2, dict(CUE, v=0.5))                            # moved지만 1초 안이라 사건은 아직 없다
        self.assertEqual(len(r.events), 1)
        for i in range(3, 11):
            r.step(i)
        cues = r.step(11)                                      # 1초 뒤: 창 안에 moved가 있었으니 cause는 moved
        lm = r.memory.get('exit')
        data = r.events[-1][2]
        self.assertEqual(len(r.events), 2)
        self.assertEqual(data['cause'], 'moved')
        self.assertEqual((data['x'], data['z']), (round(lm.x, 2), round(lm.z, 2)))
        self.assertEqual((data['frames'], data['episodes'], data['src']), (lm.frames, lm.episodes, lm.src))
        self.assertEqual((data['dist'], data['heading']),
                         (round(cues['exit']['dist'], 2), round(cues['exit']['heading'], 1)))

    def test_seen_is_at_most_once_per_second(self):
        r = Rig()
        self.run_frames(r, 24)                                 # 프레임 100 ms 간격(now = 프레임 시각)
        # new(1번), 2번의 moved는 1초 뒤인 11번 프레임에 moved로 나오고, 그 뒤 seen은 21번 프레임
        self.assertEqual([e[2]['cause'] for e in r.events], ['new', 'moved', 'seen'])
        self.assertEqual(r.mon.stats()['events'], 3)
        self.assertEqual(r.mon.stats()['observed'], {'exit': 23})

    def test_new_is_never_rate_limited_but_moved_is(self):
        r = Rig()
        r.step(0)
        r.step(1)                                              # new
        r.step(2, dict(CUE, v=0.5))                            # moved(0.1초 뒤): 내지 않는다
        r.step(3, dict(CUE, v=0.8))                            # moved(더 가까이): 내지 않는다
        self.assertEqual([e[2]['cause'] for e in r.events], ['new'])

    def test_approaching_emits_about_once_per_second_not_per_frame(self):
        r = Rig()
        where = []                                             # 프레임마다의 표지 위치(반올림)
        counts = []                                            # 프레임마다 지금까지 낸 사건 수
        for i in range(20):
            r.step(i, dict(CUE, v=0.15 + 0.02 * i))            # 프레임마다 더 가까워진다(약 13 m에서 3.7 m)
            lm = r.memory.get('exit')
            where.append((round(lm.x, 2), round(lm.z, 2)) if lm is not None else None)
            counts.append(len(r.events))
        self.assertEqual(r.mon.stats()['observed'], {'exit': 19})
        self.assertEqual(len(r.events), 2)                     # new 1건 + 1초 뒤(11번 프레임)에 한 건
        self.assertLess(len(r.events), 19 // 4)
        self.assertEqual(r.events[0][2]['cause'], 'new')
        last = r.events[-1][2]
        self.assertEqual(last['cause'], 'moved')               # 창 안에 moved가 있었다
        at = counts.index(2)                                   # 마지막 사건을 낸 프레임
        self.assertEqual(at, 11)
        self.assertEqual((last['x'], last['z']), where[at])    # 내는 시점의 표지 위치다
        self.assertNotEqual(where[at], where[-1])              # 그 뒤로도 표지는 더 움직였다

    def test_the_first_observation_of_a_new_episode_is_emitted_regardless_of_the_limit(self):
        r = Rig(emit_every_ms=10_000)                          # 제한 창이 에피소드 간격(2초)보다 길다
        r.step(0)
        r.step(1)                                              # new
        r.step(2)                                              # seen: 제한 안
        self.assertEqual([e[2]['cause'] for e in r.events], ['new'])
        for i in range(3, 30):
            r.step(i, None)                                    # 2.7초 끊긴다
        r.step(30)
        self.assertEqual(len(r.events), 1)                     # 연속 2장이 안 됐다
        r.step(31)                                             # 새 에피소드의 첫 관측
        self.assertEqual(len(r.events), 2)
        self.assertEqual(r.events[1][2]['episodes'], 2)
        r.step(32)                                             # 같은 에피소드의 다음 관측은 제한을 받는다
        self.assertEqual(len(r.events), 2)


class CuesTest(unittest.TestCase):
    def test_cue_format(self):
        r = Rig()
        r.step(0)
        cues = r.step(1)
        self.assertEqual(set(cues), {'exit'})
        c = cues['exit']
        self.assertEqual(set(c), {'t_ns', 'x', 'z', 'dist', 'heading', 'u', 'v', 'area'})
        self.assertEqual((c['t_ns'], c['u'], c['v'], c['area']), (T0 + 100 * MS, 0.0, 0.25, 0.1))

    def test_last_cue_stays_after_the_cue_disappears(self):
        r = Rig()
        r.step(0)
        first = r.step(1)['exit']
        for i in range(2, 40):
            got = r.step(i, None)
        self.assertEqual(got['exit'], first)
        self.assertEqual(got['exit']['t_ns'], T0 + 100 * MS)

    def test_cue_is_replaced_by_the_latest_observation(self):
        r = Rig()
        r.step(0)
        r.step(1)
        got = r.step(2, dict(CUE, v=0.5))['exit']
        self.assertEqual((got['t_ns'], got['v']), (T0 + 200 * MS, 0.5))

    def test_mutating_the_returned_dict_does_not_break_the_next_call(self):
        r = Rig()
        r.step(0)
        first = r.step(1)
        want = copy.deepcopy(first)
        first['exit']['x'] = 999.0
        first['other'] = {}
        first.pop('exit')
        again = r.step(2, None)
        self.assertEqual(again, want)
        self.assertIsNot(again, first)

    def test_always_a_new_dict(self):
        r = Rig()
        r.step(0)
        a = r.step(1)
        b = r.step(1)                                          # 같은 프레임: 값은 같고 겉 dict는 새것
        self.assertEqual(a, b)
        self.assertIsNot(a, b)
        self.assertIsNot(a['exit'], b['exit'])


class NoLandmarksTest(unittest.TestCase):
    def test_card_without_landmarks_always_returns_empty(self):
        r = Rig(card=make_card(landmarks=False))
        for i in range(5):
            self.assertEqual(r.step(i), {})
        self.assertEqual(r.events, [])
        self.assertIsNone(r.memory.get('exit'))
        self.assertEqual(r.mon.stats()['events'], 0)


class SourceTest(unittest.TestCase):
    def test_monitors_does_not_import_agent_eval(self):
        tree = ast.parse(inspect.getsource(monitors))
        names = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                names.append(node.module or '')
                names += [f'{node.module}.{a.name}' for a in node.names]
        self.assertEqual([n for n in names if n.startswith('agent.eval')], [])


# ------------------------------------------------------------------ 재생과의 일치

def frame_sequence():
    """같은 프레임 열: (t_ns, 단서, 자세, 마지막 시점 이동 시각, pitch_units). 100 ms 간격 70장.
    단서는 중간에 끊기고(2.3초 넘게 안 보여 새 에피소드), 시점 이동이 프레임 사이와 프레임 시각에 걸리고,
    수평선 위의 단서(사영 불가)와 pitch가 바뀌는 구간이 있다."""
    looks = [T0 + 420 * MS, T0 + 800 * MS, T0 + 1000 * MS, T0 + 4050 * MS]     # 800 ms, 1000 ms는 프레임 시각과 같다
    gap = range(30, 53)
    frames = []
    for i in range(70):
        t = T0 + i * 100 * MS
        if i in gap:
            blob = None
        elif i % 9 == 4:
            blob = {'u': 0.1, 'v': -0.3, 'area': 0.05, 'width': 0.1}         # 수평선 위: 사영 불가
        else:
            blob = {'u': -0.4 + 0.02 * (i % 11), 'v': 0.2 + 0.03 * (i % 5), 'area': 0.05, 'width': 0.1}
        if i % 13 == 6:
            blob = None                                                      # 연속이 가끔 끊긴다
        pose = Pose(t, 0.1 * i, 0.2 * i, 10.0 + 3.0 * i)
        past = [x for x in looks if x <= t]
        last_look = max(past) if past else NO_LOOK
        frames.append((t, blob, pose, last_look, 0 if i < 25 else 250))
    return frames


def hand_follow(frames, cam, height):
    """감시자 없이 규칙을 직접 따라간 기대값: (관측 수, 사영 불가 수, 건너뛴 수, 표지)."""
    mem = LandmarkMemory()
    run = n = unproj = skipped = 0
    for t, blob, pose, last_look, pitch_units in frames:
        if not t > last_look + 150 * MS:
            skipped += 1
            continue
        if blob is None:
            run = 0
            continue
        run += 1
        if run < 2:
            continue
        got = project_to_plane(pose.x, pose.z, pose.yaw, blob['u'], blob['v'], pitch_units / 10.0,
                               cam['hfov_deg'], cam['vfov_deg'], cam['eye_m'], height)
        if got is None:
            unproj += 1
            continue
        mem.observe('exit', t, got[0], got[1], got[2])
        n += 1
    return n, unproj, skipped, mem.get('exit')


class ReplayAgreementTest(unittest.TestCase):
    def setUp(self):
        self.card = make_card()
        self.cam = self.card.camera()
        self.frames = frame_sequence()

    def run_monitor(self):
        r = Rig(card=self.card)
        for i, (t, blob, pose, last_look, pu) in enumerate(self.frames):
            r.mon.update(make_snap(make_obs(i, blob, t), pu), pose, last_look, t)
        return r

    def test_matches_a_hand_follow_of_the_same_rules(self):
        n, unproj, skipped, lm = hand_follow(self.frames, self.cam, EXIT_SPEC['height_m'])
        self.assertGreater(n, 10)                                  # 시험이 의미 있으려면 관측이 충분해야 한다
        self.assertGreater(unproj, 0)
        self.assertGreater(skipped, 0)
        r = self.run_monitor()
        st = r.mon.stats()
        self.assertEqual((st['observed']['exit'], st['unprojectable'], st['unsettled']), (n, unproj, skipped))
        got = r.memory.get('exit')
        self.assertEqual((got.x, got.z, got.dist, got.frames, got.episodes),
                         (lm.x, lm.z, lm.dist, lm.frames, lm.episodes))
        self.assertGreater(got.episodes, 1)

    def test_matches_eval_run_memory_on_the_same_frames(self):
        looks = [x[3] for x in self.frames if x[3] != NO_LOOK]
        truth = {'visible': 25, 'n': 25, 'dist': 8.0, 'bearing': 0.0, 'in_view': True, 'dense_visible': 441,
                 'dense_n': 441}
        replay = []
        for t, blob, pose, last_look, pu in self.frames:
            replay.append(landmark_eval.ReplayFrame(
                t, t - 30 * MS, 0.0, 0.0, 90.0, False, (pose.x, pose.z, pose.yaw), pu / 10.0,
                landmark_eval.settled(t, sorted(set(looks))), {'exit': blob} if blob is not None else {},
                0, {'exit': truth}))
        header = {'exit': {'room': 1, 'pos': [12, 0, 0]}, 'doors': [], 'rooms': []}
        data = landmark_eval.ReplayData('t/s', header, replay, ['exit'], {}, self.cam,
                                        {'exit': EXIT_SPEC['height_m']}, None, None, None, [], [], {}, {})
        res = landmark_eval.run_memory(data, LandmarkConfig())
        r = self.run_monitor()
        st = r.mon.stats()
        o = res['observations']['exit']
        self.assertEqual((st['observed']['exit'], st['unprojectable']), (o['n'], o['unprojectable']))
        final = res['final']['exit']
        got = r.memory.get('exit')
        self.assertEqual((got.x, got.z, got.dist, got.frames, got.episodes),
                         (final['x'], final['z'], final['dist'], final['frames'], final['episodes']))


if __name__ == '__main__':
    unittest.main()
