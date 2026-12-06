"""U2: 목표가 열린 채 blocked_ms 동안 진행이 없으면 objective_blocked를 목표마다 한 번 낸다."""
import json
import os
import unittest

from agent.contracts import Belief
from agent.incidents.detectors import ObjectiveBlockedDetector
from agent.runtime.mission_monitor import MissionMonitor
from agent.tests.test_mission_monitor import A, B, MS, FakeCard, Rig

SEC = 1000 * MS


def rig(blocked_ms=120000):
    quest = {'roi': 'quest', 'stable_reads': 2}
    if blocked_ms is not None:
        quest['blocked_ms'] = blocked_ms
    r = Rig(FakeCard(quest=quest))
    return r


def confirm(r, text=A):
    r.read(text)
    r.read(text)
    assert r.kinds().count('objective_start') >= 1


def tick(r, n, step_ms=500, cls='gameplay', mode=None, progress=None):
    for _ in range(n):
        r.t += step_ms * MS
        snap = {'belief': Belief(cls, cls, 0, 1, 1.0)}
        if mode:
            snap['mode'] = mode
        if progress is not None:
            r.bb.set('last_progress_ns', progress)
        r.mon.update(snap, r.t, r.bb)


def blocked(r):
    return [e for e in r.events if e[1] == 'objective_blocked']


class ObjectiveBlockedTest(unittest.TestCase):
    def test_no_progress_emits_once(self):
        r = rig()
        confirm(r)
        r.bb.set('last_progress_ns', 5)
        tick(r, 1)                                  # 기준 잡기
        tick(r, 239)                                # 119.5초
        self.assertEqual(blocked(r), [])
        tick(r, 2)
        got = blocked(r)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0][2]['id'], 'quest:1')
        self.assertEqual(got[0][2]['reason'], 'no_progress')
        self.assertTrue(120000 <= got[0][2]['drought_ms'] < 121500)
        tick(r, 400)
        self.assertEqual(len(blocked(r)), 1)

    def test_rearms_after_progress(self):
        r = rig()
        confirm(r)
        tick(r, 1)
        tick(r, 250)
        self.assertEqual(len(blocked(r)), 1)
        tick(r, 1, progress=9)                      # 진행이 다시 왔다
        tick(r, 100)
        self.assertEqual(len(blocked(r)), 1)
        tick(r, 160)                                # 새 가뭄
        got = blocked(r)
        self.assertEqual(len(got), 2)
        self.assertEqual({e[2]['id'] for e in got}, {'quest:1'})

    def test_progress_resets(self):
        r = rig()
        confirm(r)
        tick(r, 1)
        for i in range(10):                         # 100초마다 진행이 와서 가뭄이 안 된다
            tick(r, 199, progress=i + 1)
            tick(r, 1, progress=i + 100)
        self.assertEqual(blocked(r), [])

    def test_no_card_key_never_emits(self):
        for key in (None, 0, -5, 'x', True):
            r = rig(key)
            confirm(r)
            tick(r, 1)
            tick(r, 1000)
            self.assertEqual(blocked(r), [], key)

    def test_menu_and_probe_time_not_counted(self):
        r = rig()
        confirm(r)
        tick(r, 1)
        tick(r, 600, cls='menu')
        tick(r, 600, mode='probe')
        self.assertEqual(blocked(r), [])
        tick(r, 250)
        self.assertEqual(len(blocked(r)), 1)

    def test_combat_and_stale_frame_not_counted(self):
        r = rig()
        confirm(r)
        tick(r, 1)
        r.mon._in_combat = True
        tick(r, 600)
        r.mon._in_combat = False
        for _ in range(600):
            r.t += 500 * MS
            r.mon.update({'belief': Belief('gameplay', 'gameplay', 0, 1, 1.0), 'frame_age_ms': 5000}, r.t, r.bb)
        self.assertEqual(blocked(r), [])
        tick(r, 250)
        self.assertEqual(len(blocked(r)), 1)

    def test_bb_none_and_midway_objective_change(self):
        r = rig()
        confirm(r)
        r.mon.update({'belief': Belief('gameplay', 'gameplay', 0, 1, 1.0)}, r.t + 1, None)   # 예외 없음
        tick(r, 1)
        tick(r, 200)                                # 100초
        confirm(r, B)
        tick(r, 1)
        tick(r, 150)                                # 새 목표 75초
        self.assertEqual(blocked(r), [])

    def test_long_gap_is_capped(self):
        r = rig()
        confirm(r)
        tick(r, 1)
        tick(r, 3, step_ms=100000)                  # 100초씩 건너뛰는 프레임 끊김
        self.assertEqual(blocked(r), [])

    def test_new_objective_restarts(self):
        r = rig()
        confirm(r)
        tick(r, 1)
        tick(r, 250)
        self.assertEqual(len(blocked(r)), 1)
        confirm(r, B)
        tick(r, 1)
        tick(r, 250)
        got = blocked(r)
        self.assertEqual([e[2]['id'] for e in got], ['quest:1', 'quest:2'])

    def test_no_objective_no_event(self):
        r = rig()
        tick(r, 1000)
        self.assertEqual(blocked(r), [])

    def test_detector_judges(self):
        r = rig()
        confirm(r)
        tick(r, 1)
        tick(r, 250)
        det = ObjectiveBlockedDetector()
        cands = []
        for i, (_, kind, data) in enumerate(r.events):
            cands += det.feed({'t_ns': i + 1, 'kind': kind, 'data': data})
        self.assertEqual(det.judged, 1)
        self.assertEqual([(c['kind'], c['detail']['objective'] if 'detail' in c else c.get('objective')) for c in cands],
                         [('objective_blocked', 'quest:1')])

    def test_event_registered_and_card_value(self):
        from agent.contracts import EVENT_DATA, EVENT_KINDS
        self.assertIn('objective_blocked', EVENT_KINDS)
        self.assertIn('objective_blocked', EVENT_DATA)
        here = os.path.dirname(os.path.abspath(__file__))
        path = os.path.join(here, '..', '..', 'games', 'cyberpunk2077', 'gamecard.json')
        with open(path, encoding='utf-8') as f:
            self.assertEqual(json.load(f)['mission']['quest']['blocked_ms'], 120000)


if __name__ == '__main__':
    unittest.main()
