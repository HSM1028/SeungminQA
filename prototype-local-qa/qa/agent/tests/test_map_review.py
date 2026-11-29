"""맵 학습 M0·M1 독립 리뷰가 짚은 곳의 시험.

실행 중과 타임라인 재생의 일치, 실제 설정값(반경 5 m, 믿는 시간 120초)에서의 지도, hang 판정.
"""
import time
import unittest

from agent.contracts import Pose
from agent.eval import map_eval
from agent.runtime.agent import MAP_RADIUS_M, MAP_TRUST_MS, Agent
from agent.runtime.session import HANG_CHECKS, _CaptureWatch, _HangWatch, _frames_shown, _nudge_window
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.timeline.bus import TimelineBus
from agent.world.gamecard import GameCard
from agent.world.spatial import SpatialMap

S = 1_000_000_000


class NoText:
    def read(self, image) -> str:
        return ''


def map_card() -> GameCard:
    card = sim_card()
    card['controls']['look'] = {'units_per_degree': 200 / 45}
    card['map'] = {'pose_source': 'odometry', 'walk_mps': 10.0}
    card['default_actions']['gameplay'] = 'explore_map'
    return GameCard.from_dict(card)


class LiveReplayParityTest(unittest.TestCase):
    """같은 의도, 같은 게임플레이 구간, 같은 화면 변화 표본이면 재생한 자세가 실행 중의 자세와 같다."""

    def run_agent(self, pause_at=None):
        card = map_card()
        clock = FakeClock()
        game = SimGame(clock, x=10.0)
        bus = TimelineBus('test', clock)
        sub = bus.subscribe('test', maxsize=200_000)
        agent = Agent(card, game, game, clock=clock, emit=bus.emit, inline_perception=True, probe=False,
                      ocr=NoText())
        samples, seen = [], set()
        for i in range(120):
            clock.advance(100)
            if pause_at is not None and i == pause_at:
                game.state = 'paused'                                # 메뉴: 복귀가 풀 때까지 게임플레이가 아니다
            game.step()
            agent.tick()
            obs = agent.bb.get('obs')
            if obs is not None and obs.frame_id not in seen:
                seen.add(obs.frame_id)
                samples.append((obs.t_ns, obs.signals.get('motion')))
        agent.shutdown()
        return card, agent, sub.drain(), samples

    def check(self, pause_at):
        card, agent, events, samples = self.run_agent(pause_at)
        live = agent.bb.get('pose')
        est = map_eval.replay(events, card, samples=samples)
        self.assertGreater(abs(live.x) + abs(live.z), 20.0)          # 실제로 돌아다녔다
        self.assertAlmostEqual(est[-1][1], live.x, delta=0.5)
        self.assertAlmostEqual(est[-1][2], live.z, delta=0.5)
        self.assertAlmostEqual(est[-1][3], live.yaw, delta=0.01)

    def test_plain_walk(self):
        self.check(pause_at=None)

    def test_with_a_menu_in_the_middle(self):
        card, agent, events, _ = self.run_agent(pause_at=40)
        self.assertTrue(any(e['kind'] == 'belief_change' and e['data'].get('state_class') == 'menu' for e in events))
        self.check(pause_at=40)

    def test_every_key_pressed_is_released_on_the_timeline(self):
        _, _, events, _ = self.run_agent()
        held = set()
        for e in events:
            if e['kind'] != 'intent':
                continue
            d = e['data']
            if d['kind'] == 'hold':
                held.add(d['key'])
            elif d['kind'] == 'release':
                held.discard(d['key'])
            elif d['kind'] == 'release_all':
                held.clear()
        self.assertEqual(held, set())                               # 재생한 자세가 끝난 뒤에도 혼자 걷지 않는다


class RealConstantsTest(unittest.TestCase):
    """에이전트가 실제로 쓰는 값으로 지도의 기본 동작과 비용을 본다(단위 시험은 2 m·60초를 쓴다)."""

    def make(self):
        return SpatialMap(radius_m=MAP_RADIUS_M, trust_ms=MAP_TRUST_MS)

    def test_nodes_are_made_at_the_real_radius_and_trusted_for_the_real_time(self):
        m = self.make()
        m.update(Pose(0, 0.0, 0.0, 0.0), False, 0)
        self.assertEqual(m.update(Pose(S, 0.0, 4.9, 0.0), False, S), [])                  # 5 m 안: 같은 노드
        self.assertEqual([c for c, _ in m.update(Pose(2 * S, 0.0, 5.5, 0.0), False, 2 * S)], ['new', 'dir'])
        back = 2 * S + int(MAP_TRUST_MS * 1e6) - S                                         # 믿는 시간 안에 돌아온다
        self.assertEqual([c for c, _ in m.update(Pose(back, 0.0, 0.0, 0.0), False, back)], ['enter'])
        late = back + int(MAP_TRUST_MS * 1e6) + 2 * S
        m.update(Pose(late - S, 0.0, 30.0, 0.0), False, late - S)                          # 멀리 갔다가
        self.assertEqual([c for c, _ in m.update(Pose(late, 0.0, 5.5, 0.0), False, late)][0], 'new')   # 오래된 노드는 다시 쓰지 않는다

    def test_seen_side_scales_with_the_radius(self):
        m = self.make()
        m.update(Pose(0, 0.0, 0.0, 0.0), False, 0)
        m.update(Pose(S, 6.0, 6.0, 0.0), False, S)                 # 옆으로 돌아가서
        m.update(Pose(2 * S, 0.0, 9.0, 0.0), False, 2 * S)         # 0번 칸 방향 9 m(반경~2×반경)에 노드를 둔다
        m.update(Pose(3 * S, 6.0, 6.0, 0.0), False, 3 * S)
        m.update(Pose(4 * S, 0.0, 0.0, 0.0), False, 4 * S)
        self.assertEqual(m.current.id, 0)
        self.assertEqual(m.current.dirs[0], '?')
        self.assertNotEqual(m.choose(Pose(4 * S, 0.0, 0.0, 0.0), 4 * S).dir, 0)            # 이미 가 본 쪽은 고르지 않는다

    def test_choose_stays_cheap_with_a_hundred_trusted_nodes(self):
        m = self.make()
        pts = []
        for r in range(10):
            for c in (range(10) if r % 2 == 0 else range(9, -1, -1)):
                pts.append((c * 5.5, r * 5.5))
        for i, (x, z) in enumerate(pts):                           # 1초에 한 칸: 100초라 전부 믿는 노드다
            m.update(Pose(i * S, x, z, 0.0), False, i * S)
        for node_id in range(len(pts)):
            for k in range(8):
                m.set_dir(node_id, k, 'x')
        self.assertEqual(m.stats()['trusted'], 100)
        pose = Pose(99 * S, pts[-1][0], pts[-1][1], 0.0)
        t0 = time.perf_counter()
        for _ in range(20):
            self.assertIsNone(m.choose(pose, 99 * S))              # 고를 것이 없어 전부 훑는 가장 비싼 경우
        self.assertLess((time.perf_counter() - t0) / 20, 0.010)    # 틱(100 ms)의 10분의 1 안. 실측 0.1 ms


class FakePerf:
    def __init__(self, frames) -> None:
        self.frames = frames

    def stats(self) -> dict:
        return {'frames': self.frames}


class HangWatchTest(unittest.TestCase):
    def test_not_responding_for_long_enough_is_a_hang(self):
        w = _HangWatch()
        self.assertEqual([w.check('hung', None) for _ in range(HANG_CHECKS)], [False] * (HANG_CHECKS - 1) + [True])
        self.assertFalse(w.overruled)

    def test_an_ok_check_restarts_the_count(self):
        w = _HangWatch()
        for _ in range(HANG_CHECKS - 1):
            w.check('hung', None)
        self.assertFalse(w.check('ok', None))
        self.assertFalse(w.check('hung', None))

    def test_frames_still_coming_overrule_the_report(self):
        w = _HangWatch()
        shown = 0
        for _ in range(HANG_CHECKS * 3):
            shown += 60                                             # 1초마다 60장씩 늘어난다
            self.assertFalse(w.check('hung', shown))
        self.assertTrue(w.overruled)

    def test_frozen_frame_count_is_still_a_hang(self):
        w = _HangWatch()
        w.check('ok', 600)
        self.assertEqual([w.check('hung', 600) for _ in range(HANG_CHECKS)], [False] * (HANG_CHECKS - 1) + [True])
        self.assertFalse(w.overruled)

    def test_frames_arriving_in_bursts_do_not_trip_it(self):
        w = _HangWatch()
        counts = [60, 60, 180, 180, 300, 300, 420, 420, 540, 540]   # 파이프가 2초에 한 번 몰아서 준다
        self.assertEqual([w.check('hung', c) for c in counts], [False] * len(counts))

    def test_frames_shown_reads_the_first_source_that_counts_frames(self):
        class NoStats:
            pass

        class Broken:
            def stats(self):
                raise RuntimeError('x')

        self.assertIsNone(_frames_shown([]))
        self.assertIsNone(_frames_shown([NoStats(), Broken()]))
        self.assertEqual(_frames_shown([NoStats(), Broken(), FakePerf(123)]), 123)


class CaptureWatchTest(unittest.TestCase):
    """게임은 프레임을 내는데 캡처가 새 화면을 받지 못하면 멎은 것으로 본다(1초마다 한 번 검사)."""

    def run_checks(self, pairs):
        w = _CaptureWatch()
        return [w.check(g, s) for g, s in pairs]

    def test_healthy_capture_is_never_lost(self):
        self.assertEqual(self.run_checks([(30 * i, 60 * i) for i in range(12)]), [False] * 12)

    def test_no_new_images_while_the_game_presents_is_lost_after_the_span(self):
        pairs = [(30 * i, 60 * i) for i in range(4)] + [(90, 60 * i) for i in range(4, 12)]
        got = self.run_checks(pairs)
        self.assertEqual(got[:7], [False] * 7)                      # 4초 구간이 찰 때까지는 기다린다
        self.assertEqual(got[7:], [True] * 5)

    def test_it_recovers_when_images_come_back(self):
        pairs = [(90, 60 * i) for i in range(8)] + [(120, 480), (150, 540)]
        got = self.run_checks(pairs)
        self.assertTrue(got[7])
        self.assertEqual(got[8:], [False, False])

    def test_a_game_that_is_not_presenting_is_not_a_lost_capture(self):
        self.assertEqual(self.run_checks([(90, 600)] * 12), [False] * 12)       # 정지 화면이나 로딩

    def test_bursty_frame_counts_do_not_matter_within_the_span(self):
        shown = [0, 0, 120, 120, 240, 240, 360, 360, 480, 480]
        self.assertEqual(self.run_checks([(30 * i, s) for i, s in enumerate(shown)]), [False] * 10)

    def test_without_frame_counts_it_does_not_judge(self):
        self.assertEqual(self.run_checks([(90, None)] * 12), [False] * 12)


class GateTest(unittest.TestCase):
    def test_fewer_runs_than_required_do_not_pass(self):
        runs = [{'t_all_rooms_s': 100.0}] * 4
        self.assertFalse(map_eval.gate(runs, 300.0, min_runs=5)['pass'])
        self.assertTrue(map_eval.gate(runs + runs[:1], 300.0, min_runs=5)['pass'])


class CaptureValidityTest(unittest.TestCase):
    """캡처가 멎은 실행은 게이트에서 뺀다. 에이전트가 멈춘 화면을 보고 돈 기록이기 때문이다."""

    def write(self, root, frames, grabbed):
        import json
        from pathlib import Path
        d = Path(root)
        (d / 'summary.json').write_text(json.dumps({'capture': {'frames': frames, 'grabbed': grabbed}}), encoding='utf-8')
        return d

    def test_fresh_ratio_from_the_session_summary(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            self.assertAlmostEqual(map_eval.capture_fresh(self.write(tmp, 18070, 18058)), 0.9993, places=3)
            self.assertLess(map_eval.capture_fresh(self.write(tmp, 18070, 242)), map_eval.CAPTURE_FRESH_MIN)
            self.assertIsNone(map_eval.capture_fresh(self.write(tmp, 0, 0)))
        self.assertIsNone(map_eval.capture_fresh('no/such/folder'))


class NudgeWindowTest(unittest.TestCase):
    """빈 메시지로 창이 답하는지 본다. 없는 창에는 거짓을 돌려주고 예외를 내지 않는다."""

    def test_a_missing_window_does_not_answer(self):
        self.assertFalse(_nudge_window(0x7FFFFFF0))


if __name__ == '__main__':
    unittest.main()
