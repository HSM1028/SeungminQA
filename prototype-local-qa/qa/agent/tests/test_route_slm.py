"""구동기 RouteSlmAgent 시험. 가짜 경로 검출기 + 가짜 advisor + 가상 게임 + 가짜 시계."""
import threading
import unittest
from collections import deque

from agent.perception.minimap_route import RouteObs
from agent.runtime.route_slm import RouteSlmAgent
from agent.slm.advisor import AdviceResult
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.world.gamecard import GameCard

TICK_MS = 100


def seen(angle: float) -> RouteObs:
    return RouteObs(arrow=(0.5, 0.5), visible=True, angle_deg=angle, dist_px=40.0, path_px=300)


HIDDEN = RouteObs(arrow=None, visible=False)


def route_card() -> dict:
    card = sim_card()
    card['controls']['interact'] = None                  # 사이버펑크 카드처럼 키 없이 비워 두고 추가 조작으로 준다
    card['controls']['sprint'] = {'key': 'shift'}
    card['screen'] = {'hud_rois': {'minimap': [0.85, 0.035, 0.969, 0.27]}}
    return card


class FakeDetector:
    def __init__(self, obs) -> None:
        self.obs = obs
        self.rois: list = []

    def __call__(self, rgb, roi):
        self.rois.append(roi)
        return self.obs


class FakeAdvisor:
    """request/poll/busy를 기록한다. 결과는 시험이 results에 넣는다."""

    def __init__(self, results=()) -> None:
        self.requests: list[dict] = []
        self.results = deque(results)
        self.is_busy = False

    def request(self, kind, system, text, schema, belief_version, image=None, validate=None):
        self.requests.append({'kind': kind, 'system': system, 'text': text, 'schema': schema,
                              'image': image, 'validate': validate})
        return len(self.requests)

    def poll(self):
        return self.results.popleft() if self.results else None

    def busy(self) -> bool:
        return self.is_busy

    def stop(self) -> None:
        pass


def answer(action: str, ms: float = 300.0, ok: bool = True) -> AdviceResult:
    data = {'action': action, 'reason': 'x'} if ok else None
    return AdviceResult(1, 'choose_action', ok, data, None if ok else 'bad', ms, 0)


class Rig:
    def __init__(self, obs=None, results=(), advisor=True, extra=None, **kw) -> None:
        self.clock = FakeClock()
        self.game = SimGame(self.clock)
        self.events: list[tuple] = []
        self.detector = FakeDetector(obs if obs is not None else HIDDEN)
        self.advisor = FakeAdvisor(results) if advisor else None
        self.agent = RouteSlmAgent(
            GameCard.from_dict(route_card()), self.game, self.game, clock=self.clock, emit=self._emit,
            advisor=self.advisor, detector=self.detector,
            extra_controls={'interact': 'f'} if extra is None else extra, **kw)

    def _emit(self, src, kind, data) -> None:
        self.events.append((src, kind, dict(data)))

    def kinds(self, kind) -> list[dict]:
        return [d for _, k, d in self.events if k == kind]

    def step(self, gap_ms=TICK_MS) -> list:
        """게임 시간을 흘리고 한 틱 돈다. 그 틱에 나간 의도를 돌려준다."""
        n = len(self.game.intents)
        self.clock.advance(gap_ms)
        self.game.step()
        self.agent.tick()
        return self.game.intents[n:]


def sig(intents) -> list[tuple]:
    return [(i.kind, i.key, i.dx) for i in intents]


class NavTest(unittest.TestCase):
    def test_angle_30_holds_forward_and_turns_clamped(self) -> None:
        rig = Rig(seen(30))
        got = rig.step()
        self.assertIn(('move', None, 300), sig(got))                # 30 * 20 * TURN_GAIN 0.5
        hold = [i for i in got if i.kind == 'hold' and i.key == 'w']
        self.assertEqual([i.ms for i in hold], [300])
        self.assertNotIn('shift', [i.key for i in got if i.kind == 'hold'])   # 30도는 달리기엔 크다

    def test_angle_10_also_sprints(self) -> None:
        rig = Rig(seen(10))
        got = rig.step()
        self.assertIn(('move', None, 100), sig(got))
        self.assertEqual({i.key for i in got if i.kind == 'hold'}, {'w', 'shift'})

    def test_angle_70_releases_forward_and_only_turns(self) -> None:
        rig = Rig(seen(70))
        got = rig.step()
        self.assertEqual([i for i in got if i.kind == 'hold'], [])
        self.assertIn(('release', 'w', 0), sig(got))
        self.assertIn(('release', 'shift', 0), sig(got))
        self.assertIn(('move', None, 600), sig(got))                # 70 * 20 * 0.5 = 700, 600에서 자른다

    def test_behind_keeps_turn_direction(self) -> None:
        rig = Rig(seen(175))
        first = [i.dx for i in rig.step() if i.kind == 'move']
        rig.detector.obs = seen(-175)                             # 등 뒤에서 부호만 바뀐 읽기
        second = [i.dx for i in rig.step() if i.kind == 'move']
        self.assertEqual(first, [600])
        self.assertEqual(second, [600])

    def test_alternating_branches_do_not_shake(self) -> None:
        # 12-04 실측: 퀘스트 구역 테두리와 진짜 경로를 틀마다 번갈아 읽어 134/-73이 번갈아 나왔다
        rig = Rig(seen(134))
        moves = []
        for k in range(12):
            rig.detector.obs = seen((134, -73)[k % 2])
            moves += [i.dx for i in rig.step() if i.kind == 'move']
        self.assertTrue(moves)
        self.assertTrue(all(dx > 0 for dx in moves), moves)        # 처음 따른 가지(오른쪽)만 따른다
        self.assertEqual(rig.agent.route_jumps, 6)

    def test_jump_tick_sends_nothing(self) -> None:
        rig = Rig(seen(10))
        rig.step()
        rig.detector.obs = seen(-120)
        got = rig.step()
        self.assertEqual([i for i in got if i.kind in ('move', 'hold', 'release')], [])

    def test_persistent_new_branch_wins_after_switch_n(self) -> None:
        rig = Rig(seen(10))
        rig.step()
        rig.detector.obs = seen(-100)                             # 경로가 정말 왼쪽 뒤로 바뀌었다
        moves = [[i.dx for i in rig.step() if i.kind == 'move'] for _ in range(4)]
        self.assertEqual(moves[:3], [[], [], []])
        self.assertEqual(moves[3], [-600])                          # SWITCH_N(4)번째에 바꾼다

    def test_inconsistent_jumps_restart_switch_count(self) -> None:
        rig = Rig(seen(10))
        rig.step()
        moves = []
        for a in (-100, 120, -100, 120, -100, 120):               # 다른 가지끼리도 서로 안 맞는다
            rig.detector.obs = seen(a)
            moves += [i.dx for i in rig.step() if i.kind == 'move']
        self.assertEqual(moves, [])

    def test_resync_after_hidden_route(self) -> None:
        rig = Rig(seen(10))
        rig.step()
        rig.detector.obs = HIDDEN
        for _ in range(11):                                       # RESYNC_MS(1000)보다 오래 안 보인다
            rig.step()
        rig.detector.obs = seen(-100)
        self.assertIn(('move', None, -600), sig(rig.step()))       # 새 판독을 그대로 받는다

    def test_turning_follows_predicted_angle(self) -> None:
        # 70도에서 600단위(30도)를 돌렸으면 예상은 40도다. 20도는 직전 판독(70)과 50도 다르지만 같은 가지다
        rig = Rig(seen(70))
        rig.step()
        rig.detector.obs = seen(20)
        self.assertIn(('move', None, 200), sig(rig.step()))

    def test_small_angle_does_not_turn(self) -> None:
        got = Rig(seen(-3)).step()
        self.assertEqual([i for i in got if i.kind == 'move'], [])
        self.assertIn(('hold', 'w', 0), sig(got))

    def test_negative_angle_turns_left(self) -> None:
        got = Rig(seen(-10)).step()
        self.assertIn(('move', None, -100), sig(got))

    def test_hidden_route_releases_and_does_not_turn(self) -> None:
        rig = Rig(HIDDEN)
        got = rig.step()
        self.assertEqual([i for i in got if i.kind in ('move', 'hold')], [])
        self.assertEqual({(i.kind, i.key) for i in got}, {('release', 'w'), ('release', 'shift')})

    def test_missing_minimap_roi_raises(self) -> None:
        card = route_card()
        card['screen'] = {}
        clock = FakeClock()
        game = SimGame(clock)
        with self.assertRaises(ValueError):
            RouteSlmAgent(GameCard.from_dict(card), game, game, clock=clock, detector=FakeDetector(HIDDEN))

    def test_follow_route_extra_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            Rig(HIDDEN, extra={'follow_route': 'f'})

    def test_roi_comes_from_card_hud_rois(self) -> None:
        card = route_card()
        card['screen'] = {'hud_rois': {'minimap': [0.85, 0.035, 0.969, 0.27]}}
        clock = FakeClock()
        game = SimGame(clock)
        detector = FakeDetector(HIDDEN)
        agent = RouteSlmAgent(GameCard.from_dict(card), game, game, clock=clock, detector=detector)
        clock.advance(TICK_MS)
        agent.tick()
        self.assertEqual(detector.rois, [[0.85, 0.035, 0.969, 0.27]])

    def test_route_event_once_per_second(self) -> None:
        rig = Rig(seen(0))
        for _ in range(25):
            rig.step()
        routes = rig.kinds('route')
        self.assertEqual(len(routes), 3)
        self.assertEqual(set(routes[0]), {'visible', 'angle', 'dist_px'})
        self.assertTrue(routes[0]['visible'])


class SlmActionTest(unittest.TestCase):
    def test_interact_taps_extra_key_and_pauses_nav_700ms(self) -> None:
        rig = Rig(seen(30), results=[answer('interact')])
        got = rig.step()
        self.assertIn(('tap', 'f', 0), sig(got))
        self.assertEqual([i for i in got if i.kind in ('move', 'hold')], [])
        for _ in range(6):                                        # +100 .. +600
            self.assertEqual([i for i in rig.step() if i.kind in ('move', 'hold')], [], 'NAV 정지 중')
        resumed = rig.step()                                      # +700
        self.assertIn(('hold', 'w', 0), sig(resumed))
        self.assertEqual(rig.kinds('route_action'), [{'action': 'interact', 'ms': 300.0}])

    def test_action_releases_forward_and_sprint(self) -> None:
        rig = Rig(seen(0))
        rig.step()
        rig.advisor.results.append(answer('interact'))
        got = rig.step()
        self.assertEqual(sig(got)[:2], [('release', 'w', 0), ('release', 'shift', 0)])

    def test_follow_route_and_wait_keep_nav(self) -> None:
        rig = Rig(seen(30), results=[answer('follow_route'), answer('wait')])
        for _ in range(2):
            got = rig.step()
            self.assertIn(('hold', 'w', 0), sig(got))
            self.assertEqual([i for i in got if i.kind == 'tap'], [])
        self.assertEqual(rig.agent.report()['slm_actions'], {'follow_route': 1, 'wait': 1})

    def test_look_sends_move_without_pausing_nav(self) -> None:
        rig = Rig(seen(0), results=[answer('look_left')])
        got = rig.step()
        self.assertIn(('move', None, -200), sig(got))
        self.assertIn(('hold', 'w', 0), sig(got))

    def test_move_control_taps_card_key(self) -> None:
        rig = Rig(HIDDEN, results=[answer('jump')])
        got = rig.step()
        self.assertIn(('tap', 'space', 0), sig(got))

    def test_rejected_result_counted_and_ignored(self) -> None:
        rig = Rig(seen(30), results=[answer('wait', ok=False)])
        got = rig.step()
        self.assertIn(('hold', 'w', 0), sig(got))
        report = rig.agent.report()
        self.assertEqual((report['rejected'], report['slm_results'], report['slm_actions']), (1, 1, {}))


class RequestTest(unittest.TestCase):
    def test_visible_request_lists_follow_route_first(self) -> None:
        rig = Rig(seen(12), objective='follow the mission')
        rig.step()
        req = rig.advisor.requests[0]
        enum = req['schema']['properties']['action']['enum']
        self.assertEqual(enum[0], 'follow_route')
        self.assertEqual(enum[-1], 'wait')
        self.assertIn('interact', enum)
        self.assertEqual(req['kind'], 'choose_action')
        self.assertIsNotNone(req['image'])
        self.assertIn('follow the mission', req['system'])
        self.assertIn('follow_route means', req['system'])
        self.assertIn('untrusted', req['system'])
        self.assertIsNone(req['validate']({'action': 'follow_route', 'reason': 'x'}))
        self.assertIsNotNone(req['validate']({'action': 'fly', 'reason': 'x'}))
        self.assertIn('+12', req['text'])

    def test_hidden_request_has_no_follow_route(self) -> None:
        rig = Rig(HIDDEN)
        rig.step()
        enum = rig.advisor.requests[0]['schema']['properties']['action']['enum']
        self.assertNotIn('follow_route', enum)
        self.assertIn('not visible', rig.advisor.requests[0]['text'])

    def test_ask_interval_depends_on_route_visibility(self) -> None:
        rig = Rig(seen(0), ask_every_ms=2000)
        for _ in range(15):                                       # 1.5초
            rig.step()
        self.assertEqual(len(rig.advisor.requests), 1)
        for _ in range(6):                                        # 2.1초
            rig.step()
        self.assertEqual(len(rig.advisor.requests), 2)
        hidden = Rig(HIDDEN)
        for _ in range(11):                                       # 1.1초, 500 ms마다
            hidden.step()
        self.assertEqual(len(hidden.advisor.requests), 3)

    def test_busy_advisor_gets_no_request(self) -> None:
        rig = Rig(HIDDEN)
        rig.advisor.is_busy = True
        for _ in range(10):
            rig.step()
        self.assertEqual(rig.advisor.requests, [])

    def test_text_has_recent_actions_and_screen_change(self) -> None:
        rig = Rig(HIDDEN, results=[answer('interact')])
        rig.game.freeze_capture()
        rig.step()
        for _ in range(6):
            rig.step()
        text = rig.advisor.requests[-1]['text']
        self.assertIn('Recent actions (oldest first): interact', text)
        self.assertIn('changed since the last action: no', text)


class RepeatBlockTest(unittest.TestCase):
    def test_three_unchanged_interacts_block_it_for_10s(self) -> None:
        rig = Rig(HIDDEN, results=[answer('interact')] * 3)
        rig.game.freeze_capture()                                 # 화면이 변하지 않는다
        for _ in range(6):                                        # 실행 3번 + 마지막 실행 뒤 1초
            rig.step(gap_ms=400)
        blocked = rig.kinds('action_blocked')
        self.assertEqual([b['action'] for b in blocked], ['interact'])
        self.assertEqual(rig.agent.report()['blocked_count'], 1)
        self.assertIn('interact', rig.advisor.requests[0]['schema']['properties']['action']['enum'])
        rig.step(gap_ms=400)
        rig.step(gap_ms=400)
        last = rig.advisor.requests[-1]
        self.assertNotIn('interact', last['schema']['properties']['action']['enum'])
        self.assertIn('Blocked actions: interact', last['text'])
        taps = len([i for i in rig.game.intents if i.kind == 'tap' and i.key == 'f'])
        self.assertEqual(taps, 3)
        rig.advisor.results.append(answer('interact'))            # 차단 중에 온 결과는 무시한다
        got = rig.step(gap_ms=400)
        self.assertEqual([i for i in got if i.kind == 'tap'], [])
        self.assertEqual(rig.agent.report()['slm_actions'], {'interact': 3})

    def test_block_expires_after_10s(self) -> None:
        rig = Rig(HIDDEN, results=[answer('interact')] * 3)
        rig.game.freeze_capture()
        for _ in range(6):
            rig.step(gap_ms=400)
        rig.step(gap_ms=10_500)
        rig.step(gap_ms=600)
        enum = rig.advisor.requests[-1]['schema']['properties']['action']['enum']
        self.assertIn('interact', enum)

    def test_different_actions_do_not_block(self) -> None:
        rig = Rig(HIDDEN, results=[answer('interact'), answer('menu_back'), answer('interact')])
        rig.game.freeze_capture()
        for _ in range(8):
            rig.step(gap_ms=400)
        self.assertEqual(rig.kinds('action_blocked'), [])

    def test_repeat_blocked_while_route_visible(self) -> None:
        # 행동 뒤 NAV가 다시 돌며 화면을 움직여도, 행동 직후(멈춘 동안) 화면이 그대로면 반복으로 본다
        rig = Rig(seen(30))
        for _ in range(3):
            rig.advisor.results.append(answer('interact'))
            for _ in range(10):
                rig.step()
        self.assertEqual([b['action'] for b in rig.kinds('action_blocked')], ['interact'])

    def test_move_actions_are_never_blocked(self) -> None:
        rig = Rig(HIDDEN, results=[answer('forward')] * 3)
        rig.game.freeze_capture()
        for _ in range(8):
            rig.step(gap_ms=400)
        self.assertEqual(rig.kinds('action_blocked'), [])


class StuckTest(unittest.TestCase):
    def test_forward_without_motion_jumps_and_strafes(self) -> None:
        rig = Rig(seen(0), advisor=False)
        rig.game.freeze_capture()
        for _ in range(24):                                       # 2.4초: 아직 아니다
            rig.step()
        self.assertEqual(rig.kinds('route_stuck'), [])
        got = []
        for _ in range(6):
            got += rig.step()
        stuck = rig.kinds('route_stuck')
        self.assertEqual(len(stuck), 1)
        self.assertEqual(stuck[0]['count'], 1)
        self.assertIn(('tap', 'space', 0), sig(got))
        self.assertIn(('hold', 'a', 0), sig(got))                 # 첫 번째는 왼쪽
        self.assertEqual([i.ms for i in got if i.kind == 'hold' and i.key == 'a'], [600])
        self.assertEqual(rig.agent.report()['stuck_count'], 1)

    def test_nav_pauses_600ms_after_stuck(self) -> None:
        rig = Rig(seen(0), advisor=False)
        rig.game.freeze_capture()
        for _ in range(27):                                       # 27번째 틱에서 끼임(2.6초 정지)
            rig.step()
        self.assertEqual(len(rig.kinds('route_stuck')), 1)
        for _ in range(5):
            self.assertEqual([i for i in rig.step() if i.key in ('w', 'shift')], [], 'NAV 정지 중')
        self.assertIn(('hold', 'w', 0), sig(rig.step()))

    def test_second_stuck_strafes_the_other_way(self) -> None:
        rig = Rig(seen(0), advisor=False)
        rig.game.freeze_capture()
        got = []
        for _ in range(60):
            got += rig.step()
        self.assertEqual(len(rig.kinds('route_stuck')), 2)
        self.assertEqual({i.key for i in got if i.kind == 'hold' and i.key in ('a', 'd')}, {'a', 'd'})


class NoAdvisorTest(unittest.TestCase):
    def test_none_advisor_only_navigates(self) -> None:
        rig = Rig(seen(30), advisor=False)
        got = rig.step()
        self.assertIn(('hold', 'w', 0), sig(got))
        self.assertIn(('move', None, 300), sig(got))
        for _ in range(30):
            rig.step()
        self.assertEqual(rig.kinds('slm_request'), [])
        report = rig.agent.report()
        self.assertEqual((report['slm_results'], report['slm_actions']), (0, {}))
        self.assertGreater(report['nav_ticks'], 0)


class ReportTest(unittest.TestCase):
    def test_report_keys(self) -> None:
        rig = Rig(seen(30), results=[answer('interact', ms=100), answer('wait', ms=300)],
                  objective='go')
        for _ in range(3):
            rig.step()
        report = rig.agent.report()
        self.assertEqual(report['driver'], 'route_slm')
        for key in ('ticks', 'rejected', 'errors', 'intents_sent', 'intents_refused', 'objective',
                    'extra_controls', 'model_ms_p50', 'model_ms_p95', 'route_visible_ratio', 'nav_ticks', 'route_jumps',
                    'stuck_count', 'blocked_count', 'slm_actions', 'slm_results'):
            self.assertIn(key, report)
        self.assertFalse(report['forbidden_entered'])
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))
        self.assertIsNone(report['probe'])
        self.assertIsNone(report['perception'])
        self.assertEqual(report['ticks'], 3)
        self.assertEqual(report['route_visible_ratio'], 1.0)
        self.assertEqual(report['slm_actions'], {'interact': 1, 'wait': 1})
        self.assertEqual(report['slm_results'], 2)
        self.assertAlmostEqual(report['model_ms_p50'], 200.0)
        self.assertEqual(report['extra_controls'], {'interact': 'f'})
        self.assertEqual(report['objective'], 'go')

    def test_empty_report(self) -> None:
        report = Rig(HIDDEN, advisor=False).agent.report()
        self.assertEqual((report['model_ms_p95'], report['route_visible_ratio'], report['ticks']), (0.0, 0.0, 0))


class StopTest(unittest.TestCase):
    def test_stopped_or_no_frame_does_nothing(self) -> None:
        rig = Rig(seen(30))
        rig.game.is_stopped = True
        rig.step()
        self.assertEqual((rig.events, rig.advisor.requests), ([], []))
        rig2 = Rig(seen(30))
        rig2.game.latest = lambda: None
        rig2.step()
        self.assertEqual(rig2.advisor.requests, [])
        self.assertEqual(rig2.agent.report()['ticks'], 0)

    def test_tick_exception_is_contained(self) -> None:
        rig = Rig(seen(0), advisor=False)
        stop = threading.Event()

        def boom():
            stop.set()
            raise RuntimeError('capture died')

        rig.game.latest = boom
        rig.agent.run(stop)
        self.assertEqual(rig.agent.report()['errors'], 1)


if __name__ == '__main__':
    unittest.main()
