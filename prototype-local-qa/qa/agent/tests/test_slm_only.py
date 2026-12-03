"""비교군 구동기 SlmOnlyAgent 시험. 가짜 클라이언트 + 가상 게임 + 가짜 시계."""
import threading
import unittest

import numpy as np

from agent.contracts import EVENT_DATA, EVENT_KINDS
from agent.runtime.slm_only import SlmOnlyAgent, action_list, choose_action
from agent.slm.client import SlmError
from agent.tests.simgame import FakeClock, SimGame, sim_card
from agent.world.gamecard import GameCard

TICK_MS = 100
FULL = ['forward', 'back', 'left', 'right', 'jump', 'interact', 'menu_back',
        'look_left', 'look_right', 'wait']


class FakeClient:
    """호출마다 정해진 답(또는 예외)을 주고, 시계를 latency_ms만큼 흘려 모델이 느린 것을 흉내 낸다."""

    def __init__(self, clock, answers, latency_ms=0.0) -> None:
        self.clock = clock
        self.answers = list(answers)
        self.latency = latency_ms if isinstance(latency_ms, list) else [latency_ms]
        self.calls: list[dict] = []

    def ask(self, system, text, schema, image=None, max_tokens=256):
        i = len(self.calls)
        self.calls.append({'system': system, 'text': text, 'schema': schema, 'image': image})
        self.clock.advance(self.latency[min(i, len(self.latency) - 1)])
        answer = self.answers[min(i, len(self.answers) - 1)]
        if isinstance(answer, Exception):
            raise answer
        return answer


def pick(action, reason='ok'):
    return {'action': action, 'reason': reason}


class SpyGame(SimGame):
    def __init__(self, *a, **kw) -> None:
        super().__init__(*a, **kw)
        self.release_calls = 0

    def release_all(self) -> None:
        self.release_calls += 1
        super().release_all()


class Rig:
    def __init__(self, answers, latency_ms=0.0, card=None, game_cls=SimGame, **kw) -> None:
        self.clock = FakeClock()
        self.game = game_cls(self.clock)
        self.events: list[tuple] = []
        self.client = FakeClient(self.clock, answers, latency_ms)
        self.agent = SlmOnlyAgent(GameCard.from_dict(card or sim_card()), self.game, self.game,
                                  clock=self.clock, emit=self._emit, client=self.client, **kw)

    def _emit(self, src, kind, data) -> None:
        self.events.append((src, kind, dict(data)))

    def kinds(self, kind) -> list[dict]:
        return [d for _, k, d in self.events if k == kind]

    def step(self, gap_ms=TICK_MS) -> None:
        """게임 시간을 흘리고 한 틱 돈다."""
        self.clock.advance(gap_ms)
        self.game.step()
        self.agent.tick()


class ActionListTest(unittest.TestCase):
    def test_built_from_card(self) -> None:
        self.assertEqual(action_list(GameCard.from_dict(sim_card())), FULL)

    def test_null_control_dropped_and_wait_always(self) -> None:
        card = sim_card()
        card['controls']['jump'] = None
        card['controls']['look'] = None
        names = action_list(GameCard.from_dict(card))
        self.assertNotIn('jump', names)
        self.assertNotIn('look_left', names)
        self.assertNotIn('look', names)
        self.assertEqual(names[-1], 'wait')
        self.assertEqual(names.count('wait'), 1)

    def test_request_uses_the_list(self) -> None:
        rig = Rig([pick('forward')])
        rig.step()
        call = rig.client.calls[0]
        self.assertEqual(call['schema']['properties']['action']['enum'], FULL)
        self.assertIsNotNone(call['image'])

    def test_objective_in_system_text(self) -> None:
        system = choose_action(FULL, 'reach the end')[0]
        self.assertIn('reach the end', system)
        self.assertNotIn('Objective', choose_action(FULL)[0])

    def test_validate(self) -> None:
        validate = choose_action(FULL)[3]
        self.assertIsNone(validate(pick('wait')))
        self.assertIsNotNone(validate(pick('fly')))
        self.assertIsNotNone(validate({'action': 'wait'}))
        self.assertIsNotNone(validate({'action': 'wait', 'reason': '', 'x': 1}))
        self.assertIsNotNone(validate({'action': ['wait'], 'reason': ''}))
        self.assertIsNotNone(validate('wait'))


class ExtraControlsTest(unittest.TestCase):
    EXTRA = {'map': 'm', 'journal': 'j'}

    def test_extra_before_wait_and_in_schema(self) -> None:
        names = action_list(GameCard.from_dict(sim_card()), self.EXTRA)
        self.assertEqual(names, FULL[:-1] + ['map', 'journal', 'wait'])
        rig = Rig([pick('map')], extra_controls=self.EXTRA)
        rig.step()
        self.assertEqual(rig.client.calls[0]['schema']['properties']['action']['enum'], names)

    def test_choosing_extra_taps_its_key(self) -> None:
        rig = Rig([pick('map'), pick('journal')], extra_controls=self.EXTRA, tap_ms=70)
        rig.step()
        rig.step()
        self.assertEqual([(i.kind, i.key, i.ms) for i in rig.game.intents],
                         [('tap', 'm', 70), ('tap', 'j', 70)])
        self.assertFalse(rig.agent._moved)

    def test_invalid_extra_controls_raise(self) -> None:
        card = GameCard.from_dict(sim_card())
        for extra in ({'x': 'f8'}, {'x': 'f9'}, {'x': 'alt'}, {'x': 'nokey'},
                      {'forward': 'm'}, {'look': 'm'}, {'wait': 'm'}, {'look_left': 'm'}):
            with self.assertRaises(ValueError, msg=str(extra)):
                action_list(card, extra)
        with self.assertRaises(ValueError):
            Rig([pick('wait')], extra_controls={'x': 'alt'})

    def test_null_card_control_name_can_be_extra(self) -> None:
        data = sim_card()
        data['controls']['interact'] = None
        actions = action_list(GameCard.from_dict(data), {'interact': 'f'})
        self.assertEqual(actions[-2:], ['interact', 'wait'])

    def test_objective_reaches_system_once(self) -> None:
        rig = Rig([pick('wait')], objective='follow the mission', extra_controls=self.EXTRA)
        rig.step()
        system = rig.client.calls[0]['system']
        self.assertEqual(system.count('Objective: '), 1)
        self.assertIn('follow the mission', system)
        self.assertIn('map, journal, wait', system)


class ActTest(unittest.TestCase):
    def test_forward_moves_game(self) -> None:
        rig = Rig([pick('forward')])
        rig.step()
        x0 = rig.game.x
        rig.clock.advance(300)
        rig.game.step()
        self.assertGreater(rig.game.x, x0)
        sent = rig.game.intents[0]
        self.assertEqual((sent.kind, sent.key, sent.ms), ('tap', 'w', 400))

    def test_look_left_sends_move(self) -> None:
        rig = Rig([pick('look_left'), pick('look_right')], look_units=150)
        rig.step()
        rig.step()
        moves = [i for i in rig.game.intents if i.kind == 'move']
        self.assertEqual([m.dx for m in moves], [-150, 150])

    def test_wait_sends_nothing(self) -> None:
        rig = Rig([pick('wait')])
        rig.step()
        rig.step()
        self.assertEqual(rig.game.intents, [])
        self.assertEqual(rig.agent.report()['intents_sent'], 0)
        self.assertEqual(rig.agent.report()['actions'], {'wait': 2})

    def test_other_controls_use_card_ms_or_tap_ms(self) -> None:
        rig = Rig([pick('interact'), pick('jump')], tap_ms=60)
        rig.step()
        rig.step()
        got = [(i.key, i.ms) for i in rig.game.intents]
        self.assertEqual(got, [('e', 100), ('space', 60)])

    def test_intent_events_recorded(self) -> None:
        rig = Rig([pick('forward')])
        rig.step()
        events = rig.kinds('intent')
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]['key'], 'w')


class RejectTest(unittest.TestCase):
    def test_bad_answers_become_rejected_and_wait(self) -> None:
        answers = [pick('fly'), SlmError('boom'), RuntimeError('odd'), {'nope': 1}]
        rig = Rig(answers)
        for _ in answers:
            rig.step()
        rejected = rig.kinds('slm_rejected')
        self.assertEqual(len(rejected), 4)
        self.assertTrue(all(r['kind'] == 'choose_action' for r in rejected))
        self.assertIn('boom', rejected[1]['reason'])
        self.assertEqual(rig.kinds('slm_response'), [])
        self.assertEqual(len(rig.kinds('slm_request')), 4)
        self.assertEqual(rig.game.intents, [])
        report = rig.agent.report()
        self.assertEqual(report['rejected'], 4)
        self.assertEqual(report['ticks'], 4)
        self.assertEqual(report['actions'], {'wait': 4})

    def test_ids_pair_request_and_response(self) -> None:
        rig = Rig([pick('wait')])
        rig.step()
        rig.step()
        ids = [d['id'] for d in rig.kinds('slm_request')]
        self.assertEqual(ids, [d['id'] for d in rig.kinds('slm_response')])
        self.assertEqual(len(set(ids)), 2)
        self.assertEqual(rig.kinds('slm_request')[0]['belief_version'], 0)


class LatencyTest(unittest.TestCase):
    def test_model_wait_shows_in_tick_ms_and_p95(self) -> None:
        latencies = [100.0, 200.0, 300.0, 400.0, 2500.0]
        rig = Rig([pick('wait')], latency_ms=latencies)
        for _ in latencies:
            rig.step()
        tick_ms = [d['tick_ms'] for d in rig.kinds('tick_stats')]
        self.assertEqual(tick_ms, latencies)
        self.assertEqual([d['ms'] for d in rig.kinds('slm_response')], latencies)
        report = rig.agent.report()
        self.assertAlmostEqual(report['model_ms_p95'], float(np.percentile(latencies, 95)))
        self.assertAlmostEqual(report['model_ms_p50'], 300.0)
        self.assertGreater(report['model_ms_p95'], 2000)

    def test_dt_ms_between_ticks(self) -> None:
        rig = Rig([pick('wait')], latency_ms=500.0)
        rig.step()
        rig.step()
        stats = rig.kinds('tick_stats')
        self.assertEqual(stats[0]['dt_ms'], 0.0)
        self.assertEqual(stats[1]['dt_ms'], 600.0)       # 모델 500 + 틱 간격 100
        self.assertEqual(stats[0]['frame_age_ms'], 0.0)

    def test_rejected_call_wait_also_counted(self) -> None:
        rig = Rig([SlmError('x')], latency_ms=700.0)
        rig.step()
        self.assertEqual(rig.agent.report()['model_ms_p50'], 700.0)

    def test_empty_report(self) -> None:
        report = Rig([pick('wait')]).agent.report()
        self.assertEqual(report['model_ms_p95'], 0.0)
        self.assertEqual(report['ticks'], 0)


class StopTest(unittest.TestCase):
    def test_stopped_does_not_ask(self) -> None:
        rig = Rig([pick('forward')])
        rig.game.is_stopped = True
        rig.step()
        self.assertEqual(rig.client.calls, [])
        self.assertEqual(rig.events, [])
        self.assertEqual(rig.agent.report()['ticks'], 0)

    def test_no_frame_does_not_ask(self) -> None:
        rig = Rig([pick('forward')])
        rig.game.latest = lambda: None
        rig.step()
        self.assertEqual(rig.client.calls, [])


class ProgressTest(unittest.TestCase):
    def test_progress_after_move(self) -> None:
        rig = Rig([pick('forward'), pick('forward'), pick('forward')])
        rig.step()
        self.assertEqual(rig.kinds('progress'), [])       # 비교할 직전 프레임이 없다
        rig.step(gap_ms=300)
        progress = rig.kinds('progress')
        self.assertEqual(len(progress), 1)
        self.assertEqual(progress[0]['signal'], 'motion')
        self.assertGreater(progress[0]['value'], 0.03)
        rig.step(gap_ms=300)                              # 1초가 안 지났다
        self.assertEqual(len(rig.kinds('progress')), 1)

    def test_progress_throttled_to_once_per_second(self) -> None:
        rig = Rig([pick('forward')])
        for _ in range(6):
            rig.step(gap_ms=300)
        stamps = len(rig.kinds('progress'))
        self.assertGreaterEqual(stamps, 1)
        self.assertLessEqual(stamps, 2)                   # 1.8초 동안

    def test_no_progress_after_wait_or_look(self) -> None:
        rig = Rig([pick('look_left'), pick('wait'), pick('look_right'), pick('wait')])
        for _ in range(4):
            rig.step(gap_ms=300)
        self.assertEqual(rig.kinds('progress'), [])

    def test_no_progress_when_screen_static(self) -> None:
        rig = Rig([pick('forward')])
        rig.game.freeze_capture()
        rig.step()
        rig.step()
        self.assertEqual(rig.kinds('progress'), [])


class RunTest(unittest.TestCase):
    def test_run_ends_on_stop_and_releases(self) -> None:
        clock = FakeClock()
        game = SpyGame(clock)
        called = threading.Event()

        class SignalClient(FakeClient):
            def ask(self, *a, **kw):
                called.set()
                return super().ask(*a, **kw)

        client = SignalClient(clock, [pick('forward')])
        agent = SlmOnlyAgent(GameCard.from_dict(sim_card()), game, game, clock=clock, client=client)
        stop = threading.Event()
        thread = threading.Thread(target=agent.run, args=(stop,), daemon=True)
        thread.start()
        self.assertTrue(called.wait(5))
        stop.set()
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertGreaterEqual(game.release_calls, 1)
        self.assertGreaterEqual(agent.report()['ticks'], 1)

    def test_run_ends_after_seconds(self) -> None:
        rig = Rig([pick('wait')], latency_ms=1000.0, game_cls=SpyGame)
        rig.agent.run(threading.Event(), seconds=2.5)
        self.assertEqual(rig.agent.report()['ticks'], 3)
        self.assertEqual(rig.game.release_calls, 1)

    def test_tick_exception_is_contained(self) -> None:
        rig = Rig([pick('forward')], game_cls=SpyGame)
        stop = threading.Event()

        def boom():
            stop.set()
            raise RuntimeError('capture died')

        rig.game.latest = boom
        rig.agent.run(stop)
        report = rig.agent.report()
        self.assertEqual(report['errors'], 1)
        self.assertEqual(rig.game.release_calls, 2)        # 예외 틱 + 끝날 때


class ContractTest(unittest.TestCase):
    def test_event_shapes_match_contract(self) -> None:
        rig = Rig([pick('forward'), pick('look_left'), SlmError('x'), pick('wait')])
        for gap in (100, 300, 300, 300):
            rig.step(gap_ms=gap)
        seen = set()
        for _, kind, data in rig.events:
            self.assertIn(kind, EVENT_KINDS)
            self.assertEqual(set(data), set(EVENT_DATA[kind].split(', ')), kind)
            seen.add(kind)
        self.assertTrue({'intent', 'slm_request', 'slm_response', 'slm_rejected',
                         'tick_stats', 'progress'} <= seen)

    def test_report_keys_and_flags(self) -> None:
        rig = Rig([pick('forward')])
        rig.step()
        report = rig.agent.report()
        self.assertEqual(report['driver'], 'slm_only')
        for key in ('ticks', 'actions', 'model_ms_p50', 'model_ms_p95', 'rejected',
                    'intents_sent', 'intents_refused', 'errors'):
            self.assertIn(key, report)
        self.assertEqual((report['tree_errors'], report['monitor_errors']), (0, 0))
        self.assertIsNone(report['probe'])
        self.assertIsNone(report['perception'])
        self.assertFalse(rig.agent.forbidden_entered)
        self.assertEqual(report['actions'], {'forward': 1})
        self.assertEqual(report['intents_sent'], 1)

    def test_report_has_extra_controls_and_objective(self) -> None:
        rig = Rig([pick('wait')], objective='go', extra_controls={'map': 'm'})
        report = rig.agent.report()
        self.assertEqual(report['extra_controls'], {'map': 'm'})
        self.assertEqual(report['objective'], 'go')
        empty = Rig([pick('wait')]).agent.report()
        self.assertEqual((empty['extra_controls'], empty['objective']), ({}, ''))


if __name__ == '__main__':
    unittest.main()
