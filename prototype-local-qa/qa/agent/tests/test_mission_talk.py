"""TalkHold(mission_talk) 시험: 대화 유지의 시작(누름·선택지 화면), idle 시계(대화 표시로 되돌림, gameplay에서만 흐름),
풀림(목표 바뀜·전투·idle·max). 카드·블랙보드는 가짜이고 시계는 직접 올린다. 시험: python -m unittest agent.tests.test_mission_talk"""
import unittest

from agent.contracts import Belief, Blackboard, Observation
from agent.runtime.mission_talk import TalkHold, talk_hold_enabled

MS = 1_000_000
NOW = 100_000 * MS


class TCard:
    def __init__(self, mission) -> None:
        self._mission = mission

    def mission(self):
        return self._mission


def card(**over) -> TCard:
    return TCard({'talk_hold': {'idle_ms': 20000, 'max_ms': 180000, 'confirm_ms': 10000, 'block_ms': [60000, 120000, 300000],
                                **over}})


class TalkHoldTest(unittest.TestCase):
    def setUp(self) -> None:
        self.make()

    def make(self, **over) -> None:
        self.events = []
        self.bb = Blackboard({'objective': {'id': 'quest:1'}})
        self.h = TalkHold(card(**over), lambda src, kind, data: self.events.append((src, kind, data)))
        self.t = 0                                    # ms

    def tick(self, dt_ms=100, cls='gameplay', press=False, cue=False, combat=False, objective=None, sub=False,
             text='(cue)') -> None:
        self.t += dt_ms
        now = NOW + self.t * MS
        self.bb.set('belief', Belief(cls, cls, 0, 1, 1.0))
        if objective is not None:
            self.bb.set('objective', {'id': objective})
        if press:
            self.bb.set('talk_pressed_ns', now)
            self.bb.set('mission_prompt', {'text': text, 'tries': 1, 'blocked': {}})
        self.bb.set('obs', Observation(now, self.t, cls, 1.0, {'combat': combat, 'talk_cue': cue, 'talk_sub': sub}))
        self.h.update(self.bb.snapshot(), now, self.bb)

    def wait(self, ms, **kw) -> None:
        for _ in range(ms // 100):
            self.tick(**kw)

    def active(self) -> bool:
        return self.bb.get('talk_hold')['active']

    def kinds(self, kind):
        return [d for s, k, d in self.events if k == kind]

    # ------------------------------------------------------------ 시작

    def test_enabled_only_with_the_section(self):
        self.assertTrue(talk_hold_enabled(card()))
        self.assertFalse(talk_hold_enabled(TCard({'prompt': {}})))
        self.assertFalse(talk_hold_enabled(TCard(None)))
        self.assertFalse(talk_hold_enabled(object()))

    def test_nothing_starts_without_a_press_or_dialog(self):
        self.wait(1000)
        self.assertFalse(self.active())
        self.wait(1000, cue=True)                      # 'Skip Ahead'만으로는 시작하지 않는다(따라 걷는 대사)
        self.assertFalse(self.active())
        self.assertEqual(self.events, [])

    def test_press_starts_and_the_same_press_does_not_restart(self):
        self.tick(press=True)
        self.assertTrue(self.active())
        self.assertEqual(self.kinds('talk_hold_start'), [{'cause': 'press', 'objective': 'quest:1'}])
        self.assertEqual(self.bb.get('talk_hold')['cause'], 'press')
        self.wait(20000)                               # 같은 talk_pressed_ns는 새 누름이 아니다
        self.assertFalse(self.active())
        self.wait(1000)
        self.assertEqual(len(self.kinds('talk_hold_start')), 1)

    def test_dialog_class_starts(self):
        self.tick(cls='dialog')
        self.assertEqual(self.kinds('talk_hold_start'), [{'cause': 'dialog', 'objective': 'quest:1'}])

    def test_no_start_in_combat(self):
        self.tick(press=True, combat=True)
        self.assertFalse(self.active())

    # ------------------------------------------------------------ idle 시계

    def test_idle_releases_after_idle_ms_of_gameplay(self):
        self.tick(press=True, sub=True)
        self.wait(19_900)
        self.assertTrue(self.active())
        self.tick()
        self.assertFalse(self.active())
        self.assertEqual(self.kinds('talk_hold_end'), [{'reason': 'idle', 'ms': 20000}])

    def test_talk_signs_reset_the_idle_clock(self):
        # 26차: 65.3초 F에서 73.2초 선택지까지 7.9초, 그 뒤 'Skip Ahead'가 20.8초 이어졌다
        self.tick(press=True)
        self.wait(7900)
        self.tick(cls='dialog')
        self.wait(20_800, cue=True)
        self.assertTrue(self.active())
        self.assertEqual(self.bb.get('talk_hold')['idle_ms'], 0)
        self.wait(19_900)
        self.assertTrue(self.active())
        self.tick()
        self.assertEqual(self.kinds('talk_hold_end')[-1]['reason'], 'idle')

    def test_subtitles_reset_the_idle_clock_but_do_not_start(self):
        # 26차 247~249초: 다시 시작한 대사는 'Skip Ahead' 없이 자막만 떴다
        self.wait(2000, sub=True)
        self.assertFalse(self.active())
        self.tick(press=True, sub=True)
        self.wait(19_000)
        self.wait(25_000, sub=True)
        self.assertTrue(self.active())
        self.wait(19_900)
        self.assertTrue(self.active())
        self.tick()
        self.assertEqual(self.kinds('talk_hold_end')[-1]['reason'], 'idle')

    def test_a_new_press_resets_the_idle_clock(self):
        self.tick(press=True, sub=True)
        self.wait(15_000)
        self.tick(press=True)
        self.wait(15_000)
        self.assertTrue(self.active())
        self.assertEqual(len(self.kinds('talk_hold_start')), 1)

    def test_other_classes_freeze_the_idle_clock(self):
        self.tick(press=True, sub=True)
        self.wait(15_000)
        self.wait(30_000, cls='cutscene')
        self.assertTrue(self.active())
        self.wait(4_900)
        self.assertTrue(self.active())
        self.tick()
        self.assertFalse(self.active())

    # ------------------------------------------------------------풀림

    def test_objective_change_releases_and_does_not_restart_on_that_tick(self):
        self.tick(press=True)
        self.wait(3000)
        self.tick(cls='dialog', objective='quest:2')
        self.assertFalse(self.active())
        self.assertEqual(self.kinds('talk_hold_end'), [{'reason': 'objective', 'ms': 3100}])
        self.tick(cls='dialog')                       # 대화가 이어지면 새 목표로 다시 시작한다
        self.assertEqual(self.kinds('talk_hold_start')[-1], {'cause': 'dialog', 'objective': 'quest:2'})

    def test_objective_appearing_after_start_counts_as_a_change(self):
        self.bb.set('objective', None)
        self.tick(press=True)
        self.tick(objective='quest:1')
        self.assertEqual(self.kinds('talk_hold_end')[-1]['reason'], 'objective')

    def test_combat_releases(self):
        self.tick(press=True)
        self.tick(combat=True)
        self.assertFalse(self.active())
        self.assertEqual(self.kinds('talk_hold_end')[-1]['reason'], 'combat')

    def test_max_ms_caps_a_hold_that_never_goes_idle(self):
        self.make(max_ms=10_000)
        self.tick(press=True)
        self.wait(9_900, cue=True)
        self.assertTrue(self.active())
        self.tick(cue=True)
        self.assertFalse(self.active())
        self.assertEqual(self.kinds('talk_hold_end')[-1], {'reason': 'max', 'ms': 10_000})
        self.assertEqual(self.h.stats(), {'starts': 1, 'ends': {'max': 1}, 'active': False})

    def test_bad_inputs_are_ignored(self):
        self.bb.set('talk_pressed_ns', True)
        self.bb.set('objective', 'x')
        self.bb.set('obs', None)
        self.h.update(self.bb.snapshot(), NOW, self.bb)
        self.assertEqual(self.bb.get('talk_hold'), {'active': False, 'since_ns': None, 'cause': None, 'idle_ms': 0,
                                                    'block': None})

    # ------------------------------------------------------------ 대화 확인(29차 bark)

    def test_bark_press_without_talk_releases_and_blocks_the_cue(self):
        # 29차 20261205-095131: '[F] Talk' 뒤 위 가운데 한 줄 대사만 뜨고 5.4초마다 다시 눌렀다
        self.tick(press=True)
        self.wait(5400)
        self.tick(press=True)                          # 확인 전 누름은 유지를 늘리지 않는다
        self.wait(4400)
        self.assertTrue(self.active())
        self.tick()
        self.assertFalse(self.active())
        self.assertEqual(self.kinds('talk_hold_end'), [{'reason': 'no_talk', 'ms': 10000}])
        self.assertEqual(self.kinds('prompt_blocked'), [{'text': '(cue)', 'tries': 2, 'block_ms': 60000}])
        self.assertEqual(self.bb.get('talk_hold')['block'], {'text': '(cue)', 'until_ns': NOW + 70_100 * MS})
        self.wait(59_900)
        self.assertIsNotNone(self.bb.get('talk_hold')['block'])
        self.tick()
        self.assertIsNone(self.bb.get('talk_hold')['block'])

    def test_repeated_bark_blocks_longer_and_a_talk_or_new_objective_resets(self):
        # 30분 실행에서 같은 bark를 60초마다 다시 누르지 않게: 60 -> 120 -> 300 -> 300초
        def bark():
            self.tick(press=True)
            self.wait(10_000)
            return self.kinds('prompt_blocked')[-1]['block_ms']
        self.assertEqual([bark() for _ in range(4)], [60000, 120000, 300000, 300000])
        self.tick(press=True, sub=True)                # 대화가 되면 다시 센다
        self.wait(20_000)
        self.assertEqual(bark(), 60000)
        self.assertEqual(bark(), 120000)
        self.tick(objective='quest:2')                 # 목표가 바뀌어도 다시 센다
        self.assertEqual(bark(), 60000)
        self.tick(press=True, text='talk')             # 안내마다 따로 센다
        self.wait(10_000)
        self.assertEqual(self.kinds('prompt_blocked')[-1], {'text': 'talk', 'tries': 1, 'block_ms': 60000})

    def test_text_press_blocks_its_text(self):
        self.tick(press=True, text='talk')
        self.wait(10_000)
        self.assertEqual(self.bb.get('talk_hold')['block']['text'], 'talk')

    def test_talk_signs_within_confirm_ms_keep_the_hold(self):
        # 27차: '(cue)' 뒤 0.4초에 자막, 26차: F 뒤 자막 없이 8.0초 만에 선택지
        for kw in ({'sub': True}, {'cue': True}, {'cls': 'dialog'}, {'cls': 'cutscene'}):
            with self.subTest(kw=kw):
                self.make()
                self.tick(press=True)
                self.wait(7900)
                self.tick(**kw)
                self.wait(11_000)                      # confirm_ms를 넘겼고 idle_ms(20초)는 안 넘었다
                self.assertTrue(self.active())
                self.assertEqual(self.kinds('prompt_blocked'), [])

    def test_confirm_clock_counts_only_gameplay(self):
        self.tick(press=True)
        self.wait(9_000)
        self.wait(30_000, cls='pause_menu')
        self.wait(900)
        self.assertTrue(self.active())
        self.tick()
        self.assertEqual(self.kinds('talk_hold_end')[-1]['reason'], 'no_talk')

    def test_dialog_start_needs_no_confirmation(self):
        self.tick(cls='dialog')
        self.wait(15_000)
        self.assertTrue(self.active())
        self.assertIsNone(self.bb.get('talk_hold')['block'])


if __name__ == '__main__':
    unittest.main()
