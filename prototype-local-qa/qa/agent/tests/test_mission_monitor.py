"""MissionMonitor 시험: 퀘스트 문구 변화 -> 목표 사건, 전투 가장자리 -> 전투 사건, 카드 절이 없으면 꺼짐."""
import unittest

from agent.contracts import Blackboard, Observation
from agent.runtime.mission_monitor import MissionMonitor, edit_ratio

MS = 1_000_000
A = 'Find the terminal in the lab'
B = 'Escape through the north door'


class FakeCard:
    def __init__(self, quest=None, combat=None):
        self._quest = quest
        self._combat = combat

    def mission(self):
        return {'quest': self._quest} if self._quest is not None else None

    def combat_hud(self):
        return self._combat


class Rig:
    def __init__(self, card):
        self.events = []
        self.bb = Blackboard()
        self.mon = MissionMonitor(card, lambda src, kind, data: self.events.append((src, kind, dict(data))))
        self.t = 0

    def read(self, raw, t_ns=None):
        """새 글자 기록 하나(t_ns를 주지 않으면 늘 새 기록)를 먹인다."""
        self.t += 100 * MS
        t = self.t if t_ns is None else t_ns
        self.mon.update({'text': {'quest': {'text': raw.lower(), 'raw': raw, 't_ns': t}}}, self.t, self.bb)

    def combat(self, on, frac=0.5):
        self.t += 100 * MS
        obs = Observation(self.t, 1, 's', 1.0, {'combat': on, 'combat_frac': frac})
        self.mon.update({'obs': obs}, self.t, self.bb)

    def kinds(self):
        return [e[1] for e in self.events]


def quest_rig(**quest):
    return Rig(FakeCard(quest={'roi': 'quest', **quest}))


class EditRatioTest(unittest.TestCase):
    def test_values(self):
        self.assertEqual(edit_ratio('', ''), 0.0)
        self.assertEqual(edit_ratio('abc', 'abc'), 0.0)
        self.assertEqual(edit_ratio('abc', 'xyz'), 1.0)
        self.assertAlmostEqual(edit_ratio('abcd', 'abxd'), 0.25)
        self.assertAlmostEqual(edit_ratio('abcd', 'ab'), 0.5)


class QuestTest(unittest.TestCase):
    def test_first_objective_is_start_only(self):
        r = quest_rig()
        r.read(A)
        self.assertEqual(r.events, [])                  # 한 번 읽은 것으로는 확정하지 않는다
        r.read(A)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.events[0], ('mission', 'objective_start',
                                       {'id': 'quest:1', 'type': 'quest', 'text': A}))
        self.assertEqual(r.events[1], ('mission', 'progress', {'signal': 'objective', 'value': 1}))
        obj = r.bb.get('objective')
        self.assertEqual((obj['id'], obj['type'], obj['text'], obj['t_ns']), ('quest:1', 'quest', A, r.t))

    def test_single_misread_is_ignored(self):
        r = quest_rig()
        r.read(A)
        r.read(A)
        n = len(r.events)
        r.read(B)                                       # 한 번 튄 오독
        r.read(A)
        r.read(A)
        self.assertEqual(len(r.events), n)
        self.assertEqual(r.bb.get('objective')['id'], 'quest:1')

    def test_small_jitter_is_same_objective(self):
        r = quest_rig()
        r.read(A)
        r.read(A)
        r.read('Find the terminai in the lab')          # 글자 하나 오독
        r.read('Find the terminal in the lab')
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])

    def test_different_garbled_reads_are_not_a_new_objective(self):
        # main-live 11차 20261205-040056 381.3~382.8초: 밝은 배경에서 OCR 네 번이 서로 다르게 깨졌다.
        # 'meet wit i'와 'meet wi a'는 0.2쯤 달라 예전(연속 판정 0.25)에는 새 목표로 확정됐다
        r = quest_rig(stable_reads=2, min_change=0.25)
        r.read('Meet with Placide’s people.')
        r.read('Meet with Placide’s people.')
        for raw in ('meet} ~~“ -', 'meet with plt a.', 'meet wit i"', 'meet wi “a'):
            r.read(raw)
        r.read('Meet with Placide’s people.')
        r.read('Meet with Placide’s people.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])

    def test_stable_change_emits_done_then_start_with_paired_ids(self):
        r = quest_rig()
        r.read(A)
        r.read(A)
        r.t += 2000 * MS
        r.read(B)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])    # 아직 한 번만 읽었다
        r.read(B)
        self.assertEqual(r.kinds(), ['objective_start', 'progress',
                                     'objective_done', 'objective_start', 'progress'])
        done, start, prog = r.events[2], r.events[3], r.events[4]
        self.assertEqual(done[2]['id'], 'quest:1')
        self.assertIs(done[2]['ok'], True)
        self.assertGreater(done[2]['ms'], 2000)
        self.assertEqual(start[2], {'id': 'quest:2', 'type': 'quest', 'text': B})
        self.assertEqual(prog[2], {'signal': 'objective', 'value': 2})
        self.assertEqual(r.bb.get('objective')['id'], 'quest:2')
        self.assertEqual(r.mon.stats()['objectives'], 2)
        self.assertEqual(r.mon.stats()['last_objective'], B)

    def test_empty_and_short_text_ignored(self):
        r = quest_rig()
        for raw in ('', '   ', 'ab', '!!!', 'abcde'):
            r.read(raw)
        r.read('')
        self.assertEqual(r.events, [])
        s = r.mon.stats()
        self.assertEqual((s['quest_reads'], s['ignored_reads'], s['objectives']), (6, 6, 0))

    def test_short_read_does_not_break_the_run(self):
        r = quest_rig()
        r.read(A)
        r.read('')
        r.read(A)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])

    def test_min_chars_from_card(self):
        r = quest_rig(min_chars=2)
        r.read('ab')
        r.read('ab')
        self.assertEqual(r.events[0][2]['text'], 'ab')

    def test_same_t_ns_is_not_counted(self):
        r = quest_rig()
        r.read(A, t_ns=5)
        r.read(A, t_ns=5)
        r.read(A, t_ns=5)
        self.assertEqual(r.events, [])
        self.assertEqual(r.mon.stats()['quest_reads'], 1)
        r.read(A, t_ns=6)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.mon.stats()['quest_reads'], 2)

    def test_stable_reads_from_card(self):
        r = quest_rig(stable_reads=3)
        r.read(A)
        r.read(A)
        self.assertEqual(r.events, [])
        r.read(A)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])

    def test_min_change_from_card(self):
        r = quest_rig(min_change=0.02)
        r.read(A)
        r.read(A)
        r.read('Find the terminai in the lab')
        r.read('Find the terminai in the lab')
        self.assertEqual(r.kinds(), ['objective_start', 'progress',
                                     'objective_done', 'objective_start', 'progress'])

    def test_punctuation_and_case_do_not_change_the_goal(self):
        r = quest_rig()
        r.read(A)
        r.read(A)
        r.read('FIND THE TERMINAL, IN THE LAB!')
        r.read('FIND THE TERMINAL, IN THE LAB!')
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])

    def test_missing_or_malformed_text_is_ignored(self):
        r = quest_rig()
        for snap in ({}, {'text': None}, {'text': {}}, {'text': {'quest': 'x'}},
                     {'text': {'quest': {'raw': A}}}, {'text': {'quest': {'raw': 5, 't_ns': 1}}}, None, 7):
            r.mon.update(snap, 1, r.bb)
        self.assertEqual(r.events, [])
        self.assertEqual(r.mon.stats()['quest_reads'], 0)


class CombatTest(unittest.TestCase):
    def rig(self):
        return Rig(FakeCard(combat={'checks': [{'rect': [0, 0, 1, 1], 'ranges': [], 'gt': 0.3}]}))

    def test_edges_emit_start_and_end_with_ms(self):
        r = self.rig()
        r.combat(False)
        r.combat(True, frac=0.4)
        r.combat(True, frac=0.9)                        # 계속 참이면 다시 내지 않는다
        r.combat(True)
        r.combat(False)
        r.combat(False)
        self.assertEqual(r.kinds(), ['combat_start', 'combat_end'])
        self.assertEqual(r.events[0], ('mission', 'combat_start', {'frac': 0.4}))
        self.assertEqual(r.events[1], ('mission', 'combat_end', {'ms': 300.0}))
        s = r.mon.stats()
        self.assertEqual((s['combat_episodes'], s['combat_ms']), (1, 300.0))

    def test_two_episodes_sum_ms(self):
        r = self.rig()
        for on in (True, False, True, True, False):
            r.combat(on)
        self.assertEqual(r.kinds(), ['combat_start', 'combat_end', 'combat_start', 'combat_end'])
        s = r.mon.stats()
        self.assertEqual((s['combat_episodes'], s['combat_ms']), (2, 300.0))

    def test_no_obs_or_no_signal_is_ignored(self):
        r = self.rig()
        r.mon.update({'obs': None}, 1, r.bb)
        r.mon.update({'obs': Observation(0, 0, 's', 1.0, {})}, 2, r.bb)
        r.mon.update({'obs': Observation(0, 0, 's', 1.0, {'combat': 'yes'})}, 3, r.bb)
        r.mon.update({}, 4, r.bb)
        self.assertEqual(r.events, [])

    def test_missing_frac_defaults_to_zero(self):
        r = self.rig()
        r.mon.update({'obs': Observation(0, 0, 's', 1.0, {'combat': True})}, 1, r.bb)
        self.assertEqual(r.events[0][2], {'frac': 0.0})

    def test_combat_without_quest_section_still_works_and_quest_ignored(self):
        r = self.rig()
        r.mon.update({'text': {'quest': {'raw': A, 't_ns': 1}}}, 1, r.bb)
        self.assertEqual(r.events, [])
        self.assertEqual(r.mon.stats()['quest_reads'], 0)


class DisabledTest(unittest.TestCase):
    def test_card_without_sections_does_nothing(self):
        r = Rig(FakeCard())
        self.assertFalse(r.mon.enabled)
        for _ in range(3):
            r.read(A)
            r.combat(True)
        self.assertEqual(r.events, [])
        self.assertIsNone(r.bb.get('objective'))
        self.assertEqual(r.mon.stats(), {'objectives': 0, 'last_objective': '', 'combat_episodes': 0,
                                         'combat_ms': 0.0, 'quest_reads': 0, 'ignored_reads': 0})

    def test_card_without_methods_does_nothing(self):
        r = Rig(object())
        r.read(A)
        r.combat(True)
        self.assertEqual(r.events, [])

    def test_mission_without_quest_does_nothing(self):
        class Card:
            def mission(self):
                return {'prompt': {'roi': 'p', 'control': 'advance'}}

            def combat_hud(self):
                return None
        r = Rig(Card())
        r.read(A)
        r.read(A)
        self.assertEqual(r.events, [])


if __name__ == '__main__':
    unittest.main()
