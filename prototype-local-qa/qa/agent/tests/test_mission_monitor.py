"""MissionMonitor 시험: 퀘스트 문구 변화 -> 목표 사건, 전투 가장자리 -> 전투 사건, 카드 절이 없으면 꺼짐."""
import unittest

from agent.contracts import Belief, Blackboard, Observation
from agent.runtime.mission_monitor import FAMILY_KEEP, MissionMonitor, edit_ratio, partial_ratio

MS = 1_000_000
A = 'Find the terminal in the lab'
B = 'Escape through the north door'


class FakeCard:
    def __init__(self, quest=None, combat=None, retreat=None):
        self._quest = quest
        self._combat = combat
        self._retreat = retreat

    def mission(self):
        out = {k: v for k, v in (('quest', self._quest), ('retreat', self._retreat)) if v is not None}
        return out or None

    def combat_hud(self):
        return self._combat


class Rig:
    def __init__(self, card):
        self.events = []
        self.bb = Blackboard()
        self.mon = MissionMonitor(card, lambda src, kind, data: self.events.append((src, kind, dict(data))))
        self.t = 0

    def read(self, raw, t_ns=None, cls='gameplay', since_ns=0):
        """새 글자 기록 하나(t_ns를 주지 않으면 늘 새 기록)를 먹인다. cls·since_ns는 그때 믿음(cls None이면 믿음 없음)."""
        self.t += 100 * MS
        t = self.t if t_ns is None else t_ns
        snap = {'text': {'quest': {'text': raw.lower(), 'raw': raw, 't_ns': t}}}
        if cls is not None:
            snap['belief'] = Belief(cls, cls, since_ns, 1, 1.0)
        self.mon.update(snap, self.t, self.bb)

    def combat(self, on, frac=0.5, seen=None, cover=None):
        self.t += 100 * MS
        signals = {'combat': on, 'combat_frac': frac}
        if seen is not None:
            signals['enemy_seen'] = seen
        if cover is not None:
            signals['enemy_cover'] = cover
        obs = Observation(self.t, 1, 's', 1.0, signals)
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

    def test_partial_values(self):
        self.assertEqual(partial_ratio('', 'abc'), 0.0)
        self.assertEqual(partial_ratio('placide s people', 'meet with placide s people'), 0.0)
        self.assertEqual(partial_ratio('meet with plac', 'meet with placide s people'), 0.0)
        self.assertAlmostEqual(partial_ratio('placide s peopie', 'meet with placide s people'), 1 / 16)
        self.assertAlmostEqual(partial_ratio('placide s peoplen', 'meet with placide s people'), 1 / 17)
        self.assertEqual(partial_ratio('abc', 'xyz'), 1.0)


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

    def test_truncated_reads_are_the_same_objective(self):
        # main-live 16차 20261205-054241 528.6~529.6·675.4~676.9·699.9~701.9초의 실제 읽기(text_read) 순서
        r = quest_rig()
        P = 'Meet with Placide’s people.'
        r.read(P)
        r.read(P)
        for raw in ("placide'’s people.", "placide's people.", P, P,
                    'placide’s people.', 'with placide’s people.', P, P,
                    'placide’s people.', '| placide’s people.', 'placide’s people.', P, P):
            r.read(raw)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.bb.get('objective')['text'], P)
        self.assertGreater(r.mon.stats()['partial_reads'], 0)

    def test_end_cut_reads_are_the_same_objective(self):
        # main-live 12차 20261205-041231 474초: 'meet with plac'이 목표 바뀜 두 번으로 잡혔다
        r = quest_rig()
        P = 'Meet with Placide’s people.'
        r.read(P)
        r.read(P)
        r.read('Meet with Plac')
        r.read('Meet with Plac')
        r.read(P)
        r.read(P)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])

    def test_truncated_first_confirm_grows_without_an_event(self):
        r = quest_rig()
        r.read('placide’s people.')
        r.read('placide’s people.')
        t0 = r.bb.get('objective')['t_ns']
        r.read('Meet with Placide’s people.')
        r.read('Meet with Placide’s people.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.bb.get('objective'), {'id': 'quest:1', 'type': 'quest',
                                                 'text': 'Meet with Placide’s people.', 't_ns': t0})
        self.assertEqual(r.mon.stats()['last_objective'], 'Meet with Placide’s people.')
        r.read('placide’s people.')                     # 다시 잘려도 바뀜이 아니다
        r.read('placide’s people.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])

    def test_slightly_cut_first_confirm_is_grown_before_the_other_side_is_cut(self):
        # 재검토 P1: 확정 글자가 온전한 글자와 min_change 안이어도 늘려야 반대쪽이 잘린 읽기가 걸린다
        P = 'Meet with Placide’s people.'
        for first, other in (('with Placide’s people.', 'Meet with plac'),
                             ('Meet with Placide’s peop', 'placide’s people.')):
            r = quest_rig()
            for raw in (first, first, P, P, other, other, P, P):
                r.read(raw)
            self.assertEqual(r.kinds(), ['objective_start', 'progress'], first)
            self.assertEqual(r.mon.stats()['last_objective'], P)

    def test_junk_tail_read_keeps_the_objective(self):
        # 꼬리에 붙은 쓰레기 글자로 확정 글자가 늘어날 수는 있지만(창 안) 목표 id는 그대로이고 잘린 읽기도 계속 걸린다
        r = quest_rig()
        P = 'Meet with Placide’s people.'
        r.read(P)
        r.read(P)
        for raw in ('Meet with Placide’s peoplen#', 'Meet with Placide’s peoplen#',
                    'placide’s people.', 'placide’s people.', 'Meet with plac', 'Meet with plac', P, P):
            r.read(raw)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.bb.get('objective')['id'], 'quest:1')

    def test_grow_window_counts_gameplay_reads_not_time(self):
        # 재검토 P2: 확정 직후 dialog가 길어도 버린 읽기로 창이 닳지 않는다
        r = quest_rig()
        r.read('placide’s people.')
        r.read('placide’s people.')
        for _ in range(30):
            r.read('Meet with Placide’s people.', cls='dialog')
        r.read('Meet with Placide’s people.')
        r.read('Meet with Placide’s people.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.mon.stats()['last_objective'], 'Meet with Placide’s people.')

    def test_same_tail_after_grow_window_is_a_change(self):
        r = quest_rig()
        r.read('placide’s people.')
        r.read('placide’s people.')
        for _ in range(10):                             # GROW_READS(10)가 지났다
            r.read('placide’s people.')
        r.read('Follow Placide’s people.')
        r.read('Follow Placide’s people.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress',
                                     'objective_done', 'objective_start', 'progress'])
        self.assertEqual(r.bb.get('objective')['id'], 'quest:2')

    def test_extension_after_grow_window_is_a_change(self):
        r = quest_rig()
        for _ in range(12):
            r.read('Get in the car')
        r.read('Get in the car with Jackie')
        r.read('Get in the car with Jackie')
        self.assertEqual(r.mon.stats()['objectives'], 2)

    def test_new_objective_inside_the_old_one_is_missed(self):
        # 알려진 대가: 잘린 읽기와 구별할 수 없다
        r = quest_rig()
        r.read('Talk to Jackie (Optional)')
        r.read('Talk to Jackie (Optional)')
        r.read('Talk to Jackie')
        r.read('Talk to Jackie')
        self.assertEqual(r.mon.stats()['objectives'], 1)

    def test_real_change_after_partial_reads_still_counts(self):
        # 사람 녹화 20261204-000857 801초의 진짜 바뀜
        r = quest_rig()
        r.read('Leave Batty’s Hotel')
        r.read('Leave Batty’s Hotel')
        r.read('Batty’s Hotel')
        r.read('Batty’s Hotel')
        r.read('Meet with Placide’s people.')
        r.read('Meet with Placide’s people.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress',
                                     'objective_done', 'objective_start', 'progress'])
        self.assertEqual(r.bb.get('objective')['text'], 'Meet with Placide’s people.')

    def test_a_partial_with_jitter_beyond_the_limit_is_a_change(self):
        r = quest_rig()
        r.read(A)
        r.read(A)
        r.read('Find the xxxxinal')                     # 앞부분과 겹치지만 0.1 넘게 다르다
        r.read('Find the xxxxinal')
        self.assertEqual(r.kinds()[-2:], ['objective_start', 'progress'])
        self.assertEqual(r.mon.stats()['objectives'], 2)

    def test_misread_first_confirm_does_not_split_the_objective(self):
        # 39차 20261205-165235: 'griter the mall.'이 네 번 읽혀 quest:1로 확정되고, 7.5초 'Enterthe mall.'(확정 글자와 0.27)이
        # quest:2가 됐다. 그 사이 같은 목표로 본 읽기와 공백을 뺀 거리로 묶어야 한다
        r = quest_rig(stable_reads=4, min_change=0.25)
        for _ in range(4):
            r.read('griter the mall.')
        for raw in ('Enter the mall.', 'Enter the mall.', 'Enterithe mall.', 'Enter-the mall.', 'Enterthe mall.',
                    'Enterthe mall.', 'Enterthe mall.', 'Enterthe mall.', 'Enter the mall.', 'Enter the mall.'):
            r.read(raw)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.bb.get('objective')['id'], 'quest:1')

    def test_a_read_close_only_to_the_family_is_the_same_objective(self):
        # 'enterithe mall'은 확정 'griter the mall'과 0.27(공백을 빼면 0.31)로 멀지만, 먼저 묶음에 든 'enter the mall'(0.20)과 0.07이다
        r = quest_rig(stable_reads=4, min_change=0.25)
        for raw in ['griter the mall.'] * 4 + ['Enter the mall.'] * 4 + ['Enterithe mall.'] * 4:
            r.read(raw)
        self.assertEqual(r.mon.stats()['objectives'], 1)
        self.assertIn('enter the mall', r.mon._family)

    def test_a_spaced_misread_is_not_a_new_objective(self):
        # 띄어쓰기는 맞고 글자만 틀린 오독: 공백을 센 비율 0.23, 공백을 빼면 0.27
        r = quest_rig(stable_reads=4, min_change=0.25)
        for raw in ['Meet with Placide’s people.'] * 4 + ['Mcet wlth Plaeibe’s pcopie.'] * 4:
            r.read(raw)
        self.assertEqual(r.mon.stats()['objectives'], 1)

    def test_spacing_alone_is_not_a_new_objective(self):
        r = quest_rig(stable_reads=2, min_change=0.1)
        r.read('Enter the mall.')
        r.read('Enter the mall.')
        r.read('Enterthemall.')                         # 공백 둘 빠짐: 공백을 세면 2/14 > 0.1
        r.read('Enterthemall.')
        self.assertEqual(r.mon.stats()['objectives'], 1)

    def test_real_changes_still_count_after_the_family_grows(self):
        # 27차 20261205-091606: Talk -> Enter -> Talk(돌아간 목표도 새 목표다)
        r = quest_rig(stable_reads=2)
        for raw in ('Talk to Placide’s people.', 'Talk to Placide’s people.', 'Talk to Placides people',
                    'Talk to Placides people', 'Talk t0 Placide’s people.', 'Talk t0 Placide’s people.'):
            r.read(raw)
        for raw in ('Enter the mall.', 'Enter the mall.', 'Talk to Placide’s people.', 'Talk to Placide’s people.',
                    'Meet with Placide’s people.', 'Meet with Placide’s people.'):
            r.read(raw)
        starts = [e[2]['text'] for e in r.events if e[1] == 'objective_start']
        self.assertEqual(starts, ['Talk to Placide’s people.', 'Enter the mall.', 'Talk to Placide’s people.',
                                  'Meet with Placide’s people.'])

    def test_the_family_does_not_drift_away_from_the_confirmed_text(self):
        # 한 걸음씩 0.1씩 멀어지는 읽기: 확정 글자와 2 * min_change(0.5) 안인 것만 묶음에 들어가 연쇄가 멈춘다
        r = quest_rig(stable_reads=1, min_change=0.25)
        r.read('abcdefghij')
        for raw in ('abcdefghiX', 'abcdefghXX', 'abcdefgXXX', 'abcdefXXXX', 'abcdeXXXXX'):
            r.read(raw)                                 # 0.1~0.5: 같은 목표, 묶음에 든다
        r.read('abcdXXXXXX')                            # 0.6: 묶음 끝(0.1)과 가까워 같은 목표지만 묶음에는 안 든다
        r.read('abcXXXXXXX')                            # 묶음 끝과 0.2: 아직 같은 목표
        self.assertEqual(r.mon.stats()['objectives'], 1)
        self.assertEqual(r.mon._family[-1], 'abcdexxxxx')
        r.read('abXXXXXXXX')                            # 묶음 어느 것과도 0.3 넘는다: 새 목표
        self.assertEqual(r.mon.stats()['objectives'], 2)
        self.assertEqual(r.mon._family, [])

    def test_the_family_keeps_only_the_latest(self):
        r = quest_rig(stable_reads=1, min_change=0.25)
        r.read('abcdefghijklmnopqrst')
        reads = [f'abcdefghijklmnopqrs{c}' for c in 'ABCDEFGHIJ']    # 확정 글자와 0.05씩: 모두 묶음에 든다
        for raw in reads:
            r.read(raw)
        self.assertEqual(r.mon.stats()['objectives'], 1)
        self.assertEqual(r.mon._family, [x.lower() for x in reads[-FAMILY_KEEP:]])

    def test_reads_outside_gameplay_are_dropped(self):
        # 16차 307·313·419·422초: 분류기가 intro_splash로 믿는 동안 깨진 읽기가 목표 바뀜으로 잡혔다
        r = quest_rig()
        P = 'Meet with Placide’s people.'
        r.read(P)
        r.read(P)
        for raw in ('BL Withiblocide’s pEOpIE ay”', 'BL Withiblocide’s pEOpIE ay”',
                    'SPE Withiplacide’s people', 'SPE Withiplacide’s people'):
            r.read(raw, cls='menu')
        r.read(P)
        r.read(P)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.mon.stats()['not_gameplay_reads'], 4)

    def test_a_non_gameplay_read_breaks_the_run(self):
        r = quest_rig()
        r.read(A)
        r.read(A, cls='loading')
        r.read(A)
        self.assertEqual(r.events, [])                  # 사이에 끊겨 연속 두 번이 아니다
        r.read(A)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])

    def test_read_from_before_the_gameplay_belief_is_dropped(self):
        # 메뉴 동안 찍힌 프레임의 읽기가 믿음이 gameplay로 돌아온 뒤 도착한다
        r = quest_rig()
        r.read(A)
        r.read(A)
        r.read(B, t_ns=r.t + 50 * MS, since_ns=r.t + 60 * MS)
        r.read(B, t_ns=r.t + 50 * MS, since_ns=r.t + 60 * MS)
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.mon.stats()['not_gameplay_reads'], 2)

    def test_read_at_or_after_belief_start_is_kept(self):
        r = quest_rig()
        r.read(A, t_ns=r.t + 100 * MS, since_ns=r.t + 100 * MS)      # since == t_ns
        r.read(A, t_ns=r.t + 100 * MS, since_ns=50 * MS)               # 0 < since < t_ns
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.mon.stats()['not_gameplay_reads'], 0)

    def test_change_during_dialog_is_caught_after_gameplay_returns(self):
        r = quest_rig()
        r.read(A)
        r.read(A)
        r.read(B, cls='dialog')
        r.read(B, cls='dialog')
        self.assertEqual(r.mon.stats()['objectives'], 1)
        r.read(B)
        r.read(B)
        self.assertEqual(r.mon.stats()['objectives'], 2)

    def test_no_belief_counts_as_not_gameplay(self):
        r = quest_rig()
        r.read(A, cls=None)
        r.read(A, cls=None)
        self.assertEqual(r.events, [])
        self.assertEqual(r.mon.stats()['not_gameplay_reads'], 2)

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

    def test_combat_since_ns_marks_the_episode(self):
        # mission_retreat가 전투마다 무기 꺼내기·물러나기 수를 센다
        r = self.rig()
        r.combat(False)
        self.assertIsNone(r.bb.get('combat_since_ns'))
        r.combat(True)
        start = r.t
        r.combat(True)
        self.assertEqual(r.bb.get('combat_since_ns'), start)
        r.combat(False)
        self.assertIsNone(r.bb.get('combat_since_ns'))

    def test_hold_timeout_once_after_hold_max_ms_without_the_skull(self):
        # mission_retreat의 combat_on이 combat_seen_ns로 전투 중 서기를 푼다
        r = Rig(FakeCard(combat={'checks': []}, retreat={'hold_max_ms': 1000}))
        r.combat(True, seen=False)
        start = r.t
        for _ in range(9):
            r.combat(True, seen=False)
        self.assertEqual(r.bb.get('combat_seen_ns'), start)
        self.assertNotIn('combat_hold_timeout', r.kinds())
        r.combat(True, seen=False)
        r.combat(True, seen=False)
        self.assertEqual([e[2] for e in r.events if e[1] == 'combat_hold_timeout'], [{'ms': 1000}])
        r.combat(True, seen=True)                                     # 해골을 다시 보면 다시 센다
        self.assertEqual(r.bb.get('combat_seen_ns'), r.t)
        for _ in range(10):
            r.combat(True)                                            # enemy_seen이 없으면 못 본 것이다
        self.assertEqual(r.kinds().count('combat_hold_timeout'), 2)
        r.combat(False)
        self.assertIsNone(r.bb.get('combat_seen_ns'))

    def test_cover_marker_time_is_kept_per_combat(self):
        # 12-05 Head U2: mission_retreat가 엄폐물 뒤 마름모를 본 뒤 4초 동안 물러나지 않는다
        r = Rig(FakeCard(combat={'checks': []}, retreat={'hold_max_ms': 1000}))
        r.combat(True, seen=False, cover=True)                                   # 전투 첫 관측에서 본 것도 센다
        self.assertEqual(r.bb.get('combat_cover_ns'), r.t)
        first = r.t
        r.combat(True, seen=False, cover=False)
        self.assertEqual(r.bb.get('combat_cover_ns'), first)
        r.combat(True, seen=False, cover=True)
        self.assertEqual(r.bb.get('combat_cover_ns'), r.t)
        for _ in range(12):
            r.combat(True, seen=False, cover=True)
        self.assertEqual(r.kinds().count('combat_hold_timeout'), 1)             # 마름모는 전투 유지 상한을 늘리지 않는다
        r.combat(False)
        self.assertIsNone(r.bb.get('combat_cover_ns'))
        r.combat(True, seen=False)
        self.assertIsNone(r.bb.get('combat_cover_ns'))

    def test_no_hold_timeout_without_the_retreat_section(self):
        r = self.rig()
        for _ in range(500):
            r.combat(True, seen=False)
        self.assertNotIn('combat_hold_timeout', r.kinds())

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
                                         'combat_ms': 0.0, 'quest_reads': 0, 'ignored_reads': 0,
                                         'not_gameplay_reads': 0, 'partial_reads': 0})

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
