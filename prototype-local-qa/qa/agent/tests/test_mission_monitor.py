"""MissionMonitor 시험: 퀘스트 문구 변화 -> 목표 사건, 전투 가장자리 -> 전투 사건, 카드 절이 없으면 꺼짐."""
import unittest

from agent.contracts import Belief, Blackboard, Observation
from agent.runtime.mission_monitor import (AMMO_CONFIRM_READS, AMMO_RELOAD_WAIT_MS, FAMILY_KEEP, GARBLE_READS, HOLD_CHEVRON_STREAK,
                                           MissionMonitor, edit_ratio, partial_ratio, prefix_ratio)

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

    def test_prefix_values(self):
        self.assertEqual(prefix_ratio('', 'abc'), 0.0)
        self.assertEqual(prefix_ratio('abc', 'abcdef'), 0.0)
        self.assertEqual(prefix_ratio('def', 'abcdef'), 1.0)        # 맨 앞에서 시작하지 않으면 걸리지 않는다
        self.assertAlmostEqual(prefix_ratio('enterthemall', 'enterthelmalinny'), 2 / 12)    # 44차 깨진 읽기
        self.assertAlmostEqual(prefix_ratio('talktoplacidespeople', 'meetwithplacidespeople'), 7 / 20)
        self.assertAlmostEqual(prefix_ratio('placidespeople', 'followplacidespeople'), 6 / 14)
        self.assertEqual(prefix_ratio('enterthemall', 'enterthemallandfindjackie'), 0.0)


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

    def test_garbled_reads_of_the_confirmed_text_are_not_a_change(self):
        # 44차 20261205-193144 45.8~52.3초: 확정 'Enter the mall.' 뒤 퀘스트 칸이 약 5초 깨져 읽혀 51.4초에 목표가 바뀐 것으로
        # 잡혔다(앞 고정 비율 0.17~0.25, 확정 글자와의 편집 비율 0.31~0.50)
        r = quest_rig(stable_reads=4, min_change=0.25)
        for _ in range(4):
            r.read('Enter the mall.')
        for raw in ('enterthelmaglinn', 'enterthelmgiinny', 'enterthelmaglinny', 'enterthelmglinny',
                    'enter thelimgiinns', 'enter thélmaliany', 'enterthelmglinny', 'enterthelmdlinny',
                    'enterthelmglinny', 'enterthelmalinny', 'enterthelmgiinny'):
            r.read(raw)
        for _ in range(4):
            r.read('enter the mall.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.bb.get('objective')['id'], 'quest:1')
        self.assertEqual(r.mon.stats()['garbled_reads'], 1)       # 연속 수를 채운 읽기는 10번째 하나뿐

    def test_garble_run_resets_when_the_confirmed_text_is_read_again(self):
        r = quest_rig(stable_reads=4, min_change=0.25)
        for _ in range(4):
            r.read('Enter the mall.')
        for _ in range(2):
            for _ in range(GARBLE_READS + 2):           # 연속 수를 채운 읽기 GARBLE_READS - 1번(한도 안)
                r.read('enterthelmalinny')
            for _ in range(4):                          # 확정 글자를 다시 읽으면 한도가 새로 시작한다
                r.read('enter the mall.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress'])
        self.assertEqual(r.mon.stats()['garbled_reads'], 2 * (GARBLE_READS - 1))

    def test_clean_new_objective_with_the_same_start_is_a_late_change(self):
        # 앞 고정 비율이 0.1 초과 min_change 이하인 깨끗한 새 문구는 GARBLE_READS번만 봐 주고 바뀜으로 센다
        for old, new in (('Leave the bar', 'Leave the building'), ('Find Dex', 'Find Delamain')):
            r = quest_rig(stable_reads=4, min_change=0.25)
            for _ in range(12):
                r.read(old)
            for _ in range(20):
                r.read(new)
            self.assertEqual(r.mon.stats()['objectives'], 2, old)
            self.assertEqual(r.mon.stats()['garbled_reads'], GARBLE_READS, old)
            self.assertEqual(r.bb.get('objective')['id'], 'quest:2', old)

    def test_new_objective_after_a_misread_confirm_is_a_late_change(self):
        # 확정이 오독 'griter the mall.'이고 묶음에 'enter the mall.'이 든 뒤의 진짜 늘어난 목표
        r = quest_rig(stable_reads=4, min_change=0.25)
        for _ in range(4):
            r.read('griter the mall.')
        for _ in range(4):
            r.read('enter the mall.')
        for _ in range(20):
            r.read('Enter the mall and find Jackie')
        self.assertEqual(r.mon.stats()['objectives'], 2)

    def test_same_end_new_objective_changes_right_away(self):
        r = quest_rig(stable_reads=4, min_change=0.25)
        for _ in range(4):
            r.read('Talk to Placide’s people.')
        for _ in range(4):
            r.read('Meet with Placide’s people.')
        self.assertEqual(r.mon.stats()['objectives'], 2)
        self.assertEqual(r.mon.stats()['garbled_reads'], 0)

    def test_extension_that_keeps_the_confirmed_text_intact_is_still_a_change(self):
        r = quest_rig(stable_reads=4, min_change=0.25)
        for _ in range(12):                             # GROW_READS(10)가 지났다
            r.read('Enter the mall')
        for _ in range(4):
            r.read('Enter the mall and find Jackie')
        self.assertEqual(r.mon.stats()['objectives'], 2)
        self.assertEqual(r.mon.stats()['garbled_reads'], 0)

    def test_really_different_objective_is_still_a_change(self):
        r = quest_rig(stable_reads=4, min_change=0.25)
        for _ in range(4):
            r.read('Talk to Placide’s people.')
        for _ in range(4):
            r.read('Enter the mall.')
        self.assertEqual(r.kinds(), ['objective_start', 'progress',
                                     'objective_done', 'objective_start', 'progress'])
        self.assertEqual(r.bb.get('objective')['id'], 'quest:2')
        self.assertEqual(r.mon.stats()['garbled_reads'], 0)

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
        self.assertNotIn('combat_hold_timeout', r.kinds())                      # U4a: 마름모도 전투 유지 시각을 늘린다
        self.assertEqual(r.bb.get('combat_seen_ns'), r.t)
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


class HoldMarkerTest(unittest.TestCase):
    """12-05 Head U4a: 전투 유지 시각(bb.combat_seen_ns, mission_retreat.combat_on의 hold_max_ms)은 해골만이 아니라 마름모와
    같은 자리에서 이어진 고립 갈매기표도 늘린다. 40차 20261205-181721 213~230초 갈매기표 교전 31발 뒤 232.6초에 유지가 풀렸다."""

    def setUp(self):
        self.r = Rig(FakeCard(combat={'checks': []}, retreat={'hold_max_ms': 1000}))
        self.frame = 0

    def feed(self, combat=True, **sig):
        self.r.t += 100 * MS
        self.frame += 1
        obs = Observation(self.r.t, self.frame, 's', 1.0, {'combat': combat, **sig})
        self.r.mon.update({'obs': obs}, self.r.t, self.r.bb)

    def chev(self, x=0.5, y=0.4, combat=True):
        self.feed(combat, enemy_seen=False, enemy_chevron=True, enemy_chevron_x=x, enemy_chevron_y=y)

    def test_streak_must_match_the_engage_streak(self):
        from agent.runtime.mission_combat import CHEVRON_STREAK
        self.assertEqual(HOLD_CHEVRON_STREAK, CHEVRON_STREAK)

    def test_a_steady_chevron_keeps_the_hold(self):
        self.feed(enemy_seen=False)                                     # 전투 시작
        self.chev()
        first = self.r.t
        self.assertNotEqual(self.r.bb.get('combat_seen_ns'), first)     # 한 장(n 1)은 세지 않는다
        self.chev()
        self.assertEqual(self.r.bb.get('combat_seen_ns'), self.r.t)     # 같은 자리 두 장째부터 센다
        for _ in range(30):
            self.chev()
        self.assertNotIn('combat_hold_timeout', self.r.kinds())
        self.assertEqual(self.r.bb.get('combat_seen_ns'), self.r.t)

    def test_a_jumping_or_absent_chevron_does_not_keep_the_hold(self):
        self.feed(enemy_seen=False)
        start = self.r.t
        for k in range(12):
            self.chev(x=0.2 if k % 2 else 0.8)                          # 자리를 뛰는 깜빡임: n은 늘 1
        self.assertEqual(self.r.bb.get('combat_seen_ns'), start)
        self.assertEqual(self.r.kinds().count('combat_hold_timeout'), 1)
        for _ in range(12):
            self.feed(enemy_seen=False, enemy_chevron=False, enemy_chevron_x=-1.0, enemy_chevron_y=-1.0)
        self.assertEqual(self.r.kinds().count('combat_hold_timeout'), 1)
        self.chev()
        self.chev()                                                     # 다시 이어지면 다시 센다(timeout 다시 낼 수 있게)
        self.assertEqual(self.r.bb.get('combat_seen_ns'), self.r.t)
        for _ in range(11):
            self.feed(enemy_seen=False)
        self.assertEqual(self.r.kinds().count('combat_hold_timeout'), 2)

    def test_no_hold_outside_combat(self):
        self.feed(enemy_seen=False)
        self.chev()
        self.chev()
        self.feed(combat=False)
        self.assertIsNone(self.r.bb.get('combat_seen_ns'))
        for _ in range(5):
            self.chev(combat=False)                                     # 전투 신호가 꺼진 뒤에는 유지가 늘지 않는다
            self.feed(combat=False, enemy_cover=True)
        self.assertIsNone(self.r.bb.get('combat_seen_ns'))
        self.assertEqual(self.r.kinds(), ['combat_start', 'combat_end'])


class AimGoodTest(unittest.TestCase):
    """12-05 Head U5: 전투 중 조준선 빨강이나 명중 X를 본 시각(bb.aim_good_ns). 청록 발사 유예와 자리 옮기기의 진척 시각이다."""

    def setUp(self):
        self.r = Rig(FakeCard(combat={'checks': []}, retreat={'hold_max_ms': 45000}))
        self.frame = 0

    def feed(self, combat=True, belief=None, **sig):
        self.r.t += 100 * MS
        self.frame += 1
        obs = Observation(self.r.t, self.frame, 's', 1.0, {'combat': combat, 'enemy_seen': False, **sig})
        snap = {'obs': obs} if belief is None else {'obs': obs, 'belief': Belief('s', belief, 0, 1, 1.0)}
        self.r.mon.update(snap, self.r.t, self.r.bb)

    def test_not_outside_gameplay(self):
        self.feed(reticle_state='cyan')
        for cls in ('dying', 'menu'):                                   # 죽는 화면 빨간 글자·줄무늬(40~43차)
            self.feed(belief=cls, reticle_state='red', hit_confirm=True)
            self.assertIsNone(self.r.bb.get('aim_good_ns'))
        self.feed(belief='gameplay', reticle_state='red')
        self.assertEqual(self.r.bb.get('aim_good_ns'), self.r.t)

    def test_red_or_hit_marker_in_combat(self):
        self.feed(reticle_state='cyan')                                     # 전투 시작: 비운다
        self.assertIsNone(self.r.bb.get('aim_good_ns'))
        self.feed(reticle_state='red')
        red = self.r.t
        self.assertEqual(self.r.bb.get('aim_good_ns'), red)
        for xh in ('cyan', 'unknown', None):
            self.feed(reticle_state=xh)
        self.assertEqual(self.r.bb.get('aim_good_ns'), red)             # 청록·모름은 늘리지 않는다
        self.feed(reticle_state='cyan', hit_confirm=True)                    # 청록인데 맞음(41차 178초)
        self.assertEqual(self.r.bb.get('aim_good_ns'), self.r.t)
        self.feed(reticle_state='cyan', hit_confirm=1)                       # True 그 자체만
        self.assertEqual(self.r.bb.get('aim_good_ns'), self.r.t - 100 * MS)

    def test_cleared_at_combat_start_and_end_and_not_kept_outside(self):
        self.feed(reticle_state='red')
        self.assertEqual(self.r.bb.get('aim_good_ns'), self.r.t)        # 시작 관측도 센다(지운 뒤 쓴다)
        self.feed(combat=False, reticle_state='red')
        self.assertIsNone(self.r.bb.get('aim_good_ns'))
        for _ in range(3):
            self.feed(combat=False, reticle_state='red', hit_confirm=True)
        self.assertIsNone(self.r.bb.get('aim_good_ns'))
        self.feed(reticle_state='cyan')
        self.assertIsNone(self.r.bb.get('aim_good_ns'))                 # 새 전투는 앞 전투 값을 이어받지 않는다


class ReticleRedStreakTest(unittest.TestCase):
    """12-05 Head U5c: gameplay에서 전투 신호가 True인 관측의 조준선 빨강 연속 수(bb.reticle_red_streak). 전투 밖 빨강은 세지 않는다(리뷰 P3)."""

    NEW, ABSENT = object(), object()

    def setUp(self):
        self.r = Rig(FakeCard(combat={'checks': []}))
        self.frame = 0

    def feed(self, state='red', belief='gameplay', frame=NEW, bb=True, **sig):
        """관측 하나(전투 신호는 기본 True, combat=ABSENT면 키 없음). frame을 주지 않으면 새 frame_id, state는 reticle_state 값(ABSENT면 신호 없음),
        belief None이면 믿음 없는 snap."""
        self.r.t += 100 * MS
        if frame is self.NEW:
            self.frame += 1
            frame = self.frame
        signals = {'combat': True, **sig}
        if signals['combat'] is self.ABSENT:
            del signals['combat']
        if state is not self.ABSENT:
            signals['reticle_state'] = state
        obs = Observation(self.r.t, frame, 's', 1.0, signals)
        snap = {'obs': obs} if belief is None else {'obs': obs, 'belief': Belief('s', belief, 0, 1, 1.0)}
        self.r.mon.update(snap, self.r.t, self.r.bb if bb else None)

    def streak(self):
        return self.r.bb.get('reticle_red_streak')

    def test_consecutive_red_observations_count_up_with_frame_and_time(self):
        self.feed()
        self.assertEqual(self.streak(), {'n': 1, 'frame_id': 1, 't_ns': self.r.t})
        self.feed()
        self.assertEqual(self.streak(), {'n': 2, 'frame_id': 2, 't_ns': self.r.t})
        self.feed()
        self.assertEqual(self.streak()['n'], 3)

    def test_the_same_frame_is_counted_once(self):
        self.feed()
        t = self.streak()['t_ns']
        for _ in range(4):
            self.feed(frame=1)                                              # 틱마다 같은 관측을 다시 먹인다
        self.assertEqual(self.streak(), {'n': 1, 'frame_id': 1, 't_ns': t})
        self.feed()
        self.assertEqual(self.streak()['n'], 2)

    def test_anything_but_red_resets_to_zero_and_counts_again_from_one(self):
        for other in ('cyan', 'unknown', None, 'RED', True, self.ABSENT):
            with self.subTest(state=other):
                self.feed()
                self.feed()
                self.assertGreaterEqual(self.streak()['n'], 2)
                self.feed(state=other)
                self.assertEqual(self.streak()['n'], 0)
                self.assertEqual(self.streak()['frame_id'], self.frame)
                self.feed()
                self.assertEqual(self.streak()['n'], 1)
                self.feed(state='cyan')

    def test_not_gameplay_belief_resets(self):
        for cls in ('dead', 'menu', 'dialog', 'forbidden', 'unknown', None):
            with self.subTest(belief=cls):
                self.feed()
                self.feed()
                self.assertGreaterEqual(self.streak()['n'], 2)
                self.feed(belief=cls)                                       # 죽는 화면 빨간 글자·줄무늬도 빨강으로 읽힌다(40~43차)
                self.assertEqual(self.streak()['n'], 0)
                self.feed()
                self.assertEqual(self.streak()['n'], 1)
                self.feed(state='cyan')

    def test_counts_only_while_the_combat_signal_is_true_itself(self):
        for combat in (False, None, 'x', 1, self.ABSENT):                   # 전투 밖·신호 없음·True 아닌 값은 세지 않고 끊는다
            with self.subTest(combat=combat):
                self.feed(state='cyan')
                self.feed()
                self.feed()
                self.assertEqual(self.streak()['n'], 2)
                self.feed(combat=combat)
                self.assertEqual(self.streak()['n'], 0)
                self.feed(combat=combat)
                self.assertEqual(self.streak()['n'], 0)
                self.feed()
                self.assertEqual(self.streak()['n'], 1)

    def test_red_outside_combat_does_not_carry_into_the_first_combat_observation(self):
        for _ in range(4):
            self.feed(combat=False)                                         # 전투 밖 빨강(막 적대로 바뀐 경비원 같은 경우)
            self.assertEqual(self.streak()['n'], 0)
        self.feed()                                                         # 전투 첫 관측: 1이라 아직 쏘지 않는다
        self.assertEqual(self.streak()['n'], 1)
        self.feed()
        self.assertEqual(self.streak()['n'], 2)

    def test_bad_frame_ids_reset_and_never_count(self):
        for bad in (None, True, 'a', 1.5):
            with self.subTest(frame=bad):
                self.feed()
                self.feed()
                self.feed(frame=bad)
                self.assertEqual(self.streak()['n'], 0)
                self.feed(frame=bad)                                        # 알 수 없는 frame_id는 같은 프레임으로도 세지 않는다
                self.assertEqual(self.streak()['n'], 0)

    def test_no_reticle_signal_ever_writes_nothing(self):
        for _ in range(3):
            self.feed(state=self.ABSENT)
        self.assertIsNone(self.streak())
        self.feed()                                                         # 신호가 한 번 오면 그 뒤로는 센다
        self.assertEqual(self.streak()['n'], 1)

    def test_no_blackboard_is_harmless(self):
        self.feed(bb=False)
        self.feed(bb=False)
        self.assertIsNone(self.streak())

    def test_malformed_input_never_raises(self):
        self.r.mon.update({'obs': None}, 1, self.r.bb)
        self.r.mon.update({'obs': Observation(1, 1, 's', 1.0, {'reticle_state': 'red'})}, 1, self.r.bb)   # 믿음 없음
        self.assertEqual(self.streak()['n'], 0)


class ReticleLastTest(unittest.TestCase):
    """12-05 Head U5d: 57차 20261205-224529는 조준선 청록이 프레임마다 깜박였다(243.10 청록, 243.20~243.53 모름, 243.63 청록, 243.73 모름).
    bb.reticle_last는 마지막 청록·빨강 판독 {'state', 'frame_id', 't_ns', 'n'(빨강 연속 수, U5e)}이다. 모름·신호 없음은 앞 값을 두고, gameplay 밖·나쁜 frame_id는 지운다."""

    NEW, ABSENT = object(), object()

    def setUp(self):
        self.r = Rig(FakeCard(combat={'checks': []}))
        self.frame = 0

    def feed(self, state='cyan', belief='gameplay', frame=NEW, obs_t=NEW, **sig):
        """관측 하나(frame을 주지 않으면 새 frame_id, state가 ABSENT면 reticle_state 신호 없음, obs_t는 obs.t_ns로 쓸 값)."""
        self.r.t += 100 * MS
        if frame is self.NEW:
            self.frame += 1
            frame = self.frame
        signals = dict(sig)
        if state is not self.ABSENT:
            signals['reticle_state'] = state
        obs = Observation(self.r.t if obs_t is self.NEW else obs_t, frame, 's', 1.0, signals)
        self.r.mon.update({'obs': obs, 'belief': Belief('s', belief, 0, 1, 1.0)}, self.r.t, self.r.bb)

    def last(self):
        return self.r.bb.get('reticle_last')

    def test_cyan_and_red_write_state_frame_and_observation_time(self):
        for state in ('cyan', 'red'):
            with self.subTest(state=state):
                self.feed(state=state)
                self.assertEqual(self.last(), {'state': state, 'frame_id': self.frame, 't_ns': self.r.t, 'n': 0})

    def test_n_is_the_red_run_at_that_reading(self):
        # U5e: mission_combat이 교전 사이의 빨강이 이어졌는지 본다. 모름은 앞 판독을 두지만 연속은 끊는다
        for state, n in (('red', 1), ('red', 2), ('unknown', 2), ('red', 1), ('cyan', 0), ('red', 1)):
            self.feed(state=state, combat=True)
            self.assertEqual(self.last()['n'], n, state)
        self.feed(state='red', combat=False)                                # 전투 밖 빨강은 연속이 아니다
        self.assertEqual(self.last()['n'], 0)

    def test_combat_signal_does_not_matter(self):
        for combat in (True, False, None):
            with self.subTest(combat=combat):
                self.feed(state='cyan', combat=combat)
                self.assertEqual(self.last()['state'], 'cyan')

    def test_observation_time_is_obs_t_ns_or_now_when_not_a_finite_number(self):
        self.feed(obs_t=12345)
        self.assertEqual(self.last()['t_ns'], 12345)
        for bad in (None, float('nan'), float('inf'), True, 'x'):
            with self.subTest(obs_t=bad):
                self.feed(obs_t=bad)
                self.assertEqual(self.last()['t_ns'], self.r.t)

    def test_unknown_or_missing_signal_keeps_the_previous_value(self):
        self.feed(state='cyan')
        kept = dict(self.last())
        for other in ('unknown', None, 'x', self.ABSENT):
            with self.subTest(state=other):
                self.feed(state=other)
                self.assertEqual(self.last(), kept)
        self.feed(state='red')                                             # 청록-모름-청록 깜박임 사이에 빨강이 오면 바뀐다
        self.assertEqual(self.last()['state'], 'red')

    def test_not_gameplay_belief_clears(self):
        for cls in ('dead', 'menu', 'dialog', 'forbidden', 'unknown'):
            with self.subTest(belief=cls):
                self.feed(state='cyan')
                self.assertIsNotNone(self.last())
                self.feed(state='cyan', belief=cls)                         # 죽음·메뉴에서는 앞 판독이 남지 않는다
                self.assertIsNone(self.last())
                self.feed(state='unknown', belief=cls)
                self.assertIsNone(self.last())

    def test_bad_frame_ids_clear(self):
        for bad in (None, True, 'a', 1.5):
            with self.subTest(frame=bad):
                self.feed(state='red')
                self.assertIsNotNone(self.last())
                self.feed(state='red', frame=bad)
                self.assertIsNone(self.last())

    def test_the_same_frame_is_counted_once(self):
        self.feed(state='cyan')
        first = dict(self.last())
        self.feed(state='red', frame=self.frame)                           # 같은 frame_id를 틱마다 다시 먹여도 다시 세지 않는다
        self.assertEqual(self.last(), first)

    def test_no_reticle_signal_ever_writes_nothing(self):
        for _ in range(3):
            self.feed(state=self.ABSENT)
        self.assertNotIn('reticle_last', self.r.bb.snapshot())
        self.feed(state='cyan')                                             # 신호가 한 번 오면 그 뒤로는 쓴다
        self.assertEqual(self.last()['state'], 'cyan')


class HitAndChevronTest(unittest.TestCase):
    """12-05 Head U3: mission_combat의 chevron_engageable이 쓰는 bb.hit_ns(체력이 줄어든 시각)·bb.chevron_track(같은 자리 연속 관측 수)."""

    def setUp(self):
        self.r = Rig(FakeCard(combat={'checks': []}))
        self.frame = 0

    def feed(self, new_frame=True, dt_ms=100, **sig):
        self.r.t += dt_ms * MS
        if new_frame:
            self.frame += 1
        obs = Observation(self.r.t, self.frame, 's', 1.0, {'combat': True, **sig})
        self.r.mon.update({'obs': obs}, self.r.t, self.r.bb)

    def chev(self, x, y, new_frame=True, **sig):
        self.feed(new_frame, enemy_chevron=True, enemy_chevron_x=x, enemy_chevron_y=y, **sig)
        return self.r.bb.get('chevron_track')['n']

    def test_hit_ns_only_when_hp_drops_while_alive(self):
        self.feed(hp=200)
        self.assertIsNone(self.r.bb.get('hit_ns'))
        self.feed(hp=180)
        hit = self.r.t
        self.assertEqual(self.r.bb.get('hit_ns'), hit)
        for hp in (180, 190, 0, 150, None, 'x', True):                   # 그대로·회복·0(죽음)·리스폰·읽기 실패는 피격이 아니다
            self.feed(hp=hp)
            self.assertEqual(self.r.bb.get('hit_ns'), hit, hp)
        self.feed(hp=120)
        self.assertEqual(self.r.bb.get('hit_ns'), self.r.t)
        hit = self.r.t
        for hp in (117, float('nan'), 115):                              # tol(3) 안 흔들림·NaN은 피격도 기준값도 아니다
            self.feed(hp=hp)
            self.assertEqual(self.r.bb.get('hit_ns'), hit, hp)
        self.feed(hp=111)                                                # 115 -> 111: tol을 넘었다
        self.assertEqual(self.r.bb.get('hit_ns'), self.r.t)

    def reads(self, seq, confirmed=None, dt_ms=100):
        """이 프레임 체력 읽기(hp_read) 열을 dt_ms마다 먹이고 관측마다 bb.hp_dead를 준다. confirmed는 확정 hp(없으면 읽기와 같다)."""
        out = []
        for k, read in enumerate(seq):
            hp = read if confirmed is None else confirmed[k]
            self.feed(dt_ms=dt_ms, hp=hp, hp_read=read)
            out.append(self.r.bb.get('hp_dead'))
        return out

    def test_zero_reads_over_a_second_after_a_fall_are_death_until_respawn(self):
        # 38차 145초: 118에서 0으로 떨어져 0 읽기가 이어졌다. 1초 넘게 이어진 뒤부터 죽음, 리스폰(200 읽기)까지 유지
        dead = self.reads([118] + [0] * 12 + [1] + [0] * 5 + [200])
        self.assertEqual(dead[:12], [False] * 12)                       # 첫 0 읽기부터 1초까지는 열려 있다
        self.assertEqual(dead[12:19], [True] * 7)                        # 죽는 화면의 작은 오독(1) 하나로 풀리지 않는다
        self.assertFalse(dead[19])

    def test_misread_zero_then_unreadable_is_not_death(self):
        # 리뷰 P1: 0 한 번 뒤 숫자를 못 읽는 프레임(안정기가 0을 붙든다)은 0 구간을 늘리지 않는다
        dead = self.reads([200, 96, 0] + [None] * 25 + [1], confirmed=[200, 96] + [0] * 21 + [None] * 5 + [1])
        self.assertFalse(any(dead))

    def test_run39_bright_sky_misreads_are_not_death(self):
        # 39차 290.8~300.4초(살아 있음) 기록된 hp_read를 실제 간격(0.5초)으로: 0·1·3·5·8 오독은 0 읽기가 이어지지 않는다
        seq = [96, 0, None, 1, None, 184, 5, 5, 1, 0, 3, None, None, None, 0, 0, None, 8, 8, None]
        self.assertFalse(any(self.reads(seq, dt_ms=500)))
        self.assertFalse(any(self.reads(seq)))                           # 10 Hz로 눌러도 같다

    def test_one_frame_repeated_during_a_stall_is_not_death(self):
        # 리뷰 P2-A: 지각이 멈춰 같은 0 읽기 프레임이 1.4초 동안 틱마다 다시 와도 한 번만 센다
        self.feed(hp=150, hp_read=150)
        self.feed(hp=150, hp_read=0)
        for _ in range(14):
            self.feed(new_frame=False, hp=150, hp_read=0)
        self.assertFalse(self.r.bb.get('hp_dead'))

    def test_two_zero_reads_across_a_long_unreadable_gap_are_not_death(self):
        # 리뷰 P2-B: 0, 못 읽음 1.2초, 0 -> 구간이 이어지지 않는다(HP_GAP_MS)
        self.assertFalse(any(self.reads([96, 0] + [None] * 12 + [0, None, None, 0])))

    def test_low_hp_and_digit_zero_deaths_are_still_caught(self):
        # 리뷰 P2: 10 -> 4 -> 2 -> 0 같은 낮은 체력 죽음(3초 안 tol 넘는 체력), 101처럼 0 자리가 있어 확정이 늦는 죽음
        dead = self.reads([10, 4, 2] + [0] * 12)
        self.assertTrue(dead[-1])
        dead = self.reads([150] + [0] * 12, confirmed=[150] * 8 + [0] * 5)        # 확정은 늦어도 읽기 0부터 센다
        self.assertTrue(dead[-1])

    def test_zero_without_a_recent_fall_is_not_death(self):
        self.feed(hp=150, hp_read=150)
        self.r.t += 3100 * MS                                            # 3초 넘게 지난 뒤
        self.assertFalse(any(self.reads([2, 0] + [0] * 15, confirmed=[2] * 17)))

    def test_hit_tol_comes_from_the_card(self):
        class Card(FakeCard):
            def hp_number(self):
                return {'tol': 10}
        r = Rig(Card(combat={'checks': []}))
        for k, hp in enumerate((200, 192, 189)):
            r.t += 100 * MS
            r.mon.update({'obs': Observation(r.t, k, 's', 1.0, {'combat': True, 'hp': hp})}, r.t, r.bb)
        self.assertIsNone(r.bb.get('hit_ns'))                            # 8 줄었다(10 안)
        r.t += 100 * MS
        r.mon.update({'obs': Observation(r.t, 9, 's', 1.0, {'combat': None, 'hp': 170})}, r.t, r.bb)
        self.assertEqual(r.bb.get('hit_ns'), r.t)                        # 전투 신호가 없어도 그 시각에 적는다

    def test_chevron_track_counts_observations_in_place(self):
        self.assertEqual(self.chev(0.5, 0.4), 1)
        self.assertEqual(self.chev(0.5, 0.4, new_frame=False), 1)           # 같은 프레임은 두 번 세지 않는다
        self.assertEqual(self.chev(0.5 + 15 / 1280, 0.4 + 15 / 720), 2)     # 20 px 안
        self.assertEqual(self.chev(0.5 + 15 / 1280, 0.4 + 15 / 720), 3)
        self.assertEqual(self.chev(0.5 + 40 / 1280, 0.4), 1)                # 25 px 뛰면 처음부터
        self.feed(enemy_chevron=False, enemy_chevron_x=-1.0, enemy_chevron_y=-1.0)
        self.assertEqual(self.r.bb.get('chevron_track')['n'], 0)
        self.assertEqual(self.chev(0.5 + 40 / 1280, 0.4), 1)                # 놓친 뒤에는 이어지지 않는다
        self.assertEqual(self.chev(-1.0, 0.4), 0)                           # 자리를 모르면 0
        self.assertEqual(self.r.bb.get('chevron_track')['frame_id'], self.frame)

    def test_no_chevron_signal_leaves_the_track_alone(self):
        self.feed(enemy_seen=False)
        self.assertIsNone(self.r.bb.get('chevron_track'))

    def test_gap_without_combat_or_chevron_signal_breaks_the_streak(self):
        # 끊긴 관측을 건너 같은 자리라고 이어 세지 않는다(리뷰 P3-1)
        self.assertEqual(self.chev(0.5, 0.4), 1)
        self.feed(combat=None, enemy_chevron=True, enemy_chevron_x=0.5, enemy_chevron_y=0.4)
        self.assertEqual(self.r.bb.get('chevron_track')['n'], 0)
        self.assertEqual(self.chev(0.5, 0.4), 1)
        self.feed(enemy_seen=False)                                      # enemy_chevron 키가 빠진 관측
        self.assertEqual(self.r.bb.get('chevron_track')['n'], 0)
        self.assertEqual(self.chev(0.5, 0.4), 1)


class AmmoTest(unittest.TestCase):
    """12-05 Head U5 탄약(43차: 탄약이 빈 뒤에도 발사를 163발 눌렀다): 지각의 ammo_mag·ammo_reserve가 gameplay에서 같은 값으로
    AMMO_CONFIRM_READS 관측 잇따르면 bb.ammo_confirmed·ammo_empty·ammo_reload_until_ns로 확정한다."""

    def setUp(self):
        self.r = Rig(FakeCard(combat={'checks': []}))
        self.frame = 0

    def feed(self, mag, reserve, belief='gameplay', same_frame=False, state='s', **sig):
        """탄약 읽기 관측 하나. belief(부류)가 None이면 믿음이 없는 snap. state는 믿음의 상태 이름."""
        self.r.t += 100 * MS
        if not same_frame:
            self.frame += 1
        obs = Observation(self.r.t, self.frame, 's', 1.0, {'combat': False, 'ammo_mag': mag, 'ammo_reserve': reserve, **sig})
        snap = {'obs': obs} if belief is None else {'obs': obs, 'belief': Belief(state, belief, 0, 1, 1.0)}
        self.r.mon.update(snap, self.r.t, self.r.bb)

    def get(self, name):
        return self.r.bb.get(name)

    def test_constants(self):
        self.assertEqual((AMMO_CONFIRM_READS, AMMO_RELOAD_WAIT_MS), (2, 1500))

    def test_two_equal_reads_in_a_row_confirm(self):
        self.feed(30, 90)
        self.assertIsNone(self.get('ammo_confirmed'))
        self.assertIsNone(self.get('ammo_empty'))
        self.feed(30, 90)
        self.assertEqual(self.get('ammo_confirmed'), {'mag': 30, 'reserve': 90, 't_ns': self.r.t})
        self.assertIs(self.get('ammo_empty'), False)
        self.assertIsNone(self.get('ammo_reload_until_ns'))
        t = self.r.t
        self.feed(30, 90)                                                   # 같은 값이 이어져도 확정 시각은 그대로
        self.assertEqual(self.get('ammo_confirmed')['t_ns'], t)
        for reads in ((30, 90), (29, 90), (30, 90), (29, 90), (30, 91)):    # 번갈아 달라지는 읽기는 확정하지 않는다
            self.feed(*reads)
        self.assertEqual(self.get('ammo_confirmed')['t_ns'], t)

    def test_unequal_reads_do_not_confirm(self):
        for reads in ((3, 10), (3, 9), (3, 10), (2, 10)):
            self.feed(*reads)
        self.assertIsNone(self.get('ammo_confirmed'))
        self.assertIsNone(self.get('ammo_empty'))

    def test_empty_only_when_both_are_zero(self):
        self.feed(0, 0)
        self.feed(0, 0)
        self.assertIs(self.get('ammo_empty'), True)
        self.assertEqual(self.get('ammo_confirmed')['mag'], 0)
        self.assertIsNone(self.get('ammo_reload_until_ns'))                 # 예비도 0이면 재장전을 기다리지 않는다
        self.feed(0, 40)
        self.assertIs(self.get('ammo_empty'), True)                         # 한 관측으로는 풀리지 않는다
        self.feed(0, 40)
        self.assertIs(self.get('ammo_empty'), False)
        self.assertIsNotNone(self.get('ammo_reload_until_ns'))

    def test_none_reads_neither_count_nor_clear(self):
        self.feed(5, 10)
        self.feed(None, None)
        self.feed(5, None)                                                  # 한쪽만 읽은 것도 못 읽은 것이다
        self.feed(5, 10)
        self.assertEqual(self.get('ammo_confirmed')['mag'], 5)              # 사이의 None은 잇따름을 끊지 않는다
        for _ in range(3):
            self.feed(0, 0)
            self.feed(None, None)
        self.assertIs(self.get('ammo_empty'), True)
        for _ in range(5):
            self.feed(None, None)
        self.assertIs(self.get('ammo_empty'), True)                         # 못 읽어도 확정을 지우지 않는다
        self.assertEqual(self.get('ammo_confirmed')['mag'], 0)

    def test_reads_outside_gameplay_are_ignored(self):
        for belief in ('menu', 'dying', 'dialog', None):
            with self.subTest(belief=belief):
                self.setUp()
                for _ in range(4):
                    self.feed(0, 0, belief=belief)
                for name in ('ammo_confirmed', 'ammo_empty', 'ammo_reload_until_ns'):
                    self.assertIsNone(self.get(name), name)
        self.setUp()
        self.feed(0, 0)
        self.feed(0, 0, belief='menu')                                      # gameplay 밖 읽기는 세지 않는다
        self.assertIsNone(self.get('ammo_empty'))
        self.feed(0, 0)
        self.assertIs(self.get('ammo_empty'), True)

    def test_a_frame_is_counted_once(self):
        self.feed(7, 7)
        self.feed(7, 7, same_frame=True)
        self.feed(7, 7, same_frame=True)
        self.assertIsNone(self.get('ammo_confirmed'))
        self.feed(7, 7)
        self.assertEqual(self.get('ammo_confirmed')['mag'], 7)

    def test_zero_mag_with_reserve_waits_for_the_auto_reload(self):
        self.feed(1, 60)
        self.feed(1, 60)
        self.assertIsNone(self.get('ammo_reload_until_ns'))
        self.feed(0, 60)
        self.assertIsNone(self.get('ammo_reload_until_ns'))                 # 한 관측은 확정이 아니다
        self.feed(0, 60)
        self.assertEqual(self.get('ammo_reload_until_ns'), self.r.t + AMMO_RELOAD_WAIT_MS * MS)
        self.assertIs(self.get('ammo_empty'), False)
        until = self.get('ammo_reload_until_ns')
        for _ in range(3):
            self.feed(0, 60)                                                # 같은 확정이 이어져도 대기를 늘리지 않는다
        self.assertEqual(self.get('ammo_reload_until_ns'), until)
        self.feed(30, 30)
        self.feed(30, 30)                                                   # 탄창이 차면 대기는 없다
        self.assertIsNone(self.get('ammo_reload_until_ns'))
        self.assertIs(self.get('ammo_empty'), False)

    def test_death_beliefs_clear_the_confirmation_and_the_count(self):
        # 리뷰 P2: 앞 생의 빈 탄약이 리스폰 뒤에 남지 않는다. 카드의 dying·death 상태는 부류가 dead다
        for state, cls in (('s', 'dead'), ('dying', 'gameplay'), ('death', 'gameplay'), ('dying', 'dead')):
            with self.subTest(state=state, cls=cls):
                self.setUp()
                self.feed(0, 60)
                self.feed(0, 60)
                self.assertIsNotNone(self.get('ammo_reload_until_ns'))
                self.feed(None, None, belief=cls, state=state)
                for name in ('ammo_confirmed', 'ammo_empty', 'ammo_reload_until_ns'):
                    self.assertIsNone(self.get(name), name)
                self.feed(0, 0, belief=cls, state=state)                            # 죽어 있는 동안 읽기는 받지 않는다
                self.feed(0, 0, belief=cls, state=state)
                self.assertIsNone(self.get('ammo_empty'))
                self.feed(0, 0)                                                     # 센 읽기도 지웠다: 한 관측은 확정이 아니다
                self.assertIsNone(self.get('ammo_empty'))
                self.feed(0, 0)
                self.assertIs(self.get('ammo_empty'), True)

    def test_hp_death_clears_the_confirmation_and_blocks_reads(self):
        self.feed(0, 0, hp=150, hp_read=150)
        self.feed(0, 0, hp=150, hp_read=150)
        self.assertIs(self.get('ammo_empty'), True)
        for _ in range(12):                                                         # 0 읽기가 1초 넘게 이어진다: bb.hp_dead
            self.feed(None, None, hp=None, hp_read=0)
        self.assertIs(self.get('hp_dead'), True)
        for name in ('ammo_confirmed', 'ammo_empty', 'ammo_reload_until_ns'):
            self.assertIsNone(self.get(name), name)
        for _ in range(3):
            self.feed(0, 0, hp=None, hp_read=0)                                     # 죽어 있는 동안(gameplay 믿음이어도) 읽기는 받지 않는다
        self.assertIsNone(self.get('ammo_empty'))
        self.feed(30, 90, hp=150, hp_read=150)                                      # 리스폰: 새로 센다
        self.assertIs(self.get('hp_dead'), False)
        self.assertIsNone(self.get('ammo_confirmed'))
        self.feed(30, 90, hp=150, hp_read=150)
        self.assertEqual(self.get('ammo_confirmed')['mag'], 30)
        self.assertIs(self.get('ammo_empty'), False)

    def test_death_does_not_touch_the_keys_without_a_confirmation(self):
        for _ in range(3):
            self.feed(None, None, belief='dead')
        for name in ('ammo_confirmed', 'ammo_empty', 'ammo_reload_until_ns'):
            self.assertNotIn(name, self.r.bb.snapshot(), name)

    def test_without_ammo_signals_the_keys_are_untouched(self):
        # 카드에 perception.ammo가 없으면 지각이 신호를 내지 않는다
        for _ in range(5):
            self.r.t += 100 * MS
            self.frame += 1
            obs = Observation(self.r.t, self.frame, 's', 1.0, {'combat': True, 'enemy_seen': False})
            self.r.mon.update({'obs': obs, 'belief': Belief('s', 'gameplay', 0, 1, 1.0)}, self.r.t, self.r.bb)
        for name in ('ammo_confirmed', 'ammo_empty', 'ammo_reload_until_ns'):
            self.assertIsNone(self.get(name), name)

    def test_bool_and_non_int_reads_are_not_reads(self):
        for mag, reserve in ((True, 0), (0, False), (1.0, 3), ('0', 0)):
            with self.subTest(mag=mag, reserve=reserve):
                self.setUp()
                for _ in range(3):
                    self.feed(mag, reserve)
                self.assertIsNone(self.get('ammo_confirmed'))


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
                                         'not_gameplay_reads': 0, 'partial_reads': 0,
                                         'garbled_reads': 0})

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


class HitCard(FakeCard):
    """mission.combat.hit_turn 절(clause가 None이면 절 없음)이 있는 카드."""

    def __init__(self, clause=None, **kw):
        super().__init__(combat={'checks': []}, **kw)
        self._clause = clause

    def mission(self):
        combat = {'fire_key': 'mouse_left'}
        if self._clause is not None:
            combat['hit_turn'] = dict(self._clause)
        return {'combat': combat}


class HitDirStreakTest(unittest.TestCase):
    """12-05 Head U4b: 전투 신호가 True인 gameplay에서 |hit_direction_deg| > min_deg가 같은 부호로 이어진 관측 수(bb.hit_dir_streak).
    45차 20261205-201459: 호가 등 뒤(-118도 안팎)에 계속 떴다."""

    NEW = object()

    def setUp(self):
        self.r = Rig(HitCard({'min_deg': 60}))
        self.frame = 0

    def feed(self, deg=-118.0, belief='gameplay', frame=NEW, combat=True, obs_t=None, **sig):
        """관측 하나(100 ms 뒤). deg는 hit_direction_deg(None도 그대로 넣는다), obs_t는 프레임 시각(기본은 지금)."""
        self.r.t += 100 * MS
        if frame is self.NEW:
            self.frame += 1
            frame = self.frame
        signals = {'combat': combat, 'hit_direction_deg': deg, **sig}
        obs = Observation(self.r.t if obs_t is None else obs_t, frame, 's', 1.0, signals)
        snap = {'obs': obs} if belief is None else {'obs': obs, 'belief': Belief('s', belief, 0, 1, 1.0)}
        self.r.mon.update(snap, self.r.t, self.r.bb)

    def streak(self):
        return self.r.bb.get('hit_dir_streak')

    def test_same_sign_observations_count_up_and_keep_the_start_time(self):
        self.feed(-118.0)
        t0 = self.r.t
        self.assertEqual(self.streak(), {'n': 1, 'sign': -1, 'deg': -118.0, 'frame_id': 1, 't0_ns': t0, 't_ns': t0,
                                         'recent_ns': [t0], 'behind_n': 0})
        self.feed(-100.0)
        self.assertEqual(self.streak(), {'n': 2, 'sign': -1, 'deg': -100.0, 'frame_id': 2, 't0_ns': t0, 't_ns': self.r.t,
                                         'recent_ns': [t0, self.r.t], 'behind_n': 0})
        self.feed(-170.0)
        self.assertEqual((self.streak()['n'], self.streak()['deg'], self.streak()['t0_ns']), (3, -170.0, t0))

    def test_a_sign_change_counts_again_from_one_with_a_new_start(self):
        self.feed(-118.0)
        self.feed(-118.0)
        self.feed(100.0)
        t = self.r.t
        self.assertEqual(self.streak(), {'n': 1, 'sign': 1, 'deg': 100.0, 'frame_id': 3, 't0_ns': t, 't_ns': t,
                                         'recent_ns': [t], 'behind_n': 0})
        self.feed(90.0)
        self.assertEqual((self.streak()['n'], self.streak()['t0_ns']), (2, t))

    def test_a_sign_flip_between_two_behind_angles_keeps_counting(self):
        # 12-05 Main(리뷰 P1): 공격자가 바로 뒤면 178.5 -> -179.0처럼 ±180 근처에서 부호가 뒤집힌다. 둘 다 |각| >= 150이면 이어 센다
        self.feed(178.5)
        t0 = self.r.t
        self.feed(-179.0)
        self.assertEqual(self.streak(), {'n': 2, 'sign': -1, 'deg': -179.0, 'frame_id': 2, 't0_ns': t0, 't_ns': self.r.t,
                                         'recent_ns': [t0, self.r.t], 'behind_n': 2})
        self.feed(179.0)
        self.assertEqual((self.streak()['n'], self.streak()['sign'], self.streak()['deg'], self.streak()['t0_ns']), (3, 1, 179.0, t0))
        self.feed(-150.0)                                                   # 150 정각도 등 뒤다
        self.assertEqual(self.streak()['n'], 4)

    def test_a_sign_flip_not_between_two_behind_angles_restarts(self):
        for first, second in ((-149.9, 149.9), (-170.0, 100.0), (100.0, -170.0), (-118.0, 118.0), (170.0, -149.0)):
            with self.subTest(first=first, second=second):
                self.setUp()
                self.feed(first)
                self.feed(second)
                self.assertEqual((self.streak()['n'], self.streak()['deg']), (1, second))

    def test_small_angle_none_or_bad_values_reset_to_zero(self):
        for bad in (60.0, -60.0, 10.0, 0.0, None, float('nan'), float('inf'), True, 'x'):
            with self.subTest(deg=bad):
                self.feed(-118.0)
                self.feed(-118.0)
                self.assertGreaterEqual(self.streak()['n'], 2)
                self.feed(bad)
                self.assertEqual(self.streak()['n'], 0)
                self.assertEqual(self.streak()['sign'], 0)
                self.assertIsNone(self.streak()['t0_ns'])
                self.assertEqual(self.streak()['recent_ns'], [])
                self.assertEqual(self.streak()['frame_id'], self.frame)
                self.feed(-118.0)
                self.assertEqual(self.streak()['n'], 1)
                self.feed(None)

    def test_just_above_min_deg_counts(self):
        self.feed(60.1)
        self.assertEqual(self.streak()['n'], 1)

    def test_min_deg_comes_from_the_card(self):
        r = Rig(HitCard({'min_deg': 90}))
        self.r = r
        self.feed(-80.0)
        self.assertEqual(self.streak()['n'], 0)
        self.feed(-91.0)
        self.assertEqual(self.streak()['n'], 1)
        self.r = Rig(HitCard({}))                                           # 값이 없으면 기본 60
        self.feed(-61.0)
        self.assertEqual(self.streak()['n'], 1)
        self.feed(-59.0)
        self.assertEqual(self.streak()['n'], 0)

    def test_the_same_frame_is_counted_once(self):
        self.feed()
        before = self.streak()
        for _ in range(4):
            self.feed(frame=1)                                              # 틱마다 같은 관측을 다시 먹인다
        self.assertEqual(self.streak(), before)
        self.feed()
        self.assertEqual(self.streak()['n'], 2)

    def test_not_gameplay_or_not_combat_true_resets(self):
        for label, kw in (('menu', {'belief': 'menu'}), ('dead', {'belief': 'dead'}), ('no belief', {'belief': None}),
                          ('combat off', {'combat': False}), ('combat none', {'combat': None}), ('combat 1', {'combat': 1})):
            with self.subTest(label):
                self.feed()
                self.feed()
                self.assertEqual(self.streak()['n'], 2)
                self.feed(**kw)
                self.assertEqual(self.streak()['n'], 0)
                self.feed()
                self.assertEqual(self.streak()['n'], 1)
                self.feed(None)

    def test_a_non_integer_frame_id_resets_and_is_not_counted(self):
        for bad in (None, 'a', 1.5, True):
            with self.subTest(frame=bad):
                self.feed()
                self.feed()
                self.feed(frame=bad)
                self.assertEqual(self.streak()['n'], 0)
                self.feed()

    def test_times_are_the_frame_capture_times(self):
        self.feed(obs_t=1234 * MS)                                          # 프레임을 찍은 시각이 지금 시각보다 앞선다
        self.assertEqual((self.streak()['t0_ns'], self.streak()['t_ns']), (1234 * MS, 1234 * MS))
        self.feed(obs_t=1334 * MS)
        self.assertEqual((self.streak()['t0_ns'], self.streak()['t_ns']), (1234 * MS, 1334 * MS))

    def test_recent_ns_keeps_the_last_eight_valid_observation_times_oldest_first(self):
        times = []
        for _ in range(10):
            self.feed()
            times.append(self.r.t)
        self.assertEqual(self.streak()['n'], 10)
        self.assertEqual(self.streak()['recent_ns'], times[-8:])
        self.feed(100.0)                                                    # 연속이 새로 시작되면 비운다
        self.assertEqual(self.streak()['recent_ns'], [self.r.t])
        self.feed(None)
        self.assertEqual(self.streak()['recent_ns'], [])

    def test_skipped_observations_before_the_turn_are_not_in_recent_ns(self):
        self.feed(obs_t=100 * MS)
        self.feed(obs_t=200 * MS)
        self.turned_at(1000)
        self.feed(obs_t=900 * MS)                                           # 건너뜀
        self.assertEqual(self.streak()['recent_ns'], [100 * MS, 200 * MS])
        self.feed(obs_t=1101 * MS)                                          # 앞 연속은 버리고 새로 시작
        self.assertEqual(self.streak()['recent_ns'], [1101 * MS])
        self.feed(obs_t=1201 * MS)
        self.assertEqual(self.streak()['recent_ns'], [1101 * MS, 1201 * MS])

    def test_settle_constant_matches_look_settle_ms(self):
        from agent.runtime.mission_monitor import HIT_TURN_SETTLE_MS
        from agent.runtime.mission_steer import LOOK_SETTLE_MS
        self.assertEqual(HIT_TURN_SETTLE_MS, LOOK_SETTLE_MS)

    def turned_at(self, ms):
        self.r.bb.set('combat_hit_turn', {'t_ns': ms * MS, 'deg': -118.0, 'frame_id': 1})

    def test_observations_before_the_last_turn_are_skipped_not_counted_or_cut(self):
        # 12-05 Main: 돌기 + 안정 시간 이전에 찍은 관측은 세지도 끊지도 않는다(bb 값은 그대로)
        self.feed(obs_t=100 * MS)
        self.feed(obs_t=200 * MS)
        before = self.streak()
        self.turned_at(1000)
        self.feed(obs_t=900 * MS)                                           # 돌기 전에 찍힌 프레임
        self.feed(obs_t=1100 * MS)                                          # 돌기 + 100 ms 정각: 아직 낡았다
        self.assertEqual(self.streak(), before)
        self.feed(None, obs_t=1050 * MS)                                    # 호가 없는 낡은 관측도 연속을 끊지 않는다
        self.assertEqual(self.streak(), before)

    def test_a_streak_started_before_the_turn_restarts_from_one_after_it(self):
        self.feed(obs_t=100 * MS)
        self.feed(obs_t=200 * MS)
        self.assertEqual(self.streak()['n'], 2)
        self.turned_at(1000)
        self.feed(obs_t=1101 * MS)                                          # 돌기 뒤 첫 유효 관측: 앞 연속을 잇지 않는다
        self.assertEqual((self.streak()['n'], self.streak()['t0_ns'], self.streak()['t_ns']), (1, 1101 * MS, 1101 * MS))
        self.feed(obs_t=1201 * MS)                                          # 같은 부호로 이어지면 돌기 뒤 관측만으로 다시 모인다
        self.assertEqual((self.streak()['n'], self.streak()['t0_ns']), (2, 1101 * MS))
        self.feed(obs_t=1301 * MS)
        self.assertEqual(self.streak()['n'], 3)

    def test_a_streak_started_after_the_turn_is_not_restarted(self):
        self.turned_at(1000)
        self.feed(obs_t=1500 * MS)
        self.feed(obs_t=1600 * MS)
        self.assertEqual((self.streak()['n'], self.streak()['t0_ns']), (2, 1500 * MS))

    def test_a_bad_turn_record_is_ignored(self):
        for bad in ('x', {'t_ns': None}, {'t_ns': float('nan')}, {'t_ns': True}):
            with self.subTest(bad=bad):
                self.r = Rig(HitCard({'min_deg': 60}))
                self.r.bb.set('combat_hit_turn', bad)
                self.feed()
                self.feed()
                self.assertEqual(self.streak()['n'], 2)

    def test_behind_n_counts_consecutive_observations_beyond_behind_deg(self):
        # 12-05 Head U4c: 연속 관측이 모두 |각| > behind_deg(기본 145)여야 바로 뒤 큰 돌기를 한다
        self.feed(-118.0)
        self.assertEqual(self.streak()['behind_n'], 0)
        self.feed(-150.0)                                                   # 연속은 이어지지만 앞 관측이 작아 센 수는 1부터
        self.assertEqual((self.streak()['n'], self.streak()['behind_n']), (2, 1))
        self.feed(-170.0)
        self.assertEqual((self.streak()['n'], self.streak()['behind_n']), (3, 2))
        self.feed(-145.0)                                                   # 정각 145는 넘지 않는다: 0으로 끊기고 연속은 이어진다
        self.assertEqual((self.streak()['n'], self.streak()['behind_n']), (4, 0))
        self.feed(-146.0)
        self.assertEqual(self.streak()['behind_n'], 1)
        self.feed(146.0)                                                    # 앞 -146은 150 미만이라 부호가 뒤집히면 새 연속: 146은 145를 넘으니 1부터
        self.assertEqual((self.streak()['n'], self.streak()['behind_n']), (1, 1))
        self.feed(-179.0)                                                   # 둘 다 |각| >= 150이면 부호가 뒤집혀도 이어 센다
        self.assertEqual((self.streak()['n'], self.streak()['behind_n']), (1, 1))
        self.feed(None)
        self.assertEqual(self.streak()['behind_n'], 0)

    def test_behind_n_follows_a_sign_flip_between_behind_angles(self):
        self.feed(178.5)
        self.feed(-179.0)
        self.assertEqual((self.streak()['n'], self.streak()['behind_n']), (2, 2))
        self.feed(179.0)
        self.assertEqual(self.streak()['behind_n'], 3)

    def test_behind_n_restarts_with_the_streak_after_a_turn(self):
        self.feed(-170.0, obs_t=100 * MS)
        self.feed(-170.0, obs_t=200 * MS)
        self.assertEqual(self.streak()['behind_n'], 2)
        self.turned_at(1000)
        self.feed(-170.0, obs_t=900 * MS)                                   # 건너뛴 낡은 관측은 세지 않는다
        self.assertEqual(self.streak()['behind_n'], 2)
        self.feed(-170.0, obs_t=1101 * MS)                                  # 돌기 뒤 새로 시작
        self.assertEqual(self.streak()['behind_n'], 1)
        self.feed(-120.0, obs_t=1201 * MS)
        self.assertEqual(self.streak()['behind_n'], 0)

    def test_behind_deg_comes_from_the_card(self):
        self.r = Rig(HitCard({'min_deg': 60, 'behind_deg': 100}))
        self.feed(-110.0)
        self.feed(-110.0)
        self.assertEqual(self.streak()['behind_n'], 2)
        self.feed(-100.0)
        self.assertEqual(self.streak()['behind_n'], 0)

    def target(self):
        return self.r.bb.get('combat_target_ns')

    def test_a_target_signal_in_combat_gameplay_stamps_the_observation_time(self):
        # 12-05 Head U4c: 조준선 빨강·갈매기표·enemy_seen 가운데 하나라도 보이면 관측 시각(t_ns)을 쓴다
        for sig in ({'reticle_state': 'red'}, {'enemy_chevron': True}, {'enemy_seen': True}):
            with self.subTest(sig=sig):
                self.setUp()
                self.feed(-118.0)
                self.assertIsNone(self.target())                            # 대상이 없으면 쓰지 않는다
                self.feed(-118.0, obs_t=1234 * MS, **sig)
                self.assertEqual(self.target(), 1234 * MS)                  # 지금 시각이 아니라 프레임을 찍은 시각
                self.feed(-118.0, obs_t=1300 * MS)
                self.assertEqual(self.target(), 1234 * MS)                  # 대상이 사라져도 마지막 시각을 둔다
                self.feed(-118.0, obs_t=1400 * MS, **sig)
                self.assertEqual(self.target(), 1400 * MS)

    def test_no_target_for_cyan_reticle_or_falsy_signals(self):
        for sig in ({'reticle_state': 'cyan'}, {'reticle_state': None}, {'enemy_chevron': False}, {'enemy_seen': False},
                    {'enemy_seen': 1}, {'enemy_chevron': 'yes'}):
            with self.subTest(sig=sig):
                self.setUp()
                self.feed(-118.0, **sig)
                self.assertIsNone(self.target())

    def test_target_is_not_stamped_outside_combat_gameplay_or_with_a_bad_frame_id(self):
        for label, kw in (('menu', {'belief': 'menu'}), ('no belief', {'belief': None}), ('combat off', {'combat': False}),
                          ('combat none', {'combat': None}), ('combat 1', {'combat': 1}), ('frame None', {'frame': None}),
                          ('frame float', {'frame': 1.5})):
            with self.subTest(label):
                self.setUp()
                self.feed(-118.0, enemy_seen=True, reticle_state='red', enemy_chevron=True, **kw)
                self.assertIsNone(self.target())

    def test_the_same_frame_stamps_the_target_once(self):
        self.feed(-118.0, obs_t=500 * MS, enemy_seen=True)
        self.assertEqual(self.target(), 500 * MS)
        self.r.bb.set('combat_target_ns', 7)
        self.feed(-118.0, frame=1, obs_t=900 * MS, enemy_seen=True)         # 같은 frame_id를 다시 먹여도 다시 쓰지 않는다
        self.assertEqual(self.target(), 7)

    def test_death_clears_the_target(self):
        self.feed(-118.0, enemy_seen=True)
        self.assertIsNotNone(self.target())
        self.feed(-118.0, belief='dead', enemy_seen=True)                   # 믿음이 dead: 죽는 화면의 해골·빨강은 세지 않고 지운다
        self.assertIsNone(self.target())
        self.feed(-118.0, enemy_seen=True)                                  # 다시 살아나 보이면 새로 쓴다
        self.assertEqual(self.target(), self.r.t)

    def test_hp_death_clears_the_target(self):
        self.feed(-118.0, enemy_seen=True, hp=200, hp_read=200)
        self.assertIsNotNone(self.target())
        for _ in range(12):                                                 # 체력 0 읽기가 1초 넘게 이어지면 체력으로 죽은 것(bb.hp_dead)
            self.feed(-118.0, hp=0, hp_read=0)
        self.assertTrue(self.r.bb.get('hp_dead'))
        self.assertIsNone(self.target())

    def test_dying_state_clears_the_target(self):
        self.feed(-118.0, enemy_seen=True)
        self.assertIsNotNone(self.target())
        self.r.t += 100 * MS
        obs = Observation(self.r.t, 99, 's', 1.0, {'combat': True, 'enemy_seen': True, 'hit_direction_deg': -118.0})
        self.r.mon.update({'obs': obs, 'belief': Belief('dying', 'dying', 0, 1, 1.0)}, self.r.t, self.r.bb)
        self.assertIsNone(self.target())

    def test_no_clause_writes_no_bb_key(self):
        for card in (HitCard(None), FakeCard(combat={'checks': []})):
            with self.subTest(card=type(card).__name__):
                self.r = Rig(card)
                for _ in range(3):
                    self.feed(enemy_seen=True, reticle_state='red', enemy_chevron=True)
                self.assertIsNone(self.streak())
                self.assertIsNone(self.target())                            # U4c: 절이 없으면 정면 대상 시각도 쓰지 않는다

    def test_without_a_blackboard_does_nothing(self):
        self.r.t += 100 * MS
        obs = Observation(self.r.t, 1, 's', 1.0, {'combat': True, 'hit_direction_deg': -118.0})
        self.r.mon.update({'obs': obs, 'belief': Belief('s', 'gameplay', 0, 1, 1.0)}, self.r.t, None)
        self.assertIsNone(self.streak())


if __name__ == '__main__':
    unittest.main()
