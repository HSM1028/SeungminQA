"""은신이 꺼진 채 웅크린 자세로 시작한 목숨에서 서기 탭 한 번(mission_stealth, reason stand) 시험.
앞 실행이 웅크린 채 끝나면 다음 실행은 웅크림으로 시작하고(C는 토글) 은신을 꺼도 서지 않는다. 그래서 은신이 꺼져 있고 전투가 아닌
gameplay에서 확정 자세(신호 stance)가 crouch이면 gameplay가 settle_ms 이어진 뒤 C를 한 번 누른다. 자세를 못 읽으면(None) 누르지 않는다.
시험: python -m unittest agent.tests.test_stealth_standup"""
import unittest

from agent.tests.test_mission_stealth import MS, StealthRig


def taps(rig):
    return [i for i in rig.sent if i.kind == 'tap']


class StandUpTest(unittest.TestCase):
    def test_crouched_start_with_stealth_off_taps_once_after_settle(self):
        rig = StealthRig()
        rig.stance = 'crouch'
        rig.run(800)
        self.assertEqual(taps(rig), [])                              # settle_ms(1000) 전
        rig.run(400)
        self.assertEqual([(i.key, i.ms) for i in taps(rig)], [('c', 150)])
        self.assertEqual([i.kind for i in rig.sent if i.key == 'shift'], [])   # 달리기 키 release는 필요 없다
        self.assertEqual(rig.kinds('crouch_tap'), [{'life': 0, 'ms': None, 'objective': 'Enter the mall.',
                                                    'reason': 'stand', 'stance': 'crouch'}])
        self.assertFalse(rig.flag()['active'])

    def test_only_once_per_gameplay_stretch_even_if_the_stance_stays_crouch(self):
        rig = StealthRig()
        rig.stance = 'crouch'
        rig.run(40_000)
        self.assertEqual(len(taps(rig)), 1)

    def test_unread_or_standing_stance_never_taps(self):
        for stance in (None, 'stand'):
            rig = StealthRig()
            rig.stance = stance
            rig.run(10_000)
            self.assertEqual(taps(rig), [], stance)

    def test_no_tap_in_combat(self):
        rig = StealthRig()
        rig.stance = 'crouch'
        rig.combat_sig = True
        rig.run(10_000)
        self.assertEqual(taps(rig), [])
        rig.since = (rig.t + 100) * MS
        rig.combat_sig = False
        rig.run(5000)
        self.assertEqual(taps(rig), [])                              # bb.combat_since_ns가 남아 있으면 전투다

    def test_a_new_gameplay_stretch_after_death_taps_once_more(self):
        rig = StealthRig()
        rig.stance = 'crouch'
        rig.run(5000)
        rig.run(2000, cls='dead')
        rig.run(5000)
        self.assertEqual(len(taps(rig)), 2)

    def test_stealth_on_uses_the_existing_first_tap_rule_not_stand(self):
        rig = StealthRig()
        rig.stance = 'crouch'
        rig.lose()
        rig.lose()
        rig.run(5000)
        self.assertTrue(rig.flag()['active'])
        self.assertEqual([d['reason'] for d in rig.kinds('crouch_tap')], [])
        self.assertEqual(len(rig.kinds('crouch_skip')), 1)           # 이미 웅크림: 누르지 않는다


if __name__ == '__main__':
    unittest.main()
