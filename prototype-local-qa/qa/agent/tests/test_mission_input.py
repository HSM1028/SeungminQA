"""mission_input 시험(12-06 U8c): 입력 프로세스의 거절을 보낸 의도와 짝지어 전투 세로 회전 셈·웅크리기 믿음을 고치고, 거절이 이어지면 쉰다.
63차 20261206-003127: 전투 세로 조준이 not_foreground로 거절됐는데 되돌리기는 받아들여져 시점이 약 48도 위에 남았고, c를 30번 눌렀다.
시험: python -m unittest agent.tests.test_mission_input"""
import unittest

from agent.contracts import Blackboard, Status
from agent.runtime.mission_combat import pitch_restore_pending, restore_pitch
from agent.runtime.mission_crouch import combat_posture, stand_before_move
from agent.runtime.mission_input import InputLedger, input_feed
from agent.runtime.mission_relocate import relocate_ready
from agent.tests.test_mission_combat import MS, FakeCard, R, Rig, moves
from agent.tests.test_mission_crouch import C_TAP, HIT, CCard, CrouchRig, DogRig
from agent.timeline.bus import TimelineBus


def move(dx, dy, tag='look') -> dict:
    return {'kind': 'intent', 'data': {'kind': 'move', 'key': None, 'ms': None, 'dx': dx, 'dy': dy, 'tag': tag}}


def c_tap(tag='combat_crouch') -> dict:
    return {'kind': 'intent', 'data': {'kind': 'tap', 'key': 'c', 'ms': 120, 'dx': None, 'dy': None, 'tag': tag}}


def sent_move(dx, dy, tag='look') -> dict:
    return {'kind': 'input_sent', 'data': {'key': None, 'down': None, 'dx': dx, 'dy': dy, 'tag': tag, 'proc_ns': 1}}


def sent_c(tag='combat_crouch') -> dict:
    return {'kind': 'input_sent', 'data': {'key': 'c', 'down': True, 'dx': None, 'dy': None, 'tag': tag, 'proc_ns': 1}}


def rejected(kind='move', key=None, reason='not_foreground') -> dict:
    return {'kind': 'input_rejected', 'data': {'reason': reason, 'kind': kind, 'key': key}}


C_REJECTED = rejected('tap', 'c')


def feed(ledger, bb, now_ms, *events) -> None:
    bb.set('input_events', list(events))
    ledger.update(bb, int(now_ms * MS))


def pending(bb):
    state = bb.get('combat_engage')
    return None if state is None else state['pitch_pending_units']


class LedgerTest(unittest.TestCase):
    def setUp(self):
        self.ledger, self.bb = InputLedger(), Blackboard()

    def test_a_rejected_vertical_combat_move_is_refunded_in_either_order(self):
        for events in ((move(0, 30), rejected()), (rejected(), move(0, 30))):  # 빠른 거절이 intent보다 먼저 올 수 있다
            with self.subTest(first=events[0]['kind']):
                self.setUp()
                self.bb.set('combat_pitch_sent', [30])
                feed(self.ledger, self.bb, 0, *events)
                self.assertEqual(pending(self.bb), -30)
                self.assertEqual(self.bb.get('combat_pitch_sent'), [])
                self.assertEqual(self.bb.get('input_events'), [])

    def test_rejections_match_the_oldest_unanswered_move(self):
        self.bb.set('combat_pitch_sent', [30, 20])
        feed(self.ledger, self.bb, 0, move(0, 30), move(0, 20), sent_move(0, 30), rejected())
        self.assertEqual(pending(self.bb), -20)

    def test_an_accepted_move_is_not_refunded_by_a_later_rejection(self):
        self.bb.set('combat_pitch_sent', [30])
        feed(self.ledger, self.bb, 0, move(0, 30), sent_move(0, 30))
        feed(self.ledger, self.bb, 100, rejected())
        self.assertIsNone(pending(self.bb))

    def test_horizontal_and_non_combat_moves_are_not_refunded(self):
        feed(self.ledger, self.bb, 0, move(50, 0), rejected())
        feed(self.ledger, self.bb, 100, move(0, 40), rejected())       # 전투가 보낸 목록에 없는 세로 이동
        self.assertIsNone(pending(self.bb))

    def test_a_move_with_no_answer_is_forgotten(self):
        self.bb.set('combat_pitch_sent', [30])
        feed(self.ledger, self.bb, 0, move(0, 30))
        feed(self.ledger, self.bb, 2100)
        feed(self.ledger, self.bb, 2200, rejected())
        self.assertIsNone(pending(self.bb))

    def test_c_taps(self):
        feed(self.ledger, self.bb, 0, c_tap(), C_REJECTED)
        self.assertEqual(self.bb.get('input_rejected_c'), ['combat_crouch'])
        self.bb.set('input_rejected_c', [])
        feed(self.ledger, self.bb, 100, c_tap(), sent_c())
        feed(self.ledger, self.bb, 200, C_REJECTED)
        self.assertEqual(self.bb.get('input_rejected_c'), [])

    def test_rest_needs_more_than_three_rejections_within_a_second(self):
        feed(self.ledger, self.bb, 0, rejected(), rejected(), rejected())
        self.assertIs(self.bb.get('input_rest'), False)
        feed(self.ledger, self.bb, 500, rejected())
        self.assertIs(self.bb.get('input_rest'), True)
        feed(self.ledger, self.bb, 1100)                      # 0 ms의 셋이 창 밖
        self.assertIs(self.bb.get('input_rest'), False)

    def test_send_failures_and_rejections_without_an_intent_are_not_counted(self):
        events = [rejected(kind=None), rejected(reason='queue_full'), rejected(reason='bad_intent: x')] * 3
        feed(self.ledger, self.bb, 0, *events)
        self.assertIs(self.bb.get('input_rest'), False)

    def test_without_a_feed_nothing_is_written(self):
        self.ledger.update(self.bb, 0)
        self.assertIsNone(self.bb.get('input_rest'))


class FeedTest(unittest.TestCase):
    def test_the_bus_feed_gives_only_input_events_and_the_ledger_reads_them(self):
        bus = TimelineBus('s')
        drain = input_feed(bus.emit)
        bus.emit('bt', 'intent', move(0, 30)['data'])
        bus.emit('bt', 'crouch_off', {'reason': 'move'})
        bus.emit('input', 'input_rejected', rejected()['data'])
        events = drain()
        self.assertEqual([e['kind'] for e in events], ['intent', 'input_rejected'])
        bb = Blackboard()
        bb.set('combat_pitch_sent', [30])
        feed(InputLedger(), bb, 0, *events)
        self.assertEqual(pending(bb), -30)
        self.assertEqual(drain(), [])

    def test_no_feed_without_a_bus(self):
        self.assertIsNone(input_feed(lambda src, kind, data: None))


def intents(sent) -> list:
    """잎이 보낸 이동을 버스의 intent 사건 꼴로 바꾼다."""
    return [move(i.dx, i.dy, i.tag) for i in moves(sent)]


class PitchRejectTest(unittest.TestCase):
    """시점 단위: 1도 = 10, turn_gain 0.7. 세로 10도 표적이면 dy 70."""

    def up(self):
        rig = Rig(FakeCard())
        rig.ready(enemy_pitch=10.0)
        _, sent = rig.step(enemy_pitch=10.0)
        self.assertEqual([m.dy for m in moves(sent)], [70])
        return rig, sent

    def apply(self, rig, *events) -> None:
        feed(InputLedger(), rig.bb, rig.t_ms, *events)

    def test_a_move_rejected_during_the_engagement_is_not_undone(self):
        rig, sent = self.up()
        self.apply(rig, *intents(sent), rejected())
        self.assertFalse(pitch_restore_pending(rig.make_ctx()))   # 도는 중에 pending에 넣으면 restore_pitch 가지가 교전을 끊는다
        self.assertEqual(moves(rig.halt()), [])
        self.assertEqual(pending(rig.bb), 0)

    def test_the_running_leaf_absorbs_the_refund_on_its_next_tick(self):
        rig, sent = self.up()
        self.apply(rig, *intents(sent), rejected())
        status, _ = rig.step()                                # 조준선 안: 돌지 않는다
        self.assertIs(status, R)
        self.assertEqual(rig.bb.get('combat_pitch_refund'), 0)
        self.assertEqual(moves(rig.halt()), [])

    def test_a_move_rejected_after_the_undo_is_corrected_by_restore(self):
        rig, up = self.up()
        down = rig.halt()
        self.assertEqual([m.dy for m in moves(down)], [-70])
        self.apply(rig, *intents(up), *intents(down), rejected(), sent_move(0, -70))
        self.assertEqual(pending(rig.bb), -70)
        rig.sent.clear()
        self.assertIs(restore_pitch(rig.make_ctx()), Status.SUCCESS)
        self.assertEqual([m.dy for m in moves(rig.sent)], [70])
        self.assertEqual(pending(rig.bb), 0)

    def test_a_rejected_undo_is_queued_again(self):
        rig, up = self.up()
        down = rig.halt()
        self.apply(rig, *intents(up), *intents(down), sent_move(0, 70), rejected())
        self.assertEqual(pending(rig.bb), 70)
        rig.sent.clear()
        restore_pitch(rig.make_ctx())
        self.assertEqual([m.dy for m in moves(rig.sent)], [-70])

    def test_rest_stops_vertical_aim_and_restore_but_not_horizontal(self):
        rig = Rig(FakeCard())
        rig.bb.set('input_rest', True)
        rig.ready(enemy_yaw=10.0, enemy_pitch=10.0)
        _, sent = rig.step(enemy_yaw=10.0, enemy_pitch=10.0)
        self.assertEqual([(m.dx, m.dy) for m in moves(sent)], [(70, 0)])
        self.assertEqual(moves(rig.halt()), [])
        rig.bb.set('combat_engage', {'pitch_pending_units': 35})
        rig.observe()
        rig.sent.clear()
        self.assertFalse(pitch_restore_pending(rig.make_ctx()))
        self.assertIs(restore_pitch(rig.make_ctx()), Status.FAILURE)
        self.assertEqual(rig.sent, [])
        rig.bb.set('input_rest', False)
        self.assertTrue(pitch_restore_pending(rig.make_ctx()))


class CrouchRejectTest(unittest.TestCase):
    def test_a_rejected_c_does_not_change_the_stance_belief(self):
        rig = CrouchRig()
        rig.watch(**HIT)
        self.assertEqual(rig.posture(), [C_TAP])
        rig.bb.set('input_events', [c_tap(), C_REJECTED])
        rig.watch()
        self.assertIs(rig.crouched(), False)
        record = rig.record()
        self.assertEqual((record['parity'], record['by_us'], record['refused'], record['on_ns']), (False, False, True, None))
        self.assertIs(record['rejected_odd'], True)

    def test_an_accepted_c_keeps_the_stance_belief(self):
        rig = CrouchRig()
        rig.watch(**HIT)
        rig.posture()
        rig.bb.set('input_events', [c_tap(), sent_c()])
        rig.watch()
        self.assertIs(rig.crouched(), True)
        self.assertIs(rig.record()['parity'], True)

    def test_after_a_rejected_stand_no_c_is_sent_outside_combat(self):
        # 감시기는 거절된 탭도 센다: 우리는 웅크린 채지만 감시기는 서 있다고 보므로 전투 밖 c는 위반이 된다
        rig = DogRig()
        rig.watch(**HIT)
        self.assertEqual(rig.posture(), [C_TAP])
        rig.sent.clear()
        stand_before_move(rig.make_ctx())
        self.assertEqual([(i.kind, i.key, i.tag) for i in rig.sent], [C_TAP])
        rig.bb.set('input_events', [c_tap(), sent_c(), c_tap(), C_REJECTED])
        rig.watch()
        self.assertIs(rig.crouched(), True)
        self.assertIs(rig.record()['by_us'], True)
        rig.watch(600, combat=False)
        self.assertEqual(rig.posture(), [])
        self.assertEqual(rig.violations, [])

    def test_rest_sends_no_c(self):
        rig = CrouchRig()
        rig.look(**HIT)
        rig.bb.set('input_rest', True)
        self.assertEqual(rig.posture(), [])
        rig.crouch()
        rig.sent.clear()
        stand_before_move(rig.make_ctx())
        self.assertEqual(rig.sent, [])
        self.assertIs(rig.crouched(), True)

    def test_repeated_rejections_through_the_monitor_start_the_rest(self):
        rig = CrouchRig()
        rig.bb.set('input_events', [rejected()] * 4)
        rig.watch(**HIT)
        self.assertIs(rig.bb.get('input_rest'), True)
        self.assertEqual(rig.posture(), [])


class CrouchLoopTest(unittest.TestCase):
    """63차 122.8~189.2초: 웅크리고 2초 뒤 자리 옮기기가 일으켜 세우기를 되풀이했다."""

    def test_no_crouch_within_5_s_after_a_move_stood_us_up(self):
        rig = CrouchRig()
        rig.look(**HIT)
        rig.crouch()
        stand_before_move(rig.make_ctx())
        self.assertIs(rig.crouched(), False)
        rig.look(4900, **HIT)
        self.assertEqual(rig.posture(), [])
        rig.look(100, **HIT)
        self.assertEqual(rig.posture(), [C_TAP])

    def test_relocation_waits_while_we_just_crouched_and_only_that_long(self):
        rig = CrouchRig(CCard(relocate=True))
        rig.look(3000)
        self.assertTrue(relocate_ready(rig.make_ctx()))
        rig.crouch(on_ns=rig.now())
        self.assertFalse(relocate_ready(rig.make_ctx()))
        rig.look(4900)
        self.assertFalse(relocate_ready(rig.make_ctx()))
        rig.look(100)
        self.assertTrue(relocate_ready(rig.make_ctx()))

    def test_a_crouch_we_did_not_make_does_not_hold_relocation(self):
        rig = CrouchRig(CCard(relocate=True))
        rig.look(3000)
        rig.crouch(by_us=False, on_ns=rig.now())
        self.assertTrue(relocate_ready(rig.make_ctx()))

    def test_the_crouch_leaf_records_when_we_crouched(self):
        rig = CrouchRig()
        rig.look(**HIT)
        combat_posture(rig.make_ctx())
        self.assertEqual(rig.record()['on_ns'], rig.now())

    def test_low_hp_needs_two_new_observations(self):
        rig = CrouchRig()
        rig.watch(hp=100)
        rig.mon.update(rig.bb.snapshot(), rig.now(), rig.bb)      # 같은 관측은 다시 세지 않는다
        self.assertEqual(rig.posture(), [])
        rig.watch(hp=160)                                         # 튄 읽기는 연속을 끊는다
        rig.watch(hp=100)
        self.assertEqual(rig.posture(), [])
        rig.watch(hp=None)                                        # 못 읽으면 그대로
        self.assertEqual(rig.posture(), [])
        rig.watch(hp=90)
        self.assertEqual(rig.posture(), [C_TAP])
        self.assertEqual(rig.kinds('crouch_on'), [{'reason': 'low_hp', 'hp': 90}])


if __name__ == '__main__':
    unittest.main()
