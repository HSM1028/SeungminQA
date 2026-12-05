"""mission_relocate 잎 시험(12-05 Head U5): 전투 유지 중 진척(조준선 빨강·명중, 발사) 없이 stall_ms가 지나면 옆걸음(번갈아)과
전진(마커가 보이면 그쪽으로 돌고)을 번갈아 한다. 발사하지 않고, 전투 꺼짐·체력 0·죽는 화면에서는 하지 않는다.
42차 20261205-184418: 86~266초 같은 승용차 앞에 약 3분 서 있었다.
시험: python -m unittest agent.tests.test_mission_relocate"""
import unittest

from agent.runtime.leaves import look_units
from agent.runtime.mission_relocate import MARKER_ALIGN_DEG, CombatRelocate, relocate_ms, relocate_ready
from agent.tests.test_mission_combat import FIRE, MS, R, S, F
from agent.tests.test_mission_retreat import RCard, RetreatRig

RELOCATE = {'stall_ms': 3000, 'strafe_ms': 800, 'advance_ms': 2000}
NO_MARK = {'enemy_seen': False, 'enemy_count': 0}


class LCard(RCard):
    def __init__(self, relocate=True, **kw) -> None:
        super().__init__(**kw)
        if relocate and self._mission is not None and 'retreat' in self._mission:
            self._mission['retreat']['relocate'] = dict(RELOCATE)
        self._controls.update({'left': {'key': 'a'}, 'right': {'key': 'd'}})


class RelocateRig(RetreatRig):
    def __init__(self, card=None) -> None:
        super().__init__(card or LCard())
        self.leaf = CombatRelocate()

    def ready(self) -> bool:
        return relocate_ready(self.make_ctx())

    def at(self, t_ms, **sig) -> None:
        """t_ms(전투 시작 0)에 관측 하나를 올린다."""
        self.observe(t_ms - self.t_ms, **{**NO_MARK, **sig})

    def run(self, ms, **sig) -> list:
        """잎을 시작해 끝날 때까지(또는 ms 동안) 100 ms마다 돌리고 보낸 의도를 모두 준다."""
        self.begin()
        sent = []
        for _ in range(int(ms / 100) + 5):
            self.observe(100, **{**NO_MARK, **sig})
            status, out = self.tick()
            sent += out
            if status != R:
                return sent
        return sent


def keys(sent, kind='hold') -> list:
    return [i.key for i in sent if i.kind == kind]


class ReadyTest(unittest.TestCase):
    def test_after_stall_ms_without_progress(self):
        rig = RelocateRig()
        rig.at(2900)
        self.assertFalse(rig.ready())
        rig.at(3000)
        self.assertTrue(rig.ready())

    def test_progress_resets_the_clock(self):
        for key in ('aim_good_ns', 'combat_fire_ns'):
            with self.subTest(key):
                rig = RelocateRig()
                rig.bb.set(key, 1000 * MS)                     # 1초에 빨강·명중 또는 발사
                rig.at(3900)
                self.assertFalse(rig.ready())
                rig.at(4000)
                self.assertTrue(rig.ready())
        rig = RelocateRig()
        rig.bb.set('aim_good_ns', -5000 * MS)                  # 앞 전투의 값은 세지 않는다
        rig.at(3000)
        self.assertTrue(rig.ready())

    def test_never_when_combat_is_off_or_dead_or_stale(self):
        cases = {'combat off': ({'combat': False}, None), 'combat not True itself': ({'combat': 1}, None),
                 'dying state': ({'state': 'dying'}, None), 'hp 0': ({'hp': 0}, None),
                 'bb.hp_dead': ({}, lambda r: r.bb.set('hp_dead', True)),
                 'belief menu': ({}, lambda r: r.set_class('menu')), 'forbidden': ({}, lambda r: r.bb.set('forbidden', True)),
                 'stale frame': ({}, lambda r: r.bb.set('frame_age_ms', 500)),
                 'no episode': ({}, lambda r: r.bb.set('combat_since_ns', None)),
                 'hold cap passed': ({}, lambda r: r.bb.set('combat_seen_ns', -45_000 * MS))}
        for name, (sig, setup) in cases.items():
            with self.subTest(name):
                rig = RelocateRig()
                rig.at(5000, **sig)
                if setup:
                    setup(rig)
                self.assertFalse(rig.ready())

    def test_needs_the_relocate_section(self):
        rig = RelocateRig(LCard(relocate=False))
        rig.at(10_000)
        self.assertFalse(rig.ready())
        rig = RelocateRig(LCard(retreat=False))
        rig.at(10_000)
        self.assertFalse(rig.ready())

    def test_timeout_covers_the_longer_move(self):
        self.assertEqual(relocate_ms(RELOCATE), 3000)
        self.assertEqual(relocate_ms({**RELOCATE, 'strafe_ms': 1500}), 4000)   # 막혀 바꾼 옆걸음은 두 번 누른다


class RelocateTest(unittest.TestCase):
    def test_strafe_then_advance_alternating_sides_and_never_fires(self):
        rig = RelocateRig()
        rig.at(3000)
        moves = []
        for n in range(4):
            sent = rig.run(3000)
            moves.append(sorted(set(keys(sent))))
            self.assertEqual([i for i in sent if i.key == FIRE or i.kind == 'tap'], [])
            self.assertEqual(set(keys(sent, 'release')), set(keys(sent)))      # 누른 키를 뗀다
        self.assertEqual(moves, [['a'], ['w'], ['d'], ['w']])
        starts = rig.kinds('relocate_start')
        self.assertEqual([(d['n'], d['kind'], d['key']) for d in starts],
                         [(1, 'strafe', 'a'), (2, 'advance', 'w'), (3, 'strafe', 'd'), (4, 'advance', 'w')])
        self.assertEqual([d['reason'] for d in rig.kinds('relocate_end')], ['done'] * 4)

    def test_durations_and_last_end_restarts_the_stall(self):
        rig = RelocateRig()
        rig.at(3000)
        sent = rig.run(3000)
        end = rig.kinds('relocate_end')[0]
        self.assertGreaterEqual(end['ms'], 800)
        self.assertLess(end['ms'], 1000)
        self.assertTrue(all(0 < i.ms <= 300 for i in sent if i.kind == 'hold'))
        state = rig.bb.get('combat_relocate')
        self.assertFalse(state['running'])
        t_end = state['last_end_ns'] / MS
        rig.at(t_end + 2900)
        self.assertFalse(rig.ready())                          # 옆걸음 뒤 stall_ms가 다시 지나야 전진
        rig.at(t_end + 3000)
        self.assertTrue(rig.ready())

    def test_advance_turns_toward_a_visible_marker_first(self):
        rig = RelocateRig()
        rig.bb.set('combat_relocate', {'episode': 0, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': None})
        rig.at(3000, marker_seen=True, marker_bearing=40.0)
        sent = rig.run(3000, marker_seen=True, marker_bearing=40.0)
        looks = [i for i in sent if i.kind == 'move']
        self.assertEqual([i.dx for i in looks], [look_units(rig.card, 40.0 * 0.7)])
        self.assertEqual(sent.index(looks[0]), 0)              # 돌고 나서 걷는다
        self.assertEqual(set(keys(sent)), {'w'})
        self.assertEqual(rig.kinds('relocate_start')[0]['bearing'], 40.0)
        for bearing, seen in ((MARKER_ALIGN_DEG, True), (40.0, False), (float('nan'), True)):
            with self.subTest(bearing=bearing, seen=seen):
                rig = RelocateRig()
                rig.bb.set('combat_relocate', {'episode': 0, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': None})
                rig.at(3000, marker_seen=seen, marker_bearing=bearing)
                sent = rig.run(3000, marker_seen=seen, marker_bearing=bearing)
                self.assertEqual([i for i in sent if i.kind == 'move'], [])       # 지금 보는 쪽으로 걷는다
                self.assertEqual(set(keys(sent)), {'w'})

    def test_blocked_strafe_flips_once(self):
        rig = RelocateRig()
        rig.at(3000)
        rig.begin()
        sent = []
        for k in range(12):
            rig.bb.set('blocked', k >= 2)
            rig.observe(100, **NO_MARK)
            status, out = rig.tick()
            sent += out
            if status != R:
                break
        held = keys(sent)
        self.assertEqual(held[:2], ['a', 'a'])                  # 0.1·0.2초: BLOCKED_FLIP_MS 전에는 막혀도 그대로
        self.assertEqual(set(held[2:]), {'d'})                  # 0.3초부터 반대쪽, 한 번만 바꾼다(다시 a로 돌아가지 않는다)
        self.assertIn('a', keys(sent, 'release'))
        self.assertTrue(rig.kinds('relocate_end')[0]['flipped'])
        self.assertGreaterEqual(rig.kinds('relocate_end')[0]['ms'], 300 + 800)   # 반대쪽도 strafe_ms 누른다
        self.assertEqual(rig.kinds('relocate_end')[0]['reason'], 'done')

    def test_flip_at_the_bump_monitor_delay_still_gets_a_full_strafe(self):
        # 리뷰 P2: BumpMonitor는 이동 키를 약 0.7초 누른 뒤에야 bb.blocked를 낸다
        rig = RelocateRig()
        rig.at(3000)
        rig.begin()
        sent = []
        for k in range(30):
            rig.bb.set('blocked', k >= 6)                       # 0.7초
            rig.observe(100, **NO_MARK)
            status, out = rig.tick()
            sent += out
            if status != R:
                break
        self.assertEqual(status, S)
        self.assertGreaterEqual(keys(sent).count('d'), 8)
        self.assertLessEqual(rig.kinds('relocate_end')[0]['ms'], relocate_ms(RELOCATE))

    def test_stops_and_releases_when_combat_ends_or_dying(self):
        for name, sig, setup in (('combat off', {'combat': False}, None), ('dying', {'state': 'dying'}, None),
                                 ('hp 0', {'hp': 0}, None), ('bb.hp_dead', {}, lambda r: r.bb.set('hp_dead', True))):
            with self.subTest(name):
                rig = RelocateRig()
                rig.at(3000)
                rig.begin()
                rig.observe(100, **NO_MARK)
                status, sent = rig.tick()
                self.assertEqual(keys(sent), ['a'])
                rig.observe(100, **{**NO_MARK, **sig})
                if setup:
                    setup(rig)
                status, sent = rig.tick()
                self.assertIs(status, F)
                self.assertEqual(keys(sent), [])
                self.assertEqual(keys(sent, 'release'), ['a'])
                self.assertEqual(rig.kinds('relocate_end')[0]['reason'], 'combat_off')
                self.assertFalse(rig.bb.get('combat_relocate')['running'])

    def test_halt_releases_and_refused_hold_ends(self):
        rig = RelocateRig()
        rig.at(3000)
        rig.begin()
        rig.observe(100, **NO_MARK)
        rig.tick()
        self.assertEqual(keys(rig.halt(), 'release'), ['a'])
        self.assertEqual(rig.kinds('relocate_end')[0]['reason'], 'halted')
        self.assertIsNone(rig.bb.get('combat_relocate')['last_end_ns'])   # 끊긴 옮기기는 진척이 아니다: 바로 다시 온다
        self.assertTrue(rig.ready())
        rig = RelocateRig()
        rig.refuse.add('hold')
        rig.at(3000)
        rig.begin()
        rig.observe(100, **NO_MARK)
        status, sent = rig.tick()
        self.assertIs(status, F)
        self.assertEqual(rig.kinds('relocate_end')[0]['reason'], 'refused')

    def test_running_keeps_the_guard_true_and_a_new_combat_counts_from_zero(self):
        rig = RelocateRig()
        rig.at(3000)
        rig.begin()
        rig.observe(100, **NO_MARK)
        rig.tick()
        rig.bb.set('aim_good_ns', int(rig.t_ms * MS))           # 진척이 생겨도 도는 중이면 가드는 참(교전 가지가 끊는다)
        self.assertTrue(rig.ready())
        rig.halt()
        self.assertFalse(rig.ready())
        rig.bb.set('combat_since_ns', int(rig.t_ms * MS))        # 다음 전투
        rig.at(rig.t_ms + 3000)
        rig.run(3000)
        self.assertEqual(rig.kinds('relocate_start')[-1]['n'], 1)
        self.assertEqual(rig.kinds('relocate_start')[-1]['key'], 'a')


if __name__ == '__main__':
    unittest.main()
