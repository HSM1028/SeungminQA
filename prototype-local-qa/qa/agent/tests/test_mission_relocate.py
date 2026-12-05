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

    def test_empty_ammo_makes_red_and_shots_no_progress(self):
        # U5 탄약: 탄약이 없으면 맞힐 수도 쏠 수도 없으니 빨강·발사 시각으로 진척을 치지 않는다
        for key in ('aim_good_ns', 'combat_fire_ns'):
            for empty, want in ((True, True), (False, False), (None, False), (1, False)):
                with self.subTest(key=key, empty=empty):
                    rig = RelocateRig()
                    rig.bb.set(key, 1000 * MS)
                    rig.bb.set('ammo_empty', empty)
                    rig.at(3000)
                    self.assertEqual(rig.ready(), want)
        rig = RelocateRig()                                       # 앞 자리 옮기기가 끝난 시각은 탄약과 상관없이 진척이다
        rig.bb.set('ammo_empty', True)
        rig.bb.set('combat_relocate', {'episode': 0, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': 2000 * MS})
        rig.at(4900)
        self.assertFalse(rig.ready())
        rig.at(5000)
        self.assertTrue(rig.ready())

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

    def test_advance_without_a_marker_turns_toward_the_route(self):
        # 리뷰 P2: 마커가 없으면 지금 보는 쪽(엄폐물 쪽)이 아니라 minimap_route의 경로 방향으로 먼저 돈다
        def advance(**sig):
            rig = RelocateRig()
            rig.bb.set('combat_relocate', {'episode': 0, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': None})
            rig.at(3000, **sig)
            sent = rig.run(3000, **sig)
            self.assertEqual(set(keys(sent)), {'w'})
            return rig, [i for i in sent if i.kind == 'move']

        rig, looks = advance(route_visible=True, route_bearing=-30.0)
        self.assertEqual([i.dx for i in looks], [look_units(rig.card, -30.0 * 0.7)])
        self.assertEqual(rig.kinds('relocate_start')[0]['bearing'], -30.0)
        for name, sig in (('route within the align band', {'route_visible': True, 'route_bearing': MARKER_ALIGN_DEG}),
                          ('route not visible', {'route_visible': False, 'route_bearing': 40.0}),
                          ('route_visible not True itself', {'route_visible': 1, 'route_bearing': 40.0}),
                          ('route bearing nan', {'route_visible': True, 'route_bearing': float('nan')}),
                          ('route bearing bool', {'route_visible': True, 'route_bearing': True}),
                          ('marker seen and aligned wins', {'marker_seen': True, 'marker_bearing': 0.0,
                                                           'route_visible': True, 'route_bearing': 40.0})):
            with self.subTest(name):
                rig, looks = advance(**sig)
                self.assertEqual(looks, [])
                self.assertEqual(rig.kinds('relocate_start')[0]['bearing'], 0.0)
        rig, looks = advance(marker_seen=True, marker_bearing=40.0, route_visible=True, route_bearing=-50.0)
        self.assertEqual(rig.kinds('relocate_start')[0]['bearing'], 40.0)      # 마커가 보이면 마커가 먼저
        rig, looks = advance(marker_seen=True, marker_bearing=float('nan'), route_visible=True, route_bearing=-50.0)
        self.assertEqual(rig.kinds('relocate_start')[0]['bearing'], -50.0)     # 못 쓰는 마커는 없는 것이다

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

    def test_halted_relocation_restarts_the_same_kind_and_side(self):
        # 독립 리뷰 P2: 다른 가지가 끊은 옮기기가 수·옆걸음 수를 올리면 끊을 때마다 종류·방향이 바뀌었다
        rig = RelocateRig()
        rig.at(3000)
        rig.begin()
        rig.observe(100, **NO_MARK)
        rig.tick()
        rig.halt()
        self.assertEqual(rig.bb.get('combat_relocate')['n'], 0)
        rig.begin()
        rig.observe(100, **NO_MARK)
        rig.tick()
        rig.halt()
        starts = rig.kinds('relocate_start')
        self.assertEqual([(d['n'], d['kind'], d['key']) for d in starts], [(1, 'strafe', 'a')] * 2)   # 같은 종류·같은 방향·같은 몇 번째
        rig.run(3000)                                                       # 이번에는 끝까지(done)
        self.assertEqual(rig.kinds('relocate_end')[-1]['reason'], 'done')
        self.assertEqual((rig.bb.get('combat_relocate')['n'], rig.bb.get('combat_relocate')['strafes']), (1, 1))
        rig.begin()                                                         # 끝난 뒤에는 바뀐다: 전진
        rig.halt()
        rig.begin()
        rig.halt()
        starts = rig.kinds('relocate_start')[-2:]
        self.assertEqual([(d['n'], d['kind'], d['key']) for d in starts], [(2, 'advance', 'w')] * 2)
        rig.run(3000)
        rig.run(3000)
        self.assertEqual([(d['n'], d['kind'], d['key']) for d in rig.kinds('relocate_start')[-2:]],
                         [(2, 'advance', 'w'), (3, 'strafe', 'd')])        # done 뒤에는 다음 방향(d)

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


class ScanHoldTest(unittest.TestCase):
    """12-05 Head R9(54차): route 벽 훑기 중(bb.route_scan_active True)이고 마지막 hit_turn 돌기 뒤 hold_ms 안이면 relocate는 시작하지 않는다."""

    @staticmethod
    def rig(hit=True, **bb) -> RelocateRig:
        rig = RelocateRig(LCard(hit_turn={'hold_ms': 1500}, reticle_red={}) if hit else LCard())
        rig.bb.set('combat_hit_turn', {'t_ns': 2000 * MS, 'deg': -118.0, 'frame_id': 1})
        for k, v in bb.items():
            rig.bb.set(k, v)
        return rig

    def test_scanning_inside_hold_ms_is_not_ready_and_outside_is(self):
        rig = self.rig(route_scan_active=True)
        rig.at(3000)                                           # 진척 없이 3000 ms, 돌기 뒤 1000 ms
        self.assertFalse(rig.ready())
        rig.at(3499)
        self.assertFalse(rig.ready())
        rig.at(3500)                                           # 돌기 뒤 1500 ms 정각: 원래대로
        self.assertTrue(rig.ready())

    def test_not_scanning_is_the_old_behaviour(self):
        for bb in ({}, {'route_scan_active': False}, {'route_scan_active': 1}):
            with self.subTest(bb=bb):
                rig = self.rig(**bb)
                rig.at(3000)
                self.assertTrue(rig.ready())

    def test_scan_until_in_the_past_is_not_scanning(self):
        rig = self.rig(route_scan_active=True, route_scan_until_ns=3000 * MS - 1)
        rig.at(3000)
        self.assertTrue(rig.ready())
        rig = self.rig(route_scan_active=True, route_scan_until_ns=3000 * MS)
        rig.at(3000)
        self.assertFalse(rig.ready())

    def test_without_the_hit_turn_clause_there_is_no_gate(self):
        rig = self.rig(hit=False, route_scan_active=True)
        rig.at(3000)
        self.assertTrue(rig.ready())

    def test_a_running_relocation_is_not_stopped_by_the_gate(self):
        rig = self.rig()
        rig.at(3000)
        rig.begin()
        rig.observe(100, **NO_MARK)
        rig.tick()
        rig.bb.set('route_scan_active', True)
        self.assertTrue(rig.ready())


class TargetAheadTest(unittest.TestCase):
    """12-05 Head U7 (3): 정면에 쏠 대상(bb.combat_target_ns)이 hit_turn.target_ms 안이고 조준선이 청록이 아니면 relocate를 시작하지 않는다."""

    @staticmethod
    def rig(hit=True) -> RelocateRig:
        rig = RelocateRig(LCard(hit_turn={'target_ms': 1000}, reticle_red={}) if hit else LCard())
        rig.bb.set('combat_target_ns', 2500 * MS)
        return rig

    def test_a_recent_target_defers_until_target_ms_has_passed(self):
        rig = self.rig()
        rig.at(3000, reticle_state='unknown')                 # 진척 없이 3000 ms, 대상 뒤 500 ms
        self.assertFalse(rig.ready())
        rig.at(3499, reticle_state='red')
        self.assertFalse(rig.ready())
        rig.at(3500, reticle_state='unknown')                 # 대상 뒤 1000 ms 정각: 원래대로
        self.assertTrue(rig.ready())

    def test_a_cyan_crosshair_does_not_defer(self):
        # 청록이면 대상이 엄폐물 뒤라 쏠 수 없다: U5대로 옮긴다(42차, 갈매기표가 계속 보이면 대상 시각이 늘 새롭다)
        rig = self.rig()
        rig.at(3000, reticle_state='cyan')
        self.assertTrue(rig.ready())

    def test_empty_ammo_does_not_defer(self):
        # 리뷰 P1-2: 탄약이 없으면 쏠 수 없다(진척에서도 빨강·발사를 뺀다): U5대로 옮긴다(43차)
        rig = self.rig()
        rig.bb.set('ammo_empty', True)
        rig.at(3000, reticle_state='unknown')
        self.assertTrue(rig.ready())

    def test_a_target_that_keeps_coming_back_defers_at_most_2_s_past_stall(self):
        # 리뷰 P1-1: 무장되지 않은 갈매기표가 계속 보여 대상 시각이 늘 새로워도 stall_ms + 2000 ms 뒤에는 옮긴다
        rig = RelocateRig(LCard(hit_turn={'target_ms': 1000}, reticle_red={}))
        for t in range(3000, 5000, 100):
            rig.bb.set('combat_target_ns', t * MS)
            rig.at(t, reticle_state='unknown')
            self.assertFalse(rig.ready(), t)
        rig.bb.set('combat_target_ns', 5000 * MS)
        rig.at(5000, reticle_state='unknown')
        self.assertTrue(rig.ready())

    def test_without_the_hit_turn_clause_there_is_no_gate(self):
        rig = self.rig(hit=False)
        rig.at(3000, reticle_state='unknown')
        self.assertTrue(rig.ready())

    def test_no_target_record_does_not_defer(self):
        rig = RelocateRig(LCard(hit_turn={'target_ms': 1000}, reticle_red={}))
        rig.at(3000, reticle_state='unknown')
        self.assertTrue(rig.ready())

    def test_a_running_relocation_is_not_stopped(self):
        rig = RelocateRig(LCard(hit_turn={'target_ms': 1000}, reticle_red={}))
        rig.at(3000)
        rig.begin()
        rig.observe(100, **NO_MARK)
        rig.tick()
        rig.bb.set('combat_target_ns', int(rig.t_ms * MS))
        self.assertTrue(rig.ready())


def set_depth(rig, left=None, right=None, blocked=False, age_ms=0) -> None:
    """깊이 지각이 bb에 쓰는 view와 R3 키 셋을 age_ms 전 프레임으로 올린다(없는 값은 None)."""
    rig.bb.set('view', {'t_ns': int(rig.t_ms * MS) - int(age_ms * MS)})
    rig.bb.set('front_blocked', blocked)
    rig.bb.set('side_open_left', left)
    rig.bb.set('side_open_right', right)


ADVANCE_TURN = {'episode': 0, 'n': 1, 'strafes': 1, 'running': False, 'last_end_ns': None}   # 다음이 전진 차례


class DepthCueTest(unittest.TestCase):
    """12-05 Head U7: 깊이 신호(depth_cues)로 옆걸음 방향을 트인 쪽으로 고르고, 앞이 막혔으면 전진 차례를 옆걸음으로 대신한다.
    신호가 없거나 낡았으면 지금과 똑같다(번갈아·전진)."""

    @staticmethod
    def first_start(left=None, right=None, blocked=False, age_ms=0, state=None, view=True) -> dict:
        rig = RelocateRig()
        if state is not None:
            rig.bb.set('combat_relocate', dict(state))
        rig.at(3000)
        if view:
            set_depth(rig, left, right, blocked, age_ms)
        rig.run(3000)
        return rig.kinds('relocate_start')[0]

    def test_the_open_side_is_pressed_first_when_the_gap_is_at_least_the_margin(self):
        for left, right, key in ((0.3, 0.9, 'd'), (0.9, 0.3, 'a'), (0.5, 0.7, 'd'), (0.7, 0.5, 'a')):   # 0.7 - 0.5는 경계(부동소수점 오차가 넘지 않는다)
            with self.subTest(left=left, right=right):
                start = self.first_start(left, right)
                self.assertEqual((start['key'], start['kind'], start['src']), (key, 'strafe', 'depth'))
                self.assertEqual((start['side_l'], start['side_r'], start['front_blocked']), (left, right, False))

    def test_depth_wins_over_the_alternation(self):
        # 번갈아 하면 d 차례(strafes 1)지만 왼쪽이 트였으면 a
        start = self.first_start(0.9, 0.3, state={'episode': 0, 'n': 2, 'strafes': 1, 'running': False, 'last_end_ns': None})
        self.assertEqual((start['key'], start['src']), ('a', 'depth'))

    def test_a_small_gap_or_no_signal_alternates_as_before(self):
        for name, kw in (('gap below the margin', dict(left=0.5, right=0.69)), ('gap zero', dict(left=0.8, right=0.8)),
                         ('both None', dict(left=None, right=None)), ('left None', dict(left=None, right=0.9)),
                         ('right None', dict(left=0.9, right=None)), ('no view', dict(view=False)),
                         ('stale view', dict(left=0.0, right=1.0, age_ms=1001))):
            with self.subTest(name):
                start = self.first_start(**kw)
                self.assertEqual((start['key'], start['kind'], start['src']), ('a', 'strafe', 'alt'))
                start = self.first_start(state={'episode': 0, 'n': 2, 'strafes': 1, 'running': False, 'last_end_ns': None}, **kw)
                self.assertEqual((start['key'], start['src']), ('d', 'alt'))             # 다음 번갈이도 그대로
        start = self.first_start(left=0.0, right=1.0, age_ms=1001)
        self.assertEqual((start['side_l'], start['side_r'], start['front_blocked']), (None, None, None))   # 낡은 view는 None으로 읽는다

    def test_unchanged_sequence_with_explicit_none_signals(self):
        # 동치: 깊이 신호가 None이면 기존 번갈이(옆걸음 a, 전진 w, 옆걸음 d, 전진 w)와 같다
        rig = RelocateRig()
        rig.at(3000)
        moves = []
        for n in range(4):
            set_depth(rig, None, None, None)
            moves.append(sorted(set(keys(rig.run(3000)))))
        self.assertEqual(moves, [['a'], ['w'], ['d'], ['w']])
        self.assertEqual([d['src'] for d in rig.kinds('relocate_start')], ['alt'] * 4)

    def test_a_blocked_front_replaces_the_advance_turn_with_a_strafe(self):
        rig = RelocateRig()
        rig.bb.set('combat_relocate', dict(ADVANCE_TURN))
        rig.at(3000)
        set_depth(rig, 0.4, 0.5, True)
        sent = rig.run(3000)
        self.assertEqual(set(keys(sent)), {'d'})                                 # w는 없다. 번갈이로는 strafes 1이라 d 차례
        start = rig.kinds('relocate_start')[0]
        self.assertEqual((start['n'], start['kind'], start['key'], start['bearing'], start['src'], start['front_blocked']),
                         (2, 'strafe', 'd', 0.0, 'depth', True))
        self.assertEqual(rig.kinds('relocate_end')[0]['ms'] // 100, 8)           # strafe_ms 800(advance_ms 2000이 아니다)
        state = rig.bb.get('combat_relocate')
        self.assertEqual((state['n'], state['strafes']), (2, 2))                  # 그 차례를 썼다: 다음은 옆걸음 차례(짝수)
        set_depth(rig, None, None, False)
        rig.run(3000)
        set_depth(rig, None, None, False)
        rig.run(3000)
        self.assertEqual([d['kind'] for d in rig.kinds('relocate_start')], ['strafe', 'strafe', 'advance'])

    def test_a_blocked_substitute_strafe_still_takes_the_open_side(self):
        start = self.first_start(0.9, 0.3, True, state=ADVANCE_TURN)
        self.assertEqual((start['kind'], start['key'], start['src']), ('strafe', 'a', 'depth'))

    def test_marker_and_route_turn_is_not_taken_for_a_substituted_strafe(self):
        rig = RelocateRig()
        rig.bb.set('combat_relocate', dict(ADVANCE_TURN))
        rig.at(3000, marker_seen=True, marker_bearing=40.0)
        set_depth(rig, None, None, True)
        sent = rig.run(3000, marker_seen=True, marker_bearing=40.0)
        self.assertEqual([i for i in sent if i.kind == 'move'], [])
        self.assertEqual(rig.kinds('relocate_start')[0]['bearing'], 0.0)

    def test_an_open_front_or_a_non_bool_flag_still_advances(self):
        for blocked in (False, None, 1, 'yes'):
            with self.subTest(blocked=blocked):
                start = self.first_start(None, None, blocked, state=ADVANCE_TURN)
                self.assertEqual((start['kind'], start['key'], start['src']), ('advance', 'w', 'alt'))
        start = self.first_start(None, None, True, age_ms=1001, state=ADVANCE_TURN)      # 낡은 막힘은 없는 것이다
        self.assertEqual((start['kind'], start['src'], start['front_blocked']), ('advance', 'alt', None))
        start = self.first_start(state=ADVANCE_TURN, view=False)
        self.assertEqual((start['kind'], start['src']), ('advance', 'alt'))

    def test_an_advance_with_a_marker_turn_reports_the_depth_values_and_stays_alt(self):
        rig = RelocateRig()
        rig.bb.set('combat_relocate', dict(ADVANCE_TURN))
        rig.at(3000, marker_seen=True, marker_bearing=40.0)
        set_depth(rig, 0.2, 0.9, False)                                          # 옆 방향은 전진에 쓰지 않는다
        rig.run(3000, marker_seen=True, marker_bearing=40.0)
        start = rig.kinds('relocate_start')[0]
        self.assertEqual((start['kind'], start['key'], start['bearing'], start['src']), ('advance', 'w', 40.0, 'alt'))
        self.assertEqual((start['side_l'], start['side_r'], start['front_blocked']), (0.2, 0.9, False))

    def test_the_blocked_flip_goes_to_the_other_side_from_the_depth_pick(self):
        rig = RelocateRig()
        rig.at(3000)
        set_depth(rig, 0.3, 0.9)                                                 # 오른쪽이 트였다: d 먼저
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
        self.assertEqual(held[:2], ['d', 'd'])
        self.assertEqual(set(held[2:]), {'a'})                                   # 막혀 한 번 반대쪽으로
        self.assertTrue(rig.kinds('relocate_end')[0]['flipped'])


if __name__ == '__main__':
    unittest.main()
